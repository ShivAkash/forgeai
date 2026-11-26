"""Terminal-first ForgeAI commands."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import click
import typer
from pydantic import ValidationError

from forgeai.baseline import build_baseline_comparison
from forgeai.config import load_config
from forgeai.evalgen.generate import generate_evalset
from forgeai.generator.generate import generate_agent
from forgeai.guard.groundability import (
    assess_groundability,
    ensure_answerable,
)
from forgeai.intake.digest import build_doc_digest
from forgeai.intake.interviewer import run_intake
from forgeai.judge.llm_judge import LLMJudge
from forgeai.judge.run import evaluate_evalset
from forgeai.llm import LLMClient
from forgeai.pipeline import run_pipeline
from forgeai.regression import build_regression_report
from forgeai.report.render import render_regression_markdown
from forgeai.report.render import render_baseline_markdown
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    AnswersFile,
    Brief,
    DocDigestBundle,
    EvalSetReport,
    EvaluationReport,
    GroundabilityReport,
    OutputContract,
    Requirements,
)
from forgeai.store import load_json, load_yaml, save_json, save_text, save_yaml

app = typer.Typer(add_completion=False, help="ForgeAI factory commands.")


@app.callback()
def main() -> None:
    """Run ForgeAI factory stages from the terminal."""


@app.command()
def intake(
    brief_file: Path = typer.Option(
        ..., "--brief", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    answers: Optional[Path] = typer.Option(
        None,
        "--answers",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help='JSON object shaped as {"answers": {"question": "answer"}}.',
    ),
    auto: bool = typer.Option(
        False, "--auto", help="Use conservative default answers without prompting."
    ),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Digest documents, interview on the brief, and guard topic groundability."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if answers is not None and auto:
        typer.echo("Error: use either --answers or --auto, not both.", err=True)
        raise typer.Exit(code=2)

    try:
        brief = Brief(
            raw_text=brief_file.read_text(encoding="utf-8"),
            doc_folder=docs.resolve(),
        )
        settings = load_config(config)
        digest = build_doc_digest(
            brief.doc_folder,
            chunk_size=settings.retrieval.chunk_size,
            overlap=settings.retrieval.overlap,
        )
        answers_file = (
            AnswersFile.model_validate_json(answers.read_text(encoding="utf-8"))
            if answers is not None
            else None
        )
        with LLMClient(settings.llm) as llm:
            requirements = run_intake(
                brief.raw_text,
                digest,
                llm,
                answers_file=answers_file,
                auto=auto,
                answer_prompt=lambda question: typer.prompt(question, default=""),
            )
            requirements, groundability = assess_groundability(
                requirements,
                brief.doc_folder,
                llm,
                config_path=config,
            )

        save_json(out / "digest.json", digest)
        save_json(out / "requirements.json", requirements)
        save_json(out / "groundability.json", groundability)
        typer.echo(f"Intake artifacts saved to {out.resolve()}")
        ensure_answerable(groundability)
        typer.echo(requirements.model_dump_json(indent=2))
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def generate(
    brief_file: Path = typer.Option(
        ..., "--brief", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    requirements_file: Path = typer.Option(
        ..., "--requirements", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    digest_file: Path = typer.Option(
        ..., "--digest", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Generate an agent definition from saved intake artifacts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        brief = Brief(
            raw_text=brief_file.read_text(encoding="utf-8"),
            doc_folder=docs.resolve(),
        )
        requirements = load_json(requirements_file, Requirements)
        digest = load_json(digest_file, DocDigestBundle)
        settings = load_config(config)
        with LLMClient(settings.llm) as llm:
            definition = generate_agent(
                brief,
                requirements,
                digest,
                llm,
                config_path=config,
            )
        agent_path = out / "agent.yaml"
        save_yaml(agent_path, definition)
        typer.echo(f"Agent definition saved to {agent_path.resolve()}")
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def evalgen(
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    requirements_file: Path = typer.Option(
        ..., "--requirements", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Generate and validate an evaluation set from documents and requirements."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        requirements = load_json(requirements_file, Requirements)
        settings = load_config(config)
        with LLMClient(settings.llm) as llm:
            evalset: EvalSetReport = generate_evalset(
                docs,
                requirements,
                llm,
                config_path=config,
            )
        save_json(out / "evalset.json", evalset)
        typer.echo(
            f"Saved {len(evalset.cases)} validated evaluation cases to "
            f"{(out / 'evalset.json').resolve()}"
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def judge(
    agent_file: Path = typer.Option(
        ..., "--agent", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    evalset_file: Path = typer.Option(
        ..., "--evalset", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Run layered evaluation and judge-reliability canaries for an agent."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        definition = load_yaml(agent_file, AgentDefinition)
        evalset = load_json(evalset_file, EvalSetReport)
        settings = load_config(config)
        agent_model = definition.model or settings.llm.agent_model
        with LLMClient(settings.llm) as llm:
            runner = AgentRunner(
                definition,
                docs.resolve(),
                llm,
                config_path=config,
            )
            llm_judge = LLMJudge(llm, agent_model=agent_model)
            report: EvaluationReport = evaluate_evalset(
                evalset,
                runner,
                llm_judge,
            )
        report_path = out / "judge_report.json"
        save_json(report_path, report)
        reliability = report.judge_reliability
        typer.echo(
            f"Saved {len(report.case_results)} case results to "
            f"{report_path.resolve()}; LLM judge canary accuracy="
            f"{reliability.canary_correct}/{reliability.canary_count}, "
            f"combined canary accuracy="
            f"{reliability.combined_canary_accuracy}, "
            f"deterministic/LLM disagreement="
            f"{reliability.disagreement_count}/{reliability.compared_case_count} "
            f"(rate={reliability.disagreement_rate})"
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def regression(
    baseline_run: Path = typer.Option(
        ...,
        "--baseline-run",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
    ),
    agent_file: Path = typer.Option(
        ..., "--agent", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Re-evaluate a saved evalset against a regenerated agent and report regressions."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        evalset = load_json(baseline_run / "evalset.json", EvalSetReport)
        baseline = load_json(baseline_run / "judge_report.json", EvaluationReport)
        definition = load_yaml(agent_file, AgentDefinition)
        settings = load_config(config)
        with LLMClient(settings.llm) as llm:
            runner = AgentRunner(
                definition,
                docs.resolve(),
                llm,
                config_path=config,
            )
            judge = LLMJudge(
                llm,
                agent_model=definition.model or settings.llm.agent_model,
            )
            current = evaluate_evalset(evalset, runner, judge)
        report = build_regression_report(baseline, current)
        save_json(out / "regression.json", report)
        save_text(out / "regression.md", render_regression_markdown(report))
        typer.echo(
            f"Regression comparison saved to {(out / 'regression.md').resolve()}\n"
            f"Score: {report.baseline_mean_score:.4f} -> "
            f"{report.current_mean_score:.4f}; regressions: "
            f"{len(report.regressions)}; improvements: {len(report.improvements)}"
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def baseline(
    factory_agent: Path = typer.Option(
        ..., "--factory-agent", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    human_agent: Path = typer.Option(
        ..., "--human-agent", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    evalset_file: Path = typer.Option(
        ..., "--evalset", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Compare a factory agent with a human-authored agent on one eval set."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        factory_definition = load_yaml(factory_agent, AgentDefinition)
        human_definition = load_yaml(human_agent, AgentDefinition)
        evalset = load_json(evalset_file, EvalSetReport)
        settings = load_config(config)
        with LLMClient(settings.llm) as llm:
            factory_runner = AgentRunner(
                factory_definition,
                docs.resolve(),
                llm,
                config_path=config,
            )
            factory_judge = LLMJudge(
                llm,
                agent_model=factory_definition.model or settings.llm.agent_model,
            )
            factory_evaluation = evaluate_evalset(
                evalset,
                factory_runner,
                factory_judge,
            )
            human_runner = AgentRunner(
                human_definition,
                docs.resolve(),
                llm,
                config_path=config,
            )
            human_judge = LLMJudge(
                llm,
                agent_model=human_definition.model or settings.llm.agent_model,
            )
            human_evaluation = evaluate_evalset(
                evalset,
                human_runner,
                human_judge,
            )
        report = build_baseline_comparison(
            factory_definition,
            factory_evaluation,
            human_definition,
            human_evaluation,
        )
        save_json(out / "baseline_comparison.json", report)
        save_text(out / "baseline_comparison.md", render_baseline_markdown(report))
        typer.echo(
            f"Baseline comparison saved to "
            f"{(out / 'baseline_comparison.md').resolve()}\n"
            f"Mean score: factory {report.factory.mean_score:.4f}, "
            f"human {report.human.mean_score:.4f}; case wins: "
            f"{report.factory_case_wins}/{report.human_case_wins} "
            f"(factory/human), ties: {report.tied_cases}"
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def run(
    brief_file: Path = typer.Option(
        ..., "--brief", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    answers: Optional[Path] = typer.Option(
        None,
        "--answers",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help='JSON object shaped as {"answers": {"question": "answer"}}.',
    ),
    auto: bool = typer.Option(
        False, "--auto", help="Use conservative default intake answers."
    ),
    budget_tokens: Optional[int] = typer.Option(
        None,
        "--budget-tokens",
        min=1,
        help="Enforce a maximum uncached token budget for the run.",
    ),
    budget_seconds: Optional[float] = typer.Option(
        None,
        "--budget-seconds",
        min=0.001,
        help="Stop model requests when the run's latency budget is exhausted.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Rebuild the run artifacts, replacing prior results."
    ),
    human_checkpoint: bool = typer.Option(
        False,
        "--human-checkpoint",
        help="Edit and approve requirements before agent generation.",
    ),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Run the complete factory pipeline and write a resumable artifact folder."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        report = run_pipeline(
            brief_file,
            docs,
            out,
            answers_file=answers,
            auto=auto,
            config_path=config,
            budget_tokens=budget_tokens,
            budget_seconds=budget_seconds,
            force=force,
            answer_prompt=lambda question: typer.prompt(question, default=""),
            human_checkpoint=human_checkpoint,
            requirements_approver=_approve_requirements if human_checkpoint else None,
        )
        typer.echo(
            f"Run complete: {(out / 'report.md').resolve()}\n"
            f"Final mean score: {report.scorecard.final_score:.4f}; "
            f"remaining failures: {len(report.remaining_failures)}"
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _approve_requirements(
    requirements: Requirements,
    groundability: GroundabilityReport,
) -> Requirements:
    typer.echo("Edit the JSON requirements in your configured editor.")
    typer.echo(groundability.model_dump_json(indent=2))
    edited = click.edit(
        requirements.model_dump_json(indent=2),
        extension=".json",
        require_save=False,
    )
    if edited is None:
        raise ValueError("Requirements review was cancelled.")
    candidate = Requirements.model_validate_json(edited)
    if not typer.confirm("Approve these requirements before generation?", default=False):
        raise ValueError("Requirements were not approved; stopping before generation.")
    return candidate


@app.command()
def chat(
    agent_file: Path = typer.Argument(..., exists=True, readable=True),
    question: Optional[str] = typer.Option(None, "--question", "-q"),
    docs: Optional[Path] = typer.Option(
        None, "--docs", help="Override the agent document folder."
    ),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Chat with a generated agent definition."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        runner = AgentRunner.from_file(
            agent_file,
            doc_folder=docs,
            config_path=config,
        )
        if question is not None:
            _print_chat_answer(runner.answer(question))
            return
        while True:
            try:
                prompt = input("You: ").strip()
            except EOFError:
                break
            if prompt.casefold() in {"exit", "quit"}:
                break
            if prompt:
                _print_chat_answer(runner.answer(prompt))
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def report(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),
    json_output: bool = typer.Option(
        False, "--json", help="Display the saved structured JSON report."
    ),
) -> None:
    """Display a saved run report."""
    try:
        output_format = "json" if json_output else "markdown"
        report_path = run_dir / ("report.json" if json_output else "report.md")
        if not report_path.is_file():
            raise ValueError(f"No {output_format} report found in {run_dir}")
        typer.echo(report_path.read_text(encoding="utf-8"), nl=False)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _print_chat_answer(answer: OutputContract) -> None:
    typer.echo(answer.answer)
    if answer.sources:
        typer.echo("Sources: " + ", ".join(source.chunk_id for source in answer.sources))
    if answer.refused and answer.refusal_reason:
        typer.echo(f"Refusal: {answer.refusal_reason}")


# Keep the existing `judge` command while exposing its standard CLI name.
app.command("eval")(judge)


if __name__ == "__main__":
    app()
