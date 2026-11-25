"""Resumable end-to-end ForgeAI factory pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path

from forgeai.config import AppConfig, load_config
from forgeai.evalgen.generate import generate_evalset
from forgeai.generator.generate import generate_agent
from forgeai.guard.groundability import (
    assess_groundability,
    ensure_answerable,
)
from forgeai.ingest.loaders import DocumentLoadError
from forgeai.intake.digest import build_doc_digest
from forgeai.intake.interviewer import run_intake
from forgeai.judge.llm_judge import LLMJudge
from forgeai.judge.run import evaluate_evalset
from forgeai.llm import LLMClient
from forgeai.optimizer.classify import classify_failure
from forgeai.optimizer.loop import optimize_agent
from forgeai.report.render import render_markdown
from forgeai.report.scorecard import (
    build_remaining_failures,
    build_run_report,
)
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    AnswersFile,
    Brief,
    BudgetUsage,
    DocDigestBundle,
    EvalSetReport,
    EvaluationReport,
    GroundabilityReport,
    OptimizationReport,
    PipelineManifest,
    PipelineState,
    Requirements,
    RunReport,
)
from forgeai.store import load_json, load_yaml, save_json, save_text, save_yaml

logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".pdf", ".csv", ".txt", ".md"}
_RUN_FILES = (
    "digest.json",
    "requirements.json",
    "groundability.json",
    "agent.yaml",
    "evalset.json",
    "optimization.json",
    "judge_report.json",
    "scorecard.json",
    "report.json",
    "report.md",
    "run_manifest.json",
    "run_state.json",
)

AnswerPrompt = Callable[[str], str]


class PipelineError(ValueError):
    """Raised when a run cannot be safely resumed or completed."""


def run_pipeline(
    brief_file: Path | str,
    docs: Path | str,
    output_dir: Path | str,
    *,
    answers_file: Path | str | None = None,
    auto: bool = False,
    config_path: Path | str | None = None,
    budget_tokens: int | None = None,
    force: bool = False,
    answer_prompt: AnswerPrompt | None = None,
) -> RunReport:
    if answers_file is not None and auto:
        raise PipelineError("Use either an answers file or --auto, not both.")
    if budget_tokens is not None and budget_tokens < 1:
        raise PipelineError("The token budget must be greater than zero.")

    brief_path = Path(brief_file).resolve()
    docs_path = Path(docs).resolve()
    output_path = Path(output_dir).resolve()
    config = load_config(config_path)
    if not brief_path.is_file():
        raise PipelineError(f"Brief file does not exist: {brief_path}")
    if not docs_path.is_dir():
        raise PipelineError(f"Document folder does not exist: {docs_path}")
    if answers_file is not None and not Path(answers_file).is_file():
        raise PipelineError(f"Answers file does not exist: {answers_file}")
    if _contains_path(output_path, brief_path) or _contains_path(output_path, docs_path):
        raise PipelineError(
            "The output folder cannot be the brief/document folder or an ancestor "
            "of either input."
        )

    fingerprint = _input_fingerprint(
        brief_path,
        docs_path,
        _configuration_fingerprint(config),
        answers_file,
        auto,
        budget_tokens,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / "run_manifest.json"
    state_path = output_path / "run_state.json"
    if force:
        _clear_run_artifacts(output_path)
    elif manifest_path.is_file():
        manifest = load_json(manifest_path, PipelineManifest)
        if manifest.input_fingerprint != fingerprint:
            raise PipelineError(
                "Run inputs or options differ from the saved run. Use --force "
                "to regenerate artifacts."
            )
    elif _has_run_artifacts(output_path):
        raise PipelineError(
            "The output folder contains ForgeAI artifacts without a run manifest. "
            "Use --force to start a managed run there."
        )

    if force or not manifest_path.is_file():
        save_json(
            manifest_path,
            PipelineManifest(input_fingerprint=fingerprint),
        )
    state = (
        load_json(state_path, PipelineState)
        if state_path.is_file() and not force
        else PipelineState()
    )

    report_path = output_path / "report.json"
    if not force and _complete_artifacts(output_path):
        return load_json(report_path, RunReport)

    brief = Brief(
        raw_text=brief_path.read_text(encoding="utf-8"),
        doc_folder=docs_path,
    )
    with LLMClient(config.llm) as llm:
        digest_path = output_path / "digest.json"
        if digest_path.is_file() and not force:
            digest = load_json(digest_path, DocDigestBundle)
            _mark_stage(state, state_path, "digest")
        else:
            before = llm.total_tokens
            digest = build_doc_digest(
                docs_path,
                chunk_size=config.retrieval.chunk_size,
                overlap=config.retrieval.overlap,
            )
            save_json(digest_path, digest)
            _record_stage(state, state_path, llm, before, "digest")

        requirements_path = output_path / "requirements.json"
        if requirements_path.is_file() and not force:
            requirements = load_json(requirements_path, Requirements)
            _mark_stage(state, state_path, "intake")
        else:
            answers = (
                AnswersFile.model_validate_json(
                    Path(answers_file).read_text(encoding="utf-8")
                )
                if answers_file is not None
                else None
            )
            before = llm.total_tokens
            requirements = run_intake(
                brief.raw_text,
                digest,
                llm,
                answers_file=answers,
                auto=auto,
                answer_prompt=answer_prompt,
            )
            save_json(requirements_path, requirements)
            _record_stage(state, state_path, llm, before, "intake")

        groundability_path = output_path / "groundability.json"
        if groundability_path.is_file() and not force:
            groundability = load_json(groundability_path, GroundabilityReport)
            if requirements.groundability != groundability.assessments:
                raise PipelineError(
                    "Saved requirements and groundability artifacts disagree. "
                    "Use --force to rebuild them."
                )
            _mark_stage(state, state_path, "groundability")
        else:
            before = llm.total_tokens
            requirements, groundability = assess_groundability(
                requirements,
                docs_path,
                llm,
                config_path=config_path,
            )
            save_json(requirements_path, requirements)
            save_json(groundability_path, groundability)
            _record_stage(state, state_path, llm, before, "groundability")
        ensure_answerable(groundability)

        agent_path = output_path / "agent.yaml"
        if agent_path.is_file() and not force:
            definition = load_yaml(agent_path, AgentDefinition)
            _mark_stage(state, state_path, "generate")
        else:
            before = llm.total_tokens
            definition = generate_agent(
                brief,
                requirements,
                digest,
                llm,
                config_path=config_path,
            )
            save_yaml(agent_path, definition)
            _record_stage(state, state_path, llm, before, "generate")

        evalset_path = output_path / "evalset.json"
        if evalset_path.is_file() and not force:
            evalset = load_json(evalset_path, EvalSetReport)
            _mark_stage(state, state_path, "evalgen")
        else:
            before = llm.total_tokens
            evalset = generate_evalset(
                docs_path,
                requirements,
                llm,
                config_path=config_path,
            )
            save_json(evalset_path, evalset)
            _record_stage(state, state_path, llm, before, "evalgen")

        optimization_path = output_path / "optimization.json"
        judge_report_path = output_path / "judge_report.json"
        if (
            optimization_path.is_file()
            and judge_report_path.is_file()
            and not force
        ):
            optimization = load_json(optimization_path, OptimizationReport)
            evaluation = load_json(judge_report_path, EvaluationReport)
            if optimization.evaluation != evaluation:
                raise PipelineError(
                    "Saved optimization and judge reports disagree. "
                    "Use --force to rerun evaluation."
                )
            definition = optimization.definition
            save_yaml(agent_path, definition)
            _mark_stage(state, state_path, "optimize")
        else:
            before = llm.total_tokens

            def evaluator(candidate: AgentDefinition) -> EvaluationReport:
                runner = AgentRunner(
                    candidate,
                    docs_path,
                    llm,
                    config_path=Path(config_path) if config_path else None,
                )
                judge = LLMJudge(
                    llm,
                    agent_model=candidate.model or config.llm.agent_model,
                )
                return evaluate_evalset(evalset, runner, judge)

            optimization = optimize_agent(
                definition,
                evalset,
                evaluator,
                llm,
                output_path,
            )
            definition = optimization.definition
            evaluation = optimization.evaluation
            save_yaml(agent_path, definition)
            save_json(optimization_path, optimization)
            save_json(judge_report_path, evaluation)
            _record_stage(state, state_path, llm, before, "optimize")
        _persist_iteration_logs(output_path, optimization)

        scorecard_path = output_path / "scorecard.json"
        if not force and _complete_artifacts(output_path):
            return load_json(report_path, RunReport)

        case_by_id = {case.id: case for case in evalset.cases}
        before = llm.total_tokens
        diagnoses = [
            classify_failure(
                case_by_id[result.case_id],
                result,
                llm=llm,
            )
            for result in evaluation.case_results
            if not result.final.passed
        ]
        remaining = build_remaining_failures(evalset, evaluation, diagnoses)
        state.uncached_tokens += llm.total_tokens - before
        save_json(state_path, state)

        budget_usage = BudgetUsage(
            uncached_tokens=state.uncached_tokens,
            token_limit=budget_tokens,
            over_limit=(
                budget_tokens is not None
                and state.uncached_tokens > budget_tokens
            ),
            optimizer_latency_seconds=sum(
                item.latency_seconds for item in optimization.iterations
            ),
        )
        report = build_run_report(
            requirements=requirements,
            groundability=groundability,
            definition=definition,
            optimization=optimization,
            remaining_failures=remaining,
            budget_usage=budget_usage,
        )
        save_json(scorecard_path, report.scorecard)
        save_json(report_path, report)
        save_text(
            output_path / "report.md",
            render_markdown(report),
        )
        _mark_stage(state, state_path, "report")
        logger.info(
            "ForgeAI run completed output=%s final_score=%.4f remaining_failures=%d",
            output_path,
            report.scorecard.final_score,
            len(report.remaining_failures),
        )
        return report


def _input_fingerprint(
    brief_path: Path,
    docs_path: Path,
    config_json: str,
    answers_file: Path | str | None,
    auto: bool,
    budget_tokens: int | None,
) -> str:
    digest = hashlib.sha256()

    def add(name: str, content: bytes) -> None:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")

    add("brief", brief_path.read_bytes())
    supported = sorted(
        path
        for path in docs_path.iterdir()
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not supported:
        raise DocumentLoadError(f"No supported documents found in: {docs_path}")
    for path in supported:
        add(path.name, path.read_bytes())
    add("config", config_json.encode("utf-8"))
    add("answers", Path(answers_file).read_bytes() if answers_file else b"")
    add("auto", str(auto).encode("ascii"))
    add("budget", str(budget_tokens).encode("ascii"))
    return digest.hexdigest()


def _configuration_fingerprint(config: AppConfig) -> str:
    settings = config.model_dump(mode="json")
    settings["llm"].pop("api_key", None)
    settings["llm"].pop("cache_dir", None)
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _has_run_artifacts(output_dir: Path) -> bool:
    if any((output_dir / name).exists() for name in _RUN_FILES):
        return True
    iteration_dir = output_dir / "iterations"
    return iteration_dir.is_dir() and any(iteration_dir.iterdir())


def _contains_path(parent: Path, child: Path) -> bool:
    return parent == child or parent in child.parents


def _complete_artifacts(output_dir: Path) -> bool:
    required = (
        "digest.json",
        "requirements.json",
        "groundability.json",
        "agent.yaml",
        "evalset.json",
        "optimization.json",
        "judge_report.json",
        "scorecard.json",
        "report.json",
        "report.md",
    )
    if not all((output_dir / name).is_file() for name in required):
        return False
    iteration_dir = output_dir / "iterations"
    if not iteration_dir.is_dir():
        return False
    optimization = load_json(output_dir / "optimization.json", OptimizationReport)
    return all(
        (iteration_dir / f"iter_{item.iteration}.json").is_file()
        for item in optimization.iterations
    )


def _clear_run_artifacts(output_dir: Path) -> None:
    for name in _RUN_FILES:
        path = output_dir / name
        if path.is_file():
            path.unlink()
    iteration_dir = output_dir / "iterations"
    if iteration_dir.is_dir():
        for path in iteration_dir.iterdir():
            if path.is_file() and re.fullmatch(r"iter_\d+\.json", path.name):
                path.unlink()


def _persist_iteration_logs(
    output_dir: Path,
    optimization: OptimizationReport,
) -> None:
    iteration_dir = output_dir / "iterations"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {
        f"iter_{item.iteration}.json" for item in optimization.iterations
    }
    for path in iteration_dir.iterdir():
        if (
            path.is_file()
            and re.fullmatch(r"iter_\d+\.json", path.name)
            and path.name not in expected_names
        ):
            path.unlink()
    for item in optimization.iterations:
        save_json(iteration_dir / f"iter_{item.iteration}.json", item)


def _record_stage(
    state: PipelineState,
    state_path: Path,
    llm: LLMClient,
    token_count_before: int,
    stage: str,
) -> None:
    state.uncached_tokens += llm.total_tokens - token_count_before
    _mark_stage(state, state_path, stage)


def _mark_stage(state: PipelineState, state_path: Path, stage: str) -> None:
    if stage not in state.completed_stages:
        state.completed_stages.append(stage)
    save_json(state_path, state)
