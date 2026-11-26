from types import SimpleNamespace

from typer.testing import CliRunner

from forgeai import cli as cli_module
from forgeai.baseline import build_baseline_comparison
from forgeai.cli import app
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    DeterministicResult,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FinalResult,
    JudgeReliabilityReport,
)
from forgeai.store import save_json, save_yaml


def _evaluation(scores: dict[str, tuple[float, bool]]) -> EvaluationReport:
    return EvaluationReport(
        case_results=[
            CaseResult(
                case_id=case_id,
                agent_answer="answer",
                deterministic=DeterministicResult(
                    fact_recall=score,
                    cited_correct_source=passed,
                    refusal_correct=True,
                ),
                final=FinalResult(score=score, passed=passed),
            )
            for case_id, (score, passed) in scores.items()
        ],
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=1,
            canary_count=1,
            canary_correct=1,
            combined_canary_accuracy=1,
            combined_canary_correct=1,
            disagreement_rate=0,
            disagreement_count=0,
            compared_case_count=len(scores),
        ),
    )


def test_baseline_comparison_reports_wins_and_ties():
    factory = AgentDefinition(name="factory", system_prompt="factory prompt")
    human = AgentDefinition(name="human", system_prompt="hand-written prompt")
    factory_eval = _evaluation(
        {"case-a": (0.9, True), "case-b": (0.4, False), "case-c": (0.5, False)}
    )
    human_eval = _evaluation(
        {"case-a": (0.8, True), "case-b": (0.7, True), "case-c": (0.5, False)}
    )

    report = build_baseline_comparison(factory, factory_eval, human, human_eval)

    assert report.factory_case_wins == 1
    assert report.human_case_wins == 1
    assert report.tied_cases == 1
    assert report.factory.mean_score == 0.6
    assert report.human.mean_score == 2 / 3


def test_baseline_cli_evaluates_both_agents_and_saves_comparison(
    tmp_path, monkeypatch
):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text("Shared evaluation source.", encoding="utf-8")
    evalset_file = tmp_path / "evalset.json"
    save_json(
        evalset_file,
        EvalSetReport(
            cases=[
                EvalCase(
                    id="case-a",
                    type=EvalCaseType.ANSWERABLE,
                    question="Question?",
                )
            ],
            candidate_count=1,
            dropped_count=0,
        ),
    )
    factory_file = tmp_path / "factory.yaml"
    human_file = tmp_path / "human.yaml"
    save_yaml(factory_file, AgentDefinition(name="factory", system_prompt="factory"))
    save_yaml(human_file, AgentDefinition(name="human", system_prompt="human"))

    class FixtureLLM:
        settings = SimpleNamespace(agent_model="agent", judge_model="judge")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(cli_module, "LLMClient", lambda _settings: FixtureLLM())
    monkeypatch.setattr(
        cli_module,
        "AgentRunner",
        lambda definition, *_args, **_kwargs: SimpleNamespace(definition=definition),
    )
    monkeypatch.setattr(cli_module, "LLMJudge", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        cli_module,
        "evaluate_evalset",
        lambda _evalset, runner, _judge: _evaluation(
            {"case-a": (0.8, True)}
            if runner.definition.name == "factory"
            else {"case-a": (0.2, False)}
        ),
    )
    output = tmp_path / "comparison"

    result = CliRunner().invoke(
        app,
        [
            "baseline",
            "--factory-agent",
            str(factory_file),
            "--human-agent",
            str(human_file),
            "--evalset",
            str(evalset_file),
            "--docs",
            str(docs),
            "--out",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "factory 0.8000, human 0.2000" in result.output
    assert (output / "baseline_comparison.json").is_file()
    assert "human" in (output / "baseline_comparison.md").read_text(
        encoding="utf-8"
    )
