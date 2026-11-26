from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from forgeai import cli as cli_module
from forgeai.cli import app
from forgeai.regression import RegressionError, build_regression_report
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


def test_regression_report_identifies_case_level_changes():
    baseline = _evaluation({"case-a": (1, True), "case-b": (0.2, False)})
    current = _evaluation({"case-a": (0.4, False), "case-b": (0.8, True)})

    report = build_regression_report(baseline, current)

    assert report.baseline_mean_score == pytest.approx(0.6)
    assert report.current_mean_score == pytest.approx(0.6)
    assert report.regressions == ["case-a"]
    assert report.improvements == ["case-b"]
    assert report.case_changes[0].score_delta == pytest.approx(-0.6)


def test_regression_requires_identical_unique_case_sets():
    baseline = _evaluation({"case-a": (1, True)})
    current = _evaluation({"case-b": (0.2, False)})

    with pytest.raises(RegressionError, match="same cases"):
        build_regression_report(baseline, current)

    duplicated = _evaluation({"case-a": (1, True)})
    duplicated.case_results.append(duplicated.case_results[0])
    with pytest.raises(RegressionError, match="duplicate"):
        build_regression_report(duplicated, baseline)


def test_regression_cli_reuses_baseline_evalset_and_writes_report(
    tmp_path, monkeypatch
):
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    evalset = EvalSetReport(
        cases=[
            EvalCase(
                id="case-a",
                type=EvalCaseType.ANSWERABLE,
                question="Question?",
            )
        ],
        candidate_count=1,
        dropped_count=0,
    )
    save_json(baseline_dir / "evalset.json", evalset)
    save_json(
        baseline_dir / "judge_report.json",
        _evaluation({"case-a": (1, True)}),
    )
    agent_file = tmp_path / "agent.yaml"
    save_yaml(
        agent_file,
        AgentDefinition(name="regenerated", system_prompt="Answer from evidence."),
    )
    docs = tmp_path / "updated-docs"
    docs.mkdir()
    (docs / "policy.txt").write_text("Updated source facts.", encoding="utf-8")
    output = tmp_path / "regression"

    class FixtureLLM:
        settings = SimpleNamespace(agent_model="agent", judge_model="judge")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(cli_module, "LLMClient", lambda _settings: FixtureLLM())
    monkeypatch.setattr(cli_module, "AgentRunner", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(cli_module, "LLMJudge", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        cli_module,
        "evaluate_evalset",
        lambda *_args: _evaluation({"case-a": (0.2, False)}),
    )

    result = CliRunner().invoke(
        app,
        [
            "regression",
            "--baseline-run",
            str(baseline_dir),
            "--agent",
            str(agent_file),
            "--docs",
            str(docs),
            "--out",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "regressions: 1" in result.output
    assert (output / "regression.json").is_file()
    assert "case-a" in (output / "regression.md").read_text(encoding="utf-8")
