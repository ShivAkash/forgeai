import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from forgeai import pipeline
from forgeai.cli import app
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    Chunk,
    DeterministicResult,
    DocDigest,
    DocDigestBundle,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FinalResult,
    Groundability,
    GroundabilityReport,
    GroundabilityVerdict,
    JudgeReliabilityReport,
    JudgeResult,
    Requirements,
    RetrievalConfig,
)

_FACT = "Employees receive 20 paid leave days each calendar year."
_SOURCE = Chunk(
    id="policy.txt#chunk-0",
    doc="policy.txt",
    ordinal=0,
    text=_FACT,
)


class FixtureLLM:
    instances = 0

    def __init__(self, _settings):
        type(self).instances += 1
        self.total_tokens = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def _case() -> EvalCase:
    return EvalCase(
        id="answerable-0001",
        type=EvalCaseType.ANSWERABLE,
        question="How many paid leave days are provided?",
        expected_sources=["policy.txt"],
        expected_facts=[_FACT],
        source_chunk_ids=[_SOURCE.id],
    )


def _evaluation(passed: bool) -> EvaluationReport:
    result = CaseResult(
        case_id=_case().id,
        agent_answer=_FACT if passed else "I do not know.",
        retrieved_chunk_ids=[_SOURCE.id] if passed else [],
        retrieved_chunks=[_SOURCE] if passed else [],
        deterministic=DeterministicResult(
            fact_recall=float(passed),
            cited_correct_source=passed,
            refusal_correct=True,
        ),
        llm_judge=(
            JudgeResult(
                grounded=True,
                correct=True,
                refused_properly=True,
            )
            if passed
            else None
        ),
        final=FinalResult(passed=passed, score=0.8 if passed else 0.2),
    )
    return EvaluationReport(
        case_results=[result],
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=0,
            canary_count=0,
            canary_correct=0,
            combined_canary_accuracy=0,
            disagreement_rate=0,
            disagreement_count=0,
            compared_case_count=0,
        ),
    )


def _configure_pipeline(monkeypatch, docs: Path) -> None:
    def digest_stage(*_args, **_kwargs):
        return DocDigestBundle(
            documents=[
                DocDigest(
                    filename="policy.txt",
                    type="txt",
                    page_or_row_count=1,
                    sampled_chunks=[_FACT],
                )
            ]
        )

    def intake_stage(_brief, _digest, llm, **_kwargs):
        llm.total_tokens += 3
        return Requirements(
            scope="Leave policy",
            audience="Employees",
            tone="Clear",
            must_answer=[_FACT],
        )

    def guard_stage(requirements, _docs, llm, **_kwargs):
        llm.total_tokens += 4
        assessment = Groundability(
            topic=_FACT,
            verdict=GroundabilityVerdict.SUPPORTED,
            evidence_chunk_ids=[_SOURCE.id],
        )
        updated = requirements.model_copy(update={"groundability": [assessment]})
        return updated, GroundabilityReport(assessments=[assessment])

    def generate_stage(_brief, _requirements, _digest, llm, **_kwargs):
        llm.total_tokens += 5
        return AgentDefinition(
            name="fixture-agent",
            system_prompt="Answer from retrieved policy evidence.",
            doc_folder=docs,
            retrieval=RetrievalConfig(top_k=5),
            model="qwen2.5:7b-instruct",
        )

    def evalgen_stage(*_args, **_kwargs):
        return EvalSetReport(
            cases=[_case()],
            candidate_count=1,
            dropped_count=0,
        )

    def evaluate_stage(_evalset, runner, _judge):
        return _evaluation(runner.definition.retrieval.top_k >= 6)

    monkeypatch.setattr(pipeline, "LLMClient", FixtureLLM)
    monkeypatch.setattr(pipeline, "build_doc_digest", digest_stage)
    monkeypatch.setattr(pipeline, "run_intake", intake_stage)
    monkeypatch.setattr(pipeline, "assess_groundability", guard_stage)
    monkeypatch.setattr(pipeline, "generate_agent", generate_stage)
    monkeypatch.setattr(pipeline, "generate_evalset", evalgen_stage)
    monkeypatch.setattr(
        pipeline,
        "AgentRunner",
        lambda definition, *_args, **_kwargs: SimpleNamespace(definition=definition),
    )
    monkeypatch.setattr(pipeline, "LLMJudge", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(pipeline, "evaluate_evalset", evaluate_stage)


def test_run_cli_creates_full_resumable_artifact_folder(tmp_path, monkeypatch):
    FixtureLLM.instances = 0
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(_FACT, encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Build a policy assistant.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    output = tmp_path / "run"
    _configure_pipeline(monkeypatch, docs)
    runner = CliRunner()
    command = [
        "run",
        "--brief",
        str(brief),
        "--docs",
        str(docs),
        "--out",
        str(output),
        "--auto",
        "--budget-tokens",
        "1000",
        "--config",
        str(config),
    ]

    result = runner.invoke(app, command)

    assert result.exit_code == 0, result.output
    expected = {
        "digest.json",
        "requirements.json",
        "groundability.json",
        "agent.yaml",
        "evalset.json",
        "iterations/iter_1.json",
        "scorecard.json",
        "report.md",
        "report.json",
        "optimization.json",
        "judge_report.json",
        "run_manifest.json",
        "run_state.json",
    }
    assert all((output / name).is_file() for name in expected)
    report_data = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report_data["scorecard"]["initial_score"] == 0.2
    assert report_data["scorecard"]["final_score"] == 0.8
    assert report_data["budget_usage"]["uncached_tokens"] == 12
    iteration = json.loads(
        (output / "iterations" / "iter_1.json").read_text(encoding="utf-8")
    )
    assert iteration["patch"]["diff"]
    assert iteration["score_before"] < iteration["score_after"]
    assert "Known limitations" in (output / "report.md").read_text(encoding="utf-8")

    cached = runner.invoke(app, command)
    assert cached.exit_code == 0, cached.output
    assert FixtureLLM.instances == 1

    (brief).write_text("Build a different assistant.", encoding="utf-8")
    mismatch = runner.invoke(app, command)
    assert mismatch.exit_code == 1
    assert "Use --force" in mismatch.output

    stale_iteration = output / "iterations" / "iter_9.json"
    stale_iteration.write_text("stale", encoding="utf-8")
    forced = runner.invoke(app, [*command, "--force"])
    assert forced.exit_code == 0, forced.output
    assert not stale_iteration.exists()


def test_run_rejects_conflicting_intake_modes(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    brief = tmp_path / "brief.txt"
    brief.write_text("brief", encoding="utf-8")
    answers = tmp_path / "answers.json"
    answers.write_text('{"answers": {}}', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--brief",
            str(brief),
            "--docs",
            str(docs),
            "--out",
            str(tmp_path / "run"),
            "--answers",
            str(answers),
            "--auto",
        ],
    )

    assert result.exit_code == 1
    assert "either an answers file or --auto" in result.output
