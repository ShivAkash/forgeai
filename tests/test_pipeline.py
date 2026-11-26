import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from forgeai import cli as cli_module
from forgeai import pipeline
from forgeai.cli import app
from forgeai.llm import LLMBudgetExceeded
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
    PromptTournamentCandidate,
    PromptTournamentEvaluation,
    PromptTournamentReport,
    PipelineState,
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

    def set_run_budget(self, **_kwargs):
        self.budget_callback = _kwargs.get("on_budget_exceeded")

    def check_run_budget(self):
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

    def tournament_stage(definition, *_args, **_kwargs):
        candidate_ids = ["prompt_1", "prompt_2", "prompt_3"]
        summary = PromptTournamentEvaluation(
            mean_score=0.2,
            case_count=1,
            passed_count=0,
            judge_reliability=_evaluation(False).judge_reliability,
        )
        report = PromptTournamentReport(
            candidate_order=candidate_ids,
            reverse_order=list(reversed(candidate_ids)),
            candidates=[
                PromptTournamentCandidate(
                    candidate_id=candidate_id,
                    system_prompt=f"{candidate_id} style",
                    first_order=summary,
                    reverse_order=summary,
                    mean_score=0.2,
                )
                for candidate_id in candidate_ids
            ],
            winner_id="prompt_1",
        )
        return report, definition.model_copy(
            update={"system_prompt": "prompt_1 style"}
        )

    monkeypatch.setattr(pipeline, "LLMClient", FixtureLLM)
    monkeypatch.setattr(pipeline, "build_doc_digest", digest_stage)
    monkeypatch.setattr(pipeline, "run_intake", intake_stage)
    monkeypatch.setattr(pipeline, "assess_groundability", guard_stage)
    monkeypatch.setattr(pipeline, "generate_agent", generate_stage)
    monkeypatch.setattr(pipeline, "generate_evalset", evalgen_stage)
    monkeypatch.setattr(pipeline, "run_prompt_tournament", tournament_stage)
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
        "--budget-seconds",
        "100",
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
        "prompt_tournament.json",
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
    assert report_data["budget_usage"]["latency_limit_seconds"] == 100
    assert report_data["budget_usage"]["elapsed_seconds"] > 0
    assert report_data["prompt_tournament"]["winner_id"] == "prompt_1"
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


def test_pipeline_emits_stage_progress_and_cached_resume_events(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(_FACT, encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Build a policy assistant.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    output = tmp_path / "run"
    _configure_pipeline(monkeypatch, docs)
    events: list[dict[str, object]] = []

    pipeline.run_pipeline(
        brief,
        docs,
        output,
        auto=True,
        config_path=config,
        progress_callback=events.append,
    )

    completed = {
        event["stage"]
        for event in events
        if event["type"] == "stage" and event["status"] == "complete"
    }
    assert completed == {
        "intake",
        "guard",
        "generate",
        "evalgen",
        "prompt_tournament",
        "judge",
        "optimize",
        "report",
    }
    assert all(
        isinstance(event["duration_seconds"], float)
        and isinstance(event["tokens"], int)
        for event in events
        if event["type"] == "stage"
    )

    cached_events: list[dict[str, object]] = []
    pipeline.run_pipeline(
        brief,
        docs,
        output,
        auto=True,
        config_path=config,
        progress_callback=cached_events.append,
    )
    assert len(cached_events) == 8
    assert all(event["cached"] is True for event in cached_events)


def test_pipeline_persists_usage_when_budget_stops_a_run(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(_FACT, encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Build a policy assistant.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    output = tmp_path / "run"
    _configure_pipeline(monkeypatch, docs)

    def exhaust_budget(_brief, _digest, llm, **_kwargs):
        llm.total_tokens = 5
        llm.budget_callback(llm.total_tokens, time.monotonic())
        raise LLMBudgetExceeded("token", 5, 4)

    monkeypatch.setattr(pipeline, "run_intake", exhaust_budget)

    with pytest.raises(LLMBudgetExceeded, match="token budget exceeded"):
        pipeline.run_pipeline(
            brief,
            docs,
            output,
            auto=True,
            config_path=config,
            budget_tokens=4,
        )

    state = json.loads((output / "run_state.json").read_text(encoding="utf-8"))
    assert state["uncached_tokens"] == 5
    assert state["elapsed_seconds"] > 0


def test_human_checkpoint_precedes_generation_and_records_edits(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(_FACT, encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Build a policy assistant.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    output = tmp_path / "run"
    _configure_pipeline(monkeypatch, docs)
    original_guard = pipeline.assess_groundability
    guarded_topics: list[list[str]] = []

    def track_guard(requirements, *args, **kwargs):
        guarded_topics.append(requirements.must_answer.copy())
        return original_guard(requirements, *args, **kwargs)

    generated_requirements: list[Requirements] = []
    original_generate = pipeline.generate_agent

    def track_generation(_brief, requirements, *_args, **_kwargs):
        generated_requirements.append(requirements)
        return original_generate(_brief, requirements, *_args, **_kwargs)

    monkeypatch.setattr(pipeline, "assess_groundability", track_guard)
    monkeypatch.setattr(pipeline, "generate_agent", track_generation)

    report = pipeline.run_pipeline(
        brief,
        docs,
        output,
        auto=True,
        config_path=config,
        human_checkpoint=True,
        requirements_approver=lambda requirements, _groundability: (
            requirements.model_copy(
                update={
                    "tone": "Formal",
                    "must_answer": ["Updated leave allowance requirement."],
                }
            )
        ),
    )

    assert guarded_topics == [[_FACT], ["Updated leave allowance requirement."]]
    assert generated_requirements[0].tone == "Formal"
    assert generated_requirements[0].must_answer == ["Updated leave allowance requirement."]
    assert report.human_checkpoint is not None
    assert report.human_checkpoint.edited_fields == ["tone", "must_answer"]
    assert report.requirements.must_answer == ["Updated leave allowance requirement."]
    assert "Human checkpoint" in (output / "report.md").read_text(encoding="utf-8")


def test_edited_checkpoint_invalidates_stale_generated_artifacts(tmp_path):
    downstream = [
        "agent.yaml",
        "evalset.json",
        "prompt_tournament.json",
        "optimization.json",
        "judge_report.json",
        "scorecard.json",
        "report.json",
        "report.md",
    ]
    for name in downstream:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("stale", encoding="utf-8")
    iterations = tmp_path / "iterations"
    iterations.mkdir()
    (iterations / "iter_1.json").write_text("stale", encoding="utf-8")
    state_path = tmp_path / "run_state.json"
    state = PipelineState(
        uncached_tokens=11,
        completed_stages=[
            "digest",
            "intake",
            "groundability",
            "generate",
            "evalgen",
            "optimize",
        ],
    )

    pipeline._invalidate_checkpoint_downstream(tmp_path, state, state_path)

    assert all(not (tmp_path / name).exists() for name in downstream)
    assert not (iterations / "iter_1.json").exists()
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["uncached_tokens"] == 11
    assert persisted["completed_stages"] == ["digest", "intake", "groundability"]


def test_run_cli_exposes_human_checkpoint_flag(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(_FACT, encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Build a policy assistant.", encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    output = tmp_path / "run"
    _configure_pipeline(monkeypatch, docs)
    monkeypatch.setattr(cli_module.click, "edit", lambda text, **_kwargs: text)

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--brief",
            str(brief),
            "--docs",
            str(docs),
            "--out",
            str(output),
            "--auto",
            "--human-checkpoint",
            "--config",
            str(config),
        ],
        input="y\n",
    )

    assert result.exit_code == 0, result.output
    report_data = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report_data["human_checkpoint"]["edited_fields"] == []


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
