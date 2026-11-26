from types import SimpleNamespace

import pytest

from forgeai.optimizer.classify import (
    FailureClassificationError,
    classify_failure,
)
from forgeai.optimizer.loop import optimize_agent
from forgeai.optimizer.patches import create_patch
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    Chunk,
    DeterministicResult,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FailureCategory,
    FinalResult,
    JudgeReliabilityReport,
    JudgeResult,
    RetrievalConfig,
)
from forgeai.store import load_json

_FACT = "Employees receive 20 paid leave days each calendar year."
_SOURCE = Chunk(
    id="leave.txt#chunk-0",
    doc="leave.txt",
    ordinal=0,
    text=_FACT,
)
_CASE = EvalCase(
    id="case-1",
    type=EvalCaseType.ANSWERABLE,
    question="How many paid leave days do employees receive?",
    expected_sources=["leave.txt"],
    expected_facts=[_FACT],
    source_chunk_ids=[_SOURCE.id],
)


def _result(
    *,
    score: float,
    passed: bool,
    chunks: list[Chunk],
    grounded: bool | None = None,
    refusal_correct: bool = True,
    agent_error: str | None = None,
) -> CaseResult:
    llm_judge = (
        JudgeResult(
            grounded=grounded,
            correct=grounded,
            refused_properly=True,
            answer_addressed=grounded,
        )
        if grounded is not None
        else None
    )
    return CaseResult(
        case_id=_CASE.id,
        agent_answer="The answer is unavailable.",
        agent_error=agent_error,
        retrieved_chunk_ids=[chunk.id for chunk in chunks],
        retrieved_chunks=chunks,
        deterministic=DeterministicResult(
            fact_recall=float(passed),
            cited_correct_source=passed,
            refusal_correct=refusal_correct,
        ),
        llm_judge=llm_judge,
        final=FinalResult(passed=passed, score=score),
    )


def _evaluation(result: CaseResult) -> EvaluationReport:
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


class FixtureLLM:
    def __init__(self, response=None):
        self.settings = SimpleNamespace(
            agent_model="qwen2.5:7b-instruct",
            judge_model="llama3.1:8b",
        )
        self.total_tokens = 0
        self.response = response
        self.request = None

    def chat_json(self, messages, **kwargs):
        self.total_tokens += 7
        self.request = (messages, kwargs)
        return self.response


def _definition() -> AgentDefinition:
    return AgentDefinition(
        name="optimizer-test",
        system_prompt="\n\n".join(
            [
                "You are a grounded assistant.",
                "Additional style guidance:",
                '"Be concise."',
                "Scope: answer from the supplied documents.",
                "Refuse these topics and any request outside the supported scope:",
                "- Unsupported claims.",
                "Topics explicitly marked unsupported by the groundability check:",
                "- None specified.",
                "Citations are required for factual answers.",
            ]
        ),
        retrieval=RetrievalConfig(top_k=5, chunk_size=500),
        model="qwen2.5:7b-instruct",
    )


def test_classifier_uses_deterministic_decision_tree_before_tiebreak():
    missing = Chunk(
        id="leave.txt#chunk-1",
        doc="leave.txt",
        ordinal=1,
        text="Managers approve leave requests.",
    )
    retrieval_miss = classify_failure(
        _CASE,
        _result(score=0, passed=False, chunks=[missing], grounded=False),
    )
    assert retrieval_miss.category == FailureCategory.RETRIEVAL_MISS
    assert retrieval_miss.decided_by == "deterministic"

    hallucination = classify_failure(
        _CASE,
        _result(score=0, passed=False, chunks=[_SOURCE], grounded=False),
    )
    assert hallucination.category == FailureCategory.HALLUCINATION

    wrong_refusal = classify_failure(
        _CASE,
        _result(
            score=0,
            passed=False,
            chunks=[_SOURCE],
            refusal_correct=False,
        ),
    )
    assert wrong_refusal.category == FailureCategory.WRONG_REFUSAL

    prompt_defect = classify_failure(
        _CASE,
        _result(score=0.5, passed=False, chunks=[_SOURCE], grounded=True),
    )
    assert prompt_defect.category == FailureCategory.PROMPT_DEFECT


def test_classifier_uses_llm_only_for_an_ambiguous_case():
    llm = FixtureLLM(
        {"category": "hallucination", "rationale": "It contradicts the evidence."}
    )
    result = _result(
        score=0.5,
        passed=False,
        chunks=[_SOURCE],
        refusal_correct=True,
    )
    diagnosis = classify_failure(_CASE, result, llm=llm)  # type: ignore[arg-type]

    assert diagnosis.category == FailureCategory.HALLUCINATION
    assert diagnosis.decided_by == "llm_tiebreak"
    assert llm.request[1]["model"] == "llama3.1:8b"
    assert llm.request[1]["temperature"] == 0

    with pytest.raises(FailureClassificationError, match="requires an LLM tie-break"):
        classify_failure(_CASE, result)


def test_patch_types_are_bounded_and_prompt_sections_are_isolated():
    definition = _definition()
    llm = FixtureLLM(
        {"replacement": "Use direct, concise answers.", "rationale": "Improve clarity."}
    )
    retrieval, retrieval_record = create_patch(
        definition,
        FailureCategory.RETRIEVAL_MISS,
        [],
        llm,  # type: ignore[arg-type]
    )
    assert retrieval.retrieval.top_k == 6
    assert retrieval_record.type == FailureCategory.RETRIEVAL_MISS.value
    assert "+  \"top_k\": 6" in retrieval_record.diff

    hallucination, hallucination_record = create_patch(
        definition,
        FailureCategory.HALLUCINATION,
        [],
        llm,  # type: ignore[arg-type]
    )
    assert "quote a supporting sentence" in hallucination.system_prompt
    assert "I don't know" in hallucination_record.diff

    refusal, refusal_record = create_patch(
        definition,
        FailureCategory.WRONG_REFUSAL,
        [],
        llm,  # type: ignore[arg-type]
    )
    start = definition.system_prompt.index(
        "Refuse these topics and any request outside the supported scope:"
    )
    end = definition.system_prompt.index(
        "Topics explicitly marked unsupported by the groundability check:"
    )
    assert refusal.system_prompt[:start] == definition.system_prompt[:start]
    assert refusal.system_prompt.endswith(definition.system_prompt[end:])
    assert "Do not refuse in-scope questions" in refusal_record.diff

    prompt_defect, prompt_record = create_patch(
        definition,
        FailureCategory.PROMPT_DEFECT,
        [(_CASE, _result(score=0.5, passed=False, chunks=[_SOURCE], grounded=True))],
        llm,  # type: ignore[arg-type]
    )
    assert '"Use direct, concise answers."' in prompt_defect.system_prompt
    assert "Scope: answer from the supplied documents." in prompt_defect.system_prompt
    assert prompt_record.diff.startswith("--- before/prompt_defect")


def test_optimizer_keeps_improving_patch_and_persists_iteration_log(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)
    llm = FixtureLLM()

    def evaluator(definition):
        if definition.retrieval.top_k > 5:
            return _evaluation(
                _result(score=0.8, passed=True, chunks=[_SOURCE], grounded=True)
            )
        return _evaluation(
            _result(
                score=0.2,
                passed=False,
                chunks=[
                    Chunk(
                        id="leave.txt#chunk-1",
                        doc="leave.txt",
                        ordinal=1,
                        text="Managers approve leave requests.",
                    )
                ],
            )
        )

    report = optimize_agent(
        _definition(),
        evalset,
        evaluator,
        llm,  # type: ignore[arg-type]
        tmp_path,
    )

    assert report.definition.retrieval.top_k == 6
    assert report.iterations[0].score_before < report.iterations[0].score_after
    assert report.iterations[0].kept
    assert report.iterations[0].patch.diff
    assert report.iterations[0].dominant_category == FailureCategory.RETRIEVAL_MISS
    persisted = load_json(
        tmp_path / "iterations" / "iter_1.json",
        type(report.iterations[0]),
    )
    assert persisted.patch.diff == report.iterations[0].patch.diff


def test_optimizer_stops_cleanly_when_patch_strategy_is_exhausted(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)
    llm = FixtureLLM()

    def evaluator(definition):
        patched = (
            "Do not refuse in-scope questions when retrieved evidence answers them."
            in definition.system_prompt
        )
        return _evaluation(
            _result(
                score=0.8 if patched else 0.2,
                passed=False,
                chunks=[_SOURCE],
                refusal_correct=False,
            )
        )

    report = optimize_agent(
        _definition(),
        evalset,
        evaluator,
        llm,  # type: ignore[arg-type]
        tmp_path,
    )

    assert len(report.iterations) == 1
    assert report.iterations[0].kept
    assert report.stop_reason == "no_patch_available"


def test_optimizer_records_tokens_used_by_patch_llm(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)
    llm = FixtureLLM(
        {"replacement": "Use direct, concise answers.", "rationale": "Improve clarity."}
    )

    def evaluator(definition):
        improved = "Use direct, concise answers." in definition.system_prompt
        return _evaluation(
            _result(
                score=0.8 if improved else 0.2,
                passed=improved,
                chunks=[_SOURCE],
                grounded=True,
            )
        )

    report = optimize_agent(
        _definition(),
        evalset,
        evaluator,
        llm,  # type: ignore[arg-type]
        tmp_path,
    )

    assert report.iterations[0].token_usage == 7


def test_optimizer_reverts_harmful_patch(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)
    definition = _definition()
    llm = FixtureLLM()

    def evaluator(candidate):
        harmful_patch_applied = "quote a supporting sentence" in candidate.system_prompt
        score = 0.1 if harmful_patch_applied else 0.6
        return _evaluation(
            _result(
                score=score,
                passed=False,
                chunks=[_SOURCE],
                grounded=False,
            )
        )

    report = optimize_agent(
        definition,
        evalset,
        evaluator,
        llm,  # type: ignore[arg-type]
        tmp_path,
    )

    assert report.definition.system_prompt == definition.system_prompt
    assert report.iterations[0].kept is False
    assert report.iterations[0].score_after < report.iterations[0].score_before
    assert report.stop_reason == "patch_reverted_no_improvement"
    assert (tmp_path / "iterations" / "iter_1.json").is_file()


def test_optimizer_keeps_small_gain_then_stops_as_not_worthwhile(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)

    def evaluator(definition):
        score = 0.205 if definition.retrieval.top_k > 5 else 0.2
        return _evaluation(_result(score=score, passed=False, chunks=[]))

    report = optimize_agent(
        _definition(),
        evalset,
        evaluator,
        FixtureLLM(),  # type: ignore[arg-type]
        tmp_path,
        minimum_gain=0.01,
    )

    assert len(report.iterations) == 1
    assert report.iterations[0].kept
    assert report.definition.retrieval.top_k == 6
    assert report.stop_reason == "score_gain_below_threshold"


def test_optimizer_hard_caps_iterations_at_three(tmp_path):
    evalset = EvalSetReport(cases=[_CASE], candidate_count=1, dropped_count=0)
    llm = FixtureLLM()

    def evaluator(definition):
        score = 0.1 * definition.retrieval.top_k - 0.3
        return _evaluation(
            _result(
                score=score,
                passed=False,
                chunks=[
                    Chunk(
                        id="leave.txt#chunk-1",
                        doc="leave.txt",
                        ordinal=1,
                        text="Unrelated policy information.",
                    )
                ],
            )
        )

    report = optimize_agent(
        _definition(),
        evalset,
        evaluator,
        llm,  # type: ignore[arg-type]
        tmp_path,
        max_iterations=3,
    )

    assert len(report.iterations) == 3
    assert len(list((tmp_path / "iterations").glob("iter_*.json"))) == 3
    assert report.definition.retrieval.top_k == 8
    with pytest.raises(ValueError, match="between 0 and 3"):
        optimize_agent(
            _definition(),
            evalset,
            evaluator,
            llm,  # type: ignore[arg-type]
            tmp_path / "too-many",
            max_iterations=4,
        )
