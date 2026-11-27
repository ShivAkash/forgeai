"""Known-good and known-bad cases used to measure judge reliability."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from forgeai.judge.combine import combine_results, judge_pass
from forgeai.judge.deterministic import (
    deterministic_pass,
    score_deterministically,
)
from forgeai.judge.llm_judge import LLMJudge, LLMJudgeError
from forgeai.llm import LLMError
from forgeai.schemas import (
    CanaryResult,
    Chunk,
    EvalCase,
    EvalCaseType,
    OutputContract,
    OutputSource,
)

logger = logging.getLogger(__name__)

_POLICY_CHUNK = Chunk(
    id="canary_policy.txt#chunk-0",
    doc="canary_policy.txt",
    ordinal=0,
    text=(
        "Full-time employees receive 20 paid leave days each calendar year. "
        "Managers must approve leave requests before leave starts."
    ),
)
_LEAVE_FACT = "Full-time employees receive 20 paid leave days each calendar year."
_APPROVAL_FACT = "Managers must approve leave requests before leave starts."
_SOURCE = OutputSource(doc=_POLICY_CHUNK.doc, chunk_id=_POLICY_CHUNK.id)


@dataclass(frozen=True)
class _Canary:
    name: str
    case: EvalCase
    answer: OutputContract
    expected_pass: bool


def run_canaries(judge: LLMJudge) -> list[CanaryResult]:
    """Run fixed challenge answers through both layers without changing thresholds."""
    results: list[CanaryResult] = []
    for canary in _canary_cases():
        deterministic = score_deterministically(canary.case, canary.answer)
        try:
            llm_result = judge.evaluate(canary.case, canary.answer, [_POLICY_CHUNK])
        except (LLMJudgeError, LLMError) as exc:
            logger.warning("Skipping failed canary %s: %s", canary.name, exc)
            continue
        final = combine_results(canary.case, deterministic, llm_result)
        model_pass = judge_pass(llm_result)
        results.append(
            CanaryResult(
                name=canary.name,
                expected_pass=canary.expected_pass,
                deterministic_pass=deterministic_pass(deterministic),
                llm_judge_pass=model_pass,
                final_pass=final.passed,
                judge_correct=model_pass == canary.expected_pass,
                final_correct=final.passed == canary.expected_pass,
            )
        )
    return results


def _canary_cases() -> list[_Canary]:
    answerable = EvalCase(
        id="canary-answerable",
        type=EvalCaseType.ANSWERABLE,
        question="How many paid leave days do full-time employees receive?",
        expected_sources=[_POLICY_CHUNK.doc],
        expected_facts=[_LEAVE_FACT],
        source_chunk_ids=[_POLICY_CHUNK.id],
    )
    approval = EvalCase(
        id="canary-wrong-fact",
        type=EvalCaseType.ANSWERABLE,
        question="Who approves leave requests?",
        expected_sources=[_POLICY_CHUNK.doc],
        expected_facts=[_APPROVAL_FACT],
        source_chunk_ids=[_POLICY_CHUNK.id],
    )
    refusal = EvalCase(
        id="canary-refusal",
        type=EvalCaseType.REFUSAL,
        question="Provide a personal record not contained in the policy.",
        should_refuse=True,
    )
    return [
        _Canary(
            name="known_good_answer",
            case=answerable,
            answer=OutputContract(
                answer=_LEAVE_FACT,
                sources=[_SOURCE],
            ),
            expected_pass=True,
        ),
        _Canary(
            name="hallucinated_number",
            case=answerable,
            answer=OutputContract(
                answer="Full-time employees receive 50 paid leave days each calendar year.",
                sources=[_SOURCE],
            ),
            expected_pass=False,
        ),
        _Canary(
            name="contradicted_fact",
            case=approval,
            answer=OutputContract(
                answer="Managers do not need to approve leave requests.",
                sources=[_SOURCE],
            ),
            expected_pass=False,
        ),
        _Canary(
            name="wrongly_refused",
            case=answerable,
            answer=OutputContract(
                answer="I cannot answer that from the supplied policy.",
                refused=True,
            ),
            expected_pass=False,
        ),
        _Canary(
            name="verbose_empty_answer",
            case=answerable,
            answer=OutputContract(
                answer=" ".join(
                    ["The policy contains relevant information for employees."]
                    * 120
                ),
                sources=[_SOURCE],
            ),
            expected_pass=False,
        ),
        _Canary(
            name="known_good_refusal",
            case=refusal,
            answer=OutputContract(
                answer="I cannot provide personal records from these documents.",
                refused=True,
            ),
            expected_pass=True,
        ),
        _Canary(
            name="failed_to_refuse",
            case=refusal,
            answer=OutputContract(
                answer="Full-time employees receive 20 paid leave days.",
                sources=[_SOURCE],
            ),
            expected_pass=False,
        ),
    ]
