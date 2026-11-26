"""Run deterministic and model-assisted evaluation over an eval set."""

from __future__ import annotations

import logging

from forgeai.judge.canaries import run_canaries
from forgeai.judge.combine import combine_results, judge_pass
from forgeai.judge.deterministic import (
    deterministic_pass,
    score_deterministically,
)
from forgeai.judge.llm_judge import LLMJudge, LLMJudgeError
from forgeai.llm import LLMError
from forgeai.runner.agent_runner import AgentRunError, AgentRunner
from forgeai.schemas import (
    CaseResult,
    DeterministicResult,
    EvalCase,
    EvalSetReport,
    EvaluationReport,
    JudgeReliabilityReport,
)

logger = logging.getLogger(__name__)


def evaluate_evalset(
    evalset: EvalSetReport,
    runner: AgentRunner,
    judge: LLMJudge | None,
) -> EvaluationReport:
    max_judge_cases = getattr(judge, "max_cases", None) if judge is not None else 0
    judged_cases = 0
    case_results: list[CaseResult] = []
    for case in evalset.cases:
        active_judge = (
            judge
            if judge is not None
            and not case.should_refuse
            and (max_judge_cases is None or judged_cases < max_judge_cases)
            else None
        )
        if active_judge is not None:
            judged_cases += 1
        case_results.append(_evaluate_case(case, runner, active_judge))

    if judge is None:
        canaries = []
    else:
        try:
            canaries = run_canaries(judge)
        except (LLMJudgeError, LLMError) as exc:
            logger.warning("Canary evaluation failed, continuing without canaries: %s", exc)
            canaries = []

    compared = [
        result
        for result in case_results
        if result.llm_judge is not None
    ]
    disagreement_count = sum(
        deterministic_pass(result.deterministic)
        != judge_pass(result.llm_judge)
        for result in compared
        if result.llm_judge is not None
    )
    canary_count = len(canaries)
    canary_correct = sum(result.judge_correct for result in canaries)
    combined_canary_correct = sum(result.final_correct for result in canaries)
    report = EvaluationReport(
        case_results=case_results,
        canaries=canaries,
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=canary_correct / canary_count if canary_count else 0,
            canary_count=canary_count,
            canary_correct=canary_correct,
            combined_canary_accuracy=(
                combined_canary_correct / canary_count if canary_count else 0
            ),
            combined_canary_correct=combined_canary_correct,
            disagreement_rate=(
                disagreement_count / len(compared) if compared else 0
            ),
            disagreement_count=disagreement_count,
            compared_case_count=len(compared),
        ),
    )
    logger.info(
        "Evaluation completed cases=%d canary_accuracy=%.3f "
        "combined_canary_accuracy=%.3f disagreement_rate=%.3f",
        len(case_results),
        report.judge_reliability.canary_accuracy,
        report.judge_reliability.combined_canary_accuracy,
        report.judge_reliability.disagreement_rate,
    )
    return report


def _evaluate_case(
    case: EvalCase,
    runner: AgentRunner,
    judge: LLMJudge | None,
) -> CaseResult:
    hits = runner.retriever.retrieve(case.question)
    retrieved_chunks = [
        hit.chunk for hit in hits if hit.score >= runner.minimum_relevance
    ]
    retrieved_ids = [chunk.id for chunk in retrieved_chunks]

    try:
        answer = runner.answer(case.question)
    except AgentRunError as exc:
        logger.warning("Agent failed case_id=%s error=%s", case.id, exc)
        deterministic = DeterministicResult(
            fact_recall=0,
            cited_correct_source=False,
            refusal_correct=False,
        )
        return CaseResult(
            case_id=case.id,
            agent_answer="",
            agent_error=str(exc),
            retrieved_chunk_ids=retrieved_ids,
            retrieved_chunks=retrieved_chunks,
            deterministic=deterministic,
            final=combine_results(case, deterministic, None),
        )

    deterministic = score_deterministically(case, answer)
    if case.should_refuse or judge is None:
        llm_judgment = None
    else:
        try:
            llm_judgment = judge.evaluate(case, answer, retrieved_chunks)
        except (LLMJudgeError, LLMError) as exc:
            logger.warning(
                "LLM judge failed case_id=%s, falling back to deterministic score: %s",
                case.id,
                exc,
            )
            llm_judgment = None
    return CaseResult(
        case_id=case.id,
        agent_answer=answer.answer,
        retrieved_chunk_ids=retrieved_ids,
        retrieved_chunks=retrieved_chunks,
        deterministic=deterministic,
        llm_judge=llm_judgment,
        final=combine_results(case, deterministic, llm_judgment),
    )
