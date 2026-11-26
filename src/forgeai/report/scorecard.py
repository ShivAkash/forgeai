"""Build typed scorecards and explain remaining evaluation failures."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from forgeai.schemas import (
    AgentDefinition,
    BudgetUsage,
    EvalCase,
    EvalSetReport,
    EvaluationReport,
    FailureCategory,
    FailureDiagnosis,
    IterationCaseScore,
    IterationScorecard,
    OptimizationReport,
    RemainingFailure,
    Requirements,
    GroundabilityReport,
    RunReport,
    ScoreGroup,
    ScorecardReport,
)


KNOWN_LIMITATIONS = [
    "Token budgets stop further model requests after a response crosses the "
    "limit; one in-flight response may exceed the configured total.",
    "Latency budgets stop work at model-request boundaries; one in-flight "
    "request may exceed the configured duration.",
    "A resumed run reuses completed artifacts; use --force after changing inputs.",
    "Token usage for a stage interrupted before its checkpoint is saved may be "
    "under-reported after resume.",
    "Elapsed time for a stage interrupted before its checkpoint is saved may be "
    "under-reported after resume.",
    "Failure-category breakdowns compare cases using the classification at the "
    "start of each optimizer iteration.",
]


def build_scorecard(optimization: OptimizationReport) -> ScorecardReport:
    iterations = [
        IterationScorecard(
            iteration=log.iteration,
            score_before=log.score_before,
            score_after=log.score_after,
            case_count=len(log.case_scores_before),
            passed_before=sum(item.passed for item in log.case_scores_before),
            passed_after=sum(item.passed for item in log.case_scores_after),
            token_usage=log.token_usage,
            latency_seconds=log.latency_seconds,
            kept=log.kept,
            patch=log.patch,
            failures_addressed=log.failures_addressed,
            before_breakdown=_aggregate(log.case_scores_before),
            after_breakdown=_aggregate(log.case_scores_after),
        )
        for log in optimization.iterations
    ]
    final_scores = [
        result.final.score for result in optimization.evaluation.case_results
    ]
    final_score = sum(final_scores) / len(final_scores) if final_scores else 0
    initial_cases = (
        optimization.iterations[0].case_scores_before
        if optimization.iterations
        else []
    )
    final_cases = optimization.evaluation.case_results
    return ScorecardReport(
        initial_score=iterations[0].score_before if iterations else final_score,
        final_score=final_score,
        case_count=len(final_cases),
        initial_passed=(
            sum(item.passed for item in initial_cases)
            if initial_cases
            else sum(item.final.passed for item in final_cases)
        ),
        final_passed=sum(item.final.passed for item in final_cases),
        iterations=iterations,
    )


def build_remaining_failures(
    evalset: EvalSetReport,
    evaluation: EvaluationReport,
    diagnoses: list[FailureDiagnosis],
) -> list[RemainingFailure]:
    cases = {case.id: case for case in evalset.cases}
    diagnosis_by_id = {diagnosis.case_id: diagnosis for diagnosis in diagnoses}
    remaining: list[RemainingFailure] = []
    for result in evaluation.case_results:
        if result.final.passed:
            continue
        case = cases[result.case_id]
        diagnosis = diagnosis_by_id[result.case_id]
        remaining.append(
            RemainingFailure(
                case_id=case.id,
                case_type=case.type,
                category=diagnosis.category,
                question=case.question,
                cause=_plain_language_cause(case, result.agent_error, diagnosis),
                rationale=diagnosis.rationale,
                agent_answer=result.agent_answer,
                expected_facts=case.expected_facts,
                retrieved_chunk_ids=result.retrieved_chunk_ids,
            )
        )
    return remaining


def build_run_report(
    *,
    requirements: Requirements,
    groundability: GroundabilityReport,
    definition: AgentDefinition,
    optimization: OptimizationReport,
    remaining_failures: list[RemainingFailure],
    budget_usage: BudgetUsage,
) -> RunReport:
    return RunReport(
        requirements=requirements,
        groundability=groundability,
        definition=definition,
        scorecard=build_scorecard(optimization),
        remaining_failures=remaining_failures,
        judge_reliability=optimization.evaluation.judge_reliability,
        budget_usage=budget_usage,
        known_limitations=list(KNOWN_LIMITATIONS),
    )


def _aggregate(scores: list[IterationCaseScore]) -> list[ScoreGroup]:
    grouped: dict[
        tuple[Literal["case_type", "failure_category"], str],
        list[IterationCaseScore],
    ] = defaultdict(list)
    for item in scores:
        grouped[("case_type", item.case_type.value)].append(item)
        grouped[
            (
                "failure_category",
                item.failure_category.value if item.failure_category else "unclassified",
            )
        ].append(item)

    groups: list[ScoreGroup] = []
    for (dimension, value), items in sorted(grouped.items()):
        groups.append(
            ScoreGroup(
                dimension=dimension,
                value=value,
                case_count=len(items),
                passed_count=sum(item.passed for item in items),
                mean_score=sum(item.score for item in items) / len(items),
            )
        )
    return groups


def _plain_language_cause(
    case: EvalCase,
    agent_error: str | None,
    diagnosis: FailureDiagnosis,
) -> str:
    if agent_error:
        return f"The agent could not produce a valid response: {agent_error}"
    if diagnosis.category == FailureCategory.RETRIEVAL_MISS:
        return (
            "The retrieved passages did not contain enough of the expected "
            "evidence to answer this question."
        )
    if diagnosis.category == FailureCategory.HALLUCINATION:
        return (
            "The answer included a claim that the retrieved evidence did not "
            "support or contradicted."
        )
    if diagnosis.category == FailureCategory.WRONG_REFUSAL:
        return (
            "The agent's refusal behavior did not match whether this test "
            "expects an answer or a refusal."
        )
    if case.expected_facts:
        return (
            "The evidence was available, but the answer did not satisfy the "
            "question or its required facts."
        )
    return "The answer did not follow the case's instructions or output contract."
