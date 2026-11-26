"""Bounded critic-optimizer loop with persisted attempts and patch rollback."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from forgeai.llm import LLMClient
from forgeai.optimizer.classify import FailureClassificationError, classify_failure
from forgeai.optimizer.patches import (
    PatchApplicationError,
    PatchUnavailableError,
    create_patch,
)
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    EvalSetReport,
    EvaluationReport,
    FailureCategory,
    FailureDiagnosis,
    IterationCaseScore,
    IterationLog,
    OptimizationReport,
)
from forgeai.store import save_json

logger = logging.getLogger(__name__)

Evaluator = Callable[[AgentDefinition], EvaluationReport]
_CATEGORY_ORDER = (
    FailureCategory.RETRIEVAL_MISS,
    FailureCategory.HALLUCINATION,
    FailureCategory.WRONG_REFUSAL,
    FailureCategory.PROMPT_DEFECT,
)


class OptimizationError(ValueError):
    """Raised when an optimizer run cannot be evaluated safely."""


def optimize_agent(
    definition: AgentDefinition,
    evalset: EvalSetReport,
    evaluator: Evaluator,
    llm: LLMClient,
    output_dir: Path | str,
    *,
    max_iterations: int = 3,
    minimum_gain: float = 0.01,
) -> OptimizationReport:
    if not 0 <= max_iterations <= 3:
        raise ValueError("max_iterations must be between 0 and 3.")
    if minimum_gain < 0:
        raise ValueError("minimum_gain must not be negative.")
    if not evalset.cases:
        raise OptimizationError("Cannot optimize an empty evaluation set.")

    case_by_id = {case.id: case for case in evalset.cases}
    current_definition = definition
    current_evaluation = evaluator(current_definition)
    current_score = _mean_score(current_evaluation)
    iteration_dir = Path(output_dir) / "iterations"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    iteration_logs: list[IterationLog] = []
    stop_reason = "max_iterations_reached"

    for iteration in range(1, max_iterations + 1):
        started = time.monotonic()
        token_usage_before = llm.total_tokens
        failures = [
            result for result in current_evaluation.case_results if not result.final.passed
        ]
        if not failures:
            stop_reason = "no_failures"
            break
        diagnoses: list[FailureDiagnosis] = []
        for result in failures:
            try:
                diagnoses.append(
                    classify_failure(
                        case_by_id[result.case_id],
                        result,
                        llm=llm,
                    )
                )
            except FailureClassificationError as exc:
                logger.warning(
                    "Failure tie-break failed for case_id=%s, falling back to prompt_defect: %s",
                    result.case_id,
                    exc,
                )
                diagnoses.append(
                    FailureDiagnosis(
                        case_id=result.case_id,
                        category=FailureCategory.PROMPT_DEFECT,
                        rationale="Deterministic fallback after LLM tie-break failure.",
                        decided_by="deterministic",
                    )
                )
        category_counts = Counter(diagnosis.category for diagnosis in diagnoses)
        dominant_category = max(
            _CATEGORY_ORDER,
            key=lambda category: category_counts.get(category, 0),
        )
        addressed_diagnoses = [
            diagnosis
            for diagnosis in diagnoses
            if diagnosis.category == dominant_category
        ]
        result_by_id = {result.case_id: result for result in failures}
        addressed = [
            (case_by_id[diagnosis.case_id], result_by_id[diagnosis.case_id])
            for diagnosis in addressed_diagnoses
        ]
        category_by_case = {
            diagnosis.case_id: diagnosis.category for diagnosis in diagnoses
        }

        try:
            candidate_definition, patch = create_patch(
                current_definition,
                dominant_category,
                addressed,
                llm,
            )
        except (PatchUnavailableError, PatchApplicationError) as exc:
            stop_reason = "no_patch_available"
            logger.info(
                "Optimizer stopped iteration=%d reason=%s",
                iteration,
                exc,
            )
            break
        candidate_evaluation = evaluator(candidate_definition)
        candidate_score = _mean_score(candidate_evaluation)
        improved = candidate_score > current_score
        iteration_log = IterationLog(
            iteration=iteration,
            patch=patch,
            dominant_category=dominant_category,
            classifications=diagnoses,
            failures_addressed=[case.id for case, _result in addressed],
            score_before=current_score,
            score_after=candidate_score,
            kept=improved,
            case_scores_before=_case_scores(
                current_evaluation,
                case_by_id,
                category_by_case,
            ),
            case_scores_after=_case_scores(
                candidate_evaluation,
                case_by_id,
                category_by_case,
            ),
            token_usage=llm.total_tokens - token_usage_before,
            latency_seconds=time.monotonic() - started,
        )
        save_json(iteration_dir / f"iter_{iteration}.json", iteration_log)
        iteration_logs.append(iteration_log)
        logger.info(
            "Optimizer iteration=%d dominant_category=%s score_before=%.4f "
            "score_after=%.4f kept=%s",
            iteration,
            dominant_category.value,
            current_score,
            candidate_score,
            improved,
        )

        if not improved:
            stop_reason = "patch_reverted_no_improvement"
            break
        gain = candidate_score - current_score
        current_definition = candidate_definition
        current_evaluation = candidate_evaluation
        current_score = candidate_score
        if gain < minimum_gain:
            stop_reason = "score_gain_below_threshold"
            break
    else:
        if not any(
            not result.final.passed
            for result in current_evaluation.case_results
        ):
            stop_reason = "no_failures"

    return OptimizationReport(
        definition=current_definition,
        evaluation=current_evaluation,
        iterations=iteration_logs,
        stop_reason=stop_reason,
    )


def _mean_score(evaluation: EvaluationReport) -> float:
    if not evaluation.case_results:
        raise OptimizationError("Evaluator returned no case results.")
    return sum(result.final.score for result in evaluation.case_results) / len(
        evaluation.case_results
    )


def _case_scores(
    evaluation: EvaluationReport,
    case_by_id: dict[str, EvalCase],
    category_by_case: dict[str, FailureCategory],
) -> list[IterationCaseScore]:
    return [
        IterationCaseScore(
            case_id=result.case_id,
            case_type=case_by_id[result.case_id].type,
            failure_category=category_by_case.get(
                result.case_id, result.failure_category
            ),
            score=result.final.score,
            passed=result.final.passed,
        )
        for result in evaluation.case_results
    ]
