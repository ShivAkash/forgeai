"""Compare a regenerated agent against a saved evaluation baseline."""

from __future__ import annotations

from forgeai.schemas import (
    CaseResult,
    EvaluationReport,
    RegressionCaseChange,
    RegressionReport,
)


class RegressionError(ValueError):
    """Raised when baseline and current evaluations cannot be compared."""


def build_regression_report(
    baseline: EvaluationReport,
    current: EvaluationReport,
) -> RegressionReport:
    baseline_by_id = _results_by_case(baseline, "baseline")
    current_by_id = _results_by_case(current, "current")
    if baseline_by_id.keys() != current_by_id.keys():
        missing = sorted(baseline_by_id.keys() - current_by_id.keys())
        unexpected = sorted(current_by_id.keys() - baseline_by_id.keys())
        raise RegressionError(
            "Evaluations must cover the same cases. "
            f"Missing from current: {missing}; unexpected in current: {unexpected}."
        )

    changes = [
        RegressionCaseChange(
            case_id=case_id,
            baseline_score=baseline_result.final.score,
            current_score=current_by_id[case_id].final.score,
            score_delta=current_by_id[case_id].final.score - baseline_result.final.score,
            baseline_passed=baseline_result.final.passed,
            current_passed=current_by_id[case_id].final.passed,
            regressed=baseline_result.final.passed
            and not current_by_id[case_id].final.passed,
            improved=not baseline_result.final.passed
            and current_by_id[case_id].final.passed,
        )
        for case_id, baseline_result in baseline_by_id.items()
    ]
    baseline_scores = [result.final.score for result in baseline_by_id.values()]
    current_scores = [result.final.score for result in current_by_id.values()]
    baseline_passed = sum(result.final.passed for result in baseline_by_id.values())
    current_passed = sum(result.final.passed for result in current_by_id.values())
    case_count = len(changes)
    baseline_mean = sum(baseline_scores) / case_count
    current_mean = sum(current_scores) / case_count
    return RegressionReport(
        baseline_mean_score=baseline_mean,
        current_mean_score=current_mean,
        net_score_delta=current_mean - baseline_mean,
        case_count=case_count,
        baseline_passed=baseline_passed,
        current_passed=current_passed,
        case_changes=changes,
        regressions=[change.case_id for change in changes if change.regressed],
        improvements=[change.case_id for change in changes if change.improved],
        evaluation=current,
    )


def _results_by_case(
    evaluation: EvaluationReport,
    label: str,
) -> dict[str, CaseResult]:
    if not evaluation.case_results:
        raise RegressionError(f"The {label} evaluation has no case results.")
    results = {result.case_id: result for result in evaluation.case_results}
    if len(results) != len(evaluation.case_results):
        raise RegressionError(f"The {label} evaluation contains duplicate case IDs.")
    return results
