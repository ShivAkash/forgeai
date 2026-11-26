"""Compare factory and human-authored agents on the same evaluation cases."""

from __future__ import annotations

from forgeai.schemas import (
    AgentDefinition,
    BaselineAgentScore,
    BaselineCaseComparison,
    BaselineComparisonReport,
    CaseResult,
    EvaluationReport,
)


class BaselineComparisonError(ValueError):
    """Raised when factory and human evaluations are not comparable."""


def build_baseline_comparison(
    factory_definition: AgentDefinition,
    factory_evaluation: EvaluationReport,
    human_definition: AgentDefinition,
    human_evaluation: EvaluationReport,
) -> BaselineComparisonReport:
    factory_by_id = _index_results(factory_evaluation, "factory")
    human_by_id = _index_results(human_evaluation, "human")
    if factory_by_id.keys() != human_by_id.keys():
        missing = sorted(factory_by_id.keys() - human_by_id.keys())
        unexpected = sorted(human_by_id.keys() - factory_by_id.keys())
        raise BaselineComparisonError(
            "Factory and human evaluations must cover the same cases. "
            f"Missing from human: {missing}; unexpected in human: {unexpected}."
        )

    comparisons: list[BaselineCaseComparison] = []
    for case_id, factory_result in factory_by_id.items():
        human_result = human_by_id[case_id]
        if factory_result.final.score > human_result.final.score:
            winner = "factory"
        elif human_result.final.score > factory_result.final.score:
            winner = "human"
        else:
            winner = "tie"
        comparisons.append(
            BaselineCaseComparison(
                case_id=case_id,
                factory_score=factory_result.final.score,
                human_score=human_result.final.score,
                factory_passed=factory_result.final.passed,
                human_passed=human_result.final.passed,
                winner=winner,
            )
        )

    count = len(comparisons)
    factory_scores = [result.final.score for result in factory_by_id.values()]
    human_scores = [result.final.score for result in human_by_id.values()]
    return BaselineComparisonReport(
        case_count=count,
        factory=BaselineAgentScore(
            agent_name=factory_definition.name,
            mean_score=sum(factory_scores) / count,
            passed_count=sum(result.final.passed for result in factory_by_id.values()),
            evaluation=factory_evaluation,
        ),
        human=BaselineAgentScore(
            agent_name=human_definition.name,
            mean_score=sum(human_scores) / count,
            passed_count=sum(result.final.passed for result in human_by_id.values()),
            evaluation=human_evaluation,
        ),
        factory_case_wins=sum(item.winner == "factory" for item in comparisons),
        human_case_wins=sum(item.winner == "human" for item in comparisons),
        tied_cases=sum(item.winner == "tie" for item in comparisons),
        case_comparisons=comparisons,
    )


def _index_results(
    evaluation: EvaluationReport,
    label: str,
) -> dict[str, CaseResult]:
    if not evaluation.case_results:
        raise BaselineComparisonError(f"The {label} evaluation has no cases.")
    results = {item.case_id: item for item in evaluation.case_results}
    if len(results) != len(evaluation.case_results):
        raise BaselineComparisonError(
            f"The {label} evaluation contains duplicate case IDs."
        )
    return results
