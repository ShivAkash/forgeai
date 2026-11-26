"""Compare grounded system-prompt variants in forward and reverse order."""

from __future__ import annotations

import logging
from pathlib import Path

from forgeai.generator.generate import (
    AgentGenerationError,
    fallback_prompt_candidates,
    generate_prompt_candidates,
)
from forgeai.judge.llm_judge import LLMJudge
from forgeai.judge.run import evaluate_evalset
from forgeai.llm import LLMClient, LLMError
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    EvalSetReport,
    EvaluationReport,
    PromptTournamentCandidate,
    PromptTournamentEvaluation,
    PromptTournamentReport,
    Requirements,
)


logger = logging.getLogger(__name__)


class PromptTournamentError(ValueError):
    """Raised when a prompt tournament cannot be evaluated safely."""


def run_prompt_tournament(
    definition: AgentDefinition,
    requirements: Requirements,
    evalset: EvalSetReport,
    docs: Path | str,
    llm: LLMClient,
    *,
    config_path: Path | str | None = None,
) -> tuple[PromptTournamentReport, AgentDefinition]:
    if not evalset.cases:
        raise PromptTournamentError("Cannot run a prompt tournament on an empty eval set.")

    try:
        candidates = generate_prompt_candidates(definition, requirements, llm)
    except (AgentGenerationError, LLMError) as exc:
        logger.warning(
            "Prompt candidate generation failed, using deterministic style variants: %s",
            exc,
        )
        candidates = fallback_prompt_candidates(definition, requirements)
    if len(candidates) != 3:
        raise PromptTournamentError(
            "Prompt generator must return exactly three candidates."
        )

    candidate_ids = [f"prompt_{index}" for index in range(1, 4)]
    first_order: dict[str, PromptTournamentEvaluation] = {}
    reverse_order: dict[str, PromptTournamentEvaluation] = {}
    ordered_candidates = list(zip(candidate_ids, candidates, strict=True))

    for candidate_id, candidate in ordered_candidates:
        first_order[candidate_id] = _evaluate_candidate(
            candidate,
            evalset,
            docs,
            llm,
            config_path,
        )
    for candidate_id, candidate in reversed(ordered_candidates):
        reverse_order[candidate_id] = _evaluate_candidate(
            candidate,
            evalset,
            docs,
            llm,
            config_path,
        )

    results = [
        PromptTournamentCandidate(
            candidate_id=candidate_id,
            system_prompt=candidate.system_prompt,
            first_order=first_order[candidate_id],
            reverse_order=reverse_order[candidate_id],
            mean_score=(
                first_order[candidate_id].mean_score
                + reverse_order[candidate_id].mean_score
            )
            / 2,
        )
        for candidate_id, candidate in ordered_candidates
    ]
    winner = max(results, key=lambda result: result.mean_score)
    report = PromptTournamentReport(
        candidate_order=candidate_ids,
        reverse_order=list(reversed(candidate_ids)),
        candidates=results,
        winner_id=winner.candidate_id,
    )
    winner_definition = candidates[candidate_ids.index(winner.candidate_id)]
    return report, winner_definition


def _evaluate_candidate(
    definition: AgentDefinition,
    evalset: EvalSetReport,
    docs: Path | str,
    llm: LLMClient,
    config_path: Path | str | None,
) -> PromptTournamentEvaluation:
    runner = AgentRunner(
        definition,
        Path(docs).resolve(),
        llm,
        config_path=Path(config_path) if config_path else None,
    )
    judge = LLMJudge(
        llm,
        agent_model=definition.model or llm.settings.agent_model,
    )
    evaluation: EvaluationReport = evaluate_evalset(evalset, runner, judge)
    case_results = evaluation.case_results
    return PromptTournamentEvaluation(
        mean_score=sum(result.final.score for result in case_results)
        / len(case_results),
        case_count=len(case_results),
        passed_count=sum(result.final.passed for result in case_results),
        judge_reliability=evaluation.judge_reliability,
    )
