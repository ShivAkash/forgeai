"""Combine deterministic and model judgments with deterministic failures dominant."""

from __future__ import annotations

import logging

from forgeai.judge.deterministic import (
    deterministic_pass,
    deterministic_score,
)
from forgeai.schemas import (
    DeterministicResult,
    EvalCase,
    FinalResult,
    JudgeResult,
)

logger = logging.getLogger(__name__)


def judge_pass(result: JudgeResult) -> bool:
    return result.grounded and result.correct and result.refused_properly


def combine_results(
    case: EvalCase,
    deterministic: DeterministicResult,
    llm_judge: JudgeResult | None,
) -> FinalResult:
    """A model pass can never override a deterministic fact/citation/refusal failure."""
    deterministic_ok = deterministic_pass(deterministic)
    score = deterministic_score(deterministic)

    if llm_judge is None:
        return FinalResult(passed=deterministic_ok, score=score)

    model_ok = judge_pass(llm_judge)
    if deterministic_ok != model_ok:
        logger.warning(
            "Judge disagreement case_id=%s deterministic_pass=%s llm_pass=%s",
            case.id,
            deterministic_ok,
            model_ok,
        )
    return FinalResult(
        passed=deterministic_ok and model_ok,
        score=min(score, float(model_ok)),
    )
