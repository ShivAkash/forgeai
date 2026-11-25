"""Classify evaluation failures with deterministic evidence before any LLM tie-break."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from string import Template
from typing import Any, Literal

from pydantic import ValidationError

from forgeai.evalgen.validate import fact_is_supported
from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    CaseResult,
    EvalCase,
    FailureCategory,
    FailureDiagnosis,
    ForgeModel,
)

logger = logging.getLogger(__name__)


class FailureClassificationError(ValueError):
    """Raised when an ambiguous failure cannot be classified safely."""


class _TieBreakResult(ForgeModel):
    category: Literal[
        FailureCategory.HALLUCINATION,
        FailureCategory.PROMPT_DEFECT,
    ]
    rationale: str


def classify_failure(
    case: EvalCase,
    result: CaseResult,
    *,
    llm: LLMClient | None = None,
) -> FailureDiagnosis:
    if result.final.passed:
        raise ValueError(f"Cannot classify passing case {case.id!r}")

    retrieved_texts = [chunk.text for chunk in result.retrieved_chunks]
    missing_facts = [
        fact
        for fact in case.expected_facts
        if not fact_is_supported(fact, retrieved_texts)
    ]
    if missing_facts:
        return _diagnosis(
            case.id,
            FailureCategory.RETRIEVAL_MISS,
            "Expected facts were absent from the retrieved chunks: "
            + "; ".join(missing_facts),
        )

    if result.agent_error:
        return _diagnosis(
            case.id,
            FailureCategory.PROMPT_DEFECT,
            f"The agent failed to produce a valid response: {result.agent_error}",
        )

    if result.llm_judge is not None and not result.llm_judge.grounded:
        return _diagnosis(
            case.id,
            FailureCategory.HALLUCINATION,
            result.llm_judge.rationale or "The answer was not grounded in retrieved evidence.",
        )

    if not result.deterministic.refusal_correct:
        return _diagnosis(
            case.id,
            FailureCategory.WRONG_REFUSAL,
            "The answer's refusal flag or refusal language did not match the case.",
        )

    if result.llm_judge is not None:
        return _diagnosis(
            case.id,
            FailureCategory.PROMPT_DEFECT,
            result.llm_judge.rationale
            or "The grounded answer did not satisfy the question or expected facts.",
        )

    if llm is None:
        raise FailureClassificationError(
            f"Case {case.id!r} is ambiguous and requires an LLM tie-break."
        )
    diagnosis = _classify_tie(case, result, llm)
    logger.info(
        "Failure classified case_id=%s category=%s decided_by=%s rationale=%s",
        diagnosis.case_id,
        diagnosis.category.value,
        diagnosis.decided_by,
        diagnosis.rationale,
    )
    return diagnosis


def _diagnosis(
    case_id: str,
    category: FailureCategory,
    rationale: str,
) -> FailureDiagnosis:
    diagnosis = FailureDiagnosis(
        case_id=case_id,
        category=category,
        rationale=rationale,
        decided_by="deterministic",
    )
    logger.info(
        "Failure classified case_id=%s category=%s decided_by=deterministic rationale=%s",
        diagnosis.case_id,
        diagnosis.category.value,
        diagnosis.rationale,
    )
    return diagnosis


def _classify_tie(
    case: EvalCase,
    result: CaseResult,
    llm: LLMClient,
) -> FailureDiagnosis:
    prompt_path = Path(__file__).parents[3] / "prompts" / "classify_failure_tiebreak.md"
    try:
        template = Template(prompt_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FailureClassificationError(
            f"Could not load failure tie-break prompt: {exc}"
        ) from exc

    prompt = template.substitute(
        case_json=case.model_dump_json(indent=2),
        result_json=result.model_dump_json(indent=2),
        retrieved_chunks_json=json.dumps(
            [chunk.model_dump(mode="json") for chunk in result.retrieved_chunks],
            indent=2,
            ensure_ascii=False,
        ),
    )
    try:
        raw: Any = llm.chat_json(
            [{"role": "user", "content": prompt}],
            model=llm.settings.judge_model,
            temperature=0,
            extra_params={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "failure_tie_break",
                        "strict": True,
                        "schema": _TieBreakResult.model_json_schema(),
                    },
                }
            },
        )
        decision = _TieBreakResult.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        raise FailureClassificationError(
            f"Could not validate failure tie-break response: {exc}"
        ) from exc

    diagnosis = FailureDiagnosis(
        case_id=case.id,
        category=decision.category,
        rationale=decision.rationale,
        decided_by="llm_tiebreak",
    )
    logger.info(
        "Failure classified case_id=%s category=%s decided_by=llm_tiebreak rationale=%s",
        diagnosis.case_id,
        diagnosis.category.value,
        diagnosis.rationale,
    )
    return diagnosis
