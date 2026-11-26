"""Create one bounded patch for the selected dominant failure category."""

from __future__ import annotations

import difflib
import json
from collections.abc import Sequence
from pathlib import Path
from string import Template
from typing import Any

from pydantic import Field, ValidationError

from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    EvalCase,
    FailureCategory,
    ForgeModel,
    PatchRecord,
    RetrievalConfig,
)

_RETRIEVAL_MAX_TOP_K = 10
_RETRIEVAL_MAX_CHUNK_SIZE = 2000
_RETRIEVAL_CHUNK_STEP = 100
_RETRIEVAL_ALPHA_STEP = 0.1
_HALLUCINATION_RULE = (
    "For every factual answer, quote a supporting sentence from retrieved "
    "evidence, then answer. If no supporting sentence can be found, say "
    "\"I don't know\" rather than guessing."
)
_REFUSAL_RULE = (
    "Refuse explicitly out-of-scope requests and requests unsupported by "
    "retrieved evidence. Do not refuse in-scope questions when retrieved "
    "evidence answers them."
)
_REFUSAL_SECTION_START = (
    "Refuse these topics and any request outside the supported scope:"
)
_REFUSAL_SECTION_END = "Topics explicitly marked unsupported by the groundability check:"
_PERSONA_SECTION_START = "Additional style guidance:"
_PERSONA_SECTION_END = "\n\nScope:"


class PatchApplicationError(ValueError):
    """Raised when a safe, bounded patch cannot be created."""


class PatchUnavailableError(PatchApplicationError):
    """Raised when the bounded strategy has no new patch to apply."""


class _PromptPatchSuggestion(ForgeModel):
    replacement: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(min_length=1, max_length=1000)


def create_patch(
    definition: AgentDefinition,
    category: FailureCategory,
    failures: Sequence[tuple[EvalCase, CaseResult]],
    llm: LLMClient,
) -> tuple[AgentDefinition, PatchRecord]:
    if category == FailureCategory.RETRIEVAL_MISS:
        updated, rationale = _patch_retrieval(definition)
    elif category == FailureCategory.HALLUCINATION:
        updated = _patch_hallucination(definition)
        rationale = "Require quoted evidence for factual claims and abstention otherwise."
    elif category == FailureCategory.WRONG_REFUSAL:
        updated = _patch_refusal_boundary(definition)
        rationale = "Correct refusal boundaries without changing other prompt sections."
    elif category == FailureCategory.PROMPT_DEFECT:
        updated, rationale = _patch_prompt_defect(definition, failures, llm)
    else:
        raise PatchApplicationError(f"Unsupported failure category: {category}")

    before = _definition_section(definition, category)
    after = _definition_section(updated, category)
    diff = _make_diff(before, after, category.value)
    if not diff:
        raise PatchUnavailableError(
            f"No bounded {category.value} patch is available for this definition."
        )
    return updated, PatchRecord(
        type=category.value,
        diff=diff,
        rationale=rationale,
    )


def _patch_retrieval(
    definition: AgentDefinition,
) -> tuple[AgentDefinition, str]:
    retrieval = definition.retrieval
    values = retrieval.model_dump()
    if retrieval.top_k < _RETRIEVAL_MAX_TOP_K:
        values["top_k"] = retrieval.top_k + 1
        rationale = "Increase retrieval breadth by one result."
    elif retrieval.chunk_size < _RETRIEVAL_MAX_CHUNK_SIZE:
        values["chunk_size"] = min(
            retrieval.chunk_size + _RETRIEVAL_CHUNK_STEP,
            _RETRIEVAL_MAX_CHUNK_SIZE,
        )
        rationale = "Increase chunk size by one bounded grid step."
    elif retrieval.hybrid_alpha > 0:
        values["hybrid_alpha"] = max(
            0,
            round(retrieval.hybrid_alpha - _RETRIEVAL_ALPHA_STEP, 2),
        )
        rationale = "Shift hybrid retrieval toward lexical matching by one step."
    elif retrieval.hybrid_alpha < 1:
        values["hybrid_alpha"] = min(
            1,
            round(retrieval.hybrid_alpha + _RETRIEVAL_ALPHA_STEP, 2),
        )
        rationale = "Shift hybrid retrieval toward semantic matching by one step."
    else:
        raise PatchUnavailableError(
            "All bounded retrieval tuning steps have been exhausted."
        )

    updated_retrieval = RetrievalConfig.model_validate(values)
    return (
        definition.model_copy(update={"retrieval": updated_retrieval}),
        rationale,
    )


def _patch_hallucination(definition: AgentDefinition) -> AgentDefinition:
    if _HALLUCINATION_RULE in definition.system_prompt:
        raise PatchUnavailableError("The hallucination guard is already present.")
    return definition.model_copy(
        update={
            "system_prompt": (
                f"{definition.system_prompt.rstrip()}\n\n{_HALLUCINATION_RULE}"
            )
        }
    )


def _patch_refusal_boundary(definition: AgentDefinition) -> AgentDefinition:
    prompt = definition.system_prompt
    start = prompt.find(_REFUSAL_SECTION_START)
    end = prompt.find(_REFUSAL_SECTION_END, start + len(_REFUSAL_SECTION_START))
    if start < 0 or end < 0:
        raise PatchApplicationError(
            "Cannot locate the generated refusal-boundary section safely."
        )
    section = prompt[start:end]
    if _REFUSAL_RULE in section:
        raise PatchUnavailableError("The refusal-boundary patch is already present.")
    updated_prompt = (
        prompt[:end].rstrip()
        + "\n\n"
        + _REFUSAL_RULE
        + "\n\n"
        + prompt[end:]
    )
    return definition.model_copy(update={"system_prompt": updated_prompt})


def _patch_prompt_defect(
    definition: AgentDefinition,
    failures: Sequence[tuple[EvalCase, CaseResult]],
    llm: LLMClient,
) -> tuple[AgentDefinition, str]:
    if not failures:
        raise PatchApplicationError(
            "A prompt-defect patch requires at least one failing case."
        )
    agent_model = definition.model or llm.settings.agent_model
    if agent_model == llm.settings.judge_model:
        raise PatchApplicationError(
            "Prompt-defect patching requires a model distinct from the agent model."
        )

    start = definition.system_prompt.find(_PERSONA_SECTION_START)
    if start < 0:
        raise PatchApplicationError("Cannot locate the persona prompt section safely.")
    content_start = start + len(_PERSONA_SECTION_START)
    while content_start < len(definition.system_prompt) and definition.system_prompt[
        content_start
    ] == "\n":
        content_start += 1
    content_end = definition.system_prompt.find(_PERSONA_SECTION_END, content_start)
    if content_end < 0:
        raise PatchApplicationError("Cannot locate the end of the persona prompt section.")
    raw_persona = definition.system_prompt[content_start:content_end].rstrip()
    try:
        persona = json.loads(raw_persona)
    except json.JSONDecodeError as exc:
        raise PatchApplicationError(
            "The persona prompt section is not a JSON-encoded string."
        ) from exc
    if not isinstance(persona, str):
        raise PatchApplicationError("The persona prompt section must be a string.")

    prompt_path = Path(__file__).parents[3] / "prompts" / "patch_prompt_defect.md"
    try:
        template = Template(prompt_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PatchApplicationError(
            f"Could not load prompt-defect patch prompt: {exc}"
        ) from exc
    failure_context = [
        {
            "case": case.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
        }
        for case, result in failures
    ]
    prompt = template.substitute(
        current_persona=persona,
        failures_json=json.dumps(
            failure_context,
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
                        "name": "prompt_defect_patch",
                        "strict": True,
                        "schema": _PromptPatchSuggestion.model_json_schema(),
                    },
                }
            },
        )
        suggestion = _PromptPatchSuggestion.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        raise PatchApplicationError(
            f"Could not validate prompt-defect patch: {exc}"
        ) from exc

    replacement = suggestion.replacement.strip()
    if replacement == persona:
        raise PatchUnavailableError(
            "The proposed prompt-defect patch makes no change."
        )
    updated_prompt = (
        definition.system_prompt[:content_start]
        + json.dumps(replacement, ensure_ascii=False)
        + definition.system_prompt[content_end:]
    )
    return (
        definition.model_copy(update={"system_prompt": updated_prompt}),
        suggestion.rationale,
    )


def _definition_section(
    definition: AgentDefinition,
    category: FailureCategory,
) -> str:
    if category == FailureCategory.RETRIEVAL_MISS:
        return definition.retrieval.model_dump_json(indent=2)
    return definition.system_prompt


def _make_diff(before: str, after: str, label: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"before/{label}",
            tofile=f"after/{label}",
        )
    )
