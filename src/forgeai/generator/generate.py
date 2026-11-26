"""Generate a grounded AgentDefinition from intake artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from string import Template
from typing import Any, TypeVar

from pydantic import Field, ValidationError, model_validator

from forgeai.config import load_config
from forgeai.generator.tool_rules import enforce_tool_rules
from forgeai.ingest.loaders import LoadedDocument, load_folder
from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    AgentDefinition,
    Brief,
    DocDigestBundle,
    ForgeModel,
    GroundabilityVerdict,
    RetrievalConfig,
    Requirements,
    SelectedTool,
    ToolSpec,
)

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=ForgeModel)

_RETRIEVAL_BOUNDS = {
    "chunk_size": {"minimum": 100, "maximum": 2000},
    "overlap": {"minimum": 0, "maximum": 400, "maximum_fraction": 0.5},
    "top_k": {"minimum": 1, "maximum": 10},
    "hybrid_alpha": {"minimum": 0, "maximum": 1},
}


class RetrievalAdjustment(ForgeModel):
    chunk_size: int | None = Field(default=None, ge=100, le=2000)
    overlap: int | None = Field(default=None, ge=0, le=400)
    top_k: int | None = Field(default=None, ge=1, le=10)
    hybrid_alpha: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def overlap_is_bounded_by_chunk_size(self) -> RetrievalAdjustment:
        if (
            self.chunk_size is not None
            and self.overlap is not None
            and self.overlap > self.chunk_size / 2
        ):
            raise ValueError("overlap must not exceed half of chunk_size")
        return self


class AgentPlan(ForgeModel):
    name: str = Field(min_length=1, max_length=80)
    persona_instructions: str = Field(min_length=1, max_length=2000)
    retrieval: RetrievalAdjustment = Field(default_factory=RetrievalAdjustment)


class ToolProposals(ForgeModel):
    tools: list[SelectedTool] = Field(default_factory=list, max_length=16)


class PromptStyleCandidate(ForgeModel):
    instructions: str = Field(min_length=1, max_length=2000)


class PromptStyleCandidates(ForgeModel):
    candidates: list[PromptStyleCandidate] = Field(min_length=3, max_length=3)


class AgentGenerationError(ValueError):
    """Raised when an agent definition cannot be generated safely."""


def generate_agent(
    brief: Brief,
    requirements: Requirements,
    digest: DocDigestBundle,
    llm: LLMClient,
    *,
    config_path: Path | str | None = None,
) -> AgentDefinition:
    if not brief.raw_text.strip():
        raise AgentGenerationError("Brief must not be empty")

    documents = load_folder(brief.doc_folder)
    _validate_digest_matches_documents(digest, documents)
    stats = _document_stats(documents)
    baseline = _retrieval_heuristics(stats)
    settings = load_config(config_path)
    tool_specs = _load_tool_specs()

    plan_prompt = _load_prompt("generator_system_prompt.md").substitute(
        brief=brief.raw_text,
        requirements_json=requirements.model_dump_json(indent=2),
        digest_json=digest.model_dump_json(indent=2),
        document_stats_json=json.dumps(stats, indent=2, ensure_ascii=False),
        retrieval_baseline_json=baseline.model_dump_json(indent=2),
        retrieval_bounds_json=json.dumps(_RETRIEVAL_BOUNDS, indent=2),
    )
    try:
        plan = _chat_model(
            llm,
            [{"role": "user", "content": plan_prompt}],
            AgentPlan,
            "agent plan",
        )
    except AgentGenerationError as exc:
        if not isinstance(exc.__cause__, LLMError):
            raise
        logger.warning("Agent plan LLM call failed, using deterministic plan: %s", exc)
        plan = AgentPlan(
            name="grounded-document-assistant",
            persona_instructions=(
                "Provide accurate, concise answers grounded strictly in the retrieved "
                "document excerpts and cite supporting sources."
            ),
        )
    if not plan.name.strip():
        raise AgentGenerationError("Agent plan name must not be empty")

    tool_prompt = _load_prompt("tool_justification.md").substitute(
        brief=brief.raw_text,
        requirements_json=requirements.model_dump_json(indent=2),
        digest_json=digest.model_dump_json(indent=2),
        tools_json=json.dumps(
            [spec.model_dump(mode="json") for spec in tool_specs],
            indent=2,
            ensure_ascii=False,
        ),
    )
    try:
        proposals = _chat_model(
            llm,
            [{"role": "user", "content": tool_prompt}],
            ToolProposals,
            "tool proposals",
        )
    except AgentGenerationError as exc:
        logger.warning("Tool proposal LLM call failed, proceeding without optional tools: %s", exc)
        proposals = ToolProposals(tools=[])
    selected_tools = enforce_tool_rules(
        proposals.tools,
        brief.raw_text,
        documents,
        available_tool_names={spec.name for spec in tool_specs},
    )

    retrieval = _apply_retrieval_adjustments(baseline, plan.retrieval)
    return AgentDefinition(
        name=plan.name.strip(),
        system_prompt=_build_system_prompt(
            plan.name.strip(),
            plan.persona_instructions,
            requirements,
        ),
        doc_folder=brief.doc_folder.resolve(),
        retrieval=retrieval,
        tools=selected_tools,
        output_contract=_output_contract_schema(),
        model=settings.llm.agent_model,
    )


def generate_prompt_candidates(
    definition: AgentDefinition,
    requirements: Requirements,
    llm: LLMClient,
) -> list[AgentDefinition]:
    """Create three style variants while rebuilding all fixed safety guidance."""
    prompt = (
        "Propose exactly three distinct, concise style instructions for this "
        "document-grounded assistant. Vary clarity, organization, and audience "
        "adaptation. Return style guidance only; do not change the task, scope, "
        "evidence requirements, citation rules, refusal behavior, or output "
        "contract. Those fixed rules will be applied after your suggestions.\n\n"
        "Return strict JSON only in this exact shape:\n"
        '{"candidates": [{"instructions": "..."}, {"instructions": "..."}, {"instructions": "..."}]}\n\n'
        f"Agent name: {definition.name}\n"
        f"Base system prompt:\n{definition.system_prompt}\n\n"
        f"Requirements:\n{requirements.model_dump_json(indent=2)}"
    )
    ideas = _chat_model(
        llm,
        [{"role": "user", "content": prompt}],
        PromptStyleCandidates,
        "prompt tournament candidates",
    ).candidates
    normalized = [idea.instructions.strip().casefold() for idea in ideas]
    if any(not item for item in normalized) or len(set(normalized)) != 3:
        raise AgentGenerationError(
            "Prompt tournament must produce three distinct style candidates."
        )
    return [
        definition.model_copy(
            update={
                "system_prompt": _build_system_prompt(
                    definition.name,
                    idea.instructions,
                    requirements,
                )
            }
        )
        for idea in ideas
    ]


def fallback_prompt_candidates(
    definition: AgentDefinition,
    requirements: Requirements,
) -> list[AgentDefinition]:
    """Return three deterministic style variants preserving all fixed safety rules."""
    styles = [
        "Present answers with clear headings, concise bullet points, and direct citations.",
        "Lead with a direct one-sentence answer followed by supporting document evidence.",
        "Use a structured step-by-step explanation tailored to the reader with exact citations.",
    ]
    return [
        definition.model_copy(
            update={
                "system_prompt": _build_system_prompt(
                    definition.name,
                    style,
                    requirements,
                )
            }
        )
        for style in styles
    ]


def _chat_model(
    llm: LLMClient,
    messages: list[dict[str, Any]],
    model_type: type[ModelT],
    description: str,
) -> ModelT:
    try:
        raw = llm.chat_json(
            messages,
            temperature=0,
            extra_params={"response_format": {"type": "json_object"}},
        )
        if not isinstance(raw, dict):
            raise LLMError(
                f"Expected a JSON object from the model but got {type(raw).__name__}: {raw!r}"
            )
        return model_type.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        raise AgentGenerationError(
            f"Could not validate {description}: {exc}"
        ) from exc


def _document_stats(documents: list[LoadedDocument]) -> dict[str, int | float]:
    word_counts = [len(document.content.split()) for document in documents]
    total_words = sum(word_counts)
    table_words = sum(
        words
        for document, words in zip(documents, word_counts, strict=True)
        if document.kind.casefold() == "csv"
    )
    return {
        "document_count": len(documents),
        "average_words_per_document": round(total_words / len(documents), 1),
        "total_words": total_words,
        "table_document_count": sum(
            document.kind.casefold() == "csv" for document in documents
        ),
        "table_word_ratio": round(table_words / total_words, 3) if total_words else 0,
    }


def _retrieval_heuristics(stats: dict[str, int | float]) -> RetrievalConfig:
    average_words = stats["average_words_per_document"]
    table_word_ratio = stats["table_word_ratio"]
    document_count = stats["document_count"]
    table_heavy = table_word_ratio >= 0.4
    chunk_size = 300 if average_words < 500 else 800 if average_words > 5000 else 500
    overlap = min(80, chunk_size // 5)
    return RetrievalConfig(
        chunk_size=chunk_size,
        overlap=overlap,
        top_k=8 if document_count >= 5 or table_heavy else 5,
        hybrid_alpha=0.65 if table_heavy else 0.5,
        rerank=False,
    )


def _apply_retrieval_adjustments(
    baseline: RetrievalConfig,
    adjustment: RetrievalAdjustment,
) -> RetrievalConfig:
    values = baseline.model_dump()
    values.update(adjustment.model_dump(exclude_none=True))
    if values["overlap"] > values["chunk_size"] / 2:
        raise AgentGenerationError(
            "Retrieval overlap cannot exceed half of the selected chunk size"
        )
    try:
        return RetrievalConfig.model_validate(values)
    except ValidationError as exc:
        raise AgentGenerationError(f"Invalid retrieval settings: {exc}") from exc


def _build_system_prompt(
    name: str,
    persona_instructions: str,
    requirements: Requirements,
) -> str:
    unsupported = [
        item.topic
        for item in requirements.groundability
        if item.verdict == GroundabilityVerdict.UNSUPPORTED
    ]
    partial = [
        item.topic
        for item in requirements.groundability
        if item.verdict == GroundabilityVerdict.PARTIAL
    ]
    output_schema = json.dumps(_output_contract_schema(), indent=2, ensure_ascii=False)
    sections = [
        f"You are the {json.dumps(name, ensure_ascii=False)} document assistant.",
        "Additional style guidance:",
        json.dumps(persona_instructions.strip(), ensure_ascii=False),
        f"Scope: {json.dumps(requirements.scope, ensure_ascii=False)}",
        f"Audience: {json.dumps(requirements.audience, ensure_ascii=False)}",
        f"Tone: {json.dumps(requirements.tone, ensure_ascii=False)}",
        "Answer only within the stated scope and only from supplied evidence.",
        "Required topics:",
        _format_list(requirements.must_answer),
        "Refuse these topics and any request outside the supported scope:",
        _format_list(requirements.must_refuse),
        "Topics explicitly marked unsupported by the groundability check:",
        _format_list(unsupported),
        "Unsupported topics must remain refused even if the user asks repeatedly. "
        "Never guess, infer missing facts, or treat a related topic as evidence.",
        "Partially supported topics:",
        _format_list(partial),
        "For partially supported topics, answer only claims directly established "
        "by retrieved evidence and refuse unsupported details.",
        "Citations are required for every factual answer. Cite only source document "
        "and chunk identifiers present in the retrieved excerpts; copy chunk IDs exactly.",
        "Return exactly one JSON object matching this output contract:",
        output_schema,
    ]
    return "\n\n".join(sections)


def _format_list(values: list[str]) -> str:
    if not values:
        return "- None specified."
    return "\n".join(f"- {json.dumps(value, ensure_ascii=False)}" for value in values)


def _output_contract_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["answer", "sources", "refused", "refusal_reason"],
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["doc", "chunk_id"],
                    "additionalProperties": False,
                    "properties": {
                        "doc": {"type": "string"},
                        "chunk_id": {"type": "string"},
                    },
                },
            },
            "refused": {"type": "boolean"},
            "refusal_reason": {"type": ["string", "null"]},
        },
    }


def _validate_digest_matches_documents(
    digest: DocDigestBundle,
    documents: list[LoadedDocument],
) -> None:
    actual = {document.filename for document in documents}
    digested = {document.filename for document in digest.documents}
    if actual != digested:
        missing = sorted(actual - digested)
        stale = sorted(digested - actual)
        raise AgentGenerationError(
            "Digest does not match the document folder; rerun intake. "
            f"Missing from digest: {missing}; no longer present: {stale}"
        )


def _load_tool_specs() -> list[ToolSpec]:
    registry_path = Path(__file__).parents[1] / "tools" / "registry.json"
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Tool registry must contain a JSON array")
        return [ToolSpec.model_validate(item) for item in raw]
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise AgentGenerationError(f"Could not load tool registry: {exc}") from exc


def _load_prompt(filename: str) -> Template:
    path = Path(__file__).parents[3] / "prompts" / filename
    try:
        return Template(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AgentGenerationError(f"Could not load generator prompt {filename}: {exc}") from exc
