"""Combine deterministic retrieval coverage with an LLM evidence check."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from string import Template

from pydantic import ConfigDict, ValidationError

from forgeai.config import load_config
from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.index import HybridIndex, configured_embedder
from forgeai.ingest.loaders import load_folder
from forgeai.ingest.retrieve import Retriever
from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    ForgeModel,
    Groundability,
    GroundabilityReport,
    GroundabilityVerdict,
    Requirements,
)


logger = logging.getLogger(__name__)


class GroundabilityError(ValueError):
    """Raised when a groundability result cannot be established."""


class AllTopicsUnsupportedError(GroundabilityError):
    """Raised when the supplied documents support none of the requested topics."""


class GroundabilityJudgment(ForgeModel):
    model_config = ConfigDict(extra="ignore")

    can_answer: bool
    rationale: str = ""


def assess_groundability(
    requirements: Requirements,
    doc_folder: Path | str,
    llm: LLMClient,
    *,
    config_path: Path | str | None = None,
) -> tuple[Requirements, GroundabilityReport]:
    topics = _deduplicate(requirements.must_answer)
    if not topics:
        raise GroundabilityError("Requirements contain no must-answer topics to check.")

    documents = load_folder(doc_folder)
    config = load_config(config_path)
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(
            document,
            config.retrieval.chunk_size,
            config.retrieval.overlap,
        )
    ]
    index = HybridIndex(
        chunks,
        alpha=config.retrieval.hybrid_alpha,
        embedder=configured_embedder(config.retrieval),
    )
    retriever = Retriever(index, top_k=config.retrieval.top_k)
    prompt_template = _load_groundability_prompt()
    assessments: list[Groundability] = []
    unsupported: list[str] = []
    warnings = list(requirements.warnings)
    topic_coverage_floor = config.retrieval.groundability_supported_coverage
    evidence_floor = config.retrieval.groundability_min_similarity
    candidate_count = max(1, min(config.retrieval.top_k, len(chunks)))

    for index, topic in enumerate(topics):
        hits = retriever.retrieve(topic)
        evidence = [
            hit for hit in hits if hit.score >= evidence_floor
        ]
        coverage = min(1.0, len(evidence) / candidate_count)
        if index >= 2:
            judgment = GroundabilityJudgment(
                can_answer=bool(evidence) and coverage >= topic_coverage_floor,
                rationale="Deterministic retrieval check (fast mode).",
            )
        else:
            excerpts = [
                {
                    "chunk_id": hit.chunk.id,
                    "doc": hit.chunk.doc,
                    "similarity": round(hit.score, 4),
                    "text": hit.chunk.text[:1600],
                }
                for hit in hits
            ]
            prompt = prompt_template.substitute(
                topic=topic,
                excerpts_json=json.dumps(excerpts, ensure_ascii=False),
                similarity_coverage=f"{coverage:.3f}",
            )
            try:
                raw_judgment = llm.chat_json(
                    [{"role": "user", "content": prompt}],
                    temperature=0,
                    extra_params={"response_format": {"type": "json_object"}},
                )
                judgment = GroundabilityJudgment.model_validate(raw_judgment)
            except (LLMError, ValidationError) as exc:
                logger.warning(
                    "Groundability LLM check failed for topic=%r, using deterministic fallback: %s",
                    topic,
                    exc,
                )
                judgment = GroundabilityJudgment(
                    can_answer=bool(evidence) and coverage >= topic_coverage_floor,
                    rationale="Deterministic retrieval fallback (LLM judge unavailable).",
                )

        if not evidence or (
            not judgment.can_answer and coverage >= topic_coverage_floor
        ):
            verdict = GroundabilityVerdict.UNSUPPORTED
            unsupported.append(topic)
            note = judgment.rationale or "The available evidence cannot answer this topic."
            warnings.append(
                f"Unsupported topic {topic!r} was moved to must_refuse."
            )
        elif coverage < topic_coverage_floor:
            verdict = GroundabilityVerdict.PARTIAL
            note = (
                f"Only {coverage:.0%} of the retrieved set met the deterministic "
                "similarity threshold. "
                + (
                    "The model judge did not confirm support, so answer only "
                    "from the retrieved evidence and treat this topic cautiously. "
                    if not judgment.can_answer
                    else "The judge found supporting content. "
                )
                + judgment.rationale
            )
            warnings.append(f"Topic {topic!r} has only partial document support.")
        else:
            verdict = GroundabilityVerdict.SUPPORTED
            note = judgment.rationale

        assessments.append(
            Groundability(
                topic=topic,
                verdict=verdict,
                evidence_chunk_ids=[hit.chunk.id for hit in evidence],
                note=note,
                top_similarity=max((hit.score for hit in hits), default=0.0),
                similarity_coverage=coverage,
                llm_supported=judgment.can_answer,
            )
        )

    unsupported_set = set(unsupported)
    remaining_answerable = [
        topic for topic in topics if topic not in unsupported_set
    ]
    must_refuse = _deduplicate([*requirements.must_refuse, *unsupported])
    all_unsupported = len(unsupported) == len(topics)
    updated_requirements = requirements.model_copy(
        update={
            "must_answer": remaining_answerable,
            "must_refuse": must_refuse,
            "groundability": assessments,
            "warnings": _deduplicate(warnings),
        }
    )
    report = GroundabilityReport(
        assessments=assessments,
        unsupported_topics=unsupported,
        warnings=_deduplicate(warnings),
        all_topics_unsupported=all_unsupported,
    )
    return updated_requirements, report


def ensure_answerable(report: GroundabilityReport) -> None:
    if report.all_topics_unsupported:
        topics = ", ".join(report.unsupported_topics)
        raise AllTopicsUnsupportedError(
            "All requested topics are unsupported by the supplied documents: "
            f"{topics}. Add relevant documents or revise the brief."
        )


def _load_groundability_prompt() -> Template:
    path = Path(__file__).parents[3] / "prompts" / "groundability.md"
    try:
        return Template(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GroundabilityError(f"Could not load groundability prompt: {exc}") from exc


def _deduplicate(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(value.split())
        key = cleaned.casefold()
        if cleaned and key not in seen:
            result.append(cleaned)
            seen.add(key)
    return result
