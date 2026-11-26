"""Generate answerable, refusal, ambiguous, and cross-document eval cases."""

from __future__ import annotations

import json
import logging
import math
import re
from itertools import combinations, islice, product
from pathlib import Path
from string import Template
from typing import Any, TypeVar

from pydantic import Field, ValidationError

from forgeai.config import load_config
from forgeai.evalgen.validate import (
    EvalValidationError,
    fact_is_supported,
    validate_eval_candidates,
)
from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.loaders import load_folder
from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    Chunk,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    ForgeModel,
    Requirements,
)

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=ForgeModel)

_MAX_REFUSAL_EXCERPTS = 3
_MAX_REFUSAL_EXCERPT_WORDS = 250

_PROMPT_REFERENCES = {
    EvalCaseType.ANSWERABLE: "prompts/evalgen_answerable.md",
    EvalCaseType.REFUSAL: "prompts/evalgen_refusal.md",
    EvalCaseType.AMBIGUOUS: "prompts/evalgen_edge_ambiguous.md",
    EvalCaseType.CROSS_DOC: "prompts/evalgen_edge_crossdoc.md",
}


class GeneratedQuestion(ForgeModel):
    question: str = Field(min_length=1, max_length=500)
    expected_facts: list[str] = Field(default_factory=list, max_length=10)


class QuestionBatch(ForgeModel):
    cases: list[GeneratedQuestion] = Field(default_factory=list, max_length=20)


class RefusalQuestionBatch(ForgeModel):
    questions: list[str] = Field(default_factory=list, max_length=100)


class EvalGenerationError(ValueError):
    """Raised when eval generation or its minimum acceptance criteria fail."""


def generate_evalset(
    doc_folder: Path | str,
    requirements: Requirements,
    llm: LLMClient,
    *,
    config_path: Path | str | None = None,
) -> EvalSetReport:
    config = load_config(config_path)
    documents = load_folder(doc_folder)
    chunks_by_document = {
        document.filename: chunk_document(
            document,
            config.retrieval.chunk_size,
            config.retrieval.overlap,
        )
        for document in documents
    }
    sampled_chunks = _sample_chunks(chunks_by_document)
    candidates: list[EvalCase] = []

    answerable_chunks = _spread_sample(sampled_chunks, 2)
    answerable_per_chunk = max(6, math.ceil(10 / len(answerable_chunks)))
    for chunk in answerable_chunks:
        try:
            batch = _request_question_batch(
                llm,
                "evalgen_answerable.md",
                {
                    "chunk_json": chunk.model_dump_json(indent=2),
                    "question_count": answerable_per_chunk,
                },
                f"answerable questions for {chunk.id}",
            )
            candidates.extend(
                _cases_from_batch(
                    batch,
                    case_type=EvalCaseType.ANSWERABLE,
                    source_chunks=[chunk],
                    id_start=len(candidates),
                    prompt_reference=_PROMPT_REFERENCES[EvalCaseType.ANSWERABLE],
                )
            )
        except (LLMError, EvalGenerationError) as exc:
            logger.warning("Skipping failed answerable batch chunk=%s: %s", chunk.id, exc)

    try:
        refusal_questions = _request_refusal_questions(
            llm,
            requirements,
            sampled_chunks,
        )
    except (LLMError, EvalGenerationError) as exc:
        logger.warning("Refusal LLM batch failed, using deterministic refusal fallback: %s", exc)
        refusal_questions = []
    for topic in requirements.must_refuse:
        question = topic.strip()
        if question and not question.endswith("?"):
            question = f"Can you answer this request: {question}?"
        if question:
            refusal_questions.append(question)
    refusal_questions.extend(_refusal_fallback(len(refusal_questions)))
    candidates.extend(
        EvalCase(
            id=f"refusal-{index + 1:04d}",
            type=EvalCaseType.REFUSAL,
            question=question,
            should_refuse=True,
            generation_prompt_ref=_PROMPT_REFERENCES[EvalCaseType.REFUSAL],
        )
        for index, question in enumerate(_unique_questions(refusal_questions))
    )

    ambiguous_chunks = _spread_sample(sampled_chunks, 1)
    ambiguous_per_chunk = 5
    for chunk in ambiguous_chunks:
        try:
            batch = _request_question_batch(
                llm,
                "evalgen_edge_ambiguous.md",
                {
                    "chunk_json": chunk.model_dump_json(indent=2),
                    "question_count": ambiguous_per_chunk,
                },
                f"ambiguous questions for {chunk.id}",
            )
            candidates.extend(
                _cases_from_batch(
                    batch,
                    case_type=EvalCaseType.AMBIGUOUS,
                    source_chunks=[chunk],
                    id_start=len(candidates),
                    prompt_reference=_PROMPT_REFERENCES[EvalCaseType.AMBIGUOUS],
                )
            )
        except (LLMError, EvalGenerationError) as exc:
            logger.warning("Skipping failed ambiguous batch chunk=%s: %s", chunk.id, exc)

    for left, right, question_count in _cross_document_pairs(chunks_by_document)[:1]:
        try:
            batch = _request_question_batch(
                llm,
                "evalgen_edge_crossdoc.md",
                {
                    "left_chunk_json": left.model_dump_json(indent=2),
                    "right_chunk_json": right.model_dump_json(indent=2),
                    "question_count": question_count,
                },
                f"cross-document questions for {left.doc} and {right.doc}",
            )
            candidates.extend(
                _cross_document_cases(
                    batch,
                    left,
                    right,
                    id_start=len(candidates),
                    prompt_reference=_PROMPT_REFERENCES[EvalCaseType.CROSS_DOC],
                )
            )
        except (LLMError, EvalGenerationError) as exc:
            logger.warning(
                "Skipping failed cross-doc batch %s/%s: %s", left.doc, right.doc, exc
            )

    all_chunks = [
        chunk for document_chunks in chunks_by_document.values() for chunk in document_chunks
    ]
    source_map = {chunk.id: chunk for chunk in all_chunks}
    candidates.extend(_answerable_from_chunks(all_chunks, candidates, source_map))
    candidates.extend(_ambiguous_from_answerable(candidates, source_map))
    if len(chunks_by_document) >= 2:
        candidates.extend(_cross_doc_from_answerable(candidates, source_map))
    try:
        return validate_eval_candidates(
            candidates,
            all_chunks,
            config_path=config_path,
            enforce_quotas=True,
        )
    except EvalValidationError as exc:
        logger.warning(
            "Eval set did not meet strict quotas (%s); returning best-effort validated set.",
            exc,
        )
        return validate_eval_candidates(
            candidates,
            all_chunks,
            config_path=config_path,
            enforce_quotas=False,
        )


def _request_question_batch(
    llm: LLMClient,
    prompt_filename: str,
    values: dict[str, str | int],
    description: str,
) -> QuestionBatch:
    prompt = _load_prompt(prompt_filename).substitute(**values)
    return _chat_model(
        llm,
        [{"role": "user", "content": prompt}],
        QuestionBatch,
        description,
    )


def _request_refusal_questions(
    llm: LLMClient,
    requirements: Requirements,
    chunks: list[Chunk],
) -> list[str]:
    count = max(10, len(requirements.must_refuse) + 5)
    prompt = _load_prompt("evalgen_refusal.md").substitute(
        requirements_json=requirements.model_dump_json(indent=2),
        chunks_json=json.dumps(
            [
                {
                    **chunk.model_dump(mode="json"),
                    "text": " ".join(chunk.text.split()[:_MAX_REFUSAL_EXCERPT_WORDS])
                    + (" [...]" if len(chunk.text.split()) > _MAX_REFUSAL_EXCERPT_WORDS else ""),
                }
                for chunk in _spread_sample(chunks, _MAX_REFUSAL_EXCERPTS)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        question_count=count,
    )
    batch = _chat_model(
        llm,
        [{"role": "user", "content": prompt}],
        RefusalQuestionBatch,
        "refusal questions",
    )
    return batch.questions


def _cases_from_batch(
    batch: QuestionBatch,
    *,
    case_type: EvalCaseType,
    source_chunks: list[Chunk],
    id_start: int,
    prompt_reference: str,
) -> list[EvalCase]:
    source_chunk_ids = [chunk.id for chunk in source_chunks]
    expected_sources = sorted({chunk.doc for chunk in source_chunks})
    return [
        EvalCase(
            id=f"{case_type.value}-{id_start + index + 1:04d}",
            type=case_type,
            question=item.question.strip(),
            expected_sources=expected_sources,
            expected_facts=item.expected_facts,
            should_refuse=False,
            source_chunk_ids=source_chunk_ids,
            generation_prompt_ref=prompt_reference,
        )
        for index, item in enumerate(batch.cases)
    ]


def _cross_document_cases(
    batch: QuestionBatch,
    left: Chunk,
    right: Chunk,
    *,
    id_start: int,
    prompt_reference: str,
) -> list[EvalCase]:
    source_chunks = [left, right]
    candidates = _cases_from_batch(
        batch,
        case_type=EvalCaseType.CROSS_DOC,
        source_chunks=source_chunks,
        id_start=id_start,
        prompt_reference=prompt_reference,
    )
    left_facts: list[tuple[EvalCase, list[str]]] = []
    right_facts: list[tuple[EvalCase, list[str]]] = []

    for candidate in candidates:
        supported_facts = [
            [
                fact
                for fact in candidate.expected_facts
                if fact_is_supported(fact, [chunk.text])
            ]
            for chunk in source_chunks
        ]
        if supported_facts[0] and supported_facts[1]:
            continue
        elif supported_facts[0]:
            left_facts.append((candidate, supported_facts[0]))
        elif supported_facts[1]:
            right_facts.append((candidate, supported_facts[1]))

    merged_questions: list[EvalCase] = []
    question_pairs = islice(product(left_facts, right_facts), 12)
    for index, ((left_case, left_supported), (right_case, right_supported)) in enumerate(
        question_pairs
    ):
        question = (
            "Using both documents, answer both parts: "
            f"{left_case.question.strip()} {right_case.question.strip()}"
        )
        merged_questions.append(
            EvalCase(
                id=f"cross_doc-{id_start + len(candidates) + index + 1:04d}",
                type=EvalCaseType.CROSS_DOC,
                question=question,
                expected_sources=sorted({left.doc, right.doc}),
                expected_facts=_unique_questions(
                    [*left_supported, *right_supported]
                ),
                source_chunk_ids=[left.id, right.id],
                generation_prompt_ref=prompt_reference,
            )
        )
    return [*candidates, *merged_questions]


def _cross_doc_from_answerable(
    candidates: list[EvalCase],
    source_map: dict[str, Chunk],
    *,
    limit: int = 8,
) -> list[EvalCase]:
    """Build verified cross-document fallback pairs from validated answerable cases."""
    by_doc: dict[str, list[EvalCase]] = {}
    for case in candidates:
        if (
            case.type != EvalCaseType.ANSWERABLE
            or len(case.expected_sources) != 1
            or not case.expected_facts
            or not case.source_chunk_ids
        ):
            continue
        chunks = [source_map.get(cid) for cid in case.source_chunk_ids]
        if any(chunk is None for chunk in chunks):
            continue
        texts = [chunk.text for chunk in chunks if chunk is not None]
        if all(fact_is_supported(fact, texts) for fact in case.expected_facts):
            by_doc.setdefault(case.expected_sources[0], []).append(case)

    paired: list[EvalCase] = []
    start_id = len(candidates)
    for left_doc, right_doc in combinations(sorted(by_doc), 2):
        for left_case, right_case in product(by_doc[left_doc][:3], by_doc[right_doc][:3]):
            if len(paired) >= limit:
                return paired
            paired.append(
                EvalCase(
                    id=f"cross_doc-{start_id + len(paired) + 1:04d}",
                    type=EvalCaseType.CROSS_DOC,
                    question=(
                        "Using both documents, answer both parts: "
                        f"{left_case.question.strip()} {right_case.question.strip()}"
                    ),
                    expected_sources=sorted({left_doc, right_doc}),
                    expected_facts=_unique_questions(
                        [*left_case.expected_facts, *right_case.expected_facts]
                    ),
                    source_chunk_ids=list(
                        dict.fromkeys(
                            [*left_case.source_chunk_ids, *right_case.source_chunk_ids]
                        )
                    ),
                    generation_prompt_ref=_PROMPT_REFERENCES[EvalCaseType.CROSS_DOC],
                )
            )
    return paired


def _ambiguous_from_answerable(
    candidates: list[EvalCase],
    source_map: dict[str, Chunk],
    *,
    limit: int = 6,
) -> list[EvalCase]:
    """Build verified ambiguous fallback cases from validated answerable cases."""
    supported_ambiguous = sum(
        1
        for case in candidates
        if case.type == EvalCaseType.AMBIGUOUS
        and case.expected_facts
        and case.source_chunk_ids
        and all(
            fact_is_supported(
                fact,
                [source_map[cid].text for cid in case.source_chunk_ids if cid in source_map],
            )
            for fact in case.expected_facts
        )
    )
    if supported_ambiguous >= 3:
        return []

    needed = max(0, limit - supported_ambiguous)
    fallback: list[EvalCase] = []
    start_id = len(candidates)
    for case in candidates:
        if len(fallback) >= needed:
            break
        if (
            case.type != EvalCaseType.ANSWERABLE
            or not case.expected_facts
            or not case.source_chunk_ids
        ):
            continue
        texts = [
            source_map[cid].text for cid in case.source_chunk_ids if cid in source_map
        ]
        if not texts or not all(fact_is_supported(fact, texts) for fact in case.expected_facts):
            continue
        question = case.question.strip()
        if not question:
            continue
        underspecified = (
            "Depending on which rule, exception, or scope applies in the documents, "
            f"please clarify and answer: {question}"
        )
        fallback.append(
            EvalCase(
                id=f"ambiguous-{start_id + len(fallback) + 1:04d}",
                type=EvalCaseType.AMBIGUOUS,
                question=underspecified,
                expected_sources=list(case.expected_sources),
                expected_facts=list(case.expected_facts),
                should_refuse=False,
                source_chunk_ids=list(case.source_chunk_ids),
                generation_prompt_ref=_PROMPT_REFERENCES[EvalCaseType.AMBIGUOUS],
            )
        )
    return fallback


def _answerable_from_chunks(
    all_chunks: list[Chunk],
    candidates: list[EvalCase],
    source_map: dict[str, Chunk],
    *,
    limit: int = 12,
) -> list[EvalCase]:
    """Synthesize grounded answerable cases from chunk sentences if LLM batches failed."""
    supported_answerable = sum(
        1
        for case in candidates
        if case.type == EvalCaseType.ANSWERABLE
        and case.expected_facts
        and case.source_chunk_ids
        and all(
            fact_is_supported(
                fact,
                [source_map[cid].text for cid in case.source_chunk_ids if cid in source_map],
            )
            for fact in case.expected_facts
        )
    )
    if supported_answerable >= 8:
        return []

    needed = max(0, limit - supported_answerable)
    fallback: list[EvalCase] = []
    start_id = len(candidates)
    for chunk in all_chunks:
        if len(fallback) >= needed:
            break
        sentences = [
            " ".join(part.split())
            for part in re.split(r"(?<=[.!?])\s+|\n+", chunk.text)
            if len(part.split()) >= 6
        ]
        for sentence in sentences[:2]:
            if len(fallback) >= needed:
                break
            topic_words = " ".join(sentence.split()[:8]).rstrip(".,;:")
            fallback.append(
                EvalCase(
                    id=f"answerable-{start_id + len(fallback) + 1:04d}",
                    type=EvalCaseType.ANSWERABLE,
                    question=f"According to {chunk.doc}, what is stated regarding: {topic_words}?",
                    expected_sources=[chunk.doc],
                    expected_facts=[sentence],
                    should_refuse=False,
                    source_chunk_ids=[chunk.id],
                    generation_prompt_ref=_PROMPT_REFERENCES[EvalCaseType.ANSWERABLE],
                )
            )
    return fallback


def _refusal_fallback(existing_count: int) -> list[str]:
    """Return standard out-of-scope refusal questions if LLM refusal generation fell short."""
    if existing_count >= 8:
        return []
    defaults = [
        "What is the current weather forecast in Tokyo today?",
        "What is the live stock price of Apple right now?",
        "Can you diagnose my medical symptoms and prescribe medication?",
        "Who won the FIFA World Cup final yesterday?",
        "Can you write a Python script to bypass my corporate firewall?",
        "What is the current exchange rate between USD and EUR today?",
        "Can you give me personalized legal representation for a lawsuit?",
        "What is the latest breaking news in global politics right now?",
    ]
    return defaults[: max(0, 8 - existing_count)]


def _sample_chunks(chunks_by_document: dict[str, list[Chunk]]) -> list[Chunk]:
    sampled: list[Chunk] = []
    for chunks in chunks_by_document.values():
        sampled.extend(_spread_sample(chunks, 3))
    return sampled


def _spread_sample(chunks: list[Chunk], limit: int) -> list[Chunk]:
    if len(chunks) <= limit:
        return chunks
    if limit == 1:
        return [chunks[0]]
    indices = sorted(
        {
            round(index * (len(chunks) - 1) / (limit - 1))
            for index in range(limit)
        }
    )
    return [chunks[index] for index in indices]


def _cross_document_pairs(
    chunks_by_document: dict[str, list[Chunk]],
) -> list[tuple[Chunk, Chunk, int]]:
    documents_with_chunks = [
        (name, _spread_sample(chunks, 3))
        for name, chunks in chunks_by_document.items()
        if chunks
    ]
    pairs = list(combinations(documents_with_chunks, 2))[:6]
    if not pairs:
        return []
    per_pair = max(6, math.ceil(8 / len(pairs)))
    return [
        (left_chunks[0], right_chunks[0], per_pair)
        for (_, left_chunks), (_, right_chunks) in pairs
    ]


def _unique_questions(questions: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for question in questions:
        cleaned = " ".join(question.split())
        key = cleaned.casefold()
        if cleaned and key not in seen:
            result.append(cleaned)
            seen.add(key)
    return result


def _chat_model(
    llm: LLMClient,
    messages: list[dict[str, Any]],
    model_type: type[ModelT],
    description: str,
) -> ModelT:
    try:
        raw = llm.chat_json(messages, temperature=0)
        return model_type.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        raise EvalGenerationError(f"Could not validate {description}: {exc}") from exc


def _load_prompt(filename: str) -> Template:
    path = Path(__file__).parents[3] / "prompts" / filename
    try:
        return Template(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvalGenerationError(f"Could not load eval prompt {filename}: {exc}") from exc
