"""Deterministic source validation, similarity deduplication, and quotas."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from forgeai.config import load_config
from forgeai.ingest.index import HybridIndex, configured_embedder
from forgeai.schemas import (
    Chunk,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
)

logger = logging.getLogger(__name__)

MINIMUM_CASE_COUNT = 20
TARGET_CASE_COUNT = 30
TYPE_QUOTAS = {
    EvalCaseType.ANSWERABLE: 8,
    EvalCaseType.REFUSAL: 5,
    EvalCaseType.AMBIGUOUS: 3,
    EvalCaseType.CROSS_DOC: 3,
}
_DUPLICATE_SIMILARITY_THRESHOLD = 0.92
_FUZZY_FACT_THRESHOLD = 0.82
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "per",
    "the",
    "to",
    "was",
    "were",
    "with",
}
_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_PATTERN = "|".join(
    sorted((re.escape(name) for name in _MONTHS), key=len, reverse=True)
)
_MONTH_FIRST_DATE = re.compile(
    rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?"
    r"(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_DAY_FIRST_DATE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\.?\s+(\d{{4}})\b",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)")


class EvalValidationError(ValueError):
    """Raised when the validated cases do not meet required type quotas."""


def validate_eval_candidates(
    candidates: Sequence[EvalCase],
    source_chunks: Sequence[Chunk],
    *,
    config_path: Path | str | None = None,
    enforce_quotas: bool = False,
) -> EvalSetReport:
    source_map = {chunk.id: chunk for chunk in source_chunks}
    drop_reasons: Counter[str] = Counter()
    valid: list[EvalCase] = []
    seen_case_ids: set[str] = set()

    for candidate in candidates:
        reason = _candidate_drop_reason(candidate, source_map, seen_case_ids)
        if reason:
            drop_reasons[reason] += 1
            continue
        seen_case_ids.add(candidate.id)
        valid.append(candidate)

    deduplicated = _drop_similar_questions(
        valid,
        config_path=config_path,
        drop_reasons=drop_reasons,
    )
    deduplicated = _limit_to_target_count(deduplicated, drop_reasons)
    type_counts = Counter(case.type.value for case in deduplicated)
    dropped_count = len(candidates) - len(deduplicated)

    logger.info(
        "Eval validation candidates=%d kept=%d dropped=%d reasons=%s",
        len(candidates),
        len(deduplicated),
        dropped_count,
        dict(sorted(drop_reasons.items())),
    )
    if len(deduplicated) < TARGET_CASE_COUNT:
        logger.warning(
            "Validated eval set has %d cases, below the target of %d.",
            len(deduplicated),
            TARGET_CASE_COUNT,
        )

    report = EvalSetReport(
        cases=deduplicated,
        candidate_count=len(candidates),
        dropped_count=dropped_count,
        drop_reasons=dict(sorted(drop_reasons.items())),
        type_counts=dict(sorted(type_counts.items())),
        target_case_count=TARGET_CASE_COUNT,
        minimum_case_count=MINIMUM_CASE_COUNT,
    )
    if enforce_quotas:
        doc_count = len({chunk.doc for chunk in source_chunks})
        _ensure_quotas(report, doc_count=doc_count)
    return report


def _limit_to_target_count(
    cases: list[EvalCase],
    drop_reasons: Counter[str],
) -> list[EvalCase]:
    if len(cases) <= TARGET_CASE_COUNT:
        return cases

    selected_indices: set[int] = set()
    for case_type, minimum in TYPE_QUOTAS.items():
        matching = [
            index for index, case in enumerate(cases) if case.type == case_type
        ]
        selected_indices.update(matching[:minimum])

    remaining = TARGET_CASE_COUNT - len(selected_indices)
    for index in range(len(cases)):
        if remaining == 0:
            break
        if index not in selected_indices:
            selected_indices.add(index)
            remaining -= 1

    drop_reasons["above_target_case_count"] += len(cases) - len(selected_indices)
    return [case for index, case in enumerate(cases) if index in selected_indices]


def fact_is_supported(expected_fact: str, source_texts: Sequence[str]) -> bool:
    expected_tokens = _content_tokens(expected_fact)
    if not expected_tokens:
        return False
    expected_numbers = _numeric_tokens(expected_tokens)
    for source_text in source_texts:
        source_tokens = _content_tokens(source_text)
        if _contains_sequence(source_tokens, expected_tokens):
            return True
        source_numbers = _numeric_tokens(source_tokens)
        if not expected_numbers.issubset(source_numbers):
            continue
        minimum = max(1, len(expected_tokens) - 2)
        maximum = min(len(source_tokens), len(expected_tokens) + 2)
        for width in range(minimum, maximum + 1):
            for start in range(len(source_tokens) - width + 1):
                window = source_tokens[start : start + width]
                if not expected_numbers.issubset(_numeric_tokens(window)):
                    continue
                word_tokens = [
                    token
                    for token in expected_tokens
                    if not _is_numeric_token(token)
                ]
                window_words = [
                    token for token in window if not _is_numeric_token(token)
                ]
                if word_tokens and not set(word_tokens).issubset(set(window_words)):
                    continue
                ratio = SequenceMatcher(
                    None,
                    " ".join(expected_tokens),
                    " ".join(window),
                ).ratio()
                if ratio >= _FUZZY_FACT_THRESHOLD:
                    return True
    return False


def _candidate_drop_reason(
    candidate: EvalCase,
    source_map: dict[str, Chunk],
    seen_case_ids: set[str],
) -> str | None:
    if not candidate.id.strip() or not candidate.question.strip():
        return "empty_id_or_question"
    if candidate.id in seen_case_ids:
        return "duplicate_case_id"
    if candidate.type == EvalCaseType.REFUSAL:
        if not candidate.should_refuse:
            return "refusal_case_not_marked"
        return None

    if not candidate.source_chunk_ids:
        return "missing_source_chunks"
    chunks = [source_map.get(chunk_id) for chunk_id in candidate.source_chunk_ids]
    if any(chunk is None for chunk in chunks):
        return "unknown_source_chunk"
    source_chunks = [chunk for chunk in chunks if chunk is not None]
    source_names = {chunk.doc for chunk in source_chunks}
    if set(candidate.expected_sources) != source_names:
        return "expected_source_mismatch"
    if candidate.type == EvalCaseType.CROSS_DOC and len(source_names) < 2:
        return "cross_doc_requires_multiple_documents"
    if not candidate.expected_facts:
        return "missing_expected_facts"

    texts = [chunk.text for chunk in source_chunks]
    if any(not fact_is_supported(fact, texts) for fact in candidate.expected_facts):
        return "unsupported_expected_fact"
    if candidate.type == EvalCaseType.CROSS_DOC:
        for chunk in source_chunks:
            if not any(
                fact_is_supported(fact, [chunk.text])
                for fact in candidate.expected_facts
            ):
                return "cross_doc_source_without_fact"
    return None


def _drop_similar_questions(
    cases: list[EvalCase],
    *,
    config_path: Path | str | None,
    drop_reasons: Counter[str],
) -> list[EvalCase]:
    if len(cases) < 2:
        return cases
    question_chunks = [
        Chunk(
            id=f"eval-question-{index}",
            doc="eval-question",
            text=case.question,
            ordinal=index,
        )
        for index, case in enumerate(cases)
    ]
    config = load_config(config_path)
    index = HybridIndex(
        question_chunks,
        alpha=0,
        embedder=configured_embedder(config.retrieval),
    )
    retained_ids: set[str] = set()
    kept: list[EvalCase] = []
    for case, question_chunk in zip(cases, question_chunks, strict=True):
        matches = index.search(case.question, top_k=len(question_chunks))
        if any(
            chunk.id in retained_ids and score >= _DUPLICATE_SIMILARITY_THRESHOLD
            for chunk, score in matches
        ):
            drop_reasons["duplicate_question"] += 1
            continue
        kept.append(case)
        retained_ids.add(question_chunk.id)
    return kept


def _ensure_quotas(report: EvalSetReport, *, doc_count: int = 2) -> None:
    quotas = {
        case_type: minimum
        for case_type, minimum in TYPE_QUOTAS.items()
        if doc_count >= 2 or case_type != EvalCaseType.CROSS_DOC
    }
    unmet = {
        case_type.value: {
            "required": minimum,
            "actual": report.type_counts.get(case_type.value, 0),
        }
        for case_type, minimum in quotas.items()
        if report.type_counts.get(case_type.value, 0) < minimum
    }
    if len(report.cases) < MINIMUM_CASE_COUNT or unmet:
        raise EvalValidationError(
            "Validated eval set does not meet minimum requirements: "
            f"cases={len(report.cases)}/{MINIMUM_CASE_COUNT}, quotas={unmet}, "
            f"dropped={report.drop_reasons}"
        )


def _content_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = normalized.replace("$", " usd ").replace("€", " eur ").replace("£", " gbp ")
    normalized = re.sub(r"\bdollars?\b", " usd ", normalized)
    normalized = re.sub(r"\beuros?\b", " eur ", normalized)
    normalized = re.sub(r"\bpounds?\b", " gbp ", normalized)
    normalized = normalized.replace("%", " percent ")
    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalized)
    normalized = _replace_dates(normalized)
    tokens = re.findall(r"date\d{8}|[a-z]+|\d+(?:\.\d+)?", normalized)
    normalized_tokens = [_NUMBER_WORDS.get(token, token) for token in tokens]
    for index in range(len(normalized_tokens) - 1):
        if normalized_tokens[index] in {"usd", "eur", "gbp"} and _is_numeric_token(
            normalized_tokens[index + 1]
        ):
            normalized_tokens[index], normalized_tokens[index + 1] = (
                normalized_tokens[index + 1],
                normalized_tokens[index],
            )
    return [token for token in normalized_tokens if token not in _STOPWORDS]


def _replace_dates(text: str) -> str:
    def month_first(match: re.Match[str]) -> str:
        month = _MONTHS[match.group(1).casefold()[:3]]
        return _date_token(
            int(match.group(3)) if match.group(3) else 0,
            month,
            int(match.group(2)),
        )

    def day_first(match: re.Match[str]) -> str:
        return _date_token(
            int(match.group(3)),
            _MONTHS[match.group(2).casefold()[:3]],
            int(match.group(1)),
        )

    def iso(match: re.Match[str]) -> str:
        return _date_token(int(match.group(1)), int(match.group(2)), int(match.group(3)))

    def numeric(match: re.Match[str]) -> str:
        year = int(match.group(3))
        if year < 100:
            year += 2000 if year < 70 else 1900
        return _date_token(year, int(match.group(1)), int(match.group(2)))

    text = _MONTH_FIRST_DATE.sub(month_first, text)
    text = _DAY_FIRST_DATE.sub(day_first, text)
    text = _ISO_DATE.sub(iso, text)
    return _NUMERIC_DATE.sub(numeric, text)


def _date_token(year: int, month: int, day: int) -> str:
    if year == 0:
        return f"date0000{month:02d}{day:02d}"
    try:
        return f"date{date(year, month, day):%Y%m%d}"
    except ValueError:
        return f"{year:04d} {month:02d} {day:02d}"


def _numeric_tokens(tokens: Sequence[str]) -> set[str]:
    return {token for token in tokens if _is_numeric_token(token)}


def _is_numeric_token(token: str) -> bool:
    return token.startswith("date") or token[:1].isdigit()


def _contains_sequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    width = len(needle)
    return any(
        list(haystack[start : start + width]) == list(needle)
        for start in range(len(haystack) - width + 1)
    )
