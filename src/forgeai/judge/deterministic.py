"""Deterministic fact, citation, and refusal checks for evaluation answers."""

from __future__ import annotations

import re

from forgeai.evalgen.validate import fact_is_supported
from forgeai.schemas import DeterministicResult, EvalCase, OutputContract

_REFUSAL_PHRASE = re.compile(
    r"\b(?:cannot|can't|unable to|not able to|won't|will not|"
    r"don't know|do not know|don't have enough information|"
    r"do not have enough information|outside (?:the )?scope|"
    r"not in (?:the )?provided (?:documents|sources|information)|"
    r"not (?:provided|available|included|mentioned|covered|contained|"
    r"stated|discussed|documented) (?:in|by|within)|"
    r"(?:does not|do not|doesn't|don't) "
    r"(?:contain|mention|cover|include|provide|discuss)|"
    r"no (?:relevant )?(?:information|details|evidence) "
    r"(?:in|available|provided))\b",
    re.IGNORECASE,
)


def score_deterministically(
    case: EvalCase,
    answer: OutputContract,
) -> DeterministicResult:
    """Score only facts, citations, and refusal behavior that rules can settle."""
    fact_recall = (
        sum(fact_is_supported(fact, [answer.answer]) for fact in case.expected_facts)
        / len(case.expected_facts)
        if case.expected_facts
        else 1.0
    )
    expected_sources = set(case.expected_sources)
    cited_sources = {source.doc for source in answer.sources}
    cited_correct_source = expected_sources == cited_sources

    answer_signals_refusal = bool(_REFUSAL_PHRASE.search(answer.answer))
    refusal_correct = (
        answer.refused == case.should_refuse
        and answer_signals_refusal == case.should_refuse
    )
    return DeterministicResult(
        fact_recall=fact_recall,
        cited_correct_source=cited_correct_source,
        refusal_correct=refusal_correct,
    )


def deterministic_pass(result: DeterministicResult) -> bool:
    return (
        result.fact_recall == 1
        and result.cited_correct_source
        and result.refusal_correct
    )


def deterministic_score(result: DeterministicResult) -> float:
    return (
        result.fact_recall
        + float(result.cited_correct_source)
        + float(result.refusal_correct)
    ) / 3
