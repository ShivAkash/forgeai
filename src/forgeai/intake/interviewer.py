"""LLM-assisted brief clarification and typed requirement extraction."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
from string import Template

from pydantic import Field, ValidationError

from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    AnswersFile,
    Clarification,
    DocDigestBundle,
    ForgeModel,
    Requirements,
)


logger = logging.getLogger(__name__)


class IntakeError(ValueError):
    """Raised when intake prompts or model output cannot be used safely."""


class QuestionCandidates(ForgeModel):
    questions: list[str]


class ClarifyingQuestions(ForgeModel):
    questions: list[str] = Field(max_length=5)


class RequirementDraft(ForgeModel):
    scope: str
    audience: str
    tone: str
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnswerResolution(ForgeModel):
    clarifications: list[Clarification] = Field(max_length=5)
    warnings: list[str] = Field(default_factory=list)


def propose_questions(
    brief: str,
    digest: DocDigestBundle,
    llm: LLMClient,
) -> ClarifyingQuestions:
    if not brief.strip():
        raise IntakeError("Brief must not be empty")
    prompt = _load_prompt("intake_questions.md").substitute(
        brief=brief,
        digest_json=digest.model_dump_json(indent=2),
    )
    try:
        raw = llm.chat_json([{"role": "user", "content": prompt}], temperature=0)
        candidates = QuestionCandidates.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        logger.warning("Intake question proposal failed, using fallback questions: %s", exc)
        return ClarifyingQuestions(
            questions=[
                "Who is the primary audience for the assistant?",
                "What tone and level of detail should answers use?",
                "What topics outside the documents must always be refused?",
            ]
        )

    questions: list[str] = []
    seen: set[str] = set()
    for candidate in candidates.questions:
        question = " ".join(candidate.split())
        key = question.casefold()
        if question and key not in seen:
            questions.append(question)
            seen.add(key)
        if len(questions) == 5:
            break
    return ClarifyingQuestions(questions=questions)


def collect_answers(
    questions: ClarifyingQuestions,
    *,
    answers_file: AnswersFile | None = None,
    auto: bool = False,
    answer_prompt: Callable[[str], str] | None = None,
) -> AnswerResolution:
    if answers_file is not None and auto:
        raise IntakeError("Use either an answers file or --auto, not both")
    if not auto and answers_file is None and answer_prompt is None:
        raise IntakeError("Interactive intake requires an answer prompt")

    answers = answers_file.answers if answers_file else {}
    known_questions = set(questions.questions)
    warnings = [
        f"Ignored answer for a question that was not proposed: {question}"
        for question in answers
        if question not in known_questions
    ]
    clarifications: list[Clarification] = []
    for question in questions.questions[:5]:
        if question in answers and answers[question].strip():
            answer = answers[question].strip()
        elif auto or answers_file is not None:
            answer = _heuristic_answer(question)
            warnings.append(
                f"No answer supplied for {question!r}; used a conservative default."
            )
        else:
            if answer_prompt is None:
                raise IntakeError("Interactive intake requires an answer prompt")
            answer = answer_prompt(question).strip()
            if not answer:
                answer = _heuristic_answer(question)
                warnings.append(
                    f"No answer supplied for {question!r}; used a conservative default."
                )
        clarifications.append(Clarification(q=question, a=answer))
    return AnswerResolution(clarifications=clarifications, warnings=warnings)


def build_requirements(
    brief: str,
    digest: DocDigestBundle,
    answers: AnswerResolution,
    llm: LLMClient,
) -> Requirements:
    prompt = _load_prompt("intake_requirements.md").substitute(
        brief=brief,
        digest_json=digest.model_dump_json(indent=2),
        clarifications_json=answers.model_dump_json(indent=2),
    )
    warnings = _deduplicate(answers.warnings)
    try:
        raw = llm.chat_json([{"role": "user", "content": prompt}], temperature=0)
        draft = RequirementDraft.model_validate(raw)
    except (LLMError, ValidationError) as exc:
        logger.warning("Intake requirement extraction failed, using fallback: %s", exc)
        headings = [
            heading
            for doc in digest.documents
            for heading in doc.headings
            if heading.strip()
        ]
        must_answer = _deduplicate(headings[:5]) or [
            " ".join(brief.split()[:12]) or "Document-grounded questions"
        ]
        warnings = _deduplicate(
            [
                *warnings,
                "Requirement extraction fell back to deterministic brief/digest summary.",
            ]
        )
        return Requirements(
            scope="Answer strictly from the supplied documents within the user's brief.",
            audience="Target readers specified in the brief",
            tone="Clear, concise, and professional",
            must_answer=must_answer,
            must_refuse=["Topics or claims not supported by the supplied documents"],
            clarifications=answers.clarifications,
            warnings=warnings,
        )

    return Requirements(
        scope=draft.scope.strip(),
        audience=draft.audience.strip(),
        tone=draft.tone.strip(),
        must_answer=_deduplicate(draft.must_answer),
        must_refuse=_deduplicate(draft.must_refuse),
        clarifications=answers.clarifications,
        warnings=warnings,
    )


def run_intake(
    brief: str,
    digest: DocDigestBundle,
    llm: LLMClient,
    *,
    answers_file: AnswersFile | None = None,
    auto: bool = False,
    answer_prompt: Callable[[str], str] | None = None,
) -> Requirements:
    questions = propose_questions(brief, digest, llm)
    answers = collect_answers(
        questions,
        answers_file=answers_file,
        auto=auto,
        answer_prompt=answer_prompt,
    )
    return build_requirements(brief, digest, answers, llm)


def _heuristic_answer(question: str) -> str:
    lowered = question.casefold()
    if "audience" in lowered or "who will" in lowered:
        return "Use the audience stated in the brief; otherwise write for a general reader."
    if "tone" in lowered or "style" in lowered:
        return "Use a concise, clear, professional tone."
    if "format" in lowered or "output" in lowered:
        return "Follow any format stated in the brief; otherwise use concise prose."
    return "Not specified in the brief; use a conservative default and do not invent facts."


def _deduplicate(values: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(value.split())
        key = cleaned.casefold()
        if cleaned and key not in seen:
            unique.append(cleaned)
            seen.add(key)
    return unique


def _load_prompt(filename: str) -> Template:
    path = Path(__file__).parents[3] / "prompts" / filename
    try:
        return Template(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise IntakeError(f"Could not load intake prompt {filename}: {exc}") from exc
