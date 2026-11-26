from pathlib import Path

import pytest

from forgeai.ingest.loaders import DocumentLoadError
from forgeai.intake.digest import build_doc_digest
from forgeai.intake.interviewer import (
    AnswerResolution,
    ClarifyingQuestions,
    build_requirements,
    collect_answers,
    propose_questions,
    run_intake,
)
from forgeai.schemas import AnswersFile, Clarification


class TenQuestionLLM:
    def chat_json(self, messages, **kwargs):
        return {"questions": [f"Question {index}?" for index in range(10)]}


class RequirementLLM:
    def chat_json(self, messages, **kwargs):
        return {
            "scope": "Answer leave policy questions.",
            "audience": "Employees",
            "tone": "Clear and professional",
            "must_answer": ["annual leave allowance"],
            "must_refuse": ["unrelated topics"],
            "warnings": ["Any manager can approve leave requests."],
        }


class BrokenBriefLLM:
    def __init__(self):
        self.calls = 0

    def chat_json(self, messages, **kwargs):
        prompt = messages[0]["content"]
        assert "Need help with university apply." in prompt
        self.calls += 1
        if self.calls == 1:
            return {"questions": ["Who is the audience?"]}
        return {
            "scope": "Answer admissions questions using the supplied FAQ.",
            "audience": "University applicants",
            "tone": "Clear",
            "must_answer": ["application deadlines and fee"],
            "must_refuse": ["unsupported housing promises"],
            "warnings": [],
        }


def test_digest_samples_documents_within_character_budget(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text(
        "# Leave Policy\n\n" + "Annual leave is approved by managers. " * 20,
        encoding="utf-8",
    )

    digest = build_doc_digest(
        docs,
        chunk_size=10,
        overlap=2,
        max_total_chars=300,
        max_samples_per_doc=3,
    )

    assert len(digest.documents) == 1
    assert digest.documents[0].headings == ["Leave Policy"]
    assert sum(map(len, digest.documents[0].sampled_chunks)) <= 300
    assert all("policy.md#chunk-" in sample for sample in digest.documents[0].sampled_chunks)


def test_empty_document_folder_has_clear_error(tmp_path):
    with pytest.raises(DocumentLoadError, match="No supported"):
        build_doc_digest(tmp_path)


def test_adversarial_question_list_is_limited_before_prompts():
    digest = build_doc_digest(
        Path(__file__).parents[1] / "samples" / "fixture_docs",
        chunk_size=60,
        overlap=10,
    )
    questions = propose_questions(
        "An assistant for the leave policy.", digest, TenQuestionLLM()  # type: ignore[arg-type]
    )
    asked: list[str] = []
    answers = collect_answers(
        questions,
        answer_prompt=lambda question: asked.append(question) or "Use a neutral default.",
    )

    assert len(questions.questions) == 5
    assert len(asked) == 5
    assert len(answers.clarifications) == 5


def test_auto_and_answers_file_are_noninteractive():
    questions = ClarifyingQuestions(questions=["Who is the audience?", "Which tone?"])
    asked: list[str] = []
    automatic = collect_answers(
        questions,
        auto=True,
        answer_prompt=lambda question: asked.append(question) or "unexpected",
    )
    supplied = collect_answers(
        questions,
        answers_file=AnswersFile(answers={"Who is the audience?": "Crew"}),
    )

    assert not asked
    assert len(automatic.clarifications) == 2
    assert automatic.warnings
    assert supplied.clarifications[0].a == "Crew"
    assert supplied.clarifications[1].a
    assert supplied.warnings


def test_requirements_are_returned_as_typed_artifact():
    digest = build_doc_digest(
        Path(__file__).parents[1] / "samples" / "fixture_docs",
        chunk_size=60,
        overlap=10,
    )
    answers = AnswerResolution(
        clarifications=[Clarification(q="Who is the audience?", a="Employees")]
    )
    requirements = build_requirements(
        "An assistant for the leave policy.",
        digest,
        answers,
        RequirementLLM(),  # type: ignore[arg-type]
    )

    assert requirements.must_answer == ["annual leave allowance"]
    assert requirements.clarifications[0].a == "Employees"
    assert requirements.warnings == []


def test_broken_english_brief_completes_intake_with_typed_requirements():
    digest = build_doc_digest(
        Path(__file__).parents[1] / "samples" / "fixture_docs",
        chunk_size=60,
        overlap=10,
    )
    llm = BrokenBriefLLM()

    requirements = run_intake(
        "Need help with university apply. Tell deadline? fee? No fake.",
        digest,
        llm,  # type: ignore[arg-type]
        auto=True,
    )

    assert llm.calls == 2
    assert requirements.must_answer == ["application deadlines and fee"]


def test_intake_falls_back_deterministically_on_llm_error():
    from forgeai.llm import LLMError

    digest = build_doc_digest(
        Path(__file__).parents[1] / "samples" / "fixture_docs",
        chunk_size=60,
        overlap=10,
    )

    class FailingIntakeLLM:
        def chat_json(self, _messages, **_kwargs):
            raise LLMError("Retryable HTTP status 429")

    requirements = run_intake(
        "Answer questions about HR leave policy.",
        digest,
        FailingIntakeLLM(),  # type: ignore[arg-type]
        auto=True,
    )

    assert requirements.must_answer
    assert requirements.must_refuse
    assert requirements.warnings
    assert requirements.clarifications[0].q == "Who is the primary audience for the assistant?"
