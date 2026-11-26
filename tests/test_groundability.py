from pathlib import Path

import pytest

from forgeai.guard.groundability import (
    AllTopicsUnsupportedError,
    assess_groundability,
    ensure_answerable,
)
from forgeai.ingest.loaders import DocumentLoadError
from forgeai.schemas import GroundabilityVerdict, Requirements


class EvidenceJudge:
    def chat_json(self, messages, **kwargs):
        prompt = messages[0]["content"].casefold()
        topic = prompt.split("\ntopic:\n", maxsplit=1)[1].split(
            "\n\nretrieved excerpts", maxsplit=1
        )[0]
        supported = "annual leave" in topic
        return {
            "can_answer": supported,
            "rationale": "The excerpt directly states the annual leave allowance."
            if supported
            else "No evidence in the excerpts answers this topic.",
        }


class NegativeEvidenceJudge:
    def chat_json(self, _messages, **_kwargs):
        return {
            "can_answer": False,
            "rationale": "The judge did not confirm that the excerpts answer the topic.",
        }


def hashing_config(tmp_path: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        "retrieval:\n"
        "  chunk_size: 60\n"
        "  overlap: 10\n"
        "  top_k: 3\n"
        "  embedding_backend: hashing\n"
        "  groundability_min_similarity: 0.2\n"
        "  groundability_supported_coverage: 0.5\n",
        encoding="utf-8",
    )
    return config


def test_unsupported_topics_move_to_refusal_and_supported_topics_remain(tmp_path):
    docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    requirements = Requirements(
        scope="Leave policy",
        audience="Employees",
        tone="Clear",
        must_answer=["annual leave days", "fusion reactor output"],
    )

    updated, report = assess_groundability(
        requirements,
        docs,
        EvidenceJudge(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    by_topic = {item.topic: item for item in report.assessments}
    assert by_topic["annual leave days"].verdict == GroundabilityVerdict.SUPPORTED
    assert by_topic["annual leave days"].similarity_coverage > 0
    assert by_topic["fusion reactor output"].verdict == GroundabilityVerdict.UNSUPPORTED
    assert updated.must_answer == ["annual leave days"]
    assert "fusion reactor output" in updated.must_refuse
    assert any("fusion reactor output" in warning for warning in updated.warnings)
    assert report.all_topics_unsupported is False


def test_all_unsupported_topics_abort_with_clear_message(tmp_path):
    docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    requirements = Requirements(
        scope="Unsupported topic",
        audience="Employees",
        tone="Clear",
        must_answer=["fusion reactor output"],
    )
    updated, report = assess_groundability(
        requirements,
        docs,
        EvidenceJudge(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    assert report.all_topics_unsupported is True
    assert updated.must_answer == []
    with pytest.raises(AllTopicsUnsupportedError, match="All requested topics"):
        ensure_answerable(report)


def test_groundability_rejects_empty_document_folder(tmp_path):
    requirements = Requirements(
        scope="Some topic",
        audience="Employees",
        tone="Clear",
        must_answer=["annual leave"],
    )
    with pytest.raises(DocumentLoadError, match="No supported"):
        assess_groundability(
            requirements,
            tmp_path,
            EvidenceJudge(),  # type: ignore[arg-type]
            config_path=hashing_config(tmp_path),
        )


def test_low_coverage_with_conflicting_judge_is_partial_not_unsupported(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.txt").write_text(
        "Full-time employees receive 20 paid leave days each calendar year.",
        encoding="utf-8",
    )
    (docs / "travel.txt").write_text(
        "Business travel requires prior manager approval before booking.",
        encoding="utf-8",
    )
    (docs / "conduct.txt").write_text(
        "Employees must report safety concerns to their supervisor.",
        encoding="utf-8",
    )
    config = hashing_config(tmp_path)
    config.write_text(
        "retrieval:\n"
        "  chunk_size: 100\n"
        "  overlap: 10\n"
        "  top_k: 3\n"
        "  embedding_backend: hashing\n"
        "  groundability_min_similarity: 0.2\n"
        "  groundability_supported_coverage: 0.5\n",
        encoding="utf-8",
    )
    requirements = Requirements(
        scope="Leave policy",
        audience="Employees",
        tone="Clear",
        must_answer=["annual paid leave allowance"],
    )

    updated, report = assess_groundability(
        requirements,
        docs,
        NegativeEvidenceJudge(),  # type: ignore[arg-type]
        config_path=config,
    )

    assessment = report.assessments[0]
    assert assessment.verdict == GroundabilityVerdict.PARTIAL
    assert assessment.similarity_coverage < 0.5
    assert report.unsupported_topics == []
    assert updated.must_answer == ["annual paid leave allowance"]
    assert "model judge did not confirm support" in assessment.note


def test_groundability_ignores_extra_judgment_fields(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text(
        "Employees receive 20 days of annual paid leave each year.",
        encoding="utf-8",
    )
    requirements = Requirements(
        scope="Leave policy",
        audience="Employees",
        tone="Clear",
        must_answer=["annual paid leave allowance"],
    )

    class ExtraFieldsJudge:
        def chat_json(self, _messages, **_kwargs):
            return {
                "can_answer": True,
                "can_action": True,
                "rationale": "Supported by leave policy.",
            }

    updated, report = assess_groundability(
        requirements,
        docs,
        ExtraFieldsJudge(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    assert updated.must_answer == ["annual paid leave allowance"]
    assert report.assessments[0].verdict == GroundabilityVerdict.SUPPORTED


def test_groundability_falls_back_deterministically_on_llm_error(tmp_path):
    from forgeai.llm import LLMError

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text(
        "Employees receive 20 days of annual paid leave each year.",
        encoding="utf-8",
    )
    requirements = Requirements(
        scope="Leave policy",
        audience="Employees",
        tone="Clear",
        must_answer=["annual paid leave allowance"],
    )

    class FailingJudge:
        def chat_json(self, _messages, **_kwargs):
            raise LLMError("Retryable HTTP status 429")

    updated, report = assess_groundability(
        requirements,
        docs,
        FailingJudge(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    assert updated.must_answer == ["annual paid leave allowance"]
    assert report.assessments[0].verdict == GroundabilityVerdict.SUPPORTED
