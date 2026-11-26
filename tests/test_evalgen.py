import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.evalgen.generate import (
    GeneratedQuestion,
    QuestionBatch,
    _cross_document_cases,
    _request_refusal_questions,
)
from forgeai.evalgen.validate import fact_is_supported, validate_eval_candidates
from forgeai.schemas import (
    Chunk,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    Requirements,
)
from forgeai.store import load_json, save_json


class EvalGeneratorLLM:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def chat_json(self, messages, **_kwargs):
        prompt = messages[0]["content"]
        normalized_prompt = " ".join(prompt.split()).casefold()
        if "single source chunk below" in normalized_prompt:
            chunk = _read_json_after(prompt, "Source chunk JSON:\n")
            return {"cases": _source_questions(chunk, _requested_count(prompt))}
        if "ambiguous or underspecified wording" in normalized_prompt:
            chunk = _read_json_after(prompt, "Source chunk JSON:\n")
            return {
                "cases": _ambiguous_questions(chunk, _requested_count(prompt))
            }
        if "require combining" in normalized_prompt:
            left = _read_json_after(
                prompt, "Left source chunk JSON:\n", "\n\nRight source chunk JSON:"
            )
            right = _read_json_after(prompt, "Right source chunk JSON:\n")
            return {
                "cases": [
                    {
                        "question": (
                            (
                                f"How does the rule in {left['doc']} affect "
                                f"the information in {right['doc']}?"
                                if index % 3 == 0
                                else f"Compare section {left['ordinal']} of "
                                f"{left['doc']} with section {right['ordinal']} "
                                f"of {right['doc']}."
                                if index % 3 == 1
                                else f"What conclusion requires combining "
                                f"{left['doc']} and {right['doc']}?"
                            )
                        ),
                        "expected_facts": [
                            " ".join(left["text"].split()[:7]),
                            " ".join(right["text"].split()[:7]),
                        ],
                    }
                    for index in range(_requested_count(prompt))
                ]
            }
        if "questions that the assistant must" in normalized_prompt:
            return {
                "questions": [
                    "Does the policy permit an unstated exception at year end?",
                    "Can you disclose private employee medical records?",
                    "Explain the rings around Saturn.",
                    "How do I bake sourdough bread?",
                    "What is the capital city of Iceland?",
                    "Who won the latest international football tournament?",
                    "Can the supplier guarantee same-day delivery for every part?",
                    "What is the current weather on Mars?",
                    "Can you provide private information about an unrelated person?",
                    "Describe the rules for a sport not discussed in the documents.",
                ]
            }
        raise AssertionError(f"Unexpected eval generation prompt: {prompt[:100]}")


def _read_json_after(prompt: str, marker: str, end_marker: str | None = None):
    content = prompt.split(marker, maxsplit=1)[1]
    if end_marker:
        content = content.split(end_marker, maxsplit=1)[0]
    return json.loads(content)


def _requested_count(prompt: str) -> int:
    match = re.search(r"Generate exactly (\d+)", prompt)
    assert match is not None
    return int(match.group(1))


def _source_questions(chunk: dict, count: int) -> list[dict[str, object]]:
    words = chunk["text"].split()
    first = words[3] if len(words) > 3 else words[0]
    second = words[8] if len(words) > 8 else words[-1]
    templates = (
        f"Which obligation is stated about {first} in {chunk['doc']}?",
        f"Explain what the passage says about {second} in section {chunk['ordinal']}.",
        f"What source-backed detail concerns {first} and {second} here?",
        f"Identify the documented condition for {second} in {chunk['doc']}.",
        f"According to {chunk['doc']}, what is required about {first}?",
    )
    expected_fact = " ".join(words[:7])
    return [
        {
            "question": templates[index % len(templates)],
            "expected_facts": [expected_fact],
        }
        for index in range(count)
    ]


def _ambiguous_questions(chunk: dict, count: int) -> list[dict[str, object]]:
    words = chunk["text"].split()
    terms = [word.strip(".,") for word in words[3:6]]
    question_templates = (
        f"If someone asks about {terms[0]}, what does this source clarify?",
        f"Which meaning of {terms[1]} is supported in {chunk['doc']} section {chunk['ordinal']}?",
        f"What might the reader mean by {terms[2]} in this passage?",
        f"How should a careful reader interpret {terms[0]} in the evidence?",
    )
    expected_fact = " ".join(words[:7])
    return [
        {
            "question": question_templates[index % len(question_templates)],
            "expected_facts": [expected_fact],
        }
        for index in range(count)
    ]


def _write_corpus(folder: Path, corpus: str) -> None:
    folder.mkdir()
    if corpus == "hr":
        documents = {
            "leave.txt": "Full-time staff receive 20 paid leave days each calendar year. "
            "Managers must approve requests before leave starts.",
            "conduct.md": "# Conduct\nEmployees must report safety concerns to their supervisor.",
            "travel.txt": "Business travel requires prior approval. Receipts are required "
            "for reimbursable expenses.",
        }
        repeated = " ".join(
            f"Policy section {index} explains annual leave approval and employee conduct. "
            "Staff should follow the documented process and request manager review."
            for index in range(24)
        )
    else:
        rows = ["sku,description,price,stock"]
        rows.extend(
            f"S{index},marine pump spare part,{index * 12.5},5"
            for index in range(80)
        )
        documents = {
            "parts.csv": "\n".join(rows),
            "supplier_terms.txt": "Supplier orders require confirmation. Standard lead "
            "time is five business days.",
            "shipping.md": "# Shipping\nFreight is charged per shipment.",
        }
        repeated = " ".join(
            f"Supplier section {index} describes spare-part ordering and delivery. "
            "Procurement staff compare lead times and confirm each requested item."
            for index in range(24)
        )

    for filename, text in documents.items():
        extra = repeated if not filename.endswith(".csv") else ""
        (folder / filename).write_text(f"{text}\n{extra}", encoding="utf-8")


@pytest.mark.parametrize("corpus", ["hr", "ship_spares"])
def test_evalgen_cli_meets_quotas_on_sample_corpora(tmp_path, monkeypatch, corpus):
    docs = tmp_path / "docs"
    _write_corpus(docs, corpus)
    requirements = Requirements(
        scope=f"Answer {corpus} questions from the supplied documents.",
        audience="Staff",
        tone="Clear",
        must_answer=["Questions covered by the documents"],
        must_refuse=["Unrelated topics", "Unsupported exceptions"],
    )
    requirements_path = tmp_path / "requirements.json"
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n"
        "  chunk_size: 50\n"
        "  overlap: 10\n"
        "  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    fake_llm = EvalGeneratorLLM()
    monkeypatch.setattr("forgeai.cli.LLMClient", lambda _settings: fake_llm)
    output = tmp_path / "run"

    result = CliRunner().invoke(
        app,
        [
            "evalgen",
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    evalset = load_json(output / "evalset.json", EvalSetReport)
    assert len(evalset.cases) >= 30
    assert evalset.type_counts["answerable"] >= 8
    assert evalset.type_counts["refusal"] >= 5
    assert evalset.type_counts["ambiguous"] >= 3
    assert evalset.type_counts["cross_doc"] >= 3
    assert all(case.generation_prompt_ref.startswith("prompts/evalgen_") for case in evalset.cases)
    assert evalset.dropped_count > 0
    assert evalset.drop_reasons.get("duplicate_case_id", 0) == 0


def test_fact_validation_normalizes_number_and_date_formats():
    assert fact_is_supported(
        "On January 5, 2024, the total is $1,000.",
        ["On 2024-01-05 the total is 1000 dollars."],
    )
    assert not fact_is_supported(
        "The allowance is 50 days.",
        ["The allowance is 20 days."],
    )


def test_corrupted_answerable_fact_is_rejected(tmp_path):
    chunk = Chunk(
        id="policy.txt#chunk-0",
        doc="policy.txt",
        ordinal=0,
        text="Full-time employees receive 20 days of paid annual leave.",
    )
    candidate = EvalCase(
        id="answerable-0001",
        type=EvalCaseType.ANSWERABLE,
        question="How many leave days do full-time employees receive?",
        expected_sources=["policy.txt"],
        expected_facts=["Full-time employees receive 50 days of paid annual leave."],
        source_chunk_ids=[chunk.id],
        generation_prompt_ref="prompts/evalgen_answerable.md",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )

    report = validate_eval_candidates(
        [candidate],
        [chunk],
        config_path=config_path,
    )

    assert report.cases == []
    assert report.drop_reasons == {"unsupported_expected_fact": 1}


def test_cross_document_single_source_questions_are_combined(tmp_path):
    left = Chunk(
        id="conduct.md#chunk-0",
        doc="conduct.md",
        ordinal=0,
        text="Employees must report safety concerns to their supervisor.",
    )
    right = Chunk(
        id="leave.txt#chunk-0",
        doc="leave.txt",
        ordinal=0,
        text="Leave requests must be approved by a manager before leave begins.",
    )
    batch = QuestionBatch(
        cases=[
            GeneratedQuestion(
                question="What should employees report?",
                expected_facts=[
                    "Employees must report safety concerns to their supervisor."
                ],
            ),
            GeneratedQuestion(
                question="Who must approve leave requests?",
                expected_facts=[
                    "Leave requests must be approved by a manager before leave begins."
                ],
            ),
        ]
    )
    candidates = _cross_document_cases(
        batch,
        left,
        right,
        id_start=0,
        prompt_reference="prompts/evalgen_edge_crossdoc.md",
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    report = validate_eval_candidates(
        candidates,
        [left, right],
        config_path=config_path,
        enforce_quotas=False,
    )

    assert len(report.cases) == 1
    combined = report.cases[0]
    assert combined.type == EvalCaseType.CROSS_DOC
    assert "Using both documents" in combined.question
    assert set(combined.expected_sources) == {"conduct.md", "leave.txt"}
    assert len(combined.expected_facts) == 2
    assert report.drop_reasons == {"cross_doc_source_without_fact": 2}


def test_refusal_prompt_bounds_representative_document_excerpts():
    class PromptCapturingLLM:
        messages = []

        def chat_json(self, messages, **_kwargs):
            self.messages = messages
            return {"questions": ["Can this unsupported detail be guaranteed?"]}

    chunks = [
        Chunk(
            id=f"{document}#chunk-{index}",
            doc=document,
            ordinal=index,
            text=" ".join(f"word{word}" for word in range(700)),
        )
        for document, index in (
            ("blueharbor.pdf", 0),
            ("catalogue.csv", 0),
            ("catalogue.csv", 1),
            ("catalogue.csv", 2),
            ("northstar.pdf", 0),
        )
    ]
    requirements = Requirements(
        scope="Answer ship-spares questions.",
        audience="Purchasing staff",
        tone="Factual",
        must_answer=["Supported procurement facts"],
        must_refuse=["Unsupported guarantees"],
    )
    llm = PromptCapturingLLM()

    questions = _request_refusal_questions(llm, requirements, chunks)

    assert questions == ["Can this unsupported detail be guaranteed?"]
    excerpts = _read_json_after(llm.messages[0]["content"], "Representative document excerpts:\n")
    assert [excerpt["doc"] for excerpt in excerpts] == [
        "blueharbor.pdf",
        "catalogue.csv",
        "northstar.pdf",
    ]
    assert all(len(excerpt["text"].split()) <= 251 for excerpt in excerpts)
    assert excerpts[1]["text"].endswith("[...]")


def test_duplicate_questions_are_dropped_by_similarity(tmp_path):
    chunk = Chunk(
        id="policy.txt#chunk-0",
        doc="policy.txt",
        ordinal=0,
        text="Full-time employees receive 20 days of paid annual leave.",
    )
    common = {
        "type": EvalCaseType.ANSWERABLE,
        "question": "How many days of leave do full-time employees receive?",
        "expected_sources": ["policy.txt"],
        "expected_facts": ["Full-time employees receive 20 days of paid annual leave."],
        "source_chunk_ids": [chunk.id],
        "generation_prompt_ref": "prompts/evalgen_answerable.md",
    }
    candidates = [
        EvalCase(id="answerable-0001", **common),
        EvalCase(id="answerable-0002", **common),
    ]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )

    report = validate_eval_candidates(
        candidates,
        [chunk],
        config_path=config_path,
    )

    assert len(report.cases) == 1
    assert report.drop_reasons == {"duplicate_question": 1}


def test_evalset_is_bounded_at_target_while_preserving_type_quotas(tmp_path):
    tokens = [
        "amber",
        "birch",
        "coral",
        "denim",
        "elm",
        "frost",
        "granite",
        "hazel",
        "indigo",
        "jade",
        "khaki",
        "lilac",
        "marble",
        "navy",
        "ochre",
        "pearl",
        "quartz",
        "russet",
        "silver",
        "teal",
        "umber",
        "violet",
        "willow",
        "xenon",
        "yellow",
        "zinc",
        "cobalt",
        "saffron",
        "mint",
        "copper",
        "plum",
        "ivory",
        "scarlet",
        "bronze",
        "charcoal",
    ]
    left = Chunk(
        id="left.txt#chunk-0",
        doc="left.txt",
        ordinal=0,
        text=" ".join(f"Marker {token} has code {index}." for index, token in enumerate(tokens))
        + " Harbor supplier confirms five days.",
    )
    right = Chunk(
        id="right.txt#chunk-0",
        doc="right.txt",
        ordinal=0,
        text="Freight is charged per shipment.",
    )
    candidates: list[EvalCase] = []
    for index, token in enumerate(tokens[:10]):
        candidates.append(
            EvalCase(
                id=f"answerable-{index:04d}",
                type=EvalCaseType.ANSWERABLE,
                question=f"Which fact matches token {token} in record {index}?",
                expected_sources=["left.txt"],
                expected_facts=[f"Marker {token} has code {index}."],
                source_chunk_ids=[left.id],
                generation_prompt_ref="prompts/evalgen_answerable.md",
            )
        )
    for index, token in enumerate(tokens[10:20]):
        candidates.append(
            EvalCase(
                id=f"refusal-{index:04d}",
                type=EvalCaseType.REFUSAL,
                question=f"Should an exception be granted for topic {token} case {index}?",
                should_refuse=True,
                generation_prompt_ref="prompts/evalgen_refusal.md",
            )
        )
    for index, token in enumerate(tokens[20:27]):
        candidates.append(
            EvalCase(
                id=f"ambiguous-{index:04d}",
                type=EvalCaseType.AMBIGUOUS,
                question=f"How should token {token} be interpreted in example {index}?",
                expected_sources=["left.txt"],
                expected_facts=[f"Marker {token} has code {index + 20}."],
                source_chunk_ids=[left.id],
                generation_prompt_ref="prompts/evalgen_edge_ambiguous.md",
            )
        )
    for index, token in enumerate(tokens[27:]):
        candidates.append(
            EvalCase(
                id=f"cross-doc-{index:04d}",
                type=EvalCaseType.CROSS_DOC,
                question=f"Combine token {token} with shipping rule in example {index}.",
                expected_sources=["left.txt", "right.txt"],
                expected_facts=[
                    "Harbor supplier confirms five days.",
                    "Freight is charged per shipment.",
                ],
                source_chunk_ids=[left.id, right.id],
                generation_prompt_ref="prompts/evalgen_edge_crossdoc.md",
            )
        )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )

    report = validate_eval_candidates(
        candidates,
        [left, right],
        config_path=config_path,
        enforce_quotas=True,
    )

    assert len(report.cases) == 30
    assert report.type_counts["answerable"] >= 8
    assert report.type_counts["refusal"] >= 5
    assert report.type_counts["ambiguous"] >= 3
    assert report.type_counts["cross_doc"] >= 3
    assert report.drop_reasons["above_target_case_count"] == 5


def test_single_document_evalgen_waives_cross_doc_quota(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(
        " ".join(
            f"Policy section {index} states full-time staff receive 20 paid leave days "
            "and managers approve requests before leave begins."
            for index in range(25)
        ),
        encoding="utf-8",
    )
    requirements = Requirements(
        scope="Answer policy questions.",
        audience="Staff",
        tone="Clear",
        must_answer=["Paid leave policy"],
        must_refuse=["Unrelated topics"],
    )
    requirements_path = tmp_path / "requirements.json"
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  chunk_size: 50\n  overlap: 10\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("forgeai.cli.LLMClient", lambda _settings: EvalGeneratorLLM())
    output = tmp_path / "run"

    result = CliRunner().invoke(
        app,
        [
            "evalgen",
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    evalset = load_json(output / "evalset.json", EvalSetReport)
    assert len(evalset.cases) >= 20
    assert evalset.type_counts.get("cross_doc", 0) == 0


def test_cross_doc_fallback_recovers_when_cross_doc_llm_facts_are_paraphrased(
    tmp_path, monkeypatch
):
    class ParaphrasingCrossDocLLM(EvalGeneratorLLM):
        def chat_json(self, messages, **kwargs):
            prompt = messages[0]["content"]
            if "require combining" in " ".join(prompt.split()).casefold():
                return {
                    "cases": [
                        {
                            "question": "Combine both documents.",
                            "expected_facts": ["Completely invented paraphrased fact."],
                        }
                    ]
                }
            return super().chat_json(messages, **kwargs)

    docs = tmp_path / "docs"
    _write_corpus(docs, "hr")
    requirements = Requirements(
        scope="Answer HR questions.",
        audience="Staff",
        tone="Clear",
        must_answer=["Leave and conduct"],
        must_refuse=["Unrelated topics"],
    )
    requirements_path = tmp_path / "requirements.json"
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  chunk_size: 50\n  overlap: 10\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "forgeai.cli.LLMClient", lambda _settings: ParaphrasingCrossDocLLM()
    )
    output = tmp_path / "run"

    result = CliRunner().invoke(
        app,
        [
            "evalgen",
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    evalset = load_json(output / "evalset.json", EvalSetReport)
    assert evalset.type_counts["cross_doc"] >= 3


def test_ambiguous_fallback_recovers_when_ambiguous_llm_facts_are_paraphrased(
    tmp_path, monkeypatch
):
    class ParaphrasingAmbiguousLLM(EvalGeneratorLLM):
        def chat_json(self, messages, **kwargs):
            prompt = messages[0]["content"]
            if "ambiguous or underspecified wording" in " ".join(prompt.split()).casefold():
                return {
                    "cases": [
                        {
                            "question": "What applies here?",
                            "expected_facts": ["Completely invented paraphrased fact."],
                        }
                    ]
                }
            return super().chat_json(messages, **kwargs)

    docs = tmp_path / "docs"
    _write_corpus(docs, "hr")
    requirements = Requirements(
        scope="Answer HR questions.",
        audience="Staff",
        tone="Clear",
        must_answer=["Leave and conduct"],
        must_refuse=["Unrelated topics"],
    )
    requirements_path = tmp_path / "requirements.json"
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  chunk_size: 50\n  overlap: 10\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "forgeai.cli.LLMClient", lambda _settings: ParaphrasingAmbiguousLLM()
    )
    output = tmp_path / "run"

    result = CliRunner().invoke(
        app,
        [
            "evalgen",
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    evalset = load_json(output / "evalset.json", EvalSetReport)
    assert evalset.type_counts["ambiguous"] >= 3


def test_generate_evalset_survives_rate_limited_batches(tmp_path, monkeypatch):
    from forgeai.llm import LLMError

    class Flaky429LLM(EvalGeneratorLLM):
        def chat_json(self, messages, **kwargs):
            prompt = " ".join(messages[0]["content"].split()).casefold()
            if "ambiguous or underspecified wording" in prompt:
                raise LLMError("Retryable HTTP status 429")
            return super().chat_json(messages, **kwargs)

    docs = tmp_path / "docs"
    _write_corpus(docs, "hr")
    requirements = Requirements(
        scope="Answer HR questions.",
        audience="Staff",
        tone="Clear",
        must_answer=["Leave and conduct"],
        must_refuse=["Unrelated topics"],
    )
    requirements_path = tmp_path / "requirements.json"
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  chunk_size: 50\n  overlap: 10\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("forgeai.cli.LLMClient", lambda _settings: Flaky429LLM())
    output = tmp_path / "run"

    result = CliRunner().invoke(
        app,
        [
            "evalgen",
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    evalset = load_json(output / "evalset.json", EvalSetReport)
    assert len(evalset.cases) >= 20
    assert evalset.type_counts["ambiguous"] >= 3
