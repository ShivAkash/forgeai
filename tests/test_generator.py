import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.generator.generate import (
    AgentGenerationError,
    generate_agent,
    generate_prompt_candidates,
)
from forgeai.generator.tool_rules import enforce_tool_rules
from forgeai.intake.digest import build_doc_digest
from forgeai.ingest.loaders import load_folder
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    Brief,
    Groundability,
    GroundabilityVerdict,
    Requirements,
    SelectedTool,
)
from forgeai.store import load_yaml, save_json


class GeneratorLLM:
    def __init__(self, proposals, retrieval=None, prompt_candidates=None):
        self.proposals = proposals
        self.retrieval = retrieval or {}
        self.prompt_candidates = prompt_candidates or []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def chat_json(self, messages, **_kwargs):
        prompt = messages[0]["content"]
        if prompt.startswith("Create a concise plan"):
            return {
                "name": "grounded-policy-assistant",
                "persona_instructions": "Be direct and concise.",
                "retrieval": self.retrieval,
            }
        if prompt.startswith("Propose only the built-in tools"):
            return {"tools": self.proposals}
        if prompt.startswith("Propose exactly three distinct"):
            return {"candidates": self.prompt_candidates}
        raise AssertionError(f"Unexpected generation prompt: {prompt[:80]}")


def _setup_case(tmp_path: Path, files: dict[str, str], brief_text: str):
    docs = tmp_path / "docs"
    docs.mkdir()
    for filename, text in files.items():
        (docs / filename).write_text(text, encoding="utf-8")
    brief = Brief(raw_text=brief_text, doc_folder=docs)
    digest = build_doc_digest(docs)
    requirements = Requirements(
        scope="Answer only within the supplied documents.",
        audience="Staff",
        tone="Clear and concise",
        must_answer=["Questions covered by the documents"],
        must_refuse=["Unrelated topics"],
        groundability=[
            Groundability(
                topic="Unsupported medical advice",
                verdict=GroundabilityVerdict.UNSUPPORTED,
            )
        ],
    )
    return brief, digest, requirements


def test_hr_brief_vetoes_csv_and_weather_tools(tmp_path, caplog):
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"leave.txt": "Annual leave is approved by a manager."},
        "Build an HR policy assistant for employee leave and conduct questions.",
    )
    llm = GeneratorLLM(
        [
            {"name": "csv_lookup", "justification": "Look up leave policies."},
            {"name": "open_meteo", "justification": "Check weather for staff."},
        ]
    )

    definition = generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]

    names = {tool.name for tool in definition.tools}
    assert "csv_lookup" not in names
    assert "open_meteo" not in names
    assert "Tool proposal vetoed: csv_lookup" in caplog.text
    assert "Tool proposal vetoed: open_meteo" in caplog.text


def test_ship_spares_selects_csv_and_calculator_and_applies_bounded_tuning(tmp_path):
    rows = ["sku,description,price,stock"]
    rows.extend(
        f"P{index},marine pump spare part,{index * 10},5" for index in range(30)
    )
    brief, digest, requirements = _setup_case(
        tmp_path,
        {
            "parts.csv": "\n".join(rows),
            "supplier_terms.txt": "Supplier terms and lead times for ship spares.",
            "shipping.md": "# Shipping\nStandard shipping terms apply.",
        },
        "Find ship-spares in the catalogue and calculate the total order cost.",
    )
    llm = GeneratorLLM(
        [
            {
                "name": "csv_lookup",
                "justification": "Find matching parts in the supplied catalogue.",
            },
            {
                "name": "calculator",
                "justification": "Calculate the total using retrieved prices and quantities.",
            },
        ],
        retrieval={
            "chunk_size": 600,
            "overlap": 100,
            "top_k": 8,
            "hybrid_alpha": 0.55,
        },
    )

    definition = generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]

    assert {tool.name for tool in definition.tools} == {"csv_lookup", "calculator"}
    assert definition.retrieval.chunk_size == 600
    assert definition.retrieval.overlap == 100
    assert definition.retrieval.top_k == 8
    assert definition.retrieval.hybrid_alpha == 0.55
    assert definition.retrieval.rerank is False
    assert definition.doc_folder == brief.doc_folder.resolve()


def test_retrieval_baseline_uses_document_statistics_when_model_does_not_adjust(tmp_path):
    rows = ["sku,description,price,stock"]
    rows.extend(f"P{index},marine spare part,{index * 10},5" for index in range(30))
    brief, digest, requirements = _setup_case(
        tmp_path,
        {
            "parts.csv": "\n".join(rows),
            "supplier_terms.txt": "Supplier terms and lead times.",
            "shipping.md": "# Shipping\nStandard shipping terms apply.",
        },
        "Build a ship-spares assistant.",
    )
    llm = GeneratorLLM([])

    definition = generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]

    assert definition.retrieval.chunk_size == 300
    assert definition.retrieval.overlap == 60
    assert definition.retrieval.top_k == 8
    assert definition.retrieval.hybrid_alpha == 0.65


def test_brief_without_tool_needs_gets_no_tools(tmp_path):
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Answer questions about the safety policy. Do not perform calculations.",
    )
    llm = GeneratorLLM(
        [
            {"name": "csv_lookup", "justification": "Search policy information."},
            {"name": "calculator", "justification": "Calculate values."},
            {"name": "open_meteo", "justification": "Forecast the weather."},
            {"name": "current_date", "justification": "Get today's date."},
        ]
    )

    definition = generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]

    assert definition.tools == []


def test_weather_and_date_rules_allow_tools_for_explicit_intent(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "travel.txt").write_text("Port information.", encoding="utf-8")
    documents = load_folder(docs)
    proposals = [
        SelectedTool(
            name="open_meteo",
            justification="Provide the voyage forecast.",
        ),
        SelectedTool(
            name="current_date",
            justification="Interpret the requested date.",
        ),
    ]

    selected = enforce_tool_rules(
        proposals,
        "Check the weather forecast at the port and tell me today's date.",
        documents,
        available_tool_names={"open_meteo", "current_date"},
    )

    assert {tool.name for tool in selected} == {"open_meteo", "current_date"}


def test_system_prompt_encodes_scope_refusals_unsupported_topics_and_citations(tmp_path):
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Build a safety policy assistant.",
    )
    llm = GeneratorLLM([])

    requirements.groundability.append(
        Groundability(
            topic="Partially supported leave details",
            verdict=GroundabilityVerdict.PARTIAL,
        )
    )
    definition_with_partial = generate_agent(
        brief,
        requirements,
        digest,
        llm,  # type: ignore[arg-type]
    )
    prompt = definition_with_partial.system_prompt
    assert json.dumps(requirements.scope) in prompt
    assert json.dumps(requirements.tone) in prompt
    assert json.dumps("Unrelated topics") in prompt
    assert json.dumps("Unsupported medical advice") in prompt
    assert json.dumps("Partially supported leave details") in prompt
    assert "answer only claims directly established by retrieved evidence" in prompt
    assert "Citations are required" in prompt
    assert "Return exactly one JSON object" in prompt
    assert definition_with_partial.output_contract["required"] == [
        "answer",
        "sources",
        "refused",
        "refusal_reason",
    ]


def test_prompt_candidates_change_style_but_keep_fixed_guardrails(tmp_path):
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Build a safety policy assistant.",
    )
    llm = GeneratorLLM(
        [],
        prompt_candidates=[
            {"instructions": "Use brief, direct answers."},
            {"instructions": "Organize answers as concise steps."},
            {"instructions": "Use plain language for staff."},
        ],
    )
    definition = generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]

    candidates = generate_prompt_candidates(
        definition,
        requirements,
        llm,  # type: ignore[arg-type]
    )

    assert len(candidates) == 3
    assert len({candidate.system_prompt for candidate in candidates}) == 3
    for candidate in candidates:
        assert "Answer only within the stated scope" in candidate.system_prompt
        assert "Citations are required" in candidate.system_prompt
        assert "Return exactly one JSON object" in candidate.system_prompt


def test_generator_rejects_retrieval_adjustments_outside_bounds(tmp_path):
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Build a safety policy assistant.",
    )
    llm = GeneratorLLM([], retrieval={"chunk_size": 200, "overlap": 150})

    with pytest.raises(AgentGenerationError, match="agent plan"):
        generate_agent(brief, requirements, digest, llm)  # type: ignore[arg-type]


def test_generate_prompt_candidates_raises_when_model_returns_non_dict(tmp_path):
    """When chat_json returns a bare scalar (e.g. 1), _chat_model must raise AgentGenerationError."""
    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Build a safety policy assistant.",
    )

    class NonDictLLM:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def chat_json(self, messages, **_kwargs):
            prompt = messages[0]["content"]
            if prompt.startswith("Create a concise plan"):
                return {
                    "name": "policy-assistant",
                    "persona_instructions": "Be direct.",
                    "retrieval": {},
                }
            if prompt.startswith("Propose only the built-in tools"):
                return {"tools": []}
            if prompt.startswith("Propose exactly three distinct"):
                return 1  # bare integer — simulates model returning `1`
            raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

    definition = generate_agent(brief, requirements, digest, NonDictLLM())  # type: ignore[arg-type]
    with pytest.raises(AgentGenerationError, match="prompt tournament candidates"):
        generate_prompt_candidates(definition, requirements, NonDictLLM())  # type: ignore[arg-type]


def test_generate_cli_writes_a_typed_agent_definition(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.txt").write_text(
        "Employees must follow the supplied safety policy.", encoding="utf-8"
    )
    brief_path = tmp_path / "brief.txt"
    brief_path.write_text("Build a safety policy assistant.", encoding="utf-8")
    digest = build_doc_digest(docs)
    requirements = Requirements(
        scope="Answer only from the safety policy.",
        audience="Employees",
        tone="Clear",
    )
    digest_path = tmp_path / "digest.json"
    requirements_path = tmp_path / "requirements.json"
    save_json(digest_path, digest)
    save_json(requirements_path, requirements)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    fake_llm = GeneratorLLM([])
    monkeypatch.setattr("forgeai.cli.LLMClient", lambda _settings: fake_llm)
    output = tmp_path / "generated"

    result = CliRunner().invoke(
        app,
        [
            "generate",
            "--brief",
            str(brief_path),
            "--docs",
            str(docs),
            "--requirements",
            str(requirements_path),
            "--digest",
            str(digest_path),
            "--out",
            str(output),
            "--config",
            str(config_path),
        ],
    )

    assert result.exit_code == 0, result.output
    definition = load_yaml(output / "agent.yaml", AgentDefinition)
    assert definition.doc_folder == docs.resolve()
    assert "Answer only within the stated scope" in definition.system_prompt
    AgentRunner(
        definition,
        docs,
        fake_llm,  # type: ignore[arg-type]
        config_path=config_path,
    )


def test_generate_agent_falls_back_deterministically_on_llm_error(tmp_path):
    from forgeai.llm import LLMError

    brief, digest, requirements = _setup_case(
        tmp_path,
        {"policy.txt": "Employees must follow the supplied safety policy."},
        "Build a safety policy assistant.",
    )

    class FailingLLM:
        def chat_json(self, _messages, **_kwargs):
            raise LLMError("Retryable HTTP status 429")

    definition = generate_agent(brief, requirements, digest, FailingLLM())  # type: ignore[arg-type]
    assert definition.name == "grounded-document-assistant"
    assert definition.tools == []
    assert "Answer only within the stated scope" in definition.system_prompt
