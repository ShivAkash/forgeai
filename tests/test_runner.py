from pathlib import Path

import pytest

from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.loaders import load_document
from forgeai.llm import LLMResponse, ToolCall, ToolFunction
from forgeai.runner.agent_runner import AgentRunError, AgentRunner
from forgeai.schemas import AgentDefinition, OutputContract


class FixtureLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        prompt = messages[-1]["content"]
        if "annual leave" in prompt.lower():
            return LLMResponse(
                content=(
                    '{"answer":"Full-time employees receive 20 days of paid annual leave.",'
                    '"sources":[{"doc":"leave_policy.txt",'
                    '"chunk_id":"chunk-0"}],"refused":false,'
                    '"refusal_reason":null}'
                )
            )
        return LLMResponse(content="{}")


def hashing_config(tmp_path: Path) -> Path:
    path = tmp_path / "test-config.yaml"
    path.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    return path


def test_runner_answers_grounded_question_and_refuses_unrelated_query(tmp_path):
    fixture_docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    document = load_document(fixture_docs / "leave_policy.txt")
    chunks = chunk_document(document, chunk_size=60, overlap=10)
    definition = AgentDefinition(
        name="test",
        system_prompt="Answer only from leave policy.",
        retrieval={"chunk_size": 60, "overlap": 10, "top_k": 3},
    )
    llm = FixtureLLM()
    runner = AgentRunner(
        definition,
        fixture_docs,
        llm,  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    grounded = runner.answer("How many annual leave days are provided?")
    refused = runner.answer("What is the weather on Mars?")
    assert grounded.refused is False
    assert grounded.sources[0].chunk_id == chunks[0].id
    assert refused.refused is True
    assert llm.calls == 1


class CalculatorLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        function=ToolFunction(
                            name="calculator", arguments='{"expression":"10 + 2"}'
                        ),
                    )
                ]
            )
        assert '"result": 12' in messages[-1]["content"]
        return LLMResponse(
            content=(
                '{"answer":"The calculation is 12.",'
                '"sources":[],"refused":false,'
                '"refusal_reason":null}'
            )
        )


def test_runner_executes_only_selected_tool(tmp_path):
    fixture_docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    definition = AgentDefinition(
        name="calculator-test",
        system_prompt="Answer only from leave policy.",
        doc_folder=fixture_docs,
        retrieval={"chunk_size": 60, "overlap": 10, "top_k": 3},
        tools=[{"name": "calculator"}],
    )
    llm = CalculatorLLM()
    runner = AgentRunner(
        definition,
        fixture_docs,
        llm,  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    answer = runner.answer("Calculate 10 + 2.")
    assert answer.refused is False
    assert answer.answer == "The calculation is 12."
    assert runner.last_tool_calls == [
        {
            "name": "calculator",
            "arguments": {"expression": "10 + 2"},
            "result": {"result": 12},
        }
    ]
    assert llm.calls == 2


class InvalidSchemaLLM:
    def chat(self, messages, **kwargs):
        return LLMResponse(
            content=(
                '{"answer":"not allowed","sources":[],"refused":false,'
                '"refusal_reason":null}'
            )
        )


def test_runner_validates_agent_specific_output_schema(tmp_path):
    fixture_docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    schema = OutputContract.model_json_schema()
    schema["properties"]["answer"]["const"] = "expected"
    definition = AgentDefinition(
        name="schema-test",
        system_prompt="Answer only from leave policy.",
        retrieval={"chunk_size": 60, "overlap": 10, "top_k": 3},
        output_contract=schema,
    )
    runner = AgentRunner(
        definition,
        fixture_docs,
        InvalidSchemaLLM(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    with pytest.raises(
        AgentRunError, match="violates its configured JSON Schema"
    ):
        runner.answer("How many annual leave days are provided?")


class ExtendedContractLLM:
    def chat(self, messages, **kwargs):
        return LLMResponse(
            content=(
                '{"answer":"20 days","sources":[{"doc":"leave_policy.txt",'
                '"chunk_id":"chunk-0"}],"refused":false,"refusal_reason":null,'
                '"policy_area":"annual_leave"}'
            )
        )


def test_runner_preserves_fields_allowed_by_custom_output_schema(tmp_path):
    fixture_docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    schema = OutputContract.model_json_schema()
    schema["required"].append("policy_area")
    schema["properties"]["policy_area"] = {
        "type": "string",
        "const": "annual_leave",
    }
    definition = AgentDefinition(
        name="extended-schema-test",
        system_prompt="Answer only from leave policy.",
        retrieval={"chunk_size": 60, "overlap": 10, "top_k": 3},
        output_contract=schema,
    )
    runner = AgentRunner(
        definition,
        fixture_docs,
        ExtendedContractLLM(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    answer = runner.answer("How many annual leave days are provided?")
    assert answer.model_extra == {"policy_area": "annual_leave"}


class WrongDocumentCitationLLM:
    def chat(self, messages, **kwargs):
        return LLMResponse(
            content=(
                '{"answer":"20 days","sources":[{"doc":"other.txt",'
                '"chunk_id":"chunk-0"}],"refused":false,"refusal_reason":null}'
            )
        )


def test_runner_rejects_abbreviated_citation_for_wrong_document(tmp_path):
    fixture_docs = Path(__file__).parents[1] / "samples" / "fixture_docs"
    definition = AgentDefinition(
        name="wrong-source-test",
        system_prompt="Answer only from leave policy.",
        retrieval={"chunk_size": 60, "overlap": 10, "top_k": 3},
    )
    runner = AgentRunner(
        definition,
        fixture_docs,
        WrongDocumentCitationLLM(),  # type: ignore[arg-type]
        config_path=hashing_config(tmp_path),
    )

    with pytest.raises(AgentRunError, match="cited chunks that were not retrieved"):
        runner.answer("How many annual leave days are provided?")
