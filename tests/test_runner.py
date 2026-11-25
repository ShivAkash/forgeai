from pathlib import Path

from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.loaders import load_document
from forgeai.llm import LLMResponse, ToolCall, ToolFunction
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import AgentDefinition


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
                    '"chunk_id":"leave_policy.txt#chunk-0"}],"refused":false,'
                    '"refusal_reason":null}'
                )
            )
        return LLMResponse(content="{}")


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
    runner = AgentRunner(definition, fixture_docs, llm)  # type: ignore[arg-type]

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
    runner = AgentRunner(definition, fixture_docs, llm)  # type: ignore[arg-type]

    answer = runner.answer("Calculate 10 + 2.")
    assert answer.refused is False
    assert answer.answer == "The calculation is 12."
    assert llm.calls == 2
