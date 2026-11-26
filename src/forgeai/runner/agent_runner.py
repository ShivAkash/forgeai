"""Execute a YAML AgentDefinition with retrieval, allowlisted tools, and validation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from string import Template
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError
from pydantic import ValidationError

from forgeai.config import load_config
from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.index import HybridIndex, configured_embedder
from forgeai.ingest.loaders import DocumentLoadError, load_folder
from forgeai.ingest.retrieve import Retriever
from forgeai.llm import LLMClient, LLMError, repair_json
from forgeai.schemas import AgentDefinition, Chunk, OutputContract, OutputSource
from forgeai.store import load_yaml
from forgeai.tools.calculator import calculate
from forgeai.tools.csv_lookup import lookup_csv
from forgeai.tools.current_date import current_date
from forgeai.tools.open_meteo import forecast

logger = logging.getLogger(__name__)


class AgentRunError(RuntimeError):
    """Raised for invalid agent output, unauthorized tools, or model failures."""


class AgentRunner:
    def __init__(
        self,
        definition: AgentDefinition,
        doc_folder: Path,
        llm: LLMClient,
        *,
        config_path: Path | None = None,
    ) -> None:
        self.definition = definition
        self.doc_folder = doc_folder.resolve()
        self.llm = llm
        self.last_tool_calls: list[dict[str, Any]] = []
        self.last_retrieved_chunks: list[Chunk] = []
        config = load_config(config_path)
        try:
            documents = load_folder(self.doc_folder)
        except DocumentLoadError:
            raise
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(
                chunk_document(
                    document,
                    definition.retrieval.chunk_size,
                    definition.retrieval.overlap,
                )
            )
        embedder = configured_embedder(config.retrieval)
        index = HybridIndex(
            chunks,
            alpha=definition.retrieval.hybrid_alpha,
            embedder=embedder,
        )
        self.retriever = Retriever(index, top_k=definition.retrieval.top_k)
        self.minimum_relevance = config.retrieval.minimum_relevance
        self._selected_tools = {tool.name for tool in definition.tools}
        self._tools_by_name = self._load_tools()
        self.output_schema = (
            definition.output_contract or OutputContract.model_json_schema()
        )
        try:
            Draft202012Validator.check_schema(self.output_schema)
        except SchemaError as exc:
            raise AgentRunError(
                f"Agent output_contract is not a valid JSON Schema: {exc.message}"
            ) from exc
        self._output_validator = Draft202012Validator(
            self.output_schema,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )

    @classmethod
    def from_file(
        cls,
        agent_path: Path | str,
        *,
        doc_folder: Path | str | None = None,
        llm: LLMClient | None = None,
        config_path: Path | None = None,
    ) -> AgentRunner:
        source = Path(agent_path).resolve()
        definition = load_yaml(source, AgentDefinition)
        settings = load_config(config_path).llm
        documents = Path(doc_folder or definition.doc_folder or source.parent)
        if not documents.is_absolute():
            documents = (source.parent / documents).resolve()
        client = llm or LLMClient(settings)
        return cls(definition, documents, client, config_path=config_path)

    def answer(self, question: str) -> OutputContract:
        if not question.strip():
            raise ValueError("Question must not be empty")
        self.last_tool_calls = []
        hits = self.retriever.retrieve(question)
        relevant = [hit for hit in hits if hit.score >= self.minimum_relevance]
        self.last_retrieved_chunks = [hit.chunk for hit in relevant]
        if not relevant and not self._selected_tools:
            return OutputContract(
                answer="I cannot answer that from the supplied documents.",
                refused=True,
                refusal_reason="No sufficiently relevant supporting document was retrieved.",
            )

        context = "\n\n".join(
            f"[{hit.chunk.id} | {hit.chunk.doc}]\n{hit.chunk.text}" for hit in relevant
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self._system_message(
                    [hit.chunk.id for hit in relevant]
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\nRetrieved document excerpts:\n{context}\n\n"
                    "Respond only as a JSON object matching the required output contract."
                ),
            },
        ]
        tool_schemas = self._tool_schemas()
        extra_params = None if tool_schemas else {"response_format": {"type": "json_object"}}
        try:
            response = self.llm.chat(
                messages,
                model=self.definition.model,
                tools=tool_schemas or None,
                extra_params=extra_params,
            )
            for _ in range(3):
                if not response.tool_calls:
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or None,
                        "tool_calls": [
                            call.model_dump(exclude_none=True)
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in response.tool_calls:
                    if call.function.name not in self._selected_tools:
                        raise AgentRunError(
                            f"Model requested a tool not selected for this agent: "
                            f"{call.function.name}"
                        )
                    try:
                        arguments = json.loads(call.function.arguments)
                        result = self._execute_tool(call.function.name, arguments)
                    except (json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
                        raise AgentRunError(
                            f"Tool {call.function.name!r} failed: {exc}"
                        ) from exc
                    self.last_tool_calls.append(
                        {
                            "name": call.function.name,
                            "arguments": arguments,
                            "result": result,
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                response = self.llm.chat(
                    messages,
                    model=self.definition.model,
                    tools=tool_schemas or None,
                )
        except LLMError as exc:
            raise AgentRunError(f"LLM request failed: {exc}") from exc
        if response.tool_calls:
            raise AgentRunError("Agent exceeded the maximum of three tool-call rounds")

        try:
            output_data = repair_json(response.content)
        except LLMError as exc:
            raise AgentRunError(f"Agent returned invalid JSON: {exc}") from exc
        try:
            self._output_validator.validate(output_data)
        except JSONSchemaValidationError as exc:
            raise AgentRunError(
                f"Agent output violates its configured JSON Schema: {exc.message}"
            ) from exc
        try:
            output = OutputContract.model_validate(output_data)
        except ValidationError as exc:
            raise AgentRunError(
                f"Agent output violates the runner response contract: {exc}"
            ) from exc

        allowed_sources = {hit.chunk.id: hit.chunk.doc for hit in relevant}
        normalized_sources: list[OutputSource] = []
        invalid_sources: list[str] = []
        for source in output.sources:
            if allowed_sources.get(source.chunk_id) == source.doc:
                normalized_sources.append(source)
                continue
            matches = [
                chunk_id
                for chunk_id, doc in allowed_sources.items()
                if doc == source.doc
                and chunk_id.partition("#")[2] == source.chunk_id
            ]
            if len(matches) == 1:
                normalized_sources.append(
                    OutputSource(doc=source.doc, chunk_id=matches[0])
                )
            else:
                invalid_sources.append(source.chunk_id)
        if invalid_sources:
            raise AgentRunError(
                "Agent cited chunks that were not retrieved: " + ", ".join(invalid_sources)
            )
        output_data = output.model_dump()
        output_data["sources"] = [
            source.model_dump() for source in normalized_sources
        ]
        return OutputContract.model_validate(output_data)

    def _system_message(self, allowed_chunk_ids: list[str]) -> str:
        prompt_path = Path(__file__).parents[3] / "prompts" / "runner_system_prompt.md"
        try:
            template = prompt_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise AgentRunError(f"Could not load runner system prompt: {exc}") from exc
        return Template(template).substitute(
            system_prompt=self.definition.system_prompt,
            output_schema=json.dumps(self.output_schema, ensure_ascii=False),
            allowed_chunk_ids=json.dumps(allowed_chunk_ids, ensure_ascii=False),
        )

    def _load_tools(self) -> dict[str, dict[str, Any]]:
        registry_path = Path(__file__).parents[1] / "tools" / "registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        known = {item["name"]: item for item in registry}
        unknown = self._selected_tools - known.keys()
        if unknown:
            raise AgentRunError(f"Agent references unknown tools: {', '.join(sorted(unknown))}")
        return {name: known[name] for name in sorted(self._selected_tools)}

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item["description"],
                    "parameters": item["params_schema"],
                },
            }
            for item in self._tools_by_name.values()
        ]

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        if name == "csv_lookup":
            return lookup_csv(
                self.doc_folder,
                str(arguments.get("query", "")),
                int(arguments.get("max_results", 5)),
            )
        if name == "calculator":
            return {"result": calculate(str(arguments.get("expression", "")))}
        if name == "open_meteo":
            return forecast(
                str(arguments.get("location", "")), int(arguments.get("days", 3))
            )
        if name == "current_date":
            return {"date": current_date()}
        raise AgentRunError(f"No implementation registered for tool {name!r}")


def load_runner(
    agent_path: Path | str,
    *,
    doc_folder: Path | str | None = None,
    config_path: Path | None = None,
) -> AgentRunner:
    """Construct an agent runner using the configured local OpenAI-compatible endpoint."""
    try:
        return AgentRunner.from_file(
            agent_path,
            doc_folder=doc_folder,
            config_path=config_path,
        )
    except (OSError, ValidationError, LLMError) as exc:
        logger.exception("Could not load generated agent")
        raise AgentRunError(f"Could not load agent: {exc}") from exc
