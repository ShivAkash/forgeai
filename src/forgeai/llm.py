"""Single OpenAI-compatible client with retry, JSON repair, and disk caching."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from forgeai.config import LLMSettings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when an OpenAI-compatible request fails after retries."""


class RetryableHTTPStatusError(httpx.HTTPStatusError):
    """HTTP response status eligible for a retry."""


class ToolFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: str


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    type: str = "function"
    function: ToolFunction


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0
    cached: bool = False


def repair_json(text: str) -> Any:
    """Parse JSON, repairing common model formatting mistakes without guessing values."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    if start < 0:
        start = candidate.find("[")
    if start >= 0:
        candidate = candidate[start:]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    candidate = _close_unterminated_containers(candidate)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model response is not valid JSON after repair: {exc}") from exc


def _close_unterminated_containers(text: str) -> str:
    stack: list[str] = []
    quoted = False
    escaped = False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "{[":
            stack.append("}" if character == "{" else "]")
        elif character in "}]":
            if not stack or stack.pop() != character:
                return text
    if quoted:
        text += '"'
    return text + "".join(reversed(stack))


class LLMClient:
    """All model traffic is routed through this OpenAI-compatible HTTP client."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.cache_dir = settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = http_client or httpx.Client(timeout=settings.timeout_seconds)
        self._owns_client = http_client is None
        self._total_tokens = 0

    @property
    def total_tokens(self) -> int:
        """Return uncached prompt and completion tokens used by this client."""
        return self._total_tokens

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        tools: list[dict[str, Any]] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> LLMResponse:
        selected_model = model or self.settings.agent_model
        body: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
        if extra_params:
            body.update(extra_params)

        key_data = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        cache_key = hashlib.sha256(key_data).hexdigest()
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.is_file():
            try:
                cached = LLMResponse.model_validate_json(
                    cache_file.read_text(encoding="utf-8")
                )
                logger.info("llm request model=%s cache_hit=true", selected_model)
                return cached.model_copy(update={"cached": True})
            except (OSError, ValueError):
                logger.warning("Ignoring corrupt LLM cache entry %s", cache_file)

        request = self._client.build_request(
            "POST",
            f"{self.settings.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.api_key}"},
            json=body,
        )
        started = time.monotonic()
        try:
            retrying = Retrying(
                stop=stop_after_attempt(self.settings.max_retries),
                wait=wait_exponential(
                    multiplier=self.settings.retry_backoff_seconds,
                    min=self.settings.retry_backoff_seconds,
                    max=8,
                ),
                retry=retry_if_exception_type(
                    (httpx.TransportError, RetryableHTTPStatusError)
                ),
                reraise=True,
                before_sleep=lambda state: logger.warning(
                    "Retrying LLM request attempt=%s error=%s",
                    state.attempt_number,
                    state.outcome.exception() if state.outcome else "unknown",
                ),
            )
            response = retrying(self._send, self._client, request)
            payload = response.json()
            message = payload["choices"][0]["message"]
            function_calls = message.get("tool_calls") or []
            duration = time.monotonic() - started
            usage = payload.get("usage") or {}
            result = LLMResponse(
                content=message.get("content") or "",
                tool_calls=function_calls,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                latency_seconds=duration,
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(
                f"LLM request to {self.settings.base_url} failed: {exc}"
            ) from exc

        logger.info(
            "llm request model=%s cache_hit=false prompt_tokens=%d "
            "completion_tokens=%d latency_seconds=%.3f",
            selected_model,
            result.prompt_tokens,
            result.completion_tokens,
            result.latency_seconds,
        )
        self._total_tokens += result.prompt_tokens + result.completion_tokens
        self._write_cache(cache_file, result)
        return result

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0,
        extra_params: dict[str, Any] | None = None,
    ) -> Any:
        response = self.chat(
            messages,
            model=model,
            temperature=temperature,
            extra_params=extra_params,
        )
        return repair_json(response.content)

    @staticmethod
    def _send(client: httpx.Client, request: httpx.Request) -> httpx.Response:
        response = client.send(request)
        if response.status_code >= 500 or response.status_code == 429:
            raise RetryableHTTPStatusError(
                f"Retryable HTTP status {response.status_code}",
                request=request,
                response=response,
            )
        response.raise_for_status()
        return response

    @staticmethod
    def _write_cache(path: Path, response: LLMResponse) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=".llm-cache-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(response.model_dump_json())
                handle.flush()
                os.fsync(handle.fileno())
            Path(name).replace(path)
        except Exception:
            Path(name).unlink(missing_ok=True)
            raise
