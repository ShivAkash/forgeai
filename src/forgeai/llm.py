"""Single OpenAI-compatible client with retry, JSON repair, and disk caching."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable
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


class LLMBudgetExceeded(RuntimeError):
    """Raised when a configured run token or latency budget is exhausted."""

    def __init__(self, resource: str, used: float, limit: float) -> None:
        self.resource = resource
        self.used = used
        self.limit = limit
        super().__init__(
            f"Run {resource} budget exceeded: used {used:.3f}, limit {limit:.3f}."
        )


class LLMBudgetAccountingError(RuntimeError):
    """Raised when token use cannot be measured for an enforced budget."""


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
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_seconds: float = 0
    cached: bool = False


def repair_json(text: str) -> Any:
    """Parse JSON, repairing common model formatting mistakes without guessing values."""
    candidate = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.I)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, (dict, list)):
            return parsed
        raise LLMError(
            f"Expected JSON object or array but got {type(parsed).__name__}."
        )
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    if start < 0:
        start = candidate.find("[")
    if start < 0:
        raise LLMError(
            "Model response is not valid JSON (missing JSON object or array)."
        )
    candidate = candidate[start:]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        decoded, _ = json.JSONDecoder().raw_decode(candidate)
        return decoded
    except json.JSONDecodeError:
        pass
    escaped = re.sub(r'\\(?!(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))', r"\\\\", candidate)
    try:
        decoded, _ = json.JSONDecoder().raw_decode(escaped)
        return decoded
    except json.JSONDecodeError:
        pass
    closed = _close_unterminated_containers(escaped)
    try:
        return json.loads(closed)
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
        self._token_limit: int | None = None
        self._deadline: float | None = None
        self._latency_limit_seconds: float | None = None
        self._on_budget_exceeded: Callable[[int, float], None] | None = None
        self._budget_exception_raised = False

    @property
    def total_tokens(self) -> int:
        """Return uncached prompt and completion tokens used by this client."""
        return self._total_tokens

    def set_run_budget(
        self,
        *,
        token_limit: int | None = None,
        latency_seconds: float | None = None,
        on_budget_exceeded: Callable[[int, float], None] | None = None,
    ) -> None:
        if token_limit is not None and token_limit < 0:
            raise ValueError("The token budget cannot be negative.")
        if latency_seconds is not None and latency_seconds < 0:
            raise ValueError("The latency budget cannot be negative.")
        self._token_limit = token_limit
        self._latency_limit_seconds = latency_seconds
        self._deadline = (
            time.monotonic() + latency_seconds
            if latency_seconds is not None
            else None
        )
        self._on_budget_exceeded = on_budget_exceeded

    def check_run_budget(self) -> None:
        self._check_latency_budget()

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
        self._check_latency_budget()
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

        self._check_token_budget_before_request()
        timeout = self.settings.timeout_seconds
        if self._deadline is not None:
            timeout = min(timeout, max(0.001, self._deadline - time.monotonic()))
        base = self.settings.base_url.rstrip("/")
        endpoint = (
            base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        )
        request = self._client.build_request(
            "POST",
            endpoint,
            headers={"Authorization": f"Bearer {self.settings.api_key}"},
            json=body,
            timeout=timeout,
        )
        started = time.monotonic()
        try:
            retrying = Retrying(
                stop=stop_after_attempt(
                    1 if self._deadline is not None else self.settings.max_retries
                ),
                wait=self._wait_seconds,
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
            if self._token_limit is not None and not all(
                type(usage.get(field)) is int and usage[field] >= 0
                for field in ("prompt_tokens", "completion_tokens")
            ):
                if self._on_budget_exceeded is not None:
                    self._on_budget_exceeded(self._total_tokens, time.monotonic())
                raise LLMBudgetAccountingError(
                    "Cannot enforce the token budget because the provider omitted "
                    "valid prompt/completion token usage."
                )
            result = LLMResponse(
                content=message.get("content") or "",
                tool_calls=function_calls,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                latency_seconds=duration,
            )
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            if self._deadline is not None and time.monotonic() >= self._deadline:
                self._check_latency_budget()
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
        if result.content or result.tool_calls:
            self._write_cache(cache_file, result)
        if self._token_limit is not None and self._total_tokens > self._token_limit:
            self._raise_budget_exceeded(
                "token",
                self._total_tokens,
                self._token_limit,
            )
        self._check_latency_budget()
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
        try:
            return repair_json(response.content)
        except LLMError as first_error:
            if extra_params and "response_format" in extra_params:
                raise
            retry_params = dict(extra_params or {})
            retry_params["response_format"] = {"type": "json_object"}
            try:
                retry_response = self.chat(
                    messages,
                    model=model,
                    temperature=temperature,
                    extra_params=retry_params,
                )
                return repair_json(retry_response.content)
            except LLMError:
                raise first_error

    def _wait_seconds(self, state: Any) -> float:
        if self.settings.retry_backoff_seconds <= 0:
            return 0.0
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, RetryableHTTPStatusError) and exc.response.status_code == 429:
            retry_after = exc.response.headers.get("retry-after")
            if retry_after is not None:
                try:
                    return max(0.0, min(65.0, float(retry_after)))
                except ValueError:
                    pass
            return wait_exponential(
                multiplier=max(2.0, self.settings.retry_backoff_seconds),
                min=2.0,
                max=30.0,
            )(state)
        return wait_exponential(
            multiplier=self.settings.retry_backoff_seconds,
            min=self.settings.retry_backoff_seconds,
            max=12.0,
        )(state)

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

    def _check_token_budget_before_request(self) -> None:
        if self._token_limit is not None and self._total_tokens >= self._token_limit:
            self._raise_budget_exceeded(
                "token",
                self._total_tokens,
                self._token_limit,
            )

    def _check_latency_budget(self) -> None:
        if self._deadline is None or self._latency_limit_seconds is None:
            return
        now = time.monotonic()
        if now >= self._deadline:
            elapsed = self._latency_limit_seconds + now - self._deadline
            self._raise_budget_exceeded(
                "latency",
                elapsed,
                self._latency_limit_seconds,
            )

    def _raise_budget_exceeded(
        self,
        resource: str,
        used: float,
        limit: float,
    ) -> None:
        if not self._budget_exception_raised:
            self._budget_exception_raised = True
            if self._on_budget_exceeded is not None:
                self._on_budget_exceeded(self._total_tokens, time.monotonic())
        raise LLMBudgetExceeded(resource, used, limit)
