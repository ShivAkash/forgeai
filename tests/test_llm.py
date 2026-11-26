import json

import httpx
import pytest

from forgeai.config import LLMSettings
from forgeai.llm import (
    LLMBudgetAccountingError,
    LLMBudgetExceeded,
    LLMClient,
    LLMError,
    repair_json,
)


def test_repair_json_trailing_comma_and_fence():
    assert repair_json('```json\n{"answer": "yes",}\n```') == {"answer": "yes"}


def test_repair_json_closes_truncated_object():
    assert repair_json('{"answer": "yes"') == {"answer": "yes"}


def test_repair_json_reports_unrepairable_text():
    with pytest.raises(LLMError, match="not valid JSON"):
        repair_json("not json")


def test_cache_hit_skips_second_http_request(tmp_path):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        first = llm.chat([{"role": "user", "content": "hello"}])
        second = llm.chat([{"role": "user", "content": "hello"}])
        assert llm.total_tokens == 3
    assert calls == 1
    assert first.content == second.content == "hello"
    assert second.cached is True
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["content"] == "hello"


def test_client_retries_transient_server_error(tmp_path):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "temporarily unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=2,
        retry_backoff_seconds=0,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        response = llm.chat([{"role": "user", "content": "retry"}])
    assert response.content == "ok"
    assert calls == 2


def test_client_retries_timeout_then_returns_clear_error(tmp_path):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        raise httpx.ConnectTimeout("connection timed out", request=request)

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=2,
        retry_backoff_seconds=0,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        with pytest.raises(
            LLMError,
            match=r"LLM request to http://test/v1 failed: .*timed out",
        ):
            llm.chat([{"role": "user", "content": "timeout"}])

    assert calls == 2


def test_token_budget_stops_additional_model_requests_and_records_usage(tmp_path):
    calls = 0
    persisted: list[tuple[int, float]] = []

    def handler(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        llm.set_run_budget(
            token_limit=4,
            on_budget_exceeded=lambda tokens, timestamp: persisted.append(
                (tokens, timestamp)
            ),
        )
        with pytest.raises(LLMBudgetExceeded, match="token budget exceeded"):
            llm.chat([{"role": "user", "content": "first"}])
        assert llm.total_tokens == 5
        with pytest.raises(LLMBudgetExceeded, match="token budget exceeded"):
            llm.chat([{"role": "user", "content": "second"}])

    assert calls == 1
    assert persisted[0][0] == 5


def test_expired_latency_budget_prevents_request(tmp_path):
    calls = 0

    def handler(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "unused"}}]})

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        llm.set_run_budget(latency_seconds=0)
        with pytest.raises(LLMBudgetExceeded, match="latency budget exceeded"):
            llm.chat([{"role": "user", "content": "too late"}])

    assert calls == 0


def test_token_budget_fails_explicitly_when_provider_omits_usage(tmp_path):
    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "hello"}}]},
            )
        )
    )
    with LLMClient(settings, http_client=http) as llm:
        llm.set_run_budget(token_limit=20)
        with pytest.raises(LLMBudgetAccountingError, match="provider omitted"):
            llm.chat([{"role": "user", "content": "hello"}])


def test_repair_json_strips_thinking_and_trailing_prose():
    raw = '<think>reasoning</think>\n{"questions": ["What is the fee?"]}\nDone.'
    assert repair_json(raw) == {"questions": ["What is the fee?"]}


def test_chat_json_retries_with_json_object_when_first_response_is_empty(tmp_path):
    bodies: list[dict] = []

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if "response_format" not in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"questions": ["Ok?"]}'}}]},
        )

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        result = llm.chat_json([{"role": "user", "content": "propose"}])

    assert result == {"questions": ["Ok?"]}
    assert len(bodies) == 2
    assert bodies[1]["response_format"] == {"type": "json_object"}


def test_empty_chat_response_is_not_cached(tmp_path):
    calls = 0

    def handler(_request):
        nonlocal calls
        calls += 1
        content = "" if calls == 1 else "recovered"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        first = llm.chat([{"role": "user", "content": "hi"}])
        second = llm.chat([{"role": "user", "content": "hi"}])

    assert first.content == ""
    assert second.content == "recovered"
    assert calls == 2


def test_repair_json_rejects_numbered_list_prose_so_chat_json_retries(tmp_path):
    with pytest.raises(LLMError):
        repair_json("1. Clear and structured\n2. Concise\n3. Direct")

    bodies: list[dict] = []

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if "response_format" not in body:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "1. Style A\n2. Style B"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"candidates": []}'}}]},
        )

    settings = LLMSettings(
        base_url="http://test/v1",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        result = llm.chat_json([{"role": "user", "content": "propose"}])

    assert result == {"candidates": []}
    assert len(bodies) == 2
    assert bodies[1]["response_format"] == {"type": "json_object"}


def test_repair_json_escapes_invalid_latex_backslashes():
    raw = r'{"answer": "Using \sigma, \alpha, \mathcal{L}, and \underline{x}."}'
    parsed = repair_json(raw)
    assert parsed == {
        "answer": r"Using \sigma, \alpha, \mathcal{L}, and \underline{x}."
    }


def test_llm_client_does_not_double_chat_completions_suffix(tmp_path):
    requested_urls: list[str] = []

    def handler(request):
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    settings = LLMSettings(
        base_url="http://test/v1/chat/completions",
        cache_dir=tmp_path,
        max_retries=1,
    )
    http = httpx.Client(transport=httpx.MockTransport(handler))
    with LLMClient(settings, http_client=http) as llm:
        response = llm.chat([{"role": "user", "content": "hi"}])

    assert response.content == "ok"
    assert requested_urls == ["http://test/v1/chat/completions"]
