import json

import httpx
import pytest

from forgeai.config import LLMSettings
from forgeai.llm import LLMClient, LLMError, repair_json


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
