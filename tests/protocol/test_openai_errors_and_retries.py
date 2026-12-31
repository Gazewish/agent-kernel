"""Tests for OpenAI provider HTTP error handling, retries, and network recovery."""

from __future__ import annotations

import httpx
import pytest

from agent_kernel.protocol.errors import AuthenticationError, ProviderError
from agent_kernel.protocol.messages import Message
from agent_kernel.protocol.openai_client import OpenAIClientConfig, OpenAIProvider
from agent_kernel.protocol.openai_stream import OpenAIStreamingProvider
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.retry import RetryPolicy


def _ok_json_response(text: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


async def test_openai_429_retries_honoring_retry_after_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0.75"},
                json={"error": {"message": "Rate limit reached"}},
            )
        return _ok_json_response("after-429")

    provider = OpenAIProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )

    resp = await provider.complete(LLMRequest(messages=[Message.user("hello")]))
    assert resp.message.content == "after-429"
    assert calls == 2
    assert sleeps == [0.75]


async def test_openai_401_and_403_raise_authentication_error_immediately() -> None:
    for status in (401, 403):
        calls = 0
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        def handler(request: httpx.Request, code: int = status) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(code, json={"error": {"message": "Invalid credentials"}})

        provider = OpenAIProvider(
            config=OpenAIClientConfig(api_key="example-bad-key"),
            retry_policy=RetryPolicy(max_attempts=4),
            transport=httpx.MockTransport(handler),
            sleep_fn=fake_sleep,
        )

        with pytest.raises(AuthenticationError) as exc_info:
            await provider.complete(LLMRequest(messages=[Message.user("hello")]))
        assert exc_info.value.status_code == status
        assert exc_info.value.retryable is False
        assert calls == 1
        assert sleeps == []


async def test_openai_500_exhausts_retries_and_raises_provider_error() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, json={"error": {"message": "Server overloaded"}})

    provider = OpenAIProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.1, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(LLMRequest(messages=[Message.user("hello")]))

    assert exc_info.value.status_code == 500
    assert exc_info.value.retryable is True
    assert calls == 3
    assert sleeps == [0.1, 0.2]


async def test_openai_400_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "Bad request"}})

    provider = OpenAIProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(LLMRequest(messages=[Message.user("hello")]))
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert calls == 1


async def test_openai_network_timeout_retries_and_recovers() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return _ok_json_response("recovered-timeout")

    provider = OpenAIProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.05, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )

    resp = await provider.complete(LLMRequest(messages=[Message.user("hello")]))
    assert resp.message.content == "recovered-timeout"
    assert calls == 2
    assert sleeps == [0.05]


async def test_openai_stream_retries_on_429_and_fails_fast_on_401() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler_429_then_sse(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0.25"}, text="limit")
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    provider = OpenAIStreamingProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler_429_then_sse),
        sleep_fn=fake_sleep,
    )

    chunks = [c async for c in provider.stream(LLMRequest(messages=[Message.user("go")]))]
    assert "".join(c.delta_text for c in chunks) == "ok"
    assert calls == 2
    assert sleeps == [0.25]

    auth_calls = 0

    def handler_401(request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, json={"error": {"message": "Unauthorized"}})

    auth_provider = OpenAIStreamingProvider(
        config=OpenAIClientConfig(api_key="example-bad-key"),
        retry_policy=RetryPolicy(max_attempts=3),
        transport=httpx.MockTransport(handler_401),
        sleep_fn=fake_sleep,
    )
    with pytest.raises(AuthenticationError):
        async for _ in auth_provider.stream(LLMRequest(messages=[Message.user("go")])):
            pass
    assert auth_calls == 1


async def test_openai_429_ignores_non_finite_retry_after() -> None:
    calls = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "inf"},
                json={"error": {"message": "Rate limit reached"}},
            )
        return _ok_json_response("recovered")

    provider = OpenAIProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        retry_policy=RetryPolicy(max_attempts=3, base_delay=0.05, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )

    resp = await provider.complete(LLMRequest(messages=[Message.user("hello")]))
    assert resp.message.content == "recovered"
    assert calls == 2
    assert sleeps == [0.05]
