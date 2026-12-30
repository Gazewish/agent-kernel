"""Tests for MockLLMProvider streaming chunk splitting and fault injection."""

from __future__ import annotations

import pytest

from agent_kernel.protocol.errors import AuthenticationError, RateLimitError
from agent_kernel.protocol.messages import Message, ToolCall
from agent_kernel.protocol.mock_provider import MockLLMProvider, MockTurn
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.retry import RetryPolicy, retry_async
from agent_kernel.protocol.streaming import StreamAggregator


async def test_mock_provider_streaming_splits_text_and_tool_calls() -> None:
    call = ToolCall(id="call_stream_1", name="read_file", arguments={"path": "README.md"})
    provider = MockLLMProvider(
        [
            MockTurn(
                content="Checking file...",
                tool_calls=[call],
                chunk_size=5,
            )
        ]
    )

    chunks = [chunk async for chunk in provider.stream(LLMRequest(messages=[Message.user("check")]))]
    text_chunks = [c.delta_text for c in chunks if c.delta_text]
    assert len(text_chunks) == 4
    assert "".join(text_chunks) == "Checking file..."

    tool_delta_chunks = [c for c in chunks if c.tool_call_deltas]
    assert len(tool_delta_chunks) >= 2

    agg = StreamAggregator()
    for chunk in chunks:
        agg.feed(chunk)
    msg, usage = agg.finalize()

    assert msg.content == "Checking file..."
    assert msg.tool_calls == [call]
    assert agg.finish_reason == "tool_calls"
    assert usage.total_tokens > 0


async def test_mock_provider_fault_injection_and_retry_recovery() -> None:
    provider = MockLLMProvider(
        [
            MockTurn(error=RateLimitError("rate limited", retry_after=0.5)),
            MockTurn(content="recovered after retry"),
        ]
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    req = LLMRequest(messages=[Message.user("retry me")])
    resp = await retry_async(
        lambda: provider.complete(req),
        RetryPolicy(max_attempts=3),
        sleep_fn=fake_sleep,
    )

    assert resp.message.content == "recovered after retry"
    assert sleeps == [0.5]
    assert len(provider.requests) == 2


async def test_mock_provider_non_retryable_fault_stops_immediately() -> None:
    provider = MockLLMProvider(
        [
            MockTurn(error=AuthenticationError("bad api key")),
            MockTurn(content="should not be reached"),
        ]
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    req = LLMRequest(messages=[Message.user("hello")])
    with pytest.raises(AuthenticationError):
        await retry_async(
            lambda: provider.complete(req),
            RetryPolicy(max_attempts=3),
            sleep_fn=fake_sleep,
        )

    assert sleeps == []
    assert provider.remaining_turns == 1


async def test_mock_provider_stream_fault_injection() -> None:
    provider = MockLLMProvider([MockTurn(error=RateLimitError("stream limited", retry_after=1.0))])
    with pytest.raises(RateLimitError):
        async for _ in provider.stream(LLMRequest(messages=[Message.user("hi")])):
            pass
