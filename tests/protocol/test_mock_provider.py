"""Tests for deterministic MockLLMProvider script playback."""

from __future__ import annotations

import pytest

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Message, ToolCall, Usage
from agent_kernel.protocol.mock_provider import MockLLMProvider, MockTurn
from agent_kernel.protocol.provider import LLMRequest


async def test_mock_provider_multi_turn_and_request_recording() -> None:
    tool_call = ToolCall(id="call_1", name="calc_math", arguments={"expr": "6 * 7"})
    provider = MockLLMProvider(
        turns=[
            MockTurn(tool_calls=[tool_call]),
            "The final answer is 42.",
        ],
        model="mock-v1",
    )

    req1 = LLMRequest(messages=[Message.user("What is 6 * 7?")], model="mock-v1")
    resp1 = await provider.complete(req1)
    assert resp1.finish_reason == "tool_calls"
    assert resp1.message.tool_calls == [tool_call]
    assert resp1.usage.prompt_tokens > 0
    assert resp1.usage.total_tokens == resp1.usage.prompt_tokens + resp1.usage.completion_tokens

    req2 = LLMRequest(
        messages=[
            Message.user("What is 6 * 7?"),
            resp1.message,
            Message.tool("call_1", "calc_math", "42"),
        ],
        model="mock-v1",
    )
    resp2 = await provider.complete(req2)
    assert resp2.finish_reason == "stop"
    assert resp2.message.content == "The final answer is 42."
    assert len(provider.requests) == 2
    assert provider.requests[0] == req1
    assert provider.requests[1] == req2
    assert provider.remaining_turns == 0


async def test_mock_provider_explicit_usage_exhaustion_and_reset() -> None:
    explicit_usage = Usage(111, 222, 333)
    provider = MockLLMProvider([MockTurn(content="ok", usage=explicit_usage)])
    req = LLMRequest(messages=[Message.user("ping")])

    resp = await provider.complete(req)
    assert resp.usage == explicit_usage

    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(req)
    assert exc_info.value.retryable is False

    provider.reset()
    assert provider.remaining_turns == 1
    replayed = await provider.complete(req)
    assert replayed.message.content == "ok"
