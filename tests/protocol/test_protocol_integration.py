"""End-to-end integration tests across the Phase 1 protocol layer."""

from __future__ import annotations

import json

import httpx
import pytest

from agent_kernel.protocol.messages import Message, ToolCall, Usage
from agent_kernel.protocol.mock_provider import MockLLMProvider, MockTurn
from agent_kernel.protocol.openai_client import OpenAIClientConfig
from agent_kernel.protocol.openai_stream import OpenAIStreamingProvider
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.retry import RetryPolicy
from agent_kernel.protocol.streaming import StreamAggregator
from agent_kernel.protocol.tokens import CostCalculator, estimate_messages_tokens


async def test_end_to_end_multi_turn_streaming_with_openai_mock_transport() -> None:
    turn_index = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_index
        body = json.loads(request.content.decode("utf-8"))
        turn_index += 1

        if turn_index == 1:
            return httpx.Response(429, headers={"Retry-After": "0.1"}, text="busy")

        if turn_index == 2:
            assert body["messages"][-1]["role"] == "user"
            sse = (
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_calc","type":"function","function":{"name":"calc_math","arguments":"{\\"expr\\":"}}]},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \\"21 * 2\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":100000,"completion_tokens":50000,"total_tokens":150000}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"))

        assert body["messages"][-1]["role"] == "tool"
        assert body["messages"][-1]["tool_call_id"] == "call_calc"
        sse_final = (
            'data: {"choices":[{"index":0,"delta":{"content":"The result is "},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"42."},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":200000,"completion_tokens":100000,"total_tokens":300000}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse_final.encode("utf-8"))

    provider = OpenAIStreamingProvider(
        config=OpenAIClientConfig(api_key="example-api-key", default_model="gpt-4o-mini"),
        retry_policy=RetryPolicy(max_attempts=3, jitter_ratio=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )

    history = [Message.system("Use tools when needed."), Message.user("Compute 21 * 2")]
    assert estimate_messages_tokens(history) > 0

    agg1 = StreamAggregator()
    async for chunk in provider.stream(LLMRequest(messages=history)):
        agg1.feed(chunk)
    msg1, usage1 = agg1.finalize()

    assert len(msg1.tool_calls) == 1
    assert msg1.tool_calls[0] == ToolCall(
        id="call_calc", name="calc_math", arguments={"expr": "21 * 2"}
    )
    assert sleeps == [0.1]

    history.append(msg1)
    history.append(Message.tool("call_calc", "calc_math", "42"))

    agg2 = StreamAggregator()
    async for chunk in provider.stream(LLMRequest(messages=history)):
        agg2.feed(chunk)
    msg2, usage2 = agg2.finalize()

    assert msg2.content == "The result is 42."
    total_usage = usage1 + usage2
    assert total_usage == Usage(300_000, 150_000, 450_000)

    cost = CostCalculator().estimate_cost("gpt-4o-mini", total_usage)
    assert cost == pytest.approx(0.3 * 0.15 + 0.15 * 0.60)


async def test_end_to_end_mock_provider_stream_and_token_accounting() -> None:
    provider = MockLLMProvider(
        turns=[
            MockTurn(
                content="Calling tool",
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"msg": "你好"})],
                chunk_size=3,
            ),
            MockTurn(content="最终回答：你好", chunk_size=2),
        ],
        model="gpt-4o-mini",
    )

    messages = [Message.user("请测试中文工具调用")]
    agg1 = StreamAggregator()
    async for chunk in provider.stream(LLMRequest(messages=messages, model="gpt-4o-mini")):
        agg1.feed(chunk)
    asst1, u1 = agg1.finalize()
    assert asst1.tool_calls[0].arguments == {"msg": "你好"}

    messages.extend([asst1, Message.tool("c1", "echo", "你好")])
    agg2 = StreamAggregator()
    async for chunk in provider.stream(LLMRequest(messages=messages, model="gpt-4o-mini")):
        agg2.feed(chunk)
    asst2, u2 = agg2.finalize()
    assert asst2.content == "最终回答：你好"

    combined = u1 + u2
    assert combined.total_tokens > 0
    assert CostCalculator().estimate_cost("gpt-4o-mini", combined) > 0.0
