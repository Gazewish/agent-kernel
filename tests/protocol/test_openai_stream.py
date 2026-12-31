"""Tests for OpenAI SSE streaming provider using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Message, Usage
from agent_kernel.protocol.openai_client import OpenAIClientConfig
from agent_kernel.protocol.openai_stream import OpenAIStreamingProvider
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.streaming import StreamAggregator


async def test_openai_streaming_text_sse_and_usage_chunk() -> None:
    captured: dict[str, object] = {}

    sse_body = (
        ": keep-alive\n\n"
        'data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello "},"finish_reason":null}]}\n\n'
        'data: {"id":"1","choices":[{"index":0,"delta":{"content":"streaming!"},"finish_reason":"stop"}]}\n\n'
        'data: {"id":"1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    config = OpenAIClientConfig(api_key="example-api-key")
    provider = OpenAIStreamingProvider(config=config, transport=httpx.MockTransport(handler))

    agg = StreamAggregator()
    chunks = []
    async for chunk in provider.stream(LLMRequest(messages=[Message.user("hi")])):
        chunks.append(chunk)
        agg.feed(chunk)

    assert captured["auth"] == "Bearer example-api-key"
    assert isinstance(captured["body"], dict)
    assert captured["body"]["stream"] is True

    msg, usage = agg.finalize()
    assert len(chunks) == 3
    assert msg.content == "Hello streaming!"
    assert agg.finish_reason == "stop"
    assert usage == Usage(10, 4, 14)


async def test_openai_streaming_incremental_tool_call_deltas() -> None:
    sse_events = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": '},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "calc_math", "arguments": '{"expr": "2+2"}'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"notes.md"}'},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]
    raw = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw.encode("utf-8"))

    provider = OpenAIStreamingProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        transport=httpx.MockTransport(handler),
    )

    agg = StreamAggregator()
    async for chunk in provider.stream(LLMRequest(messages=[Message.user("run tools")])):
        agg.feed(chunk)

    msg, _ = agg.finalize()
    assert agg.finish_reason == "tool_calls"
    assert len(msg.tool_calls) == 2
    assert msg.tool_calls[0].id == "call_a"
    assert msg.tool_calls[0].name == "read_file"
    assert msg.tool_calls[0].arguments == {"path": "notes.md"}
    assert msg.tool_calls[1].id == "call_b"
    assert msg.tool_calls[1].name == "calc_math"
    assert msg.tool_calls[1].arguments == {"expr": "2+2"}


async def test_openai_streaming_raises_on_malformed_sse_json() -> None:
    raw = b"data: {not-json}\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw)

    provider = OpenAIStreamingProvider(
        config=OpenAIClientConfig(api_key="example-api-key"),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(ProviderError) as exc_info:
        async for _ in provider.stream(LLMRequest(messages=[Message.user("hi")])):
            pass
    assert exc_info.value.retryable is False
