"""Tests for OpenAI-compatible async HTTP client using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Message, Usage
from agent_kernel.protocol.openai_client import OpenAIClientConfig, OpenAIProvider
from agent_kernel.protocol.provider import LLMRequest


async def test_openai_client_sends_headers_payload_and_parses_completion() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-001",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from mock OpenAI!",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 6,
                    "total_tokens": 18,
                },
            },
        )

    config = OpenAIClientConfig(
        api_key="example-api-key",
        base_url="https://api.openai.com/v1/",
        default_model="gpt-4o-mini",
    )
    provider = OpenAIProvider(config=config, transport=httpx.MockTransport(handler))

    request = LLMRequest(
        messages=[Message.system("Be concise."), Message.user("Hi")],
        temperature=0.2,
        max_tokens=128,
        tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
    )
    resp = await provider.complete(request)

    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == "Bearer example-api-key"

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 128
    assert len(body["messages"]) == 2
    assert len(body["tools"]) == 1

    assert resp.message.content == "Hello from mock OpenAI!"
    assert resp.model == "gpt-4o-mini"
    assert resp.finish_reason == "stop"
    assert resp.usage == Usage(12, 6, 18)
    assert resp.latency_ms >= 0.0


async def test_openai_client_parses_tool_calls_and_explicit_model() -> None:
    captured_model: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_model.append(body["model"])
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_xyz",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path": "pyproject.toml"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    config = OpenAIClientConfig(api_key="example-api-key")
    provider = OpenAIProvider(config=config, transport=httpx.MockTransport(handler))
    resp = await provider.complete(
        LLMRequest(messages=[Message.user("Read pyproject")], model="gpt-4o")
    )

    assert captured_model == ["gpt-4o"]
    assert resp.finish_reason == "tool_calls"
    assert resp.message.content == ""
    assert len(resp.message.tool_calls) == 1
    assert resp.message.tool_calls[0].id == "call_xyz"
    assert resp.message.tool_calls[0].name == "read_file"
    assert resp.message.tool_calls[0].arguments == {"path": "pyproject.toml"}


async def test_openai_client_fallback_stream_yields_single_chunk() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Single chunk"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    config = OpenAIClientConfig(api_key="example-api-key")
    provider = OpenAIProvider(config=config, transport=httpx.MockTransport(handler))
    chunks = [
        c async for c in provider.stream(LLMRequest(messages=[Message.user("hi")]))
    ]
    assert len(chunks) == 1
    assert chunks[0].delta_text == "Single chunk"
    assert chunks[0].finish_reason == "stop"
    assert chunks[0].usage == Usage(5, 2, 7)


async def test_openai_client_raises_on_malformed_json_response() -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-valid-json")

    config = OpenAIClientConfig(api_key="example-api-key")
    provider = OpenAIProvider(config=config, transport=httpx.MockTransport(bad_json_handler))
    with pytest.raises(ProviderError) as exc_info:
        await provider.complete(LLMRequest(messages=[Message.user("hi")]))
    assert exc_info.value.retryable is False

    def missing_choices_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "empty"})

    provider2 = OpenAIProvider(
        config=config, transport=httpx.MockTransport(missing_choices_handler)
    )
    with pytest.raises(ProviderError) as exc_info2:
        await provider2.complete(LLMRequest(messages=[Message.user("hi")]))
    assert exc_info2.value.retryable is False
