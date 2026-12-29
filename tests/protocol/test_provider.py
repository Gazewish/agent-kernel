"""Tests for abstract LLMProvider interface and request/response models."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agent_kernel.protocol.messages import Message, Usage
from agent_kernel.protocol.provider import LLMProvider, LLMRequest, LLMResponse
from agent_kernel.protocol.streaming import StreamChunk


def test_llm_provider_is_abstract() -> None:
    with pytest.raises(TypeError):
        LLMProvider()  # type: ignore[abstract]


def test_llm_request_and_response_models() -> None:
    req = LLMRequest(messages=[Message.user("Ping")])
    assert req.model == "mock-model"
    assert req.tools == []
    assert req.temperature == 0.0
    assert req.max_tokens is None
    assert req.extra == {}

    restored = LLMRequest.model_validate_json(req.model_dump_json())
    assert restored == req

    resp = LLMResponse(
        message=Message.assistant("Pong"),
        usage=Usage(5, 2, 7),
        model="mock-model",
    )
    assert resp.finish_reason == "stop"
    assert resp.latency_ms == 0.0
    assert resp.message.content == "Pong"


class _EchoProvider(LLMProvider):
    async def complete(self, request: LLMRequest) -> LLMResponse:
        last_text = request.messages[-1].content if request.messages else ""
        return LLMResponse(
            message=Message.assistant(f"echo:{last_text}"),
            usage=Usage(4, 4, 8),
            model=request.model,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(request)
        yield StreamChunk(
            delta_text=resp.message.content,
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )


async def test_concrete_provider_complete_stream_and_context_manager() -> None:
    async with _EchoProvider() as provider:
        req = LLMRequest(messages=[Message.user("hello")])
        resp = await provider.complete(req)
        assert resp.message.content == "echo:hello"

        chunks = [chunk async for chunk in provider.stream(req)]
        assert len(chunks) == 1
        assert chunks[0].delta_text == "echo:hello"
        assert chunks[0].finish_reason == "stop"
