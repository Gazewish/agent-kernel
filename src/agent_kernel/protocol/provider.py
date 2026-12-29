"""Abstract LLMProvider interface and request/response models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, Field

from agent_kernel.protocol.messages import Message, Usage
from agent_kernel.protocol.streaming import StreamChunk


class LLMRequest(BaseModel):
    """Normalized request payload sent to any LLMProvider."""

    messages: list[Message]
    model: str = "mock-model"
    tools: list[dict[str, Any]] = Field(default_factory=list)
    temperature: float = 0.0
    max_tokens: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized non-streaming response returned by an LLMProvider."""

    message: Message
    usage: Usage
    model: str
    finish_reason: str = "stop"
    latency_ms: float = 0.0


class LLMProvider(ABC):
    """Abstract contract for synchronous-completion and streaming LLM backends."""

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a chat completion request and return a full LLMResponse."""

    @abstractmethod
    def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Stream incremental StreamChunk outputs for a chat completion request."""

    async def aclose(self) -> None:
        """Release any underlying network or transport resources."""

    async def __aenter__(self) -> LLMProvider:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
