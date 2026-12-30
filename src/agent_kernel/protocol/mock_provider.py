"""Deterministic offline MockLLMProvider for zero-cost testing."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Message, ToolCall, Usage
from agent_kernel.protocol.provider import LLMProvider, LLMRequest, LLMResponse
from agent_kernel.protocol.streaming import StreamChunk
from agent_kernel.protocol.tokens import estimate_messages_tokens


@dataclass
class MockTurn:
    """Single scripted turn for MockLLMProvider playback."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    error: Exception | None = None
    finish_reason: str = "stop"
    chunk_size: int = 4
    usage: Usage | None = None


class MockLLMProvider(LLMProvider):
    """Deterministic scripted LLMProvider supporting multi-turn, streaming, and fault injection."""

    def __init__(
        self,
        turns: Sequence[MockTurn | str],
        model: str = "mock-model",
    ) -> None:
        self._turns: list[MockTurn] = [
            MockTurn(content=item) if isinstance(item, str) else item
            for item in turns
        ]
        self._cursor: int = 0
        self.model: str = model
        self.requests: list[LLMRequest] = []

    @property
    def remaining_turns(self) -> int:
        """Return the number of unplayed scripted turns."""
        return max(0, len(self._turns) - self._cursor)

    def reset(self) -> None:
        """Reset playback cursor and recorded requests."""
        self._cursor = 0
        self.requests.clear()

    def _next_turn(self, request: LLMRequest) -> MockTurn:
        self.requests.append(request)
        if self._cursor >= len(self._turns):
            raise ProviderError(
                "MockLLMProvider has no more scripted turns remaining",
                code="mock_exhausted",
                retryable=False,
            )
        turn = self._turns[self._cursor]
        self._cursor += 1
        return turn

    @staticmethod
    def _resolve_finish_reason(turn: MockTurn) -> str:
        if turn.tool_calls and turn.finish_reason == "stop":
            return "tool_calls"
        return turn.finish_reason

    @staticmethod
    def _resolve_usage(request: LLMRequest, message: Message, turn: MockTurn) -> Usage:
        if turn.usage is not None:
            return turn.usage
        prompt_tokens = estimate_messages_tokens(request.messages)
        completion_tokens = estimate_messages_tokens([message])
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Return the next scripted turn as a complete LLMResponse."""
        turn = self._next_turn(request)
        if turn.error is not None:
            raise turn.error

        message = Message.assistant(text=turn.content, tool_calls=turn.tool_calls)
        finish_reason = self._resolve_finish_reason(turn)
        usage = self._resolve_usage(request, message, turn)
        model_name = request.model or self.model
        return LLMResponse(
            message=message,
            usage=usage,
            model=model_name,
            finish_reason=finish_reason,
            latency_ms=0.1,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Yield incremental StreamChunks for text and tool call deltas."""
        turn = self._next_turn(request)
        if turn.error is not None:
            raise turn.error

        step = max(1, turn.chunk_size)
        if turn.content:
            for offset in range(0, len(turn.content), step):
                yield StreamChunk(delta_text=turn.content[offset : offset + step])

        for idx, call in enumerate(turn.tool_calls):
            args_json = json.dumps(call.arguments, ensure_ascii=False)
            pieces = [args_json[offset : offset + step] for offset in range(0, len(args_json), step)]
            if not pieces:
                pieces = ["{}"]
            for piece_idx, piece in enumerate(pieces):
                if piece_idx == 0:
                    delta = {
                        "index": idx,
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": piece},
                    }
                else:
                    delta = {
                        "index": idx,
                        "function": {"arguments": piece},
                    }
                yield StreamChunk(tool_call_deltas=[delta])

        message = Message.assistant(text=turn.content, tool_calls=turn.tool_calls)
        finish_reason = self._resolve_finish_reason(turn)
        usage = self._resolve_usage(request, message, turn)
        yield StreamChunk(finish_reason=finish_reason, usage=usage)
