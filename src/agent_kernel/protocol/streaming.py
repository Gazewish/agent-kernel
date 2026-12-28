"""SSE line parser and streaming chunk aggregator."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Message, ToolCall, Usage


class StreamChunk(BaseModel):
    """Single incremental output chunk yielded by a streaming LLM provider."""

    delta_text: str = ""
    tool_call_deltas: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None


class SSELineDecoder:
    """Stateful incremental decoder for Server-Sent Events (SSE) data frames."""

    def __init__(self) -> None:
        self._data_lines: list[str] = []
        self._done = False

    @property
    def is_done(self) -> bool:
        """Return True once the OpenAI '[DONE]' sentinel has been observed."""
        return self._done

    def feed_line(self, raw_line: str) -> str | None:
        """Feed one raw line and return a complete SSE data payload when dispatched."""
        if self._done:
            return None

        line = raw_line.rstrip("\r\n")
        if line == "":
            return self._flush()

        if line.startswith(":"):
            return None

        field, sep, value = line.partition(":")
        if not sep:
            return None

        if field == "data":
            if value.startswith(" "):
                value = value[1:]
            self._data_lines.append(value)

        return None

    def flush(self) -> str | None:
        """Flush any buffered data lines at end-of-stream."""
        if self._done:
            return None
        return self._flush()

    def _flush(self) -> str | None:
        if not self._data_lines:
            return None
        payload = "\n".join(self._data_lines)
        self._data_lines.clear()
        if payload == "[DONE]":
            self._done = True
            return None
        return payload


def parse_sse_lines(lines: Iterable[str]) -> Iterator[str]:
    """Parse SSE text lines into event data payloads, stopping at '[DONE]'."""
    decoder = SSELineDecoder()
    for raw_line in lines:
        payload = decoder.feed_line(raw_line)
        if payload is not None:
            yield payload
        if decoder.is_done:
            return

    trailing = decoder.flush()
    if trailing is not None:
        yield trailing


@dataclass
class _ToolCallAccumulator:
    """Mutable builder for reassembling a streamed tool call."""

    call_id: str = ""
    name: str = ""
    arguments_parts: list[str] | None = None

    def __post_init__(self) -> None:
        if self.arguments_parts is None:
            self.arguments_parts = []


class StreamAggregator:
    """Aggregates StreamChunk deltas into a complete assistant Message and Usage."""

    def __init__(self) -> None:
        self._text_parts: list[str] = []
        self._tool_calls: dict[int, _ToolCallAccumulator] = {}
        self._finish_reason: str | None = None
        self._usage: Usage | None = None

    @property
    def finish_reason(self) -> str | None:
        """Return the last observed finish_reason, if any."""
        return self._finish_reason

    def feed(self, chunk: StreamChunk) -> None:
        """Merge a single StreamChunk into the aggregate state."""
        if chunk.delta_text:
            self._text_parts.append(chunk.delta_text)

        for delta in chunk.tool_call_deltas:
            raw_index = delta.get("index", 0)
            idx = int(raw_index) if isinstance(raw_index, int) else 0
            acc = self._tool_calls.setdefault(idx, _ToolCallAccumulator())

            delta_id = delta.get("id")
            if isinstance(delta_id, str) and delta_id:
                acc.call_id = delta_id

            fn_block = delta.get("function")
            if isinstance(fn_block, dict):
                fn_name = fn_block.get("name")
                if isinstance(fn_name, str) and fn_name:
                    acc.name += fn_name
                fn_args = fn_block.get("arguments")
                if isinstance(fn_args, str) and fn_args:
                    assert acc.arguments_parts is not None
                    acc.arguments_parts.append(fn_args)
            else:
                flat_name = delta.get("name")
                if isinstance(flat_name, str) and flat_name:
                    acc.name += flat_name
                flat_args = delta.get("arguments")
                if isinstance(flat_args, str) and flat_args:
                    assert acc.arguments_parts is not None
                    acc.arguments_parts.append(flat_args)

        if chunk.finish_reason is not None:
            self._finish_reason = chunk.finish_reason

        if chunk.usage is not None:
            self._usage = chunk.usage

    def finalize(self) -> tuple[Message, Usage]:
        """Finalize accumulated chunks into an assistant Message and Usage."""
        content = "".join(self._text_parts)
        tool_calls: list[ToolCall] = []

        for idx in sorted(self._tool_calls):
            acc = self._tool_calls[idx]
            assert acc.arguments_parts is not None
            raw_args = "".join(acc.arguments_parts).strip()
            if not raw_args:
                parsed_args: dict[str, Any] = {}
            else:
                try:
                    loaded = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise ProviderError(
                        f"Invalid JSON in streamed tool call arguments for '{acc.name}': {exc}",
                        code="invalid_stream_tool_args",
                        retryable=False,
                    ) from exc
                if not isinstance(loaded, dict):
                    raise ProviderError(
                        f"Streamed tool call arguments for '{acc.name}' must decode to a JSON object",
                        code="invalid_stream_tool_args",
                        retryable=False,
                    )
                parsed_args = loaded

            tool_calls.append(
                ToolCall(
                    id=acc.call_id or f"call_{idx}",
                    name=acc.name,
                    arguments=parsed_args,
                )
            )

        message = Message.assistant(text=content, tool_calls=tool_calls)
        return message, (self._usage or Usage())
