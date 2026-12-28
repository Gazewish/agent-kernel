"""Tests for SSE line parser and stream chunk aggregator."""

from __future__ import annotations

import pytest

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.messages import Role, Usage
from agent_kernel.protocol.streaming import StreamAggregator, StreamChunk, parse_sse_lines


def test_parse_sse_lines_handles_data_comments_multiline_and_done() -> None:
    lines = [
        ": keep-alive\n",
        "\n",
        "event: message\r\n",
        "data: {\"step\": 1}\r\n",
        "\r\n",
        "data: line-one\n",
        "data: line-two\n",
        "\n",
        "data: [DONE]\n",
        "\n",
        "data: {\"should_be_ignored\": true}\n",
        "\n",
    ]
    events = list(parse_sse_lines(lines))
    assert events == ['{"step": 1}', "line-one\nline-two"]


def test_parse_sse_lines_flushes_eof_without_trailing_blank_line() -> None:
    lines = ['data: {"delta": "hi"}']
    assert list(parse_sse_lines(lines)) == ['{"delta": "hi"}']


def test_stream_aggregator_merges_text_and_usage() -> None:
    agg = StreamAggregator()
    agg.feed(StreamChunk(delta_text="Hello, "))
    agg.feed(StreamChunk(delta_text="agent-kernel!"))
    agg.feed(
        StreamChunk(
            finish_reason="stop",
            usage=Usage(prompt_tokens=15, completion_tokens=5, total_tokens=20),
        )
    )

    msg, usage = agg.finalize()
    assert msg.role == Role.ASSISTANT
    assert msg.content == "Hello, agent-kernel!"
    assert msg.tool_calls == []
    assert agg.finish_reason == "stop"
    assert usage == Usage(15, 5, 20)


def test_stream_aggregator_merges_split_tool_call_deltas() -> None:
    agg = StreamAggregator()
    agg.feed(StreamChunk(delta_text="Thinking... "))
    agg.feed(
        StreamChunk(
            tool_call_deltas=[
                {
                    "index": 0,
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"pa'},
                }
            ]
        )
    )
    agg.feed(
        StreamChunk(
            tool_call_deltas=[
                {
                    "index": 1,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc_math", "arguments": '{"expr": "1+1"}'},
                }
            ]
        )
    )
    agg.feed(
        StreamChunk(
            tool_call_deltas=[
                {
                    "index": 0,
                    "function": {"arguments": 'th": "README.md"}'},
                }
            ]
        )
    )
    agg.feed(StreamChunk(finish_reason="tool_calls", usage=Usage(20, 12, 32)))

    msg, usage = agg.finalize()
    assert msg.content == "Thinking... "
    assert len(msg.tool_calls) == 2
    assert msg.tool_calls[0].id == "call_0"
    assert msg.tool_calls[0].name == "read_file"
    assert msg.tool_calls[0].arguments == {"path": "README.md"}
    assert msg.tool_calls[1].id == "call_1"
    assert msg.tool_calls[1].name == "calc_math"
    assert msg.tool_calls[1].arguments == {"expr": "1+1"}
    assert usage.total_tokens == 32


def test_stream_aggregator_raises_on_invalid_tool_call_json() -> None:
    agg = StreamAggregator()
    agg.feed(
        StreamChunk(
            tool_call_deltas=[
                {
                    "index": 0,
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "broken", "arguments": '{"unclosed": '},
                }
            ]
        )
    )
    with pytest.raises(ProviderError):
        agg.finalize()
