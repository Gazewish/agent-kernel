"""Tests for Pydantic message, tool call, tool result, and usage schemas."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from agent_kernel.protocol.messages import Message, Role, ToolCall, ToolResult, Usage


def test_role_enum_values() -> None:
    assert Role.SYSTEM == "system"
    assert Role.USER == "user"
    assert Role.ASSISTANT == "assistant"
    assert Role.TOOL == "tool"


def test_usage_construction_and_addition() -> None:
    default_usage = Usage()
    assert default_usage.prompt_tokens == 0
    assert default_usage.completion_tokens == 0
    assert default_usage.total_tokens == 0

    positional = Usage(100, 50, 150)
    assert positional.prompt_tokens == 100
    assert positional.completion_tokens == 50
    assert positional.total_tokens == 150

    auto_total = Usage(prompt_tokens=12, completion_tokens=8)
    assert auto_total.total_tokens == 20

    combined = positional + auto_total
    assert combined == Usage(112, 58, 170)

    with pytest.raises(ValidationError):
        Usage(prompt_tokens=-1)


def test_tool_call_and_tool_result_models() -> None:
    call = ToolCall(id="call_1", name="read_file", arguments={"path": "notes.txt"})
    openai_call = call.to_openai_dict()
    assert openai_call["id"] == "call_1"
    assert openai_call["type"] == "function"
    assert openai_call["function"]["name"] == "read_file"
    assert isinstance(openai_call["function"]["arguments"], str)
    assert json.loads(openai_call["function"]["arguments"]) == {"path": "notes.txt"}

    result = ToolResult(tool_call_id="call_1", name="read_file", content="hello")
    assert result.is_error is False
    assert result.duration_ms == 0.0


def test_message_constructors_and_round_trip() -> None:
    call = ToolCall(id="call_42", name="calc_math", arguments={"expr": "2 + 3"})
    msgs = [
        Message.system("You are concise."),
        Message.user("Compute 2 + 3."),
        Message.assistant(text="", tool_calls=[call]),
        Message.tool("call_42", "calc_math", "5"),
        Message.assistant("The answer is 5."),
    ]

    for msg in msgs:
        raw_json = msg.model_dump_json()
        restored = Message.model_validate_json(raw_json)
        assert restored == msg


def test_message_to_openai_dict_formats() -> None:
    sys_dict = Message.system("Be helpful.").to_openai_dict()
    assert sys_dict == {"role": "system", "content": "Be helpful."}

    user_dict = Message.user("Hello").to_openai_dict()
    assert user_dict == {"role": "user", "content": "Hello"}

    call = ToolCall(id="call_abc", name="grep_text", arguments={"query": "TODO", "limit": 5})
    asst_dict = Message.assistant(text="", tool_calls=[call]).to_openai_dict()
    assert asst_dict["role"] == "assistant"
    assert len(asst_dict["tool_calls"]) == 1
    fn_block = asst_dict["tool_calls"][0]["function"]
    assert fn_block["name"] == "grep_text"
    assert isinstance(fn_block["arguments"], str)
    assert json.loads(fn_block["arguments"]) == {"query": "TODO", "limit": 5}

    tool_dict = Message.tool("call_abc", "grep_text", "line 1: TODO").to_openai_dict()
    assert tool_dict == {
        "role": "tool",
        "name": "grep_text",
        "tool_call_id": "call_abc",
        "content": "line 1: TODO",
    }


def test_tool_message_requires_tool_call_id() -> None:
    with pytest.raises(ValidationError):
        Message(role=Role.TOOL, name="read_file", content="ok")

    with pytest.raises(ValidationError):
        Message.tool("", "read_file", "ok")


def test_non_assistant_message_rejects_tool_calls() -> None:
    call = ToolCall(id="call_1", name="echo", arguments={})
    with pytest.raises(ValidationError):
        Message(role=Role.USER, content="hi", tool_calls=[call])
