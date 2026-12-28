"""Pydantic v2 message, tool call, tool result, and token usage schemas."""

from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class Role(StrEnum):
    """Conversation participant roles compatible with OpenAI chat completions."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(BaseModel):
    """Structured tool invocation requested by an assistant turn."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        """Convert to OpenAI chat completion tool_call wire format."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


class ToolResult(BaseModel):
    """Outcome produced by executing a ToolCall."""

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    duration_ms: float = 0.0


class Usage(BaseModel):
    """Token usage statistics for one or more model calls."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    def __init__(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        if total_tokens is None:
            if "total_tokens" in kwargs:
                total_tokens = kwargs.pop("total_tokens")
            else:
                total_tokens = prompt_tokens + completion_tokens
        super().__init__(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            **kwargs,
        )

    @model_validator(mode="before")
    @classmethod
    def _populate_total_tokens(cls, data: Any) -> Any:
        if isinstance(data, dict) and "total_tokens" not in data:
            prompt = int(data.get("prompt_tokens", 0) or 0)
            completion = int(data.get("completion_tokens", 0) or 0)
            return {**data, "total_tokens": prompt + completion}
        return data

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class Message(BaseModel):
    """Single message in an agent conversation history."""

    role: Role
    content: str = ""
    name: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _validate_role_constraints(self) -> Message:
        if self.role == Role.TOOL:
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("tool_call_id is required for tool messages")
        if self.tool_calls and self.role != Role.ASSISTANT:
            raise ValueError("tool_calls are only permitted on assistant messages")
        return self

    @classmethod
    def system(cls, text: str) -> Message:
        """Create a system prompt message."""
        return cls(role=Role.SYSTEM, content=text)

    @classmethod
    def user(cls, text: str, name: str | None = None) -> Message:
        """Create a user message."""
        return cls(role=Role.USER, content=text, name=name)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> Message:
        """Create an assistant message with optional tool calls."""
        return cls(
            role=Role.ASSISTANT,
            content=text,
            tool_calls=list(tool_calls or []),
        )

    @classmethod
    def tool(cls, tool_call_id: str, name: str, content: str) -> Message:
        """Create a tool result message bound to a specific tool_call_id."""
        return cls(
            role=Role.TOOL,
            tool_call_id=tool_call_id,
            name=name,
            content=content,
        )

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize this message into OpenAI chat completions wire format."""
        payload: dict[str, Any] = {
            "role": self.role.value,
            "content": self.content,
        }
        if self.name is not None:
            payload["name"] = self.name
        if self.role == Role.ASSISTANT and self.tool_calls:
            payload["tool_calls"] = [call.to_openai_dict() for call in self.tool_calls]
        if self.role == Role.TOOL and self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        return payload
