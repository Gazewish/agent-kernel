"""Pydantic argument validation and LLM-friendly error formatting for tools."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ValidationError

from agent_kernel.protocol.errors import ToolValidationError
from agent_kernel.tools.spec import BaseTool


def format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """Format a Pydantic ValidationError into a concise, structured summary."""
    issues: list[str] = []
    for err in exc.errors():
        loc_parts = err.get("loc", ())
        loc = ".".join(str(part) for part in loc_parts) if loc_parts else "<root>"
        msg = err.get("msg", "invalid value")
        err_type = err.get("type", "validation_error")
        issues.append(f"{loc}: {msg} ({err_type})")
    summary = "; ".join(issues) if issues else str(exc)
    return f"Invalid arguments for tool '{tool_name}': {summary}"


def validate_tool_arguments(
    tool_obj: BaseTool,
    raw_args: dict[str, Any] | str,
) -> BaseModel:
    """Parse and validate tool arguments against tool_obj.args_model."""
    tool_name = tool_obj.spec.name
    parsed: dict[str, Any]

    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            parsed = {}
        else:
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ToolValidationError(
                    f"Malformed JSON arguments for tool '{tool_name}': {exc.msg}",
                    tool_name=tool_name,
                ) from exc
            if not isinstance(decoded, dict):
                raise ToolValidationError(
                    f"Arguments for tool '{tool_name}' must decode to a JSON object, "
                    f"got {type(decoded).__name__}",
                    tool_name=tool_name,
                )
            parsed = decoded
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        raise ToolValidationError(
            f"Arguments for tool '{tool_name}' must be a dict or JSON string, "
            f"got {type(raw_args).__name__}",
            tool_name=tool_name,
        )

    try:
        return tool_obj.args_model.model_validate(parsed)
    except ValidationError as exc:
        raise ToolValidationError(
            format_validation_error(tool_name, exc),
            tool_name=tool_name,
        ) from exc
