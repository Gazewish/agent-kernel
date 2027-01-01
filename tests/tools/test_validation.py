"""Tests for Pydantic tool argument validation and structured error formatting."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from agent_kernel.protocol.errors import ToolValidationError
from agent_kernel.tools.spec import tool
from agent_kernel.tools.validation import (
    format_validation_error,
    validate_tool_arguments,
)


@tool
def repeat_label(count: int, label: str = "item") -> str:
    """Repeat a label count times."""
    return ",".join([label] * count)


@tool
def get_version() -> str:
    """Return kernel version."""
    return "0.1.0"


def test_validate_dict_and_json_string_arguments() -> None:
    from_dict = validate_tool_arguments(repeat_label, {"count": 3, "label": "ok"})
    assert isinstance(from_dict, BaseModel)
    assert getattr(from_dict, "count") == 3
    assert getattr(from_dict, "label") == "ok"

    from_json = validate_tool_arguments(repeat_label, '{"count": 2}')
    assert getattr(from_json, "count") == 2
    assert getattr(from_json, "label") == "item"

    from_empty = validate_tool_arguments(get_version, "")
    assert isinstance(from_empty, BaseModel)


def test_validate_missing_and_wrong_type_arguments() -> None:
    with pytest.raises(ToolValidationError) as missing_exc:
        validate_tool_arguments(repeat_label, {})
    assert missing_exc.value.tool_name == "repeat_label"
    assert "count" in missing_exc.value.message

    with pytest.raises(ToolValidationError) as type_exc:
        validate_tool_arguments(repeat_label, {"count": "not-an-int"})
    assert type_exc.value.tool_name == "repeat_label"
    assert "count" in type_exc.value.message


def test_validate_rejects_unexpected_extra_fields() -> None:
    with pytest.raises(ToolValidationError) as extra_exc:
        validate_tool_arguments(
            repeat_label,
            {"count": 1, "unexpected_argument": True},
        )
    assert extra_exc.value.tool_name == "repeat_label"
    assert "unexpected_argument" in extra_exc.value.message


def test_validate_rejects_malformed_json_and_non_object_json() -> None:
    with pytest.raises(ToolValidationError) as bad_json:
        validate_tool_arguments(repeat_label, "{bad json")
    assert bad_json.value.tool_name == "repeat_label"

    with pytest.raises(ToolValidationError) as list_json:
        validate_tool_arguments(repeat_label, "[1, 2, 3]")
    assert list_json.value.tool_name == "repeat_label"


def test_format_validation_error_includes_tool_name_and_locations() -> None:
    class DemoModel(BaseModel):
        limit: int

    with pytest.raises(ValidationError) as exc_info:
        DemoModel.model_validate({"limit": "bad"})

    formatted = format_validation_error("demo_tool", exc_info.value)
    assert "demo_tool" in formatted
    assert "limit" in formatted
