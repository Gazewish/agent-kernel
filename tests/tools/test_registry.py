"""Tests for ToolRegistry registration, tag filtering, and OpenAI schema export."""

from __future__ import annotations

import pytest

from agent_kernel.protocol.errors import ToolError
from agent_kernel.tools.registry import ToolRegistry
from agent_kernel.tools.spec import tool


@tool(tags=["fs", "read"])
def read_stub(path: str) -> str:
    """Read a file stub."""
    return path


@tool(tags=["fs", "write"], requires_write=True)
def write_stub(path: str, text: str) -> str:
    """Write a file stub."""
    return f"{path}:{text}"


@tool(tags=["math"])
def square_stub(n: int) -> int:
    """Square an integer."""
    return n * n


def test_register_get_and_duplicate_rejection() -> None:
    registry = ToolRegistry()
    registry.register(read_stub)
    assert registry.get("read_stub") is read_stub

    with pytest.raises(ToolError) as dup_exc:
        registry.register(read_stub)
    assert dup_exc.value.tool_name == "read_stub"

    @tool(name="read_stub", tags=["fs", "read"])
    def replacement_stub(path: str) -> str:
        """Replacement reader."""
        return f"v2:{path}"

    registry.register(replacement_stub, overwrite=True)
    assert registry.get("read_stub") is replacement_stub


def test_get_unknown_tool_raises_tool_error() -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolError) as exc_info:
        registry.get("nonexistent_tool")
    assert exc_info.value.tool_name == "nonexistent_tool"


def test_list_tools_preserves_order_and_filters_by_tag() -> None:
    registry = ToolRegistry()
    registry.register(read_stub)
    registry.register(write_stub)
    registry.register(square_stub)

    assert [t.spec.name for t in registry.list_tools()] == [
        "read_stub",
        "write_stub",
        "square_stub",
    ]
    assert [t.spec.name for t in registry.list_tools(tag="fs")] == [
        "read_stub",
        "write_stub",
    ]
    assert [t.spec.name for t in registry.list_tools(tag="math")] == ["square_stub"]
    assert registry.list_tools(tag="nonexistent") == []


def test_to_openai_tools_wire_format() -> None:
    registry = ToolRegistry()
    registry.register(read_stub)
    registry.register(square_stub)

    exported = registry.to_openai_tools(tag="math")
    assert len(exported) == 1
    item = exported[0]
    assert item["type"] == "function"
    assert item["function"]["name"] == "square_stub"
    assert item["function"]["description"] == "Square an integer."
    assert item["function"]["parameters"]["type"] == "object"
    assert "n" in item["function"]["parameters"]["properties"]
