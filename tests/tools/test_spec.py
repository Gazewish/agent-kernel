"""Tests for ToolSpec, BaseTool, FunctionTool, and the @tool decorator."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

import agent_kernel.tools as tools_pkg
from agent_kernel.tools.spec import BaseTool, FunctionTool, ToolSpec, tool


def test_tools_init_has_no_eager_imports() -> None:
    init_path = Path(tools_pkg.__file__)
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    import_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert import_nodes == []


def test_tool_spec_defaults_and_openai_schema() -> None:
    spec = ToolSpec(
        name="ping",
        description="Check connectivity.",
        parameters_schema={"type": "object", "properties": {}},
    )
    assert spec.name == "ping"
    assert spec.description == "Check connectivity."
    assert spec.tags == []
    assert spec.requires_write is False
    openai_dict = spec.to_openai_dict()
    assert openai_dict == {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Check connectivity.",
            "parameters": {"type": "object", "properties": {}},
        },
    }


async def test_sync_tool_decorator_schema_and_execution() -> None:
    @tool(tags=["math", "demo"])
    def add_numbers(a: int, b: int = 10) -> int:
        """Add two integers together."""
        return a + b

    assert isinstance(add_numbers, FunctionTool)
    assert isinstance(add_numbers, BaseTool)
    assert add_numbers.spec.name == "add_numbers"
    assert add_numbers.spec.description == "Add two integers together."
    assert add_numbers.spec.tags == ["math", "demo"]
    assert add_numbers.spec.requires_write is False

    schema = add_numbers.spec.parameters_schema
    assert schema["type"] == "object"
    assert "a" in schema["properties"]
    assert "b" in schema["properties"]
    assert schema["required"] == ["a"]

    args = add_numbers.args_model(a=7)
    assert isinstance(args, BaseModel)
    output = await add_numbers.run(args)
    assert output == "17"


async def test_async_tool_decorator_custom_metadata() -> None:
    @tool(
        name="save_note",
        description="Persist a short markdown note.",
        tags=["notes", "write"],
        requires_write=True,
    )
    async def _save_note_impl(
        title: Annotated[str, Field(description="Note heading")],
        body: str,
    ) -> str:
        return f"saved:{title}:{len(body)}"

    assert _save_note_impl.spec.name == "save_note"
    assert _save_note_impl.spec.description == "Persist a short markdown note."
    assert _save_note_impl.spec.tags == ["notes", "write"]
    assert _save_note_impl.spec.requires_write is True

    props = _save_note_impl.spec.parameters_schema["properties"]
    assert props["title"]["description"] == "Note heading"
    assert set(_save_note_impl.spec.parameters_schema["required"]) == {"title", "body"}

    args = _save_note_impl.args_model(title="Plan", body="hello")
    assert await _save_note_impl.run(args) == "saved:Plan:5"


async def test_bare_tool_decorator_without_parentheses() -> None:
    @tool
    def greet(person: str) -> str:
        """Greet someone by name."""
        return f"Hello, {person}!"

    assert isinstance(greet, FunctionTool)
    assert greet.spec.name == "greet"
    args = greet.args_model(person="Ada")
    assert await greet.run(args) == "Hello, Ada!"
