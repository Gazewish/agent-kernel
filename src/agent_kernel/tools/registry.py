"""ToolRegistry for managing tools, tag filtering, and OpenAI schema export."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent_kernel.protocol.errors import ToolError
from agent_kernel.tools.spec import BaseTool


class ToolRegistry:
    """Ordered registry of BaseTool instances supporting tag queries and schema export."""

    def __init__(self, tools: Sequence[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        if tools:
            for item in tools:
                self.register(item)

    def register(self, tool_obj: BaseTool, overwrite: bool = False) -> None:
        """Register a BaseTool instance; rejects duplicates unless overwrite=True."""
        name = tool_obj.spec.name
        if name in self._tools and not overwrite:
            raise ToolError(
                f"Tool '{name}' is already registered",
                tool_name=name,
                code="duplicate_tool",
            )
        self._tools[name] = tool_obj

    def get(self, name: str) -> BaseTool:
        """Retrieve a registered tool by exact name or raise ToolError."""
        tool_obj = self._tools.get(name)
        if tool_obj is None:
            raise ToolError(
                f"Unknown tool: '{name}'",
                tool_name=name,
                code="tool_not_found",
            )
        return tool_obj

    def list_tools(self, tag: str | None = None) -> list[BaseTool]:
        """List registered tools in insertion order, optionally filtered by tag."""
        if tag is None:
            return list(self._tools.values())
        return [t for t in self._tools.values() if tag in t.spec.tags]

    def to_openai_tools(self, tag: str | None = None) -> list[dict[str, Any]]:
        """Export registered tools as OpenAI function-calling tool definitions."""
        return [t.spec.to_openai_dict() for t in self.list_tools(tag=tag)]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
