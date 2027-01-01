"""Tool specification models, BaseTool contract, and @tool decorator."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, overload, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, create_model


class ToolSpec(BaseModel):
    """Declarative metadata and JSON Schema for an executable tool."""

    name: str = Field(min_length=1)
    description: str
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    tags: list[str] = Field(default_factory=list)
    requires_write: bool = False

    def to_openai_dict(self) -> dict[str, Any]:
        """Export tool specification in OpenAI chat completions function format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class BaseTool(ABC):
    """Abstract base class for all kernel tools."""

    spec: ToolSpec
    args_model: type[BaseModel]

    @abstractmethod
    async def run(self, args: BaseModel) -> str:
        """Execute the tool with validated arguments and return text output."""


class FunctionTool(BaseTool):
    """Concrete BaseTool wrapping a typed synchronous or asynchronous Python callable."""

    def __init__(
        self,
        func: Callable[..., Any],
        spec: ToolSpec,
        args_model: type[BaseModel],
    ) -> None:
        self._func = func
        self._is_async = inspect.iscoroutinefunction(func)
        self.spec = spec
        self.args_model = args_model

    async def run(self, args: BaseModel) -> str:
        """Invoke the underlying function and coerce its return value to text."""
        kwargs = {
            field_name: getattr(args, field_name)
            for field_name in type(args).model_fields
        }
        if self._is_async:
            result = await self._func(**kwargs)
        else:
            result = await asyncio.to_thread(self._func, **kwargs)
        return _coerce_tool_output(result)


def _coerce_tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _resolve_callable_hints(func: Callable[..., Any]) -> dict[str, Any]:
    try:
        return get_type_hints(func, include_extras=True)
    except Exception:
        globalns = getattr(func, "__globals__", {}) or {}
        resolved: dict[str, Any] = {}
        sig = inspect.signature(func)
        for param in sig.parameters.values():
            ann = param.annotation
            if ann is inspect.Parameter.empty:
                resolved[param.name] = Any
            elif isinstance(ann, str):
                resolved[param.name] = globalns.get(
                    ann, getattr(builtins, ann, Any)
                )
            else:
                resolved[param.name] = ann
        return resolved


def _build_args_model(tool_name: str, func: Callable[..., Any]) -> type[BaseModel]:
    sig = inspect.signature(func)
    hints = _resolve_callable_hints(func)
    field_definitions: dict[str, Any] = {}

    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(
                f"Tool function '{func.__name__}' cannot use *args or **kwargs"
            )
        annotation = hints.get(param.name, Any)
        if param.default is inspect.Parameter.empty:
            field_definitions[param.name] = (annotation, ...)
        else:
            field_definitions[param.name] = (annotation, param.default)

    camel = "".join(part.capitalize() for part in tool_name.split("_") if part)
    model_name = f"{camel or 'Tool'}Args"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **field_definitions,
    )


def _build_function_tool(
    func: Callable[..., Any],
    *,
    name: str | None,
    description: str | None,
    tags: Sequence[str] | None,
    requires_write: bool,
) -> FunctionTool:
    resolved_name = name.strip() if isinstance(name, str) and name.strip() else func.__name__
    raw_doc = inspect.getdoc(func) or ""
    resolved_desc = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else (raw_doc.strip() or f"Execute tool '{resolved_name}'.")
    )
    args_model = _build_args_model(resolved_name, func)
    schema = args_model.model_json_schema()
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})

    spec = ToolSpec(
        name=resolved_name,
        description=resolved_desc,
        parameters_schema=schema,
        tags=list(tags) if tags is not None else [],
        requires_write=bool(requires_write),
    )
    return FunctionTool(func=func, spec=spec, args_model=args_model)


@overload
def tool(func: Callable[..., Any], /) -> FunctionTool: ...


@overload
def tool(
    name: str | None = None,
    *,
    description: str | None = None,
    tags: Sequence[str] | None = None,
    requires_write: bool = False,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    name: str | Callable[..., Any] | None = None,
    description: str | None = None,
    tags: Sequence[str] | None = None,
    requires_write: bool = False,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """Decorate a typed sync or async function into an executable FunctionTool."""
    if callable(name) and description is None and tags is None and not requires_write:
        return _build_function_tool(
            name,
            name=None,
            description=None,
            tags=None,
            requires_write=False,
        )

    if name is not None and not isinstance(name, str):
        raise TypeError("Tool name must be a string or omitted")

    def decorator(func: Callable[..., Any]) -> FunctionTool:
        return _build_function_tool(
            func,
            name=name,
            description=description,
            tags=tags,
            requires_write=requires_write,
        )

    return decorator
