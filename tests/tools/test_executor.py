"""Tests for ToolExecutor single-call execution, policy checks, and truncation."""

from __future__ import annotations

from pathlib import Path

from agent_kernel.protocol.messages import ToolCall
from agent_kernel.tools.executor import ToolExecutor
from agent_kernel.tools.policy import PermissionPolicy
from agent_kernel.tools.registry import ToolRegistry
from agent_kernel.tools.spec import tool


@tool
def echo_text(message: str) -> str:
    """Echo input message."""
    return f"echo:{message}"


@tool
def generate_long_output(length: int) -> str:
    """Generate repeated characters."""
    return "X" * length


@tool(requires_write=True)
def mutate_resource(target: str) -> str:
    """Mutate a target resource."""
    return f"mutated:{target}"


async def test_execute_one_success_and_duration() -> None:
    registry = ToolRegistry()
    registry.register(echo_text)
    executor = ToolExecutor(registry=registry)

    result = await executor.execute_one(
        ToolCall(id="call_1", name="echo_text", arguments={"message": "kernel"})
    )
    assert result.tool_call_id == "call_1"
    assert result.name == "echo_text"
    assert result.content == "echo:kernel"
    assert result.is_error is False
    assert result.duration_ms >= 0.0


async def test_execute_one_unknown_tool_and_validation_error_return_error_result() -> None:
    registry = ToolRegistry()
    registry.register(echo_text)
    executor = ToolExecutor(registry=registry)

    missing_res = await executor.execute_one(
        ToolCall(id="call_missing", name="does_not_exist", arguments={})
    )
    assert missing_res.is_error is True
    assert "does_not_exist" in missing_res.content

    invalid_res = await executor.execute_one(
        ToolCall(id="call_invalid", name="echo_text", arguments={})
    )
    assert invalid_res.is_error is True
    assert "message" in invalid_res.content


async def test_execute_one_output_truncation_marker() -> None:
    registry = ToolRegistry()
    registry.register(generate_long_output)
    executor = ToolExecutor(registry=registry, max_output_chars=80)

    result = await executor.execute_one(
        ToolCall(id="call_long", name="generate_long_output", arguments={"length": 400})
    )
    assert result.is_error is False
    assert result.content.endswith("...[truncated]")
    assert len(result.content) <= 80


async def test_execute_one_enforces_policy_read_only_and_approval_hook(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry()
    registry.register(echo_text)
    registry.register(mutate_resource)

    ro_executor = ToolExecutor(
        registry=registry,
        policy=PermissionPolicy(workspace_root=tmp_path, read_only=True),
    )
    ro_res = await ro_executor.execute_one(
        ToolCall(id="c_ro", name="mutate_resource", arguments={"target": "doc"})
    )
    assert ro_res.is_error is True
    assert "read-only" in ro_res.content.lower()

    hook_executor = ToolExecutor(
        registry=registry,
        policy=PermissionPolicy(
            workspace_root=tmp_path,
            approval_hook=lambda name, _args: name != "mutate_resource",
        ),
    )
    allowed_res = await hook_executor.execute_one(
        ToolCall(id="c_ok", name="echo_text", arguments={"message": "hi"})
    )
    assert allowed_res.is_error is False

    denied_res = await hook_executor.execute_one(
        ToolCall(id="c_deny", name="mutate_resource", arguments={"target": "doc"})
    )
    assert denied_res.is_error is True
    assert "approval" in denied_res.content.lower() or "denied" in denied_res.content.lower()
