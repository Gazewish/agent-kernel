"""Tests for structured protocol exception hierarchy."""

from __future__ import annotations

import ast
from pathlib import Path

import agent_kernel.protocol as protocol_pkg
from agent_kernel.protocol.errors import (
    AuthenticationError,
    BudgetExceededError,
    CheckpointError,
    KernelError,
    MCPError,
    PolicyViolationError,
    ProviderError,
    RateLimitError,
    ToolError,
    ToolValidationError,
)


def test_protocol_init_has_no_eager_imports() -> None:
    init_path = Path(protocol_pkg.__file__)
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    import_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert import_nodes == []


def test_error_inheritance_hierarchy() -> None:
    assert issubclass(KernelError, Exception)
    assert issubclass(ProviderError, KernelError)
    assert issubclass(RateLimitError, ProviderError)
    assert issubclass(RateLimitError, KernelError)
    assert issubclass(AuthenticationError, ProviderError)
    assert issubclass(AuthenticationError, KernelError)
    assert issubclass(ToolError, KernelError)
    assert issubclass(ToolValidationError, ToolError)
    assert issubclass(PolicyViolationError, KernelError)
    assert issubclass(BudgetExceededError, KernelError)
    assert issubclass(CheckpointError, KernelError)
    assert issubclass(MCPError, KernelError)


def test_kernel_and_provider_error_attributes() -> None:
    base = KernelError("something went wrong")
    assert str(base) == "something went wrong"
    assert base.message == "something went wrong"
    assert base.code == "kernel_error"
    assert base.retryable is False

    provider_err = ProviderError("upstream failure", status_code=503, retryable=True)
    assert provider_err.message == "upstream failure"
    assert provider_err.status_code == 503
    assert provider_err.code == "provider_error"
    assert provider_err.retryable is True


def test_rate_limit_and_authentication_retryable_flags() -> None:
    rate_err = RateLimitError("too many requests", retry_after=2.5)
    assert rate_err.retryable is True
    assert rate_err.status_code == 429
    assert rate_err.retry_after == 2.5
    assert rate_err.code == "rate_limit_error"

    auth_err = AuthenticationError("bad credentials")
    assert auth_err.retryable is False
    assert auth_err.status_code == 401
    assert auth_err.code == "authentication_error"


def test_domain_specific_error_defaults() -> None:
    tool_err = ToolError("command failed", tool_name="run_shell")
    assert tool_err.tool_name == "run_shell"
    assert tool_err.retryable is False
    assert tool_err.code == "tool_error"

    val_err = ToolValidationError("invalid schema", tool_name="calc_math")
    assert val_err.tool_name == "calc_math"
    assert val_err.retryable is False
    assert val_err.code == "tool_validation_error"

    policy_err = PolicyViolationError("path escapes workspace")
    assert policy_err.code == "policy_violation"
    assert policy_err.retryable is False

    budget_err = BudgetExceededError("max steps reached", limit_type="steps")
    assert budget_err.limit_type == "steps"
    assert budget_err.code == "budget_exceeded"
    assert budget_err.retryable is False

    ckpt_err = CheckpointError("checkpoint not found")
    assert ckpt_err.code == "checkpoint_error"
    assert ckpt_err.retryable is False

    mcp_err = MCPError("method not found", rpc_code=-32601)
    assert mcp_err.rpc_code == -32601
    assert mcp_err.code == "mcp_error"
    assert mcp_err.retryable is False
