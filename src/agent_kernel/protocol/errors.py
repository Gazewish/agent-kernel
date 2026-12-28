"""Structured exception hierarchy for agent-kernel."""

from __future__ import annotations

from typing import Any


class KernelError(Exception):
    """Base exception for all agent-kernel errors."""

    def __init__(
        self,
        message: str,
        code: str = "kernel_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        """Serialize error metadata into a structured dictionary."""
        return {
            "error_type": type(self).__name__,
            "message": self.message,
            "code": self.code,
            "retryable": self.retryable,
        }


class ProviderError(KernelError):
    """Error raised when communicating with an LLM provider."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str = "provider_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["status_code"] = self.status_code
        return payload


class RateLimitError(ProviderError):
    """Retryable error raised when a provider signals HTTP 429 rate limiting."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: float | None = None,
        status_code: int | None = 429,
        code: str = "rate_limit_error",
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
            retryable=retryable,
        )
        self.retry_after = retry_after

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["retry_after"] = self.retry_after
        return payload


class AuthenticationError(ProviderError):
    """Non-retryable error raised on provider authentication or authorization failure."""

    def __init__(
        self,
        message: str = "Authentication failed",
        status_code: int | None = 401,
        code: str = "authentication_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            code=code,
            retryable=retryable,
        )


class ToolError(KernelError):
    """Error raised when executing or resolving a tool."""

    def __init__(
        self,
        message: str,
        tool_name: str | None = None,
        code: str = "tool_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)
        self.tool_name = tool_name


class ToolValidationError(ToolError):
    """Error raised when tool arguments fail schema validation."""

    def __init__(
        self,
        message: str,
        tool_name: str | None = None,
        code: str = "tool_validation_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            tool_name=tool_name,
            code=code,
            retryable=retryable,
        )


class PolicyViolationError(KernelError):
    """Error raised when a tool call violates sandbox or permission policies."""

    def __init__(
        self,
        message: str,
        code: str = "policy_violation",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)


class BudgetExceededError(KernelError):
    """Error raised when an agent run exceeds configured step, token, cost, or time budgets."""

    def __init__(
        self,
        message: str,
        limit_type: str | None = None,
        code: str = "budget_exceeded",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)
        self.limit_type = limit_type


class CheckpointError(KernelError):
    """Error raised when saving, loading, or resuming a runtime checkpoint fails."""

    def __init__(
        self,
        message: str,
        code: str = "checkpoint_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)


class MCPError(KernelError):
    """Error raised during MCP JSON-RPC transport or protocol handling."""

    def __init__(
        self,
        message: str,
        rpc_code: int | None = None,
        code: str = "mcp_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message=message, code=code, retryable=retryable)
        self.rpc_code = rpc_code
