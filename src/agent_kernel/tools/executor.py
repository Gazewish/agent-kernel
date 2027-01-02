"""Asynchronous ToolExecutor with concurrency semaphore, timeout, and output truncation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from agent_kernel.protocol.errors import (
    PolicyViolationError,
    ToolError,
    ToolValidationError,
)
from agent_kernel.protocol.messages import ToolCall, ToolResult
from agent_kernel.tools.policy import PermissionPolicy
from agent_kernel.tools.registry import ToolRegistry
from agent_kernel.tools.validation import validate_tool_arguments

TRUNCATION_MARKER = "...[truncated]"


class ToolExecutor:
    """Executes single or batched ToolCalls against a ToolRegistry and PermissionPolicy."""

    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionPolicy | None = None,
        timeout_s: float = 15.0,
        max_output_chars: int = 8000,
        max_concurrency: int = 4,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        self.registry = registry
        self.policy = policy
        self.timeout_s = float(timeout_s)
        self.max_output_chars = int(max_output_chars)
        self.max_concurrency = int(max_concurrency)
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    def _truncate_output(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        marker_len = len(TRUNCATION_MARKER)
        if self.max_output_chars > marker_len:
            keep = self.max_output_chars - marker_len
            return f"{text[:keep]}{TRUNCATION_MARKER}"
        return f"{text[: self.max_output_chars]}{TRUNCATION_MARKER}"

    async def execute_one(self, call: ToolCall) -> ToolResult:
        """Execute a single ToolCall, capturing expected and unexpected errors safely."""
        start = time.perf_counter()
        async with self._semaphore:
            try:
                tool_obj = self.registry.get(call.name)

                if self.policy is not None:
                    if tool_obj.spec.requires_write and self.policy.read_only:
                        raise PolicyViolationError(
                            f"Tool '{call.name}' requires write permission, "
                            "which is blocked in read-only mode"
                        )
                    self.policy.check_tool_approval(call.name, call.arguments)

                validated_args = validate_tool_arguments(tool_obj, call.arguments)
                raw_output = await asyncio.wait_for(
                    tool_obj.run(validated_args),
                    timeout=self.timeout_s,
                )
                content = self._truncate_output(str(raw_output))
                duration_ms = (time.perf_counter() - start) * 1000.0
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=content,
                    is_error=False,
                    duration_ms=duration_ms,
                )
            except PolicyViolationError as exc:
                err_msg = f"PolicyViolationError: {exc.message}"
            except ToolValidationError as exc:
                err_msg = f"ToolValidationError: {exc.message}"
            except ToolError as exc:
                err_msg = f"ToolError: {exc.message}"
            except TimeoutError:
                err_msg = (
                    f"TimeoutError: Tool '{call.name}' timed out after {self.timeout_s}s"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_msg = f"ToolExecutionError ({type(exc).__name__}): {exc}"

            duration_ms = (time.perf_counter() - start) * 1000.0
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=self._truncate_output(err_msg),
                is_error=True,
                duration_ms=duration_ms,
            )

    async def execute_batch(self, calls: Sequence[ToolCall]) -> list[ToolResult]:
        """Execute a batch of ToolCalls concurrently while preserving input call order."""
        if not calls:
            return []
        results = await asyncio.gather(*(self.execute_one(call) for call in calls))
        return list(results)
