"""OpenAI-compatible asynchronous HTTP LLM provider."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from agent_kernel.protocol.errors import (
    AuthenticationError,
    ProviderError,
    RateLimitError,
)
from agent_kernel.protocol.messages import Message, ToolCall, Usage
from agent_kernel.protocol.provider import LLMProvider, LLMRequest, LLMResponse
from agent_kernel.protocol.retry import RetryPolicy, retry_async
from agent_kernel.protocol.streaming import StreamChunk


class OpenAIClientConfig(BaseModel):
    """Connection configuration for an OpenAI-compatible chat completions endpoint."""

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    default_model: str = "gpt-4o-mini"
    timeout_s: float = Field(default=30.0, gt=0.0)

    @field_validator("base_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must be a non-empty URL")
        return cleaned


class OpenAIProvider(LLMProvider):
    """Async HTTP client targeting OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        config: OpenAIClientConfig,
        retry_policy: RetryPolicy | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._retry_policy = retry_policy or RetryPolicy()
        self._transport = transport
        self._sleep_fn = sleep_fn

    @property
    def config(self) -> OpenAIClientConfig:
        """Return the active client configuration."""
        return self._config

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = self._config.api_key
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _resolve_model(self, request: LLMRequest) -> str:
        if not request.model or request.model == "mock-model":
            return self._config.default_model
        return request.model

    def _build_payload(self, request: LLMRequest, *, stream: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._resolve_model(request),
            "messages": [msg.to_openai_dict() for msg in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if stream:
            payload["stream"] = True
        if request.extra:
            for key, value in request.extra.items():
                if key not in payload:
                    payload[key] = value
        return payload

    def _create_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._config.base_url,
            timeout=self._config.timeout_s,
            transport=self._transport,
        )

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            return response.text.strip() or f"HTTP {response.status_code}"
        if isinstance(data, dict):
            err_obj = data.get("error")
            if isinstance(err_obj, dict) and isinstance(err_obj.get("message"), str):
                return err_obj["message"]
            if isinstance(data.get("message"), str):
                return data["message"]
        return response.text.strip() or f"HTTP {response.status_code}"

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after")
        if raw is None:
            return None
        try:
            parsed = float(raw.strip())
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) and parsed >= 0.0 else None

    def _map_http_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        detail = self._extract_error_detail(response)
        if status in (401, 403):
            return AuthenticationError(detail, status_code=status)
        if status == 429:
            retry_after = self._parse_retry_after(response)
            return RateLimitError(detail, retry_after=retry_after, status_code=429)
        if status >= 500 or status in (408, 409):
            return ProviderError(detail, status_code=status, retryable=True)
        return ProviderError(detail, status_code=status, retryable=False)

    @staticmethod
    def _parse_usage(raw_usage: Any) -> Usage:
        if not isinstance(raw_usage, dict):
            return Usage()
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(raw_usage.get("completion_tokens", 0) or 0)
        total_tokens = raw_usage.get("total_tokens")
        if total_tokens is None:
            return Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=int(total_tokens),
        )

    def _parse_completion_response(
        self,
        data: Any,
        fallback_model: str,
        latency_ms: float,
    ) -> LLMResponse:
        if not isinstance(data, dict):
            raise ProviderError(
                "Malformed OpenAI response: expected JSON object",
                code="malformed_response",
                retryable=False,
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                "Malformed OpenAI response: missing non-empty 'choices' list",
                code="malformed_response",
                retryable=False,
            )

        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise ProviderError(
                "Malformed OpenAI response: missing 'choices[0].message'",
                code="malformed_response",
                retryable=False,
            )

        raw_msg = first["message"]
        content = raw_msg.get("content")
        text_content = content if isinstance(content, str) else ""

        tool_calls: list[ToolCall] = []
        raw_tool_calls = raw_msg.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise ProviderError(
                "Malformed OpenAI response: 'tool_calls' must be a list",
                code="malformed_response",
                retryable=False,
            )

        for idx, raw_tc in enumerate(raw_tool_calls):
            if not isinstance(raw_tc, dict):
                raise ProviderError(
                    "Malformed OpenAI response: invalid tool_call item",
                    code="malformed_response",
                    retryable=False,
                )
            fn_block = raw_tc.get("function") or {}
            if not isinstance(fn_block, dict):
                raise ProviderError(
                    "Malformed OpenAI response: missing tool_call 'function' object",
                    code="malformed_response",
                    retryable=False,
                )
            raw_args = fn_block.get("arguments", "{}")
            if isinstance(raw_args, str):
                stripped = raw_args.strip()
                if not stripped:
                    parsed_args: dict[str, Any] = {}
                else:
                    try:
                        decoded = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"Malformed tool_call JSON arguments: {exc}",
                            code="malformed_response",
                            retryable=False,
                        ) from exc
                    if not isinstance(decoded, dict):
                        raise ProviderError(
                            "Tool call arguments must decode to a JSON object",
                            code="malformed_response",
                            retryable=False,
                        )
                    parsed_args = decoded
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                raise ProviderError(
                    "Malformed tool_call arguments type",
                    code="malformed_response",
                    retryable=False,
                )

            tool_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{idx}"),
                    name=str(fn_block.get("name") or ""),
                    arguments=parsed_args,
                )
            )

        usage = self._parse_usage(data.get("usage"))
        model_name = str(data.get("model") or fallback_model)
        finish_reason = str(first.get("finish_reason") or "stop")
        return LLMResponse(
            message=Message.assistant(text=text_content, tool_calls=tool_calls),
            usage=usage,
            model=model_name,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Send a non-streaming chat completion request with bounded retries."""
        headers = self._build_headers()
        payload = self._build_payload(request, stream=False)
        resolved_model = str(payload["model"])

        async with self._create_client() as client:
            async def _attempt() -> LLMResponse:
                start = time.perf_counter()
                try:
                    response = await client.post(
                        "/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    raise ProviderError(
                        f"Network error calling OpenAI endpoint: {exc}",
                        code="network_error",
                        retryable=True,
                    ) from exc

                latency_ms = (time.perf_counter() - start) * 1000.0
                if response.status_code >= 400:
                    raise self._map_http_error(response)

                try:
                    data = response.json()
                except ValueError as exc:
                    raise ProviderError(
                        f"Malformed JSON in OpenAI response: {exc}",
                        status_code=response.status_code,
                        code="malformed_response",
                        retryable=False,
                    ) from exc

                return self._parse_completion_response(
                    data=data,
                    fallback_model=resolved_model,
                    latency_ms=latency_ms,
                )

            return await retry_async(
                _attempt,
                self._retry_policy,
                sleep_fn=self._sleep_fn,
            )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Fallback single-chunk stream delegating to complete()."""
        response = await self.complete(request)
        tool_deltas = [
            {"index": idx, **call.to_openai_dict()}
            for idx, call in enumerate(response.message.tool_calls)
        ]
        yield StreamChunk(
            delta_text=response.message.content,
            tool_call_deltas=tool_deltas,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )
