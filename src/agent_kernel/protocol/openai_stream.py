"""True SSE streaming provider extending OpenAIProvider."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agent_kernel.protocol.errors import ProviderError
from agent_kernel.protocol.openai_client import OpenAIProvider
from agent_kernel.protocol.provider import LLMRequest
from agent_kernel.protocol.retry import retry_async
from agent_kernel.protocol.streaming import SSELineDecoder, StreamChunk


class OpenAIStreamingProvider(OpenAIProvider):
    """OpenAI-compatible provider with true incremental SSE chunk streaming."""

    def _parse_sse_payload(self, payload: str) -> StreamChunk | None:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Malformed SSE JSON chunk: {exc}",
                code="malformed_stream_chunk",
                retryable=False,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                "Malformed SSE chunk: expected JSON object",
                code="malformed_stream_chunk",
                retryable=False,
            )

        usage = self._parse_usage(data.get("usage")) if data.get("usage") is not None else None
        choices = data.get("choices") or []
        if not isinstance(choices, list):
            raise ProviderError(
                "Malformed SSE chunk: 'choices' must be a list",
                code="malformed_stream_chunk",
                retryable=False,
            )

        if not choices:
            if usage is not None:
                return StreamChunk(usage=usage)
            return None

        first = choices[0]
        if not isinstance(first, dict):
            raise ProviderError(
                "Malformed SSE chunk: 'choices[0]' must be an object",
                code="malformed_stream_chunk",
                retryable=False,
            )

        delta: dict[str, Any] = first.get("delta") or {}
        if not isinstance(delta, dict):
            raise ProviderError(
                "Malformed SSE chunk: 'delta' must be an object",
                code="malformed_stream_chunk",
                retryable=False,
            )

        raw_content = delta.get("content")
        delta_text = raw_content if isinstance(raw_content, str) else ""

        raw_tool_deltas = delta.get("tool_calls") or []
        if not isinstance(raw_tool_deltas, list):
            raise ProviderError(
                "Malformed SSE chunk: 'delta.tool_calls' must be a list",
                code="malformed_stream_chunk",
                retryable=False,
            )
        tool_call_deltas = [item for item in raw_tool_deltas if isinstance(item, dict)]

        finish_reason = first.get("finish_reason")
        resolved_finish = finish_reason if isinstance(finish_reason, str) else None

        return StreamChunk(
            delta_text=delta_text,
            tool_call_deltas=tool_call_deltas,
            finish_reason=resolved_finish,
            usage=usage,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        """Stream incremental text and tool call deltas over Server-Sent Events."""
        headers = self._build_headers()
        payload = self._build_payload(request, stream=True)

        async with self._create_client() as client:
            async def _open_stream() -> httpx.Response:
                http_request = client.build_request(
                    "POST",
                    "/chat/completions",
                    headers=headers,
                    json=payload,
                )
                try:
                    response = await client.send(http_request, stream=True)
                    if response.status_code >= 400:
                        try:
                            await response.aread()
                            err = self._map_http_error(response)
                        finally:
                            await response.aclose()
                        raise err
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    raise ProviderError(
                        f"Network error opening OpenAI stream: {exc}",
                        code="network_error",
                        retryable=True,
                    ) from exc
                return response

            response = await retry_async(
                _open_stream,
                self._retry_policy,
                sleep_fn=self._sleep_fn,
            )

            decoder = SSELineDecoder()
            try:
                async for line in response.aiter_lines():
                    event_data = decoder.feed_line(line)
                    if event_data is not None:
                        chunk = self._parse_sse_payload(event_data)
                        if chunk is not None:
                            yield chunk
                    if decoder.is_done:
                        break

                trailing = decoder.flush()
                if trailing is not None:
                    chunk = self._parse_sse_payload(trailing)
                    if chunk is not None:
                        yield chunk
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise ProviderError(
                    f"Network error reading OpenAI stream: {exc}",
                    code="network_error",
                    retryable=True,
                ) from exc
            finally:
                await response.aclose()
