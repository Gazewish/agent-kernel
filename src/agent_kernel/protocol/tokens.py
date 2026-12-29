"""Heuristic token estimation and USD model cost calculation."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_kernel.protocol.messages import Message, Usage


class ModelPricing(BaseModel):
    """Per-million-token pricing table entry in USD."""

    model_config = ConfigDict(frozen=True)

    input_per_1m: float = Field(ge=0.0)
    output_per_1m: float = Field(ge=0.0)

    def __init__(
        self,
        input_per_1m: float,
        output_per_1m: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            input_per_1m=input_per_1m,
            output_per_1m=output_per_1m,
            **kwargs,
        )


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
    "deepseek-chat": ModelPricing(input_per_1m=0.27, output_per_1m=1.10),
    "deepseek-reasoner": ModelPricing(input_per_1m=0.55, output_per_1m=2.19),
    "mock-model": ModelPricing(input_per_1m=0.0, output_per_1m=0.0),
}


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_tokens(text: str) -> int:
    """Estimate token count for ASCII, CJK, or mixed text without external tokenizers."""
    if not text:
        return 0

    cjk_count = 0
    other_count = 0
    for ch in text:
        if _is_cjk_char(ch):
            cjk_count += 1
        else:
            other_count += 1

    # BPE tokenizers typically map ~4 ASCII chars to 1 token and ~1 CJK char to ~1.5 tokens.
    estimated = cjk_count * 1.5 + other_count * 0.25
    return max(1, math.ceil(estimated))


def estimate_messages_tokens(messages: Sequence[Message]) -> int:
    """Estimate total prompt tokens across a sequence of conversation messages."""
    if not messages:
        return 0

    total = 2  # Conversation reply priming overhead.
    for msg in messages:
        total += 4  # Role and message framing overhead.
        total += estimate_text_tokens(msg.content)
        if msg.name:
            total += estimate_text_tokens(msg.name)
        if msg.tool_call_id:
            total += estimate_text_tokens(msg.tool_call_id)
        for call in msg.tool_calls:
            total += 4
            total += estimate_text_tokens(call.name)
            total += estimate_text_tokens(json.dumps(call.arguments, ensure_ascii=False))
    return total


class CostCalculator:
    """Calculates approximate USD costs from model name and token usage."""

    def __init__(self, pricing: dict[str, ModelPricing] | None = None) -> None:
        self._pricing: dict[str, ModelPricing] = (
            dict(DEFAULT_PRICING) if pricing is None else dict(pricing)
        )

    def get_pricing(self, model: str) -> ModelPricing | None:
        """Look up pricing metadata for a model, returning None when unknown."""
        return self._pricing.get(model)

    def estimate_cost(self, model: str, usage: Usage) -> float:
        """Estimate USD cost for the given model and Usage, returning 0.0 if unknown."""
        pricing = self.get_pricing(model)
        if pricing is None:
            return 0.0
        input_cost = (usage.prompt_tokens / 1_000_000.0) * pricing.input_per_1m
        output_cost = (usage.completion_tokens / 1_000_000.0) * pricing.output_per_1m
        return round(input_cost + output_cost, 10)
