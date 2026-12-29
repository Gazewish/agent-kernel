"""Tests for heuristic token estimator and model cost calculator."""

from __future__ import annotations

import pytest

from agent_kernel.protocol.messages import Message, ToolCall, Usage
from agent_kernel.protocol.tokens import (
    DEFAULT_PRICING,
    CostCalculator,
    ModelPricing,
    estimate_messages_tokens,
    estimate_text_tokens,
)


def test_estimate_text_tokens_ascii_cjk_and_monotonic() -> None:
    assert estimate_text_tokens("") == 0

    short_en = estimate_text_tokens("hello")
    long_en = estimate_text_tokens("hello world from agent kernel runtime")
    assert 0 < short_en < long_en

    short_zh = estimate_text_tokens("你好")
    long_zh = estimate_text_tokens("你好，欢迎使用轻量级智能体运行时内核")
    assert 0 < short_zh < long_zh

    mixed = estimate_text_tokens("Agent 内核 supports 中文 and English tokens.")
    assert mixed > short_en
    assert mixed > short_zh


def test_estimate_messages_tokens_monotonic_and_counts_tool_calls() -> None:
    assert estimate_messages_tokens([]) == 0

    m1 = [Message.user("Hello")]
    m2 = [Message.user("Hello"), Message.assistant("Hi there, how can I help?")]
    m3 = [
        *m2,
        Message.assistant(
            text="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="read_file",
                    arguments={"path": "src/agent_kernel/protocol/tokens.py"},
                )
            ],
        ),
    ]

    t1 = estimate_messages_tokens(m1)
    t2 = estimate_messages_tokens(m2)
    t3 = estimate_messages_tokens(m3)
    assert 0 < t1 < t2 < t3


def test_cost_calculator_default_custom_and_unknown_models() -> None:
    calc = CostCalculator()
    usage = Usage(1_000_000, 1_000_000, 2_000_000)
    expected = (
        DEFAULT_PRICING["gpt-4o-mini"].input_per_1m
        + DEFAULT_PRICING["gpt-4o-mini"].output_per_1m
    )
    assert calc.estimate_cost("gpt-4o-mini", usage) == pytest.approx(expected)
    assert calc.estimate_cost("unknown-custom-model", usage) == 0.0
    assert calc.estimate_cost("mock-model", usage) == 0.0

    custom_calc = CostCalculator(
        pricing={"custom-llm": ModelPricing(input_per_1m=1.25, output_per_1m=3.75)}
    )
    assert custom_calc.estimate_cost("custom-llm", Usage(500_000, 200_000, 700_000)) == pytest.approx(
        0.5 * 1.25 + 0.2 * 3.75
    )
    assert custom_calc.estimate_cost("gpt-4o-mini", usage) == 0.0
