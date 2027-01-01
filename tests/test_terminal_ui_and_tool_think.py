"""Tests for round-2+ prefilled thinking separation and Standard Gaussian terminal UI."""

from __future__ import annotations

import io
import json

from sg_infer.server.app import MLXLocalBackend, _IncrementalOutputParser
from sg_infer.terminal_ui import (
    INTRO_DURATION_MS,
    TurnRenderer,
    format_tool_summary,
    render_stripe_bar,
)


def test_text_ends_in_thought_detects_prefilled_gemma4_tool_turn() -> None:
    assert MLXLocalBackend._text_ends_in_thought(
        "<|tool_response>response:web_search{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n"
    )
    assert not MLXLocalBackend._text_ends_in_thought("<|turn>model\n")
    assert not MLXLocalBackend._text_ends_in_thought("<|channel>thought\n<channel|>")
    assert MLXLocalBackend._text_ends_in_thought("<|im_start|>assistant\n<think>\n")
    assert not MLXLocalBackend._text_ends_in_thought("<think>done</think>final")


def test_incremental_parser_routes_prefilled_round2_thought_strictly_to_reasoning() -> None:
    parser = _IncrementalOutputParser(initial_in_think=True)
    stream = (
        "The search results provide links to meteoblue.\n"
        "I will fetch the meteoblue page.<channel|>"
        '<|tool_call>call:web_fetch{url:<|"|>https://www.meteoblue.com/spitzingsee<|"|>}<tool_call|>'
    )
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    tool_names: list[str] = []
    for i in range(0, len(stream), 7):
        for ch in parser.feed(stream[i : i + 7]):
            if ch.reasoning_delta:
                reasoning_parts.append(ch.reasoning_delta)
            if ch.text_delta:
                text_parts.append(ch.text_delta)
            if ch.tool_call_delta and ch.tool_call_delta.get("is_start"):
                tool_names.append(ch.tool_call_delta["name"])
    for ch in parser.flush():
        if ch.reasoning_delta:
            reasoning_parts.append(ch.reasoning_delta)
        if ch.text_delta:
            text_parts.append(ch.text_delta)

    assert "meteoblue" in "".join(reasoning_parts)
    assert "".join(text_parts).strip() == ""
    assert tool_names == ["web_fetch"]
    assert parser.completed_tool_calls[0].arguments == {
        "url": "https://www.meteoblue.com/spitzingsee"
    }


def test_turn_renderer_cleanly_separates_multi_round_thinking_tools_and_markdown() -> None:
    buf = io.StringIO()
    r = TurnRenderer(model_label="Maple", stream=buf, animate=False)
    r.on_thinking("Need forecast for Spitzingsee.\nWill search.")
    r.on_tool("web_search", {"query": "weather forecast Spitzingsee tomorrow"})
    r.on_tool_done(ok=True)
    r.on_thinking("Search returned meteoblue. Fetching page.")
    r.on_tool("web_fetch", {"url": "https://www.meteoblue.com/en/weather/spitzingsee"})
    r.on_tool_done(ok=True)
    r.on_text("Tomorrow in Spitzingsee:\n\n*   **Temperature:** High of **1°C**.\n")
    r.on_done({"tok_s": 62.4, "elapsed_s": 6.1, "tools_used": ["web_search", "web_fetch"]})

    out = buf.getvalue()
    assert "thinking" in out
    assert '| Need forecast for Spitzingsee.' in out
    assert '▸ web_search  "weather forecast Spitzingsee tomorrow"' in out
    assert "▸ web_fetch  www.meteoblue.com" in out
    assert "maple > Tomorrow in Spitzingsee:" in out
    assert "  • Temperature: High of 1°C." in out
    assert "62.4 tok/s · 6.1s · web_search, web_fetch" in out
    # Ensure tool call never glues onto thinking or answer text without a newline
    assert "Fetching page.  ▸" not in out


def test_stripe_bar_and_tool_summary() -> None:
    bar_intro = render_stripe_bar(32, 300.0, intro=True)
    bar_done = render_stripe_bar(32, INTRO_DURATION_MS, intro=False, pointer=12.0, strength=0.8)
    assert "\033[0m" in bar_intro
    assert "\033[38;2;" in bar_done
    assert format_tool_summary("web_fetch", {"url": "https://bergfex.com/spitzingsee"}) == "bergfex.com"
    assert json.loads('{"ok": true}')["ok"] is True
