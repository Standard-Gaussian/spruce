"""Tests for the 3 Spruce runtime fixes:
1. Non-blocking background process / local server tool (`start_server` + `run_command(..., background=True)`)
   with port readiness check, live http://localhost:<port> + PID return, and clean exit teardown.
2. Action-first system prompt directives (write_file/edit_file over chat dumps, start requested local
   servers yourself, never emit raw Base64 PNG strings).
3. Repeat-ngram streaming loop breaker + slight chat temperature (~0.4) + 8K KV giant past-turn compaction.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sg_infer.harness.bg_process import (
    BackgroundProcessManager,
    infer_port_from_command,
    is_tcp_port_open,
    pick_free_port,
)
from sg_infer.harness.permissions import build_action_preview, classify_tool
from sg_infer.harness.stream_guards import (
    DEFAULT_CHAT_TEMPERATURE,
    RepeatNgramBreaker,
    compact_chat_history,
    estimate_message_tokens,
    trim_repeated_tail,
)
from sg_infer.runtime.daily_chat import (
    DEFAULT_SAFE_SYSTEM_PROMPT,
    DEFAULT_WORKSPACE_SYSTEM_PROMPT,
    TerminalDailySession,
    build_tiered_tool_registry,
)
from sg_infer.runtime.protocols import CompletionResponse, ModelCapabilities
from sg_infer.runtime.unified_assistant import AssistantStackConfig, UnifiedAssistant
from sg_infer.types import ToolCallResult


def test_background_server_starts_serves_http_and_cleans_up_on_close(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>Hello Spruce</h1>", encoding="utf-8")
    port = pick_free_port()
    assert infer_port_from_command(f"python3 -m http.server {port}") == port
    assert infer_port_from_command("python3 -m http.server") == 8000

    mgr = BackgroundProcessManager()
    reg = build_tiered_tool_registry(tmp_path, bg_manager=mgr, output_root=tmp_path / "out")

    assert classify_tool("start_server") == "shell"
    assert classify_tool("stop_server") == "shell"
    assert classify_tool("run_command") == "shell"
    prev = build_action_preview("run_command", {"command": f"python3 -m http.server {port}", "background": True, "port": port})
    assert "background" in prev.summary and f"port={port}" in prev.summary

    # Launch via run_command(..., background=True)
    cmd = f"{sys.executable} -m http.server {port} --bind 127.0.0.1"
    exec_res = reg.execute(
        ToolCallResult(
            id="bg1",
            name="run_command",
            arguments={"command": cmd, "background": True, "port": port, "startup_timeout_s": 10.0},
        )
    )
    assert exec_res.ok is True, exec_res.error
    payload = json.loads(exec_res.output)
    assert payload["ok"] is True
    assert payload["url"] == f"http://localhost:{port}"
    assert isinstance(payload["pid"], int) and payload["pid"] > 0
    assert is_tcp_port_open("127.0.0.1", port) is True

    # Actually fetch HTTP response from the live local server!
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=5) as resp:
        body = resp.read().decode("utf-8")
        assert "Hello Spruce" in body

    pid = payload["pid"]
    stopped = mgr.stop_all()
    assert pid in stopped
    # Confirm process group is truly gone
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
    assert alive is False


def test_start_server_fails_fast_on_immediate_crash(tmp_path: Path) -> None:
    mgr = BackgroundProcessManager()
    res = mgr.start(
        f"{sys.executable} -c 'import sys; sys.stderr.write(\"boom\\n\"); sys.exit(2)'",
        cwd=tmp_path,
        port=pick_free_port(),
        startup_timeout_s=5.0,
    )
    assert res.ok is False
    assert res.ready is False
    assert "boom" in (res.error or "")


def test_system_prompts_enforce_file_tools_live_server_and_no_raw_base64() -> None:
    ws_prompts = [DEFAULT_WORKSPACE_SYSTEM_PROMPT]
    safe_prompts = [DEFAULT_SAFE_SYSTEM_PROMPT]

    for prompt in ws_prompts:
        low = prompt.lower()
        assert "write_file" in prompt and "edit_file" in prompt
        assert "start_server" in prompt and "background=true" in low
        assert "http://localhost:" in prompt
        assert "base64" in low and "<svg>" in low

    for prompt in safe_prompts:
        low = prompt.lower()
        assert "base64" in low and "<svg>" in low


def test_repeat_ngram_breaker_catches_ngram_line_char_and_base64_loops() -> None:
    # 1. Consecutive word n-gram loop
    b1 = RepeatNgramBreaker()
    phrase = "the quick brown fox jumps over the lazy dog "
    tripped = False
    for _ in range(6):
        res = b1.feed(phrase)
        if res.tripped:
            tripped = True
            break
    assert tripped is True
    assert "ngram" in b1.trip_result.reason or "char_cycle" in b1.trip_result.reason
    trimmed = trim_repeated_tail(phrase * 4, b1.trip_result)
    assert len(trimmed) < len(phrase * 4)

    # 2. Raw Base64 PNG spam
    b2 = RepeatNgramBreaker()
    b64_blob = "Here is sprite: data:image/png;base64," + ("iVBORw0KGgoAAAANSUhEUg" * 20)
    r2 = b2.feed(b64_blob)
    assert r2.tripped is True
    assert r2.reason == "raw_base64_image_blob"
    cleaned = trim_repeated_tail(b64_blob, r2)
    assert "iVBORw0KGgo" not in cleaned
    assert "<svg>" in cleaned

    # 3. Clean normal technical prose does NOT false-trigger
    b3 = RepeatNgramBreaker()
    normal = (
        "I created `index.html` and `game.js` with an inline SVG sprite and canvas loop. "
        "Next I started the local HTTP server on port 8000 so you can open http://localhost:8000."
    )
    for idx in range(0, len(normal), 12):
        assert b3.feed(normal[idx : idx + 12]).tripped is False


def test_compact_chat_history_folds_giant_past_turns_for_8k_kv_budget() -> None:
    giant_html = "<div>" + ("pixel_art_row_data_0123456789 " * 1200) + "</div>"
    messages = [
        {"role": "system", "content": "IMMUTABLE BLOCK 0 SYSTEM PROMPT"},
        {"role": "user", "content": "Build a retro platformer game"},
        {"role": "assistant", "content": giant_html},
        {"role": "user", "content": "Make jump higher"},
        {"role": "assistant", "content": "Updated jump velocity in game.js."},
        {"role": "user", "content": "Add sound effects"},
        {"role": "assistant", "content": "Added WebAudio synth jump sound."},
    ]
    compacted = compact_chat_history(messages, max_total_tokens=2200, max_old_turn_chars=1200)
    # Immutable Block 0 system prompt untouched
    assert compacted[0]["content"] == "IMMUTABLE BLOCK 0 SYSTEM PROMPT"
    # Giant past turn folded dramatically
    assert len(compacted[2]["content"]) < 1400
    assert "folded" in compacted[2]["content"]
    # Total stays strictly below target budget (safe for 8K KV!)
    total_tok = sum(6 + estimate_message_tokens(str(m.get("content") or "")) for m in compacted)
    assert total_tok <= 2200


def test_streaming_session_uses_chat_temperature_04_and_breaks_degenerate_stream(tmp_path: Path) -> None:
    seen_reqs: list[Any] = []

    class _LoopingBackend:
        tool_dialect = "json"

        def stream_generate(self, req: Any):
            seen_reqs.append(req)
            yield SimpleNamespace(reasoning_delta="", text_delta="Starting output. ", tool_call_delta=None, usage=None)
            chunk_str = "repeat this degenerate sequence of words again "
            for _ in range(20):
                yield SimpleNamespace(
                    reasoning_delta="",
                    text_delta=chunk_str,
                    tool_call_delta=None,
                    usage={"completion_tokens": 120},
                )

    class _FakeEngine:
        model_id = "maple-26b-mlx"
        backend_name = "sg_metal"
        capabilities = ModelCapabilities(params_b=26.0, supports_native_metal=True, architecture="moe")

        def __init__(self, b: Any) -> None:
            self._b = b

        def _ensure_loaded(self) -> Any:
            return self._b

        def complete(self, messages: Any, **kwargs: Any) -> CompletionResponse:
            return CompletionResponse(content="ok", model=self.model_id)

        def health(self) -> dict[str, Any]:
            return {"ok": True}

        def close(self) -> None:
            return None

    backend = _LoopingBackend()
    engine = _FakeEngine(backend)
    cfg = AssistantStackConfig(
        profile="byo",
        model="maple-26b-mlx",
        engine_backend="sg_metal",
        memory_backend="none",
        workspace_root=str(tmp_path),
        enable_web_tools=False,
    )
    reg = build_tiered_tool_registry(tmp_path, output_root=tmp_path / "out")
    web_asst = UnifiedAssistant(cfg, engine=engine, tool_registry=reg)
    off_asst = UnifiedAssistant(cfg, engine=engine, memory=web_asst.memory, tool_registry=reg)
    sess = TerminalDailySession(
        web_assistant=web_asst,
        offline_assistant=off_asst,
        workspace_root=tmp_path,
    )
    try:
        events = list(sess.stream_chat("Say hello", web_search=False, thinking=False))
        done_ev = [e for e in events if e.get("type") == "done"][-1]
        assert done_ev["loop_broken"] is True
        assert seen_reqs and abs(float(seen_reqs[0].temperature) - DEFAULT_CHAT_TEMPERATURE) < 1e-6
        assert abs(DEFAULT_CHAT_TEMPERATURE - 0.4) < 1e-6
    finally:
        sess.close()
