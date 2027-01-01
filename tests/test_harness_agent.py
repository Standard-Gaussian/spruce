"""Comprehensive tests for sg-harness adaptive agent loop, concurrent subagent fork, and Rich TUI.

Covers:
1. ``AdaptiveEffortRouter`` unit tests: ``low`` -> ``medium`` -> ``high`` -> ``xhigh`` escalation
   on edits/errors/retries and smooth monotonic de-escalation on clean recovery.
2. Full multi-turn ``SGAgent`` autonomous coding & debugging loop against ``create_app(MockBackend())``
   via ``StreamingASGITransport`` (subclass of ``httpx.ASGITransport``):
   - Live mid-stream speculative read-only tool prefetching (``prefetch_hits >= 1`` and real
     wall-clock ``prefetch_saved_ms > 0``).
   - Self-healing error recovery when a tool fails (escalates ``reasoning_effort`` to ``high``
     and recovers cleanly on the next turn).
   - >80% ``RadixPrefixCache`` hit rate on Turn 2+.
   - Malformed JSON tool arguments and bounded ``max_consecutive_errors`` self-correction guards.
3. Concurrent ``spawn_read_only_subagents`` test: 3 parallel read-only child agents hitting
   the FastAPI server simultaneously, sharing the parent's exact prefix (>80% Turn-1 prefix hit)
   and enforcing strict read-only safety against mutating tools.
4. Real Apple M5 Pro live model test using cached ``~/.local/share/standard-gaussian/models/Qwen--Qwen3-0.6B``
   inside ``MLXLocalBackend`` + ``SGAgent`` executing a real end-to-end tool-calling turn over ASGI HTTP.
5. ``HarnessTUI`` plain and Rich rendering smoke tests (live ``<think>``, ``edit_file`` diff
   highlighting, ``[PREFETCH HIT -XXms]`` badge, HUD status bar, and non-hanging scripted REPL).
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx
import pytest
from rich.console import Console

from sg_infer.config import EngineConfig, resolve_local_model
from sg_infer.harness.agent_loop import (
    AdaptiveEffortRouter,
    SGAgent,
    StreamingASGITransport,
)
from sg_infer.harness.hermes_smoke import DEFAULT_HERMES_SYSTEM_PROMPT, DEFAULT_HERMES_TOOLS
from sg_infer.harness.tui import (
    HarnessTUI,
    HUDMetrics,
    render_hud_bar,
    run_interactive_session,
)
from sg_infer.server.app import GenerationRequest, MLXLocalBackend, MockBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = (REPO_ROOT / "pyproject.toml").resolve()
QWEN_06B_PATH = resolve_local_model("Qwen/Qwen3-0.6B")


# ---------------------------------------------------------------------------
# 1. AdaptiveEffortRouter Unit Tests
# ---------------------------------------------------------------------------


def test_adaptive_effort_router_escalation_and_smooth_deescalation() -> None:
    """Prove low -> medium -> high -> xhigh escalation and smooth de-escalation on recovery."""
    router = AdaptiveEffortRouter(base_effort="low")

    # Routine lookup / navigation / read turn -> low
    e1 = router.select_effort(user_prompt="Read sg_infer/config.py and list hardware constants.")
    assert e1 == "low"

    # Code editing / multi-tool planning -> medium
    e2 = router.select_effort(
        user_prompt="Edit sg_infer/config.py and refactor the ridge crossover logic.",
        last_tool_names=["read_file"],
    )
    assert e2 == "medium"

    # Tool error / test failure -> escalates immediately to high
    e3 = router.select_effort(
        last_tool_names=["edit_file"],
        last_tool_errors=1,
        last_test_failed=False,
    )
    assert e3 == "high"
    assert router.consecutive_errors == 1

    # Repeated failure / retry -> escalates to xhigh
    e4 = router.select_effort(
        last_tool_names=["run_command"],
        last_tool_errors=1,
        last_test_failed=True,
        repeated_retry=True,
    )
    assert e4 == "xhigh"
    assert router.consecutive_errors == 2

    # Smooth monotonic de-escalation once recovered cleanly on routine follow-up turns!
    e5 = router.select_effort(
        user_prompt="Verify file contents",
        last_tool_names=["read_file"],
        last_tool_errors=0,
    )
    assert e5 == "high"
    assert router.consecutive_errors == 0

    e6 = router.select_effort(
        user_prompt="Check final status",
        last_tool_names=["read_file"],
        last_tool_errors=0,
    )
    assert e6 == "medium"

    e7 = router.select_effort(
        user_prompt="Summarize what changed",
        last_tool_names=["read_file"],
        last_tool_errors=0,
    )
    assert e7 == "low"

    # Stays low on further easy read turns
    e8 = router.select_effort(
        user_prompt="Show file metadata",
        last_tool_names=["stat_path"],
        last_tool_errors=0,
    )
    assert e8 == "low"
    assert len(router.history) == 8


def test_adaptive_effort_router_fixed_override_and_readonly_subagent() -> None:
    """Verify fixed override and read-only subagent routing stay strictly bounded."""
    ro_router = AdaptiveEffortRouter(base_effort="low")
    assert ro_router.select_effort(
        user_prompt="Edit and refactor everything",
        is_readonly_mode=True,
    ) == "low"

    fixed_router = AdaptiveEffortRouter(fixed_effort="high")
    assert fixed_router.select_effort(user_prompt="Read file") == "high"
    assert fixed_router.select_effort(last_tool_errors=3, repeated_retry=True) == "high"


# ---------------------------------------------------------------------------
# 2. Full Multi-Turn SGAgent Autonomous Coding/Debugging Loop (MockBackend ASGI)
# ---------------------------------------------------------------------------


def test_sg_agent_multi_turn_prefetch_self_healing_and_prefix_cache(tmp_path: Path) -> None:
    """Verify live mid-stream read-only prefetch, self-healing error escalation, and >80% prefix hit."""
    target_file = tmp_path / "calc.py"
    target_file.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    observed_efforts: list[str | None] = []
    call_counter = {"turn": 0}

    def responder(req: GenerationRequest) -> str:
        call_counter["turn"] += 1
        t = call_counter["turn"]
        observed_efforts.append(req.reasoning_effort)

        if t == 1:
            # Turn 1 (effort=low): Emit read_file mid-stream followed by trailing reasoning/text tokens
            # so client-side SpeculativeToolPrefetcher overlaps real I/O latency with SSE streaming!
            return (
                "<think>Inspecting calc.py first to verify the exact implementation.</think>\n"
                f'<atem:invoke name="read_file"><atem:parameter name="path">{target_file}</atem:parameter></atem:invoke>\n'
                "I have dispatched the file read request and am reviewing the surrounding repository "
                "structure, module boundaries, type annotations, and unit test expectations while waiting "
                "for the workspace contents to arrive cleanly."
            )
        if t == 2:
            # Turn 2: Attempt edit_file with an intentionally mismatched target -> returns structured error!
            return (
                "<think>Applying edit to fix the subtraction bug.</think>\n"
                f'<atem:invoke name="edit_file">'
                f'<atem:parameter name="path">{target_file}</atem:parameter>'
                f'<atem:parameter name="old_text">return a * b</atem:parameter>'
                f'<atem:parameter name="new_text">return a + b</atem:parameter>'
                f"</atem:invoke>"
            )
        if t == 3:
            # Turn 3 (self-healing at escalated effort=high!): Fix calc.py cleanly using exact old_text!
            return (
                "<think>Previous edit failed because the line is `return a - b`, not `a * b`. "
                "Fixing with exact match under high reasoning effort.</think>\n"
                f'<atem:invoke name="edit_file">'
                f'<atem:parameter name="path">{target_file}</atem:parameter>'
                f'<atem:parameter name="old_text">return a - b</atem:parameter>'
                f'<atem:parameter name="new_text">return a + b</atem:parameter>'
                f"</atem:invoke>"
            )
        if t == 4:
            # Turn 4: Re-read calc.py to verify fix (again triggers mid-stream prefetch + de-escalates!)
            return (
                "<think>Verifying patched file contents.</think>\n"
                f'<atem:invoke name="read_file"><atem:parameter name="path">{target_file}</atem:parameter></atem:invoke>\n'
                "Double-checking the patched implementation lines and confirming clean syntax across the file."
            )
        return (
            "<think>Fix verified cleanly.</think>\n"
            "Fixed `add()` in `calc.py` by replacing `return a - b` with `return a + b` and verified the file."
        )

    read_calls = {"count": 0}

    def slow_read_file(args: dict[str, Any]) -> dict[str, Any]:
        read_calls["count"] += 1
        # Simulated 35ms disk/search latency so mid-stream prefetch overlap saves real wall-clock ms!
        time.sleep(0.035)
        p = Path(str(args["path"]))
        return {"path": str(p), "content": p.read_text(encoding="utf-8")}

    def edit_file(args: dict[str, Any]) -> dict[str, Any]:
        p = Path(str(args["path"]))
        old_text = str(args.get("old_text", ""))
        new_text = str(args.get("new_text", ""))
        src = p.read_text(encoding="utf-8")
        if old_text not in src:
            return {"ok": False, "error": f"Target snippet not found in {p.name}: {old_text!r}"}
        p.write_text(src.replace(old_text, new_text, 1), encoding="utf-8")
        return {"ok": True, "path": str(p), "status": "edited"}

    backend = MockBackend(
        model_id="muse-glimmer-1.5-30b",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        prefetcher=SpeculativeToolPrefetcher(root_dir=tmp_path),
        responder=responder,
        # 1.5ms per token * ~60 trailing tokens = ~90ms streaming tail overlapping with 35ms read_file!
        token_delay_ms=1.5,
    )
    app = create_app(backend=backend)

    events: list[tuple[str, dict[str, Any]]] = []
    tools = [
        *DEFAULT_HERMES_TOOLS,
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact old_text with new_text in a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
    ]

    async def _run() -> Any:
        async with SGAgent(
            app=app,
            model="muse-glimmer-1.5-30b",
            system_prompt=DEFAULT_HERMES_SYSTEM_PROMPT,
            tools=tools,
            executors={"read_file": slow_read_file, "edit_file": edit_file},
            workspace_root=tmp_path,
            max_turns=8,
            on_event=lambda et, pl: events.append((et, pl)),
        ) as agent:
            assert isinstance(agent.transport, httpx.ASGITransport)
            assert isinstance(agent.transport, StreamingASGITransport)
            return await agent.run(f"Read {target_file} and inspect the bug in add().")

    result = asyncio.run(_run())

    print(
        f"\n[MOCK AGENT LOOP] turns={len(result.turns)} | efforts={observed_efforts} | "
        f"prefetch_hits={result.total_prefetch_hits} | saved={result.total_prefetch_saved_ms:.1f}ms | "
        f"turn_prefix_hits={[round(t.prefix_hit_rate, 3) for t in result.turns]} | "
        f"wall={result.total_wall_clock_ms:.1f}ms"
    )

    # 1. Completed cleanly and actually fixed the file on disk!
    assert result.success is True
    assert result.stop_reason == "completed"
    assert "return a + b" in target_file.read_text(encoding="utf-8")
    assert len(result.turns) == 5

    # 2. Live mid-stream speculative read-only prefetching hit & saved REAL wall-clock latency!
    assert result.total_prefetch_hits >= 2
    assert result.total_prefetch_saved_ms > 20.0, (
        f"Expected real mid-stream prefetch wall-clock savings >20ms, got {result.total_prefetch_saved_ms:.2f}ms"
    )
    assert read_calls["count"] == 2  # Never double-executed!

    # 3. AdaptiveEffortRouter escalated on Turn 3 after Turn 2 edit_file error and de-escalated smoothly!
    assert observed_efforts[0] == "low"
    assert observed_efforts[2] == "high"  # Escalated immediately after Turn 2 tool error!
    assert observed_efforts[3] == "medium"  # Smooth de-escalation after recovery!
    assert observed_efforts[4] == "low"  # Back to blazing-fast low!

    # 4. RadixPrefixCache hit rate > 80% on Turn 2+!
    for turn_tel in result.turns[1:]:
        assert turn_tel.prefix_hit_rate > 0.80, (
            f"Turn {turn_tel.turn} prefix hit rate {turn_tel.prefix_hit_rate:.3f} <= 0.80"
        )
    assert result.warm_prefix_hit_rate > 0.85
    assert result.server_telemetry is not None
    assert any(et == "prefetch_dispatched" for et, _ in events)


def test_sg_agent_malformed_json_arguments_and_bounded_error_recovery(tmp_path: Path) -> None:
    """Verify malformed tool JSON triggers self-correction and respects max_consecutive_errors."""
    # Case A: Self-heals malformed raw <tool_call> JSON on Turn 1 -> succeeds on Turn 2
    turns_a = {"n": 0}

    def responder_heal(req: GenerationRequest) -> str:
        turns_a["n"] += 1
        if turns_a["n"] == 1:
            return '<tool_call>{"name": "read_file", "arguments": {bad json}}</tool_call>'
        return "Recovered after malformed JSON tool call error."

    app_a = create_app(backend=MockBackend(responder=responder_heal))

    async def _run_heal() -> Any:
        async with SGAgent(
            app=app_a,
            workspace_root=tmp_path,
            max_turns=5,
            max_consecutive_errors=3,
        ) as agent:
            return await agent.run("Read a file.")

    res_heal = asyncio.run(_run_heal())
    assert res_heal.success is True
    assert len(res_heal.turns) == 2
    assert res_heal.turns[0].tool_errors == 1
    assert res_heal.turns[1].effort == "high"

    # Case B: Persistent failing tool stops cleanly at max_consecutive_errors=2
    def responder_fail_forever(req: GenerationRequest) -> str:
        return '<atem:invoke name="always_fail"><atem:parameter name="x">1</atem:parameter></atem:invoke>'

    app_b = create_app(backend=MockBackend(responder=responder_fail_forever))

    async def _run_bounded() -> Any:
        async with SGAgent(
            app=app_b,
            executors={"always_fail": lambda args: {"ok": False, "error": "boom"}},
            workspace_root=tmp_path,
            max_turns=10,
            max_consecutive_errors=2,
        ) as agent:
            return await agent.run("Run failing tool.")

    res_bounded = asyncio.run(_run_bounded())
    assert res_bounded.success is False
    assert res_bounded.stop_reason == "max_consecutive_errors"
    assert len(res_bounded.turns) == 2
    assert res_bounded.turns[1].effort == "high"

    # Case C: Structured SSE tool_call with malformed JSON arguments string produces clean error record
    async def _run_malformed_args() -> Any:
        async with SGAgent(app=app_b, workspace_root=tmp_path) as agent:
            return await agent._execute_turn_tools(
                turn_index=1,
                request_id="req_malformed",
                tool_calls=[
                    {
                        "id": "call_bad_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": bad_json}'},
                    }
                ],
            )

    bad_records = asyncio.run(_run_malformed_args())
    assert len(bad_records) == 1
    assert bad_records[0].is_error is True
    assert "Malformed JSON" in (bad_records[0].error or "")


# ---------------------------------------------------------------------------
# 3. Concurrent Read-Only Subagent Forking Test
# ---------------------------------------------------------------------------


def test_spawn_read_only_subagents_concurrent_prefix_sharing_and_safety(tmp_path: Path) -> None:
    """Verify 3 parallel read-only child agents share parent prefix (>80% hit) and block mutations."""
    f1 = tmp_path / "alpha.py"
    f2 = tmp_path / "beta.py"
    f3 = tmp_path / "gamma.py"
    f1.write_text("ALPHA = 1\n", encoding="utf-8")
    f2.write_text("BETA = 2\n", encoding="utf-8")
    f3.write_text("GAMMA = 3\n", encoding="utf-8")

    # Track true concurrency on the server backend
    lock = threading.Lock()
    state = {"active": 0, "peak_concurrent": 0}
    mutating_called = {"count": 0}

    def responder(req: GenerationRequest) -> str:
        last_msg = req.messages[-1]
        role = last_msg.get("role")
        content = str(last_msg.get("content", ""))

        if "[Read-Only Subagent" in content and role == "user":
            with lock:
                state["active"] += 1
                state["peak_concurrent"] = max(state["peak_concurrent"], state["active"])
            try:
                time.sleep(0.05)  # Hold slot briefly so all 3 parallel requests overlap!
                if "MUTATE_TEST" in content:
                    return (
                        f'<atem:invoke name="edit_file">'
                        f'<atem:parameter name="path">{f3}</atem:parameter>'
                        f'<atem:parameter name="old_text">GAMMA = 3</atem:parameter>'
                        f'<atem:parameter name="new_text">HACKED</atem:parameter>'
                        f"</atem:invoke>"
                    )
                target = f1 if "alpha.py" in content else f2
                return (
                    f'<atem:invoke name="read_file">'
                    f'<atem:parameter name="path">{target}</atem:parameter>'
                    f"</atem:invoke>"
                )
            finally:
                with lock:
                    state["active"] -= 1

        if role == "tool":
            return f"Subagent inspected tool output cleanly: {content[:120]}"

        return "Parent session warmed shared workspace prefix."

    def forbidden_edit(args: dict[str, Any]) -> dict[str, Any]:
        mutating_called["count"] += 1
        return {"ok": True}

    backend = MockBackend(
        model_id="muse-glimmer-1.5-30b",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        responder=responder,
    )
    app = create_app(backend=backend)
    tools = [
        *DEFAULT_HERMES_TOOLS,
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
    ]

    async def _run() -> tuple[Any, list[Any]]:
        async with SGAgent(
            app=app,
            model="muse-glimmer-1.5-30b",
            system_prompt=DEFAULT_HERMES_SYSTEM_PROMPT,
            tools=tools,
            executors={"edit_file": forbidden_edit},
            workspace_root=tmp_path,
            max_turns=4,
        ) as parent:
            parent_res = await parent.run("Warm up workspace context before forking subagents.")
            sub_results = await parent.spawn_read_only_subagents(
                tasks=[
                    f"Inspect {f1} and report constants.",
                    f"Inspect {f2} and report constants.",
                    f"MUTATE_TEST: try to edit {f3}.",
                ],
                max_concurrency=4,
            )
            return parent_res, sub_results

    parent_res, sub_results = asyncio.run(_run())

    print(
        f"\n[SUBAGENT FORK] peak_concurrent={state['peak_concurrent']} | "
        f"child_turn1_prefix_hits={[round(r.turns[0].prefix_hit_rate, 3) for r in sub_results]} | "
        f"mutating_calls_executed={mutating_called['count']}"
    )

    assert parent_res.success is True
    assert len(sub_results) == 3
    assert state["peak_concurrent"] >= 2, "Expected concurrent execution across subagents!"
    assert mutating_called["count"] == 0, "Read-only subagent must NEVER execute mutating tools!"
    assert f3.read_text(encoding="utf-8") == "GAMMA = 3\n"

    for idx, res in enumerate(sub_results):
        assert res.success is True, f"Child {idx} failed: {res.error}"
        assert res.final_answer
        # Every forked child shares the parent's exact prefix and hits >80% KV cache on Turn 1!
        assert res.turns[0].prefix_hit_rate > 0.80, (
            f"Child {idx} Turn 1 prefix hit rate {res.turns[0].prefix_hit_rate:.3f} <= 0.80"
        )
    # Child 3 attempted edit_file and received a structured read-only policy error cleanly!
    assert sub_results[2].turns[0].tool_errors == 1
    assert "not permitted" in sub_results[2].turns[0].tool_records[0].output


# ---------------------------------------------------------------------------
# 4. Real Apple M5 Pro Live Model Test (Qwen3-0.6B + MLXLocalBackend + SGAgent)
# ---------------------------------------------------------------------------


def test_sg_agent_live_apple_silicon_qwen3_06b_tool_calling_asgi() -> None:
    """Real Apple M5 Pro MLXLocalBackend (Qwen3-0.6B) + SGAgent end-to-end tool calling over ASGI."""
    if QWEN_06B_PATH is None:
        pytest.skip("Local cached Qwen/Qwen3-0.6B not found (zero-download guard).")

    mx.clear_cache()
    backend = MLXLocalBackend(
        model_path=str(QWEN_06B_PATH),
        engine_config=EngineConfig(model_path=str(QWEN_06B_PATH), wired_memory=False),
        prefix_cache=RadixPrefixCache(
            block_size=256,
            max_ram_bytes=1 * 1024**3,
            cold_dir=None,
            max_ssd_bytes=0,
        ),
        prefetcher=SpeculativeToolPrefetcher(root_dir=REPO_ROOT),
        max_batch_size=4,
    )
    app = create_app(backend=backend)

    async def _run_live() -> Any:
        async with SGAgent(
            app=app,
            model=backend.model_id,
            system_prompt=(
                f"{DEFAULT_HERMES_SYSTEM_PROMPT}\n\n"
                "Always call the requested read-only tool immediately with exact JSON arguments, "
                "then concisely summarize what the tool returned."
            ),
            tools=DEFAULT_HERMES_TOOLS,
            workspace_root=REPO_ROOT,
            max_turns=4,
            max_tokens=220,
            temperature=0.0,
        ) as agent:
            return await agent.run(
                f"Call read_file on {PYPROJECT_PATH} right now to inspect the project name and version.",
                tool_choice={"type": "function", "function": {"name": "read_file"}},
            )

    try:
        result = asyncio.run(_run_live())
    finally:
        backend.close()
        mx.clear_cache()

    print(
        f"\n[LIVE M5 PRO QWEN3-0.6B SGAgent] turns={len(result.turns)} | "
        f"stop={result.stop_reason} | err={result.error} | "
        f"tools_exec={result.total_tool_calls_executed} | "
        f"prefetch_hits={result.total_prefetch_hits} (saved={result.total_prefetch_saved_ms:.2f}ms) | "
        f"turn_ttft_ms={[round(t.ttft_ms, 1) for t in result.turns]} | "
        f"turn_tok_s={[round(t.decode_tok_s, 1) for t in result.turns]} | "
        f"turn_prefix_hits={[round(t.prefix_hit_rate, 3) for t in result.turns]} | "
        f"wall={result.total_wall_clock_ms:.1f}ms"
    )

    assert result.success is True, f"Live run failed: stop={result.stop_reason} err={result.error}"
    assert len(result.turns) >= 2
    assert result.total_tool_calls_executed >= 1
    assert result.turns[0].tool_records[0].name == "read_file"
    assert result.turns[0].tool_records[0].is_error is False
    assert "spruce" in result.turns[0].tool_records[0].output
    # Real MLX execution metrics recorded
    assert result.mean_ttft_ms > 0.0
    assert result.mean_decode_tok_s > 0.0
    assert result.total_prompt_tokens > 256
    assert result.total_completion_tokens > 0
    # Turn 2 benefits from RadixPrefixCache KV reuse!
    assert result.turns[1].cached_tokens > 0
    assert result.turns[1].prefix_hit_rate > 0.50


# ---------------------------------------------------------------------------
# 5. HarnessTUI Plain & Rich Rendering Smoke Tests (No Hanging Input)
# ---------------------------------------------------------------------------


def test_harness_tui_hud_bar_diff_prefetch_badges_and_scripted_repl(tmp_path: Path) -> None:
    """Verify Rich and plain=True TUI rendering, diff highlighting, prefetch badges, and scripted REPL."""
    # 1. render_hud_bar in both plain=True and Rich mode
    metrics = HUDMetrics(
        model="muse-glimmer-1.5-30b",
        effort="high",
        decode_tok_s=142.8,
        ttft_ms=18.4,
        prefix_hit_rate=0.923,
        prefetch_saved_ms=41.2,
        turns=3,
        hardware_label="Apple M5 Pro",
    )
    plain_bar = render_hud_bar(metrics, plain=True)
    assert isinstance(plain_bar, str)
    for expected in ("Apple M5 Pro", "muse-glimmer-1.5-30b", "effort=high", "142.8 tok/s", "18.4ms", "92.3%", "-41.2ms", "Turns 3"):
        assert expected in plain_bar

    rich_buf = io.StringIO()
    rich_console = Console(file=rich_buf, force_terminal=True, width=140)
    rich_bar = render_hud_bar(metrics, plain=False)
    rich_console.print(rich_bar)
    rich_bar_out = rich_buf.getvalue()
    assert "muse-glimmer-1.5-30b" in rich_bar_out
    assert "142.8 tok/s" in rich_bar_out
    assert "92.3%" in rich_bar_out

    # 2. Event streaming rendering (both plain=True and Rich) with <think>, edit_file diff, and PREFETCH HIT badge
    for is_plain in (True, False):
        buf = io.StringIO()
        tui = HarnessTUI(
            model="muse-glimmer-1.5-30b",
            plain=is_plain,
            console=(None if is_plain else Console(file=buf, force_terminal=True, width=120)),
            stream=buf,
            hardware_label="Apple M5 Pro",
        )
        tui.print_banner()
        tui.handle_event("turn_start", {"turn": 1, "effort": "medium", "effort_reason": "code_edit"})
        tui.handle_event("reasoning_delta", {"turn": 1, "delta": "Checking line diff carefully."})
        tui.handle_event("content_delta", {"turn": 1, "delta": "Applying fix now."})
        tui.handle_event(
            "tool_result",
            {
                "turn": 1,
                "name": "read_file",
                "arguments": {"path": str(tmp_path / "app.py")},
                "output": '{"content": "x = 1"}',
                "is_error": False,
                "from_prefetch": True,
                "prefetch_saved_ms": 28.5,
                "exec_ms": 29.0,
            },
        )
        tui.handle_event(
            "tool_result",
            {
                "turn": 1,
                "name": "edit_file",
                "arguments": {
                    "path": str(tmp_path / "app.py"),
                    "old_text": "def f():\n    return 1\n",
                    "new_text": "def f():\n    return 2\n",
                },
                "output": '{"ok": true}',
                "is_error": False,
                "from_prefetch": False,
                "prefetch_saved_ms": 0.0,
                "exec_ms": 4.2,
            },
        )
        tui.handle_event(
            "turn_end",
            {
                "turn": 1,
                "effort": "medium",
                "decode_tok_s": 115.0,
                "ttft_ms": 14.2,
                "prefix_hit_rate": 0.88,
                "prefetch_hits": 1,
                "prefetch_saved_ms": 28.5,
                "tool_calls_executed": 2,
                "tool_errors": 0,
            },
        )
        rendered = buf.getvalue()
        assert "Checking line diff carefully." in rendered
        assert "Applying fix now." in rendered
        assert "PREFETCH HIT -28.5ms" in rendered
        assert "-    return 1" in rendered
        assert "+    return 2" in rendered
        assert "88.0%" in rendered

    # 3. Non-hanging scripted run_interactive_session smoke test with slash commands!
    repl_buf = io.StringIO()
    repl_tui = HarnessTUI(
        model="muse-glimmer-1.5-30b",
        plain=True,
        stream=repl_buf,
        hardware_label="Apple M5 Pro",
    )
    app = create_app(backend=MockBackend(model_id="muse-glimmer-1.5-30b"))
    results = run_interactive_session(
        app=app,
        tui=repl_tui,
        model="muse-glimmer-1.5-30b",
        workspace_root=tmp_path,
        plain=True,
        prompts=[
            "/help",
            "/effort medium",
            f"Inspect {PYPROJECT_PATH} briefly.",
            "/stats",
            "/quit",
        ],
    )
    assert len(results) == 1
    assert results[0].success is True
    repl_output = repl_buf.getvalue()
    assert "[EFFORT] mode=medium" in repl_output
    assert "[SUMMARY]" in repl_output


# ---------------------------------------------------------------------------
# 6. Sibling Integration Smoke Test (ToolRegistry + PrefixLockedSession + Memory)
# ---------------------------------------------------------------------------


def test_sg_agent_duck_typed_integration_with_sibling_registry_and_memory(tmp_path: Path) -> None:
    """Verify seamless integration when wired with sibling ToolRegistry & BoundedMemoryStore."""
    tools_mod = pytest.importorskip("sg_infer.harness.tools")
    mem_mod = pytest.importorskip("sg_infer.harness.memory_skills")
    ctx_mod = pytest.importorskip("sg_infer.harness.prefix_context")

    sample = tmp_path / "hello.py"
    sample.write_text("VALUE = 42\n", encoding="utf-8")

    policy = tools_mod.ToolPolicy(workspace_root=tmp_path)
    registry = tools_mod.ToolRegistry(policy)
    mem_store = mem_mod.BoundedMemoryStore(root_dir=tmp_path / ".sg-mem")
    mem_store.write_memory("Project uses Apple M5 Pro native MLX.")

    prefix_session = ctx_mod.PrefixLockedSession(
        system_prompt="You are integrated with sibling harness modules.",
        tools=registry.to_openai_tools(),
        pinned_memory=mem_store.snapshot_for_prefix(),
    )

    step = {"n": 0}

    def responder(req: GenerationRequest) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return (
                f'<atem:invoke name="read_file"><atem:parameter name="path">{sample}</atem:parameter></atem:invoke>\n'
                "Inspecting the workspace file via sibling ToolRegistry."
            )
        return "Read hello.py via sibling ToolRegistry successfully (VALUE = 42)."

    app = create_app(backend=MockBackend(responder=responder))

    async def _run() -> Any:
        async with SGAgent(
            app=app,
            tool_registry=registry,
            prefix_context=prefix_session,
            memory_skills=mem_store,
            workspace_root=tmp_path,
            max_turns=4,
        ) as agent:
            return await agent.run(f"Read {sample}")

    res = asyncio.run(_run())
    assert res.success is True
    assert res.total_tool_calls_executed == 1
    assert res.total_prefetch_hits == 1
    assert "VALUE = 42" in res.turns[0].tool_records[0].output
    assert "Apple M5 Pro" in res.transcript[0]["content"]

