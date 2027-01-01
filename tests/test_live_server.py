"""Real Apple Silicon end-to-end HTTP live server tests on cached Qwen3-0.6B (zero downloads).

Covers:
1. Full sg-infer stack wiring: auto-optimized decoder, RollbackKVCache & RollbackRotatingKVCache
   prefix cache compatibility, SpeculativeOrchestrator (SuffixPromptDrafter), llguidance
   ToolGrammarCompiler, and BatchScheduler.
2. Multi-turn real-model prefix KV cache reuse over live HTTP `/v1/chat/completions`, verifying
   >75% prefix hit rate on Turn 2+ and warm TTFT speedup over cold Turn 1.
3. Real-model streaming SSE `/v1/chat/completions` and `/v1/messages` with `tools`, verifying
   `llguidance` jump-forward tool calls, `01-calls` schema validity, and `SpeculativeToolPrefetcher`.
4. Concurrent continuous batching (`C=1, 2, 4` simultaneous HTTP requests via `ThreadPoolExecutor`),
   verifying clean completion, zero Metal crashes/race conditions, and aggregate tok/s scaling.
5. Real `run_live_model_agent_benchmark` 5-turn agentic coding + `C=1, 2, 4` benchmark smoke test.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx
import pytest
import uvicorn
from mlx_lm.models.muse_glimmer import Model as StockMuseGlimmer
from mlx_lm.models.muse_glimmer import ModelArgs as MuseGlimmerArgs

from sg_infer.config import resolve_local_model
from sg_infer.engine.cache.rollback_cache import (
    RollbackKVCache,
    RollbackRotatingKVCache,
    make_rollback_cache,
)
from sg_infer.engine.grammar.evaluator import validate_tool_call_schema
from sg_infer.engine.models.generic_fast import FusedQKVAttention, FusedSwiGLUMLP
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.speculative.orchestrator import SpeculativeOrchestrator
from sg_infer.harness.hermes_smoke import (
    DEFAULT_HERMES_SYSTEM_PROMPT,
    DEFAULT_HERMES_TOOLS,
    run_live_model_agent_benchmark,
)
from sg_infer.server.app import (
    MLXLocalBackend,
    _extract_prompt_kv_blocks,
    _restore_prompt_cache_from_blocks,
    create_app,
)
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult

QWEN_06B_PATH = resolve_local_model("Qwen/Qwen3-0.6B")
REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = (REPO_ROOT / "pyproject.toml").resolve()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_qwen_server() -> Iterator[tuple[MLXLocalBackend, str]]:
    """Load cached Qwen3-0.6B once and serve over real loopback Uvicorn HTTP."""
    if QWEN_06B_PATH is None:
        pytest.skip("Local cached Qwen/Qwen3-0.6B not found (zero-download guard).")

    backend = MLXLocalBackend(
        model_path=str(QWEN_06B_PATH),
        prefix_cache=RadixPrefixCache(
            block_size=256,
            max_ram_bytes=2 * 1024**3,
            cold_dir=None,
            max_ssd_bytes=0,
        ),
        prefetcher=SpeculativeToolPrefetcher(root_dir=REPO_ROOT),
        max_batch_size=4,
    )
    app = create_app(backend=backend)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    uv_cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
    )
    server = uvicorn.Server(uv_cfg)
    thread = threading.Thread(target=server.run, name="sg-test-live-uvicorn", daemon=True)
    thread.start()

    try:
        deadline = time.perf_counter() + 20.0
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            while time.perf_counter() < deadline:
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.05)
            else:
                raise TimeoutError("Live test Uvicorn server did not become ready")

            # Warm up single + 2-way batch Metal shaders, then clear prefix cache so tests start cold
            warm = client.post(
                "/v1/chat/completions",
                json={
                    "model": backend.model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                    "temperature": 0.0,
                },
            )
            warm.raise_for_status()

        warm_bar = threading.Barrier(2)

        def _warm_batch(i: int) -> None:
            with httpx.Client(base_url=base_url, timeout=30.0) as wc:
                warm_bar.wait()
                r = wc.post(
                    "/v1/chat/completions",
                    json={
                        "model": backend.model_id,
                        "messages": [{"role": "user", "content": f"ok {i}"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                    },
                )
                r.raise_for_status()

        with ThreadPoolExecutor(max_workers=2) as wp:
            for f in [wp.submit(_warm_batch, i) for i in range(2)]:
                f.result()
        backend.prefix_cache.clear()
        yield backend, base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        backend.close()
        backend.model = None
        import gc

        import mlx.core as mx

        gc.collect()
        mx.clear_cache()


def _stream_openai_with_ttft(
    client: httpx.Client, payload: dict[str, Any]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_tok_ts: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    usage: dict[str, Any] = {}

    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[len("data:") :].strip()
            if raw == "[DONE]":
                break
            data = json.loads(raw)
            if data.get("usage"):
                usage = data["usage"]
            choices = data.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            got_tok = False
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
                got_tok = True
            if delta.get("content"):
                content_parts.append(delta["content"])
                got_tok = True
            for tc in delta.get("tool_calls") or []:
                got_tok = True
                idx = int(tc.get("index", 0))
                slot = tc_acc.setdefault(
                    idx,
                    {
                        "id": tc.get("id", f"call_{idx}"),
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if got_tok and first_tok_ts is None:
                first_tok_ts = time.perf_counter()

    t1 = time.perf_counter()
    if first_tok_ts is None:
        first_tok_ts = t1
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tc_acc[i] for i in sorted(tc_acc)],
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_ms": (first_tok_ts - t0) * 1000.0,
        "total_ms": (t1 - t0) * 1000.0,
    }


def test_live_backend_stack_wiring_and_rotating_cache_restore(
    live_qwen_server: tuple[MLXLocalBackend, str],
) -> None:
    """Verify full sg-infer stack wiring on Qwen3-0.6B + RollbackRotatingKVCache prefix restore."""
    backend, base_url = live_qwen_server
    assert backend.model_optimized is True
    assert backend.tool_dialect == "json"
    assert isinstance(backend.speculative_decoder, SpeculativeOrchestrator)
    assert backend.grammar_compiler is not None

    # Confirm generic fast fusion was applied to Qwen3-0.6B layers
    layer0 = backend.model.layers[0]
    assert isinstance(layer0.self_attn, FusedQKVAttention)
    assert isinstance(layer0.mlp, FusedSwiGLUMLP)

    # Confirm default prompt cache uses RollbackKVCache
    caches = backend._make_prompt_cache()
    assert len(caches) == len(backend.model.layers)
    assert isinstance(caches[0], RollbackKVCache)

    # Verify /v1/models and /v1/telemetry advertise full live engine state
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        models = client.get("/v1/models").json()
        assert models["data"][0]["optimized"] is True
        assert models["data"][0]["kv_cache_mode"] == "rollback"
        assert models["data"][0]["tool_dialect"] == "json"

        tel = client.get("/v1/telemetry").json()
        assert tel["engine"]["model_optimized"] is True
        assert tel["engine"]["speculative_enabled"] is True
        assert tel["engine"]["grammar_enabled"] is True
        assert "batch_scheduler" in tel

    # Verify RollbackRotatingKVCache + RollbackKVCache heterogeneous MuseGlimmer prefix restore!
    mg_args = MuseGlimmerArgs(
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        sliding_window=64,
    )
    mx.random.seed(42)
    fast_mg = optimize_muse_glimmer(StockMuseGlimmer(mg_args), use_dual_path=False)
    mx.eval(fast_mg.parameters())

    prompt = [int((i * 13 + 5) % 250) for i in range(48)]
    ref_cache = make_rollback_cache(fast_mg, mode="rollback", max_spec_tokens=16)
    assert isinstance(ref_cache[0], RollbackRotatingKVCache)
    ref_logits = fast_mg(mx.array([prompt], dtype=mx.int32), cache=ref_cache)
    mx.eval(ref_logits)

    # Extract 2 full blocks (32 tokens) and restore into fresh heterogeneous rollback cache
    blocks = _extract_prompt_kv_blocks(ref_cache, num_tokens=len(prompt), block_size=16)
    assert len(blocks) == 3  # 48 // 16 == 3 full blocks
    restored = _restore_prompt_cache_from_blocks(
        blocks[:2],
        cache_factory=lambda: make_rollback_cache(fast_mg, mode="rollback", max_spec_tokens=16),
        block_size=16,
    )
    assert isinstance(restored[0], RollbackRotatingKVCache)
    assert restored[0].offset == 32
    assert restored[0].is_trimmable() is True
    suffix_logits = fast_mg(mx.array([prompt[32:]], dtype=mx.int32), cache=restored)
    mx.eval(suffix_logits)
    assert int(mx.argmax(suffix_logits[0, -1]).item()) == int(mx.argmax(ref_logits[0, -1]).item())


def test_multi_turn_prefix_kv_cache_reuse_and_warm_ttft_speedup(
    live_qwen_server: tuple[MLXLocalBackend, str],
) -> None:
    """Verify >75% RadixPrefixCache hit rate and warm TTFT speedup over live HTTP."""
    backend, base_url = live_qwen_server
    backend.prefix_cache.clear()

    long_sys = (
        DEFAULT_HERMES_SYSTEM_PROMPT
        + "\n\nContext documentation:\n"
        + ("Apple M5 Pro unified memory enables zero-copy Metal GPU and NAX matrix execution. " * 25)
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "State in one short sentence what unified memory avoids."},
    ]

    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        t1 = _stream_openai_with_ttft(
            client,
            {
                "model": backend.model_id,
                "messages": messages,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
            },
        )
        p1 = int(t1["usage"]["prompt_tokens"])
        c1 = int(t1["usage"]["prompt_tokens_details"]["cached_tokens"])
        assert p1 > 1000
        assert c1 == 0

        messages.append({"role": "assistant", "content": t1["content"] or "It avoids PCIe copies."})
        messages.append({"role": "user", "content": "Now state one benefit of KV prefix caching."})

        t2 = _stream_openai_with_ttft(
            client,
            {
                "model": backend.model_id,
                "messages": messages,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
            },
        )
        p2 = int(t2["usage"]["prompt_tokens"])
        c2 = int(t2["usage"]["prompt_tokens_details"]["cached_tokens"])
        hit2 = c2 / p2

        messages.append({"role": "assistant", "content": t2["content"] or "It skips prompt prefill."})
        messages.append({"role": "user", "content": "Summarize both benefits in 10 words."})

        t3 = _stream_openai_with_ttft(
            client,
            {
                "model": backend.model_id,
                "messages": messages,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
            },
        )
        p3 = int(t3["usage"]["prompt_tokens"])
        c3 = int(t3["usage"]["prompt_tokens_details"]["cached_tokens"])
        hit3 = c3 / p3

    print(
        f"\n[LIVE PREFIX CACHE] Turn1 cold TTFT={t1['ttft_ms']:.1f}ms (p={p1}, cached={c1}) | "
        f"Turn2 warm TTFT={t2['ttft_ms']:.1f}ms (hit={hit2*100:.1f}%) | "
        f"Turn3 warm TTFT={t3['ttft_ms']:.1f}ms (hit={hit3*100:.1f}%)"
    )
    assert hit2 > 0.75, f"Expected Turn 2 prefix hit rate >75%, got {hit2:.3f}"
    assert hit3 > 0.75, f"Expected Turn 3 prefix hit rate >75%, got {hit3:.3f}"
    warm_avg_ttft = (t2["ttft_ms"] + t3["ttft_ms"]) / 2.0
    assert warm_avg_ttft < t1["ttft_ms"], (
        f"Expected warm TTFT ({warm_avg_ttft:.1f}ms) < cold Turn 1 TTFT ({t1['ttft_ms']:.1f}ms)"
    )


def test_streaming_openai_and_anthropic_tools_jump_forward_and_prefetcher(
    live_qwen_server: tuple[MLXLocalBackend, str],
) -> None:
    """Verify real-model SSE tool calling on /v1/chat/completions & /v1/messages with llguidance jump-forward & prefetcher."""
    backend, base_url = live_qwen_server

    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        tel_before = client.get("/v1/telemetry").json()
        jf_before = int(tel_before.get("total_jump_forward_tokens", 0))
        pf_before = int(tel_before["tool_prefetch"]["dispatched"])

        # 1. OpenAI SSE streaming /v1/chat/completions with LazyToolGrammarController + JumpForward
        oa_res = _stream_openai_with_ttft(
            client,
            {
                "model": backend.model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a local workspace assistant. Always use tools to inspect files.",
                    },
                    {
                        "role": "user",
                        "content": f"Please call read_file on {PYPROJECT_PATH} right now.",
                    },
                ],
                "tools": DEFAULT_HERMES_TOOLS,
                "max_tokens": 220,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert oa_res["finish_reason"] == "tool_calls"
        assert len(oa_res["tool_calls"]) >= 1
        oa_tc = oa_res["tool_calls"][0]
        oa_args = json.loads(oa_tc["function"]["arguments"])
        ok, errs = validate_tool_call_schema(
            ToolCallResult(
                id=oa_tc["id"],
                name=oa_tc["function"]["name"],
                arguments=oa_args,
                dialect="json",
            ),
            DEFAULT_HERMES_TOOLS,
        )
        assert ok, f"OpenAI streamed tool call failed 01-calls schema check: {errs}"

        # 2. Anthropic SSE streaming /v1/messages with forced tool_choice -> JumpForwardController
        anthropic_tools = [
            {
                "name": "stat_path",
                "description": "Inspect file existence and byte size metadata.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute path to inspect."},
                    },
                    "required": ["path"],
                },
            }
        ]
        events: list[str] = []
        tool_use_name = ""
        partial_json_parts: list[str] = []
        with client.stream(
            "POST",
            "/v1/messages",
            json={
                "model": backend.model_id,
                "system": "Inspect files using stat_path.",
                "messages": [
                    {"role": "user", "content": f"Check size of {PYPROJECT_PATH} using stat_path."}
                ],
                "tools": anthropic_tools,
                "tool_choice": {"type": "tool", "name": "stat_path"},
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            for ln in resp.iter_lines():
                if ln.startswith("event:"):
                    events.append(ln[len("event:") :].strip())
                elif ln.startswith("data:"):
                    payload = json.loads(ln[len("data:") :].strip())
                    if payload.get("type") == "content_block_start":
                        cb = payload.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            tool_use_name = str(cb.get("name", ""))
                    elif payload.get("type") == "content_block_delta":
                        d = payload.get("delta") or {}
                        if d.get("type") == "input_json_delta":
                            partial_json_parts.append(str(d.get("partial_json", "")))

        assert events[0] == "message_start"
        assert events[-1] == "message_stop"
        assert tool_use_name == "stat_path"
        anth_args = json.loads("".join(partial_json_parts))
        assert "path" in anth_args and isinstance(anth_args["path"], str)

        tel_after = client.get("/v1/telemetry").json()
        jf_delta = int(tel_after.get("total_jump_forward_tokens", 0)) - jf_before
        pf_delta = int(tel_after["tool_prefetch"]["dispatched"]) - pf_before
        print(
            f"\n[LIVE TOOLS] OpenAI={oa_tc['function']['name']}({oa_args}) | "
            f"Anthropic={tool_use_name}({anth_args}) | "
            f"jump_forward_tokens+={jf_delta} | prefetch_dispatched+={pf_delta}"
        )
        assert jf_delta > 0, "Expected llguidance JumpForwardController to skip deterministic syntax tokens"
        assert pf_delta >= 2, (
            f"Expected SpeculativeToolPrefetcher to dispatch read-only prefetches (>=2), got {pf_delta}"
        )


def test_concurrent_continuous_batching_c1_c2_c4_scaling(
    live_qwen_server: tuple[MLXLocalBackend, str],
) -> None:
    """Verify C=1, 2, 4 simultaneous HTTP requests achieve real parallel throughput scaling with zero races."""
    backend, base_url = live_qwen_server
    results: dict[int, tuple[float, int, float]] = {}

    for c in (1, 2, 4):
        barrier = threading.Barrier(c)

        def _worker(idx: int, c_val: int = c, b: threading.Barrier = barrier) -> tuple[int, str]:
            with httpx.Client(base_url=base_url, timeout=120.0) as client:
                b.wait()
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": backend.model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"List 3 distinct facts about Apple Silicon Metal GPU item {c_val}-{idx}.",
                            }
                        ],
                        "max_tokens": 48,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                assert r.status_code == 200
                data = r.json()
                toks = int(data["usage"]["completion_tokens"])
                text = (data["choices"][0]["message"].get("content") or "") + (
                    data["choices"][0]["message"].get("reasoning_content") or ""
                )
                return toks, text

        with ThreadPoolExecutor(max_workers=c) as pool:
            t0 = time.perf_counter()
            futs = [pool.submit(_worker, i) for i in range(c)]
            outs = [f.result() for f in futs]
            wall_s = max(time.perf_counter() - t0, 1e-4)

        tot_toks = sum(o[0] for o in outs)
        assert all(o[0] > 0 and len(o[1].strip()) > 0 for o in outs)
        agg_tok_s = tot_toks / wall_s
        results[c] = (agg_tok_s, tot_toks, wall_s)

    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        tel = client.get("/v1/telemetry").json()

    print(
        "\n[LIVE CONCURRENT BATCHING] "
        + " | ".join(
            f"C={c}: {results[c][0]:.1f} agg tok/s ({results[c][1]} toks in {results[c][2]:.2f}s)"
            for c in (1, 2, 4)
        )
        + f" | batch_scheduler={tel['batch_scheduler']}"
    )
    assert tel["batch_scheduler"]["batches_executed"] >= 1
    assert tel["batch_scheduler"]["peak_active_batch_size"] >= 2
    assert results[2][0] > results[1][0], (
        f"Expected C=2 ({results[2][0]:.1f} tok/s) > C=1 ({results[1][0]:.1f} tok/s)"
    )
    assert results[4][0] > results[2][0], (
        f"Expected C=4 ({results[4][0]:.1f} tok/s) > C=2 ({results[2][0]:.1f} tok/s)"
    )


def test_run_live_model_agent_benchmark_end_to_end(
    live_qwen_server: tuple[MLXLocalBackend, str],
) -> None:
    """Smoke-test full 5-turn agentic coding + C=1,2,4 live benchmark harness on Qwen3-0.6B."""
    backend, _ = live_qwen_server
    assert QWEN_06B_PATH is not None

    report = run_live_model_agent_benchmark(
        QWEN_06B_PATH,
        host="127.0.0.1",
        port=0,
        num_turns=5,
        concurrency_levels=(1, 2, 4),
        max_tokens_per_turn=160,
        concurrent_max_tokens=48,
        backend=backend,
    )
    summary = report.to_dict()
    print(
        f"\n[LIVE 5-TURN BENCHMARK] passed={report.passed} | "
        f"cold_ttft={report.cold_turn1_ttft_ms:.1f}ms | "
        f"warm_avg_ttft={report.warm_avg_ttft_ms:.1f}ms ({report.ttft_speedup:.2f}x) | "
        f"warm_prefix_hit={report.warm_avg_prefix_hit_rate*100:.1f}% | "
        f"5turn_wall={report.total_agent_wall_time_s:.2f}s | "
        f"streamed_tools={report.total_streamed_tool_calls} "
        f"(parse={report.tool_parse_valid_rate*100:.0f}%, schema={report.tool_schema_valid_rate*100:.0f}%) | "
        + ", ".join(
            f"C={c.concurrency}:{c.aggregate_tok_s:.1f}tok/s" for c in report.concurrency_results
        )
    )
    assert report.passed, f"Live benchmark failed: {report.failure_reasons}"
    assert len(report.turns) == 5
    assert report.warm_avg_prefix_hit_rate > 0.75
    assert report.warm_avg_ttft_ms < report.cold_turn1_ttft_ms
    assert report.total_streamed_tool_calls >= 1
    assert report.tool_parse_valid_rate == 1.0
    assert report.tool_schema_valid_rate == 1.0
    assert len(report.concurrency_results) == 3
    assert summary["concurrency_results"][2]["aggregate_tok_s"] > summary["concurrency_results"][0]["aggregate_tok_s"]
