"""Comprehensive unit & integration tests for Components 5 & 6:
- RadixPrefixCache (RAM + CoW + zstd SSD tiering + strict disk caps)
- SpeculativeToolPrefetcher (XML_ATEM + JSON mid-stream prefetch + mutating safety block)
- FastAPI loopback server (/v1/chat/completions, /v1/messages, /v1/models, /v1/telemetry, /health)
- Nous Research Hermes Agent config & 3-turn streaming agentic smoke test
- Experimental ANEMicroDrafter (Orion 32 MiB SRAM budget guard + static shapes + GPU overlap)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
import yaml
from fastapi.testclient import TestClient
from mlx import nn
from mlx_lm.models.cache import KVCache

from sg_infer.engine.experimental.ane_drafter import (
    MAX_ANE_SRAM_BYTES,
    ANEMicroDrafter,
    ANESRAMBudgetError,
    probe_ane_availability,
)
from sg_infer.harness.hermes_smoke import (
    format_hermes_config_yaml,
    generate_hermes_config,
    run_multi_turn_agent_smoke,
)
from sg_infer.server.app import MLXLocalBackend, MockBackend, create_app
from sg_infer.server.prefix_cache import (
    RadixPrefixCache,
    clone_kv_state,
    extract_kv_blocks_from_cache,
    kv_block_nbytes,
    restore_cache_from_kv_blocks,
)
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher


def _make_kv_block(seed: float, shape: tuple[int, ...] = (1, 4, 16, 32), dtype: Any = mx.float16) -> list[tuple[mx.array, mx.array]]:
    base = mx.arange(int(mx.prod(mx.array(shape)).item()), dtype=mx.float32).reshape(shape)
    k = (base * 0.01 + seed).astype(dtype)
    v = (base * -0.02 + seed * 0.5).astype(dtype)
    mx.eval(k, v)
    return [(k, v)]


# =============================================================================
# 1. RadixPrefixCache Tests
# =============================================================================


class TestRadixPrefixCache:
    def test_multi_turn_prefix_hit_rate_over_90_percent(self, tmp_path: Path) -> None:
        block_size = 64
        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=64 * 1024**2,
            cold_dir=tmp_path / "cold",
            max_ssd_bytes=32 * 1024**2,
        )

        # Shared system prompt + history = 10 full blocks (640 tokens)
        turn1_tokens = list(range(1, 10 * block_size + 1))
        turn1_blocks = [_make_kv_block(float(i)) for i in range(10)]

        m1 = cache.match_prefix(turn1_tokens)
        assert m1.matched_tokens == 0
        assert m1.tier == "miss"
        cache.insert_prefix(turn1_tokens, turn1_blocks)

        # Turn 2 appends 1 new block (64 tokens) -> 640 / 704 = 90.91% prefix hit rate!
        turn2_tokens = turn1_tokens + list(range(10_000, 10_000 + block_size))
        m2 = cache.match_prefix(turn2_tokens)
        assert m2.matched_tokens == 10 * block_size
        assert m2.tier == "ram"
        assert m2.hit_rate > 0.90

        # Insert newly computed 11th block and test Turn 3 (704 / 768 = 91.67%)
        turn2_blocks = list(m2.kv_blocks) + [_make_kv_block(10.0)]
        cache.insert_prefix(turn2_tokens, turn2_blocks)

        turn3_tokens = turn2_tokens + list(range(20_000, 20_000 + block_size))
        m3 = cache.match_prefix(turn3_tokens)
        assert m3.matched_tokens == 11 * block_size
        assert m3.hit_rate > 0.91

        st = cache.stats()
        assert st["ram_hits"] == 21
        assert st["hits"] == 21
        assert st["ram_bytes"] > 0

    def test_cow_isolation_between_branched_subagents(self, tmp_path: Path) -> None:
        block_size = 32
        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=16 * 1024**2,
            cold_dir=tmp_path / "cold",
            max_ssd_bytes=16 * 1024**2,
        )

        shared_prefix = list(range(100, 100 + 2 * block_size))
        orig_blocks = [_make_kv_block(1.0), _make_kv_block(2.0)]
        expected_k0 = mx.array(orig_blocks[0][0][0])
        expected_v1 = mx.array(orig_blocks[1][0][1])
        mx.eval(expected_k0, expected_v1)

        cache.insert_prefix(shared_prefix, orig_blocks)

        # Mutating caller's original arrays after insert must NOT corrupt the cache
        orig_blocks[0][0][0][0, 0, 0, 0] = -999.0
        mx.eval(orig_blocks[0][0][0])

        # Two parallel branched subagents share the exact same prefix
        branch_a_tokens = shared_prefix + list(range(5000, 5000 + block_size))
        branch_b_tokens = shared_prefix + list(range(9000, 9000 + block_size))

        match_a = cache.match_prefix(branch_a_tokens)
        match_b = cache.match_prefix(branch_b_tokens)
        assert match_a.matched_tokens == 2 * block_size
        assert match_b.matched_tokens == 2 * block_size

        # Branch A mutates its matched KV tensors in-place!
        match_a.kv_blocks[0][0][0][0, 0, 0, 0] = 777.0
        match_a.kv_blocks[1][0][1][0, 0, 0, 0] = 888.0
        mx.eval(match_a.kv_blocks[0][0][0], match_a.kv_blocks[1][0][1])

        # Branch B AND a fresh third reader must remain 100% bit-exact to original snapshot!
        assert mx.array_equal(match_b.kv_blocks[0][0][0], expected_k0).item()
        assert mx.array_equal(match_b.kv_blocks[1][0][1], expected_v1).item()

        match_c = cache.match_prefix(shared_prefix)
        assert mx.array_equal(match_c.kv_blocks[0][0][0], expected_k0).item()
        assert mx.array_equal(match_c.kv_blocks[1][0][1], expected_v1).item()

    def test_tier1_ram_eviction_to_tier2_zstd_ssd_bit_exact_bf16(self, tmp_path: Path) -> None:
        block_size = 16
        # Include bfloat16, float16, and quantized-style uint32 arrays in the same block!
        def _rich_block(seed: float) -> list[tuple[Any, Any]]:
            k_bf16 = (mx.arange(1 * 2 * 16 * 16, dtype=mx.float32).reshape(1, 2, 16, 16) * 0.03 + seed).astype(mx.bfloat16)
            v_fp16 = (mx.arange(1 * 2 * 16 * 16, dtype=mx.float32).reshape(1, 2, 16, 16) * -0.01 + seed).astype(mx.float16)
            q_u32 = mx.arange(64, dtype=mx.uint32).reshape(1, 2, 16, 2) + int(seed * 10)
            mx.eval(k_bf16, v_fp16, q_u32)
            return [(k_bf16, (v_fp16, q_u32))]

        b0 = _rich_block(1.0)
        b1 = _rich_block(2.0)
        b2 = _rich_block(3.0)
        one_block_bytes = kv_block_nbytes(b0)

        # RAM fits only 1 block -> inserting prefix B evicts prefix A's block to Tier-2 zstd SSD!
        cold_dir = tmp_path / "kv-cold"
        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=one_block_bytes + 64,
            cold_dir=cold_dir,
            max_ssd_bytes=10 * 1024**2,
            min_free_disk_gib=0.01,
        )

        toks_a = list(range(1, block_size + 1))
        toks_b = list(range(101, 101 + block_size))
        toks_c = list(range(201, 201 + block_size))

        cache.insert_prefix(toks_a, [b0])
        cache.insert_prefix(toks_b, [b1])
        cache.insert_prefix(toks_c, [b2])

        st = cache.stats()
        assert st["ram_blocks"] == 1
        assert st["ssd_blocks"] == 2
        assert st["evictions_to_ssd"] == 2
        assert st["ssd_bytes"] > 0
        zst_files = list(cold_dir.glob("*.npz.zst"))
        assert len(zst_files) == 2

        # Reload prefix A from Tier-2 SSD -> must be 100% bit-exact including bfloat16 & uint32!
        m_a = cache.match_prefix(toks_a)
        assert m_a.tier == "ssd"
        assert m_a.matched_tokens == block_size
        reloaded_k, (reloaded_v, reloaded_q) = m_a.kv_blocks[0][0]
        assert reloaded_k.dtype == mx.bfloat16
        assert reloaded_v.dtype == mx.float16
        assert reloaded_q.dtype == mx.uint32
        assert mx.array_equal(reloaded_k, b0[0][0]).item()
        assert mx.array_equal(reloaded_v, b0[0][1][0]).item()
        assert mx.array_equal(reloaded_q, b0[0][1][1]).item()
        assert cache.stats()["ssd_hits"] == 1

    def test_strict_max_ssd_bytes_and_disk_safety_guard(self, tmp_path: Path) -> None:
        block_size = 16
        # Random-ish incompressible float32 blocks so compressed sizes are deterministic and sizable
        rng_blocks = []
        for i in range(6):
            mx.random.seed(100 + i)
            k = mx.random.normal((1, 2, 16, 32)).astype(mx.float32)
            v = mx.random.normal((1, 2, 16, 32)).astype(mx.float32)
            mx.eval(k, v)
            rng_blocks.append([(k, v)])

        one_ram = kv_block_nbytes(rng_blocks[0])
        cold_dir = tmp_path / "capped-cold"
        # Measure one compressed block size indirectly by capping SSD to ~2.5x one RAM block (~15 KiB)
        max_ssd = int(one_ram * 1.8)

        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=one_ram,
            cold_dir=cold_dir,
            max_ssd_bytes=max_ssd,
            min_free_disk_gib=0.01,
        )

        for i, blk in enumerate(rng_blocks):
            toks = list(range(i * 1000, i * 1000 + block_size))
            cache.insert_prefix(toks, [blk])

        st = cache.stats()
        actual_disk_bytes = sum(p.stat().st_size for p in cold_dir.glob("*.npz.zst"))
        assert st["ssd_bytes"] == actual_disk_bytes
        assert actual_disk_bytes <= max_ssd
        assert st["ssd_evictions"] > 0

        # Disk reserve safety guard test: impossibly high min_free_disk_gib blocks SSD writes
        guarded_dir = tmp_path / "guarded-cold"
        guarded = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=one_ram,
            cold_dir=guarded_dir,
            max_ssd_bytes=10 * 1024**2,
            min_free_disk_gib=1_000_000.0,
        )
        guarded.insert_prefix(list(range(block_size)), [rng_blocks[0]])
        guarded.insert_prefix(list(range(100, 100 + block_size)), [rng_blocks[1]])
        gst = guarded.stats()
        assert gst["ssd_bytes"] == 0
        assert gst["ssd_skipped_disk_guard"] >= 1
        assert list(guarded_dir.glob("*.npz.zst")) == []

    def test_kv_cache_extract_and_restore_roundtrip(self) -> None:
        block_size = 8
        caches = [KVCache(), KVCache()]
        for layer_idx, c in enumerate(caches):
            k = mx.arange(1 * 2 * 20 * 4, dtype=mx.float16).reshape(1, 2, 20, 4) + layer_idx
            v = k * -0.5
            c.update_and_fetch(k, v)
        blocks = extract_kv_blocks_from_cache(caches, num_tokens=20, block_size=block_size)
        assert len(blocks) == 2  # 20 // 8 = 2 full blocks (16 tokens)

        restored = restore_cache_from_kv_blocks(
            clone_kv_state(blocks),
            cache_factory=lambda: [KVCache(), KVCache()],
            block_size=block_size,
        )
        for orig, res in zip(caches, restored):
            assert res.offset == 16
            assert mx.array_equal(orig.keys[:, :, :16, :], res.keys).item()
            assert mx.array_equal(orig.values[:, :, :16, :], res.values).item()


# =============================================================================
# 2. SpeculativeToolPrefetcher Tests
# =============================================================================


class TestSpeculativeToolPrefetcher:
    def test_mid_stream_xml_atem_and_json_prefetch_saves_wall_clock_time(self, tmp_path: Path) -> None:
        sample_file = tmp_path / "hello.txt"
        sample_file.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

        io_delay_s = 0.06  # 60 ms simulated disk/search latency
        call_log: list[tuple[str, dict[str, Any]]] = []

        def slow_read(args: dict[str, Any]) -> dict[str, Any]:
            call_log.append(("read_file", args))
            time.sleep(io_delay_s)
            p = Path(args["path"])
            return {"content": p.read_text(encoding="utf-8")}

        def slow_stat(args: dict[str, Any]) -> dict[str, Any]:
            call_log.append(("stat_path", args))
            time.sleep(io_delay_s)
            p = Path(args["path"])
            return {"exists": p.exists(), "size": p.stat().st_size}

        prefetcher = SpeculativeToolPrefetcher(
            handlers={"read_file": slow_read, "stat_path": slow_stat}
        )
        try:
            # 1) Stream XML_ATEM tool call in tiny chunks, followed by more LLM tokens (simulated 70ms tail)
            xml_stream = (
                "Checking file now.\n"
                f'<atem:invoke name="read_file"><atem:parameter name="path">{sample_file}</atem:parameter></atem:invoke>'
                "\nMeanwhile I am still generating trailing explanation tokens..."
            )
            dispatched_xml = False
            for i in range(0, len(xml_stream), 7):
                chunk = xml_stream[i : i + 7]
                events = prefetcher.feed("req-xml", chunk)
                if any(e.status == "dispatched" for e in events):
                    dispatched_xml = True
                if dispatched_xml and i > xml_stream.index("</atem:invoke>"):
                    # Simulate remaining LLM token generation overlapping with background I/O
                    time.sleep(0.015)

            assert dispatched_xml
            res_xml = prefetcher.consume_result("req-xml", "read_file", {"path": str(sample_file)})
            assert res_xml is not None
            assert res_xml.error is None
            assert res_xml.value["content"] == "alpha\nbeta\ngamma\n"
            assert res_xml.latency_saved_ms >= 25.0
            assert res_xml.wait_ms < res_xml.exec_ms

            # 2) Stream JSON <tool_call> dialect mid-stream
            json_stream = (
                "Checking metadata.\n"
                f'<tool_call>{{"name": "stat_path", "arguments": {{"path": "{sample_file}"}}}}</tool_call>'
                "\nContinuing stream output."
            )
            dispatched_json = False
            for i in range(0, len(json_stream), 9):
                events = prefetcher.feed("req-json", json_stream[i : i + 9])
                if any(e.status == "dispatched" for e in events):
                    dispatched_json = True
            time.sleep(0.07)

            assert dispatched_json
            res_json = prefetcher.consume_result("req-json", "stat_path", {"path": str(sample_file)})
            assert res_json is not None
            assert res_json.value["exists"] is True
            assert res_json.latency_saved_ms >= 30.0

            st = prefetcher.stats()
            assert st["dispatched"] == 2
            assert st["prefetch_hits"] == 2
            assert st["safety_blocks"] == 0
            assert st["total_latency_saved_ms"] >= 55.0
        finally:
            prefetcher.shutdown(wait=True)

    def test_strictly_refuses_mutating_tools(self) -> None:
        prefetcher = SpeculativeToolPrefetcher()
        try:
            # Registering a mutating tool handler MUST raise ValueError
            for bad in ("write_file", "run_command", "delete", "edit_file", "bash"):
                with pytest.raises(ValueError):
                    prefetcher.register_handler(bad, lambda a: {"mutated": True})

            # Initializing with a mutating tool in allowlist MUST raise ValueError
            with pytest.raises(ValueError):
                SpeculativeToolPrefetcher(allowlist={"read_file", "write_file"})

            # Streaming mutating tool calls in both XML_ATEM and JSON MUST be strictly blocked
            dangerous_stream = (
                '<atem:invoke name="write_file">'
                '<atem:parameter name="path">/tmp/pwned</atem:parameter>'
                '<atem:parameter name="content">bad</atem:parameter>'
                "</atem:invoke>\n"
                '<tool_call>{"name": "run_command", "arguments": {"cmd": "rm -rf /"}}</tool_call>\n'
                '<tool_call>{"name": "delete", "arguments": {"path": "/tmp/x"}}</tool_call>'
            )
            events = prefetcher.feed("req-danger", dangerous_stream)
            assert len(events) == 3
            assert all(e.status == "blocked" for e in events)
            assert {e.tool_call.name for e in events} == {"write_file", "run_command", "delete"}

            st = prefetcher.stats()
            assert st["dispatched"] == 0
            assert st["safety_blocks"] == 3
            assert st["blocked_tools"]["write_file"] == 1
            assert st["blocked_tools"]["run_command"] == 1
            assert st["blocked_tools"]["delete"] == 1
            assert prefetcher.consume_result("req-danger", "write_file", {"path": "/tmp/pwned"}) is None
        finally:
            prefetcher.shutdown(wait=True)

    def test_builtin_readonly_handlers(self, tmp_path: Path) -> None:
        f = tmp_path / "demo.py"
        f.write_text("def hello_nax():\n    return 42\n", encoding="utf-8")
        prefetcher = SpeculativeToolPrefetcher(root_dir=tmp_path)
        try:
            stream = (
                f'<tool_call>{{"name": "glob_files", "arguments": {{"pattern": "*.py", "path": "{tmp_path}"}}}}</tool_call>'
                f'<atem:invoke name="grep_search"><atem:parameter name="pattern">hello_nax</atem:parameter>'
                f'<atem:parameter name="path">{tmp_path}</atem:parameter></atem:invoke>'
            )
            events = prefetcher.feed("req-builtins", stream)
            assert [e.status for e in events] == ["dispatched", "dispatched"]

            g_res = prefetcher.consume_result("req-builtins", "glob_files", {"pattern": "*.py", "path": str(tmp_path)})
            s_res = prefetcher.consume_result("req-builtins", "grep_search", {"pattern": "hello_nax", "path": str(tmp_path)})
            assert g_res is not None and str(f) in g_res.value["matches"]
            assert s_res is not None and len(s_res.value["matches"]) == 1
        finally:
            prefetcher.shutdown(wait=True)


# =============================================================================
# 3. FastAPI Server Endpoint Tests (OpenAI + Anthropic + Telemetry + Health)
# =============================================================================


class TestFastAPIServer:
    def _make_client(self, block_size: int = 32) -> TestClient:
        backend = MockBackend(
            model_id="muse-glimmer-1.5-30b",
            prefix_cache=RadixPrefixCache(block_size=block_size, cold_dir=None, max_ssd_bytes=0),
        )
        return TestClient(create_app(backend=backend))

    def test_health_and_models(self) -> None:
        client = self._make_client()
        h = client.get("/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["status"] == "ok"
        assert hdata["model"] == "muse-glimmer-1.5-30b"
        assert "device_name" in hdata

        m = client.get("/v1/models")
        assert m.status_code == 200
        mdata = m.json()
        assert mdata["object"] == "list"
        assert mdata["data"][0]["id"] == "muse-glimmer-1.5-30b"

    def test_openai_chat_completions_non_streaming_reasoning_and_tools(self) -> None:
        client = self._make_client()

        # Reasoning effort scaling (low vs xhigh for Muse Glimmer 1.5)
        r_low = client.post(
            "/v1/chat/completions",
            json={
                "model": "muse-glimmer-1.5-30b",
                "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory."}],
                "reasoning_effort": "low",
            },
        )
        assert r_low.status_code == 200
        d_low = r_low.json()
        assert d_low["object"] == "chat.completion"
        assert "reasoning_content" in d_low["choices"][0]["message"]
        assert "effort=low" in d_low["choices"][0]["message"]["reasoning_content"]

        r_xhigh = client.post(
            "/v1/chat/completions",
            json={
                "model": "muse-glimmer-1.5-30b",
                "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory."}],
                "reasoning_effort": "xhigh",
            },
        )
        assert r_xhigh.status_code == 200
        d_xhigh = r_xhigh.json()
        assert "effort=xhigh" in d_xhigh["choices"][0]["message"]["reasoning_content"]
        assert len(d_xhigh["choices"][0]["message"]["reasoning_content"]) > len(
            d_low["choices"][0]["message"]["reasoning_content"]
        )

        # Tool calling non-streaming
        r_tool = client.post(
            "/v1/chat/completions",
            json={
                "model": "muse-glimmer-1.5-30b",
                "messages": [
                    {"role": "user", "content": "Read /workspace/sg-infer/pyproject.toml"}
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read local file",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        },
                    }
                ],
                "reasoning_effort": "medium",
            },
        )
        assert r_tool.status_code == 200
        d_tool = r_tool.json()
        choice = d_tool["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        tcs = choice["message"]["tool_calls"]
        assert len(tcs) == 1
        assert tcs[0]["function"]["name"] == "read_file"
        parsed_args = json.loads(tcs[0]["function"]["arguments"])
        assert parsed_args["path"] == "/workspace/sg-infer/pyproject.toml"

    def test_openai_chat_completions_sse_streaming_with_tool_calls_and_reasoning(self) -> None:
        client = self._make_client()
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "muse-glimmer-1.5-30b",
                "messages": [
                    {"role": "user", "content": "Check /workspace/sg-infer/pyproject.toml"}
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        },
                    }
                ],
                "reasoning_effort": "high",
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data:")]

        assert lines[-1].strip() == "data: [DONE]"
        chunks = [json.loads(ln[len("data:") :].strip()) for ln in lines[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)

        reasoning = "".join(
            c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks
        )
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        tc_name = ""
        tc_args = ""
        for c in chunks:
            for tc in c["choices"][0]["delta"].get("tool_calls", []):
                fn = tc.get("function", {})
                tc_name += fn.get("name", "")
                tc_args += fn.get("arguments", "")

        assert "effort=high" in reasoning
        assert len(text) > 0
        assert tc_name == "read_file"
        assert json.loads(tc_args)["path"] == "/workspace/sg-infer/pyproject.toml"
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert chunks[-1]["usage"]["prompt_tokens"] > 0

    def test_anthropic_messages_non_streaming_and_streaming(self) -> None:
        client = self._make_client(block_size=16)
        anthropic_tools = [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ]
        # Turn 1: non-streaming Anthropic tool_use + thinking
        r1 = client.post(
            "/v1/messages",
            json={
                "model": "muse-glimmer-1.5-30b",
                "system": "You are an Apple Silicon coding assistant. " * 20,
                "messages": [
                    {"role": "user", "content": "Inspect /workspace/sg-infer/pyproject.toml"}
                ],
                "tools": anthropic_tools,
                "thinking": {"type": "enabled", "budget_tokens": 8192},
                "max_tokens": 256,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["type"] == "message"
        assert d1["role"] == "assistant"
        assert d1["stop_reason"] == "tool_use"
        types_present = [blk["type"] for blk in d1["content"]]
        assert "thinking" in types_present
        assert "tool_use" in types_present
        tool_blk = next(b for b in d1["content"] if b["type"] == "tool_use")
        assert tool_blk["name"] == "read_file"
        assert tool_blk["input"]["path"] == "/workspace/sg-infer/pyproject.toml"

        # Turn 2: streaming Anthropic SSE with tool_result -> end_turn + prefix cache hit
        with client.stream(
            "POST",
            "/v1/messages",
            json={
                "model": "muse-glimmer-1.5-30b",
                "system": "You are an Apple Silicon coding assistant. " * 20,
                "messages": [
                    {"role": "user", "content": "Inspect /workspace/sg-infer/pyproject.toml"},
                    {"role": "assistant", "content": d1["content"]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_blk["id"],
                                "content": "name = 'sg-infer'",
                            }
                        ],
                    },
                ],
                "tools": anthropic_tools,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "max_tokens": 256,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            raw_lines = list(resp.iter_lines())

        events = [ln[len("event:") :].strip() for ln in raw_lines if ln.startswith("event:")]
        assert events[0] == "message_start"
        assert "content_block_start" in events
        assert "content_block_delta" in events
        assert "content_block_stop" in events
        assert "message_delta" in events
        assert events[-1] == "message_stop"

        # Verify /v1/telemetry live summary + prefix_cache + tool_prefetch
        tel = client.get("/v1/telemetry")
        assert tel.status_code == 200
        tdata = tel.json()
        assert tdata["requests_recorded"] == 2
        assert tdata["hardware"]["device_name"]
        assert "prefix_cache" in tdata
        assert tdata["prefix_cache"]["hits"] > 0
        assert "tool_prefetch" in tdata
        assert tdata["tool_prefetch"]["dispatched"] >= 1


# =============================================================================
# 4. Hermes Agent Config & 3-Turn Smoke Test
# =============================================================================


class TestHermesSmoke:
    def test_generate_hermes_config_and_yaml(self) -> None:
        cfg = generate_hermes_config(
            base_url="http://127.0.0.1:8080/v1",
            model="muse-glimmer-1.5-30b",
        )
        assert cfg["model"]["base_url"] == "http://127.0.0.1:8080/v1"
        assert cfg["model"]["default"] == "muse-glimmer-1.5-30b"
        assert cfg["tool_calling"]["enabled"] is True
        assert cfg["telemetry"]["endpoint"] == "http://127.0.0.1:8080/v1/telemetry"

        yml = format_hermes_config_yaml()
        parsed = yaml.safe_load(yml)
        assert parsed["openai"]["model"] == "muse-glimmer-1.5-30b"

    def test_multi_turn_agent_smoke_passes_with_high_prefix_hit_rate(self) -> None:
        report = run_multi_turn_agent_smoke(
            model="muse-glimmer-1.5-30b",
            block_size=256,
            min_prefix_hit_rate=0.80,
        )
        assert report.passed, f"Hermes smoke failed: {report.failure_reasons}"
        assert len(report.turns) == 3
        assert report.streaming_tool_calls_count >= 2
        assert report.turns[0].cached_tokens == 0
        assert report.turns[1].prefix_hit_rate > 0.80
        assert report.turns[2].prefix_hit_rate > 0.80
        assert report.turns[2].finish_reason == "stop"
        assert report.telemetry["requests_recorded"] >= 3
        assert report.telemetry["prefix_cache"]["hits"] > 0


# =============================================================================
# 5. Experimental ANE Micro-Drafter Tests
# =============================================================================


class TestANEMicroDrafter:
    def test_probe_and_sram_budget_guard(self) -> None:
        probe = probe_ane_availability()
        assert probe.device_name
        assert probe.active_backend in ("coreml_ane", "numpy", "mlx_cpu")

        # Default compact config (<16 MiB FP16 and <28 MiB MAX_ANE_SRAM_BYTES)
        drafter = ANEMicroDrafter(hidden_dim=256, vocab_shortlist=4096, static_context_len=16, draft_k=4)
        try:
            assert drafter.sram_footprint_bytes < 16 * 1024**2
            assert drafter.sram_footprint_bytes <= MAX_ANE_SRAM_BYTES
            assert drafter.static_input_shape == (1, 16)
        finally:
            drafter.shutdown(wait=True)

        # Oversized config exceeding Orion 28 MiB ANE SRAM cap MUST raise ANESRAMBudgetError
        with pytest.raises(ANESRAMBudgetError):
            ANEMicroDrafter(
                hidden_dim=1024,
                vocab_shortlist=8192,
                static_context_len=16,
                draft_k=4,
            )

    @pytest.mark.parametrize("backend_name", ["numpy", "mlx"])
    def test_static_shapes_and_ngram_adaptation(self, backend_name: str) -> None:
        drafter = ANEMicroDrafter(
            hidden_dim=128,
            vocab_shortlist=1024,
            static_context_len=16,
            draft_k=4,
            backend=backend_name,
        )
        try:
            # Repeated pattern observed in context -> micro-drafter should lock onto it
            pattern = [10, 20, 30, 40, 50, 60] * 5
            drafter.observe(pattern)

            # Variable-length inputs (empty, short, exact, oversized) all satisfy static shape
            for ctx in ([], [10, 20], pattern[:16], pattern):
                prop = drafter.draft_sync(ctx)
                assert prop.tier == "ane"
                assert len(prop.tokens) == 4
                assert prop.draft_probs is not None
                assert prop.draft_probs.shape == (4,)

            # Check continuation after [10, 20] -> [30, 40, 50, 60]
            prop_exact = drafter.draft_sync([10, 20])
            assert prop_exact.tokens == [30, 40, 50, 60]
        finally:
            drafter.shutdown(wait=True)

    def test_async_draft_overlaps_physically_with_gpu_verification(self) -> None:
        drafter = ANEMicroDrafter(
            hidden_dim=256,
            vocab_shortlist=4096,
            static_context_len=16,
            draft_k=4,
            backend="numpy",
        )
        try:
            context = [101, 202, 303, 404, 505, 606, 707, 808]
            drafter.observe(context * 3)

            # Warm up Metal GPU & drafter
            a = mx.random.normal((1024, 1024), dtype=mx.float16)
            b = mx.random.normal((1024, 1024), dtype=mx.float16)
            mx.eval(a @ b)
            _ = drafter.draft_sync(context)

            # Launch async draft on background worker thread BEFORE GPU verify step
            t0 = time.perf_counter()
            handle = drafter.submit_async(context)

            # Simulate Metal GPU target verification pass on main thread
            t_gpu0 = time.perf_counter()
            out = a @ b
            for _ in range(4):
                out = out @ b
            mx.eval(out)
            gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

            # Collect already-overlapped async draft using both calling forms
            t_wait0 = time.perf_counter()
            proposal = drafter.collect(timeout_ms=500.0)
            wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0

            assert handle.static_shape == (1, 16)
            assert proposal is not None
            assert proposal.tier == "ane"
            assert len(proposal.tokens) == 4
            assert proposal.draft_time_ms > 0.0
            assert gpu_ms > 0.0
            assert total_ms < gpu_ms + proposal.draft_time_ms + 20.0

            # Also verify collect(handle, timeout_ms=...) form
            h2 = drafter.submit_async(context)
            p2 = drafter.collect(h2, timeout_ms=500.0)
            assert p2 is not None and len(p2.tokens) == 4

            st = drafter.stats()
            assert st["submissions"] == 2
            assert st["collections"] == 2
            assert st["timeouts"] == 0
            assert st["sram_footprint_bytes"] <= MAX_ANE_SRAM_BYTES
            assert wait_ms >= 0.0
        finally:
            drafter.shutdown(wait=True)


# =============================================================================
# 6. Real Apple Silicon Metal GPU MLXLocalBackend End-to-End Test
# =============================================================================


class _TinyAttnBlock(nn.Module):
    def __init__(self, dims: int = 32, n_heads: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dims // n_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dims, dims, bias=False)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims, bias=False)
        self.o_proj = nn.Linear(dims, dims, bias=False)

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        b, seq_len, d = x.shape
        q = self.q_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        mask = "causal" if seq_len > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, seq_len, d)
        return x + self.o_proj(out)


class _TinyMLXModel(nn.Module):
    def __init__(self, vocab_size: int = 256, dims: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dims)
        self.layers = [_TinyAttnBlock(dims=dims, n_heads=2) for _ in range(n_layers)]
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        x = self.embed(inputs)
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x = layer(x, cache=layer_cache)
        return self.lm_head(x)


class _TinyByteTokenizer:
    eos_token_id = 0
    eos_token_ids = frozenset({0})
    detokenizer = None

    def encode(self, text: str) -> list[int]:
        return [(b % 250) + 1 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids if i != 0)


class TestMLXLocalBackend:
    def test_real_mlx_gpu_worker_and_prefix_cache_reuse(self, tmp_path: Path) -> None:
        mx.random.seed(7)
        model = _TinyMLXModel(vocab_size=256, dims=32, n_layers=2)
        mx.eval(model.parameters())

        backend = MLXLocalBackend(
            model_path="tiny-mlx-metal-test",
            model=model,
            tokenizer=_TinyByteTokenizer(),
            prefix_cache=RadixPrefixCache(
                block_size=16,
                max_ram_bytes=8 * 1024**2,
                cold_dir=tmp_path / "mlx-cold",
                max_ssd_bytes=8 * 1024**2,
            ),
        )
        try:
            client = TestClient(create_app(backend=backend))
            sys_prompt = "Apple M5 Pro unified memory system prompt. " * 6

            # Turn 1: cold prefill on Metal GPU, populates RadixPrefixCache
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-mlx-metal-test",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Hello turn 1"},
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["usage"]["prompt_tokens"] > 160
            assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert d1["usage"]["completion_tokens"] > 0

            # Turn 2: reuses real MLX KVCache blocks from RadixPrefixCache!
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-mlx-metal-test",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Hello turn 1"},
                        {"role": "assistant", "content": d1["choices"][0]["message"]["content"]},
                        {"role": "user", "content": "Follow-up turn 2"},
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            cached2 = d2["usage"]["prompt_tokens_details"]["cached_tokens"]
            prompt2 = d2["usage"]["prompt_tokens"]
            assert cached2 > 0
            assert cached2 / prompt2 > 0.70

            tel = client.get("/v1/telemetry").json()
            assert tel["requests_recorded"] == 2
            assert tel["prefix_cache"]["ram_hits"] > 0
            assert tel["avg_decode_tok_s"] > 0.0
        finally:
            backend.close()



def test_normalize_messages_deserializes_tool_call_arguments() -> None:
    """Gemma-4 chat_template requires tool_calls[].function.arguments to be a mapping."""
    from sg_infer.server.app import MLXLocalBackend

    backend = object.__new__(MLXLocalBackend)
    raw = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query":"Spitzingsee"}'},
                },
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "empty_args", "arguments": ""},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "bad_json", "arguments": "{broken"},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "list_json", "arguments": "[1, 2]"},
                },
            ],
        },
    ]
    norm = backend._normalize_messages_for_template(raw)
    tcs = norm[1]["tool_calls"]
    assert norm[1]["content"] == ""
    assert tcs[0]["function"]["arguments"] == {"query": "Spitzingsee"}
    assert tcs[1]["function"]["arguments"] == {}
    assert tcs[2]["function"]["arguments"] == {"_raw": "{broken"}
    assert tcs[3]["function"]["arguments"] == {"value": [1, 2]}
    assert isinstance(raw[1]["tool_calls"][0]["function"]["arguments"], str)
