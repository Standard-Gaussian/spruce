"""Verified end-to-end tests for the Canonical 8-Metric Benchmark Suite & Competitor Runner.

Runs all 8 canonical benchmarks (B1–B8) on locally cached `Qwen/Qwen3-0.6B`
(zero Hugging Face downloads!) scaled to quick context sizes `(256, 1024, 2048)`
for fast pytest execution, and verifies the external competitor HTTP/SSE benchmark
client against `sg_infer.server.app.create_app(MockBackend())`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sg_infer.bench.canonical_suite import run_canonical_benchmark
from sg_infer.bench.competitors import (
    benchmark_openai_server,
    probe_competitors,
    run_competitor_comparison,
)
from sg_infer.config import resolve_local_model
from sg_infer.server.app import MockBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache


def test_canonical_8_benchmarks_smoke_qwen3_0_6b(tmp_path: Path) -> None:
    model_path = resolve_local_model("Qwen/Qwen3-0.6B")
    if model_path is None:
        pytest.skip("Local cached Qwen/Qwen3-0.6B not found (zero-download policy).")

    report = run_canonical_benchmark(
        "Qwen/Qwen3-0.6B",
        output_dir=tmp_path,
        quantize_bits=4,
        quantize_group_size=64,
        b1_context_lengths=(256, 1024, 2048),
        b2_decode_tokens=48,
        b3_decode_tokens=64,
        b4_max_tokens_per_turn=64,
        b5_context_lengths=(256, 1024, 2048),
        b5_decode_tokens=8,
        b6_concurrencies=(1, 2, 4),
        b6_max_tokens=24,
        b7_eval_cases=20,
        b7_live_cases=4,
        prefix_block_size=256,
    )

    # Verify JSON & Markdown artifacts
    json_path = Path(report["artifacts"]["json"])
    md_path = Path(report["artifacts"]["markdown"])
    assert json_path.exists()
    assert md_path.exists()
    assert json_path.name == "canonical_qwen3_0_6b.json"
    assert md_path.name == "canonical_qwen3_0_6b.md"
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["suite_version"] == "canonical-8-v1"

    md_text = md_path.read_text(encoding="utf-8")
    for heading in ("## B1", "## B2", "## B3", "## B4", "## B5", "## B6", "## B7", "## B8"):
        assert heading in md_text

    b = report["benchmarks"]

    # B1 — Cold & Warm TTFT + Prefill tok/s
    b1 = b["B1_ttft_prefill"]
    assert len(b1["sweep"]) == 3
    assert all(not r["skipped"] for r in b1["sweep"])
    assert b1["peak_cold_prefill_tok_s"] > 0.0
    assert b1["min_warm_ttft_ms"] > 0.0
    # Warm 2048-token prefix cache hit should be > 80% and sub-100ms!
    row_2k = b1["sweep"][-1]
    assert row_2k["context_len"] == 2048
    assert row_2k["warm_prefix_hit_rate"] > 0.80
    assert row_2k["warm_ttft_ms"] < row_2k["cold_ttft_ms"]
    assert row_2k["sub_100ms_warm_ttft"] is True

    # B2 — Decode tok/s + ITL Tail
    b2 = b["B2_decode_itl"]
    assert b2["stock"]["decode_tok_s"] > 0.0
    assert b2["fast"]["decode_tok_s"] > 0.0
    assert b2["fast"]["itl"]["p50_ms"] <= b2["fast"]["itl"]["p95_ms"] <= b2["fast"]["itl"]["p99_ms"]
    assert b2["greedy_token_parity_pct"] >= 50.0

    # B3 — Physical MBU % & Effective Bandwidth Multiplier (>100% MBU via Suffix + Jump-Forward!)
    b3 = b["B3_mbu_effective_bw"]
    assert b3["dense_physical_mbu_pct"] > 0.0
    assert b3["best_effective_gbs"] > 0.0
    assert b3["best_effective_bw_multiplier"] > 2.0
    suf_row = next(m for m in b3["modes"] if m["mode"] == "suffix_spec_edit")
    assert suf_row["bit_exact_greedy"] is True
    assert suf_row["mean_tau"] > 2.0
    jf_row = next(m for m in b3["modes"] if m["mode"] == "suffix_plus_jump_forward_tool")
    assert jf_row["jump_forward_tokens"] > 0
    assert jf_row["tool_parse_valid"] is True

    # B4 — End-to-End 5-Turn Agentic Tool Loop
    b4 = b["B4_agentic_5turn_loop"]
    assert b4["total_turns"] == 5
    assert b4["total_wall_clock_ms"] > 0.0
    assert b4["mean_warm_prefix_hit_rate"] > 0.70
    assert b4["total_jump_forward_tokens"] > 0
    assert b4["tool_turns_valid"] == 4

    # B5 — Long-Context KV Scaling (FP16 vs Q4 vs TurboQuant 3-bit)
    b5 = b["B5_long_context_kv"]
    assert len(b5["sweep"]) == 3
    for entry in b5["sweep"]:
        caches = entry["caches"]
        assert caches["fp16_rollback"]["supported"] is True
        assert caches["q4_rollback"]["supported"] is True
        assert caches["turboquant_3bit"]["supported"] is True
        assert caches["turboquant_3bit"]["kv_memory_mb"] < caches["q4_rollback"]["kv_memory_mb"]
        assert caches["q4_rollback"]["kv_memory_mb"] < caches["fp16_rollback"]["kv_memory_mb"]
        assert caches["fp16_rollback"]["rollback_verified"] is True
        assert caches["q4_rollback"]["rollback_verified"] is True
        assert caches["turboquant_3bit"]["rollback_verified"] is True
    assert b5["max_turboquant_3bit_compression_vs_fp16"] >= 4.0

    # B6 — Multi-Agent Concurrency (C = 1, 2, 4 via BatchGenerator)
    b6 = b["B6_concurrency"]
    assert [r["concurrency"] for r in b6["sweep"]] == [1, 2, 4]
    c1 = b6["sweep"][0]
    c4 = b6["sweep"][-1]
    assert c1["aggregate_tok_s"] > 0.0
    assert c4["aggregate_tok_s"] > c1["aggregate_tok_s"]

    # B7 — Quality-Speed Pareto & 01-calls Dual-Metric Tool Accuracy
    b7 = b["B7_quality_01_calls"]
    assert b7["lm_quality"]["fast_ppl"] > 1.0
    assert b7["lm_quality"]["fast_vs_stock_fusion_parity"]["mean_kl_div"] < 0.05
    assert "quant_vs_fp_reference" in b7["lm_quality"]
    assert b7["lm_quality"]["quant_vs_fp_reference"]["mean_kl_div"] >= 0.0

    replay = b7["grammar_replay_suite"]
    assert replay["parse_valid_rate"] == 1.0
    assert replay["schema_valid_rate"] == 1.0
    assert replay["semantic_exact_match_rate"] == 1.0
    assert set(replay["by_dialect"].keys()) == {"json", "xml_atem"}

    live_01 = b7["live_01_calls"]
    assert set(live_01["by_dialect"].keys()) == {"json", "xml_atem"}
    assert live_01["parse_valid_rate"] == 1.0
    assert live_01["schema_valid_rate"] == 1.0
    assert 0.0 <= live_01["semantic_exact_match_rate"] <= 1.0
    assert live_01["total_jump_forward_tokens"] > 0

    # B8 — Peak Unified RAM & Efficiency
    b8 = b["B8_ram_efficiency"]
    assert b8["peak_unified_ram_gb"] > 0.0
    assert 0.0 < b8["pct_of_wired_budget"] < 100.0
    assert b8["dense_tok_s_per_gb"] > 0.0
    assert b8["spec_tok_s_per_gb"] > 0.0
    assert b8["concurrent_tok_s_per_gb"] > 0.0

    print("\n" + md_text)


def test_competitors_probe_and_openai_http_benchmark_client(tmp_path: Path) -> None:
    # 1. Verify clean availability probe across all 4 competitor categories
    avail = probe_competitors()
    assert set(avail.keys()) == {"mlx_lm", "llama_cpp", "muse_inference", "omlx"}
    assert avail["mlx_lm"]["installed"] is True
    assert isinstance(avail["llama_cpp"]["installed"], bool)
    assert isinstance(avail["muse_inference"]["installed"], bool)

    # 2. Verify OpenAI-compatible HTTP/SSE benchmark client against sg-infer MockBackend ASGI app
    backend = MockBackend(
        model_id="sg-infer-mock-30b",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        token_delay_ms=0.5,
    )
    app = create_app(backend=backend)

    http_res = benchmark_openai_server(
        base_url="http://testserver/v1",
        name="sg-infer-mock",
        max_tokens=48,
        concurrencies=(1, 2, 4),
        concurrency_max_tokens=24,
        asgi_app=app,
    )
    assert http_res["status"] == "ok"
    assert http_res["model"] == "sg-infer-mock-30b"
    assert http_res["cold_ttft_ms"] > 0.0
    assert http_res["warm_ttft_ms"] > 0.0
    assert http_res["warm_cached_tokens"] >= 256
    assert http_res["warm_prefix_hit_rate"] > 0.50
    assert http_res["decode_tok_s"] > 0.0
    assert http_res["itl"]["p50_ms"] <= http_res["itl"]["p95_ms"] <= http_res["itl"]["p99_ms"]
    assert [r["concurrency"] for r in http_res["concurrency"]] == [1, 2, 4]
    assert all(r["aggregate_tok_s"] > 0.0 for r in http_res["concurrency"])
    assert http_res["server_telemetry_present"] is True

    # 3. Verify unified run_competitor_comparison renders Markdown + JSON cleanly
    comp_report = run_competitor_comparison(
        model_path=None,
        include_stock_mlx=False,
        include_llama_cpp=True,
        include_muse_inference=True,
        asgi_servers={"sg_infer_mock": app},
        max_tokens=32,
        concurrencies=(1, 2, 4),
        concurrency_max_tokens=16,
        output_dir=tmp_path,
    )
    comp_json = Path(comp_report["artifacts"]["json"])
    comp_md = Path(comp_report["artifacts"]["markdown"])
    assert comp_json.exists()
    assert comp_md.exists()
    comp_md_text = comp_md.read_text(encoding="utf-8")
    assert "sg_infer_mock" in comp_md_text
    assert "llama.cpp" in comp_md_text
    assert "muse-inference" in comp_md_text
    print("\n" + comp_md_text)
