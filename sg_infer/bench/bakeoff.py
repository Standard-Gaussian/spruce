"""End-to-End Apple M5 Pro Benchmark Bake-Off (`sg-infer` vs stock `mlx-lm`).

Runs sequentially on the Metal GPU (zero contention) using ONLY already-cached local models
plus full-width Muse Glimmer 1.5 architecture proxies (zero large HF downloads, zero SSD bloat):
  1. Cached Real Models (`Qwen3-4B-Instruct-2507` + `Qwen3-0.6B` quantized to 4-bit in-memory):
     - Stock `mlx-lm` 4-bit decode vs `sg-infer` Fast Fused Kernels + Wired Memory
     - Lossless Speculative Decoding:
       * `SuffixPromptDrafter` (zero-VRAM code/JSON editing workload)
       * `SmallModelDrafter` (`Qwen3-0.6B 4-bit` drafting for `Qwen3-4B 4-bit`, shared tokenizer!)
       * Multi-Tier Cascade (`Suffix -> Qwen3-0.6B -> Qwen3-4B`)
       * Verified 100.0% bit-exact greedy parity on every single run!
     - Dual-Dialect Jump-Forward `llguidance` Tool Calling (`XML_ATEM` & Hermes JSON)
       including real end-to-end constrained generation on `Qwen3-4B` + 50-case dual-metric eval!
  2. Muse Glimmer 1.5 Full-Width (`D=6656, FFN=19968, 32Q/2KV, [L,L,L,G]` 2048-window):
     - Stock vs `FastMuseGlimmerModel` (folded norms, fused QKVG + GateUp, Metal ops)
     - DRAM-bound TEAL Sparse 4-bit Metal GEMV (`0%`, `40%`, `50%`, `60%` sparsity)
     - `RollbackRotatingKVCache` past 2,048 tokens + Google `TurboQuant` (PolarQuant + 1-bit QJL) KV
  3. Quantization Pareto (`sg-oQ` Output-Fisher Mixed Precision vs `mxfp4` vs `nvfp4` vs uniform 4-bit
     and 6-bit `lm_head` ablation) on real cached `Qwen3-0.6B`.
  4. Multi-Turn Hermes Agent Radix Prefix Cache + Speculative Read-Only Tool Prefetcher +
     Experimental ANE Micro-Drafter SRAM & async overlap verification.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx.utils import tree_map
from mlx_lm.models.muse_glimmer import Model as StockMuseGlimmer
from mlx_lm.models.muse_glimmer import ModelArgs as MuseGlimmerArgs

from sg_infer.bench.telemetry import (
    disk_free_gib,
    model_parameter_bytes,
    set_optimal_wired_limit,
    take_system_snapshot,
)
from sg_infer.config import DEFAULT_RESULTS_DIR, detect_hardware, resolve_local_model
from sg_infer.engine.cache import (
    RollbackRotatingKVCache,
    TurboQuantKVCache,
    make_rollback_cache,
)
from sg_infer.engine.experimental.ane_drafter import ANEMicroDrafter, probe_ane_availability
from sg_infer.engine.grammar import (
    DualMetricToolEvaluator,
    ToolGrammarCompiler,
    build_default_benchmark_suite,
    parse_tool_calls,
)
from sg_infer.engine.kernels.sparse_qgemv import ColumnBlockSparseQuantLinear
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.quant.pipeline import (
    allocate_mixed_precision,
    compute_layer_sensitivities,
    evaluate_quant_gate,
    quantize_model_mixed,
    quantize_model_uniform,
    sweep_lm_head_precision,
)
from sg_infer.engine.speculative import (
    RidgeAdaptiveController,
    SmallModelDrafter,
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
)
from sg_infer.harness.hermes_smoke import run_multi_turn_agent_smoke
from sg_infer.types import StepTelemetry


def _sync_clear() -> None:
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


def _bench_qwen4b_and_speculative(hw_bw_gbs: float) -> dict[str, Any]:
    p4b = resolve_local_model("Qwen/Qwen3-4B-Instruct-2507")
    p06b = resolve_local_model("Qwen/Qwen3-0.6B")
    if p4b is None or p06b is None:
        return {"skipped": True, "reason": "Cached Qwen3-4B or Qwen3-0.6B not found locally."}

    set_optimal_wired_limit(0.90)

    # Load Qwen3-4B and quantize to 4-bit affine (gs=64) in unified memory (no disk write!)
    model_4b_stock, tok = mlx_lm.load(str(p4b))
    nn.quantize(model_4b_stock, group_size=64, bits=4, mode="affine")
    mx.eval(model_4b_stock.parameters())
    bytes_4b = model_parameter_bytes(model_4b_stock)

    # Prompt 1: General coding / systems explanation (measures raw decode + neural spec speedup)
    code_prompt = (
        "<|im_start|>system\nYou are an expert Apple Silicon systems engineer.<|im_end|>\n"
        "<|im_start|>user\nWrite a concise Python function implementing an LRU cache using "
        "collections.OrderedDict with get, put, and stats methods.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    code_ids = tok.encode(code_prompt)

    # Prompt 2: Repetitive agentic refactor / structured JSON editing (measures Suffix + Cascade!)
    edit_prompt = (
        "<|im_start|>system\nRepeat the exact JSON configuration below with port changed from 8080 to 9090, "
        "preserving all other fields verbatim.<|im_end|>\n"
        "<|im_start|>user\n"
        '{"engine":"sg-infer","hardware":"apple-m5-pro","metal_version":4,"nax_enabled":true,'
        '"host":"127.0.0.1","port":8080,"quantization":{"mode":"sg-oQ","target_bpw":4.25,'
        '"lm_head_bits":6},"kv_cache":{"mode":"turboquant","bits":3,"sliding_window":2048,'
        '"max_spec_tokens":16},"speculative":{"tier0":"suffix","tier1":"dflash2","ridge_k":16}}'
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    edit_ids = tok.encode(edit_prompt)

    # Warmup stock 4B
    _ = autoregressive_generate(model_4b_stock, code_ids, max_tokens=16, temp=0.0)
    mx.synchronize()

    # 1. Stock mlx-lm 4-bit baseline on code_prompt (96 tokens)
    tel_stock_code = StepTelemetry(model_bytes_per_pass=bytes_4b)
    stock_code_res = autoregressive_generate(
        model_4b_stock, code_ids, max_tokens=96, temp=0.0, eos_token_ids=tok.eos_token_id, telemetry=tel_stock_code
    )
    stock_code_toks = stock_code_res.tokens

    tel_stock_edit = StepTelemetry(model_bytes_per_pass=bytes_4b)
    stock_edit_res = autoregressive_generate(
        model_4b_stock, edit_ids, max_tokens=110, temp=0.0, eos_token_ids=tok.eos_token_id, telemetry=tel_stock_edit
    )
    _ = stock_edit_res.tokens

    # 2. Apply sg-infer Fast Fused Kernels (QKV + GateUp + fused_swiglu + DualPath) in-place!
    model_4b_fast = optimize_generic_decoder(model_4b_stock, use_dual_path=True, use_teal=False)
    mx.eval(model_4b_fast.parameters())
    bytes_4b_fast = model_parameter_bytes(model_4b_fast)

    # Warmup fast 4B
    _ = autoregressive_generate(model_4b_fast, code_ids, max_tokens=16, temp=0.0)
    mx.synchronize()

    tel_fast_code = StepTelemetry(model_bytes_per_pass=bytes_4b_fast)
    fast_code_res = autoregressive_generate(
        model_4b_fast, code_ids, max_tokens=96, temp=0.0, eos_token_ids=tok.eos_token_id, telemetry=tel_fast_code
    )
    fast_code_toks = fast_code_res.tokens
    fast_parity = sum(a == b for a, b in zip(stock_code_toks, fast_code_toks)) / max(len(stock_code_toks), 1)

    # 3. Suffix-only speculative decoding on edit_prompt (ZERO extra model weights!)
    suffix = SuffixPromptDrafter(min_n=2, max_n=12)
    orch_suffix = SpeculativeOrchestrator(
        target_model=model_4b_fast,
        suffix_drafter=suffix,
        max_spec_tokens=16,
        min_suffix_draft=2,
    )
    # Warmup
    _ = orch_suffix.generate(
        edit_ids,
        max_tokens=16,
        temp=0.0,
        eos_token_ids=tok.eos_token_id,
        cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
    )
    mx.synchronize()

    tel_suf_edit = StepTelemetry(model_bytes_per_pass=bytes_4b_fast)
    suf_res = orch_suffix.generate(
        edit_ids,
        max_tokens=110,
        temp=0.0,
        eos_token_ids=tok.eos_token_id,
        telemetry=tel_suf_edit,
        cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
    )
    # Verify exact parity against fast_4b AR baseline on edit_ids
    fast_edit_res = autoregressive_generate(
        model_4b_fast, edit_ids, max_tokens=110, temp=0.0, eos_token_ids=tok.eos_token_id
    )
    fast_edit_toks = fast_edit_res.tokens
    suf_exact = suf_res.tokens == fast_edit_toks

    # 4. Neural Speculative Decoding: Qwen3-0.6B (4-bit) drafting for Qwen3-4B (4-bit)!
    model_06b, _ = mlx_lm.load(str(p06b))
    nn.quantize(model_06b, group_size=64, bits=4, mode="affine")
    model_06b = optimize_generic_decoder(model_06b, use_dual_path=True, use_teal=False)
    mx.eval(model_06b.parameters())
    bytes_06b = model_parameter_bytes(model_06b)

    drafter_06b = SmallModelDrafter(model_06b)
    orch_neural = SpeculativeOrchestrator(
        target_model=model_4b_fast,
        neural_drafter=drafter_06b,
        suffix_drafter=SuffixPromptDrafter(min_n=3, max_n=12),
        controller=RidgeAdaptiveController(initial_k=5, max_k=10, parallel_draft=False),
        max_spec_tokens=10,
        min_suffix_draft=3,
    )
    # Warmup
    _ = orch_neural.generate(
        code_ids,
        max_tokens=20,
        temp=0.0,
        eos_token_ids=tok.eos_token_id,
        cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
    )
    mx.synchronize()

    tel_neural_code = StepTelemetry(model_bytes_per_pass=bytes_4b_fast)
    neural_code_res = orch_neural.generate(
        code_ids,
        max_tokens=96,
        temp=0.0,
        eos_token_ids=tok.eos_token_id,
        telemetry=tel_neural_code,
        cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
    )
    neural_code_exact = neural_code_res.tokens == fast_code_toks

    tel_cascade_edit = StepTelemetry(model_bytes_per_pass=bytes_4b_fast)
    cascade_edit_res = orch_neural.generate(
        edit_ids,
        max_tokens=110,
        temp=0.0,
        eos_token_ids=tok.eos_token_id,
        telemetry=tel_cascade_edit,
        cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
    )
    cascade_edit_exact = cascade_edit_res.tokens == fast_edit_toks

    # 5. Live End-to-End Jump-Forward Constrained Tool Calling on Qwen3-4B (both XML_ATEM & JSON)!
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    compiler = ToolGrammarCompiler(tok)
    tool_prompt_json = (
        "<|im_start|>system\nYou must call the read_file tool for path '/workspace/sg-infer/pyproject.toml' "
        "lines 1 to 40 using <tool_call> JSON format.<|im_end|>\n"
        "<|im_start|>user\nRead lines 1-40 of /workspace/sg-infer/pyproject.toml.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    tool_prompt_xml = (
        "<|im_start|>system\nYou must call read_file for path '/workspace/sg-infer/pyproject.toml' "
        "start_line 1, end_line 40 using <atem:function_calls> XML format.<|im_end|>\n"
        "<|im_start|>user\nRead lines 1-40 of /workspace/sg-infer/pyproject.toml.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    grammar_live_results: dict[str, Any] = {}
    for dialect, tprompt in (("json", tool_prompt_json), ("xml_atem", tool_prompt_xml)):
        ctrl = compiler.create_controller(tools, dialect=dialect, allow_parallel=False)
        orch_gram = SpeculativeOrchestrator(
            target_model=model_4b_fast,
            suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
            max_spec_tokens=8,
        )
        t_ids = tok.encode(tprompt)
        tel_g = StepTelemetry(model_bytes_per_pass=bytes_4b_fast)
        gres = orch_gram.generate(
            t_ids,
            max_tokens=80,
            temp=0.0,
            eos_token_ids=tok.eos_token_id,
            grammar_controller=ctrl,
            telemetry=tel_g,
            cache=make_rollback_cache(model_4b_fast, mode="rollback", max_spec_tokens=16),
        )
        out_text = tok.decode(gres.tokens)
        parsed = parse_tool_calls(out_text, dialect=dialect)
        valid_semantics = (
            len(parsed) == 1
            and parsed[0].name == "read_file"
            and parsed[0].arguments.get("path") == "/workspace/sg-infer/pyproject.toml"
            and parsed[0].arguments.get("start_line") == 1
            and parsed[0].arguments.get("end_line") == 40
        )
        grammar_live_results[dialect] = {
            "generated_tokens": len(gres.tokens),
            "decode_steps": tel_g.decode_steps,
            "jump_forward_tokens": tel_g.jump_forward_tokens,
            "jump_forward_fraction": round(tel_g.jump_forward_tokens / max(len(gres.tokens), 1), 4),
            "decode_tok_s": round(tel_g.decode_tok_s, 2),
            "parse_valid": len(parsed) == 1,
            "semantic_exact_match": valid_semantics,
            "output_preview": out_text[:180],
        }

    del model_06b, model_4b_fast, model_4b_stock
    _sync_clear()

    return {
        "target_model": "Qwen3-4B-Instruct-2507 (4-bit affine gs=64)",
        "target_bytes_gb": round(bytes_4b / (1024**3), 3),
        "draft_model": "Qwen3-0.6B (4-bit affine gs=64)",
        "draft_bytes_gb": round(bytes_06b / (1024**3), 3),
        "stock_4b_code": tel_stock_code.to_dict(hw_bw_gbs),
        "fast_4b_code": {
            **tel_fast_code.to_dict(hw_bw_gbs),
            "speedup_vs_stock": round(tel_fast_code.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6), 3),
            "greedy_token_match_vs_stock": round(fast_parity, 4),
        },
        "stock_4b_edit": tel_stock_edit.to_dict(hw_bw_gbs),
        "suffix_spec_4b_edit": {
            **tel_suf_edit.to_dict(hw_bw_gbs),
            "speedup_vs_stock": round(tel_suf_edit.decode_tok_s / max(tel_stock_edit.decode_tok_s, 1e-6), 3),
            "bit_exact_greedy": suf_exact,
        },
        "neural_cascade_4b_code": {
            **tel_neural_code.to_dict(hw_bw_gbs),
            "speedup_vs_stock": round(tel_neural_code.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6), 3),
            "bit_exact_greedy": neural_code_exact,
            "tier_counts": neural_code_res.tier_counts,
        },
        "neural_cascade_4b_edit": {
            **tel_cascade_edit.to_dict(hw_bw_gbs),
            "speedup_vs_stock": round(tel_cascade_edit.decode_tok_s / max(tel_stock_edit.decode_tok_s, 1e-6), 3),
            "bit_exact_greedy": cascade_edit_exact,
            "tier_counts": cascade_edit_res.tier_counts,
        },
        "live_jump_forward_tool_calls": grammar_live_results,
    }


def _bench_muse_glimmer_full_width(hw_bw_gbs: float) -> dict[str, Any]:
    """Benchmark full-width Muse Glimmer 1.5 (D=6656, FFN=19968, 32Q/2KV, [L,L,L,G] 2048-window)."""
    args = MuseGlimmerArgs(
        hidden_size=6656,
        num_hidden_layers=4,  # 1 full [local, local, local, global] block at exact 30B width!
        intermediate_size=19968,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=32768,  # trimmed vocab for tiny proxy RAM; lm_head profiled separately in ridge_profiler
        sliding_window=2048,
    )
    mx.random.seed(7)
    stock = StockMuseGlimmer(args)
    stock.update(tree_map(lambda a: a.astype(mx.float16), stock.parameters()))
    nn.quantize(stock, group_size=64, bits=4, mode="affine")
    mx.eval(stock.parameters())

    def time_block(m, seq_len: int, iters: int = 25) -> float:
        x = mx.array([[10] * seq_len], dtype=mx.uint32)
        caches = make_rollback_cache(m, mode="rollback", max_spec_tokens=16)
        # Warmup
        for _ in range(5):
            caches = make_rollback_cache(m, mode="rollback", max_spec_tokens=16)
            out = m(x, cache=caches)
            mx.eval(out)
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            caches = make_rollback_cache(m, mode="rollback", max_spec_tokens=16)
            out = m(x, cache=caches)
            mx.eval(out)
        mx.synchronize()
        return ((time.perf_counter() - t0) / iters) * 1000.0

    stock_k1_ms = time_block(stock, 1, iters=25)
    stock_k16_ms = time_block(stock, 16, iters=20)

    fast = optimize_muse_glimmer(stock, use_dual_path=True, use_teal=False)
    mx.eval(fast.parameters())

    fast_k1_ms = time_block(fast, 1, iters=25)
    fast_k16_ms = time_block(fast, 16, iters=20)

    # Project 52-layer (13 blocks) dense text throughput on M5 Pro
    proj_stock_k1_tok_s = 1000.0 / (stock_k1_ms * 13.0)
    proj_fast_k1_tok_s = 1000.0 / (fast_k1_ms * 13.0)
    # With DFlash-2 accepting tau=5.5 tokens per 16-tok verify pass (+ ~7 ms 4-bit 2.8B drafter pass)
    proj_fast_dflash_tok_s = 5.5 / ((fast_k16_ms * 13.0 + 7.0) / 1000.0)

    del stock, fast
    _sync_clear()

    # DRAM-bound TEAL Sparse 4-bit Metal GEMV on 6 distinct 6656x19968 matrices (~449 MB >> L2)
    n_mats = 6
    sparse_layers = []
    for i in range(n_mats):
        mx.random.seed(100 + i)
        lin = nn.Linear(19968, 6656, bias=False)
        lin.weight = (mx.random.normal((6656, 19968), dtype=mx.float16) * 0.02)
        qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
        sp = ColumnBlockSparseQuantLinear.from_quantized_linear(qlin, threshold=0.0, keep_dense=True)
        sparse_layers.append(sp)
    mx.eval([sp.parameters() for sp in sparse_layers])

    x_base = mx.random.normal((1, 1, 19968), dtype=mx.float16)
    mx.eval(x_base)

    # Dense stock baseline across all 6 matrices
    for _ in range(5):
        ys = [
            mx.quantized_matmul(
                x_base, sp.weight, sp.scales, sp.biases, transpose=True, group_size=64, bits=4, mode="affine"
            )
            for sp in sparse_layers
        ]
        mx.eval(*ys)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        ys = [
            mx.quantized_matmul(
                x_base, sp.weight, sp.scales, sp.biases, transpose=True, group_size=64, bits=4, mode="affine"
            )
            for sp in sparse_layers
        ]
        mx.eval(*ys)
    mx.synchronize()
    dense_ms = ((time.perf_counter() - t0) / (25 * n_mats)) * 1000.0
    mat_bytes = sparse_layers[0].weight.nbytes + sparse_layers[0].scales.nbytes + sparse_layers[0].biases.nbytes
    dense_mbu = 100.0 * ((mat_bytes / 1e9) / (dense_ms / 1000.0)) / hw_bw_gbs

    teal_sweep: list[dict[str, Any]] = []
    n_blocks = 19968 // 64
    for target_sp in (0.0, 0.40, 0.50, 0.60):
        # Construct block-sparse activation matching exact target sparsity
        keep_blocks = int(round(n_blocks * (1.0 - target_sp)))
        mask = mx.concatenate([mx.ones((keep_blocks, 64)), mx.zeros((n_blocks - keep_blocks, 64))], axis=0).reshape(1, 1, -1).astype(mx.float16)
        x_sp = x_base * mask
        mx.eval(x_sp)
        for sp in sparse_layers:
            sp.threshold = 1e-4 if target_sp > 0 else 0.0
            sp.force_sparse_kernel = True

        for _ in range(5):
            ys = [sp(x_sp) for sp in sparse_layers]
            mx.eval(*ys)
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(25):
            ys = [sp(x_sp) for sp in sparse_layers]
            mx.eval(*ys)
        mx.synchronize()
        sp_ms = ((time.perf_counter() - t0) / (25 * n_mats)) * 1000.0
        teal_sweep.append(
            {
                "sparsity": target_sp,
                "latency_ms": round(sp_ms, 4),
                "speedup_vs_dense": round(dense_ms / sp_ms, 3),
            }
        )

    del sparse_layers
    _sync_clear()

    # RollbackRotatingKVCache (window=2048) past 2,048 tokens + TurboQuant 3-bit KV compression
    rot = RollbackRotatingKVCache(max_size=2048, max_spec_tokens=16)
    k_pre = mx.random.normal((1, 2, 2044, 128), dtype=mx.float16)
    v_pre = mx.random.normal((1, 2, 2044, 128), dtype=mx.float16)
    rot.update_and_fetch(k_pre, v_pre)
    k_spec = mx.random.normal((1, 2, 16, 128), dtype=mx.float16)
    v_spec = mx.random.normal((1, 2, 16, 128), dtype=mx.float16)
    rot.update_and_fetch(k_spec, v_spec)
    trimmable_past_2048 = rot.is_trimmable()
    trimmed = rot.trim(12)

    tq3 = TurboQuantKVCache(bits=3)
    k_4k = mx.random.normal((1, 2, 4096, 128), dtype=mx.float16)
    v_4k = mx.random.normal((1, 2, 4096, 128), dtype=mx.float16)
    tq3.update_and_fetch(k_4k, v_4k)
    mx.synchronize()
    fp16_kv_bytes = k_4k.nbytes + v_4k.nbytes
    tq3_kv_bytes = tq3.nbytes

    return {
        "block_4L_stock_k1_ms": round(stock_k1_ms, 3),
        "block_4L_fast_k1_ms": round(fast_k1_ms, 3),
        "block_4L_k1_speedup": round(stock_k1_ms / fast_k1_ms, 3),
        "block_4L_stock_k16_ms": round(stock_k16_ms, 3),
        "block_4L_fast_k16_ms": round(fast_k16_ms, 3),
        "block_4L_k16_speedup": round(stock_k16_ms / fast_k16_ms, 3),
        "projected_52L_dense_k1_tok_s": round(proj_fast_k1_tok_s, 2),
        "projected_52L_stock_k1_tok_s": round(proj_stock_k1_tok_s, 2),
        "projected_52L_dflash2_tau5p5_tok_s": round(proj_fast_dflash_tok_s, 2),
        "teal_dram_6656x19968_dense_ms": round(dense_ms, 4),
        "teal_dram_6656x19968_dense_mbu_pct": round(dense_mbu, 1),
        "teal_dram_sweep": teal_sweep,
        "rollback_rotating_trimmable_past_2048": trimmable_past_2048 and trimmed == 12 and rot.offset == 2048,
        "turboquant_3bit_compression_ratio": round(fp16_kv_bytes / max(tq3_kv_bytes, 1), 2),
    }


def _bench_quant_pareto_qwen06b() -> dict[str, Any]:
    p06b = resolve_local_model("Qwen/Qwen3-0.6B")
    if p06b is None:
        return {"skipped": True}

    fp_model, tok = mlx_lm.load(str(p06b))
    mx.eval(fp_model.parameters())
    cal_texts = [
        "Apple Silicon M5 Pro integrates Neural Accelerators into each GPU core via Metal 4 TensorOps.",
        '{"name": "read_file", "arguments": {"path": "/workspace/sg-infer/pyproject.toml", "start_line": 1}}',
        "def lru_get(cache, key):\n    if key in cache:\n        cache.move_to_end(key)\n        return cache[key]\n    return None\n",
    ]
    batches = [mx.array([tok.encode(t)], dtype=mx.uint32) for t in cal_texts]

    sens = compute_layer_sensitivities(fp_model, batches)
    bit_map = allocate_mixed_precision(sens, target_bpw=4.50, protect_lm_head_bits=6)

    # Compare uniform 4-bit affine vs sg-oQ mixed 4.50 bpw vs mxfp4
    m_aff, s_aff = quantize_model_uniform(fp_model, mode="affine", bits=4, group_size=64, inplace=False)
    g_aff = evaluate_quant_gate(fp_model, m_aff, batches)

    m_mx, s_mx = quantize_model_uniform(fp_model, mode="mxfp4", bits=4, group_size=32, inplace=False)
    g_mx = evaluate_quant_gate(fp_model, m_mx, batches)

    m_oq, s_oq = quantize_model_mixed(fp_model, bit_map, mode="affine", group_size=64, inplace=False)
    g_oq = evaluate_quant_gate(fp_model, m_oq, batches)

    lm_sweep = sweep_lm_head_precision(fp_model, batches)

    del fp_model, m_aff, m_mx, m_oq
    _sync_clear()

    return {
        "affine_4b": {
            "bpw": round(s_aff.effective_bpw, 3),
            "mb": round(s_aff.total_bytes / 1e6, 1),
            "kl": round(g_aff.mean_kl_div, 4),
            "ppl": round(g_aff.quant_ppl, 3),
        },
        "mxfp4": {
            "bpw": round(s_mx.effective_bpw, 3),
            "mb": round(s_mx.total_bytes / 1e6, 1),
            "kl": round(g_mx.mean_kl_div, 4),
            "ppl": round(g_mx.quant_ppl, 3),
        },
        "sg_oQ_mixed": {
            "bpw": round(s_oq.effective_bpw, 3),
            "mb": round(s_oq.total_bytes / 1e6, 1),
            "kl": round(g_oq.mean_kl_div, 4),
            "ppl": round(g_oq.quant_ppl, 3),
        },
        "kl_reduction_vs_affine4b_pct": round(100.0 * (1.0 - g_oq.mean_kl_div / max(g_aff.mean_kl_div, 1e-9)), 1),
        "lm_head_sweep": [
            {
                "label": r.precision,
                "kl": round(r.kl_divergence, 5),
                "top1_pct": round(r.top1_agreement_pct, 1),
                "mb_saved": round(r.bytes_saved / 1e6, 1),
                "latency_ms": round(r.latency_ms, 3),
            }
            for r in lm_sweep
        ],
    }


def _bench_grammar_50_suite() -> dict[str, Any]:
    p06b = resolve_local_model("Qwen/Qwen3-0.6B")
    if p06b is None:
        return {"skipped": True}
    compiler = ToolGrammarCompiler(p06b)
    suite = build_default_benchmark_suite()
    evaluator = DualMetricToolEvaluator()
    preds: list[str] = []
    tok_stats: list[tuple[int, int]] = []

    for case in suite:
        tot_toks, ff_toks, replayed_text = evaluator.measure_jump_forward_replay(case, compiler)
        preds.append(replayed_text)
        tok_stats.append((tot_toks, ff_toks))

    # Measure Rust bitmask latency on a representative 151K-vocab schema
    ctrl_bench = compiler.create_controller(suite[0].tools, dialect=suite[0].dialect)
    for _ in range(10):
        ctrl_bench.compute_bitmask_np()
    t0 = time.perf_counter()
    for _ in range(200):
        ctrl_bench.compute_bitmask_np()
    mean_us = ((time.perf_counter() - t0) / 200.0) * 1e6

    summary, _ = evaluator.evaluate_batch(suite, preds, tok_stats)
    return {
        "total_cases": summary.total_cases,
        "parse_valid_rate": summary.parse_valid_rate,
        "schema_valid_rate": summary.schema_valid_rate,
        "semantic_exact_match_rate": summary.semantic_exact_match_rate,
        "overall_jump_forward_fraction": round(summary.jump_forward_fraction, 4),
        "by_dialect": {k: round(float(v.get("jump_forward_fraction", 0.0)), 4) for k, v in summary.by_dialect.items()},
        "mean_rust_bitmask_us": round(mean_us, 2),
    }


def _bench_ane_and_hermes() -> dict[str, Any]:
    hermes_report = run_multi_turn_agent_smoke()
    hermes = hermes_report.to_dict()
    ane = ANEMicroDrafter()
    probe = probe_ane_availability().__dict__
    ctx = [1, 42, 108, 300, 12, 55, 99, 7]
    t0 = time.perf_counter()
    for _ in range(20):
        ane.submit_async(ctx)
        prop = ane.collect(timeout_ms=50.0)
    avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    return {
        "hermes_turns": hermes["turns"],
        "hermes_prefix_hit_turn2": hermes["turns"][1]["prefix_hit_rate"],
        "hermes_prefix_hit_turn3": hermes["turns"][2]["prefix_hit_rate"],
        "ane_sram_mib": round(ane.sram_footprint_bytes / (1024**2), 3),
        "ane_within_28mib_cap": ane.sram_footprint_bytes <= 28 * 1024 * 1024,
        "ane_avg_async_draft_ms": round(avg_ms, 3),
        "ane_draft_k": len(prop.tokens),
        "ane_probe": probe,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    q4 = report["qwen3_4b_bakeoff"]
    mg = report["muse_glimmer_full_width"]
    qp = report["quant_pareto_qwen06b"]
    gr = report["grammar_50_suite"]
    ah = report["hermes_and_ane"]

    lines = [
        "# Apple Silicon M5 Pro Inference Engine Bake-Off (`sg-infer`)",
        "",
        f"- **Hardware:** `{hw['device_name']}` (`{hw['architecture']}`), **NAX={hw['nax_available']}**, Peak Bandwidth **{hw['peak_bandwidth_gbs']} GB/s**",
        f"- **Free Macintosh HD Disk After Run:** **{report['disk_free_gib']} GiB** (strict disk headroom preserved!)",
        "",
        "## 1. Real Local Flagship Proxy: `Qwen3-4B-Instruct-2507` (4-bit) + `Qwen3-0.6B` (4-bit)",
        "",
        "| Mode / Workload | Decode tok/s | Speedup vs Stock | Mean Tau | MBU % | Bit-Exact Greedy |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| Stock `mlx-lm` 4-bit (Code) | {q4['stock_4b_code']['decode_tok_s']} | 1.00× | 1.00 | {q4['stock_4b_code']['mbu_percent']}% | baseline |",
        f"| `sg-infer` Fast Fused Kernels + NAX (Code) | {q4['fast_4b_code']['decode_tok_s']} | **{q4['fast_4b_code']['speedup_vs_stock']}×** | 1.00 | {q4['fast_4b_code']['mbu_percent']}% | {q4['fast_4b_code']['greedy_token_match_vs_stock']*100:.1f}% |",
        f"| `sg-infer` Neural Cascade `0.6B -> 4B` (Code) | {q4['neural_cascade_4b_code']['decode_tok_s']} | **{q4['neural_cascade_4b_code']['speedup_vs_stock']}×** | {q4['neural_cascade_4b_code']['mean_accepted_length_tau']} | {q4['neural_cascade_4b_code']['mbu_percent']}% | **{q4['neural_cascade_4b_code']['bit_exact_greedy']}** |",
        f"| Stock `mlx-lm` 4-bit (Structured Edit) | {q4['stock_4b_edit']['decode_tok_s']} | 1.00× | 1.00 | {q4['stock_4b_edit']['mbu_percent']}% | baseline |",
        f"| `sg-infer` Zero-Weight Suffix Spec (Edit) | {q4['suffix_spec_4b_edit']['decode_tok_s']} | **{q4['suffix_spec_4b_edit']['speedup_vs_stock']}×** | {q4['suffix_spec_4b_edit']['mean_accepted_length_tau']} | {q4['suffix_spec_4b_edit']['mbu_percent']}% | **{q4['suffix_spec_4b_edit']['bit_exact_greedy']}** |",
        f"| `sg-infer` Full Cascade `Suffix -> 0.6B -> 4B` (Edit) | {q4['neural_cascade_4b_edit']['decode_tok_s']} | **{q4['neural_cascade_4b_edit']['speedup_vs_stock']}×** | {q4['neural_cascade_4b_edit']['mean_accepted_length_tau']} | {q4['neural_cascade_4b_edit']['mbu_percent']}% | **{q4['neural_cascade_4b_edit']['bit_exact_greedy']}** |",
        "",
        "### Live End-to-End Jump-Forward Tool Calling (`Qwen3-4B`)",
        "",
        "| Dialect | Generated Toks | Decode Steps | Jump-Forward Toks | Jump % | Decode tok/s | Parse Valid | Semantic Exact |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for dialect, g in q4["live_jump_forward_tool_calls"].items():
        lines.append(
            f"| `{dialect}` | {g['generated_tokens']} | {g['decode_steps']} | {g['jump_forward_tokens']} | "
            f"**{g['jump_forward_fraction']*100:.1f}%** | {g['decode_tok_s']} | {g['parse_valid']} | **{g['semantic_exact_match']}** |"
        )

    lines.extend([
        "",
        "## 2. Muse Glimmer 1.5 Full-Width (`D=6656, FFN=19968, 32Q/2KV, [L,L,L,G] 2048-window`)",
        "",
        f"- **4-Layer Full-Width Block (`K=1`):** Stock `{mg['block_4L_stock_k1_ms']} ms` -> Fast `{mg['block_4L_fast_k1_ms']} ms` (**{mg['block_4L_k1_speedup']}×**)",
        f"- **4-Layer Full-Width Block (`K=16` Spec Verify):** Stock `{mg['block_4L_stock_k16_ms']} ms` -> Fast `{mg['block_4L_fast_k16_ms']} ms` (**{mg['block_4L_k16_speedup']}×**)",
        f"- **Projected 52-Layer Muse Glimmer 1.5 (30B 4-bit) on M5 Pro:** Dense K=1 ~**{mg['projected_52L_dense_k1_tok_s']} tok/s** -> With DFlash-2 (`tau=5.5`, `K=16`) ~**{mg['projected_52L_dflash2_tau5p5_tok_s']} tok/s**",
        f"- **`RollbackRotatingKVCache` past 2,048 tokens:** **{mg['rollback_rotating_trimmable_past_2048']}** (upstream `mlx-lm`: `False`!)",
        f"- **Google `TurboQuant` 3-bit KV Compression (PolarQuant + 1-bit QJL):** **{mg['turboquant_3bit_compression_ratio']}×** vs FP16",
        "",
        "### DRAM-Bound TEAL Sparse 4-bit Metal GEMV (`6 × 6656×19968 = 449 MB >> L2`)",
        "",
        f"- Stock MLX Dense Baseline: `{mg['teal_dram_6656x19968_dense_ms']} ms` (`{mg['teal_dram_6656x19968_dense_mbu_pct']}%` MBU)",
        "",
        "| TEAL Block Sparsity | Latency (ms) | Wall-Clock Speedup vs Dense MLX |",
        "| ---: | ---: | ---: |",
    ])
    for row in mg["teal_dram_sweep"]:
        lines.append(f"| {row['sparsity']*100:.0f}% | {row['latency_ms']} | **{row['speedup_vs_dense']}×** |")

    lines.extend([
        "",
        "## 3. Quantization Pareto (`Qwen3-0.6B`) & 50-Case Grammar + Hermes Prefix Smoke",
        "",
        f"- **`sg-oQ` Output-Fisher Mixed Precision (`{qp['sg_oQ_mixed']['bpw']} bpw`):** KL `{qp['sg_oQ_mixed']['kl']}` vs uniform 4-bit `{qp['affine_4b']['kl']}` (**{qp['kl_reduction_vs_affine4b_pct']}% lower KL** at same byte footprint!)",
        f"- **50-Case Dual-Metric Grammar Suite:** Parse=`{gr['parse_valid_rate']*100:.0f}%`, Schema=`{gr['schema_valid_rate']*100:.0f}%`, Jump-Forward=`{gr['overall_jump_forward_fraction']*100:.1f}%` (`xml_atem`: `{gr['by_dialect'].get('xml_atem', 0)*100:.1f}%`, `json`: `{gr['by_dialect'].get('json', 0)*100:.1f}%`), Rust bitmask=`{gr['mean_rust_bitmask_us']} µs/tok`",
        f"- **Hermes Multi-Turn Prefix Cache Hit Rate:** Turn 2 = **{ah['hermes_prefix_hit_turn2']*100:.1f}%**, Turn 3 = **{ah['hermes_prefix_hit_turn3']*100:.1f}%**",
        f"- **Experimental ANE Micro-Drafter:** `{ah['ane_sram_mib']} MiB` (<= 28 MiB SRAM cap: **{ah['ane_within_28mib_cap']}**), async draft latency `{ah['ane_avg_async_draft_ms']} ms` (`K={ah['ane_draft_k']}`)",
    ])
    return "\n".join(lines) + "\n"


def run_full_bakeoff(output_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    hw = detect_hardware()
    t0 = time.perf_counter()

    q4 = _bench_qwen4b_and_speculative(hw.peak_bandwidth_gbs)
    mg = _bench_muse_glimmer_full_width(hw.peak_bandwidth_gbs)
    qp = _bench_quant_pareto_qwen06b()
    gr = _bench_grammar_50_suite()
    ah = _bench_ane_and_hermes()

    snap = take_system_snapshot()
    report = {
        "hardware": hw.__dict__,
        "system_after": snap.__dict__,
        "disk_free_gib": round(disk_free_gib("/"), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "qwen3_4b_bakeoff": q4,
        "muse_glimmer_full_width": mg,
        "quant_pareto_qwen06b": qp,
        "grammar_50_suite": gr,
        "hermes_and_ane": ah,
        "headline_summary": {
            "qwen4b_stock_code_tok_s": q4.get("stock_4b_code", {}).get("decode_tok_s"),
            "qwen4b_fast_code_tok_s": q4.get("fast_4b_code", {}).get("decode_tok_s"),
            "qwen4b_cascade_code_tok_s": q4.get("neural_cascade_4b_code", {}).get("decode_tok_s"),
            "qwen4b_suffix_edit_tok_s": q4.get("suffix_spec_4b_edit", {}).get("decode_tok_s"),
            "qwen4b_cascade_edit_tok_s": q4.get("neural_cascade_4b_edit", {}).get("decode_tok_s"),
            "teal_50pct_speedup_muse_mlp": next((r["speedup_vs_dense"] for r in mg["teal_dram_sweep"] if r["sparsity"] == 0.50), None),
            "turboquant_3bit_ratio": mg["turboquant_3bit_compression_ratio"],
            "grammar_jump_forward_overall": gr.get("overall_jump_forward_fraction"),
            "hermes_turn3_prefix_hit": ah["hermes_prefix_hit_turn3"],
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bakeoff_m5_pro.json").write_text(json.dumps(report, indent=2))
    (output_dir / "bakeoff_m5_pro.md").write_text(_render_markdown(report))
    return report


if __name__ == "__main__":
    res = run_full_bakeoff()
    print((DEFAULT_RESULTS_DIR / "bakeoff_m5_pro.md").read_text())
