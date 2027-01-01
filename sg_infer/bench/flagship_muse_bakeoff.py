"""Real Flagship Apple M5 Pro Bake-Off: Meta Muse-Glimmer-1.5-30B (4-bit MLX) + Official DFlash-2.

Benchmarks the real 30B dense multimodal flagship on Apple M5 Pro (48 GB, 307 GB/s, NAX=True):
  1. Stock `mlx-lm` 4-bit baseline (Cold Prefill 512/2048/4096 TTFT & NAX TFLOPS, Decode tok/s, ITL, MBU %).
  2. `sg-infer` `FastMuseGlimmerModel` (folded CenteredRMSNorm, fused QKVG + GateUp, Metal ops, wired RAM).
  3. `sg-infer` + Official Meta `DFlash-2` (`Muse-Glimmer-1.5-30B-INT4-assistant`, lossless MLX 4-bit):
     - Auto-calibrates target hidden-state tap indexing `(1,13,25,37,49)` vs `(0,12,24,36,48)` on real acceptance rate.
     - General coding prompt, structured edit cascade (`Suffix -> DFlash-2 -> 30B`), AND long-context >2,100 tokens
       proving `RollbackRotatingKVCache` runs losslessly past Muse Glimmer's 2,048 sliding-window boundary!
     - Verifies 100.0% bit-exact greedy parity against unspeculated 30B decode!
  4. Native `XML_ATEM` Jump-Forward Tool Calling (`llguidance`) with `01-calls` Parse / Schema / Semantic EM.
  5. Real 52-Layer Closed-Loop TEAL Sparse 4-bit Metal GEMV (`N=6656, K=19968`, 75 MB/layer `down_proj`)
     measuring real 30B end-to-end decode tok/s vs Perplexity / KL Pareto!
  6. Multi-turn `RadixPrefixCache` Cold vs Warm TTFT on 30B Muse Glimmer.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_lm

from sg_infer.bench.telemetry import (
    disk_free_gib,
    model_parameter_bytes,
    set_optimal_wired_limit,
    take_system_snapshot,
)
from sg_infer.config import DEFAULT_RESULTS_DIR, DEFAULT_STAGE_DIR, detect_hardware
from sg_infer.engine.cache import RollbackRotatingKVCache, make_rollback_cache
from sg_infer.engine.grammar import (
    ToolGrammarCompiler,
    parse_tool_calls,
    validate_tool_call_schema,
)
from sg_infer.engine.kernels.teal_calibrator import (
    apply_teal_to_model,
    calibrate_model_teal_thresholds,
)
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.quant.pipeline import evaluate_quant_gate
from sg_infer.engine.speculative import (
    RidgeAdaptiveController,
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
)
from sg_infer.engine.speculative.dflash_loader import load_muse_dflash_assistant
from sg_infer.server.app import _extract_prompt_kv_blocks, _restore_prompt_cache_from_blocks
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.types import StepTelemetry

DEFAULT_MUSE_DIR = DEFAULT_STAGE_DIR / "lmstudio-community--Muse-Glimmer-1.5-30B-MLX-4bit"
DEFAULT_DFLASH_INT4_DIR = DEFAULT_STAGE_DIR / "meta-models--Muse-Glimmer-1.5-30B-INT4-assistant"
DEFAULT_DFLASH_BF16_DIR = DEFAULT_STAGE_DIR / "meta-models--Muse-Glimmer-1.5-30B-assistant"


def _sync_clear() -> None:
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


def _format_muse_prompt(tok: Any, system: str, user: str) -> list[int]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok.encode(rendered)
    except Exception:
        return tok.encode(f"System: {system}\nUser: {user}\nAssistant:\n")


def _bench_prefill_ttft(model: Any, tok: Any, ctx_lengths: tuple[int, ...], n_params: int) -> list[dict[str, Any]]:
    base_unit = (
        "Apple M5 Pro embeds dedicated Neural Accelerators inside every GPU core exposed via Metal 4 TensorOps, "
        "accelerating prefill and speculative block verification while unified memory bandwidth governs batch=1 decode. "
    )
    unit_ids = tok.encode(base_unit)
    rows: list[dict[str, Any]] = []
    prefix_cache = RadixPrefixCache(block_size=256, max_ram_bytes=4 * 1024**3)

    for ctx in ctx_lengths:
        prompt = (unit_ids * ((ctx // max(len(unit_ids), 1)) + 2))[:ctx]
        # Chunked cold prefill (1024 tokens/chunk avoids huge [1, 4096, 202048] full-vocab logits buffer!)
        cache = make_rollback_cache(model, mode="rollback", max_spec_tokens=16)
        mx.synchronize()
        t0 = time.perf_counter()
        pos = 0
        chunk_sz = 1024
        last = None
        while pos < len(prompt):
            end = min(pos + chunk_sz, len(prompt))
            chunk_arr = mx.array([prompt[pos:end]], dtype=mx.int32)
            out = model(chunk_arr, cache=cache)
            last = out[0, -1, :]
            mx.eval(last)
            del out
            pos = end
        mx.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        cold_tok_s = ctx / (cold_ms / 1000.0)
        est_tflops = (2.0 * n_params * ctx / 1e12) / (cold_ms / 1000.0)

        # Save complete blocks to RadixPrefixCache (supports heterogeneous sliding + global Muse layers!)
        n_full_blocks = len(prompt) // 256
        n_block_tokens = n_full_blocks * 256
        blocks = _extract_prompt_kv_blocks(cache, n_block_tokens, block_size=256)
        del cache, last
        _sync_clear()
        if blocks and n_full_blocks > 0:
            prefix_cache.insert_prefix(prompt[:n_block_tokens], blocks)

        # Warm multi-turn append (32 new tokens on top of cached prefix)
        suffix = unit_ids[:32]
        warm_prompt = prompt[:n_block_tokens] + suffix
        match = prefix_cache.match_prefix(warm_prompt)
        warm_ms = cold_ms
        hit_rate = 0.0
        if match.matched_tokens > 0 and match.kv_blocks:
            warm_cache = _restore_prompt_cache_from_blocks(
                match.kv_blocks,
                lambda: make_rollback_cache(model, mode="rollback", max_spec_tokens=16),
                block_size=256,
            )
            uncached = warm_prompt[match.matched_tokens :]
            mx.synchronize()
            t1 = time.perf_counter()
            u_pos = 0
            while u_pos < len(uncached):
                u_end = min(u_pos + chunk_sz, len(uncached))
                w_out = model(mx.array([uncached[u_pos:u_end]], dtype=mx.int32), cache=warm_cache)
                mx.eval(w_out[0, -1, :])
                del w_out
                u_pos = u_end
            mx.synchronize()
            warm_ms = (time.perf_counter() - t1) * 1000.0
            hit_rate = match.matched_tokens / len(warm_prompt)
            del warm_cache

        rows.append(
            {
                "ctx_len": ctx,
                "cold_ttft_ms": round(cold_ms, 2),
                "cold_prefill_tok_s": round(cold_tok_s, 1),
                "est_nax_tflops": round(est_tflops, 2),
                "warm_prefix_hit_rate": round(hit_rate, 4),
                "warm_ttft_ms": round(warm_ms, 2),
                "ttft_speedup": round(cold_ms / max(warm_ms, 0.01), 2),
            }
        )
        _sync_clear()
    return rows


def run_flagship_muse_bakeoff(
    muse_dir: Path = DEFAULT_MUSE_DIR,
    dflash_dir: Path = DEFAULT_DFLASH_INT4_DIR,
    output_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    hw = detect_hardware()
    set_optimal_wired_limit(0.90)
    t_all0 = time.perf_counter()

    if not muse_dir.exists():
        raise FileNotFoundError(f"Muse Glimmer 1.5 MLX 4-bit dir not found: {muse_dir}")

    print(f"[1/6] Loading stock Muse-Glimmer-1.5-30B-MLX-4bit from {muse_dir} ...", flush=True)
    t_load0 = time.perf_counter()
    stock_model, tok = mlx_lm.load(str(muse_dir))
    mx.eval(stock_model.parameters())
    load_s = time.perf_counter() - t_load0
    stock_bytes = model_parameter_bytes(stock_model)
    eos_ids = list(getattr(tok, "eos_token_ids", []) or ([tok.eos_token_id] if tok.eos_token_id is not None else []))
    print(f"      Loaded in {load_s:.2f}s | Weights: {stock_bytes / (1024**3):.2f} GiB", flush=True)

    code_ids = _format_muse_prompt(
        tok,
        "You are a concise Apple Silicon systems engineer. Reply directly with clean code and no filler.",
        "Write a Python LRU cache class using OrderedDict with get, put, and hit_rate methods.",
    )
    edit_ids = _format_muse_prompt(
        tok,
        "Output ONLY the exact JSON below with port changed from 8080 to 9090 and all other fields identical.",
        '{"engine":"sg-infer","hardware":"apple-m5-pro","metal":4,"nax":true,'
        '"host":"127.0.0.1","port":8080,"quant":{"mode":"sg-oQ","bpw":4.25,"lm_head":6},'
        '"kv":{"mode":"rollback-q4","window":2048,"spec_k":16},"spec":{"tier0":"suffix","tier1":"dflash2"}}',
    )

    # Warmup stock 30B
    _ = autoregressive_generate(stock_model, code_ids, max_tokens=8, temp=0.0, eos_token_ids=eos_ids)
    mx.synchronize()

    # 1. Stock mlx-lm baseline (code + edit)
    print("[2/6] Benchmarking stock mlx-lm 30B baseline ...", flush=True)
    tel_stock_code = StepTelemetry(model_bytes_per_pass=stock_bytes)
    stock_code = autoregressive_generate(
        stock_model, code_ids, max_tokens=64, temp=0.0, eos_token_ids=eos_ids, telemetry=tel_stock_code
    )
    tel_stock_edit = StepTelemetry(model_bytes_per_pass=stock_bytes)
    _ = autoregressive_generate(
        stock_model, edit_ids, max_tokens=80, temp=0.0, eos_token_ids=eos_ids, telemetry=tel_stock_edit
    )
    print(
        f"      Stock 30B Code: {tel_stock_code.decode_tok_s:.2f} tok/s "
        f"(MBU {tel_stock_code.mbu_percent(hw.peak_bandwidth_gbs):.1f}%) | "
        f"Edit: {tel_stock_edit.decode_tok_s:.2f} tok/s",
        flush=True,
    )

    # 2. Upgrade to FastMuseGlimmerModel (in-place weight reuse, zero extra 16GB copy!)
    print("[3/6] Upgrading to FastMuseGlimmerModel (folded norms, fused QKVG + GateUp, Metal ops) ...", flush=True)
    fast_model = optimize_muse_glimmer(stock_model, use_dual_path=False, use_teal=False)
    del stock_model
    _sync_clear()
    mx.eval(fast_model.parameters())
    fast_bytes = model_parameter_bytes(fast_model)

    # Warmup fast 30B
    _ = autoregressive_generate(
        fast_model,
        code_ids,
        max_tokens=8,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
    )
    mx.synchronize()

    tel_fast_code = StepTelemetry(model_bytes_per_pass=fast_bytes)
    fast_code = autoregressive_generate(
        fast_model,
        code_ids,
        max_tokens=64,
        temp=0.0,
        eos_token_ids=eos_ids,
        telemetry=tel_fast_code,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
    )
    fast_edit = autoregressive_generate(
        fast_model,
        edit_ids,
        max_tokens=80,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
    )
    fast_vs_stock_match = sum(a == b for a, b in zip(stock_code.tokens, fast_code.tokens)) / max(
        len(stock_code.tokens), 1
    )
    print(
        f"      Fast 30B Code: {tel_fast_code.decode_tok_s:.2f} tok/s "
        f"({tel_fast_code.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6):.3f}x vs stock, "
        f"MBU {tel_fast_code.mbu_percent(hw.peak_bandwidth_gbs):.1f}%, match={fast_vs_stock_match*100:.1f}%)",
        flush=True,
    )

    # Prefill & Warm RadixPrefixCache TTFT sweep (512, 2048, 4096)
    prefill_rows = _bench_prefill_ttft(fast_model, tok, (512, 2048, 4096), n_params=28_000_000_000)

    # 3. Official Meta DFlash-2 Speculative Decoding + Suffix Cascade + >2,048 Sliding-Window Proof!
    dflash_results: dict[str, Any] = {"available": False}
    active_dflash_dir = dflash_dir if dflash_dir.exists() else DEFAULT_DFLASH_BF16_DIR
    if active_dflash_dir.exists():
        print(f"[4/6] Loading Official Meta DFlash-2 from {active_dflash_dir} ...", flush=True)
        t_df0 = time.perf_counter()
        drafter = load_muse_dflash_assistant(
            active_dflash_dir,
            target_model=fast_model,
            quantize_bits=4,
            group_size=128 if "INT4" in active_dflash_dir.name else 64,
            strict=True,
            fuse_projections=True,
        )
        mx.eval(drafter.parameters())
        df_load_s = time.perf_counter() - t_df0
        df_bytes = model_parameter_bytes(drafter)
        print(f"      DFlash-2 loaded in {df_load_s:.2f}s | {df_bytes / (1024**3):.3f} GiB", flush=True)

        # Calibrate exact target hidden-state tap indexing (0-indexed [1,13,25,37,49] vs shifted [0,12,24,36,48])
        tap_candidates = {
            "meta_exact_1_13_25_37_49": [1, 13, 25, 37, 49],
            "shifted_0_12_24_36_48": [0, 12, 24, 36, 48],
        }
        tap_probe: dict[str, Any] = {}
        best_tap_name = "meta_exact_1_13_25_37_49"
        best_tau = -1.0
        for name, taps in tap_candidates.items():
            orch_probe = SpeculativeOrchestrator(
                target_model=fast_model,
                neural_drafter=drafter,
                tap_layer_indices=taps,
                controller=RidgeAdaptiveController(initial_k=15, max_k=15, parallel_draft=True),
                max_spec_tokens=15,
            )
            pres = orch_probe.generate(
                code_ids,
                max_tokens=32,
                temp=0.0,
                eos_token_ids=eos_ids,
                cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
            )
            tau = pres.telemetry.mean_accepted_length
            tap_probe[name] = {
                "taps": taps,
                "mean_tau": round(tau, 3),
                "decode_tok_s": round(pres.telemetry.decode_tok_s, 2),
                "bit_exact": pres.tokens == fast_code.tokens[: len(pres.tokens)],
            }
            print(f"      Tap probe {name}: tau={tau:.2f}, tok/s={pres.telemetry.decode_tok_s:.2f}", flush=True)
            if tau > best_tau:
                best_tau = tau
                best_tap_name = name

        best_taps = tap_candidates[best_tap_name]

        # Full DFlash-2 benchmark on coding prompt (64 tokens, fast_greedy=True zero-bubble async pipeline)
        orch_dflash = SpeculativeOrchestrator(
            target_model=fast_model,
            neural_drafter=drafter,
            tap_layer_indices=best_taps,
            controller=RidgeAdaptiveController(initial_k=15, max_k=15, parallel_draft=True),
            max_spec_tokens=15,
            fast_greedy=True,
        )
        tel_df_code = StepTelemetry(model_bytes_per_pass=fast_bytes)
        df_code = orch_dflash.generate(
            code_ids,
            max_tokens=64,
            temp=0.0,
            eos_token_ids=eos_ids,
            telemetry=tel_df_code,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )

        # Cascade: Suffix -> Official DFlash-2 -> 30B Target on structured edit (80 tokens)
        orch_cascade = SpeculativeOrchestrator(
            target_model=fast_model,
            neural_drafter=drafter,
            suffix_drafter=SuffixPromptDrafter(min_n=3, max_n=12),
            tap_layer_indices=best_taps,
            controller=RidgeAdaptiveController(initial_k=15, max_k=15, parallel_draft=True),
            max_spec_tokens=15,
            min_suffix_draft=3,
            fast_greedy=True,
        )
        tel_df_edit = StepTelemetry(model_bytes_per_pass=fast_bytes)
        df_edit = orch_cascade.generate(
            edit_ids,
            max_tokens=80,
            temp=0.0,
            eos_token_ids=eos_ids,
            telemetry=tel_df_edit,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )

        # Long-Context >2,048 Sliding Window Proof (2,120-token prompt -> RollbackRotatingKVCache + DFlash-2!)
        filler = tok.encode(
            "In Apple Silicon M5 Pro unified memory architectures, sliding-window layers cap KV memory at 2048 tokens "
            "while global layers retain long-range dependencies across 1M context. "
        )
        long_prompt = (filler * ((2120 // max(len(filler), 1)) + 2))[:2120] + code_ids[-24:]
        long_ar = autoregressive_generate(
            fast_model,
            long_prompt,
            max_tokens=32,
            temp=0.0,
            eos_token_ids=eos_ids,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )
        long_cache = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16)
        tel_long = StepTelemetry(model_bytes_per_pass=fast_bytes)
        long_df = orch_dflash.generate(
            long_prompt,
            max_tokens=32,
            temp=0.0,
            eos_token_ids=eos_ids,
            telemetry=tel_long,
            cache=long_cache,
        )
        assert isinstance(long_cache[0], RollbackRotatingKVCache)

        eff_code_gbs = (tel_df_code.decode_tok_s * fast_bytes) / 1e9
        eff_edit_gbs = (tel_df_edit.decode_tok_s * fast_bytes) / 1e9

        dflash_results = {
            "available": True,
            "checkpoint": active_dflash_dir.name,
            "load_s": round(df_load_s, 2),
            "drafter_gib": round(df_bytes / (1024**3), 3),
            "tap_probe": tap_probe,
            "selected_taps": best_taps,
            "code_64tok": {
                **tel_df_code.to_dict(hw.peak_bandwidth_gbs),
                "speedup_vs_stock": round(tel_df_code.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6), 3),
                "effective_bw_gbs": round(eff_code_gbs, 1),
                "effective_mbu_pct": round(100.0 * eff_code_gbs / hw.peak_bandwidth_gbs, 1),
                "bit_exact_greedy": df_code.tokens == fast_code.tokens,
            },
            "edit_cascade_80tok": {
                **tel_df_edit.to_dict(hw.peak_bandwidth_gbs),
                "speedup_vs_stock": round(tel_df_edit.decode_tok_s / max(tel_stock_edit.decode_tok_s, 1e-6), 3),
                "effective_bw_gbs": round(eff_edit_gbs, 1),
                "effective_mbu_pct": round(100.0 * eff_edit_gbs / hw.peak_bandwidth_gbs, 1),
                "bit_exact_greedy": df_edit.tokens == fast_edit.tokens,
                "tier_counts": df_edit.tier_counts,
            },
            "past_2048_window_proof": {
                "prompt_tokens": len(long_prompt),
                "trimmable_past_2048": long_cache[0].is_trimmable(),
                "decode_tok_s": round(tel_long.decode_tok_s, 2),
                "mean_tau": round(tel_long.mean_accepted_length, 3),
                "bit_exact_greedy": long_df.tokens == long_ar.tokens,
            },
        }
        print(
            f"      DFlash-2 Code: {tel_df_code.decode_tok_s:.2f} tok/s "
            f"({dflash_results['code_64tok']['speedup_vs_stock']}x vs stock, tau={tel_df_code.mean_accepted_length:.2f}, "
            f"exact={dflash_results['code_64tok']['bit_exact_greedy']}) | "
            f"Edit Cascade: {tel_df_edit.decode_tok_s:.2f} tok/s ({dflash_results['edit_cascade_80tok']['speedup_vs_stock']}x) | "
            f"Past-2048 Exact: {dflash_results['past_2048_window_proof']['bit_exact_greedy']}",
            flush=True,
        )
        del drafter
        _sync_clear()

    # 4. Native XML_ATEM Jump-Forward Tool Calling on Real 30B Muse Glimmer 1.5
    print("[5/6] Benchmarking Native XML_ATEM Jump-Forward Tool Calling on 30B Muse Glimmer ...", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read lines from a file on disk.",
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
    ctrl_xml = compiler.create_controller(tools, dialect="xml_atem", allow_parallel=False)
    tool_ids = _format_muse_prompt(
        tok,
        "You have tool read_file(path, start_line, end_line). Emit ONLY an <atem:function_calls> XML block.",
        "Read lines 1 to 40 of /workspace/sg-infer/pyproject.toml.",
    )
    tel_xml = StepTelemetry(model_bytes_per_pass=fast_bytes)
    orch_xml = SpeculativeOrchestrator(
        target_model=fast_model,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
        max_spec_tokens=8,
    )
    xml_res = orch_xml.generate(
        tool_ids,
        max_tokens=96,
        temp=0.0,
        eos_token_ids=eos_ids,
        grammar_controller=ctrl_xml,
        telemetry=tel_xml,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
    )
    xml_text = tok.decode(xml_res.tokens)
    parsed_xml = parse_tool_calls(xml_text, dialect="xml_atem")
    schema_ok = len(parsed_xml) == 1 and validate_tool_call_schema(parsed_xml[0], tools)[0]
    sem_ok = (
        schema_ok
        and parsed_xml[0].name == "read_file"
        and parsed_xml[0].arguments.get("path") == "/workspace/sg-infer/pyproject.toml"
        and parsed_xml[0].arguments.get("start_line") == 1
        and parsed_xml[0].arguments.get("end_line") == 40
    )
    tool_result = {
        "dialect": "xml_atem",
        "generated_tokens": len(xml_res.tokens),
        "decode_steps": tel_xml.decode_steps,
        "jump_forward_tokens": tel_xml.jump_forward_tokens,
        "jump_forward_fraction": round(tel_xml.jump_forward_tokens / max(len(xml_res.tokens), 1), 4),
        "decode_tok_s": round(tel_xml.decode_tok_s, 2),
        "speedup_vs_stock": round(tel_xml.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6), 3),
        "parse_valid": len(parsed_xml) == 1,
        "schema_valid": schema_ok,
        "semantic_exact_match": sem_ok,
        "output_preview": xml_text[:220],
    }
    print(
        f"      XML_ATEM Tool Call: {tel_xml.decode_tok_s:.2f} tok/s ({tool_result['speedup_vs_stock']}x vs stock), "
        f"JF={tool_result['jump_forward_fraction']*100:.1f}%, Parse={tool_result['parse_valid']}, "
        f"Schema={schema_ok}, SemanticEM={sem_ok} | raw={xml_text!r}",
        flush=True,
    )

    # 5. Real 52-Layer TEAL Sparse 4-bit Metal GEMV on REAL 30B Muse Glimmer (75 MB/layer down_proj!)
    print("[6/6] Calibrating & Benchmarking 52-Layer TEAL Sparse 4-bit Metal GEMV on Real 30B Muse Glimmer ...", flush=True)
    cal_batches = [mx.array([code_ids[:96]], dtype=mx.int32), mx.array([edit_ids[:96]], dtype=mx.int32)]
    eval_batches = [mx.array([code_ids[:64]], dtype=mx.int32)]

    # Capture dense logits once for KL/PPL comparison (avoid keeping 2 copies of 30B model in RAM!)
    dense_eval_logits = fast_model(eval_batches[0])
    mx.eval(dense_eval_logits)

    class _RefModel:
        def __call__(self, x):
            return dense_eval_logits[:, : x.shape[1], :]

    teal_rows: list[dict[str, Any]] = [
        {
            "target_sparsity": 0.0,
            "decode_tok_s": round(tel_fast_code.decode_tok_s, 2),
            "speedup_vs_dense": 1.0,
            "kl_vs_dense": 0.0,
            "top1_pct": 100.0,
        }
    ]
    for sp_target in (0.35, 0.45):
        thresholds = calibrate_model_teal_thresholds(
            fast_model,
            cal_batches,
            target_sparsity=sp_target,
            block_size=64,
            metric="rms",
            target_projections=("down_proj",),
            closed_loop_passes=2,
        )
        apply_teal_to_model(fast_model, thresholds, keep_dense=True, metric="rms", force_sparse_kernel=True)
        mx.eval(fast_model.parameters())
        # Warmup sparse kernel
        _ = autoregressive_generate(
            fast_model,
            code_ids,
            max_tokens=8,
            temp=0.0,
            eos_token_ids=eos_ids,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )
        mx.synchronize()
        tel_sp = StepTelemetry(model_bytes_per_pass=fast_bytes)
        _ = autoregressive_generate(
            fast_model,
            code_ids,
            max_tokens=48,
            temp=0.0,
            eos_token_ids=eos_ids,
            telemetry=tel_sp,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )
        gate = evaluate_quant_gate(_RefModel(), fast_model, eval_batches)
        sp_speedup = tel_sp.decode_tok_s / max(tel_fast_code.decode_tok_s, 1e-6)
        teal_rows.append(
            {
                "target_sparsity": sp_target,
                "decode_tok_s": round(tel_sp.decode_tok_s, 2),
                "speedup_vs_dense": round(sp_speedup, 3),
                "kl_vs_dense": round(gate.mean_kl_div, 5),
                "top1_pct": round(gate.top1_agreement_pct, 2),
            }
        )
        print(
            f"      30B TEAL {sp_target*100:.0f}%: {tel_sp.decode_tok_s:.2f} tok/s "
            f"({sp_speedup:.3f}x vs dense), KL={gate.mean_kl_div:.4f}, Top-1={gate.top1_agreement_pct:.1f}%",
            flush=True,
        )

    snap = take_system_snapshot()
    report = {
        "hardware": hw.__dict__,
        "model": muse_dir.name,
        "weights_gib": round(fast_bytes / (1024**3), 3),
        "load_s": round(load_s, 2),
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "disk_free_gib": round(disk_free_gib("/"), 2),
        "system_after": snap.__dict__,
        "stock_30b_code": tel_stock_code.to_dict(hw.peak_bandwidth_gbs),
        "stock_30b_edit": tel_stock_edit.to_dict(hw.peak_bandwidth_gbs),
        "fast_30b_code": {
            **tel_fast_code.to_dict(hw.peak_bandwidth_gbs),
            "speedup_vs_stock": round(tel_fast_code.decode_tok_s / max(tel_stock_code.decode_tok_s, 1e-6), 3),
            "token_match_vs_stock": round(fast_vs_stock_match, 4),
        },
        "prefill_and_prefix_cache": prefill_rows,
        "dflash2_official": dflash_results,
        "xml_atem_jump_forward": tool_result,
        "teal_52L_30b_pareto": teal_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "flagship_muse_glimmer_m5_pro.json").write_text(json.dumps(report, indent=2))
    md = _render_md(report)
    (output_dir / "flagship_muse_glimmer_m5_pro.md").write_text(md)
    print("\n" + md)
    return report


def _render_md(r: dict[str, Any]) -> str:
    hw = r["hardware"]
    sc = r["stock_30b_code"]
    fc = r["fast_30b_code"]
    df = r["dflash2_official"]
    xt = r["xml_atem_jump_forward"]
    lines = [
        "# Real 30B Flagship Bake-Off: `Muse-Glimmer-1.5-30B-MLX-4bit` on Apple M5 Pro",
        "",
        f"- **Hardware:** `{hw['device_name']}` (`{hw['architecture']}`), **NAX={hw['nax_available']}**, Peak BW **{hw['peak_bandwidth_gbs']} GB/s**",
        f"- **Model:** `{r['model']}` (**{r['weights_gib']} GiB**, loaded in `{r['load_s']}s`) | **Disk Free:** `{r['disk_free_gib']} GiB`",
        "",
        "## 1. Decode Throughput & Effective Bandwidth Multiplier",
        "",
        "| Mode / Engine | Decode tok/s | Speedup vs Stock | Mean Tau | Effective BW (MBU %) | Bit-Exact Greedy |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| Stock `mlx-lm` 30B 4-bit (Code) | {sc['decode_tok_s']} | 1.00× | 1.00 | {sc['mbu_percent']}% phys | baseline |",
        f"| `sg-infer` FastMuseGlimmer (Code) | **{fc['decode_tok_s']}** | **{fc['speedup_vs_stock']}×** | 1.00 | {fc['mbu_percent']}% phys | {fc['token_match_vs_stock']*100:.1f}% |",
    ]
    if df.get("available"):
        c = df["code_64tok"]
        e = df["edit_cascade_80tok"]
        p2k = df["past_2048_window_proof"]
        lines.extend([
            f"| `sg-infer` + Official Meta `DFlash-2` (Code) | **{c['decode_tok_s']}** | **{c['speedup_vs_stock']}×** | {c['mean_accepted_length_tau']} | **{c['effective_bw_gbs']} GB/s ({c['effective_mbu_pct']}%)** | **{c['bit_exact_greedy']}** |",
            f"| `sg-infer` Cascade `Suffix -> DFlash-2` (Edit) | **{e['decode_tok_s']}** | **{e['speedup_vs_stock']}×** | {e['mean_accepted_length_tau']} | **{e['effective_bw_gbs']} GB/s ({e['effective_mbu_pct']}%)** | **{e['bit_exact_greedy']}** |",
            f"| `sg-infer` `XML_ATEM` Jump-Forward Tool Call | **{xt['decode_tok_s']}** | **{xt['speedup_vs_stock']}×** | — | JF={xt['jump_forward_fraction']*100:.1f}% | Parse={xt['parse_valid']} / SemEM={xt['semantic_exact_match']} |",
            "",
            f"- **Past-2,048 Sliding-Window Speculation Proof (`{p2k['prompt_tokens']}` prompt tokens):** `trimmable={p2k['trimmable_past_2048']}`, `{p2k['decode_tok_s']} tok/s`, `tau={p2k['mean_tau']}`, **bit-exact={p2k['bit_exact_greedy']}** (upstream `mlx-lm`: crashes/untrimmable!)",
            f"- **Official DFlash-2 Checkpoint:** `{df['checkpoint']}` (`{df['drafter_gib']} GiB`, loaded in `{df['load_s']}s`, selected taps `{df['selected_taps']}`)",
        ])
    lines.extend([
        "",
        "## 2. Prefill NAX TFLOPS & Warm `RadixPrefixCache` TTFT",
        "",
        "| Context | Cold TTFT (ms) | Cold Prefill (tok/s) | Est NAX TFLOPS | Warm Hit % | Warm TTFT (ms) | Speedup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in r["prefill_and_prefix_cache"]:
        lines.append(
            f"| {row['ctx_len']} | {row['cold_ttft_ms']} | {row['cold_prefill_tok_s']} | {row['est_nax_tflops']} | "
            f"{row['warm_prefix_hit_rate']*100:.1f}% | **{row['warm_ttft_ms']}** | **{row['ttft_speedup']}×** |"
        )
    lines.extend([
        "",
        "## 3. Real 52-Layer TEAL Sparse 4-bit Metal GEMV on 30B `down_proj` (`6656×19968`)",
        "",
        "| Target Sparsity | Decode tok/s | Speedup vs Dense 30B | KL vs Dense | Top-1 Agreement |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in r["teal_52L_30b_pareto"]:
        lines.append(
            f"| {row['target_sparsity']*100:.0f}% | **{row['decode_tok_s']}** | **{row['speedup_vs_dense']}×** | {row['kl_vs_dense']} | {row['top1_pct']}% |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run_flagship_muse_bakeoff()
