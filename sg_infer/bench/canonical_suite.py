"""Canonical 8-Metric Apple Silicon Inference-Time Benchmark Suite (`sg-infer`).

100% Apple Silicon MLX / Metal 4 native (ZERO CUDA, ZERO PyTorch, ZERO vLLM).
Works identically on any local MLX model (`Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`,
`Muse-Glimmer-1.5-30B-MLX-4bit`, `gemma-4-26B-A4B-it-QAT-MLX-4bit`, or custom models):

  B1 — Cold & Warm TTFT + Prefill `tok/s` (`512`, `2048`, `8192`, `16384` when RAM allows)
       comparing Cold Prefill (M5 NAX TFLOPS) vs Warm Multi-Turn `RadixPrefixCache` Hit.
  B2 — Decode `tok/s` + Inter-Token Latency Tail (`ITL` p50 / p95 / p99 ms)
       comparing stock `mlx-lm` vs `sg-infer` Fast Fused Kernels + Wired Memory.
  B3 — Physical MBU % & Effective Bandwidth Multiplier (>100% MBU!)
       measuring DRAM bytes/step vs 307 GB/s AND effective GB/s via Suffix / Neural
       Speculation + Grammar Jump-Forward.
  B4 — End-to-End 5-Turn Agentic Tool Loop Wall-Clock Latency
       measuring full time-to-action, `RadixPrefixCache` hit %, jump-forward tokens
       skipped, and streaming tool calls across a realistic 5-turn local coding trace.
  B5 — Long-Context Memory & Speed Scaling (`2K -> 8K -> 16K`)
       comparing FP16 `RollbackKVCache` vs 4-bit `QuantizedRollbackKVCache` vs 3-bit
       `TurboQuantKVCache` (PolarQuant + 1-bit QJL) footprint (MB) and decode latency.
  B6 — Multi-Agent Concurrency (`C = 1, 2, 4`)
       benchmarking `mlx_lm.generate.BatchGenerator` concurrent throughput & latency
       against measured sequential execution.
  B7 — Quality-Speed Pareto & `01-calls` Dual-Metric Tool Accuracy
       measuring Perplexity, KL divergence (weight & KV cache), AND strictly separating
       Parse Validity %, Schema Validity %, and Semantic Argument Exact Match % across
       both `XML_ATEM` and `JSON` tool calls.
  B8 — Peak Unified RAM (GB) & Efficiency (`tok/s per GB`, `% of 37.4 GiB wired budget`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import json
import math
import re
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache

from sg_infer.bench.telemetry import (
    disk_free_gib,
    model_parameter_bytes,
    set_optimal_wired_limit,
    take_system_snapshot,
)
from sg_infer.config import DEFAULT_RESULTS_DIR, HardwareProfile, detect_hardware, resolve_local_model
from sg_infer.engine.cache import (
    TurboQuantKVCache,
    make_rollback_cache,
)
from sg_infer.engine.grammar import (
    BenchmarkCase,
    DualMetricToolEvaluator,
    ToolGrammarCompiler,
    build_default_benchmark_suite,
    parse_tool_calls,
)
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.quant.pipeline import count_model_parameters
from sg_infer.engine.speculative import (
    RidgeAdaptiveController,
    SmallModelDrafter,
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
)
from sg_infer.engine.speculative.verifier import cache_offset
from sg_infer.server.prefix_cache import (
    RadixPrefixCache,
    extract_kv_blocks_from_cache,
    restore_cache_from_kv_blocks,
)
from sg_infer.types import StepTelemetry

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SLUG_CLEAN_RE = re.compile(r"[^a-zA-Z0-9]+")

_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a local workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stat_path",
            "description": "Inspect file existence and byte size metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a pattern inside a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "minLength": 1},
                    "path": {"type": "string", "minLength": 1},
                },
                "required": ["pattern", "path"],
                "additionalProperties": False,
            },
        },
    },
]

_CALIBRATION_TEXTS: tuple[str, ...] = (
    (
        "Apple Silicon M5 Pro integrates Neural Accelerators (NAX) into each GPU core "
        "with 307 GB/s unified memory bandwidth and Metal 4 tensor operations."
    ),
    (
        "def lru_put(cache, key, value, capacity=128):\n"
        "    if key in cache:\n"
        "        cache.move_to_end(key)\n"
        "    cache[key] = value\n"
        "    if len(cache) > capacity:\n"
        "        cache.popitem(last=False)\n"
    ),
    (
        '{"name":"read_file","arguments":{"path":"/workspace/sg-infer/pyproject.toml",'
        '"start_line":1,"end_line":40}}'
    ),
    (
        "Speculative decoding verifies K draft tokens in a single target forward pass, "
        "amortizing DRAM weight reads and pushing effective bandwidth above 307 GB/s."
    ),
)

_LONG_CONTEXT_SEED_PARAGRAPH: str = (
    "Apple Silicon unified memory architecture enables zero-copy sharing between CPU and GPU "
    "with Metal 4 Neural Accelerators executing quantized matrix-matrix multiplication at high "
    "compute intensity while batch=1 decode remains memory-bandwidth bound at 307 GB/s. "
    "Radix prefix caching hashes fixed 256-token KV blocks with cumulative SHA-256 keys so "
    "multi-turn coding agents skip redundant prefill and achieve sub-100ms time-to-first-token. "
    "TurboQuant combines randomized Fast Walsh-Hadamard rotation, PolarQuant Lloyd-Max scalar "
    "codebooks, and 1-bit QJL unbiased residual projection for 3-bit KV compression with O(1) "
    "speculative rollback across both full-attention and sliding-window layers.\n"
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _sync_clear() -> None:
    mx.synchronize()
    gc.collect()
    mx.clear_cache()


def _model_slug(model_path: str | Path, resolved_path: Path) -> str:
    raw = str(model_path).strip().rstrip("/")
    p = Path(raw)
    name = p.name if p.name else resolved_path.name
    if _HEX40_RE.match(name) and resolved_path.parent.name:
        name = resolved_path.parent.name
    if name in (".", "") and resolved_path.name:
        name = resolved_path.parent.name if _HEX40_RE.match(resolved_path.name) else resolved_path.name
    # Strip vendor prefix like "Qwen--" for cleaner filenames if present
    if "--" in name:
        name = name.split("--", 1)[1]
    slug = _SLUG_CLEAN_RE.sub("_", name).strip("_").lower()
    return slug or "model"


def _is_model_quantized(model: nn.Module) -> bool:
    for _, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if hasattr(mod, "bits") and hasattr(mod, "weight"):
            return True
    return False


def _get_eos_ids(tokenizer: Any) -> list[int]:
    eos_set: set[int] = set()
    raw_ids = getattr(tokenizer, "eos_token_ids", None)
    if raw_ids:
        for tid in raw_ids:
            if tid is not None:
                eos_set.add(int(tid))
    raw_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_id, int):
        eos_set.add(raw_id)
    elif isinstance(raw_id, (list, tuple, set)):
        for tid in raw_id:
            if tid is not None:
                eos_set.add(int(tid))
    return sorted(eos_set)


def _itl_percentiles(itl_ms: Sequence[float]) -> dict[str, float]:
    if not itl_ms:
        return {
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "max_ms": 0.0,
            "jitter_p99_p50_ratio": 1.0,
        }
    arr = np.asarray(itl_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    return {
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "jitter_p99_p50_ratio": round(p99 / max(p50, 1e-6), 3),
    }


def _estimate_kv_bytes_for_context(model: nn.Module, context_len: int, bytes_per_elem: int = 2) -> int:
    """Estimate FP16 KV cache + prefill attention scratch bytes for RAM safety guarding."""
    args = getattr(model, "args", None)
    layers = getattr(model, "layers", None)
    num_layers = len(layers) if layers is not None else int(getattr(args, "num_hidden_layers", 32))
    n_kv_heads = int(
        getattr(args, "num_key_value_heads", None)
        or getattr(args, "num_attention_heads", None)
        or 8
    )
    hidden = int(getattr(args, "hidden_size", 2048) or 2048)
    n_heads = int(getattr(args, "num_attention_heads", 16) or 16)
    head_dim = int(getattr(args, "head_dim", None) or (hidden // max(n_heads, 1)))
    kv_bytes = num_layers * 2 * n_kv_heads * context_len * head_dim * bytes_per_elem
    # Add modest workspace overhead (~1.35x for prefill activations & Metal buffers)
    return int(kv_bytes * 1.35)


def _context_fits_ram(hw: HardwareProfile, model_bytes: int, model: nn.Module, context_len: int) -> tuple[bool, str]:
    budget = hw.recommended_working_set_bytes
    if budget <= 0:
        return True, "ok"
    est_kv = _estimate_kv_bytes_for_context(model, context_len)
    headroom = budget - model_bytes
    if est_kv > headroom * 0.78:
        return (
            False,
            f"Estimated KV+scratch ({est_kv / 1024**3:.2f} GiB) exceeds 78% of remaining "
            f"wired headroom ({headroom / 1024**3:.2f} GiB)",
        )
    return True, "ok"


def _format_chat_prompt(tokenizer: Any, system: str, user: str) -> str:
    """Render a single-turn system+user prompt using the model's native chat template (no-think mode)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if hasattr(tokenizer, "apply_chat_template"):
        for extra in ({"enable_thinking": False}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **extra
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except (TypeError, ValueError, KeyError, RuntimeError):
                continue
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _detect_no_think_assistant_suffix(tokenizer: Any) -> str:
    """Detect whether the tokenizer emits an empty `<think>\\n\\n</think>` prefix in no-think mode."""
    probe = _format_chat_prompt(tokenizer, "s", "u")
    marker = "<think>\n\n</think>\n\n"
    return marker if probe.endswith(marker) else ""


def _build_exact_length_tokens(tokenizer: Any, target_len: int, suffix_text: str) -> list[int]:
    """Construct a realistic prompt tokenized to exactly `target_len` tokens."""
    header = "<|im_start|>system\nYou are an expert Apple Silicon systems engineer.\n"
    footer = f"\n<|im_end|>\n<|im_start|>user\n{suffix_text}<|im_end|>\n<|im_start|>assistant\n"
    header_ids = [int(t) for t in tokenizer.encode(header)]
    footer_ids = [int(t) for t in tokenizer.encode(footer)]
    para_ids = [int(t) for t in tokenizer.encode(_LONG_CONTEXT_SEED_PARAGRAPH)]
    if not para_ids:
        para_ids = [10, 20, 30, 40]

    body_budget = max(0, target_len - len(header_ids) - len(footer_ids))
    body_ids: list[int] = []
    if body_budget > 0:
        reps = (body_budget // len(para_ids)) + 2
        body_ids = (para_ids * reps)[:body_budget]

    tokens = header_ids + body_ids + footer_ids
    if len(tokens) > target_len:
        tokens = tokens[:target_len]
    elif len(tokens) < target_len:
        pad_needed = target_len - len(tokens)
        tokens = tokens + (para_ids * ((pad_needed // len(para_ids)) + 1))[:pad_needed]
    return tokens


def _cache_nbytes(caches: Sequence[Any]) -> int:
    total = 0
    for c in caches:
        nb = getattr(c, "nbytes", None)
        if isinstance(nb, int):
            total += nb
            continue
        for attr in ("keys", "values"):
            arr = getattr(c, attr, None)
            if isinstance(arr, mx.array):
                total += int(arr.nbytes)
            elif isinstance(arr, tuple):
                for item in arr:
                    if isinstance(item, mx.array):
                        total += int(item.nbytes)
    return total


def _restore_prefix_cache_universal(
    kv_blocks: Sequence[Sequence[Any]],
    model: nn.Module,
    block_size: int,
    max_spec_tokens: int,
) -> list[Any]:
    """Restore RadixPrefixCache KV blocks cleanly for full, sliding, quantized, and KIVI layers."""
    return restore_cache_from_kv_blocks(
        kv_blocks,
        cache_factory=lambda: make_rollback_cache(
            model, mode="rollback", max_spec_tokens=max_spec_tokens
        ),
        block_size=block_size,
    )


@contextlib.contextmanager
def _turboquant_sdpa_dispatch(model: nn.Module) -> Iterator[None]:
    """Temporarily route `scaled_dot_product_attention` to `TurboQuantKVCache.attention(...)`.

    Non-intrusive context manager: requires zero edits to `mlx_lm` or sibling `sg_infer` modules
    and restores all module globals unconditionally on exit.
    """
    import mlx_lm.models.base as mlx_base

    orig_sdpa = mlx_base.scaled_dot_product_attention

    def _patched_sdpa(
        queries: mx.array,
        keys: Any,
        values: Any,
        cache: Any,
        scale: float,
        mask: Any,
        sinks: Any = None,
    ) -> mx.array:
        if isinstance(cache, TurboQuantKVCache):
            return cache.attention(queries, scale=scale, mask=mask, keys=keys, values=values)
        if sinks is not None:
            return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        return orig_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask)

    target_modules: list[Any] = [mlx_base]
    for mod_name in (
        "sg_infer.engine.models.generic_fast",
        "sg_infer.engine.models.muse_glimmer_fast",
        type(model).__module__,
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and mod not in target_modules:
            target_modules.append(mod)

    layers = getattr(model, "layers", None)
    if layers:
        for layer in layers:
            for attr in ("self_attn", "attn"):
                sub = getattr(layer, attr, None)
                if sub is not None:
                    mod = sys.modules.get(type(sub).__module__)
                    if mod is not None and mod not in target_modules:
                        target_modules.append(mod)

    saved: list[tuple[Any, Any]] = []
    try:
        for mod in target_modules:
            if getattr(mod, "scaled_dot_product_attention", None) is orig_sdpa:
                saved.append((mod, orig_sdpa))
                setattr(mod, "scaled_dot_product_attention", _patched_sdpa)
        yield
    finally:
        for mod, orig in saved:
            setattr(mod, "scaled_dot_product_attention", orig)


def _prefill_chunked(
    model: nn.Module,
    tokens: Sequence[int],
    caches: list[Any],
    chunk_size: int = 1024,
) -> mx.array:
    """Prefill `tokens` into `caches` (chunked for long contexts) and return final token logits."""
    n = len(tokens)
    if n == 0:
        raise ValueError("Cannot prefill empty token sequence")
    last_logits: mx.array | None = None
    for start in range(0, n, chunk_size):
        chunk = tokens[start : min(start + chunk_size, n)]
        logits = model(mx.array([chunk], dtype=mx.int32), cache=caches)
        last_logits = logits[0, -1, :]
        mx.eval(last_logits)
    assert last_logits is not None
    return last_logits


def _eval_logits_for_batches(model: nn.Module, batches: list[mx.array]) -> tuple[list[mx.array], float]:
    """Run forward passes on calibration token batches; return float16 logits list & exact PPL."""
    logits_list: list[mx.array] = []
    nll_sum = 0.0
    n_tokens = 0
    for batch in batches:
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        logits = model(inp).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="sum")
        logits_fp16 = logits.astype(mx.float16)
        mx.eval(ce, logits_fp16)
        nll_sum += float(ce.item())
        n_tokens += int(tgt.size)
        logits_list.append(logits_fp16)
    ppl = math.exp(min(nll_sum / max(n_tokens, 1), 80.0))
    return logits_list, ppl


def _compare_logits_quality(
    ref_logits_list: list[mx.array],
    cand_logits_list: list[mx.array],
    batches: list[mx.array],
) -> dict[str, Any]:
    """Compute exact PPL, PPL delta %, Mean KL(ref || cand), Top-1 agreement %, and MSE."""
    ref_nll = 0.0
    cand_nll = 0.0
    kl_sum = 0.0
    mse_sum = 0.0
    top1_hits = 0
    total_pos = 0

    for ref_l, cand_l, batch in zip(ref_logits_list, cand_logits_list, batches):
        tgt = batch[:, 1:]
        rf = ref_l.astype(mx.float32)
        cf = cand_l.astype(mx.float32)
        ref_ce = nn.losses.cross_entropy(rf, tgt, reduction="sum")
        cand_ce = nn.losses.cross_entropy(cf, tgt, reduction="sum")

        log_p = nn.log_softmax(rf, axis=-1)
        log_q = nn.log_softmax(cf, axis=-1)
        p = mx.exp(log_p)
        kl = mx.sum(mx.maximum(mx.sum(p * (log_p - log_q), axis=-1), 0.0))
        diff = rf - cf
        mse = mx.mean(diff * diff)
        matches = mx.sum((mx.argmax(rf, axis=-1) == mx.argmax(cf, axis=-1)).astype(mx.int32))
        mx.eval(ref_ce, cand_ce, kl, mse, matches)

        n_tok = int(tgt.size)
        ref_nll += float(ref_ce.item())
        cand_nll += float(cand_ce.item())
        kl_sum += float(kl.item())
        mse_sum += float(mse.item()) * n_tok
        top1_hits += int(matches.item())
        total_pos += n_tok

    ref_ppl = math.exp(min(ref_nll / max(total_pos, 1), 80.0))
    cand_ppl = math.exp(min(cand_nll / max(total_pos, 1), 80.0))
    ppl_delta_pct = (100.0 * (cand_ppl - ref_ppl) / ref_ppl) if ref_ppl > 0 else 0.0
    return {
        "ref_ppl": round(ref_ppl, 4),
        "cand_ppl": round(cand_ppl, 4),
        "ppl_delta_pct": round(ppl_delta_pct, 4),
        "mean_kl_div": round(kl_sum / max(total_pos, 1), 6),
        "top1_agreement_pct": round(100.0 * top1_hits / max(total_pos, 1), 3),
        "logits_mse": round(mse_sum / max(total_pos, 1), 6),
        "num_tokens": total_pos,
    }


def _execute_local_tool_for_b4(name: str, args: dict[str, Any]) -> str:
    path_str = str(args.get("path", ""))
    p = Path(path_str).expanduser() if path_str else None
    if name == "read_file" and p is not None and p.exists() and p.is_file():
        start = max(1, int(args.get("start_line", 1)))
        end = max(start, int(args.get("end_line", start + 25)))
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        snippet = "\n".join(lines[start - 1 : min(end, start + 25)])[:480]
        return json.dumps({"path": str(p), "start_line": start, "end_line": end, "content": snippet})
    if name == "stat_path" and p is not None and p.exists():
        st = p.stat()
        return json.dumps({"path": str(p), "exists": True, "size_bytes": st.st_size})
    if name == "grep_search" and p is not None and p.exists() and p.is_file():
        pat = str(args.get("pattern", ""))
        matches = [
            f"L{idx + 1}: {ln.strip()}"
            for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines())
            if pat in ln
        ][:5]
        return json.dumps({"path": str(p), "pattern": pat, "matches": matches})
    return json.dumps({"tool": name, "args": args, "status": "not_found_or_noop"})


# ---------------------------------------------------------------------------
# B1 — Cold & Warm TTFT + Prefill tok/s
# ---------------------------------------------------------------------------


def _run_b1_ttft_prefill(
    model: nn.Module,
    tokenizer: Any,
    hw: HardwareProfile,
    model_bytes: int,
    total_params: int,
    context_lengths: Sequence[int],
    prefix_block_size: int,
    max_spec_tokens: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    peak_mem_bytes = 0

    for ctx_len in context_lengths:
        ctx_len = int(ctx_len)
        fits, reason = _context_fits_ram(hw, model_bytes, model, ctx_len)
        if not fits:
            rows.append({"context_len": ctx_len, "skipped": True, "reason": reason})
            continue

        prompt_ids = _build_exact_length_tokens(
            tokenizer,
            ctx_len,
            suffix_text="Summarize the unified memory architecture and prefix caching design.",
        )

        # Warmup small chunk once before timing first entry
        if not rows:
            w_cache = make_rollback_cache(model, mode="rollback", max_spec_tokens=max_spec_tokens)
            _ = _prefill_chunked(model, prompt_ids[: min(64, len(prompt_ids))], w_cache)
            del w_cache
            _sync_clear()

        # --- Cold Prefill ---
        mx.reset_peak_memory()
        cold_cache = make_rollback_cache(model, mode="rollback", max_spec_tokens=max_spec_tokens)
        mx.synchronize()
        t0 = time.perf_counter()
        last_logits = _prefill_chunked(model, prompt_ids, cold_cache, chunk_size=2048)
        first_tok = int(mx.argmax(last_logits).item())
        mx.synchronize()
        cold_ttft_ms = (time.perf_counter() - t0) * 1000.0
        cold_peak = int(mx.get_peak_memory())
        peak_mem_bytes = max(peak_mem_bytes, cold_peak)
        cold_prefill_tok_s = ctx_len / max(cold_ttft_ms / 1000.0, 1e-6)
        cold_nax_tflops = (2.0 * total_params * ctx_len) / max(cold_ttft_ms / 1000.0, 1e-6) / 1e12

        # --- Warm Multi-Turn Prefix Cache Hit (RadixPrefixCache) ---
        eff_block_size = min(prefix_block_size, max(64, ctx_len // 2))
        if ctx_len >= eff_block_size:
            # Ensure Turn 2 shares almost all full blocks + ~24 new tail tokens
            n_shared_blocks = max(1, (ctx_len - 24) // eff_block_size)
            shared_len = n_shared_blocks * eff_block_size
        else:
            shared_len = 0

        prefix_cache = RadixPrefixCache(
            block_size=eff_block_size,
            max_ram_bytes=max(2 * 1024**3, _cache_nbytes(cold_cache) * 2),
            cold_dir=None,
            max_ssd_bytes=0,
        )
        extracted_blocks = (
            extract_kv_blocks_from_cache(cold_cache, num_tokens=shared_len, block_size=eff_block_size)
            if shared_len > 0
            else []
        )

        followup_tail = [
            int(t)
            for t in tokenizer.encode(
                "\n<|im_end|>\n<|im_start|>user\nNow list the exact M5 Pro NAX numbers.<|im_end|>\n<|im_start|>assistant\n"
            )
        ]
        warm_prompt_ids = prompt_ids[:shared_len] + followup_tail
        warm_mode = "radix_prefix_cache"

        if extracted_blocks:
            prefix_cache.insert_prefix(prompt_ids[:shared_len], extracted_blocks)
            del cold_cache
            _sync_clear()

            mx.reset_peak_memory()
            mx.synchronize()
            t_w0 = time.perf_counter()
            match = prefix_cache.match_prefix(warm_prompt_ids)
            warm_cache = _restore_prefix_cache_universal(
                match.kv_blocks, model, eff_block_size, max_spec_tokens
            )
            active_tail = warm_prompt_ids[match.matched_tokens :] or warm_prompt_ids[-1:]
            warm_logits = _prefill_chunked(model, active_tail, warm_cache, chunk_size=2048)
            _ = int(mx.argmax(warm_logits).item())
            mx.synchronize()
            warm_ttft_ms = (time.perf_counter() - t_w0) * 1000.0
            warm_cached = match.matched_tokens
            warm_active = len(active_tail)
            warm_hit_rate = match.hit_rate
            peak_mem_bytes = max(peak_mem_bytes, int(mx.get_peak_memory()))
            del warm_cache
        else:
            # Fallback for sliding-window caches past max_size where full-block slicing is N/A
            warm_mode = "shallow_cow_clone"
            mx.reset_peak_memory()
            mx.synchronize()
            t_w0 = time.perf_counter()
            warm_cache = [
                c.clone_shallow() if hasattr(c, "clone_shallow") else c for c in cold_cache
            ]
            warm_logits = _prefill_chunked(model, followup_tail, warm_cache, chunk_size=2048)
            _ = int(mx.argmax(warm_logits).item())
            mx.synchronize()
            warm_ttft_ms = (time.perf_counter() - t_w0) * 1000.0
            warm_cached = len(prompt_ids)
            warm_active = len(followup_tail)
            warm_hit_rate = warm_cached / max(warm_cached + warm_active, 1)
            peak_mem_bytes = max(peak_mem_bytes, int(mx.get_peak_memory()))
            del cold_cache, warm_cache

        prefix_cache.clear()
        _sync_clear()

        rows.append(
            {
                "context_len": ctx_len,
                "skipped": False,
                "cold_ttft_ms": round(cold_ttft_ms, 2),
                "cold_prefill_tok_s": round(cold_prefill_tok_s, 1),
                "cold_nax_est_tflops": round(cold_nax_tflops, 2),
                "cold_first_token_id": first_tok,
                "warm_mode": warm_mode,
                "warm_block_size": eff_block_size,
                "warm_prompt_tokens": len(warm_prompt_ids),
                "warm_cached_tokens": warm_cached,
                "warm_active_tokens": warm_active,
                "warm_prefix_hit_rate": round(warm_hit_rate, 4),
                "warm_ttft_ms": round(warm_ttft_ms, 2),
                "ttft_speedup_x": round(cold_ttft_ms / max(warm_ttft_ms, 1e-6), 2),
                "sub_100ms_warm_ttft": warm_ttft_ms < 100.0,
            }
        )

    valid = [r for r in rows if not r.get("skipped")]
    return {
        "sweep": rows,
        "peak_cold_prefill_tok_s": round(max((r["cold_prefill_tok_s"] for r in valid), default=0.0), 1),
        "peak_nax_est_tflops": round(max((r["cold_nax_est_tflops"] for r in valid), default=0.0), 2),
        "min_warm_ttft_ms": round(min((r["warm_ttft_ms"] for r in valid), default=0.0), 2),
        "max_ttft_speedup_x": round(max((r["ttft_speedup_x"] for r in valid), default=1.0), 2),
        "all_warm_sub_100ms": all(r["sub_100ms_warm_ttft"] for r in valid) if valid else False,
        "peak_memory_gb": round(peak_mem_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# B2 — Decode tok/s + ITL Tail (Stock mlx-lm vs sg-infer Fast Fused + Wired)
# ---------------------------------------------------------------------------


def _run_b2_decode_variant(
    model: nn.Module,
    prompt_ids: list[int],
    eos_ids: list[int],
    max_tokens: int,
    model_bytes: int,
    use_rollback_cache: bool,
    max_spec_tokens: int,
) -> tuple[list[int], dict[str, Any]]:
    # Warmup
    w_cache = (
        make_rollback_cache(model, mode="rollback", max_spec_tokens=max_spec_tokens)
        if use_rollback_cache
        else make_prompt_cache(model)
    )
    _ = autoregressive_generate(
        model, prompt_ids, max_tokens=min(12, max_tokens), temp=0.0, eos_token_ids=eos_ids, cache=w_cache
    )
    del w_cache
    _sync_clear()

    # Measured run
    cache = (
        make_rollback_cache(model, mode="rollback", max_spec_tokens=max_spec_tokens)
        if use_rollback_cache
        else make_prompt_cache(model)
    )
    tel = StepTelemetry(model_bytes_per_pass=model_bytes)
    res = autoregressive_generate(
        model,
        prompt_ids,
        max_tokens=max_tokens,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=cache,
        telemetry=tel,
    )
    kv_bytes = _cache_nbytes(cache)
    del cache
    _sync_clear()

    itl_stats = _itl_percentiles(tel.itl_ms)
    return res.tokens, {
        "generated_tokens": tel.generated_tokens,
        "decode_steps": tel.decode_steps,
        "ttft_ms": round(tel.ttft_ms, 2),
        "decode_time_ms": round(tel.decode_time_ms, 2),
        "decode_tok_s": round(tel.decode_tok_s, 2),
        "itl": itl_stats,
        "kv_bytes_end": kv_bytes,
        "peak_memory_gb": round(tel.peak_memory_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# B3 — Physical MBU % & Effective Bandwidth Multiplier (>100% MBU!)
# ---------------------------------------------------------------------------


def _compute_mbu_row(
    label: str,
    tel: StepTelemetry,
    model_bytes: int,
    kv_bytes_end: int,
    peak_bw_gbs: float,
    dense_ar_tok_s: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decode_s = max(tel.decode_time_ms / 1000.0, 1e-6)
    avg_kv_read = kv_bytes_end // 2
    bytes_per_step = model_bytes + avg_kv_read
    physical_bytes = tel.decode_steps * bytes_per_step
    physical_gbs = (physical_bytes / 1e9) / decode_s
    physical_mbu_pct = 100.0 * physical_gbs / peak_bw_gbs

    # Effective DRAM bandwidth: bandwidth a dense K=1 engine would require to emit the same tok/s
    effective_gbs = ((tel.generated_tokens * bytes_per_step) / 1e9) / decode_s
    effective_mbu_pct = 100.0 * effective_gbs / peak_bw_gbs
    bw_mult_vs_phys = effective_gbs / max(physical_gbs, 1e-6)
    bw_mult_vs_ar = tel.decode_tok_s / max(dense_ar_tok_s, 1e-6)

    row: dict[str, Any] = {
        "mode": label,
        "generated_tokens": tel.generated_tokens,
        "decode_steps": tel.decode_steps,
        "mean_tau": round(tel.mean_accepted_length, 3),
        "spec_accepted_tokens": tel.spec_accepted_tokens,
        "jump_forward_tokens": tel.jump_forward_tokens,
        "decode_tok_s": round(tel.decode_tok_s, 2),
        "bytes_per_step_mb": round(bytes_per_step / (1024**2), 2),
        "physical_gbs": round(physical_gbs, 2),
        "physical_mbu_pct": round(physical_mbu_pct, 2),
        "effective_gbs": round(effective_gbs, 2),
        "effective_mbu_pct": round(effective_mbu_pct, 2),
        "effective_bw_multiplier": round(bw_mult_vs_phys, 3),
        "speedup_vs_dense_ar": round(bw_mult_vs_ar, 3),
        "exceeds_physical_bw": effective_gbs > peak_bw_gbs,
        "peak_memory_gb": round(tel.peak_memory_bytes / (1024**3), 3),
    }
    if extra:
        row.update(extra)
    return row


def _run_b3_mbu_and_effective_bw(
    fast_model: nn.Module,
    tokenizer: Any,
    hw: HardwareProfile,
    fast_bytes: int,
    eos_ids: list[int],
    decode_tokens: int,
    max_spec_tokens: int,
    draft_model_path: str | Path | None = None,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
) -> dict[str, Any]:
    # Structured config refactor prompt (realistic agentic code/config edit for Suffix Speculation)
    pretty_config = (
        "```json\n"
        "{\n"
        '  "engine": "sg-infer",\n'
        '  "hardware": "apple-m5-pro",\n'
        '  "metal_version": 4,\n'
        '  "nax_enabled": true,\n'
        '  "host": "127.0.0.1",\n'
        '  "port": 8080,\n'
        '  "quantization": {\n'
        '    "mode": "sg-oQ",\n'
        '    "target_bpw": 4.25,\n'
        '    "lm_head_bits": 6\n'
        "  },\n"
        '  "kv_cache": {\n'
        '    "mode": "turboquant",\n'
        '    "bits": 3,\n'
        '    "sliding_window": 2048,\n'
        '    "max_spec_tokens": 16\n'
        "  },\n"
        '  "speculative": {\n'
        '    "tier0": "suffix",\n'
        '    "tier1": "dflash2",\n'
        '    "ridge_k": 16\n'
        "  }\n"
        "}\n"
        "```"
    )
    edit_prompt = _format_chat_prompt(
        tokenizer,
        system=(
            "Repeat the exact JSON code block below verbatim with zero extra commentary, "
            "changing only port from 8080 to 9090."
        ),
        user=pretty_config,
    )
    edit_ids = [int(t) for t in tokenizer.encode(edit_prompt)]

    # 1. Dense Autoregressive Baseline on edit_prompt
    cache_ar = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
    tel_ar = StepTelemetry(model_bytes_per_pass=fast_bytes)
    res_ar = autoregressive_generate(
        fast_model, edit_ids, max_tokens=decode_tokens, temp=0.0, eos_token_ids=eos_ids, cache=cache_ar, telemetry=tel_ar
    )
    kv_ar = _cache_nbytes(cache_ar)
    del cache_ar
    _sync_clear()

    dense_ar_tok_s = tel_ar.decode_tok_s
    rows: list[dict[str, Any]] = [
        _compute_mbu_row("dense_ar_fast", tel_ar, fast_bytes, kv_ar, hw.peak_bandwidth_gbs, dense_ar_tok_s)
    ]

    # 2. Zero-Weight Suffix Speculation on edit_prompt (bit-exact greedy!)
    orch_suf = SpeculativeOrchestrator(
        target_model=fast_model,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
        max_spec_tokens=max_spec_tokens,
        min_suffix_draft=2,
    )
    # Warmup
    _ = orch_suf.generate(
        edit_ids,
        max_tokens=16,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens),
    )
    _sync_clear()

    cache_suf = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
    tel_suf = StepTelemetry(model_bytes_per_pass=fast_bytes)
    res_suf = orch_suf.generate(
        edit_ids,
        max_tokens=decode_tokens,
        temp=0.0,
        eos_token_ids=eos_ids,
        cache=cache_suf,
        telemetry=tel_suf,
    )
    kv_suf = _cache_nbytes(cache_suf)
    del cache_suf
    _sync_clear()

    rows.append(
        _compute_mbu_row(
            "suffix_spec_edit",
            tel_suf,
            fast_bytes,
            kv_suf,
            hw.peak_bandwidth_gbs,
            dense_ar_tok_s,
            extra={"bit_exact_greedy": res_suf.tokens == res_ar.tokens},
        )
    )

    # 3. Combined Suffix Speculation + Jump-Forward Grammar Decoding (XML_ATEM multi-param tool call!)
    compiler = ToolGrammarCompiler(tokenizer)
    jf_tools = [
        {
            "type": "function",
            "function": {
                "name": "deploy_service",
                "description": "Deploy an Apple Silicon inference service with resource config.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "region": {"type": "string", "enum": ["us-central1", "us-east1", "europe-west4"]},
                        "replicas": {"type": "integer", "minimum": 1, "maximum": 64},
                        "target_bpw": {"type": "number"},
                        "autoscaling": {"type": "boolean"},
                    },
                    "required": ["service", "region", "replicas", "target_bpw", "autoscaling"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    jf_prompt = (
        "<|im_start|>system\nCall deploy_service using <atem:function_calls> XML format with "
        'service="sg-infer-m5", region="us-central1", replicas=4, target_bpw=4.25, autoscaling=true.<|im_end|>\n'
        '<|im_start|>user\nDeploy service="sg-infer-m5" in region="us-central1" with replicas=4, '
        "target_bpw=4.25, autoscaling=true.<|im_end|>\n<|im_start|>assistant\n"
    )
    jf_ids = [int(t) for t in tokenizer.encode(jf_prompt)]
    ctrl_jf = compiler.create_controller(jf_tools, dialect="xml_atem", allow_parallel=False)
    orch_jf = SpeculativeOrchestrator(
        target_model=fast_model,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
        max_spec_tokens=min(12, max_spec_tokens),
        min_suffix_draft=2,
    )
    cache_jf = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
    tel_jf = StepTelemetry(model_bytes_per_pass=fast_bytes)
    res_jf = orch_jf.generate(
        jf_ids,
        max_tokens=160,
        temp=0.0,
        eos_token_ids=eos_ids,
        grammar_controller=ctrl_jf,
        cache=cache_jf,
        telemetry=tel_jf,
    )
    kv_jf = _cache_nbytes(cache_jf)
    jf_text = tokenizer.decode(res_jf.tokens)
    jf_parsed = parse_tool_calls(jf_text, dialect="xml_atem")
    del cache_jf
    _sync_clear()

    rows.append(
        _compute_mbu_row(
            "suffix_plus_jump_forward_tool",
            tel_jf,
            fast_bytes,
            kv_jf,
            hw.peak_bandwidth_gbs,
            dense_ar_tok_s,
            extra={
                "jump_forward_fraction": round(tel_jf.jump_forward_tokens / max(tel_jf.generated_tokens, 1), 4),
                "tool_parse_valid": len(jf_parsed) == 1,
            },
        )
    )

    # 4. Optional Neural Speculation Cascade (if explicit `draft_model_path` supplied)
    if draft_model_path is not None:
        resolved_draft = resolve_local_model(str(draft_model_path)) or Path(draft_model_path)
        if resolved_draft.exists():
            draft_model, _ = mlx_lm.load(str(resolved_draft))
            if not _is_model_quantized(draft_model) and quantize_bits is not None:
                nn.quantize(draft_model, group_size=quantize_group_size, bits=quantize_bits, mode="affine")
            draft_model = optimize_generic_decoder(draft_model, use_dual_path=True, use_teal=False)
            mx.eval(draft_model.parameters())

            orch_neural = SpeculativeOrchestrator(
                target_model=fast_model,
                neural_drafter=SmallModelDrafter(draft_model),
                suffix_drafter=SuffixPromptDrafter(min_n=3, max_n=12),
                controller=RidgeAdaptiveController(initial_k=5, max_k=min(10, max_spec_tokens), parallel_draft=False),
                max_spec_tokens=min(10, max_spec_tokens),
                min_suffix_draft=3,
            )
            cache_n = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
            tel_n = StepTelemetry(model_bytes_per_pass=fast_bytes)
            res_n = orch_neural.generate(
                edit_ids,
                max_tokens=decode_tokens,
                temp=0.0,
                eos_token_ids=eos_ids,
                cache=cache_n,
                telemetry=tel_n,
            )
            kv_n = _cache_nbytes(cache_n)
            del cache_n, draft_model
            _sync_clear()
            rows.append(
                _compute_mbu_row(
                    "neural_cascade_edit",
                    tel_n,
                    fast_bytes,
                    kv_n,
                    hw.peak_bandwidth_gbs,
                    dense_ar_tok_s,
                    extra={
                        "bit_exact_greedy": res_n.tokens == res_ar.tokens,
                        "tier_counts": res_n.tier_counts,
                    },
                )
            )

    best_row = max(rows, key=lambda r: r["effective_gbs"])
    return {
        "peak_hardware_bandwidth_gbs": hw.peak_bandwidth_gbs,
        "modes": rows,
        "dense_physical_mbu_pct": rows[0]["physical_mbu_pct"],
        "best_mode": best_row["mode"],
        "best_decode_tok_s": best_row["decode_tok_s"],
        "best_effective_gbs": best_row["effective_gbs"],
        "best_effective_mbu_pct": best_row["effective_mbu_pct"],
        "best_effective_bw_multiplier": best_row["effective_bw_multiplier"],
        "exceeds_physical_bandwidth": best_row["exceeds_physical_bw"],
        "peak_memory_gb": round(max(r["peak_memory_gb"] for r in rows), 3),
    }


# ---------------------------------------------------------------------------
# B4 — End-to-End 5-Turn Agentic Tool Loop Wall-Clock Latency
# ---------------------------------------------------------------------------


def _run_b4_agentic_5turn_loop(
    fast_model: nn.Module,
    tokenizer: Any,
    fast_bytes: int,
    eos_ids: list[int],
    max_tokens_per_turn: int,
    prefix_block_size: int,
    max_spec_tokens: int,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent.parent
    pyproject_path = str(repo_root / "pyproject.toml")
    config_path = str(repo_root / "sg_infer" / "config.py")
    telemetry_path = str(repo_root / "sg_infer" / "bench" / "telemetry.py")

    system_rules = "\n".join(
        f"- Rule {i:02d}: Inspect local workspace files using read-only tools "
        "(read_file, stat_path, grep_search) and report exact Apple Silicon M5 Pro findings."
        for i in range(1, 20)
    )
    tools_json = json.dumps(_AGENT_TOOLS, sort_keys=True, separators=(",", ":"))
    system_prompt = (
        f"<|im_start|>system\nYou are an autonomous Apple Silicon M5 Pro coding agent.\n"
        f"{system_rules}\n\n<tools>\n{tools_json}\n</tools><|im_end|>\n"
    )

    turn_specs: list[dict[str, Any]] = [
        {
            "turn": 1,
            "use_grammar": True,
            "user_msg": (
                f"Call read_file on path='{pyproject_path}' start_line=1 end_line=25 "
                "using <tool_call> JSON format."
            ),
        },
        {
            "turn": 2,
            "use_grammar": True,
            "user_msg": f"Now call stat_path on path='{config_path}' using <tool_call> JSON format.",
        },
        {
            "turn": 3,
            "use_grammar": True,
            "user_msg": (
                f"Call grep_search with pattern='APPLE_M5_PRO_BANDWIDTH_GBS' on path='{config_path}' "
                "using <tool_call> JSON format."
            ),
        },
        {
            "turn": 4,
            "use_grammar": True,
            "user_msg": (
                f"Call read_file on path='{telemetry_path}' start_line=1 end_line=25 "
                "using <tool_call> JSON format."
            ),
        },
        {
            "turn": 5,
            "use_grammar": False,
            "user_msg": (
                "Provide a concise 2-sentence engineering summary of the files and hardware "
                "constants you inspected."
            ),
        },
    ]

    compiler = ToolGrammarCompiler(tokenizer)
    eff_block_size = min(prefix_block_size, 128)
    prefix_cache = RadixPrefixCache(
        block_size=eff_block_size,
        max_ram_bytes=4 * 1024**3,
        cold_dir=None,
        max_ssd_bytes=0,
    )

    # Strictly append-only token conversation history so RadixPrefixCache achieves maximum hits!
    no_think_suffix = _detect_no_think_assistant_suffix(tokenizer)
    history_ids: list[int] = [int(t) for t in tokenizer.encode(system_prompt)]
    turn_results: list[dict[str, Any]] = []
    peak_mem_bytes = 0
    total_wall_t0 = time.perf_counter()

    for spec in turn_specs:
        t_turn0 = time.perf_counter()
        extra_asst = "" if spec["use_grammar"] else no_think_suffix
        user_chunk = f"<|im_start|>user\n{spec['user_msg']}<|im_end|>\n<|im_start|>assistant\n{extra_asst}"
        history_ids.extend(int(t) for t in tokenizer.encode(user_chunk))

        # 1. RadixPrefixCache lookup & CoW restore
        match = prefix_cache.match_prefix(history_ids)
        if match.kv_blocks:
            cache = _restore_prefix_cache_universal(
                match.kv_blocks, fast_model, eff_block_size, max_spec_tokens
            )
        else:
            cache = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)

        ctrl = (
            compiler.create_controller(_AGENT_TOOLS, dialect="json", allow_parallel=False)
            if spec["use_grammar"]
            else None
        )
        orch = SpeculativeOrchestrator(
            target_model=fast_model,
            suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
            max_spec_tokens=min(8, max_spec_tokens),
            min_suffix_draft=2,
        )
        tel = StepTelemetry(model_bytes_per_pass=fast_bytes)
        gres = orch.generate(
            history_ids,
            max_tokens=max_tokens_per_turn,
            temp=0.0,
            eos_token_ids=eos_ids,
            grammar_controller=ctrl,
            cache=cache,
            telemetry=tel,
        )
        peak_mem_bytes = max(peak_mem_bytes, tel.peak_memory_bytes)
        out_text = tokenizer.decode(gres.tokens)

        # Save all full prefix blocks covering history + generated tokens ingested in cache
        seq_after_gen = history_ids + gres.tokens
        ingested_len = min(len(seq_after_gen), cache_offset(cache))
        full_blocks_tokens = (ingested_len // eff_block_size) * eff_block_size
        if full_blocks_tokens > match.matched_tokens:
            blocks = extract_kv_blocks_from_cache(
                cache, num_tokens=full_blocks_tokens, block_size=eff_block_size
            )
            if blocks:
                prefix_cache.insert_prefix(seq_after_gen[:full_blocks_tokens], blocks)
        del cache

        # Append assistant response tokens to strictly append-only history (avoid duplicate EOS)
        history_ids.extend(gres.tokens)
        if not gres.tokens or gres.tokens[-1] not in eos_ids:
            history_ids.extend(int(t) for t in tokenizer.encode("<|im_end|>\n"))
        else:
            history_ids.extend(int(t) for t in tokenizer.encode("\n"))

        # Parse streaming tool calls & execute local read-only tool
        t_tool0 = time.perf_counter()
        parsed_calls = (
            parse_tool_calls(out_text, dialect="json", strict=False) if spec["use_grammar"] else []
        )
        tool_exec_outputs: list[str] = []
        for tc in parsed_calls:
            tool_exec_outputs.append(_execute_local_tool_for_b4(tc.name, tc.arguments))
        if tool_exec_outputs:
            tool_msg = f"<|im_start|>tool\n{tool_exec_outputs[0]}<|im_end|>\n"
            history_ids.extend(int(t) for t in tokenizer.encode(tool_msg))
        tool_exec_ms = (time.perf_counter() - t_tool0) * 1000.0
        turn_wall_ms = (time.perf_counter() - t_turn0) * 1000.0

        turn_results.append(
            {
                "turn": spec["turn"],
                "grammar_constrained": spec["use_grammar"],
                "prompt_tokens": tel.prompt_tokens,
                "cached_prefix_tokens": tel.cached_prefix_tokens,
                "prefix_hit_rate": round(tel.prefix_hit_rate, 4),
                "generated_tokens": tel.generated_tokens,
                "decode_steps": tel.decode_steps,
                "jump_forward_tokens": tel.jump_forward_tokens,
                "spec_accepted_tokens": tel.spec_accepted_tokens,
                "ttft_ms": round(tel.ttft_ms, 2),
                "decode_ms": round(tel.decode_time_ms, 2),
                "tool_exec_ms": round(tool_exec_ms, 2),
                "wall_clock_ms": round(turn_wall_ms, 2),
                "streamed_tool_calls": [
                    {"name": tc.name, "arguments": tc.arguments} for tc in parsed_calls
                ],
                "output_preview": out_text.replace("\n", " ")[:120],
            }
        )

    total_wall_ms = (time.perf_counter() - total_wall_t0) * 1000.0
    prefix_stats = prefix_cache.stats()
    prefix_cache.clear()
    _sync_clear()

    warm_hits = [t["prefix_hit_rate"] for t in turn_results[1:]]
    tot_gen = sum(t["generated_tokens"] for t in turn_results)
    tot_jf = sum(t["jump_forward_tokens"] for t in turn_results)
    tot_calls = sum(len(t["streamed_tool_calls"]) for t in turn_results)
    tool_turns_valid = sum(
        1 for t in turn_results if t["grammar_constrained"] and len(t["streamed_tool_calls"]) >= 1
    )

    return {
        "turns": turn_results,
        "total_turns": len(turn_results),
        "total_wall_clock_ms": round(total_wall_ms, 2),
        "mean_turn_wall_clock_ms": round(total_wall_ms / max(len(turn_results), 1), 2),
        "mean_warm_prefix_hit_rate": round(sum(warm_hits) / max(len(warm_hits), 1), 4),
        "total_generated_tokens": tot_gen,
        "total_jump_forward_tokens": tot_jf,
        "jump_forward_fraction": round(tot_jf / max(tot_gen, 1), 4),
        "total_streamed_tool_calls": tot_calls,
        "tool_turns_valid": tool_turns_valid,
        "prefix_cache_stats": prefix_stats,
        "peak_memory_gb": round(peak_mem_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# B5 — Long-Context Memory & Speed Scaling (FP16 vs Q4 vs TurboQuant 3-bit)
# ---------------------------------------------------------------------------


def _run_b5_long_context_kv_scaling(
    fast_model: nn.Module,
    tokenizer: Any,
    hw: HardwareProfile,
    fast_bytes: int,
    context_lengths: Sequence[int],
    decode_tokens: int,
    max_spec_tokens: int,
) -> dict[str, Any]:
    cache_modes: tuple[tuple[str, str, int], ...] = (
        ("fp16_rollback", "rollback", 16),
        ("q4_rollback", "quantized", 4),
        ("turboquant_3bit", "turboquant", 3),
    )

    entries: list[dict[str, Any]] = []
    peak_mem_bytes = 0

    for ctx_len in context_lengths:
        ctx_len = int(ctx_len)
        fits, reason = _context_fits_ram(hw, fast_bytes, fast_model, ctx_len)
        if not fits:
            entries.append({"context_len": ctx_len, "skipped": True, "reason": reason})
            continue

        prompt_ids = _build_exact_length_tokens(
            tokenizer, ctx_len, suffix_text="Continue the technical analysis concisely."
        )
        mode_results: dict[str, Any] = {}

        for label, mode_arg, bits in cache_modes:
            _sync_clear()
            mx.reset_peak_memory()
            try:
                caches = make_rollback_cache(
                    fast_model,
                    mode=mode_arg,
                    max_spec_tokens=max_spec_tokens,
                    kv_bits=bits,
                    kv_group_size=64,
                )
                ctx_mgr = (
                    _turboquant_sdpa_dispatch(fast_model)
                    if mode_arg == "turboquant"
                    else contextlib.nullcontext()
                )
                with ctx_mgr:
                    t_pre0 = time.perf_counter()
                    last_logits = _prefill_chunked(fast_model, prompt_ids, caches, chunk_size=1024)
                    pending = int(mx.argmax(last_logits).item())
                    mx.synchronize()
                    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

                    # Warmup 2 decode steps before timing ITL
                    for _ in range(2):
                        step_logits = fast_model(mx.array([[pending]], dtype=mx.int32), cache=caches)[0, -1, :]
                        mx.eval(step_logits)
                        pending = int(mx.argmax(step_logits).item())
                    mx.synchronize()

                    itl_ms: list[float] = []
                    t_dec0 = time.perf_counter()
                    for _ in range(decode_tokens):
                        t_s = time.perf_counter()
                        step_logits = fast_model(mx.array([[pending]], dtype=mx.int32), cache=caches)[0, -1, :]
                        mx.eval(step_logits)
                        pending = int(mx.argmax(step_logits).item())
                        itl_ms.append((time.perf_counter() - t_s) * 1000.0)
                    mx.synchronize()
                    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

                kv_bytes = _cache_nbytes(caches)
                # Verify O(1) speculative rollback on every cache mode!
                trim_ok = all(
                    (not hasattr(c, "trim")) or (c.is_trimmable() and c.trim(4) == 4) for c in caches
                )
                mode_peak = int(mx.get_peak_memory())
                peak_mem_bytes = max(peak_mem_bytes, mode_peak)
                del caches
                _sync_clear()

                mode_results[label] = {
                    "supported": True,
                    "kv_memory_mb": round(kv_bytes / (1024**2), 3),
                    "prefill_ms": round(prefill_ms, 2),
                    "decode_tok_s": round(decode_tokens / max(decode_ms / 1000.0, 1e-6), 2),
                    "itl": _itl_percentiles(itl_ms),
                    "rollback_verified": trim_ok,
                    "peak_memory_gb": round(mode_peak / (1024**3), 3),
                }
            except Exception as exc:
                _sync_clear()
                mode_results[label] = {
                    "supported": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }

        fp16_mb = mode_results.get("fp16_rollback", {}).get("kv_memory_mb", 0.0)
        for label in ("q4_rollback", "turboquant_3bit"):
            m = mode_results.get(label, {})
            if m.get("supported") and m.get("kv_memory_mb", 0.0) > 0 and fp16_mb > 0:
                m["compression_vs_fp16"] = round(fp16_mb / m["kv_memory_mb"], 2)

        entries.append(
            {
                "context_len": ctx_len,
                "skipped": False,
                "caches": mode_results,
            }
        )

    valid = [e for e in entries if not e.get("skipped")]
    max_tq_comp = max(
        (
            e["caches"].get("turboquant_3bit", {}).get("compression_vs_fp16", 0.0)
            for e in valid
        ),
        default=0.0,
    )
    max_q4_comp = max(
        (
            e["caches"].get("q4_rollback", {}).get("compression_vs_fp16", 0.0)
            for e in valid
        ),
        default=0.0,
    )
    return {
        "sweep": entries,
        "max_q4_compression_vs_fp16": round(max_q4_comp, 2),
        "max_turboquant_3bit_compression_vs_fp16": round(max_tq_comp, 2),
        "peak_memory_gb": round(peak_mem_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# B6 — Multi-Agent Concurrency (C = 1, 2, 4 via BatchGenerator vs Sequential)
# ---------------------------------------------------------------------------


def _run_b6_concurrency(
    fast_model: nn.Module,
    tokenizer: Any,
    eos_ids: list[int],
    concurrencies: Sequence[int],
    max_tokens: int,
    wired_fraction: float,
    max_spec_tokens: int,
) -> dict[str, Any]:
    gen_mod = importlib.import_module("mlx_lm.generate")
    BatchGenerator = gen_mod.BatchGenerator

    max_c = max(int(c) for c in concurrencies)
    base_tasks = [
        "Explain why Apple M5 Pro NAX accelerates K=16 speculative verification.",
        "Write a concise Python ring buffer with O(1) push, pop, and rollback.",
        "Compare FP16 KV cache, 4-bit quantized KV cache, and 3-bit TurboQuant.",
        "Describe how block-hashed radix prefix caching reduces multi-turn TTFT.",
        "Outline a dual-metric tool-calling evaluator separating schema vs semantics.",
        "Explain why memory bandwidth utilization governs batch=1 LLM decode speed.",
        "Summarize zero-copy Metal unified memory benefits for local coding agents.",
        "Design a read-only speculative tool prefetcher with mutating-tool guards.",
    ]
    prompt_ids_pool: list[list[int]] = []
    for i in range(max_c):
        task = base_tasks[i % len(base_tasks)]
        text = _format_chat_prompt(
            tokenizer,
            system="You are an expert Apple Silicon systems engineer.",
            user=f"Task #{i + 1}: {task}",
        )
        prompt_ids_pool.append([int(t) for t in tokenizer.encode(text)])

    # Warm up BatchGenerator Metal pipelines once so C=1 isn't penalized by cold compilation
    stop_tokens = [[tid] for tid in eos_ids] if eos_ids else None
    warm_bg = BatchGenerator(
        fast_model,
        max_tokens=4,
        stop_tokens=stop_tokens,
        completion_batch_size=4,
        prefill_batch_size=4,
    )
    try:
        warm_bg.insert([prompt_ids_pool[0]], max_tokens=[4])
        while warm_bg.next_generated():
            pass
        mx.synchronize()
    finally:
        warm_bg.close()
    set_optimal_wired_limit(wired_fraction)
    _sync_clear()

    # Measure exact sequential latency for each individual prompt once
    seq_times_s: list[float] = []
    seq_tokens: list[int] = []
    for p_ids in prompt_ids_pool:
        c_seq = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
        t_s0 = time.perf_counter()
        s_res = autoregressive_generate(
            fast_model, p_ids, max_tokens=max_tokens, temp=0.0, eos_token_ids=eos_ids, cache=c_seq
        )
        mx.synchronize()
        seq_times_s.append(time.perf_counter() - t_s0)
        seq_tokens.append(len(s_res.tokens))
        del c_seq
    _sync_clear()

    rows: list[dict[str, Any]] = []
    peak_mem_bytes = 0

    for c_val in concurrencies:
        c_val = int(c_val)
        prompts = prompt_ids_pool[:c_val]
        mx.reset_peak_memory()
        gen = BatchGenerator(
            fast_model,
            max_tokens=max_tokens,
            stop_tokens=stop_tokens,
            completion_batch_size=max(c_val, 4),
            prefill_batch_size=max(c_val, 4),
        )
        try:
            t0 = time.perf_counter()
            uids = gen.insert(prompts, max_tokens=[max_tokens] * c_val)
            first_tok_t: dict[int, float] = {}
            finish_t: dict[int, float] = {}
            tok_counts: dict[int, int] = {uid: 0 for uid in uids}

            with gen.stats() as bstats:
                while responses := gen.next_generated():
                    now = time.perf_counter()
                    for r in responses:
                        if r.uid not in first_tok_t:
                            first_tok_t[r.uid] = now
                        if r.finish_reason != "stop":
                            tok_counts[r.uid] += 1
                        if r.finish_reason is not None:
                            finish_t[r.uid] = now
            mx.synchronize()
            wall_s = max(time.perf_counter() - t0, 1e-6)
        finally:
            gen.close()

        # Re-apply optimal wired limit (BatchGenerator.close restores previous limit)
        set_optimal_wired_limit(wired_fraction)

        c_peak = int(mx.get_peak_memory())
        peak_mem_bytes = max(peak_mem_bytes, c_peak)
        total_gen_tokens = sum(tok_counts.values())
        agg_tok_s = total_gen_tokens / wall_s
        per_stream_tok_s = agg_tok_s / max(c_val, 1)

        ttfts_ms = [(first_tok_t.get(u, t0 + wall_s) - t0) * 1000.0 for u in uids]
        stream_lats_ms = [(finish_t.get(u, t0 + wall_s) - t0) * 1000.0 for u in uids]

        seq_wall_s = sum(seq_times_s[:c_val])
        seq_tot_toks = sum(seq_tokens[:c_val])
        seq_agg_tok_s = seq_tot_toks / max(seq_wall_s, 1e-6)
        speedup_vs_seq = agg_tok_s / max(seq_agg_tok_s, 1e-6)

        rows.append(
            {
                "concurrency": c_val,
                "total_generated_tokens": total_gen_tokens,
                "wall_clock_ms": round(wall_s * 1000.0, 2),
                "aggregate_tok_s": round(agg_tok_s, 2),
                "per_stream_tok_s": round(per_stream_tok_s, 2),
                "batch_gen_tps_internal": round(float(getattr(bstats, "generation_tps", 0.0)), 2),
                "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 2),
                "mean_stream_latency_ms": round(float(np.mean(stream_lats_ms)), 2),
                "p95_stream_latency_ms": round(float(np.percentile(stream_lats_ms, 95)), 2),
                "sequential_wall_clock_ms": round(seq_wall_s * 1000.0, 2),
                "sequential_agg_tok_s": round(seq_agg_tok_s, 2),
                "throughput_speedup_vs_seq": round(speedup_vs_seq, 3),
                "peak_memory_gb": round(c_peak / (1024**3), 3),
            }
        )
        _sync_clear()

    best_row = max(rows, key=lambda r: r["aggregate_tok_s"])
    return {
        "sweep": rows,
        "best_concurrency": best_row["concurrency"],
        "peak_aggregate_tok_s": best_row["aggregate_tok_s"],
        "max_speedup_vs_sequential": round(max(r["throughput_speedup_vs_seq"] for r in rows), 3),
        "peak_memory_gb": round(peak_mem_bytes / (1024**3), 3),
    }


# ---------------------------------------------------------------------------
# B7 — Quality-Speed Pareto & `01-calls` Dual-Metric Tool Accuracy
# ---------------------------------------------------------------------------


def _eval_kv_cache_kl(
    fast_model: nn.Module,
    tokenizer: Any,
    max_spec_tokens: int,
) -> dict[str, Any]:
    """Compare 4-bit QuantizedRollbackKVCache & 3-bit TurboQuantKVCache logits vs FP16 KV."""
    text = (
        "Apple Silicon M5 Pro unified memory delivers 307 GB/s bandwidth. "
        "With TurboQuant 3-bit PolarQuant plus 1-bit QJL unbiased residual projection, "
        "long-context KV cache memory drops by 5x while preserving attention fidelity."
    )
    toks = [int(t) for t in tokenizer.encode(text)]
    if len(toks) < 16:
        return {"skipped": True}
    split = max(8, len(toks) - 10)
    prefix = toks[:split]
    cont = toks[split:]

    def _run_with_mode(mode_arg: str, bits: int) -> mx.array:
        caches = make_rollback_cache(
            fast_model, mode=mode_arg, max_spec_tokens=max_spec_tokens, kv_bits=bits, kv_group_size=64
        )
        ctx = _turboquant_sdpa_dispatch(fast_model) if mode_arg == "turboquant" else contextlib.nullcontext()
        with ctx:
            _ = fast_model(mx.array([prefix], dtype=mx.int32), cache=caches)
            step_logits = []
            for tok in cont:
                out = fast_model(mx.array([[tok]], dtype=mx.int32), cache=caches)[0, -1, :].astype(mx.float32)
                mx.eval(out)
                step_logits.append(out)
        del caches
        _sync_clear()
        return mx.stack(step_logits, axis=0)

    fp16_l = _run_with_mode("rollback", 16)
    res: dict[str, Any] = {"eval_continuation_tokens": len(cont)}
    for label, mode_arg, bits in (
        ("q4_kv_vs_fp16", "quantized", 4),
        ("turboquant_4bit_vs_fp16", "turboquant", 4),
        ("turboquant_3bit_vs_fp16", "turboquant", 3),
    ):
        try:
            cand_l = _run_with_mode(mode_arg, bits)
            log_p = nn.log_softmax(fp16_l, axis=-1)
            log_q = nn.log_softmax(cand_l, axis=-1)
            kl = float(mx.mean(mx.maximum(mx.sum(mx.exp(log_p) * (log_p - log_q), axis=-1), 0.0)).item())
            top1 = float(
                mx.mean((mx.argmax(fp16_l, axis=-1) == mx.argmax(cand_l, axis=-1)).astype(mx.float32)).item()
                * 100.0
            )
            res[label] = {"mean_kl_div": round(kl, 5), "top1_agreement_pct": round(top1, 1)}
        except Exception as exc:
            res[label] = {"skipped": True, "reason": f"{type(exc).__name__}: {exc}"}
    return res


def _build_live_tool_cases(num_cases: int) -> list[BenchmarkCase]:
    """Build balanced XML_ATEM and JSON live-model tool-calling evaluation cases."""
    templates: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]] = [
        (
            "read_pyproject",
            "Call read_file with path='/workspace/sg-infer/pyproject.toml', start_line=1, end_line=40.",
            [_AGENT_TOOLS[0]],
            [{"name": "read_file", "arguments": {"path": "/workspace/sg-infer/pyproject.toml", "start_line": 1, "end_line": 40}}],
        ),
        (
            "stat_config",
            "Call stat_path with path='/workspace/sg-infer/sg_infer/config.py'.",
            [_AGENT_TOOLS[1]],
            [{"name": "stat_path", "arguments": {"path": "/workspace/sg-infer/sg_infer/config.py"}}],
        ),
        (
            "grep_bandwidth",
            "Call grep_search with pattern='307.0' and path='/workspace/sg-infer/sg_infer/config.py'.",
            [_AGENT_TOOLS[2]],
            [{"name": "grep_search", "arguments": {"pattern": "307.0", "path": "/workspace/sg-infer/sg_infer/config.py"}}],
        ),
    ]
    cases: list[BenchmarkCase] = []
    half = max(1, num_cases // 2)
    for dialect in ("xml_atem", "json"):
        for idx in range(half):
            cid, prompt, tools, expected = templates[idx % len(templates)]
            cases.append(
                BenchmarkCase(
                    case_id=f"live_{dialect}_{idx + 1}_{cid}",
                    category="live_agent_tool",
                    dialect=dialect,  # type: ignore[arg-type]
                    prompt=prompt,
                    tools=tools,
                    expected_calls=expected,
                    allow_parallel=False,
                    wrap_tags=True,
                )
            )
    return cases


def _run_b7_quality_and_01_calls(
    fast_model: nn.Module,
    tokenizer: Any,
    eos_ids: list[int],
    calib_batches: list[mx.array],
    fp_ref_logits: list[mx.array] | None,
    stock_ref_logits: list[mx.array],
    eval_cases_limit: int,
    live_cases_count: int,
    max_spec_tokens: int,
) -> dict[str, Any]:
    mx.reset_peak_memory()
    fast_logits, fast_ppl = _eval_logits_for_batches(fast_model, calib_batches)

    lm_quality: dict[str, Any] = {
        "fast_ppl": round(fast_ppl, 4),
        "fast_vs_stock_fusion_parity": _compare_logits_quality(stock_ref_logits, fast_logits, calib_batches),
    }
    if fp_ref_logits is not None:
        lm_quality["quant_vs_fp_reference"] = _compare_logits_quality(fp_ref_logits, fast_logits, calib_batches)
    lm_quality["kv_cache_kl_vs_fp16"] = _eval_kv_cache_kl(fast_model, tokenizer, max_spec_tokens)

    # Part A: Deterministic 01-calls 50-Case Grammar & Jump-Forward Replay Suite
    compiler = ToolGrammarCompiler(tokenizer)
    evaluator = DualMetricToolEvaluator()
    full_suite = build_default_benchmark_suite()
    if eval_cases_limit < len(full_suite):
        half = max(1, eval_cases_limit // 2)
        xml_cases = [c for c in full_suite if c.dialect == "xml_atem"][:half]
        json_cases = [c for c in full_suite if c.dialect == "json"][:half]
        replay_suite = xml_cases + json_cases
    else:
        replay_suite = full_suite

    replay_preds: list[str] = []
    replay_stats: list[tuple[int, int]] = []
    for case in replay_suite:
        tot_t, jf_t, text = evaluator.measure_jump_forward_replay(case, compiler)
        replay_preds.append(text)
        replay_stats.append((tot_t, jf_t))

    # Rust bitmask microsecond overhead benchmark
    ctrl_bm = compiler.create_controller(replay_suite[0].tools, dialect=replay_suite[0].dialect)
    for _ in range(10):
        ctrl_bm.compute_bitmask_np()
    t_bm0 = time.perf_counter()
    for _ in range(100):
        ctrl_bm.compute_bitmask_np()
    bitmask_us = ((time.perf_counter() - t_bm0) / 100.0) * 1e6

    replay_summary, _ = evaluator.evaluate_batch(replay_suite, replay_preds, replay_stats)

    # Part B: Live Model End-to-End 01-calls Evaluation across XML_ATEM & JSON
    live_cases = _build_live_tool_cases(live_cases_count)
    live_preds: list[str] = []
    live_stats: list[tuple[int, int]] = []
    live_details: list[dict[str, Any]] = []

    for case in live_cases:
        fmt_hint = "<atem:function_calls> XML format" if case.dialect == "xml_atem" else "<tool_call> JSON format"
        prompt = (
            f"<|im_start|>system\nRespond ONLY with the exact tool call in {fmt_hint}.<|im_end|>\n"
            f"<|im_start|>user\n{case.prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        p_ids = [int(t) for t in tokenizer.encode(prompt)]
        ctrl = compiler.create_controller(case.tools, dialect=case.dialect, allow_parallel=False)
        orch = SpeculativeOrchestrator(
            target_model=fast_model,
            suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
            max_spec_tokens=min(8, max_spec_tokens),
            min_suffix_draft=2,
        )
        tel = StepTelemetry()
        cache = make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=max_spec_tokens)
        gres = orch.generate(
            p_ids,
            max_tokens=128,
            temp=0.0,
            eos_token_ids=eos_ids,
            grammar_controller=ctrl,
            cache=cache,
            telemetry=tel,
        )
        del cache
        out_text = tokenizer.decode(gres.tokens)
        live_preds.append(out_text)
        live_stats.append((tel.generated_tokens, tel.jump_forward_tokens))
        live_details.append(
            {
                "case_id": case.case_id,
                "dialect": case.dialect,
                "generated_tokens": tel.generated_tokens,
                "jump_forward_tokens": tel.jump_forward_tokens,
                "output_preview": out_text.replace("\n", " ")[:120],
            }
        )

    live_summary, live_case_results = evaluator.evaluate_batch(live_cases, live_preds, live_stats)
    for det, res in zip(live_details, live_case_results):
        det["parse_valid"] = res.parse_valid
        det["schema_valid"] = res.schema_valid
        det["semantic_exact_match"] = res.semantic_exact_match
        det["failure_category"] = res.failure_category

    peak_mem_gb = round(int(mx.get_peak_memory()) / (1024**3), 3)
    _sync_clear()

    return {
        "lm_quality": lm_quality,
        "grammar_replay_suite": {
            **replay_summary.to_dict(),
            "mean_rust_bitmask_us": round(bitmask_us, 2),
        },
        "live_01_calls": {
            **live_summary.to_dict(),
            "cases": live_details,
        },
        "peak_memory_gb": peak_mem_gb,
    }


# ---------------------------------------------------------------------------
# Publication-Ready Markdown Scoreboard Renderer
# ---------------------------------------------------------------------------


def render_canonical_markdown(report: dict[str, Any]) -> str:
    """Render a publication-ready Markdown scoreboard covering all 8 canonical benchmarks."""
    hw = report["hardware"]
    meta = report["model"]
    b1 = report["benchmarks"]["B1_ttft_prefill"]
    b2 = report["benchmarks"]["B2_decode_itl"]
    b3 = report["benchmarks"]["B3_mbu_effective_bw"]
    b4 = report["benchmarks"]["B4_agentic_5turn_loop"]
    b5 = report["benchmarks"]["B5_long_context_kv"]
    b6 = report["benchmarks"]["B6_concurrency"]
    b7 = report["benchmarks"]["B7_quality_01_calls"]
    b8 = report["benchmarks"]["B8_ram_efficiency"]

    quant_ref = b7["lm_quality"].get("quant_vs_fp_reference") or b7["lm_quality"]["fast_vs_stock_fusion_parity"]
    live_01 = b7["live_01_calls"]

    lines = [
        f"# Canonical 8-Metric Apple Silicon Benchmark Suite — `{meta['slug']}`",
        "",
        f"- **Hardware:** `{hw['device_name']}` (`{hw['architecture']}`), **NAX={hw['nax_available']}**, "
        f"Peak Bandwidth **{hw['peak_bandwidth_gbs']} GB/s**, Wired Budget **{b8['wired_budget_gib']:.2f} GiB**",
        f"- **Model:** `{meta['model_ref']}` (`{meta['precision_label']}`, **{meta['model_weights_gb']:.3f} GB**, "
        f"`{meta['total_params']:,}` params)",
        f"- **Elapsed:** `{report['elapsed_s']} s` | **Disk Free:** `{b8['disk_free_gib']} GiB`",
        "",
        "## Headline 8-Metric Scoreboard",
        "",
        "| ID | Benchmark | Headline Metric | Key Detail |",
        "| :--- | :--- | ---: | :--- |",
        f"| **B1** | Cold & Warm TTFT + Prefill | **{b1['peak_cold_prefill_tok_s']} tok/s** / **{b1['min_warm_ttft_ms']} ms** warm | "
        f"Up to **{b1['max_ttft_speedup_x']}×** TTFT speedup, est **{b1['peak_nax_est_tflops']} TFLOPS** NAX |",
        f"| **B2** | Decode `tok/s` + ITL Tail | **{b2['fast']['decode_tok_s']} tok/s** ({b2['speedup_vs_stock']}× vs stock) | "
        f"ITL p50/p95/p99 = `{b2['fast']['itl']['p50_ms']} / {b2['fast']['itl']['p95_ms']} / {b2['fast']['itl']['p99_ms']} ms` |",
        f"| **B3** | Physical MBU & Effective BW | **{b3['best_effective_gbs']} GB/s** (**{b3['best_effective_mbu_pct']}%** MBU) | "
        f"Dense phys `{b3['dense_physical_mbu_pct']}%` -> **{b3['best_effective_bw_multiplier']}×** via `{b3['best_mode']}` |",
        f"| **B4** | 5-Turn Agentic Tool Loop | **{b4['total_wall_clock_ms']} ms** total | "
        f"Warm prefix hit **{b4['mean_warm_prefix_hit_rate']*100:.1f}%**, JF skipped **{b4['total_jump_forward_tokens']}** toks ({b4['jump_forward_fraction']*100:.1f}%) |",
        f"| **B5** | Long-Context KV Scaling | **{b5['max_turboquant_3bit_compression_vs_fp16']}×** TQ-3b / **{b5['max_q4_compression_vs_fp16']}×** Q4 | "
        f"FP16 vs 4-bit vs 3-bit PolarQuant+QJL with O(1) rollback |",
        f"| **B6** | Multi-Agent Concurrency | **{b6['peak_aggregate_tok_s']} tok/s** @ C={b6['best_concurrency']} | "
        f"**{b6['max_speedup_vs_sequential']}×** vs sequential (`BatchGenerator`) |",
        f"| **B7** | Quality & `01-calls` Tools | PPL **{b7['lm_quality']['fast_ppl']}** / KL **{quant_ref['mean_kl_div']}** | "
        f"Live `01-calls`: Parse **{live_01['parse_valid_rate']*100:.0f}%**, Schema **{live_01['schema_valid_rate']*100:.0f}%**, Semantic EM **{live_01['semantic_exact_match_rate']*100:.0f}%** |",
        f"| **B8** | Peak Unified RAM & Efficiency | **{b8['peak_unified_ram_gb']} GB** ({b8['pct_of_wired_budget']}% wired) | "
        f"**{b8['dense_tok_s_per_gb']}** dense / **{b8['spec_tok_s_per_gb']}** spec / **{b8['concurrent_tok_s_per_gb']}** conc tok/s per GB |",
        "",
        "---",
        "",
        "## B1 — Cold & Warm TTFT + Prefill `tok/s`",
        "",
        "| Context Len | Cold TTFT (ms) | Cold Prefill (tok/s) | Est NAX TFLOPS | Warm Prefix Hit | Warm TTFT (ms) | TTFT Speedup | <100ms |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in b1["sweep"]:
        if r.get("skipped"):
            lines.append(f"| {r['context_len']} | skipped | — | — | — | — | — | {r['reason']} |")
        else:
            lines.append(
                f"| {r['context_len']} | {r['cold_ttft_ms']} | **{r['cold_prefill_tok_s']}** | "
                f"{r['cold_nax_est_tflops']} | {r['warm_prefix_hit_rate']*100:.1f}% | "
                f"**{r['warm_ttft_ms']}** | **{r['ttft_speedup_x']}×** | {r['sub_100ms_warm_ttft']} |"
            )

    lines.extend([
        "",
        "## B2 — Decode `tok/s` + Inter-Token Latency Tail (`ITL`)",
        "",
        "| Engine | Decode tok/s | TTFT (ms) | ITL p50 (ms) | ITL p95 (ms) | ITL p99 (ms) | p99/p50 Jitter | Peak Metal (GB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Stock `mlx-lm` | {b2['stock']['decode_tok_s']} | {b2['stock']['ttft_ms']} | "
        f"{b2['stock']['itl']['p50_ms']} | {b2['stock']['itl']['p95_ms']} | {b2['stock']['itl']['p99_ms']} | "
        f"{b2['stock']['itl']['jitter_p99_p50_ratio']}× | {b2['stock']['peak_memory_gb']} |",
        f"| `sg-infer` Fast Fused + Wired | **{b2['fast']['decode_tok_s']}** ({b2['speedup_vs_stock']}×) | "
        f"{b2['fast']['ttft_ms']} | {b2['fast']['itl']['p50_ms']} | {b2['fast']['itl']['p95_ms']} | "
        f"{b2['fast']['itl']['p99_ms']} | {b2['fast']['itl']['jitter_p99_p50_ratio']}× | {b2['fast']['peak_memory_gb']} |",
        "",
        f"- **Greedy Token Parity (`fast` vs `stock`):** `{b2['greedy_token_parity_pct']}%`",
        "",
        "## B3 — Physical MBU % & Effective Bandwidth Multiplier",
        "",
        "| Mode | Decode tok/s | Mean Tau | Jump-Fwd Toks | Physical GB/s (MBU %) | Effective GB/s (MBU %) | Eff BW Mult | >307 GB/s |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in b3["modes"]:
        lines.append(
            f"| `{r['mode']}` | **{r['decode_tok_s']}** | {r['mean_tau']} | {r['jump_forward_tokens']} | "
            f"{r['physical_gbs']} ({r['physical_mbu_pct']}%) | **{r['effective_gbs']} ({r['effective_mbu_pct']}%)** | "
            f"**{r['effective_bw_multiplier']}×** | {r['exceeds_physical_bw']} |"
        )

    lines.extend([
        "",
        "## B4 — End-to-End 5-Turn Agentic Tool Loop",
        "",
        "| Turn | Prompt Toks | Cached Toks | Prefix Hit % | Gen Toks | Jump-Fwd Toks | TTFT (ms) | Wall-Clock (ms) | Tool Calls |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for t in b4["turns"]:
        tc_names = ", ".join(tc["name"] for tc in t["streamed_tool_calls"]) or "summary"
        lines.append(
            f"| {t['turn']} | {t['prompt_tokens']} | {t['cached_prefix_tokens']} | "
            f"{t['prefix_hit_rate']*100:.1f}% | {t['generated_tokens']} | {t['jump_forward_tokens']} | "
            f"{t['ttft_ms']} | **{t['wall_clock_ms']}** | `{tc_names}` |"
        )
    lines.append(
        f"\n- **5-Turn Total Wall-Clock:** **{b4['total_wall_clock_ms']} ms** | "
        f"Warm Prefix Hit Mean: **{b4['mean_warm_prefix_hit_rate']*100:.1f}%** | "
        f"Jump-Forward Saved: **{b4['total_jump_forward_tokens']}** tokens ({b4['jump_forward_fraction']*100:.1f}%)"
    )

    lines.extend([
        "",
        "## B5 — Long-Context KV Cache Scaling (FP16 vs 4-bit vs TurboQuant 3-bit)",
        "",
        "| Context Len | Cache Mode | KV Footprint (MB) | Compression vs FP16 | Decode tok/s | ITL p50 / p95 (ms) | Rollback O(1) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ])
    for e in b5["sweep"]:
        if e.get("skipped"):
            lines.append(f"| {e['context_len']} | skipped | — | — | — | — | {e['reason']} |")
            continue
        for label, m in e["caches"].items():
            if not m.get("supported"):
                lines.append(f"| {e['context_len']} | `{label}` | unsupported | — | — | — | {m.get('reason', '')} |")
            else:
                comp = f"{m['compression_vs_fp16']}×" if "compression_vs_fp16" in m else "1.00×"
                lines.append(
                    f"| {e['context_len']} | `{label}` | **{m['kv_memory_mb']}** | **{comp}** | "
                    f"{m['decode_tok_s']} | {m['itl']['p50_ms']} / {m['itl']['p95_ms']} | {m['rollback_verified']} |"
                )

    lines.extend([
        "",
        "## B6 — Multi-Agent Concurrency (`BatchGenerator` vs Sequential)",
        "",
        "| Concurrency `C` | Aggregate tok/s | Per-Stream tok/s | Mean TTFT (ms) | Mean Latency (ms) | Seq tok/s | Speedup vs Seq | Peak Metal (GB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in b6["sweep"]:
        lines.append(
            f"| {r['concurrency']} | **{r['aggregate_tok_s']}** | {r['per_stream_tok_s']} | "
            f"{r['mean_ttft_ms']} | {r['mean_stream_latency_ms']} | {r['sequential_agg_tok_s']} | "
            f"**{r['throughput_speedup_vs_seq']}×** | {r['peak_memory_gb']} |"
        )

    lines.extend([
        "",
        "## B7 — Quality-Speed Pareto & `01-calls` Dual-Metric Tool Accuracy",
        "",
        f"- **Model Perplexity (`fast`):** `{b7['lm_quality']['fast_ppl']}`",
        f"- **Fused vs Stock Lossless Parity:** KL=`{b7['lm_quality']['fast_vs_stock_fusion_parity']['mean_kl_div']}`, "
        f"Top-1=`{b7['lm_quality']['fast_vs_stock_fusion_parity']['top1_agreement_pct']}%`",
    ])
    if "quant_vs_fp_reference" in b7["lm_quality"]:
        qr = b7["lm_quality"]["quant_vs_fp_reference"]
        lines.append(
            f"- **Weight Quantization vs FP Reference:** FP PPL=`{qr['ref_ppl']}` -> Quant PPL=`{qr['cand_ppl']}` "
            f"(`{qr['ppl_delta_pct']:+.2f}%`), Mean KL=`{qr['mean_kl_div']}`, Top-1=`{qr['top1_agreement_pct']}%`"
        )
    kv_kl = b7["lm_quality"].get("kv_cache_kl_vs_fp16", {})
    if "q4_kv_vs_fp16" in kv_kl and "mean_kl_div" in kv_kl["q4_kv_vs_fp16"]:
        q4_kl = kv_kl["q4_kv_vs_fp16"]
        tq4_kl = kv_kl.get("turboquant_4bit_vs_fp16", {})
        tq3_kl = kv_kl.get("turboquant_3bit_vs_fp16", {})
        lines.append(
            f"- **KV Quantization KL vs FP16:** Q4 KV KL=`{q4_kl['mean_kl_div']}` (Top-1 `{q4_kl['top1_agreement_pct']}%`) | "
            f"TurboQuant 4-bit KL=`{tq4_kl.get('mean_kl_div', 'n/a')}` (Top-1 `{tq4_kl.get('top1_agreement_pct', 'n/a')}%`) | "
            f"TurboQuant 3-bit KL=`{tq3_kl.get('mean_kl_div', 'n/a')}` (Top-1 `{tq3_kl.get('top1_agreement_pct', 'n/a')}%`)"
        )

    lines.extend([
        "",
        "| Suite / Dialect | Cases | Parse Valid % | Schema Valid % | Semantic Exact Match % | Jump-Forward % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    rep = b7["grammar_replay_suite"]
    for dname, dstats in rep.get("by_dialect", {}).items():
        lines.append(
            f"| Grammar Replay (`{dname}`) | {int(dstats['count'])} | {dstats['parse_valid_rate']*100:.1f}% | "
            f"{dstats['schema_valid_rate']*100:.1f}% | {dstats['semantic_exact_match_rate']*100:.1f}% | "
            f"**{dstats['jump_forward_fraction']*100:.1f}%** |"
        )
    for dname, dstats in live_01.get("by_dialect", {}).items():
        lines.append(
            f"| Live Model (`{dname}`) | {int(dstats['count'])} | **{dstats['parse_valid_rate']*100:.1f}%** | "
            f"**{dstats['schema_valid_rate']*100:.1f}%** | **{dstats['semantic_exact_match_rate']*100:.1f}%** | "
            f"**{dstats['jump_forward_fraction']*100:.1f}%** |"
        )
    lines.append(f"\n- **Rust `llguidance` Bitmask Latency:** `{rep['mean_rust_bitmask_us']} µs/tok`")

    lines.extend([
        "",
        "## B8 — Peak Unified RAM & Efficiency",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Model Weights | **{b8['model_weights_gb']} GB** |",
        f"| Peak Unified Metal RAM (B1–B7) | **{b8['peak_unified_ram_gb']} GB** |",
        f"| Process RSS (after suite) | {b8['rss_gb']} GB |",
        f"| Wired Working Set Budget | {b8['wired_budget_gib']} GiB |",
        f"| % of Wired Budget Used | **{b8['pct_of_wired_budget']}%** |",
        f"| Dense Efficiency (`tok/s per GB`) | **{b8['dense_tok_s_per_gb']}** |",
        f"| Speculative Efficiency (`tok/s per GB`) | **{b8['spec_tok_s_per_gb']}** |",
        f"| Concurrent Efficiency (`tok/s per GB`) | **{b8['concurrent_tok_s_per_gb']}** |",
        f"| Free Disk Headroom | {b8['disk_free_gib']} GiB |",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public Orchestrator: run_canonical_benchmark(...)
# ---------------------------------------------------------------------------


def run_canonical_benchmark(
    model_path: str | Path,
    *,
    draft_model_path: str | Path | None = None,
    output_dir: Path | str | None = DEFAULT_RESULTS_DIR,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    quantize_mode: str = "affine",
    b1_context_lengths: Sequence[int] | None = None,
    b2_decode_tokens: int | None = None,
    b3_decode_tokens: int | None = None,
    b4_max_tokens_per_turn: int | None = None,
    b5_context_lengths: Sequence[int] | None = None,
    b5_decode_tokens: int | None = None,
    b6_concurrencies: Sequence[int] = (1, 2, 4),
    b6_max_tokens: int | None = None,
    b7_eval_cases: int | None = None,
    b7_live_cases: int | None = None,
    prefix_block_size: int = 256,
    wired_fraction: float = 0.90,
    max_spec_tokens: int = 16,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the complete Canonical 8-Metric Apple Silicon Benchmark Suite on any local MLX model."""
    t_suite0 = time.perf_counter()
    hw = detect_hardware()

    resolved = resolve_local_model(str(model_path))
    if resolved is None:
        cand = Path(model_path).expanduser()
        if not cand.exists():
            raise FileNotFoundError(
                f"Local MLX model not found for {model_path!r}. "
                "Provide a cached local path or repo ID present in ~/.local/share/standard-gaussian/models."
            )
        resolved = cand

    slug = _model_slug(model_path, resolved)

    # Resolve defaults for full vs quick smoke mode
    eff_b1_ctx = tuple(b1_context_lengths) if b1_context_lengths is not None else (
        (256, 1024, 2048) if quick else (512, 2048, 8192, 16384)
    )
    eff_b2_toks = b2_decode_tokens if b2_decode_tokens is not None else (48 if quick else 96)
    eff_b3_toks = b3_decode_tokens if b3_decode_tokens is not None else (64 if quick else 96)
    eff_b4_toks = b4_max_tokens_per_turn if b4_max_tokens_per_turn is not None else (64 if quick else 80)
    eff_b5_ctx = tuple(b5_context_lengths) if b5_context_lengths is not None else (
        (256, 1024, 2048) if quick else (2048, 8192, 16384)
    )
    eff_b5_toks = b5_decode_tokens if b5_decode_tokens is not None else (8 if quick else 16)
    eff_b6_toks = b6_max_tokens if b6_max_tokens is not None else (24 if quick else 48)
    eff_b7_eval = b7_eval_cases if b7_eval_cases is not None else (20 if quick else 50)
    eff_b7_live = b7_live_cases if b7_live_cases is not None else (4 if quick else 6)

    # Load stock model cleanly
    model, tokenizer = mlx_lm.load(str(resolved))
    mx.eval(model.parameters())
    eos_ids = _get_eos_ids(tokenizer)
    already_quantized = _is_model_quantized(model)

    calib_batches = [
        mx.array([tokenizer.encode(txt)], dtype=mx.int32)
        for txt in _CALIBRATION_TEXTS
        if len(tokenizer.encode(txt)) >= 4
    ]

    fp_ref_logits: list[mx.array] | None = None
    precision_label = "native-prequantized" if already_quantized else "fp16/bf16"

    if not already_quantized and quantize_bits is not None:
        # Capture lightweight FP reference logits for B7 BEFORE in-place quantization!
        fp_ref_logits, _ = _eval_logits_for_batches(model, calib_batches)
        nn.quantize(model, group_size=quantize_group_size, bits=quantize_bits, mode=quantize_mode)
        mx.eval(model.parameters())
        precision_label = f"{quantize_bits}bit-{quantize_mode}-gs{quantize_group_size}"
        _sync_clear()

    stock_bytes = model_parameter_bytes(model)
    total_params = count_model_parameters(model)

    # Capture stock reference logits (for B7 lossless fusion check) & B2 stock decode baseline
    stock_ref_logits, _ = _eval_logits_for_batches(model, calib_batches)

    b2_prompt = _format_chat_prompt(
        tokenizer,
        system="You are an expert Apple Silicon systems engineer.",
        user="Write a concise Python LRU cache class using OrderedDict with get and put.",
    )
    b2_prompt_ids = [int(t) for t in tokenizer.encode(b2_prompt)]

    stock_tokens, b2_stock = _run_b2_decode_variant(
        model,
        b2_prompt_ids,
        eos_ids,
        max_tokens=eff_b2_toks,
        model_bytes=stock_bytes,
        use_rollback_cache=False,
        max_spec_tokens=max_spec_tokens,
    )

    # Upgrade to sg-infer Fast Fused Model + Optimal Wired Metal Memory
    wired_limit_bytes = set_optimal_wired_limit(wired_fraction)
    fast_model = optimize_generic_decoder(model, use_dual_path=True, use_teal=False)
    mx.eval(fast_model.parameters())
    fast_bytes = model_parameter_bytes(fast_model)
    _sync_clear()

    # Complete B2 (Fast Fused + Wired)
    fast_tokens, b2_fast = _run_b2_decode_variant(
        fast_model,
        b2_prompt_ids,
        eos_ids,
        max_tokens=eff_b2_toks,
        model_bytes=fast_bytes,
        use_rollback_cache=True,
        max_spec_tokens=max_spec_tokens,
    )
    matched = sum(a == b for a, b in zip(stock_tokens, fast_tokens))
    parity_pct = 100.0 * matched / max(min(len(stock_tokens), len(fast_tokens)), 1)
    b2_res = {
        "stock": b2_stock,
        "fast": b2_fast,
        "speedup_vs_stock": round(b2_fast["decode_tok_s"] / max(b2_stock["decode_tok_s"], 1e-6), 3),
        "greedy_token_parity_pct": round(parity_pct, 2),
        "peak_memory_gb": max(b2_stock["peak_memory_gb"], b2_fast["peak_memory_gb"]),
    }

    # B1 — Cold & Warm TTFT + Prefill tok/s
    b1_res = _run_b1_ttft_prefill(
        fast_model,
        tokenizer,
        hw,
        fast_bytes,
        total_params,
        context_lengths=eff_b1_ctx,
        prefix_block_size=prefix_block_size,
        max_spec_tokens=max_spec_tokens,
    )

    # B3 — Physical MBU % & Effective Bandwidth Multiplier
    b3_res = _run_b3_mbu_and_effective_bw(
        fast_model,
        tokenizer,
        hw,
        fast_bytes,
        eos_ids,
        decode_tokens=eff_b3_toks,
        max_spec_tokens=max_spec_tokens,
        draft_model_path=draft_model_path,
        quantize_bits=quantize_bits,
        quantize_group_size=quantize_group_size,
    )

    # B4 — End-to-End 5-Turn Agentic Tool Loop
    b4_res = _run_b4_agentic_5turn_loop(
        fast_model,
        tokenizer,
        fast_bytes,
        eos_ids,
        max_tokens_per_turn=eff_b4_toks,
        prefix_block_size=prefix_block_size,
        max_spec_tokens=max_spec_tokens,
    )

    # B5 — Long-Context Memory & Speed Scaling (FP16 vs Q4 vs TurboQuant 3-bit)
    b5_res = _run_b5_long_context_kv_scaling(
        fast_model,
        tokenizer,
        hw,
        fast_bytes,
        context_lengths=eff_b5_ctx,
        decode_tokens=eff_b5_toks,
        max_spec_tokens=max_spec_tokens,
    )

    # B6 — Multi-Agent Concurrency (C = 1, 2, 4 via BatchGenerator)
    b6_res = _run_b6_concurrency(
        fast_model,
        tokenizer,
        eos_ids,
        concurrencies=b6_concurrencies,
        max_tokens=eff_b6_toks,
        wired_fraction=wired_fraction,
        max_spec_tokens=max_spec_tokens,
    )

    # B7 — Quality-Speed Pareto & 01-calls Dual-Metric Tool Accuracy
    b7_res = _run_b7_quality_and_01_calls(
        fast_model,
        tokenizer,
        eos_ids,
        calib_batches=calib_batches,
        fp_ref_logits=fp_ref_logits,
        stock_ref_logits=stock_ref_logits,
        eval_cases_limit=eff_b7_eval,
        live_cases_count=eff_b7_live,
        max_spec_tokens=max_spec_tokens,
    )

    # B8 — Peak Unified RAM (GB) & Efficiency (tok/s per GB, % of 37.4 GiB wired budget)
    snap = take_system_snapshot()
    per_bench_peak = {
        "B1": b1_res["peak_memory_gb"],
        "B2": b2_res["peak_memory_gb"],
        "B3": b3_res["peak_memory_gb"],
        "B4": b4_res["peak_memory_gb"],
        "B5": b5_res["peak_memory_gb"],
        "B6": b6_res["peak_memory_gb"],
        "B7": b7_res["peak_memory_gb"],
    }
    peak_unified_ram_gb = max(max(per_bench_peak.values()), snap.peak_metal_gb, fast_bytes / (1024**3))
    wired_budget_gib = (
        hw.recommended_working_set_bytes / (1024**3)
        if hw.recommended_working_set_bytes > 0
        else 37.44
    )
    pct_wired = 100.0 * peak_unified_ram_gb / max(wired_budget_gib, 1e-6)
    model_weights_gb = fast_bytes / (1024**3)

    b8_res = {
        "model_weights_gb": round(model_weights_gb, 3),
        "peak_unified_ram_gb": round(peak_unified_ram_gb, 3),
        "active_metal_gb": snap.active_metal_gb,
        "rss_gb": snap.rss_gb,
        "wired_budget_gib": round(wired_budget_gib, 2),
        "wired_limit_set_gib": round(wired_limit_bytes / (1024**3), 2),
        "pct_of_wired_budget": round(pct_wired, 2),
        "dense_tok_s_per_gb": round(b2_fast["decode_tok_s"] / max(peak_unified_ram_gb, 1e-3), 2),
        "spec_tok_s_per_gb": round(b3_res["best_decode_tok_s"] / max(peak_unified_ram_gb, 1e-3), 2),
        "concurrent_tok_s_per_gb": round(b6_res["peak_aggregate_tok_s"] / max(peak_unified_ram_gb, 1e-3), 2),
        "per_benchmark_peak_gb": per_bench_peak,
        "disk_free_gib": round(disk_free_gib("/"), 2),
    }

    del fast_model, model, fp_ref_logits, stock_ref_logits
    _sync_clear()

    report: dict[str, Any] = {
        "suite_version": "canonical-8-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t_suite0, 2),
        "hardware": hw.__dict__,
        "model": {
            "model_ref": str(model_path),
            "resolved_path": str(resolved),
            "slug": slug,
            "precision_label": precision_label,
            "already_quantized": already_quantized,
            "total_params": total_params,
            "model_bytes": fast_bytes,
            "model_weights_gb": round(model_weights_gb, 3),
        },
        "benchmarks": {
            "B1_ttft_prefill": b1_res,
            "B2_decode_itl": b2_res,
            "B3_mbu_effective_bw": b3_res,
            "B4_agentic_5turn_loop": b4_res,
            "B5_long_context_kv": b5_res,
            "B6_concurrency": b6_res,
            "B7_quality_01_calls": b7_res,
            "B8_ram_efficiency": b8_res,
        },
    }

    md_text = render_canonical_markdown(report)
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_file = out_path / f"canonical_{slug}.json"
        md_file = out_path / f"canonical_{slug}.md"
        json_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_file.write_text(md_text, encoding="utf-8")
        report["artifacts"] = {"json": str(json_file), "markdown": str(md_file)}

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Canonical 8-Metric Apple Silicon Inference-Time Benchmark Suite."
    )
    parser.add_argument("--model", required=True, help="Local MLX model path or cached repo ID.")
    parser.add_argument("--draft-model", default=None, help="Optional smaller local MLX draft model.")
    parser.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR), help="Directory for JSON/MD output.")
    parser.add_argument("--bits", type=int, default=4, help="In-memory quantization bits if model is FP (0=none).")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke-sized context sweep (256/1024/2048).")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = _parse_args()
    res = run_canonical_benchmark(
        cli_args.model,
        draft_model_path=cli_args.draft_model,
        output_dir=Path(cli_args.output_dir),
        quantize_bits=(cli_args.bits if cli_args.bits > 0 else None),
        quick=cli_args.quick,
    )
    print(Path(res["artifacts"]["markdown"]).read_text(encoding="utf-8"))
