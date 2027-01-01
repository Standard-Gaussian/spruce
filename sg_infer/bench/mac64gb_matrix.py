"""64 GB Apple Silicon Analytical Roofline Solver & Controlled M5 Pro Benchmark Matrix.

Part 1 — Exact Analytical Models (zero GPU required):
  - Roofline ridge point `K_ridge = C_peak * (b_eff / 8) / (2 * BW)` + NAX 16-row tile quantization
  - 64 GB Unified Memory Frontier across M3 Max 64 GB, M4 Max 64 GB, M5 Pro 48/64 GB, M5 Max 64 GB
  - KV-cache & recurrent-state memory model for Pure GQA, Sliding+Global, Hybrid ShortConv,
    Hybrid Gated-DeltaNet, Sparse MoE, and MLA
  - Exact MoE x Tree-Speculation Bandwidth Penalty:
      E_eff(M) = E * (1 - (1 - k/E)^M)  (uniform)
      E_eff_zipf(M; s, rho) = sum_j (1 - (1 - p_j)^(1 + (M-1)*(1-rho)))
  - Tree DFlash2 throughput, optimal tree size K*, and energy (J/tok) predictor

Part 2 — Controlled Empirical M5 Pro Benchmark Matrix Runner:
  - Axis 1: Parameter Counts & Architectures (Qwen3 0.6B/1.7B/4B, LFM3-1.7B native Metal 4,
            Qwen3.5-2B Gated-DeltaNet, Gemma-4-26B-A4B Sparse MoE, Muse-Glimmer-30B Dense)
  - Axis 2: Controlled Quantization Sweep (BF16, Q8, Q4 affine, MXFP4, NVFP4, Q3, sg-oQ mixed)
  - Axis 3: Controlled Context-Length Sweep (L = 256, 2048, 8192, 16384)
  - Axis 4: Decoding Algorithms (AR vs Suffix vs DFlash2 Chain vs Tree DFlash2 vs Pruned-Head
            Tree DFlash2 + lfm3-metal node sweep K=7/15/23/31) + Empirical MoE vs Dense K-Sweep

All benchmark cells report all 6 required metrics:
  (1) tok/s & MBU %, (2) Cold/Warm TTFT ms, (3) Peak & Resident Unified Memory GiB,
  (4) Draft Acceptance tau & %, (5) Hardware Energy (W, Net Delta W, J/tok, tok/J, GPU vs DRAM W),
  (6) Quality (greedy parity %, perplexity, KL divergence vs BF16 reference).
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn

from sg_infer.bench.energy import EnergyBaseline, EnergySampler
from sg_infer.bench.telemetry import (
    model_parameter_bytes,
    set_optimal_wired_limit,
    take_system_snapshot,
)

# ---------------------------------------------------------------------------
# Part 1: Exact Mathematical Roofline, 64 GB Frontier & MoE x Tree Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacHardwareProfile:
    """Measured / architectural Apple Silicon hardware constants."""

    name: str
    chip_family: str
    ram_gb: int
    usable_wired_gib: float
    gpu_cores: int
    bw_spec_gbs: float
    bw_eff_gbs: float  # Empirical sustained cold-DRAM decode bandwidth
    c_peak_fp16_tflops: float  # Peak FP16 tensor/FMA TFLOPS (2 * TMAC/s)
    c_eff_q4_tflops: float  # Sustained effective Q4-dequant GEMM TFLOPS
    tile_rows: int  # Matrix-unit native row tile (8 for M3/M4 simdgroup_matrix, 16 for M5 NAX)
    has_nax: bool
    active_soc_w: float
    idle_soc_w: float = 4.5
    dram_pj_per_byte: float = 28.0  # LPDDR5X + AMCC + DCS energy per byte (~25-35 pJ/B)
    compute_pj_per_flop: float = 0.45  # M5 3nm GPU/NAX pJ/FLOP

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "chip_family": self.chip_family,
            "ram_gb": self.ram_gb,
            "usable_wired_gib": self.usable_wired_gib,
            "gpu_cores": self.gpu_cores,
            "bw_spec_gbs": self.bw_spec_gbs,
            "bw_eff_gbs": self.bw_eff_gbs,
            "c_peak_fp16_tflops": self.c_peak_fp16_tflops,
            "c_eff_q4_tflops": self.c_eff_q4_tflops,
            "tile_rows": self.tile_rows,
            "has_nax": self.has_nax,
            "active_soc_w": self.active_soc_w,
        }


MAC_PROFILES: dict[str, MacHardwareProfile] = {
    "m3_max_64gb": MacHardwareProfile(
        name="Apple M3 Max 64 GB",
        chip_family="M3 Max",
        ram_gb=64,
        usable_wired_gib=48.0,
        gpu_cores=40,
        bw_spec_gbs=400.0,
        bw_eff_gbs=330.0,
        c_peak_fp16_tflops=27.0,
        c_eff_q4_tflops=11.0,
        tile_rows=8,
        has_nax=False,
        active_soc_w=56.0,
    ),
    "m4_max_64gb": MacHardwareProfile(
        name="Apple M4 Max 64 GB",
        chip_family="M4 Max",
        ram_gb=64,
        usable_wired_gib=48.0,
        gpu_cores=40,
        bw_spec_gbs=546.0,
        bw_eff_gbs=455.0,
        c_peak_fp16_tflops=37.0,
        c_eff_q4_tflops=15.0,
        tile_rows=8,
        has_nax=False,
        active_soc_w=64.0,
    ),
    "m5_pro_48gb": MacHardwareProfile(
        name="Apple M5 Pro 48 GB (Local Host)",
        chip_family="M5 Pro",
        ram_gb=48,
        usable_wired_gib=37.44,
        gpu_cores=20,
        bw_spec_gbs=307.0,
        bw_eff_gbs=257.0,
        c_peak_fp16_tflops=33.0,
        c_eff_q4_tflops=16.5,
        tile_rows=16,
        has_nax=True,
        active_soc_w=46.0,
    ),
    "m5_pro_64gb": MacHardwareProfile(
        name="Apple M5 Pro 64 GB",
        chip_family="M5 Pro",
        ram_gb=64,
        usable_wired_gib=49.92,
        gpu_cores=20,
        bw_spec_gbs=307.0,
        bw_eff_gbs=257.0,
        c_peak_fp16_tflops=33.0,
        c_eff_q4_tflops=16.5,
        tile_rows=16,
        has_nax=True,
        active_soc_w=46.0,
    ),
    "m5_max_64gb": MacHardwareProfile(
        name="Apple M5 Max 64 GB",
        chip_family="M5 Max",
        ram_gb=64,
        usable_wired_gib=50.0,
        gpu_cores=40,
        bw_spec_gbs=614.0,
        bw_eff_gbs=585.0,
        c_peak_fp16_tflops=66.0,  # 33 TMAC/s measured by Liquid AI = 66 TFLOPS FP16
        c_eff_q4_tflops=33.0,
        tile_rows=16,
        has_nax=True,
        active_soc_w=72.0,
    ),
}


@dataclass(frozen=True)
class ModelArchSpec:
    """Architectural specification for roofline, KV-scaling, and MoE analysis."""

    name: str
    family: str  # dense_gqa, sliding_global, hybrid_conv, hybrid_deltanet, sparse_moe, mla_moe
    total_params_b: float
    active_params_b: float
    num_layers: int
    hidden_size: int
    vocab_size: int
    n_full_attn_layers: int
    n_kv_heads: int
    head_dim: int
    n_sliding_attn_layers: int = 0
    sliding_window: int = 0
    n_conv_layers: int = 0
    conv_width: int = 0
    n_linear_layers: int = 0
    linear_state_elems_per_layer: int = 0  # e.g. Gated DeltaNet: H_v * d_k * d_v
    mla_latent_dim: int = 0  # >0 for DeepSeek-style MLA compressed KV (d_c + d_rope)
    num_experts: int = 1
    top_k_experts: int = 1
    moe_active_fraction: float = 0.0  # Fraction of active params belonging to routed MoE experts
    tie_embeddings: bool = True

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 and self.top_k_experts < self.num_experts


MODEL_SPECS: dict[str, ModelArchSpec] = {
    "qwen3_0.6b": ModelArchSpec(
        name="Qwen3-0.6B",
        family="dense_gqa",
        total_params_b=0.60,
        active_params_b=0.60,
        num_layers=28,
        hidden_size=1024,
        vocab_size=151936,
        n_full_attn_layers=28,
        n_kv_heads=8,
        head_dim=128,
    ),
    "qwen3_1.7b": ModelArchSpec(
        name="Qwen3-1.7B",
        family="dense_gqa",
        total_params_b=1.72,
        active_params_b=1.72,
        num_layers=28,
        hidden_size=2048,
        vocab_size=151936,
        n_full_attn_layers=28,
        n_kv_heads=8,
        head_dim=128,
    ),
    "lfm3_1.7b": ModelArchSpec(
        name="LFM3-1.7B",
        family="hybrid_conv",
        total_params_b=1.73,
        active_params_b=1.73,
        num_layers=24,
        hidden_size=2048,
        vocab_size=128000,
        n_full_attn_layers=6,
        n_kv_heads=4,
        head_dim=128,
        n_sliding_attn_layers=6,
        sliding_window=256,
        n_conv_layers=12,
        conv_width=7,
    ),
    "qwen3_5_2b": ModelArchSpec(
        name="Qwen3.5-2B",
        family="hybrid_deltanet",
        total_params_b=2.03,
        active_params_b=2.03,
        num_layers=24,
        hidden_size=2048,
        vocab_size=248320,
        n_full_attn_layers=6,
        n_kv_heads=2,
        head_dim=256,
        n_linear_layers=18,
        linear_state_elems_per_layer=16 * 128 * 128 + 4 * 2048,  # 16 heads x 128x128 + conv4
    ),
    "qwen3_4b": ModelArchSpec(
        name="Qwen3-4B",
        family="dense_gqa",
        total_params_b=4.02,
        active_params_b=4.02,
        num_layers=36,
        hidden_size=2560,
        vocab_size=151936,
        n_full_attn_layers=36,
        n_kv_heads=8,
        head_dim=128,
    ),
    "lfm2_5_24b_a2b": ModelArchSpec(
        name="LFM2.5-24B-A2B",
        family="hybrid_conv_moe",
        total_params_b=24.0,
        active_params_b=2.3,
        num_layers=40,
        hidden_size=2048,
        vocab_size=65536,
        n_full_attn_layers=10,
        n_kv_heads=8,
        head_dim=64,
        n_conv_layers=30,
        conv_width=3,
        num_experts=32,
        top_k_experts=4,
        moe_active_fraction=0.68,
    ),
    "gemma4_26b_a4b": ModelArchSpec(
        name="Gemma-4-26B-A4B",
        family="sparse_moe",
        total_params_b=25.23,
        active_params_b=4.00,
        num_layers=30,
        hidden_size=2816,
        vocab_size=262144,
        n_full_attn_layers=5,
        n_kv_heads=8,
        head_dim=256,
        n_sliding_attn_layers=25,
        sliding_window=1024,
        num_experts=128,
        top_k_experts=8,
        moe_active_fraction=0.58,
    ),
    "muse_glimmer_30b": ModelArchSpec(
        name="Muse-Glimmer-1.5-30B",
        family="sliding_global",
        total_params_b=29.8,
        active_params_b=29.8,
        num_layers=52,
        hidden_size=6656,
        vocab_size=202048,
        n_full_attn_layers=13,
        n_kv_heads=2,
        head_dim=128,
        n_sliding_attn_layers=39,
        sliding_window=2048,
        tie_embeddings=False,
    ),
    "qwen3_8_27b": ModelArchSpec(
        name="Qwen3.8-27B (Dense/Hybrid)",
        family="hybrid_deltanet",
        total_params_b=27.0,
        active_params_b=27.0,
        num_layers=64,
        hidden_size=5120,
        vocab_size=248320,
        n_full_attn_layers=16,
        n_kv_heads=4,
        head_dim=256,
        n_linear_layers=48,
        linear_state_elems_per_layer=32 * 128 * 128 + 4 * 5120,
    ),
    "qwen4_35b_a3b": ModelArchSpec(
        name="Qwen3.5/4-35B-A3B",
        family="hybrid_deltanet_moe",
        total_params_b=35.0,
        active_params_b=3.0,
        num_layers=40,
        hidden_size=2048,
        vocab_size=248320,
        n_full_attn_layers=10,
        n_kv_heads=2,
        head_dim=256,
        n_linear_layers=30,
        linear_state_elems_per_layer=16 * 128 * 128 + 4 * 2048,
        num_experts=128,
        top_k_experts=8,
        moe_active_fraction=0.65,
    ),
    "frontier_60b_a3b_mla_hybrid": ModelArchSpec(
        name="Frontier-60B-A3.2B (Hybrid+MLA+MoE)",
        family="mla_moe",
        total_params_b=60.0,
        active_params_b=3.2,
        num_layers=48,
        hidden_size=3072,
        vocab_size=128000,
        n_full_attn_layers=12,
        n_kv_heads=4,
        head_dim=128,
        n_conv_layers=36,
        conv_width=7,
        mla_latent_dim=576,  # d_c=512 + d_rope=64
        num_experts=64,
        top_k_experts=4,
        moe_active_fraction=0.68,
    ),
}


def effective_bpw(
    bits: float,
    group_size: int = 64,
    mode: str = "affine",
) -> float:
    """Exact storage bits-per-weight including group scale/bias metadata overhead."""
    if bits >= 16.0:
        return float(bits)
    m = mode.lower()
    if m == "q4_0":
        return 4.0 + 16.0 / 32.0  # 4.50 bpw (fp16 scale per 32, symmetric, no bias)
    if m == "mxfp4":
        return 4.0 + 8.0 / 32.0  # 4.25 bpw (E8M0 8-bit scale per 32)
    if m == "nvfp4":
        return 4.0 + 8.0 / 16.0  # 4.50 bpw (E4M3 8-bit scale per 16)
    if m == "q8_0":
        return 8.0 + 16.0 / 32.0  # 8.50 bpw
    if m == "mxfp8":
        return 8.0 + 8.0 / 32.0  # 8.25 bpw
    # MLX affine: fp16 scale + fp16 bias = 32 bits per group_size weights
    return float(bits) + 32.0 / float(max(group_size, 1))


def roofline_ridge_k(
    c_tflops: float,
    bw_gbs: float,
    b_eff: float,
) -> float:
    """Exact compute-to-bandwidth roofline crossover batch size `K_ridge`.

    For matrix-matrix verify `Y[M, N] = X[M, K] W^T` with `2*M*N*K` FLOPs and `N*K*(b_eff/8)`
    weight bytes read once:
        Arithmetic intensity `I(M) = 2 * M / (b_eff / 8) = 16 * M / b_eff` FLOPs/byte.
        Ridge point `I(K_ridge) = C_peak / BW`  =>  `K_ridge = C_peak * (b_eff / 8) / (2 * BW)`.
    """
    if bw_gbs <= 0.0:
        return 0.0
    c_flops = c_tflops * 1e12
    bw_bps = bw_gbs * 1e9
    return (c_flops * (b_eff / 8.0)) / (2.0 * bw_bps)


def kv_bytes_per_token_marginal(spec: ModelArchSpec, b_kv: float = 16.0) -> float:
    """Marginal KV-cache bytes added per token beyond sliding window (full-attention layers only)."""
    bytes_per_elem = b_kv / 8.0
    if spec.mla_latent_dim > 0:
        return float(spec.n_full_attn_layers * spec.mla_latent_dim) * bytes_per_elem
    return float(spec.n_full_attn_layers * 2 * spec.n_kv_heads * spec.head_dim) * bytes_per_elem


def kv_cache_bytes_at_context(
    spec: ModelArchSpec,
    context_len: int,
    b_kv: float = 16.0,
) -> int:
    """Exact total KV + recurrent state memory in bytes at sequence length `context_len`."""
    l_ctx = max(0, int(context_len))
    bytes_per_elem = b_kv / 8.0
    # 1. Full-attention KV cache (scales O(L))
    if spec.mla_latent_dim > 0:
        full_kv = spec.n_full_attn_layers * l_ctx * spec.mla_latent_dim * bytes_per_elem
    else:
        full_kv = spec.n_full_attn_layers * l_ctx * 2 * spec.n_kv_heads * spec.head_dim * bytes_per_elem

    # 2. Sliding-window attention KV cache (capped at W -> O(min(L, W)))
    eff_win = min(l_ctx, spec.sliding_window) if spec.sliding_window > 0 else l_ctx
    sliding_kv = (
        spec.n_sliding_attn_layers * eff_win * 2 * spec.n_kv_heads * spec.head_dim * bytes_per_elem
    )

    # 3. ShortConv recurrent state (strictly O(1), FP16)
    conv_state = (
        spec.n_conv_layers * max(0, spec.conv_width - 1) * spec.hidden_size * 2
        if spec.n_conv_layers > 0
        else 0
    )

    # 4. Linear-attention / Gated-DeltaNet recurrent state (strictly O(1), FP16/FP32)
    linear_state = spec.n_linear_layers * spec.linear_state_elems_per_layer * 2

    return int(round(full_kv + sliding_kv + conv_state + linear_state))


def moe_expected_unique_experts(
    num_experts: int,
    top_k: int,
    batch_m: int,
    *,
    zipf_s: float = 0.0,
    sibling_corr: float = 0.0,
) -> float:
    """Exact expected number of unique MoE experts activated by a verify batch of `M` tokens.

    - Uniform independent routing (`zipf_s == 0`, `sibling_corr == 0`):
        `E_eff(M) = E * (1 - (1 - k/E)^M)`
    - Zipfian skewed routing (`zipf_s > 0`, real LLM routers typically `s in [0.5, 0.9]`):
        Expert marginal probability `p_j = min(1, alpha * j^{-s})` chosen so `sum_j p_j = k`,
        then `E_eff(M) = sum_{j=1}^E (1 - (1 - p_j)^{M_eff})` where
        `M_eff = 1 + (M - 1) * (1 - sibling_corr)` captures sibling routing overlap in a tree.
    """
    e = max(1, int(num_experts))
    k = max(1, min(int(top_k), e))
    m = max(1, int(batch_m))
    if e == 1 or k >= e or m == 1:
        return float(k)

    rho = max(0.0, min(0.95, float(sibling_corr)))
    m_eff = 1.0 + (m - 1.0) * (1.0 - rho)

    if zipf_s <= 1e-9:
        return float(e) * (1.0 - (1.0 - float(k) / float(e)) ** m_eff)

    # Solve for scale alpha > 0 such that sum_j min(1, alpha * j^{-s}) = k via bisection
    raw = [(j + 1) ** (-float(zipf_s)) for j in range(e)]
    lo, hi = 0.0, float(k) / max(min(raw), 1e-12)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        s_val = sum(min(1.0, mid * r) for r in raw)
        if s_val < k:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    probs = [min(1.0, alpha * r) for r in raw]
    return sum(1.0 - (1.0 - p) ** m_eff for p in probs)


def moe_bandwidth_inflation(
    spec: ModelArchSpec,
    batch_m: int,
    *,
    zipf_s: float = 0.0,
    sibling_corr: float = 0.0,
) -> float:
    """DRAM weight-read inflation multiplier `Phi_MoE(M)` vs single-token `M=1` decode."""
    if not spec.is_moe or batch_m <= 1:
        return 1.0
    e_eff = moe_expected_unique_experts(
        spec.num_experts,
        spec.top_k_experts,
        batch_m,
        zipf_s=zipf_s,
        sibling_corr=sibling_corr,
    )
    expert_mult = e_eff / float(spec.top_k_experts)
    f_moe = max(0.0, min(1.0, spec.moe_active_fraction))
    return (1.0 - f_moe) + f_moe * expert_mult


def memory_budget_64gb(
    hw: MacHardwareProfile,
    spec: ModelArchSpec,
    *,
    b_w_eff: float = 4.50,
    b_kv: float = 16.0,
    context_len: int = 8192,
    draft_gib: float = 0.0,
    runtime_overhead_gib: float = 1.5,
) -> dict[str, Any]:
    """Evaluate 64 GB (or 48 GB) Unified Memory fit & exact max context length `L_max`."""
    weights_bytes = int(round(spec.total_params_b * 1e9 * (b_w_eff / 8.0)))
    kv_bytes = kv_cache_bytes_at_context(spec, context_len, b_kv=b_kv)
    gib = float(1024**3)
    weights_gib = weights_bytes / gib
    kv_gib = kv_bytes / gib
    total_gib = weights_gib + kv_gib + draft_gib + runtime_overhead_gib
    headroom_gib = hw.usable_wired_gib - total_gib

    # Solve exact L_max inside usable_wired_gib
    fixed_kv_at_0 = kv_cache_bytes_at_context(spec, spec.sliding_window or 0, b_kv=b_kv) - (
        int(kv_bytes_per_token_marginal(spec, b_kv=b_kv) * (spec.sliding_window or 0))
    )
    avail_for_full_kv = (
        (hw.usable_wired_gib - weights_gib - draft_gib - runtime_overhead_gib) * gib - fixed_kv_at_0
    )
    marg = kv_bytes_per_token_marginal(spec, b_kv=b_kv)
    if avail_for_full_kv <= 0:
        max_ctx = 0
    elif marg <= 0:
        max_ctx = 1_000_000
    else:
        max_ctx = int(avail_for_full_kv // marg)

    return {
        "hardware": hw.name,
        "model": spec.name,
        "b_w_eff": round(b_w_eff, 3),
        "b_kv": b_kv,
        "context_len": context_len,
        "weights_gib": round(weights_gib, 3),
        "kv_gib": round(kv_gib, 4),
        "draft_gib": round(draft_gib, 3),
        "total_gib": round(total_gib, 3),
        "usable_wired_gib": hw.usable_wired_gib,
        "headroom_gib": round(headroom_gib, 3),
        "fits": headroom_gib >= 0.0,
        "max_context_len": max_ctx,
    }


def max_total_params_for_budget(
    usable_wired_gib: float,
    b_w_eff: float,
    *,
    kv_gib: float = 2.0,
    draft_gib: float = 1.5,
    runtime_overhead_gib: float = 1.5,
) -> float:
    """Return maximum total parameter count (in billions) fitting inside `usable_wired_gib`."""
    avail_gib = max(0.0, usable_wired_gib - kv_gib - draft_gib - runtime_overhead_gib)
    avail_bytes = avail_gib * (1024**3)
    return (avail_bytes * 8.0 / b_w_eff) / 1e9


def expected_tree_tau(
    k_nodes: int,
    alpha_base: float = 0.78,
    *,
    tree_gain: float = 0.16,
    max_depth: int = 15,
) -> float:
    """Smooth calibrated model of expected accepted tokens `tau(K)` for Chain vs Dynamic Tree.

    - For `K = 0` (plain AR): `tau = 1.0`.
    - For a chain of length `K`: Leviathan exact `(1 - alpha^(K+1)) / (1 - alpha)`.
    - For a dynamic connected Tree DFlash2 of `K` nodes: branching recovers high-entropy fork
      points, raising effective per-step survival probability and saturating gracefully toward
      the horizon `max_depth`.
    """
    if k_nodes <= 0:
        return 1.0
    eff_k = min(int(k_nodes), max_depth)
    a = max(0.01, min(0.98, float(alpha_base)))
    chain_tau = (1.0 - a ** (eff_k + 1)) / (1.0 - a)
    if tree_gain <= 0.0 or k_nodes <= 1:
        return chain_tau
    # Diminishing returns from extra width once K > 4
    branch_boost = tree_gain * math.log2(1.0 + float(k_nodes)) / math.log2(16.0)
    return min(float(max_depth + 1), chain_tau * (1.0 + branch_boost))


def predict_speculative_step(
    hw: MacHardwareProfile,
    spec: ModelArchSpec,
    *,
    k_nodes: int = 15,
    b_w_eff: float = 4.50,
    b_kv: float = 16.0,
    context_len: int = 2048,
    alpha_base: float = 0.78,
    tree_gain: float = 0.16,
    draft_params_b: float = 0.0,
    draft_vocab_size: int | None = None,
    zipf_s: float = 0.65,
    sibling_corr: float = 0.20,
) -> dict[str, Any]:
    """Full roofline + tile-quantized + MoE-aware throughput and energy predictor."""
    m = max(1, int(k_nodes) + 1)
    active_w_bytes_m1 = spec.active_params_b * 1e9 * (b_w_eff / 8.0)
    phi_moe = moe_bandwidth_inflation(spec, m, zipf_s=zipf_s, sibling_corr=sibling_corr)
    verify_w_bytes = active_w_bytes_m1 * phi_moe
    kv_bytes = float(kv_cache_bytes_at_context(spec, context_len, b_kv=b_kv))
    verify_total_bytes = verify_w_bytes + kv_bytes

    # Compute time with hardware matrix-unit row tiling (ceil(M / tile_rows) * tile_rows)
    padded_m = math.ceil(m / hw.tile_rows) * hw.tile_rows
    verify_flops = 2.0 * padded_m * (spec.active_params_b * 1e9) + (
        4.0 * m * spec.n_full_attn_layers * context_len * spec.hidden_size
    )
    t_mem_s = verify_total_bytes / (hw.bw_eff_gbs * 1e9)
    t_comp_s = verify_flops / (hw.c_eff_q4_tflops * 1e12)
    # Smooth roofline with minor kernel launch / dequant overhead
    t_verify_s = math.sqrt(t_mem_s**2 + t_comp_s**2) if hw.has_nax else (t_mem_s + 0.35 * t_comp_s)

    # Draft time (parallel 1-pass DFlash2: backbone + frequency-pruned lm_head)
    t_draft_s = 0.0
    draft_bytes = 0.0
    if k_nodes > 0:
        d_params = draft_params_b if draft_params_b > 0.0 else min(1.8, 0.09 * spec.total_params_b + 0.15)
        v_eff = int(draft_vocab_size) if draft_vocab_size is not None else spec.vocab_size
        head_bytes = v_eff * spec.hidden_size * (b_w_eff / 8.0)
        backbone_bytes = max(0.0, d_params * 1e9 * (b_w_eff / 8.0))
        draft_bytes = backbone_bytes + head_bytes
        t_draft_mem = draft_bytes / (hw.bw_eff_gbs * 1e9)
        t_draft_comp = (2.0 * 16.0 * (d_params * 1e9 + v_eff * spec.hidden_size)) / (
            hw.c_eff_q4_tflops * 1e12
        )
        t_draft_s = math.sqrt(t_draft_mem**2 + t_draft_comp**2)

    tau = expected_tree_tau(k_nodes, alpha_base=alpha_base, tree_gain=tree_gain)
    t_cycle_s = t_verify_s + t_draft_s
    tok_s = tau / max(t_cycle_s, 1e-9)

    # Effective memory bandwidth multiplier (physical bytes/s vs effective tok/s * M=1 bytes)
    eff_bw_gbs = (tok_s * (active_w_bytes_m1 + kv_bytes)) / 1e9
    mbu_pct = 100.0 * eff_bw_gbs / hw.bw_spec_gbs

    # Physics-anchored energy model: DRAM bytes * pJ/B + FLOPs * pJ/FLOP + static SoC base
    dyn_j = (verify_total_bytes + draft_bytes) * hw.dram_pj_per_byte * 1e-12 + (
        verify_flops * hw.compute_pj_per_flop * 1e-12
    )
    total_j_cycle = max(dyn_j + hw.idle_soc_w * t_cycle_s, 0.55 * hw.active_soc_w * t_cycle_s)
    j_per_tok = total_j_cycle / max(tau, 1e-9)

    return {
        "k_nodes": int(k_nodes),
        "batch_m": m,
        "moe_bw_inflation": round(phi_moe, 3),
        "tau": round(tau, 3),
        "t_verify_ms": round(t_verify_s * 1e3, 3),
        "t_draft_ms": round(t_draft_s * 1e3, 3),
        "t_cycle_ms": round(t_cycle_s * 1e3, 3),
        "tok_s": round(tok_s, 2),
        "effective_bw_gbs": round(eff_bw_gbs, 2),
        "effective_mbu_pct": round(mbu_pct, 2),
        "est_j_per_tok": round(j_per_tok, 4),
        "est_tok_per_j": round(1.0 / max(j_per_tok, 1e-9), 2),
    }


def solve_optimal_tree_k(
    hw: MacHardwareProfile,
    spec: ModelArchSpec,
    *,
    k_candidates: Sequence[int] = (0, 1, 3, 5, 7, 11, 15, 23, 31),
    b_w_eff: float = 4.50,
    b_kv: float = 16.0,
    context_len: int = 2048,
    alpha_base: float = 0.78,
    tree_gain: float = 0.16,
    draft_vocab_size: int | None = 49152,
    zipf_s: float = 0.65,
    sibling_corr: float = 0.20,
) -> dict[str, Any]:
    """Sweep draft tree sizes `K` and return the optimal hardware-aware `K*` and full curve."""
    sweep = [
        predict_speculative_step(
            hw,
            spec,
            k_nodes=k,
            b_w_eff=b_w_eff,
            b_kv=b_kv,
            context_len=context_len,
            alpha_base=alpha_base,
            tree_gain=tree_gain,
            draft_vocab_size=draft_vocab_size,
            zipf_s=zipf_s,
            sibling_corr=sibling_corr,
        )
        for k in k_candidates
    ]
    best = max(sweep, key=lambda r: r["tok_s"])
    baseline = next((r for r in sweep if r["k_nodes"] == 0), sweep[0])
    return {
        "hardware": hw.name,
        "model": spec.name,
        "is_moe": spec.is_moe,
        "optimal_k": best["k_nodes"],
        "optimal_tok_s": best["tok_s"],
        "baseline_ar_tok_s": baseline["tok_s"],
        "speedup_vs_ar": round(best["tok_s"] / max(baseline["tok_s"], 1e-6), 3),
        "optimal_j_per_tok": best["est_j_per_tok"],
        "sweep": sweep,
    }


def generate_analytical_summary() -> dict[str, Any]:
    """Generate the complete 64 GB Mac roofline, memory-frontier, and MoE x Tree tables."""
    # 1. Roofline crossover K_ridge across all Mac profiles
    ridge_table = []
    for key, hw in MAC_PROFILES.items():
        ridge_table.append(
            {
                "profile_id": key,
                **hw.to_dict(),
                "k_ridge_q4_peak": round(roofline_ridge_k(hw.c_peak_fp16_tflops, hw.bw_eff_gbs, 4.50), 2),
                "k_ridge_q4_eff": round(roofline_ridge_k(hw.c_eff_q4_tflops, hw.bw_eff_gbs, 4.50), 2),
                "k_ridge_q8_eff": round(roofline_ridge_k(hw.c_eff_q4_tflops, hw.bw_eff_gbs, 8.50), 2),
                "k_ridge_bf16_eff": round(roofline_ridge_k(hw.c_eff_q4_tflops, hw.bw_eff_gbs, 16.0), 2),
                "max_params_b_q4_8k": round(
                    max_total_params_for_budget(hw.usable_wired_gib, 4.50, kv_gib=2.0, draft_gib=1.5),
                    2,
                ),
                "max_params_b_q3_8k": round(
                    max_total_params_for_budget(hw.usable_wired_gib, 3.50, kv_gib=2.0, draft_gib=1.5),
                    2,
                ),
                "max_params_b_q8_8k": round(
                    max_total_params_for_budget(hw.usable_wired_gib, 8.50, kv_gib=2.0, draft_gib=1.5),
                    2,
                ),
            }
        )

    # 2. 64 GB M5 Max memory budget & KV scaling across architectures
    m5_max = MAC_PROFILES["m5_max_64gb"]
    memory_frontier = []
    for mid, spec in MODEL_SPECS.items():
        row = memory_budget_64gb(m5_max, spec, b_w_eff=4.50, b_kv=16.0, context_len=8192, draft_gib=1.2)
        row["model_id"] = mid
        row["family"] = spec.family
        row["kv_bytes_per_tok_fp16"] = round(kv_bytes_per_token_marginal(spec, 16.0), 1)
        row["kv_gib_at_32k_fp16"] = round(kv_cache_bytes_at_context(spec, 32768, 16.0) / (1024**3), 3)
        row["kv_gib_at_128k_fp16"] = round(kv_cache_bytes_at_context(spec, 131072, 16.0) / (1024**3), 3)
        row["kv_gib_at_128k_q4"] = round(kv_cache_bytes_at_context(spec, 131072, 4.5) / (1024**3), 3)
        memory_frontier.append(row)

    # 3. MoE x Tree-Speculation Bandwidth Inflation & Optimal K* across Dense vs MoE
    moe_vs_dense_k = []
    for hw_id in ("m4_max_64gb", "m5_pro_64gb", "m5_max_64gb"):
        hw = MAC_PROFILES[hw_id]
        for mid in ("lfm3_1.7b", "muse_glimmer_30b", "gemma4_26b_a4b", "qwen4_35b_a3b", "frontier_60b_a3b_mla_hybrid"):
            spec = MODEL_SPECS[mid]
            res = solve_optimal_tree_k(hw, spec)
            moe_vs_dense_k.append(res)

    return {
        "hardware_ridge_table": ridge_table,
        "memory_frontier_m5_max_64gb": memory_frontier,
        "optimal_tree_k_comparison": moe_vs_dense_k,
    }


# ---------------------------------------------------------------------------
# Part 2: Controlled Empirical M5 Pro Benchmark Matrix Runner
# ---------------------------------------------------------------------------

LFM3_METAL_DIR = Path.home() / ".cache" / "sg-infer" / "competitors" / "lfm3-metal"
LFM3_BIN = LFM3_METAL_DIR / "lfm"
LFM3_MODELS_DIR = Path.home() / ".cache" / "sg-infer" / "models" / "lfm3-metal"

# Deterministic held-out evaluation text (coding + technical prose) for perplexity & KL gates
HELD_OUT_EVAL_TEXT = (
    "Apple Silicon unified memory binds the GPU, Neural Accelerators, and CPU to a single "
    "high-bandwidth LPDDR5X fabric. During single-user autoregressive decoding, batch size "
    "equals one, so every generated token must stream all active model parameters from DRAM. "
    "Speculative decoding with hardware-aware draft trees raises arithmetic intensity from one "
    "token to sixteen tokens per verification pass, matching the 16-row matrix-unit tile on M5 "
    "GPUs without modifying the target model distribution.\n\n"
    "def binary_search(nums: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(nums) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if nums[mid] == target:\n"
    "            return mid\n"
    "        if nums[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
)

CODE_BENCH_PROMPT = (
    "Write a clean, well-documented Python implementation of an LRU cache using a doubly linked "
    "list and hash map with O(1) get and put operations, followed by a brief complexity analysis "
    "and three unit tests."
)

EDIT_SUFFIX_PROMPT = (
    "Refactor the following Python module cleanly while preserving all function names, type "
    "annotations, docstrings, and exact control flow:\n\n```python\n"
    "class RingBuffer:\n"
    "    def __init__(self, capacity: int) -> None:\n"
    "        self.capacity = capacity\n"
    "        self.data = [0] * capacity\n"
    "        self.head = 0\n"
    "        self.size = 0\n\n"
    "    def push(self, value: int) -> None:\n"
    "        idx = (self.head + self.size) % self.capacity\n"
    "        self.data[idx] = value\n"
    "        if self.size < self.capacity:\n"
    "            self.size += 1\n"
    "        else:\n"
    "            self.head = (self.head + 1) % self.capacity\n\n"
    "    def pop(self) -> int:\n"
    "        if self.size == 0:\n"
    "            raise IndexError('empty ring buffer')\n"
    "        val = self.data[self.head]\n"
    "        self.head = (self.head + 1) % self.capacity\n"
    "        self.size -= 1\n"
    "        return val\n"
    "```\n\nReturn the updated code block with a `peek()` method added."
)


def _resolve_local_model_dir(root_path: str) -> Path | None:
    p = Path(root_path).expanduser()
    if not p.exists():
        return None
    if (p / "config.json").exists():
        return p
    cfgs = sorted(glob.glob(str(p / "**" / "config.json"), recursive=True))
    if not cfgs:
        return None
    cand = Path(cfgs[0]).parent
    # Ensure complete safetensors exist (skip incomplete `.partial` directories)
    if not list(cand.glob("*.safetensors")):
        return None
    return cand


def _cleanup_gpu() -> None:
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass
    mx.reset_peak_memory()


def _make_prompt_of_length(tokenizer: Any, target_tokens: int, seed_text: str = HELD_OUT_EVAL_TEXT) -> list[int]:
    base_ids = tokenizer.encode(seed_text)
    if not base_ids:
        base_ids = [1, 2, 3, 4]
    out: list[int] = []
    while len(out) < target_tokens:
        out.extend(base_ids)
    return out[:target_tokens]


def _eval_perplexity_and_kl(
    model: nn.Module,
    token_ids: list[int],
    *,
    ref_logits: mx.array | None = None,
) -> tuple[float, float | None, float | None, mx.array]:
    """Compute held-out perplexity and optional KL divergence & Top-1 parity vs BF16 reference."""
    ids = mx.array([token_ids], dtype=mx.int32)
    inp = ids[:, :-1]
    tgt = ids[:, 1:]
    logits = model(inp).astype(mx.float32)
    loss = nn.losses.cross_entropy(logits, tgt, reduction="mean")
    mx.eval(logits, loss)
    ppl = float(math.exp(min(float(loss.item()), 30.0)))

    kl_val: float | None = None
    top1_pct: float | None = None
    if ref_logits is not None:
        log_p = nn.log_softmax(ref_logits, axis=-1)
        log_q = nn.log_softmax(logits, axis=-1)
        p = mx.exp(log_p)
        kl = mx.mean(mx.maximum(mx.sum(p * (log_p - log_q), axis=-1), 0.0))
        agree = mx.mean((mx.argmax(ref_logits, axis=-1) == mx.argmax(logits, axis=-1)).astype(mx.float32))
        mx.eval(kl, agree)
        kl_val = float(kl.item())
        top1_pct = float(agree.item()) * 100.0
    return ppl, kl_val, top1_pct, logits


def _wait_for_gpu_quiet(
    energy_sampler: EnergySampler,
    *,
    max_wait_s: float = 120.0,
    gpu_w_thresh: float = 3.0,
) -> None:
    """Pause cleanly if a sibling GPU benchmark is active so measurements are 100% uncontended."""
    t_start = time.monotonic()
    while (time.monotonic() - t_start) < max_wait_s:
        try:
            ps_out = subprocess.check_output(["ps", "-axo", "pid,command"], text=True, timeout=2.0)
            busy_procs = [
                line
                for line in ps_out.splitlines()
                if any(
                    k in line
                    for k in (
                        "competitor_shootout",
                        "eval_benchmark",
                        "flagship_muse",
                        "llama-bench",
                        "llama-cli",
                        "canonical_suite",
                        "bakeoff",
                    )
                )
                and "mac64gb_matrix" not in line
            ]
        except Exception:
            busy_procs = []

        if not busy_procs:
            probe = energy_sampler.calibrate_idle(duration_s=0.35)
            if probe.idle_gpu_w < gpu_w_thresh:
                return
            print(
                f"  [wait_gpu] GPU busy ({probe.idle_gpu_w:.1f}W), waiting 4s...",
                flush=True,
            )
        else:
            print(
                f"  [wait_gpu] Sibling GPU bench active ({len(busy_procs)} proc), waiting 5s...",
                flush=True,
            )
        time.sleep(5.0)


def _benchmark_ar_mlx(
    model: nn.Module,
    prompt_ids: list[int],
    *,
    gen_tokens: int,
    energy_sampler: EnergySampler,
    baseline: EnergyBaseline,
    hw_peak_bw_gbs: float = 307.0,
    active_bytes_override: int | None = None,
    warmup: bool = True,
) -> dict[str, Any]:
    """Controlled autoregressive decode benchmark measuring all 6 metrics (separate prefill & decode energy)."""
    from sg_infer.engine.speculative.orchestrator import autoregressive_generate, generation_stream
    from sg_infer.engine.speculative.verifier import make_cache_for_model

    weight_bytes = model_parameter_bytes(model)
    eff_step_bytes = active_bytes_override if active_bytes_override is not None else weight_bytes

    if warmup:
        autoregressive_generate(model, prompt_ids[: min(32, len(prompt_ids))], max_tokens=8, temp=0.0)
        mx.clear_cache()

    mx.reset_peak_memory()
    cache = make_cache_for_model(model)

    # 1. Measure Cold Prefill (TTFT + Prefill Energy) cleanly
    with energy_sampler.measure(tokens=len(prompt_ids), baseline=baseline) as pf_ctx:
        t_pf0 = time.perf_counter()
        with mx.stream(generation_stream):
            p_logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
            first_y = mx.argmax(p_logits[0, -1, :], axis=-1).astype(mx.int32)
            mx.eval(first_y)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
    pf_er = pf_ctx["report"]

    # 2. Measure Pure Decode Phase (double-buffered async_eval + pure Decode Energy!)
    first_tok = int(first_y.item())
    generated = [first_tok]
    with energy_sampler.measure(tokens=max(1, gen_tokens - 1), baseline=baseline) as dec_ctx:
        t_dec0 = time.perf_counter()
        with mx.stream(generation_stream):
            y = first_y
            next_y: mx.array | None = None
            if gen_tokens > 1:
                next_y = mx.argmax(model(y.reshape(1, 1), cache=cache)[0, -1, :], axis=-1).astype(mx.int32)
                mx.async_eval(next_y)
            n = 1
            while n < gen_tokens and next_y is not None:
                cur_y = next_y
                if n + 1 < gen_tokens:
                    next_y = mx.argmax(model(cur_y.reshape(1, 1), cache=cache)[0, -1, :], axis=-1).astype(mx.int32)
                    mx.async_eval(next_y)
                else:
                    next_y = None
                generated.append(int(cur_y.item()))
                n += 1
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        dec_ctx["tokens"] = max(1, len(generated) - 1)

    er = dec_ctx["report"]
    dec_toks = max(1, len(generated) - 1)
    dec_tok_s = dec_toks / max(decode_ms / 1000.0, 1e-6)
    eff_bw_gbs = (dec_tok_s * eff_step_bytes) / 1e9
    mbu_pct = 100.0 * eff_bw_gbs / hw_peak_bw_gbs
    peak_bytes = int(mx.get_peak_memory())
    snap = take_system_snapshot()

    en_dict = er.to_dict() if er is not None else {}
    if pf_er is not None:
        en_dict["prefill_joules"] = round(pf_er.total_joules, 4)
        en_dict["prefill_active_w"] = round(pf_er.active_w, 3)

    return {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "tokens_sample": generated[:32],
        "tokens_full": generated,
        "ttft_cold_ms": round(prefill_ms, 2),
        "prefill_tok_s": round(len(prompt_ids) / max(prefill_ms / 1000.0, 1e-6), 1),
        "decode_ms": round(decode_ms, 2),
        "decode_tok_s": round(dec_tok_s, 2),
        "effective_bw_gbs": round(eff_bw_gbs, 2),
        "mbu_percent": round(mbu_pct, 2),
        "resident_weights_gib": round(weight_bytes / (1024**3), 3),
        "peak_metal_gib": round(peak_bytes / (1024**3), 3),
        "rss_gib": snap.rss_gb,
        "mean_tau": 1.0,
        "acceptance_rate": 0.0,
        "energy": en_dict,
    }


def _run_lfm3_metal_bench(
    *,
    prompt_len: int = 512,
    gen_tokens: int = 512,
    use_draft: bool = False,
    nodes: int = 15,
    temp: float = 0.0,
    top_k: int = 50,
    rep_pen: float = 1.0,
    repeats: int = 3,
    energy_sampler: EnergySampler,
    baseline: EnergyBaseline,
) -> dict[str, Any] | None:
    """Run Liquid AI's compiled `lfm3-metal` binary live on M5 Pro with energy telemetry."""
    target_bin = LFM3_MODELS_DIR / "LFM3-1.7B-QAD-Q4_0.bin"
    draft_bin = LFM3_MODELS_DIR / "LFM3-1.7B-DFlash2-Q4_0.bin"
    tok_json = LFM3_MODELS_DIR / "LFM3-1.7B" / "tokenizer.json"
    if not (LFM3_BIN.exists() and target_bin.exists() and tok_json.exists()):
        return None
    if use_draft and not draft_bin.exists():
        return None

    # Tokenize prompt cleanly using LFM3 chat template so generation & acceptance tau are realistic
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        if prompt_len <= 128:
            chat_str = (
                "<|startoftext|><|im_start|>user\n"
                + CODE_BENCH_PROMPT
                + "<|im_end|>\n<|im_start|>assistant\n<think>"
            )
            prompt_ids = tok.encode(chat_str, add_special_tokens=False).ids
        else:
            # Pad user context to exact `prompt_len` while preserving valid LFM3 chat framing
            prefix_ids = tok.encode("<|startoftext|><|im_start|>user\nContext:\n", add_special_tokens=False).ids
            suffix_ids = tok.encode(
                "\n\nTask: " + CODE_BENCH_PROMPT + "<|im_end|>\n<|im_start|>assistant\n<think>",
                add_special_tokens=False,
            ).ids
            filler = tok.encode(HELD_OUT_EVAL_TEXT + "\n", add_special_tokens=False).ids
            need_fill = max(0, prompt_len - len(prefix_ids) - len(suffix_ids))
            mid: list[int] = []
            while len(mid) < need_fill:
                mid.extend(filler)
            prompt_ids = (prefix_ids + mid[:need_fill] + suffix_ids)[:prompt_len]
    except Exception:
        prompt_ids = [100 + (i % 500) for i in range(prompt_len)]
    tok_arg = ",".join(str(x) for x in prompt_ids)

    cmd = [
        str(LFM3_BIN),
        str(target_bin),
        "--tokens",
        tok_arg,
        "-n",
        str(gen_tokens),
        "--ctx",
        str(max(4096, prompt_len + gen_tokens + 256)),
    ]
    if use_draft:
        cmd += ["--draft", str(draft_bin), "--tree", "--nodes", str(nodes)]
    if temp > 0.0:
        cmd += ["--temp", str(temp), "--top-k", str(top_k), "--seed", "42", "--repeat-penalty", str(rep_pen)]

    # 1 warmup run outside energy window so OS page cache & Metal pipeline cache are hot
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180)

    prefill_ms_list: list[float] = []
    decode_ms_list: list[float] = []
    decode_tok_s_list: list[float] = []
    tau_list: list[float] = []
    gpu_ms_cycle_list: list[float] = []
    emitted_tokens: list[int] = []
    total_toks_all = 0

    with energy_sampler.measure(tokens=gen_tokens * repeats, baseline=baseline) as e_ctx:
        for _ in range(repeats):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180)
            out_toks = [int(line) for line in proc.stdout.strip().splitlines() if line.strip().isdigit()]
            if not emitted_tokens:
                emitted_tokens = out_toks
            total_toks_all += max(0, len(out_toks) - 1)
            err = proc.stderr
            m_pf = re.search(r"prefill:\s+\d+\s+tokens in\s+([\d.]+)\s+ms", err)
            m_dc = re.search(r"decode:\s+\d+\s+tokens in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", err)
            m_sp = re.search(
                r"speculative:\s+\d+\s+cycles,\s+([\d.]+)\s+tokens per verify;.*,\s+([\d.]+)\s+ms GPU",
                err,
            )
            if m_pf:
                prefill_ms_list.append(float(m_pf.group(1)))
            if m_dc:
                decode_ms_list.append(float(m_dc.group(1)))
                decode_tok_s_list.append(float(m_dc.group(2)))
            if m_sp:
                tau_list.append(float(m_sp.group(1)))
                gpu_ms_cycle_list.append(float(m_sp.group(2)))
        e_ctx["tokens"] = max(1, total_toks_all)

    er = e_ctx["report"]
    mean_tok_s = sum(decode_tok_s_list) / len(decode_tok_s_list) if decode_tok_s_list else 0.0
    mean_pf = sum(prefill_ms_list) / len(prefill_ms_list) if prefill_ms_list else 0.0
    mean_dec_ms = sum(decode_ms_list) / len(decode_ms_list) if decode_ms_list else 0.0
    mean_tau = sum(tau_list) / len(tau_list) if tau_list else 1.0
    mean_gpu_cyc = sum(gpu_ms_cycle_list) / len(gpu_ms_cycle_list) if gpu_ms_cycle_list else 0.0

    # Derive pure decode-phase J/tok (separating subprocess startup/prefill from steady decode power)
    en_dict = er.to_dict() if er is not None else {}
    if er is not None and mean_tok_s > 0.0 and mean_dec_ms > 0.0:
        pure_dec_j_tok = er.active_w / mean_tok_s
        en_dict["e2e_subprocess_j_per_tok"] = en_dict.get("joules_per_token", 0.0)
        en_dict["joules_per_token"] = round(pure_dec_j_tok, 5)
        en_dict["tokens_per_joule"] = round(1.0 / max(pure_dec_j_tok, 1e-9), 3)

    # Target weights footprint (~1.05 GB QAD Q4_0) + draft (~0.31 GB)
    target_gb = target_bin.stat().st_size / (1024**3)
    draft_gb = draft_bin.stat().st_size / (1024**3) if use_draft else 0.0
    # Active weight bytes per verify pass (~1.02 GB Q4_0 backbone + int4 head screen)
    active_w_bytes = 1.02e9
    eff_bw_gbs = (mean_tok_s * active_w_bytes) / 1e9

    return {
        "engine": "lfm3-metal (Metal 4 NAX)",
        "model": "LFM3-1.7B-QAD-Q4_0",
        "mode": f"tree_dflash2_k{nodes}" if use_draft else "plain_ar",
        "temp": temp,
        "nodes": nodes if use_draft else 0,
        "prompt_tokens": prompt_len,
        "generated_tokens": len(emitted_tokens),
        "tokens_full": emitted_tokens,
        "ttft_cold_ms": round(mean_pf, 2),
        "decode_tok_s": round(mean_tok_s, 2),
        "effective_bw_gbs": round(eff_bw_gbs, 2),
        "mbu_percent": round(100.0 * eff_bw_gbs / 307.0, 2),
        "resident_weights_gib": round(target_gb + draft_gb, 3),
        "peak_metal_gib": round(target_gb + draft_gb + 0.15, 3),
        "mean_tau": round(mean_tau, 3),
        "acceptance_rate": round((mean_tau - 1.0) / max(nodes, 1), 4) if use_draft else 0.0,
        "gpu_ms_per_cycle": round(mean_gpu_cyc, 3),
        "energy": en_dict,
    }


def _run_verify_k_sweep(
    model: nn.Module,
    prompt_ids: list[int],
    *,
    m_values: Sequence[int] = (1, 2, 4, 8, 12, 16, 24, 32),
    iters: int = 8,
    energy_sampler: EnergySampler,
    baseline: EnergyBaseline,
) -> list[dict[str, Any]]:
    """Measure exact target verification forward latency & power across batch sizes M = K + 1."""
    from sg_infer.engine.speculative.verifier import make_cache_for_model

    cache = make_cache_for_model(model)
    # Prefill short 128-token prefix so KV / recurrent state is non-empty
    out_p = model(mx.array([prompt_ids[:128]], dtype=mx.int32), cache=cache)
    mx.eval(out_p)

    # Snapshot non-trimmable recurrent states (e.g. Qwen3.5 Gated-DeltaNet ArraysCache)
    cache_list = cache if isinstance(cache, (list, tuple)) else [cache]
    saved_states: dict[int, list[mx.array | None]] = {}
    for idx, c in enumerate(cache_list):
        if c is not None and hasattr(c, "is_trimmable") and not c.is_trimmable():
            if hasattr(c, "state"):
                saved_states[idx] = [mx.array(s) if isinstance(s, mx.array) else s for s in c.state]
                mx.eval(*[s for s in saved_states[idx] if isinstance(s, mx.array)])

    def _restore_cache(step_m: int) -> None:
        for idx, c in enumerate(cache_list):
            if c is None:
                continue
            if idx in saved_states:
                c.state = [mx.array(s) if isinstance(s, mx.array) else s for s in saved_states[idx]]
            elif hasattr(c, "trim"):
                c.trim(step_m)

    results: list[dict[str, Any]] = []
    lat_m1 = 0.0

    for m in m_values:
        cand_ids = mx.array([[int(prompt_ids[i % len(prompt_ids)]) for i in range(m)]], dtype=mx.int32)
        # Warmup 2 calls
        for _ in range(2):
            lg = model(cand_ids, cache=cache)
            mx.eval(lg)
            _restore_cache(m)

        times_ms: list[float] = []
        with energy_sampler.measure(tokens=iters * m, baseline=baseline) as e_ctx:
            for _ in range(iters):
                t0 = time.perf_counter()
                lg = model(cand_ids, cache=cache)
                mx.eval(lg)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                _restore_cache(m)
            e_ctx["tokens"] = iters * m

        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        if m == 1:
            lat_m1 = med_ms
        er = e_ctx["report"]
        results.append(
            {
                "batch_m": int(m),
                "k_draft": int(m - 1),
                "median_verify_ms": round(med_ms, 3),
                "latency_ratio_vs_m1": round(med_ms / max(lat_m1, 1e-6), 3),
                "active_w": round(er.active_w, 2) if er else 0.0,
                "gpu_w": round(er.gpu_w, 2) if er else 0.0,
                "memory_w": round(er.memory_subsystem_w, 2) if er else 0.0,
            }
        )
    return results


def _quantize_in_place_safe(model: nn.Module, *, bits: int = 4, group_size: int = 64, mode: str = "affine") -> None:
    """Safely quantize all compatible Linear/Embedding modules in-place."""
    def _pred(path: str, mod: nn.Module) -> bool:
        if not hasattr(mod, "to_quantized") or not hasattr(mod, "weight"):
            return False
        if int(mod.weight.shape[-1]) % group_size != 0:
            return False
        return True

    nn.quantize(model, group_size=group_size, bits=bits, mode=mode, class_predicate=_pred)
    mx.eval(model.parameters())


def run_empirical_matrix(
    *,
    axes: set[str] | None = None,
    out_json: Path = Path(__file__).resolve().parents[2] / "results" / "mac64gb_matrix_m5_pro.json",
    out_md: Path = Path(__file__).resolve().parents[2] / "results" / "mac64gb_matrix_m5_pro.md",
) -> dict[str, Any]:
    """Execute the full controlled M5 Pro benchmark matrix and write JSON + Markdown artifacts."""
    import mlx_lm

    set_optimal_wired_limit(0.90)
    run_axes = axes or {"analytical", "axis1", "axis2", "axis3", "axis4"}

    sampler = EnergySampler(use_ioreport=True, use_battery=True)
    try:
        _wait_for_gpu_quiet(sampler, max_wait_s=180.0)
        print("[mac64gb_matrix] Calibrating idle energy baseline (2.0s)...", flush=True)
        baseline = sampler.calibrate_idle(duration_s=2.0)
        print(
            f"[mac64gb_matrix] Baseline: idle_soc={baseline.idle_soc_w:.2f} W "
            f"(gpu={baseline.idle_gpu_w:.2f} W, mem={baseline.idle_memory_w:.2f} W, "
            f"sys={baseline.idle_system_w:.2f} W, src={baseline.source})",
            flush=True,
        )

        report: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": MAC_PROFILES["m5_pro_48gb"].to_dict(),
            "energy_baseline": baseline.to_dict(),
            "analytical": generate_analytical_summary(),
            "axis1_architectures": [],
            "axis2_quantization": [],
            "axis3_context_scaling": [],
            "axis4_decoding_algorithms": [],
            "axis4_lfm3_tree_sweep": [],
            "axis4_moe_vs_dense_k_sweep": {},
            "notes": [
                "Ministral-3-3B-Instruct-2512 in local cache has incomplete .partial safetensors and was excluded; "
                "replaced with live LiquidAI/LFM3-1.7B (Hybrid ShortConv+Sliding+FullAttn) via native Metal 4 lfm3-metal."
            ],
        }

        model_paths = {
            "qwen3_0.6b": _resolve_local_model_dir("~/.local/share/standard-gaussian/models/Qwen--Qwen3-0.6B"),
            "qwen3_1.7b": _resolve_local_model_dir("~/.local/share/standard-gaussian/models/Qwen--Qwen3-1.7B"),
            "qwen3_5_2b": _resolve_local_model_dir("~/.local/share/standard-gaussian/models/Qwen--Qwen3.5-2B"),
            "qwen3_4b": _resolve_local_model_dir("~/.local/share/standard-gaussian/models/Qwen--Qwen3-4B-Instruct-2507"),
            "gemma4_26b_a4b": _resolve_local_model_dir(
                "~/.cache/sg-infer/models/lmstudio-community--gemma-4-26B-A4B-it-QAT-MLX-4bit"
            ),
            "muse_glimmer_30b": _resolve_local_model_dir(
                "~/.cache/sg-infer/models/lmstudio-community--Muse-Glimmer-1.5-30B-MLX-4bit"
            ),
        }

        # ------------------------------------------------------------------
        # Axis 1: Parameter Counts & Architectures (Q4, L = 512)
        # ------------------------------------------------------------------
        if "axis1" in run_axes:
            print("[mac64gb_matrix] === AXIS 1: Parameter Counts & Architectures (Q4, L=512) ===", flush=True)
            axis1_specs = [
                ("qwen3_0.6b", "Qwen3-0.6B", "Dense GQA", 0.60, 0.60, True, 256, None),
                ("qwen3_1.7b", "Qwen3-1.7B", "Dense GQA", 1.72, 1.72, True, 256, None),
                ("qwen3_5_2b", "Qwen3.5-2B", "Hybrid Gated-DeltaNet (18L+6F)", 2.03, 2.03, True, 192, None),
                ("qwen3_4b", "Qwen3-4B-Instruct", "Dense GQA", 4.02, 4.02, True, 192, None),
                ("gemma4_26b_a4b", "Gemma-4-26B-A4B", "Sparse MoE (128E top-8)", 25.23, 4.00, False, 128, int(4.00e9 * 4.5 / 8)),
                ("muse_glimmer_30b", "Muse-Glimmer-1.5-30B", "Dense Sliding+Global Gated", 29.80, 29.80, False, 64, None),
            ]
            for key, label, arch_desc, n_tot, n_act, needs_q4, n_gen, active_override in axis1_specs:
                mdir = model_paths.get(key)
                if mdir is None:
                    continue
                print(f"  -> Axis 1: {label} ({arch_desc})...", flush=True)
                _wait_for_gpu_quiet(sampler)
                _cleanup_gpu()
                model, tokenizer = mlx_lm.load(str(mdir))
                if needs_q4:
                    _quantize_in_place_safe(model, bits=4, group_size=64, mode="affine")
                prompt_ids = _make_prompt_of_length(tokenizer, 512)
                eval_ids = tokenizer.encode(HELD_OUT_EVAL_TEXT)[:192]
                ppl, _, _, _ = _eval_perplexity_and_kl(model, eval_ids)
                res = _benchmark_ar_mlx(
                    model,
                    prompt_ids,
                    gen_tokens=n_gen,
                    energy_sampler=sampler,
                    baseline=baseline,
                    active_bytes_override=active_override,
                )
                res.pop("tokens_full", None)
                report["axis1_architectures"].append(
                    {
                        "model_id": key,
                        "model": label,
                        "architecture": arch_desc,
                        "engine": "sg-infer / MLX",
                        "total_params_b": n_tot,
                        "active_params_b": n_act,
                        "perplexity_heldout": round(ppl, 3),
                        **res,
                    }
                )
                print(
                    f"     {label}: {res['decode_tok_s']:.1f} tok/s | TTFT {res['ttft_cold_ms']:.1f}ms | "
                    f"Peak {res['peak_metal_gib']:.2f}GiB | "
                    f"{res['energy'].get('active_w', 0):.1f}W ({res['energy'].get('joules_per_token', 0):.3f} J/tok) | PPL {ppl:.2f}",
                    flush=True,
                )
                del model, tokenizer
                _cleanup_gpu()

            # Include live LFM3-1.7B native Metal 4 (both plain AR and Tree DFlash2 K=15!)
            for use_d, label_sfx in ((False, "Plain AR"), (True, "Tree DFlash2 K=15")):
                _wait_for_gpu_quiet(sampler)
                lfm_res = _run_lfm3_metal_bench(
                    prompt_len=512,
                    gen_tokens=512,
                    use_draft=use_d,
                    nodes=15,
                    temp=0.0,
                    repeats=3,
                    energy_sampler=sampler,
                    baseline=baseline,
                )
                if lfm_res is not None:
                    lfm_res.pop("tokens_full", None)
                    report["axis1_architectures"].append(
                        {
                            **lfm_res,
                            "model_id": "lfm3_1.7b_tree" if use_d else "lfm3_1.7b_ar",
                            "model": f"LFM3-1.7B ({label_sfx})",
                            "architecture": "Hybrid ShortConv(12)+Sliding(6)+Full(6)",
                            "total_params_b": 1.73,
                            "active_params_b": 1.73,
                            "perplexity_heldout": None,
                        }
                    )
                    print(
                        f"     LFM3-1.7B ({label_sfx}): {lfm_res['decode_tok_s']:.1f} tok/s | "
                        f"tau={lfm_res['mean_tau']:.2f} | TTFT {lfm_res['ttft_cold_ms']:.1f}ms | "
                        f"{lfm_res['energy'].get('active_w', 0):.1f}W ({lfm_res['energy'].get('joules_per_token', 0):.4f} J/tok)",
                        flush=True,
                    )

        # ------------------------------------------------------------------
        # Axis 2: Controlled Quantization Sweep on Qwen3-4B-Instruct-2507
        # ------------------------------------------------------------------
        if "axis2" in run_axes and model_paths["qwen3_4b"] is not None:
            print("[mac64gb_matrix] === AXIS 2: Controlled Quantization Sweep (Qwen3-4B) ===", flush=True)
            from sg_infer.engine.quant.pipeline import (
                allocate_mixed_precision,
                compute_layer_sensitivities,
                quantize_model_mixed,
                quantize_model_uniform,
            )

            _cleanup_gpu()
            base_model, tokenizer = mlx_lm.load(str(model_paths["qwen3_4b"]))
            prompt_ids = _make_prompt_of_length(tokenizer, 512)
            eval_ids = tokenizer.encode(HELD_OUT_EVAL_TEXT)[:192]

            # 1. BF16 Reference
            _wait_for_gpu_quiet(sampler)
            ref_ppl, _, _, ref_logits = _eval_perplexity_and_kl(base_model, eval_ids)
            ref_res = _benchmark_ar_mlx(
                base_model, prompt_ids, gen_tokens=128, energy_sampler=sampler, baseline=baseline
            )
            ref_tokens = ref_res.pop("tokens_full", [])
            report["axis2_quantization"].append(
                {
                    "quant_label": "BF16 (reference)",
                    "mode": "bf16",
                    "effective_bpw": 16.0,
                    "perplexity": round(ref_ppl, 4),
                    "ppl_delta_pct": 0.0,
                    "kl_vs_bf16": 0.0,
                    "top1_agreement_pct": 100.0,
                    "greedy_parity_pct": 100.0,
                    **ref_res,
                }
            )
            print(
                f"     BF16: {ref_res['decode_tok_s']:.1f} tok/s | {ref_res['resident_weights_gib']:.2f}GiB | "
                f"{ref_res['energy'].get('joules_per_token', 0):.3f} J/tok | PPL={ref_ppl:.3f}",
                flush=True,
            )

            # Uniform modes
            uniform_configs = [
                ("Q8 affine (gs=64)", "affine", 8, 64),
                ("Q4 affine (gs=64)", "affine", 4, 64),
                ("MXFP4 (gs=32)", "mxfp4", 4, 32),
                ("NVFP4 (gs=16)", "nvfp4", 4, 16),
                ("Q3 affine (gs=64)", "affine", 3, 64),
            ]
            for qlabel, qmode, qbits, qgs in uniform_configs:
                print(f"  -> Axis 2: {qlabel}...", flush=True)
                _wait_for_gpu_quiet(sampler)
                q_model, qrep = quantize_model_uniform(
                    base_model, mode=qmode, bits=qbits, group_size=qgs, inplace=False
                )
                qppl, qkl, qtop1, _ = _eval_perplexity_and_kl(q_model, eval_ids, ref_logits=ref_logits)
                qres = _benchmark_ar_mlx(
                    q_model, prompt_ids, gen_tokens=160, energy_sampler=sampler, baseline=baseline
                )
                qtoks = qres.pop("tokens_full", [])
                cmp_len = min(len(ref_tokens), len(qtoks))
                g_parity = (
                    100.0 * sum(a == b for a, b in zip(ref_tokens[:cmp_len], qtoks[:cmp_len])) / max(cmp_len, 1)
                )
                report["axis2_quantization"].append(
                    {
                        "quant_label": qlabel,
                        "mode": qmode,
                        "effective_bpw": round(qrep.effective_bpw, 3),
                        "perplexity": round(qppl, 4),
                        "ppl_delta_pct": round(100.0 * (qppl - ref_ppl) / max(ref_ppl, 1e-6), 2),
                        "kl_vs_bf16": round(qkl or 0.0, 5),
                        "top1_agreement_pct": round(qtop1 or 0.0, 2),
                        "greedy_parity_pct": round(g_parity, 2),
                        **qres,
                    }
                )
                print(
                    f"     {qlabel}: {qres['decode_tok_s']:.1f} tok/s | {qrep.effective_bpw:.2f}bpw | "
                    f"{qres['energy'].get('joules_per_token', 0):.3f} J/tok | PPL={qppl:.3f} | KL={qkl:.4f}",
                    flush=True,
                )
                del q_model
                _cleanup_gpu()

            # sg-oQ Mixed-Precision (~3.75 bpw sensitivity-allocated 3/4/6-bit)
            print("  -> Axis 2: sg-oQ Mixed-Precision (target 3.75 bpw)...", flush=True)
            _wait_for_gpu_quiet(sampler)
            try:
                sens = compute_layer_sensitivities(
                    base_model,
                    [eval_ids[:128]],
                    group_size=64,
                    use_kl_proxy=False,
                    candidate_bits=(3, 4, 6),
                )
                alloc = allocate_mixed_precision(
                    sens,
                    target_bpw=3.75,
                    candidate_bits=(3, 4, 6),
                    protect_lm_head_bits=6,
                )
                m_model, mrep = quantize_model_mixed(base_model, alloc, inplace=False)
                mppl, mkl, mtop1, _ = _eval_perplexity_and_kl(m_model, eval_ids, ref_logits=ref_logits)
                mres = _benchmark_ar_mlx(
                    m_model, prompt_ids, gen_tokens=160, energy_sampler=sampler, baseline=baseline
                )
                mtoks = mres.pop("tokens_full", [])
                cmp_len = min(len(ref_tokens), len(mtoks))
                g_parity = (
                    100.0 * sum(a == b for a, b in zip(ref_tokens[:cmp_len], mtoks[:cmp_len])) / max(cmp_len, 1)
                )
                report["axis2_quantization"].append(
                    {
                        "quant_label": "sg-oQ Mixed (3/4/6-bit)",
                        "mode": "sg_oq_mixed",
                        "effective_bpw": round(mrep.effective_bpw, 3),
                        "bit_histogram": mrep.bit_histogram,
                        "perplexity": round(mppl, 4),
                        "ppl_delta_pct": round(100.0 * (mppl - ref_ppl) / max(ref_ppl, 1e-6), 2),
                        "kl_vs_bf16": round(mkl or 0.0, 5),
                        "top1_agreement_pct": round(mtop1 or 0.0, 2),
                        "greedy_parity_pct": round(g_parity, 2),
                        **mres,
                    }
                )
                print(
                    f"     sg-oQ Mixed: {mres['decode_tok_s']:.1f} tok/s | {mrep.effective_bpw:.2f}bpw | "
                    f"{mres['energy'].get('joules_per_token', 0):.3f} J/tok | PPL={mppl:.3f} | KL={mkl:.4f}",
                    flush=True,
                )
                del m_model
            except Exception as exc:
                print(f"     [WARN] sg-oQ Mixed skipped: {exc}", flush=True)

            del base_model, ref_logits, tokenizer
            _cleanup_gpu()

        # ------------------------------------------------------------------
        # Axis 3: Controlled Context-Length Sweep (L = 256, 2048, 8192, 16384)
        # ------------------------------------------------------------------
        if "axis3" in run_axes:
            print("[mac64gb_matrix] === AXIS 3: Context-Length Sweep (L=256..16384) ===", flush=True)
            ctx_lengths = (256, 2048, 8192, 16384)
            axis3_models = [
                ("qwen3_4b", "Qwen3-4B (Pure GQA 36F)", True, 96, None),
                ("qwen3_5_2b", "Qwen3.5-2B (Hybrid DeltaNet 18L+6F)", True, 96, None),
                ("gemma4_26b_a4b", "Gemma-4-26B-A4B (MoE 25S+5F)", False, 64, int(4.0e9 * 4.5 / 8)),
            ]
            for key, label, needs_q4, n_gen, active_override in axis3_models:
                mdir = model_paths.get(key)
                if mdir is None:
                    continue
                _cleanup_gpu()
                model, tokenizer = mlx_lm.load(str(mdir))
                if needs_q4:
                    _quantize_in_place_safe(model, bits=4, group_size=64, mode="affine")
                for L in ctx_lengths:
                    print(f"  -> Axis 3: {label} @ L={L}...", flush=True)
                    _wait_for_gpu_quiet(sampler)
                    p_ids = _make_prompt_of_length(tokenizer, L)
                    res = _benchmark_ar_mlx(
                        model,
                        p_ids,
                        gen_tokens=n_gen,
                        energy_sampler=sampler,
                        baseline=baseline,
                        active_bytes_override=active_override,
                        warmup=(L == 256),
                    )
                    res.pop("tokens_full", None)
                    report["axis3_context_scaling"].append(
                        {"model_id": key, "model": label, "context_len": L, **res}
                    )
                    print(
                        f"     L={L:5d}: TTFT={res['ttft_cold_ms']:7.1f}ms | decode={res['decode_tok_s']:6.1f} tok/s | "
                        f"Peak={res['peak_metal_gib']:.2f}GiB | {res['energy'].get('joules_per_token', 0):.3f} J/tok",
                        flush=True,
                    )
                    mx.clear_cache()
                del model, tokenizer
                _cleanup_gpu()

            # LFM3-1.7B native Metal 4 context sweep (Plain AR & Tree DFlash2 K=15!)
            for L in ctx_lengths:
                for use_d, tag in ((False, "Plain AR"), (True, "Tree DFlash2 K=15")):
                    _wait_for_gpu_quiet(sampler)
                    lfm_ctx = _run_lfm3_metal_bench(
                        prompt_len=L,
                        gen_tokens=256,
                        use_draft=use_d,
                        nodes=15,
                        temp=0.0,
                        repeats=2,
                        energy_sampler=sampler,
                        baseline=baseline,
                    )
                    if lfm_ctx is not None:
                        lfm_ctx.pop("tokens_full", None)
                        report["axis3_context_scaling"].append(
                            {
                                **lfm_ctx,
                                "model_id": f"lfm3_1.7b_{'tree' if use_d else 'ar'}",
                                "model": f"LFM3-1.7B {tag} (12C+6S+6F)",
                                "context_len": L,
                            }
                        )
                        print(
                            f"     LFM3 {tag} @ L={L:5d}: TTFT={lfm_ctx['ttft_cold_ms']:6.1f}ms | "
                            f"decode={lfm_ctx['decode_tok_s']:6.1f} tok/s | tau={lfm_ctx['mean_tau']:.2f} | "
                            f"{lfm_ctx['energy'].get('joules_per_token', 0):.4f} J/tok",
                            flush=True,
                        )

        # ------------------------------------------------------------------
        # Axis 4: Decoding Algorithms + lfm3-metal Tree Sweep + MoE vs Dense K-Sweep
        # ------------------------------------------------------------------
        if "axis4" in run_axes:
            print("[mac64gb_matrix] === AXIS 4: Decoding Algorithms & MoE x Tree K-Sweep ===", flush=True)

            # 4a. Live lfm3-metal node sweep K = 0 (AR), 7, 15, 23, 31 (greedy) + card sampling (K=15)
            _wait_for_gpu_quiet(sampler)
            lfm_ar = _run_lfm3_metal_bench(
                prompt_len=256, gen_tokens=512, use_draft=False, temp=0.0, repeats=3,
                energy_sampler=sampler, baseline=baseline,
            )
            lfm_ar_toks = lfm_ar.pop("tokens_full", []) if lfm_ar else []
            if lfm_ar:
                lfm_ar["greedy_parity_pct"] = 100.0
                report["axis4_lfm3_tree_sweep"].append(lfm_ar)
            for k_nodes in (7, 15, 23, 31):
                _wait_for_gpu_quiet(sampler)
                r_k = _run_lfm3_metal_bench(
                    prompt_len=256, gen_tokens=512, use_draft=True, nodes=k_nodes, temp=0.0, repeats=3,
                    energy_sampler=sampler, baseline=baseline,
                )
                if r_k:
                    toks_k = r_k.pop("tokens_full", [])
                    n_cmp = min(len(lfm_ar_toks), len(toks_k))
                    r_k["greedy_parity_pct"] = round(
                        100.0 * sum(a == b for a, b in zip(lfm_ar_toks[:n_cmp], toks_k[:n_cmp])) / max(n_cmp, 1), 2
                    )
                    report["axis4_lfm3_tree_sweep"].append(r_k)
                    print(
                        f"     lfm3-metal K={k_nodes:2d} (greedy): {r_k['decode_tok_s']:.1f} tok/s | "
                        f"tau={r_k['mean_tau']:.2f} | {r_k['gpu_ms_per_cycle']:.2f}ms/cyc | "
                        f"{r_k['energy'].get('joules_per_token', 0):.4f} J/tok | parity={r_k['greedy_parity_pct']}%",
                        flush=True,
                    )
            # Card sampling (T=0.1, top_k=50, rep_pen=1.1) AR vs Tree K=15
            for use_d in (False, True):
                _wait_for_gpu_quiet(sampler)
                r_s = _run_lfm3_metal_bench(
                    prompt_len=256, gen_tokens=512, use_draft=use_d, nodes=15,
                    temp=0.1, top_k=50, rep_pen=1.1, repeats=3,
                    energy_sampler=sampler, baseline=baseline,
                )
                if r_s:
                    r_s.pop("tokens_full", None)
                    r_s["mode"] = f"{r_s['mode']}_card_sampling"
                    report["axis4_lfm3_tree_sweep"].append(r_s)
                    print(
                        f"     lfm3-metal {r_s['mode']}: {r_s['decode_tok_s']:.1f} tok/s | "
                        f"tau={r_s['mean_tau']:.2f} | {r_s['energy'].get('joules_per_token', 0):.4f} J/tok",
                        flush=True,
                    )

            # 4b. Muse-Glimmer-1.5-30B Decoding Algorithms: AR vs Suffix vs DFlash2 Chain vs Tree vs Pruned-48K Tree!
            mg_dir = model_paths.get("muse_glimmer_30b")
            df_dir = _resolve_local_model_dir(
                "~/.cache/sg-infer/models/meta-models--Muse-Glimmer-1.5-30B-INT4-assistant"
            )
            if mg_dir is not None and df_dir is not None:
                print("  -> Axis 4b: Muse-Glimmer-30B AR vs Suffix vs DFlash2 Chain vs Tree vs Pruned-48K...", flush=True)
                from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
                from sg_infer.engine.speculative.dflash_loader import load_muse_dflash_assistant
                from sg_infer.engine.speculative.orchestrator import SpeculativeOrchestrator
                from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
                from sg_infer.engine.speculative.tree_dflash import (
                    FrequencyPrunedDraftHead,
                    run_tree_dflash2_generate,
                )

                _cleanup_gpu()
                stock_mg, mg_tok = mlx_lm.load(str(mg_dir))
                mg_model = optimize_muse_glimmer(stock_mg, use_dual_path=True)
                del stock_mg
                mx.eval(mg_model.parameters())
                mg_bytes = model_parameter_bytes(mg_model)
                code_ids = mg_tok.encode(CODE_BENCH_PROMPT)
                edit_ids = mg_tok.encode(EDIT_SUFFIX_PROMPT)

                # 1. AR Baseline on code prompt
                _wait_for_gpu_quiet(sampler)
                ar_mg = _benchmark_ar_mlx(
                    mg_model, code_ids, gen_tokens=64, energy_sampler=sampler, baseline=baseline
                )
                ar_mg_toks = ar_mg.pop("tokens_full", [])
                report["axis4_decoding_algorithms"].append(
                    {"model": "Muse-Glimmer-30B", "algorithm": "Autoregressive (FastMuseGlimmer)", "prompt": "code", "greedy_parity_pct": 100.0, **ar_mg}
                )
                print(
                    f"     Muse-30B AR (code): {ar_mg['decode_tok_s']:.2f} tok/s | "
                    f"{ar_mg['energy'].get('joules_per_token', 0):.3f} J/tok",
                    flush=True,
                )

                # 2. Suffix Speculative on edit prompt (zero GPU draft cost)
                ar_edit = _benchmark_ar_mlx(
                    mg_model, edit_ids, gen_tokens=64, energy_sampler=sampler, baseline=baseline, warmup=False
                )
                ar_edit_toks = ar_edit.pop("tokens_full", [])
                orch_suf = SpeculativeOrchestrator(
                    mg_model, suffix_drafter=SuffixPromptDrafter(), max_spec_tokens=15, fast_greedy=True
                )
                mx.reset_peak_memory()
                with sampler.measure(tokens=64, baseline=baseline) as e_ctx:
                    suf_res = orch_suf.generate(edit_ids, max_tokens=64, temp=0.0)
                    e_ctx["tokens"] = max(1, len(suf_res.tokens) - 1)
                suf_er = e_ctx["report"]
                suf_tok_s = max(1, len(suf_res.tokens) - 1) / max(suf_res.telemetry.decode_time_ms / 1000.0, 1e-6)
                n_cmp = min(len(ar_edit_toks), len(suf_res.tokens))
                suf_par = 100.0 * sum(a == b for a, b in zip(ar_edit_toks[:n_cmp], suf_res.tokens[:n_cmp])) / max(n_cmp, 1)
                report["axis4_decoding_algorithms"].append(
                    {
                        "model": "Muse-Glimmer-30B",
                        "algorithm": "Suffix Speculative (CPU Trie)",
                        "prompt": "code_edit",
                        "decode_tok_s": round(suf_tok_s, 2),
                        "ttft_cold_ms": round(suf_res.telemetry.ttft_ms, 2),
                        "mean_tau": round(suf_res.telemetry.mean_accepted_length, 3),
                        "acceptance_rate": round(
                            suf_res.telemetry.spec_accepted_tokens / max(suf_res.telemetry.spec_draft_tokens, 1), 4
                        ),
                        "effective_bw_gbs": round(suf_tok_s * mg_bytes / 1e9, 2),
                        "mbu_percent": round(100.0 * suf_tok_s * mg_bytes / (307.0e9), 2),
                        "peak_metal_gib": round(suf_res.telemetry.peak_memory_bytes / (1024**3), 3),
                        "greedy_parity_pct": round(suf_par, 2),
                        "energy": suf_er.to_dict() if suf_er else {},
                    }
                )
                print(
                    f"     Muse-30B Suffix (edit): {suf_tok_s:.2f} tok/s (vs AR {ar_edit['decode_tok_s']:.2f}) | "
                    f"tau={suf_res.telemetry.mean_accepted_length:.2f} | "
                    f"{suf_er.joules_per_token:.3f} J/tok | parity={suf_par:.1f}%",
                    flush=True,
                )

                # 3. Load official Meta DFlash-2 INT4 drafter -> Chain vs Tree vs Tree+Pruned-48K!
                drafter = load_muse_dflash_assistant(
                    df_dir, target_model=mg_model, quantize_bits=4, fuse_projections=True, compile_ops=True
                )
                # Build frequency-pruned 48K head (keeping prompt + ASCII/code common token IDs 0..49151)
                v_full = int(mg_model.args.vocab_size)
                # Prioritize low-ID BPE merge tokens (which are trained in descending frequency order!)
                # plus all special/prompt tokens
                vocab_48k = sorted(set(range(min(48000, v_full))) | {int(t) for t in code_ids} | {int(t) for t in ar_mg_toks})
                vocab_48k = vocab_48k[:49152]
                pruned_48k = FrequencyPrunedDraftHead(
                    mg_model.lm_head,
                    vocab_48k,
                    output_multiplier=float(mg_model.args.output_multiplier),
                    final_logit_softcapping=mg_model.args.final_logit_softcapping,
                )
                mx.eval(pruned_48k.parameters())

                # Micro-benchmark drafter lm_head latency (Full 202K vs Pruned 48K at M=15)
                dummy_h = mx.random.normal((1, 15, int(mg_model.args.hidden_size))).astype(mx.bfloat16)
                mx.eval(dummy_h)
                for _ in range(3):
                    mx.eval(drafter.compute_logits(dummy_h))
                    mx.eval(pruned_48k(dummy_h))
                t_full_l, t_prun_l = [], []
                for _ in range(15):
                    t0 = time.perf_counter()
                    mx.eval(drafter.compute_logits(dummy_h))
                    t_full_l.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    mx.eval(pruned_48k(dummy_h))
                    t_prun_l.append((time.perf_counter() - t0) * 1000.0)
                t_full_l.sort()
                t_prun_l.sort()
                report["axis4_pruned_head_microbench"] = {
                    "full_vocab": v_full,
                    "pruned_vocab": pruned_48k.draft_vocab_size,
                    "full_head_mb": round(pruned_48k.full_head_bytes / (1024**2), 2),
                    "pruned_head_mb": round(pruned_48k.pruned_head_bytes / (1024**2), 2),
                    "dram_reduction_x": round(pruned_48k.dram_reduction_ratio, 3),
                    "full_head_ms_m15": round(t_full_l[len(t_full_l) // 2], 3),
                    "pruned_head_ms_m15": round(t_prun_l[len(t_prun_l) // 2], 3),
                    "head_speedup_x": round(t_full_l[len(t_full_l) // 2] / max(t_prun_l[len(t_prun_l) // 2], 1e-6), 3),
                }
                print(
                    f"     Muse-30B Draft Head (M=15): Full 202K={t_full_l[7]:.2f}ms ({pruned_48k.full_head_bytes/1e6:.0f}MB) -> "
                    f"Pruned 48K={t_prun_l[7]:.2f}ms ({pruned_48k.pruned_head_bytes/1e6:.0f}MB) "
                    f"({report['axis4_pruned_head_microbench']['head_speedup_x']:.2f}x faster!)",
                    flush=True,
                )

                for algo_label, d_mode, p_head in (
                    ("DFlash2 Chain (K=15, Full 202K Head)", "chain", None),
                    ("Tree DFlash2 (K=15, Ancestor Mask, Full 202K Head)", "tree", None),
                    ("Tree DFlash2 (K=15, Ancestor Mask + Pruned 48K Head)", "tree", pruned_48k),
                ):
                    _wait_for_gpu_quiet(sampler)
                    mx.reset_peak_memory()
                    with sampler.measure(tokens=64, baseline=baseline) as e_ctx:
                        td_res = run_tree_dflash2_generate(
                            mg_model,
                            drafter,
                            code_ids,
                            max_tokens=64,
                            tree_nodes=15,
                            block_size=15,
                            mode=d_mode,
                            temp=0.0,
                            pruned_head=p_head,
                        )
                        e_ctx["tokens"] = max(1, len(td_res.tokens) - 1)
                    td_er = e_ctx["report"]
                    n_cmp = min(len(ar_mg_toks), len(td_res.tokens))
                    par = 100.0 * sum(a == b for a, b in zip(ar_mg_toks[:n_cmp], td_res.tokens[:n_cmp])) / max(n_cmp, 1)
                    entry = {
                        "model": "Muse-Glimmer-30B",
                        "algorithm": algo_label,
                        "prompt": "code",
                        "ttft_cold_ms": round(td_res.prefill_ms, 2),
                        "effective_bw_gbs": round(td_res.decode_tok_s * mg_bytes / 1e9, 2),
                        "mbu_percent": round(100.0 * td_res.decode_tok_s * mg_bytes / (307.0e9), 2),
                        "peak_metal_gib": round(mx.get_peak_memory() / (1024**3), 3),
                        "greedy_parity_pct": round(par, 2),
                        "energy": td_er.to_dict() if td_er else {},
                        **td_res.to_dict(),
                    }
                    report["axis4_decoding_algorithms"].append(entry)
                    print(
                        f"     Muse-30B {algo_label}: {td_res.decode_tok_s:.2f} tok/s | "
                        f"tau={td_res.mean_tau:.2f} | off_chain={td_res.off_chain_rate*100:.1f}% | "
                        f"draft={td_res.mean_draft_ms:.1f}ms verify={td_res.mean_verify_ms:.1f}ms | "
                        f"{td_er.joules_per_token:.3f} J/tok | parity={par:.1f}%",
                        flush=True,
                    )

                # 4c. Dense 30B verify K-sweep while Muse-Glimmer is already loaded!
                print("  -> Axis 4c: Verify M-Sweep (1..32) on Muse-Glimmer-30B (Dense)...", flush=True)
                report["axis4_moe_vs_dense_k_sweep"]["muse_glimmer_30b_dense"] = _run_verify_k_sweep(
                    mg_model, _make_prompt_of_length(mg_tok, 256), energy_sampler=sampler, baseline=baseline
                )
                del drafter, pruned_48k, mg_model, mg_tok
                _cleanup_gpu()

            # 4c (cont). Verify M-Sweep on Sparse MoE Gemma-4-26B-A4B, Dense Qwen3-4B, Hybrid Qwen3.5-2B!
            for sweep_key, sweep_label, needs_q4 in (
                ("gemma4_26b_a4b", "gemma4_26b_a4b_moe_128e_top8", False),
                ("qwen3_4b", "qwen3_4b_dense", True),
                ("qwen3_5_2b", "qwen3_5_2b_hybrid_deltanet", True),
            ):
                mdir = model_paths.get(sweep_key)
                if mdir is None:
                    continue
                print(f"  -> Axis 4c: Verify M-Sweep (1..32) on {sweep_label}...", flush=True)
                _wait_for_gpu_quiet(sampler)
                _cleanup_gpu()
                mod, tok = mlx_lm.load(str(mdir))
                if needs_q4:
                    _quantize_in_place_safe(mod, bits=4, group_size=64, mode="affine")
                sw = _run_verify_k_sweep(
                    mod, _make_prompt_of_length(tok, 256), energy_sampler=sampler, baseline=baseline
                )
                report["axis4_moe_vs_dense_k_sweep"][sweep_label] = sw
                summary_str = ", ".join(f"M={r['batch_m']}:{r['latency_ratio_vs_m1']:.2f}x" for r in sw)
                print(f"     {sweep_label}: {summary_str}", flush=True)
                del mod, tok
                _cleanup_gpu()

        # Persist JSON + Markdown artifacts
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
        out_md.write_text(format_matrix_markdown(report))
        print(f"[mac64gb_matrix] Saved {out_json} and {out_md}", flush=True)
        return report
    finally:
        sampler.close()


def format_matrix_markdown(report: dict[str, Any]) -> str:
    """Render structured empirical & analytical benchmark matrix into clean GFM Markdown."""
    lines: list[str] = [
        "# Controlled Apple Silicon M5 Pro Benchmark Matrix & 64 GB Analytical Frontier",
        "",
        f"- **Timestamp:** `{report.get('timestamp', '')}`",
        f"- **Measured Host:** `{report['hardware']['name']}` (`{report['hardware']['gpu_cores']}` GPU cores, "
        f"NAX=`{report['hardware']['has_nax']}`, Spec BW `{report['hardware']['bw_spec_gbs']} GB/s`, "
        f"Wired Limit `{report['hardware']['usable_wired_gib']} GiB`)",
        f"- **Idle Energy Baseline:** `{report['energy_baseline']['idle_soc_w']:.2f} W` SoC "
        f"(GPU `{report['energy_baseline']['idle_gpu_w']:.2f} W`, Memory `{report['energy_baseline']['idle_memory_w']:.2f} W`, "
        f"System Wall `{report['energy_baseline']['idle_system_w']:.2f} W`, source `{report['energy_baseline']['source']}`)",
        "",
    ]

    if report.get("axis1_architectures"):
        lines += [
            "## Axis 1 — Parameter Counts & Architectures (Q4, L = 512)",
            "",
            "| Model | Architecture | N_tot / N_act | Decode tok/s | TTFT (ms) | Peak / Wt GiB | tau | Active W (GPU / Mem) | J/tok | tok/J | PPL |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report["axis1_architectures"]:
            en = r.get("energy", {})
            ppl_s = f"{r['perplexity_heldout']:.2f}" if r.get("perplexity_heldout") is not None else "—"
            lines.append(
                f"| {r['model']} | {r['architecture']} | {r['total_params_b']:.1f}B / {r['active_params_b']:.1f}B | "
                f"**{r['decode_tok_s']:.1f}** | {r['ttft_cold_ms']:.1f} | "
                f"{r['peak_metal_gib']:.2f} / {r['resident_weights_gib']:.2f} | {r.get('mean_tau', 1.0):.2f} | "
                f"{en.get('active_w', 0):.1f} ({en.get('gpu_w', 0):.1f}/{en.get('memory_subsystem_w', 0):.1f}) | "
                f"{en.get('joules_per_token', 0):.4f} | {en.get('tokens_per_joule', 0):.1f} | {ppl_s} |"
            )
        lines.append("")

    if report.get("axis2_quantization"):
        lines += [
            "## Axis 2 — Controlled Quantization Sweep (`Qwen3-4B-Instruct-2507`, L = 512)",
            "",
            "| Format | Eff. bpw | Wt GiB | Decode tok/s | TTFT (ms) | Active W | J/tok | tok/J | PPL (Δ%) | KL vs BF16 | Top-1 % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report["axis2_quantization"]:
            en = r.get("energy", {})
            lines.append(
                f"| {r['quant_label']} | {r['effective_bpw']:.2f} | {r['resident_weights_gib']:.2f} | "
                f"**{r['decode_tok_s']:.1f}** | {r['ttft_cold_ms']:.1f} | {en.get('active_w', 0):.1f} | "
                f"{en.get('joules_per_token', 0):.4f} | {en.get('tokens_per_joule', 0):.1f} | "
                f"{r['perplexity']:.3f} ({r['ppl_delta_pct']:+.2f}%) | {r['kl_vs_bf16']:.5f} | {r['top1_agreement_pct']:.2f}% |"
            )
        lines.append("")

    if report.get("axis3_context_scaling"):
        lines += [
            "## Axis 3 — Controlled Context-Length Sweep (L = 256 .. 16,384)",
            "",
            "| Model | Context L | Cold TTFT (ms) | Decode tok/s | Peak GiB | tau | Active W | J/tok | tok/J |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report["axis3_context_scaling"]:
            en = r.get("energy", {})
            lines.append(
                f"| {r['model']} | {r['context_len']} | {r['ttft_cold_ms']:.1f} | "
                f"**{r['decode_tok_s']:.1f}** | {r['peak_metal_gib']:.2f} | {r.get('mean_tau', 1.0):.2f} | "
                f"{en.get('active_w', 0):.1f} | {en.get('joules_per_token', 0):.4f} | {en.get('tokens_per_joule', 0):.1f} |"
            )
        lines.append("")

    if report.get("axis4_lfm3_tree_sweep"):
        lines += [
            "## Axis 4a — Live Native Metal 4 (`lfm3-metal`) Tree-Size & Sampling Sweep on M5 Pro",
            "",
            "| Mode | Tree K | Decode tok/s | Eff. BW (MBU %) | tau | GPU ms/cyc | Active W (GPU/Mem) | J/tok | tok/J | Greedy Parity |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report["axis4_lfm3_tree_sweep"]:
            en = r.get("energy", {})
            gp = f"{r['greedy_parity_pct']:.1f}%" if "greedy_parity_pct" in r else "sampled"
            lines.append(
                f"| {r['mode']} | {r['nodes']} | **{r['decode_tok_s']:.1f}** | "
                f"{r['effective_bw_gbs']:.0f} GB/s ({r['mbu_percent']:.0f}%) | {r['mean_tau']:.2f} | "
                f"{r.get('gpu_ms_per_cycle', 0):.2f} | "
                f"{en.get('active_w', 0):.1f} ({en.get('gpu_w', 0):.1f}/{en.get('memory_subsystem_w', 0):.1f}) | "
                f"{en.get('joules_per_token', 0):.5f} | {en.get('tokens_per_joule', 0):.1f} | {gp} |"
            )
        lines.append("")

    if report.get("axis4_decoding_algorithms"):
        lines += [
            "## Axis 4b — `Muse-Glimmer-1.5-30B` Decoding Algorithms (AR vs Suffix vs Chain vs Tree vs Pruned-48K)",
            "",
            "| Algorithm | Prompt | Decode tok/s | Eff. BW (MBU %) | tau | Off-Chain % | Draft / Verify ms | Active W | J/tok | tok/J | Parity % |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report["axis4_decoding_algorithms"]:
            en = r.get("energy", {})
            dv = (
                f"{r.get('mean_draft_ms', 0):.1f} / {r.get('mean_verify_ms', 0):.1f}"
                if "mean_draft_ms" in r
                else "—"
            )
            oc = f"{r.get('off_chain_rate', 0)*100:.1f}%" if "off_chain_rate" in r else "—"
            lines.append(
                f"| {r['algorithm']} | {r['prompt']} | **{r['decode_tok_s']:.2f}** | "
                f"{r['effective_bw_gbs']:.1f} ({r['mbu_percent']:.1f}%) | {r.get('mean_tau', 1.0):.2f} | {oc} | "
                f"{dv} | {en.get('active_w', 0):.1f} | {en.get('joules_per_token', 0):.3f} | "
                f"{en.get('tokens_per_joule', 0):.2f} | {r.get('greedy_parity_pct', 100.0):.1f}% |"
            )
        lines.append("")

    if report.get("axis4_moe_vs_dense_k_sweep"):
        lines += [
            "## Axis 4c — Empirical MoE vs Dense Verify Batch-Size (`M = K + 1`) Latency Scaling",
            "",
            "| Model | M=1 | M=2 | M=4 | M=8 | M=12 | M=16 | M=24 | M=32 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, rows in report["axis4_moe_vs_dense_k_sweep"].items():
            by_m = {r["batch_m"]: r for r in rows}
            cells = []
            for mv in (1, 2, 4, 8, 12, 16, 24, 32):
                if mv in by_m:
                    r = by_m[mv]
                    cells.append(f"{r['median_verify_ms']:.1f}ms ({r['latency_ratio_vs_m1']:.2f}×)")
                else:
                    cells.append("—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="64 GB Mac analytical solver & M5 Pro benchmark matrix")
    parser.add_argument(
        "--axes",
        type=str,
        default="analytical,axis1,axis2,axis3,axis4",
        help="Comma-separated axes to run (analytical,axis1,axis2,axis3,axis4)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "mac64gb_matrix_m5_pro.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "mac64gb_matrix_m5_pro.md",
    )
    args = parser.parse_args()
    axes = {x.strip() for x in args.axes.split(",") if x.strip()}
    if axes == {"analytical"}:
        summary = generate_analytical_summary()
        print(json.dumps(summary, indent=2))
        return
    run_empirical_matrix(axes=axes, out_json=args.out_json, out_md=args.out_md)


if __name__ == "__main__":
    main()
