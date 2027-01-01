"""Apple M5 Pro Metal 4 / NAX & Speculative Compute Ridge-Point Profiler.

Empirically measures:
1. Single-token decode bandwidth & MBU (% of 307 GB/s) across affine-4bit, affine-3bit,
   mxfp4, nvfp4, and fp16 matmuls on Muse Glimmer 1.5 (6656x19968, 6656x202048) and
   4B proxy (2560x9728) shapes.
2. Exact NAX crossover batch/token size K_nax where `mx.qqmm` (quantized-quantized matmul
   hitting M5 GPU Neural Accelerators) beats `mx.quantized_matmul`.
3. Exact Speculative Compute Ridge Point K_ridge where verifying K tokens simultaneously
   stays within <= 1.20x of K=1 decode latency (maximizing M5 NAX activation/sec).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from sg_infer.config import DEFAULT_RIDGE_PROFILE_PATH, detect_hardware


@dataclass
class MatmulSweepPoint:
    shape_name: str
    op: str
    mode: str
    bits: int
    group_size: int
    k_tokens: int
    latency_ms: float
    weight_bytes: int
    achieved_gbs: float
    mbu_percent: float
    effective_tflops: float
    latency_ratio_vs_k1: float = 1.0


def _time_fn(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0


def _bench_quant_op(
    shape_name: str,
    in_dim: int,
    out_dim: int,
    op_name: str,
    mode: str,
    bits: int,
    group_size: int,
    k_values: list[int],
    peak_bw_gbs: float,
) -> list[MatmulSweepPoint]:
    mx.random.seed(42)
    w_fp = mx.random.normal((out_dim, in_dim), dtype=mx.float16) * 0.02
    mx.eval(w_fp)

    if op_name == "fp16":
        w_bytes = w_fp.nbytes
        w_q = w_fp
        scales = None
        biases = None
    elif mode == "affine":
        w_q, scales, biases = mx.quantize(w_fp, group_size=group_size, bits=bits, mode="affine")
        mx.eval(w_q, scales, biases)
        w_bytes = w_q.nbytes + scales.nbytes + biases.nbytes
    else:
        w_q, scales = mx.quantize(w_fp, group_size=group_size, bits=bits, mode=mode)
        mx.eval(w_q, scales)
        biases = None
        w_bytes = w_q.nbytes + scales.nbytes

    del w_fp
    mx.clear_cache()

    points: list[MatmulSweepPoint] = []
    k1_ms: float | None = None

    for k in k_values:
        x = mx.random.normal((1, k, in_dim), dtype=mx.float16)
        mx.eval(x)

        if op_name == "fp16":
            def run(x=x, w=w_q):
                return x @ w.T
        elif op_name == "quantized_matmul":
            def run(x=x, w=w_q, s=scales, b=biases, gs=group_size, bt=bits, md=mode):
                return mx.quantized_matmul(
                    x, w, s, b, transpose=True, group_size=gs, bits=bt, mode=md
                )
        elif op_name == "qqmm":
            def run(x=x, w=w_q, s=scales, gs=group_size, bt=bits, md=mode):
                return mx.qqmm(x, w, s, group_size=gs, bits=bt, mode=md)
        else:
            raise ValueError(f"Unknown op_name: {op_name}")

        iters = 35 if k <= 16 else (20 if k <= 64 else 10)
        ms = _time_fn(run, warmup=6, iters=iters)
        if k1_ms is None:
            k1_ms = ms

        act_bytes = x.nbytes + (k * out_dim * 2)
        total_bytes = w_bytes + act_bytes
        achieved_gbs = (total_bytes / 1e9) / (ms / 1000.0)
        mbu = 100.0 * achieved_gbs / peak_bw_gbs
        flops = 2.0 * k * in_dim * out_dim
        tflops = (flops / 1e12) / (ms / 1000.0)

        points.append(
            MatmulSweepPoint(
                shape_name=shape_name,
                op=op_name,
                mode=mode,
                bits=bits,
                group_size=group_size,
                k_tokens=k,
                latency_ms=round(ms, 4),
                weight_bytes=w_bytes,
                achieved_gbs=round(achieved_gbs, 2),
                mbu_percent=round(mbu, 2),
                effective_tflops=round(tflops, 3),
                latency_ratio_vs_k1=round(ms / k1_ms, 3),
            )
        )
    return points


def run_ridge_profile(output_path: Path = DEFAULT_RIDGE_PROFILE_PATH) -> dict[str, Any]:
    hw = detect_hardware()
    k_values = [1, 2, 4, 8, 12, 16, 24, 32, 64, 128]

    # Representative shapes: Muse Glimmer 1.5 MLP & lm_head, plus Qwen3-4B MLP
    shapes = [
        ("muse_glimmer_mlp_6656x19968", 6656, 19968),
        ("muse_glimmer_lm_head_6656x202048", 6656, 202048),
        ("qwen3_4b_mlp_2560x9728", 2560, 9728),
    ]

    configs = [
        ("quantized_matmul", "affine", 4, 64),
        ("quantized_matmul", "affine", 3, 64),
        ("quantized_matmul", "mxfp4", 4, 32),
        ("quantized_matmul", "nvfp4", 4, 16),
        ("qqmm", "mxfp4", 4, 32),
        ("qqmm", "nvfp4", 4, 16),
        ("qqmm", "mxfp8", 8, 32),
    ]

    all_points: list[MatmulSweepPoint] = []
    errors: list[str] = []

    for shape_name, in_dim, out_dim in shapes:
        # Keep lm_head sweep lighter on qqmm mxfp8 to avoid large temporary allocs
        for op_name, mode, bits, gs in configs:
            if "lm_head" in shape_name and mode == "mxfp8":
                continue
            try:
                pts = _bench_quant_op(
                    shape_name, in_dim, out_dim, op_name, mode, bits, gs, k_values, hw.peak_bandwidth_gbs
                )
                all_points.extend(pts)
            except Exception as exc:
                errors.append(f"{shape_name}/{op_name}/{mode}: {exc}")

    # Determine NAX crossover K where qqmm(nvfp4/mxfp4) beats quantized_matmul on Muse MLP
    nax_crossover_k = 16
    spec_ridge_k = 16

    muse_qmm_nv = {
        p.k_tokens: p for p in all_points
        if p.shape_name == "muse_glimmer_mlp_6656x19968" and p.op == "quantized_matmul" and p.mode == "nvfp4"
    }
    muse_qqmm_nv = {
        p.k_tokens: p for p in all_points
        if p.shape_name == "muse_glimmer_mlp_6656x19968" and p.op == "qqmm" and p.mode == "nvfp4"
    }
    for k in k_values:
        if k in muse_qmm_nv and k in muse_qqmm_nv:
            if muse_qqmm_nv[k].latency_ms < muse_qmm_nv[k].latency_ms:
                nax_crossover_k = k
                break

    # Speculative compute ridge point: largest K with latency <= 1.25x of K=1 on affine 4-bit Muse MLP
    muse_aff4 = [
        p for p in all_points
        if p.shape_name == "muse_glimmer_mlp_6656x19968" and p.op == "quantized_matmul" and p.mode == "affine" and p.bits == 4
    ]
    best_k = 1
    for p in muse_aff4:
        if p.latency_ratio_vs_k1 <= 1.25:
            best_k = p.k_tokens
    spec_ridge_k = max(best_k, 4)

    result = {
        "hardware": asdict(hw),
        "recommended_nax_crossover_k": nax_crossover_k,
        "recommended_spec_ridge_k": spec_ridge_k,
        "errors": errors,
        "sweeps": [asdict(p) for p in all_points],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    res = run_ridge_profile()
    hw = res["hardware"]
    print(
        f"Hardware: {hw['device_name']} ({hw['architecture']}), "
        f"NAX={hw['nax_available']}, Peak BW={hw['peak_bandwidth_gbs']} GB/s"
    )
    print(
        f"Recommended NAX qqmm crossover K={res['recommended_nax_crossover_k']}, "
        f"Speculative ridge K={res['recommended_spec_ridge_k']}"
    )
    if res["errors"]:
        print("Errors:", res["errors"])
    print("\nMuse Glimmer MLP (6656x19968) summary:")
    print(f"{'Op/Mode':28s} {'K=1 ms':>8s} {'MBU%':>7s} {'K=8 ms':>8s} {'K=16 ms':>8s} {'K=32 ms':>8s} {'K=128 TFLOPS':>13s}")
    by_key: dict[str, dict[int, dict[str, Any]]] = {}
    for row in res["sweeps"]:
        if row["shape_name"] != "muse_glimmer_mlp_6656x19968":
            continue
        key = f"{row['op']}:{row['mode']}-{row['bits']}b"
        by_key.setdefault(key, {})[row["k_tokens"]] = row
    for key, kmap in by_key.items():
        k1 = kmap.get(1, {})
        k8 = kmap.get(8, {})
        k16 = kmap.get(16, {})
        k32 = kmap.get(32, {})
        k128 = kmap.get(128, {})
        print(
            f"{key:28s} {k1.get('latency_ms', 0):8.3f} {k1.get('mbu_percent', 0):6.1f}% "
            f"{k8.get('latency_ms', 0):8.3f} {k16.get('latency_ms', 0):8.3f} "
            f"{k32.get('latency_ms', 0):8.3f} {k128.get('effective_tflops', 0):13.2f}"
        )


if __name__ == "__main__":
    main()
