"""TEAL Training-Free Activation-Sparse 4-bit Quantized Metal GEMV for Apple Silicon.

Key architectural insight for Apple Silicon unified memory (128-byte DRAM cache lines):
Standard MLX 4-bit affine weights have row-major layout (N, K // 8), where a single
group of 64 weights occupies only 32 bytes — meaning skipping isolated input blocks
still pulls full 128-byte DRAM cache lines.

By repacking weights into column-block-major layout aligned with quantization group_size:
    w_q_col:    (K // G, N, G // 8)   [uint32]
    scales_col: (K // G, N)           [fp16/bf16/fp32]
    biases_col: (K // G, N)           [fp16/bf16/fp32]
each input block `b` occupies `N * (G // 2)` contiguous bytes in DRAM (e.g., ~640 KB
for Muse Glimmer N=19968, G=64). When the in-kernel activation magnitude gate marks
block `b` below threshold `tau`, ZERO threads touch block `b`'s weight memory,
physically skipping DRAM cache lines and delivering proportional decode speedup!
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Literal, overload

import mlx.core as mx
import numpy as np
from mlx import nn

from sg_infer.config import detect_hardware

MetricKind = Literal["rms", "max"]

_SUPPORTED_GROUP_SIZES = (32, 64, 128)


@lru_cache(maxsize=512)
def _cached_scalar(value: float, dtype: mx.Dtype) -> mx.array:
    arr = mx.array(value, dtype=dtype)
    mx.eval(arr)
    return arr


# ---------------------------------------------------------------------------
# Weight repacking into contiguous column blocks aligned with group_size
# ---------------------------------------------------------------------------

def repack_weights_column_blocks(
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    group_size: int = 64,
    bits: int = 4,
) -> tuple[mx.array, mx.array, mx.array]:
    """Repack standard row-major 4-bit affine weights into column-block-major layout.

    Args:
        w_q: Quantized weight of shape (N, K // 8), dtype uint32.
        scales: Scales of shape (N, K // group_size).
        biases: Biases of shape (N, K // group_size).
        group_size: Quantization group size (32, 64, or 128).
        bits: Bit width (must be 4).

    Returns:
        (w_q_col, scales_col, biases_col) with shapes:
            w_q_col:    (n_blocks, N, group_size // 8)  [contiguous uint32]
            scales_col: (n_blocks, N)                   [contiguous]
            biases_col: (n_blocks, N)                   [contiguous]
    """
    if bits != 4:
        raise ValueError(f"Column-block repacking currently supports 4-bit only, got {bits}")
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"group_size must be one of {_SUPPORTED_GROUP_SIZES}, got {group_size}"
        )
    if w_q.ndim != 2:
        raise ValueError(f"Expected 2D w_q (N, K//8), got shape {w_q.shape}")

    n_out, k_words = w_q.shape
    words_per_block = group_size // 8
    if k_words % words_per_block != 0:
        raise ValueError(
            f"w_q last dim ({k_words}) must be divisible by group_size // 8 ({words_per_block})"
        )
    n_blocks = k_words // words_per_block
    if scales.shape != (n_out, n_blocks) or biases.shape != (n_out, n_blocks):
        raise ValueError(
            f"Expected scales/biases shape {(n_out, n_blocks)}, "
            f"got scales={scales.shape}, biases={biases.shape}"
        )

    w_q_col = mx.contiguous(
        w_q.reshape(n_out, n_blocks, words_per_block).transpose(1, 0, 2)
    )
    scales_col = mx.contiguous(scales.transpose(1, 0))
    biases_col = mx.contiguous(biases.transpose(1, 0))
    return w_q_col, scales_col, biases_col


# ---------------------------------------------------------------------------
# Custom Metal Kernel: TEAL Block-Sparse 4-bit Affine GEMV
# ---------------------------------------------------------------------------

_TEAL_SPARSE_QGEMV_4BIT_SOURCE = """
    constexpr uint TG = 128u;
    constexpr uint NSG = TG / 32u;             // 4 SIMDgroups per threadgroup
    constexpr uint LANES_PER_ROW = 4u;         // 4 lanes collaboratively cover 1 block row
    constexpr uint ROWS_PER_SG_PASS = 8u;      // 32 / 4 = 8 rows per SIMDgroup pass
    constexpr uint WORDS_PER_BLOCK = G / 8u;   // 4 (G=32), 8 (G=64), 16 (G=128)
    constexpr uint WORDS_PER_LANE = WORDS_PER_BLOCK / LANES_PER_ROW; // 1, 2, 4
    constexpr uint ELEMS_PER_LANE = WORDS_PER_LANE * 8u;             // 8, 16, 32
    constexpr uint TILE_B = 128u;

    threadgroup uchar flags[TILE_B];
    threadgroup ushort active_b[TILE_B];
    threadgroup uint n_active_shared;

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint tg_row_base = threadgroup_position_in_grid.x * (NSG * ROWS_PER_SG_PASS * UNROLL_N);
    uint sg_row_base = tg_row_base + sg * (ROWS_PER_SG_PASS * UNROLL_N);
    uint lane_row_off = lane >> 2u;   // 0..7
    uint sub = lane & 3u;             // 0..3

    float acc[UNROLL_N];
    #pragma unroll
    for (uint u = 0; u < UNROLL_N; u++) {
        acc[u] = 0.0f;
    }

    uint total_blocks = uint(n_blocks);
    uint out_dim = uint(n_out);
    float tau = threshold;

    for (uint b0 = 0u; b0 < total_blocks; b0 += TILE_B) {
        uint tile_len = metal::min(TILE_B, total_blocks - b0);

        // Step 1: Cooperative in-kernel activation block gating (all SIMDgroups)
        for (uint bi = sg; bi < tile_len; bi += NSG) {
            uint b = b0 + bi;
            size_t x_blk = size_t(b) * size_t(G);
            float m_local = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < (G / 32u); i++) {
                float val = static_cast<float>(x[x_blk + lane + i * 32u]);
                if (METRIC == 0) {
                    m_local = metal::fma(val, val, m_local);
                } else {
                    m_local = metal::max(m_local, metal::abs(val));
                }
            }
            float m_val = (METRIC == 0)
                ? metal::sqrt(simd_sum(m_local) / float(G))
                : simd_max(m_local);
            if (lane == 0u) {
                flags[bi] = (m_val > 0.0f && m_val >= tau) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: Compact active block list for this tile
        if (tid == 0u) {
            uint cnt = 0u;
            for (uint bi = 0u; bi < tile_len; bi++) {
                if (flags[bi] != 0u) {
                    active_b[cnt++] = ushort(b0 + bi);
                }
            }
            n_active_shared = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = n_active_shared;

        // Step 3: Sparse 4-bit GEMV — skipped blocks NEVER issue DRAM reads!
        for (uint ai = 0u; ai < cnt; ai++) {
            uint b = uint(active_b[ai]);
            size_t x_off = size_t(b) * size_t(G) + size_t(sub) * size_t(ELEMS_PER_LANE);

            float xv[ELEMS_PER_LANE];
            float x_sum = 0.0f;
            #pragma unroll
            for (uint e = 0u; e < ELEMS_PER_LANE; e++) {
                float v = static_cast<float>(x[x_off + e]);
                xv[e] = v;
                x_sum += v;
            }

            size_t sb_base = size_t(b) * size_t(out_dim);
            size_t w_blk_base = sb_base * size_t(WORDS_PER_BLOCK);

            #pragma unroll
            for (uint u = 0u; u < UNROLL_N; u++) {
                uint row = sg_row_base + u * ROWS_PER_SG_PASS + lane_row_off;
                if (row < out_dim) {
                    size_t w_off = w_blk_base
                        + size_t(row) * size_t(WORDS_PER_BLOCK)
                        + size_t(sub) * size_t(WORDS_PER_LANE);
                    float dq = 0.0f;
                    #pragma unroll
                    for (uint wi = 0u; wi < WORDS_PER_LANE; wi++) {
                        uint packed = w_q_col[w_off + wi];
                        uint be = wi * 8u;
                        dq = metal::fma(xv[be + 0u], float(packed & 0xfu), dq);
                        dq = metal::fma(xv[be + 1u], float((packed >> 4u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 2u], float((packed >> 8u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 3u], float((packed >> 12u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 4u], float((packed >> 16u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 5u], float((packed >> 20u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 6u], float((packed >> 24u) & 0xfu), dq);
                        dq = metal::fma(xv[be + 7u], float((packed >> 28u) & 0xfu), dq);
                    }
                    float sc = static_cast<float>(scales_col[sb_base + size_t(row)]);
                    float bi_val = static_cast<float>(biases_col[sb_base + size_t(row)]);
                    acc[u] = metal::fma(sc, dq, metal::fma(bi_val, x_sum, acc[u]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Final 4-lane SIMDgroup reduction (once per output row)
    #pragma unroll
    for (uint u = 0u; u < UNROLL_N; u++) {
        float total = acc[u];
        total += simd_shuffle_xor(total, ushort(1));
        total += simd_shuffle_xor(total, ushort(2));
        uint row = sg_row_base + u * ROWS_PER_SG_PASS + lane_row_off;
        if (sub == 0u && row < out_dim) {
            out[row] = static_cast<T>(total);
        }
    }
"""

_teal_sparse_qgemv_4bit_kernel = mx.fast.metal_kernel(
    name="sg_teal_sparse_qgemv_4bit",
    input_names=[
        "x",
        "w_q_col",
        "scales_col",
        "biases_col",
        "n_out",
        "n_blocks",
        "threshold",
    ],
    output_names=["out"],
    source=_TEAL_SPARSE_QGEMV_4BIT_SOURCE,
)


def teal_sparse_qgemv_4bit(
    x: mx.array,
    w_q_col: mx.array,
    scales_col: mx.array,
    biases_col: mx.array,
    *,
    group_size: int = 64,
    threshold: float = 0.0,
    metric: MetricKind = "rms",
    unroll_n: int = 2,
) -> mx.array:
    """Execute TEAL activation-sparse 4-bit affine Metal GEMV for single-token decode.

    Args:
        x: Input activation of shape (K,), (1, K), or (1, 1, K).
        w_q_col: Column-block-repacked weights (n_blocks, N, group_size // 8), uint32.
        scales_col: Column-block scales (n_blocks, N).
        biases_col: Column-block biases (n_blocks, N).
        group_size: Quantization group size (32, 64, or 128).
        threshold: Magnitude threshold `tau` (>= 0.0). At `tau=0.0`, only exact-zero
            input blocks are skipped, yielding numerical equivalence to dense GEMV.
        metric: Block magnitude metric: "rms" (block L2 RMS) or "max" (block max-abs).
        unroll_n: Rows per lane unroll factor (1, 2, or 4).

    Returns:
        Output tensor matching `x`'s leading dimensions with last dim `N`.
    """
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"teal_sparse_qgemv_4bit requires group_size in {_SUPPORTED_GROUP_SIZES}, got {group_size}"
        )
    if metric not in ("rms", "max"):
        raise ValueError(f"metric must be 'rms' or 'max', got {metric!r}")

    orig_leading = x.shape[:-1]
    k_dim = x.shape[-1]
    m_tokens = x.size // k_dim
    if m_tokens != 1:
        raise ValueError(
            f"teal_sparse_qgemv_4bit supports single-token decode (M == 1), got M={m_tokens}"
        )

    n_blocks, n_out, words_per_block = w_q_col.shape
    if words_per_block * 8 != group_size or n_blocks * group_size != k_dim:
        raise ValueError(
            f"Weight shape {w_q_col.shape} incompatible with K={k_dim}, group_size={group_size}"
        )

    x_1d = x.reshape(k_dim)
    tg = 128
    rows_per_tg = (tg // 32) * 8 * unroll_n  # 32 * unroll_n
    n_tg = (n_out + rows_per_tg - 1) // rows_per_tg

    tau = max(0.0, float(threshold))
    metric_id = 0 if metric == "rms" else 1

    out_1d = _teal_sparse_qgemv_4bit_kernel(
        inputs=[
            x_1d,
            w_q_col,
            scales_col,
            biases_col,
            _cached_scalar(n_out, mx.uint32),
            _cached_scalar(n_blocks, mx.uint32),
            _cached_scalar(tau, mx.float32),
        ],
        template=[
            ("T", x.dtype),
            ("TSB", scales_col.dtype),
            ("G", group_size),
            ("METRIC", metric_id),
            ("UNROLL_N", unroll_n),
        ],
        grid=(n_tg * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_out,)],
        output_dtypes=[x.dtype],
    )[0]
    return out_1d.reshape(orig_leading + (n_out,))


# ---------------------------------------------------------------------------
# Calibration & Sparsity Inspection Helpers
# ---------------------------------------------------------------------------

def _block_metrics(
    acts: mx.array, block_size: int = 64, metric: MetricKind = "rms"
) -> mx.array:
    k_dim = acts.shape[-1]
    if k_dim % block_size != 0:
        raise ValueError(
            f"Activation last dim ({k_dim}) must be divisible by block_size ({block_size})"
        )
    a = acts.astype(mx.float32).reshape(-1, k_dim // block_size, block_size)
    if metric == "rms":
        return mx.sqrt(mx.mean(a * a, axis=-1))
    if metric == "max":
        return mx.max(mx.abs(a), axis=-1)
    raise ValueError(f"metric must be 'rms' or 'max', got {metric!r}")


def measure_block_sparsity(
    x: mx.array,
    threshold: float,
    block_size: int = 64,
    metric: MetricKind = "rms",
) -> float:
    """Measure the exact fraction of input blocks skipped by `teal_sparse_qgemv_4bit`."""
    m = _block_metrics(x, block_size=block_size, metric=metric)
    tau = max(0.0, float(threshold))
    active = (m > 0.0) & (m >= tau)
    mx.eval(active)
    return float(1.0 - mx.mean(active.astype(mx.float32)).item())


def _calibrate_single_layer(
    acts: mx.array | Sequence[mx.array],
    target_sparsity: float,
    block_size: int,
    metric: MetricKind,
) -> float:
    if isinstance(acts, mx.array):
        tensors = [acts]
    else:
        tensors = list(acts)
    if not tensors:
        return 0.0

    chunks = []
    for t in tensors:
        m = _block_metrics(t, block_size=block_size, metric=metric).reshape(-1)
        mx.eval(m)
        chunks.append(np.asarray(m, dtype=np.float32))
    scores = np.concatenate(chunks, axis=0)
    if scores.size == 0 or target_sparsity <= 0.0:
        return 0.0
    if target_sparsity >= 1.0:
        return float(np.max(scores)) + 1e-6
    return float(np.quantile(scores, float(target_sparsity)))


@overload
def calibrate_teal_thresholds(
    activations_list: dict[str, mx.array | Sequence[mx.array]],
    target_sparsity: float = 0.45,
    block_size: int = 64,
    metric: MetricKind = "rms",
) -> dict[str, float]: ...


@overload
def calibrate_teal_thresholds(
    activations_list: Sequence[mx.array | Sequence[mx.array]],
    target_sparsity: float = 0.45,
    block_size: int = 64,
    metric: MetricKind = "rms",
) -> list[float]: ...


def calibrate_teal_thresholds(
    activations_list: (
        dict[str, mx.array | Sequence[mx.array]]
        | Sequence[mx.array | Sequence[mx.array]]
    ),
    target_sparsity: float = 0.45,
    block_size: int = 64,
    metric: MetricKind = "rms",
) -> dict[str, float] | list[float]:
    """Compute exact per-layer TEAL magnitude thresholds achieving `target_sparsity`.

    Accepts either:
      - `dict[layer_name, mx.array | Sequence[mx.array]]` -> returns `dict[layer_name, float]`
      - `Sequence[mx.array | Sequence[mx.array]]` (one entry per layer) -> returns `list[float]`
    """
    if not (0.0 <= target_sparsity <= 1.0):
        raise ValueError(f"target_sparsity must be in [0, 1], got {target_sparsity}")

    if isinstance(activations_list, dict):
        return {
            name: _calibrate_single_layer(acts, target_sparsity, block_size, metric)
            for name, acts in activations_list.items()
        }
    return [
        _calibrate_single_layer(acts, target_sparsity, block_size, metric)
        for acts in activations_list
    ]


# ---------------------------------------------------------------------------
# ColumnBlockSparseQuantLinear Module
# ---------------------------------------------------------------------------

class ColumnBlockSparseQuantLinear(nn.Module):
    """Activation-sparse quantized linear layer using TEAL column-block repacking.

    During single-token decode (B == 1, L == 1) with 4-bit affine quantization and
    `threshold > 0.0` (or `force_sparse_kernel=True`), dispatches to the custom
    `teal_sparse_qgemv_4bit` Metal kernel that physically skips DRAM cache lines
    of inactive input column blocks.

    During prefill / speculative verification (M = B * L > 1), non-4-bit modes,
    or when `threshold <= 0.0`, falls back cleanly to dense `mx.quantized_matmul`
    (or M5 NAX `mx.qqmm` when applicable).
    """

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array | None = None,
        *,
        bias: mx.array | None = None,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        threshold: float = 0.0,
        metric: MetricKind = "rms",
        keep_dense: bool = True,
        nax_crossover_k: int | None = None,
        unroll_n: int = 2,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = str(mode)
        self.threshold = float(threshold)
        self.metric: MetricKind = metric
        self.keep_dense = bool(keep_dense)
        self.unroll_n = int(unroll_n)
        self._nax_available = (
            bool(mx.metal.is_nax_available())
            if hasattr(mx.metal, "is_nax_available")
            else False
        )
        self.nax_crossover_k = (
            int(nax_crossover_k)
            if nax_crossover_k is not None
            else detect_hardware().nax_crossover_k
        )

        self._can_sparse = (
            self.mode == "affine"
            and self.bits == 4
            and self.group_size in _SUPPORTED_GROUP_SIZES
            and biases is not None
        )

        if self._can_sparse:
            w_q_col, scales_col, biases_col = repack_weights_column_blocks(
                weight, scales, biases, group_size=self.group_size, bits=self.bits
            )
            self.w_q_col = w_q_col
            self.scales_col = scales_col
            self.biases_col = biases_col

        if keep_dense or not self._can_sparse:
            self.weight = weight
            self.scales = scales
            if biases is not None:
                self.biases = biases

        if bias is not None:
            self.bias = bias

        self.freeze()

    @classmethod
    def from_quantized_linear(
        cls,
        ql: nn.QuantizedLinear,
        *,
        threshold: float = 0.0,
        metric: MetricKind = "rms",
        keep_dense: bool = True,
        nax_crossover_k: int | None = None,
        unroll_n: int = 2,
    ) -> ColumnBlockSparseQuantLinear:
        return cls(
            weight=ql["weight"],
            scales=ql["scales"],
            biases=ql.get("biases"),
            bias=ql.get("bias"),
            group_size=ql.group_size,
            bits=ql.bits,
            mode=ql.mode,
            threshold=threshold,
            metric=metric,
            keep_dense=keep_dense,
            nax_crossover_k=nax_crossover_k,
            unroll_n=unroll_n,
        )

    def _dense_weights(self) -> tuple[mx.array, mx.array, mx.array | None]:
        if "weight" in self:
            return self["weight"], self["scales"], self.get("biases")
        # Reconstruct row-major layout on the fly when keep_dense=False
        n_blocks, n_out, words_per_block = self["w_q_col"].shape
        w_q = mx.contiguous(
            self["w_q_col"].transpose(1, 0, 2).reshape(n_out, n_blocks * words_per_block)
        )
        scales = mx.contiguous(self["scales_col"].transpose(1, 0))
        biases = mx.contiguous(self["biases_col"].transpose(1, 0))
        return w_q, scales, biases

    def __call__(
        self,
        x: mx.array,
        *,
        threshold: float | None = None,
        force_sparse_kernel: bool = False,
    ) -> mx.array:
        tau = self.threshold if threshold is None else float(threshold)
        m_tokens = x.size // x.shape[-1]

        if (
            self._can_sparse
            and m_tokens == 1
            and (tau > 0.0 or force_sparse_kernel)
        ):
            y = teal_sparse_qgemv_4bit(
                x,
                self["w_q_col"],
                self["scales_col"],
                self["biases_col"],
                group_size=self.group_size,
                threshold=tau,
                metric=self.metric,
                unroll_n=self.unroll_n,
            )
        else:
            w_q, scales, biases = self._dense_weights()
            if (
                self.mode in ("nvfp4", "mxfp4", "mxfp8")
                and m_tokens >= self.nax_crossover_k
                and self._nax_available
            ):
                y = mx.qqmm(
                    x,
                    w_q,
                    scales,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode=self.mode,
                )
            else:
                y = mx.quantized_matmul(
                    x,
                    w_q,
                    scales=scales,
                    biases=biases,
                    transpose=True,
                    group_size=self.group_size,
                    bits=self.bits,
                    mode=self.mode,
                )

        if "bias" in self:
            y = y + self["bias"]
        return y
