"""Apple Silicon Metal 4 NAX Joint Search + Speculative Verification Scheduler.

Production port of our empirically validated M5 Pro ATTC search & KV-precision stack:
- `NAXSearchPlan` & `NAXJointSearchScheduler`: encodes the measured 2D `(B_search, K_spec)`
  row-budget surface `M = B_search * (K_spec + 1)`:
  - Dense models: targets `M <= 16` (`(B=4, K=3)` optimal joint point, `B=1..8` near-free
    bandwidth amortization).
  - Sparse MoE (`Gemma-4-26B-A4B`, `128E top-8`): targets the MLX `SwitchGLU` sorted-GEMM
    phase transition at `M = 64` (`(B=4, K=15)` or `(B=8, K=7)` where step latency drops
    from `179.5 ms` at `M=32` to `106.1 ms` at `M=64`), automatically clamping `B` and `K`
    downward under battery/thermal/headroom pressure.
- `KVPrecisionGuard` (`select_kv_precision_for_search`): enforces the empirical `Q8 KV` safety
  rule, raising `Q4 KV -> Q8 KV` (or `FP16`) whenever `batch_size > 1` on reasoning or
  long-context (`> 2048` tokens) turns to prevent the `-20.0 pp` `Q4 KV x BoN-4` conflict while
  preserving `Q8 KV` (~1.9x RAM savings) with explicit warning telemetry.
- `SharedQuantizedKVStub` + `attach_shared_quantized_kv_stubs`: zero-memory pass-through stub
  for Gemma-4 trailing KV-shared layers (`previous_kvs`) under quantized KV caches.
- `chunked_shared_prefix_prefill`: 512-token chunked shared-prefix prefill preventing `O(L^2)`
  attention RAM spikes on 4K-8K prompts while remaining bit-exact with unchunked causal prefill.
- `slice_batched_cache`, `broadcast_prompt_cache`, `ConfidencePrunedBatchRunner`: live
  mid-stream DeepConf branch pruning with physical KV cache batch slicing and the
  always-keep-greedy-slot-0 safety guarantee (`-24%` wall-clock, `-28%` energy on Gemma-4).
- `DirichletStoppingMonitor`: Monte Carlo Bayesian Dirichlet consensus monitor halting parallel
  sampling as soon as posterior `P(leader > runner-up) >= confidence_threshold`.
"""

from __future__ import annotations

import copy
import logging
import math
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Empirically Measured Apple Silicon M5 Pro NAX & KV Surface Constants
# ---------------------------------------------------------------------------

NAX_TILE_ROWS = 16
DENSE_OPTIMAL_ROW_BUDGET = 16
DENSE_MAX_NEAR_FREE_BATCH = 8
MOE_SWITCH_GLU_M32_CLIFF = 32
MOE_SWITCH_GLU_M64_SWEET_SPOT = 64
MOE_SWITCH_GLU_M32_LATENCY_MS = 179.5
MOE_SWITCH_GLU_M64_LATENCY_MS = 106.1

LONG_CONTEXT_THRESHOLD_TOKENS = 2048
KV_COMPRESSION_RATIO_FP16 = 1.0
KV_COMPRESSION_RATIO_Q8 = 1.88
KV_COMPRESSION_RATIO_Q4 = 3.56

DEFAULT_LOW_BATTERY_PCT = 20.0
DEFAULT_MIN_HEADROOM_GIB = 8.0


@runtime_checkable
class PowerStateLike(Protocol):
    """Duck-typed power/thermal/memory snapshot compatible with `ATTCSystemPowerState`."""

    thermal_state: str
    battery_pct: float
    on_ac: bool
    headroom_gib: float


# ---------------------------------------------------------------------------
# KV Precision Guard (Q8 KV Safety Rule & Warning Telemetry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KVPrecisionDecision:
    """Result of `KVPrecisionGuard.select_kv_precision_for_search`."""

    effective_kv_bits: int | None
    requested_kv_bits: int | None
    clamped: bool
    reason: str
    warning: str | None = None
    estimated_kv_compression_ratio: float = 1.0


def _kv_compression_ratio(bits: int | None) -> float:
    if bits == 8:
        return KV_COMPRESSION_RATIO_Q8
    if bits == 4:
        return KV_COMPRESSION_RATIO_Q4
    return KV_COMPRESSION_RATIO_FP16


def _normalize_kv_bits(bits: int | None) -> int | None:
    if bits is None or bits == 16:
        return None
    if bits in (4, 8):
        return int(bits)
    raise ValueError(f"requested_kv_bits must be None, 4, 8, or 16; got {bits!r}")


class KVPrecisionGuard:
    """Enforces the empirically proven `Q8 KV` safety rule for batched reasoning & long context.

    Empirical Apple M5 Pro finding:
    - `Q4 KV x BoN-4` dropped `Qwen3-4B` by `-20.0 pp` (`35% -> 15%`, `9,554 J/correct`) on
      long-context / reasoning turns due to attention & DeepConf logprob corruption.
    - `Q8 KV` preserved reasoning cleanly (`90.0%` composed stack inside `15.02 GiB`) while
      delivering `~1.9x` (`1.88x`) KV RAM savings.
    """

    def __init__(
        self,
        *,
        long_context_threshold: int = LONG_CONTEXT_THRESHOLD_TOKENS,
        safe_fallback_bits: int | None = 8,
        emit_python_warning: bool = True,
    ) -> None:
        norm_fallback = _normalize_kv_bits(safe_fallback_bits)
        if norm_fallback == 4:
            raise ValueError("safe_fallback_bits cannot be 4; must be 8 (Q8 KV) or None (FP16)")
        self.long_context_threshold = int(long_context_threshold)
        self.safe_fallback_bits = norm_fallback
        self.emit_python_warning = bool(emit_python_warning)
        self.total_checks: int = 0
        self.clamped_count: int = 0
        self.warnings_emitted: list[str] = []

    def select_kv_precision_for_search(
        self,
        batch_size: int,
        is_reasoning_or_long_ctx: bool,
        requested_kv_bits: int | None,
        *,
        context_length: int = 0,
    ) -> KVPrecisionDecision:
        """Select safe KV quantization precision for search, clamping Q4 -> Q8/FP16 when unsafe."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        req = _normalize_kv_bits(requested_kv_bits)
        self.total_checks += 1

        long_or_reasoning = bool(is_reasoning_or_long_ctx) or (
            int(context_length) > self.long_context_threshold
        )

        if batch_size > 1 and long_or_reasoning and req == 4:
            self.clamped_count += 1
            target_label = f"Q{self.safe_fallback_bits} KV" if self.safe_fallback_bits else "FP16 KV"
            msg = (
                f"KVPrecisionGuard clamped requested Q4 KV -> {target_label} for batch_size={batch_size} "
                f"(is_reasoning_or_long_ctx={is_reasoning_or_long_ctx}, context_length={context_length}) "
                f"to prevent the empirical -20.0 pp Q4 KV x BoN-4 conflict."
            )
            self.warnings_emitted.append(msg)
            logger.warning(msg)
            if self.emit_python_warning:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return KVPrecisionDecision(
                effective_kv_bits=self.safe_fallback_bits,
                requested_kv_bits=req,
                clamped=True,
                reason="q4_kv_blocked_for_batched_reasoning_or_long_ctx",
                warning=msg,
                estimated_kv_compression_ratio=_kv_compression_ratio(self.safe_fallback_bits),
            )

        if req == 8:
            return KVPrecisionDecision(
                effective_kv_bits=8,
                requested_kv_bits=8,
                clamped=False,
                reason="q8_kv_preserved_safe",
                warning=None,
                estimated_kv_compression_ratio=KV_COMPRESSION_RATIO_Q8,
            )
        if req is None:
            return KVPrecisionDecision(
                effective_kv_bits=None,
                requested_kv_bits=None,
                clamped=False,
                reason="fp16_kv_preserved",
                warning=None,
                estimated_kv_compression_ratio=KV_COMPRESSION_RATIO_FP16,
            )
        return KVPrecisionDecision(
            effective_kv_bits=4,
            requested_kv_bits=4,
            clamped=False,
            reason="q4_kv_allowed_single_branch_or_short_non_reasoning",
            warning=None,
            estimated_kv_compression_ratio=KV_COMPRESSION_RATIO_Q4,
        )

    def telemetry(self) -> dict[str, Any]:
        return {
            "total_checks": self.total_checks,
            "clamped_count": self.clamped_count,
            "warnings_emitted": list(self.warnings_emitted),
            "safe_fallback_bits": self.safe_fallback_bits,
            "long_context_threshold": self.long_context_threshold,
        }


def select_kv_precision_for_search(
    batch_size: int,
    is_reasoning_or_long_ctx: bool,
    requested_kv_bits: int | None,
    *,
    context_length: int = 0,
    safe_fallback_bits: int | None = 8,
    emit_python_warning: bool = True,
) -> KVPrecisionDecision:
    """Stateless convenience entry point enforcing the `Q8 KV` batched-search safety rule."""
    guard = KVPrecisionGuard(
        safe_fallback_bits=safe_fallback_bits,
        emit_python_warning=emit_python_warning,
    )
    return guard.select_kv_precision_for_search(
        batch_size=batch_size,
        is_reasoning_or_long_ctx=is_reasoning_or_long_ctx,
        requested_kv_bits=requested_kv_bits,
        context_length=context_length,
    )


# ---------------------------------------------------------------------------
# NAX Joint (B_search, K_spec) Planner & Governor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NAXSearchPlan:
    """Scheduled Apple Silicon Metal 4 NAX joint search + speculative verification plan."""

    model_architecture: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"]
    batch_size_B: int
    spec_k: int
    row_budget_M: int
    nax_tile_rows: int = NAX_TILE_ROWS
    nax_tiles: int = 1
    nax_tile_utilization: float = 1.0
    uses_switch_glu_phase_transition: bool = False
    kv_bits: int | None = None
    kv_precision_clamped: bool = False
    kv_guard_warning: str | None = None
    throttled: bool = False
    throttle_reasons: tuple[str, ...] = ()
    expected_step_latency_regime: str = ""


def _resolve_power_pressure(
    *,
    power_state: PowerStateLike | Any | None = None,
    thermal_state: str | None = None,
    battery_pct: float | None = None,
    on_ac: bool | None = None,
    headroom_gib: float | None = None,
    low_battery_pct: float = DEFAULT_LOW_BATTERY_PCT,
    min_headroom_gib: float = DEFAULT_MIN_HEADROOM_GIB,
) -> tuple[str, float, bool, float, tuple[str, ...]]:
    therm = (
        thermal_state
        if thermal_state is not None
        else str(getattr(power_state, "thermal_state", "nominal"))
    ).strip().lower()
    raw_batt = (
        battery_pct
        if battery_pct is not None
        else getattr(power_state, "battery_pct", 100.0)
    )
    batt = 100.0 if raw_batt is None else float(raw_batt)
    ac = (
        bool(on_ac)
        if on_ac is not None
        else bool(getattr(power_state, "on_ac", getattr(power_state, "on_ac_power", True)))
    )
    headroom = (
        float(headroom_gib)
        if headroom_gib is not None
        else float(getattr(power_state, "headroom_gib", 24.0))
    )

    reasons: list[str] = []
    if (not ac) and batt < low_battery_pct:
        reasons.append(f"low_battery_off_ac:{batt:.1f}%")
    if therm in ("fair", "serious", "critical"):
        reasons.append(f"thermal_{therm}")
    if headroom < min_headroom_gib:
        reasons.append(f"low_headroom_gib:{headroom:.2f}")
    return therm, batt, ac, headroom, tuple(reasons)


class NAXJointSearchScheduler:
    """Schedules joint `(B_search, K_spec)` along the M5 Pro NAX & SwitchGLU roofline.

    Encodes our empirically measured M5 Pro NAX surface (`M = B_search * (K_spec + 1)`):
    - Dense / hybrid models (`Qwen3-4B`, `Muse-30B`, `Qwen3.5-2B`): enforces `M <= 16`
      (`(B=4, K=3)` optimal joint point, `B=1..8` near-free bandwidth amortization).
    - Sparse MoE (`Gemma-4-26B-A4B`, `128E top-8`): targets the MLX `SwitchGLU` sorted-GEMM
      phase transition at `M = 64` (`(B=4, K=15)` or `(B=8, K=7)` where step latency drops
      from `179.5 ms` at `M=32` to `106.1 ms` at `M=64`), avoiding the `M = 32` cliff.
    - Automatically clamps `B` and `K` downward under battery, thermal, or memory pressure
      and applies `KVPrecisionGuard` on every planned run.
    """

    def __init__(
        self,
        *,
        nax_tile_rows: int = NAX_TILE_ROWS,
        dense_row_budget: int = DENSE_OPTIMAL_ROW_BUDGET,
        dense_max_batch: int = DENSE_MAX_NEAR_FREE_BATCH,
        moe_target_row_budget: int = MOE_SWITCH_GLU_M64_SWEET_SPOT,
        avoid_moe_m32_cliff: bool = True,
        low_battery_pct: float = DEFAULT_LOW_BATTERY_PCT,
        min_headroom_gib: float = DEFAULT_MIN_HEADROOM_GIB,
        kv_guard: KVPrecisionGuard | None = None,
    ) -> None:
        self.nax_tile_rows = max(1, int(nax_tile_rows))
        self.dense_row_budget = max(1, int(dense_row_budget))
        self.dense_max_batch = max(1, int(dense_max_batch))
        self.moe_target_row_budget = max(16, int(moe_target_row_budget))
        self.avoid_moe_m32_cliff = bool(avoid_moe_m32_cliff)
        self.low_battery_pct = float(low_battery_pct)
        self.min_headroom_gib = float(min_headroom_gib)
        self.kv_guard = kv_guard or KVPrecisionGuard()

    def plan(
        self,
        *,
        architecture: Literal["dense", "moe", "hybrid_deltanet", "hybrid_conv"] = "dense",
        desired_B: int = 4,
        desired_K: int | None = None,
        enable_speculative: bool = True,
        num_experts: int = 0,
        is_reasoning_or_long_ctx: bool = False,
        context_length: int = 0,
        requested_kv_bits: int | None = None,
        power_state: PowerStateLike | Any | None = None,
        thermal_state: str | None = None,
        battery_pct: float | None = None,
        on_ac: bool | None = None,
        headroom_gib: float | None = None,
    ) -> NAXSearchPlan:
        """Compute optimal, power-safe `(B_search, K_spec, kv_bits)` plan for a turn."""
        if desired_B < 1:
            raise ValueError(f"desired_B must be >= 1, got {desired_B}")
        if desired_K is not None and desired_K < 0:
            raise ValueError(f"desired_K must be >= 0, got {desired_K}")

        is_sparse_moe = (architecture == "moe") and (num_experts == 0 or num_experts >= 32)
        therm, batt, ac, headroom, throttle_reasons = _resolve_power_pressure(
            power_state=power_state,
            thermal_state=thermal_state,
            battery_pct=battery_pct,
            on_ac=on_ac,
            headroom_gib=headroom_gib,
            low_battery_pct=self.low_battery_pct,
            min_headroom_gib=self.min_headroom_gib,
        )
        throttled = len(throttle_reasons) > 0

        # 1. Select base (B, K) from the empirical NAX / SwitchGLU surface
        if is_sparse_moe:
            if not enable_speculative:
                B = min(int(desired_B), 8)
                K = 0
            elif desired_K is None:
                # Target M = 64 SwitchGLU sorted-GEMM sweet spot: (B=4, K=15) or (B=8, K=7)
                if desired_B >= 8:
                    B = 8
                    K = (self.moe_target_row_budget // B) - 1  # 7 -> M=64
                elif desired_B >= 4:
                    B = 4
                    K = (self.moe_target_row_budget // B) - 1  # 15 -> M=64
                elif desired_B >= 2:
                    B = 2
                    K = 7  # M=16 single-tile safe for narrow search
                else:
                    B = 1
                    K = 7
            else:
                B = min(int(desired_B), 16)
                K = int(desired_K)
                M_raw = B * (K + 1)
                if M_raw > self.moe_target_row_budget:
                    # Clamp to M <= 64
                    if B > self.moe_target_row_budget:
                        B = self.moe_target_row_budget
                    K = max(0, (self.moe_target_row_budget // B) - 1)
                elif (
                    self.avoid_moe_m32_cliff
                    and not throttled
                    and K > 0
                    and M_raw == MOE_SWITCH_GLU_M32_CLIFF
                    and self.moe_target_row_budget % B == 0
                ):
                    # Promote M=32 (179.5 ms slow cliff) -> M=64 (106.1 ms sorted GEMM!)
                    K = (self.moe_target_row_budget // B) - 1
        else:
            # Dense / hybrid models: enforce M = B * (K + 1) <= 16
            B = min(int(desired_B), self.dense_max_batch)
            if not enable_speculative:
                K = 0
            elif desired_K is None:
                K = max(0, (self.dense_row_budget // B) - 1)
            else:
                K = int(desired_K)
                if B * (K + 1) > self.dense_row_budget:
                    K = max(0, (self.dense_row_budget // B) - 1)

        # 2. Automatic battery / thermal / unified-memory headroom governor clamping
        if throttled:
            severe = (
                therm == "critical"
                or ((not ac) and batt < 10.0)
                or (headroom < 4.0)
            )
            moderate = (
                therm == "serious"
                or ((not ac) and batt < self.low_battery_pct)
                or (headroom < self.min_headroom_gib)
            )
            if severe:
                B = 1
                K = min(K, 1) if enable_speculative else 0
            elif moderate:
                B = 1
                K = min(K, 3) if enable_speculative else 0
            else:
                # Fair thermal pressure: gentle tightening
                B = max(1, B // 2)
                K = min(K, 7) if enable_speculative else 0

        M = B * (K + 1)
        n_tiles = int(math.ceil(M / self.nax_tile_rows))
        tile_util = round(M / float(n_tiles * self.nax_tile_rows), 4)
        uses_phase_transition = bool(
            is_sparse_moe and not throttled and M == self.moe_target_row_budget
        )

        # 3. Apply KVPrecisionGuard on the final scheduled batch size B
        kv_dec = self.kv_guard.select_kv_precision_for_search(
            batch_size=B,
            is_reasoning_or_long_ctx=is_reasoning_or_long_ctx,
            requested_kv_bits=requested_kv_bits,
            context_length=context_length,
        )

        if throttled:
            regime = "throttled_low_power_or_headroom"
        elif uses_phase_transition:
            regime = "moe_switch_glu_sorted_gemm_m64"
        elif is_sparse_moe:
            regime = f"moe_m{M}"
        elif M <= self.dense_row_budget:
            regime = "dense_nax_single_tile_m16"
        else:
            regime = f"dense_m{M}"

        return NAXSearchPlan(
            model_architecture=architecture,
            batch_size_B=B,
            spec_k=K,
            row_budget_M=M,
            nax_tile_rows=self.nax_tile_rows,
            nax_tiles=n_tiles,
            nax_tile_utilization=tile_util,
            uses_switch_glu_phase_transition=uses_phase_transition,
            kv_bits=kv_dec.effective_kv_bits,
            kv_precision_clamped=kv_dec.clamped,
            kv_guard_warning=kv_dec.warning,
            throttled=throttled,
            throttle_reasons=throttle_reasons,
            expected_step_latency_regime=regime,
        )


# ---------------------------------------------------------------------------
# Gemma-4 SharedQuantizedKVStub & Cache Broadcast / Physical Batch Slicing
# ---------------------------------------------------------------------------


class SharedQuantizedKVStub:
    """Zero-memory pass-through cache stub for Gemma-4 trailing KV-shared layers (`previous_kvs`).

    Gemma-4 trailing KV-shared layers reuse already-quantized `(keys, values)` tuples from an
    earlier source layer `source_idx`, while MLX's `scaled_dot_product_attention` dispatches to
    `quantized_scaled_dot_product_attention` only when `hasattr(cache, 'bits')`. This stub
    exposes `bits` and `group_size` without allocating or mutating any KV buffers (`nbytes == 0`).
    """

    def __init__(
        self,
        source_idx: int,
        source_cache: Any,
        *,
        group_size: int = 64,
        bits: int = 8,
    ) -> None:
        if bits not in (4, 8):
            raise ValueError(f"SharedQuantizedKVStub bits must be 4 or 8, got {bits}")
        self.source_idx = int(source_idx)
        self.source_cache = source_cache
        self.group_size = int(group_size)
        self.bits = int(bits)

    @property
    def offset(self) -> int:
        return int(getattr(self.source_cache, "offset", 0))

    def rebind_source(self, new_source_cache: Any) -> SharedQuantizedKVStub:
        """Create a sibling stub bound to a newly broadcasted source cache."""
        return SharedQuantizedKVStub(
            source_idx=self.source_idx,
            source_cache=new_source_cache,
            group_size=self.group_size,
            bits=self.bits,
        )

    def update_and_fetch(self, keys: Any, values: Any) -> tuple[Any, Any]:
        return keys, values

    def make_mask(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.source_cache, "make_mask"):
            return self.source_cache.make_mask(*args, **kwargs)
        return None

    def size(self) -> int:
        return int(self.source_cache.size()) if hasattr(self.source_cache, "size") else 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        return int(n)

    def empty(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        return 0


def _discover_previous_kvs(model: Any) -> tuple[int, list[int] | None]:
    n_layers = len(model.layers) if hasattr(model, "layers") else 0
    for obj in (
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ):
        if obj is not None and hasattr(obj, "previous_kvs"):
            prev = [int(i) for i in obj.previous_kvs]
            return max(n_layers, len(prev)), prev
    return n_layers, None


def attach_shared_quantized_kv_stubs(
    cache_layers: list[Any],
    *,
    previous_kvs: Sequence[int] | None = None,
    num_layers: int | None = None,
    model: Any | None = None,
) -> list[Any]:
    """Attach zero-memory `SharedQuantizedKVStub` objects for Gemma-4 trailing KV-shared layers."""
    out = list(cache_layers)
    discovered_n, discovered_prev = _discover_previous_kvs(model) if model is not None else (0, None)
    prev = list(previous_kvs) if previous_kvs is not None else discovered_prev
    target_n = max(
        len(out),
        int(num_layers) if num_layers is not None else 0,
        discovered_n,
        len(prev) if prev is not None else 0,
    )

    if len(out) < target_n:
        out.extend([None] * (target_n - len(out)))

    if prev is None:
        return out

    for j in range(target_n):
        if out[j] is not None:
            continue
        if j < len(prev):
            src_idx = int(prev[j])
            if 0 <= src_idx < len(out) and src_idx != j:
                src_cache = out[src_idx]
                if src_cache is not None and hasattr(src_cache, "bits"):
                    out[j] = SharedQuantizedKVStub(
                        source_idx=src_idx,
                        source_cache=src_cache,
                        group_size=int(getattr(src_cache, "group_size", 64)),
                        bits=int(src_cache.bits),
                    )
    return out


def _is_mlx_array(arr: Any) -> bool:
    if "mlx.core" not in sys.modules:
        return False
    mx = sys.modules["mlx.core"]
    return isinstance(arr, mx.array)


def _repeat_batch_tensor(arr: Any, batch_size: int) -> Any:
    """Expand a `B=1` array along axis 0 to `batch_size` with independent writable memory."""
    if arr is None:
        return None
    if isinstance(arr, tuple):
        return tuple(_repeat_batch_tensor(x, batch_size) for x in arr)
    if isinstance(arr, list):
        return [_repeat_batch_tensor(x, batch_size) for x in arr]
    if isinstance(arr, np.ndarray):
        if arr.shape[0] == batch_size:
            return arr.copy()
        if arr.shape[0] != 1:
            raise ValueError(f"Expected B=1 array for broadcast, got shape {arr.shape}")
        return np.repeat(arr, batch_size, axis=0).copy()
    if _is_mlx_array(arr):
        mx = sys.modules["mlx.core"]
        if arr.shape[0] == batch_size:
            return mx.array(arr)
        if arr.shape[0] != 1:
            raise ValueError(f"Expected B=1 MLX array for broadcast, got shape {arr.shape}")
        if batch_size == 1:
            return mx.array(arr)
        return mx.contiguous(mx.broadcast_to(arr, (batch_size, *arr.shape[1:])))
    return copy.deepcopy(arr)


def _slice_batch_tensor(arr: Any, keep_indices: list[int]) -> Any:
    """Physically slice axis 0 of an MLX or NumPy tensor (or nested tuple) to `keep_indices`."""
    if arr is None:
        return None
    if isinstance(arr, tuple):
        return tuple(_slice_batch_tensor(x, keep_indices) for x in arr)
    if isinstance(arr, list):
        return [_slice_batch_tensor(x, keep_indices) for x in arr]
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(arr[keep_indices])
    if _is_mlx_array(arr):
        mx = sys.modules["mlx.core"]
        return arr[mx.array(keep_indices, dtype=mx.int32)]
    return arr


def broadcast_prompt_cache(prompt_cache: Sequence[Any], batch_size: int) -> list[Any]:
    """Expand a `B=1` prefilled prompt cache to `batch_size` without redundant prompt prefill."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    out: list[Any] = []
    for layer_cache in prompt_cache:
        if layer_cache is None:
            out.append(None)
        elif isinstance(layer_cache, SharedQuantizedKVStub):
            src = (
                out[layer_cache.source_idx]
                if 0 <= layer_cache.source_idx < len(out)
                else layer_cache.source_cache
            )
            out.append(layer_cache.rebind_source(src))
        elif hasattr(layer_cache, "broadcast_batch"):
            out.append(layer_cache.broadcast_batch(batch_size))
        elif hasattr(layer_cache, "caches") and isinstance(layer_cache.caches, (list, tuple)):
            sub_broadcast = broadcast_prompt_cache(layer_cache.caches, batch_size)
            out.append(type(layer_cache)(*sub_broadcast))
        else:
            cloned = copy.copy(layer_cache)
            if hasattr(cloned, "keys") and cloned.keys is not None:
                cloned.keys = _repeat_batch_tensor(cloned.keys, batch_size)
            if hasattr(cloned, "values") and cloned.values is not None:
                cloned.values = _repeat_batch_tensor(cloned.values, batch_size)
            if hasattr(cloned, "cache") and isinstance(cloned.cache, list):
                cloned.cache = [_repeat_batch_tensor(a, batch_size) for a in cloned.cache]
            if hasattr(cloned, "left_padding") and getattr(cloned, "left_padding", None) is not None:
                cloned.left_padding = _repeat_batch_tensor(cloned.left_padding, batch_size)
            if hasattr(cloned, "lengths") and getattr(cloned, "lengths", None) is not None:
                cloned.lengths = _repeat_batch_tensor(cloned.lengths, batch_size)
            if (
                hasattr(cloned, "offset")
                and (isinstance(cloned.offset, np.ndarray) or _is_mlx_array(cloned.offset))
            ):
                cloned.offset = _repeat_batch_tensor(cloned.offset, batch_size)
            out.append(cloned)
    return out


def slice_batched_cache(cache: list[Any], keep_local_indices: Sequence[int]) -> list[int]:
    """Physically slice axis 0 of every active cache layer down to `keep_local_indices`.

    Supports standard/rotating/quantized MLX caches, `SharedQuantizedKVStub`, NumPy caches,
    and custom duck-typed caches exposing `.slice_batch(...)` or `.filter(...)`.
    """
    kept = [int(i) for i in keep_local_indices]
    if not kept:
        raise ValueError("keep_local_indices cannot be empty")

    mx = sys.modules.get("mlx.core")
    mx_idx = mx.array(kept, dtype=mx.int32) if mx is not None else None

    for layer_cache in cache:
        if layer_cache is None or isinstance(layer_cache, SharedQuantizedKVStub):
            continue
        if hasattr(layer_cache, "slice_batch"):
            layer_cache.slice_batch(kept)
            continue
        if hasattr(layer_cache, "filter"):
            # MLX BatchKVCache / ArraysCache / CacheList expect mx.array; duck-typed caches accept list/np
            uses_mlx = (
                mx_idx is not None
                and (
                    _is_mlx_array(getattr(layer_cache, "keys", None))
                    or (
                        isinstance(getattr(layer_cache, "cache", None), list)
                        and any(_is_mlx_array(a) for a in layer_cache.cache)
                    )
                    or hasattr(layer_cache, "caches")
                )
            )
            layer_cache.filter(mx_idx if uses_mlx else kept)
            continue
        if hasattr(layer_cache, "keys") and layer_cache.keys is not None:
            layer_cache.keys = _slice_batch_tensor(layer_cache.keys, kept)
        if hasattr(layer_cache, "values") and layer_cache.values is not None:
            layer_cache.values = _slice_batch_tensor(layer_cache.values, kept)
        if hasattr(layer_cache, "cache") and isinstance(layer_cache.cache, list):
            layer_cache.cache = [_slice_batch_tensor(a, kept) for a in layer_cache.cache]
    return kept


# ---------------------------------------------------------------------------
# 512-Token Chunked Shared-Prefix Prefill (Prevents O(L^2) 4K-8K Attention Spikes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefillChunkStats:
    """Telemetry from `chunked_shared_prefix_prefill`."""

    prompt_tokens: int
    chunk_size: int
    n_chunks: int
    chunk_lengths: tuple[int, ...]
    max_chunk_len: int
    peak_attention_matrix_elems: int


def _flush_cache_state(prompt_cache: Sequence[Any], fallback_tensor: Any, eval_fn: Callable[[Any], None] | None) -> None:
    if eval_fn is not None:
        eval_fn(prompt_cache)
        return
    if _is_mlx_array(fallback_tensor):
        mx = sys.modules["mlx.core"]
        states = [
            c.state
            for c in prompt_cache
            if c is not None and hasattr(c, "state") and c.state is not None
        ]
        if states:
            mx.eval(states)
        else:
            mx.eval(fallback_tensor)


def chunked_shared_prefix_prefill(
    model: Any,
    prompt_tokens: Any,
    prompt_cache: list[Any],
    *,
    chunk_size: int = 512,
    keep_min_tail_tokens: int = 2,
    eval_fn: Callable[[Any], None] | None = None,
) -> tuple[Any, PrefillChunkStats]:
    """Run B=1 chunked prompt prefill in `chunk_size` (default 512) token windows.

    Prevents `O(L^2)` attention-score RAM spikes on 4K-8K prompts while producing bit-exact
    identical KV cache state and final logits as unchunked causal prefill. Preserves at least
    `keep_min_tail_tokens` (default 2) in the final chunk when `L >= keep_min_tail_tokens` so
    prefill-boundary hooks distinguish it from `L == 1` autoregressive decode.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    min_tail = max(1, int(keep_min_tail_tokens))

    if isinstance(prompt_tokens, (list, tuple)):
        if len(prompt_tokens) == 0:
            raise ValueError("prompt_tokens cannot be empty")
        arr: Any = np.asarray([list(prompt_tokens)], dtype=np.int32)
    elif isinstance(prompt_tokens, np.ndarray):
        arr = prompt_tokens[None, :] if prompt_tokens.ndim == 1 else prompt_tokens
    elif _is_mlx_array(prompt_tokens):
        arr = prompt_tokens[None, :] if prompt_tokens.ndim == 1 else prompt_tokens
    else:
        raise TypeError(f"Unsupported prompt_tokens type: {type(prompt_tokens).__name__}")

    seq_len = int(arr.shape[1])
    if seq_len == 0:
        raise ValueError("prompt_tokens cannot be empty")

    step = int(chunk_size)
    pos = 0
    chunk_lengths: list[int] = []
    peak_attn_elems = 0

    while seq_len - pos > step:
        chunk_end = min(pos + step, seq_len - min_tail) if seq_len >= min_tail else (pos + step)
        if chunk_end <= pos:
            break
        chunk = arr[:, pos:chunk_end]
        out = model(chunk, cache=prompt_cache)
        _flush_cache_state(prompt_cache, out, eval_fn)
        c_len = chunk_end - pos
        chunk_lengths.append(c_len)
        peak_attn_elems = max(peak_attn_elems, c_len * chunk_end)
        pos = chunk_end

    tail = arr[:, pos:]
    logits = model(tail, cache=prompt_cache)
    last_logits = logits[:, -1, :]
    if _is_mlx_array(last_logits):
        sys.modules["mlx.core"].eval(last_logits)
    elif eval_fn is not None:
        eval_fn(prompt_cache)

    tail_len = seq_len - pos
    chunk_lengths.append(tail_len)
    peak_attn_elems = max(peak_attn_elems, tail_len * seq_len)

    stats = PrefillChunkStats(
        prompt_tokens=seq_len,
        chunk_size=step,
        n_chunks=len(chunk_lengths),
        chunk_lengths=tuple(chunk_lengths),
        max_chunk_len=max(chunk_lengths),
        peak_attention_matrix_elems=peak_attn_elems,
    )
    return last_logits, stats


# ---------------------------------------------------------------------------
# Confidence-Pruned Batch Runner (Live DeepConf Slicing + Slot-0 Guarantee)
# ---------------------------------------------------------------------------


def _rolling_deepconf_score(token_logprobs: Sequence[float], window_size: int = 32) -> tuple[float, float]:
    """O(n) prefix-sum `(lowest_group_confidence, mean_logprob)` for live pruning."""
    n = len(token_logprobs)
    if n == 0:
        return -10.0, -10.0
    prefix = [0.0] * (n + 1)
    acc = 0.0
    for i, lp in enumerate(token_logprobs):
        acc += float(lp)
        prefix[i + 1] = acc
    mean_lp = acc / n
    w = max(1, min(int(window_size), n))
    lgc = min((prefix[i + w] - prefix[i]) / w for i in range(n - w + 1))
    return lgc, mean_lp


def _sample_step_numpy(
    logits_np: np.ndarray,
    *,
    active_indices: list[int],
    temperature: float,
    top_p: float,
    greedy_first: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy sampling + exact raw-distribution logprobs & Shannon entropies."""
    x = np.asarray(logits_np, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    probs = np.exp(log_probs)
    entropies = -np.sum(np.where(probs > 0.0, probs * log_probs, 0.0), axis=-1)
    greedy_ids = np.argmax(x, axis=-1).astype(np.int32)

    if temperature <= 0.0:
        next_tokens = greedy_ids.copy()
    else:
        next_tokens = np.empty(len(active_indices), dtype=np.int32)
        for row_i, orig_id in enumerate(active_indices):
            if greedy_first and orig_id == 0:
                next_tokens[row_i] = greedy_ids[row_i]
                continue
            scaled = x[row_i] / float(temperature)
            scaled -= np.max(scaled)
            p_row = np.exp(scaled)
            p_row /= np.sum(p_row)
            if 0.0 < top_p < 1.0:
                order = np.argsort(-p_row)
                sorted_p = p_row[order]
                cum = np.cumsum(sorted_p)
                keep = (cum - sorted_p) < float(top_p)
                keep[0] = True
                kept_ids = order[keep]
                kept_p = sorted_p[keep]
                kept_p /= np.sum(kept_p)
                next_tokens[row_i] = int(rng.choice(kept_ids, p=kept_p))
            else:
                next_tokens[row_i] = int(rng.choice(len(p_row), p=p_row))

    chosen_lp = log_probs[np.arange(len(active_indices)), next_tokens]
    return next_tokens, chosen_lp.astype(np.float64), entropies.astype(np.float64)


@dataclass
class PrunedBatchConfig:
    """Configuration for `ConfidencePrunedBatchRunner`."""

    batch_size: int = 4
    max_new_tokens: int = 256
    checkpoints: tuple[int, ...] = (64, 192)
    keep_fraction: float = 0.5
    min_active: int = 2
    keep_greedy_slot: bool = True
    greedy_first: bool = True
    window_size: int = 32
    temperature: float = 0.7
    top_p: float = 0.95
    prefill_chunk_size: int = 512
    eos_token_ids: tuple[int, ...] = ()
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not (0.0 < self.keep_fraction <= 1.0):
            raise ValueError(f"keep_fraction must be in (0, 1], got {self.keep_fraction}")
        if self.min_active < 1:
            raise ValueError(f"min_active must be >= 1, got {self.min_active}")


@dataclass
class PrunedBatchResult:
    """Outputs and physical-slicing savings telemetry from `ConfidencePrunedBatchRunner`."""

    tokens: list[list[int]]
    token_logprobs: list[list[float]]
    token_entropies: list[list[float]]
    finished: list[bool]
    pruned_at_step: list[int | None]
    survivor_indices: list[int]
    active_counts_by_step: list[int]
    selected_idx: int
    lowest_group_confidences: list[float]
    tokens_saved_estimate: int
    total_generated_tokens: int
    prefill_stats: PrefillChunkStats
    cache_batch_dim_final: int


class ConfidencePrunedBatchRunner:
    """Shared-prefix batched decode runner with live mid-stream DeepConf KV slicing.

    Always-Keep-Greedy-Slot-0 Safety Guarantee:
    When `keep_greedy_slot=True`, slot `0` (the deterministic greedy trajectory) is never
    evicted during mid-stream pruning checkpoints, preventing catastrophic regressions when
    early reasoning tokens have lower log-probabilities than superficial sampled branches.
    """

    def __init__(self, config: PrunedBatchConfig | None = None) -> None:
        self.config = config or PrunedBatchConfig()

    def select_survivors(
        self,
        step: int,
        active_indices: Sequence[int],
        token_logprobs_by_orig: Sequence[Sequence[float]],
    ) -> list[int]:
        """Choose surviving branch IDs at a pruning checkpoint, enforcing the slot-0 safety guarantee."""
        cfg = self.config
        active = list(active_indices)
        if step not in set(cfg.checkpoints) or len(active) <= cfg.min_active:
            return active

        scored: list[tuple[float, float, int]] = []
        for oid in active:
            lgc, mlp = _rolling_deepconf_score(token_logprobs_by_orig[oid], window_size=cfg.window_size)
            scored.append((lgc, mlp, oid))

        n_keep = max(cfg.min_active, int(math.ceil(len(active) * cfg.keep_fraction)))
        n_keep = min(n_keep, len(active))
        scored.sort(key=lambda t: (t[0], t[1], -t[2]), reverse=True)
        chosen = [t[2] for t in scored[:n_keep]]

        # Always-keep-greedy-slot-0 safety guarantee
        if cfg.keep_greedy_slot and 0 in active and 0 not in chosen:
            chosen[-1] = 0

        chosen_set = set(chosen)
        return [oid for oid in active if oid in chosen_set]

    def run(
        self,
        model: Any,
        prompt_tokens: Sequence[int] | np.ndarray | Any,
        cache_factory: Callable[[], list[Any]],
        *,
        eval_fn: Callable[[Any], None] | None = None,
    ) -> PrunedBatchResult:
        """Prefill prompt once (512-tok chunks), broadcast KV to B, and decode with live pruning."""
        cfg = self.config
        B = cfg.batch_size
        stops = set(int(t) for t in cfg.eos_token_ids)

        # 1. Single B=1 chunked shared-prefix prefill
        base_cache = cache_factory()
        first_logits_b1, prefill_stats = chunked_shared_prefix_prefill(
            model,
            prompt_tokens,
            base_cache,
            chunk_size=cfg.prefill_chunk_size,
            eval_fn=eval_fn,
        )
        batched_cache = broadcast_prompt_cache(base_cache, B)

        uses_mlx = _is_mlx_array(first_logits_b1)
        first_logits_np = (
            np.asarray(first_logits_b1.astype(sys.modules["mlx.core"].float32))
            if uses_mlx
            else np.asarray(first_logits_b1, dtype=np.float64)
        )
        logits_step_np = np.repeat(first_logits_np, B, axis=0)

        tokens: list[list[int]] = [[] for _ in range(B)]
        token_logprobs: list[list[float]] = [[] for _ in range(B)]
        token_entropies: list[list[float]] = [[] for _ in range(B)]
        finished: list[bool] = [False for _ in range(B)]
        pruned_at_step: list[int | None] = [None for _ in range(B)]
        active_indices: list[int] = list(range(B))
        active_counts_by_step: list[int] = []
        rng = np.random.default_rng(cfg.seed)

        for step in range(cfg.max_new_tokens):
            active_counts_by_step.append(len(active_indices))
            next_toks_np, chosen_lp, entropies = _sample_step_numpy(
                logits_step_np,
                active_indices=active_indices,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                greedy_first=cfg.greedy_first,
                rng=rng,
            )

            newly_finished_locals: set[int] = set()
            for local_i, orig_id in enumerate(active_indices):
                tid = int(next_toks_np[local_i])
                tokens[orig_id].append(tid)
                token_logprobs[orig_id].append(float(chosen_lp[local_i]))
                token_entropies[orig_id].append(float(entropies[local_i]))
                if tid in stops:
                    finished[orig_id] = True
                    newly_finished_locals.add(local_i)

            if step + 1 >= cfg.max_new_tokens:
                break

            # Physically drop naturally finished branches from active batch & KV cache
            keep_locals = [i for i in range(len(active_indices)) if i not in newly_finished_locals]
            if not keep_locals:
                break
            if len(keep_locals) < len(active_indices):
                slice_batched_cache(batched_cache, keep_locals)
                next_toks_np = next_toks_np[keep_locals]
                active_indices = [active_indices[i] for i in keep_locals]

            # Mid-stream DeepConf pruning checkpoint with physical KV cache batch slicing
            if len(active_indices) > 1:
                survivors = self.select_survivors(step, active_indices, token_logprobs)
                if len(survivors) < len(active_indices):
                    surv_set = set(survivors)
                    for oid in active_indices:
                        if oid not in surv_set:
                            pruned_at_step[oid] = step
                    prune_locals = [active_indices.index(oid) for oid in survivors]
                    slice_batched_cache(batched_cache, prune_locals)
                    next_toks_np = next_toks_np[prune_locals]
                    active_indices = survivors

            # Step forward ONLY on surviving active branches
            if uses_mlx:
                mx = sys.modules["mlx.core"]
                step_in: Any = mx.array(next_toks_np[:, None], dtype=mx.int32)
                step_out = model(step_in, cache=batched_cache)
                last_step = step_out[:, -1, :]
                mx.eval(last_step)
                logits_step_np = np.asarray(last_step.astype(mx.float32))
            else:
                step_out = model(next_toks_np[:, None], cache=batched_cache)
                logits_step_np = np.asarray(step_out[:, -1, :], dtype=np.float64)

        survivor_indices = [i for i, p in enumerate(pruned_at_step) if p is None]
        if not survivor_indices:
            survivor_indices = list(range(B))

        lgcs = [
            round(_rolling_deepconf_score(token_logprobs[i], window_size=cfg.window_size)[0], 6)
            for i in range(B)
        ]
        selected_idx = max(survivor_indices, key=lambda i: (lgcs[i], -i))
        total_gen = sum(len(t) for t in tokens)
        max_len = max((len(t) for t in tokens), default=0)
        tokens_saved = max(0, max_len * B - total_gen)

        # Inspect final physical batch dimension on the first non-None cache layer
        final_b_dim = len(active_indices)
        for layer_cache in batched_cache:
            if layer_cache is None or isinstance(layer_cache, SharedQuantizedKVStub):
                continue
            k = getattr(layer_cache, "keys", None)
            if k is not None:
                sample_k = k[0] if isinstance(k, tuple) else k
                if hasattr(sample_k, "shape"):
                    final_b_dim = int(sample_k.shape[0])
                    break

        return PrunedBatchResult(
            tokens=tokens,
            token_logprobs=token_logprobs,
            token_entropies=token_entropies,
            finished=finished,
            pruned_at_step=pruned_at_step,
            survivor_indices=survivor_indices,
            active_counts_by_step=active_counts_by_step,
            selected_idx=selected_idx,
            lowest_group_confidences=lgcs,
            tokens_saved_estimate=tokens_saved,
            total_generated_tokens=total_gen,
            prefill_stats=prefill_stats,
            cache_batch_dim_final=final_b_dim,
        )


# ---------------------------------------------------------------------------
# Monte Carlo Bayesian Dirichlet Stopping Monitor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirichletStopDecision:
    """Decision returned by `DirichletStoppingMonitor`."""

    should_stop: bool
    reason: str  # dirichlet_consensus_reached | max_samples_reached | sampling_more | no_samples
    p_leader_wins: float
    leader: str | None = None
    leader_count: float = 0.0
    runner_up: str | None = None
    n_samples: int = 0
    counts: dict[str, float] = field(default_factory=dict)


class DirichletStoppingMonitor:
    """Monte Carlo Bayesian Dirichlet consensus stopper for parallel/sequential sampling.

    Models answer counts with a symmetric Dirichlet prior `alpha_0` (plus `unseen_buckets`
    unobserved hypotheses) and computes posterior `P(leader > runner-up)` via scale-invariant
    Gamma draws. Halts sampling as soon as `P(leader > runner-up) >= confidence_threshold`
    (with `n_samples >= min_samples`) or `n_samples >= max_samples`.
    """

    def __init__(
        self,
        *,
        alpha_0: float = 0.5,
        confidence_threshold: float = 0.90,
        n_mc_draws: int = 4000,
        min_samples: int = 2,
        max_samples: int = 16,
        unseen_buckets: int = 1,
        seed: int = 42,
    ) -> None:
        if alpha_0 <= 0.0:
            raise ValueError(f"alpha_0 must be positive, got {alpha_0}")
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be in (0, 1], got {confidence_threshold}"
            )
        self.alpha_0 = float(alpha_0)
        self.confidence_threshold = float(confidence_threshold)
        self.n_mc_draws = max(200, int(n_mc_draws))
        self.min_samples = max(1, int(min_samples))
        self.max_samples = max(self.min_samples, int(max_samples))
        self.unseen_buckets = max(0, int(unseen_buckets))
        self.seed = int(seed)
        self._counts: dict[str, float] = {}
        self._n_samples: int = 0

    def reset(self) -> None:
        self._counts.clear()
        self._n_samples = 0

    @property
    def n_samples(self) -> int:
        return self._n_samples

    def update(self, answer: str, weight: float = 1.0) -> DirichletStopDecision:
        """Observe one canonical sample and evaluate consensus stopping."""
        key = str(answer)
        self._counts[key] = self._counts.get(key, 0.0) + max(0.0, float(weight))
        self._n_samples += 1
        return self.evaluate_counts(self._counts, n_samples=self._n_samples)

    def update_batch(
        self,
        answers: Sequence[str],
        weights: Sequence[float] | None = None,
    ) -> DirichletStopDecision:
        """Observe a batch of canonical answers (optionally DeepConf-weighted) and evaluate."""
        if weights is not None and len(weights) != len(answers):
            raise ValueError("weights and answers must have matching lengths")
        if weights is None:
            for ans in answers:
                key = str(ans)
                self._counts[key] = self._counts.get(key, 0.0) + 1.0
        else:
            w_sum = sum(max(0.0, float(w)) for w in weights)
            scale = (len(answers) / w_sum) if w_sum > 0.0 else 1.0
            for ans, w in zip(answers, weights, strict=True):
                key = str(ans)
                self._counts[key] = self._counts.get(key, 0.0) + max(0.0, float(w)) * scale
        self._n_samples += len(answers)
        return self.evaluate_counts(self._counts, n_samples=self._n_samples)

    def evaluate_samples(
        self,
        answers: Sequence[str],
        weights: Sequence[float] | None = None,
    ) -> DirichletStopDecision:
        """Stateless evaluation over a sequence of canonical answers and optional weights."""
        counts: dict[str, float] = {}
        if weights is None:
            for a in answers:
                key = str(a)
                counts[key] = counts.get(key, 0.0) + 1.0
        else:
            if len(weights) != len(answers):
                raise ValueError("weights and answers must have matching lengths")
            w_sum = sum(max(0.0, float(w)) for w in weights)
            scale = (len(answers) / w_sum) if w_sum > 0.0 else 1.0
            for a, w in zip(answers, weights, strict=True):
                key = str(a)
                counts[key] = counts.get(key, 0.0) + max(0.0, float(w)) * scale
        return self.evaluate_counts(counts, n_samples=len(answers))

    def evaluate_counts(
        self,
        counts: Mapping[str, float],
        *,
        n_samples: int | None = None,
    ) -> DirichletStopDecision:
        """Compute posterior `P(leader > runner-up)` via Monte Carlo Dirichlet draws."""
        total_n = int(n_samples) if n_samples is not None else int(round(sum(counts.values())))
        if not counts or total_n <= 0:
            return DirichletStopDecision(
                should_stop=False,
                reason="no_samples",
                p_leader_wins=0.0,
                n_samples=0,
            )

        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        leader_ans, leader_cnt = ordered[0]
        runner_up_ans = ordered[1][0] if len(ordered) > 1 else None

        alphas = [float(c) + self.alpha_0 for _, c in ordered]
        for _ in range(self.unseen_buckets):
            alphas.append(self.alpha_0)
        if len(alphas) < 2:
            alphas.append(self.alpha_0)

        rng = np.random.default_rng(self.seed + total_n)
        alpha_arr = np.asarray(alphas, dtype=np.float64)
        gammas = rng.gamma(shape=alpha_arr, scale=1.0, size=(self.n_mc_draws, len(alphas)))
        leader_draws = gammas[:, 0]
        runner_up_draws = np.max(gammas[:, 1:], axis=1)
        p_leader_wins = float(np.mean(leader_draws > runner_up_draws))

        rounded_counts = {k: round(float(v), 4) for k, v in ordered}

        if total_n >= self.max_samples:
            return DirichletStopDecision(
                should_stop=True,
                reason="max_samples_reached",
                p_leader_wins=round(p_leader_wins, 4),
                leader=leader_ans,
                leader_count=round(float(leader_cnt), 4),
                runner_up=runner_up_ans,
                n_samples=total_n,
                counts=rounded_counts,
            )

        if total_n >= self.min_samples and p_leader_wins >= self.confidence_threshold:
            return DirichletStopDecision(
                should_stop=True,
                reason="dirichlet_consensus_reached",
                p_leader_wins=round(p_leader_wins, 4),
                leader=leader_ans,
                leader_count=round(float(leader_cnt), 4),
                runner_up=runner_up_ans,
                n_samples=total_n,
                counts=rounded_counts,
            )

        return DirichletStopDecision(
            should_stop=False,
            reason="sampling_more",
            p_leader_wins=round(p_leader_wins, 4),
            leader=leader_ans,
            leader_count=round(float(leader_cnt), 4),
            runner_up=runner_up_ans,
            n_samples=total_n,
            counts=rounded_counts,
        )


__all__ = [
    "ConfidencePrunedBatchRunner",
    "DENSE_MAX_NEAR_FREE_BATCH",
    "DENSE_OPTIMAL_ROW_BUDGET",
    "DirichletStopDecision",
    "DirichletStoppingMonitor",
    "KV_COMPRESSION_RATIO_FP16",
    "KV_COMPRESSION_RATIO_Q4",
    "KV_COMPRESSION_RATIO_Q8",
    "KVPrecisionDecision",
    "KVPrecisionGuard",
    "LONG_CONTEXT_THRESHOLD_TOKENS",
    "MOE_SWITCH_GLU_M32_CLIFF",
    "MOE_SWITCH_GLU_M32_LATENCY_MS",
    "MOE_SWITCH_GLU_M64_LATENCY_MS",
    "MOE_SWITCH_GLU_M64_SWEET_SPOT",
    "NAXJointSearchScheduler",
    "NAXSearchPlan",
    "NAX_TILE_ROWS",
    "PowerStateLike",
    "PrefillChunkStats",
    "PrunedBatchConfig",
    "PrunedBatchResult",
    "SharedQuantizedKVStub",
    "attach_shared_quantized_kv_stubs",
    "broadcast_prompt_cache",
    "chunked_shared_prefix_prefill",
    "select_kv_precision_for_search",
    "slice_batched_cache",
]
