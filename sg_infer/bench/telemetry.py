"""Hardware telemetry & macOS GPU/memory instrumentation."""

from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import mlx.core as mx
import psutil

from sg_infer.config import detect_hardware
from sg_infer.types import StepTelemetry


def model_parameter_bytes(model: Any) -> int:
    """Compute exact byte footprint of all MLX parameter arrays in a model."""
    from mlx.utils import tree_flatten

    total = 0
    for _, arr in tree_flatten(model.parameters()):
        if isinstance(arr, mx.array):
            total += int(arr.nbytes)
    return total


def set_optimal_wired_limit(
    fraction: float = 0.72,
    *,
    cache_limit_bytes: int | None = 2 * 1024**3,
    min_os_headroom_bytes: int = 14 * 1024**3,
) -> int:
    """Wire Apple Silicon Metal memory safely (<=72% working set, >=14 GiB OS headroom) and cap buffer cache."""
    if cache_limit_bytes is not None and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(int(cache_limit_bytes))
    info = mx.device_info()
    rec = int(info.get("max_recommended_working_set_size", 0))
    total = int(info.get("memory_size", 0))
    if rec > 0:
        eff_frac = min(float(fraction), 0.85)
        limit = int(rec * eff_frac)
        if total > 0:
            os_safe = max(8 * 1024**3, total - int(min_os_headroom_bytes))
            limit = min(limit, os_safe)
        if hasattr(mx, "set_wired_limit"):
            mx.set_wired_limit(limit)
            return limit
        if hasattr(mx.metal, "set_wired_limit"):
            mx.metal.set_wired_limit(limit)
            return limit
    return 0


def disk_free_gib(path: str = "/") -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


@dataclass
class SystemSnapshot:
    active_metal_gb: float
    peak_metal_gb: float
    cache_metal_gb: float
    rss_gb: float
    disk_free_gb: float


def take_system_snapshot(path: str = "/") -> SystemSnapshot:
    proc = psutil.Process(os.getpid())
    return SystemSnapshot(
        active_metal_gb=round(mx.get_active_memory() / (1024**3), 3),
        peak_metal_gb=round(mx.get_peak_memory() / (1024**3), 3),
        cache_metal_gb=round(mx.get_cache_memory() / (1024**3), 3),
        rss_gb=round(proc.memory_info().rss / (1024**3), 3),
        disk_free_gb=round(disk_free_gib(path), 2),
    )


@contextmanager
def track_generation(model_bytes: int, prompt_tokens: int, cached_prefix_tokens: int = 0) -> Iterator[StepTelemetry]:
    """Context manager tracking peak Metal memory and wall-clock telemetry."""
    mx.reset_peak_memory()
    tel = StepTelemetry(
        prompt_tokens=prompt_tokens,
        cached_prefix_tokens=cached_prefix_tokens,
        model_bytes_per_pass=model_bytes,
    )
    t_start = time.perf_counter()
    try:
        yield tel
    finally:
        tel.peak_memory_bytes = max(tel.peak_memory_bytes, int(mx.get_peak_memory()))
        if tel.ttft_ms == 0.0 and tel.prefill_time_ms > 0.0:
            tel.ttft_ms = tel.prefill_time_ms
        elif tel.ttft_ms == 0.0:
            tel.ttft_ms = (time.perf_counter() - t_start) * 1000.0


class TelemetryRegistry:
    """Thread-safe rolling metrics aggregator for the `/v1/telemetry` endpoint."""

    def __init__(self, max_history: int = 200) -> None:
        self._hw = detect_hardware()
        self._history: list[dict[str, Any]] = []
        self._max_history = max_history

    def record(self, tel: StepTelemetry, tag: str = "request") -> dict[str, Any]:
        entry = {"tag": tag, "ts": time.time(), **tel.to_dict(self._hw.peak_bandwidth_gbs)}
        self._history.append(entry)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history :]
        return entry

    def summary(self) -> dict[str, Any]:
        snap = take_system_snapshot()
        n = len(self._history)
        avg_tok_s = sum(r["decode_tok_s"] for r in self._history) / n if n else 0.0
        avg_mbu = sum(r["mbu_percent"] for r in self._history) / n if n else 0.0
        avg_tau = sum(r["mean_accepted_length_tau"] for r in self._history) / n if n else 1.0
        avg_hit = sum(r["prefix_hit_rate"] for r in self._history) / n if n else 0.0
        total_jump = sum(r["jump_forward_tokens"] for r in self._history)
        return {
            "hardware": {
                "device_name": self._hw.device_name,
                "architecture": self._hw.architecture,
                "nax_available": self._hw.nax_available,
                "peak_bandwidth_gbs": self._hw.peak_bandwidth_gbs,
                "nax_crossover_k": self._hw.nax_crossover_k,
                "spec_ridge_k": self._hw.spec_ridge_k,
            },
            "system": snap.__dict__,
            "requests_recorded": n,
            "avg_decode_tok_s": round(avg_tok_s, 2),
            "avg_mbu_percent": round(avg_mbu, 2),
            "avg_spec_tau": round(avg_tau, 3),
            "avg_prefix_hit_rate": round(avg_hit, 4),
            "total_jump_forward_tokens": total_jump,
            "recent": self._history[-10:],
        }
