"""Experimental Breakthrough: Heterogeneous ANE + GPU Micro-Drafter (``ANEMicroDrafter``).

Design constraints grounded in Apple Neural Engine (Orion) architecture:
1. **Strict 32 MiB on-chip SRAM budget:** ``MAX_ANE_SRAM_BYTES = 28 * 1024 * 1024`` (28 MiB cap,
   leaving 4 MiB runtime/compiler headroom inside the 32 MiB ANE SRAM so weights + static
   activations remain 100% SRAM-resident without spilling to unified DRAM).
2. **Static tensor shapes:** Every ANE/CoreML invocation takes fixed shape
   ``(1, static_context_len)`` and emits fixed ``(1, draft_k, vocab_shortlist)``.
3. **Heterogeneous physical overlap:** Draft generation executes asynchronously on a dedicated
   worker thread via CoreML ``ComputeUnit.CPU_AND_NE`` (when ``coremltools`` is installed) or
   a zero-GPU-contention NumPy / MLX CPU-stream fallback so drafting physically overlaps with
   Metal GPU target verification!
"""

from __future__ import annotations

import importlib.util
import platform
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from sg_infer.types import DraftProposal

# Orion documented Apple Neural Engine on-chip SRAM capacity and enforced resident cap
ANE_TOTAL_SRAM_BYTES: int = 32 * 1024 * 1024
MAX_ANE_SRAM_BYTES: int = 28 * 1024 * 1024


class ANESRAMBudgetError(ValueError):
    """Raised when a micro-drafter configuration exceeds the ANE on-chip SRAM budget."""


@dataclass(frozen=True)
class ANEProbeResult:
    """Result of probing macOS Apple Silicon Neural Engine & CoreML runtime availability."""

    apple_silicon: bool
    device_name: str
    architecture: str
    coremltools_available: bool
    coremltools_version: str | None
    ane_runtime_available: bool
    active_backend: str  # "coreml_ane" | "mlx_cpu" | "numpy"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "apple_silicon": self.apple_silicon,
            "device_name": self.device_name,
            "architecture": self.architecture,
            "coremltools_available": self.coremltools_available,
            "coremltools_version": self.coremltools_version,
            "ane_runtime_available": self.ane_runtime_available,
            "active_backend": self.active_backend,
            "reason": self.reason,
        }


def probe_ane_availability() -> ANEProbeResult:
    """Probe macOS Apple Silicon + ``coremltools`` / Apple Neural Engine runtime status."""
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    info = mx.device_info()
    device_name = str(info.get("device_name", "unknown"))
    arch = str(info.get("architecture", "unknown"))

    spec = importlib.util.find_spec("coremltools")
    if spec is None:
        return ANEProbeResult(
            apple_silicon=is_apple_silicon,
            device_name=device_name,
            architecture=arch,
            coremltools_available=False,
            coremltools_version=None,
            ane_runtime_available=False,
            active_backend="numpy",
            reason="coremltools not installed; using zero-GPU-contention NumPy/MLX fallback",
        )

    try:
        import coremltools as ct  # type: ignore[import-not-found]

        version = getattr(ct, "__version__", "unknown")
        has_ne = hasattr(ct, "ComputeUnit") and hasattr(ct.ComputeUnit, "CPU_AND_NE")
        ane_ok = bool(is_apple_silicon and has_ne)
        return ANEProbeResult(
            apple_silicon=is_apple_silicon,
            device_name=device_name,
            architecture=arch,
            coremltools_available=True,
            coremltools_version=str(version),
            ane_runtime_available=ane_ok,
            active_backend="coreml_ane" if ane_ok else "numpy",
            reason="CoreML ComputeUnit.CPU_AND_NE available"
            if ane_ok
            else "Non-Apple-Silicon host or ComputeUnit.CPU_AND_NE unavailable",
        )
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        return ANEProbeResult(
            apple_silicon=is_apple_silicon,
            device_name=device_name,
            architecture=arch,
            coremltools_available=False,
            coremltools_version=None,
            ane_runtime_available=False,
            active_backend="numpy",
            reason=f"coremltools import failed ({type(exc).__name__}: {exc}); using fallback",
        )


@dataclass(frozen=True)
class ANEMicroDrafterConfig:
    """Static-shape configuration for the <16 MiB FP16 ANE 2-layer MLP + n-gram micro-drafter."""

    hidden_dim: int = 256
    vocab_shortlist: int = 4096
    static_context_len: int = 16
    draft_k: int = 4
    dtype_bytes: int = 2  # FP16
    max_sram_bytes: int = MAX_ANE_SRAM_BYTES
    ngram_order: int = 4
    ngram_blend: float = 0.70
    seed: int = 42

    def weight_bytes(self) -> int:
        h = self.hidden_dim
        v = self.vocab_shortlist
        c = self.static_context_len
        k = self.draft_k
        b = self.dtype_bytes
        # embed (V, H) + W1 (C*H, H) + b1 (H) + W2 (H, H) + b2 (H) + heads (K, H, V)
        params = (v * h) + (c * h * h) + h + (h * h) + h + (k * h * v)
        return params * b

    def activation_bytes(self) -> int:
        h = self.hidden_dim
        v = self.vocab_shortlist
        c = self.static_context_len
        k = self.draft_k
        b = self.dtype_bytes
        # Static batch=1 tensors: embedded (1, C, H) + h1 (1, H) + h2 (1, H) + logits (1, K, V)
        acts = (c * h) + h + h + (k * v)
        return acts * b

    def total_sram_bytes(self) -> int:
        return self.weight_bytes() + self.activation_bytes()


@dataclass
class DraftHandle:
    """Handle to an in-flight asynchronous ANE/CPU micro-draft computation."""

    request_seq: int
    future: Future[DraftProposal]
    submitted_at: float
    static_shape: tuple[int, int]


class ANEMicroDrafter:
    """Compact (<16 MiB FP16) static-shape n-gram + 2-layer MLP micro-drafter for ANE/GPU overlap."""

    def __init__(
        self,
        config: ANEMicroDrafterConfig | None = None,
        *,
        hidden_dim: int | None = None,
        vocab_shortlist: int | None = None,
        static_context_len: int | None = None,
        draft_k: int | None = None,
        max_sram_bytes: int | None = None,
        backend: str = "auto",  # "auto" | "coreml_ane" | "mlx" | "numpy"
        compile_coreml: bool = False,
    ) -> None:
        base = config or ANEMicroDrafterConfig()
        self.config = ANEMicroDrafterConfig(
            hidden_dim=hidden_dim if hidden_dim is not None else base.hidden_dim,
            vocab_shortlist=vocab_shortlist if vocab_shortlist is not None else base.vocab_shortlist,
            static_context_len=(
                static_context_len if static_context_len is not None else base.static_context_len
            ),
            draft_k=draft_k if draft_k is not None else base.draft_k,
            dtype_bytes=base.dtype_bytes,
            max_sram_bytes=max_sram_bytes if max_sram_bytes is not None else base.max_sram_bytes,
            ngram_order=base.ngram_order,
            ngram_blend=base.ngram_blend,
            seed=base.seed,
        )

        # Enforce Orion 32 MiB ANE SRAM ceiling (28 MiB resident cap)
        total_sram = self.config.total_sram_bytes()
        if total_sram > self.config.max_sram_bytes:
            raise ANESRAMBudgetError(
                f"ANEMicroDrafter SRAM footprint {total_sram / (1024**2):.2f} MiB exceeds "
                f"ANE SRAM budget {self.config.max_sram_bytes / (1024**2):.2f} MiB "
                f"(hidden={self.config.hidden_dim}, vocab_shortlist={self.config.vocab_shortlist}, "
                f"context={self.config.static_context_len}, draft_k={self.config.draft_k})"
            )

        self.probe = probe_ane_availability()
        if backend == "auto":
            self.active_backend = (
                "coreml_ane"
                if (compile_coreml and self.probe.ane_runtime_available)
                else "numpy"
            )
        else:
            if backend not in ("coreml_ane", "mlx", "numpy"):
                raise ValueError(f"Unsupported ANEMicroDrafter backend: {backend!r}")
            self.active_backend = backend

        # Initialize deterministic compact FP16 weights
        rng = np.random.default_rng(self.config.seed)
        h = self.config.hidden_dim
        v = self.config.vocab_shortlist
        c = self.config.static_context_len
        k = self.config.draft_k

        scale_in = np.float32(1.0 / np.sqrt(c * h))
        scale_h = np.float32(1.0 / np.sqrt(h))
        self._embed = (rng.standard_normal((v, h)) * 0.05).astype(np.float16)
        self._w1 = (rng.standard_normal((c * h, h)) * scale_in).astype(np.float16)
        self._b1 = np.zeros((h,), dtype=np.float16)
        self._w2 = (rng.standard_normal((h, h)) * scale_h).astype(np.float16)
        self._b2 = np.zeros((h,), dtype=np.float16)
        self._heads = (rng.standard_normal((k, h, v)) * scale_h).astype(np.float16)

        # Lazily materialized MLX CPU tensors when backend == "mlx"
        self._mlx_weights: dict[str, mx.array] | None = None
        if self.active_backend == "mlx":
            self._init_mlx_weights()

        # Optional CoreML MLProgram handle
        self._coreml_model: Any | None = None
        if self.active_backend == "coreml_ane":
            if self.probe.ane_runtime_available:
                self._coreml_model = self.export_coreml_mlprogram()
            else:
                self.active_backend = "numpy"

        # Online session n-gram transition table + shortlist remapping
        self._ngram_lock = threading.RLock()
        self._ngrams: dict[tuple[int, ...], dict[int, int]] = {}
        self._tok_to_short: dict[int, int] = {}
        self._short_to_tok: list[int] = list(range(v))
        self._next_short_slot = 0

        # Dedicated single-worker executor for overlapping draft generation with GPU verify
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sg-ane-drafter")
        self._state_lock = threading.RLock()
        self._latest_handle: DraftHandle | None = None
        self._seq = 0

        # Telemetry
        self._submissions = 0
        self._collections = 0
        self._timeouts = 0
        self._total_draft_ms = 0.0

    def _init_mlx_weights(self) -> None:
        with mx.stream(mx.cpu):
            self._mlx_weights = {
                "embed": mx.array(self._embed),
                "w1": mx.array(self._w1),
                "b1": mx.array(self._b1),
                "w2": mx.array(self._w2),
                "b2": mx.array(self._b2),
                "heads": mx.array(self._heads),
            }
            mx.eval(*self._mlx_weights.values())

    @property
    def sram_footprint_bytes(self) -> int:
        return self.config.total_sram_bytes()

    @property
    def weight_bytes(self) -> int:
        return self.config.weight_bytes()

    @property
    def static_input_shape(self) -> tuple[int, int]:
        return (1, self.config.static_context_len)

    def _map_token_to_shortlist(self, token_id: int) -> int:
        tok = int(token_id)
        if 0 <= tok < self.config.vocab_shortlist and tok not in self._tok_to_short:
            return tok
        existing = self._tok_to_short.get(tok)
        if existing is not None:
            return existing
        slot = self._next_short_slot % self.config.vocab_shortlist
        self._next_short_slot += 1
        self._tok_to_short[tok] = slot
        self._short_to_tok[slot] = tok
        return slot

    def observe(self, tokens: Sequence[int]) -> None:
        """Update online n-gram statistics and shortlist mappings from observed context tokens."""
        seq = [int(t) for t in tokens]
        if not seq:
            return
        max_order = max(1, self.config.ngram_order)
        with self._ngram_lock:
            for tok in seq:
                self._map_token_to_shortlist(tok)
            for idx in range(1, len(seq)):
                nxt = seq[idx]
                for order in range(1, min(max_order, idx) + 1):
                    ctx = tuple(seq[idx - order : idx])
                    counts = self._ngrams.setdefault(ctx, {})
                    counts[nxt] = counts.get(nxt, 0) + 1

    def _prepare_static_context(self, context: Sequence[int]) -> np.ndarray:
        """Convert arbitrary-length context into exact static shape ``(1, static_context_len)``."""
        c = self.config.static_context_len
        arr = np.zeros((1, c), dtype=np.int32)
        if not context:
            return arr
        tail = list(context[-c:])
        with self._ngram_lock:
            mapped = [self._map_token_to_shortlist(t) for t in tail]
        arr[0, c - len(mapped) :] = np.asarray(mapped, dtype=np.int32)
        return arr

    def _forward_numpy(self, static_ctx: np.ndarray) -> np.ndarray:
        """Pure-NumPy static-shape 2-layer MLP forward pass (zero Metal GPU contention)."""
        assert static_ctx.shape == self.static_input_shape
        # Gather embeddings -> (1, C, H) -> flatten (1, C*H)
        emb = self._embed[static_ctx[0]].reshape(1, -1).astype(np.float32)
        h1 = emb @ self._w1.astype(np.float32) + self._b1.astype(np.float32)
        # SiLU activation: x * sigmoid(x)
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))
        h2 = h1 @ self._w2.astype(np.float32) + self._b2.astype(np.float32)
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -20.0, 20.0)))
        # Multi-head logits -> (K, V)
        logits = np.einsum("bh,khv->kv", h2, self._heads.astype(np.float32))
        return logits

    def _forward_mlx_cpu(self, static_ctx: np.ndarray) -> np.ndarray:
        """Pure-MLX CPU-stream static-shape forward pass (zero Metal GPU contention)."""
        assert static_ctx.shape == self.static_input_shape
        if self._mlx_weights is None:
            self._init_mlx_weights()
        assert self._mlx_weights is not None
        with mx.stream(mx.cpu):
            idx = mx.array(static_ctx[0], dtype=mx.int32)
            emb = self._mlx_weights["embed"][idx].reshape(1, -1).astype(mx.float32)
            h1 = emb @ self._mlx_weights["w1"].astype(mx.float32) + self._mlx_weights["b1"].astype(
                mx.float32
            )
            h1 = h1 * mx.sigmoid(h1)
            h2 = h1 @ self._mlx_weights["w2"].astype(mx.float32) + self._mlx_weights["b2"].astype(
                mx.float32
            )
            h2 = h2 * mx.sigmoid(h2)
            # (K, H, V) x (1, H) -> (K, V)
            heads_f32 = self._mlx_weights["heads"].astype(mx.float32)
            h2_col = h2.reshape(1, 1, -1)  # (1, 1, H)
            logits = mx.matmul(h2_col, heads_f32).squeeze(1)  # (K, V)
            mx.eval(logits)
            return np.array(logits, copy=False)

    def _forward_coreml(self, static_ctx: np.ndarray) -> np.ndarray:
        assert self._coreml_model is not None
        assert static_ctx.shape == self.static_input_shape
        out = self._coreml_model.predict({"context_ids": static_ctx})
        logits = np.asarray(out["draft_logits"], dtype=np.float32)
        if logits.ndim == 3:
            logits = logits[0]
        return logits

    def export_coreml_mlprogram(self, output_path: str | Path | None = None) -> Any:
        """Build & optionally save a static-shape CoreML MLProgram targeting ``CPU_AND_NE``.

        Uses pure ``coremltools.converters.mil`` directly from FP16 NumPy weights (ZERO PyTorch).
        """
        if not self.probe.coremltools_available:
            raise RuntimeError(
                "coremltools is not installed; install coremltools on macOS arm64 to export ANE MLProgram"
            )
        import coremltools as ct  # type: ignore[import-not-found]
        from coremltools.converters.mil import Builder as mb  # type: ignore[import-not-found]
        from coremltools.converters.mil.mil import types  # type: ignore[import-not-found]

        c = self.config.static_context_len
        h = self.config.hidden_dim
        k = self.config.draft_k
        v = self.config.vocab_shortlist
        heads_2d = self._heads.transpose(1, 0, 2).reshape(h, k * v)

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, c), dtype=types.int32)],
            opset_version=ct.target.macOS15,
        )
        def prog(context_ids):  # type: ignore[no-untyped-def]
            embed_w = mb.const(val=self._embed, name="embed_w")
            w1 = mb.const(val=self._w1, name="w1")
            b1 = mb.const(val=self._b1, name="b1")
            w2 = mb.const(val=self._w2, name="w2")
            b2 = mb.const(val=self._b2, name="b2")
            heads_w = mb.const(val=heads_2d, name="heads_w")

            flat_ids = mb.reshape(x=context_ids, shape=[c])
            gathered = mb.gather(x=embed_w, indices=flat_ids, axis=0)
            x = mb.reshape(x=gathered, shape=[1, c * h])
            h1 = mb.add(x=mb.matmul(x=x, y=w1), y=b1)
            h1 = mb.silu(x=h1)
            h2 = mb.add(x=mb.matmul(x=h1, y=w2), y=b2)
            h2 = mb.silu(x=h2)
            logits_flat = mb.matmul(x=h2, y=heads_w)
            return mb.reshape(x=logits_flat, shape=[1, k, v], name="draft_logits")

        mlmodel = ct.convert(
            prog,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        if output_path is not None:
            mlmodel.save(str(output_path))
        return mlmodel

    def _ngram_predict(self, rolling_ctx: list[int]) -> tuple[int, float] | None:
        max_order = max(1, self.config.ngram_order)
        with self._ngram_lock:
            for order in range(min(max_order, len(rolling_ctx)), 0, -1):
                key = tuple(rolling_ctx[-order:])
                counts = self._ngrams.get(key)
                if counts:
                    best_tok, best_cnt = max(counts.items(), key=lambda kv: kv[1])
                    total = sum(counts.values())
                    return best_tok, best_cnt / max(total, 1)
        return None

    def draft_sync(self, context: Sequence[int], k: int | None = None) -> DraftProposal:
        """Synchronously propose up to ``k`` draft tokens using the static-shape micro-drafter."""
        t0 = time.perf_counter()
        n_steps = min(int(k) if k is not None else self.config.draft_k, self.config.draft_k)
        static_ctx = self._prepare_static_context(context)

        if self.active_backend == "coreml_ane" and self._coreml_model is not None:
            logits = self._forward_coreml(static_ctx)
        elif self.active_backend == "mlx":
            logits = self._forward_mlx_cpu(static_ctx)
        else:
            logits = self._forward_numpy(static_ctx)

        # Blend static MLP predictions with online n-gram transitions
        rolling = [int(t) for t in context[-max(self.config.ngram_order, 1) :]]
        tokens: list[int] = []
        probs_list: list[float] = []

        for step in range(n_steps):
            row = logits[step]
            row_shift = row - np.max(row)
            exp_row = np.exp(row_shift)
            mlp_probs = exp_row / np.sum(exp_row)
            mlp_idx = int(np.argmax(mlp_probs))
            mlp_prob = float(mlp_probs[mlp_idx])
            with self._ngram_lock:
                mlp_tok = int(self._short_to_tok[mlp_idx])

            ng = self._ngram_predict(rolling)
            if ng is not None and self.config.ngram_blend >= 0.5:
                ng_tok, ng_conf = ng
                chosen_tok = ng_tok
                chosen_prob = min(
                    0.999,
                    self.config.ngram_blend * ng_conf + (1.0 - self.config.ngram_blend) * mlp_prob,
                )
            else:
                chosen_tok = mlp_tok
                chosen_prob = mlp_prob

            tokens.append(chosen_tok)
            probs_list.append(chosen_prob)
            rolling.append(chosen_tok)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._state_lock:
            self._total_draft_ms += elapsed_ms

        return DraftProposal(
            tokens=tokens,
            draft_probs=mx.array(probs_list, dtype=mx.float32),
            tier="ane",
            draft_time_ms=round(elapsed_ms, 3),
        )

    def submit_async(self, context: Sequence[int], k: int | None = None) -> DraftHandle:
        """Launch static-shape drafting on the background worker thread to overlap with GPU verify."""
        ctx_copy = [int(t) for t in context[-self.config.static_context_len :]]
        with self._state_lock:
            self._seq += 1
            seq = self._seq
            self._submissions += 1
            fut = self._executor.submit(self.draft_sync, ctx_copy, k)
            handle = DraftHandle(
                request_seq=seq,
                future=fut,
                submitted_at=time.perf_counter(),
                static_shape=self.static_input_shape,
            )
            self._latest_handle = handle
        return handle

    def collect(
        self,
        handle_or_timeout: DraftHandle | float | None = None,
        timeout_ms: float | None = None,
    ) -> DraftProposal | None:
        """Collect an in-flight async ``DraftProposal`` within ``timeout_ms`` milliseconds.

        Supports both ``collect(timeout_ms=25.0)`` (collects latest submitted draft) and
        ``collect(handle, timeout_ms=25.0)``. Returns ``None`` on timeout without blocking GPU.
        """
        if isinstance(handle_or_timeout, DraftHandle):
            handle: DraftHandle | None = handle_or_timeout
            effective_timeout = 50.0 if timeout_ms is None else float(timeout_ms)
        elif isinstance(handle_or_timeout, (int, float)):
            with self._state_lock:
                handle = self._latest_handle
            effective_timeout = float(handle_or_timeout)
        else:
            with self._state_lock:
                handle = self._latest_handle
            effective_timeout = 50.0 if timeout_ms is None else float(timeout_ms)

        if handle is None:
            return None

        try:
            proposal = handle.future.result(timeout=max(effective_timeout, 0.0) / 1000.0)
            with self._state_lock:
                self._collections += 1
            return proposal
        except FuturesTimeoutError:
            with self._state_lock:
                self._timeouts += 1
            return None

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            total_calls = max(self._collections, 1)
            return {
                "active_backend": self.active_backend,
                "probe": self.probe.to_dict(),
                "static_input_shape": list(self.static_input_shape),
                "draft_k": self.config.draft_k,
                "weight_bytes": self.weight_bytes,
                "sram_footprint_bytes": self.sram_footprint_bytes,
                "sram_footprint_mib": round(self.sram_footprint_bytes / (1024**2), 3),
                "max_sram_bytes": self.config.max_sram_bytes,
                "sram_utilization_pct": round(
                    100.0 * self.sram_footprint_bytes / self.config.max_sram_bytes, 2
                ),
                "submissions": self._submissions,
                "collections": self._collections,
                "timeouts": self._timeouts,
                "avg_draft_ms": round(self._total_draft_ms / total_calls, 3),
            }

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)
