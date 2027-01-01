"""Production-grade loopback FastAPI server (OpenAI + Anthropic + Live Telemetry) for Apple Silicon.

Features:
- Pluggable ``InferenceBackend`` protocol with both:
  - ``MLXLocalBackend``: wraps ``mlx_lm`` / ``sg_infer`` models with a dedicated single Metal GPU
    worker queue, ``RadixPrefixCache`` prefix KV reuse, ``SpeculativeToolPrefetcher`` read-only
    prefetching, ``TelemetryRegistry``, and duck-typed hooks for rollback KV cache, speculative
    decoding, and grammar-constrained decoding.
  - ``MockBackend``: fast deterministic backend exercising the real ``RadixPrefixCache`` (with
    real MLX arrays), ``TelemetryRegistry``, and ``SpeculativeToolPrefetcher`` for standalone
    API and multi-turn agentic smoke testing without requiring 30B model weights.
- OpenAI-compatible ``POST /v1/chat/completions`` (non-streaming + SSE streaming with
  ``tool_calls`` deltas, ``reasoning_content``, and ``reasoning_effort`` for Muse Glimmer 1.5)
  and ``GET /v1/models``.
- Anthropic-compatible ``POST /v1/messages`` (JSON + SSE streaming with ``thinking``, ``text``,
  and ``tool_use`` blocks).
- Live hardware & cache telemetry at ``GET /v1/telemetry`` and ``GET /health``.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import json
import logging
import queue
import re
import threading
import time
import urllib.parse
import uuid
import zlib
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from sg_infer.bench.telemetry import (
    TelemetryRegistry,
    model_parameter_bytes,
    set_optimal_wired_limit,
    track_generation,
)
from sg_infer.config import DEFAULT_STAGE_DIR, EngineConfig, detect_hardware, resolve_local_model
from sg_infer.engine.bio.hippocampal_engram import (
    HippocampalEngramKVCache,
    engram_attention_observer,
    make_hippocampal_cache,
)
from sg_infer.engine.bio.predictive_surprise import CerebellarChunkDrafter
from sg_infer.engine.cache.rollback_cache import (
    KIVIRollbackKVCache,
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
    make_rollback_cache,
)
from sg_infer.engine.cache.turboquant import (
    TurboQuantFixedKVCache,
    TurboQuantKVCache,
    compressed_kv_sdpa_dispatch,
)
from sg_infer.engine.grammar.compiler import (
    Dialect,
    LazyToolGrammarController,
    ToolGrammarCompiler,
)
from sg_infer.engine.grammar.jump_forward import JumpForwardController
from sg_infer.engine.models.cortex_net_metal import (
    CortexConfigMetal,
    CortexMetalOutput,
    CortexNetMetalModel,
)
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.models.loyal_ternary_qwen35 import (
    LoyalHybridCache,
    LoyalTernaryQwen35Model,
    load_loyal_ternary_qwen35,
)
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.native_metal import (
    NativeMetalEngine,
    is_native_metal_supported,
)
from sg_infer.engine.speculative.l2_micro_drafter import (
    L2MicroDrafter,
    load_l2_drafter,
)
from sg_infer.engine.speculative.orchestrator import (
    SpeculativeOrchestrator,
    _grammar_advance,
    _grammar_jump_forward,
    _grammar_token_mask,
    _grammar_validate_prefix,
    _normalize_eos,
)
from sg_infer.engine.speculative.repo_drafter import WorkspaceSymbolDrafter
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
from sg_infer.engine.speculative.verifier import (
    VerificationResult,
    apply_logit_mask,
    cache_offset,
    forward_target,
    logits_to_probs,
    sample_from_probs,
    trim_cache,
)
from sg_infer.server.prefix_cache import (
    RadixPrefixCache,
    eval_kv_state,
    extract_kv_blocks_from_cache,
    is_kv_blocks_compatible,
    kv_block_nbytes,
    restore_cache_from_kv_blocks,
)
from sg_infer.server.spec_tool_prefetch import (
    SpeculativeToolPrefetcher,
    extract_completed_tool_calls,
)
from sg_infer.types import DraftProposal, StepTelemetry, ToolCallResult

_LOG = logging.getLogger(__name__)

# Muse Glimmer 1.5 reasoning effort thinking budgets
REASONING_EFFORT_BUDGETS: dict[str, int] = {
    "low": 512,
    "medium": 2048,
    "high": 8192,
    "xhigh": 32768,
}

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ATEM_WRAPPER_RE = re.compile(r"</?atem:(?:call|function_calls)\s*>")
_MOCK_TOKEN_RE = re.compile(r"<\|[^|]+\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+")

LOYAL_6GB_ALIASES: frozenset[str] = frozenset(
    {"loyal-6gb", "loyalai/loyal-6gb", "loyalai--loyal-6gb"}
)
DEFAULT_LOYAL_6GB_GGUF: Path = DEFAULT_STAGE_DIR / "LoyalAI--loyal-6gb" / "loyal-6gb.gguf"
DEFAULT_M5_PRO_RECOMMENDED_WS_BYTES: int = int(37.44 * (1024**3))

SUPPORTED_KV_CACHE_MODES: tuple[str, ...] = (
    "fp16",
    "rollback",
    "q8",
    "q4",
    "kivi_q4",
    "kivi_q2",
    "turboquant_fixed",
    "turboquant",
    "hippocampal_25",
    "hippocampal_15",
)
_LEGACY_KV_CACHE_MODES: frozenset[str] = frozenset(
    {"quantized", "compressed", "kivi", "standard", "auto", "turboquant_legacy"}
)
_COMPRESSED_SDPA_MODES: frozenset[str] = frozenset(
    {
        "kivi_q4",
        "kivi_q2",
        "kivi",
        "compressed",
        "turboquant",
        "turboquant_fixed",
        "turboquant_legacy",
    }
)
_UNCOMPRESSED_KV_MODES: frozenset[str] = frozenset({"rollback", "fp16", "standard", "auto"})
_CEREBELLAR_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist", ".mypy_cache", ".pytest_cache"}
)
_CEREBELLAR_EXTS: frozenset[str] = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".c", ".cpp", ".h", ".hpp", ".metal", ".md", ".toml", ".json", ".yaml", ".yml"}
)


def normalize_kv_cache_mode(mode: str | None) -> str:
    """Validate and canonicalize `kv_cache_mode` (mapping `turboquant` -> `turboquant_fixed`)."""
    raw = (mode or "rollback").strip().lower()
    if raw == "turboquant":
        return "turboquant_fixed"
    if raw in SUPPORTED_KV_CACHE_MODES or raw in _LEGACY_KV_CACHE_MODES:
        return raw
    raise ValueError(
        f"Unsupported kv_cache_mode {mode!r}; supported modes: {SUPPORTED_KV_CACHE_MODES}"
    )


def _make_backend_cache(
    model: Any,
    kv_cache_mode: str = "rollback",
    *,
    max_spec_tokens: int = 16,
    kv_bits: int | None = None,
    kv_group_size: int = 64,
    hippocampal_context_tokens: int = 4096,
) -> list[Any]:
    """Build per-layer KV caches for any Round 8 & 9 `kv_cache_mode`.

    Supports:
    - `"fp16"` / `"rollback"` / `"standard"` / `"auto"` -> `RollbackKVCache` / `RollbackRotatingKVCache`
    - `"q8"` -> 8-bit `QuantizedRollbackKVCache`
    - `"q4"` / `"quantized"` -> 4-bit (or `kv_bits`) `QuantizedRollbackKVCache`
    - `"kivi_q4"` / `"compressed"` / `"kivi"` -> 4-bit per-channel-K / per-token-V `KIVIRollbackKVCache`
    - `"kivi_q2"` -> 2-bit `KIVIRollbackKVCache`
    - `"turboquant_fixed"` / `"turboquant"` -> 3-bit `TurboQuantFixedKVCache`
    - `"hippocampal_25"` / `"hippocampal_15"` -> `HippocampalEngramKVCache` (`budget_ratio=0.25` / `0.15`, `n_sinks=4`)
    """
    mode = normalize_kv_cache_mode(kv_cache_mode)
    eff_spec = max(16, int(max_spec_tokens))

    if mode in ("fp16", "rollback", "standard", "auto"):
        return make_rollback_cache(model, mode="rollback", max_spec_tokens=eff_spec)
    if mode == "q8":
        return make_rollback_cache(
            model,
            mode="quantized",
            kv_bits=8,
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode == "q4":
        return make_rollback_cache(
            model,
            mode="quantized",
            kv_bits=4,
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode == "quantized":
        return make_rollback_cache(
            model,
            mode="quantized",
            kv_bits=4 if kv_bits is None else int(kv_bits),
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode in ("kivi_q4", "compressed", "kivi"):
        return make_rollback_cache(
            model,
            mode="kivi_q4",
            kv_bits=4,
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode == "kivi_q2":
        return make_rollback_cache(
            model,
            mode="kivi_q2",
            kv_bits=2,
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode == "turboquant_fixed":
        return make_rollback_cache(
            model,
            mode="turboquant_fixed",
            kv_bits=3,
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode == "turboquant_legacy":
        return make_rollback_cache(
            model,
            mode="turboquant_legacy",
            kv_bits=3 if kv_bits is None else int(kv_bits),
            kv_group_size=int(kv_group_size),
            max_spec_tokens=eff_spec,
        )
    if mode in ("hippocampal_25", "hippocampal_15"):
        budget_ratio = 0.25 if mode == "hippocampal_25" else 0.15
        n_sinks = 4
        base_ctx = max(32, int(hippocampal_context_tokens))
        max_total_tokens = max(n_sinks + 12, int(round(base_ctx * budget_ratio)))
        recent_window = min(128, max(8, max_total_tokens // 3))
        caches = make_hippocampal_cache(
            model,
            max_total_tokens=max_total_tokens,
            mode="hippocampal",
            n_sinks=n_sinks,
            recent_window=recent_window,
        )
        for c in caches:
            c.budget_ratio = budget_ratio  # type: ignore[attr-defined]
        return caches
    raise ValueError(f"Unsupported kv_cache_mode {kv_cache_mode!r}")


def resolve_cortex_net_path(model_path: str | Path) -> Path | None:
    """Detect a Cortex-Net checkpoint directory (containing `cortex_config.json` or cortex `config.json`)."""
    raw = str(model_path).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.is_file() and p.name == "cortex_config.json":
        return p.parent
    if not p.is_dir():
        return None
    if (p / "cortex_config.json").is_file():
        return p
    cfg_file = p / "config.json"
    if cfg_file.is_file():
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if isinstance(data, dict):
            mtype = str(data.get("model_type") or data.get("arch") or data.get("architecture") or "").lower()
            if "cortex" in mtype:
                return p
            archs = " ".join(str(a) for a in data.get("architectures", [])).lower()
            if "cortexnet" in archs or "cortex_net" in archs:
                return p
    return None


class _CortexFallbackTokenizer:
    """Lightweight deterministic fallback tokenizer for custom Cortex-Net vocabularies without HF files."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = max(16, int(vocab_size))
        self.eos_token_id: int | None = None
        self.eos_token_ids: set[int] = set()
        self.detokenizer = None

    def encode(self, text: str) -> list[int]:
        if not text:
            return [1]
        out: list[int] = []
        for piece in _MOCK_TOKEN_RE.findall(text):
            tid = (zlib.crc32(piece.encode("utf-8")) % max(1, self.vocab_size - 8)) + 8
            out.append(int(tid))
        return out or [1]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(f"t{int(t)}" for t in token_ids)


def load_cortex_net_checkpoint(model_path: str | Path) -> tuple[CortexNetMetalModel, Any]:
    """Load a `CortexNetMetalModel` + tokenizer from `cortex_config.json` and `.safetensors`/`.pt` weights."""
    root = resolve_cortex_net_path(model_path) or Path(model_path).expanduser()
    if root.is_file():
        root = root.parent
    cfg_file = root / "cortex_config.json"
    if not cfg_file.is_file():
        cfg_file = root / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing cortex_config.json or config.json in {root}")

    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Invalid Cortex-Net config JSON in {cfg_file}")
    valid_fields = set(CortexConfigMetal.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = CortexConfigMetal(**filtered)
    model = CortexNetMetalModel(cfg)

    weight_candidates: list[Path] = []
    for name in ("model.safetensors", "weights.safetensors", "cortex_net.safetensors"):
        cand = root / name
        if cand.is_file():
            weight_candidates.append(cand)
    if not weight_candidates:
        weight_candidates.extend(sorted(root.glob("*.safetensors")))
    if not weight_candidates:
        for ext in ("*.pt", "*.pth", "*.bin"):
            weight_candidates.extend(sorted(root.glob(ext)))

    if weight_candidates:
        model.load_weights_from_file(weight_candidates[0], strict=False)
    mx.eval(model.parameters())

    tokenizer: Any = None
    if (root / "tokenizer.json").is_file() or (root / "tokenizer_config.json").is_file():
        try:
            from mlx_lm.tokenizer_utils import load_tokenizer

            tokenizer = load_tokenizer(root)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("HF tokenizer load failed for Cortex-Net at %s (%s); using fallback.", root, exc)
    if tokenizer is None:
        tokenizer = _CortexFallbackTokenizer(vocab_size=cfg.vocab_size)
    return model, tokenizer


def _collect_cerebellar_workspace_files(workspace_dir: Path, *, max_files: int = 64) -> list[Path]:
    """Deterministically collect up to `max_files` workspace source files for cerebellar consolidation."""
    files: list[Path] = []
    if not workspace_dir.is_dir():
        return files
    for p in sorted(workspace_dir.rglob("*")):
        if len(files) >= max_files:
            break
        if any(part in _CEREBELLAR_SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in _CEREBELLAR_EXTS:
            try:
                if 0 < p.stat().st_size <= 256 * 1024:
                    files.append(p)
            except OSError:
                continue
    return files


def build_or_load_cerebellar_drafter(
    tokenizer: Any,
    *,
    index_path: Path | str | None = None,
    workspace_dir: Path | str | None = None,
    max_files: int = 64,
    max_chars_per_file: int = 24000,
) -> tuple[CerebellarChunkDrafter, Path | None]:
    """Load a persisted `.json` `CerebellarChunkDrafter` and/or consolidate a workspace and persist it."""
    idx_p = Path(index_path).expanduser() if index_path is not None else None
    ws_p = Path(workspace_dir).expanduser().resolve() if workspace_dir is not None else None

    if idx_p is not None and idx_p.is_file():
        drafter = CerebellarChunkDrafter.load(idx_p)
    else:
        drafter = CerebellarChunkDrafter()

    persisted_path: Path | None = idx_p if (idx_p is not None and idx_p.is_file()) else None

    if ws_p is not None and ws_p.is_dir():
        files = _collect_cerebellar_workspace_files(ws_p, max_files=max_files)
        if files:
            drafter.consolidate_files(files, tokenizer, max_chars_per_file=max_chars_per_file)
        save_target = idx_p if idx_p is not None else (ws_p / ".sg_cerebellar_index.json")
        try:
            drafter.save(save_target)
            persisted_path = save_target
        except OSError as exc:
            _LOG.debug("Could not persist cerebellar index to %s: %s", save_target, exc)

    return drafter, persisted_path


def resolve_gguf_model_path(model_path: str | Path) -> Path | None:
    """Resolve a `.gguf` model path or `"loyal-6gb"` alias to a GGUF file path."""
    raw = str(model_path).strip()
    if not raw:
        return None
    if raw.lower() in LOYAL_6GB_ALIASES:
        return DEFAULT_LOYAL_6GB_GGUF
    if raw.lower().endswith(".gguf"):
        return Path(raw).expanduser()
    p = Path(raw).expanduser()
    if p.is_dir() and not (p / "config.json").exists():
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    return None


def resolve_sgbundle_path(model_path: str | Path) -> Path | None:
    """Resolve a `.sgbundle` path (or directory with `manifest.json`) if applicable."""
    raw = str(model_path).strip()
    if not raw:
        return None
    if raw.lower().endswith(".sgbundle"):
        return Path(raw).expanduser()
    p = Path(raw).expanduser()
    if p.is_dir() and (p / "manifest.json").exists() and not (p / "config.json").exists():
        return p
    return None


def _apply_presence_penalty(
    logits: mx.array,
    seen_tokens: set[int] | Sequence[int],
    presence_penalty: float,
) -> mx.array:
    """Apply exact OpenAI / llama.cpp `presence_penalty` to 1D or ND logits."""
    pen = float(presence_penalty)
    if pen == 0.0 or not seen_tokens:
        return logits
    vocab = int(logits.shape[-1])
    valid = [int(t) for t in seen_tokens if 0 <= int(t) < vocab]
    if not valid:
        return logits
    idxs = mx.array(valid, dtype=mx.int32)
    out = logits.astype(mx.float32)
    if out.ndim == 1:
        return out.at[idxs].subtract(pen)
    return out.at[..., idxs].subtract(pen)


def _make_presence_penalty_processor(
    presence_penalty: float,
    prompt_len: int,
) -> Callable[[mx.array, mx.array], mx.array]:
    """Build an `mlx_lm` logits processor applying exact OpenAI `presence_penalty` over generated tokens."""
    pen = float(presence_penalty)
    p_len = max(0, int(prompt_len))

    def _processor(tokens: mx.array, logits: mx.array) -> mx.array:
        if pen == 0.0 or tokens is None or int(tokens.size) <= p_len:
            return logits
        gen = tokens.reshape(-1)[p_len:]
        if int(gen.size) == 0:
            return logits
        seen = {int(t) for t in gen.tolist()}
        return _apply_presence_penalty(logits, seen, pen)

    return _processor


# ---------------------------------------------------------------------------
# Hardware Working-Set Memory Governor (Apple M5 Pro Swap-Storm Protection)
# ---------------------------------------------------------------------------


class MemoryPressureError(RuntimeError):
    """Raised when a request would breach Apple Silicon's hardware hard working-set cap (HTTP 503)."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int = 503,
        snapshot: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail
        self.snapshot: dict[str, Any] = dict(snapshot or {})


@dataclass(frozen=True)
class MemoryWatermarks:
    """Hardware working-set watermarks derived from `max_recommended_working_set_size`."""

    recommended_ws_bytes: int
    kv_q8_watermark_bytes: int  # 0.80 * recommended_ws (~29.95 GiB on 48 GB M5 Pro)
    soft_cap_bytes: int  # 0.90 * recommended_ws (~33.7 GiB on 48 GB M5 Pro)
    hard_cap_bytes: int  # 0.95 * recommended_ws (~35.5 GiB on 48 GB M5 Pro)


class MemoryGovernor:
    """Hardware working-set RAM-pressure safety governor for Apple Silicon Metal unified memory.

    Enforces `ENGINE_HARNESS_SPEC.md` watermarks relative to `max_recommended_working_set_size`:
    - `kv_q8_watermark = 0.80 * recommended_ws` (~29.95 GiB on 48 GB M5 Pro)
    - `soft_cap = 0.90 * recommended_ws` (~33.7 GiB on 48 GB M5 Pro):
      clears MLX allocator cache and trims cold `RadixPrefixCache` Tier-1 RAM entries.
    - `hard_cap = 0.95 * recommended_ws` (~35.5 GiB on 48 GB M5 Pro):
      attempts emergency cache reclamation, then cleanly refuses oversized/concurrent allocations
      with `MemoryPressureError` (mapped to HTTP 503) instead of causing a macOS swap storm.
    """

    def __init__(
        self,
        *,
        recommended_ws_bytes: int | None = None,
        kv_q8_fraction: float = 0.80,
        soft_cap_fraction: float = 0.90,
        hard_cap_fraction: float = 0.95,
        memory_reader: Callable[[], tuple[int, int]] | None = None,
        clear_cache_fn: Callable[[], None] | None = None,
    ) -> None:
        if recommended_ws_bytes is None:
            hw_ws = int(detect_hardware().recommended_working_set_bytes)
            recommended_ws_bytes = hw_ws if hw_ws > 0 else DEFAULT_M5_PRO_RECOMMENDED_WS_BYTES
        rec = max(1, int(recommended_ws_bytes))
        if not (0.0 < kv_q8_fraction <= soft_cap_fraction <= hard_cap_fraction <= 1.0):
            raise ValueError(
                "MemoryGovernor fractions must satisfy 0 < kv_q8 <= soft_cap <= hard_cap <= 1.0"
            )

        self.recommended_ws_bytes: int = rec
        self.kv_q8_fraction: float = float(kv_q8_fraction)
        self.soft_cap_fraction: float = float(soft_cap_fraction)
        self.hard_cap_fraction: float = float(hard_cap_fraction)
        self.kv_q8_watermark_bytes: int = int(rec * self.kv_q8_fraction)
        self.soft_cap_bytes: int = int(rec * self.soft_cap_fraction)
        self.hard_cap_bytes: int = int(rec * self.hard_cap_fraction)

        self._memory_reader = memory_reader or self._default_memory_reader
        self._clear_cache_fn = clear_cache_fn or mx.clear_cache
        self._lock = threading.Lock()

        # Telemetry counters
        self._checks: int = 0
        self._kv_q8_triggers: int = 0
        self._soft_reclamations: int = 0
        self._hard_rejections: int = 0
        self._prefix_blocks_trimmed: int = 0
        self._prefix_bytes_reclaimed: int = 0
        self._last_kv_q8_pressure: bool = False
        self._dynamic_downshifts: int = 0
        self._last_runtime_policy: dict[str, Any] | None = None

    def recommended_runtime_policy(
        self,
        *,
        base_kv_mode: str = "rollback",
        base_prefill_step_size: int = 2048,
        downshift_kv_mode: str = "kivi_q4",
        estimated_alloc_bytes: int = 0,
        dynamic_enabled: bool = True,
        record: bool = False,
    ) -> dict[str, Any]:
        """Compute live KV-cache compression mode & prefill chunk size from Metal working-set pressure.

        Pressure bands relative to ``recommended_ws_bytes`` (``37.44 GiB`` on 48 GB M5 Pro):
        - ``< 80%``: normal operation (``base_kv_mode``, ``base_prefill_step_size``)
        - ``80%..90%`` (``kv_q8_watermark``): downshift ``fp16/rollback -> downshift_kv_mode``
          (default ``kivi_q4``) and clamp ``prefill_step_size <= 1024``
        - ``>= 90%`` (``soft_cap``): keep compressed KV mode and clamp ``prefill_step_size <= 512``

        When ``dynamic_enabled=False`` (for controlled static-axis benchmarks), returns the
        configured ``base_kv_mode`` and ``base_prefill_step_size`` unchanged.
        """
        base_mode = normalize_kv_cache_mode(base_kv_mode)
        base_step = max(1, int(base_prefill_step_size))
        est = max(0, int(estimated_alloc_bytes))

        with self._lock:
            active_b, cache_b = self._memory_reader()
            used_bytes = active_b + est
            total_bytes = active_b + cache_b + est

            at_soft_cap = (total_bytes >= self.soft_cap_bytes) or (used_bytes >= self.soft_cap_bytes)
            at_kv_watermark = at_soft_cap or (used_bytes >= self.kv_q8_watermark_bytes)

            if at_soft_cap:
                pressure_tier = "soft_cap"
            elif at_kv_watermark:
                pressure_tier = "kv_compress"
            else:
                pressure_tier = "normal"

            active_kv_mode = base_mode
            eff_step = base_step
            if dynamic_enabled:
                if at_soft_cap:
                    if base_mode in _UNCOMPRESSED_KV_MODES:
                        active_kv_mode = normalize_kv_cache_mode(downshift_kv_mode)
                    eff_step = min(base_step, 512)
                elif at_kv_watermark:
                    if base_mode in _UNCOMPRESSED_KV_MODES:
                        active_kv_mode = normalize_kv_cache_mode(downshift_kv_mode)
                    eff_step = min(base_step, 1024)

            downshifted = bool(
                dynamic_enabled and (active_kv_mode != base_mode or eff_step < base_step)
            )
            policy: dict[str, Any] = {
                "active_kv_mode": active_kv_mode,
                "base_kv_mode": base_mode,
                "prefill_step_size": eff_step,
                "base_prefill_step_size": base_step,
                "pressure_tier": pressure_tier,
                "kv_q8_pressure": bool(at_kv_watermark),
                "soft_cap_pressure": bool(at_soft_cap),
                "downshifted": downshifted,
                "dynamic_enabled": bool(dynamic_enabled),
                "working_set_utilization": round(used_bytes / self.recommended_ws_bytes, 4),
            }
            if record:
                self._last_runtime_policy = dict(policy)
                self._last_kv_q8_pressure = bool(at_kv_watermark)
                if downshifted:
                    self._dynamic_downshifts += 1
            return policy

    @staticmethod
    def _default_memory_reader() -> tuple[int, int]:
        return int(mx.get_active_memory()), int(mx.get_cache_memory())

    @property
    def watermarks(self) -> MemoryWatermarks:
        return MemoryWatermarks(
            recommended_ws_bytes=self.recommended_ws_bytes,
            kv_q8_watermark_bytes=self.kv_q8_watermark_bytes,
            soft_cap_bytes=self.soft_cap_bytes,
            hard_cap_bytes=self.hard_cap_bytes,
        )

    def trim_prefix_cache(
        self,
        prefix_cache: RadixPrefixCache | None,
        *,
        target_reclaim_bytes: int = 0,
        trim_all: bool = False,
    ) -> tuple[int, int]:
        """Evict/offload coldest LRU Tier-1 RAM blocks from `RadixPrefixCache`."""
        if prefix_cache is None:
            return 0, 0
        with prefix_cache._lock:
            cold_items = [
                (bhash, int(entry.nbytes))
                for bhash, entry in list(prefix_cache._ram.items())
            ]
        if not cold_items:
            return 0, 0

        min_blocks = len(cold_items) if trim_all else max(1, len(cold_items) // 2)
        trimmed = 0
        reclaimed = 0
        for bhash, nbytes in cold_items:
            if not trim_all and trimmed >= min_blocks and reclaimed >= max(0, int(target_reclaim_bytes)):
                break
            prefix_cache.offload_to_ssd(bhash)
            trimmed += 1
            reclaimed += nbytes
        return trimmed, reclaimed

    def check_and_admit(
        self,
        *,
        estimated_alloc_bytes: int = 0,
        prefix_cache: RadixPrefixCache | None = None,
        active_requests: int = 0,
    ) -> dict[str, Any]:
        """Check Metal working-set pressure, reclaim at soft cap, or reject with HTTP 503 at hard cap."""
        est = max(0, int(estimated_alloc_bytes))
        with self._lock:
            self._checks += 1
            active_b, cache_b = self._memory_reader()
            projected_total = active_b + cache_b + est
            soft_reclaimed = False
            trimmed_blocks = 0
            reclaimed_bytes = 0

            # 1. Soft cap (0.90 * recommended_ws = 33.7 GiB on M5 Pro): reclaim MLX cache + cold prefix KV
            if projected_total >= self.soft_cap_bytes:
                soft_reclaimed = True
                self._soft_reclamations += 1
                self._clear_cache_fn()
                reclaim_goal = max(
                    est,
                    projected_total - int(self.recommended_ws_bytes * 0.85),
                )
                tb, rb = self.trim_prefix_cache(
                    prefix_cache,
                    target_reclaim_bytes=reclaim_goal,
                    trim_all=False,
                )
                trimmed_blocks += tb
                reclaimed_bytes += rb
                self._clear_cache_fn()
                active_b, cache_b = self._memory_reader()
                projected_total = active_b + cache_b + est

            # 2. Hard cap (0.95 * recommended_ws = 35.5 GiB on M5 Pro): emergency trim then refuse (HTTP 503)
            if projected_total >= self.hard_cap_bytes or (active_b + est) >= self.hard_cap_bytes:
                tb2, rb2 = self.trim_prefix_cache(prefix_cache, trim_all=True)
                if tb2 > 0:
                    trimmed_blocks += tb2
                    reclaimed_bytes += rb2
                    self._clear_cache_fn()
                    active_b, cache_b = self._memory_reader()
                    projected_total = active_b + cache_b + est

                if projected_total >= self.hard_cap_bytes or (active_b + est) >= self.hard_cap_bytes:
                    self._prefix_blocks_trimmed += trimmed_blocks
                    self._prefix_bytes_reclaimed += reclaimed_bytes
                    self._hard_rejections += 1
                    snap = {
                        "active_gib": round(active_b / (1024**3), 3),
                        "cache_gib": round(cache_b / (1024**3), 3),
                        "estimated_alloc_gib": round(est / (1024**3), 3),
                        "projected_gib": round(projected_total / (1024**3), 3),
                        "soft_cap_gib": round(self.soft_cap_bytes / (1024**3), 2),
                        "hard_cap_gib": round(self.hard_cap_bytes / (1024**3), 2),
                        "active_requests": int(active_requests),
                    }
                    raise MemoryPressureError(
                        (
                            f"MemoryGovernor rejected request to prevent macOS swap storm: "
                            f"projected working set {snap['projected_gib']:.2f} GiB "
                            f"(active={snap['active_gib']:.2f} GiB, cache={snap['cache_gib']:.2f} GiB, "
                            f"request_est={snap['estimated_alloc_gib']:.2f} GiB, "
                            f"active_requests={active_requests}) exceeds hard cap "
                            f"{snap['hard_cap_gib']:.2f} GiB (95% of recommended Metal working set). "
                            f"Reduce max_tokens, prompt length, or concurrent requests and retry."
                        ),
                        status_code=503,
                        snapshot=snap,
                    )

            kv_q8_pressure = (active_b + est) >= self.kv_q8_watermark_bytes
            self._last_kv_q8_pressure = kv_q8_pressure
            if kv_q8_pressure:
                self._kv_q8_triggers += 1
            self._prefix_blocks_trimmed += trimmed_blocks
            self._prefix_bytes_reclaimed += reclaimed_bytes

            return {
                "admitted": True,
                "active_bytes": active_b,
                "cache_bytes": cache_b,
                "projected_bytes": projected_total,
                "kv_q8_pressure": kv_q8_pressure,
                "soft_reclaimed": soft_reclaimed,
                "trimmed_blocks": trimmed_blocks,
                "reclaimed_bytes": reclaimed_bytes,
            }

    def stats(self) -> dict[str, Any]:
        active_b, cache_b = self._memory_reader()
        with self._lock:
            return {
                "recommended_ws_gib": round(self.recommended_ws_bytes / (1024**3), 2),
                "kv_q8_watermark_gib": round(self.kv_q8_watermark_bytes / (1024**3), 2),
                "soft_cap_gib": round(self.soft_cap_bytes / (1024**3), 2),
                "hard_cap_gib": round(self.hard_cap_bytes / (1024**3), 2),
                "active_metal_gib": round(active_b / (1024**3), 3),
                "cache_metal_gib": round(cache_b / (1024**3), 3),
                "kv_q8_pressure": bool(
                    self._last_kv_q8_pressure or active_b >= self.kv_q8_watermark_bytes
                ),
                "checks": self._checks,
                "kv_q8_triggers": self._kv_q8_triggers,
                "soft_reclamations": self._soft_reclamations,
                "hard_rejections": self._hard_rejections,
                "prefix_blocks_trimmed": self._prefix_blocks_trimmed,
                "prefix_bytes_reclaimed": self._prefix_bytes_reclaimed,
                "dynamic_downshifts": self._dynamic_downshifts,
                "last_runtime_policy": (
                    dict(self._last_runtime_policy)
                    if self._last_runtime_policy is not None
                    else None
                ),
            }


def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:20]}"


def _deterministic_tokenize(text: str) -> list[int]:
    """Prefix-invariant deterministic tokenizer for MockBackend and fallback token accounting."""
    tokens: list[int] = []
    for piece in _MOCK_TOKEN_RE.findall(text):
        tokens.append((zlib.crc32(piece.encode("utf-8")) & 0x0FFFFFFF) + 1)
    return tokens


def render_prompt_canonical(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Render chat messages + tool schemas into a strictly append-only prefix-stable prompt.

    Places deterministic sorted tool JSON once at the top (right after system instructions) and
    places any per-turn ``reasoning_effort`` hint *after* the conversation history so multi-turn
    agent loops maximize ``RadixPrefixCache`` hit rate even if ``reasoning_effort`` changes.
    """
    parts: list[str] = []
    sys_chunks: list[str] = []
    non_sys: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user"))
        if role == "system":
            sys_chunks.append(_stringify_message_content(msg.get("content", "")))
        else:
            non_sys.append(msg)

    system_body = "\n\n".join(c for c in sys_chunks if c)
    if tools:
        tools_json = json.dumps(list(tools), sort_keys=True, separators=(",", ":"))
        tools_block = f"\n\n<tools>\n{tools_json}\n</tools>"
        system_body = (system_body + tools_block) if system_body else tools_block.lstrip()

    if system_body:
        parts.append(f"<|im_start|>system\n{system_body}<|im_end|>\n")

    for msg in non_sys:
        role = str(msg.get("role", "user"))
        content = _stringify_message_content(msg.get("content", ""))
        if role == "assistant" and msg.get("tool_calls"):
            tc_strs: list[str] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                fn_name = fn.get("name", tc.get("name", ""))
                fn_args = fn.get("arguments", tc.get("arguments", "{}"))
                if isinstance(fn_args, dict):
                    fn_args = json.dumps(fn_args, sort_keys=True, separators=(",", ":"))
                tc_strs.append(
                    f'<tool_call>{{"name":{json.dumps(fn_name)},"arguments":{fn_args}}}</tool_call>'
                )
            joined = "\n".join(tc_strs)
            content = f"{content}\n{joined}".strip() if content else joined
        elif role == "tool":
            tc_id = msg.get("tool_call_id", "")
            tc_name = msg.get("name", "")
            header = f"[tool_result id={tc_id} name={tc_name}]\n" if (tc_id or tc_name) else ""
            content = f"{header}{content}"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    effort_hint = ""
    if reasoning_effort and reasoning_effort in REASONING_EFFORT_BUDGETS:
        budget = REASONING_EFFORT_BUDGETS[reasoning_effort]
        effort_hint = f"<|reasoning_effort:{reasoning_effort}:{budget}|>"

    parts.append(f"<|im_start|>assistant\n{effort_hint}")
    return "".join(parts)


def _stringify_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    pieces.append(str(item.get("text", "")))
                elif "content" in item:
                    pieces.append(_stringify_message_content(item["content"]))
        return "\n".join(pieces)
    return str(content)


DEFAULT_MAX_IMAGE_BYTES: int = 20_000_000
_DATA_IMAGE_URI_RE = re.compile(
    r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL | re.IGNORECASE
)


def _fetch_validated_remote_image(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    timeout_s: float = 10.0,
    max_redirects: int = 3,
    resolve_dns_fn: Any | None = None,
    http_client: Any | None = None,
) -> bytes:
    """Fetch a remote image URL with strict SSRF validation on every hop and streaming byte cap."""
    import httpx

    from sg_infer.harness.web_search import DEFAULT_USER_AGENT, validate_fetch_url

    current_url, _ = validate_fetch_url(url, resolve_dns_fn=resolve_dns_fn)
    own_client = http_client is None
    client = (
        httpx.Client(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 5.0)),
            headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "image/*"},
        )
        if own_client
        else http_client
    )
    try:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Remote image redirect missing Location header.")
                    next_url = urllib.parse.urljoin(current_url, loc)
                    current_url, _ = validate_fetch_url(next_url, resolve_dns_fn=resolve_dns_fn)
                    continue
                if resp.status_code >= 400:
                    raise ValueError(
                        f"Remote image fetch failed with HTTP {resp.status_code} for {current_url!r}."
                    )
                ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ctype and not ctype.startswith("image/"):
                    raise ValueError(f"Remote URL did not return an image content-type ({ctype!r}).")
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ValueError(f"Remote image exceeds max size of {max_bytes} bytes.")
                if not buf:
                    raise ValueError("Remote image response body was empty.")
                return bytes(buf)
        raise ValueError(f"Too many redirects (>{max_redirects}) fetching remote image.")
    finally:
        if own_client:
            client.close()


def _resolve_openai_image_url(
    url_spec: Any,
    *,
    allow_remote_urls: bool = False,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    resolve_dns_fn: Any | None = None,
    http_client: Any | None = None,
) -> bytes:
    """Resolve an OpenAI ``image_url`` block (``data:image/...;base64,...``, local path, or guarded URL)."""
    raw_url = url_spec.get("url") if isinstance(url_spec, dict) else url_spec
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("image_url must provide a non-empty 'url' string.")
    cleaned = raw_url.strip()
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")) and not cleaned.lower().startswith("data:"):
        raise ValueError("image_url contains disallowed control characters.")

    m = _DATA_IMAGE_URI_RE.match(cleaned)
    if m is not None:
        b64_payload = re.sub(r"\s+", "", m.group(1))
        try:
            raw = base64.b64decode(b64_payload, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Invalid base64 image_url payload: {exc}") from exc
        if not raw:
            raise ValueError("Decoded base64 image_url payload is empty.")
        if len(raw) > max_bytes:
            raise ValueError(f"Decoded image exceeds max size of {max_bytes} bytes.")
        return raw

    if cleaned.lower().startswith("data:"):
        raise ValueError("Unsupported data URI in image_url; expected data:image/<type>;base64,...")

    parsed = urllib.parse.urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()

    if scheme in ("http", "https"):
        from sg_infer.harness.web_search import validate_fetch_url

        # Always run strict SSRF validation FIRST (blocks loopback, private, link-local/metadata).
        validate_fetch_url(cleaned, resolve_dns_fn=resolve_dns_fn)
        if not allow_remote_urls:
            raise ValueError(
                "Remote http(s) image_url fetching is disabled by default; "
                "pass a base64 data:image/...;base64,... URI or local file path."
            )
        return _fetch_validated_remote_image(
            cleaned,
            max_bytes=max_bytes,
            resolve_dns_fn=resolve_dns_fn,
            http_client=http_client,
        )

    if scheme == "file":
        local_path = Path(urllib.parse.unquote(parsed.path)).expanduser()
    elif scheme == "":
        local_path = Path(cleaned).expanduser()
    else:
        raise ValueError(f"Unsupported image_url scheme {scheme!r}.")

    if not local_path.is_file():
        raise FileNotFoundError(f"Image file not found: {local_path}")
    size = local_path.stat().st_size
    if size <= 0:
        raise ValueError(f"Image file is empty: {local_path}")
    if size > max_bytes:
        raise ValueError(f"Image file {local_path} exceeds max size of {max_bytes} bytes.")
    return local_path.read_bytes()


def _extract_images_from_messages(
    messages: Sequence[dict[str, Any]],
    *,
    allow_remote_urls: bool = False,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    resolve_dns_fn: Any | None = None,
    http_client: Any | None = None,
) -> list[bytes]:
    """Extract and validate all OpenAI ``image_url`` blocks from ``messages``."""
    extracted: list[bytes] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image_url":
                extracted.append(
                    _resolve_openai_image_url(
                        item.get("image_url"),
                        allow_remote_urls=allow_remote_urls,
                        max_bytes=max_bytes,
                        resolve_dns_fn=resolve_dns_fn,
                        http_client=http_client,
                    )
                )
    return extracted


def _stringify_content_with_image_placeholders(content: Any) -> str:
    """Render message content preserving ``<|image|>`` slots for every ``image_url`` item."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "text":
                    pieces.append(str(item.get("text", "")))
                elif itype == "image_url":
                    pieces.append("<|image|>")
                elif "content" in item:
                    pieces.append(_stringify_content_with_image_placeholders(item["content"]))
        return "\n".join(p for p in pieces if p)
    return str(content)


def _build_gemma4_multimodal_prompt_inputs(
    request: GenerationRequest,
) -> tuple[str, str | None, bool]:
    """Build ``(prompt_text, system_prompt, raw_prompt)`` for ``NativeMetalEngine.generate_multimodal``."""
    sys_chunks: list[str] = []
    non_sys: list[tuple[str, str]] = []
    for msg in request.messages:
        role = str(msg.get("role", "user"))
        text = _stringify_content_with_image_placeholders(msg.get("content", ""))
        if role == "system":
            if text:
                sys_chunks.append(text)
        else:
            if role == "assistant" and msg.get("tool_calls"):
                tc_strs = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    fn_name = fn.get("name", tc.get("name", ""))
                    fn_args = fn.get("arguments", tc.get("arguments", "{}"))
                    if isinstance(fn_args, dict):
                        fn_args = json.dumps(fn_args, sort_keys=True, separators=(",", ":"))
                    tc_strs.append(
                        f'<tool_call>{{"name":{json.dumps(fn_name)},"arguments":{fn_args}}}</tool_call>'
                    )
                joined = "\n".join(tc_strs)
                text = f"{text}\n{joined}".strip() if text else joined
            non_sys.append((role, text))

    system_body = "\n\n".join(sys_chunks)
    if request.tools:
        tools_json = json.dumps(list(request.tools), sort_keys=True, separators=(",", ":"))
        tools_block = f"\n\n<tools>\n{tools_json}\n</tools>"
        system_body = (system_body + tools_block) if system_body else tools_block.lstrip()

    n_imgs = len(request.images or ())
    if len(non_sys) == 1 and non_sys[0][0] == "user":
        return non_sys[0][1], (system_body or None), False

    # Multi-turn conversation: render canonical Gemma-4 turns with raw_prompt=True
    parts: list[str] = ["<bos>"]
    if system_body:
        parts.append(f"<|turn>system\n{system_body.strip()}<turn|>\n")
    last_user_idx = max((i for i, (r, _) in enumerate(non_sys) if r == "user"), default=-1)
    has_inline = any("<|image|>" in t for _, t in non_sys)
    for idx, (role, text) in enumerate(non_sys):
        turn_role = "model" if role == "assistant" else "user"
        body = text.strip()
        if idx == last_user_idx and n_imgs > 0 and not has_inline:
            body = ("<|image|>" * n_imgs) + body
        parts.append(f"<|turn>{turn_role}\n{body}<turn|>\n")
    parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts), None, True


def _can_load_native_metal_pretrained_dir(model_path: str | Path) -> tuple[bool, str]:
    """Check (pure-CPU JSON only) whether ``model_path`` can stream directly via ``NativeMetalEngine.from_pretrained``."""
    p = Path(model_path).expanduser()
    cfg_file = p / "config.json"
    if not p.is_dir() or not cfg_file.is_file():
        return False, ""
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False, ""
    if not isinstance(cfg, dict):
        return False, ""
    from sg_infer.engine.native_metal import resolve_native_arch

    adapter = resolve_native_arch(cfg)
    if adapter is None or not adapter.can_load_config(cfg):
        return False, ""
    mtype = str(
        cfg.get("model_type")
        or (cfg.get("text_config") or {}).get("model_type")
        or ""
    ).lower()
    return True, mtype


def parse_assistant_output(raw_text: str) -> tuple[str, str | None, list[ToolCallResult]]:
    """Extract ``<think>`` reasoning, XML_ATEM/JSON tool calls, and clean assistant text."""
    reasoning_parts: list[str] = []

    def _collect_think(m: re.Match[str]) -> str:
        reasoning_parts.append(m.group(1).strip())
        return ""

    without_think = _THINK_BLOCK_RE.sub(_collect_think, raw_text)
    tool_calls, _ = extract_completed_tool_calls(without_think)

    cleaned = without_think
    for tc in tool_calls:
        if tc.raw_text:
            cleaned = cleaned.replace(tc.raw_text, "", 1)
    cleaned = _ATEM_WRAPPER_RE.sub("", cleaned).strip()

    reasoning = "\n".join(p for p in reasoning_parts if p) or None
    return cleaned, reasoning, tool_calls


# --- Normalized Backend Request / Response Contracts ---


@dataclass
class GenerationRequest:
    request_id: str
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    temperature: float = 0.0
    top_p: float = 1.0
    presence_penalty: float = 0.0
    max_tokens: int = 512
    stop: list[str] | None = None
    stream: bool = False
    reasoning_effort: str | None = None
    protocol: str = "openai"  # "openai" | "anthropic"
    images: list[Any] | None = None


@dataclass
class StreamChunk:
    text_delta: str = ""
    reasoning_delta: str = ""
    tool_call_delta: dict[str, Any] | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    raw_delta: str = ""


@dataclass
class GenerationOutput:
    request_id: str
    model: str
    content: str
    reasoning_content: str | None = None
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    telemetry: StepTelemetry | None = None


@runtime_checkable
class InferenceBackend(Protocol):
    """Duck-typed serving backend contract implemented by ``MLXLocalBackend`` and ``MockBackend``."""

    model_id: str
    prefix_cache: RadixPrefixCache
    telemetry: TelemetryRegistry
    prefetcher: SpeculativeToolPrefetcher

    def list_models(self) -> list[dict[str, Any]]: ...
    def generate(self, request: GenerationRequest) -> GenerationOutput: ...
    def stream_generate(self, request: GenerationRequest) -> Iterator[StreamChunk]: ...


class _IncrementalOutputParser:
    """Streams raw model text into separated reasoning, text, and structured tool_call deltas."""

    _TAG_PREFIXES = (
        "<think>",
        "</think>",
        "<|channel>thought\n",
        "<|channel>thought",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_call|>",
        "<atem:function_calls>",
        "</atem:function_calls>",
        "<atem:call>",
        "</atem:call>",
        "<atem:invoke",
        "</atem:invoke>",
        "<invoke",
        "</invoke>",
        "<tool_call>",
        "</tool_call>",
    )

    def __init__(self, *, initial_in_think: bool = False) -> None:
        self._buf = ""
        self._in_think = bool(initial_in_think)
        self._strip_leading_think_nl = bool(initial_in_think)
        self._in_tool = False
        self._tool_buf = ""
        self._tool_index = 0
        self.completed_tool_calls: list[ToolCallResult] = []

    def _trailing_partial_tag_len(self, text: str) -> int:
        max_len = max(len(p) for p in self._TAG_PREFIXES)
        start = max(0, len(text) - max_len)
        pos = text.find("<", start)
        while pos != -1:
            tail = text[pos:]
            for pref in self._TAG_PREFIXES:
                if pref.startswith(tail) and len(tail) < len(pref):
                    return len(tail)
            pos = text.find("<", pos + 1)
        return 0

    def feed(self, delta: str) -> list[StreamChunk]:
        if not delta:
            return []
        self._buf += delta
        chunks: list[StreamChunk] = []

        while self._buf:
            if self._in_tool:
                end_tag = None
                for candidate in (
                    "</atem:invoke>",
                    "</invoke>",
                    "</tool_call>",
                    "<tool_call|>",
                    "<|tool_call|>",
                ):
                    pos = self._buf.find(candidate)
                    if pos != -1 and (end_tag is None or pos < end_tag[0]):
                        end_tag = (pos, candidate)
                if end_tag is None:
                    hold = self._trailing_partial_tag_len(self._buf)
                    take = len(self._buf) - hold
                    if take <= 0:
                        break
                    self._tool_buf += self._buf[:take]
                    self._buf = self._buf[take:]
                    break
                pos, cand = end_tag
                end_idx = pos + len(cand)
                self._tool_buf += self._buf[:end_idx]
                self._buf = self._buf[end_idx:]
                self._in_tool = False
                calls, _ = extract_completed_tool_calls(
                    self._tool_buf, call_counter_start=self._tool_index
                )
                if not calls:
                    from sg_infer.harness.tool_protocol import extract_universal_tool_calls

                    _, uni_calls = extract_universal_tool_calls(self._tool_buf)
                    calls = [
                        ToolCallResult(
                            id=pc.id or f"call_{self._tool_index + i}",
                            name=pc.name,
                            arguments=dict(pc.arguments),
                            dialect=pc.dialect,
                        )
                        for i, pc in enumerate(uni_calls)
                    ]
                self._tool_buf = ""
                for tc in calls:
                    if tc.dialect == "xml_atem" and tc.arguments:
                        unwrapped: dict[str, Any] = {}
                        for k, v in tc.arguments.items():
                            if isinstance(v, str) and len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                                try:
                                    unwrapped[k] = json.loads(v)
                                except json.JSONDecodeError:
                                    unwrapped[k] = v
                            else:
                                unwrapped[k] = v
                        tc.arguments = unwrapped
                    idx = self._tool_index
                    self._tool_index += 1
                    self.completed_tool_calls.append(tc)
                    args_str = json.dumps(tc.arguments, separators=(",", ":"), sort_keys=True)
                    # Emit header delta + argument deltas (real incremental streaming!)
                    chunks.append(
                        StreamChunk(
                            tool_call_delta={
                                "index": idx,
                                "id": tc.id,
                                "name": tc.name,
                                "arguments_delta": "",
                                "arguments_obj": tc.arguments,
                                "is_start": True,
                            }
                        )
                    )
                    step = max(12, len(args_str) // 3)
                    for i in range(0, max(len(args_str), 1), step):
                        part = args_str[i : i + step]
                        if part:
                            chunks.append(
                                StreamChunk(
                                    tool_call_delta={
                                        "index": idx,
                                        "id": tc.id,
                                        "name": tc.name,
                                        "arguments_delta": part,
                                        "is_start": False,
                                    }
                                )
                            )
                continue

            if self._in_think:
                if self._strip_leading_think_nl:
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                        self._strip_leading_think_nl = False
                        if not self._buf:
                            break
                    else:
                        self._strip_leading_think_nl = False
                end_think: tuple[int, str] | None = None
                for close_tag in ("</think>", "<channel|>"):
                    p = self._buf.find(close_tag)
                    if p != -1 and (end_think is None or p < end_think[0]):
                        end_think = (p, close_tag)
                if end_think is not None:
                    pos, close_tag = end_think
                    if pos > 0:
                        chunks.append(StreamChunk(reasoning_delta=self._buf[:pos]))
                    self._buf = self._buf[pos + len(close_tag) :]
                    self._in_think = False
                    continue
                hold = self._trailing_partial_tag_len(self._buf)
                take = len(self._buf) - hold
                if take > 0:
                    chunks.append(StreamChunk(reasoning_delta=self._buf[:take]))
                    self._buf = self._buf[take:]
                break

            # Normal text mode: look for earliest control tag
            earliest: tuple[int, str] | None = None
            for tag in (
                "<think>",
                "<|channel>thought\n",
                "<|channel>thought",
                "<channel|>",
                "<|tool_call>",
                "<atem:function_calls>",
                "</atem:function_calls>",
                "<atem:call>",
                "</atem:call>",
                "<atem:invoke",
                "<invoke",
                "<tool_call>",
            ):
                p = self._buf.find(tag)
                if p != -1 and (earliest is None or p < earliest[0]):
                    earliest = (p, tag)

            if earliest is None:
                hold = self._trailing_partial_tag_len(self._buf)
                take = len(self._buf) - hold
                if take > 0:
                    chunks.append(StreamChunk(text_delta=self._buf[:take]))
                    self._buf = self._buf[take:]
                break

            pos, tag = earliest
            if pos > 0:
                chunks.append(StreamChunk(text_delta=self._buf[:pos]))
                self._buf = self._buf[pos:]

            if tag in ("<think>", "<|channel>thought\n", "<|channel>thought"):
                self._buf = self._buf[len(tag) :]
                self._in_think = True
                self._strip_leading_think_nl = tag == "<|channel>thought"
            elif tag in (
                "<channel|>",
                "<atem:function_calls>",
                "</atem:function_calls>",
                "<atem:call>",
                "</atem:call>",
            ):
                self._buf = self._buf[len(tag) :]
            else:
                self._in_tool = True
                self._tool_buf = ""

        return chunks

    def flush(self) -> list[StreamChunk]:
        chunks: list[StreamChunk] = []
        if self._buf:
            if self._in_think:
                chunks.append(StreamChunk(reasoning_delta=self._buf))
            elif not self._in_tool:
                chunks.append(StreamChunk(text_delta=self._buf))
            self._buf = ""
        return chunks


# --- MockBackend (deterministic, fast, exercises real PrefixCache + Telemetry + Prefetcher) ---


class MockBackend:
    """Fast deterministic backend exercising real RadixPrefixCache, Telemetry, and ToolPrefetcher."""

    def __init__(
        self,
        model_id: str = "muse-glimmer-1.5-30b",
        *,
        prefix_cache: RadixPrefixCache | None = None,
        telemetry: TelemetryRegistry | None = None,
        prefetcher: SpeculativeToolPrefetcher | None = None,
        block_size: int = 256,
        tool_dialect: Literal["xml_atem", "json"] = "xml_atem",
        responder: Callable[[GenerationRequest], str] | None = None,
        token_delay_ms: float = 0.0,
        simulated_model_bytes: int = 16 * 1024**3,
        default_presence_penalty: float = 0.0,
    ) -> None:
        self.model_id = model_id
        self.prefix_cache = prefix_cache or RadixPrefixCache(
            block_size=block_size,
            cold_dir=None,
            max_ssd_bytes=0,
        )
        self.telemetry = telemetry or TelemetryRegistry()
        self.prefetcher = prefetcher or SpeculativeToolPrefetcher()
        self.tool_dialect = tool_dialect
        self.responder = responder
        self.token_delay_ms = float(token_delay_ms)
        self.simulated_model_bytes = int(simulated_model_bytes)
        self.default_presence_penalty = float(default_presence_penalty)
        self.active_engine: str = "mock"
        self._created_ts = int(time.time())

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": self.model_id,
                "object": "model",
                "created": self._created_ts,
                "owned_by": "sg-infer",
                "backend": "mock",
            }
        ]

    def _extract_tool_names(self, tools: Sequence[dict[str, Any]] | None) -> list[str]:
        if not tools:
            return []
        names: list[str] = []
        for t in tools:
            if "function" in t and isinstance(t["function"], dict):
                n = t["function"].get("name")
                if n:
                    names.append(str(n))
            elif "name" in t:
                names.append(str(t["name"]))
        return names

    def _format_tool_call(self, name: str, args: dict[str, Any]) -> str:
        if self.tool_dialect == "json":
            payload = json.dumps({"name": name, "arguments": args}, sort_keys=True)
            return f"<tool_call>{payload}</tool_call>"
        params = "".join(
            f'<atem:parameter name="{k}">{v if isinstance(v, str) else json.dumps(v)}</atem:parameter>'
            for k, v in sorted(args.items())
        )
        return f'<atem:invoke name="{name}">{params}</atem:invoke>'

    def _default_response(self, request: GenerationRequest) -> str:
        pieces: list[str] = []
        if request.reasoning_effort and request.reasoning_effort in REASONING_EFFORT_BUDGETS:
            budget = REASONING_EFFORT_BUDGETS[request.reasoning_effort]
            depth = {"low": 1, "medium": 2, "high": 3, "xhigh": 4}[request.reasoning_effort]
            thought = " ".join(
                f"Step {i + 1}: verifying workspace context under effort={request.reasoning_effort} (budget={budget})."
                for i in range(depth)
            )
            pieces.append(f"<think>{thought}</think>\n")

        tool_names = self._extract_tool_names(request.tools)
        tool_choice_none = request.tool_choice == "none"

        # Count tool turns since the last user message
        tool_turns = 0
        last_user_text = ""
        last_tool_text = ""
        for msg in request.messages:
            r = msg.get("role")
            if r == "user":
                tool_turns = 0
                last_user_text = _stringify_message_content(msg.get("content", ""))
            elif r == "tool":
                tool_turns += 1
                last_tool_text = _stringify_message_content(msg.get("content", ""))

        # Extract any file path mentioned in user message for realistic read-only calls
        path_match = re.search(r"(/[A-Za-z0-9._/\-]+)", last_user_text)
        target_path = path_match.group(1) if path_match else str(Path(__file__).resolve().parents[2] / "pyproject.toml")

        if tool_names and not tool_choice_none:
            if tool_turns == 0:
                chosen = "read_file" if "read_file" in tool_names else tool_names[0]
                args = self._default_args_for_tool(chosen, target_path)
                pieces.append(f"Let me inspect the target first.\n{self._format_tool_call(chosen, args)}")
                return "".join(pieces)
            if tool_turns == 1 and len(tool_names) >= 2:
                # Pick a second distinct tool for realistic multi-turn agent smoke testing
                second = next((n for n in tool_names if n != "read_file"), tool_names[1])
                args = self._default_args_for_tool(second, target_path)
                pieces.append(f"Cross-checking with {second}.\n{self._format_tool_call(second, args)}")
                return "".join(pieces)

        if last_tool_text:
            snippet = last_tool_text.strip().replace("\n", " ")[:120]
            pieces.append(
                f"Completed multi-turn inspection ({tool_turns} tool calls). Summary: {snippet}"
            )
        else:
            summary = last_user_text.strip()[:120] or "ready"
            pieces.append(f"Acknowledged by {self.model_id}: {summary}")
        return "".join(pieces)

    @staticmethod
    def _default_args_for_tool(tool_name: str, target_path: str) -> dict[str, Any]:
        if tool_name == "read_file":
            return {"path": target_path}
        if tool_name == "stat_path":
            return {"path": target_path}
        if tool_name == "grep_search":
            return {"pattern": "sg-infer", "path": target_path}
        if tool_name == "glob_files":
            return {"pattern": "*.py", "path": str(Path(__file__).resolve().parents[1])}
        return {"path": target_path}

    def _make_mock_kv_block(self, block_idx: int) -> list[tuple[mx.array, mx.array]]:
        # Small real MLX FP16 arrays so CoW, RAM accounting, and zstd SSD tiering are genuinely exercised
        k = mx.full((1, 2, 4, 8), float(block_idx + 1) * 0.25, dtype=mx.float16)
        v = mx.full((1, 2, 4, 8), float(block_idx + 1) * -0.125, dtype=mx.float16)
        mx.eval(k, v)
        return [(k, v)]

    def stream_generate(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        prompt = render_prompt_canonical(
            request.messages,
            tools=request.tools,
            reasoning_effort=request.reasoning_effort,
        )
        prompt_ids = _deterministic_tokenize(prompt)
        t_prefill_start = time.perf_counter()

        match = self.prefix_cache.match_prefix(prompt_ids)
        n_full_blocks = len(prompt_ids) // self.prefix_cache.block_size
        if n_full_blocks > len(match.kv_blocks):
            blocks = list(match.kv_blocks)
            for idx in range(len(match.kv_blocks), n_full_blocks):
                blocks.append(self._make_mock_kv_block(idx))
            self.prefix_cache.insert_prefix(prompt_ids, blocks)

        prefill_ms = max((time.perf_counter() - t_prefill_start) * 1000.0, 0.05)

        raw_response = (
            self.responder(request) if self.responder is not None else self._default_response(request)
        )
        # Split into realistic small chunks (preserve XML/JSON tags cleanly across chunk boundaries)
        raw_pieces = _MOCK_TOKEN_RE.findall(raw_response)
        max_gen = max(1, int(request.max_tokens))
        truncated = len(raw_pieces) > max_gen
        if truncated:
            raw_pieces = raw_pieces[:max_gen]

        parser = _IncrementalOutputParser()
        t_decode_start = time.perf_counter()
        prev_tok_ts = t_decode_start

        with track_generation(
            model_bytes=self.simulated_model_bytes,
            prompt_tokens=len(prompt_ids),
            cached_prefix_tokens=match.matched_tokens,
        ) as tel:
            tel.prefill_time_ms = prefill_ms
            tel.ttft_ms = prefill_ms

            for piece in raw_pieces:
                if self.token_delay_ms > 0:
                    time.sleep(self.token_delay_ms / 1000.0)
                now = time.perf_counter()
                tel.itl_ms.append((now - prev_tok_ts) * 1000.0)
                prev_tok_ts = now
                tel.generated_tokens += 1
                tel.decode_steps += 1

                # Feed speculative read-only tool prefetcher mid-stream!
                self.prefetcher.feed(request.request_id, piece)

                for out_chunk in parser.feed(piece):
                    out_chunk.raw_delta = piece
                    yield out_chunk

            yield from parser.flush()

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        finish_reason = (
            "tool_calls"
            if parser.completed_tool_calls
            else ("length" if truncated else "stop")
        )
        self.telemetry.record(tel, tag=request.protocol)

        yield StreamChunk(
            finish_reason=finish_reason,
            usage={
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": tel.generated_tokens,
                "cached_tokens": match.matched_tokens,
            },
        )

    def generate(self, request: GenerationRequest) -> GenerationOutput:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

        for chunk in self.stream_generate(request):
            if chunk.reasoning_delta:
                reasoning_parts.append(chunk.reasoning_delta)
            if chunk.text_delta:
                text_parts.append(chunk.text_delta)
            if chunk.tool_call_delta is not None:
                d = chunk.tool_call_delta
                idx = int(d["index"])
                slot = tool_calls_by_idx.setdefault(
                    idx, {"id": d.get("id", f"call_{idx}"), "name": d.get("name", ""), "args": ""}
                )
                if d.get("arguments_delta"):
                    slot["args"] += d["arguments_delta"]
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                usage = chunk.usage

        tool_calls: list[ToolCallResult] = []
        for idx in sorted(tool_calls_by_idx):
            slot = tool_calls_by_idx[idx]
            try:
                parsed_args = json.loads(slot["args"]) if slot["args"] else {}
            except json.JSONDecodeError:
                parsed_args = {"raw": slot["args"]}
            tool_calls.append(
                ToolCallResult(
                    id=slot["id"],
                    name=slot["name"],
                    arguments=parsed_args if isinstance(parsed_args, dict) else {},
                    dialect=self.tool_dialect,
                )
            )

        return GenerationOutput(
            request_id=request.request_id,
            model=request.model or self.model_id,
            content="".join(text_parts).strip(),
            reasoning_content="".join(reasoning_parts).strip() or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cached_tokens=usage["cached_tokens"],
        )


# --- MLXLocalBackend (Full sg-infer Apple Silicon MLX stack + Continuous Batching) ---


def _detect_model_type(model: Any) -> str:
    mtype = getattr(model, "model_type", None)
    if not mtype:
        args = getattr(model, "args", None)
        mtype = getattr(args, "model_type", "") if args is not None else ""
    return str(mtype or "").lower()


def _detect_tool_dialect(model: Any, requested: str = "auto") -> Dialect:
    if requested in ("xml_atem", "json"):
        return requested  # type: ignore[return-value]
    mtype = _detect_model_type(model)
    if "muse_glimmer" in mtype or "muse_spark" in mtype:
        return "xml_atem"
    return "json"


def _concat_kv_items(items: list[Any]) -> Any:
    first = items[0]
    if isinstance(first, mx.array):
        return mx.concatenate(items, axis=-2) if len(items) > 1 else mx.array(first)
    if isinstance(first, tuple):
        return tuple(_concat_kv_items([it[j] for it in items]) for j in range(len(first)))
    return first


def _is_supported_prefix_layer_cache(layer_cache: Any) -> bool:
    """Return ``True`` if ``layer_cache`` is supported by hybrid/compressed prefix block caching."""
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    if isinstance(
        layer_cache,
        (
            TurboQuantFixedKVCache,
            TurboQuantKVCache,
            HippocampalEngramKVCache,
        ),
    ):
        return False
    if isinstance(
        layer_cache,
        (
            KVCache,
            RollbackKVCache,
            RotatingKVCache,
            RollbackRotatingKVCache,
            QuantizedRollbackKVCache,
            KIVIRollbackKVCache,
        ),
    ):
        return True
    keys = getattr(layer_cache, "keys", None)
    values = getattr(layer_cache, "values", None)
    if isinstance(keys, (mx.array, tuple)) and isinstance(values, (mx.array, tuple)):
        return True
    st = getattr(layer_cache, "state", None)
    return (
        st is not None
        and len(st) >= 2
        and isinstance(st[0], (mx.array, tuple))
        and isinstance(st[1], (mx.array, tuple))
    )


def _cache_has_sliding_layers(prompt_cache: Sequence[Any]) -> bool:
    """Return ``True`` if any layer in ``prompt_cache`` is a bounded sliding-window cache."""
    return any(
        isinstance(getattr(c, "max_size", None), int) and getattr(c, "max_size", 0) > 0
        for c in prompt_cache
    )


def _max_cacheable_prefix_tokens(prompt_cache: Sequence[Any], num_tokens: int) -> int:
    """Return max prefix length safely cacheable from ``prompt_cache``.

    For hybrid sliding-window + full-attention models (e.g. Gemma-4-26B with 25 sliding layers
    at ``max_size=1024`` + 5 global layers), cacheable prefix length is governed by the
    **global (full-attention) layers** (``num_tokens``), while sliding-window layers store exact
    trailing ``min(offset, max_size)`` boundary slices/snapshots alongside the cached blocks.
    If ALL layers are sliding-window caches (no global layer), caps at ``min(max_size)``.
    """
    if num_tokens <= 0 or not prompt_cache:
        return 0
    has_global = False
    min_sliding_max: int | None = None
    for layer_cache in prompt_cache:
        if not _is_supported_prefix_layer_cache(layer_cache):
            return 0
        max_size = getattr(layer_cache, "max_size", None)
        if isinstance(max_size, int) and max_size > 0:
            min_sliding_max = max_size if min_sliding_max is None else min(min_sliding_max, max_size)
        else:
            has_global = True
    if has_global:
        return int(num_tokens)
    if min_sliding_max is not None:
        return min(int(num_tokens), min_sliding_max)
    return int(num_tokens)


def _extract_prompt_kv_blocks(
    prompt_cache: Sequence[Any],
    num_tokens: int,
    block_size: int,
) -> list[list[Any]]:
    """Extract prefix KV blocks across full, hybrid sliding-window, quantized, and KIVI caches."""
    cacheable = _max_cacheable_prefix_tokens(prompt_cache, num_tokens)
    if cacheable < block_size:
        return []
    return extract_kv_blocks_from_cache(prompt_cache, cacheable, block_size=block_size)


def _restore_prompt_cache_from_blocks(
    kv_blocks: Sequence[Sequence[Any]],
    cache_factory: Callable[[], list[Any]],
    block_size: int,
) -> list[Any]:
    """Restore cached prefix KV blocks into full, sliding, quantized, or KIVI rollback caches."""
    return restore_cache_from_kv_blocks(
        kv_blocks,
        cache_factory=cache_factory,
        block_size=block_size,
    )


def _restore_compatible_prefix_cache(
    kv_blocks: Sequence[Sequence[Any]],
    matched_tokens: int,
    prompt_len: int,
    cache_factory: Callable[[], list[Any]],
    block_size: int,
) -> tuple[list[Any], int]:
    """Restore prefix blocks when compatible with ``cache_factory()``, handling exact-length trims."""
    caches = cache_factory()
    if not kv_blocks or matched_tokens <= 0:
        return caches, 0
    if not is_kv_blocks_compatible(kv_blocks, caches, block_size=block_size):
        return caches, 0

    eff_blocks = list(kv_blocks)
    eff_matched = int(matched_tokens)
    need_trim_one = eff_matched >= prompt_len and eff_matched > 0
    if need_trim_one:
        # Upstream RotatingKVCache is non-trimmable once offset >= max_size; step back 1 block if needed.
        from mlx_lm.models.cache import RotatingKVCache

        has_untrimmable_rot = any(
            isinstance(c, RotatingKVCache) and eff_matched >= c.max_size for c in caches
        )
        if has_untrimmable_rot:
            eff_blocks = eff_blocks[:-1]
            eff_matched = len(eff_blocks) * block_size
            if not eff_blocks or not is_kv_blocks_compatible(eff_blocks, caches, block_size=block_size):
                return caches, 0
            need_trim_one = False

    restored = restore_cache_from_kv_blocks(
        eff_blocks,
        cache_factory=lambda: caches,
        block_size=block_size,
    )
    if need_trim_one:
        trim_cache(restored, 1)
        eff_matched -= 1
    return restored, eff_matched


def _can_convert_cache_for_batch(prompt_cache: Sequence[Any]) -> bool:
    """Fast O(layers) check that ``prompt_cache`` can be zero-copy converted for ``BatchGenerator``."""
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    for c in prompt_cache:
        if isinstance(c, (KVCache, RollbackKVCache, RotatingKVCache)):
            continue
        if isinstance(c, RollbackRotatingKVCache):
            if c.offset > c.max_size:
                return False
            continue
        if hasattr(c, "merge"):
            continue
        return False
    return True


def _convert_cache_for_batch_generator(prompt_cache: Sequence[Any]) -> list[Any] | None:
    """Zero-copy conversion of rollback KV caches into mlx_lm BatchGenerator-compatible caches."""
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    converted: list[Any] = []
    for c in prompt_cache:
        if isinstance(c, KVCache):
            converted.append(c)
        elif isinstance(c, RollbackKVCache):
            kc = KVCache()
            if c.keys is not None and c.values is not None and c.offset > 0:
                kc.keys = c.keys[:, :, : c.offset, :]
                kc.values = c.values[:, :, : c.offset, :]
                kc.offset = c.offset
            converted.append(kc)
        elif isinstance(c, RotatingKVCache):
            converted.append(c)
        elif isinstance(c, RollbackRotatingKVCache):
            if c.offset > c.max_size:
                return None
            rc = RotatingKVCache(max_size=c.max_size, keep=c.keep)
            if c.keys is not None and c.values is not None and c.offset > 0:
                k, v = c.keys_and_values()
                rc.update_and_fetch(k, v)
            converted.append(rc)
        elif hasattr(c, "merge"):
            converted.append(c)
        else:
            return None
    return converted


class _StreamingSpeculativeOrchestrator(SpeculativeOrchestrator):
    """Streaming extension of ``SpeculativeOrchestrator`` yielding verified/jumped token blocks live."""

    def _verify_with_presence_penalty(
        self,
        *,
        pending_token: int,
        proposal: DraftProposal | None,
        cache: Any,
        temp: float,
        top_p: float,
        presence_penalty: float,
        seen_tokens: set[int],
        eos_set: set[int],
        max_new_tokens: int,
        prefix_tokens: Sequence[int] | None,
        grammar_masks: Sequence[mx.array | None] | None,
        return_hidden: bool,
        tap_layer_indices: Sequence[int] | None,
    ) -> VerificationResult:
        """Exact parallel speculative verification honoring OpenAI `presence_penalty` step-by-step."""
        draft_tokens: list[int] = list(proposal.tokens) if proposal is not None else []
        max_draft = max(0, int(max_new_tokens) - 1)
        if len(draft_tokens) > max_draft:
            draft_tokens = draft_tokens[:max_draft]

        prefix = list(prefix_tokens) if prefix_tokens else []
        verify_start = len(prefix)
        input_seq = prefix + [int(pending_token)] + draft_tokens
        k = len(draft_tokens)

        t0 = time.perf_counter()
        input_arr = mx.array([input_seq], dtype=mx.int32)
        full_logits, full_hidden, full_taps = forward_target(
            self.target_model,
            input_arr,
            cache=cache,
            return_hidden=return_hidden,
            tap_layer_indices=tap_layer_indices,
        )
        v_logits = full_logits[:, verify_start:, :]
        v_hidden = full_hidden[:, verify_start:, :] if full_hidden is not None else None
        p_hidden = (
            full_hidden[:, :verify_start, :]
            if (full_hidden is not None and verify_start > 0)
            else None
        )
        v_taps = [t[:, verify_start:, :] for t in full_taps] if full_taps is not None else None

        eval_items: list[mx.array] = [v_logits]
        if v_hidden is not None:
            eval_items.append(v_hidden)
        if p_hidden is not None:
            eval_items.append(p_hidden)
        if v_taps is not None:
            eval_items.extend(v_taps)
        mx.eval(*eval_items)

        logits_2d = v_logits[0]  # [K + 1, V]
        vocab_size = int(logits_2d.shape[-1])
        sim_seen = set(seen_tokens)
        emitted: list[int] = []
        num_accepted = 0
        hit_eos = False

        def _mask_at(pos: int) -> mx.array | None:
            if grammar_masks is None or pos >= len(grammar_masks):
                return None
            return grammar_masks[pos]

        for j in range(k):
            row_j = _apply_presence_penalty(logits_2d[j], sim_seen, presence_penalty)
            mask_j = _mask_at(j)
            x_j = int(draft_tokens[j])

            if temp <= 0.0:
                pred_j = int(mx.argmax(apply_logit_mask(row_j, mask_j)).item())
                if pred_j == x_j:
                    num_accepted += 1
                    emitted.append(x_j)
                    sim_seen.add(x_j)
                    if x_j in eos_set:
                        hit_eos = True
                        trim_cache(cache, k - num_accepted)
                        break
                    continue
                emitted.append(pred_j)
                sim_seen.add(pred_j)
                hit_eos = pred_j in eos_set
                trim_cache(cache, k - num_accepted)
                break

            p_j = logits_to_probs(row_j, temp=temp, top_p=top_p, mask=mask_j)
            p_x = float(p_j[x_j].item())
            u_val = float(mx.random.uniform(shape=(), dtype=mx.float32).item())
            if u_val < min(1.0, p_x):
                num_accepted += 1
                emitted.append(x_j)
                sim_seen.add(x_j)
                if x_j in eos_set:
                    hit_eos = True
                    trim_cache(cache, k - num_accepted)
                    break
                continue

            one_hot = (mx.arange(vocab_size, dtype=mx.int32) == x_j).astype(mx.float32)
            residual = mx.maximum(p_j - one_hot, 0.0)
            z = float(mx.sum(residual).item())
            resampled = sample_from_probs(residual / z) if z > 1e-12 else sample_from_probs(p_j)
            emitted.append(resampled)
            sim_seen.add(resampled)
            hit_eos = resampled in eos_set
            trim_cache(cache, k - num_accepted)
            break
        else:
            # All K draft tokens accepted (or K == 0): emit bonus/next token from position K
            row_k = _apply_presence_penalty(logits_2d[k], sim_seen, presence_penalty)
            mask_k = _mask_at(k)
            if temp <= 0.0:
                bonus_tok = int(mx.argmax(apply_logit_mask(row_k, mask_k)).item())
            else:
                bonus_tok = sample_from_probs(
                    logits_to_probs(row_k, temp=temp, top_p=top_p, mask=mask_k)
                )
            emitted.append(bonus_tok)
            sim_seen.add(bonus_tok)
            hit_eos = bonus_tok in eos_set

        keep_h = num_accepted if (hit_eos and len(emitted) == num_accepted) else min(num_accepted + 1, k + 1)
        return VerificationResult(
            emitted_tokens=emitted,
            num_drafted=k,
            num_accepted=num_accepted,
            num_rejected=max(0, k - num_accepted),
            accepted_all=(num_accepted == k and k > 0),
            bonus_token=emitted[-1] if emitted else None,
            hit_eos=hit_eos,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            last_hidden=(
                v_hidden[:, keep_h - 1 : keep_h, :]
                if (v_hidden is not None and keep_h > 0)
                else None
            ),
            accepted_hiddens=v_hidden[:, :keep_h, :] if v_hidden is not None else None,
            prefix_hiddens=p_hidden,
            target_hidden_taps=(
                [t[:, :keep_h, :] for t in v_taps] if v_taps is not None else None
            ),
        )

    def stream_generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 128,
        temp: float = 0.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        grammar_controller: Any = None,
        telemetry: StepTelemetry | None = None,
        cache: Any = None,
        eos_token_ids: int | Sequence[int] | set[int] | None = None,
        prefill_step_size: int = 2048,
        prefix_block_size: int | None = None,
        on_prefix_boundary: Callable[[Any], None] | None = None,
        on_prefill_complete: Callable[[Any], None] | None = None,
        should_yield_to_batch: Callable[[Any], bool] | None = None,
    ) -> Iterator[tuple[list[int], dict[str, Any]]]:
        """Yield ``(emitted_token_ids, meta)`` incrementally after prefill and every spec/jump step."""
        prompt = [int(t) for t in prompt_tokens]
        eos_set = _normalize_eos(eos_token_ids) if eos_token_ids is not None else set(self.default_eos)
        tel = telemetry if telemetry is not None else StepTelemetry()
        tel.prompt_tokens = len(prompt)

        if max_tokens <= 0 or not prompt:
            return

        if cache is None:
            cache = make_rollback_cache(self.target_model)
        cached_prefix = cache_offset(cache)
        tel.cached_prefix_tokens = cached_prefix

        if self.suffix_drafter is not None:
            self.suffix_drafter.seed(prompt)
        if self._neural_kind == "mtp":
            self.neural_drafter.reset_cache()
        elif self._neural_kind == "small_model":
            self.neural_drafter.reset()

        need_hidden = self._neural_kind == "mtp"
        need_taps = self._neural_kind == "dflash"
        tap_indices = self.tap_layer_indices if need_taps else None

        # 1. Chunked Target Prompt Prefill (only uncached suffix; caps transient Metal activation spikes!)
        t_prefill0 = time.perf_counter()
        active_prompt = prompt[cached_prefix:] if cached_prefix < len(prompt) else prompt[-1:]
        eff_step = max(1, int(prefill_step_size))

        # On hybrid sliding-window caches, stop a chunk cleanly at the last full prefix block boundary
        # so sliding-window layers hold their exact trailing window when prefix blocks are extracted.
        chunk_plan: list[tuple[int, int, bool]] = []
        last_block_end = (
            (len(prompt) // int(prefix_block_size)) * int(prefix_block_size)
            if (prefix_block_size is not None and prefix_block_size > 0)
            else 0
        )
        need_boundary_split = (
            on_prefix_boundary is not None
            and isinstance(cache, (list, tuple))
            and _cache_has_sliding_layers(cache)
            and cached_prefix < last_block_end < len(prompt)
        )
        if need_boundary_split:
            split_rel = last_block_end - cached_prefix
            for c0 in range(0, split_rel, eff_step):
                c1 = min(split_rel, c0 + eff_step)
                chunk_plan.append((c0, c1, c1 == split_rel))
            for c0 in range(split_rel, len(active_prompt), eff_step):
                c1 = min(len(active_prompt), c0 + eff_step)
                chunk_plan.append((c0, c1, False))
        else:
            for c0 in range(0, len(active_prompt), eff_step):
                c1 = min(len(active_prompt), c0 + eff_step)
                chunk_plan.append((c0, c1, False))

        p_logits: mx.array | None = None
        p_hidden_chunks: list[mx.array] = []
        p_taps_accum: list[mx.array] | None = None
        boundary_cb_fired = False

        for idx_c, (c0, c1, is_boundary) in enumerate(chunk_plan):
            is_last = idx_c == (len(chunk_plan) - 1)
            chunk_arr = mx.array([active_prompt[c0:c1]], dtype=mx.int32)
            c_logits, c_hidden, c_taps = forward_target(
                self.target_model,
                chunk_arr,
                cache=cache,
                return_hidden=need_hidden,
                tap_layer_indices=tap_indices,
            )
            if need_hidden and c_hidden is not None:
                p_hidden_chunks.append(c_hidden)
            if need_taps and c_taps is not None:
                p_taps_accum = self._append_taps(p_taps_accum, c_taps)

            if is_last:
                p_logits = c_logits
                eval_items: list[mx.array] = [p_logits[0, -1, :]]
                if p_hidden_chunks:
                    eval_items.extend(p_hidden_chunks)
                if p_taps_accum is not None:
                    eval_items.extend(p_taps_accum)
                mx.eval(*eval_items)
                eval_kv_state(cache)
            else:
                # Materialize updated KV cache state between chunks (skips lm_head eval on intermediate chunks!)
                eval_kv_state(cache)
                if need_hidden and c_hidden is not None:
                    mx.eval(c_hidden)
                if need_taps and p_taps_accum is not None:
                    mx.eval(*p_taps_accum)
                # Prevent O(N^2 / step) Metal buffer pool fragmentation across concatenated KV chunks
                mx.clear_cache()
                if kv_block_nbytes(cache) == 0:
                    mx.eval(c_logits)
                del c_logits

            if is_boundary and on_prefix_boundary is not None and not boundary_cb_fired:
                on_prefix_boundary(cache)
                boundary_cb_fired = True

        assert p_logits is not None
        last_logits = p_logits[0, -1, :]
        p_hidden = (
            p_hidden_chunks[0]
            if len(p_hidden_chunks) == 1
            else (mx.concatenate(p_hidden_chunks, axis=1) if p_hidden_chunks else None)
        )
        p_taps = p_taps_accum
        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
        tel.prefill_time_ms = prefill_ms
        tel.ttft_ms = prefill_ms

        if on_prefill_complete is not None:
            on_prefill_complete(cache)

        vocab_size = int(last_logits.shape[-1])
        mask0 = _grammar_token_mask(grammar_controller, vocab_size)
        if temp <= 0.0:
            pending = int(mx.argmax(apply_logit_mask(last_logits, mask0)).item())
        else:
            pending = sample_from_probs(
                logits_to_probs(last_logits, temp=temp, top_p=top_p, mask=mask0)
            )

        generated_count = 1
        full_sequence: list[int] = prompt + [pending]
        seen_tokens: set[int] = {pending}
        tel.decode_steps = 1
        _grammar_advance(grammar_controller, pending)
        if self.suffix_drafter is not None:
            self.suffix_drafter.update([pending])

        yield ([pending], {"is_first": True, "pending": pending, "cache": cache})
        if pending in eos_set or generated_count >= max_tokens:
            return

        last_hidden: mx.array | None = None
        if need_hidden and p_hidden is not None:
            self.neural_drafter.prefill(p_hidden, active_prompt)
            last_hidden = p_hidden[:, -1:, :]

        dflash_taps: list[mx.array] | None = None
        if need_taps:
            if p_taps is not None:
                dflash_taps = self._append_taps(None, p_taps)
            elif p_hidden is not None:
                dflash_taps = [p_hidden[:, -128:, :]]

        queued_prefix: list[int] = []

        # 2. Main Streaming Speculative + Grammar Jump-Forward Loop
        t_dec0 = time.perf_counter()
        while generated_count < max_tokens and pending not in eos_set:
            if (
                should_yield_to_batch is not None
                and not queued_prefix
                and grammar_controller is None
                and should_yield_to_batch(cache)
            ):
                yield (
                    [],
                    {
                        "handoff_to_batch": True,
                        "pending": pending,
                        "cache": cache,
                        "generated_count": generated_count,
                    },
                )
                return

            t_step0 = time.perf_counter()

            # Step A: Grammar Jump-Forward (0 target forward passes!)
            if grammar_controller is not None:
                forced = _grammar_jump_forward(grammar_controller)
                if forced:
                    remaining = max_tokens - generated_count
                    applied: list[int] = []
                    for tok in forced[:remaining]:
                        applied.append(tok)
                        _grammar_advance(grammar_controller, tok)
                        if tok in eos_set:
                            break
                    if applied:
                        tel.jump_forward_tokens += len(applied)
                        generated_count += len(applied)
                        full_sequence.extend(applied)
                        seen_tokens.update(applied)
                        if self.suffix_drafter is not None:
                            self.suffix_drafter.update(applied)
                        queued_prefix.append(pending)
                        queued_prefix.extend(applied[:-1])
                        pending = applied[-1]
                        yield (applied, {"tier": "jump", "pending": pending, "cache": cache})
                        if generated_count >= max_tokens or pending in eos_set:
                            break

            remaining = max_tokens - generated_count
            if remaining <= 0:
                break

            # Step B: Adaptive draft length K* via M5 Pro RidgeAdaptiveController
            max_allowed_k = min(self.max_spec_tokens, remaining - 1)
            k_budget = min(self.controller.next_k(), max_allowed_k) if max_allowed_k > 0 else 0

            # Step C: Cascade Drafting (Tier 0: Suffix -> Tier 1: Neural)
            proposal: DraftProposal | None = None
            is_parallel_draft = True

            if k_budget > 0 and self.suffix_drafter is not None:
                suf_prop = self.suffix_drafter.propose(full_sequence, max_draft=k_budget)
                if len(suf_prop.tokens) >= self.min_suffix_draft:
                    if grammar_controller is not None:
                        valid_toks = _grammar_validate_prefix(
                            grammar_controller, suf_prop.tokens, vocab_size
                        )
                        suf_prop = DraftProposal(
                            tokens=valid_toks,
                            draft_probs=None,
                            tier=suf_prop.tier,
                            draft_time_ms=suf_prop.draft_time_ms,
                        )
                    if len(suf_prop.tokens) >= self.min_suffix_draft:
                        proposal = suf_prop
                        is_parallel_draft = True

            if proposal is None and k_budget > 0 and self.neural_drafter is not None and not queued_prefix:
                if self._neural_kind == "dflash" and dflash_taps is not None:
                    def _dflash_mask(pos_i: int, _row: mx.array) -> mx.array | None:
                        if grammar_controller is None or pos_i > 0:
                            return None
                        return _grammar_token_mask(grammar_controller, vocab_size)

                    proposal = self.neural_drafter.propose_block(
                        last_token=pending,
                        target_hidden_taps=dflash_taps,
                        block_size=k_budget,
                        temp=temp,
                        top_p=top_p,
                        grammar_mask_fn=_dflash_mask if grammar_controller is not None else None,
                    )
                    is_parallel_draft = True
                elif self._neural_kind == "mtp" and last_hidden is not None:
                    def _mtp_mask(pos_i: int, shortlist_ids: mx.array) -> mx.array | None:
                        if grammar_controller is None or pos_i > 0:
                            return None
                        full_m = _grammar_token_mask(grammar_controller, vocab_size)
                        return full_m[shortlist_ids] if full_m is not None else None

                    proposal = self.neural_drafter.propose(
                        last_hidden=last_hidden,
                        last_token=pending,
                        max_draft=k_budget,
                        temp=temp,
                        top_p=top_p,
                        grammar_mask_fn=_mtp_mask if grammar_controller is not None else None,
                        eos_token_ids=eos_set,
                    )
                    is_parallel_draft = isinstance(self.neural_drafter, L2MicroDrafter)
                elif self._neural_kind == "small_model":
                    proposal = self.neural_drafter.propose(
                        full_sequence=full_sequence,
                        max_draft=k_budget,
                        temp=temp,
                        top_p=top_p,
                        eos_token_ids=eos_set,
                        grammar_controller=grammar_controller,
                    )
                    is_parallel_draft = False
                elif self._neural_kind == "custom":
                    proposal = self.neural_drafter.propose(
                        full_sequence,
                        k_budget,
                        temp=temp,
                        top_p=top_p,
                    )
                    is_parallel_draft = False

            # Step D: Parallel Target Verification
            draft_toks = proposal.tokens if proposal is not None else []
            v_masks = self._build_verify_grammar_masks(grammar_controller, draft_toks, vocab_size)
            verify_prefix = queued_prefix if queued_prefix else None
            queued_prefix = []

            if presence_penalty != 0.0:
                vres = self._verify_with_presence_penalty(
                    pending_token=pending,
                    proposal=proposal,
                    cache=cache,
                    temp=temp,
                    top_p=top_p,
                    presence_penalty=presence_penalty,
                    seen_tokens=seen_tokens,
                    eos_set=eos_set,
                    max_new_tokens=remaining,
                    prefix_tokens=verify_prefix,
                    grammar_masks=v_masks,
                    return_hidden=need_hidden,
                    tap_layer_indices=tap_indices,
                )
            else:
                vres = self.verifier.verify(
                    pending_token=pending,
                    proposal=proposal,
                    cache=cache,
                    temp=temp,
                    top_p=top_p,
                    eos_token_ids=eos_set,
                    max_new_tokens=remaining,
                    prefix_tokens=verify_prefix,
                    grammar_masks=v_masks,
                    return_hidden=need_hidden,
                    tap_layer_indices=tap_indices,
                )

            tier = proposal.tier if (proposal is not None and vres.num_drafted > 0) else "target_ar"
            draft_ms = proposal.draft_time_ms if proposal is not None else 0.0
            self.controller.observe(
                num_drafted=vres.num_drafted,
                num_accepted=vres.num_accepted,
                verify_time_ms=vres.verify_time_ms,
                draft_time_ms=draft_ms,
                parallel_draft=is_parallel_draft,
            )

            tel.decode_steps += 1
            tel.spec_draft_tokens += vres.num_drafted
            tel.spec_accepted_tokens += vres.num_accepted

            emitted = vres.emitted_tokens
            if not emitted:
                break

            generated_count += len(emitted)
            full_sequence.extend(emitted)
            seen_tokens.update(emitted)
            for tok in emitted:
                _grammar_advance(grammar_controller, tok)
            if self.suffix_drafter is not None:
                self.suffix_drafter.update(emitted)

            if self._neural_kind == "small_model" and tier == "small_model":
                self.neural_drafter.sync_after_verify(vres.num_accepted)
            elif self._neural_kind == "mtp" and last_hidden is not None:
                if verify_prefix and vres.prefix_hiddens is not None:
                    acc_seq = list(verify_prefix) + [pending] + draft_toks[: vres.num_accepted]
                    combined_h = (
                        mx.concatenate([vres.prefix_hiddens, vres.accepted_hiddens], axis=1)
                        if vres.accepted_hiddens is not None
                        else vres.prefix_hiddens
                    )
                    self.neural_drafter.sync_accepted(
                        prev_hidden=last_hidden,
                        accepted_tokens=acc_seq,
                        target_hiddens=combined_h,
                    )
                else:
                    acc_seq = [pending] + draft_toks[: vres.num_accepted]
                    self.neural_drafter.sync_accepted(
                        prev_hidden=last_hidden,
                        accepted_tokens=acc_seq,
                        target_hiddens=vres.accepted_hiddens,
                    )
                if vres.last_hidden is not None:
                    last_hidden = vres.last_hidden
            elif self._neural_kind == "dflash" and vres.target_hidden_taps is not None:
                dflash_taps = self._append_taps(dflash_taps, vres.target_hidden_taps)

            step_ms = (time.perf_counter() - t_step0) * 1000.0
            per_tok_itl = step_ms / max(1, len(emitted))
            tel.itl_ms.extend([per_tok_itl] * len(emitted))

            pending = emitted[-1]
            yield (emitted, {"tier": tier, "pending": pending, "cache": cache})
            if vres.hit_eos or pending in eos_set:
                break

        tel.decode_time_ms = max((time.perf_counter() - t_dec0) * 1000.0, 0.05)


@dataclass
class _GPUJob:
    request: GenerationRequest
    out_queue: queue.Queue[StreamChunk | BaseException | None]
    batch_eligible: bool = True
    submitted_at: float = field(default_factory=time.perf_counter)
    active_kv_mode: str = "rollback"
    prefill_step_size: int = 2048


@dataclass
class _ActiveBatchSlot:
    job: _GPUJob
    prompt_ids: list[int]
    matched_tokens: int
    detok: Any
    parser: _IncrementalOutputParser
    telemetry: StepTelemetry
    stop_seqs: list[str]
    t_start: float
    t_decode_start: float
    prev_tok_ts: float
    first_token_seen: bool
    prompt_cached: bool
    hit_stop: bool = False
    promoted_from_spec: bool = False
    text_tail: str = ""


class BatchScheduler:
    """Continuous batching scheduler for Apple Silicon MLX via ``mlx_lm.generate.BatchGenerator``.

    Steps multiple concurrent unconstrained requests in parallel on the single Metal GPU worker
    thread while sharing ``RadixPrefixCache`` KV blocks across both ``C=1`` speculative requests
    and ``C>1`` batched requests.
    """

    def __init__(self, max_batch_size: int = 4) -> None:
        self.max_batch_size = max(1, int(max_batch_size))
        self._lock = threading.Lock()
        self._batches_executed = 0
        self._batched_requests = 0
        self._single_spec_requests = 0
        self._promotions_to_batch = 0
        self._peak_active_batch_size = 0
        self._total_batched_tokens = 0

    def record_single_request(self) -> None:
        with self._lock:
            self._single_spec_requests += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_batch_size": self.max_batch_size,
                "batches_executed": self._batches_executed,
                "batched_requests": self._batched_requests,
                "single_spec_requests": self._single_spec_requests,
                "promotions_to_batch": self._promotions_to_batch,
                "peak_active_batch_size": self._peak_active_batch_size,
                "total_batched_tokens": self._total_batched_tokens,
            }

    def run_continuous_batch(
        self,
        backend: MLXLocalBackend,
        initial_jobs: list[_GPUJob],
        *,
        promoted_slot: tuple[_ActiveBatchSlot, int, list[Any], int] | None = None,
        pull_more_jobs: Callable[[int], list[_GPUJob]] | None = None,
    ) -> None:
        """Execute a live continuous batch until all active and newly admitted eligible jobs complete."""
        from mlx_lm.generate import BatchGenerator, StopSequences
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        eos_ids = backend._eos_ids
        stop_tokens = [[eid] for eid in sorted(eos_ids)] if eos_ids else None
        default_stop_seq = StopSequences(stop_tokens)

        eff_prefill_step = (
            min(j.prefill_step_size for j in initial_jobs)
            if initial_jobs
            else backend.effective_prefill_step_size()
        )
        bg = BatchGenerator(
            backend.model,
            max_tokens=512,
            stop_tokens=stop_tokens,
            completion_batch_size=self.max_batch_size,
            prefill_batch_size=self.max_batch_size,
            prefill_step_size=eff_prefill_step,
            stream=mx.default_stream(mx.gpu),
        )
        active: dict[int, _ActiveBatchSlot] = {}
        with self._lock:
            self._batches_executed += 1
            if promoted_slot is not None:
                self._promotions_to_batch += 1

        def _admit_new_job(job: _GPUJob) -> None:
            req = job.request
            prompt_ids = backend._encode_prompt(req)
            if not prompt_ids:
                prompt_ids = [0]

            t0 = time.perf_counter()
            match = backend.prefix_cache.match_prefix(prompt_ids)
            cache, matched_tokens = _restore_compatible_prefix_cache(
                match.kv_blocks,
                match.matched_tokens,
                len(prompt_ids),
                cache_factory=lambda: make_prompt_cache(backend.model),
                block_size=backend.prefix_cache.block_size,
            )

            suffix_ids = prompt_ids[matched_tokens:]
            if not suffix_ids:
                suffix_ids = prompt_ids[-1:]

            sampler = make_sampler(temp=float(req.temperature), top_p=float(req.top_p))
            lp_list = (
                [[_make_presence_penalty_processor(float(req.presence_penalty), len(suffix_ids))]]
                if req.presence_penalty != 0.0
                else None
            )
            uids = bg.insert(
                [suffix_ids],
                max_tokens=[max(1, int(req.max_tokens))],
                caches=[cache],
                samplers=[sampler],
                logits_processors=lp_list,
                stop_sequences=[default_stop_seq],
            )
            uid = uids[0]
            tel = StepTelemetry(
                prompt_tokens=len(prompt_ids),
                cached_prefix_tokens=matched_tokens,
                model_bytes_per_pass=backend.model_bytes,
            )
            active[uid] = _ActiveBatchSlot(
                job=job,
                prompt_ids=prompt_ids,
                matched_tokens=matched_tokens,
                detok=backend._new_detokenizer(),
                parser=_IncrementalOutputParser(
                    initial_in_think=backend._prompt_ends_in_thought(prompt_ids)
                ),
                telemetry=tel,
                stop_seqs=list(req.stop or []),
                t_start=t0,
                t_decode_start=t0,
                prev_tok_ts=t0,
                first_token_seen=False,
                prompt_cached=False,
                promoted_from_spec=False,
            )
            with self._lock:
                self._batched_requests += 1
                if len(active) > self._peak_active_batch_size:
                    self._peak_active_batch_size = len(active)

        def _finalize_slot(
            slot: _ActiveBatchSlot,
            raw_finish: str | None,
            prompt_cache: list[Any] | None,
        ) -> None:
            req = slot.job.request
            tel = slot.telemetry
            if prompt_cache is not None and not slot.prompt_cached:
                full_blocks = _extract_prompt_kv_blocks(
                    prompt_cache,
                    len(slot.prompt_ids),
                    block_size=backend.prefix_cache.block_size,
                )
                if full_blocks:
                    backend.prefix_cache.insert_prefix(slot.prompt_ids, full_blocks)
                slot.prompt_cached = True

            if slot.detok is not None:
                slot.detok.finalize()
                if slot.detok.last_segment:
                    tail = str(slot.detok.last_segment)
                    backend.prefetcher.feed(req.request_id, tail)
                    for chunk in slot.parser.feed(tail):
                        slot.job.out_queue.put(chunk)

            for chunk in slot.parser.flush():
                slot.job.out_queue.put(chunk)

            now = time.perf_counter()
            if not slot.first_token_seen:
                tel.prefill_time_ms = max((now - slot.t_start) * 1000.0, 0.05)
                tel.ttft_ms = tel.prefill_time_ms
            tel.decode_time_ms = max((now - slot.t_decode_start) * 1000.0, 0.05)
            tel.peak_memory_bytes = max(tel.peak_memory_bytes, int(mx.get_peak_memory()))

            if slot.parser.completed_tool_calls:
                finish_reason = "tool_calls"
            elif raw_finish == "length" or tel.generated_tokens >= int(req.max_tokens):
                finish_reason = "length"
            else:
                finish_reason = "stop"

            backend.telemetry.record(tel, tag=req.protocol)
            slot.job.out_queue.put(
                StreamChunk(
                    finish_reason=finish_reason,
                    usage={
                        "prompt_tokens": len(slot.prompt_ids),
                        "completion_tokens": tel.generated_tokens,
                        "cached_tokens": slot.matched_tokens,
                    },
                )
            )
            slot.job.out_queue.put(None)

        try:
            mx.reset_peak_memory()
            if promoted_slot is not None:
                slot, pending_tok, batch_cache, remaining_toks = promoted_slot
                req = slot.job.request
                sampler = make_sampler(temp=float(req.temperature), top_p=float(req.top_p))
                uids = bg.insert(
                    [[int(pending_tok)]],
                    max_tokens=[max(1, int(remaining_toks))],
                    caches=[batch_cache],
                    samplers=[sampler],
                    stop_sequences=[default_stop_seq],
                )
                active[uids[0]] = slot
                with self._lock:
                    self._batched_requests += 1
                    if len(active) > self._peak_active_batch_size:
                        self._peak_active_batch_size = len(active)

            for job in initial_jobs:
                _admit_new_job(job)

            while active:
                # Continuous admission: fill any free slots up to max_batch_size
                if pull_more_jobs is not None and len(active) < self.max_batch_size:
                    new_jobs = pull_more_jobs(self.max_batch_size - len(active))
                    for nj in new_jobs:
                        _admit_new_job(nj)

                p_resps, g_resps = bg.next()
                if not p_resps and not g_resps:
                    break

                now = time.perf_counter()
                stop_remove_uids: list[int] = []

                for resp in g_resps:
                    slot = active.get(resp.uid)
                    if slot is None:
                        continue
                    req = slot.job.request
                    tel = slot.telemetry
                    tok_id = int(resp.token)

                    if not slot.first_token_seen:
                        slot.first_token_seen = True
                        tel.prefill_time_ms = (now - slot.t_start) * 1000.0
                        tel.ttft_ms = tel.prefill_time_ms
                        slot.t_decode_start = now
                        slot.prev_tok_ts = now
                    else:
                        tel.itl_ms.append((now - slot.prev_tok_ts) * 1000.0)
                        slot.prev_tok_ts = now

                    is_eos = tok_id in eos_ids
                    if not is_eos:
                        tel.generated_tokens += 1
                        tel.decode_steps += 1
                        with self._lock:
                            self._total_batched_tokens += 1
                        if backend.ane_drafter is not None:
                            backend.ane_drafter.observe([tok_id])

                        if slot.detok is not None:
                            slot.detok.add_token(tok_id)
                            piece = str(slot.detok.last_segment)
                        else:
                            piece = backend.tokenizer.decode([tok_id])

                        if piece:
                            backend.prefetcher.feed(req.request_id, piece)
                            for chunk in slot.parser.feed(piece):
                                chunk.raw_delta = piece
                                slot.job.out_queue.put(chunk)
                            if slot.stop_seqs:
                                slot.text_tail = (slot.text_tail + piece)[-128:]
                                if any(s in slot.text_tail for s in slot.stop_seqs):
                                    slot.hit_stop = True

                    if resp.finish_reason is not None:
                        active.pop(resp.uid, None)
                        _finalize_slot(slot, resp.finish_reason, resp.prompt_cache)
                    elif slot.hit_stop:
                        stop_remove_uids.append(resp.uid)

                if stop_remove_uids:
                    removed_caches = bg.remove(stop_remove_uids, return_prompt_caches=True)
                    for uid in stop_remove_uids:
                        slot = active.pop(uid, None)
                        if slot is not None:
                            _finalize_slot(slot, "stop", removed_caches.get(uid))

            # Cleanly finalize any stranded slots if generator exited early
            for uid in list(active.keys()):
                slot = active.pop(uid)
                _finalize_slot(slot, "stop", None)
        except BaseException as exc:  # noqa: BLE001 - propagate errors cleanly to every waiting HTTP stream
            for slot in list(active.values()):
                slot.job.out_queue.put(exc)
                slot.job.out_queue.put(None)
            active.clear()
        finally:
            bg.close()


class MLXLocalBackend:
    """Full Apple Silicon MLX backend with fused fast decoders, RollbackKVCache, RadixPrefixCache,
    SpeculativeOrchestrator, llguidance JumpForward grammar, and Continuous Batching."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        engine_config: EngineConfig | None = None,
        prefix_cache: RadixPrefixCache | None = None,
        telemetry: TelemetryRegistry | None = None,
        prefetcher: SpeculativeToolPrefetcher | None = None,
        cache_factory: Callable[[Any], list[Any]] | None = None,
        speculative_decoder: Any | None = None,
        grammar_factory: Callable[..., Any] | None = None,
        ane_drafter: Any | None = None,
        draft_model_path: str | None = None,
        draft_model: Any | None = None,
        dflash_drafter: Any | None = None,
        enable_speculative: bool = True,
        enable_grammar: bool = True,
        tool_dialect: Literal["auto", "xml_atem", "json"] = "auto",
        max_batch_size: int = 4,
        batch_coalesce_ms: float = 2.0,
        optimize_model: bool = True,
        workspace_dir: Path | str | None = None,
        default_presence_penalty: float = 0.0,
        draft_mode: Literal["chain", "tree", "auto"] = "chain",
        ternary_mode: Literal["tq1_0", "tq2_0"] = "tq1_0",
        engine_backend: Literal["auto", "metal", "mlx"] = "auto",
        native_max_seq_len: int = 4096,
        native_quant_mode: Literal["q4_affine", "q4_0"] = "q4_affine",
        memory_governor: MemoryGovernor | None = None,
        kv_cache_mode: str | None = None,
        hippocampal_context_tokens: int = 4096,
        cerebellar_index_path: Path | str | None = None,
        cerebellar_workspace: Path | str | None = None,
        cerebellar_drafter: CerebellarChunkDrafter | None = None,
        l2_drafter_path: Path | str | None = None,
        l2_drafter: L2MicroDrafter | None = None,
        drafter_path: Path | str | None = None,
        tree_drafter_decoder: Any | None = None,
        allow_remote_image_urls: bool = False,
        arch: str | None = None,
        prefill_step_size: int | None = None,
        enable_dynamic_memory_governance: bool | None = None,
        downshift_kv_mode: str = "kivi_q4",
    ) -> None:
        if engine_backend not in ("auto", "metal", "mlx"):
            raise ValueError(
                f"engine_backend must be one of 'auto', 'metal', 'mlx'; got {engine_backend!r}"
            )
        if native_quant_mode not in ("q4_affine", "q4_0"):
            raise ValueError(
                f"native_quant_mode must be 'q4_affine' or 'q4_0'; got {native_quant_mode!r}"
            )
        self.engine_config = engine_config or EngineConfig(model_path=model_path or "local-mlx")
        resolved_kv_mode = normalize_kv_cache_mode(
            kv_cache_mode if kv_cache_mode is not None else self.engine_config.kv_cache_mode
        )
        self.engine_config.kv_cache_mode = resolved_kv_mode
        self.kv_cache_mode: str = resolved_kv_mode
        self.hippocampal_context_tokens: int = max(32, int(hippocampal_context_tokens))
        self.arch_override: str | None = arch.strip().lower() if arch else None

        self.model_id = model_path or self.engine_config.model_path
        self.workspace_dir: Path | None = (
            Path(workspace_dir).expanduser().resolve() if workspace_dir is not None else None
        )
        self.default_presence_penalty: float = float(default_presence_penalty)
        self.draft_mode: Literal["chain", "tree", "auto"] = draft_mode
        self.ternary_mode: Literal["tq1_0", "tq2_0"] = ternary_mode
        self.engine_backend: Literal["auto", "metal", "mlx"] = engine_backend
        self.native_max_seq_len: int = int(native_max_seq_len)
        self.native_quant_mode: Literal["q4_affine", "q4_0"] = native_quant_mode
        self.native_metal_engine: NativeMetalEngine | None = None
        self.active_engine: str = "mlx"
        self.is_gguf_ternary: bool = False
        self.is_cortex_net: bool = False
        self.ternary_load_stats: dict[str, Any] | None = None
        self.cerebellar_index_path: Path | None = (
            Path(cerebellar_index_path).expanduser() if cerebellar_index_path is not None else None
        )
        self.cerebellar_workspace: Path | None = (
            Path(cerebellar_workspace).expanduser().resolve()
            if cerebellar_workspace is not None
            else None
        )
        self.cerebellar_drafter: CerebellarChunkDrafter | None = None
        self.l2_drafter_path: Path | None = (
            Path(l2_drafter_path).expanduser() if l2_drafter_path is not None else None
        )
        self.l2_drafter: L2MicroDrafter | None = None
        self.drafter_path: Path | None = (
            Path(drafter_path).expanduser() if drafter_path is not None else None
        )
        self.tree_drafter_decoder: Any | None = None
        self._tree_drafter_model: Any | None = None
        self.allow_remote_image_urls: bool = bool(allow_remote_image_urls)
        self._native_only: bool = False
        self._native_direct_failed: bool = False
        self._native_kv_mode: Literal["fp16", "kivi_q4"] = "fp16"
        self._epistemic_lock = threading.Lock()

        direct_native_model_type: str = ""
        if model is None or tokenizer is None:
            if not model_path:
                raise ValueError("MLXLocalBackend requires either (model, tokenizer) or model_path")
            is_cortex_req = self.arch_override in ("cortex_net", "cortex_net_metal", "cortex")
            cortex_path = (
                Path(model_path).expanduser()
                if is_cortex_req
                else resolve_cortex_net_path(model_path)
            )
            gguf_path = None if cortex_path is not None else resolve_gguf_model_path(model_path)
            bundle_path = (
                None
                if (cortex_path is not None or gguf_path is not None)
                else resolve_sgbundle_path(model_path)
            )
            if cortex_path is not None:
                model, tokenizer = load_cortex_net_checkpoint(cortex_path)
                self.is_cortex_net = True
            elif gguf_path is not None:
                model, tokenizer, load_stats = load_loyal_ternary_qwen35(
                    gguf_path,
                    mode=self.ternary_mode,
                )
                self.is_gguf_ternary = True
                self.ternary_load_stats = load_stats
            elif bundle_path is not None:
                model, tokenizer = self._load_sgbundle(bundle_path)
            else:
                resolved = resolve_local_model(model_path)
                target = str(resolved) if resolved is not None else model_path
                want_direct_native = self.engine_backend == "metal" or (
                    self.drafter_path is not None and self.engine_backend != "mlx"
                )
                can_direct, direct_mtype = (
                    _can_load_native_metal_pretrained_dir(target)
                    if want_direct_native
                    else (False, "")
                )
                if can_direct:
                    use_tree_drafter = (self.drafter_path is not None) or (tree_drafter_decoder is not None)
                    native_kv_mode: Literal["fp16", "kivi_q4"] = (
                        "fp16"
                        if use_tree_drafter
                        else ("kivi_q4" if self.kv_cache_mode == "kivi_q4" else "fp16")
                    )
                    eff_max_seq = (
                        max(self.native_max_seq_len, 8192)
                        if "gemma4" in direct_mtype
                        else self.native_max_seq_len
                    )
                    try:
                        self.native_metal_engine = NativeMetalEngine.from_pretrained(
                            target,
                            quant_mode=self.native_quant_mode,
                            head_mode="auto",
                            max_seq_len=eff_max_seq,
                            kv_mode=native_kv_mode,
                            screen_q8_certify_margin=1.05 if use_tree_drafter else 0.0,
                        )
                        self._native_kv_mode = native_kv_mode
                        self._native_only = True
                        direct_native_model_type = direct_mtype
                        tokenizer = self.native_metal_engine.tokenizer
                        model = None
                    except Exception as exc:  # noqa: BLE001 - clean MLX fallback when libsg_metal is unavailable
                        _LOG.warning(
                            "Native Metal engine unavailable for %s (%s); falling back cleanly to pure MLX.",
                            target,
                            exc,
                        )
                        self.native_metal_engine = None
                        self._native_only = False
                        self._native_direct_failed = True
                        import mlx_lm

                        model, tokenizer = mlx_lm.load(target)
                else:
                    import mlx_lm

                    model, tokenizer = mlx_lm.load(target)

        if isinstance(model, CortexNetMetalModel) or self.arch_override in (
            "cortex_net",
            "cortex_net_metal",
            "cortex",
        ):
            self.is_cortex_net = True

        if isinstance(model, LoyalTernaryQwen35Model) or (
            hasattr(model, "generate_text") and getattr(model, "mode", None) in ("tq1_0", "tq2_0")
        ):
            self.is_gguf_ternary = True

        # Auto-optimize loaded Apple Silicon MLX model on load (skip native Metal 4 ternary & Cortex-Net)!
        if self._native_only:
            self.model_type = direct_native_model_type or "native_metal"
            self.model_optimized = True
        elif self.is_cortex_net:
            self.model_type = "cortex_net"
            self.model_optimized = True
        elif self.is_gguf_ternary:
            self.model_type = "loyal_ternary_qwen35"
            self.model_optimized = True
        else:
            self.model_type = _detect_model_type(model)
            self.model_optimized = False

        if (
            optimize_model
            and self.engine_config.use_fast_kernels
            and not self._native_only
            and not self.is_gguf_ternary
            and not self.is_cortex_net
        ):
            try:
                if self.model_type == "muse_glimmer":
                    model = optimize_muse_glimmer(
                        model,
                        use_dual_path=self.engine_config.use_dual_path_nax,
                        use_teal=self.engine_config.use_teal_sparsity,
                    )
                    mx.eval(model.parameters())
                    self.model_optimized = True
                elif "gemma4" not in (self.model_type or "").lower():
                    # Gemma-4 BF16 MoE top-k=8/128 router is sensitive to 1-ULP GeGLU tiling drift;
                    # keep native Gemma-4 layers exact while fusing dense decoder families.
                    model = optimize_generic_decoder(
                        model,
                        use_dual_path=self.engine_config.use_dual_path_nax,
                        use_teal=self.engine_config.use_teal_sparsity,
                        teal_sparsity=self.engine_config.teal_sparsity_ratio,
                    )
                    mx.eval(model.parameters())
                    self.model_optimized = True
            except Exception as exc:  # noqa: BLE001 - graceful fallback on custom non-standard modules
                _LOG.warning("Model auto-optimization skipped (%s); running unoptimized model.", exc)

        # Materialize lazy non-parameter buffers (e.g., Gemma-4 RoPE tables) on the loading thread
        # before starting the dedicated sg-mlx-gpu-worker thread to prevent cross-thread Stream(gpu, 0) errors.
        if not self._native_only and model is not None:
            try:
                mx.eval(model.parameters())
                _warmup_out = model(mx.array([[1, 2]], dtype=mx.int32))
                if isinstance(_warmup_out, CortexMetalOutput):
                    mx.eval(_warmup_out.logits)
                else:
                    mx.eval(_warmup_out)
                del _warmup_out
                mx.synchronize()
            except Exception:  # noqa: BLE001 - stub/mock test models may not accept synthetic token IDs
                pass

        self.model = model
        self.tokenizer = tokenizer
        if self._native_only and self.native_metal_engine is not None:
            self.model_bytes = int(self.native_metal_engine.stats().weight_bytes_total_vram)
        else:
            self.model_bytes = model_parameter_bytes(model)
        if self.engine_config.wired_memory:
            set_optimal_wired_limit(0.90)

        self.memory_governor: MemoryGovernor = memory_governor or MemoryGovernor()
        self.prefill_step_size: int = max(
            1,
            int(
                prefill_step_size
                if prefill_step_size is not None
                else self.engine_config.prefill_step_size
            ),
        )
        self.enable_dynamic_memory_governance: bool = bool(
            self.engine_config.dynamic_memory_governance
            if enable_dynamic_memory_governance is None
            else enable_dynamic_memory_governance
        )
        self.downshift_kv_mode: str = normalize_kv_cache_mode(downshift_kv_mode)
        self.hybrid_prefix_enabled: bool = True
        self._active_kv_mode: str = self.kv_cache_mode
        self._active_prefill_step_size: int = self.prefill_step_size
        self.prefix_cache = prefix_cache or RadixPrefixCache()
        self.telemetry = telemetry or TelemetryRegistry()
        self.prefetcher = prefetcher or SpeculativeToolPrefetcher(root_dir=self.workspace_dir)
        self._explicit_cache_factory = cache_factory
        self.cache_factory = cache_factory or self._default_rollback_cache_factory
        self.grammar_factory = grammar_factory
        self.ane_drafter = ane_drafter
        self.enable_speculative = bool(enable_speculative) and not self.is_cortex_net
        self.enable_grammar = bool(enable_grammar)
        self.tool_dialect: Dialect = _detect_tool_dialect(self.model, tool_dialect)
        self._created_ts = int(time.time())

        # Collect tokenizer + native engine + config EOS / stop token IDs (e.g. Gemma-4 [1, 106])
        eos_ids: set[int] = set()

        def _add_eos(val: Any) -> None:
            if isinstance(val, int):
                eos_ids.add(int(val))
            elif val is not None:
                try:
                    for item in val:
                        if item is not None:
                            eos_ids.add(int(item))
                except TypeError:
                    pass

        for attr_name in ("eos_token_ids", "stop_token_ids", "eos_token_id"):
            _add_eos(getattr(self.tokenizer, attr_name, None))
        if self.native_metal_engine is not None:
            _add_eos(getattr(self.native_metal_engine, "eos_token_ids", None))
            _add_eos(getattr(self.native_metal_engine, "eos_token_id", None))
        if model_path:
            cfg_dir = Path(str(model_path)).expanduser()
            if cfg_dir.is_dir():
                for cfg_name in ("generation_config.json", "config.json"):
                    cfg_p = cfg_dir / cfg_name
                    if cfg_p.is_file():
                        try:
                            cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                            _add_eos(cfg_data.get("eos_token_id"))
                            if isinstance(cfg_data.get("text_config"), dict):
                                _add_eos(cfg_data["text_config"].get("eos_token_id"))
                        except (OSError, ValueError, TypeError):
                            pass
        self._eos_ids: set[int] = eos_ids

        # Initialize llguidance ToolGrammarCompiler (gracefully skipped for toy/non-HF tokenizers)
        self.grammar_compiler: ToolGrammarCompiler | None = None
        if self.enable_grammar:
            try:
                self.grammar_compiler = ToolGrammarCompiler(self.tokenizer)
            except (TypeError, ValueError, FileNotFoundError, RuntimeError) as exc:
                _LOG.debug("ToolGrammarCompiler unavailable for tokenizer %s: %s", type(self.tokenizer), exc)

        # Optional GPU-L2 <= 7.5 MiB Micro-Drafter (l2_drafter / l2_drafter_path)
        if l2_drafter is not None:
            self.l2_drafter = l2_drafter
            if (
                not self._native_only
                and getattr(self.l2_drafter, "_embed_tokens", None) is None
                and not self.is_cortex_net
            ):
                try:
                    self.l2_drafter.bind_target(self.model)
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug("L2MicroDrafter target binding skipped: %s", exc)
        elif self.l2_drafter_path is not None and not self.is_cortex_net and not self._native_only:
            self.l2_drafter = load_l2_drafter(self.l2_drafter_path, target_model=self.model)

        # Optional neural draft model (DFlashBlockDrafter > L2MicroDrafter > draft_model > draft_model_path)
        neural_drafter: Any = (
            dflash_drafter
            if dflash_drafter is not None
            else (self.l2_drafter if self.l2_drafter is not None else draft_model)
        )
        if neural_drafter is None and draft_model_path and not self.is_cortex_net and not self._native_only:
            resolved_draft = resolve_local_model(draft_model_path)
            draft_target = str(resolved_draft) if resolved_draft is not None else draft_model_path
            import mlx_lm

            draft_mod, _ = mlx_lm.load(draft_target)
            neural_drafter = draft_mod

        # Initialize Cerebellar Cross-Session Motor Chunk Drafter if configured
        if cerebellar_drafter is not None:
            self.cerebellar_drafter = cerebellar_drafter
        elif self.cerebellar_index_path is not None or self.cerebellar_workspace is not None:
            self.cerebellar_drafter, persisted = build_or_load_cerebellar_drafter(
                self.tokenizer,
                index_path=self.cerebellar_index_path,
                workspace_dir=self.cerebellar_workspace,
            )
            if persisted is not None:
                self.cerebellar_index_path = persisted

        # Initialize Tier-0 drafter:
        # CerebellarChunkDrafter (if configured) > WorkspaceSymbolDrafter > SuffixPromptDrafter
        self.suffix_drafter: Any = None
        if self.enable_speculative:
            if self.cerebellar_drafter is not None:
                self.suffix_drafter = self.cerebellar_drafter
            elif self.workspace_dir is not None and self.workspace_dir.exists():
                try:
                    self.suffix_drafter = WorkspaceSymbolDrafter(
                        self.workspace_dir,
                        self.tokenizer,
                        auto_index=True,
                    )
                except Exception as exc:  # noqa: BLE001 - graceful fallback on unreadable workspace
                    _LOG.warning(
                        "WorkspaceSymbolDrafter indexing failed for %s (%s); falling back to SuffixPromptDrafter.",
                        self.workspace_dir,
                        exc,
                    )
                    self.suffix_drafter = SuffixPromptDrafter(min_n=2, max_n=12)
            else:
                self.suffix_drafter = SuffixPromptDrafter(min_n=2, max_n=12)

        # Initialize real SpeculativeOrchestrator
        if speculative_decoder is not None:
            self.speculative_decoder = speculative_decoder
        elif self.enable_speculative and not self._native_only:
            self.speculative_decoder = _StreamingSpeculativeOrchestrator(
                target_model=self.model,
                suffix_drafter=self.suffix_drafter,
                neural_drafter=neural_drafter,
                max_spec_tokens=self.engine_config.max_spec_tokens,
                eos_token_ids=self._eos_ids,
                draft_mode=self.draft_mode,
            )
        else:
            self.speculative_decoder = None

        # Continuous batching scheduler (supports real mlx_lm / sg_infer decoders; disabled for GDN/Cortex-Net)
        self.batch_scheduler = BatchScheduler(max_batch_size=max_batch_size)
        self.batch_coalesce_ms = max(0.0, float(batch_coalesce_ms))
        self._can_batch_model = (
            (not self._native_only)
            and (not self.is_gguf_ternary)
            and (not self.is_cortex_net)
            and bool(
                hasattr(self.model, "make_cache")
                or (hasattr(self.model, "model") and hasattr(self.model.model, "layers"))
            )
        )

        # Bare-metal Metal 4 core (`libsg_metal.dylib`) auto-selection for supported models
        self._native_lock = threading.Lock()
        self._native_requests: int = 0
        self._mlx_fallback_requests: int = 0
        self._native_prefix_hits: int = 0
        self._native_cached_tokens: int = 0
        self._init_native_metal_engine(
            explicit_speculative_decoder=(speculative_decoder is not None),
            has_neural_drafter=(neural_drafter is not None),
        )
        self._init_tree_drafter(explicit_decoder=tree_drafter_decoder)
        if self.is_cortex_net:
            self.active_engine = "cortex_net_metal"
        elif self.native_metal_engine is not None:
            self.active_engine = "libsg_metal"
        else:
            self.active_engine = "mlx"

        # Thread-safe pending queue with O(1) batch-eligibility peek/drain on single Metal GPU worker
        self._queue_lock = threading.Lock()
        self._queue_cond = threading.Condition(self._queue_lock)
        self._pending_jobs: deque[_GPUJob] = deque()
        self._active_requests: int = 0
        self._closed = False

        self._worker = threading.Thread(
            target=self._gpu_worker_loop,
            name="sg-mlx-gpu-worker",
            daemon=True,
        )
        self._worker.start()

    def _init_native_metal_engine(
        self,
        *,
        explicit_speculative_decoder: bool = False,
        has_neural_drafter: bool = False,
    ) -> None:
        """Auto-initialize bare-metal `libsg_metal.dylib` when requested and supported."""
        if self.native_metal_engine is not None:
            orig_clear = self.prefix_cache.clear

            def _clear_with_preloaded_native() -> None:
                orig_clear()
                if self.native_metal_engine is not None:
                    self.native_metal_engine.reset_kv()

            self.prefix_cache.clear = _clear_with_preloaded_native  # type: ignore[method-assign]
            return
        if self.engine_backend == "mlx" or self._native_direct_failed:
            return
        allowed_kv_modes = (
            ("fp16", "rollback", "standard", "auto", "kivi_q4")
            if (self.engine_backend == "metal" or self.drafter_path is not None)
            else ("fp16", "rollback", "standard", "auto")
        )
        if (
            self.is_cortex_net
            or self.is_gguf_ternary
            or self._explicit_cache_factory is not None
            or explicit_speculative_decoder
            or has_neural_drafter
            or self.engine_config.kv_cache_mode not in allowed_kv_modes
        ):
            return

        allow_unquantized = self.engine_backend == "metal"
        if not is_native_metal_supported(self.model, allow_unquantized=allow_unquantized):
            if self.engine_backend == "metal":
                _LOG.warning(
                    "engine_backend='metal' requested for %s, but model is not supported by "
                    "libsg_metal; falling back cleanly to MLX.",
                    self.model_id,
                )
            return

        try:
            eos_default = next(iter(sorted(self._eos_ids)), 151645)
            # Non-contiguous tree compaction (`sg_engine_compact_kv`) requires FP16 KV!
            native_kv_mode: Literal["fp16", "kivi_q4"] = (
                "fp16"
                if self.drafter_path is not None
                else (
                    "kivi_q4"
                    if getattr(self.engine_config, "kv_cache_mode", "rollback") == "kivi_q4"
                    else "fp16"
                )
            )
            self.native_metal_engine = NativeMetalEngine.from_mlx_model(
                self.model,
                self.tokenizer,
                quant_mode=self.native_quant_mode,
                head_mode="q4_argmax",
                max_seq_len=self.native_max_seq_len,
                max_batch_tokens=512,
                eos_token_id=eos_default,
                kv_mode=native_kv_mode,
            )
            self._native_kv_mode = native_kv_mode
            orig_clear = self.prefix_cache.clear

            def _clear_with_native() -> None:
                orig_clear()
                if self.native_metal_engine is not None:
                    self.native_metal_engine.reset_kv()

            self.prefix_cache.clear = _clear_with_native  # type: ignore[method-assign]
        except Exception as exc:  # noqa: BLE001 - graceful fallback if Metal 4 compile fails
            _LOG.warning(
                "NativeMetalEngine initialization failed for %s (%s); falling back to MLX.",
                self.model_id,
                exc,
            )
            self.native_metal_engine = None

    def _init_tree_drafter(self, *, explicit_decoder: Any | None = None) -> None:
        """Attach ``DFlashTreeV2NativeSpecDecoder`` (R20 defaults) when ``drafter_path`` is set."""
        if explicit_decoder is not None:
            self.tree_drafter_decoder = explicit_decoder
            return
        if self.drafter_path is None:
            return
        if self.native_metal_engine is None:
            _LOG.warning(
                "drafter_path=%s was specified, but NativeMetalEngine is not active "
                "(engine_backend=%r); skipping DFlashTreeV2NativeSpecDecoder.",
                self.drafter_path,
                self.engine_backend,
            )
            return
        from sg_infer.engine.speculative.dflash_tree_v2_mlx import (
            DFlashTreeV2NativeSpecDecoder,
            load_dflash_tree_v2_mlx,
        )

        self._tree_drafter_model = load_dflash_tree_v2_mlx(self.drafter_path)
        self.tree_drafter_decoder = DFlashTreeV2NativeSpecDecoder(
            self.native_metal_engine,
            self._tree_drafter_model,
            tie_margin=1.00,
            ultra_tie_margin=0.0,
        )

    def set_lora_adapter(
        self,
        slot_id: int | str,
        weights: dict[str, Any] | dict[tuple[int, int], tuple[Any, Any]] | None = None,
        *,
        alpha: float | None = None,
        rank: int | None = None,
        scale: float | None = None,
    ) -> int:
        """Zero-copy B8 LoRA adapter hot-swap on the active `NativeMetalEngine`."""
        if self.native_metal_engine is None:
            raise RuntimeError(
                "NativeMetalEngine is not active on this backend; cannot hot-swap native B8 LoRA."
            )
        return self.native_metal_engine.set_lora_adapter(
            slot_id, weights, alpha=alpha, rank=rank, scale=scale
        )

    def clear_lora_adapter(self) -> None:
        """Disable active zero-copy B8 LoRA adapter slot (0.00% overhead)."""
        if self.native_metal_engine is not None:
            self.native_metal_engine.clear_lora_adapter()

    def set_engine_backend(self, engine_backend: Literal["auto", "metal", "mlx"]) -> str:
        """Switch active execution preference (`auto` | `metal` | `mlx`) cleanly."""
        if engine_backend not in ("auto", "metal", "mlx"):
            raise ValueError(
                f"engine_backend must be one of 'auto', 'metal', 'mlx'; got {engine_backend!r}"
            )
        self.engine_backend = engine_backend
        if self.is_cortex_net:
            self.active_engine = "cortex_net_metal"
            return self.active_engine
        if engine_backend == "mlx":
            self.tree_drafter_decoder = None
            self._tree_drafter_model = None
            if self.native_metal_engine is not None:
                self.native_metal_engine.close()
                self.native_metal_engine = None
            self.active_engine = "mlx"
            return self.active_engine
        if self.native_metal_engine is None:
            self._init_native_metal_engine()
            self._init_tree_drafter()
        self.active_engine = (
            "libsg_metal" if self.native_metal_engine is not None else "mlx"
        )
        return self.active_engine

    def _can_dispatch_native_metal(
        self,
        req: GenerationRequest,
        prompt_ids: list[int],
        grammar_ctrl: Any,
        *,
        active_kv_mode: str | None = None,
    ) -> bool:
        if self.native_metal_engine is None:
            return False
        if req.images:
            return True
        if self._native_only:
            return True
        eff_mode = active_kv_mode or self._active_kv_mode
        if eff_mode not in _UNCOMPRESSED_KV_MODES:
            if not (
                eff_mode == "kivi_q4"
                and (self._native_kv_mode == "kivi_q4" or self.tree_drafter_decoder is not None)
            ):
                return False
        if grammar_ctrl is not None:
            return False
        if self.grammar_factory is not None and req.tools:
            return False
        if len(prompt_ids) + max(1, int(req.max_tokens)) >= self.native_metal_engine.max_seq_len:
            return False
        return True

    def _native_metal_stats_dict(self) -> dict[str, Any] | None:
        if self.native_metal_engine is None:
            return None
        st = self.native_metal_engine.stats()
        with self._native_lock:
            n_req = self._native_requests
            n_fb = self._mlx_fallback_requests
            n_ph = self._native_prefix_hits
            n_ct = self._native_cached_tokens
        return {
            "device_name": st.device_name,
            "supports_metal4_nax": st.supports_metal4_nax,
            "activation_type": self.native_metal_engine.activation_type,
            "quant_mode": self.native_quant_mode,
            "weight_bytes_active_decode": st.weight_bytes_active_decode,
            "weight_bytes_total_vram": st.weight_bytes_total_vram,
            "kv_cache_bytes": st.kv_cache_bytes,
            "kv_len": st.kv_len,
            "active_adapter_slot": st.active_adapter_slot,
            "drafter_path": str(self.drafter_path) if self.drafter_path else None,
            "tree_drafter_active": self.tree_drafter_decoder is not None,
            "requests_served": n_req,
            "mlx_fallback_requests": n_fb,
            "prefix_reuse_hits": n_ph,
            "prefix_cached_tokens": n_ct,
            "last_prefill_ms": round(st.last_prefill_ms, 3),
            "last_decode_ms": round(st.last_decode_ms, 3),
            "last_gpu_decode_ms": round(st.last_gpu_decode_ms, 3),
        }

    def _load_sgbundle(self, bundle_path: Path) -> tuple[Any, Any]:
        """Load an `.sgbundle` artifact cleanly (using `sg_infer.engine.bundle` if available or manifest)."""
        try:
            from sg_infer.engine import bundle as bundle_mod  # type: ignore[attr-defined]

            for loader_name in ("load_sgbundle", "load_bundle", "open_bundle"):
                fn = getattr(bundle_mod, loader_name, None)
                if callable(fn):
                    loaded = fn(bundle_path)
                    if isinstance(loaded, tuple) and len(loaded) >= 2:
                        return loaded[0], loaded[1]
                    if hasattr(loaded, "model") and hasattr(loaded, "tokenizer"):
                        return loaded.model, loaded.tokenizer
        except ImportError:
            pass

        manifest_file = bundle_path / "manifest.json"
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            target_ref = (
                manifest.get("gguf_path")
                or manifest.get("model_path")
                or manifest.get("base_model")
                or manifest.get("weights_dir")
            )
            if target_ref:
                target_path = Path(str(target_ref))
                if not target_path.is_absolute():
                    target_path = (bundle_path / target_path).resolve()
                gguf = resolve_gguf_model_path(target_path)
                if gguf is not None:
                    mod, tok, stats = load_loyal_ternary_qwen35(gguf, mode=self.ternary_mode)
                    self.is_gguf_ternary = True
                    self.ternary_load_stats = stats
                    return mod, tok
                resolved = resolve_local_model(str(target_path))
                import mlx_lm

                return mlx_lm.load(str(resolved or target_path))
        raise FileNotFoundError(
            f"Unable to load .sgbundle at {bundle_path}: no compatible bundle loader or manifest target found."
        )

    def _estimate_request_kv_bytes(self, request: GenerationRequest) -> int:
        """Estimate worst-case incremental KV cache allocation for an incoming request."""
        if self._native_only:
            return 0
        est_prompt_toks = sum(
            max(1, len(_stringify_message_content(m.get("content", ""))) // 4)
            for m in request.messages
        )
        total_toks = est_prompt_toks + max(1, int(request.max_tokens))

        cfg = (
            getattr(self.model, "args", None)
            or getattr(self.model, "config", None)
            or getattr(getattr(self.model, "model", None), "args", None)
        )
        n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
        if n_layers <= 0:
            layers = getattr(self.model, "layers", None) or getattr(
                getattr(self.model, "model", None), "layers", None
            )
            n_layers = len(layers) if isinstance(layers, (list, tuple)) and layers else 2
        kv_heads = int(
            getattr(cfg, "num_key_value_heads", 0)
            or getattr(cfg, "num_attention_heads", 0)
            or 2
        )
        head_dim = int(getattr(cfg, "head_dim", 0) or 64)
        # 2 (K + V) * layers * kv_heads * head_dim * tokens * 2 bytes (FP16/BF16)
        return 2 * n_layers * kv_heads * head_dim * total_toks * 2

    def current_runtime_policy(self, *, estimated_alloc_bytes: int = 0) -> dict[str, Any]:
        """Query live `MemoryGovernor` runtime policy (active KV mode & chunked prefill step)."""
        return self.memory_governor.recommended_runtime_policy(
            base_kv_mode=self.kv_cache_mode,
            base_prefill_step_size=self.prefill_step_size,
            downshift_kv_mode=self.downshift_kv_mode,
            estimated_alloc_bytes=estimated_alloc_bytes,
            dynamic_enabled=self.enable_dynamic_memory_governance,
            record=False,
        )

    def effective_prefill_step_size(self) -> int:
        """Return live effective chunked prefill step size under current memory pressure."""
        return int(self.current_runtime_policy()["prefill_step_size"])

    def admit_request(self, request: GenerationRequest) -> dict[str, Any]:
        """Run `MemoryGovernor` admission control & dynamic policy resolution synchronously."""
        with self._queue_lock:
            active_reqs = self._active_requests
        est_kv = self._estimate_request_kv_bytes(request)
        admit = self.memory_governor.check_and_admit(
            estimated_alloc_bytes=est_kv,
            prefix_cache=self.prefix_cache,
            active_requests=active_reqs,
        )
        policy = self.memory_governor.recommended_runtime_policy(
            base_kv_mode=self.kv_cache_mode,
            base_prefill_step_size=self.prefill_step_size,
            downshift_kv_mode=self.downshift_kv_mode,
            estimated_alloc_bytes=est_kv,
            dynamic_enabled=self.enable_dynamic_memory_governance,
            record=True,
        )
        self._active_kv_mode = str(policy["active_kv_mode"])
        self._active_prefill_step_size = int(policy["prefill_step_size"])
        admit["policy"] = policy
        admit["active_kv_mode"] = self._active_kv_mode
        admit["prefill_step_size"] = self._active_prefill_step_size
        return admit

    def _make_backend_cache(
        self,
        model: Any | None = None,
        *,
        context_tokens: int | None = None,
        kv_mode: str | None = None,
    ) -> list[Any]:
        """Build per-layer KV caches honoring `kv_mode` / dynamic MemoryGovernor policy."""
        target_model = self.model if model is None else model
        ctx = self.hippocampal_context_tokens if context_tokens is None else int(context_tokens)
        eff_mode = kv_mode or self._active_kv_mode or self.kv_cache_mode
        return _make_backend_cache(
            target_model,
            kv_cache_mode=eff_mode,
            max_spec_tokens=max(self.engine_config.max_spec_tokens, 16),
            kv_bits=self.engine_config.kv_bits,
            kv_group_size=self.engine_config.kv_group_size,
            hippocampal_context_tokens=ctx,
        )

    def _default_rollback_cache_factory(
        self, model: Any, *, kv_mode: str | None = None
    ) -> list[Any]:
        return self._make_backend_cache(model, kv_mode=kv_mode)

    def _cache_dispatch_context(
        self,
        prompt_cache: Sequence[Any],
        *,
        active_kv_mode: str | None = None,
    ) -> contextlib.AbstractContextManager[Any]:
        """Auto-wrap forward passes with fused Metal `compressed_kv_sdpa_dispatch` or hippocampal observer."""
        stack = contextlib.ExitStack()
        eff_mode = active_kv_mode or self._active_kv_mode or self.kv_cache_mode
        use_compressed_sdpa = eff_mode in _COMPRESSED_SDPA_MODES or any(
            isinstance(c, (KIVIRollbackKVCache, TurboQuantFixedKVCache, TurboQuantKVCache))
            for c in prompt_cache
        )
        if use_compressed_sdpa:
            stack.enter_context(compressed_kv_sdpa_dispatch(self.model, list(prompt_cache)))
        elif any(isinstance(c, HippocampalEngramKVCache) for c in prompt_cache):
            stack.enter_context(engram_attention_observer())
        return stack

    @property
    def cerebellar_rules_count(self) -> int:
        return int(self.cerebellar_drafter.num_motor_entries) if self.cerebellar_drafter is not None else 0

    @property
    def l2_drafter_mib(self) -> float:
        return round(float(self.l2_drafter.active_weight_mib), 4) if self.l2_drafter is not None else 0.0

    @property
    def epistemic_facts_count(self) -> int:
        mem = getattr(self.model, "epistemic_mem", None) if self.is_cortex_net else None
        return int(mem.num_facts) if mem is not None else 0

    def inject_epistemic_facts(
        self,
        facts: Sequence[tuple[list[int], int]],
        *,
        replace: bool = False,
        clear: bool = False,
        edit_single: bool = False,
    ) -> dict[str, Any]:
        """Instant `< 2 ms` 0-SGD fact injection/editing into Cortex-Net's `EpistemicMemBank`."""
        if not self.is_cortex_net or not isinstance(self.model, CortexNetMetalModel):
            raise RuntimeError("Active backend model is not a CortexNetMetalModel.")
        mem = self.model.epistemic_mem
        if mem is None:
            raise RuntimeError("Active CortexNetMetalModel has use_decoupled_mem=False (no EpistemicMemBank).")

        t0 = time.perf_counter()
        edited = False
        written = 0
        vocab = max(1, int(self.model.cfg.vocab_size))
        key_len = int(mem.key_len)

        def _fit_key(raw_ids: Sequence[int]) -> list[int]:
            arr = [int(x) % vocab for x in raw_ids[:key_len]]
            if len(arr) < key_len:
                arr.extend([0] * (key_len - len(arr)))
            return arr

        with self._epistemic_lock:
            if clear:
                self.model.clear_facts()
            if facts:
                if edit_single and len(facts) == 1 and not replace:
                    k0, v0 = facts[0]
                    edited = bool(self.model.edit_fact(_fit_key(k0), int(v0) % vocab))
                    written = 1
                else:
                    k_batch = [_fit_key(k) for k, _ in facts]
                    v_batch = [int(v) % vocab for _, v in facts]
                    self.model.inject_facts(k_batch, v_batch, replace=replace)
                    written = len(facts)
            total_facts = int(mem.num_facts)

        return {
            "status": "ok",
            "active_engine": self.active_engine,
            "facts_written": written,
            "total_facts": total_facts,
            "edited": edited,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _new_detokenizer(self) -> Any:
        detok = getattr(self.tokenizer, "detokenizer", None)
        if detok is None:
            return None
        try:
            # mlx_lm TokenizerWrapper.detokenizer already returns a fresh copy; copy defensively for custom wrappers
            detok_copy = copy.copy(detok)
            detok_copy.reset()
            return detok_copy
        except Exception:  # noqa: BLE001
            detok.reset()
            return detok

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "id": self.model_id,
                "object": "model",
                "created": self._created_ts,
                "owned_by": "sg-infer",
                "backend": "mlx",
                "active_engine": self.active_engine,
                "engine_backend": self.engine_backend,
                "model_type": self.model_type or "generic",
                "model_bytes": self.model_bytes,
                "optimized": self.model_optimized,
                "is_gguf_ternary": self.is_gguf_ternary,
                "is_cortex_net": self.is_cortex_net,
                "kv_cache_mode": self.kv_cache_mode,
                "active_kv_mode": self._active_kv_mode,
                "prefill_step_size": self._active_prefill_step_size,
                "hybrid_prefix_enabled": self.hybrid_prefix_enabled,
                "cerebellar_rules": self.cerebellar_rules_count,
                "l2_drafter_mib": self.l2_drafter_mib,
                "tool_dialect": self.tool_dialect,
                "speculative_enabled": self.speculative_decoder is not None,
                "workspace_drafter": isinstance(self.suffix_drafter, WorkspaceSymbolDrafter),
                "default_presence_penalty": self.default_presence_penalty,
                "max_batch_size": self.batch_scheduler.max_batch_size,
            }
        ]

    def _make_prompt_cache(self, *, kv_mode: str | None = None) -> list[Any]:
        if self._explicit_cache_factory is not None:
            return self._explicit_cache_factory(self.model)
        return self._default_rollback_cache_factory(self.model, kv_mode=kv_mode)

    def _normalize_messages_for_template(
        self, messages: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for msg in messages:
            entry = dict(msg)
            content = entry.get("content")
            if content is None:
                entry["content"] = ""
            elif isinstance(content, list):
                entry["content"] = _stringify_message_content(content)
            raw_tool_calls = entry.get("tool_calls")
            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                norm_tcs: list[dict[str, Any]] = []
                for tc in raw_tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict):
                        fn_copy = dict(fn)
                        args = fn_copy.get("arguments")
                        if isinstance(args, str):
                            s = args.strip()
                            if not s:
                                fn_copy["arguments"] = {}
                            else:
                                try:
                                    parsed = json.loads(s)
                                    fn_copy["arguments"] = (
                                        parsed if isinstance(parsed, dict) else {"value": parsed}
                                    )
                                except json.JSONDecodeError:
                                    fn_copy["arguments"] = {"_raw": args}
                        elif args is not None and not isinstance(args, dict):
                            fn_copy["arguments"] = {"value": args}
                        tc_copy["function"] = fn_copy
                    norm_tcs.append(tc_copy)
                entry["tool_calls"] = norm_tcs
            normalized.append(entry)
        return normalized

    def _encode_prompt(self, request: GenerationRequest) -> list[int]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            norm_msgs = self._normalize_messages_for_template(request.messages)
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if request.tools:
                kwargs["tools"] = request.tools
            if request.reasoning_effort:
                eff_low = str(request.reasoning_effort).strip().lower()
                if eff_low in ("on", "low", "medium", "high", "true", "enabled"):
                    kwargs["enable_thinking"] = True
                elif eff_low in ("off", "none", "false", "disabled"):
                    kwargs["enable_thinking"] = False
                kwargs["reasoning_effort"] = request.reasoning_effort

            def _unwrap_template_ids(raw: Any) -> list[int] | None:
                if hasattr(raw, "get") and "input_ids" in raw:
                    raw = raw["input_ids"]
                elif hasattr(raw, "input_ids"):
                    raw = raw.input_ids
                if isinstance(raw, list) and raw:
                    if isinstance(raw[0], list):
                        raw = raw[0]
                    if raw and isinstance(raw[0], int):
                        return [int(x) for x in raw]
                return None

            try:
                ids = _unwrap_template_ids(self.tokenizer.apply_chat_template(norm_msgs, **kwargs))
                if ids:
                    return ids
            except TypeError:
                kwargs.pop("reasoning_effort", None)
                try:
                    ids = _unwrap_template_ids(self.tokenizer.apply_chat_template(norm_msgs, **kwargs))
                    if ids:
                        return ids
                except TypeError:
                    kwargs.pop("enable_thinking", None)
                    try:
                        ids = _unwrap_template_ids(self.tokenizer.apply_chat_template(norm_msgs, **kwargs))
                        if ids:
                            return ids
                    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
                        _LOG.debug("apply_chat_template fallback after kwargs retry: %s", exc)
                except (ValueError, KeyError, RuntimeError) as exc:
                    _LOG.debug("apply_chat_template fallback after kwargs retry: %s", exc)
            except (ValueError, KeyError, RuntimeError) as exc:
                _LOG.debug("apply_chat_template fallback: %s", exc)
        rendered = render_prompt_canonical(
            request.messages,
            tools=request.tools,
            reasoning_effort=request.reasoning_effort,
        )
        encoded = self.tokenizer.encode(rendered)
        return [int(x) for x in encoded]

    @staticmethod
    def _text_ends_in_thought(tail: str) -> bool:
        """Return True if a prompt tail ends inside an unclosed thinking block.

        Gemma-4's chat_template prefills ``<|channel>thought\\n`` after ``role: tool``
        turns when ``enable_thinking=True``, so round-2+ model tokens begin directly
        inside the thinking channel without repeating the opening tag.
        """
        if not tail:
            return False
        open_tags = ("<|channel>thought", "<|channel>|thought", "<think>", "<thought>")
        close_tags = ("<channel|>", "<|channel|>", "</think>", "</thought>")
        last_open = max((tail.rfind(t) for t in open_tags), default=-1)
        if last_open < 0:
            return False
        last_close = max((tail.rfind(t) for t in close_tags), default=-1)
        return last_open > last_close

    def _prompt_ends_in_thought(self, prompt_ids: Sequence[int]) -> bool:
        if not prompt_ids or not hasattr(self.tokenizer, "decode"):
            return False
        try:
            tail_ids = list(prompt_ids[-16:])
            tail = self.tokenizer.decode(tail_ids, skip_special_tokens=False)
            return self._text_ends_in_thought(str(tail))
        except Exception:
            return False

    def _is_request_batch_eligible(
        self, req: GenerationRequest, *, active_kv_mode: str | None = None
    ) -> bool:
        if req.images:
            return False
        if not self._can_batch_model or self.batch_scheduler.max_batch_size <= 1:
            return False
        eff_mode = active_kv_mode or self._active_kv_mode or self.kv_cache_mode
        if eff_mode not in ("rollback", "fp16"):
            return False
        if self._explicit_cache_factory is not None:
            return False
        if self.grammar_factory is not None and req.tools:
            return False
        if self.enable_grammar and self.grammar_compiler is not None and req.tools:
            tc = req.tool_choice
            if not (tc == "none" or (isinstance(tc, dict) and tc.get("type") == "none")):
                return False
        return True

    def _build_grammar_controller(
        self, req: GenerationRequest
    ) -> LazyToolGrammarController | JumpForwardController | None:
        if not req.tools:
            return None
        tc = req.tool_choice
        if tc == "none" or (isinstance(tc, dict) and tc.get("type") == "none"):
            return None
        if not self.enable_grammar or self.grammar_compiler is None:
            return None

        effective_tools = list(req.tools)
        force_tool = False
        allow_parallel = True

        if tc == "required":
            force_tool = True
        elif isinstance(tc, dict):
            tc_type = tc.get("type")
            if tc_type == "any":
                force_tool = True
            elif tc_type in ("function", "tool"):
                target_name = (
                    tc.get("function", {}).get("name")
                    if tc_type == "function"
                    else tc.get("name")
                )
                if target_name:
                    filtered = [
                        t
                        for t in effective_tools
                        if (t.get("function", {}).get("name") if "function" in t else t.get("name"))
                        == target_name
                    ]
                    if filtered:
                        effective_tools = filtered
                force_tool = True
                allow_parallel = False

        try:
            if force_tool:
                return self.grammar_compiler.create_controller(
                    effective_tools,
                    dialect=self.tool_dialect,
                    allow_parallel=allow_parallel,
                )
            return self.grammar_compiler.create_lazy_controller(
                effective_tools,
                dialect=self.tool_dialect,
                allow_parallel=allow_parallel,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            _LOG.warning("Failed to compile llguidance tool grammar; continuing unconstrained: %s", exc)
            return None

    def _has_pending_batch_job(self) -> bool:
        with self._queue_lock:
            return any(j.batch_eligible for j in self._pending_jobs)

    def _drain_batch_eligible(self, limit: int) -> list[_GPUJob]:
        if limit <= 0:
            return []
        drained: list[_GPUJob] = []
        with self._queue_lock:
            kept: deque[_GPUJob] = deque()
            while self._pending_jobs:
                j = self._pending_jobs.popleft()
                if j.batch_eligible and len(drained) < limit:
                    drained.append(j)
                else:
                    kept.append(j)
            self._pending_jobs = kept
        return drained

    def _pop_next_job(self) -> _GPUJob | None:
        with self._queue_cond:
            while not self._pending_jobs and not self._closed:
                self._queue_cond.wait()
            if not self._pending_jobs:
                return None
            return self._pending_jobs.popleft()

    def _coalesce_batch_jobs(self, first_job: _GPUJob) -> list[_GPUJob]:
        """Briefly coalesce concurrent batch-eligible arrivals so C>1 requests prefill & decode together."""
        max_extra = self.batch_scheduler.max_batch_size - 1
        if max_extra <= 0 or not first_job.batch_eligible:
            return []
        if self.batch_coalesce_ms > 0.0:
            deadline = time.perf_counter() + (self.batch_coalesce_ms / 1000.0)
            with self._queue_cond:
                while not self._closed:
                    avail = sum(1 for j in self._pending_jobs if j.batch_eligible)
                    if avail >= max_extra:
                        break
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    self._queue_cond.wait(timeout=rem)
        return self._drain_batch_eligible(max_extra)

    def _gpu_worker_loop(self) -> None:
        while True:
            job = self._pop_next_job()
            if job is None:
                return

            # If multiple batch-eligible requests arrive concurrently, enter continuous batch immediately!
            if job.batch_eligible and self.batch_scheduler.max_batch_size > 1:
                extra = self._coalesce_batch_jobs(job)
                if extra:
                    self.batch_scheduler.run_continuous_batch(
                        self,
                        [job, *extra],
                        pull_more_jobs=self._drain_batch_eligible,
                    )
                    continue

            # C=1 (or grammar-constrained tool request): run ultra-fast Speculative + Jump-Forward path!
            # If more batch-eligible requests arrive mid-request, seamlessly promote into BatchGenerator!
            handed_off = False
            try:
                handed_off = self._execute_single_job_on_gpu(job)
            except BaseException as exc:  # noqa: BLE001 - propagate worker failures to caller queue
                job.out_queue.put(exc)
            finally:
                if not handed_off:
                    job.out_queue.put(None)

    def _execute_loyal_ternary_job_on_gpu(
        self,
        job: _GPUJob,
        prompt_ids: list[int],
        t_prefill_start: float,
    ) -> None:
        """Stream generation from a native Metal 4 `LoyalTernaryQwen35Model` (`LoyalHybridCache`)."""
        req = job.request
        cache = self.model.make_cache()
        detok = self._new_detokenizer()
        parser = _IncrementalOutputParser(initial_in_think=self._prompt_ends_in_thought(prompt_ids))
        stop_seqs = list(req.stop or [])
        eos_ids = self._eos_ids
        temp = float(req.temperature)
        top_p = float(req.top_p)
        pen = float(req.presence_penalty)
        max_tokens = max(1, int(req.max_tokens))

        def _sample_row(row_1d: mx.array, seen: set[int]) -> int:
            lg = _apply_presence_penalty(row_1d, seen, pen)
            if temp <= 0.0:
                tok_arr = mx.argmax(lg)
                mx.eval(tok_arr)
                return int(tok_arr.item())
            return sample_from_probs(logits_to_probs(lg, temp=temp, top_p=top_p))

        def _emit_token(tok_id: int, tel: StepTelemetry, tail_ref: list[str]) -> bool:
            if tok_id in eos_ids:
                return True
            tel.generated_tokens += 1
            if detok is not None:
                detok.add_token(tok_id)
                piece = str(detok.last_segment)
            else:
                piece = self.tokenizer.decode([tok_id])
            if piece:
                self.prefetcher.feed(req.request_id, piece)
                for chunk in parser.feed(piece):
                    chunk.raw_delta = piece
                    job.out_queue.put(chunk)
                if stop_seqs:
                    tail_ref[0] = (tail_ref[0] + piece)[-128:]
                    if any(s in tail_ref[0] for s in stop_seqs):
                        return True
            return False

        tail_ref = [""]
        with track_generation(
            model_bytes=self.model_bytes,
            prompt_tokens=len(prompt_ids),
            cached_prefix_tokens=0,
        ) as tel:
            # 1. Chunked prefill
            logits: mx.array | None = None
            chunk_sz = 64
            for p0 in range(0, len(prompt_ids), chunk_sz):
                p1 = min(len(prompt_ids), p0 + chunk_sz)
                inp = mx.array([prompt_ids[p0:p1]], dtype=mx.int32)
                logits = self.model(inp, cache=cache, return_all_logits=False)
                mx.eval(logits)
            assert logits is not None
            t_decode_start = time.perf_counter()
            tel.prefill_time_ms = (t_decode_start - t_prefill_start) * 1000.0
            tel.ttft_ms = tel.prefill_time_ms

            seen: set[int] = set()
            first_tok = _sample_row(logits[0, -1], seen)
            tel.decode_steps = 1
            hit_stop = _emit_token(first_tok, tel, tail_ref)
            seen.add(first_tok)
            full_ctx = list(prompt_ids) + [first_tok]
            cur_tok = first_tok

            drafter = self.suffix_drafter if self.enable_speculative else None
            if drafter is not None:
                drafter.seed(prompt_ids)
                drafter.update([first_tok])
            max_draft = min(15, max(1, int(self.engine_config.max_spec_tokens) - 1))

            while not hit_stop and tel.generated_tokens < max_tokens:
                t_step = time.perf_counter()
                remaining = max_tokens - tel.generated_tokens
                k_budget = min(max_draft, remaining - 1)
                draft: list[int] = []
                if drafter is not None and k_budget >= 1 and hasattr(cache, "rollback_speculative"):
                    prop = drafter.propose(full_ctx, max_draft=k_budget)
                    draft = list(prop.tokens)

                if not draft:
                    inp = mx.array([[cur_tok]], dtype=mx.int32)
                    step_lg = self.model(inp, cache=cache, return_all_logits=False)
                    nxt = _sample_row(step_lg[0, -1], seen)
                    tel.decode_steps += 1
                    tel.itl_ms.append((time.perf_counter() - t_step) * 1000.0)
                    hit_stop = _emit_token(nxt, tel, tail_ref)
                    seen.add(nxt)
                    full_ctx.append(nxt)
                    cur_tok = nxt
                    if drafter is not None:
                        drafter.update([nxt])
                    continue

                batch_ids = [cur_tok, *draft]
                m_batch = len(batch_ids)
                inp = mx.array([batch_ids], dtype=mx.int32)
                batch_lg = self.model(
                    inp,
                    cache=cache,
                    return_all_logits=True,
                    capture_replay=True,
                )
                mx.eval(batch_lg)

                n_acc = 0
                new_toks: list[int] = []
                for i in range(len(draft)):
                    target_tok = _sample_row(batch_lg[0, i], seen)
                    if target_tok == draft[i]:
                        n_acc += 1
                        new_toks.append(target_tok)
                        seen.add(target_tok)
                        if target_tok in eos_ids:
                            hit_stop = True
                            break
                    else:
                        new_toks.append(target_tok)
                        seen.add(target_tok)
                        if target_tok in eos_ids:
                            hit_stop = True
                        break
                else:
                    if tel.generated_tokens + len(new_toks) < max_tokens:
                        bonus_tok = _sample_row(batch_lg[0, len(draft)], seen)
                        new_toks.append(bonus_tok)
                        seen.add(bonus_tok)
                        if bonus_tok in eos_ids:
                            hit_stop = True

                cache.rollback_speculative(keep_steps=1 + n_acc, total_steps=m_batch)
                tel.decode_steps += 1
                tel.spec_draft_tokens += len(draft)
                tel.spec_accepted_tokens += n_acc
                step_ms = (time.perf_counter() - t_step) * 1000.0
                if new_toks:
                    per_tok = step_ms / len(new_toks)
                    tel.itl_ms.extend([per_tok] * len(new_toks))
                    for nt in new_toks:
                        if _emit_token(nt, tel, tail_ref):
                            hit_stop = True
                            break
                    full_ctx.extend(new_toks)
                    cur_tok = new_toks[-1]
                    if drafter is not None:
                        drafter.update(new_toks)

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)
            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": 0,
                },
            )
        )

    def _execute_native_metal_multimodal_job_on_gpu(
        self,
        job: _GPUJob,
        t_prefill_start: float,
    ) -> None:
        """Execute a multimodal vision+text request via ``NativeMetalEngine.generate_multimodal``."""
        native = self.native_metal_engine
        assert native is not None
        req = job.request
        detok = self._new_detokenizer()
        prompt_text, system_prompt, raw_prompt = _build_gemma4_multimodal_prompt_inputs(req)
        parser = _IncrementalOutputParser(
            initial_in_think=self._text_ends_in_thought((raw_prompt or "")[-128:])
        )
        stop_seqs = list(req.stop or [])
        eos_ids = self._eos_ids
        max_tokens = max(1, int(req.max_tokens))
        is_greedy_fast = float(req.temperature) <= 0.0 and float(req.presence_penalty) == 0.0
        native_bytes = int(native.stats().weight_bytes_active_decode) or self.model_bytes

        with self._native_lock:
            self._native_requests += 1
        self.batch_scheduler.record_single_request()

        tail_ref = [""]

        def _emit_token(tok_id: int, tel: StepTelemetry) -> bool:
            if tok_id in eos_ids:
                return True
            tel.generated_tokens += 1
            if detok is not None:
                detok.add_token(tok_id)
                piece = str(detok.last_segment)
            else:
                piece = self.tokenizer.decode([tok_id])
            if piece:
                self.prefetcher.feed(req.request_id, piece)
                for chunk in parser.feed(piece):
                    chunk.raw_delta = piece
                    job.out_queue.put(chunk)
                if stop_seqs:
                    tail_ref[0] = (tail_ref[0] + piece)[-128:]
                    if any(s in tail_ref[0] for s in stop_seqs):
                        return True
            return False

        res = native.generate_multimodal(
            prompt_text,
            images=req.images,
            max_new_tokens=max_tokens,
            system_prompt=system_prompt,
            raw_prompt=raw_prompt,
            ignore_eos=False,
            reset_kv=True,
            tree_drafter_decoder=(self.tree_drafter_decoder if is_greedy_fast else None),
        )
        prompt_tokens = int(getattr(res, "prompt_tokens", 0) or 0)

        with track_generation(
            model_bytes=native_bytes,
            prompt_tokens=max(1, prompt_tokens),
            cached_prefix_tokens=0,
        ) as tel:
            prefill_ms = float(getattr(res, "prefill_ms", 0.0) or 0.0)
            decode_ms = float(getattr(res, "decode_ms", 0.0) or 0.0)
            tel.prefill_time_ms = (
                prefill_ms if prefill_ms > 0.0 else (time.perf_counter() - t_prefill_start) * 1000.0
            )
            tel.ttft_ms = tel.prefill_time_ms
            tel.spec_draft_tokens = int(getattr(res, "proposed_tokens", 0) or 0)
            tel.spec_accepted_tokens = int(getattr(res, "accepted_tokens", 0) or 0)

            tok_ids = list(getattr(res, "token_ids", ()) or ())
            if tok_ids:
                for tok_id in tok_ids:
                    if _emit_token(int(tok_id), tel):
                        break
            else:
                text_out = str(getattr(res, "text", "") or "")
                if text_out:
                    tel.generated_tokens = int(
                        getattr(res, "generated_tokens", 0) or max(1, len(text_out.split()))
                    )
                    self.prefetcher.feed(req.request_id, text_out)
                    for chunk in parser.feed(text_out):
                        chunk.raw_delta = text_out
                        job.out_queue.put(chunk)

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)
            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_steps = max(1, tel.generated_tokens)
            tel.decode_time_ms = max(decode_ms, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": 0,
                },
            )
        )

    def _execute_native_metal_job_on_gpu(
        self,
        job: _GPUJob,
        prompt_ids: list[int],
        t_prefill_start: float,
    ) -> None:
        """Execute a single-user completion directly through `libsg_metal.dylib`.

        Combines:
        - O(1) in-place prefix KV reuse (`prepare_prefix`) for instant warm TTFT,
        - `DFlashTreeV2NativeSpecDecoder` tree speculative decoding when `--drafter-path` is active,
        - 2-deep pipelined C++ greedy decode (`decode_greedy_stream`) overlapping SSE
          detokenization with Metal GPU execution (zero GPU bubble),
        - Dynamic switch to `M <= 16` Metal 4 NAX `verify_block` whenever `SuffixPromptDrafter`
          / `WorkspaceSymbolDrafter` finds a `>= 2`-token continuation,
        - Exact sampling + `presence_penalty` support when `temperature > 0` or `presence_penalty != 0`.
        """
        native = self.native_metal_engine
        assert native is not None
        req = job.request
        detok = self._new_detokenizer()
        parser = _IncrementalOutputParser(initial_in_think=self._prompt_ends_in_thought(prompt_ids))
        stop_seqs = list(req.stop or [])
        eos_ids = self._eos_ids
        max_tokens = max(1, int(req.max_tokens))
        temp = float(req.temperature)
        top_p = float(req.top_p)
        pen = float(req.presence_penalty)
        is_greedy_fast = temp <= 0.0 and pen == 0.0
        native_bytes = int(native.stats().weight_bytes_active_decode) or self.model_bytes

        with self._native_lock:
            self._native_requests += 1
        self.batch_scheduler.record_single_request()

        tail_ref = [""]

        def _emit_token(tok_id: int, tel: StepTelemetry) -> bool:
            if tok_id in eos_ids:
                return True
            tel.generated_tokens += 1
            if self.ane_drafter is not None:
                self.ane_drafter.observe([tok_id])
            if detok is not None:
                detok.add_token(tok_id)
                piece = str(detok.last_segment)
            else:
                piece = self.tokenizer.decode([tok_id])
            if piece:
                self.prefetcher.feed(req.request_id, piece)
                for chunk in parser.feed(piece):
                    chunk.raw_delta = piece
                    job.out_queue.put(chunk)
                if stop_seqs:
                    tail_ref[0] = (tail_ref[0] + piece)[-128:]
                    if any(s in tail_ref[0] for s in stop_seqs):
                        return True
            return False

        # DFlashTreeV2NativeSpecDecoder fast path (lossless speculative tree decoding)
        if is_greedy_fast and self.tree_drafter_decoder is not None:
            import inspect

            with track_generation(
                model_bytes=native_bytes,
                prompt_tokens=len(prompt_ids),
                cached_prefix_tokens=0,
            ) as tel:
                streamed_live = False
                stopped_live = False

                def _on_live_tokens(toks: list[int]) -> None:
                    nonlocal streamed_live, stopped_live
                    streamed_live = True
                    if stopped_live:
                        return
                    for tok_id in toks:
                        if _emit_token(int(tok_id), tel):
                            stopped_live = True
                            break

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "ignore_eos": False,
                    "reset_kv": False,
                    "reuse_prefix": True,
                }
                try:
                    sig = inspect.signature(self.tree_drafter_decoder.generate)
                    if "on_tokens" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        gen_kwargs["on_tokens"] = _on_live_tokens
                except (TypeError, ValueError):
                    pass

                res = self.tree_drafter_decoder.generate(prompt_ids, **gen_kwargs)
                tree_cached = int(getattr(res, "cached_tokens", 0) or 0)
                tel.cached_prefix_tokens = tree_cached
                if tree_cached > 0:
                    with self._native_lock:
                        self._native_prefix_hits += 1
                        self._native_cached_tokens += tree_cached

                prefill_ms = float(getattr(res, "prefill_ms", 0.0) or 0.0)
                decode_ms = float(getattr(res, "decode_ms", 0.0) or 0.0)
                tel.prefill_time_ms = (
                    prefill_ms
                    if prefill_ms > 0.0
                    else (time.perf_counter() - t_prefill_start) * 1000.0
                )
                tel.ttft_ms = tel.prefill_time_ms
                tel.spec_draft_tokens = int(getattr(res, "proposed_tokens", 0) or 0)
                tel.spec_accepted_tokens = int(getattr(res, "accepted_tokens", 0) or 0)
                if not streamed_live:
                    for tok_id in list(getattr(res, "token_ids", ()) or ()):
                        if _emit_token(int(tok_id), tel):
                            break
                if detok is not None:
                    detok.finalize()
                    if detok.last_segment:
                        tail = str(detok.last_segment)
                        self.prefetcher.feed(req.request_id, tail)
                        for chunk in parser.feed(tail):
                            job.out_queue.put(chunk)
                for chunk in parser.flush():
                    job.out_queue.put(chunk)
                tel.decode_steps = max(1, int(getattr(res, "verify_calls", 0) or tel.generated_tokens))
                tel.decode_time_ms = max(decode_ms, 0.05)

            if parser.completed_tool_calls:
                finish_reason = "tool_calls"
            elif tel.generated_tokens >= max_tokens:
                finish_reason = "length"
            else:
                finish_reason = "stop"

            self.telemetry.record(tel, tag=req.protocol)
            job.out_queue.put(
                StreamChunk(
                    finish_reason=finish_reason,
                    usage={
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": tel.generated_tokens,
                        "cached_tokens": tree_cached,
                    },
                )
            )
            return

        cached_tokens = native.prepare_prefix(prompt_ids)
        suffix_ids = prompt_ids[cached_tokens:]
        if cached_tokens > 0:
            with self._native_lock:
                self._native_prefix_hits += 1
                self._native_cached_tokens += cached_tokens

        def _sample_from_logits(logits_np: Any, seen: set[int]) -> int:
            lg = _apply_presence_penalty(mx.array(logits_np, dtype=mx.float32), seen, pen)
            if temp <= 0.0:
                tok_arr = mx.argmax(lg)
                mx.eval(tok_arr)
                return int(tok_arr.item())
            return sample_from_probs(logits_to_probs(lg, temp=temp, top_p=top_p))

        with track_generation(
            model_bytes=native_bytes,
            prompt_tokens=len(prompt_ids),
            cached_prefix_tokens=cached_tokens,
        ) as tel:
            seen: set[int] = set()
            if is_greedy_fast:
                first_tok, _ = native.prefill(suffix_ids, return_logits=False)
            else:
                _, first_lg = native.prefill(suffix_ids, return_logits=True)
                assert first_lg is not None
                first_tok = _sample_from_logits(first_lg, seen)

            t_decode_start = time.perf_counter()
            tel.prefill_time_ms = (t_decode_start - t_prefill_start) * 1000.0
            tel.ttft_ms = tel.prefill_time_ms
            tel.decode_steps = 1

            hit_stop = _emit_token(first_tok, tel)
            seen.add(first_tok)
            cur_tok = first_tok
            full_ctx = list(prompt_ids) + [first_tok]

            if not hit_stop and tel.generated_tokens < max_tokens:
                if is_greedy_fast:
                    drafter = self.suffix_drafter if self.enable_speculative else None
                    if drafter is not None:
                        drafter.seed(prompt_ids)
                        drafter.update([first_tok])
                    max_draft = min(15, max(1, int(self.engine_config.max_spec_tokens) - 1))

                    while not hit_stop and tel.generated_tokens < max_tokens:
                        remaining = max_tokens - tel.generated_tokens
                        k_budget = min(max_draft, remaining - 1) if remaining > 1 else 0
                        draft = (
                            list(drafter.propose(full_ctx, max_draft=k_budget).tokens)
                            if (drafter is not None and k_budget >= 2)
                            else []
                        )

                        if len(draft) >= 2:
                            t_step = time.perf_counter()
                            kv_before = native.kv_len
                            block = [cur_tok, *draft]
                            preds, _, _ = native.verify_block(block, return_logits=False)

                            n_acc = 0
                            accepted_new: list[int] = []
                            for j, d_tok in enumerate(draft):
                                if preds[j] == d_tok:
                                    n_acc += 1
                                    accepted_new.append(d_tok)
                                    if d_tok in eos_ids:
                                        break
                                else:
                                    accepted_new.append(preds[j])
                                    break
                            else:
                                if tel.generated_tokens + len(accepted_new) < max_tokens:
                                    accepted_new.append(preds[len(draft)])

                            keep_kv = kv_before + len(accepted_new)
                            if keep_kv < native.kv_len:
                                native.rollback_kv(keep_kv)

                            if tel.generated_tokens + len(accepted_new) > max_tokens:
                                accepted_new = accepted_new[: max_tokens - tel.generated_tokens]

                            step_ms = (time.perf_counter() - t_step) * 1000.0
                            tel.decode_steps += 1
                            tel.spec_draft_tokens += len(draft)
                            tel.spec_accepted_tokens += n_acc
                            if accepted_new:
                                per_tok = step_ms / len(accepted_new)
                                tel.itl_ms.extend([per_tok] * len(accepted_new))
                                for nt in accepted_new:
                                    if _emit_token(nt, tel):
                                        hit_stop = True
                                        break
                                full_ctx.extend(accepted_new)
                                cur_tok = accepted_new[-1]
                                if drafter is not None:
                                    drafter.update(accepted_new)
                            else:
                                break
                        else:
                            spec_triggered = False

                            def _on_stream_tok(tok_id: int, itl_ms: float) -> bool:
                                nonlocal hit_stop, cur_tok, spec_triggered
                                tel.decode_steps += 1
                                tel.itl_ms.append(itl_ms)
                                if _emit_token(tok_id, tel):
                                    hit_stop = True
                                    return True
                                full_ctx.append(tok_id)
                                cur_tok = tok_id
                                if drafter is not None:
                                    drafter.update([tok_id])
                                if tel.generated_tokens >= max_tokens:
                                    return True
                                if drafter is not None:
                                    rem_inner = max_tokens - tel.generated_tokens
                                    if rem_inner > 2:
                                        kb_inner = min(max_draft, rem_inner - 1)
                                        if len(drafter.propose(full_ctx, max_draft=kb_inner).tokens) >= 2:
                                            spec_triggered = True
                                            return True
                                return False

                            toks_burst, _, _, _ = native.decode_greedy_stream(
                                cur_tok,
                                max_steps=remaining,
                                eos_ids=eos_ids,
                                ignore_eos=False,
                                on_token=_on_stream_tok,
                            )
                            if not toks_burst or not spec_triggered:
                                break
                else:
                    while not hit_stop and tel.generated_tokens < max_tokens:
                        t_step = time.perf_counter()
                        _, step_lg = native.decode_step(cur_tok, return_logits=True)
                        assert step_lg is not None
                        nxt = _sample_from_logits(step_lg, seen)
                        tel.decode_steps += 1
                        tel.itl_ms.append((time.perf_counter() - t_step) * 1000.0)
                        hit_stop = _emit_token(nxt, tel)
                        seen.add(nxt)
                        cur_tok = nxt

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)
            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": cached_tokens,
                },
            )
        )

    def _execute_cortex_net_job_on_gpu(
        self,
        job: _GPUJob,
        prompt_ids: list[int],
        t_prefill_start: float,
    ) -> None:
        """Stream generation from a native Metal 4 `CortexNetMetalModel` (`CortexModelCache`)."""
        assert isinstance(self.model, CortexNetMetalModel)
        req = job.request
        vocab = max(1, int(self.model.cfg.vocab_size))
        safe_prompt = [int(t) % vocab for t in prompt_ids] or [0]
        detok = self._new_detokenizer()
        parser = _IncrementalOutputParser(initial_in_think=self._prompt_ends_in_thought(prompt_ids))
        stop_seqs = list(req.stop or [])
        eos_ids = self._eos_ids
        temp = float(req.temperature)
        top_p = float(req.top_p)
        pen = float(req.presence_penalty)
        max_tokens = max(1, int(req.max_tokens))

        def _sample_row(row_1d: mx.array, seen: set[int]) -> int:
            lg = _apply_presence_penalty(row_1d, seen, pen)
            if temp <= 0.0:
                tok_arr = mx.argmax(lg)
                mx.eval(tok_arr)
                return int(tok_arr.item())
            return sample_from_probs(logits_to_probs(lg, temp=temp, top_p=top_p))

        tail_ref = [""]

        def _emit_token(tok_id: int, tel: StepTelemetry) -> bool:
            if tok_id in eos_ids:
                return True
            tel.generated_tokens += 1
            if detok is not None:
                detok.add_token(tok_id)
                piece = str(detok.last_segment)
            else:
                piece = self.tokenizer.decode([tok_id])
            if piece:
                self.prefetcher.feed(req.request_id, piece)
                for chunk in parser.feed(piece):
                    chunk.raw_delta = piece
                    job.out_queue.put(chunk)
                if stop_seqs:
                    tail_ref[0] = (tail_ref[0] + piece)[-128:]
                    if any(s in tail_ref[0] for s in stop_seqs):
                        return True
            return False

        with track_generation(
            model_bytes=self.model_bytes,
            prompt_tokens=len(safe_prompt),
            cached_prefix_tokens=0,
        ) as tel:
            with self._epistemic_lock:
                prefill_out, cache = self.model.prefill(
                    mx.array([safe_prompt], dtype=mx.int32),
                    adaptive_halt=False,
                )
            mx.eval(prefill_out.logits)
            t_decode_start = time.perf_counter()
            tel.prefill_time_ms = (t_decode_start - t_prefill_start) * 1000.0
            tel.ttft_ms = tel.prefill_time_ms

            seen: set[int] = set()
            first_tok = _sample_row(prefill_out.logits[0, -1], seen)
            tel.decode_steps = 1
            hit_stop = _emit_token(first_tok, tel)
            seen.add(first_tok)
            cur_tok = first_tok

            while not hit_stop and tel.generated_tokens < max_tokens:
                t_step = time.perf_counter()
                with self._epistemic_lock:
                    step_out = self.model.decode_step(
                        mx.array([[cur_tok]], dtype=mx.int32),
                        cache,
                        adaptive_halt=False,
                        collect_telemetry=False,
                    )
                mx.eval(step_out.logits)
                nxt = _sample_row(step_out.logits[0, -1], seen)
                tel.decode_steps += 1
                tel.itl_ms.append((time.perf_counter() - t_step) * 1000.0)
                hit_stop = _emit_token(nxt, tel)
                seen.add(nxt)
                cur_tok = nxt

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)
            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": len(safe_prompt),
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": 0,
                },
            )
        )

    def _execute_single_job_on_gpu(self, job: _GPUJob) -> bool:
        """Run a single request on the full sg-infer speculative + jump-forward fast path.

        Returns ``True`` iff the job seamlessly promoted itself into ``BatchScheduler``
        (which owns finalizing ``job.out_queue``).
        """
        req = job.request
        t_prefill_start = time.perf_counter()

        # Multimodal vision + text path (routes cleanly to NativeMetalEngine.generate_multimodal)
        if req.images:
            if self.native_metal_engine is None:
                raise RuntimeError(
                    "Multimodal image inputs require NativeMetalEngine (--engine metal / sg_metal) "
                    "with a vision-capable model such as Gemma-4."
                )
            self._execute_native_metal_multimodal_job_on_gpu(job, t_prefill_start)
            return False

        prompt_ids = self._encode_prompt(req)
        if not prompt_ids:
            prompt_ids = [0]

        # Native Metal 4 Cortex-Net (EFWT: SG-DeltaPtr + PE-Loop + EpistemicMemBank) fast path!
        if self.is_cortex_net and isinstance(self.model, CortexNetMetalModel):
            self._execute_cortex_net_job_on_gpu(job, prompt_ids, t_prefill_start)
            return False

        # Native Metal 4 Ternary GGUF hybrid (Gated-DeltaNet + Full Attention) fast path!
        if self.is_gguf_ternary and hasattr(self.model, "make_cache"):
            probe_cache = self.model.make_cache()
            if isinstance(probe_cache, LoyalHybridCache) or hasattr(probe_cache, "rollback_speculative"):
                self._execute_loyal_ternary_job_on_gpu(job, prompt_ids, t_prefill_start)
                return False

        active_kv_mode = job.active_kv_mode or self._active_kv_mode
        eff_prefill_step = max(1, int(job.prefill_step_size or self._active_prefill_step_size))

        grammar_ctrl = (
            None
            if (self.grammar_factory is not None and req.tools)
            else self._build_grammar_controller(req)
        )
        if self._can_dispatch_native_metal(
            req, prompt_ids, grammar_ctrl, active_kv_mode=active_kv_mode
        ):
            self._execute_native_metal_job_on_gpu(job, prompt_ids, t_prefill_start)
            return False
        if self.native_metal_engine is not None:
            with self._native_lock:
                self._mlx_fallback_requests += 1

        match = self.prefix_cache.match_prefix(prompt_ids)
        prompt_cache, matched_tokens = _restore_compatible_prefix_cache(
            match.kv_blocks,
            match.matched_tokens,
            len(prompt_ids),
            cache_factory=lambda: self._make_prompt_cache(kv_mode=active_kv_mode),
            block_size=self.prefix_cache.block_size,
        )

        # Custom external grammar_factory hook falls back to mlx_lm generate_step if provided
        if self.grammar_factory is not None and req.tools:
            self._execute_with_generate_step(
                job,
                prompt_ids,
                prompt_cache,
                matched_tokens,
                t_prefill_start,
                active_kv_mode=active_kv_mode,
                prefill_step_size=eff_prefill_step,
            )
            return False

        if self.speculative_decoder is None:
            self._execute_with_generate_step(
                job,
                prompt_ids,
                prompt_cache,
                matched_tokens,
                t_prefill_start,
                active_kv_mode=active_kv_mode,
                prefill_step_size=eff_prefill_step,
            )
            return False

        self.batch_scheduler.record_single_request()
        detok = self._new_detokenizer()
        parser = _IncrementalOutputParser(initial_in_think=self._prompt_ends_in_thought(prompt_ids))
        stop_seqs = list(req.stop or [])
        eos_ids = self._eos_ids
        prompt_cached = False
        text_tail = ""
        t_decode_start = t_prefill_start

        def _extract_and_insert_prefix(cache_obj: Any) -> None:
            nonlocal prompt_cached
            if not prompt_cached:
                full_blocks = _extract_prompt_kv_blocks(
                    cache_obj,
                    len(prompt_ids),
                    block_size=self.prefix_cache.block_size,
                )
                if full_blocks:
                    self.prefix_cache.insert_prefix(prompt_ids, full_blocks)
                prompt_cached = True

        def _on_prefill_done(cache_obj: Any) -> None:
            nonlocal t_decode_start
            t_decode_start = time.perf_counter()
            _extract_and_insert_prefix(cache_obj)

        can_promote = (
            job.batch_eligible
            and grammar_ctrl is None
            and req.presence_penalty == 0.0
            and self.batch_scheduler.max_batch_size > 1
        )

        def _should_promote(cache_obj: Any) -> bool:
            return self._has_pending_batch_job() and _can_convert_cache_for_batch(cache_obj)

        with (
            self._cache_dispatch_context(prompt_cache, active_kv_mode=active_kv_mode),
            track_generation(
                model_bytes=self.model_bytes,
                prompt_tokens=len(prompt_ids),
                cached_prefix_tokens=matched_tokens,
            ) as tel,
        ):
            if isinstance(self.speculative_decoder, _StreamingSpeculativeOrchestrator):
                step_stream = self.speculative_decoder.stream_generate(
                    prompt_ids,
                    max_tokens=int(req.max_tokens),
                    temp=float(req.temperature),
                    top_p=float(req.top_p),
                    presence_penalty=float(req.presence_penalty),
                    grammar_controller=grammar_ctrl,
                    telemetry=tel,
                    cache=prompt_cache,
                    eos_token_ids=eos_ids,
                    prefill_step_size=eff_prefill_step,
                    prefix_block_size=self.prefix_cache.block_size,
                    on_prefix_boundary=_extract_and_insert_prefix,
                    on_prefill_complete=_on_prefill_done,
                    should_yield_to_batch=(_should_promote if can_promote else None),
                )
            else:
                # Duck-typed external SpeculativeOrchestrator
                gen_res = self.speculative_decoder.generate(
                    prompt_ids,
                    max_tokens=int(req.max_tokens),
                    temp=float(req.temperature),
                    top_p=float(req.top_p),
                    grammar_controller=grammar_ctrl,
                    telemetry=tel,
                    cache=prompt_cache,
                    eos_token_ids=eos_ids,
                )
                _on_prefill_done(prompt_cache)
                step_stream = iter([(gen_res.tokens, {"is_first": True})])

            hit_stop = False
            for emitted_toks, meta in step_stream:
                if meta.get("handoff_to_batch"):
                    batch_cache = _convert_cache_for_batch_generator(meta["cache"])
                    extra_jobs = self._drain_batch_eligible(self.batch_scheduler.max_batch_size - 1)
                    if batch_cache is not None and extra_jobs:
                        remaining = max(0, int(req.max_tokens) - tel.generated_tokens)
                        if remaining > 0:
                            now = time.perf_counter()
                            promoted = _ActiveBatchSlot(
                                job=job,
                                prompt_ids=prompt_ids,
                                matched_tokens=matched_tokens,
                                detok=detok,
                                parser=parser,
                                telemetry=tel,
                                stop_seqs=stop_seqs,
                                t_start=t_prefill_start,
                                t_decode_start=t_decode_start,
                                prev_tok_ts=now,
                                first_token_seen=True,
                                prompt_cached=prompt_cached,
                                promoted_from_spec=True,
                                text_tail=text_tail,
                            )
                            self.batch_scheduler.run_continuous_batch(
                                self,
                                extra_jobs,
                                promoted_slot=(promoted, int(meta["pending"]), batch_cache, remaining),
                                pull_more_jobs=self._drain_batch_eligible,
                            )
                            return True
                    # Could not convert cache -> re-queue extra jobs and finish remaining tokens cleanly
                    if extra_jobs:
                        with self._queue_cond:
                            for ej in reversed(extra_jobs):
                                self._pending_jobs.appendleft(ej)
                            self._queue_cond.notify_all()
                    break

                for tok_id in emitted_toks:
                    if tok_id in eos_ids:
                        hit_stop = True
                        break
                    tel.generated_tokens += 1
                    if self.ane_drafter is not None:
                        self.ane_drafter.observe([tok_id])
                    if detok is not None:
                        detok.add_token(tok_id)
                        piece = str(detok.last_segment)
                    else:
                        piece = self.tokenizer.decode([tok_id])

                    if piece:
                        self.prefetcher.feed(req.request_id, piece)
                        for chunk in parser.feed(piece):
                            chunk.raw_delta = piece
                            job.out_queue.put(chunk)
                        if stop_seqs:
                            text_tail = (text_tail + piece)[-128:]
                            if any(s in text_tail for s in stop_seqs):
                                hit_stop = True
                                break
                if hit_stop:
                    break

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)

            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= int(req.max_tokens):
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": matched_tokens,
                },
            )
        )
        return False

    def _execute_with_generate_step(
        self,
        job: _GPUJob,
        prompt_ids: list[int],
        prompt_cache: list[Any],
        matched_tokens: int,
        t_prefill_start: float,
        *,
        active_kv_mode: str = "rollback",
        prefill_step_size: int = 2048,
    ) -> None:
        """Fallback path when speculative decoding is disabled or custom ``grammar_factory`` is supplied."""
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        req = job.request
        eff_step = max(1, int(prefill_step_size))
        bsize = self.prefix_cache.block_size
        last_block_end = (len(prompt_ids) // bsize) * bsize
        cached_prompt_inserted = False

        # On hybrid sliding-window caches, chunk-prefill up to the last full block boundary first
        # so sliding layers hold their exact trailing window when blocks are extracted.
        suffix_start = matched_tokens
        if (
            _cache_has_sliding_layers(prompt_cache)
            and matched_tokens < last_block_end < len(prompt_ids)
        ):
            with self._cache_dispatch_context(prompt_cache, active_kv_mode=active_kv_mode):
                for c0 in range(matched_tokens, last_block_end, eff_step):
                    c1 = min(last_block_end, c0 + eff_step)
                    _ = self.model(
                        mx.array([prompt_ids[c0:c1]], dtype=mx.int32),
                        cache=prompt_cache,
                    )
                    eval_kv_state(prompt_cache)
            full_blocks = _extract_prompt_kv_blocks(
                prompt_cache,
                last_block_end,
                block_size=bsize,
            )
            if full_blocks:
                self.prefix_cache.insert_prefix(prompt_ids[:last_block_end], full_blocks)
            cached_prompt_inserted = True
            suffix_start = last_block_end

        suffix_ids = prompt_ids[suffix_start:] or prompt_ids[-1:]
        sampler = make_sampler(temp=float(req.temperature), top_p=float(req.top_p))
        logits_processors: list[Any] = []
        if req.presence_penalty != 0.0:
            logits_processors.append(
                _make_presence_penalty_processor(float(req.presence_penalty), len(suffix_ids))
            )
        if self.grammar_factory is not None and req.tools:
            try:
                proc = self.grammar_factory(tools=req.tools, tokenizer=self.tokenizer)
                if proc is not None:
                    if callable(proc):
                        logits_processors.append(proc)
                    else:
                        logits_processors.extend(list(proc))
            except (TypeError, ValueError, RuntimeError) as exc:
                _LOG.warning("Grammar factory failed, continuing unconstrained: %s", exc)
        eff_logits_processors: list[Any] | None = logits_processors if logits_processors else None

        detok = self._new_detokenizer()
        parser = _IncrementalOutputParser(initial_in_think=self._prompt_ends_in_thought(prompt_ids))
        stop_seqs = req.stop or []
        eos_ids = self._eos_ids
        first_token_seen = False
        t_decode_start = t_prefill_start
        prev_ts = t_prefill_start

        with (
            self._cache_dispatch_context(prompt_cache, active_kv_mode=active_kv_mode),
            track_generation(
                model_bytes=self.model_bytes,
                prompt_tokens=len(prompt_ids),
                cached_prefix_tokens=matched_tokens,
            ) as tel,
        ):
            step_iter = generate_step(
                mx.array(suffix_ids, dtype=mx.int32),
                self.model,
                max_tokens=int(req.max_tokens),
                sampler=sampler,
                logits_processors=eff_logits_processors,
                prompt_cache=prompt_cache,
                prefill_step_size=eff_step,
            )
            for tok_arr, _ in step_iter:
                now = time.perf_counter()
                tok_id = int(tok_arr.item()) if isinstance(tok_arr, mx.array) else int(tok_arr)
                if not first_token_seen:
                    first_token_seen = True
                    tel.prefill_time_ms = (now - t_prefill_start) * 1000.0
                    tel.ttft_ms = tel.prefill_time_ms
                    t_decode_start = now
                    prev_ts = now
                    if not cached_prompt_inserted:
                        full_blocks = _extract_prompt_kv_blocks(
                            prompt_cache,
                            len(prompt_ids),
                            block_size=self.prefix_cache.block_size,
                        )
                        if full_blocks:
                            self.prefix_cache.insert_prefix(prompt_ids, full_blocks)
                        cached_prompt_inserted = True
                else:
                    tel.itl_ms.append((now - prev_ts) * 1000.0)
                    prev_ts = now

                if tok_id in eos_ids:
                    break

                tel.generated_tokens += 1
                tel.decode_steps += 1
                if self.ane_drafter is not None:
                    self.ane_drafter.observe([tok_id])

                if detok is not None:
                    detok.add_token(tok_id)
                    piece = str(detok.last_segment)
                else:
                    piece = self.tokenizer.decode([tok_id])

                if piece:
                    self.prefetcher.feed(req.request_id, piece)
                    for chunk in parser.feed(piece):
                        chunk.raw_delta = piece
                        job.out_queue.put(chunk)

                if stop_seqs and any(s in piece for s in stop_seqs):
                    break

            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    tail = str(detok.last_segment)
                    self.prefetcher.feed(req.request_id, tail)
                    for chunk in parser.feed(tail):
                        job.out_queue.put(chunk)

            for chunk in parser.flush():
                job.out_queue.put(chunk)

            tel.decode_time_ms = max((time.perf_counter() - t_decode_start) * 1000.0, 0.05)

        if parser.completed_tool_calls:
            finish_reason = "tool_calls"
        elif tel.generated_tokens >= int(req.max_tokens):
            finish_reason = "length"
        else:
            finish_reason = "stop"

        self.telemetry.record(tel, tag=req.protocol)
        job.out_queue.put(
            StreamChunk(
                finish_reason=finish_reason,
                usage={
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": tel.generated_tokens,
                    "cached_tokens": matched_tokens,
                },
            )
        )

    def stream_generate(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        # Run MemoryGovernor admission synchronously BEFORE returning the generator so
        # streaming endpoints cleanly return HTTP 503 instead of opening an SSE 200 stream.
        admit = self.admit_request(request)
        return self._stream_generate_iter(
            request,
            active_kv_mode=str(admit.get("active_kv_mode", self._active_kv_mode)),
            prefill_step_size=int(admit.get("prefill_step_size", self._active_prefill_step_size)),
        )

    def _stream_generate_iter(
        self,
        request: GenerationRequest,
        *,
        active_kv_mode: str | None = None,
        prefill_step_size: int | None = None,
    ) -> Iterator[StreamChunk]:
        eff_kv_mode = active_kv_mode or self._active_kv_mode
        eff_step = max(1, int(prefill_step_size or self._active_prefill_step_size))
        q: queue.Queue[StreamChunk | BaseException | None] = queue.Queue()
        job = _GPUJob(
            request=request,
            out_queue=q,
            batch_eligible=self._is_request_batch_eligible(request, active_kv_mode=eff_kv_mode),
            active_kv_mode=eff_kv_mode,
            prefill_step_size=eff_step,
        )
        with self._queue_cond:
            if self._closed:
                raise RuntimeError("MLXLocalBackend is closed")
            self._active_requests += 1
            self._pending_jobs.append(job)
            self._queue_cond.notify()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            with self._queue_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def generate(self, request: GenerationRequest) -> GenerationOutput:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

        for chunk in self.stream_generate(request):
            if chunk.reasoning_delta:
                reasoning_parts.append(chunk.reasoning_delta)
            if chunk.text_delta:
                text_parts.append(chunk.text_delta)
            if chunk.tool_call_delta is not None:
                d = chunk.tool_call_delta
                idx = int(d["index"])
                slot = tool_calls_by_idx.setdefault(
                    idx, {"id": d.get("id", f"call_{idx}"), "name": d.get("name", ""), "args": ""}
                )
                if d.get("arguments_delta"):
                    slot["args"] += d["arguments_delta"]
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                usage = chunk.usage

        tool_calls: list[ToolCallResult] = []
        for idx in sorted(tool_calls_by_idx):
            slot = tool_calls_by_idx[idx]
            try:
                parsed_args = json.loads(slot["args"]) if slot["args"] else {}
            except json.JSONDecodeError:
                parsed_args = {"raw": slot["args"]}
            tool_calls.append(
                ToolCallResult(
                    id=slot["id"],
                    name=slot["name"],
                    arguments=parsed_args if isinstance(parsed_args, dict) else {},
                    dialect=self.tool_dialect,
                )
            )

        return GenerationOutput(
            request_id=request.request_id,
            model=request.model or self.model_id,
            content="".join(text_parts).strip(),
            reasoning_content="".join(reasoning_parts).strip() or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cached_tokens=usage["cached_tokens"],
        )

    def close(self) -> None:
        with self._queue_cond:
            self._closed = True
            self._queue_cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.tree_drafter_decoder = None
        self._tree_drafter_model = None
        self.speculative_decoder = None
        self.l2_drafter = None
        if self.native_metal_engine is not None:
            self.native_metal_engine.close()
            self.native_metal_engine = None
        try:
            self.prefix_cache.clear()
        except Exception:  # noqa: BLE001
            pass
        self.model = None
        self.prefetcher.shutdown(wait=False)
        mx.clear_cache()


# --- Pydantic HTTP Request Schemas ---


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "muse-glimmer-1.5-30b"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "muse-glimmer-1.5-30b"
    messages: list[dict[str, Any]]
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = 0.0
    top_p: float = 1.0
    stop_sequences: list[str] | None = None
    stream: bool = False
    thinking: dict[str, Any] | None = None
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None


class EpistemicFactItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    key_ids: list[int] | None = None
    val_id: int | None = None
    key: str | list[int] | None = None
    value: str | int | None = None


class EpistemicFactsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    facts: list[EpistemicFactItem] = Field(default_factory=list)
    replace: bool = False
    clear: bool = False
    key_ids: list[int] | list[list[int]] | None = None
    val_ids: list[int] | None = None
    val_id: int | None = None
    key: str | list[int] | None = None
    value: str | int | None = None
    edit: bool = False


def _translate_anthropic_to_gen_request(body: AnthropicMessagesRequest) -> GenerationRequest:
    messages: list[dict[str, Any]] = []
    if body.system:
        messages.append({"role": "system", "content": _stringify_message_content(body.system)})

    for msg in body.messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            if role == "assistant":
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(str(blk.get("text", "")))
                    elif btype == "tool_use":
                        tool_calls.append(
                            {
                                "id": blk.get("id", _new_id("toolu_")),
                                "type": "function",
                                "function": {
                                    "name": blk.get("name", ""),
                                    "arguments": json.dumps(
                                        blk.get("input", {}), sort_keys=True, separators=(",", ":")
                                    ),
                                },
                            }
                        )
                out_msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
                if tool_calls:
                    out_msg["tool_calls"] = tool_calls
                messages.append(out_msg)
            else:
                user_texts: list[str] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_result":
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": blk.get("tool_use_id", ""),
                                "content": _stringify_message_content(blk.get("content", "")),
                            }
                        )
                    elif btype == "text":
                        user_texts.append(str(blk.get("text", "")))
                if user_texts:
                    messages.append({"role": "user", "content": "\n".join(user_texts)})

    # Translate Anthropic tool schema -> OpenAI function tool schema
    openai_tools: list[dict[str, Any]] | None = None
    if body.tools:
        openai_tools = []
        for t in body.tools:
            if "function" in t:
                openai_tools.append(t)
            else:
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t.get("name", ""),
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                        },
                    }
                )

    effort = body.reasoning_effort
    if effort is None and isinstance(body.thinking, dict) and body.thinking.get("type") == "enabled":
        budget = int(body.thinking.get("budget_tokens", 2048))
        if budget <= 1024:
            effort = "low"
        elif budget <= 4096:
            effort = "medium"
        elif budget <= 16384:
            effort = "high"
        else:
            effort = "xhigh"

    return GenerationRequest(
        request_id=_new_id("msg_"),
        model=body.model,
        messages=messages,
        tools=openai_tools,
        tool_choice=body.tool_choice,
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_tokens,
        stop=body.stop_sequences,
        stream=body.stream,
        reasoning_effort=effort,
        protocol="anthropic",
    )


def _format_openai_tool_calls(tool_calls: Sequence[ToolCallResult]) -> list[dict[str, Any]]:
    return [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": json.dumps(tc.arguments, sort_keys=True, separators=(",", ":")),
            },
        }
        for tc in tool_calls
    ]


def _openai_sse_stream(
    backend: InferenceBackend,
    gen_req: GenerationRequest,
    chunk_iter: Iterator[StreamChunk] | None = None,
) -> Iterator[str]:
    cmpl_id = _new_id("chatcmpl-")
    created = int(time.time())
    model_name = gen_req.model or backend.model_id
    stream = chunk_iter if chunk_iter is not None else backend.stream_generate(gen_req)

    def _chunk_event(
        delta: dict[str, Any],
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            payload["usage"] = usage
        return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"

    yield _chunk_event({"role": "assistant"})

    for chunk in stream:
        if chunk.reasoning_delta:
            yield _chunk_event({"reasoning_content": chunk.reasoning_delta})
        if chunk.text_delta:
            yield _chunk_event({"content": chunk.text_delta})
        if chunk.tool_call_delta is not None:
            d = chunk.tool_call_delta
            if d.get("is_start"):
                tc_delta: dict[str, Any] = {
                    "index": d["index"],
                    "id": d["id"],
                    "type": "function",
                    "function": {"name": d["name"], "arguments": d.get("arguments_delta", "")},
                }
            else:
                tc_delta = {
                    "index": d["index"],
                    "function": {"arguments": d.get("arguments_delta", "")},
                }
            yield _chunk_event({"tool_calls": [tc_delta]})
        if chunk.finish_reason is not None:
            usage_obj: dict[str, Any] | None = None
            if chunk.usage:
                p_tok = chunk.usage.get("prompt_tokens", 0)
                c_tok = chunk.usage.get("completion_tokens", 0)
                cached = chunk.usage.get("cached_tokens", 0)
                usage_obj = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": p_tok + c_tok,
                    "prompt_tokens_details": {"cached_tokens": cached},
                }
            yield _chunk_event({}, finish_reason=chunk.finish_reason, usage=usage_obj)

    yield "data: [DONE]\n\n"


def _anthropic_sse_stream(
    backend: InferenceBackend,
    gen_req: GenerationRequest,
    chunk_iter: Iterator[StreamChunk] | None = None,
) -> Iterator[str]:
    msg_id = gen_req.request_id
    model_name = gen_req.model or backend.model_id
    stream = chunk_iter if chunk_iter is not None else backend.stream_generate(gen_req)

    def _sse(event: str, data: dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"

    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    block_idx = -1
    open_block_type: str | None = None
    final_stop = "end_turn"
    final_usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    def _close_open_block() -> str | None:
        nonlocal open_block_type
        if open_block_type is not None:
            open_block_type = None
            return _sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
        return None

    for chunk in stream:
        if chunk.reasoning_delta:
            if open_block_type != "thinking":
                closed = _close_open_block()
                if closed:
                    yield closed
                block_idx += 1
                open_block_type = "thinking"
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "thinking_delta", "thinking": chunk.reasoning_delta},
                },
            )

        if chunk.text_delta:
            if open_block_type != "text":
                closed = _close_open_block()
                if closed:
                    yield closed
                block_idx += 1
                open_block_type = "text"
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "text_delta", "text": chunk.text_delta},
                },
            )

        if chunk.tool_call_delta is not None:
            d = chunk.tool_call_delta
            if d.get("is_start"):
                closed = _close_open_block()
                if closed:
                    yield closed
                block_idx += 1
                open_block_type = "tool_use"
                tool_id = d["id"] if str(d["id"]).startswith("toolu_") else f"toolu_{d['id']}"
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tool_id,
                            "name": d["name"],
                            "input": {},
                        },
                    },
                )
            if d.get("arguments_delta"):
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": d["arguments_delta"],
                        },
                    },
                )

        if chunk.finish_reason is not None:
            final_stop = {
                "tool_calls": "tool_use",
                "length": "max_tokens",
                "stop": "end_turn",
            }.get(chunk.finish_reason, "end_turn")
        if chunk.usage:
            final_usage = {
                "input_tokens": chunk.usage.get("prompt_tokens", 0),
                "output_tokens": chunk.usage.get("completion_tokens", 0),
                "cache_read_input_tokens": chunk.usage.get("cached_tokens", 0),
            }

    closed = _close_open_block()
    if closed:
        yield closed

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": final_stop, "stop_sequence": None},
            "usage": final_usage,
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


def create_app(
    backend: InferenceBackend | None = None,
    *,
    title: str = "sg-infer Apple Silicon Local Serving Engine",
    engine_backend: Literal["auto", "metal", "mlx"] | None = None,
    model_path: str | None = None,
    drafter_path: Path | str | None = None,
) -> FastAPI:
    """Create the loopback FastAPI application wired to ``backend`` (defaults to ``MockBackend``)."""
    if backend is not None:
        active_backend: InferenceBackend = backend
        if engine_backend is not None and isinstance(active_backend, MLXLocalBackend):
            if active_backend.engine_backend != engine_backend:
                active_backend.set_engine_backend(engine_backend)
    elif model_path is not None:
        active_backend = MLXLocalBackend(
            model_path=model_path,
            engine_backend=engine_backend or "auto",
            drafter_path=drafter_path,
        )
    else:
        active_backend = MockBackend()
    hw = detect_hardware()

    app = FastAPI(title=title, version="0.1.0")
    app.state.backend = active_backend

    def _active_engine_name() -> str:
        return str(
            getattr(
                active_backend,
                "active_engine",
                "mock" if isinstance(active_backend, MockBackend) else "mlx",
            )
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": active_backend.model_id,
            "backend": type(active_backend).__name__,
            "active_engine": _active_engine_name(),
            "device_name": hw.device_name,
            "architecture": hw.architecture,
            "nax_available": hw.nax_available,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": active_backend.list_models(),
        }

    @app.get("/v1/telemetry")
    def get_telemetry() -> dict[str, Any]:
        summary = active_backend.telemetry.summary()
        summary["model"] = active_backend.model_id
        summary["active_engine"] = _active_engine_name()
        summary["kv_cache_mode"] = str(
            getattr(
                active_backend,
                "kv_cache_mode",
                "mock" if isinstance(active_backend, MockBackend) else "rollback",
            )
        )
        summary["cerebellar_rules"] = int(getattr(active_backend, "cerebellar_rules_count", 0))
        summary["l2_drafter_mib"] = float(getattr(active_backend, "l2_drafter_mib", 0.0))
        if getattr(active_backend, "is_cortex_net", False):
            summary["epistemic_facts"] = int(getattr(active_backend, "epistemic_facts_count", 0))
        pc_stats = active_backend.prefix_cache.stats()
        summary["prefix_cache"] = pc_stats
        summary["tool_prefetch"] = active_backend.prefetcher.stats()
        comp_blocks_cached = int(pc_stats.get("kv_compression_blocks_cached", 0))
        batch_sched = getattr(active_backend, "batch_scheduler", None)
        if batch_sched is not None and hasattr(batch_sched, "stats"):
            summary["batch_scheduler"] = batch_sched.stats()
        if isinstance(active_backend, MLXLocalBackend):
            live_policy = active_backend.current_runtime_policy()
            live_kv_mode = str(live_policy["active_kv_mode"])
            live_prefill_step = int(live_policy["prefill_step_size"])
            summary["active_kv_mode"] = live_kv_mode
            summary["prefill_step_size"] = live_prefill_step
            summary["hybrid_prefix_enabled"] = bool(active_backend.hybrid_prefix_enabled)
            summary["kv_compression_blocks_cached"] = comp_blocks_cached
            summary["memory_governor"] = active_backend.memory_governor.stats()
            ws_info: dict[str, Any] = {"enabled": False}
            if isinstance(active_backend.suffix_drafter, WorkspaceSymbolDrafter):
                wst = active_backend.suffix_drafter.stats
                ws_info = {
                    "enabled": True,
                    "workspace_root": wst.workspace_root,
                    "files_indexed": wst.files_indexed,
                    "total_tokens": wst.total_tokens,
                    "ast_symbols_extracted": wst.ast_symbols_extracted,
                    "index_time_ms": round(wst.index_time_ms, 2),
                }
            native_stats = active_backend._native_metal_stats_dict()
            summary["engine"] = {
                "active_engine": active_backend.active_engine,
                "engine_backend": active_backend.engine_backend,
                "native_metal_available": active_backend.native_metal_engine is not None,
                "model_type": active_backend.model_type or "generic",
                "model_optimized": active_backend.model_optimized,
                "is_gguf_ternary": active_backend.is_gguf_ternary,
                "is_cortex_net": active_backend.is_cortex_net,
                "kv_cache_mode": active_backend.kv_cache_mode,
                "active_kv_mode": live_kv_mode,
                "prefill_step_size": live_prefill_step,
                "dynamic_memory_governance": active_backend.enable_dynamic_memory_governance,
                "hybrid_prefix_enabled": bool(active_backend.hybrid_prefix_enabled),
                "kv_compression_blocks_cached": comp_blocks_cached,
                "cerebellar_rules": active_backend.cerebellar_rules_count,
                "cerebellar_chunks": (
                    int(active_backend.cerebellar_drafter.num_chunks)
                    if active_backend.cerebellar_drafter is not None
                    else 0
                ),
                "l2_drafter_enabled": active_backend.l2_drafter is not None,
                "l2_drafter_mib": active_backend.l2_drafter_mib,
                "epistemic_facts": active_backend.epistemic_facts_count,
                "tool_dialect": active_backend.tool_dialect,
                "speculative_enabled": (
                    active_backend.speculative_decoder is not None
                    or active_backend.tree_drafter_decoder is not None
                ),
                "drafter_path": (
                    str(active_backend.drafter_path) if active_backend.drafter_path else None
                ),
                "tree_drafter_active": active_backend.tree_drafter_decoder is not None,
                "draft_mode": active_backend.draft_mode,
                "default_presence_penalty": active_backend.default_presence_penalty,
                "workspace_drafter": ws_info,
                "grammar_enabled": active_backend.grammar_compiler is not None,
            }
            if native_stats is not None:
                summary["engine"]["native_metal"] = native_stats
        else:
            summary["active_kv_mode"] = "mock"
            summary["prefill_step_size"] = 2048
            summary["hybrid_prefix_enabled"] = True
            summary["kv_compression_blocks_cached"] = comp_blocks_cached
        return summary

    @app.post("/v1/epistemic/facts")
    def upsert_epistemic_facts(body: EpistemicFactsRequest) -> dict[str, Any]:
        """Instant 0-SGD fact insertion or in-place editing into Cortex-Net's `EpistemicMemBank`."""
        if not isinstance(active_backend, MLXLocalBackend) or not active_backend.is_cortex_net:
            raise HTTPException(
                status_code=400,
                detail="POST /v1/epistemic/facts requires an active CortexNetMetalModel backend.",
            )

        def _encode_key(raw_key: Any) -> list[int]:
            if isinstance(raw_key, list):
                return [int(x) for x in raw_key]
            if isinstance(raw_key, str):
                return [int(x) for x in active_backend.tokenizer.encode(raw_key)]
            raise HTTPException(status_code=400, detail=f"Invalid epistemic fact key: {raw_key!r}")

        def _encode_val(raw_val: Any) -> int:
            if isinstance(raw_val, int):
                return int(raw_val)
            if isinstance(raw_val, str):
                toks = active_backend.tokenizer.encode(raw_val)
                return int(toks[0]) if toks else 0
            raise HTTPException(status_code=400, detail=f"Invalid epistemic fact value: {raw_val!r}")

        normalized: list[tuple[list[int], int]] = []
        for item in body.facts:
            raw_k = item.key_ids if item.key_ids is not None else item.key
            raw_v = item.val_id if item.val_id is not None else item.value
            if raw_k is None or raw_v is None:
                raise HTTPException(
                    status_code=400,
                    detail="Each epistemic fact must provide (key_ids/key) and (val_id/value).",
                )
            normalized.append((_encode_key(raw_k), _encode_val(raw_v)))

        if not normalized:
            if body.key_ids is not None and body.val_ids is not None:
                keys_list = (
                    body.key_ids
                    if (body.key_ids and isinstance(body.key_ids[0], list))
                    else [body.key_ids]
                )
                if len(keys_list) != len(body.val_ids):
                    raise HTTPException(
                        status_code=400,
                        detail="key_ids and val_ids must have identical length.",
                    )
                for k_row, v_item in zip(keys_list, body.val_ids):
                    normalized.append((_encode_key(k_row), _encode_val(v_item)))
            elif (body.key_ids is not None or body.key is not None) and (
                body.val_id is not None or body.value is not None
            ):
                raw_k = body.key_ids if body.key_ids is not None else body.key
                raw_v = body.val_id if body.val_id is not None else body.value
                normalized.append((_encode_key(raw_k), _encode_val(raw_v)))

        if not normalized and not body.clear:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one fact via `facts`, `(key_ids, val_ids)`, or `(key, value)`, or set `clear=true`.",
            )

        try:
            return active_backend.inject_epistemic_facts(
                normalized,
                replace=body.replace,
                clear=body.clear,
                edit_single=body.edit,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    def chat_completions(body: ChatCompletionRequest) -> Any:
        if not body.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        stop_list: list[str] | None = None
        if isinstance(body.stop, str):
            stop_list = [body.stop]
        elif isinstance(body.stop, list):
            stop_list = body.stop

        max_toks = body.max_completion_tokens or body.max_tokens or 512
        eff_presence_penalty = (
            float(body.presence_penalty)
            if body.presence_penalty is not None
            else float(getattr(active_backend, "default_presence_penalty", 0.0))
        )
        allow_remote_imgs = bool(getattr(active_backend, "allow_remote_image_urls", False))
        try:
            extracted_images = _extract_images_from_messages(
                body.messages,
                allow_remote_urls=allow_remote_imgs,
            )
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        gen_req = GenerationRequest(
            request_id=_new_id("chatcmpl_"),
            model=body.model or active_backend.model_id,
            messages=body.messages,
            tools=body.tools,
            tool_choice=body.tool_choice,
            temperature=body.temperature,
            top_p=body.top_p,
            presence_penalty=eff_presence_penalty,
            max_tokens=max_toks,
            stop=stop_list,
            stream=body.stream,
            reasoning_effort=body.reasoning_effort,
            protocol="openai",
            images=extracted_images or None,
        )

        if body.stream:
            try:
                chunk_iter = active_backend.stream_generate(gen_req)
            except MemoryPressureError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
            return StreamingResponse(
                _openai_sse_stream(active_backend, gen_req, chunk_iter=chunk_iter),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            out = active_backend.generate(gen_req)
        except MemoryPressureError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        msg_obj: dict[str, Any] = {
            "role": "assistant",
            "content": out.content if (out.content or not out.tool_calls) else None,
        }
        if out.reasoning_content is not None:
            msg_obj["reasoning_content"] = out.reasoning_content
        if out.tool_calls:
            msg_obj["tool_calls"] = _format_openai_tool_calls(out.tool_calls)

        return {
            "id": _new_id("chatcmpl-"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": out.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": out.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.prompt_tokens + out.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": out.cached_tokens,
                },
            },
        }

    @app.post("/v1/messages")
    def anthropic_messages(body: AnthropicMessagesRequest) -> Any:
        if not body.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        gen_req = _translate_anthropic_to_gen_request(body)
        gen_req.presence_penalty = float(getattr(active_backend, "default_presence_penalty", 0.0))
        if body.stream:
            try:
                chunk_iter = active_backend.stream_generate(gen_req)
            except MemoryPressureError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
            return StreamingResponse(
                _anthropic_sse_stream(active_backend, gen_req, chunk_iter=chunk_iter),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            out = active_backend.generate(gen_req)
        except MemoryPressureError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        content_blocks: list[dict[str, Any]] = []
        if out.reasoning_content:
            content_blocks.append({"type": "thinking", "thinking": out.reasoning_content})
        if out.content:
            content_blocks.append({"type": "text", "text": out.content})
        for tc in out.tool_calls:
            tid = tc.id if tc.id.startswith("toolu_") else f"toolu_{tc.id}"
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tid,
                    "name": tc.name,
                    "input": tc.arguments,
                }
            )
        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        stop_reason = {
            "tool_calls": "tool_use",
            "length": "max_tokens",
            "stop": "end_turn",
        }.get(out.finish_reason, "end_turn")

        return {
            "id": out.request_id,
            "type": "message",
            "role": "assistant",
            "model": out.model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": out.prompt_tokens,
                "output_tokens": out.completion_tokens,
                "cache_read_input_tokens": out.cached_tokens,
            },
        }

    return app


def run_server(
    backend: InferenceBackend | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Launch the loopback uvicorn server on Apple Silicon."""
    import uvicorn

    app = create_app(backend=backend)
    uvicorn.run(app, host=host, port=port, log_level="info")
