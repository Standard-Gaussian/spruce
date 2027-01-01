"""Bare-metal Objective-C++ / Metal 4 NAX inference engine bridge (`libsg_metal.dylib`).

Exposes `NativeMetalQwen3Engine` over `libsg_metal.dylib` via `ctypes`, eliminating Python
dispatch overhead from the entire decode loop and executing all transformer layers + `lm_head`
+ GPU `argmax` inside ONE Metal command buffer per token with 2-deep pipelined GPU queueing.

Supports:
  - Both 4.5-bpw quantization modes with identical 32x64 tile-major Metal 4 NAX layout:
      * `q4_affine` (MLX-exact affine `group_size=64`, `w = q * s + b`)
      * `q4_0`      (symmetric `group_size=32`, `w = (q - 8) * s`)
  - Both `lm_head` modes:
      * `q4_argmax`   (fused zero-logit-write Q4 lm_head + GPU argmax; matches MLX Q4 exact)
      * `screen_fp16` (Cauchy-Schwarz INT4-screened exact FP16 lm_head argmax)
  - `M = 1..32` Metal 4 NAX speculative verification (`verify_block`, causal or tree mask)
    with O(1) KV cache rollback (`rollback_kv`) and bit-exact `generate_suffix_spec()`.
  - Zero-copy `B8` LoRA adapter slot hooks (`register_lora`, `set_adapter_slot`).
"""

from __future__ import annotations

import ctypes
import gc
import glob
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter

# ---------------------------------------------------------------------------
# Constants matching sg_metal.h
# ---------------------------------------------------------------------------

SG_QUANT_Q4_0 = 0
SG_QUANT_Q4_AFFINE = 1

SG_HEAD_Q4_ARGMAX = 0
SG_HEAD_SCREEN_FP16 = 1
SG_HEAD_SCREEN_Q8 = 2
SG_HEAD_Q8_ARGMAX = 3


def _coerce_head_mode(head_mode: str | int) -> int:
    if isinstance(head_mode, int):
        if head_mode in (
            SG_HEAD_Q4_ARGMAX,
            SG_HEAD_SCREEN_FP16,
            SG_HEAD_SCREEN_Q8,
            SG_HEAD_Q8_ARGMAX,
        ):
            return int(head_mode)
        raise ValueError(f"Unsupported head_mode code={head_mode!r}")
    name = str(head_mode).strip().lower()
    mapping = {
        "q4_argmax": SG_HEAD_Q4_ARGMAX,
        "screen_fp16": SG_HEAD_SCREEN_FP16,
        "screen_q8": SG_HEAD_SCREEN_Q8,
        "q8_argmax": SG_HEAD_Q8_ARGMAX,
    }
    if name not in mapping:
        raise ValueError(
            f"Unsupported head_mode={head_mode!r}; expected one of {sorted(mapping)}"
        )
    return mapping[name]

SG_ACT_SWIGLU = 0
SG_ACT_GEGLU = 1

SG_KV_FP16 = 0
SG_KV_KIVI_Q4 = 1
SG_KV_Q8 = 2

SG_LAYER_ATTENTION = 0
SG_LAYER_DELTANET = 1

SG_MOE_SOFTMAX_POST_TOPK = 0
SG_MOE_SOFTMAX_PRE_TOPK = 1

SG_ADAPTER_NONE = 0
SG_ADAPTER_THINK_PRM = 1
SG_ADAPTER_SLEEP_DELTA = 2
SG_ADAPTER_POLICY = 3

SG_PROJ_Q = 0
SG_PROJ_K = 1
SG_PROJ_V = 2
SG_PROJ_O = 3
SG_PROJ_GATE = 4
SG_PROJ_UP = 5
SG_PROJ_DOWN = 6

_ADAPTER_SLOT_NAMES: dict[str, int] = {
    "none": SG_ADAPTER_NONE,
    "think_prm": SG_ADAPTER_THINK_PRM,
    "sleep_delta": SG_ADAPTER_SLEEP_DELTA,
    "policy": SG_ADAPTER_POLICY,
}

_PROJ_NAME_TO_ID: dict[str, int] = {
    "q_proj": SG_PROJ_Q,
    "k_proj": SG_PROJ_K,
    "v_proj": SG_PROJ_V,
    "o_proj": SG_PROJ_O,
    "gate_proj": SG_PROJ_GATE,
    "up_proj": SG_PROJ_UP,
    "down_proj": SG_PROJ_DOWN,
}

_LORA_LAYER_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?layers\.(\d+)\."
    r"(?:self_attn|mlp)\.([a-z]+_proj)\.(lora_[ABab])(?:\.[^.]+)?(?:\.weight)?$"
)

_NATIVE_DIR = Path(__file__).resolve().parent.parent / "native" / "sg_metal"
_DYLIB_PATH = _NATIVE_DIR / "libsg_metal.dylib"
_METAL_PATH = _NATIVE_DIR / "sg_metal.metal"


# ---------------------------------------------------------------------------
# ctypes Struct Definitions (1:1 ABI match with sg_metal.h)
# ---------------------------------------------------------------------------


class _SGModelConfig(ctypes.Structure):
    _fields_ = [
        ("hidden_size", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("max_seq_len", ctypes.c_int32),
        ("max_batch_tokens", ctypes.c_int32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("quant_mode", ctypes.c_int32),
        ("head_mode", ctypes.c_int32),
        ("tie_word_embeddings", ctypes.c_int32),
        ("use_q4_embed", ctypes.c_int32),
        ("activation_type", ctypes.c_int32),
        ("sliding_window", ctypes.c_int32),
        ("kv_mode", ctypes.c_int32),
        ("layer_window_sizes", ctypes.POINTER(ctypes.c_int32)),
        ("kivi_n_sinks", ctypes.c_int32),
        ("kivi_residual_window", ctypes.c_int32),
    ]


_SGTokenCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_double, ctypes.c_void_p)


class _SGLayerWeights(ctypes.Structure):
    _fields_ = [
        ("input_norm_f16", ctypes.c_void_p),
        ("post_norm_f16", ctypes.c_void_p),
        ("q_norm_f16", ctypes.c_void_p),
        ("k_norm_f16", ctypes.c_void_p),
        ("qkv_q4", ctypes.c_void_p),
        ("qkv_sb", ctypes.c_void_p),
        ("o_q4", ctypes.c_void_p),
        ("o_sb", ctypes.c_void_p),
        ("gate_up_q4", ctypes.c_void_p),
        ("gate_up_sb", ctypes.c_void_p),
        ("down_q4", ctypes.c_void_p),
        ("down_sb", ctypes.c_void_p),
    ]


class _SGModelWeights(ctypes.Structure):
    _fields_ = [
        ("embed_f16", ctypes.c_void_p),
        ("head_q4", ctypes.c_void_p),
        ("head_sb", ctypes.c_void_p),
        ("head_err_f16", ctypes.c_void_p),
        ("final_norm_f16", ctypes.c_void_p),
        ("layers", ctypes.POINTER(_SGLayerWeights)),
    ]


class _SGLoraDesc(ctypes.Structure):
    _fields_ = [
        ("slot_id", ctypes.c_int32),
        ("layer_idx", ctypes.c_int32),
        ("proj_id", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("lora_a", ctypes.c_void_p),
        ("lora_b", ctypes.c_void_p),
    ]


class _SGMoELayerWeights(ctypes.Structure):
    _fields_ = [
        ("num_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("moe_intermediate_size", ctypes.c_int32),
        ("group_size", ctypes.c_int32),
        ("activation_type", ctypes.c_int32),
        ("softmax_mode", ctypes.c_int32),
        ("norm_topk_prob", ctypes.c_int32),
        ("zero_copy", ctypes.c_int32),
        ("router_norm_eps", ctypes.c_float),
        ("shared_intermediate_size", ctypes.c_int32),
        ("router_w_f16", ctypes.c_void_p),
        ("router_norm_w_f32", ctypes.c_void_p),
        ("per_expert_scale_f32", ctypes.c_void_p),
        ("w_gate_q4", ctypes.c_void_p),
        ("s_gate_f16", ctypes.c_void_p),
        ("b_gate_f16", ctypes.c_void_p),
        ("w_up_q4", ctypes.c_void_p),
        ("s_up_f16", ctypes.c_void_p),
        ("b_up_f16", ctypes.c_void_p),
        ("w_down_q4", ctypes.c_void_p),
        ("s_down_f16", ctypes.c_void_p),
        ("b_down_f16", ctypes.c_void_p),
        ("shared_gate_up_q4", ctypes.c_void_p),
        ("shared_gate_up_sb", ctypes.c_void_p),
        ("shared_down_q4", ctypes.c_void_p),
        ("shared_down_sb", ctypes.c_void_p),
        ("shared_gate_w_f16", ctypes.c_void_p),
    ]


class _SGDeltaNetLayerWeights(ctypes.Structure):
    _fields_ = [
        ("num_k_heads", ctypes.c_int32),
        ("num_v_heads", ctypes.c_int32),
        ("head_k_dim", ctypes.c_int32),
        ("head_v_dim", ctypes.c_int32),
        ("conv_kernel_size", ctypes.c_int32),
        ("state_fp16", ctypes.c_int32),
        ("norm_eps", ctypes.c_float),
        ("_pad", ctypes.c_int32),
        ("qkv_q4", ctypes.c_void_p),
        ("qkv_sb", ctypes.c_void_p),
        ("z_q4", ctypes.c_void_p),
        ("z_sb", ctypes.c_void_p),
        ("out_q4", ctypes.c_void_p),
        ("out_sb", ctypes.c_void_p),
        ("ab_w_f16", ctypes.c_void_p),
        ("a_log_f32", ctypes.c_void_p),
        ("dt_bias_f32", ctypes.c_void_p),
        ("conv_w_f16", ctypes.c_void_p),
        ("norm_w_f16", ctypes.c_void_p),
    ]


class _SGGemma4LayerHooks(ctypes.Structure):
    _fields_ = [
        ("layer_scalar", ctypes.c_float),
        ("shared_kv_from_layer", ctypes.c_int32),
        ("q_only_proj", ctypes.c_int32),
        ("ple_dim", ctypes.c_int32),
        ("ple_has_norm", ctypes.c_int32),
        ("ple_norm_eps", ctypes.c_float),
        ("ple_gate_w_f16", ctypes.c_void_p),
        ("ple_proj_w_f16", ctypes.c_void_p),
        ("ple_norm_w_f16", ctypes.c_void_p),
        ("ple_embed_f16", ctypes.c_void_p),
    ]


class _SGModelExtras(ctypes.Structure):
    _fields_ = [
        ("embed_scale", ctypes.c_float),
        ("final_logit_softcap", ctypes.c_float),
        ("default_has_qk_norm", ctypes.c_int32),
        ("default_rotary_dim", ctypes.c_int32),
        ("default_attn_scale", ctypes.c_float),
        ("default_has_q_gate", ctypes.c_int32),
    ]


class _SGLayerAttnConfig(ctypes.Structure):
    _fields_ = [
        ("head_dim", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("rope_theta", ctypes.c_float),
        ("rotary_dim", ctypes.c_int32),
        ("rope_proportional", ctypes.c_int32),
        ("rope_factor", ctypes.c_float),
        ("attn_scale", ctypes.c_float),
        ("has_qk_norm", ctypes.c_int32),
        ("has_v_norm", ctypes.c_int32),
        ("k_eq_v", ctypes.c_int32),
        ("has_q_gate", ctypes.c_int32),
        ("custom_inv_freq", ctypes.POINTER(ctypes.c_float)),
    ]


class _SGGemma4LayerNorms(ctypes.Structure):
    _fields_ = [
        ("post_attn_norm_f16", ctypes.c_void_p),
        ("pre_ff_norm_2_f16", ctypes.c_void_p),
        ("post_ff_norm_1_f16", ctypes.c_void_p),
        ("post_ff_norm_2_f16", ctypes.c_void_p),
        ("post_ff_norm_f16", ctypes.c_void_p),
        ("router_on_unnormed_h", ctypes.c_int32),
    ]


class _SGScreenedQ8HeadDesc(ctypes.Structure):
    _fields_ = [
        ("head_qhi_u32", ctypes.c_void_p),
        ("head_q8_sb_f16", ctypes.c_void_p),
        ("head_qlo_u8", ctypes.c_void_p),
        ("final_norm_f16", ctypes.c_void_p),
        ("num_blocks", ctypes.c_int32),
        ("num_err_cols", ctypes.c_int32),
        ("block_ids_u32", ctypes.c_void_p),
        ("err_bounds_f16", ctypes.c_void_p),
        ("act_pca_rank", ctypes.c_int32),
        ("act_pca_q_f32", ctypes.c_void_p),
        ("act_pca_wq_f16", ctypes.c_void_p),
        ("certify_margin", ctypes.c_float),
        ("final_logit_softcap", ctypes.c_float),
    ]


class _SGGenStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("gpu_prefill_ms", ctypes.c_double),
        ("gpu_decode_ms", ctypes.c_double),
        ("cpu_gap_us", ctypes.c_double),
        ("itl_p50_ms", ctypes.c_double),
        ("itl_p95_ms", ctypes.c_double),
        ("itl_p99_ms", ctypes.c_double),
        ("effective_gbs", ctypes.c_double),
    ]


class _SGEngineStats(ctypes.Structure):
    _fields_ = [
        ("weight_bytes_active_decode", ctypes.c_uint64),
        ("weight_bytes_total_vram", ctypes.c_uint64),
        ("kv_cache_bytes", ctypes.c_uint64),
        ("kv_len", ctypes.c_int32),
        ("active_adapter_slot", ctypes.c_int32),
        ("supports_metal4_nax", ctypes.c_int32),
        ("last_prefill_ms", ctypes.c_double),
        ("last_decode_ms", ctypes.c_double),
        ("last_gpu_decode_ms", ctypes.c_double),
        ("last_verify_ms", ctypes.c_double),
        ("device_name", ctypes.c_char * 128),
    ]


@dataclass
class NativeGenResult:
    """Result returned by `NativeMetalQwen3Engine.generate()`."""

    token_ids: list[int]
    text: str
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    gpu_prefill_ms: float
    gpu_decode_ms: float
    cpu_gap_us: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    effective_gbs: float
    itl_ms: list[float]
    cached_tokens: int = 0
    vision_encode_ms: float = 0.0
    vision_soft_tokens: int = 0

    @property
    def prefill_tok_s(self) -> float:
        active = max(1, self.prompt_tokens - self.cached_tokens)
        return (active / (self.prefill_ms * 1e-3)) if self.prefill_ms > 0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        steps = max(0, self.generated_tokens - 1)
        return (steps / (self.decode_ms * 1e-3)) if (steps > 0 and self.decode_ms > 0) else 0.0


@dataclass
class NativeBatchGenResult:
    """Result returned by `NativeMetalQwen3Engine.generate_batch_shared_prefix()`."""

    token_ids: list[list[int]]
    texts: list[str]
    prompt_tokens: int
    cached_tokens: int
    prefill_ms: float
    fork_ms: float
    decode_ms: float
    decode_steps: int
    total_generated_tokens: int
    kv_bytes_prefix: int
    kv_bytes_with_batch: int

    @property
    def aggregate_decode_tok_s(self) -> float:
        batch_toks = max(0, self.total_generated_tokens - len(self.token_ids))
        return (batch_toks / (self.decode_ms * 1e-3)) if (batch_toks > 0 and self.decode_ms > 0) else 0.0

    @property
    def per_branch_decode_tok_s(self) -> float:
        return (
            (self.decode_steps / (self.decode_ms * 1e-3))
            if (self.decode_steps > 0 and self.decode_ms > 0)
            else 0.0
        )


@dataclass
class NativeSpecResult:
    """Result returned by `NativeMetalQwen3Engine.generate_suffix_spec()`."""

    token_ids: list[int]
    text: str
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    verify_calls: int
    accepted_tokens: int
    proposed_tokens: int
    cached_tokens: int = 0

    @property
    def decode_tok_s(self) -> float:
        steps = max(0, self.generated_tokens - 1)
        return (steps / (self.decode_ms * 1e-3)) if (steps > 0 and self.decode_ms > 0) else 0.0

    @property
    def mean_accepted_per_verify(self) -> float:
        return (self.accepted_tokens / self.verify_calls) if self.verify_calls > 0 else 0.0


@dataclass
class NativeEngineStats:
    """Engine hardware & memory telemetry snapshot."""

    weight_bytes_active_decode: int
    weight_bytes_total_vram: int
    kv_cache_bytes: int
    kv_len: int
    active_adapter_slot: int
    supports_metal4_nax: bool
    last_prefill_ms: float
    last_decode_ms: float
    last_gpu_decode_ms: float
    last_verify_ms: float
    device_name: str


@dataclass(frozen=True)
class NativeKVSnapshot:
    """Compact snapshot of resident Metal KV-cache prefix state for instant multi-branch restore."""

    token_ids: tuple[int, ...]
    kv_bytes: np.ndarray
    adapter_slot: int = SG_ADAPTER_NONE

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def nbytes(self) -> int:
        return int(self.kv_bytes.nbytes)


# ---------------------------------------------------------------------------
# Library Auto-Build & Loader
# ---------------------------------------------------------------------------

_LIB_CACHE: ctypes.CDLL | None = None


class NativeMetalUnavailableError(RuntimeError):
    """Raised when `libsg_metal.dylib` cannot be compiled or loaded on this host."""


def _find_metal_compiler() -> list[str] | None:
    """Locate an Apple Silicon Objective-C++ compiler without triggering macOS GUI prompts."""
    if sys.platform != "darwin":
        return None
    xcode_select = shutil.which("xcode-select")
    if xcode_select:
        probe = subprocess.run(
            [xcode_select, "-p"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0 or not probe.stdout.strip():
            return None
    xcrun = shutil.which("xcrun")
    if xcrun:
        found = subprocess.run(
            [xcrun, "--find", "clang++"],
            capture_output=True,
            text=True,
            check=False,
        )
        compiler = found.stdout.strip()
        if found.returncode == 0 and compiler and Path(compiler).is_file():
            cmd = [xcrun, "clang++"]
            sdk_probe = subprocess.run(
                [xcrun, "--show-sdk-path"],
                capture_output=True,
                text=True,
                check=False,
            )
            sdk_path = sdk_probe.stdout.strip()
            if sdk_probe.returncode == 0 and sdk_path and Path(sdk_path).is_dir():
                cmd.extend(["-isysroot", sdk_path])
            return cmd
    clang = shutil.which("clang++")
    if clang:
        return [clang]
    return None


def _native_source_hash(sources: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for src in sources:
        h.update(src.name.encode("utf-8"))
        h.update(b"\0")
        h.update(src.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def ensure_native_dylib(force_rebuild: bool = False) -> Path:
    """Ensure `libsg_metal.dylib` is compiled and up to date.

    Uses an already up-to-date in-tree `libsg_metal.dylib` when present (editable/dev
    checkouts), and otherwise compiles cleanly into `~/.cache/spruce/lib/` (or
    `$SPRUCE_LIB_DIR`) using Apple `clang++` so wheel / `uv tool` installs never write
    into read-only `site-packages`. Raises `NativeMetalUnavailableError` when Xcode
    Command Line Tools are unavailable so callers can cleanly fall back to pure MLX.
    """
    from sg_infer.hub import get_spruce_lib_dir

    mm_src = _NATIVE_DIR / "sg_metal.mm"
    h_src = _NATIVE_DIR / "sg_metal.h"
    makefile = _NATIVE_DIR / "Makefile"
    if not mm_src.is_file() or not h_src.is_file():
        raise NativeMetalUnavailableError(
            f"Native Metal sources not found under {_NATIVE_DIR}; falling back to pure MLX."
        )

    # 1. Reuse an up-to-date in-tree dylib if already built (e.g. dev checkout / `make`)
    in_tree_sources = [mm_src, h_src, makefile]
    if not force_rebuild and _DYLIB_PATH.is_file():
        lib_mtime = _DYLIB_PATH.stat().st_mtime
        if not any(src.exists() and src.stat().st_mtime > lib_mtime for src in in_tree_sources):
            return _DYLIB_PATH

    # 2. Check cached build under ~/.cache/spruce/lib/ (or $SPRUCE_LIB_DIR)
    cache_dir = get_spruce_lib_dir()
    cached_dylib = cache_dir / "libsg_metal.dylib"
    stamp_path = cache_dir / "libsg_metal.sha256"
    src_hash = _native_source_hash((mm_src, h_src))
    if (
        not force_rebuild
        and cached_dylib.is_file()
        and stamp_path.is_file()
        and stamp_path.read_text(encoding="utf-8").strip() == src_hash
    ):
        return cached_dylib

    # 3. Compile into ~/.cache/spruce/lib/ when clang++/xcrun is available
    compiler_cmd = _find_metal_compiler()
    if compiler_cmd is None:
        raise NativeMetalUnavailableError(
            "Xcode Command Line Tools (clang++) not found. Run 'xcode-select --install' "
            "to enable native Metal acceleration, or continue with pure MLX."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        disp_dir = f"~/{cache_dir.resolve().relative_to(Path.home().resolve()).as_posix()}"
    except ValueError:
        disp_dir = str(cache_dir)
    print(
        f"Compiling native Metal library (libsg_metal.dylib) into {disp_dir}/...",
        file=sys.stderr,
        flush=True,
    )

    tmp_out = cache_dir / f"libsg_metal.dylib.{os.getpid()}.tmp"
    cmd = [
        *compiler_cmd,
        "-O3",
        "-std=c++17",
        "-fobjc-arc",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        f"-I{_NATIVE_DIR}",
        str(mm_src),
        "-dynamiclib",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-install_name",
        "@rpath/libsg_metal.dylib",
        "-o",
        str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
            raise NativeMetalUnavailableError(
                "Failed to compile libsg_metal.dylib"
                + (f": {' | '.join(err_tail)}" if err_tail else "")
            )
        os.replace(tmp_out, cached_dylib)
        stamp_path.write_text(src_hash + "\n", encoding="utf-8")
    except NativeMetalUnavailableError:
        tmp_out.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp_out.unlink(missing_ok=True)
        raise NativeMetalUnavailableError(f"Failed to compile libsg_metal.dylib: {exc}") from exc

    return cached_dylib


def load_sg_metal_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Load `libsg_metal.dylib` and bind all exported C ABI signatures."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE
    dylib = ensure_native_dylib(force_rebuild=force_rebuild)
    lib = ctypes.CDLL(str(dylib))

    lib.sg_engine_create.argtypes = [
        ctypes.POINTER(_SGModelConfig),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_create.restype = ctypes.c_void_p

    lib.sg_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.sg_engine_destroy.restype = None

    lib.sg_engine_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SGModelWeights),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_load_weights.restype = ctypes.c_int

    lib.sg_engine_begin_load.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_begin_load.restype = ctypes.c_int

    lib.sg_engine_load_layer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGLayerWeights),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_load_layer.restype = ctypes.c_int

    lib.sg_engine_load_head.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_load_head.restype = ctypes.c_int

    lib.sg_engine_load_head_q8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_load_head_q8.restype = ctypes.c_int

    lib.sg_engine_load_screened_q8_head.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SGScreenedQ8HeadDesc),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_load_screened_q8_head.restype = ctypes.c_int

    lib.sg_engine_end_load.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_end_load.restype = ctypes.c_int

    lib.sg_engine_register_lora.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SGLoraDesc),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_register_lora.restype = ctypes.c_int

    lib.sg_engine_set_adapter_slot.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sg_engine_set_adapter_slot.restype = ctypes.c_int

    lib.sg_engine_reset_kv.argtypes = [ctypes.c_void_p]
    lib.sg_engine_reset_kv.restype = None

    lib.sg_engine_rollback_kv.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sg_engine_rollback_kv.restype = ctypes.c_int

    lib.sg_engine_compact_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.sg_engine_compact_kv.restype = ctypes.c_int

    lib.sg_engine_kv_len.argtypes = [ctypes.c_void_p]
    lib.sg_engine_kv_len.restype = ctypes.c_int32

    lib.sg_engine_kv_cap.argtypes = [ctypes.c_void_p]
    lib.sg_engine_kv_cap.restype = ctypes.c_int32

    lib.sg_engine_kv_snapshot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sg_engine_kv_snapshot_bytes.restype = ctypes.c_size_t

    lib.sg_engine_snapshot_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_snapshot_kv.restype = ctypes.c_int

    lib.sg_engine_restore_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_restore_kv.restype = ctypes.c_int

    lib.sg_engine_decode_greedy_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        _SGTokenCallback,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_decode_greedy_stream.restype = ctypes.c_int

    lib.sg_engine_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_prefill.restype = ctypes.c_int

    if hasattr(lib, "sg_engine_prefill_embeddings"):
        lib.sg_engine_prefill_embeddings.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.sg_engine_prefill_embeddings.restype = ctypes.c_int

    lib.sg_engine_decode_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_decode_step.restype = ctypes.c_int

    lib.sg_engine_batch_begin.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_batch_begin.restype = ctypes.c_int

    lib.sg_engine_decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_decode_batch.restype = ctypes.c_int

    lib.sg_engine_batch_compact.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_batch_compact.restype = ctypes.c_int

    lib.sg_engine_batch_end.argtypes = [ctypes.c_void_p]
    lib.sg_engine_batch_end.restype = ctypes.c_int

    lib.sg_engine_set_eos_ids.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.sg_engine_set_eos_ids.restype = ctypes.c_int

    lib.sg_engine_generate_greedy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_SGGenStats),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_generate_greedy.restype = ctypes.c_int

    lib.sg_engine_verify_block.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_verify_block.restype = ctypes.c_int

    lib.sg_engine_get_verify_margins.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
    ]
    lib.sg_engine_get_verify_margins.restype = ctypes.c_int

    lib.sg_engine_set_hidden_taps.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_set_hidden_taps.restype = ctypes.c_int

    lib.sg_engine_read_hidden_taps.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_read_hidden_taps.restype = ctypes.c_int

    lib.sg_engine_lookup_embed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_lookup_embed.restype = ctypes.c_int

    lib.sg_layer_set_moe_router_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_moe_router_f32.restype = ctypes.c_int

    lib.sg_engine_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SGEngineStats)]
    lib.sg_engine_get_stats.restype = None

    lib.sg_layer_set_moe_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGMoELayerWeights),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_moe_weights.restype = ctypes.c_int

    lib.sg_moe_router_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_moe_router_test.restype = ctypes.c_int

    lib.sg_moe_layer_forward_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_moe_layer_forward_test.restype = ctypes.c_int

    lib.sg_attn_prefill_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_attn_prefill_test.restype = ctypes.c_int

    lib.sg_attn_dec_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_attn_dec_test.restype = ctypes.c_int

    lib.sg_layer_set_deltanet_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGDeltaNetLayerWeights),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_deltanet_weights.restype = ctypes.c_int

    lib.sg_deltanet_reset_state.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.sg_deltanet_reset_state.restype = None

    lib.sg_deltanet_step_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_deltanet_step_test.restype = ctypes.c_int

    lib.sg_deltanet_recurrence_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_deltanet_recurrence_test.restype = ctypes.c_int

    lib.sg_layer_set_gemma4_hooks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGGemma4LayerHooks),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_gemma4_hooks.restype = ctypes.c_int

    lib.sg_layer_set_ple_input.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_ple_input.restype = ctypes.c_int

    lib.sg_engine_set_model_extras.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SGModelExtras),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_engine_set_model_extras.restype = ctypes.c_int

    lib.sg_layer_set_attn_config.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGLayerAttnConfig),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_attn_config.restype = ctypes.c_int

    lib.sg_layer_set_gemma4_norms.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(_SGGemma4LayerNorms),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.sg_layer_set_gemma4_norms.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


# ---------------------------------------------------------------------------
# Fast GPU-Accelerated Q4 Quantizers & Weight Repackers
# ---------------------------------------------------------------------------


def _as_c_f16(arr: mx.array | np.ndarray) -> np.ndarray:
    """Convert an array to contiguous float16 numpy array."""
    if isinstance(arr, mx.array):
        mx.eval(arr)
        np_arr = np.asarray(arr.astype(mx.float16), dtype=np.float16)
    else:
        np_arr = np.asarray(arr, dtype=np.float16)
    return np.ascontiguousarray(np_arr)


def _as_c_u32(arr: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(arr, mx.array):
        mx.eval(arr)
        np_arr = np.asarray(arr, dtype=np.uint32)
    else:
        np_arr = np.asarray(arr, dtype=np.uint32)
    return np.ascontiguousarray(np_arr)


def _as_c_f32(arr: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(arr, mx.array):
        mx.eval(arr)
        np_arr = np.asarray(arr.astype(mx.float32), dtype=np.float32)
    else:
        np_arr = np.asarray(arr, dtype=np.float32)
    return np.ascontiguousarray(np_arr)


def _as_zero_copy_u32(arr: mx.array | np.ndarray) -> tuple[np.ndarray, Any]:
    """Return `(contiguous uint32 view sharing unified memory, backing ref to pin)`."""
    if isinstance(arr, mx.array):
        if arr.dtype != mx.uint32:
            arr = arr.astype(mx.uint32)
        arr = mx.contiguous(arr)
        mx.eval(arr)
        view = np.asarray(arr)
        if view.flags["C_CONTIGUOUS"] and view.dtype == np.uint32:
            return view, arr
        out = np.ascontiguousarray(view, dtype=np.uint32)
        return out, out
    out = np.ascontiguousarray(arr, dtype=np.uint32)
    return out, out


def _as_zero_copy_f16(arr: mx.array | np.ndarray) -> tuple[np.ndarray, Any]:
    """Return `(contiguous float16 view sharing unified memory, backing ref to pin)`."""
    if isinstance(arr, mx.array):
        if arr.dtype != mx.float16:
            arr = arr.astype(mx.float16)
        arr = mx.contiguous(arr)
        mx.eval(arr)
        view = np.asarray(arr)
        if view.flags["C_CONTIGUOUS"] and view.dtype == np.float16:
            return view, arr
        out = np.ascontiguousarray(view, dtype=np.float16)
        return out, out
    out = np.ascontiguousarray(arr, dtype=np.float16)
    return out, out


def quantize_q4_affine_mlx(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[N, K]` matrix on GPU to MLX-exact affine Q4 (`group_size=64`).

    Returns `(codes_u32 [N, K//8], sb_f16 [N, 2 * (K//64)])` where `sb_f16` packs
    interleaved `half2(scale, bias)` pairs per 64-element group.
    """
    wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
    sb = mx.stack([scales.astype(mx.float16), biases.astype(mx.float16)], axis=-1).reshape(
        scales.shape[0], -1
    )
    mx.eval(wq, sb)
    return _as_c_u32(wq), _as_c_f16(sb)


def quantize_q4_0_mlx(w: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[N, K]` matrix on GPU to symmetric Q4_0 (`group_size=32`).

    Returns `(codes_u32 [N, K//8], scales_f16 [N, K//32])`.
    """
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    g = w.astype(mx.float32).reshape(n_rows, k_cols // 32, 32)
    idx = mx.argmax(mx.abs(g), axis=-1, keepdims=True)
    big = mx.take_along_axis(g, idx, axis=-1).squeeze(-1)
    scales = (big / -8.0).astype(mx.float16)
    sf = scales.astype(mx.float32)[..., None]
    q = mx.clip(mx.round(mx.where(sf != 0.0, g / sf, 0.0)) + 8.0, 0.0, 15.0).astype(mx.uint32)
    q8 = q.reshape(n_rows, k_cols // 8, 8)
    codes = q8[..., 0]
    for j in range(1, 8):
        codes = codes | (q8[..., j] << (4 * j))
    mx.eval(codes, scales)
    return _as_c_u32(codes), _as_c_f16(scales)


def compute_head_error_bounds(
    embed_f16: mx.array,
    codes_u32: np.ndarray,
    sb_f16: np.ndarray,
    quant_mode: int,
) -> np.ndarray:
    """Compute rigorous per-row Cauchy-Schwarz FP16 error bounds `||w - w4||_2 + 1e-3 ||w4||_2`."""
    w = embed_f16.astype(mx.float16).astype(mx.float32)
    n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    # Process in chunks to keep peak VRAM tiny on 151,936-row vocabularies
    chunk_rows = 16384
    errs = np.empty(n_rows, dtype=np.float16)
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        wc = w[start:end]
        cc = mx.array(codes_u32[start:end])
        if quant_mode == SG_QUANT_Q4_AFFINE:
            sbc = mx.array(sb_f16[start:end]).reshape(end - start, k_cols // 64, 2)
            w4 = mx.dequantize(
                cc, sbc[..., 0], sbc[..., 1], group_size=64, bits=4
            ).astype(mx.float32)
        else:
            sc = mx.array(sb_f16[start:end]).astype(mx.float32)
            nibbles = [((cc >> (4 * j)) & 0xF) for j in range(8)]
            q = mx.stack(nibbles, axis=-1).reshape(end - start, k_cols // 32, 32).astype(mx.float32)
            w4 = ((q - 8.0) * sc[..., None]).reshape(end - start, k_cols)
        diff = wc - w4
        row_err = mx.sqrt(mx.sum(diff * diff, axis=-1)) + 1e-3 * mx.sqrt(mx.sum(w4 * w4, axis=-1))
        row_err = row_err * (1.0 + 2.0**-9)  # cover fp16 rounding up
        mx.eval(row_err)
        errs[start:end] = np.asarray(row_err.astype(mx.float16), dtype=np.float16)
    return np.ascontiguousarray(errs)


def _is_quantized_linear_like(mod: Any) -> bool:
    return isinstance(mod, nn.QuantizedLinear) or (
        hasattr(mod, "weight")
        and hasattr(mod, "scales")
        and hasattr(mod, "bits")
        and hasattr(mod, "group_size")
        and getattr(mod, "scales", None) is not None
    )


def _is_affine_qlinear(mod: Any) -> bool:
    if not _is_quantized_linear_like(mod):
        return False
    bits = int(getattr(mod, "bits", 0))
    mode = str(getattr(mod, "mode", "affine")).lower()
    biases = getattr(mod, "biases", None)
    return bits in (4, 8) and mode == "affine" and biases is not None


def _has_linear_bias(mod: Any) -> bool:
    return getattr(mod, "bias", None) is not None


def is_native_metal_supported(
    model: Any,
    *,
    allow_unquantized: bool = False,
) -> bool:
    """Return True iff `model` can execute natively on `libsg_metal.dylib`.

    Dispatches through the pluggable `NativeArchAdapter` registry covering:
      - `qwen3` (dense Qwen3 with QK-RMSNorm, head_dim=128)
      - `llama` / `mistral` / `mistral3` / `ministral3` / `smollm2` / `smollm3`
        (dense transformers without QK-norm, arbitrary head_dim in {64, 128, 256, 512},
         arbitrary GQA including 3, optional NoPE layers)
      - `qwen3_5` / `qwen3_5_text` / `qwen3_5_moe` / `qwen3_5_moe_text` / `qwen3_next`
        (3:1 hybrid Gated DeltaNet + Full Attention with partial RoPE & output gate,
         dense SwiGLU or Sparse MoE)
      - `gemma4` / `gemma4_text` (dual head_dim 256/512, 4/6-norm residual blocks,
        GeGLU, parallel dense + Sparse MoE, k_eq_v, v_norm, proportional RoPE, layer_scalar)
      - Any custom user architecture registered via `register_native_arch()`.
    """
    if model is None:
        return False
    adapter = resolve_native_arch(model)
    if adapter is None:
        return False
    return adapter.can_load_mlx_model(model, allow_unquantized=allow_unquantized)


def _is_qwen3_mlx_model_supported(
    model: Any,
    *,
    allow_unquantized: bool = False,
) -> bool:
    """Exact compatibility check for stock / fused Qwen3 MLX models."""
    if model is None:
        return False
    args = getattr(model, "args", None)
    if args is None:
        return False

    mtype = str(
        getattr(model, "model_type", None) or getattr(args, "model_type", "") or ""
    ).lower()
    if mtype != "qwen3":
        return False

    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not isinstance(layers, (list, tuple)) or len(layers) == 0:
        return False
    if not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
        return False

    try:
        hidden_size = int(args.hidden_size)
        num_layers = int(args.num_hidden_layers)
        num_heads = int(args.num_attention_heads)
        num_kv_heads = int(args.num_key_value_heads)
        head_dim = int(getattr(args, "head_dim", 128))
        intermediate_size = int(args.intermediate_size)
        vocab_size = int(args.vocab_size)
    except (AttributeError, TypeError, ValueError):
        return False

    if head_dim != 128 or num_layers != len(layers) or vocab_size <= 0:
        return False
    if hidden_size <= 0 or (hidden_size % 64) != 0:
        return False
    if intermediate_size <= 0 or (intermediate_size % 64) != 0:
        return False
    if num_heads <= 0 or num_kv_heads <= 0 or (num_heads % num_kv_heads) != 0:
        return False
    if (num_heads // num_kv_heads) not in (1, 2, 4, 8):
        return False
    if bool(getattr(args, "attention_bias", False)):
        return False

    layer0 = layers[0]
    attn = getattr(layer0, "self_attn", None)
    mlp = getattr(layer0, "mlp", None)
    if attn is None or mlp is None:
        return False
    if not hasattr(layer0, "input_layernorm") or not hasattr(layer0, "post_attention_layernorm"):
        return False

    # Reject MoE / gated-Q / V-norm / non-standard architectures
    if any(hasattr(mlp, attr) for attr in ("switch_mlp", "switch_glu", "experts", "gate")):
        return False
    if getattr(attn, "has_q_gate", False) or hasattr(attn, "v_norm"):
        return False
    if not hasattr(attn, "q_norm") or not hasattr(attn, "k_norm") or not hasattr(attn, "o_proj"):
        return False
    has_qkv = hasattr(attn, "qkv_proj") or all(
        hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj")
    )
    has_mlp = hasattr(mlp, "down_proj") and (
        hasattr(mlp, "gate_up_proj")
        or (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"))
    )
    if not has_qkv or not has_mlp:
        return False

    # Reject linear bias on projections
    sample_projs = [attn.o_proj, mlp.down_proj]
    if hasattr(attn, "qkv_proj"):
        sample_projs.append(attn.qkv_proj)
    else:
        sample_projs.extend([attn.q_proj, attn.k_proj, attn.v_proj])
    if hasattr(mlp, "gate_up_proj"):
        sample_projs.append(mlp.gate_up_proj)
    else:
        sample_projs.extend([mlp.gate_proj, mlp.up_proj])
    if any(_has_linear_bias(p) for p in sample_projs):
        return False

    if not allow_unquantized:
        if not all(_is_affine_qlinear(p) for p in sample_projs):
            return False
    else:
        if not all(_is_affine_qlinear(p) or isinstance(p, nn.Linear) for p in sample_projs):
            return False

    return True


def _coerce_activation_type(value: str | int | None, default: int = SG_ACT_SWIGLU) -> int:
    if value is None:
        return default
    if isinstance(value, int):
        if value in (SG_ACT_SWIGLU, SG_ACT_GEGLU):
            return value
        raise ValueError(f"Unsupported activation_type int: {value}")
    norm = str(value).strip().lower()
    if norm in ("swiglu", "silu"):
        return SG_ACT_SWIGLU
    if "gelu" in norm or norm == "geglu":
        return SG_ACT_GEGLU
    raise ValueError(f"Unsupported activation_type: {value!r}")


def _coerce_kv_mode(value: Literal["fp16", "kivi_q4", "q8"] | str | int | None) -> int:
    if value is None:
        return SG_KV_FP16
    if isinstance(value, int):
        if value in (SG_KV_FP16, SG_KV_KIVI_Q4, SG_KV_Q8):
            return value
        raise ValueError(f"Unsupported kv_mode int: {value}")
    norm = str(value).strip().lower()
    if norm in ("fp16", "f16", "dense"):
        return SG_KV_FP16
    if norm in ("kivi_q4", "kivi4", "kivi"):
        return SG_KV_KIVI_Q4
    if norm in ("q8", "q8_kv", "kv_q8", "q8_affine"):
        return SG_KV_Q8
    raise ValueError(f"Unsupported kv_mode: {value!r} (expected 'fp16', 'kivi_q4', or 'q8')")


def _coerce_softmax_mode(value: str | int | None, default: int = SG_MOE_SOFTMAX_POST_TOPK) -> int:
    if value is None:
        return default
    if isinstance(value, int):
        if value in (SG_MOE_SOFTMAX_POST_TOPK, SG_MOE_SOFTMAX_PRE_TOPK):
            return value
        raise ValueError(f"Unsupported softmax_mode int: {value}")
    norm = str(value).strip().lower()
    if norm in ("post_topk", "post"):
        return SG_MOE_SOFTMAX_POST_TOPK
    if norm in ("pre_topk", "pre"):
        return SG_MOE_SOFTMAX_PRE_TOPK
    raise ValueError(f"Unsupported softmax_mode: {value!r}")


def _is_q4_affine_switch_linear(mod: Any) -> bool:
    if mod is None or _has_linear_bias(mod):
        return False
    w = getattr(mod, "weight", None)
    s = getattr(mod, "scales", None)
    b = getattr(mod, "biases", None)
    if w is None or s is None or b is None:
        return False
    bits = int(getattr(mod, "bits", 0))
    gs = int(getattr(mod, "group_size", 0))
    mode = str(getattr(mod, "mode", "affine")).lower()
    return bits == 4 and mode == "affine" and gs in (64, 128) and len(w.shape) == 3


def _infer_switch_activation_id(switch_mlp: Any, default: int = SG_ACT_SWIGLU) -> int:
    act = getattr(switch_mlp, "activation", None)
    if act is None:
        return default
    name = (type(act).__name__ + " " + str(getattr(act, "__name__", ""))).lower()
    if "geglu" in name or "gelu" in name:
        return SG_ACT_GEGLU
    if "swiglu" in name or "silu" in name:
        return SG_ACT_SWIGLU
    return default


def _extract_router_weight_f16(mod_or_arr: Any) -> tuple[np.ndarray, Any]:
    """Extract `[E, H]` FP16 router weight (zero-copy when already contiguous FP16)."""
    if isinstance(mod_or_arr, (mx.array, np.ndarray)):
        return _as_zero_copy_f16(mod_or_arr)
    if _is_quantized_linear_like(mod_or_arr):
        w = mx.dequantize(
            mod_or_arr.weight,
            mod_or_arr.scales,
            getattr(mod_or_arr, "biases", None),
            group_size=int(mod_or_arr.group_size),
            bits=int(mod_or_arr.bits),
            mode=str(getattr(mod_or_arr, "mode", "affine")).lower(),
        )
        return _as_zero_copy_f16(w)
    return _as_zero_copy_f16(mod_or_arr.weight)


def _extract_router_weight_f32(mod_or_arr: Any) -> np.ndarray:
    """Extract full-precision `[E, H]` FP32 router weight (eliminates FP16 top-k tie flips)."""
    if isinstance(mod_or_arr, (mx.array, np.ndarray)):
        return _as_c_f32(mod_or_arr)
    if _is_quantized_linear_like(mod_or_arr):
        w = mx.dequantize(
            mod_or_arr.weight,
            mod_or_arr.scales,
            getattr(mod_or_arr, "biases", None),
            group_size=int(mod_or_arr.group_size),
            bits=int(mod_or_arr.bits),
            mode=str(getattr(mod_or_arr, "mode", "affine")).lower(),
        )
        return _as_c_f32(w)
    return _as_c_f32(mod_or_arr.weight)


def _extract_shared_mlp_arrays(
    shared_mlp: Any,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(shared_inter, gate_up_q4, gate_up_sb, down_q4, down_sb)` in Q4_AFFINE gs=64."""
    if hasattr(shared_mlp, "gate_up_proj"):
        raw_q4, raw_sb = _extract_qlinear_arrays(shared_mlp.gate_up_proj, SG_QUANT_Q4_AFFINE)
        half_n = raw_q4.shape[0] // 2
        g_q4, u_q4 = raw_q4[:half_n], raw_q4[half_n:]
        g_sb, u_sb = raw_sb[:half_n], raw_sb[half_n:]
    else:
        g_q4, g_sb = _extract_qlinear_arrays(shared_mlp.gate_proj, SG_QUANT_Q4_AFFINE)
        u_q4, u_sb = _extract_qlinear_arrays(shared_mlp.up_proj, SG_QUANT_Q4_AFFINE)
    d_q4, d_sb = _extract_qlinear_arrays(shared_mlp.down_proj, SG_QUANT_Q4_AFFINE)
    shared_inter = int(g_q4.shape[0])
    gu_q4 = np.ascontiguousarray(np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1]))
    gu_sb = np.ascontiguousarray(np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1]))
    return shared_inter, gu_q4, gu_sb, d_q4, d_sb


def extract_moe_layer_spec(
    layer_or_block: Any,
    *,
    top_k: int | None = None,
    softmax_mode: str | int | None = None,
    norm_topk_prob: bool | None = None,
    activation_type: str | int | None = None,
    include_shared_mlp: bool = True,
) -> dict[str, Any]:
    """Extract Sparse MoE weights & routing metadata from an MLX layer or MoE block.

    Supports:
      - `sg_infer.engine.kernels.fused_moe_q4.FusedMoEBlock`
      - `mlx_lm.models.gemma4_text.DecoderLayer` (`router` + `experts.switch_glu` + parallel `mlp`)
      - `mlx_lm.models.qwen3_moe` / `qwen2_moe` / `qwen3_next` decoder layers & SparseMoeBlocks
      - Synthetic MLX MoE layers with `(router|gate)` + `(switch_mlp|switch_glu|experts)`
    """
    if layer_or_block is None:
        raise ValueError("layer_or_block cannot be None")

    # Case 1: FusedMoEBlock directly (or wrapped as layer.mlp)
    fused_cand = (
        layer_or_block
        if all(hasattr(layer_or_block, a) for a in ("w_gate", "s_gate", "b_gate", "w_down"))
        else getattr(layer_or_block, "mlp", None)
    )
    if fused_cand is not None and all(
        hasattr(fused_cand, a) for a in ("w_gate", "s_gate", "b_gate", "w_up", "w_down")
    ):
        rw = (
            fused_cand.get("router_weight")
            if hasattr(fused_cand, "get")
            else getattr(fused_cand, "router_weight", None)
        )
        if rw is None:
            raise ValueError("FusedMoEBlock is missing router_weight")
        rnw = (
            fused_cand.get("router_norm_w")
            if hasattr(fused_cand, "get")
            else getattr(fused_cand, "router_norm_w", None)
        )
        pes = (
            fused_cand.get("router_per_expert_scale")
            if hasattr(fused_cand, "get")
            else getattr(fused_cand, "router_per_expert_scale", None)
        )
        s_mlp = (
            (
                fused_cand.get("shared_mlp")
                if hasattr(fused_cand, "get")
                else getattr(fused_cand, "shared_mlp", None)
            )
            if include_shared_mlp
            else None
        )
        eff_k = int(top_k) if top_k is not None else int(fused_cand.top_k)
        eff_sm = _coerce_softmax_mode(
            softmax_mode
            if softmax_mode is not None
            else getattr(fused_cand, "softmax_mode", "post_topk")
        )
        eff_ntp = (
            bool(norm_topk_prob)
            if norm_topk_prob is not None
            else bool(getattr(fused_cand, "norm_topk_prob", True))
        )
        eff_act = _coerce_activation_type(
            activation_type
            if activation_type is not None
            else getattr(fused_cand, "activation", "swiglu")
        )
        return {
            "num_experts": int(fused_cand.w_gate.shape[0]),
            "top_k": eff_k,
            "hidden_size": int(fused_cand.w_gate.shape[2]) * 8,
            "moe_intermediate_size": int(fused_cand.w_gate.shape[1]),
            "group_size": int(fused_cand.group_size),
            "activation_type": eff_act,
            "softmax_mode": eff_sm,
            "norm_topk_prob": eff_ntp,
            "router_w": rw,
            "router_norm_w": rnw,
            "router_norm_eps": float(getattr(fused_cand, "router_norm_eps", 1e-6)),
            "per_expert_scale": pes,
            "w_gate": fused_cand.w_gate,
            "s_gate": fused_cand.s_gate,
            "b_gate": fused_cand.b_gate,
            "w_up": fused_cand.w_up,
            "s_up": fused_cand.s_up,
            "b_up": fused_cand.b_up,
            "w_down": fused_cand.w_down,
            "s_down": fused_cand.s_down,
            "b_down": fused_cand.b_down,
            "shared_mlp": s_mlp,
            "shared_expert_gate": None,
        }

    # Case 2: Gemma-4 style layer (`layer.router` + `layer.experts.switch_glu` + parallel `layer.mlp`)
    if hasattr(layer_or_block, "router") and hasattr(layer_or_block, "experts"):
        router = layer_or_block.router
        experts = layer_or_block.experts
        switch_glu = getattr(experts, "switch_glu", None) or getattr(experts, "switch_mlp", None)
        if switch_glu is None:
            raise ValueError("MoE experts module missing switch_glu/switch_mlp")
        for pn in ("gate_proj", "up_proj", "down_proj"):
            if not _is_q4_affine_switch_linear(getattr(switch_glu, pn, None)):
                raise ValueError(
                    f"experts.{pn} must be bias-free 4-bit affine QuantizedSwitchLinear (gs=64|128)"
                )
        gp, up, dp = switch_glu.gate_proj, switch_glu.up_proj, switch_glu.down_proj
        if not (int(gp.group_size) == int(up.group_size) == int(dp.group_size)):
            raise ValueError("Mismatched group_size across gate/up/down projections")
        hidden_size = int(gp.weight.shape[2]) * 8
        router_proj = getattr(router, "proj", router)
        if _has_linear_bias(router_proj):
            raise ValueError("Router projection with bias is not supported")
        rnw = None
        if hasattr(router, "scale") and router.scale is not None:
            root_size = float(getattr(router, "_root_size", hidden_size**-0.5))
            rnw = router.scale.astype(mx.float32) * root_size
        elif hasattr(router, "norm_w") and router.norm_w is not None:
            rnw = router.norm_w
        pes = getattr(router, "per_expert_scale", None)
        cfg_obj = getattr(router, "config", None) or getattr(layer_or_block, "config", None)
        eff_k = (
            int(top_k)
            if top_k is not None
            else int(
                getattr(router, "top_k", None)
                or getattr(cfg_obj, "top_k_experts", None)
                or getattr(cfg_obj, "num_experts_per_tok", 8)
            )
        )
        eff_sm = _coerce_softmax_mode(
            softmax_mode
            if softmax_mode is not None
            else getattr(router, "softmax_mode", "post_topk")
        )
        eff_ntp = (
            bool(norm_topk_prob)
            if norm_topk_prob is not None
            else bool(getattr(router, "norm_topk_prob", True))
        )
        eff_act = (
            _coerce_activation_type(activation_type)
            if activation_type is not None
            else _infer_switch_activation_id(switch_glu, default=SG_ACT_GEGLU)
        )
        s_mlp = getattr(layer_or_block, "mlp", None) if include_shared_mlp else None
        return {
            "num_experts": int(gp.weight.shape[0]),
            "top_k": eff_k,
            "hidden_size": hidden_size,
            "moe_intermediate_size": int(gp.weight.shape[1]),
            "group_size": int(gp.group_size),
            "activation_type": eff_act,
            "softmax_mode": eff_sm,
            "norm_topk_prob": eff_ntp,
            "router_w": router_proj,
            "router_norm_w": rnw,
            "router_norm_eps": float(getattr(router, "eps", 1e-6)),
            "per_expert_scale": pes,
            "w_gate": gp.weight,
            "s_gate": gp.scales,
            "b_gate": gp.biases,
            "w_up": up.weight,
            "s_up": up.scales,
            "b_up": up.biases,
            "w_down": dp.weight,
            "s_down": dp.scales,
            "b_down": dp.biases,
            "shared_mlp": s_mlp,
            "shared_expert_gate": None,
        }

    # Case 3: Qwen-MoE / SwitchGLU block (either DecoderLayer with `.mlp` or SparseMoeBlock directly)
    block = getattr(layer_or_block, "mlp", layer_or_block)
    switch_mlp = getattr(block, "switch_mlp", None) or getattr(block, "switch_glu", None)
    gate_mod = getattr(block, "gate", None) or getattr(block, "router", None)
    if switch_mlp is None or gate_mod is None:
        raise ValueError(
            "Unsupported MoE layer topology: expected FusedMoEBlock, Gemma-4 (router+experts), "
            "or Qwen-MoE (gate+switch_mlp)"
        )
    for pn in ("gate_proj", "up_proj", "down_proj"):
        if not _is_q4_affine_switch_linear(getattr(switch_mlp, pn, None)):
            raise ValueError(
                f"switch_mlp.{pn} must be bias-free 4-bit affine QuantizedSwitchLinear (gs=64|128)"
            )
    gp, up, dp = switch_mlp.gate_proj, switch_mlp.up_proj, switch_mlp.down_proj
    if not (int(gp.group_size) == int(up.group_size) == int(dp.group_size)):
        raise ValueError("Mismatched group_size across gate/up/down projections")
    router_proj = getattr(gate_mod, "proj", gate_mod)
    if _has_linear_bias(router_proj):
        raise ValueError("Router projection with bias is not supported")
    hidden_size = int(gp.weight.shape[2]) * 8
    rnw = getattr(block, "router_norm_w", None)
    if rnw is None and hasattr(gate_mod, "scale") and gate_mod.scale is not None:
        root_size = float(getattr(gate_mod, "_root_size", hidden_size**-0.5))
        rnw = gate_mod.scale.astype(mx.float32) * root_size
    pes = getattr(block, "per_expert_scale", None)
    if pes is None:
        pes = getattr(gate_mod, "per_expert_scale", None)
    eff_k = int(top_k) if top_k is not None else int(getattr(block, "top_k", 8))
    default_sm = "pre_topk" if hasattr(block, "gate") else "post_topk"
    eff_sm = _coerce_softmax_mode(
        softmax_mode if softmax_mode is not None else getattr(block, "softmax_mode", default_sm)
    )
    eff_ntp = (
        bool(norm_topk_prob)
        if norm_topk_prob is not None
        else bool(getattr(block, "norm_topk_prob", True))
    )
    eff_act = (
        _coerce_activation_type(activation_type)
        if activation_type is not None
        else _infer_switch_activation_id(switch_mlp, default=SG_ACT_SWIGLU)
    )
    s_mlp = (
        (getattr(block, "shared_expert", None) or getattr(block, "shared_mlp", None))
        if include_shared_mlp
        else None
    )
    s_gate = getattr(block, "shared_expert_gate", None) if (s_mlp is not None) else None
    return {
        "num_experts": int(gp.weight.shape[0]),
        "top_k": eff_k,
        "hidden_size": hidden_size,
        "moe_intermediate_size": int(gp.weight.shape[1]),
        "group_size": int(gp.group_size),
        "activation_type": eff_act,
        "softmax_mode": eff_sm,
        "norm_topk_prob": eff_ntp,
        "router_w": router_proj,
        "router_norm_w": rnw,
        "router_norm_eps": float(
            getattr(block, "router_norm_eps", getattr(gate_mod, "eps", 1e-6))
        ),
        "per_expert_scale": pes,
        "w_gate": gp.weight,
        "s_gate": gp.scales,
        "b_gate": gp.biases,
        "w_up": up.weight,
        "s_up": up.scales,
        "b_up": up.biases,
        "w_down": dp.weight,
        "s_down": dp.scales,
        "b_down": dp.biases,
        "shared_mlp": s_mlp,
        "shared_expert_gate": s_gate,
    }


def is_native_metal_moe_layer_supported(layer: Any) -> bool:
    """Return True iff `layer` (decoder layer or Sparse MoE block) can run on `libsg_metal` MoE kernels.

    Supports Gemma-4 (`router` + `experts.switch_glu` + parallel `mlp`), Qwen-MoE / Qwen3-Next
    (`gate` + `switch_mlp` + optional `shared_expert`), `FusedMoEBlock`, and synthetic MLX MoE
    layers using 4-bit affine `group_size in {64, 128}` expert weights (`E <= 256, top_k <= 16`).
    """
    try:
        spec = extract_moe_layer_spec(layer)
    except Exception:
        return False

    num_experts = int(spec["num_experts"])
    top_k = int(spec["top_k"])
    h = int(spec["hidden_size"])
    i_moe = int(spec["moe_intermediate_size"])
    gs = int(spec["group_size"])
    if not (1 <= num_experts <= 256 and 1 <= top_k <= min(16, num_experts)):
        return False
    if gs not in (64, 128) or h <= 0 or (h % gs) != 0 or i_moe <= 0 or (i_moe % gs) != 0:
        return False

    rw_obj = spec["router_w"]
    if isinstance(rw_obj, (mx.array, np.ndarray)):
        if tuple(rw_obj.shape) != (num_experts, h):
            return False
    elif _is_quantized_linear_like(rw_obj):
        if int(rw_obj.weight.shape[0]) != num_experts:
            return False
    else:
        w = getattr(rw_obj, "weight", None)
        if w is None or tuple(w.shape) != (num_experts, h):
            return False

    s_mlp = spec["shared_mlp"]
    if s_mlp is not None:
        has_gu = hasattr(s_mlp, "gate_up_proj") or (
            hasattr(s_mlp, "gate_proj") and hasattr(s_mlp, "up_proj")
        )
        if not (has_gu and hasattr(s_mlp, "down_proj")):
            return False
        projs = [s_mlp.down_proj] + (
            [s_mlp.gate_up_proj]
            if hasattr(s_mlp, "gate_up_proj")
            else [s_mlp.gate_proj, s_mlp.up_proj]
        )
        if any(_has_linear_bias(p) for p in projs):
            return False
        if not all(_is_affine_qlinear(p) or isinstance(p, nn.Linear) for p in projs):
            return False
        dn_p = s_mlp.down_proj
        sh_inter = (
            int(dn_p.weight.shape[1]) * (32 // int(dn_p.bits))
            if _is_quantized_linear_like(dn_p)
            else int(dn_p.weight.shape[1])
        )
        if sh_inter <= 0 or (sh_inter % 64) != 0:
            return False

    return True


def _coerce_adapter_slot(slot_id: int | str) -> int:
    if isinstance(slot_id, int):
        if 0 <= int(slot_id) <= SG_ADAPTER_POLICY:
            return int(slot_id)
        raise ValueError(f"Invalid adapter slot_id: {slot_id}")
    norm = str(slot_id).strip().lower()
    if norm in _ADAPTER_SLOT_NAMES:
        return _ADAPTER_SLOT_NAMES[norm]
    raise ValueError(f"Unknown adapter slot name: {slot_id!r}")


def _infer_layer_windows(
    *,
    num_layers: int,
    sliding_window: int | None,
    layer_window_sizes: Sequence[int] | None,
    layer_types: Sequence[str] | None = None,
    use_sliding_window: bool = False,
    max_window_layers: int | None = None,
) -> tuple[int, np.ndarray | None]:
    """Return `(default_sliding_window, optional_per_layer_i32_array)`."""
    if layer_window_sizes is not None:
        arr = np.ascontiguousarray([int(w) for w in layer_window_sizes], dtype=np.int32)
        if arr.size != num_layers:
            raise ValueError(
                f"layer_window_sizes length ({arr.size}) must match num_layers ({num_layers})"
            )
        return 0, arr
    win = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0
    if win <= 0:
        return 0, None
    if layer_types:
        arr = np.ascontiguousarray(
            [win if "sliding" in str(lt).lower() else 0 for lt in layer_types[:num_layers]],
            dtype=np.int32,
        )
        if arr.size == num_layers:
            return 0, arr
    if use_sliding_window and max_window_layers is not None and int(max_window_layers) < num_layers:
        cutoff = max(0, int(max_window_layers))
        arr = np.ascontiguousarray(
            [win if i >= cutoff else 0 for i in range(num_layers)],
            dtype=np.int32,
        )
        return 0, arr
    return win, None


def _extract_qlinear_arrays(
    mod: nn.Module,
    quant_mode: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(codes_u32, sb_f16)` from `QuantizedLinear`, `DualPathQuantLinear`, or `Linear`."""
    if _is_quantized_linear_like(mod):
        mode = str(getattr(mod, "mode", "affine")).lower()
        biases = getattr(mod, "biases", None)
        if (
            quant_mode == SG_QUANT_Q4_AFFINE
            and mode == "affine"
            and int(mod.bits) == 4
            and int(mod.group_size) == 64
            and biases is not None
        ):
            sb = mx.stack(
                [mod.scales.astype(mx.float16), biases.astype(mx.float16)], axis=-1
            ).reshape(mod.scales.shape[0], -1)
            mx.eval(mod.weight, sb)
            return _as_c_u32(mod.weight), _as_c_f16(sb)
        w = mx.dequantize(
            mod.weight,
            mod.scales,
            biases,
            group_size=int(mod.group_size),
            bits=int(mod.bits),
            mode=mode,
        )
    else:
        w = mod.weight
    return quantize_q4_affine_mlx(w) if quant_mode == SG_QUANT_Q4_AFFINE else quantize_q4_0_mlx(w)


def _resolve_model_dir(model_path: str | Path) -> Path:
    """Resolve model directory, descending into snapshot hash directory when present."""
    p = Path(model_path).expanduser().resolve()
    if (p / "config.json").exists():
        return p
    # Check standard-gaussian / HF snapshot layout `<dir>/<commit_sha>/config.json`
    for sub in sorted(p.iterdir()):
        if sub.is_dir() and (sub / "config.json").exists():
            return sub
    raise FileNotFoundError(f"No config.json found under {p}")


def _load_tokenizer(model_dir: Path) -> Any:
    """Load tokenizer using transformers / tokenizers (offline, no network)."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    except Exception:
        from tokenizers import Tokenizer

        tok_file = model_dir / "tokenizer.json"
        if tok_file.exists():
            return Tokenizer.from_file(str(tok_file))
        return None


_SAFETENSORS_DTYPE_INFO: dict[str, tuple[Any, int, Any]] = {
    "F16": (np.float16, 2, mx.float16),
    "BF16": (np.uint16, 2, mx.bfloat16),
    "F32": (np.float32, 4, mx.float32),
    "U32": (np.uint32, 4, mx.uint32),
    "I32": (np.int32, 4, mx.int32),
    "U16": (np.uint16, 2, mx.uint16),
    "I16": (np.int16, 2, mx.int16),
    "U8": (np.uint8, 1, mx.uint8),
}


class _SafetensorsStreamer:
    """Zero-mmap, per-tensor & row-strip streaming reader for sharded `.safetensors` checkpoints.

    Parses only the tiny JSON headers up front (`~100 KB`), then reads ONE tensor (or row strip)
    at a time via `seek` + `read` so peak RSS stays bounded by a single transformer layer instead
    of holding the entire BF16/FP16 checkpoint in RAM.
    """

    def __init__(self, model_dir: Path) -> None:
        shards = sorted(glob.glob(str(model_dir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found under {model_dir}")
        self._index: dict[str, tuple[str, int, str, tuple[int, ...], int, int]] = {}
        for sf in shards:
            with open(sf, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len).decode("utf-8"))
                data_base = 8 + header_len
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                shape = tuple(int(d) for d in meta["shape"])
                self._index[key] = (sf, data_base, str(meta["dtype"]), shape, int(start), int(end))

    def has_key(self, key: str) -> bool:
        return key in self._index

    def tensor_meta(self, key: str) -> tuple[str, tuple[int, ...]]:
        _, _, dtype, shape, _, _ = self._index[key]
        return dtype, shape

    @staticmethod
    def _decode_bytes(raw: bytes, dtype_str: str, shape: tuple[int, ...]) -> mx.array:
        np_dtype, _, mx_dtype = _SAFETENSORS_DTYPE_INFO[dtype_str]
        arr_np = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        if dtype_str == "BF16":
            return mx.array(arr_np).view(mx.bfloat16)
        return mx.array(arr_np, dtype=mx_dtype)

    def read_tensor(self, key: str) -> mx.array:
        sf, data_base, dtype_str, shape, start, end = self._index[key]
        with open(sf, "rb") as f:
            f.seek(data_base + start)
            raw = f.read(end - start)
        return self._decode_bytes(raw, dtype_str, shape)

    def read_rows(self, key: str, r0: int, r1: int) -> mx.array:
        """Read contiguous leading-axis slice `[r0:r1, ...]` directly from disk."""
        sf, data_base, dtype_str, shape, start, _ = self._index[key]
        _, itemsize, _ = _SAFETENSORS_DTYPE_INFO[dtype_str]
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_bytes = row_elems * itemsize
        n_rows = r1 - r0
        with open(sf, "rb") as f:
            f.seek(data_base + start + r0 * row_bytes)
            raw = f.read(n_rows * row_bytes)
        return self._decode_bytes(raw, dtype_str, (n_rows, *shape[1:]))

    def read_numpy_raw(self, key: str) -> tuple[np.ndarray, str]:
        """Read tensor directly into a contiguous NumPy array without touching MLX Metal heap."""
        sf, data_base, dtype_str, shape, start, end = self._index[key]
        np_dtype, _, _ = _SAFETENSORS_DTYPE_INFO[dtype_str]
        with open(sf, "rb") as f:
            f.seek(data_base + start)
            raw = f.read(end - start)
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
        return np.ascontiguousarray(arr), dtype_str

    def read_numpy_u32(self, key: str) -> np.ndarray:
        arr, dtype_str = self.read_numpy_raw(key)
        if dtype_str != "U32":
            arr = np.ascontiguousarray(arr, dtype=np.uint32)
        return arr

    def read_numpy_f32(self, key: str) -> np.ndarray:
        arr, dtype_str = self.read_numpy_raw(key)
        if dtype_str == "BF16":
            return np.ascontiguousarray((arr.astype(np.uint32) << 16).view(np.float32))
        if dtype_str == "F32":
            return arr
        return np.ascontiguousarray(arr, dtype=np.float32)

    def read_numpy_f16(self, key: str) -> np.ndarray:
        arr, dtype_str = self.read_numpy_raw(key)
        if dtype_str == "BF16":
            return np.ascontiguousarray(
                (arr.astype(np.uint32) << 16).view(np.float32), dtype=np.float16
            )
        if dtype_str == "F16":
            return arr
        return np.ascontiguousarray(arr, dtype=np.float16)


# ---------------------------------------------------------------------------
# Main Python Engine Wrapper
# ---------------------------------------------------------------------------


class NativeMetalQwen3Engine:
    """Zero-Python-overhead bare-metal Metal 4 Qwen3 engine backed by `libsg_metal.dylib`."""

    def __init__(
        self,
        *,
        config: _SGModelConfig,
        tokenizer: Any = None,
        eos_token_id: int = 151645,
        eos_token_ids: Sequence[int] | None = None,
        metal_source_path: Path | None = None,
    ) -> None:
        self._lib = load_sg_metal_lib()
        self._cfg = config
        self.tokenizer = tokenizer
        self.eos_token_id = int(eos_token_id)
        self.eos_token_ids: tuple[int, ...] = ()
        self._handle: int | None = None
        self.load_time_s: float = 0.0
        self._kv_tokens: list[int] = []
        self._kv_adapter_slot: int = SG_ADAPTER_NONE
        self._pinned_moe_refs: list[Any] = []
        self._moe_layer_meta: dict[int, dict[str, int]] = {}
        self._deltanet_layer_meta: dict[int, dict[str, int]] = {}
        self._embed_scale: float = 1.0
        self._final_logit_softcap: float = 0.0
        self.model_dir: Path | None = None
        self._vision_encoder: Any = None
        self._multimodal_prefill_override: tuple[list[int], np.ndarray, int] | None = None

        err = ctypes.create_string_buffer(1024)
        mpath = str(metal_source_path or _METAL_PATH).encode("utf-8")
        handle = self._lib.sg_engine_create(ctypes.byref(self._cfg), mpath, err, len(err))
        if not handle:
            raise RuntimeError(f"sg_engine_create failed: {err.value.decode('utf-8', 'replace')}")
        self._handle = int(handle)
        init_eos = (
            tuple(int(x) for x in eos_token_ids if int(x) >= 0)
            if eos_token_ids is not None
            else _resolve_eos_token_ids({}, {}, tokenizer, fallback_eos_id=self.eos_token_id)
        )
        if init_eos:
            self.set_eos_token_ids(init_eos)

    def set_eos_token_ids(self, eos_ids: Sequence[int]) -> None:
        """Configure up to 16 engine-level multi-EOS stop token IDs inside `libsg_metal`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        deduped: list[int] = []
        for raw in eos_ids:
            tid = int(raw)
            if tid >= 0 and tid not in deduped:
                deduped.append(tid)
                if len(deduped) >= 16:
                    break
        self.eos_token_ids = tuple(deduped)
        if deduped:
            self.eos_token_id = deduped[0]
            arr = np.ascontiguousarray(deduped, dtype=np.int32)
            rc = self._lib.sg_engine_set_eos_ids(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(arr.size),
            )
        else:
            rc = self._lib.sg_engine_set_eos_ids(self._handle, None, 0)
        if rc != 0:
            raise RuntimeError("sg_engine_set_eos_ids failed")

    @property
    def vocab_size(self) -> int:
        return int(self._cfg.vocab_size)

    @property
    def hidden_size(self) -> int:
        return int(self._cfg.hidden_size)

    @property
    def num_layers(self) -> int:
        return int(self._cfg.num_layers)

    @property
    def max_seq_len(self) -> int:
        return int(self._cfg.max_seq_len)

    @property
    def activation_type(self) -> str:
        return "geglu" if int(self._cfg.activation_type) == SG_ACT_GEGLU else "swiglu"

    @property
    def kv_mode(self) -> str:
        mode = int(self._cfg.kv_mode)
        if mode == SG_KV_KIVI_Q4:
            return "kivi_q4"
        if mode == SG_KV_Q8:
            return "q8"
        return "fp16"

    @property
    def kv_len(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.sg_engine_kv_len(self._handle))

    @property
    def kv_cap(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.sg_engine_kv_cap(self._handle))

    @property
    def kv_tokens(self) -> tuple[int, ...]:
        return tuple(self._kv_tokens)

    @property
    def active_lora_slot(self) -> int:
        if not self._handle:
            return SG_ADAPTER_NONE
        return self.stats().active_adapter_slot

    def close(self) -> None:
        self.unload_vision_encoder()
        if self._handle:
            self._lib.sg_engine_destroy(self._handle)
            self._handle = None
        # Release pinned zero-copy unified memory refs ONLY after Metal buffers are destroyed
        self._pinned_moe_refs.clear()
        self._moe_layer_meta.clear()
        self._deltanet_layer_meta.clear()

    def unload_vision_encoder(self) -> None:
        """Release any lazily loaded native vision encoder weights from unified memory."""
        enc = getattr(self, "_vision_encoder", None)
        if enc is not None:
            if hasattr(enc, "unload"):
                enc.unload()
            self._vision_encoder = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> NativeMetalQwen3Engine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _begin_load(self, layer_has_dense_mlp: Sequence[bool | int] | None = None) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        flags_arr = None
        flags_ptr = None
        if layer_has_dense_mlp is not None:
            flags_arr = np.ascontiguousarray(
                [int(x) if isinstance(x, int) and not isinstance(x, bool) else (1 if x else 0)
                 for x in layer_has_dense_mlp],
                dtype=np.uint8,
            )
            flags_ptr = flags_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_begin_load(self._handle, flags_ptr, err, len(err))
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_begin_load failed: {err.value.decode('utf-8', 'replace')}"
            )

    def _load_layer(self, layer_idx: int, ly: dict[str, Any]) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        q_norm = ly.get("q_norm")
        k_norm = ly.get("k_norm")
        qkv_q4 = ly.get("qkv_q4")
        qkv_sb = ly.get("qkv_sb")
        o_q4 = ly.get("o_q4")
        o_sb = ly.get("o_sb")
        gu_q4 = ly.get("gate_up_q4")
        gu_sb = ly.get("gate_up_sb")
        dn_q4 = ly.get("down_q4")
        dn_sb = ly.get("down_sb")
        lw = _SGLayerWeights(
            input_norm_f16=ly["input_norm"].ctypes.data,
            post_norm_f16=ly["post_norm"].ctypes.data,
            q_norm_f16=q_norm.ctypes.data if q_norm is not None else 0,
            k_norm_f16=k_norm.ctypes.data if k_norm is not None else 0,
            qkv_q4=qkv_q4.ctypes.data if qkv_q4 is not None else 0,
            qkv_sb=qkv_sb.ctypes.data if qkv_sb is not None else 0,
            o_q4=o_q4.ctypes.data if o_q4 is not None else 0,
            o_sb=o_sb.ctypes.data if o_sb is not None else 0,
            gate_up_q4=gu_q4.ctypes.data if gu_q4 is not None else 0,
            gate_up_sb=gu_sb.ctypes.data if gu_sb is not None else 0,
            down_q4=dn_q4.ctypes.data if dn_q4 is not None else 0,
            down_sb=dn_sb.ctypes.data if dn_sb is not None else 0,
        )
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_load_layer(
            self._handle, int(layer_idx), ctypes.byref(lw), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_load_layer({layer_idx}) failed: "
                f"{err.value.decode('utf-8', 'replace')}"
            )

    def _load_head(
        self,
        *,
        embed_f16: np.ndarray | None,
        head_q4: np.ndarray,
        head_sb: np.ndarray,
        head_err_f16: np.ndarray | None,
        final_norm_f16: np.ndarray,
    ) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_load_head(
            self._handle,
            embed_f16.ctypes.data if embed_f16 is not None else 0,
            head_q4.ctypes.data,
            head_sb.ctypes.data,
            head_err_f16.ctypes.data if head_err_f16 is not None else 0,
            final_norm_f16.ctypes.data,
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_load_head failed: {err.value.decode('utf-8', 'replace')}"
            )

    def _load_head_q8(
        self,
        *,
        head_q8_u32: np.ndarray,
        head_sb_f16: np.ndarray,
        final_norm_f16: np.ndarray,
    ) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        q8_c = np.ascontiguousarray(head_q8_u32, dtype=np.uint32)
        sb_c = np.ascontiguousarray(head_sb_f16, dtype=np.float16)
        fn_c = np.ascontiguousarray(final_norm_f16, dtype=np.float16)
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_load_head_q8(
            self._handle,
            q8_c.ctypes.data,
            sb_c.ctypes.data,
            fn_c.ctypes.data,
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_load_head_q8 failed: {err.value.decode('utf-8', 'replace')}"
            )

    def _load_screened_q8_head(
        self,
        *,
        head_qhi_u32: np.ndarray,
        head_q8_sb_f16: np.ndarray,
        head_qlo_u8: np.ndarray,
        final_norm_f16: np.ndarray,
        block_ids_u32: np.ndarray,
        err_bounds_f16: np.ndarray,
        num_blocks: int,
        act_pca_q_f32: np.ndarray | None = None,
        act_pca_wq_f16: np.ndarray | None = None,
        certify_margin: float = 0.0,
        final_logit_softcap: float = 0.0,
    ) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        qhi_c = np.ascontiguousarray(head_qhi_u32, dtype=np.uint32)
        sb_c = np.ascontiguousarray(head_q8_sb_f16, dtype=np.float16)
        qlo_c = np.ascontiguousarray(head_qlo_u8, dtype=np.uint8)
        fn_c = np.ascontiguousarray(final_norm_f16, dtype=np.float16)
        bid_c = np.ascontiguousarray(block_ids_u32, dtype=np.uint32)
        err_c = np.ascontiguousarray(err_bounds_f16, dtype=np.float16)
        p_rank = 0
        q_c: np.ndarray | None = None
        wq_c: np.ndarray | None = None
        if act_pca_q_f32 is not None and act_pca_wq_f16 is not None:
            q_c = np.ascontiguousarray(act_pca_q_f32, dtype=np.float32)
            wq_c = np.ascontiguousarray(act_pca_wq_f16, dtype=np.float16)
            p_rank = int(q_c.shape[1])

        desc = _SGScreenedQ8HeadDesc(
            head_qhi_u32=qhi_c.ctypes.data,
            head_q8_sb_f16=sb_c.ctypes.data,
            head_qlo_u8=qlo_c.ctypes.data,
            final_norm_f16=fn_c.ctypes.data,
            num_blocks=int(num_blocks),
            num_err_cols=int(err_c.shape[1]),
            block_ids_u32=bid_c.ctypes.data,
            err_bounds_f16=err_c.ctypes.data,
            act_pca_rank=p_rank,
            act_pca_q_f32=q_c.ctypes.data if q_c is not None else 0,
            act_pca_wq_f16=wq_c.ctypes.data if wq_c is not None else 0,
            certify_margin=float(certify_margin),
            final_logit_softcap=float(final_logit_softcap),
        )
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_load_screened_q8_head(
            self._handle,
            ctypes.byref(desc),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_load_screened_q8_head failed: {err.value.decode('utf-8', 'replace')}"
            )

    def _end_load(self) -> None:
        if not self._handle:
            raise RuntimeError("Engine has been closed")
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_engine_end_load(self._handle, err, len(err))
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_end_load failed: {err.value.decode('utf-8', 'replace')}"
            )

    def _upload_weights(
        self,
        *,
        embed_f16: np.ndarray | None,
        head_q4: np.ndarray,
        head_sb: np.ndarray,
        head_err_f16: np.ndarray | None,
        final_norm_f16: np.ndarray,
        layers: list[dict[str, np.ndarray]],
    ) -> None:
        has_dense = [ly.get("gate_up_q4") is not None for ly in layers]
        self._begin_load(has_dense)
        for i, ly in enumerate(layers):
            self._load_layer(i, ly)
        self._load_head(
            embed_f16=embed_f16,
            head_q4=head_q4,
            head_sb=head_sb,
            head_err_f16=head_err_f16,
            final_norm_f16=final_norm_f16,
        )
        self._end_load()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        quantize_bits: int = 4,
        group_size: int = 64,
        quant_mode: str | None = None,
        head_mode: str | int = "auto",
        use_q4_embed: bool | None = None,
        max_seq_len: int = 8192,
        max_batch_tokens: int = 2048,
        activation_type: str | int | None = None,
        sliding_window: int | None = None,
        layer_window_sizes: Sequence[int] | None = None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"] = "fp16",
        kivi_n_sinks: int = 4,
        kivi_residual_window: int = 64,
        screen_q8_sidecar_path: str | Path | None = None,
        screen_q8_certify_margin: float = 0.0,
    ) -> NativeMetalQwen3Engine:
        """Stream a local HF/MLX checkpoint layer-by-layer into Metal 4 via the arch registry.

        Automatically selects the registered `NativeArchAdapter` for `config.json`'s `model_type`
        (`qwen3`, `llama`, `mistral`, `mistral3`, `ministral3`, `smollm2`, `smollm3`, `qwen3_5`,
        `qwen3_5_text`, `qwen3_5_moe`, `qwen3_next`, `gemma4`, `gemma4_text`, or any custom
        architecture registered via `register_native_arch()`).

        When `head_mode="auto"` (default), inspects checkpoint metadata on CPU via
        `resolve_auto_head_mode()` and selects `"screen_q8"` (lossless screened exact Q8
        `lm_head`) for 8-bit `group_size=64` affine tied-head checkpoints whose adapter supports
        `SG_HEAD_SCREEN_Q8`, or `"q4_argmax"` otherwise. Explicit values (`"q4_argmax"`,
        `"screen_q8"`, `"q8_argmax"`, `"screen_fp16"`, or int enum codes) are honored directly.
        """
        t0 = time.perf_counter()
        if int(quantize_bits) != 4:
            raise ValueError(f"NativeMetalEngine requires quantize_bits=4, got {quantize_bits}")
        if quant_mode is not None:
            qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        else:
            if int(group_size) == 64:
                qmode = SG_QUANT_Q4_AFFINE
            elif int(group_size) == 32:
                qmode = SG_QUANT_Q4_0
            else:
                raise ValueError(f"Unsupported group_size={group_size}; expected 64 or 32")

        is_auto_head = isinstance(head_mode, str) and head_mode.strip().lower() == "auto"
        hmode = SG_HEAD_Q4_ARGMAX if is_auto_head else _coerce_head_mode(head_mode)
        model_dir = _resolve_model_dir(model_path)
        cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if is_auto_head:
            hmode = _coerce_head_mode(
                resolve_auto_head_mode(model_dir, cfg_dict, quant_mode=qmode)
            )

        adapter = resolve_native_arch(cfg_dict)
        if adapter is None:
            mtype = _extract_config_model_types(cfg_dict)
            raise ValueError(
                f"Unsupported native Metal architecture {mtype!r}. "
                f"Registered architectures: {sorted(list_registered_native_archs())}"
            )
        if not adapter.can_load_config(cfg_dict):
            mtype = _extract_config_model_types(cfg_dict)
            raise ValueError(
                f"Checkpoint config for {mtype!r} is not supported by {type(adapter).__name__} "
                f"(check head_dim, hidden_size % 64, bias, or exotic scaling flags)."
            )

        streamer = _SafetensorsStreamer(model_dir)
        streamer._screen_q8_sidecar_path = screen_q8_sidecar_path  # type: ignore[attr-defined]
        streamer._screen_q8_certify_margin = float(screen_q8_certify_margin)  # type: ignore[attr-defined]
        tok = _load_tokenizer(model_dir)
        engine = adapter.load_from_pretrained(
            cls,
            model_dir=model_dir,
            cfg_dict=cfg_dict,
            streamer=streamer,
            quant_mode=qmode,
            head_mode=hmode,
            use_q4_embed=use_q4_embed,
            max_seq_len=max_seq_len,
            max_batch_tokens=max_batch_tokens,
            activation_type=activation_type,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
            kv_mode=kv_mode,
            kivi_n_sinks=kivi_n_sinks,
            kivi_residual_window=kivi_residual_window,
            tokenizer=tok,
        )
        gen_cfg_dict: dict[str, Any] | None = None
        gen_cfg_path = model_dir / "generation_config.json"
        if gen_cfg_path.is_file():
            try:
                loaded_gen = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded_gen, dict):
                    gen_cfg_dict = loaded_gen
            except Exception:
                gen_cfg_dict = None
        resolved_eos = _resolve_eos_token_ids(
            _resolve_text_config(cfg_dict),
            cfg_dict,
            tok,
            generation_config=gen_cfg_dict,
            fallback_eos_id=engine.eos_token_id,
        )
        if resolved_eos:
            engine.set_eos_token_ids(resolved_eos)
        engine.model_dir = model_dir
        engine.load_time_s = time.perf_counter() - t0
        return engine

    @classmethod
    def _from_pretrained_qwen3(
        cls,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        *,
        qmode: int,
        hmode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tok: Any,
    ) -> NativeMetalQwen3Engine:
        """Original bit-exact Qwen3 streaming loader (100% untouched fast path)."""
        quant_cfg = cfg_dict.get("quantization") or {}
        ckpt_bits = int(quant_cfg.get("bits", 4))
        ckpt_gs = int(quant_cfg.get("group_size", 64))

        tie_emb = bool(cfg_dict.get("tie_word_embeddings", True))
        if use_q4_embed is None:
            use_q4_embed = tie_emb and (hmode == SG_HEAD_Q4_ARGMAX) and (qmode == SG_QUANT_Q4_AFFINE)

        rope_theta = float(
            cfg_dict.get("rope_theta")
            or (cfg_dict.get("rope_parameters") or {}).get("rope_theta", 1000000.0)
        )
        eos_raw = cfg_dict.get("eos_token_id", 151645)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        num_layers = int(cfg_dict["num_hidden_layers"])

        raw_act = (
            activation_type
            if activation_type is not None
            else (cfg_dict.get("hidden_activation") or cfg_dict.get("hidden_act") or "swiglu")
        )
        act_id = _coerce_activation_type(raw_act)
        eff_sw = (
            sliding_window
            if sliding_window is not None
            else (
                cfg_dict.get("sliding_window")
                if cfg_dict.get("use_sliding_window") or cfg_dict.get("layer_types")
                else None
            )
        )
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=cfg_dict.get("layer_types"),
            use_sliding_window=bool(cfg_dict.get("use_sliding_window", False)),
            max_window_layers=cfg_dict.get("max_window_layers"),
        )

        sg_cfg = _SGModelConfig(
            hidden_size=int(cfg_dict["hidden_size"]),
            num_layers=num_layers,
            num_heads=int(cfg_dict["num_attention_heads"]),
            num_kv_heads=int(cfg_dict["num_key_value_heads"]),
            head_dim=int(cfg_dict.get("head_dim", 128)),
            intermediate_size=int(cfg_dict["intermediate_size"]),
            vocab_size=int(cfg_dict["vocab_size"]),
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=float(cfg_dict.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            quant_mode=qmode,
            head_mode=hmode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        quant_fn = quantize_q4_affine_mlx if qmode == SG_QUANT_Q4_AFFINE else quantize_q4_0_mlx

        def _stream_q4_tensor(prefix: str) -> tuple[np.ndarray, np.ndarray]:
            w_key = f"{prefix}.weight"
            s_key = f"{prefix}.scales"
            b_key = f"{prefix}.biases"
            if streamer.has_key(s_key) and streamer.has_key(b_key):
                w_mx = streamer.read_tensor(w_key)
                s_mx = streamer.read_tensor(s_key)
                b_mx = streamer.read_tensor(b_key)
                k_packed = int(w_mx.shape[-1])
                n_groups = int(s_mx.shape[-1])
                in_bits = ckpt_bits if ckpt_bits in (4, 8) else 4
                in_gs = (k_packed * (32 // in_bits)) // max(1, n_groups)
                if in_bits == 4 and in_gs == 64 and qmode == SG_QUANT_Q4_AFFINE:
                    sb = mx.stack(
                        [s_mx.astype(mx.float16), b_mx.astype(mx.float16)], axis=-1
                    ).reshape(s_mx.shape[0], -1)
                    mx.eval(w_mx, sb)
                    out = (_as_c_u32(w_mx), _as_c_f16(sb))
                    del w_mx, s_mx, b_mx, sb
                    return out
                w_dq = mx.dequantize(w_mx, s_mx, b_mx, group_size=in_gs, bits=in_bits)
                del w_mx, s_mx, b_mx
                out = quant_fn(w_dq)
                del w_dq
                return out

            _, shape = streamer.tensor_meta(w_key)
            n_rows, k_cols = int(shape[0]), int(shape[1])
            # Stream large [V, H] unquantized matrices in 16K-row strips to cap temporary RAM (<90 MB)!
            if n_rows > 16384:
                sb_cols = (2 * (k_cols // 64)) if qmode == SG_QUANT_Q4_AFFINE else (k_cols // 32)
                codes_all = np.empty((n_rows, k_cols // 8), dtype=np.uint32)
                sb_all = np.empty((n_rows, sb_cols), dtype=np.float16)
                for r0 in range(0, n_rows, 16384):
                    r1 = min(r0 + 16384, n_rows)
                    w_strip = streamer.read_rows(w_key, r0, r1)
                    c_s, sb_s = quant_fn(w_strip)
                    codes_all[r0:r1] = c_s
                    sb_all[r0:r1] = sb_s
                    del w_strip, c_s, sb_s
                    mx.clear_cache()
                return np.ascontiguousarray(codes_all), np.ascontiguousarray(sb_all)

            w_mx = streamer.read_tensor(w_key)
            out = quant_fn(w_mx)
            del w_mx
            return out

        def _stream_f16_tensor(prefix: str) -> mx.array:
            w_key = f"{prefix}.weight"
            s_key = f"{prefix}.scales"
            b_key = f"{prefix}.biases"
            if streamer.has_key(s_key) and streamer.has_key(b_key):
                w_mx = streamer.read_tensor(w_key)
                s_mx = streamer.read_tensor(s_key)
                b_mx = streamer.read_tensor(b_key)
                in_bits = ckpt_bits if ckpt_bits in (4, 8) else 4
                in_gs = (int(w_mx.shape[-1]) * (32 // in_bits)) // max(1, int(s_mx.shape[-1]))
                if in_gs <= 0:
                    in_gs = ckpt_gs
                out = mx.dequantize(w_mx, s_mx, b_mx, group_size=in_gs, bits=in_bits)
                del w_mx, s_mx, b_mx
                return out
            return streamer.read_tensor(w_key)

        engine = cls(config=sg_cfg, tokenizer=tok, eos_token_id=eos_id)
        try:
            engine._begin_load([True] * num_layers)
            for i in range(num_layers):
                p = f"model.layers.{i}"
                q_q4, q_sb = _stream_q4_tensor(f"{p}.self_attn.q_proj")
                k_q4, k_sb = _stream_q4_tensor(f"{p}.self_attn.k_proj")
                v_q4, v_sb = _stream_q4_tensor(f"{p}.self_attn.v_proj")
                qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb

                o_q4, o_sb = _stream_q4_tensor(f"{p}.self_attn.o_proj")

                g_q4, g_sb = _stream_q4_tensor(f"{p}.mlp.gate_proj")
                u_q4, u_sb = _stream_q4_tensor(f"{p}.mlp.up_proj")
                gu_q4 = np.ascontiguousarray(
                    np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                )
                gu_sb = np.ascontiguousarray(
                    np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                )
                del g_q4, g_sb, u_q4, u_sb

                d_q4, d_sb = _stream_q4_tensor(f"{p}.mlp.down_proj")

                ly_dict = {
                    "input_norm": _as_c_f16(streamer.read_tensor(f"{p}.input_layernorm.weight")),
                    "post_norm": _as_c_f16(
                        streamer.read_tensor(f"{p}.post_attention_layernorm.weight")
                    ),
                    "q_norm": _as_c_f16(streamer.read_tensor(f"{p}.self_attn.q_norm.weight")),
                    "k_norm": _as_c_f16(streamer.read_tensor(f"{p}.self_attn.k_norm.weight")),
                    "qkv_q4": qkv_q4,
                    "qkv_sb": qkv_sb,
                    "o_q4": o_q4,
                    "o_sb": o_sb,
                    "gate_up_q4": gu_q4,
                    "gate_up_sb": gu_sb,
                    "down_q4": d_q4,
                    "down_sb": d_sb,
                }
                engine._load_layer(i, ly_dict)
                del ly_dict, qkv_q4, qkv_sb, o_q4, o_sb, gu_q4, gu_sb, d_q4, d_sb
                mx.clear_cache()

            emb_prefix = "model.embed_tokens"
            head_prefix = (
                emb_prefix
                if (tie_emb or not streamer.has_key("lm_head.weight"))
                else "lm_head"
            )
            head_q4, head_sb = _stream_q4_tensor(head_prefix)
            embed_f16_np: np.ndarray | None = None
            head_err_np: np.ndarray | None = None

            need_fp16_embed = (hmode == SG_HEAD_SCREEN_FP16) or (not use_q4_embed)
            if need_fp16_embed:
                emb_mx = _stream_f16_tensor(emb_prefix)
                embed_f16_np = _as_c_f16(emb_mx)
                if hmode == SG_HEAD_SCREEN_FP16:
                    head_mx = (
                        emb_mx if head_prefix == emb_prefix else _stream_f16_tensor(head_prefix)
                    )
                    head_err_np = compute_head_error_bounds(head_mx, head_q4, head_sb, qmode)
                    if head_mx is not emb_mx:
                        del head_mx
                del emb_mx
                mx.clear_cache()

            final_norm_np = _as_c_f16(streamer.read_tensor("model.norm.weight"))
            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            del head_q4, head_sb, embed_f16_np, head_err_np, final_norm_np
            gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise

        return engine

    @classmethod
    def from_mlx_model(
        cls,
        model: nn.Module,
        tokenizer: Any = None,
        *,
        quant_mode: str = "q4_affine",
        head_mode: str = "q4_argmax",
        use_q4_embed: bool | None = None,
        max_seq_len: int = 4096,
        max_batch_tokens: int = 2048,
        eos_token_id: int = 151645,
        activation_type: str | int | None = None,
        sliding_window: int | None = None,
        layer_window_sizes: Sequence[int] | None = None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"] = "fp16",
        kivi_n_sinks: int = 4,
        kivi_residual_window: int = 64,
        layer_scalars: Sequence[float] | None = None,
        shared_kv_from_layer: Sequence[int] | None = None,
        deltanet_layers: dict[int, dict[str, Any]] | None = None,
        ple_hooks: dict[int, dict[str, Any]] | None = None,
        release_mlx_weights: bool = False,
    ) -> NativeMetalQwen3Engine:
        """Stream an in-memory MLX model layer-by-layer into Metal 4 via the arch registry.

        Supports Qwen3, Llama/Mistral/SmolLM2/SmolLM3, Qwen3.5/Qwen3-Next Hybrid DeltaNet,
        Gemma-4 (dense & Sparse MoE), and any custom architecture registered via
        `register_native_arch()`.
        """
        t0 = time.perf_counter()
        adapter = resolve_native_arch(model)
        if adapter is not None and not isinstance(adapter, Qwen3NativeAdapter):
            engine = adapter.load_from_mlx_model(
                cls,
                model,
                tokenizer,
                quant_mode=quant_mode,
                head_mode=head_mode,
                use_q4_embed=use_q4_embed,
                max_seq_len=max_seq_len,
                max_batch_tokens=max_batch_tokens,
                eos_token_id=eos_token_id,
                activation_type=activation_type,
                sliding_window=sliding_window,
                layer_window_sizes=layer_window_sizes,
                kv_mode=kv_mode,
                kivi_n_sinks=kivi_n_sinks,
                kivi_residual_window=kivi_residual_window,
                release_mlx_weights=release_mlx_weights,
            )
            args_dict: dict[str, Any] = {}
            for holder in (getattr(model, "args", None), getattr(getattr(model, "language_model", None), "args", None)):
                if holder is not None and hasattr(holder, "eos_token_id"):
                    args_dict["eos_token_id"] = getattr(holder, "eos_token_id")
                    break
            resolved_eos = _resolve_eos_token_ids(
                args_dict,
                {},
                tokenizer,
                fallback_eos_id=engine.eos_token_id,
            )
            if resolved_eos:
                engine.set_eos_token_ids(resolved_eos)
            engine.load_time_s = time.perf_counter() - t0
            return engine

        return cls._from_mlx_model_qwen3(
            model,
            tokenizer=tokenizer,
            quant_mode=quant_mode,
            head_mode=head_mode,
            use_q4_embed=use_q4_embed,
            max_seq_len=max_seq_len,
            max_batch_tokens=max_batch_tokens,
            eos_token_id=eos_token_id,
            activation_type=activation_type,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
            kv_mode=kv_mode,
            kivi_n_sinks=kivi_n_sinks,
            kivi_residual_window=kivi_residual_window,
            layer_scalars=layer_scalars,
            shared_kv_from_layer=shared_kv_from_layer,
            deltanet_layers=deltanet_layers,
            ple_hooks=ple_hooks,
            release_mlx_weights=release_mlx_weights,
        )

    @classmethod
    def _from_mlx_model_qwen3(
        cls,
        model: nn.Module,
        tokenizer: Any = None,
        *,
        quant_mode: str = "q4_affine",
        head_mode: str = "q4_argmax",
        use_q4_embed: bool | None = None,
        max_seq_len: int = 4096,
        max_batch_tokens: int = 2048,
        eos_token_id: int = 151645,
        activation_type: str | int | None = None,
        sliding_window: int | None = None,
        layer_window_sizes: Sequence[int] | None = None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"] = "fp16",
        kivi_n_sinks: int = 4,
        kivi_residual_window: int = 64,
        layer_scalars: Sequence[float] | None = None,
        shared_kv_from_layer: Sequence[int] | None = None,
        deltanet_layers: dict[int, dict[str, Any]] | None = None,
        ple_hooks: dict[int, dict[str, Any]] | None = None,
        release_mlx_weights: bool = False,
    ) -> NativeMetalQwen3Engine:
        """Original bit-exact MLX Qwen3 loader (100% untouched fast path)."""
        t0 = time.perf_counter()
        args = model.args
        qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        hmode = SG_HEAD_SCREEN_FP16 if head_mode == "screen_fp16" else SG_HEAD_Q4_ARGMAX
        tie_emb = bool(args.tie_word_embeddings)
        if use_q4_embed is None:
            is_q_emb = isinstance(
                model.model.embed_tokens, nn.QuantizedEmbedding
            ) or _is_quantized_linear_like(model.model.embed_tokens)
            use_q4_embed = (
                tie_emb
                and (qmode == SG_QUANT_Q4_AFFINE)
                and (is_q_emb or hmode == SG_HEAD_Q4_ARGMAX)
            )

        num_layers = int(args.num_hidden_layers)
        moe_layer_indices = {
            i for i, ly in enumerate(model.model.layers) if is_native_metal_moe_layer_supported(ly)
        }
        has_any_dense_mlp = len(moe_layer_indices) < num_layers
        dense_intermediate = int(getattr(args, "intermediate_size", 0)) if has_any_dense_mlp else 0

        if activation_type is not None:
            act_id = _coerce_activation_type(activation_type)
        else:
            mlp0 = getattr(model.model.layers[0], "mlp", None)
            if type(mlp0).__name__ == "FusedGeGLUMLP":
                act_id = SG_ACT_GEGLU
            else:
                raw_act = getattr(args, "hidden_activation", None) or getattr(
                    args, "hidden_act", "swiglu"
                )
                act_id = _coerce_activation_type(raw_act)

        args_sw = getattr(args, "sliding_window", None)
        args_lt = getattr(args, "layer_types", None)
        args_use_sw = bool(getattr(args, "use_sliding_window", False))
        eff_sw = (
            sliding_window
            if sliding_window is not None
            else (args_sw if (args_use_sw or args_lt) else None)
        )
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=args_lt,
            use_sliding_window=args_use_sw,
            max_window_layers=getattr(args, "max_window_layers", None),
        )

        sg_cfg = _SGModelConfig(
            hidden_size=int(args.hidden_size),
            num_layers=num_layers,
            num_heads=int(args.num_attention_heads),
            num_kv_heads=int(args.num_key_value_heads),
            head_dim=int(args.head_dim),
            intermediate_size=dense_intermediate,
            vocab_size=int(args.vocab_size),
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=float(args.rms_norm_eps),
            rope_theta=float(args.rope_theta),
            quant_mode=qmode,
            head_mode=hmode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        def _extract_emb_or_head_f16(mod: Any) -> mx.array:
            if isinstance(mod, nn.QuantizedEmbedding) or _is_quantized_linear_like(mod):
                return mx.dequantize(
                    mod.weight,
                    mod.scales,
                    mod.biases,
                    group_size=int(mod.group_size),
                    bits=int(mod.bits),
                )
            return mod.weight

        engine = cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_token_id)
        try:
            dn_indices = set(deltanet_layers.keys()) if deltanet_layers else set()
            # Pre-attach DeltaNet & Gemma-4 hooks BEFORE begin_load so begin_load allocates 0 KV
            # bytes for DeltaNet & shared-KV layers and skips unused QKV/O weights on DeltaNet!
            if deltanet_layers:
                for l_idx, dn_spec in sorted(deltanet_layers.items()):
                    engine.set_deltanet_layer_weights(int(l_idx), **dn_spec)

            for l_idx in range(num_layers):
                ly_mod = model.model.layers[l_idx]
                sc_val = (
                    float(layer_scalars[l_idx])
                    if layer_scalars is not None
                    else (
                        float(np.asarray(ly_mod.layer_scalar).reshape(-1)[0])
                        if getattr(ly_mod, "layer_scalar", None) is not None
                        else 1.0
                    )
                )
                sh_src = (
                    int(shared_kv_from_layer[l_idx])
                    if shared_kv_from_layer is not None
                    else int(getattr(ly_mod, "shared_kv_from_layer", -1))
                )
                ple_spec = ple_hooks.get(l_idx) if ple_hooks else None
                q_only = False
                if sh_src >= 0 and l_idx not in dn_indices:
                    attn_m = getattr(ly_mod, "self_attn", None)
                    q_only = attn_m is not None and (
                        not hasattr(attn_m, "k_proj") and not hasattr(attn_m, "qkv_proj")
                    )
                if abs(sc_val - 1.0) > 1e-7 or sh_src >= 0 or ple_spec is not None:
                    engine.set_gemma4_layer_hooks(
                        l_idx,
                        layer_scalar=sc_val,
                        shared_kv_from_layer=sh_src,
                        q_only_proj=q_only,
                        **(ple_spec or {}),
                    )

            has_dense_flags = [i not in moe_layer_indices for i in range(num_layers)]
            engine._begin_load(has_dense_flags)

            for l_idx, layer in enumerate(model.model.layers):
                entry: dict[str, Any] = {
                    "input_norm": _as_c_f16(layer.input_layernorm.weight),
                    "post_norm": _as_c_f16(layer.post_attention_layernorm.weight),
                    "q_norm": None,
                    "k_norm": None,
                    "qkv_q4": None,
                    "qkv_sb": None,
                    "o_q4": None,
                    "o_sb": None,
                    "gate_up_q4": None,
                    "gate_up_sb": None,
                    "down_q4": None,
                    "down_sb": None,
                }
                if l_idx not in dn_indices:
                    attn = layer.self_attn
                    sh_src = (
                        int(shared_kv_from_layer[l_idx])
                        if shared_kv_from_layer is not None
                        else int(getattr(layer, "shared_kv_from_layer", -1))
                    )
                    if hasattr(attn, "qkv_proj"):
                        qkv_q4, qkv_sb = _extract_qlinear_arrays(attn.qkv_proj, qmode)
                    elif sh_src >= 0 and not hasattr(attn, "k_proj"):
                        qkv_q4, qkv_sb = _extract_qlinear_arrays(attn.q_proj, qmode)
                    else:
                        q_q4, q_sb = _extract_qlinear_arrays(attn.q_proj, qmode)
                        k_q4, k_sb = _extract_qlinear_arrays(attn.k_proj, qmode)
                        v_q4, v_sb = _extract_qlinear_arrays(attn.v_proj, qmode)
                        qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                        qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                        del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb

                    o_q4, o_sb = _extract_qlinear_arrays(attn.o_proj, qmode)
                    entry["q_norm"] = _as_c_f16(attn.q_norm.weight)
                    if getattr(attn, "k_norm", None) is not None:
                        entry["k_norm"] = _as_c_f16(attn.k_norm.weight)
                    entry["qkv_q4"] = qkv_q4
                    entry["qkv_sb"] = qkv_sb
                    entry["o_q4"] = o_q4
                    entry["o_sb"] = o_sb
                if l_idx not in moe_layer_indices:
                    mlp = layer.mlp
                    if hasattr(mlp, "gate_up_proj"):
                        raw_q4, raw_sb = _extract_qlinear_arrays(mlp.gate_up_proj, qmode)
                        half_n = raw_q4.shape[0] // 2
                        g_q4, u_q4 = raw_q4[:half_n], raw_q4[half_n:]
                        g_sb, u_sb = raw_sb[:half_n], raw_sb[half_n:]
                        del raw_q4, raw_sb
                    else:
                        g_q4, g_sb = _extract_qlinear_arrays(mlp.gate_proj, qmode)
                        u_q4, u_sb = _extract_qlinear_arrays(mlp.up_proj, qmode)
                    d_q4, d_sb = _extract_qlinear_arrays(mlp.down_proj, qmode)
                    entry["gate_up_q4"] = np.ascontiguousarray(
                        np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                    )
                    entry["gate_up_sb"] = np.ascontiguousarray(
                        np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                    )
                    entry["down_q4"] = d_q4
                    entry["down_sb"] = d_sb
                    del g_q4, g_sb, u_q4, u_sb

                engine._load_layer(l_idx, entry)
                del entry

                if release_mlx_weights and l_idx not in moe_layer_indices:
                    for attr in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm"):
                        if hasattr(layer, attr):
                            setattr(layer, attr, None)
                if (l_idx & 3) == 3 or release_mlx_weights:
                    mx.clear_cache()

            emb_mod = model.model.embed_tokens
            head_mod = emb_mod if tie_emb else model.lm_head
            need_fp16_embed = (hmode == SG_HEAD_SCREEN_FP16) or (not use_q4_embed)

            if (
                (isinstance(head_mod, nn.QuantizedEmbedding) or _is_quantized_linear_like(head_mod))
                and qmode == SG_QUANT_Q4_AFFINE
                and int(head_mod.bits) == 4
                and int(head_mod.group_size) == 64
                and getattr(head_mod, "biases", None) is not None
            ):
                sb_mx = mx.stack(
                    [head_mod.scales.astype(mx.float16), head_mod.biases.astype(mx.float16)],
                    axis=-1,
                ).reshape(head_mod.scales.shape[0], -1)
                mx.eval(head_mod.weight, sb_mx)
                head_q4, head_sb = _as_c_u32(head_mod.weight), _as_c_f16(sb_mx)
                del sb_mx
                head_mx_for_err = _extract_emb_or_head_f16(head_mod) if hmode == SG_HEAD_SCREEN_FP16 else None
            else:
                head_mx = _extract_emb_or_head_f16(head_mod)
                head_q4, head_sb = (
                    quantize_q4_affine_mlx(head_mx)
                    if qmode == SG_QUANT_Q4_AFFINE
                    else quantize_q4_0_mlx(head_mx)
                )
                head_mx_for_err = head_mx if hmode == SG_HEAD_SCREEN_FP16 else None
                if not need_fp16_embed:
                    del head_mx

            embed_f16_np: np.ndarray | None = None
            if need_fp16_embed:
                emb_mx = _extract_emb_or_head_f16(emb_mod)
                embed_f16_np = _as_c_f16(emb_mx)
                del emb_mx

            head_err_np = (
                compute_head_error_bounds(head_mx_for_err, head_q4, head_sb, qmode)
                if (hmode == SG_HEAD_SCREEN_FP16 and head_mx_for_err is not None)
                else None
            )
            del head_mx_for_err
            final_norm_np = _as_c_f16(model.model.norm.weight)

            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            del head_q4, head_sb, embed_f16_np, head_err_np, final_norm_np

            for l_idx in sorted(moe_layer_indices):
                engine.set_moe_layer_from_mlx(l_idx, model.model.layers[l_idx], zero_copy=True)

            if release_mlx_weights:
                model.model.embed_tokens = None
                model.model.norm = None
                if hasattr(model, "lm_head"):
                    model.lm_head = None
                gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise

        engine.load_time_s = time.perf_counter() - t0
        return engine

    @classmethod
    def from_moe_layer(
        cls,
        layer_or_block: Any,
        *,
        zero_copy: bool = True,
        max_batch_tokens: int = 64,
        top_k: int | None = None,
        softmax_mode: str | int | None = None,
        norm_topk_prob: bool | None = None,
        activation_type: str | int | None = None,
        include_shared_mlp: bool = True,
    ) -> NativeMetalQwen3Engine:
        """Create a lightweight standalone 1-layer MoE engine (zero attention/KV/embed overhead)."""
        t0 = time.perf_counter()
        spec = extract_moe_layer_spec(
            layer_or_block,
            top_k=top_k,
            softmax_mode=softmax_mode,
            norm_topk_prob=norm_topk_prob,
            activation_type=activation_type,
            include_shared_mlp=include_shared_mlp,
        )
        sg_cfg = _SGModelConfig(
            hidden_size=int(spec["hidden_size"]),
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=128,
            intermediate_size=0,
            vocab_size=64,
            max_seq_len=16,
            max_batch_tokens=max(int(max_batch_tokens), 64),
            rms_norm_eps=float(spec["router_norm_eps"]),
            rope_theta=1000000.0,
            quant_mode=SG_QUANT_Q4_AFFINE,
            head_mode=SG_HEAD_Q4_ARGMAX,
            tie_word_embeddings=1,
            use_q4_embed=1,
            activation_type=int(spec["activation_type"]),
            sliding_window=0,
            kv_mode=SG_KV_FP16,
            layer_window_sizes=None,
            kivi_n_sinks=4,
            kivi_residual_window=64,
        )
        engine = cls(config=sg_cfg)
        engine.set_moe_layer_from_mlx(
            0,
            layer_or_block,
            zero_copy=zero_copy,
            top_k=top_k,
            softmax_mode=softmax_mode,
            norm_topk_prob=norm_topk_prob,
            activation_type=activation_type,
            include_shared_mlp=include_shared_mlp,
        )
        engine.load_time_s = time.perf_counter() - t0
        return engine

    # ------------------------------------------------------------------
    # Sparse MoE Layer Upload & Direct Single-Layer Execution / Testing
    # ------------------------------------------------------------------

    def set_moe_layer_weights(
        self,
        layer_idx: int,
        *,
        num_experts: int,
        top_k: int,
        moe_intermediate_size: int,
        group_size: int,
        router_w: mx.array | np.ndarray,
        w_gate: mx.array | np.ndarray,
        s_gate: mx.array | np.ndarray,
        b_gate: mx.array | np.ndarray,
        w_up: mx.array | np.ndarray,
        s_up: mx.array | np.ndarray,
        b_up: mx.array | np.ndarray,
        w_down: mx.array | np.ndarray,
        s_down: mx.array | np.ndarray,
        b_down: mx.array | np.ndarray,
        activation_type: str | int = SG_ACT_SWIGLU,
        softmax_mode: str | int = SG_MOE_SOFTMAX_POST_TOPK,
        norm_topk_prob: bool = True,
        router_norm_w: mx.array | np.ndarray | None = None,
        router_norm_eps: float = 1e-6,
        per_expert_scale: mx.array | np.ndarray | None = None,
        shared_intermediate_size: int = 0,
        shared_gate_up_q4: np.ndarray | None = None,
        shared_gate_up_sb: np.ndarray | None = None,
        shared_down_q4: np.ndarray | None = None,
        shared_down_sb: np.ndarray | None = None,
        shared_gate_w: mx.array | np.ndarray | None = None,
        zero_copy: bool = True,
    ) -> None:
        """Attach Sparse MoE weights to `layer_idx` with zero-copy unified memory pointers."""
        if not self._handle:
            raise RuntimeError("Engine closed")

        act_id = _coerce_activation_type(activation_type)
        sm_id = _coerce_softmax_mode(softmax_mode)

        rw_np, rw_ref = _extract_router_weight_f16(router_w)
        wg_np, wg_ref = _as_zero_copy_u32(w_gate)
        sg_np, sg_ref = _as_zero_copy_f16(s_gate)
        bg_np, bg_ref = _as_zero_copy_f16(b_gate)
        wu_np, wu_ref = _as_zero_copy_u32(w_up)
        su_np, su_ref = _as_zero_copy_f16(s_up)
        bu_np, bu_ref = _as_zero_copy_f16(b_up)
        wd_np, wd_ref = _as_zero_copy_u32(w_down)
        sd_np, sd_ref = _as_zero_copy_f16(s_down)
        bd_np, bd_ref = _as_zero_copy_f16(b_down)

        rnw_np = _as_c_f32(router_norm_w) if router_norm_w is not None else None
        pes_np = _as_c_f32(per_expert_scale) if per_expert_scale is not None else None
        sgw_np = _as_c_f16(shared_gate_w) if shared_gate_w is not None else None

        desc = _SGMoELayerWeights(
            num_experts=int(num_experts),
            top_k=int(top_k),
            moe_intermediate_size=int(moe_intermediate_size),
            group_size=int(group_size),
            activation_type=int(act_id),
            softmax_mode=int(sm_id),
            norm_topk_prob=1 if norm_topk_prob else 0,
            zero_copy=1 if zero_copy else 0,
            router_norm_eps=float(router_norm_eps),
            shared_intermediate_size=int(shared_intermediate_size),
            router_w_f16=rw_np.ctypes.data,
            router_norm_w_f32=rnw_np.ctypes.data if rnw_np is not None else 0,
            per_expert_scale_f32=pes_np.ctypes.data if pes_np is not None else 0,
            w_gate_q4=wg_np.ctypes.data,
            s_gate_f16=sg_np.ctypes.data,
            b_gate_f16=bg_np.ctypes.data,
            w_up_q4=wu_np.ctypes.data,
            s_up_f16=su_np.ctypes.data,
            b_up_f16=bu_np.ctypes.data,
            w_down_q4=wd_np.ctypes.data,
            s_down_f16=sd_np.ctypes.data,
            b_down_f16=bd_np.ctypes.data,
            shared_gate_up_q4=(
                shared_gate_up_q4.ctypes.data if shared_gate_up_q4 is not None else 0
            ),
            shared_gate_up_sb=(
                shared_gate_up_sb.ctypes.data if shared_gate_up_sb is not None else 0
            ),
            shared_down_q4=shared_down_q4.ctypes.data if shared_down_q4 is not None else 0,
            shared_down_sb=shared_down_sb.ctypes.data if shared_down_sb is not None else 0,
            shared_gate_w_f16=sgw_np.ctypes.data if sgw_np is not None else 0,
        )

        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_layer_set_moe_weights(
            self._handle, int(layer_idx), ctypes.byref(desc), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_moe_weights(layer={layer_idx}) failed: "
                f"{err.value.decode('utf-8', 'replace')}"
            )

        if zero_copy:
            self._pinned_moe_refs.append(
                (
                    rw_np, rw_ref,
                    wg_np, wg_ref, sg_np, sg_ref, bg_np, bg_ref,
                    wu_np, wu_ref, su_np, su_ref, bu_np, bu_ref,
                    wd_np, wd_ref, sd_np, sd_ref, bd_np, bd_ref,
                )
            )
        self._moe_layer_meta[int(layer_idx)] = {
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "moe_intermediate_size": int(moe_intermediate_size),
            "group_size": int(group_size),
        }

    def set_moe_router_f32(
        self,
        layer_idx: int,
        router_w: mx.array | np.ndarray,
    ) -> None:
        """Attach exact FP32 `[E, H]` router weights onto an existing MoE layer.

        Eliminates FP16 top-k router tie flips between `M=1` decode and `M=2..32` block
        verification (critical for 100% lossless `DFlash-2` / `DFlash-Tree` on Gemma-4-26B).
        """
        if not self._handle:
            raise RuntimeError("Engine closed")
        meta = self._moe_layer_meta.get(int(layer_idx))
        if meta is None:
            raise ValueError(f"Layer {layer_idx} does not have MoE weights attached")
        rw_f32 = _as_c_f32(router_w)
        expected = (int(meta["num_experts"]), int(self.hidden_size))
        if tuple(rw_f32.shape) != expected:
            raise ValueError(f"router_w_f32 shape {tuple(rw_f32.shape)} != expected {expected}")
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_layer_set_moe_router_f32(
            self._handle,
            int(layer_idx),
            rw_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_moe_router_f32(layer={layer_idx}) failed: "
                f"{err.value.decode('utf-8', 'replace')}"
            )

    def set_moe_layer_from_mlx(
        self,
        layer_idx: int,
        layer_or_block: Any,
        *,
        zero_copy: bool = True,
        top_k: int | None = None,
        softmax_mode: str | int | None = None,
        norm_topk_prob: bool | None = None,
        activation_type: str | int | None = None,
        include_shared_mlp: bool = True,
        use_fp32_router: bool = True,
    ) -> None:
        """Upload an MLX Sparse MoE layer/block (`SwitchGLU`, `FusedMoEBlock`, Gemma-4, Qwen-MoE)."""
        spec = extract_moe_layer_spec(
            layer_or_block,
            top_k=top_k,
            softmax_mode=softmax_mode,
            norm_topk_prob=norm_topk_prob,
            activation_type=activation_type,
            include_shared_mlp=include_shared_mlp,
        )
        sh_inter = 0
        sh_gu_q4 = sh_gu_sb = sh_dn_q4 = sh_dn_sb = None
        sh_gate_w = None
        if spec["shared_mlp"] is not None:
            sh_inter, sh_gu_q4, sh_gu_sb, sh_dn_q4, sh_dn_sb = _extract_shared_mlp_arrays(
                spec["shared_mlp"]
            )
            sg_mod = spec["shared_expert_gate"]
            if sg_mod is not None:
                sg_np, _ = _extract_router_weight_f16(sg_mod)
                sh_gate_w = np.ascontiguousarray(sg_np.reshape(-1), dtype=np.float16)

        self.set_moe_layer_weights(
            layer_idx,
            num_experts=spec["num_experts"],
            top_k=spec["top_k"],
            moe_intermediate_size=spec["moe_intermediate_size"],
            group_size=spec["group_size"],
            router_w=spec["router_w"],
            w_gate=spec["w_gate"],
            s_gate=spec["s_gate"],
            b_gate=spec["b_gate"],
            w_up=spec["w_up"],
            s_up=spec["s_up"],
            b_up=spec["b_up"],
            w_down=spec["w_down"],
            s_down=spec["s_down"],
            b_down=spec["b_down"],
            activation_type=spec["activation_type"],
            softmax_mode=spec["softmax_mode"],
            norm_topk_prob=spec["norm_topk_prob"],
            router_norm_w=spec["router_norm_w"],
            router_norm_eps=spec["router_norm_eps"],
            per_expert_scale=spec["per_expert_scale"],
            shared_intermediate_size=sh_inter,
            shared_gate_up_q4=sh_gu_q4,
            shared_gate_up_sb=sh_gu_sb,
            shared_down_q4=sh_dn_q4,
            shared_down_sb=sh_dn_sb,
            shared_gate_w=sh_gate_w,
            zero_copy=zero_copy,
        )
        if use_fp32_router:
            rw_f32 = _extract_router_weight_f32(spec["router_w"])
            self.set_moe_router_f32(layer_idx, rw_f32)

    def moe_router_test(
        self,
        layer_idx: int,
        x: mx.array | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run GPU `moe_router_topk_dec` on `x [M, H]` -> `(expert_ids [M, K], weights [M, K], gpu_ms)`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        meta = self._moe_layer_meta.get(int(layer_idx))
        if meta is None:
            raise ValueError(f"Layer {layer_idx} does not have MoE weights attached")
        x_np = _as_c_f16(x)
        if x_np.ndim == 1:
            x_np = x_np[None, :]
        m, h = int(x_np.shape[0]), int(x_np.shape[1])
        if h != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {h}")
        k = meta["top_k"]
        out_ids = np.empty((m, k), dtype=np.uint32)
        out_wts = np.empty((m, k), dtype=np.float32)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_moe_router_test(
            self._handle,
            int(layer_idx),
            x_np.ctypes.data,
            m,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_wts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_moe_router_test failed: {err.value.decode()}")
        return out_ids, out_wts, float(gpu_ms.value)

    def moe_layer_forward_test(
        self,
        layer_idx: int,
        x: mx.array | np.ndarray,
        *,
        residual: mx.array | np.ndarray | None = None,
        iters: int = 1,
        return_routing: bool = False,
    ) -> tuple[Any, ...]:
        """Run isolated single-layer Sparse MoE forward (+ optional shared MLP & residual add)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        meta = self._moe_layer_meta.get(int(layer_idx))
        if meta is None:
            raise ValueError(f"Layer {layer_idx} does not have MoE weights attached")
        x_np = _as_c_f16(x)
        if x_np.ndim == 1:
            x_np = x_np[None, :]
        m, h = int(x_np.shape[0]), int(x_np.shape[1])
        if h != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {h}")
        res_np = _as_c_f32(residual).reshape(m, h) if residual is not None else None
        out_f32 = np.empty((m, h), dtype=np.float32)
        k = meta["top_k"]
        ids_np = np.empty((m, k), dtype=np.uint32) if return_routing else None
        wts_np = np.empty((m, k), dtype=np.float32) if return_routing else None
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_moe_layer_forward_test(
            self._handle,
            int(layer_idx),
            x_np.ctypes.data,
            res_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if res_np is not None else None,
            m,
            int(iters),
            out_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if ids_np is not None else None,
            wts_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if wts_np is not None else None,
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_moe_layer_forward_test failed: {err.value.decode()}")
        if return_routing:
            return out_f32, ids_np, wts_np, float(wall_ms.value), float(gpu_ms.value)
        return out_f32, float(wall_ms.value), float(gpu_ms.value)

    @classmethod
    def for_attn_test(
        cls,
        *,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        max_seq_len: int = 8192,
        max_batch_tokens: int = 4096,
        kv_mode: Literal["fp16", "kivi_q4", "q8"] = "fp16",
        kivi_n_sinks: int = 4,
        kivi_residual_window: int = 64,
    ) -> NativeMetalQwen3Engine:
        """Create a lightweight 1-layer weight-free engine for standalone attention testing."""
        sg_cfg = _SGModelConfig(
            hidden_size=256,
            num_layers=1,
            num_heads=int(num_heads),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            intermediate_size=0,
            vocab_size=64,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
            quant_mode=SG_QUANT_Q4_AFFINE,
            head_mode=SG_HEAD_Q4_ARGMAX,
            tie_word_embeddings=1,
            use_q4_embed=1,
            activation_type=SG_ACT_SWIGLU,
            sliding_window=0,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=None,
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )
        return cls(config=sg_cfg)

    @classmethod
    def for_deltanet_test(
        cls,
        *,
        hidden_size: int = 512,
        max_batch_tokens: int = 64,
        quant_mode: str = "q4_affine",
        rms_norm_eps: float = 1e-6,
    ) -> NativeMetalQwen3Engine:
        """Create a lightweight 1-layer standalone engine for Gated DeltaNet testing."""
        qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        sg_cfg = _SGModelConfig(
            hidden_size=int(hidden_size),
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=128,
            intermediate_size=0,
            vocab_size=64,
            max_seq_len=16,
            max_batch_tokens=max(int(max_batch_tokens), 64),
            rms_norm_eps=float(rms_norm_eps),
            rope_theta=1000000.0,
            quant_mode=qmode,
            head_mode=SG_HEAD_Q4_ARGMAX,
            tie_word_embeddings=1,
            use_q4_embed=1,
            activation_type=SG_ACT_SWIGLU,
            sliding_window=0,
            kv_mode=SG_KV_FP16,
            layer_window_sizes=None,
            kivi_n_sinks=4,
            kivi_residual_window=64,
        )
        return cls(config=sg_cfg)

    def attn_prefill_test(
        self,
        q: mx.array | np.ndarray,
        k: mx.array | np.ndarray,
        v: mx.array | np.ndarray,
        *,
        pos0: int = 0,
        window_size: int = 0,
        iters: int = 1,
    ) -> tuple[np.ndarray, float, float]:
        """Run isolated single-layer `attn_prefill` on `q[M, Hq, D]`, `k/v[Hkv, pos0+M, D]`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        q_np = _as_c_f16(q)
        k_np = _as_c_f16(k)
        v_np = _as_c_f16(v)
        m = int(q_np.shape[0])
        out_np = np.empty_like(q_np)
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_attn_prefill_test(
            self._handle,
            q_np.ctypes.data,
            k_np.ctypes.data,
            v_np.ctypes.data,
            m,
            int(pos0),
            int(window_size),
            int(iters),
            out_np.ctypes.data,
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_attn_prefill_test failed: {err.value.decode()}")
        return out_np, float(wall_ms.value), float(gpu_ms.value)

    def attn_dec_test(
        self,
        q: mx.array | np.ndarray,
        k: mx.array | np.ndarray,
        v: mx.array | np.ndarray,
        *,
        window_size: int = 0,
        iters: int = 1,
    ) -> tuple[np.ndarray, float, float]:
        """Run isolated single-layer M=1 decode attention (`attn_dec` FP16 or `attn_dec_kivi_q4`)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        q_np = _as_c_f16(q)
        k_np = _as_c_f16(k)
        v_np = _as_c_f16(v)
        seq_len = int(k_np.shape[1])
        out_np = np.empty_like(q_np)
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_attn_dec_test(
            self._handle,
            q_np.ctypes.data,
            k_np.ctypes.data,
            v_np.ctypes.data,
            seq_len,
            int(window_size),
            int(iters),
            out_np.ctypes.data,
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_attn_dec_test failed: {err.value.decode()}")
        return out_np, float(wall_ms.value), float(gpu_ms.value)

    # ------------------------------------------------------------------
    # Gated DeltaNet Recurrent Layer & Gemma-4 Native Hooks
    # ------------------------------------------------------------------

    def set_deltanet_layer_weights(
        self,
        layer_idx: int,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        conv_kernel_size: int = 4,
        state_fp16: bool = False,
        norm_eps: float = 0.0,
        qkv_proj: Any = None,
        z_proj: Any = None,
        out_proj: Any = None,
        qkv_q4: np.ndarray | None = None,
        qkv_sb: np.ndarray | None = None,
        z_q4: np.ndarray | None = None,
        z_sb: np.ndarray | None = None,
        out_q4: np.ndarray | None = None,
        out_sb: np.ndarray | None = None,
        ab_w: mx.array | np.ndarray,
        a_log: mx.array | np.ndarray,
        dt_bias: mx.array | np.ndarray,
        conv_w: mx.array | np.ndarray,
        norm_w: mx.array | np.ndarray,
    ) -> None:
        """Attach Qwen3.5/3.8 Gated DeltaNet recurrent layer weights to `layer_idx` (0 KV bytes)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        qmode = int(self._cfg.quant_mode)
        if qkv_q4 is None or qkv_sb is None:
            if qkv_proj is None:
                raise ValueError("Provide either qkv_proj or (qkv_q4, qkv_sb)")
            qkv_q4, qkv_sb = _extract_qlinear_arrays(qkv_proj, qmode)
        if z_q4 is None or z_sb is None:
            if z_proj is None:
                raise ValueError("Provide either z_proj or (z_q4, z_sb)")
            z_q4, z_sb = _extract_qlinear_arrays(z_proj, qmode)
        if out_q4 is None or out_sb is None:
            if out_proj is None:
                raise ValueError("Provide either out_proj or (out_q4, out_sb)")
            out_q4, out_sb = _extract_qlinear_arrays(out_proj, qmode)

        ab_np = _as_c_f16(ab_w)
        alog_np = _as_c_f32(a_log)
        dt_np = _as_c_f32(dt_bias)
        cw_np = _as_c_f16(conv_w).reshape(-1, int(conv_kernel_size))
        nw_np = _as_c_f16(norm_w).reshape(-1)

        desc = _SGDeltaNetLayerWeights(
            num_k_heads=int(num_k_heads),
            num_v_heads=int(num_v_heads),
            head_k_dim=int(head_k_dim),
            head_v_dim=int(head_v_dim),
            conv_kernel_size=int(conv_kernel_size),
            state_fp16=1 if state_fp16 else 0,
            norm_eps=float(norm_eps),
            _pad=0,
            qkv_q4=_as_c_u32(qkv_q4).ctypes.data,
            qkv_sb=_as_c_f16(qkv_sb).ctypes.data,
            z_q4=_as_c_u32(z_q4).ctypes.data,
            z_sb=_as_c_f16(z_sb).ctypes.data,
            out_q4=_as_c_u32(out_q4).ctypes.data,
            out_sb=_as_c_f16(out_sb).ctypes.data,
            ab_w_f16=ab_np.ctypes.data,
            a_log_f32=alog_np.ctypes.data,
            dt_bias_f32=dt_np.ctypes.data,
            conv_w_f16=cw_np.ctypes.data,
            norm_w_f16=nw_np.ctypes.data,
        )
        err = ctypes.create_string_buffer(1024)
        rc = self._lib.sg_layer_set_deltanet_weights(
            self._handle, int(layer_idx), ctypes.byref(desc), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_deltanet_weights(layer={layer_idx}) failed: "
                f"{err.value.decode('utf-8', 'replace')}"
            )
        self._deltanet_layer_meta[int(layer_idx)] = {
            "num_k_heads": int(num_k_heads),
            "num_v_heads": int(num_v_heads),
            "head_k_dim": int(head_k_dim),
            "head_v_dim": int(head_v_dim),
            "conv_dim": 2 * int(num_k_heads) * int(head_k_dim)
            + int(num_v_heads) * int(head_v_dim),
            "val_dim": int(num_v_heads) * int(head_v_dim),
        }

    def reset_deltanet_state(self, layer_idx: int = -1) -> None:
        """Zero Gated DeltaNet conv_state and ssm_state (`layer_idx < 0` resets all layers)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        self._lib.sg_deltanet_reset_state(self._handle, int(layer_idx))

    def deltanet_step_test(
        self,
        layer_idx: int,
        x: mx.array | np.ndarray,
        *,
        residual: mx.array | np.ndarray | None = None,
        iters: int = 1,
        reset_state: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Run isolated single-layer Gated DeltaNet forward inside one Metal command buffer."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        x_np = _as_c_f16(x)
        if x_np.ndim == 1:
            x_np = x_np[None, :]
        m, h = int(x_np.shape[0]), int(x_np.shape[1])
        res_np = _as_c_f32(residual).reshape(m, h) if residual is not None else None
        out_f32 = np.empty((m, h), dtype=np.float32)
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_deltanet_step_test(
            self._handle,
            int(layer_idx),
            x_np.ctypes.data,
            res_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if res_np is not None else None,
            m,
            int(iters),
            1 if reset_state else 0,
            out_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_deltanet_step_test failed: {err.value.decode()}")
        return out_f32, float(wall_ms.value), float(gpu_ms.value)

    def deltanet_recurrence_test(
        self,
        layer_idx: int,
        qkv: mx.array | np.ndarray,
        z: mx.array | np.ndarray,
        a: mx.array | np.ndarray,
        b: mx.array | np.ndarray,
        *,
        iters: int = 1,
        reset_state: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Run isolated pure-FP32 Conv1d + SRAM DeltaNet recurrence + gated RMSNorm test."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        meta = self._deltanet_layer_meta.get(int(layer_idx))
        if meta is None:
            raise ValueError(f"Layer {layer_idx} does not have DeltaNet weights attached")
        qkv_np = _as_c_f32(qkv)
        if qkv_np.ndim == 1:
            qkv_np = qkv_np[None, :]
        m = int(qkv_np.shape[0])
        z_np = _as_c_f32(z).reshape(m, meta["val_dim"])
        a_np = _as_c_f32(a).reshape(m, meta["num_v_heads"])
        b_np = _as_c_f32(b).reshape(m, meta["num_v_heads"])
        out_f32 = np.empty((m, meta["val_dim"]), dtype=np.float32)
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_deltanet_recurrence_test(
            self._handle,
            int(layer_idx),
            qkv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            z_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m,
            int(iters),
            1 if reset_state else 0,
            out_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_deltanet_recurrence_test failed: {err.value.decode()}")
        return out_f32, float(wall_ms.value), float(gpu_ms.value)

    def set_gemma4_layer_hooks(
        self,
        layer_idx: int,
        *,
        layer_scalar: float = 1.0,
        shared_kv_from_layer: int = -1,
        q_only_proj: bool = False,
        ple_gate_w: mx.array | np.ndarray | None = None,
        ple_proj_w: mx.array | np.ndarray | None = None,
        ple_norm_w: mx.array | np.ndarray | None = None,
        ple_embed: mx.array | np.ndarray | None = None,
        ple_norm_eps: float = 0.0,
    ) -> None:
        """Configure Gemma-4 native per-layer hooks (`layer_scalar`, `shared_kv_from_layer`, PLE)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        gate_np = _as_c_f16(ple_gate_w) if ple_gate_w is not None else None
        proj_np = _as_c_f16(ple_proj_w) if ple_proj_w is not None else None
        norm_np = _as_c_f16(ple_norm_w) if ple_norm_w is not None else None
        emb_np = _as_c_f16(ple_embed) if ple_embed is not None else None
        ple_dim = int(proj_np.shape[1]) if proj_np is not None else 0

        hooks = _SGGemma4LayerHooks(
            layer_scalar=float(layer_scalar),
            shared_kv_from_layer=int(shared_kv_from_layer),
            q_only_proj=1 if q_only_proj else 0,
            ple_dim=ple_dim,
            ple_has_norm=1 if norm_np is not None else 0,
            ple_norm_eps=float(ple_norm_eps),
            ple_gate_w_f16=gate_np.ctypes.data if gate_np is not None else 0,
            ple_proj_w_f16=proj_np.ctypes.data if proj_np is not None else 0,
            ple_norm_w_f16=norm_np.ctypes.data if norm_np is not None else 0,
            ple_embed_f16=emb_np.ctypes.data if emb_np is not None else 0,
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_layer_set_gemma4_hooks(
            self._handle, int(layer_idx), ctypes.byref(hooks), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_gemma4_hooks(layer={layer_idx}) failed: {err.value.decode()}"
            )

    def set_ple_input(
        self,
        layer_idx: int,
        ple_in: mx.array | np.ndarray | None,
    ) -> None:
        """Set optional runtime Per-Layer Embedding input `[M, P]` FP16 (`None` clears override)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        err = ctypes.create_string_buffer(512)
        if ple_in is None:
            rc = self._lib.sg_layer_set_ple_input(self._handle, int(layer_idx), 0, 0, err, len(err))
        else:
            p_np = _as_c_f16(ple_in)
            if p_np.ndim == 1:
                p_np = p_np[None, :]
            rc = self._lib.sg_layer_set_ple_input(
                self._handle, int(layer_idx), p_np.ctypes.data, int(p_np.shape[0]), err, len(err)
            )
        if rc != 0:
            raise RuntimeError(f"sg_layer_set_ple_input failed: {err.value.decode()}")

    def set_model_extras(
        self,
        *,
        embed_scale: float = 1.0,
        final_logit_softcap: float = 0.0,
        default_has_qk_norm: bool = True,
        default_rotary_dim: int = 0,
        default_attn_scale: float = 0.0,
        default_has_q_gate: bool = False,
    ) -> None:
        """Configure model-level embedding scale, final logit softcap, and attention defaults."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        ex = _SGModelExtras(
            embed_scale=float(embed_scale),
            final_logit_softcap=float(final_logit_softcap),
            default_has_qk_norm=1 if default_has_qk_norm else 0,
            default_rotary_dim=int(default_rotary_dim),
            default_attn_scale=float(default_attn_scale),
            default_has_q_gate=1 if default_has_q_gate else 0,
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_set_model_extras(self._handle, ctypes.byref(ex), err, len(err))
        if rc != 0:
            raise RuntimeError(f"sg_engine_set_model_extras failed: {err.value.decode()}")
        self._embed_scale = float(embed_scale) if float(embed_scale) > 0.0 else 1.0
        self._final_logit_softcap = float(final_logit_softcap)

    def set_layer_attn_config(
        self,
        layer_idx: int,
        *,
        head_dim: int = 0,
        num_kv_heads: int = 0,
        rope_theta: float = 0.0,
        rotary_dim: int = -1,
        rope_proportional: bool = False,
        rope_factor: float = 1.0,
        attn_scale: float = 0.0,
        has_qk_norm: int | bool = -1,
        has_v_norm: bool = False,
        k_eq_v: bool = False,
        has_q_gate: int | bool = -1,
        custom_inv_freq: np.ndarray | mx.array | None = None,
    ) -> None:
        """Configure per-layer attention geometry, RoPE, QK/V norms, k_eq_v, and q_gate."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        freq_np = _as_c_f32(custom_inv_freq) if custom_inv_freq is not None else None
        hqk = int(has_qk_norm) if not isinstance(has_qk_norm, bool) else (1 if has_qk_norm else 0)
        hqg = int(has_q_gate) if not isinstance(has_q_gate, bool) else (1 if has_q_gate else 0)
        ac = _SGLayerAttnConfig(
            head_dim=int(head_dim),
            num_kv_heads=int(num_kv_heads),
            rope_theta=float(rope_theta),
            rotary_dim=int(rotary_dim),
            rope_proportional=1 if rope_proportional else 0,
            rope_factor=float(rope_factor),
            attn_scale=float(attn_scale),
            has_qk_norm=hqk,
            has_v_norm=1 if has_v_norm else 0,
            k_eq_v=1 if k_eq_v else 0,
            has_q_gate=hqg,
            custom_inv_freq=(
                freq_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if freq_np is not None
                else None
            ),
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_layer_set_attn_config(
            self._handle, int(layer_idx), ctypes.byref(ac), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_attn_config(layer={layer_idx}) failed: {err.value.decode()}"
            )

    def set_gemma4_layer_norms(
        self,
        layer_idx: int,
        *,
        post_attn_norm: mx.array | np.ndarray | None = None,
        pre_ff_norm_2: mx.array | np.ndarray | None = None,
        post_ff_norm_1: mx.array | np.ndarray | None = None,
        post_ff_norm_2: mx.array | np.ndarray | None = None,
        post_ff_norm: mx.array | np.ndarray | None = None,
        router_on_unnormed_h: bool = False,
    ) -> None:
        """Configure Gemma-4 4-norm / 6-norm residual block weights for `layer_idx`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        pa = _as_c_f16(post_attn_norm) if post_attn_norm is not None else None
        pf2 = _as_c_f16(pre_ff_norm_2) if pre_ff_norm_2 is not None else None
        pff1 = _as_c_f16(post_ff_norm_1) if post_ff_norm_1 is not None else None
        pff2 = _as_c_f16(post_ff_norm_2) if post_ff_norm_2 is not None else None
        pff = _as_c_f16(post_ff_norm) if post_ff_norm is not None else None
        gn = _SGGemma4LayerNorms(
            post_attn_norm_f16=pa.ctypes.data if pa is not None else 0,
            pre_ff_norm_2_f16=pf2.ctypes.data if pf2 is not None else 0,
            post_ff_norm_1_f16=pff1.ctypes.data if pff1 is not None else 0,
            post_ff_norm_2_f16=pff2.ctypes.data if pff2 is not None else 0,
            post_ff_norm_f16=pff.ctypes.data if pff is not None else 0,
            router_on_unnormed_h=1 if router_on_unnormed_h else 0,
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_layer_set_gemma4_norms(
            self._handle, int(layer_idx), ctypes.byref(gn), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_layer_set_gemma4_norms(layer={layer_idx}) failed: {err.value.decode()}"
            )

    # ------------------------------------------------------------------
    # KV Cache, LoRA & Inference Operations
    # ------------------------------------------------------------------

    def reset_kv(self) -> None:
        if not self._handle:
            raise RuntimeError("Engine closed")
        self._lib.sg_engine_reset_kv(self._handle)
        self._kv_tokens.clear()

    def rollback_kv(self, new_len: int) -> None:
        if not self._handle:
            raise RuntimeError("Engine closed")
        rc = self._lib.sg_engine_rollback_kv(self._handle, int(new_len))
        if rc != 0:
            raise ValueError(f"sg_engine_rollback_kv({new_len}) failed (kv_len={self.kv_len})")
        # Use actual post-rollback kv_len (for DeltaNet hybrid models, snaps to largest checkpoint <= new_len!)
        del self._kv_tokens[self.kv_len :]

    def compact_kv(
        self,
        base_pos: int,
        keep_indices: Sequence[int],
        *,
        kept_tokens: Sequence[int] | None = None,
    ) -> None:
        """Compact non-contiguous accepted tree KV slots `[base_pos + idx] -> [base_pos + k]`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        arr = np.ascontiguousarray([int(i) for i in keep_indices], dtype=np.int32)
        rc = self._lib.sg_engine_compact_kv(
            self._handle,
            int(base_pos),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr.size > 0 else None,
            int(arr.size),
        )
        if rc != 0:
            raise RuntimeError(
                f"sg_engine_compact_kv(base_pos={base_pos}, keep={keep_indices}) failed"
            )
        new_len = int(base_pos) + int(arr.size)
        if len(self._kv_tokens) > int(base_pos):
            del self._kv_tokens[int(base_pos) :]
        if kept_tokens is not None:
            self._kv_tokens.extend(int(t) for t in kept_tokens)
        elif len(self._kv_tokens) < new_len:
            self._kv_tokens.extend([-1] * (new_len - len(self._kv_tokens)))

    def snapshot_kv(self, n_tokens: int | None = None) -> NativeKVSnapshot:
        """Capture compact prefix KV snapshot `[0 .. n_tokens)` for fast multi-branch restore."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        cur_len = self.kv_len
        n = cur_len if n_tokens is None else int(n_tokens)
        if n < 0 or n > cur_len:
            raise ValueError(f"snapshot_kv n_tokens={n} out of range [0, {cur_len}]")
        nbytes = int(self._lib.sg_engine_kv_snapshot_bytes(self._handle, n))
        buf = np.empty(nbytes, dtype=np.uint8)
        if nbytes > 0:
            rc = self._lib.sg_engine_snapshot_kv(self._handle, n, buf.ctypes.data, nbytes)
            if rc != 0:
                raise RuntimeError(f"sg_engine_snapshot_kv(n={n}) failed")
        return NativeKVSnapshot(
            token_ids=tuple(self._kv_tokens[:n]),
            kv_bytes=buf,
            adapter_slot=self.active_lora_slot,
        )

    def restore_kv(self, snapshot: NativeKVSnapshot) -> int:
        """Restore a previously captured `NativeKVSnapshot` directly into Metal KV buffers."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        n = snapshot.num_tokens
        buf = np.ascontiguousarray(snapshot.kv_bytes, dtype=np.uint8)
        rc = self._lib.sg_engine_restore_kv(
            self._handle,
            n,
            buf.ctypes.data if buf.nbytes > 0 else 0,
            int(buf.nbytes),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_restore_kv(n={n}) failed")
        self._kv_tokens = list(snapshot.token_ids)
        self._kv_adapter_slot = int(snapshot.adapter_slot)
        return n

    def save_nvme_session(
        self,
        store: Any,
        session_id: str,
        *,
        model_id: str,
        token_ids: Sequence[int] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Any:
        """Persist current Metal KV/DeltaNet prefix directly to NVMe (`F_NOCACHE`, `0 B` host RAM)."""
        return store.save_native_session(
            session_id, self, token_ids=token_ids, model_id=model_id, extra=extra
        )

    def load_nvme_session(
        self,
        store: Any,
        session_id: str,
        *,
        model_id: str,
        verify_checksum: bool = True,
    ) -> Any:
        """Cold-restore a persisted NVMe KV/DeltaNet prefix directly into Metal (`F_NOCACHE`)."""
        return store.load_native_session(
            session_id, self, model_id=model_id, verify_checksum=verify_checksum
        )

    def prepare_prefix(self, prompt_ids: Sequence[int]) -> int:
        """O(1) in-place prefix reuse via `kv_pos` / DeltaNet checkpoint rollback.

        Returns the number of leading prompt tokens reused from resident KV/DeltaNet state
        (strictly `< len(prompt_ids)` so at least the final prompt token is evaluated for fresh logits).
        """
        if not self._handle:
            raise RuntimeError("Engine closed")
        if not prompt_ids:
            self.reset_kv()
            return 0
        cur_slot = self.active_lora_slot
        cur_len = self.kv_len
        if (
            self._kv_adapter_slot != cur_slot
            or len(self._kv_tokens) != cur_len
            or cur_len == 0
        ):
            self.reset_kv()
            self._kv_adapter_slot = cur_slot
            return 0

        max_match = min(cur_len, len(prompt_ids) - 1)
        lcp = 0
        kv_toks = self._kv_tokens
        while lcp < max_match and kv_toks[lcp] == int(prompt_ids[lcp]):
            lcp += 1

        if lcp == 0:
            self.reset_kv()
            self._kv_adapter_slot = cur_slot
            return 0
        if lcp < cur_len:
            self.rollback_kv(lcp)
        return self.kv_len

    def prefill_with_prefix_reuse(
        self,
        prompt: str | Sequence[int],
        *,
        return_logits: bool = False,
    ) -> tuple[int, np.ndarray | None, int]:
        """Prefill `prompt` skipping any shared prefix already resident in Metal KV cache."""
        prompt_ids = self._encode_prompt(prompt)
        reuse = self.prepare_prefix(prompt_ids)
        next_tok, logits = self.prefill(prompt_ids[reuse:], return_logits=return_logits)
        return next_tok, logits, reuse

    def register_lora(
        self,
        *,
        slot_id: int,
        layer_idx: int,
        proj_id: int,
        lora_a: np.ndarray | mx.array,
        lora_b: np.ndarray | mx.array,
        scale: float,
    ) -> None:
        """Register a zero-copy FP16 LoRA `(A [r, d_in], B [d_out, r], scale)` in `slot_id`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        a_f16 = _as_c_f16(lora_a)
        b_f16 = _as_c_f16(lora_b)
        desc = _SGLoraDesc(
            slot_id=int(slot_id),
            layer_idx=int(layer_idx),
            proj_id=int(proj_id),
            rank=int(a_f16.shape[0]),
            scale=float(scale),
            lora_a=a_f16.ctypes.data,
            lora_b=b_f16.ctypes.data,
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_register_lora(self._handle, ctypes.byref(desc), err, len(err))
        if rc != 0:
            raise RuntimeError(f"sg_engine_register_lora failed: {err.value.decode()}")

    def set_adapter_slot(self, slot_id: int) -> None:
        if not self._handle:
            raise RuntimeError("Engine closed")
        prev = self.active_lora_slot
        rc = self._lib.sg_engine_set_adapter_slot(self._handle, int(slot_id))
        if rc != 0:
            raise ValueError(f"Invalid adapter slot_id: {slot_id}")
        if int(slot_id) != prev:
            self._kv_tokens.clear()
            self._kv_adapter_slot = int(slot_id)

    def _proj_dims(self, proj_id: int) -> tuple[int, int]:
        h = int(self._cfg.hidden_size)
        hq_d = int(self._cfg.num_heads) * int(self._cfg.head_dim)
        hkv_d = int(self._cfg.num_kv_heads) * int(self._cfg.head_dim)
        inter = int(self._cfg.intermediate_size)
        if proj_id == SG_PROJ_Q:
            return h, hq_d
        if proj_id in (SG_PROJ_K, SG_PROJ_V):
            return h, hkv_d
        if proj_id == SG_PROJ_O:
            return hq_d, h
        if proj_id in (SG_PROJ_GATE, SG_PROJ_UP):
            return h, inter
        if proj_id == SG_PROJ_DOWN:
            return inter, h
        raise ValueError(f"Unsupported proj_id: {proj_id}")

    def set_lora_adapter(
        self,
        slot_id: int | str,
        weights: dict[str, Any] | dict[tuple[int, int], tuple[Any, Any]] | None = None,
        *,
        alpha: float | None = None,
        rank: int | None = None,
        scale: float | None = None,
    ) -> int:
        """Zero-copy B8 LoRA adapter hot-swap (optionally registering weights into `slot_id`).

        - Passing `slot_id` alone performs an O(1) pointer flip (`<0.01 ms`).
        - Passing `weights` (either PEFT/MLX-LM tensor dict or `{(layer_idx, proj_id): (A, B)}`)
          uploads FP16 LoRA tensors into `slot_id` and activates it immediately.
        """
        resolved_slot = _coerce_adapter_slot(slot_id)
        if resolved_slot == SG_ADAPTER_NONE:
            self.clear_lora_adapter()
            return SG_ADAPTER_NONE

        if weights is not None:
            pairs: dict[tuple[int, int], dict[str, Any]] = {}
            for key, val in weights.items():
                if isinstance(key, tuple) and len(key) == 2:
                    layer_idx, proj_key = int(key[0]), key[1]
                    proj_id = (
                        _PROJ_NAME_TO_ID[proj_key] if isinstance(proj_key, str) else int(proj_key)
                    )
                    pairs[(layer_idx, proj_id)] = {"A": val[0], "B": val[1]}
                elif isinstance(key, str):
                    m = _LORA_LAYER_RE.match(key)
                    if m is None:
                        continue
                    layer_idx = int(m.group(1))
                    proj_name = m.group(2)
                    part = "A" if m.group(3).endswith(("A", "a")) else "B"
                    proj_id = _PROJ_NAME_TO_ID.get(proj_name, -1)
                    if proj_id < 0:
                        continue
                    pairs.setdefault((layer_idx, proj_id), {})[part] = val

            for (layer_idx, proj_id), ab in pairs.items():
                if "A" not in ab or "B" not in ab:
                    continue
                if proj_id in (SG_PROJ_GATE, SG_PROJ_UP):
                    continue
                d_in, d_out = self._proj_dims(proj_id)
                a_np = _as_c_f16(ab["A"])
                b_np = _as_c_f16(ab["B"])
                if a_np.shape == (d_in, a_np.shape[1]) and a_np.shape[1] != d_in:
                    a_np = np.ascontiguousarray(a_np.T)
                r = int(rank) if rank is not None else int(a_np.shape[0])
                if b_np.shape == (r, d_out) and b_np.shape != (d_out, r):
                    b_np = np.ascontiguousarray(b_np.T)
                eff_scale = (
                    float(scale)
                    if scale is not None
                    else (float(alpha) / float(r) if alpha is not None else 1.0)
                )
                self.register_lora(
                    slot_id=resolved_slot,
                    layer_idx=layer_idx,
                    proj_id=proj_id,
                    lora_a=a_np,
                    lora_b=b_np,
                    scale=eff_scale,
                )

        self.set_adapter_slot(resolved_slot)
        return resolved_slot

    def clear_lora_adapter(self) -> None:
        """Disable active B8 LoRA adapter in O(1) (restoring 0.00% LoRA overhead)."""
        self.set_adapter_slot(SG_ADAPTER_NONE)

    def prefill(
        self,
        tokens: Sequence[int],
        *,
        return_logits: bool = False,
    ) -> tuple[int, np.ndarray | None]:
        if not self._handle:
            raise RuntimeError("Engine closed")
        ov = self._multimodal_prefill_override
        if ov is not None:
            ov_ids, ov_embeds, _ = ov
            if len(tokens) == len(ov_ids) and list(int(t) for t in tokens) == ov_ids:
                return self.prefill_embeddings(
                    ov_embeds,
                    return_logits=return_logits,
                    placeholder_tokens=[-1] * len(ov_ids),
                )
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        out_tok = ctypes.c_int32(0)
        logits_np = np.empty(self.vocab_size, dtype=np.float32) if return_logits else None
        logits_ptr = (
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_np is not None
            else None
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_prefill(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(arr.size),
            logits_ptr,
            ctypes.byref(out_tok),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_prefill failed: {err.value.decode()}")
        self._kv_adapter_slot = self.active_lora_slot
        self._kv_tokens.extend(int(t) for t in arr.tolist())
        return int(out_tok.value), logits_np

    def prefill_embeddings(
        self,
        embeddings: np.ndarray,
        *,
        return_logits: bool = False,
        placeholder_tokens: Sequence[int] | None = None,
    ) -> tuple[int, np.ndarray | None]:
        """Prefill pre-computed `[n_tokens, hidden_size]` FP32 embeddings directly into Metal KV."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        if not hasattr(self._lib, "sg_engine_prefill_embeddings"):
            raise RuntimeError(
                "libsg_metal.dylib does not export sg_engine_prefill_embeddings; rebuild sg_metal."
            )
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = np.ascontiguousarray(arr[0], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.hidden_size or arr.shape[0] <= 0:
            raise ValueError(
                f"Expected embeddings shape [n_tokens, {self.hidden_size}], got {arr.shape}"
            )
        n_tokens = int(arr.shape[0])
        out_tok = ctypes.c_int32(0)
        logits_np = np.empty(self.vocab_size, dtype=np.float32) if return_logits else None
        logits_ptr = (
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_np is not None
            else None
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_prefill_embeddings(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_tokens,
            logits_ptr,
            ctypes.byref(out_tok),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_prefill_embeddings failed: {err.value.decode()}")
        self._kv_adapter_slot = self.active_lora_slot
        if placeholder_tokens is not None and len(placeholder_tokens) == n_tokens:
            self._kv_tokens.extend(int(t) for t in placeholder_tokens)
        else:
            self._kv_tokens.extend([-1] * n_tokens)
        return int(out_tok.value), logits_np

    def decode_step(
        self,
        token: int,
        *,
        return_logits: bool = False,
    ) -> tuple[int, np.ndarray | None]:
        if not self._handle:
            raise RuntimeError("Engine closed")
        out_tok = ctypes.c_int32(0)
        logits_np = np.empty(self.vocab_size, dtype=np.float32) if return_logits else None
        logits_ptr = (
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_np is not None
            else None
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_decode_step(
            self._handle,
            int(token),
            logits_ptr,
            ctypes.byref(out_tok),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_decode_step failed: {err.value.decode()}")
        self._kv_adapter_slot = self.active_lora_slot
        self._kv_tokens.append(int(token))
        return int(out_tok.value), logits_np

    def decode_greedy_stream(
        self,
        start_token: int,
        *,
        max_steps: int,
        eos_ids: Sequence[int] | set[int] | None = None,
        ignore_eos: bool = False,
        on_token: Callable[[int, float], bool] | None = None,
    ) -> tuple[list[int], list[float], float, float]:
        """Run 2-deep pipelined C++ greedy decode, invoking `on_token(tok_id, itl_ms)` live.

        `on_token` returns `True` to stop decoding early (e.g., stop sequence or spec switch).
        """
        if not self._handle:
            raise RuntimeError("Engine closed")
        steps = int(max_steps)
        if steps <= 0:
            return [], [], 0.0, 0.0

        eos_list = (
            (list(self.eos_token_ids) if self.eos_token_ids else [self.eos_token_id])
            if eos_ids is None
            else [int(x) for x in eos_ids if int(x) >= 0]
        )
        eos_arr = np.ascontiguousarray(eos_list, dtype=np.int32) if eos_list else None
        out_arr = np.empty(steps, dtype=np.int32)
        itl_arr = np.zeros(steps, dtype=np.float64)
        n_gen = ctypes.c_int32(0)
        dec_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(1024)
        cb_exc: list[BaseException] = []

        if on_token is not None:

            def _trampoline(tok_id: int, itl_ms: float, _ud: Any) -> int:
                try:
                    return 1 if on_token(int(tok_id), float(itl_ms)) else 0
                except BaseException as exc:  # noqa: BLE001 - never unwind across C ABI
                    cb_exc.append(exc)
                    return 1

            cb_obj = _SGTokenCallback(_trampoline)
        else:
            cb_obj = _SGTokenCallback(0)

        rc = self._lib.sg_engine_decode_greedy_stream(
            self._handle,
            int(start_token),
            steps,
            eos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if eos_arr is not None
            else None,
            int(eos_arr.size) if eos_arr is not None else 0,
            1 if ignore_eos else 0,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(n_gen),
            itl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cb_obj,
            None,
            ctypes.byref(dec_ms),
            ctypes.byref(gpu_ms),
            err,
            len(err),
        )
        if cb_exc:
            raise cb_exc[0]
        if rc != 0:
            raise RuntimeError(f"sg_engine_decode_greedy_stream failed: {err.value.decode()}")

        k = int(n_gen.value)
        toks = [int(t) for t in out_arr[:k].tolist()]
        itls = [float(v) for v in itl_arr[:k].tolist()]
        if k > 0:
            self._kv_adapter_slot = self.active_lora_slot
            self._kv_tokens.append(int(start_token))
            if k > 1:
                self._kv_tokens.extend(toks[:-1])
        cur_kv = self.kv_len
        if len(self._kv_tokens) > cur_kv:
            del self._kv_tokens[cur_kv:]
        return toks, itls, float(dec_ms.value), float(gpu_ms.value)

    def _encode_prompt(self, prompt: str | Sequence[int]) -> list[int]:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("Tokenizer not attached; pass token IDs directly")
            encoded = self.tokenizer.encode(prompt)
            return [int(t) for t in (encoded.ids if hasattr(encoded, "ids") else encoded)]
        return [int(t) for t in prompt]

    def _decode_tokens(self, token_ids: Sequence[int]) -> str:
        if self.tokenizer is None:
            return ""
        return str(self.tokenizer.decode([int(t) for t in token_ids]))

    def generate(
        self,
        prompt: str | Sequence[int],
        *,
        max_new_tokens: int = 128,
        eos_id: int | None = None,
        reset_kv: bool = True,
        ignore_eos: bool = False,
        reuse_prefix: bool = False,
    ) -> NativeGenResult:
        """Run full prefill + 2-deep pipelined greedy decode completely inside C++."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        prompt_ids = self._encode_prompt(prompt)
        cached_tokens = 0
        eff_reset = reset_kv
        if reuse_prefix:
            cached_tokens = self.prepare_prefix(prompt_ids)
            active_prompt = prompt_ids[cached_tokens:]
            eff_reset = False
        else:
            active_prompt = prompt_ids
            if reset_kv:
                self._kv_tokens.clear()

        p_arr = np.ascontiguousarray(active_prompt, dtype=np.int32)
        out_arr = np.empty(int(max_new_tokens), dtype=np.int32)
        itl_arr = np.zeros(int(max_new_tokens), dtype=np.float64)
        n_gen = ctypes.c_int32(0)
        stats = _SGGenStats()
        err = ctypes.create_string_buffer(1024)

        eff_eos = self.eos_token_id if eos_id is None else int(eos_id)
        rc = self._lib.sg_engine_generate_greedy(
            self._handle,
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(p_arr.size),
            int(max_new_tokens),
            eff_eos,
            1 if eff_reset else 0,
            1 if ignore_eos else 0,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(n_gen),
            itl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(stats),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_generate_greedy failed: {err.value.decode()}")

        k = int(n_gen.value)
        toks = [int(t) for t in out_arr[:k].tolist()]
        itls = [float(v) for v in itl_arr[: max(0, k - 1)].tolist()]
        self._kv_adapter_slot = self.active_lora_slot
        self._kv_tokens.extend(int(t) for t in active_prompt)
        if k > 1:
            self._kv_tokens.extend(toks[:-1])
        cur_kv = self.kv_len
        if len(self._kv_tokens) > cur_kv:
            del self._kv_tokens[cur_kv:]
        return NativeGenResult(
            token_ids=toks,
            text=self._decode_tokens(toks),
            prompt_tokens=len(prompt_ids),
            generated_tokens=int(stats.generated_tokens),
            prefill_ms=float(stats.prefill_ms),
            decode_ms=float(stats.decode_ms),
            gpu_prefill_ms=float(stats.gpu_prefill_ms),
            gpu_decode_ms=float(stats.gpu_decode_ms),
            cpu_gap_us=float(stats.cpu_gap_us),
            itl_p50_ms=float(stats.itl_p50_ms),
            itl_p95_ms=float(stats.itl_p95_ms),
            itl_p99_ms=float(stats.itl_p99_ms),
            effective_gbs=float(stats.effective_gbs),
            itl_ms=itls,
            cached_tokens=cached_tokens,
        )

    def verify_block(
        self,
        tokens: Sequence[int],
        *,
        tree_parent: Sequence[int] | None = None,
        tree_depth: Sequence[int] | None = None,
        tree_anc: Sequence[int] | None = None,
        return_logits: bool = False,
    ) -> tuple[list[int], np.ndarray | None, float]:
        """Verify `M = 1..32` tokens in one Metal 4 NAX forward pass (causal or tree mask)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        t_arr = np.ascontiguousarray(tokens, dtype=np.int32)
        m = int(t_arr.size)
        if m < 1 or m > 32:
            raise ValueError(f"verify_block expects 1 <= M <= 32, got {m}")

        p_ptr = d_ptr = a_ptr = None
        if tree_depth is not None and tree_anc is not None:
            d_arr = np.ascontiguousarray(tree_depth, dtype=np.int32)
            a_arr = np.ascontiguousarray(tree_anc, dtype=np.uint32)
            d_ptr = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            a_ptr = a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            if tree_parent is not None:
                par_arr = np.ascontiguousarray(tree_parent, dtype=np.int32)
                p_ptr = par_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        out_argmax = np.empty(m, dtype=np.int32)
        logits_np = np.empty((m, self.vocab_size), dtype=np.float32) if return_logits else None
        logits_ptr = (
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_np is not None
            else None
        )
        err = ctypes.create_string_buffer(512)
        t0 = time.perf_counter()
        rc = self._lib.sg_engine_verify_block(
            self._handle,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m,
            p_ptr,
            d_ptr,
            a_ptr,
            logits_ptr,
            out_argmax.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            err,
            len(err),
        )
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"sg_engine_verify_block failed: {err.value.decode()}")
        self._kv_adapter_slot = self.active_lora_slot
        if tree_depth is not None and tree_anc is not None:
            # Non-linear tree slots are not valid linear prefixes until rolled back
            self._kv_tokens.extend([-1] * m)
        else:
            self._kv_tokens.extend(int(t) for t in t_arr.tolist())
        return [int(x) for x in out_argmax.tolist()], logits_np, dt_ms

    def get_verify_margins(self, m: int) -> np.ndarray:
        """Read per-row top-2 logit chunk margins `[m]` float32 from the last `verify_block`."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        mm = int(m)
        if mm < 1 or mm > 32:
            raise ValueError(f"get_verify_margins expects 1 <= m <= 32, got {mm}")
        out = np.empty(mm, dtype=np.float32)
        rc = self._lib.sg_engine_get_verify_margins(
            self._handle,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mm,
        )
        if rc != 0:
            raise RuntimeError("sg_engine_get_verify_margins failed")
        return out

    def batch_begin(self, batch_size: int, max_branch_tokens: int) -> None:
        """Freeze current KV cache in-place (0 B copied) for `B = 1..8` shared-prefix decode."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_batch_begin(
            self._handle,
            int(batch_size),
            int(max_branch_tokens),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_batch_begin failed: {err.value.decode()}")

    def decode_batch(
        self,
        tokens: Sequence[int],
        *,
        return_logits: bool = False,
    ) -> tuple[list[int], np.ndarray | None]:
        """Run one lockstep batched decode step across all active shared-prefix branches."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        t_arr = np.ascontiguousarray(tokens, dtype=np.int32)
        b = int(t_arr.size)
        if b < 1 or b > 8:
            raise ValueError(f"decode_batch expects 1 <= B <= 8, got {b}")
        out_argmax = np.empty(b, dtype=np.int32)
        logits_np = np.empty((b, self.vocab_size), dtype=np.float32) if return_logits else None
        logits_ptr = (
            logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_np is not None
            else None
        )
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_decode_batch(
            self._handle,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b,
            logits_ptr,
            out_argmax.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_decode_batch failed: {err.value.decode()}")
        return [int(x) for x in out_argmax.tolist()], logits_np

    def batch_compact(self, keep_branches: Sequence[int]) -> None:
        """Compact surviving branches in-place (e.g. Turn-5 PRM pruning `B=4 -> B=2`)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        k_arr = np.ascontiguousarray([int(i) for i in keep_branches], dtype=np.int32)
        if k_arr.size < 1:
            raise ValueError("batch_compact requires at least 1 branch index")
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_batch_compact(
            self._handle,
            k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(k_arr.size),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_batch_compact failed: {err.value.decode()}")

    def batch_end(self) -> None:
        """Release private branch tail KV storage and restore engine to frozen shared prefix."""
        if not self._handle:
            return
        rc = self._lib.sg_engine_batch_end(self._handle)
        if rc != 0:
            raise RuntimeError("sg_engine_batch_end failed")

    @staticmethod
    def _sample_from_logits(
        logits_1d: np.ndarray,
        temperature: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> int:
        if temperature <= 0.0:
            return int(np.argmax(logits_1d))
        if 0.0 < top_p < 1.0 and logits_1d.size > 256:
            # Partition in FP32 BEFORE exp() — avoids 262K-elem float64 exp() per branch (>10x faster!)
            k_top = 256
            top_idx = np.argpartition(logits_1d, -k_top)[-k_top:]
            top_vals = logits_1d[top_idx].astype(np.float64) / float(temperature)
            top_vals -= float(np.max(top_vals))
            probs = np.exp(top_vals)
            total = float(np.sum(probs))
            if not math.isfinite(total) or total <= 0.0:
                return int(np.argmax(logits_1d))
            probs /= total
            order = np.argsort(probs)[::-1]
            sorted_idx = top_idx[order]
            sorted_probs = probs[order]
            cumsum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cumsum, top_p)) + 1
            cand_idx = sorted_idx[: max(1, min(cutoff, sorted_idx.size))]
            cand_p = sorted_probs[: cand_idx.size]
            cand_p = cand_p / float(np.sum(cand_p))
            return int(rng.choice(cand_idx, p=cand_p))
        scaled = logits_1d.astype(np.float64) / float(temperature)
        scaled -= float(np.max(scaled))
        probs = np.exp(scaled)
        total = float(np.sum(probs))
        if not math.isfinite(total) or total <= 0.0:
            return int(np.argmax(logits_1d))
        probs /= total
        if 0.0 < top_p < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_probs = probs[order]
            cumsum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cumsum, top_p)) + 1
            cand_idx = order[: max(1, min(cutoff, order.size))]
            cand_p = sorted_probs[: cand_idx.size]
            cand_p = cand_p / float(np.sum(cand_p))
            return int(rng.choice(cand_idx, p=cand_p))
        return int(rng.choice(probs.size, p=probs))

    def generate_batch_shared_prefix(
        self,
        prompt: str | Sequence[int],
        *,
        batch_size: int = 4,
        max_new_tokens: int = 128,
        temperatures: float | Sequence[float] = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
        eos_ids: Sequence[int] | set[int] | None = None,
        ignore_eos: bool = False,
        reuse_prefix: bool = True,
        compact_finished: bool = True,
    ) -> NativeBatchGenResult:
        """Generate `B = 1..8` parallel branches sharing one zero-copy resident KV prefix.

        Prefills the shared prompt once, freezes the prefix KV cache in place (`0 B` copied),
        and runs lockstep batched Metal 4 decode (`decode_batch`) with optional per-branch
        temperatures and automatic `batch_compact()` as branches reach EOS.
        """
        if not self._handle:
            raise RuntimeError("Engine closed")
        b_init = int(batch_size)
        if b_init < 1 or b_init > 8:
            raise ValueError(f"batch_size must be in 1..8, got {b_init}")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if isinstance(temperatures, (int, float)):
            temps = [float(temperatures)] * b_init
        else:
            temps = [float(t) for t in temperatures]
            if len(temps) != b_init:
                raise ValueError(
                    f"temperatures length ({len(temps)}) must match batch_size ({b_init})"
                )

        eos_set: set[int] = set()
        if not ignore_eos:
            if eos_ids is None:
                if self.eos_token_ids:
                    eos_set.update(int(x) for x in self.eos_token_ids if int(x) >= 0)
                elif self.eos_token_id >= 0:
                    eos_set.add(int(self.eos_token_id))
            else:
                eos_set.update(int(x) for x in eos_ids if int(x) >= 0)

        rng = np.random.default_rng(seed)
        prompt_ids = self._encode_prompt(prompt)
        if not prompt_ids:
            raise ValueError("Prompt cannot be empty")

        cached_tokens = 0
        if reuse_prefix:
            cached_tokens = self.prepare_prefix(prompt_ids)
            active_prompt = prompt_ids[cached_tokens:]
        else:
            self.reset_kv()
            active_prompt = prompt_ids

        need_pf_logits = any(t > 0.0 for t in temps)
        t_pf0 = time.perf_counter()
        pf_tok, pf_logits = self.prefill(active_prompt, return_logits=need_pf_logits)
        prefill_ms = (time.perf_counter() - t_pf0) * 1e3
        kv_bytes_prefix = int(self.stats().kv_cache_bytes)

        branch_tokens: list[list[int]] = [[] for _ in range(b_init)]
        cur_tokens: list[int] = []
        for bi in range(b_init):
            if temps[bi] > 0.0 and pf_logits is not None:
                tok0 = self._sample_from_logits(pf_logits, temps[bi], top_p, rng)
            else:
                tok0 = int(pf_tok)
            branch_tokens[bi].append(tok0)
            cur_tokens.append(tok0)

        if max_new_tokens == 1:
            return NativeBatchGenResult(
                token_ids=branch_tokens,
                texts=[self._decode_tokens(ts) for ts in branch_tokens],
                prompt_tokens=len(prompt_ids),
                cached_tokens=cached_tokens,
                prefill_ms=prefill_ms,
                fork_ms=0.0,
                decode_ms=0.0,
                decode_steps=0,
                total_generated_tokens=b_init,
                kv_bytes_prefix=kv_bytes_prefix,
                kv_bytes_with_batch=kv_bytes_prefix,
            )

        t_fork0 = time.perf_counter()
        self.batch_begin(b_init, max_new_tokens - 1)
        fork_ms = (time.perf_counter() - t_fork0) * 1e3
        kv_bytes_with_batch = int(self.stats().kv_cache_bytes)

        decode_steps = 0
        t_dec0 = time.perf_counter()
        try:
            active_orig = list(range(b_init))
            if not ignore_eos and eos_set:
                keep_pos = [k for k, oi in enumerate(active_orig) if cur_tokens[k] not in eos_set]
                if len(keep_pos) == 0:
                    active_orig = []
                elif compact_finished and len(keep_pos) < len(active_orig):
                    self.batch_compact(keep_pos)
                    active_orig = [active_orig[k] for k in keep_pos]
                    cur_tokens = [cur_tokens[k] for k in keep_pos]

            for _ in range(max_new_tokens - 1):
                if not active_orig:
                    break
                need_logits = any(temps[oi] > 0.0 for oi in active_orig)
                argm, logits_b = self.decode_batch(cur_tokens, return_logits=need_logits)
                decode_steps += 1
                next_cur: list[int] = []
                for k, oi in enumerate(active_orig):
                    if temps[oi] > 0.0 and logits_b is not None:
                        nxt = self._sample_from_logits(logits_b[k], temps[oi], top_p, rng)
                    else:
                        nxt = int(argm[k])
                    branch_tokens[oi].append(nxt)
                    next_cur.append(nxt)
                cur_tokens = next_cur

                if not ignore_eos and eos_set:
                    keep_pos = [
                        k for k, tok in enumerate(cur_tokens) if tok not in eos_set
                    ]
                    if len(keep_pos) == 0:
                        active_orig = []
                        break
                    if compact_finished and len(keep_pos) < len(active_orig):
                        self.batch_compact(keep_pos)
                        active_orig = [active_orig[k] for k in keep_pos]
                        cur_tokens = [cur_tokens[k] for k in keep_pos]
        finally:
            self.batch_end()
        decode_ms = (time.perf_counter() - t_dec0) * 1e3

        return NativeBatchGenResult(
            token_ids=branch_tokens,
            texts=[self._decode_tokens(ts) for ts in branch_tokens],
            prompt_tokens=len(prompt_ids),
            cached_tokens=cached_tokens,
            prefill_ms=prefill_ms,
            fork_ms=fork_ms,
            decode_ms=decode_ms,
            decode_steps=decode_steps,
            total_generated_tokens=sum(len(ts) for ts in branch_tokens),
            kv_bytes_prefix=kv_bytes_prefix,
            kv_bytes_with_batch=kv_bytes_with_batch,
        )

    def set_hidden_taps(
        self,
        layer_indices: Sequence[int],
        *,
        include_final_norm: bool = True,
        max_tokens: int = 256,
    ) -> None:
        """Enable zero-overhead multi-layer hidden-state tap capture (for DFlash-2 / QAT-PC-Refine)."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        idx_arr = np.ascontiguousarray([int(i) for i in layer_indices], dtype=np.int32)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_set_hidden_taps(
            self._handle,
            idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if idx_arr.size > 0 else None,
            int(idx_arr.size),
            1 if include_final_norm else 0,
            int(max_tokens),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_set_hidden_taps failed: {err.value.decode()}")

    def clear_hidden_taps(self) -> None:
        """Disable hidden-state tap capture and release the tap buffer (`0 B`, `0` dispatches)."""
        if not self._handle:
            return
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_set_hidden_taps(self._handle, None, 0, 0, 0, err, len(err))
        if rc != 0:
            raise RuntimeError(f"sg_engine_set_hidden_taps(clear) failed: {err.value.decode()}")

    def read_hidden_taps(self) -> np.ndarray:
        """Return contiguous `[n_tokens, n_taps * H]` FP16 taps from the last prefill/decode/verify."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        n_tok = ctypes.c_int32(0)
        n_taps = ctypes.c_int32(0)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_read_hidden_taps(
            self._handle, None, ctypes.byref(n_tok), ctypes.byref(n_taps), err, len(err)
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_read_hidden_taps(query) failed: {err.value.decode()}")
        nt, nk = int(n_tok.value), int(n_taps.value)
        if nt <= 0 or nk <= 0:
            return np.empty((0, nk * self.hidden_size), dtype=np.float16)
        out = np.empty((nt, nk * self.hidden_size), dtype=np.float16)
        rc = self._lib.sg_engine_read_hidden_taps(
            self._handle,
            out.ctypes.data,
            ctypes.byref(n_tok),
            ctypes.byref(n_taps),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_read_hidden_taps failed: {err.value.decode()}")
        return out

    def lookup_embeddings(
        self,
        tokens: Sequence[int] | np.ndarray,
        *,
        apply_embed_scale: bool = True,
    ) -> np.ndarray:
        """Look up `[n_tokens, H]` FP16 rows directly from the engine's resident embedding table."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        t_arr = np.ascontiguousarray(tokens, dtype=np.int32).reshape(-1)
        n = int(t_arr.size)
        if n == 0:
            return np.empty((0, self.hidden_size), dtype=np.float16)
        ov = self._multimodal_prefill_override
        if ov is not None and apply_embed_scale:
            ov_ids, ov_embeds, img_tok_id = ov
            k = n - 1
            if (
                k > 0
                and k <= len(ov_ids)
                and int(img_tok_id) in t_arr
                and t_arr[:k].tolist() == ov_ids[len(ov_ids) - k :]
            ):
                self._multimodal_prefill_override = None
                prefix_f16 = ov_embeds[len(ov_ids) - k :].astype(np.float16, copy=False)
                tail_f16 = self.lookup_embeddings([int(t_arr[-1])], apply_embed_scale=True)
                return np.ascontiguousarray(
                    np.concatenate([prefix_f16, tail_f16], axis=0), dtype=np.float16
                )
        out = np.empty((n, self.hidden_size), dtype=np.float16)
        err = ctypes.create_string_buffer(512)
        rc = self._lib.sg_engine_lookup_embed(
            self._handle,
            t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            1 if apply_embed_scale else 0,
            out.ctypes.data,
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(f"sg_engine_lookup_embed failed: {err.value.decode()}")
        return out

    def generate_suffix_spec(
        self,
        prompt: str | Sequence[int],
        *,
        max_new_tokens: int = 128,
        max_draft: int = 15,
        eos_id: int | None = None,
        ignore_eos: bool = False,
        reference_tokens: Sequence[int] | None = None,
        reuse_prefix: bool = False,
    ) -> NativeSpecResult:
        """100% bit-exact lossless suffix-speculative decoding on Metal 4 NAX `verify_block`."""
        prompt_ids = self._encode_prompt(prompt)
        eff_eos = self.eos_token_id if eos_id is None else int(eos_id)
        eos_set: set[int] = set(self.eos_token_ids)
        if eff_eos >= 0:
            eos_set.add(eff_eos)

        drafter = SuffixPromptDrafter(min_n=2, max_n=12)
        drafter.seed(prompt_ids)
        if reference_tokens:
            drafter.index_reference(reference_tokens)

        cached_tokens = 0
        tp0 = time.perf_counter()
        if reuse_prefix:
            cached_tokens = self.prepare_prefix(prompt_ids)
            first_tok, _ = self.prefill(prompt_ids[cached_tokens:], return_logits=False)
        else:
            self.reset_kv()
            first_tok, _ = self.prefill(prompt_ids, return_logits=False)
        prefill_ms = (time.perf_counter() - tp0) * 1e3

        generated: list[int] = [first_tok]
        context: list[int] = list(prompt_ids) + [first_tok]
        drafter.update([first_tok])

        verify_calls = 0
        total_accepted = 0
        total_proposed = 0

        td0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            if not ignore_eos and generated[-1] in eos_set:
                break

            remaining = max_new_tokens - len(generated)
            draft_limit = min(int(max_draft), remaining - 1) if remaining > 1 else 0
            draft = drafter.propose(context, max_draft=draft_limit).tokens if draft_limit > 0 else []

            if not draft:
                nxt, _ = self.decode_step(generated[-1], return_logits=False)
                generated.append(nxt)
                context.append(nxt)
                drafter.update([nxt])
                verify_calls += 1
                total_accepted += 1
                continue

            # Verify block = [last_accepted_token, draft_0, ..., draft_{K-1}] (M = K + 1 <= 16)
            kv_before = self.kv_len
            block = [generated[-1]] + list(draft)
            preds, _, _ = self.verify_block(block, return_logits=False)
            verify_calls += 1
            total_proposed += len(draft)

            accepted_new: list[int] = []
            for j, d_tok in enumerate(draft):
                if preds[j] == d_tok:
                    accepted_new.append(d_tok)
                    if not ignore_eos and d_tok in eos_set:
                        break
                else:
                    # First mismatch: emit target's exact correction token preds[j]
                    accepted_new.append(preds[j])
                    break
            else:
                # All K draft tokens accepted! Also emit bonus token preds[K]!
                if len(generated) + len(accepted_new) < max_new_tokens:
                    accepted_new.append(preds[len(draft)])

            # Rollback KV cache cleanly to keep ONLY verified & consumed tokens:
            # kv_before held tokens up to generated[-2]; block[0] is generated[-1].
            # After appending accepted_new (length L), the next token to be fed in is accepted_new[-1],
            # so KV cache must retain kv_before + L entries (everything strictly BEFORE accepted_new[-1]!).
            keep_kv = kv_before + len(accepted_new)
            if keep_kv < self.kv_len:
                self.rollback_kv(keep_kv)

            # Truncate if over budget
            if len(generated) + len(accepted_new) > max_new_tokens:
                accepted_new = accepted_new[: max_new_tokens - len(generated)]
            generated.extend(accepted_new)
            context.extend(accepted_new)
            drafter.update(accepted_new)
            total_accepted += len(accepted_new)

        decode_ms = (time.perf_counter() - td0) * 1e3
        return NativeSpecResult(
            token_ids=generated,
            text=self._decode_tokens(generated),
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated),
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            verify_calls=verify_calls,
            accepted_tokens=total_accepted,
            proposed_tokens=total_proposed,
            cached_tokens=cached_tokens,
        )

    def generate_dflash2(
        self,
        prompt: str | Sequence[int],
        drafter: Any,
        *,
        max_new_tokens: int = 128,
        block_size: int = 16,
        diffusion_steps: int = 1,
        tie_margin: float = 0.25,
        eos_id: int | None = None,
        ignore_eos: bool = False,
        suffix_fallback: bool = False,
    ) -> Any:
        """Run 100% lossless pure-MLX `DFlash-2` parallel block-diffusion speculative decoding."""
        from sg_infer.engine.speculative.dflash2_mlx import DFlash2NativeSpecDecoder

        dec = DFlash2NativeSpecDecoder(
            self,
            drafter,
            block_size=block_size,
            diffusion_steps=diffusion_steps,
            tie_margin=tie_margin,
            suffix_fallback=suffix_fallback,
        )
        return dec.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            ignore_eos=ignore_eos,
        )

    def _get_or_create_vision_encoder(self, model_dir: str | Path | None = None) -> Any:
        if self._vision_encoder is None:
            from sg_infer.engine.vision_gemma4 import Gemma4VisionEncoder

            mdir = Path(model_dir) if model_dir is not None else self.model_dir
            if mdir is None:
                raise ValueError(
                    "No `vision_encoder` provided and engine has no `model_dir`; "
                    "pass `vision_encoder=Gemma4VisionEncoder(model_dir)`."
                )
            self._vision_encoder = Gemma4VisionEncoder(mdir, lazy=True)
        return self._vision_encoder

    def generate_multimodal(
        self,
        prompt: str,
        images: Sequence[Any] | None = None,
        *,
        vision_encoder: Any | None = None,
        max_new_tokens: int = 256,
        max_soft_tokens: int | None = None,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
        raw_prompt: bool = False,
        eos_id: int | None = None,
        ignore_eos: bool = False,
        reset_kv: bool = True,
        unload_vision_after_encode: bool = False,
        tree_drafter_decoder: Any | None = None,
        tree_drafter_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Run native Gemma-4 vision encoding + Metal 4 multimodal prefill + fast Metal/speculative decode."""
        if not self._handle:
            raise RuntimeError("Engine closed")
        if images is None:
            img_list: list[Any] = []
        elif isinstance(images, (str, Path, bytes, bytearray, memoryview, np.ndarray)) or not isinstance(
            images, Sequence
        ):
            img_list = [images]
        else:
            img_list = list(images)
        if not img_list:
            if tree_drafter_decoder is not None:
                return tree_drafter_decoder.generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    eos_id=eos_id,
                    ignore_eos=ignore_eos,
                    reset_kv=reset_kv,
                    **(tree_drafter_kwargs or {}),
                )
            return self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                eos_id=eos_id,
                reset_kv=reset_kv,
                ignore_eos=ignore_eos,
            )

        from sg_infer.engine.vision_gemma4 import (
            build_gemma4_multimodal_prompt,
            splice_vision_embeddings,
        )

        enc = vision_encoder if vision_encoder is not None else self._get_or_create_vision_encoder()
        t_vis0 = time.perf_counter()
        encoded_imgs = enc.encode_images(
            img_list, max_soft_tokens=max_soft_tokens, clear_cache=True
        )
        vision_encode_ms = (time.perf_counter() - t_vis0) * 1e3
        n_soft_list = [e.num_soft_tokens for e in encoded_imgs]
        total_soft = sum(n_soft_list)
        if unload_vision_after_encode:
            enc.unload()

        token_ids = build_gemma4_multimodal_prompt(
            prompt,
            n_soft_list,
            self.tokenizer,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            raw_prompt=raw_prompt,
            boi_token_id=enc.config.boi_token_id,
            image_token_id=enc.config.image_token_id,
            eoi_token_id=enc.config.eoi_token_id,
        )
        safe_ids = [
            enc.config.pad_token_id if t == enc.config.image_token_id else t for t in token_ids
        ]
        text_emb_f16 = self.lookup_embeddings(safe_ids, apply_embed_scale=True)
        merged_f32 = splice_vision_embeddings(
            token_ids,
            text_emb_f16.astype(np.float32),
            encoded_imgs,
            image_token_id=enc.config.image_token_id,
        )
        del text_emb_f16, encoded_imgs
        mx.clear_cache()

        if tree_drafter_decoder is not None:
            self._multimodal_prefill_override = (
                list(token_ids),
                merged_f32,
                int(enc.config.image_token_id),
            )
            try:
                res = tree_drafter_decoder.generate(
                    token_ids,
                    max_new_tokens=max_new_tokens,
                    eos_id=eos_id,
                    ignore_eos=ignore_eos,
                    reset_kv=reset_kv,
                    reuse_prefix=False,
                    **(tree_drafter_kwargs or {}),
                )
            finally:
                self._multimodal_prefill_override = None
            res.vision_encode_ms = vision_encode_ms
            res.vision_soft_tokens = total_soft
            return res

        if reset_kv:
            self.reset_kv()
        tp0 = time.perf_counter()
        first_tok, _ = self.prefill_embeddings(
            merged_f32,
            return_logits=False,
            placeholder_tokens=[-1] * len(token_ids),
        )
        prefill_ms = (time.perf_counter() - tp0) * 1e3

        eos_set: set[int] = set()
        if not ignore_eos:
            eos_set.update(int(x) for x in self.eos_token_ids)
            eos_set.add(int(self.eos_token_id if eos_id is None else eos_id))

        generated = [int(first_tok)]
        itls: list[float] = []
        decode_ms = 0.0
        gpu_decode_ms = 0.0
        if max_new_tokens > 1 and (ignore_eos or int(first_tok) not in eos_set):
            rest_toks, rest_itls, decode_ms, gpu_decode_ms = self.decode_greedy_stream(
                int(first_tok),
                max_steps=int(max_new_tokens) - 1,
                eos_ids=sorted(eos_set) if not ignore_eos else (),
                ignore_eos=ignore_eos,
            )
            generated.extend(rest_toks)
            itls = rest_itls

        itls_arr = np.asarray(itls, dtype=np.float64)
        p50 = float(np.percentile(itls_arr, 50)) if itls_arr.size else 0.0
        p95 = float(np.percentile(itls_arr, 95)) if itls_arr.size else 0.0
        p99 = float(np.percentile(itls_arr, 99)) if itls_arr.size else 0.0
        st = self.stats()
        dec_steps = max(0, len(generated) - 1)
        eff_gbs = (
            (st.weight_bytes_active_decode * dec_steps) / (decode_ms * 1e6)
            if (dec_steps > 0 and decode_ms > 0)
            else 0.0
        )
        cpu_gap_us = (
            ((decode_ms - gpu_decode_ms) * 1000.0 / dec_steps)
            if (dec_steps > 0 and decode_ms >= gpu_decode_ms)
            else 0.0
        )
        return NativeGenResult(
            token_ids=generated,
            text=self._decode_tokens(generated),
            prompt_tokens=len(token_ids),
            generated_tokens=len(generated),
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            gpu_prefill_ms=0.0,
            gpu_decode_ms=gpu_decode_ms,
            cpu_gap_us=cpu_gap_us,
            itl_p50_ms=p50,
            itl_p95_ms=p95,
            itl_p99_ms=p99,
            effective_gbs=eff_gbs,
            itl_ms=itls,
            cached_tokens=0,
            vision_encode_ms=vision_encode_ms,
            vision_soft_tokens=total_soft,
        )

    def stats(self) -> NativeEngineStats:
        if not self._handle:
            raise RuntimeError("Engine closed")
        st = _SGEngineStats()
        self._lib.sg_engine_get_stats(self._handle, ctypes.byref(st))
        return NativeEngineStats(
            weight_bytes_active_decode=int(st.weight_bytes_active_decode),
            weight_bytes_total_vram=int(st.weight_bytes_total_vram),
            kv_cache_bytes=int(st.kv_cache_bytes),
            kv_len=int(st.kv_len),
            active_adapter_slot=int(st.active_adapter_slot),
            supports_metal4_nax=bool(st.supports_metal4_nax),
            last_prefill_ms=float(st.last_prefill_ms),
            last_decode_ms=float(st.last_decode_ms),
            last_gpu_decode_ms=float(st.last_gpu_decode_ms),
            last_verify_ms=float(st.last_verify_ms),
            device_name=st.device_name.decode("utf-8", "replace"),
        )


NativeMetalEngine = NativeMetalQwen3Engine
NativeMetalModel = NativeMetalQwen3Engine


# ---------------------------------------------------------------------------
# Pluggable Multi-Architecture Loader Registry (`NativeArchAdapter`)
# ---------------------------------------------------------------------------


def _extract_config_model_types(obj: Any) -> list[str]:
    """Return ordered, deduplicated lowercase `model_type` candidates from a model, config, or str."""
    out: list[str] = []

    def _add(val: Any) -> None:
        if not val:
            return
        s = str(val).strip().lower()
        if s and s not in out:
            out.append(s)

    if isinstance(obj, str):
        _add(obj)
        return out
    if isinstance(obj, dict) and not isinstance(obj, nn.Module):
        _add(obj.get("model_type"))
        tc = obj.get("text_config")
        if isinstance(tc, dict):
            _add(tc.get("model_type"))
        return out

    _add(getattr(obj, "model_type", None))
    args = getattr(obj, "args", None)
    if args is not None:
        _add(getattr(args, "model_type", None))
        tc = getattr(args, "text_config", None)
        if isinstance(tc, dict):
            _add(tc.get("model_type"))
    lm = getattr(obj, "language_model", None)
    if lm is not None:
        _add(getattr(lm, "model_type", None))
        lm_args = getattr(lm, "args", None)
        if lm_args is not None:
            _add(getattr(lm_args, "model_type", None))
    return out


def _resolve_text_config(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Return flattened text config dict (merging top-level defaults under `text_config`)."""
    tc = cfg_dict.get("text_config")
    if not isinstance(tc, dict):
        return cfg_dict
    merged = dict(tc)
    for key in ("tie_word_embeddings", "vocab_size", "eos_token_id", "bos_token_id"):
        if key not in merged and key in cfg_dict:
            merged[key] = cfg_dict[key]
    return merged


def _resolve_eos_token_ids(
    tcfg: dict[str, Any],
    cfg_dict: dict[str, Any],
    tokenizer: Any,
    *,
    generation_config: dict[str, Any] | None = None,
    fallback_eos_id: int | None = None,
) -> tuple[int, ...]:
    """Collect deduplicated multi-EOS stop token IDs across config, generation_config & tokenizer."""
    out: list[int] = []

    def _add(src: Any) -> None:
        if src is None:
            return
        if isinstance(src, (set, frozenset)):
            items = sorted(src)
        elif isinstance(src, (list, tuple)):
            items = list(src)
        else:
            items = [src]
        for item in items:
            if isinstance(item, bool):
                continue
            try:
                tid = int(item)
            except (TypeError, ValueError):
                continue
            if tid >= 0 and tid not in out:
                out.append(tid)

    if isinstance(generation_config, dict):
        _add(generation_config.get("eos_token_id"))
    _add(tcfg.get("eos_token_id"))
    _add(cfg_dict.get("eos_token_id"))
    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_ids", None))
        _add(getattr(tokenizer, "eos_token_id", None))
        inner_tok = getattr(tokenizer, "_tokenizer", None)
        if inner_tok is not None:
            _add(getattr(inner_tok, "eos_token_id", None))
    if fallback_eos_id is not None:
        _add(fallback_eos_id)
    return tuple(out)


def _resolve_eos_token_id(
    tcfg: dict[str, Any],
    cfg_dict: dict[str, Any],
    tokenizer: Any,
    default: int = 2,
) -> int:
    ids = _resolve_eos_token_ids(tcfg, cfg_dict, tokenizer, fallback_eos_id=default)
    return int(ids[0]) if ids else int(default)


def _detect_weight_prefix(streamer: _SafetensorsStreamer) -> str:
    """Detect the language-model tensor prefix in a safetensors checkpoint."""
    for pfx in ("language_model.model", "model.language_model", "model"):
        if streamer.has_key(f"{pfx}.embed_tokens.weight") or streamer.has_key(
            f"{pfx}.layers.0.input_layernorm.weight"
        ):
            return pfx
    return "model"


def _resolve_layer_quant_spec(
    prefix: str,
    quant_cfg: dict[str, Any],
    *,
    w_shape: tuple[int, ...],
    s_shape: tuple[int, ...],
    expected_k: int | None = None,
) -> tuple[int, int, str]:
    """Infer exact `(bits, group_size, mode)` for a quantized safetensors tensor."""
    top_bits = int(quant_cfg.get("bits", 4))
    top_gs = int(quant_cfg.get("group_size", 64))
    top_mode = str(quant_cfg.get("mode", "affine")).lower()

    # Check explicit per-layer override in HF/MLX quantization dict
    override: dict[str, Any] | None = None
    candidates = [prefix]
    if prefix.startswith("model.language_model."):
        candidates.append(prefix.replace("model.language_model.", "language_model.model.", 1))
    elif prefix.startswith("language_model.model."):
        candidates.append(prefix.removeprefix("language_model."))
    for cand in candidates:
        entry = quant_cfg.get(cand)
        if isinstance(entry, dict):
            override = entry
            break

    k_packed = int(w_shape[-1])
    n_groups = max(1, int(s_shape[-1]))
    if override is not None:
        in_bits = int(override.get("bits", top_bits))
        in_gs = int(override.get("group_size", top_gs))
        in_mode = str(override.get("mode", top_mode)).lower()
        return in_bits, in_gs, in_mode

    if expected_k is not None and k_packed > 0 and expected_k % k_packed == 0:
        elems_per_u32 = expected_k // k_packed
        if elems_per_u32 in (4, 8, 16) and expected_k % n_groups == 0:
            return 32 // elems_per_u32, expected_k // n_groups, top_mode

    in_bits = top_bits if top_bits in (4, 8) else 4
    in_gs = (k_packed * (32 // in_bits)) // n_groups
    if in_gs <= 0:
        in_gs = top_gs
    return in_bits, in_gs, top_mode


def _is_q8_affine_gs64_ckpt(
    streamer: _SafetensorsStreamer,
    prefix: str,
    *,
    quant_cfg: dict[str, Any],
    expected_k: int | None = None,
) -> bool:
    """Return True iff `prefix` is stored in safetensors as MLX 8-bit affine `group_size=64`."""
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scales"
    b_key = f"{prefix}.biases"
    if not (streamer.has_key(s_key) and streamer.has_key(b_key)):
        return False
    _, w_shape = streamer.tensor_meta(w_key)
    _, s_shape = streamer.tensor_meta(s_key)
    in_bits, in_gs, in_mode = _resolve_layer_quant_spec(
        prefix, quant_cfg, w_shape=w_shape, s_shape=s_shape, expected_k=expected_k
    )
    return in_bits == 8 and in_gs == 64 and in_mode == "affine"


def _stream_q8_affine_gs64_tensor(
    streamer: _SafetensorsStreamer,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-requantize NumPy stream for MLX 8-bit affine `gs=64` `(codes_u32 [N, K/4], sb_f16)`."""
    w_np = streamer.read_numpy_u32(f"{prefix}.weight")
    s_np = streamer.read_numpy_f16(f"{prefix}.scales")
    b_np = streamer.read_numpy_f16(f"{prefix}.biases")
    sb_np = np.ascontiguousarray(
        np.stack([s_np, b_np], axis=-1).reshape(s_np.shape[0], -1),
        dtype=np.float16,
    )
    del s_np, b_np
    return w_np, sb_np


def _stream_q8_affine_gs64_smart(
    streamer: _SafetensorsStreamer,
    prefix: str,
    *,
    quant_cfg: dict[str, Any],
    expected_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream MLX Q8 affine gs=64 zero-requantize, or quantize BF16/FP16 directly to Q8 affine gs=64."""
    if _is_q8_affine_gs64_ckpt(streamer, prefix, quant_cfg=quant_cfg, expected_k=expected_k):
        return _stream_q8_affine_gs64_tensor(streamer, prefix)
    w_mx = _stream_f16_tensor_smart(streamer, prefix, quant_cfg=quant_cfg, expected_k=expected_k)
    wq, sc, bi = mx.quantize(w_mx, group_size=64, bits=8, mode="affine")
    sb = mx.stack([sc.astype(mx.float16), bi.astype(mx.float16)], axis=-1).reshape(sc.shape[0], -1)
    mx.eval(wq, sb)
    out = (_as_c_u32(wq), _as_c_f16(sb))
    del w_mx, wq, sc, bi, sb
    mx.clear_cache()
    return out


def _is_q8_affine_gs64_module(mod: Any) -> bool:
    return (
        _is_quantized_linear_like(mod)
        and int(getattr(mod, "bits", 0)) == 8
        and int(getattr(mod, "group_size", 0)) == 64
        and str(getattr(mod, "mode", "affine")).lower() == "affine"
        and getattr(mod, "biases", None) is not None
    )


def _extract_q8_linear_arrays(mod: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw MLX 8-bit affine `gs=64` `(codes_u32 [N, K/4], sb_f16 [N, 2*(K/64)])`."""
    sb = mx.stack(
        [mod.scales.astype(mx.float16), mod.biases.astype(mx.float16)], axis=-1
    ).reshape(mod.scales.shape[0], -1)
    mx.eval(mod.weight, sb)
    out = (_as_c_u32(mod.weight), _as_c_f16(sb))
    del sb
    return out


def _stream_q4_tensor_smart(
    streamer: _SafetensorsStreamer,
    prefix: str,
    *,
    qmode: int,
    quant_cfg: dict[str, Any],
    expected_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream any safetensors Linear/Embedding weight into `(codes_u32, sb_f16)` with low peak RAM."""
    quant_fn = quantize_q4_affine_mlx if qmode == SG_QUANT_Q4_AFFINE else quantize_q4_0_mlx
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scales"
    b_key = f"{prefix}.biases"

    if streamer.has_key(s_key) and streamer.has_key(b_key):
        _, w_shape = streamer.tensor_meta(w_key)
        _, s_shape = streamer.tensor_meta(s_key)
        in_bits, in_gs, in_mode = _resolve_layer_quant_spec(
            prefix, quant_cfg, w_shape=w_shape, s_shape=s_shape, expected_k=expected_k
        )
        # Fast zero-requantize path when checkpoint is already 4-bit affine gs=64!
        if in_bits == 4 and in_gs == 64 and in_mode == "affine" and qmode == SG_QUANT_Q4_AFFINE:
            w_np = streamer.read_numpy_u32(w_key)
            s_np = streamer.read_numpy_f16(s_key)
            b_np = streamer.read_numpy_f16(b_key)
            sb_np = np.ascontiguousarray(
                np.stack([s_np, b_np], axis=-1).reshape(s_np.shape[0], -1),
                dtype=np.float16,
            )
            del s_np, b_np
            return w_np, sb_np

        n_rows = int(w_shape[0])
        k_cols = int(w_shape[1]) * (32 // in_bits)
        if n_rows > 16384:
            sb_cols = (2 * (k_cols // 64)) if qmode == SG_QUANT_Q4_AFFINE else (k_cols // 32)
            codes_all = np.empty((n_rows, k_cols // 8), dtype=np.uint32)
            sb_all = np.empty((n_rows, sb_cols), dtype=np.float16)
            for r0 in range(0, n_rows, 16384):
                r1 = min(r0 + 16384, n_rows)
                w_dq = mx.dequantize(
                    streamer.read_rows(w_key, r0, r1),
                    streamer.read_rows(s_key, r0, r1),
                    streamer.read_rows(b_key, r0, r1),
                    group_size=in_gs,
                    bits=in_bits,
                    mode=in_mode,
                )
                c_s, sb_s = quant_fn(w_dq)
                codes_all[r0:r1] = c_s
                sb_all[r0:r1] = sb_s
                del w_dq, c_s, sb_s
                mx.clear_cache()
            return np.ascontiguousarray(codes_all), np.ascontiguousarray(sb_all)

        w_mx = streamer.read_tensor(w_key)
        s_mx = streamer.read_tensor(s_key)
        b_mx = streamer.read_tensor(b_key)
        w_dq = mx.dequantize(w_mx, s_mx, b_mx, group_size=in_gs, bits=in_bits, mode=in_mode)
        del w_mx, s_mx, b_mx
        out = quant_fn(w_dq)
        del w_dq
        return out

    _, shape = streamer.tensor_meta(w_key)
    n_rows, k_cols = int(shape[0]), int(shape[1])
    if n_rows > 16384:
        sb_cols = (2 * (k_cols // 64)) if qmode == SG_QUANT_Q4_AFFINE else (k_cols // 32)
        codes_all = np.empty((n_rows, k_cols // 8), dtype=np.uint32)
        sb_all = np.empty((n_rows, sb_cols), dtype=np.float16)
        for r0 in range(0, n_rows, 16384):
            r1 = min(r0 + 16384, n_rows)
            w_strip = streamer.read_rows(w_key, r0, r1)
            c_s, sb_s = quant_fn(w_strip)
            codes_all[r0:r1] = c_s
            sb_all[r0:r1] = sb_s
            del w_strip, c_s, sb_s
            mx.clear_cache()
        return np.ascontiguousarray(codes_all), np.ascontiguousarray(sb_all)

    w_mx = streamer.read_tensor(w_key)
    out = quant_fn(w_mx)
    del w_mx
    return out


def _stream_f16_tensor_smart(
    streamer: _SafetensorsStreamer,
    prefix: str,
    *,
    quant_cfg: dict[str, Any],
    expected_k: int | None = None,
) -> mx.array:
    """Stream any safetensors Linear/Embedding weight as FP16/BF16 `mx.array` (dequantizing if needed)."""
    w_key = f"{prefix}.weight"
    s_key = f"{prefix}.scales"
    b_key = f"{prefix}.biases"
    if streamer.has_key(s_key) and streamer.has_key(b_key):
        _, w_shape = streamer.tensor_meta(w_key)
        _, s_shape = streamer.tensor_meta(s_key)
        in_bits, in_gs, in_mode = _resolve_layer_quant_spec(
            prefix, quant_cfg, w_shape=w_shape, s_shape=s_shape, expected_k=expected_k
        )
        w_mx = streamer.read_tensor(w_key)
        s_mx = streamer.read_tensor(s_key)
        b_mx = streamer.read_tensor(b_key)
        out = mx.dequantize(w_mx, s_mx, b_mx, group_size=in_gs, bits=in_bits, mode=in_mode)
        del w_mx, s_mx, b_mx
        return out
    return streamer.read_tensor(w_key)


def _compute_llama3_inv_freq(
    head_dim: int,
    rotary_dim: int,
    theta: float,
    scaling: dict[str, Any],
) -> np.ndarray:
    """Compute exact Llama-3 smooth wavelength-scaled RoPE `inv_freq[head_dim // 2]`."""
    eff_rot = rotary_dim if rotary_dim > 0 else head_dim
    half_d = head_dim // 2
    half_rot = eff_rot // 2
    inv_freq = np.zeros(half_d, dtype=np.float32)
    factor = float(scaling.get("factor", 8.0))
    low_freq_factor = float(scaling.get("low_freq_factor", 1.0))
    high_freq_factor = float(scaling.get("high_freq_factor", 4.0))
    old_ctx = float(scaling.get("original_max_position_embeddings", 8192))
    low_wl = old_ctx / low_freq_factor
    high_wl = old_ctx / high_freq_factor
    for i in range(half_rot):
        freq = float(theta) ** (2.0 * i / float(eff_rot))
        wl = 2.0 * math.pi * freq
        if wl > low_wl:
            freq = freq * factor
        elif wl >= high_wl:
            smooth = (old_ctx / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
            freq = freq / ((1.0 - smooth) / factor + smooth)
        inv_freq[i] = float(1.0 / freq)
    return np.ascontiguousarray(inv_freq, dtype=np.float32)


def _extract_head_and_embed_from_mlx(
    lm: Any,
    *,
    tie_emb: bool,
    qmode: int,
    hmode: int,
    use_q4_embed: bool,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Extract `(embed_f16, head_q4, head_sb, head_err_f16, final_norm_f16)` from an MLX LM."""
    emb_mod = lm.model.embed_tokens
    head_mod = emb_mod if tie_emb else lm.lm_head
    need_fp16_embed = (hmode == SG_HEAD_SCREEN_FP16) or (not use_q4_embed)

    def _to_f16_mx(mod: Any) -> mx.array:
        if isinstance(mod, nn.QuantizedEmbedding) or _is_quantized_linear_like(mod):
            return mx.dequantize(
                mod.weight,
                mod.scales,
                mod.biases,
                group_size=int(mod.group_size),
                bits=int(mod.bits),
                mode=str(getattr(mod, "mode", "affine")).lower(),
            )
        return mod.weight

    if (
        (isinstance(head_mod, nn.QuantizedEmbedding) or _is_quantized_linear_like(head_mod))
        and qmode == SG_QUANT_Q4_AFFINE
        and int(head_mod.bits) == 4
        and int(head_mod.group_size) == 64
        and getattr(head_mod, "biases", None) is not None
    ):
        sb_mx = mx.stack(
            [head_mod.scales.astype(mx.float16), head_mod.biases.astype(mx.float16)],
            axis=-1,
        ).reshape(head_mod.scales.shape[0], -1)
        mx.eval(head_mod.weight, sb_mx)
        head_q4, head_sb = _as_c_u32(head_mod.weight), _as_c_f16(sb_mx)
        del sb_mx
        head_mx_for_err = _to_f16_mx(head_mod) if hmode == SG_HEAD_SCREEN_FP16 else None
    else:
        head_mx = _to_f16_mx(head_mod)
        head_q4, head_sb = (
            quantize_q4_affine_mlx(head_mx)
            if qmode == SG_QUANT_Q4_AFFINE
            else quantize_q4_0_mlx(head_mx)
        )
        head_mx_for_err = head_mx if hmode == SG_HEAD_SCREEN_FP16 else None
        if not need_fp16_embed:
            del head_mx

    embed_f16_np: np.ndarray | None = None
    if need_fp16_embed:
        emb_mx = _to_f16_mx(emb_mod)
        embed_f16_np = _as_c_f16(emb_mx)
        del emb_mx

    head_err_np = (
        compute_head_error_bounds(head_mx_for_err, head_q4, head_sb, qmode)
        if (hmode == SG_HEAD_SCREEN_FP16 and head_mx_for_err is not None)
        else None
    )
    del head_mx_for_err
    final_norm_np = _as_c_f16(lm.model.norm.weight)
    return embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np


def _stream_head_and_embed(
    streamer: _SafetensorsStreamer,
    *,
    pfx: str,
    tie_emb: bool,
    hidden_size: int,
    qmode: int,
    hmode: int,
    use_q4_embed: bool,
    quant_cfg: dict[str, Any],
    norm_plus_one: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Stream `(embed_f16, head_q4, head_sb, head_err_f16, final_norm_f16)` from safetensors."""
    emb_prefix = f"{pfx}.embed_tokens"
    lm_head_candidates = [
        "lm_head",
        "language_model.lm_head",
        f"{pfx}.lm_head",
    ]
    head_prefix = emb_prefix
    if not tie_emb:
        for cand in lm_head_candidates:
            if streamer.has_key(f"{cand}.weight"):
                head_prefix = cand
                break

    head_q4, head_sb = _stream_q4_tensor_smart(
        streamer, head_prefix, qmode=qmode, quant_cfg=quant_cfg, expected_k=hidden_size
    )
    embed_f16_np: np.ndarray | None = None
    head_err_np: np.ndarray | None = None

    need_fp16_embed = (hmode == SG_HEAD_SCREEN_FP16) or (not use_q4_embed)
    if need_fp16_embed:
        emb_mx = _stream_f16_tensor_smart(
            streamer, emb_prefix, quant_cfg=quant_cfg, expected_k=hidden_size
        )
        embed_f16_np = _as_c_f16(emb_mx)
        if hmode == SG_HEAD_SCREEN_FP16:
            head_mx = (
                emb_mx
                if head_prefix == emb_prefix
                else _stream_f16_tensor_smart(
                    streamer, head_prefix, quant_cfg=quant_cfg, expected_k=hidden_size
                )
            )
            head_err_np = compute_head_error_bounds(head_mx, head_q4, head_sb, qmode)
            if head_mx is not emb_mx:
                del head_mx
        del emb_mx
        mx.clear_cache()

    fn_arr = streamer.read_numpy_f32(f"{pfx}.norm.weight")
    if norm_plus_one:
        fn_arr = fn_arr + 1.0
    final_norm_np = np.ascontiguousarray(fn_arr, dtype=np.float16)
    return embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np


class NativeArchAdapter(ABC):
    """Pluggable architecture loader interface for `libsg_metal.dylib`.

    Third-party and custom user architectures can subclass `NativeArchAdapter` and call
    `register_native_arch("my_custom_arch", MyCustomAdapter())` to gain full native Metal 4
    support through `NativeMetalEngine.from_pretrained()`, `from_mlx_model()`, and
    `is_native_metal_supported()`.
    """

    model_types: tuple[str, ...] = ()
    supports_screen_q8: bool = False

    @abstractmethod
    def can_load_config(self, cfg_dict: dict[str, Any]) -> bool:
        """Return True iff `cfg_dict` (parsed `config.json`) can run natively on `libsg_metal`."""

    @abstractmethod
    def can_load_mlx_model(self, model: Any, *, allow_unquantized: bool = False) -> bool:
        """Return True iff an in-memory MLX `nn.Module` can run natively on `libsg_metal`."""

    @abstractmethod
    def load_from_pretrained(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        *,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        quant_mode: int,
        head_mode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tokenizer: Any,
    ) -> NativeMetalQwen3Engine:
        """Stream weights from `streamer` into a freshly constructed `NativeMetalQwen3Engine`."""

    @abstractmethod
    def load_from_mlx_model(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        model: nn.Module,
        tokenizer: Any,
        *,
        quant_mode: str,
        head_mode: str,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        eos_token_id: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        release_mlx_weights: bool,
    ) -> NativeMetalQwen3Engine:
        """Load weights from an in-memory MLX `nn.Module` into a `NativeMetalQwen3Engine`."""


class Qwen3NativeAdapter(NativeArchAdapter):
    """Bit-exact Qwen3 dense adapter (100% untouched original Metal 4 NAX fast path)."""

    model_types: tuple[str, ...] = ("qwen3",)

    def can_load_config(self, cfg_dict: dict[str, Any]) -> bool:
        tcfg = _resolve_text_config(cfg_dict)
        if str(tcfg.get("model_type", "")).lower() != "qwen3":
            return False
        qcfg = cfg_dict.get("quantization_config") or {}
        if str(qcfg.get("quant_method", "")).lower() in ("fp8", "bitsandbytes", "gptq", "awq"):
            return False
        try:
            h = int(tcfg["hidden_size"])
            inter = int(tcfg["intermediate_size"])
            hq = int(tcfg["num_attention_heads"])
            hkv = int(tcfg["num_key_value_heads"])
            d = int(tcfg.get("head_dim", 128))
            v = int(tcfg["vocab_size"])
            n_exp = int(tcfg.get("num_experts") or 0)
        except (KeyError, TypeError, ValueError):
            return False
        return (
            d == 128
            and n_exp == 0
            and v > 0
            and h > 0
            and (h % 64) == 0
            and inter > 0
            and (inter % 64) == 0
            and hq > 0
            and hkv > 0
            and (hq % hkv) == 0
            and (hq // hkv) in (1, 2, 4, 8)
            and not bool(tcfg.get("attention_bias", False))
        )

    def can_load_mlx_model(self, model: Any, *, allow_unquantized: bool = False) -> bool:
        return _is_qwen3_mlx_model_supported(model, allow_unquantized=allow_unquantized)

    def load_from_pretrained(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        *,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        quant_mode: int,
        head_mode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tokenizer: Any,
    ) -> NativeMetalQwen3Engine:
        return engine_cls._from_pretrained_qwen3(
            model_dir,
            cfg_dict,
            streamer,
            qmode=quant_mode,
            hmode=head_mode,
            use_q4_embed=use_q4_embed,
            max_seq_len=max_seq_len,
            max_batch_tokens=max_batch_tokens,
            activation_type=activation_type,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
            kv_mode=kv_mode,
            kivi_n_sinks=kivi_n_sinks,
            kivi_residual_window=kivi_residual_window,
            tok=tokenizer,
        )

    def load_from_mlx_model(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        model: nn.Module,
        tokenizer: Any,
        *,
        quant_mode: str,
        head_mode: str,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        eos_token_id: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        release_mlx_weights: bool,
    ) -> NativeMetalQwen3Engine:
        return engine_cls._from_mlx_model_qwen3(
            model,
            tokenizer=tokenizer,
            quant_mode=quant_mode,
            head_mode=head_mode,
            use_q4_embed=use_q4_embed,
            max_seq_len=max_seq_len,
            max_batch_tokens=max_batch_tokens,
            eos_token_id=eos_token_id,
            activation_type=activation_type,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
            kv_mode=kv_mode,
            kivi_n_sinks=kivi_n_sinks,
            kivi_residual_window=kivi_residual_window,
            release_mlx_weights=release_mlx_weights,
        )


class LlamaNativeAdapter(NativeArchAdapter):
    """Dense Transformer adapter for Llama / Mistral / Mistral3 / SmolLM2 / SmolLM3.

    Supports arbitrary `head_dim in {64, 128, 256, 512}`, arbitrary GQA ratios (including 3 on
    SmolLM2-360M), optional QK-RMSNorm (off by default), optional NoPE layers (SmolLM3), and
    default / linear / Llama-3 RoPE scaling.
    """

    model_types: tuple[str, ...] = (
        "llama",
        "mistral",
        "mistral3",
        "ministral3",
        "smollm2",
        "smollm3",
    )
    supports_screen_q8: bool = True

    @staticmethod
    def _rope_cfg(tcfg: dict[str, Any]) -> dict[str, Any]:
        rc = tcfg.get("rope_scaling") or tcfg.get("rope_parameters") or {}
        return rc if isinstance(rc, dict) else {}

    def can_load_config(self, cfg_dict: dict[str, Any]) -> bool:
        mtypes = _extract_config_model_types(cfg_dict)
        if not any(m in self.model_types for m in mtypes):
            return False
        qcfg = cfg_dict.get("quantization_config") or {}
        if str(qcfg.get("quant_method", "")).lower() in ("fp8", "bitsandbytes", "gptq", "awq"):
            return False
        tcfg = _resolve_text_config(cfg_dict)
        if bool(tcfg.get("attention_bias", False)) or bool(tcfg.get("mlp_bias", False)):
            return False
        if bool(tcfg.get("rope_traditional", False)) or bool(tcfg.get("rope_interleaved", False)):
            return False
        rc = self._rope_cfg(tcfg)
        rtype = str(rc.get("rope_type") or rc.get("type") or "default").lower()
        if rtype not in ("default", "linear", "llama3"):
            return False
        try:
            h = int(tcfg["hidden_size"])
            inter = int(tcfg["intermediate_size"])
            hq = int(tcfg["num_attention_heads"])
            hkv = int(tcfg.get("num_key_value_heads") or hq)
            d = int(tcfg.get("head_dim") or (h // hq))
            v = int(tcfg["vocab_size"])
            nl = int(tcfg["num_hidden_layers"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
        return (
            d in (64, 128, 256, 512)
            and nl > 0
            and v > 0
            and h > 0
            and (h % 64) == 0
            and inter > 0
            and (inter % 64) == 0
            and hq > 0
            and hkv > 0
            and (hq % hkv) == 0
        )

    def can_load_mlx_model(self, model: Any, *, allow_unquantized: bool = False) -> bool:
        mtypes = _extract_config_model_types(model)
        if not any(m in self.model_types for m in mtypes):
            return False
        lm = getattr(model, "language_model", model)
        args = getattr(lm, "args", None)
        inner = getattr(lm, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if args is None or not isinstance(layers, (list, tuple)) or len(layers) == 0:
            return False
        if not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
            return False
        if bool(getattr(args, "attention_bias", False)) or bool(getattr(args, "mlp_bias", False)):
            return False
        if bool(getattr(args, "rope_traditional", False)):
            return False
        rc = getattr(args, "rope_scaling", None) or getattr(args, "rope_parameters", None) or {}
        if isinstance(rc, dict):
            rtype = str(rc.get("rope_type") or rc.get("type") or "default").lower()
            if rtype not in ("default", "linear", "llama3"):
                return False
        try:
            h = int(args.hidden_size)
            inter = int(args.intermediate_size)
            hq = int(args.num_attention_heads)
            hkv = int(getattr(args, "num_key_value_heads", None) or hq)
            d = int(getattr(args, "head_dim", None) or (h // hq))
            v = int(args.vocab_size)
            nl = int(args.num_hidden_layers)
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return False
        if (
            d not in (64, 128, 256, 512)
            or nl != len(layers)
            or v <= 0
            or h <= 0
            or (h % 64) != 0
            or inter <= 0
            or (inter % 64) != 0
            or hq <= 0
            or hkv <= 0
            or (hq % hkv) != 0
        ):
            return False

        ly0 = layers[0]
        attn = getattr(ly0, "self_attn", None)
        mlp = getattr(ly0, "mlp", None)
        if attn is None or mlp is None:
            return False
        if any(hasattr(mlp, a) for a in ("switch_mlp", "switch_glu", "experts", "gate")):
            return False
        if not (hasattr(ly0, "input_layernorm") and hasattr(ly0, "post_attention_layernorm")):
            return False
        if not (
            hasattr(attn, "o_proj")
            and (
                hasattr(attn, "qkv_proj")
                or all(hasattr(attn, p) for p in ("q_proj", "k_proj", "v_proj"))
            )
        ):
            return False
        if not (
            hasattr(mlp, "down_proj")
            and (
                hasattr(mlp, "gate_up_proj")
                or (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"))
            )
        ):
            return False
        projs = [attn.o_proj, mlp.down_proj]
        projs.extend(
            [attn.qkv_proj]
            if hasattr(attn, "qkv_proj")
            else [attn.q_proj, attn.k_proj, attn.v_proj]
        )
        projs.extend(
            [mlp.gate_up_proj]
            if hasattr(mlp, "gate_up_proj")
            else [mlp.gate_proj, mlp.up_proj]
        )
        if any(_has_linear_bias(p) for p in projs):
            return False
        if not allow_unquantized:
            return all(_is_affine_qlinear(p) for p in projs)
        return all(_is_affine_qlinear(p) or isinstance(p, nn.Linear) for p in projs)

    @staticmethod
    def _is_nope_layer(layer_idx: int, tcfg: dict[str, Any]) -> bool:
        nrl = tcfg.get("no_rope_layers")
        if isinstance(nrl, (list, tuple)) and layer_idx < len(nrl):
            return int(nrl[layer_idx]) == 0
        interval = tcfg.get("no_rope_layer_interval")
        if interval is not None and int(interval) > 0:
            return (layer_idx + 1) % int(interval) == 0
        return False

    def load_from_pretrained(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        *,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        quant_mode: int,
        head_mode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tokenizer: Any,
    ) -> NativeMetalQwen3Engine:
        tcfg = _resolve_text_config(cfg_dict)
        quant_cfg = cfg_dict.get("quantization") or {}
        pfx = _detect_weight_prefix(streamer)

        h = int(tcfg["hidden_size"])
        num_layers = int(tcfg["num_hidden_layers"])
        hq = int(tcfg["num_attention_heads"])
        hkv = int(tcfg.get("num_key_value_heads") or hq)
        head_dim = int(tcfg.get("head_dim") or (h // hq))
        inter = int(tcfg["intermediate_size"])
        vocab_size = int(tcfg["vocab_size"])
        tie_emb = bool(tcfg.get("tie_word_embeddings", True))
        if use_q4_embed is None:
            use_q4_embed = (
                tie_emb
                and (head_mode in (SG_HEAD_Q4_ARGMAX, SG_HEAD_Q8_ARGMAX, SG_HEAD_SCREEN_Q8))
                and (quant_mode == SG_QUANT_Q4_AFFINE)
            )

        rc = self._rope_cfg(tcfg)
        rope_theta = float(tcfg.get("rope_theta") or rc.get("rope_theta") or 10000.0)
        rtype = str(rc.get("rope_type") or rc.get("type") or "default").lower()
        rope_factor = float(rc.get("factor", 1.0)) if rtype == "linear" else 1.0
        custom_freq = (
            _compute_llama3_inv_freq(head_dim, head_dim, rope_theta, rc)
            if rtype == "llama3"
            else None
        )
        eos_id = _resolve_eos_token_id(tcfg, cfg_dict, tokenizer, default=2)

        raw_act = (
            activation_type
            if activation_type is not None
            else (tcfg.get("hidden_activation") or tcfg.get("hidden_act") or "swiglu")
        )
        act_id = _coerce_activation_type(raw_act)
        eff_sw = (
            sliding_window
            if sliding_window is not None
            else (
                tcfg.get("sliding_window")
                if tcfg.get("sliding_window") or tcfg.get("layer_types")
                else None
            )
        )
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=tcfg.get("layer_types"),
            use_sliding_window=bool(tcfg.get("use_sliding_window", False)),
            max_window_layers=tcfg.get("max_window_layers"),
        )

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            intermediate_size=inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-5)),
            rope_theta=rope_theta,
            quant_mode=quant_mode,
            head_mode=head_mode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        has_qk_norm = streamer.has_key(f"{pfx}.layers.0.self_attn.q_norm.weight")
        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_id)
        try:
            engine.set_model_extras(default_has_qk_norm=has_qk_norm)
            for i in range(num_layers):
                is_nope = self._is_nope_layer(i, tcfg)
                if is_nope or abs(rope_factor - 1.0) > 1e-6 or custom_freq is not None:
                    engine.set_layer_attn_config(
                        i,
                        head_dim=head_dim,
                        num_kv_heads=hkv,
                        rope_theta=rope_theta,
                        rotary_dim=0 if is_nope else head_dim,
                        rope_factor=rope_factor,
                        has_qk_norm=has_qk_norm,
                        custom_inv_freq=None if is_nope else custom_freq,
                    )

            engine._begin_load([True] * num_layers)
            for i in range(num_layers):
                p = f"{pfx}.layers.{i}"
                q_q4, q_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.self_attn.q_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                k_q4, k_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.self_attn.k_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                v_q4, v_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.self_attn.v_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb

                o_q4, o_sb = _stream_q4_tensor_smart(
                    streamer,
                    f"{p}.self_attn.o_proj",
                    qmode=quant_mode,
                    quant_cfg=quant_cfg,
                    expected_k=hq * head_dim,
                )
                g_q4, g_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.mlp.gate_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                u_q4, u_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.mlp.up_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                gu_q4 = np.ascontiguousarray(
                    np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                )
                gu_sb = np.ascontiguousarray(
                    np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                )
                del g_q4, g_sb, u_q4, u_sb
                d_q4, d_sb = _stream_q4_tensor_smart(
                    streamer, f"{p}.mlp.down_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=inter
                )

                ly_dict: dict[str, Any] = {
                    "input_norm": streamer.read_numpy_f16(f"{p}.input_layernorm.weight"),
                    "post_norm": streamer.read_numpy_f16(f"{p}.post_attention_layernorm.weight"),
                    "q_norm": (
                        streamer.read_numpy_f16(f"{p}.self_attn.q_norm.weight")
                        if has_qk_norm
                        else None
                    ),
                    "k_norm": (
                        streamer.read_numpy_f16(f"{p}.self_attn.k_norm.weight")
                        if has_qk_norm
                        else None
                    ),
                    "qkv_q4": qkv_q4,
                    "qkv_sb": qkv_sb,
                    "o_q4": o_q4,
                    "o_sb": o_sb,
                    "gate_up_q4": gu_q4,
                    "gate_up_sb": gu_sb,
                    "down_q4": d_q4,
                    "down_sb": d_sb,
                }
                engine._load_layer(i, ly_dict)
                del ly_dict, qkv_q4, qkv_sb, o_q4, o_sb, gu_q4, gu_sb, d_q4, d_sb
                mx.clear_cache()

            if head_mode == SG_HEAD_Q8_ARGMAX:
                head_prefix = f"{pfx}.embed_tokens"
                head_q8, head_sb = _stream_q8_affine_gs64_smart(
                    streamer, head_prefix, quant_cfg=quant_cfg, expected_k=h
                )
                final_norm_np = np.ascontiguousarray(
                    streamer.read_numpy_f32(f"{pfx}.norm.weight"), dtype=np.float16
                )
                engine._load_head_q8(
                    head_q8_u32=head_q8,
                    head_sb_f16=head_sb,
                    final_norm_f16=final_norm_np,
                )
                engine._end_load()
                del head_q8, head_sb, final_norm_np
            elif head_mode == SG_HEAD_SCREEN_Q8:
                from sg_infer.engine.screened_lm_head import (
                    Q8HeadWeights,
                    ScreenedHeadConfig,
                    load_or_build_screened_head_sidecar,
                    prepare_native_bp4_arrays,
                )

                head_prefix = f"{pfx}.embed_tokens"
                head_src: Path = model_dir
                if (
                    streamer.has_key(f"{head_prefix}.weight")
                    and streamer.has_key(f"{head_prefix}.scales")
                    and streamer.has_key(f"{head_prefix}.biases")
                ):
                    w_sf = streamer._index[f"{head_prefix}.weight"][0]
                    if (
                        streamer._index[f"{head_prefix}.scales"][0] == w_sf
                        and streamer._index[f"{head_prefix}.biases"][0] == w_sf
                    ):
                        head_src = Path(w_sf)
                q8_head = Q8HeadWeights.from_safetensors(
                    head_src,
                    key_prefix=head_prefix,
                    norm_key=f"{pfx}.norm.weight",
                )
                final_norm_f32 = streamer.read_numpy_f32(f"{pfx}.norm.weight")
                if q8_head.norm_weight_f32 is None:
                    q8_head.norm_weight_f32 = final_norm_f32
                sidecar_path = getattr(streamer, "_screen_q8_sidecar_path", None)
                cert_margin = float(getattr(streamer, "_screen_q8_certify_margin", 0.0))
                head_softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
                sidecar = load_or_build_screened_head_sidecar(
                    q8_head,
                    sidecar_path=sidecar_path,
                    model_dir=model_dir,
                    config=ScreenedHeadConfig(
                        screen_bits=4,
                        group_size=64,
                        num_blocks=8,
                        act_pca_rank=32,
                        softcap=head_softcap if head_softcap > 0.0 else None,
                    ),
                )
                bp4 = prepare_native_bp4_arrays(q8_head, sidecar)
                final_norm_np = np.ascontiguousarray(final_norm_f32, dtype=np.float16)
                engine._load_screened_q8_head(
                    head_qhi_u32=bp4["head_qhi_u32"],  # type: ignore[arg-type]
                    head_q8_sb_f16=bp4["head_q8_sb_f16"],  # type: ignore[arg-type]
                    head_qlo_u8=bp4["head_qlo_u8"],  # type: ignore[arg-type]
                    final_norm_f16=final_norm_np,
                    block_ids_u32=bp4["block_ids_u32"],  # type: ignore[arg-type]
                    err_bounds_f16=bp4["err_bounds_f16"],  # type: ignore[arg-type]
                    num_blocks=sidecar.num_channel_blocks,
                    act_pca_q_f32=bp4["act_pca_q_f32"],
                    act_pca_wq_f16=bp4["act_pca_wq_f16"],
                    certify_margin=cert_margin,
                    final_logit_softcap=head_softcap,
                )
                engine.screened_head_meta = {
                    "extra_ram_bytes": sidecar.extra_ram_bytes,
                    "screen_dram_bytes": sidecar.screen_dram_bytes,
                    "act_pca_rank": sidecar.act_pca_rank,
                    "num_blocks": sidecar.num_channel_blocks,
                    "fallback_reason": sidecar.fallback_reason,
                    "weight_sha256": sidecar.weight_sha256,
                }
                engine._end_load()
                del q8_head, sidecar, bp4, final_norm_np
            else:
                embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = _stream_head_and_embed(
                    streamer,
                    pfx=pfx,
                    tie_emb=tie_emb,
                    hidden_size=h,
                    qmode=quant_mode,
                    hmode=head_mode,
                    use_q4_embed=use_q4_embed,
                    quant_cfg=quant_cfg,
                )
                engine._load_head(
                    embed_f16=embed_f16_np,
                    head_q4=head_q4,
                    head_sb=head_sb,
                    head_err_f16=head_err_np,
                    final_norm_f16=final_norm_np,
                )
                engine._end_load()
                del embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np
            gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine

    def load_from_mlx_model(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        model: nn.Module,
        tokenizer: Any,
        *,
        quant_mode: str,
        head_mode: str,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        eos_token_id: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        release_mlx_weights: bool,
    ) -> NativeMetalQwen3Engine:
        lm = getattr(model, "language_model", model)
        args = lm.args
        qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        hmode = SG_HEAD_SCREEN_FP16 if head_mode == "screen_fp16" else SG_HEAD_Q4_ARGMAX

        h = int(args.hidden_size)
        num_layers = int(args.num_hidden_layers)
        hq = int(args.num_attention_heads)
        hkv = int(getattr(args, "num_key_value_heads", None) or hq)
        head_dim = int(getattr(args, "head_dim", None) or (h // hq))
        inter = int(args.intermediate_size)
        vocab_size = int(args.vocab_size)
        tie_emb = bool(getattr(args, "tie_word_embeddings", True))
        if use_q4_embed is None:
            is_q_emb = isinstance(
                lm.model.embed_tokens, nn.QuantizedEmbedding
            ) or _is_quantized_linear_like(lm.model.embed_tokens)
            use_q4_embed = (
                tie_emb
                and (qmode == SG_QUANT_Q4_AFFINE)
                and (is_q_emb or hmode == SG_HEAD_Q4_ARGMAX)
            )

        rc = getattr(args, "rope_scaling", None) or getattr(args, "rope_parameters", None) or {}
        if not isinstance(rc, dict):
            rc = {}
        rope_theta = float(getattr(args, "rope_theta", None) or rc.get("rope_theta") or 10000.0)
        rtype = str(rc.get("rope_type") or rc.get("type") or "default").lower()
        rope_factor = float(rc.get("factor", 1.0)) if rtype == "linear" else 1.0
        custom_freq = (
            _compute_llama3_inv_freq(head_dim, head_dim, rope_theta, rc)
            if rtype == "llama3"
            else None
        )

        raw_act = (
            activation_type
            if activation_type is not None
            else (
                getattr(args, "hidden_activation", None)
                or getattr(args, "hidden_act", "swiglu")
            )
        )
        act_id = _coerce_activation_type(raw_act)
        args_sw = getattr(args, "sliding_window", None)
        args_lt = getattr(args, "layer_types", None)
        eff_sw = sliding_window if sliding_window is not None else args_sw
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=args_lt,
            use_sliding_window=bool(getattr(args, "use_sliding_window", False)),
            max_window_layers=getattr(args, "max_window_layers", None),
        )

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            intermediate_size=inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=float(args.rms_norm_eps),
            rope_theta=rope_theta,
            quant_mode=qmode,
            head_mode=hmode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        has_qk_norm = hasattr(lm.model.layers[0].self_attn, "q_norm")
        tcfg_proxy = {
            "no_rope_layers": getattr(args, "no_rope_layers", None),
            "no_rope_layer_interval": getattr(args, "no_rope_layer_interval", None),
        }
        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_token_id)
        try:
            engine.set_model_extras(default_has_qk_norm=has_qk_norm)
            for i in range(num_layers):
                is_nope = self._is_nope_layer(i, tcfg_proxy) or (
                    getattr(lm.model.layers[i].self_attn, "rope", None) is None
                    and getattr(lm.model.layers[i].self_attn, "use_rope", True) is False
                )
                if is_nope or abs(rope_factor - 1.0) > 1e-6 or custom_freq is not None:
                    engine.set_layer_attn_config(
                        i,
                        head_dim=head_dim,
                        num_kv_heads=hkv,
                        rope_theta=rope_theta,
                        rotary_dim=0 if is_nope else head_dim,
                        rope_factor=rope_factor,
                        has_qk_norm=has_qk_norm,
                        custom_inv_freq=None if is_nope else custom_freq,
                    )

            engine._begin_load([True] * num_layers)
            for i, layer in enumerate(lm.model.layers):
                attn = layer.self_attn
                mlp = layer.mlp
                if hasattr(attn, "qkv_proj"):
                    qkv_q4, qkv_sb = _extract_qlinear_arrays(attn.qkv_proj, qmode)
                else:
                    q_q4, q_sb = _extract_qlinear_arrays(attn.q_proj, qmode)
                    k_q4, k_sb = _extract_qlinear_arrays(attn.k_proj, qmode)
                    v_q4, v_sb = _extract_qlinear_arrays(attn.v_proj, qmode)
                    qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                    qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                    del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb
                o_q4, o_sb = _extract_qlinear_arrays(attn.o_proj, qmode)

                if hasattr(mlp, "gate_up_proj"):
                    raw_q4, raw_sb = _extract_qlinear_arrays(mlp.gate_up_proj, qmode)
                    half_n = raw_q4.shape[0] // 2
                    g_q4, u_q4 = raw_q4[:half_n], raw_q4[half_n:]
                    g_sb, u_sb = raw_sb[:half_n], raw_sb[half_n:]
                    del raw_q4, raw_sb
                else:
                    g_q4, g_sb = _extract_qlinear_arrays(mlp.gate_proj, qmode)
                    u_q4, u_sb = _extract_qlinear_arrays(mlp.up_proj, qmode)
                gu_q4 = np.ascontiguousarray(
                    np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                )
                gu_sb = np.ascontiguousarray(
                    np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                )
                del g_q4, g_sb, u_q4, u_sb
                d_q4, d_sb = _extract_qlinear_arrays(mlp.down_proj, qmode)

                entry: dict[str, Any] = {
                    "input_norm": _as_c_f16(layer.input_layernorm.weight),
                    "post_norm": _as_c_f16(layer.post_attention_layernorm.weight),
                    "q_norm": _as_c_f16(attn.q_norm.weight) if has_qk_norm else None,
                    "k_norm": _as_c_f16(attn.k_norm.weight) if has_qk_norm else None,
                    "qkv_q4": qkv_q4,
                    "qkv_sb": qkv_sb,
                    "o_q4": o_q4,
                    "o_sb": o_sb,
                    "gate_up_q4": gu_q4,
                    "gate_up_sb": gu_sb,
                    "down_q4": d_q4,
                    "down_sb": d_sb,
                }
                engine._load_layer(i, entry)
                del entry, qkv_q4, qkv_sb, o_q4, o_sb, gu_q4, gu_sb, d_q4, d_sb
                if release_mlx_weights:
                    for attr in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm"):
                        if hasattr(layer, attr):
                            setattr(layer, attr, None)
                if (i & 3) == 3 or release_mlx_weights:
                    mx.clear_cache()

            embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = (
                _extract_head_and_embed_from_mlx(
                    lm, tie_emb=tie_emb, qmode=qmode, hmode=hmode, use_q4_embed=use_q4_embed
                )
            )
            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            if release_mlx_weights:
                lm.model.embed_tokens = None
                lm.model.norm = None
                if hasattr(lm, "lm_head"):
                    lm.lm_head = None
                gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine


class Qwen35NativeAdapter(NativeArchAdapter):
    """3:1 Hybrid Gated DeltaNet + Full Attention adapter for Qwen3.5 / Qwen3-Next.

    Handles:
      - Zero-KV-byte Gated DeltaNet recurrent layers (`Conv1d(k=4) + SRAM Delta-Rule + Gated RMSNorm`)
      - Full Attention layers with QK-RMSNorm, partial NeoX RoPE (`rotary_dim = 64`), and
        attention output sigmoid gate (`o_proj(att * sigmoid(gate))`)
      - Automatic unsanitized HF `(1 + w)` RMSNorm offset detection (`conv1d.weight` shape check)
      - Native Metal 4 `kivi_q4` support on `head_dim = 128 | 256` attention layers
      - Both dense SwiGLU (`Qwen3.5-2B`) and Sparse MoE (`Qwen3.5-MoE` / `Qwen3-Next`) MLPs.
    """

    model_types: tuple[str, ...] = (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    )

    @staticmethod
    def _split_q_and_gate_q4(
        q_full_q4: np.ndarray,
        q_full_sb: np.ndarray,
        *,
        num_heads: int,
        head_dim: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split interleaved `[Hq, 2, D, ...]` `q_proj` Q4 codes/sb into `(q, gate)` without dequantizing."""
        q_view = q_full_q4.reshape(num_heads, 2, head_dim, -1)
        sb_view = q_full_sb.reshape(num_heads, 2, head_dim, -1)
        q_q4 = np.ascontiguousarray(q_view[:, 0].reshape(num_heads * head_dim, -1))
        g_q4 = np.ascontiguousarray(q_view[:, 1].reshape(num_heads * head_dim, -1))
        q_sb = np.ascontiguousarray(sb_view[:, 0].reshape(num_heads * head_dim, -1))
        g_sb = np.ascontiguousarray(sb_view[:, 1].reshape(num_heads * head_dim, -1))
        return q_q4, q_sb, g_q4, g_sb

    @staticmethod
    def _layer_is_linear(layer_idx: int, tcfg: dict[str, Any]) -> bool:
        lt = tcfg.get("layer_types")
        if isinstance(lt, (list, tuple)) and layer_idx < len(lt):
            return "linear" in str(lt[layer_idx]).lower()
        interval = int(tcfg.get("full_attention_interval", 4))
        return (layer_idx + 1) % interval != 0

    def can_load_config(self, cfg_dict: dict[str, Any]) -> bool:
        mtypes = _extract_config_model_types(cfg_dict)
        if not any(m in self.model_types for m in mtypes):
            return False
        qcfg = cfg_dict.get("quantization_config") or {}
        if str(qcfg.get("quant_method", "")).lower() in ("fp8", "bitsandbytes", "gptq", "awq"):
            return False
        tcfg = _resolve_text_config(cfg_dict)
        if bool(tcfg.get("attention_bias", False)):
            return False
        try:
            h = int(tcfg["hidden_size"])
            nl = int(tcfg["num_hidden_layers"])
            hq = int(tcfg["num_attention_heads"])
            hkv = int(tcfg["num_key_value_heads"])
            d = int(tcfg.get("head_dim") or (h // hq))
            v = int(tcfg["vocab_size"])
            hk = int(tcfg["linear_num_key_heads"])
            hv = int(tcfg["linear_num_value_heads"])
            dk = int(tcfg["linear_key_head_dim"])
            dv = int(tcfg["linear_value_head_dim"])
            kc = int(tcfg.get("linear_conv_kernel_dim", 4))
            n_exp = int(tcfg.get("num_experts") or 0)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
        conv_dim = 2 * hk * dk + hv * dv
        val_dim = hv * dv
        if not (
            nl > 0
            and v > 0
            and h > 0
            and (h % 64) == 0
            and d in (64, 128, 256, 512)
            and hq > 0
            and hkv > 0
            and (hq % hkv) == 0
            and hk > 0
            and hv > 0
            and (hv % hk) == 0
            and dk in (64, 128)
            and dv in (64, 128)
            and 2 <= kc <= 8
            and (conv_dim % 64) == 0
            and (val_dim % 64) == 0
        ):
            return False
        if n_exp > 0:
            top_k = int(tcfg.get("num_experts_per_tok") or 0)
            moe_i = int(tcfg.get("moe_intermediate_size") or 0)
            if not (1 <= n_exp <= 256 and 1 <= top_k <= min(16, n_exp) and moe_i > 0 and (moe_i % 64) == 0):
                return False
            sh_i = int(tcfg.get("shared_expert_intermediate_size") or 0)
            if sh_i > 0 and (sh_i % 64) != 0:
                return False
        else:
            inter = int(tcfg.get("intermediate_size") or 0)
            if inter <= 0 or (inter % 64) != 0:
                return False
        return True

    def can_load_mlx_model(self, model: Any, *, allow_unquantized: bool = False) -> bool:
        mtypes = _extract_config_model_types(model)
        if not any(m in self.model_types for m in mtypes):
            return False
        lm = getattr(model, "language_model", model)
        args = getattr(lm, "args", None)
        inner = getattr(lm, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if args is None or not isinstance(layers, (list, tuple)) or len(layers) == 0:
            return False
        if not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
            return False
        if bool(getattr(args, "attention_bias", False)):
            return False
        try:
            h = int(args.hidden_size)
            nl = int(args.num_hidden_layers)
            hq = int(args.num_attention_heads)
            hkv = int(args.num_key_value_heads)
            d = int(getattr(args, "head_dim", None) or (h // hq))
            v = int(args.vocab_size)
            hk = int(args.linear_num_key_heads)
            hv = int(args.linear_num_value_heads)
            dk = int(args.linear_key_head_dim)
            dv = int(args.linear_value_head_dim)
            kc = int(getattr(args, "linear_conv_kernel_dim", 4))
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return False
        conv_dim = 2 * hk * dk + hv * dv
        val_dim = hv * dv
        if not (
            nl == len(layers)
            and v > 0
            and h > 0
            and (h % 64) == 0
            and d in (64, 128, 256, 512)
            and hq > 0
            and hkv > 0
            and (hq % hkv) == 0
            and hk > 0
            and hv > 0
            and (hv % hk) == 0
            and dk in (64, 128)
            and dv in (64, 128)
            and 2 <= kc <= 8
            and (conv_dim % 64) == 0
            and (val_dim % 64) == 0
        ):
            return False

        def _proj_ok(p: Any) -> bool:
            if _has_linear_bias(p):
                return False
            if allow_unquantized:
                return _is_affine_qlinear(p) or isinstance(p, nn.Linear)
            return _is_affine_qlinear(p)

        for ly in layers:
            if getattr(ly, "is_linear", False):
                la = getattr(ly, "linear_attn", None)
                if la is None or not hasattr(la, "in_proj_qkv") or not hasattr(la, "in_proj_z"):
                    return False
                if not all(_proj_ok(p) for p in (la.in_proj_qkv, la.in_proj_z, la.out_proj)):
                    return False
            else:
                sa = getattr(ly, "self_attn", None)
                if sa is None or not hasattr(sa, "q_norm") or not hasattr(sa, "k_norm"):
                    return False
                if not all(_proj_ok(p) for p in (sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj)):
                    return False
            if is_native_metal_moe_layer_supported(ly):
                continue
            mlp = getattr(ly, "mlp", None)
            if mlp is None or not all(
                hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")
            ):
                return False
            if not all(_proj_ok(p) for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)):
                return False
        return True

    def load_from_pretrained(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        *,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        quant_mode: int,
        head_mode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tokenizer: Any,
    ) -> NativeMetalQwen3Engine:
        tcfg = _resolve_text_config(cfg_dict)
        quant_cfg = cfg_dict.get("quantization") or {}
        pfx = _detect_weight_prefix(streamer)

        h = int(tcfg["hidden_size"])
        num_layers = int(tcfg["num_hidden_layers"])
        hq = int(tcfg["num_attention_heads"])
        hkv = int(tcfg["num_key_value_heads"])
        head_dim = int(tcfg.get("head_dim") or (h // hq))
        vocab_size = int(tcfg["vocab_size"])
        tie_emb = bool(tcfg.get("tie_word_embeddings", True))
        if use_q4_embed is None:
            use_q4_embed = (
                tie_emb
                and (head_mode in (SG_HEAD_Q4_ARGMAX, SG_HEAD_Q8_ARGMAX, SG_HEAD_SCREEN_Q8))
                and (quant_mode == SG_QUANT_Q4_AFFINE)
            )

        hk = int(tcfg["linear_num_key_heads"])
        hv = int(tcfg["linear_num_value_heads"])
        dk = int(tcfg["linear_key_head_dim"])
        dv = int(tcfg["linear_value_head_dim"])
        kc = int(tcfg.get("linear_conv_kernel_dim", 4))
        val_dim = hv * dv
        rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))

        rope_params = tcfg.get("rope_parameters") or tcfg.get("rope_scaling") or {}
        rope_theta = float(
            rope_params.get("rope_theta") or tcfg.get("rope_theta") or 10000000.0
        )
        prf = float(
            rope_params.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25))
        )
        rotary_dim = max(2, int(round(head_dim * prf)))
        eos_id = _resolve_eos_token_id(tcfg, cfg_dict, tokenizer, default=248044)

        is_linear_flags = [self._layer_is_linear(i, tcfg) for i in range(num_layers)]
        # Detect unsanitized HF Qwen3.5 checkpoint: conv1d.weight has shape [conv_dim, 1, Kc]
        # -> RMSNorm weights store (w - 1.0) so we must add +1.0 to input/post/q/k/final norms!
        norm_plus_one = False
        first_lin = next((i for i, fl in enumerate(is_linear_flags) if fl), -1)
        if first_lin >= 0:
            cw_key = f"{pfx}.layers.{first_lin}.linear_attn.conv1d.weight"
            if streamer.has_key(cw_key):
                _, cw_shape = streamer.tensor_meta(cw_key)
                norm_plus_one = int(cw_shape[-1]) != 1

        # Detect Qwen3.5 attention output gate from q_proj shape on first full-attention layer
        first_fa = next((i for i, fl in enumerate(is_linear_flags) if not fl), -1)
        has_q_gate = bool(tcfg.get("attn_output_gate", True))
        if first_fa >= 0:
            qp_key = f"{pfx}.layers.{first_fa}.self_attn.q_proj.weight"
            if streamer.has_key(qp_key):
                _, qp_shape = streamer.tensor_meta(qp_key)
                has_q_gate = int(qp_shape[0]) == 2 * hq * head_dim

        n_exp = int(tcfg.get("num_experts") or 0)
        dense_inter = 0 if n_exp > 0 else int(tcfg["intermediate_size"])
        raw_act = (
            activation_type
            if activation_type is not None
            else (tcfg.get("hidden_activation") or tcfg.get("hidden_act") or "swiglu")
        )
        act_id = _coerce_activation_type(raw_act)
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
        )

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            intermediate_size=dense_inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=rms_eps,
            rope_theta=rope_theta,
            quant_mode=quant_mode,
            head_mode=head_mode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        def _read_norm(key: str) -> np.ndarray:
            arr = streamer.read_numpy_f32(key)
            if norm_plus_one:
                arr = arr + 1.0
            return np.ascontiguousarray(arr, dtype=np.float16)

        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_id)
        try:
            engine.set_model_extras(
                default_has_qk_norm=True,
                default_rotary_dim=rotary_dim,
                default_has_q_gate=has_q_gate,
            )

            # Attach DeltaNet layers BEFORE begin_load so KV cache allocates 0 bytes for them
            # and begin_load skips QKV/O weight buffers on all DeltaNet layers!
            for i in range(num_layers):
                if not is_linear_flags[i]:
                    continue
                la_p = f"{pfx}.layers.{i}.linear_attn"
                qkv_q4, qkv_sb = _stream_q4_tensor_smart(
                    streamer, f"{la_p}.in_proj_qkv", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                z_q4, z_sb = _stream_q4_tensor_smart(
                    streamer, f"{la_p}.in_proj_z", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                )
                out_q4, out_sb = _stream_q4_tensor_smart(
                    streamer, f"{la_p}.out_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=val_dim
                )
                a_w = _as_c_f16(
                    _stream_f16_tensor_smart(
                        streamer, f"{la_p}.in_proj_a", quant_cfg=quant_cfg, expected_k=h
                    )
                )
                b_w = _as_c_f16(
                    _stream_f16_tensor_smart(
                        streamer, f"{la_p}.in_proj_b", quant_cfg=quant_cfg, expected_k=h
                    )
                )
                ab_w = np.ascontiguousarray(np.concatenate([a_w, b_w], axis=0), dtype=np.float16)
                a_log = streamer.read_numpy_f32(f"{la_p}.A_log").reshape(-1)
                dt_bias = streamer.read_numpy_f32(f"{la_p}.dt_bias").reshape(-1)
                conv_w = streamer.read_numpy_f16(f"{la_p}.conv1d.weight").reshape(-1, kc)
                # NOTE: linear_attn.norm.weight is RMSNormGated — NEVER gets +1.0!
                norm_w = streamer.read_numpy_f16(f"{la_p}.norm.weight").reshape(-1)

                engine.set_deltanet_layer_weights(
                    i,
                    num_k_heads=hk,
                    num_v_heads=hv,
                    head_k_dim=dk,
                    head_v_dim=dv,
                    conv_kernel_size=kc,
                    norm_eps=rms_eps,
                    qkv_q4=qkv_q4,
                    qkv_sb=qkv_sb,
                    z_q4=z_q4,
                    z_sb=z_sb,
                    out_q4=out_q4,
                    out_sb=out_sb,
                    ab_w=ab_w,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    conv_w=conv_w,
                    norm_w=norm_w,
                )
                del qkv_q4, qkv_sb, z_q4, z_sb, out_q4, out_sb, a_w, b_w, ab_w
                del a_log, dt_bias, conv_w, norm_w
                mx.clear_cache()

            has_dense = [n_exp == 0] * num_layers
            engine._begin_load(has_dense)

            for i in range(num_layers):
                p = f"{pfx}.layers.{i}"
                entry: dict[str, Any] = {
                    "input_norm": _read_norm(f"{p}.input_layernorm.weight"),
                    "post_norm": _read_norm(f"{p}.post_attention_layernorm.weight"),
                    "q_norm": None,
                    "k_norm": None,
                    "qkv_q4": None,
                    "qkv_sb": None,
                    "o_q4": None,
                    "o_sb": None,
                    "gate_up_q4": None,
                    "gate_up_sb": None,
                    "down_q4": None,
                    "down_sb": None,
                }
                if not is_linear_flags[i]:
                    q_raw_q4, q_raw_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.self_attn.q_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=h,
                    )
                    k_q4, k_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.self_attn.k_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=h,
                    )
                    v_q4, v_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.self_attn.v_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=h,
                    )
                    if has_q_gate:
                        q_q4, q_sb, gate_q4, gate_sb = self._split_q_and_gate_q4(
                            q_raw_q4, q_raw_sb, num_heads=hq, head_dim=head_dim
                        )
                        qkv_q4 = np.ascontiguousarray(
                            np.concatenate([q_q4, k_q4, v_q4, gate_q4], axis=0)
                        )
                        qkv_sb = np.ascontiguousarray(
                            np.concatenate([q_sb, k_sb, v_sb, gate_sb], axis=0)
                        )
                        del q_q4, q_sb, gate_q4, gate_sb
                    else:
                        qkv_q4 = np.ascontiguousarray(
                            np.concatenate([q_raw_q4, k_q4, v_q4], axis=0)
                        )
                        qkv_sb = np.ascontiguousarray(
                            np.concatenate([q_raw_sb, k_sb, v_sb], axis=0)
                        )
                    del q_raw_q4, q_raw_sb, k_q4, k_sb, v_q4, v_sb

                    o_q4, o_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.self_attn.o_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=hq * head_dim,
                    )
                    entry["q_norm"] = _read_norm(f"{p}.self_attn.q_norm.weight")
                    entry["k_norm"] = _read_norm(f"{p}.self_attn.k_norm.weight")
                    entry["qkv_q4"] = qkv_q4
                    entry["qkv_sb"] = qkv_sb
                    entry["o_q4"] = o_q4
                    entry["o_sb"] = o_sb

                if n_exp == 0:
                    g_q4, g_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.mlp.gate_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=h,
                    )
                    u_q4, u_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.mlp.up_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=h,
                    )
                    entry["gate_up_q4"] = np.ascontiguousarray(
                        np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                    )
                    entry["gate_up_sb"] = np.ascontiguousarray(
                        np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                    )
                    del g_q4, g_sb, u_q4, u_sb
                    d_q4, d_sb = _stream_q4_tensor_smart(
                        streamer,
                        f"{p}.mlp.down_proj",
                        qmode=quant_mode,
                        quant_cfg=quant_cfg,
                        expected_k=dense_inter,
                    )
                    entry["down_q4"] = d_q4
                    entry["down_sb"] = d_sb

                engine._load_layer(i, entry)
                del entry
                mx.clear_cache()

            embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = _stream_head_and_embed(
                streamer,
                pfx=pfx,
                tie_emb=tie_emb,
                hidden_size=h,
                qmode=quant_mode,
                hmode=head_mode,
                use_q4_embed=use_q4_embed,
                quant_cfg=quant_cfg,
                norm_plus_one=norm_plus_one,
            )
            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            del embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np
            gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine

    def load_from_mlx_model(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        model: nn.Module,
        tokenizer: Any,
        *,
        quant_mode: str,
        head_mode: str,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        eos_token_id: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        release_mlx_weights: bool,
    ) -> NativeMetalQwen3Engine:
        lm = getattr(model, "language_model", model)
        args = lm.args
        qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        hmode = SG_HEAD_SCREEN_FP16 if head_mode == "screen_fp16" else SG_HEAD_Q4_ARGMAX

        h = int(args.hidden_size)
        num_layers = int(args.num_hidden_layers)
        hq = int(args.num_attention_heads)
        hkv = int(args.num_key_value_heads)
        head_dim = int(getattr(args, "head_dim", None) or (h // hq))
        vocab_size = int(args.vocab_size)
        tie_emb = bool(getattr(args, "tie_word_embeddings", True))
        if use_q4_embed is None:
            is_q_emb = isinstance(
                lm.model.embed_tokens, nn.QuantizedEmbedding
            ) or _is_quantized_linear_like(lm.model.embed_tokens)
            use_q4_embed = (
                tie_emb
                and (qmode == SG_QUANT_Q4_AFFINE)
                and (is_q_emb or hmode == SG_HEAD_Q4_ARGMAX)
            )

        hk = int(args.linear_num_key_heads)
        hv = int(args.linear_num_value_heads)
        dk = int(args.linear_key_head_dim)
        dv = int(args.linear_value_head_dim)
        kc = int(getattr(args, "linear_conv_kernel_dim", 4))
        rms_eps = float(args.rms_norm_eps)

        rope_theta = float(getattr(args, "rope_theta", 10000000.0))
        prf = float(getattr(args, "partial_rotary_factor", 0.25))
        rotary_dim = max(2, int(round(head_dim * prf)))

        moe_indices = {
            i for i, ly in enumerate(lm.model.layers) if is_native_metal_moe_layer_supported(ly)
        }
        has_any_dense = len(moe_indices) < num_layers
        dense_inter = int(getattr(args, "intermediate_size", 0)) if has_any_dense else 0

        first_fa = next(
            (i for i, ly in enumerate(lm.model.layers) if not getattr(ly, "is_linear", False)), -1
        )
        has_q_gate = True
        if first_fa >= 0:
            qp = lm.model.layers[first_fa].self_attn.q_proj
            has_q_gate = int(qp.weight.shape[0]) == 2 * hq * head_dim

        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=sliding_window,
            layer_window_sizes=layer_window_sizes,
        )
        act_id = _coerce_activation_type(activation_type, default=SG_ACT_SWIGLU)

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            intermediate_size=dense_inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=rms_eps,
            rope_theta=rope_theta,
            quant_mode=qmode,
            head_mode=hmode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_token_id)
        try:
            engine.set_model_extras(
                default_has_qk_norm=True,
                default_rotary_dim=rotary_dim,
                default_has_q_gate=has_q_gate,
            )

            for i, layer in enumerate(lm.model.layers):
                if not getattr(layer, "is_linear", False):
                    continue
                la = layer.linear_attn
                a_np, _ = _extract_router_weight_f16(la.in_proj_a)
                b_np, _ = _extract_router_weight_f16(la.in_proj_b)
                ab_np = np.ascontiguousarray(np.concatenate([a_np, b_np], axis=0), dtype=np.float16)
                engine.set_deltanet_layer_weights(
                    i,
                    num_k_heads=hk,
                    num_v_heads=hv,
                    head_k_dim=dk,
                    head_v_dim=dv,
                    conv_kernel_size=kc,
                    norm_eps=rms_eps,
                    qkv_proj=la.in_proj_qkv,
                    z_proj=la.in_proj_z,
                    out_proj=la.out_proj,
                    ab_w=ab_np,
                    a_log=la.A_log,
                    dt_bias=la.dt_bias,
                    conv_w=la.conv1d.weight,
                    norm_w=la.norm.weight,
                )

            engine._begin_load([i not in moe_indices for i in range(num_layers)])
            for i, layer in enumerate(lm.model.layers):
                entry: dict[str, Any] = {
                    "input_norm": _as_c_f16(layer.input_layernorm.weight),
                    "post_norm": _as_c_f16(layer.post_attention_layernorm.weight),
                    "q_norm": None,
                    "k_norm": None,
                    "qkv_q4": None,
                    "qkv_sb": None,
                    "o_q4": None,
                    "o_sb": None,
                    "gate_up_q4": None,
                    "gate_up_sb": None,
                    "down_q4": None,
                    "down_sb": None,
                }
                if not getattr(layer, "is_linear", False):
                    attn = layer.self_attn
                    q_raw_q4, q_raw_sb = _extract_qlinear_arrays(attn.q_proj, qmode)
                    k_q4, k_sb = _extract_qlinear_arrays(attn.k_proj, qmode)
                    v_q4, v_sb = _extract_qlinear_arrays(attn.v_proj, qmode)
                    if has_q_gate:
                        q_q4, q_sb, gate_q4, gate_sb = self._split_q_and_gate_q4(
                            q_raw_q4, q_raw_sb, num_heads=hq, head_dim=head_dim
                        )
                        qkv_q4 = np.ascontiguousarray(
                            np.concatenate([q_q4, k_q4, v_q4, gate_q4], axis=0)
                        )
                        qkv_sb = np.ascontiguousarray(
                            np.concatenate([q_sb, k_sb, v_sb, gate_sb], axis=0)
                        )
                    else:
                        qkv_q4 = np.ascontiguousarray(
                            np.concatenate([q_raw_q4, k_q4, v_q4], axis=0)
                        )
                        qkv_sb = np.ascontiguousarray(
                            np.concatenate([q_raw_sb, k_sb, v_sb], axis=0)
                        )
                    o_q4, o_sb = _extract_qlinear_arrays(attn.o_proj, qmode)
                    entry["q_norm"] = _as_c_f16(attn.q_norm.weight)
                    entry["k_norm"] = _as_c_f16(attn.k_norm.weight)
                    entry["qkv_q4"] = qkv_q4
                    entry["qkv_sb"] = qkv_sb
                    entry["o_q4"] = o_q4
                    entry["o_sb"] = o_sb

                if i not in moe_indices:
                    mlp = layer.mlp
                    g_q4, g_sb = _extract_qlinear_arrays(mlp.gate_proj, qmode)
                    u_q4, u_sb = _extract_qlinear_arrays(mlp.up_proj, qmode)
                    d_q4, d_sb = _extract_qlinear_arrays(mlp.down_proj, qmode)
                    entry["gate_up_q4"] = np.ascontiguousarray(
                        np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                    )
                    entry["gate_up_sb"] = np.ascontiguousarray(
                        np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                    )
                    entry["down_q4"] = d_q4
                    entry["down_sb"] = d_sb

                engine._load_layer(i, entry)
                del entry
                if i in moe_indices:
                    engine.set_moe_layer_from_mlx(i, layer, zero_copy=not release_mlx_weights)
                if release_mlx_weights:
                    for attr in (
                        "linear_attn",
                        "self_attn",
                        "mlp",
                        "input_layernorm",
                        "post_attention_layernorm",
                    ):
                        if hasattr(layer, attr):
                            setattr(layer, attr, None)
                if (i & 3) == 3 or release_mlx_weights:
                    mx.clear_cache()

            embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = (
                _extract_head_and_embed_from_mlx(
                    lm, tie_emb=tie_emb, qmode=qmode, hmode=hmode, use_q4_embed=use_q4_embed
                )
            )
            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            if release_mlx_weights:
                lm.model.embed_tokens = None
                lm.model.norm = None
                if hasattr(lm, "lm_head"):
                    lm.lm_head = None
                gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine


class Gemma4NativeAdapter(NativeArchAdapter):
    """Native Metal 4 adapter for Gemma-4 (`gemma4`, `gemma4_text`), including 26B-A4B Sparse MoE.

    Exact math parity with `mlx_lm.models.gemma4_text`:
      - `sqrt(H)` embedding scaling + `final_logit_softcapping`
      - 5:1 Sliding (`D=256, Hkv=8, W=1024`) / Global (`D=512, Hkv=2, k_eq_v=True`) attention
      - `ProportionalRoPE` on global layers, `QK-RMSNorm`, `V-RMSNormNoScale`, `attn_scale = 1.0`
      - 4-norm (dense) and 6-norm (parallel dense GeGLU + 128E top-8 Sparse MoE GeGLU) residual
        blocks with router pre-RMSNorm (`scale * H^-0.5`), post-topk softmax, `per_expert_scale`
      - Optional shared KV layers (`0` KV bytes) and per-layer `layer_scalar`
      - Low-VRAM single-layer streaming directly from safetensors (`<= 15.5 GB` on 26B-A4B!).
    """

    model_types: tuple[str, ...] = ("gemma4", "gemma4_text")
    supports_screen_q8: bool = True

    @staticmethod
    def _resolve_layer_types(tcfg: dict[str, Any]) -> list[str]:
        nl = int(tcfg["num_hidden_layers"])
        lt = tcfg.get("layer_types")
        if isinstance(lt, (list, tuple)) and len(lt) >= nl:
            return [str(x) for x in lt[:nl]]
        pat_len = int(tcfg.get("sliding_window_pattern", 5))
        pattern = ["sliding_attention"] * max(0, pat_len - 1) + ["full_attention"]
        return (pattern * (nl // len(pattern) + 1))[:nl]

    @staticmethod
    def _resolve_shared_kv_map(layer_types: list[str], num_kv_shared_layers: int) -> list[int]:
        nl = len(layer_types)
        shared = [-1] * nl
        if num_kv_shared_layers <= 0:
            return shared
        first_shared = nl - num_kv_shared_layers
        last_by_type: dict[str, int] = {}
        for i in range(first_shared):
            last_by_type[layer_types[i]] = i
        for j in range(first_shared, nl):
            shared[j] = last_by_type[layer_types[j]]
        return shared

    @staticmethod
    def _layer_rope_spec(
        layer_type: str,
        head_dim: int,
        tcfg: dict[str, Any],
    ) -> tuple[float, int, bool, float]:
        rp_all = tcfg.get("rope_parameters") or {}
        if isinstance(rp_all.get(layer_type), dict):
            rp = rp_all[layer_type]
        else:
            rp = {}
        default_theta = 1000000.0 if layer_type == "full_attention" else 10000.0
        default_prf = (
            float(tcfg.get("global_partial_rotary_factor", 0.25))
            if layer_type == "full_attention"
            else float(tcfg.get("partial_rotary_factor", 1.0))
        )
        default_rtype = "proportional" if layer_type == "full_attention" else "default"
        theta = float(rp.get("rope_theta", default_theta))
        prf = float(rp.get("partial_rotary_factor", default_prf))
        rtype = str(rp.get("rope_type") or rp.get("type") or default_rtype).lower()
        factor = float(rp.get("factor", 1.0))
        rot_dim = max(2, int(round(head_dim * prf)))
        return theta, rot_dim, (rtype == "proportional"), factor

    def can_load_config(self, cfg_dict: dict[str, Any]) -> bool:
        mtypes = _extract_config_model_types(cfg_dict)
        if not any(m in self.model_types for m in mtypes):
            return False
        qcfg = cfg_dict.get("quantization_config") or {}
        if str(qcfg.get("quant_method", "")).lower() in ("fp8", "bitsandbytes", "gptq", "awq"):
            return False
        tcfg = _resolve_text_config(cfg_dict)
        if bool(tcfg.get("attention_bias", False)) or bool(tcfg.get("rope_traditional", False)):
            return False
        # Dynamic PLE projection (2B/4B) is not yet executed in C++ -> honest False
        if int(tcfg.get("hidden_size_per_layer_input") or 0) > 0:
            return False
        n_shared = int(tcfg.get("num_kv_shared_layers") or 0)
        if bool(tcfg.get("use_double_wide_mlp", False)) and n_shared > 0:
            return False
        try:
            h = int(tcfg["hidden_size"])
            nl = int(tcfg["num_hidden_layers"])
            inter = int(tcfg["intermediate_size"])
            hq = int(tcfg["num_attention_heads"])
            hkv = int(tcfg["num_key_value_heads"])
            d = int(tcfg.get("head_dim", 256))
            gd = int(tcfg.get("global_head_dim") or d)
            ghkv = int(tcfg.get("num_global_key_value_heads") or hkv)
            v = int(tcfg["vocab_size"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (
            nl > 0
            and v > 0
            and h > 0
            and (h % 64) == 0
            and inter > 0
            and (inter % 64) == 0
            and d in (64, 128, 256, 512)
            and gd in (64, 128, 256, 512)
            and hq > 0
            and hkv > 0
            and (hq % hkv) == 0
            and ghkv > 0
            and (hq % ghkv) == 0
        ):
            return False
        if bool(tcfg.get("enable_moe_block", False)):
            n_exp = int(tcfg.get("num_experts") or 0)
            top_k = int(tcfg.get("top_k_experts") or 0)
            i_moe = int(tcfg.get("moe_intermediate_size") or 0)
            if not (
                1 <= n_exp <= 256
                and 1 <= top_k <= min(16, n_exp)
                and i_moe > 0
                and (i_moe % 64) == 0
            ):
                return False
        return True

    def can_load_mlx_model(self, model: Any, *, allow_unquantized: bool = False) -> bool:
        mtypes = _extract_config_model_types(model)
        if not any(m in self.model_types for m in mtypes):
            return False
        lm = getattr(model, "language_model", model)
        args = getattr(lm, "args", None)
        inner = getattr(lm, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if args is None or not isinstance(layers, (list, tuple)) or len(layers) == 0:
            return False
        if not hasattr(inner, "embed_tokens") or not hasattr(inner, "norm"):
            return False
        cfg_proxy = {
            "model_type": "gemma4_text",
            "hidden_size": getattr(args, "hidden_size", 0),
            "num_hidden_layers": getattr(args, "num_hidden_layers", 0),
            "intermediate_size": getattr(args, "intermediate_size", 0),
            "num_attention_heads": getattr(args, "num_attention_heads", 0),
            "num_key_value_heads": getattr(args, "num_key_value_heads", 0),
            "num_global_key_value_heads": getattr(args, "num_global_key_value_heads", None),
            "head_dim": getattr(args, "head_dim", 256),
            "global_head_dim": getattr(args, "global_head_dim", None),
            "vocab_size": getattr(args, "vocab_size", 0),
            "enable_moe_block": getattr(args, "enable_moe_block", False),
            "num_experts": getattr(args, "num_experts", None),
            "top_k_experts": getattr(args, "top_k_experts", None),
            "moe_intermediate_size": getattr(args, "moe_intermediate_size", None),
            "hidden_size_per_layer_input": getattr(args, "hidden_size_per_layer_input", 0),
            "use_double_wide_mlp": getattr(args, "use_double_wide_mlp", False),
            "num_kv_shared_layers": getattr(args, "num_kv_shared_layers", 0),
            "rope_traditional": getattr(args, "rope_traditional", False),
        }
        if not self.can_load_config(cfg_proxy) or len(layers) != int(args.num_hidden_layers):
            return False

        def _proj_ok(p: Any) -> bool:
            if _has_linear_bias(p):
                return False
            if allow_unquantized:
                return _is_affine_qlinear(p) or isinstance(p, nn.Linear)
            return _is_affine_qlinear(p)

        for ly in layers:
            sa = getattr(ly, "self_attn", None)
            mlp = getattr(ly, "mlp", None)
            if sa is None or mlp is None:
                return False
            req_norms = (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            )
            if not all(hasattr(ly, rn) for rn in req_norms):
                return False
            sa_projs = [sa.q_proj, sa.o_proj]
            if getattr(sa, "has_kv", True):
                sa_projs.append(sa.k_proj)
                if not getattr(sa, "use_k_eq_v", False):
                    sa_projs.append(sa.v_proj)
            if not all(_proj_ok(p) for p in sa_projs):
                return False
            if not all(_proj_ok(p) for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)):
                return False
            if getattr(ly, "enable_moe", False):
                if not is_native_metal_moe_layer_supported(ly):
                    return False
        return True

    def load_from_pretrained(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        *,
        model_dir: Path,
        cfg_dict: dict[str, Any],
        streamer: _SafetensorsStreamer,
        quant_mode: int,
        head_mode: int,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        tokenizer: Any,
    ) -> NativeMetalQwen3Engine:
        tcfg = _resolve_text_config(cfg_dict)
        quant_cfg = cfg_dict.get("quantization") or {}
        pfx = _detect_weight_prefix(streamer)

        h = int(tcfg["hidden_size"])
        num_layers = int(tcfg["num_hidden_layers"])
        inter = int(tcfg["intermediate_size"])
        hq = int(tcfg["num_attention_heads"])
        hkv_slide = int(tcfg["num_key_value_heads"])
        d_slide = int(tcfg.get("head_dim", 256))
        d_global = int(tcfg.get("global_head_dim") or d_slide)
        k_eq_v_global = bool(tcfg.get("attention_k_eq_v", False))
        hkv_global = (
            int(tcfg["num_global_key_value_heads"])
            if (k_eq_v_global and tcfg.get("num_global_key_value_heads") is not None)
            else hkv_slide
        )
        vocab_size = int(tcfg["vocab_size"])
        rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
        softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
        tie_emb = bool(tcfg.get("tie_word_embeddings", True))
        if use_q4_embed is None:
            use_q4_embed = (
                tie_emb
                and (head_mode in (SG_HEAD_Q4_ARGMAX, SG_HEAD_Q8_ARGMAX, SG_HEAD_SCREEN_Q8))
                and (quant_mode == SG_QUANT_Q4_AFFINE)
            )
        enable_moe = bool(tcfg.get("enable_moe_block", False))
        n_shared = int(tcfg.get("num_kv_shared_layers") or 0)
        layer_types = self._resolve_layer_types(tcfg)
        shared_map = self._resolve_shared_kv_map(layer_types, n_shared)
        eos_id = _resolve_eos_token_id(tcfg, cfg_dict, tokenizer, default=1)

        eff_sw = sliding_window if sliding_window is not None else tcfg.get("sliding_window", 1024)
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=layer_types,
        )
        act_id = _coerce_activation_type(
            activation_type
            if activation_type is not None
            else (tcfg.get("hidden_activation") or "geglu"),
            default=SG_ACT_GEGLU,
        )

        # Pick default rope_theta from sliding layer spec
        def_theta, _, _, _ = self._layer_rope_spec("sliding_attention", d_slide, tcfg)

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv_slide,
            head_dim=d_slide,
            intermediate_size=inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=rms_eps,
            rope_theta=def_theta,
            quant_mode=quant_mode,
            head_mode=head_mode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_id)
        try:
            engine.set_model_extras(
                embed_scale=math.sqrt(float(h)),
                final_logit_softcap=softcap,
                default_has_qk_norm=True,
                default_attn_scale=1.0,
            )

            # Configure per-layer attention geometry, hooks, and 4/6-norm residual blocks BEFORE begin_load!
            layer_geom: list[tuple[int, int, bool, int]] = []
            for i in range(num_layers):
                lt = layer_types[i]
                is_full = lt == "full_attention"
                d_l = d_global if is_full else d_slide
                hkv_l = hkv_global if is_full else hkv_slide
                kev_l = k_eq_v_global if is_full else False
                sh_src = shared_map[i]
                layer_geom.append((d_l, hkv_l, kev_l, sh_src))

                theta_l, rot_dim_l, prop_l, factor_l = self._layer_rope_spec(lt, d_l, tcfg)
                engine.set_layer_attn_config(
                    i,
                    head_dim=d_l,
                    num_kv_heads=hkv_l,
                    rope_theta=theta_l,
                    rotary_dim=rot_dim_l,
                    rope_proportional=prop_l,
                    rope_factor=factor_l,
                    attn_scale=1.0,
                    has_qk_norm=True,
                    has_v_norm=True,
                    k_eq_v=kev_l,
                    has_q_gate=False,
                )

                p = f"{pfx}.layers.{i}"
                sc_val = 1.0
                if streamer.has_key(f"{p}.layer_scalar"):
                    sc_val = float(streamer.read_numpy_f32(f"{p}.layer_scalar").reshape(-1)[0])
                if abs(sc_val - 1.0) > 1e-7 or sh_src >= 0:
                    engine.set_gemma4_layer_hooks(
                        i,
                        layer_scalar=sc_val,
                        shared_kv_from_layer=sh_src,
                        q_only_proj=(sh_src >= 0),
                    )

                engine.set_gemma4_layer_norms(
                    i,
                    post_attn_norm=streamer.read_numpy_f16(f"{p}.post_attention_layernorm.weight"),
                    pre_ff_norm_2=(
                        streamer.read_numpy_f16(f"{p}.pre_feedforward_layernorm_2.weight")
                        if enable_moe
                        else None
                    ),
                    post_ff_norm_1=(
                        streamer.read_numpy_f16(f"{p}.post_feedforward_layernorm_1.weight")
                        if enable_moe
                        else None
                    ),
                    post_ff_norm_2=(
                        streamer.read_numpy_f16(f"{p}.post_feedforward_layernorm_2.weight")
                        if enable_moe
                        else None
                    ),
                    post_ff_norm=streamer.read_numpy_f16(f"{p}.post_feedforward_layernorm.weight"),
                    router_on_unnormed_h=enable_moe,
                )

            # Detect per-layer native Q8 affine (bits=8, gs=64) dense MLP AND attention checkpoints
            # (e.g. Maple-26B Q8-protected `shared_bits=8` + unquantized BF16 Gemma-4 MoE)!
            # Bitmask: bits[1:0] = MLP (1=Q4, 2=Q8), bit[2] (4) = Q8 attention (qkv + o_proj).
            dense_mlp_flags: list[int] = []
            for i in range(num_layers):
                p = f"{pfx}.layers.{i}"
                d_l, _, kev_l, sh_src = layer_geom[i]
                is_unquant_moe_mlp = enable_moe and not streamer.has_key(f"{p}.mlp.gate_proj.scales")
                is_q8_mlp = quant_mode == SG_QUANT_Q4_AFFINE and (
                    is_unquant_moe_mlp
                    or (
                        _is_q8_affine_gs64_ckpt(
                            streamer, f"{p}.mlp.gate_proj", quant_cfg=quant_cfg, expected_k=h
                        )
                        and _is_q8_affine_gs64_ckpt(
                            streamer, f"{p}.mlp.up_proj", quant_cfg=quant_cfg, expected_k=h
                        )
                        and _is_q8_affine_gs64_ckpt(
                            streamer, f"{p}.mlp.down_proj", quant_cfg=quant_cfg, expected_k=inter
                        )
                    )
                )
                is_unquant_moe_attn = enable_moe and not streamer.has_key(
                    f"{p}.self_attn.q_proj.scales"
                )
                is_q8_attn = quant_mode == SG_QUANT_Q4_AFFINE and (
                    is_unquant_moe_attn
                    or (
                        _is_q8_affine_gs64_ckpt(
                            streamer, f"{p}.self_attn.q_proj", quant_cfg=quant_cfg, expected_k=h
                        )
                        and _is_q8_affine_gs64_ckpt(
                            streamer,
                            f"{p}.self_attn.o_proj",
                            quant_cfg=quant_cfg,
                            expected_k=hq * d_l,
                        )
                        and (
                            sh_src >= 0
                            or _is_q8_affine_gs64_ckpt(
                                streamer, f"{p}.self_attn.k_proj", quant_cfg=quant_cfg, expected_k=h
                            )
                        )
                        and (
                            sh_src >= 0
                            or kev_l
                            or _is_q8_affine_gs64_ckpt(
                                streamer, f"{p}.self_attn.v_proj", quant_cfg=quant_cfg, expected_k=h
                            )
                        )
                    )
                )
                dense_mlp_flags.append((2 if is_q8_mlp else 1) | (4 if is_q8_attn else 0))

            engine._begin_load(dense_mlp_flags)

            # Stream ONE layer at a time (attention + dense MLP + Sparse MoE) to keep peak VRAM <= 16 GB!
            root_size = float(h) ** -0.5
            n_exp = int(tcfg.get("num_experts") or 0)
            top_k = int(tcfg.get("top_k_experts") or 8)
            i_moe = int(tcfg.get("moe_intermediate_size") or 0)

            for i in range(num_layers):
                p = f"{pfx}.layers.{i}"
                d_l, _, kev_l, sh_src = layer_geom[i]
                attn_is_q8 = (dense_mlp_flags[i] & 4) != 0
                mlp_is_q8 = (dense_mlp_flags[i] & 3) == 2

                def _stream_attn(
                    proj_pfx: str,
                    exp_k: int,
                    *,
                    _q8: bool = attn_is_q8,
                ) -> tuple[np.ndarray, np.ndarray]:
                    if _q8:
                        return _stream_q8_affine_gs64_smart(
                            streamer, proj_pfx, quant_cfg=quant_cfg, expected_k=exp_k
                        )
                    return _stream_q4_tensor_smart(
                        streamer, proj_pfx, qmode=quant_mode, quant_cfg=quant_cfg, expected_k=exp_k
                    )

                q_q4, q_sb = _stream_attn(f"{p}.self_attn.q_proj", h)
                if sh_src >= 0:
                    qkv_q4, qkv_sb = q_q4, q_sb
                elif kev_l:
                    k_q4, k_sb = _stream_attn(f"{p}.self_attn.k_proj", h)
                    qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4], axis=0))
                    qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb], axis=0))
                    del q_q4, q_sb, k_q4, k_sb
                else:
                    k_q4, k_sb = _stream_attn(f"{p}.self_attn.k_proj", h)
                    v_q4, v_sb = _stream_attn(f"{p}.self_attn.v_proj", h)
                    qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                    qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                    del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb

                o_q4, o_sb = _stream_attn(f"{p}.self_attn.o_proj", hq * d_l)
                if mlp_is_q8:
                    g_q4, g_sb = _stream_q8_affine_gs64_smart(
                        streamer, f"{p}.mlp.gate_proj", quant_cfg=quant_cfg, expected_k=h
                    )
                    u_q4, u_sb = _stream_q8_affine_gs64_smart(
                        streamer, f"{p}.mlp.up_proj", quant_cfg=quant_cfg, expected_k=h
                    )
                    d_q4, d_sb = _stream_q8_affine_gs64_smart(
                        streamer, f"{p}.mlp.down_proj", quant_cfg=quant_cfg, expected_k=inter
                    )
                else:
                    g_q4, g_sb = _stream_q4_tensor_smart(
                        streamer, f"{p}.mlp.gate_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                    )
                    u_q4, u_sb = _stream_q4_tensor_smart(
                        streamer, f"{p}.mlp.up_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=h
                    )
                    d_q4, d_sb = _stream_q4_tensor_smart(
                        streamer, f"{p}.mlp.down_proj", qmode=quant_mode, quant_cfg=quant_cfg, expected_k=inter
                    )
                gu_q4 = np.ascontiguousarray(
                    np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                )
                gu_sb = np.ascontiguousarray(
                    np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                )
                del g_q4, g_sb, u_q4, u_sb

                # NOTE: Gemma-4 maps pre_feedforward_layernorm -> post_norm (post_attention_layernorm
                # is applied before residual add via g4_norms.post_attn_norm!).
                ly_dict: dict[str, Any] = {
                    "input_norm": streamer.read_numpy_f16(f"{p}.input_layernorm.weight"),
                    "post_norm": streamer.read_numpy_f16(f"{p}.pre_feedforward_layernorm.weight"),
                    "q_norm": streamer.read_numpy_f16(f"{p}.self_attn.q_norm.weight"),
                    "k_norm": (
                        None
                        if sh_src >= 0
                        else streamer.read_numpy_f16(f"{p}.self_attn.k_norm.weight")
                    ),
                    "qkv_q4": qkv_q4,
                    "qkv_sb": qkv_sb,
                    "o_q4": o_q4,
                    "o_sb": o_sb,
                    "gate_up_q4": gu_q4,
                    "gate_up_sb": gu_sb,
                    "down_q4": d_q4,
                    "down_sb": d_sb,
                }
                engine._load_layer(i, ly_dict)
                del ly_dict, qkv_q4, qkv_sb, o_q4, o_sb, gu_q4, gu_sb, d_q4, d_sb

                if enable_moe:
                    rw_mx = _stream_f16_tensor_smart(
                        streamer, f"{p}.router.proj", quant_cfg=quant_cfg, expected_k=h
                    )
                    rw_f16 = _as_c_f16(rw_mx)
                    rw_f32 = _as_c_f32(rw_mx)
                    del rw_mx
                    rnw_f32 = (
                        streamer.read_numpy_f32(f"{p}.router.scale").reshape(-1) * root_size
                    )
                    pes_f32 = streamer.read_numpy_f32(f"{p}.router.per_expert_scale").reshape(-1)

                    sw_p = f"{p}.experts.switch_glu"
                    if streamer.has_key(f"{sw_p}.gate_proj.scales"):
                        # Direct zero-MLX-heap streaming for MLX 4-bit affine SwitchGLU checkpoints!
                        _, gw_shape = streamer.tensor_meta(f"{sw_p}.gate_proj.weight")
                        _, gs_shape = streamer.tensor_meta(f"{sw_p}.gate_proj.scales")
                        e_bits, e_gs, _ = _resolve_layer_quant_spec(
                            f"{sw_p}.gate_proj",
                            quant_cfg,
                            w_shape=gw_shape,
                            s_shape=gs_shape,
                            expected_k=h,
                        )
                        if e_bits != 4 or e_gs not in (64, 128):
                            raise ValueError(
                                f"Gemma-4 MoE experts must be 4-bit gs=64|128, got bits={e_bits}, gs={e_gs}"
                            )
                        wg = streamer.read_numpy_u32(f"{sw_p}.gate_proj.weight")
                        sg = streamer.read_numpy_f16(f"{sw_p}.gate_proj.scales")
                        bg = streamer.read_numpy_f16(f"{sw_p}.gate_proj.biases")
                        wu = streamer.read_numpy_u32(f"{sw_p}.up_proj.weight")
                        su = streamer.read_numpy_f16(f"{sw_p}.up_proj.scales")
                        bu = streamer.read_numpy_f16(f"{sw_p}.up_proj.biases")
                        wd = streamer.read_numpy_u32(f"{sw_p}.down_proj.weight")
                        sd = streamer.read_numpy_f16(f"{sw_p}.down_proj.scales")
                        bd = streamer.read_numpy_f16(f"{sw_p}.down_proj.biases")
                    else:
                        # Unquantized HF Gemma-4 checkpoint: quantize 3D experts on the fly (gs=64)
                        e_gs = 64
                        if streamer.has_key(f"{p}.experts.gate_up_proj"):
                            gu_raw = streamer.read_tensor(f"{p}.experts.gate_up_proj")
                            g_raw, u_raw = mx.split(gu_raw, 2, axis=-2)
                            del gu_raw
                        else:
                            g_raw = streamer.read_tensor(f"{sw_p}.gate_proj.weight")
                            u_raw = streamer.read_tensor(f"{sw_p}.up_proj.weight")
                        wg_m, sg_m, bg_m = mx.quantize(g_raw.astype(mx.float16), group_size=64, bits=4)
                        del g_raw
                        wu_m, su_m, bu_m = mx.quantize(u_raw.astype(mx.float16), group_size=64, bits=4)
                        del u_raw
                        d_raw = streamer.read_tensor(
                            f"{p}.experts.down_proj"
                            if streamer.has_key(f"{p}.experts.down_proj")
                            else f"{sw_p}.down_proj.weight"
                        )
                        wd_m, sd_m, bd_m = mx.quantize(d_raw.astype(mx.float16), group_size=64, bits=4)
                        del d_raw
                        mx.eval(wg_m, sg_m, bg_m, wu_m, su_m, bu_m, wd_m, sd_m, bd_m)
                        wg, sg, bg = _as_c_u32(wg_m), _as_c_f16(sg_m), _as_c_f16(bg_m)
                        wu, su, bu = _as_c_u32(wu_m), _as_c_f16(su_m), _as_c_f16(bu_m)
                        wd, sd, bd = _as_c_u32(wd_m), _as_c_f16(sd_m), _as_c_f16(bd_m)
                        del wg_m, sg_m, bg_m, wu_m, su_m, bu_m, wd_m, sd_m, bd_m

                    engine.set_moe_layer_weights(
                        i,
                        num_experts=n_exp,
                        top_k=top_k,
                        moe_intermediate_size=i_moe,
                        group_size=e_gs,
                        router_w=rw_f16,
                        router_norm_w=rnw_f32,
                        router_norm_eps=rms_eps,
                        per_expert_scale=pes_f32,
                        w_gate=wg,
                        s_gate=sg,
                        b_gate=bg,
                        w_up=wu,
                        s_up=su,
                        b_up=bu,
                        w_down=wd,
                        s_down=sd,
                        b_down=bd,
                        activation_type=SG_ACT_GEGLU,
                        softmax_mode=SG_MOE_SOFTMAX_POST_TOPK,
                        norm_topk_prob=True,
                        zero_copy=False,
                    )
                    engine.set_moe_router_f32(i, rw_f32)
                    del rw_f16, rw_f32, rnw_f32, pes_f32, wg, sg, bg, wu, su, bu, wd, sd, bd
                mx.clear_cache()

            if head_mode == SG_HEAD_Q8_ARGMAX:
                head_prefix = f"{pfx}.embed_tokens"
                head_q8, head_sb = _stream_q8_affine_gs64_smart(
                    streamer, head_prefix, quant_cfg=quant_cfg, expected_k=h
                )
                final_norm_np = np.ascontiguousarray(
                    streamer.read_numpy_f32(f"{pfx}.norm.weight"), dtype=np.float16
                )
                engine._load_head_q8(
                    head_q8_u32=head_q8,
                    head_sb_f16=head_sb,
                    final_norm_f16=final_norm_np,
                )
                engine._end_load()
                del head_q8, head_sb, final_norm_np
            elif head_mode == SG_HEAD_SCREEN_Q8:
                from sg_infer.engine.screened_lm_head import (
                    Q8HeadWeights,
                    ScreenedHeadConfig,
                    load_or_build_screened_head_sidecar,
                    prepare_native_bp4_arrays,
                )

                head_prefix = f"{pfx}.embed_tokens"
                head_src: Path = model_dir
                if (
                    streamer.has_key(f"{head_prefix}.weight")
                    and streamer.has_key(f"{head_prefix}.scales")
                    and streamer.has_key(f"{head_prefix}.biases")
                ):
                    w_sf = streamer._index[f"{head_prefix}.weight"][0]
                    if (
                        streamer._index[f"{head_prefix}.scales"][0] == w_sf
                        and streamer._index[f"{head_prefix}.biases"][0] == w_sf
                    ):
                        head_src = Path(w_sf)
                q8_head = Q8HeadWeights.from_safetensors(
                    head_src,
                    key_prefix=head_prefix,
                    norm_key=f"{pfx}.norm.weight",
                )
                final_norm_f32 = streamer.read_numpy_f32(f"{pfx}.norm.weight")
                if q8_head.norm_weight_f32 is None:
                    q8_head.norm_weight_f32 = final_norm_f32
                sidecar_path = getattr(streamer, "_screen_q8_sidecar_path", None)
                cert_margin = float(getattr(streamer, "_screen_q8_certify_margin", 0.0))
                head_softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
                sidecar = load_or_build_screened_head_sidecar(
                    q8_head,
                    sidecar_path=sidecar_path,
                    model_dir=model_dir,
                    config=ScreenedHeadConfig(
                        screen_bits=4,
                        group_size=64,
                        num_blocks=8,
                        act_pca_rank=32,
                        softcap=head_softcap if head_softcap > 0.0 else None,
                    ),
                )
                bp4 = prepare_native_bp4_arrays(q8_head, sidecar)
                final_norm_np = np.ascontiguousarray(final_norm_f32, dtype=np.float16)
                engine._load_screened_q8_head(
                    head_qhi_u32=bp4["head_qhi_u32"],  # type: ignore[arg-type]
                    head_q8_sb_f16=bp4["head_q8_sb_f16"],  # type: ignore[arg-type]
                    head_qlo_u8=bp4["head_qlo_u8"],  # type: ignore[arg-type]
                    final_norm_f16=final_norm_np,
                    block_ids_u32=bp4["block_ids_u32"],  # type: ignore[arg-type]
                    err_bounds_f16=bp4["err_bounds_f16"],  # type: ignore[arg-type]
                    num_blocks=sidecar.num_channel_blocks,
                    act_pca_q_f32=bp4["act_pca_q_f32"],
                    act_pca_wq_f16=bp4["act_pca_wq_f16"],
                    certify_margin=cert_margin,
                    final_logit_softcap=head_softcap,
                )
                engine.screened_head_meta = {
                    "extra_ram_bytes": sidecar.extra_ram_bytes,
                    "screen_dram_bytes": sidecar.screen_dram_bytes,
                    "act_pca_rank": sidecar.act_pca_rank,
                    "num_blocks": sidecar.num_channel_blocks,
                    "fallback_reason": sidecar.fallback_reason,
                    "weight_sha256": sidecar.weight_sha256,
                }
                engine._end_load()
                del q8_head, sidecar, bp4, final_norm_np
            else:
                embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = _stream_head_and_embed(
                    streamer,
                    pfx=pfx,
                    tie_emb=tie_emb,
                    hidden_size=h,
                    qmode=quant_mode,
                    hmode=head_mode,
                    use_q4_embed=use_q4_embed,
                    quant_cfg=quant_cfg,
                )
                engine._load_head(
                    embed_f16=embed_f16_np,
                    head_q4=head_q4,
                    head_sb=head_sb,
                    head_err_f16=head_err_np,
                    final_norm_f16=final_norm_np,
                )
                engine._end_load()
                del embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np
            gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine

    def load_from_mlx_model(
        self,
        engine_cls: type[NativeMetalQwen3Engine],
        model: nn.Module,
        tokenizer: Any,
        *,
        quant_mode: str,
        head_mode: str,
        use_q4_embed: bool | None,
        max_seq_len: int,
        max_batch_tokens: int,
        eos_token_id: int,
        activation_type: str | int | None,
        sliding_window: int | None,
        layer_window_sizes: Sequence[int] | None,
        kv_mode: Literal["fp16", "kivi_q4", "q8"],
        kivi_n_sinks: int,
        kivi_residual_window: int,
        release_mlx_weights: bool,
    ) -> NativeMetalQwen3Engine:
        lm = getattr(model, "language_model", model)
        args = lm.args
        qmode = SG_QUANT_Q4_AFFINE if quant_mode == "q4_affine" else SG_QUANT_Q4_0
        hmode = SG_HEAD_SCREEN_FP16 if head_mode == "screen_fp16" else SG_HEAD_Q4_ARGMAX

        h = int(args.hidden_size)
        num_layers = int(args.num_hidden_layers)
        inter = int(args.intermediate_size)
        hq = int(args.num_attention_heads)
        hkv_slide = int(args.num_key_value_heads)
        d_slide = int(args.head_dim)
        d_global = int(getattr(args, "global_head_dim", None) or d_slide)
        k_eq_v_global = bool(getattr(args, "attention_k_eq_v", False))
        hkv_global = (
            int(args.num_global_key_value_heads)
            if (k_eq_v_global and getattr(args, "num_global_key_value_heads", None) is not None)
            else hkv_slide
        )
        vocab_size = int(args.vocab_size)
        rms_eps = float(args.rms_norm_eps)
        softcap = float(getattr(args, "final_logit_softcapping", None) or 0.0)
        tie_emb = bool(getattr(args, "tie_word_embeddings", True))
        if use_q4_embed is None:
            is_q_emb = isinstance(
                lm.model.embed_tokens, nn.QuantizedEmbedding
            ) or _is_quantized_linear_like(lm.model.embed_tokens)
            use_q4_embed = (
                tie_emb
                and (qmode == SG_QUANT_Q4_AFFINE)
                and (is_q_emb or hmode == SG_HEAD_Q4_ARGMAX)
            )
        enable_moe = bool(getattr(args, "enable_moe_block", False))
        n_shared = int(getattr(args, "num_kv_shared_layers", 0) or 0)
        tcfg_proxy: dict[str, Any] = {
            "num_hidden_layers": num_layers,
            "layer_types": getattr(args, "layer_types", None),
            "sliding_window_pattern": getattr(args, "sliding_window_pattern", 5),
            "rope_parameters": getattr(args, "rope_parameters", None),
            "global_partial_rotary_factor": getattr(args, "global_partial_rotary_factor", 0.25),
            "partial_rotary_factor": getattr(args, "partial_rotary_factor", 1.0),
        }
        layer_types = self._resolve_layer_types(tcfg_proxy)
        shared_map = self._resolve_shared_kv_map(layer_types, n_shared)

        eff_sw = (
            sliding_window
            if sliding_window is not None
            else getattr(args, "sliding_window", 1024)
        )
        def_win, layer_win_arr = _infer_layer_windows(
            num_layers=num_layers,
            sliding_window=eff_sw,
            layer_window_sizes=layer_window_sizes,
            layer_types=layer_types,
        )
        act_id = _coerce_activation_type(activation_type, default=SG_ACT_GEGLU)
        def_theta, _, _, _ = self._layer_rope_spec("sliding_attention", d_slide, tcfg_proxy)

        sg_cfg = _SGModelConfig(
            hidden_size=h,
            num_layers=num_layers,
            num_heads=hq,
            num_kv_heads=hkv_slide,
            head_dim=d_slide,
            intermediate_size=inter,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            max_batch_tokens=int(max_batch_tokens),
            rms_norm_eps=rms_eps,
            rope_theta=def_theta,
            quant_mode=qmode,
            head_mode=hmode,
            tie_word_embeddings=1 if tie_emb else 0,
            use_q4_embed=1 if use_q4_embed else 0,
            activation_type=act_id,
            sliding_window=def_win,
            kv_mode=_coerce_kv_mode(kv_mode),
            layer_window_sizes=(
                layer_win_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                if layer_win_arr is not None
                else None
            ),
            kivi_n_sinks=int(kivi_n_sinks),
            kivi_residual_window=int(kivi_residual_window),
        )

        engine = engine_cls(config=sg_cfg, tokenizer=tokenizer, eos_token_id=eos_token_id)
        try:
            engine.set_model_extras(
                embed_scale=math.sqrt(float(h)),
                final_logit_softcap=softcap,
                default_has_qk_norm=True,
                default_attn_scale=1.0,
            )

            layer_geom: list[tuple[int, int, bool, int]] = []
            for i, ly in enumerate(lm.model.layers):
                lt = layer_types[i]
                is_full = lt == "full_attention"
                d_l = d_global if is_full else d_slide
                hkv_l = hkv_global if is_full else hkv_slide
                kev_l = k_eq_v_global if is_full else False
                sh_src = shared_map[i]
                layer_geom.append((d_l, hkv_l, kev_l, sh_src))

                theta_l, rot_dim_l, prop_l, factor_l = self._layer_rope_spec(lt, d_l, tcfg_proxy)
                engine.set_layer_attn_config(
                    i,
                    head_dim=d_l,
                    num_kv_heads=hkv_l,
                    rope_theta=theta_l,
                    rotary_dim=rot_dim_l,
                    rope_proportional=prop_l,
                    rope_factor=factor_l,
                    attn_scale=1.0,
                    has_qk_norm=True,
                    has_v_norm=True,
                    k_eq_v=kev_l,
                    has_q_gate=False,
                )

                sc_val = (
                    float(np.asarray(ly.layer_scalar).reshape(-1)[0])
                    if getattr(ly, "layer_scalar", None) is not None
                    else 1.0
                )
                if abs(sc_val - 1.0) > 1e-7 or sh_src >= 0:
                    engine.set_gemma4_layer_hooks(
                        i,
                        layer_scalar=sc_val,
                        shared_kv_from_layer=sh_src,
                        q_only_proj=(sh_src >= 0),
                    )
                engine.set_gemma4_layer_norms(
                    i,
                    post_attn_norm=ly.post_attention_layernorm.weight,
                    pre_ff_norm_2=(
                        ly.pre_feedforward_layernorm_2.weight if enable_moe else None
                    ),
                    post_ff_norm_1=(
                        ly.post_feedforward_layernorm_1.weight if enable_moe else None
                    ),
                    post_ff_norm_2=(
                        ly.post_feedforward_layernorm_2.weight if enable_moe else None
                    ),
                    post_ff_norm=ly.post_feedforward_layernorm.weight,
                    router_on_unnormed_h=enable_moe,
                )

            dense_mlp_flags: list[int] = []
            for i, ly in enumerate(lm.model.layers):
                _, _, kev_l, sh_src = layer_geom[i]
                attn = ly.self_attn
                mlp = ly.mlp
                is_q8_mlp = (
                    qmode == SG_QUANT_Q4_AFFINE
                    and _is_q8_affine_gs64_module(mlp.gate_proj)
                    and _is_q8_affine_gs64_module(mlp.up_proj)
                    and _is_q8_affine_gs64_module(mlp.down_proj)
                )
                is_q8_attn = (
                    qmode == SG_QUANT_Q4_AFFINE
                    and _is_q8_affine_gs64_module(attn.q_proj)
                    and _is_q8_affine_gs64_module(attn.o_proj)
                    and (sh_src >= 0 or _is_q8_affine_gs64_module(attn.k_proj))
                    and (sh_src >= 0 or kev_l or _is_q8_affine_gs64_module(attn.v_proj))
                )
                dense_mlp_flags.append((2 if is_q8_mlp else 1) | (4 if is_q8_attn else 0))

            engine._begin_load(dense_mlp_flags)
            for i, ly in enumerate(lm.model.layers):
                _, _, kev_l, sh_src = layer_geom[i]
                attn = ly.self_attn
                mlp = ly.mlp
                attn_is_q8 = (dense_mlp_flags[i] & 4) != 0
                mlp_is_q8 = (dense_mlp_flags[i] & 3) == 2

                def _extract_attn(
                    mod: Any,
                    *,
                    _q8: bool = attn_is_q8,
                ) -> tuple[np.ndarray, np.ndarray]:
                    return _extract_q8_linear_arrays(mod) if _q8 else _extract_qlinear_arrays(mod, qmode)

                q_q4, q_sb = _extract_attn(attn.q_proj)
                if sh_src >= 0:
                    qkv_q4, qkv_sb = q_q4, q_sb
                elif kev_l:
                    k_q4, k_sb = _extract_attn(attn.k_proj)
                    qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4], axis=0))
                    qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb], axis=0))
                    del q_q4, q_sb, k_q4, k_sb
                else:
                    k_q4, k_sb = _extract_attn(attn.k_proj)
                    v_q4, v_sb = _extract_attn(attn.v_proj)
                    qkv_q4 = np.ascontiguousarray(np.concatenate([q_q4, k_q4, v_q4], axis=0))
                    qkv_sb = np.ascontiguousarray(np.concatenate([q_sb, k_sb, v_sb], axis=0))
                    del q_q4, q_sb, k_q4, k_sb, v_q4, v_sb
                o_q4, o_sb = _extract_attn(attn.o_proj)

                if mlp_is_q8:
                    g_q4, g_sb = _extract_q8_linear_arrays(mlp.gate_proj)
                    u_q4, u_sb = _extract_q8_linear_arrays(mlp.up_proj)
                    d_q4, d_sb = _extract_q8_linear_arrays(mlp.down_proj)
                else:
                    g_q4, g_sb = _extract_qlinear_arrays(mlp.gate_proj, qmode)
                    u_q4, u_sb = _extract_qlinear_arrays(mlp.up_proj, qmode)
                    d_q4, d_sb = _extract_qlinear_arrays(mlp.down_proj, qmode)
                gu_q4 = np.ascontiguousarray(
                    np.stack([g_q4, u_q4], axis=1).reshape(-1, g_q4.shape[1])
                )
                gu_sb = np.ascontiguousarray(
                    np.stack([g_sb, u_sb], axis=1).reshape(-1, g_sb.shape[1])
                )
                del g_q4, g_sb, u_q4, u_sb

                entry: dict[str, Any] = {
                    "input_norm": _as_c_f16(ly.input_layernorm.weight),
                    "post_norm": _as_c_f16(ly.pre_feedforward_layernorm.weight),
                    "q_norm": _as_c_f16(attn.q_norm.weight),
                    "k_norm": None if sh_src >= 0 else _as_c_f16(attn.k_norm.weight),
                    "qkv_q4": qkv_q4,
                    "qkv_sb": qkv_sb,
                    "o_q4": o_q4,
                    "o_sb": o_sb,
                    "gate_up_q4": gu_q4,
                    "gate_up_sb": gu_sb,
                    "down_q4": d_q4,
                    "down_sb": d_sb,
                }
                engine._load_layer(i, entry)
                del entry, qkv_q4, qkv_sb, o_q4, o_sb, gu_q4, gu_sb, d_q4, d_sb

                if enable_moe:
                    engine.set_moe_layer_from_mlx(
                        i,
                        ly,
                        zero_copy=not release_mlx_weights,
                        include_shared_mlp=False,
                    )
                if release_mlx_weights:
                    for attr in (
                        "self_attn",
                        "mlp",
                        "router",
                        "experts",
                        "input_layernorm",
                        "post_attention_layernorm",
                        "pre_feedforward_layernorm",
                        "post_feedforward_layernorm",
                        "pre_feedforward_layernorm_2",
                        "post_feedforward_layernorm_1",
                        "post_feedforward_layernorm_2",
                    ):
                        if hasattr(ly, attr):
                            setattr(ly, attr, None)
                if (i & 3) == 3 or release_mlx_weights:
                    mx.clear_cache()

            embed_f16_np, head_q4, head_sb, head_err_np, final_norm_np = (
                _extract_head_and_embed_from_mlx(
                    lm, tie_emb=tie_emb, qmode=qmode, hmode=hmode, use_q4_embed=use_q4_embed
                )
            )
            engine._load_head(
                embed_f16=embed_f16_np,
                head_q4=head_q4,
                head_sb=head_sb,
                head_err_f16=head_err_np,
                final_norm_f16=final_norm_np,
            )
            engine._end_load()
            if release_mlx_weights:
                lm.model.embed_tokens = None
                lm.model.norm = None
                if hasattr(lm, "lm_head"):
                    lm.lm_head = None
                gc.collect()
            mx.clear_cache()
        except Exception:
            engine.close()
            raise
        return engine


_NATIVE_ARCH_REGISTRY: dict[str, NativeArchAdapter] = {}


def register_native_arch(
    model_type: str | Sequence[str],
    adapter: NativeArchAdapter,
    *,
    overwrite: bool = True,
) -> NativeArchAdapter:
    """Register a `NativeArchAdapter` for one or more `config.json` `model_type` names."""
    if not isinstance(adapter, NativeArchAdapter):
        raise TypeError(f"adapter must be a NativeArchAdapter instance, got {type(adapter)!r}")
    names = [model_type] if isinstance(model_type, str) else list(model_type)
    if not names:
        raise ValueError("model_type must specify at least one architecture name")
    for raw in names:
        key = str(raw).strip().lower()
        if not key:
            raise ValueError("model_type entries must be non-empty strings")
        if (not overwrite) and (key in _NATIVE_ARCH_REGISTRY):
            raise ValueError(f"Architecture {key!r} is already registered")
        _NATIVE_ARCH_REGISTRY[key] = adapter
    return adapter


def unregister_native_arch(model_type: str) -> NativeArchAdapter | None:
    """Remove a registered architecture adapter (useful for custom adapter tests)."""
    return _NATIVE_ARCH_REGISTRY.pop(str(model_type).strip().lower(), None)


def list_registered_native_archs() -> tuple[str, ...]:
    """Return sorted tuple of all currently registered native Metal `model_type` keys."""
    return tuple(sorted(_NATIVE_ARCH_REGISTRY.keys()))


def resolve_native_arch(model_or_cfg: Any) -> NativeArchAdapter | None:
    """Resolve the registered `NativeArchAdapter` for an MLX model, `config.json` dict, or str."""
    for mtype in _extract_config_model_types(model_or_cfg):
        adapter = _NATIVE_ARCH_REGISTRY.get(mtype)
        if adapter is not None:
            return adapter
    return None


_SCREENED_HEAD_SIDECAR_FILENAME = "screened_lm_head.safetensors"
_AUTO_HEAD_EMBED_PREFIXES: tuple[str, ...] = (
    "language_model.model.embed_tokens",
    "model.language_model.embed_tokens",
    "model.embed_tokens",
)
_AUTO_HEAD_CONFIG_KEYS: tuple[str, ...] = (
    "language_model.model.embed_tokens",
    "model.language_model.embed_tokens",
    "model.embed_tokens",
    "embed_tokens",
    "language_model.lm_head",
    "lm_head",
)


def _read_safetensors_header_meta(sf_path: Path) -> dict[str, Any] | None:
    """Pure-CPU read of ONLY the JSON tensor header from a `.safetensors` file."""
    try:
        with open(sf_path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 64 * 1024 * 1024:
                return None
            header_bytes = f.read(header_len)
            if len(header_bytes) < header_len:
                return None
            header = json.loads(header_bytes.decode("utf-8"))
            return header if isinstance(header, dict) else None
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


def _is_q8_gs64_from_quant_cfg(quant_cfg: dict[str, Any]) -> bool:
    """Pure-CPU check whether `quant_cfg` configures `embed_tokens`/`lm_head` as Q8 affine `gs=64`."""
    if not quant_cfg:
        return False
    top_bits = quant_cfg.get("bits")
    top_gs = quant_cfg.get("group_size")
    top_mode = str(quant_cfg.get("mode", "affine")).lower()

    for key in _AUTO_HEAD_CONFIG_KEYS:
        if key not in quant_cfg:
            continue
        entry = quant_cfg[key]
        if entry is False:
            return False
        if isinstance(entry, dict):
            try:
                bits = int(entry.get("bits", top_bits if top_bits is not None else 0))
                gs = int(entry.get("group_size", top_gs if top_gs is not None else 0))
            except (TypeError, ValueError):
                return False
            mode = str(entry.get("mode", top_mode)).lower()
            return bits == 8 and gs == 64 and mode == "affine"

    try:
        bits = int(top_bits) if top_bits is not None else 0
        gs = int(top_gs) if top_gs is not None else 0
    except (TypeError, ValueError):
        return False
    return bits == 8 and gs == 64 and top_mode == "affine"


def _verify_q8_gs64_tensor_meta(
    prefix: str,
    quant_cfg: dict[str, Any],
    *,
    w_meta: dict[str, Any],
    s_meta: dict[str, Any],
    hidden_size: int,
) -> bool:
    """Verify exact MLX Q8 affine `group_size=64` tensor shapes and dtype from safetensors headers."""
    if str(w_meta.get("dtype", "")) != "U32":
        return False
    raw_w_shape = w_meta.get("shape")
    raw_s_shape = s_meta.get("shape")
    if not isinstance(raw_w_shape, list) or not isinstance(raw_s_shape, list):
        return False
    if len(raw_w_shape) != 2 or len(raw_s_shape) != 2:
        return False
    try:
        w_shape = (int(raw_w_shape[0]), int(raw_w_shape[1]))
        s_shape = (int(raw_s_shape[0]), int(raw_s_shape[1]))
    except (TypeError, ValueError):
        return False
    if hidden_size > 0 and (w_shape[1] * 4 != hidden_size or s_shape[1] * 64 != hidden_size):
        return False
    in_bits, in_gs, in_mode = _resolve_layer_quant_spec(
        prefix,
        quant_cfg,
        w_shape=w_shape,
        s_shape=s_shape,
        expected_k=hidden_size if hidden_size > 0 else None,
    )
    return in_bits == 8 and in_gs == 64 and in_mode == "affine"


def resolve_auto_head_mode(
    model_dir: str | Path,
    cfg_dict: dict[str, Any] | None = None,
    *,
    quant_mode: int = SG_QUANT_Q4_AFFINE,
) -> str:
    """Pure-CPU auto-selection of native Metal `head_mode` (`"screen_q8"` vs `"q4_argmax"`).

    Inspects `config.json`, `quantization` overrides, `model.safetensors.index.json`, and
    (when present) tiny safetensors JSON headers strictly on CPU — zero weight reads and zero
    MLX / Metal allocations.

    Returns `"screen_q8"` iff:
      1. `quant_mode == SG_QUANT_Q4_AFFINE` (`group_size=64` affine),
      2. the resolved `NativeArchAdapter` supports `SG_HEAD_SCREEN_Q8` (e.g. Gemma-4 / Llama)
         and accepts `cfg_dict`,
      3. word embeddings are tied (`tie_word_embeddings` is True), and
      4. `embed_tokens` / `lm_head` is an 8-bit `group_size=64` affine quantized tensor
         (such as Maple-26B mixed-precision Q8-protected).

    Returns `"q4_argmax"` for all Q4-head, unquantized-head, non-gs64, or unsupported-adapter
    checkpoints so existing models and tests stay 100% compatible.
    """
    if quant_mode != SG_QUANT_Q4_AFFINE:
        return "q4_argmax"

    mdir = Path(model_dir).expanduser()
    cfg = cfg_dict
    if cfg is None:
        cfg_file = mdir / "config.json"
        if not cfg_file.is_file():
            return "q4_argmax"
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "q4_argmax"
        if not isinstance(loaded, dict):
            return "q4_argmax"
        cfg = loaded

    adapter = resolve_native_arch(cfg)
    if (
        adapter is None
        or not getattr(adapter, "supports_screen_q8", False)
        or not adapter.can_load_config(cfg)
    ):
        return "q4_argmax"

    tcfg = _resolve_text_config(cfg)
    if not bool(tcfg.get("tie_word_embeddings", True)):
        return "q4_argmax"

    try:
        hidden_size = int(tcfg.get("hidden_size") or 0)
    except (TypeError, ValueError):
        hidden_size = 0

    raw_qcfg = (
        cfg.get("quantization")
        or cfg.get("quantization_config")
        or tcfg.get("quantization")
        or tcfg.get("quantization_config")
        or {}
    )
    quant_cfg: dict[str, Any] = raw_qcfg if isinstance(raw_qcfg, dict) else {}

    if mdir.is_dir():
        idx_path = mdir / "model.safetensors.index.json"
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
            except (OSError, ValueError):
                wmap = None
            if isinstance(wmap, dict):
                for pfx in _AUTO_HEAD_EMBED_PREFIXES:
                    w_key = f"{pfx}.weight"
                    if w_key not in wmap:
                        continue
                    s_key = f"{pfx}.scales"
                    b_key = f"{pfx}.biases"
                    if s_key not in wmap or b_key not in wmap:
                        return "q4_argmax"
                    w_shard = mdir / str(wmap[w_key])
                    s_shard = mdir / str(wmap[s_key])
                    w_hdr = _read_safetensors_header_meta(w_shard)
                    s_hdr = w_hdr if s_shard == w_shard else _read_safetensors_header_meta(s_shard)
                    if (
                        w_hdr is not None
                        and s_hdr is not None
                        and isinstance(w_hdr.get(w_key), dict)
                        and isinstance(s_hdr.get(s_key), dict)
                    ):
                        return (
                            "screen_q8"
                            if _verify_q8_gs64_tensor_meta(
                                pfx,
                                quant_cfg,
                                w_meta=w_hdr[w_key],
                                s_meta=s_hdr[s_key],
                                hidden_size=hidden_size,
                            )
                            else "q4_argmax"
                        )
                    break
        else:
            sf_files = sorted(
                p for p in mdir.glob("*.safetensors") if p.name != _SCREENED_HEAD_SIDECAR_FILENAME
            )
            if sf_files:
                headers: list[dict[str, Any]] = []
                for sf in sf_files:
                    hdr = _read_safetensors_header_meta(sf)
                    if hdr is not None:
                        headers.append(hdr)
                if headers:
                    for pfx in _AUTO_HEAD_EMBED_PREFIXES:
                        w_key = f"{pfx}.weight"
                        w_meta = next(
                            (
                                h[w_key]
                                for h in headers
                                if isinstance(h.get(w_key), dict)
                            ),
                            None,
                        )
                        if w_meta is None:
                            continue
                        s_key = f"{pfx}.scales"
                        b_key = f"{pfx}.biases"
                        s_meta = next(
                            (
                                h[s_key]
                                for h in headers
                                if isinstance(h.get(s_key), dict)
                            ),
                            None,
                        )
                        has_bias = any(isinstance(h.get(b_key), dict) for h in headers)
                        if s_meta is None or not has_bias:
                            return "q4_argmax"
                        return (
                            "screen_q8"
                            if _verify_q8_gs64_tensor_meta(
                                pfx,
                                quant_cfg,
                                w_meta=w_meta,
                                s_meta=s_meta,
                                hidden_size=hidden_size,
                            )
                            else "q4_argmax"
                        )

    return "screen_q8" if _is_q8_gs64_from_quant_cfg(quant_cfg) else "q4_argmax"


def _register_builtin_native_archs() -> None:
    for adapter in (
        Qwen3NativeAdapter(),
        LlamaNativeAdapter(),
        Qwen35NativeAdapter(),
        Gemma4NativeAdapter(),
    ):
        register_native_arch(adapter.model_types, adapter, overwrite=True)


_register_builtin_native_archs()


__all__ = [
    "SG_ACT_GEGLU",
    "SG_ACT_SWIGLU",
    "SG_ADAPTER_NONE",
    "SG_ADAPTER_POLICY",
    "SG_ADAPTER_SLEEP_DELTA",
    "SG_ADAPTER_THINK_PRM",
    "SG_HEAD_Q4_ARGMAX",
    "SG_HEAD_Q8_ARGMAX",
    "SG_HEAD_SCREEN_FP16",
    "SG_HEAD_SCREEN_Q8",
    "SG_KV_FP16",
    "SG_KV_KIVI_Q4",
    "SG_KV_Q8",
    "SG_LAYER_ATTENTION",
    "SG_LAYER_DELTANET",
    "SG_MOE_SOFTMAX_POST_TOPK",
    "SG_MOE_SOFTMAX_PRE_TOPK",
    "SG_PROJ_DOWN",
    "SG_PROJ_GATE",
    "SG_PROJ_K",
    "SG_PROJ_O",
    "SG_PROJ_Q",
    "SG_PROJ_UP",
    "SG_PROJ_V",
    "SG_QUANT_Q4_0",
    "SG_QUANT_Q4_AFFINE",
    "Gemma4NativeAdapter",
    "LlamaNativeAdapter",
    "NativeArchAdapter",
    "NativeBatchGenResult",
    "NativeEngineStats",
    "NativeGenResult",
    "NativeKVSnapshot",
    "NativeMetalEngine",
    "NativeMetalModel",
    "NativeMetalQwen3Engine",
    "NativeMetalUnavailableError",
    "NativeSpecResult",
    "Qwen35NativeAdapter",
    "Qwen3NativeAdapter",
    "compute_head_error_bounds",
    "ensure_native_dylib",
    "extract_moe_layer_spec",
    "is_native_metal_moe_layer_supported",
    "is_native_metal_supported",
    "list_registered_native_archs",
    "load_sg_metal_lib",
    "quantize_q4_0_mlx",
    "quantize_q4_affine_mlx",
    "register_native_arch",
    "resolve_auto_head_mode",
    "resolve_native_arch",
    "unregister_native_arch",
]
