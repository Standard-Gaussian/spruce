"""Primitive 2.2: Zero-Copy Dual-Adapter Hot-Swap (`<7 ms` SLA, Target `<1 ms`).

Implements the mandatory Part 2 engine contract from `ENGINE_HARNESS_SPEC.md` Section 3.2:
- `AdapterSlot` enum (`NONE = 0`, `THINK_PRM = 1`, `SLEEP_DELTA = 2`, `POLICY = 3`).
- `HotSwapLoRALinear(nn.Module)` wrapping ANY `nn.Linear`, `nn.QuantizedLinear`, or
  `DualPathQuantLinear` in place with the base projection frozen, untouched, NEVER
  dequantized, and NEVER copied:
    - `active_slot == NONE` -> pure `self.base(x)` with 0.00% LoRA overhead.
    - `active_slot != NONE` -> `self.base(x) + (alpha / r) * ((x @ A.T) @ B.T)` using
      pinned FP16/FP32 slot bank `{slot_id: (lora_A [r, d_in], lora_B [d_out, r], scale)}`.
- `NamespaceKVCachePool` isolating `kv_namespace in {"gen", "prm", "sleep"}` so toggling
  `NONE <-> THINK_PRM` NEVER overwrites, corrupts, or evicts active `"gen"` KV state.
- `DualAdapterManager` for in-place model attachment, `<5 ms` slot loading, O(1) `<0.1 ms`
  pointer-flip switching, and `verify_hotswap_sla(n_toggles=100)` latency auditing.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sg_infer.engine.cache.rollback_cache import RollbackKVCache
from sg_infer.engine.models.dual_path import DualPathQuantLinear

# ---------------------------------------------------------------------------
# Spec Constants & Enums
# ---------------------------------------------------------------------------

KVNamespace = Literal["gen", "prm", "sleep"]
VALID_KV_NAMESPACES: tuple[KVNamespace, ...] = ("gen", "prm", "sleep")

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

HOTSWAP_SLA_MS = 7.0  # Section 3.2 hard upper SLA (target < 1.0 ms)


class AdapterSlot(IntEnum):
    """Resident zero-copy LoRA adapter slot identifiers (Section 3.2)."""

    NONE = 0
    THINK_PRM = 1
    SLEEP_DELTA = 2
    POLICY = 3

    @classmethod
    def coerce(cls, value: AdapterSlot | int | str) -> AdapterSlot:
        if isinstance(value, cls):
            return value
        if isinstance(value, int):
            return cls(value)
        if isinstance(value, str):
            norm = value.strip().upper()
            if norm in cls.__members__:
                return cls[norm]
        raise ValueError(f"Unknown AdapterSlot: {value!r}")


SLOT_TO_NAMESPACE: dict[AdapterSlot, KVNamespace] = {
    AdapterSlot.NONE: "gen",
    AdapterSlot.POLICY: "gen",
    AdapterSlot.THINK_PRM: "prm",
    AdapterSlot.SLEEP_DELTA: "sleep",
}

_WRAPPABLE_BASE_TYPES = (nn.Linear, nn.QuantizedLinear, DualPathQuantLinear)


def _infer_linear_dims(base_linear: nn.Module) -> tuple[int, int]:
    """Infer `(in_features, out_features)` without dequantizing or copying weights."""
    if isinstance(base_linear, nn.Linear):
        w = base_linear["weight"]
        return int(w.shape[1]), int(w.shape[0])
    if isinstance(base_linear, (nn.QuantizedLinear, DualPathQuantLinear)):
        w = base_linear["weight"]
        scales = base_linear["scales"]
        out_features = int(w.shape[0])
        in_features = int(scales.shape[1]) * int(base_linear.group_size)
        return in_features, out_features
    raise TypeError(
        f"HotSwapLoRALinear only wraps nn.Linear, nn.QuantizedLinear, or "
        f"DualPathQuantLinear; got {type(base_linear).__name__}"
    )


# ---------------------------------------------------------------------------
# Fast O(1) Internal State Container (Bypasses nn.Module dict interception)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _SlotRuntimeState:
    """Mutable C-slot state stored outside MLX `nn.Module`'s parameter dict."""

    in_features: int
    out_features: int
    layer_name: str
    active_slot: AdapterSlot = AdapterSlot.NONE
    # Active fast-path cache: (lora_a [r, d_in], lora_b [d_out, r], a_t [d_in, r], b_t [r, d_out], scale)
    active_fast: tuple[mx.array, mx.array, mx.array, mx.array, float] | None = None
    # Pinned slot bank matching spec contract: {slot: (lora_A [r, d_in], lora_B [d_out, r], scale)}
    slot_bank: dict[AdapterSlot, tuple[mx.array, mx.array, float]] = field(
        default_factory=dict
    )
    # Pre-transposed views cached alongside slot_bank for minimal dispatch overhead
    fast_bank: dict[
        AdapterSlot, tuple[mx.array, mx.array, mx.array, mx.array, float]
    ] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Zero-Copy Hot-Swap Linear Wrapper (`HotSwapLoRALinear`)
# ---------------------------------------------------------------------------


class HotSwapLoRALinear(nn.Module):
    """Zero-copy multi-slot LoRA wrapper over a frozen `Linear` or `QuantizedLinear`.

    Invariants:
    - `self.base` is NEVER copied, mutated, or dequantized.
    - When `active_slot == AdapterSlot.NONE`, executes pure `self.base(x)` with 0.00%
      LoRA arithmetic overhead.
    - When `active_slot != AdapterSlot.NONE`, computes:
        `self.base(x) + scale * ((x @ A.T) @ B.T)`
      using pinned FP16/FP32 tensors `(lora_A [r, d_in], lora_B [d_out, r], scale = alpha / r)`.
    """

    def __init__(
        self,
        base_linear: nn.Module,
        *,
        layer_name: str = "",
    ) -> None:
        super().__init__()
        in_features, out_features = _infer_linear_dims(base_linear)
        base_linear.freeze()
        self.base = base_linear
        object.__setattr__(
            self,
            "_state",
            _SlotRuntimeState(
                in_features=in_features,
                out_features=out_features,
                layer_name=layer_name,
            ),
        )

    @property
    def in_features(self) -> int:
        return self._state.in_features

    @property
    def out_features(self) -> int:
        return self._state.out_features

    @property
    def layer_name(self) -> str:
        return self._state.layer_name

    @property
    def active_slot(self) -> AdapterSlot:
        return self._state.active_slot

    @property
    def slot_bank(self) -> dict[AdapterSlot, tuple[mx.array, mx.array, float]]:
        """Read-only snapshot of pinned `{slot: (lora_A [r, d_in], lora_B [d_out, r], scale)}`."""
        return dict(self._state.slot_bank)

    def load_slot(
        self,
        slot: AdapterSlot | int | str,
        lora_a: mx.array,
        lora_b: mx.array,
        *,
        alpha: float,
        rank: int | None = None,
        dtype: mx.Dtype | None = None,
        eval_immediately: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Pin `(lora_A [r, d_in], lora_B [d_out, r], scale = alpha / r)` into `slot`."""
        slot_id = AdapterSlot.coerce(slot)
        if slot_id == AdapterSlot.NONE:
            raise ValueError("Cannot load LoRA weights into AdapterSlot.NONE")

        st = self._state
        a = lora_a
        b = lora_b

        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(
                f"LoRA matrices for {st.layer_name!r} must be 2D; "
                f"got A={a.shape}, B={b.shape}"
            )

        # Auto-normalize MLX-LM transposed layout ([d_in, r], [r, d_out]) -> ([r, d_in], [d_out, r])
        inferred_r = rank
        if inferred_r is None:
            if a.shape[1] == st.in_features:
                inferred_r = int(a.shape[0])
            elif a.shape[0] == st.in_features:
                inferred_r = int(a.shape[1])
            else:
                raise ValueError(
                    f"Cannot infer rank for {st.layer_name!r}: A={a.shape}, "
                    f"expected d_in={st.in_features}"
                )
        r = int(inferred_r)
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")

        if a.shape == (st.in_features, r) and a.shape != (r, st.in_features):
            a = mx.transpose(a)
        if b.shape == (r, st.out_features) and b.shape != (st.out_features, r):
            b = mx.transpose(b)

        if a.shape != (r, st.in_features):
            raise ValueError(
                f"Invalid lora_A shape for {st.layer_name!r}: got {a.shape}, "
                f"expected ({r}, {st.in_features})"
            )
        if b.shape != (st.out_features, r):
            raise ValueError(
                f"Invalid lora_B shape for {st.layer_name!r}: got {b.shape}, "
                f"expected ({st.out_features}, {r})"
            )

        # Enforce FP16 / FP32 pinned slot bank precision
        target_dtype = dtype
        if target_dtype is not None:
            if target_dtype not in (mx.float16, mx.float32):
                raise ValueError(
                    f"HotSwapLoRALinear slot dtype must be float16 or float32, "
                    f"got {target_dtype}"
                )
            if a.dtype != target_dtype:
                a = a.astype(target_dtype)
            if b.dtype != target_dtype:
                b = b.astype(target_dtype)
        else:
            if a.dtype not in (mx.float16, mx.float32):
                a = a.astype(mx.float16)
            if b.dtype not in (mx.float16, mx.float32):
                b = b.astype(mx.float16)

        scale = float(alpha) / float(r)
        a_t = mx.transpose(a)
        b_t = mx.transpose(b)
        st.slot_bank[slot_id] = (a, b, scale)
        st.fast_bank[slot_id] = (a, b, a_t, b_t, scale)

        if st.active_slot == slot_id:
            st.active_fast = st.fast_bank[slot_id]

        if eval_immediately:
            mx.eval(a, b)
        return a, b

    def unload_slot(self, slot: AdapterSlot | int | str) -> None:
        """Remove `slot` from the pinned bank; reverts to NONE if currently active."""
        slot_id = AdapterSlot.coerce(slot)
        st = self._state
        st.slot_bank.pop(slot_id, None)
        st.fast_bank.pop(slot_id, None)
        if st.active_slot == slot_id:
            st.active_slot = AdapterSlot.NONE
            st.active_fast = None

    def set_active_slot(self, slot: AdapterSlot | int | str) -> None:
        """O(1) pointer flip selecting active adapter slot (zero tensor copy)."""
        slot_id = slot if isinstance(slot, AdapterSlot) else AdapterSlot.coerce(slot)
        st = self._state
        st.active_slot = slot_id
        if slot_id == AdapterSlot.NONE:
            st.active_fast = None
        else:
            st.active_fast = st.fast_bank.get(slot_id)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        entry = self._state.active_fast
        if entry is None:
            return y

        _, _, a_t, b_t, scale = entry
        if x.dtype == a_t.dtype and a_t.dtype == b_t.dtype:
            delta = scale * ((x @ a_t) @ b_t)
        else:
            compute_dtype = (
                mx.float32
                if mx.float32 in (x.dtype, a_t.dtype, b_t.dtype)
                else x.dtype
            )
            xc = x if x.dtype == compute_dtype else x.astype(compute_dtype)
            ac = a_t if a_t.dtype == compute_dtype else a_t.astype(compute_dtype)
            bc = b_t if b_t.dtype == compute_dtype else b_t.astype(compute_dtype)
            delta = scale * ((xc @ ac) @ bc)

        if delta.dtype != y.dtype:
            delta = delta.astype(y.dtype)
        return y + delta

    def forward(self, x: mx.array) -> mx.array:
        """Alias for `__call__` matching spec terminology."""
        return self.__call__(x)


# ---------------------------------------------------------------------------
# Namespace-Isolated KV-Cache Pool (`NamespaceKVCachePool`)
# ---------------------------------------------------------------------------


class NamespaceKVCachePool:
    """Strictly isolated KV-cache pool partitioned by `kv_namespace`.

    Guarantees that switching `AdapterSlot.NONE <-> AdapterSlot.THINK_PRM`
    (`"gen" <-> "prm"`) NEVER overwrites, corrupts, aliases, or evicts the active
    `"gen"` conversation KV cache.
    """

    def __init__(
        self,
        num_layers: int = 1,
        *,
        cache_factory: Callable[[], Any] | None = None,
        step: int = 256,
        initial_namespace: KVNamespace = "gen",
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self._validate_namespace(initial_namespace)
        self._num_layers = int(num_layers)
        self._step = int(step)
        self._cache_factory: Callable[[], Any] = (
            cache_factory
            if cache_factory is not None
            else (lambda: RollbackKVCache(step=self._step))
        )
        self._pools: dict[KVNamespace, list[Any]] = {}
        self._active_namespace: KVNamespace = initial_namespace
        self._switch_count: int = 0

    @staticmethod
    def _validate_namespace(ns: str) -> KVNamespace:
        if ns not in VALID_KV_NAMESPACES:
            raise ValueError(
                f"Invalid kv_namespace {ns!r}; expected one of {VALID_KV_NAMESPACES}"
            )
        return ns  # type: ignore[return-value]

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def active_namespace(self) -> KVNamespace:
        return self._active_namespace

    @property
    def switch_count(self) -> int:
        return self._switch_count

    @property
    def allocated_namespaces(self) -> tuple[KVNamespace, ...]:
        return tuple(self._pools.keys())

    def get_cache(self, kv_namespace: KVNamespace) -> list[Any]:
        """Return the dedicated per-layer KV cache list for `kv_namespace`."""
        ns = self._validate_namespace(kv_namespace)
        pool = self._pools.get(ns)
        if pool is None:
            pool = [self._cache_factory() for _ in range(self._num_layers)]
            self._pools[ns] = pool
        return pool

    def active_cache(self) -> list[Any]:
        """Return the KV cache list for the currently active namespace."""
        return self.get_cache(self._active_namespace)

    def switch_namespace(self, kv_namespace: KVNamespace) -> list[Any]:
        """O(1) active namespace switch without touching any other namespace's cache."""
        ns = self._validate_namespace(kv_namespace)
        if ns != self._active_namespace:
            self._active_namespace = ns
            self._switch_count += 1
        return self.get_cache(ns)

    def reset_namespace(self, kv_namespace: KVNamespace) -> None:
        """Reset ONLY `kv_namespace` with fresh caches, leaving all other namespaces intact."""
        ns = self._validate_namespace(kv_namespace)
        self._pools[ns] = [self._cache_factory() for _ in range(self._num_layers)]

    def assert_isolated(
        self, ns_a: KVNamespace, ns_b: KVNamespace
    ) -> bool:
        """Verify zero shared cache objects or key/value MLX buffers across namespaces."""
        a = self._validate_namespace(ns_a)
        b = self._validate_namespace(ns_b)
        if a == b:
            return True
        pool_a = self._pools.get(a)
        pool_b = self._pools.get(b)
        if pool_a is None or pool_b is None:
            return True
        if pool_a is pool_b:
            return False
        for ca, cb in zip(pool_a, pool_b, strict=True):
            if ca is cb:
                return False
            ka = getattr(ca, "keys", None)
            kb = getattr(cb, "keys", None)
            if ka is not None and kb is not None and ka is kb:
                return False
            va = getattr(ca, "values", None)
            vb = getattr(cb, "values", None)
            if va is not None and vb is not None and va is vb:
                return False
        return True

    def snapshot_fingerprint(self, kv_namespace: KVNamespace) -> dict[str, Any]:
        """Compute exact per-layer SHA-256 content fingerprint of live KV state."""
        ns = self._validate_namespace(kv_namespace)
        pool = self._pools.get(ns)
        if pool is None:
            return {"namespace": ns, "allocated": False, "layers": []}

        layers: list[dict[str, Any]] = []
        for idx, cache in enumerate(pool):
            offset = int(getattr(cache, "offset", 0))
            if offset == 0 or getattr(cache, "keys", None) is None:
                layers.append(
                    {
                        "layer": idx,
                        "offset": 0,
                        "k_sha256": "",
                        "v_sha256": "",
                        "k_shape": None,
                        "v_shape": None,
                    }
                )
                continue
            k, v = cache.keys_and_values()
            mx.eval(k, v)
            k_np = np.ascontiguousarray(np.array(k))
            v_np = np.ascontiguousarray(np.array(v))
            layers.append(
                {
                    "layer": idx,
                    "offset": offset,
                    "k_sha256": hashlib.sha256(k_np.tobytes()).hexdigest(),
                    "v_sha256": hashlib.sha256(v_np.tobytes()).hexdigest(),
                    "k_shape": list(k.shape),
                    "v_shape": list(v.shape),
                }
            )
        return {"namespace": ns, "allocated": True, "layers": layers}


# ---------------------------------------------------------------------------
# LoRA Key Normalization Helpers (PEFT + Breakout + MLX-LM Compatible)
# ---------------------------------------------------------------------------

_LORA_KEY_PATTERN = re.compile(
    r"^(?:base_model\.model\.)?(?P<module>.+?)\."
    r"(?P<part>lora_[ABab])(?:\.[^.]+)?(?:\.weight)?$"
)


def _parse_lora_weight_dict(
    weights: dict[str, mx.array],
) -> dict[str, dict[str, mx.array]]:
    """Group flat LoRA tensor dict into `{module_path: {'A': mx.array, 'B': mx.array}}`."""
    grouped: dict[str, dict[str, mx.array]] = {}
    for raw_key, tensor in weights.items():
        m = _LORA_KEY_PATTERN.match(str(raw_key))
        if m is None:
            continue
        mod_path = m.group("module")
        part_raw = m.group("part")
        part = "A" if part_raw.endswith(("A", "a")) else "B"
        grouped.setdefault(mod_path, {})[part] = tensor
    return grouped


def _resolve_module_path(
    weight_path: str, wrapped_layers: dict[str, HotSwapLoRALinear]
) -> str | None:
    """Resolve a LoRA checkpoint key path against attached wrapped layer paths."""
    if weight_path in wrapped_layers:
        return weight_path
    if weight_path.startswith("model."):
        stripped = weight_path[len("model.") :]
        if stripped in wrapped_layers:
            return stripped
    else:
        prefixed = f"model.{weight_path}"
        if prefixed in wrapped_layers:
            return prefixed
    return None


def _infer_num_layers(model: nn.Module, wrapped_paths: Sequence[str]) -> int:
    """Infer decoder layer count for `NamespaceKVCachePool` initialization."""
    for holder in (model, getattr(model, "model", None)):
        if holder is None:
            continue
        layers = getattr(holder, "layers", None)
        if isinstance(layers, (list, tuple)) and len(layers) > 0:
            return len(layers)
    max_idx = -1
    for path in wrapped_paths:
        m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", path)
        if m is not None:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1 if max_idx >= 0 else 1


# ---------------------------------------------------------------------------
# Dual-Adapter Hot-Swap Manager (`DualAdapterManager`)
# ---------------------------------------------------------------------------


class DualAdapterManager:
    """Orchestrates zero-copy LoRA hot-swapping & namespace-isolated KV caches."""

    def __init__(
        self,
        *,
        kv_pool: NamespaceKVCachePool | None = None,
        num_layers: int | None = None,
        kv_step: int = 256,
    ) -> None:
        self._model: nn.Module | None = None
        self._wrapped_layers: dict[str, HotSwapLoRALinear] = {}
        self._wrapped_list: list[HotSwapLoRALinear] = []
        self._active_slot: AdapterSlot = AdapterSlot.NONE
        self._loaded_slots: dict[AdapterSlot, dict[str, Any]] = {}
        self._kv_step = int(kv_step)
        if kv_pool is not None:
            self.kv_pool: NamespaceKVCachePool = kv_pool
        elif num_layers is not None:
            self.kv_pool = NamespaceKVCachePool(
                num_layers=num_layers, step=self._kv_step
            )
        else:
            self.kv_pool = NamespaceKVCachePool(num_layers=1, step=self._kv_step)
            self._kv_pool_auto_sized = True
            return
        self._kv_pool_auto_sized = False

    @property
    def active_slot(self) -> AdapterSlot:
        return self._active_slot

    @property
    def active_kv_namespace(self) -> KVNamespace:
        return self.kv_pool.active_namespace

    @property
    def wrapped_layers(self) -> dict[str, HotSwapLoRALinear]:
        return dict(self._wrapped_layers)

    @property
    def loaded_slots(self) -> dict[AdapterSlot, dict[str, Any]]:
        return {k: dict(v) for k, v in self._loaded_slots.items()}

    def attach(
        self,
        model: nn.Module,
        target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    ) -> int:
        """Wrap matching model projections in `HotSwapLoRALinear` in place (zero copy)."""
        targets = frozenset(target_modules)
        wrapped: dict[str, HotSwapLoRALinear] = {}

        def _should_wrap(leaf_name: str, full_path: str) -> bool:
            return (
                leaf_name in targets
                or full_path in targets
                or any(full_path.endswith(f".{t}") for t in targets)
            )

        def _wrap_leaf(
            layer: nn.Module, leaf_name: str, full_path: str
        ) -> nn.Module:
            if not _should_wrap(leaf_name, full_path):
                return layer
            if isinstance(layer, HotSwapLoRALinear):
                wrapped[full_path] = layer
                return layer
            if isinstance(layer, _WRAPPABLE_BASE_TYPES):
                wrapper = HotSwapLoRALinear(layer, layer_name=full_path)
                wrapped[full_path] = wrapper
                return wrapper
            return layer

        def _walk(mod: nn.Module, prefix: str) -> None:
            for k, v in list(mod.children().items()):
                path = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (HotSwapLoRALinear, *_WRAPPABLE_BASE_TYPES)):
                    new_mod = _wrap_leaf(v, k, path)
                    if new_mod is not v:
                        setattr(mod, k, new_mod)
                elif isinstance(v, nn.Module):
                    _walk(v, path)
                elif isinstance(v, list):
                    for idx, item in enumerate(v):
                        item_path = f"{path}.{idx}"
                        if isinstance(
                            item, (HotSwapLoRALinear, *_WRAPPABLE_BASE_TYPES)
                        ):
                            new_item = _wrap_leaf(item, str(idx), item_path)
                            if new_item is not item:
                                v[idx] = new_item
                        elif isinstance(item, nn.Module):
                            _walk(item, item_path)
                elif isinstance(v, dict):
                    for dk, item in list(v.items()):
                        item_path = f"{path}.{dk}"
                        if isinstance(
                            item, (HotSwapLoRALinear, *_WRAPPABLE_BASE_TYPES)
                        ):
                            new_item = _wrap_leaf(item, str(dk), item_path)
                            if new_item is not item:
                                v[dk] = new_item
                        elif isinstance(item, nn.Module):
                            _walk(item, item_path)

        _walk(model, "")
        self._model = model
        self._wrapped_layers = wrapped
        self._wrapped_list = list(wrapped.values())
        self._active_slot = AdapterSlot.NONE

        if self._kv_pool_auto_sized:
            inferred_layers = _infer_num_layers(model, list(wrapped.keys()))
            self.kv_pool = NamespaceKVCachePool(
                num_layers=inferred_layers, step=self._kv_step
            )
            self._kv_pool_auto_sized = False

        return len(self._wrapped_list)

    def load_slot(
        self,
        slot: AdapterSlot | int | str,
        weights: dict[str, mx.array] | str | Path,
        alpha: float,
        rank: int,
        *,
        dtype: mx.Dtype | None = None,
    ) -> dict[str, Any]:
        """Load LoRA weights (dict or safetensors path) into pinned `slot` (<5 ms)."""
        slot_id = AdapterSlot.coerce(slot)
        if slot_id == AdapterSlot.NONE:
            raise ValueError("Cannot load LoRA weights into AdapterSlot.NONE")
        if not self._wrapped_layers:
            raise RuntimeError(
                "DualAdapterManager has no attached layers; call attach(model) first"
            )

        t0 = time.perf_counter_ns()
        if isinstance(weights, (str, Path)):
            loaded_raw = mx.load(str(weights))
            if not isinstance(loaded_raw, dict):
                raise ValueError(
                    f"Expected safetensors weight dict from {weights}, "
                    f"got {type(loaded_raw).__name__}"
                )
            weight_dict: dict[str, mx.array] = {
                str(k): v for k, v in loaded_raw.items()
            }
        else:
            weight_dict = weights

        grouped = _parse_lora_weight_dict(weight_dict)
        arrays_to_pin: list[mx.array] = []
        matched = 0
        unmatched_keys: list[str] = []

        for wpath, pair in grouped.items():
            if "A" not in pair or "B" not in pair:
                raise ValueError(
                    f"Incomplete LoRA pair for module {wpath!r}: "
                    f"found parts {sorted(pair.keys())}"
                )
            resolved = _resolve_module_path(wpath, self._wrapped_layers)
            if resolved is None:
                unmatched_keys.append(wpath)
                continue
            wrapper = self._wrapped_layers[resolved]
            a_arr, b_arr = wrapper.load_slot(
                slot_id,
                pair["A"],
                pair["B"],
                alpha=alpha,
                rank=rank,
                dtype=dtype,
                eval_immediately=False,
            )
            arrays_to_pin.append(a_arr)
            arrays_to_pin.append(b_arr)
            matched += 1

        if matched == 0:
            raise ValueError(
                f"Zero LoRA weight pairs matched attached layers "
                f"(attached={list(self._wrapped_layers.keys())[:5]}, "
                f"provided={list(grouped.keys())[:5]})"
            )

        # Single batched Metal eval to pin slot tensors once at load time
        mx.eval(*arrays_to_pin)
        load_ms = (time.perf_counter_ns() - t0) / 1e6

        meta = {
            "slot": slot_id,
            "rank": int(rank),
            "alpha": float(alpha),
            "scale": float(alpha) / float(rank),
            "matched_layers": matched,
            "total_wrapped_layers": len(self._wrapped_list),
            "unmatched_keys": unmatched_keys,
            "load_ms": round(load_ms, 4),
        }
        self._loaded_slots[slot_id] = meta
        return meta

    def unload_slot(self, slot: AdapterSlot | int | str) -> None:
        """Remove a loaded adapter slot from all wrapped layers."""
        slot_id = AdapterSlot.coerce(slot)
        if self._active_slot == slot_id:
            self.set_active_slot(AdapterSlot.NONE)
        for wrapper in self._wrapped_list:
            wrapper.unload_slot(slot_id)
        self._loaded_slots.pop(slot_id, None)

    def set_active_slot(
        self,
        slot: AdapterSlot | int | str,
        *,
        kv_namespace: KVNamespace | None = None,
    ) -> AdapterSlot:
        """O(1) pointer flip across all wrapped layers (`<0.1 ms`, SLA `<7.0 ms`).

        Automatically isolates KV caches via `self.kv_pool` (`NONE -> "gen"`,
        `THINK_PRM -> "prm"`, `SLEEP_DELTA -> "sleep"` unless explicitly overridden).
        """
        slot_id = slot if isinstance(slot, AdapterSlot) else AdapterSlot.coerce(slot)
        prev_slot = self._active_slot

        if slot_id == AdapterSlot.NONE:
            for wrapper in self._wrapped_list:
                st = wrapper._state
                st.active_slot = AdapterSlot.NONE
                st.active_fast = None
        else:
            for wrapper in self._wrapped_list:
                st = wrapper._state
                st.active_slot = slot_id
                st.active_fast = st.fast_bank.get(slot_id)

        self._active_slot = slot_id
        target_ns = (
            kv_namespace
            if kv_namespace is not None
            else SLOT_TO_NAMESPACE[slot_id]
        )
        self.kv_pool.switch_namespace(target_ns)
        return prev_slot

    @contextmanager
    def use_slot(
        self,
        slot: AdapterSlot | int | str,
        *,
        kv_namespace: KVNamespace | None = None,
    ) -> Iterator[AdapterSlot]:
        """Context manager temporarily activating `slot` and restoring prior slot & KV namespace."""
        prev_slot = self._active_slot
        prev_ns = self.kv_pool.active_namespace
        self.set_active_slot(slot, kv_namespace=kv_namespace)
        try:
            yield self._active_slot
        finally:
            self.set_active_slot(prev_slot, kv_namespace=prev_ns)

    def verify_hotswap_sla(
        self,
        n_toggles: int = 100,
        *,
        target_slot: AdapterSlot = AdapterSlot.THINK_PRM,
        sla_ms: float = HOTSWAP_SLA_MS,
        warmup: int = 10,
    ) -> dict[str, Any]:
        """Benchmark `n_toggles` consecutive `NONE <-> target_slot` swaps and report SLA metrics."""
        if n_toggles <= 0:
            raise ValueError(f"n_toggles must be positive, got {n_toggles}")

        saved_slot = self._active_slot
        saved_ns = self.kv_pool.active_namespace

        try:
            # Ensure clean start in NONE
            self.set_active_slot(AdapterSlot.NONE)
            for _ in range(max(0, int(warmup))):
                self.set_active_slot(target_slot)
                self.set_active_slot(AdapterSlot.NONE)

            latencies_ms: list[float] = []
            cur = AdapterSlot.NONE
            for _ in range(int(n_toggles)):
                nxt = target_slot if cur == AdapterSlot.NONE else AdapterSlot.NONE
                t0 = time.perf_counter_ns()
                self.set_active_slot(nxt)
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                latencies_ms.append(elapsed_ms)
                cur = nxt

            latencies_ms.sort()

            def _percentile(sorted_vals: list[float], pct: float) -> float:
                if len(sorted_vals) == 1:
                    return sorted_vals[0]
                pos = (pct / 100.0) * (len(sorted_vals) - 1)
                lo = math.floor(pos)
                hi = math.ceil(pos)
                if lo == hi:
                    return sorted_vals[lo]
                frac = pos - lo
                return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

            median_ms = _percentile(latencies_ms, 50.0)
            p95_ms = _percentile(latencies_ms, 95.0)
            p99_ms = _percentile(latencies_ms, 99.0)
            mean_ms = sum(latencies_ms) / len(latencies_ms)

            return {
                "n_toggles": int(n_toggles),
                "wrapped_layers": len(self._wrapped_list),
                "target_slot": target_slot.name,
                "sla_ms": float(sla_ms),
                "min_ms": round(latencies_ms[0], 6),
                "median_ms": round(median_ms, 6),
                "mean_ms": round(mean_ms, 6),
                "p95_ms": round(p95_ms, 6),
                "p99_ms": round(p99_ms, 6),
                "max_ms": round(latencies_ms[-1], 6),
                "passed": bool(median_ms < sla_ms and p99_ms < sla_ms),
            }
        finally:
            self.set_active_slot(saved_slot, kv_namespace=saved_ns)
