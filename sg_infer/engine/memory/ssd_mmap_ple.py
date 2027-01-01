"""Primitive 2.3: SSD `mmap` Page-Prefetch & `madvise` PLE Engine.

Implements deterministic O(1) SplitMix64 N-gram bucket hashing, 16 KB page-aligned
read-only `mmap` table access with immediate `MADV_RANDOM`, an overlapped
background thread issuing `MADV_WILLNEED` page prefetching in parallel with GPU
layers `0..L1-1`, bounded LRU page-cache watermark eviction via batched
`MADV_FREE` (macOS `0x5`) / `MADV_DONTNEED`, and `CausalPLEGate` preserving
bit-identical cached vs uncached causal Conv1d + N-gram prefix continuity.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import mmap
import os
import queue
import resource
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# Apple Silicon VM page boundary (16 KiB).
PAGE_SIZE: int = 16384
_PAGE_SHIFT: int = 14  # 1 << 14 == 16384

# POSIX / Darwin madvise constants (exact fallback values if omitted by stdlib).
MADV_RANDOM: int = getattr(mmap, "MADV_RANDOM", 1)
MADV_WILLNEED: int = getattr(mmap, "MADV_WILLNEED", 3)
MADV_DONTNEED: int = getattr(mmap, "MADV_DONTNEED", 4)
MADV_FREE: int = getattr(mmap, "MADV_FREE", 5)

# Deterministic 64-bit odd SplitMix64 constants matching breakout/memory/engram_ple.py.
_HASH_SEEDS: tuple[int, ...] = (
    0x9E3779B97F4A7C15,
    0xBF58476D1CE4E5B9,
    0x94D049BB133111EB,
    0xD6E8FEB86659FD93,
    0xA5A3564E27F8862D,
    0x3C6EF372FE94F82B,
    0xBB67AE8584CAA73B,
    0x510E527FADE682D1,
    0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B,
    0x5BE0CD19137E2179,
    0x428A2F98D728AE22,
)
_POS_MULTS: tuple[int, ...] = (
    0xFF51AFD7ED558CCD,
    0xC4CEB9FE1A85EC53,
    0x9E3779B185EBCA87,
    0xC2B2AE3D27D4EB4F,
)

_LIBC_MADVISE: Any | None = None
try:
    _libc = ctypes.CDLL(None)
    _fn = _libc.madvise
    _fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _fn.restype = ctypes.c_int
    _LIBC_MADVISE = _fn
except (OSError, AttributeError):  # pragma: no cover
    _LIBC_MADVISE = None


def align_up_page(n_bytes: int, page_size: int = PAGE_SIZE) -> int:
    """Round `n_bytes` up to an exact multiple of `page_size` (16 KB)."""
    if n_bytes <= 0:
        return page_size
    return ((int(n_bytes) + page_size - 1) // page_size) * page_size


def get_process_rss_bytes() -> int:
    """Return current process Resident Set Size (RSS) in bytes."""
    if psutil is not None:
        return int(psutil.Process(os.getpid()).memory_info().rss)
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru if sys.platform == "darwin" else ru * 1024)


@dataclass
class PLETableConfig:
    """Configuration for a 16 KB page-aligned SSD `mmap` PLE N-gram table."""

    orders: tuple[int, ...] = (2, 3)
    heads_per_order: int = 2
    buckets_per_head: int = 131071  # prime bucket count reduces aliasing
    head_dim: int = 64
    table_dtype: str = "float16"  # "float16" | "float32"
    pad_token_id: int | None = None
    init_std: float = 0.02
    page_size: int = PAGE_SIZE

    def __post_init__(self) -> None:
        self.orders = tuple(int(o) for o in self.orders)
        if not self.orders or any(o < 1 for o in self.orders):
            raise ValueError(f"orders must be positive integers, got {self.orders}")
        if self.heads_per_order < 1 or self.buckets_per_head < 1 or self.head_dim < 1:
            raise ValueError("heads_per_order, buckets_per_head, and head_dim must be >= 1")
        if self.table_dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported table_dtype={self.table_dtype!r}")
        if self.page_size < 4096 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of 2 >= 4096, got {self.page_size}")

    @property
    def total_heads(self) -> int:
        return len(self.orders) * self.heads_per_order

    @property
    def total_rows(self) -> int:
        return self.total_heads * self.buckets_per_head

    @property
    def embed_dim(self) -> int:
        return self.total_heads * self.head_dim

    @property
    def max_ngram(self) -> int:
        return max(self.orders)

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(np.float16 if self.table_dtype == "float16" else np.float32)

    @property
    def row_bytes(self) -> int:
        return int(self.head_dim * self.numpy_dtype.itemsize)

    @property
    def raw_bytes(self) -> int:
        return int(self.total_rows * self.row_bytes)

    @property
    def aligned_bytes(self) -> int:
        return align_up_page(self.raw_bytes, self.page_size)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["orders"] = list(self.orders)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PLETableConfig:
        kw = dict(data)
        kw["orders"] = tuple(int(x) for x in kw["orders"])
        return cls(**kw)


def compute_ngram_buckets(
    token_ids: np.ndarray | mx.array | list[Any],
    orders: tuple[int, ...] = (2, 3),
    heads_per_order: int = 2,
    buckets_per_head: int = 131071,
    prefix_tokens: np.ndarray | mx.array | None = None,
    *,
    pad_token_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact deterministic O(1) SplitMix64 multi-head N-gram bucket IDs.

    Preserves exact causal prefix continuity across KV-cached decode steps when
    feeding each step's returned `next_prefix` as the subsequent step's
    `prefix_tokens` (`[B, max_ngram - 1]`).

    Args:
        token_ids: int token sequence of shape `(B, T)` (or 1D `(T,)`, promoted to `(1, T)`).
        orders: N-gram orders (e.g., `(2, 3)`).
        heads_per_order: Number of independent SplitMix64 hash heads per N-gram order.
        buckets_per_head: Bucket capacity per hash head (prime recommended).
        prefix_tokens: Optional shifted prefix buffer of shape `(B, max_ngram - 1)` returned
            by the previous call's `next_prefix` during cached autoregressive decode.
        pad_token_id: Optional padding token ID masked to sentinel `0`.

    Returns:
        flat_ids: int64 array of shape `(B, T, total_heads)` indexing into
            `(total_heads * buckets_per_head, head_dim)`.
        next_prefix: int64 array of shape `(B, max_ngram - 1)` for the next decode step.
        non_pad_mask: bool array of shape `(B, T)` marking active non-pad positions.
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim == 1:
        ids = ids[None, :]
    elif ids.ndim != 2:
        raise ValueError(f"Expected 1D or 2D token_ids, got shape {ids.shape}")

    bsz, seq_len = ids.shape
    orders_t = tuple(int(o) for o in orders)
    if not orders_t or any(o < 1 for o in orders_t):
        raise ValueError(f"orders must contain positive integers, got {orders_t}")
    max_ngram = max(orders_t)
    pref_len = max_ngram - 1

    if pad_token_id is not None:
        non_pad_mask = ids != int(pad_token_id)
        clean_ids = np.where(non_pad_mask, ids + 1, 0).astype(np.uint64)
    else:
        non_pad_mask = np.ones((bsz, seq_len), dtype=bool)
        clean_ids = (ids + 1).astype(np.uint64)

    if pref_len > 0:
        if prefix_tokens is None:
            pref = np.zeros((bsz, pref_len), dtype=np.uint64)
        else:
            pref_arr = np.asarray(prefix_tokens, dtype=np.uint64)
            if pref_arr.ndim == 1 and bsz == 1:
                pref_arr = pref_arr[None, :]
            if pref_arr.shape != (bsz, pref_len):
                raise ValueError(
                    f"prefix_tokens shape {pref_arr.shape} does not match expected {(bsz, pref_len)}"
                )
            pref = pref_arr
        full = np.concatenate([pref, clean_ids], axis=1)  # (B, pref_len + T)
        next_prefix = full[:, -pref_len:].astype(np.int64)
    else:
        full = clean_ids
        next_prefix = np.zeros((bsz, 0), dtype=np.int64)

    total_heads = len(orders_t) * int(heads_per_order)
    flat_ids = np.empty((bsz, seq_len, total_heads), dtype=np.int64)
    buckets_u64 = np.uint64(buckets_per_head)
    c_mix1 = np.uint64(0xBF58476D1CE4E5B9)
    c_mix2 = np.uint64(0x94D049BB133111EB)
    c_add = np.uint64(0x9E3779B97F4A7C15)

    head_idx = 0
    with np.errstate(over="ignore"):
        for order in orders_t:
            for h in range(int(heads_per_order)):
                seed = np.uint64(_HASH_SEEDS[head_idx % len(_HASH_SEEDS)]) ^ np.uint64(
                    (order * 0x517CC1B727220A95 + h * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
                )
                acc = np.full((bsz, seq_len), seed, dtype=np.uint64)
                for offset in range(order):
                    start = pref_len - offset
                    tok = full[:, start : start + seq_len]
                    mult = np.uint64(_POS_MULTS[offset % len(_POS_MULTS)])
                    acc = (acc ^ (tok + c_add)) * mult
                    acc ^= acc >> np.uint64(30)
                acc = (acc ^ (acc >> np.uint64(30))) * c_mix1
                acc = (acc ^ (acc >> np.uint64(27))) * c_mix2
                acc ^= acc >> np.uint64(31)
                bucket = (acc % buckets_u64).astype(np.int64)
                flat_ids[:, :, head_idx] = head_idx * int(buckets_per_head) + bucket
                head_idx += 1

    return flat_ids, next_prefix, non_pad_mask


@dataclass
class PrefetchTicket:
    """Handle returned by `SSDMmapPLETable.prefetch_for_tokens` for optional sync/inspection."""

    done: threading.Event = field(default_factory=threading.Event)
    unique_pages: int = 0
    madvise_calls: int = 0
    elapsed_us: float = 0.0
    error: BaseException | None = None

    def wait(self, timeout: float | None = 5.0) -> bool:
        ok = self.done.wait(timeout=timeout)
        if self.error is not None:
            raise self.error
        return ok


@dataclass
class MmapTelemetry:
    """Live telemetry counters for `SSDMmapPLETable`."""

    madvise_random_applied: bool = False
    madvise_willneed_calls: int = 0
    madvise_willneed_pages: int = 0
    madvise_evict_calls: int = 0
    madvise_evicted_pages: int = 0
    madvise_errors: int = 0
    eviction_advice_used: int = MADV_FREE if sys.platform == "darwin" else MADV_DONTNEED
    prefetch_jobs_completed: int = 0
    lookup_calls: int = 0
    lookup_tokens: int = 0


def _coalesce_page_runs(sorted_pages: np.ndarray, page_size: int) -> list[tuple[int, int]]:
    """Coalesce sorted 1D page indices into contiguous `(byte_offset, byte_length)` runs."""
    n = int(sorted_pages.size)
    if n == 0:
        return []
    if n == 1:
        return [(int(sorted_pages[0]) * page_size, page_size)]
    diffs = np.diff(sorted_pages)
    breaks = np.flatnonzero(diffs != 1)
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks + 1
    ends[:-1] = breaks
    ends[-1] = n - 1
    runs: list[tuple[int, int]] = []
    for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=True):
        p_start = int(sorted_pages[s_idx])
        p_count = int(sorted_pages[e_idx]) - p_start + 1
        runs.append((p_start * page_size, p_count * page_size))
    return runs


class SSDMmapPLETable:
    """Read-only 16 KB page-aligned SSD `mmap` PLE embedding table with async prefetch & LRU eviction.

    - Opens `engram_table.mmap` via `os.open(O_RDONLY)` + `mmap(PROT_READ, MAP_SHARED)`.
    - Immediately issues `madvise(MADV_RANDOM)` to prevent APFS/VFS sequential read-ahead bloat.
    - Runs a dedicated lightweight background worker thread for overlapped `MADV_WILLNEED`
      page prefetching (`prefetch_for_tokens`) in parallel with GPU execution.
    - Enforces a bounded resident page-cache watermark (`max_rss_bytes`), issuing batched
      `MADV_FREE` (macOS `0x5`) / `MADV_DONTNEED` on cold LRU page regions when exceeded.
    """

    DATA_FILE = "engram_table.mmap"
    META_FILE = "engram_meta.json"

    def __init__(
        self,
        table_path: str | Path,
        config: PLETableConfig | None = None,
        *,
        max_rss_bytes: int = 64 * 1024 * 1024,
        evict_target_ratio: float = 0.75,
        enable_async_prefetch: bool = True,
        use_ctypes_madvise: bool = False,
    ) -> None:
        raw_path = Path(table_path)
        if raw_path.is_dir():
            self.table_dir = raw_path
            self.data_path = raw_path / self.DATA_FILE
            self.meta_path = raw_path / self.META_FILE
        else:
            self.table_dir = raw_path.parent
            self.data_path = raw_path
            self.meta_path = raw_path.parent / self.META_FILE

        if config is None:
            if not self.meta_path.exists():
                raise FileNotFoundError(
                    f"PLETableConfig not provided and metadata file missing at {self.meta_path}"
                )
            raw_meta = json.loads(self.meta_path.read_text())
            config = PLETableConfig.from_dict(raw_meta["config"])
        self.config = config

        if not self.data_path.exists():
            raise FileNotFoundError(f"Missing SSD mmap table at {self.data_path}")

        file_size = int(self.data_path.stat().st_size)
        if file_size < self.config.raw_bytes:
            raise ValueError(
                f"Table file {self.data_path} size ({file_size}) < required raw_bytes ({self.config.raw_bytes})"
            )
        if file_size % self.config.page_size != 0:
            raise ValueError(
                f"Table file {self.data_path} size ({file_size}) is not aligned to {self.config.page_size} bytes"
            )

        self.file_bytes = file_size
        self.page_size = int(self.config.page_size)
        self._page_shift = int(round(math.log2(self.page_size)))
        self.num_pages = self.file_bytes // self.page_size
        self.shape = (self.config.total_rows, self.config.head_dim)
        self.dtype = self.config.numpy_dtype
        self._row_bytes = self.config.row_bytes
        self._rows_per_page_shift: int | None = (
            int(round(math.log2(self.page_size // self._row_bytes)))
            if (self.page_size % self._row_bytes == 0 and ((self.page_size // self._row_bytes) & ((self.page_size // self._row_bytes) - 1)) == 0)
            else None
        )

        self.max_rss_bytes = max(self.page_size, int(max_rss_bytes))
        self.max_resident_pages = max(1, self.max_rss_bytes // self.page_size)
        self.evict_target_ratio = min(0.95, max(0.25, float(evict_target_ratio)))
        self._use_ctypes_madvise = bool(use_ctypes_madvise)
        self._evict_advice = MADV_FREE if sys.platform == "darwin" else MADV_DONTNEED

        self.telemetry = MmapTelemetry(eviction_advice_used=self._evict_advice)
        self._lock = threading.RLock()
        self._closed = False

        # Open strictly O_RDONLY + PROT_READ | MAP_SHARED and immediately issue MADV_RANDOM.
        self._fd = os.open(str(self.data_path), os.O_RDONLY)
        try:
            self._mm: mmap.mmap | None = mmap.mmap(
                self._fd,
                self.file_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ,
            )
            self._raw_u8 = np.frombuffer(self._mm, dtype=np.uint8, count=self.file_bytes)
            self._base_addr = int(self._raw_u8.__array_interface__["data"][0])
            self._view: np.ndarray | None = np.frombuffer(
                self._mm,
                dtype=self.dtype,
                count=self.config.total_rows * self.config.head_dim,
            ).reshape(self.shape)
            self._madvise_region(0, self.file_bytes, MADV_RANDOM)
            self.telemetry.madvise_random_applied = True
        except Exception:
            if getattr(self, "_mm", None) is not None:
                self._mm.close()
                self._mm = None
            os.close(self._fd)
            self._fd = -1
            raise

        # Compact C-speed LRU page timestamp table (8 bytes/page: 32 KB for 64 MB table).
        self._page_last_touch = np.zeros(self.num_pages, dtype=np.int64)
        self._touch_clock = 0
        self._touches_since_watermark_check = 0
        self._watermark_check_interval = max(32, self.max_resident_pages // 4)

        # Lightweight async prefetch worker thread.
        self._prefetch_queue: queue.Queue[
            tuple[np.ndarray, np.ndarray | None, PrefetchTicket] | None
        ] = queue.Queue(maxsize=32)
        self._worker: threading.Thread | None = None
        if enable_async_prefetch:
            self._worker = threading.Thread(
                target=self._prefetch_worker_loop,
                name="sg-ple-prefetch",
                daemon=True,
            )
            self._worker.start()

    @classmethod
    def write_table_file(
        cls,
        table_dir: str | Path,
        config: PLETableConfig,
        *,
        seed: int = 20261222,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Write a 16 KB page-aligned binary `engram_table.mmap` on SSD with < 2 MB scratch RAM."""
        tdir = Path(table_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        data_path = tdir / cls.DATA_FILE
        meta_path = tdir / cls.META_FILE

        rng = np.random.default_rng(seed)
        chunk_rows = 8192  # ~1 MB float16 / ~2 MB float32 scratch per chunk
        dtype = config.numpy_dtype
        std = np.float32(config.init_std)
        hasher = hashlib.sha256()

        written = 0
        with open(data_path, "wb") as f:
            for start in range(0, config.total_rows, chunk_rows):
                count = min(chunk_rows, config.total_rows - start)
                if std == 0.0:
                    block = np.zeros((count, config.head_dim), dtype=dtype)
                else:
                    block = (
                        rng.standard_normal(size=(count, config.head_dim), dtype=np.float32) * std
                    ).astype(dtype)
                raw = block.tobytes()
                f.write(raw)
                written += len(raw)
                hasher.update(raw[:4096])

            pad_bytes = config.aligned_bytes - written
            if pad_bytes > 0:
                f.write(b"\x00" * pad_bytes)
            f.flush()
            os.fsync(f.fileno())

        payload = {
            "config": config.to_dict(),
            "shape": [config.total_rows, config.head_dim],
            "dtype": str(dtype),
            "raw_bytes": config.raw_bytes,
            "aligned_bytes": config.aligned_bytes,
            "page_size": config.page_size,
            "sample_sha256": hasher.hexdigest(),
            "metadata": dict(metadata or {}),
        }
        meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return tdir

    @classmethod
    def create(
        cls,
        table_dir: str | Path,
        config: PLETableConfig,
        *,
        seed: int = 20261222,
        max_rss_bytes: int = 64 * 1024 * 1024,
        evict_target_ratio: float = 0.75,
        enable_async_prefetch: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> SSDMmapPLETable:
        """Create a 16 KB page-aligned binary `engram_table.mmap` on SSD without RSS spikes, then open it read-only."""
        tdir = cls.write_table_file(table_dir, config, seed=seed, metadata=metadata)
        return cls(
            tdir,
            config=config,
            max_rss_bytes=max_rss_bytes,
            evict_target_ratio=evict_target_ratio,
            enable_async_prefetch=enable_async_prefetch,
        )

    @property
    def base_address(self) -> int:
        """Virtual base address of the mmap region (16 KB page aligned)."""
        return self._base_addr

    @property
    def tracked_resident_pages(self) -> int:
        """Number of 16 KB pages currently marked resident in the LRU tracker."""
        with self._lock:
            return int(np.count_nonzero(self._page_last_touch))

    @property
    def tracked_resident_bytes(self) -> int:
        """Tracked resident page-cache bytes (`tracked_resident_pages * page_size`)."""
        return self.tracked_resident_pages * self.page_size

    def _madvise_region(self, offset: int, length: int, advice: int) -> int:
        """Issue 16 KB page-aligned `madvise` via `mmap.madvise` or `ctypes` `libc.madvise`."""
        if self._mm is None or self._closed or length <= 0:
            return 0
        aligned_off = (offset // self.page_size) * self.page_size
        end = min(self.file_bytes, align_up_page(offset + length, self.page_size))
        aligned_len = end - aligned_off
        if aligned_len <= 0:
            return 0

        if self._use_ctypes_madvise and _LIBC_MADVISE is not None:
            rc = int(_LIBC_MADVISE(ctypes.c_void_p(self._base_addr + aligned_off), ctypes.c_size_t(aligned_len), ctypes.c_int(advice)))
            if rc != 0:
                self.telemetry.madvise_errors += 1
            return rc

        try:
            self._mm.madvise(advice, aligned_off, aligned_len)
            return 0
        except OSError:
            if _LIBC_MADVISE is not None:
                rc = int(
                    _LIBC_MADVISE(
                        ctypes.c_void_p(self._base_addr + aligned_off),
                        ctypes.c_size_t(aligned_len),
                        ctypes.c_int(advice),
                    )
                )
                if rc != 0:
                    self.telemetry.madvise_errors += 1
                return rc
            self.telemetry.madvise_errors += 1
            return -1

    def _bucket_ids_to_pages(self, flat_ids: np.ndarray) -> np.ndarray:
        """Convert flat row indices into 16 KB page numbers in vectorized C."""
        flat = flat_ids.ravel()
        if self._rows_per_page_shift is not None:
            return np.right_shift(flat, self._rows_per_page_shift)
        return np.right_shift(flat * self._row_bytes, self._page_shift)

    def _record_pages_touched(self, pages: np.ndarray, *, check_watermark: bool = True) -> None:
        """Update vectorized LRU page timestamps and evict cold pages if over watermark."""
        if pages.size == 0:
            return
        with self._lock:
            if self._closed:
                return
            self._touch_clock += 1
            self._page_last_touch[pages] = self._touch_clock
            self._touches_since_watermark_check += int(pages.size)
            if check_watermark and self._touches_since_watermark_check >= self._watermark_check_interval:
                self._touches_since_watermark_check = 0
                self._evict_if_over_watermark_locked()

    def _evict_if_over_watermark_locked(self, *, force_dontneed: bool = False) -> int:
        resident = np.flatnonzero(self._page_last_touch)
        if resident.size <= self.max_resident_pages:
            return 0
        target = max(0, int(self.max_resident_pages * self.evict_target_ratio))
        return self._evict_pages_to_target_locked(resident, target, force_dontneed=force_dontneed)

    def _evict_pages_to_target_locked(
        self,
        resident: np.ndarray,
        target_pages: int,
        *,
        force_dontneed: bool = False,
    ) -> int:
        n_evict = int(resident.size) - int(target_pages)
        if n_evict <= 0 or self._mm is None or self._closed:
            return 0
        timestamps = self._page_last_touch[resident]
        if n_evict >= resident.size:
            victim_pages = resident
        else:
            part = np.argpartition(timestamps, n_evict - 1)[:n_evict]
            victim_pages = resident[part]
        victim_sorted = np.sort(victim_pages)
        runs = _coalesce_page_runs(victim_sorted, self.page_size)
        advice = MADV_DONTNEED if force_dontneed else self._evict_advice
        for off, length in runs:
            self._madvise_region(off, length, advice)
        self._page_last_touch[victim_sorted] = 0
        self.telemetry.madvise_evict_calls += len(runs)
        self.telemetry.madvise_evicted_pages += int(victim_sorted.size)
        return int(victim_sorted.size)

    def evict_cold_pages(
        self,
        target_pages: int | None = None,
        *,
        force_dontneed: bool = False,
    ) -> int:
        """Explicitly evict LRU cold pages down to `target_pages` (default `evict_target_ratio * max`)."""
        with self._lock:
            if self._closed:
                return 0
            resident = np.flatnonzero(self._page_last_touch)
            if target_pages is None:
                if resident.size <= self.max_resident_pages:
                    return 0
                target = max(0, int(self.max_resident_pages * self.evict_target_ratio))
            else:
                target = max(0, int(target_pages))
            return self._evict_pages_to_target_locked(resident, target, force_dontneed=force_dontneed)

    def _run_prefetch(
        self,
        token_ids: np.ndarray,
        prefix_tokens: np.ndarray | None,
    ) -> tuple[int, int]:
        """Compute unique 16 KB pages for `token_ids` and issue `MADV_WILLNEED`."""
        flat_ids, _, _ = compute_ngram_buckets(
            token_ids,
            orders=self.config.orders,
            heads_per_order=self.config.heads_per_order,
            buckets_per_head=self.config.buckets_per_head,
            prefix_tokens=prefix_tokens,
            pad_token_id=self.config.pad_token_id,
        )
        unique_pages = np.unique(self._bucket_ids_to_pages(flat_ids))
        runs = _coalesce_page_runs(unique_pages, self.page_size)
        with self._lock:
            if self._closed or self._mm is None:
                return 0, 0
            for off, length in runs:
                self._madvise_region(off, length, MADV_WILLNEED)
            self.telemetry.madvise_willneed_calls += len(runs)
            self.telemetry.madvise_willneed_pages += int(unique_pages.size)
            self.telemetry.prefetch_jobs_completed += 1
        self._record_pages_touched(unique_pages, check_watermark=True)
        return int(unique_pages.size), len(runs)

    def _prefetch_worker_loop(self) -> None:
        while True:
            item = self._prefetch_queue.get()
            if item is None:
                self._prefetch_queue.task_done()
                return
            token_ids, prefix_tokens, ticket = item
            t0 = time.perf_counter()
            try:
                n_pages, n_calls = self._run_prefetch(token_ids, prefix_tokens)
                ticket.unique_pages = n_pages
                ticket.madvise_calls = n_calls
                ticket.elapsed_us = (time.perf_counter() - t0) * 1e6
            except BaseException as exc:  # pragma: no cover
                ticket.error = exc
            finally:
                ticket.done.set()
                self._prefetch_queue.task_done()

    def prefetch_for_tokens(
        self,
        token_ids: np.ndarray | mx.array | list[Any],
        prefix_tokens: np.ndarray | mx.array | None = None,
    ) -> PrefetchTicket:
        """Schedule asynchronous `MADV_WILLNEED` page prefetching for `token_ids`.

        Runs in the background worker thread in parallel with GPU layers `0..L1-1`.
        If the table was initialized with `enable_async_prefetch=False`, executes
        synchronously and returns an already-signaled `PrefetchTicket`.
        """
        if self._closed:
            raise RuntimeError("SSDMmapPLETable is closed")
        ids_copy = np.array(token_ids, dtype=np.int64, copy=True)
        pref_copy = (
            np.array(prefix_tokens, dtype=np.int64, copy=True)
            if prefix_tokens is not None
            else None
        )
        ticket = PrefetchTicket()
        if self._worker is None:
            t0 = time.perf_counter()
            n_pages, n_calls = self._run_prefetch(ids_copy, pref_copy)
            ticket.unique_pages = n_pages
            ticket.madvise_calls = n_calls
            ticket.elapsed_us = (time.perf_counter() - t0) * 1e6
            ticket.done.set()
            return ticket

        try:
            self._prefetch_queue.put_nowait((ids_copy, pref_copy, ticket))
        except queue.Full:
            # Drop stale queued job if burst arrives faster than kernel prefetch; keep newest.
            try:
                dropped = self._prefetch_queue.get_nowait()
                if dropped is not None:
                    dropped[2].done.set()
                    self._prefetch_queue.task_done()
            except queue.Empty:
                pass
            self._prefetch_queue.put_nowait((ids_copy, pref_copy, ticket))
        return ticket

    def lookup(
        self,
        flat_ids: np.ndarray,
        *,
        out_dtype: np.dtype | type | None = None,
        return_mlx: bool = False,
        track_pages: bool = True,
    ) -> np.ndarray | mx.array:
        """Fast read-only gather of `(B, T, total_heads)` bucket IDs -> `(B, T, embed_dim)`."""
        if self._closed or self._view is None:
            raise RuntimeError("SSDMmapPLETable is closed")
        bsz, seq_len, _ = flat_ids.shape
        gathered = self._view[flat_ids].reshape(bsz, seq_len, self.config.embed_dim)
        if out_dtype is not None and gathered.dtype != np.dtype(out_dtype):
            gathered = gathered.astype(out_dtype, copy=False)
        if track_pages:
            self._record_pages_touched(self._bucket_ids_to_pages(flat_ids), check_watermark=True)
        self.telemetry.lookup_calls += 1
        self.telemetry.lookup_tokens += int(bsz * seq_len)
        if return_mlx:
            return mx.array(gathered)
        return gathered

    def lookup_tokens(
        self,
        token_ids: np.ndarray | mx.array | list[Any],
        *,
        prefix_tokens: np.ndarray | mx.array | None = None,
        out_dtype: np.dtype | type | None = None,
        return_mlx: bool = False,
        track_pages: bool = True,
    ) -> tuple[np.ndarray | mx.array, np.ndarray, np.ndarray]:
        """Hash `token_ids` via SplitMix64 and gather embeddings from the SSD `mmap` table."""
        flat_ids, next_prefix, non_pad_mask = compute_ngram_buckets(
            token_ids,
            orders=self.config.orders,
            heads_per_order=self.config.heads_per_order,
            buckets_per_head=self.config.buckets_per_head,
            prefix_tokens=prefix_tokens,
            pad_token_id=self.config.pad_token_id,
        )
        emb = self.lookup(
            flat_ids,
            out_dtype=out_dtype,
            return_mlx=return_mlx,
            track_pages=track_pages,
        )
        return emb, next_prefix, non_pad_mask

    def lookup_unique(
        self,
        flat_ids: np.ndarray,
        *,
        track_pages: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gather deduplicated unique bucket rows `(unique_ids, inverse, rows_f32)`."""
        if self._closed or self._view is None:
            raise RuntimeError("SSDMmapPLETable is closed")
        unique_ids, inv = np.unique(flat_ids.ravel(), return_inverse=True)
        rows = np.array(self._view[unique_ids], dtype=np.float32, copy=True)
        if track_pages:
            self._record_pages_touched(self._bucket_ids_to_pages(unique_ids), check_watermark=True)
        return unique_ids.astype(np.int64), inv.reshape(flat_ids.shape), rows

    def close(self) -> None:
        """Stop async prefetch thread and unmap the SSD file cleanly."""
        if self._closed:
            return
        if self._worker is not None and self._worker.is_alive():
            self._prefetch_queue.put(None)
            self._worker.join(timeout=2.0)
            self._worker = None
        with self._lock:
            self._closed = True
            self._view = None
            self._raw_u8 = None
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1

    def __enter__(self) -> SSDMmapPLETable:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass


@dataclass
class PLESessionState:
    """Per-session causal N-gram prefix and depthwise Conv1d state."""

    session_id: str
    prefix_tokens: np.ndarray | None = None  # [B, max_ngram - 1]
    conv_states: dict[int, mx.array] = field(default_factory=dict)  # layer_idx -> [B, gate_dim, K - 1]
    tokens_seen: int = 0


class CausalPLELayerFusion(nn.Module):
    """Single-layer RMSNorm-gated PLE fusion with causal depthwise Conv1d continuity.

    Matches `breakout/memory/engram_ple.py` `EngramLayerFusion` math in MLX:
      - `q = RMSNorm(q_proj(h))`, `k = RMSNorm(k_proj(e))`
      - `alpha = sigmoid((q * k).sum(-1, keepdims=True) / sqrt(gate_dim) + gate_bias)`
      - `gated = alpha * v_proj(e)` (masked by `non_pad_mask`)
      - Causal depthwise `Conv1d` over `gated` with explicit `[B, gate_dim, K - 1]` state
      - `fused = gated + silu(conv_out)`
      - `h' = h + out_proj(fused)` (`out_proj` zero-initialized for exact step-0 identity!)
    """

    def __init__(
        self,
        hidden_size: int,
        embed_dim: int,
        *,
        gate_dim: int = 256,
        conv_kernel_size: int = 3,
        use_causal_conv: bool = True,
        gate_bias_init: float = 0.0,
        zero_init_out: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_dim = int(embed_dim)
        self.gate_dim = int(gate_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.use_causal_conv = bool(use_causal_conv and conv_kernel_size > 1)

        self.q_proj = nn.Linear(self.hidden_size, self.gate_dim, bias=False)
        self.k_proj = nn.Linear(self.embed_dim, self.gate_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.gate_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.gate_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.gate_dim, eps=1e-6)
        self.gate_bias = mx.array([float(gate_bias_init)], dtype=mx.float32)

        self.q_proj.weight = mx.random.normal(self.q_proj.weight.shape, dtype=mx.float32) * 0.02
        self.k_proj.weight = mx.random.normal(self.k_proj.weight.shape, dtype=mx.float32) * 0.02
        self.v_proj.weight = mx.random.normal(self.v_proj.weight.shape, dtype=mx.float32) * 0.02

        if self.use_causal_conv:
            self.dw_conv = nn.Conv1d(
                self.gate_dim,
                self.gate_dim,
                kernel_size=self.conv_kernel_size,
                groups=self.gate_dim,
                bias=True,
            )
            self.dw_conv.weight = mx.random.normal(self.dw_conv.weight.shape, dtype=mx.float32) * 0.02
            self.dw_conv.bias = mx.zeros(self.dw_conv.bias.shape, dtype=mx.float32)
        else:
            self.dw_conv = None

        self.out_proj = nn.Linear(self.gate_dim, self.hidden_size, bias=False)
        if zero_init_out:
            self.out_proj.weight = mx.zeros(self.out_proj.weight.shape, dtype=mx.float32)
        else:
            self.out_proj.weight = mx.random.normal(self.out_proj.weight.shape, dtype=mx.float32) * 0.02

    def __call__(
        self,
        hidden_states: mx.array,
        engram_emb: mx.array,
        *,
        non_pad_mask: mx.array | None = None,
        conv_state: mx.array | None = None,
        is_cached_step: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Apply PLE fusion and return `(updated_hidden, next_conv_state [B, gate_dim, K-1])`."""
        orig_dtype = hidden_states.dtype
        h = hidden_states.astype(mx.float32)
        e = engram_emb.astype(mx.float32)

        q = self.q_norm(self.q_proj(h))
        k = self.k_norm(self.k_proj(e))
        logits = mx.sum(q * k, axis=-1, keepdims=True) / math.sqrt(self.gate_dim) + self.gate_bias
        alpha = mx.sigmoid(logits)
        v = self.v_proj(e)
        gated = alpha * v  # (B, T, gate_dim)

        if non_pad_mask is not None:
            mask = non_pad_mask.astype(mx.float32)[..., None]
            gated = gated * mask

        next_state: mx.array | None = None
        if self.dw_conv is not None:
            k_pad = self.conv_kernel_size - 1
            x_ncl = mx.transpose(gated, (0, 2, 1))  # (B, gate_dim, T)
            bsz = x_ncl.shape[0]
            if is_cached_step and conv_state is not None and conv_state.shape == (bsz, self.gate_dim, k_pad):
                prefix = conv_state.astype(mx.float32)
            else:
                prefix = mx.zeros((bsz, self.gate_dim, k_pad), dtype=mx.float32)
            padded_ncl = mx.concatenate([prefix, x_ncl], axis=-1)  # (B, gate_dim, k_pad + T)
            next_state = padded_ncl[:, :, -k_pad:]  # exact [B, gate_dim, kernel_size - 1]
            # MLX Conv1d operates on NLC layout (B, L, C).
            conv_out = self.dw_conv(mx.transpose(padded_ncl, (0, 2, 1)))  # (B, T, gate_dim)
            fused = gated + nn.silu(conv_out)
        else:
            fused = gated

        if non_pad_mask is not None:
            fused = fused * non_pad_mask.astype(mx.float32)[..., None]

        delta = self.out_proj(fused).astype(orig_dtype)
        return hidden_states + delta, next_state


class CausalPLEGate(nn.Module):
    """Multi-layer causal PLE gate manager maintaining per-session prefix & Conv1d states.

    Guarantees that incremental token-by-token (or chunked) cached decoding produces
    bit-identical (`max_abs_diff < 1e-5`) outputs to uncached full-sequence prefill,
    while isolating independent sessions cleanly.
    """

    def __init__(
        self,
        hidden_size: int,
        embed_dim: int,
        *,
        layer_indices: tuple[int, ...] = (2, 8, 14),
        gate_dim: int = 256,
        conv_kernel_size: int = 3,
        use_causal_conv: bool = True,
        gate_bias_init: float = 0.0,
        zero_init_out: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_dim = int(embed_dim)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.gate_dim = int(gate_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.use_causal_conv = bool(use_causal_conv and conv_kernel_size > 1)

        self.fusions: dict[str, CausalPLELayerFusion] = {
            str(idx): CausalPLELayerFusion(
                hidden_size=self.hidden_size,
                embed_dim=self.embed_dim,
                gate_dim=self.gate_dim,
                conv_kernel_size=self.conv_kernel_size,
                use_causal_conv=self.use_causal_conv,
                gate_bias_init=gate_bias_init,
                zero_init_out=zero_init_out,
            )
            for idx in self.layer_indices
        }
        self._sessions: dict[str, PLESessionState] = {}

    def create_session(self, session_id: str) -> PLESessionState:
        state = PLESessionState(session_id=session_id)
        self._sessions[session_id] = state
        return state

    def get_session(self, session_id: str) -> PLESessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = self.create_session(session_id)
        return state

    def reset_session(self, session_id: str) -> PLESessionState:
        return self.create_session(session_id)

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def lookup_session_embeddings(
        self,
        table: SSDMmapPLETable,
        token_ids: np.ndarray | mx.array | list[Any],
        *,
        session_id: str = "default",
        is_cached_step: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Hash and gather PLE embeddings for `session_id`, updating rolling `prefix_tokens`."""
        state = self.get_session(session_id)
        if not is_cached_step:
            state.prefix_tokens = None
            state.conv_states.clear()
            state.tokens_seen = 0

        emb, next_prefix, non_pad_np = table.lookup_tokens(
            token_ids,
            prefix_tokens=state.prefix_tokens if is_cached_step else None,
            out_dtype=np.float32,
            return_mlx=True,
        )
        state.prefix_tokens = next_prefix
        state.tokens_seen += int(non_pad_np.shape[1])
        assert isinstance(emb, mx.array)
        return emb, mx.array(non_pad_np)

    def apply_layer(
        self,
        layer_idx: int,
        hidden_states: mx.array,
        engram_emb: mx.array,
        *,
        non_pad_mask: mx.array | None = None,
        session_id: str = "default",
        is_cached_step: bool = False,
    ) -> mx.array:
        """Apply layer `layer_idx` causal PLE fusion and update per-layer Conv1d state."""
        key = str(layer_idx)
        if key not in self.fusions:
            return hidden_states
        state = self.get_session(session_id)
        prev_conv = state.conv_states.get(layer_idx) if is_cached_step else None
        out, next_conv = self.fusions[key](
            hidden_states,
            engram_emb,
            non_pad_mask=non_pad_mask,
            conv_state=prev_conv,
            is_cached_step=is_cached_step,
        )
        if next_conv is not None:
            state.conv_states[layer_idx] = next_conv
        return out

    def __call__(
        self,
        hidden_states: mx.array,
        token_ids: np.ndarray | mx.array | list[Any] | None = None,
        *,
        table: SSDMmapPLETable | None = None,
        engram_emb: mx.array | None = None,
        non_pad_mask: mx.array | None = None,
        layer_idx: int | None = None,
        session_id: str = "default",
        is_cached_step: bool = False,
    ) -> mx.array:
        """Convenience single-call forward for one layer (resolving `table` lookup if needed)."""
        target_layer = self.layer_indices[0] if layer_idx is None else int(layer_idx)
        if engram_emb is None:
            if table is None or token_ids is None:
                raise ValueError("Must provide either `engram_emb` or both `table` and `token_ids`.")
            engram_emb, non_pad_mask = self.lookup_session_embeddings(
                table,
                token_ids,
                session_id=session_id,
                is_cached_step=is_cached_step,
            )
        return self.apply_layer(
            target_layer,
            hidden_states,
            engram_emb,
            non_pad_mask=non_pad_mask,
            session_id=session_id,
            is_cached_step=is_cached_step,
        )


__all__ = [
    "CausalPLEGate",
    "CausalPLELayerFusion",
    "MADV_DONTNEED",
    "MADV_FREE",
    "MADV_RANDOM",
    "MADV_WILLNEED",
    "MmapTelemetry",
    "PAGE_SIZE",
    "PLESessionState",
    "PLETableConfig",
    "PrefetchTicket",
    "SSDMmapPLETable",
    "align_up_page",
    "compute_ngram_buckets",
    "get_process_rss_bytes",
]
