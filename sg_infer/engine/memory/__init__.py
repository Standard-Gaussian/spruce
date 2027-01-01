"""Memory primitives for the local MLX inference engine.

- Primitive 2.3 (`ssd_mmap_ple`): SSD `mmap` 16 KB page-aligned PLE table with
  `MADV_RANDOM`, async `MADV_WILLNEED` prefetching, bounded LRU `MADV_FREE` /
  `MADV_DONTNEED` eviction, SplitMix64 N-gram hashing, and `CausalPLEGate`.
- Primitive 2.4 (`ttt_titans_hook`): Constant-memory `B4` TTT-Titans upper-layer
  FP32 fast-weight prefill adaptation (`>=8K` context trigger, strict `<8K`
  bit-exact bypass, per-session isolation).
"""

from sg_infer.engine.memory.ssd_mmap_ple import (
    MADV_DONTNEED,
    MADV_FREE,
    MADV_RANDOM,
    MADV_WILLNEED,
    PAGE_SIZE,
    CausalPLEGate,
    CausalPLELayerFusion,
    MmapTelemetry,
    PLESessionState,
    PLETableConfig,
    PrefetchTicket,
    SSDMmapPLETable,
    align_up_page,
    compute_ngram_buckets,
    get_process_rss_bytes,
)
from sg_infer.engine.memory.ttt_titans_hook import (
    LayerWeights,
    TTTAdaptStats,
    TTTConfig,
    TTTFastState,
    TTTTitansController,
    TTTTitansLayerAdapter,
    resolve_mlx_decoder,
)

__all__ = [
    "CausalPLEGate",
    "CausalPLELayerFusion",
    "LayerWeights",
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
    "TTTAdaptStats",
    "TTTConfig",
    "TTTFastState",
    "TTTTitansController",
    "TTTTitansLayerAdapter",
    "align_up_page",
    "compute_ngram_buckets",
    "get_process_rss_bytes",
    "resolve_mlx_decoder",
]
