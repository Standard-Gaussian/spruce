"""Integration tests for SG-Infer Context Engine surgical fixes:

1. Hybrid Sliding-Window + Full-Attention Prefix Caching (Gemma-4 5-global + 25-sliding topology
   at W=1024 across 2,048+ tokens, >85% prefix hit, exact offset/window/CoW, <1e-4 KL parity).
2. Compressed-KV (`KIVIRollbackKVCache` Q4/Q2 & `QuantizedRollbackKVCache` Q8/Q4) prefix block
   extraction, restoration, multi-turn delta continuity, Tier-2 SSD zstd roundtrip, CoW isolation,
   and fused Metal `compressed_kv_sdpa_dispatch` wiring in `MLXLocalBackend`.
3. Configurable Chunked Prefill (`prefill_step_size=256/512`) vs unchunked prefill equivalence
   across full-attention, hybrid sliding-window, and KIVI caches.
4. `MemoryGovernor` 80%/90% dynamic runtime policy transitions (`fp16/rollback -> kivi_q4`,
   `prefill_step_size: 2048 -> 1024 -> 512`), static-axis override, and `GET /v1/telemetry`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi.testclient import TestClient
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache

from sg_infer.config import EngineConfig
from sg_infer.engine.cache import (
    KIVIRollbackKVCache,
    QuantizedRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
    TurboQuantFixedKVCache,
    make_rollback_cache,
)
from sg_infer.server import app as app_mod
from sg_infer.server.app import (
    GenerationRequest,
    MemoryGovernor,
    MLXLocalBackend,
    _extract_prompt_kv_blocks,
    _max_cacheable_prefix_tokens,
    _restore_prompt_cache_from_blocks,
    _StreamingSpeculativeOrchestrator,
    create_app,
)
from sg_infer.server.prefix_cache import (
    RadixPrefixCache,
    clone_kv_state,
    extract_kv_blocks_from_cache,
    is_kv_blocks_compatible,
    restore_cache_from_kv_blocks,
)

# ---------------------------------------------------------------------------
# Helpers & Real MLX Hybrid / Full Test Models
# ---------------------------------------------------------------------------


def _kl_div(ref_logits: mx.array, cand_logits: mx.array) -> float:
    log_p = nn.log_softmax(ref_logits.astype(mx.float32), axis=-1)
    log_q = nn.log_softmax(cand_logits.astype(mx.float32), axis=-1)
    kl = mx.mean(mx.maximum(mx.sum(mx.exp(log_p) * (log_p - log_q), axis=-1), 0.0))
    mx.eval(kl)
    return float(kl.item())


class _HybridAttnLayer(nn.Module):
    """Real MLX GQA+RoPE attention block supporting both full and sliding-window layers."""

    def __init__(
        self,
        dims: int = 64,
        n_heads: int = 2,
        n_kv_heads: int = 2,
        head_dim: int = 32,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.sliding_window = sliding_window

        self.norm = nn.RMSNorm(dims)
        self.q_proj = nn.Linear(dims, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dims, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dims, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dims, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=False)

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        b, seq_len, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        rope_offset = int(cache.offset) if cache is not None else 0
        q = self.rope(q, offset=rope_offset)
        k = self.rope(k, offset=rope_offset)

        mask = create_attention_mask(h, cache, window_size=self.sliding_window)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, seq_len, self.n_heads * self.head_dim)
        return x + self.o_proj(out)


class _HybridTestModel(nn.Module):
    """Configurable MLX decoder model with exact Gemma-4-style hybrid sliding + global layout."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        dims: int = 64,
        n_heads: int = 2,
        n_kv_heads: int = 2,
        head_dim: int = 32,
        layer_windows: list[int | None],
        keep: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dims = dims
        self.layer_windows = list(layer_windows)
        self.keep = int(keep)
        self.embed_tokens = nn.Embedding(vocab_size, dims)
        self.layers = [
            _HybridAttnLayer(
                dims=dims,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                sliding_window=w,
            )
            for w in self.layer_windows
        ]
        self.norm = nn.RMSNorm(dims)
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        for w in self.layer_windows:
            if w is None:
                caches.append(KVCache())
            else:
                caches.append(RotatingKVCache(max_size=w, keep=self.keep))
        return caches

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        x = self.embed_tokens(inputs).astype(mx.float16)
        for idx, layer in enumerate(self.layers):
            lc = cache[idx] if cache is not None else None
            x = layer(x, cache=lc)
        return self.lm_head(self.norm(x))


class _DeterministicByteTokenizer:
    eos_token_id = 0
    eos_token_ids = frozenset({0})
    detokenizer = None

    def encode(self, text: str) -> list[int]:
        return [(b % 240) + 1 for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids if int(i) != 0)


def _gemma4_30_layer_windows(window: int = 1024) -> list[int | None]:
    """Exact Gemma-4-26B-A4B 30-layer topology: 25 sliding (W=1024) + 5 global (every 6th layer)."""
    return [None if ((i + 1) % 6 == 0) else window for i in range(30)]


# =============================================================================
# 1. Hybrid 5-Global + 25-Sliding (W=1024) Prefix Caching Across 2,048+ Tokens
# =============================================================================


class TestHybridSlidingGlobalPrefixCache:
    def test_max_cacheable_prefix_tokens_hybrid_vs_all_sliding(self) -> None:
        hybrid_caches = [
            RollbackKVCache() if w is None else RollbackRotatingKVCache(max_size=w)
            for w in _gemma4_30_layer_windows(1024)
        ]
        # Global layers govern hybrid cacheable prefix length (NOT capped at 1,024!)
        assert _max_cacheable_prefix_tokens(hybrid_caches, 4096) == 4096
        assert _max_cacheable_prefix_tokens(hybrid_caches, 2304) == 2304

        # Pure sliding model (no global layers) still caps at min(max_size)
        all_sliding = [RollbackRotatingKVCache(max_size=1024) for _ in range(4)]
        assert _max_cacheable_prefix_tokens(all_sliding, 4096) == 1024
        assert _max_cacheable_prefix_tokens(all_sliding, 512) == 512

    def test_gemma4_5global_25sliding_2048plus_tokens_exact_restore_cow_and_kl(
        self, tmp_path: Path
    ) -> None:
        mx.random.seed(2026)
        block_size = 256
        windows = _gemma4_30_layer_windows(1024)
        assert sum(w is None for w in windows) == 5
        assert sum(w == 1024 for w in windows) == 25

        model = _HybridTestModel(
            vocab_size=256,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=windows,
        )
        mx.eval(model.parameters())

        # Turn 1: 2,304 tokens (9 full blocks of 256 -> 2.25x past W=1024!)
        turn1_tokens = [((i * 17 + 3) % 240) + 1 for i in range(2304)]
        turn2_suffix = [((i * 29 + 11) % 240) + 1 for i in range(256)]
        turn2_tokens = turn1_tokens + turn2_suffix  # 2,560 tokens -> 2304/2560 = 90.0% hit!

        # Run cold Turn 1 prefill
        cold_cache = make_rollback_cache(model, mode="rollback", max_spec_tokens=32)
        assert sum(isinstance(c, RollbackKVCache) for c in cold_cache) == 5
        assert sum(isinstance(c, RollbackRotatingKVCache) for c in cold_cache) == 25

        _ = model(mx.array([turn1_tokens], dtype=mx.int32), cache=cold_cache)
        for c in cold_cache:
            assert c.offset == 2304

        blocks = _extract_prompt_kv_blocks(cold_cache, num_tokens=len(turn1_tokens), block_size=block_size)
        assert len(blocks) == 9  # ALL 9 blocks (2,304 tokens), NOT capped at 4 blocks (1,024)!

        pcache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=2 * 1024**3,
            cold_dir=tmp_path / "hybrid-cold",
            max_ssd_bytes=512 * 1024**2,
            min_free_disk_gib=0.01,
        )
        pcache.insert_prefix(turn1_tokens, blocks)

        # Turn 2 match: must hit ALL 9 blocks (90.0% > 85%!)
        match = pcache.match_prefix(turn2_tokens)
        assert match.matched_tokens == 2304
        assert match.hit_rate > 0.85
        assert match.tier == "ram"

        # Restore into fresh 30-layer RollbackKVCache + RollbackRotatingKVCache
        restored = _restore_prompt_cache_from_blocks(
            match.kv_blocks,
            cache_factory=lambda: make_rollback_cache(model, mode="rollback", max_spec_tokens=32),
            block_size=block_size,
        )

        # Verify bit-exact state across ALL 5 global layers and ALL 25 sliding layers!
        for idx, (orig, res) in enumerate(zip(cold_cache, restored)):
            assert res.offset == 2304, f"Layer {idx} offset mismatch"
            ok, ov = orig.keys_and_values()
            rk, rv = res.keys_and_values()
            mx.eval(ok, ov, rk, rv)
            if windows[idx] is None:
                assert rk.shape[2] == 2304
            else:
                assert rk.shape[2] == 1024
                assert res._idx == res._slot_for_pos(2304)
                assert res.is_trimmable() is True
            assert mx.array_equal(ok, rk).item(), f"Layer {idx} keys mismatch"
            assert mx.array_equal(ov, rv).item(), f"Layer {idx} values mismatch"

        # Verify CoW isolation: mutate restored global & sliding layers in-place!
        restored[0].keys[:, :, 0, :] = -777.0
        restored[5].keys[:, :, 0, :] = -888.0
        mx.eval(restored[0].keys, restored[5].keys)

        match_cow = pcache.match_prefix(turn2_tokens)
        restored_cow = restore_cache_from_kv_blocks(
            match_cow.kv_blocks,
            cache_factory=lambda: make_rollback_cache(model, mode="rollback", max_spec_tokens=32),
            block_size=block_size,
        )
        for idx in (0, 5):
            ok, _ = cold_cache[idx].keys_and_values()
            rk, _ = restored_cow[idx].keys_and_values()
            mx.eval(ok, rk)
            assert mx.array_equal(ok, rk).item(), f"CoW mutation leaked on layer {idx}!"

        # Also verify restoration into upstream mlx_lm RotatingKVCache + KVCache!
        restored_stock = restore_cache_from_kv_blocks(
            match_cow.kv_blocks,
            cache_factory=model.make_cache,
            block_size=block_size,
        )
        assert restored_stock[0].offset == 2304 and restored_stock[0].size() == 1024
        assert restored_stock[5].offset == 2304 and restored_stock[5].size() == 2304

        # Verify logit equivalence vs fresh uncached prefill on Turn 2 (2,560 tokens)!
        ref_cache = make_rollback_cache(model, mode="rollback", max_spec_tokens=32)
        ref_logits = model(mx.array([turn2_tokens], dtype=mx.int32), cache=ref_cache)[0, -1, :]
        warm_logits = model(mx.array([turn2_suffix], dtype=mx.int32), cache=restored_cow)[0, -1, :]
        mx.eval(ref_logits, warm_logits)

        kl = _kl_div(ref_logits, warm_logits)
        assert int(mx.argmax(ref_logits).item()) == int(mx.argmax(warm_logits).item())
        assert kl < 1e-4, f"Hybrid restored cache KL divergence too high: {kl}"

    def test_hybrid_non_multiple_window_and_keep_sinks_snapshot_parity(self) -> None:
        mx.random.seed(91)
        block_size = 128
        # Non-multiple sliding window (W=300 != k*128) with keep=4 pinned sinks!
        model = _HybridTestModel(
            vocab_size=128,
            dims=32,
            n_heads=2,
            n_kv_heads=2,
            head_dim=16,
            layer_windows=[300, None, 300, None],
            keep=4,
        )
        mx.eval(model.parameters())

        p1 = [((i * 7 + 5) % 120) + 1 for i in range(640)]  # 5 blocks
        tail = [((i * 11 + 3) % 120) + 1 for i in range(32)]

        c_cold = make_rollback_cache(model, mode="rollback", max_spec_tokens=16)
        _ = model(mx.array([p1], dtype=mx.int32), cache=c_cold)
        blocks = extract_kv_blocks_from_cache(c_cold, num_tokens=len(p1), block_size=block_size)
        assert len(blocks) == 5
        # Final block upgrades to exact sliding_snapshot because W=300 straddles block boundary!
        assert blocks[-1][0]["__kv_kind__"] == "sliding_snapshot"

        c_res = restore_cache_from_kv_blocks(
            clone_kv_state(blocks),
            cache_factory=lambda: make_rollback_cache(model, mode="rollback", max_spec_tokens=16),
            block_size=block_size,
        )
        for i in range(4):
            ok, ov = c_cold[i].keys_and_values()
            rk, rv = c_res[i].keys_and_values()
            mx.eval(ok, ov, rk, rv)
            assert c_res[i].offset == 640
            assert mx.array_equal(ok, rk).item()
            assert mx.array_equal(ov, rv).item()

        c_ref = make_rollback_cache(model, mode="rollback", max_spec_tokens=16)
        ref_lg = model(mx.array([p1 + tail], dtype=mx.int32), cache=c_ref)[0, -1, :]
        warm_lg = model(mx.array([tail], dtype=mx.int32), cache=c_res)[0, -1, :]
        mx.eval(ref_lg, warm_lg)
        assert int(mx.argmax(ref_lg).item()) == int(mx.argmax(warm_lg).item())
        assert _kl_div(ref_lg, warm_lg) < 1e-4

    def test_mlx_local_backend_hybrid_multiturn_gt_85_pct_hit_and_non_downgrade(
        self, tmp_path: Path
    ) -> None:
        """End-to-end MLXLocalBackend test with non-block-aligned prompts across 2 turns on hybrid model."""
        mx.random.seed(123)
        model = _HybridTestModel(
            vocab_size=256,
            dims=32,
            n_heads=2,
            n_kv_heads=2,
            head_dim=16,
            layer_windows=[256, 256, None, 256, 256, None],  # W=256, prompts > 700 tokens!
        )
        mx.eval(model.parameters())

        backend = MLXLocalBackend(
            model_path="hybrid-gemma4-mini",
            model=model,
            tokenizer=_DeterministicByteTokenizer(),
            prefix_cache=RadixPrefixCache(
                block_size=128,
                max_ram_bytes=64 * 1024**2,
                cold_dir=tmp_path / "cold",
                max_ssd_bytes=64 * 1024**2,
                min_free_disk_gib=0.01,
            ),
            enable_grammar=False,
            optimize_model=False,
            prefill_step_size=256,
        )
        try:
            sys_prompt = "Apple Silicon hybrid sliding-window + global prefix caching rule. " * 14
            # Turn 1: ~950 tokens (non-multiple of 128, well past W=256!)
            out1 = backend.generate(
                GenerationRequest(
                    request_id="hyb-t1",
                    model="hybrid-gemma4-mini",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Analyze turn 1 context."},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            assert out1.prompt_tokens > 850
            assert out1.cached_tokens == 0

            # Turn 2: appends short assistant + user turn -> >85% hit rate past W=256!
            out2 = backend.generate(
                GenerationRequest(
                    request_id="hyb-t2",
                    model="hybrid-gemma4-mini",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Analyze turn 1 context."},
                        {"role": "assistant", "content": out1.content or "OK"},
                        {"role": "user", "content": "Next step."},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            hit_rate_2 = out2.cached_tokens / out2.prompt_tokens
            assert out2.cached_tokens >= 768  # 3x past sliding window W=256!
            assert hit_rate_2 > 0.85, f"Expected >85% hybrid warm hit, got {hit_rate_2:.4f}"

            # Fork from Turn 1 after Turn 2 ran -> Turn 1's sliding boundary must NOT be downgraded!
            out_fork = backend.generate(
                GenerationRequest(
                    request_id="hyb-fork",
                    model="hybrid-gemma4-mini",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Analyze turn 1 context."},
                        {"role": "assistant", "content": out1.content or "OK"},
                        {"role": "user", "content": "Branched subagent task."},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            assert out_fork.cached_tokens >= 768
        finally:
            backend.close()


# =============================================================================
# 2. KIVIRollbackKVCache & QuantizedRollbackKVCache Prefix Cache + SSD + Fused SDPA
# =============================================================================


class TestCompressedKVPrefixCacheAndFusedDispatch:
    @pytest.mark.parametrize("mode,bits", [("kivi_q4", 4), ("kivi_q2", 2)])
    def test_kivi_extract_restore_multiturn_and_ssd_zstd_roundtrip(
        self, tmp_path: Path, mode: str, bits: int
    ) -> None:
        mx.random.seed(303 + bits)
        block_size = 128
        # Mix global and sliding layers (both KIVIRollbackKVCache!)
        model = _HybridTestModel(
            vocab_size=128,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[None, 256, None],
        )
        mx.eval(model.parameters())

        turn1_toks = [((i * 13 + 7) % 120) + 1 for i in range(512)]  # 4 full blocks
        turn2_extra = [((i * 19 + 1) % 120) + 1 for i in range(128)]  # +1 full block -> 640
        probe_toks = [((i * 23 + 5) % 120) + 1 for i in range(16)]

        # 1. Cold prefill on KIVI cache (512 tokens)
        c1 = make_rollback_cache(model, mode=mode, kv_group_size=64, max_spec_tokens=16)
        assert all(isinstance(c, KIVIRollbackKVCache) for c in c1)
        assert c1[0].kv_bits == bits and c1[0].max_size is None
        assert c1[1].kv_bits == bits and c1[1].max_size == 256

        _ = model(mx.array([turn1_toks], dtype=mx.int32), cache=c1)
        blocks_t1 = extract_kv_blocks_from_cache(c1, num_tokens=512, block_size=block_size)
        assert len(blocks_t1) == 4
        assert blocks_t1[0][0]["__kv_kind__"] == "kivi_block"
        assert blocks_t1[-1][1]["__kv_kind__"] == "kivi_sliding_snapshot"

        # 2. Tier-2 SSD zstd roundtrip (force every block onto NVMe SSD!)
        cold_dir = tmp_path / f"kivi-{mode}-cold"
        pcache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=0,  # Force immediate Tier-2 SSD persistence!
            cold_dir=cold_dir,
            max_ssd_bytes=64 * 1024**2,
            min_free_disk_gib=0.01,
        )
        pcache.insert_prefix(turn1_toks, blocks_t1)
        st = pcache.stats()
        assert st["ssd_blocks"] == 4
        assert st["kv_compression_blocks_cached"] == 4
        assert len(list(cold_dir.glob("*.npz.zst"))) == 4

        # Reload from Tier-2 SSD and verify bit-exact KIVI state (sinks, _qk, _qv, residual, offset)!
        match_ssd = pcache.match_prefix(turn1_toks + probe_toks)
        assert match_ssd.tier == "ssd"
        assert match_ssd.matched_tokens == 512

        c1_restored = restore_cache_from_kv_blocks(
            match_ssd.kv_blocks,
            cache_factory=lambda: make_rollback_cache(
                model, mode=mode, kv_group_size=64, max_spec_tokens=16
            ),
            block_size=block_size,
        )
        for idx, (orig, res) in enumerate(zip(c1, c1_restored)):
            assert res.offset == 512 and res._seq_len == 512
            assert res._sink_len == orig._sink_len
            ok, ov = orig.keys_and_values()
            rk, rv = res.keys_and_values()
            mx.eval(ok, ov, rk, rv)
            assert mx.array_equal(ok, rk).item(), f"KIVI {mode} layer {idx} keys mismatch after SSD reload"
            assert mx.array_equal(ov, rv).item(), f"KIVI {mode} layer {idx} values mismatch after SSD reload"

        # Logits on probe tokens must be BIT-EXACT vs un-evicted KIVI cache!
        lg_orig = model(mx.array([probe_toks], dtype=mx.int32), cache=[x.clone_shallow() for x in c1])[0, -1, :]
        lg_ssd = model(mx.array([probe_toks], dtype=mx.int32), cache=[x.clone_shallow() for x in c1_restored])[0, -1, :]
        mx.eval(lg_orig, lg_ssd)
        assert mx.array_equal(lg_orig, lg_ssd).item()

        # 3. Verify intermediate prefix boundary restore (first 2 blocks = 256 tokens) on global KIVI!
        c_full_ref = [KIVIRollbackKVCache(bits=bits, group_size=64, max_size=None)]
        k_syn = mx.random.normal((1, 2, 512, 64)).astype(mx.bfloat16)
        v_syn = mx.random.normal((1, 2, 512, 64)).astype(mx.bfloat16)
        mx.eval(k_syn, v_syn)
        c_full_ref[0].update_and_fetch(k_syn, v_syn)
        blks_full = extract_kv_blocks_from_cache(c_full_ref, num_tokens=512, block_size=128)
        c_mid = restore_cache_from_kv_blocks(
            clone_kv_state(blks_full[:2]),
            cache_factory=lambda: [KIVIRollbackKVCache(bits=bits, group_size=64, max_size=None)],
            block_size=128,
        )
        c_trimmed = c_full_ref[0].clone_shallow()
        c_trimmed.trim(256)
        mk, mv = c_mid[0].keys_and_values()
        tk, tv = c_trimmed.keys_and_values()
        mx.eval(mk, mv, tk, tv)
        assert c_mid[0].offset == 256
        assert mk.dtype == mx.bfloat16
        assert mx.array_equal(mk, tk).item()
        assert mx.array_equal(mv, tv).item()

        # 4. Verify multi-turn KIVI delta continuity (Turn 1 @ 512 -> Turn 2 @ 640 -> Turn 3 match 640!)
        ram_cache = RadixPrefixCache(block_size=block_size, max_ram_bytes=64 * 1024**2, cold_dir=None, max_ssd_bytes=0)
        ram_cache.insert_prefix(turn1_toks, blocks_t1)
        _ = model(mx.array([turn2_extra], dtype=mx.int32), cache=c1_restored)
        blocks_t2 = extract_kv_blocks_from_cache(c1_restored, num_tokens=640, block_size=block_size)
        assert len(blocks_t2) == 5
        ram_cache.insert_prefix(turn1_toks + turn2_extra, blocks_t2)

        match_t3 = ram_cache.match_prefix(turn1_toks + turn2_extra + probe_toks)
        assert match_t3.matched_tokens == 640
        c3 = restore_cache_from_kv_blocks(
            match_t3.kv_blocks,
            cache_factory=lambda: make_rollback_cache(
                model, mode=mode, kv_group_size=64, max_spec_tokens=16
            ),
            block_size=block_size,
        )
        for idx, (orig, res) in enumerate(zip(c1_restored, c3)):
            ok, ov = orig.keys_and_values()
            rk, rv = res.keys_and_values()
            mx.eval(ok, ov, rk, rv)
            assert res.offset == 640
            assert mx.array_equal(ok, rk).item(), f"Multi-turn KIVI gap on layer {idx}"
            assert mx.array_equal(ov, rv).item(), f"Multi-turn KIVI gap on layer {idx}"

    @pytest.mark.parametrize("mode,bits", [("q8", 8), ("q4", 4)])
    def test_quantized_rollback_kv_extract_restore_cow_and_ssd_zstd(
        self, tmp_path: Path, mode: str, bits: int
    ) -> None:
        mx.random.seed(404 + bits)
        block_size = 128
        model = _HybridTestModel(
            vocab_size=128,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[None, 256, None],
        )
        mx.eval(model.parameters())

        toks = [((i * 11 + 3) % 120) + 1 for i in range(512)]
        probe = [((i * 5 + 9) % 120) + 1 for i in range(16)]

        c_orig = make_rollback_cache(model, mode=mode, kv_group_size=32, max_spec_tokens=16)
        assert all(isinstance(c, QuantizedRollbackKVCache) and c.bits == bits for c in c_orig)
        _ = model(mx.array([toks], dtype=mx.int32), cache=c_orig)

        blocks = extract_kv_blocks_from_cache(c_orig, num_tokens=512, block_size=block_size)
        assert len(blocks) == 4
        assert blocks[0][0]["__kv_kind__"] == "quantized_slice"
        assert blocks[-1][1]["__kv_kind__"] == "quantized_sliding_slice"

        # Tier-2 SSD zstd roundtrip
        cold_dir = tmp_path / f"quant-{mode}-cold"
        pcache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=0,
            cold_dir=cold_dir,
            max_ssd_bytes=64 * 1024**2,
            min_free_disk_gib=0.01,
        )
        pcache.insert_prefix(toks, blocks)
        assert pcache.stats()["kv_compression_blocks_cached"] == 4
        assert pcache.stats()["ssd_blocks"] == 4

        match = pcache.match_prefix(toks + probe)
        assert match.tier == "ssd"
        assert match.matched_tokens == 512

        c_res = restore_cache_from_kv_blocks(
            match.kv_blocks,
            cache_factory=lambda: make_rollback_cache(
                model, mode=mode, kv_group_size=32, max_spec_tokens=16
            ),
            block_size=block_size,
        )

        # Bit-exact quantized tuples + identical probe logits
        for idx, (orig, res) in enumerate(zip(c_orig, c_res)):
            assert res.offset == 512
            ok, ov = orig.keys_and_values()
            rk, rv = res.keys_and_values()
            mx.eval(ok, ov, rk, rv)
            for j in range(3):
                assert mx.array_equal(ok[j], rk[j]).item(), f"Quant {mode} layer {idx} k[{j}] mismatch"
                assert mx.array_equal(ov[j], rv[j]).item(), f"Quant {mode} layer {idx} v[{j}] mismatch"

        lg_orig = model(mx.array([probe], dtype=mx.int32), cache=[x.clone_shallow() for x in c_orig])[0, -1, :]
        lg_res = model(mx.array([probe], dtype=mx.int32), cache=[x.clone_shallow() for x in c_res])[0, -1, :]
        mx.eval(lg_orig, lg_res)
        assert mx.array_equal(lg_orig, lg_res).item()

        # CoW isolation: mutate restored quantized buffer in-place and re-verify cached block
        c_res[0].keys[0][:, :, 0, :] = 0
        mx.eval(c_res[0].keys[0])
        m2 = pcache.match_prefix(toks)
        c_res2 = restore_cache_from_kv_blocks(
            m2.kv_blocks,
            cache_factory=lambda: make_rollback_cache(
                model, mode=mode, kv_group_size=32, max_spec_tokens=16
            ),
            block_size=block_size,
        )
        ok0, _ = c_orig[0].keys_and_values()
        rk0, _ = c_res2[0].keys_and_values()
        mx.eval(ok0, rk0)
        assert mx.array_equal(ok0[0], rk0[0]).item()

    @pytest.mark.parametrize("kv_mode", ["kivi_q4", "kivi_q2", "turboquant_fixed"])
    def test_mlx_local_backend_wraps_compressed_kv_sdpa_dispatch(
        self, monkeypatch: pytest.MonkeyPatch, kv_mode: str
    ) -> None:
        mx.random.seed(505)
        model = _HybridTestModel(
            vocab_size=256,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[None, None],
        )
        mx.eval(model.parameters())

        dispatch_calls: list[list[type]] = []
        orig_dispatch = app_mod.compressed_kv_sdpa_dispatch

        def _spy_dispatch(mod: Any, caches: list[Any] | None = None) -> Any:
            dispatch_calls.append([type(c) for c in (caches or [])])
            return orig_dispatch(mod, caches=caches)

        monkeypatch.setattr(app_mod, "compressed_kv_sdpa_dispatch", _spy_dispatch)

        backend = MLXLocalBackend(
            model_path=f"tiny-{kv_mode}",
            model=model,
            tokenizer=_DeterministicByteTokenizer(),
            engine_config=EngineConfig(
                model_path=f"tiny-{kv_mode}",
                kv_cache_mode=kv_mode,
                kv_group_size=32,
            ),
            prefix_cache=RadixPrefixCache(block_size=64, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            enable_dynamic_memory_governance=False,
        )
        try:
            sys_prompt = "Fused Metal SDPA compressed KV context verification. " * 6
            out1 = backend.generate(
                GenerationRequest(
                    request_id=f"req-{kv_mode}-1",
                    model=f"tiny-{kv_mode}",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Turn 1"},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            assert out1.completion_tokens > 0
            assert len(dispatch_calls) >= 1, f"compressed_kv_sdpa_dispatch was NOT called for {kv_mode}!"
            if kv_mode.startswith("kivi"):
                assert all(t is KIVIRollbackKVCache for t in dispatch_calls[0])
                # Turn 2 must hit cached compressed KIVI prefix blocks!
                out2 = backend.generate(
                    GenerationRequest(
                        request_id=f"req-{kv_mode}-2",
                        model=f"tiny-{kv_mode}",
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "Turn 1"},
                            {"role": "assistant", "content": out1.content or "A"},
                            {"role": "user", "content": "Turn 2"},
                        ],
                        max_tokens=4,
                        temperature=0.0,
                    )
                )
                assert out2.cached_tokens >= 256
                assert backend.prefix_cache.stats()["kv_compression_blocks_cached"] >= 4
            else:
                assert all(t is TurboQuantFixedKVCache for t in dispatch_calls[0])
        finally:
            backend.close()


# =============================================================================
# 3. Configurable Chunked Prefill Equivalence (`prefill_step_size=256 / 512`)
# =============================================================================


class TestChunkedPrefillEquivalence:
    @pytest.mark.parametrize("step_size", [256, 512])
    @pytest.mark.parametrize("cache_mode", ["rollback", "kivi_q4"])
    def test_chunked_prefill_matches_unchunked_on_hybrid_mlx_model(
        self, step_size: int, cache_mode: str
    ) -> None:
        mx.random.seed(606)
        model = _HybridTestModel(
            vocab_size=256,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[None, 512, 512, None],
        )
        mx.eval(model.parameters())

        prompt = [((i * 31 + 7) % 240) + 1 for i in range(1152)]  # > 2 * 512 and > 4 * 256

        # Track chunk sizes seen by forward_target during streaming prefill
        chunk_lens: list[int] = []

        class _CountingWrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def make_cache(self) -> list[Any]:
                return self.inner.make_cache()

            def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
                chunk_lens.append(int(inputs.shape[1]))
                return self.inner(inputs, cache=cache)

        # Reference unchunked prefill + 1-token greedy decode
        ref_cache = make_rollback_cache(model, mode=cache_mode, kv_group_size=32, max_spec_tokens=16)
        ref_logits = model(mx.array([prompt], dtype=mx.int32), cache=ref_cache)[0, -1, :]
        ref_tok = int(mx.argmax(ref_logits).item())
        ref_next_logits = model(mx.array([[ref_tok]], dtype=mx.int32), cache=ref_cache)[0, -1, :]
        mx.eval(ref_logits, ref_next_logits)

        # Chunked prefill via _StreamingSpeculativeOrchestrator.stream_generate
        wrapped = _CountingWrapper(model)
        orch = _StreamingSpeculativeOrchestrator(
            target_model=wrapped,
            suffix_drafter=None,
            neural_drafter=None,
            max_spec_tokens=0,
            eos_token_ids={0},
        )
        chunked_cache = make_rollback_cache(
            model, mode=cache_mode, kv_group_size=32, max_spec_tokens=16
        )
        emitted: list[int] = []
        for toks, _ in orch.stream_generate(
            prompt,
            max_tokens=2,
            temp=0.0,
            cache=chunked_cache,
            prefill_step_size=step_size,
            prefix_block_size=256,
        ):
            emitted.extend(toks)

        # Verify prefill actually executed in chunks bounded by step_size!
        prefill_chunks = chunk_lens[:-1]  # last call is 1-token decode step
        assert len(prefill_chunks) >= (len(prompt) // step_size)
        assert all(cl <= step_size for cl in prefill_chunks)
        assert sum(prefill_chunks) == len(prompt)

        # Verify exact token parity and <1e-4 KL vs unchunked prefill!
        assert emitted[0] == ref_tok
        assert emitted[1] == int(mx.argmax(ref_next_logits).item())

        # Also compare next-step logits directly after chunked vs unchunked prefill
        c_verify = make_rollback_cache(model, mode=cache_mode, kv_group_size=32, max_spec_tokens=16)
        orch_v = _StreamingSpeculativeOrchestrator(
            target_model=model,
            suffix_drafter=None,
            neural_drafter=None,
            max_spec_tokens=0,
            eos_token_ids={0},
        )
        first_tok = next(
            iter(orch_v.stream_generate(prompt, max_tokens=1, temp=0.0, cache=c_verify, prefill_step_size=step_size))
        )[0][0]
        assert first_tok == ref_tok
        cand_next_logits = model(mx.array([[first_tok]], dtype=mx.int32), cache=c_verify)[0, -1, :]
        mx.eval(cand_next_logits)
        kl = _kl_div(ref_next_logits, cand_next_logits)
        assert kl < 1e-4, f"Chunked (step={step_size}, mode={cache_mode}) KL too high: {kl}"

    def test_generate_step_fallback_chunked_prefill_hybrid_and_kivi_prefix_reuse(self) -> None:
        """Verify `_execute_with_generate_step` (speculative disabled) honors chunked prefill,
        hybrid sliding boundary extraction, KIVI prefix caching, and compressed SDPA dispatch."""
        mx.random.seed(707)
        model = _HybridTestModel(
            vocab_size=256,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[256, None, 256, None],
        )
        mx.eval(model.parameters())

        backend = MLXLocalBackend(
            model_path="tiny-hybrid-genstep-kivi",
            model=model,
            tokenizer=_DeterministicByteTokenizer(),
            engine_config=EngineConfig(
                model_path="tiny-hybrid-genstep-kivi",
                kv_cache_mode="kivi_q4",
                kv_group_size=32,
                prefill_step_size=256,
            ),
            prefix_cache=RadixPrefixCache(block_size=128, cold_dir=None, max_ssd_bytes=0),
            enable_speculative=False,
            enable_grammar=False,
            optimize_model=False,
            enable_dynamic_memory_governance=False,
        )
        try:
            sys_prompt = "Chunked generate_step hybrid KIVI prefix caching check. " * 14
            out1 = backend.generate(
                GenerationRequest(
                    request_id="gs-1",
                    model="tiny-hybrid-genstep-kivi",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Turn 1"},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            assert out1.prompt_tokens > 700
            assert out1.cached_tokens == 0
            assert backend.prefix_cache.stats()["kv_compression_blocks_cached"] >= 5

            out2 = backend.generate(
                GenerationRequest(
                    request_id="gs-2",
                    model="tiny-hybrid-genstep-kivi",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Turn 1"},
                        {"role": "assistant", "content": out1.content or "OK"},
                        {"role": "user", "content": "Turn 2"},
                    ],
                    max_tokens=4,
                    temperature=0.0,
                )
            )
            assert out2.cached_tokens >= 640
            assert out2.cached_tokens / out2.prompt_tokens > 0.80
        finally:
            backend.close()


# =============================================================================
# 4. MemoryGovernor 80% / 90% Dynamic Policy Transitions & /v1/telemetry
# =============================================================================


class TestMemoryGovernorDynamicPolicyAndTelemetry:
    def test_recommended_runtime_policy_80_90_transitions_and_static_override(self) -> None:
        rec_ws = int(37.44 * (1024**3))  # Exact 48 GB Apple M5 Pro working set
        mem_state = {"active": int(20.0 * (1024**3)), "cache": int(0.5 * (1024**3))}

        gov = MemoryGovernor(
            recommended_ws_bytes=rec_ws,
            memory_reader=lambda: (mem_state["active"], mem_state["cache"]),
            clear_cache_fn=lambda: mem_state.__setitem__("cache", 0),
        )

        # 1. Below 80% (< 29.95 GiB) -> normal fp16/rollback + prefill_step_size=2048
        p_norm = gov.recommended_runtime_policy(
            base_kv_mode="rollback",
            base_prefill_step_size=2048,
            dynamic_enabled=True,
        )
        assert p_norm["pressure_tier"] == "normal"
        assert p_norm["active_kv_mode"] == "rollback"
        assert p_norm["prefill_step_size"] == 2048
        assert p_norm["downshifted"] is False

        # 2. Crosses 80% watermark (31.0 GiB) -> downshifts fp16/rollback -> kivi_q4, step -> 1024
        mem_state["active"] = int(31.0 * (1024**3))
        mem_state["cache"] = int(0.5 * (1024**3))
        p_80 = gov.recommended_runtime_policy(
            base_kv_mode="fp16",
            base_prefill_step_size=2048,
            dynamic_enabled=True,
            record=True,
        )
        assert p_80["pressure_tier"] == "kv_compress"
        assert p_80["kv_q8_pressure"] is True
        assert p_80["active_kv_mode"] == "kivi_q4"
        assert p_80["prefill_step_size"] == 1024
        assert p_80["downshifted"] is True

        # Also supports q8 as downshift_kv_mode!
        p_80_q8 = gov.recommended_runtime_policy(
            base_kv_mode="rollback",
            base_prefill_step_size=2048,
            downshift_kv_mode="q8",
            dynamic_enabled=True,
        )
        assert p_80_q8["active_kv_mode"] == "q8"
        assert p_80_q8["prefill_step_size"] == 1024

        # 3. Crosses 90% soft cap (34.0 GiB) -> stays kivi_q4, shrinks step -> 512
        mem_state["active"] = int(34.0 * (1024**3))
        mem_state["cache"] = 0
        p_90 = gov.recommended_runtime_policy(
            base_kv_mode="rollback",
            base_prefill_step_size=2048,
            dynamic_enabled=True,
            record=True,
        )
        assert p_90["pressure_tier"] == "soft_cap"
        assert p_90["soft_cap_pressure"] is True
        assert p_90["active_kv_mode"] == "kivi_q4"
        assert p_90["prefill_step_size"] == 512
        assert p_90["downshifted"] is True

        # 4. Static override (dynamic_enabled=False) preserves static axis cleanly at 90%!
        p_static = gov.recommended_runtime_policy(
            base_kv_mode="rollback",
            base_prefill_step_size=2048,
            dynamic_enabled=False,
        )
        assert p_static["active_kv_mode"] == "rollback"
        assert p_static["prefill_step_size"] == 2048
        assert p_static["downshifted"] is False

        # 5. Never upshifts an already more-compressed user mode (e.g. kivi_q2 stays kivi_q2)
        p_q2 = gov.recommended_runtime_policy(
            base_kv_mode="kivi_q2",
            base_prefill_step_size=2048,
            dynamic_enabled=True,
        )
        assert p_q2["active_kv_mode"] == "kivi_q2"
        assert p_q2["prefill_step_size"] == 512

        assert gov.stats()["dynamic_downshifts"] == 2

    def test_backend_dynamic_kv_downshift_and_telemetry_endpoints(self) -> None:
        mx.random.seed(808)
        rec_ws = int(37.44 * (1024**3))
        mem_state = {"active": int(18.0 * (1024**3)), "cache": int(0.5 * (1024**3))}

        gov = MemoryGovernor(
            recommended_ws_bytes=rec_ws,
            memory_reader=lambda: (mem_state["active"], mem_state["cache"]),
            clear_cache_fn=lambda: mem_state.__setitem__("cache", 0),
        )
        model = _HybridTestModel(
            vocab_size=256,
            dims=64,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            layer_windows=[None, 256],
        )
        mx.eval(model.parameters())

        backend = MLXLocalBackend(
            model_path="governed-hybrid-test",
            model=model,
            tokenizer=_DeterministicByteTokenizer(),
            engine_config=EngineConfig(
                model_path="governed-hybrid-test",
                kv_cache_mode="rollback",
                kv_group_size=32,
                prefill_step_size=2048,
            ),
            prefix_cache=RadixPrefixCache(block_size=64, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            memory_governor=gov,
            enable_dynamic_memory_governance=True,
        )
        try:
            client = TestClient(create_app(backend=backend))
            sys_prompt = "Dynamic MemoryGovernor context engine integration prompt. " * 6

            # 1. Under normal RAM (<80%): active_kv_mode == "rollback", prefill_step_size == 2048
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "governed-hybrid-test",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Normal turn 1"},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            t1 = client.get("/v1/telemetry").json()
            assert t1["active_kv_mode"] == "rollback"
            assert t1["prefill_step_size"] == 2048
            assert t1["hybrid_prefix_enabled"] is True
            assert t1["kv_compression_blocks_cached"] == 0
            assert t1["engine"]["active_kv_mode"] == "rollback"
            assert t1["engine"]["prefill_step_size"] == 2048

            # 2. Cross 80% watermark (31.0 GiB): dynamically downshifts to kivi_q4 + step=1024!
            #    Also cleanly transitions from cached FP16 blocks without crashing and caches KIVI blocks!
            mem_state["active"] = int(31.0 * (1024**3))
            mem_state["cache"] = int(0.2 * (1024**3))
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "governed-hybrid-test",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Normal turn 1"},
                        {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"] or "OK"},
                        {"role": "user", "content": "Under 80% pressure turn 2"},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            t2 = client.get("/v1/telemetry").json()
            assert t2["active_kv_mode"] == "kivi_q4"
            assert t2["prefill_step_size"] == 1024
            assert t2["hybrid_prefix_enabled"] is True
            assert t2["kv_compression_blocks_cached"] > 0
            assert t2["engine"]["active_kv_mode"] == "kivi_q4"
            assert t2["engine"]["prefill_step_size"] == 1024
            assert t2["engine"]["kv_compression_blocks_cached"] > 0
            assert t2["memory_governor"]["dynamic_downshifts"] >= 1

            # 3. Turn 3 at 80%+ pressure MUST hit the cached compressed KIVI blocks!
            r3 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "governed-hybrid-test",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Normal turn 1"},
                        {"role": "assistant", "content": r1.json()["choices"][0]["message"]["content"] or "OK"},
                        {"role": "user", "content": "Under 80% pressure turn 2"},
                        {"role": "assistant", "content": r2.json()["choices"][0]["message"]["content"] or "OK"},
                        {"role": "user", "content": "Turn 3 warm compressed hit"},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r3.status_code == 200
            assert r3.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= 256

            # 4. Cross 90% soft cap (34.0 GiB) -> telemetry shows step=512 & kivi_q4!
            mem_state["active"] = int(34.0 * (1024**3))
            mem_state["cache"] = 0
            t4 = client.get("/v1/telemetry").json()
            assert t4["active_kv_mode"] == "kivi_q4"
            assert t4["prefill_step_size"] == 512
            assert t4["engine"]["prefill_step_size"] == 512

            # Verify compatibility guard rejects mismatched cache vs block types cleanly
            m_kivi = backend.prefix_cache.match_prefix(
                backend._encode_prompt(
                    GenerationRequest(
                        request_id="compat-check",
                        model="governed-hybrid-test",
                        messages=[{"role": "system", "content": sys_prompt}],
                    )
                )
            )
            if m_kivi.kv_blocks:
                fp16_caches = make_rollback_cache(model, mode="rollback")
                kivi_caches = make_rollback_cache(model, mode="kivi_q4", kv_group_size=32)
                assert is_kv_blocks_compatible(m_kivi.kv_blocks, kivi_caches, block_size=64) is True
                assert is_kv_blocks_compatible(m_kivi.kv_blocks, fp16_caches, block_size=64) is False
        finally:
            backend.close()
