"""Tests for Primitive 2.3 (SSD `mmap` PLE) and Primitive 2.4 (`B4` TTT-Titans Hook).

Strictly RAM-safe (< 500 MB peak RSS): uses 16-64 MB temporary `mmap` tables in
pytest's `tmp_path` (auto-cleaned) and a lightweight synthetic MLX causal decoder.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from sg_infer.engine.memory import (
    MADV_DONTNEED,
    MADV_FREE,
    PAGE_SIZE,
    CausalPLEGate,
    PLETableConfig,
    SSDMmapPLETable,
    TTTConfig,
    TTTFastState,
    TTTTitansController,
    TTTTitansLayerAdapter,
    compute_ngram_buckets,
    get_process_rss_bytes,
)

# ---------------------------------------------------------------------------
# Tiny RAM-safe MLX Causal Transformer for TTT-Titans verification (< 1 MB)
# ---------------------------------------------------------------------------


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = nn.MultiHeadAttention(d_model, n_heads, bias=False)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, mask: mx.array | None = None, cache: object = None) -> mx.array:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, mask=mask)
        h2 = self.norm2(x)
        x = x + self.w_down(nn.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = [_TinyDecoderLayer(d_model, n_heads, d_ff) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(d_model, eps=1e-6)


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 96,
        d_model: int = 64,
        num_layers: int = 6,
        n_heads: int = 4,
        d_ff: int = 128,
        seed: int = 42,
    ) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.model = _TinyBackbone(vocab_size, d_model, num_layers, n_heads, d_ff)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        mx.eval(self.parameters())

    def __call__(self, input_ids: mx.array, cache: object = None) -> mx.array:
        h = self.model.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        mask = (
            nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(h.dtype)
            if seq_len > 1
            else None
        )
        for layer in self.model.layers:
            h = layer(h, mask=mask, cache=None)
        return self.lm_head(self.model.norm(h))


def _flatten_params(tree: object, prefix: str = "") -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten_params(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out.update(_flatten_params(v, f"{prefix}[{i}]"))
    elif isinstance(tree, mx.array):
        out[prefix] = mx.array(tree)
    return out


# ===========================================================================
# Primitive 2.3 Tests: SSD mmap PLE, SplitMix64, madvise, & CausalPLEGate
# ===========================================================================


def test_splitmix64_determinism_and_causal_prefix_continuity() -> None:
    rng = np.random.default_rng(12345)
    tokens = rng.integers(10, 50000, size=(2, 24), dtype=np.int64)
    # Include pad tokens in batch row 1 to verify pad masking invariance.
    pad_id = 0
    tokens[1, :3] = pad_id

    full_ids, full_prefix, full_mask = compute_ngram_buckets(
        tokens,
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=131071,
        pad_token_id=pad_id,
    )
    # Exact determinism
    full_ids_2, full_prefix_2, full_mask_2 = compute_ngram_buckets(
        tokens,
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=131071,
        pad_token_id=pad_id,
    )
    assert np.array_equal(full_ids, full_ids_2)
    assert np.array_equal(full_prefix, full_prefix_2)
    assert np.array_equal(full_mask, full_mask_2)
    assert full_ids.shape == (2, 24, 4)
    assert full_prefix.shape == (2, 2)
    assert int(full_ids.min()) >= 0
    assert int(full_ids.max()) < 4 * 131071

    # Prefill 8 tokens + token-by-token cached decode for remaining 16 tokens
    inc_ids_list: list[np.ndarray] = []
    inc_masks_list: list[np.ndarray] = []
    ids_p, pref, mask_p = compute_ngram_buckets(
        tokens[:, :8],
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=131071,
        prefix_tokens=None,
        pad_token_id=pad_id,
    )
    inc_ids_list.append(ids_p)
    inc_masks_list.append(mask_p)
    for t in range(8, 24):
        ids_t, pref, mask_t = compute_ngram_buckets(
            tokens[:, t : t + 1],
            orders=(2, 3),
            heads_per_order=2,
            buckets_per_head=131071,
            prefix_tokens=pref,
            pad_token_id=pad_id,
        )
        inc_ids_list.append(ids_t)
        inc_masks_list.append(mask_t)

    assert np.array_equal(np.concatenate(inc_ids_list, axis=1), full_ids)
    assert np.array_equal(np.concatenate(inc_masks_list, axis=1), full_mask)
    assert np.array_equal(pref, full_prefix)

    # Arbitrary irregular chunk splits including single-token first chunk (T=1 < max_ngram-1)
    splits = [1, 1, 3, 5, 1, 13]
    assert sum(splits) == 24
    pos = 0
    pref_c = None
    chunk_ids: list[np.ndarray] = []
    for sz in splits:
        ids_c, pref_c, _ = compute_ngram_buckets(
            tokens[:, pos : pos + sz],
            orders=(2, 3),
            heads_per_order=2,
            buckets_per_head=131071,
            prefix_tokens=pref_c,
            pad_token_id=pad_id,
        )
        chunk_ids.append(ids_c)
        pos += sz
    assert np.array_equal(np.concatenate(chunk_ids, axis=1), full_ids)
    assert np.array_equal(pref_c, full_prefix)


def test_ssd_mmap_64mb_alignment_madvise_warm_latency_and_rss(tmp_path: Path) -> None:
    # 4 heads * 131071 buckets * 64 dims * 2 bytes = 67,108,352 bytes -> aligned to exact 64.00 MB (67,108,864)
    cfg = PLETableConfig(
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=131071,
        head_dim=64,
        table_dtype="float16",
    )
    assert cfg.aligned_bytes == 64 * 1024 * 1024
    assert cfg.aligned_bytes % PAGE_SIZE == 0

    tdir = SSDMmapPLETable.write_table_file(tmp_path / "ple_64mb", cfg, seed=2026)
    rss_before = get_process_rss_bytes()
    with SSDMmapPLETable(
        tdir,
        max_rss_bytes=64 * 1024 * 1024,
        enable_async_prefetch=True,
    ) as table:
        assert table.file_bytes == 64 * 1024 * 1024
        assert table.file_bytes % PAGE_SIZE == 0
        assert table.base_address % PAGE_SIZE == 0
        assert table.telemetry.madvise_random_applied is True
        assert table.telemetry.madvise_errors == 0

        rss_after_open = get_process_rss_bytes()

        rng = np.random.default_rng(77)
        tokens = rng.integers(1, 100000, size=(1, 256), dtype=np.int64)
        flat_ids, _, _ = compute_ngram_buckets(
            tokens,
            orders=cfg.orders,
            heads_per_order=cfg.heads_per_order,
            buckets_per_head=cfg.buckets_per_head,
        )

        # Cold lookup
        t0 = time.perf_counter()
        emb_cold = table.lookup(flat_ids)
        cold_us_per_tok = ((time.perf_counter() - t0) * 1e6) / 256.0
        assert emb_cold.shape == (1, 256, cfg.embed_dim)
        rss_after_cold = get_process_rss_bytes()

        # Warm lookup benchmark (20 repeats of 256 tokens = 5120 token lookups, end-to-end hash + gather)
        # Warmup once
        _ = table.lookup_tokens(tokens)
        n_iters = 20
        t_warm_start = time.perf_counter()
        for _ in range(n_iters):
            emb_warm, _, _ = table.lookup_tokens(tokens)
        warm_total_us = (time.perf_counter() - t_warm_start) * 1e6
        warm_us_per_tok = warm_total_us / (n_iters * 256)

        # Also measure pure mmap gather warm latency
        t_gather_start = time.perf_counter()
        for _ in range(n_iters):
            _ = table.lookup(flat_ids)
        gather_us_per_tok = ((time.perf_counter() - t_gather_start) * 1e6) / (n_iters * 256)

        rss_after_warm = get_process_rss_bytes()
        rss_delta_mb = max(0.0, (rss_after_warm - rss_before) / (1024**2))
        rss_ratio = rss_delta_mb / 64.0

        print(
            f"\n[SSD mmap 64MB] cold={cold_us_per_tok:.3f} us/tok, "
            f"warm_e2e={warm_us_per_tok:.3f} us/tok, warm_gather={gather_us_per_tok:.3f} us/tok, "
            f"rss_open_delta={(rss_after_open - rss_before) / (1024**2):.2f} MB, "
            f"rss_cold_delta={(rss_after_cold - rss_before) / (1024**2):.2f} MB, "
            f"rss_warm_delta={rss_delta_mb:.2f} MB (ratio={rss_ratio:.3f})"
        )

        assert np.array_equal(emb_cold, emb_warm)
        assert warm_us_per_tok < 5.0, f"Warm lookup too slow: {warm_us_per_tok:.3f} us/tok"
        assert gather_us_per_tok < 2.0, f"Warm gather too slow: {gather_us_per_tok:.3f} us/tok"
        # RSS growth must remain bounded relative to the 64 MB disk table
        assert (rss_after_warm - rss_before) < 64 * 1024 * 1024
        assert (rss_after_open - rss_before) < 4 * 1024 * 1024
        assert rss_ratio < 0.50

    # Also verify ctypes libc.madvise path works cleanly on O_RDONLY mapping
    with SSDMmapPLETable(
        tmp_path / "ple_64mb",
        max_rss_bytes=32 * 1024 * 1024,
        enable_async_prefetch=False,
        use_ctypes_madvise=True,
    ) as table_ctypes:
        assert table_ctypes.telemetry.madvise_random_applied is True
        ticket = table_ctypes.prefetch_for_tokens(tokens)
        assert ticket.wait(timeout=2.0)
        assert table_ctypes.telemetry.madvise_errors == 0
        assert table_ctypes.telemetry.madvise_willneed_calls > 0


def test_async_madvise_willneed_prefetch_and_madv_free_eviction(tmp_path: Path) -> None:
    # 16 MB temp table: 4 heads * 32768 buckets * 64 dims * 2 bytes = 16.00 MB (1024 pages)
    cfg = PLETableConfig(
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=32768,
        head_dim=64,
        table_dtype="float16",
    )
    assert cfg.aligned_bytes == 16 * 1024 * 1024

    # Tight 2 MB resident page-cache watermark (128 16 KB pages) to guarantee LRU eviction triggers.
    max_rss = 2 * 1024 * 1024
    with SSDMmapPLETable.create(
        tmp_path / "ple_16mb",
        cfg,
        seed=999,
        max_rss_bytes=max_rss,
        evict_target_ratio=0.75,
        enable_async_prefetch=True,
    ) as table:
        rng = np.random.default_rng(314)
        expected_advice = MADV_FREE if sys.platform == "darwin" else MADV_DONTNEED
        assert table.telemetry.eviction_advice_used == expected_advice

        # Schedule overlapped async prefetches via worker thread
        tickets = []
        for _ in range(4):
            toks = rng.integers(1, 50000, size=(1, 32), dtype=np.int64)
            tickets.append(table.prefetch_for_tokens(toks))
        for tk in tickets:
            assert tk.wait(timeout=5.0) is True
            assert tk.unique_pages > 0
            assert tk.madvise_calls > 0

        assert table.telemetry.prefetch_jobs_completed == 4
        assert table.telemetry.madvise_willneed_calls > 0
        assert table.telemetry.madvise_willneed_pages > 0
        assert table.telemetry.madvise_errors == 0

        # Touch a distinct cold batch first, then enough subsequent batches to force watermark eviction
        cold_tokens = np.arange(1, 17, dtype=np.int64)[None, :]
        cold_flat, _, _ = compute_ngram_buckets(
            cold_tokens, orders=cfg.orders, heads_per_order=cfg.heads_per_order, buckets_per_head=cfg.buckets_per_head
        )
        cold_pages = np.unique(table._bucket_ids_to_pages(cold_flat))
        _ = table.lookup(cold_flat)

        # Touch many hot pages so total touched pages far exceeds 128-page (2 MB) watermark
        hot_flat_last = None
        for step in range(12):
            hot_toks = rng.integers(10000 + step * 5000, 15000 + step * 5000, size=(1, 64), dtype=np.int64)
            hot_flat, _, _ = compute_ngram_buckets(
                hot_toks,
                orders=cfg.orders,
                heads_per_order=cfg.heads_per_order,
                buckets_per_head=cfg.buckets_per_head,
            )
            _ = table.lookup(hot_flat)
            hot_flat_last = hot_flat

        assert table.telemetry.madvise_evict_calls > 0
        assert table.telemetry.madvise_evicted_pages > 0
        assert table.telemetry.madvise_errors == 0
        # Watermark check enforces tracked pages stay bounded
        table.evict_cold_pages()
        assert table.tracked_resident_bytes <= max_rss

        # Verify LRU priority: latest hot pages remain tracked, oldest cold pages were mostly evicted
        assert hot_flat_last is not None
        hot_pages = np.unique(table._bucket_ids_to_pages(hot_flat_last))
        hot_kept = int(np.count_nonzero(table._page_last_touch[hot_pages]))
        cold_kept = int(np.count_nonzero(table._page_last_touch[cold_pages]))
        assert hot_kept >= cold_kept

        # Explicit full cold eviction down to 0 pages
        evicted_rest = table.evict_cold_pages(target_pages=0)
        assert evicted_rest > 0
        assert table.tracked_resident_pages == 0
        assert table.telemetry.madvise_errors == 0


def test_causal_ple_gate_step0_identity_and_cached_vs_uncached_parity(tmp_path: Path) -> None:
    cfg = PLETableConfig(
        orders=(2, 3),
        heads_per_order=2,
        buckets_per_head=16384,
        head_dim=32,
        table_dtype="float16",
    )
    with SSDMmapPLETable.create(tmp_path / "ple_gate", cfg, seed=101, enable_async_prefetch=False) as table:
        mx.random.seed(7)
        bsz, seq_len, hidden_size = 2, 20, 64
        tokens = np.random.default_rng(7).integers(1, 5000, size=(bsz, seq_len), dtype=np.int64)
        h_in = mx.random.normal((bsz, seq_len, hidden_size), dtype=mx.float32)

        # 1) Step-0 zero-init out_proj -> exact 0.0 bit-identity
        gate_zero = CausalPLEGate(
            hidden_size=hidden_size,
            embed_dim=cfg.embed_dim,
            layer_indices=(2, 6),
            gate_dim=32,
            conv_kernel_size=3,
            zero_init_out=True,
        )
        out_zero = gate_zero(h_in, tokens, table=table, layer_idx=2, session_id="zero_s", is_cached_step=False)
        mx.eval(out_zero)
        assert float(mx.max(mx.abs(out_zero - h_in)).item()) == 0.0

        # 2) Non-zero out_proj -> full RMSNorm + dot-product gate + causal depthwise Conv1d parity
        gate = CausalPLEGate(
            hidden_size=hidden_size,
            embed_dim=cfg.embed_dim,
            layer_indices=(2, 6),
            gate_dim=32,
            conv_kernel_size=3,
            zero_init_out=False,
        )
        mx.eval(gate.parameters())

        # Uncached full-sequence forward across both layers
        emb_full, mask_full = gate.lookup_session_embeddings(
            table, tokens, session_id="full", is_cached_step=False
        )
        h_full_l2 = gate.apply_layer(
            2, h_in, emb_full, non_pad_mask=mask_full, session_id="full", is_cached_step=False
        )
        h_full_l6 = gate.apply_layer(
            6, h_full_l2, emb_full, non_pad_mask=mask_full, session_id="full", is_cached_step=False
        )
        mx.eval(h_full_l2, h_full_l6)
        # Ensure non-trivial delta was actually applied
        assert float(mx.max(mx.abs(h_full_l6 - h_in)).item()) > 1e-4

        # Cached prefill (first 6 tokens) + token-by-token incremental decode (remaining 14 tokens)
        prefill_n = 6
        emb_p, mask_p = gate.lookup_session_embeddings(
            table, tokens[:, :prefill_n], session_id="cached", is_cached_step=False
        )
        h_l2_p = gate.apply_layer(
            2,
            h_in[:, :prefill_n, :],
            emb_p,
            non_pad_mask=mask_p,
            session_id="cached",
            is_cached_step=False,
        )
        h_l6_p = gate.apply_layer(
            6,
            h_l2_p,
            emb_p,
            non_pad_mask=mask_p,
            session_id="cached",
            is_cached_step=False,
        )
        l2_steps = [h_l2_p]
        l6_steps = [h_l6_p]

        for t in range(prefill_n, seq_len):
            emb_t, mask_t = gate.lookup_session_embeddings(
                table, tokens[:, t : t + 1], session_id="cached", is_cached_step=True
            )
            h_l2_t = gate.apply_layer(
                2,
                h_in[:, t : t + 1, :],
                emb_t,
                non_pad_mask=mask_t,
                session_id="cached",
                is_cached_step=True,
            )
            h_l6_t = gate.apply_layer(
                6,
                h_l2_t,
                emb_t,
                non_pad_mask=mask_t,
                session_id="cached",
                is_cached_step=True,
            )
            l2_steps.append(h_l2_t)
            l6_steps.append(h_l6_t)

        h_inc_l2 = mx.concatenate(l2_steps, axis=1)
        h_inc_l6 = mx.concatenate(l6_steps, axis=1)
        mx.eval(h_inc_l2, h_inc_l6)

        # Verify exact state shapes: prefix_tokens [B, max_ngram - 1], conv_state [B, gate_dim, K - 1]
        sess = gate.get_session("cached")
        assert sess.prefix_tokens is not None
        assert sess.prefix_tokens.shape == (bsz, cfg.max_ngram - 1)
        assert sess.conv_states[2].shape == (bsz, 32, 2)
        assert sess.conv_states[6].shape == (bsz, 32, 2)

        diff_l2 = float(mx.max(mx.abs(h_full_l2 - h_inc_l2)).item())
        diff_l6 = float(mx.max(mx.abs(h_full_l6 - h_inc_l6)).item())
        assert diff_l2 < 1e-5, f"Layer 2 cached vs uncached drift: {diff_l2}"
        assert diff_l6 < 1e-5, f"Layer 6 cached vs uncached drift: {diff_l6}"


# ===========================================================================
# Primitive 2.4 Tests: B4 TTT-Titans Fast-Weight Hook
# ===========================================================================


def test_ttt_config_validation_and_flagship_fp32_state_budget() -> None:
    # Flagship 3-layer upper decoder geometry (e.g. Gemma-4 26B layers 25, 27, 29)
    cfg = TTTConfig(
        layer_indices=(25, 27, 29),
        d_model=2560,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=8192,
    )
    ctrl = TTTTitansController(cfg, seed=11)
    state = ctrl.create_session("flagship")

    # 3 layers * (256*128 + 256 + 128*256 + 128) * 4 bytes * 2 (W_fast + M_fast) = 1,582,080 bytes (~1.509 MB)
    assert state.memory_bytes() == 1_582_080
    assert state.memory_bytes() == cfg.expected_state_bytes()
    assert state.memory_mb() <= 3.0
    assert abs(state.memory_mb() - 1.5088) < 1e-3

    # Verify strict FP32 enforcement on every W_fast & M_fast array
    for idx in cfg.layer_indices:
        for arr in (*state.W_fast[idx], *state.M_fast[idx]):
            assert arr.dtype == mx.float32

    with pytest.raises(ValueError, match="float32"):
        TTTConfig(layer_indices=(25, 27, 29), d_model=2560, fast_weight_dtype="float16")

    # Direct TTTFastState FP32 guard
    bad_w = {25: tuple(a.astype(mx.float16) for a in state.W_fast[25])}  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="float32"):
        TTTFastState(session_id="bad", W_fast=bad_w, M_fast={25: state.M_fast[25]})


def test_ttt_below_8k_strict_bypass_and_bit_exact_identity() -> None:
    model = _TinyCausalLM(vocab_size=96, d_model=64, num_layers=6, n_heads=4, d_ff=128, seed=101)
    cfg = TTTConfig(
        layer_indices=(3, 4, 5),
        d_model=64,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=8192,
    )
    ctrl = TTTTitansController(cfg, seed=202)
    ctrl.create_session("short_sess")

    # Test both short (128 tokens) and mid-length (4096 tokens, still < 8192) prompts
    short_ids = mx.array(np.random.default_rng(1).integers(0, 96, size=(1, 128), dtype=np.int32))
    mid_ids = mx.array(np.random.default_rng(2).integers(0, 96, size=(1, 4096), dtype=np.int32))

    for ids in (short_ids, mid_ids):
        stats = ctrl.adapt_prefill(model, ids, session_id="short_sess")
        assert stats.bypassed is True
        assert stats.adapted is False
        assert stats.chunks_processed == 0
        assert stats.adapt_time_ms == 0.0
        assert stats.fast_delta_norm == 0.0
        assert ctrl.get_session("short_sess").dirty is False

    # Forward logits MUST be bit-for-bit identical (exact 0.0 max_abs_diff)
    logits_base = model(short_ids)
    logits_ctrl = ctrl.forward_model(model, short_ids, session_id="short_sess")
    mx.eval(logits_base, logits_ctrl)
    assert float(mx.max(mx.abs(logits_base - logits_ctrl)).item()) == 0.0

    # Per-layer hook also returns the exact same array when clean
    h_test = mx.random.normal((1, 16, 64), dtype=mx.float32)
    h_hooked = ctrl.apply_layer_hook(4, h_test, session_id="short_sess")
    assert h_hooked is h_test


def test_ttt_adaptation_nll_reduction_and_base_weights_frozen() -> None:
    model = _TinyCausalLM(vocab_size=64, d_model=64, num_layers=6, n_heads=4, d_ff=128, seed=7)
    base_snapshot = _flatten_params(model.parameters())
    mx.eval(*base_snapshot.values())

    cfg = TTTConfig(
        layer_indices=(3, 4, 5),
        d_model=64,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=8192,  # default stays 8192; unit-overridden in adapt_prefill below
        chunk_size=128,
        context_overlap=64,
        lr=0.08,
        momentum_beta=0.9,
        forget_alpha=0.02,
        surprise_scale=1.5,
        surprise_threshold=0.0,
        max_fast_delta_norm=2.0,
    )
    ctrl = TTTTitansController(cfg, seed=303)
    ctrl.create_session("fact_sess")

    # Structured repeated key-value fact motif repeated across 2560 tokens (20 chunks)
    # Pattern: [KEY_START, key_id, ARROW, val_a, val_b, val_c, SEP, ...]
    fact_motif = np.array(
        [
            1, 12, 2, 34, 45, 56, 3,
            1, 18, 2, 21, 33, 44, 3,
            1, 25, 2, 51, 62, 19, 3,
            1, 31, 2, 14, 28, 42, 3,
        ],
        dtype=np.int32,
    )
    reps = (2560 // len(fact_motif)) + 1
    prefill_np = np.tile(fact_motif, reps)[:2560][None, :]
    probe_np = np.tile(fact_motif, 3)[None, :]  # 84-token fact recall probe

    prefill_ids = mx.array(prefill_np)
    probe_ids = mx.array(probe_np)

    nll_before = ctrl.evaluate_nll(model, probe_ids, session_id="fact_sess")
    stats = ctrl.adapt_prefill(
        model,
        prefill_ids,
        session_id="fact_sess",
        trigger_min_tokens=256,  # unit override to test fast convergence cleanly
    )
    nll_after = ctrl.evaluate_nll(model, probe_ids, session_id="fact_sess")
    nll_drop_pct = ((nll_before - nll_after) / max(1e-9, nll_before)) * 100.0
    ppl_before = float(np.exp(nll_before))
    ppl_after = float(np.exp(nll_after))
    ppl_drop_pct = ((ppl_before - ppl_after) / max(1e-9, ppl_before)) * 100.0

    print(
        f"\n[TTT-Titans Fact Probe] NLL before={nll_before:.4f} -> after={nll_after:.4f} "
        f"({nll_drop_pct:+.2f}% NLL drop, PPL {ppl_before:.2f} -> {ppl_after:.2f} [{ppl_drop_pct:+.2f}%]), "
        f"delta_norm={stats.fast_delta_norm:.4f}, state={stats.state_mb:.4f} MB, time={stats.adapt_time_ms:.1f} ms"
    )

    assert stats.adapted is True
    assert stats.bypassed is False
    assert stats.chunks_processed == 20
    assert stats.fast_delta_norm > 0.0
    assert stats.fast_delta_norm <= cfg.max_fast_delta_norm
    assert ctrl.get_session("fact_sess").dirty is True
    assert ctrl.get_session("fact_sess").ema_mu is not None
    assert nll_after < nll_before * 0.85, (
        f"Expected >=15% NLL drop on repeated structured facts, got {nll_drop_pct:.2f}%"
    )

    # Verify ALL base model weights remain 100% bit-identical (strictly W_fast-only updates)
    after_params = _flatten_params(model.parameters())
    assert set(base_snapshot.keys()) == set(after_params.keys())
    for name, before_arr in base_snapshot.items():
        diff = float(mx.max(mx.abs(before_arr - after_params[name])).item())
        assert diff == 0.0, f"Base model weight {name} mutated during TTT adaptation (diff={diff})"


def test_ttt_titans_update_math_and_delta_norm_clamp() -> None:
    # 1) Exact analytical verification of Titans momentum + forget decay step
    cfg_math = TTTConfig(
        layer_indices=(0,),
        d_model=16,
        d_bottleneck=8,
        d_hidden=12,
        lr=0.1,
        momentum_beta=0.9,
        forget_alpha=0.05,
        max_fast_delta_norm=100.0,
    )
    adapter = TTTTitansLayerAdapter(cfg_math, seed=55)
    w_init = adapter.w_init_tuple()
    w0, m0 = adapter.make_initial_fast_state()
    g1 = tuple(mx.ones_like(w, dtype=mx.float32) * 0.25 for w in w_init)
    g2 = tuple(mx.ones_like(w, dtype=mx.float32) * -0.5 for w in w_init)

    w1, m1 = adapter.compute_titans_update(w0, m0, g1, lr_mult=1.0)
    w2, m2 = adapter.compute_titans_update(w1, m1, g2, lr_mult=1.0)
    mx.eval(*w1, *m1, *w2, *m2)

    for i in range(4):
        exp_m1 = 0.9 * m0[i] - 0.1 * g1[i]
        exp_w1 = 0.95 * w0[i] + 0.05 * w_init[i] + exp_m1
        exp_m2 = 0.9 * exp_m1 - 0.1 * g2[i]
        exp_w2 = 0.95 * exp_w1 + 0.05 * w_init[i] + exp_m2
        mx.eval(exp_m1, exp_w1, exp_m2, exp_w2)
        assert float(mx.max(mx.abs(m1[i] - exp_m1)).item()) < 1e-6
        assert float(mx.max(mx.abs(w1[i] - exp_w1)).item()) < 1e-6
        assert float(mx.max(mx.abs(m2[i] - exp_m2)).item()) < 1e-6
        assert float(mx.max(mx.abs(w2[i] - exp_w2)).item()) < 1e-6

    # 2) Strict clamp enforcement under extreme gradients & aggressive lr
    model = _TinyCausalLM(vocab_size=64, d_model=64, num_layers=6, n_heads=4, d_ff=128, seed=19)
    cfg_clamp = TTTConfig(
        layer_indices=(3, 4, 5),
        d_model=64,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=64,
        chunk_size=64,
        context_overlap=16,
        lr=25.0,
        momentum_beta=0.95,
        forget_alpha=0.01,
        max_grad_norm=100.0,
        max_fast_delta_norm=2.0,
    )
    ctrl = TTTTitansController(cfg_clamp, seed=404)
    ids = mx.array(np.random.default_rng(19).integers(0, 64, size=(1, 512), dtype=np.int32))
    stats = ctrl.adapt_prefill(model, ids, session_id="clamp_sess")
    assert stats.adapted is True
    assert stats.fast_delta_norm <= 2.0
    assert ctrl.fast_delta_norm("clamp_sess") <= 2.0
    # Ensure clamp actually saturated near the boundary (2.0) rather than staying near 0
    assert stats.fast_delta_norm > 1.9
    for idx, norm in stats.layer_delta_norms.items():
        assert norm <= 2.0, f"Layer {idx} delta norm {norm} exceeded 2.0"


def test_ttt_constant_memory_8k_16k_32k_scaling() -> None:
    rss_before_ttt = get_process_rss_bytes()
    model = _TinyCausalLM(vocab_size=64, d_model=64, num_layers=6, n_heads=4, d_ff=128, seed=88)
    # Use real default trigger_min_tokens=8192 and flagship d_bottleneck=128, d_hidden=256 on 3 upper layers
    cfg = TTTConfig(
        layer_indices=(3, 4, 5),
        d_model=64,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=8192,
        chunk_size=128,
        context_overlap=64,
        max_fast_delta_norm=2.0,
    )
    ctrl = TTTTitansController(cfg, seed=505)

    # Structured motif tiled out to 8K, 16K, and 32K tokens
    motif = np.array([5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 7, 13, 19], dtype=np.int32)
    probe_8k = mx.array(np.tile(motif, 4)[None, :])
    observed_bytes: list[int] = []

    for ctx_len in (8192, 16384, 32768):
        seq = np.tile(motif, (ctx_len // len(motif)) + 1)[:ctx_len][None, :]
        ids = mx.array(seq)
        sid = f"ctx_{ctx_len}"
        nll_pre = ctrl.evaluate_nll(model, probe_8k, session_id=sid)
        stats = ctrl.adapt_prefill(model, ids, session_id=sid)
        nll_post = ctrl.evaluate_nll(model, probe_8k, session_id=sid)
        drop_pct = ((nll_pre - nll_post) / max(1e-9, nll_pre)) * 100.0
        state = ctrl.get_session(sid)

        print(
            f"\n[TTT-Titans {ctx_len // 1024}K] NLL {nll_pre:.4f} -> {nll_post:.4f} ({drop_pct:+.2f}%), "
            f"chunks={stats.chunks_processed}, state={state.memory_mb():.4f} MB, "
            f"delta_norm={stats.fast_delta_norm:.4f}, time={stats.adapt_time_ms:.1f} ms"
        )

        assert stats.adapted is True
        assert stats.bypassed is False
        assert stats.chunks_processed == ctx_len // 128
        assert stats.fast_delta_norm <= cfg.max_fast_delta_norm
        assert nll_post < nll_pre
        assert state.memory_bytes() == 1_582_080  # exact 1.5088 MB flagship footprint
        assert state.memory_mb() <= 3.0
        observed_bytes.append(state.memory_bytes())
        ctrl.delete_session(sid)

    # Strictly constant O(1) fast-weight state across 8K -> 16K -> 32K!
    assert observed_bytes == [1_582_080, 1_582_080, 1_582_080]
    assert (get_process_rss_bytes() - rss_before_ttt) < 256 * 1024 * 1024


def test_ttt_strict_per_session_isolation_and_bit_exact_reset() -> None:
    model = _TinyCausalLM(vocab_size=64, d_model=64, num_layers=6, n_heads=4, d_ff=128, seed=123)
    cfg = TTTConfig(
        layer_indices=(3, 4, 5),
        d_model=64,
        d_bottleneck=128,
        d_hidden=256,
        trigger_min_tokens=256,
        chunk_size=128,
        context_overlap=64,
        lr=0.08,
    )
    ctrl = TTTTitansController(cfg, seed=606)
    ctrl.create_session("sess_a")
    ctrl.create_session("sess_b")

    seq_a = mx.array(np.tile(np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32), 64)[None, :])
    seq_b = mx.array(np.tile(np.array([50, 51, 52, 53, 54, 55, 56, 57], dtype=np.int32), 64)[None, :])
    probe = mx.array(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53]], dtype=np.int32))

    base_logits = model(probe)
    mx.eval(base_logits)

    # Adapt only sess_a
    stats_a = ctrl.adapt_prefill(model, seq_a, session_id="sess_a")
    assert stats_a.adapted is True
    assert stats_a.fast_delta_norm > 0.0

    logits_a_before_b = ctrl.forward_model(model, probe, session_id="sess_a")
    logits_b_clean = ctrl.forward_model(model, probe, session_id="sess_b")
    mx.eval(logits_a_before_b, logits_b_clean)

    # sess_a changed predictions; sess_b is 100% untouched (bit-exact 0.0 vs base)
    assert float(mx.max(mx.abs(logits_a_before_b - base_logits)).item()) > 1e-4
    assert float(mx.max(mx.abs(logits_b_clean - base_logits)).item()) == 0.0
    assert ctrl.get_session("sess_b").dirty is False
    assert ctrl.fast_delta_norm("sess_b") == 0.0

    # Now adapt sess_b on disjoint pattern; verify sess_a is 100% unaffected
    stats_b = ctrl.adapt_prefill(model, seq_b, session_id="sess_b")
    assert stats_b.adapted is True
    logits_a_after_b = ctrl.forward_model(model, probe, session_id="sess_a")
    logits_b_adapted = ctrl.forward_model(model, probe, session_id="sess_b")
    mx.eval(logits_a_after_b, logits_b_adapted)

    assert float(mx.max(mx.abs(logits_a_after_b - logits_a_before_b)).item()) == 0.0
    assert float(mx.max(mx.abs(logits_b_adapted - logits_a_after_b)).item()) > 1e-4

    # Reset sess_a -> bit-exact restoration to W_init, zero momentum, exact 0.0 logit diff vs base
    reset_state_a = ctrl.reset_session("sess_a")
    assert reset_state_a.dirty is False
    assert reset_state_a.ema_mu is None
    assert ctrl.fast_delta_norm("sess_a") == 0.0
    for idx in cfg.layer_indices:
        w_init = ctrl.adapters[idx].w_init_tuple()
        for fw, iw, mw in zip(reset_state_a.W_fast[idx], w_init, reset_state_a.M_fast[idx], strict=True):
            assert float(mx.max(mx.abs(fw - iw)).item()) == 0.0
            assert float(mx.max(mx.abs(mw)).item()) == 0.0

    logits_a_reset = ctrl.forward_model(model, probe, session_id="sess_a")
    mx.eval(logits_a_reset)
    assert float(mx.max(mx.abs(logits_a_reset - base_logits)).item()) == 0.0
    # sess_b must still retain its adapted state!
    assert ctrl.get_session("sess_b").dirty is True
    logits_b_still = ctrl.forward_model(model, probe, session_id="sess_b")
    mx.eval(logits_b_still)
    assert float(mx.max(mx.abs(logits_b_still - logits_b_adapted)).item()) == 0.0
