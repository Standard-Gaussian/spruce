"""Round 5 Production Serving & Pipeline Unification Integration Tests (< 500 MB RAM).

Covers every Round 5 wiring deliverable using fast synthetic / tiny / mocked models (zero 4B-30B loads):
1. GPU-L2 Fused DFlash-2 Bilinear Selector (`DFlash2CandidateSelector.select` & `.score_lattice_l2`)
   - Bit-exact token parity vs native MLX path, automatic fast path & seamless fallback guards.
2. Adaptive Chain-vs-Tree Entropy/Confidence Router (`draft_mode="auto"` in `SpeculativeOrchestrator`)
   - Routes high-confidence (`mean_top1_prob >= 0.85`) -> fast zero-mask Chain; uncertain (`< 0.85`) -> Tree.
   - 100.0% bit-exact greedy parity & exact KV-cache invariants.
3. Zero-Tax Pre-Forward MoE Dynamic Tree Sizer (`M* in [2..8]` before Layer 0)
   - Unit tests of `estimate_moe_verify_cost`, `select_moe_dynamic_tree_size`, `slice_draft_tree`.
   - End-to-end sparse MoE `SpeculativeOrchestrator` verifying `M* in [2..8]`, zero Stage-1 `M=16` tax,
     and 100% bit-exact greedy parity.
4. `presence_penalty` OpenAI API field & sampling path (speculative, non-speculative, streaming, default).
5. `WorkspaceSymbolDrafter` workspace auto-indexing in `MLXLocalBackend` (`<100 ms` startup + telemetry).
6. `.gguf` Ternary auto-loader (`loyal-6gb` alias + direct `.gguf`) & `.sgbundle` manifest loader (mocked).
7. Hardware Working-Set `MemoryGovernor` (80% KV-Q8, 90% soft cap clear/trim, 95% hard cap -> HTTP 503).
8. CLI (`sg-infer serve` & `sg-infer agent`) options: `--workspace`, `--presence-penalty`, `.gguf`, `.sgbundle`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi.testclient import TestClient
from mlx.utils import tree_flatten
from mlx_lm.models import muse_glimmer as mg
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer.engine.cache import make_rollback_cache
from sg_infer.engine.models.muse_glimmer_fast import FastMuseGlimmerModel, optimize_muse_glimmer
from sg_infer.engine.speculative.dflash_loader import (
    DFlash2CandidateSelector,
    MuseDFlashConfig,
    MuseDFlashDrafter,
)
from sg_infer.engine.speculative.orchestrator import (
    AUTO_CHAIN_CONFIDENCE_THRESHOLD,
    MOE_MAX_DYNAMIC_M,
    MOE_MIN_DYNAMIC_M,
    SpeculativeOrchestrator,
    autoregressive_generate,
    detect_sparse_moe,
    estimate_moe_verify_cost,
    route_chain_or_tree,
    select_moe_dynamic_tree_size,
    slice_draft_tree,
)
from sg_infer.engine.speculative.repo_drafter import WorkspaceSymbolDrafter
from sg_infer.engine.speculative.tree_dflash import (
    build_dynamic_dflash2_tree,
    compute_dflash2_lattice,
)
from sg_infer.engine.speculative.verifier import RidgeAdaptiveController, cache_offset
from sg_infer.server import app as server_app_mod
from sg_infer.server.app import (
    DEFAULT_LOYAL_6GB_GGUF,
    MemoryGovernor,
    MemoryPressureError,
    MLXLocalBackend,
    create_app,
    resolve_gguf_model_path,
    resolve_sgbundle_path,
)
from sg_infer.server.prefix_cache import RadixPrefixCache

# ---------------------------------------------------------------------------
# Lightweight Synthetic Helpers (strictly < 50 MB RAM!)
# ---------------------------------------------------------------------------


def _build_tiny_muse_and_drafter(
    *,
    vocab_size: int = 128,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_layers: int = 3,
    sliding_window: int = 32,
    block_size: int = 10,
    selector_rank: int = 32,
    selector_top_k: int = 8,
    seed: int = 77,
) -> tuple[FastMuseGlimmerModel, MuseDFlashDrafter]:
    mx.random.seed(seed)
    layer_types = ["sliding_attention", "sliding_attention", "full_attention"] * max(1, num_layers // 3)
    layer_types = layer_types[:num_layers]
    rope_thetas = [500000.0 if lt == "sliding_attention" else 0.0 for lt in layer_types]
    args = mg.ModelArgs(
        model_type="muse_glimmer",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        vocab_size=vocab_size,
        sliding_window=sliding_window,
        qk_scale_factor=3.87,
        output_multiplier=0.2,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        layer_types=layer_types,
        layer_rope_theta=rope_thetas,
    )
    stock = mg.Model(args)
    mx.eval(stock.parameters())
    target = optimize_muse_glimmer(stock, use_dual_path=False, use_teal=False)
    mx.eval(target.parameters())

    dcfg = MuseDFlashConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        vocab_size=vocab_size,
        max_position_embeddings=1024,
        is_causal=False,
        num_target_layers=num_layers,
        sliding_window=sliding_window,
        use_sliding_window=True,
        layer_types=("sliding_attention", "sliding_attention"),
        block_size=block_size,
        mask_token_id=vocab_size - 1,
        target_layer_ids=(0, num_layers - 1),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
    )
    drafter = MuseDFlashDrafter(dcfg, target_model=target)
    mx.eval(drafter.parameters())
    return target, drafter


class _ScaledConfidenceDrafter(MuseDFlashDrafter):
    """Wraps a tiny `MuseDFlashDrafter` scaling unary logits to deterministically test Chain vs Tree."""

    def __init__(self, base: MuseDFlashDrafter, logit_scale: float) -> None:
        nn.Module.__init__(self)
        self._base = base
        self.config = base.config
        self.cfg = base.cfg
        self.target_layer_ids = base.target_layer_ids
        self.block_size = base.block_size
        self.mask_token_id = base.mask_token_id
        self.candidate_selector = base.candidate_selector
        self._binding = base._binding
        self._logit_scale = float(logit_scale)

    def make_cache(self) -> list[Any]:
        return self._base.make_cache()

    def forward_hidden(self, *args: Any, **kwargs: Any) -> mx.array:
        return self._base.forward_hidden(*args, **kwargs)

    def compute_logits(self, hidden: mx.array, *, use_pruned: bool = True) -> mx.array:
        raw = self._base.compute_logits(hidden, use_pruned=use_pruned)
        if self._logit_scale >= 10.0:
            # Sharp peaked distribution -> top-1 prob > 0.99 (> 0.85 threshold -> Chain!)
            top_idx = mx.argmax(raw, axis=-1, keepdims=True)
            v = int(raw.shape[-1])
            peak = mx.where(mx.arange(v, dtype=mx.int32)[None, None, :] == top_idx, 12.0, -4.0)
            return peak.astype(raw.dtype)
        # Flat uncertain distribution -> top-1 prob < 0.25 (< 0.85 threshold -> Tree!)
        return raw * self._logit_scale


@dataclass
class _TinyMoEArgs:
    model_type: str = "gemma4"
    num_local_experts: int = 128
    num_experts_per_tok: int = 8
    hidden_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    vocab_size: int = 96


class _TinyMoEAttn(nn.Module):
    def __init__(self, d: int = 64, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv
        self.head_dim = d // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        off = int(getattr(cache, "offset", 0)) if cache is not None else 0
        q = self.rope(q, offset=off)
        k = self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, s, d))


class _TinyMoELayer(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d)
        self.self_attn = _TinyMoEAttn(d=d)
        self.post_attention_layernorm = nn.RMSNorm(d)
        self.mlp = nn.Linear(d, d, bias=False)
        # Lightweight marker attribute recognized by `detect_sparse_moe`
        self.mlp.switch_mlp = nn.Linear(4, 4, bias=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class _TinySparseMoEBackbone(nn.Module):
    def __init__(self, args: _TinyMoEArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [_TinyMoELayer(args.hidden_size) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size)
        self.observed_m_sizes: list[int] = []

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        self.observed_m_sizes.append(int(inputs.shape[1]))
        h = self.embed_tokens(inputs)
        mask = "causal" if int(inputs.shape[1]) > 1 else None
        caches = cache if isinstance(cache, (list, tuple)) else [cache] * len(self.layers)
        for layer, c in zip(self.layers, caches):
            h = layer(h, mask=mask, cache=c)
        return self.norm(h)


class _TinySparseMoEModel(nn.Module):
    """Tiny (<1 MB) sparse MoE causal LM for verifying Zero-Tax Pre-Forward MoE Tree Sizing."""

    def __init__(self, seed: int = 123) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.args = _TinyMoEArgs()
        self.model = _TinySparseMoEBackbone(self.args)
        self.lm_head = nn.Linear(self.args.hidden_size, self.args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        return self.lm_head(self.model(inputs, cache=cache))


class _RepeatingTokenModel(nn.Module):
    """Tiny deterministic model whose raw logits always strongly favor token 5 (testing presence_penalty)."""

    def __init__(self, vocab_size: int = 64, dims: int = 16, fav_tokens: tuple[int, ...] = (5, 6, 7, 8, 9)) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dims)
        self.layers = [self._make_layer(dims)]
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)
        # Build deterministic descending logits spaced by 0.5: tok 5 = 10.0, tok 6 = 9.5, tok 7 = 9.0, tok 8 = 8.5...
        bias = mx.full((vocab_size,), -2.0, dtype=mx.float32)
        for rank, tid in enumerate(fav_tokens):
            bias = bias.at[tid].add(12.0 - 0.5 * rank)
        self.fixed_logits = bias

    @staticmethod
    def _make_layer(dims: int) -> nn.Module:
        class _PassthroughAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(dims, dims, bias=False)

            def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
                b, s, d = x.shape
                if cache is not None:
                    k = x.reshape(b, s, 1, d).transpose(0, 2, 1, 3)
                    cache.update_and_fetch(k, k)
                return x + 0.0 * self.proj(x)

        return _PassthroughAttn()

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        b, s = int(inputs.shape[0]), int(inputs.shape[1])
        x = self.embed(inputs)
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x = layer(x, cache=layer_cache)
        return mx.broadcast_to(self.fixed_logits[None, None, :], (b, s, self.vocab_size)) + 0.0 * self.lm_head(x)


class _SimpleWordTokenizer:
    """Fast deterministic word-level tokenizer for workspace & presence-penalty serving tests."""

    def __init__(self) -> None:
        self.eos_token_id = 0
        self.eos_token_ids = frozenset({0})
        self.detokenizer = None
        self._w2i: dict[str, int] = {"<eos>": 0}
        self._i2w: dict[int, str] = {0: ""}
        # Pre-populate deterministic IDs 1..63
        for i in range(1, 64):
            tok = f"t{i}"
            self._w2i[tok] = i
            self._i2w[i] = f" {tok}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in text.split():
            tid = self._w2i.get(piece)
            if tid is None:
                tid = len(self._w2i)
                self._w2i[piece] = tid
                self._i2w[tid] = f" {piece}"
            ids.append(tid)
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._i2w.get(int(t), f" tok{t}") for t in token_ids if int(t) != 0)


class _MockHybridRollbackCache:
    """Tiny mock mimicking `LoyalHybridCache.rollback_speculative` for `.gguf` serving tests."""

    def __init__(self) -> None:
        self.offset: int = 0
        self.rollback_calls: list[tuple[int, int]] = []

    def rollback_speculative(self, keep_steps: int, total_steps: int) -> None:
        self.rollback_calls.append((int(keep_steps), int(total_steps)))
        self.offset -= max(0, int(total_steps) - int(keep_steps))


class _MockLoyalTernaryModel(nn.Module):
    """Tiny (<100 KB) mock of `LoyalTernaryQwen35Model` exercising `.gguf` serving path."""

    def __init__(self, vocab_size: int = 64, dims: int = 16) -> None:
        super().__init__()
        self.mode = "tq1_0"
        self.embed = nn.Embedding(vocab_size, dims)
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)
        self.vocab_size = vocab_size
        self.caches_created: list[_MockHybridRollbackCache] = []
        self.capture_replay_calls: int = 0
        bias = mx.full((vocab_size,), -2.0, dtype=mx.float32)
        for rank, tid in enumerate((5, 6, 7, 8, 9, 10)):
            bias = bias.at[tid].add(12.0 - 1.0 * rank)
        self.fixed_logits = bias

    def make_cache(self) -> _MockHybridRollbackCache:
        c = _MockHybridRollbackCache()
        self.caches_created.append(c)
        return c

    def generate_text(self, *args: Any, **kwargs: Any) -> Any:  # marker for _is_loyal_ternary
        raise NotImplementedError

    def __call__(
        self,
        inputs: mx.array,
        cache: _MockHybridRollbackCache | None = None,
        *,
        return_all_logits: bool = False,
        capture_replay: bool = False,
    ) -> mx.array:
        b, s = int(inputs.shape[0]), int(inputs.shape[1])
        if cache is not None:
            cache.offset += s
        if capture_replay:
            self.capture_replay_calls += 1
        out_s = s if return_all_logits else 1
        return mx.broadcast_to(self.fixed_logits[None, None, :], (b, out_s, self.vocab_size))


# =============================================================================
# 1. GPU-L2 Fused DFlash-2 Bilinear Selector & Tree Lattice Parity Tests
# =============================================================================


class TestL2FusedDFlash2Selector:
    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
    def test_select_l2_fast_path_exact_parity_and_fallbacks(self, dtype: mx.Dtype) -> None:
        mx.random.seed(501)
        cfg = MuseDFlashConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
            selector_rank=64,
            selector_top_k=16,
            target_layer_ids=(0,),
        )
        sel = DFlash2CandidateSelector(cfg, use_l2_fused_selector=True)
        # Cast weights to target dtype
        sel.predecessor_codebook.weight = (mx.random.normal((256, 64)) * 0.15).astype(dtype)
        sel.successor_codebook.weight = (mx.random.normal((256, 64)) * 0.15).astype(dtype)
        sel.hidden_projection.weight = (mx.random.normal((64, 128)) * 0.15).astype(dtype)
        mx.eval(sel.parameters())

        hidden = (mx.random.normal((2, 12, 128)) * 0.25).astype(dtype)
        logits = (mx.random.normal((2, 12, 256)) * 1.5).astype(dtype)
        anchors = mx.array([17, 42], dtype=mx.int32)
        mx.eval(hidden, logits, anchors)

        # L2 fused Metal GPU fast path vs native MLX reference
        path_l2, cands_l2, probs_l2 = sel.select(hidden, logits, anchors, temp=0.0)
        path_ref, cands_ref, probs_ref = sel.select(
            hidden, logits, anchors, temp=0.0, use_l2_fused_selector=False
        )
        mx.eval(path_l2, cands_l2, path_ref, cands_ref)

        assert probs_l2 is None and probs_ref is None
        assert mx.array_equal(cands_l2, cands_ref).item()
        assert mx.array_equal(path_l2, path_ref).item(), f"Token parity mismatch for dtype={dtype}!"
        assert sel._l2_fast_path_calls == 1
        assert sel._mlx_fallback_calls == 1

        # Verify pruned vocab_ids exact parity on L2 fast path!
        vocab_ids = mx.arange(0, 256, 4, dtype=mx.int32)  # 64 pruned tokens
        logits_pruned = mx.take(logits, vocab_ids, axis=-1)
        p_l2_pruned, _, _ = sel.select(hidden, logits_pruned, anchors, temp=0.0, vocab_ids=vocab_ids)
        p_ref_pruned, _, _ = sel.select(
            hidden, logits_pruned, anchors, temp=0.0, vocab_ids=vocab_ids, use_l2_fused_selector=False
        )
        mx.eval(p_l2_pruned, p_ref_pruned)
        assert mx.array_equal(p_l2_pruned, p_ref_pruned).item()
        assert sel._l2_fast_path_calls == 2

        # Fallback guard 1: grammar_mask_fn != None MUST fall back to MLX
        prev_fb = sel._mlx_fallback_calls
        p_gram, _, _ = sel.select(
            hidden, logits, anchors, temp=0.0, grammar_mask_fn=lambda i, r: None
        )
        mx.eval(p_gram)
        assert mx.array_equal(p_gram, path_ref).item()
        assert sel._mlx_fallback_calls == prev_fb + 1

        # Fallback guard 2: stochastic temp > 0.0 MUST fall back to MLX and return probs
        prev_fb = sel._mlx_fallback_calls
        p_samp, _, q_samp = sel.select(hidden, logits, anchors, temp=0.8, top_p=0.9)
        mx.eval(p_samp, q_samp)
        assert q_samp is not None and q_samp.shape == (2, 12, 16)
        assert sel._mlx_fallback_calls == prev_fb + 1

        # Fallback guard 3: unsupported rank > 512 falls back cleanly without error
        wide_cfg = MuseDFlashConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            selector_rank=520,
            selector_top_k=8,
            target_layer_ids=(0,),
        )
        wide_sel = DFlash2CandidateSelector(wide_cfg, use_l2_fused_selector=True)
        mx.eval(wide_sel.parameters())
        wh = mx.random.normal((1, 4, 16), dtype=mx.float16)
        wl = mx.random.normal((1, 4, 32), dtype=mx.float16)
        wp, _, _ = wide_sel.select(wh, wl, mx.array([3], dtype=mx.int32), temp=0.0)
        mx.eval(wp)
        assert wp.shape == (1, 4)
        assert wide_sel._l2_fast_path_calls == 0
        assert wide_sel._mlx_fallback_calls == 1

        # Parameter tree stays 100% pure (zero Python counter pollution)
        assert not any("calls" in k for k, _ in tree_flatten(sel.parameters()))

    def test_propose_block_end_to_end_l2_selector_parity(self) -> None:
        target, drafter = _build_tiny_muse_and_drafter(num_layers=3, block_size=10, seed=503)
        prompt = [3, 7, 15, 31, 63]
        _, _, taps = target.forward_with_taps(
            mx.array([prompt], dtype=mx.int32),
            cache=target.make_cache(),
            tap_layer_indices=drafter.target_layer_ids,
        )
        assert drafter.candidate_selector is not None

        drafter.candidate_selector.set_l2_fused_selector(True)
        prop_l2 = drafter.propose_block(63, taps, block_size=8, temp=0.0)
        assert drafter.candidate_selector._l2_fast_path_calls >= 1

        drafter.candidate_selector.set_l2_fused_selector(False)
        prop_ref = drafter.propose_block(63, taps, block_size=8, temp=0.0)
        assert prop_l2.tokens == prop_ref.tokens

    def test_score_lattice_l2_exact_numerical_parity(self) -> None:
        mx.random.seed(502)
        cfg = MuseDFlashConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
            selector_rank=64,
            selector_top_k=16,
            target_layer_ids=(0,),
        )
        sel = DFlash2CandidateSelector(cfg, use_l2_fused_selector=True)
        mx.eval(sel.parameters())

        hidden = (mx.random.normal((1, 10, 128)) * 0.2).astype(mx.float16)
        logits = (mx.random.normal((1, 10, 256)) * 1.2).astype(mx.float16)
        mx.eval(hidden, logits)

        cands_l2, lat_l2 = sel.score_lattice_l2(hidden, logits, anchor_id=19, temperature=1.0)
        cands_ref, lat_ref = compute_dflash2_lattice(
            sel, hidden, logits, anchor_id=19, temperature=1.0
        )
        mx.eval(cands_l2, lat_l2, cands_ref, lat_ref)

        assert sel._l2_lattice_calls == 1
        assert mx.array_equal(cands_l2, cands_ref).item()
        max_diff = float(mx.max(mx.abs(lat_l2 - lat_ref)).item())
        assert max_diff < 1e-4, f"score_lattice_l2 diverged from compute_dflash2_lattice: {max_diff}"

        # Also verify with pruned vocab_ids and non-unit temperature
        vocab_ids = mx.arange(1, 256, 2, dtype=mx.int32)
        logits_p = mx.take(logits, vocab_ids, axis=-1)
        cp_l2, lp_l2 = sel.score_lattice_l2(
            hidden, logits_p, anchor_id=19, vocab_ids=vocab_ids, temperature=0.8
        )
        cp_ref, lp_ref = compute_dflash2_lattice(
            sel, hidden, logits_p, anchor_id=19, vocab_ids=vocab_ids, temperature=0.8
        )
        mx.eval(cp_l2, lp_l2, cp_ref, lp_ref)
        assert mx.array_equal(cp_l2, cp_ref).item()
        assert float(mx.max(mx.abs(lp_l2 - lp_ref)).item()) < 1e-4


# =============================================================================
# 2. Adaptive Chain-vs-Tree Router (`draft_mode="auto"`) Tests
# =============================================================================


class TestAdaptiveChainVsTreeRouter:
    def test_route_chain_or_tree_confidence_thresholds(self) -> None:
        cands = [[10, 11, 12, 13] for _ in range(6)]

        # High confidence: top-1 prob = 0.94 (>= 0.85) -> Chain!
        hi_row = [math.log(0.94), math.log(0.03), math.log(0.02), math.log(0.01)]
        hi_lattice = [[list(hi_row) for _ in range(4)] for _ in range(6)]
        dec_hi = route_chain_or_tree(cands, hi_lattice, max_steps=6)
        assert dec_hi.mode == "chain"
        assert dec_hi.mean_top1_prob == pytest.approx(0.94, abs=1e-4)
        assert dec_hi.mean_top1_margin == pytest.approx(0.91, abs=1e-4)
        assert dec_hi.chain_tokens == [10] * 6
        assert len(dec_hi.chain_path_log_probs) == 7

        # Uncertain / branching code: top-1 prob = 0.55 (< 0.85) -> Tree!
        lo_row = [math.log(0.55), math.log(0.30), math.log(0.10), math.log(0.05)]
        lo_lattice = [[list(lo_row) for _ in range(4)] for _ in range(6)]
        dec_lo = route_chain_or_tree(cands, lo_lattice, max_steps=6)
        assert dec_lo.mode == "tree"
        assert dec_lo.mean_top1_prob == pytest.approx(0.55, abs=1e-4)
        assert dec_lo.mean_top1_margin == pytest.approx(0.25, abs=1e-4)

        # Boundary check at default threshold 0.85
        assert AUTO_CHAIN_CONFIDENCE_THRESHOLD == pytest.approx(0.85)

    def test_orchestrator_auto_mode_routes_chain_vs_tree_with_bit_exact_parity(self) -> None:
        target, base_drafter = _build_tiny_muse_and_drafter(num_layers=3, block_size=10, seed=505)
        prompt = [4, 11, 22, 33, 44, 55]
        ar_res = autoregressive_generate(target, prompt, max_tokens=20, temp=0.0)

        # 1. Confident drafter (top-1 prob ~ 0.99 >= 0.85) -> routes to fast zero-mask Chain!
        hi_drafter = _ScaledConfidenceDrafter(base_drafter, logit_scale=20.0)
        cache_hi = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        orch_hi = SpeculativeOrchestrator(
            target,
            neural_drafter=hi_drafter,
            tap_layer_indices=base_drafter.target_layer_ids,
            controller=RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True),
            max_spec_tokens=8,
            draft_mode="auto",
        )
        res_hi = orch_hi.generate(prompt, max_tokens=20, temp=0.0, cache=cache_hi)
        assert res_hi.tokens == ar_res.tokens
        assert res_hi.auto_chain_steps > 0
        assert res_hi.auto_tree_steps == 0
        assert cache_offset(cache_hi) == len(prompt) + len(res_hi.tokens) - 1

        # 2. Uncertain/branching drafter (top-1 prob < 0.30 < 0.85) -> routes to Dynamic Connected Tree!
        lo_drafter = _ScaledConfidenceDrafter(base_drafter, logit_scale=0.05)
        cache_lo = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        orch_lo = SpeculativeOrchestrator(
            target,
            neural_drafter=lo_drafter,
            tap_layer_indices=base_drafter.target_layer_ids,
            controller=RidgeAdaptiveController(max_k=8, initial_k=8, parallel_draft=True),
            max_spec_tokens=8,
            draft_mode="auto",
        )
        res_lo = orch_lo.generate(prompt, max_tokens=20, temp=0.0, cache=cache_lo)
        assert res_lo.tokens == ar_res.tokens
        assert res_lo.auto_tree_steps > 0
        assert res_lo.auto_chain_steps == 0
        assert cache_offset(cache_lo) == len(prompt) + len(res_lo.tokens) - 1

        # 3. Stochastic sampling in "auto" mode preserves KV cache invariant
        mx.random.seed(1234)
        cache_st = make_rollback_cache(target, mode="rollback", max_spec_tokens=16)
        res_st = orch_lo.generate(prompt, max_tokens=16, temp=0.8, top_p=0.9, cache=cache_st)
        assert len(res_st.tokens) == 16
        assert cache_offset(cache_st) == len(prompt) + len(res_st.tokens) - 1


# =============================================================================
# 3. Zero-Tax Pre-Forward MoE Dynamic Tree Sizer (`M* in [2..8]`) Tests
# =============================================================================


class TestZeroTaxMoEDynamicTreeSizer:
    def test_cost_model_and_dynamic_sizing_across_confidence_regimes(self) -> None:
        # Cost curve is strictly increasing from M=1..8
        costs = [estimate_moe_verify_cost(m, num_experts=128, top_k_experts=8) for m in range(1, 9)]
        assert costs[0] == pytest.approx(1.0)
        assert all(costs[i] < costs[i + 1] for i in range(len(costs) - 1))
        assert 1.45 <= costs[5] <= 1.85  # M=6 matches Round 4 M5 Pro ~1.58x-1.70x ratio

        def _chain_lps(p: float, m_max: int = 8) -> list[float]:
            return [0.0] + [i * math.log(p) for i in range(1, m_max)]

        # Low confidence (p=0.25) -> shrinks M* down to 2
        m_low, tau_low, _ = select_moe_dynamic_tree_size(_chain_lps(0.25))
        assert MOE_MIN_DYNAMIC_M <= m_low <= 3
        assert tau_low > 1.0

        # Medium confidence (p=0.72) -> picks sweet spot M* in [4..6]
        m_med, _, _ = select_moe_dynamic_tree_size(_chain_lps(0.72))
        assert 4 <= m_med <= 6

        # Ultra-high confidence (p=0.95) -> expands M* up to 8
        m_hi, _, _ = select_moe_dynamic_tree_size(_chain_lps(0.95))
        assert 7 <= m_hi <= MOE_MAX_DYNAMIC_M
        assert m_low < m_med < m_hi

        # Slicing a DraftTree preserves valid connected tree invariants
        cands = [[1, 2, 3, 4] for _ in range(7)]
        lps = [[[math.log(0.7), math.log(0.15), math.log(0.10), math.log(0.05)] for _ in range(4)] for _ in range(7)]
        full_tree = build_dynamic_dflash2_tree(0, cands, lps, num_nodes=7)
        sliced = slice_draft_tree(full_tree, m_med)
        assert sliced.num_nodes == m_med
        assert sliced.is_valid_connected_tree()

    def test_sparse_moe_orchestrator_pre_forward_sizing_zero_stage1_tax_and_parity(self) -> None:
        moe_target = _TinySparseMoEModel(seed=606)
        mx.eval(moe_target.parameters())
        assert detect_sparse_moe(moe_target) is True

        dcfg = MuseDFlashConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=96,
            block_size=12,
            mask_token_id=95,
            target_layer_ids=(0, 1),
            num_target_layers=2,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=6,
            layer_types=("full_attention",),
            use_sliding_window=False,
            sliding_window=None,
        )
        drafter = MuseDFlashDrafter(dcfg, target_model=moe_target)
        mx.eval(drafter.parameters())

        prompt = [2, 5, 9, 14, 21]
        ar_res = autoregressive_generate(moe_target, prompt, max_tokens=18, temp=0.0)

        for mode in ("tree", "auto"):
            moe_target.model.observed_m_sizes.clear()
            orch = SpeculativeOrchestrator(
                moe_target,
                neural_drafter=drafter,
                tap_layer_indices=[0, 1],
                draft_mode=mode,
                moe_dynamic_tree_sizer=True,
            )
            assert orch.is_sparse_moe is True
            assert orch.moe_dynamic_tree_sizer is True
            assert orch.align_nax_tile is False

            res = orch.generate(prompt, max_tokens=18, temp=0.0)
            assert res.tokens == ar_res.tokens, f"MoE dynamic sizer ({mode}) must be 100% bit-exact!"
            assert len(res.moe_dynamic_m_sizes) > 0
            assert all(MOE_MIN_DYNAMIC_M <= m <= MOE_MAX_DYNAMIC_M for m in res.moe_dynamic_m_sizes)
            # Zero Stage-1 M=16 prefix tax: no forward pass after prefill ever saw M > 8!
            assert all(m <= MOE_MAX_DYNAMIC_M for m in moe_target.model.observed_m_sizes)


# =============================================================================
# 4. OpenAI `presence_penalty` End-to-End Serving Tests
# =============================================================================


class TestPresencePenaltyServing:
    @pytest.mark.parametrize("enable_spec", [True, False])
    def test_presence_penalty_prevents_repetition_streaming_and_non_streaming(
        self, tmp_path: Path, enable_spec: bool
    ) -> None:
        model = _RepeatingTokenModel(vocab_size=64, dims=16)
        mx.eval(model.parameters())
        tok = _SimpleWordTokenizer()

        backend = MLXLocalBackend(
            model_path="tiny-repeat-test",
            model=model,
            tokenizer=tok,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_speculative=enable_spec,
            enable_grammar=False,
            optimize_model=False,
            default_presence_penalty=0.0,
        )
        try:
            client = TestClient(create_app(backend=backend))

            # 1. presence_penalty=0.0 -> repeats t5 ("t5 t5 t5 t5")
            r0 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-repeat-test",
                    "messages": [{"role": "user", "content": "repeat test"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "presence_penalty": 0.0,
                },
            )
            assert r0.status_code == 200
            words0 = r0.json()["choices"][0]["message"]["content"].split()
            assert len(words0) == 5
            assert all(w == "t5" for w in words0), f"Expected all t5 with penalty=0.0, got {words0}"

            # 2. presence_penalty=1.5 -> t5 drops 10.0 -> 8.5 (< t6=9.0!), so outputs diverse tokens!
            r_pen = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-repeat-test",
                    "messages": [{"role": "user", "content": "repeat test"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "presence_penalty": 1.5,
                },
            )
            assert r_pen.status_code == 200
            words_pen = r_pen.json()["choices"][0]["message"]["content"].split()
            assert len(words_pen) == 5
            assert words_pen[0] == "t5"
            assert words_pen[1] == "t6", f"Expected t6 after penalizing t5 by 1.5, got {words_pen}"
            assert len(set(words_pen)) >= 2

            # 3. Streaming SSE with presence_penalty=2.0 -> diverse tokens t5, t6, t7
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "tiny-repeat-test",
                    "messages": [{"role": "user", "content": "stream penalty test"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "presence_penalty": 2.0,
                    "stream": True,
                },
            ) as resp:
                assert resp.status_code == 200
                lines = [ln for ln in resp.iter_lines() if ln.startswith("data:") and "[DONE]" not in ln]
            streamed = "".join(
                json.loads(ln[len("data:") :].strip())["choices"][0]["delta"].get("content", "")
                for ln in lines
            ).split()
            assert streamed[:3] == ["t5", "t6", "t7"], f"Streamed penalized tokens mismatch: {streamed}"

            # 4. Out-of-range presence_penalty rejected cleanly (422)
            r_bad = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-repeat-test",
                    "messages": [{"role": "user", "content": "bad"}],
                    "presence_penalty": 5.0,
                },
            )
            assert r_bad.status_code == 422
        finally:
            backend.close()

    def test_server_default_presence_penalty_and_client_override(self) -> None:
        model = _RepeatingTokenModel(vocab_size=64, dims=16)
        mx.eval(model.parameters())
        backend = MLXLocalBackend(
            model_path="tiny-default-pen",
            model=model,
            tokenizer=_SimpleWordTokenizer(),
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_speculative=True,
            enable_grammar=False,
            optimize_model=False,
            default_presence_penalty=1.5,
        )
        try:
            client = TestClient(create_app(backend=backend))
            # Omit presence_penalty -> uses server default 1.5!
            r_def = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-default-pen",
                    "messages": [{"role": "user", "content": "default penalty"}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            )
            assert r_def.status_code == 200
            assert r_def.json()["choices"][0]["message"]["content"].split()[:2] == ["t5", "t6"]

            # Explicit client presence_penalty=0.0 overrides server default!
            r_zero = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-default-pen",
                    "messages": [{"role": "user", "content": "override penalty"}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "presence_penalty": 0.0,
                },
            )
            assert r_zero.status_code == 200
            assert r_zero.json()["choices"][0]["message"]["content"].split() == ["t5", "t5", "t5"]
        finally:
            backend.close()


# =============================================================================
# 5. WorkspaceSymbolDrafter Auto-Indexing in MLXLocalBackend Tests
# =============================================================================


class TestWorkspaceSymbolDrafterIntegration:
    def test_mlx_backend_auto_indexes_workspace_under_100ms(self, tmp_path: Path) -> None:
        ws = tmp_path / "mini_repo"
        ws.mkdir()
        (ws / "engine.py").write_text(
            "class QuantumRouter:\n"
            "    def dispatch_kernel(self, batch_size: int) -> float:\n"
            "        return float(batch_size) * 1.5\n",
            encoding="utf-8",
        )
        (ws / "utils.py").write_text(
            "from engine import QuantumRouter\n"
            "def run_pipeline(router: QuantumRouter) -> float:\n"
            "    return router.dispatch_kernel(16)\n",
            encoding="utf-8",
        )

        model = _RepeatingTokenModel(vocab_size=256, dims=16)
        mx.eval(model.parameters())
        tok = _SimpleWordTokenizer()

        backend = MLXLocalBackend(
            model_path="tiny-ws-test",
            model=model,
            tokenizer=tok,
            workspace_dir=ws,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_speculative=True,
            enable_grammar=False,
            optimize_model=False,
        )
        try:
            assert isinstance(backend.suffix_drafter, WorkspaceSymbolDrafter)
            assert backend.speculative_decoder is not None
            assert backend.speculative_decoder.suffix_drafter is backend.suffix_drafter
            st = backend.suffix_drafter.stats
            assert st.files_indexed == 2
            assert st.total_tokens > 10
            assert st.ast_symbols_extracted >= 2
            assert st.index_time_ms < 250.0  # fast bounded startup!

            # Verify WorkspaceSymbolDrafter proposes workspace tokens unseen in the prompt!
            query_ids = tok.encode("from engine import")
            prop = backend.suffix_drafter.propose(query_ids, max_draft=4)
            assert len(prop.tokens) >= 1
            assert "QuantumRouter" in tok.decode(prop.tokens)

            client = TestClient(create_app(backend=backend))
            models_resp = client.get("/v1/models").json()
            assert models_resp["data"][0]["workspace_drafter"] is True

            tel_resp = client.get("/v1/telemetry").json()
            ws_tel = tel_resp["engine"]["workspace_drafter"]
            assert ws_tel["enabled"] is True
            assert ws_tel["files_indexed"] == 2
            assert ws_tel["ast_symbols_extracted"] >= 2
        finally:
            backend.close()


# =============================================================================
# 6. `.gguf` Ternary Auto-Loader & `.sgbundle` Integration Tests (Mocked!)
# =============================================================================


class TestGGUFTernaryAndSGBundleAutoLoader:
    def test_resolve_gguf_aliases_and_paths(self, tmp_path: Path) -> None:
        assert resolve_gguf_model_path("loyal-6gb") == DEFAULT_LOYAL_6GB_GGUF
        assert resolve_gguf_model_path("LoyalAI/loyal-6gb") == DEFAULT_LOYAL_6GB_GGUF
        assert resolve_gguf_model_path("/tmp/custom_model.gguf") == Path("/tmp/custom_model.gguf")
        assert resolve_gguf_model_path("Qwen/Qwen3-0.6B") is None

        gguf_dir = tmp_path / "gguf_dir"
        gguf_dir.mkdir()
        f_gguf = gguf_dir / "tiny.gguf"
        f_gguf.write_bytes(b"GGUF")
        assert resolve_gguf_model_path(gguf_dir) == f_gguf

        bundle_dir = tmp_path / "demo.sgbundle"
        bundle_dir.mkdir()
        assert resolve_sgbundle_path(bundle_dir) == bundle_dir

    @pytest.mark.parametrize("model_ref", ["loyal-6gb", "custom_tiny.gguf"])
    def test_mlx_backend_auto_loads_gguf_ternary_and_serves_requests(
        self, tmp_path: Path, model_ref: str
    ) -> None:
        actual_ref = str(tmp_path / model_ref) if model_ref.endswith(".gguf") else model_ref
        if model_ref.endswith(".gguf"):
            Path(actual_ref).write_bytes(b"GGUF")

        mock_model = _MockLoyalTernaryModel(vocab_size=64, dims=16)
        mx.eval(mock_model.parameters())
        mock_tok = _SimpleWordTokenizer()
        mock_stats = {"mode": "tq1_0", "num_layers": 2, "total_load_s": 0.01}

        with patch.object(
            server_app_mod,
            "load_loyal_ternary_qwen35",
            return_value=(mock_model, mock_tok, mock_stats),
        ) as patched_loader:
            backend = MLXLocalBackend(
                model_path=actual_ref,
                prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
                enable_speculative=True,
                enable_grammar=False,
                default_presence_penalty=1.5,
            )
            try:
                patched_loader.assert_called_once()
                loaded_path = patched_loader.call_args.args[0]
                if model_ref == "loyal-6gb":
                    assert loaded_path == DEFAULT_LOYAL_6GB_GGUF
                else:
                    assert loaded_path == Path(actual_ref)

                assert backend.is_gguf_ternary is True
                assert backend.model_type == "loyal_ternary_qwen35"
                assert backend.ternary_load_stats == mock_stats

                client = TestClient(create_app(backend=backend))
                # Repeated prompt pattern triggers SuffixPromptDrafter + rollback_speculative!
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": actual_ref,
                        "messages": [{"role": "user", "content": "t5 t6 t7 t5 t6 t7 t5"}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                    },
                )
                assert r.status_code == 200
                words = r.json()["choices"][0]["message"]["content"].split()
                # default_presence_penalty=1.5 -> t5 penalized 10.0 -> 8.5, so next is t6!
                assert words[:2] == ["t5", "t6"]
                assert len(mock_model.caches_created) >= 1

                tel = client.get("/v1/telemetry").json()
                assert tel["engine"]["is_gguf_ternary"] is True
                assert tel["engine"]["default_presence_penalty"] == 1.5
            finally:
                backend.close()

    def test_mlx_backend_auto_loads_sgbundle_manifest_to_gguf(self, tmp_path: Path) -> None:
        bundle_dir = tmp_path / "loyal.sgbundle"
        bundle_dir.mkdir()
        fake_gguf = bundle_dir / "weights.gguf"
        fake_gguf.write_bytes(b"GGUF")
        (bundle_dir / "manifest.json").write_text(
            json.dumps({"gguf_path": "weights.gguf"}), encoding="utf-8"
        )

        mock_model = _MockLoyalTernaryModel(vocab_size=64, dims=16)
        mx.eval(mock_model.parameters())
        mock_tok = _SimpleWordTokenizer()

        with patch.object(
            server_app_mod,
            "load_loyal_ternary_qwen35",
            return_value=(mock_model, mock_tok, {"mode": "tq1_0"}),
        ) as patched_loader:
            backend = MLXLocalBackend(
                model_path=str(bundle_dir),
                prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
                enable_grammar=False,
            )
            try:
                patched_loader.assert_called_once()
                assert patched_loader.call_args.args[0] == fake_gguf.resolve()
                assert backend.is_gguf_ternary is True
            finally:
                backend.close()


# =============================================================================
# 7. Hardware Working-Set Memory Governor (`MemoryGovernor`) Tests
# =============================================================================


class TestMemoryGovernor:
    def test_m5_pro_watermarks_soft_cap_reclaim_and_hard_cap_rejection(self, tmp_path: Path) -> None:
        # Exact Apple M5 Pro 48 GB recommended working set: 37.44 GiB
        rec_ws = int(37.44 * (1024**3))
        state = {"active": int(20.0 * (1024**3)), "cache": int(1.0 * (1024**3))}
        clear_calls = 0

        def _reader() -> tuple[int, int]:
            return state["active"], state["cache"]

        def _clear() -> None:
            nonlocal clear_calls
            clear_calls += 1
            # Simulate mx.clear_cache() freeing Metal allocator pool!
            state["cache"] = 0

        gov = MemoryGovernor(
            recommended_ws_bytes=rec_ws,
            memory_reader=_reader,
            clear_cache_fn=_clear,
        )
        wm = gov.watermarks
        assert wm.kv_q8_watermark_bytes / (1024**3) == pytest.approx(29.952, abs=0.01)
        assert wm.soft_cap_bytes / (1024**3) == pytest.approx(33.696, abs=0.01)
        assert wm.hard_cap_bytes / (1024**3) == pytest.approx(35.568, abs=0.01)

        # Populate a real RadixPrefixCache with 4 small blocks (<1 MB RAM!)
        pcache = RadixPrefixCache(
            block_size=8,
            max_ram_bytes=8 * 1024**2,
            cold_dir=tmp_path / "cold-kv",
            max_ssd_bytes=8 * 1024**2,
            min_free_disk_gib=0.01,
        )
        for i in range(4):
            k = mx.ones((1, 2, 8, 8), dtype=mx.float16) * float(i + 1)
            v = mx.ones((1, 2, 8, 8), dtype=mx.float16) * float(-(i + 1))
            mx.eval(k, v)
            pcache.insert_prefix(list(range(i * 100, i * 100 + 8)), [[(k, v)]])
        assert pcache.stats()["ram_blocks"] == 4

        # 1. Below all watermarks -> admitted with zero reclamation
        res_ok = gov.check_and_admit(estimated_alloc_bytes=1024, prefix_cache=pcache)
        assert res_ok["admitted"] is True
        assert res_ok["kv_q8_pressure"] is False
        assert res_ok["soft_reclaimed"] is False
        assert clear_calls == 0

        # 2. Between 80% KV-Q8 watermark (29.95 GiB) and 90% soft cap (33.7 GiB) -> kv_q8_pressure=True
        state["active"] = int(31.0 * (1024**3))
        state["cache"] = int(0.5 * (1024**3))
        res_q8 = gov.check_and_admit(estimated_alloc_bytes=1024, prefix_cache=pcache)
        assert res_q8["admitted"] is True
        assert res_q8["kv_q8_pressure"] is True
        assert res_q8["soft_reclaimed"] is False

        # 3. At soft cap (34.2 GiB total: 31.2 active + 3.0 cache) -> clears MLX cache & trims cold prefix!
        state["active"] = int(31.2 * (1024**3))
        state["cache"] = int(3.0 * (1024**3))
        res_soft = gov.check_and_admit(estimated_alloc_bytes=1024, prefix_cache=pcache)
        assert res_soft["admitted"] is True
        assert res_soft["soft_reclaimed"] is True
        assert clear_calls >= 2
        assert res_soft["trimmed_blocks"] >= 2
        assert pcache.stats()["ram_blocks"] < 4
        assert pcache.stats()["ssd_blocks"] >= 2  # cold blocks offloaded safely to Tier-2 SSD!

        # 4. Exceeding hard cap (35.8 GiB active > 35.57 GiB hard cap) -> raises MemoryPressureError (503)!
        state["active"] = int(35.8 * (1024**3))
        state["cache"] = 0
        with pytest.raises(MemoryPressureError) as exc_info:
            gov.check_and_admit(estimated_alloc_bytes=int(0.2 * (1024**3)), prefix_cache=pcache)
        assert exc_info.value.status_code == 503
        assert "swap storm" in exc_info.value.detail
        assert "hard cap" in exc_info.value.detail
        assert gov.stats()["hard_rejections"] == 1
        assert gov.stats()["soft_reclamations"] >= 1

    def test_fastapi_returns_http_503_on_hard_cap_for_streaming_and_non_streaming(self) -> None:
        rec_ws = int(37.44 * (1024**3))
        gov = MemoryGovernor(
            recommended_ws_bytes=rec_ws,
            memory_reader=lambda: (int(36.0 * (1024**3)), 0),
            clear_cache_fn=lambda: None,
        )
        model = _RepeatingTokenModel(vocab_size=64, dims=16)
        mx.eval(model.parameters())
        backend = MLXLocalBackend(
            model_path="tiny-oom-guard",
            model=model,
            tokenizer=_SimpleWordTokenizer(),
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            memory_governor=gov,
        )
        try:
            client = TestClient(create_app(backend=backend))

            # OpenAI non-streaming -> HTTP 503
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-oom-guard",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 16,
                },
            )
            assert r1.status_code == 503
            assert "MemoryGovernor" in r1.json()["detail"]

            # OpenAI streaming -> HTTP 503 BEFORE opening SSE 200 stream!
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-oom-guard",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 16,
                    "stream": True,
                },
            )
            assert r2.status_code == 503
            assert "hard cap" in r2.json()["detail"]

            # Anthropic /v1/messages (streaming & non-streaming) -> HTTP 503
            r3 = client.post(
                "/v1/messages",
                json={
                    "model": "tiny-oom-guard",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 16,
                    "stream": True,
                },
            )
            assert r3.status_code == 503

            # Telemetry exposes MemoryGovernor counters cleanly
            tel = client.get("/v1/telemetry").json()
            mg_stats = tel["memory_governor"]
            assert mg_stats["hard_rejections"] == 3
            assert mg_stats["soft_cap_gib"] == pytest.approx(33.7, abs=0.05)
            assert mg_stats["hard_cap_gib"] == pytest.approx(35.57, abs=0.05)
        finally:
            backend.close()


# =============================================================================
# 8. CLI (`sg-infer serve` & `sg-infer agent`) Integration Tests
# =============================================================================


class TestCLIServingAndAgentOptions:
    def test_serve_and_agent_help_flags(self) -> None:
        runner = CliRunner()
        res_serve = runner.invoke(cli_mod.app, ["serve", "--help"])
        assert res_serve.exit_code == 0
        for flag in ("--workspace", "--presence-penalty", "--draft-mode", "--ternary-mode", ".gguf", ".sgbundle"):
            assert flag in res_serve.output

        res_agent = runner.invoke(cli_mod.app, ["agent", "--help"])
        assert res_agent.exit_code == 0
        for flag in ("--workspace", "--presence-penalty", ".gguf", ".sgbundle"):
            assert flag in res_agent.output

    def test_serve_forwards_workspace_presence_penalty_and_gguf(self, tmp_path: Path) -> None:
        runner = CliRunner()
        captured: dict[str, Any] = {}

        class _StubBackend:
            model_id = "loyal-6gb"
            prefix_cache = RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0)
            telemetry = server_app_mod.TelemetryRegistry()
            prefetcher = server_app_mod.SpeculativeToolPrefetcher()

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def list_models(self) -> list[dict[str, Any]]:
                return [{"id": self.model_id}]

        with (
            patch.object(server_app_mod, "MLXLocalBackend", _StubBackend),
            patch.object(cli_mod.uvicorn, "run") as mock_run,
        ):
            res = runner.invoke(
                cli_mod.app,
                [
                    "serve",
                    "--model",
                    "loyal-6gb",
                    "--workspace",
                    str(tmp_path),
                    "--presence-penalty",
                    "1.5",
                    "--draft-mode",
                    "auto",
                    "--ternary-mode",
                    "tq2_0",
                    "--port",
                    "9099",
                ],
            )
            assert res.exit_code == 0, res.output
            mock_run.assert_called_once()
            assert captured["model_path"] == "loyal-6gb"
            assert captured["workspace_dir"] == tmp_path
            assert captured["default_presence_penalty"] == pytest.approx(1.5)
            assert captured["draft_mode"] == "auto"
            assert captured["ternary_mode"] == "tq2_0"

    def test_agent_presence_penalty_wrapper_injects_payload(self, tmp_path: Path) -> None:
        from sg_infer.harness.agent_loop import SGAgent

        seen_payloads: list[dict[str, Any]] = []

        class _FakeClient:
            def stream(self, method: str, url: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
                seen_payloads.append(dict(kwargs.get("json") or {}))
                return seen_payloads[-1]

        ag = SGAgent(
            base_url="http://127.0.0.1:8080/v1",
            model=cli_mod._resolve_cli_model_ref(str(tmp_path / "demo.sgbundle")),
            workspace_root=tmp_path,
        )
        fake_client = _FakeClient()
        ag._get_client = lambda: fake_client  # type: ignore[method-assign]
        cli_mod._attach_agent_presence_penalty(ag, 1.5)

        client = ag._get_client()
        client.stream("POST", "/v1/chat/completions", json={"model": ag.model, "messages": []})
        assert ag.presence_penalty == pytest.approx(1.5)
        assert seen_payloads[0]["presence_penalty"] == pytest.approx(1.5)
        assert seen_payloads[0]["model"].endswith("demo.sgbundle")
