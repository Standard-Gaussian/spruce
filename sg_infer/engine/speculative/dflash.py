"""Native Apple Silicon MLX DFlash-2 / DSpark Block-Diffusion Speculative Drafter.

Denoises an entire masked block of K candidate tokens (`block_size = 8` or `16`) in ONE single
parallel forward pass (zero sequential draft loop!) using:
1. A lightweight 4-layer bidirectional block-diffusion transformer (`DFlashBlockDrafter`) that
   injects target model intermediate hidden-state KV features (`target_hidden_taps`) via
   cross-attention.
2. An optional DSpark low-rank Markov refinement head (`markov_rank = 256`) that sequentially
   conditions token `i` on token `i-1` in tiny rank-256 space to suppress suffix decay on
   positions 5..16.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn

from sg_infer.engine.speculative.verifier import (
    apply_lm_head,
    apply_logit_mask,
    extract_embed_tokens,
    logits_to_probs,
    sample_from_probs,
)
from sg_infer.types import DraftProposal


def default_tap_layers(num_target_layers: int, num_taps: int = 4) -> list[int]:
    """Select evenly spaced intermediate target layer indices for DFlash-2 KV feature injection."""
    if num_target_layers <= 0:
        return []
    if num_taps <= 1:
        return [num_target_layers - 1]
    if num_target_layers <= num_taps:
        return list(range(num_target_layers))
    step = (num_target_layers - 1) / float(num_taps - 1)
    indices = [round(i * step) for i in range(num_taps)]
    # Deduplicate while preserving ascending order
    seen: set[int] = set()
    out: list[int] = []
    for idx in indices:
        idx = max(0, min(num_target_layers - 1, idx))
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


@dataclass
class DFlashConfig:
    """Configuration for `DFlashBlockDrafter` (DFlash-2 + optional DSpark Markov head)."""

    vocab_size: int
    target_hidden_size: int
    d_model: int = 512
    num_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1024
    max_block_size: int = 16
    num_taps: int = 4
    use_markov_head: bool = True
    markov_rank: int = 256
    rms_norm_eps: float = 1e-6


class _DFlashBlockLayer(nn.Module):
    """Single DFlash-2 block-diffusion layer: bidirectional block self-attn + target tap cross-attn + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 1. Bidirectional block self-attention
        self.self_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.sq_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.sk_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.sv_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.so_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # 2. Target intermediate hidden-state KV cross-attention
        self.cross_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.cq_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.ck_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.cv_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.co_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        # 3. SwiGLU FFN
        self.ffn_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, target_ctx: mx.array) -> mx.array:
        bsz, blk_len, _ = x.shape
        ctx_len = int(target_ctx.shape[1])

        # Bidirectional self-attention over the entire masked block (anchor + K masked slots)
        h = self.self_norm(x)
        sq = self.sq_proj(h).reshape(bsz, blk_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        sk = self.sk_proj(h).reshape(bsz, blk_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        sv = self.sv_proj(h).reshape(bsz, blk_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        s_out = mx.fast.scaled_dot_product_attention(sq, sk, sv, scale=self.scale, mask=None)
        s_out = s_out.transpose(0, 2, 1, 3).reshape(bsz, blk_len, self.d_model)
        x = x + self.so_proj(s_out)

        # Cross-attention injecting target model intermediate hidden-state KV features
        h_c = self.cross_norm(x)
        cq = self.cq_proj(h_c).reshape(bsz, blk_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        ck = self.ck_proj(target_ctx).reshape(bsz, ctx_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        cv = self.cv_proj(target_ctx).reshape(bsz, ctx_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        c_out = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=self.scale, mask=None)
        c_out = c_out.transpose(0, 2, 1, 3).reshape(bsz, blk_len, self.d_model)
        x = x + self.co_proj(c_out)

        # SwiGLU feed-forward
        h_f = self.ffn_norm(x)
        x = x + self.down_proj(nn.silu(self.gate_proj(h_f)) * self.up_proj(h_f))
        return x


class DSparkMarkovHead(nn.Module):
    """Low-rank Markov refinement head (default rank=256) suppressing suffix decay on positions 5..16.

    Projects block states into a tiny rank-`r` bottleneck, sequentially conditions position `i`
    on position `i-1`'s refined state via a gated transition in `R^r`, then projects back with
    a residual skip connection to `R^{d_model}`.
    """

    def __init__(self, d_model: int, markov_rank: int = 256, rms_norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.markov_rank = markov_rank
        self.in_norm = nn.RMSNorm(d_model, eps=rms_norm_eps)
        self.down_proj = nn.Linear(d_model, markov_rank, bias=False)
        self.trans_proj = nn.Linear(markov_rank, markov_rank, bias=False)
        self.gate_proj = nn.Linear(markov_rank * 2, markov_rank, bias=True)
        self.out_norm = nn.RMSNorm(markov_rank, eps=rms_norm_eps)
        self.up_proj = nn.Linear(markov_rank, d_model, bias=False)

    def __call__(self, h_block: mx.array) -> mx.array:
        # h_block: [B, K, d_model]
        k = int(h_block.shape[1])
        if k <= 1:
            return h_block
        z_all = self.down_proj(self.in_norm(h_block))  # [B, K, r]

        refined: list[mx.array] = [z_all[:, 0, :]]
        prev = z_all[:, 0, :]
        for i in range(1, k):
            cur = z_all[:, i, :]
            gate = mx.sigmoid(self.gate_proj(mx.concatenate([cur, prev], axis=-1)))
            cand = nn.silu(self.trans_proj(prev))
            state = cur + gate * cand
            refined.append(state)
            prev = state

        z_refined = mx.stack(refined, axis=1)  # [B, K, r]
        return h_block + self.up_proj(self.out_norm(z_refined))


class DFlashBlockDrafter(nn.Module):
    """Native Apple Silicon MLX DFlash-2 / DSpark Block-Diffusion Speculative Drafter."""

    def __init__(
        self,
        cfg: DFlashConfig,
        *,
        target_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.mask_embedding = mx.zeros((1, 1, cfg.d_model))
        self.block_pos_embed = nn.Embedding(cfg.max_block_size + 1, cfg.d_model)

        # Target intermediate hidden-tap fusion -> d_model context for cross-attention
        self.tap_norm = nn.RMSNorm(cfg.target_hidden_size, eps=cfg.rms_norm_eps)
        self.tap_proj = nn.Linear(cfg.target_hidden_size, cfg.d_model, bias=False)
        self.tap_fuse_proj = nn.Linear(cfg.target_hidden_size * max(1, cfg.num_taps), cfg.d_model, bias=False)
        self.ctx_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.layers = [
            _DFlashBlockLayer(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                d_ff=cfg.d_ff,
                rms_norm_eps=cfg.rms_norm_eps,
            )
            for _ in range(cfg.num_layers)
        ]
        self.out_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.markov_head = (
            DSparkMarkovHead(cfg.d_model, markov_rank=cfg.markov_rank, rms_norm_eps=cfg.rms_norm_eps)
            if cfg.use_markov_head
            else None
        )

        # Support either shared frozen target lm_head (via out_to_target) or standalone lm_head
        self.out_to_target = nn.Linear(cfg.d_model, cfg.target_hidden_size, bias=False)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._target_model: nn.Module | None = None
        self._target_embed: Any = None
        self.target_embed_proj = nn.Linear(cfg.target_hidden_size, cfg.d_model, bias=False)

        if target_model is not None:
            self.bind_target(target_model)

    def bind_target(self, target_model: nn.Module) -> None:
        """Optionally bind frozen target model to share target embeddings & output lm_head."""
        self._target_model = target_model
        try:
            self._target_embed = extract_embed_tokens(target_model)
        except Exception:
            self._target_embed = None

    def _encode_target_taps(self, target_hidden_taps: mx.array | Sequence[mx.array]) -> mx.array:
        """Normalize and fuse target intermediate hidden taps into [B, S_ctx, d_model] KV features."""
        if isinstance(target_hidden_taps, mx.array):
            taps = target_hidden_taps
            if taps.ndim == 2:
                taps = taps[None, :, :]
            feat_dim = int(taps.shape[-1])
            if feat_dim == self.cfg.target_hidden_size:
                ctx = self.tap_proj(self.tap_norm(taps))
            elif feat_dim == self.cfg.target_hidden_size * max(1, self.cfg.num_taps):
                ctx = self.tap_fuse_proj(taps)
            elif feat_dim == self.cfg.d_model:
                ctx = taps
            else:
                raise ValueError(
                    f"Unexpected target_hidden_taps feature dim {feat_dim}; expected "
                    f"{self.cfg.target_hidden_size} or {self.cfg.target_hidden_size * self.cfg.num_taps}"
                )
            return self.ctx_norm(ctx)

        tap_list = [t[None, :, :] if t.ndim == 2 else t for t in target_hidden_taps]
        if not tap_list:
            raise ValueError("target_hidden_taps sequence must be non-empty")

        normed = [self.tap_norm(t) for t in tap_list]
        if len(normed) == self.cfg.num_taps:
            fused = mx.concatenate(normed, axis=-1)
            return self.ctx_norm(self.tap_fuse_proj(fused))

        # Arbitrary number of runtime taps: project each tap and concatenate along context length
        # so cross-attention attends cleanly to all tapped layers
        proj_taps = [self.tap_proj(t) for t in normed]
        return self.ctx_norm(mx.concatenate(proj_taps, axis=1))

    def __call__(
        self,
        last_token_ids: mx.array,
        target_hidden_taps: mx.array | Sequence[mx.array],
        block_size: int = 16,
    ) -> mx.array:
        """Single parallel block-diffusion forward pass producing logits [B, K, vocab_size]."""
        k = int(block_size)
        if k <= 0:
            raise ValueError("block_size must be >= 1")
        if k > self.cfg.max_block_size:
            raise ValueError(f"block_size ({k}) exceeds max_block_size ({self.cfg.max_block_size})")

        if last_token_ids.ndim == 1:
            last_token_ids = last_token_ids[:, None]
        bsz = int(last_token_ids.shape[0])

        # Anchor token embedding at position 0 + K learned [MASK] tokens at positions 1..K
        if self._target_embed is not None:
            anchor_emb = self.target_embed_proj(self._target_embed(last_token_ids))
        else:
            anchor_emb = self.tok_embed(last_token_ids)  # [B, 1, d_model]

        mask_dtype = anchor_emb.dtype
        masks = mx.broadcast_to(self.mask_embedding.astype(mask_dtype), (bsz, k, self.cfg.d_model))
        x = mx.concatenate([anchor_emb, masks], axis=1)  # [B, K + 1, d_model]

        pos_ids = mx.arange(k + 1, dtype=mx.int32)
        x = x + self.block_pos_embed(pos_ids)[None, :, :].astype(mask_dtype)

        target_ctx = self._encode_target_taps(target_hidden_taps).astype(mask_dtype)

        # Single parallel 4-layer block-diffusion pass (ZERO sequential draft loop!)
        for layer in self.layers:
            x = layer(x, target_ctx)

        h_draft = self.out_norm(x[:, 1:, :])  # [B, K, d_model]

        # Optional DSpark low-rank Markov refinement suppressing suffix decay on positions 5..16
        if self.markov_head is not None:
            h_draft = self.markov_head(h_draft)

        if self._target_model is not None:
            return apply_lm_head(self._target_model, self.out_to_target(h_draft))
        return self.lm_head(h_draft)

    def propose_block(
        self,
        last_token: int,
        target_hidden_taps: mx.array | Sequence[mx.array],
        block_size: int = 16,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        grammar_mask_fn: Callable[[int, mx.array], mx.array | None] | None = None,
    ) -> DraftProposal:
        """Denoise an entire block of `block_size` candidate tokens in one parallel pass."""
        t0 = time.perf_counter()
        k = min(int(block_size), self.cfg.max_block_size)
        if k <= 0:
            return DraftProposal(tokens=[], draft_probs=None, tier="dflash", draft_time_ms=0.0)

        tok_arr = mx.array([[int(last_token)]], dtype=mx.int32)
        logits = self(tok_arr, target_hidden_taps, block_size=k)[0]  # [K, V]

        if grammar_mask_fn is not None:
            masked_rows = []
            for i in range(k):
                m = grammar_mask_fn(i, logits[i])
                masked_rows.append(apply_logit_mask(logits[i], m))
            logits = mx.stack(masked_rows, axis=0)

        if temp <= 0.0:
            tok_ids = mx.argmax(logits, axis=-1)
            mx.eval(tok_ids)
            tokens = [int(t) for t in tok_ids.tolist()]
            draft_probs: mx.array | None = None
        else:
            draft_probs = logits_to_probs(logits, temp=temp, top_p=top_p)  # [K, V] float32
            mx.eval(draft_probs)
            tokens = [sample_from_probs(draft_probs[i]) for i in range(k)]

        return DraftProposal(
            tokens=tokens,
            draft_probs=draft_probs,
            tier="dflash",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )
