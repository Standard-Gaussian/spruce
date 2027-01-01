"""Native Apple Silicon MLX 1-Layer On-Policy MTP / EAGLE-3 Speculative Drafter.

Architecturally mirrors `research/breakout/runtime/self_speculative.py` (`MTPDrafter`):
- Lightweight 1-layer GQA transformer + residual/concat fusion head conditioned on
  target hidden state `h_t` and next token embedding `e_{t+1}`.
- Frequency-shortlisted slice of the target model's frozen `lm_head` (`V_draft = 16384`
  default) for 12x-30x lower draft lm_head bandwidth while preserving 100.0% exact full-vocab
  target verification (both greedy and stochastic Leviathan rejection sampling).
- Loads safetensors/npz weights exported from PyTorch/breakout checkpoints AND provides
  a fast pure-MLX `fit_on_policy_mtp(...)` calibration helper directly on M5 Pro.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from sg_infer.engine.speculative.verifier import (
    apply_logit_mask,
    extract_embed_tokens,
    forward_target,
    logits_to_probs,
    sample_from_probs,
)
from sg_infer.types import DraftProposal


@dataclass
class MTPConfig:
    """Configuration for `MLXShortlistMTPDrafter` (compatible with breakout `MTPDrafterConfig`)."""

    d_model: int
    d_draft: int = 1024
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 2048
    vocab_shortlist_size: int = 16384
    rope_base: float = 100000.0
    rms_norm_eps: float = 1e-6
    vocab_size: int = 0


def build_vocab_shortlist(
    token_sequences: Sequence[Sequence[int]],
    vocab_size: int,
    shortlist_size: int = 16384,
) -> list[int]:
    """Select top-`shortlist_size` frequent token IDs from on-policy rollouts + low base BPE IDs."""
    eff_size = min(int(vocab_size), int(shortlist_size))
    counts: Counter[int] = Counter()
    for seq in token_sequences:
        counts.update(int(t) for t in seq)
    selected = [tid for tid, _ in counts.most_common(eff_size) if 0 <= tid < vocab_size]
    seen = set(selected)
    for tid in range(vocab_size):
        if len(selected) >= eff_size:
            break
        if tid not in seen:
            selected.append(tid)
            seen.add(tid)
    return selected[:eff_size]


class _CompactMLXDecoderLayer(nn.Module):
    """Single ultra-fast MLX GQA Transformer decoder block with lightweight tuple KV cache."""

    def __init__(
        self,
        d_draft: int = 1024,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        d_ff: int = 2048,
        rope_base: float = 100000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_draft % n_heads != 0:
            raise ValueError(f"d_draft ({d_draft}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.d_draft = d_draft
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_draft // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.RMSNorm(d_draft, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_draft, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_draft, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_draft, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_draft, bias=False)

        self.norm2 = nn.RMSNorm(d_draft, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(d_draft, d_ff, bias=False)
        self.up_proj = nn.Linear(d_draft, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_draft, bias=False)

        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_base)

    def __call__(
        self,
        x: mx.array,
        kv_cache: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)

        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        past_len = int(kv_cache[0].shape[2]) if kv_cache is not None else 0
        q = self.rope(q, offset=past_len)
        k = self.rope(k, offset=past_len)

        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        new_cache = (k, v)

        mask: Any = None
        if seq_len > 1:
            if past_len == 0:
                mask = "causal"
            else:
                tot = past_len + seq_len
                r = mx.arange(seq_len)[:, None] + past_len
                c = mx.arange(tot)[None, :]
                mask = mx.where(c <= r, mx.array(0.0, dtype=q.dtype), mx.array(-mx.inf, dtype=q.dtype))

        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.d_draft)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        x = x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, new_cache


class _ShortlistHeadSlice:
    """Frozen frequency-shortlisted slice of target `lm_head` (dense or quantized)."""

    def __init__(self, target_model: nn.Module, shortlist_ids: mx.array) -> None:
        self.shortlist_ids = shortlist_ids.astype(mx.int32)
        args = getattr(target_model, "args", None)
        tie = bool(args is not None and getattr(args, "tie_word_embeddings", False))
        if not tie and getattr(target_model, "lm_head", None) is not None:
            head = target_model.lm_head
        else:
            head = extract_embed_tokens(target_model)

        self._quantized = isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        if self._quantized:
            self._weight = head.weight[self.shortlist_ids]
            self._scales = head.scales[self.shortlist_ids]
            self._biases = head.biases[self.shortlist_ids] if head.biases is not None else None
            self._group_size = int(head.group_size)
            self._bits = int(head.bits)
            self._mode = getattr(head, "mode", "affine")
            self._bias = None
            self.full_vocab_size = int(head.weight.shape[0])
        else:
            self._weight = head.weight[self.shortlist_ids]  # [V_short, D]
            bias = getattr(head, "bias", None)
            self._bias = bias[self.shortlist_ids] if bias is not None else None
            self._scales = None
            self._biases = None
            self._group_size = 0
            self._bits = 0
            self._mode = "affine"
            self.full_vocab_size = int(head.weight.shape[0])

    def __call__(self, h: mx.array) -> mx.array:
        if self._quantized:
            return mx.quantized_matmul(
                h,
                self._weight,
                scales=self._scales,
                biases=self._biases,
                transpose=True,
                group_size=self._group_size,
                bits=self._bits,
                mode=self._mode,
            )
        w = self._weight.astype(h.dtype) if self._weight.dtype != h.dtype else self._weight
        out = h @ w.T
        if self._bias is not None:
            out = out + self._bias.astype(out.dtype)
        return out


class MLXShortlistMTPDrafter(nn.Module):
    """Native MLX 1-Layer On-Policy MTP / EAGLE-3 Drafter with shortlisted `lm_head`.

    Parameter names match `research/breakout/runtime/self_speculative.py:MTPDrafter` 1-to-1:
        `h_norm`, `e_norm`, `fuse_proj`, `block.{norm1,q_proj,k_proj,v_proj,o_proj,norm2,
        gate_proj,up_proj,down_proj}`, `out_norm`, `out_proj`.
    """

    def __init__(
        self,
        cfg: MTPConfig,
        shortlist_ids: Sequence[int] | mx.array,
        *,
        target_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.h_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.e_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.fuse_proj = nn.Linear(cfg.d_model * 2, cfg.d_draft, bias=False)
        self.block = _CompactMLXDecoderLayer(
            d_draft=cfg.d_draft,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            d_ff=cfg.d_ff,
            rope_base=cfg.rope_base,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        self.out_norm = nn.RMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(cfg.d_draft, cfg.d_model, bias=False)

        # Stored outside parameter tree (underscore/non-trainable buffer)
        ids_arr = (
            shortlist_ids.astype(mx.int32)
            if isinstance(shortlist_ids, mx.array)
            else mx.array([int(x) for x in shortlist_ids], dtype=mx.int32)
        )
        self._shortlist_ids: mx.array = ids_arr
        self._shortlist_list: list[int] = [int(x) for x in ids_arr.tolist()]
        self._embed_tokens: Any = None
        self._shortlist_head: _ShortlistHeadSlice | None = None
        self._full_vocab_size: int = int(cfg.vocab_size)
        self._kv_cache: tuple[mx.array, mx.array] | None = None

        if target_model is not None:
            self.bind_target(target_model)

    @property
    def shortlist_ids(self) -> mx.array:
        return self._shortlist_ids

    @property
    def shortlist_size(self) -> int:
        return len(self._shortlist_list)

    def bind_target(self, target_model: nn.Module) -> None:
        """Bind frozen target `embed_tokens` and frequency-shortlisted `lm_head` slice."""
        self._embed_tokens = extract_embed_tokens(target_model)
        self._shortlist_head = _ShortlistHeadSlice(target_model, self._shortlist_ids)
        self._full_vocab_size = self._shortlist_head.full_vocab_size
        self.cfg.vocab_size = self._full_vocab_size

    def __call__(
        self,
        prev_hidden: mx.array,
        tok_embeds: mx.array,
        kv_cache: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        fused = mx.concatenate([self.h_norm(prev_hidden), self.e_norm(tok_embeds)], axis=-1)
        x = self.fuse_proj(fused)
        x, new_cache = self.block(x, kv_cache=kv_cache)
        pred_hidden = self.out_proj(self.out_norm(x))
        return pred_hidden, new_cache

    def project_shortlist_logits(self, pred_hidden: mx.array) -> mx.array:
        if self._shortlist_head is None:
            raise RuntimeError("Call bind_target(target_model) before projecting shortlist logits")
        return self._shortlist_head(pred_hidden)

    def reset_cache(self) -> None:
        """Reset internal 1-layer drafter KV cache for a new request."""
        self._kv_cache = None

    def prefill(self, prompt_hidden: mx.array, prompt_tokens: Sequence[int] | mx.array) -> None:
        """Seed drafter KV cache from target prompt hidden states [1, P, D] and prompt tokens."""
        self.reset_cache()
        if self._embed_tokens is None:
            raise RuntimeError("Call bind_target(target_model) before prefill")
        p_len = int(prompt_hidden.shape[1])
        if p_len <= 1:
            return
        toks = (
            prompt_tokens
            if isinstance(prompt_tokens, mx.array)
            else mx.array([list(prompt_tokens)], dtype=mx.int32)
        )
        if toks.ndim == 1:
            toks = toks[None, :]
        p_emb = self._embed_tokens(toks[:, 1:p_len])
        _, self._kv_cache = self(prompt_hidden[:, : p_len - 1, :], p_emb, kv_cache=None)
        if self._kv_cache is not None:
            mx.eval(self._kv_cache[0], self._kv_cache[1])

    def sync_accepted(
        self,
        prev_hidden: mx.array,
        accepted_tokens: Sequence[int],
        target_hiddens: mx.array | None = None,
    ) -> None:
        """Commit true target hidden states & accepted tokens `[pending, *accepted_drafts]` to KV."""
        if self._embed_tokens is None or not accepted_tokens:
            return
        n = len(accepted_tokens)
        toks = mx.array([list(accepted_tokens)], dtype=mx.int32)  # [1, n]
        embs = self._embed_tokens(toks)  # [1, n, D]
        if n == 1 or target_hiddens is None:
            in_h = prev_hidden[:, -1:, :]
            if n > 1:
                # Pad with prev_hidden if intermediate target_hiddens unavailable
                in_h = mx.broadcast_to(in_h, (1, n, in_h.shape[-1]))
        else:
            # prev_hidden produced accepted_tokens[0]; target_hiddens[:, :n-1, :] produced accepted_tokens[1:]
            in_h = mx.concatenate([prev_hidden[:, -1:, :], target_hiddens[:, : n - 1, :]], axis=1)
        _, self._kv_cache = self(in_h, embs, kv_cache=self._kv_cache)
        if self._kv_cache is not None:
            mx.eval(self._kv_cache[0], self._kv_cache[1])

    def propose(
        self,
        last_hidden: mx.array,
        last_token: int,
        max_draft: int = 8,
        *,
        temp: float = 0.0,
        top_p: float = 1.0,
        grammar_mask_fn: Callable[[int, mx.array], mx.array] | None = None,
        eos_token_ids: set[int] | None = None,
        conf_threshold: float = 0.0,
    ) -> DraftProposal:
        """Autoregressively draft up to `max_draft` tokens using the 1-layer shortlisted MTP head."""
        t0 = time.perf_counter()
        if max_draft <= 0:
            return DraftProposal(tokens=[], draft_probs=None, tier="mtp", draft_time_ms=0.0)
        if self._embed_tokens is None or self._shortlist_head is None:
            raise RuntimeError("Call bind_target(target_model) before proposing tokens")

        eos_set = eos_token_ids or set()
        draft_tokens: list[int] = []
        full_prob_rows: list[mx.array] = []

        cur_h = last_hidden if last_hidden.ndim == 3 else last_hidden[None, None, :]
        cur_tok = int(last_token)
        tmp_kv = self._kv_cache
        full_vocab = self._full_vocab_size

        for step_i in range(int(max_draft)):
            tok_arr = mx.array([[cur_tok]], dtype=mx.int32)
            tok_emb = self._embed_tokens(tok_arr)
            pred_h, tmp_kv = self(cur_h, tok_emb, kv_cache=tmp_kv)
            s_logits = self.project_shortlist_logits(pred_h)[0, -1, :]  # [V_short]

            if grammar_mask_fn is not None:
                # Apply optional grammar constraint mapped onto the shortlist
                full_mask = grammar_mask_fn(step_i, self._shortlist_ids)
                if full_mask is not None:
                    s_logits = apply_logit_mask(s_logits, full_mask)

            if temp <= 0.0:
                if conf_threshold > 0.0 and step_i > 0:
                    s_probs = mx.softmax(s_logits.astype(mx.float32), axis=-1)
                    s_idx = int(mx.argmax(s_probs).item())
                    if float(s_probs[s_idx].item()) < conf_threshold:
                        break
                else:
                    s_idx = int(mx.argmax(s_logits).item())
                cur_tok = self._shortlist_list[s_idx]
            else:
                s_probs = logits_to_probs(s_logits, temp=temp, top_p=top_p)
                if conf_threshold > 0.0 and step_i > 0:
                    if float(mx.max(s_probs).item()) < conf_threshold:
                        break
                s_idx = sample_from_probs(s_probs)
                cur_tok = self._shortlist_list[s_idx]
                # Scatter shortlist distribution into exact full-vocab [V] probability vector
                # (tokens outside shortlist have q(x) = 0 -> exact Leviathan rejection over full V!)
                full_p = mx.zeros((full_vocab,), dtype=mx.float32)
                full_p = full_p.at[self._shortlist_ids].add(s_probs)
                full_prob_rows.append(full_p)

            draft_tokens.append(cur_tok)
            cur_h = pred_h
            if cur_tok in eos_set:
                break

        draft_probs: mx.array | None = None
        if temp > 0.0 and full_prob_rows:
            draft_probs = mx.stack(full_prob_rows, axis=0)  # [K, V]
            mx.eval(draft_probs)

        return DraftProposal(
            tokens=draft_tokens,
            draft_probs=draft_probs,
            tier="mtp",
            draft_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def save_checkpoint(self, path: Path | str) -> Path:
        """Save MLX MTP drafter weights & metadata to `.safetensors` or `.npz`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        flat = dict(tree_flatten(self.parameters()))
        flat["shortlist_ids"] = self._shortlist_ids
        meta = {"mtp_config": json.dumps(asdict(self.cfg))}
        if out.suffix == ".npz":
            mx.savez(str(out), **flat)
            cfg_path = out.with_suffix(".json")
            cfg_path.write_text(json.dumps(asdict(self.cfg), indent=2))
        else:
            if out.suffix != ".safetensors":
                out = out.with_suffix(".safetensors")
            mx.save_safetensors(str(out), flat, metadata=meta)
        return out

    @classmethod
    def from_checkpoint(
        cls,
        path: Path | str,
        *,
        target_model: nn.Module | None = None,
        config: MTPConfig | None = None,
    ) -> MLXShortlistMTPDrafter:
        """Load MTP drafter from `.safetensors` or `.npz` (exported from PyTorch/breakout or MLX)."""
        p = Path(path)
        metadata: dict[str, str] = {}
        if p.suffix == ".safetensors":
            loaded = mx.load(str(p), return_metadata=True)
            weights, metadata = loaded
        else:
            weights = dict(mx.load(str(p)))

        if config is None:
            if "mtp_config" in metadata:
                config = MTPConfig(**json.loads(metadata["mtp_config"]))
            elif p.with_suffix(".json").exists():
                config = MTPConfig(**json.loads(p.with_suffix(".json").read_text()))
            else:
                # Infer config directly from weight tensor shapes (seamless PyTorch export support!)
                fuse_w = weights["fuse_proj.weight"]  # [d_draft, 2 * d_model]
                d_draft = int(fuse_w.shape[0])
                d_model = int(fuse_w.shape[1]) // 2
                d_ff = int(weights["block.gate_proj.weight"].shape[0])
                q_out = int(weights["block.q_proj.weight"].shape[0])
                k_out = int(weights["block.k_proj.weight"].shape[0])
                n_heads = 8 if d_draft % 8 == 0 else 4
                head_dim = q_out // n_heads
                n_kv_heads = max(1, k_out // max(1, head_dim))
                sl_len = int(weights["shortlist_ids"].shape[0]) if "shortlist_ids" in weights else 16384
                config = MTPConfig(
                    d_model=d_model,
                    d_draft=d_draft,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    d_ff=d_ff,
                    vocab_shortlist_size=sl_len,
                )

        if "shortlist_ids" in weights:
            shortlist_ids = weights.pop("shortlist_ids")
        else:
            shortlist_ids = list(range(config.vocab_shortlist_size))

        drafter = cls(config, shortlist_ids, target_model=target_model)
        # Filter to parameter keys present in drafter (ignores non-persistent buffers like inv_freq)
        expected_keys = {k for k, _ in tree_flatten(drafter.parameters())}
        filtered = [(k, v) for k, v in weights.items() if k in expected_keys]
        drafter.update(tree_unflatten(filtered))
        mx.eval(drafter.parameters())
        return drafter


def fit_on_policy_mtp(
    target_model: nn.Module,
    token_sequences: Sequence[Sequence[int]],
    *,
    d_draft: int = 256,
    d_ff: int = 512,
    n_heads: int = 8,
    n_kv_heads: int = 4,
    shortlist_size: int = 16384,
    steps: int = 40,
    unroll_steps: int = 2,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[MLXShortlistMTPDrafter, dict[str, Any]]:
    """Fast pure-MLX on-policy calibration/training helper for `MLXShortlistMTPDrafter` on M5 Pro."""
    t0 = time.perf_counter()
    mx.random.seed(seed)

    valid_seqs = [[int(t) for t in seq] for seq in token_sequences if len(seq) >= unroll_steps + 3]
    if not valid_seqs:
        raise ValueError("Need at least one sequence with length >= unroll_steps + 3")

    embed_tokens = extract_embed_tokens(target_model)

    # Extract frozen target hidden states & embeddings for each sequence
    cached: list[tuple[mx.array, mx.array, mx.array]] = []
    vocab_size = 0
    d_model = 0
    for seq in valid_seqs:
        ids = mx.array([seq], dtype=mx.int32)
        logits, hidden, _ = forward_target(target_model, ids, cache=None, return_hidden=True)
        if hidden is None:
            raise ValueError("Target model must expose hidden states for MTP calibration")
        emb = embed_tokens(ids)
        # Cast to float32 for stable training
        h_f = mx.stop_gradient(hidden.astype(mx.float32))
        e_f = mx.stop_gradient(emb.astype(mx.float32))
        mx.eval(h_f, e_f, logits)
        vocab_size = int(logits.shape[-1])
        d_model = int(h_f.shape[-1])
        cached.append((h_f, e_f, ids))

    shortlist_ids = build_vocab_shortlist(valid_seqs, vocab_size, shortlist_size=shortlist_size)
    id_to_short = [-1] * vocab_size
    for s_idx, tid in enumerate(shortlist_ids):
        id_to_short[tid] = s_idx

    total_toks = sum(len(s) for s in valid_seqs)
    covered_toks = sum(1 for s in valid_seqs for t in s if id_to_short[t] >= 0)
    coverage = covered_toks / max(1, total_toks)

    eff_heads = n_heads if d_draft % n_heads == 0 else max(1, math.gcd(d_draft, 4))
    eff_kv = n_kv_heads if eff_heads % n_kv_heads == 0 else eff_heads
    cfg = MTPConfig(
        d_model=d_model,
        d_draft=d_draft,
        n_heads=eff_heads,
        n_kv_heads=eff_kv,
        d_ff=d_ff,
        vocab_shortlist_size=len(shortlist_ids),
        vocab_size=vocab_size,
    )
    drafter = MLXShortlistMTPDrafter(cfg, shortlist_ids, target_model=target_model)
    id_to_short_arr = mx.array(id_to_short, dtype=mx.int32)

    def _smooth_l1(pred: mx.array, target: mx.array, beta: float = 1.0) -> mx.array:
        diff = mx.abs(pred - target)
        return mx.mean(mx.where(diff < beta, 0.5 * (diff * diff) / beta, diff - 0.5 * beta))

    def loss_fn(model: MLXShortlistMTPDrafter, h_seq: mx.array, e_seq: mx.array, ids: mx.array) -> mx.array:
        seq_len = int(ids.shape[1])
        total_loss = mx.array(0.0, dtype=mx.float32)
        cur_h = h_seq[:, :-1, :]
        weight_sum = 0.0

        for step in range(unroll_steps):
            avail = seq_len - 2 - step
            if avail <= 0:
                break
            in_h = cur_h[:, :avail, :]
            in_e = e_seq[:, 1 + step : 1 + step + avail, :]
            tgt_h = h_seq[:, 1 + step : 1 + step + avail, :]
            tgt_tok = ids[:, 2 + step : 2 + step + avail]

            pred_h, _ = model(in_h, in_e, kv_cache=None)
            l_feat = _smooth_l1(pred_h, tgt_h)

            s_logits = model.project_shortlist_logits(pred_h).astype(mx.float32)  # [1, avail, V_short]
            s_targets = id_to_short_arr[tgt_tok]  # [1, avail]
            valid_mask = s_targets >= 0
            safe_targets = mx.where(valid_mask, s_targets, mx.zeros_like(s_targets))
            ce_per_tok = nn.losses.cross_entropy(s_logits, safe_targets, reduction="none")
            denom = mx.maximum(mx.sum(valid_mask.astype(mx.float32)), 1.0)
            l_ce = mx.sum(ce_per_tok * valid_mask.astype(mx.float32)) / denom

            w = 0.8**step
            total_loss = total_loss + w * (l_ce + 2.0 * l_feat)
            weight_sum += w
            cur_h = pred_h

        return total_loss / max(weight_sum, 1e-6)

    loss_and_grad = nn.value_and_grad(drafter, loss_fn)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    losses: list[float] = []
    n_ex = len(cached)
    for step_idx in range(int(steps)):
        h_seq, e_seq, ids = cached[step_idx % n_ex]
        loss_val, grads = loss_and_grad(drafter, h_seq, e_seq, ids)
        optimizer.update(drafter, grads)
        mx.eval(loss_val, drafter.parameters(), optimizer.state)
        losses.append(float(loss_val.item()))

    metrics = {
        "steps": int(steps),
        "initial_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(losses[-1], 4) if losses else 0.0,
        "shortlist_size": len(shortlist_ids),
        "shortlist_coverage": round(coverage, 4),
        "train_time_s": round(time.perf_counter() - t0, 3),
        "config": asdict(cfg),
    }
    return drafter, metrics
