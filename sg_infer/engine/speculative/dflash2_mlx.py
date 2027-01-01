"""Pure Apple Silicon MLX `DFlash-2` Parallel Block-Diffusion Lossless Speculative Decoder.

Loads Breakout's `58 MB` FP16 `DFlash-2` checkpoint (`dflash2_v2_fp16.safetensors` + `config.json`)
with ZERO PyTorch dependency, runs 1-pass or 2-step parallel block drafting (`B = 1..16`) via fused
`mx.fast.rms_norm` / `mx.fast.rope` / `mx.fast.scaled_dot_product_attention`, and verifies blocks
losslessly against `libsg_metal`'s `verify_block` + FP32 MoE routers + top-2 chunk margins +
exact `M=1` near-tie re-verification + O(1) KV rollback.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

if TYPE_CHECKING:
    from sg_infer.engine.native_metal import NativeMetalQwen3Engine


@dataclass
class DFlash2Config:
    d_model: int
    d_draft: int = 640
    n_layers: int = 3
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    max_block_size: int = 16
    context_layer_indices: tuple[int, ...] = (5, 11, 17, 23)
    include_final_norm_h: bool = True
    vocab_shortlist_size: int = 16384
    rope_theta: float = 10000.0
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DFlash2Config:
        d = dict(raw)
        d["context_layer_indices"] = tuple(int(i) for i in d.get("context_layer_indices", (5, 11, 17, 23)))
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["context_layer_indices"] = list(self.context_layer_indices)
        return d


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = mx.ones((dim,), dtype=mx.float16)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class TwoTapDynamicLocalConv(nn.Module):
    """Strictly intra-block 3-tap (left/self/right) input-dependent dynamic local mixer."""

    def __init__(self, dim: int, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        mid = max(64, dim // bottleneck_ratio)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.w_down = nn.Linear(dim, mid, bias=False)
        self.w_up = nn.Linear(mid, 3 * dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        m, s, d = x.shape
        v = self.v_proj(x)
        if s > 1:
            v_left = mx.pad(v[:, :-1, :], [(0, 0), (1, 0), (0, 0)])
            v_right = mx.pad(v[:, 1:, :], [(0, 0), (0, 1), (0, 0)])
        else:
            zeros = mx.zeros_like(v)
            v_left, v_right = zeros, zeros
        gates = self.w_up(nn.silu(self.w_down(x))).reshape(m, s, 3, d)
        w = mx.softmax(gates.astype(mx.float32), axis=2).astype(x.dtype)
        mixed = w[:, :, 0, :] * v_left + w[:, :, 1, :] * v + w[:, :, 2, :] * v_right
        return self.out_proj(mixed)


class DFlash2Block(nn.Module):
    """One bidirectional block-diffusion layer with dynamic local conv + context cross-self attn."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.n_heads = int(cfg.n_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.d_draft // cfg.n_heads)
        self.rope_theta = float(cfg.rope_theta)
        self.attn_scale = self.head_dim**-0.5

        self.norm_conv = _RMSNorm(cfg.d_draft)
        self.local_conv = TwoTapDynamicLocalConv(cfg.d_draft)

        self.norm_attn = _RMSNorm(cfg.d_draft)
        self.q_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.k_proj = nn.Linear(cfg.d_draft, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_draft, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)

        self.norm_ff = _RMSNorm(cfg.d_draft)
        self.gate_proj = nn.Linear(cfg.d_draft, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_draft, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_draft, bias=False)

    def project_context_kv(self, ctx: mx.array, start_pos: int) -> tuple[mx.array, mx.array]:
        b, seq_len, _ = ctx.shape
        cn = self.norm_attn(ctx)
        k = self.k_proj(cn).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(cn).reshape(b, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = mx.fast.rope(
            k, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(start_pos)
        )
        return k, v

    def __call__(
        self,
        h_blocks: mx.array,
        start_pos: int,
        ctx_k: mx.array,
        ctx_v: mx.array,
    ) -> mx.array:
        m, s, d = h_blocks.shape
        h = h_blocks + self.local_conv(self.norm_conv(h_blocks))

        hn = self.norm_attn(h).reshape(1, m * s, d)
        q = self.q_proj(hn).reshape(1, m * s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_blk = self.k_proj(hn).reshape(1, m * s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v_blk = self.v_proj(hn).reshape(1, m * s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(start_pos)
        )
        k_blk = mx.fast.rope(
            k_blk, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(start_pos)
        )

        k_all = mx.concatenate((ctx_k, k_blk), axis=2) if ctx_k.shape[2] > 0 else k_blk
        v_all = mx.concatenate((ctx_v, v_blk), axis=2) if ctx_v.shape[2] > 0 else v_blk

        attn_out = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=self.attn_scale, mask=None
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(m, s, d)
        h = h + self.o_proj(attn_out)

        fn = self.norm_ff(h)
        return h + self.down_proj(nn.silu(self.gate_proj(fn)) * self.up_proj(fn))


class DFlash2ContextKVCache:
    """Pre-allocated growable MLX KV cache with optional sliding-window cap (`O(1)` long-ctx RAM)."""

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        step: int = 512,
        max_window: int = 0,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.step = max(64, int(step))
        self.max_window = max(0, int(max_window))
        self.length: int = 0
        self.rope_pos: int = 0
        self._k: list[mx.array | None] = [None] * self.n_layers
        self._v: list[mx.array | None] = [None] * self.n_layers

    def reset(self) -> None:
        self.length = 0
        self.rope_pos = 0
        self._k = [None] * self.n_layers
        self._v = [None] * self.n_layers

    def trim(self, new_len: int) -> None:
        new_l = max(0, min(int(new_len), self.length))
        self.rope_pos = max(0, self.rope_pos - (self.length - new_l))
        self.length = new_l

    def append_all(self, kv_pairs: list[tuple[mx.array, mx.array]]) -> None:
        n_new = int(kv_pairs[0][0].shape[2])
        if n_new == 0:
            return
        prev = self.length
        need = prev + n_new
        if self.max_window > 0 and need > self.max_window + 256:
            keep = max(64, self.max_window - n_new)
            drop = max(0, prev - keep)
            new_len = (prev - drop) + n_new
            cap = ((new_len + self.step - 1) // self.step) * self.step
            for idx, (kn, vn) in enumerate(kv_pairs):
                k_buf = mx.zeros((1, self.n_kv_heads, cap, self.head_dim), dtype=kn.dtype)
                v_buf = mx.zeros((1, self.n_kv_heads, cap, self.head_dim), dtype=vn.dtype)
                if self._k[idx] is not None and prev > drop:
                    k_buf[:, :, : prev - drop, :] = self._k[idx][:, :, drop:prev, :]
                    v_buf[:, :, : prev - drop, :] = self._v[idx][:, :, drop:prev, :]
                k_buf[:, :, prev - drop : new_len, :] = kn
                v_buf[:, :, prev - drop : new_len, :] = vn
                self._k[idx] = k_buf
                self._v[idx] = v_buf
            self.length = new_len
            self.rope_pos += n_new
            return

        for idx, (kn, vn) in enumerate(kv_pairs):
            cur_k = self._k[idx]
            if cur_k is None or need > int(cur_k.shape[2]):
                new_cap = ((need + self.step - 1) // self.step) * self.step
                k_buf = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim), dtype=kn.dtype)
                v_buf = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim), dtype=vn.dtype)
                if cur_k is not None and prev > 0:
                    k_buf[:, :, :prev, :] = cur_k[:, :, :prev, :]
                    v_buf[:, :, :prev, :] = self._v[idx][:, :, :prev, :]
                self._k[idx] = k_buf
                self._v[idx] = v_buf
            self._k[idx][:, :, prev:need, :] = kn
            self._v[idx][:, :, prev:need, :] = vn
        self.length = need
        self.rope_pos += n_new

    def get(self, layer_idx: int) -> tuple[mx.array, mx.array]:
        k = self._k[layer_idx]
        v = self._v[layer_idx]
        if k is None or v is None or self.length == 0:
            z = mx.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=mx.float16)
            return z, z
        return k[:, :, : self.length, :], v[:, :, : self.length, :]


class DFlash2MLX(nn.Module):
    """Pure-MLX parallel block-diffusion drafter (`~58 MB` FP16, zero PyTorch)."""

    def __init__(self, cfg: DFlash2Config, shortlist_ids: mx.array | Sequence[int] | np.ndarray) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_total_taps = len(cfg.context_layer_indices) + (1 if cfg.include_final_norm_h else 0)
        self.ctx_layer_norms = [_RMSNorm(cfg.d_model) for _ in range(self.n_total_taps)]
        self.ctx_proj = nn.Linear(self.n_total_taps * cfg.d_model, cfg.d_draft, bias=False)

        self.emb_norm = _RMSNorm(cfg.d_model)
        self.emb_proj = nn.Linear(cfg.d_model, cfg.d_draft, bias=False)
        self.anchor_h_norm = _RMSNorm(cfg.d_model)
        self.anchor_h_proj = nn.Linear(cfg.d_model, cfg.d_draft, bias=False)
        self.anchor_broadcast = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.mask_slot_embed = mx.zeros((cfg.max_block_size, cfg.d_draft), dtype=mx.float16)
        self.reveal_pos_embed = mx.zeros((cfg.max_block_size, cfg.d_draft), dtype=mx.float16)

        self.layers = [DFlash2Block(cfg) for _ in range(cfg.n_layers)]
        self.out_norm = _RMSNorm(cfg.d_draft)
        self.out_proj = nn.Linear(cfg.d_draft, cfg.d_model, bias=False)

        sl = (
            shortlist_ids.astype(mx.int32)
            if isinstance(shortlist_ids, mx.array)
            else mx.array(np.asarray(shortlist_ids, dtype=np.int32))
        )
        self.shortlist_ids = sl

    def make_context_cache(self, step: int = 512, max_window: int = 0) -> DFlash2ContextKVCache:
        return DFlash2ContextKVCache(
            n_layers=self.cfg.n_layers,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.d_draft // self.cfg.n_heads,
            step=step,
            max_window=max_window,
        )

    def fuse_context(self, multi_layer_h: mx.array) -> mx.array:
        d = self.cfg.d_model
        chunks = [
            self.ctx_layer_norms[i](multi_layer_h[..., i * d : (i + 1) * d])
            for i in range(self.n_total_taps)
        ]
        return self.ctx_proj(mx.concatenate(chunks, axis=-1))

    def append_context_kv(self, multi_layer_h: mx.array, kv_cache: DFlash2ContextKVCache) -> None:
        start_pos = kv_cache.rope_pos
        fused = self.fuse_context(multi_layer_h)
        pairs = [layer.project_context_kv(fused, start_pos) for layer in self.layers]
        kv_cache.append_all(pairs)

    def _build_block_inputs(
        self,
        anchor_emb: mx.array,
        anchor_norm_h: mx.array,
        block_size: int,
        *,
        revealed_embs: mx.array | None = None,
        revealed_mask: mx.array | None = None,
    ) -> mx.array:
        if block_size > self.cfg.max_block_size:
            raise ValueError(f"block_size={block_size} > max_block_size={self.cfg.max_block_size}")
        a_feat = self.emb_proj(self.emb_norm(anchor_emb)) + self.anchor_h_proj(
            self.anchor_h_norm(anchor_norm_h)
        )
        bcast = mx.expand_dims(self.anchor_broadcast(a_feat), axis=1)
        slots = mx.expand_dims(self.mask_slot_embed[:block_size], axis=0) + bcast
        if revealed_embs is not None and revealed_mask is not None:
            rev_feat = (
                self.emb_proj(self.emb_norm(revealed_embs))
                + mx.expand_dims(self.reveal_pos_embed[:block_size], axis=0)
            )
            slots = mx.where(mx.expand_dims(revealed_mask, axis=-1), rev_feat, slots)
        return mx.concatenate((mx.expand_dims(a_feat, axis=1), slots), axis=1)

    def draft_block(
        self,
        anchor_emb: mx.array,
        anchor_norm_h: mx.array,
        block_size: int,
        kv_cache: DFlash2ContextKVCache,
        *,
        revealed_embs: mx.array | None = None,
        revealed_mask: mx.array | None = None,
    ) -> mx.array:
        if anchor_emb.ndim == 3:
            anchor_emb = anchor_emb[:, 0, :]
        if anchor_norm_h.ndim == 3:
            anchor_norm_h = anchor_norm_h[:, 0, :]
        h = self._build_block_inputs(
            anchor_emb,
            anchor_norm_h,
            block_size,
            revealed_embs=revealed_embs,
            revealed_mask=revealed_mask,
        )
        start_pos = kv_cache.rope_pos
        for idx, layer in enumerate(self.layers):
            ctx_k, ctx_v = kv_cache.get(idx)
            h = layer(h, start_pos, ctx_k, ctx_v)
        return self.out_proj(self.out_norm(h[:, 1:, :]))


def load_dflash2_mlx(path: str | Path, *, dtype: mx.Dtype = mx.float16) -> DFlash2MLX:
    """Load `DFlash2MLX` from a directory (`config.json` + `*.safetensors`) or `.safetensors`/`.pt`."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        cfg_path = p / "config.json"
        sf_files = sorted(p.glob("*.safetensors"))
        if not cfg_path.exists() or not sf_files:
            raise FileNotFoundError(f"Expected config.json and *.safetensors under {p}")
        weights_path = sf_files[0]
        cfg = DFlash2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        raw = mx.load(str(weights_path))
    elif p.suffix == ".safetensors":
        cfg_path = p.parent / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing sibling config.json next to {p}")
        cfg = DFlash2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        raw = mx.load(str(p))
    elif p.suffix in (".pt", ".pth"):
        import torch  # lazy fallback only when given a legacy PyTorch checkpoint

        obj: dict[str, Any] = torch.load(p, map_location="cpu", weights_only=True)
        cfg = DFlash2Config.from_dict(dict(obj["cfg"]))
        raw = {
            k: mx.array(v.detach().cpu().numpy()) for k, v in obj["state_dict"].items()
        }
    else:
        raise ValueError(f"Unsupported DFlash-2 checkpoint path: {p}")

    sl = raw["shortlist_ids"].astype(mx.int32)
    mod = DFlash2MLX(cfg, sl)
    items: list[tuple[str, mx.array]] = []
    for k, v in raw.items():
        if k == "shortlist_ids":
            continue
        items.append((k, v.astype(dtype)))
    mod.load_weights(items, strict=False)
    mod.shortlist_ids = sl
    mx.eval(mod.parameters(), mod.shortlist_ids)
    return mod


def _apply_logit_softcap(logits: mx.array, softcap: float) -> mx.array:
    if softcap <= 0.0:
        return logits
    return mx.tanh(logits / softcap) * softcap


@dataclass
class DFlash2DecodeResult:
    token_ids: list[int]
    text: str
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    draft_ms: float
    verify_ms: float
    reverify_ms: float
    verify_calls: int
    proposed_tokens: int
    accepted_tokens: int
    reverify_ties: int
    suffix_hits: int = 0
    cached_tokens: int = 0

    @property
    def decode_tok_s(self) -> float:
        n_dec = max(0, self.generated_tokens - 1)
        return (n_dec / (self.decode_ms / 1e3)) if self.decode_ms > 0 else 0.0

    @property
    def total_tok_s(self) -> float:
        tot = self.prefill_ms + self.decode_ms
        return (self.generated_tokens / (tot / 1e3)) if tot > 0 else 0.0

    @property
    def mean_accepted_per_pass(self) -> float:
        n_dec = max(0, self.generated_tokens - 1)
        return (n_dec / self.verify_calls) if self.verify_calls > 0 else 0.0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted_tokens / self.proposed_tokens) if self.proposed_tokens > 0 else 0.0


class DFlash2NativeSpecDecoder:
    """100% lossless parallel block-diffusion speculative decoder on `libsg_metal`."""

    def __init__(
        self,
        engine: NativeMetalQwen3Engine,
        drafter: DFlash2MLX,
        *,
        block_size: int = 16,
        diffusion_steps: int = 1,
        refine_conf_tau: float = 0.45,
        min_draft_tokens: int = 4,
        confidence_threshold: float | None = None,
        tie_margin: float = 0.25,
        logit_softcap: float | None = None,
        suffix_fallback: bool = False,
        min_suffix_match: int = 4,
        max_draft_ctx: int = 512,
    ) -> None:
        self.engine = engine
        self.drafter = drafter
        self.block_size = min(int(block_size), int(drafter.cfg.max_block_size))
        self.diffusion_steps = int(diffusion_steps)
        self.refine_conf_tau = float(refine_conf_tau)
        self.min_draft_tokens = int(min_draft_tokens)
        self.confidence_threshold = confidence_threshold
        self.tie_margin = float(tie_margin)
        self.suffix_fallback = bool(suffix_fallback)
        self.min_suffix_match = int(min_suffix_match)
        self.max_draft_ctx = max(64, int(max_draft_ctx))
        self.include_final_norm_h = bool(drafter.cfg.include_final_norm_h)
        self._tail_taps_start: int = 0
        self._tail_taps_np: np.ndarray | None = None

        if logit_softcap is not None:
            self.logit_softcap = float(logit_softcap)
        else:
            self.logit_softcap = float(getattr(engine, "_final_logit_softcap", 0.0) or 0.0)

        sl_np = np.asarray(drafter.shortlist_ids, dtype=np.int32).reshape(-1)
        self._shortlist_np = sl_np
        self._shortlist_mx = drafter.shortlist_ids
        self._tok_to_short: dict[int, int] = {int(t): i for i, t in enumerate(sl_np.tolist())}

        # Fetch unscaled shortlist lm_head rows ONCE from resident libsg_metal table (92 MB, 0 duplicate 1.48 GB!)
        w_short_np = engine.lookup_embeddings(sl_np, apply_embed_scale=False)
        self._w_short = mx.array(w_short_np, dtype=mx.float16)  # [S, H]
        self._w_short_t = mx.transpose(self._w_short)           # [H, S]
        mx.eval(self._w_short, self._w_short_t)

        # Auto-probe whether tied scaled embeddings match `_w_short * embed_scale` for O(1) MLX gather!
        self._embed_scale = float(getattr(engine, "_embed_scale", 1.0) or 1.0)
        if self._embed_scale <= 0.0:
            self._embed_scale = 1.0
        probe_n = min(4, int(sl_np.size))
        if probe_n > 0:
            probe_ids = sl_np[:probe_n]
            emb_scaled_np = engine.lookup_embeddings(probe_ids, apply_embed_scale=True).astype(np.float32)
            cand_np = w_short_np[:probe_n].astype(np.float32) * self._embed_scale
            rel_err = float(np.max(np.abs(emb_scaled_np - cand_np))) / max(
                1.0, float(np.max(np.abs(emb_scaled_np)))
            )
            self._can_gather_emb = rel_err < 1e-2
        else:
            self._can_gather_emb = False

    def _lookup_scaled_emb_mx(self, tokens: Sequence[int]) -> mx.array:
        if self._can_gather_emb:
            idxs = [self._tok_to_short.get(int(t), -1) for t in tokens]
            if all(i >= 0 for i in idxs):
                idx_mx = mx.array(idxs, dtype=mx.int32)
                emb = mx.take(self._w_short, idx_mx, axis=0)
                if abs(self._embed_scale - 1.0) > 1e-6:
                    emb = (emb.astype(mx.float32) * self._embed_scale).astype(mx.float16)
                return emb
        arr = self.engine.lookup_embeddings(tokens, apply_embed_scale=True)
        return mx.array(arr, dtype=mx.float16)

    def _draft_parallel(
        self,
        pending: int,
        last_norm_h: mx.array,
        cur_b: int,
        kv_cache: DFlash2ContextKVCache,
        *,
        diffusion_steps: int,
        conf_tau: float | None,
        eos_set: set[int],
    ) -> list[int]:
        pend_emb = self._lookup_scaled_emb_mx([pending])  # [1, H]
        pred_h = self.drafter.draft_block(pend_emb, last_norm_h, cur_b, kv_cache)  # [1, B, H]
        short_logits = pred_h[0] @ self._w_short_t  # [B, S]
        s_idx = mx.argmax(short_logits, axis=-1)
        tok_ids = mx.take(self._shortlist_mx, s_idx, axis=0)

        if diffusion_steps >= 2 and cur_b >= 3:
            cal = _apply_logit_softcap(short_logits.astype(mx.float32), self.logit_softcap)
            probs = mx.max(mx.softmax(cal, axis=-1), axis=-1)
            mx.eval(tok_ids, probs)
            probs_l = probs.tolist()
            max_rev = max(1, min(cur_b - 1, cur_b // 2))
            rev_len = 1
            for j in range(1, max_rev):
                if float(probs_l[j]) >= self.refine_conf_tau:
                    rev_len = j + 1
                else:
                    break
            tok_l = [int(t) for t in tok_ids.tolist()]
            rev_mask_np = np.zeros((1, cur_b), dtype=np.bool_)
            rev_mask_np[0, :rev_len] = True
            rev_embs = mx.expand_dims(self._lookup_scaled_emb_mx(tok_l), axis=0)
            pred_h2 = self.drafter.draft_block(
                pend_emb,
                last_norm_h,
                cur_b,
                kv_cache,
                revealed_embs=rev_embs,
                revealed_mask=mx.array(rev_mask_np),
            )
            short_logits2 = pred_h2[0] @ self._w_short_t
            s_idx2 = mx.argmax(short_logits2, axis=-1)
            tok_ids2 = mx.take(self._shortlist_mx, s_idx2, axis=0)
            tok_ids = mx.concatenate((tok_ids[:rev_len], tok_ids2[rev_len:]), axis=0)
            short_logits = mx.concatenate((short_logits[:rev_len], short_logits2[rev_len:]), axis=0)

        if conf_tau is not None and cur_b > self.min_draft_tokens:
            cal = _apply_logit_softcap(short_logits.astype(mx.float32), self.logit_softcap)
            probs = mx.max(mx.softmax(cal, axis=-1), axis=-1)
            mx.eval(tok_ids, probs)
            raw_drafts = [int(t) for t in tok_ids.tolist()]
            probs_l = probs.tolist()
            cut_len = cur_b
            cum_p = 1.0
            for j, pj in enumerate(probs_l):
                cum_p *= float(pj)
                if (j + 1) >= self.min_draft_tokens and cum_p < conf_tau:
                    cut_len = j + 1
                    break
        else:
            mx.eval(tok_ids)
            raw_drafts = [int(t) for t in tok_ids.tolist()]
            cut_len = cur_b

        out: list[int] = []
        for tid in raw_drafts[:cut_len]:
            out.append(tid)
            if tid in eos_set:
                break
        return out

    def generate(
        self,
        prompt: str | Sequence[int],
        *,
        max_new_tokens: int = 128,
        eos_id: int | None = None,
        ignore_eos: bool = False,
        block_size: int | None = None,
        diffusion_steps: int | None = None,
        confidence_threshold: float | None = None,
        tie_margin: float | None = None,
        reset_kv: bool = True,
        reuse_prefix: bool = False,
        suffix_fallback: bool | None = None,
        keep_taps_armed: bool = False,
    ) -> DFlash2DecodeResult:
        prompt_ids = self.engine._encode_prompt(prompt)
        b_size = min(int(block_size or self.block_size), int(self.drafter.cfg.max_block_size))
        d_steps = int(diffusion_steps or self.diffusion_steps)
        conf_tau = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        margin_guard = self.tie_margin if tie_margin is None else float(tie_margin)
        use_suffix = self.suffix_fallback if suffix_fallback is None else bool(suffix_fallback)

        eos_set: set[int] = set()
        if not ignore_eos:
            eos_set.update(int(x) for x in getattr(self.engine, "eos_token_ids", ()))
            eos_set.add(int(self.engine.eos_token_id if eos_id is None else eos_id))

        h_dim = self.engine.hidden_size
        n_inter = len(self.drafter.cfg.context_layer_indices)
        final_tap_off = n_inter * h_dim if self.include_final_norm_h else max(0, (n_inter - 1) * h_dim)

        self.engine.set_hidden_taps(
            self.drafter.cfg.context_layer_indices,
            include_final_norm=self.include_final_norm_h,
            max_tokens=self.max_draft_ctx,
        )
        try:
            tp0 = time.perf_counter()
            cached_tokens = 0
            if reuse_prefix:
                cached_tokens = self.engine.prepare_prefix(prompt_ids)
                active_prompt = prompt_ids[cached_tokens:]
            else:
                if reset_kv:
                    self.engine.reset_kv()
                active_prompt = prompt_ids
            pending, _ = self.engine.prefill(active_prompt, return_logits=False)
            new_taps_np = self.engine.read_hidden_taps()
            prefill_ms = (time.perf_counter() - tp0) * 1e3

            n_new_taps = int(new_taps_np.shape[0])
            new_start = len(prompt_ids) - n_new_taps
            want_start = max(0, len(prompt_ids) - self.max_draft_ctx)
            if (
                cached_tokens > 0
                and new_start > want_start
                and self._tail_taps_np is not None
            ):
                ov_lo = max(want_start, self._tail_taps_start)
                ov_hi = min(new_start, self._tail_taps_start + int(self._tail_taps_np.shape[0]))
                if ov_hi > ov_lo:
                    old_slice = self._tail_taps_np[
                        ov_lo - self._tail_taps_start : ov_hi - self._tail_taps_start
                    ]
                    p_taps_np = np.concatenate((old_slice, new_taps_np), axis=0)
                    taps_start = ov_lo
                else:
                    p_taps_np = new_taps_np
                    taps_start = new_start
            else:
                p_taps_np = new_taps_np
                taps_start = new_start
            if int(p_taps_np.shape[0]) > self.max_draft_ctx:
                drop = int(p_taps_np.shape[0]) - self.max_draft_ctx
                p_taps_np = p_taps_np[drop:]
                taps_start += drop
            self._tail_taps_start = taps_start
            self._tail_taps_np = p_taps_np.copy()

            generated = [int(pending)]
            kv_cache = self.drafter.make_context_cache(
                step=min(512, self.max_draft_ctx), max_window=self.max_draft_ctx
            )

            suffix_drafter = None
            context_hist: list[int] = []
            if use_suffix:
                from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter

                suffix_drafter = SuffixPromptDrafter(min_n=self.min_suffix_match)
                suffix_drafter.reset()
                suffix_drafter.update(prompt_ids[-4096:])
                suffix_drafter.update([pending])
                context_hist = list(prompt_ids[-4096:]) + [pending]

            td_start = time.perf_counter()
            t_d0 = time.perf_counter()
            p_taps_mx = mx.expand_dims(mx.array(p_taps_np, dtype=mx.float16), axis=0)
            self.drafter.append_context_kv(p_taps_mx, kv_cache)
            last_norm_h = p_taps_mx[:, -1:, final_tap_off : final_tap_off + h_dim]
            mx.eval(last_norm_h, *(kv_cache._k[i] for i in range(kv_cache.n_layers) if kv_cache._k[i] is not None))
            draft_ms = (time.perf_counter() - t_d0) * 1e3

            verify_ms = 0.0
            reverify_ms = 0.0
            verify_calls = 0
            total_proposed = 0
            total_accepted = 0
            reverify_ties = 0
            suffix_hits = 0

            while len(generated) < max_new_tokens and (ignore_eos or pending not in eos_set):
                rem = max_new_tokens - len(generated)
                cur_b = min(b_size, rem)
                if cur_b <= 0:
                    break

                # Optional zero-GPU exact repo/prompt suffix match (wins on copied code/JSON spans!)
                used_suffix = False
                t_d0 = time.perf_counter()
                draft_tokens: list[int] = []
                if suffix_drafter is not None:
                    cand = suffix_drafter.propose(context_hist, max_draft=cur_b).tokens
                    if len(cand) >= self.min_suffix_match:
                        draft_tokens = [int(t) for t in cand[:cur_b]]
                        used_suffix = True
                if not draft_tokens:
                    draft_tokens = self._draft_parallel(
                        pending,
                        last_norm_h,
                        cur_b,
                        kv_cache,
                        diffusion_steps=d_steps,
                        conf_tau=conf_tau,
                        eos_set=eos_set,
                    )
                draft_ms += (time.perf_counter() - t_d0) * 1e3

                t_v0 = time.perf_counter()
                t_prev_len = self.engine.kv_len
                verify_ids = [int(pending), *draft_tokens]
                preds, _, _ = self.engine.verify_block(verify_ids, return_logits=False)
                margins = self.engine.get_verify_margins(len(verify_ids)) if margin_guard > 0.0 else None
                v_taps_np = self.engine.read_hidden_taps()
                verify_ms += (time.perf_counter() - t_v0) * 1e3

                verify_calls += 1
                n_drafted = len(draft_tokens)
                total_proposed += n_drafted

                emitted: list[int] = []
                n_acc = 0
                finished = False
                verified_taps_np: np.ndarray | None = None
                new_last_norm_h_np: np.ndarray | None = None

                for j in range(n_drafted):
                    if margins is not None and float(margins[j]) < margin_guard:
                        t_r0 = time.perf_counter()
                        self.engine.rollback_kv(t_prev_len + j)
                        pred_j, _ = self.engine.decode_step(verify_ids[j], return_logits=False)
                        s_tap_np = self.engine.read_hidden_taps()
                        reverify_ms += (time.perf_counter() - t_r0) * 1e3
                        reverify_ties += 1
                        emitted.append(int(pred_j))
                        if int(pred_j) == draft_tokens[j]:
                            n_acc += 1
                        verified_taps_np = (
                            s_tap_np if j == 0 else np.concatenate((v_taps_np[:j], s_tap_np), axis=0)
                        )
                        new_last_norm_h_np = s_tap_np[-1:, final_tap_off : final_tap_off + h_dim]
                        if len(emitted) >= rem or (not ignore_eos and int(pred_j) in eos_set):
                            finished = True
                        break

                    pred_j = int(preds[j])
                    if pred_j == draft_tokens[j]:
                        n_acc += 1
                        emitted.append(draft_tokens[j])
                        if len(emitted) >= rem or (not ignore_eos and draft_tokens[j] in eos_set):
                            keep = t_prev_len + 1 + n_acc
                            if keep < self.engine.kv_len:
                                self.engine.rollback_kv(keep)
                            finished = True
                            break
                    else:
                        emitted.append(pred_j)
                        keep = t_prev_len + 1 + n_acc
                        if keep < self.engine.kv_len:
                            self.engine.rollback_kv(keep)
                        verified_taps_np = v_taps_np[: n_acc + 1]
                        new_last_norm_h_np = v_taps_np[
                            n_acc : n_acc + 1, final_tap_off : final_tap_off + h_dim
                        ]
                        if len(emitted) >= rem or (not ignore_eos and pred_j in eos_set):
                            finished = True
                        break
                else:
                    if len(emitted) < rem:
                        bonus_idx = n_drafted
                        if margins is not None and float(margins[bonus_idx]) < margin_guard:
                            t_r0 = time.perf_counter()
                            self.engine.rollback_kv(t_prev_len + bonus_idx)
                            bonus_tok, _ = self.engine.decode_step(
                                verify_ids[bonus_idx], return_logits=False
                            )
                            s_tap_np = self.engine.read_hidden_taps()
                            reverify_ms += (time.perf_counter() - t_r0) * 1e3
                            reverify_ties += 1
                            emitted.append(int(bonus_tok))
                            verified_taps_np = np.concatenate((v_taps_np[:bonus_idx], s_tap_np), axis=0)
                            new_last_norm_h_np = s_tap_np[-1:, final_tap_off : final_tap_off + h_dim]
                        else:
                            bonus_tok = int(preds[bonus_idx])
                            emitted.append(bonus_tok)
                            verified_taps_np = v_taps_np[: bonus_idx + 1]
                            new_last_norm_h_np = v_taps_np[
                                bonus_idx : bonus_idx + 1, final_tap_off : final_tap_off + h_dim
                            ]
                        if len(emitted) >= rem or (not ignore_eos and emitted[-1] in eos_set):
                            finished = True

                total_accepted += n_acc
                if used_suffix and n_acc > 0:
                    suffix_hits += n_acc
                generated.extend(emitted)
                pending = int(emitted[-1])
                if suffix_drafter is not None:
                    suffix_drafter.update(emitted)
                    context_hist.extend(emitted)

                if finished or len(generated) >= max_new_tokens or (not ignore_eos and pending in eos_set):
                    break

                if verified_taps_np is not None and new_last_norm_h_np is not None:
                    t_d0 = time.perf_counter()
                    vt_mx = mx.expand_dims(mx.array(verified_taps_np, dtype=mx.float16), axis=0)
                    self.drafter.append_context_kv(vt_mx, kv_cache)
                    last_norm_h = mx.expand_dims(mx.array(new_last_norm_h_np, dtype=mx.float16), axis=0)
                    mx.eval(
                        last_norm_h,
                        *(kv_cache._k[i] for i in range(kv_cache.n_layers) if kv_cache._k[i] is not None),
                    )
                    draft_ms += (time.perf_counter() - t_d0) * 1e3

            decode_ms = (time.perf_counter() - td_start) * 1e3
            return DFlash2DecodeResult(
                token_ids=generated,
                text=self.engine._decode_tokens(generated),
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated),
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                draft_ms=draft_ms,
                verify_ms=verify_ms,
                reverify_ms=reverify_ms,
                verify_calls=verify_calls,
                proposed_tokens=total_proposed,
                accepted_tokens=total_accepted,
                reverify_ties=reverify_ties,
                suffix_hits=suffix_hits,
                cached_tokens=cached_tokens,
            )
        finally:
            if not keep_taps_armed:
                self.engine.clear_hidden_taps()
            mx.clear_cache()
