"""Pure Apple Silicon MLX EAGLE-3 `DFlash-Tree v2` + Repo-Suffix Lossless Speculative Decoder.

Loads Breakout's `66 MB` FP16 1-layer wide (`d_draft=1024`) 5-tap gated EAGLE-3 drafter
(`dflash_tree_v2_fp16.safetensors` + `config.json`, zero PyTorch dependency!) and runs BOTH
linear & Bayes-optimal M5 Pro dynamic trees (`M = 3..16`) natively on `libsg_metal` via
`verify_block(..., tree_parent, tree_depth, tree_anc)` + GPU `compact_kv` + FP32 MoE routers.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

if TYPE_CHECKING:
    from sg_infer.engine.native_metal import NativeMetalQwen3Engine

# Measured Apple M5 Pro Maple-26B (Q8 Attn + Q8 MLP + FP32 Routers) verify curve @ 1K & 8K
_M5_VERIFY_MS_1K: dict[int, float] = {
    1: 15.81,
    2: 19.20,
    4: 22.49,
    6: 25.49,
    8: 27.03,
    10: 29.38,
    13: 32.50,
    17: 36.80,
}
_M5_VERIFY_MS_8K: dict[int, float] = {
    1: 17.37,
    2: 23.10,
    4: 28.24,
    6: 31.07,
    8: 33.05,
    10: 35.22,
    13: 38.60,
    17: 43.20,
}


def _interp_curve(curve: dict[int, float], m: int) -> float:
    if m in curve:
        return curve[m]
    keys = sorted(curve)
    if m <= keys[0]:
        return curve[keys[0]]
    if m >= keys[-1]:
        slope = (curve[keys[-1]] - curve[keys[-2]]) / float(keys[-1] - keys[-2])
        return curve[keys[-1]] + slope * (m - keys[-1])
    for i in range(len(keys) - 1):
        lo, hi = keys[i], keys[i + 1]
        if lo < m < hi:
            return curve[lo] + ((m - lo) / float(hi - lo)) * (curve[hi] - curve[lo])
    return curve[keys[-1]]


def _m5_verify_ms(m: int, kv_len: int = 1024) -> float:
    """Context-aware Apple M5 Pro Maple-26B verify latency model (interpolates 1K -> 8K)."""
    t1k = _interp_curve(_M5_VERIFY_MS_1K, m)
    if kv_len <= 1024:
        return t1k
    t8k = _interp_curve(_M5_VERIFY_MS_8K, m)
    alpha = min(2.0, float(kv_len - 1024) / 7168.0)
    return t1k + alpha * (t8k - t1k)


def _apply_softcap(logits: mx.array, softcap: float) -> mx.array:
    if softcap <= 0.0:
        return logits
    return mx.tanh(logits / softcap) * softcap


@dataclass
class DFlashTreeV2Config:
    d_model: int
    d_draft: int = 1024
    n_layers: int = 1
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 3072
    context_layer_indices: tuple[int, ...] = (5, 11, 17, 23, 29)
    vocab_shortlist_size: int = 16384
    max_step_embed: int = 12
    tap_gate_bottleneck: int = 16
    rope_theta: float = 10000.0
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DFlashTreeV2Config:
        d = dict(raw)
        d["context_layer_indices"] = tuple(
            int(i) for i in d.get("context_layer_indices", (5, 11, 17, 23, 29))
        )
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


class LearnedMultiTapFusionMLX(nn.Module):
    """5-tap `[5, 11, 17, 23, 29]` per-tap RMSNorm + static & token-adaptive gating."""

    def __init__(self, d_model: int, d_draft: int, n_taps: int, bottleneck: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_taps = int(n_taps)
        self.tap_norms = [_RMSNorm(d_model) for _ in range(n_taps)]
        self.tap_static_logits = mx.zeros((n_taps,), dtype=mx.float16)
        self.tap_probes = [nn.Linear(d_model, bottleneck, bias=False) for _ in range(n_taps)]
        self.tap_gate_head = nn.Linear(n_taps * bottleneck, n_taps, bias=False)
        self.ctx_proj = nn.Linear(n_taps * d_model, d_draft, bias=False)
        self.out_norm = _RMSNorm(d_draft)

    def __call__(self, multi_layer_h: mx.array) -> mx.array:
        d = self.d_model
        normed = [self.tap_norms[i](multi_layer_h[..., i * d : (i + 1) * d]) for i in range(self.n_taps)]
        probe_cat = mx.concatenate([nn.silu(self.tap_probes[i](normed[i])) for i in range(self.n_taps)], axis=-1)
        gate_logits = self.tap_static_logits.reshape(1, 1, self.n_taps) + self.tap_gate_head(probe_cat)
        gates = (float(self.n_taps) * mx.softmax(gate_logits.astype(mx.float32), axis=-1)).astype(
            multi_layer_h.dtype
        )
        gated_cat = mx.concatenate([normed[i] * gates[..., i : i + 1] for i in range(self.n_taps)], axis=-1)
        return self.out_norm(self.ctx_proj(gated_cat))


class Eagle3DraftBlockMLX(nn.Module):
    """Causal / Tree GQA-SwiGLU draft block using fused `mx.fast.rope` & `mx.fast.sdpa`."""

    def __init__(self, cfg: DFlashTreeV2Config) -> None:
        super().__init__()
        self.n_heads = int(cfg.n_heads)
        self.n_kv_heads = int(cfg.n_kv_heads)
        self.head_dim = int(cfg.d_draft // cfg.n_heads)
        self.rope_theta = float(cfg.rope_theta)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_attn = _RMSNorm(cfg.d_draft)
        self.q_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.k_proj = nn.Linear(cfg.d_draft, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_draft, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)

        self.norm_ff = _RMSNorm(cfg.d_draft)
        self.gate_proj = nn.Linear(cfg.d_draft, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_draft, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_draft, bias=False)

    def _qkv_same_pos(self, x: mx.array, pos_scalar: int) -> tuple[mx.array, mx.array, mx.array]:
        """Project Q/K/V when all `W` frontier tokens share identical RoPE position `pos_scalar`."""
        b, w, _ = x.shape
        xn = self.norm_attn(x)
        # Apply RoPE per token at identical offset by placing `w` in batch dim!
        q = self.q_proj(xn).reshape(b * w, self.n_heads, 1, self.head_dim)
        k = self.k_proj(xn).reshape(b * w, self.n_kv_heads, 1, self.head_dim)
        v = self.v_proj(xn).reshape(b, w, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(pos_scalar)
        ).reshape(b, w, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = mx.fast.rope(
            k, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(pos_scalar)
        ).reshape(b, w, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return q, k, v

    def _qkv_seq(self, x: mx.array, start_pos: int) -> tuple[mx.array, mx.array, mx.array]:
        b, s, _ = x.shape
        xn = self.norm_attn(x)
        q = self.q_proj(xn).reshape(b, s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(xn).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(xn).reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(start_pos)
        )
        k = mx.fast.rope(
            k, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=int(start_pos)
        )
        return q, k, v

    def _finish(self, x: mx.array, attn_out: mx.array) -> mx.array:
        b, _, s, _ = attn_out.shape
        merged = attn_out.transpose(0, 2, 1, 3).reshape(b, s, self.n_heads * self.head_dim)
        h = x + self.o_proj(merged)
        fn = self.norm_ff(h)
        return h + self.down_proj(nn.silu(self.gate_proj(fn)) * self.up_proj(fn))

    def forward_seq(
        self,
        x: mx.array,
        start_pos: int,
        past_k: mx.array | None,
        past_v: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        q, k, v = self._qkv_seq(x, start_pos)
        k_all = mx.concatenate((past_k, k), axis=2) if (past_k is not None and past_k.shape[2] > 0) else k
        v_all = mx.concatenate((past_v, v), axis=2) if (past_v is not None and past_v.shape[2] > 0) else v
        mask = "causal" if x.shape[1] > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
        return self._finish(x, out), k, v

    def forward_frontier(
        self,
        x: mx.array,
        pos_scalar: int,
        past_k: mx.array,
        past_v: mx.array,
        attn_mask: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        q, k, v = self._qkv_same_pos(x, pos_scalar)
        k_all = mx.concatenate((past_k, k), axis=2) if past_k.shape[2] > 0 else k
        v_all = mx.concatenate((past_v, v), axis=2) if past_v.shape[2] > 0 else v
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=attn_mask)
        return self._finish(x, out), k, v


class DFlashTreeV2MLX(nn.Module):
    """Pure-MLX EAGLE-3 5-tap gated multi-step tree drafter (`~66 MB` FP16, zero PyTorch)."""

    def __init__(self, cfg: DFlashTreeV2Config, shortlist_ids: mx.array | Sequence[int] | np.ndarray) -> None:
        super().__init__()
        self.cfg = cfg
        self.tap_fusion = LearnedMultiTapFusionMLX(
            cfg.d_model, cfg.d_draft, len(cfg.context_layer_indices), bottleneck=cfg.tap_gate_bottleneck
        )
        self.emb_norm = _RMSNorm(cfg.d_model)
        self.emb_proj = nn.Linear(cfg.d_model, cfg.d_draft, bias=False)
        self.state_norm = _RMSNorm(cfg.d_draft)
        self.step_fuse = nn.Linear(2 * cfg.d_draft, cfg.d_draft, bias=False)
        self.step_embed = mx.zeros((cfg.max_step_embed, cfg.d_draft), dtype=mx.float16)

        self.layers = [Eagle3DraftBlockMLX(cfg) for _ in range(cfg.n_layers)]
        self.out_norm = _RMSNorm(cfg.d_draft)
        self.out_proj = nn.Linear(cfg.d_draft, cfg.d_model, bias=False)

        self.shortlist_ids = (
            shortlist_ids.astype(mx.int32)
            if isinstance(shortlist_ids, mx.array)
            else mx.array(np.asarray(shortlist_ids, dtype=np.int32))
        )

    def _fuse_state_and_emb(self, state: mx.array, tok_emb: mx.array, step_idx: int) -> mx.array:
        s_n = self.state_norm(state)
        e_p = self.emb_proj(self.emb_norm(tok_emb))
        s_emb = self.step_embed[min(step_idx, self.cfg.max_step_embed - 1)].reshape(1, 1, -1)
        return s_n + self.step_fuse(mx.concatenate((s_n, e_p), axis=-1)) + s_emb

    def project_hidden(self, latent: mx.array) -> mx.array:
        return self.out_proj(self.out_norm(latent))

    def make_prefix_cache(self, step: int = 512, max_window: int = 0) -> Any:
        from sg_infer.engine.speculative.dflash2_mlx import DFlash2ContextKVCache

        return DFlash2ContextKVCache(
            n_layers=self.cfg.n_layers,
            n_kv_heads=self.cfg.n_kv_heads,
            head_dim=self.cfg.d_draft // self.cfg.n_heads,
            step=step,
            max_window=max_window,
        )

    def prefill_or_append_kv(
        self,
        multi_layer_h: mx.array,
        next_tok_embs: mx.array,
        prefix_cache: Any,
    ) -> mx.array:
        """Append verified `(taps, next_tok_embs)` into `prefix_cache`; return `last_latent [1,1,D]`."""
        start_pos = int(getattr(prefix_cache, "rope_pos", prefix_cache.length))
        fused = self.tap_fusion(multi_layer_h)
        h = self._fuse_state_and_emb(fused, next_tok_embs, step_idx=0)
        new_pairs: list[tuple[mx.array, mx.array]] = []
        for idx, layer in enumerate(self.layers):
            pk, pv = prefix_cache.get(idx) if prefix_cache.length > 0 else (None, None)
            h, kn, vn = layer.forward_seq(h, start_pos, pk, pv)
            new_pairs.append((kn, vn))
        prefix_cache.append_all(new_pairs)
        return h[:, -1:, :]

    def expand_frontier_step(
        self,
        parent_latents: mx.array,
        cand_embs: mx.array,
        pos_scalar: int,
        step_idx: int,
        prefix_cache: Any,
        tree_kv: list[tuple[mx.array, mx.array]] | None,
        attn_mask: mx.array | None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Expand `W` frontier nodes in ONE batched MLX forward pass."""
        h = self._fuse_state_and_emb(parent_latents, cand_embs, step_idx=step_idx)
        new_tree_kv: list[tuple[mx.array, mx.array]] = []
        for idx, layer in enumerate(self.layers):
            pk, pv = prefix_cache.get(idx)
            if tree_kv is not None:
                past_k = mx.concatenate((pk, tree_kv[idx][0]), axis=2)
                past_v = mx.concatenate((pv, tree_kv[idx][1]), axis=2)
            else:
                past_k, past_v = pk, pv
            h, kn, vn = layer.forward_frontier(h, pos_scalar, past_k, past_v, attn_mask)
            if tree_kv is not None:
                tk = mx.concatenate((tree_kv[idx][0], kn), axis=2)
                tv = mx.concatenate((tree_kv[idx][1], vn), axis=2)
            else:
                tk, tv = kn, vn
            new_tree_kv.append((tk, tv))
        return h, new_tree_kv


def load_dflash_tree_v2_mlx(path: str | Path, *, dtype: mx.Dtype = mx.float16) -> DFlashTreeV2MLX:
    """Load `DFlashTreeV2MLX` from `.safetensors` + `config.json` (zero PyTorch) or `.pt`."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        cfg_path = p / "config.json"
        sf_files = sorted(p.glob("*.safetensors"))
        if not cfg_path.exists() or not sf_files:
            raise FileNotFoundError(f"Expected config.json and *.safetensors under {p}")
        cfg = DFlashTreeV2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        raw = mx.load(str(sf_files[0]))
    elif p.suffix == ".safetensors":
        cfg_path = p.parent / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing sibling config.json next to {p}")
        cfg = DFlashTreeV2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        raw = mx.load(str(p))
    elif p.suffix in (".pt", ".pth"):
        import torch

        obj: dict[str, Any] = torch.load(p, map_location="cpu", weights_only=True)
        cfg = DFlashTreeV2Config.from_dict(dict(obj["cfg"]))
        raw = {k: mx.array(v.detach().cpu().numpy()) for k, v in obj["state_dict"].items()}
    else:
        raise ValueError(f"Unsupported DFlash-Tree v2 path: {p}")

    sl = raw["shortlist_ids"].astype(mx.int32)
    mod = DFlashTreeV2MLX(cfg, sl)
    items = [(k, v.astype(dtype)) for k, v in raw.items() if k != "shortlist_ids"]
    mod.load_weights(items, strict=False)
    mod.shortlist_ids = sl
    mx.eval(mod.parameters(), mod.shortlist_ids)
    return mod


@dataclass(frozen=True)
class DraftTree:
    """Topological `sg_engine_verify_block`-compatible draft tree (`m <= 32`)."""

    tokens: tuple[int, ...]
    tree_parent: tuple[int, ...]
    tree_depth: tuple[int, ...]
    tree_anc: tuple[int, ...]
    node_source: tuple[str, ...]
    children: tuple[tuple[int, ...], ...]

    @property
    def m(self) -> int:
        return len(self.tokens)

    @property
    def is_linear(self) -> bool:
        return self.tree_parent == tuple(range(-1, self.m - 1))

    def find_child(self, node_idx: int, token_id: int) -> int | None:
        for ch in self.children[node_idx]:
            if self.tokens[ch] == token_id:
                return ch
        return None


@dataclass
class ScoredCandidateNode:
    token_id: int
    parent_cid: int
    depth: int
    score: float
    source: str


def _beam_plan_for_budget(max_nodes: int) -> tuple[int, int, int]:
    if max_nodes <= 4:
        return (3, 2, 2)
    if max_nodes == 5:
        return (4, 2, 2)
    if max_nodes == 6:
        return (5, 2, 2)
    if max_nodes == 7:
        return (6, 2, 3)
    if max_nodes == 8:
        return (7, 3, 3)
    if max_nodes == 9:
        return (8, 3, 3)
    if max_nodes <= 16:
        return (8, 3, 4)
    return (10, 4, 5)


def build_priority_hybrid_tree(
    root_token: int,
    eagle_candidates: list[ScoredCandidateNode],
    suffix_tokens: list[int] | None = None,
    *,
    suffix_match_len: int = 0,
    max_nodes: int = 8,
    max_depth: int = 8,
    eos_set: set[int] | None = None,
    mac_bayes_min_nodes: int | None = None,
    kv_len: int = 1024,
    draft_ms_est: float = 2.8,
) -> DraftTree:
    """Fuse EAGLE-3 scored candidates + optional Suffix continuation into an `m <= 32` DraftTree."""
    eos = eos_set or set()
    budget = min(32, max(2, int(max_nodes)))

    trie_tok: list[int] = [int(root_token)]
    trie_parent: list[int] = [-1]
    trie_depth: list[int] = [0]
    trie_score: list[float] = [10.0]
    trie_src: list[str] = ["root"]
    trie_children: list[dict[int, int]] = [{}]

    def _upsert(p_tid: int, tok: int, score: float, src: str) -> int:
        existing = trie_children[p_tid].get(tok)
        if existing is not None:
            if trie_src[existing] != src and (src == "suffix" or trie_src[existing] == "suffix"):
                trie_score[existing] = max(trie_score[existing], score) + 0.35 * min(
                    trie_score[existing], score
                )
                if src == "suffix":
                    trie_src[existing] = "suffix"
            elif score > trie_score[existing]:
                trie_score[existing] = score
            return existing
        idx = len(trie_tok)
        trie_tok.append(int(tok))
        trie_parent.append(p_tid)
        trie_depth.append(trie_depth[p_tid] + 1)
        trie_score.append(float(score))
        trie_src.append(src)
        trie_children.append({})
        trie_children[p_tid][int(tok)] = idx
        return idx

    cid_to_trie: dict[int, int] = {0: 0}
    for c_idx, cand in enumerate(eagle_candidates, start=1):
        p_trie = cid_to_trie.get(cand.parent_cid)
        if p_trie is None or trie_depth[p_trie] >= max_depth:
            continue
        cid_to_trie[c_idx] = _upsert(p_trie, cand.token_id, cand.score, cand.source)

    if suffix_tokens:
        base_p = 0.90 if suffix_match_len >= 6 else (0.76 if suffix_match_len >= 4 else 0.56)
        decay = 0.92 if suffix_match_len >= 6 else (0.86 if suffix_match_len >= 4 else 0.78)
        cur = 0
        sc = base_p
        for tid in suffix_tokens:
            if trie_depth[cur] >= max_depth:
                break
            cur = _upsert(cur, int(tid), sc, "suffix")
            sc *= decay
            if tid in eos:
                break

    selected_trie: list[int] = [0]
    selected_set: set[int] = {0}
    frontier: list[int] = list(trie_children[0].values())
    while len(selected_trie) < budget and frontier:
        best_pos = max(
            range(len(frontier)), key=lambda i: (trie_score[frontier[i]], -trie_depth[frontier[i]])
        )
        pick = frontier.pop(best_pos)
        if pick in selected_set:
            continue
        selected_trie.append(pick)
        selected_set.add(pick)
        if trie_tok[pick] not in eos:
            frontier.extend(trie_children[pick].values())

    if mac_bayes_min_nodes is not None and len(selected_trie) >= 1:
        lo_m = max(1, min(int(mac_bayes_min_nodes), len(selected_trie)))
        best_m = lo_m
        best_rate = -1.0
        exp_acc = 1.0
        if lo_m == 1:
            best_rate = 1.0 / (_m5_verify_ms(1, kv_len) + 0.35)
            best_m = 1
        for m_cur in range(2, len(selected_trie) + 1):
            exp_acc += min(0.99, max(0.0, trie_score[selected_trie[m_cur - 1]]))
            if m_cur >= lo_m:
                rate = exp_acc / (_m5_verify_ms(m_cur, kv_len) + draft_ms_est)
                if rate > best_rate:
                    best_rate = rate
                    best_m = m_cur
        selected_trie = selected_trie[:best_m]

    trie_to_out: dict[int, int] = {}
    tokens: list[int] = []
    parents: list[int] = []
    depths: list[int] = []
    ancs: list[int] = []
    sources: list[str] = []
    child_lists: list[list[int]] = []

    for out_i, t_id in enumerate(selected_trie):
        trie_to_out[t_id] = out_i
        p_t = trie_parent[t_id]
        p_out = -1 if p_t < 0 else trie_to_out[p_t]
        tokens.append(trie_tok[t_id])
        parents.append(p_out)
        depths.append(trie_depth[t_id])
        ancs.append((1 << out_i) if p_out < 0 else (ancs[p_out] | (1 << out_i)))
        sources.append(trie_src[t_id])
        child_lists.append([])
        if p_out >= 0:
            child_lists[p_out].append(out_i)

    return DraftTree(
        tokens=tuple(tokens),
        tree_parent=tuple(parents),
        tree_depth=tuple(depths),
        tree_anc=tuple(ancs),
        node_source=tuple(sources),
        children=tuple(tuple(c) for c in child_lists),
    )


@dataclass
class DFlashTreeV2Result:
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
    mean_tree_nodes: float
    tree_branch_hits: int
    suffix_branch_hits: int
    reverify_ties: int
    cached_tokens: int = 0

    @property
    def decode_tok_s(self) -> float:
        n_dec = max(0, self.generated_tokens - 1)
        return (n_dec / (self.decode_ms / 1e3)) if self.decode_ms > 0 else 0.0

    @property
    def mean_accepted_per_pass(self) -> float:
        n_dec = max(0, self.generated_tokens - 1)
        return (n_dec / self.verify_calls) if self.verify_calls > 0 else 0.0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted_tokens / self.proposed_tokens) if self.proposed_tokens > 0 else 0.0


class DFlashTreeV2NativeSpecDecoder:
    """100% lossless pure-MLX EAGLE-3 `DFlash-Tree v2` + Repo-Suffix decoder on `libsg_metal`."""

    def __init__(
        self,
        engine: NativeMetalQwen3Engine,
        drafter: DFlashTreeV2MLX,
        *,
        max_tree_nodes: int = 8,
        max_depth: int | None = None,
        enable_tree_branches: bool = True,
        enable_repo_suffix: bool = True,
        mac_bayes_adaptive: bool = False,
        adaptive_min_nodes: int = 1,
        adaptive_max_nodes: int = 10,
        skip_below_p1: float = 0.42,
        stop_prob_tau: float = 0.04,
        tie_margin: float = 1.00,
        ultra_tie_margin: float = 0.0,
        max_draft_ctx: int = 512,
        logit_softcap: float | None = None,
        suffix_min_n: int = 3,
        suffix_max_len: int = 12,
    ) -> None:
        self.engine = engine
        self.drafter = drafter
        self.max_tree_nodes = min(32, max(2, int(max_tree_nodes)))
        plan_d, plan_k, plan_w = _beam_plan_for_budget(self.max_tree_nodes)
        self.max_depth = int(max_depth or plan_d)
        self.topk_per_node = plan_k
        self.frontier_width = plan_w
        self.enable_tree_branches = bool(enable_tree_branches)
        self.enable_repo_suffix = bool(enable_repo_suffix)
        self.mac_bayes_adaptive = bool(mac_bayes_adaptive)
        self.adaptive_min_nodes = max(1, int(adaptive_min_nodes))
        self.adaptive_max_nodes = min(32, int(adaptive_max_nodes))
        self.skip_below_p1 = float(skip_below_p1)
        self.stop_prob_tau = float(stop_prob_tau)
        self.tie_margin = float(tie_margin)
        self.ultra_tie_margin = float(ultra_tie_margin)
        self.max_draft_ctx = max(64, int(max_draft_ctx))
        self.suffix_min_n = int(suffix_min_n)
        self.suffix_max_len = int(suffix_max_len)
        self._tail_taps_start: int = 0
        self._tail_taps_np: np.ndarray | None = None
        self._tail_token_ids: list[int] = []
        self.logit_softcap = (
            float(logit_softcap)
            if logit_softcap is not None
            else float(getattr(engine, "_final_logit_softcap", 0.0) or 0.0)
        )

        sl_np = np.asarray(drafter.shortlist_ids, dtype=np.int32).reshape(-1)
        self._shortlist_np = sl_np
        self._shortlist_mx = drafter.shortlist_ids
        self._tok_to_short: dict[int, int] = {int(t): i for i, t in enumerate(sl_np.tolist())}

        w_short_np = engine.lookup_embeddings(sl_np, apply_embed_scale=False)
        self._w_short = mx.array(w_short_np, dtype=mx.float16)
        self._w_short_t = mx.transpose(self._w_short)
        mx.eval(self._w_short, self._w_short_t)

        self._embed_scale = float(getattr(engine, "_embed_scale", 1.0) or 1.0)
        if self._embed_scale <= 0.0:
            self._embed_scale = 1.0
        probe_n = min(4, int(sl_np.size))
        if probe_n > 0:
            emb_sc = engine.lookup_embeddings(sl_np[:probe_n], apply_embed_scale=True).astype(np.float32)
            cand = w_short_np[:probe_n].astype(np.float32) * self._embed_scale
            rel = float(np.max(np.abs(emb_sc - cand))) / max(1.0, float(np.max(np.abs(emb_sc))))
            self._can_gather_emb = rel < 1e-2
        else:
            self._can_gather_emb = False

    def _lookup_scaled_emb_mx(self, tokens: Sequence[int]) -> mx.array:
        if self._can_gather_emb:
            idxs = [self._tok_to_short.get(int(t), -1) for t in tokens]
            if all(i >= 0 for i in idxs):
                emb = mx.take(self._w_short, mx.array(idxs, dtype=mx.int32), axis=0)
                if abs(self._embed_scale - 1.0) > 1e-6:
                    emb = (emb.astype(mx.float32) * self._embed_scale).astype(mx.float16)
                return emb
        return mx.array(self.engine.lookup_embeddings(tokens, apply_embed_scale=True), dtype=mx.float16)

    def _shortlist_topk(self, latents: mx.array, k: int) -> tuple[list[list[float]], list[list[int]]]:
        pred_h = self.drafter.project_hidden(latents)  # [1, W, H]
        s_logits = pred_h[0] @ self._w_short_t         # [W, S]
        cal = _apply_softcap(s_logits.astype(mx.float32), self.logit_softcap)
        probs = mx.softmax(cal, axis=-1)
        kk = min(int(k), int(probs.shape[-1]))
        if kk == 1:
            top_si = mx.argmax(probs, axis=-1, keepdims=True)
            top_p = mx.take_along_axis(probs, top_si, axis=-1)
            top_t = mx.take(self._shortlist_mx, top_si, axis=0)
        else:
            # argpartition is O(S) on GPU!
            part = mx.argpartition(-probs, kth=kk - 1, axis=-1)[:, :kk]
            p_sub = mx.take_along_axis(probs, part, axis=-1)
            order = mx.argsort(-p_sub, axis=-1)
            top_si = mx.take_along_axis(part, order, axis=-1)
            top_p = mx.take_along_axis(p_sub, order, axis=-1)
            top_t = mx.take(self._shortlist_mx, top_si, axis=0)
        mx.eval(top_p, top_t)
        return top_p.tolist(), top_t.tolist()

    def _expand_candidates(
        self,
        root_latent: mx.array,
        prefix_cache: Any,
        *,
        max_depth: int,
        topk: int,
        width: int,
        enable_branches: bool,
        eos_set: set[int],
        skip_below_p1: float = 0.0,
        adaptive_depth: bool = False,
    ) -> list[ScoredCandidateNode]:
        kv_len = int(prefix_cache.length)
        rope_base = int(getattr(prefix_cache, "rope_pos", kv_len))
        k0 = 1 if not enable_branches else topk
        p0_rows, t0_rows = self._shortlist_topk(root_latent, k=k0)
        p0_list, t0_list = p0_rows[0], t0_rows[0]
        p_top1 = float(p0_list[0]) if p0_list else 0.0
        if skip_below_p1 > 0.0 and p_top1 < skip_below_p1:
            return []

        eff_max_depth = max_depth
        if adaptive_depth:
            if p_top1 < 0.65:
                eff_max_depth = min(max_depth, 3)
            elif p_top1 < 0.85:
                eff_max_depth = min(max_depth, 5)

        cands: list[ScoredCandidateNode] = []
        frontier: list[tuple[int, int, float, mx.array, list[int]]] = []
        for idx_k, (pr, tid) in enumerate(zip(p0_list, t0_list)):
            if idx_k > 0 and pr < self.stop_prob_tau:
                continue
            src = "eagle_trunk" if idx_k == 0 else "eagle_branch"
            cands.append(ScoredCandidateNode(int(tid), 0, 1, float(pr), src))
            cid = len(cands)
            if int(tid) not in eos_set:
                frontier.append((cid, int(tid), float(pr), root_latent, []))

        tree_kv: list[tuple[mx.array, mx.array]] | None = None
        for depth in range(2, eff_max_depth + 1):
            if not frontier:
                break
            w = len(frontier)
            parent_lat = frontier[0][3] if w == 1 else mx.concatenate([f[3] for f in frontier], axis=1)
            f_embs = mx.expand_dims(self._lookup_scaled_emb_mx([f[1] for f in frontier]), axis=0)
            t_prev = 0 if tree_kv is None else int(tree_kv[0][0].shape[2])

            if w == 1:
                attn_mask = None
            else:
                m_np = np.zeros((1, 1, w, kv_len + t_prev + w), dtype=np.bool_)
                m_np[0, 0, :, :kv_len] = True
                for i, f_item in enumerate(frontier):
                    for a_slot in f_item[4]:
                        m_np[0, 0, i, kv_len + a_slot] = True
                    m_np[0, 0, i, kv_len + t_prev + i] = True
                attn_mask = mx.array(m_np)

            out_lat, tree_kv = self.drafter.expand_frontier_step(
                parent_lat,
                f_embs,
                pos_scalar=rope_base + depth - 2,
                step_idx=depth - 1,
                prefix_cache=prefix_cache,
                tree_kv=tree_kv,
                attn_mask=attn_mask,
            )
            k_step = 1 if not enable_branches else topk
            top_pd, top_td = self._shortlist_topk(out_lat, k=k_step)

            next_pool: list[tuple[float, int, int, mx.array, list[int], str]] = []
            for i, (p_cid, _ptok, p_prob, _plat, p_anc) in enumerate(frontier):
                my_anc = [*p_anc, t_prev + i]
                my_lat = out_lat[:, i : i + 1, :]
                for j, (pr_j, tid_j) in enumerate(zip(top_pd[i], top_td[i])):
                    joint = p_prob * float(pr_j)
                    if j > 0 and joint < self.stop_prob_tau:
                        continue
                    src = "eagle_trunk" if (i == 0 and j == 0) else "eagle_branch"
                    next_pool.append((joint, p_cid, int(tid_j), my_lat, my_anc, src))

            if not next_pool:
                break
            next_pool.sort(key=lambda x: x[0], reverse=True)
            next_frontier: list[tuple[int, int, float, mx.array, list[int]]] = []
            cap_w = 1 if not enable_branches else width
            for joint, p_cid, tid_j, my_lat, my_anc, src in next_pool[:cap_w]:
                if joint < self.stop_prob_tau and len(next_frontier) >= 1:
                    break
                cands.append(ScoredCandidateNode(tid_j, p_cid, depth, joint, src))
                cid = len(cands)
                if tid_j not in eos_set:
                    next_frontier.append((cid, tid_j, joint, my_lat, my_anc))
            frontier = next_frontier
        return cands

    def _stitch_prefill_taps(
        self,
        prompt_ids: Sequence[int],
        new_taps_np: np.ndarray,
        *,
        cached_tokens: int,
    ) -> tuple[np.ndarray, int]:
        """Stitch cached prefix taps with newly prefilled taps only when strictly contiguous.

        Guarantees ``p_taps_np.shape[0] == len(prompt_ids) - taps_start`` (never stitches
        across a missing decode-token gap or mismatched prefix tokens).
        """
        prompt_len = len(prompt_ids)
        n_new_taps = int(new_taps_np.shape[0])
        new_start = prompt_len - n_new_taps
        want_start = max(0, prompt_len - self.max_draft_ctx)

        p_taps_np = new_taps_np
        taps_start = new_start
        if (
            cached_tokens > 0
            and new_start > want_start
            and self._tail_taps_np is not None
            and len(self._tail_token_ids) == int(self._tail_taps_np.shape[0])
        ):
            tail_end = self._tail_taps_start + int(self._tail_taps_np.shape[0])
            ov_lo = max(want_start, self._tail_taps_start)
            ov_hi = min(new_start, tail_end)
            # Require strict contiguity (ov_hi == new_start) AND exact token-ID parity
            # so concatenated taps align 1-to-1 with prompt_ids[ov_lo:prompt_len].
            if ov_hi == new_start and ov_hi > ov_lo:
                rel_lo = ov_lo - self._tail_taps_start
                rel_hi = ov_hi - self._tail_taps_start
                if self._tail_token_ids[rel_lo:rel_hi] == [int(t) for t in prompt_ids[ov_lo:ov_hi]]:
                    old_slice = self._tail_taps_np[rel_lo:rel_hi]
                    p_taps_np = np.concatenate((old_slice, new_taps_np), axis=0)
                    taps_start = ov_lo

        if int(p_taps_np.shape[0]) > self.max_draft_ctx:
            drop = int(p_taps_np.shape[0]) - self.max_draft_ctx
            p_taps_np = p_taps_np[drop:]
            taps_start += drop
        return p_taps_np, taps_start

    def _commit_tail_taps(
        self,
        tail_start: int,
        chunks: list[np.ndarray],
        tokens: list[int],
    ) -> None:
        """Persist the latest contiguous ``<= max_draft_ctx`` taps + token IDs for prefix reuse."""
        non_empty = [c for c in chunks if c is not None and int(c.shape[0]) > 0]
        if not non_empty:
            self._tail_taps_start = 0
            self._tail_taps_np = None
            self._tail_token_ids = []
            return
        merged = non_empty[0] if len(non_empty) == 1 else np.concatenate(non_empty, axis=0)
        if int(merged.shape[0]) != len(tokens):
            self._tail_taps_start = 0
            self._tail_taps_np = None
            self._tail_token_ids = []
            return
        if int(merged.shape[0]) > self.max_draft_ctx:
            drop = int(merged.shape[0]) - self.max_draft_ctx
            merged = merged[drop:]
            tokens = tokens[drop:]
            tail_start += drop
        self._tail_taps_start = int(tail_start)
        self._tail_taps_np = merged.copy()
        self._tail_token_ids = [int(t) for t in tokens]

    def generate(
        self,
        prompt: str | Sequence[int],
        *,
        max_new_tokens: int = 128,
        eos_id: int | None = None,
        ignore_eos: bool = False,
        max_tree_nodes: int | None = None,
        enable_tree_branches: bool | None = None,
        enable_repo_suffix: bool | None = None,
        mac_bayes_adaptive: bool | None = None,
        tie_margin: float | None = None,
        reset_kv: bool = True,
        reuse_prefix: bool = False,
        keep_taps_armed: bool = False,
        on_tokens: Callable[[list[int]], None] | None = None,
    ) -> DFlashTreeV2Result:
        prompt_ids = self.engine._encode_prompt(prompt)
        prompt_len = len(prompt_ids)
        m_budget = min(32, max(2, int(max_tree_nodes or self.max_tree_nodes)))
        plan_d, plan_k, plan_w = _beam_plan_for_budget(m_budget)
        use_branches = self.enable_tree_branches if enable_tree_branches is None else bool(enable_tree_branches)
        use_suffix = self.enable_repo_suffix if enable_repo_suffix is None else bool(enable_repo_suffix)
        use_mac_bayes = self.mac_bayes_adaptive if mac_bayes_adaptive is None else bool(mac_bayes_adaptive)
        margin_guard = self.tie_margin if tie_margin is None else float(tie_margin)

        eos_set: set[int] = set()
        if not ignore_eos:
            eos_set.update(int(x) for x in getattr(self.engine, "eos_token_ids", ()))
            eos_set.add(int(self.engine.eos_token_id if eos_id is None else eos_id))

        # Hard-cap tap buffer to `max_draft_ctx` (<=512 tokens = 14.4 MB, O(1) RAM at 8K/32K!)
        self.engine.set_hidden_taps(
            self.drafter.cfg.context_layer_indices,
            include_final_norm=False,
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

            # Stitch tail taps (<= max_draft_ctx) so drafter stays inside its <=576 RoPE horizon!
            p_taps_np, taps_start = self._stitch_prefill_taps(
                prompt_ids, new_taps_np, cached_tokens=cached_tokens
            )
            tail_start = taps_start
            tail_taps_chunks: list[np.ndarray] = [p_taps_np.copy()]
            tail_tokens: list[int] = [int(t) for t in prompt_ids[taps_start:prompt_len]]
            self._commit_tail_taps(tail_start, tail_taps_chunks, tail_tokens)

            generated = [int(pending)]
            if on_tokens is not None:
                on_tokens([int(pending)])
            live_ctx = list(prompt_ids) + [int(pending)]
            prefix_cache = self.drafter.make_prefix_cache(
                step=min(512, self.max_draft_ctx), max_window=self.max_draft_ctx
            )

            suffix_drafter = None
            if use_suffix:
                from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter

                suffix_drafter = SuffixPromptDrafter(min_n=self.suffix_min_n)
                suffix_drafter.reset()
                suffix_drafter.update(prompt_ids[-4096:])
                suffix_drafter.update([int(pending)])

            td_start = time.perf_counter()
            t_d0 = time.perf_counter()
            p_taps_mx = mx.expand_dims(mx.array(p_taps_np, dtype=mx.float16), axis=0)
            next_tok_seq = list(prompt_ids[taps_start + 1 :]) + [int(pending)]
            next_embs_mx = mx.expand_dims(self._lookup_scaled_emb_mx(next_tok_seq), axis=0)
            root_lat = self.drafter.prefill_or_append_kv(p_taps_mx, next_embs_mx, prefix_cache)
            mx.eval(
                root_lat,
                *(prefix_cache._k[i] for i in range(prefix_cache.n_layers) if prefix_cache._k[i] is not None),
            )
            del p_taps_mx, next_embs_mx, p_taps_np, new_taps_np
            draft_ms = (time.perf_counter() - t_d0) * 1e3

            def _replay_hairline_tie(replay_seq: list[int], fallback_tok: int, fallback_tap: np.ndarray) -> tuple[int, np.ndarray]:
                """Pure-AR decode_step hairline KV replay (NEVER uses GEMM prefill on gen_tail!)."""
                gen_len = len(replay_seq) - prompt_len
                if 0 < gen_len <= 96 and self.engine.kv_len >= prompt_len:
                    self.engine.rollback_kv(prompt_len)
                    if self.engine.kv_len == prompt_len:
                        for gt in replay_seq[prompt_len:-1]:
                            self.engine.decode_step(int(gt), return_logits=False)
                        pt, _ = self.engine.decode_step(int(replay_seq[-1]), return_logits=False)
                        return int(pt), self.engine.read_hidden_taps()
                return fallback_tok, fallback_tap

            verify_ms = 0.0
            reverify_ms = 0.0
            verify_calls = 0
            total_proposed = 0
            total_accepted = 0
            total_tree_nodes = 0
            tree_hits = 0
            suffix_hits = 0
            reverify_ties = 0

            kv_cap = int(getattr(self.engine, "max_seq_len", 0) or 0)

            while len(generated) < max_new_tokens and (ignore_eos or pending not in eos_set):
                rem = max_new_tokens - len(generated)
                kv_headroom = (kv_cap - int(self.engine.kv_len)) if kv_cap > 0 else (rem + 1)
                if kv_headroom <= 0:
                    break
                cur_d = min(plan_d, rem, max(1, kv_headroom - 1))
                if cur_d <= 0:
                    break

                t_d0 = time.perf_counter()
                suf_toks: list[int] | None = None
                suf_len = 0
                if suffix_drafter is not None:
                    prop = suffix_drafter.propose(live_ctx, max_draft=min(self.suffix_max_len, rem))
                    if prop.tokens:
                        suf_toks = [int(t) for t in prop.tokens]
                        suf_len = len(suf_toks)

                cands = self._expand_candidates(
                    root_lat,
                    prefix_cache,
                    max_depth=cur_d,
                    topk=plan_k,
                    width=plan_w,
                    enable_branches=use_branches,
                    eos_set=eos_set,
                    skip_below_p1=(self.skip_below_p1 if (use_mac_bayes and suf_len < 3) else 0.0),
                    adaptive_depth=use_mac_bayes,
                )
                eff_budget = (
                    min(self.adaptive_max_nodes, rem + 1)
                    if use_mac_bayes
                    else min(m_budget, rem + 1 if not (use_branches or use_suffix) else m_budget)
                )
                eff_budget = min(eff_budget, kv_headroom)
                if eff_budget <= 1 or (use_mac_bayes and not cands and suf_len < 3):
                    tree = DraftTree(
                        tokens=(int(pending),),
                        tree_parent=(-1,),
                        tree_depth=(0,),
                        tree_anc=(1,),
                        node_source=("root",),
                        children=((),),
                    )
                else:
                    tree = build_priority_hybrid_tree(
                        pending,
                        cands,
                        suf_toks,
                        suffix_match_len=suf_len,
                        max_nodes=eff_budget,
                        max_depth=min(max(cur_d, self.suffix_max_len), rem),
                        eos_set=eos_set,
                        mac_bayes_min_nodes=(
                            min(self.adaptive_min_nodes, eff_budget) if use_mac_bayes else None
                        ),
                        kv_len=self.engine.kv_len,
                    )
                draft_ms += (time.perf_counter() - t_d0) * 1e3

                # Fast exact M=1 fallback when Bayes gate skips low-confidence speculation!
                if tree.m == 1:
                    t_v0 = time.perf_counter()
                    pred_tok, _ = self.engine.decode_step(int(pending), return_logits=False)
                    verified_taps_np = self.engine.read_hidden_taps()
                    verify_ms += (time.perf_counter() - t_v0) * 1e3
                    if self.ultra_tie_margin > 0.0:
                        m1 = self.engine.get_verify_margins(1)
                        if m1.size > 0 and float(m1[0]) < self.ultra_tie_margin:
                            t_r0 = time.perf_counter()
                            pred_tok, verified_taps_np = _replay_hairline_tie(
                                live_ctx, int(pred_tok), verified_taps_np
                            )
                            reverify_ms += (time.perf_counter() - t_r0) * 1e3
                            reverify_ties += 1
                    verify_calls += 1
                    total_tree_nodes += 1
                    step_in_tok = int(pending)
                    if int(verified_taps_np.shape[0]) == 1:
                        tail_taps_chunks.append(verified_taps_np.copy())
                        tail_tokens.append(step_in_tok)
                    emitted = [int(pred_tok)]
                    generated.extend(emitted)
                    if on_tokens is not None:
                        on_tokens(emitted)
                    live_ctx.extend(emitted)
                    pending = int(pred_tok)
                    if suffix_drafter is not None:
                        suffix_drafter.update(emitted)
                    if len(generated) >= max_new_tokens or (not ignore_eos and pending in eos_set):
                        break
                    t_d0 = time.perf_counter()
                    vt_mx = mx.expand_dims(mx.array(verified_taps_np, dtype=mx.float16), axis=0)
                    em_embs_mx = mx.expand_dims(self._lookup_scaled_emb_mx(emitted), axis=0)
                    root_lat = self.drafter.prefill_or_append_kv(vt_mx, em_embs_mx, prefix_cache)
                    mx.eval(
                        root_lat,
                        *(
                            prefix_cache._k[i]
                            for i in range(prefix_cache.n_layers)
                            if prefix_cache._k[i] is not None
                        ),
                    )
                    draft_ms += (time.perf_counter() - t_d0) * 1e3
                    continue

                t_v0 = time.perf_counter()
                t_prev_len = self.engine.kv_len
                if tree.is_linear:
                    preds, _, _ = self.engine.verify_block(tree.tokens, return_logits=False)
                else:
                    preds, _, _ = self.engine.verify_block(
                        tree.tokens,
                        tree_parent=tree.tree_parent,
                        tree_depth=tree.tree_depth,
                        tree_anc=tree.tree_anc,
                        return_logits=False,
                    )
                margins = self.engine.get_verify_margins(tree.m) if margin_guard > 0.0 else None
                v_taps_np = self.engine.read_hidden_taps()
                verify_ms += (time.perf_counter() - t_v0) * 1e3

                verify_calls += 1
                total_proposed += tree.m - 1
                total_tree_nodes += tree.m

                # Exact bit-identical greedy tree walk + GPU KV compaction + M=1 near-tie guard
                accepted_nodes: list[int] = [0]
                emitted: list[int] = []
                n_acc = 0
                cur_node = 0
                finished = False
                verified_taps_np: np.ndarray

                while True:
                    if margins is not None and float(margins[cur_node]) < margin_guard:
                        t_r0 = time.perf_counter()
                        prefix_nodes = accepted_nodes[:-1]
                        if not prefix_nodes:
                            self.engine.rollback_kv(t_prev_len)
                        else:
                            self.engine.compact_kv(
                                t_prev_len,
                                prefix_nodes,
                                kept_tokens=[tree.tokens[idx] for idx in prefix_nodes],
                            )
                        pred_tok, _ = self.engine.decode_step(tree.tokens[cur_node], return_logits=False)
                        s_tap_np = self.engine.read_hidden_taps()
                        if self.ultra_tie_margin > 0.0:
                            m1 = self.engine.get_verify_margins(1)
                            if m1.size > 0 and float(m1[0]) < self.ultra_tie_margin:
                                replay_prefix = list(live_ctx) + list(emitted)
                                pred_tok, s_tap_np = _replay_hairline_tie(
                                    replay_prefix, int(pred_tok), s_tap_np
                                )
                        reverify_ms += (time.perf_counter() - t_r0) * 1e3
                        reverify_ties += 1
                        emitted.append(int(pred_tok))
                        verified_taps_np = (
                            s_tap_np
                            if not prefix_nodes
                            else np.concatenate((v_taps_np[prefix_nodes], s_tap_np), axis=0)
                        )
                        if len(emitted) >= rem or (not ignore_eos and int(pred_tok) in eos_set):
                            finished = True
                        break

                    pred_tok = int(preds[cur_node])
                    emitted.append(pred_tok)
                    if len(emitted) >= rem or (not ignore_eos and pred_tok in eos_set):
                        self.engine.compact_kv(
                            t_prev_len,
                            accepted_nodes,
                            kept_tokens=[tree.tokens[idx] for idx in accepted_nodes],
                        )
                        verified_taps_np = v_taps_np[accepted_nodes]
                        finished = True
                        break

                    child = tree.find_child(cur_node, pred_tok)
                    if child is None:
                        self.engine.compact_kv(
                            t_prev_len,
                            accepted_nodes,
                            kept_tokens=[tree.tokens[idx] for idx in accepted_nodes],
                        )
                        verified_taps_np = v_taps_np[accepted_nodes]
                        break

                    src = tree.node_source[child]
                    if src == "eagle_branch":
                        tree_hits += 1
                    elif src == "suffix":
                        suffix_hits += 1
                    n_acc += 1
                    accepted_nodes.append(child)
                    cur_node = child

                step_in_toks = [int(tree.tokens[idx]) for idx in accepted_nodes]
                if int(verified_taps_np.shape[0]) == len(step_in_toks):
                    tail_taps_chunks.append(verified_taps_np.copy())
                    tail_tokens.extend(step_in_toks)

                total_accepted += n_acc
                generated.extend(emitted)
                if on_tokens is not None and emitted:
                    on_tokens(emitted)
                live_ctx.extend(emitted)
                pending = int(emitted[-1])
                if suffix_drafter is not None:
                    suffix_drafter.update(emitted)

                if finished or len(generated) >= max_new_tokens or (not ignore_eos and pending in eos_set):
                    break

                t_d0 = time.perf_counter()
                vt_mx = mx.expand_dims(mx.array(verified_taps_np, dtype=mx.float16), axis=0)
                em_embs_mx = mx.expand_dims(self._lookup_scaled_emb_mx(emitted), axis=0)
                root_lat = self.drafter.prefill_or_append_kv(vt_mx, em_embs_mx, prefix_cache)
                mx.eval(
                    root_lat,
                    *(prefix_cache._k[i] for i in range(prefix_cache.n_layers) if prefix_cache._k[i] is not None),
                )
                draft_ms += (time.perf_counter() - t_d0) * 1e3

            self._commit_tail_taps(tail_start, tail_taps_chunks, tail_tokens)
            decode_ms = (time.perf_counter() - td_start) * 1e3
            return DFlashTreeV2Result(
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
                mean_tree_nodes=(total_tree_nodes / verify_calls) if verify_calls > 0 else 0.0,
                tree_branch_hits=tree_hits,
                suffix_branch_hits=suffix_hits,
                reverify_ties=reverify_ties,
                cached_tokens=cached_tokens,
            )
        finally:
            if not keep_taps_armed:
                self.engine.clear_hidden_taps()
            mx.clear_cache()
