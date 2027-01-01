"""Hardware-Aware Tree DFlash2 Prototype for Apple Silicon MLX.

Implements Liquid AI's hardware-aware Tree DFlash2 algorithm (co-designed for Apple M5
16-row NAX tensor-unit tiles) directly in native MLX, compatible with official Meta
`MuseDFlashDrafter` and standard MLX causal LMs:

1. **Dynamic Top-K Connected Tree Construction (`build_dynamic_dflash2_tree`)**:
   Given unary top-`S` candidates and DFlash2 low-rank bilinear transition log-probabilities
   `log P(cand[k, c] | cand[k-1, p])`, selects the `K` paths with highest cumulative path
   log-probability via best-first expansion. Because `log P <= 0`, every child's score is
   `<=` its parent's score, guaranteeing the top-`K` nodes ALWAYS form a single connected
   rooted tree in topological order (`parents[i] < i`), adapting automatically from a deep
   chain (high confidence) to a wide branching tree (uncertainty).
2. **Custom Ancestor-Only Tree Attention Mask & Depth-Aligned RoPE (`build_tree_attention_mask`,
   `forward_target_tree`)**:
   Each tree node `i` sits in KV slot `prefix_len + i`, receives RoPE at true logical depth
   `prefix_len + depths[i]`, and attends strictly to the valid prefix (respecting any
   sliding window at `prefix_len + depths[i]`) plus its own ancestors in the tree.
3. **Lossless Tree Rejection Verification (`verify_tree_greedy`, `verify_tree_sampling`)**:
   - Greedy: exact bit-for-bit match against autoregressive greedy decoding.
   - Stochastic: exact SpecInfer / `lfm3-metal` `spec_sample` tree rejection sampling over
     deterministic draft children (with residual support renormalization) or stochastic
     draft distributions, guaranteeing zero distortion of the target distribution.
4. **KV-Cache Compaction (`compact_tree_kv_cache`)**:
   Moves accepted off-chain tree nodes `[p_1, ..., p_a]` into contiguous slots
   `[pos0 + 1 .. pos0 + a]` and trims all rejected tree slots so subsequent decode steps
   see an exact dense autoregressive KV cache.
5. **Frequency-Pruned Drafter `lm_head` (`FrequencyPrunedDraftHead`)**:
   Slices the drafter's output projection (supporting FP16/BF16 `nn.Linear`, tied
   `nn.Embedding`, and 4-bit `nn.QuantizedLinear` / `nn.QuantizedEmbedding`) to the top
   `V_draft` most frequent tokens (e.g. `48K / 202K` or `48K / 128K`), slashing drafter
   head DRAM traffic by `2.67x-4.21x` while the target model ALWAYS verifies over the full
   vocabulary (100% lossless!).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn

from sg_infer.engine.speculative.verifier import (
    apply_lm_head,
    cache_offset,
    logits_to_probs,
    sample_from_probs,
    trim_cache,
)

# ---------------------------------------------------------------------------
# 1. Dynamic Connected Draft Tree Construction
# ---------------------------------------------------------------------------


@dataclass
class DraftTree:
    """Topological representation of a rooted speculative draft tree of `M = K + 1` nodes.

    Node 0 is always the verified anchor (`parents[0] = -1`, `depths[0] = 0`).
    Nodes `1..K` are drafted candidate tokens in topological order (`0 <= parents[i] < i`).
    """

    node_tokens: list[int]
    parents: list[int]
    depths: list[int]
    ancestor_masks: list[int]
    path_log_probs: list[float]

    @property
    def num_nodes(self) -> int:
        return len(self.node_tokens)

    @property
    def num_draft_nodes(self) -> int:
        return max(0, len(self.node_tokens) - 1)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    @property
    def children_by_node(self) -> list[list[int]]:
        kids: list[list[int]] = [[] for _ in range(self.num_nodes)]
        for i in range(1, self.num_nodes):
            kids[self.parents[i]].append(i)
        return kids

    @property
    def mean_branching_factor(self) -> float:
        kids = self.children_by_node
        internal = [len(c) for c in kids if len(c) > 0]
        return sum(internal) / len(internal) if internal else 0.0

    def is_valid_connected_tree(self) -> bool:
        """Verify structural, topological, depth, and ancestor-mask invariants."""
        m = self.num_nodes
        if m == 0:
            return False
        if self.parents[0] != -1 or self.depths[0] != 0 or self.ancestor_masks[0] != 1:
            return False
        for i in range(1, m):
            p = self.parents[i]
            if not (0 <= p < i):
                return False
            if self.depths[i] != self.depths[p] + 1:
                return False
            expected_mask = self.ancestor_masks[p] | (1 << i)
            if self.ancestor_masks[i] != expected_mask:
                return False
            if self.path_log_probs[i] > self.path_log_probs[p] + 1e-6:
                return False
        return True


def build_chain_tree(anchor_token: int, draft_tokens: Sequence[int]) -> DraftTree:
    """Construct a linear chain as a degenerate `DraftTree` for Chain vs Tree comparison."""
    node_tokens = [int(anchor_token)] + [int(t) for t in draft_tokens]
    m = len(node_tokens)
    parents = [-1] + [i - 1 for i in range(1, m)]
    depths = list(range(m))
    ancestor_masks = [(1 << (i + 1)) - 1 for i in range(m)]
    path_log_probs = [0.0] + [-0.01 * i for i in range(1, m)]
    return DraftTree(
        node_tokens=node_tokens,
        parents=parents,
        depths=depths,
        ancestor_masks=ancestor_masks,
        path_log_probs=path_log_probs,
    )


def compute_dflash2_lattice(
    selector: Any,
    hidden: mx.array,
    logits: mx.array,
    anchor_id: int,
    *,
    vocab_ids: mx.array | None = None,
    top_k: int | None = None,
    temperature: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Compute exact DFlash2 top-`S` candidates and `S x S` transition log-probabilities.

    Matches `lfm.metal` (`df2_top` + `df2_lattice`) and Inco AI's DFlash 2 bilinear selector:
        `Score_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`
    followed by `log_softmax` over the `S` candidates at position `t` plus the unary top-`S`
    log-mass correction `cm[t] = log(sum_{j in top_S} p_unary(j))`.

    Args:
        selector: `DFlash2CandidateSelector` (or duck-typed object with `predecessor_codebook`,
            `successor_codebook`, `hidden_projection`, `top_k`).
        hidden: `[1, B_len, H]` or `[B_len, H]` drafter normalized hidden states for positions `1..B_len`.
        logits: `[1, B_len, V_eff]` or `[B_len, V_eff]` drafter unary logits (`V_eff` may be pruned!).
        anchor_id: Global token ID of the verified anchor token at depth 0.
        vocab_ids: Optional `[V_eff]` int32 global token ID table if `logits` comes from a
            `FrequencyPrunedDraftHead`. If provided and `successor_codebook` was NOT sliced,
            global IDs are used for both codebooks; if `successor_codebook` has `V_eff` rows,
            local IDs are used for `successor_codebook` and global IDs for `predecessor_codebook`.
        top_k: Override number of unary candidates per position (defaults to `selector.top_k`).
        temperature: Softmax temperature for transition probabilities (1.0 matches `lfm3-metal`).

    Returns:
        `(global_cand_ids [B_len, S], lattice_log_probs [B_len, S, S])` where:
        - `global_cand_ids[t, c]` is the global target vocab token ID of candidate `c` at depth `t + 1`.
        - `lattice_log_probs[0, 0, c]` is `log P(cand[0, c] | anchor_id)` (rows `1..S-1` unused).
        - `lattice_log_probs[t, pi, c]` (for `t >= 1`) is `log P(cand[t, c] | cand[t-1, pi])`.
    """
    h = hidden[0] if hidden.ndim == 3 else hidden  # [B_len, H]
    lg = logits[0] if logits.ndim == 3 else logits  # [B_len, V_eff]
    b_len, v_eff = int(lg.shape[0]), int(lg.shape[1])
    sk = min(int(top_k or getattr(selector, "top_k", 16)), v_eff)
    inv_t = 1.0 / max(float(temperature), 1e-5)

    # Step 1 (`df2_top`): extract top-S unary candidates sorted descending + top-S probability mass
    lg_f32 = lg.astype(mx.float32)
    lse_all = mx.logsumexp(lg_f32, axis=-1, keepdims=True)  # [B_len, 1]
    if sk >= v_eff:
        local_cand = mx.broadcast_to(mx.arange(v_eff, dtype=mx.int32)[None, :], (b_len, v_eff))
        unary = lg_f32
    else:
        part_idx = mx.argpartition(lg_f32, -sk, axis=-1)[:, -sk:]
        part_vals = mx.take_along_axis(lg_f32, part_idx, axis=-1)
        order = mx.argsort(part_vals, axis=-1)[:, ::-1]
        local_cand = mx.take_along_axis(part_idx, order, axis=-1).astype(mx.int32)
        unary = mx.take_along_axis(part_vals, order, axis=-1)

    lse_top = mx.logsumexp(unary, axis=-1, keepdims=True)  # [B_len, 1]
    cm = mx.minimum(lse_top - lse_all, 0.0)  # [B_len, 1] <= 0 (log mass of top-S subset)

    if vocab_ids is not None:
        global_cand = mx.take(vocab_ids.astype(mx.int32), local_cand, axis=0)
    else:
        global_cand = local_cand

    # Step 2 (`df2_lattice`): bilinear predecessor x successor scoring across all positions in parallel
    if selector is None:
        # Fallback unary-only lattice (independent across positions)
        row_lp = nn.log_softmax(unary * inv_t, axis=-1) + cm  # [B_len, S]
        lattice = mx.broadcast_to(row_lp[:, None, :], (b_len, sk, sk))
        return global_cand, lattice

    h_proj = selector.hidden_projection(h).astype(mx.float32)  # [B_len, R]
    succ_rows = int(selector.successor_codebook.weight.shape[0])
    succ_idx = local_cand if (vocab_ids is not None and succ_rows == v_eff) else global_cand
    succ_emb = selector.successor_codebook(succ_idx).astype(mx.float32)  # [B_len, S, R]
    weighted_succ = h_proj[:, None, :] * succ_emb  # [B_len, S, R]

    # Predecessors for each position t:
    # t == 0 uses anchor_id (broadcast into slot 0); t >= 1 uses global_cand[t - 1, :]
    anchor_row = mx.full((1, sk), int(anchor_id), dtype=mx.int32)
    if b_len > 1:
        pred_ids = mx.concatenate([anchor_row, global_cand[:-1, :]], axis=0)  # [B_len, S]
    else:
        pred_ids = anchor_row
    pred_emb = selector.predecessor_codebook(pred_ids).astype(mx.float32)  # [B_len, S, R]

    # Pairwise scores: [B_len, S_pred, S_succ] = unary[t, None, c] + <pred[t, p], h[t] * succ[t, c]>
    edges = mx.matmul(pred_emb, weighted_succ.transpose(0, 2, 1))  # [B_len, S, S]
    scores = unary[:, None, :] + edges  # [B_len, S, S]
    lattice_lp = nn.log_softmax(scores * inv_t, axis=-1) + cm[:, :, None]  # [B_len, S, S]
    return global_cand, mx.minimum(lattice_lp, 0.0)


def build_dynamic_dflash2_tree(
    anchor_token: int,
    cand_ids: Sequence[Sequence[int]] | mx.array,
    lattice_log_probs: Sequence[Sequence[Sequence[float]]] | mx.array,
    *,
    num_nodes: int = 15,
    deduplicate_siblings: bool = True,
) -> DraftTree:
    """Build the exact dynamic top-K connected DraftTree via best-first path-probability search.

    Exact Python/MLX equivalent of Liquid AI's `df2_tree` kernel:
    - Maintains a max-heap frontier of candidate expansions `(neg_path_log_prob, parent_node, depth_idx, cand_idx)`.
    - Expands the globally highest-scoring leaf next; since every edge has `log_p <= 0`,
      `path_score(child) <= path_score(parent)` so the top-`num_nodes` nodes ALWAYS form a
      connected rooted tree in topological order.
    - Deduplicates sibling tokens under the same parent (keeping highest score) so tree
      verification never wastes two verify rows on the same `(parent, token)` transition.

    Args:
        anchor_token: Token ID of node 0 (verified anchor).
        cand_ids: `[B_len, S]` global token IDs for positions `1..B_len`.
        lattice_log_probs: `[B_len, S, S]` non-positive transition log-probabilities.
        num_nodes: Number of drafted nodes `K` (total tree size `M = K + 1`). Defaults to `15`
            to align `M = 16` exactly with Apple M5's 16-row NAX matrix-unit tile!
    """
    if isinstance(cand_ids, mx.array):
        mx.eval(cand_ids)
        cands = [[int(x) for x in row] for row in cand_ids.tolist()]
    else:
        cands = [[int(x) for x in row] for row in cand_ids]

    if isinstance(lattice_log_probs, mx.array):
        mx.eval(lattice_log_probs)
        lps = [[[float(v) for v in row] for row in mat] for mat in lattice_log_probs.tolist()]
    else:
        lps = [[[float(v) for v in row] for row in mat] for mat in lattice_log_probs]

    b_len = len(cands)
    k_target = max(0, int(num_nodes))
    if b_len == 0 or k_target == 0:
        return DraftTree(
            node_tokens=[int(anchor_token)],
            parents=[-1],
            depths=[0],
            ancestor_masks=[1],
            path_log_probs=[0.0],
        )

    sk = len(cands[0])
    node_tokens: list[int] = [int(anchor_token)]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    ancestor_masks: list[int] = [1]
    path_log_probs: list[float] = [0.0]

    # Max-heap via negated score: (-score, parent_idx, cand_slot, depth_0idx)
    heap: list[tuple[float, int, int, int]] = []
    for c in range(sk):
        lp = min(0.0, float(lps[0][0][c]))
        if math.isfinite(lp):
            heapq.heappush(heap, (-lp, 0, c, 0))

    seen_under_parent: dict[int, set[int]] = {0: set()}

    while heap and len(node_tokens) - 1 < k_target:
        neg_score, parent_idx, c_slot, depth_0idx = heapq.heappop(heap)
        score = -neg_score
        tok = cands[depth_0idx][c_slot]

        if deduplicate_siblings:
            ps = seen_under_parent.setdefault(parent_idx, set())
            if tok in ps:
                continue
            ps.add(tok)

        node_id = len(node_tokens)
        node_depth = depths[parent_idx] + 1
        node_anc = ancestor_masks[parent_idx] | (1 << node_id)

        node_tokens.append(tok)
        parents.append(parent_idx)
        depths.append(node_depth)
        ancestor_masks.append(node_anc)
        path_log_probs.append(score)

        # Push children at next depth if within block horizon
        next_d = depth_0idx + 1
        if next_d < b_len and len(node_tokens) - 1 < k_target:
            row_lps = lps[next_d][c_slot]
            for nc in range(sk):
                edge_lp = min(0.0, float(row_lps[nc]))
                if math.isfinite(edge_lp):
                    child_score = score + edge_lp
                    heapq.heappush(heap, (-child_score, node_id, nc, next_d))

    return DraftTree(
        node_tokens=node_tokens,
        parents=parents,
        depths=depths,
        ancestor_masks=ancestor_masks,
        path_log_probs=path_log_probs,
    )


# ---------------------------------------------------------------------------
# 2. Ancestor-Only Tree Attention Mask & Single-Pass Tree Target Forward
# ---------------------------------------------------------------------------


def build_tree_attention_bool_mask(
    tree: DraftTree,
    prefix_len: int,
    *,
    sliding_window: int | None = None,
) -> mx.array:
    """Build exact boolean ancestor-only attention mask of shape `[1, 1, M, prefix_len + M]`.

    Entry `[0, 0, i, k]` is `True` iff tree node `i` is allowed to attend to KV slot `k`:
    - For past context slots `0 <= k < prefix_len`:
      visible unless `sliding_window` is set and `(prefix_len + depths[i] - k) >= sliding_window`.
    - For tree slots `k = prefix_len + j` (`0 <= j < M`):
      visible iff `j` is an ancestor of `i` (including `j == i`), i.e., `(ancestor_masks[i] >> j) & 1 == 1`
      AND (if `sliding_window` is set) `(depths[i] - depths[j]) < sliding_window`.
    """
    m = tree.num_nodes
    p = max(0, int(prefix_len))
    total_k = p + m
    rows: list[list[bool]] = []
    for i in range(m):
        di = tree.depths[i]
        q_pos = p + di
        anc = tree.ancestor_masks[i]
        row = [False] * total_k
        for k in range(p):
            if sliding_window is None or (q_pos - k) < sliding_window:
                row[k] = True
        for j in range(m):
            if (anc >> j) & 1:
                if sliding_window is None or (di - tree.depths[j]) < sliding_window:
                    row[p + j] = True
        rows.append(row)
    return mx.array(rows, dtype=mx.bool_)[None, None, :, :]


def build_tree_attention_mask(
    tree: DraftTree,
    prefix_len: int,
    *,
    sliding_window: int | None = None,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Build additive attention mask `[1, 1, M, prefix_len + M]` (`0.0` allowed, `-inf` masked)."""
    bool_mask = build_tree_attention_bool_mask(tree, prefix_len, sliding_window=sliding_window)
    zero = mx.array(0.0, dtype=dtype)
    neg_inf = mx.array(-mx.inf, dtype=dtype)
    return mx.where(bool_mask, zero, neg_inf)


def tree_rope_positions(tree: DraftTree, prefix_len: int) -> mx.array:
    """Return true logical RoPE position IDs `[M]` (`prefix_len + depths[i]`) for each tree node."""
    p = int(prefix_len)
    return mx.array([p + d for d in tree.depths], dtype=mx.int32)


def _apply_rope_per_position(rope: Any, x: mx.array, positions: mx.array) -> mx.array:
    """Apply MLX RoPE to `x [B, H, M, D]` using arbitrary non-contiguous `positions [M]`.

    Standard `mlx_lm` RoPE modules accept a scalar `offset`, which assumes contiguous
    positions `[offset, offset+1, ..., offset+M-1]`. In a draft tree, sibling nodes share
    the same logical depth `offset + depth[i]`! Grouping by unique depth executes `rope`
    with exact scalar `offset = prefix_len + d` for each depth level (zero RoPE drift!).
    """
    pos_list = [int(p) for p in positions.tolist()]
    m = len(pos_list)
    if m == 0:
        return x
    # Fast path: contiguous positions (e.g., chain tree!)
    if all(pos_list[i] == pos_list[0] + i for i in range(m)):
        return rope(x, offset=pos_list[0])

    # Apply exact RoPE per node using its exact logical position `pos_list[i]`
    pieces = [rope(x[:, :, i : i + 1, :], offset=pos_list[i]) for i in range(m)]
    return mx.concatenate(pieces, axis=2)


def _forward_attn_with_tree(
    attn: nn.Module,
    x: mx.array,
    mask: mx.array,
    cache: Any,
    positions: mx.array,
) -> mx.array:
    """Run a standard Qwen3 / Llama / FastMuseGlimmer attention block with exact tree RoPE & mask."""
    bsz, m, _ = x.shape

    # Case A: FastMuseGlimmerAttention (fused QKVG + qk_norm_scale + sigmoid gate)
    if hasattr(attn, "_fused_qkvg") and hasattr(attn, "qk_scale_factor"):
        from sg_infer.engine.kernels.metal_ops import fused_qk_norm_scale, fused_sigmoid_mul

        if attn._fused_qkvg:
            qkvg = attn.qkvg_proj(x)
            q_raw, k_raw, v_raw, gate = mx.split(
                qkvg,
                [attn.q_dim, attn.q_dim + attn.kv_dim, attn.q_dim + 2 * attn.kv_dim],
                axis=-1,
            )
        else:
            q_raw = attn.q_proj(x)
            k_raw = attn.k_proj(x)
            v_raw = attn.v_proj(x)
            gate = attn.gate_proj(x)

        q = q_raw.reshape(bsz, m, attn.n_heads, attn.head_dim)
        k = k_raw.reshape(bsz, m, attn.n_kv_heads, attn.head_dim)
        v = v_raw.reshape(bsz, m, attn.n_kv_heads, attn.head_dim)
        q, k = fused_qk_norm_scale(q, k, attn.qk_scale_factor, attn.eps)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        if getattr(attn, "use_rope", False) and hasattr(attn, "rope"):
            q = _apply_rope_per_position(attn.rope, q, positions)
            k = _apply_rope_per_position(attn.rope, k, positions)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, m, -1)
        out = fused_sigmoid_mul(out, gate)
        return attn.o_proj(out)

    # Case B: Standard mlx_lm GQA Attention (Qwen3 / Llama / Mistral / custom test models)
    q = attn.q_proj(x)
    k = attn.k_proj(x)
    v = attn.v_proj(x)
    n_heads = int(getattr(attn, "n_heads", getattr(attn, "num_heads", 1)))
    n_kv_heads = int(getattr(attn, "n_kv_heads", getattr(attn, "num_key_value_heads", n_heads)))
    head_dim = int(getattr(attn, "head_dim", int(q.shape[-1]) // n_heads))

    q = q.reshape(bsz, m, n_heads, head_dim)
    k = k.reshape(bsz, m, n_kv_heads, head_dim)
    v = v.reshape(bsz, m, n_kv_heads, head_dim)

    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)

    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)

    if hasattr(attn, "rope") and attn.rope is not None:
        q = _apply_rope_per_position(attn.rope, q, positions)
        k = _apply_rope_per_position(attn.rope, k, positions)

    if cache is not None:
        k, v = cache.update_and_fetch(k, v)

    scale = float(getattr(attn, "scale", 1.0 / math.sqrt(head_dim)))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(bsz, m, -1)
    return attn.o_proj(out)


def forward_target_tree(
    model: nn.Module,
    tree: DraftTree,
    cache: Any,
    *,
    tap_layer_indices: Sequence[int] | None = None,
) -> tuple[mx.array, list[mx.array] | None]:
    """Verify an entire `DraftTree` in ONE parallel target forward pass with ancestor masking.

    Supports:
    - `FastMuseGlimmerModel` (sliding + global gated attention with `CenteredRMSNorm`)
    - Standard `mlx_lm` causal LMs (`Qwen3`, `Llama`, etc.)
    - Lightweight synthetic test LMs exposing `.model.{embed_tokens, layers, norm}`

    Returns:
        `(logits [1, M, V], taps [list of [1, M, H] or None])`
    """
    inner = getattr(model, "model", model)
    if not (hasattr(inner, "embed_tokens") and hasattr(inner, "layers")):
        raise TypeError(f"Model {type(model).__name__} does not expose standard backbone for tree forward")

    layers = inner.layers
    n_layers = len(layers)
    layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * n_layers
    prefix_len = cache_offset(layer_caches[0]) if layer_caches else 0

    input_ids = mx.array([tree.node_tokens], dtype=mx.int32)
    h = inner.embed_tokens(input_ids)
    if hasattr(inner, "embed_eps"):
        h = mx.fast.rms_norm(h, None, inner.embed_eps)

    positions = tree_rope_positions(tree, prefix_len)
    mask_dtype = h.dtype

    # Build global and (if needed) sliding masks once; align KV length to each cache's actual size
    mask_cache: dict[tuple[int, int | None], mx.array] = {}

    def _get_mask(c_layer: Any, window: int | None) -> mx.array:
        # RotatingKVCache retains at most `max_size` past slots; compute actual pre-update cached len
        cur_cached = 0
        if c_layer is not None:
            if hasattr(c_layer, "size"):
                cur_cached = int(c_layer.size())
            else:
                cur_cached = int(getattr(c_layer, "offset", 0))
            max_sz = getattr(c_layer, "max_size", None)
            if max_sz is not None:
                # After inserting M tokens, RotatingKVCache holds min(cur_cached + M, max_sz)
                # Build mask over exact `cur_cached` past entries + `M` tree entries.
                cur_cached = min(cur_cached, max(0, int(max_sz) - tree.num_nodes))
        key = (cur_cached, window)
        if key not in mask_cache:
            mask_cache[key] = build_tree_attention_mask(
                tree, cur_cached, sliding_window=window, dtype=mask_dtype
            )
        return mask_cache[key]

    want_taps = tap_layer_indices is not None and len(tap_layer_indices) > 0
    ordered_taps = [idx % n_layers for idx in (tap_layer_indices or [])]
    tap_set = set(ordered_taps)
    captured: dict[int, mx.array] = {}

    default_window = getattr(inner, "window", None)
    for idx, (layer, c_layer) in enumerate(zip(layers, layer_caches)):
        attn = layer.self_attn
        is_sliding = bool(getattr(attn, "is_sliding", False))
        win = default_window if is_sliding else getattr(attn, "sliding_window", None)
        mask = _get_mask(c_layer, win)

        if hasattr(layer, "input_w_eff"):
            # FastMuseGlimmerDecoderLayer
            h_norm = mx.fast.rms_norm(h, layer.input_w_eff, layer.rms_norm_eps)
            attn_out = _forward_attn_with_tree(attn, h_norm, mask, c_layer, positions)
            stream = h + mx.fast.rms_norm(attn_out, layer.post_attn_w_eff, layer.post_norm_eps)
            mlp_in = mx.fast.rms_norm(stream, layer.pre_ff_w_eff, layer.rms_norm_eps)
            mlp_out = layer.mlp(mlp_in)
            h = stream + mx.fast.rms_norm(mlp_out, layer.post_ff_w_eff, layer.post_norm_eps)
        else:
            # Standard Pre-LN decoder layer
            r = _forward_attn_with_tree(attn, layer.input_layernorm(h), mask, c_layer, positions)
            h = h + r
            r = layer.mlp(layer.post_attention_layernorm(h))
            h = h + r

        if idx in tap_set:
            captured[idx] = h

    if hasattr(inner, "norm") and inner.norm is not None:
        h = inner.norm(h)

    if hasattr(model, "_project_logits"):
        logits = model._project_logits(h)
    else:
        logits = apply_lm_head(model, h)

    taps = [captured[i] for i in ordered_taps] if want_taps else None
    return logits, taps


# ---------------------------------------------------------------------------
# 3. Lossless Tree Verification (Greedy & SpecInfer Stochastic Rejection)
# ---------------------------------------------------------------------------


@dataclass
class TreeVerificationOutcome:
    """Result of verifying a `DraftTree` against exact target logits."""

    emitted_tokens: list[int]
    accepted_node_indices: list[int]  # Path of tree node indices starting with 0 (anchor)
    num_drafted_nodes: int
    num_accepted_drafts: int
    bonus_token: int
    off_chain: bool
    verify_time_ms: float = 0.0

    @property
    def tokens_per_verify(self) -> int:
        return len(self.emitted_tokens)


def verify_tree_greedy(
    tree: DraftTree,
    target_logits: mx.array,
) -> TreeVerificationOutcome:
    """Lossless greedy verification over a `DraftTree` (bit-exact vs AR greedy).

    `target_logits`: `[1, M, V]` or `[M, V]` target logits for every tree node `0..M-1`.
    """
    lg = target_logits[0] if target_logits.ndim == 3 else target_logits
    preds_arr = mx.argmax(lg, axis=-1)
    mx.eval(preds_arr)
    preds = [int(x) for x in preds_arr.tolist()]

    children = tree.children_by_node
    row = 0
    accepted_nodes = [0]
    emitted: list[int] = []

    while True:
        target_tok = preds[row]
        matched_child = -1
        for child in children[row]:
            if tree.node_tokens[child] == target_tok:
                matched_child = child
                break
        if matched_child < 0:
            bonus = target_tok
            emitted.append(bonus)
            break
        emitted.append(target_tok)
        accepted_nodes.append(matched_child)
        row = matched_child

    num_acc = len(accepted_nodes) - 1
    off_chain = any(accepted_nodes[i] != i for i in range(len(accepted_nodes)))
    return TreeVerificationOutcome(
        emitted_tokens=emitted,
        accepted_node_indices=accepted_nodes,
        num_drafted_nodes=tree.num_draft_nodes,
        num_accepted_drafts=num_acc,
        bonus_token=emitted[-1],
        off_chain=off_chain,
    )


def verify_tree_sampling(
    tree: DraftTree,
    target_logits: mx.array,
    *,
    temp: float = 1.0,
    top_p: float = 1.0,
    rng_uniforms: Sequence[float] | None = None,
) -> TreeVerificationOutcome:
    """Exact lossless tree rejection sampling (SpecInfer / Liquid `lfm3-metal` `spec_sample`).

    At each accepted tree node `row`, let its children propose distinct candidate tokens
    `x_1, ..., x_m` (deterministic point-mass drafts). Testing each child sequentially:
    - Accept `x_r` with probability `p_res(x_r) = p_row(x_r) / (1 - gone)`.
    - If rejected, remove `x_r` from the residual distribution (`gone += p_row(x_r)`).
    - If all children are rejected, sample the bonus token from the exact residual distribution
      `p_row` with all tested children zeroed and renormalized.

    Proof of exact target distribution equivalence:
    - For any proposed child `x_r`, `P(emit x_r) = (1 - sum_{j < r} p(x_j)) * (p(x_r) / (1 - sum_{j < r} p(x_j))) = p(x_r)`.
    - For any unproposed token `y`, `P(all children rejected) = 1 - sum_j p(x_j)`, and
      `P(draw y | all rejected) = p(y) / (1 - sum_j p(x_j))`, so `P(emit y) = p(y)`!
    """
    if temp <= 0.0:
        return verify_tree_greedy(tree, target_logits)

    lg = target_logits[0] if target_logits.ndim == 3 else target_logits  # [M, V]
    probs_all = logits_to_probs(lg, temp=temp, top_p=top_p)  # [M, V] float32
    mx.eval(probs_all)

    children = tree.children_by_node
    u_iter = iter(rng_uniforms) if rng_uniforms is not None else None

    def _next_u() -> float:
        if u_iter is not None:
            try:
                return float(next(u_iter))
            except StopIteration:
                pass
        return float(mx.random.uniform(shape=()).item())

    row = 0
    accepted_nodes = [0]
    emitted: list[int] = []

    while True:
        p_row = probs_all[row]  # [V] float32
        gone = 0.0
        rejected_tokens: set[int] = set()
        next_node = -1

        for child in children[row]:
            tok = tree.node_tokens[child]
            if tok in rejected_tokens:
                continue
            px = float(p_row[tok].item())
            rem = max(0.0, 1.0 - gone)
            if px > 0.0 and rem > 1e-12:
                u = _next_u()
                if u * rem < px:
                    next_node = child
                    break
                rejected_tokens.add(tok)
                gone += px

        if next_node >= 0:
            emitted.append(tree.node_tokens[next_node])
            accepted_nodes.append(next_node)
            row = next_node
            continue

        # Draw bonus token from exact residual distribution (p_row zeroed at rejected_tokens)
        if rejected_tokens:
            v_size = int(p_row.shape[0])
            rej_mask = mx.zeros((v_size,), dtype=mx.bool_)
            idx_arr = mx.array(sorted(rejected_tokens), dtype=mx.int32)
            rej_mask = mx.put_along_axis(
                rej_mask, idx_arr, mx.ones((len(rejected_tokens),), dtype=mx.bool_), axis=0
            )
            res = mx.where(rej_mask, mx.zeros_like(p_row), p_row)
            res_sum = float(mx.sum(res).item())
            if res_sum > 1e-12:
                bonus = sample_from_probs(res / res_sum)
            else:
                bonus = int(mx.argmax(p_row).item())
        else:
            bonus = sample_from_probs(p_row)

        emitted.append(bonus)
        break

    num_acc = len(accepted_nodes) - 1
    off_chain = any(accepted_nodes[i] != i for i in range(len(accepted_nodes)))
    return TreeVerificationOutcome(
        emitted_tokens=emitted,
        accepted_node_indices=accepted_nodes,
        num_drafted_nodes=tree.num_draft_nodes,
        num_accepted_drafts=num_acc,
        bonus_token=emitted[-1],
        off_chain=off_chain,
    )


# ---------------------------------------------------------------------------
# 4. KV-Cache Compaction After Off-Chain Tree Acceptance
# ---------------------------------------------------------------------------


def compact_tree_kv_cache(
    cache: Any,
    tree_size: int,
    accepted_node_indices: Sequence[int],
) -> int:
    """Compact accepted tree path KV slots `[pos0 + p_i]` -> `[pos0 + i]` and trim rejected slots.

    Exact MLX equivalent of `lfm.metal`'s `kv_move` + rollback:
    - Before call: cache holds `pos0` prefix tokens + `tree_size` tree nodes (`offset == pos0 + tree_size`).
    - After call: cache holds `pos0` prefix tokens + `len(accepted_node_indices)` contiguous accepted
      tokens (up to and including the last accepted draft, BEFORE the bonus token!).
    - Returns number of trimmed rejected tree slots (`tree_size - len(accepted_node_indices)`).
    """
    m = int(tree_size)
    kept = len(accepted_node_indices)
    if cache is None or m <= 0:
        return 0

    layers = cache if isinstance(cache, (list, tuple)) else [cache]
    need_move = any(int(accepted_node_indices[i]) != i for i in range(kept))

    for c in layers:
        if c is None:
            continue
        if need_move and hasattr(c, "keys") and hasattr(c, "values") and c.keys is not None:
            cur_end = int(c.offset)
            pos0 = cur_end - m
            if pos0 >= 0 and cur_end <= int(c.keys.shape[2]):
                # Shallower-first copy: since tree is topological (`p_i >= i`), copying in
                # ascending `i` order never overwrites a source slot not yet read!
                src_indices = mx.array([pos0 + int(p) for p in accepted_node_indices], dtype=mx.int32)
                gathered_k = mx.take(c.keys, src_indices, axis=2)
                gathered_v = mx.take(c.values, src_indices, axis=2)
                # Rebuild prefix + compacted accepted slots cleanly
                prefix_k = c.keys[:, :, :pos0, :]
                prefix_v = c.values[:, :, :pos0, :]
                tail_k = c.keys[:, :, pos0 + kept :, :]
                tail_v = c.values[:, :, pos0 + kept :, :]
                c.keys = mx.concatenate([prefix_k, gathered_k, tail_k], axis=2)
                c.values = mx.concatenate([prefix_v, gathered_v, tail_v], axis=2)

    to_trim = max(0, m - kept)
    if to_trim > 0:
        trim_cache(cache, to_trim)
    return to_trim


# ---------------------------------------------------------------------------
# 5. Frequency-Pruned Drafter `lm_head` (Zero Loss on Target Verification!)
# ---------------------------------------------------------------------------


class FrequencyPrunedDraftHead(nn.Module):
    """Frequency-pruned drafter output projection over top-`V_draft` most frequent tokens.

    Inspired directly by Liquid AI's `lfm3-metal` (`48K / 128K` text, `96K / 128K` vision):
    slices the frozen target `lm_head` (whether `nn.Linear`, `nn.QuantizedLinear`,
    `nn.Embedding`, or `nn.QuantizedEmbedding`) to ONLY the `V_draft` selected token rows!

    - Zero requantization: directly slices `.weight`, `.scales`, `.biases` along row axis 0.
    - Exact logit parity: for every `j` in `0..V_draft-1`,
      `pruned_head(h)[..., j] == full_head(h)[..., vocab_ids[j]]` bit-for-bit!
    - 100% lossless target generation: the target model always verifies over the full `V_full`
      vocabulary, so rare tokens outside `V_draft` are never drafted but still emitted whenever
      the target selects them.
    """

    def __init__(
        self,
        full_head: Any,
        vocab_ids: Sequence[int] | mx.array,
        *,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float | None = None,
    ) -> None:
        super().__init__()
        ids_arr = (
            vocab_ids.astype(mx.int32)
            if isinstance(vocab_ids, mx.array)
            else mx.array([int(x) for x in vocab_ids], dtype=mx.int32)
        )
        self.vocab_ids = ids_arr
        self.draft_vocab_size = int(ids_arr.shape[0])
        self.output_multiplier = float(output_multiplier)
        self.final_logit_softcapping = (
            float(final_logit_softcapping) if final_logit_softcapping is not None else None
        )

        # Unwrap bound method (`embed_tokens.as_linear`) -> underlying module
        mod = getattr(full_head, "__self__", full_head)
        if not hasattr(mod, "weight"):
            raise TypeError(f"Unsupported lm_head for frequency pruning: {type(full_head).__name__}")

        self.full_vocab_size = int(mod.weight.shape[0])
        self.is_quantized = hasattr(mod, "bits") and hasattr(mod, "scales")

        if self.is_quantized:
            self.bits = int(mod.bits)
            self.group_size = int(mod.group_size)
            self.mode = str(getattr(mod, "mode", "affine"))
            self.weight = mx.take(mod.weight, ids_arr, axis=0)
            self.scales = mx.take(mod.scales, ids_arr, axis=0)
            self.biases = (
                mx.take(mod.biases, ids_arr, axis=0)
                if (hasattr(mod, "biases") and mod.biases is not None)
                else None
            )
            self.bias = (
                mx.take(mod.bias, ids_arr, axis=0)
                if (hasattr(mod, "bias") and mod.bias is not None)
                else None
            )
            full_bytes = int(mod.weight.nbytes) + int(mod.scales.nbytes) + (
                int(mod.biases.nbytes) if (hasattr(mod, "biases") and mod.biases is not None) else 0
            )
            pruned_bytes = int(self.weight.nbytes) + int(self.scales.nbytes) + (
                int(self.biases.nbytes) if self.biases is not None else 0
            )
        else:
            self.weight = mx.take(mod.weight, ids_arr, axis=0)
            self.bias = (
                mx.take(mod.bias, ids_arr, axis=0)
                if (hasattr(mod, "bias") and mod.bias is not None)
                else None
            )
            full_bytes = int(mod.weight.nbytes)
            pruned_bytes = int(self.weight.nbytes)

        self.full_head_bytes = full_bytes
        self.pruned_head_bytes = pruned_bytes
        self.dram_reduction_ratio = full_bytes / max(pruned_bytes, 1)

    @classmethod
    def from_frequencies(
        cls,
        full_head: Any,
        token_frequencies: Sequence[float] | mx.array,
        draft_vocab_size: int,
        *,
        special_token_ids: Sequence[int] = (),
        output_multiplier: float = 1.0,
        final_logit_softcapping: float | None = None,
    ) -> FrequencyPrunedDraftHead:
        """Select all `special_token_ids` + top remaining tokens by frequency, sorted by ID."""
        freqs = (
            token_frequencies.tolist()
            if isinstance(token_frequencies, mx.array)
            else [float(x) for x in token_frequencies]
        )
        v_full = len(freqs)
        k = max(1, min(int(draft_vocab_size), v_full))
        special_set = {int(t) for t in special_token_ids if 0 <= int(t) < v_full}
        ranked = sorted(range(v_full), key=lambda i: (-freqs[i], i))
        chosen = list(special_set)
        for tid in ranked:
            if len(chosen) >= k:
                break
            if tid not in special_set:
                chosen.append(tid)
        chosen.sort()
        return cls(
            full_head,
            chosen[:k],
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )

    def __call__(self, hidden: mx.array) -> mx.array:
        """Project `hidden [..., H]` -> pruned draft logits `[..., V_draft]`."""
        if self.is_quantized:
            if hidden.dtype != self.scales.dtype:
                hidden = hidden.astype(self.scales.dtype)
            out = mx.quantized_matmul(
                hidden,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        else:
            if hidden.dtype != self.weight.dtype:
                hidden = hidden.astype(self.weight.dtype)
            out = hidden @ self.weight.T

        if self.bias is not None:
            out = out + self.bias
        if self.output_multiplier != 1.0:
            out = out * self.output_multiplier
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0.0:
            cap = self.final_logit_softcapping
            out = mx.tanh(out / cap) * cap
        return out

    def map_to_global_ids(self, local_ids: mx.array) -> mx.array:
        """Map local pruned indices in `[0, V_draft)` back to global vocab IDs."""
        return mx.take(self.vocab_ids, local_ids.astype(mx.int32), axis=0)


# ---------------------------------------------------------------------------
# 6. End-to-End Tree DFlash2 Speculative Runner (For Controlled Benchmarks)
# ---------------------------------------------------------------------------


@dataclass
class TreeDFlash2RunResult:
    """Measured telemetry from a Tree DFlash2 (or Chain DFlash2) generation run."""

    tokens: list[int]
    mode: str
    tree_nodes: int
    draft_vocab_size: int
    prefill_ms: float
    decode_ms: float
    decode_tok_s: float
    cycles: int
    mean_tau: float
    acceptance_rate: float
    off_chain_rate: float
    mean_draft_ms: float
    mean_verify_ms: float
    mean_tree_depth: float
    mean_branching_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "generated_tokens": len(self.tokens),
            "tree_nodes": self.tree_nodes,
            "draft_vocab_size": self.draft_vocab_size,
            "prefill_ms": round(self.prefill_ms, 2),
            "decode_ms": round(self.decode_ms, 2),
            "decode_tok_s": round(self.decode_tok_s, 2),
            "cycles": self.cycles,
            "mean_tau": round(self.mean_tau, 3),
            "acceptance_rate": round(self.acceptance_rate, 4),
            "off_chain_rate": round(self.off_chain_rate, 4),
            "mean_draft_ms": round(self.mean_draft_ms, 3),
            "mean_verify_ms": round(self.mean_verify_ms, 3),
            "mean_tree_depth": round(self.mean_tree_depth, 2),
            "mean_branching_factor": round(self.mean_branching_factor, 2),
        }


def run_tree_dflash2_generate(
    target_model: nn.Module,
    drafter: Any,
    prompt_tokens: Sequence[int],
    *,
    max_tokens: int = 64,
    tree_nodes: int = 15,
    block_size: int = 15,
    mode: str = "tree",
    temp: float = 0.0,
    top_p: float = 1.0,
    pruned_head: FrequencyPrunedDraftHead | None = None,
    eos_token_ids: set[int] | None = None,
    tap_layer_indices: Sequence[int] | None = None,
) -> TreeDFlash2RunResult:
    """Run controlled Tree DFlash2 vs Chain DFlash2 generation on an MLX target + DFlash2 drafter.

    Args:
        mode: `"tree"` (dynamic connected top-K tree + ancestor mask) or `"chain"` (single path).
        pruned_head: Optional `FrequencyPrunedDraftHead` replacing full `lm_head` during drafting.
    """
    from sg_infer.engine.speculative.verifier import forward_target, make_cache_for_model

    eos_set = eos_token_ids or set()
    prompt = [int(t) for t in prompt_tokens]
    cache = make_cache_for_model(target_model)
    dflash_cache = drafter.make_cache() if hasattr(drafter, "make_cache") else None

    if tap_layer_indices is None:
        cfg_obj = getattr(drafter, "cfg", None)
        explicit_taps = getattr(cfg_obj, "target_layer_ids", None)
        if explicit_taps:
            taps_idx = (
                [int(i) - 1 for i in explicit_taps]
                if (getattr(cfg_obj, "is_dflash2", False) and min(explicit_taps) >= 1)
                else [int(i) for i in explicit_taps]
            )
        else:
            taps_idx = [0]
    else:
        taps_idx = [int(i) for i in tap_layer_indices]

    # 1. Prefill target and capture initial taps
    t0 = time.perf_counter()
    p_logits, _, p_taps = forward_target(
        target_model,
        mx.array([prompt], dtype=mx.int32),
        cache=cache,
        tap_layer_indices=taps_idx,
    )
    first_tok_arr = (
        mx.argmax(p_logits[0, -1, :]).astype(mx.int32)
        if temp <= 0.0
        else mx.array(sample_from_probs(logits_to_probs(p_logits[0, -1, :], temp=temp, top_p=top_p)), dtype=mx.int32)
    )
    mx.eval(first_tok_arr, *(p_taps or []))
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    pending = int(first_tok_arr.item())
    generated = [pending]
    pending_taps = p_taps

    v_full = int(p_logits.shape[-1])
    eff_vocab = pruned_head.draft_vocab_size if pruned_head is not None else v_full
    eff_mask = int(getattr(drafter, "mask_token_id", 0))
    if eff_mask >= v_full:
        eff_mask = v_full - 1

    cycles = 0
    total_accepted_drafts = 0
    total_drafted_nodes = 0
    off_chain_cycles = 0
    draft_times: list[float] = []
    verify_times: list[float] = []
    depths_acc: list[int] = []
    branch_acc: list[float] = []

    t_dec0 = time.perf_counter()
    while len(generated) < max_tokens and pending not in eos_set:
        remaining = max_tokens - len(generated)
        k_nodes = min(int(tree_nodes), max(1, remaining - 1))
        b_len = min(int(block_size), k_nodes if mode == "chain" else int(block_size))

        # Step A: Single parallel DFlash2 draft pass + dynamic tree (or chain) construction
        td0 = time.perf_counter()
        inputs = mx.array([[pending] + [eff_mask] * b_len], dtype=mx.int32)
        hidden = drafter.forward_hidden(
            inputs,
            pending_taps,
            cache=dflash_cache,
            logits_start=1,
        )  # [1, b_len, H]
        if pruned_head is not None:
            d_logits = pruned_head(hidden)
            v_ids = pruned_head.vocab_ids
        else:
            d_logits = drafter.compute_logits(hidden)
            v_ids = None

        selector = getattr(drafter, "candidate_selector", None)
        if mode == "tree":
            cand_ids, lattice_lp = compute_dflash2_lattice(
                selector,
                hidden,
                d_logits,
                pending,
                vocab_ids=v_ids,
                temperature=1.0,
            )
            tree = build_dynamic_dflash2_tree(
                pending,
                cand_ids,
                lattice_lp,
                num_nodes=k_nodes,
            )
        else:
            if selector is not None:
                # Chain path via bilinear selector
                cand_ids, lattice_lp = compute_dflash2_lattice(
                    selector,
                    hidden,
                    d_logits,
                    pending,
                    vocab_ids=v_ids,
                    temperature=1.0,
                )
                mx.eval(cand_ids, lattice_lp)
                c_list = cand_ids.tolist()
                lp_list = lattice_lp.tolist()
                chain_toks: list[int] = []
                prev_slot = 0
                for pos in range(min(k_nodes, b_len)):
                    row_lp = lp_list[pos][prev_slot]
                    best_c = max(range(len(row_lp)), key=lambda idx: row_lp[idx])
                    chain_toks.append(int(c_list[pos][best_c]))
                    prev_slot = best_c
            else:
                local_toks = mx.argmax(d_logits[0], axis=-1).astype(mx.int32)
                if v_ids is not None:
                    local_toks = mx.take(v_ids, local_toks, axis=0)
                mx.eval(local_toks)
                chain_toks = [int(t) for t in local_toks.tolist()[:k_nodes]]
            tree = build_chain_tree(pending, chain_toks)

        draft_times.append((time.perf_counter() - td0) * 1000.0)
        depths_acc.append(tree.max_depth)
        branch_acc.append(tree.mean_branching_factor)

        # Step B: Single parallel target verification with ancestor-only mask
        tv0 = time.perf_counter()
        v_logits, v_taps = forward_target_tree(
            target_model,
            tree,
            cache=cache,
            tap_layer_indices=taps_idx,
        )
        outcome = (
            verify_tree_greedy(tree, v_logits)
            if temp <= 0.0
            else verify_tree_sampling(tree, v_logits, temp=temp, top_p=top_p)
        )
        compact_tree_kv_cache(cache, tree.num_nodes, outcome.accepted_node_indices)

        # Compact accepted taps along accepted tree path for next DFlash2 context step
        if v_taps is not None:
            idx_arr = mx.array(outcome.accepted_node_indices, dtype=mx.int32)
            pending_taps = [mx.take(t, idx_arr, axis=1) for t in v_taps]
            mx.eval(*pending_taps)

        verify_times.append((time.perf_counter() - tv0) * 1000.0)

        cycles += 1
        total_accepted_drafts += outcome.num_accepted_drafts
        total_drafted_nodes += outcome.num_drafted_nodes
        if outcome.off_chain:
            off_chain_cycles += 1

        # Append emitted tokens respecting max_tokens & EOS
        for tok in outcome.emitted_tokens:
            if len(generated) >= max_tokens:
                break
            generated.append(tok)
            if tok in eos_set:
                pending = tok
                break
        else:
            pending = outcome.bonus_token

    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    decode_toks = max(0, len(generated) - 1)
    decode_tok_s = (decode_toks / (decode_ms / 1000.0)) if decode_ms > 1e-6 else 0.0
    mean_tau = (decode_toks / cycles) if cycles > 0 else 1.0
    acc_rate = (total_accepted_drafts / total_drafted_nodes) if total_drafted_nodes > 0 else 0.0

    return TreeDFlash2RunResult(
        tokens=generated,
        mode=mode,
        tree_nodes=int(tree_nodes),
        draft_vocab_size=eff_vocab,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        decode_tok_s=decode_tok_s,
        cycles=cycles,
        mean_tau=mean_tau,
        acceptance_rate=acc_rate,
        off_chain_rate=(off_chain_cycles / cycles) if cycles > 0 else 0.0,
        mean_draft_ms=sum(draft_times) / len(draft_times) if draft_times else 0.0,
        mean_verify_ms=sum(verify_times) / len(verify_times) if verify_times else 0.0,
        mean_tree_depth=sum(depths_acc) / len(depths_acc) if depths_acc else 0.0,
        mean_branching_factor=sum(branch_acc) / len(branch_acc) if branch_acc else 0.0,
    )


__all__ = [
    "DraftTree",
    "FrequencyPrunedDraftHead",
    "TreeDFlash2RunResult",
    "TreeVerificationOutcome",
    "build_chain_tree",
    "build_dynamic_dflash2_tree",
    "build_tree_attention_bool_mask",
    "build_tree_attention_mask",
    "compact_tree_kv_cache",
    "compute_dflash2_lattice",
    "forward_target_tree",
    "run_tree_dflash2_generate",
    "tree_rope_positions",
    "verify_tree_greedy",
    "verify_tree_sampling",
]
