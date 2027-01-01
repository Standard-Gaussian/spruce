"""Comprehensive unit tests for the <= 7.5 MiB GPU-L2 On-Chip `L2MicroDrafter`.

Covers:
1. Strict `<= 7.5 MiB` GPU-L2 active weight footprint invariant (analytical & actual Q4 bytes).
2. Numerical parity of Q4 L2 Metal kernels (`l2_micro_gemv.py`) vs Stock MLX Q4 and FP16.
3. Causal cross-slot mixing prefix invariance across dynamic `k_budget` values.
4. `train_l2_micro_drafter` on-device self-distillation (loss reduction + acceptance jump on
   both FP16 and Q4-quantized target LMs, zero external teacher).
5. `.sgbundle-v1` `B9` save/load roundtrip (`save_l2_drafter` / `load_l2_drafter`) with
   Primitive 2.1 FP16 lock (zero `bfloat16` tensors) and bit-exact logit parity.
6. End-to-end `SpeculativeOrchestrator` 100% bit-exact greedy parity (`0` token mismatches vs AR)
   for standalone `L2MicroDrafter`, `Suffix + L2MicroDrafter` cascade, stochastic Leviathan
   rejection sampling, grammar masking, and tree candidate generation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from sg_infer.engine.speculative.l2_micro_drafter import (
    MAX_L2_DRAFTER_MIB,
    L2DistillConfig,
    L2MicroDrafter,
    L2MicroDrafterConfig,
    build_l2_shortlist,
    evaluate_drafter_acceptance,
    load_l2_drafter,
    save_l2_drafter,
    train_l2_micro_drafter,
)
from sg_infer.engine.speculative.orchestrator import (
    SpeculativeOrchestrator,
    autoregressive_generate,
)
from sg_infer.engine.speculative.suffix_drafter import SuffixPromptDrafter
from sg_infer.engine.speculative.verifier import RidgeAdaptiveController

# ---------------------------------------------------------------------------
# Lightweight Pure-MLX Causal LM Fixture (Zero External Weights Needed)
# ---------------------------------------------------------------------------


class _SimpleRollbackCache:
    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.offset == 0:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys[:, :, : self.offset, :], keys], axis=2)
            self.values = mx.concatenate([self.values[:, :, : self.offset, :], values], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        self.offset -= n
        return n

    def size(self) -> int:
        return self.offset


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        bsz, seq_len, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = int(cache.offset) if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        eff_mask = mask
        if seq_len > 1 and offset > 0:
            tot = offset + seq_len
            r = mx.arange(seq_len)[:, None] + offset
            c = mx.arange(tot)[None, :]
            eff_mask = mx.where(c <= r, mx.array(0.0, dtype=q.dtype), mx.array(-mx.inf, dtype=q.dtype))
        elif seq_len > 1 and eff_mask is None:
            eff_mask = "causal"

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        return x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = [_TinyBlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(d_model)

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * len(self.layers)
        mask = "causal" if h.shape[1] > 1 else None
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, mask=mask, cache=c)
        return self.norm(h)


@dataclass
class _TinyArgs:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    tie_word_embeddings: bool = True


class TinyTargetLM(nn.Module):
    """Deterministic miniature causal LM exposing hidden states & trimmable KV cache."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        num_layers: int = 3,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_ff: int = 256,
        tie_word_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.args = _TinyArgs(vocab_size, d_model, num_layers, tie_word_embeddings)
        self.model = _TinyBackbone(vocab_size, d_model, num_layers, n_heads, n_kv_heads, d_ff)
        self.lm_head = None if tie_word_embeddings else nn.Linear(d_model, vocab_size, bias=False)

    def make_cache(self) -> list[_SimpleRollbackCache]:
        return [_SimpleRollbackCache() for _ in range(len(self.model.layers))]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.model(inputs, cache=cache)
        if self.lm_head is not None:
            return self.lm_head(h)
        emb = self.model.embed_tokens
        if hasattr(emb, "as_linear"):
            return emb.as_linear(h)
        return h @ emb.weight.T


def _make_structured_sequences(vocab_size: int = 256, n_seqs: int = 24, seq_len: int = 96) -> list[list[int]]:
    """Generate deterministic structured motif sequences so a synthetic LM has learnable patterns."""
    motifs = [
        [10, 11, 12, 13, 14, 15, 16, 17],
        [20, 21, 22, 23, 24, 25, 26, 27],
        [30, 31, 32, 33, 34, 35, 36, 37],
        [40, 41, 42, 43, 44, 45, 46, 47],
        [50, 51, 52, 53, 54, 55, 56, 57],
    ]
    seqs: list[list[int]] = []
    for i in range(n_seqs):
        seq: list[int] = []
        idx = i
        while len(seq) < seq_len:
            m = motifs[idx % len(motifs)]
            seq.extend([t % vocab_size for t in m])
            seq.append((60 + (idx % 12)) % vocab_size)
            idx += 1
        seqs.append(seq[:seq_len])
    return seqs


# ---------------------------------------------------------------------------
# 1. Strict On-Chip GPU-L2 `<= 7.5 MiB` Footprint Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("d_target", "vocab_size", "shortlist_size"),
    [
        (2048, 151936, 8192),   # Qwen3-1.7B
        (2560, 151936, 8192),   # Qwen3-4B
        (2560, 151936, 16384),  # Qwen3-4B with 16K shortlist
        (4096, 151936, 8192),   # 8B-14B dense target
        (6656, 202048, 8192),   # 30B flagship target
    ],
)
def test_l2_footprint_strictly_under_7_5_mib(
    d_target: int,
    vocab_size: int,
    shortlist_size: int,
) -> None:
    """Every auto-selected Q4 L2MicroDrafter fits strictly within Apple M5 Pro's <= 7.5 MiB budget."""
    cfg = L2MicroDrafterConfig.for_target(
        d_target=d_target,
        vocab_size=vocab_size,
        num_slots=6,
        shortlist_size=shortlist_size,
        group_size=64,
        max_l2_mib=MAX_L2_DRAFTER_MIB,
    )
    est_mib = cfg.estimate_q4_mib()
    assert est_mib <= MAX_L2_DRAFTER_MIB, f"Estimated {est_mib:.3f} MiB > {MAX_L2_DRAFTER_MIB} MiB"

    sl_ids = mx.arange(cfg.shortlist_size, dtype=mx.int32)
    drafter = L2MicroDrafter(cfg, sl_ids)
    breakdown = drafter.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)

    actual_mib = drafter.active_weight_mib
    assert breakdown["fits_l2_budget"] is True
    assert actual_mib <= MAX_L2_DRAFTER_MIB
    assert abs(actual_mib - est_mib) < 0.02, (
        f"Analytical estimate ({est_mib:.4f} MiB) diverged from actual Q4 bytes ({actual_mib:.4f} MiB)"
    )


def test_l2_budget_assertion_rejects_oversized_drafter() -> None:
    """Explicitly oversized configuration must raise ValueError under `assert_l2_budget`."""
    cfg = L2MicroDrafterConfig(
        d_target=2560,
        vocab_size=151936,
        d_draft=512,
        d_ff=2048,
        n_layers=4,
        n_heads=8,
        n_kv_heads=2,
        num_slots=6,
        shortlist_size=16384,
        max_l2_mib=7.5,
    )
    assert cfg.estimate_q4_mib() > 7.5
    drafter = L2MicroDrafter(cfg, mx.arange(16384, dtype=mx.int32))
    with pytest.raises(ValueError, match="exceeds strict GPU-L2 budget"):
        drafter.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)


def test_forbid_bfloat16_config_primitive_2_1() -> None:
    """Config rejects bfloat16 under .sgbundle-v1 Primitive 2.1 FP16 hard precision lock."""
    with pytest.raises(ValueError, match="bfloat16"):
        L2MicroDrafterConfig(d_target=256, vocab_size=512, d_draft=128, d_ff=256, n_heads=4, n_kv_heads=2, dtype="bfloat16")


# ---------------------------------------------------------------------------
# 2. Q4 L2 Metal Kernel Numerical Parity vs Stock MLX Q4 & FP16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_draft", [256, 384, 512])
@pytest.mark.parametrize("num_slots", [1, 4, 6, 8])
@pytest.mark.parametrize("group_size", [64, 128])
def test_q4_l2_metal_vs_stock_mlx_and_fp16_parity(
    d_draft: int,
    num_slots: int,
    group_size: int,
) -> None:
    """Verify Q4 L2 Metal kernel path matches Stock MLX Q4 (< 5e-3) and tracks FP16 closely."""
    mx.random.seed(123)
    d_target = 256
    v_short = 512
    n_heads = d_draft // 64
    cfg = L2MicroDrafterConfig(
        d_target=d_target,
        vocab_size=2048,
        d_draft=d_draft,
        d_ff=512,
        n_layers=2,
        n_heads=n_heads,
        n_kv_heads=2 if n_heads % 2 == 0 else 1,
        num_slots=num_slots,
        shortlist_size=v_short,
        group_size=group_size,
        bits=4,
    )
    drafter = L2MicroDrafter(cfg, mx.arange(v_short, dtype=mx.int32))
    mx.eval(drafter.parameters())

    h_in = mx.random.normal((1, 1, d_target), dtype=mx.float16) * 0.5
    e_in = mx.random.normal((1, 1, d_target), dtype=mx.float16) * 0.5
    mx.eval(h_in, e_in)

    # Reference FP16 logits before quantization
    fp_logits = drafter.forward_logits(h_in.astype(mx.float32), e_in.astype(mx.float32), num_slots=num_slots)
    mx.eval(fp_logits)

    # Quantize to Q4
    drafter.quantize_to_l2_q4(group_size=group_size, bits=4, verify_budget=True)

    # Compare Custom L2 Metal kernel path vs Stock MLX mx.quantized_matmul on exact same Q4 weights
    l2_logits = drafter.forward_logits(h_in, e_in, num_slots=num_slots, use_l2_metal=True, use_compiled=False)
    mlx_logits = drafter.forward_logits(h_in, e_in, num_slots=num_slots, use_l2_metal=False, use_compiled=False)
    mx.eval(l2_logits, mlx_logits)

    assert l2_logits.shape == (1, num_slots, v_short)
    max_diff_q4 = float(mx.max(mx.abs(l2_logits.astype(mx.float32) - mlx_logits.astype(mx.float32))).item())
    assert max_diff_q4 < 5e-3, f"L2 Metal vs Stock MLX Q4 diverged: max_abs_diff={max_diff_q4}"

    # Verify Q4 L2 logits track FP16 reference with high cosine similarity
    a = l2_logits.astype(mx.float32).reshape(-1)
    b = fp_logits.astype(mx.float32).reshape(-1)
    cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-8)).item())
    assert cos > 0.95, f"Q4 L2 vs FP16 cosine similarity too low: {cos:.4f}"


def test_causal_slot_mixing_k_budget_invariance() -> None:
    """Under causal slot mixing, slots 0..k-1 are invariant to the requested `num_slots`."""
    mx.random.seed(7)
    cfg = L2MicroDrafterConfig(
        d_target=256,
        vocab_size=1024,
        d_draft=256,
        d_ff=512,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        num_slots=6,
        shortlist_size=256,
        causal_slot_mixing=True,
    )
    drafter = L2MicroDrafter(cfg, mx.arange(256, dtype=mx.int32))
    drafter.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)

    h_in = mx.random.normal((1, 1, 256), dtype=mx.float16)
    e_in = mx.random.normal((1, 1, 256), dtype=mx.float16)
    lg_full = drafter.forward_logits(h_in, e_in, num_slots=6, use_l2_metal=True, use_compiled=False)
    lg_sub = drafter.forward_logits(h_in, e_in, num_slots=3, use_l2_metal=True, use_compiled=False)
    mx.eval(lg_full, lg_sub)

    diff = float(mx.max(mx.abs(lg_full[:, :3, :].astype(mx.float32) - lg_sub.astype(mx.float32))).item())
    assert diff < 3e-3, f"Causal prefix invariance violated: max_abs_diff={diff}"


# ---------------------------------------------------------------------------
# 3. `train_l2_micro_drafter` Self-Distillation Loss & Acceptance Jump
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize_target", [False, True])
def test_train_l2_micro_drafter_loss_and_accuracy_jump(quantize_target: bool) -> None:
    """Self-distillation drastically reduces loss and boosts per-position acceptance on FP16 & Q4 targets."""
    mx.random.seed(42)
    target = TinyTargetLM(vocab_size=256, d_model=128, num_layers=3, n_heads=4, n_kv_heads=2, d_ff=256)
    target.set_dtype(mx.float16)
    if quantize_target:
        nn.quantize(target, group_size=64, bits=4)
    mx.eval(target.parameters())

    seqs = _make_structured_sequences(vocab_size=256, n_seqs=20, seq_len=80)
    train_seqs = seqs[:16]
    eval_seqs = seqs[16:]

    # Untrained Q4 baseline
    sl_ids = build_l2_shortlist(train_seqs, vocab_size=256, shortlist_size=128)
    base_cfg = L2MicroDrafterConfig(
        d_target=128,
        vocab_size=256,
        d_draft=128,
        d_ff=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        num_slots=4,
        shortlist_size=128,
        group_size=64,
    )
    mx.random.seed(11)
    untrained = L2MicroDrafter(base_cfg, sl_ids, target_model=target)
    untrained.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)
    eval_untrained = evaluate_drafter_acceptance(target, untrained, eval_seqs, max_positions=512)

    # Train via turnkey self-distillation
    dcfg = L2DistillConfig(
        d_draft=128,
        d_ff=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        num_slots=4,
        shortlist_size=128,
        top_k_logits=16,
        chunk_len=80,
        steps=100,
        batch_size=64,
        lr=3e-3,
        quantize_after_train=True,
        group_size=64,
        max_l2_mib=MAX_L2_DRAFTER_MIB,
        seed=42,
    )
    trained, metrics = train_l2_micro_drafter(target, train_seqs, distill_cfg=dcfg, shortlist_ids=sl_ids)

    assert trained.is_quantized is True
    assert trained.active_weight_mib <= MAX_L2_DRAFTER_MIB
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.65, (
        f"Expected strong loss reduction, got initial={metrics['initial_loss']} final={metrics['final_loss']}"
    )

    eval_trained = evaluate_drafter_acceptance(target, trained, eval_seqs, max_positions=512)
    assert eval_trained["alpha_per_position"][0] > eval_untrained["alpha_per_position"][0] + 0.25, (
        f"Expected large slot-0 accuracy jump: untrained={eval_untrained} vs trained={eval_trained}"
    )
    assert eval_trained["mean_accepted_tokens_tau"] > eval_untrained["mean_accepted_tokens_tau"] + 0.4


# ---------------------------------------------------------------------------
# 4. `.sgbundle-v1` B9 Save / Load Roundtrip & Primitive 2.1 FP16 Lock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize", [True, False])
def test_save_and_load_l2_drafter_roundtrip(tmp_path: Path, quantize: bool) -> None:
    """Save/load roundtrip preserves exact logits, shortlist mapping, and Primitive 2.1 FP16 lock."""
    mx.random.seed(99)
    target = TinyTargetLM(vocab_size=256, d_model=128, num_layers=2, n_heads=4, n_kv_heads=2, d_ff=256)
    target.set_dtype(mx.float16)
    mx.eval(target.parameters())

    sl_ids = list(range(128))
    cfg = L2MicroDrafterConfig(
        d_target=128,
        vocab_size=256,
        d_draft=128,
        d_ff=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        num_slots=4,
        shortlist_size=128,
        group_size=64,
    )
    drafter = L2MicroDrafter(cfg, sl_ids, target_model=target)
    if quantize:
        drafter.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)
    mx.eval(drafter.parameters())

    h_in = mx.random.normal((1, 1, 128), dtype=mx.float16)
    prop_before, lg_before = drafter.propose_with_logits(h_in, last_token=5, max_draft=4, temp=0.0)
    mx.eval(lg_before)

    ckpt_path = tmp_path / "b9_l2_drafter.safetensors"
    st_path, json_path = save_l2_drafter(drafter, ckpt_path, extra_metadata={"source": "unit_test"})
    assert st_path.is_file() and json_path.is_file()

    # Verify .sgbundle-v1 B9 metadata & zero bfloat16 tensors on disk
    raw_tensors = mx.load(str(st_path))
    assert isinstance(raw_tensors, dict)
    for name, arr in raw_tensors.items():
        assert arr.dtype != mx.bfloat16, f"Forbidden bfloat16 tensor {name!r} saved to B9 checkpoint!"

    manifest_json = json.loads(json_path.read_text())
    assert manifest_json["sgbundle_b9_slot"]["verify_dtype"] == "float16"
    assert manifest_json["sgbundle_b9_slot"]["forbid_bf16_verify"] is True
    assert manifest_json["quantized"] is quantize

    # Load back and verify bit-exact weight parity & deterministic logit parity
    reloaded = load_l2_drafter(st_path, target_model=target)
    assert reloaded.is_quantized is quantize
    assert reloaded.active_weight_bytes == drafter.active_weight_bytes
    assert reloaded.shortlist_to_target.tolist() == drafter.shortlist_to_target.tolist()

    orig_params = dict(mx.utils.tree_flatten(drafter.parameters())) if hasattr(mx, "utils") else dict(nn.utils.tree_flatten(drafter.parameters()))
    reloaded_params = dict(mx.utils.tree_flatten(reloaded.parameters())) if hasattr(mx, "utils") else dict(nn.utils.tree_flatten(reloaded.parameters()))
    assert orig_params.keys() == reloaded_params.keys()
    for pname in orig_params:
        assert bool(mx.array_equal(orig_params[pname], reloaded_params[pname]).item()), (
            f"Weight tensor {pname!r} changed across save/load roundtrip!"
        )

    # Deterministic non-atomic path must be bit-exact (0.0 diff); atomic single-dispatch L2 within 1 ULP
    _, lg_det_before = drafter.propose_with_logits(h_in, last_token=5, max_draft=4, temp=0.0, use_l2_metal=False)
    _, lg_det_after = reloaded.propose_with_logits(h_in, last_token=5, max_draft=4, temp=0.0, use_l2_metal=False)
    prop_after, lg_after = reloaded.propose_with_logits(h_in, last_token=5, max_draft=4, temp=0.0)
    mx.eval(lg_det_before, lg_det_after, lg_after)
    assert prop_after.tokens == prop_before.tokens
    det_diff = float(mx.max(mx.abs(lg_det_after.astype(mx.float32) - lg_det_before.astype(mx.float32))).item())
    assert det_diff == 0.0, f"Deterministic reloaded logits differ: max_diff={det_diff}"
    l2_diff = float(mx.max(mx.abs(lg_after.astype(mx.float32) - lg_before.astype(mx.float32))).item())
    assert l2_diff < 5e-3, f"L2 reloaded logits diverged beyond atomic FP16 ULP: l2_diff={l2_diff}"


def test_load_l2_drafter_rejects_bfloat16_primitive_2_1(tmp_path: Path) -> None:
    """`load_l2_drafter` must refuse checkpoints containing forbidden `bfloat16` tensors."""
    bad_path = tmp_path / "bad_bf16.safetensors"
    mx.save_safetensors(
        str(bad_path),
        {"h_norm_w": mx.ones((64,), dtype=mx.bfloat16), "shortlist_to_target": mx.arange(64, dtype=mx.int32)},
        metadata={"l2_micro_drafter_config": json.dumps(L2MicroDrafterConfig(d_target=64, vocab_size=128, d_draft=64, d_ff=128, n_heads=1, n_kv_heads=1, shortlist_size=64).to_dict())},
    )
    with pytest.raises(ValueError, match="bfloat16"):
        load_l2_drafter(bad_path)


# ---------------------------------------------------------------------------
# 5. End-to-End `SpeculativeOrchestrator` 100% Bit-Exact Greedy Parity & Modes
# ---------------------------------------------------------------------------


def test_speculative_orchestrator_bit_exact_greedy_parity_and_cascade() -> None:
    """`SpeculativeOrchestrator` with `L2MicroDrafter` (solo + Suffix cascade) produces 0 token mismatches vs AR."""
    mx.random.seed(2025)
    target = TinyTargetLM(vocab_size=256, d_model=128, num_layers=3, n_heads=4, n_kv_heads=2, d_ff=256)
    target.set_dtype(mx.float16)
    mx.eval(target.parameters())

    seqs = _make_structured_sequences(vocab_size=256, n_seqs=18, seq_len=80)
    dcfg = L2DistillConfig(
        d_draft=128,
        d_ff=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        num_slots=4,
        shortlist_size=128,
        top_k_logits=16,
        chunk_len=80,
        steps=80,
        batch_size=64,
        lr=3e-3,
        quantize_after_train=True,
        group_size=64,
    )
    drafter, _ = train_l2_micro_drafter(target, seqs[:14], distill_cfg=dcfg)
    drafter.compile_inference([1, 2, 3, 4])

    prompts = [seqs[14][:24], seqs[15][:28], seqs[16][:20]]
    for prompt in prompts:
        res_ar = autoregressive_generate(target, prompt, max_tokens=48, temp=0.0, eos_token_ids={0})

        # 1. Standalone AR + L2MicroDrafter
        ctrl_l2 = RidgeAdaptiveController(max_k=4, parallel_draft=True, initial_k=4, speedup_margin=0.0)
        orch_l2 = SpeculativeOrchestrator(
            target,
            neural_drafter=drafter,
            controller=ctrl_l2,
            max_k=4,
            eos_token_ids={0},
            exact_greedy_guard=True,
        )
        res_l2 = orch_l2.generate(prompt, max_tokens=48, temp=0.0)

        assert res_l2.tokens == res_ar.tokens, (
            f"Bit-exact greedy mismatch (solo L2): AR={res_ar.tokens[:16]} vs L2={res_l2.tokens[:16]}"
        )
        assert res_l2.tier_counts.get("l2_micro", 0) > 0
        assert res_l2.telemetry.mean_accepted_length >= 1.0

        # 2. SuffixPromptDrafter + L2MicroDrafter Cascade
        ctrl_cas = RidgeAdaptiveController(max_k=6, parallel_draft=True, initial_k=4, speedup_margin=0.0)
        orch_cas = SpeculativeOrchestrator(
            target,
            suffix_drafter=SuffixPromptDrafter(),
            neural_drafter=drafter,
            controller=ctrl_cas,
            max_k=6,
            eos_token_ids={0},
            exact_greedy_guard=True,
        )
        res_cas = orch_cas.generate(prompt, max_tokens=48, temp=0.0)

        assert res_cas.tokens == res_ar.tokens, (
            f"Bit-exact greedy mismatch (Suffix+L2 cascade): AR={res_ar.tokens[:16]} vs Cas={res_cas.tokens[:16]}"
        )


def test_stochastic_proposal_tree_candidates_and_grammar_mask() -> None:
    """Verify stochastic full-vocab Leviathan probs, tree candidate extraction, and grammar masking."""
    mx.random.seed(17)
    target = TinyTargetLM(vocab_size=256, d_model=128, num_layers=2, n_heads=4, n_kv_heads=2, d_ff=256)
    target.set_dtype(mx.float16)
    mx.eval(target.parameters())

    sl_ids = list(range(128))
    cfg = L2MicroDrafterConfig(
        d_target=128,
        vocab_size=256,
        d_draft=128,
        d_ff=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        num_slots=4,
        shortlist_size=128,
        group_size=64,
    )
    drafter = L2MicroDrafter(cfg, sl_ids, target_model=target)
    drafter.quantize_to_l2_q4(group_size=64, bits=4, verify_budget=True)

    h_in = mx.random.normal((1, 1, 128), dtype=mx.float16)

    # 1. Stochastic proposal -> exact full-vocab [K, V] normalized probability rows
    prop_st = drafter.propose(h_in, last_token=7, max_draft=4, temp=0.8, top_p=0.9)
    assert len(prop_st.tokens) == 4
    assert prop_st.draft_probs is not None
    assert prop_st.draft_probs.shape == (4, 256)
    row_sums = mx.sum(prop_st.draft_probs, axis=-1).tolist()
    for rs in row_sums:
        assert abs(rs - 1.0) < 1e-4

    # Verify end-to-end stochastic run through SpeculativeOrchestrator
    orch = SpeculativeOrchestrator(target, neural_drafter=drafter, max_k=4)
    res_st = orch.generate([5, 6, 7, 8, 9, 10], max_tokens=20, temp=0.8, top_p=0.9)
    assert len(res_st.tokens) == 20

    # 2. Tree candidates -> valid target IDs & non-increasing log-probs per position
    cand_ids, cand_lp = drafter.propose_tree_candidates(h_in, last_token=7, max_draft=4, top_k=5)
    assert cand_ids.shape == (4, 5)
    assert cand_lp.shape == (4, 5)
    lp_rows = cand_lp.tolist()
    for row in lp_rows:
        assert all(row[i] >= row[i + 1] - 1e-5 for i in range(len(row) - 1))

    # 3. Grammar mask restricting slot 0 strictly to shortlist token ID 42
    def _only_42(pos_i: int, shortlist_ids: mx.array) -> mx.array | None:
        if pos_i != 0:
            return None
        return shortlist_ids == 42

    prop_g = drafter.propose(h_in, last_token=7, max_draft=4, temp=0.0, grammar_mask_fn=_only_42)
    assert prop_g.tokens[0] == 42
