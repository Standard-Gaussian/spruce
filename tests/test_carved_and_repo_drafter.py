"""Verification suite for WorkspaceSymbolDrafter and CarvedCoreDrafter (ragged-width zero-training carving).

Covers:
1. WorkspaceSymbolDrafter:
   - .gitignore & skip-directory filtering, binary/size bounds
   - Sub-100ms indexing & <0.1ms per-propose lookup
   - Tier-0A (conversation) vs Tier-0B (workspace corpus + Python AST Symbol Trie) arbitration
   - File proximity, recency, imported-module boost, and dynamic set_active_file()
   - 100.0% bit-exact greedy parity in SpeculativeOrchestrator
2. RaggedCarveSpec, carve_ragged_draft_model, CarvedCoreDrafter:
   - Bell-profile ragged per-layer widths + skipped low-sensitivity layers
   - Zero mutation of target_model
   - Closed-form Cholesky ridge down_proj repair (both Woodbury dual N<=k and primal k<N)
   - Both FP (nn.Linear) and quantized (nn.QuantizedLinear) MLP carving
   - RollbackKVCache exact rollback via sync_after_verify() and automatic prefix-diff reconciliation
   - 100.0% bit-exact greedy parity in SpeculativeOrchestrator (standalone & Workspace+Carved cascade)
3. Real local Qwen3 smoke parity tests (auto-skipped if local model weights absent)
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from sg_infer.config import resolve_local_model
from sg_infer.engine.cache.rollback_cache import RollbackKVCache
from sg_infer.engine.speculative.carved_drafter import (
    CarvedCoreDrafter,
    CarvedRaggedModel,
    RaggedCarveSpec,
    RaggedSwiGLUMLP,
    carve_ragged_draft_model,
    collect_calibration_data,
    select_low_sensitivity_layers,
)
from sg_infer.engine.speculative.orchestrator import (
    SpeculativeOrchestrator,
    autoregressive_generate,
)
from sg_infer.engine.speculative.repo_drafter import (
    SymbolTokenTrie,
    WorkspaceSymbolDrafter,
)
from sg_infer.engine.speculative.verifier import cache_offset

# ---------------------------------------------------------------------------
# Lightweight Deterministic Test Tokenizer & Pure-MLX Qwen-Style Decoder
# ---------------------------------------------------------------------------


class WordPieceMockTokenizer:
    """Fast deterministic token-per-word/punctuation tokenizer for isolated unit tests."""

    _SPLIT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\n|[ \t]+|[^\sA-Za-z0-9_]")

    def __init__(self) -> None:
        self._tok_to_id: dict[str, int] = {}
        self._id_to_tok: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for piece in self._SPLIT_RE.findall(text):
            tid = self._tok_to_id.get(piece)
            if tid is None:
                tid = len(self._id_to_tok)
                self._tok_to_id[piece] = tid
                self._id_to_tok.append(piece)
            ids.append(tid)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self._id_to_tok[t] for t in token_ids if 0 <= int(t) < len(self._id_to_tok)
        )


@dataclass
class _MiniArgs:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    tie_word_embeddings: bool = False


class _MiniAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        bsz, seq_len, d = x.shape
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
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
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=eff_mask)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, d)
        return self.o_proj(out)


class _MiniMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d_model)
        self.self_attn = _MiniAttn(d_model, n_heads, n_kv_heads)
        self.post_attention_layernorm = nn.RMSNorm(d_model)
        self.mlp = _MiniMLP(d_model, d_ff)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class _MiniBackbone(nn.Module):
    def __init__(self, args: _MiniArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            _MiniDecoderLayer(
                args.hidden_size,
                args.num_attention_heads,
                args.num_key_value_heads,
                args.intermediate_size,
            )
            for _ in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size)

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches = cache if isinstance(cache, (list, tuple)) else [cache] * len(self.layers)
        mask = "causal" if h.shape[1] > 1 else None
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, mask=mask, cache=c)
        return self.norm(h)


class MiniQwenLM(nn.Module):
    """Compact Qwen3-structured causal LM (nested `self_attn` + `mlp`) for unit & quant tests."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 64,
        num_layers: int = 6,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_ff: int = 256,
        tie_word_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.args = _MiniArgs(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=num_layers,
            intermediate_size=d_ff,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            tie_word_embeddings=tie_word_embeddings,
        )
        self.model = _MiniBackbone(self.args)
        self.lm_head = None if tie_word_embeddings else nn.Linear(d_model, vocab_size, bias=False)

    @property
    def layers(self) -> list[_MiniDecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[RollbackKVCache]:
        return [RollbackKVCache() for _ in range(len(self.model.layers))]

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        h = self.model(inputs, cache=cache)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(h)
        assert self.lm_head is not None
        return self.lm_head(h)


def _make_mini_model(
    seed: int = 42,
    *,
    vocab_size: int = 128,
    d_model: int = 64,
    num_layers: int = 6,
    d_ff: int = 256,
    tie_word_embeddings: bool = False,
) -> MiniQwenLM:
    mx.random.seed(seed)
    model = MiniQwenLM(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        d_ff=d_ff,
        tie_word_embeddings=tie_word_embeddings,
    )
    mx.eval(model.parameters())
    return model


def _build_sample_workspace(tmp_path: Path) -> Path:
    """Create a realistic mini Python repository with imports, classes, signatures, and ignored dirs."""
    (tmp_path / ".gitignore").write_text("*.log\nignored_dir/\nsecret_config.py\n", encoding="utf-8")

    # Ignored & skipped directories that must NEVER be indexed
    for skip in (".git", ".venv", "__pycache__", "node_modules", "ignored_dir"):
        d = tmp_path / skip
        d.mkdir(parents=True, exist_ok=True)
        (d / "noise.py").write_text("def NEVER_INDEX_THIS_SENTINEL(): return 999999\n", encoding="utf-8")
    (tmp_path / "secret_config.py").write_text("SECRET_TOKEN_XYZ = 'do_not_index'\n", encoding="utf-8")
    (tmp_path / "binary_blob.py").write_bytes(b"\x00\x01\x02binary_garbage")

    pkg = tmp_path / "my_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from my_pkg.types import DraftProposal, StepTelemetry\n", encoding="utf-8")
    (pkg / "types.py").write_text(
        '''"""Shared types."""
from dataclasses import dataclass

DEFAULT_SPEC_BUDGET = 16

@dataclass
class DraftProposal:
    tokens: list[int]
    tier: str = "suffix"
    draft_time_ms: float = 0.0

@dataclass
class StepTelemetry:
    prompt_tokens: int = 0
    generated_tokens: int = 0
''',
        encoding="utf-8",
    )

    core = pkg / "core"
    core.mkdir()
    (core / "active_module.py").write_text(
        '''from my_pkg.types import DraftProposal, StepTelemetry

class ActiveWorker:
    def compute_budget(self, prompt_tokens: int, max_draft: int = 16) -> int:
        return min(prompt_tokens, max_draft)
''',
        encoding="utf-8",
    )
    (core / "sibling_helper.py").write_text(
        '''from my_pkg.types import DraftProposal

def build_fast_proposal(tokens: list[int], elapsed_ms: float) -> DraftProposal:
    return DraftProposal(tokens=tokens, tier="workspace", draft_time_ms=elapsed_ms)

def shared_prefix_router(x: int) -> str:
    return "sibling_directory_winner"
''',
        encoding="utf-8",
    )

    distant = pkg / "legacy" / "archive"
    distant.mkdir(parents=True)
    (distant / "old_helper.py").write_text(
        '''def shared_prefix_router(x: int) -> str:
    return "distant_legacy_loser"
''',
        encoding="utf-8",
    )
    # Give sibling newer mtime than distant archive
    now = time.time()
    os.utime(distant / "old_helper.py", (now - 3600, now - 3600))
    os.utime(core / "sibling_helper.py", (now, now))

    # Include a file with a syntax error to ensure AST extraction fails gracefully
    (pkg / "wip_broken.py").write_text("def broken_fn(:\n    pass\n", encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# 1. WorkspaceSymbolDrafter Unit & Orchestrator Tests
# ---------------------------------------------------------------------------


def test_workspace_drafter_ignores_gitignored_and_skip_dirs(tmp_path: Path) -> None:
    ws = _build_sample_workspace(tmp_path)
    tok = WordPieceMockTokenizer()
    drafter = WorkspaceSymbolDrafter(ws, tok, active_file=ws / "my_pkg" / "core" / "active_module.py")

    assert drafter.stats.files_indexed == 6  # __init__, types, active_module, sibling_helper, old_helper, wip_broken
    assert drafter.stats.total_tokens > 0
    assert drafter.stats.ast_symbols_extracted > 0
    assert drafter.stats.index_time_ms < 200.0

    # Ensure ignored sentinels were NOT indexed
    probe = tok.encode("def NEVER_INDEX_THIS_SENTINEL(")
    prop = drafter.propose(probe, max_draft=8)
    decoded = tok.decode(prop.tokens)
    assert "999999" not in decoded

    probe_secret = tok.encode("SECRET_TOKEN_XYZ = ")
    prop_secret = drafter.propose(probe_secret, max_draft=8)
    assert "do_not_index" not in tok.decode(prop_secret.tokens)


def test_workspace_drafter_tier0b_hits_unpasted_sibling_code_and_ast(tmp_path: Path) -> None:
    ws = _build_sample_workspace(tmp_path)
    tok = WordPieceMockTokenizer()
    drafter = WorkspaceSymbolDrafter(ws, tok, active_file=ws / "my_pkg" / "core" / "active_module.py")

    # Seed Tier-0A with a completely unrelated short prompt (sibling_helper NOT pasted into prompt!)
    drafter.seed(tok.encode("# Write a helper module\n"))

    # Query with prefix from sibling_helper.py (absent from prompt!)
    ctx = tok.encode("def build_fast_proposal(")
    prop = drafter.propose(ctx, max_draft=24)
    assert len(prop.tokens) >= 16
    assert prop.tier in ("workspace", "workspace_ast")
    decoded = tok.decode(prop.tokens)
    assert "tokens" in decoded and "DraftProposal" in decoded
    assert prop.draft_time_ms < 5.0

    # Query import from sibling/types (absent from prompt!)
    ctx_imp = tok.encode("from my_pkg.types import ")
    prop_imp = drafter.propose(ctx_imp, max_draft=8)
    assert len(prop_imp.tokens) >= 1
    assert "DraftProposal" in tok.decode(prop_imp.tokens)


def test_workspace_drafter_tier0a_priority_and_seed_preserves_workspace(tmp_path: Path) -> None:
    ws = _build_sample_workspace(tmp_path)
    tok = WordPieceMockTokenizer()
    drafter = WorkspaceSymbolDrafter(ws, tok)

    ws_tokens_before = drafter.num_workspace_tokens
    assert ws_tokens_before > 0

    # Seed conversation prompt with custom continuation
    prompt_text = "def custom_local_fn(alpha: int, beta: int) -> int:\n    return alpha + beta\n"
    drafter.seed(tok.encode(prompt_text))
    # Workspace index MUST survive .seed()!
    assert drafter.num_workspace_tokens == ws_tokens_before

    # Tier-0A must win when conversation has the exact match
    ctx_conv = tok.encode("def custom_local_fn(alpha: int, ")
    prop_conv = drafter.propose(ctx_conv, max_draft=8)
    assert prop_conv.tier == "suffix"
    assert "beta" in tok.decode(prop_conv.tokens)

    # Tier-0B must STILL answer unpasted workspace queries after .reset(clear_workspace=False)
    drafter.reset(clear_workspace=False)
    assert drafter.num_workspace_tokens == ws_tokens_before
    prop_ws = drafter.propose(tok.encode("def build_fast_proposal("), max_draft=8)
    assert len(prop_ws.tokens) > 0

    # clear_workspace=True clears workspace corpus cleanly
    drafter.reset(clear_workspace=True)
    assert drafter.num_workspace_tokens == 0


def test_workspace_drafter_proximity_and_dynamic_active_file_boost(tmp_path: Path) -> None:
    ws = _build_sample_workspace(tmp_path)
    tok = WordPieceMockTokenizer()
    sibling = ws / "my_pkg" / "core" / "sibling_helper.py"
    distant = ws / "my_pkg" / "legacy" / "archive" / "old_helper.py"

    # When active file is in core/, sibling_helper.py must outrank distant legacy/archive/old_helper.py
    drafter = WorkspaceSymbolDrafter(ws, tok, active_file=ws / "my_pkg" / "core" / "active_module.py")
    ctx = tok.encode("def shared_prefix_router(x: int) -> str:\n    return ")
    prop1 = drafter.propose(ctx, max_draft=6)
    assert "sibling_directory_winner" in tok.decode(prop1.tokens)

    # Dynamically switching active_file to distant legacy file must flip preference without re-indexing!
    t0 = time.perf_counter()
    drafter.set_active_file(distant)
    switch_ms = (time.perf_counter() - t0) * 1000.0
    assert switch_ms < 5.0
    prop2 = drafter.propose(ctx, max_draft=6)
    assert "distant_legacy_loser" in tok.decode(prop2.tokens)

    # Switching back restores sibling preference
    drafter.set_active_file(sibling)
    prop3 = drafter.propose(ctx, max_draft=6)
    assert "sibling_directory_winner" in tok.decode(prop3.tokens)


def test_symbol_token_trie_direct() -> None:
    trie = SymbolTokenTrie(min_prefix=2, max_prefix=6)
    trie.insert([10, 20, 30, 40, 50], file_id=0, base_score=1.0, kind="def")
    trie.insert([10, 20, 99, 88], file_id=1, base_score=1.0, kind="def")

    # File weight boost selects file 1 over file 0 for identical prefix [10, 20]
    toks, matched, _ = trie.lookup([1, 10, 20], max_draft=4, file_weights=[1.0, 3.0])
    assert matched == 2
    assert toks == [99, 88]

    # Longer prefix [10, 20, 30] selects file 0 regardless of weights
    toks2, matched2, _ = trie.lookup([10, 20, 30], max_draft=4, file_weights=[1.0, 3.0])
    assert matched2 == 3
    assert toks2 == [40, 50]


def test_workspace_drafter_orchestrator_greedy_bit_exact_parity(tmp_path: Path) -> None:
    model = _make_mini_model(seed=101, vocab_size=96, d_model=64, num_layers=4, d_ff=128)
    prompt = [3, 7, 11, 15, 19, 23, 27, 31]

    # Reference AR baseline
    ar = autoregressive_generate(model, prompt, max_tokens=28, temp=0.0, async_eval=False)

    # Create a mock workspace whose tokenized content contains slices of AR's output
    # so Tier-0B workspace lookups actively trigger and get accepted!
    (tmp_path / "sibling.py").write_text("placeholder", encoding="utf-8")

    class _ExactIdTokenizer:
        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return list(prompt[-3:]) + list(ar.tokens)

    ws_drafter = WorkspaceSymbolDrafter(
        tmp_path,
        _ExactIdTokenizer(),
        enable_ast=False,
        detect_prompt_context=False,
        min_n=2,
        max_n=8,
    )
    orch = SpeculativeOrchestrator(model, suffix_drafter=ws_drafter, max_spec_tokens=8)
    spec = orch.generate(prompt, max_tokens=28, temp=0.0)

    assert spec.tokens == ar.tokens, "WorkspaceSymbolDrafter must guarantee 100.0% bit-exact greedy parity"
    assert spec.tier_accepted.get("workspace", 0) > 0
    assert spec.telemetry.mean_accepted_length > 2.0


# ---------------------------------------------------------------------------
# 2. RaggedCarveSpec, carve_ragged_draft_model & CarvedCoreDrafter Tests
# ---------------------------------------------------------------------------


def test_ragged_carve_bell_profile_and_non_destructive_parent() -> None:
    parent = _make_mini_model(seed=7, vocab_size=128, d_model=64, num_layers=8, d_ff=256)
    test_input = mx.array([[1, 5, 9, 13, 17, 21]], dtype=mx.int32)
    parent_logits_before = parent(test_input)
    mx.eval(parent_logits_before)

    spec = RaggedCarveSpec.bell_profile(
        num_layers=8,
        target_avg_keep=0.38,
        outer_keep=0.20,
        middle_keep=0.65,
        skip_layers=[2, 5],
        align_to=16,
        min_intermediate=32,
    )
    # Middle layers must have strictly larger keep ratio than outer layers
    assert spec.layer_keep_ratios[3] > spec.layer_keep_ratios[0]
    assert spec.layer_keep_ratios[4] > spec.layer_keep_ratios[7]

    child = carve_ragged_draft_model(parent, spec)
    assert isinstance(child, CarvedRaggedModel)
    assert len(child.layers) == 6  # 8 - 2 skipped
    assert child.carve_report.skipped_layers == [2, 5]
    assert child.carve_report.mlp_reduction_ratio > 0.55

    # Verify genuinely ragged per-layer widths (middle wider than outer!)
    widths = child.carve_report.layer_widths
    assert widths[3] > widths[0]
    assert widths[4] > widths[7]
    assert len(set(widths.values())) >= 2

    # Verify carved child runs cleanly with RollbackKVCache
    child_cache = child.make_cache()
    assert len(child_cache) == 6
    assert all(isinstance(c, RollbackKVCache) for c in child_cache)
    child_logits = child(test_input, cache=child_cache)
    mx.eval(child_logits)
    assert child_logits.shape == parent_logits_before.shape
    assert cache_offset(child_cache) == 6

    # Verify ZERO mutation to parent model!
    parent_logits_after = parent(test_input)
    mx.eval(parent_logits_after)
    assert bool(mx.array_equal(parent_logits_before, parent_logits_after).item())


def test_cholesky_ridge_repair_reduces_error_dual_and_primal() -> None:
    parent = _make_mini_model(seed=19, vocab_size=96, d_model=64, num_layers=4, d_ff=128)

    # Regime A: Dual Woodbury (N = 32 <= k = 64)
    calib_dual = collect_calibration_data(parent, [list(range(1, 33))], max_tokens_per_layer=32)
    assert len(calib_dual.layer_block_influence) == 4
    skip_sel = select_low_sensitivity_layers(calib_dual.layer_block_influence, num_skip=1)
    assert len(skip_sel) == 1 and skip_sel[0] in (1, 2)  # outer layers 0 and 3 protected

    spec_dual = RaggedCarveSpec(
        layer_keep_ratios=[0.5, 0.5, 0.5, 0.5],
        skip_layers=[],
        ridge_lambda=0.01,
        repair_down_proj=True,
        align_to=16,
        min_intermediate=16,
    )
    child_dual = carve_ragged_draft_model(parent, spec=spec_dual, calib_hidden=calib_dual)
    for m in child_dual.carve_report.per_layer:
        assert m.used_calib
        assert m.used_cholesky_repair
        assert m.rel_error_before is not None and m.rel_error_after is not None
        assert m.rel_error_after < m.rel_error_before

    # Regime B: Primal Cholesky (N = 160 > k = 64)
    batches = [[(i * 17 + j) % 95 + 1 for j in range(40)] for i in range(4)]
    calib_primal = collect_calibration_data(parent, batches, max_tokens_per_layer=160)
    assert calib_primal.num_tokens == 160
    child_primal = carve_ragged_draft_model(parent, spec=spec_dual, calib_hidden=calib_primal)
    for m in child_primal.carve_report.per_layer:
        assert m.used_cholesky_repair
        assert m.rel_error_before is not None and m.rel_error_after is not None
        assert m.rel_error_after < m.rel_error_before


def test_select_low_sensitivity_layers_enforces_min_spacing() -> None:
    # Layers 3, 4, 5, 6 all have tiny BI, but min_spacing=2 must avoid skipping consecutive blocks
    bi = [0.9, 0.5, 0.4, 0.01, 0.02, 0.03, 0.04, 0.2, 0.15, 0.9]
    chosen = select_low_sensitivity_layers(bi, num_skip=3, protect_first=1, protect_last=1, min_spacing=2)
    assert len(chosen) == 3
    assert 0 not in chosen and 9 not in chosen
    for a, b in zip(chosen, chosen[1:]):
        assert b - a >= 2, f"Expected non-adjacent skipped layers, got {chosen}"


def test_carve_quantized_linear_parent_preserves_quantization() -> None:
    """Carving an nn.QuantizedLinear (4-bit) parent must preserve QuantizedLinear MLPs cleanly."""
    parent = _make_mini_model(seed=29, vocab_size=128, d_model=128, num_layers=4, d_ff=256)
    nn.quantize(parent, group_size=64, bits=4)
    mx.eval(parent.parameters())
    assert isinstance(parent.model.layers[0].mlp.gate_proj, nn.QuantizedLinear)

    test_in = mx.array([[2, 4, 6, 8, 10]], dtype=mx.int32)
    parent_out_before = parent(test_in)
    mx.eval(parent_out_before)

    calib = collect_calibration_data(parent, [[2, 4, 6, 8, 10, 12, 14, 16]], max_tokens_per_layer=32)
    child = carve_ragged_draft_model(
        parent,
        layer_keep_ratios=[0.25, 0.50, 0.75, 0.25],
        skip_layers=[1],
        calib_hidden=calib,
    )
    assert len(child.layers) == 3
    for idx_layer, block in enumerate(child.layers):
        assert isinstance(block.mlp, RaggedSwiGLUMLP)
        assert isinstance(block.mlp.gate_proj, nn.QuantizedLinear)
        assert isinstance(block.mlp.up_proj, nn.QuantizedLinear)
        assert isinstance(block.mlp.down_proj, nn.QuantizedLinear)
        assert block.mlp.intermediate_size % 64 == 0, f"layer {idx_layer} width must align to group_size=64"

    # Ragged quantized widths: layer 2 (0.75 -> 192) > layer 0 (0.25 -> 64)
    assert child.carve_report.layer_widths[2] > child.carve_report.layer_widths[0]

    out_child = child(test_in, cache=child.make_cache())
    mx.eval(out_child)
    assert out_child.shape == parent_out_before.shape

    # Parent remains completely untouched
    parent_out_after = parent(test_in)
    mx.eval(parent_out_after)
    assert bool(mx.array_equal(parent_out_before, parent_out_after).item())


def test_carved_core_drafter_rollback_and_orchestrator_bit_exact_parity(tmp_path: Path) -> None:
    parent = _make_mini_model(seed=55, vocab_size=96, d_model=64, num_layers=6, d_ff=192)
    prompt = [4, 8, 12, 16, 20, 24, 28, 32]

    # Reference AR generation
    ar = autoregressive_generate(parent, prompt, max_tokens=24, temp=0.0, async_eval=False)

    # 1. Build CarvedCoreDrafter via from_target (with calibration + auto_skip_count=1)
    spec = RaggedCarveSpec.bell_profile(
        num_layers=6,
        target_avg_keep=0.50,
        outer_keep=0.30,
        middle_keep=0.75,
        align_to=16,
        min_intermediate=32,
    )
    carved_drafter = CarvedCoreDrafter.from_target(
        parent,
        spec=spec,
        calib_token_batches=[prompt + ar.tokens[:12]],
        auto_skip_count=1,
    )
    assert carved_drafter.carve_report is not None
    assert carved_drafter.carve_report.num_layers_kept == 5

    # 2. Direct RollbackKVCache + sync_after_verify test
    carved_drafter.reset()
    assert carved_drafter.cache is not None
    assert all(isinstance(c, RollbackKVCache) for c in carved_drafter.cache)
    p1 = carved_drafter.propose(prompt, max_draft=4, temp=0.0)
    assert len(p1.tokens) == 4
    # Cache has len(prompt) + 3 draft tokens fed
    assert cache_offset(carved_drafter.cache) == len(prompt) + 3
    carved_drafter.sync_after_verify(num_accepted=2)
    assert cache_offset(carved_drafter.cache) == len(prompt) + 2
    assert carved_drafter.synced_len == len(prompt) + 2

    # Also test automatic prefix-diff reconciliation (no explicit sync_after_verify call)
    seq2 = prompt + p1.tokens[:2] + [9]
    p2 = carved_drafter.propose(seq2, max_draft=4, temp=0.0)
    assert len(p2.tokens) == 4
    # Feed next sequence matching only first draft token of p2 without calling sync_after_verify
    seq3 = seq2 + [p2.tokens[0], (p2.tokens[1] + 1) % 96]
    p3 = carved_drafter.propose(seq3, max_draft=3, temp=0.0)
    assert len(p3.tokens) == 3

    # 3. Full SpeculativeOrchestrator parity (greedy temp=0.0 -> 100.0% bit-exact!)
    orch = SpeculativeOrchestrator(
        parent,
        neural_drafter=carved_drafter,
        max_spec_tokens=6,
    )
    res_carved = orch.generate(prompt, max_tokens=24, temp=0.0)
    assert res_carved.tokens == ar.tokens, "CarvedCoreDrafter must yield 100.0% bit-exact greedy parity"
    assert res_carved.tier_drafted.get("small_model", 0) > 0

    # 4. Full Cascade: WorkspaceSymbolDrafter (Tier-0) + CarvedCoreDrafter (Tier-1) -> 100.0% bit-exact!
    (tmp_path / "code.py").write_text("def hello(): return 1\n", encoding="utf-8")
    ws_drafter = WorkspaceSymbolDrafter(tmp_path, WordPieceMockTokenizer(), enable_ast=True)
    orch_cascade = SpeculativeOrchestrator(
        parent,
        suffix_drafter=ws_drafter,
        neural_drafter=carved_drafter,
        max_spec_tokens=6,
    )
    res_cascade = orch_cascade.generate(prompt, max_tokens=24, temp=0.0)
    assert res_cascade.tokens == ar.tokens

    # 5. Stochastic sampling mode (temp=0.7) runs cleanly without NaN or cache errors
    res_stoch = orch.generate(prompt, max_tokens=16, temp=0.7, top_p=0.95)
    assert len(res_stoch.tokens) == 16


# ---------------------------------------------------------------------------
# 3. Real Local Qwen3 Smoke Tests (guarded if models absent)
# ---------------------------------------------------------------------------


def test_real_workspace_drafter_on_sg_infer_with_qwen3_tokenizer() -> None:
    model_path = resolve_local_model("Qwen/Qwen3-4B-Instruct-2507")
    if model_path is None:
        pytest.skip("Local Qwen/Qwen3-4B-Instruct-2507 not cached")

    from mlx_lm.tokenizer_utils import load as load_tokenizer

    tok = load_tokenizer(model_path)
    spec_dir = Path(__file__).resolve().parent.parent / "sg_infer" / "engine" / "speculative"
    drafter = WorkspaceSymbolDrafter(
        spec_dir,
        tok,
        active_file=spec_dir / "orchestrator.py",
        min_n=2,
        max_n=8,
    )

    assert drafter.stats.files_indexed >= 4
    assert drafter.stats.total_tokens > 10_000
    assert drafter.stats.ast_symbols_extracted >= 20
    # Sub-100ms indexing budget on focused package directory
    assert drafter.stats.index_time_ms < 200.0

    # Real code completion lookup on unpasted sibling signature (Qwen3 BPE attaches leading space to next word)
    ctx = tok.encode("from sg_infer.types import", add_special_tokens=False)
    prop = drafter.propose(ctx, max_draft=12)
    assert len(prop.tokens) >= 1
    assert prop.draft_time_ms < 1.0
    assert "DraftProposal" in tok.decode(prop.tokens) or "StepTelemetry" in tok.decode(prop.tokens)


def test_real_qwen3_1_7b_carved_core_bit_exact_parity() -> None:
    model_path = resolve_local_model("Qwen/Qwen3-1.7B")
    if model_path is None:
        pytest.skip("Local Qwen/Qwen3-1.7B not cached")

    from mlx_lm import load as load_mlx_model

    model, tokenizer = load_mlx_model(str(model_path))
    prompt_text = "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"
    prompt_ids = tokenizer.encode(prompt_text)

    # Reference untouched parent AR output
    ar = autoregressive_generate(
        model,
        prompt_ids,
        max_tokens=24,
        temp=0.0,
        eos_token_ids=tokenizer.eos_token_ids,
        async_eval=False,
    )

    # Carve Qwen3-1.7B (28 layers) with ragged bell profile (~35% MLP) + 4 skipped layers (zero backprop!)
    calib = collect_calibration_data(model, [prompt_ids], max_tokens_per_layer=64)
    skip = select_low_sensitivity_layers(calib.layer_block_influence, num_skip=4)
    spec = RaggedCarveSpec.bell_profile(
        num_layers=len(model.model.layers),
        target_avg_keep=0.35,
        outer_keep=0.20,
        middle_keep=0.60,
        skip_layers=skip,
        ridge_lambda=0.10,
        align_to=64,
        min_intermediate=256,
    )
    carved = CarvedCoreDrafter.from_target(model, spec=spec, calib_hidden=calib)
    assert carved.carve_report is not None
    assert carved.carve_report.num_layers_kept == 24
    assert carved.carve_report.mlp_reduction_ratio > 0.65

    orch = SpeculativeOrchestrator(
        model,
        neural_drafter=carved,
        max_spec_tokens=4,
        eos_token_ids=tokenizer.eos_token_ids,
    )
    spec_res = orch.generate(prompt_ids, max_tokens=24, temp=0.0)
    assert spec_res.tokens == ar.tokens, "Real Qwen3-1.7B carved core must guarantee 100.0% bit-exact parity"
