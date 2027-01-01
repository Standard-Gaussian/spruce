"""Comprehensive tests for Dec 2026 systems upgrades:

1. Branch-and-Fold (ReFold / FoldGRPO) CoW KV Branching on ``RadixPrefixCache``:
   - Zero-copy CoW reuse, per-node ``pin_count`` preventing parent eviction under heavy LRU pressure,
     strictly isolated branch allocations, 100% byte reclamation on ``drop_branch`` (idempotent),
     hybrid sliding+global & KIVI Q4 compatibility, and ``branch_context`` exception safety.
2. Provenance Trust Hierarchy + EviMem Write Gate in ``memory_skills.py``:
   - ``TrustTier`` strict ordering, ``format_provenance_block``, ``PROVENANCE_TRUST_POLICY_PROMPT``,
     and ``resolve_provenance_conflicts`` (``LIVE_TOOL_OUTPUT`` supersedes stale ``VERIFIED_L2_FACT``).
   - ``EviMemWriteGate`` wired into ``MemorySkillStore`` / ``BoundedMemoryStore``.
3. ReFold Subtask Folding in ``prefix_context.py``:
   - ``SubtaskFoldOutcome``, ``fold_subtask_outcome`` (strictly ``<= 200`` tokens), and
     ``append_folded_subtask_to_tail`` preserving byte-identical Block 0 and 95%–100% prefix hits.
4. Co-Processor Safety Contract in ``b10_ssd_rag.py``:
   - Zero ``mx.cpu`` / ``mlx`` / ``coremltools`` imports or calls; pure NumPy / Accelerate BLAS CPU path.

All tests use pure CPU or tiny MLX arrays (< 50 MB total RAM/GPU footprint).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import mlx.core as mx
import pytest

from sg_infer.engine.cache import (
    KIVIRollbackKVCache,
    RollbackKVCache,
    RollbackRotatingKVCache,
)
from sg_infer.harness import b10_ssd_rag
from sg_infer.harness.b10_ssd_rag import (
    CorpusDoc,
    HashingFallbackEmbedder,
    OfflineSSDRAGIndex,
    assert_coprocessor_safe,
    audit_coprocessor_safety,
    validate_coprocessor_safe_device,
)
from sg_infer.harness.memory_skills import (
    PROVENANCE_TRUST_POLICY_PROMPT,
    BoundedMemoryStore,
    EvidenceSource,
    EviMemWriteError,
    EviMemWriteGate,
    MemorySkillStore,
    ProvenanceBlock,
    TrustTier,
    format_provenance_block,
    resolve_provenance_conflicts,
)
from sg_infer.harness.prefix_context import (
    PrefixLockedSession,
    SubtaskFoldOutcome,
    append_folded_subtask_to_tail,
    build_subtask_fold_outcome,
    fold_subtask_outcome,
)
from sg_infer.server.app import _deterministic_tokenize
from sg_infer.server.prefix_cache import (
    BranchDropStats,
    KVBranchHandle,
    RadixPrefixCache,
    extract_kv_blocks_from_cache,
    kv_block_nbytes,
    restore_cache_from_kv_blocks,
)

# ---------------------------------------------------------------------------
# Helpers (tiny MLX tensors only, << 1 MB each)
# ---------------------------------------------------------------------------


def _make_tiny_kv_block(seed: float, block_size: int = 16, head_dim: int = 16) -> list[tuple[mx.array, mx.array]]:
    base = mx.arange(1 * 2 * block_size * head_dim, dtype=mx.float16).reshape(
        1, 2, block_size, head_dim
    )
    k = base * mx.array(0.01, dtype=mx.float16) + mx.array(seed, dtype=mx.float16)
    v = base * mx.array(-0.01, dtype=mx.float16) + mx.array(seed + 0.5, dtype=mx.float16)
    mx.eval(k, v)
    return [(k, v)]


# ===========================================================================
# 1. Branch-and-Fold (ReFold / FoldGRPO) CoW KV Branching Tests
# ===========================================================================


class TestBranchAndFoldKVPrefixCache:
    def test_open_branch_pins_parent_against_heavy_lru_eviction_and_reclaims_100pct(
        self, tmp_path: Path
    ) -> None:
        block_size = 16
        parent_blocks = [_make_tiny_kv_block(float(i + 1), block_size=block_size) for i in range(3)]
        one_block_bytes = kv_block_nbytes(parent_blocks[0])
        assert one_block_bytes > 0

        # Tight RAM budget: fits 3 parent blocks + only 2 extra unpinned slots (5 blocks total)
        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=one_block_bytes * 5,
            cold_dir=tmp_path / "branch-cold",
            max_ssd_bytes=4 * 1024**2,
            min_free_disk_gib=0.01,
        )

        parent_tokens = list(range(1, 3 * block_size + 1))
        parent_hashes = cache.insert_prefix(parent_tokens, parent_blocks)
        assert len(parent_hashes) == 3

        # Snapshot original parent block tensors for bit-exact post-drop comparison
        orig_k0 = mx.array(parent_blocks[0][0][0])
        orig_v2 = mx.array(parent_blocks[2][0][1])
        mx.eval(orig_k0, orig_v2)

        # Open branch on parent prefix (zero-copy CoW + pins all 3 parent ancestor nodes!)
        handle = cache.open_branch(parent_tokens, branch_id="subtask-grep-1")
        assert isinstance(handle, KVBranchHandle)
        assert handle.branch_id == "subtask-grep-1"
        assert handle.parent_token_ids == parent_tokens
        assert handle.parent_matched_tokens == 3 * block_size
        assert len(handle.pinned_node_ids) == 3
        assert len(set(handle.pinned_node_ids)) == 3
        assert handle.dropped is False
        assert handle.parent_snapshot is not None
        assert len(handle.parent_snapshot) == 3

        # Verify CoW isolation on parent_snapshot: mutating branch view never corrupts parent!
        handle.parent_snapshot[0][0][0][0, 0, 0, 0] = mx.array(-999.0, dtype=mx.float16)
        mx.eval(handle.parent_snapshot[0][0][0])

        # Verify explicit offload_to_ssd refuses pinned parent blocks
        assert cache.offload_to_ssd(parent_hashes[0]) is False

        # Register ephemeral branch-only KV allocations (strictly isolated from parent tree!)
        ram_blocks_before_alloc = cache.stats()["ram_blocks"]
        b_alloc_1 = _make_tiny_kv_block(101.0, block_size=block_size)
        b_alloc_2 = _make_tiny_kv_block(102.0, block_size=block_size)
        expected_branch_bytes = kv_block_nbytes(b_alloc_1) + kv_block_nbytes(b_alloc_2)
        cache.record_branch_allocation(handle.branch_id, b_alloc_1)
        cache.record_branch_allocation(handle.branch_id, b_alloc_2)
        assert len(handle.branch_blocks) == 2
        assert cache.stats()["ram_blocks"] == ram_blocks_before_alloc

        # Heavy LRU insertion pressure: insert 25 unrelated noisy prefixes while branch is alive!
        for i in range(25):
            noisy_toks = list(range(10_000 + i * block_size, 10_000 + (i + 1) * block_size))
            noisy_blk = _make_tiny_kv_block(200.0 + i, block_size=block_size)
            cache.insert_prefix(noisy_toks, [noisy_blk])

        # ALL 3 pinned parent blocks MUST still reside in Tier-1 RAM (never evicted!)
        for h in parent_hashes:
            assert h in cache._ram, f"Pinned parent block {h} was evicted under LRU pressure!"
            assert cache._ram[h].pin_count == 1
        assert cache.stats()["ram_bytes"] <= cache.max_ram_bytes
        assert cache.stats()["active_branches"] == 1
        assert cache.stats()["total_branches_opened"] == 1
        assert cache.stats()["total_branches_dropped"] == 0

        # Drop branch: must reclaim 100% of branch bytes and unpin parent blocks!
        drop_stats = cache.drop_branch(handle.branch_id, clear_mlx_cache=True)
        assert isinstance(drop_stats, BranchDropStats)
        assert drop_stats.branch_id == "subtask-grep-1"
        assert drop_stats.parent_tokens_reused == 3 * block_size
        assert drop_stats.branch_blocks_dropped == 2
        assert drop_stats.branch_bytes_reclaimed == expected_branch_bytes
        assert drop_stats.parent_blocks_intact is True
        assert drop_stats.duration_ms >= 0.0

        assert handle.dropped is True
        assert handle.branch_blocks == []
        assert handle.parent_snapshot is None
        for h in parent_hashes:
            assert h in cache._ram
            assert cache._ram[h].pin_count == 0

        # Idempotent double-drop must be a safe no-op with zero double-counting!
        drop_again = cache.drop_branch(handle.branch_id)
        assert drop_again.branch_blocks_dropped == 0
        assert drop_again.branch_bytes_reclaimed == 0
        assert drop_again.parent_blocks_intact is True

        st = cache.stats()
        assert st["active_branches"] == 0
        assert st["total_branches_opened"] == 1
        assert st["total_branches_dropped"] == 1
        assert st["total_branch_bytes_reclaimed"] == expected_branch_bytes

        # Parent prefix blocks remain 100% bit-exact in Tier-1 RAM for next parent turn!
        parent_match = cache.match_prefix(parent_tokens)
        assert parent_match.tier == "ram"
        assert parent_match.matched_tokens == 3 * block_size
        assert mx.array_equal(parent_match.kv_blocks[0][0][0], orig_k0).item()
        assert mx.array_equal(parent_match.kv_blocks[2][0][1], orig_v2).item()

        # After unpinning, normal LRU eviction resumes (all slots can be evicted again)
        for i in range(10):
            evict_toks = list(range(90_000 + i * block_size, 90_000 + (i + 1) * block_size))
            cache.insert_prefix(evict_toks, [_make_tiny_kv_block(500.0 + i, block_size=block_size)])
        assert cache.stats()["ram_bytes"] <= cache.max_ram_bytes

    def test_all_slots_pinned_tight_ram_budget_and_overlapping_branches(self) -> None:
        block_size = 16
        blocks = [_make_tiny_kv_block(float(i), block_size=block_size) for i in range(2)]
        one_blk = kv_block_nbytes(blocks[0])

        # RAM fits ONLY the 2 parent blocks (zero spare capacity, no SSD)!
        cache = RadixPrefixCache(
            block_size=block_size,
            max_ram_bytes=one_blk * 2,
            cold_dir=None,
            max_ssd_bytes=0,
        )
        toks = list(range(1, 2 * block_size + 1))
        hashes = cache.insert_prefix(toks, blocks)

        h1 = cache.open_branch(toks, branch_id="b1")
        h2 = cache.open_branch(toks[:block_size], branch_id="b2")
        assert cache._ram[hashes[0]].pin_count == 2
        assert cache._ram[hashes[1]].pin_count == 1
        assert cache.stats()["active_branches"] == 2

        # Flood with 15 unrelated blocks -> pinned blocks MUST survive and RAM cap holds!
        for i in range(15):
            cache.insert_prefix(
                list(range(5000 + i * block_size, 5000 + (i + 1) * block_size)),
                [_make_tiny_kv_block(50.0 + i, block_size=block_size)],
            )
        assert hashes[0] in cache._ram and hashes[1] in cache._ram
        assert cache.stats()["ram_bytes"] <= cache.max_ram_bytes

        # Drop b1 -> hashes[0] stays pinned by b2 (pin_count=1), hashes[1] unpins (pin_count=0)
        s1 = cache.drop_branch(h1.branch_id)
        assert s1.parent_blocks_intact is True
        assert cache._ram[hashes[0]].pin_count == 1
        assert cache._ram[hashes[1]].pin_count == 0

        # Drop b2 -> both unpinned cleanly
        s2 = cache.drop_branch(h2.branch_id)
        assert s2.parent_blocks_intact is True
        assert cache._ram[hashes[0]].pin_count == 0
        assert cache.stats()["active_branches"] == 0

    def test_branch_context_exception_safety_auto_drops_and_unpins(self) -> None:
        block_size = 16
        cache = RadixPrefixCache(block_size=block_size, max_ram_bytes=4 * 1024**2, cold_dir=None)
        toks = list(range(1, 2 * block_size + 1))
        hashes = cache.insert_prefix(
            toks,
            [_make_tiny_kv_block(1.0, block_size=block_size), _make_tiny_kv_block(2.0, block_size=block_size)],
        )

        captured_handle: KVBranchHandle | None = None
        alloc = _make_tiny_kv_block(99.0, block_size=block_size)
        expected_bytes = kv_block_nbytes(alloc)

        with pytest.raises(RuntimeError, match="subtask tool failure"):
            with cache.branch_context(toks, branch_id="failing-branch") as handle:
                captured_handle = handle
                assert cache.stats()["active_branches"] == 1
                assert cache._ram[hashes[0]].pin_count == 1
                cache.record_branch_allocation(handle.branch_id, alloc)
                raise RuntimeError("subtask tool failure")

        assert captured_handle is not None
        assert captured_handle.dropped is True
        assert captured_handle.branch_blocks == []
        assert captured_handle.parent_snapshot is None
        assert cache.stats()["active_branches"] == 0
        assert cache.stats()["total_branches_opened"] == 1
        assert cache.stats()["total_branches_dropped"] == 1
        assert cache.stats()["total_branch_bytes_reclaimed"] == expected_bytes
        for h in hashes:
            assert h in cache._ram
            assert cache._ram[h].pin_count == 0

        # Recording into a dropped branch must fail cleanly
        with pytest.raises(KeyError):
            cache.record_branch_allocation("failing-branch", alloc)

    def test_branch_and_fold_preserves_hybrid_sliding_global_and_kivi_q4_snapshots(self) -> None:
        """Verify CoW branch_context + parent_snapshot restore works for hybrid sliding+global & KIVI Q4."""
        mx.random.seed(2026)
        block_size = 64

        # --- Part A: Hybrid global + sliding-window (W=128) across 256 tokens (past W!) ---
        hybrid_caches = [
            RollbackKVCache(),
            RollbackRotatingKVCache(max_size=128, keep=4),
        ]
        k_in = mx.random.normal((1, 2, 256, 32)).astype(mx.float16)
        v_in = mx.random.normal((1, 2, 256, 32)).astype(mx.float16)
        mx.eval(k_in, v_in)
        for lc in hybrid_caches:
            lc.update_and_fetch(k_in, v_in)

        hybrid_blocks = extract_kv_blocks_from_cache(hybrid_caches, num_tokens=256, block_size=block_size)
        assert len(hybrid_blocks) == 4

        pcache = RadixPrefixCache(block_size=block_size, max_ram_bytes=16 * 1024**2, cold_dir=None)
        toks = list(range(1, 257))
        pcache.insert_prefix(toks, hybrid_blocks)

        with pcache.branch_context(toks, branch_id="hybrid-branch") as handle:
            assert handle.parent_matched_tokens == 256
            assert handle.parent_snapshot is not None
            branch_cache = restore_cache_from_kv_blocks(
                handle.parent_snapshot,
                cache_factory=lambda: [RollbackKVCache(), RollbackRotatingKVCache(max_size=128, keep=4)],
                block_size=block_size,
            )
            # Verify restored hybrid global + sliding caches match parent bit-exactly
            for orig, res in zip(hybrid_caches, branch_cache):
                assert res.offset == 256
                ok, ov = orig.keys_and_values()
                rk, rv = res.keys_and_values()
                mx.eval(ok, ov, rk, rv)
                assert mx.array_equal(ok, rk).item()
                assert mx.array_equal(ov, rv).item()

            # Mutate branch cache & advance it with ephemeral branch KV, then record & drop
            extra_k = mx.random.normal((1, 2, 64, 32)).astype(mx.float16)
            extra_v = mx.random.normal((1, 2, 64, 32)).astype(mx.float16)
            mx.eval(extra_k, extra_v)
            branch_cache[0].keys[:, :, 0, :] = -123.0
            branch_cache[1].update_and_fetch(extra_k, extra_v)
            pcache.record_branch_allocation(handle.branch_id, (extra_k, extra_v))

        # After drop, parent hybrid blocks must be 100% intact and uncorrupted!
        post_match = pcache.match_prefix(toks)
        post_cache = restore_cache_from_kv_blocks(
            post_match.kv_blocks,
            cache_factory=lambda: [RollbackKVCache(), RollbackRotatingKVCache(max_size=128, keep=4)],
            block_size=block_size,
        )
        for orig, res in zip(hybrid_caches, post_cache):
            ok, ov = orig.keys_and_values()
            rk, rv = res.keys_and_values()
            mx.eval(ok, ov, rk, rv)
            assert mx.array_equal(ok, rk).item()
            assert mx.array_equal(ov, rv).item()

        # --- Part B: KIVI Q4 compressed KV cache (full + sliding) ---
        kivi_caches = [
            KIVIRollbackKVCache(bits=4, group_size=32, max_size=None),
            KIVIRollbackKVCache(bits=4, group_size=32, max_size=128),
        ]
        k_kivi = mx.random.normal((1, 2, 256, 64)).astype(mx.float16)
        v_kivi = mx.random.normal((1, 2, 256, 64)).astype(mx.float16)
        mx.eval(k_kivi, v_kivi)
        for lc in kivi_caches:
            lc.update_and_fetch(k_kivi, v_kivi)

        kivi_blocks = extract_kv_blocks_from_cache(kivi_caches, num_tokens=256, block_size=block_size)
        assert len(kivi_blocks) == 4

        kcache = RadixPrefixCache(block_size=block_size, max_ram_bytes=16 * 1024**2, cold_dir=None)
        kcache.insert_prefix(toks, kivi_blocks)

        with kcache.branch_context(toks, branch_id="kivi-q4-branch") as khandle:
            assert khandle.parent_matched_tokens == 256
            assert khandle.parent_snapshot is not None
            k_restored = restore_cache_from_kv_blocks(
                khandle.parent_snapshot,
                cache_factory=lambda: [
                    KIVIRollbackKVCache(bits=4, group_size=32, max_size=None),
                    KIVIRollbackKVCache(bits=4, group_size=32, max_size=128),
                ],
                block_size=block_size,
            )
            for orig, res in zip(kivi_caches, k_restored):
                assert res.offset == 256
                ok, ov = orig.keys_and_values()
                rk, rv = res.keys_and_values()
                mx.eval(ok, ov, rk, rv)
                assert mx.array_equal(ok, rk).item()
                assert mx.array_equal(ov, rv).item()
            kcache.record_branch_allocation(khandle.branch_id, k_restored)

        assert kcache.stats()["active_branches"] == 0
        assert kcache.stats()["total_branch_bytes_reclaimed"] > 0
        assert kcache.stats()["kv_compression_blocks_cached"] == 4


# ===========================================================================
# 2. Provenance Trust Hierarchy & EviMem Write Gate Tests
# ===========================================================================


class TestProvenanceTrustAndEviMemGate:
    def test_trust_tier_ordering_and_formatting_and_policy_prompt(self) -> None:
        assert int(TrustTier.MODEL_INFERENCE) == 0
        assert int(TrustTier.L1_EPISODIC_NOTE) == 1
        assert int(TrustTier.VERIFIED_L2_FACT) == 2
        assert int(TrustTier.ACTIVE_USER_TURN) == 3
        assert int(TrustTier.LIVE_TOOL_OUTPUT) == 4
        assert (
            TrustTier.MODEL_INFERENCE
            < TrustTier.L1_EPISODIC_NOTE
            < TrustTier.VERIFIED_L2_FACT
            < TrustTier.ACTIVE_USER_TURN
            < TrustTier.LIVE_TOOL_OUTPUT
        )

        block = ProvenanceBlock(
            content="PORT=9090",
            trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
            source='read_file("config.py")',
            fact_key="PORT",
            evidence_ref="config.py:12",
        )
        rendered = format_provenance_block(block)
        assert '[TRUST:LIVE_TOOL_OUTPUT priority=4 source=read_file("config.py")' in rendered
        assert "fact_key=PORT" in rendered
        assert "PORT=9090" in rendered
        assert "[/TRUST:LIVE_TOOL_OUTPUT]" in rendered

        lines = PROVENANCE_TRUST_POLICY_PROMPT.splitlines()
        assert len(lines) == 3
        assert "Live Tool Output / Current File > Active User Turn > Verified L2 Fact > L1 Episodic Note" in lines[0]

    def test_provenance_conflict_live_tool_output_supersedes_verified_l2_fact(self) -> None:
        stored_l2 = ProvenanceBlock(
            content="PORT=8080",
            trust_tier=TrustTier.VERIFIED_L2_FACT,
            source="MEMORY.md",
            fact_key="PORT",
            value="PORT=8080",
            timestamp=9999.0,  # Even with newer timestamp, lower TrustTier MUST lose!
        )
        live_tool = ProvenanceBlock(
            content="PORT=9090",
            trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
            source='read_file("config.py")',
            fact_key="PORT",
            value="PORT=9090",
            timestamp=100.0,
            evidence_ref="config.py:4",
        )
        unkeyed_note = ProvenanceBlock(
            content="General workspace note.",
            trust_tier=TrustTier.L1_EPISODIC_NOTE,
            source="episodic_log",
        )

        resolved, conflicts = resolve_provenance_conflicts([stored_l2, unkeyed_note, live_tool])
        assert len(conflicts) == 1
        c = conflicts[0]
        assert c.winning_value == "PORT=9090"
        assert c.superseded_value == "PORT=8080"
        assert c.winner.trust_tier == TrustTier.LIVE_TOOL_OUTPUT
        assert c.superseded.trust_tier == TrustTier.VERIFIED_L2_FACT
        assert c.stale_superseded is True
        assert c.superseded.stale_superseded is True

        # Active resolved list contains the winning LIVE_TOOL_OUTPUT and unkeyed note, NOT stale L2
        assert len(resolved) == 2
        assert any(b.trust_tier == TrustTier.LIVE_TOOL_OUTPUT and b.effective_value == "PORT=9090" for b in resolved)
        assert not any(b.effective_value == "PORT=8080" for b in resolved)

        # Tie-breaker on identical TrustTier: newer timestamp wins!
        old_live = ProvenanceBlock(
            content="HOST=127.0.0.1",
            trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
            source='read_file("config.py")',
            entity_key="server",
            fact_key="HOST",
            timestamp=10.0,
        )
        new_live = ProvenanceBlock(
            content="HOST=0.0.0.0",
            trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
            source='read_file("config.py")',
            entity_key="server",
            fact_key="HOST",
            timestamp=20.0,
        )
        tie_resolved, tie_conflicts = resolve_provenance_conflicts([old_live, new_live])
        assert len(tie_conflicts) == 1
        assert tie_conflicts[0].winning_value == "HOST=0.0.0.0"
        assert tie_conflicts[0].stale_superseded is True
        assert tie_resolved[0].effective_value == "HOST=0.0.0.0"

        # Corroborating claims with identical value emit ZERO conflicts
        agree_l2 = ProvenanceBlock(
            content="PORT=9090",
            trust_tier=TrustTier.VERIFIED_L2_FACT,
            source="MEMORY.md",
            fact_key="PORT",
        )
        _, no_conflicts = resolve_provenance_conflicts([agree_l2, live_tool])
        assert no_conflicts == []

    def test_evimem_write_gate_and_memory_skill_store_enforcement(self, tmp_path: Path) -> None:
        gate = EviMemWriteGate()

        # Disallowed sources must be rejected with telemetry incremented
        for bad_src in (
            EvidenceSource.MODEL_INFERENCE,
            EvidenceSource.UNVERIFIED_SUMMARY,
            EvidenceSource.SPECULATIVE_GUESS,
        ):
            dec = gate.evaluate(bad_src, evidence_ref="turn-42", content="Unverified claim")
            assert dec.allowed is False
            assert bad_src.name in dec.reason

        # Allowed source with missing/blank evidence_ref must be rejected!
        missing_ref = gate.evaluate(EvidenceSource.VERIFIED_TOOL_OUTPUT, evidence_ref="   ", content="PORT=9090")
        assert missing_ref.allowed is False
        assert "evidence_ref" in missing_ref.reason

        # Allowed sources with valid evidence_ref must pass!
        ok_user = gate.evaluate(
            EvidenceSource.EXPLICIT_USER_STATEMENT, evidence_ref="user_turn_07", content="Always run ruff."
        )
        ok_tool = gate.evaluate(
            EvidenceSource.VERIFIED_TOOL_OUTPUT, evidence_ref="call_abc123", content="PORT=9090"
        )
        ok_test = gate.evaluate(
            EvidenceSource.VERIFIED_TEST_PASS, evidence_ref="tests/test_app.py:42", content="Suite passes."
        )
        assert ok_user.allowed is True
        assert ok_tool.allowed is True
        assert ok_test.allowed is True

        st = gate.stats()
        assert st["allowed"] == 3
        assert st["rejected"] == 4
        assert st["total"] == 7
        assert st["rejections_by_reason"]["missing_evidence_ref"] == 1
        assert st["rejections_by_reason"]["disallowed_source:model_inference"] == 1

        # Wire into MemorySkillStore (subclasses BoundedMemoryStore) with enforce_evimem_gate=True
        store = MemorySkillStore(tmp_path / "l2_mem", enforce_evimem_gate=True)
        assert isinstance(store, BoundedMemoryStore)

        # Rejected write MUST NEVER touch persistent MEMORY.md on disk!
        blocked = store.write_verified_fact(
            "Probably uses port 8080",
            evidence_source=EvidenceSource.MODEL_INFERENCE,
            evidence_ref="guess-1",
            fact_key="PORT",
        )
        assert blocked.allowed is False
        assert blocked.write_result is None
        assert not store.memory_path.exists()
        assert store.read_memory() == ""

        blocked_no_ref = store.write_verified_fact(
            "PORT=9090",
            evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
            evidence_ref="",
            fact_key="PORT",
        )
        assert blocked_no_ref.allowed is False
        assert not store.memory_path.exists()

        # Allowed writes persist atomically with evidence citation & VERIFIED_L2_FACT provenance!
        saved_user = store.write_verified_fact(
            "User prefers concise pytest summaries.",
            evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
            evidence_ref="user_turn_1",
            target="user",
            category="preference",
        )
        saved_tool = store.write_verified_fact(
            "PORT=9090",
            evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
            evidence_ref="config.py:12",
            target="memory",
            category="config",
            fact_key="PORT",
        )
        assert saved_user.allowed is True and saved_user.write_result is not None
        assert saved_tool.allowed is True and saved_tool.write_result is not None
        assert saved_tool.provenance is not None
        assert saved_tool.provenance.trust_tier == TrustTier.VERIFIED_L2_FACT
        assert "PORT=9090" in store.read_memory()
        assert "config.py:12" in store.read_memory()
        assert "concise pytest summaries" in store.read_user()

        # Direct append_memory with disallowed evidence_source raises EviMemWriteError
        with pytest.raises(EviMemWriteError):
            store.append_memory(
                "Speculative architecture guess",
                evidence_source=EvidenceSource.SPECULATIVE_GUESS,
                evidence_ref="turn-9",
            )

        # Backwards-compatible legacy append_memory (without evidence_source) continues working
        legacy = store.append_memory("Legacy caller entry", category="compat")
        assert legacy.chars_used > 0

        # Check store telemetry
        est = store.evimem_stats()
        assert est["allowed"] == 2
        assert est["rejected"] == 3


# ===========================================================================
# 3. ReFold Subtask Folding + Immutable Block 0 Preservation Tests
# ===========================================================================


class TestReFoldSubtaskFolding:
    def test_fold_subtask_outcome_strictly_bounded_and_preserves_block0_prefix_hit_rate(
        self,
    ) -> None:
        noisy_findings = [
            f"Finding {i}: inspected module sg_infer/server/file_{i}.py and confirmed "
            f"deterministic latency, memory alignment, and zero regressions across check_{i} "
            f"with verbose diagnostic trace payload {'alpha beta gamma delta ' * 6}"
            for i in range(1, 15)
        ]
        sources = [f"sg_infer/server/file_{i}.py:{i * 10}" for i in range(1, 15)]

        outcome = build_subtask_fold_outcome(
            branch_id="branch-audit-01",
            goal="Verify prefix cache alignment and KIVI rollback invariants across all server modules",
            verified_findings=noisy_findings,
            cited_sources=sources,
            max_tokens=200,
        )
        assert isinstance(outcome, SubtaskFoldOutcome)
        assert outcome.truncated is True
        assert outcome.token_count <= 200
        assert len(_deterministic_tokenize(outcome.folded_text)) <= 200
        assert outcome.folded_text.startswith("[FOLDED_SUBTASK trust=LIVE_TOOL_OUTPUT branch=branch-audit-01]")
        assert outcome.folded_text.endswith("[/FOLDED_SUBTASK]")

        # Direct string helper returns identical deterministic output
        folded_str = fold_subtask_outcome(
            branch_id="branch-audit-01",
            goal="Verify prefix cache alignment and KIVI rollback invariants across all server modules",
            verified_findings=noisy_findings,
            cited_sources=sources,
            max_tokens=200,
        )
        assert folded_str == outcome.folded_text
        assert len(_deterministic_tokenize(folded_str)) <= 200

        # Embed PROVENANCE_TRUST_POLICY_PROMPT inside immutable Block 0 of PrefixLockedSession
        rich_system = (
            "You are SG-Infer local systems engineer.\n\n"
            f"{PROVENANCE_TRUST_POLICY_PROMPT}\n\n"
            + ("Deterministic Apple Silicon prefix caching architecture guidelines. " * 60)
        )
        block_size = 128
        session = PrefixLockedSession(system_prompt=rich_system, block_size=block_size)
        assert len(session.prefix_block_hashes) >= 4

        # Build parent turns (~3,800+ tokens) so a <=200-token folded tail yields >=95% cache hit
        for turn_i in range(18):
            session.append_user(
                f"Turn {turn_i}: inspect component_{turn_i} and confirm invariants "
                + ("verified benchmark invariant telemetry " * 16)
            )
            session.append_assistant(
                f"Turn {turn_i} complete: all invariants verified for component_{turn_i}."
            )

        prompt_before = session.render_prompt()
        block0_bytes_before = session.frozen_prefix.rendered_prefix_text.encode("utf-8")
        tokens_before = session.tokenize_prompt()
        sha_before = session.prefix_sha256
        prefix_hashes_before = session.prefix_block_hashes

        # Populate real RadixPrefixCache with parent prefix blocks before folding subtask
        pcache = RadixPrefixCache(block_size=block_size, max_ram_bytes=16 * 1024**2, cold_dir=None)
        n_full_before = len(tokens_before) // block_size
        pcache.insert_prefix(
            tokens_before,
            [_make_tiny_kv_block(float(i), block_size=8, head_dim=8) for i in range(n_full_before)],
        )

        # Compact folded subtask strictly to tail (compact ~60-token summary -> >95% cache hit!)
        compact_folded = fold_subtask_outcome(
            branch_id="branch-port-check",
            goal="Verify active PORT in config.py",
            verified_findings=["config.py sets PORT=9090 (supersedes stale L2 PORT=8080)."],
            cited_sources=["config.py:12"],
            max_tokens=200,
        )
        assert len(_deterministic_tokenize(compact_folded)) <= 200

        appended_msg = append_folded_subtask_to_tail(session, compact_folded)
        assert appended_msg["role"] == "user"
        assert "[FOLDED_SUBTASK trust=LIVE_TOOL_OUTPUT branch=branch-port-check]" in appended_msg["content"]

        # Verify Block 0 is 100% byte-identical and RadixPrefixCache hits >= 95%!
        prompt_after = session.render_prompt()
        assert prompt_after.encode("utf-8").startswith(block0_bytes_before)
        assert prompt_before.encode("utf-8").startswith(block0_bytes_before)
        assert session.prefix_sha256 == sha_before
        assert session.prefix_block_hashes == prefix_hashes_before
        assert session.verify_prefix_invariant() is True

        tokens_after = session.tokenize_prompt()
        match = pcache.match_prefix(tokens_after)
        assert match.matched_tokens == n_full_before * block_size
        assert match.hit_rate >= 0.95, f"Expected >=95% prefix cache hit after fold, got {match.hit_rate:.4f}"


# ===========================================================================
# 4. Co-Processor Safety Check in b10_ssd_rag.py
# ===========================================================================


class TestB10SSDRAGCoprocessorSafety:
    def test_zero_mx_cpu_and_zero_coremltools_in_b10_ssd_rag(self, tmp_path: Path) -> None:
        # 1. Built-in AST co-processor safety auditor passes with zero violations
        report = assert_coprocessor_safe()
        assert report["safe"] is True
        assert report["backend"] == "numpy_accelerate_blas"
        assert report["violations"] == []

        audit = audit_coprocessor_safety()
        assert audit["safe"] is True

        # 2. Independent AST scan of b10_ssd_rag.py confirming zero mlx / mx.cpu / coremltools usage
        src_path = Path(inspect.getsourcefile(b10_ssd_rag) or b10_ssd_rag.__file__)
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("mlx"), f"Forbidden mlx import: {alias.name}"
                    assert not alias.name.startswith("coremltools"), f"Forbidden coremltools import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("mlx"), f"Forbidden mlx from-import: {mod}"
                assert not mod.startswith("coremltools"), f"Forbidden coremltools from-import: {mod}"
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in ("mx", "mlx"):
                    raise AssertionError(f"Forbidden MLX attribute access: {node.value.id}.{node.attr}")

        # 3. Device guard accepts pure CPU / Accelerate BLAS and rejects mx.cpu / ANE / CoreML / GPU
        assert validate_coprocessor_safe_device("cpu") == "cpu"
        assert validate_coprocessor_safe_device("numpy") == "cpu"
        assert validate_coprocessor_safe_device("accelerate") == "cpu"
        for forbidden_dev in ("mx.cpu", "ane", "coreml", "gpu", "mlx"):
            with pytest.raises(ValueError, match="co-processor-safe"):
                validate_coprocessor_safe_device(forbidden_dev)

        # 4. Pure CPU NumPy offline index build + search runs with zero MLX involvement
        embedder = HashingFallbackEmbedder(dim=384)
        docs = [
            CorpusDoc(
                doc_id="pg-port",
                domain="net",
                title="PostgreSQL TCP Port",
                text="PostgreSQL listens on default TCP port 5432.",
            )
        ]
        idx = OfflineSSDRAGIndex.build_and_save(tmp_path / "safe_rag", docs=docs, embedder=embedder)
        res = idx.search("PostgreSQL default TCP port 5432", min_dense_sim=0.3, min_bm25=0.1, bm25_dense_floor=0.1)
        assert res.has_evidence is True
        assert "5432" in res.evidence_block
