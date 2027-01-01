"""Thorough unit tests for prefix-locked context, compaction, bounded memory, FTS5 search, and skills."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
import yaml

from sg_infer.engine.grammar.compiler import normalize_tools
from sg_infer.engine.grammar.evaluator import validate_tool_call_schema
from sg_infer.harness.memory_skills import (
    BoundedMemoryStore,
    MemoryBudgetError,
    SessionSearchIndex,
    SkillLibrary,
    build_memory_skill_tools,
)
from sg_infer.harness.prefix_context import (
    PrefixLockedSession,
    PrefixPreservingCompactor,
    count_shared_prefix_blocks,
    estimate_prefix_reuse_rate,
    group_into_turns,
)
from sg_infer.server.prefix_cache import RadixPrefixCache, compute_block_hashes
from sg_infer.types import ToolCallResult


def _make_rich_system_prompt() -> str:
    """Build a realistic multi-block agent system prompt (>1,024 tokens) for prefix-cache tests."""
    rules = "\n".join(
        f"- Invariant {i:02d}: Operate deterministically inside the Apple Silicon macOS workspace; "
        f"inspect exact source lines via read-only tools before modifying code, verify MLX unified "
        f"memory constraints, and cite exact file paths, function symbols, and measured cache hit rates."
        for i in range(1, 32)
    )
    return (
        "You are sg-harness, an Apple Silicon M5-native software engineering agent running locally "
        "over MLX and RadixPrefixCache with 256-token cumulative SHA-256 block hashing.\n\n"
        f"Operating rules:\n{rules}"
    )


def _make_sample_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read UTF-8 file contents from the local workspace with optional line bounds.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute path to file."},
                        "start_line": {"type": "integer", "description": "1-indexed inclusive start line."},
                        "end_line": {"type": "integer", "description": "1-indexed inclusive end line."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace files for a regular expression pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Regular expression pattern."},
                        "path": {"type": "string", "description": "File or directory to search."},
                    },
                    "required": ["pattern", "path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_pytest",
                "description": "Run a targeted pytest module inside the local virtual environment.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "Relative pytest path."},
                    },
                    "required": ["target"],
                },
            },
        },
    ]


def _make_dummy_kv_blocks(num_blocks: int) -> list[list[tuple[mx.array, mx.array]]]:
    """Minimal real MLX KV block payloads for exercising RadixPrefixCache."""
    return [[(mx.zeros((1, 1, 1, 1), dtype=mx.float16), mx.zeros((1, 1, 1, 1), dtype=mx.float16))] for _ in range(num_blocks)]


# ---------------------------------------------------------------------------
# 1. PrefixLockedSession: 15-turn invariant & >90% exact 256-token block reuse
# ---------------------------------------------------------------------------


def test_prefix_locked_session_15_turns_and_gt_90_reuse() -> None:
    system_prompt = _make_rich_system_prompt()
    tools = _make_sample_tools()
    pinned_memory = (
        "## USER.md\n- Prefers concise technical explanations and zero CUDA dependencies.\n\n"
        "## MEMORY.md\n- Local inference server runs at http://127.0.0.1:8080/v1 using MLX.\n"
        "- Prefix KV cache uses 256-token cumulative SHA-256 block hashes."
    )

    session = PrefixLockedSession(
        system_prompt=system_prompt,
        tools=tools,
        pinned_memory=pinned_memory,
        block_size=256,
    )
    initial_sha = session.prefix_sha256
    initial_prefix_blocks = session.prefix_block_hashes
    assert len(initial_prefix_blocks) >= 6, f"Expected >=6 frozen prefix blocks, got {len(initial_prefix_blocks)}"

    # Tool-order and key-order determinism check: shuffled tools produce identical prefix_sha256!
    shuffled_tools = list(reversed(tools))
    reordered_session = PrefixLockedSession(
        system_prompt=system_prompt,
        tools=shuffled_tools,
        pinned_memory=pinned_memory,
        block_size=256,
    )
    assert reordered_session.prefix_sha256 == initial_sha
    assert reordered_session.prefix_block_hashes == initial_prefix_blocks

    # Immutability guards: mutating returned tools/history or appending system role must fail safely.
    tools_copy = session.tools
    tools_copy.clear()
    assert len(session.tools) == len(tools)
    with pytest.raises(ValueError, match="strictly immutable"):
        session.append_message({"role": "system", "content": "Injected dynamic timestamp!"})

    # Exercise 15 multi-turn exchanges with dynamic per-turn hints & shifting reasoning_effort.
    cache = RadixPrefixCache(block_size=256, cold_dir=None)
    efforts = ["low", "medium", "high", "xhigh"]
    reuse_rates: list[float] = []
    cache_hit_rates: list[float] = []
    prev_tokens: list[int] | None = None

    for turn in range(1, 16):
        effort = efforts[(turn - 1) % len(efforts)]
        hint = f"turn={turn} ts=2026-12-21T23:{turn:02d}:00Z cwd=/workspace/sg-infer"
        session.append_user(
            f"Turn {turn:02d}: Check module segment {turn} and confirm prefix block stability.",
            turn_hint=hint,
        )

        tokens = session.tokenize_prompt(reasoning_effort=effort)
        metrics = session.record_turn_snapshot(reasoning_effort=effort)

        # Invariant 1: prefix_sha256 and frozen Blocks 0..P-1 NEVER change across all 15 turns!
        assert session.prefix_sha256 == initial_sha
        assert metrics.prefix_sha256 == initial_sha
        assert metrics.immutable_prefix_intact is True
        assert session.verify_prefix_invariant(reasoning_effort=effort) is True

        # Verify against real RadixPrefixCache (match before inserting new blocks).
        match = cache.match_prefix(tokens)
        n_full_blocks = len(tokens) // 256
        if prev_tokens is not None:
            exact_reuse = estimate_prefix_reuse_rate(prev_tokens, tokens, block_size=256)
            assert exact_reuse == pytest.approx(metrics.reuse_rate, abs=1e-9)
            reuse_rates.append(exact_reuse)
            cache_hit_rates.append(match.hit_rate)
            # Match rate from real RadixPrefixCache must match or exceed consecutive turn reuse.
            assert match.hit_rate >= exact_reuse - 1e-9

        cache.insert_prefix(tokens, _make_dummy_kv_blocks(n_full_blocks))
        prev_tokens = tokens

        # Append compact assistant reply + tool call/result before next turn.
        session.append_assistant(
            f"Verified segment {turn:02d}: prefix intact.",
            tool_calls=[
                {
                    "id": f"call_{turn:02d}",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": f"/workspace/sg-infer/seg_{turn:02d}.py"},
                    },
                }
            ],
        )
        session.append_tool_result(
            tool_call_id=f"call_{turn:02d}",
            name="read_file",
            content=f"def seg_{turn:02d}(): return {turn}",
        )
        session.append_assistant(f"Segment {turn:02d} confirmed clean.")

    assert len(reuse_rates) == 14  # Turns 2..15
    mean_reuse = sum(reuse_rates) / len(reuse_rates)
    mean_cache_hit = sum(cache_hit_rates) / len(cache_hit_rates)
    assert mean_reuse > 0.90, f"Expected mean reuse > 90% across turns 2..15, got {mean_reuse:.4f}"
    assert mean_cache_hit > 0.90, f"Expected RadixPrefixCache hit > 90%, got {mean_cache_hit:.4f}"
    assert min(reuse_rates) > 0.85, f"Unexpected dip in reuse rate: min={min(reuse_rates):.4f}"


# ---------------------------------------------------------------------------
# 2. PrefixLockedSession.fork_subagent(): CoW isolation & >90% Turn 1 hit rate
# ---------------------------------------------------------------------------


def test_fork_subagent_shares_100_percent_cached_prefix_blocks_and_cow_isolation() -> None:
    parent = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        pinned_memory="## MEMORY.md\n- Use Apple Silicon MLX native execution exclusively.",
        block_size=256,
    )

    # Warm parent over 5 turns and populate RadixPrefixCache.
    cache = RadixPrefixCache(block_size=256, cold_dir=None)
    for t in range(1, 6):
        parent.append_user(
            f"Parent turn {t}: Analyze prefix cache eviction policy for block tier {t} "
            f"and confirm zstd NVMe spillover respects disk safety guards."
        )
        parent.append_assistant(
            f"Completed analysis of tier {t}: LRU eviction transfers hot RAM blocks cleanly "
            f"to zstd-compressed NVMe SSD while keeping cumulative SHA-256 hashes invariant."
        )

    parent_tokens = parent.tokenize_prompt()
    parent_hashes = compute_block_hashes(parent_tokens, block_size=256)
    assert len(parent_hashes) >= 10
    cache.insert_prefix(parent_tokens, _make_dummy_kv_blocks(len(parent_hashes)))

    # Fork read-only research subagent.
    child = parent.fork_subagent(
        task_prompt="Audit all callers of compute_block_hashes across sg_infer/server.",
        read_only_note="Read-only research subagent: never write files; return file paths & line numbers.",
    )

    assert child.parent_session_id == parent.session_id
    assert child.prefix_sha256 == parent.prefix_sha256
    assert child.prefix_block_hashes == parent.prefix_block_hashes
    assert child.verify_prefix_invariant() is True

    child_turn1_tokens = child.tokenize_prompt()
    child_turn1_hashes = compute_block_hashes(child_turn1_tokens, block_size=256)

    # Child MUST share 100% of parent's complete cached prefix blocks 0..K!
    shared_blocks = count_shared_prefix_blocks(parent_tokens, child_turn1_tokens, block_size=256)
    assert shared_blocks == len(parent_hashes)
    assert child_turn1_hashes[: len(parent_hashes)] == parent_hashes

    # Real RadixPrefixCache Turn 1 hit rate MUST be > 90%!
    sub_match = cache.match_prefix(child_turn1_tokens)
    turn1_reuse = estimate_prefix_reuse_rate(parent_tokens, child_turn1_tokens, block_size=256)
    assert sub_match.matched_tokens == len(parent_hashes) * 256
    assert sub_match.hit_rate > 0.90, f"Expected subagent Turn 1 hit > 90%, got {sub_match.hit_rate:.4f}"
    assert turn1_reuse > 0.90

    # Verify Copy-on-Write isolation between parent and child.
    parent_hist_len_before = len(parent.history)
    child_hist_len_before = len(child.history)
    child.append_assistant("Found 4 callers in prefix_cache.py and app.py.")
    assert len(parent.history) == parent_hist_len_before
    parent.append_user("Parent continues independently on next task.")
    assert len(child.history) == child_hist_len_before + 1

    # Also verify prefix-only fork (include_history=False) shares 100% of frozen prefix Blocks 0..P-1.
    clean_child = parent.fork_subagent(
        task_prompt="Summarize available tools.",
        include_history=False,
    )
    assert clean_child.prefix_sha256 == parent.prefix_sha256
    clean_hashes = clean_child.compute_prompt_block_hashes()
    assert tuple(clean_hashes[: len(parent.prefix_block_hashes)]) == parent.prefix_block_hashes


# ---------------------------------------------------------------------------
# 3. PrefixPreservingCompactor: 20-turn bloated tool-output conversation
# ---------------------------------------------------------------------------


def test_prefix_preserving_compactor_20_turn_bloated_conversation() -> None:
    session = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        pinned_memory="## MEMORY.md\n- Keep Block 0..P immutable during compaction.",
        block_size=256,
    )
    frozen_sha = session.prefix_sha256
    frozen_blocks = session.prefix_block_hashes
    assert len(frozen_blocks) >= 6

    # Build a 20-turn conversation with bloated tool outputs (~300+ tokens per tool result).
    for t in range(1, 21):
        session.append_user(f"Turn {t:02d}: Inspect bulky build trace for target module_{t:02d}.")
        session.append_assistant(
            f"Reading build trace for module_{t:02d}.",
            tool_calls=[
                {
                    "id": f"tc_{t:02d}",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": f"/workspace/sg-infer/logs/module_{t:02d}.log"},
                    },
                }
            ],
        )
        bloated_output = "\n".join(
            f"[trace module_{t:02d} line={ln:03d}] shader_dispatch_ms=0.{ln:02d} "
            f"kv_blocks_cached={t * 4} unified_mem_gb=18.4 status=OK_VERIFIED"
            for ln in range(1, 28)
        )
        session.append_tool_result(
            tool_call_id=f"tc_{t:02d}",
            name="read_file",
            content=bloated_output,
        )
        session.append_assistant(f"Turn {t:02d} complete: module_{t:02d} verified clean.")

    pre_tokens = session.tokenize_prompt()
    pre_turns = group_into_turns(session.history, keep_recent_turns=4)
    assert len(pre_turns) == 20
    expected_recent_4_turns = pre_turns[-4:]

    # Warm RadixPrefixCache with pre-compaction blocks.
    cache = RadixPrefixCache(block_size=256, cold_dir=None)
    cache.insert_prefix(pre_tokens, _make_dummy_kv_blocks(len(pre_tokens) // 256))

    # Trigger compaction well below the bloated 20-turn token count.
    max_budget = int(len(pre_tokens) * 0.55)
    compactor = PrefixPreservingCompactor(
        max_context_tokens=max_budget,
        compaction_trigger_ratio=0.75,
        keep_recent_turns=4,
        block_size=256,
    )
    assert compactor.needs_compaction(session) is True

    result = compactor.compact(session)
    assert result.compacted is True
    assert result.stage in ("prune_tool_outputs", "summarize_turns")
    assert result.tokens_after < result.tokens_before
    assert result.tokens_after <= max_budget
    assert result.turns_kept_verbatim == 4

    # CRITICAL INVARIANT: 100% of immutable prefix blocks (Block 0..P-1) preserved bit-for-bit!
    assert result.prefix_sha256 == frozen_sha
    assert result.immutable_prefix_blocks == len(frozen_blocks)
    assert result.immutable_prefix_blocks_preserved == len(frozen_blocks)
    assert result.immutable_prefix_preserved is True
    assert session.verify_prefix_invariant() is True

    post_tokens = session.tokenize_prompt()
    post_hashes = compute_block_hashes(post_tokens, block_size=256)
    assert tuple(post_hashes[: len(frozen_blocks)]) == frozen_blocks

    # Verify real RadixPrefixCache hits 100% of frozen prefix blocks immediately after compaction!
    post_match = cache.match_prefix(post_tokens)
    assert post_match.matched_tokens >= len(frozen_blocks) * 256

    # Verify last 4 turns are kept verbatim and no assistant(tool_calls) was split from its tool result.
    post_history = session.history
    expected_recent_msgs = [m for turn in expected_recent_4_turns for m in turn]
    assert post_history[-len(expected_recent_msgs) :] == expected_recent_msgs
    for idx, msg in enumerate(post_history):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            assert idx + 1 < len(post_history) and post_history[idx + 1].get("role") == "tool"

    # Verify immediate prefix re-stabilization on Turn 21 (>90% reuse rate against post-compaction cache!).
    cache.insert_prefix(post_tokens, _make_dummy_kv_blocks(len(post_tokens) // 256))
    session.append_user("Turn 21: Confirm post-compaction prefix re-stabilization.")
    turn21_tokens = session.tokenize_prompt()
    turn21_reuse = compactor.estimate_prefix_reuse_rate(
        post_tokens, turn21_tokens, block_size=256
    )
    turn21_match = cache.match_prefix(turn21_tokens)
    assert turn21_reuse > 0.90, f"Expected Turn 21 re-stabilized reuse > 90%, got {turn21_reuse:.4f}"
    assert turn21_match.hit_rate > 0.90


def test_compactor_stage2_summarization_and_single_user_tool_loop() -> None:
    session = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        block_size=256,
    )
    frozen_blocks = session.prefix_block_hashes

    # Single initial user prompt followed by 12 back-to-back assistant(tool_call)->tool cycles.
    session.append_user("Investigate all 12 performance kernels sequentially.")
    for step in range(1, 13):
        session.append_assistant(
            f"Step {step:02d}: inspecting kernel_{step:02d} dispatch metrics and register pressure.",
            tool_calls=[
                {
                    "id": f"step_{step:02d}",
                    "type": "function",
                    "function": {"name": "grep_search", "arguments": {"pattern": f"kernel_{step:02d}", "path": "sg_infer"}},
                }
            ],
        )
        session.append_tool_result(
            tool_call_id=f"step_{step:02d}",
            name="grep_search",
            content=(" ".join(f"hit_{step}_{i}" for i in range(180))),
        )

    pre_tokens = session.tokenize_prompt()
    # Tight budget that forces Stage 2 turn-boundary summarization.
    compactor = PrefixPreservingCompactor(
        max_context_tokens=len(frozen_blocks) * 256 + 1800,
        compaction_trigger_ratio=0.75,
        target_tokens=len(frozen_blocks) * 256 + 1200,
        keep_recent_turns=4,
        block_size=256,
    )
    res = compactor.compact(session)
    assert res.compacted is True
    assert res.stage == "summarize_turns"
    assert res.immutable_prefix_preserved is True
    assert res.tokens_after < len(pre_tokens)
    assert any("<compacted_history" in str(m.get("content", "")) for m in session.history)


def test_compactor_stage1_prunes_only_bulky_tool_outputs_when_sufficient() -> None:
    session = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        block_size=256,
    )
    frozen_blocks = session.prefix_block_hashes
    for t in range(1, 9):
        session.append_user(f"Turn {t}: read log {t}.")
        session.append_assistant(
            f"Reading log {t}.",
            tool_calls=[
                {
                    "id": f"s1_{t}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": f"/tmp/log_{t}.txt"}},
                }
            ],
        )
        session.append_tool_result(
            tool_call_id=f"s1_{t}",
            name="read_file",
            content="\n".join(f"line {i:03d}: verbose build output token_{t}_{i}" for i in range(60)),
        )
        session.append_assistant(f"Log {t} OK.")

    pre_tokens = session.tokenize_prompt()
    # Set budget high enough that Stage 1 tool-output pruning alone hits target_tokens.
    compactor = PrefixPreservingCompactor(
        max_context_tokens=int(len(pre_tokens) * 0.90),
        compaction_trigger_ratio=0.80,
        target_tokens=int(len(pre_tokens) * 0.78),
        keep_recent_turns=4,
        block_size=256,
    )
    res = compactor.compact(session)
    assert res.compacted is True
    assert res.stage == "prune_tool_outputs"
    assert res.immutable_prefix_preserved is True
    assert res.immutable_prefix_blocks_preserved == len(frozen_blocks)
    assert res.tokens_after <= compactor.target_tokens
    assert any("[compacted tool_output" in str(m.get("content", "")) for m in session.history)


# ---------------------------------------------------------------------------
# 4. BoundedMemoryStore: strict budgets, atomic writes, KV-prefix isolation
# ---------------------------------------------------------------------------


def test_bounded_memory_store_budgets_atomicity_and_kv_prefix_isolation(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memory"
    store = BoundedMemoryStore(
        mem_dir,
        max_memory_chars=240,
        max_user_chars=140,
        overflow_policy="prune_oldest",
    )

    r1 = store.append_memory("Apple Silicon M5 Pro unified memory bandwidth is 307 GB/s.", category="hardware")
    r2 = store.append_memory("Always run pytest via /workspace/sg-infer/.venv/bin/python.", category="tooling")
    u1 = store.append_memory("Prefers concise verified metrics.", target="user")

    assert r1.chars_used <= 240
    assert r2.chars_used <= 240
    assert u1.chars_used <= 140
    assert store.memory_path.exists() and store.user_path.exists()
    # No stray atomic temp files left behind.
    assert not list(mem_dir.glob("*.tmp"))

    # Deduplication check.
    dup = store.append_memory("Prefers concise verified metrics.", target="user")
    assert dup.deduplicated is True

    # Freeze snapshot ONCE at session start.
    frozen_snap = store.snapshot_for_prefix()
    session = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        pinned_memory=frozen_snap,
        block_size=256,
    )
    sha_before = session.prefix_sha256
    blocks_before = session.prefix_block_hashes
    prompt_before = session.render_prompt()

    # Append multiple entries mid-session until oldest entries must be pruned under 240-char cap.
    pruned_total = 0
    for idx in range(1, 8):
        res = store.append_memory(
            f"Mid-session discovery {idx}: keep block hashes cumulative and immutable.",
            category="kv",
        )
        pruned_total += res.pruned_count
        assert res.chars_used <= 240
        assert len(store.read_memory()) <= 240

    assert pruned_total > 0
    # Oldest entry was pruned while newest entry persisted atomically.
    reloaded = BoundedMemoryStore(mem_dir, max_memory_chars=240, max_user_chars=140)
    assert "Mid-session discovery 7" in reloaded.read_memory()
    assert "307 GB/s" not in reloaded.read_memory()

    # CRITICAL INVARIANT: active session KV prefix was NOT invalidated by mid-session memory edits!
    assert session.prefix_sha256 == sha_before
    assert session.prefix_block_hashes == blocks_before
    assert session.render_prompt() == prompt_before
    assert session.verify_prefix_invariant() is True

    # Future session DOES pick up the newly persisted bounded memory!
    future_session = PrefixLockedSession(
        system_prompt=_make_rich_system_prompt(),
        tools=_make_sample_tools(),
        pinned_memory=reloaded.snapshot_for_prefix(),
        block_size=256,
    )
    assert future_session.prefix_sha256 != sha_before
    assert "Mid-session discovery 7" in future_session.pinned_memory

    # Strict reject policy raises clean MemoryBudgetError without corrupting existing file.
    reject_store = BoundedMemoryStore(
        mem_dir,
        max_memory_chars=180,
        max_user_chars=100,
        overflow_policy="reject",
    )
    reject_store.write_user("- Short user preference.")
    before_user = reject_store.read_user()
    with pytest.raises(MemoryBudgetError) as exc_info:
        reject_store.append_memory("X" * 120, target="user")
    assert exc_info.value.target == "user"
    assert exc_info.value.max_chars == 100
    assert reject_store.read_user() == before_user

    # Single entry exceeding entire budget raises MemoryBudgetError even under prune_oldest.
    with pytest.raises(MemoryBudgetError):
        store.append_memory("Y" * 300, target="memory")

    # Token budget enforcement check.
    tok_store = BoundedMemoryStore(
        tmp_path / "tok_mem",
        max_memory_chars=4000,
        max_memory_tokens=18,
        overflow_policy="reject",
    )
    with pytest.raises(MemoryBudgetError):
        tok_store.append_memory(
            "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
        )


# ---------------------------------------------------------------------------
# 5. SessionSearchIndex: SQLite FTS5 BM25 retrieval across 30 indexed turns
# ---------------------------------------------------------------------------


def test_session_search_index_fts5_bm25_over_30_turns(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions_fts5.sqlite3"
    corpus: list[tuple[str, int, str, str, list[dict[str, Any]] | None, str, list[str]]] = []

    topics = [
        (
            "sess_metal",
            "metal_nax",
            "Tuned Metal 4 NAX SIMD matrix multiply tile sizes for Apple Silicon M5 Pro unified memory.",
            "Optimized tile_m=64 tile_n=64 register blocking to reach 84% memory bandwidth utilization.",
            ["metal", "nax", "simd", "m5"],
        ),
        (
            "sess_turboquant",
            "turboquant_kv",
            "Implemented TurboQuant 3-bit orthogonal Hadamard rotation for KV cache compression.",
            "Verified cosine similarity >0.996 with 4.2x KV footprint reduction on MLX.",
            ["turboquant", "hadamard", "kv_cache"],
        ),
        (
            "sess_prefix",
            "radix_prefix_ssd",
            "Fixed RadixPrefixCache Tier-2 zstd NVMe SSD spillover preserving bfloat16 via uint16 view.",
            "Enforced disk_free_gib safety reserve and LRU SSD eviction under 256-token cumulative SHA-256.",
            ["radix", "zstd", "bfloat16", "nvme"],
        ),
        (
            "sess_grammar",
            "llguidance_atem",
            "Compiled LLGuidance CFG grammar masks for XML_ATEM and Hermes JSON tool calling dialects.",
            "Zero-overhead lazy grammar activation triggered only after <tool_call> sentinel token.",
            ["llguidance", "grammar", "xml_atem"],
        ),
        (
            "sess_streaming",
            "fastapi_sse",
            "Debugged FastAPI OpenAI SSE streaming tool_calls deltas and Anthropic thinking content blocks.",
            "Confirmed deterministic reasoning_effort suffix placement preserves >92% prefix hit rate.",
            ["fastapi", "sse", "streaming", "anthropic"],
        ),
    ]

    # Build 30 distinct indexed turns across 5 sessions (6 turns per session).
    for sess_id, tool_name, core_text, solution, tags in topics:
        for turn_idx in range(6):
            role = ["user", "assistant", "tool", "assistant", "user", "assistant"][turn_idx]
            tc = (
                [{"function": {"name": tool_name, "arguments": {"step": turn_idx}}}]
                if role == "assistant" and turn_idx == 1
                else None
            )
            body = (
                f"{core_text} Detailed observation step={turn_idx}."
                if turn_idx in (1, 5)
                else f"Routine verification note step={turn_idx} for {sess_id}."
            )
            corpus.append(
                (
                    sess_id,
                    turn_idx,
                    role,
                    body,
                    tc,
                    solution if turn_idx == 5 else "",
                    tags if turn_idx in (1, 5) else ["routine"],
                )
            )

    assert len(corpus) == 30

    with SessionSearchIndex(db_path) as idx:
        for sess_id, turn_idx, role, content, tc, sol, tags in corpus:
            idx.index_turn(
                session_id=sess_id,
                turn_index=turn_idx,
                role=role,
                content=content,
                tool_calls=tc,
                solution_summary=sol,
                tags=tags,
            )
        assert idx.count() == 30

    # Reopen from disk to prove SQLite persistence + FTS5 BM25 accuracy.
    with SessionSearchIndex(db_path) as idx:
        queries_expected = [
            ("bfloat16 uint16 zstd NVMe spillover?", "sess_prefix"),
            ("TurboQuant Hadamard 3-bit rotation KV compression", "sess_turboquant"),
            ("LLGuidance XML_ATEM grammar sentinel mask", "sess_grammar"),
            ("Metal NAX SIMD register blocking tile_m", "sess_metal"),
            ("FastAPI SSE streaming Anthropic thinking blocks", "sess_streaming"),
        ]
        for query, expected_session in queries_expected:
            hits = idx.search(query, limit=5)
            assert hits, f"Expected FTS5 hits for query={query!r}"
            assert hits[0].session_id == expected_session, (
                f"Query {query!r}: expected top hit {expected_session}, got {hits[0].session_id}"
            )
            # Scores strictly descending positive BM25 relevance.
            scores = [h.score for h in hits]
            assert scores == sorted(scores, reverse=True)
            assert scores[0] > 0.0

        # Verify session filter and punctuation-heavy query safety (no fts5 syntax errors).
        filtered = idx.search("prefix-cache: bfloat16/uint16 (NVMe)!", limit=3, session_id="sess_prefix")
        assert filtered and all(h.session_id == "sess_prefix" for h in filtered)

        # Verify tool_calls column is searchable.
        tool_hits = idx.search("llguidance_atem", limit=3)
        assert tool_hits and tool_hits[0].session_id == "sess_grammar"


# ---------------------------------------------------------------------------
# 6. SkillLibrary & build_memory_skill_tools: SKILL.md round-trip & schemas
# ---------------------------------------------------------------------------


def test_skill_library_roundtrip_and_memory_skill_tools_openai_schemas(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    lib = SkillLibrary(skills_dir)

    doc1 = lib.save_skill(
        name="metal-kv-profiling",
        description="Profile MLX KV cache memory bandwidth and 256-token prefix hit rates on Apple Silicon.",
        body="# Procedure\n1. Enable `/v1/telemetry`.\n2. Run 15-turn prefix benchmark.\n3. Verify MBU% and hit rate.",
        triggers=["kv cache", "memory bandwidth", "prefix hit rate"],
    )
    lib.save_skill(
        name="sqlite-fts5-tuning",
        description="Configure SQLite FTS5 porter tokenizers and BM25 column weights for agent recall.",
        body="# Procedure\n1. Enable WAL mode.\n2. Create external-content FTS5 table.\n3. Weight solution_summary=2.0.",
        triggers=["fts5", "bm25", "session search"],
    )
    lib.save_skill(
        name="grammar-debugging",
        description="Diagnose LLGuidance CFG tool-calling grammar masks and jump-forward tokens.",
        body="# Procedure\n1. Compile OpenAI tool schemas.\n2. Validate generated JSON against strict schema.",
        triggers=["llguidance", "tool grammar", "cfg mask"],
    )

    # Verify SKILL.md file format on disk has valid YAML frontmatter + body.
    assert doc1.path is not None and doc1.path.name == "SKILL.md"
    raw_disk = doc1.path.read_text(encoding="utf-8")
    assert raw_disk.startswith("---\n")
    fm_str = raw_disk.split("---\n", 2)[1]
    parsed_fm = yaml.safe_load(fm_str)
    assert parsed_fm["name"] == "metal-kv-profiling"
    assert "prefix hit rate" in parsed_fm["triggers"]

    # list_skills returns tiny compact sorted catalog (name + 1-line description only).
    catalog = lib.list_skills()
    assert [s.name for s in catalog] == [
        "grammar-debugging",
        "metal-kv-profiling",
        "sqlite-fts5-tuning",
    ]
    for item in catalog:
        d = item.to_dict()
        assert set(d.keys()) == {"name", "description"}
        assert "\n" not in d["description"]

    # match_skills ranks exact relevant skill #1 using BM25 + trigger boost.
    matched = lib.match_skills("How do I measure prefix hit rate and KV cache memory bandwidth?")
    assert matched and matched[0].name == "metal-kv-profiling"
    assert matched[0].score > (matched[1].score if len(matched) > 1 else 0.0)

    # load_skill lazily returns full markdown body.
    loaded = lib.load_skill("metal-kv-profiling")
    assert loaded.name == "metal-kv-profiling"
    assert "Run 15-turn prefix benchmark" in loaded.body
    assert "kv cache" in loaded.triggers

    with pytest.raises(KeyError):
        lib.load_skill("nonexistent-skill")

    # Test build_memory_skill_tools deterministic OpenAI schemas + handlers + grammar validator.
    mem_store = BoundedMemoryStore(tmp_path / "mem", max_memory_chars=4000, max_user_chars=2000)
    search_idx = SessionSearchIndex(tmp_path / "idx.sqlite3")
    search_idx.index_turn(
        session_id="s1",
        turn_index=0,
        role="assistant",
        content="Resolved MLX prefix cache eviction bug with atomic os.replace.",
        solution_summary="Atomic SSD persistence prevents partial .npz.zst reads.",
    )

    try:
        tool_specs = build_memory_skill_tools(mem_store, search_idx, lib)
        assert [t["name"] for t in tool_specs] == [
            "memory_append",
            "search_past_sessions",
            "skill_list",
            "skill_load",
            "skill_save",
        ]

        # Determinism: two calls produce bit-identical JSON schemas.
        tool_specs_2 = build_memory_skill_tools(mem_store, search_idx, lib)
        schemas_1 = [t["schema"] for t in tool_specs]
        schemas_2 = [t["schema"] for t in tool_specs_2]
        assert json.dumps(schemas_1, sort_keys=True) == json.dumps(schemas_2, sort_keys=True)

        # Validate every generated OpenAI schema with sg_infer's native grammar compiler & validator!
        normalized = normalize_tools(schemas_1)
        assert len(normalized) == 5

        sample_calls = [
            ToolCallResult(
                id="c1",
                name="memory_append",
                arguments={"entry": "Always keep system prefix frozen.", "target": "memory", "category": "kv"},
            ),
            ToolCallResult(
                id="c2",
                name="search_past_sessions",
                arguments={"query": "atomic SSD persistence", "limit": 3},
            ),
            ToolCallResult(id="c3", name="skill_list", arguments={"query": "fts5 bm25", "limit": 5}),
            ToolCallResult(id="c4", name="skill_load", arguments={"name": "sqlite-fts5-tuning"}),
            ToolCallResult(
                id="c5",
                name="skill_save",
                arguments={
                    "name": "prefix-audit",
                    "description": "Audit 256-token cumulative block hashes across multi-turn prompts.",
                    "body": "# Audit\nCheck compute_block_hashes across turns.",
                    "triggers": ["block hashes", "prefix audit"],
                },
            ),
        ]
        by_name = {t["name"]: t for t in tool_specs}
        for tc in sample_calls:
            is_valid, schema_errors = validate_tool_call_schema(tc, normalized)
            assert is_valid and schema_errors == [], (
                f"Schema validation failed for {tc.name}: {schema_errors}"
            )

            # Exercise handler via dict invocation AND verify clean JSON-serializable response.
            res = by_name[tc.name]["handler"](tc.arguments)
            assert res["ok"] is True, f"Tool {tc.name} failed: {res}"
            json.dumps(res)

        # Negative schema validation check: invalid enum target is rejected by schema validator.
        bad_tc = ToolCallResult(
            id="c_bad",
            name="memory_append",
            arguments={"entry": "Bad target test", "target": "invalid_file"},
        )
        bad_valid, bad_errors = validate_tool_call_schema(bad_tc, normalized)
        assert not bad_valid and bad_errors

        # Exercise kwargs invocation and clean error handling.
        list_res = by_name["skill_list"]["handler"]()
        assert list_res["ok"] is True
        assert list_res["count"] == 4  # 3 initial + prefix-audit saved above

        missing_res = by_name["skill_load"]["handler"](name="does-not-exist")
        assert missing_res["ok"] is False
        assert "available" in missing_res

        # Verify schemas plug cleanly into PrefixLockedSession with deterministic fingerprint.
        s_a = PrefixLockedSession(system_prompt="System", tools=schemas_1)
        s_b = PrefixLockedSession(system_prompt="System", tools=list(reversed(schemas_1)))
        assert s_a.prefix_sha256 == s_b.prefix_sha256
    finally:
        search_idx.close()
