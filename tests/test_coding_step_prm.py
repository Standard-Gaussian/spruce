"""Unit tests for the §8 Execution-Aware Coding Step-Verifier / PRM (`coding_step_prm.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sg_infer.harness.coding_step_prm import (
    DEFAULT_PRM_MODEL_DIR,
    DEFAULT_PRM_TIEBREAKER_MODEL_DIR,
    BranchTrace,
    CodingStepPRM,
    TurnSnapshot,
    build_coding_step_digest,
    check_fast_kill_guard,
    discover_coding_prm_checkpoints,
    discover_local_prm_model,
    extract_execution_features,
    heuristic_branch_score,
    is_valid_prm_checkpoint_dir,
)


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text == " PASS":
            return [42]
        if text == " FAIL":
            return [99]
        return list(range(1, min(600, max(2, len(text) // 4))))


class _MockMetalEngine:
    """Simulates `NativeMetalEngine.prefill_with_prefix_reuse` with real longest-common-prefix tracking."""

    def __init__(self, margin_fn: Any) -> None:
        self.tokenizer = _MockTokenizer()
        self.vocab_size = 128
        self._last_prompt = ""
        self._margin_fn = margin_fn
        self.calls: list[dict[str, Any]] = []

    def prefill_with_prefix_reuse(
        self, prompt: str, *, return_logits: bool = False
    ) -> tuple[int, np.ndarray | None, int]:
        # Compute shared prefix chars -> simulated reused tokens
        common = 0
        for a, b in zip(self._last_prompt, prompt):
            if a != b:
                break
            common += 1
        reused_toks = common // 4
        self._last_prompt = prompt
        logits = np.zeros(self.vocab_size, dtype=np.float32)
        margin = float(self._margin_fn(prompt))
        logits[42] = margin
        logits[99] = 0.0
        self.calls.append({"reused": reused_toks, "len": len(prompt), "margin": margin})
        return 42 if margin >= 0 else 99, (logits if return_logits else None), reused_toks


def _good_branch(bid: str = "b1") -> BranchTrace:
    return BranchTrace(
        branch_id=bid,
        turns=(
            TurnSnapshot(1, "read_symbol", "pkg/engine.py:TTLCache", "class TTLCache: ...", 0),
            TurnSnapshot(
                2,
                "edit_hunk",
                "pkg/engine.py (+6/-2)",
                "APPLIED pkg/engine.py",
                0,
                files_edited=("pkg/engine.py",),
            ),
            TurnSnapshot(
                3,
                "run_scoped_tests",
                "pytest -q",
                json.dumps({"passed": True, "exit_code": 0, "passed_count": 4, "failed_count": 0, "error_count": 0}),
                0,
            ),
        ),
        current_diff="--- a/pkg/engine.py\n+++ b/pkg/engine.py\n@@ -1,2 +1,4 @@\n+self._purge(now)\n+self._store.move_to_end(key)\n",
        modified_files=("pkg/engine.py",),
        ast_valid_override=True,
    )


def _looping_bad_branch(bid: str = "b2") -> BranchTrace:
    return BranchTrace(
        branch_id=bid,
        turns=(
            TurnSnapshot(1, "bash", "grep -rn foo .", "output of your last command was too long", 1, output_truncated=True),
            TurnSnapshot(2, "bash", "grep -rn foo .", "AssertionError: expected 1 got 2", 1),
            TurnSnapshot(3, "bash", "grep -rn foo .", "AssertionError: expected 1 got 2", 1),
            TurnSnapshot(4, "bash", "grep -rn foo .", "AssertionError: expected 1 got 2", 1),
            TurnSnapshot(5, "bash", "grep -rn foo .", "AssertionError: expected 1 got 2", 1),
        ),
        current_diff="",
        ast_valid_override=True,
    )


def test_execution_features_and_fast_kill(tmp_path: Path) -> None:
    good = _good_branch()
    fg = extract_execution_features(good)
    assert fg.nonempty_diff == 1
    assert fg.ast_all_valid == 1
    assert fg.test_run_after_last_edit == 1
    assert fg.last_test_passed == 1
    assert fg.pytest_passed == 4
    assert fg.test_files_touched == 0
    assert fg.to_vector().shape == (22,)
    assert check_fast_kill_guard(fg, turn=5)[0] is False

    bad = _looping_bad_branch()
    fb = extract_execution_features(bad)
    assert fb.nonempty_diff == 0
    assert fb.traceback_repeat_count == 4
    assert fb.consecutive_retry_streak >= 3
    assert fb.command_repeat_jaccard >= 0.9
    fk, reasons = check_fast_kill_guard(fb, turn=5)
    assert fk is True
    assert "zero_edit_retry_loop" in reasons

    # Live worktree AST check detects SyntaxError
    broken_py = tmp_path / "pkg" / "broken.py"
    broken_py.parent.mkdir(parents=True)
    broken_py.write_text("def f(:\n  pass\n", encoding="utf-8")
    br_ast = BranchTrace(
        branch_id="b_ast",
        turns=(TurnSnapshot(1, "edit_hunk", "pkg/broken.py", "APPLIED", 0, files_edited=("pkg/broken.py",)),),
        current_diff="--- a/pkg/broken.py\n+++ b/pkg/broken.py\n+def f(:\n",
        worktree_path=str(tmp_path),
    )
    assert extract_execution_features(br_ast).ast_all_valid == 0


def test_from_swe_messages_parses_swe_search_transcript() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "## Issue\nFix bug"},
        {
            "role": "assistant",
            "content": "Checking code",
            "tool_calls": [
                {"id": "tc1", "type": "function", "function": {"name": "edit_hunk", "arguments": json.dumps({"path": "pkg/a.py", "old_str": "x", "new_str": "y"})}}
            ],
        },
        {"role": "tool", "name": "edit_hunk", "tool_call_id": "tc1", "content": "APPLIED pkg/a.py (+1/-1)"},
        {
            "role": "assistant",
            "content": "Running tests",
            "tool_calls": [
                {"id": "tc2", "type": "function", "function": {"name": "run_scoped_tests", "arguments": json.dumps({"test_cmd": "pytest -q"})}}
            ],
        },
        {
            "role": "tool",
            "name": "run_scoped_tests",
            "tool_call_id": "tc2",
            "content": json.dumps({"passed": True, "exit_code": 0, "passed_count": 3, "failed_count": 0, "error_count": 0, "timed_out": False}),
        },
        {"role": "assistant", "content": "Forgot tool call here"},
    ]
    br = BranchTrace.from_swe_messages("b1_t00", msgs, current_diff="--- a/pkg/a.py\n+++ b/pkg/a.py\n-x\n+y\n")
    assert len(br.turns) == 3
    assert br.turns[0].files_edited == ("pkg/a.py",)
    assert br.turns[1].passed_count == 3
    assert br.turns[2].format_error is True
    feat = extract_execution_features(br)
    assert feat.edits_count == 1
    assert feat.test_run_after_last_edit == 1
    assert feat.format_error_streak == 1


def test_digest_block0_shared_and_bounded() -> None:
    issue = "Fix TTL cache eviction bug. " * 40
    rmap = "- pkg/engine.py: TTLCache\n" * 30
    b0_a, delta_a, _ = build_coding_step_digest(issue, rmap, _good_branch("b1"))
    b0_b, delta_b, _ = build_coding_step_digest(issue, rmap, _looping_bad_branch("b2"))
    assert b0_a == b0_b
    assert len(b0_a) <= 1200
    assert len(delta_a) <= 1200
    assert delta_a.endswith("<|im_start|>assistant\nVerdict:")
    assert delta_a != delta_b


def test_sg_metal_shared_prefix_reuse_and_turn5_pruning() -> None:
    def _margin_fn(prompt: str) -> float:
        return 2.5 if "move_to_end" in prompt else -2.2

    mock_eng = _MockMetalEngine(_margin_fn)
    prm = CodingStepPRM(metal_engine=mock_eng, tau_prune=0.40, delta_margin=0.15)
    warm_ms = prm.warm_issue_prefix("Fix TTLCache eviction", "- pkg/engine.py: TTLCache")
    assert warm_ms >= 0.0

    branches = [
        _good_branch("b1_win"),
        _looping_bad_branch("b2_loop"),
        BranchTrace(
            branch_id="b3_weak",
            turns=(
                TurnSnapshot(1, "read_file", "pkg/engine.py", "code", 0),
                TurnSnapshot(5, "run_tests", "pytest", "2 failed, 1 passed\nAssertionError: wrong", 1),
            ),
            current_diff="--- a/pkg/engine.py\n+++ b/pkg/engine.py\n+pass\n",
            ast_valid_override=True,
        ),
        BranchTrace(
            branch_id="b4_fmt",
            turns=tuple(
                TurnSnapshot(i, "format_error", "missing", "FORMAT_ERROR", 2, format_error=True)
                for i in range(1, 6)
            ),
            current_diff="",
            ast_valid_override=True,
        ),
    ]
    dec = prm.prune_worktree_branches("Fix TTLCache eviction", "- pkg/engine.py: TTLCache", branches, turn=5, keep_min=1, keep_max=2)
    assert dec.surviving_ids[0] == "b1_win"
    assert "b2_loop" in dec.pruned_ids
    assert "b4_fmt" in dec.pruned_ids
    # Both non-fast-killed Metal calls (`b1_win`, `b3_weak`) reuse warmed Block-0 prefix!
    assert len(mock_eng.calls) == 3
    assert mock_eng.calls[1]["reused"] > 40
    assert mock_eng.calls[2]["reused"] > 40


def test_never_prunes_all_branches_even_if_all_fast_killed() -> None:
    prm = CodingStepPRM(backend="heuristic")
    dec = prm.prune_worktree_branches(
        "Fix bug",
        "- a.py",
        [_looping_bad_branch("b1"), _looping_bad_branch("b2")],
        turn=5,
        keep_min=1,
        keep_max=2,
    )
    assert len(dec.surviving_ids) == 1
    assert len(dec.pruned_ids) == 1


def test_calibrated_multihead_fusion_and_sequential_hook(tmp_path: Path) -> None:
    cal = {
        "schema": "attc_coding_prm_calibrator_v1",
        "tau_prune": 0.45,
        "delta_margin": 0.20,
        "head_resolve": {"mean": [0.0] * 23, "std": [1.0] * 23, "weights": [1.5] + [0.0] * 22, "bias": 0.0},
        "head_progress": {"mean": [0.0] * 23, "std": [1.0] * 23, "weights": [1.0] + [0.0] * 22, "bias": 0.0},
        "head_fatal_loop": {"mean": [0.0] * 23, "std": [1.0] * 23, "weights": [-1.2] + [0.0] * 22, "bias": 0.0},
    }
    cal_p = tmp_path / "calibrator_q4.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")

    mock_eng = _MockMetalEngine(lambda p: 2.0 if "move_to_end" in p else -2.0)
    prm = CodingStepPRM(metal_engine=mock_eng, calibrator_path=cal_p)
    s_good = prm.score_branch("Fix bug", "- a.py", _good_branch("b1"))
    assert s_good.p_resolve > 0.90
    assert s_good.p_fatal_loop < 0.15

    chk = prm.should_prune_single_branch(
        "Fix bug",
        "- a.py",
        BranchTrace(branch_id="b2", turns=(TurnSnapshot(5, "run_tests", "pytest", "1 failed", 1),), current_diff="+x"),
        best_seen_p=s_good.p_resolve,
        turn=5,
    )
    assert chk.should_prune is True
    assert prm.stats()["total_checks"] == 2


def test_discover_coding_prm_checkpoints(tmp_path: Path) -> None:
    ckpt = tmp_path / "coding-step-prm-qwen3-1.7b-q4"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "calibrator_q4.json").write_text("{}", encoding="utf-8")
    found = discover_coding_prm_checkpoints([tmp_path])
    assert len(found) == 1
    assert found[0]["name"] == "coding-step-prm-qwen3-1.7b-q4"
    assert found[0]["calibrator_path"] == str((ckpt / "calibrator_q4.json").resolve())
    p_res, p_prog, p_loop = heuristic_branch_score(extract_execution_features(_good_branch()))
    assert 0.0 < p_res <= 1.0 and 0.0 <= p_prog <= 1.0 and 0.0 <= p_loop <= 1.0


def test_discover_local_prm_model_env_override_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_PRM_MODEL_DIR.name == "coding-step-prm-qwen3-1.7b-q4"
    assert DEFAULT_PRM_TIEBREAKER_MODEL_DIR.name == "coding-step-prm-qwen3-4b-q4"

    fast_dir = tmp_path / "fast-1.7b-q4"
    fast_dir.mkdir()
    (fast_dir / "config.json").write_text("{}", encoding="utf-8")
    # Missing .safetensors -> invalid
    assert is_valid_prm_checkpoint_dir(fast_dir) is False
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(fast_dir))
    assert discover_local_prm_model("fast") is None

    # Adding .safetensors -> valid
    (fast_dir / "model.safetensors").write_bytes(b"fake")
    assert is_valid_prm_checkpoint_dir(fast_dir) is True
    assert discover_local_prm_model("fast") == fast_dir.resolve()

    # Tiebreaker with sharded safetensors
    tb_dir = tmp_path / "tb-4b-q4"
    tb_dir.mkdir()
    (tb_dir / "config.json").write_text("{}", encoding="utf-8")
    (tb_dir / "model-00001-of-00002.safetensors").write_bytes(b"fake")
    monkeypatch.setenv("SPRUCE_PRM_TIEBREAKER_MODEL_DIR", str(tb_dir))
    assert discover_local_prm_model("tiebreaker") == tb_dir.resolve()

    # Missing config.json -> invalid
    no_cfg = tmp_path / "no-cfg"
    no_cfg.mkdir()
    (no_cfg / "model.safetensors").write_bytes(b"fake")
    monkeypatch.setenv("SPRUCE_PRM_TIEBREAKER_MODEL_DIR", str(no_cfg))
    assert discover_local_prm_model("tiebreaker") is None

    # Nonexistent path & empty env var -> None
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(tmp_path / "missing"))
    assert discover_local_prm_model("fast") is None
    # CodingStepPRM(model_path="auto") gracefully falls back to heuristic when missing
    prm_missing = CodingStepPRM(model_path="auto", backend="auto")
    assert prm_missing.backend == "heuristic"
    assert prm_missing.model_path is None

    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", "")
    assert discover_local_prm_model("fast") is None

    # Explicit heuristic ignores valid checkpoint without touching Metal
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(fast_dir))
    prm_heur = CodingStepPRM(model_path="auto", backend="heuristic")
    assert prm_heur.backend == "heuristic"
    assert prm_heur.model_path is None

    with pytest.raises(ValueError, match="Unknown PRM model kind"):
        discover_local_prm_model("invalid")  # type: ignore[arg-type]


def test_rank_candidates_orders_by_p_resolve_and_reuses_prefix() -> None:
    def _margin_fn(prompt: str) -> float:
        return 3.0 if "move_to_end" in prompt else 0.2

    mock_eng = _MockMetalEngine(_margin_fn)
    prm = CodingStepPRM(metal_engine=mock_eng)
    c_weak = BranchTrace(
        branch_id="b_hack",
        turns=(
            TurnSnapshot(1, "edit_hunk", "pkg/engine.py", "APPLIED", 0, files_edited=("pkg/engine.py",)),
            TurnSnapshot(2, "run_scoped_tests", "pytest -q", '{"passed": true, "exit_code": 0, "passed_count": 4, "failed_count": 0, "error_count": 0}', 0),
        ),
        current_diff="--- a/pkg/engine.py\n+++ b/pkg/engine.py\n+return 0\n",
        modified_files=("pkg/engine.py",),
        ast_valid_override=True,
    )
    c_strong = _good_branch("b_clean")
    ranked = prm.rank_candidates("Fix TTLCache eviction", "- pkg/engine.py", [c_weak, c_strong], turn=2)
    assert [s.branch_id for s in ranked] == ["b_clean", "b_hack"]
    assert ranked[0].p_resolve > ranked[1].p_resolve
    # 1 warm prefix call + 2 candidate calls with shared prefix reuse
    assert len(mock_eng.calls) == 3
    assert mock_eng.calls[1]["reused"] > 40
    assert mock_eng.calls[2]["reused"] > 40
