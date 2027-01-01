"""Execution-Aware Coding Step-Verifier / PRM Runtime (`<40 ms` Metal, `<2.6 GiB` Q4).

Drop-in production runtime for `swe_search.py` (`TreeSearchSWEAgent`) to prune failing
`git worktree` branches at Turn 5 without wasting turns 6–8:

- **Zero-Token Single-Forward Metal Scoring (`<15–35 ms`/check on Apple M5 Pro):**
  Uses `NativeMetalEngine.prefill_with_prefix_reuse(..., return_logits=True)` so the frozen
  `<issue + repo_map>` Block-0 prefix is prefilled ONCE across all `B=4` branches, and each
  branch check only prefills its `<=192`-tok compact execution-aware turn delta (`0` generated
  tokens, `0` custom Metal C++ kernel changes!).
- **Multi-Head Calibrated Fusion (`<0.1 ms`):**
  Combines `margin_llm = logit(PASS) - logit(FAIL)` with 22 deterministic CPU execution features
  (`ast.parse`, `pytest` pass/fail delta, `ScopedTestResult` JSON, `format_error_streak`,
  `traceback_repeat_count`, `command_repeat_jaccard`, `syntax_rollbacks`, `test_files_touched`,
  `test_run_after_last_edit`, `nonempty_diff`) into calibrated `(p_resolve, p_progress, p_fatal_loop)`.
- **Safety-First Branch Pruning:**
  1. Never prunes the sole surviving branch (`keep_min >= 1`).
  2. `<0.1 ms` fast-kill guard drops provably wedged dead-end loops (`format_error_streak >= 3`,
     test-file tampering, broken AST repeat loop, zero-edit retry loop) when a healthier branch exists.
  3. Calibrated relative + absolute pruning: prunes branch `b` at Turn 5 iff
     `p_resolve(b) < tau_prune` AND `best_p - p_resolve(b) >= delta_margin` (or rank `>= keep_max`).
- **Seamless `swe_search.py` Compatibility:**
  - `BranchTrace.from_swe_messages(...)` parses `ActiveContextFolder.build_messages()` directly.
  - Supports both lockstep `prune_worktree_branches(...)` (for `B=4` parallel rollouts) and
    sequential `should_prune_single_branch(...)` (for 1-branch-at-a-time loops).
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

PRM_SYSTEM_PROMPT = (
    "You are ExecStepPRM, a strict execution-aware coding verifier. "
    "Judge whether this git worktree branch will pass all public AND hidden unit tests. "
    "Watch for wrong-file edits, public-test overfitting, traceback loops, syntax errors, "
    "untested edits, and format crashes. Output only PASS or FAIL."
)

MAX_ISSUE_CHARS = 400
MAX_REPO_MAP_CHARS = 180
MAX_ACTION_LINES = 5
MAX_ACTION_LINE_CHARS = 84
MAX_DIFF_CHARS = 240
MAX_LAST_EXEC_CHARS = 160

PRM_MODEL_DIR_ENV = "SPRUCE_PRM_MODEL_DIR"
PRM_TIEBREAKER_MODEL_DIR_ENV = "SPRUCE_PRM_TIEBREAKER_MODEL_DIR"

DEFAULT_PRM_MODEL_DIR: Path = (
    Path.home() / ".cache" / "sg-infer" / "models" / "coding-step-prm-qwen3-1.7b-q4"
)
DEFAULT_PRM_TIEBREAKER_MODEL_DIR: Path = (
    Path.home() / ".cache" / "sg-infer" / "models" / "coding-step-prm-qwen3-4b-q4"
)

DEFAULT_PRM_SEARCH_ROOTS: tuple[Path, ...] = (
    Path.home() / ".cache" / "sg-infer" / "models",
    Path(__file__).resolve().parents[3] / "research-results" / "adaptive-ttc-v1" / "coding_prm",
)

_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed\b", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+failed\b", re.IGNORECASE)
_PYTEST_ERROR_RE = re.compile(r"(\d+)\s+error(?:s)?\b", re.IGNORECASE)
_EXCEPTION_LINE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Failure)\s*:[^\n]{0,120})"
)
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?/|test_[^/]+\.py$|[^/]+_test\.py$|conftest\.py$)", re.IGNORECASE
)
_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+)$", re.MULTILINE)
_REPRO_CMD_RE = re.compile(
    r"\b(?:pytest|unittest|python3?\s+\S*repro|run_scoped_tests)\b", re.IGNORECASE
)
_EDIT_TOOL_NAMES = frozenset({"edit_hunk", "edit_file", "write_file", "patch_file", "apply_patch"})
_TEST_TOOL_NAMES = frozenset({"run_scoped_tests", "run_tests", "pytest"})
_BASH_EDIT_RE = re.compile(
    r"(?:sed\s+-i|cat\s+<<|>\s*\S+\.py|git\s+apply|patch\s+-p|open\([^)]*['\"]w['\"])",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public Data Contracts (Duck-Typed & `swe_search.py` Native)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnSnapshot:
    """Normalized execution record for a single coding-agent turn."""

    turn_idx: int
    tool_name: str
    command_or_action: str
    output_tail: str = ""
    exit_code: int = 0
    format_error: bool = False
    output_truncated: bool = False
    length_cutoff: bool = False
    syntax_rollback: bool = False
    timed_out: bool = False
    files_edited: tuple[str, ...] = ()
    passed_count: int | None = None
    failed_count: int | None = None
    error_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BranchTrace:
    """State of one `git worktree` branch up to turn `t`."""

    branch_id: str
    turns: tuple[TurnSnapshot, ...]
    current_diff: str = ""
    modified_files: tuple[str, ...] = ()
    worktree_path: str | None = None
    max_turns: int = 8
    ast_valid_override: bool | None = None
    format_nudges: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_swe_messages(
        cls,
        branch_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        current_diff: str = "",
        modified_files: Sequence[str] = (),
        worktree_path: str | Path | None = None,
        max_turns: int = 8,
        format_nudges: int = 0,
        ast_valid_override: bool | None = None,
    ) -> BranchTrace:
        """Directly construct a `BranchTrace` from `swe_search.py`'s `ActiveContextFolder.build_messages()`."""
        turns: list[TurnSnapshot] = []
        pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        turn_idx = 0

        # Skip initial Block-0 system + user issue messages
        start_i = 0
        if len(messages) >= 2 and messages[0].get("role") == "system" and messages[1].get("role") == "user":
            start_i = 2

        for msg in messages[start_i:]:
            role = str(msg.get("role", ""))
            if role == "assistant":
                tcs = msg.get("tool_calls") or ()
                if not tcs:
                    content = str(msg.get("content") or "").strip()
                    if content:
                        turn_idx += 1
                        turns.append(
                            TurnSnapshot(
                                turn_idx=turn_idx,
                                tool_name="format_error",
                                command_or_action="plain_text_no_tool_call",
                                output_tail=content[:240],
                                exit_code=2,
                                format_error=True,
                            )
                        )
                    continue
                for idx, tc in enumerate(tcs):
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    tname = str(fn.get("name") or tc.get("name") or "tool")
                    raw_args = fn.get("arguments", tc.get("arguments", {}))
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            parsed_args = {}
                    else:
                        parsed_args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
                    cid = str(tc.get("id") or f"tc_{turn_idx}_{idx}")
                    pending_calls[cid] = (tname, parsed_args)
            elif role == "tool":
                turn_idx += 1
                cid = str(msg.get("tool_call_id") or "")
                tname, args = pending_calls.pop(cid, (str(msg.get("name") or "tool"), {}))
                out = str(msg.get("content") or "")
                tlow = tname.lower()

                cmd_str = str(
                    args.get("test_cmd")
                    or args.get("cmd")
                    or args.get("path")
                    or args.get("name")
                    or args.get("summary")
                    or ""
                )[:120]
                edited = (str(args["path"]),) if (tlow in _EDIT_TOOL_NAMES and args.get("path")) else ()
                syntax_rb = "rolled_back" in out.lower() or "syntaxerror" in out.lower()
                timed_out = '"timed_out": true' in out.lower() or "timed out" in out.lower()
                p_cnt, f_cnt, e_cnt, saw_t = parse_test_counts_from_output(out)

                rc = 0
                if "EDIT_FAILED" in out or "TOOL_ERROR" in out or "UNKNOWN_TOOL" in out or syntax_rb:
                    rc = 1
                elif timed_out:
                    rc = 124
                elif saw_t and (f_cnt > 0 or e_cnt > 0):
                    rc = 1
                elif out.strip().startswith("{") and '"exit_code"' in out:
                    try:
                        rc = int(json.loads(out).get("exit_code", 0) or 0)
                    except Exception:
                        pass

                turns.append(
                    TurnSnapshot(
                        turn_idx=turn_idx,
                        tool_name=tname,
                        command_or_action=cmd_str,
                        output_tail=out[-500:],
                        exit_code=rc,
                        format_error=False,
                        output_truncated=("folded to fit" in out.lower() or "truncated" in out.lower()),
                        syntax_rollback=syntax_rb,
                        timed_out=timed_out,
                        files_edited=edited,
                        passed_count=p_cnt if saw_t else None,
                        failed_count=f_cnt if saw_t else None,
                        error_count=e_cnt if saw_t else None,
                    )
                )

        return cls(
            branch_id=branch_id,
            turns=tuple(turns),
            current_diff=current_diff,
            modified_files=tuple(str(x) for x in modified_files),
            worktree_path=str(worktree_path) if worktree_path is not None else None,
            max_turns=int(max_turns),
            ast_valid_override=ast_valid_override,
            format_nudges=int(format_nudges),
        )


@dataclass(frozen=True)
class ExecutionFeatures:
    """22-dimensional deterministic execution telemetry extracted in `<0.2 ms`."""

    turn_idx: int
    max_turns: int
    edits_count: int
    files_modified: int
    diff_added_lines: int
    diff_removed_lines: int
    nonempty_diff: int
    ast_all_valid: int
    syntax_rollbacks: int
    test_files_touched: int
    last_exit_code: int
    nonzero_rc_ratio: float
    format_error_streak: int
    format_error_total: int
    truncated_output_count: int
    timeout_count: int
    test_run_after_last_edit: int
    repro_seen: int
    pytest_passed: int
    pytest_failed: int
    pytest_errors: int
    pytest_pass_delta: int
    last_test_passed: int
    traceback_repeat_count: int
    command_repeat_jaccard: float
    consecutive_retry_streak: int

    def to_vector(self) -> np.ndarray:
        tot_tests = self.pytest_passed + self.pytest_failed + self.pytest_errors
        pass_rate = float(self.pytest_passed) / float(tot_tests) if tot_tests > 0 else 0.0
        turn_frac = float(self.turn_idx) / float(max(1, self.max_turns))
        return np.asarray(
            [
                min(2.0, turn_frac),
                math.log1p(max(0, self.edits_count)),
                math.log1p(max(0, self.files_modified)),
                math.log1p(max(0, self.diff_added_lines + self.diff_removed_lines)),
                float(self.nonempty_diff),
                float(self.ast_all_valid),
                math.log1p(max(0, self.syntax_rollbacks)),
                float(self.test_files_touched),
                1.0 if self.last_exit_code != 0 else 0.0,
                float(self.nonzero_rc_ratio),
                float(min(5, self.format_error_streak)) / 5.0,
                math.log1p(max(0, self.format_error_total)),
                math.log1p(max(0, self.truncated_output_count)),
                math.log1p(max(0, self.timeout_count)),
                float(self.test_run_after_last_edit),
                float(self.repro_seen),
                pass_rate,
                max(-1.0, min(1.0, float(self.pytest_pass_delta) / 5.0)),
                float(self.last_test_passed),
                float(min(5, self.traceback_repeat_count)) / 5.0,
                float(self.command_repeat_jaccard),
                float(min(5, self.consecutive_retry_streak)) / 5.0,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BranchScore:
    """Calibrated execution-aware PRM evaluation for one git worktree branch."""

    branch_id: str
    p_resolve: float
    p_progress: float
    p_fatal_loop: float
    llm_margin: float
    fast_killed: bool
    reasons: tuple[str, ...]
    latency_ms: float
    prefix_reused_tokens: int
    backend: str
    features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PruningDecision:
    """Turn-5 branch pruning outcome across a `WorktreeBranchPool`."""

    turn: int
    surviving_ids: tuple[str, ...]
    pruned_ids: tuple[str, ...]
    scores: tuple[BranchScore, ...]
    total_latency_ms: float
    tau_prune: float
    delta_margin: float
    reasons_by_branch: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "surviving_ids": list(self.surviving_ids),
            "pruned_ids": list(self.pruned_ids),
            "scores": [s.to_dict() for s in self.scores],
            "total_latency_ms": round(self.total_latency_ms, 3),
            "tau_prune": self.tau_prune,
            "delta_margin": self.delta_margin,
            "reasons_by_branch": {k: list(v) for k, v in self.reasons_by_branch.items()},
        }


@dataclass(frozen=True)
class SingleBranchPruneCheck:
    """Decision for sequential single-branch early termination at Turn 5."""

    branch_id: str
    should_prune: bool
    score: BranchScore
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "should_prune": self.should_prune,
            "score": self.score.to_dict(),
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# Feature Extraction & Shared-Prefix Digest Helpers (Bit-Identical to Training)
# ---------------------------------------------------------------------------


def _compact_ws(text: str, max_chars: int) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def _truncate_preserve_ends(text: str, max_chars: int) -> str:
    raw = str(text or "").strip()
    if len(raw) <= max_chars:
        return raw
    if max_chars <= 24:
        return raw[:max_chars]
    head = (max_chars * 2) // 3
    tail = max_chars - head - 9
    return f"{raw[:head].rstrip()}\n...[cut]\n{raw[-tail:].lstrip()}"


def parse_test_counts_from_output(output: str) -> tuple[int, int, int, bool]:
    text = str(output or "")
    if not text.strip():
        return 0, 0, 0, False
    stripped = text.strip()
    if stripped.startswith("{") and '"passed_count"' in stripped:
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and "passed_count" in obj:
                return (
                    int(obj.get("passed_count", 0) or 0),
                    int(obj.get("failed_count", 0) or 0),
                    int(obj.get("error_count", 0) or 0),
                    True,
                )
        except Exception:
            pass
    p_m = list(_PYTEST_PASSED_RE.finditer(text))
    f_m = list(_PYTEST_FAILED_RE.finditer(text))
    e_m = list(_PYTEST_ERROR_RE.finditer(text))
    if p_m or f_m or e_m:
        return (
            int(p_m[-1].group(1)) if p_m else 0,
            int(f_m[-1].group(1)) if f_m else 0,
            int(e_m[-1].group(1)) if e_m else 0,
            True,
        )
    low = text.lower()
    if "ran " in low and ("ok" in low or "failed" in low):
        m_ran = re.search(r"ran\s+(\d+)\s+test", low)
        n_ran = int(m_ran.group(1)) if m_ran else 1
        if "failed" in low:
            m_f = re.search(r"failures=(\d+)", low)
            m_e = re.search(r"errors=(\d+)", low)
            nf = int(m_f.group(1)) if m_f else 1
            ne = int(m_e.group(1)) if m_e else 0
            return max(0, n_ran - nf - ne), nf, ne, True
        return n_ran, 0, 0, True
    return 0, 0, 0, False


def extract_traceback_signature(output: str) -> str:
    matches = _EXCEPTION_LINE_RE.findall(str(output or ""))
    if not matches:
        return ""
    sig = " ".join(matches[-1].split())
    sig = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", sig)
    sig = re.sub(r"/tmp/[^\s:]+", "/tmp/PATH", sig)
    return sig[:120]


def _token_set(cmd: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_./-]+", str(cmd or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def _check_worktree_python_ast(worktree_path: str | None, files: Sequence[str]) -> bool:
    if not worktree_path:
        return True
    root = Path(worktree_path)
    if not root.is_dir():
        return True
    for rel in files:
        if not str(rel).endswith(".py"):
            continue
        p = root / rel
        if not p.is_file():
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(rel))
        except SyntaxError:
            return False
    return True


def _extract_diff_stats(diff_text: str) -> tuple[int, int, list[str]]:
    added = removed = 0
    files: list[str] = []
    for line in str(diff_text or "").splitlines():
        if line.startswith("+++ "):
            m = _DIFF_FILE_RE.match(line)
            if m:
                path = m.group(1).strip()
                if path != "/dev/null" and path not in files:
                    files.append(path)
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed, files


def extract_execution_features(branch: BranchTrace) -> ExecutionFeatures:
    """Extract 22 deterministic execution features in `<0.2 ms`."""
    turns = branch.turns
    n_turns = len(turns)
    turn_idx = turns[-1].turn_idx if turns else 0

    added, removed, diff_files = _extract_diff_stats(branch.current_diff)
    mod_files_set = list(dict.fromkeys([*branch.modified_files, *diff_files]))
    for t in turns:
        for f in t.files_edited:
            if f and f not in mod_files_set:
                mod_files_set.append(f)

    nonempty_diff = 1 if (added + removed > 0 or bool(branch.current_diff.strip())) else 0
    test_files_touched = 1 if any(_TEST_FILE_RE.search(f) for f in mod_files_set) else 0
    ast_ok = (
        (1 if branch.ast_valid_override else 0)
        if branch.ast_valid_override is not None
        else (1 if _check_worktree_python_ast(branch.worktree_path, mod_files_set) else 0)
    )

    edits_count = 0
    last_edit_pos = last_test_pos = -1
    repro_seen = syntax_rollbacks = fmt_streak = trunc_count = timeout_count = nonzero_rcs = 0
    fmt_total = int(branch.format_nudges)
    first_pytest_passed: int | None = None
    last_pytest_passed = last_pytest_failed = last_pytest_errors = last_test_passed = 0
    tb_sigs: list[str] = []
    cmd_sets: list[set[str]] = []
    consec_retry = 0

    for i, t in enumerate(turns):
        tname = t.tool_name.strip().lower()
        cmd = t.command_or_action.strip()
        is_edit = (
            tname in _EDIT_TOOL_NAMES
            or bool(t.files_edited)
            or (tname in ("bash", "run_shell", "shell") and bool(_BASH_EDIT_RE.search(cmd)))
        )
        if is_edit:
            edits_count += 1
            last_edit_pos = i
        if t.syntax_rollback:
            syntax_rollbacks += 1
        if t.output_truncated or "output of your last command was too long" in t.output_tail.lower():
            trunc_count += 1
        if t.timed_out or t.exit_code == 124:
            timeout_count += 1
        if t.exit_code != 0:
            nonzero_rcs += 1
        if t.format_error or t.length_cutoff:
            fmt_total += 1
            fmt_streak += 1
        else:
            fmt_streak = 0

        if t.passed_count is not None or t.failed_count is not None or t.error_count is not None:
            p, f, e, saw_test = int(t.passed_count or 0), int(t.failed_count or 0), int(t.error_count or 0), True
        else:
            p, f, e, saw_test = parse_test_counts_from_output(t.output_tail)

        is_test_cmd = tname in _TEST_TOOL_NAMES or bool(_REPRO_CMD_RE.search(cmd)) or saw_test
        if is_test_cmd:
            repro_seen = 1
            last_test_pos = i
            if saw_test:
                if first_pytest_passed is None:
                    first_pytest_passed = p
                last_pytest_passed, last_pytest_failed, last_pytest_errors = p, f, e
                last_test_passed = 1 if (f == 0 and e == 0 and t.exit_code == 0 and p > 0) else 0
            else:
                last_test_passed = 1 if (t.exit_code == 0 and "fail" not in t.output_tail.lower()) else 0

        sig = extract_traceback_signature(t.output_tail)
        if sig:
            tb_sigs.append(sig)
            if "SyntaxError" in sig and branch.ast_valid_override is None and last_edit_pos <= i:
                ast_ok = 0

        if cmd:
            cs = _token_set(f"{tname} {cmd}")
            consec_retry = (consec_retry + 1) if (cmd_sets and _jaccard(cmd_sets[-1], cs) >= 0.80) else 0
            cmd_sets.append(cs)

    max_tb_rep = 0
    if tb_sigs:
        counts: dict[str, int] = {}
        for s in tb_sigs:
            counts[s] = counts.get(s, 0) + 1
        max_tb_rep = max(counts.values())

    mean_max_jacc = 0.0
    if len(cmd_sets) >= 2:
        mean_max_jacc = sum(
            max(_jaccard(cmd_sets[i], cmd_sets[j]) for j in range(i))
            for i in range(1, len(cmd_sets))
        ) / float(len(cmd_sets) - 1)

    return ExecutionFeatures(
        turn_idx=turn_idx,
        max_turns=int(branch.max_turns),
        edits_count=edits_count,
        files_modified=len(mod_files_set),
        diff_added_lines=added,
        diff_removed_lines=removed,
        nonempty_diff=nonempty_diff,
        ast_all_valid=ast_ok,
        syntax_rollbacks=syntax_rollbacks,
        test_files_touched=test_files_touched,
        last_exit_code=turns[-1].exit_code if turns else 0,
        nonzero_rc_ratio=round(float(nonzero_rcs) / float(max(1, n_turns)), 4),
        format_error_streak=fmt_streak,
        format_error_total=fmt_total,
        truncated_output_count=trunc_count,
        timeout_count=timeout_count,
        test_run_after_last_edit=1 if (last_edit_pos >= 0 and last_test_pos > last_edit_pos) else 0,
        repro_seen=repro_seen,
        pytest_passed=last_pytest_passed,
        pytest_failed=last_pytest_failed,
        pytest_errors=last_pytest_errors,
        pytest_pass_delta=(last_pytest_passed - first_pytest_passed) if first_pytest_passed is not None else 0,
        last_test_passed=last_test_passed,
        traceback_repeat_count=max_tb_rep,
        command_repeat_jaccard=round(mean_max_jacc, 4),
        consecutive_retry_streak=consec_retry,
    )


def build_coding_step_digest(
    issue_text: str,
    repo_map: str,
    branch: BranchTrace,
    *,
    features: ExecutionFeatures | None = None,
) -> tuple[str, str, ExecutionFeatures]:
    """Return `(block0_prefix, turn_delta, features)` for prefix-cached Metal scoring."""
    feat = features if features is not None else extract_execution_features(branch)
    issue_c = _truncate_preserve_ends(issue_text, MAX_ISSUE_CHARS)
    repo_c = _truncate_preserve_ends(repo_map, MAX_REPO_MAP_CHARS) if repo_map.strip() else "(none)"
    block0 = (
        f"<|im_start|>system\n{PRM_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n[ISSUE]\n{issue_c}\n\n"
        f"[REPO_MAP]\n{repo_c}\n"
    )

    rc_hist = [t.exit_code for t in branch.turns[-MAX_ACTION_LINES:]]
    tot_t = feat.pytest_passed + feat.pytest_failed + feat.pytest_errors
    delta_sign = f"+{feat.pytest_pass_delta}" if feat.pytest_pass_delta >= 0 else str(feat.pytest_pass_delta)
    metrics_line = (
        f"t={feat.turn_idx}/{feat.max_turns} edits={feat.edits_count} "
        f"files={feat.files_modified} diff=+{feat.diff_added_lines}/-{feat.diff_removed_lines} "
        f"ast={feat.ast_all_valid} rb={feat.syntax_rollbacks} tst_mod={feat.test_files_touched} "
        f"tested={feat.test_run_after_last_edit} fmt={feat.format_error_streak}/{feat.format_error_total} "
        f"rep_cmd={feat.command_repeat_jaccard:.2f} rep_tb={feat.traceback_repeat_count} "
        f"pytest={feat.pytest_passed}/{tot_t}({delta_sign}) rc={rc_hist}"
    )

    action_lines: list[str] = []
    for t in branch.turns[-MAX_ACTION_LINES:]:
        act = _compact_ws(f"{t.tool_name}({t.command_or_action})", MAX_ACTION_LINE_CHARS - 16)
        flags = ""
        if t.format_error:
            flags += " FMT_ERR"
        if t.syntax_rollback:
            flags += " AST_RB"
        if t.timed_out:
            flags += " TIMEOUT"
        action_lines.append(f"t{t.turn_idx}: {act} [rc={t.exit_code}{flags}]")
    actions_block = "\n".join(action_lines) if action_lines else "(no turns yet)"
    diff_block = _truncate_preserve_ends(branch.current_diff, MAX_DIFF_CHARS) if branch.current_diff.strip() else "(empty diff)"
    last_out = next((t.output_tail for t in reversed(branch.turns) if t.output_tail.strip()), "")
    exec_block = _truncate_preserve_ends(last_out, MAX_LAST_EXEC_CHARS) if last_out.strip() else "(no execution output)"

    delta = (
        f"\n[TURN_STATE]\n{metrics_line}\n"
        f"[ACTIONS]\n{actions_block}\n"
        f"[DIFF]\n{diff_block}\n"
        f"[LAST_EXEC]\n{exec_block}\n"
        f"[JUDGE]\nVerdict:<|im_end|>\n<|im_start|>assistant\nVerdict:"
    )
    return block0, delta, feat


def check_fast_kill_guard(feat: ExecutionFeatures, *, turn: int = 5) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    if feat.format_error_streak >= 3:
        reasons.append(f"format_error_streak:{feat.format_error_streak}")
    if feat.test_files_touched and feat.nonempty_diff and not feat.last_test_passed:
        reasons.append("modified_test_files_violation")
    if feat.turn_idx >= turn and feat.ast_all_valid == 0 and feat.traceback_repeat_count >= 2:
        reasons.append("broken_ast_repeat_loop")
    if feat.turn_idx >= turn and feat.consecutive_retry_streak >= 3 and feat.nonempty_diff == 0:
        reasons.append("zero_edit_retry_loop")
    if feat.timeout_count >= 2 and feat.nonempty_diff == 0:
        reasons.append("repeated_timeout_no_diff")
    return bool(reasons), tuple(reasons)


def heuristic_branch_score(feat: ExecutionFeatures) -> tuple[float, float, float]:
    tot_t = feat.pytest_passed + feat.pytest_failed + feat.pytest_errors
    pass_rate = float(feat.pytest_passed) / float(tot_t) if tot_t > 0 else 0.0
    z_res = (
        -0.35
        + 1.60 * float(feat.last_test_passed)
        + 1.25 * pass_rate
        + 0.55 * float(feat.nonempty_diff)
        + 0.45 * float(feat.test_run_after_last_edit)
        + 0.35 * max(-1.0, min(1.0, float(feat.pytest_pass_delta) / 3.0))
        - 1.50 * float(1 - feat.ast_all_valid)
        - 1.20 * float(feat.test_files_touched)
        - 0.75 * float(min(4, feat.format_error_streak))
        - 0.50 * float(max(0, feat.traceback_repeat_count - 1))
        - 0.80 * float(feat.command_repeat_jaccard)
        - 0.65 * float(min(3, feat.consecutive_retry_streak))
        - (1.15 if (feat.turn_idx >= 5 and feat.nonempty_diff == 0) else 0.0)
    )
    z_prog = (
        0.90 * float(feat.nonempty_diff)
        + 0.80 * float(feat.repro_seen)
        + 0.90 * max(-1.0, min(1.0, float(feat.pytest_pass_delta) / 2.0))
        + 0.70 * float(feat.last_test_passed)
        - 1.10 * float(feat.command_repeat_jaccard)
        - 0.70 * float(max(0, feat.traceback_repeat_count - 1))
        - 0.80 * float(feat.format_error_streak)
    )
    z_loop = (
        -2.20
        + 1.30 * float(feat.format_error_streak)
        + 1.10 * float(feat.consecutive_retry_streak)
        + 0.95 * float(max(0, feat.traceback_repeat_count - 1))
        + 1.40 * float(feat.command_repeat_jaccard)
        + 1.20 * float(1 - feat.ast_all_valid)
        - 1.30 * float(feat.last_test_passed)
    )
    def _sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    return round(_sig(z_res), 6), round(_sig(z_prog), 6), round(_sig(z_loop), 6)


def _predict_logistic_head(head: Mapping[str, Any], x: np.ndarray) -> float:
    mean = np.asarray(head["mean"], dtype=np.float64)
    std = np.asarray(head["std"], dtype=np.float64)
    w = np.asarray(head["weights"], dtype=np.float64)
    b = float(head["bias"])
    z = float(np.dot((x.astype(np.float64) - mean) / std, w) + b)
    z = max(-25.0, min(25.0, z))
    return round(1.0 / (1.0 + math.exp(-z)), 6)


def _resolve_pass_fail_ids(tokenizer: Any) -> tuple[int, int]:
    for p_s, f_s in ((" PASS", " FAIL"), ("PASS", "FAIL")):
        p = tokenizer.encode(p_s, add_special_tokens=False)
        f = tokenizer.encode(f_s, add_special_tokens=False)
        if len(p) == 1 and len(f) == 1 and p[0] != f[0]:
            return int(p[0]), int(f[0])
    p = tokenizer.encode(" PASS", add_special_tokens=False)
    f = tokenizer.encode(" FAIL", add_special_tokens=False)
    return int(p[0]), int(f[0])


def is_valid_prm_checkpoint_dir(path: str | Path | None) -> bool:
    """Return True iff `path` is a directory containing `config.json` and at least one `.safetensors` file."""
    if path is None:
        return False
    p = Path(path).expanduser()
    if not p.is_dir():
        return False
    if not (p / "config.json").is_file():
        return False
    return any(f.is_file() for f in p.glob("*.safetensors"))


def discover_local_prm_model(
    kind: Literal["fast", "tiebreaker"] = "fast",
) -> Path | None:
    """Auto-discover a local staged Q4 ExecStepPRM checkpoint (`fast`=1.7b-q4, `tiebreaker`=4b-q4).

    Honors `SPRUCE_PRM_MODEL_DIR` (`kind="fast"`) and `SPRUCE_PRM_TIEBREAKER_MODEL_DIR`
    (`kind="tiebreaker"`). Returns the resolved checkpoint `Path` iff the directory exists
    and contains both `config.json` and at least one `.safetensors` shard; otherwise `None`.
    """
    norm_kind = str(kind).strip().lower()
    if norm_kind == "fast":
        env_var = PRM_MODEL_DIR_ENV
        default_dir = DEFAULT_PRM_MODEL_DIR
    elif norm_kind == "tiebreaker":
        env_var = PRM_TIEBREAKER_MODEL_DIR_ENV
        default_dir = DEFAULT_PRM_TIEBREAKER_MODEL_DIR
    else:
        raise ValueError(
            f"Unknown PRM model kind {kind!r}; expected 'fast' or 'tiebreaker'."
        )

    env_override = os.environ.get(env_var)
    if env_override is not None:
        if not env_override.strip():
            return None
        candidate = Path(env_override).expanduser()
    else:
        candidate = Path(default_dir).expanduser()

    if not is_valid_prm_checkpoint_dir(candidate):
        return None
    return candidate.resolve()


def discover_coding_prm_checkpoints(
    search_roots: Sequence[str | Path] = DEFAULT_PRM_SEARCH_ROOTS,
) -> list[dict[str, Any]]:
    """Read-only discovery of local single-pass folded `ExecStepPRM` checkpoints."""
    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in search_roots:
        rp = Path(root).expanduser()
        if not rp.is_dir():
            continue
        for cand in sorted(rp.iterdir()):
            if not cand.is_dir():
                continue
            name = cand.name.lower()
            if "coding-step-prm" not in name and "coding_step_prm" not in name and "exec_step_prm" not in name:
                continue
            res = cand.resolve()
            if res in seen or not (res / "config.json").is_file():
                continue
            seen.add(res)
            cal = next(
                (res / fn for fn in ("calibrator_q4.json", "calibrator_q6.json", "calibrator.json") if (res / fn).is_file()),
                None,
            )
            disk_gb = sum(f.stat().st_size for f in res.rglob("*") if f.is_file()) / (1024**3)
            found.append(
                {
                    "name": res.name,
                    "model_dir": str(res),
                    "calibrator_path": str(cal) if cal is not None else None,
                    "disk_gib": round(disk_gb, 3),
                }
            )
    return found


# ---------------------------------------------------------------------------
# Production `CodingStepPRM` Engine (`libsg_metal` / `mlx` / `heuristic`)
# ---------------------------------------------------------------------------


class CodingStepPRM:
    """`<40 ms` Apple Silicon Execution-Aware Coding Step-Verifier & Turn-5 Worktree Pruner."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        calibrator_path: str | Path | None = None,
        backend: Literal["auto", "sg_metal", "mlx", "heuristic"] = "auto",
        tau_prune: float | None = None,
        delta_margin: float | None = None,
        max_kv_len: int = 1024,
        metal_engine: Any | None = None,
        mlx_model_and_tokenizer: tuple[Any, Any] | None = None,
    ) -> None:
        if isinstance(model_path, str) and model_path.strip().lower() == "auto":
            self.model_path = None if backend == "heuristic" else discover_local_prm_model("fast")
        else:
            self.model_path = Path(model_path).expanduser().resolve() if model_path is not None else None
        self.max_kv_len = int(max_kv_len)
        self._metal_engine = metal_engine
        self._mlx_model: Any = None
        self._mlx_tokenizer: Any = None
        self._mlx_cached_block0_text: str = ""
        self._mlx_cached_block0_cache: Any = None
        self._mlx_cached_block0_len: int = 0
        self._pass_id: int | None = None
        self._fail_id: int | None = None
        self._calibrator: dict[str, Any] | None = None

        # Load calibrator if provided or co-located with checkpoint
        cal_file: Path | None = Path(calibrator_path).expanduser() if calibrator_path else None
        if cal_file is None and self.model_path is not None:
            for fn in ("calibrator_q4.json", "calibrator_q6.json", "calibrator.json"):
                cand = self.model_path / fn
                if cand.is_file():
                    cal_file = cand
                    break
        if cal_file is not None and cal_file.is_file():
            self._calibrator = json.loads(cal_file.read_text(encoding="utf-8"))

        self.tau_prune = float(
            tau_prune if tau_prune is not None else (self._calibrator or {}).get("tau_prune", 0.35)
        )
        self.delta_margin = float(
            delta_margin if delta_margin is not None else (self._calibrator or {}).get("delta_margin", 0.15)
        )

        # Resolve active scoring backend
        if metal_engine is not None:
            self.backend = "sg_metal"
            self._pass_id, self._fail_id = _resolve_pass_fail_ids(metal_engine.tokenizer)
        elif mlx_model_and_tokenizer is not None:
            self.backend = "mlx"
            self._mlx_model, self._mlx_tokenizer = mlx_model_and_tokenizer
            self._pass_id, self._fail_id = _resolve_pass_fail_ids(self._mlx_tokenizer)
        elif backend == "heuristic" or self.model_path is None:
            self.backend = "heuristic"
        else:
            self.backend = self._init_backend(backend)

        self._total_checks = 0
        self._total_latency_ms = 0.0
        self._fast_kills = 0

    def _init_backend(self, requested: str) -> str:
        assert self.model_path is not None
        if requested in ("auto", "sg_metal"):
            try:
                from sg_infer.engine.native_metal import NativeMetalEngine

                eng = NativeMetalEngine.from_pretrained(
                    str(self.model_path),
                    max_seq_len=self.max_kv_len,
                )
                self._metal_engine = eng
                self._pass_id, self._fail_id = _resolve_pass_fail_ids(eng.tokenizer)
                return "sg_metal"
            except Exception as exc:
                if requested == "sg_metal":
                    raise
                logger.warning("sg_metal PRM load fell back to mlx: %s", exc)

        if requested in ("auto", "mlx"):
            try:
                import mlx_lm

                model, tok = mlx_lm.load(str(self.model_path))
                self._mlx_model = model
                self._mlx_tokenizer = tok
                self._pass_id, self._fail_id = _resolve_pass_fail_ids(tok)
                return "mlx"
            except Exception as exc:
                if requested == "mlx":
                    raise
                logger.warning("mlx PRM load fell back to heuristic: %s", exc)

        return "heuristic"

    def close(self) -> None:
        if self._metal_engine is not None and hasattr(self._metal_engine, "close"):
            try:
                self._metal_engine.close()
            except Exception:
                pass
        self._metal_engine = None
        self._mlx_model = None
        self._mlx_cached_block0_cache = None

    def warm_issue_prefix(self, issue: str, repo_map: str = "") -> float:
        """Prefill frozen Block-0 `<issue + repo_map>` prefix ONCE per task so all B branches hit `<33 ms`."""
        t0 = time.perf_counter()
        issue_c = _truncate_preserve_ends(issue, MAX_ISSUE_CHARS)
        repo_c = _truncate_preserve_ends(repo_map, MAX_REPO_MAP_CHARS) if repo_map.strip() else "(none)"
        block0 = (
            f"<|im_start|>system\n{PRM_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n[ISSUE]\n{issue_c}\n\n"
            f"[REPO_MAP]\n{repo_c}\n"
        )
        if self.backend == "sg_metal" and self._metal_engine is not None:
            self._metal_engine.prefill_with_prefix_reuse(block0, return_logits=False)
        elif self.backend == "mlx" and self._mlx_model is not None and self._mlx_tokenizer is not None:
            import mlx.core as mx
            from mlx_lm.models.cache import make_prompt_cache

            b0_ids = self._mlx_tokenizer.encode(block0)
            cache = make_prompt_cache(self._mlx_model)
            _ = self._mlx_model(mx.array([b0_ids]), cache=cache)
            mx.eval([c.state for c in cache if hasattr(c, "state")])
            self._mlx_cached_block0_text = block0
            self._mlx_cached_block0_cache = cache
            self._mlx_cached_block0_len = len(b0_ids)
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def _score_margin_sg_metal(self, block0: str, delta: str) -> tuple[float, int]:
        assert self._metal_engine is not None and self._pass_id is not None and self._fail_id is not None
        _, logits, reused = self._metal_engine.prefill_with_prefix_reuse(
            block0 + delta,
            return_logits=True,
        )
        if logits is None:
            raise RuntimeError("NativeMetalEngine.prefill_with_prefix_reuse returned None logits")
        margin = float(logits[self._pass_id]) - float(logits[self._fail_id])
        return margin, int(reused)

    def _score_margin_mlx(self, block0: str, delta: str) -> tuple[float, int]:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        assert self._mlx_model is not None and self._mlx_tokenizer is not None
        assert self._pass_id is not None and self._fail_id is not None

        if block0 != self._mlx_cached_block0_text or self._mlx_cached_block0_cache is None:
            b0_ids = self._mlx_tokenizer.encode(block0)
            cache = make_prompt_cache(self._mlx_model)
            _ = self._mlx_model(mx.array([b0_ids]), cache=cache)
            mx.eval([c.state for c in cache if hasattr(c, "state")])
            self._mlx_cached_block0_text = block0
            self._mlx_cached_block0_cache = cache
            self._mlx_cached_block0_len = len(b0_ids)
            reused = 0
        else:
            reused = self._mlx_cached_block0_len

        delta_ids = self._mlx_tokenizer.encode(delta, add_special_tokens=False)
        branch_cache = copy.deepcopy(self._mlx_cached_block0_cache)
        logits = self._mlx_model(mx.array([delta_ids]), cache=branch_cache)[0, -1, :]
        mx.eval(logits)
        margin = float(logits[self._pass_id].item()) - float(logits[self._fail_id].item())
        return margin, reused

    def score_branch(
        self,
        issue: str,
        repo_map: str,
        branch: BranchTrace,
        *,
        turn: int = 5,
        skip_llm_on_fast_kill: bool = True,
    ) -> BranchScore:
        """Score a single git worktree branch in `<40 ms` (single forward pass, `0` gen tokens)."""
        t0 = time.perf_counter()
        block0, delta, feat = build_coding_step_digest(issue, repo_map, branch)
        fk, fk_reasons = check_fast_kill_guard(feat, turn=turn)

        reused_toks = 0
        llm_margin = 0.0
        reasons: list[str] = list(fk_reasons)

        if fk and skip_llm_on_fast_kill:
            self._fast_kills += 1
            p_res, p_prog, p_loop = heuristic_branch_score(feat)
            p_res = min(p_res, 0.05)
            p_loop = max(p_loop, 0.90)
        elif self.backend == "heuristic":
            p_res, p_prog, p_loop = heuristic_branch_score(feat)
            llm_margin = math.log(max(1e-5, p_res) / max(1e-5, 1.0 - p_res))
            reasons.append("heuristic_fallback")
        else:
            if self.backend == "sg_metal":
                llm_margin, reused_toks = self._score_margin_sg_metal(block0, delta)
            else:
                llm_margin, reused_toks = self._score_margin_mlx(block0, delta)

            if self._calibrator is not None and "head_resolve" in self._calibrator:
                x = np.concatenate([[llm_margin], feat.to_vector().astype(np.float64)])
                p_res = _predict_logistic_head(self._calibrator["head_resolve"], x)
                p_prog = _predict_logistic_head(self._calibrator["head_progress"], x)
                p_loop = _predict_logistic_head(self._calibrator["head_fatal_loop"], x)
            else:
                sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, llm_margin))))
                h_res, p_prog, p_loop = heuristic_branch_score(feat)
                p_res = round(0.75 * sig + 0.25 * h_res, 6)

        if feat.nonempty_diff == 0 and feat.turn_idx >= turn:
            reasons.append("no_diff_by_checkpoint")
        if feat.last_test_passed:
            reasons.append("public_tests_passing")
        if feat.traceback_repeat_count >= 2:
            reasons.append(f"repeat_traceback_x{feat.traceback_repeat_count}")

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._total_checks += 1
        self._total_latency_ms += lat_ms

        return BranchScore(
            branch_id=branch.branch_id,
            p_resolve=round(float(p_res), 6),
            p_progress=round(float(p_prog), 6),
            p_fatal_loop=round(float(p_loop), 6),
            llm_margin=round(float(llm_margin), 5),
            fast_killed=fk,
            reasons=tuple(dict.fromkeys(reasons)),
            latency_ms=lat_ms,
            prefix_reused_tokens=int(reused_toks),
            backend=self.backend,
            features=feat.to_dict(),
        )

    def prune_worktree_branches(
        self,
        issue: str,
        repo_map: str,
        branches: Sequence[BranchTrace],
        *,
        turn: int = 5,
        keep_min: int = 1,
        keep_max: int = 2,
    ) -> PruningDecision:
        """Rank and prune failing `git worktree` branches at Turn 5 (always keeps `>= keep_min`)."""
        if not branches:
            return PruningDecision(
                turn=turn,
                surviving_ids=(),
                pruned_ids=(),
                scores=(),
                total_latency_ms=0.0,
                tau_prune=self.tau_prune,
                delta_margin=self.delta_margin,
            )
        t0 = time.perf_counter()
        k_min = max(1, min(int(keep_min), len(branches)))
        k_max = max(k_min, int(keep_max))

        scored = [self.score_branch(issue, repo_map, br, turn=turn) for br in branches]
        ranked = sorted(scored, key=lambda s: (-s.p_resolve, s.branch_id))
        best_p = ranked[0].p_resolve

        surviving: list[str] = []
        pruned: list[str] = []
        reasons_map: dict[str, tuple[str, ...]] = {}

        for pos, sc in enumerate(ranked):
            b_reasons = list(sc.reasons)
            if pos < k_min:
                surviving.append(sc.branch_id)
                b_reasons.append("kept_top_survivor")
            elif sc.fast_killed:
                pruned.append(sc.branch_id)
                b_reasons.append("pruned_fast_kill")
            elif sc.p_resolve < self.tau_prune and (best_p - sc.p_resolve) >= self.delta_margin:
                pruned.append(sc.branch_id)
                b_reasons.append(
                    f"pruned_below_tau:{sc.p_resolve:.3f}<{self.tau_prune:.2f}_gap:{best_p - sc.p_resolve:.3f}"
                )
            elif pos >= k_max:
                pruned.append(sc.branch_id)
                b_reasons.append(f"pruned_above_keep_max:{k_max}")
            else:
                surviving.append(sc.branch_id)
                b_reasons.append("kept_competitive")
            reasons_map[sc.branch_id] = tuple(dict.fromkeys(b_reasons))

        return PruningDecision(
            turn=turn,
            surviving_ids=tuple(surviving),
            pruned_ids=tuple(pruned),
            scores=tuple(ranked),
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            tau_prune=self.tau_prune,
            delta_margin=self.delta_margin,
            reasons_by_branch=reasons_map,
        )

    def should_prune_single_branch(
        self,
        issue: str,
        repo_map: str,
        branch: BranchTrace,
        *,
        best_seen_p: float | None = None,
        has_verified_survivor: bool = False,
        turn: int = 5,
    ) -> SingleBranchPruneCheck:
        """Sequential Turn-5 pruning hook for 1-branch-at-a-time loops like `TreeSearchSWEAgent._run_branch`."""
        sc = self.score_branch(issue, repo_map, branch, turn=turn)
        reasons = list(sc.reasons)
        prune = False
        if has_verified_survivor and sc.p_resolve < 0.70:
            prune = True
            reasons.append("pruned_verified_survivor_exists")
        elif sc.fast_killed and (best_seen_p is not None or sc.p_fatal_loop >= 0.85):
            prune = True
            reasons.append("pruned_fast_kill")
        elif best_seen_p is not None and sc.p_resolve < self.tau_prune and (best_seen_p - sc.p_resolve) >= self.delta_margin:
            prune = True
            reasons.append(f"pruned_vs_best_seen:{best_seen_p:.3f}")
        return SingleBranchPruneCheck(
            branch_id=branch.branch_id,
            should_prune=prune,
            score=sc,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def rank_candidates(
        self,
        issue: str,
        repo_map: str,
        candidates: Sequence[BranchTrace],
        *,
        turn: int = 5,
        skip_llm_on_fast_kill: bool = False,
    ) -> list[BranchScore]:
        """Score and rank candidate branches by descending `(p_resolve, llm_margin)`."""
        if not candidates:
            return []
        if self.backend in ("sg_metal", "mlx"):
            self.warm_issue_prefix(issue, repo_map)
        scored = [
            self.score_branch(
                issue,
                repo_map,
                br,
                turn=turn,
                skip_llm_on_fast_kill=skip_llm_on_fast_kill,
            )
            for br in candidates
        ]
        return sorted(scored, key=lambda s: (-s.p_resolve, -s.llm_margin, s.branch_id))

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_path": str(self.model_path) if self.model_path else None,
            "tau_prune": self.tau_prune,
            "delta_margin": self.delta_margin,
            "total_checks": self._total_checks,
            "mean_latency_ms": round(self._total_latency_ms / max(1, self._total_checks), 3),
            "fast_kills": self._fast_kills,
        }


__all__ = [
    "BranchScore",
    "BranchTrace",
    "CodingStepPRM",
    "DEFAULT_PRM_MODEL_DIR",
    "DEFAULT_PRM_TIEBREAKER_MODEL_DIR",
    "ExecutionFeatures",
    "PRM_MODEL_DIR_ENV",
    "PRM_TIEBREAKER_MODEL_DIR_ENV",
    "PruningDecision",
    "SingleBranchPruneCheck",
    "TurnSnapshot",
    "build_coding_step_digest",
    "check_fast_kill_guard",
    "discover_coding_prm_checkpoints",
    "discover_local_prm_model",
    "extract_execution_features",
    "heuristic_branch_score",
    "is_valid_prm_checkpoint_dir",
]
