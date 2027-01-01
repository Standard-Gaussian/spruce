"""Comprehensive verification suite for Layer-1 SWE Harness (`code_tools` + `swe_search`).

Covers:
1. `code_tools`: AST `build_repo_map`, `find_symbol`, `read_symbol`, atomic syntax-checked
   `edit_hunk` rollback, `os.killpg` process-group timeout in `run_scoped_tests`, `git diff --check`.
2. `ActiveContextFolder`: `sg_context.ReFold` + `builtin_fallback`, immutable Block 0, `<4K` folding,
   and lossless `unfold_trace` across `TraceLogStore` and `fold://` handles.
3. `WorktreeBranchPool`: isolated git worktrees + guaranteed `git worktree remove --force` cleanup.
4. `TreeSearchSWEAgent`: `max_tokens_per_turn <= 2048` cap, zero `RepeatedFormatError` recovery &
   auto-capture, syntax-error self-correction, 5-tuple consensus scoring, pluggable HTTP/callable backends.
5. 5-Repo Real `git` + `pytest` Multi-File Benchmark: Linear Unbounded ReAct vs `TreeSearchSWEAgent K=4`.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from sg_infer.harness.code_tools import (
    CodeToolBoundaryError,
    TraceLogStore,
    build_repo_map,
    capture_clean_git_diff,
    edit_hunk,
    find_symbol,
    read_symbol,
    run_scoped_tests,
)
from sg_infer.harness.swe_search import (
    MAX_TOKENS_PER_TURN_CAP,
    ActiveContextFolder,
    CallableLLMBackend,
    LLMResponse,
    OpenAICompatibleBackend,
    SWESearchConfig,
    TreeSearchSWEAgent,
    WorktreeBranchPool,
    build_swe_tool_schemas,
)

# ---------------------------------------------------------------------------
# Helpers: Real Git + Pytest Multi-File Repo Factory & Linear ReAct Baseline
# ---------------------------------------------------------------------------


def _init_git_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fpath = root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "sg-test",
        "GIT_AUTHOR_EMAIL": "sg@local",
        "GIT_COMMITTER_NAME": "sg-test",
        "GIT_COMMITTER_EMAIL": "sg@local",
    }
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
    subprocess.run(["git", "add", "."], cwd=root, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True, env=env)
    return root


def _worktree_count(repo: Path) -> int:
    out = subprocess.check_output(["git", "worktree", "list", "--porcelain"], cwd=repo, text=True)
    return out.count("worktree ")


def _tc(name: str, arguments: dict[str, Any], tid: str = "tc_1") -> dict[str, Any]:
    return {"id": tid, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _run_linear_unbounded_react(
    repo_root: Path,
    issue: str,
    repro_cmd: str,
    regression_cmd: str,
    backend: CallableLLMBackend,
    *,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Legacy Linear Unbounded ReAct baseline (aborts on RepeatedFormatError, no folding, K=1)."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": issue}]
    tools = build_swe_tool_schemas()
    consecutive_format_errors = 0
    for turn in range(1, max_turns + 1):
        resp = backend.generate(messages, tools=tools, temperature=0.0, max_tokens=4096, branch_id="linear", turn=turn)
        if not resp.tool_calls:
            consecutive_format_errors += 1
            if consecutive_format_errors >= 1:
                return {"solved": False, "reason": "RepeatedFormatError", "active_tokens": len(str(messages)) // 4}
        call = resp.tool_calls[0]
        fn = call["function"]["name"]
        args = json.loads(call["function"]["arguments"]) if isinstance(call["function"]["arguments"], str) else call["function"]["arguments"]
        if fn == "read_symbol":
            out = str(read_symbol(repo_root, args["path"], args["symbol_or_lines"]))
        elif fn == "edit_hunk":
            res = edit_hunk(repo_root, args["path"], args["old_str"], args["new_str"], check_syntax=False)
            out = res.diff_preview if res.ok else str(res.error)
        elif fn == "run_scoped_tests":
            proc = subprocess.run(args["test_cmd"], cwd=repo_root, shell=True, capture_output=True, text=True, timeout=10)
            out = (proc.stdout or "") + (proc.stderr or "")
        elif fn == "submit_patch":
            break
        else:
            out = f"unsupported: {fn}"
        messages.append({"role": "assistant", "content": resp.content, "tool_calls": list(resp.tool_calls)})
        messages.append({"role": "tool", "name": fn, "content": out})
    repro = run_scoped_tests(repo_root, repro_cmd, timeout_s=10)
    reg = run_scoped_tests(repo_root, regression_cmd, timeout_s=10)
    diff = capture_clean_git_diff(repo_root)
    return {
        "solved": bool(repro.passed and reg.passed and diff.clean and diff.diff.strip()),
        "reason": "ok" if (repro.passed and reg.passed) else "failed_tests",
        "active_tokens": len(str(messages)) // 4,
    }


# ---------------------------------------------------------------------------
# 1. `code_tools` Tests (AST Repo Map, Symbols, Atomic Syntax Rollback, killpg)
# ---------------------------------------------------------------------------


def test_code_tools_repo_map_symbols_and_boundary(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_map_demo",
        {
            "pkg/__init__.py": "from .core import compute_total\n",
            "pkg/core.py": "def compute_total(xs):\n    return sum(xs)\n\nclass Ledger:\n    def balance(self):\n        return compute_total([1, 2])\n",
            "pkg/api.py": "from pkg.core import compute_total, Ledger\n\ndef handle():\n    return Ledger().balance() + compute_total([3])\n",
            "tests/test_api.py": "from pkg.api import handle\ndef test_h():\n    assert handle() == 6\n",
        },
    )
    rmap = build_repo_map(repo, max_tokens=220)
    assert rmap.estimated_tokens <= 220
    assert rmap.centrality["pkg/core.py"] > rmap.centrality["tests/test_api.py"]

    found = find_symbol(repo, "compute_total")
    assert any(d.path == "pkg/core.py" for d in found.definitions)
    assert any(r.path == "pkg/api.py" for r in found.references)

    span = read_symbol(repo, "pkg/core.py", "Ledger.balance", context=1)
    assert span.ok and "compute_total" in span.content

    with pytest.raises(CodeToolBoundaryError):
        read_symbol(repo, "../outside.py", "1-5")


def test_edit_hunk_atomic_syntax_rollback_and_git_diff_check(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "edit_demo", {"app.py": "def add(a, b):\n    return a - b\n"})
    bad = edit_hunk(repo, "app.py", "return a - b", "return a + (b", check_syntax=True)
    assert not bad.ok and bad.rolled_back and not bad.syntax_valid and "SyntaxError" in (bad.syntax_error or "")
    assert (repo / "app.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a - b\n"

    # Trailing whitespace fails `git diff --check`
    ws_edit = edit_hunk(repo, "app.py", "return a - b", "return a + b   ", check_syntax=True)
    assert ws_edit.ok
    chk_dirty = capture_clean_git_diff(repo)
    assert not chk_dirty.clean

    clean_edit = edit_hunk(repo, "app.py", "return a + b   ", "return a + b", check_syntax=True)
    assert clean_edit.ok
    chk_clean = capture_clean_git_diff(repo)
    assert chk_clean.clean and chk_clean.diff_lines == 2


def test_run_scoped_tests_process_group_sigkill_timeout(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "timeout_demo", {"pidfile.txt": ""})
    pid_file = repo / "child.pid"
    cmd = (
        f"python3 -c \"import pathlib, subprocess, time; "
        f"p = subprocess.Popen(['sleep', '60']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(60)\""
    )
    t0 = time.monotonic()
    res = run_scoped_tests(repo, cmd, timeout_s=1.2)
    elapsed = time.monotonic() - t0
    assert res.timed_out and not res.passed and res.exit_code == 124
    assert elapsed < 6.0
    if pid_file.exists():
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        time.sleep(0.15)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)


# ---------------------------------------------------------------------------
# 2. `ActiveContextFolder` (sg_context ReFold + Built-in Fallback + Unfold)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefer_refold", [True, False])
def test_active_context_folder_immutable_block0_budget_and_unfold(prefer_refold: bool) -> None:
    store = TraceLogStore()
    trace_rec = store.save("RAW_STACK_TRACE_MARKER: line 42 ValueError('bad rate')", label="pytest")
    folder = ActiveContextFolder(max_active_tokens=1600, trace_store=store, prefer_refold=prefer_refold)
    if prefer_refold:
        assert folder.backend_name in ("sg_context.ReFold", "builtin_fallback")
    else:
        assert folder.backend_name == "builtin_fallback"

    sha = folder.lock_block0(
        system_prompt="Fix the bug concisely.",
        issue_text="calculate_tax returns wrong value for negative discount.",
        repo_map="pkg/tax.py: calculate_tax",
        tools=build_swe_tool_schemas(),
    )
    assert len(sha) == 64

    for idx in range(6):
        folder.append_message({"role": "assistant", "content": f"Inspecting step {idx}"}, auto_fold=False)
        folder.append_message(
            {"role": "tool", "name": "read_symbol", "tool_call_id": f"tc_{idx}", "content": f"LOG_{idx} " + ("x" * 2400)},
            auto_fold=True,
        )

    tel = folder.telemetry()
    assert tel["block0_preserved"] is True
    assert tel["folds_performed"] >= 1
    assert tel["active_tokens"] <= 1600

    # Lossless unfold from TraceLogStore AND from folded handle
    unfolded_trace = folder.unfold_trace(trace_rec.ref_id)
    assert "RAW_STACK_TRACE_MARKER" in unfolded_trace
    fold_handles = [m["content"].split("[", 1)[1].split(" ", 1)[0] for m in folder.build_messages() if "fold://" in str(m.get("content", ""))]
    assert fold_handles
    unfolded_fold = folder.unfold_trace(fold_handles[0])
    assert "LOG_0" in unfolded_fold


# ---------------------------------------------------------------------------
# 3. `WorktreeBranchPool` Guaranteed Cleanup & `TreeSearchSWEAgent` Guardrails
# ---------------------------------------------------------------------------


def test_worktree_branch_pool_guaranteed_cleanup_on_exception(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "wt_demo", {"a.py": "x = 1\n"})
    base_count = _worktree_count(repo)
    created_path: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with WorktreeBranchPool(repo) as pool:
            created_path = pool.create_branch("b1_boom")
            (created_path / "a.py").write_text("x = 999\n", encoding="utf-8")
            assert _worktree_count(repo) == base_count + 1
            raise RuntimeError("boom")
    assert _worktree_count(repo) == base_count
    assert created_path is not None and not created_path.exists()
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_swe_search_guardrails_nudge_autocapture_and_scoring(tmp_path: Path) -> None:
    # Verify max_tokens_per_turn hard cap <= 2048
    cfg_cap = SWESearchConfig(max_tokens_per_turn=4096)
    assert cfg_cap.max_tokens_per_turn == MAX_TOKENS_PER_TURN_CAP
    assert SWESearchConfig().max_tokens_per_turn == 1536

    repo = _init_git_repo(
        tmp_path / "score_demo",
        {
            "mathops.py": "def clamp(v, lo, hi):\n    if v < lo:\n        return hi\n    if v > hi:\n        return hi\n    return v\n",
            "tests/test_mathops.py": (
                "from mathops import clamp\n"
                "def test_repro_lower():\n    assert clamp(-5, 0, 10) == 0\n"
                "def test_reg_upper():\n    assert clamp(15, 0, 10) == 10\n"
                "def test_reg_mid():\n    assert clamp(4, 0, 10) == 4\n"
            ),
        },
    )

    def mock_llm(messages: list[dict[str, Any]], *, temperature: float, turn: int, max_tokens: int) -> LLMResponse:
        assert max_tokens <= MAX_TOKENS_PER_TURN_CAP
        # Branch 1 (t=0.0): breaks regression test by always returning lo
        if temperature == 0.0:
            if turn == 1:
                return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "mathops.py", "old_str": "    if v < lo:\n        return hi\n    if v > hi:\n        return hi", "new_str": "    return lo"}),))
            return LLMResponse(tool_calls=(_tc("submit_patch", {"summary": "bad"}),))
        # Branch 2 (t=0.25): passes with verbose 5-line diff + plain-text nudge recovery on turn 1!
        if temperature == 0.25:
            if turn == 1:
                return LLMResponse(content="Let me think about clamp bounds without calling a tool yet.")
            if turn == 2:
                return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "mathops.py", "old_str": "    if v < lo:\n        return hi", "new_str": "    # verbose comment\n    # extra line\n    if v < lo:\n        return lo"}),))
            return LLMResponse(tool_calls=(_tc("submit_patch", {"summary": "verbose"}),))
        # Branches 3 & 4 (t=0.45, 0.65): minimal 2-line diff + auto-capture on plain text (no submit_patch!)
        if turn == 1:
            return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "mathops.py", "old_str": "    if v < lo:\n        return hi", "new_str": "    if v < lo:\n        return lo"}),))
        return LLMResponse(content="Clamp lower bound fixed cleanly; tests now pass!")

    agent = TreeSearchSWEAgent(
        CallableLLMBackend(mock_llm),
        SWESearchConfig(num_branches=4, max_turns_per_branch=4, max_tokens_per_turn=1536),
    )
    res = agent.solve(
        repo,
        "clamp returns hi when v < lo",
        repro_cmd="pytest -q tests/test_mathops.py -k test_repro_lower",
        regression_cmd="pytest -q tests/test_mathops.py",
    )
    assert res.solved and res.worktrees_leaked == 0
    assert res.total_format_nudges == 1  # Branch 2 nudged once without crashing!
    assert res.winning_branch is not None
    # Minimal consensus diff (2 lines, 2 votes) beats verbose diff (4 lines, 1 vote) and broken reg branch!
    assert res.winning_branch.score_tuple == (1, 1, 1, -2, 2)
    assert res.winning_branch.auto_captured is True
    assert "return lo" in res.winning_diff


def test_openai_compatible_backend_roundtrip(tmp_path: Path) -> None:
    received: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            received.append(body)
            resp = {"choices": [{"message": {"content": "ok", "tool_calls": [_tc("submit_patch", {})]}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        port = server.server_address[1]
        backend = OpenAICompatibleBackend(f"http://127.0.0.1:{port}", "maple-26b")
        out = backend.generate([{"role": "user", "content": "hi"}], tools=build_swe_tool_schemas(), temperature=0.0, max_tokens=4096, branch_id="b1", turn=1)
        assert out.prompt_tokens == 10 and len(out.tool_calls) == 1
        assert received[0]["max_tokens"] == MAX_TOKENS_PER_TURN_CAP
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# 4. 5-Repo Real `git` + `pytest` Multi-File Benchmark: Linear ReAct vs TreeSearch K=4
# ---------------------------------------------------------------------------


def _build_5_repo_benchmark(base: Path) -> list[dict[str, Any]]:
    """5 real multi-file git+pytest repos mirroring SWE-bench Lite failure modes."""
    specs = [
        # 1: Plain-text monologue turn causes Linear ReAct RepeatedFormatError; TreeSearch nudges & solves
        {
            "name": "ledger_calc",
            "issue": "apply_discount subtracts tax before discount instead of after discount.",
            "files": {
                "ledger/__init__.py": "",
                "ledger/rates.py": "def tax_amount(subtotal, rate):\n    return round(subtotal * rate, 2)\n",
                "ledger/calc.py": "from .rates import tax_amount\ndef apply_discount(subtotal, pct, tax_rate):\n    return round(subtotal + tax_amount(subtotal, tax_rate) - subtotal * pct, 2)\n",
                "tests/test_ledger.py": "from ledger.calc import apply_discount\ndef test_repro():\n    assert apply_discount(100.0, 0.2, 0.1) == 88.0\ndef test_reg_zero():\n    assert apply_discount(50.0, 0.0, 0.1) == 55.0\n",
            },
            "repro_cmd": "pytest -q tests/test_ledger.py -k test_repro",
            "regression_cmd": "pytest -q tests/test_ledger.py",
            "fix": ("ledger/calc.py", "return round(subtotal + tax_amount(subtotal, tax_rate) - subtotal * pct, 2)", "disc = subtotal * (1.0 - pct)\n    return round(disc + tax_amount(disc, tax_rate), 2)"),
            "mode": "format_nudge",
        },
        # 2: Verbose log amnesia in unbounded ReAct (>5K chars); ActiveContextFolder folds <4K & solves
        {
            "name": "route_matcher",
            "issue": "normalize_path drops leading slash when query string is present.",
            "files": {
                "router/__init__.py": "",
                "router/query.py": "def strip_query(raw):\n    return raw.split('?', 1)[0]\n",
                "router/path.py": "from .query import strip_query\ndef normalize_path(raw):\n    clean = strip_query(raw).strip('/')\n    return clean if '?' in raw else '/' + clean\n",
                "tests/test_router.py": "from router.path import normalize_path\ndef test_repro():\n    assert normalize_path('/users/list/?page=2') == '/users/list'\ndef test_reg_plain():\n    assert normalize_path('/items/') == '/items'\n",
            },
            "repro_cmd": "pytest -q tests/test_router.py -k test_repro",
            "regression_cmd": "pytest -q tests/test_router.py",
            "fix": ("router/path.py", "return clean if '?' in raw else '/' + clean", "return '/' + clean"),
            "mode": "context_fold",
        },
        # 3: Greedy t=0.0 picks wrong fix breaking regressions; K=4 temperature exploration finds clean fix
        {
            "name": "cache_ttl",
            "issue": "TTLCache.get returns expired entries when now == expires_at.",
            "files": {
                "cache/__init__.py": "",
                "cache/clock.py": "def is_expired(now, expires_at):\n    return now > expires_at\n",
                "cache/store.py": "from .clock import is_expired\nclass TTLCache:\n    def __init__(self):\n        self._d = {}\n    def put(self, k, v, expires_at):\n        self._d[k] = (v, expires_at)\n    def get(self, k, now):\n        if k not in self._d:\n            return None\n        v, exp = self._d[k]\n        return None if is_expired(now, exp) else v\n",
                "tests/test_cache.py": "from cache.store import TTLCache\ndef test_repro():\n    c = TTLCache(); c.put('a', 1, 10); assert c.get('a', 10) is None\ndef test_reg_alive():\n    c = TTLCache(); c.put('a', 1, 10); assert c.get('a', 9) == 1\n",
            },
            "repro_cmd": "pytest -q tests/test_cache.py -k test_repro",
            "regression_cmd": "pytest -q tests/test_cache.py",
            "fix": ("cache/clock.py", "return now > expires_at", "return now >= expires_at"),
            "wrong_greedy": ("cache/clock.py", "return now > expires_at", "return True"),
            "mode": "temp_search",
        },
        # 4: Syntax error on first edit corrupts repo in unchecked linear ReAct; AST edit_hunk rolls back & recovers
        {
            "name": "schema_merge",
            "issue": "deep_merge mutates base dict instead of returning a new merged copy.",
            "files": {
                "cfg/__init__.py": "",
                "cfg/copyutil.py": "import copy\ndef clone_dict(d):\n    return copy.deepcopy(d)\n",
                "cfg/merge.py": "from .copyutil import clone_dict\ndef deep_merge(base, override):\n    out = base\n    for k, v in override.items():\n        out[k] = deep_merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v\n    return out\n",
                "tests/test_merge.py": "from cfg.merge import deep_merge\ndef test_repro():\n    a = {'x': {'y': 1}}; res = deep_merge(a, {'x': {'z': 2}})\n    assert res == {'x': {'y': 1, 'z': 2}} and a == {'x': {'y': 1}}\ndef test_reg_flat():\n    assert deep_merge({'a': 1}, {'b': 2}) == {'a': 1, 'b': 2}\n",
            },
            "repro_cmd": "pytest -q tests/test_merge.py -k test_repro",
            "regression_cmd": "pytest -q tests/test_merge.py",
            "fix": ("cfg/merge.py", "out = base", "out = clone_dict(base)"),
            "mode": "syntax_rollback",
        },
        # 5: Consensus across K=4 branches + auto-capture without explicit submit_patch
        {
            "name": "interval_sched",
            "issue": "merge_intervals fails to merge touching intervals [1, 3] and [3, 5].",
            "files": {
                "sched/__init__.py": "",
                "sched/pred.py": "def overlaps(a_end, b_start):\n    return b_start < a_end\n",
                "sched/merge.py": "from .pred import overlaps\ndef merge_intervals(items):\n    out = []\n    for s, e in sorted(items):\n        if out and overlaps(out[-1][1], s):\n            out[-1] = (out[-1][0], max(out[-1][1], e))\n        else:\n            out.append((s, e))\n    return out\n",
                "tests/test_sched.py": "from sched.merge import merge_intervals\ndef test_repro():\n    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]\ndef test_reg_disjoint():\n    assert merge_intervals([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]\n",
            },
            "repro_cmd": "pytest -q tests/test_sched.py -k test_repro",
            "regression_cmd": "pytest -q tests/test_sched.py",
            "fix": ("sched/pred.py", "return b_start < a_end", "return b_start <= a_end"),
            "mode": "autocapture_consensus",
        },
    ]
    for s in specs:
        s["repo_linear"] = _init_git_repo(base / f"{s['name']}_linear", s["files"])
        s["repo_tree"] = _init_git_repo(base / f"{s['name']}_tree", s["files"])
    return specs


def test_5_repo_benchmark_linear_react_vs_tree_search_k4(tmp_path: Path) -> None:
    specs = _build_5_repo_benchmark(tmp_path / "bench5")
    linear_solved = 0
    tree_solved = 0

    for spec in specs:
        mode = spec["mode"]
        fpath, old_s, new_s = spec["fix"]

        def make_model(m: str, fp: str, o: str, n: str, wrong: Any) -> CallableLLMBackend:
            def _fn(messages: list[dict[str, Any]], *, temperature: float, turn: int) -> LLMResponse:
                ctx_chars = sum(len(str(x.get("content", ""))) for x in messages)
                if m == "format_nudge":
                    if turn == 1:
                        return LLMResponse(content="Thinking: discount must happen before tax.")
                    if turn == 2:
                        return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": n}),))
                    return LLMResponse(tool_calls=(_tc("submit_patch", {}),))
                if m == "context_fold":
                    if turn == 1:
                        return LLMResponse(tool_calls=(_tc("run_scoped_tests", {"test_cmd": "python3 -c \"print('NOISE ' * 3000)\""}),))
                    # Simulate Gemma-4 sliding-window amnesia if context exceeds 4K tokens (16K chars)
                    if ctx_chars > 14000:
                        return LLMResponse(content="Lost track of issue due to long log.")
                    if turn == 2:
                        return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": n}),))
                    return LLMResponse(tool_calls=(_tc("submit_patch", {}),))
                if m == "temp_search":
                    if temperature == 0.0:
                        wfp, wo, wn = wrong
                        return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": wfp, "old_str": wo, "new_str": wn}),)) if turn == 1 else LLMResponse(tool_calls=(_tc("submit_patch", {}),))
                    return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": n}),)) if turn == 1 else LLMResponse(tool_calls=(_tc("submit_patch", {}),))
                if m == "syntax_rollback":
                    if turn == 1:
                        return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": "out = clone_dict(base"}),))
                    if turn == 2:
                        return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": n}),))
                    return LLMResponse(tool_calls=(_tc("submit_patch", {}),))
                # autocapture_consensus
                if turn == 1:
                    return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": fp, "old_str": o, "new_str": n}),))
                return LLMResponse(content="Fixed interval overlap boundary.")

            return CallableLLMBackend(_fn)

        backend = make_model(mode, fpath, old_s, new_s, spec.get("wrong_greedy"))
        lin = _run_linear_unbounded_react(
            spec["repo_linear"], spec["issue"], spec["repro_cmd"], spec["regression_cmd"], backend
        )
        if lin["solved"]:
            linear_solved += 1

        agent = TreeSearchSWEAgent(
            backend,
            SWESearchConfig(num_branches=4, max_turns_per_branch=5, max_active_context_tokens=3200),
        )
        tree = agent.solve(
            spec["repo_tree"], spec["issue"], repro_cmd=spec["repro_cmd"], regression_cmd=spec["regression_cmd"]
        )
        assert tree.worktrees_leaked == 0
        assert tree.solved, f"TreeSearchSWEAgent failed on {spec['name']}: {tree.to_dict()}"
        tree_solved += 1

    assert tree_solved == 5
    assert linear_solved == 0
    assert tree_solved > linear_solved


def test_swe_search_step_prm_turn5_branch_pruning(tmp_path: Path) -> None:
    """Verify CodingStepPRM Turn-5 gate prunes failing dead-end branches at turn 5 (saving turns 6–8)."""
    repo = _init_git_repo(
        tmp_path / "prm_repo",
        {
            "calc.py": "def double_it(x: int) -> int:\n    return x + 1\n",
            "test_calc.py": (
                "from calc import double_it\n\n"
                "def test_double():\n"
                "    assert double_it(5) == 10\n"
            ),
        },
    )

    def _mock_llm(messages, *, branch_id="", turn=1, **_kw):
        # Branch 1 fixes cleanly in 2 turns; Branch 2 gets stuck in plain-text format errors forever
        if branch_id.startswith("b1_"):
            if turn == 1:
                return LLMResponse(
                    tool_calls=(
                        _tc(
                            "edit_hunk",
                            {
                                "path": "calc.py",
                                "old_str": "return x + 1",
                                "new_str": "return x * 2",
                            },
                        ),
                    )
                )
            return LLMResponse(tool_calls=(_tc("submit_patch", {"summary": "fixed"}),))
        return LLMResponse(content="Still thinking without emitting a tool call...")

    agent = TreeSearchSWEAgent(
        CallableLLMBackend(_mock_llm),
        SWESearchConfig(
            num_branches=2,
            max_turns_per_branch=8,
            enable_step_prm=True,
            prm_backend="heuristic",
            prm_prune_turn=5,
            early_stop_on_verified=False,
        ),
    )
    res = agent.solve(
        repo,
        "double_it(5) returns 6 instead of 10.",
        repro_cmd="pytest -q test_calc.py",
    )
    assert res.solved is True
    assert res.worktrees_leaked == 0
    assert len(res.branches) == 2
    b1, b2 = res.branches[0], res.branches[1]
    assert b1.repro_passed is True and b1.prm_pruned is False
    assert b2.prm_pruned is True
    assert b2.turns_used == 5
    assert b2.prm_p_resolve is not None and b2.prm_p_resolve < 0.5


def test_swe_search_native_batch_backend_turn1_shared_prefix(tmp_path: Path) -> None:
    """Verify NativeBatchLLMBackend runs ONE shared-prefix B=4 batch on Turn 1 and solves cleanly."""
    from types import SimpleNamespace

    from sg_infer.harness.swe_search import NativeBatchLLMBackend

    repo = _init_git_repo(
        tmp_path / "batch_repo",
        {
            "mathx.py": "def triple(n: int) -> int:\n    return n * 2\n",
            "test_mathx.py": (
                "from mathx import triple\n\n"
                "def test_triple():\n"
                "    assert triple(4) == 12\n"
            ),
        },
    )

    recorded_batches: list[dict] = []

    class _FakeNativeEngine:
        tokenizer = None

        def generate_batch_shared_prefix(
            self,
            prompt,
            *,
            batch_size=4,
            max_new_tokens=128,
            temperatures=0.0,
            top_p=0.95,
            seed=None,
            reuse_prefix=True,
            compact_finished=True,
        ):
            recorded_batches.append(
                {
                    "batch_size": batch_size,
                    "temperatures": list(temperatures),
                    "reuse_prefix": reuse_prefix,
                }
            )
            texts = [
                '{"tool": "edit_hunk", "args": {"path": "mathx.py", "old_str": "return n * 2", "new_str": "return n * 3"}}'
                for _ in range(batch_size)
            ]
            return SimpleNamespace(
                texts=texts,
                token_ids=[[1, 2, 3] for _ in range(batch_size)],
                prompt_tokens=120,
            )

        def generate(self, prompt, *, max_new_tokens=128, reuse_prefix=True):
            return SimpleNamespace(
                text='{"tool": "submit_patch", "args": {"summary": "done"}}',
                prompt_tokens=140,
                generated_tokens=8,
            )

    backend = NativeBatchLLMBackend(_FakeNativeEngine(), seed=7)
    agent = TreeSearchSWEAgent(
        backend,
        SWESearchConfig(
            num_branches=4,
            max_turns_per_branch=3,
            early_stop_on_verified=False,
        ),
    )
    res = agent.solve(
        repo,
        "triple(4) should return 12.",
        repro_cmd="pytest -q test_mathx.py",
    )
    assert res.solved is True
    assert res.worktrees_leaked == 0
    assert backend.batch_calls == 1
    assert len(recorded_batches) >= 1
    assert recorded_batches[0]["batch_size"] == 4
    assert recorded_batches[0]["reuse_prefix"] is True
    assert recorded_batches[0]["temperatures"] == [0.0, 0.25, 0.45, 0.65]


# ---------------------------------------------------------------------------
# 5. ExecStepPRM Auto-Wiring, Fallback & Lazy 4B Q4 Tie-Breaker Tests
# ---------------------------------------------------------------------------


class _FakePRMTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text == " PASS":
            return [42]
        if text == " FAIL":
            return [99]
        return list(range(1, max(2, len(text) // 4)))


class _FakePRMMetalEngine:
    def __init__(self, model_path: str, margin_fn: Any, closed_log: list[str]) -> None:
        self.model_path = model_path
        self.tokenizer = _FakePRMTokenizer()
        self._margin_fn = margin_fn
        self._closed_log = closed_log
        self.closed = False

    def prefill_with_prefix_reuse(self, prompt: str, *, return_logits: bool = False) -> tuple[int, Any, int]:
        import numpy as np

        logits = np.zeros(128, dtype=np.float32)
        margin = float(self._margin_fn(prompt))
        logits[42] = margin
        logits[99] = 0.0
        return (42 if margin >= 0 else 99), (logits if return_logits else None), 64

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._closed_log.append(self.model_path)


def test_swe_search_prm_auto_discovery_and_heuristic_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sg_infer.engine.native_metal as native_metal_mod

    fast_dir = tmp_path / "coding-step-prm-qwen3-1.7b-q4"
    fast_dir.mkdir()
    (fast_dir / "config.json").write_text("{}", encoding="utf-8")
    (fast_dir / "model.safetensors").write_bytes(b"fake")

    loaded_paths: list[str] = []
    closed_paths: list[str] = []

    def _fake_from_pretrained(cls: Any, path: str, *, max_seq_len: int = 1024, **_kw: Any) -> _FakePRMMetalEngine:
        loaded_paths.append(path)
        return _FakePRMMetalEngine(path, lambda _p: 1.5, closed_paths)

    monkeypatch.setattr(
        native_metal_mod.NativeMetalEngine,
        "from_pretrained",
        classmethod(_fake_from_pretrained),
    )

    dummy_backend = CallableLLMBackend(lambda _m: LLMResponse(content="ok"))

    # 1. Auto-discovery loads 1.7b-q4 on sg_metal
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(fast_dir))
    agent = TreeSearchSWEAgent(
        dummy_backend,
        SWESearchConfig(enable_step_prm=True, prm_model_path="auto", prm_backend="auto"),
    )
    assert agent.step_prm is not None
    assert agent.step_prm.backend == "sg_metal"
    assert agent.step_prm.model_path == fast_dir.resolve()
    assert loaded_paths == [str(fast_dir.resolve())]
    agent.close()
    assert closed_paths == [str(fast_dir.resolve())]

    # 2. prm_model_path=None and prm_backend="heuristic" NEVER touch Metal
    loaded_paths.clear()
    agent_none = TreeSearchSWEAgent(
        dummy_backend,
        SWESearchConfig(enable_step_prm=True, prm_model_path=None, prm_backend="auto"),
    )
    assert agent_none.step_prm is not None and agent_none.step_prm.backend == "heuristic"
    agent_heur = TreeSearchSWEAgent(
        dummy_backend,
        SWESearchConfig(enable_step_prm=True, prm_model_path="auto", prm_backend="heuristic"),
    )
    assert agent_heur.step_prm is not None and agent_heur.step_prm.backend == "heuristic"
    assert loaded_paths == []

    # 3. Missing SPRUCE_PRM_MODEL_DIR gracefully falls back to heuristic without touching Metal
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(tmp_path / "does-not-exist"))
    agent_missing = TreeSearchSWEAgent(
        dummy_backend,
        SWESearchConfig(enable_step_prm=True, prm_model_path="auto", prm_backend="auto"),
    )
    assert agent_missing.step_prm is not None and agent_missing.step_prm.backend == "heuristic"
    assert loaded_paths == []

    # 4. Graceful fallback to heuristic when sg_metal load raises
    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(fast_dir))

    def _boom_from_pretrained(cls: Any, path: str, **_kw: Any) -> Any:
        raise RuntimeError("Metal device unavailable")

    monkeypatch.setattr(
        native_metal_mod.NativeMetalEngine,
        "from_pretrained",
        classmethod(_boom_from_pretrained),
    )
    for req_backend in ("auto", "sg_metal"):
        agent_fb = TreeSearchSWEAgent(
            dummy_backend,
            SWESearchConfig(enable_step_prm=True, prm_model_path="auto", prm_backend=req_backend),
        )
        assert agent_fb.step_prm is not None
        assert agent_fb.step_prm.backend == "heuristic"
        assert agent_fb.step_prm.model_path is None


def test_swe_search_lazy_tiebreaker_not_invoked_for_zero_or_one_passing_patch(
    tmp_path: Path,
) -> None:
    repo = _init_git_repo(
        tmp_path / "tb_skip_repo",
        {
            "calc.py": "def scale(x: int) -> int:\n    return x\n",
            "tests/test_calc.py": "from calc import scale\ndef test_s():\n    assert scale(3) == 6\n",
        },
    )

    tb_calls: list[str] = []

    class _TrackingTieBreaker:
        def score_branch(self, issue: str, repo_map: str, branch: Any, **_kw: Any) -> Any:
            tb_calls.append(branch.branch_id)
            raise AssertionError("Tie-breaker must NOT be invoked for <2 distinct passing patches")

    # Case A: 0 passing patches (both branches fail)
    def _all_fail(_msgs: Any, *, turn: int = 1, **_kw: Any) -> LLMResponse:
        if turn == 1:
            return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "return x + 1"}),))
        return LLMResponse(tool_calls=(_tc("submit_patch", {}),))

    agent_zero = TreeSearchSWEAgent(
        CallableLLMBackend(_all_fail),
        SWESearchConfig(
            num_branches=2,
            max_turns_per_branch=3,
            enable_step_prm=True,
            prm_backend="heuristic",
            enable_prm_tiebreaker=True,
            early_stop_on_verified=False,
        ),
        tiebreaker_prm=_TrackingTieBreaker(),
    )
    res_zero = agent_zero.solve(repo, "scale(x) should multiply x by 2", repro_cmd="pytest -q tests/test_calc.py")
    assert res_zero.solved is False
    assert res_zero.prm_tiebreaker_used is False
    assert res_zero.prm_tiebreaker_scores == {}
    assert tb_calls == []

    # Case B: 2 branches produce the EXACT SAME passing patch (1 distinct diff_sha256)
    def _same_pass(_msgs: Any, *, turn: int = 1, **_kw: Any) -> LLMResponse:
        if turn == 1:
            return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "return x * 2"}),))
        return LLMResponse(tool_calls=(_tc("submit_patch", {}),))

    agent_one = TreeSearchSWEAgent(
        CallableLLMBackend(_same_pass),
        SWESearchConfig(
            num_branches=2,
            max_turns_per_branch=3,
            enable_step_prm=True,
            prm_backend="heuristic",
            enable_prm_tiebreaker=True,
            early_stop_on_verified=False,
        ),
        tiebreaker_prm=_TrackingTieBreaker(),
    )
    res_one = agent_one.solve(repo, "scale(x) should multiply x by 2", repro_cmd="pytest -q tests/test_calc.py")
    assert res_one.solved is True
    assert res_one.prm_tiebreaker_used is False
    assert res_one.prm_tiebreaker_scores == {}
    assert res_one.prm_backend_used == "heuristic"
    assert tb_calls == []


def test_swe_search_lazy_tiebreaker_selects_higher_prm_scored_passing_patch(
    tmp_path: Path,
) -> None:
    from sg_infer.harness.coding_step_prm import BranchScore

    repo = _init_git_repo(
        tmp_path / "tb_pick_repo",
        {
            "calc.py": "def scale(x: int) -> int:\n    return x\n",
            "tests/test_calc.py": "from calc import scale\ndef test_s():\n    assert scale(3) == 6\n",
        },
    )

    def _two_distinct_passing(_msgs: Any, *, temperature: float = 0.0, turn: int = 1, **_kw: Any) -> LLMResponse:
        if temperature == 0.0:
            # Shorter 2-line public-test overfit hack: wins on -diff_lines without PRM tie-breaker!
            if turn == 1:
                return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "return x + 3"}),))
            return LLMResponse(tool_calls=(_tc("submit_patch", {"summary": "hack"}),))
        # General fix with extra comment line (3 diff lines: loses on -diff_lines without tie-breaker!)
        if turn == 1:
            return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "# double any input\n    return x * 2"}),))
        return LLMResponse(tool_calls=(_tc("submit_patch", {"summary": "general"}),))

    scored_branches: list[str] = []

    class _DeterministicTieBreaker:
        def score_branch(self, issue: str, repo_map: str, branch: Any, **_kw: Any) -> BranchScore:
            scored_branches.append(branch.branch_id)
            is_general = "x * 2" in branch.current_diff
            return BranchScore(
                branch_id=branch.branch_id,
                p_resolve=0.92 if is_general else 0.19,
                p_progress=0.90 if is_general else 0.40,
                p_fatal_loop=0.02,
                llm_margin=2.4 if is_general else -1.5,
                fast_killed=False,
                reasons=("general_fix",) if is_general else ("public_overfit",),
                latency_ms=12.0,
                prefix_reused_tokens=64,
                backend="sg_metal",
            )

    agent = TreeSearchSWEAgent(
        CallableLLMBackend(_two_distinct_passing),
        SWESearchConfig(
            num_branches=2,
            temperatures=(0.0, 0.45),
            max_turns_per_branch=3,
            enable_step_prm=True,
            prm_backend="heuristic",
            enable_prm_tiebreaker=True,
            early_stop_on_verified=False,
        ),
        tiebreaker_prm=_DeterministicTieBreaker(),
    )
    res = agent.solve(repo, "scale(x) should multiply x by 2 for all integers", repro_cmd="pytest -q tests/test_calc.py")
    assert res.solved is True
    assert res.worktrees_leaked == 0
    assert res.prm_tiebreaker_used is True
    assert set(scored_branches) == {"b1_t00", "b2_t45"}
    assert res.prm_tiebreaker_scores == {"b1_t00": 0.19, "b2_t45": 0.92}
    assert res.winning_branch is not None
    assert res.winning_branch.branch_id == "b2_t45"
    assert "return x * 2" in res.winning_diff
    as_dict = res.to_dict()
    assert as_dict["prm_tiebreaker_used"] is True
    assert as_dict["prm_tiebreaker_scores"]["b2_t45"] == 0.92

    # When enable_prm_tiebreaker=False, tie-breaker does NOT fire and shorter hack wins by -diff_lines
    scored_branches.clear()
    agent_no_tb = TreeSearchSWEAgent(
        CallableLLMBackend(_two_distinct_passing),
        SWESearchConfig(
            num_branches=2,
            temperatures=(0.0, 0.45),
            max_turns_per_branch=3,
            enable_step_prm=True,
            prm_backend="heuristic",
            enable_prm_tiebreaker=False,
            early_stop_on_verified=False,
        ),
        tiebreaker_prm=_DeterministicTieBreaker(),
    )
    res_no_tb = agent_no_tb.solve(repo, "scale(x) should multiply x by 2 for all integers", repro_cmd="pytest -q tests/test_calc.py")
    assert res_no_tb.solved is True
    assert res_no_tb.prm_tiebreaker_used is False
    assert res_no_tb.prm_tiebreaker_scores == {}
    assert scored_branches == []
    assert res_no_tb.winning_branch is not None and res_no_tb.winning_branch.branch_id == "b1_t00"


def test_swe_search_lazy_tiebreaker_auto_loads_and_closes_4b_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sg_infer.engine.native_metal as native_metal_mod

    fast_dir = tmp_path / "coding-step-prm-qwen3-1.7b-q4"
    tb_dir = tmp_path / "coding-step-prm-qwen3-4b-q4"
    for d in (fast_dir, tb_dir):
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"fake")

    monkeypatch.setenv("SPRUCE_PRM_MODEL_DIR", str(fast_dir))
    monkeypatch.setenv("SPRUCE_PRM_TIEBREAKER_MODEL_DIR", str(tb_dir))

    loaded_paths: list[str] = []
    closed_paths: list[str] = []

    def _fake_from_pretrained(cls: Any, path: str, *, max_seq_len: int = 1024, **_kw: Any) -> _FakePRMMetalEngine:
        loaded_paths.append(path)
        return _FakePRMMetalEngine(
            path,
            lambda prompt: 3.0 if "x * 2" in prompt else -2.0,
            closed_paths,
        )

    monkeypatch.setattr(
        native_metal_mod.NativeMetalEngine,
        "from_pretrained",
        classmethod(_fake_from_pretrained),
    )

    repo = _init_git_repo(
        tmp_path / "tb_lazy_4b_repo",
        {
            "calc.py": "def scale(x: int) -> int:\n    return x\n",
            "tests/test_calc.py": "from calc import scale\ndef test_s():\n    assert scale(3) == 6\n",
        },
    )

    def _two_passing(_msgs: Any, *, temperature: float = 0.0, turn: int = 1, **_kw: Any) -> LLMResponse:
        if temperature == 0.0:
            if turn == 1:
                return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "return x + 3"}),))
            return LLMResponse(tool_calls=(_tc("submit_patch", {}),))
        if turn == 1:
            return LLMResponse(tool_calls=(_tc("edit_hunk", {"path": "calc.py", "old_str": "return x", "new_str": "# general\n    return x * 2"}),))
        return LLMResponse(tool_calls=(_tc("submit_patch", {}),))

    agent = TreeSearchSWEAgent(
        CallableLLMBackend(_two_passing),
        SWESearchConfig(
            num_branches=2,
            temperatures=(0.0, 0.45),
            max_turns_per_branch=3,
            enable_step_prm=True,
            prm_model_path="auto",
            prm_backend="auto",
            enable_prm_tiebreaker=True,
            prm_tiebreaker_model_path="auto",
            early_stop_on_verified=False,
        ),
    )
    # Only fast 1.7b-q4 loaded at init; 4b-q4 MUST remain unloaded until a multi-patch tie occurs!
    assert loaded_paths == [str(fast_dir.resolve())]
    assert closed_paths == []

    res = agent.solve(repo, "scale(x) should multiply x by 2 for all integers", repro_cmd="pytest -q tests/test_calc.py")
    assert res.solved is True
    assert res.prm_backend_used == "sg_metal"
    assert res.prm_model_used == str(fast_dir.resolve())
    assert res.prm_tiebreaker_used is True
    assert res.winning_branch is not None and res.winning_branch.branch_id == "b2_t45"
    assert "return x * 2" in res.winning_diff
    # 4b-q4 was lazily loaded during solve() AND cleanly closed afterward!
    assert loaded_paths == [str(fast_dir.resolve()), str(tb_dir.resolve())]
    assert closed_paths == [str(tb_dir.resolve())]

    agent.close()
    assert closed_paths == [str(tb_dir.resolve()), str(fast_dir.resolve())]
