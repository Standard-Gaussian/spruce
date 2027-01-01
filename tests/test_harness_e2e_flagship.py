"""Live End-to-End Flagship Tests for ``sg-harness`` + ``sg-infer`` on Apple Silicon.

Executes the real 4-task autonomous software engineering benchmark (``run_harness_eval_benchmark``)
against cached local ``Qwen/Qwen3-4B-Instruct-2507`` (4-bit) over an in-process ``MLXLocalBackend``
FastAPI server (``StreamingASGITransport``) — ZERO mock model responses!

Verifies:
1. Isolated temporary git workspace fixtures and failing baseline ``pytest`` setups.
2. Clean end-to-end execution across all 4 real autonomous coding tasks with high real pass rate
   (real ``pytest -q`` exit code 0 in isolated git workspaces!).
3. 100% ``llguidance`` tool-call parse & JSON Schema validity (``01-calls`` evaluator) and real
   mid-stream read-only ``SpeculativeToolPrefetcher`` hits.
4. Real ``RadixPrefixCache`` multi-turn warm prefix reuse, ``PrefixLockedSession`` invariants,
   and ``AdaptiveEffortRouter`` failure escalation telemetry.
5. Concurrent 3-way forked read-only subagent research via ``spawn_read_only_subagents`` with
   >70% Turn-1 shared-prefix cache reuse across children, zero mutating calls allowed, workspace
   immutability, and accurate synthesis.
6. Structured JSON and Markdown benchmark report generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sg_infer.config import resolve_local_model
from sg_infer.harness.eval_benchmark import (
    DEFAULT_EVAL_MODEL,
    TASK_IDS,
    HarnessEvalBenchmarkReport,
    _run_pytest_verification,
    build_task1_bugfix_workspace,
    build_task2_investigation_workspace,
    build_task3_tdd_workspace,
    build_task4_subagent_workspace,
    run_harness_eval_benchmark,
)

QWEN3_4B_PATH = resolve_local_model(DEFAULT_EVAL_MODEL)


# ---------------------------------------------------------------------------
# 1. Workspace Fixture Sanity Tests (Fast, Deterministic)
# ---------------------------------------------------------------------------


def test_workspace_builders_create_real_git_repos_and_failing_baselines(tmp_path: Path) -> None:
    """Verify all 4 benchmark workspaces are genuine git repos with authentic initial states."""
    ws1 = build_task1_bugfix_workspace(tmp_path / "t1")
    assert (ws1 / ".git").is_dir()
    assert (ws1 / "stats_lib.py").is_file()
    assert (ws1 / "test_stats.py").is_file()
    res1 = _run_pytest_verification(ws1)
    assert res1["exit_code"] != 0
    assert "3 failed" in res1["stdout"]

    ws2 = build_task2_investigation_workspace(tmp_path / "t2")
    assert (ws2 / ".git").is_dir()
    py_files = sorted(p.name for p in ws2.glob("*.py"))
    assert py_files == [
        "auth.py",
        "config.py",
        "gateway.py",
        "rate_limiter.py",
        "replication.py",
        "storage.py",
    ]

    ws3 = build_task3_tdd_workspace(tmp_path / "t3")
    assert (ws3 / ".git").is_dir()
    assert (ws3 / "ring_buffer.py").is_file()
    assert (ws3 / "test_ring_buffer.py").is_file()
    res3 = _run_pytest_verification(ws3)
    assert res3["exit_code"] != 0
    assert "7 failed" in res3["stdout"]

    ws4 = build_task4_subagent_workspace(tmp_path / "t4")
    assert (ws4 / ".git").is_dir()
    for fname in ("README.md", "billing.py", "ledger.py", "fraud.py"):
        assert (ws4 / fname).is_file()


# ---------------------------------------------------------------------------
# 2. Live Apple Silicon Qwen3-4B-Instruct-2507 (4-bit) End-to-End Fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen3_4b_live_report(tmp_path_factory: pytest.TempPathFactory) -> HarnessEvalBenchmarkReport:
    """Execute the full 4-task live benchmark ONCE on cached Qwen3-4B-Instruct-2507 (4-bit)."""
    if QWEN3_4B_PATH is None:
        pytest.skip(
            f"Local cached {DEFAULT_EVAL_MODEL} not found (zero-download guard)."
        )

    out_dir = tmp_path_factory.mktemp("flagship_harness_reports")
    ws_parent = tmp_path_factory.mktemp("flagship_harness_workspaces")
    report = run_harness_eval_benchmark(
        model_ref=DEFAULT_EVAL_MODEL,
        workspace_parent=ws_parent,
        output_dir=out_dir,
        write_reports=True,
        quantize_bits=4,
        max_turns=10,
        max_tokens=1024,
        wired_memory=False,
    )

    print(
        f"\n[FLAGSHIP LIVE E2E {report.model}] passed={report.tasks_passed}/{report.tasks_total} "
        f"({report.pass_rate*100:.1f}%) | wall={report.total_wall_clock_s:.2f}s | "
        f"tools={report.overall_tool_calls} (parse={report.overall_tool_parse_valid_rate*100:.0f}%, "
        f"schema={report.overall_tool_schema_valid_rate*100:.0f}%) | "
        f"warm_prefix_hit={report.overall_warm_prefix_hit_rate*100:.1f}% | "
        f"subagent_t1_hit={report.subagent_turn1_mean_prefix_hit_rate*100:.1f}% | "
        f"prefetch_hits={report.overall_prefetch_hits} (-{report.overall_prefetch_saved_ms:.2f}ms)"
    )
    return report


# ---------------------------------------------------------------------------
# 3. Live End-to-End Verification Tests
# ---------------------------------------------------------------------------


def test_flagship_e2e_all_4_tasks_run_cleanly_with_high_pass_rate(
    qwen3_4b_live_report: HarnessEvalBenchmarkReport,
) -> None:
    """All 4 real tasks execute without crashes and achieve high real pass rate with green pytest."""
    report = qwen3_4b_live_report
    assert report.tasks_total == 4
    assert [t.task_id for t in report.tasks] == list(TASK_IDS)

    # Zero runtime/HTTP/Metal crashes across all 4 tasks
    for task in report.tasks:
        assert task.stop_reason != "error", f"{task.task_id} crashed: {task.failure_reasons}"
        assert task.num_turns >= 2, f"{task.task_id} did not run multi-turn loop"
        assert task.total_tool_calls >= 1, f"{task.task_id} emitted 0 tool calls"

    # High real autonomous pass rate (>= 75%, i.e. at least 3/4 passing!)
    assert report.pass_rate >= 0.75, (
        f"Expected >= 75% pass rate on live Qwen3-4B-Instruct-2507 (4-bit), "
        f"got {report.tasks_passed}/{report.tasks_total}: {report.failure_modes_observed}"
    )

    by_id = {t.task_id: t for t in report.tasks}

    # Task 1: Real pytest transitions from failing baseline -> exit code 0!
    t1 = by_id["fix_bug_and_verify"]
    assert t1.passed is True, f"Task 1 failed: {t1.failure_reasons}"
    assert t1.verification_details["baseline_pytest_exit_code"] != 0
    assert t1.verification_details["final_pytest"]["exit_code"] == 0
    assert "7 passed" in t1.verification_details["final_pytest"]["stdout"]

    # Task 2: Exact factual multi-file QA with read-only discipline
    t2 = by_id["multi_file_prefetch_qa"]
    assert t2.passed is True, f"Task 2 failed: {t2.failure_reasons}"
    assert t2.verification_details["factual_checks_passed"] == t2.verification_details["factual_checks_total"]
    assert t2.verification_details["workspace_unchanged"] is True
    assert len(t2.verification_details["distinct_files_read"]) >= 4

    # Task 3: Agent genuinely edited ring_buffer.py, ran pytest, and progressed well past baseline
    t3 = by_id["implement_feature_tdd"]
    assert "run_shell" in t3.tool_names_used
    assert any(n in ("edit_file", "write_file") for n in t3.tool_names_used)
    t3_stdout = t3.verification_details["final_pytest"]["stdout"]
    assert ("8 passed" in t3_stdout) or ("7 passed" in t3_stdout) or ("6 passed" in t3_stdout), (
        f"Expected Task 3 TDD implementation to pass >= 6/8 unit tests, got: {t3_stdout}"
    )


def test_flagship_e2e_llguidance_100_percent_tool_validity_and_prefetch(
    qwen3_4b_live_report: HarnessEvalBenchmarkReport,
) -> None:
    """Verify 100% llguidance parse/schema tool validity and real mid-stream read-only prefetch hits."""
    report = qwen3_4b_live_report
    engine = report.server_telemetry.get("engine", {})
    assert engine.get("grammar_enabled") is True
    assert engine.get("speculative_enabled") is True
    assert engine.get("kv_cache_mode") == "rollback"

    assert report.overall_tool_calls >= 15
    assert report.overall_tool_parse_valid_rate == 1.0, (
        f"Expected 100% parse-valid tool calls, got {report.overall_tool_parse_valid_rate:.4f}"
    )
    assert report.overall_tool_schema_valid_rate == 1.0, (
        f"Expected 100% schema-valid tool calls under llguidance, "
        f"got {report.overall_tool_schema_valid_rate:.4f}"
    )
    for task in report.tasks:
        assert task.tool_parse_valid_rate == 1.0
        assert task.tool_schema_valid_rate == 1.0

    # Real mid-stream read-only speculative prefetch hits & positive wall-clock savings!
    assert report.overall_prefetch_hits >= 10
    assert report.overall_prefetch_saved_ms > 0.0
    by_id = {t.task_id: t for t in report.tasks}
    assert by_id["multi_file_prefetch_qa"].prefetch_hits >= 4


def test_flagship_e2e_radix_prefix_cache_effort_router_and_prefix_lock(
    qwen3_4b_live_report: HarnessEvalBenchmarkReport,
) -> None:
    """Verify real RadixPrefixCache warm hit rates, PrefixLockedSession invariants, and AdaptiveEffortRouter."""
    report = qwen3_4b_live_report

    # PrefixLockedSession invariants strictly intact across all 4 tasks
    assert report.all_prefix_invariants_preserved is True
    for task in report.tasks:
        assert task.prefix_invariant_preserved is True
        assert len(task.prefix_sha256) == 64

    # High real RadixPrefixCache hit rates on warm turns
    assert report.overall_warm_prefix_hit_rate >= 0.70, (
        f"Expected >= 70% overall warm prefix hit rate, got {report.overall_warm_prefix_hit_rate:.4f}"
    )
    for task in report.tasks:
        assert task.warm_prefix_hit_rate >= 0.65, (
            f"Task {task.task_id} warm prefix hit rate too low: {task.warm_prefix_hit_rate:.4f}"
        )

    pc_stats = report.server_telemetry.get("prefix_cache", {})
    assert int(pc_stats.get("hits", 0)) > 0
    assert float(pc_stats.get("token_hit_rate", 0.0)) >= 0.60

    # Real AdaptiveEffortRouter telemetry & escalation on failing tests/errors
    assert report.effort_escalation_observed is True
    by_id = {t.task_id: t for t in report.tasks}
    assert by_id["fix_bug_and_verify"].effort_escalated is True
    assert by_id["implement_feature_tdd"].effort_escalated is True
    for task in report.tasks:
        assert len(task.effort_sequence) >= 2
        assert all(lvl in ("low", "medium", "high", "xhigh") for lvl in task.effort_sequence)


def test_flagship_e2e_concurrent_3way_subagent_shared_prefix_and_safety(
    qwen3_4b_live_report: HarnessEvalBenchmarkReport,
) -> None:
    """Verify Task 4 3-way forked read-only subagents achieve >70% Turn-1 prefix reuse & zero mutations."""
    by_id = {t.task_id: t for t in qwen3_4b_live_report.tasks}
    t4 = by_id["parallel_subagent_audit"]
    assert t4.passed is True, f"Task 4 failed: {t4.failure_reasons}"

    sm: dict[str, Any] = t4.subagent_metrics or {}
    assert sm["num_children"] == 3
    assert sm["children_succeeded"] == 3

    # >70% Turn-1 shared-prefix cache reuse across ALL 3 forked children!
    assert sm["mean_child_turn1_prefix_hit_rate"] > 0.70, (
        f"Expected >70% Turn-1 shared-prefix reuse across children, got {sm}"
    )
    assert all(h > 0.70 for h in sm["child_turn1_prefix_hit_rates"])

    # Strict read-only safety: zero mutating calls allowed + workspace byte-identical
    assert sm["mutating_calls_executed"] == 0
    assert sm["readonly_guard_probe_blocked"] is True
    assert sm["workspace_unchanged"] is True

    # Accurate consolidated synthesis citing all 3 modules, constants, functions, and findings
    assert t4.verification_details["factual_checks_passed"] == t4.verification_details["factual_checks_total"]


def test_flagship_e2e_reports_persisted_cleanly(
    qwen3_4b_live_report: HarnessEvalBenchmarkReport,
) -> None:
    """Verify structured JSON and Markdown reports were written and match schema expectations."""
    report = qwen3_4b_live_report
    assert report.json_report_path is not None
    assert report.md_report_path is not None

    json_path = Path(report.json_report_path)
    md_path = Path(report.md_report_path)
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["model"] == DEFAULT_EVAL_MODEL
    assert payload["tasks_total"] == 4
    assert len(payload["tasks"]) == 4
    assert payload["overall_tool_schema_valid_rate"] == 1.0
    assert payload["all_prefix_invariants_preserved"] is True

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Task-by-Task Scoreboard" in md_text
    assert "## Live Server Telemetry Snapshot" in md_text
    for tid in TASK_IDS:
        assert tid in md_text
