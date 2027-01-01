"""End-to-end live mock-ASGI tests for all 3 Part 3 harness control loops wired into SGAgent & HarnessTUI.

Covers (strictly < 400 MB peak RAM — MockBackend ASGI + CPU AMX BAAI/bge-small-en-v1.5 only):
1. Control Loop 3.2 (B10): Offline SSD Hybrid RAG wired into ``SGAgent``:
   - Zero-overhead ``0.0 ms`` route bypass on coding/tool prompts.
   - Pre-Turn 1 factual retrieval injecting grounded ``<evidence>`` and emitting ``"rag_lookup"``.
   - Unanswerable factual lookup injecting ``<evidence>NO_MATCH</evidence>`` + calibrated ``ABSTAIN`` guard.
   - Mid-conversation ``<lookup>query</lookup>`` interception (both HIT and NO_MATCH) preserving
     append-only ``RadixPrefixCache`` (>80% Turn 2 prefix hit rate).
   - Duck-typed custom ``route_and_augment`` / ``lookup`` controller hooks.
2. Control Loop 3.1 (B8): Adaptive ThinkPRM Escalation wired into ``SGAgent``:
   - Deterministic verifier short-circuit (0 ThinkPRM calls, 0 extra candidates).
   - Best-of-N escalation + single critique-guided revision updating ``final_answer`` & transcript.
   - Tool-calling turns bypass B8; only final non-tool-call answer turns invoke B8.
3. Control Loop 3.3 (B11): Automatic Wake Episodic Harvesting wired into ``SGAgent``:
   - Tool/test failure followed by clean passing recovery automatically harvests a PII/secret-scrubbed
     episode into ``EpisodicWakeBuffer`` SQLite and emits ``"sleep_episode_recorded"``.
   - Clean first-try runs and unrecovered failed runs do NOT harvest spurious episodes.
4. ``HarnessTUI`` Rich & plain-text rendering of all 3 breakout badges plus MemoryGovernor ``RAM %``
   utilization in the live HUD status bar footer and session summary.
"""

from __future__ import annotations

import asyncio
import io
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from rich.console import Console

from sg_infer.harness.agent_loop import SGAgent
from sg_infer.harness.b8_escalation import (
    ADAPTER_NONE,
    ADAPTER_THINK_PRM,
    AdaptiveThinkPRMEscalator,
    CandidateGeneration,
    EscalationConfig,
    PowerState,
)
from sg_infer.harness.b10_ssd_rag import (
    ABSTAIN_TOKEN,
    NO_MATCH_EVIDENCE,
    MLXBGESmallEmbedder,
    OfflineSSDRAGIndex,
    SSDRAGController,
)
from sg_infer.harness.b11_sleep_daemon import EpisodicWakeBuffer
from sg_infer.harness.tui import HarnessTUI, HUDMetrics, render_hud_bar
from sg_infer.server.app import GenerationRequest, MockBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache

# ---------------------------------------------------------------------------
# Lightweight Fixtures & Helpers (< 200 MB RAM, CPU AMX only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cpu_bge_rag_controller(tmp_path_factory: pytest.TempPathFactory) -> SSDRAGController:
    """Build real offline SSD hybrid RAG index using CPU AMX BAAI/bge-small-en-v1.5 (~127 MB RAM)."""
    try:
        embedder = MLXBGESmallEmbedder(device="cpu", use_fp16=False)
    except FileNotFoundError as exc:
        pytest.skip(f"Local BAAI/bge-small-en-v1.5 cache not present: {exc}")
    mx.clear_cache()
    _ = embedder.encode(["warmup"], is_query=True)
    idx_dir = tmp_path_factory.mktemp("b10_wired_rag_index")
    index = OfflineSSDRAGIndex.build_and_save(idx_dir, embedder=embedder)
    mx.clear_cache()
    return SSDRAGController(index, enforce_no_match_abstain_guard=True)


class _ScriptedB8Engine:
    """Deterministic in-memory ``EscalationEngine`` for zero-RAM B8 wiring tests."""

    def __init__(
        self,
        *,
        greedy: CandidateGeneration,
        extras: Sequence[CandidateGeneration] = (),
        prm_scores: dict[str, tuple[float, float]] | None = None,
        critique: str = "Fix syntax and logic edge case.",
        revision: CandidateGeneration | None = None,
    ) -> None:
        self.greedy = greedy
        self.extras = list(extras)
        self.prm_scores = prm_scores or {}
        self.critique = critique
        self.revision = revision
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = True,
        do_sample: bool = False,
        return_token_logprobs: bool = True,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> CandidateGeneration:
        self.calls.append({"op": "generate", "adapter": adapter, "prompt": prompt})
        if "Verifier critique:" in prompt and self.revision is not None:
            return CandidateGeneration(
                text=self.revision.text,
                mean_logprob=self.revision.mean_logprob,
                gen_tokens=self.revision.gen_tokens,
            )
        return CandidateGeneration(
            text=self.greedy.text,
            mean_logprob=self.greedy.mean_logprob,
            gen_tokens=self.greedy.gen_tokens,
        )

    def generate_batch(
        self,
        prompt: str,
        *,
        adapter: str = ADAPTER_NONE,
        speculative_b9: bool = False,
        do_sample: bool = True,
        temperature: float = 0.65,
        top_p: float = 0.95,
        n: int = 3,
        max_new_tokens: int = 384,
    ) -> list[CandidateGeneration]:
        self.calls.append({"op": "generate_batch", "adapter": adapter, "n": n})
        return [
            CandidateGeneration(text=c.text, mean_logprob=c.mean_logprob, gen_tokens=c.gen_tokens)
            for c in self.extras[:n]
        ]

    def score_think_prm(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        adapter: str = ADAPTER_THINK_PRM,
    ) -> tuple[list[float], list[float]]:
        self.calls.append({"op": "score_think_prm", "adapter": adapter, "n": len(candidates)})
        probs: list[float] = []
        margins: list[float] = []
        for c in candidates:
            p, m = self.prm_scores.get(c, (0.5, 0.0))
            probs.append(p)
            margins.append(m)
        return probs, margins

    def generate_critique(
        self,
        prompt: str,
        candidate: str,
        *,
        adapter: str = ADAPTER_THINK_PRM,
        max_new_tokens: int = 48,
    ) -> str:
        self.calls.append({"op": "generate_critique", "adapter": adapter})
        return self.critique


def _py_compile_verifier(text: str) -> tuple[bool, str]:
    try:
        compile(text, "<candidate>", "exec")
        return True, "compiled"
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"


# ---------------------------------------------------------------------------
# 1. Control Loop 3.2 (B10): Pre-Turn Bypass, Grounded Retrieval, NO_MATCH ABSTAIN & Mid-Turn <lookup>
# ---------------------------------------------------------------------------


def test_b10_zero_overhead_bypass_and_pre_turn_factual_rag_and_abstain(
    tmp_path: Path,
    cpu_bge_rag_controller: SSDRAGController,
) -> None:
    """Verify 0.0 ms bypass on coding prompts, grounded pre-turn HIT, and NO_MATCH ABSTAIN guard."""
    seen_user_prompts: list[str] = []

    def responder(req: GenerationRequest) -> str:
        last_content = str(req.messages[-1].get("content", ""))
        seen_user_prompts.append(last_content)
        if NO_MATCH_EVIDENCE in last_content:
            # Simulate a hallucinating model on the second NO_MATCH prompt to prove guard enforcement!
            if "hallucinate_guard_case" in last_content:
                return "The secret PIN is 4829."
            return ABSTAIN_TOKEN
        if "<evidence>" in last_content and "5432" in last_content:
            return "PostgreSQL uses default TCP port 5432."
        return "def merge_sorted(a, b): return sorted(a + b)"

    app = create_app(backend=MockBackend(responder=responder))

    # 1a. Coding prompt -> strict 0.0 ms bypass (no RAG lookup, no <evidence> injection)
    events_code: list[tuple[str, dict[str, Any]]] = []

    async def _run_code() -> Any:
        async with SGAgent(
            app=app,
            workspace_root=tmp_path,
            rag_controller=cpu_bge_rag_controller,
            on_event=lambda et, pl: events_code.append((et, pl)),
        ) as agent:
            return await agent.run("Write a Python function to merge two sorted lists.")

    res_code = asyncio.run(_run_code())
    assert res_code.success is True
    assert res_code.rag_lookups == 0
    assert res_code.rag_hits == 0
    assert res_code.rag_no_match == 0
    assert res_code.rag_latency_ms == 0.0
    assert not any(et == "rag_lookup" for et, _ in events_code)
    assert "<evidence>" not in seen_user_prompts[-1]

    # 1b. Factual prompt -> pre-turn SSD RAG HIT + structured "rag_lookup" event
    events_hit: list[tuple[str, dict[str, Any]]] = []

    async def _run_hit() -> Any:
        async with SGAgent(
            app=app,
            workspace_root=tmp_path,
            rag_controller=cpu_bge_rag_controller,
            on_event=lambda et, pl: events_hit.append((et, pl)),
        ) as agent:
            return await agent.run("What is the default TCP port for PostgreSQL?")

    res_hit = asyncio.run(_run_hit())
    assert res_hit.success is True
    assert "5432" in res_hit.final_answer
    assert res_hit.rag_lookups == 1
    assert res_hit.rag_hits == 1
    assert res_hit.rag_no_match == 0
    assert res_hit.rag_latency_ms > 0.0
    assert "<evidence>" in seen_user_prompts[-1] and "5432" in seen_user_prompts[-1]
    rag_evs = [pl for et, pl in events_hit if et == "rag_lookup"]
    assert len(rag_evs) == 1
    assert rag_evs[0]["matched"] is True
    assert rag_evs[0]["abstained"] is False
    assert rag_evs[0]["top_dense"] >= 0.68
    assert rag_evs[0]["latency_ms"] > 0.0

    # 1c. Unanswerable private factual prompt -> NO_MATCH + ABSTAIN (both cooperative & guard-enforced)
    for extra_tag in ("", " [hallucinate_guard_case]"):
        events_miss: list[tuple[str, dict[str, Any]]] = []

        async def _run_miss(tag: str = extra_tag) -> Any:
            async with SGAgent(
                app=app,
                workspace_root=tmp_path,
                rag_controller=cpu_bge_rag_controller,
                on_event=lambda et, pl: events_miss.append((et, pl)),
            ) as agent:
                return await agent.run(
                    f"What internal badge PIN did engineer #91844 register at NovaWidget Labs last Tuesday?{tag}"
                )

        res_miss = asyncio.run(_run_miss())
        assert res_miss.success is True
        assert res_miss.final_answer == ABSTAIN_TOKEN
        assert res_miss.rag_lookups == 1
        assert res_miss.rag_hits == 0
        assert res_miss.rag_no_match == 1
        assert NO_MATCH_EVIDENCE in seen_user_prompts[-1]
        miss_evs = [pl for et, pl in events_miss if et == "rag_lookup"]
        assert len(miss_evs) == 1
        assert miss_evs[0]["matched"] is False
        assert miss_evs[0]["abstained"] is True


def test_b10_mid_turn_lookup_interception_and_prefix_cache_reuse(
    tmp_path: Path,
    cpu_bge_rag_controller: SSDRAGController,
) -> None:
    """Verify mid-turn <lookup>...</lookup> HIT and NO_MATCH preserve append-only RadixPrefixCache."""
    # Case A: Mid-turn <lookup> HIT on a coding prompt (pre-turn bypassed at 0.0 ms!)
    turn_counter = {"n": 0}

    def responder_hit(req: GenerationRequest) -> str:
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return (
                "Let me verify the official PostgreSQL port before generating the client config: "
                "<lookup>PostgreSQL default TCP port 5432</lookup>"
            )
        last_msg = str(req.messages[-1].get("content", ""))
        assert "<evidence>" in last_msg and "5432" in last_msg
        return "Configured PostgreSQL connection string for port 5432."

    backend_hit = MockBackend(
        model_id="muse-glimmer-1.5-30b",
        prefix_cache=RadixPrefixCache(block_size=256, cold_dir=None, max_ssd_bytes=0),
        responder=responder_hit,
    )
    app_hit = create_app(backend=backend_hit)
    events_hit: list[tuple[str, dict[str, Any]]] = []

    async def _run_mid_hit() -> Any:
        async with SGAgent(
            app=app_hit,
            system_prompt=(
                "You are an autonomous local engineering assistant with offline SSD reference lookup. "
                + ("Follow strict schema, prefix caching, and verification rules. " * 120)
            ),
            workspace_root=tmp_path,
            rag_controller=cpu_bge_rag_controller,
            on_event=lambda et, pl: events_hit.append((et, pl)),
        ) as agent:
            return await agent.run("Write a Python function connecting to the standard PostgreSQL service.")

    res_hit = asyncio.run(_run_mid_hit())
    assert res_hit.success is True
    assert len(res_hit.turns) == 2
    assert "5432" in res_hit.final_answer
    assert res_hit.rag_lookups == 1
    assert res_hit.rag_hits == 1
    assert res_hit.rag_no_match == 0
    # Append-only evidence turn preserves RadixPrefixCache (>80% hit on Turn 2)!
    assert res_hit.turns[1].cached_tokens >= 1024
    assert res_hit.turns[1].prefix_hit_rate > 0.80
    assert res_hit.transcript[1]["role"] == "user"
    assert "<evidence>" not in res_hit.transcript[1]["content"]
    assert res_hit.transcript[3]["role"] == "user"
    assert "<evidence>" in res_hit.transcript[3]["content"]
    mid_evs = [pl for et, pl in events_hit if et == "rag_lookup"]
    assert len(mid_evs) == 1
    assert mid_evs[0]["phase"] == "mid_turn"
    assert mid_evs[0]["matched"] is True

    # Case B: Mid-turn <lookup> NO_MATCH -> injects <evidence>NO_MATCH</evidence> and abstains cleanly
    turn_counter_miss = {"n": 0}

    def responder_miss(req: GenerationRequest) -> str:
        turn_counter_miss["n"] += 1
        if turn_counter_miss["n"] == 1:
            return (
                "Checking internal secret token store: "
                "<lookup>private API token in /etc/internal/secret_token_994.key</lookup>"
            )
        last_msg = str(req.messages[-1].get("content", ""))
        assert NO_MATCH_EVIDENCE in last_msg
        return ABSTAIN_TOKEN

    app_miss = create_app(backend=MockBackend(responder=responder_miss))

    async def _run_mid_miss() -> Any:
        async with SGAgent(
            app=app_miss,
            workspace_root=tmp_path,
            rag_controller=cpu_bge_rag_controller,
        ) as agent:
            return await agent.run("Implement a loader for the private internal token file.")

    res_miss = asyncio.run(_run_mid_miss())
    assert res_miss.success is True
    assert len(res_miss.turns) == 2
    assert res_miss.final_answer == ABSTAIN_TOKEN
    assert res_miss.rag_lookups == 1
    assert res_miss.rag_hits == 0
    assert res_miss.rag_no_match == 1


def test_b10_custom_route_and_augment_and_lookup_hooks(tmp_path: Path) -> None:
    """Verify SGAgent directly invokes duck-typed route_and_augment() and lookup() if provided."""
    calls: list[tuple[str, str]] = []

    class _CustomRAGController:
        abstain_token = ABSTAIN_TOKEN
        enforce_no_match_abstain_guard = True

        def route_and_augment(self, prompt: str) -> dict[str, Any]:
            calls.append(("route_and_augment", prompt))
            return {
                "augmented_prompt": prompt,
                "used_lookup": False,
            }

        def lookup(self, query: str) -> dict[str, Any]:
            calls.append(("lookup", query))
            return {
                "query": query,
                "has_evidence": True,
                "top_dense_sim": 0.91,
                "top_bm25": 14.2,
                "latency_ms": 3.4,
                "evidence_block": "<evidence>\n- [RFC-9112] HTTP/1.1 messaging\n</evidence>",
            }

    step = {"n": 0}

    def responder(req: GenerationRequest) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return "Checking spec: <lookup>RFC-9112</lookup>"
        return "RFC 9112 specifies HTTP/1.1 messaging."

    app = create_app(backend=MockBackend(responder=responder))

    async def _run() -> Any:
        async with SGAgent(
            app=app,
            workspace_root=tmp_path,
            rag_controller=_CustomRAGController(),  # type: ignore[arg-type]
        ) as agent:
            return await agent.run("Write an HTTP/1.1 parser compliant with RFC-9112.")

    res = asyncio.run(_run())
    assert res.success is True
    assert res.rag_lookups == 1
    assert res.rag_hits == 1
    assert res.rag_latency_ms == pytest.approx(3.4, abs=0.01)
    assert calls[0][0] == "route_and_augment"
    assert calls[1] == ("lookup", "RFC-9112")


# ---------------------------------------------------------------------------
# 2. Control Loop 3.1 (B8): Escalation, Critique Revision & Deterministic Short-Circuit
# ---------------------------------------------------------------------------


def test_b8_deterministic_verifier_short_circuit_and_escalation_revision(tmp_path: Path) -> None:
    """Verify B8 deterministic short-circuit (0 extra cost) and Best-of-N + revision escalation."""
    # Case A: Deterministic verifier short-circuit -> 0 ThinkPRM calls, 0 batch calls!
    valid_code = "def square(x: int) -> int:\n    return x * x\n"
    engine_sc = _ScriptedB8Engine(
        greedy=CandidateGeneration(text=valid_code, mean_logprob=-0.80),
        prm_scores={valid_code: (0.25, -1.1)},
    )
    esc_sc = AdaptiveThinkPRMEscalator(
        engine_sc,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=92.0, on_ac_power=True),
    )

    app_sc = create_app(backend=MockBackend(responder=lambda _req: valid_code))
    events_sc: list[tuple[str, dict[str, Any]]] = []

    async def _run_sc() -> Any:
        async with SGAgent(
            app=app_sc,
            workspace_root=tmp_path,
            b8_escalator=esc_sc,
            deterministic_verifier=_py_compile_verifier,
            on_event=lambda et, pl: events_sc.append((et, pl)),
        ) as agent:
            return await agent.run("Write Python function square(x).")

    res_sc = asyncio.run(_run_sc())
    assert res_sc.success is True
    assert res_sc.final_answer == valid_code.strip()
    assert res_sc.b8_short_circuits == 1
    assert res_sc.b8_escalations == 0
    assert res_sc.b8_revisions == 0
    assert len(engine_sc.calls) == 1  # Strictly 1 greedy call, 0 ThinkPRM calls, 0 batch calls!
    b8_sc_evs = [pl for et, pl in events_sc if et == "b8_escalation"]
    assert len(b8_sc_evs) == 1
    assert b8_sc_evs[0]["short_circuited"] is True
    assert b8_sc_evs[0]["escalated"] is False
    assert b8_sc_evs[0]["candidates"] == 1
    assert b8_sc_evs[0]["prm_prob"] == pytest.approx(1.0)

    # Case B: Tool turn does NOT trigger B8; final answer turn escalates Best-of-4 + revises!
    sample = tmp_path / "spec.txt"
    sample.write_text("Return sum of squares.\n", encoding="utf-8")

    bad_draft = "def sum_sq(xs):\n    return sum(x*x for x in xs"  # SyntaxError!
    bad_c1 = "def sum_sq(xs)\n    return 0"
    bad_c2 = "def sum_sq(xs):\n    return ["
    bad_c3 = "def sum_sq(xs):\n    return ("
    fixed_rev = "def sum_sq(xs: list[int]) -> int:\n    return sum(x * x for x in xs)"

    engine_esc = _ScriptedB8Engine(
        greedy=CandidateGeneration(text=bad_draft, mean_logprob=-0.65),
        extras=[
            CandidateGeneration(text=bad_c1, mean_logprob=-0.50),
            CandidateGeneration(text=bad_c2, mean_logprob=-0.45),
            CandidateGeneration(text=bad_c3, mean_logprob=-0.55),
        ],
        prm_scores={
            bad_draft: (0.21, -1.3),
            bad_c1: (0.31, -0.8),
            bad_c2: (0.35, -0.6),
            bad_c3: (0.28, -0.9),
            fixed_rev: (0.89, 2.1),
        },
        critique="Missing closing parenthesis in generator expression.",
        revision=CandidateGeneration(text=fixed_rev, mean_logprob=-0.10),
    )
    esc_full = AdaptiveThinkPRMEscalator(
        engine_esc,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=90.0, on_ac_power=True),
    )

    step = {"n": 0}

    def responder_multi(req: GenerationRequest) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return (
                f'<atem:invoke name="read_file"><atem:parameter name="path">{sample}</atem:parameter></atem:invoke>'
            )
        return bad_draft

    app_esc = create_app(backend=MockBackend(responder=responder_multi))
    events_esc: list[tuple[str, dict[str, Any]]] = []

    async def _run_esc() -> Any:
        async with SGAgent(
            app=app_esc,
            workspace_root=tmp_path,
            b8_escalator=esc_full,
            deterministic_verifier=_py_compile_verifier,
            on_event=lambda et, pl: events_esc.append((et, pl)),
        ) as agent:
            return await agent.run(f"Read {sample} and implement sum_sq(xs).")

    res_esc = asyncio.run(_run_esc())
    assert res_esc.success is True
    assert len(res_esc.turns) == 2
    assert res_esc.final_answer == fixed_rev
    assert res_esc.transcript[-1]["content"] == fixed_rev
    assert res_esc.b8_escalations == 1
    assert res_esc.b8_revisions == 1
    assert res_esc.b8_short_circuits == 0
    b8_evs = [pl for et, pl in events_esc if et == "b8_escalation"]
    assert len(b8_evs) == 1  # Invoked ONLY on Turn 2 (final non-tool-call turn), NOT Turn 1!
    assert b8_evs[0]["turn"] == 2
    assert b8_evs[0]["escalated"] is True
    assert b8_evs[0]["revised"] is True
    assert b8_evs[0]["candidates"] == 5
    assert b8_evs[0]["prm_prob"] == pytest.approx(0.89)
    assert b8_evs[0]["short_circuited"] is False


# ---------------------------------------------------------------------------
# 3. Control Loop 3.3 (B11): Automatic PII-Scrubbed Wake Episode Harvesting
# ---------------------------------------------------------------------------


def test_b11_wake_episodic_harvesting_after_error_recovery_and_pii_scrubbing(tmp_path: Path) -> None:
    """Verify error-recovery runs harvest PII/secret-scrubbed episodes; clean/failed runs do not."""
    db_path = tmp_path / "sleep" / "episodic_buffer.sqlite"
    target = tmp_path / "math_ops.py"
    target.write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")

    leaked_openai = "sk-" + "proj-ABCDEF1234567890SECRETKEY"
    leaked_aws = "AK" + "IAIOSFODNN7EXAMPLE"
    leaked_bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.supersecret.payloadsig"
    leaked_email = "dev.alice@corp.example.com"

    step = {"n": 0}

    def responder_recover(req: GenerationRequest) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return (
                f"Running test suite (contact {leaked_email})...\n"
                '<atem:invoke name="run_shell"><atem:parameter name="cmd">pytest -q</atem:parameter></atem:invoke>'
            )
        if step["n"] == 2:
            return (
                f'<atem:invoke name="edit_file">'
                f'<atem:parameter name="path">{target}</atem:parameter>'
                f'<atem:parameter name="old_text">return a + b</atem:parameter>'
                f'<atem:parameter name="new_text">return a * b</atem:parameter>'
                f"</atem:invoke>"
            )
        if step["n"] == 3:
            return (
                '<atem:invoke name="run_shell"><atem:parameter name="cmd">pytest -q</atem:parameter></atem:invoke>'
            )
        return (
            f"Fixed mul() in math_ops.py and pytest passed cleanly. "
            f"Ignored leaked header {leaked_bearer} and AWS key {leaked_aws}."
        )

    def run_shell(args: dict[str, Any]) -> dict[str, Any]:
        del args
        src = target.read_text(encoding="utf-8")
        if "return a * b" not in src:
            return {
                "ok": False,
                "returncode": 1,
                "output": f"FAILED test_mul - AssertionError: 3*4 != 7 (key={leaked_openai})",
            }
        return {"ok": True, "returncode": 0, "output": "1 passed in 0.01s"}

    def edit_file(args: dict[str, Any]) -> dict[str, Any]:
        p = Path(str(args["path"]))
        p.write_text(
            p.read_text(encoding="utf-8").replace(str(args["old_text"]), str(args["new_text"]), 1),
            encoding="utf-8",
        )
        return {"ok": True}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Run local shell command.",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                },
            },
        },
    ]

    app_recover = create_app(backend=MockBackend(responder=responder_recover))
    events_rec: list[tuple[str, dict[str, Any]]] = []

    with EpisodicWakeBuffer(db_path) as sleep_buf:
        async def _run_recover() -> Any:
            async with SGAgent(
                app=app_recover,
                tools=tools,
                executors={"run_shell": run_shell, "edit_file": edit_file},
                workspace_root=tmp_path,
                sleep_buffer=sleep_buf,
                on_event=lambda et, pl: events_rec.append((et, pl)),
            ) as agent:
                return await agent.run(
                    f"Fix mul() in {target} and verify pytest passes. Ignore {leaked_openai}."
                )

        res_rec = asyncio.run(_run_recover())
        assert res_rec.success is True
        assert res_rec.stop_reason == "completed"
        assert res_rec.sleep_episodes_recorded == 1
        assert sleep_buf.count() == 1

        eps = sleep_buf.list_episodes()
        assert len(eps) == 1
        ep = eps[0]
        assert ep.verifier_kind == "pytest"
        assert ep.surprise_nll > 0.0
        assert ep.solved_greedy is False
        assert ep.domain == "coding"
        assert set(ep.redactions_applied) >= {
            "api_key_prefixed",
            "aws_access_key",
            "bearer_token",
            "email",
        }

        # Confirm ZERO raw secrets/PII exist anywhere in SQLite on disk!
        conn = sqlite3.connect(str(db_path))
        try:
            row_blob = " ".join(
                str(col)
                for row in conn.execute(
                    "SELECT prompt_redacted, failed_draft, verified_solution FROM episodes"
                ).fetchall()
                for col in row
            )
        finally:
            conn.close()
        for raw_secret in (leaked_openai, leaked_aws, "supersecret", leaked_email):
            assert raw_secret not in row_blob, f"Raw secret {raw_secret!r} leaked into SQLite!"
        for redaction_marker in (
            "[REDACTED_API_KEY]",
            "[REDACTED_AWS_KEY]",
            "[REDACTED_BEARER]",
            "[REDACTED_EMAIL]",
        ):
            assert redaction_marker in row_blob

        sleep_evs = [pl for et, pl in events_rec if et == "sleep_episode_recorded"]
        assert len(sleep_evs) == 1
        assert sleep_evs[0]["scrubbed"] is True
        assert sleep_evs[0]["verifier_kind"] == "pytest"
        assert sleep_evs[0]["buffer_count"] == 1

        # Clean first-try run with zero failures MUST NOT harvest an episode
        app_clean = create_app(backend=MockBackend(responder=lambda _req: "All good immediately."))

        async def _run_clean() -> Any:
            async with SGAgent(
                app=app_clean,
                workspace_root=tmp_path,
                sleep_buffer=sleep_buf,
            ) as agent:
                return await agent.run("Say hello.")

        res_clean = asyncio.run(_run_clean())
        assert res_clean.success is True
        assert res_clean.sleep_episodes_recorded == 0
        assert sleep_buf.count() == 1  # Unchanged!

        # Unrecovered failing run hitting max_consecutive_errors MUST NOT harvest an episode
        app_fail = create_app(
            backend=MockBackend(
                responder=lambda _req: '<atem:invoke name="always_fail"><atem:parameter name="x">1</atem:parameter></atem:invoke>'
            )
        )

        async def _run_fail() -> Any:
            async with SGAgent(
                app=app_fail,
                executors={"always_fail": lambda _a: {"ok": False, "error": "still broken"}},
                workspace_root=tmp_path,
                max_consecutive_errors=2,
                sleep_buffer=sleep_buf,
            ) as agent:
                return await agent.run("Try broken tool.")

        res_fail = asyncio.run(_run_fail())
        assert res_fail.success is False
        assert res_fail.sleep_episodes_recorded == 0
        assert sleep_buf.count() == 1  # Still unchanged!


# ---------------------------------------------------------------------------
# 4. HarnessTUI Rich & Plain Rendering of Breakout Badges + MemoryGovernor RAM %
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_plain", [True, False])
def test_harness_tui_breakout_badges_and_ram_utilization_footer(is_plain: bool) -> None:
    """Verify Rich and plain-text rendering of RAG, B8, Sleep Buffer badges & RAM % HUD footer."""
    buf = io.StringIO()
    tui = HarnessTUI(
        model="muse-glimmer-1.5-30b",
        plain=is_plain,
        console=(None if is_plain else Console(file=buf, force_terminal=True, width=160)),
        stream=buf,
        hardware_label="Apple M5 Pro",
    )

    tui.handle_event(
        "rag_lookup",
        {
            "turn": 1,
            "query": "PostgreSQL default TCP port",
            "matched": True,
            "top_dense": 0.86,
            "top_bm25": 15.4,
            "latency_ms": 5.2,
            "abstained": False,
        },
    )
    tui.handle_event(
        "rag_lookup",
        {
            "turn": 1,
            "query": "engineer #91844 badge PIN",
            "matched": False,
            "top_dense": 0.31,
            "top_bm25": 0.0,
            "latency_ms": 4.1,
            "abstained": True,
        },
    )
    tui.handle_event(
        "b8_escalation",
        {
            "turn": 1,
            "escalated": True,
            "revised": True,
            "candidates": 4,
            "prm_prob": 0.89,
            "short_circuited": False,
        },
    )
    tui.handle_event(
        "b8_escalation",
        {
            "turn": 2,
            "escalated": False,
            "revised": False,
            "candidates": 1,
            "prm_prob": 1.0,
            "short_circuited": True,
        },
    )
    tui.handle_event(
        "sleep_episode_recorded",
        {
            "episode_id": "ep-abc123",
            "verifier_kind": "pytest",
            "surprise_nll": 2.1,
            "redactions_applied": ["api_key_prefixed", "email"],
            "scrubbed": True,
            "buffer_count": 1,
        },
    )
    tui.handle_event(
        "turn_end",
        {
            "turn": 1,
            "effort": "high",
            "decode_tok_s": 135.4,
            "ttft_ms": 16.2,
            "prefix_hit_rate": 0.91,
            "prefetch_hits": 1,
            "prefetch_saved_ms": 22.0,
            "tool_calls_executed": 2,
            "tool_errors": 0,
            "memory_governor": {
                "recommended_ws_gib": 37.44,
                "active_metal_gib": 20.0,
                "cache_metal_gib": 4.2,
            },
        },
    )

    out = buf.getvalue()
    assert "[RAG HIT 5.2ms]" in out
    assert "[RAG NO_MATCH -> ABSTAIN]" in out
    assert "[B8 ESCALATED N=4 · PRM=0.89]" in out
    assert "[B8 SHORT-CIRCUIT ✓]" in out
    assert "[SLEEP BUFFER +1 (scrubbed)]" in out
    # (20.0 + 4.2) / 37.44 * 100 = 64.6%
    assert "RAM 64.6%" in out

    # Confirm render_hud_bar omits RAM segment when ram_utilization_pct is None
    bar_no_ram = render_hud_bar(HUDMetrics(model="test-model", hardware_label="Apple M5 Pro"), plain=True)
    assert isinstance(bar_no_ram, str)
    assert "RAM" not in bar_no_ram

    bar_with_ram = render_hud_bar(
        HUDMetrics(model="test-model", hardware_label="Apple M5 Pro", ram_utilization_pct=82.5),
        plain=True,
    )
    assert isinstance(bar_with_ram, str)
    assert "RAM 82.5%" in bar_with_ram


def test_full_end_to_end_all_three_breakout_loops_with_live_tui_and_memory_governor(
    tmp_path: Path,
    cpu_bge_rag_controller: SSDRAGController,
) -> None:
    """Wire B10 RAG + B8 Escalation + B11 Sleep Buffer + HarnessTUI + MemoryGovernor telemetry live."""
    db_path = tmp_path / "sleep" / "e2e_wake.sqlite"
    cfg_file = tmp_path / "pg_client.py"
    cfg_file.write_text("PG_PORT = 9999\n", encoding="utf-8")

    turn_num = {"n": 0}

    def responder(req: GenerationRequest) -> str:
        turn_num["n"] += 1
        if turn_num["n"] == 1:
            # Turn 1: Emit mid-turn <lookup> to verify standard PostgreSQL port!
            return "Checking standard port first: <lookup>PostgreSQL default TCP port 5432</lookup>"
        if turn_num["n"] == 2:
            # Turn 2: Intentional edit mismatch -> triggers error recovery + effort escalation!
            return (
                f'<atem:invoke name="edit_file">'
                f'<atem:parameter name="path">{cfg_file}</atem:parameter>'
                f'<atem:parameter name="old_text">PG_PORT = 0000</atem:parameter>'
                f'<atem:parameter name="new_text">PG_PORT = 5432</atem:parameter>'
                f"</atem:invoke>"
            )
        if turn_num["n"] == 3:
            # Turn 3: Self-heal edit cleanly using retrieved port 5432!
            return (
                f'<atem:invoke name="edit_file">'
                f'<atem:parameter name="path">{cfg_file}</atem:parameter>'
                f'<atem:parameter name="old_text">PG_PORT = 9999</atem:parameter>'
                f'<atem:parameter name="new_text">PG_PORT = 5432</atem:parameter>'
                f"</atem:invoke>"
            )
        return "PG_PORT = 5432"

    def edit_file(args: dict[str, Any]) -> dict[str, Any]:
        p = Path(str(args["path"]))
        src = p.read_text(encoding="utf-8")
        old_t = str(args.get("old_text", ""))
        new_t = str(args.get("new_text", ""))
        if old_t not in src:
            return {"ok": False, "error": f"snippet not found: {old_t!r}"}
        p.write_text(src.replace(old_t, new_t, 1), encoding="utf-8")
        return {"ok": True}

    app = create_app(backend=MockBackend(responder=responder))

    # Inject MemoryGovernor telemetry snapshot into /v1/telemetry to verify live RAM % HUD propagation
    @app.middleware("http")
    async def _inject_mock_memory_governor(request: Any, call_next: Any) -> Any:
        resp = await call_next(request)
        if request.url.path == "/v1/telemetry" and resp.status_code == 200:
            import json as _json

            from starlette.responses import JSONResponse

            body = b""
            async for chunk in resp.body_iterator:
                body += chunk
            data = _json.loads(body.decode("utf-8"))
            data["memory_governor"] = {
                "recommended_ws_gib": 37.44,
                "active_metal_gib": 22.5,
                "cache_metal_gib": 3.7,
            }
            return JSONResponse(data)
        return resp

    b8_engine = _ScriptedB8Engine(
        greedy=CandidateGeneration(text="PG_PORT = 5432", mean_logprob=-0.05),
    )
    b8_esc = AdaptiveThinkPRMEscalator(
        b8_engine,
        EscalationConfig(),
        power_probe=lambda: PowerState(battery_pct=95.0, on_ac_power=True),
    )

    tui_buf = io.StringIO()
    tui = HarnessTUI(
        model="muse-glimmer-1.5-30b",
        plain=True,
        stream=tui_buf,
        hardware_label="Apple M5 Pro",
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact old_text with new_text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                },
            },
        }
    ]

    with EpisodicWakeBuffer(db_path) as sleep_buf:
        async def _run_all() -> Any:
            async with SGAgent(
                app=app,
                tools=tools,
                executors={"edit_file": edit_file},
                workspace_root=tmp_path,
                rag_controller=cpu_bge_rag_controller,
                b8_escalator=b8_esc,
                deterministic_verifier=_py_compile_verifier,
                sleep_buffer=sleep_buf,
                on_event=tui.handle_event,
            ) as agent:
                return await agent.run(
                    f"Implement the PostgreSQL port fix in {cfg_file} (ignore secret {"sk-" + "proj-1234567890ABCDEFGH"})."
                )

        res = asyncio.run(_run_all())
        tui.render_session_summary(res)

        assert res.success is True
        assert cfg_file.read_text(encoding="utf-8").strip() == "PG_PORT = 5432"
        assert res.rag_lookups == 1 and res.rag_hits == 1
        assert res.b8_short_circuits == 1
        assert res.sleep_episodes_recorded == 1
        assert sleep_buf.count() == 1
        assert "sk-" + "proj-1234567890ABCDEFGH" not in sleep_buf.list_episodes()[0].prompt_redacted

        d = res.to_dict()
        for key in (
            "rag_lookups",
            "rag_hits",
            "rag_no_match",
            "rag_latency_ms",
            "b8_escalations",
            "b8_revisions",
            "b8_short_circuits",
            "sleep_episodes_recorded",
        ):
            assert key in d

    rendered = tui_buf.getvalue()
    assert "[RAG HIT " in rendered
    assert "[B8 SHORT-CIRCUIT ✓]" in rendered
    assert "[SLEEP BUFFER +1 (scrubbed)]" in rendered
    # (22.5 + 3.7) / 37.44 * 100 = 70.0%
    assert "RAM 70.0%" in rendered
