"""Unit tests for Tier-0 memory & trace tools (`memory_tools.py`) and permissions integration."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from sg_infer.harness.code_tools import TraceLogStore
from sg_infer.harness.memory_skills import (
    EvidenceSource,
    EviMemWriteError,
    ProvenanceBlock,
    TrustTier,
    WriteGateDecision,
)
from sg_infer.harness.memory_tools import build_memory_tool_specs
from sg_infer.harness.permissions import (
    TIER0_SAFE_TOOLS,
    ActionPreview,
    PermissionManager,
    build_action_preview,
    classify_tool,
)
from sg_infer.harness.tools import ToolPolicy, ToolRegistry, register_code_tools
from sg_infer.runtime.unified_assistant import BuiltInMemoryProvider
from sg_infer.server.spec_tool_prefetch import SpeculativeToolPrefetcher
from sg_infer.types import ToolCallResult


def _make_call(name: str, arguments: dict[str, Any], call_id: str = "mc1") -> ToolCallResult:
    return ToolCallResult(id=call_id, name=name, arguments=arguments, dialect="json")


# ---------------------------------------------------------------------------
# Lightweight Mock Types Mirroring `sg_context` Federated Recall & ReFold
# ---------------------------------------------------------------------------


class _MockScope(str, Enum):
    PROJECT_WORKSPACE = "project_workspace"
    GLOBAL_USER = "global_user"


@dataclass(frozen=True)
class _MockSemanticFact:
    fact_id: str
    subject: str
    predicate: str
    obj: str
    text: str
    confidence: float = 0.96
    source_episode_id: str = "ep-001"
    valid_from: float = 1700000000.0


@dataclass(frozen=True)
class _MockFederatedHit:
    fact: _MockSemanticFact
    score: float
    scope: _MockScope
    overridden_by_project: bool = False


@dataclass(frozen=True)
class _MockUnfoldedTrace:
    handle: str
    source: str
    messages: tuple[dict[str, Any], ...]
    rendered: str
    tokens: int
    truncated: bool
    matched_lines: int
    line_query: str | None = None


class _FederatedRawProvider:
    """Mock provider exposing ``recall_federated_raw``, ``write_fact``, ``forget_entity``,
    ``export_profile_markdown``, ``set_l0_pinned``, and ``unfold_trace``."""

    def __init__(self, *, profile_md_path: Path | None = None, allow_writes: bool = True) -> None:
        self.profile_md_path = profile_md_path
        self.allow_writes = allow_writes
        self.hits: list[_MockFederatedHit] = []
        self.recall_calls: list[tuple[str, str, int]] = []
        self.write_calls: list[dict[str, Any]] = []
        self.pinned_calls: list[tuple[str, str]] = []
        self.forget_calls: list[tuple[str, str]] = []
        self.export_calls: list[Path | None] = []
        self.unfold_trace_map: dict[str, _MockUnfoldedTrace] = {}

    def recall_federated_raw(self, query: str, *, top_k: int = 6) -> list[_MockFederatedHit]:
        self.recall_calls.append(("recall_federated_raw", query, top_k))
        q_low = query.lower()
        return [h for h in self.hits if q_low in h.fact.text.lower() or q_low in h.fact.predicate.lower()][:top_k]

    def recall_federated(self, query: str, *, top_k: int = 6) -> list[_MockFederatedHit]:
        self.recall_calls.append(("recall_federated", query, top_k))
        return []

    def recall(self, query: str, *, top_k: int = 6) -> list[ProvenanceBlock]:
        self.recall_calls.append(("recall", query, top_k))
        return []

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        self.write_calls.append(
            {
                "key": key,
                "value": value,
                "evidence_source": evidence_source,
                "evidence_ref": evidence_ref,
                "metadata": dict(metadata or {}),
            }
        )
        if not self.allow_writes:
            return WriteGateDecision(
                allowed=False,
                reason="Rejected by EviMem write gate: policy denied write.",
                evidence_source=None,
                evidence_ref=evidence_ref,
                fact_key=key,
            )
        return WriteGateDecision(
            allowed=True,
            reason="Allowed by EviMem gate (EXPLICIT_USER_STATEMENT ref=tool:remember_fact).",
            evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
            evidence_ref=evidence_ref,
            fact_key=key,
        )

    def set_l0_pinned(self, key: str, value: str) -> None:
        self.pinned_calls.append((key, value))

    def forget_entity(self, entity: str, *, reason: str = "user_forget_request") -> dict[str, int]:
        self.forget_calls.append((entity, reason))
        before = len(self.hits)
        e_low = entity.lower()
        self.hits = [h for h in self.hits if e_low not in h.fact.text.lower() and e_low not in h.fact.subject.lower()]
        removed = before - len(self.hits)
        return {"l0_removed": removed, "l1_scrubbed": removed, "l2_retracted": removed}

    def export_profile_markdown(self, path: str | Path | None = None) -> str:
        resolved = Path(path) if path is not None else self.profile_md_path
        self.export_calls.append(resolved)
        md = "# User Profile\n"
        if resolved is not None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(md, encoding="utf-8")
        return md

    def unfold_trace(
        self,
        handle: str,
        *,
        line_query: str | None = None,
        max_tokens: int = 1024,
    ) -> _MockUnfoldedTrace:
        if handle not in self.unfold_trace_map:
            raise KeyError(f"Unknown handle {handle!r}")
        rec = self.unfold_trace_map[handle]
        return _MockUnfoldedTrace(
            handle=rec.handle,
            source=rec.source,
            messages=rec.messages,
            rendered=rec.rendered,
            tokens=min(rec.tokens, max_tokens),
            truncated=rec.truncated,
            matched_lines=rec.matched_lines,
            line_query=line_query,
        )


class _FederatedOnlyProvider:
    """Mock provider exposing ``recall_federated`` (without ``recall_federated_raw``)
    plus ``observe_turn`` and ``unfold_branch``."""

    def __init__(self) -> None:
        self.hits: list[_MockFederatedHit] = []
        self.observed_turns: list[tuple[str, str, bool]] = []
        self.branches: dict[str, list[dict[str, Any]]] = {}

    def recall_federated(self, query: str, *, top_k: int = 6) -> list[_MockFederatedHit]:
        q_low = query.lower()
        return [h for h in self.hits if q_low in h.fact.text.lower()][:top_k]

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        del metadata
        return WriteGateDecision(
            allowed=True,
            reason="Allowed by EviMem gate.",
            evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
            evidence_ref=evidence_ref,
            fact_key=key,
        )

    def observe_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        *,
        session_id: str = "default",
        project_hint: bool = False,
    ) -> None:
        del assistant_text
        self.observed_turns.append((user_text, session_id, project_hint))

    def unfold_branch(self, handle: str) -> list[dict[str, Any]]:
        if handle not in self.branches:
            raise KeyError(f"Unknown branch {handle!r}")
        return list(self.branches[handle])


# ---------------------------------------------------------------------------
# 1. Hygiene & Zero-MLX / Zero-Shell Guarantees
# ---------------------------------------------------------------------------


def test_memory_tools_zero_mlx_zero_shell_and_public_hygiene() -> None:
    """Static AST + isolated subprocess check: zero MLX, zero shell, zero private paths."""
    src_path = Path(__file__).resolve().parents[1] / "sg_infer" / "harness" / "memory_tools.py"
    raw = src_path.read_text(encoding="utf-8")

    # Public hygiene invariants
    assert not re.search(r"/Users/[A-Za-z0-9_.-]+/sg\b", raw)
    assert ("chat_ui" + ".html") not in raw

    tree = ast.parse(raw, filename=str(src_path))
    forbidden_modules = {"mlx", "torch", "coremltools", "subprocess"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_modules

    # Fresh subprocess loading memory_tools.py directly must never load MLX
    probe = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('mem_tools_iso', {str(src_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['mem_tools_iso'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "print(json.dumps({\n"
        "    'mlx': any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules),\n"
        "    'torch': 'torch' in sys.modules,\n"
        "    'has_factory': callable(getattr(mod, 'build_memory_tool_specs', None)),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["mlx"] is False
    assert info["torch"] is False
    assert info["has_factory"] is True


# ---------------------------------------------------------------------------
# 2. Factory Normalization & ToolSpec Contracts
# ---------------------------------------------------------------------------


def test_build_memory_tool_specs_direct_and_callable_getter(tmp_path: Path) -> None:
    p1 = _FederatedRawProvider()
    p2 = _FederatedRawProvider()
    p2.hits.append(
        _MockFederatedHit(
            fact=_MockSemanticFact(
                fact_id="f-swap",
                subject="user",
                predicate="editor",
                obj="Neovim",
                text="user.editor = Neovim",
            ),
            score=0.95,
            scope=_MockScope.GLOBAL_USER,
        )
    )

    active: list[Any] = [p1]
    specs_getter = build_memory_tool_specs(lambda: active[0], workspace_root=tmp_path)
    specs_direct = build_memory_tool_specs(p2, workspace_root=tmp_path)

    expected_ro = {
        "search_memory": True,
        "remember_fact": False,
        "forget_memory": False,
        "unfold_trace": True,
    }
    for specs in (specs_getter, specs_direct):
        assert {s.name: s.read_only for s in specs} == expected_ro
        for s in specs:
            assert s.source == "tier0_memory"
            schema = s.to_openai_tool()
            assert schema["type"] == "function"
            assert schema["function"]["parameters"]["additionalProperties"] is False

    # Getter dynamically tracks updated provider
    by_name = {s.name: s for s in specs_getter}
    res_before = json.loads(by_name["search_memory"].handler({"query": "editor"}).output)
    assert res_before["count"] == 0
    active[0] = p2
    res_after = json.loads(by_name["search_memory"].handler({"query": "editor"}).output)
    assert res_after["count"] == 1
    assert res_after["hits"][0]["value"] == "Neovim"

    # None provider fails gracefully without crashing
    specs_none = {s.name: s for s in build_memory_tool_specs(lambda: None)}
    s_out = specs_none["search_memory"].handler({"query": "anything"})
    assert s_out.ok is True
    s_data = json.loads(s_out.output)
    assert s_data["count"] == 0
    assert "no matching memory found; do not guess" in s_data["note"]
    r_out = specs_none["remember_fact"].handler({"key": "k", "value": "v"})
    assert r_out.ok is False
    assert json.loads(r_out.output)["accepted"] is False
    f_out = specs_none["forget_memory"].handler({"topic": "x"})
    assert f_out.ok is False
    assert json.loads(f_out.output)["forgotten"] is False


# ---------------------------------------------------------------------------
# 3. `search_memory`: Federated Raw -> Federated -> Fallback Recall -> Empty
# ---------------------------------------------------------------------------


def test_search_memory_federated_raw_fallback_and_empty_note(tmp_path: Path) -> None:
    # A. recall_federated_raw preferred over recall_federated and recall
    prov_raw = _FederatedRawProvider()
    prov_raw.hits = [
        _MockFederatedHit(
            fact=_MockSemanticFact(
                fact_id="f-proj-1",
                subject="workspace",
                predicate="package_manager",
                obj="uv",
                text="workspace.package_manager = uv",
                source_episode_id="ep-proj-9",
            ),
            score=0.98,
            scope=_MockScope.PROJECT_WORKSPACE,
        ),
        _MockFederatedHit(
            fact=_MockSemanticFact(
                fact_id="f-glob-1",
                subject="user",
                predicate="package_manager",
                obj="poetry",
                text="user.package_manager = poetry",
                source_episode_id="ep-glob-2",
            ),
            score=0.81,
            scope=_MockScope.GLOBAL_USER,
        ),
    ]
    reg = ToolRegistry(ToolPolicy(workspace_root=tmp_path))
    for sp in build_memory_tool_specs(prov_raw):
        reg.register(sp, overwrite=True)

    r_hit = reg.execute(_make_call("search_memory", {"query": "package_manager", "top_k": 5}))
    assert r_hit.ok
    assert prov_raw.recall_calls == [("recall_federated_raw", "package_manager", 5)]
    data = json.loads(r_hit.output)
    assert data["query"] == "package_manager"
    assert data["count"] == 2
    assert data["hits"][0]["scope"] == "project_workspace"
    assert data["hits"][0]["subject"] == "workspace"
    assert data["hits"][0]["predicate"] == "package_manager"
    assert data["hits"][0]["value"] == "uv"
    assert data["hits"][0]["provenance"]["evidence_ref"] == "ep-proj-9"
    assert data["hits"][1]["scope"] == "global_user"
    assert data["hits"][1]["value"] == "poetry"

    # Empty hit -> explicit abstention note telling the model not to guess
    r_empty = reg.execute(_make_call("search_memory", {"query": "nonexistent_quantum_banana"}))
    assert r_empty.ok
    empty_data = json.loads(r_empty.output)
    assert empty_data["count"] == 0
    assert empty_data["hits"] == []
    assert "no matching memory found; do not guess" in empty_data["note"].lower()

    # B. recall_federated fallback when recall_federated_raw is absent
    prov_fed = _FederatedOnlyProvider()
    prov_fed.hits = [
        _MockFederatedHit(
            fact=_MockSemanticFact(
                fact_id="f-fed-1",
                subject="user",
                predicate="timezone",
                obj="America/Los_Angeles",
                text="user.timezone = America/Los_Angeles",
            ),
            score=0.92,
            scope=_MockScope.GLOBAL_USER,
        )
    ]
    specs_fed = {s.name: s for s in build_memory_tool_specs(prov_fed)}
    fed_data = json.loads(specs_fed["search_memory"].handler({"query": "timezone"}).output)
    assert fed_data["count"] == 1
    assert fed_data["hits"][0]["scope"] == "global_user"
    assert fed_data["hits"][0]["value"] == "America/Los_Angeles"

    # C. Plain `recall()` fallback (provider with ONLY `.recall`) + real BuiltInMemoryProvider
    class _PlainRecallOnlyProvider:
        def recall(self, query: str, *, top_k: int = 6) -> list[ProvenanceBlock]:
            del top_k
            if "ruff" not in query.lower():
                return []
            return [
                ProvenanceBlock(
                    content="build.linter = ruff",
                    trust_tier=TrustTier.VERIFIED_L2_FACT,
                    source="builtin:MEMORY.md",
                    fact_key="linter",
                    entity_key="build",
                    value="ruff",
                    timestamp=1700000100.0,
                    evidence_ref="user_turn:1",
                )
            ]

    specs_plain = {s.name: s for s in build_memory_tool_specs(_PlainRecallOnlyProvider())}
    p_data = json.loads(specs_plain["search_memory"].handler({"query": "ruff", "top_k": 3}).output)
    assert p_data["count"] == 1
    assert p_data["hits"][0]["value"] == "ruff"
    assert p_data["hits"][0]["provenance"]["trust_tier"] == TrustTier.VERIFIED_L2_FACT.name

    builtin_mem = BuiltInMemoryProvider(tmp_path / "builtin_mem")
    dec = builtin_mem.write_fact(
        "build.linter",
        "ruff",
        evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
        evidence_ref="user_turn:1",
    )
    assert dec.allowed
    specs_builtin = {s.name: s for s in build_memory_tool_specs(builtin_mem)}
    b_data = json.loads(specs_builtin["search_memory"].handler({"query": "ruff", "top_k": 3}).output)
    assert b_data["count"] >= 1
    assert any("ruff" in h["value"] for h in b_data["hits"])
    assert b_data["hits"][0]["provenance"]["trust_tier"] == TrustTier.VERIFIED_L2_FACT.name
    builtin_mem.close()


# ---------------------------------------------------------------------------
# 4. `remember_fact`: EviMem Acceptance, Rejection & Scope Handling
# ---------------------------------------------------------------------------


def test_remember_fact_honors_evimem_acceptance_and_rejection(tmp_path: Path) -> None:
    profile_md = tmp_path / "USER_PROFILE.md"

    # A. Accepted global write uses EvidenceSource.EXPLICIT_USER_STATEMENT + tool:remember_fact
    prov_ok = _FederatedRawProvider(profile_md_path=profile_md, allow_writes=True)
    specs_ok = {s.name: s for s in build_memory_tool_specs(prov_ok, workspace_root=tmp_path)}
    out_global = specs_ok["remember_fact"].handler(
        {"key": "preferred_editor", "value": "Neovim", "scope": "global"}
    )
    assert out_global.ok
    res_g = json.loads(out_global.output)
    assert res_g["accepted"] is True
    assert res_g["key"] == "preferred_editor"
    assert res_g["value"] == "Neovim"
    assert res_g["scope"] == "global"
    assert res_g["reason"]
    assert len(prov_ok.write_calls) == 1
    assert prov_ok.write_calls[0]["evidence_source"] == EvidenceSource.EXPLICIT_USER_STATEMENT
    assert prov_ok.write_calls[0]["evidence_ref"] == "tool:remember_fact"
    assert prov_ok.write_calls[0]["metadata"]["scope"] == "global"
    assert prov_ok.pinned_calls == [("preferred_editor", "Neovim")]
    assert profile_md.is_file()

    # B. Accepted project write does NOT pin to global L0
    out_proj = specs_ok["remember_fact"].handler(
        {"key": "db.port", "value": "5433", "scope": "project"}
    )
    assert out_proj.ok
    res_p = json.loads(out_proj.output)
    assert res_p["accepted"] is True
    assert res_p["scope"] == "project"
    assert prov_ok.write_calls[1]["metadata"]["scope"] == "project"
    assert len(prov_ok.pinned_calls) == 1  # unchanged!

    # C. Global fallback to `observe_turn` when `set_l0_pinned` is absent
    prov_obs = _FederatedOnlyProvider()
    specs_obs = {s.name: s for s in build_memory_tool_specs(prov_obs)}
    out_obs = specs_obs["remember_fact"].handler(
        {"key": "response_style", "value": "concise", "scope": "global"}
    )
    assert json.loads(out_obs.output)["accepted"] is True
    assert len(prov_obs.observed_turns) == 1
    assert "response_style" in prov_obs.observed_turns[0][0]
    assert prov_obs.observed_turns[0][2] is False

    # D. EviMem rejection via WriteGateDecision(allowed=False) — NEVER bypasses into L0/profile!
    prov_deny = _FederatedRawProvider(profile_md_path=tmp_path / "NO_WRITE.md", allow_writes=False)
    specs_deny = {s.name: s for s in build_memory_tool_specs(prov_deny)}
    out_deny = specs_deny["remember_fact"].handler(
        {"key": "secret_guess", "value": "unverified", "scope": "global"}
    )
    assert out_deny.ok
    res_d = json.loads(out_deny.output)
    assert res_d["accepted"] is False
    assert "EviMem" in res_d["reason"]
    assert prov_deny.pinned_calls == []
    assert not (tmp_path / "NO_WRITE.md").exists()

    # E. EviMem rejection via raised EviMemWriteError handled cleanly without crashing
    class _RaisingEviMemProvider:
        def __init__(self) -> None:
            self.pinned = False

        def write_fact(self, key: str, value: str, **kwargs: Any) -> WriteGateDecision:
            del value, kwargs
            raise EviMemWriteError(
                WriteGateDecision(
                    allowed=False,
                    reason="EviMemWriteError: blocked speculative write",
                    fact_key=key,
                )
            )

        def set_l0_pinned(self, key: str, value: str) -> None:
            del key, value
            self.pinned = True

    prov_raise = _RaisingEviMemProvider()
    specs_raise = {s.name: s for s in build_memory_tool_specs(prov_raise)}
    out_raise = specs_raise["remember_fact"].handler({"key": "k", "value": "v", "scope": "global"})
    res_r = json.loads(out_raise.output)
    assert res_r["accepted"] is False
    assert "blocked speculative write" in res_r["reason"]
    assert prov_raise.pinned is False


# ---------------------------------------------------------------------------
# 5. `forget_memory`: Atomic Zero-Leak Deletion & USER_PROFILE.md Refresh
# ---------------------------------------------------------------------------


def test_forget_memory_zero_leak_and_profile_refresh(tmp_path: Path) -> None:
    profile_md = tmp_path / "USER_PROFILE.md"
    prov = _FederatedRawProvider(profile_md_path=profile_md)
    prov.hits = [
        _MockFederatedHit(
            fact=_MockSemanticFact(
                fact_id="f-1",
                subject="apollo",
                predicate="codename",
                obj="project_apollo",
                text="apollo.codename = project_apollo",
            ),
            score=0.99,
            scope=_MockScope.PROJECT_WORKSPACE,
        )
    ]
    specs = {s.name: s for s in build_memory_tool_specs(prov)}
    f_out = specs["forget_memory"].handler({"topic": "apollo"})
    assert f_out.ok
    f_data = json.loads(f_out.output)
    assert f_data["forgotten"] is True
    assert f_data["topic"] == "apollo"
    assert f_data["deleted"]["l2_retracted"] == 1
    assert prov.forget_calls == [("apollo", "user_requested_forget")]
    assert prov.export_calls == [profile_md]
    assert profile_md.is_file()

    # After forgetting, search_memory must return 0 hits (zero-leak)
    s_data = json.loads(specs["search_memory"].handler({"query": "apollo"}).output)
    assert s_data["count"] == 0
    assert "no matching memory found; do not guess" in s_data["note"]

    # When profile_md_path is None, export_profile_markdown is skipped cleanly
    prov_no_path = _FederatedRawProvider(profile_md_path=None)
    specs_np = {s.name: s for s in build_memory_tool_specs(prov_no_path)}
    out_np = specs_np["forget_memory"].handler({"topic": "old_token", "reason": "privacy_audit"})
    assert json.loads(out_np.output)["forgotten"] is True
    assert prov_no_path.forget_calls == [("old_token", "privacy_audit")]
    assert prov_no_path.export_calls == []

    # End-to-end zero-leak test on real BuiltInMemoryProvider
    real_mem = BuiltInMemoryProvider(tmp_path / "real_zero_leak")
    real_specs = {s.name: s for s in build_memory_tool_specs(real_mem)}
    rem_res = json.loads(
        real_specs["remember_fact"]
        .handler({"key": "vault.codename", "value": "emerald_falcon", "scope": "project"})
        .output
    )
    assert rem_res["accepted"] is True
    assert json.loads(real_specs["search_memory"].handler({"query": "emerald_falcon"}).output)["count"] >= 1

    fg_res = json.loads(real_specs["forget_memory"].handler({"topic": "emerald_falcon"}).output)
    assert fg_res["forgotten"] is True
    assert fg_res["deleted"]["l2_retracted"] >= 1
    after_res = json.loads(real_specs["search_memory"].handler({"query": "emerald_falcon"}).output)
    assert after_res["count"] == 0
    assert "no matching memory found; do not guess" in after_res["note"]
    real_mem.close()


# ---------------------------------------------------------------------------
# 6. `unfold_trace`: TraceLogStore + line_query + fold:// + Missing Handle
# ---------------------------------------------------------------------------


def test_unfold_trace_store_line_query_fold_and_missing(tmp_path: Path) -> None:
    trace_store = TraceLogStore(log_dir=tmp_path / "traces")
    sample_log = "\n".join(
        [
            "=== pytest session starts ===",
            "collected 12 items",
            "tests/test_alpha.py PASSED",
            "tests/test_beta.py FAILED",
            "E   AssertionError: expected 42 got 41",
            "E   in calc.py:18",
            "tests/test_gamma.py PASSED",
        ]
        + [f"verbose_filler_line_{i}: " + ("x" * 60) for i in range(60)]
    )
    rec = trace_store.save(sample_log, label="pytest_run")

    prov = _FederatedRawProvider()
    prov.unfold_trace_map["fold://branch_0001"] = _MockUnfoldedTrace(
        handle="fold://branch_0001",
        source="refold_branch",
        messages=(
            {"role": "assistant", "content": "Checked calc.py"},
            {"role": "tool", "name": "read_symbol", "content": "def add(a, b): return a - b"},
        ),
        rendered="[assistant] Checked calc.py\n[tool:read_symbol] def add(a, b): return a - b",
        tokens=24,
        truncated=False,
        matched_lines=2,
    )

    specs = {s.name: s for s in build_memory_tool_specs(prov, trace_store=trace_store)}

    # A. TraceLogStore with line_query substring + context lines
    u_sub = specs["unfold_trace"].handler(
        {"handle": rec.ref_id, "line_query": "AssertionError", "max_tokens": 256}
    )
    assert u_sub.ok
    d_sub = json.loads(u_sub.output)
    assert d_sub["found"] is True
    assert d_sub["source"] == "trace_store"
    assert d_sub["matched_lines"] == 1
    assert "AssertionError: expected 42 got 41" in d_sub["content"]
    assert "tests/test_beta.py FAILED" in d_sub["content"]

    # B. TraceLogStore with regex line_query + invalid regex literal fallback
    u_rx = specs["unfold_trace"].handler({"handle": rec.ref_id, "line_query": r"calc\.py:\d+"})
    assert u_rx.ok
    assert json.loads(u_rx.output)["matched_lines"] == 1

    u_bad_rx = specs["unfold_trace"].handler({"handle": rec.ref_id, "line_query": "[unclosed_regex"})
    assert u_bad_rx.ok
    assert json.loads(u_bad_rx.output)["matched_lines"] == 0

    # C. Bounded output respects small max_tokens cleanly
    u_trunc = specs["unfold_trace"].handler({"handle": rec.ref_id, "max_tokens": 40})
    assert u_trunc.ok
    d_trunc = json.loads(u_trunc.output)
    assert d_trunc["truncated"] is True
    assert len(d_trunc["content"]) <= 40 * 4

    # D. fold:// handle via mem.unfold_trace(...)
    u_fold = specs["unfold_trace"].handler({"handle": "fold://branch_0001", "max_tokens": 512})
    assert u_fold.ok
    d_fold = json.loads(u_fold.output)
    assert d_fold["found"] is True
    assert d_fold["source"] == "refold_branch"
    assert d_fold["message_count"] == 2
    assert "def add(a, b)" in d_fold["content"]

    # E. fold:// handle fallback via mem.unfold_branch(...) with line_query filtering
    prov_branch = _FederatedOnlyProvider()
    prov_branch.branches["fold://b_fallback"] = [
        {"role": "user", "content": "Investigate timeout"},
        {"role": "tool", "name": "grep_search", "content": "TIMEOUT_MS = 1500"},
        {"role": "assistant", "content": "Found timeout constant"},
    ]
    specs_br = {s.name: s for s in build_memory_tool_specs(prov_branch, trace_store=trace_store)}
    u_br = specs_br["unfold_trace"].handler(
        {"handle": "fold://b_fallback", "line_query": "TIMEOUT_MS", "max_tokens": 256}
    )
    assert u_br.ok
    d_br = json.loads(u_br.output)
    assert d_br["found"] is True
    assert d_br["source"] == "refold_branch"
    assert d_br["matched_lines"] == 1
    assert "TIMEOUT_MS = 1500" in d_br["content"]

    # F. Missing handle returns clean non-crashing error (both mock & BuiltInMemoryProvider)
    u_miss = specs["unfold_trace"].handler({"handle": "trace://does_not_exist"})
    assert u_miss.ok is False
    assert u_miss.error is not None and "not found" in u_miss.error.lower()
    d_miss = json.loads(u_miss.output)
    assert d_miss["found"] is False
    assert rec.ref_id in d_miss["available_trace_handles"]

    bm_miss = BuiltInMemoryProvider(tmp_path / "bm_unfold_miss")
    try:
        bm_specs = {s.name: s for s in build_memory_tool_specs(bm_miss)}
        u_bm_miss = bm_specs["unfold_trace"].handler({"handle": "fold://missing_branch"})
        assert u_bm_miss.ok is False
        assert json.loads(u_bm_miss.output)["found"] is False
    finally:
        bm_miss.close()


# ---------------------------------------------------------------------------
# 7. Permissions (`tier0_safe`), Safe Mode Auto-Allow, Previews & Prefetch Safety
# ---------------------------------------------------------------------------


def test_memory_tools_tier0_safe_permissions_and_action_previews(tmp_path: Path) -> None:
    memory_tool_names = ("search_memory", "remember_fact", "forget_memory", "unfold_trace")
    for name in memory_tool_names:
        assert name in TIER0_SAFE_TOOLS
        assert classify_tool(name) == "tier0_safe"

    # Action previews format clean summaries
    p_search = build_action_preview("search_memory", {"query": "package manager", "top_k": 4})
    assert p_search.category == "tier0_safe"
    assert "package manager" in p_search.summary

    p_rem = build_action_preview(
        "remember_fact", {"key": "editor", "value": "Neovim", "scope": "global"}
    )
    assert p_rem.category == "tier0_safe"
    assert "editor" in p_rem.summary and "Neovim" in p_rem.summary

    p_fgt = build_action_preview("forget_memory", {"topic": "old_secret"})
    assert p_fgt.category == "tier0_safe"
    assert "old_secret" in p_fgt.summary

    p_unf = build_action_preview(
        "unfold_trace", {"handle": "trace://run_1", "line_query": "FAILED", "max_tokens": 512}
    )
    assert p_unf.category == "tier0_safe"
    assert "trace://run_1" in p_unf.summary and "FAILED" in p_unf.summary

    # PermissionManager(mode="safe") auto-allows all 4 memory tools WITHOUT prompting,
    # while still denying Tier-1 workspace tools.
    ws = tmp_path / "safe_ws"
    ws.mkdir()
    (ws / "demo.py").write_text("X = 1\n", encoding="utf-8")

    prompted: list[ActionPreview] = []
    pm_safe = PermissionManager(
        mode="safe",
        workspace_root=ws,
        prompt_fn=lambda prev: (prompted.append(prev), "n")[1],
    )
    policy = ToolPolicy(
        workspace_root=ws,
        allow_mutations=True,
        approval_callback=pm_safe.check_tool_allowed,
        read_approval_callback=pm_safe.check_tool_allowed,
    )
    reg = ToolRegistry(policy)
    register_code_tools(reg, ws)

    trace_store = TraceLogStore()
    tr = trace_store.save("line 1 ok\nline 2 ERROR boom\n", label="safe_test")
    mem = BuiltInMemoryProvider(tmp_path / "safe_mem")
    try:
        for spec in build_memory_tool_specs(mem, trace_store=trace_store, workspace_root=ws):
            reg.register(spec, overwrite=True)

        # All 4 Tier-0 memory tools auto-allowed in safe mode with ZERO prompts
        r_rem = reg.execute(
            _make_call("remember_fact", {"key": "tooling.runner", "value": "pytest", "scope": "global"})
        )
        r_srch = reg.execute(_make_call("search_memory", {"query": "pytest"}))
        r_unf = reg.execute(_make_call("unfold_trace", {"handle": tr.ref_id, "line_query": "ERROR"}))
        r_fgt = reg.execute(_make_call("forget_memory", {"topic": "pytest"}))
        assert r_rem.ok and json.loads(r_rem.output)["accepted"] is True
        assert r_srch.ok and json.loads(r_srch.output)["count"] >= 1
        assert r_unf.ok and "ERROR boom" in json.loads(r_unf.output)["content"]
        assert r_fgt.ok and json.loads(r_fgt.output)["forgotten"] is True
        assert prompted == []

        # Tier-1 tools still denied cleanly in safe mode
        assert not reg.execute(_make_call("read_file", {"path": "demo.py"})).ok
        assert not reg.execute(_make_call("edit_hunk", {"path": "demo.py", "old_str": "1", "new_str": "2"})).ok
        assert not reg.execute(_make_call("run_shell", {"command": "echo hi"})).ok
        assert prompted == []

        # Prefetcher registers read-only memory tools only (never mutating remember_fact/forget_memory)
        prefetcher = SpeculativeToolPrefetcher(root_dir=ws, max_workers=2)
        try:
            pf_names = set(reg.register_read_only_with_prefetcher(prefetcher))
            assert "search_memory" in pf_names
            assert "unfold_trace" in pf_names
            assert "remember_fact" not in pf_names
            assert "forget_memory" not in pf_names
        finally:
            prefetcher.shutdown(wait=True)
    finally:
        mem.close()


def test_sync_public_spruce_readme_and_hygiene_include_memory_tools() -> None:
    """Verify public Spruce staging script mentions dual-scope memory tools & slash commands and stays local-only."""
    import importlib.util

    inf_root = Path(__file__).resolve().parents[1]
    script_path = inf_root / "scripts" / "sync_public_spruce.py"
    if not script_path.is_file():
        pytest.skip("scripts/sync_public_spruce.py not present in staged public copy")
    spec = importlib.util.spec_from_file_location("sync_public_spruce_check", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    readme = mod.PUBLIC_README_MD
    for token in (
        "search_memory",
        "remember_fact",
        "forget_memory",
        "unfold_trace",
        "/profile",
        "/forget <topic>",
        "/memory undo",
    ):
        assert token in readme, f"Missing {token!r} in PUBLIC_README_MD"

    assert "sg_infer/harness/memory_tools.py" not in mod.EXCLUDED_REL_PATHS
    assert "tests/test_memory_tools.py" not in mod.EXCLUDED_REL_PATHS

    # Confirm both new files pass every public hygiene FORBIDDEN_PATTERNS regex
    for rel in ("sg_infer/harness/memory_tools.py", "tests/test_memory_tools.py"):
        content = (inf_root / rel).read_text(encoding="utf-8")
        for label, pat in mod.FORBIDDEN_PATTERNS:
            assert not pat.search(content), f"Hygiene pattern {label} matched in {rel}"
