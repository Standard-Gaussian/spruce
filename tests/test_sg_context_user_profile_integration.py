"""Pure-CPU integration tests for dual-scope `SGContextMemoryProvider` & `UnifiedAssistant`
user-profile evolution, Block-0 prefix invariance, undo, zero-leak forget, and markdown sync.

100% pure CPU and isolated in `tmp_path` — never touches `~/.local/share/standard-gaussian/`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from sg_infer.harness.attc_cascade import ATTCSystemPowerState
from sg_infer.harness.memory_skills import (
    ConflictResolution,
    EvidenceSource,
    EviMemWriteGate,
    ProvenanceBlock,
    TrustTier,
    WriteGateDecision,
    resolve_provenance_conflicts,
)
from sg_infer.runtime.protocols import CompletionResponse, MemoryProvider, ModelCapabilities
from sg_infer.runtime.unified_assistant import (
    AssistantStackConfig,
    BuiltInMemoryProvider,
    NullMemoryProvider,
    SGContextMemoryProvider,
    UnifiedAssistant,
)


def _nominal_power_state() -> ATTCSystemPowerState:
    return ATTCSystemPowerState(
        thermal_state="nominal",
        battery_pct=95.0,
        on_ac=True,
        is_charging=True,
        headroom_gib=24.0,
        metal_ws_gib=37.44,
        total_ram_gb=48.0,
        source="test_nominal",
    )


class _ScriptedModel:
    """Minimal pure-CPU ModelProvider recording every request."""

    def __init__(self, model_id: str = "test-fast-4b", reply: str = "Acknowledged.") -> None:
        self._model_id = model_id
        self._reply = reply
        self.calls: list[dict[str, Any]] = []
        self._capabilities = ModelCapabilities(
            params_b=4.0,
            supports_native_metal=False,
            supports_prefix_cache=True,
            supports_kv_branching=True,
            default_tool_dialect="qwen",
            recommended_quant_bits=4,
            architecture="dense",
            weights_gib=2.11,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return "custom"

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str | None = None,
        **kwargs: Any,
    ) -> CompletionResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools is not None else None,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "effort": effort,
                "kwargs": dict(kwargs),
            }
        )
        return CompletionResponse(
            content=self._reply,
            model=self._model_id,
            prompt_tokens=64,
            completion_tokens=8,
        )

    def health(self) -> dict[str, Any]:
        return {"ok": True, "model_id": self._model_id}

    def close(self) -> None:
        return None


# =============================================================================
# 1. Config & Provider Init (Isolation, Auto Path Resolution, Legacy Guard)
# =============================================================================


class TestConfigAndInit:
    def test_assistant_stack_config_defaults_and_serialization(self, tmp_path: Path) -> None:
        default_cfg = AssistantStackConfig(workspace_root=str(tmp_path))
        assert default_cfg.global_user_db_path is None
        assert default_cfg.profile_md_path is None

        blank_cfg = AssistantStackConfig(
            workspace_root=str(tmp_path),
            global_user_db_path="   ",
            profile_md_path="",
        )
        assert blank_cfg.global_user_db_path is None
        assert blank_cfg.profile_md_path is None

        explicit_cfg = AssistantStackConfig(
            workspace_root=str(tmp_path),
            global_user_db_path=str(tmp_path / "global_user.sqlite"),
            profile_md_path=str(tmp_path / "USER_PROFILE.md"),
        )
        json_file = explicit_cfg.to_file(tmp_path / "cfg.json")
        assert AssistantStackConfig.from_file(json_file) == explicit_cfg
        yaml_file = explicit_cfg.to_file(tmp_path / "cfg.yaml")
        assert AssistantStackConfig.from_file(yaml_file) == explicit_cfg

    def test_profile_md_path_auto_resolution_isolated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        fake_home = tmp_path / "fake_home"
        fake_home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

        mem = SGContextMemoryProvider(
            db_path=tmp_path / "proj.sqlite",
            global_user_db_path=tmp_path / "global.sqlite",
            profile_md_path="AUTO",
            repo_root=tmp_path,
        )
        try:
            expected_md = str(
                fake_home / ".local" / "share" / "standard-gaussian" / "USER_PROFILE.md"
            )
            assert mem.profile_md_path == expected_md
            assert mem.global_user_db_path == str(tmp_path / "global.sqlite")
            st = mem.stats()
            assert st["backend"] == "sg_context"
            assert st["profile_md_path"] == expected_md
            assert st["dual_scope"] is True
        finally:
            mem.close()

    def test_defensive_kwargs_forwarding_for_legacy_bridge(self, tmp_path: Path) -> None:
        received_kwargs: dict[str, Any] = {}

        class _LegacyBridge:
            def __init__(self, db_path: str, *, embedder: Any = None, quant_mode: str = "sq8") -> None:
                received_kwargs.update(
                    {"db_path": db_path, "embedder": embedder, "quant_mode": quant_mode}
                )
                self.store = object()
                self.l0_snapshot_sha256 = "abc123"

            def snapshot_l0_profile(self) -> str:
                return ""

            def stats(self) -> dict[str, Any]:
                return {"embedder_backend": "hashing_fallback", "embedder_model_id": "legacy"}

            def close(self) -> None:
                return None

        class _DummyEmbedder:
            backend = "hashing_fallback"
            model_id = "legacy"

        with patch.object(
            SGContextMemoryProvider,
            "_lazy_import_sg_context",
            return_value=(_LegacyBridge, lambda **_kw: _DummyEmbedder(), None),
        ):
            mem = SGContextMemoryProvider(
                db_path=tmp_path / "legacy.sqlite",
                global_user_db_path=tmp_path / "global.sqlite",
                profile_md_path=tmp_path / "USER_PROFILE.md",
                repo_root=tmp_path,
            )
            try:
                assert mem.degraded_to_builtin is False
                assert set(received_kwargs.keys()) == {"db_path", "embedder", "quant_mode"}
                assert mem.observe_turn("hello")["session_id"] == "default"
                assert mem.undo_event("ev-missing") is False
                assert mem.recent_memory_events() == []
                assert mem.export_profile_markdown() == ""
                assert mem.sync_from_markdown("# Empty") == {
                    "added": 0,
                    "updated": 0,
                    "retracted": 0,
                    "unchanged": 0,
                }
                assert mem.refresh_l0_snapshot() == ""
                assert mem.pin_file_span("a.py", 1, 2) is None
                st = mem.stats()
                assert st["backend"] == "sg_context"
                assert st["dual_scope"] is True
                assert st["profile_md_path"] == str(tmp_path / "USER_PROFILE.md")
            finally:
                mem.close()


# =============================================================================
# 2. Dual-Scope Global vs Project Precedence (PROJECT_WORKSPACE > GLOBAL_USER)
# =============================================================================


class TestDualScopePrecedence:
    def test_project_overrides_global_without_mutating_global_db(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        global_db = tmp_path / "global_user.sqlite"
        profile_md = tmp_path / "USER_PROFILE.md"
        proj_a_db = tmp_path / "proj_a" / "sg_context.sqlite"
        proj_b_db = tmp_path / "proj_b" / "sg_context.sqlite"

        mem_a = SGContextMemoryProvider(
            db_path=proj_a_db,
            global_user_db_path=global_db,
            profile_md_path=profile_md,
            repo_root=tmp_path / "proj_a",
        )
        try:
            assert mem_a.stats()["dual_scope"] is True
            assert mem_a.stats()["profile_md_path"] == str(profile_md)

            # Seed global preferences + project-specific override in Project A
            obs_global = mem_a.observe_turn(
                "My name is Maya. I prefer uv over pip for packaging. I use ruff for linting.",
                "Got it!",
                session_id="sess_a1",
            )
            assert len(obs_global.events) >= 2

            obs_proj = mem_a.observe_turn(
                "In this repo we use poetry for packaging.",
                "Noted for this repository.",
                session_id="sess_a1",
            )
            assert len(obs_proj.events) >= 1

            # 1. Raw federated recall: PROJECT_WORKSPACE beats GLOBAL_USER
            raw_active = mem_a.recall_federated_raw("package manager", top_k=6, include_overridden=False)
            assert any(
                r["value"] == "poetry" and r["scope"] == "project_workspace" and r["overridden"] is False
                for r in raw_active
            )
            assert not any(r["value"] == "uv" for r in raw_active)
            # Verify all required dict keys are present
            expected_keys = {
                "fact_id",
                "scope",
                "subject",
                "predicate",
                "value",
                "text",
                "score",
                "valid_from",
                "overridden",
            }
            for row in raw_active:
                assert expected_keys.issubset(row.keys())

            # 2. Including overridden surfaces BOTH project winner and overridden global entry
            raw_all = mem_a.recall_federated_raw("package manager", top_k=6, include_overridden=True)
            assert any(r["value"] == "poetry" and r["scope"] == "project_workspace" and not r["overridden"] for r in raw_all)
            assert any(r["value"] == "uv" and r["scope"] == "global_user" and r["overridden"] for r in raw_all)

            # 3. ProvenanceBlock federated recall + upgraded recall() preserve precedence
            fed_blocks = mem_a.recall_federated("package manager", top_k=6)
            assert any(
                b.value == "poetry" and b.source == "sg_context:project_l2" for b in fed_blocks
            )
            assert not any(b.value == "uv" for b in fed_blocks)

            # Upgraded recall() returns BOTH project override AND non-overridden global facts!
            recalled_pkg = mem_a.recall("package manager", top_k=6)
            assert any(b.value == "poetry" and b.source == "sg_context:project_l2" for b in recalled_pkg)
            assert not any(b.value == "uv" for b in recalled_pkg)

            recalled_lint = mem_a.recall("linter", top_k=6)
            assert any(b.value == "ruff" and b.source == "sg_context:global_l2" for b in recalled_lint)

            # 4. Same-key ProvenanceBlock conflict resolution picks project_l2 over newer global_l2
            all_blocks = mem_a.recall_federated("package manager", top_k=6, include_overridden=True)
            proj_blk = next(b for b in all_blocks if b.source == "sg_context:project_l2")
            glob_blk = next(b for b in all_blocks if b.source == "sg_context:global_l2")
            assert proj_blk.timestamp > glob_blk.timestamp

            same_key_proj = ProvenanceBlock(
                content=proj_blk.content,
                trust_tier=proj_blk.trust_tier,
                source=proj_blk.source,
                fact_key="preferred_package_manager",
                entity_key=None,
                value=proj_blk.value,
                timestamp=proj_blk.timestamp,
                evidence_ref=proj_blk.evidence_ref,
            )
            same_key_glob = ProvenanceBlock(
                content=glob_blk.content,
                trust_tier=glob_blk.trust_tier,
                source=glob_blk.source,
                fact_key="preferred_package_manager",
                entity_key=None,
                value=glob_blk.value,
                timestamp=glob_blk.timestamp,
                evidence_ref=glob_blk.evidence_ref,
            )
            resolved, conflicts = resolve_provenance_conflicts([same_key_glob, same_key_proj])
            assert len(resolved) == 1
            assert resolved[0].value == "poetry"
            assert resolved[0].source == "sg_context:project_l2"
            assert len(conflicts) == 1
            assert conflicts[0].winning_value == "poetry"
            assert conflicts[0].superseded_value == "uv"
        finally:
            mem_a.close()

        # 5. Project B sharing ONLY the global DB still sees global `uv` (never mutated by Project A!)
        mem_b = SGContextMemoryProvider(
            db_path=proj_b_db,
            global_user_db_path=global_db,
            profile_md_path=profile_md,
            repo_root=tmp_path / "proj_b",
        )
        try:
            b_hits = mem_b.recall("package manager", top_k=6)
            assert any(b.value == "uv" and b.source == "sg_context:global_l2" for b in b_hits)
            assert not any(b.value == "poetry" for b in b_hits)

            b_summary = mem_b.profile_summary()
            assert b_summary["global_active_facts"] >= 2
            assert b_summary["project_active_facts"] == 0
        finally:
            mem_b.close()


# =============================================================================
# 3. Passive `observe_turn` + Block-0 Invariance + Session-Boundary Refresh
# =============================================================================


class TestUnifiedAssistantSessionLifecycle:
    def test_passive_observe_turn_preserves_block0_mid_session_and_promotes_next_session(
        self, tmp_path: Path
    ) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        ws = tmp_path / "workspace"
        ws.mkdir()
        global_db = tmp_path / "global_user.sqlite"
        profile_md = tmp_path / "USER_PROFILE.md"

        engine = _ScriptedModel("test-fast-4b", reply="Understood, will follow your setup.")
        cfg = AssistantStackConfig(
            model="test-fast-4b",
            memory_backend="sg_context",
            global_user_db_path=str(global_db),
            profile_md_path=str(profile_md),
            workspace_root=str(ws),
        )

        with UnifiedAssistant(cfg, engine=engine, power_state_fn=_nominal_power_state) as asst:
            assert isinstance(asst.memory, SGContextMemoryProvider)
            assert asst.memory.stats()["dual_scope"] is True

            sha_session_1 = asst.block0_sha256
            sys_session_1 = asst.session.frozen_prefix.rendered_system_content
            assert "Elena" not in sys_session_1

            # Turn 1: User states durable identity + hardware + always-tool rule
            r1 = asst.chat_turn(
                "My name is Elena, I'm on a MacBook Pro M5 with 48GB unified memory, "
                "and always use uv for Python packaging."
            )
            assert r1.success is True
            assert r1.block0_sha256 == sha_session_1
            assert r1.block0_intact is True
            # Block 0 MUST stay 100% immutable mid-session even after passive observe_turn!
            assert asst.block0_sha256 == sha_session_1
            assert "Elena" not in asst.session.frozen_prefix.rendered_system_content

            # Turn 2 (same session): Block 0 still byte-identical; L2 recalls uv at tail!
            r2 = asst.chat_turn("Which Python packaging tool should we use?")
            assert r2.block0_sha256 == sha_session_1
            assert r2.block0_intact is True
            assert asst.block0_sha256 == sha_session_1
            assert any("uv" in (h.value or h.content).lower() for h in r2.memory_hits)

            # System prompt sent to model on Turn 1 and Turn 2 MUST be byte-identical
            assert engine.calls[0]["messages"][0]["content"] == engine.calls[1]["messages"][0]["content"]
            assert "<recalled_memory>" in engine.calls[1]["messages"][-1]["content"]
            assert "<recalled_memory>" not in engine.calls[1]["messages"][0]["content"]
            assert len(asst.session.history) >= 4

            # Session-boundary consolidation + prefix refresh (clear_messages=False first)
            preserved_sha = asst.refresh_session_prefix(clear_messages=False)
            assert preserved_sha != sha_session_1
            assert len(asst.session.history) >= 4
            assert "Elena" in asst.session.frozen_prefix.rendered_system_content
            assert "uv" in asst.session.frozen_prefix.rendered_system_content

            # Full consolidate_and_refresh_session clears messages and exports USER_PROFILE.md
            sid = f"ua_{id(asst)}"
            boundary = asst.consolidate_and_refresh_session(
                sid, sync_markdown=True, clear_messages=True
            )
            assert boundary["session_id"] == sid
            assert boundary["messages_cleared"] is True
            assert boundary["block0_sha256"] == asst.block0_sha256
            assert asst.session.history == []
            assert profile_md.is_file()
            md_content = profile_md.read_text(encoding="utf-8")
            assert "Elena" in md_content
            assert "uv" in md_content

            # Session 2 Turn 1 uses the new promoted L0 Block 0 and preserves it cleanly
            sha_session_2 = asst.block0_sha256
            r3 = asst.chat_turn("Start the next task.")
            assert r3.block0_sha256 == sha_session_2
            assert r3.block0_intact is True
            assert "Elena" in engine.calls[-1]["messages"][0]["content"]

        # Verify `memory_backend="auto"` ALSO forwards dual-scope & profile_md_path!
        cfg_auto = AssistantStackConfig(
            model="test-fast-4b",
            memory_backend="auto",
            global_user_db_path=str(global_db),
            profile_md_path=str(profile_md),
            workspace_root=str(ws),
        )
        with UnifiedAssistant(
            cfg_auto, engine=_ScriptedModel("test-fast-4b"), power_state_fn=_nominal_power_state
        ) as asst_auto:
            assert isinstance(asst_auto.memory, SGContextMemoryProvider)
            assert asst_auto.memory.global_user_db_path == str(global_db)
            assert asst_auto.memory.profile_md_path == str(profile_md)
            assert asst_auto.memory.repo_root == str(ws.resolve())
            assert asst_auto.memory.stats()["dual_scope"] is True
            assert "Elena" in asst_auto.session.frozen_prefix.rendered_system_content

    def test_refresh_session_prefix_fallback_for_custom_memory_provider(
        self, tmp_path: Path
    ) -> None:
        class _MinimalCustomMemory(MemoryProvider):
            def __init__(self) -> None:
                self.l0 = "Initial custom L0"
                self._gate = EviMemWriteGate()

            def recall(
                self,
                query: str,
                *,
                top_k: int = 6,
                min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
            ) -> list[ProvenanceBlock]:
                del query, top_k, min_trust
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
                del metadata
                return self._gate.evaluate(evidence_source, evidence_ref, content=value, fact_key=key)

            def resolve_conflicts(
                self, blocks: Sequence[ProvenanceBlock]
            ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
                return resolve_provenance_conflicts(blocks)

            def snapshot_l0_profile(self) -> str:
                return self.l0

            def stats(self) -> dict[str, Any]:
                return {"backend": "minimal_custom"}

        custom_mem = _MinimalCustomMemory()
        engine = _ScriptedModel("test-custom")
        cfg = AssistantStackConfig(model="test-custom", workspace_root=str(tmp_path))
        with UnifiedAssistant(
            cfg, engine=engine, memory=custom_mem, power_state_fn=_nominal_power_state
        ) as asst:
            sha_before = asst.block0_sha256
            custom_mem.l0 = "Updated custom L0 after session boundary"
            sha_after = asst.refresh_session_prefix(clear_messages=True)
            assert sha_after != sha_before
            assert "Updated custom L0" in asst.session.frozen_prefix.rendered_system_content


# =============================================================================
# 4. Undo Events, Zero-Leak Forget Across Scopes, Markdown Sync, ReFold/Pin
# =============================================================================


class TestUndoForgetMarkdownAndCodingHooks:
    def test_undo_event_and_recent_memory_events(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        mem = SGContextMemoryProvider(
            db_path=tmp_path / "proj.sqlite",
            global_user_db_path=tmp_path / "global.sqlite",
            profile_md_path=tmp_path / "USER_PROFILE.md",
        )
        try:
            mem.observe_turn("I prefer flake8 for linting.", session_id="s_undo")
            assert any(h["value"] == "flake8" for h in mem.recall_federated_raw("linter"))

            mem.observe_turn("Actually I switched from flake8 to ruff for linting.", session_id="s_undo")
            assert any(h["value"] == "ruff" for h in mem.recall_federated_raw("linter"))
            assert not any(h["value"] == "flake8" for h in mem.recall_federated_raw("linter"))

            events = mem.recent_memory_events(limit=10)
            assert len(events) >= 2
            assert all(isinstance(e, dict) and "event_id" in e and "summary_pill" in e for e in events)

            superseded_ev = next(
                e for e in events if e["action"] == "superseded" and e["new_value"] == "ruff"
            )
            assert mem.undo_event(superseded_ev["event_id"]) is True
            # Repeating undo on an already-undone event must return False
            assert mem.undo_event(superseded_ev["event_id"]) is False

            # Prior fact (`flake8`) restored cleanly, `ruff` removed!
            after_raw = mem.recall_federated_raw("linter", top_k=6)
            assert any(h["value"] == "flake8" for h in after_raw)
            assert not any(h["value"] == "ruff" for h in after_raw)
        finally:
            mem.close()

    def test_forget_entity_zero_leak_across_global_and_project_scopes(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        secret_token = "ObsidianVault99"
        global_db = tmp_path / "global.sqlite"
        proj_db = tmp_path / "project.sqlite"
        profile_md = tmp_path / "USER_PROFILE.md"

        mem = SGContextMemoryProvider(
            db_path=proj_db,
            global_user_db_path=global_db,
            profile_md_path=profile_md,
        )
        try:
            # Plant traces across Global L0, Global L1/L2, and Project L2
            mem.set_l0_pinned("secret_project", f"Tracks {secret_token}")
            mem.observe_turn(
                f"Please remember that my codename is {secret_token}.",
                "Noted.",
                session_id="s_secret",
            )
            dec = mem.write_fact(
                "vault.codename",
                secret_token,
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="vault.toml:1",
            )
            assert dec.allowed is True
            mem.export_profile_markdown(profile_md)
            assert secret_token.lower() in profile_md.read_text(encoding="utf-8").lower()

            counts = mem.forget_entity(secret_token)
            assert counts["l0_removed"] >= 1
            assert counts["l1_scrubbed"] >= 1
            assert counts["l2_retracted"] >= 1

            # Zero leakage across every recall / snapshot / export / event API
            needle = secret_token.lower()
            assert not any(needle in b.content.lower() for b in mem.recall(secret_token, top_k=10))
            assert not any(
                needle in b.content.lower()
                for b in mem.recall_federated(secret_token, top_k=10, include_overridden=True)
            )
            assert not any(
                needle in r["text"].lower() or needle in r["value"].lower()
                for r in mem.recall_federated_raw(secret_token, top_k=10, include_overridden=True)
            )
            assert needle not in mem.refresh_l0_snapshot().lower()
            assert needle not in mem.export_profile_markdown().lower()
            assert needle not in profile_md.read_text(encoding="utf-8").lower()
            for ev in mem.recent_memory_events(limit=50):
                assert needle not in str(ev).lower()
        finally:
            mem.close()

        # Verify zero plaintext residue in BOTH SQLite files!
        for db_file in (global_db, proj_db):
            conn = sqlite3.connect(str(db_file))
            try:
                tables = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                ]
                for tbl in tables:
                    if tbl.endswith(("_content", "_data", "_idx", "_docsize", "_config")):
                        continue
                    rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()  # noqa: S608
                    for row in rows:
                        assert secret_token.lower() not in str(row).lower(), (
                            f"Leaked token in {db_file.name}:{tbl}: {row}"
                        )
            finally:
                conn.close()

    def test_profile_markdown_export_edit_and_sync_roundtrip(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        md_path = tmp_path / "USER_PROFILE.md"
        mem = SGContextMemoryProvider(
            db_path=tmp_path / "proj.sqlite",
            global_user_db_path=tmp_path / "global.sqlite",
            profile_md_path=md_path,
        )
        try:
            mem.observe_turn(
                "My name is Sam. I prefer uv over pip. I prefer flake8 for linting.",
                session_id="s_md",
            )
            exported = mem.export_profile_markdown(md_path)
            assert md_path.is_file()
            assert "Sam" in exported
            assert "uv" in exported
            assert "flake8" in exported

            # Manually edit USER_PROFILE.md: update name, delete linter, add editor
            edited_lines: list[str] = []
            for ln in exported.splitlines():
                if "flake8" in ln:
                    continue  # Delete linter fact
                if "- name:" in ln:
                    edited_lines.append("- name: Samuel")  # Update fact
                else:
                    edited_lines.append(ln)
            edited_lines.extend(["", "## Toolchain", "- preferred_editor: neovim", ""])
            md_path.write_text("\n".join(edited_lines), encoding="utf-8")

            sync_counts = mem.sync_from_markdown(md_path)
            assert sync_counts["added"] >= 1
            assert sync_counts["updated"] >= 1
            assert sync_counts["retracted"] >= 1

            refreshed_l0 = mem.refresh_l0_snapshot()
            assert "Samuel" in refreshed_l0
            assert "neovim" in refreshed_l0
            assert "flake8" not in refreshed_l0

            raw_editor = mem.recall_federated_raw("editor", top_k=6)
            assert any(r["value"] == "neovim" for r in raw_editor)
            assert not any(r["value"] == "flake8" for r in mem.recall_federated_raw("linter", top_k=6))

            # Also test syncing directly from an inline markdown text string
            inline_counts = mem.sync_from_markdown(
                "# User Profile\n\n## Identity\n- name: Samuel\n\n## Toolchain\n- preferred_editor: helix\n"
            )
            assert inline_counts["updated"] >= 1
            assert any(r["value"] == "helix" for r in mem.recall_federated_raw("editor", top_k=6))
        finally:
            mem.close()

    def test_pin_file_span_and_unfold_trace_pass_through(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        (tmp_path / "sample.py").write_text(
            "def alpha():\n    return 42\n\ndef beta():\n    return 99\n",
            encoding="utf-8",
        )
        mem = SGContextMemoryProvider(
            db_path=tmp_path / "proj.sqlite",
            repo_root=tmp_path,
        )
        try:
            pinned = mem.pin_file_span("sample.py", 1, 2, symbol="alpha", reason="active edit")
            assert pinned is not None
            assert "return 42" in getattr(pinned, "content", str(pinned))

            # Fold a branch on RuntimeMemoryBridge.refold -> unfold_trace falls back cleanly to unfold_branch!
            branch = mem.open_fold_branch(
                [{"role": "user", "content": "Inspect sample.py"}],
                "Inspect alpha",
                branch_id="br_trace_1",
            )
            assert branch is not None
            branch.append_message({"role": "assistant", "content": "alpha returns 42"})
            folded = mem.fold_branch(branch, verified_outcome="alpha=42", append_to_parent=False)
            assert folded is not None

            unfolded = mem.unfold_trace(folded.handle)
            assert isinstance(unfolded, list)
            assert any("alpha returns 42" in str(m.get("content", "")) for m in unfolded)

            # Also verify CodingReFoldSession unfold_trace with line_query directly on bridge
            coding_branch = mem._bridge.branch_explore("Inspect sample.py lines")
            coding_branch.append_message({"role": "tool", "name": "read_file", "content": "def alpha():\n    return 42\n"})
            f2f = mem._bridge.fold_to_fact(coding_branch, verified_outcome="alpha returns 42")
            unfolded_trace = mem.unfold_trace(f2f.folded_block.handle, line_query="return 42", max_tokens=256)
            assert "return 42" in getattr(unfolded_trace, "rendered", str(unfolded_trace))
        finally:
            mem.close()


# =============================================================================
# 5. BuiltInMemoryProvider & NullMemoryProvider Graceful API Compatibility
# =============================================================================


class TestBuiltInAndNullProviderCompatibility:
    def test_builtin_memory_provider_exposes_all_profile_and_trace_methods(
        self, tmp_path: Path
    ) -> None:
        mem = BuiltInMemoryProvider(tmp_path / "builtin_mem")
        try:
            mem.set_l0_profile("- Initial L0 rule")
            snap1 = mem.snapshot_l0_profile()
            assert "Initial L0 rule" in snap1

            # Mid-session write does not alter frozen snapshot until refresh_l0_snapshot()
            mem.set_l0_profile("- Updated next-session L0 rule")
            assert mem.snapshot_l0_profile() == snap1
            snap2 = mem.refresh_l0_snapshot()
            assert "Updated next-session L0 rule" in snap2

            assert mem.write_fact(
                "preferred_linter",
                "ruff",
                evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
                evidence_ref="turn_1",
            ).allowed

            obs = mem.observe_turn("I prefer ruff", "Noted.", session_id="s1")
            assert obs["session_id"] == "s1"

            cons = mem.consolidate_session("s1")
            assert cons["session_id"] == "s1"

            raw_hits = mem.recall_federated_raw("preferred_linter", top_k=4)
            assert any(
                h["predicate"] == "preferred_linter"
                and h["value"] == "ruff"
                and h["scope"] == "project_workspace"
                for h in raw_hits
            )

            fed_blocks = mem.recall_federated("preferred_linter", top_k=4)
            assert any(b.value == "ruff" for b in fed_blocks)

            assert mem.undo_event("ev-nonexistent") is False
            assert mem.recent_memory_events(limit=5) == []

            md_file = tmp_path / "builtin_profile.md"
            md = mem.export_profile_markdown(md_file)
            assert "Updated next-session L0 rule" in md
            assert md_file.is_file()

            assert mem.sync_from_markdown(md_file) == {
                "added": 0,
                "updated": 0,
                "retracted": 0,
                "unchanged": 0,
            }

            summary = mem.profile_summary()
            assert summary["backend"] == "builtin"
            assert summary["project_active_facts"] == 1

            unfolded = mem.unfold_trace("fold://missing")
            assert unfolded["found"] is False

            pinned = mem.pin_file_span("foo.py", 1, 5)
            assert pinned["pinned"] is False

            assert mem.stats()["backend"] == "builtin"
        finally:
            mem.close()

    def test_null_memory_provider_exposes_all_profile_and_trace_methods(
        self, tmp_path: Path
    ) -> None:
        mem = NullMemoryProvider()
        try:
            assert mem.snapshot_l0_profile() == ""
            assert mem.refresh_l0_snapshot() == ""
            assert mem.observe_turn("hello", "hi", session_id="s0")["session_id"] == "s0"
            assert mem.consolidate_session("s0")["session_id"] == "s0"
            assert mem.recall_federated_raw("anything") == []
            assert mem.recall_federated("anything") == []
            assert mem.undo_event("ev-1") is False
            assert mem.recent_memory_events() == []
            assert mem.export_profile_markdown(tmp_path / "unused.md") == ""
            assert mem.sync_from_markdown("# Empty") == {
                "added": 0,
                "updated": 0,
                "retracted": 0,
                "unchanged": 0,
            }
            assert mem.profile_summary()["backend"] == "none"
            assert mem.unfold_trace("fold://none")["found"] is False
            assert mem.pin_file_span("bar.py", 10, 20)["pinned"] is False
            assert mem.stats()["backend"] == "none"
        finally:
            mem.close()
