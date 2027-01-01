"""Pure-CPU unit & integration tests for the Modular BYO Unified Local Assistant Runtime.

100% pure CPU — zero Metal / MLX GPU inference or weight loading!
Covers:
  1. Full 5-component integrated turn (`Engine` + `Memory` + `Cascade` + `KVPolicy` + `SGAgent`
     with 6-dialect tool calls, `search_docs`, and atomic `.json`/`.py` syntax validation).
  2. BYO-Model plugin (custom `ModelProvider` via `ComponentRegistry` AND direct DI +
     `OpenAIHTTPEngineProvider` with `httpx.MockTransport` + `<=2B -> q6_g64` floor + adapters).
  3. BYO-Memory plugin (custom `MemoryProvider` via registry & DI + `BuiltInMemoryProvider`
     frozen L0 + `SGContextMemoryProvider` real bridge & graceful fallback when absent).
  4. BYO-Cascade plugin + `ATTCCascadeProvider` escalating failed fast turns to `strong_engine`
     and clamping escalation off under simulated low battery, thermal, and memory pressure.
  5. BYO-Tool plugin + `>12` tools `DynamicToolRouter` tail injection while keeping `block0_sha256`
     100% byte-identical across turns.
  6. EviMem Write Gate & Provenance Conflict Override inside `UnifiedAssistant`.
  7. ReFold `run_folded_subtask()` using real `RadixPrefixCache.open_branch`/`drop_branch`.
  8. `KVPrecisionGuard` upgrading `kivi_q4 -> q8` when `batch_size > 1` on reasoning turns.
  9. Config JSON/YAML round-trip + CLI `sg-infer stack-info --json` and `sg-infer assistant --dry-run`.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from safetensors.numpy import save_file as save_safetensors_np
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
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
from sg_infer.harness.tools import ToolSpec
from sg_infer.runtime import (
    AdapterProvider,
    AssistantStackConfig,
    ATTCCascadeProvider,
    BuiltInMemoryProvider,
    CascadeDecision,
    CascadeRouterProvider,
    CompletionResponse,
    ComponentRegistry,
    DefaultKVPolicyProvider,
    KnowledgeHit,
    KnowledgeLookupResult,
    KnowledgeSidecarProvider,
    KVPolicyDecision,
    KVPolicyProvider,
    LocalAdapterProvider,
    LocalAutoEngineProvider,
    MemoryProvider,
    ModelCapabilities,
    ModelProvider,
    OpenAIHTTPEngineProvider,
    PrefillRefineResult,
    PrefillRefinerProvider,
    QATPCRefineProvider,
    SGContextMemoryProvider,
    UnifiedAssistant,
    WikiSSDSidecarProvider,
    infer_model_capabilities,
)
from sg_infer.server.app import _deterministic_tokenize

# ---------------------------------------------------------------------------
# Pure-CPU Scripted / Custom Test Providers
# ---------------------------------------------------------------------------


class ScriptedModelProvider:
    """Pure-CPU deterministic ``ModelProvider`` recording every request for assertions."""

    def __init__(
        self,
        model_id: str,
        handler: Callable[[Sequence[dict[str, Any]], Sequence[dict[str, Any]] | None, int], CompletionResponse],
        *,
        backend_name: str = "custom",
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        self._model_id = model_id
        self._backend_name = backend_name
        self._handler = handler
        self._capabilities = capabilities or ModelCapabilities(
            params_b=4.0,
            supports_native_metal=False,
            supports_prefix_cache=True,
            supports_kv_branching=True,
            default_tool_dialect="qwen",
            recommended_quant_bits=4,
            architecture="dense",
            weights_gib=2.11,
        )
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend_name(self) -> str:
        return self._backend_name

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
        call_idx = len(self.calls)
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
        return self._handler(messages, tools, call_idx)

    def health(self) -> dict[str, Any]:
        return {"ok": not self.closed, "model_id": self._model_id, "backend": self._backend_name}

    def close(self) -> None:
        self.closed = True


class InMemoryBYOMemoryProvider(MemoryProvider):
    """Minimal user-supplied ``MemoryProvider`` verifying true BYO-Memory swappability."""

    def __init__(self, *, l0_profile: str = "User prefers concise Apple Silicon diffs.") -> None:
        self._l0 = l0_profile
        self._gate = EviMemWriteGate()
        self._blocks: list[ProvenanceBlock] = []
        self.recall_queries: list[str] = []

    def recall(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_trust: TrustTier = TrustTier.L1_EPISODIC_NOTE,
    ) -> list[ProvenanceBlock]:
        self.recall_queries.append(query)
        q_low = query.lower()
        hits = [
            b
            for b in self._blocks
            if b.trust_tier >= min_trust
            and (
                (b.fact_key and b.fact_key.lower() in q_low)
                or any(w in b.content.lower() for w in q_low.split() if len(w) >= 3)
            )
        ]
        resolved, _ = resolve_provenance_conflicts(hits)
        return resolved[:top_k]

    def write_fact(
        self,
        key: str,
        value: str,
        *,
        evidence_source: EvidenceSource | str,
        evidence_ref: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> WriteGateDecision:
        decision = self._gate.evaluate(
            evidence_source=evidence_source,
            evidence_ref=evidence_ref,
            content=value,
            fact_key=key,
        )
        if not decision.allowed:
            return decision
        self._blocks.append(
            ProvenanceBlock(
                content=f"{key} = {value}",
                trust_tier=TrustTier.VERIFIED_L2_FACT,
                source="byo_in_memory",
                fact_key=key,
                value=value,
                timestamp=float((metadata or {}).get("timestamp", 100.0)),
                evidence_ref=evidence_ref,
            )
        )
        return decision

    def resolve_conflicts(
        self,
        blocks: Sequence[ProvenanceBlock],
    ) -> tuple[list[ProvenanceBlock], list[ConflictResolution]]:
        return resolve_provenance_conflicts(blocks)

    def snapshot_l0_profile(self) -> str:
        return self._l0

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "byo_in_memory",
            "facts": len(self._blocks),
            "evimem_gate": self._gate.stats(),
        }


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


def _create_dummy_adapter_dir(root: Path, *, name: str, base_model: str, layers: int = 28) -> Path:
    """Create a tiny valid safetensors header + adapter_config.json for pure-CPU inspection tests."""
    adir = root / name / "mlx_adapter"
    adir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "fine_tune_type": "lora",
        "base_model_name_or_path": base_model,
        "lora_parameters": {
            "rank": 8,
            "scale": 2.0,
            "dropout": 0.0,
            "keys": ["self_attn.q_proj", "mlp.down_proj"],
        },
    }
    (adir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    header: dict[str, Any] = {}
    offset = 0
    for i in range(layers):
        for proj in ("self_attn.q_proj", "mlp.down_proj"):
            for part, shape in (("lora_a", [64, 8]), ("lora_b", [8, 64])):
                nbytes = shape[0] * shape[1] * 2
                header[f"model.layers.{i}.{proj}.{part}"] = {
                    "dtype": "F16",
                    "shape": shape,
                    "data_offsets": [offset, offset + nbytes],
                }
                offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    with open(adir / "adapters.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)
    return adir


# =============================================================================
# 1. Full 5-Component Integrated Turn (Engine + Memory + Cascade + KV + SGAgent)
# =============================================================================


class TestFullFiveComponentIntegration:
    def test_integrated_turn_with_gemma4_dialect_search_docs_memory_and_syntax_guard(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "architecture.md").write_text(
            "# Deployment Architecture\n\n"
            "The production gateway listens on port 9443 with TLS 1.3 enabled.\n",
            encoding="utf-8",
        )

        def _fast_handler(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None,
            call_idx: int,
        ) -> CompletionResponse:
            if call_idx == 0:
                # Emit Gemma-4 native tool call to invoke workspace BM25 search_docs!
                return CompletionResponse(
                    content='<|tool_call>call:search_docs{query:<|"|>gateway port TLS<|"|>, top_k:3}<tool_call|>',
                    model="gemma-4-test",
                    prompt_tokens=120,
                    completion_tokens=20,
                )
            if call_idx == 1:
                # First try writing invalid JSON to verify SGAgent's atomic pre-write syntax guard!
                return CompletionResponse(
                    content=(
                        '<tool_call>{"name": "write_file", '
                        '"arguments": {"path": "summary.json", "content": "{\\"port\\": 9443,}"}}</tool_call>'
                    ),
                    model="gemma-4-test",
                    prompt_tokens=220,
                    completion_tokens=25,
                )
            if call_idx == 2:
                # Verify the syntax error was fed back to the model, then self-correct with valid JSON!
                assert any("not valid JSON" in str(m.get("content", "")) for m in messages if m.get("role") == "tool")
                return CompletionResponse(
                    content=(
                        '<atem:invoke name="write_file">'
                        '<atem:parameter name="path">summary.json</atem:parameter>'
                        '<atem:parameter name="content">{"port": 9443, "tls": "1.3"}</atem:parameter>'
                        "</atem:invoke>"
                    ),
                    model="gemma-4-test",
                    prompt_tokens=300,
                    completion_tokens=30,
                )
            return CompletionResponse(
                content="Verified gateway port 9443 (TLS 1.3) and saved summary.json.",
                model="gemma-4-test",
                prompt_tokens=380,
                completion_tokens=18,
                cached_tokens=320,
            )

        fast_engine = ScriptedModelProvider("gemma-4-test", _fast_handler)
        strong_engine = ScriptedModelProvider(
            "strong-flagship",
            lambda _m, _t, _i: CompletionResponse(content="unused", model="strong-flagship"),
        )
        mem = BuiltInMemoryProvider(tmp_path / "mem")
        mem.set_l0_profile("- Workspace owner: Apple Silicon M5 Pro team")
        write_dec = mem.write_fact(
            "tls_policy",
            "TLS 1.3 mandatory in production",
            evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
            evidence_ref="architecture.md:3",
        )
        assert write_dec.allowed is True

        cfg = AssistantStackConfig(
            model="gemma-4-test",
            strong_model="strong-flagship",
            workspace_root=str(ws),
            kv_cache_mode="kivi_q4",
            max_turns=8,
        )
        with UnifiedAssistant(
            cfg,
            engine=fast_engine,
            strong_engine=strong_engine,
            memory=mem,
            power_state_fn=_nominal_power_state,
        ) as asst:
            assert isinstance(asst.engine, ModelProvider)
            assert isinstance(asst.memory, MemoryProvider)
            assert isinstance(asst.cascade, CascadeRouterProvider)
            assert isinstance(asst.kv_policy, KVPolicyProvider)
            assert isinstance(asst.adapter_manager, AdapterProvider)

            res = asst.chat_turn("Find the gateway port and TLS policy and save summary.json")

            assert res.success is True
            assert res.escalated is False
            assert res.model_used == "gemma-4-test"
            assert res.block0_intact is True
            assert len(res.block0_sha256) == 64
            assert len(strong_engine.calls) == 0  # Fast turn passed intrinsic verification -> zero escalation
            assert res.kv_policy.effective_mode == "kivi_q4"
            assert any("tls_policy" in (h.fact_key or "") for h in res.memory_hits)

            # Verify 3 tool calls ran across Gemma-4, Qwen, and XML_ATEM dialects!
            tool_names = [tc["name"] for tc in res.tool_calls]
            assert tool_names == ["search_docs", "write_file", "write_file"]
            assert res.tool_calls[0]["is_error"] is False
            assert res.tool_calls[1]["is_error"] is True  # Invalid JSON blocked before disk write!
            assert res.tool_calls[2]["is_error"] is False  # Self-corrected JSON succeeded!

            saved = json.loads((ws / "summary.json").read_text(encoding="utf-8"))
            assert saved == {"port": 9443, "tls": "1.3"}

            # Recalled memory appeared strictly at tail, never mutating Block 0
            first_msgs = fast_engine.calls[0]["messages"]
            assert "<recalled_memory>" in first_msgs[-1]["content"]
            assert "<recalled_memory>" not in first_msgs[0]["content"]


# =============================================================================
# 2. BYO-Model Plugin (ComponentRegistry, Direct DI, OpenAI HTTP, Quant Floor)
# =============================================================================


class TestBYOModelPlugins:
    def test_byo_model_via_component_registry_and_direct_injection(self, tmp_path: Path) -> None:
        reg = ComponentRegistry()

        def _inkling_factory(config: AssistantStackConfig, model: str) -> ModelProvider:
            return ScriptedModelProvider(
                model_id=model,
                backend_name="inkling_custom",
                capabilities=ModelCapabilities(
                    params_b=1.5,
                    supports_native_metal=False,
                    default_tool_dialect="qwen",
                    recommended_quant_bits=6,
                ),
                handler=lambda _m, _t, _i: CompletionResponse(
                    content=f"Hello from registered {model}!",
                    model=model,
                ),
            )

        reg.register_engine("my-inkling-v1", _inkling_factory)
        assert "my-inkling-v1" in reg.list_components()["engine"]

        # 1. Config-string BYO resolution via ComponentRegistry
        cfg = AssistantStackConfig(
            model="my-inkling-v1",
            engine_backend="my-inkling-v1",
            memory_backend="none",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(cfg, registry=reg, power_state_fn=_nominal_power_state) as asst:
            res = asst.run("Say hi")
            assert res.answer == "Hello from registered my-inkling-v1!"
            assert res.model_used == "my-inkling-v1"
            desc = asst.describe_stack()
            assert desc["components"]["engine"]["origin"] == "byo_registry"
            assert desc["components"]["engine"]["backend"] == "inkling_custom"
            assert desc["guardrails"]["recommended_quant_preset"] == "q6_g64"

        with pytest.raises(ValueError, match="engine_backend='custom'"):
            UnifiedAssistant(
                AssistantStackConfig(
                    model="unregistered-model",
                    engine_backend="custom",
                    memory_backend="none",
                    workspace_root=str(tmp_path),
                ),
                registry=reg,
                power_state_fn=_nominal_power_state,
            )

        # 2. Direct DI override takes precedence cleanly
        direct_eng = ScriptedModelProvider(
            "my-direct-model",
            lambda _m, _t, _i: CompletionResponse(content="Direct DI reply", model="my-direct-model"),
        )
        with UnifiedAssistant(
            cfg,
            engine=direct_eng,
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst2:
            res2 = asst2.run("Ping")
            assert res2.answer == "Direct DI reply"
            assert asst2.describe_stack()["components"]["engine"]["origin"] == "byo_instance"

    def test_openai_http_engine_provider_pure_cpu_mock_transport(self, tmp_path: Path) -> None:
        seen_requests: list[dict[str, Any]] = []

        def _mock_transport_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "ollama/llama3.3-8b"}]})
            body = json.loads(request.content.decode("utf-8"))
            seen_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Remote OpenAI-compatible server answered cleanly.",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 64,
                        "completion_tokens": 8,
                        "prompt_tokens_details": {"cached_tokens": 32},
                    },
                },
            )

        client = httpx.Client(
            base_url="http://mock-llm.local/v1",
            transport=httpx.MockTransport(_mock_transport_handler),
        )
        http_engine = OpenAIHTTPEngineProvider(
            model_id="ollama/llama3.3-8b",
            base_url="http://mock-llm.local",
            api_key="test-key",
            client=client,
        )
        assert http_engine.health()["ok"] is True

        cfg = AssistantStackConfig(
            model="ollama/llama3.3-8b",
            engine_backend="openai_http",
            memory_backend="none",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(cfg, engine=http_engine, power_state_fn=_nominal_power_state) as asst:
            res = asst.chat_turn("Summarize local status")
            assert res.answer == "Remote OpenAI-compatible server answered cleanly."
            assert len(seen_requests) == 1
            assert seen_requests[0]["model"] == "ollama/llama3.3-8b"
            assert seen_requests[0]["messages"][0]["role"] == "system"

    def test_quant_floor_and_adapter_inspection_pure_cpu(self, tmp_path: Path) -> None:
        caps_2b = infer_model_capabilities("Qwen/Qwen3.5-2B")
        assert caps_2b.recommended_quant_bits == 6
        assert caps_2b.recommended_quant_preset == "q6_g64"

        caps_4b = infer_model_capabilities("Qwen/Qwen3-4B-Instruct-2507")
        assert caps_4b.recommended_quant_bits == 4
        assert caps_4b.recommended_quant_preset == "q4_g64"
        assert caps_4b.supports_native_metal is True

        # Pure-CPU adapter header inspection + <=2B q6_g64 enforcement
        adir = _create_dummy_adapter_dir(
            tmp_path,
            name="exp_qwen17b_lora",
            base_model="Qwen/Qwen3-1.7B",
            layers=28,
        )
        mgr = LocalAdapterProvider(adapter_path=str(adir), fuse_mode="bf16_fold_quant", search_root=tmp_path)
        inspected = mgr.inspect(adir)
        assert inspected["rank"] == 8
        assert inspected["recommended_quant_bits"] == 6
        assert inspected["recommended_quant_preset"] == "q6_g64"
        assert mgr.active_adapter() == "exp_qwen17b_lora"
        assert mgr.activate("base") == "base"

        # LocalAutoEngineProvider never loads GPU weights at __init__ or health() time
        local_eng = LocalAutoEngineProvider("Qwen/Qwen3-4B-Instruct-2507", adapter_path=str(adir))
        assert local_eng.is_loaded is False
        h = local_eng.health()
        assert h["loaded"] is False
        assert h["recommended_quant_bits"] == 6  # Inherited <=2B adapter floor!


# =============================================================================
# 3. BYO-Memory Plugin + BuiltInMemoryProvider + SGContextMemoryProvider Bridge
# =============================================================================


class TestBYOMemoryAndSGContextBridge:
    def test_byo_memory_registered_and_direct_swapping(self, tmp_path: Path) -> None:
        reg = ComponentRegistry()
        custom_mem = InMemoryBYOMemoryProvider(l0_profile="FROZEN_L0_CUSTOM_PROFILE")
        reg.register_memory("my_custom_mem", lambda config: custom_mem)

        engine = ScriptedModelProvider(
            "test-model",
            lambda _m, _t, _i: CompletionResponse(content="Done.", model="test-model"),
        )
        cfg = AssistantStackConfig(
            model="test-model",
            memory_backend="my_custom_mem",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(
            cfg,
            engine=engine,
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst:
            assert asst.describe_stack()["components"]["memory"]["origin"] == "byo_registry"
            assert "FROZEN_L0_CUSTOM_PROFILE" in asst.session.frozen_prefix.rendered_system_content

            # Write verified fact through BYO memory & verify recall on next turn
            dec = asst.remember(
                "release_branch",
                "main-v2",
                evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
                evidence_ref="user_turn_1",
            )
            assert dec.allowed is True
            res = asst.chat_turn("Which release_branch should we cut from?")
            assert any(h.value == "main-v2" for h in res.memory_hits)
            assert "main-v2" in engine.calls[0]["messages"][-1]["content"]

    def test_builtin_memory_freezes_l0_across_mid_session_writes(self, tmp_path: Path) -> None:
        mem = BuiltInMemoryProvider(tmp_path / "builtin_mem")
        mem.set_l0_profile("- Initial static L0 user rule")

        engine = ScriptedModelProvider(
            "test-model",
            lambda _m, _t, _i: CompletionResponse(content="Ack.", model="test-model"),
        )
        cfg = AssistantStackConfig(model="test-model", workspace_root=str(tmp_path))
        with UnifiedAssistant(
            cfg,
            engine=engine,
            memory=mem,
            power_state_fn=_nominal_power_state,
        ) as asst:
            sha_before = asst.block0_sha256
            l0_before = mem.snapshot_l0_profile()

            # Mutate disk L0 & L2 mid-session -> active session snapshot & Block 0 MUST NOT change!
            mem.set_l0_profile("- Mutated future L0 user rule")
            dec = asst.remember(
                "cache_dir",
                "/var/cache/sg",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="tool_call_9",
            )
            assert dec.allowed is True
            assert mem.snapshot_l0_profile() == l0_before
            res = asst.chat_turn("What is the cache_dir?")
            assert res.block0_sha256 == sha_before
            assert res.block0_intact is True
            assert any(h.value == "/var/cache/sg" for h in res.memory_hits)

    def test_sg_context_memory_provider_real_bridge_and_graceful_fallback(self, tmp_path: Path) -> None:
        # A. Test real sg_context bridge when available (100% pure CPU HashingFallbackEmbedder!)
        if SGContextMemoryProvider.is_available():
            sg_mem = SGContextMemoryProvider(db_path=tmp_path / "sg_ctx.sqlite")
            try:
                assert sg_mem.degraded_to_builtin is False
                sg_mem.set_l0_pinned("device", "M5 Pro 48GB")
                snap = sg_mem.snapshot_l0_profile()
                assert "M5 Pro 48GB" in snap

                # EviMem gate MUST block unverified inference before touching sg_context!
                bad = sg_mem.write_fact(
                    "db.port",
                    "9999",
                    evidence_source=EvidenceSource.MODEL_INFERENCE,
                    evidence_ref="guess_1",
                )
                assert bad.allowed is False

                good = sg_mem.write_fact(
                    "db.port",
                    "5432",
                    evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                    evidence_ref="config.toml:12",
                )
                assert good.allowed is True
                hits = sg_mem.recall("db port", top_k=4)
                assert any(h.value == "5432" and h.trust_tier == TrustTier.VERIFIED_L2_FACT for h in hits)
                assert sg_mem.stats()["backend"] == "sg_context"
            finally:
                sg_mem.close()

        # B. Simulate absent sg_context -> MUST degrade cleanly to BuiltInMemoryProvider without crashing!
        with patch.object(
            SGContextMemoryProvider,
            "_lazy_import_sg_context",
            return_value=(None, None, "ModuleNotFoundError: No module named 'sg_context'"),
        ):
            fb_mem = SGContextMemoryProvider(
                db_path=tmp_path / "missing" / "sg_ctx.sqlite",
                fallback_to_builtin=True,
                fallback_dir=tmp_path / "fallback_store",
            )
            try:
                assert fb_mem.degraded_to_builtin is True
                assert fb_mem.stats()["backend"] == "sg_context_fallback_builtin"
                dec = fb_mem.write_fact(
                    "fallback_key",
                    "fallback_val",
                    evidence_source=EvidenceSource.VERIFIED_TEST_PASS,
                    evidence_ref="pytest:ok",
                )
                assert dec.allowed is True
                hits = fb_mem.recall("fallback_key")
                assert any(h.value == "fallback_val" for h in hits)
            finally:
                fb_mem.close()


# =============================================================================
# 4. BYO-Cascade Plugin + ATTCCascadeProvider (Escalation & Power Governor)
# =============================================================================


class TestCascadeEscalationAndPowerGovernor:
    def test_attc_cascade_escalates_failing_fast_turn_to_strong_engine(self, tmp_path: Path) -> None:
        # Fast model emits unclosed <think> trace (fails IntrinsicVerifier!)
        fast = ScriptedModelProvider(
            "qwen3-4b",
            lambda _m, _t, _i: CompletionResponse(
                content="<think>Still thinking about the proof without closing",
                model="qwen3-4b",
                prompt_tokens=80,
                completion_tokens=15,
            ),
        )
        strong = ScriptedModelProvider(
            "gemma4-26b",
            lambda _m, _t, _i: CompletionResponse(
                content="Final verified answer from Gemma-4-26B: 42.",
                model="gemma4-26b",
                prompt_tokens=80,
                completion_tokens=12,
            ),
        )
        cfg = AssistantStackConfig(
            model="qwen3-4b",
            strong_model="gemma4-26b",
            memory_backend="none",
            workspace_root=str(tmp_path),
            cascade_enforce_rate_cap=False,
        )
        with UnifiedAssistant(
            cfg,
            engine=fast,
            strong_engine=strong,
            power_state_fn=_nominal_power_state,
        ) as asst:
            res = asst.chat_turn("Solve the hard theorem")
            assert res.escalated is True
            assert isinstance(asst.cascade, ATTCCascadeProvider)
            assert asst.cascade.fit_report.fits_48gb is True
            assert res.model_used == "gemma4-26b"
            assert "42" in res.answer
            assert res.cascade_decision.intrinsic_passed is False
            assert len(fast.calls) == 1
            assert len(strong.calls) == 1

    def test_attc_cascade_clamps_under_low_battery_and_thermal_pressure(self, tmp_path: Path) -> None:
        fast = ScriptedModelProvider(
            "qwen3-4b",
            lambda _m, _t, _i: CompletionResponse(
                content="<think>Unclosed trace that would normally escalate",
                model="qwen3-4b",
            ),
        )
        strong = ScriptedModelProvider(
            "gemma4-26b",
            lambda _m, _t, _i: CompletionResponse(content="Should not run!", model="gemma4-26b"),
        )
        cfg = AssistantStackConfig(
            model="qwen3-4b",
            strong_model="gemma4-26b",
            memory_backend="none",
            workspace_root=str(tmp_path),
            cascade_enforce_rate_cap=False,
        )
        with UnifiedAssistant(
            cfg,
            engine=fast,
            strong_engine=strong,
            power_state_fn=_nominal_power_state,
        ) as asst:
            # 1. Low battery off AC (< 20%) -> escalation clamped OFF!
            low_batt = ATTCSystemPowerState(
                thermal_state="nominal",
                battery_pct=14.0,
                on_ac=False,
                headroom_gib=20.0,
            )
            res_batt = asst.chat_turn("Hard prompt on low battery", power_state=low_batt)
            assert res_batt.escalated is False
            assert res_batt.model_used == "qwen3-4b"
            assert res_batt.cascade_decision.throttled is True
            assert res_batt.cascade_decision.effective_batch_size == 1
            assert any("low_battery" in r for r in res_batt.cascade_decision.throttle_reasons)
            assert len(strong.calls) == 0

            # 2. Serious thermal throttling -> escalation clamped OFF!
            hot_mac = ATTCSystemPowerState(
                thermal_state="serious",
                battery_pct=90.0,
                on_ac=True,
                headroom_gib=20.0,
            )
            res_therm = asst.chat_turn("Hard prompt under thermal load", power_state=hot_mac)
            assert res_therm.escalated is False
            assert res_therm.cascade_decision.throttled is True
            assert any("thermal_serious" in r for r in res_therm.cascade_decision.throttle_reasons)
            assert len(strong.calls) == 0

    def test_byo_cascade_router_via_registry(self, tmp_path: Path) -> None:
        class KeywordCascadeRouter:
            def decide(
                self,
                prompt: str,
                *,
                fast_response: CompletionResponse | str | None = None,
                power_state: Any | None = None,
                metadata: Mapping[str, Any] | None = None,
            ) -> CascadeDecision:
                wants_strong = "FORCE_STRONG" in prompt
                return CascadeDecision(
                    escalate=wants_strong,
                    selected_tier="strong" if wants_strong else "fast",
                    reasons=("keyword_trigger",) if wants_strong else (),
                )

        reg = ComponentRegistry()
        reg.register_cascade("keyword_router", lambda: KeywordCascadeRouter())

        fast = ScriptedModelProvider(
            "fast-m", lambda _m, _t, _i: CompletionResponse(content="fast reply", model="fast-m")
        )
        strong = ScriptedModelProvider(
            "strong-m", lambda _m, _t, _i: CompletionResponse(content="strong reply", model="strong-m")
        )
        cfg = AssistantStackConfig(
            model="fast-m",
            strong_model="strong-m",
            cascade_backend="keyword_router",
            memory_backend="none",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(
            cfg,
            engine=fast,
            strong_engine=strong,
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst:
            assert asst.describe_stack()["components"]["cascade"]["origin"] == "byo_registry"
            r1 = asst.chat_turn("Easy question")
            assert r1.escalated is False and r1.answer == "fast reply"
            r2 = asst.chat_turn("Please FORCE_STRONG verification")
            assert r2.escalated is True and r2.answer == "strong reply"


# =============================================================================
# 5. BYO-Tool Plugin + >12 Tools DynamicToolRouter + Immutable Block 0
# =============================================================================


class TestBYOToolsAndDynamicRouterImmutability:
    def test_gt12_tools_tail_injection_preserves_byte_identical_block0(self, tmp_path: Path) -> None:
        refund_log: list[dict[str, Any]] = []
        k8s_log: list[dict[str, Any]] = []

        def _make_extra_tools() -> list[ToolSpec]:
            return [
                ToolSpec(
                    name="stripe_refund",
                    description="Issue a customer payment refund in Stripe billing by charge_id.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "charge_id": {"type": "string", "description": "Stripe charge ID"},
                            "amount_cents": {"type": "integer", "description": "Refund amount in cents"},
                        },
                        "required": ["charge_id", "amount_cents"],
                    },
                    handler=lambda a: (refund_log.append(dict(a)) or {"refunded": True, **a}),
                    read_only=False,
                    source="custom",
                ),
                ToolSpec(
                    name="k8s_restart_pod",
                    description="Restart a Kubernetes pod in a cluster namespace.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "namespace": {"type": "string"},
                            "pod": {"type": "string"},
                        },
                        "required": ["namespace", "pod"],
                    },
                    handler=lambda a: (k8s_log.append(dict(a)) or {"restarted": True, **a}),
                    read_only=False,
                    source="custom",
                ),
                ToolSpec(
                    name="slack_post_message",
                    description="Post an update to a Slack team channel.",
                    parameters={"type": "object", "properties": {"channel": {"type": "string"}}, "required": ["channel"]},
                    handler=lambda a: {"posted": True, **a},
                    read_only=False,
                    source="custom",
                ),
                ToolSpec(
                    name="jira_create_ticket",
                    description="Create a Jira engineering issue ticket.",
                    parameters={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
                    handler=lambda a: {"ticket": "ENG-101", **a},
                    read_only=False,
                    source="custom",
                ),
                ToolSpec(
                    name="linear_sync_sprint",
                    description="Synchronize Linear sprint milestones.",
                    parameters={"type": "object", "properties": {"team": {"type": "string"}}, "required": ["team"]},
                    handler=lambda a: {"synced": True, **a},
                    read_only=True,
                    source="custom",
                ),
                ToolSpec(
                    name="github_merge_pr",
                    description="Merge an approved GitHub pull request.",
                    parameters={"type": "object", "properties": {"pr": {"type": "integer"}}, "required": ["pr"]},
                    handler=lambda a: {"merged": True, **a},
                    read_only=False,
                    source="custom",
                ),
            ]

        reg = ComponentRegistry()
        reg.register_tool_plugin("saas_ops", lambda: _make_extra_tools()[:4])

        def _tool_engine_handler(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None,
            call_idx: int,
        ) -> CompletionResponse:
            last_msg = messages[-1]
            if last_msg["role"] == "user" and "refund" in last_msg["content"].lower():
                return CompletionResponse(
                    content=(
                        '<tool_call>{"name": "stripe_refund", '
                        '"arguments": {"charge_id": "ch_99", "amount_cents": 2500}}</tool_call>'
                    ),
                    model="tool-test",
                )
            if last_msg["role"] == "user" and "kubernetes" in last_msg["content"].lower():
                return CompletionResponse(
                    content=(
                        '<tool_call>{"name": "k8s_restart_pod", '
                        '"arguments": {"namespace": "prod", "pod": "api-0"}}</tool_call>'
                    ),
                    model="tool-test",
                )
            return CompletionResponse(content="Action completed.", model="tool-test")

        engine = ScriptedModelProvider("tool-test", _tool_engine_handler)
        cfg = AssistantStackConfig(
            model="tool-test",
            memory_backend="none",
            workspace_root=str(tmp_path),
            tool_plugins=["saas_ops"],
            enable_dynamic_tool_router=True,
        )
        with UnifiedAssistant(
            cfg,
            engine=engine,
            extra_tools=_make_extra_tools()[4:],  # total = 10 builtins + 6 BYO = 16 (> 12!)
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst:
            desc = asst.describe_stack()
            assert desc["components"]["tools"]["total_tools"] > 12
            assert desc["components"]["tools"]["dynamic_router_active"] is True
            assert desc["components"]["tools"]["block0_tools"] <= 6

            sha_init = asst.block0_sha256

            # Turn 1: Stripe refund -> stripe_refund injected strictly at tail!
            r1 = asst.chat_turn("Issue a Stripe billing refund for charge ch_99")
            assert r1.block0_sha256 == sha_init
            assert r1.block0_intact is True
            assert "stripe_refund" in r1.retrieved_tools
            assert refund_log == [{"charge_id": "ch_99", "amount_cents": 2500}]

            # Turn 2: Kubernetes restart -> k8s_restart_pod injected strictly at tail!
            r2 = asst.chat_turn("Restart the Kubernetes pod api-0 in namespace prod")
            assert r2.block0_sha256 == sha_init
            assert r2.block0_intact is True
            assert "k8s_restart_pod" in r2.retrieved_tools
            assert k8s_log == [{"namespace": "prod", "pod": "api-0"}]

            # Verify Block-0 system message & Block-0 tool schemas sent to model stayed 100% identical!
            sys_turn1 = engine.calls[0]["messages"][0]["content"]
            sys_turn2 = engine.calls[2]["messages"][0]["content"]
            tools_turn1 = engine.calls[0]["tools"]
            tools_turn2 = engine.calls[2]["tools"]
            assert sys_turn1 == sys_turn2
            assert tools_turn1 == tools_turn2
            assert "<retrieved_tools>" not in sys_turn1
            assert "<retrieved_tools>" in engine.calls[0]["messages"][-1]["content"]
            assert "<retrieved_tools>" in engine.calls[2]["messages"][-1]["content"]


# =============================================================================
# 6. EviMem Write Gate & Provenance Conflict Override Inside UnifiedAssistant
# =============================================================================


class TestEviMemAndProvenanceConflicts:
    def test_evimem_rejects_inference_accepts_verified_and_live_overrides_stale_l2(
        self, tmp_path: Path
    ) -> None:
        engine = ScriptedModelProvider(
            "mem-test",
            lambda _m, _t, _i: CompletionResponse(content="Using fresh value.", model="mem-test"),
        )
        cfg = AssistantStackConfig(
            model="mem-test",
            memory_backend="builtin",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(cfg, engine=engine, power_state_fn=_nominal_power_state) as asst:
            # 1. Unverified MODEL_INFERENCE write -> REJECTED!
            d_inf = asst.remember(
                "api_port",
                "7777",
                evidence_source=EvidenceSource.MODEL_INFERENCE,
                evidence_ref="hallucination_1",
            )
            assert d_inf.allowed is False

            # 2. Missing evidence_ref on VERIFIED_TOOL_OUTPUT -> REJECTED!
            d_noref = asst.remember(
                "api_port",
                "8080",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="",
            )
            assert d_noref.allowed is False

            # 3. Verified L2 writes -> ACCEPTED!
            d_ok1 = asst.remember(
                "api_port",
                "8080",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="old_config.json:4",
            )
            d_ok2 = asst.remember(
                "region",
                "us-west1",
                evidence_source=EvidenceSource.EXPLICIT_USER_STATEMENT,
                evidence_ref="user_turn_2",
            )
            assert d_ok1.allowed is True
            assert d_ok2.allowed is True

            gate_stats = asst.memory.stats()["evimem_gate"]
            assert gate_stats["allowed"] == 2
            assert gate_stats["rejected"] == 2

            # 4. Live workspace file contradicts stale L2 api_port=8080 -> LIVE_TOOL_OUTPUT wins,
            #    while uncontradicted L2 fact (region=us-west1) is preserved!
            fresh_file_block = ProvenanceBlock(
                content="api_port = 9090",
                trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
                source="live:config.json",
                fact_key="api_port",
                value="9090",
                timestamp=9999999999.0,
                evidence_ref="config.json:4",
            )
            res = asst.chat_turn(
                "What are the api_port and region settings?",
                live_evidence=[fresh_file_block],
            )
            assert len(res.conflict_resolutions) == 1
            conflict = res.conflict_resolutions[0]
            assert conflict.key == "api_port"
            assert conflict.winning_value == "9090"
            assert conflict.superseded_value == "8080"
            assert conflict.stale_superseded is True

            # Active memory hits contain fresh 9090 + uncontradicted us-west1 (NOT stale 8080!)
            hit_vals = {h.fact_key: h.value for h in res.memory_hits}
            assert hit_vals["api_port"] == "9090"
            assert hit_vals["region"] == "us-west1"


# =============================================================================
# 7. ReFold Branch-and-Drop Subtask Folding (`run_folded_subtask`)
# =============================================================================


class TestReFoldSubtaskBranchAndDrop:
    def test_run_folded_subtask_drops_branch_kv_and_appends_bounded_tail_summary(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "notes.txt").write_text("Critical finding: cache hit rate is 96.4%.\n", encoding="utf-8")

        def _branch_engine_handler(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None,
            call_idx: int,
        ) -> CompletionResponse:
            if call_idx == 0:
                return CompletionResponse(
                    content='<tool_call>{"name": "read_file", "arguments": {"path": "notes.txt"}}</tool_call>',
                    model="refold-test",
                    completion_tokens=16,
                )
            # Emit intentionally verbose noisy text (> 300 tokens) to prove <=200-token compaction!
            verbose = "Verified metric: cache hit rate is 96.4%. " + ("noisy detail token " * 140)
            return CompletionResponse(content=verbose, model="refold-test", completion_tokens=320)

        engine = ScriptedModelProvider("refold-test", _branch_engine_handler)
        cfg = AssistantStackConfig(
            model="refold-test",
            memory_backend="none",
            workspace_root=str(ws),
            enable_branch_and_fold=True,
        )
        with UnifiedAssistant(cfg, engine=engine, power_state_fn=_nominal_power_state) as asst:
            sha_before = asst.block0_sha256
            history_before = len(asst.session.history)

            report = asst.run_folded_subtask(
                "Inspect notes.txt and extract the exact cache hit rate",
                max_summary_tokens=200,
                max_turns=3,
            )

            assert report.block0_sha256 == sha_before
            assert report.block0_intact is True
            assert report.active_branches_after == 0
            assert report.parent_blocks_intact is True
            assert report.drop_stats.branch_blocks_dropped >= 1
            assert report.drop_stats.branch_bytes_reclaimed > 0
            assert report.outcome.token_count <= 200
            assert len(_deterministic_tokenize(report.outcome.folded_text)) <= 200
            assert "[FOLDED_SUBTASK" in report.outcome.folded_text
            assert "notes.txt" in report.outcome.cited_sources

            # Exactly ONE bounded folded summary appended to the parent tail!
            assert len(asst.session.history) == history_before + 1
            assert asst.session.history[-1]["content"] == report.outcome.folded_text
            assert asst.session.verify_prefix_invariant() is True


# =============================================================================
# 8. KVPrecisionGuard (`kivi_q4 -> q8` when batch_size > 1 on reasoning)
# =============================================================================


class TestKVPrecisionGuardPolicy:
    def test_kv_precision_guard_upgrades_kivi_q4_to_q8_on_batched_reasoning(
        self, tmp_path: Path
    ) -> None:
        policy = DefaultKVPolicyProvider(requested_mode="kivi_q4", architecture="dense")

        # Single-user long-context keeps kivi_q4 cleanly
        d_single = policy.select_kv_policy(
            context_tokens=16384,
            batch_size=1,
            is_reasoning=True,
            power_state=_nominal_power_state(),
        )
        assert d_single.effective_mode == "kivi_q4"
        assert d_single.effective_kv_bits == 4
        assert d_single.clamped is False

        # Batched reasoning (B > 1) MUST upgrade kivi_q4 -> q8!
        d_batched = policy.select_kv_policy(
            context_tokens=4096,
            batch_size=4,
            is_reasoning=True,
            power_state=_nominal_power_state(),
        )
        assert d_batched.requested_mode == "kivi_q4"
        assert d_batched.effective_mode == "q8"
        assert d_batched.effective_kv_bits == 8
        assert d_batched.clamped is True
        assert d_batched.warning is not None and "Q8 KV" in d_batched.warning

        # Verify end-to-end inside UnifiedAssistant.chat_turn()
        engine = ScriptedModelProvider(
            "kv-test",
            lambda _m, _t, _i: CompletionResponse(content="Reasoned output.", model="kv-test"),
        )
        cfg = AssistantStackConfig(
            model="kv-test",
            kv_cache_mode="kivi_q4",
            memory_backend="none",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(cfg, engine=engine, power_state_fn=_nominal_power_state) as asst:
            turn_res = asst.chat_turn(
                "Prove convergence",
                batch_size=4,
                is_reasoning=True,
            )
            assert turn_res.kv_policy.effective_mode == "q8"
            assert turn_res.kv_policy.clamped is True
            assert engine.calls[0]["kwargs"]["kv_mode"] == "q8"

        # Hippocampal & TurboQuant Fixed options preserved on single-user turns
        p_hippo = DefaultKVPolicyProvider(requested_mode="hippocampal_25")
        assert p_hippo.select_kv_policy(
            context_tokens=8192, batch_size=1, is_reasoning=False, power_state=_nominal_power_state()
        ).effective_mode == "hippocampal_25"

        # Custom BYO KVPolicyProvider swap
        class AlwaysFP16Policy:
            def select_kv_policy(
                self,
                *,
                context_tokens: int,
                batch_size: int,
                is_reasoning: bool,
                power_state: Any | None = None,
            ) -> KVPolicyDecision:
                return KVPolicyDecision(
                    requested_mode="fp16",
                    effective_mode="fp16",
                    effective_kv_bits=None,
                    clamped=False,
                    reason="byo_always_fp16",
                )

        with UnifiedAssistant(
            cfg,
            engine=engine,
            kv_policy=AlwaysFP16Policy(),
            power_state_fn=_nominal_power_state,
        ) as asst_byo:
            assert asst_byo.describe_stack()["components"]["kv_policy"]["origin"] == "byo_instance"
            r_fp16 = asst_byo.chat_turn("Check fp16")
            assert r_fp16.kv_policy.effective_mode == "fp16"


# =============================================================================
# 9. Config JSON/YAML Round-Trip + CLI (`stack-info` & `assistant --dry-run`)
# =============================================================================


class TestConfigSerializationAndCLI:
    def test_assistant_stack_config_json_and_yaml_roundtrip(self, tmp_path: Path) -> None:
        orig = AssistantStackConfig(
            model="Qwen/Qwen3.5-2B",
            strong_model="google/gemma-4-26B-A4B-it",
            engine_backend="auto",
            adapter_path="/tmp/demo_adapter",
            adapter_fuse_mode="bf16_fold_quant",
            kv_cache_mode="kivi_q4",
            memory_backend="builtin",
            workspace_root=str(tmp_path),
            mcp_servers=[{"name": "docs", "command": ["python3", "-m", "demo_mcp"]}],
            max_turns=9,
            hardware_profile="m5_pro_48gb",
        )
        assert orig.enable_cascade is True  # auto-enabled when strong_model is set!

        json_path = orig.to_file(tmp_path / "stack.json")
        loaded_json = AssistantStackConfig.from_file(json_path)
        assert loaded_json == orig

        yaml_path = orig.to_file(tmp_path / "stack.yaml")
        loaded_yaml = AssistantStackConfig.from_file(yaml_path)
        assert loaded_yaml == orig

    def test_cli_stack_info_json_and_assistant_dry_run_pure_cpu(self, tmp_path: Path) -> None:
        runner = CliRunner()

        # 1. `sg-infer stack-info --json` with <=2B model + strong cascade + batched reasoning
        res_info = runner.invoke(
            cli_mod.app,
            [
                "stack-info",
                "--model",
                "Qwen/Qwen3.5-2B",
                "--strong-model",
                "gemma4-26b",
                "--memory",
                "builtin",
                "--kv-cache",
                "kivi_q4",
                "--workspace",
                str(tmp_path),
                "--batch-size",
                "4",
                "--reasoning",
                "--json",
            ],
        )
        assert res_info.exit_code == 0, res_info.output
        payload = json.loads(res_info.output)
        assert payload["model"] == "Qwen/Qwen3.5-2B"
        assert payload["strong_model"] == "gemma4-26b"
        assert payload["guardrails"]["recommended_quant_bits"] == 6
        assert payload["guardrails"]["recommended_quant_preset"] == "q6_g64"
        assert payload["components"]["kv_policy"]["preview"]["effective_mode"] == "q8"
        assert payload["components"]["kv_policy"]["preview"]["clamped"] is True
        assert payload["hardware"]["coresident_fit"]["fits_48gb"] is True
        assert len(payload["guardrails"]["block0_sha256"]) == 64

        # 2. `sg-infer assistant --config ... --dry-run --json` (zero GPU weights loaded!)
        cfg_file = AssistantStackConfig(
            model="Qwen/Qwen3-4B-Instruct-2507",
            memory_backend="builtin",
            kv_cache_mode="kivi_q4",
            workspace_root=str(tmp_path),
        ).to_file(tmp_path / "assistant_cfg.json")

        res_dry = runner.invoke(
            cli_mod.app,
            [
                "assistant",
                "--config",
                str(cfg_file),
                "--prompt",
                "Inspect workspace",
                "--dry-run",
                "--json",
            ],
        )
        assert res_dry.exit_code == 0, res_dry.output
        dry_data = json.loads(res_dry.output)
        assert dry_data["dry_run"] is True
        assert len(dry_data["block0_sha256"]) == 64
        assert dry_data["stack"]["guardrails"]["block0_intact"] is True
        assert dry_data["stack"]["components"]["engine"]["backend"] == "sg_metal"

        # 3. Verify human-readable modes work cleanly too
        res_human = runner.invoke(
            cli_mod.app,
            ["assistant", "--model", "Qwen/Qwen3-4B-Instruct-2507", "--memory", "none", "--workspace", str(tmp_path), "--dry-run"],
        )
        assert res_human.exit_code == 0, res_human.output
        assert "Dry-run OK" in res_human.output
        assert "Block-0 SHA-256" in res_human.output


# =============================================================================
# 10. Real `RuntimeMemoryBridge` Integration (AMX numpy, mlx_imported=False,
#     Zero-Leak Deletion, Jaccard <=5 L3 Playbooks, Auto-Supersede, ReFold,
#     Flagship B Heavy Pressure Rule, and EXP-CM-12 Cascade Advisor)
# =============================================================================


class TestRuntimeMemoryBridgeIntegration:
    def test_runtime_memory_bridge_subprocess_zero_mlx_import_and_amx_numpy(self) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")
        from sg_infer.runtime.unified_assistant import DEFAULT_SG_CONTEXT_ROOT

        code = (
            "import json, sys; "
            f"sys.path.insert(0, {str(DEFAULT_SG_CONTEXT_ROOT)!r}); "
            "from sg_context.runtime_bridge import RuntimeMemoryBridge; "
            "b = RuntimeMemoryBridge(':memory:', quant_mode='sq8'); "
            "st = b.stats(); "
            "out = {'mlx_imported': ('mlx' in sys.modules), 'backend': st['embedder_backend'], "
            "'model_id': st['embedder_model_id']}; "
            "b.close(); "
            "print(json.dumps(out))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["mlx_imported"] is False
        assert data["backend"] in ("numpy", "hashing_fallback")
        assert data["backend"] not in ("mlx", "mlx_cpu", "ane", "coreml")

    def test_sg_context_forget_retract_l3_playbook_and_auto_supersede(self, tmp_path: Path) -> None:
        if not SGContextMemoryProvider.is_available():
            pytest.skip("sg_context not available on disk")

        sg_mem = SGContextMemoryProvider(db_path=tmp_path / "rt_bridge.sqlite")
        try:
            st = sg_mem.stats()
            assert st["backend"] == "sg_context"
            assert st["bridge"] == "RuntimeMemoryBridge"
            assert st["quant_mode"] == "sq8"
            assert st["mlx_imported"] is False
            assert st["embedder_backend"] in ("numpy", "hashing_fallback")

            # 1. Write facts + L0 pinned, then test instant zero-leak `retract_fact` & `forget_entity`
            sg_mem.set_l0_pinned("secret_client", "Project Zephyr internal codename")
            d1 = sg_mem.write_fact(
                "zephyr.region",
                "eu-central-1",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="infra.yaml:10",
            )
            assert d1.allowed is True
            d2 = sg_mem.write_fact(
                "db.port",
                "5432",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="db.toml:4",
            )
            assert d2.allowed is True
            d3 = sg_mem.write_fact(
                "redis.port",
                "6379",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="redis.toml:2",
            )
            assert d3.allowed is True
            redis_fact_id = sg_mem.last_fact_id
            assert redis_fact_id is not None

            # Retract single fact by exact fact_id -> vanishes immediately!
            assert sg_mem.retract_fact(redis_fact_id) is True
            assert sg_mem.retract_fact(redis_fact_id) is False
            assert not any(h.value == "6379" for h in sg_mem.recall("redis port", top_k=6))

            # Forget entity ("zephyr") -> zero-leak purge across L0 + L2!
            forget_counts = sg_mem.forget_entity("zephyr")
            assert forget_counts["l0_removed"] >= 1
            assert forget_counts["l2_retracted"] >= 1
            assert not any("zephyr" in h.content.lower() for h in sg_mem.recall("zephyr region", top_k=6))

            # 2. Jaccard >= 0.55 deduped L3 procedural playbook capped at <= 5 bullets/archetype!
            sg_mem.add_procedure(
                title="Tool Calling Recovery",
                trigger="Malformed tool JSON arguments",
                error_signature="tool_json_error",
                steps=[
                    "Validate JSON payload syntax strictly before writing files to disk",
                    "Validate JSON payload syntax strictly before writing files on disk",  # Jaccard near-dup!
                    "Inspect exact tool schema required fields before emitting tool_call",
                    "Retry once with minimal normalized arguments after tool error",
                    "Verify file contents using read_file after applying edits",
                    "Keep Block 0 system prompt immutable across all tool turns",
                    "Extra seventh bullet that must be truncated by <=5 cap",
                    "Extra eighth bullet that must be truncated by <=5 cap",
                ],
                verified=True,
            )
            playbook = sg_mem.render_procedural_playbook("tool_json_error", max_bullets=5)
            bullet_lines = [ln for ln in playbook.splitlines() if ln.strip().startswith("* ")]
            assert 1 <= len(bullet_lines) <= 5
            # Near-duplicate JSON validation bullet must appear ONLY once!
            json_bullets = [b for b in bullet_lines if "validate json payload syntax" in b.lower()]
            assert len(json_bullets) == 1

            # 3. `resolve_live_evidence(auto_supersede=True)` overrides & permanently supersedes SQLite L2!
            recalled_before = sg_mem.recall("db port", top_k=4)
            assert any(h.value == "5432" for h in recalled_before)

            live_block = ProvenanceBlock(
                content="db.port = 6432",
                trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
                source="live:read_file(db.toml)",
                fact_key="db.port",
                value="6432",
                timestamp=9999999999.0,
                evidence_ref="db.toml:4",
            )
            resolved, conflicts = sg_mem.resolve_live_evidence(
                [live_block],
                recalled_before,
                auto_supersede=True,
            )
            assert len(conflicts) == 1
            assert conflicts[0].winning_value == "6432"
            assert conflicts[0].superseded_value == "5432"
            assert conflicts[0].stale_superseded is True
            assert any(b.value == "6432" for b in resolved)
            assert not any(b.value == "5432" for b in resolved)

            # Subsequent recall MUST return fresh 6432 and NEVER resurface stale 5432!
            recalled_after = sg_mem.recall("db port", top_k=6)
            assert any(h.value == "6432" for h in recalled_after)
            assert not any(h.value == "5432" for h in recalled_after)

            # 4. Flagship B (17.65 GiB) Heavy app load `B=4 -> B=1` + `turboquant_fixed` pressure rule!
            b_heavy_48 = sg_mem.recommend_turn_budget(
                context_tokens=32768,
                batch_size=4,
                concurrent_apps_gib=16.0,
                hardware_profile="m5_pro_48gb",
                model_weights_gib=17.65,
            )
            assert b_heavy_48["effective_batch_size"] == 1
            assert b_heavy_48["batch_clamped"] is True
            assert b_heavy_48["runtime_kv_mode"] == "turboquant_fixed"

            b_light_48 = sg_mem.recommend_turn_budget(
                context_tokens=32768,
                batch_size=4,
                concurrent_apps_gib=4.0,
                hardware_profile="m5_pro_48gb",
                model_weights_gib=17.65,
            )
            assert b_light_48["effective_batch_size"] == 4
            assert b_light_48["batch_clamped"] is False
            assert b_light_48["runtime_kv_mode"] == "q8"
            assert b_light_48["kv_floor_enforced"] == "q8"

            b_heavy_64 = sg_mem.recommend_turn_budget(
                context_tokens=32768,
                batch_size=4,
                concurrent_apps_gib=16.0,
                hardware_profile="m5_pro_64gb",
                model_weights_gib=17.65,
            )
            assert b_heavy_64["effective_batch_size"] == 4
            assert b_heavy_64["runtime_kv_mode"] == "q8"

            # 5. `should_escalate_turn` EXP-CM-12 rules
            esc_conf, r_conf = sg_mem.should_escalate_turn(
                "What is the port?", fast_answer="Probably 5432", epistemic_confidence=0.40
            )
            assert esc_conf is True and "epistemic_low_confidence" in r_conf

            # Clean missing-info abstention suppresses low-confidence escalation
            esc_abs, _ = sg_mem.should_escalate_turn(
                "What is the port?", fast_answer="NOT_IN_DOCUMENT", epistemic_confidence=0.30
            )
            assert esc_abs is False

            esc_tr, r_tr = sg_mem.should_escalate_turn("Check config", trust_conflicts=1)
            assert esc_tr is True and "trust_gap_conflict" in r_tr

            esc_fold, r_fold = sg_mem.should_escalate_turn(
                "Synthesize findings across all documents", folded_subtasks=1
            )
            assert esc_fold is True and "folded_multi_doc_synthesis" in r_fold
        finally:
            sg_mem.close()

    def test_builtin_memory_parity_forget_retract_playbook_and_supersede(self, tmp_path: Path) -> None:
        mem = BuiltInMemoryProvider(tmp_path / "builtin_parity")
        try:
            mem.set_l0_profile("- User tracks Project Nimbus")
            assert mem.write_fact(
                "nimbus.host",
                "10.0.0.1",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="hosts:1",
            ).allowed
            assert mem.write_fact(
                "service.port",
                "8000",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="svc:1",
            ).allowed

            assert mem.forget_entity("nimbus")["l2_retracted"] >= 1
            assert not any("nimbus" in b.content.lower() for b in mem.recall("nimbus host"))

            live = [
                ProvenanceBlock(
                    content="service.port = 9000",
                    trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
                    source="live:svc",
                    fact_key="service.port",
                    value="9000",
                    timestamp=9999999999.0,
                    evidence_ref="svc:1",
                )
            ]
            resolved, conflicts = mem.resolve_live_evidence(live, mem.recall("service.port"), auto_supersede=True)
            assert len(conflicts) == 1 and conflicts[0].winning_value == "9000"
            assert any(b.value == "9000" for b in resolved)
            assert any(b.value == "9000" for b in mem.recall("service.port"))
            assert not any(b.value == "8000" for b in mem.recall("service.port"))
            assert mem.retract_fact("service.port") is True
            assert not any(b.value == "9000" for b in mem.recall("service.port"))

            mem.add_procedure(
                title="Pytest Fix",
                trigger="AssertionError",
                error_signature="AssertionError",
                steps=[
                    "Run pytest with -q on the targeted test file first",
                    "Run pytest with -q on targeted test file first",  # Jaccard dup
                    "Inspect exact failing assertion diff",
                    "Check fixture setup paths",
                    "Re-run full module suite after patch",
                    "Verify zero ruff lint warnings",
                    "Seventh bullet capped out",
                ],
            )
            pb = mem.render_procedural_playbook("AssertionError", max_bullets=5)
            bullets = [ln for ln in pb.splitlines() if ln.strip().startswith("* ")]
            assert len(bullets) <= 5
            assert sum("pytest" in b.lower() for b in bullets) == 1
        finally:
            mem.close()

    def test_reversible_fold_and_unfold_subtask_and_cascade_memory_advisor(
        self, tmp_path: Path
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "spec.txt").write_text("Throughput target is 120 tok/s.\n", encoding="utf-8")

        def _fast_handler(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None,
            call_idx: int,
        ) -> CompletionResponse:
            last = str(messages[-1].get("content", ""))
            if "spec.txt" in last and call_idx == 0:
                return CompletionResponse(
                    content='<tool_call>{"name": "read_file", "arguments": {"path": "spec.txt"}}</tool_call>',
                    model="qwen3-4b",
                    completion_tokens=16,
                )
            return CompletionResponse(
                content="Fast draft: target is 120 tok/s.",
                model="qwen3-4b",
                completion_tokens=10,
            )

        strong = ScriptedModelProvider(
            "gemma4-26b",
            lambda _m, _t, _i: CompletionResponse(
                content="Strong reconciled answer: live value 9090 overrides stale 8080.",
                model="gemma4-26b",
                completion_tokens=12,
            ),
        )
        fast = ScriptedModelProvider("qwen3-4b", _fast_handler)
        mem_backend = "sg_context" if SGContextMemoryProvider.is_available() else "builtin"
        cfg = AssistantStackConfig(
            model="qwen3-4b",
            strong_model="gemma4-26b",
            memory_backend=mem_backend,
            workspace_root=str(ws),
            cascade_enforce_rate_cap=False,
        )
        with UnifiedAssistant(
            cfg,
            engine=fast,
            strong_engine=strong,
            power_state_fn=_nominal_power_state,
        ) as asst:
            sha_init = asst.block0_sha256

            # 1. Reversible fold + unfold subtask via RuntimeMemoryBridge ReFold (or local fallback)
            fold_rep = asst.run_folded_subtask("Inspect spec.txt for throughput target", max_turns=3)
            assert fold_rep.fold_handle.startswith("fold://")
            assert fold_rep.block0_sha256 == sha_init
            assert fold_rep.block0_intact is True

            unfolded = asst.unfold_subtask(fold_rep.fold_handle)
            assert unfolded["fold_handle"] == fold_rep.fold_handle
            assert unfolded["branch_id"] == fold_rep.branch_id
            assert unfolded["turn_count"] >= 2
            assert any("read_file" in json.dumps(t) for t in unfolded["turns"])
            if mem_backend == "sg_context":
                assert unfolded["source"] == "sg_context_refold"

            # Selective tool filter on unfold
            read_only_turns = asst.unfold_subtask(fold_rep.fold_handle, tool_names=["read_file"])
            assert read_only_turns["turn_count"] >= 1
            assert asst.block0_sha256 == sha_init  # Unfolding never mutates Block 0!

            # 2. Seed stale L2 fact, then supply conflicting live_evidence -> triggers
            #    auto-supersede AND `should_escalate_turn` (`trust_gap_conflict`) inside ATTCCascadeProvider!
            assert asst.remember(
                "gateway.port",
                "8080",
                evidence_source=EvidenceSource.VERIFIED_TOOL_OUTPUT,
                evidence_ref="old_cfg:1",
            ).allowed
            live_blk = ProvenanceBlock(
                content="gateway.port = 9090",
                trust_tier=TrustTier.LIVE_TOOL_OUTPUT,
                source="live:read_file",
                fact_key="gateway.port",
                value="9090",
                timestamp=9999999999.0,
                evidence_ref="new_cfg:1",
            )
            turn_res = asst.chat_turn(
                "What is the gateway port?",
                live_evidence=[live_blk],
            )
            assert turn_res.escalated is True
            assert turn_res.model_used == "gemma4-26b"
            assert any("memory_bridge:" in r and "trust_gap_conflict" in r for r in turn_res.cascade_decision.reasons)
            assert turn_res.block0_sha256 == sha_init
            assert turn_res.block0_intact is True

        # Also test pure local fallback unfold when memory_backend="none"
        cfg_none = AssistantStackConfig(
            model="qwen3-4b",
            memory_backend="none",
            workspace_root=str(ws),
        )
        with UnifiedAssistant(
            cfg_none,
            engine=ScriptedModelProvider(
                "qwen3-4b", lambda _m, _t, _i: CompletionResponse(content="Fallback finding.", model="qwen3-4b")
            ),
            power_state_fn=_nominal_power_state,
        ) as asst_fb:
            rep_fb = asst_fb.run_folded_subtask(
                "Fallback fold test", findings_override=["Line A", "Line B"]
            )
            unf_fb = asst_fb.unfold_subtask(rep_fb.fold_handle, turn_indices=[1])
            assert unf_fb["source"] == "local_fallback"
            assert unf_fb["turn_count"] == 1
            assert unf_fb["turns"][0]["content"] == "Line B"


# =============================================================================
# 11. Pluggable `PrefillRefinerProvider` (`QAT-PC-Refine v2.1`) &
#     `KnowledgeSidecarProvider` (`B21` Offline Wiki SSD)
# =============================================================================


def _create_tiny_qat_pc_refine_safetensors(
    root: Path,
    *,
    hidden_size: int = 16,
    pc_rank: int = 8,
    ver_out_bias: float = 0.0,
    tau_e_ver: float = 0.430783,
    gamma_val: float = 0.1,
) -> Path:
    """Create tiny valid QAT-PC-Refine v2.1 safetensors + config JSON for pure-CPU tests."""
    eh = 16
    eh2 = 8
    rng = np.random.default_rng(7)
    tensors = {
        "norm_low.weight": np.ones((hidden_size,), dtype=np.float32),
        "norm_mid.weight": np.ones((hidden_size,), dtype=np.float32),
        "norm_high.weight": np.ones((hidden_size,), dtype=np.float32),
        "norm_top.weight": np.ones((hidden_size,), dtype=np.float32),
        "down_mid.weight": rng.normal(0.0, 0.05, size=(pc_rank, hidden_size)).astype(np.float32),
        "down_mid.bias": np.zeros((pc_rank,), dtype=np.float32),
        "down_high.weight": rng.normal(0.0, 0.05, size=(pc_rank, hidden_size)).astype(np.float32),
        "down_high.bias": np.zeros((pc_rank,), dtype=np.float32),
        "down_top.weight": rng.normal(0.0, 0.05, size=(pc_rank, hidden_size)).astype(np.float32),
        "down_top.bias": np.zeros((pc_rank,), dtype=np.float32),
        "up_mid_to_high.weight": rng.normal(0.0, 0.05, size=(hidden_size, pc_rank)).astype(np.float32),
        "up_mid_to_high.bias": np.zeros((hidden_size,), dtype=np.float32),
        "up_high_to_top.weight": rng.normal(0.0, 0.05, size=(hidden_size, pc_rank)).astype(np.float32),
        "up_high_to_top.bias": np.zeros((hidden_size,), dtype=np.float32),
        "up_mid_to_low.weight": rng.normal(0.0, 0.05, size=(hidden_size, pc_rank)).astype(np.float32),
        "up_mid_to_low.bias": np.zeros((hidden_size,), dtype=np.float32),
        "g_high_to_mid.weight": rng.normal(0.0, 0.05, size=(pc_rank, pc_rank)).astype(np.float32),
        "g_high_to_mid.bias": np.zeros((pc_rank,), dtype=np.float32),
        "g_top_to_high.weight": rng.normal(0.0, 0.05, size=(pc_rank, pc_rank)).astype(np.float32),
        "g_top_to_high.bias": np.zeros((pc_rank,), dtype=np.float32),
        "ver_fc1.weight": np.zeros((eh, 3 * pc_rank), dtype=np.float32),
        "ver_fc1.bias": np.zeros((eh,), dtype=np.float32),
        "ver_fc2.weight": np.zeros((eh2, eh), dtype=np.float32),
        "ver_fc2.bias": np.zeros((eh2,), dtype=np.float32),
        "ver_out.weight": np.zeros((1, eh2), dtype=np.float32),
        "ver_out.bias": np.array([ver_out_bias], dtype=np.float32),
        "raw_precisions": np.zeros((3,), dtype=np.float32),
        "raw_step_size": np.array(-2.0, dtype=np.float32),
        "gamma": np.full((hidden_size,), gamma_val, dtype=np.float32),
    }
    w_path = root / "qat_pc_refine_v21_qwen3_4b.safetensors"
    c_path = root / "qat_pc_refine_v21_config.json"
    save_safetensors_np(tensors, str(w_path))
    c_path.write_text(
        json.dumps(
            {
                "hidden_size": hidden_size,
                "num_layers": 36,
                "pc_rank": pc_rank,
                "energy_hidden": eh,
                "relax_steps": 2,
                "enable_confidence_gate": True,
                "tau_e_ver": tau_e_ver,
                "prefill_boundary_only": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return w_path


class TestPrefillRefinerAndWikiSidecarProviders:
    def test_qat_pc_refine_provider_lazy_ever_gate_zero_decode_overhead_and_byo(
        self, tmp_path: Path
    ) -> None:
        # 1. Confident prompt (ver_out_bias=-3.0 -> E_ver=softplus(-3.0)=0.0486 <= tau=0.43) -> skipped bit-exact!
        low_dir = tmp_path / "low_e"
        low_dir.mkdir()
        w_low = _create_tiny_qat_pc_refine_safetensors(
            low_dir, ver_out_bias=-3.0, tau_e_ver=0.430783, gamma_val=0.25
        )
        ref_low = QATPCRefineProvider(weights_path=w_low)
        assert isinstance(ref_low, PrefillRefinerProvider)
        assert ref_low.is_loaded is False  # Lazy, zero-GPU-at-init!

        # Decode step (seq_len == 1) bypasses immediately WITHOUT even loading weights!
        h_decode = np.ones((1, 1, 16), dtype=np.float32)
        dec_res = ref_low.refine_prefill(h_decode)
        assert dec_res.decode_bypassed is True
        assert dec_res.triggered is False
        assert ref_low.is_loaded is False
        assert ref_low.stats()["decode_overhead_pct"] == 0.0
        assert ref_low.stats()["decode_bypass_calls"] == 1

        # Prefill step with low E_ver -> lazy loads, evaluates E_ver, skips relaxation bit-exact!
        h_prefill = np.ones((1, 5, 16), dtype=np.float32)
        pre_low = ref_low.refine_prefill(h_prefill)
        assert ref_low.is_loaded is True
        assert pre_low.triggered is False
        assert pre_low.e_ver and pre_low.e_ver[0] < 0.430783
        np.testing.assert_array_equal(pre_low.refined_hidden, h_prefill)

        # 2. Uncertain prompt (ver_out_bias=+2.0 -> E_ver=softplus(2.0)=2.1269 > tau=0.43) -> triggers relaxation!
        hi_dir = tmp_path / "high_e"
        hi_dir.mkdir()
        w_hi = _create_tiny_qat_pc_refine_safetensors(
            hi_dir, ver_out_bias=2.0, tau_e_ver=0.430783, gamma_val=0.25
        )
        ref_hi = QATPCRefineProvider(weights_path=w_hi)
        pre_hi = ref_hi.refine_prefill(h_prefill)
        assert pre_hi.triggered is True
        assert pre_hi.e_ver and pre_hi.e_ver[0] > 0.430783
        assert pre_hi.relax_steps == 2
        # Boundary token (index -1) refined while non-boundary prefix tokens remain bit-exact!
        np.testing.assert_array_equal(pre_hi.refined_hidden[:, :-1, :], h_prefill[:, :-1, :])
        assert not np.allclose(pre_hi.refined_hidden[:, -1:, :], h_prefill[:, -1:, :])

        # 3. BYO custom PrefillRefinerProvider via ComponentRegistry.register_prefill_refiner & DI
        class CustomBYORefiner:
            def __init__(self) -> None:
                self.calls = 0

            @property
            def refiner_name(self) -> str:
                return "custom_byo_refiner"

            @property
            def is_loaded(self) -> bool:
                return True

            def refine_prefill(
                self,
                h_mid: Any,
                h_low: Any | None = None,
                *,
                relax_steps: int | None = None,
                boundary_indices: Sequence[int] | None = None,
            ) -> PrefillRefineResult:
                del h_low, boundary_indices
                self.calls += 1
                return PrefillRefineResult(
                    refined_hidden=h_mid,
                    triggered=True,
                    e_ver=(0.91,),
                    tau_e_ver=0.5,
                    relax_steps=relax_steps or 1,
                )

            def stats(self) -> dict[str, Any]:
                return {"backend": "custom_byo_refiner", "calls": self.calls}

            def close(self) -> None:
                return None

        reg = ComponentRegistry()
        byo_ref = CustomBYORefiner()
        reg.register_prefill_refiner("my_refiner", lambda: byo_ref)
        assert "my_refiner" in reg.list_components()["prefill_refiner"]

        cfg = AssistantStackConfig(
            model="test-m",
            memory_backend="none",
            prefill_refiner_backend="my_refiner",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(
            cfg,
            engine=ScriptedModelProvider("test-m", lambda _m, _t, _i: CompletionResponse(content="ok", model="test-m")),
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst:
            assert asst.prefill_refiner is byo_ref
            desc = asst.describe_stack()
            assert desc["bridges"]["prefill_refiner"]["enabled"] is True
            assert desc["bridges"]["prefill_refiner"]["origin"] == "byo_registry"
            out = asst.prefill_refiner.refine_prefill(h_prefill)
            assert out.triggered is True and byo_ref.calls == 1

    def test_wiki_ssd_sidecar_provider_and_search_wiki_offline_preserves_block0(
        self, tmp_path: Path
    ) -> None:
        # 1. Built-in WikiSSDSidecarProvider lazy connect + mock SidecarWikiRetriever factory
        connected_calls: list[str] = []

        class _FakeSidecarRetriever:
            def retrieve(self, query: str, *, top_k: int = 5, tau_abstain: float | None = None) -> dict[str, Any]:
                del top_k
                connected_calls.append(query)
                if "unknown_fictional" in query.lower():
                    return {
                        "query": query,
                        "status": "NO_VERIFIED_SOURCE",
                        "has_evidence": False,
                        "s_max": 0.21,
                        "tau_abstain": tau_abstain or 0.60,
                        "hits": [],
                        "latency_ms": 4.1,
                    }
                return {
                    "query": query,
                    "status": "VERIFIED_SOURCE",
                    "has_evidence": True,
                    "s_max": 0.89,
                    "tau_abstain": tau_abstain or 0.60,
                    "hits": [
                        {
                            "doc_id": 101,
                            "title": "Marie Curie",
                            "text": "Marie Curie won the Nobel Prize in Physics (1903) and Chemistry (1911).",
                            "support_score": 0.89,
                            "source": "wikipedia_en",
                        }
                    ],
                    "latency_ms": 6.4,
                }

            def get_rss_mb(self) -> float:
                return 141.8

            def close(self) -> None:
                return None

        wiki_provider = WikiSSDSidecarProvider(
            index_dir=tmp_path / "wiki_bundle",
            retriever_factory=lambda **_kw: _FakeSidecarRetriever(),
        )
        assert isinstance(wiki_provider, KnowledgeSidecarProvider)
        assert wiki_provider.is_connected is False  # Zero subprocess at init!
        assert wiki_provider.stats()["mlx_imported"] is False

        # 2. Wire into UnifiedAssistant -> exposes read-only `search_wiki_offline(query, top_k=5)`
        #    and keeps `block0_sha256` 100% byte-identical across turns!
        def _wiki_engine_handler(
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] | None,
            call_idx: int,
        ) -> CompletionResponse:
            del tools
            if call_idx == 0:
                return CompletionResponse(
                    content=(
                        '<tool_call>{"name": "search_wiki_offline", '
                        '"arguments": {"query": "Marie Curie Nobel Prizes", "top_k": 3}}</tool_call>'
                    ),
                    model="wiki-model",
                )
            if call_idx == 1:
                tool_text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
                assert "[P3: OFFLINE_WIKI_SSD | Marie Curie" in tool_text
                return CompletionResponse(
                    content="Marie Curie won Nobel Prizes in Physics (1903) and Chemistry (1911).",
                    model="wiki-model",
                )
            if call_idx == 2:
                return CompletionResponse(
                    content=(
                        '<tool_call>{"name": "search_wiki_offline", '
                        '"arguments": {"query": "unknown_fictional person", "top_k": 3}}</tool_call>'
                    ),
                    model="wiki-model",
                )
            return CompletionResponse(content="ABSTAIN", model="wiki-model")

        engine = ScriptedModelProvider("wiki-model", _wiki_engine_handler)
        cfg = AssistantStackConfig(
            model="wiki-model",
            memory_backend="none",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(
            cfg,
            engine=engine,
            knowledge_sidecar=wiki_provider,
            power_state_fn=_nominal_power_state,
        ) as asst:
            spec = asst.tool_registry.get("search_wiki_offline")
            assert spec is not None and spec.read_only is True
            assert wiki_provider.is_connected is False  # Still lazy before first search!

            sha_before = asst.block0_sha256

            r1 = asst.chat_turn("Which Nobel Prizes did Marie Curie win?")
            assert wiki_provider.is_connected is True
            assert "1903" in r1.answer and "1911" in r1.answer
            assert r1.tool_calls[0]["name"] == "search_wiki_offline"
            assert r1.block0_sha256 == sha_before
            assert r1.block0_intact is True

            r2 = asst.chat_turn("Who is unknown_fictional person?")
            assert r2.answer == "ABSTAIN"
            assert r2.block0_sha256 == sha_before
            assert r2.block0_intact is True

            # Verify Block 0 system prompt sent to model NEVER changed and citations live strictly at tail!
            sys_call0 = engine.calls[0]["messages"][0]["content"]
            sys_call1 = engine.calls[1]["messages"][0]["content"]
            sys_call3 = engine.calls[3]["messages"][0]["content"]
            assert sys_call0 == sys_call1 == sys_call3
            assert "Marie Curie" not in sys_call1
            assert any(
                m.get("role") == "tool" and "Marie Curie" in str(m.get("content", ""))
                for m in engine.calls[1]["messages"]
            )

            desc = asst.describe_stack()
            assert desc["bridges"]["wiki_ssd_sidecar"]["enabled"] is True
            assert desc["bridges"]["wiki_ssd_sidecar"]["tool_registered"] is True
            assert desc["bridges"]["wiki_ssd_sidecar"]["mlx_imported"] is False
            assert desc["bridges"]["wiki_ssd_sidecar"]["stats"]["sidecar_rss_mb"] == pytest.approx(141.8)

        # 3. BYO custom KnowledgeSidecarProvider via ComponentRegistry.register_knowledge_sidecar
        class CustomBYOKnowledgeSidecar:
            @property
            def sidecar_name(self) -> str:
                return "custom_kb"

            @property
            def is_connected(self) -> bool:
                return True

            def search(
                self,
                query: str,
                *,
                top_k: int = 5,
                tau_abstain: float | None = None,
            ) -> KnowledgeLookupResult:
                del top_k
                return KnowledgeLookupResult(
                    query=query,
                    status="VERIFIED_SOURCE",
                    has_evidence=True,
                    s_max=0.95,
                    tau_abstain=tau_abstain or 0.60,
                    hits=(KnowledgeHit(title="Local KB", text="Grounded local fact.", support_score=0.95),),
                )

            def stats(self) -> dict[str, Any]:
                return {"backend": "custom_kb", "mlx_imported": False}

            def close(self) -> None:
                return None

        reg = ComponentRegistry()
        reg.register_knowledge_sidecar("my_kb", lambda: CustomBYOKnowledgeSidecar())
        assert "my_kb" in reg.list_components()["knowledge_sidecar"]
        cfg_kb = AssistantStackConfig(
            model="kb-model",
            memory_backend="none",
            wiki_sidecar_backend="my_kb",
            workspace_root=str(tmp_path),
        )
        with UnifiedAssistant(
            cfg_kb,
            engine=ScriptedModelProvider("kb-model", lambda _m, _t, _i: CompletionResponse(content="ok", model="kb-model")),
            registry=reg,
            power_state_fn=_nominal_power_state,
        ) as asst_kb:
            kb_res = asst_kb.search_wiki_offline("anything")
            assert kb_res.has_evidence is True
            assert "[P3: OFFLINE_WIKI_SSD | Local KB" in kb_res.format_p3_context()
            assert asst_kb.describe_stack()["bridges"]["wiki_ssd_sidecar"]["origin"] == "byo_registry"


# =============================================================================
# 12. Champion-Ready Deployment Profiles (`from_profile`) + CLI `--profile`
# =============================================================================


class TestChampionDeploymentProfilesAndCLI:
    def test_from_profile_all_profiles_discovery_and_overrides(self, tmp_path: Path) -> None:
        # Prepare fake folded_models_root with ONE ready checkpoint and ONE unfinished dir (no safetensors!)
        folded = tmp_path / "folded_models"
        ready_fast = folded / "qwen3-4b-unified-v4-4skill-q4"
        ready_fast.mkdir(parents=True)
        (ready_fast / "config.json").write_text(json.dumps({"model_type": "qwen3", "head_dim": 128}), encoding="utf-8")
        (ready_fast / "model.safetensors").write_bytes(b"\x00" * 16)

        unfinished_strong = folded / "gemma4-26b-unified-v4-q4"
        unfinished_strong.mkdir(parents=True)
        (unfinished_strong / "config.json").write_text("{}", encoding="utf-8")  # Missing .safetensors -> MUST skip!

        cfg_48 = AssistantStackConfig.from_profile(
            "flagship_48gb",
            folded_models_root=folded,
            workspace_root=str(tmp_path),
        )
        assert cfg_48.profile == "flagship_48gb"
        assert cfg_48.hardware_profile == "m5_pro_48gb"
        assert cfg_48.model == str(ready_fast)
        assert cfg_48.strong_model != str(unfinished_strong)  # Never picks incomplete checkpoint!
        assert cfg_48.enable_cascade is True
        assert cfg_48.memory_backend == "auto"
        assert cfg_48.kv_cache_mode == "kivi_q4"
        assert cfg_48.enable_branch_and_fold is True
        assert cfg_48.enable_dynamic_tool_router is True
        assert cfg_48.sleep_grad_checkpoint is True

        # User --model / --strong-model overrides ALWAYS win!
        cfg_ovr = AssistantStackConfig.from_profile(
            "flagship_64gb",
            folded_models_root=folded,
            model="custom/MyFastChampion-4B",
            strong_model="custom/MyFlagshipChampion-30B",
            workspace_root=str(tmp_path),
        )
        assert cfg_ovr.profile == "flagship_64gb"
        assert cfg_ovr.hardware_profile == "m5_pro_64gb"
        assert cfg_ovr.context_tokens == 65536
        assert cfg_ovr.model == "custom/MyFastChampion-4B"
        assert cfg_ovr.strong_model == "custom/MyFlagshipChampion-30B"

        cfg_single = AssistantStackConfig.from_profile(
            "single_fast", folded_models_root=folded, workspace_root=str(tmp_path)
        )
        assert cfg_single.profile == "single_fast"
        assert cfg_single.strong_model is None
        assert cfg_single.enable_cascade is False

        cfg_byo = AssistantStackConfig.from_profile("byo", workspace_root=str(tmp_path))
        assert cfg_byo.profile == "byo"
        assert cfg_byo.strong_model is None

        with pytest.raises(ValueError, match="Unknown deployment profile"):
            AssistantStackConfig.from_profile("nonexistent_profile")  # type: ignore[arg-type]

    def test_cli_stack_info_and_assistant_profile_flagship_48gb_json_pure_cpu(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        res = runner.invoke(
            cli_mod.app,
            [
                "stack-info",
                "--profile",
                "flagship_48gb",
                "--workspace",
                str(tmp_path),
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.output)
        assert payload["profile"] == "flagship_48gb"
        assert payload["hardware_profile"] == "m5_pro_48gb"
        assert payload["strong_model"] is not None
        assert payload["components"]["cascade"]["enabled"] is True
        assert payload["hardware"]["coresident_fit"]["fits_48gb"] is True
        assert "bridges" in payload
        assert payload["bridges"]["profile"] == "flagship_48gb"
        assert payload["bridges"]["b11_isdpo_bridge"]["available"] is True
        assert payload["bridges"]["b11_isdpo_bridge"]["grad_checkpoint"] is True
        assert payload["bridges"]["b11_isdpo_bridge"]["max_brier_increase"] == pytest.approx(0.02)
        if SGContextMemoryProvider.is_available():
            assert payload["bridges"]["sg_context_runtime_bridge"]["active"] is True
            assert payload["bridges"]["sg_context_runtime_bridge"]["mlx_imported"] is False
            assert payload["bridges"]["sg_context_runtime_bridge"]["quant_mode"] == "sq8"

        # CLI `assistant --profile flagship_48gb --model ... --dry-run --json` respects user --model override
        res_dry = runner.invoke(
            cli_mod.app,
            [
                "assistant",
                "--profile",
                "flagship_48gb",
                "--model",
                "Qwen/Qwen3-4B-Instruct-2507",
                "--workspace",
                str(tmp_path),
                "--dry-run",
                "--json",
            ],
        )
        assert res_dry.exit_code == 0, res_dry.output
        dry = json.loads(res_dry.output)
        assert dry["dry_run"] is True
        assert dry["stack"]["profile"] == "flagship_48gb"
        assert dry["stack"]["model"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert dry["stack"]["guardrails"]["block0_intact"] is True
