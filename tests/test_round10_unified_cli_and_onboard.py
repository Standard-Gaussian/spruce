"""Round 10 Unified Server, CLI & Turnkey Custom-Model Onboarder Tests (< 100 MB RAM).

Zero GPU contention: every test uses tiny synthetic models & tensors (`< 50 MB` total RAM)
so it is 100% safe to run alongside external `sg-eval` sessions on a 48 GB Apple M5 Pro.

Covers:
1. All Round 8 & 9 KV-cache modes (`fp16`, `rollback`, `q8`, `q4`, `kivi_q4`, `kivi_q2`,
   `turboquant_fixed`, `turboquant`, `hippocampal_25`, `hippocampal_15`) via `_make_backend_cache()`
   and live `MLXLocalBackend` generation + automatic `compressed_kv_sdpa_dispatch`.
2. `CerebellarChunkDrafter` + `L2MicroDrafter` (`<= 7.5 MiB`) loading, cascade behind Tier-0,
   bare-metal `NativeMetalEngine` Turn-1 `verify_block` integration, and `/v1/telemetry` fields.
3. `CortexNetMetalModel` auto-detection (`cortex_config.json`), FastAPI serving
   (`POST /v1/chat/completions` streaming + non-streaming), `active_engine == "cortex_net_metal"`,
   and live 0-SGD `POST /v1/epistemic/facts` injection/editing.
4. Turnkey onboarding pipeline (`detect_model_architecture`, `plan_onboarding` across all
   architectures + strict `validate_compression_stack` conflict rejections, `run_onboarding`
   dry-run & full bundle+cerebellar+10-gate SLA certification) and `sg-infer onboard` / `serve` CLI.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3
from typer.testing import CliRunner

from sg_infer import cli as cli_mod
from sg_infer.engine.bio.hippocampal_engram import HippocampalEngramKVCache
from sg_infer.engine.bio.predictive_surprise import CerebellarChunkDrafter
from sg_infer.engine.bundle.onboard import (
    CompressionConflictError,
    detect_model_architecture,
    plan_onboarding,
    run_onboarding,
)
from sg_infer.engine.cache.rollback_cache import (
    KIVIRollbackKVCache,
    QuantizedRollbackKVCache,
    RollbackKVCache,
)
from sg_infer.engine.cache.turboquant import TurboQuantFixedKVCache
from sg_infer.engine.models.cortex_net_metal import CortexConfigMetal, CortexNetMetalModel
from sg_infer.engine.speculative.l2_micro_drafter import (
    L2MicroDrafter,
    L2MicroDrafterConfig,
    save_l2_drafter,
)
from sg_infer.server import app as server_app_mod
from sg_infer.server.app import (
    MLXLocalBackend,
    _make_backend_cache,
    create_app,
)
from sg_infer.server.prefix_cache import RadixPrefixCache


def _cleanup_mlx() -> None:
    gc.collect()
    mx.clear_cache()


class _TinyWordTokenizer:
    """Compact deterministic tokenizer mapping words into `[4, vocab_size - 1]`."""

    _RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+")

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 2
        self.eos_token_ids = {2}
        self.detokenizer = None
        self._w2i: dict[str, int] = {}
        self._i2w: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}
        self._next = 4

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._RE.findall(text):
            if piece not in self._w2i:
                idx = self._next if self._next < self.vocab_size else (4 + (abs(hash(piece)) % (self.vocab_size - 4)))
                self._w2i[piece] = idx
                self._i2w.setdefault(idx, piece)
                if self._next < self.vocab_size:
                    self._next += 1
            ids.append(self._w2i[piece])
        return ids or [1]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._i2w.get(int(t), f" t{int(t)}") for t in token_ids)


def _make_tiny_qwen3(
    *,
    hidden_size: int = 128,
    head_dim: int = 64,
    num_layers: int = 2,
    num_heads: int = 2,
    num_kv_heads: int = 2,
    intermediate_size: int = 256,
    vocab_size: int = 128,
    quantize_bits: int | None = None,
    seed: int = 101,
) -> qwen3.Model:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
    )
    model = qwen3.Model(args)
    model.set_dtype(mx.float16)
    if quantize_bits is not None:
        nn.quantize(model, group_size=64, bits=quantize_bits)
    mx.eval(model.parameters())
    return model


def _make_tiny_cortex_net(*, vocab_size: int = 128, seed: int = 77) -> tuple[CortexNetMetalModel, CortexConfigMetal]:
    mx.random.seed(seed)
    cfg = CortexConfigMetal(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=2,
        d_ff=256,
        n_stem_layers=1,
        n_loop_blocks=1,
        k_train=2,
        k_eval_default=2,
        bilinear_rank=64,
        mem_dim=64,
        mem_key_len=3,
        ptr_local_window=8,
        ptr_top_k=16,
        ptr_block_size=16,
        abstain_token_id=3,
    )
    model = CortexNetMetalModel(cfg)
    mx.eval(model.parameters())
    return model, cfg


def _make_synthetic_hf_dir(root: Path, cfg: dict[str, Any], *, write_weights: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}) + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {}}}) + "\n",
        encoding="utf-8",
    )
    if write_weights:
        h = int(cfg.get("hidden_size", 64))
        v = int(cfg.get("vocab_size", 128))
        rng = np.random.default_rng(42)
        tensors = {
            "model.embed_tokens.weight": mx.array(rng.standard_normal((v, h)).astype(np.float16) * 0.02),
            "model.layers.0.self_attn.q_proj.weight": mx.array(rng.standard_normal((h, h)).astype(np.float16) * 0.02),
            "lm_head.weight": mx.array(rng.standard_normal((v, h)).astype(np.float16) * 0.02),
        }
        mx.save_safetensors(str(root / "model.safetensors"), tensors)
    return root


# =============================================================================
# 1. KV-Cache Modes (`kivi_q4`, `kivi_q2`, `turboquant_fixed`, `hippocampal_25/15`)
# =============================================================================


class TestRound8And9KVCacheModes:
    def test_make_backend_cache_all_modes(self) -> None:
        model = _make_tiny_qwen3(hidden_size=128, head_dim=64, num_layers=2, vocab_size=128)

        c_fp16 = _make_backend_cache(model, "fp16")
        assert len(c_fp16) == 2 and all(isinstance(c, RollbackKVCache) for c in c_fp16)

        c_rb = _make_backend_cache(model, "rollback")
        assert len(c_rb) == 2 and all(isinstance(c, RollbackKVCache) for c in c_rb)

        c_q8 = _make_backend_cache(model, "q8")
        assert len(c_q8) == 2 and all(isinstance(c, QuantizedRollbackKVCache) and c.bits == 8 for c in c_q8)

        c_q4 = _make_backend_cache(model, "q4")
        assert len(c_q4) == 2 and all(isinstance(c, QuantizedRollbackKVCache) and c.bits == 4 for c in c_q4)

        c_kivi4 = _make_backend_cache(model, "kivi_q4")
        assert len(c_kivi4) == 2 and all(isinstance(c, KIVIRollbackKVCache) and c.kv_bits == 4 for c in c_kivi4)

        c_kivi2 = _make_backend_cache(model, "kivi_q2")
        assert len(c_kivi2) == 2 and all(isinstance(c, KIVIRollbackKVCache) and c.kv_bits == 2 for c in c_kivi2)

        c_tq = _make_backend_cache(model, "turboquant_fixed")
        c_tq_alias = _make_backend_cache(model, "turboquant")
        assert len(c_tq) == 2 and all(isinstance(c, TurboQuantFixedKVCache) and c.kv_bits == 3 for c in c_tq)
        assert len(c_tq_alias) == 2 and all(isinstance(c, TurboQuantFixedKVCache) for c in c_tq_alias)

        c_h25 = _make_backend_cache(model, "hippocampal_25", hippocampal_context_tokens=1024)
        c_h15 = _make_backend_cache(model, "hippocampal_15", hippocampal_context_tokens=1024)
        assert len(c_h25) == 2 and all(isinstance(c, HippocampalEngramKVCache) and c.n_sinks == 4 for c in c_h25)
        assert len(c_h15) == 2 and all(isinstance(c, HippocampalEngramKVCache) and c.n_sinks == 4 for c in c_h15)
        assert getattr(c_h25[0], "budget_ratio") == pytest.approx(0.25)
        assert getattr(c_h15[0], "budget_ratio") == pytest.approx(0.15)
        assert c_h15[0].max_total_tokens < c_h25[0].max_total_tokens

        with pytest.raises(ValueError, match="Unsupported kv_cache_mode"):
            _make_backend_cache(model, "nonexistent_kv_mode")
        _cleanup_mlx()

    @pytest.mark.parametrize(
        ("mode", "expected_reported_mode"),
        [
            ("kivi_q4", "kivi_q4"),
            ("kivi_q2", "kivi_q2"),
            ("turboquant_fixed", "turboquant_fixed"),
            ("turboquant", "turboquant_fixed"),
            ("hippocampal_25", "hippocampal_25"),
            ("hippocampal_15", "hippocampal_15"),
        ],
    )
    def test_mlx_local_backend_runs_all_new_kv_modes_and_reports_telemetry(
        self,
        mode: str,
        expected_reported_mode: str,
    ) -> None:
        model = _make_tiny_qwen3(hidden_size=128, head_dim=64, num_layers=2, vocab_size=128)
        tok = _TinyWordTokenizer(vocab_size=128)
        fused_flags_observed: list[bool] = []

        orig_tq_attn = TurboQuantFixedKVCache.attention

        def _spy_tq_attn(self_c: TurboQuantFixedKVCache, *args: Any, **kwargs: Any) -> mx.array:
            fused_flags_observed.append(bool(self_c._fused_dispatch))
            return orig_tq_attn(self_c, *args, **kwargs)

        backend = MLXLocalBackend(
            model_path=f"tiny-qwen3-{mode}",
            model=model,
            tokenizer=tok,
            kv_cache_mode=mode,
            hippocampal_context_tokens=256,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            engine_backend="mlx",
        )
        try:
            client = TestClient(create_app(backend=backend))
            with patch.object(TurboQuantFixedKVCache, "attention", _spy_tq_attn):
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": f"tiny-qwen3-{mode}",
                        "messages": [{"role": "user", "content": "alpha beta gamma delta epsilon zeta eta theta"}],
                        "max_tokens": 6,
                        "temperature": 0.0,
                    },
                )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["usage"]["completion_tokens"] >= 1

            tel = client.get("/v1/telemetry").json()
            assert tel["kv_cache_mode"] == expected_reported_mode
            assert tel["engine"]["kv_cache_mode"] == expected_reported_mode

            if expected_reported_mode == "turboquant_fixed":
                assert len(fused_flags_observed) > 0, "compressed_kv_sdpa_dispatch did not route to TurboQuantFixedKVCache.attention!"
                assert all(fused_flags_observed), "TurboQuantFixedKVCache._fused_dispatch was not enabled!"
        finally:
            backend.close()
            _cleanup_mlx()


# =============================================================================
# 2. CerebellarChunkDrafter + L2MicroDrafter Loading, Cascade & NativeMetal
# =============================================================================


class TestCerebellarAndL2MicroDrafterWiring:
    def test_cerebellar_workspace_persist_reload_and_l2_micro_drafter_cascade(self, tmp_path: Path) -> None:
        model = _make_tiny_qwen3(hidden_size=128, head_dim=64, num_layers=2, vocab_size=128)
        tok = _TinyWordTokenizer(vocab_size=128)

        # Build synthetic workspace with recurring Python idioms for Cerebellar motor chunking
        ws_dir = tmp_path / "workspace"
        ws_dir.mkdir()
        repeated_code = "\n".join(
            f"def compute_score_{i}(values):\n    return sum(values) / max(len(values), 1)\n"
            for i in range(12)
        )
        (ws_dir / "metrics.py").write_text(repeated_code, encoding="utf-8")
        cb_index_path = tmp_path / "cerebellar.json"

        # Build, quantize (<= 7.5 MiB), and save a tiny L2MicroDrafter
        l2_cfg = L2MicroDrafterConfig(
            d_target=128,
            vocab_size=128,
            d_draft=128,
            d_ff=256,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            num_slots=4,
            shortlist_size=64,
            group_size=64,
            bits=4,
        )
        l2 = L2MicroDrafter(l2_cfg, list(range(64)), target_model=model)
        l2.quantize_to_l2_q4(verify_budget=True)
        assert l2.active_weight_mib <= 7.5
        l2_ckpt_path, _ = save_l2_drafter(l2, tmp_path / "l2_drafter.safetensors")

        # 1. Load backend with `--cerebellar-workspace` + `--cerebellar-index` + `--l2-drafter`
        backend = MLXLocalBackend(
            model_path="tiny-qwen3-spec",
            model=model,
            tokenizer=tok,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            engine_backend="mlx",
            cerebellar_index_path=cb_index_path,
            cerebellar_workspace=ws_dir,
            l2_drafter_path=l2_ckpt_path,
        )
        try:
            assert cb_index_path.is_file()
            assert cb_index_path.stat().st_size < 1_000_000
            assert isinstance(backend.cerebellar_drafter, CerebellarChunkDrafter)
            assert backend.suffix_drafter is backend.cerebellar_drafter
            assert isinstance(backend.l2_drafter, L2MicroDrafter)
            assert backend.speculative_decoder is not None
            assert backend.speculative_decoder.suffix_drafter is backend.cerebellar_drafter
            assert backend.speculative_decoder.neural_drafter is backend.l2_drafter
            assert backend.speculative_decoder._neural_kind == "mtp"

            client = TestClient(create_app(backend=backend))
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen3-spec",
                    "messages": [{"role": "user", "content": "def compute_score_0(values):"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
            assert resp.status_code == 200, resp.text

            tel = client.get("/v1/telemetry").json()
            assert tel["cerebellar_rules"] > 0
            assert tel["engine"]["cerebellar_rules"] == tel["cerebellar_rules"]
            assert 0.0 < tel["l2_drafter_mib"] <= 7.5
            assert tel["engine"]["l2_drafter_enabled"] is True
            assert tel["engine"]["l2_drafter_mib"] == tel["l2_drafter_mib"]
            assert tel["active_engine"] == "mlx"
        finally:
            backend.close()

        # 2. Reload persisted Cerebellar JSON index on a fresh backend (no workspace rescan!)
        backend_reload = MLXLocalBackend(
            model_path="tiny-qwen3-reload",
            model=model,
            tokenizer=tok,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            engine_backend="mlx",
            cerebellar_index_path=cb_index_path,
        )
        try:
            assert backend_reload.cerebellar_rules_count > 0
            assert isinstance(backend_reload.suffix_drafter, CerebellarChunkDrafter)
        finally:
            backend_reload.close()
            _cleanup_mlx()

    def test_cerebellar_drafter_runs_verify_block_inside_native_metal_engine(self, tmp_path: Path) -> None:
        # Synthetic Q4 Qwen3 supported by libsg_metal (head_dim=128)
        model = _make_tiny_qwen3(
            hidden_size=256,
            head_dim=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_size=512,
            vocab_size=256,
            quantize_bits=4,
            seed=99,
        )
        tok = _TinyWordTokenizer(vocab_size=256)

        # Build a CerebellarChunkDrafter that guarantees a Turn-1 match on prompt tail
        cb = CerebellarChunkDrafter(min_ctx=2, max_ctx=6)
        prompt_text = "alpha beta gamma delta"
        prompt_ids = tok.encode(prompt_text)
        # Consolidate repeated pattern matching the prompt's own tokens so Turn-1 proposes >= 2 tokens!
        chunk_seq = prompt_ids[-3:] + [10, 11, 12, 13]
        cb.consolidate_sequences([chunk_seq, chunk_seq, chunk_seq, chunk_seq])
        cb_path = tmp_path / "native_cb.json"
        cb.save(cb_path)

        backend = MLXLocalBackend(
            model_path="tiny-qwen3-native-cb",
            model=model,
            tokenizer=tok,
            prefix_cache=RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0),
            enable_grammar=False,
            optimize_model=False,
            engine_backend="metal",
            cerebellar_index_path=cb_path,
        )
        try:
            assert backend.active_engine == "libsg_metal"
            assert backend.native_metal_engine is not None
            assert isinstance(backend.suffix_drafter, CerebellarChunkDrafter)

            verify_calls: list[list[int]] = []
            orig_verify = backend.native_metal_engine.verify_block

            def _spy_verify(block: list[int], *args: Any, **kwargs: Any) -> Any:
                verify_calls.append(list(block))
                return orig_verify(block, *args, **kwargs)

            # Force CerebellarChunkDrafter to emit a Turn-1 motor chunk on first call so verify_block triggers
            orig_propose = backend.cerebellar_drafter.propose  # type: ignore[union-attr]
            called_once = False

            def _propose_with_turn1(ctx: Any, max_draft: int = 16, **kwargs: Any) -> Any:
                nonlocal called_once
                if not called_once and max_draft >= 2:
                    called_once = True
                    from sg_infer.types import DraftProposal

                    return DraftProposal(tokens=[10, 11, 12][:max_draft], draft_probs=None, tier="cerebellar")
                return orig_propose(ctx, max_draft=max_draft, **kwargs)

            client = TestClient(create_app(backend=backend))
            with (
                patch.object(backend.native_metal_engine, "verify_block", _spy_verify),
                patch.object(backend.cerebellar_drafter, "propose", _propose_with_turn1),
            ):
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny-qwen3-native-cb",
                        "messages": [{"role": "user", "content": prompt_text}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                    },
                )
            assert resp.status_code == 200, resp.text
            assert len(verify_calls) >= 1, "NativeMetalEngine did not call verify_block on cerebellar chunk!"

            tel = client.get("/v1/telemetry").json()
            assert tel["active_engine"] == "libsg_metal"
            assert tel["cerebellar_rules"] > 0
        finally:
            backend.close()
            _cleanup_mlx()


# =============================================================================
# 3. Cortex-Net Metal End-to-End FastAPI Serving + Live 0-SGD Epistemic Facts
# =============================================================================


class TestCortexNetServingAndEpistemicFacts:
    def test_cortex_net_checkpoint_autodetect_streaming_and_epistemic_facts(self, tmp_path: Path) -> None:
        model, cfg = _make_tiny_cortex_net(vocab_size=128)
        ckpt_dir = tmp_path / "cortex_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "cortex_config.json").write_text(
            json.dumps(
                {
                    "vocab_size": cfg.vocab_size,
                    "d_model": cfg.d_model,
                    "n_heads": cfg.n_heads,
                    "d_ff": cfg.d_ff,
                    "n_stem_layers": cfg.n_stem_layers,
                    "n_loop_blocks": cfg.n_loop_blocks,
                    "k_train": cfg.k_train,
                    "k_eval_default": cfg.k_eval_default,
                    "bilinear_rank": cfg.bilinear_rank,
                    "mem_dim": cfg.mem_dim,
                    "mem_key_len": cfg.mem_key_len,
                    "ptr_local_window": cfg.ptr_local_window,
                    "ptr_top_k": cfg.ptr_top_k,
                    "ptr_block_size": cfg.ptr_block_size,
                    "abstain_token_id": cfg.abstain_token_id,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        flat_weights = {k: v for k, v in tree_flatten(model.parameters()) if isinstance(v, mx.array)}
        mx.save_safetensors(str(ckpt_dir / "model.safetensors"), flat_weights)

        # Auto-detect & load purely from `model_path=str(ckpt_dir)`!
        backend = MLXLocalBackend(model_path=str(ckpt_dir), enable_grammar=False)
        try:
            assert backend.is_cortex_net is True
            assert backend.active_engine == "cortex_net_metal"
            assert isinstance(backend.model, CortexNetMetalModel)

            client = TestClient(create_app(backend=backend))

            # 1. Telemetry confirms cortex_net_metal engine & 0 initial facts
            tel0 = client.get("/v1/telemetry").json()
            assert tel0["active_engine"] == "cortex_net_metal"
            assert tel0["engine"]["is_cortex_net"] is True
            assert tel0["epistemic_facts"] == 0

            # 2. Live 0-SGD fact injection via POST /v1/epistemic/facts
            r_inj = client.post(
                "/v1/epistemic/facts",
                json={
                    "facts": [
                        {"key_ids": [10, 20, 30], "val_id": 42},
                        {"key_ids": [11, 21, 31], "val_id": 43},
                    ]
                },
            )
            assert r_inj.status_code == 200, r_inj.text
            d_inj = r_inj.json()
            assert d_inj["status"] == "ok"
            assert d_inj["active_engine"] == "cortex_net_metal"
            assert d_inj["facts_written"] == 2
            assert d_inj["total_facts"] == 2
            assert d_inj["latency_ms"] < 200.0

            # 3. Live 0-SGD in-place fact edit (zero gradient steps!)
            r_edit = client.post(
                "/v1/epistemic/facts",
                json={"key_ids": [10, 20, 30], "val_id": 99, "edit": True},
            )
            assert r_edit.status_code == 200, r_edit.text
            d_edit = r_edit.json()
            assert d_edit["edited"] is True
            assert d_edit["total_facts"] == 2

            tel1 = client.get("/v1/telemetry").json()
            assert tel1["epistemic_facts"] == 2
            assert tel1["engine"]["epistemic_facts"] == 2

            # 4. Non-streaming OpenAI POST /v1/chat/completions
            r_chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": str(ckpt_dir),
                    "messages": [{"role": "user", "content": "Query fact bank"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                },
            )
            assert r_chat.status_code == 200, r_chat.text
            chat_data = r_chat.json()
            assert chat_data["usage"]["completion_tokens"] == 5
            assert chat_data["choices"][0]["message"]["content"]

            # 5. Streaming SSE POST /v1/chat/completions
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": str(ckpt_dir),
                    "messages": [{"role": "user", "content": "Stream Cortex"}],
                    "max_tokens": 4,
                    "stream": True,
                },
            ) as s_resp:
                assert s_resp.status_code == 200
                body_text = "".join(s_resp.iter_text())
            assert "data: [DONE]" in body_text
            assert "chat.completion.chunk" in body_text
        finally:
            backend.close()
            _cleanup_mlx()

    def test_epistemic_facts_endpoint_rejects_non_cortex_backend(self) -> None:
        client = TestClient(create_app())  # Default MockBackend
        resp = client.post(
            "/v1/epistemic/facts",
            json={"facts": [{"key_ids": [1, 2, 3], "val_id": 4}]},
        )
        assert resp.status_code == 400


# =============================================================================
# 4. Turnkey Onboarding (`detect_model_architecture`, `plan_onboarding`, `run_onboarding`, CLI)
# =============================================================================


class TestTurnkeyModelOnboardingAndCLI:
    def test_detect_model_architecture_all_8_types(self, tmp_path: Path) -> None:
        d_gemma4 = _make_synthetic_hf_dir(
            tmp_path / "gemma4",
            {
                "model_type": "gemma4",
                "hidden_size": 2816,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "num_local_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 704,
                "vocab_size": 262144,
            },
        )
        d_qwen4 = _make_synthetic_hf_dir(
            tmp_path / "qwen4-35b-a3b",
            {
                "model_type": "qwen4_moe",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "vocab_size": 151936,
            },
        )
        d_q35_hyb = _make_synthetic_hf_dir(
            tmp_path / "qwen35-27b",
            {
                "model_type": "qwen3_5",
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "intermediate_size": 17408,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16,
                "vocab_size": 248320,
            },
        )
        d_q3_dense = _make_synthetic_hf_dir(
            tmp_path / "qwen3-4b",
            {
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
            },
        )
        d_muse = _make_synthetic_hf_dir(
            tmp_path / "muse-glimmer-30b",
            {
                "model_type": "muse_glimmer",
                "hidden_size": 5120,
                "num_hidden_layers": 52,
                "intermediate_size": 16384,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "sliding_window": 2048,
                "vocab_size": 131072,
            },
        )
        d_cortex = tmp_path / "cortex_net_4b"
        d_cortex.mkdir()
        (d_cortex / "cortex_config.json").write_text(
            json.dumps({"d_model": 2560, "n_heads": 20, "d_ff": 6912, "n_stem_layers": 8, "n_loop_blocks": 8, "vocab_size": 32768})
            + "\n",
            encoding="utf-8",
        )
        f_gguf = tmp_path / "loyal-6gb.gguf"
        f_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)

        d_bundle = tmp_path / "demo.sgbundle"
        (d_bundle / "base").mkdir(parents=True)
        (d_bundle / "manifest.json").write_text(json.dumps({"format": "sgbundle-v1", "bundle_id": "demo"}) + "\n")
        (d_bundle / "base" / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36, "intermediate_size": 9728})
            + "\n"
        )

        assert detect_model_architecture(d_gemma4) == "gemma4_moe"
        assert detect_model_architecture(d_qwen4) == "qwen4_moe"
        assert detect_model_architecture(d_q35_hyb) == "qwen35_hybrid"
        assert detect_model_architecture(d_q3_dense) == "qwen3_dense"
        assert detect_model_architecture(d_muse) == "muse_glimmer"
        assert detect_model_architecture(d_cortex) == "cortex_net"
        assert detect_model_architecture(f_gguf) == "gguf_ternary"
        assert detect_model_architecture("loyal-6gb") == "gguf_ternary"
        assert detect_model_architecture(d_bundle) == "sgbundle_v1"

    def test_plan_onboarding_across_architectures_and_conflict_matrix_rejection(self, tmp_path: Path) -> None:
        # 1. Gemma-4 MoE -> flagship_moe, freq_4_3_2, kivi_q4 @ 32K, turboquant_fixed @ 64K
        d_gemma4 = _make_synthetic_hf_dir(
            tmp_path / "gemma4",
            {
                "model_type": "gemma4",
                "hidden_size": 2816,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 256,
                "num_local_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 704,
                "vocab_size": 262144,
            },
        )
        p_g4_32k = plan_onboarding(d_gemma4, ram_gb=48, context_length=32768)
        assert p_g4_32k.profile_name == "flagship_moe"
        assert p_g4_32k.usable_wired_gib == pytest.approx(37.44)
        assert p_g4_32k.weight_preset == "freq_4_3_2"
        assert p_g4_32k.kv_cache_mode == "kivi_q4"
        assert p_g4_32k.recommended_engine == "mlx"
        assert "l2_micro_drafter" in p_g4_32k.recommended_drafter
        assert "cerebellar" in p_g4_32k.recommended_drafter
        assert p_g4_32k.kv_gib_8k < p_g4_32k.kv_gib_32k < p_g4_32k.kv_gib_64k
        assert p_g4_32k.validation.valid is True

        p_g4_64k = plan_onboarding(d_gemma4, ram_gb=64, context_length=65536)
        assert p_g4_64k.usable_wired_gib == pytest.approx(48.0)
        assert p_g4_64k.kv_cache_mode == "turboquant_fixed"
        assert p_g4_64k.fits_ram_budget is True

        # 2. Qwen4 MoE -> flagship_moe
        d_qwen4 = _make_synthetic_hf_dir(
            tmp_path / "qwen4",
            {
                "model_type": "qwen4_moe",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "vocab_size": 151936,
            },
        )
        p_q4 = plan_onboarding(d_qwen4, ram_gb=64, context_length=32768)
        assert p_q4.architecture == "qwen4_moe"
        assert p_q4.profile_name == "flagship_moe"
        assert p_q4.estimated_weight_gib > 5.0

        # 3. Qwen3 Dense (4B) -> coresident_sidecar + libsg_metal
        d_q3 = _make_synthetic_hf_dir(
            tmp_path / "qwen3-4b",
            {
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "tie_word_embeddings": True,
            },
        )
        p_q3 = plan_onboarding(d_q3, ram_gb=64, context_length=32768)
        assert p_q3.profile_name == "coresident_sidecar"
        assert p_q3.recommended_engine == "libsg_metal"
        assert p_q3.weight_preset == "q4_hadamard_gs64"
        assert p_q3.fits_ram_budget is True

        # 4. Qwen3.5 Hybrid (27B) -> dense_reasoning
        d_q35 = _make_synthetic_hf_dir(
            tmp_path / "qwen35-27b",
            {
                "model_type": "qwen3_5",
                "hidden_size": 5120,
                "num_hidden_layers": 64,
                "intermediate_size": 17408,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16,
                "vocab_size": 248320,
            },
        )
        p_q35 = plan_onboarding(d_q35, ram_gb=64, context_length=32768)
        assert p_q35.profile_name == "dense_reasoning"
        assert p_q35.recommended_engine == "mlx"

        # 5. Muse Glimmer -> dense_reasoning
        d_muse = _make_synthetic_hf_dir(
            tmp_path / "muse",
            {
                "model_type": "muse_glimmer",
                "hidden_size": 5120,
                "num_hidden_layers": 52,
                "intermediate_size": 16384,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "sliding_window": 2048,
                "vocab_size": 131072,
            },
        )
        p_muse = plan_onboarding(d_muse, ram_gb=64, context_length=32768)
        assert p_muse.profile_name == "dense_reasoning"
        assert p_muse.kv_gib_8k > 0.0

        # 6. Cortex-Net -> cortex_net_metal + strictly O(1) constant state across 8K == 32K == 64K!
        d_cortex = tmp_path / "cortex4b"
        d_cortex.mkdir()
        (d_cortex / "cortex_config.json").write_text(
            json.dumps({"d_model": 2560, "n_heads": 20, "d_ff": 6912, "n_stem_layers": 8, "n_loop_blocks": 8, "vocab_size": 32768})
            + "\n",
            encoding="utf-8",
        )
        p_cx = plan_onboarding(d_cortex, ram_gb=48, context_length=65536)
        assert p_cx.recommended_engine == "cortex_net_metal"
        assert p_cx.kv_gib_8k == pytest.approx(p_cx.kv_gib_32k)
        assert p_cx.kv_gib_32k == pytest.approx(p_cx.kv_gib_64k)
        assert p_cx.fits_ram_budget is True

        # 7. GGUF Ternary -> tq1_0
        p_gguf = plan_onboarding("loyal-6gb", ram_gb=48, context_length=32768)
        assert p_gguf.architecture == "gguf_ternary"
        assert p_gguf.weight_preset == "tq1_0"
        assert "--presence-penalty 1.5" in p_gguf.recommended_serve_command

        # 8. Strict Conflict-Matrix Rejections!
        with pytest.raises(CompressionConflictError, match="UNIFORM_KV_LONG_CONTEXT"):
            plan_onboarding(d_q3, context_length=32768, kv_cache_mode="q4")

        with pytest.raises(CompressionConflictError, match="STOCK_TURBOQUANT_COLLAPSE"):
            plan_onboarding(d_q3, context_length=32768, kv_cache_mode="turboquant_stock")

        with pytest.raises(CompressionConflictError, match="UNROTATED_MXFP4_GS32"):
            plan_onboarding(d_q3, context_length=32768, weight_preset="mxfp4")

        with pytest.raises(CompressionConflictError, match="PRUNING_SUB4BIT_KURTOSIS"):
            plan_onboarding(d_q3, weight_preset="q3", pruning_method="wanda_2:4")

        with pytest.raises(CompressionConflictError, match="ASVD_QUANT_CONFLICT"):
            plan_onboarding(d_q3, weight_preset="q4_hadamard_gs64", low_rank_method="asvd")

    def test_run_onboarding_dry_run_and_full_pack_cerebellar_certify(self, tmp_path: Path) -> None:
        model_dir = _make_synthetic_hf_dir(
            tmp_path / "tiny_qwen3_src",
            {
                "model_type": "qwen3",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 128,
                "quantization": {"bits": 4, "group_size": 64},
            },
            write_weights=True,
        )
        ws_dir = tmp_path / "repo"
        ws_dir.mkdir()
        (ws_dir / "app.py").write_text(
            "\n".join(f"def handler_{i}(req):\n    return {{'ok': True, 'id': {i}}}\n" for i in range(10)),
            encoding="utf-8",
        )

        # Dry run writes ZERO bytes to disk
        dry_out = tmp_path / "dry_out"
        dry_res = run_onboarding(
            model_dir,
            dry_out,
            ram_gb=48,
            context_length=32768,
            workspace_dir=ws_dir,
            dry_run=True,
        )
        assert dry_res.dry_run is True
        assert not dry_out.exists()
        assert dry_res.plan.architecture == "qwen3_dense"
        assert dry_res.plan.recommended_engine == "libsg_metal"

        # Full onboarding: writes onboard_report.json + cerebellar_index.json + .sgbundle-v1 + 10-gate SLA cert!
        full_out = tmp_path / "full_out"
        full_res = run_onboarding(
            model_dir,
            full_out,
            ram_gb=64,
            context_length=32768,
            workspace_dir=ws_dir,
            package_bundle=True,
            certify=True,
            cert_mode="fast",
            dry_run=False,
        )
        assert full_res.dry_run is False
        assert full_res.report_path is not None and full_res.report_path.is_file()
        assert full_res.cerebellar_index_path is not None and full_res.cerebellar_index_path.is_file()
        assert full_res.cerebellar_rules > 0
        assert full_res.bundle_manifest_path is not None and full_res.bundle_manifest_path.is_file()
        assert full_res.sla_report is not None
        assert full_res.sla_report.verdict == "CERTIFIED"
        assert full_res.sla_report.passed_gates == 10

        report_json = json.loads(full_res.report_path.read_text(encoding="utf-8"))
        assert report_json["schema"] == "sg-onboard-report-v1"
        assert report_json["plan"]["architecture"] == "qwen3_dense"
        assert report_json["sla_certification"]["verdict"] == "CERTIFIED"
        _cleanup_mlx()

    def test_cli_onboard_and_serve_round9_flags(self, tmp_path: Path) -> None:
        runner = CliRunner()

        # 1. `sg-infer onboard --help`
        h_onboard = runner.invoke(cli_mod.app, ["onboard", "--help"])
        assert h_onboard.exit_code == 0
        for flag in ("--dry-run", "--ram-gb", "--context", "--workspace", "--json", "--kv-cache", "--weight-preset"):
            assert flag in h_onboard.output

        # 2. `sg-infer onboard <dir> --dry-run --json`
        d_q3 = _make_synthetic_hf_dir(
            tmp_path / "cli_qwen3",
            {
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
            },
        )
        r_ok = runner.invoke(
            cli_mod.app,
            ["onboard", str(d_q3), "--dry-run", "--ram-gb", "48", "--context", "32768", "--json"],
        )
        assert r_ok.exit_code == 0, r_ok.output
        payload = json.loads(r_ok.output)
        assert payload["dry_run"] is True
        assert payload["plan"]["architecture"] == "qwen3_dense"
        assert payload["plan"]["usable_wired_gib"] == pytest.approx(37.44)

        # 3. `sg-infer onboard` exits non-zero on conflict-matrix violation
        r_bad = runner.invoke(
            cli_mod.app,
            ["onboard", str(d_q3), "--dry-run", "--context", "32768", "--kv-cache", "q4"],
        )
        assert r_bad.exit_code == 1
        assert "UNIFORM_KV_LONG_CONTEXT" in r_bad.output

        # 4. `sg-infer serve --help` exposes all Round 8 & 9 flags
        h_serve = runner.invoke(cli_mod.app, ["serve", "--help"])
        assert h_serve.exit_code == 0
        for flag in ("--kv-cache", "--cerebellar-index", "--cerebellar-workspace", "--l2-drafter", "--arch"):
            assert flag in h_serve.output

        # 5. `sg-infer serve` forwards new Round 8 & 9 kwargs to MLXLocalBackend
        captured: dict[str, Any] = {}

        class _StubBackend:
            model_id = "stub"
            prefix_cache = RadixPrefixCache(block_size=16, cold_dir=None, max_ssd_bytes=0)
            telemetry = server_app_mod.TelemetryRegistry()
            prefetcher = server_app_mod.SpeculativeToolPrefetcher()

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def list_models(self) -> list[dict[str, Any]]:
                return [{"id": self.model_id}]

        cb_file = tmp_path / "cb.json"
        l2_file = tmp_path / "l2.safetensors"
        with (
            patch.object(server_app_mod, "MLXLocalBackend", _StubBackend),
            patch.object(cli_mod.uvicorn, "run") as mock_run,
        ):
            r_srv = runner.invoke(
                cli_mod.app,
                [
                    "serve",
                    "--model",
                    str(d_q3),
                    "--kv-cache",
                    "turboquant_fixed",
                    "--cerebellar-index",
                    str(cb_file),
                    "--cerebellar-workspace",
                    str(tmp_path),
                    "--l2-drafter",
                    str(l2_file),
                    "--arch",
                    "cortex_net",
                    "--port",
                    "9097",
                ],
            )
            assert r_srv.exit_code == 0, r_srv.output
            mock_run.assert_called_once()
            assert captured["kv_cache_mode"] == "turboquant_fixed"
            assert captured["cerebellar_index_path"] == cb_file
            assert captured["cerebellar_workspace"] == tmp_path
            assert captured["l2_drafter_path"] == l2_file
            assert captured["arch"] == "cortex_net"

        # Invalid --kv-cache rejected cleanly by CLI
        r_bad_kv = runner.invoke(cli_mod.app, ["serve", "--kv-cache", "bogus_kv"])
        assert r_bad_kv.exit_code != 0
