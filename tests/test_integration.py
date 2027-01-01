"""End-to-end integration tests wiring all 6 sg_infer subsystems together on Apple M5 Pro."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import pytest
from fastapi.testclient import TestClient
from mlx.utils import tree_map
from mlx_lm.models.muse_glimmer import Model as StockMuseGlimmer
from mlx_lm.models.muse_glimmer import ModelArgs as MuseGlimmerArgs

from sg_infer.config import resolve_local_model
from sg_infer.engine.cache import RollbackRotatingKVCache, make_rollback_cache
from sg_infer.engine.grammar import ToolGrammarCompiler, parse_tool_calls
from sg_infer.engine.models.generic_fast import optimize_generic_decoder
from sg_infer.engine.models.muse_glimmer_fast import optimize_muse_glimmer
from sg_infer.engine.speculative import (
    DFlashBlockDrafter,
    DFlashConfig,
    SpeculativeOrchestrator,
    SuffixPromptDrafter,
    autoregressive_generate,
)
from sg_infer.server.app import MockBackend, create_app
from sg_infer.types import StepTelemetry


def test_muse_glimmer_fast_plus_rollback_rotating_plus_dflash_past_window() -> None:
    """Prove FastMuseGlimmer + RollbackRotatingKVCache + DFlash-2 runs bit-exact past sliding window."""
    args = MuseGlimmerArgs(
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        sliding_window=32,
    )
    mx.random.seed(11)
    stock = StockMuseGlimmer(args)
    stock.update(tree_map(lambda a: a.astype(mx.float16), stock.parameters()))
    nn.quantize(stock, group_size=64, bits=4, mode="affine")
    fast = optimize_muse_glimmer(stock, use_dual_path=True, use_teal=False)
    mx.eval(fast.parameters())

    # Prompt exceeds sliding_window=32 so every decode step exercises wrap-around rollback!
    prompt = [int((i * 17 + 3) % 250) for i in range(40)]

    ar_cache = make_rollback_cache(fast, mode="rollback", max_spec_tokens=16)
    assert isinstance(ar_cache[0], RollbackRotatingKVCache)
    ar_res = autoregressive_generate(
        fast,
        prompt,
        max_tokens=20,
        temp=0.0,
        cache=ar_cache,
    )

    dflash = DFlashBlockDrafter(
        DFlashConfig(
            vocab_size=256,
            target_hidden_size=256,
            d_model=128,
            num_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            max_block_size=6,
            use_markov_head=True,
            markov_rank=32,
        )
    )
    mx.eval(dflash.parameters())

    spec_cache = make_rollback_cache(fast, mode="rollback", max_spec_tokens=16)
    orch = SpeculativeOrchestrator(
        target_model=fast,
        neural_drafter=dflash,
        suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
        max_spec_tokens=6,
    )
    res = orch.generate(prompt, max_tokens=20, temp=0.0, cache=spec_cache)
    assert res.tokens == ar_res.tokens, (
        "DFlash + FastMuseGlimmer + RollbackRotatingKVCache must be 100% bit-exact past sliding window!"
    )
    assert spec_cache[0].is_trimmable() is True


def test_real_qwen06b_fast_speculative_grammar_jump_forward_end_to_end() -> None:
    """Wire real cached Qwen3-0.6B -> Fast Generic Fusion -> RollbackCache -> SpeculativeOrchestrator -> llguidance JumpForward."""
    p = resolve_local_model("Qwen/Qwen3-0.6B")
    if p is None:
        pytest.skip("Local cached Qwen3-0.6B not found.")

    model, tok = mlx_lm.load(str(p))
    nn.quantize(model, group_size=64, bits=4, mode="affine")
    fast_model = optimize_generic_decoder(model, use_dual_path=True, use_teal=False)
    mx.eval(fast_model.parameters())

    tools = [
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search text in a directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "directory": {"type": "string"},
                    },
                    "required": ["query", "directory"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    compiler = ToolGrammarCompiler(tok)
    for dialect in ("xml_atem", "json"):
        ctrl = compiler.create_controller(tools, dialect=dialect, allow_parallel=False)
        prompt = (
            f"<|im_start|>system\nCall grep_search for query 'NAX' in directory '/workspace/sg-infer' "
            f"using {dialect} format.<|im_end|>\n<|im_start|>user\nSearch now.<|im_end|>\n<|im_start|>assistant\n"
        )
        prompt_ids = tok.encode(prompt)
        tel = StepTelemetry()
        orch = SpeculativeOrchestrator(
            target_model=fast_model,
            suffix_drafter=SuffixPromptDrafter(min_n=2, max_n=12),
            max_spec_tokens=8,
        )
        res = orch.generate(
            prompt_ids,
            max_tokens=70,
            temp=0.0,
            eos_token_ids=tok.eos_token_id,
            grammar_controller=ctrl,
            telemetry=tel,
            cache=make_rollback_cache(fast_model, mode="rollback", max_spec_tokens=16),
        )
        text = tok.decode(res.tokens)
        parsed = parse_tool_calls(text, dialect=dialect)
        assert len(parsed) == 1, f"Expected 1 valid {dialect} tool call, got text={text!r}"
        assert parsed[0].name == "grep_search"
        assert "query" in parsed[0].arguments and "directory" in parsed[0].arguments
        assert tel.jump_forward_tokens > 10, (
            f"Expected jump-forward to skip syntax tokens, got {tel.jump_forward_tokens}"
        )


def test_cli_and_server_telemetry_integration() -> None:
    """Verify server /v1/telemetry + /v1/chat/completions integration cleanly reports M5 Pro hardware."""
    app = create_app(backend=MockBackend())
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "muse-glimmer-1.5-30b",
            "messages": [{"role": "user", "content": "Hello M5 Pro"}],
            "reasoning_effort": "high",
            "max_tokens": 32,
        },
    )
    assert r_chat.status_code == 200

    r_tel = client.get("/v1/telemetry")
    assert r_tel.status_code == 200
    data = r_tel.json()
    assert data["hardware"]["nax_available"] is True
    assert data["requests_recorded"] >= 1
