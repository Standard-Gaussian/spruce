"""Comprehensive test suite for Component 4: Grammar Compilation, Jump-Forward, & Tool Eval.

Exercises real Qwen3-0.6B tokenizer (when cached locally, else fast synthetic ByteLevel BPE),
both XML_ATEM (Meta Muse Glimmer/Spark) and Hermes/Qwen JSON dialects, SGLang-style
Jump-Forward Decoding, O(1) speculative rollback, zero-cost Lazy Trigger Mode, dual-metric
01-calls evaluation discipline, and per-token MLX mask latency benchmarking.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from sg_infer.config import LOCAL_CACHED_MODELS_DIR, resolve_local_model
from sg_infer.engine.grammar import (
    BenchmarkCase,
    DualMetricToolEvaluator,
    JumpForwardController,
    ToolGrammarCompiler,
    build_default_benchmark_suite,
    parse_tool_calls,
    validate_tool_call_schema,
)

# ---------------------------------------------------------------------------
# Fixtures: Real Qwen3-0.6B tokenizer (preferred) + synthetic ByteLevel BPE
# ---------------------------------------------------------------------------


def _build_synthetic_bpe_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=640,
        special_tokens=["<|endoftext|>", "<think>", "</think>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        '<atem:function_calls>\n<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">"/workspace/sg/main.py"</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>",
        '<tool_call>\n{"name":"deploy_service","arguments":{"service":"sg-infer",'
        '"region":"us-central1","replicas":4,"dry_run":false}}\n</tool_call>',
        '{"name":"query_table","arguments":{"table":"orders","columns":["id"],"limit":10}}',
    ]
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


@pytest.fixture(scope="module")
def primary_tokenizer_source() -> tuple[Any, str]:
    """Use real Qwen--Qwen3-0.6B tokenizer when present, else synthetic ByteLevel BPE."""
    qwen_path = resolve_local_model(str(LOCAL_CACHED_MODELS_DIR / "Qwen--Qwen3-0.6B"))
    if qwen_path is None:
        qwen_path = resolve_local_model("Qwen/Qwen3-0.6B")
    if qwen_path is not None:
        tok_files = list(qwen_path.rglob("tokenizer.json"))
        if tok_files:
            return tok_files[0].parent, "Qwen--Qwen3-0.6B"
    syn = _build_synthetic_bpe_tokenizer()
    return syn, "synthetic-bpe"


@pytest.fixture(scope="module")
def compiler(primary_tokenizer_source: tuple[Any, str]) -> ToolGrammarCompiler:
    src, label = primary_tokenizer_source
    eos = None if label != "synthetic-bpe" else src.token_to_id("<|endoftext|>")
    return ToolGrammarCompiler(src, tokenizer_id=f"test:{label}", eos_token=eos)


@pytest.fixture(scope="module")
def synthetic_compiler() -> ToolGrammarCompiler:
    syn = _build_synthetic_bpe_tokenizer()
    return ToolGrammarCompiler(
        syn,
        tokenizer_id="test:synthetic-plain-tags",
        eos_token=syn.token_to_id("<|endoftext|>"),
    )


@pytest.fixture(scope="module")
def benchmark_suite() -> list[BenchmarkCase]:
    return build_default_benchmark_suite()


# ---------------------------------------------------------------------------
# Constrained Sampling Helper (uses REAL MLX logits + JumpForwardController)
# ---------------------------------------------------------------------------


def _constrained_sample_mlx(
    ctrl: JumpForwardController,
    *,
    seed: int,
    max_steps: int = 160,
    prefer_short_after: int = 2,
) -> tuple[str, int, int]:
    """Sample a complete grammar-valid generation using MLX logit masking + jump-forward.

    At every non-forced step:
      1. Generates random MLX logits (seeded) with mild closing-delimiter preference after
         a few non-forced value tokens so unbounded strings/arrays terminate naturally.
      2. Masks logits via ``ctrl.apply_mask(logits)`` (full Metal kernel path!).
      3. Picks ``int(mx.argmax(masked).item())`` and consumes it.
    Returns ``(decoded_text, total_tokens, jump_forward_tokens)``.
    """
    ll_tok = ctrl.tokenizer
    vocab = ll_tok.vocab_size
    rng = np.random.default_rng(seed)

    # Strictly single-token closing delimiters (deduplicated!) so unbounded strings/arrays
    # sample random content first and then close cleanly.
    primary_close_strs = [
        '"',
        "}",
        "]",
        "</tool_call>",
    ]
    close_ids: set[int] = set()
    for s in primary_close_strs:
        toks = ll_tok.tokenize_str(s, parse_special=True)
        if len(toks) == 1:
            close_ids.add(toks[0])
    # Also boost exact '</' at LOWER priority than '"' so it only wins after XML tag closure.
    secondary_close_ids: set[int] = set()
    for s in ("</",):
        toks = ll_tok.tokenize_str(s, parse_special=True)
        if len(toks) == 1 and toks[0] not in close_ids:
            secondary_close_ids.add(toks[0])
    comma_toks = ll_tok.tokenize_str(",", parse_special=True)
    comma_id = comma_toks[0] if len(comma_toks) == 1 else -1
    eos_id = ll_tok.eos_token

    emitted: list[int] = []
    ff_total = 0
    non_ff_streak = 0
    total_steps = 0

    for _ in range(max_steps):
        if ctrl.is_stopped:
            break
        ff = ctrl.get_forced_jump_tokens(consume=True)
        if ff:
            emitted.extend(ff)
            ff_total += len(ff)
            non_ff_streak = 0
            continue

        # Random logits in MLX
        base = rng.standard_normal(vocab).astype(np.float32)
        if non_ff_streak >= prefer_short_after or total_steps >= 40:
            # Strongly prefer closing delimiters (quote, }, ], </...) over continuing forever.
            for tid in close_ids:
                if 0 <= tid < vocab:
                    base[tid] += 16.0
            for tid in secondary_close_ids:
                if 0 <= tid < vocab:
                    base[tid] += 10.0
            if 0 <= comma_id < vocab:
                base[comma_id] -= 8.0
        if ctrl.is_accepting:
            base[eos_id] += 25.0

        logits = mx.array(base)
        masked = ctrl.apply_mask(logits)
        tok = int(mx.argmax(masked).item())
        assert float(masked[tok].item()) > -1e30, (
            f"All logits masked to -inf! accepting={ctrl.is_accepting}, stopped={ctrl.is_stopped}"
        )

        assert ctrl.consume_token(tok), f"Failed to consume masked-allowed token {tok}: {ctrl.get_error()}"
        if tok == eos_id:
            break
        emitted.append(tok)
        non_ff_streak += 1
        total_steps += 1

    # If loop ended while accepting, ensure we didn't get truncated mid-call.
    assert ctrl.is_accepting or ctrl.is_stopped, (
        f"Generation did not reach accepting state in {max_steps} steps: "
        f"{ll_tok.decode_str(emitted)!r}"
    )
    return ll_tok.decode_str(emitted), len(emitted), ff_total


# ---------------------------------------------------------------------------
# 1. Tokenizer Loading & Caching
# ---------------------------------------------------------------------------


def test_tokenizer_loading_and_caching(primary_tokenizer_source: tuple[Any, str]) -> None:
    src, label = primary_tokenizer_source
    eos = None if label != "synthetic-bpe" else src.token_to_id("<|endoftext|>")

    t0 = time.perf_counter()
    tok1 = ToolGrammarCompiler.get_ll_tokenizer(src, tokenizer_id=f"cache-check:{label}", eos_token=eos)
    first_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    tok2 = ToolGrammarCompiler.get_ll_tokenizer(src, tokenizer_id=f"cache-check:{label}", eos_token=eos)
    cached_ms = (time.perf_counter() - t1) * 1000.0

    assert tok1 is tok2, "LLTokenizer cache should return identical cached object"
    assert tok1.vocab_size > 256
    assert cached_ms < 2.0, f"Cache lookup unexpectedly slow: {cached_ms:.3f} ms"
    print(f"\n[tokenizer] {label} vocab={tok1.vocab_size} load={first_ms:.1f}ms cached={cached_ms:.4f}ms")

    # Also verify PreTrainedTokenizerFast loading when real Qwen3 directory is present.
    if isinstance(src, Path) and (src / "tokenizer.json").exists():
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        ll_from_hf = ToolGrammarCompiler.get_ll_tokenizer(hf_tok, tokenizer_id="cache-check:hf-fast")
        ll_from_hf_2 = ToolGrammarCompiler.get_ll_tokenizer(hf_tok, tokenizer_id="cache-check:hf-fast")
        assert ll_from_hf is ll_from_hf_2
        assert ll_from_hf.vocab_size == tok1.vocab_size


# ---------------------------------------------------------------------------
# 2. 50+ Tool Schemas in BOTH xml_atem and json -> 100% Parse & Schema Valid
# ---------------------------------------------------------------------------


def _build_extra_edge_schemas() -> list[tuple[str, str, list[dict[str, Any]], bool, bool]]:
    """Six additional tricky tool schemas pushing $defs/$ref, enums, dotted names, arrays, etc."""
    ref_tools = [
        {
            "type": "function",
            "function": {
                "name": "mcp.create-endpoint",
                "description": "Create endpoint using JSON Schema $defs/$ref",
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "HostPort": {
                            "type": "object",
                            "properties": {
                                "host": {"type": "string", "minLength": 1, "maxLength": 24},
                                "port": {"type": "integer", "minimum": 1, "maximum": 65535},
                            },
                            "required": ["host", "port"],
                            "additionalProperties": False,
                        }
                    },
                    "properties": {
                        "primary": {"$ref": "#/$defs/HostPort"},
                        "backup": {"$ref": "#/$defs/HostPort"},
                        "tls": {"type": "boolean"},
                    },
                    "required": ["primary", "tls"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    bounded_tools = [
        {
            "type": "function",
            "function": {
                "name": "score_candidate",
                "description": "Score with bounded enums, negative numbers, and nullable notes",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "delta": {"type": "number", "minimum": -10.0, "maximum": 10.0},
                        "rank": {"type": "integer", "minimum": -5, "maximum": 5},
                        "grade": {"type": "string", "enum": ["A", "B", "C"]},
                        "note": {"type": ["string", "null"], "maxLength": 16},
                    },
                    "required": ["delta", "rank", "grade", "note"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    return [
        ("extra_ref_xml", "xml_atem", ref_tools, False, True),
        ("extra_ref_json", "json", ref_tools, False, True),
        ("extra_bounded_xml", "xml_atem", bounded_tools, False, True),
        ("extra_bounded_json", "json", bounded_tools, False, True),
        ("extra_raw_obj_json", "json", bounded_tools, False, False),
        ("extra_raw_arr_json", "json", bounded_tools, True, False),
    ]


def test_56_schemas_100pct_parse_and_schema_validity(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Compile & constrained-sample 56 multi-tool schemas across xml_atem and json."""
    assert len(benchmark_suite) == 50

    # Check if Apple's muse_spark parser is available for cross-checking XML_ATEM!
    try:
        from mlx_lm.tool_parsers.muse_spark import parse_tool_call as apple_parse_xml
    except Exception:
        apple_parse_xml = None

    total_checked = 0
    parse_ok = 0
    schema_ok = 0
    xml_checked = 0
    json_checked = 0

    for idx, case in enumerate(benchmark_suite):
        ctrl = compiler.create_controller(
            case.tools,
            dialect=case.dialect,
            allow_parallel=case.allow_parallel,
            wrap_tags=case.wrap_tags,
            compact_json=True,
        )
        text, n_toks, n_ff = _constrained_sample_mlx(ctrl, seed=1000 + idx)
        parsed = parse_tool_calls(text, dialect=case.dialect, strict=True)
        assert len(parsed) >= 1, f"[{case.case_id}] Parse failed on: {text!r}"
        parse_ok += 1

        for call in parsed:
            ok, errs = validate_tool_call_schema(call, case.tools)
            assert ok, f"[{case.case_id}] Schema validation failed: {errs}\nText:\n{text}"
        schema_ok += 1

        if case.dialect == "xml_atem":
            xml_checked += 1
            if apple_parse_xml is not None:
                apple_out = apple_parse_xml(text)
                apple_list = apple_out if isinstance(apple_out, list) else [apple_out]
                assert len(apple_list) == len(parsed)
                for a, p in zip(apple_list, parsed):
                    assert a["name"] == p.name
                    assert a["arguments"] == p.arguments
        else:
            json_checked += 1
        total_checked += 1

    # Plus 6 extra edge schemas ($defs/$ref, dotted/hyphenated names, nullable, raw JSON)
    for e_idx, (eid, dialect, tools, parallel, wrap) in enumerate(_build_extra_edge_schemas()):
        ctrl = compiler.create_controller(
            tools,
            dialect=dialect,  # type: ignore[arg-type]
            allow_parallel=parallel,
            wrap_tags=wrap,
            compact_json=True,
        )
        text, _, _ = _constrained_sample_mlx(ctrl, seed=5000 + e_idx)
        parsed = parse_tool_calls(text, dialect=dialect, strict=True)  # type: ignore[arg-type]
        assert len(parsed) >= 1, f"[{eid}] Parse failed on: {text!r}"
        for call in parsed:
            ok, errs = validate_tool_call_schema(call, tools)
            assert ok, f"[{eid}] Schema failed: {errs}\nText:\n{text}"
        parse_ok += 1
        schema_ok += 1
        total_checked += 1

    assert total_checked == 56
    assert xml_checked == 25 and json_checked == 25
    assert parse_ok == total_checked, f"Expected 100% parse validity, got {parse_ok}/{total_checked}"
    assert schema_ok == total_checked, f"Expected 100% schema validity, got {schema_ok}/{total_checked}"
    print(f"\n[56-schema constrained MLX sampling] parse={parse_ok}/{total_checked} (100%), schema={schema_ok}/{total_checked} (100%)")


def test_synthetic_plain_tag_tokenizer_both_dialects(
    synthetic_compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Ensure non-special-token <tool_call> tokenizers compile and validate cleanly."""
    for case in (benchmark_suite[0], benchmark_suite[25]):
        ctrl = synthetic_compiler.create_controller(
            case.tools,
            dialect=case.dialect,
            allow_parallel=case.allow_parallel,
            wrap_tags=case.wrap_tags,
        )
        text, _, _ = _constrained_sample_mlx(ctrl, seed=77)
        parsed = parse_tool_calls(text, dialect=case.dialect, strict=True)
        assert len(parsed) >= 1
        for call in parsed:
            ok, errs = validate_tool_call_schema(call, case.tools)
            assert ok, f"Synthetic tokenizer schema failed: {errs}"


def test_xml_atem_unquoted_string_mode_and_parser_compat(compiler: ToolGrammarCompiler) -> None:
    """Verify parse_tool_calls accepts both JSON-quoted and raw unquoted XML_ATEM strings."""
    raw_muse_output = (
        "<atem:function_calls>\n"
        '<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">/workspace/sg/inference/sg_infer/config.py</atem:parameter>\n'
        '<atem:parameter name="start_line">10</atem:parameter>\n'
        "</atem:invoke>\n"
        '<atem:invoke name="search_files">\n'
        '<atem:parameter name="root">/workspace/sg</atem:parameter>\n'
        '<atem:parameter name="pattern">LLMatcher</atem:parameter>\n'
        '<atem:parameter name="case_sensitive">true</atem:parameter>\n'
        "</atem:invoke>\n"
        "</atem:function_calls>"
    )
    calls = parse_tool_calls(raw_muse_output, dialect="auto")
    assert len(calls) == 2
    assert calls[0].dialect == "xml_atem"
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "/workspace/sg/inference/sg_infer/config.py", "start_line": 10}
    assert calls[1].name == "search_files"
    assert calls[1].arguments == {"root": "/workspace/sg", "pattern": "LLMatcher", "case_sensitive": True}

    # Also verify compiling with xml_string_mode="unquoted"
    tools = build_default_benchmark_suite()[0].tools
    compiled = compiler.compile_xml_atem(tools, xml_string_mode="unquoted")
    assert compiled.dialect == "xml_atem"
    matcher = compiler.create_matcher(compiled)
    assert not matcher.is_error()


# ---------------------------------------------------------------------------
# 3. Jump-Forward Decoding >25% Token Savings on BOTH Dialects
# ---------------------------------------------------------------------------


def test_jump_forward_savings_above_25pct_both_dialects(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Verify get_forced_jump_tokens() skips >25% of tool tokens in 0 forward passes."""
    evaluator = DualMetricToolEvaluator()
    predictions: list[str] = []
    token_stats: list[tuple[int, int]] = []

    for case in benchmark_suite:
        tot_toks, ff_toks, replayed_text = evaluator.measure_jump_forward_replay(case, compiler)
        assert tot_toks > 0
        predictions.append(replayed_text)
        token_stats.append((tot_toks, ff_toks))

    summary, results = evaluator.evaluate_batch(benchmark_suite, predictions, token_stats)
    assert summary.parse_valid_rate == 1.0
    assert summary.schema_valid_rate == 1.0
    assert summary.semantic_exact_match_rate == 1.0

    xml_jf = summary.by_dialect["xml_atem"]["jump_forward_fraction"]
    json_jf = summary.by_dialect["json"]["jump_forward_fraction"]
    overall_jf = summary.jump_forward_fraction

    print(
        f"\n[jump-forward 50-case replay] "
        f"xml_atem={xml_jf*100:.1f}%, json={json_jf*100:.1f}%, overall={overall_jf*100:.1f}% "
        f"({summary.total_jump_forward_tokens}/{summary.total_tokens} tokens in 0 forward passes)"
    )

    assert xml_jf > 0.25, f"Expected >25% XML_ATEM jump-forward savings, got {xml_jf*100:.1f}%"
    assert json_jf > 0.25, f"Expected >25% JSON jump-forward savings, got {json_jf*100:.1f}%"
    assert overall_jf > 0.25, f"Expected >25% overall jump-forward savings, got {overall_jf*100:.1f}%"


# ---------------------------------------------------------------------------
# 4. O(1) Speculative Rollback + Draft Masks + Padded Vocab Size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dialect", ["xml_atem", "json"])
def test_speculative_rollback_restores_exact_state(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
    dialect: str,
) -> None:
    """Verify rollback(n) restores bit-exact matcher & MLX mask state for speculative decoding."""
    case = next(c for c in benchmark_suite if c.dialect == dialect and c.category == "nested_object")
    ctrl = compiler.create_controller(case.tools, dialect=case.dialect, allow_parallel=False)

    # Initial jump-forward + checkpoint 0
    ff0 = ctrl.get_forced_jump_tokens(consume=True)
    assert len(ff0) > 0
    mask_cp0 = ctrl.compute_mask_mlx()
    mx.eval(mask_cp0)

    # Pick valid token sequence from ground truth replay to simulate speculative draft
    evaluator = DualMetricToolEvaluator()
    gt = evaluator.format_ground_truth(case)
    prefix = compiler.ll_tokenizer.decode_str(ff0)
    assert gt.startswith(prefix)
    rest = gt[len(prefix) :]
    draft_toks: list[int] = []
    cur = rest
    for _ in range(6):
        if not cur:
            break
        cand = compiler.ll_tokenizer.tokenize_str(cur, parse_special=True)
        chosen = None
        if cand and ctrl.validate_tokens([cand[0]]) == 1:
            chosen = cand[0]
        else:
            for cut in range(min(len(cur), 12), 0, -1):
                c2 = compiler.ll_tokenizer.tokenize_str(cur[:cut], parse_special=True)
                if c2 and ctrl.validate_tokens([c2[0]]) == 1:
                    chosen = c2[0]
                    break
        assert chosen is not None
        assert ctrl.consume_token(chosen)
        draft_toks.append(chosen)
        cur = cur[len(compiler.ll_tokenizer.decode_str([chosen])) :]

    assert len(draft_toks) >= 4
    # Capture intermediate mask after 2 tokens by rolling back len-2
    n_drop_partial = len(draft_toks) - 2
    assert ctrl.rollback(n_drop_partial)
    mask_after_2_first = ctrl.compute_mask_mlx()
    mx.eval(mask_after_2_first)

    # Roll back the remaining 2 tokens -> must match cp0 bit-for-bit!
    assert ctrl.rollback(2)
    mask_cp0_restored = ctrl.compute_mask_mlx()
    mx.eval(mask_cp0_restored)
    assert bool(mx.array_equal(mask_cp0, mask_cp0_restored).item()), "Full rollback mismatch!"

    # Verify compute_speculative_masks_mlx computes all K+1 masks without mutating state
    spec_masks = ctrl.compute_speculative_masks_mlx(draft_toks[:3])
    mx.eval(spec_masks)
    assert spec_masks.shape == (4, ctrl.vocab_size)
    assert bool(mx.array_equal(spec_masks[0], mask_cp0).item())
    # Re-advance 2 tokens -> must match mask_after_2_first AND spec_masks[2]!
    assert ctrl.consume_tokens(draft_toks[:2])
    mask_after_2_second = ctrl.compute_mask_mlx()
    mx.eval(mask_after_2_second)
    assert bool(mx.array_equal(mask_after_2_first, mask_after_2_second).item())
    assert bool(mx.array_equal(spec_masks[2], mask_after_2_second).item())


def test_apply_mask_shapes_dtypes_and_padded_vocab(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Verify apply_mask & compute_mask_mlx handle 1D/2D/3D, fp16/bf16/fp32, and padded lm_head."""
    case = benchmark_suite[0]
    ctrl = compiler.create_controller(case.tools, dialect="xml_atem")
    padded_v = ctrl.vocab_size + 267  # Matches Qwen3 padded lm_head (151669 -> 151936)

    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        mask_1d = ctrl.compute_mask_mlx(vocab_size=padded_v, dtype=dtype)
        mx.eval(mask_1d)
        assert mask_1d.shape == (padded_v,)
        assert mask_1d.dtype == dtype
        # All padded slots beyond tokenizer.vocab_size MUST be -inf!
        padded_slice = mask_1d[ctrl.vocab_size :]
        assert bool(mx.all(mx.isneginf(padded_slice)).item())

        # 1D, 2D, 3D logits
        for shape in ((padded_v,), (2, padded_v), (1, 3, padded_v)):
            logits = mx.ones(shape, dtype=dtype)
            out = ctrl.apply_mask(logits)
            mx.eval(out)
            assert out.shape == shape
            assert out.dtype == dtype
            # Allowed tokens retain 1.0, padded tokens become -inf
            last_row = out if out.ndim == 1 else (out[0] if out.ndim == 2 else out[0, -1])
            assert bool(mx.all(mx.isneginf(last_row[ctrl.vocab_size :])).item())
            assert bool(mx.any(last_row[: ctrl.vocab_size] == 1.0).item())


# ---------------------------------------------------------------------------
# 5. LazyToolGrammarController: Zero Mask Cost During <think>/<thought>
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dialect,reasoning_open,reasoning_close,open_tag",
    [
        ("xml_atem", "<think>", "</think>", "<atem:function_calls>"),
        ("json", "<think>", "</think>", "<tool_call>"),
        ("xml_atem", "<thought>", "</thought>", "<atem:function_calls>"),
        ("json", "<thought>", "</thought>", "<tool_call>"),
    ],
)
def test_lazy_controller_zero_cost_reasoning_and_immediate_activation(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
    dialect: str,
    reasoning_open: str,
    reasoning_close: str,
    open_tag: str,
) -> None:
    """Verify 0 mask calls during reasoning + immediate activation on open_tag + deactivation on close."""
    case = next(c for c in benchmark_suite if c.dialect == dialect and c.category == "file_path")
    lazy = compiler.create_lazy_controller(case.tools, dialect=case.dialect, allow_parallel=False)
    ll_tok = compiler.ll_tokenizer
    dummy_logits = mx.zeros((ll_tok.vocab_size,), dtype=mx.float32)

    # Reasoning mentions BOTH tags inside <think>...</think> — must NOT prematurely trigger!
    preamble = (
        f"{reasoning_open}I should check config.py. I will emit {open_tag} next.{reasoning_close}\n"
        "Let me read that file now.\n"
    )
    pre_toks = ll_tok.tokenize_str(preamble, parse_special=True)
    for t in pre_toks:
        assert not lazy.is_active
        assert lazy.compute_mask_mlx() is None
        passed = lazy.apply_mask(dummy_logits)
        assert passed is dummy_logits
        assert lazy.get_forced_jump_tokens() == []
        assert lazy.consume_token(t)

    assert lazy.mask_calls == 0, "Zero mask calls allowed during reasoning & free-form text!"
    assert lazy.total_mask_ms == 0.0
    assert lazy.activations == 0
    assert not lazy.is_active

    # Emit opening tool delimiter -> MUST activate immediately!
    trig_toks = ll_tok.tokenize_str(open_tag, parse_special=True)
    assert lazy.consume_tokens(trig_toks)
    assert lazy.is_active, f"Lazy controller did not activate on {open_tag!r}"
    assert lazy.activations == 1

    # Complete the tool call using Jump-Forward + MLX masked sampling
    emitted: list[int] = list(pre_toks) + list(trig_toks)
    rng = np.random.default_rng(123)
    non_ff = 0
    close_hint = [ll_tok.tokenize_str(s, parse_special=True)[0] for s in ('"', "}", "]", "a", "/", "1")]
    for _ in range(120):
        if not lazy.is_active:
            break
        ff = lazy.get_forced_jump_tokens(consume=True)
        if ff:
            emitted.extend(ff)
            non_ff = 0
            continue
        base = rng.standard_normal(ll_tok.vocab_size).astype(np.float32)
        if non_ff >= 2:
            for tid in close_hint:
                base[tid] += 6.0
        masked = lazy.apply_mask(mx.array(base))
        tok = int(mx.argmax(masked).item())
        assert lazy.consume_token(tok)
        emitted.append(tok)
        non_ff += 1

    # Must have deactivated cleanly upon closing tag!
    assert not lazy.is_active, "Lazy controller did not deactivate after closing tool tag!"
    assert lazy.deactivations == 1
    assert lazy.mask_calls > 0
    assert lazy.jump_forward_tokens_saved > 0

    # Trailing prose after closing tag must again incur ZERO mask calls!
    calls_before_trailing = lazy.mask_calls
    for t in ll_tok.tokenize_str("\nWaiting for tool output.", parse_special=True):
        assert lazy.compute_mask_mlx() is None
        assert lazy.consume_token(t)
    assert lazy.mask_calls == calls_before_trailing

    # Full output parses cleanly (stripping <think>/<thought>) and passes schema validation!
    full_text = ll_tok.decode_str(emitted)
    parsed = parse_tool_calls(full_text, dialect=case.dialect, strict=True)
    assert len(parsed) == 1
    ok, errs = validate_tool_call_schema(parsed[0], case.tools)
    assert ok, f"Lazy-constrained call failed schema: {errs}\n{full_text}"

    # Verify rollback across deactivation + activation boundaries!
    # Roll back trailing prose + entire tool call back into unconstrained mode:
    n_tail = len(ll_tok.tokenize_str("\nWaiting for tool output.", parse_special=True))
    assert lazy.rollback(n_tail)
    assert not lazy.is_active
    # Rolling back 1 token inside the completed tool call restores active=True!
    assert lazy.rollback(1)
    assert lazy.is_active
    # Rolling back the rest of the tool call + trigger returns cleanly to inactive!
    remaining_active_steps = len(emitted) - len(pre_toks) - 1
    assert lazy.rollback(remaining_active_steps)
    assert not lazy.is_active
    assert lazy.activations == 0


def test_parallel_multi_invoke_and_multi_block_lazy_and_bpe_newline_trigger(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Verify multi-call parallel XML_ATEM/JSON, multi-block lazy activation, and BPE 'calls>\\n'."""
    ll_tok = compiler.ll_tokenizer
    evaluator = DualMetricToolEvaluator()

    # 1. Multi-invoke XML_ATEM (2 invokes) + multi-<tool_call> JSON (2 blocks) + raw JSON array
    for case_id in ("xml_atem_23_parallel", "xml_atem_25_parallel", "json_24_parallel", "json_23_parallel"):
        case = next(c for c in benchmark_suite if c.case_id == case_id)
        tot, ff, text = evaluator.measure_jump_forward_replay(case, compiler)
        calls = parse_tool_calls(text, dialect=case.dialect, strict=True)
        assert len(calls) == len(case.expected_calls) >= 2
        for call in calls:
            ok, errs = validate_tool_call_schema(call, case.tools)
            assert ok, f"{case_id} parallel schema failed: {errs}"
        assert ff / tot > 0.25, f"{case_id} parallel jump-forward too low: {ff}/{tot}"

    # 2. Purely uniform random MLX sampling (ZERO delimiter bias!) on bounded schemas
    bounded_tools = _build_extra_edge_schemas()[2][2]
    for dialect in ("xml_atem", "json"):
        ctrl = compiler.create_controller(bounded_tools, dialect=dialect, allow_parallel=False)  # type: ignore[arg-type]
        rng = np.random.default_rng(2026 if dialect == "xml_atem" else 2027)
        toks: list[int] = []
        for _ in range(250):
            if ctrl.is_stopped:
                break
            ff = ctrl.get_forced_jump_tokens(consume=True)
            if ff:
                toks.extend(ff)
                continue
            logits = mx.array(rng.standard_normal(ll_tok.vocab_size).astype(np.float32))
            masked = ctrl.apply_mask(logits)
            t = int(mx.argmax(masked).item())
            assert ctrl.consume_token(t)
            if t == ll_tok.eos_token:
                break
            toks.append(t)
        out_text = ll_tok.decode_str(toks)
        calls = parse_tool_calls(out_text, dialect=dialect, strict=True)  # type: ignore[arg-type]
        assert len(calls) == 1
        ok, errs = validate_tool_call_schema(calls[0], bounded_tools)
        assert ok, f"Uniform random {dialect} failed schema: {errs}\n{out_text}"

    # 3. Multi-block LazyToolGrammarController + BPE-merged trailing newline after <atem:function_calls>\n
    fs_tools = benchmark_suite[0].tools
    lazy_xml = compiler.create_lazy_controller(fs_tools, dialect="xml_atem", allow_parallel=False)
    # Tokenize "<atem:function_calls>\n" together so BPE may merge ">\n" into one token!
    trig_with_nl = ll_tok.tokenize_str("<atem:function_calls>\n", parse_special=True)
    assert lazy_xml.consume_tokens(trig_with_nl)
    assert lazy_xml.is_active
    ff_after = lazy_xml.get_forced_jump_tokens(consume=True)
    assert len(ff_after) > 0
    assert "<atem:invoke name" in ll_tok.decode_str(ff_after)

    # Multi-block Hermes <tool_call> in a single LazyToolGrammarController session
    lazy_json = compiler.create_lazy_controller(fs_tools, dialect="json", allow_parallel=False)
    two_blocks = (
        '<think>Need two reads.</think>\n'
        '<tool_call>\n{"name":"read_file","arguments":{"path":"a.py"}}\n</tool_call>\n'
        '<tool_call>\n{"name":"read_file","arguments":{"path":"b.py"}}\n</tool_call>\nDone.'
    )
    assert lazy_json.consume_tokens(ll_tok.tokenize_str(two_blocks, parse_special=True))
    assert not lazy_json.is_active
    assert lazy_json.activations == 2
    assert lazy_json.deactivations == 2
    parsed_two = parse_tool_calls(two_blocks, dialect="json", strict=True)
    assert [c.arguments["path"] for c in parsed_two] == ["a.py", "b.py"]


# ---------------------------------------------------------------------------
# 6. Dual-Metric Evaluator (01-calls Discipline)
# ---------------------------------------------------------------------------


def test_dual_metric_evaluator_separates_parse_schema_and_semantics(
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Verify evaluator strictly separates parse validity, schema validity, and semantic EM."""
    evaluator = DualMetricToolEvaluator()
    subset = benchmark_suite[:10]

    # (A) Oracle predictions -> 100% parse, 100% schema, 100% semantic EM
    oracle_preds = [evaluator.format_ground_truth(c) for c in subset]
    summary_ok, _ = evaluator.evaluate_batch(subset, oracle_preds)
    assert summary_ok.parse_valid_rate == 1.0
    assert summary_ok.schema_valid_rate == 1.0
    assert summary_ok.semantic_exact_match_rate == 1.0
    assert summary_ok.failure_breakdown == {"exact_match": 10}

    # (B) Silent semantic degradation: valid XML/JSON + 100% schema-valid, WRONG argument values!
    wrong_value_preds: list[str] = []
    for c in subset:
        mutated_calls = json.loads(json.dumps(c.expected_calls))
        args = mutated_calls[0]["arguments"]
        # Perturb one string or integer value while keeping schema 100% valid
        for k, v in args.items():
            if isinstance(v, str) and k not in ("region", "encoding", "mode", "aggregation", "method"):
                args[k] = v + "_WRONG"
                break
            if isinstance(v, int) and not isinstance(v, bool):
                args[k] = v + 1
                break
        fake_case = BenchmarkCase(
            case_id=c.case_id,
            category=c.category,
            dialect=c.dialect,
            prompt=c.prompt,
            tools=c.tools,
            expected_calls=mutated_calls,
            allow_parallel=c.allow_parallel,
            wrap_tags=c.wrap_tags,
        )
        wrong_value_preds.append(evaluator.format_ground_truth(fake_case))

    summary_deg, _ = evaluator.evaluate_batch(subset, wrong_value_preds)
    assert summary_deg.parse_valid_rate == 1.0
    assert summary_deg.schema_valid_rate == 1.0
    assert summary_deg.semantic_exact_match_rate == 0.0, (
        "Evaluator MUST NOT let 100% grammar/schema validity hide wrong semantic values!"
    )
    assert summary_deg.failure_breakdown == {"wrong_values": 10}

    # (C) 01-calls strict vs one-fence Markdown contrast on raw JSON case
    raw_json_case = next(c for c in benchmark_suite if c.dialect == "json" and not c.wrap_tags)
    fenced = "```json\n" + evaluator.format_ground_truth(raw_json_case) + "\n```"
    r_strict = evaluator.evaluate_case(raw_json_case, fenced, allow_code_fence=False)
    r_fence = evaluator.evaluate_case(raw_json_case, fenced, allow_code_fence=True)
    assert not r_strict.parse_valid and r_strict.failure_category == "parse_error"
    assert r_fence.parse_valid and r_fence.schema_valid and r_fence.semantic_exact_match

    # (D) Strict typing: bool != int, duplicate JSON keys rejected, wrong_fields vs wrong_tool
    num_case = next(c for c in benchmark_suite if c.dialect == "json" and c.category == "number_boolean")
    bad_bool_as_int = (
        '<tool_call>\n{"name":"rollback_release","arguments":'
        '{"service":"api-gw","revision":true,"dry_run":true}}\n</tool_call>'
    )
    r_bool = evaluator.evaluate_case(num_case, bad_bool_as_int)
    assert r_bool.parse_valid is True
    assert r_bool.schema_valid is False
    assert r_bool.semantic_exact_match is False
    assert r_bool.failure_category == "schema_error"

    dup_keys = (
        '<tool_call>\n{"name":"rollback_release","arguments":'
        '{"service":"a","service":"b","revision":17,"dry_run":true}}\n</tool_call>'
    )
    r_dup = evaluator.evaluate_case(num_case, dup_keys)
    assert r_dup.parse_valid is False

    # Missing optional param ("reason") -> schema-valid, wrong_fields
    missing_opt = (
        '<tool_call>\n{"name":"rollback_release","arguments":'
        '{"service":"api-gw","revision":17,"dry_run":true}}\n</tool_call>'
    )
    r_fields = evaluator.evaluate_case(num_case, missing_opt)
    assert r_fields.parse_valid and r_fields.schema_valid and not r_fields.semantic_exact_match
    assert r_fields.failure_category == "wrong_fields"


# ---------------------------------------------------------------------------
# 7. Per-Token Mask Latency Microbenchmark (us/tok)
# ---------------------------------------------------------------------------


def test_mask_latency_benchmark_microseconds(
    compiler: ToolGrammarCompiler,
    benchmark_suite: list[BenchmarkCase],
) -> None:
    """Measure per-token LLGuidance bitmask + MLX apply_mask latency in microseconds."""
    case_xml = next(c for c in benchmark_suite if c.dialect == "xml_atem" and c.category == "nested_object")
    case_json = next(c for c in benchmark_suite if c.dialect == "json" and c.category == "nested_object")

    logits = mx.random.normal((1, compiler.ll_tokenizer.vocab_size), dtype=mx.float32)
    mx.eval(logits)

    results_us: dict[str, dict[str, float]] = {}
    n_iters = 200

    for label, case in (("xml_atem", case_xml), ("json", case_json)):
        ctrl = compiler.create_controller(case.tools, dialect=case.dialect)
        # Warmup Metal kernel & llguidance lexer caches
        for _ in range(10):
            mx.eval(ctrl.apply_mask(logits))
            mx.eval(ctrl.compute_mask_mlx())

        # 1) Pure llguidance Rust bitmask fill
        t0 = time.perf_counter()
        for _ in range(n_iters):
            ctrl.compute_bitmask_np()
        bitmask_us = (time.perf_counter() - t0) / n_iters * 1e6

        # 2) Pipelined async MLX apply_mask (typical decode loop before final token eval)
        t0 = time.perf_counter()
        out = logits
        for _ in range(n_iters):
            out = ctrl.apply_mask(logits)
        mx.eval(out)
        pipelined_apply_us = (time.perf_counter() - t0) / n_iters * 1e6

        # 3) Synchronous fill + compute_mask_mlx + GPU eval per token
        t0 = time.perf_counter()
        for _ in range(n_iters):
            m = ctrl.compute_mask_mlx()
            mx.eval(m)
        sync_mask_us = (time.perf_counter() - t0) / n_iters * 1e6

        # 4) Synchronous fill + apply_mask + GPU eval per token
        t0 = time.perf_counter()
        for _ in range(n_iters):
            o = ctrl.apply_mask(logits)
            mx.eval(o)
        sync_apply_us = (time.perf_counter() - t0) / n_iters * 1e6

        results_us[label] = {
            "bitmask_us": bitmask_us,
            "pipelined_apply_us": pipelined_apply_us,
            "sync_mask_us": sync_mask_us,
            "sync_apply_us": sync_apply_us,
        }

        assert bitmask_us < 500.0, f"{label} bitmask too slow: {bitmask_us:.1f} us/tok"
        assert sync_apply_us < 2000.0, f"{label} sync apply_mask too slow: {sync_apply_us:.1f} us/tok"

    print(
        "\n[mask latency benchmark] "
        + " | ".join(
            f"{k}: bitmask={v['bitmask_us']:.1f}us, pipelined_mlx={v['pipelined_apply_us']:.1f}us, "
            f"sync_mask={v['sync_mask_us']:.1f}us, sync_apply={v['sync_apply_us']:.1f}us"
            for k, v in results_us.items()
        )
    )
