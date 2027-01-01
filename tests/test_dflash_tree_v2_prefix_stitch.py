"""Regression tests for DFlash-Tree v2 multi-turn KV prefix tap stitching."""

from __future__ import annotations

import numpy as np

from sg_infer.engine.speculative.dflash_tree_v2_mlx import DFlashTreeV2NativeSpecDecoder


def _make_stub_decoder(max_draft_ctx: int = 512) -> DFlashTreeV2NativeSpecDecoder:
    dec = object.__new__(DFlashTreeV2NativeSpecDecoder)
    dec.max_draft_ctx = max_draft_ctx
    dec._tail_taps_start = 0
    dec._tail_taps_np = None
    dec._tail_token_ids = []
    return dec


def _taps(start: int, count: int, width: int = 8) -> np.ndarray:
    rows = np.arange(start, start + count, dtype=np.float16).reshape(count, 1)
    return np.repeat(rows, width, axis=1)


def test_prefix_stitch_refuses_gap_and_matches_next_tok_seq_length() -> None:
    """Exact regression for (1,460,1024) vs (1,512,1024) when cached_tokens skips past _tail_taps."""
    dec = _make_stub_decoder(max_draft_ctx=512)
    # Previous turn only cached prefill taps [488, 1000) (512 rows), missing 52 decode tokens [1000, 1052).
    prev_tokens = list(range(488, 1000))
    dec._commit_tail_taps(488, [_taps(488, 512)], prev_tokens)

    # Next turn reuses 1052 KV tokens and prefills 98 new tokens -> prompt_len = 1150.
    prompt_ids = list(range(0, 1150))
    new_taps = _taps(1052, 98)
    p_taps, taps_start = dec._stitch_prefill_taps(prompt_ids, new_taps, cached_tokens=1052)

    next_tok_seq = list(prompt_ids[taps_start + 1 :]) + [9999]
    assert taps_start == 1052
    assert p_taps.shape == (98, 8)
    assert len(next_tok_seq) == int(p_taps.shape[0])


def test_prefix_stitch_preserves_full_512_window_when_decode_taps_committed() -> None:
    """Committing verified decode taps keeps multi-turn prefix stitching strictly contiguous."""
    dec = _make_stub_decoder(max_draft_ctx=512)
    dec._commit_tail_taps(
        488,
        [_taps(488, 512), _taps(1000, 52)],
        list(range(488, 1052)),
    )
    assert dec._tail_taps_start == 540
    assert dec._tail_taps_np is not None
    assert dec._tail_taps_np.shape == (512, 8)

    prompt_ids = list(range(0, 1150))
    new_taps = _taps(1052, 98)
    p_taps, taps_start = dec._stitch_prefill_taps(prompt_ids, new_taps, cached_tokens=1052)

    next_tok_seq = list(prompt_ids[taps_start + 1 :]) + [9999]
    assert taps_start == 638
    assert p_taps.shape == (512, 8)
    assert len(next_tok_seq) == 512
    assert float(p_taps[0, 0]) == 638.0
    assert float(p_taps[-1, 0]) == 1149.0


def test_prefix_stitch_handles_earlier_rollback_and_rejects_mismatched_tokens() -> None:
    """Supports KV rollback (e.g. stripped thoughts) and refuses stale tokens from another branch."""
    dec = _make_stub_decoder(max_draft_ctx=512)
    dec._commit_tail_taps(540, [_taps(540, 512)], list(range(540, 1052)))

    # Rollback to pos 900 with exact matching prefix tokens [540, 900) + 120 new tokens [900, 1020)
    prompt_rollback = list(range(0, 900)) + [5000 + i for i in range(120)]
    p_taps, taps_start = dec._stitch_prefill_taps(
        prompt_rollback, _taps(900, 120), cached_tokens=900
    )
    assert taps_start == 540
    assert p_taps.shape == (480, 8)
    assert len(prompt_rollback[taps_start + 1 :]) + 1 == 480

    # Different branch with mismatched token IDs in [540, 900) must NOT stitch stale taps!
    prompt_divergent = [70000 + i for i in range(1020)]
    p_taps_div, taps_start_div = dec._stitch_prefill_taps(
        prompt_divergent, _taps(900, 120), cached_tokens=900
    )
    assert taps_start_div == 900
    assert p_taps_div.shape == (120, 8)
    assert len(prompt_divergent[taps_start_div + 1 :]) + 1 == 120
