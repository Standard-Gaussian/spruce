"""Unit & bit-exact integration tests for macOS `F_NOCACHE` NVMe cold session persistence."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import qwen3

from sg_infer.engine.native_metal import NativeMetalEngine
from sg_infer.server.nvme_session_store import (
    _F_NOCACHE,
    NVMeSessionStore,
    SessionCompatibilityError,
    SessionCorruptedError,
)


def _mini_engine(*, kv_mode: str = "fp16", seed: int = 13) -> NativeMetalEngine:
    mx.random.seed(seed)
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = qwen3.Model(args)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return NativeMetalEngine.from_mlx_model(
        model,
        max_seq_len=512,
        head_mode="q4_argmax",
        kv_mode=kv_mode,
        kivi_n_sinks=4,
        kivi_residual_window=64,
    )


def test_f_nocache_invoked_on_write_and_read(tmp_path: Path) -> None:
    store = NVMeSessionStore(tmp_path / "sessions")
    calls: list[tuple[int, int]] = []
    real_fcntl = __import__("fcntl").fcntl

    def _spy(fd: int, cmd: int, arg: int = 0) -> int:
        calls.append((cmd, arg))
        return real_fcntl(fd, cmd, arg)

    with mock.patch("sg_infer.server.nvme_session_store.fcntl.fcntl", side_effect=_spy):
        store.save_mlx_session(
            "sess_nocache",
            [mx.ones((2, 4), dtype=mx.float16)],
            [1, 2, 3],
            model_id="test-model",
        )
        tree, res = store.load_mlx_session("sess_nocache", model_id="test-model")
        assert res.n_tokens == 3
        assert len(tree) == 1
    assert calls.count((_F_NOCACHE, 1)) >= 2


@pytest.mark.parametrize("kv_mode", ["fp16", "kivi_q4"])
def test_native_metal_save_reset_cold_load_bit_exact(tmp_path: Path, kv_mode: str) -> None:
    store = NVMeSessionStore(tmp_path / f"native_{kv_mode}")
    eng = _mini_engine(kv_mode=kv_mode, seed=42)
    try:
        prefix = [((i * 17 + 11) % 250) + 1 for i in range(80)]
        eng.reset_kv()
        first_tok, _ = eng.prefill(prefix, return_logits=False)
        meta = store.save_native_session("repo_a", eng, prefix, model_id="mini-qwen3")
        assert meta.n_tokens == len(prefix)
        assert meta.payload_bytes > 0

        # Reference continuation without resetting
        ref_toks: list[int] = []
        ref_logits: list[np.ndarray] = []
        cur = first_tok
        for _ in range(5):
            nxt, lg = eng.decode_step(cur, return_logits=True)
            ref_toks.append(nxt)
            assert lg is not None
            ref_logits.append(lg.copy())
            cur = nxt

        # Wipe Metal KV completely, cold-restore from NVMe (F_NOCACHE), continue decoding!
        eng.reset_kv()
        assert eng.kv_len == 0
        res = store.load_native_session("repo_a", eng, model_id="mini-qwen3")
        assert res.n_tokens == len(prefix)
        assert eng.kv_len == len(prefix)
        assert res.token_ids == tuple(prefix)

        got_toks: list[int] = []
        cur = first_tok
        for step in range(5):
            nxt, lg = eng.decode_step(cur, return_logits=True)
            got_toks.append(nxt)
            assert lg is not None
            assert np.array_equal(lg, ref_logits[step]), f"Logit mismatch at step {step} ({kv_mode})"
            cur = nxt
        assert got_toks == ref_toks
    finally:
        eng.close()


def test_mlx_cache_tree_roundtrip_all_dtypes(tmp_path: Path) -> None:
    store = NVMeSessionStore(tmp_path / "mlx_trees")
    mx.random.seed(5)
    tree = [
        (
            mx.random.normal((1, 2, 12, 16)).astype(mx.float16),
            mx.random.normal((1, 2, 12, 16)).astype(mx.bfloat16),
        ),
        {
            "codes": mx.array([[1, 2, 3, 4]], dtype=mx.uint32),
            "q_i8": mx.array([-127, 0, 127], dtype=mx.int8),
            "scales": mx.array([0.125, 1.5], dtype=mx.float32),
            "offset": 12,
            "empty": None,
        },
    ]
    store.save_mlx_session("tree_1", tree, list(range(12)), model_id="qwen-test", kv_mode="kivi_q4")
    restored, res = store.load_mlx_session("tree_1", model_id="qwen-test", kv_mode="kivi_q4")
    assert res.n_tokens == 12
    assert restored[0][0].dtype == mx.float16
    assert restored[0][1].dtype == mx.bfloat16
    assert np.array_equal(np.asarray(restored[0][0]), np.asarray(tree[0][0]))
    assert np.array_equal(
        np.asarray(restored[0][1].view(mx.uint16)), np.asarray(tree[0][1].view(mx.uint16))
    )
    assert np.array_equal(np.asarray(restored[1]["codes"]), np.asarray(tree[1]["codes"]))
    assert np.array_equal(np.asarray(restored[1]["q_i8"]), np.asarray(tree[1]["q_i8"]))
    assert restored[1]["offset"] == 12 and restored[1]["empty"] is None


def test_compatibility_corruption_and_lru_eviction(tmp_path: Path) -> None:
    store = NVMeSessionStore(tmp_path / "guards", max_disk_bytes=12000)
    arr = mx.ones((64, 64), dtype=mx.float16)  # 8192 B payload
    store.save_mlx_session("s1", arr, [1, 2], model_id="mA", kv_mode="fp16", adapter_slot=0)

    # Compatibility gates
    with pytest.raises(SessionCompatibilityError):
        store.load_mlx_session("s1", model_id="mB", kv_mode="fp16", adapter_slot=0)
    with pytest.raises(SessionCompatibilityError):
        store.load_mlx_session("s1", model_id="mA", kv_mode="kivi_q4", adapter_slot=0)
    with pytest.raises(SessionCompatibilityError):
        store.load_mlx_session("s1", model_id="mA", kv_mode="fp16", adapter_slot=1)

    # Path traversal guard
    for bad in ("../escape", "a/b", "", ".."):
        with pytest.raises(ValueError):
            store.get_metadata(bad)

    # SHA-256 corruption catch
    p1 = tmp_path / "guards" / "s1.sgkv"
    raw = bytearray(p1.read_bytes())
    raw[-1] ^= 0x01
    p1.write_bytes(raw)
    with pytest.raises(SessionCorruptedError):
        store.load_mlx_session("s1", model_id="mA", kv_mode="fp16", adapter_slot=0)
    store.delete_session("s1")

    # LRU disk quota eviction
    store.save_mlx_session("old", arr, [1], model_id="mA")
    os.utime(tmp_path / "guards" / "old.sgkv", (time.time() - 100, time.time() - 100))
    store.save_mlx_session("new", arr, [2], model_id="mA")
    st = store.stats()
    assert st.evictions >= 1
    assert st.session_count == 1
    assert [m.session_id for m in store.list_sessions()] == ["new"]
