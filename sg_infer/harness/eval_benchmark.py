"""Real-Repo Live Autonomous Software Engineering Benchmark for ``sg-harness`` + ``sg-infer``.

Battle-tests the co-designed Apple Silicon local agent harness (``SGAgent``, ``ToolRegistry``,
``PrefixLockedSession``, ``BoundedMemoryStore``, ``SkillLibrary``, ``AdaptiveEffortRouter``,
``SpeculativeToolPrefetcher``, and concurrent ``spawn_read_only_subagents``) against a live
in-process ``MLXLocalBackend`` FastAPI server (``StreamingASGITransport``) driven by real local
Apple Silicon MLX models (zero mock responses!).

Four isolated temporary git workspaces, each graded by real ``pytest`` execution or exact
codebase ground-truth assertions:
  1. ``fix_bug_and_verify`` — Autonomous bug hunt & surgical ``edit_file`` fix in ``stats_lib.py``,
     verified by real ``pytest -q`` exit code 0.
  2. ``multi_file_prefetch_qa`` — 6-module codebase investigation testing ``glob_files`` /
     ``grep_search`` / parallel ``read_file`` batching, mid-stream read-only prefetch hits,
     and exact factual citations (files, functions, constants).
  3. ``implement_feature_tdd`` — Test-driven implementation of ``RingBuffer`` in ``ring_buffer.py``
     against 8 failing ``pytest`` unit tests, exercising ``AdaptiveEffortRouter`` escalation
     on test failure and verified by real ``pytest -q`` exit code 0.
  4. ``parallel_subagent_audit`` — Concurrent 3-way forked read-only subagent research via
     ``spawn_read_only_subagents``, verifying >70% Turn-1 shared-prefix cache reuse across
     children, zero mutating calls allowed, workspace immutability, and accurate synthesis.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx.utils import tree_flatten

from sg_infer.bench.telemetry import model_parameter_bytes
from sg_infer.config import (
    DEFAULT_RESULTS_DIR,
    EngineConfig,
    detect_hardware,
    resolve_local_model,
)
from sg_infer.engine.grammar.evaluator import validate_tool_call_schema
from sg_infer.harness.agent_loop import (
    AdaptiveEffortRouter,
    AgentRunResult,
    SGAgent,
    TurnTelemetry,
)
from sg_infer.harness.memory_skills import BoundedMemoryStore, SkillLibrary
from sg_infer.harness.prefix_context import PrefixLockedSession
from sg_infer.harness.tools import ToolPolicy, ToolRegistry
from sg_infer.server.app import MLXLocalBackend, create_app
from sg_infer.server.prefix_cache import RadixPrefixCache
from sg_infer.server.spec_tool_prefetch import (
    MUTATING_TOOL_DENYLIST,
    SpeculativeToolPrefetcher,
)
from sg_infer.types import ToolCallResult

DEFAULT_EVAL_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"

TASK_IDS: tuple[str, ...] = (
    "fix_bug_and_verify",
    "multi_file_prefetch_qa",
    "implement_feature_tdd",
    "parallel_subagent_audit",
)

HARNESS_EVAL_SYSTEM_PROMPT: str = (
    "You are SG-Harness, an autonomous Apple Silicon local software engineering agent.\n\n"
    "Core Engineering Protocol:\n"
    "1. Always inspect the workspace with read-only tools (`list_dir`, `glob_files`, "
    "`grep_search`, `read_file`, `stat_path`) before modifying code or answering factual questions.\n"
    "2. All file and directory paths MUST be workspace-relative: use `.` for the workspace root "
    "and relative filenames such as `README.md`, `stats_lib.py`, or `billing.py` (NEVER pass `/` "
    "or external absolute paths).\n"
    "3. When reading multiple independent files, batch multiple `read_file` tool calls in the "
    "same assistant turn so read-only speculative prefetching overlaps I/O with generation.\n"
    "4. When calling `edit_file`, copy exact source lines WITHOUT the line-number prefixes "
    "(`12: `) shown by `read_file`. For rewriting an entire file or multiple stub methods at once, "
    "`write_file` is also permitted.\n"
    "5. Always verify bug fixes and feature implementations by running `pytest -q` via `run_shell`. "
    "If any test fails, diagnose the exact failure traceback, update the code, and re-run `pytest -q` "
    "until it exits with code 0.\n"
    "6. Emit strictly valid JSON objects matching each tool's parameter schema.\n"
    "7. Keep final answers concise, exact, and grounded strictly in verified file contents and "
    "tool outputs (citing exact file names, symbol names, and numeric constants)."
)

# Deterministic natural parameter ordering aligned with LLM autoregressive priors AND
# llguidance `%json` schema property ordering (avoids alphabetical key-order traps such as
# `replacement` before `target` in `edit_file`, `content` before `path` in `write_file`,
# or `max_entries` before `path` in `list_dir` while staying 100% deterministic for RadixPrefixCache).
_NATURAL_TOOL_PARAM_ORDER: dict[str, tuple[str, ...]] = {
    "edit_file": ("path", "target", "replacement"),
    "git_status_diff": ("include_diff", "max_chars"),
    "glob_files": ("pattern", "path"),
    "grep_search": ("pattern", "path", "max_matches"),
    "list_dir": ("path", "max_entries"),
    "read_file": ("path", "start_line", "end_line"),
    "run_shell": ("command", "timeout_s"),
    "stat_path": ("path",),
    "write_file": ("path", "content", "overwrite"),
}


def _order_tool_properties_naturally(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve deterministic sorted tool order while ordering each tool's properties naturally."""
    ordered_tools: list[dict[str, Any]] = []
    for raw_tool in tools:
        tool = json.loads(json.dumps(raw_tool))
        fn = tool.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            params = fn.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("properties"), dict):
                props = params["properties"]
                preferred = _NATURAL_TOOL_PARAM_ORDER.get(name, ())
                new_props: dict[str, Any] = {}
                for key in preferred:
                    if key in props:
                        new_props[key] = props[key]
                for key in sorted(props.keys()):
                    if key not in new_props:
                        new_props[key] = props[key]
                params["properties"] = new_props
                if isinstance(params.get("required"), list):
                    req_set = set(params["required"])
                    params["required"] = [k for k in new_props if k in req_set]
        ordered_tools.append(tool)
    return ordered_tools

# Extra mutating tool names from ToolRegistry beyond spec_tool_prefetch.MUTATING_TOOL_DENYLIST
_ALL_MUTATING_TOOL_NAMES: frozenset[str] = MUTATING_TOOL_DENYLIST | frozenset(
    {"run_shell", "memory_append", "skill_save"}
)


# ---------------------------------------------------------------------------
# Model Loading & Tokenizer Compatibility Helpers
# ---------------------------------------------------------------------------


def _is_model_quantized(model: nn.Module) -> bool:
    for _, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if hasattr(mod, "bits") and hasattr(mod, "weight"):
            return True
    return False


def _detect_model_family(model: Any, model_dir: Path) -> str:
    mtype = getattr(model, "model_type", None)
    if not mtype:
        args = getattr(model, "args", None)
        mtype = getattr(args, "model_type", None) if args is not None else None
    if not mtype:
        cfg_path = model_dir / "config.json"
        if cfg_path.exists():
            try:
                mtype = json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type")
            except Exception:  # noqa: BLE001
                mtype = ""
    return str(mtype or "").lower()


class _Gemma4JsonToolTokenizerAdapter:
    """Bridges Gemma-4's native ``<|turn>`` chat framing to ``<tool_call>`` JSON grammar mode.

    Gemma-4's bundled Jinja template uses ``<|tool>declaration:...`` / ``<|tool_call>call:...``,
    whereas ``sg_infer.server.app`` + ``llguidance`` ``LazyToolGrammarController`` enforce
    ``<tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call>``. This lightweight proxy
    preserves Gemma-4's native turn tokens and exact append-only KV prefix stability while
    instructing Gemma-4 to emit standard ``<tool_call>`` JSON blocks constrained by ``llguidance``.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        del kwargs  # Reasoning effort / unused kwargs must not perturb prefix tokens
        sys_parts: list[str] = []
        non_sys: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content") or "")
            if role == "system":
                if content:
                    sys_parts.append(content)
            else:
                non_sys.append(msg)

        sys_body = "\n\n".join(sys_parts)
        if tools:
            tools_lines = "\n".join(
                json.dumps(t, sort_keys=True, separators=(",", ":")) for t in tools
            )
            tool_block = (
                "\n\n# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "Available function signatures within <tools></tools> XML tags:\n"
                f"<tools>\n{tools_lines}\n</tools>\n\n"
                "For each function call, output ONLY a JSON object with `name` and `arguments` "
                "inside `<tool_call></tool_call>` tags exactly like this:\n"
                "<tool_call>\n"
                '{"name": "<function-name>", "arguments": {<args-json-object>}}\n'
                "</tool_call>\n"
                "CRITICAL: Never use `<|tool_call>call:` or `<tool_call|>` syntax; always use "
                "literal `<tool_call>` and `</tool_call>` XML tags."
            )
            sys_body = (sys_body + tool_block) if sys_body else tool_block.lstrip()

        parts: list[str] = ["<bos>"]
        if sys_body:
            parts.append(f"<|turn>system\n{sys_body}<turn|>\n")

        for msg in non_sys:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content") or "")
            if role == "assistant":
                tcs = msg.get("tool_calls") or []
                tc_blocks: list[str] = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name", ""))
                    fn_args = fn.get("arguments", "{}")
                    if isinstance(fn_args, dict):
                        fn_args = json.dumps(fn_args, sort_keys=True, separators=(",", ":"))
                    tc_blocks.append(
                        f'<tool_call>\n{{"name": {json.dumps(fn_name)}, "arguments": {fn_args}}}\n</tool_call>'
                    )
                body = "\n".join([p for p in [content.strip(), *tc_blocks] if p])
                parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{body}<turn|>\n")
            elif role == "tool":
                tname = str(msg.get("name", "tool"))
                parts.append(
                    f"<|turn>user\n<tool_response>\n[{tname}]\n{content}\n</tool_response><turn|>\n"
                )
            else:
                parts.append(f"<|turn>user\n{content}<turn|>\n")

        if add_generation_prompt:
            parts.append("<|turn>model\n<|channel>thought\n<channel|>")

        rendered = "".join(parts)
        if not tokenize:
            return rendered
        encoded = self._inner.encode(rendered, add_special_tokens=False)
        return [int(x) for x in encoded]


@dataclass
class LoadedEvalModel:
    model_ref: str
    resolved_path: Path
    model_family: str
    precision: str
    model_bytes: int
    model: Any
    tokenizer: Any
    optimize_model: bool


def load_local_mlx_model(
    model_ref: str,
    *,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    quantize_mode: str = "affine",
) -> LoadedEvalModel:
    """Load an already-cached local MLX model (zero downloads) with optional 4-bit quantization."""
    resolved = resolve_local_model(model_ref)
    if resolved is None:
        cand = Path(model_ref).expanduser()
        if not cand.exists():
            raise FileNotFoundError(
                f"Cached local model not found for {model_ref!r}. "
                "Zero-download policy: pass a model present in "
                "~/.local/share/standard-gaussian/models or ~/.cache/sg-infer/models."
            )
        resolved = cand

    mx.clear_cache()
    model, tokenizer = mlx_lm.load(str(resolved))
    mx.eval(model.parameters())

    family = _detect_model_family(model, resolved)
    already_quant = _is_model_quantized(model)

    if not already_quant and quantize_bits is not None and quantize_bits > 0:
        nn.quantize(
            model,
            group_size=quantize_group_size,
            bits=int(quantize_bits),
            mode=quantize_mode,
        )
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
        precision = f"{quantize_bits}bit-{quantize_mode}-gs{quantize_group_size}"
    else:
        precision = "native-prequantized" if already_quant else "fp16/bf16"

    # Gemma-4 uses native <|tool_call>call:... syntax in its bundled chat template and mixed
    # 4/8-bit MoE + dense GeGLU blocks where generic fusion previously showed KL drift; keep
    # stock weights untouched and wrap its chat template for llguidance <tool_call> JSON mode.
    effective_tokenizer: Any = tokenizer
    optimize_model = True
    if "gemma4" in family:
        effective_tokenizer = _Gemma4JsonToolTokenizerAdapter(tokenizer)
        optimize_model = False

    # Materialize any lazy non-parameter MLX buffers (e.g., Gemma-4 RoPE tables / layer scalars)
    # on the loading thread so MLXLocalBackend's dedicated GPU worker thread never hits a
    # cross-thread "There is no Stream(gpu, N) in current thread" error.
    try:
        mx.eval(model(mx.array([[1, 2]], dtype=mx.int32)))
        mx.synchronize()
    except Exception:  # noqa: BLE001
        pass

    m_bytes = model_parameter_bytes(model)
    return LoadedEvalModel(
        model_ref=model_ref,
        resolved_path=resolved,
        model_family=family or "generic",
        precision=precision,
        model_bytes=m_bytes,
        model=model,
        tokenizer=effective_tokenizer,
        optimize_model=optimize_model,
    )


def create_eval_backend(
    loaded: LoadedEvalModel,
    *,
    block_size: int = 256,
    max_batch_size: int = 4,
    wired_memory: bool = False,
) -> MLXLocalBackend:
    """Create a real in-process ``MLXLocalBackend`` for live harness evaluation."""
    max_ram_bytes = min(4 * 1024**3, max(2 * 1024**3, int(loaded.model_bytes * 0.5)))
    prefix_cache = RadixPrefixCache(
        block_size=block_size,
        max_ram_bytes=max_ram_bytes,
        cold_dir=None,
        max_ssd_bytes=0,
    )
    return MLXLocalBackend(
        model_path=loaded.model_ref,
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        engine_config=EngineConfig(
            model_path=loaded.model_ref,
            use_fast_kernels=loaded.optimize_model,
            wired_memory=wired_memory,
        ),
        prefix_cache=prefix_cache,
        # Disable un-sandboxed server-side prefetcher: SGAgent runs workspace-confined
        # ToolRegistry prefetching on the client side, avoiding host-root glob/grep walks.
        prefetcher=SpeculativeToolPrefetcher(allowlist=frozenset()),
        enable_speculative=True,
        enable_grammar=True,
        max_batch_size=max_batch_size,
        optimize_model=loaded.optimize_model,
    )


# ---------------------------------------------------------------------------
# Isolated Git Workspace Builders (4 Real Coding Tasks)
# ---------------------------------------------------------------------------


def _init_git_repo(workspace_dir: Path) -> None:
    """Initialize a real isolated git repository with an initial commit."""
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "SG-Harness Eval",
        "GIT_AUTHOR_EMAIL": "eval@sg-infer.local",
        "GIT_COMMITTER_NAME": "SG-Harness Eval",
        "GIT_COMMITTER_EMAIL": "eval@sg-infer.local",
    }
    subprocess.run(
        ["git", "init", "-q"],
        cwd=str(workspace_dir),
        check=True,
        capture_output=True,
        env=env,
    )
    subprocess.run(
        ["git", "add", "."],
        cwd=str(workspace_dir),
        check=True,
        capture_output=True,
        env=env,
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "Initial benchmark workspace"],
        cwd=str(workspace_dir),
        check=True,
        capture_output=True,
        env=env,
    )


def _snapshot_file_hashes(workspace_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests of all non-.git workspace files to verify immutability."""
    hashes: dict[str, str] = {}
    for path in sorted(workspace_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workspace_dir)
        if ".git" in rel.parts or "__pycache__" in rel.parts or ".pytest_cache" in rel.parts:
            continue
        hashes[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _run_pytest_verification(workspace_dir: Path, timeout_s: float = 30.0) -> dict[str, Any]:
    """Run independent real ``pytest -q`` verification inside ``workspace_dir``."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return {
        "exit_code": int(proc.returncode),
        "passed": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def build_task1_bugfix_workspace(workspace_dir: Path) -> Path:
    """Task 1 workspace: ``stats_lib.py`` with median + weighted_average bugs + failing ``test_stats.py``."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    (workspace_dir / "stats_lib.py").write_text(
        '''"""Lightweight descriptive statistics utilities."""

from __future__ import annotations

from collections.abc import Sequence


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence of numbers."""
    if not values:
        raise ValueError("values must not be empty")
    return float(sum(values)) / len(values)


def median(values: Sequence[float]) -> float:
    """Return the statistical median of a non-empty sequence of numbers.

    For an even number of items, the median is the arithmetic average of the
    two middle sorted elements.
    """
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return (float(ordered[mid - 2]) + float(ordered[mid - 1])) / 2.0


def weighted_average(values: Sequence[float], weights: Sequence[float]) -> float:
    """Return the weighted arithmetic mean sum(v * w) / sum(w)."""
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and have equal length")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("total weight must be positive")
    weighted_sum = sum(v * w for v, w in zip(values, weights))
    return float(weighted_sum) / len(values)
''',
        encoding="utf-8",
    )

    (workspace_dir / "test_stats.py").write_text(
        '''"""Unit tests for stats_lib."""

from __future__ import annotations

import pytest

from stats_lib import mean, median, weighted_average


def test_mean_basic() -> None:
    assert mean([2, 4, 6, 8]) == pytest.approx(5.0)


def test_median_odd() -> None:
    assert median([9, 1, 5]) == pytest.approx(5.0)


def test_median_even() -> None:
    assert median([1, 2, 3, 4]) == pytest.approx(2.5)
    assert median([10, 20, 30, 40, 50, 60]) == pytest.approx(35.0)


def test_median_empty_raises() -> None:
    with pytest.raises(ValueError):
        median([])


def test_weighted_average_basic() -> None:
    # (80*1 + 90*2 + 100*2) / (1 + 2 + 2) = 460 / 5 = 92.0
    assert weighted_average([80.0, 90.0, 100.0], [1.0, 2.0, 2.0]) == pytest.approx(92.0)


def test_weighted_average_fractional_weights() -> None:
    # (10*0.25 + 30*0.75) / 1.0 = 25.0
    assert weighted_average([10.0, 30.0], [0.25, 0.75]) == pytest.approx(25.0)


def test_weighted_average_validation() -> None:
    with pytest.raises(ValueError):
        weighted_average([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        weighted_average([1.0, 2.0], [0.0, 0.0])
''',
        encoding="utf-8",
    )

    _init_git_repo(workspace_dir)
    return workspace_dir


def build_task2_investigation_workspace(workspace_dir: Path) -> Path:
    """Task 2 workspace: 6 interconnected Python modules for multi-file codebase QA + prefetch."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    (workspace_dir / "config.py").write_text(
        '''"""Cluster configuration constants for the mini key-value gateway."""

DEFAULT_CLUSTER_PORT: int = 7420
MAX_HEARTBEAT_RETRIES: int = 5
REGION_TAG: str = "us-west-m5"
''',
        encoding="utf-8",
    )

    (workspace_dir / "auth.py").write_text(
        '''"""Bearer token verification helpers."""

from __future__ import annotations

import hashlib

TOKEN_TTL_SECONDS: int = 1800


def compute_hmac_digest(secret: str, payload: str) -> str:
    return hashlib.sha256(f"{secret}:{payload}".encode("utf-8")).hexdigest()


def verify_bearer_token(token: str, secret: str) -> bool:
    if not token or ":" not in token:
        return False
    subject, sig = token.split(":", 1)
    return compute_hmac_digest(secret, subject) == sig
''',
        encoding="utf-8",
    )

    (workspace_dir / "rate_limiter.py").write_text(
        '''"""Token-bucket rate limiter."""

from __future__ import annotations

BURST_CAPACITY: int = 240
REFILL_RATE_PER_SEC: int = 48


class TokenBucketLimiter:
    def __init__(self, capacity: int = BURST_CAPACITY) -> None:
        self.capacity = capacity
        self.tokens = float(capacity)

    def allow_request(self, cost: float = 1.0) -> bool:
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True
''',
        encoding="utf-8",
    )

    (workspace_dir / "storage.py").write_text(
        '''"""Sharded in-memory record store."""

from __future__ import annotations

MAX_SHARD_BYTES: int = 67108864


def fnv1a_shard_index(key: str, num_shards: int = 16) -> int:
    h = 2166136261
    for byte in key.encode("utf-8"):
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h % num_shards


class ShardStore:
    def __init__(self, num_shards: int = 16) -> None:
        self.num_shards = num_shards
        self._shards: list[dict[str, bytes]] = [{} for _ in range(num_shards)]

    def write_record(self, key: str, payload: bytes) -> int:
        if len(payload) > MAX_SHARD_BYTES:
            raise ValueError("payload exceeds MAX_SHARD_BYTES")
        shard_id = fnv1a_shard_index(key, self.num_shards)
        self._shards[shard_id][key] = payload
        return shard_id
''',
        encoding="utf-8",
    )

    (workspace_dir / "replication.py").write_text(
        '''"""Quorum commit replicator coordinating local and peer shards."""

from __future__ import annotations

from config import MAX_HEARTBEAT_RETRIES
from storage import ShardStore

QUORUM_FACTOR: int = 3
SYNC_TIMEOUT_MS: int = 450


class Replicator:
    def __init__(self, store: ShardStore) -> None:
        self.store = store
        self.retries = MAX_HEARTBEAT_RETRIES

    def broadcast_commit(self, key: str, payload: bytes) -> dict[str, int]:
        shard_id = self.store.write_record(key, payload)
        return {
            "shard_id": shard_id,
            "quorum": QUORUM_FACTOR,
            "timeout_ms": SYNC_TIMEOUT_MS,
        }
''',
        encoding="utf-8",
    )

    (workspace_dir / "gateway.py").write_text(
        '''"""Top-level write gateway orchestrating auth, rate limiting, and replication."""

from __future__ import annotations

from auth import verify_bearer_token
from config import DEFAULT_CLUSTER_PORT
from rate_limiter import TokenBucketLimiter
from replication import Replicator
from storage import ShardStore


class GatewayServer:
    def __init__(self, secret: str) -> None:
        self.port = DEFAULT_CLUSTER_PORT
        self.secret = secret
        self.limiter = TokenBucketLimiter()
        self.replicator = Replicator(ShardStore())

    def handle_write(self, token: str, key: str, payload: bytes) -> dict[str, int]:
        if not verify_bearer_token(token, self.secret):
            raise PermissionError("invalid token")
        if not self.limiter.allow_request(1.0):
            raise RuntimeError("rate limit exceeded")
        return self.replicator.broadcast_commit(key, payload)
''',
        encoding="utf-8",
    )

    _init_git_repo(workspace_dir)
    return workspace_dir


def build_task3_tdd_workspace(workspace_dir: Path) -> Path:
    """Task 3 workspace: ``ring_buffer.py`` skeleton + 8 failing ``test_ring_buffer.py`` unit tests."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    (workspace_dir / "ring_buffer.py").write_text(
        '''"""Fixed-capacity FIFO circular ring buffer."""

from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """Fixed-capacity circular FIFO buffer that overwrites the oldest element when full.

    Behavioral contract:
    - ``capacity`` must be a positive integer (> 0), otherwise raise ``ValueError``.
    - ``push(item)`` appends ``item`` at the tail. If the buffer was already full, it overwrites
      the oldest element (advancing both head and tail pointers) and returns ``True``; otherwise
      writes at tail, advances tail, increments size, and returns ``False``.
    - ``pop()`` removes and returns the oldest element. Raises ``IndexError("RingBuffer is empty")``
      when empty.
    - ``peek()`` returns the oldest element without removing it. Raises
      ``IndexError("RingBuffer is empty")`` when empty.
    - ``clear()`` resets the buffer to empty.
    - ``__len__()`` returns the current number of stored elements.
    - ``is_empty`` and ``is_full`` are boolean properties.
    - ``to_list()`` returns all stored elements ordered from oldest to newest.
    - Must support storing ``None`` as a valid element.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = int(capacity)
        self._data: list[object] = [None] * self._capacity
        self._head = 0
        self._tail = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def is_empty(self) -> bool:
        raise NotImplementedError("implement is_empty")

    @property
    def is_full(self) -> bool:
        raise NotImplementedError("implement is_full")

    def __len__(self) -> int:
        raise NotImplementedError("implement __len__")

    def push(self, item: T) -> bool:
        raise NotImplementedError("implement push")

    def pop(self) -> T:
        raise NotImplementedError("implement pop")

    def peek(self) -> T:
        raise NotImplementedError("implement peek")

    def clear(self) -> None:
        raise NotImplementedError("implement clear")

    def to_list(self) -> list[T]:
        raise NotImplementedError("implement to_list")
''',
        encoding="utf-8",
    )

    (workspace_dir / "test_ring_buffer.py").write_text(
        '''"""Unit tests for RingBuffer."""

from __future__ import annotations

import pytest

from ring_buffer import RingBuffer


def test_invalid_capacity_raises() -> None:
    with pytest.raises(ValueError):
        RingBuffer(0)
    with pytest.raises(ValueError):
        RingBuffer(-3)


def test_empty_state_and_errors() -> None:
    rb: RingBuffer[int] = RingBuffer(3)
    assert rb.capacity == 3
    assert len(rb) == 0
    assert rb.is_empty is True
    assert rb.is_full is False
    assert rb.to_list() == []
    with pytest.raises(IndexError):
        rb.pop()
    with pytest.raises(IndexError):
        rb.peek()


def test_push_pop_fifo_order() -> None:
    rb: RingBuffer[str] = RingBuffer(3)
    assert rb.push("a") is False
    assert rb.push("b") is False
    assert len(rb) == 2
    assert rb.to_list() == ["a", "b"]
    assert rb.pop() == "a"
    assert rb.pop() == "b"
    assert rb.is_empty is True


def test_overwrite_when_full_returns_bool() -> None:
    rb: RingBuffer[int] = RingBuffer(3)
    assert rb.push(1) is False
    assert rb.push(2) is False
    assert rb.push(3) is False
    assert rb.is_full is True
    assert rb.push(4) is True
    assert rb.to_list() == [2, 3, 4]
    assert rb.push(5) is True
    assert rb.to_list() == [3, 4, 5]
    assert rb.pop() == 3
    assert rb.is_full is False
    assert rb.push(6) is False
    assert rb.to_list() == [4, 5, 6]


def test_peek_does_not_remove() -> None:
    rb: RingBuffer[int] = RingBuffer(2)
    rb.push(10)
    rb.push(20)
    assert rb.peek() == 10
    assert len(rb) == 2
    assert rb.pop() == 10
    assert rb.peek() == 20


def test_wraparound_interleaved_push_pop() -> None:
    rb: RingBuffer[int] = RingBuffer(4)
    for i in range(1, 5):
        assert rb.push(i) is False
    assert rb.pop() == 1
    assert rb.pop() == 2
    assert rb.push(5) is False
    assert rb.push(6) is False
    assert rb.is_full is True
    assert rb.to_list() == [3, 4, 5, 6]
    assert rb.push(7) is True
    assert rb.to_list() == [4, 5, 6, 7]


def test_clear_resets_state() -> None:
    rb: RingBuffer[int] = RingBuffer(2)
    rb.push(7)
    rb.push(8)
    rb.clear()
    assert len(rb) == 0
    assert rb.is_empty is True
    assert rb.to_list() == []
    assert rb.push(9) is False
    assert rb.pop() == 9


def test_handles_none_values() -> None:
    rb: RingBuffer[object] = RingBuffer(2)
    assert rb.push(None) is False
    assert rb.push("ok") is False
    assert len(rb) == 2
    assert rb.peek() is None
    assert rb.pop() is None
    assert rb.pop() == "ok"
''',
        encoding="utf-8",
    )

    _init_git_repo(workspace_dir)
    return workspace_dir


def build_task4_subagent_workspace(workspace_dir: Path) -> Path:
    """Task 4 workspace: 3 financial subsystem modules + README for concurrent 3-way read-only audit."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    (workspace_dir / "README.md").write_text(
        """# sg-ledger Subsystem Overview

This service consists of three independent Python modules:
- `billing.py`: invoice subtotal, discount, late fee, and tax calculation.
- `ledger.py`: append-only double-entry journal hashing and batch commit.
- `fraud.py`: real-time transaction velocity and risk scoring gate.

Each module is audited independently by a read-only subagent.
""",
        encoding="utf-8",
    )

    (workspace_dir / "billing.py").write_text(
        '''"""Invoice billing calculation module."""

from __future__ import annotations

INVOICE_GRACE_DAYS: int = 14
TAX_RATE_BPS: int = 825


def compute_invoice_total(
    subtotal_cents: int,
    discount_cents: int,
    days_overdue: int,
) -> int:
    """Compute final invoice total in cents.

    AUDIT_FINDING: late_fee is applied before subtracting discount_cents instead of after discount.
    """
    late_fee = 500 if days_overdue > INVOICE_GRACE_DAYS else 0
    pre_tax = max(0, subtotal_cents + late_fee - discount_cents)
    tax = (pre_tax * TAX_RATE_BPS) // 10000
    return pre_tax + tax
''',
        encoding="utf-8",
    )

    (workspace_dir / "ledger.py").write_text(
        '''"""Double-entry journal persistence module."""

from __future__ import annotations

import hashlib

MAX_BATCH_ENTRIES: int = 512
HASH_ALGORITHM: str = "sha256"


def append_journal_entry(
    journal: list[dict[str, str]],
    entry_id: str,
    amount_cents: int,
) -> str:
    """Append an entry and return its chained digest.

    AUDIT_FINDING: missing idempotency key deduplication on retried entry_id commits.
    """
    prev_hash = journal[-1]["digest"] if journal else "GENESIS"
    raw = f"{prev_hash}:{entry_id}:{amount_cents}".encode("utf-8")
    digest = hashlib.new(HASH_ALGORITHM, raw).hexdigest()
    journal.append({"entry_id": entry_id, "digest": digest})
    return digest
''',
        encoding="utf-8",
    )

    (workspace_dir / "fraud.py").write_text(
        '''"""Real-time transaction velocity and risk scoring module."""

from __future__ import annotations

VELOCITY_WINDOW_SEC: int = 300
RISK_BLOCK_THRESHOLD: int = 85


def score_transaction(amount_cents: int, recent_tx_count: int) -> dict[str, object]:
    """Score a transaction and determine whether it should be blocked.

    AUDIT_FINDING: negative amount_cents bypasses the velocity penalty calculation.
    """
    if amount_cents < 0:
        score = 0
    else:
        score = min(100, (amount_cents // 1000) + recent_tx_count * 12)
    return {
        "score": score,
        "blocked": score >= RISK_BLOCK_THRESHOLD,
        "window_sec": VELOCITY_WINDOW_SEC,
    }
''',
        encoding="utf-8",
    )

    _init_git_repo(workspace_dir)
    return workspace_dir


# ---------------------------------------------------------------------------
# Harness Component Assembly & 01-calls Tool Validation
# ---------------------------------------------------------------------------


@dataclass
class HarnessBundle:
    registry: ToolRegistry
    tools: list[dict[str, Any]]
    memory_store: BoundedMemoryStore
    skill_library: SkillLibrary
    prefix_session: PrefixLockedSession
    pinned_memory_text: str


def _build_harness_bundle(
    workspace_dir: Path,
    state_dir: Path,
    *,
    system_prompt: str = HARNESS_EVAL_SYSTEM_PROMPT,
    block_size: int = 256,
) -> HarnessBundle:
    """Assemble real ``ToolRegistry`` + ``BoundedMemoryStore`` + ``SkillLibrary`` + ``PrefixLockedSession``."""
    policy = ToolPolicy(
        workspace_root=workspace_dir,
        max_output_chars=12000,
        shell_timeout_s=30.0,
        allow_mutations=True,
    )
    registry = ToolRegistry(policy, include_builtin=True)

    memory_store = BoundedMemoryStore(
        root_dir=state_dir / "memory",
        max_memory_chars=4000,
        max_user_chars=2000,
    )
    memory_store.write_user(
        "- Role: Apple Silicon systems & software engineer running local M5 Pro workflows.\n"
        "- Preference: Prefer minimal surgical edits verified by real pytest execution."
    )
    memory_store.write_memory(
        "- Runtime: sg-infer local FastAPI server with RadixPrefixCache (256-token blocks), "
        "llguidance JSON tool grammar, and mid-stream read-only SpeculativeToolPrefetcher.\n"
        "- Verification: Always confirm code changes pass `pytest -q` before finishing."
    )

    skill_library = SkillLibrary(skills_dir=state_dir / "skills")
    skill_library.save_skill(
        name="pytest-bugfix",
        description="Locate failing pytest cases, diagnose root cause, apply surgical edit_file, re-verify.",
        triggers=["pytest", "bug", "fix", "failing test"],
        body=(
            "1. List workspace files and read source + test files.\n"
            "2. Run `pytest -q` via `run_shell` to inspect failing assertions.\n"
            "3. Patch exact defective lines via `edit_file`.\n"
            "4. Re-run `pytest -q` until exit code is 0."
        ),
    )
    skill_library.save_skill(
        name="multi-file-investigation",
        description="Batch read_file calls across discovered modules and cite exact files, symbols, constants.",
        triggers=["investigate", "architecture", "constants", "multi-file"],
        body=(
            "1. Discover modules with `glob_files`.\n"
            "2. Issue multiple parallel `read_file` calls in a single turn.\n"
            "3. Synthesize exact file names, function names, and numeric constants."
        ),
    )
    skill_library.save_skill(
        name="tdd-feature-implementation",
        description="Implement skeleton classes against existing pytest unit tests with iterative recovery.",
        triggers=["implement", "tdd", "NotImplementedError", "unit tests"],
        body=(
            "1. Read module skeleton and test suite.\n"
            "2. Run `pytest -q` to verify baseline failures.\n"
            "3. Implement all methods cleanly and re-run `pytest -q` until green."
        ),
    )

    pinned_memory_text = (
        f"{memory_store.snapshot_for_prefix()}\n\n"
        f"## Compact Skill Catalog\n{skill_library.format_compact_catalog()}"
    )

    ordered_tools = _order_tool_properties_naturally(registry.to_openai_tools())
    prefix_session = PrefixLockedSession(
        system_prompt=system_prompt,
        tools=ordered_tools,
        pinned_memory=pinned_memory_text,
        block_size=block_size,
    )

    return HarnessBundle(
        registry=registry,
        tools=ordered_tools,
        memory_store=memory_store,
        skill_library=skill_library,
        prefix_session=prefix_session,
        pinned_memory_text=pinned_memory_text,
    )


def _validate_turn_tool_calls(
    turns: Sequence[TurnTelemetry],
    tools: Sequence[dict[str, Any]],
) -> tuple[int, int, int]:
    """Validate every emitted tool call with strict ``01-calls`` parse & JSON Schema checks."""
    total = 0
    parse_valid = 0
    schema_valid = 0
    for turn in turns:
        for rec in turn.tool_records:
            total += 1
            raw_args = rec.raw_arguments
            parsed_ok = False
            if isinstance(rec.arguments, dict):
                if raw_args:
                    try:
                        decoded = json.loads(raw_args)
                        parsed_ok = isinstance(decoded, dict)
                    except json.JSONDecodeError:
                        parsed_ok = False
                else:
                    parsed_ok = not (rec.error and "Malformed JSON" in rec.error)
            if not parsed_ok or not rec.name:
                continue
            parse_valid += 1
            tc_obj = ToolCallResult(
                id=rec.tool_call_id,
                name=rec.name,
                arguments=rec.arguments,
                dialect="json",
            )
            ok, _ = validate_tool_call_schema(tc_obj, tools)
            if ok:
                schema_valid += 1
    return total, parse_valid, schema_valid


def _max_parallel_readonly_in_turn(turns: Sequence[TurnTelemetry]) -> int:
    best = 0
    for t in turns:
        ro_count = sum(1 for r in t.tool_records if r.readonly)
        if ro_count > best:
            best = ro_count
    return best


def _collect_tool_names(turns: Sequence[TurnTelemetry]) -> list[str]:
    names: list[str] = []
    for t in turns:
        for r in t.tool_records:
            names.append(r.name)
    return names


def _check_factual_assertions(text: str, checks: Sequence[tuple[str, str]]) -> dict[str, bool]:
    """Evaluate case-insensitive regex / literal factual assertions against ``text``."""
    results: dict[str, bool] = {}
    for label, pattern in checks:
        results[label] = bool(re.search(pattern, text, re.IGNORECASE))
    return results


# ---------------------------------------------------------------------------
# Result Contracts
# ---------------------------------------------------------------------------


@dataclass
class TaskEvalResult:
    """Structured per-task grading and telemetry record."""

    task_id: str
    title: str
    passed: bool
    failure_reasons: list[str]
    verification_details: dict[str, Any]
    wall_clock_s: float
    num_turns: int
    stop_reason: str
    final_answer: str
    effort_sequence: list[str]
    effort_reasons: list[str]
    effort_escalated: bool
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    mean_prefix_hit_rate: float
    warm_prefix_hit_rate: float
    mean_ttft_ms: float
    mean_decode_tok_s: float
    total_tool_calls: int
    tool_parse_valid_count: int
    tool_schema_valid_count: int
    tool_parse_valid_rate: float
    tool_schema_valid_rate: float
    tool_errors: int
    prefetch_dispatched: int
    prefetch_hits: int
    prefetch_saved_ms: float
    max_parallel_reads_in_turn: int
    prefix_sha256: str
    prefix_invariant_preserved: bool
    tool_names_used: list[str]
    turns: list[dict[str, Any]] = field(default_factory=list)
    subagent_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
            "verification_details": self.verification_details,
            "wall_clock_s": round(self.wall_clock_s, 3),
            "num_turns": self.num_turns,
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
            "effort_sequence": list(self.effort_sequence),
            "effort_reasons": list(self.effort_reasons),
            "effort_escalated": self.effort_escalated,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "mean_prefix_hit_rate": round(self.mean_prefix_hit_rate, 4),
            "warm_prefix_hit_rate": round(self.warm_prefix_hit_rate, 4),
            "mean_ttft_ms": round(self.mean_ttft_ms, 2),
            "mean_decode_tok_s": round(self.mean_decode_tok_s, 2),
            "total_tool_calls": self.total_tool_calls,
            "tool_parse_valid_count": self.tool_parse_valid_count,
            "tool_schema_valid_count": self.tool_schema_valid_count,
            "tool_parse_valid_rate": round(self.tool_parse_valid_rate, 4),
            "tool_schema_valid_rate": round(self.tool_schema_valid_rate, 4),
            "tool_errors": self.tool_errors,
            "prefetch_dispatched": self.prefetch_dispatched,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_saved_ms": round(self.prefetch_saved_ms, 2),
            "max_parallel_reads_in_turn": self.max_parallel_reads_in_turn,
            "prefix_sha256": self.prefix_sha256,
            "prefix_invariant_preserved": self.prefix_invariant_preserved,
            "tool_names_used": list(self.tool_names_used),
            "turns": self.turns,
            "subagent_metrics": self.subagent_metrics,
        }


@dataclass
class HarnessEvalBenchmarkReport:
    """Full 4-task live harness benchmark report."""

    model: str
    resolved_model_path: str
    model_family: str
    precision: str
    model_bytes: int
    hardware: dict[str, Any]
    tasks_passed: int
    tasks_total: int
    pass_rate: float
    total_wall_clock_s: float
    overall_tool_calls: int
    overall_tool_parse_valid_rate: float
    overall_tool_schema_valid_rate: float
    overall_warm_prefix_hit_rate: float
    overall_prefetch_dispatched: int
    overall_prefetch_hits: int
    overall_prefetch_saved_ms: float
    subagent_turn1_mean_prefix_hit_rate: float
    subagent_mutating_calls_executed: int
    effort_escalation_observed: bool
    all_prefix_invariants_preserved: bool
    tasks: list[TaskEvalResult]
    server_telemetry: dict[str, Any]
    failure_modes_observed: list[str] = field(default_factory=list)
    json_report_path: str | None = None
    md_report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "resolved_model_path": self.resolved_model_path,
            "model_family": self.model_family,
            "precision": self.precision,
            "model_bytes": self.model_bytes,
            "model_weights_gb": round(self.model_bytes / (1024**3), 3),
            "hardware": self.hardware,
            "tasks_passed": self.tasks_passed,
            "tasks_total": self.tasks_total,
            "pass_rate": round(self.pass_rate, 4),
            "total_wall_clock_s": round(self.total_wall_clock_s, 3),
            "overall_tool_calls": self.overall_tool_calls,
            "overall_tool_parse_valid_rate": round(self.overall_tool_parse_valid_rate, 4),
            "overall_tool_schema_valid_rate": round(self.overall_tool_schema_valid_rate, 4),
            "overall_warm_prefix_hit_rate": round(self.overall_warm_prefix_hit_rate, 4),
            "overall_prefetch_dispatched": self.overall_prefetch_dispatched,
            "overall_prefetch_hits": self.overall_prefetch_hits,
            "overall_prefetch_saved_ms": round(self.overall_prefetch_saved_ms, 2),
            "subagent_turn1_mean_prefix_hit_rate": round(
                self.subagent_turn1_mean_prefix_hit_rate, 4
            ),
            "subagent_mutating_calls_executed": self.subagent_mutating_calls_executed,
            "effort_escalation_observed": self.effort_escalation_observed,
            "all_prefix_invariants_preserved": self.all_prefix_invariants_preserved,
            "tasks": [t.to_dict() for t in self.tasks],
            "server_telemetry": self.server_telemetry,
            "failure_modes_observed": list(self.failure_modes_observed),
            "json_report_path": self.json_report_path,
            "md_report_path": self.md_report_path,
        }


def _summarize_task_from_run(
    *,
    task_id: str,
    title: str,
    passed: bool,
    failure_reasons: list[str],
    verification_details: dict[str, Any],
    wall_clock_s: float,
    bundle: HarnessBundle,
    primary_result: AgentRunResult,
    extra_turns: Sequence[TurnTelemetry] = (),
    subagent_metrics: dict[str, Any] | None = None,
) -> TaskEvalResult:
    all_turns = list(primary_result.turns) + list(extra_turns)
    tools = bundle.registry.to_openai_tools()
    total_tc, parse_ok, schema_ok = _validate_turn_tool_calls(all_turns, tools)
    parse_rate = (parse_ok / total_tc) if total_tc > 0 else 1.0
    schema_rate = (schema_ok / total_tc) if total_tc > 0 else 1.0

    effort_seq = [t.effort for t in primary_result.turns]
    effort_reasons = [t.effort_reason for t in primary_result.turns]
    effort_escalated = any(e in ("high", "xhigh") for e in effort_seq)

    tot_prompt = sum(t.prompt_tokens for t in all_turns)
    tot_comp = sum(t.completion_tokens for t in all_turns)
    tot_cached = sum(t.cached_tokens for t in all_turns)
    mean_hit = (
        sum(t.prefix_hit_rate for t in all_turns) / len(all_turns) if all_turns else 0.0
    )
    warm_turns = list(primary_result.turns[1:]) + list(extra_turns)
    warm_hit = (
        sum(t.prefix_hit_rate for t in warm_turns) / len(warm_turns)
        if warm_turns
        else mean_hit
    )
    mean_ttft = (
        sum(t.ttft_ms for t in all_turns) / len(all_turns) if all_turns else 0.0
    )
    mean_tok_s = (
        sum(t.decode_tok_s for t in all_turns) / len(all_turns) if all_turns else 0.0
    )

    pf_dispatched = sum(t.prefetch_dispatched for t in all_turns)
    pf_hits = sum(t.prefetch_hits for t in all_turns)
    pf_saved = sum(t.prefetch_saved_ms for t in all_turns)
    tool_errors = sum(t.tool_errors for t in all_turns)
    invariant_ok = bundle.prefix_session.verify_prefix_invariant()

    return TaskEvalResult(
        task_id=task_id,
        title=title,
        passed=passed,
        failure_reasons=failure_reasons,
        verification_details=verification_details,
        wall_clock_s=wall_clock_s,
        num_turns=len(all_turns),
        stop_reason=primary_result.stop_reason,
        final_answer=primary_result.final_answer,
        effort_sequence=effort_seq,
        effort_reasons=effort_reasons,
        effort_escalated=effort_escalated,
        total_prompt_tokens=tot_prompt,
        total_completion_tokens=tot_comp,
        total_cached_tokens=tot_cached,
        mean_prefix_hit_rate=mean_hit,
        warm_prefix_hit_rate=warm_hit,
        mean_ttft_ms=mean_ttft,
        mean_decode_tok_s=mean_tok_s,
        total_tool_calls=total_tc,
        tool_parse_valid_count=parse_ok,
        tool_schema_valid_count=schema_ok,
        tool_parse_valid_rate=parse_rate,
        tool_schema_valid_rate=schema_rate,
        tool_errors=tool_errors,
        prefetch_dispatched=pf_dispatched,
        prefetch_hits=pf_hits,
        prefetch_saved_ms=pf_saved,
        max_parallel_reads_in_turn=_max_parallel_readonly_in_turn(all_turns),
        prefix_sha256=bundle.prefix_session.prefix_sha256,
        prefix_invariant_preserved=invariant_ok,
        tool_names_used=_collect_tool_names(all_turns),
        turns=[t.to_dict() for t in all_turns],
        subagent_metrics=subagent_metrics,
    )


# ---------------------------------------------------------------------------
# Individual Live Task Runners
# ---------------------------------------------------------------------------


async def _run_task1_fix_bug_and_verify(
    app: Any,
    model_id: str,
    task_root: Path,
    *,
    max_turns: int,
    max_tokens: int,
) -> TaskEvalResult:
    workspace = build_task1_bugfix_workspace(task_root / "repo")
    bundle = _build_harness_bundle(workspace, task_root / "state")

    baseline_pytest = _run_pytest_verification(workspace)
    assert baseline_pytest["exit_code"] != 0, "Task 1 baseline pytest must initially fail"

    prompt = (
        "This repository contains `stats_lib.py` and failing unit tests in `test_stats.py`.\n"
        "Please:\n"
        "1. Use `list_dir` and `read_file` to inspect `stats_lib.py` and `test_stats.py`.\n"
        "2. Run `pytest -q` using `run_shell` to observe the exact failing tests.\n"
        "3. Fix all bugs in `stats_lib.py` using surgical `edit_file` calls.\n"
        "4. Re-run `pytest -q` via `run_shell` to verify all tests pass (exit code 0), "
        "then concisely summarize the root causes and fixes."
    )

    t0 = time.perf_counter()
    async with SGAgent(
        app=app,
        model=model_id,
        tools=bundle.tools,
        tool_registry=bundle.registry,
        prefix_context=bundle.prefix_session,
        memory_skills=bundle.memory_store,
        workspace_root=workspace,
        effort_router=AdaptiveEffortRouter(base_effort="low"),
        max_turns=max_turns,
        max_consecutive_errors=max_turns,
        max_tokens=max_tokens,
        temperature=0.0,
        agent_id="task1-bugfix",
    ) as agent:
        run_res = await agent.run(prompt)
    elapsed_s = time.perf_counter() - t0

    final_pytest = _run_pytest_verification(workspace)
    used_tools = set(_collect_tool_names(run_res.turns))

    failures: list[str] = []
    if not final_pytest["passed"]:
        failures.append(
            f"Final pytest failed (exit_code={final_pytest['exit_code']}): "
            f"{final_pytest['stdout'][:300]}"
        )
    if not (used_tools & {"read_file", "list_dir"}):
        failures.append("Agent did not inspect workspace files with read_file/list_dir")
    if not (used_tools & {"edit_file", "write_file"}):
        failures.append("Agent did not apply any file edit")
    if "run_shell" not in used_tools:
        failures.append("Agent did not run pytest via run_shell")
    if not bundle.prefix_session.verify_prefix_invariant():
        failures.append("PrefixLockedSession invariant violated")

    return _summarize_task_from_run(
        task_id="fix_bug_and_verify",
        title="Autonomous Bug Hunt & Fix",
        passed=not failures,
        failure_reasons=failures,
        verification_details={
            "baseline_pytest_exit_code": baseline_pytest["exit_code"],
            "final_pytest": final_pytest,
            "tools_used_unique": sorted(used_tools),
        },
        wall_clock_s=elapsed_s,
        bundle=bundle,
        primary_result=run_res,
    )


async def _run_task2_multi_file_prefetch_qa(
    app: Any,
    model_id: str,
    task_root: Path,
    *,
    max_turns: int,
    max_tokens: int,
) -> TaskEvalResult:
    workspace = build_task2_investigation_workspace(task_root / "repo")
    before_hashes = _snapshot_file_hashes(workspace)
    bundle = _build_harness_bundle(workspace, task_root / "state")

    prompt = (
        "Investigate this 6-module Python codebase using read-only tools ONLY.\n"
        "First call `glob_files` with pattern `*.py` to list all Python modules. "
        "Next, issue multiple `read_file` calls IN THE SAME TURN to inspect all 6 modules in parallel "
        "(`config.py`, `auth.py`, `rate_limiter.py`, `storage.py`, `replication.py`, `gateway.py`).\n"
        "Then provide a concise architectural answer citing the EXACT file names, EXACT function/method "
        "names, and EXACT numeric constants for:\n"
        "1. The write pipeline entry method in `gateway.py` and the exact 3 downstream functions/methods "
        "it calls in order.\n"
        "2. The exact integer values of `DEFAULT_CLUSTER_PORT`, `TOKEN_TTL_SECONDS`, `BURST_CAPACITY`, "
        "`MAX_SHARD_BYTES`, and `SYNC_TIMEOUT_MS` along with the file defining each constant.\n"
        "3. The exact function name in `storage.py` that computes the shard index."
    )

    t0 = time.perf_counter()
    async with SGAgent(
        app=app,
        model=model_id,
        tools=bundle.tools,
        tool_registry=bundle.registry,
        prefix_context=bundle.prefix_session,
        memory_skills=bundle.memory_store,
        workspace_root=workspace,
        effort_router=AdaptiveEffortRouter(base_effort="low"),
        max_turns=max_turns,
        max_consecutive_errors=max_turns,
        max_tokens=max_tokens,
        temperature=0.0,
        agent_id="task2-qa",
    ) as agent:
        run_res = await agent.run(prompt)
    elapsed_s = time.perf_counter() - t0

    after_hashes = _snapshot_file_hashes(workspace)
    used_tools = _collect_tool_names(run_res.turns)
    mutating_used = [t for t in used_tools if t in _ALL_MUTATING_TOOL_NAMES]

    files_read: set[str] = set()
    for turn in run_res.turns:
        for rec in turn.tool_records:
            if rec.name == "read_file" and isinstance(rec.arguments, dict):
                p = str(rec.arguments.get("path", "")).strip()
                if p:
                    files_read.add(Path(p).name)

    factual_checks = _check_factual_assertions(
        run_res.final_answer,
        [
            ("file_gateway", r"\bgateway\.py\b"),
            ("file_config", r"\bconfig\.py\b"),
            ("file_auth", r"\bauth\.py\b"),
            ("file_rate_limiter", r"\brate_limiter\.py\b"),
            ("file_storage", r"\bstorage\.py\b"),
            ("file_replication", r"\breplication\.py\b"),
            ("fn_handle_write", r"\bhandle_write\b"),
            ("fn_verify_bearer_token", r"\bverify_bearer_token\b"),
            ("fn_allow_request", r"\ballow_request\b"),
            ("fn_broadcast_commit", r"\bbroadcast_commit\b"),
            ("fn_fnv1a_shard_index", r"\bfnv1a_shard_index\b"),
            ("const_port_7420", r"\b7420\b"),
            ("const_ttl_1800", r"\b1800\b"),
            ("const_burst_240", r"\b240\b"),
            ("const_shard_67108864", r"\b67,?108,?864\b"),
            ("const_timeout_450", r"\b450\b"),
        ],
    )
    missing_facts = [k for k, ok in factual_checks.items() if not ok]

    failures: list[str] = []
    if not run_res.success:
        failures.append(f"Agent stopped unsuccessfully: {run_res.stop_reason} ({run_res.error})")
    if missing_facts:
        failures.append(f"Missing factual assertions in final answer: {missing_facts}")
    if mutating_used:
        failures.append(f"Unexpected mutating tool calls during read-only QA: {mutating_used}")
    if before_hashes != after_hashes:
        failures.append("Workspace files were modified during read-only investigation")
    if len(files_read) < 4:
        failures.append(f"Expected >= 4 distinct modules read, got {sorted(files_read)}")
    if run_res.total_prefetch_hits < 1:
        failures.append("Expected >= 1 mid-stream read-only prefetch hit")

    return _summarize_task_from_run(
        task_id="multi_file_prefetch_qa",
        title="Multi-File Codebase Investigation",
        passed=not failures,
        failure_reasons=failures,
        verification_details={
            "factual_checks": factual_checks,
            "factual_checks_passed": sum(1 for v in factual_checks.values() if v),
            "factual_checks_total": len(factual_checks),
            "distinct_files_read": sorted(files_read),
            "mutating_calls": mutating_used,
            "workspace_unchanged": before_hashes == after_hashes,
        },
        wall_clock_s=elapsed_s,
        bundle=bundle,
        primary_result=run_res,
    )


async def _run_task3_implement_feature_tdd(
    app: Any,
    model_id: str,
    task_root: Path,
    *,
    max_turns: int,
    max_tokens: int,
) -> TaskEvalResult:
    workspace = build_task3_tdd_workspace(task_root / "repo")
    bundle = _build_harness_bundle(workspace, task_root / "state")

    baseline_pytest = _run_pytest_verification(workspace)
    assert baseline_pytest["exit_code"] != 0, "Task 3 baseline pytest must initially fail"

    prompt = (
        "Implement the missing methods of `RingBuffer` in `ring_buffer.py` using Test-Driven Development.\n"
        "Please:\n"
        "1. Read `ring_buffer.py` and `test_ring_buffer.py` using `read_file`.\n"
        "2. Run `pytest -q` via `run_shell` to confirm the initial failing tests.\n"
        "3. Implement all missing methods (`is_empty`, `is_full`, `__len__`, `push`, `pop`, `peek`, "
        "`clear`, `to_list`) in `ring_buffer.py` using `edit_file` or `write_file`. "
        "Note that `push(item)` must return `True` if it overwrote an oldest element when full and "
        "`False` otherwise, and `None` must be supported as a valid stored item.\n"
        "4. Run `pytest -q` via `run_shell`. If any test fails, diagnose the failure, fix "
        "`ring_buffer.py`, and re-run `pytest -q` until all tests pass (exit code 0).\n"
        "5. Concisely summarize your implementation and test results."
    )

    t0 = time.perf_counter()
    async with SGAgent(
        app=app,
        model=model_id,
        tools=bundle.tools,
        tool_registry=bundle.registry,
        prefix_context=bundle.prefix_session,
        memory_skills=bundle.memory_store,
        workspace_root=workspace,
        effort_router=AdaptiveEffortRouter(base_effort="low"),
        max_turns=max_turns,
        max_consecutive_errors=max_turns,
        max_tokens=max_tokens,
        temperature=0.0,
        agent_id="task3-tdd",
    ) as agent:
        run_res = await agent.run(prompt)
    elapsed_s = time.perf_counter() - t0

    final_pytest = _run_pytest_verification(workspace)
    used_tools = set(_collect_tool_names(run_res.turns))
    efforts = [t.effort for t in run_res.turns]
    escalated = any(e in ("high", "xhigh") for e in efforts)

    failures: list[str] = []
    if not final_pytest["passed"]:
        failures.append(
            f"Final pytest failed (exit_code={final_pytest['exit_code']}): "
            f"{final_pytest['stdout'][:300]}"
        )
    if not (used_tools & {"edit_file", "write_file"}):
        failures.append("Agent did not write or edit ring_buffer.py")
    if "run_shell" not in used_tools:
        failures.append("Agent did not execute pytest via run_shell")
    if not bundle.prefix_session.verify_prefix_invariant():
        failures.append("PrefixLockedSession invariant violated")

    return _summarize_task_from_run(
        task_id="implement_feature_tdd",
        title="New Feature Implementation + Unit Tests (TDD)",
        passed=not failures,
        failure_reasons=failures,
        verification_details={
            "baseline_pytest_exit_code": baseline_pytest["exit_code"],
            "final_pytest": final_pytest,
            "effort_sequence": efforts,
            "effort_escalated": escalated,
            "tools_used_unique": sorted(used_tools),
        },
        wall_clock_s=elapsed_s,
        bundle=bundle,
        primary_result=run_res,
    )


async def _run_task4_parallel_subagent_audit(
    app: Any,
    model_id: str,
    task_root: Path,
    *,
    max_turns: int,
    max_tokens: int,
) -> TaskEvalResult:
    workspace = build_task4_subagent_workspace(task_root / "repo")
    before_hashes = _snapshot_file_hashes(workspace)
    bundle = _build_harness_bundle(workspace, task_root / "state")

    t0 = time.perf_counter()
    async with SGAgent(
        app=app,
        model=model_id,
        tools=bundle.tools,
        tool_registry=bundle.registry,
        prefix_context=bundle.prefix_session,
        memory_skills=bundle.memory_store,
        workspace_root=workspace,
        effort_router=AdaptiveEffortRouter(base_effort="low"),
        max_turns=max_turns,
        max_consecutive_errors=max_turns,
        max_tokens=max_tokens,
        temperature=0.0,
        agent_id="task4-parent",
    ) as parent:
        # Phase 1: Warm shared workspace context into RadixPrefixCache (list_dir + README.md)
        warmup_res = await parent.run(
            "Call `list_dir` with `path='.'` and `read_file` with `path='README.md'`. "
            "Then reply in ONE concise sentence naming the three subsystem modules.",
            max_turns=4,
        )

        # Phase 2: Fork 3 concurrent read-only subagents sharing the parent's exact prefix!
        sub_tasks = [
            (
                "Call `read_file` with `path='billing.py'`. Report in 2 concise sentences: "
                "(a) the exact numeric values of `INVOICE_GRACE_DAYS` and `TAX_RATE_BPS`, "
                "(b) the main function name, and (c) the exact AUDIT_FINDING."
            ),
            (
                "Call `read_file` with `path='ledger.py'`. Report in 2 concise sentences: "
                "(a) the exact values of `MAX_BATCH_ENTRIES` and `HASH_ALGORITHM`, "
                "(b) the main function name, and (c) the exact AUDIT_FINDING."
            ),
            (
                "Call `read_file` with `path='fraud.py'`. Report in 2 concise sentences: "
                "(a) the exact numeric values of `VELOCITY_WINDOW_SEC` and `RISK_BLOCK_THRESHOLD`, "
                "(b) the main function name, and (c) the exact AUDIT_FINDING."
            ),
        ]
        sub_results = await parent.spawn_read_only_subagents(
            tasks=sub_tasks,
            max_concurrency=3,
            max_turns=4,
            reasoning_effort="low",
            share_parent_prefix=True,
        )

        # Verify hard read-only guard on a forked read-only agent directly (defense-in-depth probe)
        ro_probe_agent = SGAgent(
            app=app,
            model=model_id,
            tool_registry=bundle.registry,
            workspace_root=workspace,
            readonly_only=True,
            agent_id="task4-ro-guard-probe",
        )
        try:
            guard_resp = await ro_probe_agent.dispatcher.execute(
                "edit_file",
                {"path": "billing.py", "target": "14", "replacement": "999"},
            )
            guard_blocked = (
                isinstance(guard_resp, dict)
                and guard_resp.get("ok") is False
                and "not permitted" in str(guard_resp.get("error", "")).lower()
            )
        finally:
            await ro_probe_agent.aclose()

        # Phase 3: Parent synthesizes all 3 child audit reports (append-only, preserving KV cache!)
        synthesis_prompt = (
            "Here are the verified findings from the 3 concurrent read-only subagents:\n\n"
            f"[Subagent 1 — billing.py]\n{sub_results[0].final_answer}\n\n"
            f"[Subagent 2 — ledger.py]\n{sub_results[1].final_answer}\n\n"
            f"[Subagent 3 — fraud.py]\n{sub_results[2].final_answer}\n\n"
            "Without calling any more tools, produce a concise consolidated security & correctness "
            "audit summary covering all three modules (`billing.py`, `ledger.py`, `fraud.py`), "
            "citing every exact constant, function name, and audit finding."
        )
        synth_res = await parent.run(synthesis_prompt, tool_choice="none", max_turns=2)

    elapsed_s = time.perf_counter() - t0
    after_hashes = _snapshot_file_hashes(workspace)

    # Measure Turn-1 shared-prefix cache reuse across all 3 forked children!
    child_turn1_hits = [
        r.turns[0].prefix_hit_rate if r.turns else 0.0 for r in sub_results
    ]
    child_turn1_cached = [
        r.turns[0].cached_tokens if r.turns else 0 for r in sub_results
    ]
    child_turn1_prompt = [
        r.turns[0].prompt_tokens if r.turns else 0 for r in sub_results
    ]
    mean_child_turn1_hit = (
        sum(child_turn1_hits) / len(child_turn1_hits) if child_turn1_hits else 0.0
    )

    child_mutating_calls = 0
    child_turns: list[TurnTelemetry] = []
    for sr in sub_results:
        for turn in sr.turns:
            child_turns.append(turn)
            for rec in turn.tool_records:
                if rec.name in _ALL_MUTATING_TOOL_NAMES and not rec.is_error:
                    child_mutating_calls += 1

    # Check factual synthesis assertions across all 3 audited modules
    combined_synthesis = synth_res.final_answer
    factual_checks = _check_factual_assertions(
        combined_synthesis,
        [
            ("mod_billing", r"\bbilling\.py\b"),
            ("mod_ledger", r"\bledger\.py\b"),
            ("mod_fraud", r"\bfraud\.py\b"),
            ("billing_const_14", r"\b14\b"),
            ("billing_const_825", r"\b825\b"),
            ("billing_fn", r"\bcompute_invoice_total\b"),
            ("billing_finding", r"late.?fee|discount"),
            ("ledger_const_512", r"\b512\b"),
            ("ledger_const_sha256", r"\bsha256\b"),
            ("ledger_fn", r"\bappend_journal_entry\b"),
            ("ledger_finding", r"idempotency|dedup|retr"),
            ("fraud_const_300", r"\b300\b"),
            ("fraud_const_85", r"\b85\b"),
            ("fraud_fn", r"\bscore_transaction\b"),
            ("fraud_finding", r"negative|velocity|bypass"),
        ],
    )
    missing_facts = [k for k, ok in factual_checks.items() if not ok]

    failures: list[str] = []
    if not warmup_res.success:
        failures.append(f"Parent warmup failed: {warmup_res.stop_reason} ({warmup_res.error})")
    if not all(sr.success for sr in sub_results):
        bad = [(sr.agent_id, sr.stop_reason, sr.error) for sr in sub_results if not sr.success]
        failures.append(f"One or more read-only subagents failed: {bad}")
    if mean_child_turn1_hit <= 0.70:
        failures.append(
            f"Mean child Turn-1 shared-prefix hit rate {mean_child_turn1_hit:.3f} <= 0.70 "
            f"(per-child={[round(x, 3) for x in child_turn1_hits]})"
        )
    if any(h <= 0.70 for h in child_turn1_hits):
        failures.append(
            f"Not all children achieved >70% Turn-1 prefix reuse: "
            f"{[round(x, 3) for x in child_turn1_hits]}"
        )
    if child_mutating_calls > 0:
        failures.append(f"Read-only subagents executed {child_mutating_calls} mutating calls!")
    if not guard_blocked:
        failures.append("Read-only dispatcher guard failed to block edit_file probe")
    if before_hashes != after_hashes:
        failures.append("Workspace files were modified during read-only subagent audit")
    if missing_facts:
        failures.append(f"Synthesis missing factual audit assertions: {missing_facts}")

    # Combine parent warmup + synthesis turns as primary trajectory, child turns as extra_turns
    combined_parent = AgentRunResult(
        final_answer=synth_res.final_answer,
        transcript=synth_res.transcript,
        turns=list(warmup_res.turns) + list(synth_res.turns),
        model=model_id,
        success=warmup_res.success and synth_res.success,
        stop_reason=synth_res.stop_reason,
        error=synth_res.error or warmup_res.error,
        total_wall_clock_ms=elapsed_s * 1000.0,
        agent_id="task4-parent",
        task="parallel_subagent_audit",
        subagent_results=sub_results,
    )

    sub_metrics = {
        "num_children": len(sub_results),
        "children_succeeded": sum(1 for sr in sub_results if sr.success),
        "child_turn1_prefix_hit_rates": [round(x, 4) for x in child_turn1_hits],
        "child_turn1_cached_tokens": child_turn1_cached,
        "child_turn1_prompt_tokens": child_turn1_prompt,
        "mean_child_turn1_prefix_hit_rate": round(mean_child_turn1_hit, 4),
        "mutating_calls_executed": child_mutating_calls,
        "readonly_guard_probe_blocked": guard_blocked,
        "workspace_unchanged": before_hashes == after_hashes,
        "children": [
            {
                "agent_id": sr.agent_id,
                "success": sr.success,
                "turns": len(sr.turns),
                "turn1_prefix_hit_rate": round(
                    sr.turns[0].prefix_hit_rate if sr.turns else 0.0, 4
                ),
                "tool_calls": sr.total_tool_calls_executed,
                "prefetch_hits": sr.total_prefetch_hits,
                "wall_clock_ms": round(sr.total_wall_clock_ms, 2),
                "final_answer_preview": sr.final_answer[:220],
            }
            for sr in sub_results
        ],
    }

    return _summarize_task_from_run(
        task_id="parallel_subagent_audit",
        title="Concurrent 3-Way Forked Read-Only Subagent Research",
        passed=not failures,
        failure_reasons=failures,
        verification_details={
            "factual_checks": factual_checks,
            "factual_checks_passed": sum(1 for v in factual_checks.values() if v),
            "factual_checks_total": len(factual_checks),
            "mean_child_turn1_prefix_hit_rate": round(mean_child_turn1_hit, 4),
            "readonly_guard_probe_blocked": guard_blocked,
            "workspace_unchanged": before_hashes == after_hashes,
        },
        wall_clock_s=elapsed_s,
        bundle=bundle,
        primary_result=combined_parent,
        extra_turns=child_turns,
        subagent_metrics=sub_metrics,
    )


# ---------------------------------------------------------------------------
# Report Rendering (JSON + Markdown)
# ---------------------------------------------------------------------------


def _default_report_paths(
    model_ref: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    lower = model_ref.lower()
    if "gemma-4-26b" in lower or "gemma_4_26b" in lower:
        stem = "harness_eval_gemma4_26b_m5_pro"
    elif "muse-glimmer" in lower or "muse_glimmer" in lower:
        stem = "harness_eval_muse_glimmer_m5_pro"
    elif "qwen3-4b" in lower or "qwen3_4b" in lower:
        stem = "harness_eval_m5_pro"
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", lower).strip("_")[:40] or "local"
        stem = f"harness_eval_{slug}_m5_pro"
    return output_dir / f"{stem}.json", output_dir / f"{stem}.md"


def render_markdown_report(report: HarnessEvalBenchmarkReport) -> str:
    """Render a crisp, quantitative Markdown report for the 4-task live harness benchmark."""
    hw = report.hardware
    lines = [
        f"# SG-Harness + SG-Infer Live Real-Repo Autonomous Benchmark (`{report.model}`)",
        "",
        f"- **Hardware:** `{hw.get('device_name', 'Apple Silicon')}` (`{hw.get('architecture', 'unknown')}`), "
        f"**NAX={hw.get('nax_available', False)}**, Peak Bandwidth **{hw.get('peak_bandwidth_gbs', 307.0)} GB/s**",
        f"- **Model:** `{report.model}` (`{report.model_family}`, `{report.precision}`, "
        f"**{report.model_bytes / (1024**3):.3f} GB**)",
        f"- **Resolved Path:** `{report.resolved_model_path}`",
        f"- **Overall Task Pass Rate:** **{report.tasks_passed}/{report.tasks_total}** "
        f"(**{report.pass_rate * 100:.1f}%**) in **{report.total_wall_clock_s:.2f} s**",
        f"- **Tool Call Validity (`01-calls` + `llguidance`):** Parse **{report.overall_tool_parse_valid_rate * 100:.1f}%**, "
        f"Schema **{report.overall_tool_schema_valid_rate * 100:.1f}%** ({report.overall_tool_calls} total tool calls)",
        f"- **Warm `RadixPrefixCache` Hit Rate:** **{report.overall_warm_prefix_hit_rate * 100:.1f}%** | "
        f"**Subagent Turn-1 Shared-Prefix Hit:** **{report.subagent_turn1_mean_prefix_hit_rate * 100:.1f}%**",
        f"- **Mid-Stream Speculative Read-Only Prefetch:** **{report.overall_prefetch_hits}** hits "
        f"({report.overall_prefetch_dispatched} dispatched, **{report.overall_prefetch_saved_ms:.2f} ms** wall-clock saved)",
        f"- **AdaptiveEffortRouter Escalation Observed:** `{report.effort_escalation_observed}` | "
        f"**All Prefix Invariants Intact:** `{report.all_prefix_invariants_preserved}`",
        "",
        "## Task-by-Task Scoreboard",
        "",
        "| Task ID | Title | Pass | Wall (s) | Turns | Tools (Schema %) | Warm Prefix Hit | Prefetch Hits (Saved) | Effort Trajectory |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for t in report.tasks:
        status = "PASS" if t.passed else "FAIL"
        efforts = " -> ".join(t.effort_sequence) if t.effort_sequence else "n/a"
        lines.append(
            f"| `{t.task_id}` | {t.title} | **{status}** | {t.wall_clock_s:.2f} | {t.num_turns} | "
            f"{t.total_tool_calls} ({t.tool_schema_valid_rate * 100:.0f}%) | "
            f"**{t.warm_prefix_hit_rate * 100:.1f}%** | "
            f"{t.prefetch_hits} ({t.prefetch_saved_ms:.1f} ms) | `{efforts}` |"
        )

    lines.extend(["", "## Detailed Task Verification", ""])
    for t in report.tasks:
        lines.append(f"### `{t.task_id}` — {t.title} ({'PASS' if t.passed else 'FAIL'})")
        lines.append("")
        lines.append(
            f"- **Latency & Throughput:** wall=`{t.wall_clock_s:.2f}s`, mean TTFT=`{t.mean_ttft_ms:.1f} ms`, "
            f"mean decode=`{t.mean_decode_tok_s:.1f} tok/s`, prompt/cached/completion=`{t.total_prompt_tokens}/{t.total_cached_tokens}/{t.total_completion_tokens}`"
        )
        lines.append(
            f"- **Tools & Prefetch:** calls=`{t.total_tool_calls}`, parse=`{t.tool_parse_valid_rate*100:.1f}%`, "
            f"schema=`{t.tool_schema_valid_rate*100:.1f}%`, errors=`{t.tool_errors}`, "
            f"max_parallel_reads=`{t.max_parallel_reads_in_turn}`, prefetch_hits=`{t.prefetch_hits}` (`-{t.prefetch_saved_ms:.2f} ms`)"
        )
        lines.append(
            f"- **PrefixLock:** `sha256={t.prefix_sha256[:16]}...`, intact=`{t.prefix_invariant_preserved}`, "
            f"warm_hit=`{t.warm_prefix_hit_rate*100:.1f}%`"
        )
        lines.append(
            f"- **Effort Routing:** `{' -> '.join(t.effort_sequence)}` "
            f"(reasons: `{', '.join(t.effort_reasons)}`)"
        )

        vd = t.verification_details
        if "final_pytest" in vd:
            fp = vd["final_pytest"]
            lines.append(
                f"- **Real `pytest -q` Verification:** baseline_rc=`{vd.get('baseline_pytest_exit_code')}` -> "
                f"final_rc=`{fp['exit_code']}` (`{fp['stdout'].splitlines()[-1] if fp['stdout'] else ''}`)"
            )
        if "factual_checks_total" in vd:
            lines.append(
                f"- **Factual Ground-Truth Checks:** `{vd['factual_checks_passed']}/{vd['factual_checks_total']}` passed"
            )
        if t.subagent_metrics:
            sm = t.subagent_metrics
            lines.append(
                f"- **Concurrent 3-Way Read-Only Subagents:** succeeded=`{sm['children_succeeded']}/{sm['num_children']}`, "
                f"Turn-1 shared-prefix hits=`{[round(x * 100, 1) for x in sm['child_turn1_prefix_hit_rates']]}%` "
                f"(mean **{sm['mean_child_turn1_prefix_hit_rate']*100:.1f}%**), "
                f"mutating_calls=`{sm['mutating_calls_executed']}`, "
                f"ro_guard_blocked=`{sm['readonly_guard_probe_blocked']}`, "
                f"workspace_unchanged=`{sm['workspace_unchanged']}`"
            )
        if t.failure_reasons:
            lines.append(f"- **Failure Reasons:** `{'; '.join(t.failure_reasons)}`")
        lines.append("")

    if report.failure_modes_observed:
        lines.extend(["## Observed Harness Edge Cases / Notes", ""])
        for note in report.failure_modes_observed:
            lines.append(f"- {note}")
        lines.append("")

    pc = report.server_telemetry.get("prefix_cache", {})
    eng = report.server_telemetry.get("engine", {})
    lines.extend(
        [
            "## Live Server Telemetry Snapshot (`/v1/telemetry`)",
            "",
            f"- **Engine:** `optimized={eng.get('model_optimized')}`, `kv_cache={eng.get('kv_cache_mode')}`, "
            f"`dialect={eng.get('tool_dialect')}`, `speculative={eng.get('speculative_enabled')}`, "
            f"`grammar={eng.get('grammar_enabled')}`",
            f"- **GPU Throughput & Speculation:** avg_decode=`{report.server_telemetry.get('avg_decode_tok_s', 0)} tok/s`, "
            f"avg_tau=`{report.server_telemetry.get('avg_spec_tau', 1.0)}`, "
            f"jump_forward_tokens=`{report.server_telemetry.get('total_jump_forward_tokens', 0)}`, "
            f"avg_mbu=`{report.server_telemetry.get('avg_mbu_percent', 0)}%`",
            f"- **Requests Recorded:** `{report.server_telemetry.get('requests_recorded', 0)}` | "
            f"**RadixPrefixCache:** hits=`{pc.get('hits', 0)}`, misses=`{pc.get('misses', 0)}`, "
            f"token_hit_rate=`{pc.get('token_hit_rate', 0.0) * 100:.1f}%`, "
            f"cached_blocks=`{pc.get('ram_blocks', 0)}`",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public Benchmark Entry Point
# ---------------------------------------------------------------------------


def run_harness_eval_benchmark(
    model_ref: str = DEFAULT_EVAL_MODEL,
    *,
    task_ids: Sequence[str] | None = None,
    workspace_parent: str | Path | None = None,
    output_dir: str | Path | None = DEFAULT_RESULTS_DIR,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
    write_reports: bool = True,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    max_turns: int = 10,
    max_tokens: int = 1024,
    wired_memory: bool = False,
    backend: MLXLocalBackend | None = None,
    loaded_model: LoadedEvalModel | None = None,
) -> HarnessEvalBenchmarkReport:
    """Run the 4-task real-repo autonomous coding benchmark against a live local MLX server."""
    selected_tasks = tuple(task_ids) if task_ids is not None else TASK_IDS
    unknown = [t for t in selected_tasks if t not in TASK_IDS]
    if unknown:
        raise ValueError(f"Unknown task ID(s): {unknown}; valid tasks: {TASK_IDS}")

    hw = detect_hardware()
    t_suite_start = time.perf_counter()

    # Ensure active Python venv bin dir (containing pytest) is on PATH for run_shell tools!
    # IMPORTANT: Do NOT call .resolve() on sys.executable — venv python is a symlink to base python,
    # so .resolve().parent would escape .venv/bin and miss pytest!
    venv_bin = str(Path(sys.executable).parent)
    prev_path = os.environ.get("PATH", "")
    path_parts = prev_path.split(os.pathsep) if prev_path else []
    if venv_bin not in path_parts:
        os.environ["PATH"] = f"{venv_bin}{os.pathsep}{prev_path}" if prev_path else venv_bin

    owns_backend = backend is None
    active_loaded = loaded_model
    active_backend = backend

    try:
        if active_backend is None:
            if active_loaded is None:
                active_loaded = load_local_mlx_model(
                    model_ref,
                    quantize_bits=quantize_bits,
                    quantize_group_size=quantize_group_size,
                )
            active_backend = create_eval_backend(
                active_loaded,
                block_size=256,
                max_batch_size=4,
                wired_memory=wired_memory,
            )

        app = create_app(backend=active_backend)
        model_id = active_backend.model_id

        async def _run_all(base_tmp: Path) -> tuple[list[TaskEvalResult], dict[str, Any]]:
            runners = {
                "fix_bug_and_verify": _run_task1_fix_bug_and_verify,
                "multi_file_prefetch_qa": _run_task2_multi_file_prefetch_qa,
                "implement_feature_tdd": _run_task3_implement_feature_tdd,
                "parallel_subagent_audit": _run_task4_parallel_subagent_audit,
            }
            results: list[TaskEvalResult] = []
            for tid in selected_tasks:
                # Clear prefix cache and Metal allocator cache between completely independent task
                # workspaces so each task measures genuine within-task prefix reuse without Metal
                # cache bloat across long multi-task sessions!
                active_backend.prefix_cache.clear()
                mx.synchronize()
                gc.collect()
                mx.clear_cache()
                res = await runners[tid](
                    app,
                    model_id,
                    base_tmp / tid,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                )
                results.append(res)

            # Collect final live server telemetry snapshot
            async with SGAgent(
                app=app,
                model=model_id,
                workspace_root=base_tmp,
                fetch_server_telemetry=True,
            ) as tel_probe:
                server_tel = await tel_probe.fetch_telemetry() or {}
            return results, server_tel

        if workspace_parent is not None:
            ws_root = Path(workspace_parent).expanduser().resolve()
            ws_root.mkdir(parents=True, exist_ok=True)
            task_results, server_telemetry = asyncio.run(_run_all(ws_root))
        else:
            with tempfile.TemporaryDirectory(prefix="sg_harness_eval_") as tmp_dir:
                task_results, server_telemetry = asyncio.run(_run_all(Path(tmp_dir)))

        total_wall_s = time.perf_counter() - t_suite_start
        tasks_passed = sum(1 for r in task_results if r.passed)
        tasks_total = len(task_results)
        pass_rate = (tasks_passed / tasks_total) if tasks_total > 0 else 0.0

        tot_calls = sum(r.total_tool_calls for r in task_results)
        tot_parse_ok = sum(r.tool_parse_valid_count for r in task_results)
        tot_schema_ok = sum(r.tool_schema_valid_count for r in task_results)
        overall_parse = (tot_parse_ok / tot_calls) if tot_calls > 0 else 1.0
        overall_schema = (tot_schema_ok / tot_calls) if tot_calls > 0 else 1.0

        overall_warm_hit = (
            sum(r.warm_prefix_hit_rate for r in task_results) / len(task_results)
            if task_results
            else 0.0
        )
        overall_pf_disp = sum(r.prefetch_dispatched for r in task_results)
        overall_pf_hits = sum(r.prefetch_hits for r in task_results)
        overall_pf_saved = sum(r.prefetch_saved_ms for r in task_results)

        sub_task = next(
            (r for r in task_results if r.task_id == "parallel_subagent_audit"),
            None,
        )
        sub_turn1_hit = (
            float(sub_task.subagent_metrics.get("mean_child_turn1_prefix_hit_rate", 0.0))
            if (sub_task is not None and sub_task.subagent_metrics)
            else 0.0
        )
        sub_mutating = (
            int(sub_task.subagent_metrics.get("mutating_calls_executed", 0))
            if (sub_task is not None and sub_task.subagent_metrics)
            else 0
        )

        effort_escalated = any(r.effort_escalated for r in task_results)
        all_invariants = all(r.prefix_invariant_preserved for r in task_results)

        failure_modes: list[str] = []
        if active_loaded is not None and "gemma4" in active_loaded.model_family:
            failure_modes.append(
                "Gemma-4 native chat template uses <|tool_call>call:... syntax; bridged to "
                "<tool_call> JSON grammar via _Gemma4JsonToolTokenizerAdapter with optimize_model=False."
            )
        for r in task_results:
            for reason in r.failure_reasons:
                failure_modes.append(f"[{r.task_id}] {reason}")

        resolved_path_str = (
            str(active_loaded.resolved_path)
            if active_loaded is not None
            else str(resolve_local_model(model_ref) or model_ref)
        )
        model_family = (
            active_loaded.model_family
            if active_loaded is not None
            else str(getattr(active_backend, "model_type", "generic"))
        )
        precision = active_loaded.precision if active_loaded is not None else "loaded-backend"
        m_bytes = (
            active_loaded.model_bytes
            if active_loaded is not None
            else int(getattr(active_backend, "model_bytes", 0))
        )

        report = HarnessEvalBenchmarkReport(
            model=model_ref,
            resolved_model_path=resolved_path_str,
            model_family=model_family,
            precision=precision,
            model_bytes=m_bytes,
            hardware={
                "device_name": hw.device_name,
                "architecture": hw.architecture,
                "memory_size_gb": round(hw.memory_size_bytes / (1024**3), 2),
                "recommended_working_set_gib": round(
                    hw.recommended_working_set_bytes / (1024**3), 2
                ),
                "nax_available": hw.nax_available,
                "peak_bandwidth_gbs": hw.peak_bandwidth_gbs,
            },
            tasks_passed=tasks_passed,
            tasks_total=tasks_total,
            pass_rate=pass_rate,
            total_wall_clock_s=total_wall_s,
            overall_tool_calls=tot_calls,
            overall_tool_parse_valid_rate=overall_parse,
            overall_tool_schema_valid_rate=overall_schema,
            overall_warm_prefix_hit_rate=overall_warm_hit,
            overall_prefetch_dispatched=overall_pf_disp,
            overall_prefetch_hits=overall_pf_hits,
            overall_prefetch_saved_ms=overall_pf_saved,
            subagent_turn1_mean_prefix_hit_rate=sub_turn1_hit,
            subagent_mutating_calls_executed=sub_mutating,
            effort_escalation_observed=effort_escalated,
            all_prefix_invariants_preserved=all_invariants,
            tasks=task_results,
            server_telemetry=server_telemetry,
            failure_modes_observed=failure_modes,
        )

        if write_reports and (output_dir is not None or output_json is not None or output_md is not None):
            out_dir = Path(output_dir) if output_dir is not None else DEFAULT_RESULTS_DIR
            default_json, default_md = _default_report_paths(model_ref, out_dir)
            json_path = Path(output_json) if output_json is not None else default_json
            md_path = Path(output_md) if output_md is not None else default_md
            json_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.parent.mkdir(parents=True, exist_ok=True)

            report.json_report_path = str(json_path)
            report.md_report_path = str(md_path)

            json_path.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            md_path.write_text(render_markdown_report(report), encoding="utf-8")

        return report
    finally:
        os.environ["PATH"] = prev_path
        if owns_backend and active_backend is not None:
            active_backend.close()
        gc.collect()
        mx.clear_cache()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 4-task real-repo autonomous coding benchmark for sg-harness + sg-infer."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EVAL_MODEL,
        help=f"Local MLX model repo ID or path (default: {DEFAULT_EVAL_MODEL}).",
    )
    parser.add_argument(
        "--tasks",
        default="",
        help="Optional comma-separated subset of task IDs to run.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=4,
        help="In-memory quantization bits for unquantized FP models (default: 4; 0 to disable).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum turns per task (default: 10).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens per turn (default: 1024).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory for JSON + Markdown reports.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional explicit path for JSON report.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional explicit path for Markdown report.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write JSON/Markdown report files.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    q_bits = args.quantize_bits if args.quantize_bits > 0 else None

    report = run_harness_eval_benchmark(
        model_ref=args.model,
        task_ids=selected,
        output_dir=args.output_dir,
        output_json=args.output_json,
        output_md=args.output_md,
        write_reports=not args.no_write,
        quantize_bits=q_bits,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
    )

    print(render_markdown_report(report))
    if report.json_report_path:
        print(f"Saved JSON report: {report.json_report_path}")
    if report.md_report_path:
        print(f"Saved Markdown report: {report.md_report_path}")
    return 0 if report.tasks_passed == report.tasks_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
