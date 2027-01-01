"""Apples-to-Apples External Competitor Bake-Off Runner for Apple Silicon (`sg-infer`).

Supports head-to-head benchmarking against:
  1. Stock `mlx-lm` (in-process `mlx_lm.stream_generate` + `BatchGenerator` or isolated subprocess)
  2. `llama.cpp` Metal 4 (`llama-bench` / `llama-cli` / `llama-server` on local GGUF models)
  3. `muse-inference` (Meta's first-party standalone Muse engine, with clean isolated-venv
     installer at `~/.cache/sg-infer/competitors/muse-venv` and HTTP/CLI adapter on `127.0.0.1:8000/v1`)
  4. Generic OpenAI-Compatible Local Server HTTP Benchmark Client (`sg-infer serve`,
     `mlx_lm.server`, `llama-server`, `muse-inference serve`, `omlx serve`, Jan AI Cortex, LM Studio)
     measuring Cold TTFT, Warm TTFT (prefix cache hit), Decode `tok/s`, ITL p50/p95/p99,
     and concurrent `C = 1, 2, 4` throughput via async SSE streaming!
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import importlib
import json
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np

from sg_infer.bench.telemetry import disk_free_gib, model_parameter_bytes
from sg_infer.config import DEFAULT_RESULTS_DIR, MIN_FREE_DISK_GIB, detect_hardware, resolve_local_model

DEFAULT_COMPETITORS_CACHE_DIR = Path.home() / ".cache" / "sg-infer" / "competitors"
DEFAULT_MUSE_VENV_DIR = DEFAULT_COMPETITORS_CACHE_DIR / "muse-venv"

# Long deterministic shared system prompt (>320 tokens so 256-token block prefix caches hit cleanly!)
_DEFAULT_SHARED_SYSTEM_PROMPT: str = (
    "You are an expert Apple Silicon M5 Pro systems and inference-engine engineer.\n"
    "Core guidelines:\n"
    + "\n".join(
        f"- Guideline {i:02d}: Analyze Apple Silicon Metal 4 Neural Accelerators (NAX), "
        "307 GB/s unified memory bandwidth, block-hashed radix prefix caching, speculative "
        "decoding verification ridges, and quantized KV cache rollback invariants precisely."
        for i in range(1, 18)
    )
)

_DEFAULT_CONCURRENT_PROMPTS: tuple[str, ...] = (
    "Write a concise Python LRU cache class with O(1) get and put.",
    "Explain why batch=1 LLM decode is memory-bandwidth bound on Apple Silicon.",
    "Summarize how radix prefix caching cuts multi-turn agent TTFT below 100ms.",
    "Compare FP16 KV cache, 4-bit quantized KV cache, and 3-bit TurboQuant.",
)


@dataclass
class CompetitorInstallStatus:
    name: str
    installed: bool
    version: str | None = None
    binary_path: str | None = None
    venv_path: str | None = None
    install_hint: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "installed": self.installed,
            "version": self.version,
            "binary_path": self.binary_path,
            "venv_path": self.venv_path,
            "install_hint": self.install_hint,
            "details": self.details,
        }


def _itl_percentiles(itl_ms: Sequence[float]) -> dict[str, float]:
    if not itl_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(itl_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _run_quick_cmd(cmd: Sequence[str], timeout_s: float = 5.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


# ---------------------------------------------------------------------------
# 1. Competitor Discovery & Isolated `muse-inference` Venv Installer
# ---------------------------------------------------------------------------


def find_muse_inference_binary(venv_dir: Path = DEFAULT_MUSE_VENV_DIR) -> Path | None:
    """Locate `muse-inference` binary in isolated competitor venv or PATH."""
    isolated = Path(venv_dir).expanduser() / "bin" / "muse-inference"
    if isolated.exists() and isolated.is_file():
        return isolated
    in_path = shutil.which("muse-inference")
    if in_path:
        return Path(in_path)
    return None


def ensure_muse_inference_venv(
    venv_dir: Path = DEFAULT_MUSE_VENV_DIR,
    *,
    install_if_missing: bool = False,
    python_version: str = "3.12",
) -> CompetitorInstallStatus:
    """Check (and optionally install) Meta's `muse-inference` into an isolated venv.

    Strictly isolated from the main `.venv` under
    `~/.cache/sg-infer/competitors/muse-venv`.
    """
    vdir = Path(venv_dir).expanduser()
    bin_path = find_muse_inference_binary(vdir)

    if bin_path is None and install_if_missing:
        if disk_free_gib("/") < MIN_FREE_DISK_GIB:
            return CompetitorInstallStatus(
                name="muse-inference",
                installed=False,
                venv_path=str(vdir),
                install_hint="Free disk space below SG_INFER_MIN_FREE_GIB guard; skipped install.",
            )
        vdir.parent.mkdir(parents=True, exist_ok=True)
        uv_bin = shutil.which("uv")
        if uv_bin:
            rc1, _, err1 = _run_quick_cmd([uv_bin, "venv", str(vdir), "--python", python_version], timeout_s=60.0)
            if rc1 != 0:
                return CompetitorInstallStatus(
                    name="muse-inference",
                    installed=False,
                    venv_path=str(vdir),
                    install_hint=f"uv venv failed: {err1}",
                )
            rc2, _, err2 = _run_quick_cmd(
                [uv_bin, "pip", "install", "--python", str(vdir / "bin" / "python"), "muse-inference"],
                timeout_s=180.0,
            )
            if rc2 != 0:
                return CompetitorInstallStatus(
                    name="muse-inference",
                    installed=False,
                    venv_path=str(vdir),
                    install_hint=f"uv pip install muse-inference failed: {err2}",
                )
        else:
            py_bin = shutil.which("python3") or "python3"
            rc1, _, err1 = _run_quick_cmd([py_bin, "-m", "venv", str(vdir)], timeout_s=60.0)
            if rc1 != 0:
                return CompetitorInstallStatus(
                    name="muse-inference",
                    installed=False,
                    venv_path=str(vdir),
                    install_hint=f"python3 -m venv failed: {err1}",
                )
            rc2, _, err2 = _run_quick_cmd(
                [str(vdir / "bin" / "pip"), "install", "muse-inference"], timeout_s=180.0
            )
            if rc2 != 0:
                return CompetitorInstallStatus(
                    name="muse-inference",
                    installed=False,
                    venv_path=str(vdir),
                    install_hint=f"pip install muse-inference failed: {err2}",
                )
        bin_path = find_muse_inference_binary(vdir)

    if bin_path is None:
        return CompetitorInstallStatus(
            name="muse-inference",
            installed=False,
            venv_path=str(vdir),
            install_hint=(
                f"uv venv {vdir} --python 3.12 && "
                f"uv pip install --python {vdir}/bin/python muse-inference"
            ),
        )

    rc, out, err = _run_quick_cmd([str(bin_path), "--version"], timeout_s=10.0)
    version = (out or err).splitlines()[0].strip() if rc == 0 and (out or err) else "installed"
    return CompetitorInstallStatus(
        name="muse-inference",
        installed=True,
        version=version,
        binary_path=str(bin_path),
        venv_path=str(vdir) if str(bin_path).startswith(str(vdir)) else None,
        install_hint=f"{bin_path} serve --host 127.0.0.1 --port 8000",
        details={"default_url": "http://127.0.0.1:8000/v1"},
    )


def probe_competitors(muse_venv_dir: Path = DEFAULT_MUSE_VENV_DIR) -> dict[str, dict[str, Any]]:
    """Probe local availability of all Apple Silicon inference competitors without mutating host state."""
    # 1. Stock mlx-lm
    mlx_status = CompetitorInstallStatus(
        name="mlx-lm",
        installed=True,
        version=getattr(mlx_lm, "__version__", "unknown"),
        binary_path=shutil.which("mlx_lm.generate"),
        install_hint="Included in sg-infer .venv",
        details={"server_module": "mlx_lm.server"},
    )

    # 2. llama.cpp Metal 4
    llama_bench = shutil.which("llama-bench")
    llama_cli = shutil.which("llama-cli")
    llama_server = shutil.which("llama-server")
    llama_installed = bool(llama_bench or llama_cli or llama_server)
    llama_ver: str | None = None
    if llama_cli:
        rc, out, err = _run_quick_cmd([llama_cli, "--version"], timeout_s=5.0)
        if rc == 0:
            llama_ver = (out or err).splitlines()[0].strip()
    elif llama_bench:
        llama_ver = "installed"

    brew_bin = shutil.which("brew")
    llama_status = CompetitorInstallStatus(
        name="llama.cpp",
        installed=llama_installed,
        version=llama_ver,
        binary_path=llama_bench or llama_cli or llama_server,
        install_hint="brew install llama.cpp",
        details={
            "llama_bench": llama_bench,
            "llama_cli": llama_cli,
            "llama_server": llama_server,
            "homebrew_available": bool(brew_bin),
        },
    )

    # 3. muse-inference (isolated venv)
    muse_status = ensure_muse_inference_venv(venv_dir=muse_venv_dir, install_if_missing=False)

    # 4. oMLX / OpenAI-compatible external local server
    omlx_bin = shutil.which("omlx")
    omlx_status = CompetitorInstallStatus(
        name="omlx",
        installed=bool(omlx_bin),
        version="installed" if omlx_bin else None,
        binary_path=omlx_bin,
        install_hint="Pass any local OpenAI-compatible server URL to benchmark_openai_server(base_url=...)",
        details={"supported_servers": ["sg-infer serve", "mlx_lm.server", "llama-server", "muse-inference serve", "omlx serve", "LM Studio", "Jan AI Cortex"]},
    )

    return {
        "mlx_lm": mlx_status.to_dict(),
        "llama_cpp": llama_status.to_dict(),
        "muse_inference": muse_status.to_dict(),
        "omlx": omlx_status.to_dict(),
    }


# ---------------------------------------------------------------------------
# 2. Stock `mlx-lm` Competitor Runner (In-Process or Subprocess)
# ---------------------------------------------------------------------------


def benchmark_stock_mlx_lm(
    model_path: str | Path,
    *,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    max_tokens: int = 96,
    concurrencies: Sequence[int] = (1, 2, 4),
    concurrency_max_tokens: int = 32,
    mode: str = "in_process",
) -> dict[str, Any]:
    """Benchmark unmodified stock `mlx-lm` (`mlx_lm.stream_generate` + `BatchGenerator`)."""
    resolved = resolve_local_model(str(model_path)) or Path(model_path).expanduser()
    if not resolved.exists():
        return {"name": "mlx-lm", "status": "error", "reason": f"Model path not found: {model_path}"}

    if mode == "subprocess":
        t0 = time.perf_counter()
        rc, out, err = _run_quick_cmd(
            [
                shutil.which("python") or "python3",
                "-m",
                "mlx_lm.generate",
                "--model",
                str(resolved),
                "--prompt",
                "Write a concise Python LRU cache class using OrderedDict.",
                "--max-tokens",
                str(max_tokens),
                "--temp",
                "0.0",
            ],
            timeout_s=180.0,
        )
        elapsed_s = time.perf_counter() - t0
        return {
            "name": "mlx-lm (subprocess)",
            "status": "ok" if rc == 0 else "error",
            "returncode": rc,
            "elapsed_s": round(elapsed_s, 3),
            "stdout_tail": out[-400:],
            "stderr_tail": err[-200:],
        }

    model, tokenizer = mlx_lm.load(str(resolved))
    mx.eval(model.parameters())
    is_quant = any(
        hasattr(m, "bits") and hasattr(m, "weight")
        for _, m in nn.utils.tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
    )
    if not is_quant and quantize_bits is not None:
        nn.quantize(model, group_size=quantize_group_size, bits=quantize_bits, mode="affine")
        mx.eval(model.parameters())
    model_bytes = model_parameter_bytes(model)

    gen_mod = importlib.import_module("mlx_lm.generate")
    from mlx_lm.sample_utils import make_sampler

    greedy = make_sampler(temp=0.0)
    cold_prompt = (
        f"<|im_start|>system\n{_DEFAULT_SHARED_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nWrite a concise Python LRU cache using OrderedDict.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    warm_prompt = (
        f"<|im_start|>system\n{_DEFAULT_SHARED_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nNow explain the time complexity of get and put.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    # Warmup
    for _ in gen_mod.stream_generate(model, tokenizer, prompt=cold_prompt, max_tokens=8, sampler=greedy):
        pass
    mx.synchronize()

    # Cold single-stream run (stock mlx_lm.stream_generate)
    mx.reset_peak_memory()
    itl_ms: list[float] = []
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    last_resp = None
    gen_tokens = 0
    for resp in gen_mod.stream_generate(
        model, tokenizer, prompt=cold_prompt, max_tokens=max_tokens, sampler=greedy
    ):
        now = time.perf_counter()
        if t_first is None:
            t_first = now
        elif t_prev is not None:
            itl_ms.append((now - t_prev) * 1000.0)
        t_prev = now
        gen_tokens += 1
        last_resp = resp
    mx.synchronize()
    t_end = time.perf_counter()

    cold_ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else 0.0
    decode_s = max((t_end - (t_first or t_start)), 1e-6)
    decode_tok_s = max(gen_tokens - 1, 1) / decode_s if gen_tokens > 1 else (
        float(getattr(last_resp, "generation_tps", 0.0)) if last_resp else 0.0
    )
    peak_gb = int(mx.get_peak_memory()) / (1024**3)

    # Second (stateless stock mlx-lm has no automatic prefix cache -> measures stock "warm" TTFT)
    t_w0 = time.perf_counter()
    t_wfirst: float | None = None
    for _ in gen_mod.stream_generate(
        model, tokenizer, prompt=warm_prompt, max_tokens=16, sampler=greedy
    ):
        if t_wfirst is None:
            t_wfirst = time.perf_counter()
            break
    mx.synchronize()
    warm_ttft_ms = ((t_wfirst - t_w0) * 1000.0) if t_wfirst is not None else 0.0

    # Concurrent sweep via stock BatchGenerator
    conc_rows: list[dict[str, Any]] = []
    prompt_pool = [
        [int(t) for t in tokenizer.encode(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")]
        for p in _DEFAULT_CONCURRENT_PROMPTS
    ]
    eos_ids = sorted(getattr(tokenizer, "eos_token_ids", set()) or {getattr(tokenizer, "eos_token_id", 0)})
    for c in concurrencies:
        c = int(c)
        prompts = [prompt_pool[i % len(prompt_pool)] for i in range(c)]
        bg = gen_mod.BatchGenerator(
            model,
            max_tokens=concurrency_max_tokens,
            stop_tokens=[[tid] for tid in eos_ids],
            completion_batch_size=max(c, 4),
            prefill_batch_size=max(c, 4),
        )
        try:
            t_c0 = time.perf_counter()
            uids = bg.insert(prompts, max_tokens=[concurrency_max_tokens] * c)
            counts = {u: 0 for u in uids}
            while resps := bg.next_generated():
                for r in resps:
                    if r.finish_reason != "stop":
                        counts[r.uid] += 1
            mx.synchronize()
            wall_s = max(time.perf_counter() - t_c0, 1e-6)
        finally:
            bg.close()
        tot = sum(counts.values())
        conc_rows.append(
            {
                "concurrency": c,
                "total_tokens": tot,
                "wall_clock_ms": round(wall_s * 1000.0, 2),
                "aggregate_tok_s": round(tot / wall_s, 2),
                "per_stream_tok_s": round((tot / wall_s) / max(c, 1), 2),
            }
        )

    del model
    mx.synchronize()
    gc.collect()
    mx.clear_cache()

    return {
        "name": "mlx-lm (stock)",
        "status": "ok",
        "version": getattr(mlx_lm, "__version__", "unknown"),
        "model_path": str(resolved),
        "model_weights_gb": round(model_bytes / (1024**3), 3),
        "cold_ttft_ms": round(cold_ttft_ms, 2),
        "warm_ttft_ms": round(warm_ttft_ms, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "generated_tokens": gen_tokens,
        "itl": _itl_percentiles(itl_ms),
        "peak_memory_gb": round(peak_gb, 3),
        "concurrency": conc_rows,
    }


# ---------------------------------------------------------------------------
# 3. `llama.cpp` Metal 4 Competitor Runner
# ---------------------------------------------------------------------------


def benchmark_llama_cpp(
    gguf_path: str | Path | None = None,
    *,
    prompt_len: int = 512,
    decode_tokens: int = 128,
    n_gpu_layers: int = 99,
    repetitions: int = 3,
    server_url: str | None = None,
) -> dict[str, Any]:
    """Benchmark `llama.cpp` Metal 4 via `llama-bench` (GGUF) or `llama-server` (HTTP)."""
    llama_bench = shutil.which("llama-bench")
    llama_cli = shutil.which("llama-cli")

    if server_url:
        http_res = benchmark_openai_server(
            base_url=server_url,
            name="llama-server (Metal)",
            max_tokens=decode_tokens,
        )
        return http_res

    if not llama_bench and not llama_cli:
        return {
            "name": "llama.cpp (Metal)",
            "status": "unavailable",
            "installed": False,
            "reason": "Neither `llama-bench` nor `llama-cli` found on PATH.",
            "install_hint": "brew install llama.cpp",
        }

    if gguf_path is None:
        return {
            "name": "llama.cpp (Metal)",
            "status": "skipped",
            "installed": True,
            "binary_path": llama_bench or llama_cli,
            "reason": "Installed, but no local `.gguf` file was supplied via `gguf_path`.",
        }

    gpath = Path(gguf_path).expanduser()
    if not gpath.exists():
        return {
            "name": "llama.cpp (Metal)",
            "status": "error",
            "installed": True,
            "reason": f"GGUF model file not found: {gpath}",
        }

    if llama_bench:
        cmd = [
            llama_bench,
            "-m",
            str(gpath),
            "-o",
            "json",
            "-p",
            str(prompt_len),
            "-n",
            str(decode_tokens),
            "-ngl",
            str(n_gpu_layers),
            "-r",
            str(repetitions),
        ]
        rc, out, err = _run_quick_cmd(cmd, timeout_s=300.0)
        if rc != 0:
            return {
                "name": "llama.cpp (Metal)",
                "status": "error",
                "installed": True,
                "returncode": rc,
                "reason": err or out,
            }
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError as exc:
            return {
                "name": "llama.cpp (Metal)",
                "status": "error",
                "installed": True,
                "reason": f"Failed to parse llama-bench JSON: {exc}",
            }

        pp_tok_s = 0.0
        tg_tok_s = 0.0
        for row in parsed:
            if int(row.get("n_prompt", 0)) > 0 and int(row.get("n_gen", 0)) == 0:
                pp_tok_s = float(row.get("avg_ts", 0.0))
            elif int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0:
                tg_tok_s = float(row.get("avg_ts", 0.0))
        cold_ttft_ms = (prompt_len / pp_tok_s * 1000.0) if pp_tok_s > 0 else 0.0
        return {
            "name": "llama.cpp (Metal)",
            "status": "ok",
            "installed": True,
            "binary_path": llama_bench,
            "model_path": str(gpath),
            "prefill_tok_s": round(pp_tok_s, 2),
            "cold_ttft_ms": round(cold_ttft_ms, 2),
            "decode_tok_s": round(tg_tok_s, 2),
            "raw_entries": parsed,
        }

    return {
        "name": "llama.cpp (Metal)",
        "status": "skipped",
        "installed": True,
        "binary_path": llama_cli,
        "reason": "`llama-bench` not found; pass `server_url` for `llama-server` HTTP benchmarking.",
    }


# ---------------------------------------------------------------------------
# 4. Generic OpenAI-Compatible Local Server HTTP/SSE Benchmark Client
# ---------------------------------------------------------------------------


async def _stream_single_openai_request(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Stream one OpenAI `/v1/chat/completions` SSE request and record exact TTFT & ITL tail."""
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itl_ms: list[float] = []
    chunk_deltas = 0
    usage: dict[str, Any] = {}
    finish_reason = "stop"
    content_chars = 0

    async with client.stream("POST", endpoint, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[len("data:") :].strip()
            if raw == "[DONE]":
                break
            data = json.loads(raw)
            if data.get("usage"):
                usage = data["usage"]
            choices = data.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            has_content = bool(
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("tool_calls")
            )
            if has_content:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                chunk_deltas += 1
                content_chars += len(str(delta.get("content") or ""))

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else ((t_end - t_start) * 1000.0)
    total_ms = (t_end - t_start) * 1000.0
    decode_s = max(t_end - (t_first or t_start), 1e-6)

    comp_tokens = int(usage.get("completion_tokens", 0)) or chunk_deltas
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    decode_tok_s = comp_tokens / decode_s if comp_tokens > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "prefix_hit_rate": round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0,
        "completion_tokens": comp_tokens,
        "chunk_deltas": chunk_deltas,
        "ttft_ms": round(ttft_ms, 2),
        "total_latency_ms": round(total_ms, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "itl_ms": itl_ms,
        "finish_reason": finish_reason,
    }


async def _benchmark_openai_server_async(
    *,
    base_url: str,
    name: str,
    model: str | None,
    max_tokens: int,
    concurrencies: Sequence[int],
    concurrency_max_tokens: int,
    api_key: str,
    timeout_s: float,
    asgi_app: Any | None = None,
) -> dict[str, Any]:
    clean_url = base_url.rstrip("/")
    api_prefix = "" if clean_url.endswith("/v1") else "/v1"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    client_kwargs: dict[str, Any] = {
        "base_url": clean_url,
        "headers": headers,
        "timeout": httpx.Timeout(timeout_s),
    }
    if asgi_app is not None:
        client_kwargs["transport"] = httpx.ASGITransport(app=asgi_app)

    async with httpx.AsyncClient(**client_kwargs) as client:
        # Probe /v1/models to discover active model ID and verify server liveness
        resolved_model = model
        models_found: list[str] = []
        try:
            m_resp = await client.get(f"{api_prefix}/models")
            if m_resp.status_code == 200:
                m_data = m_resp.json()
                models_found = [str(m.get("id", "")) for m in m_data.get("data", []) if m.get("id")]
                if not resolved_model and models_found:
                    resolved_model = models_found[0]
        except httpx.HTTPError as exc:
            return {
                "name": name,
                "base_url": clean_url,
                "status": "unreachable",
                "reason": f"{type(exc).__name__}: {exc}",
            }

        resolved_model = resolved_model or "default"
        chat_endpoint = f"{api_prefix}/chat/completions"

        # 1. Cold Request (unique prefix tag to guarantee cold miss on Turn 1)
        session_tag = f"bench-{int(time.time() * 1000)}"
        shared_system = f"[session={session_tag}]\n{_DEFAULT_SHARED_SYSTEM_PROMPT}"
        cold_payload = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": "Write a concise Python LRU cache class using OrderedDict."},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            cold_res = await _stream_single_openai_request(client, chat_endpoint, cold_payload)
        except httpx.HTTPError as exc:
            return {
                "name": name,
                "base_url": clean_url,
                "model": resolved_model,
                "status": "error",
                "reason": f"Cold stream request failed: {exc}",
            }

        # 2. Warm Request (reuses exact shared_system prefix -> measures server Radix/Prefix cache!)
        warm_payload = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": "Now summarize the time complexity of LRU get and put."},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        warm_res = await _stream_single_openai_request(client, chat_endpoint, warm_payload)

        all_single_itl = cold_res["itl_ms"] + warm_res["itl_ms"]
        itl_summary = _itl_percentiles(all_single_itl)

        # 3. Concurrent Sweep (C = 1, 2, 4 via asyncio.gather)
        conc_rows: list[dict[str, Any]] = []
        for c_val in concurrencies:
            c_val = int(c_val)
            payloads = [
                {
                    "model": resolved_model,
                    "messages": [
                        {"role": "system", "content": shared_system},
                        {
                            "role": "user",
                            "content": f"Worker {i + 1}: {_DEFAULT_CONCURRENT_PROMPTS[i % len(_DEFAULT_CONCURRENT_PROMPTS)]}",
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": concurrency_max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                for i in range(c_val)
            ]
            t_c0 = time.perf_counter()
            stream_results = await asyncio.gather(
                *(_stream_single_openai_request(client, chat_endpoint, p) for p in payloads)
            )
            wall_s = max(time.perf_counter() - t_c0, 1e-6)
            total_toks = sum(r["completion_tokens"] for r in stream_results)
            ttfts = [r["ttft_ms"] for r in stream_results]
            lats = [r["total_latency_ms"] for r in stream_results]
            c_itl = [x for r in stream_results for x in r["itl_ms"]]

            conc_rows.append(
                {
                    "concurrency": c_val,
                    "total_tokens": total_toks,
                    "wall_clock_ms": round(wall_s * 1000.0, 2),
                    "aggregate_tok_s": round(total_toks / wall_s, 2),
                    "per_stream_tok_s": round((total_toks / wall_s) / max(c_val, 1), 2),
                    "mean_ttft_ms": round(float(np.mean(ttfts)), 2),
                    "mean_latency_ms": round(float(np.mean(lats)), 2),
                    "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
                    "itl": _itl_percentiles(c_itl),
                }
            )

        # Optional telemetry fetch if server exposes /v1/telemetry (e.g. sg-infer)
        server_telemetry: dict[str, Any] | None = None
        try:
            t_resp = await client.get(f"{api_prefix}/telemetry")
            if t_resp.status_code == 200:
                server_telemetry = t_resp.json()
        except httpx.HTTPError:
            pass

    return {
        "name": name,
        "base_url": clean_url,
        "model": resolved_model,
        "models_available": models_found,
        "status": "ok",
        "cold_ttft_ms": cold_res["ttft_ms"],
        "warm_ttft_ms": warm_res["ttft_ms"],
        "ttft_speedup_x": round(cold_res["ttft_ms"] / max(warm_res["ttft_ms"], 1e-6), 2),
        "warm_cached_tokens": warm_res["cached_tokens"],
        "warm_prefix_hit_rate": warm_res["prefix_hit_rate"],
        "decode_tok_s": round(0.5 * (cold_res["decode_tok_s"] + warm_res["decode_tok_s"]), 2),
        "cold_decode_tok_s": cold_res["decode_tok_s"],
        "warm_decode_tok_s": warm_res["decode_tok_s"],
        "itl": itl_summary,
        "concurrency": conc_rows,
        "server_telemetry_present": server_telemetry is not None,
    }


def benchmark_openai_server(
    base_url: str = "http://127.0.0.1:8080/v1",
    *,
    name: str = "openai-local-server",
    model: str | None = None,
    max_tokens: int = 96,
    concurrencies: Sequence[int] = (1, 2, 4),
    concurrency_max_tokens: int = 48,
    api_key: str = "sg-infer-local",
    timeout_s: float = 60.0,
    asgi_app: Any | None = None,
) -> dict[str, Any]:
    """Benchmark any OpenAI-compatible local server URL (or in-process FastAPI ASGI app).

    Measures Cold TTFT, Warm TTFT (prefix cache hit), Decode `tok/s`, ITL `p50/p95/p99`,
    and concurrent `C = 1, 2, 4` throughput over real SSE streaming.
    """
    coro = _benchmark_openai_server_async(
        base_url=base_url,
        name=name,
        model=model,
        max_tokens=max_tokens,
        concurrencies=concurrencies,
        concurrency_max_tokens=concurrency_max_tokens,
        api_key=api_key,
        timeout_s=timeout_s,
        asgi_app=asgi_app,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# 5. Meta `muse-inference` Competitor Runner (Isolated Venv + HTTP Adapter)
# ---------------------------------------------------------------------------


def benchmark_muse_inference(
    *,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str | None = None,
    venv_dir: Path = DEFAULT_MUSE_VENV_DIR,
    install_if_missing: bool = False,
    max_tokens: int = 96,
    concurrencies: Sequence[int] = (1, 2, 4),
    concurrency_max_tokens: int = 48,
) -> dict[str, Any]:
    """Benchmark Meta's first-party `muse-inference` server (`http://127.0.0.1:8000/v1`)."""
    status = ensure_muse_inference_venv(venv_dir=venv_dir, install_if_missing=install_if_missing)
    if not status.installed:
        return {
            "name": "muse-inference",
            "status": "unavailable",
            "installed": False,
            "install_hint": status.install_hint,
        }

    # Probe if a local muse-inference server is already listening on base_url
    res = benchmark_openai_server(
        base_url=base_url,
        name="muse-inference",
        model=model,
        max_tokens=max_tokens,
        concurrencies=concurrencies,
        concurrency_max_tokens=concurrency_max_tokens,
        timeout_s=15.0,
    )
    res["installed"] = True
    res["version"] = status.version
    res["binary_path"] = status.binary_path
    res["venv_path"] = status.venv_path
    if res.get("status") == "unreachable":
        res["status"] = "ready_server_not_running"
        res["launch_command"] = f"{status.binary_path} serve --host 127.0.0.1 --port 8000"
    return res


# ---------------------------------------------------------------------------
# 6. Unified Head-to-Head Competitor Comparison Entrypoint
# ---------------------------------------------------------------------------


def render_competitor_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        "# Apple Silicon Head-to-Head Competitor Bake-Off",
        "",
        f"- **Hardware:** `{hw['device_name']}` (`{hw['architecture']}`), Peak Bandwidth **{hw['peak_bandwidth_gbs']} GB/s**",
        "",
        "## Competitor Availability",
        "",
        "| Competitor | Installed | Version | Binary / Hint |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for _, info in report["availability"].items():
        loc = info.get("binary_path") or info.get("install_hint", "")
        lines.append(
            f"| `{info['name']}` | {info['installed']} | {info.get('version') or '—'} | `{loc}` |"
        )

    lines.extend([
        "",
        "## Head-to-Head Throughput & Latency Comparison",
        "",
        "| Engine | Status | Cold TTFT (ms) | Warm TTFT (ms) | Decode tok/s | ITL p50 / p95 / p99 (ms) | C=4 Agg tok/s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["results"]:
        status = r.get("status", "unknown")
        if status != "ok":
            lines.append(f"| `{r.get('name', '?')}` | `{status}` | — | — | — | — | {r.get('reason', '')[:60]} |")
            continue
        itl = r.get("itl") or {}
        itl_str = (
            f"{itl.get('p50_ms', 0)} / {itl.get('p95_ms', 0)} / {itl.get('p99_ms', 0)}"
            if itl
            else "—"
        )
        c4_entry = next((c for c in r.get("concurrency", []) if c.get("concurrency") == 4), None)
        c4_str = str(c4_entry["aggregate_tok_s"]) if c4_entry else "—"
        lines.append(
            f"| `{r['name']}` | `ok` | {r.get('cold_ttft_ms', '—')} | {r.get('warm_ttft_ms', '—')} | "
            f"**{r.get('decode_tok_s', '—')}** | {itl_str} | **{c4_str}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_competitor_comparison(
    *,
    model_path: str | Path | None = None,
    gguf_path: str | Path | None = None,
    servers: dict[str, str] | None = None,
    asgi_servers: dict[str, Any] | None = None,
    include_stock_mlx: bool = True,
    include_llama_cpp: bool = True,
    include_muse_inference: bool = True,
    muse_url: str = "http://127.0.0.1:8000/v1",
    max_tokens: int = 96,
    concurrencies: Sequence[int] = (1, 2, 4),
    concurrency_max_tokens: int = 48,
    quantize_bits: int | None = 4,
    output_dir: Path | str | None = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run apples-to-apples comparison across local Apple Silicon engines & OpenAI-compatible servers."""
    t0 = time.perf_counter()
    hw = detect_hardware()
    availability = probe_competitors()
    results: list[dict[str, Any]] = []

    if include_stock_mlx and model_path is not None:
        results.append(
            benchmark_stock_mlx_lm(
                model_path,
                quantize_bits=quantize_bits,
                max_tokens=max_tokens,
                concurrencies=concurrencies,
                concurrency_max_tokens=concurrency_max_tokens,
            )
        )

    if include_llama_cpp:
        results.append(
            benchmark_llama_cpp(
                gguf_path=gguf_path,
                decode_tokens=max_tokens,
            )
        )

    if include_muse_inference:
        results.append(
            benchmark_muse_inference(
                base_url=muse_url,
                max_tokens=max_tokens,
                concurrencies=concurrencies,
                concurrency_max_tokens=concurrency_max_tokens,
            )
        )

    for srv_name, srv_url in (servers or {}).items():
        results.append(
            benchmark_openai_server(
                base_url=srv_url,
                name=srv_name,
                max_tokens=max_tokens,
                concurrencies=concurrencies,
                concurrency_max_tokens=concurrency_max_tokens,
            )
        )

    for srv_name, app_obj in (asgi_servers or {}).items():
        results.append(
            benchmark_openai_server(
                base_url="http://testserver/v1",
                name=srv_name,
                max_tokens=max_tokens,
                concurrencies=concurrencies,
                concurrency_max_tokens=concurrency_max_tokens,
                asgi_app=app_obj,
            )
        )

    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware": hw.__dict__,
        "availability": availability,
        "results": results,
    }
    md_text = render_competitor_markdown(report)
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        jpath = out_path / "competitor_bakeoff.json"
        mpath = out_path / "competitor_bakeoff.md"
        jpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
        mpath.write_text(md_text, encoding="utf-8")
        report["artifacts"] = {"json": str(jpath), "markdown": str(mpath)}
    return report
