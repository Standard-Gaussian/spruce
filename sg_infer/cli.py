"""sg-infer CLI: Apple Silicon M5-native local LLM inference engine + co-designed sg-harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, cast

import typer
import uvicorn

from sg_infer.bench.ridge_profiler import run_ridge_profile
from sg_infer.bench.telemetry import take_system_snapshot
from sg_infer.config import DEFAULT_RESULTS_DIR, detect_hardware, resolve_local_model

app = typer.Typer(
    name="spruce",
    help="Spruce: Apple Silicon Metal inference engine and terminal runtime for Maple.",
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Project folder for workspace tools (auto-uses cwd in interactive TTY unless --safe).",
    ),
    safe: bool = typer.Option(
        False,
        "--safe",
        help="Disable all cwd/workspace/shell tools (keeps only Tier-0 auto-allowed everyday tools).",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve workspace edits and shell commands without prompting.",
    ),
    no_web: bool = typer.Option(
        False,
        "--no-web",
        help="Start offline without web search.",
    ),
    no_think: bool = typer.Option(
        False,
        "--no-think",
        help="Disable streaming thinking tokens (direct answers only).",
    ),
    think: str = typer.Option(
        "compact",
        "--think",
        help="Initial thinking display mode: compact | full | off.",
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume",
        help="Resume a saved session by index, ID, or 'last'.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Override default Maple-26B MLX model path.",
    ),
    drafter_path: Optional[Path] = typer.Option(
        None,
        "--drafter-path",
        help="Override default B34-v2.1 fast drafter path.",
    ),
    image: Optional[list[Path]] = typer.Option(
        None,
        "--image",
        help="Optional image(s) to attach to your first message.",
    ),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt",
        help="Optional one-shot question.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print resolved zero-knob daily stack without loading GPU weights.",
    ),
) -> None:
    """Spruce / Maple local Apple Silicon terminal assistant (bare command launches chat)."""
    if ctx.invoked_subcommand is None:
        chat(
            workspace=workspace,
            safe=safe,
            yolo=yolo,
            no_web=no_web,
            no_think=no_think,
            think=think,
            resume=resume,
            model=model,
            drafter_path=drafter_path,
            image=image,
            prompt=prompt,
            dry_run=dry_run,
        )


@app.command()
def status() -> None:
    """Show Apple Silicon Metal/NAX hardware profile, wired memory, and local disk headroom."""
    hw = detect_hardware()
    snap = take_system_snapshot()
    payload = {
        "hardware": hw.__dict__,
        "system": snap.__dict__,
        "cached_local_models": {
            name: str(p)
            for name in (
                "Qwen/Qwen3-0.6B",
                "Qwen/Qwen3-1.7B",
                "Qwen/Qwen3.5-2B",
                "Qwen/Qwen3-4B-Instruct-2507",
                "mistralai/Ministral-3-3B-Instruct-2512",
                "lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit",
                "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
                "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit",
                "LoyalAI/loyal-6gb",
            )
            if (p := resolve_local_model(name)) is not None
        },
    }
    from sg_infer.server.app import DEFAULT_LOYAL_6GB_GGUF

    if DEFAULT_LOYAL_6GB_GGUF.is_file():
        payload["cached_local_models"]["LoyalAI/loyal-6gb"] = str(DEFAULT_LOYAL_6GB_GGUF)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def profile(
    output: Optional[Path] = typer.Option(None, help="Path for ridge profile JSON."),
) -> None:
    """Run Apple M5 Pro Metal 4 / NAX & speculative compute ridge-point profiler."""
    from sg_infer.config import DEFAULT_RIDGE_PROFILE_PATH

    out = output or DEFAULT_RIDGE_PROFILE_PATH
    res = run_ridge_profile(out)
    typer.echo(
        f"Saved M5 ridge profile to {out} | "
        f"NAX crossover K={res['recommended_nax_crossover_k']}, "
        f"Spec ridge K={res['recommended_spec_ridge_k']}"
    )


@app.command()
def bakeoff(
    output_dir: Optional[Path] = typer.Option(None, help="Directory for JSON/Markdown scoreboard."),
) -> None:
    """Run apples-to-apples Apple M5 Pro benchmark bake-off across all engine layers."""
    from sg_infer.bench.bakeoff import run_full_bakeoff

    out = output_dir or DEFAULT_RESULTS_DIR
    res = run_full_bakeoff(out)
    typer.echo(f"Bake-off complete! Reports written to {out / 'bakeoff_m5_pro.md'}")
    typer.echo(json.dumps(res["headline_summary"], indent=2))


@app.command("bakeoff-muse")
def bakeoff_muse(
    output_dir: Optional[Path] = typer.Option(None, help="Directory for flagship Muse 30B report."),
) -> None:
    """Run real 30B Muse-Glimmer-1.5-30B-MLX-4bit + Official Meta DFlash-2 + 52-Layer TEAL bake-off."""
    from sg_infer.bench.flagship_muse_bakeoff import run_flagship_muse_bakeoff

    out = output_dir or DEFAULT_RESULTS_DIR
    run_flagship_muse_bakeoff(output_dir=out)
    typer.echo(f"Muse 30B flagship report saved to {out / 'flagship_muse_glimmer_m5_pro.md'}")


@app.command()
def canonical(
    model: str = typer.Option("Qwen/Qwen3-4B-Instruct-2507", help="Local model ID or path."),
    quick: bool = typer.Option(False, help="Use compact context sizes for fast runs."),
    output_dir: Optional[Path] = typer.Option(None, help="Directory for canonical report."),
) -> None:
    """Run the Canonical 8-Metric Apple Silicon Inference-Time Benchmark Suite (B1-B8)."""
    from sg_infer.bench.canonical_suite import run_canonical_benchmark

    resolved = resolve_local_model(model) or Path(model)
    out = output_dir or DEFAULT_RESULTS_DIR
    run_canonical_benchmark(str(resolved), quick=quick, output_dir=out)


def _resolve_cli_model_ref(model: str) -> str:
    """Resolve HF model IDs, `.gguf` files, `.sgbundle` archives/dirs, or `'loyal-6gb'` alias cleanly."""
    from sg_infer.server.app import (
        LOYAL_6GB_ALIASES,
        resolve_gguf_model_path,
        resolve_sgbundle_path,
    )

    raw = model.strip()
    if raw.lower() in LOYAL_6GB_ALIASES:
        return raw
    if resolve_gguf_model_path(raw) is not None or resolve_sgbundle_path(raw) is not None:
        return str(Path(raw).expanduser())
    resolved = resolve_local_model(raw)
    return str(resolved) if resolved is not None else raw


def _attach_agent_presence_penalty(sg_agent: Any, presence_penalty: float) -> None:
    """Forward `presence_penalty` on OpenAI `/v1/chat/completions` payloads sent by `SGAgent`."""
    pen = float(presence_penalty)
    sg_agent.presence_penalty = pen
    if pen == 0.0:
        return

    orig_get_client = sg_agent._get_client

    def _wrapped_get_client() -> Any:
        client = orig_get_client()
        if not getattr(client, "_sg_presence_penalty_wrapped", False):
            orig_stream = client.stream

            def _stream_with_penalty(method: str, url: Any, *args: Any, **kwargs: Any) -> Any:
                payload = kwargs.get("json")
                if isinstance(payload, dict) and "messages" in payload and "presence_penalty" not in payload:
                    updated = dict(payload)
                    updated["presence_penalty"] = pen
                    kwargs["json"] = updated
                return orig_stream(method, url, *args, **kwargs)

            client.stream = _stream_with_penalty
            client._sg_presence_penalty_wrapped = True
        return client

    sg_agent._get_client = _wrapped_get_client


@app.command()
def serve(
    model: Optional[str] = typer.Option(
        None,
        help="Local model path, HF ID, .gguf file, .sgbundle, or 'loyal-6gb' alias (uses MockBackend if omitted).",
    ),
    host: str = typer.Option("127.0.0.1", help="Bind address (loopback recommended)."),
    port: int = typer.Option(8080, help="HTTP port."),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Workspace root directory to auto-index with WorkspaceSymbolDrafter.",
    ),
    presence_penalty: float = typer.Option(
        0.0,
        "--presence-penalty",
        min=-2.0,
        max=2.0,
        help="Default OpenAI presence_penalty applied when omitted by clients (e.g., 1.5 for loyal-6gb).",
    ),
    draft_mode: str = typer.Option(
        "chain",
        "--draft-mode",
        help="Speculative draft mode: chain | tree | auto.",
    ),
    ternary_mode: str = typer.Option(
        "tq1_0",
        "--ternary-mode",
        help="Ternary GGUF kernel format for .gguf models: tq1_0 | tq2_0.",
    ),
    engine: str = typer.Option(
        "auto",
        "--engine",
        help="Inference backend engine: auto | metal | mlx (auto selects libsg_metal when supported).",
    ),
    kv_cache: str = typer.Option(
        "rollback",
        "--kv-cache",
        help=(
            "KV-cache mode: fp16 | rollback | q8 | q4 | kivi_q4 | kivi_q2 | "
            "turboquant_fixed | turboquant | hippocampal_25 | hippocampal_15."
        ),
    ),
    cerebellar_index: Optional[Path] = typer.Option(
        None,
        "--cerebellar-index",
        help="Path to persisted CerebellarChunkDrafter JSON index (< 1 MB) for Turn-1 motor-chunk drafting.",
    ),
    cerebellar_workspace: Optional[Path] = typer.Option(
        None,
        "--cerebellar-workspace",
        help="Workspace directory to consolidate & persist into a CerebellarChunkDrafter JSON index.",
    ),
    l2_drafter: Optional[Path] = typer.Option(
        None,
        "--l2-drafter",
        help="Path to saved <= 7.5 MiB GPU-L2 L2MicroDrafter checkpoint (.safetensors or .json).",
    ),
    drafter_path: Optional[Path] = typer.Option(
        None,
        "--drafter-path",
        help=(
            "Optional B34 DFlash-Tree v2 drafter dir/.safetensors for lossless Metal 4 "
            "speculative decoding (R20 defaults: tie_margin=1.00, ultra_tie_margin=0.0)."
        ),
    ),
    arch: Optional[str] = typer.Option(
        None,
        "--arch",
        help="Optional architecture override (e.g. 'cortex_net'; auto-detected if omitted).",
    ),
) -> None:
    """Launch loopback OpenAI + Anthropic compatible local inference server with continuous batching."""
    from sg_infer.server.app import (
        SUPPORTED_KV_CACHE_MODES,
        MLXLocalBackend,
        MockBackend,
        create_app,
    )

    if draft_mode not in ("chain", "tree", "auto"):
        raise typer.BadParameter("draft-mode must be one of: chain, tree, auto")
    if ternary_mode not in ("tq1_0", "tq2_0"):
        raise typer.BadParameter("ternary-mode must be one of: tq1_0, tq2_0")
    if engine not in ("auto", "metal", "mlx"):
        raise typer.BadParameter("engine must be one of: auto, metal, mlx")
    if kv_cache.strip().lower() not in SUPPORTED_KV_CACHE_MODES:
        raise typer.BadParameter(
            f"kv-cache must be one of: {', '.join(SUPPORTED_KV_CACHE_MODES)}"
        )

    if model:
        target = _resolve_cli_model_ref(model)
        backend: Any = MLXLocalBackend(
            model_path=target,
            workspace_dir=workspace,
            default_presence_penalty=presence_penalty,
            draft_mode=cast(Literal["chain", "tree", "auto"], draft_mode),
            ternary_mode=cast(Literal["tq1_0", "tq2_0"], ternary_mode),
            engine_backend=cast(Literal["auto", "metal", "mlx"], engine),
            kv_cache_mode=kv_cache,
            cerebellar_index_path=cerebellar_index,
            cerebellar_workspace=cerebellar_workspace,
            l2_drafter_path=l2_drafter,
            drafter_path=drafter_path,
            arch=arch,
        )
    else:
        backend = MockBackend(default_presence_penalty=presence_penalty)
    fastapi_app = create_app(backend=backend)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command()
def agent(
    base_url: str = typer.Option("http://127.0.0.1:8080/v1", help="sg-infer server base URL."),
    model: str = typer.Option(
        "muse-glimmer-1.5-30b",
        help="Model name served by sg-infer (supports HF IDs, .gguf, .sgbundle, or 'loyal-6gb').",
    ),
    workspace: Path = typer.Option(
        Path("."),
        "--workspace",
        help="Workspace root directory for sandboxed tools.",
    ),
    presence_penalty: float = typer.Option(
        0.0,
        "--presence-penalty",
        min=-2.0,
        max=2.0,
        help="OpenAI presence_penalty forwarded to server requests (e.g., 1.5 for loyal-6gb).",
    ),
    prompt: Optional[str] = typer.Option(None, help="Optional single-shot prompt (interactive TUI if omitted)."),
    plain: bool = typer.Option(False, help="Plain non-TTY output mode."),
) -> None:
    """Launch co-designed sg-harness interactive TUI or single-shot local coding agent."""
    import asyncio

    from sg_infer.harness.agent_loop import SGAgent
    from sg_infer.harness.memory_skills import (
        BoundedMemoryStore,
        SessionSearchIndex,
        SkillLibrary,
        build_memory_skill_tools,
    )
    from sg_infer.harness.tools import ToolPolicy, ToolRegistry
    from sg_infer.harness.tui import HarnessTUI, run_interactive_session

    ws = workspace.resolve()
    harness_home = Path.home() / ".local" / "share" / "sg-harness"
    mem = BoundedMemoryStore(harness_home / "memory")
    search_idx = SessionSearchIndex(harness_home / "sessions.sqlite")
    skills = SkillLibrary(harness_home / "skills")

    registry = ToolRegistry.with_builtins(ToolPolicy(workspace_root=ws))
    for spec in build_memory_skill_tools(mem, search_idx, skills):
        registry.register(spec)

    resolved_model = _resolve_cli_model_ref(model)
    sg_agent = SGAgent(
        base_url=base_url,
        model=resolved_model,
        tool_registry=registry,
        workspace_root=ws,
        memory_skills=[mem, skills],
    )
    _attach_agent_presence_penalty(sg_agent, presence_penalty)
    if prompt:
        tui = HarnessTUI(plain=plain)
        res = asyncio.run(sg_agent.run(prompt, on_event=tui.on_event))
        typer.echo(res.final_answer)
    else:
        run_interactive_session(sg_agent, plain=plain)


@app.command("smoke-hermes")
def smoke_hermes() -> None:
    """Run multi-turn Hermes Agent streaming + prefix-cache + tool-prefetch smoke test."""
    from sg_infer.harness.hermes_smoke import run_multi_turn_agent_smoke

    res = run_multi_turn_agent_smoke()
    typer.echo(json.dumps(res.to_dict(), indent=2))


@app.command("pack-bundle")
def pack_bundle(
    base_dir: Path = typer.Option(
        ...,
        "--base-dir",
        help="Source HF/MLX base model directory (config.json + *.safetensors).",
    ),
    out: Path = typer.Option(
        ...,
        "--out",
        help="Target .sgbundle-v1 output directory.",
    ),
    bundle_id: Optional[str] = typer.Option(
        None,
        "--bundle-id",
        help="Canonical bundle_id slug (auto-derived from --out if omitted).",
    ),
    source_id: Optional[str] = typer.Option(
        None,
        "--source-id",
        help="Source HF model ID (e.g., google/gemma-4-26B-A4B-it).",
    ),
    source_revision: str = typer.Option(
        "",
        "--source-revision",
        help="Pinned git/HF source revision SHA.",
    ),
    license_name: str = typer.Option(
        "apache-2.0",
        "--license",
        help="Commercial-clean SPDX license (apache-2.0, mit, openmdw-1.1, bsd-3-clause, bsd-2-clause, isc).",
    ),
    breakout_dir: Optional[Path] = typer.Option(
        None,
        "--breakout-dir",
        help="Optional breakout-v1 Stage 3/4 export root for automatic head & metadata discovery.",
    ),
    think_prm: Optional[Path] = typer.Option(
        None,
        "--think-prm",
        help="Optional B8 ThinkPRM PEFT adapter directory or .tar.gz archive.",
    ),
    think_prm_calibration: Optional[Path] = typer.Option(
        None,
        "--think-prm-calibration",
        help="Optional explicit B8 calibration JSON (calibration.json or breakout b8_calibration.json).",
    ),
    mtp_drafter: Optional[Path] = typer.Option(
        None,
        "--mtp-drafter",
        help="Optional B9 FP16 MTP drafter (.safetensors, .npz, or .pt; Primitive 2.1 FP16 lock).",
    ),
    bf16_policy: str = typer.Option(
        "reject",
        "--bf16-policy",
        help="Primitive 2.1 policy if B9 MTP drafter contains bfloat16 tensors: reject | convert_to_fp16.",
    ),
    rag_dir: Optional[Path] = typer.Option(
        None,
        "--rag-dir",
        help="Optional B10 offline SSD Hybrid RAG directory (docs.jsonl + embeddings.npy).",
    ),
    ttt_dir: Optional[Path] = typer.Option(
        None,
        "--ttt-dir",
        help="Optional B4 TTT-Titans directory (ttt_config.json + ttt_meta_weights.safetensors).",
    ),
    ple_mmap: Optional[Path] = typer.Option(
        None,
        "--ple-mmap",
        help="Optional B3/Qwen4 PLE engram_table.mmap file or ple/ directory.",
    ),
    sleep_dir: Optional[Path] = typer.Option(
        None,
        "--sleep-dir",
        help="Optional B11 sleep directory (anchor_bases_U.safetensors + checkpoints).",
    ),
    wsp_bitmask: Optional[Path] = typer.Option(
        None,
        "--wsp-bitmask",
        help="Optional B5 1-bit STE deletion_bitmask.json path.",
    ),
    max_shard_gib: float = typer.Option(
        8.0,
        "--max-shard-gib",
        min=0.0001,
        max=8.0,
        help="Maximum safetensors shard size in GiB (hard cap <= 8.0 GiB).",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace --out if it already exists.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print exact shard plan, disk/RAM budget, and M5 Pro 37.44 GiB fit without writing files.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON instead of human-readable summary.",
    ),
) -> None:
    """Package a base model + optional Breakout runtime heads into a validated .sgbundle-v1 artifact."""
    from sg_infer.engine.bundle.packager import (
        BF16DrafterPolicy,
        PackBundleConfig,
        pack_sgbundle,
    )
    from sg_infer.engine.bundle.sgbundle import APPLE_SILICON_PAGE_BYTES, BundleValidationError

    if bf16_policy not in ("reject", "convert_to_fp16"):
        raise typer.BadParameter("bf16-policy must be one of: reject, convert_to_fp16")

    raw_max_bytes = int(max_shard_gib * (1024**3))
    max_shard_bytes = max(APPLE_SILICON_PAGE_BYTES, raw_max_bytes)

    cfg = PackBundleConfig(
        base_dir=base_dir,
        out_dir=out,
        bundle_id=bundle_id,
        source_id=source_id,
        source_revision=source_revision,
        license=license_name,
        think_prm_dir=think_prm,
        think_prm_calibration_path=think_prm_calibration,
        mtp_drafter_path=mtp_drafter,
        bf16_drafter_policy=cast(BF16DrafterPolicy, bf16_policy),
        rag_dir=rag_dir,
        ttt_dir=ttt_dir,
        ple_mmap_path=ple_mmap,
        sleep_dir=sleep_dir,
        wsp_bitmask_path=wsp_bitmask,
        breakout_stage_dir=breakout_dir,
        max_shard_bytes=max_shard_bytes,
        overwrite=overwrite,
        dry_run=dry_run,
    )
    try:
        res = pack_sgbundle(cfg)
    except (BundleValidationError, FileExistsError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        typer.echo(res.format_summary())


@app.command("certify-sla")
def certify_sla(
    bundle: Path = typer.Option(
        ...,
        "--bundle",
        help="Path to the .sgbundle-v1 directory to certify against Section 6 SLA gates.",
    ),
    mode: str = typer.Option(
        "fast",
        "--mode",
        help="Certification mode: fast (<400 MB lightweight CI verification) | live (full M5 Pro hardware).",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory to write sla_certificate_<bundle_id>.{json,md} (defaults to results/).",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON certificate to stdout.",
    ),
) -> None:
    """Run all 10 ENGINE_HARNESS_SPEC.md Section 6 quantitative SLA gates on an .sgbundle-v1."""
    from sg_infer.bench.sla_certifier import CertMode, run_sla_certification

    if mode not in ("fast", "live"):
        raise typer.BadParameter("mode must be one of: fast, live")

    out_dir = output_dir or DEFAULT_RESULTS_DIR
    report = run_sla_certification(
        bundle,
        mode=cast(CertMode, mode),
        output_dir=out_dir,
    )

    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        typer.echo(report.to_markdown())
        if report.json_path and report.markdown_path:
            typer.echo(
                f"Certificates written:\n"
                f"  JSON    : {report.json_path}\n"
                f"  Markdown: {report.markdown_path}"
            )

    if report.verdict != "CERTIFIED":
        raise typer.Exit(code=1)


@app.command()
def onboard(
    model_path: Optional[str] = typer.Argument(
        None,
        help="Custom model checkpoint dir, .gguf, .sgbundle-v1, or local HF ID.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model checkpoint path / local HF ID (alternative to positional argument).",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "--out",
        help="Output directory for onboard_report.json, optional cerebellar index & bundle.",
    ),
    ram_gb: int = typer.Option(
        64,
        "--ram-gb",
        min=8,
        max=512,
        help="Target Mac unified memory size in GB (e.g., 48 or 64).",
    ),
    context: int = typer.Option(
        32768,
        "--context",
        min=512,
        help="Target serving context window length in tokens.",
    ),
    kv_cache: Optional[str] = typer.Option(
        None,
        "--kv-cache",
        help="Optional KV-cache mode override (validated strictly against conflict matrix).",
    ),
    weight_preset: Optional[str] = typer.Option(
        None,
        "--weight-preset",
        help="Optional compression-v1 weight preset override (validated strictly against conflict matrix).",
    ),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Optional workspace directory to build & persist a < 1 MB Cerebellar motor-chunk index.",
    ),
    package: bool = typer.Option(
        False,
        "--package",
        help="Force packaging a validated .sgbundle-v1 artifact under --output-dir/bundle.",
    ),
    certify: bool = typer.Option(
        True,
        "--certify/--no-certify",
        help="Run the 10-gate Section 6 SLA certifier when an .sgbundle-v1 is present.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Plan & strictly validate the deployment stack without writing any files.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Turnkey Day-1 onboarding pipeline preparing any custom model checkpoint for Apple Silicon."""
    from sg_infer.engine.bundle.onboard import (
        CompressionConflictError,
        run_onboarding,
    )
    from sg_infer.engine.bundle.sgbundle import BundleValidationError

    raw_ref = model if model is not None else model_path
    if not raw_ref:
        raise typer.BadParameter("Provide a model checkpoint path via argument or --model.")

    resolved_ref = _resolve_cli_model_ref(raw_ref)
    target_out = output_dir or (DEFAULT_RESULTS_DIR / "onboard" / Path(resolved_ref).name)

    try:
        res = run_onboarding(
            resolved_ref,
            target_out,
            ram_gb=ram_gb,
            context_length=context,
            kv_cache_mode=kv_cache,
            weight_preset=weight_preset,
            workspace_dir=workspace,
            package_bundle=True if package else None,
            certify=certify,
            dry_run=dry_run,
        )
    except (CompressionConflictError, BundleValidationError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        typer.echo(res.format_summary())


def _build_assistant_stack_config_from_cli(
    *,
    config_path: Optional[Path],
    profile: Optional[str] = None,
    model: Optional[str],
    strong_model: Optional[str],
    engine: Optional[str],
    adapter: Optional[str],
    adapter_fuse_mode: Optional[str],
    memory: Optional[str],
    kv_cache: Optional[str],
    workspace: Optional[Path],
    hardware_profile: Optional[str],
    max_turns: Optional[int] = None,
    batch_size: Optional[int] = None,
    prefill_refiner: Optional[str] = None,
    wiki_ssd_dir: Optional[str] = None,
    drafter_path: Optional[str] = None,
    enable_web_tools: Optional[bool] = None,
) -> Any:
    from sg_infer.runtime.unified_assistant import (
        SUPPORTED_DEPLOYMENT_PROFILES,
        AssistantStackConfig,
        DeploymentProfile,
    )

    if config_path is not None:
        cfg = AssistantStackConfig.from_file(config_path)
    elif profile is not None:
        norm_prof = profile.strip().lower()
        if norm_prof not in SUPPORTED_DEPLOYMENT_PROFILES:
            raise typer.BadParameter(
                f"profile must be one of: {', '.join(SUPPORTED_DEPLOYMENT_PROFILES)}"
            )
        cfg = AssistantStackConfig.from_profile(cast(DeploymentProfile, norm_prof))
    else:
        cfg = AssistantStackConfig()
    if model is not None:
        cfg.model = model
    if strong_model is not None:
        cfg.strong_model = strong_model
        cfg.enable_cascade = True
    if engine is not None:
        cfg.engine_backend = engine
    if adapter is not None:
        cfg.adapter_path = adapter
    if adapter_fuse_mode is not None:
        if adapter_fuse_mode not in ("bf16_fold_quant", "hotswap", "none"):
            raise typer.BadParameter(
                "adapter-fuse-mode must be one of: bf16_fold_quant, hotswap, none"
            )
        cfg.adapter_fuse_mode = cast(
            Literal["bf16_fold_quant", "hotswap", "none"], adapter_fuse_mode
        )
    if memory is not None:
        cfg.memory_backend = memory
    if kv_cache is not None:
        cfg.kv_cache_mode = kv_cache
    if workspace is not None:
        cfg.workspace_root = str(workspace)
    if hardware_profile is not None:
        if hardware_profile not in ("auto", "m5_pro_48gb", "m5_pro_64gb"):
            raise typer.BadParameter(
                "hardware-profile must be one of: auto, m5_pro_48gb, m5_pro_64gb"
            )
        cfg.hardware_profile = cast(
            Literal["m5_pro_48gb", "m5_pro_64gb", "auto"], hardware_profile
        )
    if max_turns is not None:
        cfg.max_turns = max_turns
    if batch_size is not None:
        cfg.batch_size = batch_size
    if prefill_refiner is not None:
        cfg.prefill_refiner_path = prefill_refiner
        cfg.enable_prefill_refiner = True
    if wiki_ssd_dir is not None:
        cfg.wiki_ssd_index_dir = wiki_ssd_dir
        cfg.enable_wiki_sidecar = True
    if drafter_path is not None:
        cfg.drafter_path = drafter_path
    if enable_web_tools is not None:
        cfg.enable_web_tools = bool(enable_web_tools)
    return cfg


def _format_stack_info_human(info: dict[str, Any]) -> str:
    comps = info["components"]
    guards = info["guardrails"]
    hw = info["hardware"]
    bridges = info.get("bridges", {})
    kv = comps["kv_policy"]["preview"]
    rt_bridge = bridges.get("sg_context_runtime_bridge", {})
    b11_bridge = bridges.get("b11_isdpo_bridge", {})
    refiner = bridges.get("prefill_refiner", {})
    wiki = bridges.get("wiki_ssd_sidecar", {})
    lines = [
        "=== SG-Infer Modular Unified Assistant Stack ===",
        f"Profile          : {info.get('profile') or 'custom'}",
        f"Model            : {info['model']} ({comps['engine']['backend']}, origin={comps['engine']['origin']})",
        f"Spec Drafter     : {comps['engine'].get('drafter_path') or 'disabled'}",
        f"Strong Cascade   : {info['strong_model'] or 'disabled'} ({comps['cascade']['class']})",
        f"Memory Backend   : {comps['memory']['class']} (origin={comps['memory']['origin']}, "
        f"runtime_bridge={rt_bridge.get('active', False)}, embedder={rt_bridge.get('embedder_backend')})",
        f"KV Cache Policy  : {kv['requested_mode']} -> {kv['effective_mode']} "
        f"(clamped={kv['clamped']}, B={kv['batch_size_B']}, K={kv['spec_k']})",
        f"Quant Preset     : {guards['recommended_quant_preset']} ({guards['recommended_quant_bits']}-bit)",
        f"Prefill Refiner  : {refiner.get('class') or 'disabled'} (loaded={refiner.get('loaded', False)})",
        f"Wiki SSD Sidecar : {wiki.get('class') or 'disabled'} (tool={wiki.get('tool_registered', False)})",
        f"Web Tools        : {'enabled (web_search, web_fetch)' if comps['tools'].get('web_tools_enabled') else 'disabled'}",
        f"B11 Sleep Bridge : available={b11_bridge.get('available', False)} "
        f"(obj={b11_bridge.get('consolidation_objective')}, grad_ckpt={b11_bridge.get('grad_checkpoint')})",
        f"Tools            : {comps['tools']['total_tools']} total / "
        f"{comps['tools']['block0_tools']} Block-0 pinned "
        f"(DynamicToolRouter active={comps['tools']['dynamic_router_active']})",
        f"Block-0 SHA-256  : {guards['block0_sha256']} (intact={guards['block0_intact']})",
        f"Adapter Manager  : active={comps['adapter_manager']['active_adapter']} "
        f"(fuse={comps['adapter_manager']['fuse_mode']}, "
        f"discovered={len(info['discovered_local_adapters'])})",
        f"Hardware Fit     : est={hw['estimated_peak_gib']} GiB | "
        f"48GB={hw['m5_pro_48gb']['fits']} (headroom={hw['m5_pro_48gb']['headroom_gib']} GiB) | "
        f"64GB={hw['m5_pro_64gb']['fits']} (headroom={hw['m5_pro_64gb']['headroom_gib']} GiB)",
    ]
    return "\n".join(lines)


@app.command("stack-info")
def stack_info(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional AssistantStackConfig JSON/YAML file.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Deployment profile: flagship_48gb | flagship_64gb | single_fast | byo.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model HF ID, local path, .sgbundle-v1, .gguf, or http:// OpenAI endpoint.",
    ),
    strong_model: Optional[str] = typer.Option(
        None,
        "--strong-model",
        help="Optional co-resident strong escalation model (enables ATTC cascade).",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Engine backend: auto | sg_metal | mlx | openai_http | custom | <registered_plugin>.",
    ),
    adapter: Optional[str] = typer.Option(
        None,
        "--adapter",
        help="Optional post-trained MLX LoRA adapter directory.",
    ),
    adapter_fuse_mode: Optional[str] = typer.Option(
        None,
        "--adapter-fuse-mode",
        help="Adapter integration mode: hotswap | bf16_fold_quant | none.",
    ),
    memory: Optional[str] = typer.Option(
        None,
        "--memory",
        help="Memory backend: auto | sg_context | builtin | none | custom | <registered_plugin>.",
    ),
    kv_cache: Optional[str] = typer.Option(
        None,
        "--kv-cache",
        help="Requested KV cache mode (e.g. kivi_q4, q8, turboquant_fixed, hippocampal_25).",
    ),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Workspace root directory for sandboxed tools.",
    ),
    hardware_profile: Optional[str] = typer.Option(
        None,
        "--hardware-profile",
        help="Hardware envelope: auto | m5_pro_48gb | m5_pro_64gb.",
    ),
    prefill_refiner: Optional[str] = typer.Option(
        None,
        "--prefill-refiner",
        help="Optional QAT-PC-Refine v2.1 safetensors weights path (prefill-only sidecar).",
    ),
    wiki_ssd_dir: Optional[str] = typer.Option(
        None,
        "--wiki-ssd-dir",
        help="Optional B21 offline Wiki SSD bundle directory (isolated CPU sidecar).",
    ),
    drafter_path: Optional[Path] = typer.Option(
        None,
        "--drafter-path",
        help="Optional B34 DFlash-Tree v2 drafter dir/.safetensors for lossless Metal 4 speed.",
    ),
    enable_web_tools: Optional[bool] = typer.Option(
        None,
        "--enable-web-tools/--no-enable-web-tools",
        help="Enable live web_search and SSRF-safe web_fetch tools (default: disabled).",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        min=1,
        help="Batch size for KV policy preview (B > 1 on reasoning triggers Q8 KV guard).",
    ),
    reasoning: bool = typer.Option(
        False,
        "--reasoning",
        help="Preview KV policy for a reasoning turn.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Inspect the resolved modular assistant stack, quant preset, KV policy, adapters, and hardware fit (100% pure CPU)."""
    from sg_infer.runtime.unified_assistant import UnifiedAssistant

    try:
        cfg = _build_assistant_stack_config_from_cli(
            config_path=config,
            profile=profile,
            model=model,
            strong_model=strong_model,
            engine=engine,
            adapter=adapter,
            adapter_fuse_mode=adapter_fuse_mode,
            memory=memory,
            kv_cache=kv_cache,
            workspace=workspace,
            hardware_profile=hardware_profile,
            batch_size=batch_size,
            prefill_refiner=prefill_refiner,
            wiki_ssd_dir=wiki_ssd_dir,
            drafter_path=str(drafter_path) if drafter_path is not None else None,
            enable_web_tools=enable_web_tools,
        )
        with UnifiedAssistant(cfg) as asst:
            info = asst.describe_stack(preview_is_reasoning=reasoning)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(info, indent=2))
    else:
        typer.echo(_format_stack_info_human(info))


@app.command()
def assistant(
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        help="Optional AssistantStackConfig JSON/YAML file.",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Deployment profile: flagship_48gb | flagship_64gb | single_fast | byo.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Model HF ID, local path, .sgbundle-v1, .gguf, or http:// OpenAI endpoint.",
    ),
    strong_model: Optional[str] = typer.Option(
        None,
        "--strong-model",
        help="Optional co-resident strong escalation model for 2-tier ATTC cascade.",
    ),
    engine: Optional[str] = typer.Option(
        None,
        "--engine",
        help="Engine backend: auto | sg_metal | mlx | openai_http | custom | <registered_plugin>.",
    ),
    adapter: Optional[str] = typer.Option(
        None,
        "--adapter",
        help="Optional post-trained MLX LoRA adapter directory.",
    ),
    adapter_fuse_mode: Optional[str] = typer.Option(
        None,
        "--adapter-fuse-mode",
        help="Adapter integration mode: hotswap | bf16_fold_quant | none.",
    ),
    memory: Optional[str] = typer.Option(
        None,
        "--memory",
        help="Memory backend: auto | sg_context | builtin | none | custom | <registered_plugin>.",
    ),
    kv_cache: Optional[str] = typer.Option(
        None,
        "--kv-cache",
        help="KV cache mode (default kivi_q4; automatically upgraded to q8 on batched reasoning).",
    ),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Workspace root directory for sandboxed tools.",
    ),
    hardware_profile: Optional[str] = typer.Option(
        None,
        "--hardware-profile",
        help="Hardware envelope: auto | m5_pro_48gb | m5_pro_64gb.",
    ),
    prefill_refiner: Optional[str] = typer.Option(
        None,
        "--prefill-refiner",
        help="Optional QAT-PC-Refine v2.1 safetensors weights path (prefill-only sidecar).",
    ),
    wiki_ssd_dir: Optional[str] = typer.Option(
        None,
        "--wiki-ssd-dir",
        help="Optional B21 offline Wiki SSD bundle directory (isolated CPU sidecar).",
    ),
    drafter_path: Optional[Path] = typer.Option(
        None,
        "--drafter-path",
        help=(
            "Optional B34 DFlash-Tree v2 drafter dir/.safetensors for lossless Metal 4 "
            "speculative decoding (R20 defaults: tie_margin=1.00, ultra_tie_margin=0.0)."
        ),
    ),
    enable_web_tools: Optional[bool] = typer.Option(
        None,
        "--enable-web-tools/--no-enable-web-tools",
        help="Enable live web_search and SSRF-safe web_fetch tools (default: disabled).",
    ),
    image: Optional[list[Path]] = typer.Option(
        None,
        "--image",
        help="Optional image file path(s) to attach (repeatable: --image a.png --image b.png).",
    ),
    max_turns: Optional[int] = typer.Option(
        None,
        "--max-turns",
        min=1,
        help="Maximum autonomous agent turns per prompt.",
    ),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt",
        help="Optional one-shot prompt (runs interactive loop when omitted).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print resolved modular stack & immutable Block-0 SHA-256 without loading GPU weights.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Run a one-shot or interactive Modular Unified Local Assistant session."""
    from sg_infer.runtime.unified_assistant import UnifiedAssistant

    try:
        cfg = _build_assistant_stack_config_from_cli(
            config_path=config,
            profile=profile,
            model=model,
            strong_model=strong_model,
            engine=engine,
            adapter=adapter,
            adapter_fuse_mode=adapter_fuse_mode,
            memory=memory,
            kv_cache=kv_cache,
            workspace=workspace,
            hardware_profile=hardware_profile,
            max_turns=max_turns,
            prefill_refiner=prefill_refiner,
            wiki_ssd_dir=wiki_ssd_dir,
            drafter_path=str(drafter_path) if drafter_path is not None else None,
            enable_web_tools=enable_web_tools,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    image_paths: list[Path] = [p.expanduser() for p in (image or [])]
    if image_paths and not dry_run:
        for img_p in image_paths:
            if not img_p.is_file():
                typer.echo(f"ERROR: Image file not found: {img_p}", err=True)
                raise typer.Exit(code=1)

    with UnifiedAssistant(cfg) as asst:
        if dry_run:
            info = asst.describe_stack()
            payload = {
                "dry_run": True,
                "block0_sha256": asst.block0_sha256,
                "prompt": prompt,
                "images": [str(p) for p in image_paths],
                "stack": info,
            }
            if json_output:
                typer.echo(json.dumps(payload, indent=2))
            else:
                typer.echo(_format_stack_info_human(info))
                if image_paths:
                    typer.echo(f"Images           : {', '.join(str(p) for p in image_paths)}")
                typer.echo(f"Dry-run OK | immutable Block-0 SHA-256: {asst.block0_sha256}")
            return

        if prompt is not None:
            res = asst.chat_turn(prompt, images=image_paths) if image_paths else asst.chat_turn(prompt)
            if json_output:
                typer.echo(json.dumps(res.to_dict(), indent=2))
            else:
                typer.echo(res.answer)
            return

        # Interactive pure-terminal REPL
        typer.echo(
            f"SG-Infer Unified Assistant ({asst.engine.model_id}, block0={asst.block0_sha256[:12]}). "
            "Type 'exit' or Ctrl-D to quit."
        )
        pending_images: list[Path] = list(image_paths)
        if pending_images:
            typer.echo(
                f"Attached {len(pending_images)} image(s) for Turn 1: "
                f"{', '.join(str(p) for p in pending_images)}"
            )
        while True:
            try:
                user_line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_line:
                continue
            if user_line.lower() in ("exit", "quit", "/quit", "/exit"):
                break
            if pending_images:
                res = asst.chat_turn(user_line, images=pending_images)
                pending_images.clear()
            else:
                res = asst.chat_turn(user_line)
            if json_output:
                typer.echo(json.dumps(res.to_dict(), indent=2))
            else:
                typer.echo(res.answer)


def _handle_chat_slash_command(
    line: str,
    session: Any,
    state: dict[str, Any],
    *,
    to_data_url: Any,
    out_stream: Any,
    color: bool,
) -> Literal["continue", "exit"] | None:
    """Handle interactive Maple/Spruce slash commands (`/think`, `/web`, `/resume`, `/diff`, `/undo`, `/new`, `/image`)."""
    from sg_infer.terminal_ui import (
        BOLD,
        RESET,
        SG_BLUE,
        SG_FAINT,
        SG_MUTED,
        SG_PEACH,
        SG_PINK,
        format_diff_output,
    )

    def _emit(msg: str) -> None:
        out_stream.write(msg + "\n")
        out_stream.flush()

    low = line.lower().strip()
    if low in ("exit", "quit", "/exit", "/quit"):
        _emit(f"{SG_FAINT}bye{RESET}" if color else "bye")
        return "exit"

    if low == "/help":
        lines = [
            "  /think compact|full|off  Switch thinking display mode",
            "  /web on|off              Toggle live web search",
            "  /profile [sync]          Show or sync your global USER_PROFILE.md",
            "  /forget <topic>          Zero-leak forget a topic from local memory",
            "  /memory [undo [id]]      List recent memory updates or undo one",
            "  /sessions                List saved sessions (~/.cache/spruce/sessions/)",
            "  /resume [num|id|last]    List or load a saved session",
            "  /diff                    Show workspace git diff or session edits",
            "  /undo                    Revert the last file edit made in this session",
            "  /search <issue>          Run live TreeSearchSWEAgent on active repo",
            "  /image <path|paste>      Attach a screenshot/image or paste from clipboard",
            "  /paste                   Attach an image directly from the macOS clipboard",
            "  /new                     Start a fresh conversation (long-term memory kept)",
            "  exit                     Quit Maple",
        ]
        for ln in lines:
            _emit(f"{SG_FAINT}{ln}{RESET}" if color else ln)
        return "continue"

    if low == "/new":
        session.reset()
        msg = "  Started a fresh chat (long-term memory kept)."
        _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        return "continue"

    if low in ("/web on", "/web off"):
        state["web_on"] = low.endswith("on")
        msg = f"  Web search: {'on' if state['web_on'] else 'off'}"
        _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        return "continue"

    if low == "/think" or low.startswith("/think "):
        parts = low.split(None, 1)
        if len(parts) == 1:
            msg = f"  Thinking mode: {state['think_mode']} (use /think compact|full|off)"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"
        arg = parts[1].strip()
        if arg == "on":
            arg = "full"
        if arg in ("compact", "full", "off"):
            state["think_mode"] = arg
            msg = f"  Thinking mode: {arg}"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        else:
            msg = f"  Invalid thinking mode {arg!r}. Use: /think compact | full | off"
            _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
        return "continue"

    if low == "/paste" or low in ("/image paste", "/image clipboard"):
        from sg_infer.harness.clipboard import grab_clipboard_image

        try:
            clip = grab_clipboard_image()
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        if clip is None:
            msg = "  No image found on the clipboard."
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"
        state["pending_urls"].append(clip.data_url)
        msg = f"  Attached clipboard image ({clip.width}x{clip.height}, {clip.byte_size // 1024 or 1} KB)"
        _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        return "continue"

    if line.startswith("/image "):
        img_path = Path(line[7:].strip().strip("'\""))
        try:
            state["pending_urls"].append(to_data_url(img_path))
            msg = f"  Attached {img_path.name}"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        except FileNotFoundError as exc:
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
        return "continue"

    if low == "/sessions":
        low = "/resume"
        line = "/resume"

    if low == "/search" or low.startswith("/search "):
        parts = line.strip().split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            msg = "  Usage: /search <issue description>  (runs K=4 TreeSearchSWEAgent on active repo)"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"
        issue_text = parts[1].strip()
        run_fn = getattr(session, "run_swe_search", None)
        if not callable(run_fn):
            msg = "  /search is unavailable for this session."
            _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
            return "continue"
        _emit(
            f"  {SG_BLUE}▸{RESET} {SG_MUTED}Running TreeSearchSWEAgent (K=4 worktrees) on active repo…{RESET}"
            if color
            else "  ▸ Running TreeSearchSWEAgent (K=4 worktrees) on active repo…"
        )
        try:
            res = run_fn(issue_text)
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        wb = getattr(res, "winning_branch", None)
        score_str = str(list(wb.score_tuple)) if wb is not None else "[]"
        status_word = "SOLVED" if getattr(res, "solved", False) else "BEST CANDIDATE"
        _emit(
            f"  {SG_PEACH}{status_word}{RESET} {SG_FAINT}score={score_str} · {len(res.branches)} branches · {res.elapsed_s:.1f}s{RESET}"
            if color
            else f"  {status_word} score={score_str} · {len(res.branches)} branches · {res.elapsed_s:.1f}s"
        )
        win_diff = str(getattr(res, "winning_diff", "") or "")
        if not win_diff.strip():
            _emit(f"  {SG_FAINT}No non-empty patch generated.{RESET}" if color else "  No non-empty patch generated.")
            return "continue"
        _emit(format_diff_output(win_diff, color=color))
        ask_fn = state.get("input_fn") or input
        try:
            ans = str(ask_fn("  apply winning patch to working tree? [y/n] › ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans in ("y", "yes"):
            apply_fn = getattr(session, "apply_patch_diff", None)
            apply_res = apply_fn(win_diff) if callable(apply_fn) else {"ok": False, "error": "apply unsupported"}
            if apply_res.get("ok"):
                msg = f"  {apply_res.get('message', 'Applied patch cleanly.')}"
                _emit(f"{SG_PEACH}{msg}{RESET}" if color else msg)
            else:
                err = apply_res.get("error", "git apply failed")
                _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{err}{RESET}" if color else f"  error: {err}")
        else:
            _emit(f"  {SG_FAINT}Patch discarded.{RESET}" if color else "  Patch discarded.")
        return "continue"

    if low == "/resume" or low.startswith("/resume "):
        parts = line.strip().split(None, 1)
        if len(parts) == 1:
            saved = session.list_saved_sessions(limit=12)
            if not saved:
                msg = "  No saved sessions yet."
                _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
                return "continue"
            header = "  Saved sessions (~/.cache/spruce/sessions/):"
            _emit(f"{BOLD}{SG_MUTED}{header}{RESET}" if color else header)
            for item in saved:
                ts = str(item.get("updated_at", ""))[:16].replace("T", " ")
                turns = int(item.get("turns", 0))
                title = str(item.get("title", "Untitled"))
                if len(title) > 52:
                    title = title[:49] + "…"
                if color:
                    _emit(
                        f"  {SG_BLUE}{item['index']:>2}{RESET}  {SG_FAINT}{item['session_id']}{RESET}  "
                        f"{SG_MUTED}{title}{RESET}  {SG_FAINT}({turns}t · {ts}){RESET}"
                    )
                else:
                    _emit(f"  {item['index']:>2}  {item['session_id']}  {title}  ({turns}t · {ts})")
            hint = "  Use /resume <number|id|last> to load a session."
            _emit(f"{SG_FAINT}{hint}{RESET}" if color else hint)
            return "continue"

        selector = parts[1].strip()
        try:
            loaded = session.resume_session(selector)
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        msg = f"  Resumed session {loaded['session_id']} ({loaded['turns']} turn(s))."
        _emit(f"{SG_PEACH}{msg}{RESET}" if color else msg)
        tail = loaded.get("messages", [])[-4:]
        for m in tail:
            role = str(m.get("role", ""))
            snippet = " ".join(str(m.get("content", "")).splitlines())
            if len(snippet) > 84:
                snippet = snippet[:81] + "…"
            _emit(f"    {SG_FAINT}{role}: {snippet}{RESET}" if color else f"    {role}: {snippet}")
        return "continue"

    if low == "/diff":
        diff_txt = session.get_workspace_diff()
        if not diff_txt.strip():
            msg = "  No changes in workspace."
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        else:
            _emit(format_diff_output(diff_txt, color=color))
        return "continue"

    if low == "/profile" or low.startswith("/profile "):
        parts = line.strip().split(None, 1)
        sub = parts[1].strip() if len(parts) > 1 else ""
        if sub.lower() == "sync" or sub.lower().startswith("sync "):
            sync_fn = getattr(session, "sync_profile_markdown", None)
            if not callable(sync_fn):
                msg = "  /profile sync is unavailable for this session."
                _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
                return "continue"
            sync_arg = sub[4:].strip().strip("'\"") if len(sub) > 4 else ""
            try:
                res = sync_fn(Path(sync_arg) if sync_arg else None)
            except Exception as exc:  # noqa: BLE001
                _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
                return "continue"
            if res.get("ok"):
                counts = res.get("counts") or {}
                added = int(counts.get("added", 0))
                updated = int(counts.get("updated", 0))
                retracted = int(counts.get("retracted", 0))
                unchanged = int(counts.get("unchanged", 0))
                p_str = str(res.get("path") or "")
                loc = f" ({p_str})" if p_str else ""
                summary_txt = (
                    f"added={added}, updated={updated}, retracted={retracted}, unchanged={unchanged}"
                )
                if color:
                    _emit(f"  {SG_PEACH}Synced USER_PROFILE.md{RESET}{SG_FAINT}{loc}{RESET}")
                    _emit(f"  {SG_MUTED}{summary_txt}{RESET}")
                else:
                    _emit(f"  Synced USER_PROFILE.md{loc}")
                    _emit(f"  {summary_txt}")
            else:
                err = str(res.get("error") or res.get("message") or "Profile sync failed.")
                _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{err}{RESET}" if color else f"  error: {err}")
            return "continue"

        if sub:
            msg = "  Usage: /profile [sync]"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"

        get_fn = getattr(session, "get_profile", None)
        if not callable(get_fn):
            msg = "  /profile is unavailable for this session."
            _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
            return "continue"
        try:
            prof = get_fn()
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        p_str = str(prof.get("path") or "")
        md = str(prof.get("markdown") or "").strip()
        if p_str:
            _emit(
                f"  {BOLD}{SG_BLUE}USER_PROFILE.md{RESET}  {SG_FAINT}{p_str}{RESET}"
                if color
                else f"  USER_PROFILE.md  {p_str}"
            )
        else:
            _emit(
                f"  {BOLD}{SG_BLUE}USER_PROFILE.md{RESET}"
                if color
                else "  USER_PROFILE.md"
            )
        if md:
            for md_line in md.splitlines():
                _emit(f"  {SG_MUTED}{md_line}{RESET}" if color else f"  {md_line}")
        else:
            empty_msg = "  (No global profile facts recorded yet.)"
            _emit(f"{SG_FAINT}{empty_msg}{RESET}" if color else empty_msg)
        hint = "  Use /profile sync after editing the file."
        _emit(f"{SG_FAINT}{hint}{RESET}" if color else hint)
        return "continue"

    if low == "/forget" or low.startswith("/forget "):
        parts = line.strip().split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            msg = "  Usage: /forget <topic>  (zero-leak delete across global and project memory)"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"
        topic = parts[1].strip()
        forget_fn = getattr(session, "forget_memory", None)
        if not callable(forget_fn):
            msg = "  /forget is unavailable for this session."
            _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
            return "continue"
        try:
            res = forget_fn(topic)
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        if res.get("ok"):
            deleted = res.get("deleted") or {}
            l0 = int(deleted.get("l0_removed", 0))
            l1 = int(deleted.get("l1_scrubbed", 0))
            l2 = int(deleted.get("l2_retracted", 0))
            total = l0 + l1 + l2
            counts_str = f"L0={l0}, L1={l1}, L2={l2}"
            if total > 0:
                if color:
                    _emit(
                        f"  {SG_PEACH}Forgot{RESET} {SG_MUTED}{topic!r}{RESET}  "
                        f"{SG_FAINT}({counts_str}){RESET}"
                    )
                else:
                    _emit(f"  Forgot {topic!r} ({counts_str})")
            else:
                msg = f"  No stored memory matched {topic!r} ({counts_str})."
                _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        else:
            err = str(res.get("error") or res.get("message") or "Forget failed.")
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{err}{RESET}" if color else f"  error: {err}")
        return "continue"

    if low == "/memory" or low.startswith("/memory "):
        parts = line.strip().split(None, 2)
        if len(parts) >= 2 and parts[1].lower() == "undo":
            target_id = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
            undo_fn = getattr(session, "undo_memory_event", None)
            if not callable(undo_fn):
                msg = "  /memory undo is unavailable for this session."
                _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
                return "continue"
            try:
                res = undo_fn(target_id)
            except Exception as exc:  # noqa: BLE001
                _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
                return "continue"
            if res.get("ok"):
                eid = str(res.get("event_id") or "")
                pill = str(res.get("pill") or "")
                msg = str(res.get("message") or (f"Undid {pill}" if pill else f"Undid {eid}"))
                id_tag = f"  [{eid[:12]}]" if eid else ""
                if color:
                    _emit(
                        f"  {SG_PEACH}Memory undo:{RESET} {SG_MUTED}{msg}{RESET}"
                        f"{SG_FAINT}{id_tag}{RESET}"
                    )
                else:
                    _emit(f"  Memory undo: {msg}{id_tag}")
            else:
                msg = str(res.get("message") or "Nothing to undo in memory.")
                _emit(f"  {SG_FAINT}{msg}{RESET}" if color else f"  {msg}")
            return "continue"

        if len(parts) >= 2:
            msg = "  Usage: /memory [undo [event_id]]"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"

        events_fn = getattr(session, "recent_memory_events", None)
        if not callable(events_fn):
            msg = "  /memory is unavailable for this session."
            _emit(f"{SG_PINK}{msg}{RESET}" if color else msg)
            return "continue"
        try:
            events = list(events_fn(limit=10) or [])
        except Exception as exc:  # noqa: BLE001
            _emit(f"  {SG_PINK}error{RESET} {SG_MUTED}{exc}{RESET}" if color else f"  error: {exc}")
            return "continue"
        if not events:
            msg = "  No recent memory updates yet."
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
            return "continue"
        header = "  Recent memory updates:"
        _emit(f"{BOLD}{SG_MUTED}{header}{RESET}" if color else header)
        for ev in events:
            eid = str(ev.get("event_id") or "")
            short_id = eid[:12] if eid else "-"
            pill = str(ev.get("summary_pill") or ev.get("action") or "memory update")
            undone = bool(ev.get("undone", False))
            reversible = bool(ev.get("reversible", True))
            if undone:
                tag = "undone"
            elif reversible:
                tag = "reversible"
            else:
                tag = "locked"
            if color:
                _emit(
                    f"  {SG_BLUE}{short_id:<12}{RESET}  {SG_MUTED}{pill}{RESET}  "
                    f"{SG_FAINT}({tag}){RESET}"
                )
            else:
                _emit(f"  {short_id:<12}  {pill}  ({tag})")
        hint = "  Use /memory undo [id] to revert a memory update."
        _emit(f"{SG_FAINT}{hint}{RESET}" if color else hint)
        return "continue"

    if low == "/undo":
        res = session.undo_last_edit()
        if res.get("ok"):
            action = res.get("action", "reverted")
            rel = res.get("rel_path", res.get("path", ""))
            msg = f"  Undo: {action} {rel}"
            _emit(f"{SG_PEACH}{msg}{RESET}" if color else msg)
        else:
            msg = f"  {res.get('message', 'Nothing to undo in this session.')}"
            _emit(f"{SG_FAINT}{msg}{RESET}" if color else msg)
        return "continue"

    return None


def _run_chat_stream_turn(
    session: Any,
    line: str,
    *,
    images: list[str],
    web_on: bool,
    think_mode: Literal["full", "compact", "off"],
    model_label: str,
    stream: Any,
    animate: bool,
    force_color: bool | None = None,
    interactive_permissions: bool = True,
    input_fn: Any = None,
) -> dict[str, Any] | None:
    """Execute one streaming chat turn with TurnRenderer + inline tool permission prompts."""
    from sg_infer.terminal_ui import (
        RESET,
        SG_FAINT,
        SG_MUTED,
        TurnRenderer,
        prompt_tool_permission,
    )

    renderer = TurnRenderer(
        model_label=model_label,
        stream=stream,
        animate=animate,
        think_mode=think_mode,
        force_color=force_color,
    )
    stream.write("\n")
    stream.flush()
    done_ev: dict[str, Any] | None = None

    for ev in session.stream_chat(
        line,
        images=images,
        web_search=web_on,
        thinking=(think_mode != "off"),
        interactive_permissions=interactive_permissions,
    ):
        etype = ev.get("type")
        if etype == "permission_request":
            renderer.pause_for_prompt()
            decision = prompt_tool_permission(
                str(ev.get("name") or "tool"),
                ev.get("arguments"),
                input_fn=input_fn,
                stream=stream,
                color=force_color,
            )
            reply_fn = ev.get("reply")
            if callable(reply_fn):
                reply_fn(decision)
        elif etype == "thinking" and ev.get("delta"):
            renderer.on_thinking(str(ev["delta"]))
        elif etype == "tool":
            renderer.on_tool(str(ev.get("name") or "tool"), ev.get("arguments"))
        elif etype == "tool_done":
            renderer.on_tool_done(ok=bool(ev.get("ok", True)))
        elif etype == "tool_denied":
            pass  # Already acknowledged inline by prompt_tool_permission
        elif etype == "text" and ev.get("delta"):
            renderer.on_text(str(ev["delta"]))
        elif etype == "done":
            done_ev = ev
            renderer.on_done(ev)
            mem_evs = ev.get("memory_events") or []
            if isinstance(mem_evs, list) and mem_evs:
                pills: list[str] = []
                for mev in mem_evs:
                    if isinstance(mev, dict):
                        p = str(mev.get("summary_pill") or mev.get("predicate") or "").strip()
                    elif hasattr(mev, "summary_pill") and callable(mev.summary_pill):
                        p = str(mev.summary_pill()).strip()
                    else:
                        p = str(mev).strip()
                    if p and p not in pills:
                        pills.append(p)
                if pills:
                    use_color = (
                        bool(force_color)
                        if force_color is not None
                        else bool(getattr(stream, "isatty", lambda: False)())
                    )
                    pill_text = "; ".join(pills[:3])
                    if len(pills) > 3:
                        pill_text += f"; +{len(pills) - 3} more"
                    if use_color:
                        stream.write(
                            f"  {SG_FAINT}· remembered: {SG_MUTED}{pill_text}"
                            f"{SG_FAINT}  (/memory undo){RESET}\n"
                        )
                    else:
                        stream.write(f"  · remembered: {pill_text}  (/memory undo)\n")
                    stream.flush()
        elif etype == "error":
            renderer.on_error(str(ev.get("detail") or "unknown error"))
    return done_ev


@app.command()
def chat(
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        help="Project folder for workspace tools (auto-uses current directory in interactive TTY unless --safe).",
    ),
    safe: bool = typer.Option(
        False,
        "--safe",
        help="Disable all cwd/workspace/shell tools (keeps only auto-allowed everyday tools).",
    ),
    yolo: bool = typer.Option(
        False,
        "--yolo",
        help="Auto-approve workspace file edits and shell commands for this session without prompting.",
    ),
    no_web: bool = typer.Option(
        False,
        "--no-web",
        help="Start offline without web search.",
    ),
    no_think: bool = typer.Option(
        False,
        "--no-think",
        help="Disable streaming thinking tokens (direct answers only).",
    ),
    think: str = typer.Option(
        "full",
        "--think",
        help="Initial thinking display mode: compact | full | off.",
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume",
        help="Resume a saved session by index, ID, or 'last'.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Override default Wave 3.5 model path.",
    ),
    drafter_path: Optional[Path] = typer.Option(
        None,
        "--drafter-path",
        help="Override default B34-v2.1 fast drafter path.",
    ),
    image: Optional[list[Path]] = typer.Option(
        None,
        "--image",
        help="Optional image(s) to attach to your first message.",
    ),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt",
        help="Optional one-shot question.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print resolved zero-knob daily stack without loading GPU weights.",
    ),
) -> None:
    """Zero-knob daily terminal chat (Maple + speculative drafter + screened Q8 head + memory + everyday tools + inline approvals)."""
    import sys

    from sg_infer.runtime.daily_chat import DailyChatSession

    if safe and yolo:
        raise typer.BadParameter("Cannot combine --safe and --yolo.")

    norm_think = think.strip().lower()
    if norm_think == "on":
        norm_think = "full"
    if norm_think not in ("compact", "full", "off"):
        raise typer.BadParameter("--think must be one of: compact, full, off")
    if no_think:
        norm_think = "off"
    think_mode: Literal["full", "compact", "off"] = cast(Literal["full", "compact", "off"], norm_think)

    is_tty = bool(sys.stdin.isatty() and sys.stdout.isatty())
    if safe:
        effective_workspace: Path | None = None
        perm_mode: Literal["safe", "ask", "yolo"] = "safe"
    elif workspace is not None:
        effective_workspace = workspace
        perm_mode = "yolo" if yolo else ("ask" if (prompt is None and is_tty) else "yolo")
    elif yolo:
        effective_workspace = Path.cwd()
        perm_mode = "yolo"
    elif prompt is None and not dry_run and is_tty:
        effective_workspace = Path.cwd()
        perm_mode = "ask"
    else:
        effective_workspace = None
        perm_mode = "safe"

    try:
        session = DailyChatSession.from_defaults(
            model=model,
            drafter_path=str(drafter_path) if drafter_path is not None else None,
            workspace=effective_workspace,
            enable_everyday_tools=True,
            permission_mode=perm_mode,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    def _to_data_url(p: Path) -> Path:
        resolved = p.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"Image not found: {resolved}")
        return resolved

    try:
        if resume is not None and not dry_run:
            try:
                session.resume_session(resume)
            except Exception as exc:  # noqa: BLE001
                typer.echo(f"ERROR: Could not resume session {resume!r}: {exc}", err=True)
                raise typer.Exit(code=1) from exc

        st = session.status()
        if dry_run:
            typer.echo(json.dumps(st, indent=2))
            return

        web_on = not no_web
        pending_urls = [_to_data_url(p) for p in (image or [])]
        if prompt is not None:
            for ev in session.stream_chat(
                prompt,
                images=pending_urls,
                web_search=web_on,
                thinking=(think_mode != "off"),
                interactive_permissions=False,
            ):
                if ev["type"] == "text":
                    typer.echo(ev["delta"], nl=False)
                elif ev["type"] == "error":
                    typer.echo(f"\nERROR: {ev.get('detail')}", err=True)
                    raise typer.Exit(code=1)
            typer.echo("")
            return

        from sg_infer.terminal_ui import (
            BOLD,
            RESET,
            SG_BLUE,
            SG_FAINT,
            SG_MUTED,
            AnimatedStripeLoader,
            render_stripe_bar,
        )

        model_label = st.get("model_name", "Maple")
        out_is_tty = bool(sys.stdout.isatty())
        mode_tag = (
            f"cwd ({st.get('permission_mode', perm_mode)})"
            if st.get("workspace_tools")
            else "safe"
        )
        head_tag = " · screened Q8 head" if st.get("screened_head") else ""

        typer.echo("")
        typer.echo(
            f"  {BOLD}{model_label}{RESET}  "
            f"{SG_MUTED}Standard Gaussian · local on Apple Silicon{RESET}"
        )
        typer.echo(
            f"  {SG_FAINT}"
            f"thinking {think_mode} · "
            f"web {'on' if web_on else 'off'} · "
            f"memory {'on' if st.get('memory_active') else 'off'}"
            f"{head_tag} · "
            f"{mode_tag}"
            f"{RESET}"
        )
        typer.echo(
            f"  {SG_FAINT}"
            "/think compact|full|off · /web on|off · /profile · /memory · /forget · /diff · /undo · /help · exit"
            f"{RESET}"
        )
        typer.echo("")

        loader = AnimatedStripeLoader(
            f"loading {model_label.lower()}",
            width=44,
            intro=True,
            stream=sys.stdout,
            prefix="  ",
        )
        loader.start()
        load_s: float | None = None
        try:
            load_s = session.warm_load()
        finally:
            static_bar = render_stripe_bar(44) if out_is_tty else ("─" * 44)
            if load_s is not None:
                loader.stop(f"  {static_bar}  {SG_FAINT}ready in {load_s:.1f}s{RESET}\n")
            else:
                loader.stop()

        repl_state: dict[str, Any] = {
            "web_on": web_on,
            "think_mode": think_mode,
            "pending_urls": pending_urls,
        }

        while True:
            try:
                prompt_str = (
                    f"\n{BOLD}{SG_BLUE}you{RESET} {SG_MUTED}›{RESET} "
                    if out_is_tty
                    else "\nyou > "
                )
                line = input(prompt_str).strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo(f"\n{SG_FAINT}bye{RESET}")
                break
            if not line:
                continue

            cmd_action = _handle_chat_slash_command(
                line,
                session,
                repl_state,
                to_data_url=_to_data_url,
                out_stream=sys.stdout,
                color=out_is_tty,
            )
            if cmd_action == "exit":
                break
            if cmd_action == "continue":
                continue

            imgs_for_turn = list(repl_state["pending_urls"])
            repl_state["pending_urls"].clear()
            _run_chat_stream_turn(
                session,
                line,
                images=imgs_for_turn,
                web_on=bool(repl_state["web_on"]),
                think_mode=cast(Literal["full", "compact", "off"], repl_state["think_mode"]),
                model_label=model_label,
                stream=sys.stdout,
                animate=out_is_tty,
                interactive_permissions=bool(st.get("workspace_tools") and perm_mode == "ask"),
            )
    finally:
        session.close()



if __name__ == "__main__":
    app()
