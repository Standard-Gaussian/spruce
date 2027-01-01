# Spruce

**Spruce** is [Standard Gaussian](https://huggingface.co/standardgaussian)'s native Apple Silicon Metal inference engine and terminal runtime for [Maple](https://huggingface.co/standardgaussian/maple-26b-mlx) and other Apple Silicon MLX models, released under the Apache License 2.0.

## Quickstart

```bash
uv tool install git+https://github.com/Standard-Gaussian/spruce
spruce chat
```

Running bare `spruce` (with no subcommand) also launches interactive terminal chat.

Or install with `pip` inside a Python 3.12 virtual environment:

```bash
pip install git+https://github.com/Standard-Gaussian/spruce
spruce chat
```

On first run, Spruce automatically downloads [`standardgaussian/maple-26b-mlx`](https://huggingface.co/standardgaussian/maple-26b-mlx) (~15.5 GB, including the bundled speculative `drafter/`) to `~/.cache/spruce/models/maple-26b-mlx` (override with `SPRUCE_MODEL_DIR`) and compiles `libsg_metal.dylib` into `~/.cache/spruce/lib/` using Xcode Command Line Tools (`clang++`), falling back cleanly to pure MLX if build tools are unavailable.

### Terminal Chat Commands

Inside `spruce` / `spruce chat`, responses stream syntax-highlighted code blocks, collapsible thinking tokens, tool calls with inline approvals, answers, and real decode throughput (`tok/s`):

- `/think compact|full|off` — switch thinking display mode (`--no-think` starts with thinking off)
- `/web on|off` — toggle live web search (on by default; pass `--no-web` to start offline)
- `/image <path>` or `/paste` — attach a local image/screenshot or paste directly from the macOS clipboard (or pass `--image <path>` on startup)
- `/sessions` and `/resume [num|id|last]` — list and resume saved conversations (`~/.cache/spruce/sessions/`)
- `/diff` and `/undo` — inspect workspace diffs and revert file edits made during the session
- `/search <issue>` — run parallel worktree SWE tree search (`TreeSearchSWEAgent`) on the active repository
- `/new` — start a fresh conversation while keeping long-term memory
- `exit` — quit the session

### Local API Server & Model Overrides

**OpenAI & Anthropic Compatible Local Server:**

```bash
spruce serve
```

Starts a loopback server at `http://127.0.0.1:8080` exposing `/v1/chat/completions`, `/v1/messages`, `/v1/models`, and `/v1/telemetry`, with automatic bundled `drafter/` detection.

**Local Model Directory Override & Optional Workspace Tools:**

```bash
spruce chat --model /path/to/local/model
spruce chat --model /path/to/local/model --workspace /path/to/project
spruce serve --model /path/to/local/model
```

By default, interactive TTY sessions offer safe everyday tools (`create_pdf`, `save_file`, `search_devdocs`, web search) plus inline `[y]es / [n]o / [a]lways` approval prompts before workspace edits or shell commands; pass `--safe` to disable all workspace/shell tools completely, or `--yolo` to auto-approve within `--workspace`.

## Why We Built Spruce

Single-user decoding on Apple Silicon is memory-bandwidth bound, and generic runtimes lose both speed and quality on sparse Mixture-of-Experts models. Spruce is built around the hardware and model together:

- **Native Metal execution (`libsg_metal`):** Objective-C++ and Metal kernels execute transformer layers, fused quantized projections, lossless Cauchy-Schwarz screened exact Q8 `lm_head`, heterogeneous Q8 KV caching, zero-copy `B=1..8` shared-prefix batch decoding, and GPU argmax inside single command buffers with minimal Python overhead.
- **FP32 MoE routers and mixed precision:** Keeps sparse Mixture-of-Experts routing exact while streaming 4-bit routed experts and 8-bit attention, embeddings, and dense shared MLPs.
- **Lossless speculative tree decoding:** Automatically detects the 66 MiB `drafter/` bundled inside `maple-26b-mlx` to verify candidate token trees in parallel with exact target-model parity.
- **Persistent KV prefix caching:** Radix prefix reuse and quantized KV modes cut warm 8K-context time-to-first-token below 100 ms.
- **Terminal-first local assistant runtime:** Ships with an interactive streaming terminal chat (`spruce` / `spruce chat`), OpenAI and Anthropic compatible HTTP endpoints (`spruce serve`), live streaming thinking, native image/screenshot vision, optional live web search, and safe-by-default tool sandboxing.

## Throughput & Memory (Apple M5 Pro 48 GB)

Self-reported measurements running [`standardgaussian/maple-26b-mlx`](https://huggingface.co/standardgaussian/maple-26b-mlx) on an Apple M5 Pro (48 GB unified memory):

| Runtime | Decode Throughput | Warm 8K TTFT | Peak Unified Memory |
| --- | ---: | ---: | ---: |
| Stock `mlx-lm` (autoregressive) | ~62–65 tok/s | — | ~16.5–17.1 GB |
| Spruce (native Metal, autoregressive) | ~63–66 tok/s | ~93 ms | ~17.1 GB |
| Spruce + bundled `drafter/` (lossless spec) | **~76–150 tok/s** | **~93 ms** | **~17.1 GB** |

With the bundled speculative drafter active, throughput measures 107–150 tok/s across chat, coding, math, and 8K-context prompts, and ~76 tok/s on 4K open prose, with zero distribution drift relative to greedy autoregressive decoding.

## Architecture Overview

- `sg_infer/hub.py`: Default Maple model cache resolution (`$SPRUCE_MODEL_DIR` / `~/.cache/spruce/models/maple-26b-mlx`), automatic Hugging Face download, and bundled `drafter/` detection.
- `sg_infer/native/sg_metal/`: Objective-C++ and Metal shaders (`sg_metal.mm`, `sg_metal.metal`, `sg_metal.h`, `Makefile`) compiled automatically into `~/.cache/spruce/lib/` on first run for fused quantized GEMV/GEMM, MoE dispatch, KV cache, and speculative verification.
- `sg_infer/engine/`: Native Metal bridge, mixed-precision model loaders, speculative tree decoding (`dflash_tree_v2_mlx.py`), KV cache policies, grammar-constrained tool decoding, and native Gemma-4 vision encoding.
- `sg_infer/server/`: FastAPI OpenAI/Anthropic API server (`app.py`), radix prefix cache, and NVMe session store.
- `sg_infer/runtime/`: Modular assistant stack and daily terminal chat session (`daily_chat.py`) connecting engine providers, memory backends, KV precision policies, and tool registries.
- `sg_infer/harness/`: Prefix-locked multi-turn agent loop, sandboxed workspace tools, SSRF-safe live web search, and local memory stores.

## Requirements

- **Hardware:** Apple Silicon Mac (24 GB+ unified memory to run Maple 26B; 32 GB, 48 GB, or 64 GB+ recommended for long contexts)
- **OS:** macOS (Apple Silicon `arm64`)
- **Python:** Python 3.12 (`>=3.12,<3.13`)
- **Build Tools (optional, recommended):** Xcode Command Line Tools (`xcode-select --install`) for native Metal library compilation; Spruce falls back cleanly to pure MLX if unavailable

## Running Tests

```bash
git clone https://github.com/Standard-Gaussian/spruce.git
cd spruce
uv sync
pytest
```

## License

Released under the [Apache License 2.0](LICENSE). Copyright 2026 Standard Gaussian.
