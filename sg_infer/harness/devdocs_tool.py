"""Zero-MLX CPU-only offline DevDocs NVMe sidecar & `search_devdocs` Tier-0 tool.

Hard systems invariants:
  * Strictly ZERO ``mlx``, ZERO ``torch``, ZERO CoreML/ANE imports or GPU calls.
  * Pure NumPy + SQLite read-only (`PRAGMA cache_size=-2048`) matching exact ``spruce_devdocs_v1``
    on-disk layout (`devdocs_meta.json`, `devdocs_fts.sqlite`, `devdocs_vec.bin`,
    `devdocs_scales.bin`).
  * Lazy-loaded: ``0 MB`` RAM and zero SQLite/mmap handles until the first query (`<150 MB`
    peak RSS when loaded; smooth fallback to exact `symbol_lookup` + weighted FTS5 BM25
    whenever local `bge-small-en-v1.5` safetensors weights are not cached).
  * Supports domain filtering (`python`/`stdlib`, `posix`/`posix_man`, `git`/`git_doc`,
    `pypi`/`installed_pkg`) and calibrated ``[NO_VERIFIED_DEVDOC]`` abstention on
    out-of-domain or fictional API trap queries.
"""

from __future__ import annotations

import gc
import json
import math
import mmap
import os
import re
import sqlite3
import struct
import threading
import time
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    from sg_infer.harness.tools import ToolSpec

DEVDOCS_SCHEMA_VERSION: str = "spruce_devdocs_v1"
DEFAULT_BGE_MODEL_ID: str = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "
DEFAULT_USER_DEVDOCS_DIR: Path = (
    Path.home() / ".local" / "share" / "standard-gaussian" / "devdocs"
)
DEFAULT_USER_MODELS_DIR: Path = (
    Path.home() / ".local" / "share" / "standard-gaussian" / "models"
)

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

DOMAIN_ALIASES: dict[str, str] = {
    "python": "stdlib",
    "python_stdlib": "stdlib",
    "stdlib": "stdlib",
    "posix": "posix_man",
    "posix_cli": "posix_man",
    "posix_man": "posix_man",
    "man": "posix_man",
    "git": "git_doc",
    "git_vcs": "git_doc",
    "git_doc": "git_doc",
    "pypi": "installed_pkg",
    "pypi_ecosystem": "installed_pkg",
    "installed_pkg": "installed_pkg",
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
        "get", "how", "i", "if", "in", "into", "is", "it", "of", "on", "or", "python", "return",
        "returns", "that", "the", "this", "to", "use", "used", "using", "what", "when", "which",
        "with", "you", "your", "function", "method", "module", "command", "option", "flag",
    }
)
_GENERIC_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "read", "write", "apply", "column", "open", "print", "split", "join", "copy", "sort",
        "head", "tail", "wait", "kill", "test", "time", "date", "file", "line", "make", "more",
        "less", "nice", "true", "false", "id", "env", "cal", "cut", "cat", "path", "text",
        "name", "key", "value", "list", "dict", "set", "map", "run", "add", "log", "diff",
        "check", "create", "find", "match", "size", "axis", "order", "group", "lock", "load",
        "git", "posix", "manpage", "stdlib", "pypi", "decorator", "configuration", "config",
        "internal", "flag", "flags", "cli", "tool", "utility", "package", "library",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")
_API_SYM_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_GIT_CMD_RE = re.compile(r"\bgit[\s-]+([a-z][a-z0-9-]{1,32})\b", re.IGNORECASE)
_MAN_CMD_RE = re.compile(r"\b(?:manpage|man)\s+([a-z][a-z0-9_.-]{1,32})\b", re.IGNORECASE)
_SNAKE_ID_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", re.IGNORECASE)


def normalize_symbol_key(text: str) -> str:
    """Canonical lowercase lookup key matching ``symbol_lookup.norm_key``."""
    return re.sub(r"\s+", " ", text.strip().lower())


def normalize_domain_filter(
    domain: str | Sequence[str] | None,
) -> tuple[str, ...] | None:
    """Normalize a single domain alias or sequence of domain names into canonical sources."""
    if domain is None:
        return None
    raw_items: list[str]
    if isinstance(domain, str):
        val = domain.strip().lower()
        if not val or val == "all":
            return None
        raw_items = [val]
    else:
        raw_items = [str(d).strip().lower() for d in domain if str(d).strip()]

    out: list[str] = []
    for item in raw_items:
        if item == "all":
            return None
        mapped = DOMAIN_ALIASES.get(item, item)
        if mapped and mapped not in out:
            out.append(mapped)
    return tuple(out) if out else None


def is_valid_devdocs_bundle(bundle_dir: Path | str | None) -> bool:
    """Return True if ``bundle_dir`` contains a readable ``spruce_devdocs_v1`` index."""
    if bundle_dir is None:
        return False
    p = Path(bundle_dir).expanduser()
    return (p / "devdocs_meta.json").is_file() and (p / "devdocs_fts.sqlite").is_file()


def _repo_relative_devdocs_dir() -> Path:
    """Return default Spruce cache DevDocs artifact path."""
    return Path.home() / ".cache" / "spruce" / "devdocs_index"


def discover_devdocs_bundle(explicit_dir: str | Path | None = None) -> Path | None:
    """Auto-discover a local ``spruce_devdocs_v1`` bundle.

    When ``explicit_dir`` is provided, checks ONLY that directory (so empty/missing explicit
    directories cleanly report unavailable rather than silently reading another bundle).
    Otherwise checks:
      1. ``$SG_DEVDOCS_DIR``
      2. ``~/.local/share/standard-gaussian/devdocs``
      3. ``~/.cache/spruce/devdocs_index``
    """
    if explicit_dir is not None:
        cand = Path(explicit_dir).expanduser()
        return cand.resolve() if is_valid_devdocs_bundle(cand) else None

    candidates: list[Path] = []
    env_dir = os.environ.get("SG_DEVDOCS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(DEFAULT_USER_DEVDOCS_DIR)
    candidates.append(_repo_relative_devdocs_dir())

    for cand in candidates:
        if is_valid_devdocs_bundle(cand):
            return cand.resolve()
    return None


# ---------------------------------------------------------------------------
# Pure-NumPy CPU-Only `sq8` INT8 BGE-Small-en-v1.5 Embedder (~33 MB RAM)
# ---------------------------------------------------------------------------


def _gelu_np(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26 GELU approximation (<1.5e-7 error, pure NumPy)."""
    z = x * np.float32(_INV_SQRT2)
    sign = np.sign(z)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    poly = t * (
        np.float32(0.254829592)
        + t
        * (
            np.float32(-0.284496736)
            + t
            * (
                np.float32(1.421413741)
                + t * (np.float32(-1.453152027) + t * np.float32(1.061405429))
            )
        )
    )
    erf_v = sign * (np.float32(1.0) - poly * np.exp(-(az * az)))
    return np.float32(0.5) * x * (np.float32(1.0) + erf_v)


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + np.float32(eps)) * w + b


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _pack_sq8_cols(w_kn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wf = np.ascontiguousarray(w_kn, dtype=np.float32)
    sc = np.maximum(np.max(np.abs(wf), axis=0) / np.float32(127.0), np.float32(1e-8))
    wf /= sc[None, :]
    np.rint(wf, out=wf)
    np.clip(wf, -127.0, 127.0, out=wf)
    q = np.ascontiguousarray(wf.astype(np.int8))
    del wf
    return q, np.ascontiguousarray(sc.astype(np.float32))


def _read_safetensor_f32(f: Any, data_start: int, header: dict[str, Any], key: str) -> np.ndarray:
    info = header.get(key) or header.get(f"bert.{key}")
    if info is None:
        raise KeyError(f"Missing tensor {key!r} in safetensors header")
    dtype_s = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    off0, off1 = info["data_offsets"]
    f.seek(data_start + off0)
    raw = f.read(off1 - off0)
    if dtype_s == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype_s == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_s == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype {dtype_s!r} for {key!r}")


def _stream_word_embeddings_sq8(
    f: Any, data_start: int, header: dict[str, Any], key: str = "embeddings.word_embeddings.weight"
) -> tuple[np.ndarray, np.ndarray]:
    info = header.get(key) or header.get(f"bert.{key}")
    if info is None:
        raise KeyError(f"Missing tensor {key!r} in safetensors header")
    dtype_s = info["dtype"]
    vocab, dim = (int(d) for d in info["shape"])
    off0 = int(info["data_offsets"][0])
    elem_bytes = 4 if dtype_s == "F32" else 2
    wq = np.empty((vocab, dim), dtype=np.int8)
    ws = np.empty((vocab,), dtype=np.float32)

    f.seek(data_start + off0)
    chunk = 1024
    for start in range(0, vocab, chunk):
        n = min(chunk, vocab - start)
        raw = f.read(n * dim * elem_bytes)
        if dtype_s == "F32":
            buf = np.frombuffer(raw, dtype=np.float32).reshape(n, dim).copy()
        elif dtype_s == "F16":
            buf = np.frombuffer(raw, dtype=np.float16).reshape(n, dim).astype(np.float32)
        elif dtype_s == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            buf = u16.view(np.float32).reshape(n, dim).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_s!r} for {key!r}")
        sc = np.maximum(np.max(np.abs(buf), axis=1) / np.float32(127.0), np.float32(1e-8))
        buf /= sc[:, None]
        np.rint(buf, out=buf)
        np.clip(buf, -127.0, 127.0, out=buf)
        wq[start : start + n] = buf.astype(np.int8)
        ws[start : start + n] = sc
    return wq, ws


def resolve_local_bge_snapshot(model_id_or_path: str = DEFAULT_BGE_MODEL_ID) -> Path | None:
    """Locate an already-cached local ``bge-small-en-v1.5`` snapshot without network calls."""
    def _has_files(d: Path) -> bool:
        return (
            d.is_dir()
            and (d / "config.json").is_file()
            and (d / "tokenizer.json").is_file()
            and (d / "model.safetensors").is_file()
        )

    p = Path(model_id_or_path).expanduser()
    if _has_files(p):
        return p.resolve()

    slug_hf = f"models--{model_id_or_path.replace('/', '--')}"
    slug_sg = model_id_or_path.replace("/", "--")
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
    hub_snap_root = hf_home / "hub" / slug_hf / "snapshots"
    if hub_snap_root.is_dir():
        for cand in sorted(hub_snap_root.iterdir(), reverse=True):
            if _has_files(cand):
                return cand.resolve()

    sg_local = DEFAULT_USER_MODELS_DIR / slug_sg
    if _has_files(sg_local):
        return sg_local.resolve()
    if sg_local.is_dir():
        for cfg in sorted(sg_local.rglob("config.json"), reverse=True):
            if _has_files(cfg.parent):
                return cfg.parent.resolve()
    return None


class _Sq8BgeNumpyEmbedder:
    """Zero-MLX, Zero-PyTorch pure-NumPy `sq8` INT8 BGE-small-en-v1.5 embedder (~33 MB RAM)."""

    def __init__(self, snapshot_dir: Path, *, max_length: int = 128) -> None:
        from tokenizers import Tokenizer

        cfg = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
        self.dim = int(cfg.get("hidden_size", 384))
        self.num_layers = int(cfg.get("num_hidden_layers", 12))
        self.num_heads = int(cfg.get("num_attention_heads", 12))
        self.head_dim = self.dim // self.num_heads
        self.eps = float(cfg.get("layer_norm_eps", 1e-12))
        self.max_length = int(min(max_length, int(cfg.get("max_position_embeddings", 512))))
        self._scale = np.float32(1.0 / math.sqrt(self.head_dim))

        tok = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
        tok.enable_truncation(max_length=self.max_length)
        tok.no_padding()
        self.tokenizer = tok

        self._layers: list[dict[str, np.ndarray]] = []
        with (snapshot_dir / "model.safetensors").open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen).decode("utf-8"))
            data_start = 8 + hlen

            self._word_q, self._word_s = _stream_word_embeddings_sq8(f, data_start, header)
            self._pos = _read_safetensor_f32(
                f, data_start, header, "embeddings.position_embeddings.weight"
            )[: self.max_length].copy()
            self._tt0 = _read_safetensor_f32(
                f, data_start, header, "embeddings.token_type_embeddings.weight"
            )[0].copy()
            self._emb_ln_w = _read_safetensor_f32(f, data_start, header, "embeddings.LayerNorm.weight")
            self._emb_ln_b = _read_safetensor_f32(f, data_start, header, "embeddings.LayerNorm.bias")

            for i in range(self.num_layers):
                p = f"encoder.layer.{i}"
                qw = _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.query.weight").T
                kw = _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.key.weight").T
                vw = _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.value.weight").T
                qkv_q, qkv_s = _pack_sq8_cols(np.concatenate([qw, kw, vw], axis=1))
                del qw, kw, vw
                qkv_b = np.concatenate(
                    [
                        _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.query.bias"),
                        _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.key.bias"),
                        _read_safetensor_f32(f, data_start, header, f"{p}.attention.self.value.bias"),
                    ]
                )
                ao_q, ao_s = _pack_sq8_cols(
                    _read_safetensor_f32(f, data_start, header, f"{p}.attention.output.dense.weight").T
                )
                in_q, in_s = _pack_sq8_cols(
                    _read_safetensor_f32(f, data_start, header, f"{p}.intermediate.dense.weight").T
                )
                out_q, out_s = _pack_sq8_cols(
                    _read_safetensor_f32(f, data_start, header, f"{p}.output.dense.weight").T
                )
                self._layers.append(
                    {
                        "qkv_q": qkv_q,
                        "qkv_s": qkv_s,
                        "qkv_b": qkv_b,
                        "ao_q": ao_q,
                        "ao_s": ao_s,
                        "ao_b": _read_safetensor_f32(f, data_start, header, f"{p}.attention.output.dense.bias"),
                        "aln_w": _read_safetensor_f32(f, data_start, header, f"{p}.attention.output.LayerNorm.weight"),
                        "aln_b": _read_safetensor_f32(f, data_start, header, f"{p}.attention.output.LayerNorm.bias"),
                        "in_q": in_q,
                        "in_s": in_s,
                        "in_b": _read_safetensor_f32(f, data_start, header, f"{p}.intermediate.dense.bias"),
                        "out_q": out_q,
                        "out_s": out_s,
                        "out_b": _read_safetensor_f32(f, data_start, header, f"{p}.output.dense.bias"),
                        "oln_w": _read_safetensor_f32(f, data_start, header, f"{p}.output.LayerNorm.weight"),
                        "oln_b": _read_safetensor_f32(f, data_start, header, f"{p}.output.LayerNorm.bias"),
                    }
                )
        gc.collect()

    @staticmethod
    def _sq8_linear(x: np.ndarray, q: np.ndarray, s: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (x @ q.astype(np.float32)) * s + b

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a unit-normalized FP32 ``[dim]`` vector."""
        ids = self.tokenizer.encode(BGE_QUERY_PREFIX + query).ids
        if not ids:
            return np.zeros((self.dim,), dtype=np.float32)
        idx = np.asarray(ids, dtype=np.int32)
        seq_len = len(idx)

        x = self._word_q[idx].astype(np.float32) * self._word_s[idx, None]
        x += self._pos[:seq_len]
        x += self._tt0
        x = _layer_norm_np(x, self._emb_ln_w, self._emb_ln_b, self.eps)

        for ly in self._layers:
            qkv = self._sq8_linear(x, ly["qkv_q"], ly["qkv_s"], ly["qkv_b"]).reshape(
                seq_len, 3, self.num_heads, self.head_dim
            )
            q = np.transpose(qkv[:, 0], (1, 0, 2))
            k = np.transpose(qkv[:, 1], (1, 0, 2))
            v = np.transpose(qkv[:, 2], (1, 0, 2))
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * self._scale
            probs = _softmax_np(scores, axis=-1)
            attn = np.transpose(np.matmul(probs, v), (1, 0, 2)).reshape(seq_len, self.dim)
            h = self._sq8_linear(attn, ly["ao_q"], ly["ao_s"], ly["ao_b"])
            x = _layer_norm_np(x + h, ly["aln_w"], ly["aln_b"], self.eps)

            ff = _gelu_np(self._sq8_linear(x, ly["in_q"], ly["in_s"], ly["in_b"]))
            ff = self._sq8_linear(ff, ly["out_q"], ly["out_s"], ly["out_b"])
            x = _layer_norm_np(x + ff, ly["oln_w"], ly["oln_b"], self.eps)

        cls = x[0].astype(np.float32)
        norm = float(np.linalg.norm(cls))
        return cls / max(norm, 1e-12)


# ---------------------------------------------------------------------------
# Query Parsing & Snippet Helpers
# ---------------------------------------------------------------------------


def _extract_query_terms(query: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query):
        tok = raw.strip(".-").lower()
        if len(tok) < 2 or tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _extract_symbol_candidates(query: str) -> tuple[list[str], list[str]]:
    strong: list[str] = []
    weak: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], sym: str) -> None:
        key = normalize_symbol_key(sym)
        if key and key not in seen:
            seen.add(key)
            target.append(key)

    for sub in _GIT_CMD_RE.findall(query):
        _add(strong, f"git {sub}")
        _add(strong, f"git-{sub}")
    for cmd in _MAN_CMD_RE.findall(query):
        _add(strong, cmd)
        _add(strong, f"man:{cmd}")
    for sym in _API_SYM_RE.findall(query):
        _add(strong, sym)
        parts = sym.split(".")
        if len(parts) >= 2:
            _add(strong, ".".join(parts[-2:]))
            _add(weak, parts[0])

    ql = query.lower()
    is_man = ("manpage" in ql) or ("posix" in ql) or ("command" in ql)
    terms = _extract_query_terms(query)
    # Single-command queries like "chmod" or "xargs" should qualify as strong exact hits
    single_cmd = len(terms) == 1 and terms[0] not in _GENERIC_SINGLE_WORDS
    for tok in terms:
        if len(tok) >= 2 and (is_man or single_cmd or tok not in _GENERIC_SINGLE_WORDS):
            is_strong_tok = single_cmd or (
                is_man and tok not in ("posix", "manpage", "command", "files", "file")
            )
            _add(strong if is_strong_tok else weak, tok)
    return strong, weak


def _extract_explicit_identifiers(query: str) -> tuple[str, ...]:
    """Extract explicit API/CLI target identifiers that a verified hit MUST contain.

    Blocks fictional/trap queries (e.g. ``git flurbulate``, ``functools.quantum_cache``,
    ``POSIX manpage zzyzx_daemon``) from passing abstention via generic parent tokens.
    """
    targets: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip(".-_ ").lower()
        if len(t) >= 3 and t not in _STOPWORDS and t not in _GENERIC_SINGLE_WORDS and t not in seen:
            seen.add(t)
            targets.append(t)

    for sub in _GIT_CMD_RE.findall(query):
        _add(sub)
    for cmd in _MAN_CMD_RE.findall(query):
        _add(cmd)
    for sym in _API_SYM_RE.findall(query):
        parts = [p.lower() for p in sym.split(".") if p]
        if len(parts) >= 2:
            leaf = parts[-1]
            _add(leaf if len(leaf) >= 3 else ".".join(parts[-2:]))
    if not targets:
        for sid in _SNAKE_ID_RE.findall(query):
            _add(sid)
    return tuple(targets)


def _extract_focused_snippet(body: str, terms: Sequence[str], max_chars: int = 560) -> str:
    if len(body) <= max_chars:
        return body
    low = body.lower()
    best_pos = 0
    best_hits = -1
    for pos in range(0, max(1, len(body) - max_chars + 1), 120):
        win = low[pos : pos + max_chars]
        hits = sum(1 for t in terms if t in win)
        if hits > best_hits:
            best_hits = hits
            best_pos = pos
    if best_pos > 200:
        lead = body[:180].rsplit(" ", 1)[0]
        mid = body[best_pos : best_pos + max(80, max_chars - 190)]
        return f"{lead} ... {mid}"
    return body[:max_chars]


# ---------------------------------------------------------------------------
# Structured Results & Lazy CPU-Only `DevDocsSidecar`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DevDocHit:
    doc_id: int
    symbol_key: str
    source: str
    title: str
    signature: str
    snippet: str
    support_score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    exact_symbol_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DevDocsSearchResult:
    query: str
    status: str  # "VERIFIED_DEVDOC" | "NO_VERIFIED_DEVDOC" | "DEVDOCS_UNAVAILABLE"
    has_evidence: bool
    s_max: float
    tau_abstain: float
    hits: tuple[DevDocHit, ...]
    latency_ms: float
    mode_used: str = "fts_only"
    domains_filter: tuple[str, ...] | None = None
    message: str = ""

    def format_text(self) -> str:
        """Render concise, bounded text output for tool consumption."""
        if self.status == "DEVDOCS_UNAVAILABLE":
            return (
                f"[DEVDOCS_UNAVAILABLE] {self.message or 'Local DevDocs index is not installed.'}"
            )
        if not self.has_evidence or not self.hits:
            dom_note = f" domains={list(self.domains_filter)}" if self.domains_filter else ""
            return (
                f"[NO_VERIFIED_DEVDOC] No verified offline developer documentation matched "
                f"query={self.query!r}{dom_note} (s_max={self.s_max:.3f} < tau={self.tau_abstain:.2f})."
            )
        lines: list[str] = [
            f"[VERIFIED_DEVDOC] query={self.query!r} hits={len(self.hits)} "
            f"s_max={self.s_max:.3f} ({self.mode_used}, {self.latency_ms:.1f}ms)"
        ]
        for idx, hit in enumerate(self.hits, start=1):
            sig = f" — {hit.signature}" if hit.signature and hit.signature != hit.title else ""
            lines.append(
                f"{idx}. [{hit.source}] {hit.symbol_key}{sig} (score={hit.support_score:.3f})\n"
                f"   {hit.snippet}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "has_evidence": self.has_evidence,
            "s_max": self.s_max,
            "tau_abstain": self.tau_abstain,
            "hits": [h.to_dict() for h in self.hits],
            "latency_ms": self.latency_ms,
            "mode_used": self.mode_used,
            "domains_filter": list(self.domains_filter) if self.domains_filter else None,
            "message": self.message,
        }


class DevDocsSidecar:
    """Lazy, self-contained, zero-MLX CPU-only retriever for ``spruce_devdocs_v1`` bundles.

    Allocates ``0 MB`` (no SQLite handles, no mmaps, no BGE weights) until the first
    ``search(...)`` call. Smoothly runs exact ``symbol_lookup`` + weighted FTS5 BM25
    whenever local BGE weights are absent or ``mode="fts_only"``.
    """

    def __init__(
        self,
        bundle_dir: str | Path | None = None,
        *,
        mode: str = "hybrid",
        tau_abstain: float = 0.42,
        max_snippet_chars: int = 560,
    ) -> None:
        self._explicit_dir = Path(bundle_dir).expanduser() if bundle_dir is not None else None
        self.bundle_dir: Path | None = discover_devdocs_bundle(bundle_dir)
        self.mode = str(mode).strip().lower()
        if self.mode not in ("hybrid", "fts_only"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'hybrid' or 'fts_only'.")
        self.tau_abstain = float(tau_abstain)
        self.max_snippet_chars = max(120, int(max_snippet_chars))

        self._lock = threading.RLock()
        self._loaded: bool = False
        self._meta: dict[str, Any] = {}
        self._num_docs: int = 0
        self._dim: int = 0
        self._conn: sqlite3.Connection | None = None
        self._embedder: _Sq8BgeNumpyEmbedder | None = None
        self._vec_file: Any = None
        self._sc_file: Any = None
        self._vec_mm: mmap.mmap | None = None
        self._sc_mm: mmap.mmap | None = None
        self._vecs: np.ndarray | None = None
        self._scales: np.ndarray | None = None
        self._query_count: int = 0

    @property
    def is_available(self) -> bool:
        return is_valid_devdocs_bundle(self.bundle_dir)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def dense_enabled(self) -> bool:
        return self._embedder is not None and self._vecs is not None and self._scales is not None

    def _ensure_loaded(self) -> bool:
        with self._lock:
            if self._loaded:
                return self._conn is not None
            if not self.is_available or self.bundle_dir is None:
                return False

            meta_path = self.bundle_dir / "devdocs_meta.json"
            db_path = self.bundle_dir / "devdocs_fts.sqlite"
            self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._num_docs = int(self._meta.get("num_docs", 0))
            self._dim = int(self._meta.get("embedding_dim", 384))

            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.execute("PRAGMA cache_size=-2048;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn = conn

            if self.mode == "hybrid" and self._num_docs > 0:
                vec_path = self.bundle_dir / "devdocs_vec.bin"
                sc_path = self.bundle_dir / "devdocs_scales.bin"
                if vec_path.is_file() and sc_path.is_file():
                    model_id = str(self._meta.get("embedder", DEFAULT_BGE_MODEL_ID))
                    snap = resolve_local_bge_snapshot(model_id)
                    if snap is not None:
                        try:
                            emb = _Sq8BgeNumpyEmbedder(snap, max_length=128)
                            if emb.dim == self._dim:
                                self._embedder = emb
                                self._open_mmaps(vec_path, sc_path)
                        except Exception:  # noqa: BLE001 - graceful FTS5 fallback
                            self._embedder = None
                            self._close_mmaps()

            self._loaded = True
            return True

    def _open_mmaps(self, vec_path: Path, sc_path: Path) -> None:
        self._vec_file = vec_path.open("rb")
        self._sc_file = sc_path.open("rb")
        self._vec_mm = mmap.mmap(self._vec_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._sc_mm = mmap.mmap(self._sc_file.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mmap, "MADV_RANDOM"):
            self._vec_mm.madvise(mmap.MADV_RANDOM)
            self._sc_mm.madvise(mmap.MADV_RANDOM)
        self._vecs = np.frombuffer(self._vec_mm, dtype=np.int8).reshape(self._num_docs, self._dim)
        self._scales = np.frombuffer(self._sc_mm, dtype=np.float16).reshape(self._num_docs)

    def _reclaim_mmap_ptes(self) -> None:
        if self._vec_mm is None or self._vec_file is None or self._sc_file is None:
            return
        self._vecs = None
        self._scales = None
        for mm in (self._vec_mm, self._sc_mm):
            if mm is not None:
                mm.close()
        self._vec_mm = mmap.mmap(self._vec_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._sc_mm = mmap.mmap(self._sc_file.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mmap, "MADV_RANDOM"):
            self._vec_mm.madvise(mmap.MADV_RANDOM)
            self._sc_mm.madvise(mmap.MADV_RANDOM)
        self._vecs = np.frombuffer(self._vec_mm, dtype=np.int8).reshape(self._num_docs, self._dim)
        self._scales = np.frombuffer(self._sc_mm, dtype=np.float16).reshape(self._num_docs)

    def _close_mmaps(self) -> None:
        self._vecs = None
        self._scales = None
        for attr in ("_vec_mm", "_sc_mm", "_vec_file", "_sc_file"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)

    def _search_symbol_and_fts(
        self,
        query: str,
        terms: Sequence[str],
        *,
        limit: int = 64,
    ) -> tuple[dict[int, float], set[int], set[int]]:
        assert self._conn is not None
        strong, weak = _extract_symbol_candidates(query)
        strong_ids: set[int] = set()
        weak_ids: set[int] = set()

        for cand in strong:
            for (did,) in self._conn.execute(
                "SELECT doc_id FROM symbol_lookup WHERE norm_key = ? LIMIT 12", (cand,)
            ):
                strong_ids.add(int(did))
        for cand in weak:
            for (did,) in self._conn.execute(
                "SELECT doc_id FROM symbol_lookup WHERE norm_key = ? LIMIT 8", (cand,)
            ):
                if int(did) not in strong_ids:
                    weak_ids.add(int(did))

        fts_scores: dict[int, float] = {}
        safe_terms = [re.sub(r"[^a-z0-9_.-]+", "", t) for t in terms]
        safe_terms = [t for t in safe_terms if len(t) >= 2]
        if safe_terms:
            and_q = " AND ".join(f'"{t}"' for t in safe_terms[:5])
            try:
                rows = self._conn.execute(
                    "SELECT rowid, -bm25(docs_fts, 10.0, 5.0, 4.0, 1.0) AS s "
                    "FROM docs_fts WHERE docs_fts MATCH ? ORDER BY s DESC LIMIT ?",
                    (and_q, limit),
                ).fetchall()
                for did, sc in rows:
                    fts_scores[int(did)] = max(fts_scores.get(int(did), 0.0), float(sc))
            except sqlite3.OperationalError:
                pass
            if len(fts_scores) < 12:
                or_q = " OR ".join(f'"{t}"' for t in safe_terms[:8])
                try:
                    rows = self._conn.execute(
                        "SELECT rowid, -bm25(docs_fts, 10.0, 5.0, 4.0, 1.0) AS s "
                        "FROM docs_fts WHERE docs_fts MATCH ? ORDER BY s DESC LIMIT ?",
                        (or_q, limit),
                    ).fetchall()
                    for did, sc in rows:
                        fts_scores[int(did)] = max(fts_scores.get(int(did), 0.0), float(sc) * 0.75)
                except sqlite3.OperationalError:
                    pass

        return fts_scores, strong_ids, weak_ids

    def _search_dense(self, query: str, *, limit: int = 64) -> dict[int, float]:
        if not self.dense_enabled:
            return {}
        assert self._embedder is not None and self._vecs is not None and self._scales is not None
        q_vec = self._embedder.encode_query(query)
        sims = np.empty(self._num_docs, dtype=np.float32)
        chunk = 2048
        for start in range(0, self._num_docs, chunk):
            end = min(self._num_docs, start + chunk)
            block = self._vecs[start:end].astype(np.float32)
            sims[start:end] = (block @ q_vec) * self._scales[start:end].astype(np.float32)

        k = min(limit, self._num_docs)
        if k <= 0:
            return {}
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return {int(i): float(sims[i]) for i in top_idx}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain: str | Sequence[str] | None = None,
        tau_abstain: float | None = None,
    ) -> DevDocsSearchResult:
        """Query the local DevDocs index with optional domain filtering and calibrated abstention."""
        t0 = time.perf_counter()
        eff_tau = self.tau_abstain if tau_abstain is None else float(tau_abstain)
        dom_filter = normalize_domain_filter(domain)
        clean_query = str(query or "").strip()

        if not self._ensure_loaded() or self._conn is None:
            target_hint = str(self._explicit_dir) if self._explicit_dir is not None else "SG_DEVDOCS_DIR"
            return DevDocsSearchResult(
                query=clean_query,
                status="DEVDOCS_UNAVAILABLE",
                has_evidence=False,
                s_max=0.0,
                tau_abstain=eff_tau,
                hits=(),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                mode_used="unavailable",
                domains_filter=dom_filter,
                message=(
                    f"Offline DevDocs bundle not found at {target_hint}. "
                    "Set $SG_DEVDOCS_DIR or place a spruce_devdocs_v1 bundle in "
                    "~/.local/share/standard-gaussian/devdocs."
                ),
            )

        if not clean_query:
            return DevDocsSearchResult(
                query=clean_query,
                status="NO_VERIFIED_DEVDOC",
                has_evidence=False,
                s_max=0.0,
                tau_abstain=eff_tau,
                hits=(),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                mode_used="hybrid" if self.dense_enabled else "fts_only",
                domains_filter=dom_filter,
            )

        terms = _extract_query_terms(clean_query)
        k_lim = max(1, min(int(top_k), 20))

        with self._lock:
            fts_scores, strong_ids, weak_ids = self._search_symbol_and_fts(
                clean_query, terms, limit=max(64, k_lim * 10)
            )
            dense_scores = self._search_dense(clean_query, limit=max(64, k_lim * 10))
            mode_used = "hybrid" if self.dense_enabled else "fts_only"

            cand_ids = set(strong_ids) | set(weak_ids) | set(fts_scores) | set(dense_scores)
            if not cand_ids:
                return DevDocsSearchResult(
                    query=clean_query,
                    status="NO_VERIFIED_DEVDOC",
                    has_evidence=False,
                    s_max=0.0,
                    tau_abstain=eff_tau,
                    hits=(),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    mode_used=mode_used,
                    domains_filter=dom_filter,
                )

            fts_rank = {
                did: r + 1
                for r, did in enumerate(sorted(fts_scores, key=lambda i: -fts_scores[i]))
            }
            dense_rank = {
                did: r + 1
                for r, did in enumerate(sorted(dense_scores, key=lambda i: -dense_scores[i]))
            }

            rrf_k = 60.0
            rrf_map: dict[int, float] = {}
            for did in cand_ids:
                s = 0.0
                if did in strong_ids:
                    s += 0.08
                elif did in weak_ids:
                    s += 0.02
                if did in fts_rank:
                    s += 1.0 / (rrf_k + fts_rank[did])
                if did in dense_rank:
                    s += 1.0 / (rrf_k + dense_rank[did])
                rrf_map[did] = s

            # Keep a wide shortlist so domain filtering still retains top matching domain hits
            shortlist = sorted(cand_ids, key=lambda i: -rrf_map[i])[: max(k_lim * 10, 64)]
            placeholders = ",".join("?" for _ in shortlist)
            if dom_filter is not None:
                dom_placeholders = ",".join("?" for _ in dom_filter)
                rows = self._conn.execute(
                    f"SELECT doc_id, symbol_key, source, title, signature, body_zlib "
                    f"FROM docs WHERE doc_id IN ({placeholders}) AND source IN ({dom_placeholders})",
                    [*shortlist, *dom_filter],
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT doc_id, symbol_key, source, title, signature, body_zlib "
                    f"FROM docs WHERE doc_id IN ({placeholders})",
                    shortlist,
                ).fetchall()

            explicit_targets = _extract_explicit_identifiers(clean_query)
            scored: list[DevDocHit] = []
            for did, sym_key, source, title, signature, body_z in rows:
                body = zlib.decompress(body_z).decode("utf-8", errors="replace")
                snippet = _extract_focused_snippet(body, terms, max_chars=self.max_snippet_chars)
                full_haystack = f"{sym_key} {title} {signature} {body}".lower()
                matched_terms = sum(1 for t in terms if t in full_haystack)
                term_cov = matched_terms / float(max(1, len(terms)))
                d_sim = float(dense_scores.get(int(did), 0.0))
                b_sc = float(fts_scores.get(int(did), 0.0))
                b_norm = max(0.0, b_sc) / (max(0.0, b_sc) + 12.0) if b_sc > 0 else 0.0
                exact_sym = int(did) in strong_ids
                target_matched = (not explicit_targets) or any(
                    tgt in full_haystack for tgt in explicit_targets
                )

                if exact_sym and target_matched:
                    support = min(1.0, 0.72 + 0.18 * term_cov + 0.10 * max(0.0, d_sim))
                elif not self.dense_enabled:
                    support = min(1.0, 0.65 * term_cov + 0.35 * b_norm)
                else:
                    d_adj = max(0.0, min(1.0, (d_sim - 0.35) / 0.55)) if d_sim > 0 else 0.0
                    support = min(1.0, 0.45 * term_cov + 0.40 * d_adj + 0.15 * b_norm)
                    if int(did) in weak_ids and target_matched:
                        support = min(1.0, support + 0.10)

                if explicit_targets and not target_matched:
                    support *= 0.35

                scored.append(
                    DevDocHit(
                        doc_id=int(did),
                        symbol_key=str(sym_key),
                        source=str(source),
                        title=str(title),
                        signature=str(signature),
                        snippet=snippet,
                        support_score=round(float(support), 4),
                        dense_score=round(d_sim, 4),
                        bm25_score=round(b_sc, 4),
                        exact_symbol_match=exact_sym,
                    )
                )

            scored.sort(
                key=lambda h: -(
                    h.support_score
                    + 8.0 * float(rrf_map.get(h.doc_id, 0.0))
                    + (0.12 if h.exact_symbol_match else 0.0)
                )
            )
            s_max = float(max((h.support_score for h in scored), default=0.0))
            has_evidence = s_max >= eff_tau and bool(scored)
            final_hits = tuple(scored[:k_lim]) if has_evidence else ()

            self._query_count += 1
            if self._vec_mm is not None and self._query_count % 8 == 0:
                self._reclaim_mmap_ptes()

        return DevDocsSearchResult(
            query=clean_query,
            status="VERIFIED_DEVDOC" if has_evidence else "NO_VERIFIED_DEVDOC",
            has_evidence=has_evidence,
            s_max=round(s_max, 4),
            tau_abstain=eff_tau,
            hits=final_hits,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            mode_used=mode_used,
            domains_filter=dom_filter,
        )

    retrieve = search

    def close(self) -> None:
        with self._lock:
            self._close_mmaps()
            self._embedder = None
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._conn = None
            self._loaded = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_devdocs_tool_spec(
    bundle_dir: str | Path | None = None,
    *,
    sidecar: DevDocsSidecar | None = None,
    mode: str = "hybrid",
    tau_abstain: float = 0.42,
) -> ToolSpec:
    """Build the Tier-0 ``search_devdocs`` ``ToolSpec`` (`read_only=True`, `source="tier0_devdocs"`)."""
    from sg_infer.harness.tools import ToolSpec

    retriever = (
        sidecar
        if sidecar is not None
        else DevDocsSidecar(bundle_dir=bundle_dir, mode=mode, tau_abstain=tau_abstain)
    )

    def _handle_search_devdocs(args: dict[str, Any]) -> str:
        query = str(args["query"])
        domain = args.get("domain")
        top_k = int(args.get("top_k", 5) or 5)
        result = retriever.search(query, top_k=top_k, domain=domain)
        return result.format_text()

    return ToolSpec(
        name="search_devdocs",
        description=(
            "Search offline developer documentation (Python stdlib, POSIX manpages, Git commands, "
            "PyPI packages) via CPU-only SQLite FTS5 + dense retrieval. Returns [NO_VERIFIED_DEVDOC] "
            "when no verified documentation matches."
        ),
        parameters={
            "type": "object",
            "properties": {
                "domain": {
                    "type": "string",
                    "enum": [
                        "all",
                        "python",
                        "stdlib",
                        "posix",
                        "posix_man",
                        "git",
                        "git_doc",
                        "pypi",
                        "installed_pkg",
                    ],
                    "description": "Optional documentation domain filter (default 'all').",
                },
                "query": {
                    "type": "string",
                    "description": "API symbol, CLI command, or developer documentation query.",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Maximum number of verified hits to return (default 5).",
                },
            },
            "required": ["query"],
        },
        handler=_handle_search_devdocs,
        read_only=True,
        source="tier0_devdocs",
    )


__all__ = [
    "DEFAULT_BGE_MODEL_ID",
    "DEFAULT_USER_DEVDOCS_DIR",
    "DEVDOCS_SCHEMA_VERSION",
    "DOMAIN_ALIASES",
    "DevDocHit",
    "DevDocsSearchResult",
    "DevDocsSidecar",
    "build_devdocs_tool_spec",
    "discover_devdocs_bundle",
    "is_valid_devdocs_bundle",
    "normalize_domain_filter",
    "normalize_symbol_key",
    "resolve_local_bge_snapshot",
]
