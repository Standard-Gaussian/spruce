"""macOS `F_NOCACHE` Direct-I/O NVMe Cold Session / Prefix Persistence (`0 B` permanent host RAM).

Persists warmed `NativeMetalEngine` (`NativeKVSnapshot`) and MLX `RadixPrefixCache` KV states to
NVMe SSD using Darwin `fcntl(fd, F_NOCACHE, 1)` (bypassing macOS Unified Buffer Cache so cold
sessions consume `0 B` of permanent host RAM!) with atomic `tmp -> fsync -> os.replace`, SHA-256
payload verification, model/KV-mode/LoRA-slot compatibility checks, and LRU disk-quota eviction.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

_MAGIC = b"SGKV0001"
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

_MX_DTYPE_TO_SPEC: dict[Any, tuple[str, np.dtype]] = {
    mx.float16: ("f16", np.dtype("<f2")),
    mx.bfloat16: ("bf16", np.dtype("<u2")),
    mx.float32: ("f32", np.dtype("<f4")),
    mx.uint32: ("u32", np.dtype("<u4")),
    mx.int32: ("i32", np.dtype("<i4")),
    mx.uint16: ("u16", np.dtype("<u2")),
    mx.int16: ("i16", np.dtype("<i2")),
    mx.uint8: ("u8", np.dtype("u1")),
    mx.int8: ("i8", np.dtype("i1")),
    mx.bool_: ("b1", np.dtype("?")),
}
_SPEC_TO_MX_DTYPE: dict[str, tuple[Any, np.dtype]] = {
    tag: (mx_dt, np_dt) for mx_dt, (tag, np_dt) in _MX_DTYPE_TO_SPEC.items()
}


class SessionError(RuntimeError):
    """Base error for NVMe cold session persistence."""


class SessionCompatibilityError(SessionError):
    """Raised when a saved session does not match the active model, kv_mode, or LoRA slot."""


class SessionCorruptedError(SessionError):
    """Raised when magic, framing, length, or SHA-256 verification fails."""


@dataclass(frozen=True)
class SessionMetadata:
    session_id: str
    backend: str
    model_id: str
    kv_mode: str
    adapter_slot: int
    n_tokens: int
    token_ids: tuple[int, ...]
    payload_bytes: int
    payload_sha256: str
    created_at: float
    last_accessed_at: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionRestoreResult:
    session_id: str
    token_ids: tuple[int, ...]
    n_tokens: int
    payload_bytes: int
    load_ms: float
    throughput_mb_s: float
    metadata: SessionMetadata


@dataclass(frozen=True)
class NVMeStoreStats:
    root_dir: str
    session_count: int
    total_disk_bytes: int
    max_disk_bytes: int
    saves: int
    loads: int
    misses: int
    evictions: int
    bytes_written: int
    bytes_read: int


def _enable_nocache(fd: int) -> bool:
    """Bypass OS page cache via Darwin `F_NOCACHE` (or Linux `posix_fadvise` fallback)."""
    try:
        fcntl.fcntl(fd, _F_NOCACHE, 1)
        return True
    except OSError:
        pass
    adv = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if adv is not None and dontneed is not None:
        try:
            adv(fd, 0, 0, dontneed)
            return True
        except OSError:
            pass
    return False


def _validate_session_id(session_id: str) -> str:
    sid = str(session_id).strip()
    if not sid or sid in (".", "..") or not _SAFE_ID_RE.match(sid):
        raise ValueError(f"Invalid session_id {session_id!r}: must match [A-Za-z0-9._-]{{1,128}}")
    return sid


def _write_all_fd(fd: int, data: memoryview | bytes | bytearray) -> None:
    mv = memoryview(data)
    total = len(mv)
    off = 0
    while off < total:
        n = os.write(fd, mv[off:])
        if n <= 0:
            raise OSError("Short write to NVMe session file")
        off += n


def _read_exact_fd(fd: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    off = 0
    while off < nbytes:
        chunk = os.read(fd, nbytes - off)
        if not chunk:
            raise SessionCorruptedError(f"Unexpected EOF after {off}/{nbytes} bytes")
        end = off + len(chunk)
        mv[off:end] = chunk
        off = end
    return buf


def _serialize_mlx_tree(tree: Any) -> tuple[dict[str, Any], bytearray]:
    """Zero-pickle binary serialization of nested MLX/NumPy KV cache state trees."""
    blob = bytearray()

    def _encode(node: Any) -> Any:
        if node is None or isinstance(node, (bool, int, float, str)):
            return {"__t__": "lit", "v": node}
        if isinstance(node, list):
            return {"__t__": "list", "v": [_encode(x) for x in node]}
        if isinstance(node, tuple):
            return {"__t__": "tuple", "v": [_encode(x) for x in node]}
        if isinstance(node, dict):
            return {"__t__": "dict", "v": {str(k): _encode(v) for k, v in node.items()}}
        if isinstance(node, mx.array):
            mx.eval(node)
            spec = _MX_DTYPE_TO_SPEC.get(node.dtype)
            if spec is None:
                raise TypeError(f"Unsupported mx.array dtype for NVMe persistence: {node.dtype}")
            tag, np_dt = spec
            if node.dtype == mx.bfloat16:
                arr_np = np.ascontiguousarray(np.asarray(node.view(mx.uint16)), dtype=np_dt)
            else:
                arr_np = np.ascontiguousarray(np.asarray(node), dtype=np_dt)
            off = len(blob)
            raw = arr_np.tobytes()
            blob.extend(raw)
            return {
                "__t__": "mx",
                "dt": tag,
                "sh": [int(d) for d in node.shape],
                "off": off,
                "n": len(raw),
            }
        if isinstance(node, np.ndarray):
            arr_np = np.ascontiguousarray(node)
            off = len(blob)
            raw = arr_np.tobytes()
            blob.extend(raw)
            return {
                "__t__": "np",
                "dt": arr_np.dtype.str,
                "sh": [int(d) for d in arr_np.shape],
                "off": off,
                "n": len(raw),
            }
        raise TypeError(f"Unsupported cache tree leaf type: {type(node).__name__}")

    return _encode(tree), blob


def _deserialize_mlx_tree(manifest: Any, blob: memoryview) -> Any:
    def _decode(node: Any) -> Any:
        t = node["__t__"]
        if t == "lit":
            return node["v"]
        if t == "list":
            return [_decode(x) for x in node["v"]]
        if t == "tuple":
            return tuple(_decode(x) for x in node["v"])
        if t == "dict":
            return {k: _decode(v) for k, v in node["v"].items()}
        if t == "mx":
            mx_dt, np_dt = _SPEC_TO_MX_DTYPE[node["dt"]]
            off, n = int(node["off"]), int(node["n"])
            if off < 0 or n < 0 or off + n > len(blob):
                raise SessionCorruptedError("MLX array slice out of bounds")
            arr_np = np.frombuffer(blob[off : off + n], dtype=np_dt).reshape(tuple(node["sh"]))
            arr_mx = mx.array(arr_np.copy())
            return arr_mx.view(mx.bfloat16) if mx_dt == mx.bfloat16 else arr_mx.astype(mx_dt)
        if t == "np":
            off, n = int(node["off"]), int(node["n"])
            if off < 0 or n < 0 or off + n > len(blob):
                raise SessionCorruptedError("NumPy array slice out of bounds")
            return np.frombuffer(blob[off : off + n], dtype=np.dtype(node["dt"])).reshape(
                tuple(node["sh"])
            ).copy()
        raise SessionCorruptedError(f"Unknown cache manifest node tag: {t!r}")

    return _decode(manifest)


class NVMeSessionStore:
    """Zero-host-RAM `F_NOCACHE` NVMe cold prefix/session store for `NativeMetalEngine` & MLX."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_disk_bytes: int = 4 * 1024**3,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_disk_bytes = max(0, int(max_disk_bytes))
        self._saves = 0
        self._loads = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_written = 0
        self._bytes_read = 0

    def _path_for(self, session_id: str) -> Path:
        sid = _validate_session_id(session_id)
        return self.root_dir / f"{sid}.sgkv"

    def _write_record(
        self,
        session_id: str,
        *,
        backend: str,
        model_id: str,
        kv_mode: str,
        adapter_slot: int,
        token_ids: Sequence[int],
        payload: memoryview | bytes | bytearray,
        extra: dict[str, Any] | None = None,
    ) -> SessionMetadata:
        sid = _validate_session_id(session_id)
        final_path = self._path_for(sid)
        tmp_path = self.root_dir / f".{sid}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        now = time.time()
        toks = tuple(int(t) for t in token_ids)
        mv = memoryview(payload)
        sha = hashlib.sha256(mv).hexdigest()
        header = {
            "session_id": sid,
            "backend": str(backend),
            "model_id": str(model_id),
            "kv_mode": str(kv_mode),
            "adapter_slot": int(adapter_slot),
            "n_tokens": len(toks),
            "token_ids": list(toks),
            "payload_bytes": len(mv),
            "payload_sha256": sha,
            "created_at": now,
            "last_accessed_at": now,
            "extra": dict(extra or {}),
        }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        prefix = _MAGIC + struct.pack("<I", len(hdr_bytes))

        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _enable_nocache(fd)
            _write_all_fd(fd, prefix)
            _write_all_fd(fd, hdr_bytes)
            if len(mv) > 0:
                _write_all_fd(fd, mv)
            os.fsync(fd)
        except Exception:
            os.close(fd)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_path, final_path)

        self._saves += 1
        self._bytes_written += len(prefix) + len(hdr_bytes) + len(mv)
        self._enforce_quota(protect={final_path})
        return self._meta_from_dict(header)

    @staticmethod
    def _meta_from_dict(d: dict[str, Any]) -> SessionMetadata:
        return SessionMetadata(
            session_id=str(d["session_id"]),
            backend=str(d["backend"]),
            model_id=str(d["model_id"]),
            kv_mode=str(d["kv_mode"]),
            adapter_slot=int(d["adapter_slot"]),
            n_tokens=int(d["n_tokens"]),
            token_ids=tuple(int(t) for t in d.get("token_ids", ())),
            payload_bytes=int(d["payload_bytes"]),
            payload_sha256=str(d["payload_sha256"]),
            created_at=float(d["created_at"]),
            last_accessed_at=float(d.get("last_accessed_at", d["created_at"])),
            extra=dict(d.get("extra") or {}),
        )

    def _read_record(
        self,
        session_id: str,
        *,
        load_payload: bool = True,
        verify_checksum: bool = True,
    ) -> tuple[SessionMetadata, bytearray | None]:
        path = self._path_for(session_id)
        if not path.exists():
            self._misses += 1
            raise FileNotFoundError(f"NVMe session {session_id!r} not found at {path}")
        fd = os.open(str(path), os.O_RDONLY)
        try:
            _enable_nocache(fd)
            lead = _read_exact_fd(fd, len(_MAGIC) + 4)
            if bytes(lead[: len(_MAGIC)]) != _MAGIC:
                raise SessionCorruptedError(f"Invalid magic header in {path.name}")
            (hdr_len,) = struct.unpack("<I", lead[len(_MAGIC) :])
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                raise SessionCorruptedError(f"Unreasonable header length {hdr_len} in {path.name}")
            hdr_raw = _read_exact_fd(fd, hdr_len)
            try:
                hdr = json.loads(hdr_raw.decode("utf-8"))
            except Exception as exc:
                raise SessionCorruptedError(f"Corrupt JSON header in {path.name}: {exc}") from exc
            meta = self._meta_from_dict(hdr)
            payload: bytearray | None = None
            if load_payload:
                payload = _read_exact_fd(fd, meta.payload_bytes)
                self._bytes_read += len(lead) + hdr_len + meta.payload_bytes
                if verify_checksum:
                    got = hashlib.sha256(payload).hexdigest()
                    if got != meta.payload_sha256:
                        raise SessionCorruptedError(
                            f"SHA-256 mismatch for {session_id!r}: expected {meta.payload_sha256}, got {got}"
                        )
        finally:
            os.close(fd)
        if load_payload:
            try:
                os.utime(path, None)
            except OSError:
                pass
            self._loads += 1
        return meta, payload

    def _enforce_quota(self, *, protect: set[Path] | None = None) -> None:
        if self.max_disk_bytes <= 0:
            return
        protected = protect or set()
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for p in self.root_dir.glob("*.sgkv"):
            try:
                st = p.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, p))
        if total <= self.max_disk_bytes:
            return
        entries.sort(key=lambda x: x[0])  # oldest accessed first
        for _, sz, p in entries:
            if total <= self.max_disk_bytes:
                break
            if p in protected:
                continue
            try:
                p.unlink()
                total -= sz
                self._evictions += 1
            except OSError:
                pass

    def save_native_session(
        self,
        session_id: str,
        engine: Any,
        token_ids: Sequence[int] | None = None,
        *,
        model_id: str,
        extra: dict[str, Any] | None = None,
    ) -> SessionMetadata:
        """Snapshot active `NativeMetalEngine` KV/DeltaNet state straight to NVMe (`F_NOCACHE`)."""
        n_tok = int(engine.kv_len) if token_ids is None else len(token_ids)
        snap = engine.snapshot_kv(n_tok)
        toks = tuple(int(t) for t in (snap.token_ids if token_ids is None else token_ids))
        kv_arr = np.ascontiguousarray(snap.kv_bytes, dtype=np.uint8)
        return self._write_record(
            session_id,
            backend="native_metal",
            model_id=model_id,
            kv_mode=str(getattr(engine, "kv_mode", "fp16")),
            adapter_slot=int(snap.adapter_slot),
            token_ids=toks,
            payload=memoryview(kv_arr).cast("B"),
            extra=extra,
        )

    def load_native_session(
        self,
        session_id: str,
        engine: Any,
        *,
        model_id: str,
        verify_checksum: bool = True,
    ) -> SessionRestoreResult:
        """Cold-restore a `NativeMetalEngine` session from NVMe (`F_NOCACHE`, `0 B` permanent host RAM)."""
        from sg_infer.engine.native_metal import NativeKVSnapshot

        t0 = time.perf_counter()
        meta, payload = self._read_record(session_id, load_payload=True, verify_checksum=verify_checksum)
        assert payload is not None
        if meta.backend != "native_metal":
            raise SessionCompatibilityError(f"Expected backend 'native_metal', got {meta.backend!r}")
        eng_kv = str(getattr(engine, "kv_mode", "fp16"))
        eng_slot = int(getattr(engine, "active_lora_slot", 0))
        if meta.model_id != str(model_id) or meta.kv_mode != eng_kv or meta.adapter_slot != eng_slot:
            raise SessionCompatibilityError(
                f"Session {session_id!r} incompatible: saved=(model={meta.model_id!r}, "
                f"kv={meta.kv_mode!r}, slot={meta.adapter_slot}) vs active="
                f"(model={model_id!r}, kv={eng_kv!r}, slot={eng_slot})"
            )
        kv_np = np.frombuffer(payload, dtype=np.uint8)
        snap = NativeKVSnapshot(
            token_ids=meta.token_ids,
            kv_bytes=kv_np,
            adapter_slot=meta.adapter_slot,
        )
        engine.restore_kv(snap)
        dt_ms = (time.perf_counter() - t0) * 1e3
        mb_s = ((meta.payload_bytes / (1024 * 1024)) / (dt_ms / 1e3)) if dt_ms > 0 else 0.0
        return SessionRestoreResult(
            session_id=meta.session_id,
            token_ids=meta.token_ids,
            n_tokens=meta.n_tokens,
            payload_bytes=meta.payload_bytes,
            load_ms=dt_ms,
            throughput_mb_s=mb_s,
            metadata=meta,
        )

    def save_mlx_session(
        self,
        session_id: str,
        cache_state: Any,
        token_ids: Sequence[int],
        *,
        model_id: str,
        kv_mode: str = "fp16",
        adapter_slot: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> SessionMetadata:
        """Persist nested MLX KV cache state trees to NVMe (`F_NOCACHE`, zero pickle)."""
        manifest, blob = _serialize_mlx_tree(cache_state)
        merged_extra = dict(extra or {})
        merged_extra["mlx_manifest"] = manifest
        return self._write_record(
            session_id,
            backend="mlx_cache",
            model_id=model_id,
            kv_mode=kv_mode,
            adapter_slot=adapter_slot,
            token_ids=token_ids,
            payload=blob,
            extra=merged_extra,
        )

    def load_mlx_session(
        self,
        session_id: str,
        *,
        model_id: str,
        kv_mode: str = "fp16",
        adapter_slot: int = 0,
        verify_checksum: bool = True,
    ) -> tuple[Any, SessionRestoreResult]:
        """Cold-restore nested MLX KV cache state trees from NVMe (`F_NOCACHE`)."""
        t0 = time.perf_counter()
        meta, payload = self._read_record(session_id, load_payload=True, verify_checksum=verify_checksum)
        assert payload is not None
        if meta.backend != "mlx_cache":
            raise SessionCompatibilityError(f"Expected backend 'mlx_cache', got {meta.backend!r}")
        if (
            meta.model_id != str(model_id)
            or meta.kv_mode != str(kv_mode)
            or meta.adapter_slot != int(adapter_slot)
        ):
            raise SessionCompatibilityError(
                f"Session {session_id!r} incompatible: saved=({meta.model_id!r}, {meta.kv_mode!r}, "
                f"slot={meta.adapter_slot}) vs requested=({model_id!r}, {kv_mode!r}, slot={adapter_slot})"
            )
        manifest = meta.extra.get("mlx_manifest")
        if manifest is None:
            raise SessionCorruptedError(f"Session {session_id!r} missing mlx_manifest")
        tree = _deserialize_mlx_tree(manifest, memoryview(payload))
        dt_ms = (time.perf_counter() - t0) * 1e3
        mb_s = ((meta.payload_bytes / (1024 * 1024)) / (dt_ms / 1e3)) if dt_ms > 0 else 0.0
        return tree, SessionRestoreResult(
            session_id=meta.session_id,
            token_ids=meta.token_ids,
            n_tokens=meta.n_tokens,
            payload_bytes=meta.payload_bytes,
            load_ms=dt_ms,
            throughput_mb_s=mb_s,
            metadata=meta,
        )

    def get_metadata(self, session_id: str) -> SessionMetadata:
        meta, _ = self._read_record(session_id, load_payload=False, verify_checksum=False)
        return meta

    def list_sessions(self) -> list[SessionMetadata]:
        out: list[SessionMetadata] = []
        for p in sorted(self.root_dir.glob("*.sgkv")):
            try:
                out.append(self.get_metadata(p.stem))
            except SessionError:
                continue
        return out

    def delete_session(self, session_id: str) -> bool:
        path = self._path_for(session_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def clear(self) -> int:
        n = 0
        for p in self.root_dir.glob("*.sgkv"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
        return n

    def stats(self) -> NVMeStoreStats:
        files = list(self.root_dir.glob("*.sgkv"))
        total_bytes = sum(p.stat().st_size for p in files if p.exists())
        return NVMeStoreStats(
            root_dir=str(self.root_dir),
            session_count=len(files),
            total_disk_bytes=total_bytes,
            max_disk_bytes=self.max_disk_bytes,
            saves=self._saves,
            loads=self._loads,
            misses=self._misses,
            evictions=self._evictions,
            bytes_written=self._bytes_written,
            bytes_read=self._bytes_read,
        )
