"""Persistent Spruce CLI session store with atomic saves, workspace diff, and multi-step undo."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_sessions_dir() -> Path:
    """Return the default session directory (`~/.cache/spruce/sessions`)."""
    return Path.home() / ".cache" / "spruce" / "sessions"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_session_id(session_id: str) -> str:
    cleaned = session_id.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
    ):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return cleaned


def _resolve_workspace_target(workspace: Path | str, target_path: Path | str) -> tuple[Path, str]:
    """Resolve `target_path` inside `workspace`, returning `(abs_path, rel_posix_path)`."""
    ws_root = Path(workspace).expanduser().resolve()
    raw = Path(target_path).expanduser()
    abs_path = raw.resolve() if raw.is_absolute() else (ws_root / raw).resolve()
    try:
        rel_posix = abs_path.relative_to(ws_root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"Target path {target_path!r} escapes workspace {str(ws_root)!r}"
        ) from exc
    return abs_path, rel_posix


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                parts.append(str(item["text"]))
        return " ".join(parts)
    return str(content) if content is not None else ""


def _is_git_repo(workspace: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _git_diff_head(workspace: Path) -> str:
    """Run `git diff HEAD` (falling back to `git diff` if HEAD is unborn)."""
    try:
        proc = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
        # Unborn HEAD (freshly initialized git repo with no commits yet)
        proc_idx = subprocess.run(
            ["git", "diff"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc_idx.returncode == 0:
            return proc_idx.stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return ""


@dataclass
class EditSnapshot:
    """Exact pre/post-edit snapshot of a single workspace file mutation."""

    path: str
    existed_before: bool
    content_before: str | None
    sha256_before: str
    sha256_after: str = ""
    timestamp: float = field(default_factory=time.time)
    tool_name: str = "edit_hunk"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "existed_before": bool(self.existed_before),
            "content_before": self.content_before,
            "sha256_before": self.sha256_before,
            "sha256_after": self.sha256_after,
            "timestamp": float(self.timestamp),
            "tool_name": self.tool_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EditSnapshot:
        return cls(
            path=str(data["path"]),
            existed_before=bool(data["existed_before"]),
            content_before=(
                None if data.get("content_before") is None else str(data["content_before"])
            ),
            sha256_before=str(data.get("sha256_before", "")),
            sha256_after=str(data.get("sha256_after", "")),
            timestamp=float(data.get("timestamp", 0.0)),
            tool_name=str(data.get("tool_name", "edit_hunk")),
        )


@dataclass
class SessionRecord:
    """Serializable chat session record with conversation messages and undo edit stack."""

    session_id: str
    created_at: float
    updated_at: float
    workspace: str
    model_name: str
    think_mode: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    edit_stack: list[EditSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "session_id": self.session_id,
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
            "workspace": self.workspace,
            "model_name": self.model_name,
            "think_mode": self.think_mode,
            "messages": list(self.messages),
            "edit_stack": [snap.to_dict() for snap in self.edit_stack],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionRecord:
        raw_stack = data.get("edit_stack") or []
        return cls(
            session_id=str(data["session_id"]),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            workspace=str(data.get("workspace", "")),
            model_name=str(data.get("model_name", "Maple")),
            think_mode=str(data.get("think_mode", "compact")),
            messages=list(data.get("messages") or []),
            edit_stack=[EditSnapshot.from_dict(item) for item in raw_stack],
        )


class SessionStore:
    """Atomic JSON session persistence, workspace diff synthesis, and edit-stack undo."""

    def __init__(self, sessions_dir: Path | str | None = None) -> None:
        self.sessions_dir = (
            Path(sessions_dir).expanduser()
            if sessions_dir is not None
            else default_sessions_dir()
        )

    def new_session(
        self,
        workspace: Path | str,
        *,
        model_name: str = "Maple",
        think_mode: str = "compact",
    ) -> SessionRecord:
        """Create a fresh `SessionRecord` with a unique, prefix-friendly session ID."""
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
        session_id = f"{uuid.uuid4().hex[:8]}-{stamp}"
        ws_str = str(Path(workspace).expanduser().resolve())
        return SessionRecord(
            session_id=session_id,
            created_at=now,
            updated_at=now,
            workspace=ws_str,
            model_name=model_name,
            think_mode=think_mode,
            messages=[],
            edit_stack=[],
        )

    def save(self, record: SessionRecord, *, touch: bool = True) -> Path:
        """Atomically persist `record` to `<sessions_dir>/<session_id>.json`."""
        sid = _validate_session_id(record.session_id)
        if touch:
            record.updated_at = max(time.time(), record.updated_at)
        target = self.sessions_dir / f"{sid}.json"
        payload = json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n"
        _atomic_write_text(target, payload)
        return target

    def _iter_session_files(self) -> list[Path]:
        if not self.sessions_dir.is_dir():
            return []
        return sorted(
            p
            for p in self.sessions_dir.iterdir()
            if p.is_file() and p.suffix == ".json" and not p.name.startswith(".")
        )

    def _read_record(self, path: Path) -> SessionRecord:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SessionRecord.from_dict(data)

    def load(self, session_id_or_last: str = "last") -> SessionRecord:
        """Load a session by exact ID, unique prefix, or `'last'` (most-recently-updated)."""
        key = (session_id_or_last or "last").strip()
        files = self._iter_session_files()
        if not files:
            raise FileNotFoundError(f"No saved sessions in {self.sessions_dir}")

        if key.lower() == "last":
            records: list[tuple[float, float, SessionRecord]] = []
            for p in files:
                try:
                    rec = self._read_record(p)
                    records.append((rec.updated_at, p.stat().st_mtime, rec))
                except (OSError, ValueError, KeyError):
                    continue
            if not records:
                raise FileNotFoundError(f"No valid saved sessions in {self.sessions_dir}")
            records.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return records[0][2]

        # Reject path traversal before matching
        _validate_session_id(key)

        exact_path = self.sessions_dir / f"{key}.json"
        if exact_path.is_file():
            return self._read_record(exact_path)

        # Prefix match on session_id / filename stem
        matches: list[Path] = [p for p in files if p.stem.startswith(key)]
        if len(matches) == 1:
            return self._read_record(matches[0])
        if len(matches) > 1:
            candidates = ", ".join(p.stem for p in matches[:5])
            raise ValueError(f"Ambiguous session prefix {key!r}; matches: {candidates}")
        raise FileNotFoundError(f"Session not found: {key!r}")

    def list_sessions(self, limit: int = 15) -> list[dict[str, Any]]:
        """Return summaries of saved sessions sorted newest-first."""
        items: list[dict[str, Any]] = []
        for p in self._iter_session_files():
            try:
                rec = self._read_record(p)
            except (OSError, ValueError, KeyError):
                continue

            turn_count = sum(1 for m in rec.messages if m.get("role") == "user")
            preview = ""
            for m in rec.messages:
                if m.get("role") == "user":
                    raw_txt = _extract_message_text(m.get("content"))
                    cleaned = " ".join(raw_txt.splitlines()).strip()
                    if len(cleaned) > 80:
                        cleaned = cleaned[:77] + "…"
                    preview = cleaned
                    break

            items.append(
                {
                    "id": rec.session_id,
                    "updated_at": rec.updated_at,
                    "workspace": rec.workspace,
                    "turn_count": turn_count,
                    "preview": preview,
                }
            )

        items.sort(key=lambda row: float(row["updated_at"]), reverse=True)
        return items[: max(0, int(limit))]

    def record_pre_edit(
        self,
        record: SessionRecord,
        workspace: Path | str,
        target_path: Path | str,
        *,
        tool_name: str = "edit_hunk",
    ) -> EditSnapshot:
        """Capture exact pre-edit file state and push an `EditSnapshot` onto `record.edit_stack`."""
        abs_path, rel_posix = _resolve_workspace_target(workspace, target_path)
        if abs_path.is_file():
            raw_bytes = abs_path.read_bytes()
            existed_before = True
            content_before: str | None = raw_bytes.decode("utf-8", errors="replace")
            sha256_before = _sha256_bytes(raw_bytes)
        else:
            existed_before = False
            content_before = None
            sha256_before = ""

        snapshot = EditSnapshot(
            path=rel_posix,
            existed_before=existed_before,
            content_before=content_before,
            sha256_before=sha256_before,
            sha256_after="",
            timestamp=time.time(),
            tool_name=tool_name,
        )
        record.edit_stack.append(snapshot)
        record.updated_at = time.time()
        return snapshot

    def finalize_edit(
        self,
        record: SessionRecord,
        snapshot: EditSnapshot,
        target_path: Path | str,
    ) -> EditSnapshot:
        """Finalize `snapshot` after the edit lands by recording `sha256_after`."""
        raw_target = Path(target_path).expanduser()
        if raw_target.is_absolute():
            abs_path = raw_target.resolve()
        elif record.workspace:
            abs_path, _ = _resolve_workspace_target(record.workspace, raw_target)
        else:
            abs_path = raw_target.resolve()

        if abs_path.is_file():
            snapshot.sha256_after = _sha256_bytes(abs_path.read_bytes())
        else:
            snapshot.sha256_after = ""
        snapshot.timestamp = time.time()

        if not any(existing is snapshot for existing in record.edit_stack):
            record.edit_stack.append(snapshot)
        record.updated_at = time.time()
        return snapshot

    def _synthesize_diff_from_stack(
        self,
        record: SessionRecord,
        workspace: Path,
        *,
        skip_paths: set[str] | None = None,
    ) -> str:
        """Synthesize a clean unified diff from earliest baseline snapshots vs current files."""
        earliest_by_path: dict[str, EditSnapshot] = {}
        for snap in record.edit_stack:
            if snap.path not in earliest_by_path:
                earliest_by_path[snap.path] = snap

        chunks: list[str] = []
        skip = skip_paths or set()
        for rel_path, base in earliest_by_path.items():
            if rel_path in skip:
                continue
            try:
                abs_path, _ = _resolve_workspace_target(workspace, rel_path)
            except ValueError:
                continue

            exists_now = abs_path.is_file()
            current_text = (
                abs_path.read_text(encoding="utf-8", errors="replace") if exists_now else None
            )

            if not base.existed_before and not exists_now:
                continue
            if base.existed_before and exists_now and (base.content_before or "") == current_text:
                continue

            before_lines = (base.content_before or "").splitlines() if base.existed_before else []
            after_lines = (current_text or "").splitlines() if exists_now else []
            fromfile = f"a/{rel_path}" if base.existed_before else "/dev/null"
            tofile = f"b/{rel_path}" if exists_now else "/dev/null"

            diff_lines = list(
                difflib.unified_diff(
                    before_lines,
                    after_lines,
                    fromfile=fromfile,
                    tofile=tofile,
                    lineterm="",
                )
            )
            if diff_lines:
                chunks.append("\n".join(diff_lines))
        return "\n".join(chunks)

    def get_workspace_diff(self, record: SessionRecord, workspace: Path | str) -> str:
        """Return `git diff HEAD` when inside a git repo with tracked diffs, else synthesize from `edit_stack`."""
        ws_root = Path(workspace).expanduser().resolve()
        if _is_git_repo(ws_root):
            git_out = _git_diff_head(ws_root)
            if git_out.strip():
                # Also include newly-created untracked session files not shown by `git diff HEAD`
                covered: set[str] = set()
                for line in git_out.splitlines():
                    if line.startswith("+++ b/"):
                        covered.add(line[6:].strip())
                    elif line.startswith("--- a/"):
                        covered.add(line[6:].strip())
                extra = self._synthesize_diff_from_stack(record, ws_root, skip_paths=covered)
                if extra.strip():
                    return git_out.rstrip("\n") + "\n" + extra + "\n"
                return git_out
        return self._synthesize_diff_from_stack(record, ws_root)

    def undo_last_edit(
        self,
        record: SessionRecord,
        workspace: Path | str,
        *,
        git_checkout_fallback: bool = False,
    ) -> dict[str, Any]:
        """Pop the most recent `EditSnapshot` and restore `content_before` atomically or unlink new file."""
        ws_root = Path(workspace).expanduser().resolve()
        if not record.edit_stack:
            if git_checkout_fallback and _is_git_repo(ws_root):
                proc = subprocess.run(
                    ["git", "checkout", "--", "."],
                    cwd=str(ws_root),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0:
                    return {
                        "ok": True,
                        "action": "git_checkout",
                        "path": str(ws_root),
                        "message": "Reverted tracked workspace changes via git checkout.",
                    }
                return {
                    "ok": False,
                    "action": "error",
                    "path": str(ws_root),
                    "message": proc.stderr.strip() or "git checkout failed",
                }
            return {
                "ok": False,
                "action": "noop",
                "path": "",
                "message": "Nothing to undo in this session",
            }

        snap = record.edit_stack.pop()
        abs_path, rel_posix = _resolve_workspace_target(ws_root, snap.path)

        if snap.existed_before:
            _atomic_write_text(abs_path, snap.content_before or "")
            record.updated_at = time.time()
            return {
                "ok": True,
                "action": "restored",
                "path": rel_posix,
                "abs_path": str(abs_path),
                "tool_name": snap.tool_name,
                "remaining_edits": len(record.edit_stack),
                "message": f"Restored {rel_posix}",
            }

        if abs_path.exists() or abs_path.is_symlink():
            abs_path.unlink()
        record.updated_at = time.time()
        return {
            "ok": True,
            "action": "deleted",
            "path": rel_posix,
            "abs_path": str(abs_path),
            "tool_name": snap.tool_name,
            "remaining_edits": len(record.edit_stack),
            "message": f"Removed newly-created {rel_posix}",
        }
