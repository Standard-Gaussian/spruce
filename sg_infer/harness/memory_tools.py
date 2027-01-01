"""Zero-MLX, zero-shell Tier-0 long-term memory and lossless trace unfolding tools.

Provides a pure-Python tool specification factory (``build_memory_tool_specs``) exposing
four focused memory & trace tools for Spruce / Maple:
  * ``search_memory`` (``read_only=True``): Federated recall across project-workspace and
    global-user memory (``recall_federated_raw`` -> ``recall_federated`` -> ``recall``)
    with explicit scope and provenance metadata and calibrated empty-hit abstention.
  * ``remember_fact`` (``read_only=False``): Persist an explicit user statement through
    ``mem.write_fact(...)`` with ``EvidenceSource.EXPLICIT_USER_STATEMENT`` and
    ``evidence_ref="tool:remember_fact"``, strictly honoring ``EviMem`` write gating.
  * ``forget_memory`` (``read_only=False``): Atomic zero-leak deletion across global &
    project L0/L1/L2 stores via ``mem.forget_entity(...)``, silently refreshing
    ``USER_PROFILE.md`` when configured.
  * ``unfold_trace`` (``read_only=True``): Losslessly inspect archived ``trace://...``
    logs from ``TraceLogStore`` and ``fold://...`` branches from ``ReFold`` /
    ``CodingReFoldSession`` with optional ``line_query`` filtering and token bounding.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sg_infer.harness.tools import ToolSpec

_DEFAULT_TOP_K: int = 6
_MIN_TOP_K: int = 1
_MAX_TOP_K: int = 20

_DEFAULT_UNFOLD_MAX_TOKENS: int = 1024
_MIN_UNFOLD_MAX_TOKENS: int = 16
_MAX_UNFOLD_MAX_TOKENS: int = 8192

_EMPTY_MEMORY_NOTE: str = (
    "no matching memory found; do not guess — ask the user or verify from live files/tools."
)


def _resolve_provider(provider_or_getter: Any) -> Any:
    """Normalize either a direct object or a zero-argument getter callable."""
    return provider_or_getter() if callable(provider_or_getter) else provider_or_getter


def _estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimator matching ``code_tools.estimate_tokens``."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _explicit_user_evidence_source() -> Any:
    """Lazily resolve ``EvidenceSource.EXPLICIT_USER_STATEMENT`` without top-level MLX imports."""
    try:
        from sg_infer.harness.memory_skills import EvidenceSource

        return EvidenceSource.EXPLICIT_USER_STATEMENT
    except Exception:  # pragma: no cover - isolated pure-stdlib fallback
        return "explicit_user_statement"


def _normalize_scope_label(raw_scope: Any, *, source: str = "", entity_key: str = "") -> str:
    """Normalize a memory scope into ``'project_workspace'`` or ``'global_user'``."""
    if raw_scope is not None:
        val = getattr(raw_scope, "value", raw_scope)
        text = str(val).strip().lower()
        if text in ("project_workspace", "project", "workspace", "repo"):
            return "project_workspace"
        if text in ("global_user", "global", "user", "profile"):
            return "global_user"

    src_low = source.strip().lower()
    if any(tok in src_low for tok in ("global_user", "global", "user.md", "user_profile")):
        return "global_user"
    if any(tok in src_low for tok in ("project_workspace", "project", "workspace")):
        return "project_workspace"

    ek_low = entity_key.strip().lower()
    if ek_low in ("user", "global", "global_user", "profile"):
        return "global_user"
    return "project_workspace"


def _split_key_fallback(key: str, default_subject: str) -> tuple[str, str]:
    clean = key.strip()
    for sep in ("::", ".", ":"):
        if sep in clean:
            lhs, rhs = clean.split(sep, 1)
            if lhs.strip() and rhs.strip():
                return lhs.strip(), rhs.strip()
    return default_subject, clean


def _normalize_memory_hit(hit: Any) -> dict[str, Any]:
    """Convert ``FederatedFactHit``, ``ProvenanceBlock``, or ``Mapping`` into a crisp JSON dict."""
    # 1. FederatedFactHit-shaped object (`hit.fact` + `hit.scope` + `hit.score`)
    fact = getattr(hit, "fact", None)
    if fact is not None and not isinstance(hit, Mapping):
        scope = _normalize_scope_label(getattr(hit, "scope", None))
        subject = str(getattr(fact, "subject", "") or "")
        predicate = str(getattr(fact, "predicate", "") or "")
        value = str(getattr(fact, "obj", getattr(fact, "value", "")) or "")
        content = str(getattr(fact, "text", "") or "").strip()
        if not content:
            content = f"{subject}.{predicate} = {value}".strip(" .=")

        prov: dict[str, Any] = {
            "source": f"federated:{scope}",
            "trust_tier": "VERIFIED_L2_FACT",
            "evidence_ref": str(
                getattr(fact, "evidence_ref", "") or getattr(fact, "source_episode_id", "") or ""
            ),
        }
        fact_id = getattr(fact, "fact_id", None)
        if fact_id:
            prov["fact_id"] = str(fact_id)
        confidence = getattr(fact, "confidence", None)
        if confidence is not None:
            prov["confidence"] = round(float(confidence), 4)
        valid_from = getattr(fact, "valid_from", None)
        if valid_from is not None:
            prov["timestamp"] = float(valid_from)

        out: dict[str, Any] = {
            "scope": scope,
            "subject": subject,
            "predicate": predicate,
            "value": value,
            "content": content,
            "provenance": prov,
        }
        score = getattr(hit, "score", None)
        if score is not None:
            out["score"] = round(float(score), 4)
        if getattr(hit, "overridden_by_project", False):
            out["overridden_by_project"] = True
        return out

    # 2. Dict / Mapping hit
    if isinstance(hit, Mapping):
        source = str(hit.get("source", ""))
        raw_subject = str(hit.get("subject", hit.get("entity_key", "")) or "")
        scope = _normalize_scope_label(hit.get("scope"), source=source, entity_key=raw_subject)
        raw_pred = str(hit.get("predicate", hit.get("fact_key", hit.get("key", ""))) or "")
        if not raw_subject and raw_pred:
            default_subj = "user" if scope == "global_user" else "workspace"
            subject, predicate = _split_key_fallback(raw_pred, default_subj)
        else:
            subject, predicate = raw_subject, raw_pred
        value = str(hit.get("value", hit.get("obj", hit.get("content", hit.get("text", "")))) or "")
        content = str(hit.get("content", hit.get("text", "")) or "").strip()
        if not content:
            content = f"{subject}.{predicate} = {value}".strip(" .=") if predicate else value

        existing_prov = hit.get("provenance")
        if isinstance(existing_prov, Mapping):
            prov = dict(existing_prov)
        else:
            prov = {
                "source": source or f"memory:{scope}",
                "trust_tier": str(hit.get("trust_tier", "VERIFIED_L2_FACT")),
                "evidence_ref": str(
                    hit.get("evidence_ref", hit.get("source_episode_id", "")) or ""
                ),
            }
            ts_raw = hit.get("timestamp", hit.get("valid_from"))
            if ts_raw is not None:
                prov["timestamp"] = float(ts_raw)
            if "fact_id" in hit and hit["fact_id"]:
                prov["fact_id"] = str(hit["fact_id"])

        out = {
            "scope": scope,
            "subject": subject,
            "predicate": predicate,
            "value": value,
            "content": content,
            "provenance": prov,
        }
        if "score" in hit and hit["score"] is not None:
            out["score"] = round(float(hit["score"]), 4)
        if hit.get("overridden_by_project") or hit.get("overridden"):
            out["overridden_by_project"] = True
        return out

    # 3. ProvenanceBlock-shaped object
    if hasattr(hit, "content") and hasattr(hit, "trust_tier"):
        source = str(getattr(hit, "source", "") or "")
        entity_key = str(getattr(hit, "entity_key", "") or "")
        fact_key = str(getattr(hit, "fact_key", "") or "")
        scope = _normalize_scope_label(
            getattr(hit, "scope", None),
            source=source,
            entity_key=entity_key,
        )
        default_subj = "user" if scope == "global_user" else "workspace"
        if entity_key:
            subject, predicate = entity_key, fact_key
        elif fact_key:
            subject, predicate = _split_key_fallback(fact_key, default_subj)
        else:
            subject, predicate = default_subj, ""

        raw_val = getattr(hit, "value", None)
        content = str(getattr(hit, "content", "") or "")
        value = str(raw_val) if raw_val is not None else content
        tier = getattr(hit, "trust_tier", None)
        tier_name = tier.name if hasattr(tier, "name") else str(tier)

        prov = {
            "source": source or f"memory:{scope}",
            "trust_tier": tier_name,
            "evidence_ref": str(getattr(hit, "evidence_ref", "") or ""),
            "timestamp": float(getattr(hit, "timestamp", 0.0) or 0.0),
        }
        if getattr(hit, "stale_superseded", False):
            prov["stale_superseded"] = True

        return {
            "scope": scope,
            "subject": subject,
            "predicate": predicate,
            "value": value,
            "content": content,
            "provenance": prov,
        }

    # 4. Generic fallback
    text = str(hit)
    return {
        "scope": "global_user",
        "subject": "",
        "predicate": "",
        "value": text,
        "content": text,
        "provenance": {"source": "memory", "trust_tier": "UNKNOWN", "evidence_ref": ""},
    }


def _extract_write_decision(decision: Any) -> tuple[bool, str]:
    """Extract ``(accepted, reason)`` from ``WriteGateDecision`` or compatible return types."""
    if hasattr(decision, "allowed"):
        accepted = bool(decision.allowed)
        reason = str(getattr(decision, "reason", "") or "")
    elif hasattr(decision, "admitted"):
        accepted = bool(decision.admitted)
        reason = str(getattr(decision, "reason", "") or "")
    elif isinstance(decision, Mapping):
        accepted = bool(
            decision.get("allowed", decision.get("accepted", decision.get("admitted", False)))
        )
        reason = str(decision.get("reason", "") or "")
    elif isinstance(decision, bool):
        accepted = decision
        reason = ""
    else:
        accepted = bool(decision)
        reason = str(decision) if decision else ""

    if not reason:
        reason = "Accepted by EviMem write gate." if accepted else "Rejected by EviMem write gate."
    return accepted, reason


def _maybe_refresh_profile_markdown(mem: Any) -> bool:
    """Silently refresh ``USER_PROFILE.md`` if ``mem`` supports it and a path is configured."""
    export_fn = getattr(mem, "export_profile_markdown", None)
    if not callable(export_fn):
        return False

    # Inspect standard path attributes on the provider, its nested profile, or its bridge.
    path_attrs = (
        (mem, "profile_md_path"),
        (mem, "user_profile_path"),
        (getattr(mem, "profile", None), "profile_md_path"),
        (getattr(mem, "_bridge", None), "profile_md_path"),
        (getattr(getattr(mem, "_bridge", None), "profile", None), "profile_md_path"),
    )
    saw_explicit_attr = False
    configured_path: Path | None = None
    for obj, attr in path_attrs:
        if obj is None or not hasattr(obj, attr):
            continue
        saw_explicit_attr = True
        raw_val = getattr(obj, attr, None)
        if raw_val:
            configured_path = Path(raw_val)
            break

    if saw_explicit_attr and configured_path is None:
        return False

    try:
        if configured_path is not None:
            try:
                export_fn(configured_path)
            except TypeError:
                export_fn()
        else:
            export_fn()
        return True
    except Exception:  # noqa: BLE001 - profile export must never fail memory tools
        return False


def _filter_and_bound_trace(
    raw_text: str,
    *,
    line_query: str | None,
    max_tokens: int,
    context_lines: int = 2,
) -> tuple[str, bool, int, int]:
    """Filter trace text by optional substring/regex ``line_query`` and bound to ``max_tokens``.

    Returns ``(bounded_text, truncated, matched_lines, total_lines)``.
    """
    lines = raw_text.splitlines()
    total_lines = len(lines)
    query = (line_query or "").strip()

    if query:
        try:
            pattern: re.Pattern[str] | None = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = None

        query_low = query.lower()
        match_indices = [
            idx
            for idx, ln in enumerate(lines)
            if (pattern.search(ln) is not None if pattern is not None else query_low in ln.lower())
        ]
        matched_lines = len(match_indices)
        if matched_lines == 0:
            msg = f"No lines matched line_query {query!r} across {total_lines} total lines."
            return msg, False, 0, total_lines

        # Merge surrounding context windows for readable forensic slices.
        windows: list[list[int]] = []
        for idx in match_indices:
            lo = max(0, idx - context_lines)
            hi = min(total_lines - 1, idx + context_lines)
            if windows and lo <= windows[-1][1] + 1:
                windows[-1][1] = max(windows[-1][1], hi)
            else:
                windows.append([lo, hi])

        rendered_chunks: list[str] = []
        for lo, hi in windows:
            chunk_lines = [f"{i + 1}: {lines[i]}" for i in range(lo, hi + 1)]
            rendered_chunks.append("\n".join(chunk_lines))
        working = "\n---\n".join(rendered_chunks)
    else:
        matched_lines = total_lines
        working = raw_text

    max_chars = max(64, int(max_tokens) * 4)
    if len(working) <= max_chars:
        return working, False, matched_lines, total_lines

    omitted = len(working) - max_chars
    notice = f"\n... [truncated {omitted} chars; pass line_query to narrow output]"
    if len(notice) >= max_chars:
        return working[:max_chars], True, matched_lines, total_lines
    head_budget = max_chars - len(notice)
    omitted = len(working) - head_budget
    notice = f"\n... [truncated {omitted} chars; pass line_query to narrow output]"
    head_budget = max(0, max_chars - len(notice))
    bounded = working[:head_budget].rstrip() + notice
    return bounded, True, matched_lines, total_lines


def _render_branch_messages(messages: Sequence[Any]) -> str:
    """Render folded ReFold branch message dicts into clean readable lines."""
    rendered_lines: list[str] = []
    for item in messages:
        if isinstance(item, Mapping):
            role = str(item.get("role", "msg"))
            name = str(item.get("name", "") or "")
            tag = f"{role}:{name}" if name else role
            content = item.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
            rendered_lines.append(f"[{tag}] {content}")
        else:
            rendered_lines.append(str(item))
    return "\n".join(rendered_lines)


def _trace_store_has(store: Any, handle: str) -> bool:
    if store is None:
        return False
    has_fn = getattr(store, "has", None)
    if callable(has_fn):
        try:
            return bool(has_fn(handle))
        except Exception:  # noqa: BLE001
            return False
    return False


def _trace_store_list_refs(store: Any, *, limit: int = 10) -> list[str]:
    if store is None:
        return []
    list_fn = getattr(store, "list_refs", None)
    if callable(list_fn):
        try:
            refs = list(list_fn())
            return [str(r) for r in refs[:limit]]
        except Exception:  # noqa: BLE001
            return []
    return []


def build_memory_tool_specs(
    memory_provider_getter: Callable[[], Any] | Any,
    *,
    trace_store: Any = None,
    workspace_root: Path | None = None,
) -> list[ToolSpec]:
    """Build Tier-0 ``ToolSpec`` entries for local memory & trace unfolding.

    Parameters
    ----------
    memory_provider_getter:
        Either a zero-argument callable returning the active memory provider or a
        direct memory provider object.
    trace_store:
        Optional ``TraceLogStore`` (or getter callable returning one) used by
        ``unfold_trace`` for ``trace://...`` raw logs.
    workspace_root:
        Optional active project workspace root used to tag project-scoped writes.
    """
    from sg_infer.harness.tools import ToolHandlerOutput, ToolSpec

    ws_name: str | None = (
        Path(workspace_root).expanduser().resolve().name if workspace_root is not None else None
    )

    # ------------------------------------------------------------------
    # 1. search_memory (read_only=True)
    # ------------------------------------------------------------------
    def _handle_search_memory(args: dict[str, Any]) -> ToolHandlerOutput:
        query = str(args.get("query", "") or "").strip()
        if not query:
            err = "query must be a non-empty string."
            return ToolHandlerOutput(
                output=json.dumps(
                    {"query": "", "count": 0, "hits": [], "note": _EMPTY_MEMORY_NOTE},
                    indent=2,
                    ensure_ascii=False,
                ),
                ok=False,
                error=err,
            )

        raw_top_k = args.get("top_k", _DEFAULT_TOP_K)
        try:
            top_k = max(_MIN_TOP_K, min(int(raw_top_k), _MAX_TOP_K))
        except (TypeError, ValueError):
            top_k = _DEFAULT_TOP_K

        mem = _resolve_provider(memory_provider_getter)
        if mem is None:
            payload = {
                "query": query,
                "count": 0,
                "hits": [],
                "note": f"Memory provider unavailable; {_EMPTY_MEMORY_NOTE}",
            }
            return ToolHandlerOutput(
                output=json.dumps(payload, indent=2, ensure_ascii=False),
                ok=True,
            )

        raw_hits: Sequence[Any]
        if callable(getattr(mem, "recall_federated_raw", None)):
            raw_hits = mem.recall_federated_raw(query, top_k=top_k)
        elif callable(getattr(mem, "recall_federated", None)):
            raw_hits = mem.recall_federated(query, top_k=top_k)
        elif callable(getattr(mem, "recall", None)):
            raw_hits = mem.recall(query, top_k=top_k)
        else:
            err = "Configured memory provider does not implement recall."
            return ToolHandlerOutput(
                output=json.dumps(
                    {"query": query, "count": 0, "hits": [], "note": _EMPTY_MEMORY_NOTE},
                    indent=2,
                    ensure_ascii=False,
                ),
                ok=False,
                error=err,
            )

        hits = [_normalize_memory_hit(h) for h in (raw_hits or ())][:top_k]
        if not hits:
            note = _EMPTY_MEMORY_NOTE
        else:
            note = (
                f"Found {len(hits)} memory hit(s) (project_workspace overrides global_user). "
                "Always prefer live tool output or current workspace files if they conflict."
            )

        payload = {
            "query": query,
            "count": len(hits),
            "hits": hits,
            "note": note,
        }
        return ToolHandlerOutput(
            output=json.dumps(payload, indent=2, ensure_ascii=False),
            ok=True,
        )

    # ------------------------------------------------------------------
    # 2. remember_fact (read_only=False)
    # ------------------------------------------------------------------
    def _handle_remember_fact(args: dict[str, Any]) -> ToolHandlerOutput:
        key = str(args.get("key", "") or "").strip()
        value = str(args.get("value", "") or "").strip()
        raw_scope = str(args.get("scope", "global") or "global").strip().lower()
        if raw_scope in ("global", "global_user"):
            scope = "global"
        elif raw_scope in ("project", "project_workspace"):
            scope = "project"
        else:
            reason = f"Invalid scope {raw_scope!r}; expected 'global' or 'project'."
            payload = {
                "accepted": False,
                "key": key,
                "value": value,
                "scope": raw_scope,
                "reason": reason,
            }
            return ToolHandlerOutput(
                output=json.dumps(payload, indent=2, ensure_ascii=False),
                ok=False,
                error=reason,
            )

        if not key or not value:
            reason = "Both 'key' and 'value' must be non-empty strings."
            payload = {
                "accepted": False,
                "key": key,
                "value": value,
                "scope": scope,
                "reason": reason,
            }
            return ToolHandlerOutput(
                output=json.dumps(payload, indent=2, ensure_ascii=False),
                ok=False,
                error=reason,
            )

        mem = _resolve_provider(memory_provider_getter)
        if mem is None or not callable(getattr(mem, "write_fact", None)):
            reason = "Memory provider is not configured or does not support write_fact."
            payload = {
                "accepted": False,
                "key": key,
                "value": value,
                "scope": scope,
                "reason": reason,
            }
            return ToolHandlerOutput(
                output=json.dumps(payload, indent=2, ensure_ascii=False),
                ok=False,
                error=reason,
            )

        metadata: dict[str, Any] = {
            "scope": scope,
            "target": "user" if scope == "global" else "memory",
            "tool_name": "remember_fact",
        }
        if not any(sep in key for sep in ("::", ".", ":")):
            metadata["entity_key"] = "user" if scope == "global" else "workspace"
        if scope == "project" and ws_name:
            metadata["workspace_name"] = ws_name

        ev_source = _explicit_user_evidence_source()
        try:
            decision = mem.write_fact(
                key,
                value,
                evidence_source=ev_source,
                evidence_ref="tool:remember_fact",
                metadata=metadata,
            )
            accepted, reason = _extract_write_decision(decision)
        except PermissionError as exc:
            # EviMemWriteError inherits from PermissionError; honor rejection cleanly.
            accepted = False
            reason = str(exc) or "Blocked by EviMem write gate."

        # Strictly honor EviMem gating: only mirror global L0/profile when write_fact accepted.
        if accepted and scope == "global":
            pin_fn = getattr(mem, "set_l0_pinned", None)
            obs_fn = getattr(mem, "observe_turn", None)
            if callable(pin_fn):
                try:
                    pin_fn(key, value)
                except Exception:  # noqa: BLE001
                    pass
            elif callable(obs_fn):
                statement = f"Remember that {key} is {value}."
                try:
                    obs_fn(
                        statement,
                        assistant_text="",
                        session_id="tool:remember_fact",
                        project_hint=False,
                    )
                except TypeError:
                    try:
                        obs_fn(statement)
                    except Exception:  # noqa: BLE001
                        pass
                except Exception:  # noqa: BLE001
                    pass
            _maybe_refresh_profile_markdown(mem)

        payload = {
            "accepted": accepted,
            "key": key,
            "value": value,
            "scope": scope,
            "reason": reason,
        }
        return ToolHandlerOutput(
            output=json.dumps(payload, indent=2, ensure_ascii=False),
            ok=True,
        )

    # ------------------------------------------------------------------
    # 3. forget_memory (read_only=False)
    # ------------------------------------------------------------------
    def _handle_forget_memory(args: dict[str, Any]) -> ToolHandlerOutput:
        topic = str(args.get("topic", "") or "").strip()
        reason = str(args.get("reason", "user_requested_forget") or "user_requested_forget").strip()

        if not topic:
            err = "topic must be a non-empty string."
            return ToolHandlerOutput(
                output=json.dumps(
                    {"forgotten": False, "topic": "", "deleted": {}},
                    indent=2,
                    ensure_ascii=False,
                ),
                ok=False,
                error=err,
            )

        mem = _resolve_provider(memory_provider_getter)
        if mem is None or not callable(getattr(mem, "forget_entity", None)):
            err = "Memory provider is not configured or does not support forget_entity."
            return ToolHandlerOutput(
                output=json.dumps(
                    {"forgotten": False, "topic": topic, "deleted": {}},
                    indent=2,
                    ensure_ascii=False,
                ),
                ok=False,
                error=err,
            )

        try:
            raw_deleted = mem.forget_entity(topic, reason=reason)
        except TypeError:
            raw_deleted = mem.forget_entity(topic)

        if isinstance(raw_deleted, Mapping):
            deleted: Any = dict(raw_deleted)
        elif raw_deleted is None:
            deleted = {}
        else:
            deleted = raw_deleted

        if hasattr(mem, "export_profile_markdown"):
            _maybe_refresh_profile_markdown(mem)

        payload = {
            "forgotten": True,
            "topic": topic,
            "deleted": deleted,
        }
        return ToolHandlerOutput(
            output=json.dumps(payload, indent=2, ensure_ascii=False),
            ok=True,
        )

    # ------------------------------------------------------------------
    # 4. unfold_trace (read_only=True)
    # ------------------------------------------------------------------
    def _handle_unfold_trace(args: dict[str, Any]) -> ToolHandlerOutput:
        handle = str(args.get("handle", "") or "").strip()
        raw_line_query = args.get("line_query")
        line_query: str | None = (
            str(raw_line_query).strip()
            if isinstance(raw_line_query, str) and raw_line_query.strip()
            else None
        )
        raw_max_tokens = args.get("max_tokens", _DEFAULT_UNFOLD_MAX_TOKENS)
        try:
            max_tokens = max(_MIN_UNFOLD_MAX_TOKENS, min(int(raw_max_tokens), _MAX_UNFOLD_MAX_TOKENS))
        except (TypeError, ValueError):
            max_tokens = _DEFAULT_UNFOLD_MAX_TOKENS

        if not handle:
            err = "handle must be a non-empty trace:// or fold:// identifier."
            return ToolHandlerOutput(
                output=json.dumps({"found": False, "handle": "", "error": err}, indent=2),
                ok=False,
                error=err,
            )

        store = _resolve_provider(trace_store)

        # Step 1: Check TraceLogStore first when handle starts with trace:// or exists in store.
        if store is not None and (handle.startswith("trace://") or _trace_store_has(store, handle)):
            if _trace_store_has(store, handle):
                raw_text = str(store.get(handle))
                label = "trace"
                get_rec = getattr(store, "get_record", None)
                if callable(get_rec):
                    try:
                        rec = get_rec(handle)
                        label = str(getattr(rec, "label", label) or label)
                    except Exception:  # noqa: BLE001
                        pass
                bounded, truncated, matched_lines, total_lines = _filter_and_bound_trace(
                    raw_text,
                    line_query=line_query,
                    max_tokens=max_tokens,
                )
                payload = {
                    "found": True,
                    "handle": handle,
                    "source": "trace_store",
                    "label": label,
                    "line_query": line_query,
                    "matched_lines": matched_lines,
                    "total_lines": total_lines,
                    "tokens": _estimate_tokens(bounded),
                    "truncated": truncated,
                    "content": bounded,
                }
                return ToolHandlerOutput(
                    output=json.dumps(payload, indent=2, ensure_ascii=False),
                    ok=True,
                    truncated=truncated,
                )

        # Step 2: Check memory provider's unfold_trace(...)
        mem = _resolve_provider(memory_provider_getter)
        if mem is not None and callable(getattr(mem, "unfold_trace", None)):
            unfold_fn = mem.unfold_trace
            passed_query = True
            try:
                try:
                    res = unfold_fn(handle, line_query=line_query, max_tokens=max_tokens)
                except TypeError:
                    passed_query = False
                    try:
                        res = unfold_fn(handle, max_chars=max(64, max_tokens * 4))
                    except TypeError:
                        res = unfold_fn(handle)
            except (KeyError, LookupError, FileNotFoundError, ValueError):
                res = None

            if res is not None:
                # Handle UnfoldedTrace-like dataclass
                if hasattr(res, "rendered"):
                    rendered = str(getattr(res, "rendered", "") or "")
                    already_filtered = passed_query and (
                        line_query is None or getattr(res, "line_query", None) == line_query
                    )
                    bounded, trunc_extra, matched_lines, total_lines = _filter_and_bound_trace(
                        rendered,
                        line_query=None if already_filtered else line_query,
                        max_tokens=max_tokens,
                    )
                    eff_matched = (
                        int(getattr(res, "matched_lines", matched_lines))
                        if already_filtered
                        else matched_lines
                    )
                    eff_truncated = bool(getattr(res, "truncated", False)) or trunc_extra
                    payload = {
                        "found": True,
                        "handle": str(getattr(res, "handle", handle) or handle),
                        "source": str(getattr(res, "source", "memory_unfold_trace")),
                        "line_query": line_query,
                        "matched_lines": eff_matched,
                        "total_lines": total_lines,
                        "tokens": _estimate_tokens(bounded),
                        "truncated": eff_truncated,
                        "content": bounded,
                    }
                    msgs = getattr(res, "messages", None)
                    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                        payload["message_count"] = len(msgs)
                    return ToolHandlerOutput(
                        output=json.dumps(payload, indent=2, ensure_ascii=False),
                        ok=True,
                        truncated=eff_truncated,
                    )

                if isinstance(res, Mapping):
                    if res.get("found") is False:
                        res = None
                    else:
                        raw_content = str(res.get("rendered", res.get("content", "")) or "")
                        if not raw_content:
                            raw_content = json.dumps(
                                dict(res), indent=2, ensure_ascii=False, default=str
                            )
                        bounded, truncated, matched_lines, total_lines = _filter_and_bound_trace(
                            raw_content,
                            line_query=None if passed_query else line_query,
                            max_tokens=max_tokens,
                        )
                        payload = {
                            "found": True,
                            "handle": str(res.get("handle", handle) or handle),
                            "source": str(res.get("source", "memory_unfold_trace")),
                            "line_query": line_query,
                            "matched_lines": matched_lines,
                            "total_lines": total_lines,
                            "tokens": _estimate_tokens(bounded),
                            "truncated": bool(res.get("truncated", False)) or truncated,
                            "content": bounded,
                        }
                        return ToolHandlerOutput(
                            output=json.dumps(payload, indent=2, ensure_ascii=False),
                            ok=True,
                            truncated=bool(payload["truncated"]),
                        )

                if res is not None and isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
                    rendered = _render_branch_messages(res)
                    bounded, truncated, matched_lines, total_lines = _filter_and_bound_trace(
                        rendered,
                        line_query=line_query,
                        max_tokens=max_tokens,
                    )
                    payload = {
                        "found": True,
                        "handle": handle,
                        "source": "memory_unfold_trace",
                        "message_count": len(res),
                        "line_query": line_query,
                        "matched_lines": matched_lines,
                        "total_lines": total_lines,
                        "tokens": _estimate_tokens(bounded),
                        "truncated": truncated,
                        "content": bounded,
                    }
                    return ToolHandlerOutput(
                        output=json.dumps(payload, indent=2, ensure_ascii=False),
                        ok=True,
                        truncated=truncated,
                    )

                if res is not None:
                    text_res = str(res)
                    if not text_res.startswith("ERROR:"):
                        bounded, truncated, matched_lines, total_lines = _filter_and_bound_trace(
                            text_res,
                            line_query=None if passed_query else line_query,
                            max_tokens=max_tokens,
                        )
                        payload = {
                            "found": True,
                            "handle": handle,
                            "source": "memory_unfold_trace",
                            "line_query": line_query,
                            "matched_lines": matched_lines,
                            "total_lines": total_lines,
                            "tokens": _estimate_tokens(bounded),
                            "truncated": truncated,
                            "content": bounded,
                        }
                        return ToolHandlerOutput(
                            output=json.dumps(payload, indent=2, ensure_ascii=False),
                            ok=True,
                            truncated=truncated,
                        )

        # Step 3: Fallback to memory provider's unfold_branch(handle)
        if mem is not None and callable(getattr(mem, "unfold_branch", None)):
            try:
                branch_msgs = mem.unfold_branch(handle)
            except (KeyError, LookupError, FileNotFoundError, ValueError):
                branch_msgs = None

            if branch_msgs is not None:
                if isinstance(branch_msgs, Sequence) and not isinstance(branch_msgs, (str, bytes)):
                    rendered = _render_branch_messages(branch_msgs)
                    msg_count: int | None = len(branch_msgs)
                else:
                    rendered = str(branch_msgs)
                    msg_count = None
                bounded, truncated, matched_lines, total_lines = _filter_and_bound_trace(
                    rendered,
                    line_query=line_query,
                    max_tokens=max_tokens,
                )
                payload = {
                    "found": True,
                    "handle": handle,
                    "source": "refold_branch",
                    "line_query": line_query,
                    "matched_lines": matched_lines,
                    "total_lines": total_lines,
                    "tokens": _estimate_tokens(bounded),
                    "truncated": truncated,
                    "content": bounded,
                }
                if msg_count is not None:
                    payload["message_count"] = msg_count
                return ToolHandlerOutput(
                    output=json.dumps(payload, indent=2, ensure_ascii=False),
                    ok=True,
                    truncated=truncated,
                )

        # Step 4: Not found — return clear, non-crashing error payload
        err = f"Trace or fold handle not found: {handle!r}."
        payload = {
            "found": False,
            "handle": handle,
            "error": err,
        }
        available = _trace_store_list_refs(store)
        if available:
            payload["available_trace_handles"] = available
        return ToolHandlerOutput(
            output=json.dumps(payload, indent=2, ensure_ascii=False),
            ok=False,
            error=err,
        )

    return [
        ToolSpec(
            name="search_memory",
            description=(
                "Search dual-scope local memory (project_workspace and global_user) for verified "
                "facts, preferences, and prior decisions with explicit scope and provenance."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, entity, or topic to search in local memory.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": _MIN_TOP_K,
                        "maximum": _MAX_TOP_K,
                        "description": "Maximum number of hits to return (1..20, default 6).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=_handle_search_memory,
            read_only=True,
            source="tier0_memory",
        ),
        ToolSpec(
            name="remember_fact",
            description=(
                "Persist a user-stated preference or durable fact into local long-term memory "
                "(global user profile or project workspace), strictly gated by EviMem."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Concise fact key (e.g. 'package_manager' or 'db.port').",
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["global", "project"],
                        "description": "Target memory scope: 'global' (user profile) or 'project' (workspace).",
                    },
                    "value": {
                        "type": "string",
                        "description": "Verified fact value explicitly stated by the user.",
                    },
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
            handler=_handle_remember_fact,
            read_only=False,
            source="tier0_memory",
        ),
        ToolSpec(
            name="forget_memory",
            description=(
                "Atomically delete all stored memory traces matching a topic or entity across "
                "global and project L0/L1/L2 stores and refresh USER_PROFILE.md."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Audit reason for forgetting (default 'user_requested_forget').",
                    },
                    "topic": {
                        "type": "string",
                        "description": "Entity, key, or topic to delete across all memory tiers.",
                    },
                },
                "required": ["topic"],
                "additionalProperties": False,
            },
            handler=_handle_forget_memory,
            read_only=False,
            source="tier0_memory",
        ),
        ToolSpec(
            name="unfold_trace",
            description=(
                "Losslessly retrieve an archived raw tool/test log ('trace://...') or folded "
                "ReFold branch ('fold://...') with optional line_query filtering and token bounding."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "handle": {
                        "type": "string",
                        "description": "Trace or fold handle (e.g. 'trace://...' or 'fold://...').",
                    },
                    "line_query": {
                        "type": "string",
                        "description": "Optional substring or regex to filter matching lines with context.",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "minimum": _MIN_UNFOLD_MAX_TOKENS,
                        "maximum": _MAX_UNFOLD_MAX_TOKENS,
                        "description": "Maximum approximate tokens to return (default 1024).",
                    },
                },
                "required": ["handle"],
                "additionalProperties": False,
            },
            handler=_handle_unfold_trace,
            read_only=True,
            source="tier0_memory",
        ),
    ]


__all__ = [
    "build_memory_tool_specs",
]
