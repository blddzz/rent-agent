"""Local-only V2 dialogue debug view writer (never mixed into shareable reports)."""

from __future__ import annotations

import json
import os
import re
import secrets
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from app.llm import ProviderConfig
from app.rental_agent.model_config import V2ModelSettings
from evals.v2_dialogue_evidence import (
    OFFLINE_FIXTURE_CITIES,
    OFFLINE_FIXTURE_DESTINATIONS,
    OFFLINE_FIXTURE_DISTRICTS,
    OFFLINE_FIXTURE_MEMORIES,
    OFFLINE_FIXTURE_PROVIDERS,
    OFFLINE_FIXTURE_TITLES,
    SAFE_INPUTS,
    ObservedModelProvider,
    detect_sensitive_reason,
    safe_int,
    safe_seq,
)
from evals.v2_dialogue_offline import (
    CASES,
    SAFE_PROVENANCE_REASONS,
    ExecutionProvenance,
    has_symlink_or_junction,
    paths_overlap,
    verify_execution_provenance,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_DEBUG_ROOT: Path | None = None

_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "RENT_AGENT_MODEL_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "RENT_RAG_EMBEDDING_API_KEY",
    "SILICONFLOW_API_KEY",
)
_SAFE_LITERAL_STRINGS = (
    OFFLINE_FIXTURE_TITLES
    | OFFLINE_FIXTURE_CITIES
    | OFFLINE_FIXTURE_DESTINATIONS
    | OFFLINE_FIXTURE_DISTRICTS
    | OFFLINE_FIXTURE_MEMORIES
    | OFFLINE_FIXTURE_PROVIDERS
    | SAFE_INPUTS
)
_SAFE_ALIAS_RE = re.compile(r"^(?:id_ref|call_ref|batch_ref|card_ref)_\d+$")

_EXTRA_THINKING_RE = re.compile(
    r"<\s*/?\s*(?:think|thinking|thought|reasoning)\b|"
    r"\[/?(?:think|thinking|thought|reasoning)\]",
    re.IGNORECASE,
)
_AUTH_HEADER_COOKIE_RE = re.compile(
    r"(?:"
    r"(?:^|[\s,;,'\"({\[])(?:authorization|proxy-authorization|x-api-key|x-auth-token|set-cookie|cookie)\s*[:=]\s*\S+|"
    r"\b(?:sessionid|jsessionid|phpsessid|csrftoken|auth_token|access_token|refresh_token)\s*=\s*\S+|"
    r"\bBasic\s+[A-Za-z0-9+/=]{6,}"
    r")",
    re.IGNORECASE,
)
_EXTRA_URL_RE = re.compile(r"\bmailto:\S+", re.IGNORECASE)
_EXTRA_LOCAL_PATH_RE = re.compile(
    r"(?:"
    r"[A-Za-z]:/[^\s\"'<>]+|"
    r"\.(?:local|scratch)[\\/][^\s\"'<>]*"
    r")"
)
_PII_RE = re.compile(
    r"(?:"
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"
    r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}(?!\d)|"
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)|"
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
    r")"
)
_RAW_ID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b|"
    r"\b[0-9a-f]{32}\b|\b[0-9a-f]{64}\b",
    re.IGNORECASE,
)

_SAFE_WRITE_REASONS = frozenset(
    {
        "unverified_execution_source",
        "unsupported_case",
        "symlink_or_junction_blocked",
        "directory_overlap_blocked",
        "gitignore_missing_scratch",
        "invalid_debug_root",
        "write_failed",
        "local_debug_error",
    }
)
SAFE_LOCAL_DEBUG_REASONS = _SAFE_WRITE_REASONS | SAFE_PROVENANCE_REASONS


def safe_local_debug_reason(
    reason: object, *, fallback: str = "unverified_execution_source"
) -> str:
    """Normalize local debug failure reasons against the closed safe whitelist."""
    if isinstance(reason, str) and reason in SAFE_LOCAL_DEBUG_REASONS:
        return reason
    return fallback


@dataclass(frozen=True)
class LocalDebugCaseCapture:
    """In-memory capture of one model eval case for local-only debugging."""

    case: str
    report: Mapping[str, Any]
    provenance: ExecutionProvenance | None
    provenance_error: str | None
    turn_replies: Mapping[int, Mapping[str, Any]]
    extra_secrets: tuple[str, ...] = ()
    extra_raw_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalDebugWriteResult:
    """Secret-free result of writing local debug artifacts."""

    generated: bool
    reason: str | None
    run_id: str | None = None
    written_cases: tuple[str, ...] = ()
    skipped_cases: tuple[tuple[str, str], ...] = ()


def get_local_debug_root() -> Path:
    """Return the fixed repo Git-ignored root (or test-redirected root)."""
    if LOCAL_DEBUG_ROOT is not None:
        return LOCAL_DEBUG_ROOT
    return _REPO_ROOT / ".scratch" / "v2-dialogue-debug"


def _gitignore_ignores_scratch() -> bool:
    gitignore = _REPO_ROOT / ".gitignore"
    if not gitignore.is_file() or has_symlink_or_junction(gitignore):
        return False
    try:
        lines = {
            line.strip().lstrip("/")
            for line in gitignore.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
    except OSError:
        return False
    return any(entry in lines for entry in (".scratch", ".scratch/", ".scratch/*"))


def validate_local_debug_paths(
    *,
    out_dir: Path,
    execution_dirs: Sequence[Path] = (),
) -> tuple[Path | None, str | None]:
    """Validate debug root against symlink/junction, overlap, and repo boundary rules."""
    debug_root = get_local_debug_root()
    if has_symlink_or_junction(debug_root) or has_symlink_or_junction(out_dir):
        return None, "symlink_or_junction_blocked"
    try:
        resolved_debug = debug_root.resolve()
        resolved_out = out_dir.resolve()
    except OSError:
        return None, "invalid_debug_root"

    if LOCAL_DEBUG_ROOT is None:
        expected_default = (_REPO_ROOT / ".scratch" / "v2-dialogue-debug").resolve()
        if resolved_debug != expected_default:
            return None, "invalid_debug_root"
        if not _gitignore_ignores_scratch():
            return None, "gitignore_missing_scratch"

    if paths_overlap(resolved_debug, resolved_out):
        return None, "directory_overlap_blocked"
    if paths_overlap(resolved_debug, _REPO_ROOT / ".local"):
        return None, "directory_overlap_blocked"
    for exec_dir in execution_dirs:
        if has_symlink_or_junction(exec_dir) or paths_overlap(resolved_debug, exec_dir):
            return None, "directory_overlap_blocked"
    return resolved_debug, None


def collect_runtime_secrets(
    settings: V2ModelSettings | None = None,
    provider_config: ProviderConfig | None = None,
) -> tuple[str, ...]:
    """Collect configured runtime secrets in memory without opening .env files."""
    candidates: set[str] = set()

    def _add(val: str | None, *, min_len: int = 1) -> None:
        if not isinstance(val, str):
            return
        stripped = val.strip()
        if len(stripped) >= min_len:
            candidates.add(stripped)

    if settings is not None:
        _add(settings.resolved_api_key, min_len=1)
        raw_url = settings.model_url.strip()
        if raw_url:
            try:
                parsed = urlsplit(raw_url)
                _add(parsed.username, min_len=1)
                _add(parsed.password, min_len=1)
                host = parsed.hostname
                if host and host not in ("127.0.0.1", "::1", "localhost"):
                    _add(host, min_len=4)
                for _, qval in parse_qsl(parsed.query, keep_blank_values=False):
                    _add(qval, min_len=4)
            except ValueError:
                pass
    if provider_config is not None:
        _add(provider_config.api_key, min_len=1)
    for env_key in _SENSITIVE_ENV_VARS:
        _add(os.environ.get(env_key), min_len=1)
    return tuple(sorted(candidates, key=len, reverse=True))


def collect_runtime_raw_ids(
    provider: ObservedModelProvider | None,
    extra_ids: Iterable[str] = (),
) -> tuple[str, ...]:
    """Collect raw untrusted IDs observed in this run (excluding safe fixture/alias strings)."""
    raw_ids: set[str] = set()

    def _add(raw_id: object) -> None:
        if not isinstance(raw_id, str):
            return
        val = raw_id.strip()
        if len(val) < 4:
            return
        if val in _SAFE_LITERAL_STRINGS or _SAFE_ALIAS_RE.match(val):
            return
        raw_ids.add(val)

    if provider is not None:
        for raw_key in provider.id_anonymizer.snapshot():
            _add(raw_key)
        for raw_key in provider.call_anonymizer.snapshot():
            _add(raw_key)
    for item in extra_ids:
        _add(item)
    return tuple(sorted(raw_ids, key=len, reverse=True))


def detect_local_debug_sensitive_reason(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    extra_raw_ids: Sequence[str] = (),
) -> str | None:
    """Return a closed-set sensitive reason if text is unsafe, else None."""
    base_reason = detect_sensitive_reason(text)
    if base_reason is not None:
        return base_reason
    for secret in extra_secrets:
        if secret and secret in text:
            return "sensitive_credential"
    if _EXTRA_THINKING_RE.search(text):
        return "sensitive_thinking"
    if _AUTH_HEADER_COOKIE_RE.search(text):
        return "sensitive_auth_header"
    if _EXTRA_URL_RE.search(text):
        return "sensitive_url"
    if _EXTRA_LOCAL_PATH_RE.search(text):
        return "sensitive_local_path"
    if _PII_RE.search(text):
        return "sensitive_pii"
    if _RAW_ID_RE.search(text):
        return "sensitive_raw_id"
    for raw_id in extra_raw_ids:
        if raw_id and raw_id in text:
            return "sensitive_raw_id"
    return None


def sanitize_local_user_input(
    raw_input: object,
    *,
    trusted_inputs: tuple[str, ...],
    turn_no: int,
    extra_secrets: Sequence[str] = (),
    extra_raw_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify user input against audited case inputs and hide entire text if sensitive."""
    expected_at_turn = (
        trusted_inputs[turn_no - 1] if 1 <= turn_no <= len(trusted_inputs) else None
    )
    if not isinstance(raw_input, str):
        return {
            "status": "hidden",
            "redacted": True,
            "reason": "non_string_input",
            "text": None,
            "char_length": 0,
        }
    sensitive = detect_local_debug_sensitive_reason(
        raw_input, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
    )
    if sensitive is not None:
        return {
            "status": "hidden",
            "redacted": True,
            "reason": sensitive,
            "text": None,
            "char_length": len(raw_input),
        }
    if raw_input not in trusted_inputs or (
        expected_at_turn is not None and raw_input != expected_at_turn
    ):
        return {
            "status": "hidden",
            "redacted": True,
            "reason": "unverified_user_input",
            "text": None,
            "char_length": len(raw_input),
        }
    return {
        "status": "verified",
        "redacted": False,
        "reason": None,
        "text": raw_input,
        "char_length": len(raw_input),
    }


def sanitize_local_assistant_text(
    raw_text: object,
    *,
    presence: str,
    extra_secrets: Sequence[str] = (),
    extra_raw_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Allow harmless new free text in local debug while hiding entire text if sensitive."""
    if presence in (
        "no_turn_messages",
        "incomplete_no_final_assistant_message",
        "no_final_assistant_text",
        "failed_before_assistant_reply",
    ):
        return {
            "status": "absent",
            "redacted": False,
            "reason": presence,
            "text": None,
            "char_length": 0,
        }
    if raw_text is None:
        return {
            "status": "absent",
            "redacted": False,
            "reason": presence or "no_final_assistant_text",
            "text": None,
            "char_length": 0,
        }
    if not isinstance(raw_text, str):
        return {
            "status": "hidden",
            "redacted": True,
            "reason": "non_string_reply",
            "text": None,
            "char_length": 0,
        }
    if raw_text == "":
        return {
            "status": "empty",
            "redacted": False,
            "reason": presence or "empty_reply",
            "text": "",
            "char_length": 0,
        }
    sensitive = detect_local_debug_sensitive_reason(
        raw_text, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
    )
    if sensitive is not None:
        return {
            "status": "hidden",
            "redacted": True,
            "reason": sensitive,
            "text": None,
            "char_length": len(raw_text),
        }
    return {
        "status": "visible",
        "redacted": False,
        "reason": None,
        "text": raw_text,
        "char_length": len(raw_text),
    }


def _scrub_sensitive_leaves(
    value: Any,
    *,
    extra_secrets: Sequence[str],
    extra_raw_ids: Sequence[str],
) -> Any:
    if isinstance(value, str):
        reason = detect_local_debug_sensitive_reason(
            value, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
        )
        if reason is not None:
            return f"[REDACTED:{reason}]"
        return value
    if isinstance(value, list):
        return [
            _scrub_sensitive_leaves(
                item, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            _scrub_sensitive_leaves(
                item, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
            )
            for item in value
        ]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            key_reason = detect_local_debug_sensitive_reason(
                key_str, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
            )
            safe_key = f"[REDACTED:{key_reason}]" if key_reason is not None else key_str
            out[safe_key] = _scrub_sensitive_leaves(
                v, extra_secrets=extra_secrets, extra_raw_ids=extra_raw_ids
            )
        return out
    return value


def _extract_turn_call_refs(diag_turn: Mapping[str, Any]) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()
    for req in safe_seq(diag_turn.get("requests")):
        if not isinstance(req, Mapping):
            continue
        for tc in safe_seq(req.get("tool_calls")):
            if not isinstance(tc, Mapping):
                continue
            cref = tc.get("call_ref")
            if isinstance(cref, str) and cref and cref not in seen:
                seen.add(cref)
                refs.append(cref)
    for ev in safe_seq(diag_turn.get("tool_events")):
        if not isinstance(ev, Mapping):
            continue
        cref = ev.get("call_ref")
        if isinstance(cref, str) and cref and cref not in seen:
            seen.add(cref)
            refs.append(cref)
    return refs


def _build_turn_reply_fields(
    capture: LocalDebugCaseCapture,
    *,
    trusted_inputs: tuple[str, ...],
    turn_no: int,
    default_presence: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reply_rec = capture.turn_replies.get(turn_no) or {}
    raw_input = reply_rec.get("input")
    if raw_input is None and 1 <= turn_no <= len(trusted_inputs):
        raw_input = trusted_inputs[turn_no - 1]
    user_input = sanitize_local_user_input(
        raw_input,
        trusted_inputs=trusted_inputs,
        turn_no=turn_no,
        extra_secrets=capture.extra_secrets,
        extra_raw_ids=capture.extra_raw_ids,
    )
    final_assistant_text = sanitize_local_assistant_text(
        reply_rec.get("text"),
        presence=str(reply_rec.get("presence") or default_presence),
        extra_secrets=capture.extra_secrets,
        extra_raw_ids=capture.extra_raw_ids,
    )
    return user_input, final_assistant_text


def build_local_debug_case_entry(
    capture: LocalDebugCaseCapture,
) -> tuple[dict[str, Any] | None, str | None]:
    """Build one local-only debug case view reusing existing report/diagnostics projections."""
    if capture.case not in CASES:
        return None, "unsupported_case"
    if not verify_execution_provenance(capture.provenance, expected_case=capture.case):
        return None, safe_local_debug_reason(
            capture.provenance_error, fallback="unverified_execution_source"
        )
    provenance = capture.provenance
    assert provenance is not None

    report = capture.report if isinstance(capture.report, Mapping) else {}
    raw_diag = report.get("diagnostics")
    diag_map: Mapping[str, Any] | None = (
        raw_diag
        if isinstance(raw_diag, Mapping)
        and raw_diag.get("status") != "diagnostics_error"
        else None
    )
    diag_status = (
        "ok"
        if diag_map is not None
        else (
            str(raw_diag.get("status"))
            if isinstance(raw_diag, Mapping) and isinstance(raw_diag.get("status"), str)
            else "missing"
        )
    )

    source_turns: Sequence[Mapping[str, Any]]
    if diag_map is not None:
        source_turns = [
            t for t in safe_seq(diag_map.get("turns")) if isinstance(t, Mapping)
        ]
    else:
        source_turns = [
            t for t in safe_seq(report.get("turns")) if isinstance(t, Mapping)
        ]

    seen_turns: set[int] = set()
    turns_out: list[dict[str, Any]] = []
    for idx, proj_turn in enumerate(source_turns):
        turn_no = safe_int(proj_turn.get("turn")) or (idx + 1)
        if turn_no in seen_turns:
            continue
        seen_turns.add(turn_no)

        user_input, final_assistant_text = _build_turn_reply_fields(
            capture,
            trusted_inputs=provenance.trusted_inputs,
            turn_no=turn_no,
            default_presence="no_turn_messages",
        )

        if diag_map is not None:
            turn_entry: dict[str, Any] = {
                "turn": turn_no,
                "user_input": user_input,
                "final_assistant_text": final_assistant_text,
                "task_status": proj_turn.get("task_status"),
                "decision": proj_turn.get("decision"),
                "decision_card_ref": proj_turn.get("decision_card_ref"),
                "pending": proj_turn.get("pending"),
                "model_calls": proj_turn.get("model_calls"),
                "request_range": proj_turn.get("request_range"),
                "call_refs": _extract_turn_call_refs(proj_turn),
                "requests": proj_turn.get("requests"),
                "tool_events": proj_turn.get("tool_events"),
                "search_diagnostics": proj_turn.get("search_diagnostics"),
                "comparison_diagnostics": proj_turn.get("comparison_diagnostics"),
                "approval_diagnostics": proj_turn.get("approval_diagnostics"),
                "db_summary": proj_turn.get("db_summary"),
                "db_diff": proj_turn.get("db_diff"),
                "deviations": proj_turn.get("deviations"),
            }
        else:
            turn_entry = {
                "turn": turn_no,
                "user_input": user_input,
                "final_assistant_text": final_assistant_text,
                "task_status": proj_turn.get("task_status"),
                "decision": proj_turn.get("decision"),
                "decision_card_ref": None,
                "pending": proj_turn.get("pending"),
                "model_calls": proj_turn.get("model_calls"),
                "request_range": None,
                "call_refs": [],
                "requests": [],
                "tool_events": [],
                "search_diagnostics": [],
                "comparison_diagnostics": [],
                "approval_diagnostics": None,
                "db_summary": proj_turn.get("db_summary"),
                "db_diff": None,
                "deviations": [],
            }
        turns_out.append(turn_entry)

    failure = (
        report.get("failure") if isinstance(report.get("failure"), Mapping) else None
    )
    failed_turn = safe_int(failure.get("failed_turn")) if failure is not None else None
    if failed_turn is not None and failed_turn >= 1 and failed_turn not in seen_turns:
        seen_turns.add(failed_turn)
        user_input, final_assistant_text = _build_turn_reply_fields(
            capture,
            trusted_inputs=provenance.trusted_inputs,
            turn_no=failed_turn,
            default_presence="failed_before_assistant_reply",
        )
        turns_out.append(
            {
                "turn": failed_turn,
                "user_input": user_input,
                "final_assistant_text": final_assistant_text,
                "task_status": (
                    failure.get("task_status") if failure is not None else None
                )
                or "failed",
                "decision": None,
                "decision_card_ref": None,
                "pending": None,
                "model_calls": 0,
                "request_range": None,
                "call_refs": [],
                "requests": [],
                "tool_events": [],
                "search_diagnostics": [],
                "comparison_diagnostics": [],
                "approval_diagnostics": None,
                "db_summary": None,
                "db_diff": None,
                "deviations": [],
            }
        )

    turns_out.sort(key=lambda item: int(item["turn"]))
    entry: dict[str, Any] = {
        "case": capture.case,
        "mode": "model",
        "passed": bool(report.get("passed", False)),
        "diagnostics_status": diag_status,
        "provenance": {
            "verified": True,
            "case_fingerprint_verified": True,
            "source_turns_verified": True,
            "temp_sqlite_verified": True,
            "temp_chroma_verified": True,
            "offline_platform_verified": True,
            "offline_map_verified": True,
            "local_embeddings_verified": True,
        },
        "failure": dict(failure) if failure is not None else None,
        "first_provable_deviation": (
            diag_map.get("first_provable_deviation") if diag_map is not None else None
        ),
        "assessment": report.get("assessment"),
        "turns": turns_out,
    }
    scrubbed = _scrub_sensitive_leaves(
        entry,
        extra_secrets=capture.extra_secrets,
        extra_raw_ids=capture.extra_raw_ids,
    )
    return scrubbed, None


def render_local_debug_markdown(bundle: Mapping[str, Any]) -> str:
    """Render local debug JSON bundle into human-readable Markdown."""
    lines: list[str] = [
        "# V2 Model Dialogue Local Debug View",
        "",
        f"- **Run ID**: `{bundle.get('run_id')}`",
        "- **Scope**: `local_only_unredacted_harmless_prose`",
        "",
    ]
    for case_entry in safe_seq(bundle.get("cases")):
        if not isinstance(case_entry, Mapping):
            continue
        lines.extend(
            [
                f"## Case: {case_entry.get('case')}",
                "",
                f"- **Passed**: `{case_entry.get('passed')}` | "
                f"**Diagnostics**: `{case_entry.get('diagnostics_status')}`",
            ]
        )
        failure = case_entry.get("failure")
        if isinstance(failure, Mapping):
            lines.append(
                f"- **Failure**: `stage={failure.get('stage')}`, "
                f"`error_code={failure.get('error_code')}`, "
                f"`failed_turn={failure.get('failed_turn')}`"
            )
        first_dev = case_entry.get("first_provable_deviation")
        if isinstance(first_dev, Mapping):
            lines.append(
                f"- **First Deviation**: `category={first_dev.get('category')}`, "
                f"`reason={first_dev.get('reason_code')}`, "
                f"`error_turn={first_dev.get('error_turn')}`, "
                f"`discovered_turn={first_dev.get('discovered_turn')}`, "
                f"`refs={first_dev.get('refs')}`"
            )
        lines.append("")
        for turn in safe_seq(case_entry.get("turns")):
            if not isinstance(turn, Mapping):
                continue
            inp = turn.get("user_input") or {}
            rep = turn.get("final_assistant_text") or {}
            inp_str = (
                inp.get("text")
                if not inp.get("redacted")
                else f"[HIDDEN:{inp.get('reason')}]"
            )
            if rep.get("redacted"):
                rep_str = f"[HIDDEN:{rep.get('reason')}]"
            elif rep.get("status") == "absent":
                rep_str = f"[ABSENT:{rep.get('reason')}]"
            else:
                rep_str = rep.get("text") if rep.get("text") != "" else "[EMPTY]"
            rr = turn.get("request_range") or {}
            lines.append(
                f"### Turn {turn.get('turn')} (`task_status={turn.get('task_status')}`, "
                f"`decision={turn.get('decision')}`, "
                f"`decision_card_ref={turn.get('decision_card_ref')}`, "
                f"`requests={rr.get('start')}..{rr.get('end')}`)"
            )
            lines.append(f"- User Input: {inp_str}")
            lines.append(f"- Final Assistant Text: {rep_str}")
            lines.append(f"- Call Refs: `{turn.get('call_refs')}`")
            for ev in safe_seq(turn.get("tool_events")):
                if not isinstance(ev, Mapping):
                    continue
                lines.append(
                    f"  - ToolEvent `{ev.get('tool')}` (`call_ref={ev.get('call_ref')}`, "
                    f"`batch_ref={ev.get('batch_ref')}`, `req={ev.get('request_index')}`, "
                    f"`status={ev.get('status')}`, `error_code={ev.get('error_code')}`)"
                )
            app = turn.get("approval_diagnostics") or {}
            if isinstance(app, Mapping):
                pc = app.get("pending_card")
                if isinstance(pc, Mapping):
                    lines.append(
                        f"  - PendingCard (`card_ref={pc.get('card_ref')}`, `tool={pc.get('tool')}`, "
                        f"`call_ref={pc.get('call_ref')}`, `trigger_ref={pc.get('trigger_ref')}`)"
                    )
                for a in safe_seq(app.get("approvals")):
                    if isinstance(a, Mapping):
                        lines.append(
                            f"  - Approval (`card_ref={a.get('card_ref')}`, `tool={a.get('tool')}`, "
                            f"`status={a.get('status')}`, `call_ref={a.get('call_ref')}`, "
                            f"`trigger_ref={a.get('trigger_ref')}`)"
                        )
            diff = turn.get("db_diff") or {}
            if isinstance(diff, Mapping) and diff.get("status") == "computed":
                lines.append(
                    f"  - DB Diff: budget_changed={diff.get('budget_changed')} "
                    f"({diff.get('budget_before')}->{diff.get('budget_after')}), "
                    f"added_listings={len(safe_seq(diff.get('added_listings')))}, "
                    f"added_memories={len(safe_seq(diff.get('added_memories')))}"
                )
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _cleanup_partial_run(run_dir: Path, written_files: Sequence[Path]) -> None:
    for file_path in written_files:
        try:
            if file_path.exists() and not has_symlink_or_junction(file_path):
                file_path.unlink()
        except OSError:
            pass
    try:
        if run_dir.exists() and not has_symlink_or_junction(run_dir):
            run_dir.rmdir()
    except OSError:
        pass


def write_local_debug_run(
    captures: Sequence[LocalDebugCaseCapture],
    *,
    out_dir: Path,
) -> LocalDebugWriteResult:
    """Validate provenance and isolation paths, then write local debug artifacts."""
    try:
        exec_dirs = [
            c.provenance.verified_temp_dir
            for c in captures
            if verify_execution_provenance(c.provenance, expected_case=c.case)
            and c.provenance is not None
        ]
        debug_root, path_error = validate_local_debug_paths(
            out_dir=out_dir, execution_dirs=exec_dirs
        )
        if path_error is not None or debug_root is None:
            safe_reason = (
                path_error
                if path_error in _SAFE_WRITE_REASONS
                else "invalid_debug_root"
            )
            return LocalDebugWriteResult(generated=False, reason=safe_reason)

        built_entries: list[dict[str, Any]] = []
        skipped: list[tuple[str, str]] = []
        for capture in captures:
            entry, err = build_local_debug_case_entry(capture)
            if entry is not None:
                built_entries.append(entry)
            else:
                safe_case = capture.case if capture.case in CASES else "unknown_case"
                skipped.append(
                    (
                        safe_case,
                        safe_local_debug_reason(
                            err, fallback="unverified_execution_source"
                        ),
                    )
                )

        if not built_entries:
            primary_reason = (
                safe_local_debug_reason(
                    skipped[0][1], fallback="unverified_execution_source"
                )
                if skipped
                else "unverified_execution_source"
            )
            return LocalDebugWriteResult(
                generated=False,
                reason=primary_reason,
                skipped_cases=tuple(skipped),
            )

        run_id = (
            f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(6)}"
        )
        bundle = {
            "schema_version": "v2_local_debug_1",
            "run_id": run_id,
            "cases": built_entries,
        }
        all_secrets = tuple(
            s for c in captures for s in c.extra_secrets if isinstance(s, str)
        )
        all_raw_ids = tuple(
            r for c in captures for r in c.extra_raw_ids if isinstance(r, str)
        )
        scrubbed_bundle = _scrub_sensitive_leaves(
            bundle, extra_secrets=all_secrets, extra_raw_ids=all_raw_ids
        )
        json_text = json.dumps(scrubbed_bundle, ensure_ascii=False, indent=2)
        md_text = render_local_debug_markdown(scrubbed_bundle)

        debug_root.mkdir(parents=True, exist_ok=True)
        if has_symlink_or_junction(debug_root) or not debug_root.is_dir():
            return LocalDebugWriteResult(
                generated=False,
                reason="symlink_or_junction_blocked",
                skipped_cases=tuple(skipped),
            )
        run_dir = debug_root / run_id
        run_dir.mkdir(parents=False, exist_ok=False)
        if has_symlink_or_junction(run_dir) or not run_dir.is_dir():
            _cleanup_partial_run(run_dir, ())
            return LocalDebugWriteResult(
                generated=False,
                reason="symlink_or_junction_blocked",
                skipped_cases=tuple(skipped),
            )

        written_files: list[Path] = []
        try:
            for target_path, text in (
                (run_dir / "local_debug.json", json_text),
                (run_dir / "local_debug.md", md_text),
            ):
                with target_path.open("x", encoding="utf-8") as fh:
                    written_files.append(target_path)
                    fh.write(text)
        except OSError:
            _cleanup_partial_run(run_dir, written_files)
            return LocalDebugWriteResult(
                generated=False,
                reason="write_failed",
                skipped_cases=tuple(skipped),
            )

        return LocalDebugWriteResult(
            generated=True,
            reason=None,
            run_id=run_id,
            written_cases=tuple(str(item["case"]) for item in built_entries),
            skipped_cases=tuple(skipped),
        )
    except OSError:
        return LocalDebugWriteResult(generated=False, reason="write_failed")
    except Exception:
        return LocalDebugWriteResult(generated=False, reason="local_debug_error")
