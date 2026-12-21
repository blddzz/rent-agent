"""Sanitized evidence capture, closed-set parameter audit, and usage telemetry for V2 diagnostics."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from threading import Event
from time import perf_counter
from typing import Any

from app.agent_core.budget import estimate_input_tokens
from app.llm import (
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    ToolResultBlock,
)
from app.rental._district_data import DISTRICT_REFERENCE
from evals.v2_dialogue_offline import CASES, INPUTS
from evals.v2_dialogue_offline import OfflineModel as _TRUSTED_OFFLINE_MODEL

ALLOWED_TOOL_NAMES = frozenset(
    {
        "search_listings",
        "compare_listings",
        "rental_knowledge",
        "update_workspace_preferences",
        "record_workspace_memory",
        "save_external_candidate",
        "import_listing",
        "list_viewings",
        "manage_viewing",
    }
)

OFFLINE_FIXTURE_TITLES = frozenset(
    {
        "安静庭院",
        "武林路开间",
        "黄龙阁一居",
        "城北公寓",
        "超预算候选",
        "长租期候选",
        "异城候选",
        "江南长租公寓",
        "西兴里开间",
        "滨江春晓一居",
        "安静平台一居",
        "钱江苑一居",
        "手录庭院",
    }
)
OFFLINE_FIXTURE_CITIES = frozenset({"杭州", "上海"})
OFFLINE_FIXTURE_DESTINATIONS = frozenset({"杭州东站"})
OFFLINE_FIXTURE_MEMORIES = frozenset({"优先采光"})
OFFLINE_FIXTURE_SOURCE_TEXTS = frozenset(
    {"手录房源：手录庭院，杭州，月租3500，租期6个月"}
)
_DISTRICT_SUFFIX_RE = re.compile(
    r"(?:土家族苗族自治县|苗族土家族自治县|新区|区|县|市)$"
)
OFFLINE_FIXTURE_DISTRICTS = frozenset(
    {
        name
        for districts in DISTRICT_REFERENCE.values()
        for district in districts
        for name in (district, _DISTRICT_SUFFIX_RE.sub("", district))
        if name
    }
)
OFFLINE_FIXTURE_PROVIDERS = frozenset(
    {"guanyu", "fang", "wellcee", "anjuke", "beike", "lianjia"}
)
OFFLINE_FIXTURE_SORT_BY = frozenset({"rent_asc", "rent_desc", "default"})
OFFLINE_FIXTURE_SCOPES = frozenset({"workspace", "platform"})
OFFLINE_FIXTURE_CATEGORIES = frozenset(
    {"dealbreaker", "preference", "decision", "fact"}
)
OFFLINE_FIXTURE_VIEWING_OPS = frozenset({"create", "reschedule", "cancel"})
OFFLINE_FIXTURE_SOURCE_STATUSES = frozenset(
    {
        "ok",
        "error",
        "rate_limited",
        "timeout",
        "unavailable",
        "auth_required",
        "verification_required",
        "unsupported_city",
    }
)
OFFLINE_FIXTURE_EMPTY_REASONS = frozenset(
    {
        "no_source_records",
        "no_city_matches",
        "no_district_matches",
        "all_excluded",
        "all_off_market",
        "quote_conflict",
        "field_conflict",
        "over_budget",
        "lease_unconfirmed",
        "district_unconfirmed",
        "lease_too_short",
    }
)
ALLOWED_EXCLUSION_CODES = frozenset(
    {
        "excluded_by_request",
        "city_mismatch",
        "district_mismatch",
        "excluded_by_id",
        "wrong_city",
        "wrong_district",
        "dealbreaker_conflict",
        "off_market",
        "quote_conflict",
        "lease_conflict",
        "over_budget",
        "lease_too_short",
    }
)
ALLOWED_SEARCH_STATS_SCOPES = frozenset(
    {"full_source", "partial_source", "query_page", "partial_query_page"}
)
ALLOWED_SOURCE_FAILURE_CODES = frozenset(
    {
        "source_timeout",
        "source_auth_required",
        "source_verification_required",
        "source_city_unsupported",
        "source_disabled",
        "source_incomplete",
        "source_unavailable",
    }
)
ALLOWED_TOOL_ERROR_CODES = frozenset(
    {
        *ALLOWED_SOURCE_FAILURE_CODES,
        "invalid_arguments",
        "tool_error",
        "cancelled",
        "rejected",
    }
)
_SAFE_FIXTURE_STRINGS = (
    OFFLINE_FIXTURE_TITLES
    | OFFLINE_FIXTURE_CITIES
    | OFFLINE_FIXTURE_DESTINATIONS
    | OFFLINE_FIXTURE_DISTRICTS
    | OFFLINE_FIXTURE_MEMORIES
    | OFFLINE_FIXTURE_SOURCE_TEXTS
    | frozenset(x for seq in INPUTS.values() for x in seq)
)
_STOP_REASONS = frozenset({"stop", "tool_use", "length", "error", "cancelled"})
_SAFE_EXCEPTION_TYPES = frozenset(
    {
        "AssertionError",
        "DialogueTurnFailure",
        "IntentMatchError",
        "KeyError",
        "OSError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValueError",
    }
)

_SENSITIVE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sensitive_thinking",
        re.compile(
            r"<\s*/?\s*(?:thinking|thought)\b|ThinkingBlock|SECRET_IMPLICIT_THOUGHT",
            re.IGNORECASE,
        ),
    ),
    (
        "sensitive_credential",
        re.compile(
            r"(?:"
            r"\bsk-[A-Za-z0-9_-]{6,}\b|"
            r"\bBearer\s+[A-Za-z0-9._-]{4,}|"
            r"\bAIza[A-Za-z0-9_-]{10,}|"
            r"\bghp_[A-Za-z0-9]{10,}|"
            r"(?:api[_-]?key|password|passwd|secret|token)\s*[:=]\s*\S+|"
            r"https?://[^/\s:@]+:[^/\s@]+@"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "sensitive_url",
        re.compile(r"(?:https?|file|wss?|ftp)://\S+", re.IGNORECASE),
    ),
    (
        "sensitive_local_path",
        re.compile(
            r"(?:"
            r"[A-Za-z]:\\[^\s\"'<>]+|"
            r"/(?:Users|home|tmp|var|etc|opt|mnt|root)/[^\s\"'<>]+|"
            r"\\\\[^\s\\]+\\[^\s\"'<>]+|"
            r"\.(?:sqlite|env|scratch)\b"
            r")"
        ),
    ),
)


def detect_sensitive_reason(text: str) -> str | None:
    """Return a closed-set sensitive marker category if detected, else None."""
    for reason, pattern in _SENSITIVE_RULES:
        if pattern.search(text):
            return reason
    return None


def safe_exception_name(exc: BaseException) -> str:
    """Return a closed-set exception type name without exposing custom class names."""
    name = type(exc).__name__
    return name if name in _SAFE_EXCEPTION_TYPES else "Exception"


class IdAnonymizer:
    """Thread-safe scoped anonymizer mapping untrusted IDs to deterministic aliases."""

    def __init__(self, *, prefix: str = "id_ref") -> None:
        self._prefix = prefix
        self._lock = threading.Lock()
        self._mapping: dict[str, str] = {}

    def anonymize(self, raw_id: str) -> str:
        with self._lock:
            alias = self._mapping.get(raw_id)
            if alias is None:
                alias = f"{self._prefix}_{len(self._mapping) + 1}"
                self._mapping[raw_id] = alias
            return alias

    def snapshot(self) -> dict[str, str]:
        """Return a thread-safe shallow copy of the current ID mapping."""
        with self._lock:
            return dict(self._mapping)


def sanitize_reply_text(
    reply: object,
    *,
    is_offline_fixture_context: bool = True,
    trusted_replies: AbstractSet[str] | None = None,
) -> dict[str, Any]:
    """Provenance-first reply sanitizer; unverified free text is always hidden."""
    if not isinstance(reply, str):
        return {
            "status": "hidden",
            "redacted": True,
            "reason": "non_string_reply",
            "text": None,
            "char_length": 0,
        }
    if reply == "":
        return {
            "status": "empty_reply",
            "redacted": False,
            "reason": "empty_reply",
            "text": "",
            "char_length": 0,
        }
    sensitive_reason = detect_sensitive_reason(reply)
    if sensitive_reason is not None:
        return {
            "status": "hidden",
            "redacted": True,
            "reason": sensitive_reason,
            "text": None,
            "char_length": len(reply),
        }
    if (
        is_offline_fixture_context
        and trusted_replies is not None
        and reply in trusted_replies
    ):
        return {
            "status": "fixture_verified",
            "redacted": False,
            "reason": None,
            "text": reply,
            "char_length": len(reply),
        }
    return {
        "status": "hidden",
        "redacted": True,
        "reason": "unverified_free_text",
        "text": None,
        "char_length": len(reply),
    }


def sanitize_fixture_string(
    value: object,
    *,
    allowed: AbstractSet[str] = _SAFE_FIXTURE_STRINGS,
) -> tuple[str | None, str]:
    """Return (safe_value_or_none, status) without ever leaking unverified free text."""
    if not isinstance(value, str):
        return None, "invalid_type"
    sensitive_reason = detect_sensitive_reason(value)
    if sensitive_reason is not None:
        return "[REDACTED]", sensitive_reason
    if value in allowed:
        return value, "fixture_verified"
    return "[REDACTED]", "unverified_free_text"


def sanitize_anonymized_id(
    raw_id: object,
    *,
    anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str] = frozenset(),
    allow_int: bool = False,
) -> tuple[str | None, str]:
    """Anonymize an untrusted ID consistently while rejecting sensitive markers."""
    if allow_int and isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return anonymizer.anonymize(str(raw_id)), "anonymized"
    if not isinstance(raw_id, str) or not raw_id:
        return None, "invalid"
    sensitive_reason = detect_sensitive_reason(raw_id)
    if sensitive_reason is not None:
        return "[REDACTED]", sensitive_reason
    if raw_id in known_fixture_ids:
        return raw_id, "fixture_verified"
    return anonymizer.anonymize(raw_id), "anonymized_id"


def _sanitize_id_value(
    value: str,
    *,
    id_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str],
) -> tuple[str, str]:
    safe_val, status = sanitize_anonymized_id(
        value, anonymizer=id_anonymizer, known_fixture_ids=known_fixture_ids
    )
    return (safe_val if safe_val is not None else "[REDACTED]"), status


def _sanitize_call_id(
    raw_id: object,
    *,
    call_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> tuple[str | None, str]:
    safe_val, status = sanitize_anonymized_id(
        raw_id, anonymizer=call_anonymizer, known_fixture_ids=known_fixture_ids
    )
    if status == "fixture_verified":
        return safe_val, "known_fixture"
    if status == "anonymized_id":
        return safe_val, "anonymized"
    return safe_val, status


def sanitize_tool_name(name: object) -> str:
    if isinstance(name, str) and name in ALLOWED_TOOL_NAMES:
        return name
    return "unknown_tool"


@dataclass(frozen=True)
class _FieldSpec:
    kind: str  # str, int, bool, enum, enum_list, str_list, int_dict, object
    required: bool = False
    nullable: bool = True
    allowed_values: frozenset[str] | None = None
    min_value: int | None = None
    max_value: int | None = None
    nested_schema: dict[str, _FieldSpec] | None = None
    safe_literals: frozenset[str] = _SAFE_FIXTURE_STRINGS
    is_id: bool = False


_OVERRIDES_SCHEMA: dict[str, _FieldSpec] = {
    "city": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_CITIES),
    "max_monthly_rent_cny": _FieldSpec(kind="int", min_value=1),
    "lease_months": _FieldSpec(kind="int", min_value=1),
    "district": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_DISTRICTS),
    "district_max_rent_overrides": _FieldSpec(kind="int_dict", min_value=1),
    "exclude_ids": _FieldSpec(kind="str_list", nullable=False, is_id=True),
    "destination_address": _FieldSpec(
        kind="str", safe_literals=OFFLINE_FIXTURE_DESTINATIONS
    ),
}

_EXTRACTED_LISTING_SCHEMA: dict[str, _FieldSpec] = {
    "title": _FieldSpec(
        kind="str", required=True, nullable=False, safe_literals=OFFLINE_FIXTURE_TITLES
    ),
    "city": _FieldSpec(
        kind="str", required=True, nullable=False, safe_literals=OFFLINE_FIXTURE_CITIES
    ),
    "monthly_rent_cny": _FieldSpec(
        kind="int", required=True, nullable=False, min_value=1
    ),
    "district": _FieldSpec(kind="str"),
    "layout": _FieldSpec(kind="str"),
    "area_sqm": _FieldSpec(kind="int", min_value=1, max_value=65_535),
    "min_lease_months": _FieldSpec(kind="int", min_value=1, max_value=65_535),
    "address": _FieldSpec(kind="str"),
    "monthly_management_fee_cny": _FieldSpec(kind="int", min_value=0),
    "agency_fee_cny": _FieldSpec(kind="int", min_value=0),
    "deposit_cny": _FieldSpec(kind="int", min_value=0),
}

_VIEWING_SLOT_SCHEMA: dict[str, _FieldSpec] = {
    "starts_at": _FieldSpec(kind="str", required=True, nullable=False),
    "ends_at": _FieldSpec(kind="str", required=True, nullable=False),
    "travel_buffer_minutes": _FieldSpec(
        kind="int", nullable=False, min_value=1, max_value=1440
    ),
}

_TOOL_SCHEMAS: dict[str, dict[str, _FieldSpec]] = {
    "search_listings": {
        "scope": _FieldSpec(
            kind="enum",
            required=True,
            nullable=False,
            allowed_values=OFFLINE_FIXTURE_SCOPES,
        ),
        "city": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_CITIES),
        "max_monthly_rent_cny": _FieldSpec(kind="int", min_value=1),
        "lease_months": _FieldSpec(kind="int", min_value=1),
        "district": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_DISTRICTS),
        "district_max_rent_overrides": _FieldSpec(kind="int_dict", min_value=1),
        "keyword": _FieldSpec(kind="str"),
        "exclude_ids": _FieldSpec(kind="str_list", nullable=False, is_id=True),
        "sort_by": _FieldSpec(
            kind="enum", nullable=False, allowed_values=OFFLINE_FIXTURE_SORT_BY
        ),
        "page": _FieldSpec(kind="int", nullable=False, min_value=1, max_value=5),
        "page_size": _FieldSpec(kind="int", nullable=False, min_value=1, max_value=50),
        "providers": _FieldSpec(
            kind="enum_list", allowed_values=OFFLINE_FIXTURE_PROVIDERS
        ),
        "destination_address": _FieldSpec(
            kind="str", safe_literals=OFFLINE_FIXTURE_DESTINATIONS
        ),
        "skip_district_priority": _FieldSpec(kind="bool", nullable=False),
        "refresh": _FieldSpec(kind="bool", nullable=False),
    },
    "compare_listings": {
        "scope": _FieldSpec(
            kind="enum", nullable=False, allowed_values=OFFLINE_FIXTURE_SCOPES
        ),
        "listing_ids": _FieldSpec(kind="str_list", is_id=True),
        "snapshot_ids": _FieldSpec(kind="str_list", is_id=True),
        "overrides": _FieldSpec(kind="object", nested_schema=_OVERRIDES_SCHEMA),
        "force_refresh": _FieldSpec(kind="bool", nullable=False),
        "page": _FieldSpec(kind="int", nullable=False, min_value=1),
        "page_size": _FieldSpec(kind="int", nullable=False, min_value=1, max_value=50),
    },
    "rental_knowledge": {
        "question": _FieldSpec(kind="str", required=True, nullable=False),
        "region": _FieldSpec(kind="str"),
    },
    "update_workspace_preferences": {
        "city": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_CITIES),
        "max_monthly_rent_cny": _FieldSpec(kind="int", min_value=1),
        "lease_months": _FieldSpec(kind="int", min_value=1),
        "destination_address": _FieldSpec(
            kind="str", safe_literals=OFFLINE_FIXTURE_DESTINATIONS
        ),
        "preferences_text": _FieldSpec(kind="str", nullable=False),
    },
    "record_workspace_memory": {
        "content": _FieldSpec(
            kind="str",
            required=True,
            nullable=False,
            safe_literals=OFFLINE_FIXTURE_MEMORIES,
        ),
        "category": _FieldSpec(
            kind="enum", nullable=False, allowed_values=OFFLINE_FIXTURE_CATEGORIES
        ),
        "pinned": _FieldSpec(kind="bool", nullable=False),
    },
    "save_external_candidate": {
        "snapshot_ids": _FieldSpec(
            kind="str_list", required=True, nullable=False, is_id=True
        ),
    },
    "import_listing": {
        "source_text": _FieldSpec(
            kind="str",
            required=True,
            nullable=False,
            safe_literals=OFFLINE_FIXTURE_SOURCE_TEXTS,
        ),
        "extracted": _FieldSpec(
            kind="object",
            required=True,
            nullable=False,
            nested_schema=_EXTRACTED_LISTING_SCHEMA,
        ),
    },
    "list_viewings": {},
    "manage_viewing": {
        "operation": _FieldSpec(
            kind="enum",
            required=True,
            nullable=False,
            allowed_values=OFFLINE_FIXTURE_VIEWING_OPS,
        ),
        "listing_ref": _FieldSpec(kind="str", safe_literals=OFFLINE_FIXTURE_TITLES),
        "appointment_id": _FieldSpec(kind="str", is_id=True),
        "slot": _FieldSpec(kind="object", nested_schema=_VIEWING_SLOT_SCHEMA),
    },
}


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _audit_object(
    schema: dict[str, _FieldSpec],
    raw_args: object,
    *,
    id_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str],
) -> dict[str, Any]:
    if not isinstance(raw_args, Mapping):
        return {
            "closed_set_valid": False,
            "known_fields": [],
            "unknown_fields": [],
            "unknown_field_count": 0,
            "missing_required": [k for k, spec in schema.items() if spec.required],
            "type_errors": ["<root>"],
            "enum_errors": [],
            "range_errors": [],
            "per_field": {},
        }

    unknown_fields: list[str] = []
    unknown_field_count = 0
    known_fields: list[str] = []
    type_errors: list[str] = []
    enum_errors: list[str] = []
    range_errors: list[str] = []
    per_field: dict[str, dict[str, Any]] = {}

    for key, val in raw_args.items():
        if not isinstance(key, str) or key not in schema:
            unknown_fields.append("<unknown_field>")
            unknown_field_count += 1
            continue
        key_str = key
        known_fields.append(key_str)
        spec = schema[key_str]
        if val is None:
            if not spec.nullable:
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_null", "value": None}
            else:
                per_field[key_str] = {"status": "explicit_null", "value": None}
            continue

        if spec.kind == "bool":
            if not isinstance(val, bool):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            else:
                per_field[key_str] = {"status": "valid_bool", "value": val}
        elif spec.kind == "int":
            if not _is_strict_int(val):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            else:
                assert isinstance(val, int)
                out_of_range = (
                    spec.min_value is not None and val < spec.min_value
                ) or (spec.max_value is not None and val > spec.max_value)
                if out_of_range:
                    range_errors.append(key_str)
                    per_field[key_str] = {"status": "out_of_range", "value": val}
                else:
                    per_field[key_str] = {"status": "valid_int", "value": val}
        elif spec.kind == "enum":
            if not isinstance(val, str):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            elif spec.allowed_values is not None and val not in spec.allowed_values:
                enum_errors.append(key_str)
                per_field[key_str] = {
                    "status": "invalid_enum",
                    "value": "[REDACTED]",
                    "value_redacted": True,
                }
            else:
                per_field[key_str] = {"status": "valid_enum", "value": val}
        elif spec.kind == "enum_list":
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            elif spec.allowed_values is not None and any(
                x not in spec.allowed_values for x in val
            ):
                enum_errors.append(key_str)
                per_field[key_str] = {
                    "status": "invalid_enum",
                    "valid_items": [x for x in val if x in spec.allowed_values],
                    "invalid_item_count": sum(
                        1 for x in val if x not in spec.allowed_values
                    ),
                }
            else:
                per_field[key_str] = {"status": "valid_enum_list", "value": list(val)}
        elif spec.kind == "str":
            if not isinstance(val, str):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            elif spec.is_id:
                safe_val, vstatus = _sanitize_id_value(
                    val,
                    id_anonymizer=id_anonymizer,
                    known_fixture_ids=known_fixture_ids,
                )
                per_field[key_str] = {
                    "status": vstatus,
                    "value": safe_val,
                    "value_redacted": vstatus != "fixture_verified",
                    "char_length": len(val),
                }
            else:
                safe_val, vstatus = sanitize_fixture_string(
                    val,
                    allowed=spec.safe_literals,
                )
                per_field[key_str] = {
                    "status": vstatus,
                    "value": safe_val,
                    "value_redacted": safe_val == "[REDACTED]",
                    "char_length": len(val),
                }
        elif spec.kind == "str_list":
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            elif spec.is_id:
                sanitized_items = [
                    _sanitize_id_value(
                        x,
                        id_anonymizer=id_anonymizer,
                        known_fixture_ids=known_fixture_ids,
                    )
                    for x in val
                ]
                anonymized_count = sum(
                    1 for _, st in sanitized_items if st == "anonymized_id"
                )
                redacted_count = sum(
                    1 for _, st in sanitized_items if st != "fixture_verified"
                )
                per_field[key_str] = {
                    "status": (
                        "anonymized_id_list" if anonymized_count else "valid_str_list"
                    ),
                    "count": len(val),
                    "items": [item for item, _ in sanitized_items],
                    "anonymized_count": anonymized_count,
                    "redacted_count": redacted_count,
                }
            else:
                sanitized_items = [
                    sanitize_fixture_string(x, allowed=spec.safe_literals) for x in val
                ]
                per_field[key_str] = {
                    "status": "valid_str_list",
                    "count": len(val),
                    "items": [item for item, _ in sanitized_items],
                    "redacted_count": sum(
                        1 for item, _ in sanitized_items if item == "[REDACTED]"
                    ),
                }
        elif spec.kind == "int_dict":
            if not isinstance(val, Mapping) or any(
                not isinstance(k, str) or not _is_strict_int(v) for k, v in val.items()
            ):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            else:
                out_of_range = any(
                    spec.min_value is not None and int(v) < spec.min_value
                    for v in val.values()
                )
                if out_of_range:
                    range_errors.append(key_str)
                sanitized_entries: dict[str, int] = {}
                for raw_k, raw_v in val.items():
                    safe_k, _ = sanitize_fixture_string(
                        raw_k, allowed=OFFLINE_FIXTURE_DISTRICTS
                    )
                    key_label = safe_k if safe_k is not None else "[REDACTED]"
                    if key_label == "[REDACTED]" and key_label in sanitized_entries:
                        key_label = f"[REDACTED]_{len(sanitized_entries) + 1}"
                    sanitized_entries[key_label] = int(raw_v)
                per_field[key_str] = {
                    "status": "out_of_range" if out_of_range else "valid_int_dict",
                    "entry_count": len(val),
                    "entries": sanitized_entries,
                }
        elif spec.kind == "object":
            if not isinstance(val, Mapping):
                type_errors.append(key_str)
                per_field[key_str] = {"status": "invalid_type"}
            elif spec.nested_schema is not None:
                nested = _audit_object(
                    spec.nested_schema,
                    val,
                    id_anonymizer=id_anonymizer,
                    known_fixture_ids=known_fixture_ids,
                )
                if nested["unknown_fields"]:
                    unknown_fields.extend(
                        f"{key_str}.{f}" for f in nested["unknown_fields"]
                    )
                unknown_field_count += int(nested["unknown_field_count"])
                if nested["type_errors"]:
                    type_errors.extend(f"{key_str}.{f}" for f in nested["type_errors"])
                if nested["enum_errors"]:
                    enum_errors.extend(f"{key_str}.{f}" for f in nested["enum_errors"])
                if nested["range_errors"]:
                    range_errors.extend(
                        f"{key_str}.{f}" for f in nested["range_errors"]
                    )
                per_field[key_str] = {"status": "nested_object", **nested}

    missing_required = [
        k for k, spec in schema.items() if spec.required and k not in raw_args
    ]
    closed_set_valid = not (
        unknown_field_count
        or missing_required
        or type_errors
        or enum_errors
        or range_errors
    )
    return {
        "closed_set_valid": closed_set_valid,
        "known_fields": known_fields,
        "unknown_fields": unknown_fields,
        "unknown_field_count": unknown_field_count,
        "missing_required": missing_required,
        "type_errors": type_errors,
        "enum_errors": enum_errors,
        "range_errors": range_errors,
        "per_field": per_field,
    }


def audit_tool_arguments(
    tool_name: object,
    raw_args: object,
    *,
    id_anonymizer: IdAnonymizer | None = None,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> dict[str, Any]:
    """Audit tool arguments field-by-field against a closed schema without leaking strings."""
    safe_tool = sanitize_tool_name(tool_name)
    if safe_tool == "unknown_tool":
        return {
            "tool": "unknown_tool",
            "closed_set_valid": False,
            "known_fields": [],
            "unknown_fields": [],
            "unknown_field_count": 0,
            "missing_required": [],
            "type_errors": [],
            "enum_errors": [],
            "range_errors": [],
            "per_field": {},
            "reason": "unknown_tool",
        }
    schema = _TOOL_SCHEMAS[safe_tool]
    active_anonymizer = id_anonymizer or IdAnonymizer(prefix="id_ref")
    audited = _audit_object(
        schema,
        raw_args,
        id_anonymizer=active_anonymizer,
        known_fixture_ids=known_fixture_ids,
    )
    return {"tool": safe_tool, **audited}


def evaluate_platform_providers(
    *,
    requested_providers: Sequence[str] | None,
    executed_providers: Sequence[str] | None,
    source_statuses: Sequence[Mapping[str, Any]] | None,
    expected_providers: Sequence[str] | None,
    request_unmapped: bool = False,
) -> dict[str, Any]:
    """Evaluate real external platform `providers` independently from `skip_district_priority`."""
    safe_req = (
        [p for p in requested_providers if p in OFFLINE_FIXTURE_PROVIDERS]
        if isinstance(requested_providers, Sequence)
        and not isinstance(requested_providers, (str, bytes))
        else None
    )
    safe_exec = (
        [p for p in executed_providers if p in OFFLINE_FIXTURE_PROVIDERS]
        if isinstance(executed_providers, Sequence)
        and not isinstance(executed_providers, (str, bytes))
        else None
    )
    safe_exp = (
        [p for p in expected_providers if p in OFFLINE_FIXTURE_PROVIDERS]
        if isinstance(expected_providers, Sequence)
        and not isinstance(expected_providers, (str, bytes))
        else None
    )
    safe_statuses = [
        {
            "provider": (
                st.get("provider")
                if st.get("provider") in OFFLINE_FIXTURE_PROVIDERS
                else "unknown_provider"
            ),
            "status": str(st.get("status"))
            if st.get("status") in OFFLINE_FIXTURE_SOURCE_STATUSES
            else "unknown",
        }
        for st in (source_statuses or ())
        if isinstance(st, Mapping)
    ]
    reported_providers = {
        st["provider"]
        for st in safe_statuses
        if st["provider"] in OFFLINE_FIXTURE_PROVIDERS
    }
    expected_health_providers = set(safe_exec or ())
    if not safe_statuses:
        source_health_verdict = {
            "status": "missing_evidence",
            "mismatch_reasons": ["missing_source_health_evidence"],
        }
    elif any(st["status"] not in ("ok", "unknown") for st in safe_statuses):
        source_health_verdict = {
            "status": "mismatched",
            "mismatch_reasons": ["source_status_not_ok"],
        }
    elif (
        any(st["status"] == "unknown" for st in safe_statuses)
        or any(st["provider"] == "unknown_provider" for st in safe_statuses)
        or not expected_health_providers.issubset(reported_providers)
    ):
        source_health_verdict = {
            "status": "missing_evidence",
            "mismatch_reasons": ["incomplete_source_health_evidence"],
        }
    else:
        source_health_verdict = {"status": "matched", "mismatch_reasons": []}

    if request_unmapped:
        return {
            "status": "missing_evidence",
            "selection_verdict": {
                "status": "missing_evidence",
                "mismatch_reasons": ["unmapped_platform_request_evidence"],
            },
            "requested": None,
            "executed": safe_exec,
            "expected": safe_exp,
            "source_statuses": safe_statuses,
            "source_health_verdict": source_health_verdict,
            "mismatch_reasons": ["unmapped_platform_request_evidence"],
        }

    if executed_providers is None and requested_providers is None and not safe_statuses:
        return {
            "status": "missing_evidence",
            "selection_verdict": {
                "status": "missing_evidence",
                "mismatch_reasons": ["missing_platform_provider_evidence"],
            },
            "requested": safe_req,
            "executed": safe_exec,
            "expected": safe_exp,
            "source_statuses": safe_statuses,
            "source_health_verdict": source_health_verdict,
            "mismatch_reasons": ["missing_platform_provider_evidence"],
        }

    mismatch_reasons: list[str] = []
    if (
        isinstance(requested_providers, Sequence)
        and not isinstance(requested_providers, (str, bytes))
        and any(p not in OFFLINE_FIXTURE_PROVIDERS for p in requested_providers)
    ):
        mismatch_reasons.append("invalid_provider_in_request")
    if safe_exp is not None:
        if safe_exec != safe_exp:
            mismatch_reasons.append("executed_providers_mismatch")
        if safe_req != safe_exp:
            mismatch_reasons.append("requested_providers_mismatch")
    elif safe_req is not None and safe_exec != safe_req:
        mismatch_reasons.append("executed_providers_mismatch")
    selection_verdict = {
        "status": "mismatched" if mismatch_reasons else "matched",
        "mismatch_reasons": list(mismatch_reasons),
    }
    if source_health_verdict["status"] == "mismatched":
        mismatch_reasons.append("source_status_not_ok")
    return {
        "status": "matched" if not mismatch_reasons else "mismatched",
        "selection_verdict": selection_verdict,
        "requested": safe_req,
        "executed": safe_exec,
        "expected": safe_exp,
        "source_statuses": safe_statuses,
        "source_health_verdict": source_health_verdict,
        "mismatch_reasons": mismatch_reasons,
    }


def evaluate_skip_district_priority(
    *,
    requested_value: bool | None,
    executed_value: bool | None,
    expected_value: bool,
    request_unmapped: bool = False,
) -> dict[str, Any]:
    """Evaluate city-wide `skip_district_priority` independently from `providers`."""
    if request_unmapped:
        return {
            "status": "missing_evidence",
            "requested": None,
            "executed": executed_value,
            "expected": expected_value,
            "mismatch_reasons": ["unmapped_platform_request_evidence"],
        }
    if executed_value is None and requested_value is None:
        return {
            "status": "missing_evidence",
            "requested": None,
            "executed": None,
            "expected": expected_value,
            "mismatch_reasons": ["missing_skip_district_priority_evidence"],
        }

    mismatch_reasons: list[str] = []
    if executed_value is None:
        mismatch_reasons.append("missing_executed_flag")
    elif not isinstance(executed_value, bool) or executed_value != expected_value:
        mismatch_reasons.append("executed_flag_mismatch")

    effective_requested = False if requested_value is None else requested_value
    if (
        not isinstance(effective_requested, bool)
        or effective_requested != expected_value
    ):
        mismatch_reasons.append("requested_flag_mismatch")

    return {
        "status": "matched" if not mismatch_reasons else "mismatched",
        "requested": requested_value,
        "executed": executed_value,
        "expected": expected_value,
        "mismatch_reasons": mismatch_reasons,
    }


def _safe_search_item_ref(
    item: object,
    *,
    id_anonymizer: IdAnonymizer | None,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> dict[str, Any] | None:
    if not isinstance(item, Mapping):
        return None
    active_anon = id_anonymizer or IdAnonymizer(prefix="id_ref")
    raw_id = item.get("id")
    raw_snap = item.get("snapshot_id")
    id_ref, _ = sanitize_anonymized_id(
        raw_id, anonymizer=active_anon, known_fixture_ids=known_fixture_ids
    )
    snap_ref, _ = sanitize_anonymized_id(
        raw_snap, anonymizer=active_anon, known_fixture_ids=known_fixture_ids
    )
    title_val, title_status = sanitize_fixture_string(
        item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
    )
    raw_reasons = item.get("exclusion_reasons")
    reason_codes: list[str] = []
    if isinstance(raw_reasons, Sequence) and not isinstance(raw_reasons, (str, bytes)):
        for r in raw_reasons:
            if isinstance(r, Mapping):
                code = r.get("code")
                if isinstance(code, str) and code in ALLOWED_EXCLUSION_CODES:
                    reason_codes.append(code)
    return {
        "id_ref": id_ref,
        "snapshot_ref": snap_ref,
        "title": title_val if title_status == "fixture_verified" else "[REDACTED]",
        "title_status": title_status,
        "exclusion_reasons": reason_codes,
    }


def analyze_candidate_sets(
    *,
    scope: str | None,
    matches: Sequence[object] | None,
    pending: Sequence[object] | None,
    empty_reason: object,
    stats: Mapping[str, Any] | None,
    excluded_count: int | None = None,
    excluded_items: Sequence[object] | None = None,
    exclude_ids_applied: Sequence[object] | None = None,
    match_items: Sequence[object] | None = None,
    pending_items: Sequence[object] | None = None,
    id_anonymizer: IdAnonymizer | None = None,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> dict[str, Any]:
    """Analyze candidate match/pending/excluded sets and empty-set basis without guessing."""
    safe_scope = scope if scope in OFFLINE_FIXTURE_SCOPES else "unknown"
    safe_matches: list[str] = []
    redacted_match_titles = 0
    for title in matches or ():
        val, status = sanitize_fixture_string(title, allowed=OFFLINE_FIXTURE_TITLES)
        if status == "fixture_verified" and val is not None:
            safe_matches.append(val)
        else:
            redacted_match_titles += 1
            safe_matches.append("[REDACTED]")

    safe_pending: list[str] = []
    redacted_pending_titles = 0
    for title in pending or ():
        val, status = sanitize_fixture_string(title, allowed=OFFLINE_FIXTURE_TITLES)
        if status == "fixture_verified" and val is not None:
            safe_pending.append(val)
        else:
            redacted_pending_titles += 1
            safe_pending.append("[REDACTED]")

    active_anon = id_anonymizer or IdAnonymizer(prefix="id_ref")
    match_refs = [
        ref
        for item in (match_items or ())
        if (
            ref := _safe_search_item_ref(
                item, id_anonymizer=active_anon, known_fixture_ids=known_fixture_ids
            )
        )
        is not None
    ]
    pending_refs = [
        ref
        for item in (pending_items or ())
        if (
            ref := _safe_search_item_ref(
                item, id_anonymizer=active_anon, known_fixture_ids=known_fixture_ids
            )
        )
        is not None
    ]
    safe_excluded_items = [
        ref
        for item in (excluded_items or ())
        if (
            ref := _safe_search_item_ref(
                item, id_anonymizer=active_anon, known_fixture_ids=known_fixture_ids
            )
        )
        is not None
    ]
    safe_exclude_ids: list[str] = []
    for raw_ex_id in exclude_ids_applied or ():
        ex_ref, _ = sanitize_anonymized_id(
            raw_ex_id, anonymizer=active_anon, known_fixture_ids=known_fixture_ids
        )
        if ex_ref is not None:
            safe_exclude_ids.append(ex_ref)

    missing_fields: list[str] = []
    resolved_excluded = excluded_count
    if resolved_excluded is None and isinstance(stats, Mapping):
        raw_ex = stats.get("excluded_count")
        if _is_strict_int(raw_ex):
            resolved_excluded = raw_ex
    if stats is None:
        missing_fields.append("stats")
    if resolved_excluded is None:
        missing_fields.append("excluded_count")

    safe_empty_reason = (
        empty_reason if empty_reason in OFFLINE_FIXTURE_EMPTY_REASONS else None
    )
    if len(safe_matches) > 0:
        empty_basis_status = "non_empty"
    elif safe_empty_reason is not None:
        empty_basis_status = "explicit_empty_reason"
    else:
        empty_basis_status = "missing"
        missing_fields.append("empty_reason")

    pending_basis_status = (
        "non_empty"
        if len(safe_pending) > 0
        else ("explicit_empty_pending" if stats is not None else "missing_stats")
    )

    if len(safe_matches) > 0:
        dedup_basis_status = "not_empty"
    elif safe_empty_reason == "all_excluded":
        has_excluded_evidence = (
            resolved_excluded is not None
            and resolved_excluded > 0
            and (
                bool(safe_excluded_items) or len(safe_exclude_ids) >= resolved_excluded
            )
        )
        dedup_basis_status = (
            "verified_all_excluded"
            if has_excluded_evidence
            else "insufficient_dedup_evidence"
        )
    elif safe_exclude_ids and (
        safe_empty_reason is None or stats is None or resolved_excluded is None
    ):
        dedup_basis_status = "insufficient_dedup_evidence"
    elif safe_empty_reason is not None:
        dedup_basis_status = "explicit_non_dedup_empty_reason"
    else:
        dedup_basis_status = "missing_empty_reason"

    page = (
        stats.get("page")
        if isinstance(stats, Mapping) and _is_strict_int(stats.get("page"))
        else None
    )
    page_size = (
        stats.get("page_size")
        if isinstance(stats, Mapping) and _is_strict_int(stats.get("page_size"))
        else None
    )
    has_more = (
        bool(stats.get("has_more"))
        if isinstance(stats, Mapping) and isinstance(stats.get("has_more"), bool)
        else None
    )
    stats_scope = (
        stats.get("stats_scope")
        if isinstance(stats, Mapping)
        and stats.get("stats_scope") in ALLOWED_SEARCH_STATS_SCOPES
        else None
    )
    display_scope = (
        stats.get("display_scope")
        if isinstance(stats, Mapping)
        and stats.get("display_scope")
        in ("all", "page", "query_page", "query_page_slice")
        else None
    )

    return {
        "scope": safe_scope,
        "match_count": len(safe_matches),
        "matches": safe_matches,
        "match_refs": match_refs,
        "redacted_match_titles": redacted_match_titles,
        "pending_count": len(safe_pending),
        "pending": safe_pending,
        "pending_refs": pending_refs,
        "redacted_pending_titles": redacted_pending_titles,
        "excluded_count": resolved_excluded,
        "excluded_items": safe_excluded_items,
        "exclude_ids_applied": safe_exclude_ids,
        "page": page,
        "page_size": page_size,
        "has_more": has_more,
        "stats_scope": stats_scope,
        "display_scope": display_scope,
        "empty_reason": safe_empty_reason,
        "empty_basis_status": empty_basis_status,
        "pending_basis_status": pending_basis_status,
        "dedup_basis_status": dedup_basis_status,
        "missing_fields": missing_fields,
    }


def _classify_provider_model(
    provider_model: str | None, *, is_offline_fixture: bool
) -> str:
    if provider_model == "offline" or is_offline_fixture:
        return "offline_fixture"
    if isinstance(provider_model, str) and provider_model.strip():
        return "configured_model"
    return "unknown"


def _build_usage_record(
    usage: TokenUsage | None,
    *,
    provider_model: str | None,
    is_offline_fixture: bool,
) -> dict[str, Any]:
    """Build per-request token usage strictly distinguishing reported/simulated/missing."""
    if usage is None:
        return {
            "status": "missing",
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
            "cache_read_status": "missing",
            "cache_write_status": "missing",
            "cache_status": "missing",
        }
    base_status = (
        "simulated"
        if (provider_model == "offline" or is_offline_fixture)
        else "reported"
    )
    cache_read_status = (
        base_status if usage.cache_read_tokens is not None else "missing"
    )
    cache_write_status = (
        base_status if usage.cache_write_tokens is not None else "missing"
    )
    if usage.cache_read_tokens is not None and usage.cache_write_tokens is not None:
        cache_status = base_status
    elif usage.cache_read_tokens is not None or usage.cache_write_tokens is not None:
        cache_status = "partial"
    else:
        cache_status = "missing"
    return {
        "status": base_status,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cache_read_status": cache_read_status,
        "cache_write_status": cache_write_status,
        "cache_status": cache_status,
    }


def _extract_request_volumes(
    request: ModelRequest,
    *,
    call_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str],
) -> dict[str, Any]:
    all_tool_results: list[ToolResultBlock] = []
    latest_tool_results: list[ToolResultBlock] = []
    seen_non_tool_since_end = False

    request_chars = 0
    request_bytes = 0
    for message in request.messages:
        for block in message.content:
            if isinstance(block, (TextBlock, ThinkingBlock)):
                request_chars += len(block.text)
                request_bytes += len(block.text.encode("utf-8"))
            elif isinstance(block, ToolCallBlock):
                serialized = json.dumps(block.arguments, ensure_ascii=False)
                request_chars += len(block.name) + len(serialized)
                request_bytes += len(block.name.encode("utf-8")) + len(
                    serialized.encode("utf-8")
                )
            elif isinstance(block, ToolResultBlock):
                all_tool_results.append(block)
                request_chars += len(block.content)
                request_bytes += len(block.content.encode("utf-8"))

    for message in reversed(request.messages):
        if message.role == "tool":
            for block in reversed(message.content):
                if isinstance(block, ToolResultBlock):
                    latest_tool_results.append(block)
        else:
            # Stop collecting contiguous latest tool results when reaching assistant/user turn.
            if not (
                message.role == "user"
                and any(
                    isinstance(b, TextBlock) and b.text.startswith("【最新动态工作区】")
                    for b in message.content
                )
            ):
                seen_non_tool_since_end = True
        if seen_non_tool_since_end:
            break
    latest_tool_results.reverse()

    per_tool_results: list[dict[str, Any]] = [
        {
            "tool": sanitize_tool_name(block.name),
            "call_ref": _sanitize_call_id(
                block.tool_call_id,
                call_anonymizer=call_anonymizer,
                known_fixture_ids=known_fixture_ids,
            )[0],
            "chars": len(block.content),
            "bytes": len(block.content.encode("utf-8")),
            "is_error": bool(block.is_error),
        }
        for block in latest_tool_results
    ]
    total_tool_chars = sum(len(b.content) for b in all_tool_results)
    total_tool_bytes = sum(len(b.content.encode("utf-8")) for b in all_tool_results)
    latest_chars = sum(len(block.content) for block in latest_tool_results)
    latest_bytes = sum(
        len(block.content.encode("utf-8")) for block in latest_tool_results
    )

    estimated_tokens = estimate_input_tokens(request)
    latest_search_obs = _extract_search_observations_from_blocks(
        latest_tool_results,
        call_anonymizer=call_anonymizer,
        known_fixture_ids=known_fixture_ids,
    )
    return {
        "request_volume": {
            "message_count": len(request.messages),
            "tool_definition_count": len(request.tools),
            "request_chars": request_chars,
            "request_bytes": request_bytes,
            "estimated_input_tokens": estimated_tokens,
            "estimated_input_tokens_status": "estimated",
        },
        "tool_result_volume": {
            "tool_result_count": len(all_tool_results),
            "tool_result_chars": total_tool_chars,
            "tool_result_bytes": total_tool_bytes,
            "latest_tool_result_count": len(latest_tool_results),
            "latest_tool_result_chars": latest_chars,
            "latest_tool_result_bytes": latest_bytes,
            "per_tool_results": per_tool_results,
        },
        "latest_search_observations": latest_search_obs,
    }


def _extract_search_observations_from_blocks(
    blocks: Sequence[ToolResultBlock],
    *,
    call_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Extract closed-set search facts from ToolResultBlocks without leaking raw text."""
    observations: list[dict[str, Any]] = []
    for block in blocks:
        if block.name != "search_listings" or block.is_error:
            continue
        try:
            payload = json.loads(block.content)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, Mapping):
            continue
        if payload.get("status") == "skipped" or payload.get("executed") is False:
            continue
        raw_stats = payload.get("stats")
        stats: dict[str, Any] | None = None
        if isinstance(raw_stats, Mapping):
            stats = {}
            for key in (
                "matched_count",
                "pending_count",
                "excluded_count",
                "total_candidates_scanned",
                "page",
                "page_size",
            ):
                val = raw_stats.get(key)
                if _is_strict_int(val):
                    stats[key] = val
            if isinstance(raw_stats.get("has_more"), bool):
                stats["has_more"] = raw_stats["has_more"]
            if raw_stats.get("stats_scope") in ALLOWED_SEARCH_STATS_SCOPES:
                stats["stats_scope"] = raw_stats["stats_scope"]
            if raw_stats.get("display_scope") in (
                "all",
                "page",
                "query_page",
                "query_page_slice",
            ):
                stats["display_scope"] = raw_stats["display_scope"]
        raw_excluded = payload.get("excluded")
        excluded_count = (
            len(raw_excluded) if isinstance(raw_excluded, Sequence) else None
        )
        call_ref, call_status = _sanitize_call_id(
            block.tool_call_id,
            call_anonymizer=call_anonymizer,
            known_fixture_ids=known_fixture_ids,
        )
        observations.append(
            {
                "tool_call_ref": call_ref,
                "tool_call_id_status": call_status,
                "scope": payload.get("scope")
                if payload.get("scope") in OFFLINE_FIXTURE_SCOPES
                else "unknown",
                "empty_reason": payload.get("empty_reason")
                if payload.get("empty_reason") in OFFLINE_FIXTURE_EMPTY_REASONS
                else None,
                "partial": bool(payload.get("partial", False)),
                "stats": stats,
                "excluded_count": excluded_count,
                "matches_titles": [
                    sanitize_fixture_string(
                        item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
                    )[0]
                    for item in (payload.get("matches") or ())
                    if isinstance(item, Mapping)
                ],
                "pending_titles": [
                    sanitize_fixture_string(
                        item.get("title"), allowed=OFFLINE_FIXTURE_TITLES
                    )[0]
                    for item in (payload.get("pending_confirmation") or ())
                    if isinstance(item, Mapping)
                ],
            }
        )
    return observations


def _extract_structured_search_observations(
    request: ModelRequest,
    *,
    call_anonymizer: IdAnonymizer,
    known_fixture_ids: AbstractSet[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Extract only closed-set search facts from ToolResultBlocks without raw content."""
    blocks = [
        block
        for message in request.messages
        if message.role == "tool"
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    return _extract_search_observations_from_blocks(
        blocks,
        call_anonymizer=call_anonymizer,
        known_fixture_ids=known_fixture_ids,
    )


class ObservedModelProvider:
    """Thread-safe ModelProvider proxy observing stream/generate without double-counting."""

    def __init__(
        self,
        inner: ModelProvider,
        *,
        is_offline_fixture: bool = True,
        id_anonymizer: IdAnonymizer | None = None,
        call_anonymizer: IdAnonymizer | None = None,
        known_fixture_ids: AbstractSet[str] = frozenset(),
    ) -> None:
        self._inner = inner
        self._is_offline_fixture = is_offline_fixture
        self.id_anonymizer = id_anonymizer or IdAnonymizer(prefix="id_ref")
        self.call_anonymizer = call_anonymizer or IdAnonymizer(prefix="call_ref")
        self._known_fixture_ids = frozenset(known_fixture_ids)
        self._tls = threading.local()
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []
        self.search_observations: list[dict[str, Any]] = []
        self.latest_search_observations: list[dict[str, Any]] = []
        self.trusted_fixture_replies: set[str] = set()

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.records)

    def _get_depth(self) -> int:
        return int(getattr(self._tls, "depth", 0))

    def _set_depth(self, depth: int) -> None:
        self._tls.depth = depth

    def _record_invocation(
        self,
        *,
        method: str,
        request: ModelRequest,
        response: ModelResponse | None,
        completed: bool,
        error_type: str | None,
        stream_text_chars: int,
        stream_text_bytes: int,
        stream_thinking_count: int,
        stream_tool_calls: Sequence[ToolCallBlock],
        duration_ms: int | None = None,
    ) -> None:
        volumes = _extract_request_volumes(
            request,
            call_anonymizer=self.call_anonymizer,
            known_fixture_ids=self._known_fixture_ids,
        )
        search_obs = _extract_structured_search_observations(
            request,
            call_anonymizer=self.call_anonymizer,
            known_fixture_ids=self._known_fixture_ids,
        )

        trusted_reply: str | None = None
        if response is not None:
            text_blocks = [b for b in response.content if isinstance(b, TextBlock)]
            thinking_blocks = [
                b for b in response.content if isinstance(b, ThinkingBlock)
            ]
            tool_calls = [b for b in response.content if isinstance(b, ToolCallBlock)]
            out_chars = sum(len(b.text) for b in text_blocks)
            out_bytes = sum(len(b.text.encode("utf-8")) for b in text_blocks)
            thinking_count = max(len(thinking_blocks), stream_thinking_count)
            stop_reason = (
                response.stop_reason
                if response.stop_reason in _STOP_REASONS
                else "error"
            )
            usage_rec = _build_usage_record(
                response.usage,
                provider_model=response.provider_model,
                is_offline_fixture=self._is_offline_fixture,
            )
            provider_kind = _classify_provider_model(
                response.provider_model,
                is_offline_fixture=self._is_offline_fixture,
            )
            if (
                self._is_offline_fixture
                and type(self._inner) is _TRUSTED_OFFLINE_MODEL
                and response.provider_model == "offline"
            ):
                candidate_reply = "".join(b.text for b in text_blocks)
                if candidate_reply and detect_sensitive_reason(candidate_reply) is None:
                    trusted_reply = candidate_reply
        else:
            tool_calls = list(stream_tool_calls)
            out_chars = stream_text_chars
            out_bytes = stream_text_bytes
            thinking_count = stream_thinking_count
            stop_reason = "error"
            usage_rec = _build_usage_record(
                None,
                provider_model=None,
                is_offline_fixture=self._is_offline_fixture,
            )
            provider_kind = "offline_fixture" if self._is_offline_fixture else "unknown"

        audited_calls = [
            {
                "call_ref": _sanitize_call_id(
                    call.id,
                    call_anonymizer=self.call_anonymizer,
                    known_fixture_ids=self._known_fixture_ids,
                )[0],
                **audit_tool_arguments(
                    call.name,
                    call.arguments,
                    id_anonymizer=self.id_anonymizer,
                    known_fixture_ids=self._known_fixture_ids,
                ),
            }
            for call in tool_calls
        ]

        with self._lock:
            req_index = len(self.records) + 1
            if trusted_reply is not None:
                self.trusted_fixture_replies.add(trusted_reply)
            self.records.append(
                {
                    "request_index": req_index,
                    "method": method,
                    "duration_ms": duration_ms,
                    "completed": completed,
                    "error_type": error_type,
                    "provider_model_kind": provider_kind,
                    "stop_reason": stop_reason,
                    "request_volume": volumes["request_volume"],
                    "tool_result_volume": volumes["tool_result_volume"],
                    "output_volume": {
                        "response_text_chars": out_chars,
                        "response_text_bytes": out_bytes,
                        "tool_call_count": len(tool_calls),
                    },
                    "had_thinking_blocks": thinking_count > 0,
                    "thinking_block_count": thinking_count,
                    "usage": usage_rec,
                    "tool_calls": audited_calls,
                }
            )
            self.search_observations.extend(search_obs)
            self.latest_search_observations.extend(
                {**obs, "receipt_request_index": req_index}
                for obs in volumes["latest_search_observations"]
            )

    def generate(self, request: ModelRequest) -> ModelResponse:
        depth = self._get_depth()
        if depth > 0:
            return self._inner.generate(request)
        self._set_depth(depth + 1)
        started = perf_counter()
        response: ModelResponse | None = None
        completed = False
        error_type: str | None = None
        try:
            response = self._inner.generate(request)
            completed = True
            return response
        except Exception as exc:
            error_type = safe_exception_name(exc)
            raise
        finally:
            self._record_invocation(
                method="generate",
                request=request,
                response=response,
                completed=completed,
                error_type=error_type,
                stream_text_chars=0,
                stream_text_bytes=0,
                stream_thinking_count=0,
                stream_tool_calls=(),
                duration_ms=max(0, round((perf_counter() - started) * 1000)),
            )
            self._set_depth(depth)

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[ModelStreamEvent]:
        depth = self._get_depth()
        if depth > 0:
            yield from self._inner.stream(request, cancel_event=cancel_event)
            return
        self._set_depth(depth + 1)
        started = perf_counter()
        response: ModelResponse | None = None
        completed = False
        error_type: str | None = None
        stream_text_chars = 0
        stream_text_bytes = 0
        stream_thinking_count = 0
        stream_tool_calls: list[ToolCallBlock] = []
        try:
            for event in self._inner.stream(request, cancel_event=cancel_event):
                if isinstance(event, TextDeltaEvent):
                    stream_text_chars += len(event.text)
                    stream_text_bytes += len(event.text.encode("utf-8"))
                elif isinstance(event, ThinkingDeltaEvent):
                    stream_thinking_count += 1
                elif isinstance(event, ToolCallEvent):
                    stream_tool_calls.append(event.call)
                elif isinstance(event, ResponseCompletedEvent):
                    response = event.response
                    completed = True
                yield event
        except Exception as exc:
            error_type = safe_exception_name(exc)
            raise
        finally:
            self._record_invocation(
                method="stream",
                request=request,
                response=response,
                completed=completed,
                error_type=error_type,
                stream_text_chars=stream_text_chars,
                stream_text_bytes=stream_text_bytes,
                stream_thinking_count=stream_thinking_count,
                stream_tool_calls=stream_tool_calls,
                duration_ms=max(0, round((perf_counter() - started) * 1000)),
            )
            self._set_depth(depth)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


SAFE_INPUTS = frozenset(x for seq in INPUTS.values() for x in seq)
ALLOWED_DECISIONS = frozenset({"approve", "reject"})
ALLOWED_TASK_STATUSES = frozenset(
    {
        "pending",
        "running",
        "waiting_approval",
        "completed",
        "failed",
        "stopped",
        "interrupted",
    }
)
ALLOWED_APPROVAL_STATUSES = frozenset(
    {"pending", "executing", "completed", "rejected", "failed", "cancelled"}
)
ALLOWED_FAILURE_STAGES = frozenset(
    {"config", "approval", "http", "timeout", "task", "execution", "judge"}
)
ALLOWED_ERROR_CODES = frozenset(
    {
        "approval_required",
        "assessment_error",
        "auth_failed",
        "cancelled",
        "content_filtered",
        "context_budget_exceeded",
        "context_window_exceeded",
        "disallowed_endpoint",
        "dispatch_failed",
        "duplicate_tool_call_id",
        "empty_model_response",
        "empty_tool_call_id",
        "empty_tool_calls",
        "http_error",
        "intent_ambiguous",
        "intent_args_mismatch",
        "intent_dependency_blocked",
        "intent_duplicate_write",
        "intent_invalid_card",
        "intent_missing_args",
        "intent_no_match",
        "intent_rejected_dependent_blocked",
        "intent_unauthorized_turn",
        "invalid_evidence_response",
        "invalid_model_config",
        "invalid_model_url",
        "invalid_stop_reason",
        "invalid_tool_arguments",
        "invalid_tool_call",
        "invalid_tool_call_id",
        "invalid_tool_stop_reason",
        "judge_error",
        "judge_failed",
        "missing_approval_card",
        "model_call_budget_exceeded",
        "model_error",
        "model_not_configured",
        "output_truncated",
        "process_interrupted",
        "protocol_error",
        "rate_limited",
        "redirect_blocked",
        "rewound",
        "stream_incomplete",
        "stream_interrupted",
        "stream_tool_call_mismatch",
        "task_failed",
        "task_interrupted",
        "task_stopped",
        "transport_error",
        "turn_cancelled",
        "turn_timeout",
        "unexpected_approval_card",
        "unexpected_exception",
        "unknown_error",
        "unverified_citations",
        "upstream_error",
        "upstream_http_error",
    }
)
ALLOWED_HTTP_ERROR_CODES = frozenset(
    f"http_{code}" for code in range(100, 600) if not (200 <= code <= 299)
)
SAFE_CONTEXTS = frozenset(
    {
        *CASES,
        *(
            f"{case_id} turn {turn_no}"
            for case_id in CASES
            for turn_no in range(1, len(INPUTS[case_id]) + 1)
        ),
    }
)
SAFE_JUDGE_TAGS = frozenset(
    {
        "approval history",
        "approval target",
        "approved budget missing from final db",
        "approved import missing from final db",
        "approved memory missing from final db",
        "approved write status",
        "assertion_failed",
        "budget preview",
        "budget receipt mismatch",
        "card",
        "card status",
        "changed",
        "clarification",
        "clarification called tools",
        "clarification falsely lists matches",
        "clarification not a question",
        "clarification queried platform",
        "commute status",
        "comparison",
        "comparison budget",
        "comparison ids",
        "comparison items not all qualified under 4500",
        "comparison reply missing",
        "comparison reply missing shortest",
        "completed",
        "completed turn has pending_card",
        "db changed before approval",
        "decision",
        "decision card id mismatch",
        "decision card tool mismatch",
        "decision mismatch",
        "duplicate approval tool",
        "duplicate pending write",
        "duplicate search",
        "empty final reply",
        "empty search reply",
        "excluded listing in reply",
        "existing listing changed",
        "expected independent write",
        "expected waiting_approval",
        "failed trace",
        "false claim",
        "false claim in clarification",
        "false claim in reply",
        "final budget mismatch",
        "final listing count",
        "final memories mismatch",
        "final search must be workspace-only",
        "first pending card must be save_external_candidate",
        "follow up",
        "import card fields",
        "import receipt",
        "import source_kind",
        "imported field",
        "imported listing db mismatch",
        "incomplete approval set",
        "input",
        "invalid card",
        "invalid comparison status",
        "invalid decision",
        "invalid search scope",
        "invalid search status",
        "invalid skipped tail tool",
        "invalid trace status",
        "long-term budget mutated",
        "match_facts_sync",
        "memory category",
        "memory preview",
        "memory receipt mismatch",
        "missing card",
        "missing commute",
        "missing compare_listings in reasoning",
        "missing compare_listings trace",
        "missing completed turns before decision",
        "missing decision approval",
        "missing pending_card",
        "missing platform status",
        "missing prior db",
        "missing prior pending card",
        "missing prior workspace search",
        "missing reasoning",
        "missing rejected save titles",
        "missing rejected write trace",
        "missing trace status",
        "needs input",
        "pending",
        "pending card status",
        "pending history",
        "pending title falsely listed as qualified",
        "pending title not marked incomplete",
        "pending_facts_sync",
        "platform",
        "platform criteria",
        "platform matches",
        "platform pending",
        "platform request count",
        "platform source",
        "preview",
        "proposed arguments",
        "rejected listing claimed saved/booked",
        "rejected listing persisted",
        "rejected listing saved",
        "rejected trace status",
        "rejected write",
        "rejected write trace",
        "reply missing",
        "reply missing pending section",
        "save target",
        "search reply omitted match",
        "search scopes",
        "searches not requested in one batch",
        "seed listing changed",
        "shortest",
        "skipped trace after resumed execution",
        "skipped trace status",
        "snapshot",
        "soft preference reply missing",
        "state",
        "task status",
        "tools",
        "trace status",
        "turns must be a list",
        "unexpected appointment",
        "unexpected approval decision",
        "unexpected approval tool",
        "unexpected approvals",
        "unexpected approved write",
        "unexpected budget",
        "unexpected decision",
        "unexpected decision turn count",
        "unexpected final turn in prefix",
        "unexpected listing count",
        "unexpected memories",
        "unexpected non-readonly trace",
        "unexpected pending tool",
        "unexpected platform request",
        "unexpected platform search",
        "unexpected snapshot fallback",
        "unexpected trace after reject",
        "unexpected trace before decision",
        "unexpected trace before reject",
        "unexpected trace on turn 1",
        "unexpected workspace update field",
        "unexpected write or non-completed trace",
        "unexpected write trace",
        "unmapped clarification",
        "unmapped expectation",
        "unrelated state changed",
        "viewing proposed after rejected save",
        "workspace",
        "workspace defaults",
        "write receipt",
        "write trace",
        "write trace status",
        "wrong number of turns",
        "wrong shortest listing in reply",
    }
)


def safe_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def safe_choice(value: object, allowed: AbstractSet[str], *, fallback: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return fallback


def safe_error_code(value: object, *, fallback: str = "unknown_error") -> str:
    if isinstance(value, str) and (
        value in ALLOWED_ERROR_CODES or value in ALLOWED_HTTP_ERROR_CODES
    ):
        return value
    return fallback


def safe_http_status(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    return None


def safe_seq(value: object) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()


def safe_judge_reason(exc: BaseException) -> str:
    if not isinstance(exc, AssertionError):
        return f"exception:{safe_exception_name(exc)}"
    if not exc.args:
        return "assertion_failed"
    first = exc.args[0]
    ctx = ""
    tag = ""
    if isinstance(first, tuple) and first:
        head = first[0]
        if isinstance(head, str):
            if head in SAFE_CONTEXTS:
                ctx = head
            elif head in SAFE_JUDGE_TAGS:
                tag = head
        elif (
            isinstance(head, tuple)
            and head
            and isinstance(head[0], str)
            and head[0] in SAFE_CONTEXTS
        ):
            ctx = head[0]
        if (
            len(first) >= 2
            and isinstance(first[1], str)
            and first[1] in SAFE_JUDGE_TAGS
        ):
            tag = first[1]
    elif isinstance(first, str):
        if first in SAFE_CONTEXTS:
            ctx = first
        elif first in SAFE_JUDGE_TAGS:
            tag = first
    if ctx and tag:
        return f"{ctx}: {tag}"
    return ctx or tag or "assertion_failed"


def sanitize_input_text(raw_input: object) -> dict[str, Any]:
    if not isinstance(raw_input, str):
        return {
            "status": "non_string_input",
            "redacted": True,
            "text": None,
            "char_length": 0,
        }
    val, status = sanitize_fixture_string(raw_input, allowed=SAFE_INPUTS)
    redacted = status != "fixture_verified"
    return {
        "status": status,
        "redacted": redacted,
        "text": None if redacted else val,
        "char_length": len(raw_input),
    }


def sanitize_db_summary(raw_db: object) -> dict[str, Any]:
    if not isinstance(raw_db, Mapping):
        return {
            "status": "missing",
            "budget": None,
            "workspace": None,
            "listing_count": 0,
            "listings": [],
            "memory_count": 0,
            "memories": [],
            "appointments": None,
        }
    raw_ws = raw_db.get("workspace")
    ws_summary: dict[str, Any] | None = None
    if isinstance(raw_ws, Mapping):
        raw_prefs = raw_ws.get("preferences_text")
        city_val, city_status = sanitize_fixture_string(
            raw_ws.get("city"), allowed=OFFLINE_FIXTURE_CITIES
        )
        dest_val, dest_status = sanitize_fixture_string(
            raw_ws.get("destination_address"), allowed=OFFLINE_FIXTURE_DESTINATIONS
        )
        ws_summary = {
            "city": city_val,
            "city_status": city_status,
            "max_monthly_rent_cny": safe_int(raw_ws.get("max_monthly_rent_cny")),
            "lease_months": safe_int(raw_ws.get("lease_months")),
            "destination_address": dest_val,
            "destination_status": dest_status,
            "preferences_text_present": bool(raw_prefs),
            "preferences_text_chars": len(raw_prefs)
            if isinstance(raw_prefs, str)
            else 0,
        }
    raw_listings = safe_seq(raw_db.get("listings"))
    raw_memories = safe_seq(raw_db.get("memories"))
    return {
        "status": "present",
        "budget": safe_int(raw_db.get("budget")),
        "workspace": ws_summary,
        "listing_count": len(raw_listings),
        "listings": [
            sanitize_fixture_string(title, allowed=OFFLINE_FIXTURE_TITLES)[0]
            for title in raw_listings
        ],
        "memory_count": len(raw_memories),
        "memories": [
            sanitize_fixture_string(mem, allowed=OFFLINE_FIXTURE_MEMORIES)[0]
            for mem in raw_memories
        ],
        "appointments": safe_int(raw_db.get("appointments")),
    }


def extract_expected_platform_plan(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    for step in safe_seq(spec.get("plan")):
        for call in safe_seq(step):
            if not isinstance(call, Mapping):
                continue
            if call.get("tool") == "search_listings":
                args = call.get("arguments")
                if isinstance(args, Mapping) and args.get("scope") == "platform":
                    return dict(args)
    return None


def sanitize_criteria(
    raw_criteria: object,
    *,
    scope: str,
    id_anonymizer: IdAnonymizer | None = None,
) -> dict[str, Any]:
    if not isinstance(raw_criteria, Mapping):
        return {"status": "missing", "fields": {}}
    sanitized_input: dict[Any, Any] = {"scope": scope}
    for key, val in raw_criteria.items():
        if val is not None:
            sanitized_input[key] = val
    audited = audit_tool_arguments(
        "search_listings", sanitized_input, id_anonymizer=id_anonymizer
    )
    return {
        "status": "audited",
        "closed_set_valid": audited["closed_set_valid"],
        "unknown_fields": audited["unknown_fields"],
        "unknown_field_count": audited["unknown_field_count"],
        "per_field": audited["per_field"],
    }


def build_platform_verdicts(
    *,
    req_args: Mapping[str, Any] | None,
    platform_query: Mapping[str, Any] | None,
    source_statuses: Sequence[Mapping[str, Any]] | None,
    expected_plan: Mapping[str, Any] | None,
    request_unmapped: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    requested_providers = (
        req_args.get("providers")
        if not request_unmapped and isinstance(req_args, Mapping)
        else None
    )
    executed_providers = (
        platform_query.get("providers") if isinstance(platform_query, Mapping) else None
    )
    expected_providers = (
        expected_plan.get("providers") if isinstance(expected_plan, Mapping) else None
    )
    providers_verdict = evaluate_platform_providers(
        requested_providers=requested_providers,
        executed_providers=executed_providers,
        source_statuses=source_statuses,
        expected_providers=expected_providers,
        request_unmapped=request_unmapped,
    )

    requested_skip = (
        req_args.get("skip_district_priority")
        if not request_unmapped and isinstance(req_args, Mapping)
        else None
    )
    executed_skip = (
        platform_query.get("skip_district_priority")
        if isinstance(platform_query, Mapping)
        else None
    )
    expected_skip = bool(
        expected_plan.get("skip_district_priority", False)
        if isinstance(expected_plan, Mapping)
        else False
    )
    skip_verdict = evaluate_skip_district_priority(
        requested_value=requested_skip,
        executed_value=executed_skip,
        expected_value=expected_skip,
        request_unmapped=request_unmapped,
    )
    return providers_verdict, skip_verdict


def aggregate_token_usage(
    model_requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not model_requests:
        return {
            "status": "not_called",
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
            "cache_read_status": "missing",
            "cache_write_status": "missing",
            "cache_status": "missing",
        }

    usages = [req["usage"] for req in model_requests]
    base_statuses = {u["status"] for u in usages}
    present_usages = [u for u in usages if u["status"] in ("simulated", "reported")]

    if not present_usages:
        usage_status = "missing"
        input_tokens = None
        output_tokens = None
        total_tokens = None
    else:
        if base_statuses == {"simulated"}:
            usage_status = "simulated"
        elif base_statuses == {"reported"}:
            usage_status = "reported"
        else:
            usage_status = "partial"
        in_vals = [
            u["input_tokens"] for u in present_usages if u["input_tokens"] is not None
        ]
        out_vals = [
            u["output_tokens"] for u in present_usages if u["output_tokens"] is not None
        ]
        tot_vals = [
            u["total_tokens"] for u in present_usages if u["total_tokens"] is not None
        ]
        input_tokens = sum(in_vals) if len(in_vals) == len(present_usages) else None
        output_tokens = sum(out_vals) if len(out_vals) == len(present_usages) else None
        total_tokens = sum(tot_vals) if len(tot_vals) == len(present_usages) else None

    def _aggregate_cache_field(
        value_key: str, status_key: str
    ) -> tuple[int | None, str]:
        statuses = {u[status_key] for u in usages}
        vals = [u[value_key] for u in usages if u[value_key] is not None]
        if not vals:
            return None, "missing"
        if len(vals) < len(usages):
            return sum(vals), "partial"
        if statuses == {"simulated"}:
            return sum(vals), "simulated"
        if statuses == {"reported"}:
            return sum(vals), "reported"
        return sum(vals), "partial"

    cache_read_tokens, cache_read_status = _aggregate_cache_field(
        "cache_read_tokens", "cache_read_status"
    )
    cache_write_tokens, cache_write_status = _aggregate_cache_field(
        "cache_write_tokens", "cache_write_status"
    )
    if cache_read_status == "missing" and cache_write_status == "missing":
        cache_status = "missing"
    elif cache_read_status == cache_write_status:
        cache_status = cache_read_status
    else:
        cache_status = "partial"

    return {
        "status": usage_status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "cache_read_status": cache_read_status,
        "cache_write_status": cache_write_status,
        "cache_status": cache_status,
    }


def summarize_efficiency(
    model_requests: Sequence[Mapping[str, Any]], *, platform_queries: int
) -> dict[str, Any]:
    stream_calls = sum(1 for r in model_requests if r["method"] == "stream")
    generate_calls = sum(1 for r in model_requests if r["method"] == "generate")
    failed_calls = sum(1 for r in model_requests if not r["completed"])
    tool_calls_total = sum(
        int(r["output_volume"]["tool_call_count"]) for r in model_requests
    )
    req_chars = [int(r["request_volume"]["request_chars"]) for r in model_requests]
    req_bytes = [int(r["request_volume"]["request_bytes"]) for r in model_requests]
    est_tokens = [
        int(r["request_volume"]["estimated_input_tokens"]) for r in model_requests
    ]
    latest_tool_counts = [
        int(r["tool_result_volume"]["latest_tool_result_count"]) for r in model_requests
    ]
    latest_tool_chars = [
        int(r["tool_result_volume"]["latest_tool_result_chars"]) for r in model_requests
    ]
    latest_tool_bytes = [
        int(r["tool_result_volume"]["latest_tool_result_bytes"]) for r in model_requests
    ]
    out_chars = [int(r["output_volume"]["response_text_chars"]) for r in model_requests]
    out_bytes = [int(r["output_volume"]["response_text_bytes"]) for r in model_requests]
    durations = [
        d for r in model_requests if (d := safe_int(r.get("duration_ms"))) is not None
    ]
    return {
        "model_calls_total": len(model_requests),
        "stream_calls": stream_calls,
        "generate_calls": generate_calls,
        "failed_model_calls": failed_calls,
        "platform_queries": platform_queries,
        "tool_calls_total": tool_calls_total,
        "total_request_duration_ms": sum(durations) if durations else None,
        "timed_requests_count": len(durations),
        "token_usage": aggregate_token_usage(model_requests),
        "request_volume_totals": {
            "estimated_input_tokens_total": sum(est_tokens),
            "estimated_input_tokens_status": "estimated"
            if model_requests
            else "not_called",
            "total_request_chars": sum(req_chars),
            "total_request_bytes": sum(req_bytes),
            "max_request_chars": max(req_chars, default=0),
            "max_request_bytes": max(req_bytes, default=0),
        },
        "tool_result_volume_totals": {
            "latest_tool_result_count_total": sum(latest_tool_counts),
            "latest_tool_result_chars_total": sum(latest_tool_chars),
            "latest_tool_result_bytes_total": sum(latest_tool_bytes),
            "max_single_request_tool_result_chars": max(latest_tool_chars, default=0),
            "max_single_request_tool_result_bytes": max(latest_tool_bytes, default=0),
        },
        "output_volume_totals": {
            "response_text_chars_total": sum(out_chars),
            "response_text_bytes_total": sum(out_bytes),
        },
    }


def fallback_unassessed_assessment(*, expected_turns: int) -> dict[str, Any]:
    return {
        "overall_status": "unassessed",
        "evidence_coverage": {
            "status": "none",
            "observed_turns": 0,
            "expected_turns": expected_turns,
        },
        "hard_failures": {"status": "unassessed", "count": 0, "tags": []},
        "goal_completion": {
            "status": "unassessed",
            "achieved": 0,
            "failed": 0,
            "unassessed": 0,
            "total": 0,
            "ratio": 0.0,
            "tags": [],
        },
        "facts_and_tools": {
            "status": "unassessed",
            "passed_checks": 0,
            "failed_checks": 0,
            "unassessed_checks": 0,
            "tags": [],
        },
        "execution_order": {"status": "unassessed", "tags": []},
        "parallel_efficiency": {"status": "unassessed"},
        "closure": {
            "status": "unassessed",
            "extra_pending_turns": [],
            "unclosed_pending": False,
            "reached_turns": 0,
            "expected_turns": expected_turns,
            "tags": [],
        },
        "manual_review": {
            "status": "unassessed",
            "required": True,
            "clarification_turns": [],
            "unreached_clarification_turns": [],
            "soft_preference_turns": [],
            "focus_tags": [],
        },
    }


def is_strict_path_difference(
    *,
    strict_judges: Mapping[str, Mapping[str, Any]],
    assessment: Mapping[str, Any],
) -> bool:
    judge_statuses = [j.get("status") for j in strict_judges.values()]
    if not judge_statuses or not all(s in ("passed", "failed") for s in judge_statuses):
        return False
    if not any(s == "failed" for s in judge_statuses):
        return False
    if assessment.get("overall_status") != "passed":
        return False
    hard_failures = assessment.get("hard_failures")
    execution_order = assessment.get("execution_order")
    return (
        isinstance(hard_failures, Mapping)
        and hard_failures.get("status") == "passed"
        and isinstance(execution_order, Mapping)
        and execution_order.get("status") == "equivalent_reordered"
    )


def classify_primary_category(
    *,
    failure: Mapping[str, Any] | None,
    strict_judges: Mapping[str, Mapping[str, Any]],
    assessment: Mapping[str, Any],
    turn_count: int,
    model_calls_total: int,
    assessment_error: bool = False,
) -> str:
    if assessment_error:
        return "eval_blocker"

    if failure is not None:
        stage = failure.get("stage")
        error_code = failure.get("error_code")
        if error_code == "unexpected_exception" or stage in ("config", "execution"):
            return "eval_blocker"
        if stage == "timeout":
            return "insufficient_evidence"
        if stage in ("http", "task"):
            return "program_bug"
        if stage == "approval":
            return (
                "eval_blocker"
                if error_code in ("intent_ambiguous", "intent_missing_args")
                else "model_behavior"
            )
        if stage == "judge":
            return "model_behavior" if error_code == "judge_failed" else "eval_blocker"
        return "eval_blocker"

    if any(j["status"] == "error" for j in strict_judges.values()):
        return "eval_blocker"

    if (
        turn_count == 0
        or model_calls_total == 0
        or assessment.get("overall_status") == "unassessed"
    ):
        return "insufficient_evidence"

    if (
        strict_judges["assert_case"]["status"] == "passed"
        and strict_judges["assert_model_case"]["status"] == "passed"
        and assessment.get("overall_status") == "passed"
    ):
        return "passed"

    if is_strict_path_difference(strict_judges=strict_judges, assessment=assessment):
        return "strict_path_difference"

    return "model_behavior"


def audit_tool_summary(
    turn_reports: Sequence[Mapping[str, Any]],
    model_requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    all_audits = [
        *[a for t in turn_reports for a in safe_seq(t.get("tool_call_audits"))],
        *[c for r in model_requests for c in safe_seq(r.get("tool_calls"))],
    ]
    return {
        "total_audited_calls": len(all_audits),
        "closed_set_valid_calls": sum(
            1
            for a in all_audits
            if isinstance(a, Mapping) and a.get("closed_set_valid")
        ),
        "invalid_calls": sum(
            1
            for a in all_audits
            if not (isinstance(a, Mapping) and a.get("closed_set_valid"))
        ),
    }
