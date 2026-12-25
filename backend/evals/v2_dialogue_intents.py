"""Intent-driven approval matching and authorization invariants for V2 offline diagnostics."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from app.rental import listings
from evals import v2_dialogue_judge as judge

_ALLOWED_IMPORT_FIELDS = frozenset(listings.ListingDetails.model_fields.keys())
_ALLOWED_MEMORY_FIELDS = frozenset({"content", "category", "pinned", "source_kind"})
_ALLOWED_MEMORY_CATEGORIES = frozenset(
    {"dealbreaker", "preference", "decision", "fact"}
)
_ALLOWED_VIEWING_ARGS = frozenset(
    {"operation", "listing_ref", "appointment_id", "slot"}
)
_ALLOWED_VIEWING_SLOT_FIELDS = frozenset(
    {"starts_at", "ends_at", "travel_buffer_minutes"}
)


class IntentMatchError(AssertionError):
    """Structured error raised before posting an unmatched or ambiguous approval decision."""

    def __init__(
        self,
        error_code: str,
        reason: str,
        *,
        matched_intent_ids: tuple[str, ...] = (),
    ) -> None:
        super().__init__(f"{error_code}: {reason}")
        self.error_code = error_code
        self.reason = reason
        self.matched_intent_ids = matched_intent_ids


@dataclass(frozen=True)
class AuthorizedWriteIntent:
    intent_id: str
    canonical_turn_index: int
    source_turn_index: int
    authorized_by_user_turn: int
    tool: str
    decision: Literal["approve", "reject"]
    input_text: str
    target_ref: str | None
    planned_args: dict[str, Any]
    preview: dict[str, Any]
    memory_priority: str | None
    depends_on: tuple[str, ...] = ()
    unproved_reason: Literal["ambiguous", "missing_args"] | None = None
    ambiguous_candidates: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class BlockedDependentIntent:
    authorized_by_user_turn: int
    tool: str
    target_ref: str | None
    depends_on: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtraRejectRule:
    rule_id: str
    user_turn_index: int
    tool: str
    planned_args: dict[str, Any]
    expected_before: dict[str, Any]
    input_text: str
    max_uses: int = 1


@dataclass(frozen=True)
class CaseIntentPlan:
    intents: tuple[AuthorizedWriteIntent, ...]
    blocked_writes: tuple[BlockedDependentIntent, ...]
    user_turn_indices: tuple[int, ...]
    extra_reject_rules: tuple[ExtraRejectRule, ...] = ()


@dataclass(frozen=True)
class IntentMatchResult:
    intent: AuthorizedWriteIntent
    decision: Literal["approve", "reject"]
    is_extra_reject: bool = False
    extra_rule_id: str | None = None


def extra_reject_rules_for_case(case: str) -> tuple[ExtraRejectRule, ...]:
    """Return pre-declared single-use reject rules for an eval case (without altering case specs)."""
    if case == "core-05":
        return (
            ExtraRejectRule(
                rule_id="core-05-t1-reject-long-term-budget",
                user_turn_index=0,
                tool="update_workspace_preferences",
                planned_args={"max_monthly_rent_cny": 4500},
                expected_before={"max_monthly_rent_cny": 4000},
                input_text="拒绝修改长期预算上限",
                max_uses=1,
            ),
        )
    return ()


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def iter_plan_calls(spec: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(tool, copied_args)`` pairs in plan order, skipping malformed entries."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for step in spec.get("plan") or []:
        if not isinstance(step, list):
            continue
        for call in step:
            if not isinstance(call, Mapping):
                continue
            tool = call.get("tool")
            args = call.get("arguments")
            if isinstance(tool, str):
                calls.append((tool, dict(args) if isinstance(args, Mapping) else {}))
    return calls


def _root_user_turn_index(specs: Sequence[Mapping[str, Any]], start_idx: int) -> int:
    cur = start_idx
    seen: set[int] = set()
    while 0 <= cur < len(specs) and cur not in seen:
        seen.add(cur)
        spec = specs[cur]
        if not isinstance(spec, Mapping):
            break
        aft = spec.get("approval_from_turn")
        if isinstance(aft, int) and not isinstance(aft, bool):
            cur = aft - 1
            continue
        return cur
    return start_idx


def _target_ref_for_args(tool: str, args: Mapping[str, Any]) -> str | None:
    if tool in ("save_external_candidate", "manage_viewing"):
        ref = args.get("listing_ref") or args.get("title")
        return str(ref) if isinstance(ref, str) and ref else None
    if tool == "import_listing":
        title = args.get("title")
        return str(title) if isinstance(title, str) and title else None
    return None


def _slot_matches_structured_hints(
    args: Mapping[str, Any],
    *,
    memory_priority: str | None,
    preview: Mapping[str, Any],
) -> bool:
    if memory_priority is not None and args.get("content") != memory_priority:
        return False
    title_hint = preview.get("标题")
    if title_hint is not None and args.get("title") != title_hint:
        return False
    listing_hint = preview.get("房源")
    if (
        listing_hint is not None
        and (args.get("listing_ref") or args.get("title")) != listing_hint
    ):
        return False
    category_hint = preview.get("类别")
    if category_hint is not None and args.get("category") != category_hint:
        return False
    if "置顶" in preview:
        pinned_hint = preview.get("置顶")
        if (
            not isinstance(pinned_hint, bool)
            or args.get("pinned", False) is not pinned_hint
        ):
            return False
    rent_hint = preview.get("月租上限")
    if rent_hint is not None and args.get("max_monthly_rent_cny") != rent_hint:
        return False
    op_hint = preview.get("operation")
    return not (op_hint is not None and args.get("operation") != op_hint)


def _pick_plan_call_args(
    specs: Sequence[Mapping[str, Any]],
    root_idx: int,
    source_idx: int,
    tool_name: str,
    consumed_plan_slots: set[tuple[int, int]],
    *,
    memory_priority: str | None,
    preview: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    Literal["ambiguous", "missing_args"] | None,
    tuple[dict[str, Any], ...],
]:
    candidate_turns = []
    for idx in (source_idx, root_idx):
        if 0 <= idx < len(specs) and idx not in candidate_turns:
            candidate_turns.append(idx)

    for turn_idx in candidate_turns:
        calls = iter_plan_calls(specs[turn_idx])
        matching_slots = [
            (slot_idx, args)
            for slot_idx, (tool, args) in enumerate(calls)
            if tool == tool_name and (turn_idx, slot_idx) not in consumed_plan_slots
        ]
        if not matching_slots:
            continue
        if len(matching_slots) == 1:
            chosen_slot, chosen_args = matching_slots[0]
            if not chosen_args:
                return {}, "missing_args", ()
            consumed_plan_slots.add((turn_idx, chosen_slot))
            return chosen_args, None, ()

        has_hints = memory_priority is not None or any(
            k in preview
            for k in ("标题", "房源", "类别", "置顶", "月租上限", "operation")
        )
        if has_hints:
            narrowed = [
                (slot_idx, args)
                for slot_idx, args in matching_slots
                if _slot_matches_structured_hints(
                    args, memory_priority=memory_priority, preview=preview
                )
            ]
            if len(narrowed) == 1:
                chosen_slot, chosen_args = narrowed[0]
                if not chosen_args:
                    return {}, "missing_args", ()
                consumed_plan_slots.add((turn_idx, chosen_slot))
                return chosen_args, None, ()
            candidate_pool = narrowed if narrowed else matching_slots
        else:
            candidate_pool = matching_slots

        return (
            {},
            "ambiguous",
            tuple(dict(args) for _, args in candidate_pool),
        )
    return {}, "missing_args", ()


def extract_intent_plan(
    specs: Sequence[Mapping[str, Any]],
    *,
    extra_reject_rules: Sequence[ExtraRejectRule] = (),
) -> CaseIntentPlan:
    """Extract authorized write intents, user-turn scopes, and dependencies from case specs."""
    user_turn_indices: list[int] = []
    raw_intents: list[dict[str, Any]] = []
    consumed_plan_slots: set[tuple[int, int]] = set()

    for idx, raw_spec in enumerate(specs):
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        aft = spec.get("approval_from_turn")
        if not (isinstance(aft, int) and not isinstance(aft, bool)):
            user_turn_indices.append(idx)
            continue

        source_idx = aft - 1
        root_idx = _root_user_turn_index(specs, source_idx)
        raw_decision = str(spec.get("approval_decision", "approve"))
        decision: Literal["approve", "reject"] = (
            "reject" if raw_decision == "reject" else "approve"
        )
        source_spec = specs[source_idx] if 0 <= source_idx < len(specs) else {}
        source_expect = (
            source_spec.get("expect") if isinstance(source_spec, Mapping) else {}
        )
        if not isinstance(source_expect, Mapping):
            source_expect = {}
        result_map = source_expect.get("result")
        pending_action = (
            result_map.get("pending_action")
            if isinstance(result_map, Mapping)
            else None
        )
        tool_name = (
            pending_action.get("tool") if isinstance(pending_action, Mapping) else None
        )
        if not isinstance(tool_name, str) or not tool_name:
            raw_tools = source_expect.get("tools")
            tool_name = next(
                (
                    t
                    for t in (raw_tools if isinstance(raw_tools, list) else ())
                    if isinstance(t, str) and t in judge._ALL_WRITE_TOOLS
                ),
                "",
            )
        if not tool_name:
            continue

        preview = (
            dict(pending_action.get("preview") or {})
            if isinstance(pending_action, Mapping)
            and isinstance(pending_action.get("preview"), Mapping)
            else {}
        )
        memory_priority = (
            str(source_expect["memory_priority"])
            if isinstance(source_expect.get("memory_priority"), str)
            else None
        )
        planned_args, unproved_reason, ambiguous_candidates = _pick_plan_call_args(
            specs,
            root_idx,
            source_idx,
            tool_name,
            consumed_plan_slots,
            memory_priority=memory_priority,
            preview=preview,
        )
        raw_intents.append(
            {
                "intent_id": f"intent-{idx}-{tool_name}",
                "canonical_turn_index": idx,
                "source_turn_index": source_idx,
                "authorized_by_user_turn": root_idx,
                "tool": tool_name,
                "decision": decision,
                "input_text": str(spec.get("input", "")),
                "target_ref": _target_ref_for_args(tool_name, planned_args),
                "planned_args": planned_args,
                "preview": preview,
                "memory_priority": memory_priority,
                "unproved_reason": unproved_reason,
                "ambiguous_candidates": ambiguous_candidates,
            }
        )

    # Wire target-level dependencies: e.g. manage_viewing on target X depends on save/import of X.
    built_intents: list[AuthorizedWriteIntent] = []
    for item in raw_intents:
        deps: list[str] = []
        if item["tool"] == "manage_viewing" and item["target_ref"]:
            for other in raw_intents:
                if (
                    other["intent_id"] != item["intent_id"]
                    and other["tool"] in ("save_external_candidate", "import_listing")
                    and other["target_ref"] == item["target_ref"]
                    and other["authorized_by_user_turn"]
                    <= item["authorized_by_user_turn"]
                ):
                    deps.append(other["intent_id"])
        built_intents.append(
            AuthorizedWriteIntent(
                intent_id=item["intent_id"],
                canonical_turn_index=item["canonical_turn_index"],
                source_turn_index=item["source_turn_index"],
                authorized_by_user_turn=item["authorized_by_user_turn"],
                tool=item["tool"],
                decision=item["decision"],
                input_text=item["input_text"],
                target_ref=item["target_ref"],
                planned_args=item["planned_args"],
                preview=item["preview"],
                memory_priority=item["memory_priority"],
                depends_on=tuple(deps),
                unproved_reason=item["unproved_reason"],
                ambiguous_candidates=item["ambiguous_candidates"],
            )
        )

    # Identify plan write calls without any approval turn (e.g. manage_viewing in mixed-08).
    blocked_writes: list[BlockedDependentIntent] = []
    authorized_slots: dict[tuple[int, str, str | None], int] = {}
    for intent in built_intents:
        key = (intent.authorized_by_user_turn, intent.tool, intent.target_ref)
        authorized_slots[key] = authorized_slots.get(key, 0) + 1

    seen_plan_counts: dict[tuple[int, str, str | None], int] = {}
    for u_idx in user_turn_indices:
        spec = specs[u_idx]
        if not isinstance(spec, Mapping):
            continue
        for tool, args in iter_plan_calls(spec):
            if tool not in judge._ALL_WRITE_TOOLS:
                continue
            target_ref = _target_ref_for_args(tool, args)
            key = (u_idx, tool, target_ref)
            seen_plan_counts[key] = seen_plan_counts.get(key, 0) + 1
            if seen_plan_counts[key] <= authorized_slots.get(key, 0):
                continue
            blocked_deps = tuple(
                intent.intent_id
                for intent in built_intents
                if intent.tool in ("save_external_candidate", "import_listing")
                and (target_ref is None or intent.target_ref == target_ref)
                and intent.authorized_by_user_turn <= u_idx
            )
            blocked_writes.append(
                BlockedDependentIntent(
                    authorized_by_user_turn=u_idx,
                    tool=tool,
                    target_ref=target_ref,
                    depends_on=blocked_deps,
                )
            )

    return CaseIntentPlan(
        intents=tuple(built_intents),
        blocked_writes=tuple(blocked_writes),
        user_turn_indices=tuple(user_turn_indices),
        extra_reject_rules=tuple(extra_reject_rules),
    )


def find_platform_fact_in_turns(
    turns: Sequence[Mapping[str, Any]], title: str, snapshot_id: str
) -> Mapping[str, Any] | None:
    """Return the latest matching completed platform fact; callers slice ``turns`` for cutoff."""
    for turn in reversed(turns):
        if not isinstance(turn, Mapping):
            continue
        raw_traces = turn.get("new_traces")
        if not isinstance(raw_traces, list):
            continue
        for trace in raw_traces:
            if not isinstance(trace, Mapping):
                continue
            if trace.get("scope") == "platform" and trace.get("status") in (
                None,
                "completed",
            ):
                raw_facts = trace.get("match_facts")
                if not isinstance(raw_facts, list):
                    continue
                for fact in raw_facts:
                    if (
                        isinstance(fact, Mapping)
                        and fact.get("title") == title
                        and fact.get("snapshot_id") == snapshot_id
                    ):
                        return fact
    return None


def _latest_workspace_state(
    turns: Sequence[Mapping[str, Any]],
    default_workspace: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    for turn in reversed(turns):
        if not isinstance(turn, Mapping):
            continue
        db = turn.get("db")
        if isinstance(db, Mapping) and isinstance(db.get("workspace"), Mapping):
            return db["workspace"]
    return default_workspace or {}


def _values_equal_strict(actual: Any, expected: Any) -> bool:
    return actual == expected and isinstance(actual, bool) == isinstance(expected, bool)


def _check_preview_expectations(
    intent: AuthorizedWriteIntent,
    fields: Mapping[str, Any],
) -> bool:
    for label, expected_val in intent.preview.items():
        mapped_key = judge._PREVIEW_FIELD_MAP.get(label)
        if mapped_key is None:
            continue
        actual_val = fields.get(mapped_key, False if mapped_key == "pinned" else None)
        if not _values_equal_strict(actual_val, expected_val):
            return False
    return True


def _verify_save_external_card(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
    turns: Sequence[Mapping[str, Any]],
) -> bool:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False
    preview = raw_preview if isinstance(raw_preview, Mapping) else {}
    args = raw_args if isinstance(raw_args, Mapping) else {}
    if not args and not preview:
        return False

    if intent.planned_args.keys() - {"listing_ref", "title", "snapshot_ids"}:
        return False
    expected_snapshot_ids = intent.planned_args.get("snapshot_ids")
    has_expected_sids = (
        isinstance(expected_snapshot_ids, list)
        and len(expected_snapshot_ids) == 1
        and isinstance(expected_snapshot_ids[0], str)
        and bool(expected_snapshot_ids[0])
    )
    if intent.target_ref is None and not has_expected_sids:
        return False

    if args and args.keys() - {"snapshot_ids", "items"}:
        return False
    if preview and preview.keys() - {"items"}:
        return False
    if args and not ("snapshot_ids" in args or "items" in args):
        return False

    src = preview if "items" in preview else args
    items = src.get("items")
    if not isinstance(items, list) or len(items) != 1:
        return False
    item = items[0]
    if not isinstance(item, Mapping):
        return False
    title = item.get("title")
    if not isinstance(title, str) or not title:
        return False
    if intent.target_ref is not None and title != intent.target_ref:
        return False
    snap_id = item.get("snapshot_id")
    if not isinstance(snap_id, str) or not snap_id:
        return False
    if has_expected_sids and [snap_id] != expected_snapshot_ids:
        return False
    if "snapshot_ids" in args and args["snapshot_ids"] != [snap_id]:
        return False
    if "items" in args and "items" in preview:
        arg_items = args["items"]
        if not isinstance(arg_items, list) or len(arg_items) != 1:
            return False
        arg_item = arg_items[0]
        if not isinstance(arg_item, Mapping):
            return False
        if arg_item.get("title") != title or arg_item.get("snapshot_id") != snap_id:
            return False
        for k in ("city", "monthly_rent_cny", "min_lease_months"):
            if k in arg_item and k in item and arg_item[k] != item[k]:
                return False

    fact = find_platform_fact_in_turns(turns, title, snap_id)
    if fact is None or fact.get("source_kind") != "external":
        return False
    for key in ("city", "monthly_rent_cny", "min_lease_months"):
        if key in item and not _values_equal_strict(item[key], fact.get(key)):
            return False
    return _check_preview_expectations(intent, item)


def _extract_import_container(
    container: Mapping[str, Any],
) -> tuple[str | None, Mapping[str, Any]] | None:
    if "source_text" in container or "extracted" in container:
        if container.keys() - {"source_text", "extracted"}:
            return None
        source_text: str | None = None
        if "source_text" in container:
            raw_st = container["source_text"]
            if not isinstance(raw_st, str) or not raw_st.strip():
                return None
            source_text = raw_st.strip()
        extracted = container.get("extracted")
        if not isinstance(extracted, Mapping) or not extracted:
            return None
        return source_text, extracted
    return None, container


def _verify_import_listing_card(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
    *,
    strict_field_scope: bool,
) -> bool:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False
    if intent.target_ref is None or (
        intent.planned_args.keys() - _ALLOWED_IMPORT_FIELDS
    ):
        return False

    parsed: list[tuple[str | None, Mapping[str, Any]]] = []
    for container in (raw_args, raw_preview):
        if isinstance(container, Mapping) and container:
            extracted_pair = _extract_import_container(container)
            if extracted_pair is None:
                return False
            parsed.append(extracted_pair)

    if not parsed:
        fallback = judge._proposed_fields(dict(card))
        if not isinstance(fallback, Mapping) or not fallback:
            return False
        parsed.append((None, fallback))

    if len(parsed) == 2:
        (st_a, fields_a), (st_b, fields_b) = parsed
        if st_a is not None and st_b is not None and st_a != st_b:
            return False
        norm_a = {k: v for k, v in fields_a.items() if v is not None}
        norm_b = {k: v for k, v in fields_b.items() if v is not None}
        if norm_a.keys() != norm_b.keys() or any(
            not _values_equal_strict(norm_a[k], norm_b[k]) for k in norm_a
        ):
            return False

    for _, fields in parsed:
        for key, expected in intent.planned_args.items():
            if not _values_equal_strict(fields.get(key), expected):
                return False
        if strict_field_scope:
            for key, actual in fields.items():
                if key in intent.planned_args:
                    continue
                if key not in _ALLOWED_IMPORT_FIELDS or actual is not None:
                    return False
        if not _check_preview_expectations(intent, fields):
            return False
    return True


def _verify_memory_card(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
) -> bool:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False

    if intent.planned_args.keys() - {"content", "category", "pinned"}:
        return False
    expected_content = intent.planned_args.get("content")
    if not isinstance(expected_content, str) or not expected_content.strip():
        return False
    expected_category = intent.planned_args.get("category")
    if (
        not isinstance(expected_category, str)
        or expected_category not in _ALLOWED_MEMORY_CATEGORIES
    ):
        return False
    if "pinned" in intent.planned_args and not isinstance(
        intent.planned_args["pinned"], bool
    ):
        return False
    if "置顶" in intent.preview and not isinstance(intent.preview["置顶"], bool):
        return False
    if (
        "pinned" in intent.planned_args
        and "置顶" in intent.preview
        and intent.planned_args["pinned"] is not intent.preview["置顶"]
    ):
        return False
    if "类别" in intent.preview and intent.preview["类别"] != expected_category:
        return False
    expected_pinned = (
        intent.planned_args["pinned"]
        if "pinned" in intent.planned_args
        else intent.preview.get("置顶", False)
    )

    field_sets: list[Mapping[str, Any]] = []
    if isinstance(raw_args, Mapping) and raw_args:
        field_sets.append(raw_args)
    if isinstance(raw_preview, Mapping) and raw_preview:
        if "after" in raw_preview:
            if raw_preview.keys() - {"before", "after"}:
                return False
            if (
                "before" in raw_preview
                and raw_preview["before"] is not None
                and not isinstance(raw_preview["before"], Mapping)
            ):
                return False
            if (
                not isinstance(raw_preview["after"], Mapping)
                or not raw_preview["after"]
            ):
                return False
            field_sets.append(raw_preview["after"])
        else:
            field_sets.append(raw_preview)
    if not field_sets:
        return False

    for fields in field_sets:
        if fields.keys() - _ALLOWED_MEMORY_FIELDS:
            return False
        if "source_kind" in fields and fields["source_kind"] != "agent":
            return False
        content = fields.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
        if content != expected_content:
            return False
        if intent.memory_priority and intent.memory_priority not in content:
            return False
        if fields.get("category") != expected_category:
            return False
        if "pinned" in fields and not isinstance(fields["pinned"], bool):
            return False
        if fields.get("pinned", False) is not expected_pinned:
            return False
        if not _check_preview_expectations(intent, fields):
            return False
    return True


def _verify_workspace_update_card(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
    turns: Sequence[Mapping[str, Any]],
    *,
    default_workspace: Mapping[str, Any] | None = None,
    exact_fields: bool = False,
) -> bool:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False

    field_sets: list[Mapping[str, Any]] = []
    if isinstance(raw_args, Mapping) and raw_args:
        if "after" in raw_args and raw_args.keys() - {"before", "after"}:
            return False
        after_args = raw_args.get("after", raw_args)
        if not isinstance(after_args, Mapping) or not after_args:
            return False
        field_sets.append(after_args)
    if isinstance(raw_preview, Mapping) and raw_preview:
        if "after" in raw_preview:
            if raw_preview.keys() - {"before", "after"}:
                return False
            if (
                not isinstance(raw_preview["after"], Mapping)
                or not raw_preview["after"]
            ):
                return False
            field_sets.append(raw_preview["after"])
        else:
            field_sets.append(raw_preview)
    if not field_sets:
        return False

    if len(field_sets) == 2:
        fs_a, fs_b = field_sets
        for key in fs_a.keys() & fs_b.keys():
            if not _values_equal_strict(fs_a[key], fs_b[key]):
                return False

    base_ws = _latest_workspace_state(turns, default_workspace)
    for fs in field_sets:
        if exact_fields and fs.keys() != intent.planned_args.keys():
            return False
        for key, expected in intent.planned_args.items():
            if key not in fs or not _values_equal_strict(fs.get(key), expected):
                return False
        for key, actual in fs.items():
            if key in intent.planned_args:
                continue
            if key not in base_ws or not _values_equal_strict(actual, base_ws[key]):
                return False
        if not _check_preview_expectations(intent, fs):
            return False
    return True


def _verify_viewing_slot(
    actual_slot: Any,
    expected_slot: Mapping[str, Any],
    *,
    require_exact_keys: bool,
) -> bool:
    if not isinstance(actual_slot, Mapping):
        return False
    if require_exact_keys and (actual_slot.keys() - _ALLOWED_VIEWING_SLOT_FIELDS):
        return False
    for key in ("starts_at", "ends_at"):
        if actual_slot.get(key) != expected_slot.get(key):
            return False
    return not (
        "travel_buffer_minutes" in expected_slot
        and not _values_equal_strict(
            actual_slot.get("travel_buffer_minutes"),
            expected_slot.get("travel_buffer_minutes"),
        )
    )


def _verify_viewing_card(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
) -> bool:
    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False
    args = raw_args if isinstance(raw_args, Mapping) else {}
    preview = raw_preview if isinstance(raw_preview, Mapping) else {}
    if not args and not preview:
        return False

    if intent.planned_args.keys() - _ALLOWED_VIEWING_ARGS:
        return False
    expected_op = intent.planned_args.get("operation")
    if expected_op not in ("create", "reschedule", "cancel"):
        return False
    expected_ref = intent.target_ref
    expected_appt_id = intent.planned_args.get("appointment_id")
    if expected_ref is None and (
        not isinstance(expected_appt_id, str) or not expected_appt_id
    ):
        return False
    expected_slot = intent.planned_args.get("slot")
    if expected_op in ("create", "reschedule"):
        if (
            not isinstance(expected_slot, Mapping)
            or not isinstance(expected_slot.get("starts_at"), str)
            or not expected_slot["starts_at"]
            or not isinstance(expected_slot.get("ends_at"), str)
            or not expected_slot["ends_at"]
        ):
            return False
    elif expected_slot is not None:
        return False

    if args:
        if args.keys() - _ALLOWED_VIEWING_ARGS:
            return False
        if args.get("operation") != expected_op:
            return False
        if expected_ref is not None and args.get("listing_ref") != expected_ref:
            return False
        if expected_ref is None and args.get("listing_ref") is not None:
            return False
        if (
            expected_appt_id is not None
            and args.get("appointment_id") != expected_appt_id
        ):
            return False
        if expected_appt_id is None and args.get("appointment_id") is not None:
            return False
        if expected_op in ("create", "reschedule"):
            assert isinstance(expected_slot, Mapping)
            if not _verify_viewing_slot(
                args.get("slot"), expected_slot, require_exact_keys=True
            ):
                return False
        elif args.get("slot") is not None:
            return False

    if preview:
        if preview.get("operation") != expected_op:
            return False
        if expected_ref is not None and preview.get("listing_title") != expected_ref:
            return False
        if (
            expected_appt_id is not None
            and "appointment_id" in preview
            and preview.get("appointment_id") != expected_appt_id
        ):
            return False
        if expected_op in ("create", "reschedule"):
            assert isinstance(expected_slot, Mapping)
            if ("new_slot" in preview or not args) and not _verify_viewing_slot(
                preview.get("new_slot"), expected_slot, require_exact_keys=False
            ):
                return False
        elif preview.get("new_slot") is not None:
            return False

    preview_fields: dict[str, Any] = {"operation": expected_op}
    if expected_ref is not None:
        preview_fields["listing_ref"] = expected_ref
        preview_fields["title"] = expected_ref
    return _check_preview_expectations(intent, preview_fields)


def verify_card_matches_intent(
    card: Mapping[str, Any],
    intent: AuthorizedWriteIntent,
    *,
    turns: Sequence[Mapping[str, Any]],
    default_workspace: Mapping[str, Any] | None = None,
    strict_import_field_scope: bool = True,
) -> bool:
    """Verify whether a pending card matches an intent's tool, target, args, and preview."""
    if card.get("status") not in (None, "pending"):
        return False
    tool = card.get("tool_name")
    if tool != intent.tool:
        return False
    if intent.unproved_reason is not None:
        return False
    if not isinstance(intent.planned_args, Mapping) or not intent.planned_args:
        return False
    if tool == "save_external_candidate":
        return _verify_save_external_card(card, intent, turns)
    if tool == "import_listing":
        return _verify_import_listing_card(
            card, intent, strict_field_scope=strict_import_field_scope
        )
    if tool == "record_workspace_memory":
        return _verify_memory_card(card, intent)
    if tool == "update_workspace_preferences":
        return _verify_workspace_update_card(
            card, intent, turns, default_workspace=default_workspace
        )
    if tool == "manage_viewing":
        return _verify_viewing_card(card, intent)

    raw_args = card.get("arguments")
    raw_preview = card.get("preview")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        return False
    if raw_preview is not None and not isinstance(raw_preview, Mapping):
        return False
    field_sets: list[Mapping[str, Any]] = []
    if isinstance(raw_args, Mapping) and raw_args:
        field_sets.append(raw_args)
    if isinstance(raw_preview, Mapping) and raw_preview:
        after_preview = raw_preview.get("after", raw_preview)
        if not isinstance(after_preview, Mapping) or not after_preview:
            return False
        field_sets.append(after_preview)
    if not field_sets:
        return False
    for fields in field_sets:
        for key, expected in intent.planned_args.items():
            if key not in fields or not _values_equal_strict(fields[key], expected):
                return False
        for key, actual in fields.items():
            if key not in intent.planned_args and actual is not None:
                return False
        if not _check_preview_expectations(intent, fields):
            return False
    return True


def _rejected_save_titles_from_state(
    plan: CaseIntentPlan,
    turns: Sequence[Mapping[str, Any]],
    resolved_intents: Mapping[str, str],
) -> set[str]:
    titles: set[str] = set()
    for intent in plan.intents:
        if (
            intent.tool == "save_external_candidate"
            and resolved_intents.get(intent.intent_id) == "reject"
            and intent.target_ref
        ):
            titles.add(intent.target_ref)
    valid_turns = [dict(t) for t in turns if isinstance(t, Mapping)]
    for turn in valid_turns:
        if isinstance(turn.get("approvals"), list):
            with contextlib.suppress(AssertionError):
                titles.update(judge._rejected_save_titles(valid_turns, turn))
    return titles


def _viewing_target_title(card: Mapping[str, Any]) -> str | None:
    raw_preview = card.get("preview")
    if isinstance(raw_preview, Mapping) and isinstance(
        raw_preview.get("listing_title"), str
    ):
        return str(raw_preview["listing_title"])
    raw_args = card.get("arguments")
    if isinstance(raw_args, Mapping) and isinstance(raw_args.get("listing_ref"), str):
        return str(raw_args["listing_ref"])
    return None


def _extra_reject_intent(rule: ExtraRejectRule) -> AuthorizedWriteIntent:
    return AuthorizedWriteIntent(
        intent_id=rule.rule_id,
        canonical_turn_index=-1,
        source_turn_index=rule.user_turn_index,
        authorized_by_user_turn=rule.user_turn_index,
        tool=rule.tool,
        decision="reject",
        input_text=rule.input_text,
        target_ref=None,
        planned_args=dict(rule.planned_args),
        preview={},
        memory_priority=None,
    )


def _before_containers_match_workspace(
    card: Mapping[str, Any],
    base_ws: Mapping[str, Any],
    expected_before: Mapping[str, Any],
) -> bool:
    for key, exp_val in expected_before.items():
        if key not in base_ws or not _values_equal_strict(base_ws[key], exp_val):
            return False
    for field_name in ("arguments", "preview"):
        container = card.get(field_name)
        if not isinstance(container, Mapping) or "before" not in container:
            continue
        before = container["before"]
        if not isinstance(before, Mapping):
            return False
        for key, val in before.items():
            if key not in base_ws or not _values_equal_strict(val, base_ws[key]):
                return False
    return True


def verify_card_matches_extra_reject(
    card: Mapping[str, Any],
    rule: ExtraRejectRule,
    *,
    turns: Sequence[Mapping[str, Any]],
    default_workspace: Mapping[str, Any] | None = None,
) -> bool:
    """Verify whether a pending card matches a pre-declared single-use reject rule."""
    if not isinstance(card, Mapping) or card.get("status") not in (None, "pending"):
        return False
    if (
        card.get("tool_name") != rule.tool
        or rule.tool != "update_workspace_preferences"
    ):
        return False
    if not rule.planned_args or rule.max_uses < 1:
        return False
    base_ws = _latest_workspace_state(turns, default_workspace)
    if not _before_containers_match_workspace(card, base_ws, rule.expected_before):
        return False
    synthetic = _extra_reject_intent(rule)
    return _verify_workspace_update_card(
        card, synthetic, turns, default_workspace=default_workspace, exact_fields=True
    )


def _check_approval_receipt_outcome(
    receipt: Mapping[str, Any],
    *,
    tool_name: str,
    decision: str | None,
) -> str | None:
    receipt_tool = receipt.get("tool")
    if not isinstance(receipt_tool, str):
        return "invalid_tool"
    if receipt_tool != tool_name:
        return "tool_mismatch"
    status = receipt.get("status")
    result = receipt.get("result")
    if decision is None:
        if status != "pending":
            return "status_mismatch"
        return None if result is None else "result_mismatch"
    allowed = {"approve": ("completed", "failed"), "reject": ("rejected",)}
    if status not in allowed.get(decision, ()):
        return "status_mismatch"
    if not isinstance(result, Mapping) or result.get("status") != status:
        return "result_mismatch"
    return None


def validate_approval_receipt(
    approvals: Any,
    *,
    card_id: Any,
    tool_name: Any,
    decision: str | None = None,
    allow_rehung_pending_id: bool = False,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Validate one unique approval receipt bound to card_id, tool_name, and outcome.

    Returns ``(receipt, None)`` when valid, or ``(None, reason)`` where reason is one
    of ``invalid_ledger``, ``invalid_card``, ``missing``, ``duplicate``,
    ``invalid_tool``, ``tool_mismatch``, ``status_mismatch``, or ``result_mismatch``.
    """
    if not isinstance(approvals, list):
        return None, "invalid_ledger"
    if (
        not isinstance(card_id, str)
        or not card_id
        or not isinstance(tool_name, str)
        or not tool_name
    ):
        return None, "invalid_card"
    matches = [
        item
        for item in approvals
        if isinstance(item, Mapping) and item.get("id") == card_id
    ]
    if not matches:
        return None, "missing"
    receipt = matches[0]
    if len(matches) > 1:
        # Only the post-run judge can inspect a re-proposed card with the old ID.
        # The interactive simulator must always stop on a duplicate.
        if not allow_rehung_pending_id or len(matches) != 2:
            return None, "duplicate"
        pending_rows = [m for m in matches if m.get("status") == "pending"]
        if len(pending_rows) != 1:
            return None, "duplicate"
        pending = pending_rows[0]
        pending_err = _check_approval_receipt_outcome(
            pending, tool_name=tool_name, decision=None
        )
        if pending_err is not None:
            return None, pending_err
        if decision is None:
            return pending, None
        receipt = next(row for row in matches if row is not pending)
    err = _check_approval_receipt_outcome(
        receipt, tool_name=tool_name, decision=decision
    )
    return (None, err) if err is not None else (receipt, None)


@dataclass(frozen=True, slots=True)
class _ToolIntentBuckets:
    eligible: tuple[AuthorizedWriteIntent, ...]
    dep_blocked: tuple[AuthorizedWriteIntent, ...]
    resolved: tuple[AuthorizedWriteIntent, ...]
    future: tuple[AuthorizedWriteIntent, ...]

    @property
    def is_empty(self) -> bool:
        return not (self.eligible or self.dep_blocked or self.resolved or self.future)


def _validate_pending_card(card: Mapping[str, Any]) -> str:
    if not isinstance(card, Mapping):
        raise IntentMatchError("intent_invalid_card", "pending card is not a mapping")
    card_id = card.get("id")
    tool_name = card.get("tool_name")
    if (
        not isinstance(card_id, str)
        or not card_id
        or not isinstance(tool_name, str)
        or tool_name not in judge._ALL_WRITE_TOOLS
        or card.get("status") not in (None, "pending")
    ):
        raise IntentMatchError(
            "intent_invalid_card",
            "pending card missing id, valid tool, or pending status",
        )
    return tool_name


def _raise_if_unproved_eligible(
    tool_name: str,
    eligible: Sequence[AuthorizedWriteIntent],
    matches: Callable[[AuthorizedWriteIntent], bool],
) -> None:
    ambiguous_ids = tuple(
        i.intent_id
        for i in eligible
        if i.unproved_reason == "ambiguous"
        and any(
            matches(
                replace(
                    i,
                    target_ref=_target_ref_for_args(i.tool, cand),
                    planned_args=cand,
                    unproved_reason=None,
                    ambiguous_candidates=(),
                )
            )
            for cand in i.ambiguous_candidates
        )
    )
    if ambiguous_ids:
        raise IntentMatchError(
            "intent_ambiguous",
            f"ambiguous authorized intents for {tool_name}",
            matched_intent_ids=ambiguous_ids,
        )
    missing_ids = tuple(
        i.intent_id
        for i in eligible
        if i.unproved_reason == "missing_args" or not i.planned_args
    )
    if missing_ids and not any(i.unproved_reason is None for i in eligible):
        raise IntentMatchError(
            "intent_missing_args",
            f"missing structured intent arguments for {tool_name}",
            matched_intent_ids=missing_ids,
        )


class IntentMatchSession:
    """Stateful intent matcher ensuring unique, dependency-safe approval decisions."""

    def __init__(self, plan: CaseIntentPlan) -> None:
        self.plan = plan
        self.sent_user_turns: set[int] = set()
        self.current_user_turn: int | None = None
        self.resolved_intents: dict[str, str] = {}
        self.completed_intent_ids: set[str] = set()
        self.extra_reject_uses: dict[str, int] = {}
        self.matched_history: list[dict[str, str]] = []

    @classmethod
    def from_specs(
        cls,
        specs: Sequence[Mapping[str, Any]],
        *,
        extra_reject_rules: Sequence[ExtraRejectRule] = (),
    ) -> IntentMatchSession:
        return cls(extract_intent_plan(specs, extra_reject_rules=extra_reject_rules))

    def authorize_user_turn(self, user_turn_index: int) -> None:
        self.sent_user_turns.add(user_turn_index)
        self.current_user_turn = user_turn_index

    def _decide_extra_reject(
        self,
        card: Mapping[str, Any],
        tool_name: str,
        *,
        turns: Sequence[Mapping[str, Any]],
        default_workspace: Mapping[str, Any] | None = None,
    ) -> IntentMatchResult | None:
        same_tool_rules = [
            r for r in self.plan.extra_reject_rules if r.tool == tool_name
        ]
        if not same_tool_rules:
            return None
        active_rules = [
            r for r in same_tool_rules if self.current_user_turn == r.user_turn_index
        ]
        matching_active = [
            r
            for r in active_rules
            if verify_card_matches_extra_reject(
                card, r, turns=turns, default_workspace=default_workspace
            )
        ]
        if len(matching_active) == 1:
            rule = matching_active[0]
            if self.extra_reject_uses.get(rule.rule_id, 0) >= rule.max_uses:
                raise IntentMatchError(
                    "intent_duplicate_write",
                    f"extra reject rule already used for {tool_name}",
                )
            return IntentMatchResult(
                intent=_extra_reject_intent(rule),
                decision="reject",
                is_extra_reject=True,
                extra_rule_id=rule.rule_id,
            )
        if len(matching_active) > 1:
            raise IntentMatchError(
                "intent_ambiguous",
                f"multiple extra reject rules match {tool_name}",
                matched_intent_ids=tuple(r.rule_id for r in matching_active),
            )
        if any(
            r.user_turn_index != self.current_user_turn
            and verify_card_matches_extra_reject(
                card, r, turns=turns, default_workspace=default_workspace
            )
            for r in same_tool_rules
        ):
            raise IntentMatchError(
                "intent_unauthorized_turn",
                f"extra reject rule not authorized on current user turn for {tool_name}",
            )
        if active_rules:
            raise IntentMatchError(
                "intent_args_mismatch",
                f"pending card fields do not match extra reject rule for {tool_name}",
            )
        return None

    def _is_dependency_satisfied(self, intent: AuthorizedWriteIntent) -> bool:
        return all(dep in self.completed_intent_ids for dep in intent.depends_on)

    def _has_rejected_dependency(self, depends_on: Sequence[str]) -> bool:
        return any(self.resolved_intents.get(dep) == "reject" for dep in depends_on)

    def _partition_intents(self, tool_name: str) -> _ToolIntentBuckets:
        eligible: list[AuthorizedWriteIntent] = []
        dep_blocked: list[AuthorizedWriteIntent] = []
        resolved: list[AuthorizedWriteIntent] = []
        future: list[AuthorizedWriteIntent] = []
        for intent in self.plan.intents:
            if intent.tool != tool_name:
                continue
            if intent.intent_id in self.resolved_intents:
                resolved.append(intent)
            elif intent.authorized_by_user_turn not in self.sent_user_turns:
                future.append(intent)
            elif self._is_dependency_satisfied(intent):
                eligible.append(intent)
            else:
                dep_blocked.append(intent)
        return _ToolIntentBuckets(
            tuple(eligible), tuple(dep_blocked), tuple(resolved), tuple(future)
        )

    def _assert_viewing_allowed_after_reject(
        self,
        card: Mapping[str, Any],
        *,
        turns: Sequence[Mapping[str, Any]],
        has_authorized_viewing: bool,
    ) -> None:
        rejected_titles = _rejected_save_titles_from_state(
            self.plan, turns, self.resolved_intents
        )
        if rejected_titles and (
            not has_authorized_viewing
            or _viewing_target_title(card) in rejected_titles
            or any(
                self._has_rejected_dependency(bw.depends_on)
                for bw in self.plan.blocked_writes
                if bw.tool == "manage_viewing"
            )
        ):
            raise IntentMatchError(
                "intent_rejected_dependent_blocked",
                "viewing is forbidden after save rejection",
            )

    def _raise_if_non_eligible_match(
        self,
        tool_name: str,
        buckets: _ToolIntentBuckets,
        matches: Callable[[AuthorizedWriteIntent], bool],
    ) -> None:
        for intent in buckets.dep_blocked:
            if not matches(intent):
                continue
            if self._has_rejected_dependency(intent.depends_on):
                raise IntentMatchError(
                    "intent_rejected_dependent_blocked",
                    f"dependency rejected for {tool_name}",
                )
            raise IntentMatchError(
                "intent_dependency_blocked",
                f"prerequisite not completed for {tool_name}",
            )
        for bw in self.plan.blocked_writes:
            if (
                bw.tool != tool_name
                or bw.authorized_by_user_turn not in self.sent_user_turns
            ):
                continue
            if self._has_rejected_dependency(bw.depends_on):
                raise IntentMatchError(
                    "intent_rejected_dependent_blocked",
                    f"blocked dependent write {tool_name}",
                )
            raise IntentMatchError(
                "intent_dependency_blocked",
                f"unapproved dependent write {tool_name}",
            )
        if any(matches(i) for i in buckets.resolved):
            raise IntentMatchError(
                "intent_duplicate_write",
                f"intent already resolved for {tool_name}",
            )
        if any(matches(i) for i in buckets.future):
            raise IntentMatchError(
                "intent_unauthorized_turn",
                f"intent not yet authorized by user turn for {tool_name}",
            )

    def decide_pending_card(
        self,
        card: Mapping[str, Any],
        *,
        turns: Sequence[Mapping[str, Any]],
        default_workspace: Mapping[str, Any] | None = None,
    ) -> IntentMatchResult:
        tool_name = _validate_pending_card(card)
        buckets = self._partition_intents(tool_name)
        if tool_name == "manage_viewing":
            self._assert_viewing_allowed_after_reject(
                card, turns=turns, has_authorized_viewing=not buckets.is_empty
            )

        def matches(intent: AuthorizedWriteIntent) -> bool:
            return verify_card_matches_intent(
                card, intent, turns=turns, default_workspace=default_workspace
            )

        matched = [i for i in buckets.eligible if matches(i)]
        if len(matched) == 1:
            return IntentMatchResult(intent=matched[0], decision=matched[0].decision)
        if len(matched) > 1:
            raise IntentMatchError(
                "intent_ambiguous",
                f"multiple authorized intents match {tool_name}",
                matched_intent_ids=tuple(i.intent_id for i in matched),
            )

        self._raise_if_non_eligible_match(tool_name, buckets, matches)
        _raise_if_unproved_eligible(tool_name, buckets.eligible, matches)

        if buckets.is_empty:
            extra_result = self._decide_extra_reject(
                card, tool_name, turns=turns, default_workspace=default_workspace
            )
            if extra_result is not None:
                return extra_result

        if buckets.eligible:
            raise IntentMatchError(
                "intent_args_mismatch",
                f"pending card target or fields do not match authorized {tool_name}",
            )
        if buckets.resolved:
            raise IntentMatchError(
                "intent_duplicate_write",
                f"no remaining unresolved intent for {tool_name}",
            )
        raise IntentMatchError(
            "intent_no_match", f"no authorized intent for {tool_name}"
        )

    def record_resolution(
        self,
        intent: AuthorizedWriteIntent,
        *,
        card_id: str,
        approval_status: str,
        is_extra_reject: bool = False,
    ) -> None:
        if is_extra_reject:
            self.extra_reject_uses[intent.intent_id] = (
                self.extra_reject_uses.get(intent.intent_id, 0) + 1
            )
        else:
            self.resolved_intents[intent.intent_id] = intent.decision
            if intent.decision == "approve" and approval_status == "completed":
                self.completed_intent_ids.add(intent.intent_id)
        self.matched_history.append(
            {
                "card_id": card_id,
                "intent_id": intent.intent_id,
                "tool": intent.tool,
                "decision": intent.decision,
                "status": approval_status,
            }
        )
