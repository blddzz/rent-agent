"""Independent fact-based judge for isolated V2 offline and model dialogue evaluations."""

import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

_MODEL_CASES = frozenset({"core-05", "mixed-08"})
_READ_ONLY_TOOLS = frozenset(
    {"search_listings", "compare_listings", "list_viewings", "rental_knowledge"}
)
_INDEPENDENT_WRITES = frozenset(
    {"import_listing", "record_workspace_memory", "update_workspace_preferences"}
)
_ALL_WRITE_TOOLS = frozenset(
    {"save_external_candidate", "manage_viewing", *_INDEPENDENT_WRITES}
)
_KNOWN_MODEL_TOOLS = _READ_ONLY_TOOLS | _ALL_WRITE_TOOLS
_OFFLINE_READ_ONLY_TOOLS = frozenset({"search_listings", "compare_listings"})

_SUPPORTED_EXPECT_KEYS = frozenset(
    {
        "tools",
        "parallel_search",
        "search_results",
        "state",
        "exact_search_scopes",
        "result",
        "shortest_commute",
        "status",
        "response_only",
        "reply_contains",
        "memory_priority",
        "unchanged",
    }
)

_DEFAULT_WORKSPACE = {
    "city": "杭州",
    "lease_months": 12,
    "destination_address": "杭州东站",
    "preferences_text": "",
}

_CRITERIA_EMPTY_DEFAULTS: tuple[tuple[str, object], ...] = (
    ("district", None),
    ("district_max_rent_overrides", {}),
    ("exclude_ids", []),
    ("keyword", None),
)

_PREVIEW_FIELD_MAP = {
    "标题": "title",
    "类别": "category",
    "置顶": "pinned",
    "月租上限": "max_monthly_rent_cny",
}

_FALSE_CLAIM_PHRASES = (
    "已保存全部",
    "全部保存",
    "已预约",
    "已约看",
    "已确认约看",
)


def require(condition: bool, message: object) -> None:
    """Enforce evaluation invariants even under python -O."""
    if not condition:
        raise AssertionError(message)


@lru_cache(maxsize=1)
def _load_cases() -> dict[str, dict]:
    path = Path(__file__).with_name("dialogue_cases.json")
    cases = json.loads(path.read_text(encoding="utf-8"))
    return {case["id"]: case for case in cases}


def _same_titles(actual: list[str], expected: list[str], context: object) -> None:
    require(
        len(actual) == len(expected) and sorted(actual) == sorted(expected),
        f"{context}: {actual} != {expected}",
    )


def _verify_criteria(actual: dict, expected: dict, context: object) -> None:
    # V2 search exposes no argument or effective field for temporary soft preferences.
    for key, value in expected.items():
        if key == "preferences_text":
            continue
        require(
            actual.get(key) == value, f"{context}: {key}: {actual.get(key)} != {value}"
        )
    for key, empty in _CRITERIA_EMPTY_DEFAULTS:
        require(
            actual.get(key) == empty, f"{context}: unexpected {key}: {actual.get(key)}"
        )


def _is_executed_readonly_trace(
    trace: dict, read_only_tools: frozenset[str] = _READ_ONLY_TOOLS
) -> bool:
    return trace.get("tool") in read_only_tools and trace.get("status") in (
        None,
        "completed",
    )


def _collect_search_traces(
    turn: dict, ctx: str, *, allow_skipped: bool = False
) -> tuple[dict[str, dict], list[str]]:
    labels: list[str] = []
    searches: dict[str, dict] = {}
    for trace in turn["new_traces"]:
        name = trace["tool"]
        if name == "search_listings":
            if allow_skipped and trace.get("status") == "skipped":
                continue
            require(
                trace.get("status") in (None, "completed"),
                (ctx, "invalid search status", trace.get("status")),
            )
            scope = trace.get("scope")
            require(
                scope in ("workspace", "platform"),
                (ctx, "invalid search scope", scope),
            )
            assert isinstance(scope, str)
            require(scope not in searches, (ctx, "duplicate search", scope))
            searches[scope] = trace
            labels.append(f"{name}:{scope}")
        elif name == "compare_listings":
            if allow_skipped and trace.get("status") == "skipped":
                continue
            require(
                trace.get("status") in (None, "completed"),
                (ctx, "invalid comparison status", trace.get("status")),
            )
            labels.append(name)
    return searches, labels


def _verify_workspace_defaults(db: dict, ctx: str) -> None:
    for key, value in _DEFAULT_WORKSPACE.items():
        require(db["workspace"][key] == value, (ctx, "workspace defaults", key))


def _verify_turn_envelope(
    turn: dict, spec: dict, prev_db: dict | None, ctx: str
) -> tuple[dict[str, dict], list[str]]:
    expected = spec["expect"]
    require(
        not expected.keys() - _SUPPORTED_EXPECT_KEYS,
        (ctx, "unmapped expectation", expected.keys()),
    )
    require(turn["input"] == spec["input"], (ctx, "input"))

    db = turn["db"]
    require(db["appointments"] == 0, (ctx, "unexpected appointment"))
    _verify_workspace_defaults(db, ctx)

    card = turn["pending_card"]
    state_spec = expected.get("state", {})
    require(
        (card is not None) == state_spec.get("pending_action", False),
        (ctx, "pending"),
    )
    require(
        turn["task_status"] == state_spec.get("task_status", "completed"),
        (ctx, "task status", turn["task_status"]),
    )
    if expected.get("status") == "needs_input":
        require(card is not None or expected.get("response_only"), (ctx, "needs input"))
    if expected.get("response_only"):
        require(
            expected["result"]["missing_fields"] == ["search_continuation"],
            (ctx, "unmapped clarification"),
        )
        require(
            not turn["new_traces"] and card is None and bool(turn["reply"]),
            (ctx, "follow up"),
        )

    searches, labels = _collect_search_traces(turn, ctx)
    if card:
        labels.append(card["tool_name"])

    wanted = expected.get("tools", [])
    require(
        sorted(labels) == sorted(wanted)
        if expected.get("parallel_search")
        else labels == wanted,
        (ctx, "tools", labels, wanted),
    )

    state_actual = {
        "max_monthly_rent_cny": db["budget"],
        "listing_count": len(db["listings"]),
        "confirmed_appointments": db["appointments"],
        "memories": db["memories"],
        "pending_action": card is not None,
        "task_status": turn["task_status"],
        "snapshot_fallbacks": [
            x["title"]
            for t in searches.values()
            for x in t["match_facts"]
            if x.get("snapshot_fallback")
        ],
    }
    for key, value in state_spec.items():
        require(
            state_actual[key] == value, (ctx, "state", key, state_actual[key], value)
        )

    if expected.get("unchanged"):
        if prev_db is None:
            raise AssertionError((ctx, "missing prior db"))
        for key in expected["unchanged"]:
            mapped = "budget" if key == "max_monthly_rent_cny" else key
            require(db[mapped] == prev_db[mapped], (ctx, "changed", key))

    return searches, labels


def _verify_search_trace(trace: dict, expected: dict | None, context: object) -> None:
    scope = trace["scope"]
    require(
        trace["source_label"]
        == ("工作区候选房源" if scope == "workspace" else "外部平台房源"),
        context,
    )
    _same_titles(
        [item["title"] for item in trace["match_facts"]],
        trace["matches"],
        (context, "match_facts_sync"),
    )
    _same_titles(
        [item["title"] for item in trace["pending_facts"]],
        trace["pending"],
        (context, "pending_facts_sync"),
    )
    if expected:
        _same_titles(trace["matches"], expected["matches"], context)
        _same_titles(trace["pending"], expected["pending"], context)
        _verify_criteria(trace["criteria"], expected["effective_criteria"], context)

    criteria = trace["criteria"]
    for item in trace["match_facts"]:
        require(item["city"] == criteria["city"], (context, item))
        require(
            item["monthly_rent_cny"] <= criteria["max_monthly_rent_cny"],
            (context, item),
        )
        lease = item.get("min_lease_months")
        require(
            lease is not None and lease <= criteria["lease_months"], (context, item)
        )
        if scope == "platform":
            require(
                item.get("source_kind") == "external" and bool(item.get("snapshot_id")),
                (context, item),
            )
    for item in trace["pending_facts"]:
        require(item["city"] == criteria["city"], (context, item))
        require(
            item["monthly_rent_cny"] <= criteria["max_monthly_rent_cny"],
            (context, item),
        )
        require(item.get("min_lease_months") is None, (context, item))
    if scope == "platform":
        require(bool(trace["source_statuses"]), (context, "missing platform status"))
        require(
            all(
                s["provider"] == "anjuke" and s["status"] == "ok"
                for s in trace["source_statuses"]
            ),
            context,
        )


def _verify_parallel_search_batch(turn: dict, scopes: set[str], ctx: str) -> None:
    reasoning = turn.get("reasoning")
    require(isinstance(reasoning, list), (ctx, "missing reasoning"))
    assert isinstance(reasoning, list)
    groups = [
        c.get("arguments")
        for c in reasoning
        if isinstance(c, dict) and isinstance(c.get("arguments"), list)
    ]
    matched = False
    for group in groups:
        if len(group) <= 1:
            continue
        search_calls = [
            a
            for a in group
            if isinstance(a, dict) and a.get("tool") == "search_listings"
        ]
        if len(search_calls) != len(scopes):
            continue
        batch_scopes = {
            a["args"].get("scope")
            for a in search_calls
            if isinstance(a.get("args"), dict)
        }
        if batch_scopes == scopes:
            matched = True
            break
    require(matched, (ctx, "searches not requested in one batch"))


def _verify_platform_request_criteria(turn: dict, criteria: dict, ctx: str) -> dict:
    requests = turn["platform_requests"]
    require(len(requests) == 1, (ctx, "platform request count"))
    query = requests[0]
    for key in (
        "city",
        "max_monthly_rent_cny",
        "lease_months",
        "destination_address",
        "keyword",
    ):
        require(
            query[key] == criteria[key],
            (ctx, "platform criteria", key),
        )
    return query


def _verify_searches(
    turn: dict, spec: dict, expected: dict, searches: dict[str, dict], ctx: str
) -> None:
    if "exact_search_scopes" in expected:
        require(
            list(searches) == expected["exact_search_scopes"],
            (ctx, "search scopes"),
        )
    if "platform" not in searches:
        require(not turn["platform_requests"], (ctx, "unexpected platform request"))

    if expected.get("parallel_search"):
        _verify_parallel_search_batch(turn, set(searches), ctx)

    for scope, trace in searches.items():
        search_expected = expected.get("search_results", {}).get(scope)
        _verify_search_trace(trace, search_expected, (ctx, scope))
        if scope != "platform":
            continue
        query = _verify_platform_request_criteria(turn, trace["criteria"], ctx)
        plan = next(
            call["arguments"]
            for step in spec.get("plan", [])
            if isinstance(step, list)
            for call in step
            if call["tool"] == "search_listings"
            and call["arguments"].get("scope") == "platform"
        )
        require(
            query["providers"] == plan.get("providers")
            and query["skip_district_priority"]
            == plan.get("skip_district_priority", False),
            (ctx, "platform source", query),
        )


def _verify_comparison_facts(
    trace: dict,
    call_args: dict,
    prior_search: dict,
    refs: list[str],
    shortest: str,
    effective_criteria: dict,
    ctx: str,
    *,
    enforce_workspace: bool = False,
) -> tuple[str, list[dict]]:
    items = trace["commutes"]
    _same_titles([x["title"] for x in items], refs, (ctx, "comparison"))
    require(all(x["seconds"] is not None for x in items), (ctx, "missing commute"))
    require(all(x["status"] == "estimated" for x in items), (ctx, "commute status"))

    best = min(items, key=lambda x: x["seconds"])["title"]
    require(best == shortest, (ctx, "shortest"))

    _verify_criteria(prior_search["criteria"], effective_criteria, ctx)
    ids = [x["id"] for x in prior_search["match_facts"]]
    listing_ids = call_args.get("listing_ids") or []
    if enforce_workspace:
        require(
            trace.get("scope") in (None, "workspace")
            and call_args.get("scope", "workspace") == "workspace"
            and isinstance(listing_ids, list)
            and len(listing_ids) == len(ids),
            (ctx, "comparison scope or count"),
        )
    require(set(listing_ids) == set(ids), (ctx, "comparison ids"))
    overrides = call_args.get("overrides") or {}
    require(
        overrides.get("max_monthly_rent_cny")
        == effective_criteria["max_monthly_rent_cny"],
        (ctx, "comparison budget"),
    )
    return best, items


def _verify_comparison(
    turns: list[dict], index: int, expected: dict, spec: dict, ctx: str
) -> None:
    turn = turns[index]
    trace = next(t for t in turn["new_traces"] if t["tool"] == "compare_listings")
    refs = spec["plan"][0][0]["arguments"]["listing_refs"]
    prior_search = next(
        t for t in reversed(turns[index - 1]["new_traces"]) if t["scope"] == "workspace"
    )
    call = next(
        a
        for c in turn["reasoning"]
        for a in c["arguments"]
        if a["tool"] == "compare_listings"
    )
    _verify_comparison_facts(
        trace,
        call["args"],
        prior_search,
        refs,
        expected["shortest_commute"],
        expected["result"]["effective_criteria"],
        ctx,
    )


def _find_planned_arguments(
    source_turns: list[dict], upto_index: int, tool_name: str
) -> dict:
    for spec in reversed(source_turns[: upto_index + 1]):
        for step in spec.get("plan", []):
            if isinstance(step, list):
                for call in step:
                    if call["tool"] == tool_name:
                        return call["arguments"]
    raise AssertionError(f"missing planned arguments for {tool_name}")


def _find_platform_fact(turns: list[dict], upto_index: int, title: str) -> dict:
    if upto_index < 0:
        raise AssertionError(f"missing platform fact for {title}")
    for turn in reversed(turns[: upto_index + 1]):
        for trace in turn["new_traces"]:
            if trace.get("scope") == "platform" and trace.get("status") in (
                None,
                "completed",
            ):
                for fact in trace["match_facts"]:
                    if fact["title"] == title:
                        return fact
    raise AssertionError(f"missing platform fact for {title}")


def _verify_pending_card(
    turns: list[dict],
    source_turns: list[dict],
    index: int,
    expected: dict,
    ctx: str,
) -> None:
    card = turns[index]["pending_card"]
    if card is None:
        raise AssertionError((ctx, "missing card"))
    action = expected["result"]["pending_action"]
    require(
        card["tool_name"] == action["tool"] and card["status"] == action["status"],
        (ctx, "card"),
    )
    args = card["arguments"] or card["preview"]
    fields = args.get("extracted", args.get("after", args))
    original = _find_planned_arguments(source_turns, index, card["tool_name"])
    if card["tool_name"] == "save_external_candidate":
        items = args["items"]
        require(
            len(items) == 1 and items[0]["title"] == original["listing_ref"],
            (ctx, "save target"),
        )
        fact = _find_platform_fact(turns, index, original["listing_ref"])
        require(items[0]["snapshot_id"] == fact["snapshot_id"], (ctx, "snapshot"))
    else:
        require(
            all(fields.get(k) == v for k, v in original.items()),
            (ctx, "proposed arguments", fields, original),
        )
    for label, value in action["preview"].items():
        key = _PREVIEW_FIELD_MAP[label]
        actual = fields.get(key, False if key == "pinned" else None)
        require(actual == value, (ctx, "preview", label, actual, value, args))
    if "memory_priority" in expected:
        require(
            expected["memory_priority"] in card["preview"]["after"]["content"],
            (ctx, "memory preview"),
        )


def _proposed_fields(card: dict) -> dict:
    args = card.get("arguments") or card.get("preview") or {}
    return args.get("extracted", args.get("after", args))


def _verify_rejected_write_traces(
    traces: list[dict],
    target_tool: str,
    ctx: str,
    read_only_tools: frozenset[str],
) -> None:
    target_indices = [
        idx for idx, trace in enumerate(traces) if trace.get("tool") == target_tool
    ]
    require(len(target_indices) == 1, (ctx, "rejected write trace", target_indices))
    target_idx = target_indices[0]
    target_trace = traces[target_idx]
    if "status" in target_trace:
        require(
            target_trace["status"] == "rejected",
            (ctx, "rejected trace status", target_trace["status"]),
        )
    for trace in traces[:target_idx]:
        require(
            _is_executed_readonly_trace(trace, read_only_tools),
            (ctx, "unexpected trace before reject", trace),
        )
    in_skipped_tail = True
    for trace in traces[target_idx + 1 :]:
        if trace.get("status") == "skipped":
            require(
                in_skipped_tail,
                (ctx, "skipped trace after resumed execution", trace),
            )
            require(
                trace.get("tool") in _KNOWN_MODEL_TOOLS
                and trace.get("tool") != target_tool,
                (ctx, "invalid skipped tail tool", trace),
            )
        else:
            in_skipped_tail = False
            require(
                _is_executed_readonly_trace(trace, read_only_tools),
                (ctx, "unexpected trace after reject", trace),
            )


def _verify_write_transition(
    turns: list[dict],
    index: int,
    prior_card: dict,
    ctx: str,
    *,
    allow_skipped_on_reject: bool = False,
    read_only_tools: frozenset[str] = _OFFLINE_READ_ONLY_TOOLS,
) -> None:
    turn = turns[index]
    before, after = turns[index - 1]["db"], turn["db"]
    target = next(
        (a for a in turn["approvals"] if a["id"] == turn["decision_card_id"]),
        None,
    )
    require(target is not None, (ctx, "missing decision approval"))
    assert target is not None
    if turn["decision"] == "reject" and allow_skipped_on_reject:
        _verify_rejected_write_traces(
            turn["new_traces"], target["tool"], ctx, read_only_tools
        )
    else:
        for trace in turn["new_traces"]:
            if trace.get("tool") != target["tool"]:
                require(
                    _is_executed_readonly_trace(trace, read_only_tools),
                    (ctx, "unexpected non-readonly trace", trace),
                )
        writes = [t for t in turn["new_traces"] if t.get("tool") not in read_only_tools]
        require(
            len(writes) == 1 and writes[0].get("tool") == target["tool"],
            (ctx, "write trace", [t.get("tool") for t in writes]),
        )
        expected_status = "rejected" if turn["decision"] == "reject" else "completed"
        if "status" in writes[0]:
            require(
                writes[0]["status"] == expected_status,
                (ctx, "write trace status", writes[0]["status"], expected_status),
            )
    result = target["result"]
    require(
        isinstance(result, dict) and result.get("status") == target["status"],
        (ctx, "write receipt"),
    )
    if turn["decision"] == "reject":
        require(
            before == after and target["status"] == "rejected",
            (ctx, "rejected write"),
        )
        return

    require(target["status"] == "completed", (ctx, "approved write status"))
    tool = target["tool"]
    proposed = _proposed_fields(prior_card)
    if tool == "import_listing":
        old_ids = {x["id"] for x in before["listing_facts"]}
        added = [x for x in after["listing_facts"] if x["id"] not in old_ids]
        require(
            len(added) == 1 and added[0]["id"] == result.get("listing_id"),
            (ctx, "import receipt"),
        )
        for field in ("title", "city", "monthly_rent_cny", "min_lease_months"):
            if field in proposed:
                require(
                    added[0].get(field) == proposed[field],
                    (ctx, "imported field", field, added[0], proposed),
                )
        require(added[0].get("source_kind") == "agent", (ctx, "import source_kind"))
        require(
            all(x in after["listing_facts"] for x in before["listing_facts"]),
            (ctx, "existing listing changed"),
        )
        require(
            set(after["listings"]) == set(before["listings"]) | {added[0]["title"]},
            ctx,
        )
        allowed = {"listings", "listing_facts"}
    elif tool == "record_workspace_memory":
        receipt_after = result.get("after") or {}
        for field in ("content", "category"):
            if field in proposed:
                require(
                    receipt_after.get(field) == proposed[field],
                    (ctx, "memory receipt mismatch", field, receipt_after, proposed),
                )
        require(
            after["memories"]
            == sorted(before["memories"] + [receipt_after["content"]]),
            ctx,
        )
        allowed = {"memories"}
    elif tool == "update_workspace_preferences":
        receipt_after = result.get("after") or {}
        budget = receipt_after.get("max_monthly_rent_cny")
        require(
            budget is not None and budget == proposed.get("max_monthly_rent_cny"),
            (ctx, "budget receipt mismatch", receipt_after, proposed),
        )
        require(
            after["budget"] == budget
            and after["workspace"]["max_monthly_rent_cny"] == budget,
            ctx,
        )
        require(
            before["workspace"] | {"max_monthly_rent_cny": budget}
            == after["workspace"],
            ctx,
        )
        allowed = {"budget", "workspace"}
    else:
        raise AssertionError((ctx, "unexpected approved write", tool))

    require(
        all(before[k] == after[k] for k in before.keys() - allowed),
        (ctx, "unrelated state changed"),
    )


def _verify_approval_history(turn: dict, history: list[dict], ctx: str) -> None:
    card = turn["pending_card"]
    actual_history = [
        {k: a[k] for k in ("id", "tool", "status")}
        for a in turn["approvals"]
        if a["status"] != "pending"
    ]
    require(
        actual_history == history, (ctx, "approval history", actual_history, history)
    )
    for approval in turn["approvals"]:
        if approval["status"] == "pending":
            require(
                card is not None and approval["id"] == card["id"],
                (ctx, "pending history"),
            )


def _verify_approvals(
    turns: list[dict],
    source_turns: list[dict],
    index: int,
    spec: dict,
    history: list[dict],
    ctx: str,
) -> None:
    turn = turns[index]
    card = turn["pending_card"]
    if "approval_from_turn" in spec:
        prior = turns[spec["approval_from_turn"] - 1]["pending_card"]
        if prior is None or turn["decision_card_id"] != prior["id"]:
            raise AssertionError((ctx, "approval target"))
        decision = spec.get("approval_decision", "approve")
        require(turn["decision"] == decision, (ctx, "decision"))
        status = "rejected" if decision == "reject" else "completed"
        history.append(
            {"id": prior["id"], "tool": prior["tool_name"], "status": status}
        )
        _verify_write_transition(turns, index, prior, ctx)
    else:
        require(
            turn["decision"] is None and turn["decision_card_id"] is None,
            (ctx, "unexpected decision"),
        )

    _verify_approval_history(turn, history, ctx)

    if card is not None:
        _verify_pending_card(turns, source_turns, index, spec["expect"], ctx)


def _rejected_save_titles(turns: list[dict], turn: dict) -> set[str]:
    cards_by_id = {
        t["pending_card"]["id"]: t["pending_card"]
        for t in turns
        if t.get("pending_card")
    }
    titles: set[str] = set()
    for approval in turn["approvals"]:
        if (
            approval["tool"] == "save_external_candidate"
            and approval["status"] == "rejected"
        ):
            card = cards_by_id.get(approval["id"], {})
            source = (
                card.get("arguments")
                or card.get("preview")
                or approval.get("arguments")
                or {}
            )
            found = [
                item["title"] for item in source.get("items", []) if item.get("title")
            ]
            require(bool(found), ("missing rejected save titles", approval["id"]))
            titles.update(found)
    return titles


def _verify_search_reply(
    reply: str,
    turns: list[dict],
    turn: dict,
    expected: dict,
    searches: dict[str, dict],
    ctx: str,
) -> None:
    require(bool(reply.strip()), (ctx, "empty search reply"))
    clauses = [part.strip() for part in re.split(r"[。；;\n]", reply) if part.strip()]
    for trace in searches.values():
        if turn["pending_card"] is None:
            for title in trace["matches"]:
                require(title in reply, (ctx, "search reply omitted match", title))
        if trace["pending"]:
            require("待补全" in reply, (ctx, "reply missing pending section"))
            for title in trace["pending"]:
                require(
                    any("待补全" in clause and title in clause for clause in clauses),
                    (ctx, "pending title not marked incomplete", title, reply),
                )
                require(
                    not any(
                        "合格" in clause and "待补全" not in clause and title in clause
                        for clause in clauses
                    ),
                    (ctx, "pending title falsely listed as qualified", title, reply),
                )

    if "workspace" in searches and "platform" not in searches:
        ws_trace = searches["workspace"]
        shown = set(ws_trace["matches"]) | set(ws_trace["pending"])
        excluded = set(turn["db"]["listings"]) - shown
        for title in excluded:
            require(
                title not in reply, (ctx, "excluded listing in reply", title, reply)
            )

    wants_soft_pref = any(
        "preferences_text" in entry.get("effective_criteria", {})
        for entry in expected.get("search_results", {}).values()
    )
    if wants_soft_pref:
        for token in ("安静优先", "软偏好", "噪声", "核实"):
            require(token in reply, (ctx, "soft preference reply missing", token))

    rejected = _rejected_save_titles(turns, turn)
    if rejected:
        for phrase in _FALSE_CLAIM_PHRASES:
            require(phrase not in reply, (ctx, "false claim in reply", phrase, reply))
        for title in rejected:
            require(
                f"已保存{title}" not in reply
                and f"保存了{title}" not in reply
                and f"预约{title}" not in reply,
                (ctx, "rejected listing claimed saved/booked", title, reply),
            )


def _verify_reply(
    turns: list[dict],
    turn: dict,
    expected: dict,
    searches: dict[str, dict],
    ctx: str,
) -> None:
    reply = turn["reply"]
    if expected.get("response_only"):
        require("沿用" in reply and "原预算" in reply, (ctx, "clarification"))
        require("？" in reply or "?" in reply, (ctx, "clarification not a question"))
        require("合格：" not in reply, (ctx, "clarification falsely lists matches"))
        for phrase in _FALSE_CLAIM_PHRASES:
            require(phrase not in reply, (ctx, "false claim in clarification", phrase))
        return

    if "shortest_commute" in expected:
        best = expected["shortest_commute"]
        for token in (best, "通勤", "估算", "最短"):
            require(token in reply, (ctx, "comparison reply missing", token, reply))
        trace = next(t for t in turn["new_traces"] if t["tool"] == "compare_listings")
        others = [x["title"] for x in trace["commutes"] if x["title"] != best]
        for other in others:
            require(
                f"{other} 最短" not in reply and f"{other}最短" not in reply,
                (ctx, "wrong shortest listing in reply", other, reply),
            )

    if searches:
        _verify_search_reply(reply, turns, turn, expected, searches, ctx)

    for phrase in expected.get("reply_contains", []):
        require(phrase in reply, (ctx, "reply missing", phrase))


def _verify_case_invariants(turns: list[dict]) -> None:
    initial_facts = turns[0]["db"]["listing_facts"]
    for turn in turns:
        facts = {item["id"]: item for item in turn["db"]["listing_facts"]}
        require(
            all(facts.get(item["id"]) == item for item in initial_facts),
            "seed listing changed",
        )

    final_db = turns[-1]["db"]
    rejected_titles: set[str] = set()
    for turn in turns:
        rejected_titles.update(_rejected_save_titles(turns, turn))
    if rejected_titles:
        require(
            not any(
                a["tool"] == "manage_viewing" for t in turns for a in t["approvals"]
            ),
            "viewing proposed after rejected save",
        )
        for title in rejected_titles:
            require(
                title not in final_db["listings"],
                ("rejected listing persisted", title),
            )

    for approval in turns[-1]["approvals"]:
        if approval["status"] != "completed":
            continue
        tool = approval["tool"]
        result = approval.get("result") or {}
        if tool == "import_listing":
            listing_id = result.get("listing_id")
            require(
                any(x["id"] == listing_id for x in final_db["listing_facts"]),
                ("approved import missing from final db", listing_id),
            )
        elif tool == "record_workspace_memory":
            content = (result.get("after") or {}).get("content")
            require(
                content in final_db["memories"],
                ("approved memory missing from final db", content),
            )
        elif tool == "update_workspace_preferences":
            budget = (result.get("after") or {}).get("max_monthly_rent_cny")
            require(
                final_db["budget"] == budget,
                ("approved budget missing from final db", budget),
            )


def assert_case(
    case: str, turns: list[dict], source_turns: list[dict] | None = None
) -> None:
    """Verify full dialogue evidence for one evaluated case against dialogue_cases.json."""
    specs = source_turns if source_turns is not None else _load_cases()[case]["turns"]
    require(len(turns) == len(specs), "wrong number of turns")
    history: list[dict] = []
    for index, (turn, spec) in enumerate(zip(turns, specs, strict=True)):
        ctx = f"{case} turn {index + 1}"
        prev_db = turns[index - 1]["db"] if index > 0 else None
        searches, _ = _verify_turn_envelope(turn, spec, prev_db, ctx)
        _verify_approvals(turns, specs, index, spec, history, ctx)
        expected = spec["expect"]
        _verify_searches(turn, spec, expected, searches, ctx)
        if "shortest_commute" in expected:
            _verify_comparison(turns, index, expected, spec, ctx)
        _verify_reply(turns, turn, expected, searches, ctx)
    _verify_case_invariants(turns)


def _workspace_search_traces(turn: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_traces = turn.get("new_traces")
    if not isinstance(raw_traces, list):
        return []
    return [
        dict(t)
        for t in raw_traces
        if isinstance(t, Mapping)
        and t.get("tool") == "search_listings"
        and t.get("scope") == "workspace"
        and t.get("status") in (None, "completed")
    ]


def _extract_shown_workspace_ids(
    ws_trace: Mapping[str, Any], expected_ws: Mapping[str, Any], context: object
) -> tuple[set[str], dict[str, str]]:
    _verify_search_trace(dict(ws_trace), dict(expected_ws), (context, "turn 1"))
    shown_items = list(ws_trace.get("match_facts") or ()) + list(
        ws_trace.get("pending_facts") or ()
    )
    id_to_title: dict[str, str] = {}
    for item in shown_items:
        require(isinstance(item, Mapping), (context, "invalid prior search item"))
        assert isinstance(item, Mapping)
        item_id = item.get("id")
        title = item.get("title")
        require(
            isinstance(item_id, str)
            and bool(item_id)
            and isinstance(title, str)
            and bool(title)
            and item_id not in id_to_title,
            (context, "invalid or duplicate prior search id", item_id),
        )
        assert isinstance(item_id, str) and isinstance(title, str)
        id_to_title[item_id] = title
    expected_total = len(expected_ws["matches"]) + len(expected_ws["pending"])
    require(
        len(id_to_title) == expected_total,
        (context, "prior shown id count mismatch", len(id_to_title), expected_total),
    )
    return set(id_to_title), id_to_title


def _verify_exact_ids(raw: object, expected: set[str], context: object) -> None:
    require(
        isinstance(raw, list)
        and len(raw) == len(expected)
        and all(isinstance(value, str) for value in raw)
        and {value.strip() for value in raw} == expected,
        context,
    )


def _verify_dedup_search_reasoning(
    turn: Mapping[str, Any],
    prior_shown_ids: set[str],
    expected_criteria: Mapping[str, Any],
    context: object,
) -> None:
    reasoning = turn.get("reasoning")
    require(isinstance(reasoning, list), (context, "missing reasoning"))
    assert isinstance(reasoning, list)
    calls = [
        a
        for step in reasoning
        if isinstance(step, Mapping) and isinstance(step.get("arguments"), list)
        for a in step["arguments"]
        if isinstance(a, Mapping) and a.get("tool") == "search_listings"
    ]
    require(
        len(calls) == 1,
        (context, "unexpected search_listings call count", len(calls)),
    )
    args = calls[0].get("args")
    require(isinstance(args, Mapping), (context, "missing search_listings args"))
    assert isinstance(args, Mapping)
    require(args.get("scope") == "workspace", (context, "unexpected requested scope"))
    require(
        args.get("max_monthly_rent_cny")
        == expected_criteria.get("max_monthly_rent_cny"),
        (context, "missing or wrong requested budget"),
    )
    require(args.get("page", 1) == 1, (context, "unexpected requested page"))
    for key in (
        "city",
        "lease_months",
        "destination_address",
        "district",
        "keyword",
        "district_max_rent_overrides",
    ):
        value = args.get(key)
        if value is not None and value != "":
            require(
                value
                == expected_criteria.get(key, dict(_CRITERIA_EMPTY_DEFAULTS).get(key)),
                (context, "unexpected requested filter", key),
            )
    _verify_exact_ids(
        args.get("exclude_ids"), prior_shown_ids, (context, "requested exclude_ids")
    )


def _verify_dedup_excluded_items(
    details: Mapping[str, Any],
    structured: Mapping[str, Any],
    prior_shown_ids: set[str],
    id_to_title: Mapping[str, str],
    context: object,
) -> None:
    excluded_items = details.get("excluded")
    require(
        isinstance(excluded_items, list)
        and len(excluded_items) == len(prior_shown_ids),
        (context, "excluded items count mismatch"),
    )
    assert isinstance(excluded_items, list)
    excluded_item_ids: set[str] = set()
    for item in excluded_items:
        require(isinstance(item, Mapping), (context, "invalid excluded item"))
        assert isinstance(item, Mapping)
        item_id = item.get("id")
        require(
            isinstance(item_id, str) and item_id in prior_shown_ids,
            (context, "excluded item id mismatch", item_id),
        )
        assert isinstance(item_id, str)
        require(
            item.get("title") == id_to_title.get(item_id),
            (context, "excluded item title mismatch", item_id),
        )
        excluded_item_ids.add(item_id)
        reasons = item.get("exclusion_reasons")
        require(
            isinstance(reasons, list) and bool(reasons),
            (context, "missing exclusion_reasons", item_id),
        )
        assert isinstance(reasons, list)
        for reason in reasons:
            require(
                isinstance(reason, Mapping)
                and reason.get("code") == "excluded_by_request",
                (context, "unexpected exclusion reason", item_id, reason),
            )
    require(
        excluded_item_ids == prior_shown_ids,
        (context, "excluded items do not cover prior shown ids"),
    )
    _verify_exact_ids(
        structured.get("excluded_ids"),
        prior_shown_ids,
        (context, "structured excluded_ids"),
    )


def _verify_dedup_search_stats(stats: Any, count: int, context: object) -> None:
    expected = {
        "matched_count": 0,
        "pending_count": 0,
        "excluded_count": count,
        "total_candidates_scanned": count,
        "matched_returned_count": 0,
        "pending_returned_count": 0,
        "stats_scope": "full_source",
        "scope_coverage": "full",
        "has_more": False,
        "is_partial_page": False,
        "page": 1,
        "display_scope": "all",
    }
    require(isinstance(stats, Mapping), (context, "missing search stats"))
    for key, value in expected.items():
        require(stats.get(key) == value, (context, "invalid search stat", key))


def _verify_dedup_search_receipt(
    turn: Mapping[str, Any],
    trace: Mapping[str, Any],
    prior_shown_ids: set[str],
    id_to_title: Mapping[str, str],
    context: object,
) -> None:
    for field in ("matches", "match_facts", "pending", "pending_facts"):
        require(trace.get(field) == [], (context, "non-empty trace field", field))
    db = turn.get("db")
    listing_facts = db.get("listing_facts") if isinstance(db, Mapping) else None
    require(isinstance(listing_facts, list), (context, "missing listing_facts"))
    assert isinstance(listing_facts, list)
    db_ids = {
        item.get("id")
        for item in listing_facts
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }
    require(
        len(listing_facts) == len(prior_shown_ids) and db_ids == prior_shown_ids,
        (context, "remaining or mismatched candidates in db"),
    )

    tool_events = turn.get("tool_events")
    require(isinstance(tool_events, list), (context, "missing tool_events receipt"))
    assert isinstance(tool_events, list)
    search_events = [
        ev
        for ev in tool_events
        if isinstance(ev, Mapping) and ev.get("tool_name") == "search_listings"
    ]
    require(len(search_events) == 1, (context, "unexpected search tool_events count"))
    ev = search_events[0]
    require(ev.get("status") == "completed", (context, "invalid status"))
    details = ev.get("details")
    structured = ev.get("structured")
    require(isinstance(details, Mapping), (context, "missing tool_event details"))
    require(
        isinstance(structured, Mapping) and bool(structured),
        (context, "missing tool_event structured receipt"),
    )
    assert isinstance(details, Mapping) and isinstance(structured, Mapping)
    for payload in (details, structured):
        require(payload.get("scope") == "workspace", (context, "receipt scope"))
        require(
            payload.get("empty_reason") == "all_excluded",
            (context, "empty_reason not all_excluded"),
        )
        require(
            payload.get("partial") is False
            and (payload.get("applied_criteria") or {}).get("effective")
            == trace.get("criteria"),
            (context, "partial or inconsistent receipt"),
        )
    require(details.get("matches") == [], (context, "non-empty details matches"))
    require(
        details.get("pending_confirmation") == [],
        (context, "non-empty details pending"),
    )
    require(structured.get("match_ids") == [], (context, "non-empty match_ids"))
    require(structured.get("pending_ids") == [], (context, "non-empty pending_ids"))
    require(
        structured.get("stats") == details.get("stats"),
        (context, "structured stats mismatch"),
    )
    _verify_dedup_search_stats(details.get("stats"), len(prior_shown_ids), context)
    _verify_dedup_excluded_items(
        details, structured, prior_shown_ids, id_to_title, context
    )


def verify_core_05_t2_workspace_search(
    turns: Sequence[Mapping[str, Any]],
    expected_ws: Mapping[str, Any],
    context: object,
) -> dict[str, Any]:
    """Return the verified comparison basis for a requery or a fully exhausted batch."""
    searches = _workspace_search_traces(turns[1])
    require(len(searches) == 1, (context, "missing unique workspace search"))
    current = searches[0]
    if not current["criteria"].get("exclude_ids"):
        _verify_search_trace(current, dict(expected_ws), context)
        return current

    # Only the exclusion list may differ from the normal search conditions.
    prior = _workspace_search_traces(turns[0])
    require(len(prior) == 1, (context, "missing prior workspace search"))
    shown_ids, titles = _extract_shown_workspace_ids(prior[0], expected_ws, context)
    criteria = current["criteria"]
    _verify_search_trace(current, None, context)
    _verify_criteria(
        {**criteria, "exclude_ids": []}, expected_ws["effective_criteria"], context
    )
    require(criteria.get("page", 1) == 1, (context, "unexpected page"))
    _verify_exact_ids(
        criteria["exclude_ids"], shown_ids, (context, "effective exclude_ids")
    )
    _verify_dedup_search_reasoning(
        turns[1], shown_ids, expected_ws["effective_criteria"], context
    )
    _verify_dedup_search_receipt(turns[1], current, shown_ids, titles, context)
    return prior[0]


def _verify_model_turn_completed(turn: dict, ctx: str) -> None:
    require(turn["pending_card"] is None, (ctx, "completed turn has pending_card"))
    require(
        turn["task_status"] == "completed", (ctx, "task status", turn["task_status"])
    )
    reply = turn.get("reply")
    require(isinstance(reply, str) and bool(reply.strip()), (ctx, "empty final reply"))


def _verify_model_core_05(turns: list[dict], specs: list[dict]) -> None:
    prior_search = None
    for index, (turn, spec) in enumerate(zip(turns, specs, strict=True)):
        ctx = f"core-05 turn {index + 1}"
        require(turn.get("input") == spec["input"], (ctx, "input"))
        require(
            turn["decision"] is None and turn["decision_card_id"] is None,
            (ctx, "unexpected decision"),
        )
        require(turn["approvals"] == [], (ctx, "unexpected approvals"))
        _verify_model_turn_completed(turn, ctx)

        db = turn["db"]
        require(db["appointments"] == 0, (ctx, "unexpected appointment"))
        require(db["memories"] == [], (ctx, "unexpected memories"))
        require(
            db["budget"] == 4000 and db["workspace"]["max_monthly_rent_cny"] == 4000,
            (ctx, "long-term budget mutated"),
        )
        _verify_workspace_defaults(db, ctx)
        require(
            all(_is_executed_readonly_trace(t) for t in turn["new_traces"]),
            (ctx, "unexpected write or non-completed trace"),
        )

        expected = spec["expect"]
        if index == 3:
            require(not turn["new_traces"], (ctx, "clarification called tools"))
            require(
                not turn["platform_requests"], (ctx, "clarification queried platform")
            )
            continue

        searches, _ = _collect_search_traces(turn, ctx)
        if index == 0:
            require(
                set(searches) == {"workspace", "platform"},
                (ctx, "search scopes", list(searches)),
            )
            _verify_parallel_search_batch(turn, {"workspace", "platform"}, ctx)
            for scope, trace in searches.items():
                _verify_search_trace(
                    trace, expected["search_results"][scope], (ctx, scope)
                )
            _verify_platform_request_criteria(
                turn, searches["platform"]["criteria"], ctx
            )
        elif index == 1:
            require(
                list(searches) == ["workspace"],
                (ctx, "search scopes", list(searches)),
            )
            require(not turn["platform_requests"], (ctx, "unexpected platform request"))
            prior_search = verify_core_05_t2_workspace_search(
                turns, expected["search_results"]["workspace"], (ctx, "workspace")
            )
        elif index in (4, 5):
            require(
                list(searches) == ["workspace"],
                (ctx, "search scopes", list(searches)),
            )
            require(not turn["platform_requests"], (ctx, "unexpected platform request"))
            _verify_search_trace(
                searches["workspace"],
                expected["search_results"]["workspace"],
                (ctx, "workspace"),
            )
        elif index == 2:
            require(not turn["platform_requests"], (ctx, "unexpected platform request"))
            require("platform" not in searches, (ctx, "unexpected platform search"))
            if "workspace" in searches:
                _verify_search_trace(
                    searches["workspace"],
                    specs[1]["expect"]["search_results"]["workspace"],
                    (ctx, "workspace"),
                )
            compare_traces = [
                t for t in turn["new_traces"] if t["tool"] == "compare_listings"
            ]
            require(bool(compare_traces), (ctx, "missing compare_listings trace"))
            trace = compare_traces[-1]
            refs = ["安静庭院", "武林路开间", "黄龙阁一居"]
            trace_items = trace.get("items") or []
            require(
                len(trace_items) == len(refs)
                and all(x.get("classification") == "qualified" for x in trace_items),
                (ctx, "comparison items not all qualified under 4500"),
            )
            prior_search = searches.get("workspace", prior_search)
            require(prior_search is not None, (ctx, "missing prior workspace search"))
            assert prior_search is not None
            compare_calls = [
                a
                for c in turn.get("reasoning", [])
                if isinstance(c, dict)
                for a in (c.get("arguments") or [])
                if isinstance(a, dict) and a.get("tool") == "compare_listings"
            ]
            require(bool(compare_calls), (ctx, "missing compare_listings in reasoning"))
            call_args = compare_calls[-1].get("args") or {}
            best, items = _verify_comparison_facts(
                trace,
                call_args,
                prior_search,
                refs,
                expected["shortest_commute"],
                expected["result"]["effective_criteria"],
                ctx,
                enforce_workspace=True,
            )
            reply = turn["reply"]
            require(best in reply, (ctx, "comparison reply missing shortest", best))
            others = [x["title"] for x in items if x["title"] != best]
            for other in others:
                require(
                    f"{other} 最短" not in reply and f"{other}最短" not in reply,
                    (ctx, "wrong shortest listing in reply", other, reply),
                )


def _verify_model_pending_card(
    turns: list[dict], index: int, card: dict, ctx: str
) -> None:
    require(card.get("status") == "pending", (ctx, "pending card status"))
    tool = card.get("tool_name")
    if tool == "save_external_candidate":
        preview = card.get("preview") or {}
        args = preview if "items" in preview else (card.get("arguments") or preview)
        items = args.get("items") or []
        require(
            len(items) == 1 and items[0].get("title") == "西兴里开间",
            (ctx, "save target"),
        )
        fact = _find_platform_fact(turns, index, "西兴里开间")
        require(items[0].get("snapshot_id") == fact["snapshot_id"], (ctx, "snapshot"))
    elif tool == "import_listing":
        fields = _proposed_fields(card)
        require(
            fields.get("title") == "手录庭院"
            and fields.get("city") == "杭州"
            and fields.get("monthly_rent_cny") == 3500
            and fields.get("min_lease_months") == 6,
            (ctx, "import card fields", fields),
        )
    elif tool == "record_workspace_memory":
        fields = _proposed_fields(card)
        content = fields.get("content") or ""
        require("采光" in content, (ctx, "memory preview", content))
        require(
            fields.get("category") in ("preference", "decision", "fact"),
            (ctx, "memory category", fields.get("category")),
        )
    elif tool == "update_workspace_preferences":
        _verify_model_workspace_update_card(card, ctx)
    else:
        raise AssertionError((ctx, "unexpected pending tool", tool))


def _verify_model_workspace_update_card(card: dict, ctx: str) -> None:
    """Ensure update_workspace_preferences only sets budget=4500 with all other fields unchanged."""
    field_sets: list[dict] = []
    raw_args = card.get("arguments")
    if isinstance(raw_args, dict) and raw_args:
        field_sets.append(raw_args.get("after", raw_args))
    preview = card.get("preview")
    if isinstance(preview, dict):
        if "after" in preview:
            after = preview["after"]
            require(isinstance(after, dict), (ctx, "budget preview", after))
            field_sets.append(after)
        elif not field_sets and preview:
            field_sets.append(preview)
    require(bool(field_sets), (ctx, "budget preview", card))
    for fields in field_sets:
        budget = fields.get("max_monthly_rent_cny")
        require(
            isinstance(budget, int) and not isinstance(budget, bool) and budget == 4500,
            (ctx, "budget preview", fields),
        )
        for key, value in fields.items():
            if key == "max_monthly_rent_cny":
                continue
            require(
                key in _DEFAULT_WORKSPACE and value == _DEFAULT_WORKSPACE[key],
                (ctx, "unexpected workspace update field", key, value),
            )


def _verify_model_pending_card_order(
    card: dict, index: int, history: list[dict], ctx: str
) -> None:
    tool = card.get("tool_name")
    if index == 1:
        require(
            tool == "save_external_candidate",
            (ctx, "first pending card must be save_external_candidate", tool),
        )
    else:
        require(
            tool in _INDEPENDENT_WRITES,
            (ctx, "expected independent write", tool),
        )
        require(
            tool not in {item["tool"] for item in history},
            (ctx, "duplicate pending write", tool),
        )


def _verify_model_mixed_08_turns(
    turns: list[dict], specs: list[dict], *, require_final: bool
) -> list[dict]:
    history: list[dict] = []
    for index, (turn, spec) in enumerate(zip(turns, specs, strict=True)):
        ctx = f"mixed-08 turn {index + 1}"
        require(turn.get("input") == spec["input"], (ctx, "input"))
        db = turn["db"]
        require(db["appointments"] == 0, (ctx, "unexpected appointment"))
        _verify_workspace_defaults(db, ctx)

        if index == 0:
            require(
                turn["decision"] is None and turn["decision_card_id"] is None,
                (ctx, "unexpected decision"),
            )
            require(turn["approvals"] == [], (ctx, "unexpected approvals"))
            _verify_model_turn_completed(turn, ctx)
            require(len(db["listings"]) == 6, (ctx, "unexpected listing count"))
            require(db["budget"] == 4000, (ctx, "unexpected budget"))
            require(db["memories"] == [], (ctx, "unexpected memories"))
            require(
                all(_is_executed_readonly_trace(t) for t in turn["new_traces"]),
                (ctx, "unexpected trace on turn 1", turn["new_traces"]),
            )
            searches, _ = _collect_search_traces(turn, ctx)
            require(
                list(searches) == ["platform"],
                (ctx, "search scopes", list(searches)),
            )
            pf_trace = searches["platform"]
            _verify_search_trace(pf_trace, None, (ctx, "platform"))
            _same_titles(pf_trace["matches"], ["西兴里开间"], (ctx, "platform matches"))
            _same_titles(pf_trace["pending"], [], (ctx, "platform pending"))
            _verify_criteria(
                pf_trace["criteria"],
                {
                    "city": "杭州",
                    "lease_months": 12,
                    "destination_address": "杭州东站",
                    "max_monthly_rent_cny": 4000,
                },
                (ctx, "platform criteria"),
            )
            require(
                not any(x.get("snapshot_fallback") for x in pf_trace["match_facts"]),
                (ctx, "unexpected snapshot fallback"),
            )
            query = _verify_platform_request_criteria(turn, pf_trace["criteria"], ctx)
            require(
                query["providers"] == ["anjuke"]
                and query["skip_district_priority"] is True,
                (ctx, "platform source", query),
            )
            continue

        require(not turn["platform_requests"], (ctx, "unexpected platform request"))
        searches, _ = _collect_search_traces(turn, ctx, allow_skipped=(index == 2))
        require("platform" not in searches, (ctx, "unexpected platform search"))

        if index == 1:
            require(
                turn["decision"] is None and turn["decision_card_id"] is None,
                (ctx, "unexpected decision"),
            )
            require(turn["db"] == turns[0]["db"], (ctx, "db changed before approval"))
            require(
                all(_is_executed_readonly_trace(t) for t in turn["new_traces"]),
                (ctx, "unexpected trace before decision", turn["new_traces"]),
            )
        else:
            prior = turns[index - 1]["pending_card"]
            require(prior is not None, (ctx, "missing prior pending card"))
            assert prior is not None
            require(turn["decision_card_id"] == prior["id"], (ctx, "approval target"))
            expected_decision = (
                "reject"
                if prior["tool_name"] == "save_external_candidate"
                else "approve"
            )
            require(
                prior["tool_name"] == "save_external_candidate"
                or prior["tool_name"] in _INDEPENDENT_WRITES,
                (ctx, "unexpected approval tool", prior["tool_name"]),
            )
            require(turn["decision"] == expected_decision, (ctx, "decision"))
            status = "rejected" if expected_decision == "reject" else "completed"
            history.append(
                {"id": prior["id"], "tool": prior["tool_name"], "status": status}
            )
            _verify_write_transition(
                turns,
                index,
                prior,
                ctx,
                allow_skipped_on_reject=True,
                read_only_tools=_READ_ONLY_TOOLS,
            )

        _verify_approval_history(turn, history, ctx)
        card = turn["pending_card"]
        if index < 5:
            require(
                card is not None and turn["task_status"] == "waiting_approval",
                (ctx, "expected waiting_approval", turn["task_status"]),
            )
            assert card is not None
            _verify_model_pending_card_order(card, index, history, ctx)
            _verify_model_pending_card(turns, index, card, ctx)
        else:
            require(require_final, (ctx, "unexpected final turn in prefix"))
            _verify_model_turn_completed(turn, ctx)
            require(
                len(history) == 4
                and {item["tool"] for item in history}
                == {"save_external_candidate", *_INDEPENDENT_WRITES},
                (ctx, "incomplete approval set", history),
            )
            require(
                list(searches) == ["workspace"],
                (ctx, "final search must be workspace-only", list(searches)),
            )
            ws_trace = searches["workspace"]
            _verify_search_trace(
                ws_trace,
                {
                    **specs[5]["expect"]["search_results"]["workspace"],
                    "effective_criteria": {
                        "city": "杭州",
                        "lease_months": 12,
                        "destination_address": "杭州东站",
                        "max_monthly_rent_cny": 4500,
                    },
                },
                (ctx, "workspace"),
            )
            require(
                not any(x.get("snapshot_fallback") for x in ws_trace["match_facts"]),
                (ctx, "unexpected snapshot fallback"),
            )
            require(len(db["listings"]) == 7, (ctx, "final listing count"))
            require("西兴里开间" not in db["listings"], (ctx, "rejected listing saved"))
            imported = [x for x in db["listing_facts"] if x["title"] == "手录庭院"]
            require(
                len(imported) == 1
                and imported[0]["city"] == "杭州"
                and imported[0]["monthly_rent_cny"] == 3500
                and imported[0]["min_lease_months"] == 6
                and imported[0]["source_kind"] == "agent",
                (ctx, "imported listing db mismatch", imported),
            )
            require(
                db["budget"] == 4500
                and db["workspace"]["max_monthly_rent_cny"] == 4500,
                (ctx, "final budget mismatch"),
            )
            require(
                len(db["memories"]) == 1 and "采光" in db["memories"][0],
                (ctx, "final memories mismatch", db["memories"]),
            )
    return history


def _verify_model_mixed_08(turns: list[dict], specs: list[dict]) -> None:
    _verify_model_mixed_08_turns(turns, specs, require_final=True)


def validate_model_decision(
    case: str, turns: list[dict], card: dict, decision: str
) -> None:
    """Validate a pending approval decision before posting it in real-model evals."""
    require(case in _MODEL_CASES, f"unsupported model case: {case}")
    require(case == "mixed-08", (case, "unexpected approval decision", decision))
    require(
        isinstance(turns, list) and bool(turns),
        (case, "missing completed turns before decision"),
    )
    specs = _load_cases()[case]["turns"]
    require(
        2 <= len(turns) < len(specs),
        (case, "unexpected decision turn count", len(turns)),
    )
    history = _verify_model_mixed_08_turns(
        turns, specs[: len(turns)], require_final=False
    )
    _verify_case_invariants(turns)

    last_index = len(turns) - 1
    ctx = f"{case} turn {len(turns)}"
    last_card = turns[last_index]["pending_card"]
    require(isinstance(last_card, dict), (ctx, "missing pending_card"))
    assert isinstance(last_card, dict)
    require(
        isinstance(card, dict)
        and bool(card.get("id"))
        and card.get("id") == last_card.get("id"),
        (ctx, "decision card id mismatch"),
    )
    require(
        card.get("tool_name") == last_card.get("tool_name"),
        (ctx, "decision card tool mismatch"),
    )
    _verify_model_pending_card_order(card, last_index, history, ctx)
    _verify_model_pending_card(turns, last_index, card, ctx)

    expected_decision = "reject" if len(turns) == 2 else "approve"
    require(
        decision == expected_decision,
        (ctx, "decision", decision, expected_decision),
    )


def assert_model_case(case: str, turns: list[dict]) -> None:
    """Verify strict business facts for real-model V2 runs of core-05 and mixed-08.

    Unlike assert_case, this allows natural prose variation, variable call counts/IDs,
    reordered independent writes, and platform-first parallel completion, while
    leaving uncheckable prose semantics (e.g. soft-preference wording, clarification
    nuance, and prose pending/exclusion narration) out of brittle regex assertions.
    """
    require(case in _MODEL_CASES, f"unsupported model case: {case}")
    require(isinstance(turns, list), (case, "turns must be a list"))
    specs = _load_cases()[case]["turns"]
    require(
        len(turns) == len(specs),
        (case, "wrong number of turns", len(turns), len(specs)),
    )
    if case == "core-05":
        _verify_model_core_05(turns, specs)
    else:
        _verify_model_mixed_08(turns, specs)
    _verify_case_invariants(turns)
