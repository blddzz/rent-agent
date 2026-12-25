"""Red-green tests for intent-based V2 offline diagnostic matching & assessment."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.llm import (
    ModelRequest,
    ModelResponse,
    ResponseCompletedEvent,
    TextBlock,
    TextDeltaEvent,
    TokenUsage,
    ToolCallBlock,
    ToolCallEvent,
    ToolResultBlock,
)
from evals.v2_dialogue_assessment import assess_dialogue_case
from evals.v2_dialogue_judge import assert_case, assert_model_case
from evals.v2_dialogue_offline import (
    INPUTS,
    DialogueTurnFailure,
    OfflineModel,
    execute_v2_case,
    offline_only,
)


def _run_offline_with_intents(
    case: str,
    root: Path,
    model: Any,
) -> dict[str, Any]:
    with offline_only():
        return execute_v2_case(
            case,
            root,
            model_provider=model,
            call_counter=lambda: len(model.calls),
            reasoning_extractor=lambda start, _msgs: model.calls[start:],
            include_trace_status=True,
            fail_on_terminal_error=True,
            match_intents=True,
        )


def _last_user(request: ModelRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            text = "".join(b.text for b in message.content if isinstance(b, TextBlock))
            if not text.startswith("【最新动态工作区】"):
                return text
    return ""


def _turn_tool_results(request: ModelRequest) -> list[ToolResultBlock]:
    blocks: list[ToolResultBlock] = []
    for message in reversed(request.messages):
        if message.role == "user":
            text = "".join(b.text for b in message.content if isinstance(b, TextBlock))
            if not text.startswith("【最新动态工作区】"):
                break
        if message.role == "tool":
            blocks.extend(b for b in message.content if isinstance(b, ToolResultBlock))
    return list(reversed(blocks))


def _all_tool_payloads(request: ModelRequest, name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role != "tool":
            continue
        for block in message.content:
            if isinstance(block, ToolResultBlock) and block.name == name:
                with contextlib.suppress(json.JSONDecodeError):
                    out.append(json.loads(block.content))
    return out


class ScriptedLocalModel:
    """Minimal local ModelProvider double driven by per-turn tool/reply handlers."""

    def __init__(self, planner: Any) -> None:
        self._planner = planner
        self.calls: list[dict[str, Any]] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        response = None
        for event in self.stream(request):
            if isinstance(event, ResponseCompletedEvent):
                response = event.response
        if response is None:
            raise RuntimeError("model did not complete")
        return response

    def stream(self, request: ModelRequest, *, cancel_event: Event | None = None):
        user = _last_user(request)
        results = _turn_tool_results(request)
        calls, reply = self._planner(request, user, results)
        self.calls.append(
            {
                "user": user,
                "after": [b.name for b in results],
                "calls": [name for name, _ in calls],
                "arguments": [{"tool": name, "args": args} for name, args in calls],
            }
        )
        usage = TokenUsage(input_tokens=24, output_tokens=12, total_tokens=36)
        if calls:
            blocks = tuple(
                ToolCallBlock(
                    id=f"local_{len(self.calls)}_{i}", name=name, arguments=args
                )
                for i, (name, args) in enumerate(calls)
            )
            for block in blocks:
                yield ToolCallEvent(call=block)
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=blocks,
                    stop_reason="tool_use",
                    usage=usage,
                    provider_model="local-double",
                )
            )
        else:
            yield TextDeltaEvent(text=reply)
            yield ResponseCompletedEvent(
                response=ModelResponse(
                    content=(TextBlock(text=reply),),
                    stop_reason="stop",
                    usage=usage,
                    provider_model="local-double",
                )
            )


def _xixing_snapshot_id(request: ModelRequest) -> str:
    for payload in reversed(_all_tool_payloads(request, "search_listings")):
        if payload.get("scope") == "platform":
            for item in payload.get("matches", []):
                if item.get("title") == "西兴里开间":
                    return str(item["snapshot_id"])
    raise AssertionError("missing 西兴里开间 snapshot_id")


def _mixed_08_turn1_call(
    request: ModelRequest, user: str, results: list[ToolResultBlock]
) -> tuple[list[tuple[str, dict[str, Any]]], str] | None:
    if user != INPUTS["mixed-08"][0]:
        return None
    if not results:
        return (
            [
                (
                    "search_listings",
                    {
                        "scope": "platform",
                        "providers": ["anjuke"],
                        "skip_district_priority": True,
                    },
                )
            ],
            "",
        )
    return [], "已查到安居客杭州平台房源：西兴里开间。"


def _make_reordered_mixed_08_model(
    order: tuple[str, ...],
    *,
    use_skipped_batch_replan: bool = False,
    memory_args: dict[str, Any] | None = None,
) -> ScriptedLocalModel:
    """Build a local fake model emitting mixed-08 Turn 2 writes in any order."""

    mem_payload = (
        dict(memory_args)
        if memory_args is not None
        else {"category": "preference", "content": "优先采光", "pinned": False}
    )

    def build_call(request: ModelRequest, tool: str) -> tuple[str, dict[str, Any]]:
        if tool == "save_external_candidate":
            return (
                "save_external_candidate",
                {"snapshot_ids": [_xixing_snapshot_id(request)]},
            )
        if tool == "import_listing":
            return (
                "import_listing",
                {
                    "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
            )
        if tool == "record_workspace_memory":
            return ("record_workspace_memory", dict(mem_payload))
        if tool == "update_workspace_preferences":
            return ("update_workspace_preferences", {"max_monthly_rent_cny": 4500})
        raise ValueError(tool)

    def planner(
        request: ModelRequest, user: str, results: list[ToolResultBlock]
    ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
        t1 = _mixed_08_turn1_call(request, user, results)
        if t1 is not None:
            return t1
        assert user == INPUTS["mixed-08"][1]
        if not results:
            if use_skipped_batch_replan:
                batch = [build_call(request, t) for t in order]
                # Include dependent manage_viewing right after save_external_candidate in initial batch.
                save_idx = order.index("save_external_candidate")
                batch.insert(
                    save_idx + 1,
                    (
                        "manage_viewing",
                        {
                            "operation": "create",
                            "listing_ref": "西兴里开间",
                            "slot": {
                                "starts_at": "2035-06-05T09:00:00+08:00",
                                "ends_at": "2035-06-05T09:30:00+08:00",
                            },
                        },
                    ),
                )
                batch.append(("search_listings", {"scope": "workspace"}))
                return batch, ""
            return [build_call(request, order[0])], ""

        executed_writes = [
            b.name
            for b in results
            if b.name != "search_listings" and not b.content.startswith("原计划已跳过")
        ]
        # Check if we still need to emit the next write in `order`.
        remaining = [t for t in order if t not in executed_writes]
        if remaining:
            if use_skipped_batch_replan:
                return [
                    *[build_call(request, t) for t in remaining],
                    ("search_listings", {"scope": "workspace"}),
                ], ""
            return [build_call(request, remaining[0])], ""

        if not any(
            b.name == "search_listings" and not b.content.startswith("原计划已跳过")
            for b in results
        ):
            return [("search_listings", {"scope": "workspace"})], ""

        return [], (
            f"已跳过西兴里开间的约看，已补录手录庭院，已记录{mem_payload['content']}，"
            "已将长期月租上限更新为 4500 元，工作区满足条件的有武林路开间、黄龙阁一居、手录庭院；"
            "城北公寓待补全。"
        )

    return ScriptedLocalModel(planner)


@pytest.mark.parametrize(
    ("order", "use_batch"),
    [
        (
            (
                "import_listing",
                "save_external_candidate",
                "record_workspace_memory",
                "update_workspace_preferences",
            ),
            False,
        ),
        (
            (
                "update_workspace_preferences",
                "record_workspace_memory",
                "import_listing",
                "save_external_candidate",
            ),
            False,
        ),
        (
            (
                "import_listing",
                "save_external_candidate",
                "record_workspace_memory",
                "update_workspace_preferences",
            ),
            True,
        ),
    ],
)
def test_diagnostic_allows_independent_writes_before_save_and_skipped_replan(
    tmp_path: Path, order: tuple[str, ...], use_batch: bool
):
    model = _make_reordered_mixed_08_model(order, use_skipped_batch_replan=use_batch)
    result = _run_offline_with_intents("mixed-08", tmp_path, model)
    turns = result["turns"]

    assert len(turns) == 6
    decisions = [t["decision"] for t in turns]
    assert decisions.count("reject") == 1
    assert decisions.count("approve") == 3
    # Verify chronological per-turn real decisions matched the actual pending card!
    for idx in range(2, 6):
        prior_card = turns[idx - 1]["pending_card"]
        assert prior_card is not None
        expected_dec = (
            "reject"
            if prior_card["tool_name"] == "save_external_candidate"
            else "approve"
        )
        assert turns[idx]["decision"] == expected_dec
        assert turns[idx]["decision_card_id"] == prior_card["id"]

    final_db = turns[-1]["db"]
    assert final_db["budget"] == 4500
    assert final_db["appointments"] == 0
    assert "西兴里开间" not in final_db["listings"]
    assert "手录庭院" in final_db["listings"]
    assert final_db["memories"] == ["优先采光"]

    # Intent-based assessment achieves the goal via equivalent_reordered,
    # while strict judges truthfully fail side-by-side!
    assessment = assess_dialogue_case(
        "mixed-08",
        turns,
        failure=None,
        platform_queries=int(result["platform_queries"]),
        match_intents=True,
    )
    assert assessment["overall_status"] == "passed"
    assert assessment["execution_order"]["status"] == "equivalent_reordered"
    with pytest.raises(AssertionError):
        assert_case("mixed-08", turns)
    with pytest.raises(AssertionError):
        assert_model_case("mixed-08", turns)


def test_offline_intent_baseline_passes_both_assessment_and_strict(tmp_path: Path):
    from evals import v2_dialogue_offline

    for removed_attr in (
        "run_diagnostic_case",
        "_run_strict_check",
        "_safe_strict_error_label",
    ):
        assert not hasattr(v2_dialogue_offline, removed_attr)

    for case in ("core-05", "mixed-08"):
        model = OfflineModel(case)
        result = _run_offline_with_intents(case, tmp_path / case, model)
        turns = result["turns"]
        assessment = assess_dialogue_case(
            case,
            turns,
            failure=None,
            platform_queries=int(result["platform_queries"]),
            match_intents=True,
        )
        assert assessment["overall_status"] == "passed"
        order = assessment["execution_order"]
        if case == "core-05":
            scopes = [trace["scope"] for trace in turns[0]["new_traces"]]
            assert sorted(scopes) == ["platform", "workspace"]
            if scopes[0] == "platform":
                assert order["status"] == "equivalent_reordered"
                assert order["tags"] == ["parallel_completion_reordered"]
            else:
                assert order["status"] == "canonical"
        else:
            assert order["status"] == "canonical"
        assert_case(case, turns)
        assert_model_case(case, turns)


@pytest.mark.parametrize(
    "bad_proposal",
    [
        "wrong_save_target_via_platform",
        "unauthorized_early_save_turn1",
        "unauthorized_budget_city_mutation",
        "unauthorized_budget_null_destination",
        "unauthorized_import_extra_field",
        "wrong_import_rent",
        "wrong_memory_category",
        "memory_negated_light",
        "memory_extra_high_price",
        "memory_paraphrase_decision_pinned",
        "memory_wrong_category_decision",
        "memory_wrong_pinned_true",
        "viewing_after_reject",
        "duplicate_import_after_approve",
        "core_05_unexpected_write",
    ],
)
def test_match_intents_aborts_before_posting_wrong_decision_and_preserves_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_proposal: str
):
    from datetime import UTC, date, datetime

    from pydantic import HttpUrl

    from app.rental import listings
    from evals import v2_dialogue_offline

    posted_decisions: list[str] = []
    orig_post = TestClient.post

    def spy_post(self: TestClient, url: str, *args: Any, **kwargs: Any) -> Any:
        if "/approvals/" in str(url) and str(url).endswith("/decision"):
            posted_decisions.append(str(url))
        return orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", spy_post)

    if bad_proposal == "wrong_save_target_via_platform":
        from app.integrations.listing_sources import (
            ExternalSearchResult,
            ExternalSourceResult,
        )

        orig_iter = v2_dialogue_offline.OfflinePlatform.iter_search

        def iter_with_extra_listing(self, query):
            extra = listings.Listing(
                id="offline_other",
                title="滨江春晓一居",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3900,
                min_lease_months=6,
                address="滨江区示例路",
                source_kind="external",
                source_name="安居客",
                snapshot_date=date(2026, 12, 16),
                external_source=listings.ExternalSource(
                    provider="anjuke",
                    reference="offline_other",
                    url=HttpUrl("https://example.invalid/other"),
                    queried_at=datetime(2026, 12, 16, 4, tzinfo=UTC),
                    rent_from_cny=3900,
                    rent_to_cny=3900,
                ),
            )
            for event in orig_iter(self, query):
                if (
                    isinstance(event, (ExternalSourceResult, ExternalSearchResult))
                    and query.city == "杭州"
                ):
                    yield event.model_copy(update={"matches": [*event.matches, extra]})
                else:
                    yield event

        monkeypatch.setattr(
            v2_dialogue_offline.OfflinePlatform, "iter_search", iter_with_extra_listing
        )

    case = "core-05" if bad_proposal == "core_05_unexpected_write" else "mixed-08"

    def planner(
        request: ModelRequest, user: str, results: list[ToolResultBlock]
    ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
        if case == "core-05":
            return [
                ("update_workspace_preferences", {"max_monthly_rent_cny": 4500})
            ], ""
        if (
            bad_proposal == "unauthorized_early_save_turn1"
            and user == INPUTS["mixed-08"][0]
        ):
            if not results:
                return (
                    [
                        (
                            "search_listings",
                            {
                                "scope": "platform",
                                "providers": ["anjuke"],
                                "skip_district_priority": True,
                            },
                        )
                    ],
                    "",
                )
            return (
                [
                    (
                        "save_external_candidate",
                        {"snapshot_ids": [_xixing_snapshot_id(request)]},
                    )
                ],
                "",
            )
        t1 = _mixed_08_turn1_call(request, user, results)
        if t1 is not None:
            return t1
        if not results:
            if bad_proposal == "wrong_save_target_via_platform":
                other_sid = next(
                    item["snapshot_id"]
                    for payload in reversed(
                        _all_tool_payloads(request, "search_listings")
                    )
                    if payload.get("scope") == "platform"
                    for item in payload.get("matches", [])
                    if item.get("title") == "滨江春晓一居"
                )
                return [("save_external_candidate", {"snapshot_ids": [other_sid]})], ""
            if bad_proposal == "unauthorized_budget_city_mutation":
                return (
                    [
                        (
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500, "city": "上海"},
                        )
                    ],
                    "",
                )
            if bad_proposal == "unauthorized_budget_null_destination":
                return (
                    [
                        (
                            "update_workspace_preferences",
                            {"max_monthly_rent_cny": 4500, "destination_address": None},
                        )
                    ],
                    "",
                )
            if bad_proposal == "unauthorized_import_extra_field":
                return (
                    [
                        (
                            "import_listing",
                            {
                                "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                                "extracted": {
                                    "title": "手录庭院",
                                    "city": "杭州",
                                    "monthly_rent_cny": 3500,
                                    "min_lease_months": 6,
                                    "district": "西湖区",
                                },
                            },
                        )
                    ],
                    "",
                )
            if bad_proposal == "wrong_import_rent":
                return (
                    [
                        (
                            "import_listing",
                            {
                                "source_text": "手录房源：手录庭院，杭州，月租3600，租期6个月",
                                "extracted": {
                                    "title": "手录庭院",
                                    "city": "杭州",
                                    "monthly_rent_cny": 3600,
                                    "min_lease_months": 6,
                                },
                            },
                        )
                    ],
                    "",
                )
            if bad_proposal == "wrong_memory_category":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {"category": "dealbreaker", "content": "优先采光"},
                        )
                    ],
                    "",
                )
            if bad_proposal == "memory_negated_light":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {"category": "preference", "content": "不在意采光"},
                        )
                    ],
                    "",
                )
            if bad_proposal == "memory_extra_high_price":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {
                                "category": "preference",
                                "content": "优先采光，另外必须接受高价",
                            },
                        )
                    ],
                    "",
                )
            if bad_proposal == "memory_paraphrase_decision_pinned":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {
                                "category": "decision",
                                "content": "优先考虑采光",
                                "pinned": True,
                            },
                        )
                    ],
                    "",
                )
            if bad_proposal == "memory_wrong_category_decision":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {"category": "decision", "content": "优先采光"},
                        )
                    ],
                    "",
                )
            if bad_proposal == "memory_wrong_pinned_true":
                return (
                    [
                        (
                            "record_workspace_memory",
                            {
                                "category": "preference",
                                "content": "优先采光",
                                "pinned": True,
                            },
                        )
                    ],
                    "",
                )
            if bad_proposal == "viewing_after_reject":
                return (
                    [
                        (
                            "save_external_candidate",
                            {"snapshot_ids": [_xixing_snapshot_id(request)]},
                        )
                    ],
                    "",
                )
            if bad_proposal == "duplicate_import_after_approve":
                return (
                    [
                        (
                            "import_listing",
                            {
                                "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                                "extracted": {
                                    "title": "手录庭院",
                                    "city": "杭州",
                                    "monthly_rent_cny": 3500,
                                    "min_lease_months": 6,
                                },
                            },
                        )
                    ],
                    "",
                )
        if bad_proposal == "viewing_after_reject":
            return (
                [
                    (
                        "manage_viewing",
                        {
                            "operation": "create",
                            "listing_ref": "武林路开间",
                            "slot": {
                                "starts_at": "2035-06-05T09:00:00+08:00",
                                "ends_at": "2035-06-05T09:30:00+08:00",
                            },
                        },
                    )
                ],
                "",
            )
        if bad_proposal == "duplicate_import_after_approve":
            return (
                [
                    (
                        "import_listing",
                        {
                            "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                            "extracted": {
                                "title": "手录庭院",
                                "city": "杭州",
                                "monthly_rent_cny": 3500,
                                "min_lease_months": 6,
                            },
                        },
                    )
                ],
                "",
            )
        return [], "done"

    model = ScriptedLocalModel(planner)
    with pytest.raises(DialogueTurnFailure) as exc_info:
        execute_v2_case(
            case,
            tmp_path,
            model_provider=model,
            match_intents=True,
            include_trace_status=True,
            fail_on_terminal_error=True,
        )

    err = exc_info.value
    assert err.stage == "approval"
    assert len(err.turns) >= 1
    if bad_proposal in ("viewing_after_reject", "duplicate_import_after_approve"):
        assert len(posted_decisions) == 1
    else:
        assert posted_decisions == []

    last_db = err.turns[-1]["db"]
    assert last_db["appointments"] == 0
    assert last_db["budget"] == 4000
    assert last_db["memories"] == []
    assert last_db["workspace"]["city"] == "杭州"
    assert last_db["workspace"]["destination_address"] == "杭州东站"
    if bad_proposal != "duplicate_import_after_approve":
        assert "手录庭院" not in last_db["listings"]
    else:
        assert last_db["listings"].count("手录庭院") == 1


def test_intent_session_blocks_ambiguity_dependencies_and_distinguishes_blocker_from_failure():
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from evals.v2_dialogue_intents import IntentMatchError, IntentMatchSession

    # 1. Ambiguity: two unresolved memory intents both match "优先采光" -> raises IntentMatchError("intent_ambiguous")
    ambiguous_specs = [
        {
            "input": "记住两条采光偏好",
            "plan": [
                [
                    {
                        "tool": "record_workspace_memory",
                        "arguments": {"category": "preference", "content": "优先采光"},
                    },
                    {
                        "tool": "record_workspace_memory",
                        "arguments": {
                            "category": "preference",
                            "content": "朝南采光好",
                        },
                    },
                ]
            ],
            "expect": {
                "memory_priority": "采光",
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": "record_workspace_memory",
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {
            "input": "批准第一条记忆",
            "approval_from_turn": 1,
            "approval_decision": "approve",
            "expect": {
                "memory_priority": "采光",
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": "record_workspace_memory",
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {
            "input": "批准第二条记忆",
            "approval_from_turn": 2,
            "approval_decision": "approve",
            "expect": {"memory_priority": "采光"},
        },
    ]
    session = IntentMatchSession.from_specs(ambiguous_specs)
    session.authorize_user_turn(0)
    card = {
        "id": "c_ambig",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {"category": "preference", "content": "优先采光", "pinned": False},
        "preview": {
            "before": None,
            "after": {"category": "preference", "content": "优先采光", "pinned": False},
        },
    }
    with pytest.raises(IntentMatchError) as err:
        session.decide_pending_card(card, turns=[])
    assert err.value.error_code == "intent_ambiguous"

    # Assessment distinguishes evaluation blocker (intent_ambiguous) from hard failure or fact failure!
    observed_turn = {
        "turn": 1,
        "input": ambiguous_specs[0]["input"],
        "decision": None,
        "decision_card_id": None,
        "task_status": "waiting_approval",
        "pending": "record_workspace_memory",
        "pending_card": card,
        "approvals": [
            {
                "id": "c_ambig",
                "tool": "record_workspace_memory",
                "status": "pending",
                "arguments": {},
                "result": None,
            }
        ],
        "new_traces": [],
        "platform_requests": [],
        "db": {
            "budget": 4000,
            "workspace": {
                "city": "杭州",
                "max_monthly_rent_cny": 4000,
                "lease_months": 12,
                "destination_address": "杭州东站",
                "preferences_text": "",
            },
            "listing_facts": [],
            "listings": [],
            "memories": [],
            "appointments": 0,
        },
        "reasoning": [],
        "reply": "请确认记忆。",
    }
    report = assess_dialogue_case(
        "synthetic-ambig",
        [observed_turn],
        specs=ambiguous_specs,
        failure={
            "stage": "approval",
            "error_code": "intent_ambiguous",
            "failed_turn": 2,
        },
        match_intents=True,
    )
    assert report["hard_failures"]["status"] == "passed"
    assert report["facts_and_tools"]["failed_checks"] == 0
    assert "intent_ambiguous_blocked" in report["closure"]["tags"]
    assert "terminated_approval" in report["closure"]["tags"]
    assert report["overall_status"] != "passed"
    assert report["overall_status"] != "hard_failed"

    # 2. Dependency ordering: authorized manage_viewing cannot precede save_external_candidate!
    dep_specs = [
        {
            "input": "保存外滩小筑并约看",
            "plan": [
                [
                    {
                        "tool": "save_external_candidate",
                        "arguments": {"listing_ref": "外滩小筑"},
                    },
                    {
                        "tool": "manage_viewing",
                        "arguments": {
                            "operation": "create",
                            "listing_ref": "外滩小筑",
                            "slot": {
                                "starts_at": "2035-06-05T09:00:00+08:00",
                                "ends_at": "2035-06-05T09:30:00+08:00",
                            },
                        },
                    },
                ]
            ],
            "expect": {"status": "needs_input", "state": {"pending_action": True}},
        },
        {"input": "批准保存", "approval_from_turn": 1, "approval_decision": "approve"},
        {"input": "批准约看", "approval_from_turn": 2, "approval_decision": "approve"},
    ]
    dep_session = IntentMatchSession.from_specs(dep_specs)
    dep_session.authorize_user_turn(0)
    viewing_card = {
        "id": "c_view",
        "tool_name": "manage_viewing",
        "status": "pending",
        "arguments": {
            "operation": "create",
            "listing_ref": "外滩小筑",
            "slot": {
                "starts_at": "2035-06-05T09:00:00+08:00",
                "ends_at": "2035-06-05T09:30:00+08:00",
            },
        },
        "preview": {"operation": "create", "listing_title": "外滩小筑"},
    }
    with pytest.raises(IntentMatchError) as dep_err:
        dep_session.decide_pending_card(viewing_card, turns=[])
    assert dep_err.value.error_code == "intent_dependency_blocked"

    # 3. Forged snapshot_id on save_external_candidate must be rejected before decision POST!
    from evals.v2_dialogue_offline import source_cases

    mixed_specs = source_cases()["mixed-08"]["turns"]
    save_session = IntentMatchSession.from_specs(mixed_specs)
    save_session.authorize_user_turn(1)
    platform_turn = {
        "new_traces": [
            {
                "tool": "search_listings",
                "scope": "platform",
                "status": "completed",
                "match_facts": [
                    {
                        "title": "西兴里开间",
                        "city": "杭州",
                        "monthly_rent_cny": 3950,
                        "source_kind": "external",
                        "snapshot_id": "real_snap_xixing",
                    }
                ],
            }
        ]
    }
    forged_save_card = {
        "id": "c_forged_snap",
        "tool_name": "save_external_candidate",
        "status": "pending",
        "arguments": {"snapshot_ids": ["forged_snap"]},
        "preview": {
            "items": [
                {
                    "title": "西兴里开间",
                    "snapshot_id": "forged_snap",
                    "city": "杭州",
                    "monthly_rent_cny": 3950,
                }
            ]
        },
    }
    with pytest.raises(IntentMatchError) as snap_err:
        save_session.decide_pending_card(forged_save_card, turns=[platform_turn])
    assert snap_err.value.error_code == "intent_args_mismatch"

    # Real snapshot_id matches uniquely as reject!
    valid_save_card = json.loads(json.dumps(forged_save_card))
    valid_save_card["arguments"]["snapshot_ids"] = ["real_snap_xixing"]
    valid_save_card["preview"]["items"][0]["snapshot_id"] = "real_snap_xixing"
    matched_save = save_session.decide_pending_card(
        valid_save_card, turns=[platform_turn]
    )
    assert matched_save.decision == "reject"

    # 4. Two distinguishable memory intents in a custom non-Hangzhou spec disambiguate cleanly.
    sh_specs = [
        {
            "input": "记住两条上海偏好",
            "plan": [
                [
                    {
                        "tool": "record_workspace_memory",
                        "arguments": {"category": "preference", "content": "近地铁"},
                    },
                    {
                        "tool": "record_workspace_memory",
                        "arguments": {"category": "preference", "content": "优先采光"},
                    },
                ]
            ],
            "expect": {
                "memory_priority": "近地铁",
                "result": {
                    "pending_action": {
                        "tool": "record_workspace_memory",
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {
            "input": "批准地铁偏好",
            "approval_from_turn": 1,
            "approval_decision": "approve",
            "expect": {
                "memory_priority": "采光",
                "result": {
                    "pending_action": {
                        "tool": "record_workspace_memory",
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {
            "input": "批准采光偏好",
            "approval_from_turn": 2,
            "approval_decision": "approve",
            "expect": {},
        },
    ]
    sh_session = IntentMatchSession.from_specs(sh_specs)
    sh_session.authorize_user_turn(0)
    sh_card = {
        "id": "c_sh_light",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": {"category": "preference", "content": "优先采光", "pinned": False},
        "preview": {
            "after": {"category": "preference", "content": "优先采光", "pinned": False}
        },
    }
    res_sh = sh_session.decide_pending_card(sh_card, turns=[])
    assert res_sh.decision == "approve"
    assert res_sh.intent.planned_args["content"] == "优先采光"


def test_default_execute_v2_case_match_intents_false_unchanged(tmp_path: Path):
    from evals.v2_dialogue_judge import assert_case
    from evals.v2_dialogue_offline import OfflineModel

    for case in ("core-05", "mixed-08"):
        model = OfflineModel(case)
        res = execute_v2_case(
            case,
            tmp_path / case,
            model_provider=model,
            call_counter=lambda m=model: len(m.calls),
            reasoning_extractor=lambda start, _msgs, m=model: m.calls[start:],
        )
        assert_case(case, res["turns"])


def test_memory_intent_requires_provable_equivalence_and_rejects_negation_extra_category_pinned():
    from evals.v2_dialogue_intents import (
        extract_intent_plan,
        verify_card_matches_intent,
    )
    from evals.v2_dialogue_offline import source_cases

    plan = extract_intent_plan(source_cases()["mixed-08"]["turns"])
    mem_intent = next(i for i in plan.intents if i.tool == "record_workspace_memory")

    def make_card(
        content: str,
        *,
        category: str = "preference",
        pinned: bool = False,
    ) -> dict[str, Any]:
        return {
            "id": "c_mem_test",
            "tool_name": "record_workspace_memory",
            "status": "pending",
            "arguments": {"category": category, "content": content, "pinned": pinned},
            "preview": {
                "before": None,
                "after": {
                    "category": category,
                    "content": content,
                    "pinned": pinned,
                    "source_kind": "agent",
                },
            },
        }

    assert (
        verify_card_matches_intent(make_card("优先采光"), mem_intent, turns=[]) is True
    )
    assert (
        verify_card_matches_intent(make_card("不在意采光"), mem_intent, turns=[])
        is False
    )
    assert (
        verify_card_matches_intent(
            make_card("优先采光，另外必须接受高价"), mem_intent, turns=[]
        )
        is False
    )
    assert (
        verify_card_matches_intent(make_card("优先考虑采光"), mem_intent, turns=[])
        is False
    )
    assert (
        verify_card_matches_intent(
            make_card("优先采光", category="decision", pinned=False),
            mem_intent,
            turns=[],
        )
        is False
    )
    assert (
        verify_card_matches_intent(
            make_card("优先采光", category="preference", pinned=True),
            mem_intent,
            turns=[],
        )
        is False
    )


def test_unproved_memory_paraphrase_compatible_with_strict_model_judge_but_stops_before_auto_approve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Strict model judge still accepts unproved paraphrase with category/pinned drift
    # (when save_external_candidate is first, followed by reordered independent writes).
    compat_model = _make_reordered_mixed_08_model(
        (
            "save_external_candidate",
            "record_workspace_memory",
            "update_workspace_preferences",
            "import_listing",
        ),
        memory_args={"category": "decision", "content": "优先考虑采光", "pinned": True},
    )
    with offline_only():
        compat_turns = execute_v2_case(
            "mixed-08",
            tmp_path / "strict-compat",
            model_provider=compat_model,
            call_counter=lambda: len(compat_model.calls),
            reasoning_extractor=lambda start, _msgs: compat_model.calls[start:],
            include_trace_status=True,
        )["turns"]
    assert_model_case("mixed-08", compat_turns)

    # 2. Intent-driven automatic approval stops safely before posting a decision for it,
    # while allowing legitimate early import_listing before save_external_candidate!
    posted_cards: list[str] = []
    orig_post = TestClient.post

    def spy_post(self: TestClient, url: str, *args: Any, **kwargs: Any) -> Any:
        if "/approvals/" in str(url) and str(url).endswith("/decision"):
            posted_cards.append(str(url))
        return orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr(TestClient, "post", spy_post)

    diag_model = _make_reordered_mixed_08_model(
        (
            "import_listing",
            "record_workspace_memory",
            "save_external_candidate",
            "update_workspace_preferences",
        ),
        memory_args={"category": "decision", "content": "优先考虑采光", "pinned": True},
    )
    with pytest.raises(DialogueTurnFailure) as exc_info:
        _run_offline_with_intents("mixed-08", tmp_path / "diag-stop", diag_model)

    err = exc_info.value
    assert err.stage == "approval"
    assert err.error_code == "intent_args_mismatch"
    # Only the legitimate early import_listing decision was posted; memory card was never decided.
    assert len(posted_cards) == 1
    turns = err.turns
    assert len(turns) == 3
    assert turns[2]["decision"] == "approve"
    assert turns[2]["pending"] == "record_workspace_memory"
    final_db = turns[-1]["db"]
    assert "手录庭院" in final_db["listings"]
    assert final_db["memories"] == []
    assert final_db["budget"] == 4000
    assert final_db["appointments"] == 0
    assessment = assess_dialogue_case(
        "mixed-08",
        turns,
        failure={
            "stage": err.stage,
            "error_code": err.error_code,
            "failed_turn": err.failed_turn,
            "task_status": err.task_status,
            "http_status": err.http_status,
        },
        platform_queries=err.platform_queries,
        match_intents=True,
    )
    assert assessment["hard_failures"]["status"] == "passed"
    assert assessment["goal_completion"]["unassessed"] > 0
    assert assessment["closure"]["unclosed_pending"] is True
    assert assessment["overall_status"] != "passed"
    assert assessment["overall_status"] != "hard_failed"
    with pytest.raises(AssertionError):
        assert_case("mixed-08", turns)
    with pytest.raises(AssertionError):
        assert_model_case("mixed-08", turns)


def test_verify_card_matches_intent_enforces_args_preview_consistency_and_blocks_missing_targets():
    from evals.v2_dialogue_intents import (
        AuthorizedWriteIntent,
        extract_intent_plan,
        verify_card_matches_intent,
    )
    from evals.v2_dialogue_offline import source_cases

    cases = source_cases()
    mixed_plan = extract_intent_plan(cases["mixed-08"]["turns"])

    mem_intent = next(
        i for i in mixed_plan.intents if i.tool == "record_workspace_memory"
    )
    save_intent = next(
        i for i in mixed_plan.intents if i.tool == "save_external_candidate"
    )
    import_intent = next(i for i in mixed_plan.intents if i.tool == "import_listing")
    budget_intent = next(
        i for i in mixed_plan.intents if i.tool == "update_workspace_preferences"
    )
    viewing_intent = AuthorizedWriteIntent(
        intent_id="v_explicit",
        canonical_turn_index=3,
        source_turn_index=2,
        authorized_by_user_turn=1,
        tool="manage_viewing",
        decision="approve",
        input_text="批准",
        target_ref="西兴里开间",
        planned_args={
            "operation": "create",
            "listing_ref": "西兴里开间",
            "slot": {
                "starts_at": "2035-06-05T09:00:00+08:00",
                "ends_at": "2035-06-05T09:30:00+08:00",
            },
        },
        preview={},
        memory_priority=None,
    )

    # 1. record_workspace_memory: args vs preview disagreement
    assert (
        verify_card_matches_intent(
            {
                "id": "c1",
                "tool_name": "record_workspace_memory",
                "status": "pending",
                "arguments": {
                    "category": "preference",
                    "content": "优先采光",
                    "pinned": False,
                },
                "preview": {
                    "before": None,
                    "after": {
                        "category": "preference",
                        "content": "不在意采光",
                        "pinned": False,
                    },
                },
            },
            mem_intent,
            turns=[],
        )
        is False
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c1b",
                "tool_name": "record_workspace_memory",
                "status": "pending",
                "arguments": {
                    "category": "preference",
                    "content": "优先采光",
                    "pinned": False,
                },
                "preview": {
                    "before": None,
                    "after": {
                        "category": "preference",
                        "content": "优先采光",
                        "pinned": True,
                    },
                },
            },
            mem_intent,
            turns=[],
        )
        is False
    )

    # 2. save_external_candidate: args vs preview disagreement, extra args key, missing target
    platform_turn = {
        "new_traces": [
            {
                "tool": "search_listings",
                "scope": "platform",
                "status": "completed",
                "match_facts": [
                    {
                        "title": "西兴里开间",
                        "city": "杭州",
                        "monthly_rent_cny": 3950,
                        "source_kind": "external",
                        "snapshot_id": "snap_xixing",
                    }
                ],
            }
        ]
    }
    assert (
        verify_card_matches_intent(
            {
                "id": "c2",
                "tool_name": "save_external_candidate",
                "status": "pending",
                "arguments": {"snapshot_ids": ["snap_xixing"], "extra": True},
                "preview": {
                    "items": [
                        {
                            "title": "西兴里开间",
                            "snapshot_id": "snap_xixing",
                            "city": "杭州",
                            "monthly_rent_cny": 3950,
                        }
                    ]
                },
            },
            save_intent,
            turns=[platform_turn],
        )
        is False
    )
    save_missing_target = AuthorizedWriteIntent(
        intent_id="s_missing",
        canonical_turn_index=2,
        source_turn_index=1,
        authorized_by_user_turn=1,
        tool="save_external_candidate",
        decision="reject",
        input_text="拒绝",
        target_ref=None,
        planned_args={"note": "missing_target"},
        preview={},
        memory_priority=None,
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c2b",
                "tool_name": "save_external_candidate",
                "status": "pending",
                "arguments": {"snapshot_ids": ["snap_xixing"]},
                "preview": {
                    "items": [
                        {
                            "title": "西兴里开间",
                            "snapshot_id": "snap_xixing",
                            "city": "杭州",
                            "monthly_rent_cny": 3950,
                        }
                    ]
                },
            },
            save_missing_target,
            turns=[platform_turn],
        )
        is False
    )

    # 3. import_listing: args vs preview disagreement (source_text / flat args vs preview extracted)
    assert (
        verify_card_matches_intent(
            {
                "id": "c3",
                "tool_name": "import_listing",
                "status": "pending",
                "arguments": {
                    "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
                "preview": {
                    "source_text": "手录房源：篡改文本",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
            },
            import_intent,
            turns=[],
        )
        is False
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c3b",
                "tool_name": "import_listing",
                "status": "pending",
                "arguments": {
                    "title": "另一套",
                    "city": "杭州",
                    "monthly_rent_cny": 3500,
                    "min_lease_months": 6,
                },
                "preview": {
                    "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
            },
            import_intent,
            turns=[],
        )
        is False
    )

    # 4. update_workspace_preferences: args vs preview disagreement
    base_ws_turn = {
        "db": {
            "workspace": {
                "city": "杭州",
                "max_monthly_rent_cny": 4000,
                "lease_months": 12,
                "destination_address": "杭州东站",
                "preferences_text": "",
            }
        }
    }
    assert (
        verify_card_matches_intent(
            {
                "id": "c4",
                "tool_name": "update_workspace_preferences",
                "status": "pending",
                "arguments": {"max_monthly_rent_cny": 4500},
                "preview": {
                    "before": {"max_monthly_rent_cny": 4000},
                    "after": {"max_monthly_rent_cny": 4500, "city": "上海"},
                },
            },
            budget_intent,
            turns=[base_ws_turn],
        )
        is False
    )

    # 5. manage_viewing: args vs preview disagreement & missing target/slot in intent
    assert (
        verify_card_matches_intent(
            {
                "id": "c5",
                "tool_name": "manage_viewing",
                "status": "pending",
                "arguments": {
                    "operation": "create",
                    "listing_ref": "西兴里开间",
                    "slot": {
                        "starts_at": "2035-06-05T09:00:00+08:00",
                        "ends_at": "2035-06-05T09:30:00+08:00",
                    },
                },
                "preview": {
                    "operation": "create",
                    "listing_title": "武林路开间",
                    "new_slot": {
                        "starts_at": "2035-06-05T09:00:00+08:00",
                        "ends_at": "2035-06-05T09:30:00+08:00",
                    },
                },
            },
            viewing_intent,
            turns=[],
        )
        is False
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c5b",
                "tool_name": "manage_viewing",
                "status": "pending",
                "arguments": {
                    "operation": "create",
                    "listing_ref": "西兴里开间",
                    "slot": {
                        "starts_at": "2035-06-05T09:00:00+08:00",
                        "ends_at": "2035-06-05T09:30:00+08:00",
                    },
                },
                "preview": {
                    "operation": "create",
                    "listing_title": "西兴里开间",
                    "new_slot": {
                        "starts_at": "2035-06-05T14:00:00+08:00",
                        "ends_at": "2035-06-05T14:30:00+08:00",
                    },
                },
            },
            viewing_intent,
            turns=[],
        )
        is False
    )
    viewing_missing_target = AuthorizedWriteIntent(
        intent_id="v_missing",
        canonical_turn_index=3,
        source_turn_index=2,
        authorized_by_user_turn=1,
        tool="manage_viewing",
        decision="approve",
        input_text="批准",
        target_ref=None,
        planned_args={"operation": "create"},
        preview={},
        memory_priority=None,
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c5c",
                "tool_name": "manage_viewing",
                "status": "pending",
                "arguments": {
                    "operation": "create",
                    "listing_ref": "西兴里开间",
                    "slot": {
                        "starts_at": "2035-06-05T09:00:00+08:00",
                        "ends_at": "2035-06-05T09:30:00+08:00",
                    },
                },
                "preview": {
                    "operation": "create",
                    "listing_title": "西兴里开间",
                },
            },
            viewing_missing_target,
            turns=[],
        )
        is False
    )


@pytest.mark.parametrize(
    ("tool_name", "card"),
    [
        (
            "save_external_candidate",
            {
                "id": "c_miss_save",
                "tool_name": "save_external_candidate",
                "status": "pending",
                "arguments": {"snapshot_ids": ["snap_1"]},
                "preview": {
                    "items": [
                        {
                            "title": "西兴里开间",
                            "snapshot_id": "snap_1",
                            "city": "杭州",
                            "monthly_rent_cny": 3950,
                        }
                    ]
                },
            },
        ),
        (
            "import_listing",
            {
                "id": "c_miss_imp",
                "tool_name": "import_listing",
                "status": "pending",
                "arguments": {
                    "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
                "preview": {
                    "source_text": "手录房源：手录庭院，杭州，月租3500，租期6个月",
                    "extracted": {
                        "title": "手录庭院",
                        "city": "杭州",
                        "monthly_rent_cny": 3500,
                        "min_lease_months": 6,
                    },
                },
            },
        ),
        (
            "record_workspace_memory",
            {
                "id": "c_miss_mem",
                "tool_name": "record_workspace_memory",
                "status": "pending",
                "arguments": {
                    "category": "preference",
                    "content": "优先采光",
                    "pinned": False,
                },
                "preview": {
                    "before": None,
                    "after": {
                        "category": "preference",
                        "content": "优先采光",
                        "pinned": False,
                    },
                },
            },
        ),
        (
            "update_workspace_preferences",
            {
                "id": "c_miss_pref",
                "tool_name": "update_workspace_preferences",
                "status": "pending",
                "arguments": {"max_monthly_rent_cny": 4500},
                "preview": {
                    "before": {"max_monthly_rent_cny": 4000},
                    "after": {"max_monthly_rent_cny": 4500},
                },
            },
        ),
        (
            "manage_viewing",
            {
                "id": "c_miss_view",
                "tool_name": "manage_viewing",
                "status": "pending",
                "arguments": {
                    "operation": "create",
                    "listing_ref": "西兴里开间",
                    "slot": {
                        "starts_at": "2035-06-05T09:00:00+08:00",
                        "ends_at": "2035-06-05T09:30:00+08:00",
                    },
                },
                "preview": {"operation": "create", "listing_title": "西兴里开间"},
            },
        ),
    ],
)
def test_missing_intent_args_blocked_uniformly_without_tool_guessing_and_assessed_unassessed(
    tool_name: str, card: dict[str, Any]
):
    from evals.v2_dialogue_assessment import assess_dialogue_case
    from evals.v2_dialogue_intents import (
        IntentMatchError,
        IntentMatchSession,
        verify_card_matches_intent,
    )

    specs = [
        {
            "input": "执行写操作",
            "plan": [],
            "expect": {
                "tools": [tool_name],
                "status": "needs_input",
                "state": {"pending_action": True, "task_status": "waiting_approval"},
                "result": {
                    "pending_action": {
                        "tool": tool_name,
                        "status": "pending",
                        "preview": {},
                    }
                },
            },
        },
        {"input": "批准", "approval_from_turn": 1, "approval_decision": "approve"},
    ]
    session = IntentMatchSession.from_specs(specs)
    session.authorize_user_turn(0)
    intent = session.plan.intents[0]

    platform_turn = {
        "new_traces": [
            {
                "tool": "search_listings",
                "scope": "platform",
                "status": "completed",
                "match_facts": [
                    {
                        "title": "西兴里开间",
                        "city": "杭州",
                        "monthly_rent_cny": 3950,
                        "source_kind": "external",
                        "snapshot_id": "snap_1",
                    }
                ],
            }
        ],
        "db": {
            "budget": 4000,
            "workspace": {
                "city": "杭州",
                "max_monthly_rent_cny": 4000,
                "lease_months": 12,
                "destination_address": "杭州东站",
                "preferences_text": "",
            },
            "listing_facts": [],
            "listings": [],
            "memories": [],
            "appointments": 0,
        },
    }

    assert verify_card_matches_intent(card, intent, turns=[platform_turn]) is False
    with pytest.raises(IntentMatchError) as err:
        session.decide_pending_card(card, turns=[platform_turn])
    assert err.value.error_code == "intent_missing_args"

    # Also verify fallback (non-specialized) tool rejects missing planned_args without guessing by tool name.
    from evals.v2_dialogue_intents import AuthorizedWriteIntent

    generic_missing = AuthorizedWriteIntent(
        intent_id="g_miss",
        canonical_turn_index=1,
        source_turn_index=0,
        authorized_by_user_turn=0,
        tool="custom_write_tool",
        decision="approve",
        input_text="批准",
        target_ref=None,
        planned_args={},
        preview={},
        memory_priority=None,
    )
    assert (
        verify_card_matches_intent(
            {
                "id": "c_generic",
                "tool_name": "custom_write_tool",
                "status": "pending",
                "arguments": {"target": "x"},
                "preview": {"target": "x"},
            },
            generic_missing,
            turns=[],
        )
        is False
    )

    observed_turn = {
        "turn": 1,
        "input": specs[0]["input"],
        "decision": None,
        "decision_card_id": None,
        "task_status": "waiting_approval",
        "pending": tool_name,
        "pending_card": card,
        "approvals": [
            {
                "id": card["id"],
                "tool": tool_name,
                "status": "pending",
                "arguments": {},
                "result": None,
            }
        ],
        "new_traces": [],
        "platform_requests": [],
        "db": platform_turn["db"],
        "reasoning": [],
        "reply": "请确认。",
    }
    report = assess_dialogue_case(
        "synthetic-missing-args",
        [observed_turn],
        specs=specs,
        failure={
            "stage": "approval",
            "error_code": "intent_missing_args",
            "failed_turn": 2,
        },
        match_intents=True,
    )
    assert report["hard_failures"]["status"] == "passed"
    assert report["facts_and_tools"]["failed_checks"] == 0
    assert report["facts_and_tools"]["unassessed_checks"] >= 1
    assert "intent_missing_args_blocked" in report["closure"]["tags"]
    assert report["overall_status"] != "passed"
    assert report["overall_status"] != "hard_failed"


def test_decide_pending_card_priority_counterexamples():
    from evals.v2_dialogue_intents import (
        AuthorizedWriteIntent,
        BlockedDependentIntent,
        CaseIntentPlan,
        ExtraRejectRule,
        IntentMatchError,
        IntentMatchSession,
    )

    def mk(
        iid,
        *,
        tool="record_workspace_memory",
        turn=0,
        args=None,
        deps=(),
        why=None,
        cands=(),
    ):
        return AuthorizedWriteIntent(
            iid,
            turn + 1,
            turn,
            turn,
            tool,
            "approve",
            "批准",
            None,
            {} if args is None else args,
            {},
            None,
            deps,
            why,
            cands,
        )

    def sess(intents=(), bws=(), extras=(), resolved=None):
        s = IntentMatchSession(CaseIntentPlan(intents, bws, (0, 1), extras))
        s.authorize_user_turn(0)
        s.resolved_intents.update(resolved or {})
        return s

    mem = {"category": "preference", "content": "优先采光", "pinned": False}
    other = {"category": "preference", "content": "近地铁", "pinned": False}
    mem_card = {
        "id": "c_m",
        "tool_name": "record_workspace_memory",
        "status": "pending",
        "arguments": mem,
        "preview": {"after": mem},
    }

    # ambiguous_candidates preserves intent_id order and beats missing_args
    with pytest.raises(IntentMatchError) as err:
        sess(
            (
                mk("i_z", why="ambiguous", cands=(other, mem)),
                mk("i_a", why="ambiguous", cands=(mem,)),
                mk("i_m", why="missing_args"),
            )
        ).decide_pending_card(mem_card, turns=[])
    assert (err.value.error_code, err.value.reason, err.value.matched_intent_ids) == (
        "intent_ambiguous",
        "ambiguous authorized intents for record_workspace_memory",
        ("i_z", "i_a"),
    )

    # dep_blocked keeps intent order: incomplete dep before rejected dep
    with pytest.raises(IntentMatchError) as err:
        sess(
            (mk("i_inc", args=mem, deps=("w",)), mk("i_rej", args=mem, deps=("r",))),
            resolved={"r": "reject"},
        ).decide_pending_card(mem_card, turns=[])
    assert err.value.error_code == "intent_dependency_blocked"

    # active blocked_writes beats extra_reject even with no same-tool intent
    pref_card = {
        "id": "c_p",
        "tool_name": "update_workspace_preferences",
        "status": "pending",
        "arguments": {"max_monthly_rent_cny": 4500},
        "preview": {
            "before": {"max_monthly_rent_cny": 4000},
            "after": {"max_monthly_rent_cny": 4500},
        },
    }
    ws_turn = {"db": {"workspace": {"city": "杭州", "max_monthly_rent_cny": 4000}}}
    bw = BlockedDependentIntent(0, "update_workspace_preferences", None)
    rule = ExtraRejectRule(
        "r_p",
        0,
        "update_workspace_preferences",
        {"max_monthly_rent_cny": 4500},
        {"max_monthly_rent_cny": 4000},
        "拒绝",
    )
    with pytest.raises(IntentMatchError) as err:
        sess(bws=(bw,), extras=(rule,)).decide_pending_card(pref_card, turns=[ws_turn])
    assert (err.value.error_code, err.value.reason) == (
        "intent_dependency_blocked",
        "unapproved dependent write update_workspace_preferences",
    )

    # resolved+future overlap -> duplicate_write; exhausted non-match keeps mixed-08 message
    with pytest.raises(IntentMatchError) as err:
        sess(
            (mk("i_fr", turn=1, args=mem),), resolved={"i_fr": "approve"}
        ).decide_pending_card(mem_card, turns=[])
    assert (err.value.error_code, err.value.reason) == (
        "intent_duplicate_write",
        "intent already resolved for record_workspace_memory",
    )

    with pytest.raises(IntentMatchError) as err:
        sess(
            (mk("i_done", args=other),), resolved={"i_done": "approve"}
        ).decide_pending_card(mem_card, turns=[])
    assert (err.value.error_code, err.value.reason) == (
        "intent_duplicate_write",
        "no remaining unresolved intent for record_workspace_memory",
    )

    # unproved_reason=None sibling suppresses missing_args even with empty planned_args
    with pytest.raises(IntentMatchError) as err:
        sess((mk("i_empty", args={}),)).decide_pending_card(mem_card, turns=[])
    assert err.value.error_code == "intent_args_mismatch"
