import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from threading import Barrier

import pytest

from app.db import connect, use_database_settings
from app.rental import memories, workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.preference_writes import (
    WRITE_SCHEMAS,
    apply_approved_write,
    prepare_write,
)

PREF = "update_workspace_preferences"
MEM = "record_workspace_memory"
BUDGET = "max_monthly_rent_cny"


@pytest.fixture(autouse=True)
def db(tmp_path: Path):
    config = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "writes.db"))
    initialize_v2_database(config)
    with use_database_settings(config.to_database_settings(), reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", destination_address="西湖", max_monthly_rent_cny=4500
            ),
        )
        yield


def propose(tool, args):
    with connect() as conn, conn.cursor() as cur:
        card = prepare_write(cur, "default", tool, args)
        conn.commit()
        return json.loads(json.dumps(card))


def approve(tool, card, scope="default"):
    with connect() as conn, conn.cursor() as cur:
        result = apply_approved_write(
            cur, scope, tool, card["arguments"], card["preconditions"]
        )
        conn.commit()
        return result


def test_budget_only_changes_on_approval():
    before = workspaces.list_workspaces()
    card = propose(PREF, {BUDGET: 4000})
    assert workspaces.list_workspaces() == before
    assert card["preview"] == {"before": {BUDGET: 4500}, "after": {BUDGET: 4000}}
    assert "西湖" not in str(card)
    result = approve(PREF, card)
    assert not result.is_error and "4000" in result.model_content
    assert workspaces.list_workspaces()[0].max_monthly_rent_cny == 4000


def test_concurrent_proposals_on_same_budget_cannot_both_win():
    cards = [propose(PREF, {BUDGET: rent}) for rent in (4000, 4200)]
    gate = Barrier(2)

    def attempt(card):
        gate.wait(timeout=5)
        try:
            approve(PREF, card)
            return card["arguments"][BUDGET]
        except workspaces.WorkspaceError as error:
            assert error.code == "approval_stale"
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(copy_context().run, attempt, card) for card in cards]
        results = [future.result() for future in futures]
    assert results.count(None) == 1
    assert workspaces.list_workspaces()[0].max_monthly_rent_cny in results


def test_city_reset_and_explicit_clear():
    card = propose(PREF, {"city": "上海", BUDGET: None})
    assert card["preview"]["after"] == {
        "city": "上海",
        "destination_address": None,
        BUDGET: None,
    }
    assert card["preview"]["before"]["destination_address"] == "西湖"
    assert propose(PREF, {"city": "杭州市"})["preview"]["after"] == {"city": "杭州市"}
    approve(PREF, card)
    ws = workspaces.list_workspaces()[0]
    assert (
        ws.city == "上海"
        and ws.destination_address is None
        and ws.max_monthly_rent_cny is None
    )


def test_duplicate_memory_changes_category_pin_and_source():
    original = memories.create_memory(
        "default", memories.WorkspaceMemoryCreate(content="不住一楼", pinned=True)
    )
    card = propose(MEM, {"content": " 不住一楼 ", "category": "dealbreaker"})
    assert memories.list_memories("default") == [original]
    assert card["preview"]["before"] == {
        "category": "decision",
        "content": "不住一楼",
        "pinned": True,
        "source_kind": "user",
    }
    assert card["preview"]["after"] == {
        "category": "dealbreaker",
        "content": "不住一楼",
        "pinned": False,
        "source_kind": "agent",
    }
    result = approve(MEM, card)
    assert original.id in result.model_content
    (saved,) = memories.list_memories("default")
    assert (
        saved.id == original.id
        and not saved.pinned
        and saved.category == "dealbreaker"
        and saved.source_kind == "agent"
    )


def test_reject_malformed_scope_before_database_lookup():
    with connect() as conn, conn.cursor() as cur, pytest.raises(ValueError):
        prepare_write(cur, json.loads('["default"]'), PREF, {BUDGET: 4000})


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        (PREF, {}),
        (PREF, {"workspace_id": "default"}),
        (PREF, {"name": "重命名"}),
        (PREF, {BUDGET: True}),
        (PREF, {"lease_months": 0}),
        (PREF, {"preferences_text": None}),
        (PREF, {"providers": ["beike"]}),
        (PREF, {"scope": "platform"}),
        (MEM, {"content": " "}),
        (MEM, {"content": "a", "scope_id": "other"}),
        (MEM, {"content": "a", "source_kind": "user"}),
        (MEM, {"content": "a", "providers": ["beike"]}),
        (MEM, {"category": "preference"}),
        (MEM, {"content": "a", "pinned": 1}),
        ("other", {"content": "a"}),
    ],
)
def test_invalid_proposal(tool, args):
    with pytest.raises(ValueError):
        propose(tool, args)


@pytest.mark.parametrize(
    ("tool", "args"), [(PREF, {BUDGET: 4000}), (MEM, {"content": "不要顶楼"})]
)
def test_scope_and_arguments_are_bound(tool, args):
    other = workspaces.create_workspace(
        workspaces.WorkspaceCreate(name="另一个", max_monthly_rent_cny=4500)
    )
    card = propose(tool, args)
    with pytest.raises(workspaces.WorkspaceError, match="前提"):
        approve(tool, card, other.id)
    card["arguments"].update({BUDGET: 3800} if tool == PREF else {"pinned": True})
    with pytest.raises(workspaces.WorkspaceError, match="前提"):
        approve(tool, card)
    assert all(
        w.max_monthly_rent_cny == 4500 and not memories.list_memories(w.id)
        for w in workspaces.list_workspaces()
    )


@pytest.mark.parametrize(
    ("args", "manual"),
    [
        ({BUDGET: 4000}, {BUDGET: 4200}),
        ({"city": "上海"}, {"destination_address": "新地址"}),
        (
            {"destination_address": "新地址"},
            {"city": "上海", "destination_address": "西湖"},
        ),
    ],
)
def test_changed_preferences_require_new_approval(args, manual):
    card = propose(PREF, args)
    edited = workspaces.update_workspace(
        "default", workspaces.WorkspaceUpdate(**manual)
    )
    with pytest.raises(workspaces.WorkspaceError, match="前提"):
        approve(PREF, card)
    assert workspaces.list_workspaces() == [edited]


def test_unrelated_edit_is_preserved():
    card = propose(PREF, {"preferences_text": ""})
    workspaces.update_workspace("default", workspaces.WorkspaceUpdate(lease_months=12))
    approve(PREF, card)
    assert workspaces.list_workspaces()[0].lease_months == 12


def test_new_duplicate_and_changed_pin_invalidate_proposal():
    args = {"content": "住地铁旁"}
    card = propose(MEM, args)
    assert memories.list_memories("default") == []
    original = memories.create_memory(
        "default", memories.WorkspaceMemoryCreate(content=args["content"])
    )
    with pytest.raises(workspaces.WorkspaceError, match="前提"):
        approve(MEM, card)
    same = propose(MEM, args)
    assert same["preview"]["before"] == same["preview"]["after"]
    approve(MEM, same)
    assert memories.list_memories("default") == [original]
    change = propose(MEM, args | {"category": "fact"})
    edited = memories.update_memory(
        "default", original.id, memories.WorkspaceMemoryUpdate(pinned=True)
    )
    with pytest.raises(workspaces.WorkspaceError, match="前提"):
        approve(MEM, change)
    assert memories.list_memories("default") == [edited]


def test_receipt_failure_rolls_back_both_writes():
    cards = [
        (PREF, propose(PREF, {BUDGET: 4000})),
        (MEM, propose(MEM, {"content": "近地铁"})),
    ]
    with (
        pytest.raises(RuntimeError, match="回执"),
        connect() as conn,
        conn.cursor() as cur,
    ):
        for tool, card in cards:
            apply_approved_write(
                cur, "default", tool, card["arguments"], card["preconditions"]
            )
        assert workspaces.read_workspace(cur, "default").max_monthly_rent_cny == 4000
        cur.execute("SELECT source_kind FROM workspace_memories")
        assert cur.fetchall() == [{"source_kind": "agent"}]
        raise RuntimeError("回执写入失败")
    assert workspaces.list_workspaces()[0].max_monthly_rent_cny == 4500
    assert memories.list_memories("default") == []


def test_outbound_schema_boundaries_and_explicit_preferences_text_with_memory():
    pref_schema = WRITE_SCHEMAS[PREF]
    mem_schema = WRITE_SCHEMAS[MEM]
    assert pref_schema["additionalProperties"] is False
    assert pref_schema["minProperties"] == 1
    assert set(pref_schema["properties"]) == {
        "city",
        "max_monthly_rent_cny",
        "lease_months",
        "destination_address",
        "preferences_text",
    }
    assert all("description" in spec for spec in pref_schema["properties"].values())
    assert (
        "record_workspace_memory"
        in pref_schema["properties"]["preferences_text"]["description"]
    )
    assert mem_schema["additionalProperties"] is False
    assert mem_schema["required"] == ["content"]
    assert mem_schema["properties"]["category"]["enum"] == [
        "dealbreaker",
        "preference",
        "decision",
        "fact",
    ]
    assert all("description" in spec for spec in mem_schema["properties"].values())

    edit_text = propose(PREF, {"preferences_text": "偏好南北通透"})
    assert edit_text["preview"] == {
        "before": {"preferences_text": ""},
        "after": {"preferences_text": "偏好南北通透"},
    }
    approve(PREF, edit_text)
    assert workspaces.list_workspaces()[0].preferences_text == "偏好南北通透"

    clear_text = propose(PREF, {"preferences_text": ""})
    assert clear_text["preview"] == {
        "before": {"preferences_text": "偏好南北通透"},
        "after": {"preferences_text": ""},
    }
    approve(PREF, clear_text)
    assert workspaces.list_workspaces()[0].preferences_text == ""

    budget_card = propose(PREF, {BUDGET: 4800})
    mem_card = propose(
        MEM, {"content": "尽量不靠主干道", "category": "preference", "pinned": True}
    )
    with connect() as conn, conn.cursor() as cur:
        apply_approved_write(
            cur, "default", PREF, budget_card["arguments"], budget_card["preconditions"]
        )
        apply_approved_write(
            cur, "default", MEM, mem_card["arguments"], mem_card["preconditions"]
        )
        conn.commit()
    ws = workspaces.list_workspaces()[0]
    (saved_mem,) = memories.list_memories("default")
    assert ws.max_monthly_rent_cny == 4800 and ws.preferences_text == ""
    assert (
        saved_mem.content == "尽量不靠主干道"
        and saved_mem.category == "preference"
        and saved_mem.pinned is True
    )
