import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from test_sqlite_backend import database_file as database_file

from app.agent import policy, service
from app.agent.context import (
    CONTINUE,
    append_step_messages,
    observation,
    prepare_messages,
    tool_preview,
)
from app.agent.errors import AgentError
from app.agent.models import ContextMetrics, Trace, TraceStep, Turn
from app.agent.tool_registry import (
    TOOL_REGISTRY,
    ReadContext,
    WriteContext,
    resolve_candidate,
)
from app.db import SqliteConnection, connect
from app.init_db import initialize_database
from app.integrations.model import AgentSettings, Model
from app.main import app
from app.rental import listings, workspaces
from evals.run import SESSION_ID, FixtureBusiness

# Names and order form part of both the planner schema and the system endpoint.
TOOL_NAMES = (
    "search_listings",
    "save_external_candidate",
    "import_listing",
    "compare_listings",
    "list_viewings",
    "manage_viewing",
    "rental_knowledge",
    "update_workspace_preferences",
    "record_workspace_memory",
)
CHAINABLE_NAMES = {
    "search_listings",
    "compare_listings",
    "list_viewings",
    "rental_knowledge",
}
SAVE_WORDS = ("补录", "导入", "加入候选", "保存", "收藏", "加到候选", "放进候选")
SLOT = {
    "starts_at": "2030-06-05T10:00:00+08:00",
    "ends_at": "2030-06-05T10:30:00+08:00",
}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("keyword", "滨江"),
        ("providers", ["wellcee"]),
        ("providers", []),
        ("destination_address", "杭州东站"),
        ("target_district", "上城区"),
        ("keyword", None),
        ("skip_district_priority", True),
    ],
)
def test_workspace_search_rejects_platform_arguments(field, value):
    access = FixtureBusiness("candidates")
    _, trace = service.execute(
        policy.Decision("search_listings", {"scope": "workspace", field: value}),
        "筛选工作区候选房源",
        access.context,
        access,
    )

    assert trace.status == "needs_input"
    assert trace.result == {"code": "invalid_arguments", "fields": [field]}


def _contract_digest(data) -> str:
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def test_registry_preserves_planner_and_system_inventory_contracts(database_file):
    assert tuple(TOOL_REGISTRY) == tuple(policy.TOOLS) == TOOL_NAMES
    assert policy.CHAINABLE_READ_ONLY_TOOLS == CHAINABLE_NAMES
    assert CHAINABLE_NAMES == service.READ_ONLY_TOOLS
    for name, spec in TOOL_REGISTRY.items():
        assert spec.name == name and callable(spec.handler)
        assert spec.chainable == (name in CHAINABLE_NAMES)
        assert spec.read_only == (name in service.READ_ONLY_TOOLS)
        assert policy.TOOLS[name] == policy.Tool(spec.description, spec.arguments)

    response = TestClient(app).get("/api/system/integrations")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    inventory = response.json()["builtin_tools"]
    assert [item["name"] for item in inventory] == list(TOOL_NAMES)
    assert inventory == [
        {
            "name": spec.name,
            "label": spec.label,
            "category": spec.category,
            "description": spec.description,
            "read_only": spec.read_only,
        }
        for spec in TOOL_REGISTRY.values()
    ]

    # These fingerprints cover the published descriptions and planner schemas.
    assert _contract_digest(inventory) == (
        "47f1d88725e4ccc179eda80210704d35a52dcd0cb2388b99744267724348139c"
    )
    schemas = {
        name: tool.arguments.model_json_schema() for name, tool in policy.TOOLS.items()
    }
    assert _contract_digest(schemas) == (
        "a5b1bccc4d187eec1d153bc3ffba6c9cb9329a54747c90a4ab1b96e55c735b30"
    )


def test_approval_metadata_matches_explicit_command_and_decline_rules():
    approvals = {
        name: spec.approval
        for name, spec in TOOL_REGISTRY.items()
        if spec.approval is not None
    }
    assert {
        name: (approval.keywords, approval.declined_code)
        for name, approval in approvals.items()
    } == {
        "manage_viewing": (("看房", "改期", "预约", "取消"), "viewing_not_requested"),
        "save_external_candidate": (SAVE_WORDS, "save_not_requested"),
        "import_listing": (SAVE_WORDS, "import_not_requested"),
        "update_workspace_preferences": (
            (
                "记住",
                "记下",
                "记一下",
                "记录偏好",
                "更新偏好",
                "修改偏好",
                "设置偏好",
                "更新我的偏好",
                "修改我的偏好",
                "清空偏好",
                "更新找房条件",
                "修改找房条件",
                "保存找房条件",
                "保存工作区找房条件",
                "更新长期条件",
                "修改长期条件",
                "保存长期条件",
            ),
            "preferences_update_not_requested",
        ),
        "record_workspace_memory": (
            ("记住这条记忆", "写入决策记忆", "记住", "记录决策记忆"),
            "memory_not_requested",
        ),
    }
    memory = approvals["record_workspace_memory"]
    assert memory.explicitly_requested("请帮我写入决策记忆：不要临街")
    assert not memory.explicitly_requested("如何写入决策记忆？")


def test_read_context_cannot_dispatch_a_transactional_tool(tmp_path):
    context = FixtureBusiness().context
    read = ReadContext(context.workspace_id)
    assert not hasattr(read, "cursor")
    assert not hasattr(read, "import_record")
    assert not hasattr(service._TurnReadContext(context.workspace_id), "cursor")
    _, trace = service.execute(
        policy.Decision(
            "import_listing",
            {"title": "样本", "city": "杭州", "monthly_rent_cny": 2600},
        ),
        "请导入到候选",
        context,
        read,
    )
    assert trace.status == "blocked"
    assert trace.result == {"code": "tool_not_allowed"}

    for invalid in (None, object()):
        with pytest.raises(TypeError, match="transaction cursor"):
            WriteContext(invalid, context.workspace_id)
    with SqliteConnection(tmp_path / "test.sqlite3") as connection:
        connection.begin_write()
        with connection.cursor() as cursor:
            write = WriteContext(cursor, context.workspace_id)
            assert write.cursor is cursor and write.workspace_id == context.workspace_id
            assert connection.in_transaction


@pytest.mark.parametrize("use_default_workspace", [True, False])
def test_write_context_search_reads_uncommitted_candidates_in_its_workspace(
    database_file, use_default_workspace
):
    initialize_database(seed_demo=False)
    default_id = workspaces.DEFAULT_WORKSPACE
    other_id = workspaces.create_workspace(
        workspaces.WorkspaceCreate(name="另一个工作区")
    ).id
    workspace_id, excluded_id = (
        (default_id, other_id) if use_default_workspace else (other_id, default_id)
    )
    filters = listings.ListingFilters(
        city="杭州", max_monthly_rent_cny=4000, lease_months=6
    )
    record = listings.ListingInput(
        title="杭州样本开间", city="杭州", monthly_rent_cny=3200, min_lease_months=3
    )
    with connect() as connection, connection.cursor() as cursor:
        connection.begin_write()
        access = WriteContext(cursor, workspace_id)
        saved = access.import_record(record)
        WriteContext(cursor, excluded_id).import_record(record)

        result = access.search(filters)

        assert [candidate.id for candidate in result.matches] == [saved.id]
        assert ReadContext(workspace_id).search(filters).matches == []
        connection.commit()

    assert ReadContext(workspace_id).search(filters) == result


@pytest.mark.parametrize("arguments", [{}, {"scope": "both"}])
def test_search_requires_a_valid_scope(arguments):
    access = FixtureBusiness()
    _, trace = service.execute(
        policy.Decision("search_listings", arguments), "找房", access.context, access
    )
    assert trace.status == "needs_input"
    assert trace.result == {"code": "invalid_arguments", "fields": ["scope"]}


def test_import_preserves_an_explicit_source_note():
    access = FixtureBusiness()
    _, trace = service.execute(
        policy.Decision(
            "import_listing",
            {
                "title": "样本",
                "city": "杭州",
                "monthly_rent_cny": 2800,
                "source_note": "中介报价",
            },
        ),
        "请导入",
        access.context,
        access,
        source_text="本轮补录指令",
        session_id=SESSION_ID,
    )
    assert access.writes == ["propose"]
    action_id = trace.result["pending_action"]["id"]
    applied = access.resolve_pending_action(action_id, approve=True)
    assert access.writes == ["propose", "import"]
    assert applied.result["listing"]["source_note"] == "中介报价"


def test_fixture_can_search_with_a_destination_and_compare_with_one_argument():
    access = FixtureBusiness("candidates")
    assert not hasattr(access, "cursor") and not hasattr(access, "resolve_map")
    _, search = service.execute(
        policy.Decision(
            "search_listings",
            {
                "scope": "workspace",
                "city": "杭州",
                "max_monthly_rent_cny": 4000,
                "lease_months": 12,
            },
        ),
        "公司在杭州东站，帮我找房",
        access.context,
        access,
    )
    assert search.status == "ok" and search.result["ids"]
    _, compare = service.execute(
        policy.Decision("compare_listings", {"listing_refs": ["第一套"]}),
        "比较第一套",
        access.context,
        access,
    )
    assert compare.status == "ok"
    assert compare.result["ids"] == search.result["ids"][:1]


def test_candidate_resolution_preserves_ordinal_and_platform_errors():
    context = FixtureBusiness("candidates").context
    local, platform = context.facts.candidates[:2]
    platform = platform.model_copy(
        update={"provider": "wellcee", "reference": "offering"}
    )
    context.facts.candidates = [local, platform]
    assert resolve_candidate("第一套", context) == local
    assert resolve_candidate("第2套", context, external_only=True) == platform
    assert resolve_candidate("offering", context, external_only=True) == platform
    with pytest.raises(AgentError) as ordinal:
        resolve_candidate("第1套", context, external_only=True)
    assert ordinal.value.code == "external_listing_required"
    with pytest.raises(AgentError) as direct:
        resolve_candidate(local.id, context, external_only=True)
    assert direct.value.code == "listing_reference_unresolved"


@pytest.mark.parametrize(
    "arguments",
    [
        {"operation": "create", "listing_ref": "第一套"},
        {"operation": "create", "slot": SLOT},
        {
            "operation": "create",
            "listing_ref": "第一套",
            "slot": SLOT,
            "appointment_id": "appointment-1",
        },
        {"operation": "reschedule", "appointment_id": "appointment-1"},
        {"operation": "cancel", "slot": SLOT},
    ],
)
def test_viewing_requires_arguments_for_the_selected_operation(arguments):
    access = FixtureBusiness("appointment")
    _, trace = service.execute(
        policy.Decision("manage_viewing", arguments),
        "调整看房预约",
        access.context,
        access,
    )
    assert trace.status == "needs_input"
    assert trace.result["code"] == "invalid_arguments"
    assert access.writes == []


def test_registry_projects_current_steps_and_merged_historical_trace():
    source = TraceStep(
        tool="search_listings",
        arguments={"scope": "platform"},
        result={
            "code": "over_budget",
            "ids": ["source-1"],
            "source_statuses": [
                {
                    "provider": "wellcee",
                    "label": "Wellcee",
                    "status": "ok",
                    "count": 1,
                    "stale": False,
                }
            ],
            "external_matches": [{"id": "source-1"}],
        },
        summary="房" * 750,
    )
    comparison = TraceStep(
        tool="compare_listings",
        result={
            "destination": None,
            "items": [
                {
                    "listing": {"id": "source-1", "title": "样本"},
                    "costs": {"monthly_known_total_cny": 2800},
                    "commute": {"status": "not_requested", "route": "unused"},
                }
            ],
        },
    )

    assert observation(source) == {
        "tool": "search_listings",
        "arguments": {"scope": "platform"},
        "status": "ok",
        "result": {
            "code": "over_budget",
            "ids": ["source-1"],
            "source_statuses": [
                {"label": "Wellcee", "status": "ok", "count": 1, "stale": False}
            ],
        },
        "summary": "房" * 700,
    }
    assert observation(comparison)["result"] == {
        "destination": None,
        "items": [
            {
                "id": "source-1",
                "costs": {"monthly_known_total_cny": 2800},
                "commute": {
                    "status": "not_requested",
                    "source": None,
                    "duration_seconds": None,
                },
            }
        ],
    }

    merged = Trace(
        tool=comparison.tool,
        arguments={},
        result=comparison.result
        | source.result
        | {"citations": [{"id": "evidence-1"}]},
    )
    historical = Turn(
        id=1,
        text="找房并比较",
        reply="已完成",
        mode="demo",
        trace=merged,
        metrics=ContextMetrics(
            load_ms=0, sql_queries=1, estimated_input_tokens=10, output_reserved=80
        ),
    )
    assert list(tool_preview(historical).items()) == [
        ("code", "over_budget"),
        ("ids", ["source-1"]),
        ("citations", [{"id": "evidence-1"}]),
    ]


def test_context_retains_compact_facts_and_450_character_fallback():
    context = FixtureBusiness().context
    model = Model(AgentSettings(_env_file=None, context_tokens=7200, output_tokens=650))
    initial, _ = prepare_messages(context, "查房", {}, 7200, 650, model=model)
    messages, _ = append_step_messages(
        initial,
        [
            TraceStep(
                tool="search_listings",
                arguments={"scope": "platform", "keyword": "房" * 3000},
                summary="房" * 750,
                result={"ids": ["one"]},
            )
        ],
        CONTINUE,
        {},
        model,
        {},
        (),
    )
    assert messages[:-2] == initial
    state = initial[-2]["content"].removeprefix("结构化事实：")
    assert state == json.dumps(
        json.loads(state), ensure_ascii=False, separators=(",", ":")
    )
    steps = messages[-2]["content"].split("\n", 1)[1]
    assert json.loads(steps) == [
        {
            "tool": "search_listings",
            "status": "ok",
            "scope": "platform",
            "result": {"ids": ["one"]},
            "summary": "房" * 450,
        }
    ]
