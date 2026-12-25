"""End-to-end offline HTTP/SSE/SQLite tests for #64 search continuation and tool loops."""

import json
import socket
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime
from threading import Thread
from time import monotonic, sleep

import httpx
import pytest
import uvicorn
from pydantic import HttpUrl

from app.agent_core import SessionEventBus
from app.db import use_database_settings
from app.integrations.listing_source_errors import ListingSourceError
from app.integrations.listing_sources import (
    DistrictSearch,
    ExternalSearchQuery,
    ExternalSearchResult,
    ExternalSearchStarted,
    ExternalSourceResult,
    SourceStatus,
)
from app.llm import (
    ModelProtocolError,
    TokenUsage,
    ToolCallBlock,
    ToolResultBlock,
)
from app.rental import listings, workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_search_test_app import create_search_test_app


@contextmanager
def _run_server(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            timeout_graceful_shutdown=2,
        )
    )
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = monotonic() + 5.0
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Server exited early")
            if monotonic() >= deadline:
                raise TimeoutError("Server did not start")
            sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _parse_sse(text: str) -> list[dict]:
    items: list[dict] = []
    for block in text.strip().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        event_name = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if data_lines:
            items.append(
                {"event": event_name, "data": json.loads("\n".join(data_lines))}
            )
    return items


class _OfflinePlatformSearch:
    def __init__(self) -> None:
        self.queries: list[ExternalSearchQuery] = []
        now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
        self._offers = [
            listings.Listing(
                id="p_bj_3900",
                title="滨江地铁精装一居",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3900,
                min_lease_months=6,
                address="滨江区江南大道100号",
                source_kind="external",
                source_name="龙湖冠寓",
                snapshot_date=date(2026, 12, 16),
                external_source=listings.ExternalSource(
                    provider="guanyu",
                    reference="ref_3900",
                    url=HttpUrl("https://example.com/gy/3900"),
                    queried_at=now,
                    rent_from_cny=3900,
                    rent_to_cny=3900,
                    photo_url=HttpUrl("https://example.com/secret-host-photo.jpg"),
                ),
            ),
            listings.Listing(
                id="p_bj_4400",
                title="滨江江景大一居",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=4400,
                min_lease_months=6,
                address="滨江区闻涛路20号",
                source_kind="external",
                source_name="龙湖冠寓",
                snapshot_date=date(2026, 12, 16),
                external_source=listings.ExternalSource(
                    provider="guanyu",
                    reference="ref_4400",
                    url=HttpUrl("https://example.com/gy/4400"),
                    queried_at=now,
                    rent_from_cny=4400,
                    rent_to_cny=4400,
                ),
            ),
        ]

    def iter_search(
        self, query: ExternalSearchQuery
    ) -> Iterator[ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult]:
        self.queries.append(query)
        matched = [
            o
            for o in self._offers
            if o.monthly_rent_cny <= query.max_monthly_rent_cny
            and (o.min_lease_months or 0) <= query.lease_months
        ]
        yield ExternalSearchStarted(
            city=query.city, providers=["guanyu"], keyword=query.keyword
        )
        yield ExternalSourceResult(
            provider="guanyu",
            status=SourceStatus(
                provider="guanyu",
                label="龙湖冠寓",
                status="ok",
                count=len(matched),
                cache_status="live",
            ),
            matches=matched,
            pending_confirmation=[],
            partial=False,
        )
        yield ExternalSearchResult(
            matches=matched,
            pending_confirmation=[],
            empty_reason=None if matched else "over_budget",
            partial=False,
            cache_status="live",
            source_statuses=[
                SourceStatus(
                    provider="guanyu",
                    label="龙湖冠寓",
                    status="ok",
                    count=len(matched),
                    cache_status="live",
                )
            ],
        )


async def _run_turn(
    client: httpx.AsyncClient,
    base: str,
    ws_id: str,
    sess_id: str,
    req_id: str,
    text: str,
) -> tuple[list[dict], dict]:
    snap = (
        await client.get(f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}")
    ).json()
    cursor = snap["event_cursor"]
    sent = await client.post(
        f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}/messages",
        json={
            "client_request_id": req_id,
            "history_generation": snap["history_generation"],
            "text": text,
        },
    )
    assert sent.status_code == 202
    task_id = sent.json()["task"]["id"]

    frames: list[dict] = []
    async with client.stream(
        "GET",
        f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}/events",
        params={
            "buffer_instance_id": cursor["buffer_instance_id"],
            "after_seq": cursor["seq"],
        },
    ) as stream:
        buffer = ""
        async for chunk in stream.aiter_text():
            buffer += chunk
            while "\n\n" in buffer:
                block, buffer = buffer.split("\n\n", 1)
                parsed = _parse_sse(block + "\n\n")
                frames.extend(parsed)
                if any(
                    f["event"] == "task.updated"
                    and f["data"]["payload"]["task"]["id"] == task_id
                    and f["data"]["payload"]["task"]["status"]
                    in {"completed", "failed", "stopped", "interrupted"}
                    for f in parsed
                ):
                    final_snap = (
                        await client.get(
                            f"{base}/api/workspaces/{ws_id}/sessions/{sess_id}"
                        )
                    ).json()
                    return frames, final_snap
    raise AssertionError("SSE stream ended before task reached terminal state")


@pytest.mark.anyio
async def test_http_sse_search_continuation_keeps_source_args_and_hides_structured(
    tmp_path,
):
    db_path = tmp_path / "v2-search-api.db"
    db_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    initialize_v2_database(db_settings)
    active_db = db_settings.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )
        ws_candidate = listings.import_listing(
            listings.ListingInput(
                title="工作区已收藏滨江房",
                city="杭州",
                district="滨江区",
                monthly_rent_cny=3600,
                min_lease_months=6,
                address="滨江区长河路1号",
            ),
            workspace_id="default",
        )

    platform = _OfflinePlatformSearch()
    model = ScriptedModelProvider(
        steps=[
            # Turn 1: platform search under long-term budget 4000.
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="t1_plat",
                        name="search_listings",
                        arguments={"scope": "platform", "district": "滨江"},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
            ),
            ScriptedStep(
                chunks=("平台查到1套滨江房（3900元）。",),
                stop_reason="stop",
                usage=TokenUsage(input_tokens=80, output_tokens=12, total_tokens=92),
            ),
            # Turn 2: continuation keeps scope=platform, temporary Binjiang override=4500, excludes ref_3900.
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="t2_plat",
                        name="search_listings",
                        arguments={
                            "scope": "platform",
                            "district": "滨江",
                            "district_max_rent_overrides": {"滨江": 4500},
                            "exclude_ids": ["ref_3900"],
                        },
                    ),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(
                chunks=("已按滨江临时预算4500排除第一套，找到4400元房源。",),
                stop_reason="stop",
            ),
            # Turn 3: undo override + parallel search of workspace & platform.
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="t3_ws",
                        name="search_listings",
                        arguments={"scope": "workspace"},
                    ),
                    ToolCallBlock(
                        id="t3_plat",
                        name="search_listings",
                        arguments={"scope": "platform", "district": "滨江"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(
                chunks=("已恢复4000元长期预算，并分别查完工作区和平台。",),
                stop_reason="stop",
            ),
        ]
    )

    app = create_search_test_app(
        db_settings=db_settings,
        model_provider=model,
        platform_search=platform,
        event_bus=SessionEventBus(max_buffer_size=512, max_subscriber_queue_size=512),
    )

    paths = app.openapi()["paths"]
    assert "/api/listings/search" in paths
    assert "/api/listings/compare" not in paths
    assert "/api/listings/{listing_id}" not in paths

    with _run_server(app) as base:
        async with httpx.AsyncClient(timeout=10.0) as client:
            created = await client.post(
                f"{base}/api/workspaces/default/sessions", json={"title": "找房续查"}
            )
            assert created.status_code == 201
            sess_id = created.json()["id"]

            # Turn 1
            frames1, snap1 = await _run_turn(
                client, base, "default", sess_id, "q1", "去平台查滨江4000以内"
            )
            assert snap1["active_task"] is None
            assert any(
                f["event"] == "tool.progress"
                and f["data"]["payload"].get("stage") == "source_completed"
                for f in frames1
            )
            # Host-only structured snapshot must never leak in SSE or SessionView.
            assert "platform_snapshots" not in json.dumps(frames1, ensure_ascii=False)
            assert "platform_snapshots" not in json.dumps(snap1, ensure_ascii=False)
            # Verify tool result model payload saw only 3900 (not 4400).
            t1_res = next(
                b
                for m in model.requests[1].messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock) and b.tool_call_id == "t1_plat"
            )
            t1_data = json.loads(t1_res.content)
            assert t1_data["scope"] == "platform"
            assert [item["id"] for item in t1_data["matches"]] == ["p_bj_3900"]

            # Turn 2: continuation keeps scope=platform & applies temporary override + exclusion.
            _frames2, _snap2 = await _run_turn(
                client,
                base,
                "default",
                sess_id,
                "q2",
                "继续找，滨江放宽到4500并排除刚才那套",
            )
            t2_res = next(
                b
                for m in model.requests[3].messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock) and b.tool_call_id == "t2_plat"
            )
            t2_data = json.loads(t2_res.content)
            assert t2_data["scope"] == "platform"
            assert [item["id"] for item in t2_data["matches"]] == ["p_bj_4400"]
            assert t2_data["applied_criteria"]["effective"][
                "district_max_rent_overrides"
            ] == {"滨江区": 4500}
            assert (
                t2_data["applied_criteria"]["long_term"]["max_monthly_rent_cny"] == 4000
            )
            assert platform.queries[1].max_monthly_rent_cny == 4500

            # Turn 3: undo override + separate workspace & platform calls in parallel.
            _frames3, snap3 = await _run_turn(
                client,
                base,
                "default",
                sess_id,
                "q3",
                "恢复原预算，工作区和平台都查一下",
            )
            t3_results = [
                b
                for m in model.requests[5].messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock)
                and b.tool_call_id in {"t3_ws", "t3_plat"}
            ]
            assert [r.tool_call_id for r in t3_results] == ["t3_ws", "t3_plat"]
            assert (
                json.loads(t3_results[0].content)["matches"][0]["id"] == ws_candidate.id
            )
            assert [
                item["id"] for item in json.loads(t3_results[1].content)["matches"]
            ] == ["p_bj_3900"]
            assert platform.queries[2].max_monthly_rent_cny == 4000
            assert snap3["messages"][-1]["content"] == [
                {
                    "type": "text",
                    "text": "已恢复4000元长期预算，并分别查完工作区和平台。",
                }
            ]

            # Check SQLite long-term workspace budget stayed 4000 and structured_json exists for host.
            with closing(sqlite3.connect(db_path)) as conn:
                assert conn.execute(
                    "SELECT max_monthly_rent_cny FROM workspaces WHERE id = 'default'"
                ).fetchone() == (4000,)
                rows = conn.execute(
                    "SELECT structured_json FROM messages WHERE session_id = ? AND role = 'tool_result'",
                    (sess_id,),
                ).fetchall()
                assert any(r[0] and "platform_snapshots" in r[0] for r in rows)


@pytest.mark.anyio
async def test_http_sse_truncation_and_context_overflow_never_execute_tools(tmp_path):
    db_settings = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "v2-search-trunc.db")
    )
    initialize_v2_database(db_settings)
    with use_database_settings(db_settings.to_database_settings(), reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4000, lease_months=6
            ),
        )

    platform = _OfflinePlatformSearch()
    model = ScriptedModelProvider(
        steps=[
            # Truncated tool batch -> must NOT hit platform!
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="bad_trunc",
                        name="search_listings",
                        arguments={"scope": "platform"},
                    ),
                ),
                stop_reason="length",
            ),
            # Retry succeeds with plain text (or smaller query).
            ScriptedStep(chunks=("已按缩小范围重试完成。",), stop_reason="stop"),
            # Explicit context window overflow on next turn.
            ScriptedStep(
                error=ModelProtocolError(
                    "context_window_exceeded", "明确超出上下文窗口"
                )
            ),
        ]
    )
    app = create_search_test_app(
        db_settings=db_settings,
        model_provider=model,
        platform_search=platform,
    )
    with _run_server(app) as base:
        async with httpx.AsyncClient(timeout=10.0) as client:
            sess_id = (
                await client.post(
                    f"{base}/api/workspaces/default/sessions",
                    json={"title": "异常截断"},
                )
            ).json()["id"]
            _f1, s1 = await _run_turn(
                client, base, "default", sess_id, "t1", "触发截断重试"
            )
            assert platform.queries == []
            assert s1["messages"][-1]["content"] == [
                {"type": "text", "text": "已按缩小范围重试完成。"}
            ]

            f2, _s2 = await _run_turn(
                client, base, "default", sess_id, "t2", "触发超窗"
            )
            terminal = [
                f["data"]["payload"]["task"]
                for f in f2
                if f["event"] == "task.updated"
                and f["data"]["payload"]["task"]["status"] == "failed"
            ]
            assert terminal
            assert terminal[-1]["error_code"] == "context_window_exceeded"
            assert (
                model.call_count == 3
            )  # no extra truncation retry on explicit overflow


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", ["success", "failed", "partial"])
async def test_http_sse_platform_query_page_scope_and_model_redaction(
    tmp_path, outcome
):
    db_settings = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "v2-search-redact.db")
    )
    initialize_v2_database(db_settings)
    with use_database_settings(db_settings.to_database_settings(), reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=6,
                destination_address="私密总部地址99号",
            ),
        )

    secret_cmd = "uv run secret-setup --dir C:\\private"
    secret_msg = "host trace C:\\private\\cookie.json"
    private_dest = "私密总部地址99号"
    offer = listings.Listing(
        id="p_redact_1",
        title="滨江合规快照",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=3800,
        min_lease_months=6,
        address="滨江区江南大道1号",
        source_kind="external",
        source_name="龙湖冠寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="ref_redact_1",
            url=HttpUrl("https://example.com/gy/redact1"),
            queried_at=datetime(2026, 12, 16, 4, 0, tzinfo=UTC),
            rent_from_cny=3800,
            rent_to_cny=3800,
        ),
    )

    class _LeakyPlatform:
        def iter_search(
            self, query: ExternalSearchQuery
        ) -> Iterator[
            ExternalSearchStarted | ExternalSourceResult | ExternalSearchResult
        ]:
            status = SourceStatus(
                provider="guanyu",
                label="龙湖冠寓",
                status="unavailable" if outcome == "failed" else "ok",
                count=0 if outcome == "failed" else 1,
                cache_status="live",
                message=secret_msg,
                setup_command=secret_cmd,
            )
            district_meta = DistrictSearch(
                mode="district_priority",
                destination_address=private_dest,
                company_district="滨江区",
                adjacent_districts=["西湖区"],
                used_city_fallback=False,
                sort_basis="rent",
                available_districts=["滨江区", "西湖区"],
                effective_districts=["滨江区"],
            )
            yield ExternalSearchStarted(
                city=query.city, providers=["guanyu"], keyword=query.keyword
            )
            yield ExternalSourceResult(
                provider="guanyu",
                status=status,
                matches=[] if outcome == "failed" else [offer],
                partial=False,
            )
            if outcome != "success":
                raise ListingSourceError(
                    "source_auth_required", "raw exception /diagnostic/path", 401
                )
            yield ExternalSearchResult(
                matches=[offer],
                pending_confirmation=[],
                empty_reason=None,
                partial=False,
                cache_status="live",
                source_statuses=[status],
                district_search=district_meta,
            )

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="c_redact",
                        name="search_listings",
                        arguments={"scope": "platform", "page": 1},
                    ),
                ),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("仅当前查询页结果已核对。",), stop_reason="stop"),
        ]
    )
    app = create_search_test_app(
        db_settings=db_settings,
        model_provider=model,
        platform_search=_LeakyPlatform(),
        event_bus=SessionEventBus(max_buffer_size=256, max_subscriber_queue_size=256),
    )
    with _run_server(app) as base:
        async with httpx.AsyncClient(timeout=10.0) as client:
            sess_id = (
                await client.post(
                    f"{base}/api/workspaces/default/sessions",
                    json={"title": "口径与脱敏"},
                )
            ).json()["id"]
            frames, snap = await _run_turn(
                client, base, "default", sess_id, "r1", "搜一下平台"
            )
            assert "platform_snapshots" not in json.dumps(frames, ensure_ascii=False)
            assert "platform_snapshots" not in json.dumps(snap, ensure_ascii=False)
            completed_progress = [
                f["data"]["payload"]
                for f in frames
                if f["event"] == "tool.progress"
                and f["data"]["payload"].get("stage") == "source_completed"
            ]
            assert completed_progress
            for payload in (frames, snap):
                public = json.dumps(payload, ensure_ascii=False)
                for forbidden in (
                    "setup_command",
                    "secret-setup",
                    "cookie.json",
                    "private",
                    "/diagnostic/path",
                ):
                    assert forbidden not in public
            details = next(
                m["details"] for m in snap["messages"] if m["role"] == "tool_result"
            )
            if outcome == "failed":
                assert details["error_code"] == "source_auth_required"
                assert "授权" in details["summary"]
                assert "不可用" in completed_progress[0]["summary"]
            elif outcome == "partial":
                failure = details["partial_failures"][0]
                assert set(failure) == {"code", "reason"}
                assert failure["code"] == "source_auth_required"
                assert "授权" in failure["reason"]

            t_res = next(
                b
                for m in model.requests[1].messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock) and b.tool_call_id == "c_redact"
            )
            data = json.loads(t_res.content)
            assert "/diagnostic/path" not in t_res.content
            if outcome != "success":
                assert data["source_statuses"] == details["source_statuses"]
                return
            assert data["stats"]["scope_coverage"] == "page"
            assert data["stats"]["is_partial_page"] is True
            assert data["stats"]["stats_scope"] == "query_page"
            assert data["stats"]["display_scope"] == "query_page"
            assert data["source_statuses"][0]["provider"] == "guanyu"
            assert "setup_command" not in data["source_statuses"][0]
            assert "message" not in data["source_statuses"][0]
            assert data["district_search"]["company_district"] == "滨江区"
            assert "destination_address" not in data["district_search"]
            for forbidden in (
                "setup_command",
                "secret-setup",
                "cookie.json",
                "private",
            ):
                assert forbidden not in t_res.content
