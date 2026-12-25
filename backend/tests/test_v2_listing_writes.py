"""Red-green tests for #66 batch save (save_external_candidate) and manual import (import_listing)."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from threading import Barrier
from time import monotonic, sleep
from typing import Any

import httpx
import pytest
from pydantic import HttpUrl, ValidationError

from app.agent_core import (
    AgentKernel,
    KernelCommandError,
    SessionEventBus,
    ToolExecutionContext,
    ToolRegistry,
    storage,
)
from app.db import connect, use_database_settings
from app.llm import ModelRequest, ToolCallBlock, ToolResultBlock
from app.rental import listings, workspaces
from app.rental_agent import approval_setup, listing_writes, tool_setup
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.knowledge import V2KnowledgeService
from app.rental_agent.search import register_search_tools
from tests.support.offline_v2 import make_local_embedding_client
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.support.v2_test_app import create_offline_test_app
from tests.test_v2_sessions import _run_loopback_server


def _wait_view(client: httpx.Client, path: str, ready) -> dict[str, Any]:
    deadline = monotonic() + 5.0
    while True:
        view = client.get(path).json()
        if ready(view):
            return view
        assert monotonic() < deadline, view
        sleep(0.02)


def _send_and_wait(
    client: httpx.Client, path: str, text: str, req_id: str | None = None
):
    view = client.get(path).json()
    res = client.post(
        path + "/messages",
        json={
            "text": text,
            "history_generation": view["history_generation"],
            "client_request_id": req_id or text,
        },
    )
    assert res.status_code == 202, res.text
    return _wait_view(
        client, path, lambda v: v["pending_approval"] or not v["active_task"]
    )


def _decision_payload(
    view: dict[str, Any],
    *,
    decision: str = "approve",
    client_request_id: str = "click",
    **extras: object,
) -> tuple[str, dict[str, Any]]:
    card = view["pending_approval"]
    assert card is not None
    payload: dict[str, Any] = {
        "task_id": card["task_id"],
        "batch_message_id": card["trigger_message_id"],
        "history_generation": view["history_generation"],
        "client_request_id": client_request_id,
        "decision": decision,
        **extras,
    }
    return card["id"], payload


def _make_offer(
    offer_id: str,
    ref: str,
    *,
    title: str,
    rent: int = 3800,
    city: str = "杭州",
    district: str = "滨江区",
    min_lease_months: int | None = 6,
    provider: listings.ExternalProvider = "guanyu",
    queried_at: datetime | None = None,
    snapshot_date: date = date(2026, 12, 16),
    matched_keyword: str | None = "地铁",
    snapshot_fallback: bool = False,
    source_name: str = "示例公寓",
) -> listings.Listing:
    now = queried_at or datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
    return listings.Listing(
        id=offer_id,
        title=title,
        city=city,
        district=district,
        monthly_rent_cny=rent,
        min_lease_months=min_lease_months,
        address=f"{district}示例路{ref}",
        source_kind="external",
        source_name=source_name,
        snapshot_date=snapshot_date,
        external_source=listings.ExternalSource(
            provider=provider,
            reference=ref,
            url=HttpUrl(f"https://example.invalid/listings/{ref}"),
            queried_at=now,
            rent_from_cny=rent,
            rent_to_cny=rent,
            matched_keyword=matched_keyword,
            snapshot_fallback=snapshot_fallback,
        ),
    )


class _StaticPlatformSearch:
    def __init__(self, offers: list[listings.Listing]) -> None:
        self.offers = offers
        self.calls = 0

    def iter_search(self, query):
        from app.integrations.listing_sources import (
            ExternalSearchResult,
            ExternalSearchStarted,
            ExternalSourceResult,
            SourceStatus,
        )

        self.calls += 1
        by_provider: dict[listings.ExternalProvider, list[listings.Listing]] = {}
        for offer in self.offers:
            prov = offer.external_source.provider if offer.external_source else "guanyu"
            by_provider.setdefault(prov, []).append(offer)
        providers = list(by_provider.keys()) or ["guanyu"]
        yield ExternalSearchStarted(
            city=query.city, providers=providers, keyword=query.keyword
        )
        statuses = []
        for prov in providers:
            items = by_provider.get(prov, [])
            st = SourceStatus(
                provider=prov,
                label="示例公寓",
                status="ok",
                count=len(items),
                cache_status="live",
            )
            statuses.append(st)
            yield ExternalSourceResult(
                provider=prov,
                status=st,
                matches=[i for i in items if i.min_lease_months is not None],
                pending_confirmation=[i for i in items if i.min_lease_months is None],
                partial=False,
            )
        yield ExternalSearchResult(
            matches=[i for i in self.offers if i.min_lease_months is not None],
            pending_confirmation=[i for i in self.offers if i.min_lease_months is None],
            empty_reason=None if self.offers else "over_budget",
            partial=False,
            cache_status="live",
            source_statuses=statuses,
        )


def _setup_kernel(
    tmp_path: Path,
    *,
    offers: list[listings.Listing],
    provider: ScriptedModelProvider,
    save_listing=listings.save_external_listing,
):
    db_path = tmp_path / "v2.db"
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4500, lease_months=6
            ),
        )
        ws2 = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="北京区",
                city="杭州",
                max_monthly_rent_cny=4500,
                lease_months=6,
            )
        )
    platform = _StaticPlatformSearch(offers)
    knowledge = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=make_local_embedding_client(),
        model_provider=None,
        allow_online_embeddings=False,
    )
    registry = tool_setup.build_v2_tool_registry(
        db_settings=active_db,
        knowledge_service=knowledge,
        platform_search=platform,
    )
    policy = approval_setup.build_write_policy(save_listing=save_listing)
    kernel = AgentKernel(
        db_settings=active_db,
        model_provider=provider,
        event_bus=SessionEventBus(),
        tool_registry=registry,
        write_policy=policy,
        context_policy=tool_setup.build_v2_context_policy(db_settings=active_db),
    )
    return db_path, active_db, v2_db, ws2.id, platform, kernel


def _wait_kernel(kernel: AgentKernel, scope_id: str, session_id: str, ready):
    deadline = monotonic() + 5.0
    while True:
        view = kernel.get_session_view(scope_id, session_id)
        if ready(view):
            return view
        assert monotonic() < deadline, view
        sleep(0.02)


def _search_snapshot_ids_in_kernel(
    kernel: AgentKernel, scope_id: str, session_id: str
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records = storage.load_session_history(kernel._db_settings, session_id)
    tool_rows = [r for r in records if r.role == "tool_result"]
    assert tool_rows
    last_search = tool_rows[-1]
    assert last_search.structured is not None
    assert last_search.details is not None
    items = [
        *last_search.details["matches"],
        *last_search.details["pending_confirmation"],
    ]
    by_id = last_search.structured["platform_snapshots_by_id"]
    assert isinstance(by_id, dict)
    return items, by_id


def test_platform_search_attaches_workspace_bound_snapshot_ids(tmp_path: Path):
    offers = [
        _make_offer("o1", "ref_1", title="房源A", rent=3800, min_lease_months=6),
        _make_offer("o2", "ref_2", title="房源B", rent=3900, min_lease_months=None),
    ]
    db_path = tmp_path / "snap.db"
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4500, lease_months=6
            ),
        )
        ws2 = workspaces.create_workspace(
            workspaces.WorkspaceCreate(
                name="工作区二", city="杭州", max_monthly_rent_cny=4500, lease_months=6
            )
        )

    from threading import Event

    from app.agent_core import ToolExecutionContext, ToolRegistry

    reg = ToolRegistry()
    register_search_tools(
        reg, db_settings=active_db, platform_search=_StaticPlatformSearch(offers)
    )
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    def run_for(scope_id: str):
        return tool.contextual_handler(
            {"scope": "platform"},
            ToolExecutionContext(
                scope_id=scope_id,
                session_id="s1",
                task_id="t1",
                history_generation=0,
                tool_call_id="c1",
                call_index=0,
                step_number=1,
                cancel_event=Event(),
                report_progress=lambda _s, _d: None,
            ),
        )

    r1 = run_for("default")
    r2 = run_for(ws2.id)
    m1 = json.loads(r1.model_content)
    m2 = json.loads(r2.model_content)
    assert len(m1["matches"]) == 1
    assert len(m1["pending_confirmation"]) == 1
    s1_match = m1["matches"][0]["snapshot_id"]
    s1_pending = m1["pending_confirmation"][0]["snapshot_id"]
    s2_match = m2["matches"][0]["snapshot_id"]
    assert len(s1_match) == 64 and len(s1_pending) == 64
    assert s1_match != s2_match
    assert r1.structured is not None
    expected_hash = listings.compute_snapshot_id(
        "default", r1.structured["platform_snapshots"]["guanyu:ref_1"]
    )
    assert s1_match == expected_hash
    assert (
        r1.structured["platform_snapshots_by_id"][s1_match]
        == (r1.structured["platform_snapshots"]["guanyu:ref_1"])
    )


def test_prepare_rejects_over_six_duplicate_empty_fabricated_cross_scope_and_incomplete(
    tmp_path: Path,
):
    offers = [
        _make_offer(f"o{i}", f"ref_{i}", title=f"房源{i}", rent=3500 + i * 100)
        for i in range(7)
    ]
    provider = ScriptedModelProvider(
        handler=lambda req, idx: (
            ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id="search_0",
                        name="search_listings",
                        arguments={"scope": "platform"},
                    ),
                ),
                stop_reason="tool_use",
            )
            if not any(m.role == "tool" for m in req.messages)
            else ScriptedStep(chunks=("搜索完成",), stop_reason="stop")
        )
    )
    _, active_db, _, ws2_id, _, kernel = _setup_kernel(
        tmp_path, offers=offers, provider=provider
    )
    try:
        sess1 = kernel.create_session("default")
        sess2 = kernel.create_session("default")
        sess_ws2 = kernel.create_session(ws2_id)
        kernel.submit_message(
            "default",
            sess1.id,
            client_request_id="r1",
            history_generation=0,
            text="搜房",
        )
        _wait_kernel(kernel, "default", sess1.id, lambda v: v.active_task is None)
        kernel.submit_message(
            ws2_id,
            sess_ws2.id,
            client_request_id="r2",
            history_generation=0,
            text="搜房",
        )
        _wait_kernel(kernel, ws2_id, sess_ws2.id, lambda v: v.active_task is None)

        items_ws1, _ = _search_snapshot_ids_in_kernel(kernel, "default", sess1.id)
        items_ws2, _ = _search_snapshot_ids_in_kernel(kernel, ws2_id, sess_ws2.id)
        sids = [i["snapshot_id"] for i in items_ws1]
        ws2_sid = items_ws2[0]["snapshot_id"]

        with (
            use_database_settings(active_db, reject_v1=True),
            connect() as conn,
            conn.cursor() as cur,
        ):

            def check(scope_id: str, session_id: str, snapshot_ids: list[str]):
                return listing_writes.prepare_listing_write(
                    cur,
                    scope_id,
                    listing_writes.SAVE_EXTERNAL,
                    {"snapshot_ids": snapshot_ids},
                    storage.WriteContext(
                        session_id=session_id,
                        task_id="t",
                        batch_message_id=1,
                    ),
                )

            # Empty
            with pytest.raises(ValueError):
                check("default", sess1.id, [])
            # More than 6
            with pytest.raises(ValueError):
                check("default", sess1.id, sids[:7])
            # Duplicate
            with pytest.raises(ValueError):
                check("default", sess1.id, [sids[0], sids[0]])
            # Fabricated
            with pytest.raises(ValueError):
                check("default", sess1.id, ["f" * 64])
            # Cross-session (same workspace, different session)
            with pytest.raises(ValueError):
                check("default", sess2.id, [sids[0]])
            # Cross-workspace
            with pytest.raises(ValueError):
                check("default", sess1.id, [ws2_sid])
            with pytest.raises(ValueError):
                check("default", sess_ws2.id, [ws2_sid])

            # Tampered / incomplete snapshot in DB rejected even if ID matches list
            bad_listing = _make_offer("bad", "ref_bad", title="缺URL房源")
            bad_dump = bad_listing.model_dump(mode="json")
            bad_dump["external_source"]["reference"] = "   "
            bad_sid = listings.compute_snapshot_id("default", bad_dump)
            cur.execute(
                """
                INSERT INTO messages (
                    session_id, task_id, role, kind, content_json, structured_json, created_at
                ) VALUES (%s, 't_bad', 'tool_result', 'tool_result', '[]', %s, UTC_TIMESTAMP(6))
                """,
                (
                    sess1.id,
                    json.dumps(
                        {
                            "scope": "platform",
                            "workspace_id": "default",
                            "platform_snapshots_by_id": {bad_sid: bad_dump},
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            with pytest.raises(ValueError):
                check("default", sess1.id, [bad_sid])
    finally:
        kernel.shutdown()


def test_batch_save_narrowed_partial_zero_and_db_rollback(tmp_path: Path):
    offers = [
        _make_offer("oA", "ref_A", title="房源A", rent=3600),
        _make_offer("oB", "ref_B", title="房源B", rent=3700),
        _make_offer("oC", "ref_C", title="房源C", rent=3800),
    ]

    def run_case(
        case_name: str,
        *,
        selected_ids_fn=None,
        fail_refs: set[str] | None = None,
        db_trigger_sql: str | None = None,
    ):
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        model_calls_after_save = 0
        fail_refs_set = fail_refs or set()

        def saver(listing: listings.Listing, *, workspace_id: str, transaction=None):
            saved = listings.save_external_listing(
                listing, workspace_id=workspace_id, transaction=transaction
            )
            if (
                listing.external_source is not None
                and listing.external_source.reference in fail_refs_set
            ):
                raise listings.RecoverableListingSaveError(
                    "business_rule_failed",
                    f"{listing.title} 业务校验未通过",
                )
            return saved

        def handler(request: ModelRequest, _index: int) -> ScriptedStep:
            nonlocal model_calls_after_save
            tool_blocks = [
                b
                for m in request.messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock)
            ]
            if not tool_blocks:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="s_0",
                            name="search_listings",
                            arguments={"scope": "platform"},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            if not any(b.name == "save_external_candidate" for b in tool_blocks):
                search_data = json.loads(tool_blocks[-1].content)
                sids = [item["snapshot_id"] for item in search_data["matches"]]
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="save_0",
                            name="save_external_candidate",
                            arguments={"snapshot_ids": sids},
                        ),
                        ToolCallBlock(
                            id="followup_0",
                            name="search_listings",
                            arguments={"scope": "workspace"},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            model_calls_after_save += 1
            return ScriptedStep(chunks=("已重规划汇总",), stop_reason="stop")

        db_path, active_db, _, _, platform, kernel = _setup_kernel(
            case_dir,
            offers=offers,
            provider=ScriptedModelProvider(handler=handler),
            save_listing=saver,
        )
        try:
            sess = kernel.create_session("default")
            kernel.submit_message(
                "default",
                sess.id,
                client_request_id=case_name,
                history_generation=0,
                text="保存三套并续查",
            )
            waiting = _wait_kernel(
                kernel,
                "default",
                sess.id,
                lambda v: v.pending_approval is not None,
            )
            card = waiting.pending_approval
            assert card is not None
            assert card.tool_name == "save_external_candidate"
            assert card.preview is not None
            preview_items = card.preview["items"]
            assert isinstance(preview_items, list)
            expected_keys = {
                "snapshot_id",
                "title",
                "city",
                "monthly_rent_cny",
                "source_name",
                "provider",
                "reference",
                "url",
                "queried_at",
                "snapshot_date",
                "matched_keyword",
                "verification_note",
            }
            assert [set(i.keys()) for i in preview_items] == [expected_keys] * 3
            sids = [i["snapshot_id"] for i in preview_items]

            if db_trigger_sql is not None:
                with sqlite3.connect(db_path) as raw_db:
                    raw_db.execute(db_trigger_sql)

            calls_before_approve = platform.calls
            options = (
                {"selected_snapshot_ids": selected_ids_fn(sids)}
                if selected_ids_fn is not None
                else None
            )
            accepted = kernel.decide_approval(
                "default",
                sess.id,
                task_id=card.task_id,
                batch_message_id=card.trigger_message_id or 0,
                history_generation=waiting.history_generation,
                approval_id=card.id,
                client_request_id=f"approve_{case_name}",
                decision="approve",
                decision_options=options,
            )
            assert accepted.status == "executing"
            done = _wait_kernel(
                kernel, "default", sess.id, lambda v: v.active_task is None
            )
            # Transaction must never call external platform during approval!
            assert platform.calls == calls_before_approve
            with use_database_settings(active_db, reject_v1=True):
                saved_rows = listings.list_listings(workspace_id="default")
            return done, saved_rows, model_calls_after_save, sids
        finally:
            kernel.shutdown()

    # 1. Full success -> continues batch (runs followup_0 without extra replan until end)
    done, saved, _, sids = run_case("full")
    card = done.approval_history[0]
    assert card.status == "completed"
    assert card.result is not None
    assert card.result["status"] == "completed"
    assert card.result["outcome"] == "success"
    assert card.result["narrowed"] is False
    assert [i["status"] for i in card.result["items"]] == ["saved", "saved", "saved"]
    assert {r.title for r in saved} == {"房源A", "房源B", "房源C"}
    assert {r.id for r in saved} == {
        listings.workspace_external_id(
            "default",
            "guanyu",
            f"ref_{ch}",
            f"https://example.invalid/listings/ref_{ch}",
        )
        for ch in ("A", "B", "C")
    }
    tool_statuses = [
        m.details.get("status", "search_ok")
        for m in done.messages
        if m.role == "tool_result" and m.details is not None
    ]
    assert tool_statuses[-2:] == ["completed", "search_ok"]

    # 2. Narrowed (only A selected): B and C unauthorized (NOT failed!), followup skipped, replans once
    done, saved, replans, sids = run_case(
        "narrowed", selected_ids_fn=lambda ids: [ids[0]]
    )
    card = done.approval_history[0]
    assert card.status == "completed"
    assert card.result is not None
    assert card.result["outcome"] == "success"
    assert card.result["narrowed"] is True
    assert [i["status"] for i in card.result["items"]] == [
        "saved",
        "unauthorized",
        "unauthorized",
    ]
    assert [r.title for r in saved] == ["房源A"]
    assert replans == 1
    tool_statuses = [
        m.details.get("status", "search_ok")
        for m in done.messages
        if m.role == "tool_result" and m.details is not None
    ]
    assert tool_statuses[-2:] == ["completed", "skipped"]

    # 3. Partial success (A & C succeed, B raises RecoverableListingSaveError after insert):
    #    savepoint rolls back B only, commits A & C, skips followup, replans once
    done, saved, replans, _ = run_case("partial", fail_refs={"ref_B"})
    card = done.approval_history[0]
    assert card.status == "completed"
    assert card.result is not None
    assert card.result["status"] == "completed"
    assert card.result["outcome"] == "partial_success"
    assert card.result["narrowed"] is False
    assert [i["status"] for i in card.result["items"]] == ["saved", "failed", "saved"]
    assert card.result["items"][1]["reason"]
    assert {r.title for r in saved} == {"房源A", "房源C"}
    assert replans == 1
    tool_statuses = [
        m.details.get("status", "search_ok")
        for m in done.messages
        if m.role == "tool_result" and m.details is not None
    ]
    assert tool_statuses[-2:] == ["completed", "skipped"]

    # 4. Zero success (all fail recoverable): status=failed, outcome=failed, zero saved, skips followup, replans once
    done, saved, replans, _ = run_case("zero", fail_refs={"ref_A", "ref_B", "ref_C"})
    card = done.approval_history[0]
    assert card.status == "failed"
    assert card.result is not None
    assert card.result["status"] == "failed"
    assert card.result["outcome"] == "failed"
    assert [i["status"] for i in card.result["items"]] == ["failed", "failed", "failed"]
    assert saved == []
    assert replans == 1
    tool_statuses = [
        m.details.get("status", "search_ok")
        for m in done.messages
        if m.role == "tool_result" and m.details is not None
    ]
    assert tool_statuses[-2:] == ["failed", "skipped"]

    # 5. Tool message DB failure rolls back entire outer transaction (A, B, C ALL rolled back!)
    done, saved, _, _ = run_case(
        "msg-rollback",
        db_trigger_sql=(
            "CREATE TRIGGER fail_tool_msg BEFORE INSERT ON messages "
            "WHEN NEW.role='tool_result' BEGIN SELECT RAISE(ABORT,'tool msg boom'); END"
        ),
    )
    assert saved == []
    assert done.approval_history[0].status == "failed"

    # 6. Approval receipt DB failure rolls back entire outer transaction even for partial success
    done, saved, _, _ = run_case(
        "receipt-rollback",
        fail_refs={"ref_B"},
        db_trigger_sql=(
            "CREATE TRIGGER fail_appr_upd BEFORE UPDATE ON approvals "
            "WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'receipt boom'); END"
        ),
    )
    assert saved == []
    assert done.approval_history[0].status == "failed"


def test_http_save_validation_quote_conflict_import_layers_and_restart(tmp_path: Path):
    db_path = tmp_path / "http.db"
    chroma_path = tmp_path / "chroma_v2"
    app, _ = create_offline_test_app(
        scenario="listing-save",
        delay_ms=0,
        db_path=db_path,
        chroma_path=chroma_path,
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        ws = "/api/workspaces/default"
        sess_id = client.post(f"{ws}/sessions").json()["id"]
        path = f"{ws}/sessions/{sess_id}"
        waiting = _send_and_wait(client, path, "[batch] 找房并保存")
        card = waiting["pending_approval"]
        assert card is not None and card["tool_name"] == "save_external_candidate"
        sids = [item["snapshot_id"] for item in card["preview"]["items"]]
        assert len(sids) == 3

        # Invalid decision options return 422 and keep card pending
        cid, base = _decision_payload(waiting, client_request_id="bad")
        decision_url = f"{path}/approvals/{cid}/decision"
        for bad_opts in (
            {"selected_snapshot_ids": []},
            {"selected_snapshot_ids": [sids[0], sids[0]]},
            {"selected_snapshot_ids": ["f" * 64]},
            {"confirmed_fields": {"monthly_rent_cny": 3000}},
            {"decision": "reject", "selected_snapshot_ids": [sids[0]]},
        ):
            r = client.post(decision_url, json=base | bad_opts)
            assert r.status_code == 422, (bad_opts, r.text)
        assert client.get(path).json()["pending_approval"]["status"] == "pending"

        # Cross-workspace 404
        other_ws = client.post("/api/workspaces", json={"name": "其他"}).json()["id"]
        assert (
            client.post(
                f"/api/workspaces/{other_ws}/sessions/{sess_id}/approvals/{cid}/decision",
                json=base,
            ).status_code
            == 404
        )

        # Concurrent duplicate approve: exactly one 202 and one 409
        barrier = Barrier(2)

        def click(tag: str):
            barrier.wait(timeout=3)
            return client.post(
                decision_url,
                json=base
                | {"client_request_id": tag, "selected_snapshot_ids": [sids[0]]},
            )

        with ThreadPoolExecutor(2) as pool:
            resps = sorted(
                pool.map(click, ["tab1", "tab2"]), key=lambda r: r.status_code
            )
        assert [r.status_code for r in resps] == [202, 409]
        assert resps[0].json()["status"] == "executing"
        assert resps[1].json()["detail"]["code"] == "approval_conflict"
        done = _wait_view(client, path, lambda v: not v["active_task"])
        result = done["approval_history"][0]["result"]
        assert result["outcome"] == "success"
        assert result["narrowed"] is True
        saved_id = result["items"][0]["listing_id"]
        saved_preview = card["preview"]["items"][0]

        # Stale replay returns 409
        assert (
            client.post(
                decision_url, json=base | {"client_request_id": "replay"}
            ).status_code
            == 409
        )

        # Confirm monthly_rent_cny=3500 via V2 workspace-scoped candidate confirm route.
        patched = client.post(
            f"/api/workspaces/default/candidates/{saved_id}/confirm",
            json={"monthly_rent_cny": 3500},
        )
        assert patched.status_code == 200
        assert patched.json()["confirmed_fields"]["monthly_rent_cny"]["value"] == 3500

    # Restart app on same DB and confirm persisted state survives
    restarted, _ = create_offline_test_app(
        scenario="listing-save",
        delay_ms=0,
        db_path=db_path,
        chroma_path=chroma_path,
    )
    with (
        _run_loopback_server(restarted) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        listed = client.get("/api/listings").json()
        assert len(listed) == 1
        assert listed[0]["id"] == saved_id
        assert listed[0]["confirmed_fields"]["monthly_rent_cny"]["value"] == 3500

    # Verify newer quote save triggers rent_quote_conflict=True without overwriting confirmed value
    newer_offer = listings.Listing(
        id="o_new",
        title=saved_preview["title"],
        city=saved_preview["city"],
        district="滨江区",
        monthly_rent_cny=4600,
        min_lease_months=6,
        address="滨江区示例大道303号",
        source_kind="external",
        source_name=saved_preview["source_name"],
        snapshot_date=date(2026, 12, 17),
        external_source=listings.ExternalSource(
            provider=saved_preview["provider"],
            reference=saved_preview["reference"],
            url=HttpUrl(saved_preview["url"]),
            queried_at=datetime(2026, 12, 17, 4, 0, tzinfo=UTC),
            rent_from_cny=4600,
            rent_to_cny=4600,
        ),
    )
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        expected_id = listings.workspace_external_id(
            "default",
            newer_offer.external_source.provider,
            newer_offer.external_source.reference,
            str(newer_offer.external_source.url),
        )
        assert expected_id == saved_id
        updated = listings.save_external_listing(
            newer_offer.model_copy(update={"id": expected_id}), workspace_id="default"
        )
        assert updated.monthly_rent_cny == 3500
        assert updated.confirmed_fields["monthly_rent_cny"].source_value == 4600
        assert updated.confirmed_fields["monthly_rent_cny"].value == 3500
        assert updated.rent_quote_conflict is True


def test_http_listing_import_layers_and_rollback(tmp_path: Path):
    db_path = tmp_path / "import.db"
    chroma_path = tmp_path / "chroma_v2"
    app, _ = create_offline_test_app(
        scenario="listing-import",
        delay_ms=0,
        db_path=db_path,
        chroma_path=chroma_path,
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        ws = "/api/workspaces/default"
        sess_id = client.post(f"{ws}/sessions").json()["id"]
        path = f"{ws}/sessions/{sess_id}"
        source_text = "滨江一室一厅 3800/月 押一付一 联系核实最短租期"
        waiting = _send_and_wait(client, path, source_text)
        card = waiting["pending_approval"]
        assert card is not None and card["tool_name"] == "import_listing"
        assert card["preview"]["source_text"] == source_text
        assert card["preview"]["extracted"]["monthly_rent_cny"] == 3800

        cid, base = _decision_payload(waiting, client_request_id="imp_bad")
        decision_url = f"{path}/approvals/{cid}/decision"
        for bad_opts in (
            {"confirmed_fields": {}},
            {"confirmed_fields": {"monthly_rent_cny": None}},
            {"selected_snapshot_ids": ["a"]},
            {"decision": "reject", "confirmed_fields": {"min_lease_months": 12}},
        ):
            assert client.post(decision_url, json=base | bad_opts).status_code == 422

        r = client.post(
            decision_url,
            json=base
            | {
                "client_request_id": "imp_ok",
                "confirmed_fields": {
                    "monthly_rent_cny": 3600,
                    "min_lease_months": 12,
                },
            },
        )
        assert r.status_code == 202
        done = _wait_view(client, path, lambda v: not v["active_task"])
        result = done["approval_history"][0]["result"]
        assert result["status"] == "completed"
        listing_id = result["listing_id"]
        assert result["confirmed_fields"]["monthly_rent_cny"]["source_value"] == 3800
        assert result["confirmed_fields"]["monthly_rent_cny"]["value"] == 3600
        assert result["confirmed_fields"]["min_lease_months"]["source_value"] is None
        assert result["confirmed_fields"]["min_lease_months"]["value"] == 12
        assert result["confirmed_fields"]["monthly_rent_cny"]["confirmed_at"]

        listed = client.get("/api/listings").json()
        assert len(listed) == 1
        assert listed[0]["id"] == listing_id
        assert listed[0]["source_note"] == source_text
        assert listed[0]["monthly_rent_cny"] == 3600
        assert listed[0]["min_lease_months"] == 12

        # Second import rolled back on approval receipt failure -> listing count remains 1
        waiting2 = _send_and_wait(client, path, "第二套原文", req_id="second_import")
        with sqlite3.connect(db_path) as raw_db:
            raw_db.execute(
                "CREATE TRIGGER fail_imp_receipt BEFORE UPDATE ON approvals "
                "WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'boom'); END"
            )
        cid2, base2 = _decision_payload(waiting2, client_request_id="imp2")
        assert (
            client.post(f"{path}/approvals/{cid2}/decision", json=base2).status_code
            == 202
        )
        done2 = _wait_view(client, path, lambda v: not v["active_task"])
        assert done2["approval_history"][1]["status"] == "failed"
        assert len(client.get("/api/listings").json()) == 1


def test_http_listing_partial_scenario_end_to_end(tmp_path: Path):
    app, _ = create_offline_test_app(
        scenario="listing-partial",
        delay_ms=0,
        db_path=tmp_path / "partial.db",
        chroma_path=tmp_path / "chroma_v2",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        ws = "/api/workspaces/default"
        sess_id = client.post(f"{ws}/sessions").json()["id"]
        path = f"{ws}/sessions/{sess_id}"
        waiting = _send_and_wait(client, path, "批量保存三套")
        card = waiting["pending_approval"]
        assert card is not None and card["tool_name"] == "save_external_candidate"
        cid, base = _decision_payload(waiting, client_request_id="partial_ok")
        assert (
            client.post(f"{path}/approvals/{cid}/decision", json=base).status_code
            == 202
        )
        done = _wait_view(client, path, lambda v: not v["active_task"])
        result = done["approval_history"][0]["result"]
        assert result["status"] == "completed"
        assert result["outcome"] == "partial_success"
        assert result["narrowed"] is False
        statuses = {item["status"] for item in result["items"]}
        assert statuses == {"saved", "failed"}
        assert sum(i["status"] == "saved" for i in result["items"]) == 2
        assert sum(i["status"] == "failed" for i in result["items"]) == 1
        assert len(client.get("/api/listings").json()) == 2


def test_resave_via_approval_preserves_confirmation_and_reports_quote_conflict(
    tmp_path: Path,
):
    offer_v1 = _make_offer(
        "o1",
        "ref_conflict",
        title="报价冲突房源",
        rent=3800,
        queried_at=datetime(2026, 12, 16, 4, 0, tzinfo=UTC),
        snapshot_date=date(2026, 12, 16),
        snapshot_fallback=True,
        matched_keyword="地铁",
    )
    offer_v2 = _make_offer(
        "o2",
        "ref_conflict",
        title="报价冲突房源",
        rent=4200,
        queried_at=datetime(2026, 12, 17, 4, 0, tzinfo=UTC),
        snapshot_date=date(2026, 12, 17),
        snapshot_fallback=False,
        matched_keyword="地铁",
    )
    round_num = 0

    def handler(request: ModelRequest, _index: int) -> ScriptedStep:
        nonlocal round_num
        turn_tools = []
        for msg in reversed(request.messages):
            if msg.role == "user":
                text = "".join(b.text for b in msg.content if hasattr(b, "text"))
                if not text.startswith("【最新动态工作区】"):
                    break
            if msg.role == "tool":
                turn_tools.extend(
                    b for b in msg.content if isinstance(b, ToolResultBlock)
                )
        turn_tools.reverse()
        if not turn_tools:
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"s_{round_num}",
                        name="search_listings",
                        arguments={"scope": "platform"},
                    ),
                ),
                stop_reason="tool_use",
            )
        if not any(b.name == "save_external_candidate" for b in turn_tools):
            sid = json.loads(turn_tools[-1].content)["matches"][0]["snapshot_id"]
            return ScriptedStep(
                tool_calls=(
                    ToolCallBlock(
                        id=f"sv_{round_num}",
                        name="save_external_candidate",
                        arguments={"snapshot_ids": [sid]},
                    ),
                ),
                stop_reason="tool_use",
            )
        round_num += 1
        return ScriptedStep(chunks=("完成",), stop_reason="stop")

    _, active_db, _, _, platform, kernel = _setup_kernel(
        tmp_path,
        offers=[offer_v1],
        provider=ScriptedModelProvider(handler=handler),
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="c1",
            history_generation=0,
            text="保存1",
        )
        w1 = _wait_kernel(
            kernel, "default", sess.id, lambda v: v.pending_approval is not None
        )
        c1 = w1.pending_approval
        assert c1 is not None and c1.preview is not None
        assert "实时核验未命中" in c1.preview["items"][0]["verification_note"]
        assert "2026-12-16" in c1.preview["items"][0]["verification_note"]
        assert c1.preview["items"][0]["matched_keyword"] == "地铁"
        kernel.decide_approval(
            "default",
            sess.id,
            task_id=c1.task_id,
            batch_message_id=c1.trigger_message_id or 0,
            history_generation=0,
            approval_id=c1.id,
            client_request_id="a1",
            decision="approve",
        )
        d1 = _wait_kernel(kernel, "default", sess.id, lambda v: v.active_task is None)
        assert d1.approval_history[0].result is not None
        item1 = d1.approval_history[0].result["items"][0]
        assert item1["rent_quote_conflict"] is False
        listing_id = item1["listing_id"]

        with use_database_settings(active_db, reject_v1=True):
            listings.confirm_listing_fields(
                listing_id, listings.ListingCorrection(monthly_rent_cny=3600)
            )

        platform.offers = [offer_v2]
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="c2",
            history_generation=0,
            text="保存2",
        )
        w2 = _wait_kernel(
            kernel, "default", sess.id, lambda v: v.pending_approval is not None
        )
        c2 = w2.pending_approval
        assert c2 is not None
        kernel.decide_approval(
            "default",
            sess.id,
            task_id=c2.task_id,
            batch_message_id=c2.trigger_message_id or 0,
            history_generation=0,
            approval_id=c2.id,
            client_request_id="a2",
            decision="approve",
        )
        d2 = _wait_kernel(kernel, "default", sess.id, lambda v: v.active_task is None)
        assert d2.approval_history[1].result is not None
        item2 = d2.approval_history[1].result["items"][0]
        assert item2["status"] == "saved"
        assert item2["listing_id"] == listing_id
        assert item2["rent_quote_conflict"] is True

        with use_database_settings(active_db, reject_v1=True):
            (row,) = listings.list_listings(workspace_id="default")
            assert row.monthly_rent_cny == 3600
            assert row.confirmed_fields["monthly_rent_cny"].source_value == 4200
            assert row.confirmed_fields["monthly_rent_cny"].value == 3600
            assert row.rent_quote_conflict is True
    finally:
        kernel.shutdown()


def test_platform_search_binds_same_reference_different_url_price_and_excluded(
    tmp_path: Path,
):
    from threading import Event

    now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
    offer_a = listings.Listing(
        id="o_same_ref_a",
        title="同编号房源A（低价链接A）",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=3600,
        min_lease_months=6,
        address="滨江区示例路1号",
        source_kind="external",
        source_name="示例公寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="ref_shared",
            url=HttpUrl("https://example.invalid/listings/shared-a"),
            queried_at=now,
            rent_from_cny=3600,
            rent_to_cny=3600,
        ),
    )
    offer_b = listings.Listing(
        id="o_same_ref_b",
        title="同编号房源B（高价链接B）",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=4100,
        min_lease_months=6,
        address="滨江区示例路2号",
        source_kind="external",
        source_name="示例公寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="ref_shared",
            url=HttpUrl("https://example.invalid/listings/shared-b"),
            queried_at=now,
            rent_from_cny=4100,
            rent_to_cny=4100,
        ),
    )
    offer_excl = listings.Listing(
        id="o_same_ref_excl",
        title="同编号超预算排除项",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=5200,
        min_lease_months=6,
        address="滨江区示例路3号",
        source_kind="external",
        source_name="示例公寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="ref_shared",
            url=HttpUrl("https://example.invalid/listings/shared-excl"),
            queried_at=now,
            rent_from_cny=5200,
            rent_to_cny=5200,
        ),
    )

    db_path = tmp_path / "same_ref.db"
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4500, lease_months=6
            ),
        )

    reg = ToolRegistry()
    register_search_tools(
        reg,
        db_settings=active_db,
        platform_search=_StaticPlatformSearch([offer_a, offer_b, offer_excl]),
    )
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    ctx = ToolExecutionContext(
        scope_id="default",
        session_id="sess_same_ref",
        task_id="t1",
        history_generation=0,
        tool_call_id="c1",
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=lambda _s, _d: None,
    )
    res = tool.contextual_handler({"scope": "platform"}, ctx)
    assert res.is_error is False
    assert res.details is not None and res.structured is not None
    matches = res.details["matches"]
    assert [m["id"] for m in matches] == ["o_same_ref_a", "o_same_ref_b"]
    sid_a = matches[0]["snapshot_id"]
    sid_b = matches[1]["snapshot_id"]
    assert sid_a != sid_b
    by_id = res.structured["platform_snapshots_by_id"]
    assert set(by_id.keys()) == {sid_a, sid_b}
    assert by_id[sid_a]["external_source"]["url"] == (
        "https://example.invalid/listings/shared-a"
    )
    assert by_id[sid_a]["monthly_rent_cny"] == 3600
    assert by_id[sid_b]["external_source"]["url"] == (
        "https://example.invalid/listings/shared-b"
    )
    assert by_id[sid_b]["monthly_rent_cny"] == 4100
    excluded = res.details["excluded"]
    assert [e["id"] for e in excluded] == ["o_same_ref_excl"]
    assert "snapshot_id" not in excluded[0]

    # Excluding offer_b by listing ID still keeps offer_a bound accurately, and excludes offer_b from snapshots.
    res_excl = tool.contextual_handler(
        {"scope": "platform", "exclude_ids": ["o_same_ref_b"]}, ctx
    )
    assert res_excl.details is not None and res_excl.structured is not None
    assert [m["id"] for m in res_excl.details["matches"]] == ["o_same_ref_a"]
    assert res_excl.details["matches"][0]["snapshot_id"] == sid_a
    assert set(res_excl.structured["platform_snapshots_by_id"].keys()) == {sid_a}
    assert all("snapshot_id" not in item for item in res_excl.details["excluded"])


def test_platform_search_rejects_ambiguous_snapshot_binding(tmp_path: Path):
    from threading import Event

    now = datetime(2026, 12, 16, 4, 0, tzinfo=UTC)
    amb_1 = listings.Listing(
        id="o_amb",
        title="歧义房源",
        city="杭州",
        district="滨江区",
        monthly_rent_cny=3800,
        min_lease_months=6,
        address="滨江区一号楼",
        source_kind="external",
        source_name="示例公寓",
        snapshot_date=date(2026, 12, 16),
        external_source=listings.ExternalSource(
            provider="guanyu",
            reference="ref_amb",
            url=HttpUrl("https://example.invalid/listings/amb"),
            queried_at=now,
            rent_from_cny=3800,
            rent_to_cny=3800,
        ),
    )
    amb_2 = amb_1.model_copy(update={"address": "滨江区二号楼"})
    clear_offer = _make_offer("o_clear", "ref_clear", title="清晰房源", rent=3700)

    db_path = tmp_path / "amb.db"
    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(db_path))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(
                city="杭州", max_monthly_rent_cny=4500, lease_months=6
            ),
        )

    reg = ToolRegistry()
    register_search_tools(
        reg,
        db_settings=active_db,
        platform_search=_StaticPlatformSearch([amb_1, amb_2, clear_offer]),
    )
    tool = reg.get("search_listings")
    assert tool is not None and tool.contextual_handler is not None

    res = tool.contextual_handler(
        {"scope": "platform"},
        ToolExecutionContext(
            scope_id="default",
            session_id="sess_amb",
            task_id="t1",
            history_generation=0,
            tool_call_id="c1",
            call_index=0,
            step_number=1,
            cancel_event=Event(),
            report_progress=lambda _s, _d: None,
        ),
    )
    assert res.is_error is False
    assert res.details is not None and res.structured is not None
    amb_items = [m for m in res.details["matches"] if m["id"] == "o_amb"]
    clear_items = [m for m in res.details["matches"] if m["id"] == "o_clear"]
    assert len(clear_items) == 1 and "snapshot_id" in clear_items[0]
    assert len(amb_items) >= 1
    assert all("snapshot_id" not in item for item in amb_items)
    assert set(res.structured["platform_snapshots_by_id"].keys()) == {
        clear_items[0]["snapshot_id"]
    }
    assert "guanyu:ref_amb" not in res.structured["platform_snapshots"]
    assert any("歧义" in w for w in res.details["warnings"])


def test_batch_save_rolls_back_entire_tx_on_non_recoverable_workspace_and_validation_errors(
    tmp_path: Path,
):
    offers = [
        _make_offer("oA", "ref_A", title="房源A", rent=3600),
        _make_offer("oB", "ref_B", title="房源B", rent=3700),
        _make_offer("oC", "ref_C", title="房源C", rent=3800),
    ]

    for case_name, error_kind in (
        ("workspace-error", "workspace_error"),
        ("validation-error", "validation_error"),
    ):
        case_dir = tmp_path / case_name
        case_dir.mkdir()

        def make_saver(kind: str):
            def saver(
                listing: listings.Listing, *, workspace_id: str, transaction=None
            ):
                saved = listings.save_external_listing(
                    listing, workspace_id=workspace_id, transaction=transaction
                )
                if (
                    listing.external_source is not None
                    and listing.external_source.reference == "ref_B"
                ):
                    if kind == "workspace_error":
                        raise workspaces.WorkspaceError(
                            "workspace_locked", "工作区已锁定", 409
                        )
                    try:
                        listings.ListingDetails.model_validate({})
                    except ValidationError:
                        raise
                return saved

            return saver

        def handler(request: ModelRequest, _index: int) -> ScriptedStep:
            tool_blocks = [
                b
                for m in request.messages
                if m.role == "tool"
                for b in m.content
                if isinstance(b, ToolResultBlock)
            ]
            if not tool_blocks:
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="s_0",
                            name="search_listings",
                            arguments={"scope": "platform"},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            if not any(b.name == "save_external_candidate" for b in tool_blocks):
                search_data = json.loads(tool_blocks[-1].content)
                sids = [item["snapshot_id"] for item in search_data["matches"]]
                return ScriptedStep(
                    tool_calls=(
                        ToolCallBlock(
                            id="save_0",
                            name="save_external_candidate",
                            arguments={"snapshot_ids": sids},
                        ),
                    ),
                    stop_reason="tool_use",
                )
            return ScriptedStep(chunks=("已回滚",), stop_reason="stop")

        _, active_db, _, _, _, kernel = _setup_kernel(
            case_dir,
            offers=offers,
            provider=ScriptedModelProvider(handler=handler),
            save_listing=make_saver(error_kind),
        )
        try:
            sess = kernel.create_session("default")
            kernel.submit_message(
                "default",
                sess.id,
                client_request_id=case_name,
                history_generation=0,
                text="保存三套",
            )
            waiting = _wait_kernel(
                kernel, "default", sess.id, lambda v: v.pending_approval is not None
            )
            card = waiting.pending_approval
            assert card is not None
            kernel.decide_approval(
                "default",
                sess.id,
                task_id=card.task_id,
                batch_message_id=card.trigger_message_id or 0,
                history_generation=waiting.history_generation,
                approval_id=card.id,
                client_request_id=f"app_{case_name}",
                decision="approve",
            )
            done = _wait_kernel(
                kernel, "default", sess.id, lambda v: v.active_task is None
            )
            assert done.approval_history[0].status == "failed"
            with use_database_settings(active_db, reject_v1=True):
                assert listings.list_listings(workspace_id="default") == []
        finally:
            kernel.shutdown()


def test_http_explicit_null_selected_snapshot_ids_returns_422_and_omitted_selects_all(
    tmp_path: Path,
):
    with pytest.raises(KernelCommandError) as exc_info:
        listing_writes.validate_listing_decision_options(
            listing_writes.SAVE_EXTERNAL,
            {"snapshot_ids": ["a", "b"]},
            {"snapshot_ids": ["a", "b"]},
            "approve",
            {"selected_snapshot_ids": None},
        )
    assert exc_info.value.status == 422
    assert exc_info.value.code == "invalid_decision"

    app, _ = create_offline_test_app(
        scenario="listing-save",
        delay_ms=0,
        db_path=tmp_path / "null_selected.db",
        chroma_path=tmp_path / "chroma_v2",
    )
    with (
        _run_loopback_server(app) as url,
        httpx.Client(base_url=url, trust_env=False) as client,
    ):
        ws = "/api/workspaces/default"
        sess_id = client.post(f"{ws}/sessions").json()["id"]
        path = f"{ws}/sessions/{sess_id}"
        waiting = _send_and_wait(client, path, "保存全部")
        cid, base = _decision_payload(waiting, client_request_id="null_check")
        decision_url = f"{path}/approvals/{cid}/decision"

        for bad_payload in (
            base | {"selected_snapshot_ids": None},
            base | {"decision": "reject", "selected_snapshot_ids": None},
        ):
            r = client.post(decision_url, json=bad_payload)
            assert r.status_code == 422, (bad_payload, r.text)
            assert r.json()["detail"]["code"] == "invalid_decision"
        assert client.get(path).json()["pending_approval"]["status"] == "pending"

        # Omitted selected_snapshot_ids remains compatible with select-all.
        ok = client.post(decision_url, json=base | {"client_request_id": "omitted_ok"})
        assert ok.status_code == 202
        done = _wait_view(client, path, lambda v: not v["active_task"])
        res = done["approval_history"][0]["result"]
        assert res["outcome"] == "success"
        assert res["narrowed"] is False
        assert [i["status"] for i in res["items"]] == ["saved", "saved", "saved"]
