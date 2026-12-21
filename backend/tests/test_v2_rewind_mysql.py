"""Opt-in rewind transaction checks on the isolated temporary MySQL server."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from app.agent_core.storage import (
    initialize_kernel_database,
    initialize_kernel_session_schema,
    reconcile_kernel_startup,
)
from app.db import connect, use_database_settings
from app.rental_agent.db_init import initialize_v2_database
from app.rental_agent.vectors import V2VectorSettings
from app.v2_main import create_v2_app
from tests.support.offline_v2 import make_local_embedding_client
from tests.support.v2_test_app import (
    OfflineParallelPlatformSearch,
    build_scenario_provider,
)
from tests.test_v2_mysql import _mysql_settings
from tests.test_v2_rewind_migrations import _rewind_and_retry

pytestmark = pytest.mark.skipif(
    not (os.getenv("V2_TEST_MYSQL_PORT") and os.getenv("V2_TEST_MYSQL_PASSWORD")),
    reason="Use scripts/verify_v2_mysql.ps1 for the isolated MySQL server.",
)


def test_kernel_rewind_migration_on_mysql():
    settings = _mysql_settings(
        os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test")
    ).to_database_settings()
    # The isolated server starts with an empty V2 database. Build its old kernel
    # schema first to exercise the version 2 to 5 upgrade on MySQL.
    fresh = not reconcile_kernel_startup(settings)
    if fresh:
        with (
            use_database_settings(settings, reject_v1=True),
            connect() as connection,
            connection.cursor() as cursor,
        ):
            initialize_kernel_session_schema(cursor)
            connection.commit()
        assert [m["version"] for m in reconcile_kernel_startup(settings)] == [2]
    initialize_kernel_database(settings)
    initialize_kernel_database(settings)
    if fresh:
        assert [m["version"] for m in reconcile_kernel_startup(settings)] == [2, 5, 6]
        with (
            use_database_settings(settings, reject_v1=True),
            connect() as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute("SHOW TABLES")
            tables = {str(next(iter(row.values()))) for row in cursor.fetchall()}
            assert "workspaces" not in tables and "listings" not in tables
    _rewind_and_retry(settings)


def test_rewind_rechecks_manual_schedule_and_deduplicates_on_mysql(tmp_path):
    runners = []
    platform = OfflineParallelPlatformSearch(delay_seconds=0)
    settings = _mysql_settings(os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"))
    initialize_v2_database(settings)
    app = create_v2_app(
        db_settings=settings,
        vector_settings=V2VectorSettings(
            _env_file=None, chroma_path=str(tmp_path / "vectors")
        ),
        model_provider=build_scenario_provider("approvals", delay_seconds=0),
        platform_search=platform,
        embedding_client=make_local_embedding_client(),
        allow_online_embeddings=False,
        dispatcher=runners.append,
    )
    with TestClient(app) as client:
        ws = client.post(
            "/api/workspaces",
            json={"name": "回退事务验收", "city": "杭州", "max_monthly_rent_cny": 4500},
        ).json()
        base = f"/api/workspaces/{ws['id']}"
        session = client.post(base + "/sessions").json()
        path = base + f"/sessions/{session['id']}"
        sent = client.post(
            path + "/messages",
            json={
                "text": "预算改为4000再搜索",
                "history_generation": 0,
                "client_request_id": "start",
            },
        )
        assert sent.status_code == 202, sent.text
        target = sent.json()["user_message"]["id"]
        runners.pop()()
        card = client.get(path).json()["pending_approval"]
        approved = client.post(
            path + f"/approvals/{card['id']}/decision",
            json={
                "task_id": card["task_id"],
                "batch_message_id": card["trigger_message_id"],
                "history_generation": 0,
                "client_request_id": "approve",
                "decision": "approve",
            },
        )
        assert approved.status_code == 202, approved.text
        runners.pop()()

        def preview():
            return client.post(
                path + "/rewind/preview",
                json={"message_id": target, "history_generation": 0},
            )

        initial = preview().json()
        assert len(initial["effects"]) == 1
        listing = client.post(
            base + "/candidates",
            json={"title": "回退测试候选", "city": "杭州", "monthly_rent_cny": 3800},
        ).json()
        draft = client.post(
            "/api/viewings/drafts",
            params={"workspace_id": ws["id"]},
            json={
                "operation": "create",
                "listing_id": listing["id"],
                "slot": {
                    "starts_at": "2035-06-03T09:00:00+08:00",
                    "ends_at": "2035-06-03T10:00:00+08:00",
                    "travel_buffer_minutes": 30,
                },
            },
        )
        assert draft.status_code == 201, draft.text
        assert (
            client.post(
                f"/api/viewings/drafts/{draft.json()['id']}/confirm",
                params={"workspace_id": ws["id"]},
            ).status_code
            == 200
        )

        def confirm(p):
            return client.post(
                path + "/rewind",
                json={
                    "message_id": target,
                    "history_generation": 0,
                    "preview_token": p["preview_token"],
                    "client_request_id": "confirm",
                },
            )

        assert confirm(initial).status_code == 409
        refreshed = preview().json()
        barrier = Barrier(2)

        def race(_):
            barrier.wait(timeout=5)
            return confirm(refreshed)

        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(race, range(2)))
        assert [r.status_code for r in responses] == [200, 200], [
            r.text for r in responses
        ]
        assert sorted(r.json()["deduplicated"] for r in responses) == [False, True]
        view = client.get(path).json()
        assert view["history_generation"] == 1 and not view["messages"]
        assert view["approval_history"][0]["status"] == "completed"
        assert (
            next(
                w for w in client.get("/api/workspaces").json() if w["id"] == ws["id"]
            )["max_monthly_rent_cny"]
            == 4000
        )
        assert (
            len(
                client.get("/api/viewings", params={"workspace_id": ws["id"]}).json()[
                    "appointments"
                ]
            )
            == 1
        )
