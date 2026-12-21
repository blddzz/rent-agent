from datetime import UTC, datetime
from pathlib import Path

import pytest

from app import db
from app.rental import documents, listings, memories, skills, viewings, workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database


@pytest.fixture
def v2_settings(tmp_path):
    settings = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "v2-workspaces.db")
    )
    initialize_v2_database(settings)
    with db.use_database_settings(settings.to_database_settings(), reject_v1=True):
        yield settings


def _seed_full_workspace(workspace_id: str) -> str:
    listing = listings.import_listing(
        listings.ListingInput(
            title="滨江一居",
            city="杭州",
            monthly_rent_cny=3200,
            min_lease_months=6,
        ),
        workspace_id=workspace_id,
    )
    listings.confirm_listing_fields(
        listing.id, listings.ListingCorrection(monthly_rent_cny=3100)
    )
    with db.connect() as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO listing_external_sources (listing_id, metadata_json) VALUES (%s, %s)",
            (listing.id, '{"provider":"demo"}'),
        )
        conn.commit()
    viewings.record_availability(
        listing.id,
        viewings.ListingAvailabilityInput(status="available", source_note="确认在租"),
    )
    draft = viewings.create_draft(
        viewings.CreateDraft(
            operation="create",
            listing_id=listing.id,
            slot=viewings.ViewingSlot(
                starts_at=datetime(2030, 6, 5, 1, 0, tzinfo=UTC),
                ends_at=datetime(2030, 6, 5, 1, 30, tzinfo=UTC),
            ),
        )
    )
    viewings.confirm_draft(draft.id)
    documents.save_document(
        workspace_id,
        "租赁合同",
        "contract.txt",
        "contract",
        "text/plain",
        10,
        [("正文", "合同内容")],
    )
    memories.create_memory(
        workspace_id,
        memories.WorkspaceMemoryCreate(category="dealbreaker", content="不要顶楼"),
    )
    skills.create_skill(
        workspace_id,
        skills.WorkspaceSkillCreate(name="自检", summary="说明", instructions="步骤"),
    )
    return listing.id


def _counts(workspace_id: str, listing_id: str) -> dict[str, int]:
    with db.connect() as conn, conn.cursor() as cursor:
        queries = {
            "workspaces": (
                "SELECT COUNT(*) AS n FROM workspaces WHERE id = %s",
                workspace_id,
            ),
            "listings": (
                "SELECT COUNT(*) AS n FROM listings WHERE workspace_id = %s",
                workspace_id,
            ),
            "external_sources": (
                "SELECT COUNT(*) AS n FROM listing_external_sources WHERE listing_id = %s",
                listing_id,
            ),
            "confirmations": (
                "SELECT COUNT(*) AS n FROM listing_field_confirmations WHERE listing_id = %s",
                listing_id,
            ),
            "availability": (
                "SELECT COUNT(*) AS n FROM viewing_listing_availability WHERE listing_id = %s",
                listing_id,
            ),
            "appointments": (
                "SELECT COUNT(*) AS n FROM viewing_appointments WHERE listing_id = %s",
                listing_id,
            ),
            "drafts": (
                "SELECT COUNT(*) AS n FROM viewing_drafts WHERE listing_id = %s",
                listing_id,
            ),
            "documents": (
                "SELECT COUNT(*) AS n FROM workspace_documents WHERE workspace_id = %s",
                workspace_id,
            ),
            "chunks": (
                "SELECT COUNT(*) AS n FROM workspace_document_chunks WHERE workspace_id = %s",
                workspace_id,
            ),
            "memories": (
                "SELECT COUNT(*) AS n FROM workspace_memories WHERE workspace_id = %s",
                workspace_id,
            ),
            "skills": (
                "SELECT COUNT(*) AS n FROM workspace_skills WHERE workspace_id = %s",
                workspace_id,
            ),
        }
        result = {}
        for name, (sql, key) in queries.items():
            cursor.execute(sql, (key,))
            result[name] = cursor.fetchone()["n"]
        return result


def test_workspace_crud_and_stats_work_without_legacy_agent_tables(v2_settings):
    [default] = workspaces.list_workspaces()
    assert (
        default.id,
        default.session_count,
        default.pending_count,
        default.listing_count,
    ) == (
        "default",
        0,
        0,
        0,
    )
    created = workspaces.create_workspace(
        workspaces.WorkspaceCreate(
            name="滨江找房", city="杭州", max_monthly_rent_cny=4000
        )
    )
    listings.import_listing(
        listings.ListingInput(title="西兴一居", city="杭州", monthly_rent_cny=3200),
        workspace_id=created.id,
    )
    # Manual non-name update must succeed with no workspace_changes table.
    updated = workspaces.update_workspace(
        created.id,
        workspaces.WorkspaceUpdate(
            city="上海",
            max_monthly_rent_cny=5000,
            preferences_text="近地铁",
        ),
    )
    assert (updated.city, updated.max_monthly_rent_cny, updated.listing_count) == (
        "上海",
        5000,
        1,
    )
    assert (updated.session_count, updated.pending_count) == (0, 0)

    # Pluggable session stats loader overlays session_count and pending_count.
    enriched = workspaces.list_workspaces(
        session_stats=lambda _cursor, ids: {
            ws_id: (3, 1) if ws_id == created.id else (0, 0) for ws_id in ids
        }
    )
    by_id = {item.id: item for item in enriched}
    assert (by_id[created.id].session_count, by_id[created.id].pending_count) == (3, 1)
    assert (by_id["default"].session_count, by_id["default"].pending_count) == (0, 0)


def test_workspace_cascade_delete_rollback_on_hook_and_trigger_failures(v2_settings):
    created = workspaces.create_workspace(
        workspaces.WorkspaceCreate(name="待删工作区", city="杭州")
    )
    listing_id = _seed_full_workspace(created.id)
    before = _counts(created.id, listing_id)
    assert all(count >= 1 for count in before.values())

    with db.connect() as conn, conn.cursor() as cursor:
        cursor.execute("CREATE TABLE v2_delete_probe (workspace_id TEXT PRIMARY KEY)")
        cursor.execute(
            "INSERT INTO v2_delete_probe (workspace_id) VALUES (%s)", (created.id,)
        )
        conn.commit()

    def failing_hook(cursor, workspace_id):
        cursor.execute(
            "DELETE FROM v2_delete_probe WHERE workspace_id = %s", (workspace_id,)
        )
        raise RuntimeError("injected hook failure")

    with pytest.raises(RuntimeError, match="injected hook failure"):
        workspaces.delete_workspace(created.id, before_workspace_delete=failing_hook)

    assert _counts(created.id, listing_id) == before
    with db.connect() as conn, conn.cursor() as cursor:
        cursor.execute("SELECT COUNT(*) AS n FROM v2_delete_probe")
        assert cursor.fetchone()["n"] == 1

    # Inject a failure right before DELETE FROM workspaces (after rental deletes already executed).
    with db.connect() as conn, conn.cursor() as cursor:
        conn.execute(
            """
            CREATE TRIGGER fail_workspace_delete
            BEFORE DELETE ON workspaces
            BEGIN
                SELECT RAISE(ABORT, 'injected trigger failure');
            END
            """
        )
        conn.commit()

    with pytest.raises(Exception, match="injected trigger failure"):
        workspaces.delete_workspace(created.id)

    assert _counts(created.id, listing_id) == before

    # Removing the injected trigger allows clean transactional cascade delete and last-workspace protection.
    with db.connect() as conn:
        conn.execute("DROP TRIGGER fail_workspace_delete")
        conn.commit()

    cleaned = []
    workspaces.delete_workspace(created.id, on_workspace_deleted=cleaned.append)
    assert cleaned == [created.id]
    assert all(count == 0 for count in _counts(created.id, listing_id).values())

    with pytest.raises(workspaces.WorkspaceError) as err:
        workspaces.delete_workspace("default")
    assert (err.value.code, err.value.status) == ("last_workspace_protected", 409)
    assert [w.id for w in workspaces.list_workspaces()] == ["default"]


def test_v2_delete_workspace_never_falls_back_to_v1_global_cleanup(
    v2_settings, tmp_path, monkeypatch
):
    from app.integrations import vector_store
    from app.rental_agent import vectors as v2_vectors
    from app.rental_agent import workspaces as v2_workspaces

    v1_chroma = tmp_path / "chroma_v1"
    v2_chroma = tmp_path / "chroma_v2"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(v1_chroma))
    monkeypatch.setenv("RENT_V2_CHROMA_PATH", str(v2_chroma))
    v2_vectors.get_v2_vector_settings.cache_clear()

    created = v2_workspaces.create_workspace(
        workspaces.WorkspaceCreate(name="隔离删除区", city="杭州")
    )
    # Seed same workspace ID collection in both V1 and V2 chroma dirs.
    target_collection = f"ws-docs-local-char2048-v2-{created.id}"
    with vector_store.index_client(str(v1_chroma)) as client:
        vector_store.open_vector_collection(client, target_collection, 2)
    with vector_store.index_client(str(v2_chroma)) as client:
        vector_store.open_vector_collection(client, target_collection, 2)

    # Simulate V1 registering its global cleanup hook on app.rental.workspaces.
    v1_cleanup_calls: list[str] = []
    previous_cleanup = workspaces._workspace_cleanup
    workspaces.register_workspace_cleanup(v1_cleanup_calls.append)
    try:
        # Calling V2 delete_workspace without chroma_path must NOT trigger V1 global cleanup.
        v2_workspaces.delete_workspace(created.id)
    finally:
        workspaces._workspace_cleanup = previous_cleanup

    assert v1_cleanup_calls == []
    with vector_store.index_client(str(v1_chroma)) as client:
        assert {c.name for c in client.list_collections()} == {target_collection}
    with vector_store.index_client(str(v2_chroma)) as client:
        assert target_collection not in {c.name for c in client.list_collections()}


def test_v2_delete_workspace_rejects_direct_and_cwd_relative_v1_chroma_path(
    v2_settings, tmp_path, monkeypatch
):
    from app.rental_agent import vectors as v2_vectors
    from app.rental_agent import workspaces as v2_workspaces

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", "shared-rel-v1")
    v1_actual = (tmp_path / "shared-rel-v1").resolve()

    created = v2_workspaces.create_workspace(
        workspaces.WorkspaceCreate(name="路径校验区", city="杭州")
    )

    # Direct Path pointing to cwd-relative V1 chroma dir must fail before deleting DB row.
    with pytest.raises(v2_vectors.VectorIsolationError, match="RENT_V2_CHROMA_PATH"):
        v2_workspaces.delete_workspace(created.id, chroma_path=v1_actual)

    # Direct relative Path matching cwd-relative V1 chroma dir must also fail.
    with pytest.raises(v2_vectors.VectorIsolationError, match="RENT_V2_CHROMA_PATH"):
        v2_workspaces.delete_workspace(created.id, chroma_path=Path("shared-rel-v1"))

    # Direct construction of V2WorkspaceDocumentIndexPort must enforce the same check.
    with pytest.raises(v2_vectors.VectorIsolationError, match="RENT_V2_CHROMA_PATH"):
        v2_vectors.V2WorkspaceDocumentIndexPort(v1_actual)

    # DB row must remain intact because validation ran before delete.
    assert created.id in {w.id for w in v2_workspaces.list_workspaces()}

    # Explicit callback injection still works for tests without touching chroma.
    injected_calls: list[str] = []
    v2_workspaces.delete_workspace(
        created.id, on_workspace_deleted=injected_calls.append
    )
    assert injected_calls == [created.id]
    assert created.id not in {w.id for w in v2_workspaces.list_workspaces()}
