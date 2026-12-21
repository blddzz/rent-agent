import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import db
from app.agent_core import (
    KERNEL_SESSION_SCHEMA_MIGRATION,
    KERNEL_TABLES,
    SCHEMA_MIGRATIONS_TABLE,
    KernelMigration,
)
from app.rental_agent.config import V2DatabaseSettings, get_v2_database_settings
from app.rental_agent.db_init import (
    V2_RENTAL_SCHEMA_MIGRATION,
    initialize_v2_database,
    reconcile_v2_startup,
)
from app.rental_agent.vectors import (
    V2VectorSettings,
    VectorIsolationError,
    resolve_v2_chroma_path,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_v1_sqlite(
    path: Path, *, wal: bool = False, marker: str = "agent_sessions"
) -> None:
    with closing(sqlite3.connect(path)) as conn:
        if wal:
            conn.execute("PRAGMA journal_mode = WAL")
        if marker == "agent_sessions":
            conn.execute(
                "CREATE TABLE agent_sessions (id TEXT PRIMARY KEY, summary TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO agent_sessions (id, summary) VALUES ('s1', 'kept-v1')"
            )
        elif marker == "workspace_changes":
            conn.execute(
                "CREATE TABLE workspace_changes (sequence_id INTEGER PRIMARY KEY, workspace_id TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO workspace_changes (sequence_id, workspace_id) VALUES (1, 'default')"
            )
        elif marker == "agent_runtime_settings":
            conn.execute(
                "CREATE TABLE agent_runtime_settings (id TEXT PRIMARY KEY, context_tokens INTEGER)"
            )
        elif marker == "schema_migrations":
            conn.execute("CREATE TABLE schema_migrations (name TEXT PRIMARY KEY)")
            conn.execute(
                "INSERT INTO schema_migrations (name) VALUES ('workspaces_and_session_history')"
            )
        conn.commit()


def test_v2_defaults_are_isolated_from_v1(monkeypatch):
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", "../.local/rent_agent.db")
    monkeypatch.setenv("RENT_DB_NAME", "rent_agent")
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", "../.local/chroma")
    db.get_database_settings.cache_clear()
    get_v2_database_settings.cache_clear()

    v1_db = db.get_database_settings()
    v2_db = get_v2_database_settings()
    assert v2_db.sqlite_path != v1_db.sqlite_path
    assert v2_db.name != v1_db.name
    assert v2_db.sqlite_path.endswith("rent_agent_v2.db")
    assert v2_db.name == "rent_agent_v2"
    v2_chroma = resolve_v2_chroma_path(V2VectorSettings(_env_file=None))
    assert v2_chroma.name == "chroma_v2"


@pytest.mark.parametrize("password", [None, ""])
def test_v2_mysql_requires_password(password):
    with pytest.raises(ValidationError, match="RENT_V2_DB_PASSWORD"):
        V2DatabaseSettings(_env_file=None, backend="mysql", password=password)


def test_v2_vector_path_rejects_collision_with_v1(tmp_path, monkeypatch):
    shared = tmp_path / "shared-chroma"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(shared))
    with pytest.raises(VectorIsolationError, match="RENT_V2_CHROMA_PATH"):
        resolve_v2_chroma_path(
            V2VectorSettings(_env_file=None, chroma_path=str(shared))
        )

    default_v1 = (db.BACKEND_DIR / "../.local/chroma").resolve()
    monkeypatch.delenv("RENT_AGENT_CHROMA_PATH", raising=False)
    with pytest.raises(VectorIsolationError, match="RENT_V2_CHROMA_PATH"):
        resolve_v2_chroma_path(
            V2VectorSettings(_env_file=None, chroma_path=str(default_v1))
        )


@pytest.mark.parametrize(
    "marker",
    [
        "agent_sessions",
        "agent_runtime_settings",
        "workspace_changes",
        "schema_migrations",
    ],
)
def test_sqlite_connection_rejects_v1_before_writing_wal(tmp_path, marker):
    v1_path = tmp_path / f"v1-{marker}.db"
    _create_v1_sqlite(v1_path, wal=False, marker=marker)
    wal_path = Path(f"{v1_path}-wal")
    shm_path = Path(f"{v1_path}-shm")
    before_hash = _sha256(v1_path)
    before_size = v1_path.stat().st_size

    with pytest.raises(db.LegacyDatabaseError, match="V1") as err:
        db.SqliteConnection(v1_path, before_write=db.assert_not_v1_sqlite)

    assert str(v1_path.resolve()) in str(err.value)
    assert not wal_path.exists()
    assert not shm_path.exists()
    assert _sha256(v1_path) == before_hash
    assert v1_path.stat().st_size == before_size


def test_connect_checks_sqlite_v1_markers_only_once_before_wal(tmp_path, monkeypatch):
    v2_path = tmp_path / "v2-once.db"
    v2_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_path))
    calls: list[Path] = []
    real_check = db.assert_not_v1_sqlite

    def counting_check(path: Path) -> None:
        calls.append(path)
        real_check(path)

    monkeypatch.setattr(db, "assert_not_v1_sqlite", counting_check)
    with (
        db.use_database_settings(v2_settings.to_database_settings(), reject_v1=True),
        db.connect() as conn,
    ):
        assert conn is not None
    assert calls == [v2_path.resolve()]

    # Existing V1 file must also be checked once and rejected before WAL creation.
    v1_path = tmp_path / "v1-once.db"
    _create_v1_sqlite(v1_path, wal=False, marker="agent_runtime_settings")
    v1_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(v1_path))
    calls.clear()
    with (
        db.use_database_settings(v1_settings.to_database_settings(), reject_v1=True),
        pytest.raises(db.LegacyDatabaseError, match="agent_runtime_settings") as err,
    ):
        db.connect()
    assert calls == [v1_path.resolve()]
    assert str(v1_path.resolve()) in str(err.value)
    assert not Path(f"{v1_path}-wal").exists()


def test_v2_init_and_reconcile_reject_v1_wal_and_non_wal_without_mutation(tmp_path):
    non_wal = tmp_path / "v1-rollback.db"
    _create_v1_sqlite(non_wal, wal=False, marker="agent_sessions")
    before_hash = _sha256(non_wal)
    settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(non_wal))

    with pytest.raises(db.LegacyDatabaseError) as init_err:
        initialize_v2_database(settings)
    assert init_err.value.code == "legacy_v1_database_detected"
    assert "agent_sessions" in init_err.value.markers
    assert "RENT_V2_DB_SQLITE_PATH" in str(init_err.value)
    assert str(non_wal.resolve()) in str(init_err.value)
    assert not Path(f"{non_wal}-wal").exists()
    assert not Path(f"{non_wal}-shm").exists()
    assert _sha256(non_wal) == before_hash

    with pytest.raises(db.LegacyDatabaseError) as reconcile_err:
        reconcile_v2_startup(settings)
    assert "agent_sessions" in reconcile_err.value.markers
    assert not Path(f"{non_wal}-wal").exists()
    assert _sha256(non_wal) == before_hash

    # Existing WAL-mode V1 DB with uncheckpointed data must also be detected read-only.
    wal_db = tmp_path / "v1-wal.db"
    _create_v1_sqlite(wal_db, wal=True, marker="agent_sessions")
    wal_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(wal_db))
    with pytest.raises(db.LegacyDatabaseError, match="agent_sessions"):
        initialize_v2_database(wal_settings)
    with closing(sqlite3.connect(wal_db)) as conn:
        assert conn.execute(
            "SELECT summary FROM agent_sessions WHERE id = 's1'"
        ).fetchone() == ("kept-v1",)


def test_v2_init_records_migration_version_has_no_v1_tables_and_is_idempotent(tmp_path):
    v2_path = tmp_path / "v2.db"
    settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_path))

    # auto_init=False reconcile on nonexistent file must not create it.
    assert reconcile_v2_startup(settings) == []
    assert not v2_path.exists()

    initialize_v2_database(settings)
    with (
        db.use_database_settings(settings.to_database_settings(), reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        cursor.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")
        tables = {row["name"] for row in cursor.fetchall()}
        assert SCHEMA_MIGRATIONS_TABLE == "schema_migrations"
        assert SCHEMA_MIGRATIONS_TABLE in tables
        assert "v2_schema_migrations" not in tables
        assert tables.isdisjoint(db.V1_MARKER_TABLES)
        assert {
            "workspaces",
            "listings",
            "listing_external_sources",
            "listing_field_confirmations",
            "viewing_schedule_guard",
            "viewing_listing_availability",
            "viewing_appointments",
            "viewing_drafts",
            "workspace_memories",
            "workspace_documents",
            "workspace_document_chunks",
            "workspace_skills",
            *KERNEL_TABLES,
        } <= tables
        cursor.execute(
            "INSERT INTO workspaces (id, name, preferences_text) VALUES ('ws2', '保留工作区', '')"
        )
        cursor.execute("DELETE FROM workspaces WHERE id = 'default'")
        conn.commit()

    # Re-initializing / restarting must preserve modifications and not resurrect deleted default.
    initialize_v2_database(settings)
    migrations = reconcile_v2_startup(settings)
    assert isinstance(V2_RENTAL_SCHEMA_MIGRATION, KernelMigration)
    assert [(row["version"], row["name"]) for row in migrations] == [
        (V2_RENTAL_SCHEMA_MIGRATION.version, V2_RENTAL_SCHEMA_MIGRATION.name),
        (
            KERNEL_SESSION_SCHEMA_MIGRATION.version,
            KERNEL_SESSION_SCHEMA_MIGRATION.name,
        ),
        (3, "candidate_write_order"),
        (4, "candidate_source_verification"),
        (5, "session_rewind_receipt"),
        (6, "compaction_usage_ledger"),
    ]
    with (
        db.use_database_settings(settings.to_database_settings(), reject_v1=True),
        db.connect() as conn,
        conn.cursor() as cursor,
    ):
        cursor.execute("SELECT id, name FROM workspaces ORDER BY id")
        assert cursor.fetchall() == [{"id": "ws2", "name": "保留工作区"}]


def test_use_database_settings_isolates_v1_and_v2_and_restores(tmp_path, monkeypatch):
    v1_path = tmp_path / "v1.db"
    v2_path = tmp_path / "v2.db"
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(v1_path))
    db.get_database_settings.cache_clear()

    v2_settings = V2DatabaseSettings(_env_file=None, sqlite_path=str(v2_path))
    with (
        db.use_database_settings(v2_settings.to_database_settings(), reject_v1=True),
        db.connect() as conn,
    ):
        assert (
            Path(conn.execute("SELECT DATABASE() AS d").fetchone()["d"])
            == v2_path.resolve()
        )

    with db.connect() as conn:
        assert (
            Path(conn.execute("SELECT DATABASE() AS d").fetchone()["d"])
            == v1_path.resolve()
        )
