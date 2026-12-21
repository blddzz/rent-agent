"""The rewind receipt belongs to the kernel, including on older databases."""

import sqlite3
from contextlib import closing

import pytest

from app.agent_core import AgentKernel
from app.agent_core.rewind import RewindCommand
from app.agent_core.storage import (
    initialize_kernel_database,
    initialize_kernel_session_schema,
)
from app.db import DatabaseSettings, connect, use_database_settings
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep


def _settings(path):
    return DatabaseSettings(_env_file=None, backend="sqlite", sqlite_path=str(path))


def _v2_settings(path):
    return V2DatabaseSettings(_env_file=None, sqlite_path=str(path))


def _rewind_and_retry(settings):
    def kernel():
        return AgentKernel(
            db_settings=settings,
            model_provider=ScriptedModelProvider(
                steps=[ScriptedStep(chunks=("回复",))]
            ),
            dispatcher=lambda run: run(),
        )

    first = kernel()
    try:
        session = first.create_session("scope")
        sent = first.submit_message(
            "scope",
            session.id,
            client_request_id="first",
            history_generation=0,
            text="找房",
        )
        preview = first.preview_rewind("scope", session.id, sent.user_message.id, 0)
        command = RewindCommand(
            message_id=preview.message_id,
            history_generation=0,
            preview_token=preview.preview_token,
            client_request_id="rewind",
        )
        receipt = first.rewind_session("scope", session.id, command)
        assert receipt.history_generation == 1
        assert not receipt.deduplicated
    finally:
        first.shutdown()

    initialize_kernel_database(settings)
    restarted = kernel()
    try:
        restarted.submit_message(
            "scope",
            session.id,
            client_request_id="second",
            history_generation=1,
            text="再找房",
        )
        assert restarted.rewind_session("scope", session.id, command).deduplicated
        view = restarted.get_session_view("scope", session.id)
        assert view.history_generation == 1
        assert any(message.id > sent.user_message.id for message in view.messages)
    finally:
        restarted.shutdown()


def test_new_kernel_database_rewinds_after_restart_without_rental_tables(tmp_path):
    path = tmp_path / "kernel.db"
    settings = _settings(path)
    initialize_kernel_database(settings)
    _rewind_and_retry(settings)
    with closing(sqlite3.connect(path)) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        }
        assert "workspaces" not in tables
        assert "listings" not in tables
        assert conn.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [(2,), (5,), (6,)]


@pytest.mark.parametrize(
    ("legacy_version", "column_present"), [(2, False), (4, False), (4, True), (5, True)]
)
def test_existing_databases_upgrade_and_reinitialize(
    tmp_path, legacy_version, column_present
):
    path = tmp_path / "legacy.db"
    if legacy_version == 2:
        initialize_kernel_database(_settings(path))
    else:
        initialize_v2_database(_v2_settings(path))

    # Recreate the schema as it was before the receipt migration, or leave v5 intact.
    with closing(sqlite3.connect(path)) as conn:
        if legacy_version < 5:
            conn.execute("DELETE FROM schema_migrations WHERE version=5")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            if not column_present and "rewind_receipt_json" in columns:
                conn.execute("ALTER TABLE sessions DROP COLUMN rewind_receipt_json")
        conn.commit()

    if legacy_version == 2:
        initialize_kernel_database(_settings(path))
    else:
        initialize_v2_database(_v2_settings(path))
        initialize_v2_database(_v2_settings(path))
    _rewind_and_retry(_settings(path))
    with closing(sqlite3.connect(path)) as conn:
        versions = conn.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall()
        assert versions == (
            [(2,), (5,), (6,)]
            if legacy_version == 2
            else [(1,), (2,), (3,), (4,), (5,), (6,)]
        )


@pytest.mark.parametrize("existing_kernel", [False, True])
def test_rental_initialization_keeps_migration_order(tmp_path, existing_kernel):
    path = tmp_path / "rental.db"
    if existing_kernel:
        with (
            use_database_settings(_settings(path), reject_v1=True),
            connect() as connection,
            connection.cursor() as cursor,
        ):
            initialize_kernel_session_schema(cursor)
            connection.commit()
    initialize_v2_database(_v2_settings(path))
    initialize_v2_database(_v2_settings(path))
    with closing(sqlite3.connect(path)) as conn:
        versions = [
            row[0]
            for row in conn.execute(
                "SELECT version FROM schema_migrations ORDER BY rowid"
            )
        ]
        assert versions == (
            [2, 1, 3, 4, 5, 6] if existing_kernel else [1, 2, 3, 4, 5, 6]
        )
