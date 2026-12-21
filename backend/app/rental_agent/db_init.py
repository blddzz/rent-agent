from contextlib import nullcontext

from app.agent_core import KernelMigration
from app.agent_core.storage import (
    initialize_kernel_compaction_usage_migration,
    initialize_kernel_rewind_receipt_migration,
    initialize_kernel_session_schema,
    initialize_migrations_table,
    list_applied_migrations,
    reconcile_kernel_startup,
    record_migration,
)
from app.db import (
    SqliteConnection,
    TransactionCursor,
    connect,
    use_database_settings,
)
from app.rental.documents import initialize_documents
from app.rental.memories import initialize_memories
from app.rental.skills import initialize_skills
from app.rental.viewing_schema import initialize_schedule_guard, initialize_viewings
from app.rental.workspaces import initialize_workspaces, seed_default_workspace
from app.rental_agent.candidate_order import initialize_candidate_order
from app.rental_agent.config import V2DatabaseSettings, get_v2_database_settings

V2_RENTAL_SCHEMA_MIGRATION = KernelMigration(version=1, name="v2_rental_base_schema")
CANDIDATE_ORDER_MIGRATION = KernelMigration(version=3, name="candidate_write_order")
CANDIDATE_FACTS_MIGRATION = KernelMigration(
    version=4, name="candidate_source_verification"
)


def _initialize_listings_tables(cursor: TransactionCursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS listings (
            id VARCHAR(32) PRIMARY KEY,
            title VARCHAR(120) NOT NULL,
            city VARCHAR(40) NOT NULL,
            district VARCHAR(40) NULL,
            layout VARCHAR(40) NULL,
            area_sqm SMALLINT UNSIGNED NULL,
            monthly_rent_cny INT UNSIGNED NOT NULL,
            min_lease_months SMALLINT UNSIGNED NULL,
            address VARCHAR(200) NULL,
            monthly_management_fee_cny INT UNSIGNED NULL,
            agency_fee_cny INT UNSIGNED NULL,
            deposit_cny INT UNSIGNED NULL,
            source_kind VARCHAR(24) NOT NULL,
            source_name VARCHAR(120) NOT NULL,
            source_note VARCHAR(500) NULL,
            snapshot_date DATE NOT NULL,
            workspace_id VARCHAR(32) NOT NULL DEFAULT 'default',
            INDEX listings_workspace (workspace_id, source_kind, snapshot_date, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_external_sources (
            listing_id VARCHAR(32) PRIMARY KEY,
            metadata_json JSON NOT NULL,
            FOREIGN KEY (listing_id) REFERENCES listings(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS listing_field_confirmations (
            listing_id VARCHAR(32) NOT NULL,
            field_name VARCHAR(40) NOT NULL,
            value_json JSON NOT NULL,
            confirmed_at DATETIME(6) NOT NULL,
            PRIMARY KEY (listing_id, field_name),
            FOREIGN KEY (listing_id) REFERENCES listings(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )


def _initialize_v2_schema(cursor: TransactionCursor) -> None:
    initialize_migrations_table(cursor)
    applied = {row["version"] for row in list_applied_migrations(cursor)}
    if V2_RENTAL_SCHEMA_MIGRATION.version not in applied:
        _initialize_listings_tables(cursor)
        initialize_workspaces(cursor)
        initialize_viewings(cursor)
        initialize_memories(cursor)
        initialize_documents(cursor)
        initialize_skills(cursor)
        seed_default_workspace(cursor)
        initialize_schedule_guard(cursor)
        record_migration(cursor, V2_RENTAL_SCHEMA_MIGRATION)
    initialize_kernel_session_schema(cursor)
    if CANDIDATE_ORDER_MIGRATION.version not in applied:
        initialize_candidate_order(cursor)
        record_migration(cursor, CANDIDATE_ORDER_MIGRATION)
    if CANDIDATE_FACTS_MIGRATION.version not in applied:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS candidate_verifications (
                listing_id VARCHAR(32) PRIMARY KEY,
                request_id VARCHAR(32) NOT NULL,
                status VARCHAR(24) NOT NULL,
                checked_at DATETIME(6) NULL,
                FOREIGN KEY (listing_id) REFERENCES listings(id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        record_migration(cursor, CANDIDATE_FACTS_MIGRATION)
    initialize_kernel_rewind_receipt_migration(cursor)
    initialize_kernel_compaction_usage_migration(cursor)


def initialize_v2_database(settings: V2DatabaseSettings | None = None) -> None:
    v2_settings = get_v2_database_settings() if settings is None else settings
    db_settings = v2_settings.to_database_settings()
    with (
        use_database_settings(db_settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        cursor.execute(
            "SELECT GET_LOCK(CONCAT('rent_agent_v2.init.', SHA1(DATABASE())), 4) AS acquired"
        )
        if cursor.fetchone()["acquired"] != 1:
            raise RuntimeError("无法取得 V2 数据库初始化锁，请稍后重试。")
        cursor.execute("SET time_zone = '+00:00'")
        transaction = (
            connection.schema_transaction()
            if isinstance(connection, SqliteConnection)
            else nullcontext()
        )
        with transaction:
            _initialize_v2_schema(cursor)
        connection.commit()


def reconcile_v2_startup(settings: V2DatabaseSettings | None = None) -> list[dict]:
    v2_settings = get_v2_database_settings() if settings is None else settings
    return reconcile_kernel_startup(v2_settings.to_database_settings())
