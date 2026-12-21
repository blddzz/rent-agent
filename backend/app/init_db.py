from contextlib import nullcontext
from datetime import date
from uuid import NAMESPACE_URL, uuid5

from app.agent.approvals import (
    initialize_approvals,
    upgrade_approval_outcomes,
    upgrade_approval_verification,
)
from app.agent.store import initialize_agent
from app.agent.workspace_compat import (
    V1_WORKSPACE_MIGRATION,
    upgrade_v1_workspace_schema,
)
from app.db import SqliteConnection, TransactionCursor, connect, get_database_settings
from app.rental.documents import initialize_documents
from app.rental.memories import initialize_memories
from app.rental.skills import initialize_skills
from app.rental.viewing_schema import (
    initialize_schedule_guard,
    initialize_viewings,
    upgrade_viewing_drafts,
)
from app.rental.workspaces import (
    DEFAULT_WORKSPACE,
    initialize_workspaces,
    seed_default_workspace,
)

DEMO_LISTINGS = (
    ("demo-001", "朝阳望京一居", "北京", "朝阳区", "1 室 1 厅", 42, 4900, 12),
    ("demo-002", "海淀西二旗开间", "北京", "海淀区", "开间", 29, 3600, None),
    ("demo-003", "闵行莘庄两居", "上海", "闵行区", "2 室 1 厅", 58, 5400, 12),
    ("demo-004", "浦东张江一居", "上海", "浦东新区", "1 室 1 厅", 45, 4800, 6),
    ("demo-005", "滨江西兴一居", "杭州", "滨江区", "1 室 1 厅", 38, 3300, 3),
    ("demo-006", "余杭仓前两居", "杭州", "余杭区", "2 室 1 厅", 61, 3900, 12),
)
DEMO_SOURCE = ("demo", "项目内置合成样本", date(2026, 12, 1))
LISTING_TERMS_MIGRATION = "listing_terms_and_manual_import"
LISTING_COMPARISON_MIGRATION = "listing_comparison_fields"
DEMO_COMPARISON = {
    "demo-005": ("西兴地铁站", 120, 0, 3300),
    "demo-006": ("仓前街道", None, 800, 3900),
}


def upgrade_listing_terms(cursor: TransactionCursor) -> None:
    cursor.execute(
        """
        SELECT COLUMN_NAME AS name, IS_NULLABLE AS nullable
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'listings'
        """
    )
    columns = {row["name"]: row["nullable"] == "YES" for row in cursor.fetchall()}
    clauses = []
    if "min_lease_months" not in columns:
        clauses.append("ADD COLUMN min_lease_months SMALLINT UNSIGNED NULL")
    if "source_note" not in columns:
        clauses.append("ADD COLUMN source_note VARCHAR(500) NULL")
    if not columns["district"]:
        clauses.append("MODIFY COLUMN district VARCHAR(40) NULL")
    if not columns["layout"]:
        clauses.append("MODIFY COLUMN layout VARCHAR(40) NULL")
    if not columns["area_sqm"]:
        clauses.append("MODIFY COLUMN area_sqm SMALLINT UNSIGNED NULL")
    if clauses:
        cursor.execute("ALTER TABLE listings " + ", ".join(clauses))

    cursor.executemany(
        """
        UPDATE listings SET min_lease_months = %s
        WHERE id = %s AND source_kind = 'demo' AND min_lease_months IS NULL
        """,
        [
            (months, listing_id)
            for listing_id, *_, months in DEMO_LISTINGS
            if months is not None
        ],
    )
    cursor.execute(
        "INSERT INTO schema_migrations (name) VALUES (%s)", (LISTING_TERMS_MIGRATION,)
    )


def upgrade_listing_comparison(cursor: TransactionCursor) -> None:
    cursor.execute("SHOW COLUMNS FROM listings")
    columns = {row["Field"] for row in cursor.fetchall()}
    column_definitions = {
        "address": "VARCHAR(200) NULL",
        "monthly_management_fee_cny": "INT UNSIGNED NULL",
        "agency_fee_cny": "INT UNSIGNED NULL",
        "deposit_cny": "INT UNSIGNED NULL",
    }
    clauses = [
        f"ADD COLUMN {name} {definition}"
        for name, definition in column_definitions.items()
        if name not in columns
    ]
    if clauses:
        cursor.execute("ALTER TABLE listings " + ", ".join(clauses))

    cursor.executemany(
        """
        UPDATE listings SET address = COALESCE(address, %s),
            monthly_management_fee_cny = COALESCE(monthly_management_fee_cny, %s),
            agency_fee_cny = COALESCE(agency_fee_cny, %s), deposit_cny = COALESCE(deposit_cny, %s)
        WHERE id = %s AND source_kind = 'demo'
        """,
        [(*details, listing_id) for listing_id, details in DEMO_COMPARISON.items()],
    )
    cursor.execute(
        "INSERT INTO schema_migrations (name) VALUES (%s)",
        (LISTING_COMPARISON_MIGRATION,),
    )


def initialize_database(*, seed_demo: bool | None = None) -> None:
    should_seed_demo = (
        get_database_settings().seed_demo if seed_demo is None else seed_demo
    )
    with connect() as connection, connection.cursor() as cursor:
        # Keep concurrent initializers from interleaving schema changes. Closing releases the lock.
        cursor.execute(
            "SELECT GET_LOCK(CONCAT('rent_agent.init.', SHA1(DATABASE())), 4) AS acquired"
        )
        if cursor.fetchone()["acquired"] != 1:
            raise RuntimeError("无法取得数据库初始化锁，请稍后重试。")
        cursor.execute("SET time_zone = '+00:00'")
        transaction = (
            connection.schema_transaction()
            if isinstance(connection, SqliteConnection)
            else nullcontext()
        )
        with transaction:
            _initialize_schema(cursor, seed_demo=should_seed_demo)
        connection.commit()


def seed_demo_listings(
    cursor: TransactionCursor, *, workspace_id: str = DEFAULT_WORKSPACE
) -> list[str]:
    rows = []
    listing_ids: list[str] = []
    for row in DEMO_LISTINGS:
        demo_id = row[0]
        target_id = (
            demo_id
            if workspace_id == DEFAULT_WORKSPACE
            else uuid5(NAMESPACE_URL, f"{workspace_id}:demo:{demo_id}").hex
        )
        listing_ids.append(target_id)
        rows.append(
            (
                target_id,
                *row[1:],
                *DEMO_COMPARISON.get(demo_id, (None, None, None, None)),
                *DEMO_SOURCE,
                workspace_id,
            )
        )
    cursor.executemany(
        """
        INSERT INTO listings (
            id, title, city, district, layout, area_sqm, monthly_rent_cny,
            min_lease_months, address, monthly_management_fee_cny, agency_fee_cny,
            deposit_cny, source_kind, source_name, snapshot_date, workspace_id
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE id = id
        """,
        rows,
    )
    return listing_ids


def _initialize_schema(cursor: TransactionCursor, *, seed_demo: bool = False) -> None:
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
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            name VARCHAR(64) PRIMARY KEY
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_runtime_settings (
            id VARCHAR(32) PRIMARY KEY,
            context_tokens INT UNSIGNED NULL,
            output_tokens INT UNSIGNED NULL,
            updated_at DATETIME(6) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
    )
    initialize_viewings(cursor)
    upgrade_viewing_drafts(cursor)
    initialize_agent(cursor)
    initialize_workspaces(cursor)
    initialize_approvals(cursor)
    upgrade_approval_outcomes(cursor)
    upgrade_approval_verification(cursor)
    initialize_memories(cursor)
    initialize_documents(cursor)
    initialize_skills(cursor)
    cursor.execute(
        "SELECT name FROM schema_migrations WHERE name = %s",
        (LISTING_TERMS_MIGRATION,),
    )
    if cursor.fetchone() is None:
        upgrade_listing_terms(cursor)
    cursor.execute(
        "SELECT name FROM schema_migrations WHERE name = %s",
        (LISTING_COMPARISON_MIGRATION,),
    )
    if cursor.fetchone() is None:
        upgrade_listing_comparison(cursor)
    cursor.execute(
        "SELECT name FROM schema_migrations WHERE name = %s",
        (V1_WORKSPACE_MIGRATION,),
    )
    if cursor.fetchone() is None:
        upgrade_v1_workspace_schema(cursor)
        cursor.execute(
            "INSERT INTO schema_migrations (name) VALUES (%s)",
            (V1_WORKSPACE_MIGRATION,),
        )
    seed_default_workspace(cursor)
    initialize_schedule_guard(cursor)
    if seed_demo:
        seed_demo_listings(cursor)


def main() -> None:
    initialize_database()
    print(f"演示房源初始化完成，样本数量：{len(DEMO_LISTINGS)}")


if __name__ == "__main__":
    main()
