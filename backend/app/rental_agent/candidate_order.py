"""V2-only transactional write order, independent of source timestamps."""

from app.db import SqliteCursor, TransactionCursor


def initialize_candidate_order(cursor: TransactionCursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidate_sequence (
            singleton INT PRIMARY KEY,
            position_no BIGINT NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidate_recency (
            listing_id VARCHAR(32) PRIMARY KEY,
            position_no BIGINT NOT NULL,
            FOREIGN KEY (listing_id) REFERENCES listings(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""INSERT INTO candidate_sequence (singleton,position_no)
        SELECT 1,0 WHERE NOT EXISTS (SELECT 1 FROM candidate_sequence)""")

    # MySQL DDL commits independently. Resume interrupted setup without replacing
    # installed triggers or resetting the counter.
    sqlite = isinstance(cursor, SqliteCursor)
    if not sqlite:
        cursor.execute("""SELECT TRIGGER_NAME AS trigger_name FROM information_schema.TRIGGERS
            WHERE TRIGGER_SCHEMA=DATABASE()""")
        existing = {row["trigger_name"] for row in cursor.fetchall()}
    else:
        existing = set()
    for table in (
        "listings",
        "listing_external_sources",
        "listing_field_confirmations",
        "viewing_listing_availability",
    ):
        for action in ("INSERT", "UPDATE", "DELETE"):
            if table == "listings" and action == "DELETE":
                continue  # FK cascade removes its index entry.
            name = f"candidate_{table}_{action.lower()}"
            if name in existing:
                continue
            if table == "listings" and action == "INSERT":
                write = """INSERT INTO candidate_recency (listing_id,position_no)
                    SELECT NEW.id,position_no FROM candidate_sequence WHERE singleton=1"""
            else:
                row = "OLD" if action == "DELETE" else "NEW"
                column = "id" if table == "listings" else "listing_id"
                write = f"""UPDATE candidate_recency SET position_no=(
                    SELECT position_no FROM candidate_sequence WHERE singleton=1
                ) WHERE listing_id={row}.{column}"""
            cursor.execute(f"""
                CREATE TRIGGER {"IF NOT EXISTS" if sqlite else ""} {name}
                AFTER {action} ON {table} FOR EACH ROW
                BEGIN
                    UPDATE candidate_sequence SET position_no=position_no+1 WHERE singleton=1;
                    {write};
                END""")

    # Legacy rows have no local sequence. Rank the best available dated evidence
    # below every tracked write, using ID only to stabilize historical ties.
    cursor.execute("""
        INSERT INTO candidate_recency (listing_id,position_no)
        SELECT l.id, 0 - CAST(ROW_NUMBER() OVER (ORDER BY CASE
            WHEN a.reported_at >= l.snapshot_date AND
                 (c.confirmed_at IS NULL OR a.reported_at >= c.confirmed_at) THEN a.reported_at
            WHEN c.confirmed_at >= l.snapshot_date THEN c.confirmed_at
            ELSE l.snapshot_date END DESC, l.id DESC) AS SIGNED)
        FROM listings l
        LEFT JOIN viewing_listing_availability a ON a.listing_id=l.id
        LEFT JOIN (
            SELECT listing_id,MAX(confirmed_at) AS confirmed_at
            FROM listing_field_confirmations GROUP BY listing_id
        ) c ON c.listing_id=l.id
        LEFT JOIN candidate_recency r ON r.listing_id=l.id
        WHERE r.listing_id IS NULL
    """)
