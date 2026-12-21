from app.db import TransactionCursor


def initialize_viewings(cursor: TransactionCursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS viewing_schedule_guard (
            id TINYINT UNSIGNED PRIMARY KEY
        ) ENGINE=InnoDB
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS viewing_listing_availability (
            listing_id VARCHAR(32) PRIMARY KEY,
            availability_status ENUM('available', 'off_market') NOT NULL,
            source_note VARCHAR(500) NOT NULL,
            reported_at DATETIME(6) NOT NULL,
            FOREIGN KEY (listing_id) REFERENCES listings(id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS viewing_appointments (
            id VARCHAR(32) PRIMARY KEY,
            listing_id VARCHAR(32) NOT NULL,
            starts_at DATETIME(6) NOT NULL,
            ends_at DATETIME(6) NOT NULL,
            travel_buffer_minutes SMALLINT UNSIGNED NOT NULL,
            status ENUM('confirmed', 'cancelled') NOT NULL DEFAULT 'confirmed',
            revision INT UNSIGNED NOT NULL DEFAULT 1,
            FOREIGN KEY (listing_id) REFERENCES listings(id),
            INDEX confirmed_time (status, starts_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS viewing_drafts (
            id VARCHAR(32) PRIMARY KEY,
            operation ENUM('create', 'reschedule', 'cancel') NOT NULL,
            listing_id VARCHAR(32) NOT NULL,
            appointment_id VARCHAR(32) NULL,
            appointment_revision INT UNSIGNED NULL,
            starts_at DATETIME(6) NOT NULL,
            ends_at DATETIME(6) NOT NULL,
            travel_buffer_minutes SMALLINT UNSIGNED NOT NULL,
            status ENUM('pending', 'applied', 'discarded') NOT NULL DEFAULT 'pending',
            result_appointment_id VARCHAR(32) NULL,
            created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            applied_at DATETIME(6) NULL,
            FOREIGN KEY (listing_id) REFERENCES listings(id),
            FOREIGN KEY (appointment_id) REFERENCES viewing_appointments(id),
            FOREIGN KEY (result_appointment_id) REFERENCES viewing_appointments(id),
            INDEX pending_drafts (status, created_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def upgrade_viewing_drafts(cursor: TransactionCursor) -> None:
    cursor.execute("SHOW COLUMNS FROM viewing_drafts")
    if all(row["Field"] != "applied_at" for row in cursor.fetchall()):
        cursor.execute(
            "ALTER TABLE viewing_drafts ADD COLUMN applied_at DATETIME(6) NULL"
        )


def initialize_schedule_guard(cursor: TransactionCursor) -> None:
    cursor.execute(
        "INSERT INTO viewing_schedule_guard (id) VALUES (1) ON DUPLICATE KEY UPDATE id = id"
    )
