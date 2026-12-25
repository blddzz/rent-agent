import re
import sqlite3
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, date, datetime
from functools import lru_cache
from hashlib import sha1
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from typing import Literal, Protocol, Self, overload

import pymysql
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pymysql.connections import Connection
from pymysql.cursors import DictCursor

BACKEND_DIR = Path(__file__).resolve().parents[1]
V1_MARKER_TABLES = frozenset(
    {
        "agent_sessions",
        "agent_turns",
        "agent_turn_snapshots",
        "agent_turn_requests",
        "agent_tool_runs",
        "agent_pending_actions",
        "agent_rewind_receipts",
        "agent_tasks",
        "agent_task_turns",
        "agent_runtime_settings",
        "workspace_changes",
        "saved_listing_origins",
    }
)
V1_MARKER_MIGRATIONS = frozenset(
    {
        "workspaces_and_session_history",
        "task_approval_outcomes",
        "task_approval_verification",
        "listing_terms_and_manual_import",
        "listing_comparison_fields",
    }
)
_active_database_context: ContextVar[tuple["DatabaseSettings", bool] | None] = (
    ContextVar("active_database_context", default=None)
)


class LegacyDatabaseError(RuntimeError):
    code = "legacy_v1_database_detected"

    def __init__(
        self,
        backend: Literal["sqlite", "mysql"],
        markers: tuple[str, ...],
        target: str = "",
    ) -> None:
        self.backend = backend
        self.markers = markers
        self.target = target
        target_label = f"（目标：{target}）" if target else ""
        switch_hint = (
            "请将 RENT_V2_DB_SQLITE_PATH 指向独立 V2 SQLite 文件（默认 ../.local/rent_agent_v2.db），"
            if backend == "sqlite"
            else "请将 RENT_V2_DB_NAME 指向独立 V2 MySQL 数据库（默认 rent_agent_v2），"
        )
        super().__init__(
            f"检测到 V1 数据库特征{target_label}（{', '.join(markers)}），已拒绝写入且未修改或清空原库。"
            f"{switch_hint}或通过旧版入口 app.main:app 启动 V1。"
        )


def _match_v1_markers(
    table_names: Iterable[str], migration_names: Collection[str] = ()
) -> tuple[str, ...]:
    tables = {name.lower() for name in table_names}
    hits = sorted(tables & V1_MARKER_TABLES)
    if migration_names:
        migrations = {name for name in migration_names if name in V1_MARKER_MIGRATIONS}
        hits.extend(f"migration:{name}" for name in sorted(migrations))
    return tuple(hits)


def inspect_sqlite_v1_markers(path: Path) -> tuple[str, ...]:
    if not path.is_file() or path.stat().st_size == 0:
        return ()
    readonly_uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(readonly_uri, uri=True, timeout=5)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table'"
            ).fetchall()
        ]
        migrations: list[str] = []
        if any(name.lower() == "schema_migrations" for name in tables):
            migrations = [
                row[0]
                for row in conn.execute("SELECT name FROM schema_migrations").fetchall()
            ]
    return _match_v1_markers(tables, migrations)


def assert_not_v1_sqlite(path: Path) -> None:
    if markers := inspect_sqlite_v1_markers(path):
        raise LegacyDatabaseError("sqlite", markers, target=str(path.resolve()))


def _inspect_mysql_v1_state(connection: Connection) -> tuple[str, tuple[str, ...]]:
    with connection.cursor() as cursor:
        cursor.execute("SELECT DATABASE() AS db_name")
        db_row = cursor.fetchone()
        db_name = str(db_row["db_name"]) if db_row and db_row.get("db_name") else ""
        cursor.execute(
            "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
        tables = [row["table_name"] for row in cursor.fetchall()]
        migrations: list[str] = []
        if any(name.lower() == "schema_migrations" for name in tables):
            cursor.execute("SELECT name FROM schema_migrations")
            migrations = [row["name"] for row in cursor.fetchall()]
    if not db_name:
        raw = getattr(connection, "db", None)
        db_name = (
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, bytes)
            else str(raw or "")
        )
    return db_name, _match_v1_markers(tables, migrations)


def inspect_mysql_v1_markers(connection: Connection) -> tuple[str, ...]:
    _, markers = _inspect_mysql_v1_state(connection)
    return markers


def assert_not_v1_mysql(connection: Connection) -> None:
    try:
        db_name, markers = _inspect_mysql_v1_state(connection)
    except Exception:
        if not connection.get_autocommit():
            with suppress(Exception):
                connection.rollback()
        raise
    # End the implicit InnoDB read transaction so business queries never see a stale snapshot.
    if not connection.get_autocommit():
        connection.rollback()
    if markers:
        raise LegacyDatabaseError("mysql", markers, target=db_name)


@contextmanager
def use_database_settings(settings: "DatabaseSettings", *, reject_v1: bool = False):
    token = _active_database_context.set((settings, reject_v1))
    try:
        yield
    finally:
        _active_database_context.reset(token)


TIMESTAMP_COLUMNS = frozenset(
    (
        "created_at",
        "updated_at",
        "starts_at",
        "ends_at",
        "confirmed_at",
        "reported_at",
        "resolved_at",
        "applied_at",
    )
)


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_DB_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    backend: Literal["sqlite", "mysql"] = "sqlite"
    sqlite_path: str = "../.local/rent_agent.db"
    auto_init: bool = True
    seed_demo: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=3307, ge=1, le=65535)
    name: str = "rent_agent"
    user: str = "rent_agent"
    password: SecretStr | None = None

    @model_validator(mode="after")
    def require_mysql_password(self) -> Self:
        if self.backend == "mysql" and (
            self.password is None or not self.password.get_secret_value()
        ):
            raise ValueError("RENT_DB_PASSWORD is required for MySQL")
        return self


@lru_cache
def get_database_settings() -> DatabaseSettings:
    settings = DatabaseSettings()
    # Existing MySQL deployments supplied a password before a backend setting existed.
    if (
        not {"backend", "sqlite_path"}.intersection(settings.model_fields_set)
        and settings.password
    ):
        return DatabaseSettings(backend="mysql")
    return settings


def _timestamp(value: datetime) -> str:
    if value.tzinfo is not None:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return value.isoformat(sep=" ", timespec="microseconds")


def _dict_row(cursor: sqlite3.Cursor, values: tuple) -> dict:
    row = {}
    for (name, *_), value in zip(cursor.description, values, strict=True):
        if isinstance(value, str):
            if name in TIMESTAMP_COLUMNS:
                value = datetime.fromisoformat(value)
            elif name == "snapshot_date":
                value = date.fromisoformat(value)
        row[name] = value
    return row


def _adapt(value: object) -> object:
    if isinstance(value, datetime):
        return _timestamp(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


class PositionalParameters(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> object: ...


type Parameters = PositionalParameters | Mapping[str, object]


def _parameters(params: Parameters) -> tuple | dict:
    if isinstance(params, Mapping):
        return {key: _adapt(value) for key, value in params.items()}
    return tuple(_adapt(params[index]) for index in range(len(params)))


# Keep literal text and quoted identifiers out of token-level SQL substitutions.
_SQL_QUOTED = r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`"
_PLACEHOLDER = re.compile(rf"({_SQL_QUOTED})|%\((\w+)\)s|%s|%%")
_LOCKING_READ = re.compile(r"\s+FOR\s+(?:UPDATE|SHARE)\b", re.I)
_UPSERT = re.compile(rf"{_SQL_QUOTED}|(\s+ON DUPLICATE KEY UPDATE\s+)", re.I)
_IDENTIFIER = r"[A-Za-z_]\w*"
_CREATE_TABLE = re.compile(
    rf"\s*(CREATE TABLE(?: IF NOT EXISTS)?\s+({_IDENTIFIER}))\s*\((.*)\)"
    r"\s*(?:ENGINE\s*=.*)?\s*;?\s*$",
    re.I | re.S,
)
_INDEX = re.compile(rf"INDEX\s+({_IDENTIFIER})\s*\(([^)]+)\)$", re.I)
_ALTER_TABLE = re.compile(rf"\s*ALTER TABLE\s+({_IDENTIFIER})\s+(.+)", re.I | re.S)


def _replace_placeholder(match: re.Match) -> str:
    if match[1]:
        return match[1]
    if match[2]:
        return f":{match[2]}"
    return "%" if match[0] == "%%" else "?"


def _split_definitions(sql: str) -> list[str]:
    """Split the column and index definitions at the outermost commas."""
    definitions = []
    depth = start = 0
    for token in re.finditer(rf"{_SQL_QUOTED}|[(),]", sql):
        match token[0]:
            case "(":
                depth += 1
            case ")":
                depth -= 1
            case "," if depth == 0:
                definitions.append(sql[start : token.start()].strip())
                start = token.end()
    definitions.append(sql[start:].strip())
    return definitions


def _column_sql(definition: str) -> str:
    # ENUM is parsed here so its quoted members remain together.
    definition = re.sub(
        rf"\bENUM\(\s*(?:{_SQL_QUOTED})(?:\s*,\s*(?:{_SQL_QUOTED}))*\s*\)",
        "TEXT",
        definition,
        flags=re.I,
    )
    parts = re.split(rf"({_SQL_QUOTED})", definition)
    for index in range(0, len(parts), 2):
        fragment = parts[index]
        fragment = re.sub(
            r"\bBIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY\b",
            "INTEGER PRIMARY KEY AUTOINCREMENT",
            fragment,
            flags=re.I,
        )
        fragment = re.sub(r"\s+UNSIGNED\b", "", fragment, flags=re.I)
        fragment = re.sub(r"\bJSON\b", "TEXT", fragment, flags=re.I)
        fragment = re.sub(
            r"\b(?:DATETIME|TIMESTAMP)\(6\)", "DATETIME", fragment, flags=re.I
        )
        parts[index] = re.sub(
            r"\bCURRENT_TIMESTAMP\(6\)", "(UTC_TIMESTAMP(6))", fragment, flags=re.I
        )
    return "".join(parts)


def _translate_query(sql: str, *, bound: bool) -> tuple[str, bool]:
    # The application uses these MySQL expressions in otherwise portable queries.
    parts = re.split(rf"({_SQL_QUOTED})", sql)
    locking = False
    for index in range(0, len(parts), 2):
        fragment, count = _LOCKING_READ.subn("", parts[index])
        locking |= bool(count)
        fragment = re.sub(r"\bAS BINARY\b", "AS TEXT", fragment, flags=re.I)
        parts[index] = re.sub(
            r"\bLEFT\(\s*([\w.]+)\s*,\s*(\d+)\s*\)",
            r"SUBSTR(\1, 1, \2)",
            fragment,
            flags=re.I,
        )
    sql = "".join(parts)

    if delete := re.match(
        rf"\s*DELETE\s+({_IDENTIFIER})\s+FROM\s+({_IDENTIFIER})\s+"
        rf"\1\s+(JOIN\s+.*)$",
        sql,
        flags=re.I | re.S,
    ):
        alias, table, rest = delete.groups()
        sql = (
            f"DELETE FROM {table} WHERE rowid IN "
            f"(SELECT {alias}.rowid FROM {table} {alias} {rest})"
        )

    upsert = next((match for match in _UPSERT.finditer(sql) if match[1]), None)
    if upsert:
        insert, update = sql[: upsert.start()], sql[upsert.end() :].strip()
        insert = re.sub(r"\)\s+AS incoming\s*$", ")", insert, flags=re.I)
        if re.fullmatch(r"id\s*=\s*(?:\w+\.)?id", update, re.I):
            sql = insert + " ON CONFLICT DO NOTHING"
        else:
            update = re.sub(r"\bincoming\.", "excluded.", update, flags=re.I)
            sql = insert + " ON CONFLICT DO UPDATE SET " + update

    if bound:
        sql = _PLACEHOLDER.sub(_replace_placeholder, sql)
    return sql, locking


class _NamedLock:
    def __init__(self) -> None:
        self.lock = Lock()
        self.users = 0


_named_locks: dict[tuple[Path, str], _NamedLock] = {}
_named_locks_guard = Lock()


class SqliteConnection(sqlite3.Connection):
    def __init__(
        self,
        path: Path,
        *,
        before_write: Callable[[Path], None] | None = None,
    ) -> None:
        if before_write is not None:
            before_write(path)
        super().__init__(path, isolation_level=None, timeout=5)
        self._path = path
        self._held_locks: dict[str, int] = {}
        try:
            self.execute("PRAGMA busy_timeout = 5000")
            self._enable_wal()
            self.execute("PRAGMA foreign_keys = ON")
            self.execute("PRAGMA synchronous = NORMAL")
            self.row_factory = _dict_row
            self.create_function(
                "UTC_TIMESTAMP", 1, lambda _: _timestamp(datetime.now(UTC))
            )
            self.create_function(
                "CONCAT",
                -1,
                lambda *values: None if None in values else "".join(map(str, values)),
            )
            self.create_function(
                "SHA1",
                1,
                lambda value: (
                    None
                    if value is None
                    else sha1(
                        value if isinstance(value, bytes) else str(value).encode(),
                        usedforsecurity=False,
                    ).hexdigest()
                ),
            )
            self.create_function("DATABASE", 0, lambda: str(self._path))
            self.create_function("GET_LOCK", 2, self._get_lock)
            self.create_function("RELEASE_LOCK", 1, self._release_lock)
        except Exception:
            self.close()
            raise

    @overload
    def cursor(self, factory: None = None) -> "SqliteCursor": ...

    @overload
    def cursor[CursorT: sqlite3.Cursor](
        self, factory: Callable[[sqlite3.Connection], CursorT]
    ) -> CursorT: ...

    def cursor(
        self, factory: Callable[[sqlite3.Connection], sqlite3.Cursor] | None = None
    ) -> sqlite3.Cursor:
        return super().cursor(factory=SqliteCursor if factory is None else factory)

    def __exit__(self, *_: object) -> Literal[False]:
        # Like PyMySQL, callers commit explicitly. Closing rolls back any pending write.
        self.close()
        return False

    def close(self) -> None:
        try:
            super().close()
        finally:
            for name in tuple(self._held_locks):
                self._held_locks[name] = 1
                self._release_lock(name)

    def begin_write(self) -> None:
        if not self.in_transaction:
            self.execute("BEGIN IMMEDIATE")

    def _enable_wal(self) -> None:
        # A concurrent first connection can still be switching the journal mode.
        # This PRAGMA may report SQLITE_BUSY before the busy handler has run.
        deadline = monotonic() + 5
        while True:
            try:
                self.execute("PRAGMA journal_mode = WAL").fetchone()
                return
            except sqlite3.OperationalError as error:
                remaining = deadline - monotonic()
                if error.sqlite_errorcode != sqlite3.SQLITE_BUSY or remaining <= 0:
                    raise
                sleep(min(0.025, remaining))

    @contextmanager
    def schema_transaction(self):
        # Rebuilding a legacy table must leave its incoming foreign keys and rows intact.
        self.execute("PRAGMA foreign_keys = OFF")
        try:
            self.begin_write()
            yield
            if self.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise sqlite3.IntegrityError(
                    "SQLite migration introduced invalid foreign keys"
                )
            self.commit()
        finally:
            self.rollback()
            self.execute("PRAGMA foreign_keys = ON")

    def _get_lock(self, name: str, timeout: float) -> int:
        if name in self._held_locks:
            self._held_locks[name] += 1
            return 1
        key = self._path, name
        with _named_locks_guard:
            entry = _named_locks.setdefault(key, _NamedLock())
            entry.users += 1
        if entry.lock.acquire(timeout=max(0, timeout)):
            self._held_locks[name] = 1
            return 1
        with _named_locks_guard:
            self._drop_lock_user(key, entry)
        return 0

    def _release_lock(self, name: str) -> int | None:
        key = self._path, name
        with _named_locks_guard:
            entry = _named_locks.get(key)
            if entry is None:
                return None
            if name not in self._held_locks:
                return 0
            self._held_locks[name] -= 1
            if not self._held_locks[name]:
                del self._held_locks[name]
                entry.lock.release()
                self._drop_lock_user(key, entry)
        return 1

    @staticmethod
    def _drop_lock_user(key: tuple[Path, str], entry: _NamedLock) -> None:
        entry.users -= 1
        if not entry.users:
            del _named_locks[key]


class SqliteCursor(sqlite3.Cursor):
    """Execute the MySQL statement forms shared by the rental repositories."""

    connection: SqliteConnection

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def execute(self, sql: str, params: Parameters | None = None) -> Self:
        if re.fullmatch(r"\s*SET time_zone\s*=\s*'\+00:00'\s*;?\s*", sql, re.I):
            return super().execute("SELECT 1 WHERE 0")

        sql = self._metadata_query(sql)
        if create := _CREATE_TABLE.fullmatch(sql):
            self.connection.begin_write()
            return self._create_table(create)
        if alter := _ALTER_TABLE.fullmatch(sql.strip().rstrip(";")):
            self.connection.begin_write()
            return self._alter_table(*alter.groups())

        sql = self._prepare(sql, bound=params is not None)
        return super().execute(sql, _parameters(params) if params is not None else ())

    def executemany(self, sql: str, params: Iterable[Parameters]) -> Self:
        return super().executemany(
            self._prepare(sql, bound=True), map(_parameters, params)
        )

    def _prepare(self, sql: str, *, bound: bool) -> str:
        sql, locking = _translate_query(sql, bound=bound)
        if locking or re.match(
            r"\s*(?:INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|SAVEPOINT)\b", sql, re.I
        ):
            self.connection.begin_write()
        return sql

    @staticmethod
    def _metadata_query(sql: str) -> str:
        if show := re.fullmatch(rf"\s*SHOW COLUMNS FROM ({_IDENTIFIER})\s*", sql, re.I):
            return f"SELECT name AS Field FROM pragma_table_info('{show[1]}')"
        if show := re.fullmatch(
            rf"\s*SHOW INDEX FROM ({_IDENTIFIER})(\s+WHERE Key_name\s*=\s*%s)?\s*",
            sql,
            re.I,
        ):
            where = " WHERE name = %s" if show[2] else ""
            return (
                f"SELECT name AS Key_name FROM pragma_index_list('{show[1]}')" + where
            )
        if columns := re.fullmatch(
            rf"\s*SELECT COLUMN_NAME AS name, IS_NULLABLE AS nullable\s+"
            rf"FROM information_schema\.COLUMNS\s+WHERE TABLE_SCHEMA = DATABASE\(\)"
            rf" AND TABLE_NAME = ('{_IDENTIFIER}'|%s)\s*",
            sql,
            re.I,
        ):
            return (
                "SELECT name, CASE WHEN [notnull] OR pk THEN 'NO' ELSE 'YES' END AS nullable "
                f"FROM pragma_table_info({columns[1]})"
            )
        return sql

    def _create_table(self, match: re.Match) -> Self:
        prefix, table, definitions = match.groups()
        columns = []
        indexes = []
        for definition in _split_definitions(definitions):
            if index := _INDEX.fullmatch(definition):
                indexes.append(index.groups())
            else:
                columns.append(_column_sql(definition))
        exists = self.connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        super().execute(f"{prefix} ({', '.join(columns)})")
        # MySQL skips inline indexes on an existing table; upgrades add any missing indexes.
        if not exists:
            for name, fields in indexes:
                super().execute(f"CREATE INDEX {name} ON {table} ({fields})")
        return self

    def _alter_table(self, table: str, definitions: str) -> Self:
        additions = []
        modifications = {}
        indexes = []
        for definition in _split_definitions(definitions):
            if index := _INDEX.fullmatch(definition.removeprefix("ADD ")):
                indexes.append(index.groups())
            elif definition.upper().startswith("MODIFY COLUMN "):
                modified = _column_sql(definition[len("MODIFY COLUMN ") :])
                modifications[modified.split()[0]] = modified
            elif definition.upper().startswith("ADD COLUMN "):
                additions.append(_column_sql(definition[len("ADD COLUMN ") :]))
            else:
                raise sqlite3.OperationalError(
                    f"Unsupported ALTER TABLE clause: {definition}"
                )

        # SQLite only allows constant defaults on columns added to an existing table.
        if modifications or any("DEFAULT (" in column for column in additions):
            self._rebuild_table(table, additions, modifications)
        else:
            for column in additions:
                super().execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        for name, fields in indexes:
            super().execute(f"CREATE INDEX {name} ON {table} ({fields})")
        return self

    def _rebuild_table(
        self, table: str, additions: list[str], modifications: dict[str, str]
    ) -> None:
        if self.connection.execute("PRAGMA foreign_keys").fetchone()["foreign_keys"]:
            raise sqlite3.OperationalError(
                "Table rebuild requires a schema transaction"
            )
        schema = self.connection.execute(
            "SELECT type, sql FROM sqlite_schema WHERE tbl_name = ? AND sql IS NOT NULL "
            "ORDER BY type = 'table' DESC, type, name",
            (table,),
        ).fetchall()
        original = schema[0]["sql"]
        definitions = _split_definitions(
            original[original.index("(") + 1 : original.rindex(")")]
        )
        columns = ", ".join(
            '"' + row["name"].replace('"', '""') + '"'
            for row in self.connection.execute(
                "SELECT name FROM pragma_table_info(?)", (table,)
            )
        )
        changed = [
            modifications.get(definition.split()[0].strip('"\x60'), definition)
            for definition in definitions
        ]
        new = f"_new_{table}"
        super().execute(f"CREATE TABLE {new} ({', '.join(changed + additions)})")
        super().execute(f"INSERT INTO {new} ({columns}) SELECT {columns} FROM {table}")
        super().execute(f"DROP TABLE {table}")
        super().execute(f"ALTER TABLE {new} RENAME TO {table}")
        for entry in schema[1:]:
            super().execute(entry["sql"])


type TransactionCursor = DictCursor | SqliteCursor


@contextmanager
def savepoint(cursor: TransactionCursor, name: str):
    """Create a SQLite/MySQL compatible savepoint inside the active transaction."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("Invalid savepoint identifier")
    cursor.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        cursor.execute(f"ROLLBACK TO SAVEPOINT {name}")
        cursor.execute(f"RELEASE SAVEPOINT {name}")
        raise
    else:
        cursor.execute(f"RELEASE SAVEPOINT {name}")


def sqlite_database_path(settings: DatabaseSettings) -> Path:
    return (BACKEND_DIR / Path(settings.sqlite_path).expanduser()).resolve()


def connect() -> Connection | SqliteConnection:
    active = _active_database_context.get()
    if active is None:
        settings, reject_v1 = get_database_settings(), False
    else:
        settings, reject_v1 = active
    if settings.backend == "sqlite":
        path = sqlite_database_path(settings)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise sqlite3.OperationalError(
                "Cannot create the database directory"
            ) from error
        return SqliteConnection(
            path, before_write=assert_not_v1_sqlite if reject_v1 else None
        )

    assert settings.password is not None  # Validated by DatabaseSettings.
    connection = pymysql.connect(
        host=settings.host,
        port=settings.port,
        database=settings.name,
        user=settings.user,
        password=settings.password.get_secret_value(),
        charset="utf8mb4",
        cursorclass=DictCursor,
        connect_timeout=3,
        read_timeout=5,
        write_timeout=5,
    )
    if reject_v1:
        try:
            assert_not_v1_mysql(connection)
        except Exception:
            connection.close()
            raise
    return connection
