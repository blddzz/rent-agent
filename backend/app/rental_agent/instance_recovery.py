"""Single-instance DB ownership lease and host startup recovery adapter (#70)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from hashlib import sha1
from pathlib import Path
from threading import Condition, Event, Lock, Thread, current_thread
from typing import Literal

from filelock import FileLock, Timeout
from pymysql.connections import Connection

from app.agent_core.recovery import (
    REQUIRED_RECOVERY_TABLES,
    RecoveryReport,
    reconcile_interrupted_state,
)
from app.db import (
    DatabaseSettings,
    SqliteCursor,
    TransactionCursor,
    assert_not_v1_sqlite,
    connect,
    sqlite_database_path,
    use_database_settings,
)
from app.rental_agent.config import V2DatabaseSettings, get_v2_database_settings

logger = logging.getLogger(__name__)
_MYSQL_LOCK_PREFIX = "rent_agent_v2.instance."
DEFAULT_LEASE_KEEPALIVE_SECONDS = 5.0


class InstanceLockError(RuntimeError):
    code = "database_instance_busy"

    def __init__(
        self,
        backend: Literal["sqlite", "mysql", "app"],
        *,
        target: str = "",
        message: str | None = None,
    ) -> None:
        self.backend = backend
        self.target = target
        target_label = f"（目标：{target}）" if target else ""
        super().__init__(
            message
            or (
                f"同一数据库已有正在运行的 V2 实例{target_label}，已拒绝启动且未执行恢复对账，"
                "以避免中断活动任务。请先停止旧实例后再启动。"
            )
        )


class InstanceLeaseLostError(RuntimeError):
    code = "instance_lease_lost"

    def __init__(
        self,
        *,
        target: str = "",
        message: str | None = None,
    ) -> None:
        self.target = target
        target_label = f"（目标：{target}）" if target else ""
        super().__init__(
            message
            or (
                f"当前 V2 实例已失去数据库单实例所有权{target_label}，"
                "已拒绝继续接单并停止旧执行；不会自动重连重抢，请重启实例或由新实例接管。"
            )
        )


def sqlite_instance_lock_path(settings: DatabaseSettings) -> Path:
    db_path = sqlite_database_path(settings)
    return db_path.with_name(f".{db_path.name}.instance.lock")


class InstanceLease:
    """Process-lifetime exclusive database ownership lease (idempotent release).

    For MySQL leases, a lightweight background keepalive verifies
    ``IS_USED_LOCK(lock_key) == CONNECTION_ID()`` on the dedicated lock socket
    without reconnecting or re-acquiring ``GET_LOCK``. Ownership loss latches
    fail-closed (``lost=True``) and notifies ``on_lost`` at most once.
    """

    def __init__(
        self,
        *,
        backend: Literal["sqlite", "mysql"],
        target: str,
        lock_key: str,
        file_lock: FileLock | None = None,
        mysql_connection: Connection | None = None,
        mysql_connection_id: int | None = None,
        keepalive_seconds: float = DEFAULT_LEASE_KEEPALIVE_SECONDS,
        on_lost: Callable[[InstanceLease], None] | None = None,
        auto_start_keepalive: bool = True,
    ) -> None:
        if not math.isfinite(keepalive_seconds) or keepalive_seconds <= 0:
            raise ValueError("keepalive_seconds must be a finite positive number")
        self.backend = backend
        self.target = target
        self.lock_key = lock_key
        self._file_lock = file_lock
        self._mysql_connection = mysql_connection
        self._mysql_connection_id = mysql_connection_id
        self._keepalive_seconds = float(keepalive_seconds)
        self._on_lost = on_lost
        self._guard = Lock()
        self._probe_cond = Condition(self._guard)
        self._io_lock = Lock()
        self._stop_event = Event()
        self._probe_in_flight = False
        self._probe_seq = 0
        self._released = False
        self._lost = False
        self._lost_reason: str | None = None
        self._keepalive_thread: Thread | None = None
        if auto_start_keepalive and mysql_connection is not None:
            thread = Thread(
                target=self._keepalive_loop,
                name="v2-mysql-lease-keepalive",
                daemon=True,
            )
            self._keepalive_thread = thread
            thread.start()

    @property
    def released(self) -> bool:
        with self._guard:
            return self._released

    @property
    def lost(self) -> bool:
        with self._guard:
            return self._lost

    @property
    def lost_reason(self) -> str | None:
        with self._guard:
            return self._lost_reason

    @property
    def mysql_connection_id(self) -> int | None:
        return self._mysql_connection_id

    def verify_ownership(self) -> bool:
        """Verify lock ownership without reconnecting or re-acquiring GET_LOCK.

        Concurrent callers coalesce onto a single in-flight probe so the
        dedicated MySQL socket is never shared concurrently or stalled in a pileup.
        """
        with self._guard:
            if self._released or self._lost:
                return False
            if self._mysql_connection is None:
                return True
            if self._probe_in_flight:
                seq = self._probe_seq
                self._probe_cond.wait_for(
                    lambda: self._probe_seq != seq or self._released or self._lost
                )
                return not self._released and not self._lost
            self._probe_in_flight = True

        callback: Callable[[InstanceLease], None] | None = None
        result = False
        finished_in_guard = False
        try:
            with self._io_lock:
                with self._guard:
                    if self._released or self._lost or self._mysql_connection is None:
                        self._probe_in_flight = False
                        self._probe_seq += 1
                        self._probe_cond.notify_all()
                        finished_in_guard = True
                        return False
                    conn = self._mysql_connection
                    expected_conn_id = self._mysql_connection_id

                alive = False
                reason: str | None = None
                try:
                    with conn.cursor() as cursor:
                        cursor.execute(
                            "SELECT IS_USED_LOCK(%s) AS owner_id, CONNECTION_ID() AS conn_id",
                            (self.lock_key,),
                        )
                        row = cursor.fetchone()
                    owner_raw = row.get("owner_id") if row else None
                    conn_raw = row.get("conn_id") if row else None
                    if owner_raw is None or conn_raw is None:
                        reason = "lock_not_held"
                    else:
                        owner_id = int(str(owner_raw))
                        current_conn_id = int(str(conn_raw))
                        if owner_id != current_conn_id or (
                            expected_conn_id is not None
                            and current_conn_id != expected_conn_id
                        ):
                            reason = "lock_ownership_mismatch"
                        else:
                            alive = True
                except Exception as error:
                    reason = f"lease_connection_error:{type(error).__name__}"

                if not alive:
                    with suppress(Exception):
                        conn.close()

                with self._guard:
                    if not alive:
                        self._mysql_connection = None
                        self._stop_event.set()
                        if not self._released and not self._lost:
                            self._lost = True
                            self._lost_reason = reason
                            callback = self._on_lost
                            self._on_lost = None
                            logger.warning(
                                "V2 instance lease lost for %s (%s); failing closed without reconnect.",
                                self.target,
                                reason,
                            )
                    self._probe_in_flight = False
                    self._probe_seq += 1
                    self._probe_cond.notify_all()
                    finished_in_guard = True
                    result = alive and not self._released and not self._lost
        finally:
            if not finished_in_guard:
                with self._guard:
                    self._probe_in_flight = False
                    self._probe_seq += 1
                    self._probe_cond.notify_all()

        if callback is not None:
            try:
                callback(self)
            except Exception:
                logger.exception(
                    "V2 instance lease on_lost callback failed for %s",
                    self.target,
                )
        return result

    def _keepalive_loop(self) -> None:
        while not self._stop_event.wait(self._keepalive_seconds):
            if not self.verify_ownership():
                return

    def release(self) -> None:
        with self._guard:
            if self._released:
                return
            self._released = True
            self._stop_event.set()
            self._on_lost = None
            file_lock = self._file_lock
            self._file_lock = None
            keepalive_thread = self._keepalive_thread
            self._keepalive_thread = None
            self._probe_cond.notify_all()

        if keepalive_thread is not None and keepalive_thread is not current_thread():
            keepalive_thread.join(timeout=6.0)

        if file_lock is not None:
            file_lock.release()

        with self._io_lock:
            with self._guard:
                mysql_conn = self._mysql_connection
                self._mysql_connection = None
                was_lost = self._lost
            if mysql_conn is not None:
                try:
                    if not was_lost:
                        with suppress(Exception), mysql_conn.cursor() as cursor:
                            cursor.execute("SELECT RELEASE_LOCK(%s)", (self.lock_key,))
                finally:
                    with suppress(Exception):
                        mysql_conn.close()


def _acquire_sqlite_lease(settings: DatabaseSettings) -> InstanceLease:
    db_path = sqlite_database_path(settings)
    # Check V1 markers read-only BEFORE creating any sidecar lock file next to the DB.
    if db_path.is_file():
        assert_not_v1_sqlite(db_path)
    lock_path = sqlite_instance_lock_path(settings)
    if not db_path.is_file() and not settings.auto_init and not db_path.parent.is_dir():
        return InstanceLease(
            backend="sqlite",
            target=db_path.name,
            lock_key=str(lock_path),
        )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # fallback_to_soft=False ensures only OS-kernel-enforced locks (auto-released on hard crash).
    # preserve_lock_file=True avoids POSIX unlink-inode races between exiting and starting processes.
    file_lock = FileLock(
        lock_path,
        timeout=0,
        thread_local=False,
        is_singleton=False,
        fallback_to_soft=False,
        preserve_lock_file=True,
    )
    try:
        file_lock.acquire()
    except Timeout as error:
        raise InstanceLockError("sqlite", target=db_path.name) from error
    return InstanceLease(
        backend="sqlite",
        target=db_path.name,
        lock_key=str(lock_path),
        file_lock=file_lock,
    )


def _acquire_mysql_lease(
    settings: DatabaseSettings,
    *,
    keepalive_seconds: float = DEFAULT_LEASE_KEEPALIVE_SECONDS,
    on_lost: Callable[[InstanceLease], None] | None = None,
) -> InstanceLease:
    # connect() under reject_v1=True performs read-only V1 detection and ends its read snapshot.
    with use_database_settings(settings, reject_v1=True):
        connection = connect()
    if not isinstance(connection, Connection):
        connection.close()
        raise TypeError("Expected a dedicated MySQL connection for instance lease")
    try:
        # Keep the lock session out of any open InnoDB transaction / metadata snapshot.
        connection.autocommit(True)
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT CONCAT(%s, SHA1(DATABASE())) AS lock_name, CONNECTION_ID() AS conn_id",
                (_MYSQL_LOCK_PREFIX,),
            )
            row = cursor.fetchone()
            lock_name = (
                str(row["lock_name"])
                if row and row.get("lock_name")
                else f"{_MYSQL_LOCK_PREFIX}{sha1(settings.name.encode('utf-8')).hexdigest()}"
            )
            conn_raw = row.get("conn_id") if row else None
            conn_id = int(str(conn_raw)) if conn_raw is not None else None
            cursor.execute("SELECT GET_LOCK(%s, 0) AS acquired", (lock_name,))
            acquired_row = cursor.fetchone()
            acquired = acquired_row is not None and acquired_row.get("acquired") == 1
        if not acquired:
            connection.close()
            raise InstanceLockError("mysql", target=settings.name)
    except Exception:
        with suppress(Exception):
            connection.close()
        raise
    return InstanceLease(
        backend="mysql",
        target=settings.name,
        lock_key=lock_name,
        mysql_connection=connection,
        mysql_connection_id=conn_id,
        keepalive_seconds=keepalive_seconds,
        on_lost=on_lost,
    )


def acquire_instance_lease(
    settings: V2DatabaseSettings | None = None,
    *,
    keepalive_seconds: float = DEFAULT_LEASE_KEEPALIVE_SECONDS,
    on_lost: Callable[[InstanceLease], None] | None = None,
) -> InstanceLease:
    """Acquire exclusive single-instance ownership for the target V2 database."""
    if not math.isfinite(keepalive_seconds) or keepalive_seconds <= 0:
        raise ValueError("keepalive_seconds must be a finite positive number")
    v2_settings = get_v2_database_settings() if settings is None else settings
    db_settings = v2_settings.to_database_settings()
    if db_settings.backend == "sqlite":
        return _acquire_sqlite_lease(db_settings)
    return _acquire_mysql_lease(
        db_settings,
        keepalive_seconds=keepalive_seconds,
        on_lost=on_lost,
    )


@contextmanager
def instance_lease(
    settings: V2DatabaseSettings | None = None,
    *,
    keepalive_seconds: float = DEFAULT_LEASE_KEEPALIVE_SECONDS,
    on_lost: Callable[[InstanceLease], None] | None = None,
) -> Generator[InstanceLease]:
    lease = acquire_instance_lease(
        settings,
        keepalive_seconds=keepalive_seconds,
        on_lost=on_lost,
    )
    try:
        yield lease
    finally:
        lease.release()


def _list_tables(cursor: TransactionCursor) -> set[str]:
    if isinstance(cursor, SqliteCursor):
        cursor.execute(
            "SELECT name AS table_name FROM sqlite_schema WHERE type = 'table'"
        )
        return {str(row["table_name"]).lower() for row in cursor.fetchall()}
    cursor.execute(
        "SELECT TABLE_NAME AS table_name FROM information_schema.TABLES "
        "WHERE TABLE_SCHEMA = DATABASE()"
    )
    return {str(row["table_name"]).lower() for row in cursor.fetchall()}


def reconcile_v2_recovery(
    settings: V2DatabaseSettings | None = None,
    *,
    boot_id: str,
) -> RecoveryReport:
    """Run atomic kernel recovery if the V2 kernel tables are initialized.

    Callers MUST hold acquire_instance_lease(settings) before invoking this function.
    """
    v2_settings = get_v2_database_settings() if settings is None else settings
    db_settings = v2_settings.to_database_settings()
    if (
        db_settings.backend == "sqlite"
        and not sqlite_database_path(db_settings).is_file()
    ):
        return RecoveryReport(boot_id=boot_id)
    with (
        use_database_settings(db_settings, reject_v1=True),
        connect() as connection,
        connection.cursor() as cursor,
    ):
        tables = _list_tables(cursor)
        if not tables >= REQUIRED_RECOVERY_TABLES:
            return RecoveryReport(boot_id=boot_id)
        return reconcile_interrupted_state(
            connection,
            cursor,
            current_boot_id=boot_id,
        )
