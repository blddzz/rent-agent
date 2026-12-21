import logging
import sqlite3
from contextlib import contextmanager

from fastapi import HTTPException
from pymysql.err import InterfaceError, OperationalError, ProgrammingError

from app.rental.workspaces import WorkspaceError

logger = logging.getLogger(__name__)


@contextmanager
def translate_workspace_errors():
    try:
        yield
    except WorkspaceError as error:
        raise HTTPException(
            status_code=error.status, detail={"code": error.code, "message": str(error)}
        ) from error


@contextmanager
def translate_database_errors(message: str):
    try:
        yield
    except (
        InterfaceError,
        OperationalError,
        ProgrammingError,
        sqlite3.DatabaseError,
    ) as error:
        code = error.args[0] if error.args else None
        if isinstance(error, ProgrammingError) and code not in (1054, 1146):
            raise
        if isinstance(error, sqlite3.DatabaseError):
            logger.warning(
                "Database unavailable (SQLite code %s)",
                getattr(error, "sqlite_errorname", type(error).__name__),
            )
        else:
            logger.warning("Database unavailable (MySQL code %s)", code)
        raise HTTPException(
            status_code=503,
            detail={"code": "database_unavailable", "message": message},
        ) from error
