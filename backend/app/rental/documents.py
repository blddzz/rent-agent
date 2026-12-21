import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Annotated, BinaryIO, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.db import connect
from app.rental.workspaces import register_workspace_cleanup, require_workspace

DocType = Literal["contract", "guide", "regulation", "note"]
DocumentTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
]
MAX_DOCUMENTS = 30
MAX_CHUNKS = 200
MAX_TEXT_LENGTH = 200_000
MAX_FILE_SIZE = 5 * 1024 * 1024
UPLOAD_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}
logger = logging.getLogger(__name__)


class DocumentParser(Protocol):
    def parse_upload(
        self, filename: str, raw: bytes, content_type: str | None
    ) -> tuple[str, list[tuple[str, str]]]:
        """Validate the upload and return its normalized filename and chunks."""
        ...

    def parse_text(self, content: str) -> list[tuple[str, str]]: ...


class WorkspaceIndexPort(Protocol):
    def sync_workspace_index(self, workspace_id: str) -> None: ...

    def delete_document_index(self, workspace_id: str) -> None: ...

    def drop_workspace_index(self, workspace_id: str) -> None: ...


class ParsedChunks(list[tuple[str, str]]):
    """Chunks with the source character count before boundaries and overlaps."""

    def __init__(self, chunks: Sequence[tuple[str, str]], char_count: int):
        super().__init__(chunks)
        self.char_count = char_count


_default_parser: DocumentParser | None = None
_default_index_port: WorkspaceIndexPort | None = None


def configure_document_ports(
    parser: DocumentParser, index_port: WorkspaceIndexPort, *, replace: bool = True
) -> None:
    global _default_parser, _default_index_port
    if replace or _default_parser is None:
        _default_parser = parser
    if replace or _default_index_port is None:
        _default_index_port = index_port
    register_workspace_cleanup(
        _default_index_port.drop_workspace_index, replace=replace
    )


class DocumentError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


class WorkspaceDocumentSummary(BaseModel):
    id: str
    title: str
    doc_type: DocType


class WorkspaceDocument(WorkspaceDocumentSummary):
    workspace_id: str
    filename: str
    mime_type: str
    char_count: int
    chunk_count: int
    created_at: datetime


class DocumentChunk(BaseModel):
    id: str
    chunk_index: int
    section_label: str
    text: str


class WorkspaceDocumentDetail(WorkspaceDocument):
    chunks: list[DocumentChunk]


class DocumentText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: DocumentTitle
    content: str = Field(max_length=MAX_TEXT_LENGTH)
    doc_type: DocType


def initialize_documents(cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspace_documents (
            id VARCHAR(32) PRIMARY KEY,
            workspace_id VARCHAR(32) NOT NULL,
            title VARCHAR(120) NOT NULL,
            filename VARCHAR(200) NOT NULL,
            doc_type ENUM('contract', 'guide', 'regulation', 'note') NOT NULL DEFAULT 'contract',
            mime_type VARCHAR(80) NOT NULL,
            char_count INT UNSIGNED NOT NULL,
            chunk_count SMALLINT UNSIGNED NOT NULL,
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            INDEX workspace_docs_idx (workspace_id, created_at, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspace_document_chunks (
            id VARCHAR(48) PRIMARY KEY,
            document_id VARCHAR(32) NOT NULL,
            workspace_id VARCHAR(32) NOT NULL,
            chunk_index SMALLINT UNSIGNED NOT NULL,
            section_label VARCHAR(120) NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES workspace_documents(id) ON DELETE CASCADE,
            INDEX workspace_chunks_doc (document_id, chunk_index)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def row_to_document(row: dict) -> WorkspaceDocument:
    return WorkspaceDocument.model_validate(
        row | {"created_at": row["created_at"].replace(tzinfo=UTC)}
    )


def document_summaries(cursor, workspace_id: str) -> list[WorkspaceDocumentSummary]:
    cursor.execute(
        """
        SELECT id, title, doc_type FROM workspace_documents
        WHERE workspace_id = %s ORDER BY created_at DESC, id DESC
        """,
        (workspace_id,),
    )
    return [WorkspaceDocumentSummary.model_validate(row) for row in cursor.fetchall()]


def check_workspace(workspace_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id)


def _require_parser(parser: DocumentParser | None) -> DocumentParser:
    if parser is not None:
        return parser
    if _default_parser is None:
        raise RuntimeError("No workspace document parser is configured")
    return _default_parser


def _character_count(chunks: list[tuple[str, str]]) -> int:
    if isinstance(chunks, ParsedChunks):
        return chunks.char_count
    return sum(len(text) for _, text in chunks)


def _maintain_index(workspace_id: str, operation: Callable[[str], None]) -> None:
    try:
        operation(workspace_id)
    except Exception as error:
        logger.warning(
            "Workspace document index update deferred (%s)", type(error).__name__
        )


def import_uploaded_document(
    workspace_id: str,
    filename: str,
    raw: bytes | BinaryIO,
    content_type: str | None,
    title: str | None,
    doc_type: DocType,
    *,
    parser: DocumentParser | None = None,
    index_port: WorkspaceIndexPort | None = None,
) -> WorkspaceDocument:
    check_workspace(workspace_id)
    parser = _require_parser(parser)
    payload = raw if isinstance(raw, bytes) else raw.read(MAX_FILE_SIZE + 1)
    filename, chunks = parser.parse_upload(filename, payload, content_type)
    document = save_document(
        workspace_id,
        title or filename.rsplit(".", 1)[0][:120].strip() or filename,
        filename,
        doc_type,
        UPLOAD_MIME_TYPES[PurePosixPath(filename).suffix.lower()],
        _character_count(chunks),
        chunks,
    )
    index_port = _default_index_port if index_port is None else index_port
    if index_port is not None:
        _maintain_index(workspace_id, index_port.sync_workspace_index)
    return document


def import_text_document(
    workspace_id: str,
    title: str,
    doc_type: DocType,
    content: str,
    *,
    parser: DocumentParser | None = None,
    index_port: WorkspaceIndexPort | None = None,
) -> WorkspaceDocument:
    check_workspace(workspace_id)
    chunks = _require_parser(parser).parse_text(content)
    document = save_document(
        workspace_id,
        title,
        f"{title}.md",
        doc_type,
        "text/markdown",
        _character_count(chunks),
        chunks,
    )
    index_port = _default_index_port if index_port is None else index_port
    if index_port is not None:
        _maintain_index(workspace_id, index_port.sync_workspace_index)
    return document


def remove_document(
    workspace_id: str,
    document_id: str,
    *,
    index_port: WorkspaceIndexPort | None = None,
) -> None:
    delete_document(workspace_id, document_id)
    index_port = _default_index_port if index_port is None else index_port
    if index_port is not None:
        _maintain_index(workspace_id, index_port.delete_document_index)


def list_documents(workspace_id: str) -> list[WorkspaceDocument]:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id)
        cursor.execute(
            """
            SELECT * FROM workspace_documents
            WHERE workspace_id = %s ORDER BY created_at DESC, id DESC
            """,
            (workspace_id,),
        )
        return [row_to_document(row) for row in cursor.fetchall()]


def _require_document(cursor, workspace_id: str, document_id: str) -> dict:
    cursor.execute(
        "SELECT * FROM workspace_documents WHERE workspace_id = %s AND id = %s",
        (workspace_id, document_id),
    )
    row = cursor.fetchone()
    if row is None or row["id"] != document_id:
        raise DocumentError("document_not_found", "找不到该工作区文档。", 404)
    return row


def read_document(workspace_id: str, document_id: str) -> WorkspaceDocumentDetail:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id)
        cursor.execute(
            """
            SELECT d.*, c.id AS chunk_id, c.chunk_index, c.section_label, c.text
            FROM workspace_documents d
            LEFT JOIN workspace_document_chunks c
                ON c.document_id = d.id AND c.workspace_id = d.workspace_id
            WHERE d.workspace_id = %s AND d.id = %s ORDER BY c.chunk_index
            """,
            (workspace_id, document_id),
        )
        rows = cursor.fetchall()
    if not rows or rows[0]["id"] != document_id:
        raise DocumentError("document_not_found", "找不到该工作区文档。", 404)
    return WorkspaceDocumentDetail(
        **row_to_document(rows[0]).model_dump(),
        chunks=[
            DocumentChunk.model_validate(row | {"id": row["chunk_id"]})
            for row in rows
            if row["chunk_id"] is not None
        ],
    )


def save_document(
    workspace_id: str,
    title: str,
    filename: str,
    doc_type: DocType,
    mime_type: str,
    char_count: int,
    chunks: Sequence[tuple[str, str]],
) -> WorkspaceDocument:
    document_id = uuid4().hex
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id, lock="update")
        cursor.execute(
            "SELECT COUNT(*) AS count FROM workspace_documents WHERE workspace_id = %s",
            (workspace_id,),
        )
        if cursor.fetchone()["count"] >= MAX_DOCUMENTS:
            raise DocumentError(
                "document_limit_reached", "每个工作区最多保存 30 份文档。"
            )
        cursor.execute(
            """
            INSERT INTO workspace_documents
                (id, workspace_id, title, filename, doc_type, mime_type,
                 char_count, chunk_count, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, UTC_TIMESTAMP(6))
            """,
            (
                document_id,
                workspace_id,
                title,
                filename,
                doc_type,
                mime_type,
                char_count,
                len(chunks),
            ),
        )
        cursor.executemany(
            """
            INSERT INTO workspace_document_chunks
                (id, document_id, workspace_id, chunk_index, section_label, text)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    f"{document_id}:c{index:03d}",
                    document_id,
                    workspace_id,
                    index,
                    label,
                    text,
                )
                for index, (label, text) in enumerate(chunks)
            ],
        )
        document = row_to_document(_require_document(cursor, workspace_id, document_id))
        connection.commit()
    return document


def delete_document(workspace_id: str, document_id: str) -> None:
    with connect() as connection, connection.cursor() as cursor:
        require_workspace(cursor, workspace_id, lock="update")
        _require_document(cursor, workspace_id, document_id)
        cursor.execute(
            "DELETE FROM workspace_documents WHERE id = %s AND workspace_id = %s",
            (document_id, workspace_id),
        )
        connection.commit()


def workspace_chunk_ids(cursor, workspace_id: str) -> set[str]:
    cursor.execute(
        """
        SELECT c.id, d.workspace_id
        FROM workspace_documents d JOIN workspace_document_chunks c ON c.document_id = d.id
        WHERE d.workspace_id = %s AND c.workspace_id = d.workspace_id
        """,
        (workspace_id,),
    )
    return {
        row["id"] for row in cursor.fetchall() if row["workspace_id"] == workspace_id
    }


def workspace_chunks(cursor, workspace_id: str, ids: Sequence[str]) -> list[dict]:
    if not ids:
        return []
    placeholders = ", ".join(["%s"] * len(ids))
    cursor.execute(
        f"""
        SELECT c.id, c.document_id, c.section_label, c.text,
               d.workspace_id, d.title, d.doc_type, d.created_at
        FROM workspace_documents d JOIN workspace_document_chunks c ON c.document_id = d.id
        WHERE d.workspace_id = %s AND c.workspace_id = d.workspace_id
          AND c.id IN ({placeholders})
        """,
        (workspace_id, *ids),
    )
    return [row for row in cursor.fetchall() if row["workspace_id"] == workspace_id]
