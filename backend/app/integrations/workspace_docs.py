import io
import logging
import re
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import PurePosixPath
from typing import ClassVar

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.db import connect
from app.integrations.embeddings import (
    LOCAL_SPACE,
    EmbeddingClient,
    get_embedding_client,
)
from app.integrations.vector_store import (
    Evidence,
    IndexClient,
    IndexRecord,
    IndexRecords,
    QueryVector,
    VectorHybridStore,
)
from app.rental import documents
from app.rental.documents import MAX_CHUNKS, DocumentError
from app.rental.documents import MAX_FILE_SIZE as MAX_FILE_SIZE

_DOC_TYPE_LABELS = {
    "contract": "合同",
    "guide": "指南",
    "regulation": "法规",
    "note": "笔记",
}
_HEADING = re.compile(r"^ {0,3}#{1,3}[ \t]+([^\n]+)", re.MULTILINE)
_SENTENCE_END = re.compile(r"[。！？\n]|[.!?](?=\s|$)")
_WORD_END = re.compile(r"\s+|[，、；：,;:]")
_CHUNK_MIN = 350
_CHUNK_MAX = 500
_OVERLAP = 60
_CHUNK_READ_BATCH = 128
logger = logging.getLogger(__name__)


def _clean_text(text: str) -> str:
    if any(
        unicodedata.category(char) in {"Cc", "Cs"} and char not in "\r\n\t"
        for char in text
    ):
        raise DocumentError("invalid_document_text", "文档包含无法读取的二进制内容。")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return _clean_text(text)
    raise DocumentError(
        "invalid_document_text", "无法识别文档编码，请使用 UTF-8 或 GB18030。"
    )


def _pdf_pages(raw: bytes) -> Iterator[tuple[str, str]]:
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("pdf_encrypted", "请解除 PDF 密码保护后重新上传。")
        for page_no, page in enumerate(reader.pages, 1):
            text = _clean_text(page.extract_text() or "")
            if text:
                yield f"第 {page_no} 页", text
    except (PyPdfError, ValueError, KeyError, IndexError, TypeError, RecursionError):
        raise DocumentError(
            "invalid_pdf", "无法读取 PDF，请重新导出文件后上传。"
        ) from None


def _markdown_sections(text: str) -> Iterator[tuple[str, str]]:
    start, label = 0, "正文"
    for heading in _HEADING.finditer(text):
        if body := text[start : heading.start()].strip():
            yield label, body
        start = heading.start()
        label = heading[1].strip().rstrip("#").rstrip() or "正文"
    if body := text[start:].strip():
        yield label, body


def _last_boundary(pattern: re.Pattern, text: str, low: int, high: int) -> int | None:
    return next(
        (
            low + match.end()
            for match in reversed(list(pattern.finditer(text[low:high])))
        ),
        None,
    )


def _chunk_text(text: str) -> Iterator[str]:
    start = 0
    while len(text) - start > _CHUNK_MAX:
        low, high = start + _CHUNK_MIN, start + _CHUNK_MAX
        end = (
            _last_boundary(_SENTENCE_END, text, low, high)
            or _last_boundary(_WORD_END, text, low - 50, high)
            or high
        )
        if chunk := text[start:end].strip():
            yield chunk
        overlap_start = end - _OVERLAP
        start = (
            _last_boundary(_SENTENCE_END, text, overlap_start - 30, end - 30)
            or _last_boundary(_WORD_END, text, overlap_start - 30, overlap_start + 1)
            or _last_boundary(_WORD_END, text, overlap_start + 1, end - 20)
            or overlap_start
        )
    if final := text[start:].strip():
        yield final


def _parse_sections(
    sections: Iterator[tuple[str, str]], *, pdf: bool = False
) -> tuple[int, list[tuple[str, str]]]:
    char_count = 0
    chunks = []
    for label, text in sections:
        char_count += len(text)
        for number, chunk in enumerate(_chunk_text(text), 1):
            if len(chunks) >= MAX_CHUNKS:
                raise DocumentError(
                    "chunk_limit_exceeded", "每份文档最多 200 段，请拆分后导入。"
                )
            section = f"{label} · 第 {number} 段" if pdf else label
            chunks.append((section[:120], chunk))
    if not chunks:
        if pdf:
            raise DocumentError(
                "pdf_no_extractable_text",
                "PDF 中没有可提取的文字。如果是扫描件，可以截屏并上传到聊天。",
            )
        raise DocumentError("empty_document_text", "文档没有可导入的文字。")
    return char_count, chunks


def parse_text(content: str) -> tuple[int, list[tuple[str, str]]]:
    text = _clean_text(content)
    _, chunks = _parse_sections(_markdown_sections(text))
    return len(text), chunks


def parse_upload(
    filename: str, raw: bytes, content_type: str | None
) -> tuple[str, str, int, list[tuple[str, str]]]:
    filename = PurePosixPath(filename.replace("\\", "/")).name.strip()
    suffix = PurePosixPath(filename).suffix.lower()
    mime_type = documents.UPLOAD_MIME_TYPES.get(suffix)
    declared_type = (content_type or "").partition(";")[0].strip().lower()
    allowed_types = {"", "application/octet-stream", mime_type}
    if mime_type == "text/markdown":
        allowed_types.add("text/plain")
    if not mime_type or declared_type not in allowed_types:
        raise DocumentError(
            "unsupported_document_type", "仅支持 PDF、Markdown 或 TXT 文档。"
        )
    if len(raw) > MAX_FILE_SIZE:
        raise DocumentError("document_too_large", "文档不能超过 5 MB。")
    if len(filename) > 200:
        filename = filename[: 200 - len(suffix)] + filename[-len(suffix) :]
    if mime_type == "application/pdf":
        char_count, chunks = _parse_sections(_pdf_pages(raw), pdf=True)
    else:
        text = _decode_text(raw)
        sections = (
            _markdown_sections(text)
            if mime_type == "text/markdown"
            else iter([("正文", text)])
        )
        _, chunks = _parse_sections(sections)
        char_count = len(text)
    return filename, mime_type, char_count, chunks


class WorkspaceDocumentParser:
    def parse_upload(
        self, filename: str, raw: bytes, content_type: str | None
    ) -> tuple[str, list[tuple[str, str]]]:
        filename, _, char_count, chunks = parse_upload(filename, raw, content_type)
        return filename, documents.ParsedChunks(chunks, char_count)

    def parse_text(self, content: str) -> list[tuple[str, str]]:
        char_count, chunks = parse_text(content)
        return documents.ParsedChunks(chunks, char_count)


class WorkspaceDocumentIndexPort:
    def sync_workspace_index(self, workspace_id: str) -> None:
        sync_workspace_index(workspace_id)

    def delete_document_index(self, workspace_id: str) -> None:
        delete_document_index(workspace_id)

    def drop_workspace_index(self, workspace_id: str) -> None:
        drop_workspace_index(workspace_id)


def collection_name(workspace_id: str, space_key: str = LOCAL_SPACE) -> str:
    return f"ws-docs-{space_key}-v2-{workspace_id}"


class WorkspaceDocumentIndex:
    client_factory: ClassVar[IndexClient | None] = None

    def __init__(
        self,
        workspace_id: str,
        path: str | None = None,
        *,
        embedding_client: EmbeddingClient | None = None,
    ):
        self.workspace_id = workspace_id
        self._embedding_client = embedding_client
        self.store = VectorHybridStore(path, client_factory=type(self).client_factory)

    def _embeddings(self) -> EmbeddingClient:
        return self._embedding_client or get_embedding_client()

    def _collection_name(self, space_key: str) -> str:
        return collection_name(self.workspace_id, space_key)

    def _matches_collection(self, name: str) -> bool:
        return name == f"workspace-docs-v1-{self.workspace_id}" or (
            name.startswith("ws-docs-")
            and name.partition("-v2-")[2] == self.workspace_id
        )

    def _chunk_ids(self) -> set[str]:
        with connect() as connection, connection.cursor() as cursor:
            return documents.workspace_chunk_ids(cursor, self.workspace_id)

    def _chunk_rows(self, ids: Sequence[str]) -> dict[str, dict]:
        rows = {}
        with connect() as connection, connection.cursor() as cursor:
            for offset in range(0, len(ids), _CHUNK_READ_BATCH):
                rows.update(
                    (row["id"], row)
                    for row in documents.workspace_chunks(
                        cursor,
                        self.workspace_id,
                        ids[offset : offset + _CHUNK_READ_BATCH],
                    )
                )
        return rows

    def _records(self, ids: set[str]) -> IndexRecords:
        ordered = sorted(ids)
        rows = self._chunk_rows(ordered)
        return {
            item_id: self._record(rows[item_id])
            for item_id in ordered
            if item_id in rows
        }

    @staticmethod
    def _evidence(row: dict) -> Evidence:
        return Evidence(
            id=row["id"],
            title=row["title"],
            region="工作区文档",
            effective=row["created_at"].date(),
            article=row["section_label"],
            scope=_DOC_TYPE_LABELS[row["doc_type"]],
            topics=[row["title"], row["section_label"]],
            text=row["text"],
            source_kind="workspace_doc",
            document_id=row["document_id"],
        )

    @classmethod
    def _record(cls, row: dict) -> IndexRecord:
        item = cls._evidence(row)
        return IndexRecord(item, f"{item.title} {item.article} {item.text}")

    def sync(self) -> None:
        self.store.sync_local(
            self._collection_name(LOCAL_SPACE),
            self._chunk_ids,
            self._records,
            self._embeddings(),
        )

    def delete_document(self) -> None:
        self.store.clear_collections(self._matches_collection, load_ids=self._chunk_ids)

    def drop(self) -> None:
        self.store.clear_collections(self._matches_collection)

    def query(
        self,
        question: str,
        *,
        query: QueryVector | None = None,
        hybrid: bool = True,
        use_rerank: bool = True,
        telemetry: dict | None = None,
        allow_online: bool = True,
    ) -> list[Evidence]:
        embeddings = self._embeddings()
        if query is None:
            if not self._chunk_ids():
                return []
            [vector], space_key = embeddings.embed_texts(
                [question], allow_online=allow_online
            )
            query = (vector, space_key)
        ranked, _ = self.store.query_ids_with_fallback(
            question,
            self._collection_name,
            self._chunk_ids,
            self._records,
            embeddings,
            query=query,
            limit=4,
            hybrid=hybrid,
            use_rerank=use_rerank,
            telemetry=telemetry,
        )
        if not ranked:
            return []
        rows = self._chunk_rows(ranked)
        return [self._evidence(rows[item_id]) for item_id in ranked if item_id in rows]


def sync_workspace_index(workspace_id: str) -> None:
    # SQL already committed. The next retrieval can reconcile a deferred index.
    try:
        WorkspaceDocumentIndex(workspace_id).sync()
    except Exception as error:
        logger.warning(
            "Workspace document indexing deferred (%s)", type(error).__name__
        )


def delete_document_index(workspace_id: str) -> None:
    try:
        WorkspaceDocumentIndex(workspace_id).delete_document()
    except Exception as error:
        logger.warning(
            "Workspace document index cleanup deferred (%s)", type(error).__name__
        )


def drop_workspace_index(workspace_id: str) -> None:
    try:
        WorkspaceDocumentIndex(workspace_id).drop()
    except Exception as error:
        logger.warning(
            "Workspace document index cleanup deferred (%s)", type(error).__name__
        )


def query_workspace_documents(
    question: str,
    workspace_id: str,
    path: str | None,
    *,
    query: QueryVector | None = None,
    hybrid: bool = True,
    use_rerank: bool = True,
    telemetry: dict | None = None,
    allow_online: bool = True,
    embedding_client: EmbeddingClient | None = None,
) -> list[Evidence]:
    return WorkspaceDocumentIndex(
        workspace_id, path, embedding_client=embedding_client
    ).query(
        question,
        query=query,
        hybrid=hybrid,
        use_rerank=use_rerank,
        telemetry=telemetry,
        allow_online=allow_online,
    )


retrieve = query_workspace_documents


def register_default_ports() -> None:
    documents.configure_document_ports(
        WorkspaceDocumentParser(), WorkspaceDocumentIndexPort(), replace=False
    )


register_default_ports()
