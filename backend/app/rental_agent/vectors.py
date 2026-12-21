from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.db import BACKEND_DIR
from app.integrations.knowledge_corpus import DEFAULT_KNOWLEDGE_CORPUS
from app.integrations.vector_config import VectorSettings
from app.rental import documents

if TYPE_CHECKING:
    from app.integrations.embeddings import EmbeddingClient

DEFAULT_V2_CHROMA_PATH = "../.local/chroma_v2"


class VectorIsolationError(RuntimeError):
    code = "vector_index_not_isolated"


class V2VectorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_V2_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    chroma_path: str = DEFAULT_V2_CHROMA_PATH
    knowledge_corpus_path: str | None = None


@lru_cache
def get_v2_vector_settings() -> V2VectorSettings:
    return V2VectorSettings()


def _resolve_v2_config_path(raw: str) -> Path:
    return (BACKEND_DIR / Path(raw).expanduser()).resolve()


def _v1_chroma_candidates() -> tuple[Path, ...]:
    # Read live env vars so runtime/test changes to RENT_AGENT_CHROMA_PATH take effect.
    raw = Path(VectorSettings().chroma_path).expanduser()
    if raw.is_absolute():
        return (raw.resolve(),)
    # Cover both VectorHybridStore's actual cwd resolution and BACKEND_DIR-relative defaults.
    return tuple(
        dict.fromkeys(((Path.cwd() / raw).resolve(), (BACKEND_DIR / raw).resolve()))
    )


def validate_v2_chroma_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    normalized = os.path.normcase(str(resolved))
    for v1_path in _v1_chroma_candidates():
        if normalized == os.path.normcase(str(v1_path)):
            raise VectorIsolationError(
                "V2 向量索引目录不能与 V1 共享，请将 RENT_V2_CHROMA_PATH 指向独立目录"
                f"（默认 {DEFAULT_V2_CHROMA_PATH}）。"
            )
    return resolved


def resolve_v2_chroma_path(settings: V2VectorSettings | None = None) -> Path:
    v2_settings = get_v2_vector_settings() if settings is None else settings
    return validate_v2_chroma_path(_resolve_v2_config_path(v2_settings.chroma_path))


def resolve_v2_knowledge_corpus_path(settings: V2VectorSettings | None = None) -> Path:
    v2_settings = get_v2_vector_settings() if settings is None else settings
    raw = v2_settings.knowledge_corpus_path
    if not raw:
        return DEFAULT_KNOWLEDGE_CORPUS.resolve()
    return _resolve_v2_config_path(raw)


class V2DocumentParser(documents.DocumentParser):
    def parse_upload(
        self, filename: str, raw: bytes, content_type: str | None
    ) -> tuple[str, list[tuple[str, str]]]:
        from app.integrations import workspace_docs

        return workspace_docs.WorkspaceDocumentParser().parse_upload(
            filename, raw, content_type
        )

    def parse_text(self, content: str) -> list[tuple[str, str]]:
        from app.integrations import workspace_docs

        return workspace_docs.WorkspaceDocumentParser().parse_text(content)


class V2WorkspaceDocumentIndexPort(documents.WorkspaceIndexPort):
    def __init__(
        self,
        chroma_path: Path | None = None,
        *,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self._chroma_path = (
            resolve_v2_chroma_path()
            if chroma_path is None
            else validate_v2_chroma_path(chroma_path)
        )
        self._embedding_client = embedding_client

    @property
    def chroma_path(self) -> Path:
        return self._chroma_path

    def sync_workspace_index(self, workspace_id: str) -> None:
        from app.integrations import workspace_docs

        workspace_docs.WorkspaceDocumentIndex(
            workspace_id,
            path=str(self._chroma_path),
            embedding_client=self._embedding_client,
        ).sync()

    def delete_document_index(self, workspace_id: str) -> None:
        from app.integrations import workspace_docs

        workspace_docs.WorkspaceDocumentIndex(
            workspace_id, path=str(self._chroma_path)
        ).delete_document()

    def drop_workspace_index(self, workspace_id: str) -> None:
        from app.integrations import workspace_docs

        workspace_docs.WorkspaceDocumentIndex(
            workspace_id, path=str(self._chroma_path)
        ).drop()
