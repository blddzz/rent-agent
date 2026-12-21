from collections.abc import Callable, Generator, Set
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from threading import RLock
from typing import Literal, cast

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.client import Client
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata, Where
from chromadb.errors import NotFoundError
from pydantic import BaseModel

from app.integrations.embeddings import (
    LOCAL_DIMENSIONS,
    LOCAL_SPACE,
    EmbeddingClient,
    local_embed,
)
from app.integrations.hybrid_retrieval import rank_ids
from app.integrations.vector_config import get_vector_settings

_INDEX_LOCK = RLock()
_INDEX_BATCH = 128
IndexClient = Callable[[str], AbstractContextManager[ClientAPI]]
QueryVector = tuple[list[float], str]


class Evidence(BaseModel):
    id: str
    title: str
    region: str
    effective: date
    until: date | None = None
    url: str = ""
    article: str
    scope: str | None = None
    topics: list[str]
    text: str
    source_kind: Literal["official", "workspace_doc"] = "official"
    document_id: str | None = None

    def applies(self, region: str | None, as_of: date) -> bool:
        return (
            self.region in ("全国", region)
            and self.effective <= as_of
            and (self.until is None or as_of < self.until)
        )


@dataclass(frozen=True)
class IndexRecord:
    evidence: Evidence
    embedding_text: str
    metadata: Metadata | None = None


IndexRecords = dict[str, IndexRecord]
IndexTexts = list[tuple[str, str]]
LoadRecords = Callable[[set[str]], IndexRecords]


@contextmanager
def index_client(path: str) -> Generator[ClientAPI]:
    # Closing the last client releases the Windows file handles for this path.
    with _INDEX_LOCK, cast(Client, chromadb.PersistentClient(path=path)) as client:
        yield client


def open_vector_collection(client: ClientAPI, name: str, dimensions: int) -> Collection:
    try:
        index = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        pass
    else:
        if (index.metadata or {}).get("dimensions") == dimensions:
            return index
        client.delete_collection(name)
    return client.get_or_create_collection(
        name=name,
        embedding_function=None,
        metadata={"dimensions": dimensions},
        configuration={"hnsw": {"space": "cosine"}},
    )


def _reconcile(
    index: Collection,
    indexed: set[str],
    live_ids: set[str],
    records: IndexRecords,
    vectors: dict[str, list[float]],
) -> None:
    if stale := indexed - live_ids:
        index.delete(ids=sorted(stale))
    missing = list(records)
    for offset in range(0, len(missing), _INDEX_BATCH):
        ids = missing[offset : offset + _INDEX_BATCH]
        metadatas = [records[item_id].metadata for item_id in ids]
        index.upsert(
            ids=ids,
            embeddings=[vectors[item_id] for item_id in ids],
            documents=[records[item_id].evidence.text for item_id in ids],
            # Chroma's metadata normalization accepts None for individual rows.
            metadatas=cast(list[Metadata], metadatas) if any(metadatas) else None,
        )


def _indexed_texts(index: Collection, load_records: LoadRecords) -> IndexTexts:
    result = index.get(include=["documents"])
    assert result["documents"] is not None
    texts = dict(zip(result["ids"], result["documents"], strict=True))
    missing: set[str] = {item_id for item_id, text in texts.items() if text is None}
    if missing:
        # Older collections may contain vectors without their BM25 text.
        restored = load_records(missing)
        ids = list(restored)
        for offset in range(0, len(ids), _INDEX_BATCH):
            batch = index.get(
                ids=ids[offset : offset + _INDEX_BATCH], include=["embeddings"]
            )
            # Chroma requires explicit vectors to update documents without re-embedding.
            index.update(
                ids=batch["ids"],
                embeddings=batch["embeddings"],
                documents=[restored[item_id].evidence.text for item_id in batch["ids"]],
            )
        texts.update((item_id, row.evidence.text) for item_id, row in restored.items())
    return [(item_id, text) for item_id, text in texts.items() if text is not None]


class VectorHybridStore:
    def __init__(
        self, path: str | None = None, *, client_factory: IndexClient | None = None
    ):
        self.path = path or get_vector_settings().chroma_path
        self._client_factory = client_factory

    def _client(self) -> AbstractContextManager[ClientAPI]:
        return (self._client_factory or index_client)(self.path)

    def _access_index(
        self,
        name: str,
        load_ids: Callable[[], set[str]],
        load_records: LoadRecords,
        embeddings: EmbeddingClient,
        space_key: str,
        dimensions: int,
        *,
        read: Callable[[Collection, set[str]], tuple[list[str], IndexTexts]]
        | None = None,
    ) -> tuple[list[str], IndexTexts] | None:
        vectors: dict[str, list[float]] = {}
        records: IndexRecords = {}
        while True:
            with _INDEX_LOCK:
                # Re-read the IDs after embedding so concurrent deletes or imports
                # cannot be overwritten by vectors prepared from an earlier snapshot.
                live_ids = load_ids()
                if not live_ids:
                    return [], []
                with self._client() as client:
                    index = open_vector_collection(client, name, dimensions)
                    indexed = set(index.get(include=[])["ids"])
                    missing_ids = live_ids - indexed
                    records = {
                        item_id: row
                        for item_id, row in records.items()
                        if item_id in missing_ids
                    }
                    if unread := missing_ids - records.keys():
                        records.update(load_records(unread))
                        # A source row may disappear between reading the IDs and text.
                        live_ids -= unread - records.keys()
                    missing = {
                        item_id: row.embedding_text
                        for item_id, row in records.items()
                        if item_id not in vectors
                    }
                    if space_key == LOCAL_SPACE:
                        vectors.update(
                            {key: local_embed(text) for key, text in missing.items()}
                        )
                        missing.clear()
                    if not missing:
                        _reconcile(index, indexed, live_ids, records, vectors)
                        return read(index, live_ids) if read and live_ids else ([], [])
            # Prepare every missing vector before writing any of them. A provider
            # failure leaves a newly opened online index empty, even across batches.
            batch, indexed_space = embeddings.embed_texts(list(missing.values()))
            if indexed_space != space_key:
                return None
            vectors.update(zip(missing, batch, strict=True))

    def sync_local(
        self,
        name: str,
        load_ids: Callable[[], set[str]],
        load_records: LoadRecords,
        embeddings: EmbeddingClient,
    ) -> None:
        self._access_index(
            name, load_ids, load_records, embeddings, LOCAL_SPACE, LOCAL_DIMENSIONS
        )

    def query_with_fallback(
        self,
        question: str,
        collection_name: Callable[[str], str],
        load_records: Callable[[], IndexRecords],
        embeddings: EmbeddingClient,
        *,
        query: QueryVector,
        candidate_ids: Set[str] | None = None,
        where: Where | None = None,
        limit: int,
        hybrid: bool = True,
        use_rerank: bool = True,
        telemetry: dict | None = None,
    ) -> tuple[list[Evidence], QueryVector]:
        records = load_records()
        ranked, query = self.query_ids_with_fallback(
            question,
            collection_name,
            lambda: set(records),
            lambda ids: {key: row for key, row in records.items() if key in ids},
            embeddings,
            query=query,
            corpus_texts=[
                (item_id, row.evidence.text)
                for item_id, row in records.items()
                if candidate_ids is None or item_id in candidate_ids
            ]
            if hybrid
            else [],
            candidate_ids=candidate_ids,
            where=where,
            limit=limit,
            hybrid=hybrid,
            use_rerank=use_rerank,
            telemetry=telemetry,
        )
        return [records[item_id].evidence for item_id in ranked], query

    def query_ids_with_fallback(
        self,
        question: str,
        collection_name: Callable[[str], str],
        load_ids: Callable[[], set[str]],
        load_records: LoadRecords,
        embeddings: EmbeddingClient,
        *,
        query: QueryVector,
        corpus_texts: IndexTexts | None = None,
        candidate_ids: Set[str] | None = None,
        where: Where | None = None,
        limit: int,
        hybrid: bool = True,
        use_rerank: bool = True,
        telemetry: dict | None = None,
    ) -> tuple[list[str], QueryVector]:
        vector, space_key = query

        def read(index: Collection, live_ids: set[str]) -> tuple[list[str], IndexTexts]:
            count = len(live_ids) if candidate_ids is None else len(candidate_ids)
            dense = index.query(
                query_embeddings=[vector],
                n_results=min(10 if hybrid else limit, count),
                where=where,
                include=[],
            )["ids"][0]
            if not hybrid:
                return dense, []
            if corpus_texts is not None:
                return dense, corpus_texts
            items = _indexed_texts(index, load_records)
            text_ids = {item_id for item_id, _ in items}
            return [item_id for item_id in dense if item_id in text_ids], items

        dense, items = [], []
        if candidate_ids is None or candidate_ids:
            result = self._access_index(
                collection_name(space_key),
                load_ids,
                load_records,
                embeddings,
                space_key,
                len(vector),
                read=read,
            )
            if result is None:
                vector, space_key = local_embed(question), LOCAL_SPACE
                result = self._access_index(
                    collection_name(space_key),
                    load_ids,
                    load_records,
                    embeddings,
                    space_key,
                    len(vector),
                    read=read,
                )
                assert result is not None
            dense, items = result
            if not (dense or items) and candidate_ids is None:
                return [], (vector, space_key)

        ranked = rank_ids(
            question,
            dense,
            items,
            embeddings,
            space_key,
            limit=limit,
            hybrid=hybrid,
            use_rerank=use_rerank,
            telemetry=telemetry,
        )
        return ranked, (vector, space_key)

    def clear_collections(
        self,
        matches: Callable[[str], bool],
        *,
        load_ids: Callable[[], set[str]] | None = None,
    ) -> None:
        with _INDEX_LOCK:
            if not Path(self.path).is_dir():
                return
            ids = load_ids() if load_ids is not None else None
            with self._client() as client:
                for collection in client.list_collections():
                    name = collection.name
                    if not matches(name):
                        continue
                    try:
                        if ids is None:
                            client.delete_collection(name)
                        else:
                            index = client.get_collection(name, embedding_function=None)
                            if stale := set(index.get(include=[])["ids"]) - ids:
                                index.delete(ids=sorted(stale))
                    except NotFoundError:
                        continue
