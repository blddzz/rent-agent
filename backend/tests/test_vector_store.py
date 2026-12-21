import ast
import json
import shutil
from contextlib import contextmanager, nullcontext
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from app.integrations import evidence_generator, knowledge, vector_store, workspace_docs
from app.integrations.embeddings import (
    BGE_MODEL,
    LOCAL_DIMENSIONS,
    LOCAL_SPACE,
    EmbeddingClient,
    RagEmbeddingSettings,
    get_embedding_client,
    local_embed,
)
from app.integrations.model import settings
from app.integrations.vector_store import Evidence, IndexRecord, VectorHybridStore

AS_OF = date(2026, 12, 8)
QUESTION = "押金怎么约定？"
ONLINE_SPACE = "sf-baai-bge-m3"


def _imports(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend((node, alias.name) for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            base = f"{'.' * node.level}{node.module or ''}".rstrip(".")
            imports.extend((node, f"{base}.{alias.name}") for alias in node.names)
    return tree, imports


def test_retrieval_and_generation_import_directions():
    _, workspace_imports = _imports(workspace_docs)
    assert not any("knowledge" in name.split(".") for _, name in workspace_imports)
    knowledge_tree, knowledge_imports = _imports(knowledge)
    workspace_edges = [
        node for node, name in knowledge_imports if "workspace_docs" in name.split(".")
    ]
    assert workspace_edges and all(
        node in knowledge_tree.body for node in workspace_edges
    )
    _, generation_imports = _imports(evidence_generator)
    assert not any(
        name == "app.agent.store" or name.startswith("app.agent.store.")
        for _, name in knowledge_imports + generation_imports
    )
    assert knowledge.Evidence is Evidence
    assert knowledge.Answer is evidence_generator.Answer
    assert knowledge.generate is evidence_generator.generate


def test_dimension_migration_recreates_cosine_collection(tmp_path):
    path = str(tmp_path / "chroma")
    name = "shared-index"
    with vector_store.index_client(path) as client:
        index = vector_store.open_vector_collection(client, name, 2)
        index.upsert(ids=["old"], embeddings=[[1.0, 0.0]])
        old_id = index.id
    with vector_store.index_client(path) as client:
        assert vector_store.open_vector_collection(client, name, 2).id == old_id
        index = vector_store.open_vector_collection(client, name, 3)
        assert index.id != old_id and index.count() == 0
        assert index.metadata["dimensions"] == 3
        index.upsert(
            ids=["aligned", "nearby"], embeddings=[[3.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        )
        assert index.query(query_embeddings=[[1.0, 0.0, 0.0]], n_results=1)["ids"] == [
            ["aligned"]
        ]


def _evidence(item_id: str) -> Evidence:
    return Evidence(
        id=item_id,
        title="押金约定",
        region="全国",
        article="正文",
        topics=["押金"],
        effective=AS_OF,
        text="押金为两个月租金。",
    )


def test_store_rebuilds_after_directory_removal(tmp_path, monkeypatch):
    path = tmp_path / "chroma"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(path))
    settings.cache_clear()
    try:
        store = VectorHybridStore()
        item = _evidence("deposit")
        records = {item.id: IndexRecord(item, item.text)}

        def retrieve():
            hits, _ = store.query_with_fallback(
                QUESTION,
                lambda space: f"shared-{space}",
                lambda: records,
                get_embedding_client(),
                query=(local_embed(QUESTION), LOCAL_SPACE),
                limit=5,
            )
            return hits

        assert retrieve() == [item]
        assert path.resolve().parent == tmp_path.resolve()
        shutil.rmtree(path)
        assert not path.exists()
        assert retrieve() == [item]
    finally:
        settings.cache_clear()


@pytest.fixture
def workspace_data(monkeypatch):
    rows = {}
    state = SimpleNamespace(connections=0, active=0, chunk_reads=[])

    @contextmanager
    def connect():
        state.connections += 1
        state.active += 1
        try:
            yield SimpleNamespace(cursor=lambda: nullcontext())
        finally:
            state.active -= 1

    def add(index: int) -> str:
        item_id = f"document:c{index:03}"
        rows[item_id] = {
            "id": item_id,
            "document_id": "document",
            "title": "押金约定",
            "section_label": "正文",
            "text": "押金为两个月租金。",
            "created_at": datetime(2026, 12, 8, tzinfo=UTC),
            "doc_type": "contract",
        }
        return item_id

    monkeypatch.setattr(workspace_docs, "connect", connect)
    monkeypatch.setattr(
        workspace_docs.documents, "workspace_chunk_ids", lambda *_: set(rows)
    )

    def read_chunks(_cursor, _workspace, ids):
        state.chunk_reads.append((vector_store._INDEX_LOCK._is_owned(), list(ids)))
        return [rows[item_id] for item_id in ids if item_id in rows]

    monkeypatch.setattr(workspace_docs.documents, "workspace_chunks", read_chunks)
    return rows, add, state


@pytest.mark.parametrize("fail_last_batch", [True, False])
def test_workspace_index_http_runs_unlocked_and_keeps_one_vector_space(
    fail_last_batch, tmp_path, monkeypatch, workspace_data
):
    rows, add, state = workspace_data
    for i in range(130):
        add(i)
    removed_id = next(iter(rows))
    embedding_batches = []
    reranks = []

    def provider(request):
        assert not vector_store._INDEX_LOCK._is_owned()
        assert state.active == 0
        payload = json.loads(request.content)
        if request.url.path == "/rerank":
            reranks.append(payload["documents"])
            return httpx.Response(
                200, json={"results": [{"index": 0, "relevance_score": 1}]}
            )
        batch = payload["input"]
        embedding_batches.append(len(batch))
        if fail_last_batch and len(embedding_batches) == 5:
            return httpx.Response(503)
        if not fail_last_batch and len(embedding_batches) == 1:
            del rows[removed_id]
        return httpx.Response(
            200, json={"data": [{"embedding": [1.0, 0.0]} for _ in batch]}
        )

    embeddings = EmbeddingClient(
        RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="siliconflow",
            embedding_model=BGE_MODEL,
            embedding_api_key=SecretStr("test-key"),
            embedding_url="https://test.invalid/embeddings",
            rerank_url="https://test.invalid/rerank",
            rerank_enabled=True,
            rerank_skip_margin=1,
        )
    )
    monkeypatch.setattr(
        embeddings,
        "_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(provider)),
    )
    monkeypatch.setattr(workspace_docs, "get_embedding_client", lambda: embeddings)
    path = str(tmp_path / "chroma")
    query = ([1.0, 0.0], ONLINE_SPACE)
    telemetry = {}
    hits = workspace_docs.query_workspace_documents(
        QUESTION, "default", path, query=query, telemetry=telemetry
    )
    assert len(hits) == 4 and all(item.id in rows for item in hits)
    assert embedding_batches == [32, 32, 32, 32, 2]
    assert state.connections == (5 if fail_last_batch else 4)
    assert telemetry == {
        "retrieval_mode": "hybrid_rrf",
        "embedding_backend": "local" if fail_last_batch else "siliconflow",
        "reranked": not fail_last_batch,
    }
    assert len(reranks) == int(not fail_last_batch)
    with vector_store.index_client(path) as client:
        online = client.get_collection(
            workspace_docs.collection_name("default", ONLINE_SPACE),
            embedding_function=None,
        )
        if fail_last_batch:
            assert online.count() == 0
            local = client.get_collection(
                workspace_docs.collection_name("default"), embedding_function=None
            )
            assert local.metadata["dimensions"] == LOCAL_DIMENSIONS
            assert set(local.get(include=[])["ids"]) == rows.keys()
        else:
            assert set(online.get(include=[])["ids"]) == rows.keys()

    state.connections = 0
    state.chunk_reads.clear()
    warm_query = (local_embed(QUESTION), LOCAL_SPACE) if fail_last_batch else query
    hits = workspace_docs.query_workspace_documents(
        QUESTION, "default", path, query=warm_query
    )
    assert len(hits) == 4
    assert state.chunk_reads == [(False, [item.id for item in hits])]
    assert state.connections == 2
    assert embedding_batches == [32, 32, 32, 32, 2]


def test_workspace_query_filters_chunk_deleted_during_rerank(
    tmp_path, monkeypatch, workspace_data
):
    rows, add, state = workspace_data
    ids = [add(i) for i in range(5)]
    for i, item_id in enumerate(ids):
        rows[item_id]["text"] += f"  第 {i} 条。"
    texts = [rows[item_id]["text"] for item_id in ids]
    ranked = [ids[i] for i in (4, 2, 0, 3)]
    path = str(tmp_path / "chroma")
    with vector_store.index_client(path) as client:
        index = vector_store.open_vector_collection(
            client, workspace_docs.collection_name("default", ONLINE_SPACE), 2
        )
        index.upsert(ids=ids, documents=texts, embeddings=[[1.0, 0.0]] * len(ids))

    def rerank(question, candidates, *, top_n):
        assert (question, top_n) == (QUESTION, 5)
        assert state.active == 0 and not vector_store._INDEX_LOCK._is_owned()
        assert state.chunk_reads == []
        del rows[ranked[0]]
        return [(candidates.index(texts[ids.index(item_id)]), 1) for item_id in ranked]

    embeddings = SimpleNamespace(
        settings=SimpleNamespace(rerank_skip_margin=1), rerank=rerank
    )
    monkeypatch.setattr(workspace_docs, "get_embedding_client", lambda: embeddings)
    hits = workspace_docs.query_workspace_documents(
        QUESTION, "default", path, query=([1.0, 0.0], ONLINE_SPACE)
    )

    assert [item.id for item in hits] == ranked[1:]
    assert state.chunk_reads == [(False, ranked)]


def test_workspace_query_backfills_only_missing_legacy_text(tmp_path, workspace_data):
    rows, add, state = workspace_data
    current, legacy = add(0), add(1)
    path = str(tmp_path / "chroma")
    name = workspace_docs.collection_name("default")
    vector = local_embed(QUESTION)
    with vector_store.index_client(path) as client:
        index = vector_store.open_vector_collection(client, name, LOCAL_DIMENSIONS)
        index.upsert(
            ids=[current], embeddings=[vector], documents=[rows[current]["text"]]
        )
        index.upsert(ids=[legacy], embeddings=[vector])

    def retrieve():
        hits = workspace_docs.query_workspace_documents(
            QUESTION, "default", path, query=(vector, LOCAL_SPACE)
        )
        assert {item.id for item in hits} == {current, legacy}
        return [item.id for item in hits]

    first = retrieve()
    assert state.chunk_reads == [(True, [legacy]), (False, first)]
    state.chunk_reads.clear()
    second = retrieve()
    assert state.chunk_reads == [(False, second)]


def test_empty_workspace_skips_chroma_and_embedding(
    tmp_path, monkeypatch, workspace_data
):
    def unexpected(*_):
        pytest.fail("empty workspace must skip embedding and Chroma")

    _, _, state = workspace_data
    monkeypatch.setattr(vector_store, "index_client", unexpected)
    embeddings = get_embedding_client()
    monkeypatch.setattr(embeddings, "embed_texts", unexpected)
    telemetry = {}
    assert (
        workspace_docs.query_workspace_documents(
            QUESTION, "empty", str(tmp_path / "chroma"), telemetry=telemetry
        )
        == []
    )
    assert state.connections == 1 and telemetry == {}


@pytest.mark.parametrize(
    ("official_count", "private_count", "backend", "reranked"),
    [(5, 1, "mixed", True), (5, 0, "siliconflow", False), (0, 1, "local", True)],
)
def test_dual_retrieval_reuses_query_and_merges_telemetry(
    official_count, private_count, backend, reranked, monkeypatch
):
    official = [_evidence(f"official-{i}") for i in range(official_count)]
    private = [
        _evidence("document:c000").model_copy(update={"source_kind": "workspace_doc"})
    ][:private_count]
    shared_query = ([1.0, 0.0], ONLINE_SPACE)

    def get_official(*_, telemetry, **_options):
        telemetry.update(
            retrieval_mode="hybrid_rrf", embedding_backend="siliconflow", reranked=False
        )
        return official, shared_query

    def get_private(*_, query, telemetry, **_options):
        assert query is shared_query
        if private:
            telemetry.update(embedding_backend="local", reranked=True)
        return private

    monkeypatch.setattr(knowledge, "_retrieve_official", get_official)
    monkeypatch.setattr(workspace_docs, "query_workspace_documents", get_private)
    telemetry = {}
    assert (
        knowledge.retrieve_dual(
            QUESTION, "北京", AS_OF, workspace_id="default", telemetry=telemetry
        )
        == private + official[: 4 if private else 5]
    )
    assert telemetry == {
        "retrieval_mode": "hybrid_rrf",
        "embedding_backend": backend,
        "reranked": reranked,
    }


def test_workspace_cleanup_removes_only_its_current_and_legacy_collections(tmp_path):
    path = str(tmp_path / "chroma")
    remove = {
        workspace_docs.collection_name("default"),
        workspace_docs.collection_name("default", ONLINE_SPACE),
        "workspace-docs-v1-default",
    }
    keep = {
        workspace_docs.collection_name("default-v2-extra"),
        "workspace-docs-v1-extra",
    }
    with knowledge.index_client(path) as client:
        for name in remove | keep:
            vector_store.open_vector_collection(client, name, 2)

    workspace_docs.WorkspaceDocumentIndex("default", path).drop()

    with knowledge.index_client(path) as client:
        assert {collection.name for collection in client.list_collections()} == keep


def test_workspace_cleanup_honors_legacy_client_override(tmp_path, monkeypatch, caplog):
    calls = []

    def unavailable(path):
        calls.append(path)
        raise OSError

    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(tmp_path))
    monkeypatch.setattr(knowledge, "index_client", unavailable)
    settings.cache_clear()
    try:
        workspace_docs.drop_workspace_index("default")
    finally:
        settings.cache_clear()
    assert calls == [str(tmp_path)]
    assert "Workspace document index cleanup deferred (OSError)" in caplog.text
