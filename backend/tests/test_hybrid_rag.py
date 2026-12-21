import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from math import hypot

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db import get_database_settings
from app.integrations import embeddings, knowledge, workspace_docs
from app.integrations.embeddings import (
    BGE_MODEL,
    LOCAL_MODEL,
    LOCAL_SPACE,
    EmbeddingClient,
    RagEmbeddingSettings,
    get_embedding_client,
)
from app.integrations.hybrid_retrieval import bm25_rank, rrf_fuse
from app.integrations.model import settings as agent_settings
from app.main import app

AS_OF = date(2026, 6, 1)
KEY = "mock-siliconflow-secret"
SF_SPACE = "sf-baai-bge-m3"
QUESTION = "北京租房押金上限是多少？"
PROBE = "/api/system/rag/embedding/test"


@pytest.fixture(autouse=True)
def mock_http(monkeypatch):
    handler = None
    create_client = httpx.Client

    def dispatch(request):
        assert handler is not None, "An offline test attempted an outbound request"
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert request.url.host == "api.siliconflow.cn"
        assert request.method == "POST"
        return handler(request)

    def install(callback):
        nonlocal handler
        handler = callback

    monkeypatch.setattr(
        embeddings.httpx,
        "Client",
        lambda **kwargs: create_client(
            transport=httpx.MockTransport(dispatch), **kwargs
        ),
    )
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.setenv("RENT_RAG_EMBEDDING_API_KEY", "")
    monkeypatch.setenv("RENT_RAG_EMBEDDING_ENV_FILE", "")
    return install


def set_provider(monkeypatch, provider, key=""):
    monkeypatch.setenv("RENT_RAG_EMBEDDING_PROVIDER", provider)
    monkeypatch.setenv("RENT_RAG_EMBEDDING_API_KEY", key)
    embeddings.get_rag_settings.cache_clear()
    get_embedding_client.cache_clear()


def embedding_response(request, encode=lambda _: [2.0] + [0.0] * 1023):
    body = json.loads(request.content)
    assert request.url.path == "/v1/embeddings"
    assert body["model"] == BGE_MODEL
    assert 1 <= len(body["input"]) <= 32
    return httpx.Response(
        200,
        json={
            "data": [
                {"index": i, "embedding": encode(body["input"][i])}
                for i in reversed(range(len(body["input"])))
            ]
        },
    )


def test_api_key_sources_are_ordered_and_absent_from_status_and_probe(
    tmp_path, monkeypatch, mock_http
):
    secret_file = tmp_path / "private-provider-settings.env"
    secret_file.write_text(f"SILICONFLOW_API_KEY={KEY}\n", encoding="utf-8")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "process-key")
    monkeypatch.setenv("RENT_RAG_RERANK_ENABLED", "false")
    set_provider(monkeypatch, "auto")
    monkeypatch.setenv("RENT_RAG_EMBEDDING_ENV_FILE", str(secret_file))
    client = get_embedding_client()
    assert client.settings.embedding_api_key.get_secret_value() == KEY
    mock_http(embedding_response)
    for result in (client.status_info(), client.probe()):
        safe_json = result.model_dump_json()
        assert KEY not in safe_json
        assert secret_file.name not in safe_json
        assert result.dimensions == 1024

    with secret_file.open("a", encoding="utf-8") as file:
        file.write("RENT_RAG_EMBEDDING_API_KEY=preferred-key\n")
    assert (
        RagEmbeddingSettings().embedding_api_key.get_secret_value() == "preferred-key"
    )
    monkeypatch.setenv("RENT_RAG_EMBEDDING_ENV_FILE", "")
    assert RagEmbeddingSettings().embedding_api_key.get_secret_value() == "process-key"


def test_siliconflow_batches_normalize_and_keep_original_text_order(
    monkeypatch, mock_http
):
    set_provider(monkeypatch, "siliconflow", KEY)
    batch_lengths = []

    def handler(request):
        batch_lengths.append(len(json.loads(request.content)["input"]))
        return embedding_response(
            request, lambda text: [3.0, float(text)] + [0.0] * 1022
        )

    mock_http(handler)
    client = get_embedding_client()
    vectors, space = client.embed_texts(list(map(str, range(65))), batch_size=50)
    assert batch_lengths == [32, 32, 1]
    assert space == SF_SPACE
    assert all(
        len(vector) == 1024 and hypot(*vector) == pytest.approx(1) for vector in vectors
    )
    assert vectors[17][1] / vectors[17][0] == pytest.approx(17 / 3)
    assert client.last_dimensions == 1024 and client.last_error is None
    [local], local_space = client.embed_texts([QUESTION], allow_online=False)
    assert local_space == LOCAL_SPACE and local == knowledge.embed(QUESTION)
    assert batch_lengths == [32, 32, 1]


def test_official_chroma_spaces_switch_and_rebuild_on_changed_dimensions(
    tmp_path, monkeypatch, mock_http
):
    path = str(tmp_path / "chroma")
    options = {"path": path, "use_rerank": False}
    local = knowledge.retrieve(QUESTION, "北京", AS_OF, **options)
    assert local
    set_provider(monkeypatch, "siliconflow", KEY)
    mock_http(embedding_response)
    assert knowledge.retrieve(QUESTION, "北京", AS_OF, **options)

    def dimensions_by_space():
        with knowledge.index_client(path) as chroma:
            sizes = {}
            for collection in chroma.list_collections():
                index = chroma.get_collection(collection.name, embedding_function=None)
                actual = index.get(limit=1, include=["embeddings"])["embeddings"][0]
                assert index.metadata["dimensions"] == len(actual)
                sizes[collection.name.split("-v2-")[0]] = len(actual)
            return sizes

    assert dimensions_by_space() == {
        f"rental-{LOCAL_SPACE}": 2048,
        f"rental-{SF_SPACE}": 1024,
    }
    set_provider(monkeypatch, "local")
    assert knowledge.retrieve(QUESTION, "北京", AS_OF, **options) == local
    set_provider(monkeypatch, "siliconflow", KEY)
    mock_http(lambda request: embedding_response(request, lambda _: [1.0] * 768))
    assert knowledge.retrieve(QUESTION, "北京", AS_OF, **options)
    assert dimensions_by_space() == {
        f"rental-{LOCAL_SPACE}": 2048,
        f"rental-{SF_SPACE}": 768,
    }


@pytest.mark.parametrize(
    "failure", ["timeout", "http_503", "invalid_response", "dimension_mismatch"]
)
def test_embedding_cooldown_safely_falls_back_and_allows_recovery(
    failure, monkeypatch, mock_http, caplog
):
    set_provider(monkeypatch, "siliconflow", KEY)
    now = [100.0]
    monkeypatch.setattr(embeddings, "monotonic", lambda: now[0])
    requests = []

    def handler(request):
        requests.append(request)
        if now[0] >= 160:
            return embedding_response(request)
        if failure == "timeout":
            raise httpx.ReadTimeout(KEY, request=request)
        if failure == "http_503":
            return httpx.Response(503, text=KEY)
        if failure == "invalid_response":
            return httpx.Response(200, text=KEY)
        return embedding_response(
            request, lambda text: [1.0] * (1024 if text == QUESTION else 2)
        )

    mock_http(handler)
    client = get_embedding_client()
    inputs = [QUESTION, "室内维修"]
    expected = [knowledge.embed(text) for text in inputs], LOCAL_SPACE
    with caplog.at_level(logging.WARNING):
        assert client.embed_texts(inputs) == expected
    assert KEY not in caplog.text
    assert client.last_error == failure
    status = client.status_info()
    assert status.fallback_reason == "cooldown" and status.cooldown_active
    assert status.active_backend == "local" and status.dimensions == 2048
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(client.embed_texts, [inputs] * 4)) == [expected] * 4
    assert client.rerank(QUESTION, inputs) is None
    assert len(requests) == 1
    now[0] = 160.0
    assert client.embed_texts(inputs)[1] == SF_SPACE
    assert client.last_error is None and client.status_info().fallback_reason is None
    assert len(requests) == 2


def test_official_index_timeout_after_successful_query_uses_local_space(
    tmp_path, monkeypatch, mock_http
):
    set_provider(monkeypatch, "siliconflow", KEY)

    def handler(request):
        if json.loads(request.content)["input"] == [QUESTION]:
            return embedding_response(request)
        return httpx.Response(503)

    mock_http(handler)
    telemetry = {}
    path = str(tmp_path / "chroma")
    hits = knowledge.retrieve(QUESTION, "北京", AS_OF, path=path, telemetry=telemetry)
    assert any(item.id == "beijing-36-deposit" for item in hits)
    assert telemetry == {
        "retrieval_mode": "hybrid_rrf",
        "embedding_backend": "local",
        "reranked": False,
    }
    with knowledge.index_client(path) as chroma:
        indexes = [
            chroma.get_collection(row.name, embedding_function=None)
            for row in chroma.list_collections()
        ]
        assert {row.metadata["dimensions"]: row.count() for row in indexes} == {
            1024: 0,
            2048: len(knowledge.evidence()),
        }


def test_bm25_and_rrf_rank_chinese_legal_terms_and_ascii():
    items = [
        ("lease", "住房租赁合同的押金与租期"),
        ("priority", "优先承租权是承租人在同等条件下优先续租的权利"),
        ("pdf", "PDF 合同归档"),
    ]
    assert bm25_rank("优先承租权", items)[0] == "priority"
    assert bm25_rank("pdf", items) == ["pdf"]
    assert bm25_rank("日照", items) == []
    assert rrf_fuse([["lease", "priority"], ["priority", "pdf"]]) == [
        ("priority", pytest.approx(1 / 61 + 1 / 62)),
        ("lease", pytest.approx(1 / 61)),
        ("pdf", pytest.approx(1 / 62)),
    ]


@pytest.fixture
def ranking_corpus(tmp_path, monkeypatch):
    corpus_path = tmp_path / "ranking-corpus.json"
    corpus = {
        "sources": {
            "national": {
                "title": "现行规则",
                "region": "全国",
                "effective": "2022-01-01",
            },
            "other": {"title": "异地规则", "region": "上海", "effective": "2022-01-01"},
            "future": {
                "title": "未来规则",
                "region": "全国",
                "effective": "2027-01-01",
            },
        },
        "passages": [
            {"id": "exact", "source": "national", "text": "合同备案需要双方签署。"},
            {"id": "semantic", "source": "national", "text": "出租人应及时维修线路。"},
            *[
                {
                    "id": f"noise-{i:02}",
                    "source": "national",
                    "text": f"楼层采光编号 {i}。",
                }
                for i in range(12)
            ],
            {"id": "other-region", "source": "other", "text": "合同备案。"},
            {"id": "future-rule", "source": "future", "text": "合同备案。"},
        ],
    }
    for passage in corpus["passages"]:
        passage.update(article="第一条", topics=[])
    corpus_path.write_text(json.dumps(corpus), encoding="utf-8")
    monkeypatch.setattr(knowledge, "CORPUS", corpus_path)
    return str(tmp_path / "chroma")


def test_hybrid_retains_exact_and_semantic_evidence_with_confidence_gating(
    monkeypatch, mock_http, ranking_corpus
):
    set_provider(monkeypatch, "siliconflow", KEY)
    exact_question = "合同备案"
    paraphrase = "电闸坏了谁来弄？"
    rewrites = []

    def encode(text):
        if "维修线路" in text or text in (paraphrase, exact_question):
            base = [1.0, 0.0, 0.0]
        elif "合同备案" in text:
            base = [0.0, 0.0, 1.0]
        else:
            base = [0.5, 1.0, 0.0]
        return base + [0.0] * 1021

    def handler(request):
        if request.url.path == "/v1/embeddings":
            return embedding_response(request, encode)
        assert request.url.path == "/v1/rerank"
        body = json.loads(request.content)
        rewrites.append(body["query"])
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert len(body["documents"]) == 8 and body["top_n"] == 5
        assert "合同备案需要双方签署。" in body["documents"]
        assert "合同备案。" not in body["documents"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "index": body["documents"].index("出租人应及时维修线路。"),
                        "relevance_score": 0.1,
                    },
                    {
                        "index": body["documents"].index("合同备案需要双方签署。"),
                        "relevance_score": 0.99,
                    },
                ]
            },
        )

    mock_http(handler)
    options = {"region": "北京", "as_of": AS_OF, "path": ranking_corpus}
    dense = knowledge.retrieve(exact_question, hybrid=False, **options)
    assert "exact" not in {item.id for item in dense}
    telemetry = {}
    hybrid = knowledge.retrieve(exact_question, telemetry=telemetry, **options)
    assert hybrid[0].id == "exact"
    assert telemetry == {
        "retrieval_mode": "hybrid_rrf",
        "embedding_backend": "siliconflow",
        "reranked": True,
    }
    assert rewrites == [exact_question]

    # One clear leader in both lists grows the relative gap beyond 0.025.
    paraphrase_with_term = f"{paraphrase}维修"

    def with_clear_match(request):
        return embedding_response(
            request,
            lambda text: encode(paraphrase if text == paraphrase_with_term else text),
        )

    mock_http(with_clear_match)
    hybrid = knowledge.retrieve(paraphrase_with_term, telemetry=telemetry, **options)
    assert hybrid[0].id == "semantic" and not telemetry["reranked"]
    # No lexical overlap is needed for the mock semantic vector to retrieve the clause.
    assert (
        knowledge.retrieve(paraphrase, use_rerank=False, **options)[0].id == "semantic"
    )


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(tmp_path / "workspaces.sqlite"))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "true")
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(tmp_path / "chroma"))
    get_database_settings.cache_clear()
    agent_settings.cache_clear()
    with TestClient(app) as client:
        yield client
    agent_settings.cache_clear()


def test_workspace_indexes_follow_query_space_and_delete_from_all_spaces(
    api_client, monkeypatch, mock_http
):
    ws = api_client.post("/api/workspaces", json={"name": "租赁合同"}).json()["id"]
    ws_url = f"/api/workspaces/{ws}"
    docs_url = f"{ws_url}/documents"
    path = agent_settings().chroma_path

    def paste(title, content):
        response = api_client.post(
            f"{docs_url}/text",
            json={"title": title, "doc_type": "contract", "content": content},
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    first = paste("合同约定", "本合同押金为两个月租金。")
    second = paste("维修约定", "出租人负责维修电器。")
    set_provider(monkeypatch, "siliconflow", KEY)

    def embed_workspace_terms(text):
        # Distinct vectors keep the expected top hit independent of tied distances and UUID order.
        return ([1.0, 0.0] if "押金" in text else [0.0, 1.0]) + [0.0] * 1022

    mock_http(lambda request: embedding_response(request, embed_workspace_terms))
    telemetry = {}
    hits = knowledge.retrieve_dual(
        QUESTION,
        "北京",
        AS_OF,
        workspace_id=ws,
        path=path,
        use_rerank=False,
        telemetry=telemetry,
    )
    assert hits[0].document_id == first
    assert telemetry["embedding_backend"] == "siliconflow"
    names = [
        workspace_docs.collection_name(ws, space) for space in (LOCAL_SPACE, SF_SPACE)
    ]
    with knowledge.index_client(path) as chroma:
        for name, dimensions in zip(names, (2048, 1024), strict=True):
            index = chroma.get_collection(name, embedding_function=None)
            assert index.metadata["dimensions"] == dimensions
            assert index.count() == 2

    set_provider(monkeypatch, "local")
    session_id = api_client.post(f"{ws_url}/sessions").json()["id"]
    session_url = f"{ws_url}/sessions/{session_id}"
    response = api_client.post(
        f"{session_url}/turns/stream", json={"request_id": "b" * 32, "text": QUESTION}
    )
    assert response.status_code == 200, response.text
    [turn] = api_client.get(session_url).json()["turns"]
    trace = turn["trace"]["result"]
    assert f"{first}:c000" in trace["retrieved_ids"]
    assert trace["retrieval_mode"] == "hybrid_rrf"
    assert trace["embedding_backend"] == "local" and not trace["reranked"]
    assert api_client.delete(f"{docs_url}/{first}").status_code == 200
    with knowledge.index_client(path) as chroma:
        for name in names:
            assert chroma.get_collection(name, embedding_function=None).get(include=[])[
                "ids"
            ] == [f"{second}:c000"]
    assert api_client.delete(ws_url).status_code == 200
    with knowledge.index_client(path) as chroma:
        assert not set(names) & {item.name for item in chroma.list_collections()}


@pytest.mark.parametrize(
    ("provider", "key", "expected"),
    [
        ("local", KEY, "local_fallback"),
        ("auto", "", "unconfigured"),
        ("siliconflow", "", "unconfigured"),
    ],
)
def test_probe_offline_statuses(api_client, monkeypatch, provider, key, expected):
    set_provider(monkeypatch, provider, key)
    inventory = api_client.get("/api/system/integrations")
    assert inventory.status_code == 200
    assert inventory.headers["Cache-Control"] == "no-store"
    assert inventory.json()["rag_engine"] == {
        "configured_provider": provider,
        "active_backend": "local",
        "embedding_model": LOCAL_MODEL,
        "dimensions": 2048,
        "hybrid_bm25_rrf": True,
        "rerank_enabled": False,
        "rerank_model": "BAAI/bge-reranker-v2-m3",
        "cooldown_active": False,
        "fallback_reason": "configured_local"
        if provider == "local"
        else "missing_api_key",
    }
    response = api_client.post(PROBE)
    assert (
        response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    )
    result = response.json()
    assert result["status"] == expected and result["provider"] == "local"
    assert result["embedding_model"] == LOCAL_MODEL and result["dimensions"] == 2048
    assert result["embedding_latency_ms"] == 0 and not result["rerank_enabled"]
    assert result["rerank_ok"] is None and result["rerank_latency_ms"] is None
    assert "RENT_RAG_EMBEDDING_PROVIDER=siliconflow" in result["message"]
    assert "SILICONFLOW_API_KEY" in result["message"]
    assert "RENT_RAG_EMBEDDING_ENV_FILE" in result["message"]
    assert KEY not in response.text and KEY not in inventory.text


@pytest.mark.parametrize("failure", [None, "embedding", "rerank"])
def test_online_probe_api_reports_full_partial_and_failed_service(
    failure, api_client, tmp_path, monkeypatch, mock_http, caplog
):
    secret_file = tmp_path / "probe-sensitive-location.env"
    secret_file.write_text(f"SILICONFLOW_API_KEY={KEY}", encoding="utf-8")
    set_provider(monkeypatch, "siliconflow")
    monkeypatch.setenv("RENT_RAG_EMBEDDING_ENV_FILE", str(secret_file))
    called = []

    def handler(request):
        operation = request.url.path.removeprefix("/v1/")
        called.append(operation)
        if operation == "embeddings":
            assert len(json.loads(request.content)["input"]) == 1
            if failure == "embedding":
                return httpx.Response(503, text=f"{KEY} {secret_file}")
            return embedding_response(request)
        options = json.loads(request.content)
        assert (
            operation == "rerank"
            and len(options["documents"]) == 2
            and options["top_n"] == 2
        )
        if failure == "rerank":
            return httpx.Response(
                200, json={"results": [{"index": 2, "relevance_score": 0.5}]}
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.9},
                    {"index": 1, "relevance_score": 0.1},
                ]
            },
        )

    mock_http(handler)
    inventory = api_client.get("/api/system/integrations")
    assert called == []
    assert inventory.json()["rag_engine"]["embedding_model"] == BGE_MODEL
    with caplog.at_level(logging.WARNING):
        response = api_client.post(PROBE)
    assert (
        response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    )
    result = response.json()
    assert (
        result["provider"] == "siliconflow" and result["embedding_model"] == BGE_MODEL
    )
    assert result["embedding_latency_ms"] >= 0
    assert called == ["embeddings", "rerank"]
    assert (
        result["rerank_ok"] is (failure != "rerank")
        and result["rerank_latency_ms"] >= 0
    )
    if failure == "embedding":
        assert result["status"] == "error" and result["dimensions"] == 0
        assert (
            api_client.get("/api/system/integrations").json()["rag_engine"][
                "fallback_reason"
            ]
            == "cooldown"
        )
    else:
        assert result["status"] == "ok" and result["dimensions"] == 1024
    for content in (response.text, inventory.text, caplog.text):
        assert KEY not in content and secret_file.name not in content


def test_rerank_failure_keeps_embedding_service_available(monkeypatch, mock_http):
    set_provider(monkeypatch, "siliconflow", KEY)
    mock_http(
        lambda request: (
            httpx.Response(503)
            if request.url.path == "/v1/rerank"
            else embedding_response(request)
        )
    )
    client = EmbeddingClient(RagEmbeddingSettings())
    assert client.rerank(QUESTION, ["押金", "合同"]) is None
    assert client.status_info().active_backend == "siliconflow"
    assert client.embed_texts([QUESTION])[1] == SF_SPACE
