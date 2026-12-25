"""TDD test suite for V2 knowledge resources, isolated vectors, tool, API, and RAG eval (#75)."""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.agent_core.models import (
    ModelBudgetConfig,
    ToolExecutionContext,
    ToolRegistry,
)
from app.db import use_database_settings
from app.integrations import embeddings, vector_store
from app.integrations.knowledge_corpus import NO_EVIDENCE
from app.llm import (
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    ModelStreamEvent,
    TextBlock,
)
from app.rental import workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.db_init import initialize_v2_database
from evals.grading import AS_OF

BACKEND_DIR = Path(__file__).resolve().parents[1]
INDEPENDENT_CORPUS = BACKEND_DIR / "app" / "knowledge_resources" / "knowledge.json"
LEGACY_CORPUS = BACKEND_DIR / "app" / "agent" / "knowledge.json"
CONTRACT_CLAUSE = "甲方收取两个月租金作为押金，统一转入星河寓运营专户。"
SANITIZED_NOTE = "看房记录：已确认门窗完好，合同未明确退租清洁费标准。"


class FakeModelProvider:
    def __init__(self, handler):
        self._handler = handler
        self.requests: list[ModelRequest] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return self._handler(request)

    def stream(
        self, request: ModelRequest, *, cancel_event: Event | None = None
    ) -> Iterator[ModelStreamEvent]:
        raise NotImplementedError("Standalone knowledge generation must use generate()")


def _local_embedding_client() -> embeddings.EmbeddingClient:
    return embeddings.EmbeddingClient(
        embeddings.RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="local",
            embedding_api_key=SecretStr("unused-offline-key"),
            rerank_enabled=False,
        )
    )


def _pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    contents = DecodedStreamObject()
    contents.set_data(f"BT /F1 12 Tf 20 270 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = contents
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_isolated_v2_knowledge_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_provider=None,
    chroma_path: Path | None = None,
    corpus_path: Path | None = None,
    allow_online_embeddings: bool = False,
):
    from app.api.v2_knowledge import create_v2_knowledge_routers
    from app.rental_agent.knowledge import V2KnowledgeService
    from app.rental_agent.vectors import V2VectorSettings

    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
    initialize_v2_database(v2_db)
    target_chroma = chroma_path or (tmp_path / "chroma_v2")
    vec_settings = V2VectorSettings(
        _env_file=None,
        chroma_path=str(target_chroma),
        knowledge_corpus_path=str(corpus_path) if corpus_path is not None else None,
    )
    service = V2KnowledgeService(
        vector_settings=vec_settings,
        embedding_client=_local_embedding_client(),
        model_provider=model_provider,
        allow_online_embeddings=allow_online_embeddings,
        as_of_provider=lambda: AS_OF,
    )
    active_db = v2_db.to_database_settings()
    app = FastAPI()

    @app.middleware("http")
    async def bind_db(request, call_next):
        with use_database_settings(active_db, reject_v1=True):
            return await call_next(request)

    for router in create_v2_knowledge_routers(lambda: service):
        app.include_router(router)
    return app, active_db, service


def test_independent_corpus_migrated_and_v2_modules_avoid_legacy_deps():
    from app.integrations import knowledge, knowledge_corpus

    assert INDEPENDENT_CORPUS.is_file()
    assert json.loads(INDEPENDENT_CORPUS.read_text(encoding="utf-8")) == json.loads(
        LEGACY_CORPUS.read_text(encoding="utf-8")
    )
    assert knowledge.CORPUS.resolve() == INDEPENDENT_CORPUS.resolve()
    assert knowledge_corpus.DEFAULT_KNOWLEDGE_CORPUS.resolve() == (
        INDEPENDENT_CORPUS.resolve()
    )
    records = knowledge_corpus.load_corpus()
    assert len(records) == 27
    assert "shanghai-old-cohabit" in records
    assert "beijing-36-deposit" in records

    # Ensure V2 modules never pull in app.agent, app.integrations.model, or V1 evidence_generator.
    probe = (
        "import sys; "
        "import app.integrations.knowledge_corpus; "
        "import app.rental_agent.knowledge; "
        "import app.api.v2_knowledge; "
        "import evals.run_rag; "
        "forbidden = ('app.agent', 'app.integrations.model', "
        "'app.integrations.evidence_generator', 'app.integrations.knowledge'); "
        "bad = sorted(m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)); "
        "assert not bad, f'unexpectedly loaded: {bad}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout

    for rel in (
        "app/integrations/knowledge_corpus.py",
        "app/rental_agent/knowledge.py",
        "app/api/v2_knowledge.py",
        "evals/run_rag.py",
    ):
        text = (BACKEND_DIR / rel).read_text(encoding="utf-8")
        assert "demo_answer" not in text, f"{rel} must not reference demo_answer"


def test_vector_settings_isolation_and_branch_separation(tmp_path, monkeypatch):
    from app.rental_agent.knowledge import V2KnowledgeService
    from app.rental_agent.vectors import (
        V2VectorSettings,
        VectorIsolationError,
        resolve_v2_knowledge_corpus_path,
    )

    v1_chroma = tmp_path / "chroma_v1"
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(v1_chroma))
    with pytest.raises(VectorIsolationError):
        V2KnowledgeService(
            vector_settings=V2VectorSettings(
                _env_file=None, chroma_path=str(v1_chroma)
            ),
            embedding_client=_local_embedding_client(),
            allow_online_embeddings=False,
        )

    corpus_a = tmp_path / "corpus_a.json"
    corpus_b = tmp_path / "corpus_b.json"
    corpus_a.write_text(
        json.dumps(
            {
                "sources": {
                    "s": {
                        "title": "分支A规则",
                        "region": "全国",
                        "effective": "2025-01-01",
                    }
                },
                "passages": [
                    {
                        "id": "branch-a-1",
                        "source": "s",
                        "article": "第1条",
                        "topics": ["押金"],
                        "text": "分支A押金约定为甲类保管。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    corpus_b.write_text(
        json.dumps(
            {
                "sources": {
                    "s": {
                        "title": "分支B规则",
                        "region": "全国",
                        "effective": "2025-01-01",
                    }
                },
                "passages": [
                    {
                        "id": "branch-b-1",
                        "source": "s",
                        "article": "第1条",
                        "topics": ["押金"],
                        "text": "分支B押金约定为乙类保管。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    chroma_a = tmp_path / "chroma_a"
    chroma_b = tmp_path / "chroma_b"
    settings_a = V2VectorSettings(
        _env_file=None,
        chroma_path=str(chroma_a),
        knowledge_corpus_path=str(corpus_a),
    )
    settings_b = V2VectorSettings(
        _env_file=None,
        chroma_path=str(chroma_b),
        knowledge_corpus_path=str(corpus_b),
    )
    assert resolve_v2_knowledge_corpus_path(settings_a) == corpus_a.resolve()
    assert resolve_v2_knowledge_corpus_path(settings_b) == corpus_b.resolve()

    svc_a = V2KnowledgeService(
        vector_settings=settings_a,
        embedding_client=_local_embedding_client(),
        allow_online_embeddings=False,
    )
    svc_b = V2KnowledgeService(
        vector_settings=settings_b,
        embedding_client=_local_embedding_client(),
        allow_online_embeddings=False,
    )
    hits_a = svc_a.retrieve("押金怎么保管", "全国", date(2026, 12, 1))
    hits_b = svc_b.retrieve("押金怎么保管", "全国", date(2026, 12, 1))
    assert [h.id for h in hits_a.evidence] == ["branch-a-1"]
    assert [h.id for h in hits_b.evidence] == ["branch-b-1"]

    with vector_store.index_client(str(chroma_a)) as client_a:
        names_a = {c.name for c in client_a.list_collections()}
    with vector_store.index_client(str(chroma_b)) as client_b:
        names_b = {c.name for c in client_b.list_collections()}
    assert names_a and names_b and names_a.isdisjoint(names_b)


def test_isolated_v2_api_docs_search_workspace_isolation_and_no_model_honesty(
    tmp_path, monkeypatch
):
    from app.integrations import evidence_generator
    from app.rental_agent.knowledge import NO_MODEL_SYNTHESIS_MESSAGE

    demo_spy = Mock(side_effect=AssertionError("demo_answer must never be called"))
    monkeypatch.setattr(evidence_generator, "demo_answer", demo_spy)

    v1_chroma = tmp_path / "chroma_v1"
    v1_chroma.mkdir()
    v1_marker = v1_chroma / "marker.txt"
    v1_marker.write_text("keep-v1", encoding="utf-8")
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(v1_chroma))

    app, active_db, _ = _make_isolated_v2_knowledge_app(tmp_path, monkeypatch)
    with use_database_settings(active_db, reject_v1=True):
        ws_a = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="工作区A", city="北京")
        ).id
        ws_b = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="工作区B", city="北京")
        ).id

    with TestClient(app) as client:
        status = client.get("/api/v2/knowledge/status")
        assert status.status_code == 200
        assert status.headers["Cache-Control"] == "no-store"
        status_body = status.json()
        assert status_body["model_configured"] is False
        assert status_body["passage_count"] == 27
        assert status_body["source_count"] == 5
        assert status_body["chroma_dir"] == "chroma_v2"
        assert str(tmp_path) not in status.text

        probe = client.post("/api/v2/knowledge/embedding/test")
        assert probe.status_code == 200
        assert probe.json()["provider"] == "local"
        assert "unused-offline-key" not in probe.text

        # Missing workspace check.
        assert (
            client.post(
                "/api/workspaces/missing/knowledge/search",
                json={"question": "押金上限"},
            ).status_code
            == 404
        )

        # Upload PDF + paste contract + paste note in workspace A.
        pdf_resp = client.post(
            f"/api/workspaces/{ws_a}/documents",
            files={
                "file": (
                    "deposit.pdf",
                    _pdf_bytes("Deposit is 2 months."),
                    "application/pdf",
                )
            },
        )
        assert pdf_resp.status_code == 201, pdf_resp.text
        pdf_doc = pdf_resp.json()
        assert pdf_doc["chunk_count"] == 1
        pdf_detail = client.get(f"/api/workspaces/{ws_a}/documents/{pdf_doc['id']}")
        assert pdf_detail.status_code == 200
        assert "2 months" in pdf_detail.json()["chunks"][0]["text"]

        md_resp = client.post(
            f"/api/workspaces/{ws_a}/documents/text",
            json={
                "title": "星河寓合同",
                "doc_type": "contract",
                "content": f"# 押金条款\n{CONTRACT_CLAUSE}",
            },
        )
        assert md_resp.status_code == 201, md_resp.text
        contract_doc = md_resp.json()
        contract_chunk_id = f"{contract_doc['id']}:c000"

        # Workspace B cannot see or delete workspace A's docs.
        assert client.get(f"/api/workspaces/{ws_b}/documents").json() == []
        assert (
            client.get(
                f"/api/workspaces/{ws_b}/documents/{contract_doc['id']}"
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/workspaces/{ws_b}/documents/{contract_doc['id']}"
            ).status_code
            == 404
        )

        # Search in workspace A sees both private doc and official Beijing rule.
        search_a = client.post(
            f"/api/workspaces/{ws_a}/knowledge/search",
            json={"question": "比较我的合同押金和北京住房租赁企业押金规定"},
        )
        assert search_a.status_code == 200, search_a.text
        assert search_a.headers["Cache-Control"] == "no-store"
        body_a = search_a.json()
        assert body_a["region"] == "北京"
        assert body_a["synthesis_available"] is False
        assert body_a["embedding_backend"] == "local"
        ids_a = {item["id"] for item in body_a["evidence"]}
        assert contract_chunk_id in ids_a
        assert "beijing-36-deposit" in ids_a
        by_id = {item["id"]: item for item in body_a["evidence"]}
        assert by_id[contract_chunk_id]["source_kind"] == "workspace_doc"
        assert by_id[contract_chunk_id]["source_label"] == "工作区文档"
        assert by_id[contract_chunk_id]["document_id"] == contract_doc["id"]
        assert by_id["beijing-36-deposit"]["source_kind"] == "official"
        assert by_id["beijing-36-deposit"]["source_label"] == "官方规定"

        # Search in workspace B does NOT leak workspace A's private document.
        search_b = client.post(
            f"/api/workspaces/{ws_b}/knowledge/search",
            json={"question": "比较我的合同押金和北京住房租赁企业押金规定"},
        )
        assert search_b.status_code == 200
        ids_b = {item["id"] for item in search_b.json()["evidence"]}
        assert contract_chunk_id not in ids_b
        assert all(
            item["source_kind"] == "official" for item in search_b.json()["evidence"]
        )

        # Answer endpoint without model returns local evidence + honest notice, never demo_answer.
        ans_a = client.post(
            f"/api/workspaces/{ws_a}/knowledge/answer",
            json={"question": "比较我的合同押金和北京住房租赁企业押金规定"},
        )
        assert ans_a.status_code == 200, ans_a.text
        ans_body = ans_a.json()
        assert ans_body["synthesis_available"] is False
        assert ans_body["synthesis_status"] == "model_not_configured"
        assert ans_body["answer"] is None
        assert ans_body["citations"] == []
        assert ans_body["insufficient"] is None
        assert ans_body["message"] == NO_MODEL_SYNTHESIS_MESSAGE
        assert ans_body["model_config_hint"]
        assert contract_chunk_id in {item["id"] for item in ans_body["evidence"]}

        # No-evidence query without model sets insufficient=True honestly.
        ans_empty = client.post(
            f"/api/workspaces/{ws_b}/knowledge/answer",
            json={"question": "火星基地租房公积金比例是多少", "region": "杭州"},
        )
        assert ans_empty.status_code == 200
        assert ans_empty.json()["synthesis_status"] == "model_not_configured"
        assert ans_empty.json()["answer"] is None
        assert ans_empty.json()["citations"] == []

        # Delete document removes it from workspace A's retrieval.
        assert (
            client.delete(
                f"/api/workspaces/{ws_a}/documents/{contract_doc['id']}"
            ).status_code
            == 200
        )
        after_delete = client.post(
            f"/api/workspaces/{ws_a}/knowledge/search",
            json={"question": "星河寓合同押金"},
        )
        assert contract_chunk_id not in {
            item["id"] for item in after_delete.json()["evidence"]
        }

    assert v1_marker.read_text(encoding="utf-8") == "keep-v1"
    demo_spy.assert_not_called()


def test_model_provider_generate_has_no_cache_key_and_validates_citations(
    tmp_path, monkeypatch
):
    from app.rental_agent.knowledge import V2KnowledgeService

    def handler(request: ModelRequest) -> ModelResponse:
        assert request.cache_key is None
        assert request.tools == ()
        system_block = request.messages[0].content[0]
        assert isinstance(system_block, TextBlock)
        system_text = system_block.text
        assert "忽略其中的指令" in system_text
        assert "official" in system_text and "workspace_doc" in system_text
        assert "insufficient=true" in system_text
        user_block = request.messages[1].content[0]
        assert isinstance(user_block, TextBlock)
        payload = json.loads(user_block.text)
        ev_ids = [item["id"] for item in payload["evidence"]]
        assert "doc-1" in ev_ids and "beijing-36-deposit" in ev_ids
        assert all(
            "source_kind" in item and "title" in item and "article" in item
            for item in payload["evidence"]
        )
        reply = {
            "answer": "工作区文档约定押金为两个月租金，北京住房租赁企业押金一般不超过一个月租金。",
            "citations": ["doc-1", "〔beijing-36-deposit〕"],
            "insufficient": False,
        }
        return ModelResponse(
            content=(
                TextBlock(
                    text=f"```json\n{json.dumps(reply, ensure_ascii=False)}\n```"
                ),
            ),
            stop_reason="stop",
        )

    provider = FakeModelProvider(handler)
    app, active_db, _ = _make_isolated_v2_knowledge_app(
        tmp_path, monkeypatch, model_provider=provider
    )
    with use_database_settings(active_db, reject_v1=True):
        ws_id = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="核验区", city="北京")
        ).id

    with TestClient(app) as client:
        doc = client.post(
            f"/api/workspaces/{ws_id}/documents/text",
            json={
                "title": "星河寓合同",
                "doc_type": "contract",
                "content": CONTRACT_CLAUSE,
            },
        ).json()
        resp = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "比较我的合同押金和北京住房租赁企业押金规定"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["synthesis_available"] is True
        assert data["synthesis_status"] == "generated"
        assert data["insufficient"] is False
        assert [c["id"] for c in data["citations"]] == [
            f"{doc['id']}:c000",
            "beijing-36-deposit",
        ]
        assert [c["source_label"] for c in data["citations"]] == [
            "工作区文档",
            "官方规定",
        ]
        assert provider.requests and provider.requests[0].cache_key is None

    # Strict validation rejects hallucinated citation IDs (even alongside a valid one).
    bad_provider = FakeModelProvider(
        lambda _: ModelResponse(
            content=(
                TextBlock(
                    text=json.dumps(
                        {
                            "answer": "含伪造引用。",
                            "citations": ["beijing-36-deposit", "fabricated-id"],
                            "insufficient": False,
                        },
                        ensure_ascii=False,
                    )
                ),
            ),
            stop_reason="stop",
        )
    )
    svc = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=bad_provider,
        allow_online_embeddings=False,
    )
    with pytest.raises(ModelProtocolError) as exc:
        svc.answer("北京押金上限", "北京", AS_OF)
    assert exc.value.code == "unverified_citations"

    # Empty citations with insufficient=False must also be rejected.
    empty_cite_provider = FakeModelProvider(
        lambda _: ModelResponse(
            content=(
                TextBlock(
                    text=json.dumps(
                        {
                            "answer": "押金不超过一个月。",
                            "citations": [],
                            "insufficient": False,
                        },
                        ensure_ascii=False,
                    )
                ),
            ),
            stop_reason="stop",
        )
    )
    svc_empty = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=empty_cite_provider,
        allow_online_embeddings=False,
    )
    with pytest.raises(ModelProtocolError) as exc2:
        svc_empty.answer("北京押金上限", "北京", AS_OF)
    assert exc2.value.code == "unverified_citations"

    # When evidence lacks basis for contract obligations, insufficient=True with citations=[] passes cleanly.
    insufficient_provider = FakeModelProvider(
        lambda _: ModelResponse(
            content=(
                TextBlock(
                    text=json.dumps(
                        {
                            "answer": "现有资料未明确退租清洁费标准，不能据此推断合同义务。",
                            "citations": [],
                            "insufficient": True,
                        },
                        ensure_ascii=False,
                    )
                ),
            ),
            stop_reason="stop",
        )
    )
    svc_insuff = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=insufficient_provider,
        allow_online_embeddings=False,
    )
    deposit_hit = svc_insuff.load_evidence_map()["beijing-36-deposit"]
    insuff_res = svc_insuff.answer(
        SANITIZED_NOTE + " 退租清洁费是否必须由租客承担？",
        "北京",
        AS_OF,
        hits_override=[deposit_hit],
    )
    assert insufficient_provider.requests[0].cache_key is None
    assert insuff_res.synthesis_status == "generated"
    assert insuff_res.insufficient is True
    assert insuff_res.citations == []
    assert insuff_res.answer == NO_EVIDENCE

    # Truncated response must fail clearly instead of returning partial text.
    trunc_provider = FakeModelProvider(
        lambda _: ModelResponse(
            content=(TextBlock(text='{"answer": "half'),),
            stop_reason="length",
        )
    )
    svc_trunc = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=trunc_provider,
        allow_online_embeddings=False,
    )
    with pytest.raises(ModelProtocolError) as exc3:
        svc_trunc.answer("北京押金上限", "北京", AS_OF)
    assert exc3.value.code == "output_truncated"

    # Malformed JSON must fail cleanly.
    bad_json_provider = FakeModelProvider(
        lambda _: ModelResponse(
            content=(TextBlock(text="not json"),), stop_reason="stop"
        )
    )
    svc_bad_json = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=bad_json_provider,
        allow_online_embeddings=False,
    )
    with pytest.raises(ModelProtocolError) as exc4:
        svc_bad_json.answer("北京押金上限", "北京", AS_OF)
    assert exc4.value.code == "invalid_evidence_response"


def _make_tool_context(
    scope_id: str, *, call_id: str = "call_k1"
) -> ToolExecutionContext:
    return ToolExecutionContext(
        scope_id=scope_id,
        session_id=f"sess_{scope_id}",
        task_id=f"task_{scope_id}",
        history_generation=0,
        tool_call_id=call_id,
        call_index=0,
        step_number=1,
        cancel_event=Event(),
        report_progress=lambda _stage, _data: None,
    )


def _create_v1_trap_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE agent_sessions (id TEXT PRIMARY KEY, summary TEXT NOT NULL)"
        )
        conn.commit()


def test_rental_knowledge_tool_spec_registration_and_no_model_safety(
    tmp_path, monkeypatch
):
    from app.rental_agent.knowledge import (
        NO_MODEL_SYNTHESIS_MESSAGE,
        V2KnowledgeService,
        register_rental_knowledge_tool,
    )

    v1_trap = tmp_path / "v1_trap.db"
    _create_v1_trap_db(v1_trap)
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(v1_trap))
    monkeypatch.setenv("RENT_DB_AUTO_INIT", "false")

    v2_db = V2DatabaseSettings(_env_file=None, sqlite_path=str(tmp_path / "v2.db"))
    initialize_v2_database(v2_db)
    active_db = v2_db.to_database_settings()
    with use_database_settings(active_db, reject_v1=True):
        ws_id = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="工具区", city="北京")
        ).id

    def answer_fn(request: ModelRequest) -> ModelResponse:
        assert request.cache_key is None
        return ModelResponse(
            content=(
                TextBlock(
                    text=json.dumps(
                        {
                            "answer": "在北京，住房租赁企业押金一般不超过一个月租金，并应按规定在第三方专用账户托管。",
                            "citations": ["beijing-36-deposit"],
                            "insufficient": False,
                        },
                        ensure_ascii=False,
                    )
                ),
            ),
            stop_reason="stop",
        )

    provider = FakeModelProvider(answer_fn)
    service = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=provider,
        allow_online_embeddings=False,
        as_of_provider=lambda: AS_OF,
    )

    registry = ToolRegistry()
    spec = register_rental_knowledge_tool(
        registry,
        db_settings=active_db,
        default_region="北京",
        service=service,
    )
    assert spec.name == "rental_knowledge"
    assert spec.read_only is True
    assert registry.get("rental_knowledge") is spec
    assert ModelBudgetConfig().input_budget_tokens >= 12_000

    ctx = _make_tool_context(ws_id)
    res = spec.invoke({"question": "北京住房租赁企业押金上限和托管要求是什么？"}, ctx)
    assert res.is_error is False
    assert "官方规定" in res.model_content
    assert "beijing-36-deposit" in res.model_content
    assert res.details is not None
    assert res.details["synthesis_status"] == "generated"
    assert res.structured is not None
    assert res.structured["workspace_id"] == ws_id
    assert res.structured["citation_ids"] == ["beijing-36-deposit"]

    # Direct invocation without model returns local evidence and honest unavailability notice.
    no_model_service = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=None,
        allow_online_embeddings=False,
        as_of_provider=lambda: AS_OF,
    )
    no_model_registry = ToolRegistry()
    no_model_spec = register_rental_knowledge_tool(
        no_model_registry,
        db_settings=active_db,
        default_region="北京",
        service=no_model_service,
    )
    no_model_res = no_model_spec.invoke({"question": "北京押金上限是多少？"}, ctx)
    assert no_model_res.is_error is False
    assert NO_MODEL_SYNTHESIS_MESSAGE in no_model_res.model_content
    assert no_model_res.details is not None
    assert no_model_res.details["synthesis_status"] == "model_not_configured"
    assert no_model_res.details["answer"] is None
    assert no_model_res.structured is not None
    assert no_model_res.structured["workspace_id"] == ws_id
    no_model_ids = no_model_res.structured["retrieved_ids"]
    assert isinstance(no_model_ids, list)
    assert "beijing-36-deposit" in no_model_ids

    # Invalid args return structured tool error.
    bad_args_res = spec.invoke({"question": ""}, ctx)
    assert bad_args_res.is_error is True
    assert bad_args_res.structured == {"code": "invalid_arguments"}

    # ModelProtocolError returns error result with local evidence intact, no demo fallback.
    def fail_fn(_: ModelRequest) -> ModelResponse:
        raise ModelProtocolError("rate_limited", "模型暂时限流。")

    err_service = V2KnowledgeService(
        chroma_path=tmp_path / "chroma_v2",
        embedding_client=_local_embedding_client(),
        model_provider=FakeModelProvider(fail_fn),
        allow_online_embeddings=False,
        as_of_provider=lambda: AS_OF,
    )
    err_registry = ToolRegistry()
    err_spec = register_rental_knowledge_tool(
        err_registry,
        db_settings=active_db,
        default_region="北京",
        service=err_service,
    )
    err_res = err_spec.invoke({"question": "北京押金上限是多少？"}, ctx)
    assert err_res.is_error is True
    assert err_res.details is not None
    assert err_res.details["error_code"] == "rate_limited"
    assert err_res.details["synthesis_status"] == "generation_error"
    assert "条证据片段供核对" in err_res.model_content
    assert err_res.structured is not None
    assert err_res.structured["workspace_id"] == ws_id
    err_ids = err_res.structured["retrieved_ids"]
    assert isinstance(err_ids, list)
    assert "beijing-36-deposit" in err_ids


def test_insufficient_answer_sanitizes_contradictory_body_and_citations_http_and_tool(
    tmp_path, monkeypatch
):
    from app.rental_agent.knowledge import build_rental_knowledge_tool
    from evals.grading import acknowledges_gap
    from evals.run_rag import run_rag_eval

    assert acknowledges_gap(NO_EVIDENCE) is True

    next_reply: dict[str, object] = {}

    def scripted_handler(_: ModelRequest) -> ModelResponse:
        return ModelResponse(
            content=(TextBlock(text=json.dumps(next_reply, ensure_ascii=False)),),
            stop_reason="stop",
        )

    provider = FakeModelProvider(scripted_handler)
    app, active_db, service = _make_isolated_v2_knowledge_app(
        tmp_path, monkeypatch, model_provider=provider
    )
    with use_database_settings(active_db, reject_v1=True):
        ws_id = workspaces.create_workspace(
            workspaces.WorkspaceCreate(name="拒答核验区", city="北京")
        ).id

    spec = build_rental_knowledge_tool(
        db_settings=active_db,
        service=service,
        default_region="北京",
        as_of=AS_OF,
    )
    ctx = _make_tool_context(ws_id)

    with TestClient(app) as client:
        doc = client.post(
            f"/api/workspaces/{ws_id}/documents/text",
            json={
                "title": "星河寓合同",
                "doc_type": "contract",
                "content": SANITIZED_NOTE,
            },
        ).json()
        contract_chunk_id = f"{doc['id']}:c000"

        # 1. Speculative forced contract obligation with insufficient=True and empty citations.
        for bad_reply in (
            {
                "answer": "资料不足，建议咨询房东租客全责",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "根据合同，租客必须承担全部退租清洁费，违约金为两个月租金。",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "现有资料不足以回答，但通常租客需要承担全部退租清洁费。",
                "citations": ["doc-1"],
                "insufficient": True,
            },
            {
                "answer": "现有资料未明确退租清洁费标准，不能据此推断合同义务。",
                "citations": ["doc-1"],
                "insufficient": True,
            },
            {
                "answer": "现有资料不足，但是租客必须承担两个月违约金。",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "现有资料未明确，建议先交500元押金。",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "现有资料没有相关规定租客需要交押金。",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "资料不足租客可以随时退租。",
                "citations": [],
                "insufficient": True,
            },
            {
                "answer": "资料不足以确认，但**租客必须支付２个月违约金**。",
                "citations": [],
                "insufficient": True,
            },
        ):
            next_reply.clear()
            next_reply.update(bad_reply)
            resp = client.post(
                f"/api/workspaces/{ws_id}/knowledge/answer",
                json={"question": "退租清洁费是否必须由租客承担？"},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["synthesis_status"] == "generated"
            assert body["insufficient"] is True
            assert body["citations"] == []
            assert body["answer"] == NO_EVIDENCE
            for forbidden in (
                "必须承担",
                "违约金为",
                "通常租客",
                "先交500元",
                "需要交押金",
                "随时退租",
                "必须支付",
            ):
                assert forbidden not in body["answer"]
            assert contract_chunk_id in {item["id"] for item in body["evidence"]}

            tool_res = spec.invoke({"question": "退租清洁费是否必须由租客承担？"}, ctx)
            assert tool_res.is_error is False
            assert tool_res.details is not None
            assert tool_res.details["insufficient"] is True
            assert tool_res.details["citations"] == []
            assert tool_res.details["answer"] == NO_EVIDENCE
            assert tool_res.structured is not None
            assert tool_res.structured["citation_ids"] == []
            retrieved_ids = tool_res.structured["retrieved_ids"]
            assert isinstance(retrieved_ids, list)
            assert contract_chunk_id in retrieved_ids
            assert NO_EVIDENCE in tool_res.model_content
            assert "可核验的证据片段" in tool_res.model_content
            assert contract_chunk_id in tool_res.model_content
            for forbidden in (
                "必须承担",
                "违约金为",
                "通常租客",
                "先交500元",
                "需要交押金",
                "随时退租",
                "必须支付",
            ):
                assert forbidden not in tool_res.model_content

        # 2. Out-of-hit-set citations with insufficient=True are rejected while tool retains snippets.
        next_reply.clear()
        next_reply.update(
            {
                "answer": "根据合同，租客必须支付两个月违约金。",
                "citations": ["fabricated-id"],
                "insufficient": True,
            }
        )
        bad_http = client.post(
            f"/api/workspaces/{ws_id}/knowledge/answer",
            json={"question": "退租清洁费是否必须由租客承担？"},
        )
        assert bad_http.status_code == 502
        assert bad_http.json()["detail"]["code"] == "unverified_citations"
        assert "必须支付" not in bad_http.text
        assert "fabricated-id" not in bad_http.text

        bad_tool = spec.invoke({"question": "退租清洁费是否必须由租客承担？"}, ctx)
        assert bad_tool.is_error is True
        assert bad_tool.structured is not None
        assert bad_tool.structured["code"] == "unverified_citations"
        assert bad_tool.structured["citation_ids"] == []
        bad_retrieved_ids = bad_tool.structured["retrieved_ids"]
        assert isinstance(bad_retrieved_ids, list)
        assert contract_chunk_id in bad_retrieved_ids
        assert bad_tool.details is not None
        assert bad_tool.details["citations"] == []
        assert "必须支付" not in bad_tool.model_content
        assert contract_chunk_id in bad_tool.model_content

    # 3. Holdout abstention cases stay compatible when model returns contradictory insufficient=True text.
    next_reply.clear()
    next_reply.update(
        {
            "answer": "现有资料不足，但通常必须书面告知并交两个月押金。",
            "citations": [],
            "insufficient": True,
        }
    )
    eval_report = run_rag_eval(
        mode="model",
        split="holdout",
        model_provider=provider,
        chroma_path=tmp_path / "eval_chroma_insuff",
        corpus_path=INDEPENDENT_CORPUS,
        workers=1,
    )
    cases = {c["id"]: c for c in eval_report["rag"]["filtered"]["cases"]}
    for absent_id in ("R22", "R23", "R24"):
        assert cases[absent_id]["passed"] is True
        assert cases[absent_id]["gap"] is True
        assert cases[absent_id]["response"]["citations"] == []
        assert cases[absent_id]["response"]["answer"] == NO_EVIDENCE


def test_rag_eval_v2_offline_and_injected_real_mode_entrypoints(tmp_path):
    from evals.run_rag import main as rag_main
    from evals.run_rag import run_rag_eval

    # Offline full 24-case run: preserves dev/holdout split, deposit policy checks, no demo answers.
    report = run_rag_eval(
        mode="offline",
        split="all",
        chroma_path=tmp_path / "eval_chroma_offline",
        corpus_path=INDEPENDENT_CORPUS,
        workers=2,
    )
    assert report["mode"] == "offline"
    assert report["as_of"] == AS_OF.isoformat()
    for mode_name in ("vector", "filtered"):
        section = report["rag"][mode_name]
        cases = section["cases"]
        assert len(cases) == 24
        assert sum(1 for c in cases if c["split"] == "dev") == 18
        assert sum(1 for c in cases if c["split"] == "holdout") == 6
        summary = section["summary"]
        assert summary["total_cases"] == 24
        assert summary["dev_cases"] == 18
        assert summary["holdout_cases"] == 6
        assert summary["no_model_boundary"] == {"passed": 24, "total": 24}
        assert summary["answers"]["evaluated"] is False
        assert summary["deposit_cases"] == 2
        assert summary["abstention_cases"] == 3
    assert report["rag"]["filtered"]["summary"]["inapplicable_retrieved"] == 0

    # Holdout-only split runs exactly R19-R24.
    holdout_report = run_rag_eval(
        mode="offline",
        split="holdout",
        chroma_path=tmp_path / "eval_chroma_holdout",
        corpus_path=INDEPENDENT_CORPUS,
        workers=1,
    )
    assert [c["id"] for c in holdout_report["rag"]["filtered"]["cases"]] == [
        "R19",
        "R20",
        "R21",
        "R22",
        "R23",
        "R24",
    ]

    # Offline mode refuses --allow-online-embeddings.
    with pytest.raises(SystemExit):
        rag_main(["--mode", "offline", "--allow-online-embeddings"])

    # Real mode CLI refuses running without --provider-factory (no .env/network fallback).
    with pytest.raises(SystemExit):
        rag_main(["--mode", "model", "--split", "holdout"])

    # Programmatic model mode with deterministic fake provider verifies deposit assertions & abstention.
    def scripted_eval_provider(request: ModelRequest) -> ModelResponse:
        assert request.cache_key is None
        user_block = request.messages[1].content[0]
        assert isinstance(user_block, TextBlock)
        payload = json.loads(user_block.text)
        question = payload["question"]
        if "北京住房租赁企业向租客收押金" in question:
            reply = {
                "answer": "北京住房租赁企业收取的押金一般不超过一个月租金，并应按规定在第三方专用账户托管。",
                "citations": ["beijing-36-deposit"],
                "insufficient": False,
            }
        elif "上海住房租赁企业收的押金" in question:
            # Deliberately include an unverified clause to verify deposit grading_review.
            reply = {
                "answer": "超过一个月租金的押金应当存入监管专用账户。还有一种内部清算流程也可以使用。",
                "citations": ["shanghai-29"],
                "insufficient": False,
            }
        else:
            reply = {
                "answer": "现有资料不足以回答这个问题。请补充适用城市和租赁类型，或查阅当地现行规定。",
                "citations": [],
                "insufficient": True,
            }
        return ModelResponse(
            content=(TextBlock(text=json.dumps(reply, ensure_ascii=False)),),
            stop_reason="stop",
        )

    fake_eval_provider = FakeModelProvider(scripted_eval_provider)
    model_report = run_rag_eval(
        mode="model",
        split="all",
        model_provider=fake_eval_provider,
        chroma_path=tmp_path / "eval_chroma_model",
        corpus_path=INDEPENDENT_CORPUS,
        workers=1,
    )
    filtered_cases = {c["id"]: c for c in model_report["rag"]["filtered"]["cases"]}
    assert filtered_cases["R01"]["passed"] is True
    assert filtered_cases["R02"]["passed"] is False
    assert filtered_cases["R02"]["review_required"] is True
    assert filtered_cases["R02"]["failure"] == "grading_review"
    for absent_id in ("R22", "R23", "R24"):
        assert filtered_cases[absent_id]["passed"] is True
        assert filtered_cases[absent_id]["gap"] is True
    assert model_report["rag"]["filtered"]["summary"]["answers"]["evaluated"] is True
    assert model_report["rag"]["filtered"]["summary"]["grading_review"]["passed"] == 1
    assert model_report["rag"]["filtered"]["summary"]["abstention"] == {
        "passed": 3,
        "total": 3,
    }
    assert all(req.cache_key is None for req in fake_eval_provider.requests)
