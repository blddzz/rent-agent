import io
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import chromadb
import pytest
from chromadb.errors import NotFoundError
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from app.agent.context import prepare_messages
from app.agent.policy import allowed_tools, demo_decision
from app.agent.store import load_for_turn
from app.db import connect, get_database_settings
from app.init_db import initialize_database
from app.integrations import knowledge, workspace_docs
from app.integrations.model import settings
from app.main import app
from app.rental import documents

DEFAULT_DOCS = "/api/workspaces/default/documents"
AS_OF = date(2026, 12, 3)
QUESTION = "比较我的租赁合同条款和北京住房租赁企业的押金规定。"
CLAUSE = "押金为两个月租金，统一汇入华星寓的运营账户。"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("RENT_DB_SQLITE_PATH", str(tmp_path / "rent.sqlite"))
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")
    monkeypatch.setenv("RENT_AGENT_CHROMA_PATH", str(tmp_path / "chroma"))
    get_database_settings.cache_clear()
    settings.cache_clear()
    initialize_database()
    with TestClient(app) as client:
        yield client
    settings.cache_clear()


def workspace_path(client, name):
    response = client.post("/api/workspaces", json={"name": name, "city": "北京"})
    assert response.status_code == 201, response.text
    return f"/api/workspaces/{response.json()['id']}"


def paste(client, path, title="华星寓租赁合同", content=f"# 押金与违约条款\n{CLAUSE}"):
    response = client.post(
        f"{path}/text",
        json={"title": title, "content": content, "doc_type": "contract"},
    )
    assert response.status_code == 201, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def pdf_bytes(*pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=300, height=300)
        contents = DecodedStreamObject()
        if text:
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
            contents.set_data(f"BT /F1 12 Tf 20 270 Td ({text}) Tj ET".encode("ascii"))
        else:
            image = DecodedStreamObject()
            image.update(
                {
                    NameObject("/Type"): NameObject("/XObject"),
                    NameObject("/Subtype"): NameObject("/Image"),
                    NameObject("/ColorSpace"): NameObject("/DeviceGray"),
                    NameObject("/Width"): NumberObject(1),
                    NameObject("/Height"): NumberObject(1),
                    NameObject("/BitsPerComponent"): NumberObject(8),
                }
            )
            image.set_data(b"\x00")
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): image})}
            )
            contents.set_data(b"q 30 0 0 30 10 10 cm /Im0 Do Q")
        page[NameObject("/Contents")] = contents
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_upload_and_preview_supported_formats(client):
    samples = [
        (
            "笔记.txt",
            "保留押金收据。".encode("gb18030"),
            "text/plain",
            [("正文", "押金收据")],
        ),
        (
            "guide.md",
            "# 入住\n检查门锁。\n### 退租\n拍照留档。".encode("utf-8-sig"),
            "text/markdown",
            [("入住", "门锁"), ("退租", "留档")],
        ),
        (
            "contract.pdf",
            pdf_bytes("Rent is 3500 yuan.", "A deposit is due."),
            "application/pdf",
            [("第 1 页 · 第 1 段", "3500 yuan"), ("第 2 页 · 第 1 段", "deposit")],
        ),
    ]
    assert client.get(DEFAULT_DOCS).json() == []
    ids = []
    for filename, content, mime_type, expected in samples:
        response = client.post(
            DEFAULT_DOCS, files={"file": (filename, content, mime_type)}
        )
        assert response.status_code == 201, response.text
        assert response.headers["Cache-Control"] == "no-store"
        item = response.json()
        ids.append(item["id"])
        assert item["workspace_id"] == "default"
        assert item["filename"] == filename
        assert item["title"] == filename.rsplit(".", 1)[0]
        assert item["mime_type"] == mime_type
        assert item["doc_type"] == "contract"
        assert item["created_at"].endswith("Z")
        assert item["char_count"] > 0 and item["chunk_count"] == len(expected)
        detail = client.get(f"{DEFAULT_DOCS}/{item['id']}")
        assert detail.headers["Cache-Control"] == "no-store"
        chunks = detail.json().pop("chunks")
        for index, (chunk, (section, excerpt)) in enumerate(
            zip(chunks, expected, strict=True)
        ):
            assert chunk["id"] == f"{item['id']}:c{index:03d}"
            assert chunk["chunk_index"] == index and chunk["section_label"] == section
            assert excerpt in chunk["text"]

    upload = client.post(
        DEFAULT_DOCS,
        files={
            "file": ("renamed.markdown", b"## Notes\nKeep the receipt.", "text/plain")
        },
        data={"title": "  改名的笔记  ", "doc_type": "note"},
    )
    assert upload.status_code == 201, upload.text
    assert upload.json()["title"] == "改名的笔记"
    assert upload.json()["doc_type"] == "note"
    assert upload.json()["mime_type"] == "text/markdown"
    pasted = paste(client, DEFAULT_DOCS)
    assert pasted["filename"] == "华星寓租赁合同.md"
    assert pasted["mime_type"] == "text/markdown"
    assert pasted["char_count"] == len(f"# 押金与违约条款\n{CLAUSE}")
    listing = client.get(DEFAULT_DOCS)
    assert listing.headers["Cache-Control"] == "no-store"
    assert [item["id"] for item in listing.json()] == [
        pasted["id"],
        upload.json()["id"],
        *reversed(ids),
    ]


@pytest.mark.parametrize(
    ("filename", "content", "mime_type", "code"),
    [
        ("bad.exe", b"text", "application/octet-stream", "unsupported_document_type"),
        ("bad.zip", b"text", "application/zip", "unsupported_document_type"),
        ("bad.txt", b"\xff\x00\x06payload", "text/plain", "invalid_document_text"),
        ("bad.txt", b" \n ", "text/plain", "empty_document_text"),
        (
            "large.txt",
            b"x" * (workspace_docs.MAX_FILE_SIZE + 1),
            "text/plain",
            "document_too_large",
        ),
        ("scanned.pdf", pdf_bytes(None), "application/pdf", "pdf_no_extractable_text"),
    ],
)
def test_rejects_invalid_uploads(client, filename, content, mime_type, code):
    response = client.post(DEFAULT_DOCS, files={"file": (filename, content, mime_type)})
    assert response.status_code == 422
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["detail"]["code"] == code
    if code == "pdf_no_extractable_text":
        assert "截屏" in response.json()["detail"]["message"]
    assert client.get(DEFAULT_DOCS).json() == []


def test_pasted_text_validation_hides_private_payload(client):
    body = {"title": "测试", "doc_type": "note"}
    for content, code in [
        ("\n　", "empty_document_text"),
        ("一" * 110_000, "chunk_limit_exceeded"),
    ]:
        response = client.post(f"{DEFAULT_DOCS}/text", json=body | {"content": content})
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == code
        assert response.headers["Cache-Control"] == "no-store"
    response = client.post(
        f"{DEFAULT_DOCS}/text",
        json=body | {"content": "私密内容" * 50_001},
    )
    assert response.status_code == 422
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["detail"][0]["type"] == "string_too_long"
    assert "私密内容" not in response.text


def test_chunks_overlap_at_readable_boundaries(client):
    content = "# House rules\n" + " ".join(
        f"Sentence{index:02d} explains how residents schedule routine maintenance."
        for index in range(28)
    )
    item = paste(client, DEFAULT_DOCS, "House rules", content)
    chunks = client.get(f"{DEFAULT_DOCS}/{item['id']}").json()["chunks"]
    assert len(chunks) > 1
    assert all(chunk["section_label"] == "House rules" for chunk in chunks)
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert 350 <= len(first["text"]) <= 500
        assert first["text"].endswith(".")
        assert second["text"].startswith("Sentence")
        assert first["text"].split(".")[-2].strip() in second["text"]


def test_workspace_lookup_and_database_error_responses(client, monkeypatch):
    path = "/api/workspaces/missing/documents"
    for response in (
        client.get(path),
        client.post(
            path, files={"file": ("contract.txt", CLAUSE.encode(), "text/plain")}
        ),
        client.post(
            f"{path}/text",
            json={"title": "合同", "content": CLAUSE, "doc_type": "contract"},
        ),
        client.get(f"{path}/missing"),
        client.delete(f"{path}/missing"),
    ):
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "workspace_not_found"
        assert response.headers["Cache-Control"] == "no-store"
    monkeypatch.setattr(
        documents, "connect", Mock(side_effect=sqlite3.OperationalError)
    )
    response = client.get(DEFAULT_DOCS)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "database_unavailable"
    assert response.headers["Cache-Control"] == "no-store"


def test_dual_retrieval_and_agent_turn_isolate_documents(client):
    ws_a, ws_b = (
        workspace_path(client, "合同工作区"),
        workspace_path(client, "另一个工作区"),
    )
    docs_a, docs_b = f"{ws_a}/documents", f"{ws_b}/documents"
    id_a, id_b = ws_a.rsplit("/", 1)[1], ws_b.rsplit("/", 1)[1]
    document = paste(client, docs_a)
    doc_id = document["id"]
    private_chunk = f"{doc_id}:c000"
    assert client.get(docs_b).json() == []
    for response in (
        client.get(f"{docs_b}/{doc_id}"),
        client.delete(f"{docs_b}/{doc_id}"),
    ):
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "document_not_found"
        assert response.headers["Cache-Control"] == "no-store"

    official = knowledge.retrieve(QUESTION, "北京", AS_OF)
    own = knowledge.retrieve_dual(QUESTION, "北京", AS_OF, workspace_id=id_a)
    assert own[1:] == official[:4]
    assert own[0].id == private_chunk and CLAUSE in own[0].text
    assert own[0].document_id == doc_id and own[0].url == "" and own[0].scope == "合同"
    assert (
        knowledge.retrieve_dual(QUESTION, "北京", AS_OF, workspace_id=id_b) == official
    )
    assert knowledge.retrieve_dual(QUESTION, "北京", AS_OF) == official

    session = client.post(f"{ws_a}/sessions").json()["id"]
    with load_for_turn(session, None, workspace_id=id_a) as (_, context, load_ms):
        messages, metrics = prepare_messages(
            context, QUESTION, allowed_tools(QUESTION), 11_500, 650, load_ms
        )
        assert metrics.sql_queries == 3
        assert '"documents":' in messages[-2]["content"]
        assert document["title"] in messages[-2]["content"]
        assert CLAUSE not in messages[-2]["content"]
        for word in ("合同", "协议", "文档", "知识库", "条款", "押金", "违约", "笔记"):
            question = f"请解释{word}的内容。"
            assert list(allowed_tools(question)) == ["rental_knowledge"]
            assert demo_decision(question, context).name == "rental_knowledge"

    session_path = f"{ws_a}/sessions/{session}"
    stream = client.post(
        f"{session_path}/turns/stream", json={"request_id": "a" * 32, "text": QUESTION}
    )
    assert stream.status_code == 200, stream.text
    [turn] = client.get(session_path).json()["turns"]
    assert turn["trace"]["tool"] == "rental_knowledge"
    assert CLAUSE in turn["reply"] and "在北京" in turn["reply"]
    citations = {
        item["source_kind"]: item for item in turn["trace"]["result"]["citations"]
    }
    assert citations["workspace_doc"]["id"] == private_chunk
    assert citations["workspace_doc"]["document_id"] == doc_id
    assert citations["official"]["id"] == "beijing-36-deposit"
    assert citations["official"]["document_id"] is None
    assert citations["official"]["url"].startswith("https://")

    model = Mock()
    model.answer.return_value = {
        "answer": "合同写明押金为两个月租金。北京相关规定的一般上限为一个月租金。",
        "citations": [private_chunk, "beijing-36-deposit"],
        "insufficient": False,
    }
    answer = knowledge.generate(QUESTION, "北京", AS_OF, own, model)
    prompt, evidence = model.answer.call_args.args[0]
    assert "用户上传" in prompt["content"]
    assert '"source_kind":"workspace_doc"' in evidence["content"]
    assert '"source_kind":"official"' in evidence["content"]
    assert answer.citations == [private_chunk, "beijing-36-deposit"]


def test_index_recovers_from_directory_loss_and_equal_count_stale_ids(client):
    item = paste(client, DEFAULT_DOCS)
    chunk_id = f"{item['id']}:c000"
    name = workspace_docs.collection_name("default")
    path = settings().chroma_path
    with chromadb.PersistentClient(path=path) as chroma:
        index = chroma.get_collection(name, embedding_function=None)
        index.delete(ids=[chunk_id])
        index.upsert(ids=["stale"], embeddings=[knowledge.embed(QUESTION)])
    assert (
        knowledge.retrieve_dual(QUESTION, "北京", AS_OF, workspace_id="default")[0].id
        == chunk_id
    )
    shutil.rmtree(path)
    assert not Path(path).exists()
    assert (
        knowledge.retrieve_dual(QUESTION, "北京", AS_OF, workspace_id="default")[0].id
        == chunk_id
    )
    with chromadb.PersistentClient(path=path) as chroma:
        assert chroma.get_collection(name, embedding_function=None).get(include=[])[
            "ids"
        ] == [chunk_id]


def test_document_and_workspace_deletion_remove_sql_and_chroma(client):
    path = workspace_path(client, "待删除")
    workspace_id = path.rsplit("/", 1)[1]
    docs_path = f"{path}/documents"
    first = paste(client, docs_path)
    second = paste(client, docs_path, title="另一份合同")
    extra = paste(client, DEFAULT_DOCS)
    name = workspace_docs.collection_name(workspace_id)

    response = client.delete(f"{docs_path}/{first['id']}")
    assert response.json() == {"deleted": True, "id": first["id"]}
    assert response.headers["Cache-Control"] == "no-store"
    with connect() as conn, conn.cursor() as cursor:
        assert documents.workspace_chunk_ids(cursor, workspace_id) == {
            f"{second['id']}:c000"
        }
    with chromadb.PersistentClient(path=settings().chroma_path) as chroma:
        assert chroma.get_collection(name, embedding_function=None).get(include=[])[
            "ids"
        ] == [
            f"{second['id']}:c000",
        ]

    assert client.delete(path).json() == {"deleted": True, "id": workspace_id}
    with connect() as conn, conn.cursor() as cursor:
        for table in ("workspace_document_chunks", "workspace_documents"):
            cursor.execute(f"SELECT workspace_id FROM {table}")
            assert cursor.fetchall() == [{"workspace_id": "default"}]
    with chromadb.PersistentClient(path=settings().chroma_path) as chroma:
        with pytest.raises(NotFoundError):
            chroma.get_collection(name, embedding_function=None)
        assert chroma.get_collection(
            workspace_docs.collection_name("default"), embedding_function=None
        ).get(include=[])["ids"] == [f"{extra['id']}:c000"]


def test_workspace_delete_commits_when_chroma_is_unavailable(client, monkeypatch):
    path = workspace_path(client, "索引故障")
    paste(client, f"{path}/documents")
    monkeypatch.setattr(knowledge, "index_client", Mock(side_effect=OSError))
    assert client.delete(path).status_code == 200
    response = client.get(f"{path}/documents")
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "workspace_not_found"


def test_concurrent_imports_enforce_workspace_document_limit(client):
    for number in range(documents.MAX_DOCUMENTS - 1):
        title = f"笔记 {number}"
        documents.save_document(
            "default",
            title,
            f"{title}.txt",
            "note",
            "text/plain",
            3,
            [("正文", "测试。")],
        )

    def import_document(number):
        return client.post(
            f"{DEFAULT_DOCS}/text",
            json={"title": f"文档 {number}", "content": CLAUSE, "doc_type": "note"},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(import_document, range(2)))
    assert sorted(response.status_code for response in responses) == [201, 422]
    [rejected] = [response for response in responses if response.status_code == 422]
    assert rejected.json()["detail"]["code"] == "document_limit_reached"
    assert len(client.get(DEFAULT_DOCS).json()) == documents.MAX_DOCUMENTS


def test_large_library_preview_respects_context_budget(client):
    title = "中文文档标题" * 20
    for _ in range(documents.MAX_DOCUMENTS):
        documents.save_document(
            "default", title, "note.txt", "note", "text/plain", 3, [("正文", "测试。")]
        )
    session = client.post("/api/workspaces/default/sessions").json()["id"]
    question = "帮我在北京找房"
    with load_for_turn(session, None, workspace_id="default") as (_, context, load_ms):
        messages, metrics = prepare_messages(
            context, question, allowed_tools(question), 6_800, 650, load_ms
        )
        instructions = messages[0]["content"]
        facts = messages[-2]["content"].removeprefix("结构化事实：")
        assert (
            "安居客、贝壳、链家、冠寓、房天下、Wellcee）用 search_listings，scope=platform"
            in instructions
        )
        state = json.loads(facts)
        assert metrics.estimated_input_tokens <= 6_150
        assert 0 < len(state["workspace"]["documents"]) < documents.MAX_DOCUMENTS
        assert all(item.title == title for item in context.workspace_documents)


def test_dual_source_generate_resolves_short_aliases_and_normalizes_citations():
    doc_a_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:c000"
    doc_b_id = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb:c001"
    official_id = "bj-2022-36-1"
    hits = [
        knowledge.Evidence(
            id=doc_a_id,
            title="朝阳租赁合同",
            region="工作区文档",
            effective=date(2026, 12, 3),
            url="",
            article="第 1 页 · 押金条款",
            scope="租赁合同",
            topics=["朝阳租赁合同"],
            text="甲方收取三个月租金作为押金。",
            source_kind="workspace_doc",
            document_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        knowledge.Evidence(
            id=doc_b_id,
            title="朝阳避坑清单",
            region="工作区文档",
            effective=date(2026, 12, 3),
            url="",
            article="押金核对",
            scope="避坑攻略",
            topics=["朝阳避坑清单"],
            text="退租清洁费需事先确认是否合理。",
            source_kind="workspace_doc",
            document_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        ),
        knowledge.Evidence(
            id=official_id,
            title="北京市住房租赁条例",
            region="北京",
            effective=date(2022, 9, 1),
            url="https://example.com/bj-36",
            article="第三十六条",
            scope="住房租赁企业",
            topics=["押金"],
            text="住房租赁企业向承租人收取的押金一般不得超过一个月租金。",
            source_kind="official",
        ),
    ]
    captured = []

    class FakeModel:
        def answer(self, messages):
            captured.append(json.loads(messages[1]["content"]))
            return {
                "answer": "合同约定的三个月押金超过北京规定上限。",
                "citations": [
                    "doc-1",
                    "〔doc-2〕",
                    official_id,
                    "doc-1",
                    "nonexistent-extra-id",
                ],
                "insufficient": False,
            }

    result = knowledge.generate(
        "核查押金条款", "北京", date(2026, 12, 3), hits, FakeModel()
    )
    assert [item["id"] for item in captured[0]["evidence"]] == [
        "doc-1",
        "doc-2",
        official_id,
    ]
    assert result.citations == [doc_a_id, doc_b_id, official_id]
    assert result.insufficient is False
