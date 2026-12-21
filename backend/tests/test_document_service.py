import ast
import subprocess
import sys
from contextlib import closing, contextmanager
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from app import init_db
from app.db import SqliteConnection
from app.rental import documents, workspaces


@pytest.fixture
def database(monkeypatch):
    with closing(SqliteConnection(Path(":memory:"))) as connection:

        @contextmanager
        def connect():
            try:
                yield connection
            finally:
                connection.rollback()

        for module in (documents, workspaces, init_db):
            monkeypatch.setattr(module, "connect", connect)
        init_db.initialize_database(seed_demo=False)
        yield connection


def test_missing_workspace_precedes_upload_read_and_parse(database):
    parser = Mock(spec=documents.DocumentParser)
    index_port = Mock(spec=documents.WorkspaceIndexPort)
    upload = BytesIO(b"invalid document")

    with pytest.raises(workspaces.WorkspaceError) as error:
        documents.import_uploaded_document(
            "missing",
            "invalid.zip",
            upload,
            None,
            None,
            "note",
            parser=parser,
            index_port=index_port,
        )

    assert (error.value.status, error.value.code) == (404, "workspace_not_found")
    assert upload.tell() == 0
    assert parser.mock_calls == index_port.mock_calls == []


@pytest.mark.parametrize("uploaded", [True, False], ids=["upload", "paste"])
@pytest.mark.parametrize("index_fails", [False, True], ids=["synced", "index-error"])
def test_import_commits_before_index_sync(database, caplog, uploaded, index_fails):
    parser = Mock(spec=documents.DocumentParser)
    chunks = [("押金", "确认押金数额。"), ("收据", "押金数额。索要收据。")]
    parser.parse_upload.return_value = ("合同.txt", documents.ParsedChunks(chunks, 14))
    parser.parse_text.return_value = chunks
    seen = []

    def sync(workspace_id):
        seen.extend(documents.list_documents(workspace_id))
        if index_fails:
            raise OSError("private document contents")

    index_port = Mock(spec=documents.WorkspaceIndexPort)
    index_port.sync_workspace_index.side_effect = sync
    if uploaded:
        saved = documents.import_uploaded_document(
            "default",
            "folder/合同.txt",
            b"contract",
            "text/plain",
            None,
            "contract",
            parser=parser,
            index_port=index_port,
        )
        parser.parse_upload.assert_called_once_with(
            "folder/合同.txt", b"contract", "text/plain"
        )
        assert (saved.filename, saved.mime_type) == ("合同.txt", "text/plain")
    else:
        saved = documents.import_text_document(
            "default",
            "合同",
            "contract",
            "pasted contract",
            parser=parser,
            index_port=index_port,
        )
        parser.parse_text.assert_called_once_with("pasted contract")
        assert (saved.filename, saved.mime_type) == ("合同.md", "text/markdown")

    assert saved.title == "合同"
    assert saved.char_count == (
        14 if uploaded else sum(len(text) for _, text in chunks)
    )
    assert seen == [saved]
    index_port.sync_workspace_index.assert_called_once_with("default")
    detail = documents.read_document("default", saved.id)
    assert [(chunk.section_label, chunk.text) for chunk in detail.chunks] == chunks
    if index_fails:
        assert "Workspace document index update deferred (OSError)" in caplog.text
        assert "private document contents" not in caplog.text


def test_remove_document_cleans_index_after_commit(database):
    saved = documents.save_document(
        "default", "合同", "合同.txt", "contract", "text/plain", 3, [("正文", "合同。")]
    )
    seen = []
    index_port = Mock(spec=documents.WorkspaceIndexPort)
    index_port.delete_document_index.side_effect = lambda workspace_id: seen.append(
        documents.list_documents(workspace_id)
    )

    documents.remove_document("default", saved.id, index_port=index_port)

    assert seen == [[]]
    index_port.delete_document_index.assert_called_once_with("default")

    with pytest.raises(documents.DocumentError) as error:
        documents.remove_document("default", saved.id, index_port=index_port)
    assert (error.value.status, error.value.code) == (404, "document_not_found")
    index_port.delete_document_index.assert_called_once_with("default")


@pytest.mark.parametrize(
    "cleanup_fails", [False, True], ids=["cleaned", "cleanup-error"]
)
def test_delete_workspace_runs_injected_cleanup_after_commit(
    database, caplog, cleanup_fails
):
    workspace = workspaces.create_workspace(workspaces.WorkspaceCreate(name="待删除"))
    documents.save_document(
        workspace.id,
        "合同",
        "合同.txt",
        "contract",
        "text/plain",
        3,
        [("正文", "合同。")],
    )
    seen = []

    def cleanup(workspace_id):
        rows = database.execute(
            "SELECT workspace_id FROM workspace_documents WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchall()
        seen.append((workspace_id, database.in_transaction, rows))
        if cleanup_fails:
            raise OSError("index unavailable")

    workspaces.delete_workspace(workspace.id, on_workspace_deleted=cleanup)

    assert seen == [(workspace.id, False, [])]
    assert [workspace.id for workspace in workspaces.list_workspaces()] == ["default"]
    if cleanup_fails:
        assert "Workspace cleanup deferred (OSError)" in caplog.text


@pytest.mark.parametrize("module", [documents, workspaces])
def test_document_lifecycle_has_no_vector_integration_imports(module):
    source = Path(module.__file__).read_text(encoding="utf-8")
    forbidden_modules = ("app.integrations.workspace_docs", "chromadb")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports = [
                node.module,
                *(f"{node.module}.{alias.name}" for alias in node.names),
            ]
        else:
            continue
        assert all(
            name != forbidden and not name.startswith(f"{forbidden}.")
            for name in imports
            for forbidden in forbidden_modules
        )


@pytest.mark.parametrize(
    "entry", ["app.integrations.workspace_docs", "app.api.workspaces"]
)
def test_document_defaults_are_available_without_documents_router(entry):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from importlib import import_module
from app.rental import documents, workspaces

assert "chromadb" not in sys.modules
assert "app.integrations.workspace_docs" not in sys.modules
import_module(sys.argv[1])
from app.integrations import workspace_docs

assert "app.api.documents" not in sys.modules
assert isinstance(documents._default_parser, workspace_docs.WorkspaceDocumentParser)
assert isinstance(documents._default_index_port, workspace_docs.WorkspaceDocumentIndexPort)
assert workspaces._workspace_cleanup == documents._default_index_port.drop_workspace_index
""",
            entry,
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )


def test_registering_document_defaults_preserves_injected_ports_and_restores_resets(
    monkeypatch,
):
    from app.integrations import workspace_docs

    parser = Mock(spec=documents.DocumentParser)
    index = Mock(spec=documents.WorkspaceIndexPort)
    cleanup = Mock()
    monkeypatch.setattr(documents, "_default_parser", parser)
    monkeypatch.setattr(documents, "_default_index_port", index)
    monkeypatch.setattr(workspaces, "_workspace_cleanup", cleanup)

    workspace_docs.register_default_ports()
    assert documents._default_parser is parser
    assert documents._default_index_port is index
    assert workspaces._workspace_cleanup is cleanup

    monkeypatch.setattr(workspaces, "_workspace_cleanup", None)
    workspace_docs.register_default_ports()
    assert workspaces._workspace_cleanup is index.drop_workspace_index

    monkeypatch.setattr(documents, "_default_parser", None)
    monkeypatch.setattr(documents, "_default_index_port", None)
    monkeypatch.setattr(workspaces, "_workspace_cleanup", None)
    workspace_docs.register_default_ports()
    assert isinstance(documents._default_parser, workspace_docs.WorkspaceDocumentParser)
    assert isinstance(
        documents._default_index_port, workspace_docs.WorkspaceDocumentIndexPort
    )
    assert (
        workspaces._workspace_cleanup
        == documents._default_index_port.drop_workspace_index
    )
