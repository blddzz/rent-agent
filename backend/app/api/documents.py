from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError

from app.api.errors import translate_database_errors, translate_workspace_errors
from app.api.workspaces import Deleted, NoStoreRoute, WorkspaceId
from app.integrations import workspace_docs
from app.rental import documents
from app.rental.documents import (
    DocType,
    DocumentError,
    DocumentText,
    DocumentTitle,
    WorkspaceDocument,
    WorkspaceDocumentDetail,
)

workspace_docs.register_default_ports()


class DocumentRoute(NoStoreRoute):
    @staticmethod
    def safe_validation_error(error: RequestValidationError) -> RequestValidationError:
        return RequestValidationError(
            [
                {key: value for key, value in detail.items() if key != "input"}
                for detail in error.errors()
            ]
        )


router = APIRouter(
    prefix="/api/workspaces/{workspace_id}/documents", route_class=DocumentRoute
)


@contextmanager
def document_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区文档数据库暂时不可用。"),
    ):
        try:
            yield
        except DocumentError as error:
            raise HTTPException(
                status_code=error.status,
                detail={"code": error.code, "message": str(error)},
            ) from error


@router.get("")
def list_documents(workspace_id: WorkspaceId) -> list[WorkspaceDocument]:
    with document_errors():
        return documents.list_documents(workspace_id)


@router.post("", status_code=201)
def upload_document(
    workspace_id: WorkspaceId,
    file: UploadFile,
    title: Annotated[DocumentTitle | None, Form()] = None,
    doc_type: Annotated[DocType, Form()] = "contract",
) -> WorkspaceDocument:
    with document_errors():
        return documents.import_uploaded_document(
            workspace_id,
            file.filename or "",
            file.file,
            file.content_type,
            title,
            doc_type,
        )


@router.post("/text", status_code=201)
def paste_document(workspace_id: WorkspaceId, data: DocumentText) -> WorkspaceDocument:
    with document_errors():
        return documents.import_text_document(
            workspace_id, data.title, data.doc_type, data.content
        )


@router.get("/{document_id}")
def read_document(
    workspace_id: WorkspaceId, document_id: str
) -> WorkspaceDocumentDetail:
    with document_errors():
        return documents.read_document(workspace_id, document_id)


@router.delete("/{document_id}")
def delete_document(workspace_id: WorkspaceId, document_id: str) -> Deleted:
    with document_errors():
        documents.remove_document(workspace_id, document_id)
    return Deleted(id=document_id)
