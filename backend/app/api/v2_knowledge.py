"""Router factories for V2 documents, knowledge retrieval/answer, and RAG status (#75)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Path, Request, Response, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.errors import translate_database_errors, translate_workspace_errors
from app.db import connect
from app.integrations.embeddings import RagProbeResult
from app.llm import ModelProtocolError
from app.rental import documents, workspaces
from app.rental_agent.knowledge import (
    KnowledgeQueryResult,
    KnowledgeRetrievalResult,
    V2KnowledgeService,
    V2KnowledgeStatus,
)

WorkspaceId = Annotated[str, Path(pattern=workspaces.WORKSPACE_ID_PATTERN)]


class _Deleted(BaseModel):
    deleted: Literal[True] = True
    id: str


class KnowledgeQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    region: str | None = Field(default=None, max_length=60)
    as_of: date | None = None
    hybrid: bool = True
    use_rerank: bool = True


class V2KnowledgeNoStoreRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                response = await handler(request)
            except RequestValidationError as error:
                safe = RequestValidationError(
                    [
                        {key: value for key, value in item.items() if key != "input"}
                        for item in error.errors()
                    ]
                )
                response = await request_validation_exception_handler(request, safe)
            except StarletteHTTPException as error:
                error.headers = {**(error.headers or {}), "Cache-Control": "no-store"}
                raise
            response.headers.setdefault("Cache-Control", "no-store")
            return response

        return route


@contextmanager
def _document_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("工作区文档数据库暂时不可用。"),
    ):
        try:
            yield
        except documents.DocumentError as error:
            raise HTTPException(
                status_code=error.status,
                detail={"code": error.code, "message": str(error)},
            ) from error


@contextmanager
def _knowledge_errors():
    with (
        translate_workspace_errors(),
        translate_database_errors("知识检索数据库暂时不可用。"),
    ):
        try:
            yield
        except ModelProtocolError as error:
            status = (
                error.status
                if error.status is not None and 400 <= error.status <= 599
                else 502
            )
            raise HTTPException(
                status_code=status,
                detail={"code": error.code, "message": str(error)},
            ) from error


def _workspace_city(workspace_id: str) -> str | None:
    with connect() as connection, connection.cursor() as cursor:
        row = workspaces.require_workspace(cursor, workspace_id)
        raw = row.get("city")
        return str(raw).strip() or None if raw is not None else None


def _resolve_region(workspace_city: str | None, requested: str | None) -> str | None:
    cleaned = (requested or "").strip()
    return cleaned or workspace_city


def create_v2_documents_router(
    get_service: Callable[[], V2KnowledgeService],
    *,
    route_class: type[APIRoute] = V2KnowledgeNoStoreRoute,
) -> APIRouter:
    """Create the V2 workspace documents router using isolated parser & vector ports."""
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/documents",
        route_class=route_class,
    )

    @router.get("")
    def list_documents(workspace_id: WorkspaceId) -> list[documents.WorkspaceDocument]:
        with _document_errors():
            return documents.list_documents(workspace_id)

    @router.post("", status_code=201)
    def upload_document(
        workspace_id: WorkspaceId,
        file: UploadFile,
        title: Annotated[documents.DocumentTitle | None, Form()] = None,
        doc_type: Annotated[documents.DocType, Form()] = "contract",
    ) -> documents.WorkspaceDocument:
        with _document_errors():
            service = get_service()
            return documents.import_uploaded_document(
                workspace_id,
                file.filename or "",
                file.file,
                file.content_type,
                title,
                doc_type,
                parser=service.document_parser(),
                index_port=service.document_index_port(),
            )

    @router.post("/text", status_code=201)
    def paste_document(
        workspace_id: WorkspaceId, data: documents.DocumentText
    ) -> documents.WorkspaceDocument:
        with _document_errors():
            service = get_service()
            return documents.import_text_document(
                workspace_id,
                data.title,
                data.doc_type,
                data.content,
                parser=service.document_parser(),
                index_port=service.document_index_port(),
            )

    @router.get("/{document_id}")
    def read_document(
        workspace_id: WorkspaceId, document_id: str
    ) -> documents.WorkspaceDocumentDetail:
        with _document_errors():
            return documents.read_document(workspace_id, document_id)

    @router.delete("/{document_id}")
    def delete_document(workspace_id: WorkspaceId, document_id: str) -> _Deleted:
        with _document_errors():
            service = get_service()
            documents.remove_document(
                workspace_id,
                document_id,
                index_port=service.document_index_port(),
            )
        return _Deleted(id=document_id)

    return router


def create_v2_knowledge_router(
    get_service: Callable[[], V2KnowledgeService],
    *,
    route_class: type[APIRoute] = V2KnowledgeNoStoreRoute,
) -> APIRouter:
    """Create the V2 workspace knowledge search and evidence-answer router."""
    router = APIRouter(
        prefix="/api/workspaces/{workspace_id}/knowledge",
        route_class=route_class,
    )

    @router.post("/search")
    def search_knowledge(
        workspace_id: WorkspaceId, data: KnowledgeQueryRequest
    ) -> KnowledgeRetrievalResult:
        with _knowledge_errors():
            question = data.question.strip()
            if not question:
                raise HTTPException(
                    status_code=422,
                    detail={"code": "empty_question", "message": "检索问题不能为空。"},
                )
            city = _workspace_city(workspace_id)
            service = get_service()
            return service.retrieve(
                question,
                _resolve_region(city, data.region),
                data.as_of,
                workspace_id=workspace_id,
                hybrid=data.hybrid,
                use_rerank=data.use_rerank,
            )

    @router.post("/answer")
    def answer_knowledge(
        workspace_id: WorkspaceId, data: KnowledgeQueryRequest
    ) -> KnowledgeQueryResult:
        with _knowledge_errors():
            question = data.question.strip()
            if not question:
                raise HTTPException(
                    status_code=422,
                    detail={"code": "empty_question", "message": "问答问题不能为空。"},
                )
            city = _workspace_city(workspace_id)
            service = get_service()
            return service.answer(
                question,
                _resolve_region(city, data.region),
                data.as_of,
                workspace_id=workspace_id,
                hybrid=data.hybrid,
                use_rerank=data.use_rerank,
            )

    return router


def create_v2_knowledge_status_router(
    get_service: Callable[[], V2KnowledgeService],
    *,
    route_class: type[APIRoute] = V2KnowledgeNoStoreRoute,
) -> APIRouter:
    """Create the V2 knowledge/vector status and embedding probe router."""
    router = APIRouter(prefix="/api/v2/knowledge", route_class=route_class)

    @router.get("/status")
    def knowledge_status() -> V2KnowledgeStatus:
        return get_service().status_info()

    @router.post("/embedding/test")
    def test_rag_embedding() -> RagProbeResult:
        return get_service().probe_embeddings()

    return router


def create_v2_knowledge_routers(
    get_service: Callable[[], V2KnowledgeService],
    *,
    route_class: type[APIRoute] = V2KnowledgeNoStoreRoute,
) -> tuple[APIRouter, APIRouter, APIRouter]:
    """Return (documents_router, knowledge_router, status_router) for app wiring."""
    return (
        create_v2_documents_router(get_service, route_class=route_class),
        create_v2_knowledge_router(get_service, route_class=route_class),
        create_v2_knowledge_status_router(get_service, route_class=route_class),
    )
