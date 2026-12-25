"""V2 knowledge retrieval, ModelProvider evidence generation, and rental_knowledge tool.

Never falls back to runtime demo answers and never imports legacy app.agent,
app.integrations.model, or app.integrations.evidence_generator.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent_core.models import (
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
)
from app.db import DatabaseSettings, connect, use_database_settings
from app.integrations.embeddings import (
    LOCAL_DIMENSIONS,
    LOCAL_MODEL,
    EmbeddingClient,
    RagEngineInfo,
    RagProbeResult,
    get_embedding_client,
)
from app.integrations.knowledge_corpus import (
    NO_EVIDENCE,
    SOURCE_LABELS,
    Answer,
    build_evidence_prompt,
    corpus_metadata,
    load_corpus,
    normalize_citations,
    retrieve_dual_evidence,
)
from app.integrations.vector_store import Evidence
from app.llm import (
    ModelMessage,
    ModelProtocolError,
    ModelProvider,
    ModelRequest,
    TextBlock,
)
from app.rental import workspaces
from app.rental_agent.model_config import RENTAL_MODEL_CONFIG_HINT
from app.rental_agent.vectors import (
    V2DocumentParser,
    V2VectorSettings,
    V2WorkspaceDocumentIndexPort,
    resolve_v2_chroma_path,
    resolve_v2_knowledge_corpus_path,
    validate_v2_chroma_path,
)

BEIJING = timezone(timedelta(hours=8))
KNOWLEDGE_TOOL_NAME = "rental_knowledge"
NO_MODEL_SYNTHESIS_MESSAGE = (
    "未配置对话模型，综合回答不可用。以下为本地检索到的相关证据片段，请核对来源原文。"
)
NO_MODEL_EMPTY_MESSAGE = (
    "未配置对话模型，综合回答不可用；且本地资料中未检索到相关证据片段。"
)
NO_MODEL_ONLINE_SYNTHESIS_MESSAGE = "未配置对话模型，综合回答不可用。以下为本次检索到的相关证据片段（含在线向量服务结果），请核对来源原文。"
NO_MODEL_ONLINE_EMPTY_MESSAGE = (
    "未配置对话模型，综合回答不可用；且本次检索未找到相关证据片段。"
)
_JSON_FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.DOTALL | re.IGNORECASE)
_DEFAULT_MAX_OUTPUT_TOKENS = 1024


SynthesisStatus = Literal["generated", "model_not_configured", "no_evidence"]


def _today_beijing() -> date:
    return datetime.now(BEIJING).date()


class KnowledgeEvidenceItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    source_kind: Literal["official", "workspace_doc"]
    source_label: str
    title: str
    article: str
    region: str
    effective: date
    until: date | None = None
    scope: str | None = None
    url: str = ""
    document_id: str | None = None
    text: str


class KnowledgeRetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    region: str | None = None
    as_of: date
    evidence: list[KnowledgeEvidenceItem]
    retrieval_mode: str | None = None
    embedding_backend: str | None = None
    reranked: bool = False
    synthesis_available: bool
    model_config_hint: str | None = None


class KnowledgeQueryResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    region: str | None = None
    as_of: date
    synthesis_available: bool
    synthesis_status: SynthesisStatus
    answer: str | None = None
    message: str | None = None
    insufficient: bool | None = None
    citations: list[KnowledgeEvidenceItem] = Field(default_factory=list)
    evidence: list[KnowledgeEvidenceItem] = Field(default_factory=list)
    retrieval_mode: str | None = None
    embedding_backend: str | None = None
    reranked: bool = False
    model_config_hint: str | None = None


class V2KnowledgeStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    chroma_dir: str
    corpus_name: str
    source_count: int
    passage_count: int
    rag_engine: RagEngineInfo
    model_configured: bool
    model_config_hint: str | None = None


class KnowledgeToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    region: str | None = Field(default=None, max_length=60)


def to_evidence_item(item: Evidence) -> KnowledgeEvidenceItem:
    return KnowledgeEvidenceItem(
        id=item.id,
        source_kind=item.source_kind,
        source_label=SOURCE_LABELS[item.source_kind],
        title=item.title,
        article=item.article,
        region=item.region,
        effective=item.effective,
        until=item.until,
        scope=item.scope,
        url=item.url,
        document_id=item.document_id,
        text=item.text,
    )


def _extract_json_object(raw_text: str) -> dict[str, object]:
    cleaned = raw_text.strip()
    if match := _JSON_FENCE.fullmatch(cleaned):
        cleaned = match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        raise ModelProtocolError(
            "invalid_evidence_response", "模型返回的证据回答格式有误。"
        ) from None
    if not isinstance(parsed, dict):
        raise ModelProtocolError(
            "invalid_evidence_response", "模型返回的证据回答格式有误。"
        )
    return parsed


def generate_evidence_answer(
    question: str,
    region: str | None,
    as_of: date,
    hits: list[Evidence],
    model_provider: ModelProvider,
    *,
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
) -> Answer:
    """Generate a grounded Answer via unified ModelProvider without session cache_key."""
    if not hits:
        return Answer(answer=NO_EVIDENCE, citations=[], insufficient=True)
    system_prompt, user_content, alias_to_id, unique_suffixes = build_evidence_prompt(
        question,
        region,
        as_of,
        hits,
        always_include_source_fields=True,
    )
    request = ModelRequest(
        messages=(
            ModelMessage(role="system", content=(TextBlock(text=system_prompt),)),
            ModelMessage(role="user", content=(TextBlock(text=user_content),)),
        ),
        tools=(),
        max_output_tokens=max(1, max_output_tokens),
        cache_key=None,
    )
    response = model_provider.generate(request)
    if response.stop_reason == "cancelled":
        raise ModelProtocolError("cancelled", "证据生成已取消。")
    if response.stop_reason == "error":
        raise ModelProtocolError("model_error", "模型服务返回错误，无法生成证据回答。")
    if response.stop_reason == "length":
        raise ModelProtocolError(
            "output_truncated", "模型证据回答被长度上限截断，请重试或缩小范围。"
        )
    raw_text = "".join(
        block.text for block in response.content if isinstance(block, TextBlock)
    )
    payload = _extract_json_object(raw_text)
    if "citations" in payload:
        payload = {
            **payload,
            "citations": normalize_citations(
                payload["citations"],
                alias_to_id,
                unique_suffixes,
                lenient=False,
            ),
        }
    try:
        answer = Answer.model_validate(payload)
    except ValidationError:
        raise ModelProtocolError(
            "invalid_evidence_response", "模型返回的证据回答格式有误。"
        ) from None
    valid_ids = {item.id for item in hits}
    if set(answer.citations) - valid_ids:
        raise ModelProtocolError("unverified_citations", "模型回答的引用无法核查。")
    if answer.insufficient:
        return Answer(answer=NO_EVIDENCE, citations=[], insufficient=True)
    if not answer.citations:
        raise ModelProtocolError("unverified_citations", "模型回答的引用无法核查。")
    return answer


def _sanitize_v2_probe_result(
    client: EmbeddingClient, result: RagProbeResult
) -> RagProbeResult:
    if result.provider == "siliconflow":
        return result.model_copy(
            update={"message": result.message.replace("SiliconFlow ", "在线")}
        )
    if "RENT_RAG_EMBEDDING_PROVIDER" in result.message:
        message = (
            "当前使用本地向量检索。"
            if client.settings.embedding_provider == "local"
            else "尚未配置在线向量服务密钥，使用本地向量检索。"
        )
        return result.model_copy(update={"message": message})
    return result


class V2KnowledgeService:
    """Isolated V2 knowledge base, workspace document vector port, and RAG service."""

    def __init__(
        self,
        *,
        vector_settings: V2VectorSettings | None = None,
        chroma_path: Path | None = None,
        corpus_path: Path | None = None,
        embedding_client: EmbeddingClient | None = None,
        embedding_client_provider: Callable[[], EmbeddingClient] | None = None,
        model_provider: ModelProvider | None = None,
        allow_online_embeddings: bool | None = True,
        as_of_provider: Callable[[], date] | None = None,
        model_config_hint: str = RENTAL_MODEL_CONFIG_HINT,
    ) -> None:
        self._chroma_path = (
            resolve_v2_chroma_path(vector_settings)
            if chroma_path is None
            else validate_v2_chroma_path(chroma_path)
        )
        self._corpus_path = (
            resolve_v2_knowledge_corpus_path(vector_settings)
            if corpus_path is None
            else corpus_path.expanduser().resolve()
        )
        self._embedding_client = embedding_client
        self._embedding_client_provider = embedding_client_provider
        self._model_provider = model_provider
        self._allow_online_embeddings = allow_online_embeddings
        self._as_of_provider = as_of_provider or _today_beijing
        self._model_config_hint = model_config_hint

    @property
    def chroma_path(self) -> Path:
        return self._chroma_path

    @property
    def corpus_path(self) -> Path:
        return self._corpus_path

    @property
    def embedding_client(self) -> EmbeddingClient:
        if self._embedding_client_provider is not None:
            return self._embedding_client_provider()
        return self._embedding_client or get_embedding_client()

    def _effective_allow_online(self, client: EmbeddingClient) -> bool:
        if self._allow_online_embeddings is not None:
            return self._allow_online_embeddings
        return (
            client.settings.embedding_provider != "local"
            and client.settings.embedding_api_key is not None
        )

    @property
    def model_provider(self) -> ModelProvider | None:
        return self._model_provider

    @property
    def model_configured(self) -> bool:
        return self._model_provider is not None

    @property
    def model_config_hint(self) -> str | None:
        return None if self.model_configured else self._model_config_hint

    def default_as_of(self) -> date:
        return self._as_of_provider()

    def document_parser(self) -> V2DocumentParser:
        return V2DocumentParser()

    def document_index_port(self) -> V2WorkspaceDocumentIndexPort:
        return V2WorkspaceDocumentIndexPort(
            self._chroma_path,
            embedding_client=self.embedding_client,
        )

    def load_evidence_map(self) -> dict[str, Evidence]:
        return load_corpus(self._corpus_path)

    def status_info(self) -> V2KnowledgeStatus:
        corpus_name, source_count, passage_count = corpus_metadata(self._corpus_path)
        return V2KnowledgeStatus(
            chroma_dir=self._chroma_path.name,
            corpus_name=corpus_name,
            source_count=source_count,
            passage_count=passage_count,
            rag_engine=self.embedding_client.status_info(
                allow_online=self._allow_online_embeddings is not False
            ),
            model_configured=self.model_configured,
            model_config_hint=self.model_config_hint,
        )

    def probe_embeddings(self) -> RagProbeResult:
        client = self.embedding_client
        if not self._effective_allow_online(client):
            message = (
                "当前实例未配置在线向量服务密钥，使用本地向量检索。"
                if (
                    self._allow_online_embeddings is None
                    and client.settings.embedding_provider != "local"
                    and client.settings.embedding_api_key is None
                )
                else "当前实例已禁用在线向量服务，使用本地向量检索。"
            )
            return RagProbeResult(
                status="local_fallback",
                provider="local",
                embedding_model=LOCAL_MODEL,
                dimensions=LOCAL_DIMENSIONS,
                rerank_model=client.settings.rerank_model,
                message=message,
            )
        return _sanitize_v2_probe_result(client, client.probe())

    def retrieve_evidence(
        self,
        question: str,
        region: str | None,
        as_of: date | None = None,
        *,
        workspace_id: str | None = None,
        filtered: bool = True,
        hybrid: bool = True,
        use_rerank: bool = True,
        allow_online: bool | None = None,
    ) -> tuple[list[Evidence], dict]:
        effective_day = self._as_of_provider() if as_of is None else as_of
        client = self.embedding_client
        effective_online = (
            self._effective_allow_online(client)
            if allow_online is None
            else allow_online
        )
        telemetry: dict = {}
        hits = retrieve_dual_evidence(
            question,
            region,
            effective_day,
            workspace_id=workspace_id,
            corpus_path=self._corpus_path,
            filtered=filtered,
            path=str(self._chroma_path),
            hybrid=hybrid,
            use_rerank=use_rerank,
            telemetry=telemetry,
            allow_online=effective_online,
            embedding_client=client,
        )
        return hits, telemetry

    def retrieve(
        self,
        question: str,
        region: str | None,
        as_of: date | None = None,
        *,
        workspace_id: str | None = None,
        filtered: bool = True,
        hybrid: bool = True,
        use_rerank: bool = True,
        allow_online: bool | None = None,
    ) -> KnowledgeRetrievalResult:
        effective_day = self._as_of_provider() if as_of is None else as_of
        hits, telemetry = self.retrieve_evidence(
            question,
            region,
            effective_day,
            workspace_id=workspace_id,
            filtered=filtered,
            hybrid=hybrid,
            use_rerank=use_rerank,
            allow_online=allow_online,
        )
        return KnowledgeRetrievalResult(
            query=question,
            region=region,
            as_of=effective_day,
            evidence=[to_evidence_item(item) for item in hits],
            retrieval_mode=telemetry.get("retrieval_mode"),
            embedding_backend=telemetry.get("embedding_backend"),
            reranked=bool(telemetry.get("reranked", False)),
            synthesis_available=self.model_configured,
            model_config_hint=self.model_config_hint,
        )

    def answer(
        self,
        question: str,
        region: str | None,
        as_of: date | None = None,
        *,
        workspace_id: str | None = None,
        filtered: bool = True,
        hybrid: bool = True,
        use_rerank: bool = True,
        allow_online: bool | None = None,
        model_provider: ModelProvider | None = None,
        hits_override: list[Evidence] | None = None,
    ) -> KnowledgeQueryResult:
        effective_day = self._as_of_provider() if as_of is None else as_of
        if hits_override is None:
            hits, telemetry = self.retrieve_evidence(
                question,
                region,
                effective_day,
                workspace_id=workspace_id,
                filtered=filtered,
                hybrid=hybrid,
                use_rerank=use_rerank,
                allow_online=allow_online,
            )
        else:
            hits, telemetry = list(hits_override), {}

        evidence_items = [to_evidence_item(item) for item in hits]
        provider = self._model_provider if model_provider is None else model_provider
        if provider is None:
            used_online = telemetry.get("embedding_backend") in (
                "siliconflow",
                "mixed",
            )
            if used_online:
                no_model_message = (
                    NO_MODEL_ONLINE_SYNTHESIS_MESSAGE
                    if hits
                    else NO_MODEL_ONLINE_EMPTY_MESSAGE
                )
            else:
                no_model_message = (
                    NO_MODEL_SYNTHESIS_MESSAGE if hits else NO_MODEL_EMPTY_MESSAGE
                )
            return KnowledgeQueryResult(
                query=question,
                region=region,
                as_of=effective_day,
                synthesis_available=False,
                synthesis_status="model_not_configured",
                answer=None,
                message=no_model_message,
                insufficient=True if not hits else None,
                citations=[],
                evidence=evidence_items,
                retrieval_mode=telemetry.get("retrieval_mode"),
                embedding_backend=telemetry.get("embedding_backend"),
                reranked=bool(telemetry.get("reranked", False)),
                model_config_hint=self._model_config_hint,
            )

        if not hits:
            return KnowledgeQueryResult(
                query=question,
                region=region,
                as_of=effective_day,
                synthesis_available=True,
                synthesis_status="no_evidence",
                answer=NO_EVIDENCE,
                message=None,
                insufficient=True,
                citations=[],
                evidence=[],
                retrieval_mode=telemetry.get("retrieval_mode"),
                embedding_backend=telemetry.get("embedding_backend"),
                reranked=bool(telemetry.get("reranked", False)),
                model_config_hint=None,
            )

        generated = generate_evidence_answer(
            question, region, effective_day, hits, provider
        )
        cited_set = set(generated.citations)
        by_id = {item.id: item for item in evidence_items}
        ordered_citations = [
            by_id[cid]
            for cid in generated.citations
            if cid in cited_set and cid in by_id
        ]
        return KnowledgeQueryResult(
            query=question,
            region=region,
            as_of=effective_day,
            synthesis_available=True,
            synthesis_status="generated",
            answer=generated.answer,
            message=None,
            insufficient=generated.insufficient,
            citations=ordered_citations,
            evidence=evidence_items,
            retrieval_mode=telemetry.get("retrieval_mode"),
            embedding_backend=telemetry.get("embedding_backend"),
            reranked=bool(telemetry.get("reranked", False)),
            model_config_hint=None,
        )


def _format_evidence_summary(items: list[KnowledgeEvidenceItem]) -> str:
    if not items:
        return "（未检索到相关证据片段）"
    lines = []
    for item in items:
        date_label = "生效" if item.source_kind == "official" else "导入"
        excerpt = item.text[:160] + ("…" if len(item.text) > 160 else "")
        lines.append(
            f"- [{item.source_label}] 《{item.title}》{item.article}"
            f"（{item.id}，{item.region}，{date_label} {item.effective.isoformat()}）：{excerpt}"
        )
    return "\n".join(lines)


def _format_model_content(result: KnowledgeQueryResult) -> str:
    if result.synthesis_status == "model_not_configured":
        notice = result.message or NO_MODEL_SYNTHESIS_MESSAGE
        if not result.evidence:
            return notice
        return f"{notice}\n\n检索到的证据片段：\n{_format_evidence_summary(result.evidence)}"
    if result.synthesis_status == "no_evidence":
        return result.answer or NO_EVIDENCE
    parts = [result.answer or ""]
    if result.insufficient:
        parts.append("（证据不足，不能据此推断合同义务或未记载的规则数值。）")
        if result.evidence:
            parts.append(
                f"可核验的证据片段：\n{_format_evidence_summary(result.evidence)}"
            )
    elif result.citations:
        cite_lines = []
        for item in result.citations:
            date_label = "生效" if item.source_kind == "official" else "导入"
            cite_lines.append(
                f"- [{item.source_label}] 《{item.title}》{item.article}"
                f"（{item.id}，{item.region}，{date_label} {item.effective.isoformat()}）"
            )
        parts.append("引用来源：\n" + "\n".join(cite_lines))
    return "\n\n".join(part for part in parts if part)


def _structured_from_result(result: KnowledgeQueryResult) -> dict[str, object]:
    return {
        "query": result.query,
        "region": result.region,
        "as_of": result.as_of.isoformat(),
        "synthesis_available": result.synthesis_available,
        "synthesis_status": result.synthesis_status,
        "insufficient": result.insufficient,
        "retrieved_ids": [item.id for item in result.evidence],
        "citation_ids": [item.id for item in result.citations],
        "retrieval_mode": result.retrieval_mode,
        "embedding_backend": result.embedding_backend,
        "reranked": result.reranked,
    }


def _details_from_result(result: KnowledgeQueryResult) -> dict[str, object]:
    return result.model_dump(mode="json")


def build_rental_knowledge_tool(
    *,
    db_settings: DatabaseSettings,
    service: V2KnowledgeService,
    default_region: str | None = None,
    region_resolver: Callable[[str], str | None] | None = None,
    as_of: date | Callable[[], date] | None = None,
    model_provider: ModelProvider | None = None,
    allow_online_embeddings: bool | None = None,
) -> ToolSpec:
    """Build a read-only contextual ToolSpec for rental_knowledge bound per call to ctx.scope_id."""

    def handler(
        raw_args: dict[str, object], context: ToolExecutionContext
    ) -> ToolExecutionResult:
        try:
            args = KnowledgeToolArgs.model_validate(raw_args)
        except ValidationError:
            return ToolExecutionResult(
                model_content="参数无效：请提供非空 question（最多 2000 字）和可选 region。",
                details={
                    "code": "invalid_arguments",
                    "message": "知识检索工具参数无效。",
                },
                structured={"code": "invalid_arguments"},
                is_error=True,
            )

        question = args.question.strip()
        if not question:
            return ToolExecutionResult(
                model_content="参数无效：question 不能为空。",
                details={
                    "code": "invalid_arguments",
                    "message": "知识检索问题不能为空。",
                },
                structured={"code": "invalid_arguments"},
                is_error=True,
            )

        if context.cancel_event.is_set():
            return ToolExecutionResult(
                model_content="知识检索已停止。",
                details={"code": "cancelled", "message": "知识检索已停止。"},
                structured={"code": "cancelled"},
                is_error=True,
            )

        workspace_id = context.scope_id
        if as_of is None:
            effective_day = service.default_as_of()
        elif isinstance(as_of, date):
            effective_day = as_of
        else:
            effective_day = as_of()

        with use_database_settings(db_settings, reject_v1=True):
            try:
                with connect() as connection, connection.cursor() as cursor:
                    ws_row = workspaces.require_workspace(cursor, workspace_id)
            except workspaces.WorkspaceError as error:
                return ToolExecutionResult(
                    model_content=f"工作区不可用：{error}",
                    details={"code": error.code, "message": str(error)},
                    structured={"code": error.code},
                    is_error=True,
                )

            resolved_region = (args.region or "").strip() or None
            if resolved_region is None:
                if region_resolver is not None:
                    resolved_region = region_resolver(workspace_id)
                elif default_region is not None:
                    resolved_region = default_region
                else:
                    raw_city = ws_row.get("city")
                    resolved_region = (
                        str(raw_city).strip() or None if raw_city is not None else None
                    )

            context.report_progress(
                "knowledge_search",
                {
                    "summary": f"正在检索租房法规与工作区文档（地区：{resolved_region or '全国'}）",
                    "region": resolved_region,
                },
            )
            hits, telemetry = service.retrieve_evidence(
                question,
                resolved_region,
                effective_day,
                workspace_id=workspace_id,
                allow_online=allow_online_embeddings,
            )

        if context.cancel_event.is_set():
            return ToolExecutionResult(
                model_content="知识检索已停止。",
                details={"code": "cancelled", "message": "知识检索已停止。"},
                structured={"code": "cancelled"},
                is_error=True,
            )

        try:
            result = service.answer(
                question,
                resolved_region,
                effective_day,
                workspace_id=workspace_id,
                allow_online=allow_online_embeddings,
                model_provider=model_provider,
                hits_override=hits,
            )
        except ModelProtocolError as error:
            evidence_items = [to_evidence_item(item) for item in hits]
            message = (
                f"证据综合生成失败（{error.code}）：{error}。"
                f"已检索到 {len(evidence_items)} 条证据片段供核对。"
            )
            details = {
                "query": question,
                "region": resolved_region,
                "as_of": effective_day.isoformat(),
                "synthesis_available": False,
                "synthesis_status": "generation_error",
                "error_code": error.code,
                "message": str(error),
                "answer": None,
                "citations": [],
                "evidence": [item.model_dump(mode="json") for item in evidence_items],
                "retrieved_ids": [item.id for item in evidence_items],
                "retrieval_mode": telemetry.get("retrieval_mode"),
                "embedding_backend": telemetry.get("embedding_backend"),
                "reranked": bool(telemetry.get("reranked", False)),
            }
            structured: dict[str, object] = {
                "code": error.code,
                "workspace_id": workspace_id,
                "region": resolved_region,
                "synthesis_status": "generation_error",
                "retrieved_ids": [item.id for item in evidence_items],
                "citation_ids": [],
                "retrieval_mode": telemetry.get("retrieval_mode"),
                "embedding_backend": telemetry.get("embedding_backend"),
                "reranked": bool(telemetry.get("reranked", False)),
            }
            return ToolExecutionResult(
                model_content=(
                    f"{message}\n\n{_format_evidence_summary(evidence_items)}"
                    if evidence_items
                    else message
                ),
                details=details,
                structured=structured,
                is_error=True,
            )

        merged_result = result.model_copy(
            update={
                "retrieval_mode": telemetry.get("retrieval_mode"),
                "embedding_backend": telemetry.get("embedding_backend"),
                "reranked": bool(telemetry.get("reranked", False)),
            }
        )
        structured_payload = _structured_from_result(merged_result)
        structured_payload["workspace_id"] = workspace_id
        return ToolExecutionResult(
            model_content=_format_model_content(merged_result),
            details=_details_from_result(merged_result),
            structured=structured_payload,
            is_error=False,
        )

    return ToolSpec.with_context(
        name=KNOWLEDGE_TOOL_NAME,
        description=(
            "检索工作区上传的合同、条款与笔记，以及租房法规和常识。"
            "保留完整问题；明确适用地区时填写 region。"
        ),
        input_schema=KnowledgeToolArgs.model_json_schema(),
        read_only=True,
        contextual_handler=handler,
    )


def register_rental_knowledge_tool(
    registry: ToolRegistry,
    *,
    db_settings: DatabaseSettings,
    service: V2KnowledgeService,
    default_region: str | None = None,
    region_resolver: Callable[[str], str | None] | None = None,
    as_of: date | Callable[[], date] | None = None,
    model_provider: ModelProvider | None = None,
    allow_online_embeddings: bool | None = None,
) -> ToolSpec:
    """Register contextual rental_knowledge into a #62 ToolRegistry and return the ToolSpec."""
    spec = build_rental_knowledge_tool(
        db_settings=db_settings,
        service=service,
        default_region=default_region,
        region_resolver=region_resolver,
        as_of=as_of,
        model_provider=model_provider,
        allow_online_embeddings=allow_online_embeddings,
    )
    registry.register(spec)
    return spec
