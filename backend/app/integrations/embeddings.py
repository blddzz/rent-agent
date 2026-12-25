import hashlib
import logging
import os
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from math import hypot, isfinite, sqrt
from threading import Lock, RLock
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_SPACE = "local-char2048"
LOCAL_MODEL = "local-char-ngram-2048"
LOCAL_DIMENSIONS = 2048
BGE_MODEL = "BAAI/bge-m3"
Provider = Literal["auto", "siliconflow", "local"]
Backend = Literal["siliconflow", "local"]
FallbackReason = Literal["configured_local", "missing_api_key", "cooldown"]
logger = logging.getLogger(__name__)


class RagEmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RENT_RAG_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    embedding_provider: Provider = "auto"
    embedding_url: str = "https://api.siliconflow.cn/v1/embeddings"
    embedding_model: str = BGE_MODEL
    embedding_api_key: SecretStr | None = None
    embedding_env_file: str | None = Field(default=None, repr=False)
    rerank_enabled: bool = True
    rerank_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_skip_margin: float = Field(default=0.025, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=12.0, ge=1.0, le=60.0)
    cooldown_seconds: float = Field(default=60.0, ge=5.0, le=600.0)

    @model_validator(mode="after")
    def resolve_api_key(self):
        if self.embedding_api_key:
            return self
        values = {}
        if self.embedding_env_file:
            try:
                values = dotenv_values(self.embedding_env_file)
            except OSError:
                logger.warning("RAG credential file could not be read")
        key = values.get("RENT_RAG_EMBEDDING_API_KEY") or values.get(
            "SILICONFLOW_API_KEY"
        )
        if not key and self.embedding_provider != "local":
            key = os.getenv("SILICONFLOW_API_KEY")
        self.embedding_api_key = SecretStr(key) if key else None
        return self


class RagEngineInfo(BaseModel):
    configured_provider: Provider
    active_backend: Backend
    embedding_model: str
    dimensions: int
    hybrid_bm25_rrf: bool = True
    rerank_enabled: bool
    rerank_model: str
    cooldown_active: bool
    fallback_reason: FallbackReason | None


class RagProbeResult(BaseModel):
    status: Literal["local_fallback", "unconfigured", "ok", "error"]
    provider: Backend
    embedding_model: str
    dimensions: int
    embedding_latency_ms: int = 0
    rerank_enabled: bool = False
    rerank_model: str
    rerank_ok: bool | None = None
    rerank_latency_ms: int | None = None
    message: str


def normalize(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text.lower())


def local_embed(text: str) -> list[float]:
    text = normalize(text)
    features = Counter(
        text[index : index + n] for n in (1, 2, 3) for index in range(len(text) - n + 1)
    )
    vector = [0.0] * LOCAL_DIMENSIONS
    for term, count in features.items():
        digest = hashlib.blake2s(term.encode(), digest_size=4).digest()
        index = int.from_bytes(digest, "little") % len(vector)
        vector[index] += sqrt(count) * len(term)
    norm = sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _space_key(model: str) -> str:
    if model == BGE_MODEL:
        return "sf-baai-bge-m3"
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    digest = hashlib.sha256(model.encode()).hexdigest()[:12]
    # Preserve model identity even if distinct names sanitize to the same slug.
    slug = slug[:24].replace("-v2", "_v2").rstrip("-")
    return f"sf-{slug or 'model'}-{digest}"


def _endpoint_space_key(model: str, embedding_url: str) -> str:
    raw_url = embedding_url.strip()
    try:
        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        canonical_url = raw_url.rstrip("/")
    else:
        default_port = {"http": 80, "https": 443}.get(scheme)
        host_part = f"[{hostname}]" if ":" in hostname else hostname
        netloc = (
            f"{host_part}:{port}"
            if port is not None and port != default_port
            else host_part
        )
        query = f"?{parsed.query}" if parsed.query else ""
        canonical_url = (
            f"{scheme}://{netloc}{parsed.path.rstrip('/')}{query}"
            if scheme and hostname
            else raw_url.rstrip("/")
        )
    digest = hashlib.sha256(f"{canonical_url}\0{model}".encode()).hexdigest()[:16]
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    # Keep "-v2-" absent so workspace_docs._matches_collection partitions on the suffix marker.
    slug = slug[:20].replace("v2", "v_2").rstrip("-")
    return f"ep-{slug or 'model'}-{digest}"


def _finite_number(value: object) -> bool:
    return (type(value) is int or type(value) is float) and isfinite(value)


class _ProviderError(Exception):
    """Carries only an error code safe to record in logs and state."""


def _error_code(error: Exception) -> str:
    if isinstance(error, _ProviderError):
        return str(error)
    if isinstance(error, httpx.TimeoutException):
        return "timeout"
    if isinstance(error, (httpx.HTTPError, httpx.InvalidURL)):
        return "request_failed"
    return "invalid_response"


_PROVIDER_ERRORS = (
    _ProviderError,
    httpx.HTTPError,
    httpx.InvalidURL,
    ValueError,
    TypeError,
    KeyError,
    OverflowError,
)


class EmbeddingClient:
    def __init__(
        self,
        settings: RagEmbeddingSettings,
        *,
        include_endpoint_in_space: bool = False,
    ):
        self.settings = settings
        self._request_lock = RLock()
        self._state_lock = Lock()
        self._endpoint_scoped = include_endpoint_in_space
        self._space_key = (
            _endpoint_space_key(settings.embedding_model, settings.embedding_url)
            if include_endpoint_in_space
            else _space_key(settings.embedding_model)
        )
        self._cooldown_until = 0.0
        self.last_dimensions: int | None = None
        self.last_error: str | None = None

    def with_endpoint_space(self) -> "EmbeddingClient":
        """Return a V2 endpoint-scoped client so same-named models at different URLs never share indexes."""
        if self._endpoint_scoped:
            return self
        return EmbeddingClient(self.settings, include_endpoint_in_space=True)

    def _fallback_reason(self) -> FallbackReason | None:
        if self.settings.embedding_provider == "local":
            return "configured_local"
        if not self.settings.embedding_api_key:
            return "missing_api_key"
        if self._cooldown_until > monotonic():
            return "cooldown"
        return None

    def _http_client(self) -> httpx.Client:
        key = self.settings.embedding_api_key
        assert key
        return httpx.Client(
            timeout=self.settings.timeout_seconds,
            headers={"Authorization": f"Bearer {key.get_secret_value()}"},
        )

    @staticmethod
    def _post(client: httpx.Client, url: str, payload: dict) -> dict:
        response = client.post(url, json=payload)
        if response.status_code != 200:
            raise _ProviderError(f"http_{response.status_code}")
        body = response.json()
        if not isinstance(body, dict):
            raise _ProviderError("invalid_response")
        return body

    def _embed_online(
        self, texts: Sequence[str], batch_size: int
    ) -> list[list[float]] | None:
        vectors = []
        dimensions = self.last_dimensions
        try:
            with self._http_client() as client:
                for offset in range(0, len(texts), batch_size):
                    batch = list(texts[offset : offset + batch_size])
                    data = self._post(
                        client,
                        self.settings.embedding_url,
                        {"model": self.settings.embedding_model, "input": batch},
                    )["data"]
                    if not isinstance(data, list) or len(data) != len(batch):
                        raise _ProviderError("invalid_embedding_count")
                    indexed = {}
                    for position, row in enumerate(data):
                        if not isinstance(row, dict):
                            raise _ProviderError("invalid_response")
                        index = row.get("index", position)
                        if (
                            type(index) is not int
                            or not 0 <= index < len(batch)
                            or index in indexed
                        ):
                            raise _ProviderError("invalid_embedding_index")
                        vector = row["embedding"]
                        if not isinstance(vector, list) or not vector:
                            raise _ProviderError("invalid_embedding_vector")
                        if dimensions is None:
                            dimensions = len(vector)
                        if len(vector) != dimensions:
                            raise _ProviderError("dimension_mismatch")
                        if not all(map(_finite_number, vector)):
                            raise _ProviderError("invalid_embedding_vector")
                        norm = hypot(*vector)
                        if not norm or not isfinite(norm):
                            raise _ProviderError("invalid_embedding_vector")
                        indexed[index] = [value / norm for value in vector]
                    vectors.extend(indexed[index] for index in range(len(batch)))
        except _PROVIDER_ERRORS as error:
            error_code = _error_code(error)
            with self._state_lock:
                self.last_error = error_code
                self._cooldown_until = monotonic() + self.settings.cooldown_seconds
            logger.warning("RAG embedding request failed (%s)", error_code)
            return None
        with self._state_lock:
            self.last_dimensions = dimensions
            self.last_error = None
            self._cooldown_until = 0.0
        return vectors

    def embed_texts(
        self, texts: Sequence[str], *, batch_size: int = 32, allow_online: bool = True
    ) -> tuple[list[list[float]], str]:
        if allow_online and texts:
            with self._request_lock:
                if self._fallback_reason() is None:
                    vectors = self._embed_online(texts, max(1, min(batch_size, 32)))
                    if vectors is not None:
                        return vectors, self._space_key
        return [local_embed(text) for text in texts], LOCAL_SPACE

    def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int = 5
    ) -> list[tuple[int, float]] | None:
        with self._request_lock:
            if (
                not self.settings.rerank_enabled
                or self._fallback_reason() is not None
                or len(documents) < 2
                or top_n < 1
            ):
                return None
            return self._rerank_online(query, documents, min(top_n, len(documents)))

    def _rerank_online(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> list[tuple[int, float]] | None:
        try:
            with self._http_client() as client:
                rows = self._post(
                    client,
                    self.settings.rerank_url,
                    {
                        "model": self.settings.rerank_model,
                        "query": query,
                        "documents": list(documents),
                        "top_n": top_n,
                    },
                )["results"]
            if not isinstance(rows, list) or not 0 < len(rows) <= top_n:
                raise _ProviderError("invalid_rerank_results")
            scores = {}
            for row in rows:
                index, score = row["index"], row["relevance_score"]
                if (
                    type(index) is not int
                    or not 0 <= index < len(documents)
                    or index in scores
                    or not _finite_number(score)
                ):
                    raise _ProviderError("invalid_rerank_results")
                scores[index] = float(score)
            return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        except _PROVIDER_ERRORS as error:
            logger.warning("RAG rerank request failed (%s)", _error_code(error))
            return None

    def status_info(self, *, allow_online: bool = True) -> RagEngineInfo:
        with self._state_lock:
            reason: FallbackReason | None = (
                self._fallback_reason() if allow_online else "configured_local"
            )
            dimensions = self.last_dimensions or (
                1024 if self.settings.embedding_model == BGE_MODEL else 0
            )
            return RagEngineInfo(
                configured_provider=self.settings.embedding_provider
                if allow_online
                else "local",
                active_backend="local" if reason else "siliconflow",
                embedding_model=LOCAL_MODEL
                if reason
                else self.settings.embedding_model,
                dimensions=LOCAL_DIMENSIONS if reason else dimensions,
                rerank_enabled=reason is None and self.settings.rerank_enabled,
                rerank_model=self.settings.rerank_model,
                cooldown_active=reason == "cooldown",
                fallback_reason=reason,
            )

    def probe(self) -> RagProbeResult:
        config = self.settings
        if config.embedding_provider == "local" or not config.embedding_api_key:
            local = config.embedding_provider == "local"
            message = (
                "当前使用本地向量检索。" if local else "尚未配置 SiliconFlow API 密钥。"
            )
            return RagProbeResult(
                status="local_fallback" if local else "unconfigured",
                provider="local",
                embedding_model=LOCAL_MODEL,
                dimensions=LOCAL_DIMENSIONS,
                rerank_model=config.rerank_model,
                message=message
                + "启用在线检索请设置 RENT_RAG_EMBEDDING_PROVIDER=siliconflow，并配置 SILICONFLOW_API_KEY 或 RENT_RAG_EMBEDDING_ENV_FILE。",
            )
        question = "租赁合同需要约定哪些事项？"
        with self._request_lock:
            # An explicit probe tests live service even during automatic cooldown.
            started = monotonic()
            vectors = self._embed_online([question], 1)
            result = RagProbeResult(
                status="ok" if vectors else "error",
                provider="siliconflow",
                embedding_model=config.embedding_model,
                dimensions=len(vectors[0]) if vectors else 0,
                embedding_latency_ms=round((monotonic() - started) * 1000),
                rerank_enabled=config.rerank_enabled,
                rerank_model=config.rerank_model,
                message=(
                    "SiliconFlow 向量检索可用。"
                    if vectors
                    else "SiliconFlow 向量服务测试失败，已回退到本地向量检索。"
                ),
            )
            if config.rerank_enabled:
                started = monotonic()
                reranked = self._rerank_online(
                    question, ["合同应明确租金和租期。", "今天晴天。"], top_n=2
                )
                result.rerank_latency_ms = round((monotonic() - started) * 1000)
                result.rerank_ok = reranked is not None
                result.message += "重排序可用。" if reranked else "重排序测试失败。"
                if vectors and not reranked:
                    result.message += "检索将保留融合排序。"
            return result


@lru_cache
def get_rag_settings() -> RagEmbeddingSettings:
    return RagEmbeddingSettings()


@lru_cache
def get_embedding_client() -> EmbeddingClient:
    return EmbeddingClient(get_rag_settings())
