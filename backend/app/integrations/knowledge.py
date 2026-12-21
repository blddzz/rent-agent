from datetime import date
from pathlib import Path

from app.integrations import knowledge_corpus, vector_store, workspace_docs
from app.integrations.embeddings import local_embed
from app.integrations.evidence_generator import NO_EVIDENCE as NO_EVIDENCE
from app.integrations.evidence_generator import Answer as Answer
from app.integrations.evidence_generator import demo_answer as demo_answer
from app.integrations.evidence_generator import generate as generate
from app.integrations.vector_store import Evidence as Evidence
from app.integrations.vector_store import QueryVector

CORPUS: Path = knowledge_corpus.DEFAULT_KNOWLEDGE_CORPUS


def index_client(path: str):
    return vector_store.index_client(path)


# Preserve the shared client override at the compatibility facade.
workspace_docs.WorkspaceDocumentIndex.client_factory = lambda path: index_client(path)


def embed(text: str) -> list[float]:
    return local_embed(text)


def evidence() -> dict[str, Evidence]:
    return knowledge_corpus.load_corpus(CORPUS)


_load_corpus = knowledge_corpus.parse_corpus_bytes


def date_number(value: date) -> int:
    return knowledge_corpus.date_number(value)


def retrieve(
    question: str,
    region: str | None,
    as_of: date,
    *,
    filtered: bool = True,
    path: str | None = None,
    hybrid: bool = True,
    use_rerank: bool = True,
    telemetry: dict | None = None,
    allow_online: bool = True,
) -> list[Evidence]:
    hits, _ = _retrieve_official(
        question,
        region,
        as_of,
        filtered=filtered,
        path=path,
        hybrid=hybrid and filtered,
        use_rerank=use_rerank,
        telemetry=telemetry,
        allow_online=allow_online,
    )
    return hits


def _retrieve_official(
    question: str,
    region: str | None,
    as_of: date,
    *,
    filtered: bool,
    path: str | None,
    hybrid: bool,
    use_rerank: bool,
    telemetry: dict | None,
    allow_online: bool = True,
) -> tuple[list[Evidence], QueryVector]:
    return knowledge_corpus.retrieve_official(
        question,
        region,
        as_of,
        corpus_path=CORPUS,
        filtered=filtered,
        path=path,
        hybrid=hybrid,
        use_rerank=use_rerank,
        telemetry=telemetry,
        allow_online=allow_online,
        client_factory=index_client,
    )


def retrieve_dual(
    question: str,
    region: str | None,
    as_of: date,
    *,
    workspace_id: str | None = None,
    filtered: bool = True,
    path: str | None = None,
    hybrid: bool = True,
    use_rerank: bool = True,
    telemetry: dict | None = None,
) -> list[Evidence]:
    hybrid = hybrid and filtered
    official, query = _retrieve_official(
        question,
        region,
        as_of,
        filtered=filtered,
        path=path,
        hybrid=hybrid,
        use_rerank=use_rerank,
        telemetry=telemetry,
    )
    if workspace_id is None:
        return official
    private_telemetry = {} if telemetry is not None else None
    private = workspace_docs.query_workspace_documents(
        question,
        workspace_id,
        path,
        query=query,
        hybrid=hybrid,
        use_rerank=use_rerank,
        telemetry=private_telemetry,
    )
    if private_telemetry and telemetry is not None:
        telemetry["reranked"] |= private_telemetry["reranked"]
        if not official:
            telemetry["embedding_backend"] = private_telemetry["embedding_backend"]
        elif telemetry["embedding_backend"] != private_telemetry["embedding_backend"]:
            telemetry["embedding_backend"] = "mixed"
    return private + official[:4] if private else official
