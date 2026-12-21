from datetime import date

from app.integrations.embeddings import normalize
from app.integrations.knowledge_corpus import (
    NO_EVIDENCE as NO_EVIDENCE,
)
from app.integrations.knowledge_corpus import (
    Answer as Answer,
)
from app.integrations.knowledge_corpus import (
    build_evidence_prompt,
)
from app.integrations.knowledge_corpus import (
    normalize_citations as _normalize_citations,
)
from app.integrations.model import Model, ModelError
from app.integrations.vector_store import Evidence


def _matches_private(query: str, item: Evidence) -> bool:
    text = normalize(" ".join([item.text, *item.topics]))
    return any(query[i : i + 2] in text for i in range(len(query) - 1))


def demo_answer(question: str, hits: list[Evidence]) -> Answer:
    query = normalize(question)
    eligible = [
        item
        for item in hits
        if item.source_kind == "official"
        and any(normalize(topic) in query for topic in item.topics)
    ]
    if any(
        word in query
        for word in ("增加同住人", "公积金提取额度", "公租房申请收入", "经纬度")
    ):
        eligible = [
            item
            for item in eligible
            if any(
                word in item.text
                for word in ("增加同住人", "公积金提取额度", "公租房申请收入", "经纬度")
            )
        ]
    private = [
        item
        for item in hits
        if item.source_kind == "workspace_doc" and _matches_private(query, item)
    ]
    if private:
        selected = private[:2] + eligible[:1] if eligible else private[:3]
        excerpts = [
            f"{'工作区文档' if item.source_kind == 'workspace_doc' else '官方规定'}"
            f"《{item.title}》：{item.text}〔{item.id}〕"
            for item in selected
        ]
        return Answer(
            answer="\n".join(excerpts),
            citations=[item.id for item in selected],
            insufficient=False,
        )
    if not eligible:
        return Answer(answer=NO_EVIDENCE, citations=[], insufficient=True)
    selected = eligible[:3]
    return Answer(
        answer="\n".join(f"{item.text}〔{item.id}〕" for item in selected),
        citations=[item.id for item in selected],
        insufficient=False,
    )


def generate(
    question: str,
    region: str | None,
    as_of: date,
    hits: list[Evidence],
    model: Model | None = None,
) -> Answer:
    if not hits:
        return Answer(answer=NO_EVIDENCE, citations=[], insufficient=True)
    if model is None:
        return demo_answer(question, hits)
    has_private = any(item.source_kind == "workspace_doc" for item in hits)
    system_prompt, user_content, alias_to_id, unique_suffixes = build_evidence_prompt(
        question, region, as_of, hits
    )
    payload = model.answer(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    )
    if isinstance(payload, dict) and "citations" in payload:
        payload = {
            **payload,
            "citations": _normalize_citations(
                payload["citations"],
                alias_to_id,
                unique_suffixes,
                lenient=has_private,
            ),
        }
    try:
        answer = Answer.model_validate(payload)
    except ValueError:
        raise ModelError("模型返回的知识库回答格式有误。") from None
    if (
        set(answer.citations) - {item.id for item in hits}
        or not answer.citations
        and not answer.insufficient
    ):
        raise ModelError("模型回答的引用无法核查。")
    return answer
