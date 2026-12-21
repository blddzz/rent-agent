import re
from collections import Counter
from collections.abc import Sequence
from math import log1p

from app.integrations.embeddings import LOCAL_SPACE, EmbeddingClient

_WORDS = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+|[a-z0-9]+", re.ASCII)


def _terms(text: str) -> Counter[str]:
    terms: Counter[str] = Counter()
    for word in _WORDS.findall(text.lower()):
        if word.isascii():
            terms[word] += 1
        else:
            terms.update(word)
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


def bm25_rank(query: str, items: Sequence[tuple[str, str]]) -> list[str]:
    query_terms = _terms(query)
    if not items or not query_terms:
        return []
    documents = [(item_id, _terms(text)) for item_id, text in items]
    lengths = [terms.total() for _, terms in documents]
    average = sum(lengths) / len(documents)
    if not average:
        return []
    frequencies = Counter(
        term for _, terms in documents for term in query_terms.keys() & terms.keys()
    )
    weights = {
        term: log1p((len(documents) - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in sorted(frequencies.items())
    }
    k1, b = 1.5, 0.75
    scores = []
    for (item_id, terms), length in zip(documents, lengths, strict=True):
        norm = k1 * (1 - b + b * length / average)
        score = sum(
            weight * terms[term] * (k1 + 1) / (terms[term] + norm)
            for term, weight in weights.items()
            if term in terms
        )
        if score:
            scores.append((item_id, score))
    return [item_id for item_id, _ in sorted(scores, key=lambda row: (-row[1], row[0]))]


def rrf_fuse(
    rankings: Sequence[Sequence[str]], *, k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(dict.fromkeys(ranking), 1):
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda row: -row[1])


def rank_ids(
    question: str,
    dense: list[str],
    items: Sequence[tuple[str, str]],
    client: EmbeddingClient,
    space_key: str,
    *,
    limit: int,
    hybrid: bool,
    use_rerank: bool,
    telemetry: dict | None,
) -> list[str]:
    backend = "local" if space_key == LOCAL_SPACE else "siliconflow"
    if telemetry is not None:
        telemetry.update(
            retrieval_mode="hybrid_rrf" if hybrid else "vector",
            embedding_backend=backend,
            reranked=False,
        )
    if not hybrid:
        return dense[:limit]
    fused = rrf_fuse([dense, bm25_rank(question, items)[:10]])
    ranked = [item_id for item_id, _ in fused]
    if use_rerank and backend == "siliconflow" and len(fused) >= 2:
        # RRF scores are small by construction. Compare the gap relative to the lead
        # score so the threshold remains meaningful for different values of k.
        lead, runner_up = fused[0][1], fused[1][1]
        if (lead - runner_up) / lead < client.settings.rerank_skip_margin:
            candidate_ids = ranked[:8]
            texts = dict(items)
            results = client.rerank(
                question, [texts[item_id] for item_id in candidate_ids], top_n=5
            )
            if results:
                promoted = [candidate_ids[index] for index, _ in results]
                ranked = list(dict.fromkeys(promoted + ranked))
                if telemetry is not None:
                    telemetry["reranked"] = True
    return ranked[:limit]
