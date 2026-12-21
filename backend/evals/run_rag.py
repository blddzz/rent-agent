"""Standalone V2 24-question RAG evaluation runner (#75).

Supports two explicit modes:
- offline: local-only retrieval and honest no-model boundary verification (no runtime demo answers).
- model: real synthesis via an injected ModelProvider (or --provider-factory module:callable).
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import SecretStr

from app.integrations.embeddings import EmbeddingClient, RagEmbeddingSettings
from app.integrations.knowledge_corpus import DEFAULT_KNOWLEDGE_CORPUS, Answer
from app.llm import ModelProtocolError, ModelProvider
from app.rental_agent.knowledge import (
    NO_MODEL_EMPTY_MESSAGE,
    NO_MODEL_SYNTHESIS_MESSAGE,
    V2KnowledgeService,
)
from evals.grading import AS_OF, answer_grade

ROOT = Path(__file__).resolve().parent
RAG_CASES_PATH = ROOT / "rag_cases.json"


def load_rag_cases(split: Literal["all", "dev", "holdout"] = "all") -> list[dict]:
    cases = json.loads(RAG_CASES_PATH.read_text(encoding="utf-8"))
    if split == "all":
        return cases
    return [row for row in cases if row["split"] == split]


def _local_offline_embeddings() -> EmbeddingClient:
    return EmbeddingClient(
        RagEmbeddingSettings(
            _env_file=None,
            embedding_provider="local",
            embedding_api_key=SecretStr(""),
            rerank_enabled=False,
        )
    )


def _count(rows: Sequence[dict], key: str) -> dict[str, int]:
    return {"passed": sum(bool(row.get(key)) for row in rows), "total": len(rows)}


def _evaluate_case(
    case: dict,
    *,
    service: V2KnowledgeService,
    filtered: bool,
    mode: Literal["offline", "model"],
    allow_online: bool,
    evidence_map: dict,
) -> dict:
    hits, telemetry = service.retrieve_evidence(
        case["question"],
        case["region"],
        AS_OF,
        filtered=filtered,
        hybrid=filtered,
        use_rerank=filtered,
        allow_online=allow_online,
    )
    hit_ids = {item.id for item in hits}
    groups = [bool(hit_ids.intersection(group)) for group in case["evidence"]]
    inapplicable = [item.id for item in hits if not item.applies(case["region"], AS_OF)]
    result: dict = {
        "id": case["id"],
        "split": case["split"],
        "region": case["region"],
        "answer_policy": case.get("answer_policy"),
        "has_evidence": bool(groups),
        "hit_any": any(groups),
        "hit_all": all(groups),
        "retrieved": [item.id for item in hits],
        "inapplicable_retrieved": inapplicable,
        "retrieval_mode": telemetry.get("retrieval_mode"),
        "embedding_backend": telemetry.get("embedding_backend"),
        "reranked": bool(telemetry.get("reranked", False)),
    }

    if mode == "offline" and service.model_provider is None:
        query_result = service.answer(
            case["question"],
            case["region"],
            AS_OF,
            hits_override=hits,
        )
        expected_msg = NO_MODEL_SYNTHESIS_MESSAGE if hits else NO_MODEL_EMPTY_MESSAGE
        boundary_ok = (
            query_result.synthesis_available is False
            and query_result.synthesis_status == "model_not_configured"
            and query_result.answer is None
            and query_result.citations == []
            and query_result.message == expected_msg
            and bool(query_result.model_config_hint)
        )
        return result | {
            "no_model_honest": boundary_ok,
            "synthesis_status": query_result.synthesis_status,
            "passed": None,
            "regional_error": bool(inapplicable),
            "failure": None if boundary_ok else "no_model_boundary",
        }

    try:
        query_result = service.answer(
            case["question"],
            case["region"],
            AS_OF,
            hits_override=hits,
        )
        response = Answer(
            answer=query_result.answer or "",
            citations=[item.id for item in query_result.citations],
            insufficient=bool(query_result.insufficient),
        )
        grade = answer_grade(case, response, hits)
    except ModelProtocolError as error:
        return result | {
            "passed": False,
            "regional_error": False,
            "failure": "model",
            "error_code": error.code,
            "error": str(error),
        }

    result |= grade | {
        "response": response.model_dump(),
        "synthesis_status": query_result.synthesis_status,
        "failure": None,
    }
    if grade.get("review_required"):
        result["failure"] = "grading_review"
        return result
    if not grade["passed"]:
        oracle = [evidence_map[group[0]] for group in case["evidence"]]
        try:
            regenerated = service.answer(
                case["question"],
                case["region"],
                AS_OF,
                hits_override=oracle,
            )
            oracle_response = Answer(
                answer=regenerated.answer or "",
                citations=[item.id for item in regenerated.citations],
                insufficient=bool(regenerated.insufficient),
            )
            oracle_grade = answer_grade(case, oracle_response, oracle)
            result["oracle"] = oracle_response.model_dump() | {
                "passed": oracle_grade["passed"]
            }
            result["failure"] = (
                "retrieval"
                if oracle_grade["passed"] and groups and not all(groups)
                else "evidence_selection"
                if oracle_grade["passed"]
                else "generation"
            )
        except ModelProtocolError as error:
            result["failure"] = "model_oracle"
            result["oracle"] = {"error_code": error.code, "error": str(error)}
    return result


def _summarize_rows(rows: list[dict], *, answers_evaluated: bool) -> dict:
    eligible = [row for row in rows if row["has_evidence"]]
    dev_rows = [row for row in rows if row["split"] == "dev"]
    holdout_rows = [row for row in rows if row["split"] == "holdout"]
    dev_eligible = [row for row in dev_rows if row["has_evidence"]]
    holdout_eligible = [row for row in holdout_rows if row["has_evidence"]]
    abstention_rows = [row for row in rows if not row["has_evidence"]]
    deposit_rows = [row for row in rows if row.get("answer_policy")]
    summary: dict = {
        "total_cases": len(rows),
        "dev_cases": len(dev_rows),
        "holdout_cases": len(holdout_rows),
        "deposit_cases": len(deposit_rows),
        "abstention_cases": len(abstention_rows),
        "hit_at_5": _count(eligible, "hit_any"),
        "all_evidence_at_5": _count(eligible, "hit_all"),
        "dev_hit_at_5": _count(dev_eligible, "hit_any"),
        "holdout_hit_at_5": _count(holdout_eligible, "hit_any"),
        "inapplicable_retrieved": sum(
            len(row["inapplicable_retrieved"]) for row in rows
        ),
    }
    if not answers_evaluated:
        summary["no_model_boundary"] = _count(rows, "no_model_honest")
        summary["answers"] = {"passed": 0, "total": len(rows), "evaluated": False}
        return summary
    summary["answers"] = _count(rows, "passed") | {"evaluated": True}
    summary["dev_answers"] = _count(dev_rows, "passed")
    summary["holdout_answers"] = _count(holdout_rows, "passed")
    summary["deposit_answers"] = _count(deposit_rows, "passed")
    summary["grading_review"] = _count(rows, "review_required")
    summary["regional_rule_misuse"] = _count(rows, "regional_error")
    summary["abstention"] = _count(abstention_rows, "gap")
    return summary


def run_rag_eval(
    *,
    mode: Literal["offline", "model"] = "offline",
    split: Literal["all", "dev", "holdout"] = "all",
    model_provider: ModelProvider | None = None,
    embedding_client: EmbeddingClient | None = None,
    allow_online_embeddings: bool = False,
    chroma_path: Path | None = None,
    corpus_path: Path | None = None,
    workers: int = 3,
    model_label: str | None = None,
) -> dict:
    if mode == "offline" and allow_online_embeddings:
        raise ValueError("offline mode forbids online embedding calls")
    if mode == "model" and model_provider is None:
        raise ValueError("model mode requires an injected ModelProvider")

    effective_online = mode == "model" and allow_online_embeddings
    effective_corpus = (
        DEFAULT_KNOWLEDGE_CORPUS.resolve()
        if corpus_path is None
        else corpus_path.resolve()
    )
    cases = load_rag_cases(split)
    answers_evaluated = model_provider is not None

    ctx = (
        TemporaryDirectory(prefix="rent-v2-rag-eval-")
        if chroma_path is None
        else nullcontext(str(chroma_path))
    )
    with ctx as active_chroma:
        service = V2KnowledgeService(
            chroma_path=Path(active_chroma),
            corpus_path=effective_corpus,
            embedding_client=(
                embedding_client
                if embedding_client is not None
                else (_local_offline_embeddings() if not effective_online else None)
            ),
            model_provider=model_provider,
            allow_online_embeddings=effective_online,
            as_of_provider=lambda: AS_OF,
        )
        evidence_map = service.load_evidence_map()
        report_rag: dict = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for name, filtered in (("vector", False), ("filtered", True)):
                rows = list(
                    pool.map(
                        lambda case, use_filter=filtered: _evaluate_case(
                            case,
                            service=service,
                            filtered=use_filter,
                            mode=mode,
                            allow_online=effective_online,
                            evidence_map=evidence_map,
                        ),
                        cases,
                    )
                )
                report_rag[name] = {
                    "cases": rows,
                    "summary": _summarize_rows(
                        rows, answers_evaluated=answers_evaluated
                    ),
                }

    return {
        "mode": mode,
        "model": model_label
        or ("injected-provider" if model_provider is not None else "no-model-offline"),
        "case_version": "v2-rag-24",
        "corpus": effective_corpus.name,
        "as_of": AS_OF.isoformat(),
        "split": split,
        "online_embeddings": effective_online,
        "rag": report_rag,
    }


def _load_provider_factory(spec: str) -> Callable[[], ModelProvider]:
    module_name, sep, attr_name = spec.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError("--provider-factory must use 'module:callable' format")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr_name)
    if not callable(factory):
        raise ValueError(f"{spec} is not callable")
    return factory


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="V2 24-question RAG evaluation runner")
    parser.add_argument("--mode", choices=("offline", "model"), default="offline")
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chroma-path", type=Path)
    parser.add_argument("--corpus-path", type=Path)
    parser.add_argument("--provider-factory", type=str)
    parser.add_argument("--allow-online-embeddings", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "offline" and args.allow_online_embeddings:
        parser.error("离线模式禁止启用 --allow-online-embeddings")

    provider: ModelProvider | None = None
    model_label: str | None = None
    if args.mode == "model":
        if not args.provider_factory:
            parser.error(
                "真实模型模式需要通过 --provider-factory module:callable 注入 ModelProvider（未自动读取 .env 或调用外部网络）"
            )
        try:
            provider = _load_provider_factory(args.provider_factory)()
        except Exception as error:
            parser.error(f"无法加载 ModelProvider 工厂：{type(error).__name__}")
        model_label = args.provider_factory

    report = run_rag_eval(
        mode=args.mode,
        split=args.split,
        model_provider=provider,
        allow_online_embeddings=args.allow_online_embeddings,
        chroma_path=args.chroma_path,
        corpus_path=args.corpus_path,
        workers=args.workers,
        model_label=model_label,
    )
    output = args.output or ROOT / "results" / f"rag_v2_{args.mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output}")
    print(
        json.dumps(
            {name: value["summary"] for name, value in report["rag"].items()},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
