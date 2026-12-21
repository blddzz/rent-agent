"""Read-only V2 model configuration and evaluation report query router."""

import json
import re
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter
from fastapi.routing import APIRoute

from app.rental_agent.model_config import V2ModelConfigView

_DEFAULT_EVAL_RESULTS_DIR = Path(__file__).resolve().parents[2] / "evals" / "results"
_TOOL_METRICS = {
    "extraction",
    "screening",
    "schedule",
    "tool",
    "tool_choice",
    "model_tool_choice",
    "parameters",
    "end_to_end",
}
_RAG_METRICS = {
    "hit_at_5",
    "all_evidence_at_5",
    "dev_hit_at_5",
    "holdout_hit_at_5",
    "answers",
    "dev_answers",
    "holdout_answers",
    "deposit_answers",
    "grading_review",
    "regional_rule_misuse",
    "abstention",
    "no_model_boundary",
}
_RAG_COUNTS = {
    "total_cases",
    "dev_cases",
    "holdout_cases",
    "deposit_cases",
    "abstention_cases",
    "inapplicable_retrieved",
}
_SECRET = re.compile(r"sk-|AIza|gh[pousr]_|github_pat_|AKIA", re.IGNORECASE)


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _summary(section: object, *, rag: bool = False) -> dict[str, object]:
    raw = section.get("summary") if isinstance(section, dict) else None
    if not isinstance(raw, dict):
        return {}
    result: dict[str, object] = {}
    metrics = _RAG_METRICS if rag else _TOOL_METRICS
    for key, entry in raw.items():
        if rag and key in _RAG_COUNTS and _is_count(entry):
            result[key] = entry
        elif key in metrics and isinstance(entry, dict):
            passed, total = entry.get("passed"), entry.get("total")
            if not (_is_count(passed) and _is_count(total)):
                continue
            metric = {"passed": passed, "total": total}
            if isinstance(entry.get("evaluated"), bool):
                metric["evaluated"] = entry["evaluated"]
            result[key] = metric
    return result


def _report_summary(raw: object) -> dict[str, object]:
    if not isinstance(raw, dict):
        return {}
    report: dict[str, object] = {}
    if raw.get("suite") == "offline" and _is_count(raw.get("passed")):
        report.update(suite="offline", passed=raw["passed"])
    if tools := _summary(raw.get("tools")):
        report["tools"] = {"summary": tools}
    rag = raw.get("rag")
    if isinstance(rag, dict):
        sections = {}
        for name in ("vector", "filtered"):
            if summary := _summary(rag.get(name), rag=True):
                sections[name] = {"summary": summary}
        if sections:
            report["rag"] = sections
    if not report:
        return {}

    if raw.get("mode") in ("demo", "model", "offline"):
        report["mode"] = raw["mode"]
    if raw.get("split") in ("all", "dev", "holdout"):
        report["split"] = raw["split"]
    if isinstance(raw.get("online_embeddings"), bool):
        report["online_embeddings"] = raw["online_embeddings"]
    as_of = raw.get("as_of")
    if isinstance(as_of, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", as_of):
        report["as_of"] = as_of
    for key in ("model", "case_version", "corpus"):
        value = raw.get(key)
        if (
            isinstance(value, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", value)
            and ".." not in value
            and not _SECRET.search(value)
        ):
            report[key] = value
    return report


def read_evaluation_reports(
    results_dir: Path | None = None,
) -> dict[str, list[object]]:
    directory = results_dir if results_dir is not None else _DEFAULT_EVAL_RESULTS_DIR
    if not directory.is_dir():
        return {"reports": []}
    reports: list[object] = []
    for path in sorted(directory.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if report := _report_summary(raw):
            reports.append(report)
    return {"reports": reports}


def create_v2_model_router(
    get_model_config_view: Callable[[], V2ModelConfigView],
    *,
    route_class: type[APIRoute],
    evaluation_results_dir: Path | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v2", route_class=route_class)

    @router.get("/model-config")
    def get_v2_model_config() -> V2ModelConfigView:
        return get_model_config_view()

    @router.get("/evaluation")
    def get_v2_evaluation() -> dict[str, list[object]]:
        return read_evaluation_reports(evaluation_results_dir)

    return router
