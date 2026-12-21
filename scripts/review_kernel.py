"""Check architecture layering across backend layers and print concise governance leads."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from arch_governance import (  # noqa: E402
    DEFAULT_FRONTEND_MAX_LINES,
    DEFAULT_MAX_COMPLEXITY,
    DEFAULT_MAX_LINES,
    DEFAULT_REVIEW_LIMIT,
    DOMAIN,
    analyze_python_source,
    audit_repository,
    check_layer_rules,
    format_report,
)

__all__ = ["DOMAIN", "FORBIDDEN", "ROOT", "inspect_module", "main"]

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"rental", "rental_agent", "agent", "api", "v2_main"}


def inspect_module(path: Path, source: bytes) -> Iterator[tuple[str, int, str]]:
    """Inspect a single module using the shared governance analysis and layer rules."""
    parts = path.parts
    rel = (
        Path(*parts[parts.index("backend") :])
        if "backend" in parts
        else Path("backend") / path
    )
    analysis = analyze_python_source(rel.as_posix(), source)
    if analysis is None:
        return
    if analysis.syntax_error is not None:
        yield "ERROR", 1, f"syntax error: {analysis.syntax_error}"
        return

    for violation in check_layer_rules(analysis):
        yield "ERROR", violation.lineno, violation.message

    for lead in analysis.domain_terms:
        yield "REVIEW", lead.lineno, f"domain term {lead.term}"

    for fn in analysis.functions.values():
        if fn.lines >= DEFAULT_MAX_LINES:
            yield "REVIEW", fn.lineno, f"{fn.qname} spans {fn.lines} lines"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check deterministic architecture layer rules and report diff-aware quality leads."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (defaults to repo root).",
    )
    parser.add_argument(
        "--baseline",
        default="HEAD",
        help="Git baseline commit/ref to compare against (default: HEAD, 'none' to disable).",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Disable git baseline diffing and inspect full repository snapshot.",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Show all new/grown risk leads plus unchanged baseline debt and fixed items.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_REVIEW_LIMIT,
        help=f"Maximum risk leads printed in concise mode (0 for unlimited, default: {DEFAULT_REVIEW_LIMIT}).",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=DEFAULT_MAX_LINES,
        help=f"Function line-span review threshold (default: {DEFAULT_MAX_LINES}).",
    )
    parser.add_argument(
        "--max-complexity",
        type=int,
        default=DEFAULT_MAX_COMPLEXITY,
        help=f"Function McCabe complexity review threshold (default: {DEFAULT_MAX_COMPLEXITY}).",
    )
    parser.add_argument(
        "--frontend-max-lines",
        type=int,
        default=DEFAULT_FRONTEND_MAX_LINES,
        help=f"Frontend source file-growth review threshold (default: {DEFAULT_FRONTEND_MAX_LINES}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full structured JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = args.root.resolve()

    kernel_dir = root / "backend/app/agent_core"
    if not kernel_dir.is_dir() or not any(kernel_dir.rglob("*.py")):
        raise SystemExit("No agent_core sources found")

    baseline_ref = "none" if args.no_baseline else args.baseline
    explicit_baseline = (not args.no_baseline) and (args.baseline != "HEAD")
    report = audit_repository(
        root,
        baseline_ref=baseline_ref,
        explicit_baseline=explicit_baseline,
        max_lines=args.max_lines,
        max_complexity=args.max_complexity,
        frontend_max_lines=args.frontend_max_lines,
    )

    if args.json:
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        print(format_report(report, detail=args.detail, limit=args.limit))

    return int(bool(report.blocking_errors or report.syntax_errors))


if __name__ == "__main__":
    raise SystemExit(main())
