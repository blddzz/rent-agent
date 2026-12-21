"""Domain-agnostic compaction usage ledger types and deduplicated aggregation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal
from uuid import uuid4

from app.llm import TokenUsage

CompactionUsageOutcome = Literal[
    "committed",
    "rejected_stop",
    "empty",
    "refused",
    "invalid",
    "not_smaller",
    "over_budget",
    "discarded",
    "failed",
]


def new_summary_call_id() -> str:
    """Generate a unique per-invocation identifier for idempotent usage metering."""
    return f"sum_{uuid4().hex}"


def aggregate_compaction_usages(
    event_entries: Sequence[tuple[int | None, TokenUsage]],
    compaction_entries: Sequence[tuple[int, TokenUsage]],
) -> list[TokenUsage]:
    """Return deduplicated summary usages across ledger rows and legacy compactions.

    Ledger rows linked to a ``compaction_id`` supersede that row's ``usage_json``
    so each committed summary call is counted strictly once, while pre-ledger
    ``compactions`` rows (or raw test fixtures) remain included.
    """
    recorded_compaction_ids = {
        compaction_id for compaction_id, _ in event_entries if compaction_id is not None
    }
    usages = [usage for _, usage in event_entries]
    for compaction_id, usage in compaction_entries:
        if compaction_id not in recorded_compaction_ids:
            usages.append(usage)
    return usages
