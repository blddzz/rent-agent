"""Rental-domain rolling summary prompts, bounded tool previews, and V2 wiring."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from app.agent_core import (
    ContextPolicy,
    SessionEventBus,
    ToolRegistry,
)
from app.agent_core.compaction import (
    MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    ModelSummaryGenerator,
    SummaryCoordinator,
    SummaryRequest,
    default_tool_preview,
    format_archived_messages,
    is_summary_refusal,
)
from app.db import DatabaseSettings
from app.llm import ModelMessage, ModelProvider, TextBlock

_VERBOSE_ITEM_KEYS = (
    "description",
    "source_note",
    "verification_note",
    "note",
    "notes",
    "highlights",
    "raw_text",
    "detail_text",
    "excerpt",
    "content",
)

_RENTAL_SUMMARY_SECTIONS: tuple[tuple[str, str], ...] = (
    (
        "临时条件与排除",
        "保留仍生效的临时条件、例外范围（如仅某个行政区放宽预算、其他区仍按长期条件）和仅本次排除的房源 ID；若新归档内容明确撤销或恢复原条件，必须更新为最新状态并写明已撤销/恢复。不得把临时条件写成长期条件。",
    ),
    (
        "关键房源与待核实事项",
        "优先保留原序号（#n）、房源 ID / snapshot_id、标题、月租、租期、快照日期、来源与核验/报价冲突状态；若工具预览标记了省略，注明可回查原工具轨迹，不得把被省略项当成不存在。",
    ),
    (
        "操作与审批结果",
        "逐项记录已保存、失败、未勾选授权（unauthorized）、已拒绝、已取消、已预约/改期/取消等结果及失败原因。",
    ),
    (
        "未完成事项",
        "列出尚未完成的目标、待确认或待核实的问题。",
    ),
    (
        "事实基准声明",
        "明确说明以上仅为历史参考摘要，工作区长期条件与当前实时工具结果为准；指代不清时必须回查原工具轨迹或向租客追问。",
    ),
)
_RENTAL_SECTION_TITLES: tuple[str, ...] = tuple(
    title for title, _ in _RENTAL_SUMMARY_SECTIONS
)
_RENTAL_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?([1-5])\s*[.、．]\s*([^:\n：*]+?)\s*"
    r"(?:[:：]\s*(?:\*{1,2})?|(?:\*{1,2})\s*[:：]?|\s*$)\s*(.*)$"
)
_SUBSTANTIVE_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff]")
_EMPTY_BASELINE_VALUES = frozenset({"无", "暂无", "n/a", "none", "null"})
_CHEAPEST_SUMMARY_FIELDS: tuple[tuple[str, str], ...] = (
    ("cheapest_qualified", "合格最低"),
    ("cheapest_pending", "待补全最低"),
)

_RENTAL_SUMMARY_SYSTEM_PROMPT = (
    "你是租房助手的会话摘要器。请将【已有旧摘要】与【本次新归档对话】合并为一份不超过 {max_chars} 字的五段增量滚动摘要。\n"
    "不要调用工具，不要虚构未出现的事实，严格按以下五段标题输出：\n\n"
    + "\n".join(
        f"{idx}. {title}：{guide}"
        for idx, (title, guide) in enumerate(_RENTAL_SUMMARY_SECTIONS, start=1)
    )
    + "\n"
)


def validate_rental_summary(summary_text: str, request: SummaryRequest) -> str | None:
    """Validate that a rental summary is non-refusing and contains all 5 ordered sections."""
    del request
    text = summary_text.strip()
    if not text:
        return "summary_empty"
    if is_summary_refusal(text):
        return "summary_refused"

    sections: list[tuple[int, str, list[str]]] = []
    preamble: list[str] = []
    for raw_line in text.splitlines():
        match = _RENTAL_SECTION_HEADER_RE.match(raw_line)
        if match:
            index = int(match.group(1))
            title = match.group(2).strip()
            inline_body = match.group(3).strip()
            if title != _RENTAL_SECTION_TITLES[index - 1]:
                return "summary_incomplete"
            sections.append((index, title, [inline_body] if inline_body else []))
        elif sections:
            sections[-1][2].append(raw_line)
        elif raw_line.strip():
            preamble.append(raw_line.strip())

    if preamble:
        if is_summary_refusal("\n".join(preamble)):
            return "summary_refused"
        return "summary_incomplete"
    if [idx for idx, _, _ in sections] != [1, 2, 3, 4, 5]:
        return "summary_incomplete"

    for idx, _, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body or not _SUBSTANTIVE_CHAR_RE.search(body):
            return "summary_incomplete"
        if is_summary_refusal(body):
            return "summary_refused"
        if idx == 5 and body.rstrip("。；;.!！ ").lower() in _EMPTY_BASELINE_VALUES:
            return "summary_incomplete"
    return None


def _short(value: object, limit: int) -> tuple[str, bool]:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text, False
    return text[: max(1, limit - 1)] + "…", True


def _format_packed_output(
    header_lines: Sequence[str],
    item_lines: Sequence[str],
    *,
    max_chars: int,
    omitted_details: bool = False,
    dense_lines: Sequence[str] | None = None,
    tail_items: Sequence[str] = (),
    tail_label: str = "排除ID",
    indexed_item_headers: Mapping[str, tuple[str, int]] | None = None,
) -> str:
    """Pack header, priority lines, item lines, and tail IDs whole within max_chars."""
    if max_chars <= 0:
        return ""

    raw_headers = [line for line in header_lines if line]
    core_raw = raw_headers[0] if raw_headers else ""
    priority_lines = raw_headers[1:]
    short_note = "…（已省略，可回查原工具轨迹）"

    def _join_parts(
        core: str,
        kept_priority: Sequence[str],
        kept_items: Sequence[str],
        kept_tail: Sequence[str],
        note: str,
    ) -> str:
        parts: list[str] = []
        if core:
            parts.append(core)
        parts.extend(kept_priority)
        parts.extend(kept_items)
        if kept_tail:
            parts.append(f"{tail_label}={','.join(kept_tail)}")
        if note:
            parts.append(note)
        return "\n".join(parts)

    def _render_best(
        core: str,
        kept_priority: Sequence[str],
        kept_items: Sequence[str],
        kept_tail: Sequence[str],
        *,
        dropped_priority: int,
        dropped_items: int,
        total_items: int,
        dropped_tail: int,
        total_tail: int,
        core_trimmed: bool,
        has_extra_omission: bool,
        kept_item_indexes: Sequence[int],
    ) -> str | None:
        omissions: list[str] = []
        if dropped_items > 0:
            omissions.append(f"其余 {dropped_items} 项已省略（共 {total_items} 项）")
        if dropped_priority > 0 or core_trimmed:
            omissions.append("部分摘要信息已省略")
        if dropped_tail > 0:
            omissions.append(
                f"其余 {dropped_tail} 项{tail_label}已省略（共 {total_tail} 项）"
            )
        if has_extra_omission:
            omissions.append("长描述/详情已省略")
        retained_indexes = set(kept_item_indexes)
        rendered_priority = [
            indexed_item_headers[line][0]
            if indexed_item_headers is not None
            and line in indexed_item_headers
            and indexed_item_headers[line][1] not in retained_indexes
            else line
            for line in kept_priority
        ]
        if not omissions:
            rendered = _join_parts(core, rendered_priority, kept_items, kept_tail, "")
            return rendered if len(rendered) <= max_chars else None
        full_note = "…（" + "；".join(omissions) + "，可回查原工具轨迹）"
        for note in (full_note, short_note):
            rendered = _join_parts(core, rendered_priority, kept_items, kept_tail, note)
            if len(rendered) <= max_chars:
                return rendered
        return None

    def _assemble(
        lines: Sequence[str], has_extra_omission: bool
    ) -> tuple[str, int, int]:
        total_items = len(lines)
        total_tail = len(tail_items)
        full_fit = _render_best(
            core_raw,
            priority_lines,
            lines,
            tail_items,
            dropped_priority=0,
            dropped_items=0,
            total_items=total_items,
            dropped_tail=0,
            total_tail=total_tail,
            core_trimmed=False,
            has_extra_omission=has_extra_omission,
            kept_item_indexes=range(total_items),
        )
        if full_fit is not None:
            return full_fit, total_items, 0

        core = core_raw
        core_trimmed = False
        if (
            _render_best(
                core,
                [],
                [],
                [],
                dropped_priority=len(priority_lines),
                dropped_items=total_items,
                total_items=total_items,
                dropped_tail=total_tail,
                total_tail=total_tail,
                core_trimmed=False,
                has_extra_omission=has_extra_omission,
                kept_item_indexes=(),
            )
            is None
        ):
            tokens = core_raw.split()
            core = ""
            core_trimmed = bool(tokens)
            for end in range(len(tokens) - 1, 0, -1):
                candidate_core = " ".join(tokens[:end])
                if (
                    _render_best(
                        candidate_core,
                        [],
                        [],
                        [],
                        dropped_priority=len(priority_lines),
                        dropped_items=total_items,
                        total_items=total_items,
                        dropped_tail=total_tail,
                        total_tail=total_tail,
                        core_trimmed=True,
                        has_extra_omission=has_extra_omission,
                        kept_item_indexes=(),
                    )
                    is not None
                ):
                    core = candidate_core
                    break

        kept_priority: list[str] = []
        dropped_priority = 0
        for idx, pline in enumerate(priority_lines):
            remaining_prio = len(priority_lines) - (idx + 1)
            if (
                _render_best(
                    core,
                    [*kept_priority, pline],
                    [],
                    [],
                    dropped_priority=dropped_priority + remaining_prio,
                    dropped_items=total_items,
                    total_items=total_items,
                    dropped_tail=total_tail,
                    total_tail=total_tail,
                    core_trimmed=core_trimmed,
                    has_extra_omission=has_extra_omission,
                    kept_item_indexes=(),
                )
                is not None
            ):
                kept_priority.append(pline)
            else:
                dropped_priority += 1

        kept_items: list[str] = []
        kept_item_indexes: list[int] = []
        dropped_items = 0
        for idx, line in enumerate(lines):
            remaining_items = total_items - (idx + 1)
            if (
                _render_best(
                    core,
                    kept_priority,
                    [*kept_items, line],
                    [],
                    dropped_priority=dropped_priority,
                    dropped_items=remaining_items,
                    total_items=total_items,
                    dropped_tail=total_tail,
                    total_tail=total_tail,
                    core_trimmed=core_trimmed,
                    has_extra_omission=has_extra_omission,
                    kept_item_indexes=[*kept_item_indexes, idx],
                )
                is not None
            ):
                kept_items.append(line)
                kept_item_indexes.append(idx)
            else:
                dropped_items = total_items - idx
                break

        kept_tail: list[str] = []
        dropped_tail = 0
        for idx, t_item in enumerate(tail_items):
            remaining_tail = total_tail - (idx + 1)
            if (
                _render_best(
                    core,
                    kept_priority,
                    kept_items,
                    [*kept_tail, t_item],
                    dropped_priority=dropped_priority,
                    dropped_items=dropped_items,
                    total_items=total_items,
                    dropped_tail=remaining_tail,
                    total_tail=total_tail,
                    core_trimmed=core_trimmed,
                    has_extra_omission=has_extra_omission,
                    kept_item_indexes=kept_item_indexes,
                )
                is not None
            ):
                kept_tail.append(t_item)
            else:
                dropped_tail = total_tail - idx
                break

        result = _render_best(
            core,
            kept_priority,
            kept_items,
            kept_tail,
            dropped_priority=dropped_priority,
            dropped_items=dropped_items,
            total_items=total_items,
            dropped_tail=dropped_tail,
            total_tail=total_tail,
            core_trimmed=core_trimmed,
            has_extra_omission=has_extra_omission,
            kept_item_indexes=kept_item_indexes,
        )
        if result is None:
            result = short_note[:max_chars]
        return result, len(kept_items), dropped_items

    primary_text, primary_kept, primary_dropped = _assemble(item_lines, omitted_details)
    if dense_lines is not None and item_lines and primary_dropped > 0:
        dense_text, dense_kept, _ = _assemble(dense_lines, True)
        if dense_kept > primary_kept:
            return dense_text
    return primary_text


def _format_listing_identifier(ident: str, snap_id: str) -> str:
    """Keep full listing and snapshot identifiers without silent prefix slicing."""
    if ident and snap_id:
        return f"{ident}(snap:{snap_id})"
    if ident:
        return ident
    if snap_id:
        return f"snap:{snap_id}"
    return "无ID"


def _format_cheapest_headers(
    source: Mapping[str, object],
) -> tuple[list[str], dict[str, tuple[str, int]]]:
    headers: list[str] = []
    indexed_headers: dict[str, tuple[str, int]] = {}
    items = source.get("items")
    for key, label in _CHEAPEST_SUMMARY_FIELDS:
        entry = source.get(key)
        if isinstance(entry, Mapping):
            ident = str(entry.get("id") or entry.get("listing_id") or "")
            snap = str(entry.get("snapshot_id") or "")
            id_text = _format_listing_identifier(ident, snap)
            line = f"{label}=id:{id_text} {entry.get('monthly_rent_cny', '')}元"
            index = entry.get("items_index")
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and index >= 0
                and isinstance(items, list)
                and index < len(items)
                and isinstance(items[index], Mapping)
                and items[index].get("id") == ident
                and items[index].get("monthly_rent_cny")
                == entry.get("monthly_rent_cny")
                and sum(
                    isinstance(item, Mapping) and item.get("id") == ident
                    for item in items
                )
                == 1
            ):
                indexed_line = f"{line} items[{index}]"
                indexed_headers[indexed_line] = (line, index)
                line = indexed_line
            headers.append(line)
    return headers, indexed_headers


def _listing_item_lines(
    label: str, items: object, *, start_index: int = 1
) -> tuple[list[str], list[str], bool]:
    if not isinstance(items, list) or not items:
        return [], [], False
    normal: list[str] = []
    dense: list[str] = []
    omitted = False
    for offset, raw in enumerate(items):
        ordinal = start_index + offset
        if not isinstance(raw, Mapping):
            text, cut = _short(raw, 40)
            omitted = omitted or cut
            normal.append(f"#{ordinal} [{label}] {text}")
            dense.append(f"#{ordinal} {text}")
            continue
        if any(raw.get(key) for key in _VERBOSE_ITEM_KEYS):
            omitted = True
        ident = str(raw.get("id") or raw.get("listing_id") or "")
        snap_id = str(raw.get("snapshot_id") or "")
        id_token = _format_listing_identifier(ident, snap_id)
        title_raw = raw.get("title")
        title_part = ""
        if title_raw:
            t_short, t_cut = _short(title_raw, 20)
            omitted = omitted or t_cut
            title_part = f" {t_short}"
        district = raw.get("district")
        rent = raw.get("monthly_rent_cny")
        lease = raw.get("min_lease_months")
        snap_date = raw.get("snapshot_date")
        source_kind = raw.get("source_kind")
        avail = (
            raw.get("verification_status")
            or raw.get("availability_status")
            or raw.get("status")
        )
        reason = (
            raw.get("exclusion_reasons")
            or raw.get("reason")
            or raw.get("exclusion_reason")
        )
        missing = raw.get("missing_fields") or raw.get("missing_cost_fields")

        fields = [f"#{ordinal} [{label}] id={id_token}{title_part}"]
        dense_fields = [f"#{ordinal} {id_token}"]
        if district:
            fields.append(str(district))
        if rent is not None:
            fields.append(f"{rent}元")
            dense_fields.append(f"{rent}元")
        if lease is not None:
            fields.append(f"租期{lease}月")
        if raw.get("known_monthly_total_cny") is not None:
            fields.append(f"已知月费{raw['known_monthly_total_cny']}元")
        if raw.get("commute_minutes") is not None:
            fields.append(f"通勤{raw['commute_minutes']}分")
        if snap_date:
            fields.append(f"快照{snap_date}")
            dense_fields.append(str(snap_date))
        if source_kind:
            fields.append(str(source_kind))
        if avail:
            fields.append(str(avail))
            dense_fields.append(str(avail))
        if raw.get("quote_conflict") or raw.get("rent_quote_conflict"):
            fields.append("报价冲突")
        if missing:
            miss_text, m_cut = _short(missing, 30)
            omitted = omitted or m_cut
            fields.append(f"缺:{miss_text}")
        if reason:
            r_text, r_cut = _short(reason, 30)
            omitted = omitted or r_cut
            fields.append(f"原因:{r_text}")
        normal.append(" ".join(fields))
        dense.append(" ".join(dense_fields))
    return normal, dense, omitted


def _format_search_preview(data: Mapping[str, object], max_chars: int) -> str:
    raw_stats = data.get("stats")
    stats: Mapping[str, object] = raw_stats if isinstance(raw_stats, Mapping) else {}
    raw_criteria = data.get("applied_criteria")
    criteria: Mapping[str, object] = (
        raw_criteria if isinstance(raw_criteria, Mapping) else {}
    )
    header_parts = [f"scope={data.get('scope', '')}"]
    for key in (
        "stats_scope",
        "display_scope",
        "page",
        "matched_count",
        "pending_count",
        "excluded_count",
        "total_candidates_scanned",
    ):
        if key in stats and stats[key] is not None:
            header_parts.append(f"{key}={stats[key]}")
    if data.get("partial"):
        header_parts.append("partial=true")
    headers = [" ".join(header_parts)]
    cheapest_headers, _ = _format_cheapest_headers(stats)
    headers.extend(cheapest_headers)
    exclude_ids: list[str] = []
    if criteria:
        crit_keys = (
            "city",
            "district",
            "max_monthly_rent_cny",
            "lease_months",
        )
        compact_crit = {
            k: criteria[k] for k in crit_keys if criteria.get(k) not in (None, "", [])
        }
        if compact_crit:
            headers.append(
                "条件="
                + json.dumps(compact_crit, ensure_ascii=False, separators=(",", ":"))
            )
        raw_excludes = criteria.get("exclude_ids")
        if isinstance(raw_excludes, list):
            exclude_ids = [str(eid) for eid in raw_excludes if eid not in (None, "")]
    if data.get("empty_reason"):
        headers.append(f"empty_reason={_short(data['empty_reason'], 80)[0]}")
    omitted = bool(data.get("excluded_truncated"))
    raw_warnings = data.get("warnings")
    if isinstance(raw_warnings, list) and raw_warnings:
        w_text, w_cut = _short("；".join(str(w) for w in raw_warnings), 80)
        omitted = omitted or w_cut
        headers.append(f"warnings={w_text}")

    lines: list[str] = []
    dense: list[str] = []
    for label, key in (
        ("合格", "matches"),
        ("待补全", "pending_confirmation"),
        ("排除", "excluded"),
    ):
        n_lines, d_lines, item_omitted = _listing_item_lines(label, data.get(key))
        lines.extend(n_lines)
        dense.extend(d_lines)
        omitted = omitted or item_omitted
    return _format_packed_output(
        headers,
        lines,
        max_chars=max_chars,
        omitted_details=omitted,
        dense_lines=dense,
        tail_items=exclude_ids,
        tail_label="排除ID",
    )


def _format_compare_preview(data: Mapping[str, object], max_chars: int) -> str:
    header_parts = [
        f"scope={data.get('scope', '')}",
        f"stats_scope={data.get('stats_scope', '')}",
        f"display_scope={data.get('display_scope', '')}",
        f"page={data.get('page', '')}",
        f"total={data.get('total', '')}",
        f"qualified={data.get('qualified_count', '')}",
        f"incomplete={data.get('incomplete_count', '')}",
        f"excluded={data.get('excluded_count', '')}",
    ]
    headers = [" ".join(header_parts)]
    cheapest_headers, indexed_headers = _format_cheapest_headers(data)
    headers.extend(cheapest_headers)
    lines, dense, omitted = _listing_item_lines("比较", data.get("items"))
    return _format_packed_output(
        headers,
        lines,
        max_chars=max_chars,
        omitted_details=omitted,
        dense_lines=dense,
        indexed_item_headers=indexed_headers,
    )


def _format_save_preview(data: Mapping[str, object], max_chars: int) -> str:
    headers = [
        f"status={data.get('status', '')} outcome={data.get('outcome', '')} narrowed={data.get('narrowed', False)}"
    ]
    raw_items = data.get("items")
    lines: list[str] = []
    dense: list[str] = []
    omitted = False
    if isinstance(raw_items, list):
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, Mapping):
                txt, cut = _short(item, 40)
                omitted = omitted or cut
                lines.append(f"#{idx} {txt}")
                dense.append(f"#{idx} {txt}")
                continue
            if any(item.get(key) for key in _VERBOSE_ITEM_KEYS):
                omitted = True
            snap = str(item.get("snapshot_id") or "")
            lid = str(item.get("listing_id") or "")
            status = str(item.get("status") or "")
            snap_date = str(item.get("snapshot_date") or "")
            reason = item.get("reason") or item.get("error") or item.get("message")
            parts = [f"#{idx}"]
            dense_parts = [f"#{idx}"]
            if lid:
                parts.append(f"id={lid}")
                dense_parts.append(lid)
            if snap:
                parts.append(f"snap={snap}")
                dense_parts.append(f"snap={snap}")
            if status:
                parts.append(f"status={status}")
                dense_parts.append(status)
            if snap_date:
                parts.append(f"快照{snap_date}")
            if reason:
                r_txt, r_cut = _short(reason, 40)
                omitted = omitted or r_cut
                parts.append(f"reason={r_txt}")
                dense_parts.append(r_txt)
            lines.append(" ".join(parts))
            dense.append(" ".join(dense_parts))
    return _format_packed_output(
        headers,
        lines,
        max_chars=max_chars,
        omitted_details=omitted,
        dense_lines=dense,
    )


def _format_viewings_preview(data: Mapping[str, object], max_chars: int) -> str:
    raw_appts = data.get("appointments")
    appts: list[object] = raw_appts if isinstance(raw_appts, list) else []
    raw_drafts = data.get("drafts")
    drafts: list[object] = raw_drafts if isinstance(raw_drafts, list) else []
    raw_avails = data.get("availabilities")
    avails: list[object] = raw_avails if isinstance(raw_avails, list) else []
    headers = [f"已确认预约={len(appts)} 草稿={len(drafts)} 在租状态记录={len(avails)}"]
    lines: list[str] = []
    dense: list[str] = []
    omitted = False
    for idx, item in enumerate(appts, start=1):
        if isinstance(item, Mapping):
            raw_slot = item.get("slot")
            slot: Mapping[str, object] = (
                raw_slot if isinstance(raw_slot, Mapping) else {}
            )
            start = slot.get("starts_at") or item.get("starts_at") or ""
            lid = item.get("listing_id") or ""
            aid = item.get("id") or ""
            st = item.get("status") or ""
            lines.append(f"#{idx} [预约] id={aid} listing={lid} {start} {st}")
            dense.append(f"#{idx} {aid} {lid} {st}")
    for idx, item in enumerate(drafts, start=1):
        if isinstance(item, Mapping):
            did = item.get("id") or ""
            op = item.get("operation") or ""
            lid = item.get("listing_id") or ""
            lines.append(f"#{idx} [草稿] id={did} op={op} listing={lid}")
            dense.append(f"#{idx} 草稿:{did} {op}")
    for idx, item in enumerate(avails, start=1):
        if isinstance(item, Mapping):
            lid = item.get("listing_id") or ""
            st = item.get("availability_status") or item.get("status") or ""
            note = item.get("source_note")
            if note:
                omitted = True
            lines.append(f"#{idx} [在租] listing={lid} {st}")
            dense.append(f"#{idx} {lid}:{st}")
    return _format_packed_output(
        headers,
        lines,
        max_chars=max_chars,
        omitted_details=omitted,
        dense_lines=dense,
    )


def format_rental_tool_preview(
    tool_name: str,
    content: str,
    *,
    is_error: bool,
    max_chars: int = MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
) -> str:
    """Format an archived rental tool result within max_chars without hiding late IDs."""
    if not content:
        return ""
    try:
        parsed = json.loads(content)
    except ValueError:
        return default_tool_preview(
            tool_name, content, is_error=is_error, max_chars=max_chars
        )
    if not isinstance(parsed, Mapping):
        return default_tool_preview(
            tool_name, content, is_error=is_error, max_chars=max_chars
        )
    if is_error:
        return default_tool_preview(
            tool_name, content, is_error=True, max_chars=max_chars
        )

    if tool_name == "search_listings":
        result = _format_search_preview(parsed, max_chars)
    elif tool_name == "compare_listings":
        result = _format_compare_preview(parsed, max_chars)
    elif tool_name == "save_external_candidate":
        result = _format_save_preview(parsed, max_chars)
    elif tool_name == "list_viewings":
        result = _format_viewings_preview(parsed, max_chars)
    else:
        return default_tool_preview(
            tool_name, content, is_error=False, max_chars=max_chars
        )
    return result


def build_rental_summary_messages(request: SummaryRequest) -> tuple[ModelMessage, ...]:
    """Build five-section incremental summary messages with placeholders and no images."""
    system_prompt = _RENTAL_SUMMARY_SYSTEM_PROMPT.format(max_chars=request.max_chars)
    old_summary = (request.previous_summary or "").strip() or "（无）"
    archived_text = format_archived_messages(
        request.messages,
        preview_formatter=format_rental_tool_preview,
        max_tool_preview_chars=MAX_ARCHIVE_TOOL_PREVIEW_CHARS,
    )
    user_prompt = (
        f"【已有旧摘要】\n{old_summary}\n\n【本次新归档对话】\n{archived_text}"
    )
    return (
        ModelMessage(role="system", content=(TextBlock(text=system_prompt),)),
        ModelMessage(role="user", content=(TextBlock(text=user_prompt),)),
    )


def build_v2_compactor(
    *,
    db_settings: DatabaseSettings,
    model_provider: ModelProvider,
    context_policy: ContextPolicy | None = None,
    tool_registry: ToolRegistry | None = None,
    event_bus: SessionEventBus | None = None,
) -> SummaryCoordinator:
    """Create the V2 compaction and overflow recovery coordinator."""
    generator = ModelSummaryGenerator(
        model_provider,
        prompt_builder=build_rental_summary_messages,
    )
    return SummaryCoordinator(
        db_settings=db_settings,
        summary_generator=generator,
        context_policy=context_policy,
        tool_registry=tool_registry,
        event_bus=event_bus,
        summary_validator=validate_rental_summary,
    )
