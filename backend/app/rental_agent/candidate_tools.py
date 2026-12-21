"""Read-only V2 comparison tool. It uses the same facts as the candidate page."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agent_core import (
    ToolExecutionContext,
    ToolExecutionResult,
    ToolRegistry,
    ToolSpec,
)
from app.db import connect, use_database_settings
from app.rental import listings, workspaces
from app.rental.candidate_facts import (
    CandidateCriteriaOverrides,
    CandidateFactsService,
    CandidateItem,
    CandidatePage,
    source_identity,
)
from app.rental_agent.listing_writes import (
    _load_session_snapshots,
    _validate_complete_snapshot,
)


class CompareListingsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Literal["workspace", "platform"] = "workspace"
    listing_ids: list[str] | None = None
    snapshot_ids: list[str] | None = Field(default=None, max_length=50)
    overrides: CandidateCriteriaOverrides | None = None
    force_refresh: bool = False
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=50)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.scope == "workspace" and self.snapshot_ids is not None:
            raise ValueError("工作区比较使用 listing_ids")
        if self.scope == "platform" and (
            not self.snapshot_ids or self.listing_ids is not None
        ):
            raise ValueError("平台比较需要当前会话的 snapshot_ids")
        for ids in (self.listing_ids, self.snapshot_ids):
            if ids is not None and (not ids or len(ids) != len(set(ids))):
                raise ValueError("房源标识不能为空或重复")
        return self


def _model_item(item: CandidateItem) -> dict[str, object]:
    record = item.listing
    source = record.external_source
    return {
        "id": record.id,
        "title": record.title,
        "city": record.city,
        "district": record.district,
        "address": record.address,
        "monthly_rent_cny": record.monthly_rent_cny,
        "min_lease_months": record.min_lease_months,
        "source_kind": record.source_kind,
        "source_name": record.source_name,
        "snapshot_date": record.snapshot_date.isoformat(),
        "source_queried_at": source.queried_at.isoformat() if source else None,
        "snapshot_fallback": source.snapshot_fallback if source else None,
        "provider": source.provider if source else None,
        "reference": source.reference if source else None,
        "rent_range": [source.rent_from_cny, source.rent_to_cny] if source else None,
        "confirmed_fields": sorted(record.confirmed_fields),
        "verification": item.verification.model_dump(mode="json"),
        "classification": item.classification,
        "reasons": item.reasons,
        "known_costs": item.costs.model_dump(),
        "commute": item.commute,
        "evidence_limits": ["噪声、隔音和退租责任须核实，不从地址、区位或租期推断"],
    }


def _model_cheapest_item(
    item: CandidateItem | None, items: list[dict[str, object]]
) -> dict[str, object] | None:
    if item is None:
        return None
    full_item = _model_item(item)
    ident = full_item.get("id")
    if not isinstance(ident, str) or not ident:
        return full_item

    matching_indices = [
        index for index, page_item in enumerate(items) if page_item.get("id") == ident
    ]
    if len(matching_indices) != 1:
        return full_item
    index = matching_indices[0]
    if items[index] != full_item:
        return full_item
    return {
        "id": ident,
        "monthly_rent_cny": full_item["monthly_rent_cny"],
        "items_index": index,
    }


def _comparison_facts(
    args: CompareListingsArgs,
    result: CandidatePage,
    *,
    already_in_workspace_ids: list[str] | None = None,
) -> dict[str, object]:
    """Build compact factual scope and commute-measurability context for the model."""
    measured_qualified_ids: list[str] = []
    unmeasured_qualified_ids: list[str] = []
    incomplete_ids: list[str] = []
    for item in result.items:
        if item.classification == "qualified":
            commute = item.commute
            if (
                isinstance(commute, dict)
                and commute.get("status") == "estimated"
                and commute.get("duration_seconds") is not None
            ):
                measured_qualified_ids.append(item.listing.id)
            else:
                unmeasured_qualified_ids.append(item.listing.id)
        elif item.classification == "incomplete":
            incomplete_ids.append(item.listing.id)

    limits = [
        "仅按当前已测算且可比的合格项作最短或排名结论，未测项与未比平台不纳入排名",
        "待补全项缺必需字段，未核实在租前不承诺可租且不与合格项混称",
        "地址不推断周边繁华、临街或噪声",
    ]
    if result.display_scope == "page":
        limits.append("当前仅展示分页子集，不把本页通勤或费用最值外推为全集")
    if args.scope == "workspace" or already_in_workspace_ids:
        limits.append("已在工作区的候选不重复建议保存")

    facts: dict[str, object] = {
        "source_scope": args.scope,
        "candidates_already_in_workspace": args.scope == "workspace",
        "page_scope": (
            "current_page_only" if result.display_scope == "page" else "all_selected"
        ),
        "qualified_total": result.qualified_count,
        "incomplete_total": result.incomplete_count,
        "page_qualified_commute_measured_ids": measured_qualified_ids,
        "page_qualified_commute_unmeasured_ids": unmeasured_qualified_ids,
        "page_incomplete_ids": incomplete_ids,
        "limits": limits,
    }
    if already_in_workspace_ids is not None:
        facts["already_in_workspace_ids"] = already_in_workspace_ids
    return facts


def register_candidate_compare_tool(
    registry: ToolRegistry, service: CandidateFactsService
) -> None:
    def handler(
        raw: dict[str, object], context: ToolExecutionContext
    ) -> ToolExecutionResult:
        try:
            args = CompareListingsArgs.model_validate(raw)
            if context.cancel_event.is_set():
                raise ValueError("比较已停止")
            context.report_progress(
                "candidate_comparison", {"summary": "正在核验候选来源并比较"}
            )
            already_in_workspace_ids: list[str] | None = None
            if args.scope == "platform":
                with (
                    use_database_settings(service.db, reject_v1=True),
                    connect() as conn,
                    conn.cursor() as cur,
                ):
                    snapshots = _load_session_snapshots(
                        cur, context.scope_id, context.session_id
                    )
                    assert args.snapshot_ids is not None
                    records = []
                    lookup_ids = set()
                    for sid in args.snapshot_ids:
                        rec = _validate_complete_snapshot(
                            context.scope_id, sid, snapshots[sid]
                        )
                        source = rec.external_source
                        assert source is not None
                        # Older default-workspace imports retain their original IDs.
                        lookup_ids.add(rec.id)
                        lookup_ids.add(
                            listings.workspace_external_id(
                                context.scope_id,
                                source.provider,
                                source.reference,
                                str(source.url),
                            )
                        )
                        records.append(rec.model_copy(update={"id": sid}))
                    saved_keys = {
                        source_identity(saved)
                        for saved in listings.read_listings(
                            cur, sorted(lookup_ids), workspace_id=context.scope_id
                        )
                    }
                already_in_workspace_ids = [
                    rec.id for rec in records if source_identity(rec) in saved_keys
                ]
                result = service.compare_external(
                    context.scope_id,
                    records,
                    page=args.page,
                    page_size=args.page_size,
                    force=args.force_refresh,
                    overrides=args.overrides,
                )
            else:
                result = service.compare(
                    context.scope_id,
                    args.listing_ids,
                    page=args.page,
                    page_size=args.page_size,
                    force=args.force_refresh,
                    overrides=args.overrides,
                )
            items = [_model_item(item) for item in result.items]
            payload = {
                "scope": args.scope,
                "stats_scope": result.stats_scope,
                "display_scope": result.display_scope,
                "page": result.page,
                "page_size": result.page_size,
                "total": result.total,
                "qualified_count": result.qualified_count,
                "incomplete_count": result.incomplete_count,
                "excluded_count": result.excluded_count,
                "cheapest_qualified": _model_item(result.cheapest_qualified)
                if result.cheapest_qualified
                else None,
                "cheapest_pending": _model_item(result.cheapest_pending)
                if result.cheapest_pending
                else None,
                "items": items,
            }
            model_payload = {
                **payload,
                "cheapest_qualified": _model_cheapest_item(
                    result.cheapest_qualified, items
                ),
                "cheapest_pending": _model_cheapest_item(
                    result.cheapest_pending, items
                ),
                "comparison_facts": _comparison_facts(
                    args,
                    result,
                    already_in_workspace_ids=already_in_workspace_ids,
                ),
            }
            return ToolExecutionResult(
                model_content=json.dumps(model_payload, ensure_ascii=False),
                details={
                    "summary": f"比较 {result.total} 套，合格 {result.qualified_count} 套",
                    **payload,
                },
            )
        except (
            ValidationError,
            ValueError,
            KeyError,
            listings.ListingNotFound,
            workspaces.WorkspaceError,
        ):
            message = "比较参数或房源范围无效，请核对当前工作区或会话的房源标识。"
            return ToolExecutionResult(
                model_content=json.dumps({"error": message}, ensure_ascii=False),
                details={"summary": message},
                is_error=True,
            )

    registry.register(
        ToolSpec.with_context(
            name="compare_listings",
            read_only=True,
            contextual_handler=handler,
            input_schema=CompareListingsArgs.model_json_schema(),
            description=(
                "核验、费用或通勤比较（普通筛选用 search_listings）。"
                "workspace 默认扫描全部候选，用 listing_ids 选相关全部合格项，明示可选子集或待补全；platform 传本会话 snapshot_ids。"
                "overrides 仅本次有效，沿用临时条件须重复传入，省略项用工作区当前值。"
                "统计覆盖所选集合，分页仅限 items；同页唯一最低项用 items_index。费用/通勤缺项须披露且不编算，仅按已测可比合格项比通勤，不推顺路。"
            ),
        )
    )
