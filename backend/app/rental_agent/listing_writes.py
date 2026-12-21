"""Host-only approval adapters for #66 batch save and manual listing import."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Annotated, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from app.agent_core import KernelCommandError, ToolExecutionResult, WriteContext
from app.db import TransactionCursor, savepoint
from app.rental import listings, workspaces

SAVE_EXTERNAL = "save_external_candidate"
IMPORT_LISTING = "import_listing"
MAX_BATCH_SAVE = 6
_SOURCE_TEXT_MAX_LENGTH = 500
_RECOVERABLE_SAVE_ERRORS = (listings.RecoverableListingSaveError,)


class SaveListingFn(Protocol):
    def __call__(
        self,
        listing: listings.Listing,
        *,
        workspace_id: str,
        transaction: TransactionCursor | None = None,
    ) -> listings.Listing: ...


class SaveExternalCandidateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    snapshot_ids: list[str] = Field(min_length=1, max_length=MAX_BATCH_SAVE)

    @field_validator("snapshot_ids")
    @classmethod
    def validate_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        for sid in value:
            if not sid or sid != sid.strip():
                raise ValueError("snapshot_id 不能为空或包含首尾空白。")
            if sid in seen:
                raise ValueError("snapshot_ids 不能包含重复项。")
            seen.add(sid)
        return value


class ImportListingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    source_text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=_SOURCE_TEXT_MAX_LENGTH
        ),
    ]
    extracted: listings.ListingDetails


LISTING_WRITE_SCHEMAS: dict[str, dict[str, object]] = {
    SAVE_EXTERNAL: {
        "type": "object",
        "additionalProperties": False,
        "required": ["snapshot_ids"],
        "properties": {
            "snapshot_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": MAX_BATCH_SAVE,
                "uniqueItems": True,
                "description": (
                    f"从当前会话平台搜索结果 matches 或 pending_confirmation 中取得的 snapshot_id 列表"
                    f"（1 到 {MAX_BATCH_SAVE} 套，不可重复）。"
                ),
            }
        },
    },
    IMPORT_LISTING: ImportListingArgs.model_json_schema(),
}


def is_listing_write_tool(tool_name: str) -> bool:
    return tool_name in (SAVE_EXTERNAL, IMPORT_LISTING)


def _stale() -> workspaces.WorkspaceError:
    return workspaces.WorkspaceError(
        "approval_stale", "审批前提已变化，请重新核对。", 409
    )


def _check_scope_id(scope_id: str) -> None:
    if not isinstance(scope_id, str) or not re.fullmatch(
        workspaces.WORKSPACE_ID_PATTERN, scope_id
    ):
        raise ValueError("无效的工作区标识")


def _load_json_object(raw: object) -> dict[str, object] | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = json.loads(raw.decode("utf-8"))
    elif isinstance(raw, str):
        raw = json.loads(raw)
    return raw if isinstance(raw, dict) else None


def _load_session_snapshots(
    cursor: TransactionCursor, scope_id: str, session_id: str
) -> dict[str, dict[str, object]]:
    """Read real persisted platform search snapshots scoped to (scope_id, session_id)."""
    cursor.execute(
        """
        SELECT structured_json
        FROM messages
        WHERE session_id = %s AND role = 'tool_result' AND structured_json IS NOT NULL
        ORDER BY id ASC
        """,
        (session_id,),
    )
    snapshots: dict[str, dict[str, object]] = {}
    for row in cursor.fetchall():
        structured = _load_json_object(row.get("structured_json"))
        if (
            structured is None
            or structured.get("scope") != "platform"
            or structured.get("workspace_id") != scope_id
        ):
            continue
        by_id = structured.get("platform_snapshots_by_id")
        if not isinstance(by_id, dict):
            continue
        for sid, raw_snapshot in by_id.items():
            if isinstance(sid, str) and isinstance(raw_snapshot, dict):
                snapshots[sid] = raw_snapshot
    return snapshots


def _validate_complete_snapshot(
    scope_id: str, sid: str, raw_snapshot: Mapping[str, object]
) -> listings.Listing:
    recomputed = listings.compute_snapshot_id(scope_id, raw_snapshot)
    if recomputed != sid:
        raise ValueError("快照校验和与当前工作区不匹配")
    validate_payload = {
        key: value
        for key, value in raw_snapshot.items()
        if key != "rent_quote_conflict"
    }
    rec = listings.Listing.model_validate(validate_payload)
    if (
        "rent_quote_conflict" in raw_snapshot
        and raw_snapshot["rent_quote_conflict"] != rec.rent_quote_conflict
    ):
        raise ValueError("房源快照冲突标记不一致")
    source = rec.external_source
    if rec.source_kind != "external" or source is None:
        raise ValueError("仅支持保存外部平台房源快照")
    if not source.reference.strip():
        raise ValueError("房源快照缺少平台 reference")
    if source.queried_at.tzinfo is None or source.queried_at.utcoffset() is None:
        raise ValueError("房源快照缺少带时区的查询时间")
    if source.rent_from_cny > source.rent_to_cny:
        raise ValueError("房源快照租金区间无效")
    if not rec.source_name.strip():
        raise ValueError("房源快照缺少来源名称")
    return rec


def _snapshot_verification_note(rec: listings.Listing) -> str:
    source = rec.external_source
    assert source is not None
    if source.snapshot_fallback:
        return listings.snapshot_fallback_note(rec.snapshot_date)
    return (
        f"来源：{rec.source_name}，快照日期 {rec.snapshot_date:%Y-%m-%d}，"
        "按本地快照保存，未实时核验在租状态，联系前请先核实"
    )


def _saved_source_note(rec: listings.Listing) -> str:
    note = _snapshot_verification_note(rec)
    existing = (rec.source_note or "").strip()
    if existing and (
        rec.external_source is None or not rec.external_source.snapshot_fallback
    ):
        if "核验" in existing or "核实" in existing:
            return existing[:_SOURCE_TEXT_MAX_LENGTH]
        return f"{existing}；{note}"[:_SOURCE_TEXT_MAX_LENGTH]
    return note[:_SOURCE_TEXT_MAX_LENGTH]


def _preview_item(sid: str, rec: listings.Listing) -> dict[str, object]:
    source = rec.external_source
    assert source is not None
    return {
        "snapshot_id": sid,
        "title": rec.title,
        "city": rec.city,
        "monthly_rent_cny": rec.monthly_rent_cny,
        "source_name": rec.source_name,
        "provider": source.provider,
        "reference": source.reference,
        "url": str(source.url),
        "queried_at": source.queried_at.isoformat(),
        "snapshot_date": rec.snapshot_date.isoformat(),
        "matched_keyword": source.matched_keyword,
        "verification_note": _snapshot_verification_note(rec),
    }


def _safe_error_reason(error: Exception) -> str:
    if isinstance(
        error, (listings.RecoverableListingSaveError, workspaces.WorkspaceError)
    ):
        return str(error)
    return "房源快照字段校验失败，未保存。"


def prepare_listing_write(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    arguments: dict,
    ctx: WriteContext,
) -> dict:
    """Read-only validation and preview assembly for save_external_candidate / import_listing."""
    _check_scope_id(scope_id)
    if not isinstance(arguments, dict) or not is_listing_write_tool(tool_name):
        raise ValueError("无效的房源写入工具或参数")
    workspaces.require_workspace(cursor, scope_id)

    if tool_name == SAVE_EXTERNAL:
        args = SaveExternalCandidateArgs.model_validate(arguments, strict=True)
        available = _load_session_snapshots(cursor, scope_id, ctx.session_id)
        preview_items: list[dict[str, object]] = []
        frozen_snapshots: dict[str, dict[str, object]] = {}
        seen_external_ids: set[str] = set()
        for sid in args.snapshot_ids:
            raw_snapshot = available.get(sid)
            if raw_snapshot is None:
                raise ValueError("所选快照不存在或不属于当前工作区会话历史")
            rec = _validate_complete_snapshot(scope_id, sid, raw_snapshot)
            source = rec.external_source
            assert source is not None
            ext_id = listings.workspace_external_id(
                scope_id, source.provider, source.reference, str(source.url)
            )
            if ext_id in seen_external_ids:
                raise ValueError("同一批不能重复保存同一套平台房源")
            seen_external_ids.add(ext_id)
            frozen_snapshots[sid] = json.loads(json.dumps(raw_snapshot))
            preview_items.append(_preview_item(sid, rec))
        count = len(preview_items)
        return {
            "title": "批量保存平台房源" if count > 1 else "保存平台房源",
            "summary": f"保存 {count} 套平台房源快照（按本地快照保存，未实时核验在租状态）",
            "preview": {"items": preview_items},
            "arguments": {"snapshot_ids": list(args.snapshot_ids)},
            "preconditions": {
                "scope_id": scope_id,
                "session_id": ctx.session_id,
                "tool_name": SAVE_EXTERNAL,
                "snapshot_ids": list(args.snapshot_ids),
                "snapshots": frozen_snapshots,
            },
        }

    args = ImportListingArgs.model_validate(arguments, strict=True)
    extracted_dump = args.extracted.model_dump(mode="json")
    normalized = {
        "source_text": args.source_text,
        "extracted": extracted_dump,
    }
    return {
        "title": "导入候选房源",
        "summary": (
            f"导入房源：{args.extracted.title}"
            f"（{args.extracted.city}，{args.extracted.monthly_rent_cny} 元/月）"
        ),
        "preview": normalized,
        "arguments": normalized,
        "preconditions": {
            "scope_id": scope_id,
            "session_id": ctx.session_id,
            "tool_name": IMPORT_LISTING,
            "arguments": normalized,
        },
    }


def validate_listing_decision_options(
    tool_name: str,
    arguments: dict,
    preconditions: dict,
    decision: str,
    decision_options: Mapping[str, object] | None,
) -> dict[str, object]:
    """Validate and normalize approve-time options before claiming the approval."""
    options = dict(decision_options) if decision_options else {}
    if decision == "reject":
        if "selected_snapshot_ids" in options or any(
            value is not None for value in options.values()
        ):
            raise KernelCommandError(
                422, "invalid_decision", "拒绝审批时不能附带选择范围或确认字段。"
            )
        return {}

    if tool_name == SAVE_EXTERNAL:
        if set(options) - {"selected_snapshot_ids"}:
            raise KernelCommandError(
                422, "invalid_decision", "批量保存仅支持可选 selected_snapshot_ids。"
            )
        proposed = preconditions.get("snapshot_ids")
        if (
            not isinstance(proposed, list)
            or not proposed
            or not all(isinstance(item, str) for item in proposed)
        ):
            raise KernelCommandError(409, "approval_conflict", "审批快照记录已损坏。")
        if "selected_snapshot_ids" not in options:
            return {"selected_snapshot_ids": list(proposed)}
        raw_selected = options["selected_snapshot_ids"]
        if not isinstance(raw_selected, list) or not raw_selected:
            raise KernelCommandError(
                422, "invalid_decision", "selected_snapshot_ids 必须为非空列表。"
            )
        seen: set[str] = set()
        proposed_set = set(proposed)
        selected: list[str] = []
        for sid in raw_selected:
            if not isinstance(sid, str) or not sid or sid != sid.strip():
                raise KernelCommandError(
                    422, "invalid_decision", "selected_snapshot_ids 包含无效项。"
                )
            if sid in seen:
                raise KernelCommandError(
                    422, "invalid_decision", "selected_snapshot_ids 不能重复。"
                )
            if sid not in proposed_set:
                raise KernelCommandError(
                    422,
                    "invalid_decision",
                    "selected_snapshot_ids 必须是提案快照的子集。",
                )
            seen.add(sid)
            selected.append(sid)
        return {"selected_snapshot_ids": selected}

    if tool_name == IMPORT_LISTING:
        if set(options) - {"confirmed_fields"}:
            raise KernelCommandError(
                422, "invalid_decision", "手动导入仅支持可选 confirmed_fields。"
            )
        raw_confirmed = options.get("confirmed_fields")
        if raw_confirmed is None:
            return {}
        try:
            correction = listings.ListingCorrection.model_validate(
                raw_confirmed, strict=True
            )
        except ValidationError as error:
            raise KernelCommandError(
                422, "invalid_decision", "confirmed_fields 校验失败，请检查字段值。"
            ) from error
        return {"confirmed_fields": correction.model_dump(exclude_unset=True)}

    if "selected_snapshot_ids" in options or any(
        value is not None for value in options.values()
    ):
        raise KernelCommandError(422, "invalid_decision", "当前审批不支持附加选项。")
    return {}


def apply_listing_write(
    cursor: TransactionCursor,
    scope_id: str,
    tool_name: str,
    arguments: dict,
    preconditions: dict,
    ctx: WriteContext,
    *,
    save_listing: SaveListingFn
    | Callable[..., listings.Listing] = listings.save_external_listing,
) -> ToolExecutionResult:
    """Execute an approved save_external_candidate or import_listing inside the outer tx."""
    _check_scope_id(scope_id)
    if (
        preconditions.get("scope_id") != scope_id
        or preconditions.get("session_id") != ctx.session_id
        or preconditions.get("tool_name") != tool_name
    ):
        raise _stale()

    if tool_name == SAVE_EXTERNAL:
        proposed_ids = preconditions.get("snapshot_ids")
        frozen = preconditions.get("snapshots")
        if (
            not isinstance(proposed_ids, list)
            or not proposed_ids
            or not isinstance(frozen, dict)
        ):
            raise _stale()
        normalized_opts = validate_listing_decision_options(
            tool_name, arguments, preconditions, "approve", ctx.decision_options
        )
        selected_ids = normalized_opts["selected_snapshot_ids"]
        assert isinstance(selected_ids, list)
        selected_set = set(selected_ids)
        current_snapshots = _load_session_snapshots(cursor, scope_id, ctx.session_id)

        items: list[dict[str, object]] = []
        saved_listing_ids: list[str] = []
        failed_snapshot_ids: list[str] = []
        unauthorized_snapshot_ids: list[str] = []
        for idx, sid in enumerate(proposed_ids):
            frozen_raw = frozen.get(sid)
            if not isinstance(frozen_raw, dict):
                raise _stale()
            title = str(frozen_raw.get("title") or sid)
            if sid not in selected_set:
                unauthorized_snapshot_ids.append(sid)
                items.append(
                    {
                        "snapshot_id": sid,
                        "title": title,
                        "status": "unauthorized",
                        "reason": "租客未勾选授权保存",
                    }
                )
                continue

            current_raw = current_snapshots.get(sid)
            if current_raw is None or current_raw != frozen_raw:
                raise _stale()
            try:
                with savepoint(cursor, f"sp_save_listing_{idx}"):
                    rec = _validate_complete_snapshot(scope_id, sid, current_raw)
                    source = rec.external_source
                    assert source is not None
                    listing_id = listings.workspace_external_id(
                        scope_id, source.provider, source.reference, str(source.url)
                    )
                    to_save = rec.model_copy(
                        update={
                            "id": listing_id,
                            "confirmed_fields": {},
                            "source_note": _saved_source_note(rec),
                        }
                    )
                    previous = listings.read_listings(
                        cursor, [listing_id], workspace_id=scope_id, lock=True
                    )
                    saved = save_listing(
                        to_save, workspace_id=scope_id, transaction=cursor
                    )
            except _RECOVERABLE_SAVE_ERRORS as error:
                failed_snapshot_ids.append(sid)
                items.append(
                    {
                        "snapshot_id": sid,
                        "title": title,
                        "status": "failed",
                        "reason": _safe_error_reason(error),
                    }
                )
            else:
                saved_listing_ids.append(saved.id)
                items.append(
                    {
                        "snapshot_id": sid,
                        "title": saved.title,
                        "status": "saved",
                        "listing_id": saved.id,
                        "changed": not previous or previous[0] != saved,
                        "rent_quote_conflict": saved.rent_quote_conflict,
                    }
                )

        narrowed = len(selected_set) < len(proposed_ids)
        saved_count = len(saved_listing_ids)
        failed_count = len(failed_snapshot_ids)
        if saved_count == 0:
            status = "failed"
            outcome = "failed"
            is_error = True
            commit_failure_receipt = True
            continue_batch = False
        elif failed_count > 0:
            status = "completed"
            outcome = "partial_success"
            is_error = False
            commit_failure_receipt = False
            continue_batch = False
        else:
            status = "completed"
            outcome = "success"
            is_error = False
            commit_failure_receipt = False
            continue_batch = not narrowed

        details: dict[str, object] = {
            "outcome": outcome,
            "narrowed": narrowed,
            "items": items,
        }
        model_payload: dict[str, object] = {
            "status": status,
            "outcome": outcome,
            "narrowed": narrowed,
            "items": items,
            "note": (
                "已保存项按本地搜索快照写入，未实时核验在租状态，联系前请先核实；"
                "unauthorized 表示租客未勾选授权，不属于失败。"
            ),
        }
        structured: dict[str, object] = {
            "status": status,
            "outcome": outcome,
            "narrowed": narrowed,
            "items": items,
            "saved_listing_ids": saved_listing_ids,
            "failed_snapshot_ids": failed_snapshot_ids,
            "unauthorized_snapshot_ids": unauthorized_snapshot_ids,
        }
        return ToolExecutionResult(
            model_content=json.dumps(model_payload, ensure_ascii=False),
            details=details,
            structured=structured,
            is_error=is_error,
            continue_batch=continue_batch,
            commit_failure_receipt=commit_failure_receipt,
        )

    if tool_name == IMPORT_LISTING:
        if preconditions.get("arguments") != arguments:
            raise _stale()
        args = ImportListingArgs.model_validate(arguments, strict=True)
        normalized_opts = validate_listing_decision_options(
            tool_name, arguments, preconditions, "approve", ctx.decision_options
        )
        listing_input = listings.ListingInput(
            **args.extracted.model_dump(),
            source_note=args.source_text,
        )
        created = listings.import_listing(
            listing_input,
            source="agent",
            workspace_id=scope_id,
            transaction=cursor,
        )
        raw_confirmed = normalized_opts.get("confirmed_fields")
        if raw_confirmed is not None:
            correction = listings.ListingCorrection.model_validate(
                raw_confirmed, strict=True
            )
            saved = listings.confirm_listing_fields(
                created.id,
                correction,
                workspace_id=scope_id,
                transaction=cursor,
            )
        else:
            saved = created
        confirmed_dump = saved.model_dump(mode="json")["confirmed_fields"]
        details = {
            "listing_id": saved.id,
            "confirmed_fields": confirmed_dump,
        }
        structured = {
            "status": "completed",
            "listing_id": saved.id,
            "confirmed_fields": confirmed_dump,
        }
        model_payload = {
            "status": "completed",
            "listing_id": saved.id,
            "title": saved.title,
            "source_kind": saved.source_kind,
            "source_name": saved.source_name,
            "snapshot_date": saved.snapshot_date.isoformat(),
            "confirmed_fields": confirmed_dump,
        }
        return ToolExecutionResult(
            model_content=json.dumps(model_payload, ensure_ascii=False),
            details=details,
            structured=structured,
        )

    raise _stale()
