import re
from collections.abc import Sequence
from datetime import datetime, time, timedelta

from pydantic import ValidationError

from app.agent.errors import AgentError
from app.agent.models import Context
from app.agent.policy import (
    APPOINTMENT_ID,
    BEIJING,
    LABELED_APPOINTMENT_ID,
    Decision,
    demo_decision,
    period,
)
from app.agent.search_criteria import budget_mentioned, lease_mentioned
from app.agent.store import encoded
from app.agent.tool_registry import (
    CITIES,
    ManageViewing,
    SaveExternalCandidate,
    declined_action,
    extract_workplace_destination,
    requested_platform_entries,
    resolve_candidate,
)
from app.agent.viewing_tasks import (
    TASK_LABELS,
    ViewingTask,
    ViewingTaskItem,
    _suggest_slot,
    _time_window,
    _viewing_day,
    alternative_window,
    make_viewing_task,
)
from app.rental.viewings import Appointment, Schedule, ViewingSlot

CLARIFY_REVISION = "请明确要调整的房源和看房时间，或指定要取消的预约。"
CANCEL_WORDS = ("取消", "撤销", "撤掉")


def revision_prompt(task: ViewingTask, schedule: Schedule) -> str:
    target = task.revision_target()
    if target.tool != "manage_viewing":
        return (
            f"原任务：{task.request_text}\n当前待修改事项：{encoded(target.arguments)}\n"
            f"修改要求：{task.revision_text}\n"
            f"根据当前工作区的最新事实，只返回一个 {target.tool} 调用，提供修改后的完整参数。"
            "独立事项由后端保留。无需重复已生效的操作。信息不足时直接追问。"
        )
    items = _latest_items(task)
    relevant = [
        appointment
        for appointment in schedule.appointments
        if (appointment.status == "confirmed" or appointment.listing_id in items)
    ]
    return (
        f"原任务：{task.request_text}\n本轮看房任务的修改原文：{task.revision_text}\n"
        "按修改原文重新规划同一项任务。已确认的预约需要变更时使用 reschedule 或 cancel，"
        "未预约的用 create，已满足目标的无须修改。请按新的执行顺序返回一批 manage_viewing 调用，"
        "每套各一项。保留未受影响的安排，不重提已拒绝事项。"
        "只有用户要求取消预约时才用 cancel；已有预约请使用日程中的 appointment_id。"
        "全部包括已批准、待审批和未处理的房源。按北京时间在指定时段内拟定起止时间，保留时长和路程缓冲，逐项待审批。"
        "无法确定目标或时间时直接追问。下面是后端读取的任务项和当前日程，供核对。\n"
        f"任务项：{encoded([item.model_dump(mode='json') for item in items.values()])}\n"
        f"当前日程：{encoded([item.model_dump(mode='json') for item in relevant])}"
    )


def _latest_items(task: ViewingTask) -> dict[str, ViewingTaskItem]:
    return {
        item.listing_id: item
        for item in task.items
        if item.tool == "manage_viewing"
        and item.listing_id is not None
        and item.status != "superseded"
    }


def _appointments_for(item: ViewingTaskItem, schedule: Schedule) -> list[Appointment]:
    if item.appointment_id is not None:
        return [
            appointment
            for appointment in schedule.appointments
            if appointment.id == item.appointment_id
        ]
    return [
        appointment
        for appointment in schedule.appointments
        if appointment.status == "confirmed"
        and appointment.listing_id == item.listing_id
    ]


def _new_item(item: ViewingTaskItem, **changes) -> ViewingTaskItem:
    return item.model_copy(
        update={
            "status": "queued",
            "action_id": None,
            "reason": None,
            "approval_failure": None,
            "previous_failure": None,
        }
        | changes
    )


def _missing_original(
    item: ViewingTaskItem, original: Appointment | None
) -> ViewingTaskItem | None:
    if original is not None:
        missing = original.status != "confirmed"
    else:
        missing = item.appointment_id is not None or item.status == "completed"
    if missing:
        return _new_item(
            item,
            status="skipped",
            reason="原预约已取消或不存在，请明确是否需要重新新建预约。",
        )
    return None


def _demo_write_change(
    target: ViewingTaskItem, text: str, context: Context
) -> list[Decision]:
    previous = target.arguments or {}
    change = {}
    choice = demo_decision(text, context)
    if isinstance(choice, Decision) and choice.name == target.tool:
        change = choice.arguments.copy()
    if target.tool == "record_workspace_memory" and not change:
        if content := re.search(r"(?:改成|改为|改记|换成)[：: ]*(.+)", text):
            change["content"] = content[1].strip(" 。")
    elif target.tool in ("import_listing", "update_workspace_preferences"):
        importing = target.tool == "import_listing"
        if amount := budget_mentioned(text):
            change["monthly_rent_cny" if importing else "max_monthly_rent_cny"] = amount
        if months := lease_mentioned(text):
            change["min_lease_months" if importing else "lease_months"] = months
        if city := next((city for city in CITIES if city in text), None):
            change["city"] = city
        if importing:
            if title := re.search(r"《([^》]+)》", text):
                change["title"] = title[1]
        elif destination := extract_workplace_destination(text):
            change["destination_address"] = destination
    if not change:
        return []
    return [Decision(target.tool, previous | change)]


def revise_write(
    task: ViewingTask, context: Context, plan: list[Decision] | str | None
) -> str:
    target = task.revision_target()
    text = task.revision_text or ""
    question = f"请明确「{TASK_LABELS[target.tool]}」要修改的内容。"
    if isinstance(plan, str):
        return plan or question
    if target.tool == "save_external_candidate":
        entries = requested_platform_entries(text, context)
        refs = [entry.id for entry in entries]
        if plan is None:
            if not refs:
                return "请指定要保存的平台房源名称或序号。"
            plan = [Decision(target.tool, {"listing_refs": refs})]
        if len(plan) == 1 and plan[0].name == target.tool:
            try:
                selection = SaveExternalCandidate.model_validate(plan[0].arguments)
                proposed = [
                    resolve_candidate(ref, context, external_only=True).id
                    for ref in selection.references
                ]
            except (ValidationError, AgentError):
                return question
            if refs and set(proposed) != set(refs):
                return question
    elif plan is None:
        plan = _demo_write_change(target, text, context)
    if not plan or len(plan) != 1 or plan[0].name != target.tool:
        return question
    replacement = make_viewing_task(
        task.session_id, task.mode, plan, context, text, allow_single=True
    )
    if not replacement:
        return question
    [updated] = replacement.items
    # Preserve dependency links, never transfer approval from the expired card.
    updated.id = target.id
    updated.prerequisite_id = target.prerequisite_id
    updated.revised_request = text
    task.items[task.items.index(target)] = updated
    task.revision_text = None
    return ""


def apply_revision(task: ViewingTask, items: list[ViewingTaskItem]) -> None:
    # Keep independent work in order, including prerequisites of revised viewings.
    remaining = []
    history = []
    for item in task.items:
        if item.status in ("pending", "queued"):
            if item.tool != "manage_viewing" or not item.listing_id:
                item.status = "queued"
                item.action_id = None
                remaining.append(item)
                continue
            item.status = "superseded"
        history.append(item)
    for item in items:
        if item.prerequisite_id:
            for index, prerequisite in enumerate(remaining):
                if prerequisite.id == item.prerequisite_id:
                    history.extend(remaining[: index + 1])
                    del remaining[: index + 1]
                    break
        history.append(item)
    task.items = history + remaining
    task.revision_text = None


def _carry_forward(
    items: dict[str, ViewingTaskItem], except_listings: set[str]
) -> list[ViewingTaskItem]:
    return [
        _new_item(item)
        for key, item in items.items()
        if key not in except_listings and item.status in ("queued", "pending")
    ]


def _cancellation_requested(text: str) -> bool:
    return (
        any(word in text for word in CANCEL_WORDS)
        and not declined_action(text, CANCEL_WORDS)
        and not re.search(
            r"(?:取消|撤销)\s*(?:这次|本次|刚才的)?\s*(?:改期|修改)", text
        )
    )


def model_revision(
    task: ViewingTask, decisions: Sequence[Decision], schedule: Schedule, now: datetime
) -> tuple[list[ViewingTaskItem], str]:
    current = _latest_items(task)
    appointments = {
        appointment.id: appointment for appointment in schedule.appointments
    }
    titles = {candidate.id: candidate.title for candidate in schedule.candidates}
    text = task.revision_text or ""
    revised: dict[str, ViewingTaskItem] = {}
    for decision in decisions:
        if decision.name != "manage_viewing":
            return [], CLARIFY_REVISION
        try:
            args = ManageViewing.model_validate(decision.arguments)
        except ValidationError:
            return [], CLARIFY_REVISION
        identified = appointments.get(args.appointment_id or "")
        if args.appointment_id and identified is None:
            return [], CLARIFY_REVISION
        ref = identified.listing_id if identified else args.listing_ref
        matches = [item for key, item in current.items() if ref in (key, item.title)]
        if len(matches) == 1:
            [item] = matches
        elif (
            args.operation == "cancel"
            and identified
            and identified.listing_id in titles
        ):
            item = ViewingTaskItem(
                listing_id=identified.listing_id,
                title=titles[identified.listing_id],
                slot=identified.slot,
                source=decision.source,
                appointment_id=identified.id,
            )
        else:
            return [], CLARIFY_REVISION
        key = item.listing_id
        if key is None:
            return [], CLARIFY_REVISION
        if (
            key in revised
            or item.status == "rejected"
            and key not in text
            and item.title not in text
        ):
            return [], CLARIFY_REVISION
        matches = [identified] if identified else _appointments_for(item, schedule)
        if len(matches) > 1:
            revised[key] = _new_item(
                item, status="skipped", reason="有多条看房预约，请明确要修改的预约。"
            )
            continue
        original = matches[0] if matches else None
        if args.operation == "cancel":
            revised[key] = _new_item(
                item,
                source=decision.source,
                operation="cancel",
                slot=original.slot if original else item.slot,
                appointment_id=original.id if original else None,
                status="queued"
                if original and original.status == "confirmed"
                else "satisfied",
            )
            continue
        if args.slot is None or args.slot.starts_at < now:
            return [], CLARIFY_REVISION
        if skipped := _missing_original(item, original):
            revised[key] = skipped
            continue
        revised[key] = _new_item(
            item,
            source=decision.source,
            operation="reschedule" if original else "create",
            appointment_id=original.id if original else None,
            slot=args.slot,
            status="satisfied" if original and original.slot == args.slot else "queued",
            alternative_window=alternative_window(text, item.alternative_window),
        )
    if not revised:
        return [], CLARIFY_REVISION
    return [*revised.values(), *_carry_forward(current, set(revised))], ""


def _cancel_revision(
    text: str, current: dict[str, ViewingTaskItem], schedule: Schedule, now: datetime
) -> tuple[list[ViewingTaskItem], str]:
    day = _viewing_day(text, now.astimezone(BEIJING).date())
    titles = {candidate.id: candidate.title for candidate in schedule.candidates}
    identifier = LABELED_APPOINTMENT_ID.search(text) or APPOINTMENT_ID.search(text)
    if identifier:
        appointment_id = identifier[1] if identifier.lastindex else identifier[0]
        matches = [item for item in schedule.appointments if item.id == appointment_id]
    else:
        targets = {key for key, title in titles.items() if title in text or key in text}
        if not targets:
            targets = set(current)
        matches = [
            item
            for item in schedule.appointments
            if item.status == "confirmed"
            and item.listing_id in targets
            and (day is None or item.slot.starts_at.astimezone(BEIJING).date() == day)
        ]
        if not matches and len(targets) == 1:
            # The named task item may still only be a proposal, with nothing to cancel in the schedule.
            key = next(iter(targets))
            if day is None and key in current:
                unchanged = _new_item(
                    current[key],
                    operation="cancel",
                    status="satisfied",
                    reason="没有要取消的已确认预约。",
                )
                return [unchanged, *_carry_forward(current, {key})], ""
    if len(matches) != 1:
        return [], "请核对日程并指定一条要取消的预约。"
    [appointment] = matches
    cancellation = ViewingTaskItem(
        listing_id=appointment.listing_id,
        title=titles[appointment.listing_id],
        slot=appointment.slot,
        source="rule",
        operation="cancel",
        appointment_id=appointment.id,
        status="queued" if appointment.status == "confirmed" else "satisfied",
    )
    return [cancellation, *_carry_forward(current, {appointment.listing_id})], ""


def whole_task_window(text: str) -> bool:
    # Only a complete, unqualified instruction can override a partial model plan.
    return bool(
        re.fullmatch(
            r"\s*(?:请)?(?:把)?(?:全部|所有)(?:的)?(?:看房预约|看房|预约|房源)?(?:都)?"
            r"(?:改到|改为|移到|安排到|排到|改期到)\s*"
            r"(?:\d{4}-\d{2}-\d{2}|今天|明天|后天|(?:这|本|下)?(?:周|星期)[一二三四五六日天])"
            r"\s*(?:上午|下午|晚上)[。！!\s]*",
            text,
        )
    )


def schedule_revision(
    task: ViewingTask, schedule: Schedule, now: datetime
) -> tuple[list[ViewingTaskItem], str]:
    text = task.revision_text or ""
    current = _latest_items(task)
    if _cancellation_requested(text):
        return _cancel_revision(text, current, schedule, now)
    targets = {
        key for key, item in current.items() if key in text or item.title in text
    }
    all_targets = any(
        word in text
        for word in ("全部", "所有", "都改", "都放", "都排", "一起", "统一")
    )
    if all_targets:
        if any(
            item.tool == "manage_viewing"
            and item.status in ("pending", "queued")
            and (item.listing_id is None or item.slot_choices)
            for item in task.items
        ):
            return [], "请先明确每套待安排的房源和原看房时段。"
        targets = {
            key
            for key, item in current.items()
            if item.status != "rejected" and item.operation != "cancel"
        } | targets
    elif not targets:
        targets = {key for key, item in current.items() if item.status == "pending"}

    day = _viewing_day(text, now.astimezone(BEIJING).date())
    requested_window = _time_window(text)
    times_written = bool(re.search(r"\d{1,2}[:：]\d{2}", text))
    if day is None:
        return [], "请说明要改期的日期（例如周日下午）或明确要取消的预约。"
    if not targets:
        return [], CLARIFY_REVISION
    if times_written and len(targets) != 1:
        return [], "请分别提供各套房源的看房时段，或指定一天的可用时间范围。"

    planned = [
        appointment
        for appointment in schedule.appointments
        if appointment.status == "confirmed"
    ]
    revised = []
    unavailable = {
        candidate.id
        for candidate in schedule.candidates
        if candidate.availability and candidate.availability.status == "off_market"
    }
    for key, item in current.items():
        if key not in targets:
            if item.status in ("pending", "queued"):
                revised.append(_new_item(item))
            continue
        if key in unavailable:
            revised.append(
                _new_item(
                    item, status="skipped", reason="房源已标记下架，无法新建或改期。"
                )
            )
            continue
        matches = _appointments_for(item, schedule)
        if len(matches) > 1:
            revised.append(
                _new_item(
                    item,
                    status="skipped",
                    reason="有多条看房预约，请明确要改期的预约。",
                )
            )
            continue
        original = matches[0] if matches else None
        if skipped := _missing_original(item, original):
            revised.append(skipped)
            continue
        if item.slot is None:
            return [], CLARIFY_REVISION
        window = requested_window or item.alternative_window or (9, 18)
        excluded = [
            appointment
            for appointment in planned
            if original is None or appointment.id != original.id
        ]
        if times_written:
            try:
                values = period(f"{day.isoformat()} {text}", day)
                slot = (
                    ViewingSlot.model_validate(
                        values
                        | {"travel_buffer_minutes": item.slot.travel_buffer_minutes}
                    )
                    if values
                    else None
                )
            except ValidationError:
                slot = None
        elif requested_window is None:
            from_day = item.slot.starts_at.astimezone(BEIJING).date()
            shift = timedelta(days=(day - from_day).days)
            slot = ViewingSlot(
                starts_at=item.slot.starts_at + shift,
                ends_at=item.slot.ends_at + shift,
                travel_buffer_minutes=item.slot.travel_buffer_minutes,
            )
        elif original and (
            (start := original.slot.starts_at.astimezone(BEIJING)).date() == day
            and start >= now
            and window[0] <= start.hour
            and original.slot.ends_at.astimezone(BEIJING).date() == day
            and original.slot.ends_at.astimezone(BEIJING).time() <= time(window[1])
        ):
            slot = original.slot
        else:
            slot = _suggest_slot(
                day,
                key,
                now,
                excluded,
                window,
                duration=item.slot.ends_at - item.slot.starts_at,
                buffer_minutes=item.slot.travel_buffer_minutes,
            )
        if slot is None or slot.starts_at < now:
            revised.append(
                _new_item(
                    item,
                    status="skipped",
                    reason="所要求的日期内没有可用时段和路程缓冲。",
                )
            )
            continue
        operation = "reschedule" if original else "create"
        updated = _new_item(
            item,
            slot=slot,
            operation=operation,
            appointment_id=original.id if original else None,
            alternative_window=alternative_window(text, item.alternative_window),
        )
        if original and original.slot == slot:
            updated.status = "satisfied"
        planned = [
            *excluded,
            Appointment(
                id=original.id if original else key,
                listing_id=key,
                slot=slot,
                status="confirmed",
                revision=0,
            ),
        ]
        revised.append(updated)
    return revised, ""
