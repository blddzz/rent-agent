from datetime import datetime, time, timedelta

from app.agent.policy import BEIJING
from app.agent.viewing_tasks import ViewingTask, ViewingTaskItem
from app.rental.viewings import (
    Appointment,
    Schedule,
    ViewingError,
    ViewingSlot,
    check_slot,
)

SLOT_CONFLICTS = {"viewing_overlap", "insufficient_travel_buffer"}
STALE_APPOINTMENTS = {"stale_viewing_draft", "appointment_not_confirmed"}


def _replacement_slot(
    item: ViewingTaskItem, confirmed: list[Appointment], now: datetime
) -> ViewingSlot | None:
    if item.alternative_window is None or item.slot is None or item.listing_id is None:
        return None
    start = item.slot.starts_at.astimezone(BEIJING)
    day = start.date()
    duration = item.slot.ends_at - item.slot.starts_at
    opening, closing = (
        datetime.combine(day, time(hour), tzinfo=BEIJING)
        for hour in item.alternative_window
    )
    step = timedelta(minutes=30)
    possible_starts = [opening + i * step for i in range((closing - opening) // step)]
    possible_starts.sort(
        key=lambda candidate: (abs(candidate - start), candidate < start)
    )
    # Keep half-hour proposals when possible and use actual buffer boundaries for tighter gaps.
    boundaries = {max(opening, now)}
    for appointment in confirmed:
        buffer = (
            0
            if appointment.listing_id == item.listing_id
            else max(
                appointment.slot.travel_buffer_minutes, item.slot.travel_buffer_minutes
            )
        )
        boundaries.add(appointment.slot.ends_at + timedelta(minutes=buffer))
    possible_starts.extend(
        sorted(boundaries, key=lambda candidate: abs(candidate - start))
    )
    for candidate in possible_starts:
        end = candidate + duration
        if candidate < max(now, opening) or end > closing or candidate == start:
            continue
        slot = ViewingSlot(
            starts_at=candidate,
            ends_at=end,
            travel_buffer_minutes=item.slot.travel_buffer_minutes,
        )
        try:
            check_slot(item.listing_id, slot, confirmed)
        except ViewingError:
            continue
        return slot
    return None


def _reconsider(
    item: ViewingTaskItem, code: str, schedule: Schedule, now: datetime
) -> ViewingTaskItem | None:
    confirmed = [
        appointment
        for appointment in schedule.appointments
        if appointment.status == "confirmed"
    ]
    original = next(
        (
            appointment
            for appointment in confirmed
            if appointment.id == item.appointment_id
        ),
        None,
    )
    replacement = item.model_copy(
        update={
            "status": "queued",
            "action_id": None,
            "reason": None,
            "previous_failure": code,
            "approval_failure": None,
        }
    )
    if item.operation == "cancel" and original is None:
        replacement.status = "satisfied"
        return replacement
    if item.operation == "reschedule" and original is None:
        item.reason = "原预约已取消或不存在，已保留当前日程。"
        return None
    if item.operation == "cancel":
        assert original is not None
        replacement.slot = original.slot
        return replacement
    if original is not None:
        replacement.listing_id = item.listing_id = original.listing_id
    if item.listing_id is None or item.slot is None:
        return None
    target = next(
        (
            appointment
            for appointment in confirmed
            if (
                appointment.id == item.appointment_id
                or item.operation == "create"
                and appointment.listing_id == item.listing_id
            )
            and appointment.slot == item.slot
        ),
        None,
    )
    if target is not None:
        replacement.status = "satisfied"
        replacement.appointment_id = target.id
        return replacement
    others = [appointment for appointment in confirmed if appointment != original]
    if code in STALE_APPOINTMENTS:
        try:
            check_slot(item.listing_id, item.slot, others)
        except ViewingError:
            pass
        else:
            if item.slot.starts_at >= now:
                return replacement
    if slot := _replacement_slot(item, others, now):
        replacement.slot = slot
        return replacement
    item.reason = f"{item.reason} 要求的时段范围内没有可用的替代时间。"
    return None


def recover_viewing_conflict(
    task: ViewingTask, schedule: Schedule, now: datetime
) -> str:
    for index, item in enumerate(task.items):
        code = item.approval_failure
        if code is None:
            continue
        item.approval_failure = None
        if code not in SLOT_CONFLICTS | STALE_APPOINTMENTS:
            continue
        return replace_viewing_proposal(task, index, code, schedule, now)
    return ""


def replace_viewing_proposal(
    task: ViewingTask, index: int, code: str, schedule: Schedule, now: datetime
) -> str:
    item = task.items[index]
    if item.previous_failure == code:
        item.reason = f"{item.reason} 同一原因再次失败，已停止自动替换。"
        return f"《{item.title}》{item.reason}"
    replacement = _reconsider(item, code, schedule, now)
    if replacement is None:
        return f"《{item.title}》{item.reason}"
    task.items.insert(index + 1, replacement)
    if replacement.status == "satisfied":
        return f"《{item.title}》当前日程已符合要求。"
    return f"《{item.title}》原操作未生效，将按最新日程提出新方案。"
