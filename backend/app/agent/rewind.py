"""A rewind plan is read-only and re-derived under workspace/session locks on confirmation."""

import hashlib
import json
from dataclasses import dataclass

from app.agent import approvals, store
from app.agent.errors import AgentError
from app.agent.models import (
    PendingActionView,
    RewindChanged,
    RewindPreview,
    RewindResult,
    RewindTurnInput,
    TaskInput,
    UndoOption,
)
from app.agent.viewing_tasks import ViewingTask, read_task, save_task
from app.rental import undo, viewings
from app.rental.workspaces import require_workspace


@dataclass
class Plan:
    turn_id: int
    preview: RewindPreview
    selected: TaskInput | None
    schedule: viewings.Schedule | None


def describe(action: PendingActionView, option: UndoOption | None = None) -> str:
    if option and option.operation == "reuse":
        return f"{action.title} · 重复引用，未产生实际变更。"
    if action.tool == "save_external_candidate" and action.status == "approved":
        saved = (action.result or {}).get("listings")
        if saved:
            existing = set((action.result or {}).get("existing_listing_ids", []))
            updated = set((action.result or {}).get("updated_listing_ids", []))
            titles = "、".join(
                item["title"]
                + (
                    "（已有，来源已更新，保留）"
                    if item["id"] in updated
                    else "（已有，保留）"
                    if item["id"] in existing
                    else ""
                )
                for item in saved
            )
            return f"{action.title} · 已保存 {len(saved)} 套房源：{titles}"
    return " · ".join(
        [
            action.title,
            action.summary,
            *(f"{k}：{v}" for k, v in action.preview.items()),
        ]
    )


def plan(cursor, session: dict, target: RewindTurnInput, *, lock: bool = False) -> Plan:
    sid, owner = session["id"], session["workspace_id"]
    cursor.execute(store.TURNS_SQL + " ORDER BY t.id", (sid,))
    history = [store.read_turn(row) for row in cursor.fetchall()]
    inputs = store.inputs_for_turns(cursor, sid, {t.id for t in history})
    selected = None
    messages: list[str] = []
    missing = AgentError("turn_not_found", "找不到要回退的历史消息。", 404)
    active = store.active_turn_request(cursor, sid)
    task = read_task(cursor, sid)
    unanchored = [i for i in task.inputs if i.after_turn_id is None] if task else []
    if target.request_id:
        request = store.read_turn_request(cursor, sid, target.request_id)
        if not request or not request.text or request.status == "failed":
            raise missing
        restored_text = request.text
        # A request may finish between preview and confirmation, possibly after steering.
        # The completed request points at its final reply, not necessarily its first.
        task_id = request.turn.task_id if request.turn else task.id if task else None
        if task_id:
            start = next((t.id for t in history if t.task_id == task_id), None)
        else:
            start = request.turn.id if request.turn else None
        turns = [t for t in history if t.id >= start] if start is not None else []
    elif target.input_id:
        matches = [i for i in inputs + unanchored if i.id == target.input_id]
        if len(matches) != 1:
            raise missing
        selected = matches[0]
        anchor = matches[0].after_turn_id
        turns = [t for t in history if t.id > anchor] if anchor is not None else []
        messages.extend(
            i.text
            for i in inputs
            if i.after_turn_id == anchor and i.sequence >= selected.sequence
        )
        restored_text = selected.text
    else:
        turns = [t for t in history if t.id >= (target.turn_id or 0)]
        if not turns or turns[0].id != target.turn_id or not turns[0].text:
            raise missing
        restored_text = turns[0].text
    by_turn: dict[int, list[str]] = {}
    for item in inputs:
        if item.after_turn_id is not None:
            by_turn.setdefault(item.after_turn_id, []).append(item.text)
    for turn in turns:
        messages.extend(text for text in (turn.text, turn.reply) if text)
        messages.extend(by_turn.get(turn.id, []))
    if (
        (not selected or selected.after_turn_id is not None)
        and active
        and active.text
        and (not task or task.last_turn_id is None)
    ):
        messages.append(active.text)
    messages.extend(
        i.text
        for i in unanchored
        if not selected
        or selected.after_turn_id is not None
        or i.sequence >= selected.sequence
    )
    turn_id = turns[0].id if turns else (history[-1].id + 1 if history else 1)
    action_ids = {
        card["id"]
        for turn in turns
        if (card := turn.trace.result.get("pending_action"))
    }
    records = approvals.list_resolved_actions(cursor, owner, sid)
    actions = [a for a in records if a.id in action_ids or a.status == "verifying"]
    pending = approvals.latest_pending(cursor, owner, sid)
    schedule = (
        viewings.read_schedule(cursor, workspace_id=owner)
        if any(a.tool == undo.VIEWING and a.status == "approved" for a in actions)
        else None
    )
    changes = list(undo.options(cursor, owner, actions, schedule, lock=lock))
    if schedule:
        undo.viewing_impacts(schedule, changes)
    # Related rows participate in versioning without leaking their contents to the UI.
    options = [UndoOption.model_validate(item) for item in changes]
    by_action = {o.action_id: o for o in options}
    fingerprint = [
        changes,
        sid,
        target.request_id,
        active.request_id if active else None,
        target.input_id,
        target.turn_id,
        [t.id for t in turns],
        messages,
        pending.model_dump(mode="json") if pending else None,
        [a.model_dump(mode="json") for a in actions],
    ]
    return Plan(
        turn_id,
        RewindPreview(
            undo_options=options,
            version=hashlib.sha256(
                json.dumps(fingerprint, sort_keys=True, default=str).encode()
            ).hexdigest(),
            restored_text=restored_text,
            messages=messages,
            invalidated_cards=[describe(pending)] if pending else [],
            applied_changes=[
                describe(a, by_action.get(a.id))
                for a in actions
                if a.status == "approved"
                and not (
                    a.tool == "save_external_candidate"
                    and (a.result or {}).get("created_listing_ids") == []
                    and (a.result or {}).get("updated_listing_ids") == []
                )
            ],
            verifying=any(a.status == "verifying" for a in actions),
        ),
        selected,
        schedule,
    )


def preview(
    session_id: str,
    token: str | None,
    data: RewindTurnInput,
    *,
    workspace_id: str | None = None,
) -> RewindPreview:
    with store.connect() as connection, connection.cursor() as cursor:
        session = store.authorized_session(
            cursor, session_id, token, workspace_id=workspace_id
        )
        return plan(cursor, session, data).preview


def stop_retained_task(
    cursor, sid: str, turn_id: int, selected: TaskInput | None
) -> ViewingTask | None:
    # Only a task straddling the cut can retain references into the deleted suffix.
    cursor.execute(
        """SELECT a.task_id, t.id FROM agent_turns t
           LEFT JOIN agent_task_turns a ON a.turn_id = t.id
           WHERE t.session_id = %s AND t.id < %s ORDER BY t.id DESC LIMIT 1""",
        (sid, turn_id),
    )
    previous = cursor.fetchone()
    if not previous or not previous["task_id"]:
        return None
    task = read_task(cursor, sid, previous["task_id"])
    if not task or (selected is None and task.last_turn_id == previous["id"]):
        return None
    kept = [
        i
        for i in task.inputs
        if i.after_turn_id
        and i.after_turn_id < turn_id
        and (not selected or i.sequence < selected.sequence)
    ]
    stopped = ViewingTask(
        id=task.id,
        session_id=sid,
        status="stopped",
        mode=task.mode,
        initial_text=task.initial_text,
        initial_request_id=task.initial_request_id,
        last_turn_id=previous["id"],
        inputs=kept,
        rewind_input_facts_json=task.rewind_input_facts_json
        if selected and selected.after_turn_id == task.last_turn_id
        else None,
    )
    if selected:
        return stopped
    save_task(cursor, stopped)
    return None


def confirm(
    session_id: str,
    token: str | None,
    data: RewindTurnInput,
    mode,
    *,
    workspace_id: str | None = None,
) -> RewindResult | RewindChanged:
    if workspace_id is None and data.version is None and data.turn_id is not None:
        return store.rewind_legacy_session(session_id, token, data.turn_id, mode)
    with store.connect() as connection, connection.cursor() as cursor:
        owner = workspace_id
        if owner is None:
            owner = store.authorized_session(cursor, session_id, token)["workspace_id"]
            connection.commit()
        require_workspace(cursor, owner, lock="update")
        session = store.authorized_session(
            cursor, session_id, token, workspace_id=workspace_id, lock=True
        )
        if data.version is None and data.turn_id is not None:
            store.acquire_turn_lock(cursor, session_id)
            if store.active_turn_request(cursor, session_id):
                raise store.TurnBusy()
            return RewindChanged(preview=plan(cursor, session, data).preview)
        viewings.lock_schedule(cursor)
        # Keep only the result counters, never a copy of the deleted conversation.
        request = data.model_dump(exclude={"undo_listing_ids"})
        request["undo_action_ids"] = sorted(data.undo_action_ids)
        if data.undo_listing_ids:
            request["undo_listing_ids"] = sorted(data.undo_listing_ids)
        digest = hashlib.sha256(
            json.dumps([session_id, request], sort_keys=True).encode()
        ).hexdigest()
        cursor.execute(
            "SELECT result_json FROM agent_rewind_receipts WHERE request_hash=%s",
            (digest,),
        )
        if receipt := cursor.fetchone():
            row = store.authorized_session(
                cursor,
                session_id,
                token,
                workspace_id=workspace_id,
                include_profile=True,
            )
            return RewindResult(
                session=store._read_session_view(cursor, row, None, mode),
                restored_text="",
                replayed=True,
                **json.loads(receipt["result_json"]),
            )
        current = plan(cursor, session, data, lock=True)
        if current.preview.version != data.version or current.preview.verifying:
            return RewindChanged(preview=current.preview)
        chosen = set(data.undo_action_ids)
        selected = [
            o
            for o in current.preview.undo_options
            if not o.listing_id and o.action_id in chosen
        ]
        removals = [
            o
            for o in current.preview.undo_options
            if o.listing_id in data.undo_listing_ids and not o.blocked_reason
        ]
        if len(removals) != len(data.undo_listing_ids) or {
            o.listing_id for o in removals
        } != set(data.undo_listing_ids):
            return RewindChanged(preview=current.preview)
        if len(selected) != len(data.undo_action_ids) or any(
            o.blocked_reason or not chosen.issuperset(o.requires) for o in selected
        ):
            return RewindChanged(preview=current.preview)
        appointments = [o for o in selected if o.tool == undo.VIEWING]
        if appointments and (
            error := undo.selection_error(current.schedule, appointments)
        ):
            current.preview.selection_error = error
            return RewindChanged(preview=current.preview)
        active = store.active_turn_request(cursor, session_id)
        if not active:
            # Synchronous turns have no request row to invalidate before a late write.
            store.acquire_turn_lock(cursor, session_id)
        else:
            # A text-free tombstone lets all SSE subscribers observe cancellation.
            cursor.execute(
                """UPDATE agent_turn_requests SET status='failed', user_text='',
                error_code='turn_cancelled',tool=NULL WHERE session_id=%s AND status='running'""",
                (session_id,),
            )
        if current.selected and current.selected.after_turn_id is None:
            task = read_task(cursor, session_id, current.selected.task_id)
            assert task is not None
            current.turn_id = store.retain_unfinished_request(
                cursor, session, task, current.selected.sequence
            )
            retained = None
        else:
            retained = stop_retained_task(
                cursor, session_id, current.turn_id, current.selected
            )
        for action_id in dict.fromkeys(o.action_id for o in removals):
            action = approvals.read_action(cursor, owner, session_id, action_id)
            ids = [o.listing_id for o in removals if o.action_id == action_id]
            undo.remove_saved(cursor, owner, action_id, ids)
            receipt = dict(action.result or {})
            receipt.update(
                undone_listing_ids=ids, undone=set(ids) == set(receipt["listing_ids"])
            )
            cursor.execute(
                "UPDATE agent_pending_actions SET result_json=%s WHERE id=%s",
                (json.dumps(receipt), action_id),
            )
        undo.apply_viewings(cursor, owner, session_id, appointments)
        for option in selected:
            if option.tool != undo.VIEWING:
                undo.apply(cursor, owner, option.action_id)
            action = approvals.read_action(cursor, owner, session_id, option.action_id)
            cursor.execute(
                """UPDATE agent_pending_actions SET result_json=%s WHERE id=%s""",
                (json.dumps((action.result or {}) | {"undone": True}), action.id),
            )
        result = store.truncate_history(
            cursor,
            session,
            current.turn_id,
            current.preview.restored_text,
            mode,
            retained_task=retained,
        )
        cursor.execute(
            """INSERT INTO agent_rewind_receipts (request_hash,workspace_id,result_json)
                VALUES (%s,%s,%s)""",
            (
                digest,
                owner,
                result.model_dump_json(
                    include={"rewound_turn_id", "removed_turns", "had_snapshot"}
                ),
            ),
        )
        connection.commit()
    if active:
        from app.agent.stream import cancel_turn

        cancel_turn(session_id, active.request_id)
    return result
