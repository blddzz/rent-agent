"""Business changes captured in the same transaction as the approval."""

import json

from app.rental import viewings
from app.rental.listings import read_listings
from app.rental.memories import _read_memories, restore_memory
from app.rental.workspaces import WorkspaceUpdate, require_workspace, update_workspace

VIEWING = "manage_viewing"
MEMORY = "record_workspace_memory"
PREFERENCES = "update_workspace_preferences"
FIELDS = (
    "city",
    "max_monthly_rent_cny",
    "lease_months",
    "preferences_text",
    "destination_address",
)


def initialize(cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workspace_changes (
            sequence_id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            workspace_id VARCHAR(32) NOT NULL,
            action_id VARCHAR(32) NOT NULL UNIQUE,
            record_id VARCHAR(32) NOT NULL,
            before_json JSON NOT NULL,
            after_json JSON NOT NULL,
            protected TINYINT(1) NOT NULL DEFAULT 0,
            undone TINYINT(1) NOT NULL DEFAULT 0,
            INDEX workspace_change_history (workspace_id, sequence_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)

    # External IDs are deterministic. Deleting and reimporting the same offer
    # must never transfer the old approval's right to remove it.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS saved_listing_origins (
            listing_id VARCHAR(32) PRIMARY KEY,
            action_id VARCHAR(32) NOT NULL,
            FOREIGN KEY (listing_id) REFERENCES listings(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)


def snapshot(cursor, owner: str, tool: str, arguments: dict) -> dict | None:
    if tool == VIEWING and arguments.get("appointment_id"):
        viewings.lock_schedule(cursor)
        try:
            return viewings.lookup_appointment(
                cursor, arguments["appointment_id"], workspace_id=owner, lock=True
            ).model_dump(mode="json")
        except viewings.ViewingError as error:
            if error.detail["code"] != "appointment_not_found":
                raise
            # execute_change reports a stale approval with its usual error.
            return None
    if tool == MEMORY:
        return next(
            (
                m.model_dump(mode="json")
                for m in _read_memories(cursor, owner)
                if m.content == arguments["content"]
            ),
            None,
        )
    if tool == PREFERENCES:
        row = require_workspace(cursor, owner)
        return {key: row[key] for key in FIELDS}
    return None


def record(
    cursor,
    owner: str,
    action_id: str,
    tool: str,
    arguments: dict,
    before: dict | None,
    result: dict,
) -> None:
    if tool == "save_external_candidate":
        for key in result.get("created_listing_ids", []):
            cursor.execute(
                "INSERT INTO saved_listing_origins (listing_id,action_id) VALUES (%s,%s)",
                (key, action_id),
            )
    if tool == VIEWING:
        after = viewings.lookup_appointment(
            cursor, result["appointment_id"], workspace_id=owner, lock=True
        ).model_dump(mode="json")
    elif tool in (PREFERENCES, MEMORY):
        after = snapshot(cursor, owner, tool, arguments)
    else:
        return
    if after is None:
        raise RuntimeError("审批写入后未找到生效的记录。")
    cursor.execute(
        """INSERT INTO workspace_changes
         (workspace_id,action_id,record_id,before_json,after_json)
         VALUES (%s,%s,%s,%s,%s)""",
        (
            owner,
            action_id,
            after["id"] if tool != PREFERENCES else "preferences",
            json.dumps({"created": True} if before is None else before),
            json.dumps(after),
        ),
    )


def valid_viewing_change(result, key, before, after):
    if not result or result.get("appointment_id") != key:
        return False
    try:
        applied = viewings.Appointment.model_validate(after)
        original = (
            viewings.Appointment.model_validate(before) if before is not None else None
        )
    except ValueError:
        return False
    if applied.id != key or applied.listing_id != result.get("listing_id"):
        return False
    if original is None:
        return result.get("operation") == "create" and applied.status == "confirmed"
    return (
        original.id == key
        and original.listing_id == applied.listing_id
        and original.status == "confirmed"
        and original.revision < applied.revision
        and result.get("operation")
        == ("cancel" if applied.status == "cancelled" else "reschedule")
    )


def options(cursor, owner, actions, schedule, *, lock=False):
    for action in actions:
        if action.status == "approved" and action.tool == "save_external_candidate":
            yield from saved_options(cursor, owner, action, lock=lock)
    eligible = {
        a.id: a
        for a in actions
        if a.status == "approved" and a.tool in (PREFERENCES, MEMORY, VIEWING)
    }
    if not eligible:
        return
    current = {"preferences": snapshot(cursor, owner, PREFERENCES, {})}
    current.update(
        {m.id: m.model_dump(mode="json") for m in _read_memories(cursor, owner)}
    )
    if schedule:
        current.update({a.id: a.model_dump(mode="json") for a in schedule.appointments})
    cursor.execute(
        """SELECT c.*, a.session_id FROM workspace_changes c
        LEFT JOIN agent_pending_actions a ON c.action_id=a.id
        WHERE c.workspace_id=%s AND c.undone=0 ORDER BY c.sequence_id DESC""",
        (owner,),
    )
    live = current.copy()
    dependencies = {}
    blocked = {}
    sid = next(iter(eligible.values())).session_id
    # Walk each record backwards. A retained write is a barrier even when its
    # value happens to match an older snapshot again.
    for row in cursor.fetchall():
        record_id = row["record_id"]
        if not eligible:
            break
        before = json.loads(row["before_json"])
        after = json.loads(row["after_json"])
        if record_id != "preferences" and before == {"created": True}:
            before = None
        elif (
            not isinstance(before, dict)
            or not isinstance(after, dict)
            or not after
            or (record_id == "preferences" and set(after) != set(FIELDS))
            or before.keys() != after.keys()
        ):
            blocked[record_id] = "缺少变更前的记录，无法安全还原。"
            continue
        action = eligible.get(row["action_id"])
        if (
            action
            and action.tool == VIEWING
            and not valid_viewing_change(action.result, record_id, before, after)
        ):
            blocked[record_id] = "缺少变更前的记录，无法安全还原。"
            continue
        eligible.pop(row["action_id"], None)
        changed = before != after
        if not action:
            if changed:
                blocked[record_id] = (
                    "其他会话已更新此记录。"
                    if row["session_id"] != sid
                    else "不能越过已保留的后续修改。"
                )
            continue
        newer = dependencies.setdefault(record_id, [])
        if row["protected"] or current.get(record_id) != after:
            blocked.setdefault(record_id, "记录已被手动修改或删除。")
        reason = blocked.get(record_id) if changed else "重复引用，未产生实际变更。"
        if changed and not reason:
            current[record_id] = before
        if action.tool == PREFERENCES and changed and before is not None:
            keys = [key for key in FIELDS if before[key] != after[key]]
            before, after = {k: before[k] for k in keys}, {k: after[k] for k in keys}
        operation = "create" if before is None else "update" if changed else "reuse"
        if action.tool == VIEWING:
            operation = action.result["operation"]
        yield dict(
            current=live.get(record_id),
            requires=list(newer),
            action_id=action.id,
            tool=action.tool,
            operation=operation,
            before=before,
            after=after,
            restore=before if not reason else None,
            blocked_reason=reason,
        )
        if changed:
            newer.append(action.id)
    for action in eligible.values():
        yield dict(
            action_id=action.id,
            tool=action.tool,
            current=live.get(
                "preferences"
                if action.tool == PREFERENCES
                else (action.result or {}).get("appointment_id")
                if action.tool == VIEWING
                else (action.result or {}).get("memory", {}).get("id")
            ),
            operation="unknown",
            before=None,
            after=action.result,
            restore=None,
            blocked_reason="缺少变更前的记录，无法安全还原。",
        )


def apply(cursor, owner: str, action_id: str) -> None:
    cursor.execute(
        "SELECT * FROM workspace_changes WHERE workspace_id=%s AND action_id=%s",
        (owner, action_id),
    )
    row = cursor.fetchone()
    before = json.loads(row["before_json"])
    if row["record_id"] == "preferences":
        update_workspace(
            owner, WorkspaceUpdate.model_validate(before), transaction=cursor
        )
    else:
        restore_memory(
            cursor,
            owner,
            row["record_id"],
            None if before == {"created": True} else before,
        )
    cursor.execute(
        "UPDATE workspace_changes SET undone=1 WHERE action_id=%s", (action_id,)
    )


def saved_options(cursor, owner, action, *, lock):
    result = action.result or {}
    created = sorted(set(result.get("created_listing_ids", [])))
    if not created:
        return
    current = {
        r.id: r.model_dump(mode="json")
        for r in read_listings(cursor, created, workspace_id=owner, lock=lock)
    }
    placeholders = ", ".join(["%s"] * len(created))
    suffix = " FOR UPDATE" if lock else ""
    related = {key: {} for key in created}
    for table, label, order in (
        ("saved_listing_origins", "来源", "listing_id"),
        ("viewing_appointments", "看房预约", "id"),
        ("viewing_drafts", "看房草稿", "id"),
        ("viewing_listing_availability", "在租状态记录", "listing_id"),
    ):
        cursor.execute(
            f"SELECT * FROM {table} WHERE listing_id IN ({placeholders}) ORDER BY {order}{suffix}",
            tuple(created),
        )
        for row in cursor.fetchall():
            related[row["listing_id"]].setdefault(label, []).append(row)

    for saved in result.get("listings", []):
        key = saved["id"]
        if key not in related:
            continue
        live = current.get(key)
        links = related[key]
        origin = links.pop("来源", [])
        reasons = []
        if not live:
            reasons.append("候选房源已删除")
        else:
            if not origin or origin[0]["action_id"] != action.id:
                reasons.append("无法确认当前房源仍为本次新增")
            if live["confirmed_fields"]:
                reasons.append("已有字段确认")
            reasons.extend(
                f"关联 {len(rows)} 条{label}" for label, rows in links.items()
            )
            if live != saved and not live["confirmed_fields"]:
                reasons.append("房源已被手动或其他会话修改")
        yield dict(
            action_id=action.id,
            listing_id=key,
            tool=action.tool,
            operation="create",
            before=None,
            after=saved,
            current=live,
            restore=None,
            blocked_reason="，".join(reasons) or None,
            related=links,
        )


def remove_saved(cursor, owner, action_id, ids):
    for key in ids:
        cursor.execute(
            """DELETE FROM listings WHERE workspace_id=%s AND id=%s
            AND EXISTS (SELECT 1 FROM saved_listing_origins WHERE listing_id=%s AND action_id=%s)""",
            (owner, key, key, action_id),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("候选房源已变更，无法撤销保存。")


def viewing_targets(options):
    # Newest first, so the oldest selected change determines the final state.
    return {o.after["id"]: o for o in options}


def apply_viewings(cursor, owner, session_id, options):
    for option in options:
        cursor.execute(
            "UPDATE workspace_changes SET undone=1 WHERE workspace_id=%s AND action_id=%s",
            (owner, option.action_id),
        )
    for key, option in viewing_targets(options).items():
        current = viewings.Appointment.model_validate(option.current)
        if option.before is None:
            viewings.apply_appointment(
                cursor, "cancel", current.listing_id, current.slot, key
            )
            continue
        original = viewings.Appointment.model_validate(option.before)
        viewings.apply_appointment(
            cursor, "reschedule", original.listing_id, original.slot, key
        )
        # Only an exact predecessor in this session can inherit the new revision.
        cursor.execute(
            """SELECT c.action_id,c.after_json,a.session_id FROM workspace_changes c
            LEFT JOIN agent_pending_actions a ON a.id=c.action_id
            WHERE c.workspace_id=%s AND c.record_id=%s AND c.undone=0
            ORDER BY c.sequence_id DESC LIMIT 1""",
            (owner, key),
        )
        previous = cursor.fetchone()
        if (
            previous
            and previous["session_id"] == session_id
            and json.loads(previous["after_json"]) == option.before
        ):
            cursor.execute(
                "UPDATE workspace_changes SET after_json=%s WHERE action_id=%s",
                (
                    json.dumps(option.before | {"revision": current.revision + 1}),
                    previous["action_id"],
                ),
            )


def viewing_impacts(schedule, changes):
    selectable = [
        item
        for item in changes
        if item["tool"] == VIEWING and not item["blocked_reason"]
    ]
    movable = {item["after"]["id"] for item in selectable}
    intermediate = {key for item in selectable for key in item["requires"]}
    candidates = {c.id: c for c in schedule.candidates}
    for item in changes:
        if item["tool"] != VIEWING:
            continue
        after = item["after"] or {}
        candidate = candidates.get(after.get("listing_id"))
        if candidate:
            item["listing_title"] = candidate.title
            item["availability"] = (
                candidate.availability.model_dump(mode="json")
                if candidate.availability
                else None
            )
        if item["restore"]:
            original = viewings.Appointment.model_validate(item["restore"])
            try:
                viewings.check_restorations(schedule, {original.id: original})
            except viewings.ViewingError as error:
                # A longer chain can skip this intermediate slot, and another
                # selected change may release the conflicting appointment.
                if (
                    item["action_id"] in intermediate
                    or error.detail.get("conflicting_appointment_id") in movable
                ):
                    item["restore_warning"] = str(error)
                else:
                    item["blocked_reason"] = str(error)
                    item["restore"] = None


def selection_error(schedule, options):
    targets = {
        key: viewings.Appointment.model_validate(o.before) if o.before else None
        for key, o in viewing_targets(options).items()
    }
    try:
        viewings.check_restorations(schedule, targets)
    except viewings.ViewingError as error:
        return str(error)
    return None
