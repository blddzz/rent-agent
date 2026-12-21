"""Direct SQLite behavioral contracts for app.agent_core.storage (no rental tables)."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from app.agent_core import KernelCommandError, PreparedAttachment, storage
from app.agent_core.budget import InputCalibration, MainMeasurement, MainRequestIdentity
from app.db import DatabaseSettings, connect, use_database_settings
from app.llm import TokenUsage


def _sqlite_settings(tmp_path: Path, name: str = "storage.db") -> DatabaseSettings:
    return DatabaseSettings(backend="sqlite", sqlite_path=str(tmp_path / name))


def _request_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _make_measurement(
    *,
    estimate: int,
    history_generation: int,
    compaction_id: int | None,
) -> MainMeasurement:
    return MainMeasurement(
        estimate=estimate,
        calibration=InputCalibration(
            main=MainRequestIdentity(
                protocol="openai",
                model="m" * 64,
                history_generation=history_generation,
                compaction_id=compaction_id,
            ),
            message_count=2,
            prefix_digest="a" * 64,
            input_tokens=estimate,
        ),
    )


def _insert_waiting_batch(
    settings: DatabaseSettings,
    *,
    scope_id: str,
    session_id: str,
    task_id: str,
    boot_id: str = "boot_1",
    tool_index: int = 1,
    stop_requested: int = 0,
    card_boot_id: str | None = None,
    card_id: str = "approval_1",
) -> tuple[int, str]:
    calls = [
        {
            "type": "tool_call",
            "id": "call_0",
            "name": "read_note",
            "arguments": {"id": "n0"},
        },
        {
            "type": "tool_call",
            "id": "call_1",
            "name": "write_note",
            "arguments": {"id": "n1"},
        },
        {
            "type": "tool_call",
            "id": "call_2",
            "name": "write_note",
            "arguments": {"id": "n2"},
        },
    ]
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
            INSERT INTO messages (session_id, task_id, role, kind, content_json, meta_json, created_at)
            VALUES (%s, %s, 'assistant', 'assistant', %s, %s, UTC_TIMESTAMP(6))
            """,
            (
                session_id,
                task_id,
                json.dumps(calls, ensure_ascii=False),
                json.dumps({"stop_reason": "tool_use"}),
            ),
        )
        batch_id = int(str(cur.lastrowid))
        cur.execute(
            """
            INSERT INTO messages (session_id, task_id, role, kind, content_json, meta_json, created_at)
            VALUES (%s, %s, 'tool_result', 'tool_result', %s, %s, UTC_TIMESTAMP(6))
            """,
            (
                session_id,
                task_id,
                json.dumps(
                    [
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_0",
                            "name": "read_note",
                            "content": "ok",
                            "is_error": False,
                        }
                    ]
                ),
                json.dumps({"call_index": 0, "batch_message_id": batch_id}),
            ),
        )
        cur.execute(
            """
            UPDATE tasks
            SET status='waiting_approval', boot_id=%s, active_batch_message_id=%s,
                next_tool_index=%s, stop_requested=%s
            WHERE id=%s AND session_id=%s
            """,
            (boot_id, batch_id, tool_index, stop_requested, task_id, session_id),
        )
        cur.execute(
            """
            INSERT INTO approvals (
                id, session_id, scope_id, task_id, tool_call_id, tool_name, title, summary,
                arguments_json, preview_json, status, boot_id, trigger_message_id, created_at
            ) VALUES (
                %s, %s, %s, %s, 'call_1', 'write_note', '写入笔记', '更新内容',
                %s, NULL, 'pending', %s, %s, UTC_TIMESTAMP(6)
            )
            """,
            (
                card_id,
                session_id,
                scope_id,
                task_id,
                json.dumps({"_kernel_write": 1, "index": tool_index}),
                card_boot_id or boot_id,
                batch_id,
            ),
        )
        conn.commit()
    return batch_id, card_id


def test_submit_user_message_idempotency_conflict_title_and_corruption_guard(
    tmp_path: Path,
):
    settings = _sqlite_settings(tmp_path, "submit.db")
    storage.initialize_kernel_database(settings)
    sess = storage.create_session(settings, "scope_s", title="")
    attachment = PreparedAttachment(
        filename="plan.png",
        mime_type="image/png",
        size_bytes=1,
        sha256="b" * 64,
        placeholder="[附件图片]",
        data_base64="AA==",
    )

    first = storage.submit_user_message(
        settings,
        scope_id="scope_s",
        session_id=sess.id,
        client_request_id="req_1",
        history_generation=0,
        text="  整理本周计划  ",
        attachments=[attachment],
        request_hash=_request_hash("plan"),
        boot_id="boot_a",
    )
    assert first.deduplicated is False
    assert first.user_message.content == [
        {"type": "text", "text": "整理本周计划"},
        {"type": "image", "mime_type": "image/png", "placeholder": "[附件图片]"},
    ]
    assert first.user_message.meta == {"attachments": [attachment.to_meta_dict()]}
    snap = storage.read_session_snapshot_data(settings, "scope_s", sess.id)
    assert snap.session.title == "整理本周计划"
    assert snap.active_task is not None and snap.active_task.id == first.task.id

    replay = storage.submit_user_message(
        settings,
        scope_id="scope_s",
        session_id=sess.id,
        client_request_id="req_1",
        history_generation=0,
        text="整理本周计划",
        attachments=[attachment],
        request_hash=_request_hash("plan"),
        boot_id="boot_b",
    )
    assert replay.deduplicated is True
    assert replay.task.id == first.task.id
    assert replay.user_message.id == first.user_message.id

    with pytest.raises(KernelCommandError) as hash_err:
        storage.submit_user_message(
            settings,
            scope_id="scope_s",
            session_id=sess.id,
            client_request_id="req_1",
            history_generation=0,
            text="不同内容",
            attachments=[],
            request_hash=_request_hash("other"),
            boot_id="boot_b",
        )
    assert (hash_err.value.status, hash_err.value.code) == (409, "request_id_conflict")
    assert hash_err.value.extra["existing_task_id"] == first.task.id

    with pytest.raises(KernelCommandError) as active_err:
        storage.submit_user_message(
            settings,
            scope_id="scope_s",
            session_id=sess.id,
            client_request_id="req_2",
            history_generation=0,
            text="并发第二句",
            attachments=[],
            request_hash=_request_hash("second"),
            boot_id="boot_b",
        )
    assert (active_err.value.status, active_err.value.code) == (
        409,
        "active_task_exists",
    )
    assert active_err.value.extra["active_task_id"] == first.task.id

    with pytest.raises(KernelCommandError) as gen_err:
        storage.submit_user_message(
            settings,
            scope_id="scope_s",
            session_id=sess.id,
            client_request_id="req_gen",
            history_generation=3,
            text="旧代次",
            attachments=[],
            request_hash=_request_hash("gen"),
            boot_id="boot_b",
        )
    assert (gen_err.value.status, gen_err.value.code) == (
        409,
        "stale_history_generation",
    )
    assert gen_err.value.extra["current_history_generation"] == 0

    # Corruption guard: replay when prompt message was deleted raises RuntimeError.
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("DELETE FROM messages WHERE id = %s", (first.user_message.id,))
        conn.commit()
    with pytest.raises(RuntimeError, match="missing its prompt message"):
        storage.submit_user_message(
            settings,
            scope_id="scope_s",
            session_id=sess.id,
            client_request_id="req_1",
            history_generation=0,
            text="整理本周计划",
            attachments=[attachment],
            request_hash=_request_hash("plan"),
            boot_id="boot_b",
        )


def test_submit_user_message_seeds_title_from_attachment_and_rejects_archived(
    tmp_path: Path,
):
    settings = _sqlite_settings(tmp_path, "submit-title.db")
    storage.initialize_kernel_database(settings)
    sess = storage.create_session(settings, "scope_s", title="")
    attachment = PreparedAttachment(
        filename="note.png",
        mime_type="image/png",
        size_bytes=1,
        sha256="c" * 64,
        placeholder="[截图说明]",
        data_base64="AA==",
    )
    sub = storage.submit_user_message(
        settings,
        scope_id="scope_s",
        session_id=sess.id,
        client_request_id="req_img",
        history_generation=0,
        text="   ",
        attachments=[attachment],
        request_hash=_request_hash("img"),
        boot_id="boot_1",
    )
    assert storage.read_session_snapshot_data(
        settings, "scope_s", sess.id
    ).session.title == ("[截图说明]")
    storage.finish_task_terminal(
        settings,
        scope_id="scope_s",
        session_id=sess.id,
        task_id=sub.task.id,
        status="stopped",
    )
    storage.archive_session(settings, "scope_s", sess.id)
    with pytest.raises(KernelCommandError) as err:
        storage.submit_user_message(
            settings,
            scope_id="scope_s",
            session_id=sess.id,
            client_request_id="req_after_archive",
            history_generation=0,
            text="再发一条",
            attachments=[],
            request_hash=_request_hash("after"),
            boot_id="boot_1",
        )
    assert (err.value.status, err.value.code) == (409, "session_archived")

    # Existing non-empty session title must not be overwritten.
    titled = storage.create_session(settings, "scope_s", title="固定标题")
    storage.submit_user_message(
        settings,
        scope_id="scope_s",
        session_id=titled.id,
        client_request_id="req_keep_title",
        history_generation=0,
        text="新消息不应覆盖标题",
        attachments=[],
        request_hash=_request_hash("keep"),
        boot_id="boot_1",
    )
    assert (
        storage.read_session_snapshot_data(settings, "scope_s", titled.id).session.title
        == "固定标题"
    )


def test_read_session_snapshot_pagination_measurement_validity_and_interrupted_tiebreak(
    tmp_path: Path,
):
    settings = _sqlite_settings(tmp_path, "snapshot.db")
    storage.initialize_kernel_database(settings)
    sess = storage.create_session(settings, "scope_a", title="快照校验")

    empty = storage.read_session_snapshot_data(settings, "scope_a", sess.id)
    assert (empty.messages, empty.has_more, empty.next_before_message_id) == (
        [],
        False,
        None,
    )
    with pytest.raises(KernelCommandError) as missing_err:
        storage.read_session_snapshot_data(settings, "wrong_scope", sess.id)
    assert (missing_err.value.status, missing_err.value.code) == (
        404,
        "session_not_found",
    )

    t1 = storage.submit_user_message(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        client_request_id="m1",
        history_generation=0,
        text="问题1",
        attachments=[],
        request_hash=_request_hash("m1"),
        boot_id="b1",
    )
    storage.commit_assistant_and_finish_task(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        task_id=t1.task.id,
        history_generation=0,
        content=[{"type": "text", "text": "答1"}],
        usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
        stop_reason="stop",
        measurement=_make_measurement(
            estimate=100, history_generation=0, compaction_id=None
        ),
        compaction_id=None,
    )

    t2 = storage.submit_user_message(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        client_request_id="m2",
        history_generation=0,
        text="问题2",
        attachments=[],
        request_hash=_request_hash("m2"),
        boot_id="b1",
    )
    storage.commit_assistant_and_finish_task(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        task_id=t2.task.id,
        history_generation=0,
        content=[{"type": "text", "text": "答2"}],
        usage=TokenUsage(input_tokens=200, output_tokens=20, total_tokens=220),
        stop_reason="stop",
        measurement=_make_measurement(
            estimate=200, history_generation=0, compaction_id=None
        ),
        compaction_id=None,
    )

    page1 = storage.read_session_snapshot_data(settings, "scope_a", sess.id, limit=2)
    assert [m.id for m in page1.messages] == [t2.user_message.id, page1.messages[-1].id]
    assert page1.has_more is True
    assert page1.next_before_message_id == t2.user_message.id
    assert page1.estimated_input_tokens == 200
    assert page1.latest_calibration is not None
    assert len(page1.assistant_usages) == 2

    page2 = storage.read_session_snapshot_data(
        settings,
        "scope_a",
        sess.id,
        before_message_id=page1.next_before_message_id,
        limit=2,
    )
    assert page2.has_more is False
    assert page2.next_before_message_id is None
    assert page2.messages[0].id == t1.user_message.id

    # Mark t1 interrupted with a later updated_at than t2 (which is completed):
    # t2 must still win because ordering uses created_at DESC, latest_message_id DESC, id DESC.
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "UPDATE tasks SET status='interrupted', error_code='boot_lost', updated_at='2099-01-01 00:00:00' WHERE id=%s",
            (t1.task.id,),
        )
        cur.execute(
            "INSERT INTO compactions (session_id, first_kept_message_id, summary_text, usage_json, created_at) "
            "VALUES (%s, %s, '旧压缩', %s, UTC_TIMESTAMP(6))",
            (
                sess.id,
                t2.user_message.id,
                TokenUsage(
                    input_tokens=15, output_tokens=5, total_tokens=20
                ).model_dump_json(),
            ),
        )
        legacy_comp_id = int(str(cur.lastrowid))
        cur.execute(
            "INSERT INTO compactions (session_id, first_kept_message_id, summary_text, usage_json, created_at) "
            "VALUES (%s, %s, '新压缩', %s, UTC_TIMESTAMP(6))",
            (
                sess.id,
                t2.user_message.id,
                TokenUsage(
                    input_tokens=40, output_tokens=10, total_tokens=50
                ).model_dump_json(),
            ),
        )
        linked_comp_id = int(str(cur.lastrowid))
        conn.commit()

    # Ledger row for linked_comp_id supersedes its compactions.usage_json; legacy row stays included.
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO compaction_usage_events "
            "(call_id, session_id, task_id, history_generation, reason, outcome, compaction_id, usage_json, created_at) "
            "VALUES ('c_linked', %s, NULL, 0, 'preventive', 'committed', %s, %s, UTC_TIMESTAMP(6))",
            (
                sess.id,
                linked_comp_id,
                TokenUsage(
                    input_tokens=40, output_tokens=10, total_tokens=50
                ).model_dump_json(),
            ),
        )
        conn.commit()

    after_comp = storage.read_session_snapshot_data(settings, "scope_a", sess.id)
    assert after_comp.last_interrupted_task is None
    assert after_comp.estimated_input_tokens is None
    assert after_comp.latest_calibration is None
    assert after_comp.compaction_count == 2
    assert after_comp.compaction_summary is not None
    assert after_comp.compaction_summary.id == linked_comp_id
    assert legacy_comp_id != linked_comp_id
    assert after_comp.compaction_usages == [
        TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50),
        TokenUsage(input_tokens=15, output_tokens=5, total_tokens=20),
    ]

    # When meta lacks compaction_id key, calibration.main.compaction_id is checked against active_compaction_id
    # AND calibration.main.history_generation must match session.history_generation.
    t3 = storage.submit_user_message(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        client_request_id="m3",
        history_generation=0,
        text="问题3",
        attachments=[],
        request_hash=_request_hash("m3"),
        boot_id="b1",
    )
    stale_gen_measurement = _make_measurement(
        estimate=300, history_generation=1, compaction_id=linked_comp_id
    )
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO messages (session_id, task_id, role, kind, content_json, meta_json, created_at) "
            "VALUES (%s, %s, 'assistant', 'assistant', %s, %s, UTC_TIMESTAMP(6))",
            (
                sess.id,
                t3.task.id,
                json.dumps([{"type": "text", "text": "答3"}]),
                json.dumps({"main_measurement": stale_gen_measurement.model_dump()}),
            ),
        )
        cur.execute(
            "UPDATE tasks SET status='interrupted', active_task_slot=NULL, error_code='crash', error_message='中断' WHERE id=%s",
            (t3.task.id,),
        )
        conn.commit()
    interrupted_snap = storage.read_session_snapshot_data(settings, "scope_a", sess.id)
    assert interrupted_snap.estimated_input_tokens is None
    assert interrupted_snap.latest_calibration is None
    assert interrupted_snap.last_interrupted_task is not None
    assert interrupted_snap.last_interrupted_task.id == t3.task.id

    # Explicit meta["compaction_id"] = None overrides calibration.main.compaction_id.
    matching_cal = _make_measurement(
        estimate=250, history_generation=0, compaction_id=linked_comp_id
    )
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO messages (session_id, task_id, role, kind, content_json, meta_json, created_at) "
            "VALUES (%s, %s, 'assistant', 'assistant', %s, %s, UTC_TIMESTAMP(6))",
            (
                sess.id,
                t3.task.id,
                json.dumps([{"type": "text", "text": "答4"}]),
                json.dumps(
                    {
                        "compaction_id": None,
                        "main_measurement": matching_cal.model_dump(),
                    }
                ),
            ),
        )
        conn.commit()
    explicit_none_snap = storage.read_session_snapshot_data(
        settings, "scope_a", sess.id
    )
    assert explicit_none_snap.estimated_input_tokens is None
    assert explicit_none_snap.latest_calibration is None

    # Active task hides last_interrupted_task even if an earlier task was interrupted.
    t4 = storage.submit_user_message(
        settings,
        scope_id="scope_a",
        session_id=sess.id,
        client_request_id="m4",
        history_generation=0,
        text="问题4",
        attachments=[],
        request_hash=_request_hash("m4"),
        boot_id="b1",
    )
    active_snap = storage.read_session_snapshot_data(settings, "scope_a", sess.id)
    assert (
        active_snap.active_task is not None and active_snap.active_task.id == t4.task.id
    )
    assert active_snap.last_interrupted_task is None


def test_revise_waiting_task_skips_remaining_replays_and_respects_stop_priority(
    tmp_path: Path,
):
    settings = _sqlite_settings(tmp_path, "revise.db")
    storage.initialize_kernel_database(settings)
    sess = storage.create_session(settings, "scope_r", title="审批修改")
    sub = storage.submit_user_message(
        settings,
        scope_id="scope_r",
        session_id=sess.id,
        client_request_id="p1",
        history_generation=0,
        text="处理文档",
        attachments=[],
        request_hash=_request_hash("p1"),
        boot_id="boot_1",
    )
    _insert_waiting_batch(
        settings,
        scope_id="scope_r",
        session_id=sess.id,
        task_id=sub.task.id,
        boot_id="boot_1",
        tool_index=1,
    )

    with pytest.raises(KernelCommandError) as empty_err:
        storage.revise_waiting_task(
            settings,
            scope_id="scope_r",
            session_id=sess.id,
            task_id=sub.task.id,
            approval_id="approval_1",
            history_generation=0,
            client_request_id="rev_empty",
            text="   ",
            boot_id="boot_2",
        )
    assert (empty_err.value.status, empty_err.value.code) == (422, "empty_revision")

    # Wrong boot_id on card rejects atomically with no inbox/tool_result inserted.
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("UPDATE approvals SET boot_id='stale_boot' WHERE id='approval_1'")
        conn.commit()
    with pytest.raises(KernelCommandError) as boot_err:
        storage.revise_waiting_task(
            settings,
            scope_id="scope_r",
            session_id=sess.id,
            task_id=sub.task.id,
            approval_id="approval_1",
            history_generation=0,
            client_request_id="rev_bad_boot",
            text="改为摘要",
            boot_id="boot_2",
        )
    assert (boot_err.value.status, boot_err.value.code) == (409, "approval_conflict")
    assert (
        storage.read_session_snapshot_data(settings, "scope_r", sess.id).inbox_items
        == []
    )
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("UPDATE approvals SET boot_id='boot_1' WHERE id='approval_1'")
        conn.commit()

    changed = storage.revise_waiting_task(
        settings,
        scope_id="scope_r",
        session_id=sess.id,
        task_id=sub.task.id,
        approval_id="approval_1",
        history_generation=0,
        client_request_id="rev_1",
        text="  改为仅生成摘要  ",
        boot_id="boot_2",
    )
    assert changed.task.status == "running"
    assert changed.approval is not None and changed.approval.status == "cancelled"
    assert changed.approval.result == {"status": "cancelled", "reason": "revised"}
    skipped = [m for m in changed.messages if m.role == "tool_result"]
    assert [m.content[0]["tool_call_id"] for m in skipped] == ["call_1", "call_2"]
    assert [m.meta["completion_order"] for m in skipped if m.meta] == [1, 2]
    assert [m.meta["call_index"] for m in skipped if m.meta] == [1, 2]
    assert all(m.content[0]["is_error"] is True for m in skipped)
    assert all(m.details == {"status": "skipped", "executed": False} for m in skipped)
    revise_msg = changed.messages[-1]
    assert revise_msg.kind == "revise"
    assert revise_msg.meta == {"approval_id": "approval_1"}
    assert changed.inbox_items[0].status == "consumed"
    assert changed.inbox_items[0].consumed_message_id == revise_msg.id

    # Same-ID replay returns existing command without inserting duplicate messages.
    replayed = storage.revise_waiting_task(
        settings,
        scope_id="scope_r",
        session_id=sess.id,
        task_id=sub.task.id,
        approval_id="approval_1",
        history_generation=0,
        client_request_id="rev_1",
        text="改为仅生成摘要",
        boot_id="boot_3",
    )
    assert replayed.messages == ()
    assert replayed.inbox_items[0].id == changed.inbox_items[0].id
    assert replayed.approval is not None and replayed.approval.id == "approval_1"

    for bad_kwargs in (
        {"text": "不同修改", "approval_id": "approval_1"},
        {"text": "改为仅生成摘要", "approval_id": "approval_other"},
    ):
        with pytest.raises(KernelCommandError) as conflict:
            storage.revise_waiting_task(
                settings,
                scope_id="scope_r",
                session_id=sess.id,
                task_id=sub.task.id,
                history_generation=0,
                client_request_id="rev_1",
                boot_id="boot_3",
                **bad_kwargs,
            )
        assert (conflict.value.status, conflict.value.code) == (
            409,
            "request_id_conflict",
        )

    # Stop priority: waiting_approval task with stop_requested=1 rejects revision.
    _insert_waiting_batch(
        settings,
        scope_id="scope_r",
        session_id=sess.id,
        task_id=sub.task.id,
        boot_id="boot_2",
        tool_index=1,
        stop_requested=1,
        card_id="approval_2",
    )
    with pytest.raises(KernelCommandError) as stop_err:
        storage.revise_waiting_task(
            settings,
            scope_id="scope_r",
            session_id=sess.id,
            task_id=sub.task.id,
            approval_id="approval_2",
            history_generation=0,
            client_request_id="rev_after_stop",
            text="不应生效",
            boot_id="boot_4",
        )
    assert (stop_err.value.status, stop_err.value.code) == (409, "approval_conflict")
    snap_after = storage.read_session_snapshot_data(settings, "scope_r", sess.id)
    assert snap_after.pending_approval is not None
    assert snap_after.pending_approval.id == "approval_2"

    # Unconsumed inbox item sharing client_request_id raises request_id_conflict.
    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "INSERT INTO inbox (session_id, task_id, client_request_id, text, status, created_at) "
            "VALUES (%s, %s, 'steer_unconsumed', '中途补充', 'queued', UTC_TIMESTAMP(6))",
            (sess.id, sub.task.id),
        )
        conn.commit()
    with pytest.raises(KernelCommandError) as inbox_err:
        storage.revise_waiting_task(
            settings,
            scope_id="scope_r",
            session_id=sess.id,
            task_id=sub.task.id,
            approval_id="approval_2",
            history_generation=0,
            client_request_id="steer_unconsumed",
            text="中途补充",
            boot_id="boot_4",
        )
    assert (inbox_err.value.status, inbox_err.value.code) == (
        409,
        "request_id_conflict",
    )


def test_commit_compaction_discard_reasons_call_id_dedup_and_no_orphan(tmp_path: Path):
    settings = _sqlite_settings(tmp_path, "compaction.db")
    storage.initialize_kernel_database(settings)
    sess = storage.create_session(settings, "scope_c", title="压缩分账")
    t1 = storage.submit_user_message(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        client_request_id="c1",
        history_generation=0,
        text="第一轮",
        attachments=[],
        request_hash=_request_hash("c1"),
        boot_id="b1",
    )
    storage.commit_assistant_and_finish_task(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        task_id=t1.task.id,
        history_generation=0,
        content=[{"type": "text", "text": "答复一"}],
        usage=None,
        stop_reason="stop",
    )
    t2 = storage.submit_user_message(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        client_request_id="c2",
        history_generation=0,
        text="第二轮",
        attachments=[],
        request_hash=_request_hash("c2"),
        boot_id="b1",
    )
    history, base = storage.load_history_and_compaction(settings, sess.id)
    assert base is None
    digest_all = storage.message_history_digest(history)
    anchor = history[-1]
    digest_anchor = storage.message_history_digest([anchor])

    # Missing session/wrong scope writes NO ledger row (no orphan).
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="wrong_scope",
            session_id=sess.id,
            task_id=t2.task.id,
            history_generation=0,
            base_compaction_id=None,
            base_first_kept_message_id=None,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id,
            expected_anchor_digest=digest_anchor,
            summary_text="orphan",
            usage=TokenUsage(input_tokens=11, output_tokens=1, total_tokens=12),
            call_id="orphan_call",
        )
        is None
    )

    # Discarded call with usage=None writes nothing; duplicate call_id does not double-count.
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="scope_c",
            session_id=sess.id,
            task_id=t2.task.id,
            history_generation=9,
            base_compaction_id=None,
            base_first_kept_message_id=None,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id,
            expected_anchor_digest=digest_anchor,
            summary_text="stale-no-usage",
            usage=None,
            call_id="unused_none",
        )
        is None
    )
    for (
        call_id,
        gen,
        expected_reason,
        bad_hist,
        bad_anchor,
        task_id,
        base_id,
        base_kept,
        kept_id,
    ) in (
        (
            "d_gen",
            9,
            "stale_generation",
            digest_all,
            digest_anchor,
            t2.task.id,
            None,
            None,
            anchor.id,
        ),
        (
            "d_task",
            0,
            "task_not_running",
            digest_all,
            digest_anchor,
            t1.task.id,
            None,
            None,
            anchor.id,
        ),
        (
            "d_base",
            0,
            "stale_base",
            digest_all,
            digest_anchor,
            t2.task.id,
            999,
            1,
            anchor.id,
        ),
        (
            "d_hist",
            0,
            "history_changed",
            "0" * 64,
            digest_anchor,
            t2.task.id,
            None,
            None,
            anchor.id,
        ),
        (
            "d_anchor",
            0,
            "anchor_changed",
            digest_all,
            "0" * 64,
            t2.task.id,
            None,
            None,
            anchor.id,
        ),
    ):
        assert (
            storage.commit_compaction_if_matching(
                settings,
                scope_id="scope_c",
                session_id=sess.id,
                task_id=task_id,
                history_generation=gen,
                base_compaction_id=base_id,
                base_first_kept_message_id=base_kept,
                expected_history_digest=bad_hist,
                first_kept_message_id=kept_id,
                expected_anchor_digest=bad_anchor,
                summary_text=expected_reason,
                usage=TokenUsage(input_tokens=10, output_tokens=2, total_tokens=12),
                call_id=call_id,
            )
            is None
        )
    # Duplicate discarded call_id is ignored idempotently.
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="scope_c",
            session_id=sess.id,
            task_id=t2.task.id,
            history_generation=9,
            base_compaction_id=None,
            base_first_kept_message_id=None,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id,
            expected_anchor_digest=digest_anchor,
            summary_text="dup-discard",
            usage=TokenUsage(input_tokens=10, output_tokens=2, total_tokens=12),
            call_id="d_gen",
        )
        is None
    )

    committed = storage.commit_compaction_if_matching(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        task_id=t2.task.id,
        history_generation=0,
        base_compaction_id=None,
        base_first_kept_message_id=None,
        expected_history_digest=digest_all,
        first_kept_message_id=anchor.id,
        expected_anchor_digest=digest_anchor,
        summary_text="有效摘要",
        usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
        call_id="c_ok",
    )
    assert committed is not None
    assert committed.compaction_count == 1
    assert committed.summary.first_kept_message_id == anchor.id
    # 5 discarded (10+2) + 1 committed (50+10) = (100, 20, 120)
    assert committed.compaction_usage == TokenUsage(
        input_tokens=100, output_tokens=20, total_tokens=120
    )

    # anchor_not_advanced rejects <= base_first_kept_message_id without touching compactions.
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="scope_c",
            session_id=sess.id,
            task_id=t2.task.id,
            history_generation=0,
            base_compaction_id=committed.summary.id,
            base_first_kept_message_id=anchor.id,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id,
            expected_anchor_digest=digest_anchor,
            summary_text="未前移",
            usage=TokenUsage(input_tokens=7, output_tokens=3, total_tokens=10),
            call_id="d_not_adv",
        )
        is None
    )

    # Stop priority: stop_requested rejects commit with task_not_running.
    storage.request_task_stop(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        task_id=t2.task.id,
        history_generation=0,
    )
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="scope_c",
            session_id=sess.id,
            task_id=t2.task.id,
            history_generation=0,
            base_compaction_id=committed.summary.id,
            base_first_kept_message_id=anchor.id,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id + 1,
            expected_anchor_digest=digest_anchor,
            summary_text="停止后提交",
            usage=TokenUsage(input_tokens=5, output_tokens=1, total_tokens=6),
            call_id="d_stopped",
        )
        is None
    )
    storage.finish_task_terminal(
        settings,
        scope_id="scope_c",
        session_id=sess.id,
        task_id=t2.task.id,
        status="stopped",
    )
    storage.archive_session(settings, "scope_c", sess.id)
    assert (
        storage.commit_compaction_if_matching(
            settings,
            scope_id="scope_c",
            session_id=sess.id,
            task_id=None,
            history_generation=0,
            base_compaction_id=committed.summary.id,
            base_first_kept_message_id=anchor.id,
            expected_history_digest=digest_all,
            first_kept_message_id=anchor.id + 1,
            expected_anchor_digest=digest_anchor,
            summary_text="归档后提交",
            usage=TokenUsage(input_tokens=3, output_tokens=1, total_tokens=4),
            call_id="d_archived",
        )
        is None
    )

    with (
        use_database_settings(settings, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT call_id, outcome, detail_reason, compaction_id FROM compaction_usage_events "
            "WHERE session_id = %s ORDER BY id ASC",
            (sess.id,),
        )
        rows = cur.fetchall()
    assert [(r["call_id"], r["outcome"], r["detail_reason"]) for r in rows] == [
        ("d_gen", "discarded", "stale_generation"),
        ("d_task", "discarded", "task_not_running"),
        ("d_base", "discarded", "stale_base"),
        ("d_hist", "discarded", "history_changed"),
        ("d_anchor", "discarded", "anchor_changed"),
        ("c_ok", "committed", None),
        ("d_not_adv", "discarded", "anchor_not_advanced"),
        ("d_stopped", "discarded", "task_not_running"),
        ("d_archived", "discarded", "session_archived"),
    ]
    assert all(
        r["compaction_id"]
        == (committed.summary.id if r["outcome"] == "committed" else None)
        for r in rows
    )
    snap = storage.read_session_snapshot_data(settings, "scope_c", sess.id)
    assert snap.compaction_count == 1
