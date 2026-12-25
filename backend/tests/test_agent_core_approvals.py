import sqlite3

import pytest

from app import agent_core as core
from app import db
from app.llm import ToolCallBlock, ToolResultBlock
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep


def prepare(cursor, scope, name, args):
    return dict(
        title="Note",
        summary=args["text"],
        arguments=args,
        preview=args,
        preconditions={"private": "hidden"},
    )


def apply(cursor, scope, name, args, facts):
    assert facts == {"private": "hidden"}
    cursor.execute("INSERT INTO notes VALUES (%s)", (args["text"],))
    return core.ToolExecutionResult("saved", details={"saved": args["text"]})


def note(i):
    return ToolCallBlock(id=str(i), name="note", arguments={"text": str(i)})


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "kernel.db"
    settings = db.DatabaseSettings(
        _env_file=None, backend="sqlite", sqlite_path=str(path)
    )
    core.storage.initialize_kernel_database(settings)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE notes(body TEXT)")
    registry = core.ToolRegistry()
    registry.register(
        core.ToolSpec(
            "note",
            "save",
            {"type": "object"},
            False,
            lambda _: pytest.fail("ordinary handler"),
        )
    )

    def make(model, dispatcher=lambda run: run(), writer=apply):
        return core.AgentKernel(
            db_settings=settings,
            model_provider=model,
            tool_registry=registry,
            write_policy=core.WritePolicy(prepare, writer),
            dispatcher=dispatcher,
        )

    return path, make


def start(kernel):
    sid = kernel.create_session("scope").id
    kernel.submit_message(
        "scope", sid, client_request_id="prompt", history_generation=0, text="yes"
    )
    return sid


def decide(kernel, card, decision="approve"):
    return kernel.decide_approval(
        "scope",
        card.session_id,
        task_id=card.task_id,
        batch_message_id=card.trigger_message_id,
        approval_id=card.id,
        history_generation=0,
        client_request_id="request" + card.id,
        decision=decision,
    )


def script(*more_calls):
    return ScriptedModelProvider(
        steps=[
            ScriptedStep(
                tool_calls=(note(1), note(2), *more_calls), stop_reason="tool_use"
            ),
            ScriptedStep(chunks=("done",), stop_reason="stop"),
        ]
    )


def test_rebuild_separate_cards(setup):
    path, make = setup
    model = script()
    kernel = make(model)
    sid = start(kernel)
    view = kernel.get_session_view("scope", sid)
    assert view.active_task.status == "waiting_approval"
    assert "hidden" not in view.model_dump_json()
    kernel.shutdown()
    kernel = make(model)
    decide(kernel, view.pending_approval)
    second = kernel.get_session_view("scope", sid)
    assert second.active_task.step_count == 1
    assert second.pending_approval.summary == "2"
    decide(kernel, second.pending_approval)
    assert kernel.get_session_view("scope", sid).active_task is None
    assert "hidden" not in str(model.requests)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM notes").fetchall() == [("1",), ("2",)]


def statuses(kernel, sid):
    return [
        msg.details["status"]
        for msg in kernel.get_session_view("scope", sid).messages
        if msg.kind == "tool_result"
    ]


def test_dispatch_failure_closes_pairs_and_task(setup):
    path, make = setup
    model = script()
    kernel = make(model)
    sid = start(kernel)

    def broken(run):
        raise RuntimeError()

    kernel = make(model, broken)
    with pytest.raises(core.KernelCommandError, match="派发"):
        decide(kernel, kernel.get_session_view("scope", sid).pending_approval)
    view = kernel.get_session_view("scope", sid)
    assert view.active_task is view.pending_approval is None
    assert view.approval_history[0].status == "failed"
    assert statuses(kernel, sid) == ["failed", "skipped"]
    assert [r.content for r in _tool_results(view)] == [
        "写入失败，未生效，请重新核对当前事实。",
        "原计划已跳过，请重新规划。",
    ]
    assert len(model.requests) == 1


def test_competing_claims_bind_new_boot_and_execute_once(setup):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path, make = setup
    model = script()
    sid = start(make(model))
    queue = []
    kernel = make(model, queue.append)
    card = kernel.get_session_view("scope", sid).pending_approval
    barrier = Barrier(2)

    def claim(_):
        barrier.wait(timeout=3)
        try:
            return decide(kernel, card).status
        except core.KernelCommandError as exc:
            return exc.code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(claim, range(2))) == ["approval_conflict", "executing"]
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT tasks.status, tasks.boot_id, approvals.status, approvals.boot_id FROM tasks JOIN approvals ON tasks.id=approvals.task_id"
        ).fetchone() == ("running", kernel.boot_id, "executing", kernel.boot_id)
        assert conn.execute("SELECT count(*) FROM notes").fetchone() == (0,)
    (run,) = queue
    run()
    with pytest.raises(core.KernelCommandError):
        decide(kernel, card)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM notes").fetchall() == [("1",)]


def _tool_results(source):
    return [
        block
        for message in source.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]


@pytest.mark.parametrize(
    "case", ["reject", "receipt", "partial", "stale", "permanent", "queued"]
)
def test_replanning_and_rollback(setup, case):
    path, make = setup
    model = script()

    def writer(*args):
        apply(*args)
        if case == "stale":
            raise ValueError("hidden")
        return core.ToolExecutionResult("saved", continue_batch=case != "partial")

    kernel = make(model, writer=writer)
    sid = start(kernel)
    pending = kernel.get_session_view("scope", sid).pending_approval
    if case in ("receipt", "permanent"):
        with sqlite3.connect(path) as conn:
            condition = (
                "AND NEW.content_json LIKE '%saved%'" if case == "receipt" else ""
            )
            conn.execute(f"""CREATE TRIGGER fail_result BEFORE INSERT ON messages
                WHEN NEW.kind='tool_result' {condition} BEGIN SELECT RAISE(ABORT,'failure'); END""")
    if case == "queued":
        # New instructions arrive after the approval claim, before execution.
        queue = []
        kernel = make(model, dispatcher=queue.append, writer=writer)
        decide(kernel, pending)
        kernel.steer_task(
            "scope",
            sid,
            task_id=pending.task_id,
            history_generation=0,
            client_request_id="queued-steer",
            text="change plan",
        )
        queue.pop()()
    else:
        decide(kernel, pending, "reject" if case == "reject" else "approve")
    view = kernel.get_session_view("scope", sid)
    assert view.active_task is view.pending_approval is None
    expected = {
        "reject": "rejected",
        "partial": "completed",
        "queued": "completed",
    }.get(case, "failed")
    assert view.approval_history[0].status == expected
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM notes").fetchall() == (
            [("1",)] if case in ("partial", "queued") else []
        )
    if case == "permanent":
        assert len(model.requests) == 1
    else:
        assert statuses(kernel, sid) == [expected, "skipped"]
        assert len(model.requests) == 2
        assert "hidden" not in str(model.requests)
        results = _tool_results(model.requests[1])
        assert [(r.tool_call_id, r.is_error) for r in results] == [
            ("1", case not in ("partial", "queued")),
            ("2", True),
        ]
        if case == "reject":
            assert "用户已拒绝" in results[0].content
            assert "本调用未执行" in results[1].content
        else:
            assert results[0].content == (
                "写入失败，未生效，请重新核对当前事实。"
                if expected == "failed"
                else "saved"
            )
            assert results[1].content == "原计划已跳过，请重新规划。"


def test_reject_multiple_skipped_keeps_planning_guidance_once(setup):
    path, make = setup
    model = script(note(3))
    kernel = make(model)
    sid = start(kernel)
    decide(kernel, kernel.get_session_view("scope", sid).pending_approval, "reject")
    view = kernel.get_session_view("scope", sid)
    assert view.active_task is view.pending_approval is None
    assert statuses(kernel, sid) == ["rejected", "skipped", "skipped"]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM notes").fetchall() == []
    results = _tool_results(model.requests[1])
    assert [(r.tool_call_id, r.is_error) for r in results] == [
        ("1", True),
        ("2", True),
        ("3", True),
    ]
    rejected, skipped, other = results
    assert "本轮不要再次提出此操作" in rejected.content
    assert "跳过依赖" in rejected.content
    assert "未完成的独立事项" in rejected.content
    assert "逐项审批" in rejected.content
    assert skipped.content == other.content
    assert skipped.content.startswith("原计划已跳过")
    assert "跳过不代表用户拒绝" in skipped.content
    assert "独立事项" not in skipped.content


def test_twelfth_mixed_batch_resumes_at_exact_offset(setup):
    path, make = setup

    def read(i):
        return ToolCallBlock(id="r" + str(i), name="read", arguments={"i": i})

    model = ScriptedModelProvider(
        steps=[
            ScriptedStep(tool_calls=(read(i),), stop_reason="tool_use")
            for i in range(11)
        ]
        + [
            ScriptedStep(
                tool_calls=(read(11), note(1), read(12), note(2)),
                stop_reason="tool_use",
            ),
            ScriptedStep(chunks=("done",), stop_reason="stop"),
        ]
    )
    seen = []
    kernel = make(model)
    kernel.tool_registry.register(
        core.ToolSpec(
            "read",
            "read",
            {"type": "object"},
            True,
            lambda args: seen.append(args["i"]) or core.ToolExecutionResult("read"),
        )
    )
    sid = start(kernel)
    for index in (1, 3):
        view = kernel.get_session_view("scope", sid)
        assert view.active_task.step_count == 12
        assert seen == list(range(12 if index == 1 else 13))
        with sqlite3.connect(path) as conn:
            assert conn.execute(
                "SELECT active_batch_message_id,next_tool_index FROM tasks"
            ).fetchone() == (view.pending_approval.trigger_message_id, index)
        decide(kernel, view.pending_approval)
    assert len(model.requests) == 13 and not model.requests[-1].tools
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT step_count,status,active_batch_message_id FROM tasks"
        ).fetchone() == (12, "completed", None)


def test_lost_commit_ack_uses_durable_receipt(setup, monkeypatch):
    path, make = setup
    model = script()
    kernel = make(model)
    sid = start(kernel)
    original = db.SqliteConnection.commit
    lost = []

    def commit(conn):
        original(conn)
        if not lost and conn.execute("SELECT body FROM notes").fetchone():
            lost.append(True)
            raise OSError("commit acknowledgment lost")

    monkeypatch.setattr(db.SqliteConnection, "commit", commit)
    decide(kernel, kernel.get_session_view("scope", sid).pending_approval)
    assert lost
    assert kernel.get_session_view("scope", sid).pending_approval.summary == "2"
    assert statuses(kernel, sid) == ["completed"]


def test_events_observe_committed_state_even_if_listener_fails(setup, monkeypatch):
    path, make = setup
    kernel = make(script())
    publish = kernel.event_bus.publish
    observed = []

    def listener(sid, generation, kind, payload):
        if kind == "approval.updated":
            card = payload["approval"]
            with sqlite3.connect(path) as conn:
                observed.append(
                    (
                        card["status"],
                        conn.execute(
                            "SELECT status FROM approvals WHERE id=?", (card["id"],)
                        ).fetchone()[0],
                        conn.execute("SELECT count(*) FROM notes").fetchone()[0],
                        conn.execute(
                            "SELECT count(*) FROM messages WHERE kind='tool_result'"
                        ).fetchone()[0],
                    )
                )
            if card["status"] == "completed":
                raise RuntimeError("observer disconnected")
        return publish(sid, generation, kind, payload)

    monkeypatch.setattr(kernel.event_bus, "publish", listener)
    sid = start(kernel)
    decide(kernel, kernel.get_session_view("scope", sid).pending_approval)
    assert observed == [
        ("pending", "pending", 0, 0),
        ("executing", "executing", 0, 0),
        ("completed", "completed", 1, 1),
        ("pending", "pending", 1, 1),
    ]


def test_wrong_target_cannot_claim_current_card(setup):
    path, make = setup
    kernel = make(script())
    sid = start(kernel)
    card = kernel.get_session_view("scope", sid).pending_approval
    for wrong in ({"task_id": "wrong"}, {"trigger_message_id": 0}, {"id": "wrong"}):
        with pytest.raises(core.KernelCommandError) as exc:
            decide(kernel, card.model_copy(update=wrong))
        assert exc.value.status == 409
    assert kernel.get_session_view("scope", sid).pending_approval == card
