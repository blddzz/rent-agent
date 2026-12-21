from app.agent import store
from app.agent.errors import AgentError
from app.agent.models import TaskInput, TaskInputBody, TaskInputKind, TaskInputReceipt
from app.agent.viewing_tasks import read_task, save_task


def continue_task(
    workspace_id: str, session_id: str, task_id: str, after_turn_id: int
) -> None:
    with store.connect() as connection, connection.cursor() as cursor:
        store.authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        task = read_task(cursor, session_id, task_id)
        if task is None:
            raise AgentError("task_not_found", "找不到该任务。", 404)
        if after_turn_id in task.continued_turns:
            return
        if (
            task.status != "waiting_continue"
            or task.continue_after_turn_id != after_turn_id
        ):
            raise AgentError("task_not_paused", "任务进度已变化，请重新核对。", 409)
        task.continued_turns.append(after_turn_id)
        task.status = "running"
        task.question = None
        task.continue_after_turn_id = None
        resume = store.register_resume(cursor, session_id)
        task.resume_request_id = resume.request_id
        save_task(cursor, task)
        connection.commit()
    from app.agent.stream import start_turn

    start_turn(session_id, None, resume, workspace_id=workspace_id)


def accept_task_input(
    workspace_id: str,
    session_id: str,
    task_id: str,
    kind: TaskInputKind,
    data: TaskInputBody,
) -> TaskInputReceipt:
    with store.connect() as connection, connection.cursor() as cursor:
        store.authorized_session(
            cursor, session_id, None, workspace_id=workspace_id, lock=True
        )
        task = read_task(cursor, session_id, task_id)
        if task is None:
            raise AgentError("task_not_found", "找不到该任务。", 404)
        resume = None
        existing = next(
            (entry for entry in task.inputs if entry.id == data.request_id), None
        )
        if existing is not None:
            item = existing
            if item.text != data.text or item.kind != kind:
                raise AgentError(
                    "task_input_conflict", "这个请求编号已经用于另一条消息。"
                )
        else:
            answering = kind == "answer" and task.status == "waiting_input"
            steering = kind == "steer" and task.status == "running"
            item = TaskInput(
                id=data.request_id,
                task_id=task.id,
                kind=kind,
                text=data.text,
                status="pending" if answering or steering else "unapplied",
                sequence=len(task.inputs) + 1,
                after_turn_id=None if steering else task.last_turn_id,
            )
            task.inputs.append(item)
            if answering:
                task.status = "running"
                task.question = None
                task.resume_request_id = store.register_resume(
                    cursor, session_id
                ).request_id
            save_task(cursor, task)
            connection.commit()
        if kind == "answer" and item.status == "pending" and task.resume_request_id:
            resume = store.read_turn_request(cursor, session_id, task.resume_request_id)
        status = task.status
    if resume is not None and resume.status == "running":
        from app.agent.stream import start_turn

        start_turn(session_id, None, resume, workspace_id=workspace_id)
    return TaskInputReceipt(input=item, task_status=status)
