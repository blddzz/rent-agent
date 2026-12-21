"""Opt-in compaction transaction & concurrency checks on isolated temporary MySQL."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock

import pytest

from app.agent_core import AgentKernel, ModelBudgetConfig
from app.agent_core.compaction import (
    PREVENTIVE_ATTEMPTED_META_KEY,
    SummaryCoordinator,
    SummaryRequest,
    SummaryResult,
    history_digest,
)
from app.agent_core.rewind import RewindCommand
from app.agent_core.storage import (
    claim_message_meta_flag,
    load_history_and_compaction,
    record_compaction_usage_event,
)
from app.db import connect, use_database_settings
from app.llm import TokenUsage
from app.rental_agent.db_init import initialize_v2_database
from tests.support.scripted_model import ScriptedModelProvider, ScriptedStep
from tests.test_v2_mysql import _mysql_settings

pytestmark = pytest.mark.skipif(
    not (os.getenv("V2_TEST_MYSQL_PORT") and os.getenv("V2_TEST_MYSQL_PASSWORD")),
    reason="Use scripts/verify_v2_mysql.ps1 for the isolated MySQL server.",
)


def _summary(text: str) -> str:
    return (
        f"1. 临时条件与排除：{text}\n"
        "2. 关键房源与待核实事项：#4 H42 快照2026-12-10\n"
        "3. 操作与审批结果：无\n"
        "4. 未完成事项：无\n"
        "5. 事实基准声明：以上仅为历史参考。"
    )


def test_compaction_race_and_rewind_on_mysql():
    settings = _mysql_settings(os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"))
    initialize_v2_database(settings)
    db_cfg = settings.to_database_settings()

    both_started = Event()
    release = Event()
    lock = Lock()
    entered = 0

    class _SyncSummary:
        def summarize(self, request: SummaryRequest) -> SummaryResult | None:
            nonlocal entered
            with lock:
                entered += 1
                if entered == 2:
                    both_started.set()
            assert release.wait(timeout=5)
            return SummaryResult(
                summary_text=_summary("滨江 4500 / 其他区 4000"),
                usage=TokenUsage(input_tokens=60, output_tokens=20, total_tokens=80),
            )

    coord = SummaryCoordinator(db_settings=db_cfg, summary_generator=_SyncSummary())
    runners = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[
                ScriptedStep(
                    chunks=("回复1" * 300,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=500, output_tokens=40, total_tokens=540
                    ),
                ),
                ScriptedStep(
                    chunks=("回复2" * 300,),
                    stop_reason="stop",
                    usage=TokenUsage(
                        input_tokens=600, output_tokens=40, total_tokens=640
                    ),
                ),
            ]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m1",
            history_generation=0,
            text="一" * 400,
        )
        runners.pop()()
        m2 = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="m2",
            history_generation=0,
            text="二" * 400,
        ).user_message
        history, _ = load_history_and_compaction(db_cfg, sess.id)
        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "",
                history_generation=0,
                history=history,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            f2 = pool.submit(
                coord.compact_if_possible,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id or "",
                history_generation=0,
                history=history,
                budget=ModelBudgetConfig(16_000, 4_000),
                estimated_input_tokens=11_000,
            )
            assert both_started.wait(timeout=5)
            release.set()
            assert sorted([f1.result(timeout=5), f2.result(timeout=5)]) == [False, True]

        view = kernel.get_session_view("default", sess.id)
        assert view.context_metrics.compaction_count == 1
        # Both concurrent provider calls returned 60/20/80: winner committed, loser discarded.
        assert view.context_metrics.compaction_usage == TokenUsage(
            input_tokens=120, output_tokens=40, total_tokens=160
        )
        assert view.context_metrics.estimated_input_tokens is None
        assert view.context_metrics.total_usage == TokenUsage(
            input_tokens=500, output_tokens=40, total_tokens=540
        )
        with (
            use_database_settings(db_cfg, reject_v1=True),
            connect() as conn,
            conn.cursor() as cursor,
        ):
            cursor.execute(
                "SELECT outcome, compaction_id, call_id FROM compaction_usage_events "
                "WHERE session_id = %s ORDER BY id ASC",
                (sess.id,),
            )
            ledger = cursor.fetchall()
            assert sorted(row["outcome"] for row in ledger) == [
                "committed",
                "discarded",
            ]
            # Re-recording the same call_id is idempotent (counted once).
            dup_call_id = str(ledger[0]["call_id"])
        assert (
            record_compaction_usage_event(
                db_cfg,
                call_id=dup_call_id,
                scope_id="default",
                session_id=sess.id,
                task_id=m2.task_id,
                history_generation=0,
                reason="preventive",
                outcome="failed",
                detail_reason="duplicate_probe",
                usage=TokenUsage(
                    input_tokens=999, output_tokens=999, total_tokens=1998
                ),
            )
            is True
        )
        assert kernel.get_session_view(
            "default", sess.id
        ).context_metrics.compaction_usage == TokenUsage(
            input_tokens=120, output_tokens=40, total_tokens=160
        )

        # Finish running task, then rewind to m2 anchor -> summary must be removed
        # while the billed compaction_usage ledger stays intact.
        runners.pop()()
        preview = kernel.preview_rewind("default", sess.id, m2.id, 0)
        kernel.rewind_session(
            "default",
            sess.id,
            RewindCommand(
                message_id=m2.id,
                history_generation=0,
                preview_token=preview.preview_token,
                client_request_id="rw-mysql",
            ),
        )
        after = kernel.get_session_view("default", sess.id)
        assert after.history_generation == 1
        assert after.compaction_summary is None
        assert after.context_metrics.compaction_count == 0
        assert after.context_metrics.compaction_usage == TokenUsage(
            input_tokens=120, output_tokens=40, total_tokens=160
        )
    finally:
        kernel.shutdown()


def test_claim_message_meta_flag_race_and_digest_on_mysql():
    settings = _mysql_settings(os.getenv("V2_TEST_MYSQL_V2_DB", "rent_agent_v2_test"))
    initialize_v2_database(settings)
    db_cfg = settings.to_database_settings()
    runners = []
    kernel = AgentKernel(
        db_settings=db_cfg,
        model_provider=ScriptedModelProvider(
            steps=[ScriptedStep(chunks=("done",), stop_reason="stop")]
        ),
        budget=ModelBudgetConfig(16_000, 4_000),
        dispatcher=runners.append,
    )
    try:
        sess = kernel.create_session("default")
        sub = kernel.submit_message(
            "default",
            sess.id,
            client_request_id="meta-race-1",
            history_generation=0,
            text="测试并发预防标记",
        )
        history_before, _ = load_history_and_compaction(db_cfg, sess.id)
        msg_before = next(m for m in history_before if m.id == sub.user_message.id)
        digest_before = history_digest([msg_before])
        barrier = Barrier(2)

        def _claim() -> bool:
            barrier.wait(timeout=5)
            return claim_message_meta_flag(
                db_cfg,
                scope_id="default",
                session_id=sess.id,
                task_id=sub.task.id,
                history_generation=0,
                message_id=msg_before.id,
                flag_key=PREVENTIVE_ATTEMPTED_META_KEY,
            )

        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(_claim)
            f2 = pool.submit(_claim)
            assert sorted([f1.result(timeout=5), f2.result(timeout=5)]) == [
                False,
                True,
            ]

        history_after, _ = load_history_and_compaction(db_cfg, sess.id)
        msg_after = next(m for m in history_after if m.id == msg_before.id)
        assert msg_after.meta is not None
        assert msg_after.meta.get(PREVENTIVE_ATTEMPTED_META_KEY) is True
        assert history_digest([msg_after]) == digest_before
        runners.pop()()
    finally:
        kernel.shutdown()
