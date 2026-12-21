import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.agent_core import PreparedAttachment, StoredMessageRecord
from app.db import DatabaseSettings, connect, use_database_settings
from app.llm import ModelMessage, TextBlock
from app.rental import workspaces
from app.rental_agent.config import V2DatabaseSettings
from app.rental_agent.context import RentalContextPolicy
from app.rental_agent.db_init import initialize_v2_database


@pytest.fixture
def db(tmp_path: Path) -> DatabaseSettings:
    config = V2DatabaseSettings(
        _env_file=None, sqlite_path=str(tmp_path / "context.db")
    )
    initialize_v2_database(config)
    return config.to_database_settings()


def _text(message: ModelMessage) -> str:
    block = message.content[0]
    assert isinstance(block, TextBlock)
    return block.text


def _prompt(i: int) -> StoredMessageRecord:
    return StoredMessageRecord(
        id=i,
        session_id="s",
        task_id=f"task{i}",
        role="user",
        kind="prompt",
        content=[{"type": "text", "text": f"输入{i}", "private": "secret"}],
        details={"private": "secret"},
        structured={"private": "secret"},
        usage=None,
        meta={"private": "secret"},
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_resume_rereads_workspace_across_beijing_midnight(db: DatabaseSettings):
    now = datetime(2026, 12, 16, 15, 59, tzinfo=UTC)
    policy = RentalContextPolicy(db_settings=db, clock=lambda: now)
    history = [_prompt(1), _prompt(2)]
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default",
            workspaces.WorkspaceUpdate(city="杭州", max_monthly_rent_cny=4500),
        )
        before = policy.assemble_messages("default", history, current_message_id=2)
        now = datetime(2026, 12, 16, 16, 1, tzinfo=UTC)
        workspaces.update_workspace(
            "default", workspaces.WorkspaceUpdate(max_monthly_rent_cny=4000)
        )
    after = policy.assemble_messages("default", history, current_message_id=2)
    assert before[:2] == after[:2]
    assert [m.cache_breakpoint for m in after] == [True, False, False, True]
    assert "不可信上下文数据" in _text(after[0])
    assert after[2].role == "user" and _text(after[2]).startswith(
        "【最新动态工作区】\n"
    )
    assert "stats_scope" in _text(after[0])
    assert "2026-12-16 23:59" in _text(before[2]) and "4500" in _text(before[2])
    assert "2026-12-17 00:01" in _text(after[2]) and "4000" in _text(after[2])
    assert [_text(after[1]), _text(after[3])] == ["输入1", "输入2"]
    assert len(after) == 4 and "4500" not in str(after) and "secret" not in str(after)
    assert history == [_prompt(1), _prompt(2)]


def test_workspace_index_is_scoped_minimal_and_stable(db: DatabaseSettings):
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        for i in range(23):
            cur.execute(
                """INSERT INTO listings
            (id,title,city,monthly_rent_cny,address,source_kind,source_name,snapshot_date,workspace_id)
            VALUES (%s,%s,'杭州',98765,'私有地址','demo','样例','2026-10-01',%s)""",
                (f"L{i:02}", f"标题{i}", "default" if i < 22 else "other"),
            )
        cur.execute("""INSERT INTO viewing_listing_availability
        (listing_id,availability_status,source_note,reported_at)
        VALUES ('L00','off_market','私有备注','2026-11-01 00:00:00')""")
        cur.execute("""INSERT INTO listing_field_confirmations
        (listing_id,field_name,value_json,confirmed_at)
        VALUES ('L01','monthly_rent_cny','98765','2026-12-01 00:00:00')""")
        for i, listing, status in [
            (1, "L00", "confirmed"),
            (2, "L01", "cancelled"),
            (3, "L22", "confirmed"),
        ]:
            cur.execute(
                """INSERT INTO viewing_appointments
            (id,listing_id,starts_at,ends_at,travel_buffer_minutes,status)
            VALUES (%s,%s,'2027-01-01 01:00:00','2027-01-01 02:00:00',30,%s)""",
                (str(i), listing, status),
            )
        for i in range(32):
            cur.execute(
                """INSERT INTO workspace_documents
            (id,title,filename,doc_type,mime_type,char_count,chunk_count,workspace_id,created_at)
            VALUES (%s,%s,'私有文件名','note','text/plain',10,1,%s,'2026-01-01 00:00:00')""",
                (f"D{i:02}", f"文档{i}", "default" if i < 31 else "other"),
            )
        cur.execute("UPDATE listings SET source_kind='external' WHERE id='L21'")
        cur.execute(
            "INSERT INTO listing_external_sources (listing_id,metadata_json) VALUES ('L21',%s)",
            (json.dumps({"snapshot_fallback": True, "url": "私有地址"}),),
        )
        conn.commit()
    policy = RentalContextPolicy(
        db_settings=db, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    messages = policy.assemble_messages("default", [])
    assert messages == policy.assemble_messages("default", [])
    raw = _text(messages[1])
    facts = json.loads(raw.split("\n", 1)[1])
    assert facts["候选总数"] == 22 and facts["已确认看房预约数"] == 1
    rows = facts["候选索引"]
    assert [r["id"] for r in rows] == [
        "L21",
        "L01",
        "L00",
        *[f"L{i:02}" for i in range(20, 3, -1)],
    ]
    assert rows[0]["status"] == "snapshot_fallback_unverified"
    assert rows[1]["status"] == "demo_snapshot_unverified"
    assert rows[2] == dict(
        id="L00",
        title="标题0",
        source_kind="demo",
        source_name="样例",
        status="off_market",
        snapshot_date="2026-10-01",
    )
    assert [r["id"] for r in facts["文档索引"]] == [
        f"D{i:02}" for i in range(30, 0, -1)
    ]
    assert "私有" not in raw and "98765" not in raw


def test_memory_and_skill_overrides_are_scoped(db: DatabaseSettings):
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        for scope, category, content in [
            ("default", "decision", "近地铁"),
            ("default", "dealbreaker", "不要底楼"),
            ("other", "decision", "外区记忆"),
        ]:
            cur.execute(
                """INSERT INTO workspace_memories(id,workspace_id,category,content)
                VALUES (%s,%s,%s,%s)""",
                (content, scope, category, content),
            )
        for scope, key, enabled in [
            ("default", "contract_audit", 0),
            ("default", "自定义", 1),
            ("other", "外区技能", 1),
        ]:
            cur.execute(
                """INSERT INTO workspace_skills(workspace_id,skill_id,name,summary,instructions,enabled)
                VALUES (%s,%s,%s,'',%s,%s)""",
                (scope, key, key, "核对" * 700 + "全文结束", enabled),
            )
        conn.commit()
    raw = _text(RentalContextPolicy(db_settings=db).assemble_messages("default", [])[1])
    facts = json.loads(raw.split("\n", 1)[1])
    assert "近地铁" in str(facts["决策记忆"])
    assert facts["硬性雷区"] == ["不要底楼"]
    assert "核对" * 700 + "全文结束" in raw and "首租避坑核查" in raw
    assert all(
        s not in raw
        for s in ("外区", "合同霸王条款审查", "contract_audit", "通勤优先决策")
    )


def step(prompt: StoredMessageRecord, start: int) -> list[StoredMessageRecord]:
    ids = [str(start), str(start + 1)]
    return [
        replace(
            prompt,
            id=start,
            role="assistant",
            kind="assistant",
            content=[
                {"type": "tool_call", "id": key, "name": "read", "arguments": {}}
                for key in ids
            ],
        ),
        *[
            replace(
                prompt,
                id=start + n,
                role="tool_result",
                kind="tool_result",
                content=[
                    {
                        "type": "tool_result",
                        "tool_call_id": key,
                        "name": "read",
                        "content": key,
                        "extra": "secret",
                    }
                ],
            )
            for n, key in enumerate(reversed(ids), 1)
        ],
    ]


def test_projection_keeps_steps_after_input_and_reorders_results(db: DatabaseSettings):
    image = PreparedAttachment("secret", "image/png", 1, "secret", "[图片]", "YQ==")
    old, current = _prompt(1), _prompt(5)
    for record in (old, current):
        record.content.append(image.to_persisted_block())

    history = [
        old,
        *step(old, 2),
        current,
        *step(current, 6),
        replace(
            current, id=9, kind="revise", content=[{"type": "text", "text": "修改要求"}]
        ),
        *step(current, 10),
    ]
    policy = RentalContextPolicy(db_settings=db)
    parts = policy.assemble_parts(
        "default",
        history,
        current_message_id=5,
        ephemeral_attachments=[image],
        valid_summary="已归档",
    )
    result = parts.messages()
    assert [m.role for m in result] == [
        "system",
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert "已归档" in _text(result[1]) and "北京时间" in _text(result[6])
    assert [i for i, m in enumerate(result) if m.cache_breakpoint] == [
        0,
        len(result) - 1,
    ]
    assert result[2].content[-1] == TextBlock(text="[图片]")
    assert result[7].content[-1] == image.to_ephemeral_image_block()
    assert [
        m.content[0].model_dump()["tool_call_id"] for m in result if m.role == "tool"
    ] == ["2", "3", "6", "7", "10", "11"]
    assert "secret" not in str(result)
    assert policy.assemble_messages("default", history)[6].role == "user"


def test_reject_missing_workspace_and_legacy_database(db: DatabaseSettings):
    from app.db import LegacyDatabaseError

    policy = RentalContextPolicy(db_settings=db)
    with pytest.raises(workspaces.WorkspaceError):
        policy.assemble_messages("DEFAULT", [])
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("CREATE TABLE agent_sessions (id TEXT PRIMARY KEY)")
        conn.commit()
    with pytest.raises(LegacyDatabaseError):
        policy.assemble_messages("default", [])


def check_candidate_order(db: DatabaseSettings):
    policy = RentalContextPolicy(db_settings=db)

    def rows():
        return json.loads(
            _text(policy.assemble_messages("default", [])[1]).split("\n", 1)[1]
        )["候选索引"]

    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        for i in reversed(range(22)):
            cur.execute(
                """INSERT INTO listings
            (id,title,city,monthly_rent_cny,source_kind,source_name,snapshot_date,workspace_id)
            VALUES (%s,'测试','杭州',3500,'demo','样例',%s,'default')""",
                (f"T{i:02}", "2001-01-01" if i == 0 else "2026-01-01"),
            )
        conn.commit()
        assert [r["id"] for r in rows()] == [f"T{i:02}" for i in range(20)]
        assert rows()[0]["snapshot_date"] == "2001-01-01"
        cur.execute("UPDATE listings SET monthly_rent_cny=4000 WHERE id='T21'")
        conn.commit()
        assert rows()[0]["id"] == "T21"
        cur.execute("SELECT position_no FROM candidate_sequence")
        before = cur.fetchone()
        cur.execute("UPDATE listings SET title='撤销' WHERE id='T20'")
        conn.rollback()
        cur.execute("SELECT position_no FROM candidate_sequence")
        assert cur.fetchone() == before
        assert rows()[0]["id"] == "T21"
        cur.execute("DELETE FROM listings WHERE id='T21'")
        conn.commit()
        assert rows()[0]["id"] == "T00"
        for sql, expected in [
            ("INSERT INTO listing_external_sources VALUES ('T20','{}')", "T20"),
            (
                "INSERT INTO viewing_listing_availability VALUES ('T19','available','测试','2000-01-01 00:00:00')",
                "T19",
            ),
            (
                "UPDATE listing_external_sources SET metadata_json='{\"snapshot_fallback\":true}' WHERE listing_id='T20'",
                "T20",
            ),
            (
                "INSERT INTO listing_field_confirmations VALUES ('T18','address','123','2000-01-01 00:00:00')",
                "T18",
            ),
            ("DELETE FROM viewing_listing_availability WHERE listing_id='T19'", "T19"),
        ]:
            cur.execute(sql)
            conn.commit()
            assert rows()[0]["id"] == expected
        cur.execute("DELETE FROM listings WHERE id LIKE 'T%'")
        conn.commit()


def test_candidate_write_order(db: DatabaseSettings):
    check_candidate_order(db)


def test_upgrade_candidate_order(db: DatabaseSettings):
    config = V2DatabaseSettings(_env_file=None, sqlite_path=db.sqlite_path)
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT name FROM sqlite_schema WHERE type='trigger' AND name LIKE 'candidate_%'"
        )
        for trigger in cur.fetchall():
            cur.execute(f"DROP TRIGGER {trigger['name']}")
        cur.execute("DROP TABLE candidate_recency")
        cur.execute("DROP TABLE candidate_sequence")
        cur.execute("DELETE FROM schema_migrations WHERE version=3")
        for key in ("A", "B", "C"):
            cur.execute(
                """INSERT INTO listings
            (id,title,city,monthly_rent_cny,source_kind,source_name,snapshot_date)
            VALUES (%s,'旧房源','杭州',3500,'demo','样例','2026-01-01')""",
                (key,),
            )
        cur.execute("""INSERT INTO listing_field_confirmations VALUES
            ('A','address','123','2026-02-01 00:00:00')""")
        conn.commit()
    initialize_v2_database(config)

    def ids():
        dynamic = RentalContextPolicy(db_settings=db).assemble_messages("default", [])[
            1
        ]
        return [
            r["id"] for r in json.loads(_text(dynamic).split("\n", 1)[1])["候选索引"]
        ]

    assert ids() == ["A", "C", "B"]
    with (
        use_database_settings(db, reject_v1=True),
        connect() as conn,
        conn.cursor() as cur,
    ):
        cur.execute("UPDATE listings SET title='更新' WHERE id='B'")
        conn.commit()
    initialize_v2_database(config)
    assert ids() == ["B", "A", "C"]
