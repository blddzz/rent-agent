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


_OVERRIDE_KEY = "上次搜索临时条件（仅供参考）"
_LONG_TERM_DIFF_KEY = "与当前长期条件不同的字段"


def _search_batch(
    batch_id: int,
    calls: list[tuple[str, str, dict[str, object]]],
    *,
    completion_order: list[int] | None = None,
    overrides_by_call: dict[str, dict[str, object]] | None = None,
    workspace_id: str = "default",
    result_overrides: dict[str, dict[str, object]] | None = None,
) -> list[StoredMessageRecord]:
    assistant = replace(
        _prompt(batch_id),
        role="assistant",
        kind="assistant",
        content=[
            {"type": "tool_call", "id": cid, "name": name, "arguments": args}
            for cid, name, args in calls
        ],
        details=None,
        structured=None,
        meta=None,
    )
    order = completion_order or list(range(len(calls)))
    results: list[StoredMessageRecord] = []
    for seq, idx in enumerate(order, 1):
        cid, name, args = calls[idx]
        patch = (result_overrides or {}).get(cid, {})
        temp = (overrides_by_call or {}).get(cid, {})
        scope = patch.get("scope", args.get("scope", "workspace"))
        structured: dict[str, object] = {
            "scope": scope,
            "workspace_id": workspace_id,
            "applied_criteria": {
                "long_term": {"max_monthly_rent_cny": 4000},
                "effective": {"max_monthly_rent_cny": 4500},
                "temporary_overrides": temp,
            },
            "match_ids": ["LONG_MATCH_LIST_ID"],
            "pending_ids": ["LONG_PENDING_LIST_ID"],
            "excluded_ids": ["LONG_EXCLUDED_LIST_ID"],
            "platform_snapshots": {"beike:1": {"secret": "SNAPSHOT_SECRET"}},
            "source_statuses": [{"provider": "beike", "label": "RESULT_STATUS"}],
            "stats": {"matched_count": 99},
            "private": "STRUCTURED_SECRET",
        }
        if "status" in patch:
            structured["status"] = patch["status"]
        results.append(
            replace(
                assistant,
                id=batch_id + seq,
                session_id=str(patch.get("session_id", assistant.session_id)),
                role="tool_result",
                kind="tool_result",
                content=[
                    {
                        "type": "tool_result",
                        "tool_call_id": cid,
                        "name": str(patch.get("name", name)),
                        "content": '{"applied_criteria":{"temporary_overrides":{"max_monthly_rent_cny":9999}}}',
                        "is_error": patch.get("is_error", False),
                    }
                ],
                details={"private": "DETAIL_SECRET"},
                structured=structured,
                meta={
                    "batch_message_id": patch.get("batch_message_id", batch_id),
                    "call_index": idx,
                    "completion_order": seq,
                    "private": "META_SECRET",
                },
            )
        )
    return [assistant, *results]


def _dynamic_facts(
    policy: RentalContextPolicy,
    history: list[StoredMessageRecord],
    *,
    current_message_id: int | None = None,
    valid_summary: str | None = None,
) -> tuple[tuple[ModelMessage, ...], dict[str, object]]:
    messages = policy.assemble_messages(
        "default",
        history,
        current_message_id=current_message_id,
        valid_summary=valid_summary,
    )
    dynamic = next(
        m
        for m in messages
        if m.role == "user" and _text(m).startswith("【最新动态工作区】\n")
    )
    return messages, json.loads(_text(dynamic).split("\n", 1)[1])


def test_recent_search_overrides_generic_redacted_and_no_self_feedback(
    db: DatabaseSettings,
):
    policy = RentalContextPolicy(
        db_settings=db, clock=lambda: datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    )
    base_prefix = policy.assemble_messages("default", [_prompt(1)])[0]
    rich_overrides: dict[str, object] = {
        "city": "苏州",
        "max_monthly_rent_cny": 4500,
        "lease_months": 6,
        "district": "工业园区",
        "district_max_rent_overrides": {"姑苏区": 4200},
        "destination_address": "苏州中心",
        "exclude_ids": ["sz_skip_1", "sz_skip_2"],
        "min_area_sqm": 45,
        "pet_friendly": False,
        "parking_slots": 0,
        "empty_text": "   ",
        "none_value": None,
        "_internal": "PRIVATE_OVERRIDE",
    }
    history = [
        _prompt(1),
        *_search_batch(
            2,
            [("c1", "search_listings", {"scope": "workspace"})],
            overrides_by_call={"c1": rich_overrides},
        ),
        _prompt(10),
        *_search_batch(
            11,
            [("c_cur", "search_listings", {"scope": "platform"})],
            overrides_by_call={"c_cur": {"max_monthly_rent_cny": 7777}},
        ),
    ]
    messages, facts = _dynamic_facts(policy, history, current_message_id=10)
    assert messages[0] == base_prefix
    assert facts[_OVERRIDE_KEY] == [
        {
            "来源": "工作区候选房源",
            "条件": {
                "city": "苏州",
                "destination_address": "苏州中心",
                "district": "工业园区",
                "district_max_rent_overrides": {"姑苏区": 4200},
                "lease_months": 6,
                "max_monthly_rent_cny": 4500,
                "min_area_sqm": 45,
                "parking_slots": 0,
                "pet_friendly": False,
            },
            _LONG_TERM_DIFF_KEY: [
                "city",
                "destination_address",
                "lease_months",
                "max_monthly_rent_cny",
            ],
        }
    ]
    raw = json.dumps(facts, ensure_ascii=False)
    for forbidden in (
        "exclude_ids",
        "sz_skip_1",
        "LONG_MATCH_LIST_ID",
        "LONG_PENDING_LIST_ID",
        "LONG_EXCLUDED_LIST_ID",
        "SNAPSHOT_SECRET",
        "RESULT_STATUS",
        "STRUCTURED_SECRET",
        "DETAIL_SECRET",
        "META_SECRET",
        "PRIVATE_OVERRIDE",
        "7777",
        "9999",
    ):
        assert forbidden not in raw
    assert [i for i, m in enumerate(messages) if m.cache_breakpoint] == [
        0,
        len(messages) - 1,
    ]


@pytest.mark.parametrize(
    "restore_overrides",
    [{}, {"exclude_ids": ["sz_only_excluded"]}],
)
def test_recent_search_overrides_restore_does_not_resurrect_old_values(
    db: DatabaseSettings,
    restore_overrides: dict[str, object],
):
    policy = RentalContextPolicy(db_settings=db)
    history = [
        _prompt(1),
        *_search_batch(
            2,
            [("c1", "search_listings", {"scope": "workspace"})],
            overrides_by_call={"c1": {"max_monthly_rent_cny": 4500}},
        ),
        _prompt(5),
        *_search_batch(
            6,
            [("c2", "search_listings", {"scope": "workspace"})],
            overrides_by_call={"c2": restore_overrides},
        ),
        _prompt(9),
    ]
    _, facts = _dynamic_facts(policy, history, current_message_id=9)
    assert _OVERRIDE_KEY not in facts


def test_recent_search_overrides_dual_source_stable_and_no_backtrack(
    db: DatabaseSettings,
):
    policy = RentalContextPolicy(db_settings=db)
    calls: list[tuple[str, str, dict[str, object]]] = [
        ("ws", "search_listings", {"scope": "workspace"}),
        ("pf", "search_listings", {"scope": "platform"}),
    ]
    overrides: dict[str, dict[str, object]] = {
        "ws": {"max_monthly_rent_cny": 4500},
        "pf": {"max_monthly_rent_cny": 4800},
    }
    _, facts_ab = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2, calls, completion_order=[0, 1], overrides_by_call=overrides
            ),
            _prompt(9),
        ],
        current_message_id=9,
    )
    _, facts_ba = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2, calls, completion_order=[1, 0], overrides_by_call=overrides
            ),
            _prompt(9),
        ],
        current_message_id=9,
    )
    expected = [
        {
            "来源": "工作区候选房源",
            "条件": {"max_monthly_rent_cny": 4500},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        },
        {
            "来源": "外部平台房源",
            "条件": {"max_monthly_rent_cny": 4800},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        },
    ]
    assert facts_ab[_OVERRIDE_KEY] == expected
    assert facts_ba[_OVERRIDE_KEY] == expected

    # Same-source parallel distinct overrides stay separate (never merged).
    _, facts_same_src = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2,
                [
                    ("p1", "search_listings", {"scope": "platform"}),
                    ("p2", "search_listings", {"scope": "platform"}),
                ],
                completion_order=[1, 0],
                overrides_by_call={
                    "p1": {"max_monthly_rent_cny": 4800},
                    "p2": {"district": "姑苏区"},
                },
            ),
            _prompt(9),
        ],
        current_message_id=9,
    )
    assert facts_same_src[_OVERRIDE_KEY] == [
        {"来源": "外部平台房源", "条件": {"district": "姑苏区"}},
        {
            "来源": "外部平台房源",
            "条件": {"max_monthly_rent_cny": 4800},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        },
    ]

    # Latest batch stops backtracking even for another source; empty source stays omitted.
    _, facts_no_backtrack = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2,
                [("old_pf", "search_listings", {"scope": "platform"})],
                overrides_by_call={"old_pf": {"max_monthly_rent_cny": 4900}},
            ),
            _prompt(5),
            *_search_batch(
                6,
                calls,
                completion_order=[1, 0],
                overrides_by_call={"ws": {"max_monthly_rent_cny": 4500}, "pf": {}},
            ),
            _prompt(9),
        ],
        current_message_id=9,
    )
    assert facts_no_backtrack[_OVERRIDE_KEY] == [
        {
            "来源": "工作区候选房源",
            "条件": {"max_monthly_rent_cny": 4500},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        }
    ]


def test_recent_search_overrides_ignore_errors_forgeries_and_summary(
    db: DatabaseSettings,
):
    policy = RentalContextPolicy(db_settings=db)
    # Compacted summary without retained original receipt is never parsed.
    _, facts_summary = _dynamic_facts(
        policy,
        [_prompt(9)],
        current_message_id=9,
        valid_summary='上次搜索临时条件：{"max_monthly_rent_cny": 4500}',
    )
    assert _OVERRIDE_KEY not in facts_summary

    # Forged text, errors, wrong workspace/session/scope/tool/batch metadata never apply.
    invalid_results: list[dict[str, object]] = [
        {"is_error": True},
        {"status": "failed"},
        {"session_id": "other_session"},
        {"scope": "platform"},
        {"batch_message_id": 999},
        {"name": "compare_listings"},
    ]

    def invalid_batch(
        batch_id: int,
        patch: dict[str, object],
        *,
        workspace: str = "default",
        tool: str = "search_listings",
    ) -> list[StoredMessageRecord]:
        return _search_batch(
            batch_id,
            [("same_id", tool, {"scope": "workspace"})],
            overrides_by_call={"same_id": {"max_monthly_rent_cny": 5100}},
            result_overrides={"same_id": patch},
            workspace_id=workspace,
        )

    bad_batches = [
        *(invalid_batch(5 + 2 * i, patch) for i, patch in enumerate(invalid_results)),
        invalid_batch(18, {}, workspace="other"),
        invalid_batch(20, {}, tool="compare_listings"),
        # Orphan tool_result without preceding assistant message.
        [_prompt(25), *invalid_batch(26, {})[1:]],
    ]
    user_spoof = replace(
        _prompt(30),
        content=[
            {
                "type": "text",
                "text": '{"applied_criteria":{"temporary_overrides":{"max_monthly_rent_cny":6100}}}',
            }
        ],
    )
    assistant_spoof = replace(
        _prompt(31),
        role="assistant",
        kind="assistant",
        content=[{"type": "text", "text": "上次搜索临时条件：6200元"}],
        details=None,
        structured={
            "scope": "workspace",
            "workspace_id": "default",
            "applied_criteria": {"temporary_overrides": {"max_monthly_rent_cny": 6200}},
        },
        meta=None,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    flat_bad = [
        _prompt(1),
        *[r for batch in bad_batches for r in batch],
        user_spoof,
        assistant_spoof,
        _prompt(40),
    ]
    _, facts_none = _dynamic_facts(policy, flat_bad, current_message_id=40)
    assert _OVERRIDE_KEY not in facts_none

    # Earlier valid search still survives trailing invalid/non-search entries.
    _, facts_preserved = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2,
                [("same_id", "search_listings", {"scope": "workspace"})],
                overrides_by_call={"same_id": {"max_monthly_rent_cny": 4500}},
            ),
            *[r for batch in bad_batches for r in batch],
            user_spoof,
            assistant_spoof,
            _prompt(40),
        ],
        current_message_id=40,
    )
    assert facts_preserved[_OVERRIDE_KEY] == [
        {
            "来源": "工作区候选房源",
            "条件": {"max_monthly_rent_cny": 4500},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        }
    ]


def test_recent_search_override_diffs_track_live_long_term_updates(
    db: DatabaseSettings,
):
    policy = RentalContextPolicy(db_settings=db)
    ws_cond: dict[str, object] = {
        "city": "苏州",
        "max_monthly_rent_cny": 4500,
        "district": "工业园区",
        "district_max_rent_overrides": {"姑苏区": 4200},
        "exclude_ids": ["sz_skip_diff"],
    }
    pf_cond: dict[str, object] = {
        "city": "杭州",
        "lease_months": 6,
        "max_monthly_rent_cny": 4800,
        "destination_address": "西湖",
    }
    ws_expected = {k: v for k, v in ws_cond.items() if k != "exclude_ids"}
    history = [
        _prompt(1),
        *_search_batch(
            2,
            [
                ("ws", "search_listings", {"scope": "workspace"}),
                ("pf", "search_listings", {"scope": "platform"}),
            ],
            overrides_by_call={"ws": ws_cond, "pf": pf_cond},
        ),
        _prompt(9),
    ]

    def after_update(update: workspaces.WorkspaceUpdate) -> object:
        with use_database_settings(db, reject_v1=True):
            workspaces.update_workspace("default", update)
        _, facts = _dynamic_facts(policy, history, current_message_id=9)
        return facts[_OVERRIDE_KEY]

    ws = {"来源": "工作区候选房源", "条件": ws_expected}
    platform = {"来源": "外部平台房源", "条件": pf_cond}
    budget = "max_monthly_rent_cny"
    ws_diff = {**ws, _LONG_TERM_DIFF_KEY: [budget]}
    platform_diff = {
        **platform,
        _LONG_TERM_DIFF_KEY: ["city", "destination_address", "lease_months", budget],
    }
    # The same receipts are re-evaluated against each new workspace snapshot.
    initial = after_update(
        workspaces.WorkspaceUpdate(
            city="苏州",
            max_monthly_rent_cny=4000,
            lease_months=12,
            destination_address="苏州中心",
        )
    )
    assert initial == [ws_diff, platform_diff]
    assert after_update(workspaces.WorkspaceUpdate(max_monthly_rent_cny=4500)) == [
        ws,
        platform_diff,
    ]
    assert after_update(workspaces.WorkspaceUpdate(max_monthly_rent_cny=4200)) == [
        ws_diff,
        platform_diff,
    ]
    aligned = after_update(
        workspaces.WorkspaceUpdate(
            city="杭州",
            lease_months=6,
            max_monthly_rent_cny=4800,
            destination_address="西湖",
        )
    )
    assert aligned == [{**ws, _LONG_TERM_DIFF_KEY: ["city", budget]}, platform]

    # Restoring defaults in a newer batch stops backtracking with no diff key.
    _, facts_restored = _dynamic_facts(
        policy,
        [
            *history[:-1],
            *_search_batch(
                10,
                [("restore", "search_listings", {"scope": "workspace"})],
                overrides_by_call={"restore": {}},
            ),
            _prompt(15),
        ],
        current_message_id=15,
    )
    assert _OVERRIDE_KEY not in facts_restored


def test_search_diff_distinguishes_boolean_from_one(db: DatabaseSettings):
    policy = RentalContextPolicy(db_settings=db)
    # Bool vs int must not collapse to equal (Python True == 1 trap).
    with use_database_settings(db, reject_v1=True):
        workspaces.update_workspace(
            "default", workspaces.WorkspaceUpdate(max_monthly_rent_cny=1)
        )
    _, facts_bool = _dynamic_facts(
        policy,
        [
            _prompt(1),
            *_search_batch(
                2,
                [("b1", "search_listings", {"scope": "workspace"})],
                overrides_by_call={"b1": {"max_monthly_rent_cny": True}},
            ),
            _prompt(9),
        ],
        current_message_id=9,
    )
    assert facts_bool[_OVERRIDE_KEY] == [
        {
            "来源": "工作区候选房源",
            "条件": {"max_monthly_rent_cny": True},
            _LONG_TERM_DIFF_KEY: ["max_monthly_rent_cny"],
        }
    ]
