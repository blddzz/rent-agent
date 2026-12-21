import pytest

from evals import run_dialogues as runner


def replay(case, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_cases", lambda *_: [case])
    return runner.run_dialogues(mode="offline", suite="all", out=tmp_path)["cases"][0]


def test_keep_workspace_after_comparison_clarification_and_budget_reset(
    tmp_path, monkeypatch
):
    (case,) = runner.load_cases(case_ids=["core-05"])
    for turn in case.turns[-2:]:
        turn.plan = [
            [
                runner.ToolCall(
                    tool="search_listings",
                    arguments={"scope": "platform", "keyword": district},
                )
            ]
            for district in ("上城区", "拱墅区", "西湖区")
        ] + [runner.ScriptedReply(reply=None)]
    result = replay(case, tmp_path, monkeypatch)
    for turn in result["turns"][-2:]:
        assert [s["arguments"]["scope"] for s in turn["trace"]["steps"]] == [
            "workspace"
        ]
        assert all(check["passed"] for check in turn["checks"]), turn


@pytest.mark.parametrize(
    ("reply", "passed"),
    [
        ("通勤最短的是**武林路开间**，公交约 22 分钟到杭州东站。", True),
        ("武林路开间通勤最快，约22分钟。", True),
        ("通勤最短的是黄龙阁一居，武林路开间约22分钟。", False),
        ("武林路开间不是通勤最短的，约22分钟。", False),
        ("武林路开间耗时最短，约32分钟。", False),
        ("武林路开间耗时最短。黄龙阁一居约22分钟。", False),
    ],
)
def test_commute_claim(tmp_path, monkeypatch, reply, passed):
    (case,) = runner.load_cases(case_ids=["core-05"])
    case.turns = case.turns[:3]
    case.turns[-1].plan[-1] = runner.ScriptedReply(reply=reply)
    assert replay(case, tmp_path, monkeypatch)["passed"] is passed


@pytest.mark.parametrize(
    "text", ["按原预算找，改查平台房源。", "开始一次独立找房，查平台房源。"]
)
def test_explicit_platform_switch_after_workspace_search(tmp_path, monkeypatch, text):
    (case,) = runner.load_cases(case_ids=["core-05"])
    case.turns = case.turns[:2] + [
        runner.DialogueTurn(
            input=text,
            plan=[
                [
                    runner.ToolCall(
                        tool="search_listings", arguments={"scope": "platform"}
                    )
                ],
                runner.ScriptedReply(reply=None),
            ],
            expect=runner.Expected(exact_search_scopes=["platform"]),
        )
    ]
    assert replay(case, tmp_path, monkeypatch)["passed"]


@pytest.mark.parametrize(
    "tail", ["omitted", "duplicate", "negated", "unspecified", "rejected"]
)
def test_after_budget_decision(tmp_path, monkeypatch, tail):
    (case,) = runner.load_cases(case_ids=["mixed-08"])
    request = case.turns[1]
    plan = request.plan[0]
    assert isinstance(plan, list)
    search = plan.pop()
    if tail == "duplicate":
        plan.extend(
            [
                search,
                runner.ToolCall(
                    tool="search_listings",
                    arguments={"scope": "workspace", "max_monthly_rent_cny": 4000},
                ),
            ]
        )
    if tail in {"negated", "unspecified"}:
        request.input = request.input.split("，然后")[0] + (
            "，然后不要只搜索工作区房源。" if tail == "negated" else "。"
        )
    if tail == "rejected":
        case.turns[-1].approval_decision = "reject"
    if tail in {"negated", "unspecified", "rejected"}:
        case.turns[-1].expect = runner.Expected(
            exact_search_scopes=[],
            state={
                "task_status": "completed",
                "max_monthly_rent_cny": 4000 if tail == "rejected" else 4500,
            },
        )
    result = replay(case, tmp_path, monkeypatch)
    assert result["passed"], [
        c for t in result["turns"] for c in t["checks"] if not c["passed"]
    ]
    if tail in {"omitted", "duplicate"}:
        reply = result["turns"][-1]["reply"]
        assert "手录庭院" in reply.split("筛选房源")[-1]
        assert reply.count("武林路开间") == reply.count("黄龙阁一居") == 1
        assert reply.count("已更新工作区找房条件") == 1
        assert "已拒绝" in reply and "已跳过" in reply


@pytest.mark.parametrize(
    "wording",
    ["优先采光，看房与选房时把采光作为重要偏好", "采光优先", "只接受南向高层"],
)
def test_explicit_memory_preserved_through_approval(tmp_path, monkeypatch, wording):
    (case,) = runner.load_cases(case_ids=["mixed-08"])
    plan = case.turns[1].plan[0]
    assert isinstance(plan, list)
    plan[3].arguments["content"] = wording
    plan.pop()
    result = replay(case, tmp_path, monkeypatch)
    assert (
        result["turns"][3]["trace"]["result"]["pending_action"]["preview"]["内容"]
        == "优先采光"
    )
    assert result["passed"]


@pytest.mark.parametrize(
    ("content", "passed"),
    [
        ("采光优先", True),
        ("优先采光，看房与选房时把采光作为重要偏好", True),
        ("优先采光，只接受南向", False),
        ("不优先采光", False),
    ],
)
def test_preference_meaning_and_exact_approved_value(
    tmp_path, monkeypatch, content, passed
):
    (case,) = runner.load_cases(case_ids=["mixed-08"])
    request = case.turns[1]
    request.input = request.input.replace("记住这条记忆：", "请记住我")
    plan = request.plan[0]
    assert isinstance(plan, list)
    plan[3].arguments["content"] = content
    result = replay(case, tmp_path, monkeypatch)
    assert (
        result["turns"][3]["trace"]["result"]["pending_action"]["preview"]["内容"]
        == content
    )
    assert result["passed"] is passed


def model_journey(tmp_path, monkeypatch, delay):
    from test_agent_phase2 import config

    (case,) = runner.load_cases(case_ids=["journey-07"])
    planner = runner.ScriptedPlanner(case.turns[0].plan + case.turns[2].plan)

    def choose(self, messages, tools, **kwargs):
        calls = planner.choose(messages, tools)
        assert isinstance(calls, list)
        if calls[0].arguments.get("operation") == "reschedule":
            delay(kwargs.get("cancel_event"))
        return calls

    monkeypatch.setattr(runner, "AgentSettings", lambda **_: config())
    monkeypatch.setattr(runner.Model, "choose_many", choose)
    return runner.run_dialogues(
        mode="model", suite="all", out=tmp_path, case_ids=[case.id]
    )


def test_interrupted_revision_stops_before_other_window_and_drains_worker(
    tmp_path, monkeypatch
):
    from threading import Event

    done = Event()

    def delayed(cancel):
        cancel.wait(0.6)
        done.set()

    monkeypatch.setattr(runner, "MODEL_RESUME_SECONDS", 0.2, raising=False)
    report = model_journey(tmp_path, monkeypatch, delayed)
    assert done.is_set()
    assert not report["passed"]
    first, second, failed = report["cases"][0]["turns"]
    assert first["checks"] and second["checks"]
    assert failed["trace"]["result"]["code"] == "task_resume_timeout"
    assert "task_resume_timeout" in (tmp_path / "review_pack.md").read_text(
        encoding="utf8"
    )


def test_delayed_revision_uses_new_card_and_current_appointment(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OFFLINE_RESUME_SECONDS", 0.01)
    report = model_journey(tmp_path, monkeypatch, lambda cancel: cancel.wait(0.25))
    assert report["passed"]
    turns = report["cases"][0]["turns"]
    old, fresh = (turn["trace"]["result"]["pending_action"] for turn in turns[2:4])
    assert old["id"] != fresh["id"]
    assert "08:00" in fresh["preview"]["原时段"]
    assert fresh["preview"]["新时段"] == old["preview"]["新时段"]
    for turn in turns[2:]:
        preview = turn["trace"]["result"]["pending_action"]["preview"]
        assert preview["新时段"].startswith("2035-06-10（周日）")
        start, end = preview["新时段"].split("）")[1].split("–")
        assert "13:00" <= start < end <= "18:00"
    assert turns[4]["approval_from_turn"] == 4
    assert (
        turns[4]["trace"]["result"]["pending_action"]["preview"]["房源"] == "黄龙阁一居"
    )
    assert (
        turns[5]["trace"]["result"]["pending_action"]["preview"]["房源"] == "城北公寓"
    )


def test_worker_failure_preserves_evidence_without_database_details(
    tmp_path, monkeypatch
):
    from sqlite3 import OperationalError

    def fail(cancel):
        raise OperationalError("database is locked /private/user.db")

    report = model_journey(tmp_path, monkeypatch, fail)
    assert not report["passed"]
    evidence = (tmp_path / "review_pack.json").read_text(encoding="utf8")
    assert "OperationalError" in evidence and "/private/" not in evidence
    assert len(report["cases"][0]["turns"]) == 3


def test_cleanup_error_keeps_timeout_and_prior_turns(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from tempfile import TemporaryDirectory

    @contextmanager
    def locked_directory(**kwargs):
        with TemporaryDirectory(**kwargs) as path:
            yield path
        raise PermissionError(13, "test path", "private.db")

    monkeypatch.setattr(runner, "TemporaryDirectory", locked_directory)
    monkeypatch.setattr(runner, "MODEL_RESUME_SECONDS", 0.25)
    report = model_journey(tmp_path, monkeypatch, lambda cancel: cancel.wait(0.7))
    assert not report["passed"]
    first, second, failed = report["cases"][0]["turns"]
    assert first["reply"] and second["reply"]
    assert failed["trace"]["result"]["code"] == "task_resume_timeout"
    evidence = (tmp_path / "review_pack.md").read_text(encoding="utf8")
    assert "PermissionError" in evidence and "private.db" not in evidence


def test_continuation_cannot_pass_old_list_off_as_new_search(tmp_path, monkeypatch):
    (case,) = runner.load_cases(case_ids=["core-05"])
    for turn in case.turns[-2:]:
        turn.plan = [runner.ScriptedReply(reply="平台已经查完了，仍是上一批。")]
    result = replay(case, tmp_path, monkeypatch)
    assert result["passed"]
    for turn in result["turns"][-2:]:
        assert "平台已经查完" not in turn["reply"]
        assert "武林路开间" in turn["reply"]


@pytest.mark.parametrize("mode", ["no_plan", "no_slot", "partial"])
def test_all_viewings_follow_requested_window(tmp_path, monkeypatch, mode):
    (case,) = runner.load_cases(case_ids=["journey-07"])
    revision = case.turns[2]
    revision.input = "全部改到 2036-04-18 上午。"
    calls = revision.plan[0]
    assert isinstance(calls, list)
    if mode == "no_plan":
        revision.plan = [runner.ScriptedReply(reply="请补充具体时间。")]
    elif mode == "no_slot":
        calls[0].arguments.pop("slot")
    else:
        del calls[1:]
    result = replay(case, tmp_path, monkeypatch)
    assert result["passed"], [
        c for t in result["turns"] for c in t["checks"] if not c["passed"]
    ]
    for turn in result["turns"][2:]:
        preview = turn["trace"]["result"]["pending_action"]["preview"]
        assert preview["新时段"].startswith("2036-04-18")
        assert 9 <= int(preview["新时段"].split("）")[1][:2]) < 12


def test_equivalent_searches_run_once_before_parallel_dispatch(tmp_path, monkeypatch):
    (case,) = runner.load_cases(case_ids=["core-05"])
    case.turns = case.turns[:2]
    for turn in case.turns:
        batch = turn.plan[0]
        assert isinstance(batch, list)
        batch.append(
            runner.ToolCall(
                tool="search_listings",
                arguments={
                    "scope": "workspace",
                    "city": "杭州",
                    "max_monthly_rent_cny": 4500,
                    "lease_months": 12,
                },
            )
        )
    result = replay(case, tmp_path, monkeypatch)
    first, second = result["turns"]
    assert len(second["trace"]["steps"]) == 1
    assert second["trace"]["steps"][0].get("parallel_group") is None
    assert len(first["trace"]["steps"]) == 2
    assert result["passed"]


def test_distinct_providers_and_filters_stay_parallel(tmp_path, monkeypatch):
    (case,) = runner.load_cases(case_ids=["core-05"])
    case.turns = case.turns[:1]
    turn = case.turns[0]
    turn.input = "分别查平台房源。"
    turn.expect = runner.Expected(exact_search_scopes=["platform"] * 3)
    turn.plan[0] = [
        runner.ToolCall(
            tool="search_listings",
            arguments={
                "scope": "platform",
                "providers": [provider],
                "keyword": district,
            },
        )
        for provider, district in [
            ("anjuke", "滨江"),
            ("beike", "滨江"),
            ("anjuke", "西湖"),
        ]
    ]
    result = replay(case, tmp_path, monkeypatch)
    assert result["passed"]
    assert [
        step["parallel_group"] for step in result["turns"][0]["trace"]["steps"]
    ] == [1, 1, 1]


@pytest.mark.parametrize(
    ("claim", "table", "passed"),
    [
        (
            "",
            "|房源|通勤|\n|---|---|\n|武林路开间|22分钟（最短）|\n|黄龙阁一居|36分钟|",
            True,
        ),
        (
            "武林路开间通勤最快。",
            "|对比项|武林路开间|黄龙阁一居|\n|---|---|---|\n|通勤|22分钟|36分钟（最快）|",
            False,
        ),
        (
            "通勤最短的是黄龙阁一居。",
            "|房源|通勤|\n|---|---|\n|武林路开间|22分钟（最短）|",
            False,
        ),
        (
            "三套里通勤最短的是**武林路开间**。",
            "|对比项|武林路开间|黄龙阁一居|安静庭院|\n|---|---|---|---|\n|通勤（公交）|**22 分钟**|36 分钟|未知|\n武林路开间比黄龙阁一居少约14分钟。",
            True,
        ),
        (
            "武林路开间通勤最快。",
            "|房源|租金|公交耗时|\n|---|---|---|\n|黄龙阁一居|3400|36分钟|\n|武林路开间|2800|22分钟|",
            True,
        ),
        (
            "通勤最短的是武林路开间。",
            "|对比项|黄龙阁一居|武林路开间|\n|---|---|---|\n|公交|22分钟|36分钟|",
            False,
        ),
        (
            "通勤最短的是武林路开间。",
            "|房源|通勤|\n|---|---|\n|武林路开间|32分钟|",
            False,
        ),
        (
            "通勤最短的是黄龙阁一居。",
            "|房源|通勤|\n|---|---|\n|武林路开间|22分钟|",
            False,
        ),
        (
            "通勤最短的是武林路开间。",
            "|房源|步行|公交|\n|---|---|---|\n|武林路开间|22分钟|未知|",
            False,
        ),
    ],
)
def test_commute_table(tmp_path, monkeypatch, claim, table, passed):
    test_commute_claim(tmp_path, monkeypatch, claim + "\n" + table, passed)
