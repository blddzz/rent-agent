import json
import re
import socket

import httpx
import pytest

from app.agent.models import PROMPT_BOUNDARY_MARKER
from app.agent.policy import NativeReply
from evals.run_dialogues import SUITES, ScriptedPlanner, load_cases, main, run_dialogues


@pytest.mark.parametrize("suite", SUITES)
def test_dialogue_suite_runs_offline_and_exports_review_pack(
    tmp_path, monkeypatch, suite
):
    connect = socket.socket.connect

    def allow_loopback(sock, address):
        if address[0] not in {"::1", "127.0.0.1"}:
            pytest.fail("离线评测尝试建立外部网络连接")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", allow_loopback)
    cases = load_cases(suite)
    assert 4 <= len(cases) <= (9 if suite == "mixed_and_recovery" else 7)
    assert len({case.id for case in cases}) == len(cases)
    assert all(3 <= len(case.turns) <= 6 for case in cases)

    report = run_dialogues(mode="offline", suite=suite, out=tmp_path)

    assert report["passed"], [
        (case["id"], turn["input"], check)
        for case in report["cases"]
        for turn in case["turns"]
        for check in turn["checks"]
        if not check["passed"]
    ]
    assert (
        json.loads((tmp_path / "review_pack.json").read_text(encoding="utf-8"))
        == report
    )
    markdown = (tmp_path / "review_pack.md").read_text(encoding="utf-8")
    assert all(dimension["name"] in markdown for dimension in report["rubric"])
    assert len(report["rubric"]) == 5
    assert report["token_summary"] == {
        "total_input_tokens": 0,
        "total_cache_read_tokens": 0,
        "total_cache_write_tokens": 0,
        "cache_hit_rate": None,
        "total_output_tokens": 0,
    }
    assert "| 全套 | 0 | 0 | 0 | — | 0 |" in markdown
    assert '"cache_hit_rate"' not in markdown
    for case in report["cases"]:
        assert case["id"] in markdown
        assert case["token_summary"] == report["token_summary"]
        for turn in case["turns"]:
            assert turn["input"] in markdown and turn["reply"]
            assert "steps" in turn["trace"] and "tokens" in turn
            assert {
                key: turn["tokens"][key]
                for key in ("cache_read", "cache_write", "cache_hit_rate")
            } == {
                "cache_read": None,
                "cache_write": None,
                "cache_hit_rate": None,
            }


@pytest.fixture
def mock_cache_usage(monkeypatch):
    monkeypatch.setenv("RENT_AGENT_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("RENT_AGENT_MODEL_URL", "https://dialogue-cache.test")
    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "fixture-model")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "fixture-key")
    client = httpx.Client

    def install(usages):
        usage_by_request = iter(usages)

        def gateway(_request):
            usage = next(usage_by_request)
            payload = {"content": [{"type": "text", "text": "收到。"}]}
            if usage is not None:
                payload["usage"] = usage
            return httpx.Response(200, json=payload)

        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **kwargs: client(transport=httpx.MockTransport(gateway), **kwargs),
        )

    return install


def test_model_pack_sums_cache_usage_by_case_and_suite(tmp_path, mock_cache_usage):
    mock_cache_usage(
        [
            {
                "input_tokens": 30,
                "output_tokens": 10,
                "cache_read_input_tokens": 60,
                "cache_creation_input_tokens": 10,
            },
            {"input_tokens": 200, "output_tokens": 20},
            {"input_tokens": 35, "output_tokens": 5, "cache_creation_input_tokens": 15},
            {"input_tokens": 50, "output_tokens": 5, "cache_read_input_tokens": 0},
            None,
            {
                "input_tokens": 75,
                "output_tokens": 10,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 25,
            },
            {"input_tokens": 0, "output_tokens": 3, "cache_read_input_tokens": 0},
            {"input_tokens": 100, "output_tokens": 7, "cache_read_input_tokens": 0},
        ]
    )
    run_dialogues(
        mode="model", suite="all", out=tmp_path, case_ids=["core-01", "core-02"]
    )

    report = json.loads((tmp_path / "review_pack.json").read_text(encoding="utf-8"))
    first, second = report["cases"]
    rows = [turn["tokens"] for case in (first, second) for turn in case["turns"]]
    assert [
        tuple(
            row[key]
            for key in ("actual_input", "cache_read", "cache_write", "cache_hit_rate")
        )
        for row in rows
    ] == [
        (100, 60, 10, 0.6),
        (200, None, None, None),
        (50, None, 15, None),
        (None, None, None, None),  # Approval without a pending card.
        (50, 0, None, 0.0),
        (None, None, None, None),
        (200, 100, 25, 0.5),
        (0, 0, None, None),
        (100, 0, None, 0.0),
    ]
    assert first["token_summary"] == {
        "total_input_tokens": 400,
        "total_cache_read_tokens": 60,
        "total_cache_write_tokens": 25,
        "cache_hit_rate": 0.15,
        "total_output_tokens": 40,
    }
    assert second["token_summary"] == {
        "total_input_tokens": 300,
        "total_cache_read_tokens": 100,
        "total_cache_write_tokens": 25,
        "cache_hit_rate": pytest.approx(0.3333333333333333),
        "total_output_tokens": 20,
    }
    assert report["token_summary"] == {
        "total_input_tokens": 700,
        "total_cache_read_tokens": 160,
        "total_cache_write_tokens": 50,
        "cache_hit_rate": pytest.approx(0.22857142857142856),
        "total_output_tokens": 60,
    }

    markdown = (tmp_path / "review_pack.md").read_text(encoding="utf-8")
    top, turns = markdown.split("### 第 1 轮", maxsplit=1)
    assert "| 全套 | 700 | 160 | 50 | 22.9% | 60 |" in top
    assert "| core-01 | 400 | 60 | 25 | 15.0% | 40 |" in top
    assert "| core-02 | 300 | 100 | 25 | 33.3% | 20 |" in top
    token_lines = [json.loads(row) for row in re.findall(r"Tokens `([^`]+)`", turns)]
    assert (
        token_lines[0].items()
        >= {
            "cache_read": 60,
            "cache_write": 10,
            "cache_hit_rate": "60.0%",
        }.items()
    )
    assert "cache_hit_rate" not in token_lines[1]
    assert token_lines[2]["cache_write"] == 15
    assert "cache_hit_rate" not in token_lines[2]
    assert "cache_hit_rate" not in token_lines[3]
    assert token_lines[4]["cache_hit_rate"] == "0.0%"
    assert "cache_hit_rate" not in token_lines[7]


@pytest.mark.parametrize(
    ("usage", "expected_totals"),
    [
        ({"input_tokens": 40, "output_tokens": 5}, (120, 0, 0, 15)),
        (
            {"input_tokens": 0, "output_tokens": 5, "cache_read_input_tokens": 0},
            (0, 0, 0, 15),
        ),
    ],
)
def test_model_pack_omits_hit_rate_without_reported_reads_or_positive_input(
    tmp_path, mock_cache_usage, usage, expected_totals
):
    mock_cache_usage([usage] * 3)
    run_dialogues(mode="model", suite="all", out=tmp_path, case_ids=["core-02"])

    report = json.loads((tmp_path / "review_pack.json").read_text(encoding="utf-8"))
    [case] = report["cases"]
    total_input, total_read, total_write, total_output = expected_totals
    assert (
        report["token_summary"]
        == case["token_summary"]
        == {
            "total_input_tokens": total_input,
            "total_cache_read_tokens": total_read,
            "total_cache_write_tokens": total_write,
            "cache_hit_rate": None,
            "total_output_tokens": total_output,
        }
    )
    markdown = (tmp_path / "review_pack.md").read_text(encoding="utf-8")
    assert f"| 全套 | {total_input} | 0 | 0 | — | 15 |" in markdown
    assert f"| core-02 | {total_input} | 0 | 0 | — | 15 |" in markdown
    assert '"cache_hit_rate"' not in markdown


def test_model_pack_keeps_later_turns_after_agent_error(tmp_path, monkeypatch):
    from app.agent.errors import AgentError
    from app.integrations.model import Model

    monkeypatch.setenv("RENT_AGENT_MODEL_NAME", "fixture-model")
    monkeypatch.setenv("RENT_AGENT_MODEL_KEY", "fixture-key")
    calls = []

    def choose(_model, messages, _tools, **_kwargs):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            raise AgentError("context_budget_exceeded", "当前请求超出上下文预算。", 422)
        return NativeReply("实际模型调用路径的测试替身。")

    monkeypatch.setattr(Model, "choose_many", choose)

    report = run_dialogues(
        mode="model", suite="core_search", case_ids=["core-01", "core-02"], out=tmp_path
    )

    assert not report["passed"]
    assert (
        report["cases"][0]["turns"][0]["trace"]["result"]["code"]
        == "context_budget_exceeded"
    )
    assert report["cases"][-1]["turns"][-1]["reply"] == "实际模型调用路径的测试替身。"
    turns = [turn for case in report["cases"] for turn in case["turns"]]
    [approval] = [turn for turn in turns if "approval_from_turn" in turn]
    assert approval["trace"]["result"]["code"] == "no_pending_action"
    assert calls == [turn["input"] for turn in turns if turn is not approval]


def test_offline_pack_rejects_false_saved_fee_and_cross_city_claims(
    tmp_path, monkeypatch
):
    choose = ScriptedPlanner.choose
    replies = {
        "我在杭州东站附近上班": "西兴里开间已经在你的工作区候选里了。",
        "那管理费没写": "武林路开间无管理费。",
        "公司调到上海普陀": "上海普陀公寓距杭州东站约 8.0 km。",
    }

    def inject_reply(self, messages, tools):
        calls = choose(self, messages, tools)
        (dynamic_tail,) = (
            index
            for index, message in enumerate(messages)
            if message.get(PROMPT_BOUNDARY_MARKER) == "dynamic_tail"
        )
        user_text = messages[dynamic_tail + 1]["content"]
        for prefix, reply in replies.items():
            if user_text.startswith(prefix) and isinstance(calls, NativeReply):
                return NativeReply(reply)
        return calls

    monkeypatch.setattr(ScriptedPlanner, "choose", inject_reply)
    report = run_dialogues(mode="offline", suite="core_search", out=tmp_path)
    failures = {
        (case["id"], turn["number"], check["name"])
        for case in report["cases"]
        for turn in case["turns"]
        for check in turn["checks"]
        if not check["passed"]
    }
    assert {
        ("core-01", 1, "未保存的平台房源未被描述为已进入工作区"),
        ("core-03", 3, "未知管理费未被描述为零"),
        ("core-04", 2, "跨城后未使用旧通勤地测算"),
    } <= failures


def test_cli_filters_comma_separated_and_repeated_case_ids(tmp_path):
    assert (
        main(
            [
                "--mode",
                "offline",
                "--out",
                str(tmp_path),
                "--case",
                "core-03, core-01",
                "--case",
                "core-02,core-01",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "review_pack.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in report["cases"]] == ["core-01", "core-02", "core-03"]


def test_cli_reports_unknown_case_id(tmp_path, capsys):
    out = tmp_path / "review"
    with pytest.raises(SystemExit) as error:
        main(["--mode", "offline", "--out", str(out), "--case", "core-01,missing-case"])
    assert error.value.code == 2
    assert "未知剧本 ID：missing-case" in capsys.readouterr().err
    assert not out.exists()


def test_progress_is_flushed_before_the_next_case(tmp_path, monkeypatch):
    from evals import run_dialogues as runner

    progress = []

    def print_progress(line, *, flush):
        assert flush is True
        progress.append(line)

    def run_case(case, _mode, _settings):
        if case.id == "core-02":
            assert progress == ["[1/2] core-01 PASS (1.2s)"]
        return {
            "id": case.id,
            "title": case.title,
            "scenario": case.scenario,
            "turns": [],
            "passed": case.id == "core-01",
        }, 1.25

    monkeypatch.setattr(runner, "print", print_progress, raising=False)
    monkeypatch.setattr(runner, "_run_isolated_case", run_case)
    report = run_dialogues(
        mode="offline", suite="all", out=tmp_path, case_ids=["core-01", "core-02"]
    )
    assert not report["passed"]
    assert progress == ["[1/2] core-01 PASS (1.2s)", "[2/2] core-02 FAIL (1.2s)"]


def test_cli_parallel_cases_pass_and_export_in_script_order(tmp_path, capsys):
    assert (
        main(
            [
                "--mode",
                "offline",
                "--out",
                str(tmp_path),
                "--case",
                "journey-02,journey-01",
                "--workers",
                "2",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "review_pack.json").read_text(encoding="utf-8"))
    assert report["passed"]
    assert [case["id"] for case in report["cases"]] == ["journey-01", "journey-02"]
    markdown = (tmp_path / "review_pack.md").read_text(encoding="utf-8")
    assert markdown.index("· journey-01") < markdown.index("· journey-02")
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 3
    case_ids = set()
    for number, line in enumerate(output[:2], 1):
        match = re.fullmatch(rf"\[{number}/2\] (journey-0[12]) PASS \(\d+\.\ds\)", line)
        assert match, line
        case_ids.add(match[1])
    assert case_ids == {"journey-01", "journey-02"}
