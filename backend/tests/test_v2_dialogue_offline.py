"""Exercise the independent V2 evaluator through its real HTTP boundary."""

import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from evals.v2_dialogue_judge import assert_case
from evals.v2_dialogue_offline import _assert_case, main, offline_only, run_case


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2-offline")
    return {case: run_case(case, root) for case in ("core-05", "mixed-08")}


def test_cases_pass(reports):
    assert all(report["passed"] for report in reports.values())


def test_core_05_contract_locked(reports):
    report = reports["core-05"]
    turns = report["turns"]
    assert report["model_calls"] == 11
    assert report["simulated_tokens"] == 528
    assert report["platform_queries"] == 1
    assert len(turns) == 6
    # Turns 1-5 use temporary 4500 budget without mutating workspace long-term defaults.
    for turn in turns:
        assert turn["db"]["budget"] == 4000
        assert turn["db"]["workspace"]["preferences_text"] == ""
    turn0_traces = turns[0]["new_traces"]
    turn0_by_scope = {trace["scope"]: trace for trace in turn0_traces}
    assert len(turn0_traces) == 2
    assert set(turn0_by_scope) == {"workspace", "platform"}
    assert all(trace["tool"] == "search_listings" for trace in turn0_traces)
    assert sorted(turn0_by_scope["workspace"]["matches"]) == [
        "安静庭院",
        "武林路开间",
        "黄龙阁一居",
    ]
    assert turn0_by_scope["workspace"]["pending"] == ["城北公寓"]
    assert sorted(turn0_by_scope["platform"]["matches"]) == [
        "安静平台一居",
        "江南长租公寓",
        "滨江春晓一居",
        "西兴里开间",
    ]
    assert turn0_by_scope["platform"]["pending"] == ["钱江苑一居"]
    assert turns[3]["new_traces"] == []
    assert "沿用" in turns[3]["reply"] and "原预算" in turns[3]["reply"]
    # Turn 6 restores the 4000 long-term budget, excluding 安静庭院 (4300).
    assert len(turns[5]["new_traces"]) == 1
    assert turns[5]["new_traces"][0]["scope"] == "workspace"
    assert sorted(turns[5]["new_traces"][0]["matches"]) == [
        "武林路开间",
        "黄龙阁一居",
    ]
    assert turns[5]["new_traces"][0]["pending"] == ["城北公寓"]


@pytest.mark.parametrize(
    "order",
    [
        ("workspace", "platform"),
        ("platform", "workspace"),
    ],
)
def test_core_05_parallel_search_allows_both_completion_orders(reports, order):
    reordered = json.loads(json.dumps(reports["core-05"]))
    by_scope = {trace["scope"]: trace for trace in reordered["turns"][0]["new_traces"]}
    reordered["turns"][0]["new_traces"] = [by_scope[scope] for scope in order]
    assert_case("core-05", reordered["turns"])
    test_core_05_contract_locked({"core-05": reordered})


@pytest.mark.parametrize(
    "scopes",
    [
        ("workspace",),
        ("platform",),
        ("workspace", "workspace"),
        ("platform", "platform"),
        ("workspace", "workspace", "platform"),
        ("platform", "workspace", "platform"),
    ],
)
def test_core_05_parallel_search_rejects_missing_or_duplicate_sources(reports, scopes):
    corrupted = json.loads(json.dumps(reports["core-05"]))
    by_scope = {trace["scope"]: trace for trace in corrupted["turns"][0]["new_traces"]}
    corrupted["turns"][0]["new_traces"] = [
        json.loads(json.dumps(by_scope[scope])) for scope in scopes
    ]
    with pytest.raises(AssertionError):
        assert_case("core-05", corrupted["turns"])
    with pytest.raises(AssertionError):
        test_core_05_contract_locked({"core-05": corrupted})


def test_mixed_08_contract_locked(reports):
    report = reports["mixed-08"]
    turns = report["turns"]
    assert report["model_calls"] == 8
    assert report["simulated_tokens"] == 384
    assert report["platform_queries"] == 1
    assert len(turns) == 6
    final = turns[-1]
    assert len(final["db"]["listings"]) == 7
    assert final["db"]["appointments"] == 0
    assert final["db"]["memories"] == ["优先采光"]
    assert final["db"]["budget"] == 4500
    assert not any(a["tool"] == "manage_viewing" for t in turns for a in t["approvals"])
    final_search = final["new_traces"][-1]
    assert final_search["scope"] == "workspace"
    assert sorted(final_search["matches"]) == [
        "手录庭院",
        "武林路开间",
        "黄龙阁一居",
    ]
    assert final_search["pending"] == ["城北公寓"]


def test_cli_outputs_contract_and_evidence(tmp_path, monkeypatch, capsys):
    out = tmp_path / "cli-out"
    monkeypatch.setattr(
        "sys.argv", ["v2_dialogue_offline", "--mode", "offline", "--out", str(out)]
    )
    main()
    stdout = capsys.readouterr().out.strip().splitlines()
    assert stdout == [
        "core-05: PASS, model calls=11, simulated tokens=528",
        "mixed-08: PASS, model calls=8, simulated tokens=384",
    ]
    evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    assert [item["case"] for item in evidence] == ["core-05", "mixed-08"]
    assert all(item["passed"] for item in evidence)


@pytest.mark.parametrize(
    "corruption",
    ["wrong_candidate", "missing_pending", "wrong_approval", "wrong_reply"],
)
def test_mixed_corruption_is_rejected(reports, corruption):
    turns = json.loads(json.dumps(reports["mixed-08"]["turns"]))
    if corruption == "wrong_candidate":
        turns[-1]["new_traces"][-1]["matches"].append("安静庭院")
    elif corruption == "missing_pending":
        turns[-1]["new_traces"][-1]["pending"] = []
    elif corruption == "wrong_approval":
        turns[2]["approvals"][0]["status"] = "approved"
    else:
        turns[-1]["reply"] = "已保存全部房源。"
    with pytest.raises(AssertionError):
        _assert_case("mixed-08", turns)


def test_optimized_python_still_checks_evidence(reports, tmp_path):
    turns = json.loads(json.dumps(reports["mixed-08"]["turns"]))
    turns[-1]["reply"] = "错误回复"
    evidence = tmp_path / "turns.json"
    evidence.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
    script = (
        "import json,sys; from evals.v2_dialogue_offline import _assert_case; "
        "t=json.load(open(sys.argv[1],encoding='utf-8')); "
        "\ntry: _assert_case('mixed-08',t)"
        "\nexcept AssertionError: sys.exit(0)"
        "\nraise SystemExit('optimized evaluator accepted invalid evidence')"
    )
    subprocess.run([sys.executable, "-O", "-c", script, str(evidence)], check=True)


def test_unauthorized_case_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        run_case("journey-01", tmp_path)


@pytest.mark.parametrize("args", [["--mode", "model"], ["--case", "journey-01"]])
def test_cli_rejects_unauthorized_mode_and_case(args, monkeypatch):
    monkeypatch.setattr("sys.argv", ["v2_dialogue_offline", "--out", ".", *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "corruption",
    [
        "seven_matches_false_positive",
        "missing_imported_match",
        "desynced_match_facts",
        "missing_pending_facts",
        "unexpected_viewing_after_reject",
        "rejected_listing_persisted",
        "wrong_receipt_import",
        "wrong_receipt_memory",
        "wrong_receipt_budget",
        "false_reply_omits_pending",
        "false_reply_pending_under_qualified",
        "false_reply_claims_excluded",
        "false_reply_claims_saved_rejected",
    ],
)
def test_mixed_extra_corruptions_rejected(reports, corruption):
    turns = json.loads(json.dumps(reports["mixed-08"]["turns"]))
    final_search = turns[-1]["new_traces"][-1]
    if corruption == "seven_matches_false_positive":
        extra_titles = ["城北公寓", "超预算候选", "长租期候选", "异城候选"]
        final_search["matches"].extend(extra_titles)
        for title in extra_titles:
            final_search["match_facts"].append(
                {
                    **final_search["match_facts"][0],
                    "id": f"extra-{title}",
                    "title": title,
                }
            )
    elif corruption == "missing_imported_match":
        final_search["matches"] = [
            title for title in final_search["matches"] if title != "手录庭院"
        ]
        final_search["match_facts"] = [
            item for item in final_search["match_facts"] if item["title"] != "手录庭院"
        ]
    elif corruption == "desynced_match_facts":
        final_search["match_facts"].append(dict(final_search["match_facts"][0]))
    elif corruption == "missing_pending_facts":
        final_search["pending_facts"] = []
    elif corruption == "unexpected_viewing_after_reject":
        turns[-1]["approvals"].append(
            {
                "tool": "manage_viewing",
                "status": "completed",
                "id": "fake-viewing",
                "arguments": {},
                "result": {"status": "completed"},
            }
        )
    elif corruption == "rejected_listing_persisted":
        turns[-1]["db"]["listings"].append("西兴里开间")
    elif corruption == "wrong_receipt_import":
        turns[3]["approvals"][1]["result"]["listing_id"] = "wrong-listing-id"
    elif corruption == "wrong_receipt_memory":
        turns[4]["approvals"][2]["result"]["after"]["content"] = "错误记忆"
        turns[4]["db"]["memories"] = ["错误记忆"]
    elif corruption == "wrong_receipt_budget":
        turns[5]["approvals"][3]["result"]["after"]["max_monthly_rent_cny"] = 4200
    elif corruption == "false_reply_omits_pending":
        turns[-1]["reply"] = (
            "已跳过西兴里开间的约看，已补录到候选，已记录决策记忆，"
            "已更新工作区找房条件。本次匹配手录庭院、武林路开间、黄龙阁一居。"
        )
    elif corruption == "false_reply_pending_under_qualified":
        turns[-1]["reply"] = (
            "已跳过西兴里开间的约看，已补录到候选，已记录决策记忆，"
            "已更新工作区找房条件。合格：手录庭院、武林路开间、黄龙阁一居、城北公寓；"
            "待补全：无。"
        )
    elif corruption == "false_reply_claims_excluded":
        turns[-1]["reply"] += " 另含超预算候选。"
    else:
        turns[-1]["reply"] = turns[-1]["reply"].replace(
            "已跳过西兴里开间的约看", "已跳过西兴里开间的约看并已保存西兴里开间"
        )
    with pytest.raises(AssertionError):
        assert_case("mixed-08", turns)


@pytest.mark.parametrize(
    "corruption",
    [
        "permanent_budget_overwritten",
        "permanent_preference_overwritten",
        "missing_soft_preference_disclaimer",
        "wrong_clarification_calls_tool",
        "wrong_clarification_reply",
        "wrong_shortest_commute_reply",
        "reverted_budget_includes_overbudget_reply",
        "reverted_budget_includes_overbudget_match",
    ],
)
def test_core_05_corruptions_rejected(reports, corruption):
    turns = json.loads(json.dumps(reports["core-05"]["turns"]))
    if corruption == "permanent_budget_overwritten":
        turns[0]["db"]["budget"] = 4500
    elif corruption == "permanent_preference_overwritten":
        turns[0]["db"]["workspace"]["preferences_text"] = "安静优先"
    elif corruption == "missing_soft_preference_disclaimer":
        turns[0]["reply"] = turns[0]["reply"].replace(
            "安静优先为软偏好，噪声仍需核实。", ""
        )
    elif corruption == "wrong_clarification_calls_tool":
        turns[3]["new_traces"] = [turns[1]["new_traces"][0]]
    elif corruption == "wrong_clarification_reply":
        turns[3]["reply"] = "请说明是否继续找房？"
    elif corruption == "wrong_shortest_commute_reply":
        turns[2]["reply"] = "按通勤估算，安静庭院 最短。"
    elif corruption == "reverted_budget_includes_overbudget_reply":
        turns[5]["reply"] += " 备选含安静庭院。"
    else:
        turns[5]["new_traces"][0]["matches"].append("安静庭院")
    with pytest.raises(AssertionError):
        assert_case("core-05", turns)


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _v1_modules() -> dict[str, object]:
    return {
        name: module
        for name, module in sys.modules.items()
        if name == "app.agent"
        or name.startswith("app.agent.")
        or name == "evals.run_dialogues"
    }


def _run_isolated_python(script: str, *, optimized: bool = False) -> None:
    cmd = [sys.executable, "-E", "-s"]
    if optimized:
        cmd.append("-O")
    cmd.extend(["-c", script])
    subprocess.run(cmd, cwd=BACKEND_ROOT, check=True)


def test_offline_boundary_blocks_v1_and_network(tmp_path):
    preloaded_v1 = _v1_modules()
    meta_before = list(sys.meta_path)
    with offline_only():
        with pytest.raises(RuntimeError, match="Network disabled"):
            socket.getaddrinfo("example.com", 443)
        for name, module in preloaded_v1.items():
            assert sys.modules.get(name) is module
    assert list(sys.meta_path) == meta_before
    for name, module in preloaded_v1.items():
        assert sys.modules.get(name) is module

    cold_start_script = """
import socket
import sys
from evals.v2_dialogue_offline import offline_only

def check(condition, message):
    if not condition:
        raise AssertionError(message)

def loaded_v1():
    return sorted(
        name
        for name in sys.modules
        if name == "app.agent"
        or name.startswith("app.agent.")
        or name == "evals.run_dialogues"
    )

check(not loaded_v1(), f"V1 unexpectedly preloaded: {loaded_v1()}")
with offline_only():
    for target in ("app.agent.service", "evals.run_dialogues"):
        try:
            __import__(target)
        except RuntimeError as exc:
            check(
                "V1 execution path disabled" in str(exc),
                f"unexpected error for {target}: {exc}",
            )
        else:
            raise AssertionError(f"{target} import was not blocked")
    check(not loaded_v1(), f"V1 leaked into sys.modules: {loaded_v1()}")
    try:
        socket.getaddrinfo("example.com", 443)
    except RuntimeError as exc:
        check("Network disabled" in str(exc), f"unexpected network error: {exc}")
    else:
        raise AssertionError("network resolution was not blocked")
"""
    for optimized in (False, True):
        _run_isolated_python(cold_start_script, optimized=optimized)

    preloaded_boundary_script = """
import socket
import sys
import app.agent
import app.agent.service
from evals.v2_dialogue_offline import offline_only

def check(condition, message):
    if not condition:
        raise AssertionError(message)

cached_pkg = sys.modules["app.agent"]
cached_svc = sys.modules["app.agent.service"]
with offline_only():
    check(sys.modules.get("app.agent") is cached_pkg, "app.agent cleared")
    check(sys.modules.get("app.agent.service") is cached_svc, "app.agent.service cleared")
    check(getattr(cached_pkg, "service", None) is cached_svc, "V1 parent package mutated")
    check(__import__("app.agent.service", fromlist=["execute"]) is cached_svc, "cached module replaced")
    try:
        __import__("evals.run_dialogues")
    except RuntimeError as exc:
        check("V1 execution path disabled" in str(exc), f"unexpected error: {exc}")
    else:
        raise AssertionError("uncached evals.run_dialogues import was not blocked")
    try:
        socket.getaddrinfo("example.com", 443)
    except RuntimeError as exc:
        check("Network disabled" in str(exc), f"unexpected network error: {exc}")
    else:
        raise AssertionError("network resolution was not blocked")
check(sys.modules.get("app.agent") is cached_pkg, "app.agent mutated after exit")
check(sys.modules.get("app.agent.service") is cached_svc, "app.agent.service mutated after exit")
"""
    _run_isolated_python(preloaded_boundary_script)

    cli_out = tmp_path / "cli-cold-start"
    cli = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-m",
            "evals.v2_dialogue_offline",
            "--mode",
            "offline",
            "--out",
            str(cli_out),
        ],
        cwd=BACKEND_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert cli.stdout.strip().splitlines() == [
        "core-05: PASS, model calls=11, simulated tokens=528",
        "mixed-08: PASS, model calls=8, simulated tokens=384",
    ]
    evidence = json.loads((cli_out / "evidence.json").read_text(encoding="utf-8"))
    assert [item["case"] for item in evidence] == ["core-05", "mixed-08"]
    assert all(item["passed"] for item in evidence)


def test_project_turn_record_pure_projection_and_immutable_result():
    from dataclasses import FrozenInstanceError

    from app.integrations.listing_sources import ExternalSearchQuery
    from evals.v2_dialogue_offline import _project_turn_record, _view_messages

    assert _view_messages({"messages": "not-a-list"}) == []
    assert _view_messages({"messages": b"bytes"}) == []
    assert _view_messages({"messages": [1, {"role": "user"}, None]}) == [
        {"role": "user"}
    ]

    msgs = [
        {"role": "assistant", "content": [{"type": "text", "text": "第一轮回复"}]},
        {
            "role": "tool_result",
            "details": {
                "tool_name": "search_listings",
                "scope": "workspace",
                "status": "completed",
                "matches": [{"title": "武林路开间"}],
            },
        },
        {"role": "user", "content": [{"type": "text", "text": "第二轮"}]},
    ]
    prior_query = ExternalSearchQuery(
        city="杭州",
        max_monthly_rent_cny=4500,
        lease_months=12,
        providers=["anjuke"],
    )
    proj = _project_turn_record(
        step_index=1,
        text="第二轮",
        card=None,
        decision=None,
        model_calls=2,
        messages=msgs,
        pending_approval=None,
        approval_history=(),
        platform_queries=[prior_query],
        task_status="timeout",
        db_state={"budget": 4000},
        reasoning=[],
        msg_count=2,
        trace_count=1,
        query_count=1,
        include_trace_status=True,
    )
    assert proj.next_msg_count == 3
    assert proj.next_trace_count == 1
    assert proj.next_query_count == 1
    assert proj.assistant_messages == []
    assert proj.reply_info == {
        "text": None,
        "presence": "incomplete_no_final_assistant_message",
    }
    assert proj.turn_record["turn"] == 2
    assert proj.turn_record["reply"] == ""
    assert proj.turn_record["traces"][0]["status"] == "completed"
    assert proj.turn_record["new_traces"] == []
    assert proj.turn_record["platform_requests"] == []
    assert "simulation_goal" not in proj.turn_record
    assert "request_start" not in proj.turn_record
    assert "tool_events" not in proj.turn_record
    with pytest.raises(FrozenInstanceError):
        proj.next_msg_count = 99  # type: ignore[misc]


def test_execute_v2_case_capture_trace_false_skips_tool_event_queries(
    tmp_path, monkeypatch
):
    from evals import v2_dialogue_offline

    def forbid_tool_events(*_args, **_kwargs):
        raise AssertionError("_read_tool_events must not run when capture_trace=False")

    monkeypatch.setattr(v2_dialogue_offline, "_read_tool_events", forbid_tool_events)
    snap = {}
    result = v2_dialogue_offline.execute_v2_case(
        "core-05",
        tmp_path / "no-trace",
        model_provider=v2_dialogue_offline.OfflineModel("core-05"),
        capture_trace=False,
        trace_snapshot=snap,
    )
    assert len(result["turns"]) == 6
    assert all(
        "request_start" not in t and "request_end" not in t and "tool_events" not in t
        for t in result["turns"]
    )
    assert not any(k.startswith("local_debug_") for k in snap)


def test_execute_v2_case_sink_failure_preserves_cursor_boundary(tmp_path):
    from evals.v2_dialogue_offline import OfflineModel, execute_v2_case

    seen = []

    def hook(_provenance, _folder):
        def sink(record):
            seen.append(dict(record))
            if len(seen) == 1:
                raise RuntimeError("sink_failed")

        return sink

    with pytest.raises(RuntimeError, match="sink_failed"):
        execute_v2_case(
            "core-05",
            tmp_path / "sink-boundary",
            model_provider=OfflineModel("core-05"),
            capture_trace=True,
            capture_local_debug=True,
            local_trace_hook=hook,
        )
    assert len(seen) == 2
    committed_attempt, partial_capture = seen
    assert len(committed_attempt["new_traces"]) == 2
    assert len(committed_attempt["platform_requests"]) == 1
    assert len(committed_attempt["tool_events"]) == 2
    # msg_count/query_count/last_tool_msg_id advance before sink; trace_count after.
    assert partial_capture["reply"] == ""
    assert partial_capture["platform_requests"] == []
    assert partial_capture["tool_events"] == []
    assert len(partial_capture["new_traces"]) == 2
