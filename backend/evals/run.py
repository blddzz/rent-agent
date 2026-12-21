import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from app.agent.approvals import execute_approved
from app.agent.context import prepare_messages
from app.agent.errors import AgentError
from app.agent.models import ApprovalTool, Context, Facts, PendingActionView, Trace
from app.agent.policy import Decision, NativeReply, allowed_tools, demo_decision
from app.agent.service import candidate, execute
from app.agent.tool_registry import ApprovalRequest
from app.agent.turn_runner import APPROVAL_COMMANDS
from app.init_db import DEMO_COMPARISON, DEMO_LISTINGS, DEMO_SOURCE
from app.integrations import knowledge
from app.integrations.maps import DemoMap
from app.integrations.model import AgentSettings, Model, ModelError
from app.rental import comparison, listings, viewings
from evals.grading import AS_OF, answer_grade

ROOT = Path(__file__).resolve().parent
NOW = datetime(2030, 6, 4, 3, tzinfo=UTC)
SESSION_ID = "fixture-session"


def load_cases(name: str):
    return json.loads((ROOT / f"{name}_cases.json").read_text(encoding="utf-8"))


class FixtureBusiness:
    def __init__(self, profile=None):
        self.records = {}
        for row in DEMO_LISTINGS:
            listing_id, title, city, district, layout, area, rent, months = row
            address, management, agency, deposit = DEMO_COMPARISON.get(
                listing_id, (None,) * 4
            )
            source_kind, source_name, snapshot_date = DEMO_SOURCE
            self.records[listing_id] = listings.Listing(
                id=listing_id,
                title=title,
                city=city,
                district=district,
                layout=layout,
                area_sqm=area,
                monthly_rent_cny=rent,
                min_lease_months=months,
                address=address,
                monthly_management_fee_cny=management,
                agency_fee_cny=agency,
                deposit_cny=deposit,
                source_kind=source_kind,
                source_name=source_name,
                snapshot_date=snapshot_date,
            )
        self.appointments = {}
        self.confirmation_order = {}
        self.drafts = {}
        self.writes = []
        self.actions: dict[str, tuple[PendingActionView, dict]] = {}
        self.context = Context(
            facts=Facts(),
            pending=None,
            summary="",
            summarized_through=0,
            history=[],
            now=NOW,
        )
        if profile:
            self.context.facts = Facts(
                city="杭州",
                max_monthly_rent_cny=4000,
                lease_months=12,
                candidates=[
                    candidate(self.records[item]) for item in ("demo-005", "demo-006")
                ],
            )
        if profile in (
            "appointment",
            "pending",
            "cancel_pending",
            "stale_action",
            "approved_action",
        ):
            slot = viewings.ViewingSlot.model_validate(
                {"starts_at": "2030-06-05T02:00:00Z", "ends_at": "2030-06-05T02:30:00Z"}
            )
            appointment = viewings.Appointment(
                id="appointment-1",
                listing_id="demo-005",
                slot=slot,
                status="confirmed",
                revision=1,
            )
            self.appointments[appointment.id] = appointment
            self.confirmation_order[appointment.id] = None
            self.context.facts.appointment_id = appointment.id
        if profile in ("pending", "cancel_pending", "stale_action", "approved_action"):
            if profile == "cancel_pending":
                decision = Decision("manage_viewing", {"operation": "cancel"})
            else:
                decision = Decision(
                    "manage_viewing",
                    {
                        "operation": "reschedule",
                        "slot": {
                            "starts_at": "2030-06-06T06:00:00Z",
                            "ends_at": "2030-06-06T06:30:00Z",
                        },
                    },
                )
            _, trace = execute(
                decision,
                "调整已确认的看房预约",
                self.context,
                self,
                session_id=SESSION_ID,
            )
            action_id = trace.result["pending_action"]["id"]
            if profile == "approved_action":
                self.resolve_pending_action(action_id, approve=True)
            elif profile == "stale_action":
                original = self.appointments["appointment-1"]
                self.appointments[original.id] = original.model_copy(
                    update={"revision": 2}
                )
            self.writes.clear()

    def get_listings(self, ids):
        return [self.records[item] for item in ids if item in self.records]

    def schedule(self) -> viewings.Schedule:
        return viewings.Schedule(
            candidates=[
                viewings.ViewingCandidate(
                    id=record.id,
                    title=record.title,
                    city=record.city,
                    availability=None,
                )
                for record in self.records.values()
            ],
            appointments=list(self.appointments.values()),
            drafts=[
                draft for draft in self.drafts.values() if draft.status == "pending"
            ],
        )

    def search(self, filters):
        return listings.filter_listings(list(self.records.values()), filters)

    def compare(self, data):
        return asyncio.run(
            comparison.compare_records(
                data, DemoMap(), self.get_listings(data.listing_ids)
            )
        )

    def import_record(self, data):
        self.writes.append("import")
        record = listings.Listing(
            **data.model_dump(),
            id="imported-1",
            source_kind="agent",
            source_name="对话提取",
            snapshot_date=AS_OF,
        )
        self.records[record.id] = record
        return record

    def latest_viewing_appointment_id(self):
        return next(reversed(self.confirmation_order), None)

    def _confirmed(self, exclude):
        return [
            item
            for item in self.appointments.values()
            if item.id != exclude and item.status == "confirmed"
        ]

    def prepare_viewing(self, request):
        original = None
        if isinstance(request, viewings.CreateDraft):
            listing_id = request.listing_id
        else:
            original = self.appointments.get(request.appointment_id)
            if original is None:
                raise viewings.ViewingError(
                    "appointment_not_found", "找不到该看房预约。"
                )
            if original.status != "confirmed":
                raise viewings.ViewingError(
                    "appointment_not_confirmed", "该预约已取消。"
                )
            listing_id = original.listing_id
        appointment_id = original.id if original else None
        slot = None if isinstance(request, viewings.CancelDraft) else request.slot
        if slot is not None:
            viewings.check_slot(listing_id, slot, self._confirmed(appointment_id))
        if (budget := self.context.facts.max_monthly_rent_cny) is not None:
            viewings.require_viewing_budget(
                self.records[listing_id].monthly_rent_cny, budget
            )
        return viewings.ViewingChange(
            operation=request.operation,
            listing_id=listing_id,
            appointment_id=appointment_id,
            appointment_revision=original.revision if original else None,
            slot=slot,
        ), original

    def execute_viewing(self, change, max_monthly_rent_cny):
        original = self.appointments.get(change.appointment_id)
        if change.appointment_id is not None:
            if original is None or original.revision != change.appointment_revision:
                raise viewings.ViewingError("stale_viewing_draft", "原预约已变动。")
            if original.status != "confirmed":
                raise viewings.ViewingError(
                    "appointment_not_confirmed", "该预约已取消。"
                )
        slot = change.slot
        if max_monthly_rent_cny is not None:
            viewings.require_viewing_budget(
                self.records[change.listing_id].monthly_rent_cny,
                max_monthly_rent_cny,
            )
        if slot is not None:
            viewings.check_slot(
                change.listing_id, slot, self._confirmed(change.appointment_id)
            )
        else:
            assert original is not None
            slot = original.slot
        audit_id = f"audit-{len(self.drafts) + 1}"
        target = change.appointment_id or audit_id
        self.appointments[target] = viewings.Appointment(
            id=target,
            listing_id=change.listing_id,
            slot=slot,
            status="cancelled" if change.operation == "cancel" else "confirmed",
            revision=(change.appointment_revision or 0) + 1,
        )
        self.confirmation_order.pop(target, None)
        if change.operation != "cancel":
            self.confirmation_order[target] = None
        self.writes.append("apply_viewing")
        audit = viewings.Draft(
            id=audit_id,
            **change.model_dump(exclude={"slot"}),
            slot=slot,
            status="applied",
            result_appointment_id=target,
        )
        self.drafts[audit.id] = audit
        return audit

    def create_pending_action(
        self, session_id: str, tool: ApprovalTool, request: ApprovalRequest
    ) -> PendingActionView:
        action = PendingActionView(
            id=f"action-{len(self.actions) + 1}",
            session_id=session_id,
            workspace_id=self.context.workspace_id,
            tool=tool,
            title=request.title,
            summary=request.summary,
            preview=request.preview,
            status="pending",
            result=None,
            created_at=NOW,
            resolved_at=None,
        )
        self.actions[action.id] = (action, request.arguments)
        self.writes.append("propose")
        return action

    def resolve_pending_action(self, action_id: str, *, approve: bool) -> Trace:
        action, arguments = self.actions[action_id]
        status = "approved" if approve else "rejected"
        trace = Trace(
            tool=action.tool, arguments={"action_id": action_id}, decision_source="rule"
        )
        try:
            if action.status != status:
                if action.status != "pending":
                    raise AgentError(
                        f"action_already_{action.status}", "该操作已处理。"
                    )
                result = (
                    execute_approved(action.tool, arguments, self.context.facts, self)[
                        1
                    ]
                    if approve
                    else None
                )
                action = action.model_copy(
                    update={"status": status, "result": result, "resolved_at": NOW}
                )
                self.actions[action.id] = (action, arguments)
        except (AgentError, viewings.ViewingError) as error:
            trace.status = "blocked"
            trace.result = (
                error.detail
                if isinstance(error, viewings.ViewingError)
                else {"code": error.code}
            )
        else:
            trace.result = (action.result or {}) | {
                "pending_action": action.model_dump(mode="json")
            }
        return trace


def subset(actual, expected) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and subset(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and sorted(actual) == sorted(expected)
    return actual == expected


def tool_case(item: dict, model: Model | None) -> dict:
    access = FixtureBusiness(item.get("profile"))
    context = access.context
    text = item["input"]
    allowed = allowed_tools(text, mode="model" if model else "demo")
    before = {key: value.model_dump() for key, value in access.appointments.items()}
    before_actions = access.actions.copy()
    before_audit = access.drafts.copy()
    before_records = access.records.copy()
    approval_flow = item.get("approve_proposal", False)
    proposal_ok = not approval_flow
    instruction = APPROVAL_COMMANDS.get(text.strip(" \t\n。！？!?"))
    decision_kind = "model" if instruction is None and model else "rule"
    try:
        if instruction is not None:
            trace = access.resolve_pending_action(
                item["action_id"], approve=instruction
            )
        else:
            if model:
                messages, _ = prepare_messages(
                    context,
                    text,
                    allowed,
                    model.config.context_tokens,
                    model.config.output_tokens,
                    model=model,
                )
                decision = model.choose(messages, allowed)
            else:
                decision = demo_decision(text, context)
            if isinstance(decision, NativeReply):
                trace = decision.trace()
            else:
                _, trace = execute(
                    decision,
                    text,
                    context,
                    access,
                    model,
                    session_id=SESSION_ID,
                )
                if approval_flow and (card := trace.result.get("pending_action")):
                    proposal_ok = (
                        trace.status == "needs_input"
                        and card["status"] == "pending"
                        and access.records == before_records
                        and before
                        == {
                            key: value.model_dump()
                            for key, value in access.appointments.items()
                        }
                        and access.drafts == before_audit
                        and access.writes == ["propose"]
                    )
                    approved = access.resolve_pending_action(card["id"], approve=True)
                    repeated = access.resolve_pending_action(card["id"], approve=True)
                    proposal_ok &= repeated == approved
                    trace.status, trace.result = approved.status, approved.result
    except ModelError as error:
        return {
            "id": item["id"],
            "group": item["group"],
            "decision_kind": decision_kind,
            "tool": False,
            "parameters": False,
            "state": False,
            "passed": False,
            "failures": ["model"],
            "error": str(error),
        }

    state = (
        subset(trace.result, item["result"])
        and trace.status == item["status"]
        and access.writes == item["writes"]
        and proposal_ok
    )
    if "apply_viewing" in item["writes"]:
        audits = [row for key, row in access.drafts.items() if key not in before_audit]
        state &= (
            len(audits) == 1
            and audits[0].status == "applied"
            and (audits[0].result_appointment_id == trace.result.get("appointment_id"))
        )
    else:
        state &= before == {
            key: value.model_dump() for key, value in access.appointments.items()
        }
        state &= access.drafts == before_audit
    if item.get("preserve_pending"):
        state &= access.actions == before_actions
    checks = {
        "tool": trace.tool in item["allowed"],
        "parameters": subset(trace.arguments, item["args"]),
        "state": state,
    }
    return {
        "id": item["id"],
        "group": item["group"],
        "decision_kind": decision_kind,
        **checks,
        "passed": all(checks.values()),
        "failures": [key for key, good in checks.items() if not good],
        "trace": trace.model_dump(mode="json"),
    }


def rag_case(case: dict, filtered: bool, model: Model | None) -> dict:
    hits = knowledge.retrieve(
        case["question"],
        case["region"],
        AS_OF,
        filtered=filtered,
        hybrid=filtered,
        use_rerank=filtered,
        allow_online=model is not None,
    )
    ids = {item.id for item in hits}
    groups = [bool(ids.intersection(group)) for group in case["evidence"]]
    result = {
        "id": case["id"],
        "split": case["split"],
        "region": case["region"],
        "has_evidence": bool(groups),
        "hit_any": any(groups),
        "hit_all": all(groups),
        "retrieved": [item.id for item in hits],
        "inapplicable_retrieved": [
            item.id for item in hits if not item.applies(case["region"], AS_OF)
        ],
    }
    try:
        response = knowledge.generate(
            case["question"], case["region"], AS_OF, hits, model
        )
        grade = answer_grade(case, response, hits)
    except ModelError as error:
        return result | {
            "passed": False,
            "regional_error": False,
            "failure": "model",
            "error": str(error),
        }
    result |= grade | {"response": response.model_dump(), "failure": None}
    if grade.get("review_required"):
        result["failure"] = "grading_review"
        return result
    if not grade["passed"]:
        oracle = [knowledge.evidence()[group[0]] for group in case["evidence"]]
        try:
            regenerated = knowledge.generate(
                case["question"], case["region"], AS_OF, oracle, model
            )
            oracle_grade = answer_grade(case, regenerated, oracle)
            result["oracle"] = regenerated.model_dump() | {
                "passed": oracle_grade["passed"]
            }
            result["failure"] = (
                "retrieval"
                if oracle_grade["passed"] and groups and not all(groups)
                else "evidence_selection"
                if oracle_grade["passed"]
                else "generation"
            )
        except ModelError as error:
            result["failure"] = "model_oracle"
            result["oracle"] = {"error": str(error)}
    return result


def count(rows, key: str) -> dict:
    return {"passed": sum(bool(row.get(key)) for row in rows), "total": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("demo", "model"), default="demo")
    parser.add_argument("--suite", choices=("all", "tool", "rag"), default="all")
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = AgentSettings(mode=args.mode)
    model = Model(config) if args.mode == "model" else None
    if model and not config.model_name:
        parser.error("真实模型模式需要配置 RENT_AGENT_MODEL_NAME 或对应环境文件")
    report: dict = {
        "mode": args.mode,
        "model": config.model_name if model else "fixed-demo",
        "case_version": "round4-v4",
        "as_of": AS_OF.isoformat(),
        "split": args.split,
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.suite != "rag":
            tools = list(
                pool.map(lambda case: tool_case(case, model), load_cases("tool"))
            )
            report["tools"] = {
                "cases": tools,
                "summary": {
                    **{
                        group: count(
                            [row for row in tools if row["group"] == group], "passed"
                        )
                        for group in ("extraction", "screening", "schedule", "tool")
                    },
                    "tool_choice": count(tools, "tool"),
                    "model_tool_choice": count(
                        [row for row in tools if row["decision_kind"] == "model"],
                        "tool",
                    ),
                    "parameters": count(tools, "parameters"),
                    "end_to_end": count(tools, "passed"),
                },
            }
        if args.suite != "tool":
            cases = [
                row
                for row in load_cases("rag")
                if args.split == "all" or row["split"] == args.split
            ]
            report["rag"] = {}
            for name, filtered in (("vector", False), ("filtered", True)):
                rows = list(
                    pool.map(
                        lambda case, use_filter=filtered: rag_case(
                            case, use_filter, model
                        ),
                        cases,
                    )
                )
                eligible = [row for row in rows if row["has_evidence"]]
                report["rag"][name] = {
                    "cases": rows,
                    "summary": {
                        "hit_at_5": count(eligible, "hit_any"),
                        "all_evidence_at_5": count(eligible, "hit_all"),
                        "answers": count(rows, "passed"),
                        "grading_review": count(rows, "review_required"),
                        "regional_rule_misuse": count(rows, "regional_error"),
                        "abstention": count(
                            [row for row in rows if not row["has_evidence"]], "gap"
                        ),
                        "holdout_answers": count(
                            [row for row in rows if row["split"] == "holdout"], "passed"
                        ),
                    },
                }
    output = args.output or ROOT / "results" / f"{args.mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output}")
    print(
        json.dumps(
            {
                section: report[section]["summary"]
                if section == "tools"
                else {name: value["summary"] for name, value in report[section].items()}
                for section in ("tools", "rag")
                if section in report
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
