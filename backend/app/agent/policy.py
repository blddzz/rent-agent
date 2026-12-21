import re
from datetime import date, datetime, timedelta
from typing import NamedTuple

from pydantic import BaseModel, ValidationError

from app.agent.models import SEARCH_FIELDS, Context, DecisionSource, Trace
from app.agent.search_criteria import (
    BUDGET_MENTION,
    CONTINUE_SEARCH,
    INDEPENDENT_SEARCH,
    LONG_TERM_SEARCH,
    REMEMBER_PREFERENCE,
    RESTORE_BUDGET,
    SHORTEST_COMMUTE,
    budget_mentioned,
    lease_mentioned,
)
from app.agent.tool_registry import (
    BEIJING,
    BROKER_TEXT,
    CITIES,
    COMMUTE_DESTINATION_PATTERN,
    LISTING_ORDINAL_PATTERN,
    MEMORY_WORDS,
    PREFERENCE_WORDS,
    SAVE_WORDS,
    TOOL_REGISTRY,
    WORKPLACE_PATTERNS,
    Args,
    Compare,
    Import,
    Knowledge,
    SaveExternalCandidate,
    Search,
    UpdatePreferences,
    WorkspaceMemoryCreate,
    broker_source,
    declined_action,
    district_confirmation_reply,
    extract_workplace_destination,
    memory_command,
    missing_search_fields,
    pending_district_search,
    requested_action,
    workplace_for_turn,
)
from app.rental.districts import extract_district_from_text, normalize_district
from app.rental.listings import ExternalProvider

__all__ = [
    "Args",
    "BEIJING",
    "CHAINABLE_READ_ONLY_TOOLS",
    "CITIES",
    "COMMUTE_DESTINATION_PATTERN",
    "COMPARE_WORDS",
    "Compare",
    "DOCUMENT_WORDS",
    "Decision",
    "EXTERNAL_PLATFORMS",
    "Import",
    "Knowledge",
    "MEMORY_WORDS",
    "PREFERENCE_WORDS",
    "SAVE_WORDS",
    "SEARCH_WORDS",
    "SaveExternalCandidate",
    "Search",
    "TITLE_PATTERN",
    "TOOLS",
    "Tool",
    "UpdatePreferences",
    "WORKPLACE_PATTERNS",
    "WorkspaceMemoryCreate",
    "allowed_tools",
    "ask",
    "compound_search",
    "declined_action",
    "demo_decision",
    "document_question",
    "external_intent",
    "extract_workplace_destination",
    "memory_command",
    "period",
    "requested_action",
]


CHAINABLE_READ_ONLY_TOOLS = frozenset(
    spec.name for spec in TOOL_REGISTRY.values() if spec.chainable and spec.read_only
)


class Tool(NamedTuple):
    description: str
    arguments: type[BaseModel]


TOOLS = {
    spec.name: Tool(spec.description, spec.arguments) for spec in TOOL_REGISTRY.values()
}


class Decision(NamedTuple):
    name: str
    arguments: dict
    source: DecisionSource = "rule"


class NativeReply(NamedTuple):
    text: str
    source: DecisionSource = "model"
    missing_fields: tuple[str, ...] | None = None

    def trace(self) -> Trace:
        missing = self.missing_fields
        return Trace(
            tool="direct_reply",
            arguments={},
            decision_source=self.source,
            status="ok" if missing is None else "needs_input",
            result={} if missing is None else {"missing_fields": list(missing)},
        )


def ask(message: str, *fields: str) -> NativeReply:
    return NativeReply(message, "rule", fields)


def allowed_tools(text: str, *, mode: str = "demo") -> dict[str, Tool]:
    if mode == "model":
        return TOOLS.copy()
    if mode == "demo" and document_question(text):
        return {"rental_knowledge": TOOLS["rental_knowledge"]}
    return TOOLS.copy()


def period(text: str, today: date) -> dict | None:
    day = None
    written = re.search(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", text)
    try:
        if written:
            day = date.fromisoformat(written[0])
        else:
            for offset, words in enumerate(("今天", "明天", "后天")):
                if words in text:
                    day = today + timedelta(days=offset)
                    break
        times = re.findall(r"(\d{1,2})[:：](\d{2})", text)
        if not day or len(times) != 2:
            return None
        values = [
            datetime(
                day.year, day.month, day.day, int(hour), int(minute), tzinfo=BEIJING
            )
            for hour, minute in times
        ]
        return {"starts_at": values[0].isoformat(), "ends_at": values[1].isoformat()}
    except ValueError:
        return None


EXTERNAL_PLATFORMS: dict[str, ExternalProvider] = {
    "冠寓": "guanyu",
    "房天下": "fang",
    "搜房": "fang",
    "wellcee": "wellcee",
    "Wellcee": "wellcee",
    "唯心所寓": "wellcee",
    "安居客": "anjuke",
    "贝壳": "beike",
    "链家": "lianjia",
}
CITYWIDE_SEARCH_WORDS = (
    "全城找房",
    "全市找房",
    "跳过分区",
    "不限区",
    "全城搜",
    "全城查",
    "不限制行政区",
)
DISTRICT_SEARCH_LABEL = re.compile(
    r"(?:优先(?:在)?|只在|在|找|查|搜)\s*([\u4e00-\u9fff]{2,8}?)(?=\s*(?:的?(?:平台房源|真实房源|房源|房子)|找|查|搜|附近|周边|[，,。！？!?]|$))"
)
SEARCH_WORDS = ("找房", "帮我找", "预算", "筛选")
COMPARE_WORDS = ("比较", "通勤")
DOCUMENT_WORDS = ("合同", "协议", "文档", "知识库", "条款", "押金", "违约", "笔记")
TITLE_PATTERN = r"房源\s*[:：]\s*([^，,；;。\n]+)"
LISTING_RENT = re.compile(
    r"(?:月租|租金|房租)\s*(?:[：:]|为|是)?\s*([0-9]+(?:\.[0-9]+)?)"
)
APPOINTMENT_ID = re.compile(r"(?<![0-9a-zA-Z])[0-9a-fA-F]{32}(?![0-9a-zA-Z])")
LABELED_APPOINTMENT_ID = re.compile(
    r"(?:预约(?:编号|ID)|appointment_id)\s*[:：=]?\s*([a-z0-9_-]{1,32})(?![a-z0-9_-])",
    re.I,
)
WORKSPACE_ONLY = re.compile(
    r"(?:只|仅)(?:想|在|从|查|搜索?|看|筛选?|比较|考虑|使用)*(?:我的?|当前|这个|现有)*工作区"
    r"(?!\s*(?:以?外|之外))"
)
WORKSPACE_SAVED = re.compile(r"工作区(?:里|内)?(?:已保存|已有)(?:的)?(?:候选|房源)")
PLATFORM_FALLBACK = re.compile(
    r"(?:不够|不足|不合适|没(?:有)?(?:找到|合适的?|结果|匹配))"
    r"(?:的话)?[，,\s]*(?:则|就|可以)?(?:再|也)?(?:去|到|在|从)?平台(?:上)?(?:找|搜|查|看|补充)"
)


def workspace_first(text: str) -> bool:
    saved = WORKSPACE_SAVED.search(text)
    return bool(
        saved
        and not WORKSPACE_ONLY.search(text)
        and PLATFORM_FALLBACK.search(text, saved.end())
    )


def workspace_only(text: str) -> bool:
    return bool(
        WORKSPACE_ONLY.search(text)
        or WORKSPACE_SAVED.search(text)
        and (
            not _platform_intent(text)
            or declined_action(text, ("平台房源", "查平台", "搜平台", "看平台"))
        )
    )


def _platform_intent(text: str) -> bool:
    return any(
        word in text
        for word in (
            "真实房源",
            "网上找房",
            "外部房源",
            "平台房源",
            "工作区以外",
            "工作区之外",
        )
    ) or (
        any(platform in text for platform in EXTERNAL_PLATFORMS)
        and any(word in text for word in ("找", "搜", "查", "筛", "有没有", "看"))
    )


def external_intent(text: str) -> bool:
    return not workspace_only(text) and _platform_intent(text)


def compound_search(text: str) -> bool:
    return (
        external_intent(text) or "找房" in text or "帮我找" in text or "筛选" in text
    ) and any(word in text for word in COMPARE_WORDS)


def document_question(text: str) -> bool:
    return any(word in text for word in DOCUMENT_WORDS) and not (
        BROKER_TEXT.search(text)
        or re.search(TITLE_PATTERN, text)
        or requested_action(text, PREFERENCE_WORDS)
        or memory_command(text)
        or ("房源" in text or "候选" in text)
        and (external_intent(text) or requested_action(text, SAVE_WORDS))
        or requested_action(
            text, ("帮我找房", "筛选房源", "安排看房", "改期", "看房改到")
        )
    )


def _search_district(text: str, city: str, destination: str | None) -> str | None:
    if destination:
        text = text.replace(destination, "", 1)
    if district := extract_district_from_text(city, text):
        return district
    for label in DISTRICT_SEARCH_LABEL.findall(text):
        if district := normalize_district(city, label):
            return district
    return None


def _demo_listing_input(text: str) -> Decision | NativeReply | None:
    broker = broker_source(text)
    request, material = broker or (text, text)
    title = re.search(TITLE_PATTERN, material) or re.search(r"《([^》]+)》", material)
    wants_import = not declined_action(request, SAVE_WORDS) and (
        requested_action(request, ("补录", "导入"))
        or (broker or title)
        and requested_action(request, SAVE_WORDS)
    )
    wants_review = (
        broker
        or title
        and any(
            word in request for word in ("提取", "核对", "识别", "检查", "评估", "风险")
        )
    )
    if not wants_import and not wants_review:
        return None

    city = next((name for name in CITIES if name in material), None)
    price_text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", material)
    listed_rent = LISTING_RENT.search(price_text)
    if wants_import:
        rent_text = listed_rent[1] if listed_rent else None
        import_lease = re.search(
            r"租期\s*[：:]?\s*(?:为|是)?\s*(\d+)\s*个?月", material
        )
        if not broker:
            if rent_text is None and city:
                bare_rent = re.search(
                    rf"(?:^|[，,；;])\s*(?:{city}市?)?\s*(\d+)\s*元(?=\s*[，,；;。]|\s*$)",
                    price_text,
                )
                rent_text = bare_rent[1] if bare_rent else None
            import_lease = import_lease or re.search(
                r"(?:^|[，,；;])\s*(\d+)\s*个?月(?=\s*[，,；;。]|\s*$)", material
            )
        if not (
            city and rent_text and rent_text.isdigit() and int(rent_text) > 0 and title
        ):
            return ask(
                "请提供原文中的房源名称、城市和月租。",
                "title",
                "city",
                "monthly_rent_cny",
            )
        return Decision(
            "import_listing",
            {
                "title": title[1].strip(),
                "city": city,
                "monthly_rent_cny": int(rent_text),
                "min_lease_months": int(import_lease[1]) if import_lease else None,
            },
        )
    details = {
        "房源名称": title[1].strip() if title else None,
        "城市": city,
        "月租": f"{listed_rent[1]} 元" if listed_rent else None,
    }
    lines = [f"- **{label}** {value}" for label, value in details.items() if value]
    if missing := [label for label, value in details.items() if not value]:
        lines.append("- 待补充：" + "、".join(missing))
    lines.append("- 风险提示：请核对最短租期、押金、管理费和退租扣款条件。")
    return NativeReply("\n".join(lines), "rule")


def demo_decision(
    text: str, context: Context, *, after_search: bool = False
) -> Decision | NativeReply:
    city = next((name for name in CITIES if name in text), None)
    if document_question(text):
        return Decision(
            "rental_knowledge", {"question": text, "region": city or context.facts.city}
        )
    if BROKER_TEXT.search(text) and (outcome := _demo_listing_input(text)) is not None:
        return outcome
    budget_text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    amount = budget_mentioned(budget_text)
    if amount is None and (rent := re.search(r"([0-9]{1,10})\s*元", budget_text)):
        amount = int(rent[1])
    budget_only = any(
        pattern.fullmatch(budget_text.strip(" \t\n。！？!?"))
        for pattern in (BUDGET_MENTION, re.compile(r"[0-9]+\s*元"))
    )
    lease = re.search(r"(\d+)\s*个?月", text)
    months = int(lease[1]) if lease else None
    refs = [
        record.id
        for record in context.facts.candidates
        if record.title in text
        or record.id in text
        or (record.reference and record.reference in text)
    ]
    refs.extend(LISTING_ORDINAL_PATTERN.findall(text))
    if "前两套" in text:
        refs = ["第一套", "第二套"]

    if remember := REMEMBER_PREFERENCE.search(text):
        return Decision(
            "record_workspace_memory",
            {"content": remember[1].strip(), "category": "preference"},
        )
    if LONG_TERM_SEARCH.search(text):
        changes = {
            field: value
            for field, value in (
                ("city", city),
                ("max_monthly_rent_cny", budget_mentioned(text)),
                ("lease_months", lease_mentioned(text)),
                ("destination_address", extract_workplace_destination(text)),
            )
            if value is not None
        }
        if changes:
            return Decision("update_workspace_preferences", changes)
    if (command := memory_command(text)) and not declined_action(text, MEMORY_WORDS):
        content = text[command.end() :].strip(" \t\n：:，,。")
        if content:
            return Decision("record_workspace_memory", {"content": content})
        return ask("请告诉我需要写入的决策记忆。", "content")
    if requested_action(text, PREFERENCE_WORDS) and (
        request := re.search("|".join(PREFERENCE_WORDS), text)
    ):
        preference = text[request.end() :].strip(" \t\n：:，,。")
        if preference or "清空偏好" in text:
            arguments = {"preferences_text": preference}
            destination = extract_workplace_destination(preference)
            if destination:
                arguments["destination_address"] = destination
            return Decision("update_workspace_preferences", arguments)
        return ask("请告诉我需要记住的找房偏好。", "preferences_text")
    if (
        not re.search(TITLE_PATTERN, text)
        and not requested_action(text, ("补录", "导入"))
        and requested_action(text, SAVE_WORDS)
        and any(record.provider for record in context.facts.candidates)
    ):
        if len(refs) == 1:
            return Decision("save_external_candidate", {"listing_ref": refs[0]})
        return ask("请指定要保存的一套真实房源，例如第一套。", "listing_ref")
    if (outcome := _demo_listing_input(text)) is not None:
        return outcome
    cancel_viewing = "取消" in text and any(word in text for word in ("看房", "预约"))
    move_viewing = "改期" in text or "看房改到" in text
    if (
        cancel_viewing
        or move_viewing
        or "安排" in text
        and "看房" in text
        or requested_action(text, ("约看", "预约看房", "排看房"))
    ):
        refs = list(
            dict.fromkeys(
                [
                    *refs,
                    *(
                        key
                        for key, name in context.saved_listing_titles.items()
                        if name in text or key in text
                    ),
                ]
            )
        )
        operation = (
            "cancel" if cancel_viewing else "reschedule" if move_viewing else "create"
        )
        arguments: dict = {"operation": operation}
        appointment_ids = []
        if operation != "create":
            listing_ids = context.saved_listing_titles.keys() | {
                entry.id for entry in context.facts.candidates
            }
            explicit_ids = LABELED_APPOINTMENT_ID.findall(text)
            appointment_ids = list(
                dict.fromkeys(
                    explicit_ids
                    or [
                        value.lower()
                        for value in APPOINTMENT_ID.findall(text)
                        if value.lower() not in listing_ids
                    ]
                )
            )
        if len(appointment_ids) > 1:
            return ask("请指定一个要操作的看房预约编号。", "appointment_id")
        if appointment_ids:
            arguments["appointment_id"] = appointment_ids[0]
        elif len(refs) > 1 or (operation == "create" and not refs):
            return ask("请指定一套候选，例如第一套。", "listing_ref")
        elif refs:
            arguments["listing_ref"] = refs[0]
        if operation != "cancel":
            slot = period(text, context.now.astimezone(BEIJING).date())
            if slot is None:
                return ask(
                    "请提供看房日期、开始和结束时间，例如明天 10:00 到 10:30。",
                    "starts_at",
                    "ends_at",
                )
            arguments["slot"] = slot
        return Decision("manage_viewing", arguments)
    pending = pending_district_search(context)
    target_city = city or (pending.get("city") if pending else context.facts.city)
    district_reply = (
        district_confirmation_reply(text, target_city)
        if pending and target_city
        else None
    )
    citywide = requested_action(text, CITYWIDE_SEARCH_WORDS) or bool(
        pending and text.strip(" \t\n。！？!?") in {"全城", "全市", "不限"}
    )
    only_workspace = workspace_only(text)
    workspace_search = only_workspace or bool(
        re.search(r"(?:找|搜索?|查|筛选|查看)工作区(?:里的?)?(?:候选)?房源", text)
    )
    platform_search = not only_workspace and (
        _platform_intent(text)
        or citywide
        or district_reply is not None
        or not workspace_search
        and (CONTINUE_SEARCH.search(text) or RESTORE_BUDGET.search(text))
        and context.facts.search_scopes == ["platform"]
    )
    if not after_search and (
        platform_search
        or workspace_search
        or compound_search(text)
        or budget_only
        or CONTINUE_SEARCH.search(text)
        or RESTORE_BUDGET.search(text)
        or INDEPENDENT_SEARCH.search(text)
        or (
            not any(word in text for word in COMPARE_WORDS)
            and any(word in text for word in SEARCH_WORDS)
        )
    ):
        fields = {"city": city, "max_monthly_rent_cny": amount, "lease_months": months}
        search_arguments: dict[str, str | int | bool | list[ExternalProvider]] = {
            key: value for key, value in fields.items() if value is not None
        }
        search_arguments["scope"] = "platform" if platform_search else "workspace"
        if platform_search:
            providers = list(
                dict.fromkeys(
                    provider
                    for label, provider in EXTERNAL_PLATFORMS.items()
                    if label in text
                )
            )
            if providers:
                search_arguments["providers"] = providers
            destination = workplace_for_turn(text, context)
            if destination and len(destination) <= 40:
                search_arguments["destination_address"] = destination
            if citywide:
                search_arguments["skip_district_priority"] = True
            elif district_reply:
                search_arguments["target_district"] = district_reply
            elif target_city and (
                district := _search_district(text, target_city, destination)
            ):
                search_arguments["keyword"] = district
        decision = Decision("search_listings", search_arguments)
        try:
            args = Search.model_validate(search_arguments)
        except ValidationError:
            return decision
        filters = {
            field: getattr(args, field)
            if field in search_arguments
            else getattr(context.facts, field)
            for field in SEARCH_FIELDS
        }
        if missing := missing_search_fields(args.scope, filters):
            for field, value in filters.items():
                setattr(context.facts, field, value)
            return ask(
                "请补充" + "、".join(SEARCH_FIELDS[field] for field in missing) + "。",
                *missing,
            )
        return decision
    if any(word in text for word in COMPARE_WORDS):
        if SHORTEST_COMMUTE.search(text) and context.facts.candidates:
            refs = [context.facts.candidates[0].id]
        if after_search and "前两套" in text:
            refs = refs[: len(context.facts.candidates)]
        if after_search and not refs:
            refs = [item.id for item in context.facts.candidates[:2]]
        if not refs:
            return ask("请选择要比较的候选，例如比较前两套。", "listing_refs")
        destination = re.search(COMMUTE_DESTINATION_PATTERN, text)
        if destination is None:
            destination = re.search(r"到\s*([^，,。！？?!]+)", text)
        address = destination[1].strip() if destination else None
        if "通勤" in text and not address:
            address = context.destination_address
            if not address:
                return ask("请告诉我通勤目的地。", "destination")
        target = (
            {"city": city or context.facts.city, "address": address}
            if address
            else None
        )
        if target is not None and not target["city"]:
            return ask("请告诉我通勤目的地的城市。", "destination.city")
        return Decision(
            "compare_listings", {"listing_refs": refs, "destination": target}
        )
    if any(
        word in text
        for word in DOCUMENT_WORDS
        + (
            "转租",
            "退租",
            "中介",
            "出租人",
            "房东",
            "法规",
            "备案",
            "公积金",
            "公租房",
            "同住人",
        )
    ):
        return Decision(
            "rental_knowledge", {"question": text, "region": city or context.facts.city}
        )
    return ask("可以告诉我城市、月租预算和租期，也可以提出看房或租房知识问题。")
