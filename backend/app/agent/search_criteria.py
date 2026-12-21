"""Session-local search criteria stored with the conversation's facts."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from app.rental.search_preferences import requests_exception
from app.rental.workspaces import (
    City,
    Destination,
    LeaseMonths,
    MonthlyRent,
    Preferences,
)

if TYPE_CHECKING:
    from app.agent.models import Context

BUDGET_MENTION = re.compile(
    r"(?:预算(?:上限)?|月租(?:上限)?|租金|房租|上限)\s*(?:最高|最多|不(?:能|得|可|要)?超过|控制在|在|还是|是|为|[：:]|改(?:为|到|成|回))*\s*([0-9]+)"
    r"|([0-9]+)\s*(?:元\s*)?(?:以内|以下|/月|每月)"
)
QUIET_PREFERENCE = re.compile(r"(?:优先(?:考虑)?安静|安静(?:的房源)?优先)")
PRIORITY = re.compile(
    r"(?:优先(?:考虑)?\s*([^，。！？；\n]{1,25})|([^，。！？；\n]{1,25})\s*优先)"
)
CONTINUE_SEARCH = re.compile(
    r"(?:再|继续)?换一批|继续(?:找|搜|查)|按(?:刚才|之前|上一轮)的条件"
)
SHORTEST_COMMUTE = re.compile(
    r"(?:其中|这些|这几套|刚才的).{0,18}(?:通勤最短|通勤最快|通勤时间最短)"
)
RESTORE_BUDGET = re.compile(
    r"(?:按|用|恢复|改回|回到)(?:我(?:的)?)?(?:原来?的?|工作区(?:的)?|默认)(?:月租)?预算"
    r"|(?:月租)?预算(?:恢复|改回|用回)(?:原来|默认)"
)
INDEPENDENT_SEARCH = re.compile(
    r"(?:新的?|独立(?:的)?)(?:一次|一轮)?找房|(?:另开|另起|重新开始|新开)(?:一次|一轮)?找房"
    r"|(?:按|用|恢复)(?:原来|原有|工作区|长期|默认)(?:的)?(?:默认|长期)?(?:找房)?条件"
)
SEARCH_REQUEST = re.compile(
    r"找房|(?:找|搜|查|筛选|查看)(?:一下|下|看|找)*(?:工作区|平台|网上|候选|真实|外部)*(?:的|里的?)*(?:房源|房子)"
)
KEEP_CRITERIA = re.compile(
    r"(?:沿用|继续|按刚才|用刚才)(?:本次|这次|刚才|之前|上次)?(?:的)?(?:临时)?(?:找房)?(?:条件)?"
)
USE_DEFAULTS = re.compile(
    r"(?:按|用|恢复)(?:工作区|原来|原有|长期|默认)+(?:的)?(?:长期)?(?:找房)?(?:条件|设置|默认值)?"
)
LONG_TERM_SEARCH = re.compile(
    r"(?:(?:从今|今|以|往)后|长期)\s*(?:都|一直|默认|固定)?\s*(?:按|用|把|以|预算|找房|找)"
    r"|(?:更新|修改|保存|设置)(?:为|到|进)?(?:工作区|长期)(?:的)?(?:找房)?(?:条件|预算|偏好|城市|租期|通勤)"
    r"|工作区(?:的)?(?:长期)?(?:找房)?(?:条件|预算|偏好|城市|租期|通勤目的地)?(?:更新|修改|改|设)(?:为|成|到)"
)
LONG_TERM_AMOUNT = re.compile(r"(?:按|用|以)\s*([0-9]+)\s*(?:元)?\s*(?:找|筛选)")
REMEMBER_PREFERENCE = re.compile(
    r"(?:请|帮我)?\s*把\s*([^，。！？；\n]+?)\s*(?:记下(?:来)?|记住|写入决策记忆)"
)
LEASE_DIGITS = "零一二三四五六七八九"
LEASE_MENTION = re.compile(r"([0-9]+|[一二两三四五六七八九十]+)\s*个?月(?![前后])")
SearchScope = Literal["workspace", "platform"]
CONFIRM_EXCEPTION = re.compile(
    r"(?:确认临时放宽|只(?:在|限)?本次放宽|可以临时放宽|确认|可以|是|同意放宽)"
)
REJECT_EXCEPTION = re.compile(
    r"(?:不放宽|保持原(?:来的)?雷区|继续排除|不同意|否|拒绝临时放宽)"
)


class TemporarySearchCriteria(BaseModel):
    city: City | None = None
    max_monthly_rent_cny: MonthlyRent | None = None
    lease_months: LeaseMonths | None = None
    destination_address: Destination | None = None
    preferences_text: Preferences | None = None


class DealbreakerConfirmation(BaseModel):
    request: str
    memories: dict[str, str]


def active_dealbreakers(context: Context) -> dict[str, str]:
    return {
        memory.id: memory.content
        for memory in context.active_memories
        if memory.category == "dealbreaker"
        and context.facts.relaxed_dealbreakers.get(memory.id) != memory.content
    }


def ask_about_dealbreakers(context: Context, text: str, ids: set[str]) -> str | None:
    if not ids:
        return None
    memories = {
        key: value for key, value in active_dealbreakers(context).items() if key in ids
    }
    if not memories:
        return None
    context.facts.dealbreaker_confirmation = DealbreakerConfirmation(
        request=text, memories=memories
    )
    explanation = "、".join(f"「{value}」" for value in memories.values())
    return f"这次要求和工作区的硬性雷区{explanation}有冲突。要仅在本次找房中放宽吗？可回复「确认临时放宽」或「不放宽」。"


def check_dealbreaker_request(context: Context, text: str) -> tuple[str, str | None]:
    answer = text.strip(" \t\n。！？!?，,")
    pending = context.facts.dealbreaker_confirmation
    if pending and CONFIRM_EXCEPTION.fullmatch(answer):
        context.facts.dealbreaker_confirmation = None
        current = active_dealbreakers(context)
        context.facts.relaxed_dealbreakers.update(
            {
                key: value
                for key, value in pending.memories.items()
                if current.get(key) == value
            }
        )
        text = f"按刚才的条件继续找。{pending.request}"
    elif pending and REJECT_EXCEPTION.fullmatch(answer):
        context.facts.dealbreaker_confirmation = None
        return "按刚才的条件继续找。", None
    elif INDEPENDENT_SEARCH.search(text):
        context.facts.dealbreaker_confirmation = None
        context.facts.relaxed_dealbreakers.clear()
    conflicts = {
        key
        for key, value in active_dealbreakers(context).items()
        if requests_exception(text, value)
    }
    return text, ask_about_dealbreakers(context, text, conflicts)


def clarify_search_continuation(
    context: Context, text: str, *, same_task: bool = False
) -> tuple[str, str | None]:
    """Resolve a prior search question or hold a query with unclear scope."""
    answer = text.strip(" \t\n。！？!?，,")
    pending = context.facts.search_clarification
    if pending and (amount := budget_mentioned(answer)):
        context.facts.search_clarification = None
        return f"{pending}，月租上限{amount}元", None
    if (
        not same_task
        and SEARCH_REQUEST.search(text)
        and not LONG_TERM_SEARCH.search(text)
    ):
        limits = list(BUDGET_MENTION.finditer(text))
        if len({m[1] or m[2] for m in limits}) > 1 or any(
            re.match(r"\s*元?\s*(?:或(?:者)?|还是)\s*\d", text[m.end() :])
            for m in limits
        ):
            context.facts.search_clarification = (
                re.sub(
                    r"(?:预算|月租|租金|房租)[^，。；,\d]*\d+\s*元?(?:\s*(?:或(?:者)?|还是)\s*\d+\s*元?)?",
                    "",
                    text,
                )
                or "找房"
            )
            return text, "请明确本次找房的月租上限，例如月租上限3000元。"
    if pending and KEEP_CRITERIA.fullmatch(answer):
        context.facts.search_clarification = None
        return f"按刚才的条件继续找。{pending}", None
    if pending and USE_DEFAULTS.fullmatch(answer):
        context.facts.search_clarification = None
        return f"开始一次独立找房。{pending}", None
    temporary = context.facts.temporary_search
    if (
        not same_task
        and (temporary is not None or context.facts.relaxed_dealbreakers)
        and SEARCH_REQUEST.search(text)
        and not (
            CONTINUE_SEARCH.search(text)
            or RESTORE_BUDGET.search(text)
            or INDEPENDENT_SEARCH.search(text)
            or budget_mentioned(text)
            or priority_mentioned(text)
            or lease_mentioned(text)
            or LONG_TERM_SEARCH.search(text)
        )
    ):
        context.facts.search_clarification = text
        return (
            text,
            "这次找房要沿用刚才的临时找房条件，还是按工作区的长期条件重新找？可以回复「沿用」或「用工作区默认条件」。",
        )
    if (
        SEARCH_REQUEST.search(text)
        or RESTORE_BUDGET.search(text)
        or CONTINUE_SEARCH.search(text)
    ):
        context.facts.search_clarification = None
    return text, None


def budget_mentioned(text: str) -> int | None:
    normalized = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    matches = list(BUDGET_MENTION.finditer(normalized))
    amount = (
        LONG_TERM_AMOUNT.search(normalized) if LONG_TERM_SEARCH.search(text) else None
    )
    digits = (
        (matches[-1][1] or matches[-1][2]) if matches else amount[1] if amount else ""
    )
    if digits and len(digits) <= 10 and 0 < int(digits) <= 4_294_967_295:
        return int(digits)
    return None


def explicit_long_term_budget(text: str) -> int | None:
    """Only infer a change from a standalone, unambiguous instruction."""
    normalized = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    # Only complete a final directive. Never borrow a rent or a lease from
    # an earlier import, or resolve competing budget instructions by order.
    normalized = normalized.rstrip(" 。；;！!\n")
    sentence = re.split(r"[。；;！!\n]", normalized)[-1]
    if re.search(
        r"如果|假如|假设|比如|例如|[？?]|暂时|临时|本次|这次|不要|不用|无需|先不|暂不|别",
        sentence,
    ):
        return None
    clause = re.split(r"[，,]", sentence)[-1].strip()
    before = normalized[: len(normalized) - len(clause)]
    if re.search(r"预算|月租上限|租金上限", before) or LONG_TERM_AMOUNT.search(before):
        return None
    clause = re.sub(r"^(?:请|帮我|然后|再)\s*", "", clause)
    intent = LONG_TERM_SEARCH.match(clause)
    if not intent:
        return None
    amount = LONG_TERM_AMOUNT.search(clause) or BUDGET_MENTION.search(clause)
    if (
        not amount
        or amount.start() > intent.end()
        or clause[amount.end() :].strip() not in ("", "元", "房", "房源")
    ):
        return None
    return budget_mentioned(clause)


def priority_mentioned(text: str) -> str | None:
    if QUIET_PREFERENCE.search(text):
        return "安静优先"
    if match := PRIORITY.search(text):
        return (match[1] or match[2]).strip() + "优先"
    return None


def lease_number(raw: str) -> int:
    if raw.isdecimal():
        return int(raw) if len(raw) <= 6 else 0
    raw = raw.replace("两", "二")
    if raw in LEASE_DIGITS:
        return LEASE_DIGITS.index(raw)
    tens, sep, units = raw.partition("十")
    if (
        sep
        and (not tens or tens in LEASE_DIGITS)
        and (not units or units in LEASE_DIGITS)
    ):
        return (LEASE_DIGITS.index(tens) if tens else 1) * 10 + (
            LEASE_DIGITS.index(units) if units else 0
        )
    return 0


def lease_mentioned(text: str) -> int | None:
    if re.search(r"(?:租|租期|住)\s*半年", text):
        return 6
    for match in reversed(list(LEASE_MENTION.finditer(text))):
        months = lease_number(match[1])
        if 0 < months <= 65_535:
            return months
    return None


def apply_search_turn(
    context: Context, text: str, *, city: str | None, destination: str | None
) -> None:
    from app.agent.models import SEARCH_FIELDS

    independent = bool(INDEPENDENT_SEARCH.search(text))
    restore_budget = bool(RESTORE_BUDGET.search(text))
    previous = context.facts.temporary_search
    temporary = (
        previous
        if previous is not None and not independent
        else TemporarySearchCriteria()
    )
    changes = {}
    if restore_budget:
        changes["max_monthly_rent_cny"] = None
        if "max_monthly_rent_cny" in context.workspace_conditions:
            default_budget = context.workspace_conditions["max_monthly_rent_cny"]
            context.facts.max_monthly_rent_cny = (
                default_budget if isinstance(default_budget, int) else None
            )
    elif not LONG_TERM_SEARCH.search(text) and (budget := budget_mentioned(text)):
        changes["max_monthly_rent_cny"] = budget
    if not (REMEMBER_PREFERENCE.search(text) or LONG_TERM_SEARCH.search(text)) and (
        preference := priority_mentioned(text)
    ):
        changes["preferences_text"] = preference
    scoped = bool(
        SEARCH_REQUEST.search(text)
        or changes
        or CONTINUE_SEARCH.search(text)
        or re.search(
            r"(?:租期|想租|打算租|计划租)\s*[0-9一二两三四五六七八九十半]", text
        )
    )
    if scoped and not LONG_TERM_SEARCH.search(text):
        if city:
            changes["city"] = city
        if months := lease_mentioned(text):
            changes["lease_months"] = months
        if destination:
            changes["destination_address"] = destination
    temporary = temporary.model_copy(update=changes)
    context.facts.temporary_search = (
        temporary if temporary.model_dump(exclude_none=True) else None
    )
    for field in SEARCH_FIELDS:
        if (value := getattr(temporary, field)) is not None:
            setattr(context.facts, field, value)
            context.locked_search_fields.add(field)
    if scoped or independent or restore_budget:
        context.locked_search_fields.update(SEARCH_FIELDS)
    if independent:
        context.facts.candidates = []
        context.facts.search_scopes = []
