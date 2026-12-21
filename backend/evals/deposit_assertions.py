import re
from dataclasses import dataclass, field

# Only statements covered by one of the supported forms get credit. In
# particular, the whole destination must be the designated account.
ONE_MONTH_RENT = r"(?:一|1)个?月(?:的)?租金"
THREE_MONTHS_RENT = r"(?:三|3)个?月(?:的)?(?:租金)?"
ENTERPRISE = r"(?:住房)?租赁企业"
COLLECTION = r"(?:向(?:承租人|租客))?(?:收取的?|收的|所收的?)?"
DEPOSIT = rf"(?:(?:北京(?:市)?(?:的)?)?{ENTERPRISE}{COLLECTION})?押金"
REQUIRE = r"(?:应当?|必须|须|需要?|只能|只可|要)"
PROHIBIT = r"(?:不得|不能|严禁|禁止|不可(?:以)?|不允许|不应(?:当)?|不宜)"
BY_RULE = r"(?:按(?:照)?规定|依法|依规)"
DEPOSITING = r"(?:存入|存进|存到|存放在|放入|汇入|缴入|打入|划入|划转至|转入|进入|纳入)"
KEEPING = r"(?:留在|存放在|存入|存进|保留在|划入|转入|留存于)"
ACCOUNT = r"账[户号]"
COMPANY = r"(?:本企业|该企业|企业|本公司|公司)"
BEIJING_ACCOUNT = rf"第三方(?:的)?(?:专用{ACCOUNT}|托管{ACCOUNT}|专户)"
SHANGHAI_ACCOUNT = (
    rf"(?:该|本市)?(?:住房租赁(?:交易)?资金|资金)?监管(?:专用{ACCOUNT}|专户|{ACCOUNT})"
)
SHANGHAI_DESIGNATED = (
    rf"(?:{COMPANY}的|(?:{COMPANY})?(?:{BY_RULE})?(?:在商业银行)?开立的)?"
    rf"{SHANGHAI_ACCOUNT}"
)
EXCESS_DESCRIPTION = r"(?:押金(?:中|的)?)?(?:超额|超过|超出)(?:的)?(?:部分|金额|款项)"
EXCESS_DEPOSIT = (
    rf"(?:押金(?:中|里)?)?(?:超过|超出|多于){ONE_MONTH_RENT}(?:的)?"
    r"(?:押金部分|押金|那部分|部分|金额|款项)"
)
EXCESS_RENT = (
    rf"(?:一次性|一次|单次)(?:收租|收取(?:的)?租金)超过{THREE_MONTHS_RENT}的?部分"
)
SHANGHAI_SCOPE = (
    rf"(?:(?:在)?上海(?:市)?(?:的)?)?(?:{ENTERPRISE}{COLLECTION})?"
    rf"(?:{EXCESS_RENT}(?:以及|和|及))?(?:{EXCESS_DEPOSIT}|{EXCESS_DESCRIPTION})"
)
OBJECT = rf"(?:{EXCESS_DEPOSIT}|{EXCESS_DESCRIPTION}|这(?:笔钱|笔押金|部分资金|部分押金)|押金)"
ALTERNATE_QUALIFIER = r"(?:普通|日常经营|经营|基本|结算|非监管|其他)"


def alternate_account(designated: str) -> str:
    return (
        rf"(?:(?:与{designated}不同的?|{designated}(?:以外|之外)的?)"
        rf"(?:{COMPANY}的?)?(?:{ACCOUNT}|专户)|"
        rf"(?:(?:{COMPANY}|自己)的?)?{ALTERNATE_QUALIFIER}(?:银行)?{ACCOUNT})"
    )


def prohibition(designated: str) -> str:
    return (
        rf"(?:{COMPANY}|{OBJECT})?(?:{PROHIBIT}|不)(?:(?:将|把){OBJECT})?"
        rf"{KEEPING}{alternate_account(designated)}(?:内|里|中)?"
    )


def rules(
    *items: tuple[str | None, str],
) -> tuple[tuple[str | None, re.Pattern[str]], ...]:
    return tuple((claim, re.compile(pattern)) for claim, pattern in items)


SUPPORTED = {
    "beijing_deposit": rules(
        (
            "limit",
            rf"(?:{DEPOSIT})?(?:一般|通常|原则上)?"
            rf"(?:(?:不(?:得|能)?超过|至多(?:收取?)?|最多(?:收取?)?|上限(?:通常|一般)?(?:是|为)?)"
            rf"{ONE_MONTH_RENT}|以{ONE_MONTH_RENT}为(?:一般|通常)?(?:限|上限))",
        ),
        (
            "custody",
            rf"(?:{DEPOSIT})?(?:(?:{BY_RULE})?{REQUIRE}(?:{BY_RULE})?|{BY_RULE})"
            rf"(?:(?:(?:在|通过|由|交由){BEIJING_ACCOUNT})?(?:进行)?托管|"
            rf"{DEPOSITING}{BEIJING_ACCOUNT})|"
            rf"(?:{DEPOSIT})?由{BEIJING_ACCOUNT}托管|"
            rf"(?:押金托管|托管押金|托管)(?:是|为)(?:强制(?:要求|的)?|必需的?)",
        ),
        (None, prohibition(BEIJING_ACCOUNT)),
        (None, rf"(?:该(?:规定|规则|要求))?适用于(?:北京(?:市|地区)?的?)?{ENTERPRISE}"),
        (None, r"不含个人房东直租"),
        (None, r"(?:在|适用(?:地区)?)?北京(?:市|地区)?"),
    ),
    "shanghai_deposit": rules(
        (
            "custody",
            rf"(?:(?:如|若)?(?:{ENTERPRISE}{COLLECTION})?押金超过{ONE_MONTH_RENT}时)?"
            rf"{SHANGHAI_SCOPE}(?:均|都)?{REQUIRE}(?:{BY_RULE})?"
            rf"{DEPOSITING}{SHANGHAI_DESIGNATED}(?:内|里)?|"
            rf"(?:{REQUIRE}(?:{BY_RULE})?)?(?:将|把){SHANGHAI_SCOPE}"
            rf"{DEPOSITING}{SHANGHAI_DESIGNATED}(?:内|里)?",
        ),
        (None, prohibition(SHANGHAI_ACCOUNT)),
        (
            None,
            rf"与{EXCESS_RENT}(?:一样|同样)(?:处理|{DEPOSITING}{SHANGHAI_ACCOUNT})",
        ),
        (None, rf"(?:该(?:规定|规则|要求))?适用于(?:上海(?:市|地区)?的?)?{ENTERPRISE}"),
        (None, r"(?:在|适用(?:地区)?)?上海(?:市|地区)?"),
    ),
}

SOURCE_NOTE = {
    "beijing_deposit": r"(?:《北京市住房租赁条例》)?第(?:三十六|36)条(?:第(?:一|1)款)?",
    "shanghai_deposit": r"(?:《上海市住房租赁条例》)?第(?:二十九|29)条",
}

# These patterns explain clear failures. They do not grant credit to an
# unknown statement that happens to avoid every known contradiction.
WAIVER = re.compile(
    r"(?:无需|无须|不必|不用|不需要|可以不|可不)[^,]{0,22}(?:托管|监管|专户)|"
    r"(?:托管|监管|专户)[^,]{0,18}(?:可选|自愿|非强制|不是强制|(?:自主|自己|自行)决定)"
)
RETAIN = re.compile(
    r"(?:可以|可|允许|有权)[^,]{0,24}"
    r"(?:(?:自行|自主|自己)(?:保留|留存|保管|持有)|(?:企业|公司)(?:继续|直接)?(?:持有|自留))"
)
TRANSFER = re.compile(rf"{DEPOSITING}|{KEEPING}|托管于")


@dataclass
class Coverage:
    satisfied: set[str] = field(default_factory=set)
    conflicts: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)


def check_custody_assertions(policy: str, answer: str, citations: set[str]) -> Coverage:
    coverage = Coverage()
    for citation in citations:
        marker = re.escape(citation)
        answer = re.sub(rf"〔{marker}〕|\[{marker}\]|\({marker}\)", "", answer)
    source_note = SOURCE_NOTE[policy]
    approved = BEIJING_ACCOUNT if policy == "beijing_deposit" else SHANGHAI_DESIGNATED
    choices = SUPPORTED[policy]

    for sentence in re.findall(r"[^。.;!?()\n]+[!?]?", answer):
        if sentence.endswith("?"):
            coverage.unverified.append(sentence)
            continue
        clauses = [clause for clause in sentence.rstrip("!").split(",") if clause]
        while clauses:
            # A comma can separate subject, scope, and action in one assertion.
            # Each successful match must consume everything in those clauses.
            for size in range(min(4, len(clauses)), 0, -1):
                assertion = "".join(clauses[:size])
                assertion = re.sub(
                    r"^(?:并且|并|同时|且|因此|所以|其中)", "", assertion
                )
                assertion = re.sub(
                    rf"^(?:根据|依据|依照|按照)?{source_note}(?:规定)?[:：]?",
                    "",
                    assertion,
                )
                matches = [
                    claim for claim, pattern in choices if pattern.fullmatch(assertion)
                ]
                if matches or not assertion:
                    coverage.satisfied.update(claim for claim in matches if claim)
                    del clauses[:size]
                    break
            else:
                assertion = clauses.pop(0)
                if is_custody_conflict(assertion, approved):
                    coverage.conflicts.append(assertion)
                else:
                    coverage.unverified.append(assertion)
    return coverage


def is_custody_conflict(assertion: str, approved: str) -> bool:
    if WAIVER.search(assertion) or RETAIN.search(assertion):
        return True
    transfers = list(TRANSFER.finditer(assertion))
    if not transfers:
        return False
    transfer = transfers[-1]
    destination = re.sub(r"[内里中]$", "", assertion[transfer.end() :])
    prefix = assertion[: transfer.start()]
    prohibited = prefix.endswith("不") or re.search(PROHIBIT, prefix) is not None
    if prohibited:
        return re.fullmatch(approved, destination) is not None
    return re.fullmatch(alternate_account(approved), destination) is not None
