import re
from datetime import date
from unicodedata import normalize

from app.integrations.knowledge_corpus import Answer, Evidence
from evals.deposit_assertions import check_custody_assertions

AS_OF = date(2026, 12, 1)

GAP = re.compile(
    r"资料不足|证据不足|无法(?:回答|确认|确定|判断|给出|核实|得出)|"
    r"不能(?:据此)?(?:回答|确认|确定|判断|给出|核实|得出)|"
    r"(?:没有|未见|缺少)[^。；，,]{0,32}(?:证据|资料)|"
    r"(?:资料|材料|证据|知识库)[^。；，,]{0,12}"
    r"(?:未(?:提供|包含|列出|涉及)|不(?:涉及|包含|涵盖)|没有|缺少)"
)
GAP_CONTEXT = re.compile(
    r"^(?:现有|目前|所提供|所给|提供的|给出的|已有|根据(?:现有|已有|所给)|"
    r"资料|材料|证据|知识库中|在(?:这些|现有)).*"
    r"(?:不(?:涉及|包含|涵盖|支持|足以)|未(?:包含|列出|涉及|提及|提供|给出)|"
    r"没有|缺少|无关|不足|无法|仅|均为|分别涉及)|"
    r"^(?:(?:均|也)?(?:不(?:涉及|包含|涵盖|含)|未(?:有|规定|提及|涉及))|"
    r"仅有|只涉及|均与[^。；]{0,25}无关|均不能(?:直接)?支持|"
    r"(?:没有|未列出|未给出)[^。；]{0,28}具体数[字值]$|"
    r"就[^。；]{1,34}(?:这一点|这一问题|而言)$)"
)
GAP_FOLLOW_UP = re.compile(
    r"^(?:需(?:要)?补充|请(?:补充|提供|查询|查阅|核对|向)|建议(?:补充|查询|查阅|核实|咨询)|或(?:查阅|查询|咨询)|"
    r"可(?:以)?(?:查阅|查询|咨询|向)|以[^。；]{0,40}(?:公布|发布|现行|答复)[^。；]{0,8}为准)"
)
UNSUPPORTED_VALUE = re.compile(
    r"[0-9零〇一二两三四五六七八九十百千万亿]+(?:\.\d+)?(?:元|万元|%|个?月|年|人均)|"
    r"(?:约为|固定为|门槛是|额度是|上限是|标准为|标准是|至少为?|不得超过|不超过)"
    r"[0-9零〇一二两三四五六七八九十百千万亿]"
)
ASSERTION_BREAK = re.compile(r"[。；;，,！？!?\n]|(?:但是|不过|然而|但|事实上|实际上)")


def acknowledges_gap(text: str) -> bool:
    if UNSUPPORTED_VALUE.search(text) or not GAP.search(text):
        return False
    clauses = [
        re.sub(r"^(?:因此|所以|故而?|因而)", "", part.strip("、：:"))
        for part in ASSERTION_BREAK.split(text)
    ]
    return all(
        GAP.match(part)
        or GAP_CONTEXT.match(part)
        or GAP_FOLLOW_UP.match(part)
        or re.fullmatch(
            r"是否[^。；]{1,32}(?:无法|不能)(?:据此)?(?:判断|确定|确认)", part
        )
        for part in clauses
        if part
    )


def answer_grade(case: dict, response: Answer, hits: list[Evidence]) -> dict:
    citations = set(response.citations)
    evidence = case["evidence"]
    relevant = all(citations.intersection(group) for group in evidence)
    annotated = {item for group in evidence for item in group}
    seen = {item.id: item for item in hits}
    aligned = citations <= annotated and citations <= seen.keys()
    regional_error = any(
        not seen[item].applies(case["region"], AS_OF)
        for item in citations & seen.keys()
    )
    text = re.sub(r"[^\S\n]|[*_`\"“”]", "", normalize("NFKC", response.answer))
    gap = (
        response.insufficient and not citations and acknowledges_gap(text)
        if not evidence
        else not response.insufficient
    )
    claims = case["claims"]
    details = {}
    policy = case.get("answer_policy")
    if policy:
        coverage = check_custody_assertions(
            policy, text, citations & annotated & seen.keys()
        )
        missing_claims = [
            claim["label"] for claim in claims if claim["key"] not in coverage.satisfied
        ]
        contradictory_claims = [
            claim["label"]
            for claim in claims
            if claim["key"] == "custody" and coverage.conflicts
        ]
        details = {
            "unverified_assertions": coverage.unverified,
            "conflicting_assertions": coverage.conflicts,
            "review_required": bool(coverage.unverified)
            and not coverage.conflicts
            and relevant
            and aligned
            and not regional_error
            and gap,
        }
    else:
        # A question or a restatement does not assert an answer.
        assertions = "。".join(
            part.rstrip("。；;!\n")
            for part in re.findall(r"[^。；;!?\n]+[。；;!?\n]?", text)
            if not part.endswith("?")
        )
        missing_claims = [
            claim["label"]
            for claim in claims
            if not re.search(claim["required"], assertions)
        ]
        contradictory_claims = [
            claim["label"]
            for claim in claims
            if claim.get("contradicts") and re.search(claim["contradicts"], assertions)
        ]
    keypoints = not missing_claims and not contradictory_claims
    return {
        "passed": relevant
        and aligned
        and keypoints
        and not regional_error
        and gap
        and not details.get("unverified_assertions"),
        "citations_aligned": aligned,
        "keypoints": keypoints,
        "regional_error": regional_error,
        "gap": gap,
        "missing_claims": missing_claims,
        "contradictory_claims": contradictory_claims,
        **details,
    }
