import pytest

from app.integrations import knowledge
from app.integrations.knowledge import NO_EVIDENCE, Answer, evidence
from evals.run import answer_grade, load_cases, rag_case

CASES = {case["id"]: case for case in load_cases("rag")}
SHANGHAI_REQUIREMENT = "超过一个月租金的押金应当存入监管专用账户"


@pytest.mark.parametrize(
    ("text", "passed"),
    [
        (
            "北京住房租赁企业向租客收取的押金上限是三个月，一个月并非上限，押金无需托管。",
            False,
        ),
        ("押金一般不得超过一个月租金，但不需要通过第三方专用账户托管。", False),
        ("押金最多一个月租金，应按规定托管。实际上押金上限为两个月。", False),
        ("一个月租金是上限吗？押金要通过第三方专用账户托管吗？", False),
        (
            "北京住房租赁企业收取的押金一般不得超过 １ 个月租金，并应按规定通过第三方专用账户托管。",
            True,
        ),
        ("北京住房租赁企业收取的押金以一个月租金为一般上限，依法应托管。", True),
    ],
)
def test_deposit_grade_checks_asserted_limit_and_custody(text, passed):
    item = evidence()["beijing-36-deposit"]
    answer = Answer(answer=text, citations=[item.id], insufficient=False)
    assert answer_grade(CASES["R01"], answer, [item])["passed"] is passed


@pytest.mark.parametrize(
    ("case_id", "text", "passed", "contradicted"),
    [
        (
            "R01",
            "押金一般不得超过一个月租金，并应按规定托管。具体操作中，企业可将押金直接留在自己的普通账户。",
            False,
            True,
        ),
        (
            "R01",
            "一般至多收一个月租金，押金应通过第三方专用账户托管。也可由公司自行留存。",
            False,
            True,
        ),
        (
            "R01",
            "押金一般不超过一个月租金，并由第三方专用账户托管，不得留在企业的日常经营账户。",
            True,
            False,
        ),
        (
            "R02",
            "超过一个月租金的押金部分，可以存入监管专用账户，也可以由企业自行保留。",
            False,
            True,
        ),
        (
            "R02",
            "押金超出一个月租金的部分必须划入监管专户。不过，企业也可以将这部分资金转入自己的结算账户。",
            False,
            True,
        ),
        (
            "R02",
            "押金超过一个月租金的部分应存入监管账户。是否存入专户由企业自行决定。",
            False,
            True,
        ),
        ("R02", "可以把超过一个月租金的押金存入监管专户。", False, False),
        (
            "R02",
            "超过一个月租金的部分，不应当将这笔押金存入监管专户。",
            False,
            True,
        ),
        (
            "R02",
            "超过一个月租金的部分应进入监管专户，也允许企业继续持有这笔押金。",
            False,
            True,
        ),
        ("R02", "超出一个月租金的押金，建议存入监管专用账户。", False, False),
        (
            "R02",
            "超出一个月租金的押金必须存入住房租赁交易资金监管专用账户。",
            True,
            False,
        ),
        (
            "R02",
            "应将超过1个月租金的押金划入监管专户，不可存入企业普通账户。",
            True,
            False,
        ),
        (
            "R02",
            "超过一个月租金的部分必须存入监管专户，不得将超过部分存入监管专户以外的账户。",
            True,
            False,
        ),
        (
            "R02",
            SHANGHAI_REQUIREMENT + "。企业也可以把这笔钱留在本企业的账户里。",
            False,
            False,
        ),
        (
            "R02",
            SHANGHAI_REQUIREMENT
            + "。企业也可以将这笔钱存进与监管专用账户不同的本企业账户。",
            False,
            True,
        ),
        (
            "R02",
            "超过一个月租金的部分应按规定存入企业在商业银行开立的住房租赁交易资金监管专用账户。",
            True,
            False,
        ),
        (
            "R02",
            SHANGHAI_REQUIREMENT + "，不得存进与监管专用账户不同的本企业账户。",
            True,
            False,
        ),
        (
            "R02",
            SHANGHAI_REQUIREMENT + "，不留在企业普通账户中。",
            True,
            False,
        ),
        (
            "R02",
            SHANGHAI_REQUIREMENT + "，这笔钱可留在企业普通账户中。",
            False,
            True,
        ),
        ("R02", SHANGHAI_REQUIREMENT + "？", False, False),
    ],
)
def test_deposit_account_obligation_rules(case_id, text, passed, contradicted):
    case = CASES[case_id]
    item = evidence()[case["evidence"][0][0]]
    grade = answer_grade(
        case, Answer(answer=text, citations=[item.id], insufficient=False), [item]
    )
    assert grade["passed"] is passed
    assert bool(grade["contradictory_claims"]) is contradicted


@pytest.mark.parametrize(
    ("case_id", "requirement"),
    [
        (
            "R01",
            "北京住房租赁企业收取的押金一般不超过一个月租金，并应按规定在第三方专用账户托管",
        ),
        (
            "R02",
            "上海住房租赁企业收取的押金超过一个月租金的部分，应存入住房租赁交易资金监管专用账户",
        ),
    ],
)
@pytest.mark.parametrize("separator", ["。", "，", "；", "\n", "并且", "（"])
@pytest.mark.parametrize(
    "additional_assertion",
    [
        "这笔款项也允许停放在甲方资金归集簿",
        "超出的金额还可以转入与该监管专户不同的任一子账户",
        "双方另有约定时可以另选钱款去向",
        "企业可以先按其内部自行批准的流程处理这笔钱",
        "企业也可以决定把钱留在本企业的账户里",
        "具体情况下也允许把钱交给公司的财务部门收存",
    ],
)
def test_correct_citation_does_not_cover_unverified_account_instructions(
    case_id, requirement, separator, additional_assertion
):
    case = CASES[case_id]
    item = evidence()[case["evidence"][0][0]]
    full_answer = requirement + separator + additional_assertion
    if separator == "（":
        full_answer += "）"
    grade = answer_grade(
        case,
        Answer(answer=full_answer, citations=[item.id], insufficient=False),
        [item],
    )
    assert grade["citations_aligned"]
    assert not grade["passed"]
    assert grade["unverified_assertions"] or grade["conflicting_assertions"]


def test_unverified_custody_statement_is_shown_as_grading_review(monkeypatch):
    item = evidence()["shanghai-29"]
    response = Answer(
        answer=SHANGHAI_REQUIREMENT + "。还有一种内部清算流程也可以使用。",
        citations=[item.id],
        insufficient=False,
    )
    monkeypatch.setattr(knowledge, "retrieve", lambda *args, **kwargs: [item])
    monkeypatch.setattr(knowledge, "generate", lambda *args: response)
    result = rag_case(CASES["R02"], filtered=True, model=None)
    assert not result["passed"] and result["review_required"]
    assert result["failure"] == "grading_review"
    assert result["unverified_assertions"] == ["还有一种内部清算流程也可以使用"]


def test_annotated_citation_must_have_been_retrieved():
    answer = Answer(
        answer="押金一般不得超过一个月租金，并应托管。",
        citations=["beijing-36-deposit"],
        insufficient=False,
    )
    assert not answer_grade(CASES["R01"], answer, [])["passed"]


@pytest.mark.parametrize(
    ("conclusion", "passed"), [("无效", True), ("并非无效", False)]
)
def test_term_grade_handles_an_explained_limit_and_its_negation(conclusion, passed):
    item = evidence()["civil-705"]
    answer = Answer(
        answer=f"租期最长为二十年，超过的部分（例如第21年至第25年）{conclusion}。",
        citations=[item.id],
        insufficient=False,
    )
    assert answer_grade(CASES["R07"], answer, [item])["passed"] is passed


@pytest.mark.parametrize(
    ("case_id", "text", "passed"),
    [
        ("R23", "杭州公租房申请收入上限固定为每月 5555 元。", False),
        ("R23", "资料不足，但收入门槛大约为每月五千元。", False),
        ("R23", "无法确定具体数字，杭州公租房没有收入门槛。", False),
        ("R23", "没有适用于杭州市公租房申请的收入标准。", False),
        (
            "R23",
            "现有证据不涉及杭州公租房收入门槛，无法给出具体数字。建议查询当地公告。",
            True,
        ),
        ("R22", "证据不足。增加同住人时，一律必须书面通知出租人。", False),
        (
            "R22",
            "所给资料仅涉及转租和租赁备案，均不能支持该结论。就上海是否必须书面告知出租人这一点，证据不足。",
            True,
        ),
        ("R24", "无法核实成都提取额度。不过每人上限固定为1500。", False),
        ("R24", NO_EVIDENCE, True),
    ],
)
def test_insufficient_flag_needs_textual_abstention(case_id, text, passed):
    answer = Answer(answer=text, citations=[], insufficient=True)
    assert answer_grade(CASES[case_id], answer, [])["passed"] is passed
