import re
from pathlib import Path

from app.agent import context
from app.agent.tool_registry import TOOL_REGISTRY

GLOSSARY = Path(__file__).resolve().parents[2] / "GLOSSARY.md"

# These terms depend on context or occur inside accepted terms such as 候选房源、
# 看房日程, 月度已知总费用 and 上下文预算. Leave their use to editorial review.
CONTEXT_DEPENDENT_TERMS = {
    "对话",
    "插件",
    "渠道",
    "爬虫",
    "登录态",
    "预算",
    "候选",
    "房源",
    "待确认",
    "总费用",
    "路线",
    "日程",
    "行程",
    "间隔时间",
    "房态",
    "知识库",
}


def test_system_prompts_and_tool_metadata_follow_glossary():
    avoid_lines = re.findall(
        r"^_Avoid_:[ \t]*(.+)$", GLOSSARY.read_text(encoding="utf-8"), re.MULTILINE
    )
    banned_terms = {
        term.strip()
        for line in avoid_lines
        for term in line.split("、")
        if term.strip()
    } - CONTEXT_DEPENDENT_TERMS
    assert banned_terms, "GLOSSARY.md 中未读取到 _Avoid_ 术语"

    prompts = {
        f"context.{name}": value
        for name, value in vars(context).items()
        if isinstance(value, str)
        and (name == "SYSTEM" or name.endswith(("_SYSTEM", "_GUIDANCE")))
    }
    assert prompts and TOOL_REGISTRY
    model_text = prompts | {
        f"{name}.{field}": getattr(spec, field)
        for name, spec in TOOL_REGISTRY.items()
        for field in ("label", "description")
    }
    violations = []
    for term in sorted(banned_terms):
        pattern = re.escape(term)
        if term.isascii():
            pattern = rf"(?<![\w-]){pattern}(?![\w-])"
        for location, value in model_text.items():
            if re.search(pattern, value, re.ASCII):
                violations.append(f"{location} 使用了术语 {term!r}")

    assert not violations, "\n".join(violations)
