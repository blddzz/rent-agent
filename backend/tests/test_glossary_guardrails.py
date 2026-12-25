import re

from app.agent import context
from app.agent.tool_registry import TOOL_REGISTRY


def test_system_prompts_and_tool_metadata_use_consistent_terms():
    banned_terms = {
        "Auth Session",
        "Chunk",
        "Pending",
        "Project",
        "Prompt 模板",
        "Provider",
        "Thread",
        "Token 限制",
        "一次授权",
        "一键撤销",
        "一问一答",
        "上下架状态",
        "中途插话",
        "临时记忆",
        "人工修改",
        "价格异常",
        "任务插队",
        "会话记忆",
        "修改审批结果",
        "修正记录",
        "假数据",
        "偏好档案",
        "全部回滚",
        "全部批准",
        "全部授权",
        "单次推理",
        "历史审批卡",
        "取消审批",
        "回滚工作区",
        "外部候选",
        "外部房源",
        "官方知识库",
        "审批消息",
        "工作区记忆",
        "待确认任务",
        "待确认房源",
        "待确认操作",
        "待确认日程",
        "执行日志",
        "批量约看",
        "找房计划",
        "找房项目",
        "拉黑房源",
        "撤销本轮",
        "收藏房源",
        "永久排除",
        "测试房源",
        "看房计划",
        "知识切片",
        "短期档案",
        "确认已完成",
        "私有知识库",
        "窗口上限",
        "结束会话",
        "缓冲期",
        "编辑审批卡",
        "自动审批",
        "认证会话",
        "记忆摘要",
        "调用栈",
        "跳过审批",
        "通勤时间",
        "重置会话",
        "预估月租",
    }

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
