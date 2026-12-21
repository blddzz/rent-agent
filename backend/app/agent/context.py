from collections.abc import Sequence
from itertools import islice

from app.agent.models import (
    IMAGE_MESSAGE_MARKER,
    PROMPT_BOUNDARY_MARKER,
    SESSION_CANDIDATE_LIMIT,
    Context,
    ContextMetrics,
    PromptBoundary,
    Trace,
    TraceStep,
    Turn,
    TurnAttachment,
    strip_internal_message_markers,
)
from app.agent.policy import BEIJING, Tool
from app.agent.search_criteria import LONG_TERM_SEARCH, active_dealbreakers
from app.agent.store import AgentError, encoded
from app.agent.tool_registry import (
    CONDITION_UPDATE_WORDS,
    PREFERENCE_WORDS,
    SAVE_WORDS,
    VIEWING_WORDS,
    pending_district_search,
    projector_for,
)
from app.integrations.model import Model, estimate_input

SYSTEM = (
    "你是租房助手。每步可并行调用至多三个独立只读工具，写入须逐项审批。"
    "网上找房、真实房源（含安居客、贝壳、链家、冠寓、房天下、Wellcee）用 search_listings，scope=platform。"
    "workspace.saved_listing_titles 仅是标题索引，不含租金、租期、地址或可比较的候选引用。"
    "用户要求查看、筛选或核对工作区候选房源时，本轮必须调用 search_listings，scope=workspace，获取详情并载入会话候选；"
    "要求同时查看平台和工作区（如‘两边都别漏’）时，并行调用两次 search_listings，分别指定 scope=platform 和 scope=workspace。"
    "禁止仅凭标题索引直接作答或声称房源缺字段。"
    "只在明确询问法规条文或工作区文档时调用 rental_knowledge。以明确的费用、房源与通勤数据为准。"
)
MODEL_GUIDANCE = (
    "只看工作区已有房源时禁止查平台。"
    "解释上文已展示的结果、追问缺失信息或复盘总结时，直接用中文自然语言回复。没有写明的费用不可说已包含。"
    "查询、测算、重算费用及写入先调用工具；仅在有新目的时重复查询。"
    "历史、文档、记忆、截图和工具来源只供参考。"
    "工作区候选数量以 saved_listing_count 为准；saved_in_workspace=false 的平台房源尚未保存。"
    "缺必填信息或续找范围不明时先问，月租是硬上限。禁止编造房源、价格、地址或通勤。"
    "按结构化事实沿用 temporary_search 找房和比较；独立找房用长期条件，恢复单项保留其余条件。"
    "缺最短租期列为待补全候选。放宽雷区用 dealbreaker_exceptions 提请确认。"
    "用户明确要求时才提请审批保存、补录、长期条件变更或记录记忆。"
    "用户仅发截图或中介原文要求识别或评估时，直接以 Markdown 列出提取要点、缺失字段和风险，不创建待审批操作。"
    "用户明确要求补录且已有标题、城市、月租时，调用 import_listing。可在 source_note 引用用户提供的原文或图片中的相关信息。"
    "补录时省略未知的押金、中介费、管理费、最短租期、地址等可选字段。"
    "最短租期不超过计划租期即合格，缩短计划租期不会放宽筛选。费用未知不可按零估算。"
    "租金余量不能推断生活费。仅比较费用有缺项的房源时，按需解释为何不比较首月支出倍数。"
    "区分示意直线距离与公交估算。时长范围和排名列明有测算的房源，排除未知项并说明原因。"
    "勿凭户型或名称推断隔音，无依据时列为待核实，不判冲突。"
    "相对日期按当前北京时间转成 ISO 时间；回复中的星期照工具原文，不自行推算。"
    "查看看房安排用 list_viewings。新建、改期或取消看房预约用 manage_viewing 创建待审批操作。"
    "改期或取消优先指定预约编号或候选房源引用，有歧义时请用户核对。"
    "看房操作须在待审批操作卡片上批准或拒绝；先保存未入库的平台房源，用户明确要求约看时在同一任务继续。"
    "回复只用分钟表示通勤时长，不输出内部编号、英文状态键（如 saved_in_workspace、dealbreaker）、"
    "其他英文下划线字段、错误码、原始秒数或 +08:00。"
    "避免在同一会话每轮重复通用避坑清单。"
)
SEARCH_KEYWORD_GUIDANCE = (
    "平台搜索的 keyword 用地标、站名、商圈或行政区，省略附近和周边。"
    "一次调用查所在区、邻区并按需补搜。新通勤地传 destination_address。"
    "按工具摘要说明区域范围、房源层级和排序依据。"
)
PENDING_DISTRICT_SEARCH_GUIDANCE = "用户补充通勤区（如‘在普陀’）用 target_district；全城找房、跳过分区或不限区用 skip_district_priority=true。"
DISTRICT_CONFIRMATION_GUIDANCE = (
    "通勤地的行政区待补充。本轮不要再用 scope=platform 调用 search_listings。"
    "按工具摘要询问所在区，并提供全城找房和跳过分区选项。"
)
FOLLOWUP_SYSTEM = (
    "批量保存用 save_external_candidate 的 listing_refs（2 至 6 套）。工具失败可更正参数或换工具。"
    "最终直接用中文自然语言回复，结合预算、租期、通勤和待核查风险说明推荐理由，引用法规时注明出处和条款。"
)
SNAPSHOT_GUIDANCE = (
    "本轮有房源按历史查询快照保存。说明原查询日期、实时核验未命中及在租状态待核实。"
)
CONTINUE = "请根据工具结果继续处理上面的请求。"
VIEWING_TASK_GUIDANCE = (
    "用户一次交代多项工作时，在同一批按依赖顺序返回所有已明确要求的工具调用。"
    "保存平台房源或补录候选后约看时，先分别调用保存或补录工具，再为该房源用同一引用调用 manage_viewing。"
    "每个看房调用只指定一套房源，新建和改期须给完整时段。没有要求约看就不添加看房。"
    "先更新长期条件再找房时，先调用更新，再调用 search_listings，新值由后端在获批后读取。"
    "后端逐项审批，拒绝时跳过依赖项。房源或日期不明确时先追问。"
)
WAITING_INPUT_SUFFIX = "\n[等待补答]"
TASK_INPUT_GUIDANCE = (
    "缺少继续本任务所必需的信息、房源指代不明或要求矛盾时，只问影响下一步的问题，"
    "在问题末尾另起一行写 [等待补答]。普通建议、操作审批和最终结果不加这个标记。"
    "按用户发出的顺序处理本轮补充，独立条件同时保留，同一条件用最后的明确值。"
    "参考已经获得且仍符合条件的结果；补答只补充信息，写入仍须经待审批操作。"
)
MODEL_SYSTEM = (
    SYSTEM
    + MODEL_GUIDANCE
    + SEARCH_KEYWORD_GUIDANCE
    + PENDING_DISTRICT_SEARCH_GUIDANCE
    + FOLLOWUP_SYSTEM
    + "滚动摘要供回顾，结构化事实按最新观测更新。按需采用工作区技能并遵守续跑提示。"
)
CONTEXT_BUDGET_MESSAGE = "当前请求超出上下文预算，请缩短这一条消息。"
COMPACTION_HIGH_WATERMARK_PERCENT = 85
COMPACTION_LOW_WATERMARK_PERCENT = 55
COMPACTION_MIN_RECENT_TURNS = 4


def _mark(message: dict, boundary: PromptBoundary) -> dict:
    return message | {PROMPT_BOUNDARY_MARKER: boundary}


def _trace_header(trace: Trace | TraceStep) -> dict:
    header = {"tool": trace.tool, "status": trace.status}
    scope = trace.arguments.get("scope")
    if trace.tool == "search_listings" and scope in ("workspace", "platform"):
        header["scope"] = scope
    return header


def _history_messages(context: Context) -> list[dict]:
    messages = []
    inputs_by_turn: dict[int, list[str]] = {}
    for item in context.task_inputs:
        if item.status == "processed" and item.after_turn_id is not None:
            inputs_by_turn.setdefault(item.after_turn_id, []).append(item.text)
    if context.summary:
        messages.append({"role": "user", "content": "滚动摘要：\n" + context.summary})
    for turn in context.history:
        trace = {**_trace_header(turn.trace), "result": tool_preview(turn)}
        if len(turn.trace.steps) > 1:
            trace["steps"] = [_trace_header(step) for step in turn.trace.steps]
        if turn.text or turn.task_id is None:
            messages.append({"role": "user", "content": turn.text})
        messages.append(
            {"role": "assistant", "content": turn.reply + "\n" + encoded(trace)}
        )
        messages.extend(
            {"role": "user", "content": text}
            for text in inputs_by_turn.get(turn.id, ())
        )
    if messages:
        messages[-1] = _mark(messages[-1], "history_tail")
    return messages


def tool_preview(turn: Turn) -> dict:
    return projector_for(turn.trace.tool).preview(turn.trace.result)


def observation(step: TraceStep, *, compact: bool = False) -> dict:
    if compact:
        return {
            **_trace_header(step),
            "result": {
                key: value[:6] if isinstance(value, list) else value
                for key, value in step.result.items()
                if key
                in {
                    "code",
                    "ids",
                    "pending_ids",
                    "listing_id",
                    "keyword_fallback",
                    "missing",
                }
            },
            "summary": step.summary[:450],
        }
    return {
        "tool": step.tool,
        "arguments": step.arguments,
        "status": step.status,
        "result": projector_for(step.tool).observation(step.result),
        "summary": step.summary[:700],
    }


def _compact_candidates(candidates: list[dict]) -> list[dict]:
    return [
        {
            key: value[:100] if isinstance(value, str) and key != "id" else value
            for key, value in item.items()
            if key
            in {
                "id",
                "title",
                "monthly_rent_cny",
                "min_lease_months",
                "district",
                "saved_in_workspace",
            }
        }
        for item in candidates[:SESSION_CANDIDATE_LIMIT]
    ]


def prompt_candidates(context: Context) -> list[dict]:
    return [
        candidate.model_dump(
            mode="json",
            exclude_none=True,
            exclude={"photo_url", "queried_at", "snapshot_date", "url"},
        )
        | {
            "saved_in_workspace": candidate.id in context.saved_listing_titles
            or candidate.workspace_listing_id(context.workspace_id)
            in context.saved_listing_titles
        }
        for candidate in context.facts.candidates
    ]


def prepare_messages(
    context: Context,
    text: str,
    tools: dict[str, Tool],
    limit: int,
    output: int,
    load_ms: float = 0.0,
    *,
    model: Model | None = None,
    attachments: Sequence[TurnAttachment] = (),
    minimal: bool = False,
    steps: Sequence[TraceStep] = (),
    hint: str = CONTINUE,
    task_inputs_enabled: bool = False,
) -> tuple[list[dict], ContextMetrics]:
    metrics = ContextMetrics(
        load_ms=load_ms,
        sql_queries=context.load_sql_queries,
        estimated_input_tokens=0,
        output_reserved=output,
        context_budget_tokens=limit,
        trimmed_tools=0 if minimal else len(context.history),
    )
    budget = limit - output
    system = MODEL_SYSTEM if model else SYSTEM
    if model is not None and task_inputs_enabled:
        system += TASK_INPUT_GUIDANCE
    prefix = _mark(
        {"role": "system", "content": system},
        "static_prefix",
    )
    current = {"role": "user", "content": text}
    resume = []
    if context.resume_state:
        resume.append(
            {
                "role": "user",
                "content": "同任务续跑事实（继续不授权写入，不重提已拒绝或未勾选项）："
                + encoded(context.resume_state),
            }
        )
    plan_viewings = model is not None and (
        LONG_TERM_SEARCH.search(text)
        or any(
            word in text
            for word in (
                *SAVE_WORDS,
                *VIEWING_WORDS,
                *PREFERENCE_WORDS,
                *CONDITION_UPDATE_WORDS,
                "约看",
                "排期",
                "依次看",
                "决策记忆",
            )
        )
    )
    if attachments:
        current[IMAGE_MESSAGE_MARKER] = True
    if model:
        tool_options = model.turn_tool_options(tools)
    else:
        tool_size = estimate_input(
            {
                "tools": [
                    (name, tool.description, tool.arguments.model_json_schema())
                    for name, tool in tools.items()
                ]
            }
        )

    def measure(messages: list[dict]) -> list[dict]:
        image_args = {"attachments": attachments} if attachments else {}
        metrics.estimated_input_tokens = (
            model.estimate_tool_input(messages, tool_options, **image_args)
            if model
            else len(
                encoded(
                    [strip_internal_message_markers(message) for message in messages]
                ).encode()
            )
            + tool_size
            + 24 * len(messages)
            + 160
        )
        return messages

    def render_minimal() -> tuple[list[dict], ContextMetrics]:
        messages = [prefix]
        if plan_viewings:
            messages.append(
                _mark(
                    {"role": "system", "content": VIEWING_TASK_GUIDANCE}, "dynamic_tail"
                )
            )
        if resume:
            resume_facts = context.facts.model_dump(
                mode="json", exclude_none=True, exclude={"candidates"}
            )
            resume_facts["candidates"] = _compact_candidates(prompt_candidates(context))
            messages.append(
                {"role": "user", "content": "当前条件：" + encoded(resume_facts)}
            )
        messages.extend(resume)
        messages.append(current)
        if steps:
            messages.extend(
                _step_messages(
                    [observation(step, compact=True) for step in steps], hint
                )
            )
        measure(messages)
        if metrics.estimated_input_tokens > budget:
            raise AgentError("context_budget_exceeded", CONTEXT_BUDGET_MESSAGE, 422)
        return messages, metrics

    if minimal:
        return render_minimal()

    facts = context.facts.model_dump(
        mode="json",
        exclude_none=True,
        exclude={
            "candidates",
            "search_clarification",
            "dealbreaker_confirmation",
            "relaxed_dealbreakers",
            "search_scopes",
        },
    )
    if context.facts.search_scopes:
        facts["search_scopes"] = context.facts.search_scopes
    facts["candidates"] = prompt_candidates(context)
    workspace_documents = [item.model_dump() for item in context.workspace_documents]
    saved_listing_titles = [
        title[:64] for title in islice(context.saved_listing_titles.values(), 20)
    ]
    skills = [skill.model_dump(exclude={"id"}) for skill in context.active_skills]
    memories = [memory.model_dump(exclude={"id"}) for memory in context.active_memories]
    now = context.now.astimezone(BEIJING)
    timestamp = (
        f"{now.isoformat(timespec='minutes')} 星期{'一二三四五六日'[now.weekday()]}"
    )
    pending_search = pending_district_search(context)

    def render():
        workspace = {
            "id": context.workspace_id,
            "destination_address": context.destination_address,
            "preferences_text": context.preferences_text,
            "saved_listing_count": len(context.saved_listing_titles),
            "saved_listing_titles": saved_listing_titles,
        }
        if workspace_documents:
            workspace["documents"] = workspace_documents
        state: dict[str, object] = {
            "now": timestamp,
            "facts": facts,
            "workspace": workspace,
        }
        if context.excluded_candidates:
            state["仅本次排除，不推荐、不删除、不记忆"] = [
                {"id": item.id, "title": item.title[:64]}
                for item in context.excluded_candidates
            ]
        if plan_viewings:
            state["viewing_task_guidance"] = VIEWING_TASK_GUIDANCE
        if pending_search:
            state["pending_district_search"] = pending_search
        if skills:
            state["skills"] = skills
        if memories:
            state["memories"] = memories
        if dealbreakers := active_dealbreakers(context):
            state["dealbreakers"] = dealbreakers
        return measure(
            [
                prefix,
                *_history_messages(context),
                _mark(
                    {"role": "user", "content": "结构化事实：" + encoded(state)},
                    "dynamic_tail",
                ),
                *resume,
                current,
            ]
        )

    def summarize_oldest_turn() -> None:
        old = context.history.pop(0)
        request = f"用户：{old.text[:180]}" if old.text else "同任务续跑"
        entry = f"{request}\n已处理：{old.trace.tool}（{old.trace.status}）"
        updates = [
            item.text[:180]
            for item in context.task_inputs
            if item.status == "processed" and item.after_turn_id == old.id
        ]
        if updates:
            entry += "\n同任务补充：" + "；".join(updates)
        context.summary = (context.summary + "\n" + entry).strip()[-1150:]
        context.summarized_through = old.id
        metrics.summarized_turns += 1

    messages = render()
    if (
        metrics.estimated_input_tokens
        > budget * COMPACTION_HIGH_WATERMARK_PERCENT // 100
    ):
        while (
            len(context.history) > COMPACTION_MIN_RECENT_TURNS
            and metrics.estimated_input_tokens
            > budget * COMPACTION_LOW_WATERMARK_PERCENT // 100
        ):
            summarize_oldest_turn()
            messages = render()

    while saved_listing_titles and metrics.estimated_input_tokens > budget:
        saved_listing_titles = saved_listing_titles[: len(saved_listing_titles) // 2]
        messages = render()
    while memories and metrics.estimated_input_tokens > budget:
        memories = memories[: len(memories) // 2]
        messages = render()
    while context.history and metrics.estimated_input_tokens > budget:
        summarize_oldest_turn()
        messages = render()
    if metrics.estimated_input_tokens > budget:
        context.summary = context.summary[-300:]
        messages = render()
    if metrics.estimated_input_tokens > budget:
        facts["candidates"] = _compact_candidates(facts["candidates"])
        messages = render()
    if skills and metrics.estimated_input_tokens > budget:
        skills = [
            skill | {"instructions": skill["instructions"][:240] + "…"}
            if len(skill["instructions"]) > 240
            else skill
            for skill in skills
        ]
        messages = render()
        while skills and metrics.estimated_input_tokens > budget:
            skills = skills[: len(skills) // 2]
            messages = render()
    if workspace_documents and metrics.estimated_input_tokens > budget:
        workspace_documents = [
            item | {"title": item["title"][:32] + "…"}
            if len(item["title"]) > 32
            else item
            for item in workspace_documents
        ]
        messages = render()
        # Retrieval still searches the entire workspace; only the prompt preview shrinks.
        while len(workspace_documents) > 1 and metrics.estimated_input_tokens > budget:
            workspace_documents = workspace_documents[: len(workspace_documents) // 2]
            messages = render()
    if metrics.estimated_input_tokens > budget:
        return render_minimal()
    return messages, metrics


def _step_messages(observations: list[dict], hint: str) -> list[dict]:
    return [
        _mark(
            {
                "role": "assistant",
                "content": "本轮工具调用及结果：\n" + encoded(observations),
            },
            "step_observation",
        ),
        {"role": "user", "content": hint},
    ]


def append_step_messages(
    messages: list[dict],
    steps: Sequence[TraceStep],
    hint: str,
    state_changes: dict,
    model: Model,
    tools: dict[str, Tool],
    attachments: Sequence[TurnAttachment],
) -> tuple[list[dict], int]:
    """Append one batch. Only its unsent observation can be compacted for budget."""
    options = model.turn_tool_options(tools)
    budget = model.config.context_tokens - model.config.output_tokens
    for compact in (False, True):
        observations = [observation(step, compact=compact) for step in steps]
        if state_changes:
            changes = state_changes
            if compact:
                changes = {
                    key: value for key, value in changes.items() if key != "candidates"
                }
            if changes:
                observations[-1]["state_changes"] = changes
        next_messages = [*messages, *_step_messages(observations, hint)]
        estimated = model.estimate_tool_input(next_messages, options, attachments)
        if estimated <= budget:
            return next_messages, estimated
    raise AgentError("context_budget_exceeded", CONTEXT_BUDGET_MESSAGE, 422)
