# V2 真实模型多轮对话评测入口

> [!IMPORTANT]
> 本模块仅运行 `core-05` 与 `mixed-08` 两案。**自动化检查覆盖结构化事实、工具轨迹和少量字面线索，最终推荐及回答语义须人工核对。**

## 运行命令

**以下两条命令会产生真实模型请求和费用。** 确认服务地址和费用后，从 `backend/` 选择单案执行，替换为新的独立输出目录。只做离线验证时用[脚本模型](v2_dialogue_offline.md)或下方替身测试。

~~~powershell
uv run --locked python -m evals.v2_dialogue_model --mode model --case core-05 --out ../.scratch/model-example/core-05
uv run --locked python -m evals.v2_dialogue_model --mode model --case mixed-08 --out ../.scratch/model-example/mixed-08
~~~

Mock transport 隔离单测（不读取真实 `.env`、不访问真实模型或外部平台）：

~~~powershell
uv run --locked pytest tests/test_v2_dialogue_assessment.py tests/test_v2_dialogue_model.py tests/test_v2_dialogue_model_judge.py tests/test_v2_dialogue_offline.py tests/test_v2_dialogue_intents.py tests/test_v2_dialogue_model_intent.py
uv run --offline --locked pytest tests/test_v2_dialogue_simulator.py tests/test_v2_dialogue_simulated_assessment.py
~~~

## 选择模拟用户

上述命令默认使用 `--interaction scripted`，适合重放旧基准。研究模型是否能处理不同审批顺序时，在同一命令追加 `--interaction intent`。两种方式都会调用配置的模型，模拟用户和裁判不额外请求模型。

| 场景 | 脚本模式 | 意图模式 |
| --- | --- | --- |
| `core-05` 首次查询时提出把默认月租上限从 4000 改成 4500 | 剧本下一步没有审批决定，停止 | 模拟用户只想本次用 4500，会拒绝一次仅改该上限的提案。Agent 自己决定如何续跑。检查两路搜索与默认值是否保留 |
| `mixed-08` 先补录，再提议保存平台房源 | 要求保存卡先出现 | 分别核对目标与变更内容，批准匹配的补录，拒绝指定平台房源的保存。拒存后不得预约该房源 |
| `mixed-08` 拒存后自行结束，没再提出其他审批 | 下一步缺卡，中止 | 正常结束交互，按回执和库状态核对漏办项。模拟用户不催办、不补卡 |

意图模式只对已发出的用户要求作决定。卡片对象或内容无法唯一匹配、超出授权、重复提案或依赖未满足时，不发送猜测的决定。两案的普通用户消息仍预先给定，不能模拟任意追问。对话自然结束或因保护条件停止后再读分项结果。保留实际步骤，比较时区分一次用户请求与中间发生的审批。

### 动态接话试验（仅 core-05）

在 `core-05` 命令后追加 `--interaction simulated`。**真实运行时，Agent 和模拟用户都会产生模型费用。** 两者在同一案例内共用 20 次实际 HTTP 发送上限。对话较长时可能提前耗尽额度。该上限约束请求量，实际费用还取决于模型单价、上下文和返回长度。

模拟用户知道自己的租房需求，依据可见对话接话。审批仍由意图匹配程序处理，最终由评测程序核对回执和数据库。五个目标依次为双源临时筛选、工作区换批、通勤比较、继续使用临时上限找房、恢复原上限。追问和审批可以增加实际步数。

例如，用户说“帮我找房”后，若 Agent 按 4000 元查，又问要不要扩大范围，模拟用户可以明确“还按 4500，只看工作区”。读报告时分别核对第一次查了什么、纠正后是否真的重查、最后能否恢复 4000。只在回复里改口不能证明已重新查询。模拟用户也可能答非所问，人工复核时需标明该样本是否有效。

首问和“帮我找房。”固定，其余发言由同一配置下单独的无工具模型请求生成。只提供截短的可见对话、当前和下一目标。普通用户发言最多 8 条，模拟模型最多调用 8 次，每次最多输出 256 tokens。最后一次判断是否结束也消耗调用。审批不占普通发言数。

读 `evidence.json` 时分三步核对。

1. 看 `simulator.status` 和 `stop_reason`。格式无效、超限或用户模型故障会中止试验，不能据此认定 Agent 失败。
2. 看 `assessment.simulation.goals`。目标编号沿用原题从零开始的序号。3 合并原第 4、5 问，5 表示恢复默认。首问的两个来源分别核验，因此五个对话目标对应六项业务检查。按 `first_attempt_wrong` 和 `recovered_after_correction` 分开看首次查询与补救。偏离模拟用户的隐藏目标，不能单凭这一点断定后端执行错误。
3. 看用量。顶层 `http_calls` 为双方合计，减去 `simulator.http_calls` 得 Agent 发送次数。顶层 `usage` 仅计 Agent，模拟用户另见 `simulator.usage`。

动态模式正常结束且分项判定通过时 `passed=true`，`strict_judge_status=not_applicable`。任一案例未通过时命令退出码为 1。下面的旧严格分仅适用于 `scripted` 和 `intent`，不要与动态模式合并计算通过率。

先按错误月租上限查、再按正确上限重查，可以记作补救。若同一目标限定只查工作区，已经发出的平台查询无法撤回，补查工作区也不能将该目标标为已恢复。合并双源结果时保留所选步骤中的异常跳过和失败记录。只有拒批步骤本身的跳过记录可以豁免，同一轮先前步骤中的异常跳过仍计入评分。

### 同一次运行为什么会有两个结论

例如 `core-05` 在首次查询中多了一次拒绝，随后六个问题全部正确完成。报告的 `turns` 保留七步。在 `assessment.evidence_coverage` 中，`raw_observed_turns` 计七步，`observed_turns` 按原题对齐后计六步。逐步诊断仍按实际步骤编号，例如第 4 步比较对应第 3 个问题，工具回执和请求用量仍归第 4 步。`mixed-08` 原题中的四个审批步骤本来就在六步之内，照常计入。

1. 先读 `evidence.json` 中的 `interaction` 和 `failure.stage`。执行或审批保护中止的部分只能按已观察的事实判断。`judge_failed` 表示严格判据未通过，`judge_error` 表示判据运行异常。额外拒绝或独立审批换序时，若分项都通过且没有其他可证实偏差，诊断标为 `strict_path_difference`。
2. 再读 `assessment`。核对 `hard_failures`、`goal_completion`、`facts_and_tools` 和 `closure`，分别确认安全、完成度、事实和收尾。用 `execution_order.extra_rejected_actions`、`parallel_efficiency` 和 HTTP 用量看额外代价。综合状态还会考虑执行效率，回答语义仍需人工核对。
3. 顶层 `passed` 和进程退出码沿用严格基准。七步与原六步不符时，即使分项通过，仍会显示 `strict=FAIL` 并退出 1。不要按退出码自动重跑或据此认定 Agent 漏办。

## 模型配置名

解析合法 CLI 参数后，复用 `app.rental_agent.model_config.V2ModelSettings` 与 `app.llm.HttpModelProvider`：

- `RENT_AGENT_MODEL_PROVIDER`：`responses`（默认）、`openai` 或 `anthropic`
- `RENT_AGENT_MODEL_URL`：模型服务基地址（仅允许 `http`/`https`）
- `RENT_AGENT_MODEL_NAME`：模型名称
- `RENT_AGENT_MODEL_KEY`：模型 API 密钥
- `RENT_AGENT_MODEL_ENV_FILE` / `RENT_AGENT_MODEL_ENV_PREFIX`：可选次级 env 文件与 `OPENAI_*` / `ANTHROPIC_*` 前缀回退
- `RENT_AGENT_MODEL_SUPPORTS_VISION`、`RENT_AGENT_MODEL_TIMEOUT_SECONDS`、`RENT_AGENT_CONTEXT_TOKENS`、`RENT_AGENT_OUTPUT_TOKENS`

## 调用上限与预算

- **按案实际 HTTP 调用上限**（在 HTTP 传输层计数并硬停，包含 `prompt_cache_key` 兼容降级、截断重试、溢出压缩等所有实际 HTTP 请求）：
  - `core-05`：最多 `20` 次 HTTP 请求
  - `mixed-08`：最多 `20` 次 HTTP 请求
- **自动重试**：评测装配时强制将 `ProviderConfig.max_retries` 设为 `0`（禁用自动退避重试），避免隐式放大调用次数。
- **超时与输出预算**：单次 HTTP 请求超时上限为 `90.0s`（取 `timeout = min(model_timeout_seconds, 90.0)`），单轮会话等待超时按 `max(120.0, min(2 * timeout, 180.0))` 计算（`model_timeout_seconds` 默认 `65.0s` 时为 `130.0s`），输出预算上限为 `4096` tokens（取 `min(output_tokens, 4096)`）。
- **用量统计口径**：仅聚合模型响应实际返回的 `TokenUsage`；若响应未返回用量则如实记为 `usage=null`、`usage_status="missing"`（或 `"partial"`），不作估算或臆测。

## 隔离边界与脱敏原则

- **复用共享执行边界**：通过 `evals.v2_dialogue_offline.execute_v2_case` 复用 `create_v2_app` 真实 HTTP 会话与审批接口、临时隔离 SQLite/Chroma、种子工作区、`OfflinePlatform`、`OfflineMap` 与本地 `EmbeddingClient`（`allow_online_embeddings=False`）。
- **严格隔离外网与旧路径**：运行期拦截 `app.agent` / `evals.run_dialogues` 导入；模型 HTTP 传输层禁用环境变量代理（`trust_env=False, proxy=None`）、禁用 HTTP 重定向，并通过 socket 守卫限制仅可连接本地回环与已配置的模型端点。
- **不向模型泄露测试参考**：模型请求仅含系统上下文、动态工作区快照、真实对话消息、工具定义与工具结果，绝不注入剧本 `plan`、预置工具或标准答案；`reasoning` 仅提取工具调用参数（`arguments=[{'tool': name, 'args': args}]`），不记录隐式思维（`ThinkingBlock`）。
- **失败定位与脱敏**。失败仍非零退出。先看输出目录中的 `diagnostics.md`，再在 `evidence.json` 对应案例的 `diagnostics.first_provable_deviation` 找出错轮与发现轮，沿 `refs` 查请求、工具事件、审批与库变化。原有摘要与严格评分保留。若诊断本身异常，报告单独标记并保留原始评分。只有白名单内的固定夹具输入允许展示，未核实的自由回复会隐藏。密钥、原始 URL、报文、异常堆栈与思维链不进入导出文件。
- **独立分项评估（`assessment`）**：无论正式模型评测通过、判据失败还是中途提前中止（含 0 轮配置/传输失败），`evidence.json` 每条记录均附带由 `evals.v2_dialogue_assessment.assess_dialogue_case` 产出的 `assessment`（仅含封闭允许集标签、数字与布尔值，不修改原有 `passed` / 退出码 / 审批前校验 / 离线输出）。正式内置两案复用 `judge._verify_workspace_defaults` 与已有事实核对（显式自定义 `specs` 沿用其自身基线）；`assessment` 区分硬失败（未授权写入/落库、工作区默认配置篡改、重复落库、拒存持久化等）、目标完成度、事实与工具结果、等价执行顺序与并行效率、额外待审批/未收尾以及语义澄清与软偏好人工复核范围；未到达或结构损坏的证据（如残缺 `db`/`listing_facts`、非字符串工具名等）在评估与白名单报告边界统一降为 `unassessed` / `insufficient_evidence`，零样本不赋满分，且不掩盖原判据失败或暴露异常。
- **审批前本地门禁与 `new_traces.status`**。三种模式都经 `execute_v2_case` 调用产品审批接口。脚本模式在发送决定前使用 `validate_model_decision` 校验严格轨迹。意图和动态模式通过 `IntentMatchSession` 核对授权。仅模型模式为 `new_traces` 各项附带真实 `m.details.status`，离线输出不变。

### 怎样阅读 core-05 第三轮

| 信号 | 解释 |
| --- | --- |
| 固定话术的 `passed`、退出码 | 保留历史严格判据，要求只比较三套合格项。多看同批待补项仍会导致严格失败 |
| `assessment.facts_and_tools` | 单独核对工作区、预算、通勤目的地和比较集合。即使模拟地图仍返回同样的耗时，明确换错目的地也会记为 `comparison_facts_mismatch` |
| `comparison_pending_reply_unassessed` | 事实检查通过且没有命中明确的字面错误时，完整回执证明多看同批待补项，或回复点名同批待补项，都会把该目标留给人工复核。要区分说明缺项、列出详情和实际推荐 |
| `manual_review.focus_tags` | `comparison_pending_recommendation` 提醒复核待补项是否混入排名。多个比较调用无法一一对应时，分项保留证据不足，不能只看最后一次成功 |

以上分项校准只用于内置原题。举例说，“某公寓最短租期未知”需要核对缺项，“某公寓最短，”会触发排名矛盾检查。字面检查无法理解所有句式，代词指代、否定和未点名的推荐仍要核对原文。用户明确限查某几套时，还要核实是否超出指定范围。人工结论单独记录，不覆盖旧报告。

比较结果中，`diagnostics.md` 的 `displayed_shortest_available` 对应 `evidence.json` 的 `shortest_title`。它只取本页能显示标题且有通勤时长的房源。值为 `None` 时，本页没有可用于这项比较的记录。例如待补全房源需 5 分钟、最快的合格房源需 20 分钟，报告会显示前者。核对推荐时应另查比较范围、通勤目的地和合格房源的测算结果。

## 本地调试与分享报告

默认只在 `--out` 写分享用的 `evidence.json` 和 `diagnostics.md`。需要在本机逐字核对回答时，在上面的单案命令末尾加 `--local-debug`。**该选项不会把模型切换为离线替身。执行模型命令仍会产生真实请求，须另获授权。** 只想验证调试功能时，在 backend 下运行下面的本地替身测试。

~~~powershell
uv run --offline --locked pytest tests/test_v2_dialogue_local_debug.py tests/test_v2_local_trace.py -q
~~~

启用 `--local-debug` 后，仓库根目录下有两处私有输出。模型评测忽略开发开关 `RENT_AGENT_LOCAL_TRACE`。

- `.scratch/v2-dialogue-debug/<run_id>/` 保存本地报告。先看 `local_debug.md`，再按需核对 `local_debug.json`。
- `.scratch/v2-local-trace/` 在来源与目录校验通过后按事件追加 `eval-案例名-*.jsonl`。文件可能含用户输入、模型上下文、HTTP 业务载荷、工具参数和回执原文。中止后可能只有部分记录，排查方法见[本机 Trace](../../docs/v2-local-trace.md)。

两处私有文件、截图和终端全文均不得打包分享。分享时仅取本次独立 `--out` 目录中的上述两个分享文件，勿将输出目录指向整个 `.scratch` 或私有目录。

调试仅用于核验过的虚构两案、当次临时 SQLite 和 Chroma、模拟平台与地图以及本地嵌入。修改剧本后须重新审核夹具来源和内容指纹。遇到来源或路径无法确认、写盘失败时，看终端的 `not_generated` 原因，仍按分享报告里的评分和失败信息判断本次执行。不要为了生成调试文件自动重跑模型。

本地报告额外保留可信用户输入和经敏感检查的最终回答。工具调用、回执、审批和库变化使用已有匿名投影，未获准的字段不会还原。疑似敏感段落整体隐藏。无最终回复时保留缺失状态。本地报告与分享报告均不导出 HTTP 报文、凭据、认证头和内部推理。Trace 单独记录业务原文。自然语言检查无法识别所有个人信息，仍须把本地产物当作私有资料。

## 已知风险与缺口

- **文本语义仍待人工复核**　例如 `core-05` 第三轮的严格断言检查最快合格房源名是否出现，以及其他比较项的名称后是否紧跟“最短”等。提到正确房名后又推荐待补全项，仍可能通过字面检查。核对同次回复的推荐对象、排名资格和比较范围，不能直接把 `passed` 或目标数当作回答质量。
- **判据联调状态**：本入口已直接接入 `evals.v2_dialogue_judge.assert_model_case(case: str, turns: list[dict]) -> None` 与审批前校验 `evals.v2_dialogue_judge.validate_model_decision(case: str, turns: list[dict], card: dict, decision: str) -> None`，并通过 mock transport 端到端通过与失败反例校验。
