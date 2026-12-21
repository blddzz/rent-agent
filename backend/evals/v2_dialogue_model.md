# V2 真实模型多轮对话评测入口

> [!IMPORTANT]
> 本模块仅作为 `core-05` 与 `mixed-08` 两案的 V2 真实模型评测隔离入口；**自动化判据仅核对事实与工具轨迹，模型回复文本语义仍待人工复核**。

## 运行命令

**以下两条命令会产生真实模型请求和费用。** 只在取得本次授权后，从 `backend/` 选择获准的单案执行，替换为新的独立输出目录。只做离线验证时用[脚本模型](../../docs/agents/verification.md#v2-离线验收)或下方替身测试。

~~~powershell
uv run --locked python -m evals.v2_dialogue_model --mode model --case core-05 --out ../.scratch/model-example/core-05
uv run --locked python -m evals.v2_dialogue_model --mode model --case mixed-08 --out ../.scratch/model-example/mixed-08
~~~

Mock transport 隔离单测（不读取真实 `.env`、不访问真实模型或外部平台）：

~~~powershell
uv run --locked pytest tests/test_v2_dialogue_assessment.py tests/test_v2_dialogue_model.py tests/test_v2_dialogue_model_judge.py tests/test_v2_dialogue_offline.py
~~~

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
- **审批前本地门禁与 `new_traces.status`**：模型模式通过共享 `execute_v2_case` 的可选回调在发送任何 `POST .../approvals/{id}/decision` 前调用 `evals.v2_dialogue_judge.validate_model_decision(case, turns, card, decision)`（`turns` 为已收集至当前 `pending_card` 的历史），校验失败则本地中止且不向 API 发送错误决定；仅模型模式为 `new_traces` 各项附带真实 `m.details.status`，保留离线模式原有输出不变。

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

- **文本语义仍待人工复核**：`assert_model_case` 仅基于真实数据库状态、工具轨迹、审批卡与结构化事实断言；模型自然语言回复的语用、语气与细节表达仍需人工抽检。
- **判据联调状态**：本入口已直接接入 `evals.v2_dialogue_judge.assert_model_case(case: str, turns: list[dict]) -> None` 与审批前校验 `evals.v2_dialogue_judge.validate_model_decision(case: str, turns: list[dict], card: dict, decision: str) -> None`，并通过 mock transport 端到端通过与失败反例校验。
- 离线测试只验证脚本场景，不能据此推断真实模型表现。
