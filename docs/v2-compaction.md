# V2 高保真滚动摘要与超窗恢复（#74）

本文档说明 #60 D5 在 #74 中落地的模块分层、触发与锚点推进语义、分账口径及离线/MySQL 复跑命令。架构决策同步见 [ADR-0004](adr/0004-prompt-cache-friendly-context-and-batch-compaction.md)。

## 模块与职责边界

- `backend/app/agent_core/compaction_usage.py`：无租房领域术语、无 `app.db` 依赖的压缩计量模块，定义 `CompactionUsageOutcome`、`new_summary_call_id` 与单一去重汇总函数 `aggregate_compaction_usages`（以 `compaction_id` 为去重键，同时兼容未写入流水表的旧 `compactions` 行）。
- `backend/app/agent_core/compaction.py`：通用压缩、预算恢复与摘要调度模块（不导入 `app.db`，仅经 `app.agent_core.storage` 读写数据库），包含：
  - `compute_keep_recent_tokens`：默认与大窗口保留约 `20000` Token 近期原文，小窗口按 `min(20000, max(1000, input_budget_tokens // 4))` 下调。
  - `group_atomic_messages` 与 `select_compaction_cut`：保护当前任务（`task_id`）及 `assistant(tool_call)`/`tool_result` 配对，优先按完整回合（`prompt`）边界切分，必要时在当前任务之前按配对组边界继续前移；取消固定 4 轮下限与固定 55% 目标。
  - `resolve_active_compaction`：仅当 `first_kept_message_id` 仍存在于历史中时才应用已存摘要并裁切发往模型的历史前缀。
  - `is_summary_refusal` / `validate_generic_summary` / `SummaryValidator`：内核仅负责领域无关的拒答检测与可插拔校验接口；领域五段结构规则由适配层注入，通用测试替身保持兼容。
  - `ModelSummaryGenerator`：无工具定义、无图片二进制（仅占位）、无 `cache_key`、无缓存断点的单次独立 `provider.generate` 调用；拒绝 `length`/`tool_use`/`content_filter`/工具块/空文本/拒答与校验未通过的响应，同时通过 `summarize_attempt` 返回 `SummaryAttempt` 保留 `usage`、`outcome` 与唯一 `call_id`（`summarize` 仍返回 `SummaryResult | None` 保持兼容）；不叠加重试，瞬时错误重试统一由 `app.llm` 层负责。
  - `SummaryCoordinator`：实现 `BudgetCompactor` 与 `ContextRecoveryPolicy`，先在无锁状态下生成摘要并执行校验与体积收缩检查（失败/拒答/不完整/未缩小/压后超预算且 provider 已返回 `usage` 时写入独立计量流水），再调用 `storage.commit_compaction_if_matching` 乐观提交；仅提交成功后发布 `compaction.updated` 事件。
- `backend/app/rental_agent/compaction.py`：租房业务适配层，包含：
  - `format_rental_tool_preview`：每条归档工具结果上限 `1200` 字符；针对 `search_listings`、`compare_listings`、`save_external_candidate`、`list_viewings` 等输出优先保留原序号（`#n`）、完整 ID / `snapshot_id`（禁止无提示 8/12 位截断；单条超出时显式省略并注明可回查）、月租、租期、快照日期、`verification_status` / `rent_quote_conflict` 与逐项结果，剔除长描述并显式标记省略（`…（已省略…可回查原工具轨迹）`）。紧凑回退按真实保留条数比较（不受标题含 `#` 影响），最低价头部映射由 `_format_cheapest_headers` 统一生成。
  - `_RENTAL_SUMMARY_SECTIONS` / `build_rental_summary_messages` / `validate_rental_summary`：以单一五段标题定义同时生成提示词与结构校验器，校验无前置拒答/非标题废话、五段按序唯一且非空（第 5 段事实基准声明不可仅为“无”/“暂无”），支持常见 Markdown 标题装饰与多行正文。
  - `build_v2_compactor`：组装 `ModelSummaryGenerator` 与 `SummaryCoordinator` 并注入 `validate_rental_summary`，供 `app/v2_main.py` 在配置了模型时接入 `AgentKernel`。
- `backend/app/agent_core/storage.py`：新增迁移版本 `6`（`compaction_usage_ledger`，建表 `compaction_usage_events`，含 `UNIQUE(call_id)` 与 `FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE`，无 `compactions` 外键），提供 `record_compaction_usage_event`、带 `call_id`/`reason` 与丢弃记账的 `commit_compaction_if_matching`，以及单一汇总入口 `_load_compaction_usages`；`delete_scope_records` 同步清理 `compaction_usage_events`。
- `backend/app/rental_agent/db_init.py`：装配迁移版本 `6`（`initialize_kernel_compaction_usage_migration`）。
- `backend/app/agent_core/runtime.py`：每轮用户请求最多尝试一次预防压缩（仅在 `85% < estimate <= 100%` 时触发；失败未超上限继续执行）；`estimate > 100%` 或实际超窗直接进入独立紧急恢复，实际超窗恢复后原请求最多重试一次，并在工具批提交后重置单步 `overflow_recoveries`；`get_session_view` 校验 `latest_calibration.main` 与当前模型/协议/代次/压缩 ID 一致。

## 关键行为与边界

- **原文与轨迹保留**：压缩只裁剪发往模型的输入，不修改或删除 `messages` 表中的原始消息与工具轨迹。
- **并发与回退**：提交时在 `sessions ... FOR UPDATE` 锁内复核会话未归档、`history_generation`、任务处于 `running` 且未停止、基线摘要 ID/锚点与全量历史指纹一致，且新锚点严格前进；任一不符则丢弃过时摘要、不推进锚点，若会话仍存在且 provider 已返回 `usage`，同锁写入 `outcome='discarded'` 的计量流水。若会话已删除则不写入任何记录（无孤儿）。
- **分账统计与幂等口径**：主对话用量累计在 `total_usage` / `latest_input_tokens`，摘要消耗（含成功、异常终态、空摘要、拒答、结构不完整、未缩小、压后超预算与并发被丢弃的已计费调用）按 `UNIQUE(call_id)` 单列在 `compaction_usage_events` 并汇总至 `compaction_usage`，每笔调用只计一次；`compaction_count` 与 `compaction_summary` 仅统计 `compactions` 表中已成功推进且未被回退删除的记录。
- **回退后的计量语义（口径说明）**：回退删除 `compactions` 中 `first_kept_message_id >= target` 的摘要并清空 `compaction_summary`、回落 `compaction_count`，但保留 `compaction_usage_events` 中历史已产生计费的摘要消耗，使回退前后同一会话的实际模型账单一致。
- **已知边界**：前端 `frontend/src/v2/state.ts` 目前通过快照/重同步刷新 `compactionSummary` 与 `contextMetrics`，尚未单独增量归并 `compaction.updated` SSE 事件；无 `usage` 的协议异常（如超时未返回响应）不产生计量行。旧数据库在执行初始化迁移前不得由代理擅自改动。

## 可复跑命令

在仓库根目录执行：

```powershell
# 离线压缩、预算、协议、架构守卫与回退定向回归（SQLite）
uv run --directory backend --locked pytest tests/test_v2_compaction.py tests/test_agent_core_budget.py tests/test_kernel_context_budget.py tests/test_v2_rental_context.py tests/test_v2_context_protocols.py tests/test_v2_rewind.py tests/test_v2_architecture.py tests/test_v2_sessions.py tests/test_agent_core_kernel.py tests/test_v2_search_api.py -v --tb=short

# 后端静态检查（改动文件）
uv run --directory backend --locked ruff check app/agent_core/compaction.py app/agent_core/storage.py app/agent_core/runtime.py app/rental_agent/compaction.py app/rental_agent/context.py app/v2_main.py tests/test_v2_compaction.py tests/test_v2_compaction_mysql.py
uv run --directory backend --locked ruff format --check app/agent_core/compaction.py app/agent_core/storage.py app/agent_core/runtime.py app/rental_agent/compaction.py app/rental_agent/context.py app/v2_main.py tests/test_v2_compaction.py tests/test_v2_compaction_mysql.py
uv run --directory backend --locked ty check app/agent_core/compaction.py app/agent_core/storage.py app/agent_core/runtime.py app/rental_agent/compaction.py app/rental_agent/context.py app/v2_main.py

# 隔离临时 MySQL 并发压缩与回退校验（不触碰全局 MySQL 服务）
.\backend\scripts\verify_v2_mysql.ps1 -TestPaths @('tests/test_v2_compaction_mysql.py', 'tests/test_v2_rewind_mysql.py')
```
