# V2 进程崩溃恢复与审批对账（#70）

本文档说明 #60 D3/D4 在 #70 中落地的单实例锁、按 `boot_id` 原子恢复对账、前端中断提示组件，以及与 #69/#71 的衔接点和独立验收场景。

## 模块与职责边界

- `backend/app/agent_core/recovery.py`：纯通用内核恢复逻辑（不导入 `app.db`，由宿主传入连接与游标），在单一事务内完成对账与提交，任一步失败整体回滚。
- `backend/app/rental_agent/instance_recovery.py`：宿主适配层，负责：
  - **SQLite 单实例权**：先只读执行 V1 特征检测（避免在 V1 库旁生成锁文件或 WAL），再通过 `filelock.FileLock(..., timeout=0, thread_local=False, is_singleton=False, fallback_to_soft=False, preserve_lock_file=True)` 持有 `.<db_name>.instance.lock` OS 级锁，进程异常退出（含 `SIGKILL`/`TerminateProcess`/`os._exit`）由操作系统自动释放。
  - **MySQL 单实例权与保活失锁 fail-closed**：通过独立 `autocommit=True` 会话执行 `SELECT GET_LOCK(CONCAT('rent_agent_v2.instance.', SHA1(DATABASE())), 0)`（锁名长度 63 字符）并记录 `CONNECTION_ID()`；连接不进入请求连接池，也不持有打开的 InnoDB 事务。后台轻量保活线程（默认 `5s`，可通过 `lease_keepalive_seconds` 配置）定期在同一持锁连接上执行 `SELECT IS_USED_LOCK(%s) AS owner_id, CONNECTION_ID() AS conn_id` 刷新空闲计时并核验所有权；`verify_ownership()` 将并发探测合并为单次在途查询。一旦连接断开、报错或锁归属不再等于原 `CONNECTION_ID()`，立即置 `lost=True`（fail-closed）、关闭旧连接、最多触发一次 `on_lost` 回调；**禁止自动重连、禁止重抢 `GET_LOCK`**，失锁后的 `release()` 也不会发送 `RELEASE_LOCK`，避免误伤已接管的新实例。正常退出时执行 `RELEASE_LOCK` 并关闭连接，进程崩溃时随 TCP 会话断开自动释放。
  - **启动对账入口**：`reconcile_v2_recovery(settings, boot_id=...)`，仅在已初始化的内核表存在时调用 `reconcile_interrupted_state`。
- `backend/app/v2_main.py`：
  - `lifespan` 禁止同一应用重复进入；启动顺序固定为：只读 V1 检测 → 获取同库单实例锁（注册 `on_lost`）→ 初始化/迁移检查 → `lease.verify_ownership()` → 按新 `boot_id` 执行原子恢复对账 → 复核未失锁 → 暴露 `app.state.boot_id` / `app.state.recovery_report` 并供 `AgentKernel` 复用同一 `boot_id`。
  - **MySQL 写请求前探测与失锁拦截**：中间件对所有请求（含 `GET`、`POST`、`GET .../events` 与 WebSocket）在无锁阻塞前检查内存态 `lease_lost`/`shutting_down`；对 MySQL 后端的写方法（`POST`/`PUT`/`PATCH`/`DELETE`）在进入业务处理器前同步调用 `lease.verify_ownership()`（经线程池执行，避免阻塞事件循环），检测到断开即刻返回 503 `instance_lease_lost`。`on_lost` 触发后立刻锁存 `lease_lost=True` 与 `shutting_down=True`，并在独立后台线程单次调用 `kernel.shutdown()`（置位 `_shutdown_event` 协作停止流式模型与工具循环并关闭执行器，阻止新后台派发）。
  - **退出排空与防提前释放**：设置 `shutting_down` 拒绝新请求（503 `instance_shutting_down`）并阻止懒创建新内核；SSE `/events` 仅在响应头发送前（数据库快照加载阶段）计入在途计数，长连接建立后不阻塞优雅退出；非 SSE HTTP 请求通过 `asyncio.shield` 隔离原生 `asyncio.Task.cancel()`（AnyIO `CancelScope(shield=True)` 不拦截原生任务取消），取消后向 `receive()` 返回 `http.disconnect` 并丢弃 `send()`，但在途同步工作线程真正结束前仍保持 `in_flight_http` 计数（并用强引用集合持有任务避免 GC 回收）。排空等待、`kernel.shutdown()` 与 `lease.release()` 全部在**独立 `v2-instance-shutdown` 线程**执行（不占用 AnyIO 共享线程池，避免慢请求打满线程池时死锁），**取消固定 5s 超时提前释放逻辑**；只有当 `in_flight_http == 0` 且 `kernel.shutdown()` 无异常完成时才释放单实例锁。若 `lifespan` 退出本身被取消（`CancelledError`）或 `kernel.shutdown()` 抛错，则保持锁占用（fail-closed）直到在途工作真正结束或进程退出（由 OS/TCP 释放）。
- `backend/app/agent_core/{models,storage,runtime}.py`：在同一快照读事务内返回 `SessionView.last_interrupted_task`（安全公开 DTO `InterruptedTaskView`，仅含 `id`/`status`/`error_code`/`error_message`/`updated_at`，不含 `boot_id`/`request_hash`/`client_request_id` 等内部字段）；仅在 `active_task is None` 且当前 `history_generation` 最新一轮任务（按 `created_at DESC, latest_message_id DESC, id DESC` 排序，避免恢复更新 `updated_at` 或时钟平局导致旧中断覆盖新任务）状态为 `interrupted` 时返回，无工具无审批的旧 `running` 任务重启后刷新也能识别中断。`inbox_items` 由 #69 返回全量记录。
- `frontend/src/v2/{types.ts,state.ts,toolDisplay.ts}`：`applySessionSnapshot` 在 `replace`/`resync` 时从 `last_interrupted_task` 回填 `lastTaskError` 并记录终态任务 ID（防止旧事件复活）；当 `active_task !== null` 或后端显式返回 `last_interrupted_task: null` 时清除陈旧 `interrupted` 提示（保留同会话 `failed` 错误）。`toolDisplay.ts` 允许 `parseToolErrorDetails` 独立命中 `status === 'interrupted'`，`formatToolStatusCardLabel('interrupted')` 返回 `执行中断（需核对）`。
- `frontend/src/v2/V2ApprovalCard.vue`：当审批状态为 `interrupted` 时，在所有 4 类审批卡（批量保存、导入房源、看房预约、通用偏好/记忆）底部统一展示 `role="alert"` 警告横幅，说明系统不会自动重放写入、拟变更内容不代表执行结果、请核对工作区，且不展示批准/拒绝按钮或 `boot_id`。
- `frontend/src/v2/V2RecoveryNotice.vue`：独立恢复提示组件，汇总中断任务、中断审批项、按任务与批次去重且排除已提交结果/已落定审批的中断工具调用，以及因服务中断取消的未消费引导（仅纳入 `status === 'cancelled' && consumed_at === null` 且归属于中断任务的记录，避免把显式停止取消的引导误标为崩溃）；支持 `showInboxText`（`V2App.vue` 传入 `:show-inbox-text="isTaskActive"`，在非活跃态下方已有「中途引导处理状态」原文列表时仅展示 `已取消 · 未执行` 摘要，避免重复展示原文）与 `showWorkspaceLinks` 触发 `verifyWorkspace`。
- `frontend/src/v2/V2App.vue`：在消息列表顶部挂载 `V2RecoveryNotice.vue`，通过独立函数 `handleVerifyWorkspace` 将 `candidates`/`viewings`/`workspace` 分别连接到候选房源面板、看房日程面板与工作区编辑框。

## 恢复对账语义

1. **旧 `executing` 审批（`boot_id <> current_boot_id`）**：置为 `interrupted`，仅在 `result_json IS NULL` 时写入 `status='interrupted'`、`error_code='process_interrupted'`、`needs_workspace_check=true` 与核对工作区说明。
2. **旧 `waiting_approval` 任务（`boot_id <> current_boot_id`）**：仅在未请求停止、同一任务无被中断的旧 `executing` 审批卡、批次消息存在、游标合法、存在唯一对应且 `boot_id`/工具名/调用 ID/`_kernel_write`/`index` 全部匹配的 `pending` 审批卡，且该调用尚无 `tool_result` 时保留原卡与游标，不误补中断结果；否则将任务置为 `interrupted`、释放 `active_task_slot`，取消孤立 `pending` 卡并仅补缺失的中断 `tool_result`。
3. **旧 `running` 任务（`boot_id <> current_boot_id`）**：置为 `interrupted`，清空 `active_task_slot`/`active_batch_message_id`/`next_tool_index`，仅对当前批次尚无 `tool_result` 的调用补插一条 `status='interrupted'`、`needs_workspace_check=true`、`is_error=true` 的结果记录；已完成或已提交成功的结果与审批回执绝不覆盖或重复写入。
4. **未消费引导（`inbox.status = 'queued'`）**：除归属于当前 `boot_id` 活跃任务的项外，全部显式更新为 `cancelled`，原文 `text` 原样保留。
5. **零自动推理与零重放**：启动恢复全程不调用模型、不重放任何写入工具。

## 剩余竞态窗口与后续复验项

1. **MySQL 失锁到在途事务提交之间的剩余窗口**：
   - **TOCTOU 窗口**：`GET_LOCK` 是会话级建议锁，未在每次业务 SQL 写入事务内校验。若持锁连接在 `verify_ownership()` 通过之后（或后台任务两次保活探测之间）断开，已经在 `storage.py` / `app/rental/*` 内开启事务的在途写入仍可能完成本次 `COMMIT`。
   - **非协作在途执行无法强杀**：`kernel.shutdown()` 仅能置位 `AgentKernel._shutdown_event` 并关闭执行器（阻止新任务提交）；已经阻塞在同步模型请求、未检查 `cancel_event` 的工具或正在执行 SQL `commit()` 的工作线程只能等待其自然返回。
   - **彻底阻断脑裂写入的接线建议**：在 `storage.py` 与 `app/rental/*` 引入数据库级 fencing token / 单调 `instance_epoch`（每次成功取锁时 CAS 递增，关键写事务前 `SELECT ... FOR UPDATE` 或条件 `UPDATE ... WHERE epoch = %s`），并在 `runtime.py` 的每步推理、工具执行前与提交前注入 `lease_alive` 检查；失锁时若要主动断开已建立的 SSE 内存长连接，可在 `v2_session_events.py` / `SessionEventBus` 增加关闭信号。
2. **后续里程碑复验项**：
   - **`runtime.py`（#69）**：同进程派发失败收尾由 #69 主责，`test_v2_recovery.py` 保留端到端行为回归校验。
   - **#72 合入后复验**：待 #72 会话回退合入后，需复验“中断任务回退”场景及代次递增后 `last_interrupted_task` 不再透出旧代次中断。
   - **离线复验说明（无联网/无真模型/无 Playwright）**：
     - 无工具无审批旧 `running` 任务重启后调用 `GET /api/workspaces/default/sessions/{sid}` 或 `read_session_snapshot_data`，确认 `active_task` 为 `null`、`last_interrupted_task` 仅包含 5 个公开字段且无 `boot_id` 等内部字段；
     - 同一会话存在更早 `interrupted` 任务（即使 `updated_at` 更新或 `created_at` 相同）与更新 `completed`/`stopped`/`running` 任务时，确认 `last_interrupted_task` 为 `null`；
     - 显式停止产生的 `inbox.status = 'cancelled'`（`consumed_at` 非空）不会被 `V2RecoveryNotice.vue` 误标为崩溃；崩溃取消项在下方已有「中途引导处理状态」时仅显示 `已取消 · 未执行` 摘要而不重复原文；
     - 已提交成功结果与已落定审批不会被 `V2RecoveryNotice.vue` 误报为中断。

## 可复跑命令

```powershell
# 后端恢复、单实例锁、会话、架构边界与数据库隔离回归（SQLite）
uv run --directory backend --locked pytest tests/test_v2_recovery.py tests/test_v2_sessions.py tests/test_v2_architecture.py tests/test_v2_database_guard.py -v --tb=short

# 后端静态检查（含 #70 跨票收口改动文件）
uv run --directory backend --locked ruff check app/agent_core/models.py app/agent_core/storage.py app/agent_core/runtime.py app/agent_core/recovery.py app/rental_agent/instance_recovery.py app/v2_main.py tests/test_v2_recovery.py tests/test_v2_recovery_mysql.py tests/test_v2_sessions.py
uv run --directory backend --locked ruff format --check app/agent_core/models.py app/agent_core/storage.py app/agent_core/runtime.py app/agent_core/recovery.py app/rental_agent/instance_recovery.py app/v2_main.py tests/test_v2_recovery.py tests/test_v2_recovery_mysql.py tests/test_v2_sessions.py
uv run --directory backend --locked ty check app/agent_core/models.py app/agent_core/storage.py app/agent_core/runtime.py app/agent_core/recovery.py app/rental_agent/instance_recovery.py app/v2_main.py

# 前端定向恢复测试与静态检查（在 frontend/ 目录执行；若与 #69 并行，暂不对 V2App.vue 执行 prettier --write）
node --import ./tests/ts-loader.mjs --test tests/v2RecoveryNotice.test.ts tests/v2State.test.ts tests/v2ToolDisplay.test.ts tests/v2MessageItem.test.ts
npx eslint src/v2/types.ts src/v2/state.ts src/v2/V2RecoveryNotice.vue src/v2/toolDisplay.ts src/v2/V2App.vue tests/v2RecoveryNotice.test.ts --max-warnings 0
npx prettier --check src/v2/types.ts src/v2/state.ts src/v2/V2RecoveryNotice.vue src/v2/toolDisplay.ts tests/v2RecoveryNotice.test.ts
npm run typecheck

# 独立临时 MySQL 恢复与断链失锁故障验证（不触碰全局 MySQL 服务）
.\backend\scripts\verify_v2_mysql.ps1 -TestPaths tests/test_v2_recovery_mysql.py
```

## 独立 Playwright 验收场景（待合入 #69/#71 后执行）

1. **批准前重启保留原卡**：桌面与移动端发起需审批操作，待出现待审批卡后强杀后端并重启；刷新页面核对仍可见同一张待审批卡、无重复消息/中断结果、可正常批准并完成写入。
2. **抢占提交后写入前重启**：在抢占提交后、业务写入前强杀并重启；确认页面提示“执行中断 / 不会自动重放 / 核对工作区”，无批准/拒绝按钮，恢复提示标注旧引导“已取消 · 未执行”且原文在「中途引导处理状态」中不重复展示，点击三个核对入口可打开候选房源、看房日程与工作区编辑框，用户可直接发起新消息继续对话。
3. **写入提交后广播前重启**：在写入提交后、SSE 广播前强杀并重启；确认工作区仅有唯一一条真实成功写入，原审批卡保持“已批准 · 已完成”，未完成后续项仅补一条中断结果且不自动重放。
4. **双实例防护**：在实例 1 正在运行任务时启动指向同一 SQLite/MySQL 库的实例 2；确认实例 2 被拒绝启动且实例 1 任务正常完成。
5. **同进程派发失败**：模拟后台派发异常返回 503 `dispatch_failed`；确认会话未卡死在 `running` 状态，可重新发送。
