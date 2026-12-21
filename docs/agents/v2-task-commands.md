# V2 运行中任务命令

运行中任务支持三类短命令：

- `POST /api/workspaces/{workspace_id}/sessions/{session_id}/steering`：原文写入现有 inbox；同会话、任务和请求 ID 去重，按 inbox ID 顺序消费。任务完成与队列判空在同一会话锁事务内执行。
- `POST /api/workspaces/{workspace_id}/sessions/{session_id}/revise`：只接受当前待审批卡；原子取消卡片、补齐未执行调用的 skipped 回执、保存修改原文并重启原任务规划。
- `POST /api/workspaces/{workspace_id}/sessions/{session_id}/stop`：取消未消费引导；等待中的审批卡转为取消并补齐 skipped 回执。已获批的写操作完成或回滚后，任务停止，不再派发后续调用。

引导与下一张写入审批卡使用同一会话锁仲裁：引导先提交时，旧批次剩余调用会跳过并消费引导；审批卡先挂起时，引导返回 `409 approval_pending`，页面保留输入并提示使用修改要求。`inbox.updated` 继续发送一个完整的 `InboxItemView`。

页面为每次命令记录工作区、会话、历史代次、编辑器代次和任务。切换会话、重置历史或进入新任务会使旧请求失去更新页面的资格；旧请求的通知、错误和结束回调不会影响新请求。输入在发送后编辑过时，即使恢复成原文也会保留。

网络中断、超时或服务端错误可能发生在提交之后。对相同任务、历史代次、命令、文本和审批卡重试时复用 `client_request_id`；成功或收到明确的客户端错误后结束该请求。编辑输入或更换目标后生成新标识。修改请求的回执丢失时，即使卡片已经取消，也可用原卡和标识核对结果；若出现另一张待审批卡，则按新卡处理。`409` 保留输入并提示核对或修改。

## 离线页面验收场景

供后续独立页面验收使用，所有房源均为离线样例。后端和前端分别在独立终端启动：

```powershell
# backend/
.\.venv\Scripts\python.exe -m tests.support.v2_test_app --scenario task-commands --port 8012 --delay-ms 300
```

```powershell
# frontend/
$env:VITE_API_TARGET='http://127.0.0.1:8012'
npm run dev
```

打开 `http://127.0.0.1:5173/v2.html`：

1. 在新会话发送“帮我找房”。流式回复期间连续提交“只看滨江”和“按租金排序”。核对引导按提交顺序进入历史，最终回复明确说明限定滨江和按租金升序，工具结果为 3800、4100 元，西湖房源不出现。
2. 新会话发送“预算改为4000再搜索”，等待审批卡出现，输入“预算维持4500，只看滨江”并提交。核对原卡已取消、修改原文进入历史、查询限定滨江，工作区预算仍为 4500。
3. 再次发起上述预算请求，在审批卡等待期间点击停止。核对任务停止、卡片取消、预算未改。运行时也可点击停止；已提交的写入会保留。
4. 对已出现的审批卡提交引导接口会返回 `409 approval_pending`；页面收到此竞争结果时应保留输入并提示修改。切换会话后检查旧请求不会改变新会话的输入、提示或忙碌状态。

场景使用脚本模型和本地 SQLite，查询调用真实工作区筛选服务，无需模型密钥或外部平台。流式时长由 `--delay-ms` 调整；若要观察请求延迟，可在验收工具中控制本地请求响应时机。

## 定向验证

在 `backend/` 执行：

```powershell
uv run --locked pytest -q tests/test_v2_task_commands.py
uv run --locked ruff check app/agent_core/runtime.py app/agent_core/storage.py app/agent_core/commands.py app/api/v2_sessions.py tests/support/v2_test_app.py tests/test_v2_task_commands.py
uv run --locked ty check app/agent_core/runtime.py app/agent_core/storage.py app/agent_core/commands.py app/api/v2_sessions.py tests/support/v2_test_app.py tests/test_v2_task_commands.py
```

测试使用隔离 SQLite 文件、离线模型和本机 HTTP/SSE，覆盖有序去重、两条引导共同生效、完整 SSE 项、修改后重规划、审批冲突、停止、批准/拒绝/修改/停止竞争、停止回滚、已提交写入保留，以及真实看房流程中的“A 已约、B 不约”。看房竞争测试在 A 的写事务提交且事件发出后暂停，再提交中途引导；最终断言 A 的预约仍在、B 没有审批卡或预约。

在 `frontend/` 执行：

```powershell
node --import ./tests/ts-loader.mjs --test tests/v2TaskCommands.test.ts
.\node_modules\.bin\eslint.cmd src/v2/V2App.vue src/v2/taskCommands.ts tests/v2TaskCommands.test.ts --max-warnings 0
.\node_modules\.bin\prettier.cmd --check src/v2/V2App.vue src/v2/taskCommands.ts tests/v2TaskCommands.test.ts
npm run typecheck
```
