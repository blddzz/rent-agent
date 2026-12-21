# V2 会话回退

回退定位用户的起始请求、中途引导或修改要求。确认后删除该消息及后续会话内容，原文可编辑后放回输入框；发送由用户另行操作。中途回退保留同一任务的前段并结束任务。图片只有占位和元信息，重新发送时需重新选择。

工作区写入与会话历史分开：预览从当前历史关联的审批回执提取已完成的变更，批量保存只列成功且发生变化的房源。重复保存相同快照不会再次列出。候选、日程、工作区条件和记忆各有管理入口；审批记录独立保留。回退不会撤销任何业务操作。

## 接口和并发

路径前缀为 `/api/workspaces/{workspace_id}/sessions/{session_id}`。

1. `POST /rewind/preview` 提交 `message_id` 和 `history_generation`，返回原文、图片标记、已生效项和 `preview_token`。执行中的审批返回 409。
2. `POST /rewind` 提交上述两个字段、`preview_token` 和新 `client_request_id`。服务端先停止运行中的任务并等待停稳；超时返回 409。随后在事务内重查目标、消息末尾、审批回执和工作区事实。另一页面新增预约等变更会使预览过期，需重新预览。
3. 成功时同事务清理受影响的消息、任务、引导和失效摘要，取消待审批卡并推进历史代次。审批历史与已生效业务保留。服务端广播无 SSE ID 的 `sync_required`，其他标签页按 [事件契约](v2-session-events.md) 重取快照并刷新工作区事实。
4. 响应丢失时用原请求标识和参数重试；成功回执不会再次截断新消息。明确的 409 需重新同步并预览。旧代次的消息、任务命令、审批和事件不得进入新历史。

回退首条消息后，会话虽无消息，仍可展开只读的独立审批历史。已显示在消息流中的审批卡不会在独立历史中重复显示。

回退回执列由内核迁移 5 `session_rewind_receipt` 管理。独立内核初始化会执行迁移 2 和 5；租房应用依次执行 1、2、3、4、5。升级已存在的数据库时保留已有迁移和回执。

## 离线复验

在 `backend/` 使用已有环境：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_v2_rewind.py tests/test_v2_task_commands.py
pwsh -NoProfile -File scripts/verify_v2_mysql.ps1 -TestPaths tests/test_v2_rewind_mysql.py
```

MySQL 脚本启动并清理独立临时实例。SQLite 用例通过会话 HTTP 接口核对持久结果，包含真实回环 SSE、并发确认、响应丢失、二次回退、手动新增预约、停止超时和重启后的中断审批。摘要只用数据库夹具验证失效边界。

在 `frontend/`：

```powershell
node --import ./tests/ts-loader.mjs --test tests/v2Rewind.test.ts tests/v2State.test.ts tests/v2Controller.test.ts tests/v2TaskCommands.test.ts
npm run typecheck
```

离线页面场景供独立验收使用。后端在 `backend/` 启动：

```powershell
.\.venv\Scripts\python.exe -m tests.support.v2_test_app --scenario listing-partial --port 8012 --delay-ms 300
```

前端在 `frontend/` 启动：

```powershell
$env:VITE_API_TARGET='http://127.0.0.1:8012'
npm run dev
```

打开 `http://127.0.0.1:5173/v2.html`，发送“[batch] 批量保存”并批准。对起始消息选择“回退并编辑”，核对预览仅列两套成功房源，查看候选后重新打开预览。确认回退，核对候选保留、审批历史可查、编辑内容只进入输入框。打开第二标签页验证会话同步。再次发送后回退新消息，旧成功项不应再次出现在预览。

将场景改为 `approvals` 可核对预算审批待处理时回退取消卡片、已批准后回退保留预算。使用 `task-commands` 可在流式回复时提交引导，随后从引导或修改要求回退。上述场景均使用离线脚本模型和临时数据库。
