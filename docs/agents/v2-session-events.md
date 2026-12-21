# V2 会话事件流契约

`GET /api/workspaces/{workspace_id}/sessions/{session_id}/events` 为每条会话提供唯一 SSE 流。客户端先读取 `SessionView`，其 `event_cursor` 是一致快照水位；服务端在读取快照前捕获水位，SSE 订阅随后从该游标回放缓冲区事件，再接收实时事件。订阅注册和回放选择在事件总线锁内完成，因此两者之间发布的事件不会丢失或重复。

普通事件带 `id: {buffer_instance_id}:{seq}`。实例标识在服务进程重启时变化，序号按会话递增。`sync_required` 不带 SSE `id`，避免客户端在拿到新快照前推进旧游标。游标断代、超前、缓冲滚出、订阅队列溢出或历史代次变化都要求重取快照。快照提交后，再以快照新水位建立 SSE 订阅。事件消费者按会话、历史代次、实例标识和序号去重；检测到序号跳空时也必须重取快照。

前端状态归并通过 `invalidateSessionForSync(state, reason)` 暴露统一失效结果。回退提交后广播 `sync_required`，会话控制器保留当前输入、标记同步状态并读取快照。旧代次事件直接忽略，命令不会自动重发。回退接口与重试见 [会话回退](v2-session-rewind.md)。

断流或遇到可恢复的 SSE 请求错误后，控制器按 250 ms、500 ms、1 s、2 s、5 s、10 s 退避重连，持续断线时保持 10 s 上限。重连从当前已消费水位继续订阅；只有服务端明确要求同步或事件有缺口时才读取快照。切换会话、关闭控制器和手动同步会取消待执行的重连。

V2 服务端在空闲时最多每 3 s 发送一次 `: keepalive` 注释。客户端从发起请求开始设 9 s 超时；收到响应后以及每个非空数据块（包括注释和业务数据）到达时重置。9 s 允许约三个心跳间隔，叠加最多 10 s 退避后，正常运行的计时器会在静默后 20 s 内发起重连。超时只中止当前流并走既有退避；切换会话或卸载的取消不触发重连。重连仍使用已消费游标，实例变化通过 `sync_required` 获取快照。浏览器休眠或后台计时器被系统节流时，实际时间可能更长。

服务端在实例关闭或数据库实例租约失效时，唤醒并结束已经建立的 SSE 流，同时退订事件总线；客户端沿用断流退避重连。有效 SSE 响应建立后，客户端立即将连接标为已连接，即使当前只有心跳、尚无业务帧；此通知不会重置连续 `sync_required` 限制。实例标识变化仍由事件游标检查触发快照同步。

`inbox.updated` 使用 `payload.inbox_item` 携带单个完整项目。状态层按项目 ID 合并，并拒绝把 `consumed` 或 `cancelled` 项目回退为 `queued`。审批卡按卡片 ID 原位更新，工具进度按工具调用 ID 配对；流式临时消息由提交后的完整消息整体替换。

## 定向复验

在仓库根目录执行：

```powershell
cd frontend
node --import ./tests/ts-loader.mjs --test tests/v2State.test.ts tests/v2Controller.test.ts
```

```powershell
cd backend
uv run --locked pytest tests/test_v2_sessions.py -k 'replays_an_approval or expired_cursor' -q
```

前端测试覆盖断线退避、只续订单条 SSE、无快照轮询、会话切换时旧发送回执保护、序号跳空、收件箱终态单调和工具交错完成。后端测试使用隔离 SQLite 与离线模型，覆盖快照后的审批卡补发和过期游标的无 ID 同步提示。
