# Agent V2 会话 HTTP / SSE 契约

本文档冻结 #62 及后续工单（#63、#64、#65、#71、#73、#75 等）共用的会话 API、同构 `SessionView`、命令错误语义、事件 ID 与缓冲实例+序号水位格式，以及离线测试应用启动方式。

> **范围说明**：#62 覆盖会话创建/列表/重命名/归档、发消息短请求异步执行、单会话 SSE 流式文本（临时增量 + 最终按消息 ID 替换）、历史边界分页、隐私白名单与图片占位、无模型配置 503 拦截、持久化六表契约（迁移版本 `2`）及工作区统计/级联删除协同。审批操作、中途引导、修改要求、中止任务、复杂断线重连和会话回退的命令接口在各自工单中接入，本文档仅冻结数据结构与预留事件/错误约定，避免前端提前假设未上线端点已可用。

## 1. 基础约定与持久化六表

- **无缓存**：全部 V2 会话接口均返回 `Cache-Control: no-store`。
- **独立数据库与迁移版本**：V2 使用独立 SQLite/MySQL 库与向量目录，启动前执行只读 V1 特征检查，误连旧库直接拒绝（`503 legacy_v1_database_detected`）且不修改原库。
- **六表命名（与 V1 `agent_*` 标记零冲突）**：
  - 迁移版本 `1`：`v2_rental_base_schema`（工作区、房源、日程、记忆、文档、技能）
  - 迁移版本 `2`：`kernel_session_schema`（`sessions`、`tasks`、`messages`、`approvals`、`inbox`、`compactions`）
- **通用术语**：遵循仓库根 `GLOSSARY.md`（工作区、会话、任务、滚动摘要、上下文预算、待审批操作、审批记录、中途引导、修改要求、中止本轮任务、会话回退、工具轨迹）。

## 2. 状态与模型配置查询

### `GET /api/v2/status`

返回当前 V2 测试应用运行状态、数据库迁移版本与对话模型是否可用。

```json
{
  "engine": "v2",
  "db_backend": "sqlite",
  "db_target": "rent_agent_v2.db",
  "chroma_dir": "chroma_v2",
  "migrations": [
    {
      "version": 1,
      "name": "v2_rental_base_schema",
      "applied_at": "2026-12-16 04:00:00.123456"
    },
    {
      "version": 2,
      "name": "kernel_session_schema",
      "applied_at": "2026-12-16 04:00:00.234567"
    }
  ],
  "model_configured": false,
  "model_config_hint": "未配置对话模型：请在后端配置对话模型提供商与密钥后重试。工作区、房源、日程、记忆、技能与文档功能不受影响。"
}
```

- 无运行时 `demo` 假回答模式；遗留 `RENT_AGENT_MODE` 配置会被忽略。
- `model_configured: false` 时，前端应禁用助手发送按钮并展示 `model_config_hint`；直接调用发消息接口会在**任何持久化写入之前**返回 `503 model_not_configured`。

## 3. 会话管理接口

所有路由挂载于 `/api/workspaces/{workspace_id}/sessions` 前缀下，均先校验工作区存在性（不存在返回 `404 workspace_not_found`）。

| 方法与路径 | 说明 | 成功状态 |
| --- | --- | --- |
| `GET /api/workspaces/{workspace_id}/sessions` | 列出工作区下未归档会话（按 `updated_at DESC, id ASC`） | `200 OK` |
| `POST /api/workspaces/{workspace_id}/sessions` | 创建会话（请求体可省略或 `{"title": "滨江找房"}`） | `201 Created` |
| `GET /api/workspaces/{workspace_id}/sessions/{session_id}` | 读取同构 `SessionView` 快照（支持 `before_message_id` 与 `limit` 分页） | `200 OK` |
| `PATCH /api/workspaces/{workspace_id}/sessions/{session_id}` | 重命名会话（`{"title": "新标题"}`） | `200 OK` |
| `DELETE /api/workspaces/{workspace_id}/sessions/{session_id}` | 归档会话（若存在活跃任务返回 `409 session_has_active_task`） | `200 OK` |

### `SessionSummary` 示例

```json
{
  "id": "sess_9f2a1c4b8e7d",
  "workspace_id": "default",
  "title": "滨江找房",
  "archived": false,
  "history_generation": 0,
  "compaction_count": 0,
  "created_at": "2026-12-16T04:01:00.123456Z",
  "updated_at": "2026-12-16T04:01:00.123456Z"
}
```

### `POST /api/workspaces/{workspace_id}/sessions` 请求示例

```json
{
  "title": "滨江找房"
}
```

### `DELETE /api/workspaces/{workspace_id}/sessions/{session_id}` 响应示例

```json
{
  "deleted": true,
  "id": "sess_9f2a1c4b8e7d"
}
```

## 4. `SessionView` 快照结构

### `GET /api/workspaces/{workspace_id}/sessions/{session_id}?before_message_id=12&limit=50`

- `limit`：整数，默认 `50`，范围 `1..200`。
- `before_message_id`：可选正整数。后端**按顶层用户请求（`role = 'user' AND kind = 'prompt'`）向下对齐边界**：
  - 若传入的 `before_message_id` 落在某次请求的 `assistant(tool_call)` / `tool_result` 中间，会自动回退至该次顶层 `prompt` 之前，绝不切断调用与结果配对。
  - 返回页的起始位置同样向下对齐到所属顶层 `prompt`，即使单个顶层请求内消息数超过 `limit`，也会完整返回该请求。
  - 若不存在更早消息，`has_more: false`、`next_before_message_id: null`。
- **水位一致性**：服务端在查询数据库快照**之前**捕获 `event_cursor`（`buffer_instance_id` + `seq`）。前端拿到快照后携带该游标订阅 SSE，即使快照与订阅之间有新事件提交也不会遗漏；若重放事件已在快照内，前端按消息 `id` / 任务 `id` 去重即可。

```json
{
  "session": {
    "id": "sess_9f2a1c4b8e7d",
    "workspace_id": "default",
    "title": "滨江找房",
    "archived": false,
    "history_generation": 0,
    "compaction_count": 0,
    "created_at": "2026-12-16T04:01:00.123456Z",
    "updated_at": "2026-12-16T04:02:05.654321Z"
  },
  "messages": [
    {
      "id": 1,
      "session_id": "sess_9f2a1c4b8e7d",
      "task_id": "task_1a2b3c4d5e6f",
      "role": "user",
      "kind": "prompt",
      "content": [
        {
          "type": "text",
          "text": "帮我看看这套房的户型图"
        },
        {
          "type": "image",
          "mime_type": "image/png",
          "placeholder": "[附带 1 张图片：floorplan.png]"
        }
      ],
      "details": null,
      "attachments": [
        {
          "filename": "floorplan.png",
          "mime_type": "image/png",
          "size_bytes": 68,
          "placeholder": "[附带 1 张图片：floorplan.png]"
        }
      ],
      "usage": null,
      "stop_reason": null,
      "truncated": false,
      "created_at": "2026-12-16T04:02:00.111111Z"
    },
    {
      "id": 2,
      "session_id": "sess_9f2a1c4b8e7d",
      "task_id": "task_1a2b3c4d5e6f",
      "role": "assistant",
      "kind": "assistant",
      "content": [
        {
          "type": "text",
          "text": "你更倾向通勤靠近哪条地铁线？"
        }
      ],
      "details": null,
      "attachments": [],
      "usage": {
        "input_tokens": 120,
        "output_tokens": 18,
        "total_tokens": 138,
        "cache_read_tokens": null,
        "cache_write_tokens": null
      },
      "stop_reason": "stop",
      "truncated": false,
      "created_at": "2026-12-16T04:02:05.654321Z"
    }
  ],
  "has_more": false,
  "next_before_message_id": null,
  "active_task": {
    "id": "task_1a2b3c4d5e6f",
    "session_id": "sess_9f2a1c4b8e7d",
    "client_request_id": "req_001",
    "history_generation": 0,
    "status": "running",
    "step_count": 0,
    "stop_requested": false,
    "error_code": null,
    "error_message": null,
    "created_at": "2026-12-16T04:02:00.111111Z",
    "updated_at": "2026-12-16T04:02:00.111111Z"
  },
  "pending_approval": null,
  "approval_history": [],
  "inbox_items": [],
  "compaction_summary": null,
  "context_metrics": {
    "context_tokens": 128000,
    "output_tokens": 4096,
    "input_budget_tokens": 123904,
    "latest_input_tokens": 120,
    "latest_output_tokens": 18,
    "latest_total_tokens": 138,
    "total_usage": {
      "input_tokens": 120,
      "output_tokens": 18,
      "total_tokens": 138,
      "cache_read_tokens": null,
      "cache_write_tokens": null
    },
    "compaction_usage": null,
    "compaction_count": 0
  },
  "history_generation": 0,
  "event_cursor": {
    "buffer_instance_id": "buf_0a1b2c3d4e5f",
    "seq": 4
  },
  "model_configured": true,
  "model_config_hint": null
}
```

### 字段隐私与脱敏规则

- **不外发给前端或 SSE**：`meta_json`、`structured_json`、`request_hash`、`boot_id`、`active_task_slot`、`workspace_state_hash`、附件 `sha256`、思考签名 `signature`、图片 `data_base64`。
- **不发送给模型**：模型请求仅由白名单字段构造（`role` 与 `text`/`thinking`/`tool_call`/`tool_result` 块），仅当前次推理请求在内存中携带 `ImageBlock.data_base64`；数据库只持久化占位文本（如 `[附带 1 张图片：floorplan.png]`）与安全元信息，历史回查和后续轮次绝不携带图片二进制。
- **派生用量**：`context_metrics` 直接由有效 `assistant` 消息的 `usage_json` 与 `compactions` 表的 `usage_json` 派生，不在 `sessions`/`tasks` 冗余缓存。

## 5. 发送消息（短请求提交后异步执行）

### `POST /api/workspaces/{workspace_id}/sessions/{session_id}/messages`

```json
{
  "client_request_id": "req_001",
  "history_generation": 0,
  "text": "帮我看看这套房的户型图",
  "attachments": [
    {
      "filename": "floorplan.png",
      "mime_type": "image/png",
      "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    }
  ]
}
```

- `client_request_id`：必填，去空白后长度 `1..128`。
- `history_generation`：必填，非负整数，必须等于当前会话的 `history_generation`；不匹配返回 `409 stale_history_generation`。
- `text`：可选（默认 `""`），最长 `16000` 字符；`text.strip()` 与 `attachments` 不能同时为空。
- `attachments`：可选（默认 `[]`），最多 `4` 张图片，`mime_type` 须为 `image/*`，单张解码后不超过 `5 MiB`。校验失败（`422`）时服务端剥离 `input` 字段，不回显 base64 原文。
- **执行顺序**：
  1. 校验工作区与会话存在（`404`）且未归档（`409`）。
  2. 检查模型是否已配置；未配置时在**任何持久化之前**返回 `503 model_not_configured`。
  3. 锁定会话行（`SELECT ... FOR UPDATE`），按以下顺序校验：
     - `history_generation != session.history_generation` → `409 stale_history_generation`
     - 同 `(session_id, history_generation, client_request_id)` 已存在且内容摘要一致 → `200 OK`（`deduplicated: true`，不新建任务、不重复调用模型）
     - 同 `(session_id, history_generation, client_request_id)` 已存在但内容摘要不同 → `409 request_id_conflict`
     - 会话已有 `running` 或 `waiting_approval` 任务（同时受 `UNIQUE (session_id, active_task_slot)` 约束保护）→ `409 active_task_exists`
  4. 同事务写入 `tasks(status='running', active_task_slot=1)` 与 `messages(role='user', kind='prompt')`（不含 `data_base64`）并提交。
  5. **提交后**发布 `task.updated` 与 `message.committed` 事件，再异步派发后台执行。
  6. 若派发失败，立即以独立事务将任务收尾为 `failed`（`error_code='dispatch_failed'`，`active_task_slot=NULL`），提交后发布 `task.updated`，并返回 `503 dispatch_failed`。
- **原生追问结束语义**：模型以纯文本（含追问）正常结束时，持久化 `assistant` 消息并将任务置为 `completed`（不设 `waiting_answer` 中间态）。

### 成功响应（新建 `202 Accepted` / 同内容重放 `200 OK`）

```json
{
  "accepted": true,
  "deduplicated": false,
  "history_generation": 0,
  "task": {
    "id": "task_1a2b3c4d5e6f",
    "session_id": "sess_9f2a1c4b8e7d",
    "client_request_id": "req_001",
    "history_generation": 0,
    "status": "running",
    "step_count": 0,
    "stop_requested": false,
    "error_code": null,
    "error_message": null,
    "created_at": "2026-12-16T04:02:00.111111Z",
    "updated_at": "2026-12-16T04:02:00.111111Z"
  },
  "user_message": {
    "id": 1,
    "session_id": "sess_9f2a1c4b8e7d",
    "task_id": "task_1a2b3c4d5e6f",
    "role": "user",
    "kind": "prompt",
    "content": [
      {
        "type": "text",
        "text": "帮我看看这套房的户型图"
      },
      {
        "type": "image",
        "mime_type": "image/png",
        "placeholder": "[附带 1 张图片：floorplan.png]"
      }
    ],
    "details": null,
    "attachments": [
      {
        "filename": "floorplan.png",
        "mime_type": "image/png",
        "size_bytes": 68,
        "placeholder": "[附带 1 张图片：floorplan.png]"
      }
    ],
    "usage": null,
    "stop_reason": null,
    "truncated": false,
    "created_at": "2026-12-16T04:02:00.111111Z"
  },
  "event_cursor": {
    "buffer_instance_id": "buf_0a1b2c3d4e5f",
    "seq": 2
  }
}
```

## 6. 命令错误响应与语义

除 Pydantic 参数校验 `422` 外，所有业务/状态错误统一使用 `{"detail": {"code": "...", "message": "...", ...}}`：

```json
{
  "detail": {
    "code": "active_task_exists",
    "message": "当前会话仍有进行中的任务，请等待完成后再发送。",
    "active_task_id": "task_1a2b3c4d5e6f",
    "active_task_status": "running"
  }
}
```

| HTTP | `detail.code` | 触发条件 | 前端建议 |
| --- | --- | --- | --- |
| `404` | `workspace_not_found` | 工作区不存在 | 刷新工作区列表 |
| `404` | `session_not_found` | 会话不存在或不属于当前工作区 | 回到工作区默认视图 |
| `409` | `session_archived` | 向已归档会话发消息或修改标题 | 提示只读并切换会话 |
| `409` | `session_has_active_task` | 归档仍有 `running`/`waiting_approval` 任务的会话 | 提示先等待或中止任务 |
| `409` | `stale_history_generation` | 请求 `history_generation` 与当前会话不一致（含回退后的旧请求迟到） | 保留输入，重拉 `SessionView`，**禁止换代次自动重发** |
| `409` | `request_id_conflict` | 同代次同 `client_request_id` 但文本或附件内容不同 | 提示冲突并重拉 `SessionView`，**禁止静默重发** |
| `409` | `active_task_exists` | 同会话已有 `running`/`waiting_approval` 任务 | 保留输入，展示活跃任务状态 |
| `422` | *(FastAPI validation)* | 参数不合法（如空消息、非图片附件、未知字段）；已剥离 `input` | 展示字段错误提示 |
| `503` | `model_not_configured` | 未配置可用模型，持久化前拦截 | 禁用发送并显示配置指引 |
| `503` | `dispatch_failed` | 任务已落库但异步派发失败，已自动收尾为 `failed` | 重拉 `SessionView`，由用户决定是否重试 |
| `503` | `database_unavailable` | 数据库临时故障 | 提示稍后重试 |
| `503` | `legacy_v1_database_detected` | 误连 V1 旧库 | 停止操作，提示切换至独立 V2 库 |

**后续工单预留错误码（#62 尚未挂载对应路由）**：`approval_not_found`、`approval_already_resolved`、`approval_executing`、`task_not_running`、`task_not_waiting_approval`、`rewind_preview_stale`。

## 7. 单会话 SSE 事件流与水位契约

### `GET /api/workspaces/{workspace_id}/sessions/{session_id}/events`

- 订阅参数（支持 `Last-Event-ID` 请求头或查询参数，查询参数优先）：
  - `buffer_instance_id`: 事件缓冲实例标识（如 `buf_0a1b2c3d4e5f`）
  - `after_seq`: 已接收的最大序号（非负整数，快照无事件时为 `0`）
  - `Last-Event-ID`: 格式 `{buffer_instance_id}:{seq}`（如 `buf_0a1b2c3d4e5f:4`）
- 响应头：`Content-Type: text/event-stream; charset=utf-8`、`Cache-Control: no-store`、`X-Accel-Buffering: no`。
- 心跳：每 `15` 秒发送 SSE 注释 `: keepalive\n\n`（测试应用可调短）。

### 事件 ID 与水位 JSON 格式

- `event_id` 固定为 `"{buffer_instance_id}:{seq}"`，同时写入 SSE `id:` 行。
- `seq` 为单个缓冲实例内从 `1` 开始的单调递增整数；尚无事件时快照水位为 `{"buffer_instance_id": "buf_...", "seq": 0}`。

```json
{
  "event_id": "buf_0a1b2c3d4e5f:3",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 3,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "message.delta",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "temp_message_id": "tmp_task_1a2b3c4d5e6f_0",
    "role": "assistant",
    "delta": "你更倾向"
  }
}
```

### 事件类型与前端合并规则

| `event` / `type` | 何时触发 | `payload` 关键字段 | 前端处理 |
| --- | --- | --- | --- |
| `task.updated` | DB 提交任务创建或状态变化后 | `task: TaskView` | 按 `task.id` 更新 `active_task`（终态时清空或更新提示） |
| `message.delta` | 模型流式输出临时文本片（不落库） | `task_id`, `temp_message_id`, `role`, `delta` | 在临时气泡中按 `temp_message_id` 追加展示 |
| `message.committed` | DB 提交正式消息后 | `message: MessageView`, `replaces_temp_message_id: string \| null` | 移除对应 `temp_message_id` 临时气泡，按 `message.id` 幂等插入/替换正式消息 |
| `message.discarded` | 流中断或模型异常丢弃临时回复后 | `task_id`, `temp_message_id`, `reason` | 移除对应 `temp_message_id` 临时气泡 |
| `sync_required` | `buffer_instance_id` 不匹配、缓冲滚出或游标越界（不占 `seq`、不写 SSE `id:`） | `reason`, `current_cursor: EventCursorView` | 重新拉取 `GET .../sessions/{session_id}` 对齐 DB 真值并更新本地水位 |

**后续工单预留事件类型（#62 不产生）**：`approval.updated`、`inbox.updated`、`compaction.updated`、`tool.progress`。

### SSE 帧示例

```text
id: buf_0a1b2c3d4e5f:1
event: task.updated
data: {"event_id":"buf_0a1b2c3d4e5f:1","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":1,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"task.updated","payload":{"task":{"id":"task_1a2b3c4d5e6f","session_id":"sess_9f2a1c4b8e7d","client_request_id":"req_001","history_generation":0,"status":"running","step_count":0,"stop_requested":false,"error_code":null,"error_message":null,"created_at":"2026-12-16T04:02:00.111111Z","updated_at":"2026-12-16T04:02:00.111111Z"}}}

id: buf_0a1b2c3d4e5f:2
event: message.committed
data: {"event_id":"buf_0a1b2c3d4e5f:2","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":2,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"message.committed","payload":{"replaces_temp_message_id":null,"message":{"id":1,"session_id":"sess_9f2a1c4b8e7d","task_id":"task_1a2b3c4d5e6f","role":"user","kind":"prompt","content":[{"type":"text","text":"帮我看看滨江一居室"}],"details":null,"attachments":[],"usage":null,"stop_reason":null,"truncated":false,"created_at":"2026-12-16T04:02:00.111111Z"}}}

id: buf_0a1b2c3d4e5f:3
event: message.delta
data: {"event_id":"buf_0a1b2c3d4e5f:3","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":3,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"message.delta","payload":{"task_id":"task_1a2b3c4d5e6f","temp_message_id":"tmp_task_1a2b3c4d5e6f_0","role":"assistant","delta":"你更倾向"}}

id: buf_0a1b2c3d4e5f:4
event: message.committed
data: {"event_id":"buf_0a1b2c3d4e5f:4","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":4,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"message.committed","payload":{"replaces_temp_message_id":"tmp_task_1a2b3c4d5e6f_0","message":{"id":2,"session_id":"sess_9f2a1c4b8e7d","task_id":"task_1a2b3c4d5e6f","role":"assistant","kind":"assistant","content":[{"type":"text","text":"你更倾向靠近哪条地铁线？"}],"details":null,"attachments":[],"usage":{"input_tokens":120,"output_tokens":18,"total_tokens":138,"cache_read_tokens":null,"cache_write_tokens":null},"stop_reason":"stop","truncated":false,"created_at":"2026-12-16T04:02:05.654321Z"}}}

id: buf_0a1b2c3d4e5f:5
event: task.updated
data: {"event_id":"buf_0a1b2c3d4e5f:5","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":5,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"task.updated","payload":{"task":{"id":"task_1a2b3c4d5e6f","session_id":"sess_9f2a1c4b8e7d","client_request_id":"req_001","history_generation":0,"status":"completed","step_count":0,"stop_requested":false,"error_code":null,"error_message":null,"created_at":"2026-12-16T04:02:00.111111Z","updated_at":"2026-12-16T04:02:05.654321Z"}}}

event: sync_required
data: {"event_id":"buf_0a1b2c3d4e5f:5","buffer_instance_id":"buf_0a1b2c3d4e5f","seq":5,"session_id":"sess_9f2a1c4b8e7d","history_generation":0,"type":"sync_required","payload":{"reason":"buffer_instance_mismatch","current_cursor":{"buffer_instance_id":"buf_0a1b2c3d4e5f","seq":5}}}
```

## 8. 最小公开内核扩展入口（供后续工单复用）

- **模型协议层 `app.llm`**：`ModelProvider`（`generate` + `stream`）、`ModelRequest`（严格字段白名单 `extra="forbid"`）、`ModelMessage`、基础内容块（`TextBlock`、`ThinkingBlock`、`ImageBlock`、`ToolCallBlock`、`ToolResultBlock`）、`ModelStreamEvent`（`TextDeltaEvent`、`ThinkingDeltaEvent`、`ToolCallEvent`、`ResponseCompletedEvent`）、`TokenUsage`、`ModelProtocolError`。
- **通用内核 `app.agent_core`**：
  - `storage.py`（内核内唯一访问 `app.db` 的模块）：六表迁移 `KERNEL_SESSION_SCHEMA_MIGRATION`（`version=2, name="kernel_session_schema"`）、`initialize_kernel_schema`、`initialize_kernel_database`、`load_scope_session_stats`、`delete_scope_records`，以及会话/任务/消息/审批/引导/压缩基础读写。
  - `models.py`：`ToolSpec`、`ToolExecutionResult`、`ToolRegistry`、`ContextPolicy`、`ApprovalPolicy`、`CompactionPolicy` 等最小接口，以及同构公开 View DTO。
  - `events.py`：`SessionEventBus`（每会话独立有界环形缓冲、线程安全发布、`current_cursor()` 先于 DB 查询避免快照到订阅丢事件）。
  - `runtime.py`：`AgentKernel`（`submit_message` 短请求事务 + 提交后发布 + 异步派发、`boot_id`、`dispatcher` 注入点）。
- **租房适配层 `app.rental_agent`**：组合 `workspaces` 统计与同事务级联清理、迁移版本 `1+2`、模型可用状态与预算配置（`create_v2_app` 默认无内置假模型）。

## 9. 离线可控测试应用启动命令

仅用于本地开发与页面验收，脚本模型位于 `backend/tests/support/`，**不会**进入运行时 `backend/app/`：

```powershell
# 在 backend/ 目录下启动（默认使用独立临时 SQLite 与 Chroma 目录，不碰 .env 或现有数据）
uv run --locked python -m tests.support.v2_test_app --host 127.0.0.1 --port 8012 --scenario slow-stream --delay-ms 120
```

支持的参数：

- `--scenario slow-stream`（默认）：分片慢流输出并最终按真实消息 ID 替换；若消息文本包含 `[error]` 则模拟流中异常并丢弃临时气泡、将任务收尾为 `failed`；若包含 `[followup]` 则返回原生追问并直接结束任务。
- `--scenario error`：每次请求在流中输出首片后抛出 `ModelProtocolError`。
- `--scenario followup`：输出原生追问并置任务 `completed`。
- `--scenario unconfigured`：不注入模型，`GET /api/v2/status` 返回 `model_configured: false`，发消息返回 `503 model_not_configured`。
- `--db-path <path>` / `--chroma-path <path>`：可选显式指定测试专用持久化目录（重启验收时复用同一路径，切勿指向 V1 或正式库）。
