# Agent V2 工具进度与搜索结果契约（#64）

本文档冻结 #64（首次只读找房循环）中通用内核 `tool.progress` 事件、持久化 `tool_result` 消息的公开 `details` 结构、`search_listings` 三通道边界，以及前端状态合并与展示约定。字段口径对照以下实现：

- `backend/app/agent_core/runtime.py`（`_emit_tool_progress`、`_persist_and_publish_tool_result`、`_invoke_tool_safely`、`_execute_tool_batch`）
- `backend/app/agent_core/models.py`（`to_message_view`、`build_model_messages`、`ToolExecutionResult`）
- `backend/app/agent_core/storage.py`（`commit_assistant_tool_calls`、`commit_tool_result_message`）
- `backend/app/rental_agent/search.py`（`SEARCH_LISTINGS_TOOL_NAME`、`_build_applied_criteria`、`_package_search_result`）
- `backend/app/rental/search_service.py`（`SearchStats`、`_project_listing`、`project_item_for_model`、`evaluate_listings_search`）
- `backend/tests/test_v2_search_api.py`（离线 HTTP/SSE 端到端测试）

> 范围说明：本文档仅覆盖 #64 只读工具循环与 `search_listings` 展示契约。审批挂起/批准/拒绝、批量保存、修改要求、引导与回退仍由各自工单实现，前端不得基于预留状态或 `approval_required` 错误提前渲染审批或保存按钮。

## 1. 三通道分离与不外发字段

| 通道            | 落库/传输位置                                                                      | 用途                            | 约束                                                                                                                                                                                                                                                                                                                                                                                                            |
| --------------- | ---------------------------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_content` | `messages.content_json` → `MessageView.content[0].content`                         | 仅发给模型继续推理              | `search_listings` 的匹配项与待补全项可带短标签 `tags`，单套省略 `url`、`photo_url`、`source_note` 及 `null` 字段。排除项不带标签，最多保留 25 条并带 `excluded_truncated`。`source_statuses` 仅透出白名单字段与安全 `reason`，`partial_failures` 仅透出 `{ code, reason }`，不含 `platform_snapshots`。 |
| `details`       | `messages.details_json` → `MessageView.details` 与 `tool.progress.payload.details` | 面向界面的公开可读详情          | 保留全量 `excluded`、`url`、`photo_url`、`source_note` 与 `tags`，由内核补充 `call_index`、`completion_order`、`tool_call_id`、`tool_name`、`duration_ms`、`is_error`；**注意**：`MessageView.details` 不含 `batch_message_id`（该字段仅存在于 `meta_json` 与 `tool.progress`）；后端仅向公开通道投影 `partial_failures` 的安全字段 `{ code, reason }`，不展示原始 `message`、`setup_command` 或宿主字段 |
| `structured`    | 仅 `messages.structured_json`                                                      | 宿主后续工单（如 #65 保存）读取 | **严禁**出现在 SSE、`SessionView` 或前端渲染结果中（含 `workspace_id`、`match_ids`、`pending_ids`、`excluded_ids`、`platform_snapshots`）                                                                                                                                                                                                                                                                       |

工作区和平台搜索的 `matches`、`pending_confirmation` 每套最多返回 6 个来源标签，每个 2～10 个字符，超长整条略过，没有合适的标签时省略 `tags`。标签只说明来源如何描述房源，不改变筛选或核验状态。例如“阳台”无法证明是独立阳台，缺少标签也不能推断没有阳台。界面详情和后端快照仍保留原有数据。

平台来源的原始 `message`、`setup_command` 与查询异常原文仅保留在宿主 `structured` 中。模型、会话快照和 SSE 共享来源状态白名单，异常摘要和 `reason` 使用按状态或错误码选择的固定中文提示。

`rental_knowledge` 先核对引用是否属于本次检索结果，越界时返回 `unverified_citations`。当模型标记 `insufficient=true` 时，服务端统一返回 `NO_EVIDENCE`，清空引用并保留检索到的证据片段供核对。

前端渲染额外执行防御性剥离，永不展示：`structured`、`structured_json`、`platform_snapshots`、`meta_json`、`request_hash`、`boot_id`、`active_task_slot`、`workspace_state_hash`、`signature`、`data_base64`、`sha256`、`setup_command`。同时会话消息中的 `search_listings` 卡片不自动请求外部 `photo_url` 图片，仅对 `http:`/`https:` 协议的 `url` 提供 `rel="noopener noreferrer"` 原链接。

## 2. 批次顺序与 `tool.progress` SSE 事件

### 2.1 后端事件序列

1. 助手本批工具调用落库后，先广播 `message.committed`（`role: "assistant"`，消息 `id` 即 `batch_message_id`，含按调用序排列的 `tool_call` 块）与 `task.updated`（`step_count` 递增）。
2. 纯只读批次动态补位执行（默认并发上限 `4`）：
   - 启动时广播 `tool.progress`（`status: "started"`, `stage: "started"`, `completion_order: null`）。
   - 执行中通过 `report_progress(stage, data)` 广播 `tool.progress`（`status: "progress"`, `completion_order: null`）。内核 `_sanitize_progress_data` 会剔除保留键、`summary`（单独提取至顶层）和 `structured`。
   - 结束时**先写 DB**（按真实完成序分配 `completion_order = 1, 2, ...` 并追加 `tool_result` 消息），**再广播**终态 `tool.progress`（`status: "completed" | "failed" | "skipped" | "blocked"`，携带 `completion_order` 与 `duration_ms`），**紧接着广播** `message.committed`（`role: "tool_result"`, `replaces_temp_message_id: null`）。
3. **排序口径**：数据库与界面按**真实完成序**（`completion_order`、`messages.id` 递增）展示；模型上下文组装（`build_model_messages`）则按原 `tool_call` 调用序配对重排。`call_index` 为 `0` 基索引，界面展示为 1 基「调用 #N」（DOM 保留 `data-call-index` 原值）；`completion_order` 为 `1` 基索引，界面展示为「完成 #M」（DOM 保留 `data-completion-order` 原值）。

### 2.2 `tool.progress` 冻结示例

#### 启动（`started`）

```json
{
  "event_id": "buf_0a1b2c3d4e5f:3",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 3,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "tool.progress",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "batch_message_id": 2,
    "step_number": 1,
    "tool_call_id": "t3_plat",
    "tool_name": "search_listings",
    "call_index": 1,
    "completion_order": null,
    "status": "started",
    "stage": "started",
    "summary": null,
    "details": null,
    "is_error": false,
    "duration_ms": null
  }
}
```

#### 工作区进度（`workspace_search`）

```json
{
  "event_id": "buf_0a1b2c3d4e5f:4",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 4,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "tool.progress",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "batch_message_id": 2,
    "step_number": 1,
    "tool_call_id": "t3_ws",
    "tool_name": "search_listings",
    "call_index": 0,
    "completion_order": null,
    "status": "progress",
    "stage": "workspace_search",
    "summary": "正在全量筛选工作区候选房源（共 12 套）",
    "details": {
      "scope": "workspace",
      "candidate_count": 12
    },
    "is_error": false,
    "duration_ms": null
  }
}
```

#### 平台进度（`source_started` 与 `source_completed`）

```json
{
  "event_id": "buf_0a1b2c3d4e5f:5",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 5,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "tool.progress",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "batch_message_id": 2,
    "step_number": 1,
    "tool_call_id": "t3_plat",
    "tool_name": "search_listings",
    "call_index": 1,
    "completion_order": null,
    "status": "progress",
    "stage": "source_started",
    "summary": "正在查询外部平台房源（杭州）",
    "details": {
      "scope": "platform",
      "city": "杭州",
      "providers": ["guanyu", "fang"],
      "keyword": null
    },
    "is_error": false,
    "duration_ms": null
  }
}
```

```json
{
  "event_id": "buf_0a1b2c3d4e5f:6",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 6,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "tool.progress",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "batch_message_id": 2,
    "step_number": 1,
    "tool_call_id": "t3_plat",
    "tool_name": "search_listings",
    "call_index": 1,
    "completion_order": null,
    "status": "progress",
    "stage": "source_completed",
    "summary": "房天下 查询异常：该来源当前不可用或查询失败",
    "details": {
      "scope": "platform",
      "provider": "fang",
      "source_status": {
        "provider": "fang",
        "label": "房天下",
        "status": "unavailable",
        "count": 0,
        "cache_status": "none",
        "reason": "该来源当前不可用或查询失败",
        "stale": false,
        "revalidating": false
      }
    },
    "is_error": false,
    "duration_ms": null
  }
}
```

#### 结束态（`completed` / `failed` / `skipped` / `blocked`）

```json
{
  "event_id": "buf_0a1b2c3d4e5f:7",
  "buffer_instance_id": "buf_0a1b2c3d4e5f",
  "seq": 7,
  "session_id": "sess_9f2a1c4b8e7d",
  "history_generation": 0,
  "type": "tool.progress",
  "payload": {
    "task_id": "task_1a2b3c4d5e6f",
    "batch_message_id": 2,
    "step_number": 1,
    "tool_call_id": "t3_ws",
    "tool_name": "search_listings",
    "call_index": 0,
    "completion_order": 1,
    "status": "completed",
    "stage": "completed",
    "summary": "工作区候选房源：合格 1 套，待补全 0 套，排除 0 套",
    "details": {
      "scope": "workspace",
      "source_label": "工作区候选房源",
      "call_index": 0,
      "completion_order": 1,
      "tool_call_id": "t3_ws",
      "tool_name": "search_listings",
      "duration_ms": 14,
      "is_error": false
    },
    "is_error": false,
    "duration_ms": 14
  }
}
```

### 2.3 前端并发去重与接替规则

- **唯一键**：`task_id + batch_message_id + call_index + tool_call_id`（格式 `${task_id}:${batch_message_id}:${call_index}:${tool_call_id}`）。
- **状态单调性**：同一键内，终态进度（`completed` / `failed` / `skipped` / `blocked`，优先级 `3`）不可被后到的 `progress`（`2`）或 `started`（`1`）覆盖降级；`source_completed` 按 `provider` 累积到 `sourceStatuses`，保留各来源最新状态与完成顺序。
- **并发展示排序**：按 `(taskId, batchMessageId)` 分组；组内已完成（`completion_order !== null`）优先按 `completion_order ASC, call_index ASC` 排列，进行中按 `call_index ASC` 排列。
- **正式结果接替**：收到 `message.committed`（`role === "tool_result"`）时，根据消息 `task_id`、在已加载 `messages` 中向前定位的最近所属 `assistant` `tool_call` 消息 ID（即 `batch_message_id`）、`details.call_index` 与 `tool_call_id` 移除对应临时进度项；若正式 `tool_result` 消息已存在或任务已进入 `terminalTaskIds`，则忽略迟到的 `tool.progress`。
- **水位与快照恢复**：兼容既有 `buffer_instance_id` + `seq` 水位与 `history_generation` 校验。会话切换、`closeSession`、`replace`/`resync` 快照均清空临时 `toolProgress`（以数据库已提交消息为准）；`prepend` 翻页保留当前活跃 `toolProgress`；任务进入终态（`completed`/`failed`/`stopped`/`interrupted`）时清除该任务残留的临时进度。

## 3. `search_listings` 公开 `details` 冻结示例

### 3.1 成功结果（含临时覆盖、待补全、排除、费用缺失、报价/雷区冲突与部分失败）

```json
{
  "scope": "platform",
  "source_label": "外部平台房源",
  "summary": "外部平台房源：合格 1 套，待补全 1 套，排除 2 套（第 1 页，部分来源结果）",
  "applied_criteria": {
    "long_term": {
      "city": "杭州",
      "max_monthly_rent_cny": 4000,
      "lease_months": 6,
      "destination_address": "滨江区网商路599号"
    },
    "effective": {
      "city": "杭州",
      "max_monthly_rent_cny": 4000,
      "lease_months": 6,
      "district": "滨江区",
      "district_max_rent_overrides": {
        "滨江区": 4500
      },
      "exclude_ids": ["ref_3900"],
      "keyword": null,
      "destination_address": "滨江区网商路599号",
      "page": 1,
      "page_size": 20,
      "sort_by": "rent_asc"
    },
    "temporary_overrides": {
      "district": "滨江区",
      "district_max_rent_overrides": {
        "滨江区": 4500
      },
      "exclude_ids": ["ref_3900"]
    }
  },
  "empty_reason": null,
  "partial": true,
  "cache_status": "live",
  "source_statuses": [
    {
      "provider": "guanyu",
      "label": "龙湖冠寓",
      "status": "ok",
      "count": 4,
      "cache_status": "live",
      "stale": false,
      "revalidating": false,
      "updated_at": "2026-12-16T04:00:00Z"
    },
    {
      "provider": "fang",
      "label": "房天下",
      "status": "unavailable",
      "count": 0,
      "cache_status": "none",
      "reason": "该来源当前不可用或查询失败",
      "stale": false,
      "revalidating": false
    }
  ],
  "district_search": {
    "mode": "district_priority",
    "destination_address": "滨江区网商路599号",
    "company_district": "滨江区",
    "adjacent_districts": ["西湖区", "萧山区"],
    "used_city_fallback": false,
    "sort_basis": "district_then_rent",
    "available_districts": ["滨江区", "西湖区"],
    "effective_districts": ["滨江区"]
  },
  "stats": {
    "total_candidates_scanned": 4,
    "matched_count": 1,
    "pending_count": 1,
    "excluded_count": 2,
    "cheapest_qualified": {
      "id": "p_bj_4400",
      "title": "滨江江景大一居",
      "monthly_rent_cny": 4400,
      "district": "滨江区",
      "snapshot_date": "2026-12-16",
      "source_kind": "external",
      "stats_scope": "partial_query_page"
    },
    "cheapest_pending": {
      "id": "p_bj_3100_unknown",
      "title": "滨江低价未知租期开间",
      "monthly_rent_cny": 3100,
      "district": "滨江区",
      "snapshot_date": "2026-12-15",
      "source_kind": "external",
      "stats_scope": "partial_query_page",
      "missing_fields": ["min_lease_months"]
    },
    "scope_coverage": "page",
    "is_partial_page": true,
    "page": 1,
    "page_size": 20,
    "has_more": false,
    "stats_scope": "partial_query_page",
    "display_scope": "query_page",
    "matched_returned_count": 1,
    "pending_returned_count": 1
  },
  "partial_failures": [
    {
      "code": "source_timeout",
      "reason": "外部平台房源查询超时，请稍后重试。"
    }
  ],
  "matches": [
    {
      "id": "p_bj_4400",
      "title": "滨江江景大一居",
      "city": "杭州",
      "district": "滨江区",
      "layout": "1室1厅",
      "area_sqm": 38,
      "monthly_rent_cny": 4400,
      "min_lease_months": 6,
      "source_kind": "external",
      "source_name": "龙湖冠寓",
      "snapshot_date": "2026-12-16",
      "availability_status": "unknown",
      "verification_status": "quote_conflict",
      "needs_verification": true,
      "verification_note": "报价冲突：已确认月租 4400 元，平台最新区间 4500-4600 元，请核对",
      "rent_quote_conflict": true,
      "confirmed_fields": ["monthly_rent_cny"],
      "known_costs": {
        "monthly_known_total_cny": 4550,
        "first_month_known_outlay_cny": 8950,
        "unknown_fields": ["agency_fee_cny"]
      },
      "location_status": "has_address",
      "commute": {
        "status": "ok",
        "duration_seconds": 1500,
        "distance_meters": 4200,
        "coord_precision": "exact"
      },
      "dealbreaker_conflicts": ["绝不接受顶楼"],
      "source_note": "按 2026-12-16 查询快照展示，联系前请核实最新报价",
      "provider": "guanyu",
      "reference": "ref_4400",
      "queried_at": "2026-12-16T04:00:00Z",
      "rent_range": [4500, 4600],
      "snapshot_fallback": true,
      "match_tier": "exact",
      "floor": "顶楼",
      "tags": ["近地铁", "电梯"],
      "url": "https://example.com/gy/4400",
      "photo_url": "https://example.com/secret-host-photo.jpg"
    }
  ],
  "pending_confirmation": [
    {
      "id": "p_bj_3100_unknown",
      "title": "滨江低价未知租期开间",
      "city": "杭州",
      "district": "滨江区",
      "layout": "1室0厅",
      "area_sqm": 25,
      "monthly_rent_cny": 3100,
      "min_lease_months": null,
      "source_kind": "external",
      "source_name": "龙湖冠寓",
      "snapshot_date": "2026-12-15",
      "availability_status": "unknown",
      "verification_status": "snapshot_fallback_unverified",
      "needs_verification": true,
      "verification_note": "按 2026-12-15 查询快照保存，实时核验未命中，在租状态待核实",
      "rent_quote_conflict": false,
      "confirmed_fields": [],
      "known_costs": {
        "monthly_known_total_cny": 3100,
        "first_month_known_outlay_cny": 3100,
        "unknown_fields": [
          "monthly_management_fee_cny",
          "agency_fee_cny",
          "deposit_cny"
        ]
      },
      "location_status": "missing_address_and_district",
      "commute": {
        "status": "missing_origin",
        "duration_seconds": null,
        "distance_meters": null,
        "coord_precision": null,
        "reason": "缺少地址与有效区位，未合成坐标或距离"
      },
      "dealbreaker_conflicts": [],
      "source_note": null,
      "provider": "guanyu",
      "reference": "ref_3100",
      "queried_at": "2026-12-15T04:00:00Z",
      "rent_range": [3100, 3100],
      "snapshot_fallback": true,
      "missing_fields": ["min_lease_months"],
      "url": "https://example.com/gy/3100",
      "photo_url": null
    }
  ],
  "excluded": [
    {
      "id": "p_bj_3900",
      "title": "滨江地铁精装一居",
      "city": "杭州",
      "district": "滨江区",
      "monthly_rent_cny": 3900,
      "min_lease_months": 6,
      "source_kind": "external",
      "source_name": "龙湖冠寓",
      "snapshot_date": "2026-12-16",
      "availability_status": "unknown",
      "verification_status": "platform_snapshot",
      "needs_verification": false,
      "verification_note": null,
      "rent_quote_conflict": false,
      "confirmed_fields": [],
      "known_costs": {
        "monthly_known_total_cny": 3900,
        "first_month_known_outlay_cny": 3900,
        "unknown_fields": [
          "monthly_management_fee_cny",
          "agency_fee_cny",
          "deposit_cny"
        ]
      },
      "location_status": "has_address",
      "commute": {
        "status": "not_requested",
        "duration_seconds": null,
        "distance_meters": null,
        "coord_precision": null
      },
      "dealbreaker_conflicts": [],
      "provider": "guanyu",
      "reference": "ref_3900",
      "exclusion_reasons": [
        {
          "code": "excluded_by_request",
          "label": "仅本次排除",
          "detail": "租客要求本次排除该房源（未修改工作区长期条件或预约）"
        }
      ]
    }
  ],
  "warnings": [
    "结果包含实时核验未命中的查询快照，在租状态待核实。",
    "存在已确认月租与平台最新报价区间不一致的报价冲突，请核对。",
    "部分房源命中硬性雷区关键词，需进一步核实。",
    "平台仅返回当前查询页（第 1 页）且部分来源失败或未完成，无全站抓全证据；数量与最低月租仅基于本次成功返回记录，不代表平台全量最低价。"
  ],
  "call_index": 1,
  "completion_order": 2,
  "tool_call_id": "t3_plat",
  "tool_name": "search_listings",
  "duration_ms": 128,
  "is_error": false
}
```

### 3.2 错误 / 拦截 / 跳过结果示例

- 缺少必需条件（`missing_search_criteria`）：

```json
{
  "status": "failed",
  "summary": "缺少必需找房条件：city, max_monthly_rent_cny，请补充城市、月租预算上限与计划租期。",
  "error_code": "missing_search_criteria",
  "message": "缺少必需找房条件：city, max_monthly_rent_cny，请补充城市、月租预算上限与计划租期。",
  "scope": "platform",
  "missing_fields": ["city", "max_monthly_rent_cny"],
  "call_index": 0,
  "completion_order": 1,
  "tool_call_id": "t_err",
  "tool_name": "search_listings",
  "duration_ms": 2,
  "is_error": true
}
```

- 写操作安全拦截（`approval_required`，#65 接入前不会执行写入）与停止跳过（`skipped`）：仅展示可读状态文案，**不**提供批准/拒绝/保存操作控件。

### 3.3 统计范围、展示范围、`partial_failures` 与旧结果兼容

前端必须将**统计范围（`stats_scope`）**与**展示范围（`display_scope`）**分开表达，避免将平台查询页或部分来源结果误表述为全量统计：

| 字段                                                | 取值                 | 含义与前端文案口径                                                                                             |
| --------------------------------------------------- | -------------------- | -------------------------------------------------------------------------------------------------------------- |
| `stats_scope`                                       | `full_source`        | 工作区已扫描全量候选（即使分页展示，数量与最低月租仍基于全部候选）                                             |
| `stats_scope`                                       | `partial_source`     | 局部来源结果（不代表全量）                                                                                     |
| `stats_scope`                                       | `query_page`         | 外部平台当前查询页（即使第 1 页且无失败也无全站抓全证据，最低月租仅基于本页，不代表平台全量最低价）            |
| `stats_scope`                                       | `partial_query_page` | 外部平台当前查询页且部分来源失败或未完成（最低月租仅基于本次成功返回记录，不代表平台全量最低价）               |
| `display_scope`                                     | `all`                | 展示本次全部匹配记录                                                                                           |
| `display_scope`                                     | `page`               | 工作区分页子集（`has_more` 表示工作区还有更多页）                                                              |
| `display_scope`                                     | `query_page`         | 展示当前外部查询页全部已返回记录                                                                               |
| `display_scope`                                     | `query_page_slice`   | 对当前外部查询页已返回记录做本地展示截取（`has_more` **仅**表示本地展示截取，不暗示存在下一外部页）            |
| `matched_returned_count` / `pending_returned_count` | 非负整数             | 本次实际返回展示的合格/待补全套数                                                                              |
| `partial_failures`                                  | `{ code, reason }[]` | 前端仅保留安全字段 `code` 与 `reason` 用于提示部分来源失效；忽略原始 `message`、`setup_command` 与宿主诊断字段 |

兼容旧结果（缺少上述字段）时：`platform` 默认推断为 `stats_scope: "partial_query_page"`（`partial: true`）或 `"query_page"`（`partial: false`），永不推断为 `full_source`；`workspace` 默认推断为 `"partial_source"`（`partial: true`）或 `"full_source"`（`partial: false`）；`matched_returned_count` / `pending_returned_count` 回退为 `matches.length` / `pending_confirmation.length`；`cheapest_*.stats_scope` 缺省继承 `stats.stats_scope`；`partial_failures` 缺省为空数组。旧结果的 `display_scope` 在平台侧依据 `has_more` 或返回套数小于统计套数推断为 `query_page_slice` / `query_page`（不因外部 `page > 1` 误判为本地截取），工作区侧依据 `has_more`、`is_partial_page`、`page > 1` 或返回套数小于统计套数推断为 `page` / `all`。

## 4. `MessageView` 中的配对与元数据字段

- `assistant` 消息包含 `content: [{ type: "tool_call", id, name, arguments }, ...]`，前端可展示可读来源标签与参数摘要（排除内部保留键）。
- `tool_result` 消息为独立消息行，`id` 按完成顺序递增，`content[0]` 为 `ToolResultBlock`，`details` 含第 3 节结构与 `call_index` / `completion_order` / `tool_call_id` / `tool_name` / `duration_ms` / `is_error`。
- `search_listings` 无合格结果时，`empty_reason` 可取值：`no_source_records`、`no_city_matches`、`no_district_matches`、`all_excluded`、`all_off_market`、`over_budget`、`lease_unconfirmed`、`district_unconfirmed`、`lease_too_short`。
