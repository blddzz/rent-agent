# V2 长期条件与决策记忆审批（#65）

## 离线验收

在 backend 运行 `uv run --offline --no-sync python -m tests.support.v2_test_app --scenario approvals --port 8012`。默认临时 SQLite，默认工作区杭州、月租上限 4500 元、租期 6 个月。两标签打开同一个会话。

- 发 `[budget]` 提议改为 4000 元。批准后同批调用 search_listings，工具消息 details.applied_criteria.effective.max_monthly_rent_cny 为 4000。拒绝后搜索标为 skipped。
- 发 `[memory]` 提议记录“优先选择安静的小区”。批准后 GET /api/workspaces/default/memories 可核对 source_kind 为 agent 的条目。
- 发 `[batch]` 依次修改预算、搜索、记录记忆。第二张卡需要独立决定。等待审批时普通消息“同意”返回 409，不能代替点击。
- 等待预算审批时在工作区手改上限为 4100，再批准原卡。手改值保留，原卡最终 failed。
- 同一张卡两标签并发批准，一方 202，另一方 409。两侧按事件或重新拉取的快照刷新。

## 短请求

`POST /api/workspaces/{workspace_id}/sessions/{session_id}/approvals/{approval_id}/decision`

只在 active_task.status 为 waiting_approval 且 pending_approval.status 为 pending 时提供操作。路径取卡片 workspace_id、session_id、id。task_id 取卡片 task_id，batch_message_id 取卡片 trigger_message_id，history_generation 取会话快照。缺字段时刷新快照。每次点击提供独立的非空 client_request_id（至多 128 字符），decision 仅允许 approve 或 reject。不得回传参数、预览或额外字段。

以下取自本机 HTTP 并发测试，其中一个请求体为

```json
{"task_id":"task_2371f619c3c34f69","batch_message_id":2,"history_generation":0,"client_request_id":"a","decision":"approve"}
```

202 直接返回 ApprovalView。executing 仅表示决定已受理，批准和拒绝均先禁用操作，等待最终回执。若 SSE 已先到达终态，迟到的 HTTP 响应不能把状态改回 executing。

```json
{"id":"approval_534c07e59c91474fbbbd0bfe0433dfd2","session_id":"sess_ee67151da7bd4a9b","workspace_id":"default","task_id":"task_2371f619c3c34f69","tool_call_id":"budget_0","tool_name":"update_workspace_preferences","title":"修改长期找房条件","summary":"修改月租上限（元）","arguments":{},"preview":{"before":{"max_monthly_rent_cny":4500},"after":{"max_monthly_rent_cny":4000}},"status":"executing","result":null,"trigger_message_id":2,"created_at":"2026-12-16T07:16:06.066105Z","resolved_at":null}
```

重复点击、旧批次、旧任务或旧代次返回 409（detail.code 为 approval_conflict），跨工作区访问该会话返回 404，参数错误返回 422。冲突或网络结果未知时先拉快照，不自动对下一张卡重试。

## SSE 与快照

沿用会话 /events 的游标和重连协议。实际待审批帧为

```text
id: buf_eebc40513e39:5
event: approval.updated
data: {"event_id":"buf_eebc40513e39:5","buffer_instance_id":"buf_eebc40513e39","seq":5,"session_id":"sess_ee67151da7bd4a9b","history_generation":0,"type":"approval.updated","payload":{"approval":{"id":"approval_534c07e59c91474fbbbd0bfe0433dfd2","session_id":"sess_ee67151da7bd4a9b","workspace_id":"default","task_id":"task_2371f619c3c34f69","tool_call_id":"budget_0","tool_name":"update_workspace_preferences","title":"修改长期找房条件","summary":"修改月租上限（元）","arguments":{},"preview":{"before":{"max_monthly_rent_cny":4500},"after":{"max_monthly_rent_cny":4000}},"status":"pending","result":null,"trigger_message_id":2,"created_at":"2026-12-16T07:16:06.066105Z","resolved_at":null}}}
```

同一时刻 GET 会话快照的 pending_approval 与上面的 payload.approval 完全相同。快照其余字段节选如下。

```json
{"history_generation":0,"active_task":{"id":"task_2371f619c3c34f69","session_id":"sess_ee67151da7bd4a9b","client_request_id":"预算改为4000再搜索","history_generation":0,"status":"waiting_approval","step_count":1,"stop_requested":false,"error_code":null,"error_message":null,"created_at":"2026-12-16T07:16:06.021389Z","updated_at":"2026-12-16T07:16:06.066105Z"}}
```

approval_history 包含当前卡，按 id 合并。pending_approval 也可能是 executing。展示 title、summary、preview.before/after，新增记忆的 before 可为 null。arguments 为空对象。approval.updated 后有 task.updated，落库的工具回执由 message.committed 发送。终态 completed、rejected、failed 只结束当前卡。拒绝或失败会跳过本批余下调用并返回模型重新规划。成功后刷新对应工作区条件或记忆，继续监听同一任务。任务结束后 active_task、pending_approval 为 null，历史卡仍可查。

---

# V2 批量保存与房源导入审批（#66）

## 离线验收

在 `backend/` 运行以下任一命令（默认临时 SQLite，默认工作区杭州、月租上限 4500 元、租期 6 个月、通勤目的地杭州东站）：

- 批量保存：`uv run --offline --no-sync python -m tests.support.v2_test_app --scenario listing-save --port 8012`
  - 发普通消息搜索平台 3 套杭州房源并生成 `save_external_candidate` 审批卡；发 `[batch]` 或 `[followup]` 会在同批追加 `search_listings(scope="workspace")`。
  - 省略 `selected_snapshot_ids` 全选保存；仅勾选部分（如第 1 套）后，未勾选项记 `status: "unauthorized"`（不计为失败），`narrowed: true`，后续 `search_listings` 标记 `skipped`，模型仅重规划一次。
  - 保存后可调用 `PATCH /api/listings/{listing_id}` 确认月租（保留确认值），再次保存更新报价的快照时 `rent_quote_conflict` 为 `true` 且不覆盖已确认月租。
- 部分失败：`uv run --offline --no-sync python -m tests.support.v2_test_app --scenario listing-partial --port 8012`
  - 中间套（`sample_hz_xh_3950`）在单套保存点内写入后触发 `RecoverableListingSaveError`，仅回滚该套，其余两套与逐项回执一并提交。
  - 全选批准得到 `status: "completed"`、`outcome: "partial_success"`，同批后续调用 `skipped`，模型重规划一次；仅勾中间套批准得到 `status: "failed"`、`outcome: "failed"` 且入库 0 套。
- 手动导入：`uv run --offline --no-sync python -m tests.support.v2_test_app --scenario listing-import --port 8012`
  - 发送房源原文后生成 `import_listing` 审批卡，`preview` 为 `{source_text, extracted}`。
  - 批准时可省略 `confirmed_fields` 或附带非空 `ListingCorrection`；入库后保留原文（`source_note`）、提取值（底层列）和确认值（`confirmed_fields[field] = {source_value, value, confirmed_at}`）。

## 冻结契约

### 平台搜索快照标识

`search_listings(scope="platform")` 在 `matches` 与 `pending_confirmation` 每项追加 `snapshot_id`（`listings.compute_snapshot_id(workspace_id, snapshot)`：含 `workspace_id` 与完整序列化快照的 canonical SHA256）。`excluded` 不附带 `snapshot_id`。宿主在消息 `structured_json.platform_snapshots_by_id` 中保存完整快照映射，同时保留 `platform_snapshots`（`provider:reference` 键）兼容既有调用。

入库 ID 统一复用 `listings.workspace_external_id(workspace_id, provider, reference, str(url))`，保留 `Listing.external_source.{provider,reference,url,queried_at,matched_keyword}` 与 `confirmed_fields[field] = {source_value, value, confirmed_at}`。保存直接使用当前工作区、当前会话真实历史的完整本地快照，明示来源、日期与未实时核验状态，审批事务不访问外部平台。

### `save_external_candidate`

- 工具参数：`{"snapshot_ids": string[]}`（1～6 套，非空、无首尾空白、不重复；拒绝伪造、跨工作区、跨会话、篡改、不完整快照及同批重复来源身份）。
- 审批卡 `preview`：

```json
{
  "items": [
    {
      "snapshot_id": "<64-char sha256>",
      "title": "示例·滨江地铁精装一居",
      "city": "杭州",
      "monthly_rent_cny": 3800,
      "source_name": "示例公寓",
      "provider": "guanyu",
      "reference": "sample_hz_bj_3800",
      "url": "https://example.invalid/listings/sample-hz-bj-3800",
      "queried_at": "2026-12-16T04:00:00+00:00",
      "snapshot_date": "2026-12-16",
      "matched_keyword": null,
      "verification_note": "来源：示例公寓，快照日期 2026-12-16，按本地快照保存，未实时核验在租状态，联系前请先核实"
    }
  ]
}
```

- 批准请求：`POST /api/workspaces/{workspace_id}/sessions/{session_id}/approvals/{approval_id}/decision`
  - 原字段不变，新增可选 `selected_snapshot_ids?: string[]`（省略该字段表示兼容全选）。
  - 显式传入 `null`、空数组、重复项、非提案子集、拒绝时附带该字段、或附带 `confirmed_fields` 均返回 `422`（`detail.code: "invalid_decision"`），卡片保持 `pending`。
  - 受理返回 `202`（`ApprovalView.status: "executing"`）；重复点击、旧任务/旧批次/旧代次返回 `409`（`detail.code: "approval_conflict"`）；跨工作区返回 `404`。
- 终态 `approval.result`：

```json
{
  "status": "completed",
  "outcome": "partial_success",
  "narrowed": false,
  "items": [
    {
      "snapshot_id": "<id-a>",
      "title": "示例·滨江地铁精装一居",
      "status": "saved",
      "listing_id": "<workspace_external_id>",
      "rent_quote_conflict": false
    },
    {
      "snapshot_id": "<id-b>",
      "title": "示例·西湖古荡地铁开间",
      "status": "failed",
      "reason": "该房源业务校验未通过（离线部分失败演练），已回滚该套并保留其余结果"
    },
    {
      "snapshot_id": "<id-c>",
      "title": "示例·西湖文三路一居",
      "status": "unauthorized",
      "reason": "租客未勾选授权保存"
    }
  ]
}
```

- 语义规则：
  - 全部已选项成功且未缩小：`status: "completed"`, `outcome: "success"`, `narrowed: false`，允许沿批次游标继续（无待处理引导时）。
  - 全部已选项成功且缩小勾选：`status: "completed"`, `outcome: "success"`, `narrowed: true`，未勾选项 `status: "unauthorized"`（非失败），跳过后续旧调用并重规划一次。
  - 部分已选项成功、部分明确可恢复业务校验失败：`status: "completed"`, `outcome: "partial_success"`，单套保存点回滚失败项，已成功项与回执一并提交，跳过后续旧调用并重规划一次。
  - 零套成功：`status: "failed"`, `outcome: "failed"`，提交失败终态与逐项原因，跳过后续旧调用并重规划一次。
  - 数据库故障、审批回执或工具消息写入失败：整个外层事务回滚，所有房源均不落库。

### `import_listing`

- 工具参数与审批卡 `preview`：`{"source_text": string, "extracted": ListingDetails}`（`source_text` 去除首尾空白后 1～500 字符，对应 `listings.source_note`；`extracted` 为严格 `ListingDetails`）。
- 批准请求：新增可选 `confirmed_fields: ListingCorrection | null`（省略或 `null` 表示不追加字段确认；空对象 `{}`、非法字段/类型、`monthly_rent_cny: null`、拒绝时附带该字段、或附带 `selected_snapshot_ids` 均返回 `422`）。
- 终态 `approval.result`：

```json
{
  "status": "completed",
  "listing_id": "<listing_id>",
  "confirmed_fields": {
    "monthly_rent_cny": {
      "source_value": 3800,
      "value": 3600,
      "confirmed_at": "2026-12-16T08:00:00Z"
    }
  }
}
```

- 若批准成功，后续调用沿用既有批次规则；若写入、确认、审批回执或工具消息任一步失败，整个外层事务回滚，不留半写入房源。

## 锁序

审批沿用 #65 锁序：`workspaces` → `sessions` → `tasks` → `approvals` → `listings` / `listing_external_sources` / `listing_field_confirmations`。
