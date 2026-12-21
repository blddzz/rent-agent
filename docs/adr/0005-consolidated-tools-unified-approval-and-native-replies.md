# 工具集收拢至 9 个高内聚工具、消灭会话看房双轨制与原生文本直出

此前助手注册了 16 个工具并背负三项历史债：**会话**内看房同时维护**看房草稿**（`context.pending` + `draft_viewing` / `draft_reschedule` / `confirm_viewing` / `discard_viewing`）与**待审批操作**双轨状态机；只读找房拆分为高度同构的 `search_listings` 与 `search_external_listings`，且保留无独立后端逻辑的伪工具 `extract_listing_preview`；`model` 模式沿用早期强制 `tool_choice="required"` 协议，把回复与追问包装为 `respond_to_user` / `ask_user` 工具。我们决定按“同构合并、异构分离”原则将工具集收拢为 9 个高内聚工具（4 个只读：`search_listings`、`compare_listings`、`list_viewings`、`rental_knowledge`；5 个统一审批写入：`manage_viewing`、`save_external_candidate`、`import_listing`、`update_workspace_preferences`、`record_workspace_memory`）：**会话**侧彻底废除**看房草稿**双轨与口语确认工具，由 `manage_viewing`（覆盖 `create` / `reschedule` / `cancel`）统一走**待审批操作**（独立看房日程页保留**看房草稿**及约看话术流程）；合并工作区筛选与平台找房至 `search_listings`（必填 `scope: "workspace" | "platform"`，两边同时看由并行只读调用完成），移除 `extract_listing_preview` 但保持 `save_external_candidate` 与 `import_listing` 异构分离；`model` 模式切换为 `tool_choice="auto"` 原生文本直出并移除 `respond_to_user` / `ask_user`（替代并演进原 ADR-0001 的 `respond_to_user` 收尾协议）。

## Considered Options

- **保留 `tool_choice="required"` + `respond_to_user` / `ask_user`（原 ADR-0001 方案）**：此前通过强制工具封壳兜底首步直答与观测回喂收尾，但占用工具 Schema 槽位、迫使流式输出依赖半截 JSON 解析且首步无法直出流式文本。既然底层三协议均已支持原生文本与工具混流，放弃工具封壳改用原生文本直出。
- **保留助手会话侧**看房草稿**双轨，或连同看房日程页一并取消**看房草稿****：继续保留双轨会让前后端长期维护两套审批卡与确认入口；而连同看房日程页一起删除会破坏“拟定草稿 → 复制约看话术 → 手动确认”的独立排期体验且扩大改造半径。因此采取分层解耦，仅在助手**会话**侧收敛至**待审批操作**。
- **将 `save_external_candidate` 与 `import_listing` 合并为单个多态入库工具，或给 `search_listings` 增加 `scope="both"`**：前者入参完全异构（批量引用 ID vs 十余个结构化房源字段），合并会劣化 Schema 准确度；后者会把工作区筛选与平台区县补问揉成半成功状态，不如复用现有并行只读机制清晰。因此均放弃。
- **把未入库的**平台房源**约看做成“保存+预约”二合一审批卡**：会稀释 ADR-0002 快照回退时的在租核实披露并复杂化部分失败回滚，因此沿用“先发起 `save_external_candidate` 审批，批准后续轮 `manage_viewing`”两步流。

## Consequences

- `manage_viewing` 提案阶段仅做前置确定性校验并将目标与原预约 `revision` 存入**待审批操作**，不在 `viewing_drafts` 写入未确认行；批准时在锁日程事务内二次校验**在租状态**、时段重叠、**路程缓冲**与修订号，并原子写入**看房预约**及一条 `status='applied'` 的审计记录（零表结构变更且保持 `latest_confirmed_appointment_id` 顺序兼容），审批接口补齐 `ViewingError` 到 HTTP 409 的错误映射。
- `model` 模式下整轮固定 9 工具定义与 `tool_choice="auto"`（完全兼容 ADR-0004 Prompt 缓存前缀稳定要求），开放首步真流式输出；若某步先吐出前导文本后又发起工具调用，后端丢弃前导文本并在 `tool_started` 到达时清空前端流式缓冲；触发收尾护栏后若模型仍试图调工具，由后端确定性拒执行并降级汇总。
- **工具轨迹**在 0 工具原生直答/追问时记为 `tool="direct_reply"`，多步工具调用后的原生收尾不再多记一条 `respond_to_user` 步骤；前端与历史会话回放对旧 `respond_to_user`、`search_external_listings`、`extract_listing_preview` 及残存 `pending_json`（降级引导至看房日程页）保持只读兼容。
- 离线 `demo` 规则路由、单步工具评测（`tool_cases.json`）与多轮剧本评测（`dialogue_cases.json`）同步迁移至 9 工具与原生文本契约，不保留双套旧工具别名。
