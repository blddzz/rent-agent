export type MessageRole = 'user' | 'assistant' | 'tool_result'
export type MessageKind =
  'prompt' | 'steer' | 'revise' | 'assistant' | 'tool_result'

export type TaskStatus =
  | 'running'
  | 'waiting_approval'
  | 'completed'
  | 'stopped'
  | 'failed'
  | 'interrupted'

export type ApprovalStatus =
  | 'pending'
  | 'executing'
  | 'completed'
  | 'failed'
  | 'interrupted'
  | 'rejected'
  | 'cancelled'

export type InboxStatus = 'queued' | 'consumed' | 'cancelled'

export type SessionEventType =
  | 'task.updated'
  | 'message.delta'
  | 'message.committed'
  | 'message.discarded'
  | 'sync_required'
  | 'approval.updated'
  | 'inbox.updated'
  | 'compaction.updated'
  | 'tool.progress'

export const ACTIVE_TASK_STATUSES: ReadonlySet<TaskStatus> = new Set([
  'running',
  'waiting_approval',
])

export const MAX_V2_ATTACHMENTS = 4
export const MAX_V2_TEXT_LENGTH = 16_000
export const DEFAULT_V2_PAGE_LIMIT = 50

export interface V2MigrationView {
  version: number
  name: string
  applied_at: string
}

export interface V2Status {
  engine: 'v2'
  db_backend: 'sqlite' | 'mysql'
  db_target: string
  chroma_dir: string
  migrations: V2MigrationView[]
  model_configured: boolean
  model_config_hint: string | null
}

export interface TokenUsage {
  input_tokens: number
  output_tokens: number
  total_tokens: number
  cache_read_tokens: number | null
  cache_write_tokens: number | null
}

export interface TextBlock {
  type: 'text'
  text: string
}

export interface PublicThinkingBlock {
  type: 'thinking'
  text: string
}

export interface PublicImageBlock {
  type: 'image'
  mime_type: string
  placeholder: string
}

export interface ToolCallBlock {
  type: 'tool_call'
  id: string
  name: string
  arguments: Record<string, unknown>
}

export interface ToolResultBlock {
  type: 'tool_result'
  tool_call_id: string
  name: string
  content: string
  is_error: boolean
}

export type PublicContentBlock =
  | TextBlock
  | PublicThinkingBlock
  | PublicImageBlock
  | ToolCallBlock
  | ToolResultBlock

export interface MessageAttachmentInput {
  filename: string
  mime_type: string
  data_base64: string
}

export interface MessageAttachmentView {
  filename: string
  mime_type: string
  size_bytes: number
  placeholder: string
}

export interface EventCursorView {
  buffer_instance_id: string
  seq: number
}

export interface SessionSummary {
  id: string
  workspace_id: string
  title: string
  archived: boolean
  history_generation: number
  compaction_count: number
  created_at: string
  updated_at: string
}

export interface TaskView {
  id: string
  session_id: string
  client_request_id: string
  history_generation: number
  status: TaskStatus
  step_count: number
  stop_requested: boolean
  error_code: string | null
  error_message: string | null
  created_at: string
  updated_at: string
}

export interface InterruptedTaskView {
  id: string
  status: 'interrupted'
  error_code: string | null
  error_message: string | null
  updated_at: string
}

export interface MessageView {
  id: number
  session_id: string
  task_id: string | null
  role: MessageRole
  kind: MessageKind
  content: PublicContentBlock[]
  details: Record<string, unknown> | null
  attachments: MessageAttachmentView[]
  usage: TokenUsage | null
  stop_reason: string | null
  truncated: boolean
  created_at: string
}

export type RewindTarget = 'candidates' | 'viewings' | 'workspace' | 'memories'

export interface RewindEffect {
  approval_id: string
  title: string
  target: RewindTarget
  detail: Record<string, unknown>
}

export interface RewindPreview {
  message_id: number
  history_generation: number
  text: string
  has_attachments: boolean
  effects: RewindEffect[]
  preview_token: string
}

export interface RewindCommand {
  message_id: number
  history_generation: number
  preview_token: string
  client_request_id: string
}

export interface RewindReceipt {
  message_id: number
  history_generation: number
  deduplicated: boolean
}

export interface ApprovalDecisionOptions {
  selected_snapshot_ids?: string[]
  confirmed_fields?: Record<string, string | number>
}

export type ImportConfirmableField =
  | 'monthly_rent_cny'
  | 'min_lease_months'
  | 'address'
  | 'monthly_management_fee_cny'
  | 'agency_fee_cny'
  | 'deposit_cny'

export interface ApprovalView {
  id: string
  session_id: string
  workspace_id: string
  task_id: string
  tool_call_id: string
  tool_name: string
  title: string
  summary: string
  arguments: Record<string, unknown>
  preview: Record<string, unknown> | null
  status: ApprovalStatus
  result: Record<string, unknown> | null
  trigger_message_id: number | null
  created_at: string
  resolved_at: string | null
}

export interface InboxItemView {
  id: number
  session_id: string
  task_id: string
  client_request_id: string
  text: string
  status: InboxStatus
  consumed_message_id: number | null
  created_at: string
  consumed_at: string | null
}

export interface SteeringReceipt {
  accepted: true
  deduplicated: boolean
  task: TaskView
  inbox_item: InboxItemView
}

export interface TaskCommandReceipt {
  accepted: true
  deduplicated: boolean
  task: TaskView
  approval: ApprovalView | null
  inbox_item: InboxItemView | null
}

export interface CompactionSummaryView {
  id: number
  first_kept_message_id: number
  summary_text: string
  usage: TokenUsage | null
  created_at: string
}

export interface ContextMetricsView {
  context_tokens: number
  output_tokens: number
  input_budget_tokens: number
  latest_input_tokens: number | null
  latest_output_tokens: number | null
  latest_total_tokens: number | null
  total_usage: TokenUsage | null
  compaction_usage: TokenUsage | null
  compaction_count: number
}

export interface SessionView {
  session: SessionSummary
  messages: MessageView[]
  has_more: boolean
  next_before_message_id: number | null
  active_task: TaskView | null
  last_interrupted_task?: InterruptedTaskView | null
  pending_approval: ApprovalView | null
  approval_history: ApprovalView[]
  inbox_items: InboxItemView[]
  compaction_summary: CompactionSummaryView | null
  context_metrics: ContextMetricsView
  history_generation: number
  event_cursor: EventCursorView
  model_configured: boolean
  model_config_hint: string | null
}

export interface SendMessagePayload {
  client_request_id: string
  history_generation: number
  text: string
  attachments: MessageAttachmentInput[]
}

export interface SendMessageResponse {
  accepted: true
  deduplicated: boolean
  history_generation: number
  task: TaskView
  user_message: MessageView
  event_cursor: EventCursorView
}

export interface SendMessageResult {
  status: number
  data: SendMessageResponse
}

export interface SessionEvent<
  T extends SessionEventType = SessionEventType,
  P extends Record<string, unknown> = Record<string, unknown>,
> {
  event_id: string
  buffer_instance_id: string
  seq: number
  session_id: string
  history_generation: number
  type: T
  payload: P
}

export interface TempAssistantMessage {
  tempMessageId: string
  taskId: string
  role: 'assistant'
  text: string
}

export interface TaskErrorNotice {
  taskId: string
  status: 'failed' | 'interrupted'
  code: string | null
  message: string
}

export interface PendingDraftSubmission {
  sessionId: string
  historyGeneration: number
  clientRequestId: string
  text: string
  attachments: MessageAttachmentInput[]
}

export type StreamConnectionState =
  'idle' | 'connecting' | 'connected' | 'syncing' | 'disconnected' | 'error'

export type ToolProgressStatus =
  'started' | 'progress' | 'completed' | 'failed' | 'skipped' | 'blocked'

export interface SearchSourceStatus {
  provider: string
  label: string
  status: string
  count: number
  cache_status: string
  message: string | null
  stale: boolean
  revalidating: boolean
  updated_at: string | null
}

export interface ToolProgressEntry {
  key: string
  taskId: string
  batchMessageId: number
  stepNumber: number | null
  toolCallId: string
  toolName: string
  callIndex: number
  completionOrder: number | null
  status: ToolProgressStatus
  stage: string
  summary: string | null
  scope: 'workspace' | 'platform' | null
  providers: string[]
  city: string | null
  keyword: string | null
  candidateCount: number | null
  sourceStatuses: SearchSourceStatus[]
  isError: boolean
  durationMs: number | null
  firstSeq: number
  lastSeq: number
}

export interface SearchCriteriaSnapshot {
  city: string | null
  max_monthly_rent_cny: number | null
  lease_months: number | null
  district: string | null
  district_max_rent_overrides: Record<string, number>
  exclude_ids: string[]
  keyword: string | null
  destination_address: string | null
  page: number | null
  page_size: number | null
  sort_by: string | null
}

export interface SearchAppliedCriteria {
  long_term: {
    city: string | null
    max_monthly_rent_cny: number | null
    lease_months: number | null
    destination_address: string | null
  }
  effective: SearchCriteriaSnapshot
  temporary_overrides: {
    city?: string
    max_monthly_rent_cny?: number
    lease_months?: number
    district?: string
    district_max_rent_overrides?: Record<string, number>
    exclude_ids?: string[]
    destination_address?: string | null
  }
}

export type SearchStatsScope =
  'full_source' | 'partial_source' | 'query_page' | 'partial_query_page'

export type SearchDisplayScope =
  'all' | 'page' | 'query_page' | 'query_page_slice'

export interface SearchPartialFailure {
  code: string
  reason: string
}

export interface SearchCheapestSummary {
  id: string
  title: string
  monthly_rent_cny: number
  district: string | null
  snapshot_date: string
  source_kind: string
  stats_scope: SearchStatsScope
  missing_fields: string[]
}

export interface SearchStatsView {
  total_candidates_scanned: number
  matched_count: number
  pending_count: number
  excluded_count: number
  cheapest_qualified: SearchCheapestSummary | null
  cheapest_pending: SearchCheapestSummary | null
  scope_coverage: 'full' | 'page'
  is_partial_page: boolean
  page: number
  page_size: number
  has_more: boolean
  stats_scope: SearchStatsScope
  display_scope: SearchDisplayScope
  matched_returned_count: number
  pending_returned_count: number
}

export interface SearchKnownCostsView {
  monthly_known_total_cny: number
  first_month_known_outlay_cny: number
  unknown_fields: string[]
}

export interface SearchCommuteView {
  status: string
  duration_seconds: number | null
  distance_meters: number | null
  coord_precision: string | null
  reason: string | null
}

export interface SearchExclusionReason {
  code: string
  label: string
  detail: string
}

export interface SearchListingItem {
  id: string
  snapshot_id: string | null
  title: string
  city: string | null
  district: string | null
  layout: string | null
  area_sqm: number | null
  monthly_rent_cny: number | null
  min_lease_months: number | null
  source_kind: string | null
  source_name: string | null
  snapshot_date: string | null
  availability_status: string | null
  verification_status: string | null
  needs_verification: boolean
  verification_note: string | null
  rent_quote_conflict: boolean
  confirmed_fields: string[]
  known_costs: SearchKnownCostsView | null
  location_status: string | null
  commute: SearchCommuteView | null
  dealbreaker_conflicts: string[]
  source_note: string | null
  provider: string | null
  reference: string | null
  queried_at: string | null
  rent_range: [number, number] | null
  snapshot_fallback: boolean
  match_tier: string | null
  floor: string | null
  tags: string[]
  url: string | null
  missing_fields: string[]
  exclusion_reasons: SearchExclusionReason[]
}

export interface SearchDistrictMeta {
  mode: string
  destination_address: string | null
  company_district: string | null
  adjacent_districts: string[]
  used_city_fallback: boolean
  sort_basis: string | null
  available_districts: string[]
  effective_districts: string[]
}

export interface SearchResultView {
  scope: 'workspace' | 'platform'
  source_label: string
  summary: string | null
  applied_criteria: SearchAppliedCriteria
  empty_reason: string | null
  partial: boolean
  cache_status: string | null
  source_statuses: SearchSourceStatus[]
  partial_failures: SearchPartialFailure[]
  district_search: SearchDistrictMeta | null
  stats: SearchStatsView
  matches: SearchListingItem[]
  pendingConfirmation: SearchListingItem[]
  excluded: SearchListingItem[]
  warnings: string[]
}

export interface ToolStatusCardView {
  status: string
  errorCode: string | null
  message: string
  summary: string | null
  scope: 'workspace' | 'platform' | null
  missingFields: string[]
  sourceStatuses: SearchSourceStatus[]
  executed: boolean | null
}
