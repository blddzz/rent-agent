import { ApiError, isAbortError, readSseEvents, requestJson } from './http'
import {
  computeCompactionPreview,
  formatCompactTokenLimit,
  formatExactTokenCount,
  type AgentConfig,
} from './integrations'
import {
  formatAmount,
  isSafeHttpUrl,
  type CommuteStatus,
  type CoordPrecision,
  type DistrictSearchMeta,
  type DistrictSearchMode,
  type DistrictSortBasis,
  type ExternalProvider,
  type Listing,
  type ListingInput,
  type MapResolveResult,
  type MatchTier,
  type SourceStatus,
} from './listings'
import type { Appointment, ViewingSlot } from './viewings'

export interface Credentials {
  id: string
  token: string
}

export interface TurnAttachment {
  mime_type: 'image/jpeg' | 'image/png' | 'image/webp'
  data_base64: string
  filename?: string
}

export interface AgentCandidate {
  id: string
  title: string
  city: string
  monthly_rent_cny: number
}

export interface TraceStep {
  tool: string
  arguments: Record<string, unknown>
  decision_source?: string | null
  status: string
  result: Record<string, unknown>
  summary?: string
  duration_ms?: number | null
  parallel_group?: number | null
}

export interface ContextMetrics {
  load_ms: number
  sql_queries: number
  estimated_input_tokens: number
  output_reserved: number
  context_budget_tokens?: number | null
  trimmed_tools: number
  summarized_turns: number
  total_duration_ms?: number | null
  actual_input_tokens?: number | null
  peak_input_tokens?: number | null
  actual_output_tokens?: number | null
  actual_total_tokens?: number | null
  cache_read_tokens?: number | null
  cache_write_tokens?: number | null
  parallel_steps?: number
}

export interface Turn {
  id: number
  text: string
  reply: string
  mode: 'demo' | 'model'
  task_id?: string | null
  trace: {
    tool: string
    status: string
    decision_source?:
      'rule' | 'model' | 'model_retry' | 'read_only_fallback' | null
    arguments: Record<string, unknown>
    result: Record<string, unknown>
    steps?: TraceStep[]
  }
  metrics: ContextMetrics
}

export type AgentTaskStatus =
  | 'running'
  | 'verifying'
  | 'waiting_continue'
  | 'waiting_input'
  | 'waiting_approval'
  | 'completed'
  | 'stopped'

export type TaskInputKind = 'steer' | 'answer'

export type TaskInputStatus = 'pending' | 'processed' | 'unapplied'

export interface TaskInput {
  /** Local only, until a receipt or session snapshot arrives. */
  sending?: true
  task_id: string
  id: string
  kind: TaskInputKind
  text: string
  status: TaskInputStatus
  sequence: number
  after_turn_id: number | null
}

export interface AgentTask {
  id: string
  status: AgentTaskStatus
  pending_action_id: string | null
  can_revise?: boolean
  stop_requested?: boolean
  continue_after_turn_id?: number | null
  question?: string | null
  inputs?: TaskInput[]
}

export interface TaskInputPayload {
  request_id: string
  text: string
}

export interface TaskInputReceipt {
  input: TaskInput
  task_status: AgentTaskStatus
}

export interface SessionSummary {
  id: string
  workspace_id: string
  title: string
  mode: 'demo' | 'model'
  turn_count: number
  has_pending: boolean
  last_message_preview: string | null
  updated_at: string
}

export interface CreatedWorkspaceSession {
  id: string
  token: string
  workspace_id: string
  title: string
}

export type ApprovalStatus =
  'pending' | 'verifying' | 'approved' | 'rejected' | 'expired' | 'failed'

export interface SaveOption {
  id: string
  title: string
  monthly_rent_cny: number
  selected: boolean
}

export interface PendingAction {
  save_options?: SaveOption[]
  id: string
  session_id: string
  workspace_id: string
  tool:
    | 'manage_viewing'
    | 'save_external_candidate'
    | 'import_listing'
    | 'update_workspace_preferences'
    | 'record_workspace_memory'
    | string
  title: string
  summary: string
  preview: Record<string, unknown>
  status: ApprovalStatus
  result?: Record<string, unknown> | null
  created_at: string
  resolved_at?: string | null
}

export interface SearchCriteriaSnapshot {
  city: string | null
  max_monthly_rent_cny: number | null
  lease_months: number | null
  destination_address: string | null
  preferences_text: string | null
}

export interface AgentSession {
  id: string
  workspace_id?: string
  title?: string
  updated_at?: string
  mode: 'demo' | 'model'
  facts: {
    city: string | null
    max_monthly_rent_cny: number | null
    lease_months: number | null
    candidates?: AgentCandidate[]
    appointment_id?: string | null
    last_confirmed_draft_id?: string | null
    temporary_search?: Partial<SearchCriteriaSnapshot> | null
  }
  pending: {
    draft_id: string
    listing_title: string
    operation: 'create' | 'reschedule'
    slot: ViewingSlot
  } | null
  pending_action?: PendingAction | null
  resolved_actions?: PendingAction[]
  task?: AgentTask | null
  task_inputs?: TaskInput[]
  summary: string
  turns: Turn[]
  before: number | null
  active_request: ActiveTurn | null
}

export const MAX_EXCLUDED_LISTINGS = 100

export interface ActiveTurn {
  exclude_listing_ids?: string[]
  request_id: string
  text: string
  tool: string | null
  attachments?: TurnAttachment[]
}

export type TurnProgress =
  | {
      stage: 'task_started'
      task_id: string
    }
  | {
      stage: 'reply_completed'
      turn: Turn
    }
  | {
      stage: 'planning'
      step?: number
      parallel_group?: number | null
      reset_reply?: boolean
    }
  | {
      stage: 'parallel_started'
      tools?: string[]
      step?: number
      parallel_group?: number | null
    }
  | {
      stage: 'tool_started'
      tool: string
      step?: number
      parallel_group?: number | null
      parallel_index?: number | null
    }
  | {
      stage: 'tool_finished'
      tool: string
      status: string
      step?: number
      summary?: string
      duration_ms?: number | null
      parallel_group?: number | null
      parallel_index?: number | null
    }

export type StreamProgressEvent = TurnProgress

export interface StreamCancelledPayload {
  code: string
  message: string
}

export interface CancelTurnResult {
  cancelled: boolean
  request_id: string
  status: 'cancelling' | 'cancelled' | 'completed' | 'not_running'
}

export type RewindTarget =
  | { turn_id: number; input_id?: never; request_id?: never }
  | { input_id: string; turn_id?: never; request_id?: never }
  | { request_id: string; turn_id?: never; input_id?: never }

interface UndoChange<T> {
  action_id: string
  current: T | null
  before: T | null
  after: T | null
  restore: T | null
  blocked_reason: string | null
  requires: string[]
}

export type UndoOption =
  | (UndoChange<Record<string, unknown>> & {
      listing_id?: string | null
      tool:
        | 'update_workspace_preferences'
        | 'record_workspace_memory'
        | 'save_external_candidate'
      operation: 'create' | 'update' | 'reuse' | 'unknown'
    })
  | (UndoChange<Appointment> & {
      listing_id: null
      listing_title?: string | null
      restore_warning?: string | null
      tool: 'manage_viewing'
      operation: 'create' | 'reschedule' | 'cancel' | 'unknown'
    })

export interface RewindPreview {
  selection_error?: string | null
  undo_options: UndoOption[]
  version: string
  restored_text: string
  messages: string[]
  invalidated_cards: string[]
  applied_changes: string[]
  verifying: boolean
}

export type RewindResponse = RewindResult | { preview: RewindPreview }

export interface RewindResult {
  replayed?: boolean
  session: AgentSession
  rewound_turn_id: number
  removed_turns: number
  restored_text: string
  had_snapshot: boolean
}

export interface StreamTurnOptions {
  onProgress?: (event: TurnProgress) => void | Promise<void>
  onDelta?: (text: string) => void
  onCancelled?: (payload: StreamCancelledPayload) => void
  signal?: AbortSignal
}

export class TurnEndedError extends ApiError {}

export interface TraceCitation {
  id: string
  title: string
  region: string
  effective: string
  until: string | null
  url: string
  article: string
  scope: string | null
  source_kind?: 'official' | 'workspace_doc'
  document_id?: string | null
}

export type Citation = TraceCitation

export interface TraceSearchResult {
  matches: AgentCandidate[]
  pendingIds: string[]
  code: string | null
}

export interface TraceCompareItem {
  listing: AgentCandidate & { uses_source_range?: boolean }
  costs: {
    monthly_known_total_cny: number
    first_month_known_outlay_cny: number
    unknown_fields: string[]
  }
  commute: {
    status: string
    source: string | null
    duration_seconds: number | null
  }
}

export interface TraceViewingDraft {
  draft_id: string
  operation: 'create' | 'reschedule'
  listing_title: string
  slot: ViewingSlot
}

export interface ExternalMatchCardItem {
  listing: Listing
  photoUrl: string | null
}

export interface TraceExternalSearchResult {
  matches: ExternalMatchCardItem[]
  pendingIds?: string[]
  sourceStatuses: SourceStatus[]
  districtSearch: DistrictSearchMeta | null
  keywordFallback?: boolean
  searchArgs: {
    city?: string
    max_monthly_rent_cny?: number
    lease_months?: number
    keyword?: string
    destination_address?: string
    target_district?: string
    skip_district_priority?: boolean
  }
}

export interface TraceExtractedListingPreview {
  extracted: Partial<ListingInput>
  riskNotes: string[]
  missingFields: string[]
  alreadySaved: boolean
}

export interface TracePreferencesUpdate {
  preferencesText: string | null
  destinationAddress: string | null
  city: string | null
  maxMonthlyRentCny: number | null
  leaseMonths: number | null
}

export const toolNames: Record<string, string> = {
  // Active 9 business tools + native direct reply
  search_listings: '筛选房源',
  save_external_candidate: '加入工作区候选',
  import_listing: '提取并补录',
  compare_listings: '比较费用与通勤',
  list_viewings: '查看工作区看房安排',
  manage_viewing: '管理看房预约',
  rental_knowledge: '检索租房知识',
  update_workspace_preferences: '更新租房偏好',
  record_workspace_memory: '记录决策记忆',
  direct_reply: '直接答复',
  // Legacy tools retained for historical session trace readability
  search_external_listings: '搜索平台房源',
  extract_listing_preview: '提取房源信息',
  draft_viewing: '拟定看房',
  draft_reschedule: '拟定改期',
  confirm_viewing: '确认草稿',
  discard_viewing: '作废草稿',
  respond_to_user: '整理回复',
  ask_user: '询问缺失信息',
  model: '调用模型',
}

export function formatToolName(tool: string): string {
  return toolNames[tool] ?? tool
}

export function formatTokenCount(count: number): string {
  const safe = Number.isFinite(count) ? Math.max(0, count) : 0
  if (safe >= 1000) return `${(safe / 1000).toFixed(1)}k`
  return String(Math.round(safe))
}

export function formatCompactTokens(count: number): string {
  const safe = Number.isFinite(count) ? Math.max(0, count) : 0
  if (safe >= 999_950) return `${Number((safe / 1_000_000).toFixed(1))}M`
  if (safe >= 1_000) return `${(safe / 1_000).toFixed(1)}K`
  return String(Math.round(safe))
}

export type ContextWatermarkTone = 'neutral' | 'warning' | 'danger'

export interface ContextBudgetUsage {
  estimatedInputTokens: number
  contextBudgetTokens: number
  outputReserved: number
  inputBudgetTokens: number
  ratio: number
  percent: number
  tone: ContextWatermarkTone
}

export function getContextWatermarkTone(
  percent: number,
  highWatermarkPercent = 85,
): ContextWatermarkTone {
  if (!Number.isFinite(percent)) return 'neutral'
  const floored = Math.floor(percent)
  if (floored >= highWatermarkPercent) return 'danger'
  if (floored >= 65) return 'warning'
  return 'neutral'
}

export function computeContextBudgetUsage(
  estimatedInputTokens: number | null | undefined,
  contextBudgetTokens: number | null | undefined,
  outputReserved: number | null | undefined,
  highWatermarkPercent = 85,
): ContextBudgetUsage | null {
  if (
    typeof estimatedInputTokens !== 'number' ||
    !Number.isFinite(estimatedInputTokens) ||
    estimatedInputTokens < 0 ||
    typeof contextBudgetTokens !== 'number' ||
    !Number.isFinite(contextBudgetTokens) ||
    contextBudgetTokens <= 0 ||
    typeof outputReserved !== 'number' ||
    !Number.isFinite(outputReserved) ||
    outputReserved < 0
  ) {
    return null
  }

  const budgetWhole = Math.trunc(contextBudgetTokens)
  const outputWhole = Math.trunc(outputReserved)
  const inputBudgetTokens = budgetWhole - outputWhole
  if (inputBudgetTokens <= 0) return null

  const safeEstimated = Math.round(estimatedInputTokens)
  const ratio = safeEstimated / inputBudgetTokens
  // Floor truncation matches backend integer budget thresholds (e.g. 85% / 100%)
  // so 84.9% never prematurely displays as 85% danger or 99.9% as 100%.
  const percent = Math.floor(ratio * 100)
  return {
    estimatedInputTokens: safeEstimated,
    contextBudgetTokens: budgetWhole,
    outputReserved: outputWhole,
    inputBudgetTokens,
    ratio,
    percent,
    tone: getContextWatermarkTone(percent, highWatermarkPercent),
  }
}

export interface ContextMeterDetailRow {
  label: string
  value: string
}

export interface ContextMeterState {
  hasTurn: boolean
  percent: number
  tone: ContextWatermarkTone
  estimatedInputTokens: number
  contextBudgetTokens: number
  outputReserved: number
  inputBudgetTokens: number
  compactionHighWatermarkPercent: number
  compactionTriggerTokens: number
  peakInputTokens: number | null
  turnBudgetTokens: number | null
  turnOutputReserved: number | null
  compactLimitLabel: string
  desktopLabel: string
  mobileLabel: string
  isOverridden: boolean
  sourceLabel: string
  pendingNextTurn: boolean
  pendingNextTurnNote: string | null
  detailRows: ContextMeterDetailRow[]
  tooltipLines: string[]
  tooltipText: string
  ariaLabel: string
}

export function buildContextMeterState(
  agentConfig: AgentConfig | null | undefined,
  latestTurn?: Pick<Turn, 'metrics'> | null,
): ContextMeterState | null {
  if (!agentConfig) return null
  if (
    typeof agentConfig.context_tokens !== 'number' ||
    !Number.isFinite(agentConfig.context_tokens) ||
    agentConfig.context_tokens <= 0 ||
    typeof agentConfig.output_tokens !== 'number' ||
    !Number.isFinite(agentConfig.output_tokens) ||
    agentConfig.output_tokens < 0
  ) {
    return null
  }

  const contextBudgetTokens = Math.trunc(agentConfig.context_tokens)
  const outputReserved = Math.trunc(agentConfig.output_tokens)
  const derivedInputBudget = contextBudgetTokens - outputReserved
  const inputBudgetTokens =
    typeof agentConfig.input_budget_tokens === 'number' &&
    Number.isFinite(agentConfig.input_budget_tokens) &&
    agentConfig.input_budget_tokens > 0
      ? Math.trunc(agentConfig.input_budget_tokens)
      : derivedInputBudget
  if (inputBudgetTokens <= 0) return null

  const compactionHighWatermarkPercent =
    typeof agentConfig.compaction_high_watermark_percent === 'number' &&
    Number.isFinite(agentConfig.compaction_high_watermark_percent) &&
    agentConfig.compaction_high_watermark_percent > 0
      ? Math.round(agentConfig.compaction_high_watermark_percent)
      : 85

  const compactionTriggerTokens =
    typeof agentConfig.compaction_trigger_tokens === 'number' &&
    Number.isFinite(agentConfig.compaction_trigger_tokens) &&
    agentConfig.compaction_trigger_tokens > 0
      ? Math.trunc(agentConfig.compaction_trigger_tokens)
      : computeCompactionPreview(contextBudgetTokens, outputReserved, {
          highWatermarkPercent: compactionHighWatermarkPercent,
        }).triggerTokens

  const isOverridden = agentConfig.source.trim().toLowerCase() === 'override'
  const sourceLabel = isOverridden ? '自定义覆盖值' : '.env 默认值'
  const compactLimitLabel = formatCompactTokenLimit(contextBudgetTokens)

  const metrics = latestTurn?.metrics ?? null
  const hasTurn = metrics !== null
  const rawEstimated = metrics?.estimated_input_tokens
  const estimatedInputTokens =
    hasTurn &&
    typeof rawEstimated === 'number' &&
    Number.isFinite(rawEstimated) &&
    rawEstimated >= 0
      ? Math.round(rawEstimated)
      : 0

  const effectiveUsage = computeContextBudgetUsage(
    estimatedInputTokens,
    inputBudgetTokens + outputReserved,
    outputReserved,
    compactionHighWatermarkPercent,
  )
  const percent = hasTurn && effectiveUsage ? effectiveUsage.percent : 0
  const tone =
    hasTurn && effectiveUsage
      ? effectiveUsage.tone
      : getContextWatermarkTone(0, compactionHighWatermarkPercent)

  const rawTurnBudget = metrics?.context_budget_tokens
  const turnBudgetTokens =
    typeof rawTurnBudget === 'number' &&
    Number.isFinite(rawTurnBudget) &&
    rawTurnBudget > 0
      ? Math.trunc(rawTurnBudget)
      : null

  const rawTurnOutput = metrics?.output_reserved
  const turnOutputReserved =
    hasTurn &&
    typeof rawTurnOutput === 'number' &&
    Number.isFinite(rawTurnOutput) &&
    rawTurnOutput >= 0
      ? Math.trunc(rawTurnOutput)
      : null

  const rawPeak = metrics?.peak_input_tokens
  const peakInputTokens =
    typeof rawPeak === 'number' && Number.isFinite(rawPeak) && rawPeak >= 0
      ? Math.round(rawPeak)
      : null

  const pendingNextTurn =
    hasTurn &&
    ((turnBudgetTokens !== null && turnBudgetTokens !== contextBudgetTokens) ||
      (turnOutputReserved !== null && turnOutputReserved !== outputReserved))

  let pendingNextTurnNote: string | null = null
  if (pendingNextTurn) {
    if (turnBudgetTokens !== null) {
      pendingNextTurnNote = `新预算下轮生效（最新回合快照 ${formatCompactTokenLimit(turnBudgetTokens)} / 预留 ${formatExactTokenCount(turnOutputReserved ?? outputReserved)} → 当前生效 ${compactLimitLabel} / 预留 ${formatExactTokenCount(outputReserved)}）`
    } else {
      pendingNextTurnNote = `新预算下轮生效（最新回合预留 ${formatExactTokenCount(turnOutputReserved ?? 0)} → 当前生效 ${compactLimitLabel} / 预留 ${formatExactTokenCount(outputReserved)}）`
    }
  }

  const desktopLabel = `上下文 ${percent}% · ${compactLimitLabel}`
  const mobileLabel = `${percent}% · ${compactLimitLabel}`

  const detailRows: ContextMeterDetailRow[] = [
    {
      label: '上下文估算占比',
      value: `${percent}%（${formatExactTokenCount(estimatedInputTokens)} / ${formatExactTokenCount(inputBudgetTokens)} tokens）`,
    },
    {
      label: '可用输入预算',
      value: `${formatExactTokenCount(inputBudgetTokens)} tokens（上下文预算 ${compactLimitLabel} − 输出预留 ${formatExactTokenCount(outputReserved)}）`,
    },
    {
      label: `${compactionHighWatermarkPercent}% 压缩触发线`,
      value: `${formatExactTokenCount(compactionTriggerTokens)} tokens`,
    },
  ]

  if (peakInputTokens !== null) {
    detailRows.push({
      label: '最新回合实测峰值输入',
      value: `${formatExactTokenCount(peakInputTokens)} tokens`,
    })
  }

  detailRows.push({
    label: '配置来源',
    value: sourceLabel,
  })

  const tooltipLines = detailRows.map((row) => `${row.label}：${row.value}`)
  if (pendingNextTurnNote) {
    tooltipLines.push(pendingNextTurnNote)
  }
  tooltipLines.push('点击打开上下文预算配置')

  const tooltipText = tooltipLines.join('\n')
  const ariaLabel = `上下文估算占比 ${percent}%，当前上下文预算 ${compactLimitLabel}，${sourceLabel}${pendingNextTurn ? '，新预算下轮生效' : ''}，点击调整上下文预算配置`

  return {
    hasTurn,
    percent,
    tone,
    estimatedInputTokens,
    contextBudgetTokens,
    outputReserved,
    inputBudgetTokens,
    compactionHighWatermarkPercent,
    compactionTriggerTokens,
    peakInputTokens,
    turnBudgetTokens,
    turnOutputReserved,
    compactLimitLabel,
    desktopLabel,
    mobileLabel,
    isOverridden,
    sourceLabel,
    pendingNextTurn,
    pendingNextTurnNote,
    detailRows,
    tooltipLines,
    tooltipText,
    ariaLabel,
  }
}

export interface TraceContextMetricsDisplay {
  usage: ContextBudgetUsage | null
  budgetPercent: number | null
  tone: ContextWatermarkTone | null
  summaryUsageLabel: string | null
  usageBadgeLabel: string | null
  budgetSnapshotLabel: string | null
  peakInputBadgeLabel: string | null
  actualInputBadgeLabel: string | null
  actualOutputBadgeLabel: string | null
  actualTotalBadgeLabel: string | null
  hasPeakInput: boolean
  hasActualTokens: boolean
}

export function formatTraceContextMetrics(
  metrics?: Pick<
    ContextMetrics,
    | 'estimated_input_tokens'
    | 'output_reserved'
    | 'context_budget_tokens'
    | 'actual_input_tokens'
    | 'peak_input_tokens'
    | 'actual_output_tokens'
    | 'actual_total_tokens'
  > | null,
): TraceContextMetricsDisplay {
  const empty: TraceContextMetricsDisplay = {
    usage: null,
    budgetPercent: null,
    tone: null,
    summaryUsageLabel: null,
    usageBadgeLabel: null,
    budgetSnapshotLabel: null,
    peakInputBadgeLabel: null,
    actualInputBadgeLabel: null,
    actualOutputBadgeLabel: null,
    actualTotalBadgeLabel: null,
    hasPeakInput: false,
    hasActualTokens: false,
  }
  if (!metrics) return empty

  const usage = computeContextBudgetUsage(
    metrics.estimated_input_tokens,
    metrics.context_budget_tokens,
    metrics.output_reserved,
  )

  const summaryUsageLabel = usage ? `估算占比 ${usage.percent}%` : null
  const usageBadgeLabel = usage
    ? `估算占比 ${usage.percent}%（${formatCompactTokens(usage.estimatedInputTokens)} / ${formatCompactTokens(usage.inputBudgetTokens)}）`
    : null
  const budgetSnapshotLabel = usage
    ? `上下文预算 ${formatCompactTokenLimit(usage.contextBudgetTokens)}`
    : null

  const rawPeak = metrics.peak_input_tokens
  const hasPeakInput =
    typeof rawPeak === 'number' && Number.isFinite(rawPeak) && rawPeak >= 0
  const peakInputBadgeLabel = hasPeakInput
    ? `峰值输入 ${formatCompactTokens(rawPeak)} tokens`
    : null

  const rawActualInput = metrics.actual_input_tokens
  const hasActualInput =
    typeof rawActualInput === 'number' &&
    Number.isFinite(rawActualInput) &&
    rawActualInput >= 0

  const rawActualOutput = metrics.actual_output_tokens
  const hasActualOutput =
    typeof rawActualOutput === 'number' &&
    Number.isFinite(rawActualOutput) &&
    rawActualOutput >= 0

  const rawActualTotal = metrics.actual_total_tokens
  const hasActualTotal =
    typeof rawActualTotal === 'number' &&
    Number.isFinite(rawActualTotal) &&
    rawActualTotal >= 0

  const hasActualTokens = hasActualInput || hasActualOutput

  const actualInputBadgeLabel = hasActualInput
    ? hasPeakInput
      ? `累计输入 ${formatCompactTokens(rawActualInput)} tokens`
      : `输入 ${formatTokenCount(rawActualInput)} tokens`
    : null
  const actualOutputBadgeLabel = hasActualOutput
    ? hasPeakInput
      ? `输出 ${formatCompactTokens(rawActualOutput)} tokens`
      : `输出 ${formatTokenCount(rawActualOutput)} tokens`
    : null
  const actualTotalBadgeLabel = hasActualTotal
    ? hasPeakInput
      ? `总计 ${formatCompactTokens(rawActualTotal)} tokens`
      : `总计 ${formatTokenCount(rawActualTotal)} tokens`
    : null

  return {
    usage,
    budgetPercent: usage?.percent ?? null,
    tone: usage?.tone ?? null,
    summaryUsageLabel,
    usageBadgeLabel,
    budgetSnapshotLabel,
    peakInputBadgeLabel,
    actualInputBadgeLabel,
    actualOutputBadgeLabel,
    actualTotalBadgeLabel,
    hasPeakInput,
    hasActualTokens,
  }
}

export interface TraceCacheMetricsDisplay {
  summaryLabel: string | null
  readBadgeLabel: string | null
  writeBadgeLabel: string | null
  hasHit: boolean
}

function formatCacheHitRate(ratio: number): string {
  const pct = Math.min(100, Math.max(0, ratio * 100))
  return `${Number(pct.toFixed(1))}%`
}

export function formatTraceCacheMetrics(
  metrics?: Pick<
    ContextMetrics,
    'actual_input_tokens' | 'cache_read_tokens' | 'cache_write_tokens'
  > | null,
): TraceCacheMetricsDisplay | null {
  if (!metrics) return null
  const inputTokens = metrics.actual_input_tokens
  if (
    typeof inputTokens !== 'number' ||
    !Number.isFinite(inputTokens) ||
    inputTokens <= 0
  ) {
    return null
  }

  const rawRead = metrics.cache_read_tokens
  const hasValidRead =
    typeof rawRead === 'number' && Number.isFinite(rawRead) && rawRead >= 0

  const rawWrite = metrics.cache_write_tokens
  const hasValidWrite =
    typeof rawWrite === 'number' && Number.isFinite(rawWrite) && rawWrite > 0

  if (!hasValidRead && !hasValidWrite) {
    return null
  }

  const hitRateLabel = hasValidRead
    ? formatCacheHitRate(Math.min(1, Math.max(0, rawRead / inputTokens)))
    : null
  const summaryLabel = hitRateLabel !== null ? `缓存命中 ${hitRateLabel}` : null
  const readBadgeLabel =
    hasValidRead && hitRateLabel !== null
      ? `缓存命中 ${formatTokenCount(rawRead)} tokens (${hitRateLabel})`
      : null
  const writeBadgeLabel = hasValidWrite
    ? `缓存写入 ${formatTokenCount(rawWrite)} tokens`
    : null

  return {
    summaryLabel,
    readBadgeLabel,
    writeBadgeLabel,
    hasHit: hasValidRead && rawRead > 0,
  }
}

export function extractTraceStepSummary(step: TraceStep): string {
  return typeof step.summary === 'string' ? step.summary.trim() : ''
}

export function formatTraceStepChain(steps: readonly TraceStep[]): string {
  return steps.map((step) => formatToolName(step.tool)).join(' → ')
}

export function formatTraceToolLabel(turn: Turn): string {
  return isDirectReplyTurn(turn) ? '直接答复' : formatToolName(turn.trace.tool)
}

export function shouldShowTraceTimeline(turn: Turn): boolean {
  const steps = Array.isArray(turn.trace.steps) ? turn.trace.steps : []
  if (steps.length > 1) return true
  if (
    steps.some(
      (step) => step.duration_ms != null || step.parallel_group != null,
    )
  ) {
    return true
  }
  return (
    !isDirectReplyTurn(turn) &&
    steps.some((step) => extractTraceStepSummary(step).length > 0)
  )
}

export const toolStatuses: Record<string, string> = {
  ok: '已完成',
  pending_approval: '待审批',
  awaiting_approval: '待审批',
  needs_input: '待补充',
  blocked: '规则拦截',
  error: '执行失败',
}

export const decisionSourceNames: Record<string, string> = {
  rule: '确定性规则',
  model: '模型决策',
  model_retry: '模型重试',
  read_only_fallback: '只读兜底',
}

export const chineseOrdinals = ['一', '二', '三', '四', '五', '六'] as const

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function traceCandidates(turn: Turn): TraceStep[] {
  const steps = Array.isArray(turn.trace.steps) ? turn.trace.steps : []
  const top: TraceStep = {
    tool: turn.trace.tool,
    status: turn.trace.status,
    decision_source: turn.trace.decision_source,
    arguments: turn.trace.arguments,
    result: turn.trace.result,
  }
  return [top, ...[...steps].reverse()]
}

export function turnExecutedTools(
  turn: Turn,
  tools: readonly string[],
  requireOk = true,
): boolean {
  const set = new Set(tools)
  return traceCandidates(turn).some(
    (step) => set.has(step.tool) && (!requireOk || step.status === 'ok'),
  )
}

function parseCandidate(value: unknown): AgentCandidate | null {
  if (!isRecord(value)) return null
  const { id, title, city, monthly_rent_cny } = value
  if (
    typeof id !== 'string' ||
    typeof title !== 'string' ||
    typeof city !== 'string' ||
    typeof monthly_rent_cny !== 'number'
  ) {
    return null
  }
  return { id, title, city, monthly_rent_cny }
}

function parseViewingSlot(value: unknown): ViewingSlot | null {
  if (!isRecord(value)) return null
  const { starts_at, ends_at, travel_buffer_minutes } = value
  if (typeof starts_at !== 'string' || typeof ends_at !== 'string') return null
  return {
    starts_at,
    ends_at,
    travel_buffer_minutes:
      typeof travel_buffer_minutes === 'number' ? travel_buffer_minutes : 30,
  }
}

function isExternalProvider(value: unknown): value is ExternalProvider {
  return (
    value === 'guanyu' ||
    value === 'fang' ||
    value === 'wellcee' ||
    value === 'anjuke' ||
    value === 'beike' ||
    value === 'lianjia'
  )
}

function isMatchTier(value: unknown): value is MatchTier {
  return (
    value === 'keyword_direct' ||
    value === 'company_district' ||
    value === 'adjacent_district' ||
    value === 'city_fallback'
  )
}

function isCoordPrecision(value: unknown): value is CoordPrecision {
  return value === 'exact' || value === 'district_approx'
}

function isCommuteStatus(value: unknown): value is CommuteStatus {
  return (
    value === 'estimated' ||
    value === 'not_requested' ||
    value === 'missing_origin' ||
    value === 'origin_not_found' ||
    value === 'destination_not_found' ||
    value === 'route_not_found' ||
    value === 'service_unavailable'
  )
}

function isDistrictSearchMode(value: unknown): value is DistrictSearchMode {
  return (
    value === 'district_priority' ||
    value === 'keyword_direct' ||
    value === 'district_confirmation_required' ||
    value === 'citywide_override' ||
    value === 'cross_district_keyword' ||
    value === 'standard'
  )
}

function isDistrictSortBasis(value: unknown): value is DistrictSortBasis {
  return (
    value === 'distance_commute' ||
    value === 'district_then_rent' ||
    value === 'rent'
  )
}

function parseStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .filter((item): item is string => typeof item === 'string')
    .map((item) => item.trim())
    .filter(Boolean)
}

export function parseDistrictSearchMeta(
  value: unknown,
): DistrictSearchMeta | null {
  if (!isRecord(value) || !isDistrictSearchMode(value.mode)) return null
  const destinationAddress =
    typeof value.destination_address === 'string' &&
    value.destination_address.trim()
      ? value.destination_address.trim()
      : null
  const companyDistrict =
    typeof value.company_district === 'string' && value.company_district.trim()
      ? value.company_district.trim()
      : null
  const sortBasis: DistrictSortBasis = isDistrictSortBasis(value.sort_basis)
    ? value.sort_basis
    : 'rent'
  return {
    mode: value.mode,
    destination_address: destinationAddress,
    company_district: companyDistrict,
    adjacent_districts: parseStringList(value.adjacent_districts),
    used_city_fallback: value.used_city_fallback === true,
    sort_basis: sortBasis,
    available_districts: parseStringList(value.available_districts),
    effective_districts: parseStringList(value.effective_districts),
  }
}

const providerDefaultLabels: Record<ExternalProvider, string> = {
  guanyu: '龙湖冠寓',
  fang: '房天下',
  wellcee: 'Wellcee',
  anjuke: '安居客',
  beike: '贝壳找房',
  lianjia: '链家',
}

function parseExternalListing(value: unknown): ExternalMatchCardItem | null {
  if (!isRecord(value)) return null
  const title = typeof value.title === 'string' ? value.title : ''
  const city = typeof value.city === 'string' ? value.city : ''
  const monthlyRent =
    typeof value.monthly_rent_cny === 'number' ? value.monthly_rent_cny : null
  if (!title || !city || monthlyRent === null) return null

  const rawExt = isRecord(value.external_source) ? value.external_source : null
  let externalSource: Listing['external_source'] = null
  if (
    rawExt &&
    isExternalProvider(rawExt.provider) &&
    typeof rawExt.reference === 'string'
  ) {
    externalSource = {
      provider: rawExt.provider,
      reference: rawExt.reference,
      url: typeof rawExt.url === 'string' ? rawExt.url : '',
      queried_at:
        typeof rawExt.queried_at === 'string' ? rawExt.queried_at : '',
      rent_from_cny:
        typeof rawExt.rent_from_cny === 'number'
          ? rawExt.rent_from_cny
          : monthlyRent,
      rent_to_cny:
        typeof rawExt.rent_to_cny === 'number'
          ? rawExt.rent_to_cny
          : monthlyRent,
      photo_url: typeof rawExt.photo_url === 'string' ? rawExt.photo_url : null,
      floor: typeof rawExt.floor === 'string' ? rawExt.floor : null,
      tags: Array.isArray(rawExt.tags)
        ? rawExt.tags.filter((tag): tag is string => typeof tag === 'string')
        : [],
      ...(rawExt.snapshot_fallback === true ? { snapshot_fallback: true } : {}),
      ...(isMatchTier(rawExt.match_tier)
        ? { match_tier: rawExt.match_tier }
        : {}),
      ...(typeof rawExt.match_district === 'string' &&
      rawExt.match_district.trim()
        ? { match_district: rawExt.match_district.trim() }
        : {}),
      ...(typeof rawExt.matched_keyword === 'string' &&
      rawExt.matched_keyword.trim()
        ? { matched_keyword: rawExt.matched_keyword.trim() }
        : {}),
      ...(typeof rawExt.distance_meters === 'number' &&
      Number.isFinite(rawExt.distance_meters) &&
      rawExt.distance_meters >= 0
        ? { distance_meters: rawExt.distance_meters }
        : {}),
      ...(typeof rawExt.transit_duration_seconds === 'number' &&
      Number.isFinite(rawExt.transit_duration_seconds) &&
      rawExt.transit_duration_seconds > 0
        ? { transit_duration_seconds: rawExt.transit_duration_seconds }
        : {}),
      ...(isCommuteStatus(rawExt.commute_status)
        ? { commute_status: rawExt.commute_status }
        : {}),
      ...(isCoordPrecision(rawExt.coord_precision)
        ? { coord_precision: rawExt.coord_precision }
        : {}),
    }
  }

  const topPhoto =
    typeof value.photo_url === 'string' && value.photo_url.trim()
      ? value.photo_url.trim()
      : null
  const photoUrl = externalSource?.photo_url || topPhoto || null

  const id =
    typeof value.id === 'string' && value.id
      ? value.id
      : externalSource
        ? `${externalSource.provider}:${externalSource.reference}`
        : `${city}:${title}:${monthlyRent}`

  const sourceName =
    typeof value.source_name === 'string' && value.source_name.trim()
      ? value.source_name.trim()
      : externalSource
        ? providerDefaultLabels[externalSource.provider]
        : '平台房源'

  const listing: Listing = {
    id,
    title,
    city,
    district: typeof value.district === 'string' ? value.district : null,
    layout: typeof value.layout === 'string' ? value.layout : null,
    area_sqm: typeof value.area_sqm === 'number' ? value.area_sqm : null,
    monthly_rent_cny: monthlyRent,
    min_lease_months:
      typeof value.min_lease_months === 'number'
        ? value.min_lease_months
        : null,
    source_note:
      typeof value.source_note === 'string' ? value.source_note : null,
    address: typeof value.address === 'string' ? value.address : null,
    monthly_management_fee_cny:
      typeof value.monthly_management_fee_cny === 'number'
        ? value.monthly_management_fee_cny
        : null,
    agency_fee_cny:
      typeof value.agency_fee_cny === 'number' ? value.agency_fee_cny : null,
    deposit_cny:
      typeof value.deposit_cny === 'number' ? value.deposit_cny : null,
    source_kind: 'external',
    source_name: sourceName,
    snapshot_date:
      typeof value.snapshot_date === 'string' ? value.snapshot_date : '',
    confirmed_fields: {},
    rent_quote_conflict: value.rent_quote_conflict === true,
    external_source: externalSource,
  }

  return { listing, photoUrl }
}

function parseSourceStatus(value: unknown): SourceStatus | null {
  if (!isRecord(value)) return null
  if (!isExternalProvider(value.provider)) return null
  const status = value.status
  if (
    status !== 'ok' &&
    status !== 'auth_required' &&
    status !== 'verification_required' &&
    status !== 'unsupported_city' &&
    status !== 'unavailable'
  ) {
    return null
  }
  const cacheStatus = value.cache_status
  const normalizedCache: SourceStatus['cache_status'] =
    cacheStatus === 'live' ||
    cacheStatus === 'hit' ||
    cacheStatus === 'partial_hit' ||
    cacheStatus === 'none'
      ? cacheStatus
      : 'none'
  return {
    provider: value.provider,
    label:
      typeof value.label === 'string' && value.label
        ? value.label
        : providerDefaultLabels[value.provider],
    status,
    count: typeof value.count === 'number' ? value.count : 0,
    cache_status: normalizedCache,
    stale: value.stale === true,
    revalidating: value.revalidating === true,
    updated_at: typeof value.updated_at === 'string' ? value.updated_at : null,
    message: typeof value.message === 'string' ? value.message : null,
    setup_command:
      typeof value.setup_command === 'string' ? value.setup_command : null,
  }
}

export function extractSearchResult(turn: Turn): TraceSearchResult | null {
  for (const step of traceCandidates(turn)) {
    if (
      step.tool !== 'search_listings' ||
      step.status !== 'ok' ||
      step.arguments.scope === 'platform'
    ) {
      continue
    }
    const result = step.result
    const rawMatches = Array.isArray(result.matches) ? result.matches : []
    const matches = rawMatches
      .map(parseCandidate)
      .filter((item): item is AgentCandidate => item !== null)
    const rawPending = Array.isArray(result.pending_ids)
      ? result.pending_ids
      : []
    const pendingIds = rawPending.filter(
      (item): item is string => typeof item === 'string',
    )
    const code = typeof result.code === 'string' ? result.code : null
    if (!matches.length && !pendingIds.length) continue
    return { matches, pendingIds, code }
  }
  return null
}

function normalizeCriteriaString(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  return trimmed || null
}

function normalizeCriteriaPositiveInt(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    return null
  }
  return Math.trunc(value)
}

export function parseSearchCriteriaSnapshot(
  value: unknown,
): SearchCriteriaSnapshot | null {
  if (!isRecord(value)) return null
  const snapshot: SearchCriteriaSnapshot = {
    city: normalizeCriteriaString(value.city),
    max_monthly_rent_cny: normalizeCriteriaPositiveInt(
      value.max_monthly_rent_cny,
    ),
    lease_months: normalizeCriteriaPositiveInt(value.lease_months),
    destination_address: normalizeCriteriaString(value.destination_address),
    preferences_text: normalizeCriteriaString(value.preferences_text),
  }
  if (
    snapshot.city === null &&
    snapshot.max_monthly_rent_cny === null &&
    snapshot.lease_months === null &&
    snapshot.destination_address === null &&
    snapshot.preferences_text === null
  ) {
    return null
  }
  return snapshot
}

export function extractEffectiveCriteria(
  turn: Turn,
): SearchCriteriaSnapshot | null {
  for (const step of traceCandidates(turn)) {
    const parsed = parseSearchCriteriaSnapshot(step.result.effective_criteria)
    if (parsed) return parsed
  }
  return null
}

export function extractActiveTemporaryCriteria(
  session: AgentSession | null | undefined,
  workspace?: {
    city?: string | null
    max_monthly_rent_cny?: number | null
    lease_months?: number | null
    destination_address?: string | null
    preferences_text?: string | null
  } | null,
): SearchCriteriaSnapshot | null {
  const parsed = parseSearchCriteriaSnapshot(session?.facts.temporary_search)
  if (!parsed) return null

  const wsCity = normalizeCriteriaString(workspace?.city)
  const wsRent = normalizeCriteriaPositiveInt(workspace?.max_monthly_rent_cny)
  const wsLease = normalizeCriteriaPositiveInt(workspace?.lease_months)
  const wsDest = normalizeCriteriaString(workspace?.destination_address)
  const wsPref = normalizeCriteriaString(workspace?.preferences_text)

  const active: SearchCriteriaSnapshot = {
    city: parsed.city !== null && parsed.city !== wsCity ? parsed.city : null,
    max_monthly_rent_cny:
      parsed.max_monthly_rent_cny !== null &&
      parsed.max_monthly_rent_cny !== wsRent
        ? parsed.max_monthly_rent_cny
        : null,
    lease_months:
      parsed.lease_months !== null && parsed.lease_months !== wsLease
        ? parsed.lease_months
        : null,
    destination_address:
      parsed.destination_address !== null &&
      parsed.destination_address !== wsDest
        ? parsed.destination_address
        : null,
    preferences_text:
      parsed.preferences_text !== null && parsed.preferences_text !== wsPref
        ? parsed.preferences_text
        : null,
  }

  return parseSearchCriteriaSnapshot(active)
}

export function resolveSessionEffectiveCriteria(
  session: AgentSession | null | undefined,
  workspace?: {
    city?: string | null
    max_monthly_rent_cny?: number | null
    lease_months?: number | null
    destination_address?: string | null
    preferences_text?: string | null
  } | null,
): SearchCriteriaSnapshot {
  const temp = parseSearchCriteriaSnapshot(session?.facts.temporary_search)
  return {
    city:
      temp?.city ??
      normalizeCriteriaString(session?.facts.city) ??
      normalizeCriteriaString(workspace?.city),
    max_monthly_rent_cny:
      temp?.max_monthly_rent_cny ??
      normalizeCriteriaPositiveInt(session?.facts.max_monthly_rent_cny) ??
      normalizeCriteriaPositiveInt(workspace?.max_monthly_rent_cny),
    lease_months:
      temp?.lease_months ??
      normalizeCriteriaPositiveInt(session?.facts.lease_months) ??
      normalizeCriteriaPositiveInt(workspace?.lease_months),
    destination_address:
      temp?.destination_address ??
      normalizeCriteriaString(workspace?.destination_address),
    preferences_text:
      temp?.preferences_text ??
      normalizeCriteriaString(workspace?.preferences_text),
  }
}

export function formatCriteriaTags(criteria: SearchCriteriaSnapshot): string[] {
  const tags: string[] = []
  if (criteria.city) tags.push(criteria.city)
  if (criteria.max_monthly_rent_cny !== null) {
    tags.push(`¥${formatAmount(criteria.max_monthly_rent_cny)}/月`)
  }
  if (criteria.lease_months !== null) {
    tags.push(`${criteria.lease_months} 个月`)
  }
  if (criteria.destination_address) {
    tags.push(`通勤：${criteria.destination_address}`)
  }
  if (criteria.preferences_text) {
    tags.push(`偏好：${criteria.preferences_text}`)
  }
  return tags
}

function parseExternalSearchArgs(
  step: TraceStep,
): TraceExternalSearchResult['searchArgs'] {
  const fromResult = isRecord(step.result.search_args)
    ? step.result.search_args
    : null
  const fromEffective = isRecord(step.result.effective_criteria)
    ? step.result.effective_criteria
    : null
  const fromArgs = isRecord(step.arguments) ? step.arguments : null
  const pick = (key: string) => {
    if (
      fromResult &&
      key in fromResult &&
      fromResult[key] !== undefined &&
      fromResult[key] !== null
    ) {
      return fromResult[key]
    }
    if (
      fromEffective &&
      key in fromEffective &&
      fromEffective[key] !== undefined &&
      fromEffective[key] !== null
    ) {
      return fromEffective[key]
    }
    return fromArgs?.[key]
  }

  const city = pick('city')
  const maxRent = pick('max_monthly_rent_cny')
  const leaseMonths = pick('lease_months')
  const keyword = pick('keyword')
  const destinationAddress = pick('destination_address')
  const targetDistrict = pick('target_district')
  const skipDistrictPriority = pick('skip_district_priority')

  return {
    ...(typeof city === 'string' && city.trim() ? { city: city.trim() } : {}),
    ...(typeof maxRent === 'number' && Number.isFinite(maxRent)
      ? { max_monthly_rent_cny: maxRent }
      : {}),
    ...(typeof leaseMonths === 'number' && Number.isFinite(leaseMonths)
      ? { lease_months: leaseMonths }
      : {}),
    ...(typeof keyword === 'string' && keyword.trim()
      ? { keyword: keyword.trim() }
      : {}),
    ...(typeof destinationAddress === 'string' && destinationAddress.trim()
      ? { destination_address: destinationAddress.trim() }
      : {}),
    ...(typeof targetDistrict === 'string' && targetDistrict.trim()
      ? { target_district: targetDistrict.trim() }
      : {}),
    ...(typeof skipDistrictPriority === 'boolean'
      ? { skip_district_priority: skipDistrictPriority }
      : {}),
  }
}

function isPlatformSearchCandidate(step: TraceStep): boolean {
  if (step.tool === 'search_external_listings') return true
  if (step.tool === 'search_listings' && step.arguments.scope === 'platform') {
    return true
  }
  return (
    Array.isArray(step.result.external_matches) ||
    Array.isArray(step.result.source_statuses)
  )
}

export function extractExternalMatches(
  turn: Turn,
): TraceExternalSearchResult | null {
  for (const step of traceCandidates(turn)) {
    if (!isPlatformSearchCandidate(step)) continue
    const result = step.result
    const districtSearch = parseDistrictSearchMeta(result.district_search)
    const rawMatches = Array.isArray(result.external_matches)
      ? result.external_matches
      : []
    const matches = rawMatches
      .map(parseExternalListing)
      .filter((item): item is ExternalMatchCardItem => item !== null)
    const rawPendingIds = Array.isArray(result.pending_ids)
      ? result.pending_ids
      : []
    const pendingIds = rawPendingIds.filter(
      (item): item is string => typeof item === 'string' && item.trim() !== '',
    )
    const rawStatuses = Array.isArray(result.source_statuses)
      ? result.source_statuses
      : []
    const sourceStatuses = rawStatuses
      .map(parseSourceStatus)
      .filter((item): item is SourceStatus => item !== null)

    if (
      districtSearch?.mode === 'district_confirmation_required' &&
      !matches.length
    ) {
      continue
    }
    if (!matches.length && !sourceStatuses.length) continue

    const searchArgs = parseExternalSearchArgs(step)
    const keywordFallback = result.keyword_fallback === true

    return {
      matches,
      ...(pendingIds.length ? { pendingIds } : {}),
      sourceStatuses,
      districtSearch,
      ...(keywordFallback ? { keywordFallback: true } : {}),
      searchArgs,
    }
  }
  return null
}

const FOLLOWUP_ERROR_MESSAGES: Record<string, string> = {
  context_budget_exceeded: '上下文预算受限，已降级展示工具结果',
  model_unavailable: '模型服务暂不可用，已降级展示工具结果',
  invalid_model_tool_call: '模型汇总工具调用无效，已降级展示工具结果',
  final_reply_required: '模型未按要求直接回复，已降级展示工具结果',
}

export function extractFollowupError(turn: Turn): string | null {
  for (const step of traceCandidates(turn)) {
    const code = step.result.followup_error
    if (typeof code === 'string' && code.trim()) {
      return code.trim()
    }
  }
  return null
}

export function followupErrorMessage(code: string): string {
  return FOLLOWUP_ERROR_MESSAGES[code] ?? '后续汇总降级，已展示工具结果'
}

export function hasWorkspaceSynced(turn: Turn): boolean {
  return traceCandidates(turn).some(
    (step) => step.result.workspace_synced === true,
  )
}

const DIRECT_REPLY_TOOLS: ReadonlySet<string> = new Set([
  'direct_reply',
  'respond_to_user',
])

export function isDirectReplyTurn(turn: Turn): boolean {
  if (!DIRECT_REPLY_TOOLS.has(turn.trace.tool)) return false
  const steps = Array.isArray(turn.trace.steps) ? turn.trace.steps : []
  if (steps.length === 0) return true
  return steps.length === 1 && DIRECT_REPLY_TOOLS.has(steps[0]?.tool ?? '')
}

export function extractMapContext(turn: Turn): MapResolveResult | null {
  for (const step of traceCandidates(turn)) {
    const raw = step.result.map_context
    if (!isRecord(raw)) continue
    if (
      (raw.mode !== 'demo' && raw.mode !== 'amap') ||
      !Array.isArray(raw.items)
    ) {
      continue
    }
    return raw as unknown as MapResolveResult
  }
  return null
}

export function extractListingPreview(
  turn: Turn,
): TraceExtractedListingPreview | null {
  for (const step of traceCandidates(turn)) {
    const result = step.result
    const rawExtracted = result.extracted_listing
    if (!isRecord(rawExtracted)) continue

    const extracted: Partial<ListingInput> = {}
    if (typeof rawExtracted.title === 'string' && rawExtracted.title.trim()) {
      extracted.title = rawExtracted.title.trim()
    }
    if (typeof rawExtracted.city === 'string' && rawExtracted.city.trim()) {
      extracted.city = rawExtracted.city.trim()
    }
    if (typeof rawExtracted.district === 'string') {
      extracted.district = rawExtracted.district.trim() || null
    }
    if (typeof rawExtracted.layout === 'string') {
      extracted.layout = rawExtracted.layout.trim() || null
    }
    if (typeof rawExtracted.area_sqm === 'number') {
      extracted.area_sqm = rawExtracted.area_sqm
    }
    if (typeof rawExtracted.monthly_rent_cny === 'number') {
      extracted.monthly_rent_cny = rawExtracted.monthly_rent_cny
    }
    if (typeof rawExtracted.min_lease_months === 'number') {
      extracted.min_lease_months = rawExtracted.min_lease_months
    }
    if (typeof rawExtracted.source_note === 'string') {
      extracted.source_note = rawExtracted.source_note.trim() || null
    }
    if (typeof rawExtracted.address === 'string') {
      extracted.address = rawExtracted.address.trim() || null
    }
    if (typeof rawExtracted.monthly_management_fee_cny === 'number') {
      extracted.monthly_management_fee_cny =
        rawExtracted.monthly_management_fee_cny
    }
    if (typeof rawExtracted.agency_fee_cny === 'number') {
      extracted.agency_fee_cny = rawExtracted.agency_fee_cny
    }
    if (typeof rawExtracted.deposit_cny === 'number') {
      extracted.deposit_cny = rawExtracted.deposit_cny
    }

    const riskNotes = Array.isArray(result.risk_notes)
      ? result.risk_notes.filter(
          (item): item is string =>
            typeof item === 'string' && item.trim().length > 0,
        )
      : []
    const missingFields = Array.isArray(result.missing_fields)
      ? result.missing_fields.filter(
          (item): item is string =>
            typeof item === 'string' && item.trim().length > 0,
        )
      : []

    const alreadySaved =
      step.tool === 'import_listing' &&
      step.status === 'ok' &&
      isRecord(result.listing) &&
      typeof result.listing.id === 'string'

    if (
      !Object.keys(extracted).length &&
      !riskNotes.length &&
      !missingFields.length
    ) {
      continue
    }

    return {
      extracted,
      riskNotes,
      missingFields,
      alreadySaved,
    }
  }
  return null
}

export function extractPreferencesUpdate(
  turn: Turn,
): TracePreferencesUpdate | null {
  for (const step of traceCandidates(turn)) {
    if (step.tool !== 'update_workspace_preferences' || step.status !== 'ok')
      continue
    const result = step.result
    const preferencesText =
      typeof result.preferences_text === 'string' &&
      result.preferences_text.trim()
        ? result.preferences_text.trim()
        : null
    const destinationAddress =
      typeof result.destination_address === 'string' &&
      result.destination_address.trim()
        ? result.destination_address.trim()
        : null
    const city =
      typeof result.city === 'string' && result.city.trim()
        ? result.city.trim()
        : null
    const maxMonthlyRentCny =
      typeof result.max_monthly_rent_cny === 'number'
        ? result.max_monthly_rent_cny
        : null
    const leaseMonths =
      typeof result.lease_months === 'number' ? result.lease_months : null
    return {
      preferencesText,
      destinationAddress,
      city,
      maxMonthlyRentCny,
      leaseMonths,
    }
  }
  return null
}

export function extractCompareItems(turn: Turn): TraceCompareItem[] {
  for (const step of traceCandidates(turn)) {
    if (step.tool !== 'compare_listings' || step.status !== 'ok') continue
    const rawItems = Array.isArray(step.result.items) ? step.result.items : []
    const parsed: TraceCompareItem[] = []
    for (const raw of rawItems) {
      if (!isRecord(raw)) continue
      const listing = parseCandidate(raw.listing)
      if (!listing || !isRecord(raw.costs) || !isRecord(raw.commute)) continue
      const monthly = raw.costs.monthly_known_total_cny
      const firstMonth = raw.costs.first_month_known_outlay_cny
      if (typeof monthly !== 'number' || typeof firstMonth !== 'number')
        continue
      const unknownFields = Array.isArray(raw.costs.unknown_fields)
        ? raw.costs.unknown_fields.filter(
            (item): item is string => typeof item === 'string',
          )
        : []
      const commuteStatus =
        typeof raw.commute.status === 'string'
          ? raw.commute.status
          : 'not_requested'
      const commuteSource =
        typeof raw.commute.source === 'string' ? raw.commute.source : null
      const duration =
        typeof raw.commute.duration_seconds === 'number'
          ? raw.commute.duration_seconds
          : null
      const usesRange =
        isRecord(raw.listing) && raw.listing.uses_source_range === true
      parsed.push({
        listing: { ...listing, uses_source_range: usesRange },
        costs: {
          monthly_known_total_cny: monthly,
          first_month_known_outlay_cny: firstMonth,
          unknown_fields: unknownFields,
        },
        commute: {
          status: commuteStatus,
          source: commuteSource,
          duration_seconds: duration,
        },
      })
    }
    if (parsed.length) return parsed
  }
  return []
}

export function extractViewingDraft(turn: Turn): TraceViewingDraft | null {
  for (const step of traceCandidates(turn)) {
    if (
      (step.tool !== 'draft_viewing' && step.tool !== 'draft_reschedule') ||
      (step.status !== 'ok' && step.status !== 'needs_input')
    ) {
      continue
    }
    const result = step.result
    const draftId = result.draft_id
    const operation = result.operation
    const listingTitle = result.listing_title
    const slot = parseViewingSlot(result.slot)
    if (
      typeof draftId !== 'string' ||
      (operation !== 'create' && operation !== 'reschedule') ||
      typeof listingTitle !== 'string' ||
      !slot
    ) {
      continue
    }
    return {
      draft_id: draftId,
      operation,
      listing_title: listingTitle,
      slot,
    }
  }
  return null
}

function isApprovalStatus(value: unknown): value is ApprovalStatus {
  return (
    value === 'pending' ||
    value === 'verifying' ||
    value === 'approved' ||
    value === 'rejected' ||
    value === 'expired' ||
    value === 'failed'
  )
}

function parsePendingAction(value: unknown): PendingAction | null {
  if (!isRecord(value)) return null
  const { id, session_id, workspace_id, tool, title, summary, status } = value
  if (
    typeof id !== 'string' ||
    !id ||
    typeof session_id !== 'string' ||
    typeof workspace_id !== 'string' ||
    typeof tool !== 'string' ||
    !tool ||
    typeof title !== 'string' ||
    typeof summary !== 'string' ||
    !isApprovalStatus(status)
  ) {
    return null
  }
  return {
    id,
    session_id,
    workspace_id,
    tool,
    title,
    summary,
    ...(Array.isArray(value.save_options) &&
    value.save_options.every(
      (option) =>
        isRecord(option) &&
        typeof option.id === 'string' &&
        typeof option.title === 'string' &&
        typeof option.monthly_rent_cny === 'number' &&
        typeof option.selected === 'boolean',
    )
      ? { save_options: value.save_options }
      : {}),
    preview: isRecord(value.preview) ? value.preview : {},
    status,
    result: isRecord(value.result) ? value.result : null,
    created_at: typeof value.created_at === 'string' ? value.created_at : '',
    resolved_at:
      typeof value.resolved_at === 'string' ? value.resolved_at : null,
  }
}

export function extractPendingAction(turn: Turn): PendingAction | null {
  for (const step of traceCandidates(turn)) {
    const parsed = parsePendingAction(step.result.pending_action)
    if (parsed) return parsed
  }
  return null
}

export function extractCitations(turn: Turn): TraceCitation[] {
  for (const step of traceCandidates(turn)) {
    const items = step.result.citations
    if (!Array.isArray(items)) continue
    const parsed: TraceCitation[] = []
    for (const item of items) {
      if (!isRecord(item)) continue
      if (typeof item.id !== 'string' || typeof item.title !== 'string') {
        continue
      }
      const sourceKind =
        item.source_kind === 'workspace_doc' || item.source_kind === 'official'
          ? item.source_kind
          : undefined
      const documentId =
        typeof item.document_id === 'string' && item.document_id.trim()
          ? item.document_id.trim()
          : item.document_id === null
            ? null
            : undefined
      const rawUrl = typeof item.url === 'string' ? item.url.trim() : ''
      const hasSafeUrl = isSafeHttpUrl(rawUrl)
      const isWorkspaceDoc =
        sourceKind === 'workspace_doc' ||
        (!hasSafeUrl && typeof documentId === 'string')

      if (!isWorkspaceDoc && !hasSafeUrl) continue

      parsed.push({
        id: item.id,
        title: item.title,
        region: typeof item.region === 'string' ? item.region : '',
        effective: typeof item.effective === 'string' ? item.effective : '',
        until: typeof item.until === 'string' ? item.until : null,
        url: hasSafeUrl ? rawUrl : '',
        article: typeof item.article === 'string' ? item.article : '',
        scope: typeof item.scope === 'string' ? item.scope : null,
        ...(sourceKind ? { source_kind: sourceKind } : {}),
        ...(documentId !== undefined ? { document_id: documentId } : {}),
      })
    }
    if (parsed.length) return parsed
  }
  return []
}

const route = '/api/agent/sessions'

function workspaceSessionsRoute(workspaceId: string) {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/sessions`
}

async function consumeTurnStream(
  response: Response,
  options: StreamTurnOptions,
): Promise<Turn | null> {
  try {
    for await (const frame of readSseEvents(response, {
      signal: options.signal,
      invalidContentTypeMessage: '暂时无法接收处理进度。',
      onAbort: 'throw',
    })) {
      const payload: unknown = JSON.parse(frame.data)
      if (frame.event === 'progress') {
        if (options.onProgress) {
          await options.onProgress(payload as TurnProgress)
        }
      } else if (frame.event === 'delta') {
        if (isRecord(payload) && typeof payload.text === 'string') {
          options.onDelta?.(payload.text)
        }
      } else if (frame.event === 'cancelled') {
        const code =
          isRecord(payload) && typeof payload.code === 'string'
            ? payload.code
            : 'turn_cancelled'
        const message =
          isRecord(payload) &&
          typeof payload.message === 'string' &&
          payload.message.trim()
            ? payload.message
            : '已停止生成。'
        options.onCancelled?.({ code, message })
        return null
      } else if (frame.event === 'completed') {
        return payload as Turn
      } else if (frame.event === 'failed') {
        throw new TurnEndedError((payload as { message: string }).message)
      } else if (frame.event === 'interrupted') {
        throw new ApiError((payload as { message: string }).message)
      }
    }
  } catch (cause) {
    if (isAbortError(cause)) return null
    throw cause
  }
  if (options.signal?.aborted) return null
  throw new ApiError('连接中断，可以恢复这一轮。')
}

export function fetchWorkspaceSessions(
  workspaceId: string,
): Promise<SessionSummary[]> {
  return requestJson<SessionSummary[]>(workspaceSessionsRoute(workspaceId))
}

export function createWorkspaceSession(
  workspaceId: string,
  title?: string,
): Promise<CreatedWorkspaceSession> {
  return requestJson<CreatedWorkspaceSession>(
    workspaceSessionsRoute(workspaceId),
    {
      method: 'POST',
      ...(title
        ? {
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title }),
          }
        : {}),
    },
  )
}

export function readWorkspaceSession(
  workspaceId: string,
  sessionId: string,
  before?: number,
): Promise<AgentSession> {
  return requestJson<AgentSession>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}${before ? `?before=${before}` : ''}`,
  )
}

export function renameWorkspaceSession(
  workspaceId: string,
  sessionId: string,
  title: string,
): Promise<SessionSummary> {
  return requestJson<SessionSummary>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    },
  )
}

const approvalFallbackMessage = (status: number) =>
  `审批请求失败（HTTP ${status}）。`

export function approvePendingAction(
  workspaceId: string,
  sessionId: string,
  actionId: string,
  selectedIds?: string[],
): Promise<PendingAction> {
  return requestJson<PendingAction>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/approvals/${encodeURIComponent(actionId)}/approve`,
    selectedIds
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ selected_ids: selectedIds }),
        }
      : { method: 'POST' },
    { fallbackMessage: approvalFallbackMessage },
  )
}

export function rejectPendingAction(
  workspaceId: string,
  sessionId: string,
  actionId: string,
): Promise<PendingAction> {
  return requestJson<PendingAction>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/approvals/${encodeURIComponent(actionId)}/reject`,
    { method: 'POST' },
    { fallbackMessage: approvalFallbackMessage },
  )
}

export function deleteWorkspaceSession(
  workspaceId: string,
  sessionId: string,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}`,
    { method: 'DELETE' },
  )
}

const stopTaskFallbackMessage = (status: number) =>
  `中止本轮任务失败（HTTP ${status}）。`

const steerTaskFallbackMessage = (status: number) =>
  `发送中途引导失败（HTTP ${status}）。`

const answerTaskFallbackMessage = (status: number) =>
  `提交补答失败（HTTP ${status}）。`

export function stopWorkspaceTask(
  workspaceId: string,
  sessionId: string,
  taskId: string,
): Promise<AgentSession> {
  return requestJson<AgentSession>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/stop`,
    { method: 'POST' },
    { fallbackMessage: stopTaskFallbackMessage },
  )
}

export function continueWorkspaceTask(
  workspaceId: string,
  sessionId: string,
  taskId: string,
  afterTurnId: number,
): Promise<AgentSession> {
  return requestJson<AgentSession>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/continue`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ after_turn_id: afterTurnId }),
    },
    { fallbackMessage: '继续任务失败，请核对最新进度。' },
  )
}

export function steerWorkspaceTask(
  workspaceId: string,
  sessionId: string,
  taskId: string,
  payload: TaskInputPayload,
): Promise<TaskInputReceipt> {
  return requestJson<TaskInputReceipt>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/steer`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    { fallbackMessage: steerTaskFallbackMessage },
  )
}

export function answerWorkspaceTask(
  workspaceId: string,
  sessionId: string,
  taskId: string,
  payload: TaskInputPayload,
): Promise<TaskInputReceipt> {
  return requestJson<TaskInputReceipt>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/answer`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    { fallbackMessage: answerTaskFallbackMessage },
  )
}

const reviseTaskFallbackMessage = (status: number) =>
  `修改要求提交失败（HTTP ${status}）。`

export function reviseWorkspaceTask(
  workspaceId: string,
  sessionId: string,
  taskId: string,
  pendingActionId: string,
  text: string,
): Promise<AgentSession> {
  return requestJson<AgentSession>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/tasks/${encodeURIComponent(taskId)}/revise`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pending_action_id: pendingActionId,
        text,
      }),
    },
    { fallbackMessage: reviseTaskFallbackMessage },
  )
}

export function cancelWorkspaceTurn(
  workspaceId: string,
  sessionId: string,
  requestId: string,
): Promise<CancelTurnResult> {
  return requestJson<CancelTurnResult>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(requestId)}/cancel`,
    { method: 'POST' },
  )
}

export function previewRewindWorkspaceSession(
  workspaceId: string,
  sessionId: string,
  target: RewindTarget,
): Promise<RewindPreview> {
  return requestJson<RewindPreview>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/rewind/preview`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(target),
    },
  )
}

export function rewindWorkspaceSession(
  workspaceId: string,
  sessionId: string,
  target: RewindTarget,
  version: string,
  undoActionIds: string[] = [],
  undoListingIds: string[] = [],
): Promise<RewindResponse> {
  return requestJson<RewindResponse>(
    `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/rewind`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...target,
        version,
        undo_action_ids: undoActionIds,
        ...(undoListingIds.length ? { undo_listing_ids: undoListingIds } : {}),
      }),
    },
  )
}

export async function streamWorkspaceTurn(
  workspaceId: string,
  sessionId: string,
  request: ActiveTurn,
  options: StreamTurnOptions = {},
): Promise<Turn | null> {
  let response: Response
  try {
    response = await fetch(
      `${workspaceSessionsRoute(workspaceId)}/${encodeURIComponent(sessionId)}/turns/stream`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify({
          request_id: request.request_id,
          ...(request.exclude_listing_ids?.length
            ? { exclude_listing_ids: request.exclude_listing_ids }
            : {}),
          text: request.text,
          ...(request.attachments?.length
            ? { attachments: request.attachments }
            : {}),
        }),
        signal: options.signal,
      },
    )
  } catch (cause) {
    if (isAbortError(cause) || options.signal?.aborted) return null
    throw cause
  }
  return consumeTurnStream(response, options)
}

export function newSession() {
  return requestJson<Credentials>(route, { method: 'POST' })
}

export function readSession(credentials: Credentials, before?: number) {
  return requestJson<AgentSession>(
    `${route}/${credentials.id}${before ? `?before=${before}` : ''}`,
    {
      headers: { Authorization: `Bearer ${credentials.token}` },
    },
  )
}

export function previewRewindSession(
  credentials: Credentials,
  target: RewindTarget,
): Promise<RewindPreview> {
  return requestJson<RewindPreview>(
    `${route}/${encodeURIComponent(credentials.id)}/rewind/preview`,
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${credentials.token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(target),
    },
  )
}

export function rewindSession(
  credentials: Credentials,
  target: RewindTarget,
  version: string,
  undoActionIds: string[] = [],
  undoListingIds: string[] = [],
): Promise<RewindResponse> {
  return requestJson<RewindResponse>(
    `${route}/${encodeURIComponent(credentials.id)}/rewind`,
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${credentials.token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        ...target,
        version,
        undo_action_ids: undoActionIds,
        ...(undoListingIds.length ? { undo_listing_ids: undoListingIds } : {}),
      }),
    },
  )
}

export async function streamTurn(
  credentials: Credentials,
  request: ActiveTurn,
  options: StreamTurnOptions = {},
): Promise<Turn | null> {
  let response: Response
  try {
    response = await fetch(`${route}/${credentials.id}/turns/stream`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${credentials.token}`,
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify({
        request_id: request.request_id,
        ...(request.exclude_listing_ids?.length
          ? { exclude_listing_ids: request.exclude_listing_ids }
          : {}),
        text: request.text,
        ...(request.attachments?.length
          ? { attachments: request.attachments }
          : {}),
      }),
      signal: options.signal,
    })
  } catch (cause) {
    if (isAbortError(cause) || options.signal?.aborted) return null
    throw cause
  }
  return consumeTurnStream(response, options)
}

export interface Count {
  passed: number
  total: number
}
export interface EvalCase {
  id: string
  passed: boolean
  failures?: string[]
  failure?: string
  [key: string]: unknown
}
export interface EvaluationGroup {
  summary: Record<string, Count>
  cases: EvalCase[]
}
export interface Report {
  mode: 'demo' | 'model'
  model: string
  as_of: string
  split: string
  tools?: EvaluationGroup
  rag?: { vector: EvaluationGroup; filtered: EvaluationGroup }
}

export function readEvaluation() {
  return requestJson<{ reports: Report[] }>('/api/agent/evaluation')
}
