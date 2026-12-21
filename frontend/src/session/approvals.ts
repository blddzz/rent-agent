import type { AgentSession, PendingAction } from '../agent'
import { ApiError } from '../http'
import { formatAmount, formatSnapshotFallbackMessage } from '../listings'
import { memoryCategoryLabels, type MemoryCategory } from '../memories'

export function getSaveOptions(action: PendingAction | null | undefined) {
  return action?.tool === 'save_external_candidate' &&
    action.save_options?.length
    ? action.save_options
    : undefined
}

export function savedListingReceipts(action: PendingAction | null) {
  const result = action?.result
  if (
    action?.tool !== 'save_external_candidate' ||
    action.status !== 'approved' ||
    !Array.isArray(result?.listings)
  )
    return []
  const contains = (key: string, id: string) =>
    Array.isArray(result[key]) && result[key].includes(id)
  return result.listings.filter(isRecord).flatMap((item) => {
    const { id, title } = item
    if (typeof id !== 'string' || typeof title !== 'string') return []
    const outcome =
      result.undone === true || contains('undone_listing_ids', id)
        ? '已撤销保存'
        : contains('updated_listing_ids', id)
          ? '复用已有房源，来源已更新'
          : contains('existing_listing_ids', id)
            ? Array.isArray(result.updated_listing_ids)
              ? '仅复用已有房源'
              : '复用已有房源'
            : contains('created_listing_ids', id)
              ? '已保留'
              : '已保存'
    return [{ id, title, outcome }]
  })
}

export function partiallyUndone(action: PendingAction | null) {
  const result = action?.result
  return (
    result?.undone !== true &&
    Array.isArray(result?.undone_listing_ids) &&
    result.undone_listing_ids.length > 0
  )
}

export function approvedActionLabel(action: PendingAction | null) {
  if (partiallyUndone(action)) return '已批准 · 部分撤销'
  return action?.result?.undone === true ? '已批准 · 已撤销' : '已批准执行'
}

export function approvalSummary(action: PendingAction) {
  return getSaveOptions(action)
    ? '只将勾选的房源保存到当前工作区候选列表。'
    : action.summary
}

export type ApprovalDecision = 'approve' | 'reject'

export interface ApprovedSnapshotFallbackDisclosure {
  title: string
  snapshotDate: string | null
  message: string
}

export interface ApprovalFailureDetail {
  code: string | null
  message: string
}

export interface ApprovalState {
  readonly resolvedById: Readonly<Record<string, PendingAction>>
  readonly busyById: Readonly<Record<string, ApprovalDecision>>
  readonly errorById: Readonly<Record<string, string>>
}

export interface ApprovalApiPort {
  approvePendingAction(
    workspaceId: string,
    sessionId: string,
    actionId: string,
    selectedIds?: string[],
  ): Promise<PendingAction>
  rejectPendingAction(
    workspaceId: string,
    sessionId: string,
    actionId: string,
  ): Promise<PendingAction>
}

export interface RunPendingApprovalOptions {
  selectedIds?: string[]
  action: PendingAction
  decision: ApprovalDecision
  workspaceId: string
  sessionId: string
  getApprovalState: () => ApprovalState
  setApprovalState: (state: ApprovalState) => void
  getSession: () => AgentSession | null
  setSession: (session: AgentSession | null) => void
  api: ApprovalApiPort
  isCurrent?: () => boolean
  onError?: (cause: unknown) => void
}

export function createEmptyApprovalState(): ApprovalState {
  return {
    resolvedById: {},
    busyById: {},
    errorById: {},
  }
}

export function mergeResolvedActionsFromSession(
  state: ApprovalState,
  session: AgentSession | null | undefined,
): ApprovalState {
  const list = session?.resolved_actions
  if (!Array.isArray(list) || list.length === 0) {
    return state
  }
  let changed = false
  const nextResolved: Record<string, PendingAction> = { ...state.resolvedById }
  for (const action of list) {
    if (
      !action ||
      typeof action.id !== 'string' ||
      !action.id.trim() ||
      action.status === 'pending'
    ) {
      continue
    }
    const existing = nextResolved[action.id]
    if (!existing) {
      nextResolved[action.id] = action
      changed = true
    } else if (
      existing.status === 'verifying' &&
      action.status !== 'verifying'
    ) {
      nextResolved[action.id] = action
      changed = true
    }
  }
  if (!changed) {
    return state
  }
  return {
    resolvedById: nextResolved,
    busyById: state.busyById,
    errorById: state.errorById,
  }
}

export function hydrateApprovalStateFromSession(
  session: AgentSession | null | undefined,
): ApprovalState {
  return mergeResolvedActionsFromSession(createEmptyApprovalState(), session)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function extractApprovedSnapshotFallbacks(
  action: PendingAction | null | undefined,
): ApprovedSnapshotFallbackDisclosure[] {
  if (!action || action.status !== 'approved' || !isRecord(action.result)) {
    return []
  }

  const result = action.result
  const fallbackIds = new Set<string>(
    Array.isArray(result.snapshot_fallback_ids)
      ? result.snapshot_fallback_ids.filter(
          (item): item is string => typeof item === 'string' && !!item.trim(),
        )
      : [],
  )

  const rawListings: unknown[] =
    Array.isArray(result.listings) && result.listings.length > 0
      ? result.listings
      : isRecord(result.listing)
        ? [result.listing]
        : []

  const seenIds = new Set<string>()
  const disclosures: ApprovedSnapshotFallbackDisclosure[] = []

  for (const raw of rawListings) {
    if (!isRecord(raw)) continue
    const id = typeof raw.id === 'string' ? raw.id.trim() : ''
    if (id && seenIds.has(id)) continue

    const externalSource = isRecord(raw.external_source)
      ? raw.external_source
      : null
    const isFallback =
      externalSource?.snapshot_fallback === true ||
      (id !== '' && fallbackIds.has(id))
    if (!isFallback) continue

    if (id) seenIds.add(id)

    const title =
      typeof raw.title === 'string' && raw.title.trim()
        ? raw.title.trim()
        : '已保存房源'
    const rawSnapshotDate =
      typeof raw.snapshot_date === 'string' ? raw.snapshot_date.trim() : ''
    const queriedDate =
      externalSource && typeof externalSource.queried_at === 'string'
        ? externalSource.queried_at.trim().slice(0, 10)
        : ''
    const snapshotDate = rawSnapshotDate || queriedDate || null

    disclosures.push({
      title,
      snapshotDate,
      message: formatSnapshotFallbackMessage(snapshotDate),
    })
  }

  return disclosures
}

export function extractApprovalFailureDetail(
  action: PendingAction | null | undefined,
): ApprovalFailureDetail | null {
  if (!action || action.status !== 'failed') return null
  const result = isRecord(action.result) ? action.result : null
  const rawCode = typeof result?.code === 'string' ? result.code.trim() : ''
  const rawMessage =
    typeof result?.message === 'string' ? result.message.trim() : ''
  const defaultMessage =
    rawCode === 'approval_not_applied'
      ? '核实确认该次批准未实际写入，已保留原状态；若仍需执行，请确认新的待审批操作。'
      : '操作未能生效，请核对最新日程或房源状态。'
  return {
    code: rawCode || null,
    message: rawMessage || defaultMessage,
  }
}

export function formatApprovalExpiredMessage(
  action: PendingAction | null | undefined,
): string {
  const result = isRecord(action?.result) ? action.result : null
  const rawCode = typeof result?.code === 'string' ? result.code.trim() : ''
  if (rawCode === 'task_revised') {
    return '已因修改要求失效，未更改工作区数据。'
  }
  if (rawCode === 'task_stopped') {
    return '已因中止本轮任务失效，未更改工作区数据。'
  }
  return '该待审批操作已失效，未更改工作区数据。'
}

export function resolveEffectivePendingAction(
  turnAction: PendingAction | null | undefined,
  sessionPending: PendingAction | null | undefined,
  resolvedById: Readonly<Record<string, PendingAction>>,
): PendingAction | null {
  if (!turnAction) return null
  const resolved = resolvedById[turnAction.id]
  if (resolved) return resolved
  if (sessionPending?.id === turnAction.id) return sessionPending
  return turnAction
}

export function getActivePendingAction(
  session: AgentSession | null | undefined,
  resolvedById: Readonly<Record<string, PendingAction>>,
): PendingAction | null {
  if (session?.task?.status === 'verifying') return null
  const pending = session?.pending_action
  if (!pending) return null
  const resolved = resolvedById[pending.id]
  if (resolved) return resolved.status === 'pending' ? resolved : null
  return pending.status === 'pending' ? pending : null
}

function parseTimestampMs(value: string | null | undefined): number | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed) return null
  const parsed = Date.parse(trimmed)
  return Number.isFinite(parsed) ? parsed : null
}

function parseTimestampFractionalNs(value: string): number {
  const match = /\.(\d+)/.exec(value)
  if (!match) return 0
  return Number(match[1].slice(0, 9).padEnd(9, '0'))
}

function compareIsoTimestamps(
  a: string | null | undefined,
  b: string | null | undefined,
): number {
  const aMs = parseTimestampMs(a)
  const bMs = parseTimestampMs(b)
  if (aMs !== null && bMs !== null) {
    if (aMs !== bMs) return aMs - bMs
    const aFrac = parseTimestampFractionalNs(a ?? '')
    const bFrac = parseTimestampFractionalNs(b ?? '')
    return aFrac - bFrac
  }
  if (aMs !== null) return 1
  if (bMs !== null) return -1
  return 0
}

export function hasActiveSessionAppointment(
  session: AgentSession | null | undefined,
  resolvedById: Readonly<Record<string, PendingAction>>,
): boolean {
  const appointmentId = session?.facts.appointment_id?.trim() ?? ''
  if (!appointmentId) return false

  const byId = new Map<string, PendingAction>()
  for (const action of session?.resolved_actions ?? []) {
    if (action && typeof action.id === 'string' && action.id.trim()) {
      byId.set(action.id, action)
    }
  }
  for (const action of Object.values(resolvedById)) {
    if (action && typeof action.id === 'string' && action.id.trim()) {
      byId.set(action.id, action)
    }
  }

  const matching = [...byId.values()]
    .map((action, index) => ({ action, index }))
    .filter(
      ({ action }) =>
        action.tool === 'manage_viewing' &&
        action.status === 'approved' &&
        isRecord(action.result) &&
        action.result.appointment_id === appointmentId,
    )

  if (!matching.length) return true

  matching.sort((left, right) => {
    const resolvedOrder = compareIsoTimestamps(
      left.action.resolved_at,
      right.action.resolved_at,
    )
    if (resolvedOrder !== 0) return resolvedOrder
    const createdOrder = compareIsoTimestamps(
      left.action.created_at,
      right.action.created_at,
    )
    if (createdOrder !== 0) return createdOrder
    return left.index - right.index
  })

  const latest = matching.at(-1)?.action
  return latest?.result?.operation !== 'cancel'
}

export function canResolvePendingAction(
  action: PendingAction | null | undefined,
  sessionPending: PendingAction | null | undefined,
  state: ApprovalState,
): boolean {
  if (!action || sessionPending?.id !== action.id) return false
  if (state.busyById[action.id]) return false
  const effective = resolveEffectivePendingAction(
    action,
    sessionPending,
    state.resolvedById,
  )
  return effective?.status === 'pending'
}

export function markApprovalBusy(
  state: ApprovalState,
  actionId: string,
  decision: ApprovalDecision,
): ApprovalState {
  const nextErrors: Record<string, string> = { ...state.errorById }
  delete nextErrors[actionId]
  return {
    resolvedById: state.resolvedById,
    busyById: {
      ...state.busyById,
      [actionId]: decision,
    },
    errorById: nextErrors,
  }
}

export function markApprovalResolved(
  state: ApprovalState,
  resolved: PendingAction,
): ApprovalState {
  const nextBusy: Record<string, ApprovalDecision> = { ...state.busyById }
  delete nextBusy[resolved.id]
  const nextErrors: Record<string, string> = { ...state.errorById }
  delete nextErrors[resolved.id]
  return {
    resolvedById: {
      ...state.resolvedById,
      [resolved.id]: resolved,
    },
    busyById: nextBusy,
    errorById: nextErrors,
  }
}

export function markApprovalFailed(
  state: ApprovalState,
  actionId: string,
  message: string,
): ApprovalState {
  const nextBusy: Record<string, ApprovalDecision> = { ...state.busyById }
  delete nextBusy[actionId]
  return {
    resolvedById: state.resolvedById,
    busyById: nextBusy,
    errorById: {
      ...state.errorById,
      [actionId]: message,
    },
  }
}

export function clearApprovalError(
  state: ApprovalState,
  actionId: string,
): ApprovalState {
  if (!(actionId in state.errorById)) return state
  const nextErrors: Record<string, string> = { ...state.errorById }
  delete nextErrors[actionId]
  return {
    resolvedById: state.resolvedById,
    busyById: state.busyById,
    errorById: nextErrors,
  }
}

export function clearResolvedSessionPendingAction(
  session: AgentSession | null,
  resolved: PendingAction,
): AgentSession | null {
  if (!session || session.pending_action?.id !== resolved.id) {
    return session
  }
  return {
    ...session,
    pending_action: null,
  }
}

export interface ApprovalPreviewRow {
  key: string
  label: string
  text?: string
  chips?: string[]
}

export const approvalPreviewLabels: Record<string, string> = {
  操作类型: '操作类型',
  房源: '房源',
  原时段: '原时段',
  新时段: '新时段',
  路程缓冲: '路程缓冲',
  时间影响: '时间影响',
  在租状态: '在租状态',
  title: '房源标题',
  city: '城市',
  district: '行政区',
  layout: '户型',
  area_sqm: '面积',
  monthly_rent_cny: '月租',
  max_monthly_rent_cny: '月租上限',
  min_lease_months: '最短租期',
  lease_months: '计划租期',
  address: '详细地址',
  destination_address: '通勤目的地',
  monthly_management_fee_cny: '物业费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
  source_name: '来源平台',
  source_note: '来源备注',
  provider: '数据源',
  reference: '房源编号',
  url: '房源链接',
  preferences_text: '偏好描述',
  category: '记忆分类',
  content: '记忆内容',
  pinned: '置顶状态',
  risk_notes: '风险提示',
  missing_fields: '待核实字段',
  tags: '标签',
}

const providerNameMap: Record<string, string> = {
  guanyu: '龙湖冠寓',
  fang: '房天下',
  wellcee: 'Wellcee',
  anjuke: '安居客',
  beike: '贝壳找房',
  lianjia: '链家',
}

const missingFieldLabels: Record<string, string> = {
  title: '房源标题',
  city: '城市',
  district: '行政区',
  layout: '户型',
  area_sqm: '面积',
  monthly_rent_cny: '月租',
  min_lease_months: '最短租期',
  address: '详细地址',
  monthly_management_fee_cny: '物业费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
  source_note: '来源备注',
}

function formatPreviewScalar(key: string, value: unknown): string | null {
  if (value === null || value === undefined) return null
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed) return null
    if (
      (key === 'category' || key === '类别') &&
      trimmed in memoryCategoryLabels
    ) {
      return memoryCategoryLabels[trimmed as MemoryCategory]
    }
    if (key === 'provider' && trimmed in providerNameMap) {
      return providerNameMap[trimmed]
    }
    return trimmed
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null
    if (
      key === 'monthly_rent_cny' ||
      key === 'max_monthly_rent_cny' ||
      key === 'monthly_management_fee_cny' ||
      key === '月租' ||
      key === '月租上限'
    ) {
      return `¥${formatAmount(value)}/月`
    }
    if (key.endsWith('_cny')) {
      return `¥${formatAmount(value)}`
    }
    if (key === 'area_sqm') {
      return `${value} ㎡`
    }
    if (
      key === 'lease_months' ||
      key === 'min_lease_months' ||
      key === '租期' ||
      key === '计划租住月数'
    ) {
      return `${value} 个月`
    }
    return String(value)
  }
  if (typeof value === 'boolean') {
    if (key === 'pinned' || key === '置顶') return value ? '置顶' : '普通'
    return value ? '是' : '否'
  }
  if (isRecord(value)) {
    const entries = Object.entries(value)
      .map(([nestedKey, nestedVal]) => {
        const formatted = formatPreviewScalar(nestedKey, nestedVal)
        if (!formatted) return null
        const nestedLabel = approvalPreviewLabels[nestedKey] ?? nestedKey
        return `${nestedLabel}：${formatted}`
      })
      .filter((item): item is string => item !== null)
    return entries.length ? entries.join(' · ') : null
  }
  return null
}

export function formatApprovalPreviewRows(
  preview: Record<string, unknown> | null | undefined,
): ApprovalPreviewRow[] {
  if (!preview) return []
  const rows: ApprovalPreviewRow[] = []
  for (const [key, rawValue] of Object.entries(preview)) {
    if (rawValue === null || rawValue === undefined) continue
    const label = approvalPreviewLabels[key] ?? key
    if (Array.isArray(rawValue)) {
      const chips = rawValue
        .map((item) => {
          if (typeof item === 'string') {
            const trimmed = item.trim()
            if (!trimmed) return null
            return key === 'missing_fields'
              ? (missingFieldLabels[trimmed] ?? trimmed)
              : trimmed
          }
          return formatPreviewScalar(key, item)
        })
        .filter((item): item is string => item !== null)
      if (!chips.length) continue
      rows.push({ key, label, chips })
      continue
    }
    const text = formatPreviewScalar(key, rawValue)
    if (!text) continue
    rows.push({ key, label, text })
  }
  return rows
}

export interface ApprovalSlotComparison {
  originalLabel: string
  originalText: string
  nextLabel: string
  nextText: string
}

export interface ApprovalPreviewView {
  rows: ApprovalPreviewRow[]
  slotComparison: ApprovalSlotComparison | null
  impactRow: ApprovalPreviewRow | null
  availabilityWarning: string | null
}

const AVAILABILITY_WARNING_PATTERN = /快照|未命中|核实|下架/

const WIDE_PREVIEW_KEYS: ReadonlySet<string> = new Set([
  '时间影响',
  '在租状态',
  '房源列表',
  '风险提示',
  '偏好档案',
  '内容',
  '地址',
  '来源备注',
  'preferences_text',
  'content',
  'risk_notes',
  'address',
  'source_note',
])

export function isWideApprovalPreviewRow(row: ApprovalPreviewRow): boolean {
  return Boolean(row.chips?.length) || WIDE_PREVIEW_KEYS.has(row.key)
}

export function buildApprovalPreviewView(
  preview: Record<string, unknown> | null | undefined,
): ApprovalPreviewView {
  const formatted = formatApprovalPreviewRows(preview)
  if (!formatted.length) {
    return {
      rows: [],
      slotComparison: null,
      impactRow: null,
      availabilityWarning: null,
    }
  }

  const originalSlotRow = formatted.find(
    (row) => row.key === '原时段' && Boolean(row.text),
  )
  const nextSlotRow = formatted.find(
    (row) => row.key === '新时段' && Boolean(row.text),
  )
  const slotComparison: ApprovalSlotComparison | null =
    originalSlotRow?.text && nextSlotRow?.text
      ? {
          originalLabel: originalSlotRow.label,
          originalText: originalSlotRow.text,
          nextLabel: nextSlotRow.label,
          nextText: nextSlotRow.text,
        }
      : null

  let impactRow: ApprovalPreviewRow | null = null
  let availabilityWarning: string | null = null
  const rows: ApprovalPreviewRow[] = []

  for (const row of formatted) {
    if (slotComparison && (row.key === '原时段' || row.key === '新时段')) {
      continue
    }
    if (row.key === '时间影响' && row.text) {
      impactRow = row
      continue
    }
    if (
      row.key === '在租状态' &&
      row.text &&
      AVAILABILITY_WARNING_PATTERN.test(row.text)
    ) {
      availabilityWarning = row.text
      continue
    }
    rows.push(row)
  }

  return {
    rows,
    slotComparison,
    impactRow,
    availabilityWarning,
  }
}

export function formatApprovalError(
  cause: unknown,
  decision: ApprovalDecision,
): string {
  if (cause instanceof ApiError) {
    if (cause.code === 'action_selection_conflict') {
      return '这张卡已处理，本次选择未生效。请核对审批记录中的实际勾选范围。'
    }
    const trimmed = cause.message.trim()
    if (trimmed) return trimmed
    if (cause.code === 'action_expired') {
      return '该待审批操作已失效，已为你刷新最新进度。'
    }
    if (cause.status === 409) {
      return '操作与当前状态冲突，请核对最新看房日程或房源状态后重试。'
    }
  }
  return decision === 'approve'
    ? '批准执行失败，请稍后重试。'
    : '拒绝操作失败，请稍后重试。'
}

export async function runPendingApproval(
  options: RunPendingApprovalOptions,
): Promise<PendingAction | null> {
  const {
    action,
    decision,
    workspaceId,
    sessionId,
    getApprovalState,
    setApprovalState,
    getSession,
    setSession,
    api,
    isCurrent,
  } = options

  if (!workspaceId || !sessionId) return null
  const initialState = getApprovalState()
  const initialSession = getSession()
  if (
    !canResolvePendingAction(
      action,
      initialSession?.pending_action,
      initialState,
    )
  ) {
    return null
  }

  setApprovalState(markApprovalBusy(initialState, action.id, decision))

  try {
    const updated =
      decision === 'approve'
        ? await api.approvePendingAction(
            workspaceId,
            sessionId,
            action.id,
            options.selectedIds,
          )
        : await api.rejectPendingAction(workspaceId, sessionId, action.id)

    if (isCurrent && !isCurrent()) {
      return null
    }
    setApprovalState(markApprovalResolved(getApprovalState(), updated))
    const nextSession = clearResolvedSessionPendingAction(getSession(), updated)
    setSession(nextSession)
    return updated
  } catch (cause) {
    if (isCurrent && !isCurrent()) {
      return null
    }
    setApprovalState(
      markApprovalFailed(
        getApprovalState(),
        action.id,
        formatApprovalError(cause, decision),
      ),
    )
    options.onError?.(cause)
    return null
  }
}
