import type {
  MessageView,
  SearchAppliedCriteria,
  SearchCheapestSummary,
  SearchCommuteView,
  SearchDisplayScope,
  SearchDistrictMeta,
  SearchExclusionReason,
  SearchKnownCostsView,
  SearchListingItem,
  SearchPartialFailure,
  SearchResultView,
  SearchSourceStatus,
  SearchStatsScope,
  SearchStatsView,
  ToolCallBlock,
  ToolProgressEntry,
  ToolProgressStatus,
  ToolResultBlock,
  ToolStatusCardView,
} from './types'

export const FORBIDDEN_INTERNAL_KEYS: ReadonlySet<string> = new Set([
  'structured',
  'structured_json',
  'platform_snapshots',
  'meta_json',
  'request_hash',
  'boot_id',
  'active_task_slot',
  'workspace_state_hash',
  'signature',
  'data_base64',
  'sha256',
  'setup_command',
])

const VALID_PROGRESS_STATUSES: ReadonlySet<string> =
  new Set<ToolProgressStatus>([
    'started',
    'progress',
    'completed',
    'failed',
    'skipped',
    'blocked',
  ])

const VALID_STATS_SCOPES: ReadonlySet<string> = new Set<SearchStatsScope>([
  'full_source',
  'partial_source',
  'query_page',
  'partial_query_page',
])

const VALID_DISPLAY_SCOPES: ReadonlySet<string> = new Set<SearchDisplayScope>([
  'all',
  'page',
  'query_page',
  'query_page_slice',
])

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function asString(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value : null
}

function asRawString(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function asNonNegativeInt(value: unknown): number | null {
  const num = asFiniteNumber(value)
  if (num === null || num < 0) return null
  return Math.floor(num)
}

function asStatsScope(value: unknown): SearchStatsScope | null {
  return typeof value === 'string' && VALID_STATS_SCOPES.has(value)
    ? (value as SearchStatsScope)
    : null
}

function asDisplayScope(value: unknown): SearchDisplayScope | null {
  return typeof value === 'string' && VALID_DISPLAY_SCOPES.has(value)
    ? (value as SearchDisplayScope)
    : null
}

export function isQueryPageStatsScope(scope: SearchStatsScope): boolean {
  return scope === 'query_page' || scope === 'partial_query_page'
}

function asStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is string => typeof item === 'string')
}

export function makeToolProgressKey(
  taskId: string,
  batchMessageId: number,
  callIndex: number,
  toolCallId: string,
): string {
  return `${taskId}:${batchMessageId}:${callIndex}:${toolCallId}`
}

export function normalizeToolProgressStatus(
  value: unknown,
): ToolProgressStatus {
  if (typeof value === 'string' && VALID_PROGRESS_STATUSES.has(value)) {
    return value as ToolProgressStatus
  }
  return 'progress'
}

export function getToolProgressStatusRank(status: ToolProgressStatus): number {
  switch (status) {
    case 'started':
      return 1
    case 'progress':
      return 2
    case 'completed':
    case 'failed':
    case 'skipped':
    case 'blocked':
      return 3
  }
}

export function sanitizePublicValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => sanitizePublicValue(item))
  }
  if (!isPlainRecord(value)) {
    return value
  }
  const clean: Record<string, unknown> = {}
  for (const [key, item] of Object.entries(value)) {
    if (FORBIDDEN_INTERNAL_KEYS.has(key)) continue
    clean[key] = sanitizePublicValue(item)
  }
  return clean
}

export function formatSafeJson(value: unknown): string {
  try {
    return JSON.stringify(sanitizePublicValue(value), null, 2)
  } catch {
    return String(value)
  }
}

export function sanitizeExternalUrl(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed) return null
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href
    }
    return null
  } catch {
    return null
  }
}

export function parseSourceStatus(raw: unknown): SearchSourceStatus | null {
  if (!isPlainRecord(raw)) return null
  const provider = asString(raw.provider)
  if (!provider) return null
  return {
    provider,
    label: asString(raw.label) ?? provider,
    status: asString(raw.status) ?? 'unknown',
    count: asFiniteNumber(raw.count) ?? 0,
    cache_status: asString(raw.cache_status) ?? 'none',
    message: asString(raw.message),
    stale: Boolean(raw.stale),
    revalidating: Boolean(raw.revalidating),
    updated_at: asString(raw.updated_at),
  }
}

export function mergeSourceStatuses(
  existing: readonly SearchSourceStatus[],
  incoming: SearchSourceStatus,
): SearchSourceStatus[] {
  const idx = existing.findIndex((item) => item.provider === incoming.provider)
  if (idx < 0) return [...existing, incoming]
  const next = [...existing]
  next[idx] = incoming
  return next
}

export function buildOrderedToolProgress(
  entries: Record<string, ToolProgressEntry>,
): ToolProgressEntry[] {
  const items = Object.values(entries)
  if (items.length <= 1) return items
  const batchFirstSeq = new Map<string, number>()
  for (const item of items) {
    const batchKey = `${item.taskId}:${item.batchMessageId}`
    const prev = batchFirstSeq.get(batchKey)
    if (prev === undefined || item.firstSeq < prev) {
      batchFirstSeq.set(batchKey, item.firstSeq)
    }
  }
  return [...items].sort((a, b) => {
    if (a.taskId !== b.taskId || a.batchMessageId !== b.batchMessageId) {
      const seqA = batchFirstSeq.get(`${a.taskId}:${a.batchMessageId}`) ?? 0
      const seqB = batchFirstSeq.get(`${b.taskId}:${b.batchMessageId}`) ?? 0
      if (seqA !== seqB) return seqA - seqB
      if (a.batchMessageId !== b.batchMessageId) {
        return a.batchMessageId - b.batchMessageId
      }
      return a.taskId.localeCompare(b.taskId)
    }
    const aDone = a.completionOrder !== null
    const bDone = b.completionOrder !== null
    if (aDone !== bDone) return aDone ? -1 : 1
    if (a.completionOrder !== null && b.completionOrder !== null) {
      if (a.completionOrder !== b.completionOrder) {
        return a.completionOrder - b.completionOrder
      }
    }
    if (a.callIndex !== b.callIndex) return a.callIndex - b.callIndex
    return a.firstSeq - b.firstSeq
  })
}

export interface ToolResultIdentity {
  taskId: string | null
  toolCallId: string
  callIndex: number | null
  completionOrder: number | null
  toolName: string
  durationMs: number | null
  isError: boolean
}

export function extractToolResultIdentity(
  message: MessageView,
): ToolResultIdentity {
  const details = isPlainRecord(message.details) ? message.details : null
  const firstBlock = message.content.find(
    (b): b is ToolResultBlock => b.type === 'tool_result',
  )
  return {
    taskId: message.task_id,
    toolCallId:
      asRawString(details?.tool_call_id) ?? firstBlock?.tool_call_id ?? '',
    callIndex: asFiniteNumber(details?.call_index),
    completionOrder: asFiniteNumber(details?.completion_order),
    toolName: asRawString(details?.tool_name) ?? firstBlock?.name ?? '',
    durationMs: asFiniteNumber(details?.duration_ms),
    isError: Boolean(details?.is_error ?? firstBlock?.is_error ?? false),
  }
}

export function resolveBatchMessageIdForToolResult(
  messages: readonly MessageView[],
  resultMessage: MessageView,
): number | null {
  const identity = extractToolResultIdentity(resultMessage)
  if (!identity.taskId || !identity.toolCallId) return null
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const candidate = messages[i]
    if (candidate.id >= resultMessage.id) continue
    if (
      candidate.role !== 'assistant' ||
      candidate.task_id !== identity.taskId
    ) {
      continue
    }
    const toolCalls = candidate.content.filter(
      (b): b is ToolCallBlock => b.type === 'tool_call',
    )
    if (toolCalls.length === 0) continue
    if (
      identity.callIndex !== null &&
      toolCalls[identity.callIndex]?.id === identity.toolCallId
    ) {
      return candidate.id
    }
    if (toolCalls.some((call) => call.id === identity.toolCallId)) {
      return candidate.id
    }
  }
  return null
}

export function hasCommittedToolResult(
  messages: readonly MessageView[],
  entry: Pick<
    ToolProgressEntry,
    'taskId' | 'batchMessageId' | 'callIndex' | 'toolCallId'
  >,
): boolean {
  for (const msg of messages) {
    if (msg.role !== 'tool_result' || msg.task_id !== entry.taskId) continue
    const identity = extractToolResultIdentity(msg)
    if (identity.toolCallId !== entry.toolCallId) continue
    if (identity.callIndex !== null && identity.callIndex !== entry.callIndex) {
      continue
    }
    const resolvedBatchId = resolveBatchMessageIdForToolResult(messages, msg)
    if (resolvedBatchId !== null) {
      if (resolvedBatchId === entry.batchMessageId) return true
      continue
    }
    return true
  }
  return false
}

function parseNumberRecord(raw: unknown): Record<string, number> {
  if (!isPlainRecord(raw)) return {}
  const result: Record<string, number> = {}
  for (const [k, v] of Object.entries(raw)) {
    const num = asFiniteNumber(v)
    if (num !== null) result[k] = num
  }
  return result
}

function parseCheapestSummary(
  raw: unknown,
  fallbackStatsScope: SearchStatsScope,
): SearchCheapestSummary | null {
  if (!isPlainRecord(raw)) return null
  const id = asString(raw.id)
  const rent = asFiniteNumber(raw.monthly_rent_cny)
  if (!id || rent === null) return null
  return {
    id,
    title: asString(raw.title) ?? id,
    monthly_rent_cny: rent,
    district: asString(raw.district),
    snapshot_date: asString(raw.snapshot_date) ?? '',
    source_kind: asString(raw.source_kind) ?? 'unknown',
    stats_scope: asStatsScope(raw.stats_scope) ?? fallbackStatsScope,
    missing_fields: asStringArray(raw.missing_fields),
  }
}

export function parsePartialFailures(raw: unknown): SearchPartialFailure[] {
  if (!Array.isArray(raw)) return []
  const items: SearchPartialFailure[] = []
  for (const entry of raw) {
    if (!isPlainRecord(entry)) continue
    const code = asString(entry.code)
    const reason = asString(entry.reason)
    if (!code && !reason) continue
    // Only retain safe fields; ignore raw diagnostic message, setup_command, and host fields.
    items.push({
      code: code ?? 'source_unavailable',
      reason: reason ?? '部分平台来源查询失败或未完成，请稍后重试。',
    })
  }
  return items
}

function parseKnownCosts(raw: unknown): SearchKnownCostsView | null {
  if (!isPlainRecord(raw)) return null
  const monthly = asFiniteNumber(raw.monthly_known_total_cny)
  const firstMonth = asFiniteNumber(raw.first_month_known_outlay_cny)
  if (monthly === null || firstMonth === null) return null
  return {
    monthly_known_total_cny: monthly,
    first_month_known_outlay_cny: firstMonth,
    unknown_fields: asStringArray(raw.unknown_fields),
  }
}

function parseCommute(raw: unknown): SearchCommuteView | null {
  if (!isPlainRecord(raw)) return null
  const status = asString(raw.status)
  if (!status) return null
  return {
    status,
    duration_seconds: asFiniteNumber(raw.duration_seconds),
    distance_meters: asFiniteNumber(raw.distance_meters),
    coord_precision: asString(raw.coord_precision),
    reason: asString(raw.reason),
  }
}

function parseExclusionReasons(raw: unknown): SearchExclusionReason[] {
  if (!Array.isArray(raw)) return []
  const items: SearchExclusionReason[] = []
  for (const entry of raw) {
    if (!isPlainRecord(entry)) continue
    const code = asString(entry.code) ?? 'excluded'
    items.push({
      code,
      label: asString(entry.label) ?? formatExclusionCodeLabel(code),
      detail: asString(entry.detail) ?? '',
    })
  }
  return items
}

function parseListingItem(raw: unknown): SearchListingItem | null {
  if (!isPlainRecord(raw)) return null
  const id = asString(raw.id)
  if (!id) return null
  let rentRange: [number, number] | null = null
  if (
    Array.isArray(raw.rent_range) &&
    raw.rent_range.length === 2 &&
    asFiniteNumber(raw.rent_range[0]) !== null &&
    asFiniteNumber(raw.rent_range[1]) !== null
  ) {
    rentRange = [raw.rent_range[0] as number, raw.rent_range[1] as number]
  }
  return {
    id,
    snapshot_id: asString(raw.snapshot_id),
    title: asString(raw.title) ?? id,
    city: asString(raw.city),
    district: asString(raw.district),
    layout: asString(raw.layout),
    area_sqm: asFiniteNumber(raw.area_sqm),
    monthly_rent_cny: asFiniteNumber(raw.monthly_rent_cny),
    min_lease_months: asFiniteNumber(raw.min_lease_months),
    source_kind: asString(raw.source_kind),
    source_name: asString(raw.source_name),
    snapshot_date: asString(raw.snapshot_date),
    availability_status: asString(raw.availability_status),
    verification_status: asString(raw.verification_status),
    needs_verification: Boolean(raw.needs_verification),
    verification_note: asString(raw.verification_note),
    rent_quote_conflict: Boolean(raw.rent_quote_conflict),
    confirmed_fields: asStringArray(raw.confirmed_fields),
    known_costs: parseKnownCosts(raw.known_costs),
    location_status: asString(raw.location_status),
    commute: parseCommute(raw.commute),
    dealbreaker_conflicts: asStringArray(raw.dealbreaker_conflicts),
    source_note: asString(raw.source_note),
    provider: asString(raw.provider),
    reference: asString(raw.reference),
    queried_at: asString(raw.queried_at),
    rent_range: rentRange,
    snapshot_fallback: Boolean(raw.snapshot_fallback),
    match_tier: asString(raw.match_tier),
    floor: asString(raw.floor),
    tags: asStringArray(raw.tags),
    // Explicitly ignore photo_url to avoid auto-fetching external images in session stream.
    url: sanitizeExternalUrl(raw.url),
    missing_fields: asStringArray(raw.missing_fields),
    exclusion_reasons: parseExclusionReasons(raw.exclusion_reasons),
  }
}

function parseListingArray(raw: unknown): SearchListingItem[] {
  if (!Array.isArray(raw)) return []
  return raw
    .map((item) => parseListingItem(item))
    .filter((item): item is SearchListingItem => item !== null)
}

function parseAppliedCriteria(raw: unknown): SearchAppliedCriteria {
  const rec = isPlainRecord(raw) ? raw : {}
  const lt = isPlainRecord(rec.long_term) ? rec.long_term : {}
  const eff = isPlainRecord(rec.effective) ? rec.effective : {}
  const ov = isPlainRecord(rec.temporary_overrides)
    ? rec.temporary_overrides
    : {}
  const overrides: SearchAppliedCriteria['temporary_overrides'] = {}
  const ovCity = asString(ov.city)
  if (ovCity) overrides.city = ovCity
  const ovRent = asFiniteNumber(ov.max_monthly_rent_cny)
  if (ovRent !== null) overrides.max_monthly_rent_cny = ovRent
  const ovLease = asFiniteNumber(ov.lease_months)
  if (ovLease !== null) overrides.lease_months = ovLease
  const ovDistrict = asString(ov.district)
  if (ovDistrict) overrides.district = ovDistrict
  const ovDistrictRents = parseNumberRecord(ov.district_max_rent_overrides)
  if (Object.keys(ovDistrictRents).length > 0) {
    overrides.district_max_rent_overrides = ovDistrictRents
  }
  const ovExcludes = asStringArray(ov.exclude_ids)
  if (ovExcludes.length > 0) overrides.exclude_ids = ovExcludes
  if ('destination_address' in ov) {
    overrides.destination_address = asString(ov.destination_address)
  }
  return {
    long_term: {
      city: asString(lt.city),
      max_monthly_rent_cny: asFiniteNumber(lt.max_monthly_rent_cny),
      lease_months: asFiniteNumber(lt.lease_months),
      destination_address: asString(lt.destination_address),
    },
    effective: {
      city: asString(eff.city),
      max_monthly_rent_cny: asFiniteNumber(eff.max_monthly_rent_cny),
      lease_months: asFiniteNumber(eff.lease_months),
      district: asString(eff.district),
      district_max_rent_overrides: parseNumberRecord(
        eff.district_max_rent_overrides,
      ),
      exclude_ids: asStringArray(eff.exclude_ids),
      keyword: asString(eff.keyword),
      destination_address: asString(eff.destination_address),
      page: asFiniteNumber(eff.page),
      page_size: asFiniteNumber(eff.page_size),
      sort_by: asString(eff.sort_by),
    },
    temporary_overrides: overrides,
  }
}

function parseDistrictMeta(raw: unknown): SearchDistrictMeta | null {
  if (!isPlainRecord(raw)) return null
  const mode = asString(raw.mode)
  if (!mode) return null
  return {
    mode,
    destination_address: asString(raw.destination_address),
    company_district: asString(raw.company_district),
    adjacent_districts: asStringArray(raw.adjacent_districts),
    used_city_fallback: Boolean(raw.used_city_fallback),
    sort_basis: asString(raw.sort_basis),
    available_districts: asStringArray(raw.available_districts),
    effective_districts: asStringArray(raw.effective_districts),
  }
}

function parseStats(
  raw: unknown,
  context: {
    scope: 'workspace' | 'platform'
    partial: boolean
    returnedMatchesCount: number
    returnedPendingCount: number
  },
): SearchStatsView | null {
  if (!isPlainRecord(raw)) return null
  const scanned = asFiniteNumber(raw.total_candidates_scanned)
  const matched = asFiniteNumber(raw.matched_count)
  const pending = asFiniteNumber(raw.pending_count)
  const excluded = asFiniteNumber(raw.excluded_count)
  if (
    scanned === null ||
    matched === null ||
    pending === null ||
    excluded === null
  ) {
    return null
  }
  const page = asFiniteNumber(raw.page) ?? 1
  const pageSize = asFiniteNumber(raw.page_size) ?? 20
  const hasMore = Boolean(raw.has_more)
  const matchedReturnedCount =
    asNonNegativeInt(raw.matched_returned_count) ?? context.returnedMatchesCount
  const pendingReturnedCount =
    asNonNegativeInt(raw.pending_returned_count) ?? context.returnedPendingCount

  const explicitStatsScope = asStatsScope(raw.stats_scope)
  const statsScope: SearchStatsScope =
    explicitStatsScope ??
    (context.scope === 'platform'
      ? context.partial
        ? 'partial_query_page'
        : 'query_page'
      : context.partial
        ? 'partial_source'
        : 'full_source')

  const explicitDisplayScope = asDisplayScope(raw.display_scope)
  let displayScope: SearchDisplayScope
  if (explicitDisplayScope) {
    displayScope = explicitDisplayScope
  } else if (isQueryPageStatsScope(statsScope)) {
    const sliced =
      hasMore ||
      matchedReturnedCount < matched ||
      pendingReturnedCount < pending
    displayScope = sliced ? 'query_page_slice' : 'query_page'
  } else {
    const sliced =
      hasMore ||
      Boolean(raw.is_partial_page) ||
      page > 1 ||
      matchedReturnedCount < matched ||
      pendingReturnedCount < pending
    displayScope = sliced ? 'page' : 'all'
  }

  const isPartialPage =
    typeof raw.is_partial_page === 'boolean'
      ? raw.is_partial_page ||
        isQueryPageStatsScope(statsScope) ||
        context.partial
      : context.partial ||
        isQueryPageStatsScope(statsScope) ||
        displayScope === 'page' ||
        displayScope === 'query_page_slice'
  const scopeCoverage: 'full' | 'page' =
    isPartialPage || raw.scope_coverage === 'page' ? 'page' : 'full'

  return {
    total_candidates_scanned: scanned,
    matched_count: matched,
    pending_count: pending,
    excluded_count: excluded,
    cheapest_qualified: parseCheapestSummary(
      raw.cheapest_qualified,
      statsScope,
    ),
    cheapest_pending: parseCheapestSummary(raw.cheapest_pending, statsScope),
    scope_coverage: scopeCoverage,
    is_partial_page: isPartialPage,
    page,
    page_size: pageSize,
    has_more: hasMore,
    stats_scope: statsScope,
    display_scope: displayScope,
    matched_returned_count: matchedReturnedCount,
    pending_returned_count: pendingReturnedCount,
  }
}

export function parseSearchResultDetails(
  details: Record<string, unknown> | null,
): SearchResultView | null {
  if (!details) return null
  if (details.scope !== 'workspace' && details.scope !== 'platform') return null
  const partial = Boolean(details.partial)
  const matches = parseListingArray(details.matches)
  const pendingConfirmation = parseListingArray(details.pending_confirmation)
  const stats = parseStats(details.stats, {
    scope: details.scope,
    partial,
    returnedMatchesCount: matches.length,
    returnedPendingCount: pendingConfirmation.length,
  })
  if (!stats) return null
  const sourceStatuses = Array.isArray(details.source_statuses)
    ? details.source_statuses
        .map((item) => parseSourceStatus(item))
        .filter((item): item is SearchSourceStatus => item !== null)
    : []
  return {
    scope: details.scope,
    source_label:
      asString(details.source_label) ?? formatScopeLabel(details.scope),
    summary: asString(details.summary),
    applied_criteria: parseAppliedCriteria(details.applied_criteria),
    empty_reason: asString(details.empty_reason),
    partial,
    cache_status: asString(details.cache_status),
    source_statuses: sourceStatuses,
    partial_failures: parsePartialFailures(details.partial_failures),
    district_search: parseDistrictMeta(details.district_search),
    stats,
    matches,
    pendingConfirmation,
    excluded: parseListingArray(details.excluded),
    warnings: asStringArray(details.warnings),
  }
}

export function parseToolErrorDetails(
  details: Record<string, unknown> | null,
  fallbackName = '',
  fallbackContent = '',
): ToolStatusCardView | null {
  if (!details) return null
  const status = asString(details.status)
  const isError = Boolean(details.is_error)
  if (
    !isError &&
    status !== 'failed' &&
    status !== 'interrupted' &&
    status !== 'approval_required' &&
    status !== 'skipped'
  ) {
    return null
  }
  const sourceStatuses = Array.isArray(details.source_statuses)
    ? details.source_statuses
        .map((item) => parseSourceStatus(item))
        .filter((item): item is SearchSourceStatus => item !== null)
    : []
  const errorCode = asString(details.error_code)
  const rawMessage = asString(details.message) ?? asString(details.summary)
  const cleanContent = asString(fallbackContent)
  const skippedContent =
    cleanContent && cleanContent !== '{}' && !cleanContent.startsWith('{')
      ? cleanContent
      : null
  const fallbackMessage =
    status === 'approval_required'
      ? '该写入操作需要租客批准后才能执行，本阶段未执行写入。'
      : status === 'interrupted'
        ? '服务重启导致该调用中断，未确认是否完成；系统不会自动重放，请核对工作区当前记录。'
        : status === 'skipped'
          ? (skippedContent ??
            '原计划后续工具调用已跳过（未执行），将重新规划。')
          : fallbackName
            ? `工具 ${fallbackName} 执行失败。`
            : '工具执行失败。'
  return {
    status: status ?? 'failed',
    errorCode,
    message: rawMessage ?? fallbackMessage,
    summary: asString(details.summary),
    scope:
      details.scope === 'workspace' || details.scope === 'platform'
        ? details.scope
        : null,
    missingFields: asStringArray(details.missing_fields),
    sourceStatuses,
    executed: typeof details.executed === 'boolean' ? details.executed : null,
  }
}

export function formatScopeLabel(scope: string | null | undefined): string {
  if (scope === 'workspace') return '工作区候选房源'
  if (scope === 'platform') return '外部平台房源'
  return '工具调用'
}

export function formatStatsScopeLabel(scope: SearchStatsScope): string {
  switch (scope) {
    case 'full_source':
      return '统计口径：已扫描全量'
    case 'partial_source':
      return '统计口径：局部来源结果'
    case 'query_page':
      return '统计口径：仅当前查询页'
    case 'partial_query_page':
      return '统计口径：当前查询页（部分来源）'
  }
}

export function formatDisplayScopeLabel(scope: SearchDisplayScope): string {
  switch (scope) {
    case 'all':
      return '展示范围：全部匹配'
    case 'page':
      return '展示范围：分页子集'
    case 'query_page':
      return '展示范围：当前查询页'
    case 'query_page_slice':
      return '展示范围：本页展示截取'
  }
}

export function formatCheapestScopeSuffix(scope: SearchStatsScope): string {
  switch (scope) {
    case 'full_source':
      return '已扫描全量'
    case 'partial_source':
      return '局部来源'
    case 'query_page':
      return '仅当前查询页'
    case 'partial_query_page':
      return '当前查询页/部分来源'
  }
}

export function formatSearchStatsNote(stats: SearchStatsView): string {
  const sliceDetail = `合格展示 ${stats.matched_returned_count}/${stats.matched_count}，待补全展示 ${stats.pending_returned_count}/${stats.pending_count}`
  if (stats.stats_scope === 'query_page') {
    const base = `统计范围仅覆盖当前查询页（第 ${stats.page} 页，已返回 ${stats.total_candidates_scanned} 套），无全站抓全证据；数量与最低月租不代表平台全量最低价。`
    return stats.display_scope === 'query_page_slice' || stats.has_more
      ? `${base} 当前展示为本页已返回记录的本地截取（${sliceDetail}），不代表存在下一外部页。`
      : base
  }
  if (stats.stats_scope === 'partial_query_page') {
    const base = `统计范围仅覆盖当前查询页（第 ${stats.page} 页，本次返回 ${stats.total_candidates_scanned} 套）且部分来源失败或未完成，无全站抓全证据；数量与最低月租仅基于本次成功返回记录，不代表平台全量最低价。`
    return stats.display_scope === 'query_page_slice' || stats.has_more
      ? `${base} 当前展示为本页已返回记录的本地截取（${sliceDetail}），不代表存在下一外部页。`
      : base
  }
  if (stats.stats_scope === 'partial_source') {
    const base = `统计范围仅覆盖本次已返回的局部来源记录（共 ${stats.total_candidates_scanned} 套），最低月租不代表全量最低价。`
    return stats.display_scope === 'page'
      ? `${base} 当前展示为分页子集（${sliceDetail}）。`
      : base
  }
  if (stats.display_scope === 'page') {
    return `当前展示为分页子集（${sliceDetail}），数量与最低月租仍基于本次已扫描的全部候选（共 ${stats.total_candidates_scanned} 套）。`
  }
  return ''
}

export function formatEmptyReason(reason: string | null | undefined): string {
  switch (reason) {
    case 'no_source_records':
      return '来源暂无可筛选房源记录'
    case 'no_city_matches':
      return '无匹配城市的房源'
    case 'no_district_matches':
      return '无匹配行政区的房源'
    case 'all_excluded':
      return '候选均已被本次条件排除'
    case 'all_off_market':
      return '匹配房源均已下架'
    case 'quote_conflict':
      return '报价与确认值冲突，请先核对'
    case 'field_conflict':
      return '来源字段与确认值冲突，请先核对'
    case 'over_budget':
      return '全部超出当前预算上限'
    case 'lease_unconfirmed':
      return '仅存在缺少最短租期的待补全候选'
    case 'district_unconfirmed':
      return '仅存在缺少行政区的待补全候选'
    case 'lease_too_short':
      return '最短租期均高于计划租期'
    default:
      return reason ? `未找到合格房源（${reason}）` : '未找到合格房源'
  }
}

export function formatCacheStatusLabel(
  status: string | null | undefined,
): string {
  switch (status) {
    case 'live':
      return '实时查询'
    case 'fresh':
    case 'hit':
    case 'cache':
    case 'cached':
      return '缓存命中'
    case 'stale':
      return '缓存待刷新'
    case 'none':
    case '':
    case null:
    case undefined:
      return ''
    default:
      return status
  }
}

export function formatSourceStateLabel(
  status: string | null | undefined,
): string {
  switch (status) {
    case 'ok':
      return '正常'
    case 'auth_required':
      return '需登录授权'
    case 'verification_required':
      return '需平台验证'
    case 'unsupported_city':
      return '暂不支持该城市'
    case 'unavailable':
      return '不可用'
    default:
      return status || '未知状态'
  }
}

export function formatAvailabilityLabel(
  status: string | null | undefined,
): string {
  switch (status) {
    case 'available':
      return '可约'
    case 'off_market':
      return '已下架'
    default:
      return '在租状态未知'
  }
}

export function formatVerificationLabel(
  status: string | null | undefined,
): string {
  switch (status) {
    case 'demo_snapshot_unverified':
      return '演示快照待核实'
    case 'snapshot_fallback_unverified':
      return '快照回退待核实'
    case 'quote_conflict':
      return '报价冲突'
    case 'off_market':
      return '已下架'
    case 'platform_snapshot':
      return '平台快照'
    case 'workspace_record':
      return '工作区记录'
    default:
      return status || '待核实'
  }
}

export function formatSourceKindLabel(kind: string | null | undefined): string {
  switch (kind) {
    case 'demo':
      return '演示房源'
    case 'external':
      return '平台房源'
    case 'manual':
      return '手动录入'
    case 'extracted':
      return '对话提取'
    default:
      return kind || '未知来源'
  }
}

export function formatFieldLabel(field: string): string {
  switch (field) {
    case 'city':
      return '城市'
    case 'max_monthly_rent_cny':
      return '月租预算上限'
    case 'lease_months':
      return '计划租期'
    case 'monthly_rent_cny':
      return '月租'
    case 'min_lease_months':
      return '最短租期'
    case 'district':
      return '行政区'
    case 'address':
      return '地址'
    case 'monthly_management_fee_cny':
      return '物业费'
    case 'agency_fee_cny':
      return '中介费'
    case 'deposit_cny':
      return '押金'
    case 'destination_address':
      return '通勤目的地'
    default:
      return field
  }
}

export function formatExclusionCodeLabel(code: string): string {
  switch (code) {
    case 'excluded_by_request':
      return '仅本次排除'
    case 'city_mismatch':
      return '城市不匹配'
    case 'district_mismatch':
      return '行政区不匹配'
    case 'off_market':
      return '已下架'
    case 'quote_conflict':
      return '报价冲突'
    case 'lease_conflict':
      return '租期冲突'
    case 'over_budget':
      return '超出预算'
    case 'lease_too_short':
      return '最短租期不符'
    default:
      return code
  }
}

export function formatLocationStatusLabel(
  status: string | null | undefined,
): string {
  switch (status) {
    case 'has_address':
      return '含详细地址'
    case 'district_only':
      return '仅行政区位，缺详细地址'
    case 'missing_address_and_district':
      return '缺少地址与有效区位'
    default:
      return '地址状态未知'
  }
}

function formatCoordPrecisionLabel(precision: string | null): string {
  switch (precision) {
    case 'exact':
      return '精确'
    case 'street':
      return '路段估算'
    case 'district':
      return '区级估算'
    case 'poi':
      return '地标估算'
    default:
      return precision ?? ''
  }
}

export function formatCommuteSummary(
  commute: SearchCommuteView | null,
): string {
  if (!commute) return '未测算'
  if (commute.status === 'not_requested') return '未测算'
  if (commute.status === 'missing_origin') {
    return commute.reason || '缺少起点地址，未估算通勤耗时'
  }
  const parts: string[] = []
  if (commute.duration_seconds !== null && commute.duration_seconds >= 0) {
    const minutes =
      commute.duration_seconds > 0 && commute.duration_seconds < 60
        ? '<1'
        : String(Math.round(commute.duration_seconds / 60))
    parts.push(`约 ${minutes} 分钟`)
  }
  if (commute.distance_meters !== null && commute.distance_meters >= 0) {
    parts.push(
      commute.distance_meters >= 1000
        ? `${(commute.distance_meters / 1000).toFixed(1)} km`
        : `${Math.round(commute.distance_meters)} m`,
    )
  }
  if (parts.length > 0) {
    const precision = formatCoordPrecisionLabel(commute.coord_precision)
    return precision
      ? `${parts.join(' · ')}（${precision}）`
      : parts.join(' · ')
  }
  return commute.reason || '通勤暂不可得'
}

export function formatCurrency(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) {
    return '未知'
  }
  return `¥${amount.toLocaleString('en-US')}`
}

export function formatDistrictSearchMode(
  mode: string | null | undefined,
): string {
  switch (mode) {
    case 'district_priority':
      return '按目的地行政区优先'
    case 'keyword_direct':
      return '关键词直查'
    case 'district_confirmation_required':
      return '待确认目标行政区'
    case 'citywide_override':
      return '全城覆盖查询'
    case 'cross_district_keyword':
      return '跨行政区关键词查询'
    case 'standard':
      return '常规查询'
    default:
      return mode || ''
  }
}

export function formatExclusionSummary(
  items: readonly SearchListingItem[],
): string {
  const counts = new Map<string, number>()
  for (const item of items) {
    const label =
      item.exclusion_reasons[0]?.label ??
      formatExclusionCodeLabel(item.exclusion_reasons[0]?.code ?? 'excluded')
    counts.set(label, (counts.get(label) ?? 0) + 1)
  }
  return [...counts.entries()]
    .map(([label, count]) => `${label} ${count}`)
    .join(' · ')
}

export function formatToolProgressStatusLabel(
  status: ToolProgressStatus,
): string {
  switch (status) {
    case 'started':
      return '已启动'
    case 'progress':
      return '执行中'
    case 'completed':
      return '已完成'
    case 'failed':
      return '失败'
    case 'skipped':
      return '已跳过'
    case 'blocked':
      return '需要批准'
  }
}

export function formatToolStatusCardLabel(status: string): string {
  switch (status) {
    case 'approval_required':
      return '需要批准（未执行）'
    case 'interrupted':
      return '执行中断（需核对）'
    case 'skipped':
      return '已跳过（未执行）'
    default:
      return '执行失败'
  }
}

export function formatSortByLabel(sortBy: string | null | undefined): string {
  switch (sortBy) {
    case 'rent_asc':
      return '月租从低到高'
    case 'rent_desc':
      return '月租从高到低'
    case 'default':
      return '默认排序'
    default:
      return ''
  }
}

export function summarizeToolCallArguments(
  name: string,
  args: Record<string, unknown>,
): { label: string; scope: 'workspace' | 'platform' | null; summary: string } {
  if (name === 'manage_viewing') {
    const operationLabels: Record<string, string> = {
      create: '新建看房预约',
      reschedule: '改期看房预约',
      cancel: '取消看房预约',
    }
    const operation = asString(args.operation)
    const target = asString(args.listing_ref) ?? asString(args.appointment_id)
    return {
      label: operationLabels[operation ?? ''] ?? '管理看房预约',
      scope: null,
      summary: target ?? '',
    }
  }
  if (name === 'list_viewings') {
    return { label: '查看看房日程', scope: null, summary: '' }
  }
  if (name === 'save_external_candidate') {
    const ids = Array.isArray(args.snapshot_ids) ? args.snapshot_ids : []
    return {
      label: '批量保存平台房源',
      scope: 'platform',
      summary: ids.length > 0 ? `拟保存 ${ids.length} 套快照` : '',
    }
  }
  if (name === 'import_listing') {
    const ext = isPlainRecord(args.extracted) ? args.extracted : null
    const title = ext ? asString(ext.title) : null
    return {
      label: '导入候选房源',
      scope: null,
      summary: title ?? '',
    }
  }
  if (name === 'update_workspace_preferences') {
    return { label: '修改长期找房条件', scope: null, summary: '' }
  }
  if (name === 'record_workspace_memory') {
    return { label: '记录决策记忆', scope: null, summary: '' }
  }
  if (name !== 'search_listings') {
    return { label: name, scope: null, summary: '' }
  }
  const scope =
    args.scope === 'workspace' || args.scope === 'platform' ? args.scope : null
  const bits: string[] = []
  const city = asString(args.city)
  if (city) bits.push(city)
  const district = asString(args.district)
  if (district) bits.push(district)
  const rent = asFiniteNumber(args.max_monthly_rent_cny)
  if (rent !== null) bits.push(`≤${formatCurrency(rent)}`)
  const overrides = parseNumberRecord(args.district_max_rent_overrides)
  for (const [k, v] of Object.entries(overrides)) {
    bits.push(`${k}临时≤${formatCurrency(v)}`)
  }
  const excluded = asStringArray(args.exclude_ids)
  if (excluded.length > 0) bits.push(`排除 ${excluded.length} 项`)
  const keyword = asString(args.keyword)
  if (keyword) bits.push(`关键词「${keyword}」`)
  return {
    label: scope ? `${formatScopeLabel(scope)}` : 'search_listings',
    scope,
    summary: bits.join(' · '),
  }
}
