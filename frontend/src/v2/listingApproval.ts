import { sanitizeExternalUrl } from './toolDisplay'
import type {
  ImportConfirmableField,
  SearchListingItem,
  SearchResultView,
} from './types'

export const MAX_BATCH_SAVE_ITEMS = 6

export interface ImportConfirmFieldMeta {
  field: ImportConfirmableField
  label: string
  kind: 'positive_int' | 'non_negative_int' | 'text'
  unit: string
}

export const IMPORT_CONFIRMABLE_FIELDS: readonly ImportConfirmFieldMeta[] = [
  {
    field: 'monthly_rent_cny',
    label: '月租',
    kind: 'positive_int',
    unit: '元/月',
  },
  {
    field: 'min_lease_months',
    label: '最短租期',
    kind: 'positive_int',
    unit: '个月',
  },
  {
    field: 'address',
    label: '地址',
    kind: 'text',
    unit: '',
  },
  {
    field: 'monthly_management_fee_cny',
    label: '物业费',
    kind: 'non_negative_int',
    unit: '元/月',
  },
  {
    field: 'agency_fee_cny',
    label: '中介费',
    kind: 'non_negative_int',
    unit: '元',
  },
  {
    field: 'deposit_cny',
    label: '押金',
    kind: 'non_negative_int',
    unit: '元',
  },
]

export const IMPORT_EXTRACTED_FIELDS: ReadonlyArray<{
  key: string
  label: string
  unit: string
}> = [
  { key: 'title', label: '房源标题', unit: '' },
  { key: 'city', label: '城市', unit: '' },
  { key: 'district', label: '行政区', unit: '' },
  { key: 'layout', label: '户型', unit: '' },
  { key: 'area_sqm', label: '面积', unit: '㎡' },
  { key: 'monthly_rent_cny', label: '月租', unit: '元/月' },
  { key: 'min_lease_months', label: '最短租期', unit: '个月' },
  { key: 'address', label: '地址', unit: '' },
  { key: 'monthly_management_fee_cny', label: '物业费', unit: '元/月' },
  { key: 'agency_fee_cny', label: '中介费', unit: '元' },
  { key: 'deposit_cny', label: '押金', unit: '元' },
]

export interface SaveCandidatePreviewItem {
  snapshot_id: string
  title: string
  city: string | null
  monthly_rent_cny: number | null
  source_name: string | null
  provider: string | null
  reference: string | null
  url: string | null
  queried_at: string | null
  snapshot_date: string | null
  matched_keyword: string | null
  verification_note: string | null
}

export interface SaveCandidateResultItem {
  snapshot_id: string
  title: string
  status: 'saved' | 'unauthorized' | 'failed'
  listing_id: string | null
  rent_quote_conflict: boolean
  reason: string | null
}

export interface SaveCandidateResultView {
  status: string | null
  outcome: 'success' | 'partial_success' | 'failed' | null
  narrowed: boolean
  items: SaveCandidateResultItem[]
  error_code: string | null
}

export interface ImportListingPreviewView {
  sourceText: string
  extracted: Record<string, unknown>
}

export interface ImportConfirmedFieldEntry {
  source_value: string | number | null
  value: string | number | null
  confirmed_at: string | null
}

export interface ImportListingResultView {
  listingId: string | null
  confirmedFields: Record<string, ImportConfirmedFieldEntry>
}

export interface ImportFieldDraft {
  field: ImportConfirmableField
  confirmed: boolean
  rawValue: string
}

export interface ListingWriteToolSummary {
  toolName: 'save_external_candidate' | 'import_listing'
  status: string
  headline: string
  saveResult: SaveCandidateResultView | null
  importResult: ImportListingResultView | null
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function asNonEmptyString(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value : null
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function buildBatchSavePrompt(
  items: readonly SearchListingItem[],
): string {
  const lines = items.map((item, idx) => {
    const rent =
      item.monthly_rent_cny !== null && Number.isFinite(item.monthly_rent_cny)
        ? `${item.monthly_rent_cny} 元/月`
        : '月租未知'
    const source = item.source_name || item.provider || '外部平台'
    return `${idx + 1}. ${item.title}（${rent}，来源：${source}）snapshot_id: ${item.snapshot_id}`
  })
  return `请帮我保存以下已勾选的平台房源快照（共 ${items.length} 套，请使用精确 snapshot_id 发起 save_external_candidate 审批）：\n${lines.join('\n')}`
}

export function selectPlatformSaveSnapshots(
  result: SearchResultView,
  selectedIds: readonly string[],
  context: {
    activeSessionId: string | null
    cardSessionId: string | null
    activeHistoryGeneration: number
    cardHistoryGeneration: number
  },
):
  | {
      ok: true
      items: SearchListingItem[]
      snapshotIds: string[]
      prompt: string
    }
  | { ok: false; error: string } {
  if (result.scope !== 'platform') {
    return { ok: false, error: '仅外部平台搜索结果支持批量保存。' }
  }
  if (
    !context.activeSessionId ||
    !context.cardSessionId ||
    context.activeSessionId !== context.cardSessionId
  ) {
    return {
      ok: false,
      error: '搜索结果不属于当前会话，已阻止跨会话发起保存。',
    }
  }
  if (context.activeHistoryGeneration !== context.cardHistoryGeneration) {
    return {
      ok: false,
      error: '会话历史代次已更新，已阻止使用旧代次搜索快照发起保存。',
    }
  }

  const bySnapshotId = new Map<string, SearchListingItem>()
  for (const item of [...result.matches, ...result.pendingConfirmation]) {
    if (item.snapshot_id) {
      bySnapshotId.set(item.snapshot_id, item)
    }
  }

  const uniqueIds: string[] = []
  const seen = new Set<string>()
  const chosenItems: SearchListingItem[] = []
  for (const rawId of selectedIds) {
    const sid = typeof rawId === 'string' ? rawId.trim() : ''
    if (!sid || seen.has(sid)) continue
    const item = bySnapshotId.get(sid)
    if (!item) {
      return {
        ok: false,
        error: '所选房源快照无效、缺失 snapshot_id 或属于不可保存的排除项。',
      }
    }
    seen.add(sid)
    uniqueIds.push(sid)
    chosenItems.push(item)
  }

  if (uniqueIds.length === 0) {
    return { ok: false, error: '请先勾选 1～6 套可保存的平台房源。' }
  }
  if (uniqueIds.length > MAX_BATCH_SAVE_ITEMS) {
    return {
      ok: false,
      error: `单次批量保存最多选择 ${MAX_BATCH_SAVE_ITEMS} 套房源。`,
    }
  }

  return {
    ok: true,
    items: chosenItems,
    snapshotIds: uniqueIds,
    prompt: buildBatchSavePrompt(chosenItems),
  }
}

export function parseSaveCandidatePreview(
  preview: Record<string, unknown> | null,
): SaveCandidatePreviewItem[] {
  if (!preview || !Array.isArray(preview.items)) return []
  const items: SaveCandidatePreviewItem[] = []
  for (const raw of preview.items) {
    if (!isPlainRecord(raw)) continue
    const sid = asNonEmptyString(raw.snapshot_id)
    if (!sid) continue
    items.push({
      snapshot_id: sid,
      title: asNonEmptyString(raw.title) ?? sid,
      city: asNonEmptyString(raw.city),
      monthly_rent_cny: asFiniteNumber(raw.monthly_rent_cny),
      source_name: asNonEmptyString(raw.source_name),
      provider: asNonEmptyString(raw.provider),
      reference: asNonEmptyString(raw.reference),
      url: sanitizeExternalUrl(raw.url),
      queried_at: asNonEmptyString(raw.queried_at),
      snapshot_date: asNonEmptyString(raw.snapshot_date),
      matched_keyword: asNonEmptyString(raw.matched_keyword),
      verification_note: asNonEmptyString(raw.verification_note),
    })
  }
  return items
}

export function parseSaveCandidateResult(
  result: Record<string, unknown> | null,
): SaveCandidateResultView | null {
  if (!result) return null
  const rawItems = Array.isArray(result.items) ? result.items : []
  const items: SaveCandidateResultItem[] = []
  for (const raw of rawItems) {
    if (!isPlainRecord(raw)) continue
    const sid = asNonEmptyString(raw.snapshot_id)
    const status = raw.status
    if (
      !sid ||
      (status !== 'saved' && status !== 'unauthorized' && status !== 'failed')
    ) {
      continue
    }
    items.push({
      snapshot_id: sid,
      title: asNonEmptyString(raw.title) ?? sid,
      status,
      listing_id: asNonEmptyString(raw.listing_id),
      rent_quote_conflict: Boolean(raw.rent_quote_conflict),
      reason: asNonEmptyString(raw.reason),
    })
  }
  const rawOutcome = result.outcome
  const outcome =
    rawOutcome === 'success' ||
    rawOutcome === 'partial_success' ||
    rawOutcome === 'failed'
      ? rawOutcome
      : null
  return {
    status: asNonEmptyString(result.status),
    outcome,
    narrowed: Boolean(result.narrowed),
    items,
    error_code: asNonEmptyString(result.error_code),
  }
}

export function parseImportListingPreview(
  preview: Record<string, unknown> | null,
): ImportListingPreviewView | null {
  if (!preview) return null
  const sourceText =
    typeof preview.source_text === 'string' ? preview.source_text : null
  const extracted = isPlainRecord(preview.extracted) ? preview.extracted : null
  if (sourceText === null || extracted === null) return null
  return { sourceText, extracted }
}

export function parseImportListingResult(
  result: Record<string, unknown> | null,
): ImportListingResultView | null {
  if (!result) return null
  const listingId = asNonEmptyString(result.listing_id)
  const confirmedFields: Record<string, ImportConfirmedFieldEntry> = {}
  if (isPlainRecord(result.confirmed_fields)) {
    for (const [field, entry] of Object.entries(result.confirmed_fields)) {
      if (!isPlainRecord(entry)) continue
      const sourceVal =
        typeof entry.source_value === 'string' ||
        typeof entry.source_value === 'number'
          ? entry.source_value
          : null
      const val =
        typeof entry.value === 'string' || typeof entry.value === 'number'
          ? entry.value
          : null
      confirmedFields[field] = {
        source_value: sourceVal,
        value: val,
        confirmed_at: asNonEmptyString(entry.confirmed_at),
      }
    }
  }
  return { listingId, confirmedFields }
}

export function formatImportFieldValue(
  key: string,
  value: unknown,
  emptyLabel = '未提取',
): string {
  if (value === null || value === undefined || value === '') {
    return emptyLabel
  }
  if (typeof value === 'number' && Number.isFinite(value)) {
    switch (key) {
      case 'monthly_rent_cny':
      case 'monthly_management_fee_cny':
        return `${value} 元/月`
      case 'agency_fee_cny':
      case 'deposit_cny':
        return `${value} 元`
      case 'min_lease_months':
        return `${value} 个月`
      case 'area_sqm':
        return `${value} ㎡`
      default:
        return String(value)
    }
  }
  return typeof value === 'string' ? value : String(value)
}

export function createInitialImportDrafts(
  extracted: Record<string, unknown> | null,
): ImportFieldDraft[] {
  return IMPORT_CONFIRMABLE_FIELDS.map(({ field }) => {
    const raw = extracted?.[field]
    const rawValue =
      typeof raw === 'number' && Number.isFinite(raw)
        ? String(raw)
        : typeof raw === 'string'
          ? raw
          : ''
    return {
      field,
      confirmed: false,
      rawValue,
    }
  })
}

export function buildImportConfirmedFieldsPayload(
  drafts: readonly ImportFieldDraft[],
):
  | { ok: true; confirmedFields: Record<string, string | number> | undefined }
  | { ok: false; error: string } {
  const metaByField = new Map(
    IMPORT_CONFIRMABLE_FIELDS.map((item) => [item.field, item]),
  )
  const confirmed: Record<string, string | number> = {}
  for (const draft of drafts) {
    if (!draft.confirmed) continue
    const meta = metaByField.get(draft.field)
    if (!meta) continue
    const trimmed = draft.rawValue.trim()
    if (meta.kind === 'text') {
      if (!trimmed || trimmed.length > 200) {
        return {
          ok: false,
          error: `请填写「${meta.label}」的确认值（1～200 字符），若不确认请取消勾选。`,
        }
      }
      confirmed[draft.field] = trimmed
      continue
    }
    if (!trimmed) {
      return {
        ok: false,
        error:
          meta.kind === 'non_negative_int'
            ? `请填写「${meta.label}」的确认金额（确认免收请填 0，未确认请取消勾选）。`
            : `请填写「${meta.label}」的确认值（正整数，未确认请取消勾选）。`,
      }
    }
    if (!/^\d+$/.test(trimmed)) {
      return {
        ok: false,
        error: `「${meta.label}」确认值必须为整数。`,
      }
    }
    const num = Number(trimmed)
    if (!Number.isSafeInteger(num)) {
      return { ok: false, error: `「${meta.label}」数值超出有效范围。` }
    }
    if (meta.kind === 'positive_int' && num <= 0) {
      return {
        ok: false,
        error: `「${meta.label}」确认值必须大于 0。`,
      }
    }
    confirmed[draft.field] = num
  }
  return {
    ok: true,
    confirmedFields: Object.keys(confirmed).length > 0 ? confirmed : undefined,
  }
}

export function parseListingWriteToolResult(
  toolName: string,
  details: Record<string, unknown> | null,
): ListingWriteToolSummary | null {
  if (
    !details ||
    (toolName !== 'save_external_candidate' && toolName !== 'import_listing')
  ) {
    return null
  }
  const status = asNonEmptyString(details.status)
  if (!status || status === 'approval_required' || status === 'skipped') {
    return null
  }
  if (toolName === 'save_external_candidate') {
    if (!Array.isArray(details.items) && !details.outcome) return null
    const saveResult = parseSaveCandidateResult(details)
    if (!saveResult) return null
    const savedCount = saveResult.items.filter(
      (i) => i.status === 'saved',
    ).length
    const unauthorizedCount = saveResult.items.filter(
      (i) => i.status === 'unauthorized',
    ).length
    const failedCount = saveResult.items.filter(
      (i) => i.status === 'failed',
    ).length
    let headline = `批量保存完成：已保存 ${savedCount} 套`
    if (saveResult.outcome === 'partial_success') {
      headline = `部分成功：已保存 ${savedCount} 套，失败 ${failedCount} 套`
    } else if (saveResult.outcome === 'failed' || status === 'failed') {
      headline = `保存失败（零套成功）：失败 ${failedCount} 套`
    } else if (saveResult.narrowed) {
      headline = `已按缩小范围保存 ${savedCount} 套，未授权 ${unauthorizedCount} 套`
    }
    return {
      toolName,
      status,
      headline,
      saveResult,
      importResult: null,
    }
  }
  const importResult = parseImportListingResult(details)
  if (!importResult) return null
  const confirmedCount = Object.keys(importResult.confirmedFields).length
  const headline =
    status === 'completed'
      ? confirmedCount > 0
        ? `已导入候选房源（已明确确认 ${confirmedCount} 项字段）`
        : '已导入候选房源（保留来源原文与模型提取值）'
      : '房源导入未生效'
  return {
    toolName,
    status,
    headline,
    saveResult: null,
    importResult,
  }
}
