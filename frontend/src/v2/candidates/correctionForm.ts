import {
  displaySourceRent,
  formatAmount,
  type CorrectionField,
  type Listing,
  type ListingCorrection,
} from '../../listings'

export interface CandidateCorrectionFieldMeta {
  key: CorrectionField
  label: string
  unit: string
  kind: 'money' | 'months' | 'text'
  allowUnknown: boolean
  min?: number
  max: number
}

export const CANDIDATE_CORRECTION_FIELDS: readonly CandidateCorrectionFieldMeta[] =
  [
    {
      key: 'monthly_rent_cny',
      label: '月租',
      unit: '元/月',
      kind: 'money',
      allowUnknown: false,
      min: 1,
      max: 4_294_967_295,
    },
    {
      key: 'min_lease_months',
      label: '最短租期（月）',
      unit: '个月',
      kind: 'months',
      allowUnknown: true,
      min: 1,
      max: 65_535,
    },
    {
      key: 'address',
      label: '地址',
      unit: '',
      kind: 'text',
      allowUnknown: true,
      max: 200,
    },
    {
      key: 'monthly_management_fee_cny',
      label: '月管理费',
      unit: '元',
      kind: 'money',
      allowUnknown: true,
      min: 0,
      max: 4_294_967_295,
    },
    {
      key: 'agency_fee_cny',
      label: '中介费',
      unit: '元',
      kind: 'money',
      allowUnknown: true,
      min: 0,
      max: 4_294_967_295,
    },
    {
      key: 'deposit_cny',
      label: '押金',
      unit: '元',
      kind: 'money',
      allowUnknown: true,
      min: 0,
      max: 4_294_967_295,
    },
  ]

export const CANDIDATE_CORRECTION_LABELS: Record<string, string> =
  Object.fromEntries(
    CANDIDATE_CORRECTION_FIELDS.map((field) => [field.key, field.label]),
  )

export interface CandidateFieldDraft {
  text: string
  markUnknown: boolean
}

export type CandidateCorrectionDraft = Record<
  CorrectionField,
  CandidateFieldDraft
>

export type CandidateCorrectionBuildResult =
  | { ok: true; data: ListingCorrection; changed: boolean }
  | { ok: false; error: string }

const UNSIGNED_INTEGER_PATTERN = /^\d+$/

export function createCorrectionDraft(): CandidateCorrectionDraft {
  return {
    monthly_rent_cny: { text: '', markUnknown: false },
    min_lease_months: { text: '', markUnknown: false },
    address: { text: '', markUnknown: false },
    monthly_management_fee_cny: { text: '', markUnknown: false },
    agency_fee_cny: { text: '', markUnknown: false },
    deposit_cny: { text: '', markUnknown: false },
  }
}

export function setCorrectionText(
  draft: CandidateCorrectionDraft,
  field: CorrectionField,
  text: string,
): CandidateCorrectionDraft {
  return {
    ...draft,
    [field]: { text, markUnknown: false },
  }
}

export function setCorrectionUnknown(
  draft: CandidateCorrectionDraft,
  field: CorrectionField,
  markUnknown: boolean,
): CandidateCorrectionDraft {
  const meta = CANDIDATE_CORRECTION_FIELDS.find((item) => item.key === field)
  if (!meta || (!meta.allowUnknown && markUnknown)) return draft
  return {
    ...draft,
    [field]: {
      text: '',
      markUnknown,
    },
  }
}

export function formatCorrectionValue(
  meta: CandidateCorrectionFieldMeta,
  value: string | number | null | undefined,
): string {
  if (value === null || value === undefined) return '未知'
  if (meta.kind === 'text') {
    const trimmed = String(value).trim()
    return trimmed || '未知'
  }
  if (typeof value !== 'number') return '未知'
  if (meta.kind === 'months') return `${value} 个月`
  return value === 0
    ? '0 元（不收）'
    : `${formatAmount(value)} ${meta.unit}`.trim()
}

export function describeCorrectionField(
  listing: Listing,
  meta: CandidateCorrectionFieldMeta,
): string {
  const confirmation = listing.confirmed_fields[meta.key]
  const current = formatCorrectionValue(meta, listing[meta.key])
  const parts = confirmation
    ? [
        `当前已确认：${current}`,
        `来源原值：${formatCorrectionValue(meta, confirmation.source_value)}`,
      ]
    : [`当前原值：${current}（尚未确认）`]

  if (meta.key === 'monthly_rent_cny' && listing.external_source) {
    parts.push(`平台报价：${displaySourceRent(listing.external_source)} 元/月`)
  }
  return parts.join(' · ')
}

function assignCorrectionValue(
  data: ListingCorrection,
  field: CorrectionField,
  value: string | number | null,
) {
  if (field === 'monthly_rent_cny') {
    if (typeof value === 'number') data.monthly_rent_cny = value
    return
  }
  if (field === 'address') {
    data.address = value === null ? null : String(value)
    return
  }
  data[field] = value === null ? null : Number(value)
}

export function buildCandidateCorrection(
  listing: Listing,
  draft: CandidateCorrectionDraft,
): CandidateCorrectionBuildResult {
  const data: ListingCorrection = {}
  let changed = false

  for (const meta of CANDIDATE_CORRECTION_FIELDS) {
    const entry = draft[meta.key]
    const trimmed = entry.text.trim()
    let nextValue: string | number | null

    if (entry.markUnknown) {
      if (!meta.allowUnknown) {
        return { ok: false, error: `${meta.label}不能设为未知。` }
      }
      nextValue = null
    } else if (trimmed === '') {
      // Unfilled or cleared inputs always preserve the existing value.
      continue
    } else if (meta.kind === 'text') {
      if (trimmed.length > meta.max) {
        return {
          ok: false,
          error: `${meta.label}不能超过 ${meta.max} 个字符。`,
        }
      }
      nextValue = trimmed
    } else {
      if (!UNSIGNED_INTEGER_PATTERN.test(trimmed)) {
        return { ok: false, error: `${meta.label}请输入有效整数。` }
      }
      const parsed = Number(trimmed)
      if (!Number.isSafeInteger(parsed)) {
        return { ok: false, error: `${meta.label}超出有效范围。` }
      }
      if (meta.min !== undefined && parsed < meta.min) {
        if (meta.key === 'monthly_rent_cny') {
          return { ok: false, error: '月租必须为大于 0 的整数。' }
        }
        if (meta.key === 'min_lease_months') {
          return { ok: false, error: '最短租期需为大于 0 的整数。' }
        }
        return { ok: false, error: `${meta.label}不能为负数。` }
      }
      if (parsed > meta.max) {
        return {
          ok: false,
          error: `${meta.label}不能超过 ${formatAmount(meta.max)}。`,
        }
      }
      nextValue = parsed
    }

    const existing = listing.confirmed_fields[meta.key]
    if (existing !== undefined && existing.value === nextValue) {
      continue
    }
    assignCorrectionValue(data, meta.key, nextValue)
    changed = true
  }

  return { ok: true, data, changed }
}
