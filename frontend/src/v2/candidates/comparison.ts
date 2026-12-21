type RecordValue = Record<string, unknown>

function record(value: unknown): value is RecordValue {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function count(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

export interface ComparisonItem {
  id: string
  title: string
  monthly_rent_cny: number
  snapshot_date: string
  source_name: string
  classification: string
  verification: {
    status: string
    quote_conflict: boolean
    snapshot_freshness: string
  }
  known_costs: {
    monthly_known_total_cny: number
    first_month_known_outlay_cny: number
    unknown_fields: string[]
  }
  commute: {
    status: string
    duration_seconds: number | null
    source: string | null
  }
  reasons: string[]
}

function parseItem(value: unknown): ComparisonItem | null {
  if (
    !record(value) ||
    !record(value.verification) ||
    !record(value.known_costs) ||
    !record(value.commute)
  )
    return null
  const { verification: v, known_costs: c, commute: t } = value
  if (
    typeof value.id !== 'string' ||
    typeof value.title !== 'string' ||
    !count(value.monthly_rent_cny) ||
    typeof value.snapshot_date !== 'string' ||
    typeof value.source_name !== 'string' ||
    typeof value.classification !== 'string' ||
    typeof v.status !== 'string' ||
    typeof v.quote_conflict !== 'boolean' ||
    !count(c.monthly_known_total_cny) ||
    !count(c.first_month_known_outlay_cny) ||
    !Array.isArray(c.unknown_fields) ||
    !c.unknown_fields.every((f) => typeof f === 'string') ||
    typeof t.status !== 'string' ||
    !(t.duration_seconds === null || count(t.duration_seconds))
  )
    return null
  return {
    id: value.id,
    title: value.title,
    monthly_rent_cny: value.monthly_rent_cny,
    snapshot_date: value.snapshot_date,
    source_name: value.source_name,
    classification: value.classification,
    verification: {
      status: v.status,
      quote_conflict: v.quote_conflict,
      snapshot_freshness:
        typeof v.snapshot_freshness === 'string'
          ? v.snapshot_freshness
          : 'unknown',
    },
    known_costs: {
      monthly_known_total_cny: c.monthly_known_total_cny,
      first_month_known_outlay_cny: c.first_month_known_outlay_cny,
      unknown_fields: c.unknown_fields,
    },
    commute: {
      status: t.status,
      duration_seconds: t.duration_seconds,
      source: typeof t.source === 'string' ? t.source : null,
    },
    reasons: Array.isArray(value.reasons)
      ? value.reasons.filter((r) => typeof r === 'string')
      : [],
  }
}

export function parseCandidateComparison(value: unknown) {
  if (
    !record(value) ||
    !count(value.total) ||
    !count(value.qualified_count) ||
    !count(value.incomplete_count) ||
    !count(value.excluded_count) ||
    !count(value.page) ||
    !Array.isArray(value.items) ||
    !['full_workspace', 'full_selection'].includes(String(value.stats_scope)) ||
    !['all', 'page'].includes(String(value.display_scope))
  )
    return null
  const items = value.items.map(parseItem)
  if (items.some((item) => item === null)) return null
  return {
    total: value.total,
    qualified_count: value.qualified_count,
    incomplete_count: value.incomplete_count,
    excluded_count: value.excluded_count,
    page: value.page,
    stats_scope: String(value.stats_scope),
    display_scope: String(value.display_scope),
    items: items as ComparisonItem[],
    cheapest_qualified: parseItem(value.cheapest_qualified),
    cheapest_pending: parseItem(value.cheapest_pending),
  }
}
