import type { Listing } from '../../listings'

export interface CandidateItem {
  listing: Listing
  verification: {
    status:
      | 'snapshot'
      | 'local_only'
      | 'verified'
      | 'timeout'
      | 'not_found'
      | 'off_market'
      | 'unavailable'
    checked_at: string | null
    quote_conflict: boolean
    snapshot_freshness: 'fresh' | 'stale' | 'historical' | 'unknown'
    field_conflicts: Record<
      string,
      {
        source_value: string | number | null
        confirmed_value: string | number | null
      }
    >
  }
  classification: 'qualified' | 'incomplete' | 'excluded' | 'criteria_missing'
  reasons: string[]
  costs: {
    monthly_known_total_cny: number
    first_month_known_outlay_cny: number
    unknown_fields: string[]
  }
  commute: {
    status: string
    source: 'demo' | 'amap' | null
    duration_seconds: number | null
    distance_meters: number | null
  }
}

export interface CandidatePage {
  items: CandidateItem[]
  total: number
  qualified_count: number
  incomplete_count: number
  excluded_count: number
  page: number
  page_size: number
  stats_scope: 'full_workspace' | 'full_selection'
  display_scope: 'all' | 'page'
  cheapest_qualified: CandidateItem | null
  cheapest_pending: CandidateItem | null
}
