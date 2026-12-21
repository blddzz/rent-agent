import { ApiError, readSseEvents, requestJson, requireOk } from './http'

export interface ListingInput {
  title: string
  city: string
  district: string | null
  layout: string | null
  area_sqm: number | null
  monthly_rent_cny: number
  min_lease_months: number | null
  source_note: string | null
  address?: string | null
  monthly_management_fee_cny?: number | null
  agency_fee_cny?: number | null
  deposit_cny?: number | null
}

export type CorrectionField =
  | 'monthly_rent_cny'
  | 'min_lease_months'
  | 'address'
  | 'monthly_management_fee_cny'
  | 'agency_fee_cny'
  | 'deposit_cny'

export type ListingCorrection = Partial<Pick<ListingInput, CorrectionField>>

export interface FieldConfirmation {
  source_value: string | number | null
  value: string | number | null
  confirmed_at: string
}

export type ExternalProvider =
  'guanyu' | 'fang' | 'wellcee' | 'anjuke' | 'beike' | 'lianjia'

export type MatchTier =
  'keyword_direct' | 'company_district' | 'adjacent_district' | 'city_fallback'

export type CoordPrecision = 'exact' | 'district_approx'

export type DistrictSearchMode =
  | 'district_priority'
  | 'keyword_direct'
  | 'district_confirmation_required'
  | 'citywide_override'
  | 'cross_district_keyword'
  | 'standard'

export type DistrictSortBasis =
  'distance_commute' | 'district_then_rent' | 'rent'

export interface DistrictSearchMeta {
  mode: DistrictSearchMode
  destination_address: string | null
  company_district: string | null
  adjacent_districts: string[]
  used_city_fallback: boolean
  sort_basis: DistrictSortBasis
  available_districts: string[]
  effective_districts: string[]
}

export interface ExternalSource {
  provider: ExternalProvider
  reference: string
  url: string
  queried_at: string
  rent_from_cny: number
  rent_to_cny: number
  photo_url: string | null
  floor?: string | null
  tags?: string[]
  snapshot_fallback?: boolean
  match_tier?: MatchTier | null
  match_district?: string | null
  matched_keyword?: string | null
  distance_meters?: number | null
  transit_duration_seconds?: number | null
  commute_status?: CommuteStatus | null
  coord_precision?: CoordPrecision | null
}

export interface Listing extends ListingInput {
  id: string
  source_kind: 'demo' | 'manual' | 'agent' | 'external'
  source_name: string
  snapshot_date: string
  address: string | null
  monthly_management_fee_cny: number | null
  agency_fee_cny: number | null
  deposit_cny: number | null
  confirmed_fields: Partial<Record<CorrectionField, FieldConfirmation>>
  rent_quote_conflict: boolean
  external_source: ExternalSource | null
}

export function externalReferenceKey(
  source: NonNullable<Listing['external_source']>,
) {
  return `${source.provider}:${source.reference}`
}

export interface Place {
  city: string
  address: string
}

export type CommuteStatus =
  | 'estimated'
  | 'not_requested'
  | 'missing_origin'
  | 'origin_not_found'
  | 'destination_not_found'
  | 'route_not_found'
  | 'service_unavailable'

export interface ComparisonItem {
  listing: Listing
  costs: {
    monthly_known_total_cny: number
    first_month_known_outlay_cny: number
    unknown_fields: (
      'monthly_management_fee_cny' | 'agency_fee_cny' | 'deposit_cny'
    )[]
  }
  commute: {
    status: CommuteStatus
    source: 'demo' | 'amap' | null
    duration_seconds: number | null
  }
}

export interface ComparisonResult {
  destination: Place | null
  items: ComparisonItem[]
}

export interface ListingFilters {
  city: string
  max_monthly_rent_cny: number
  lease_months: number
}

export interface CandidateFilters {
  city: string | null
  max_monthly_rent_cny: number | null
  lease_months: number | null
  keyword: string | null
}

export type EmptyReason =
  'no_city_matches' | 'over_budget' | 'lease_unconfirmed' | 'lease_too_short'

export interface ListingSearchResult {
  matches: Listing[]
  pending_confirmation: Listing[]
  empty_reason: EmptyReason | null
}

export function filterCandidateListings(
  records: Listing[],
  filters: CandidateFilters,
): ListingSearchResult {
  const kw = filters.keyword?.trim().toLowerCase() ?? ''
  const afterKeyword = kw
    ? records.filter((item) =>
        [
          item.title,
          item.city,
          item.district ?? '',
          item.address ?? '',
          item.layout ?? '',
          item.source_name,
        ]
          .join(' ')
          .toLowerCase()
          .includes(kw),
      )
    : records
  const cityMatches = filters.city
    ? afterKeyword.filter((item) => item.city === filters.city)
    : afterKeyword
  const withinBudget =
    filters.max_monthly_rent_cny !== null &&
    filters.max_monthly_rent_cny < UNLIMITED_BUDGET_CNY
      ? cityMatches.filter(
          (item) => item.monthly_rent_cny <= filters.max_monthly_rent_cny!,
        )
      : cityMatches

  let matches = withinBudget
  let pending: Listing[] = []
  if (filters.lease_months !== null) {
    matches = withinBudget.filter(
      (item) =>
        item.min_lease_months !== null &&
        item.min_lease_months <= filters.lease_months!,
    )
    pending = withinBudget.filter((item) => item.min_lease_months === null)
  }

  let empty_reason: EmptyReason | null = null
  if (filters.city && !cityMatches.length) {
    empty_reason = 'no_city_matches'
  } else if (
    filters.max_monthly_rent_cny !== null &&
    filters.max_monthly_rent_cny < UNLIMITED_BUDGET_CNY &&
    !withinBudget.length
  ) {
    empty_reason = 'over_budget'
  } else if (filters.lease_months !== null && !matches.length) {
    empty_reason = pending.length ? 'lease_unconfirmed' : 'lease_too_short'
  }
  return { matches, pending_confirmation: pending, empty_reason }
}

export const formatAmount = new Intl.NumberFormat('zh-CN').format
export const maxComparedListings = 6
export const UNLIMITED_BUDGET_CNY = 999999

export function isSafeHttpUrl(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    /^https?:\/\/[^\s\\]+$/i.test(value) &&
    URL.canParse(value)
  )
}

export function usesSourceRange(listing: Listing) {
  const source = listing.external_source
  return (
    !!source &&
    source.rent_from_cny < source.rent_to_cny &&
    !listing.confirmed_fields.monthly_rent_cny
  )
}

export function displayRent(listing: Listing) {
  const source = listing.external_source
  return source && usesSourceRange(listing)
    ? displaySourceRent(source)
    : formatAmount(listing.monthly_rent_cny)
}

export function displaySourceRent(
  source: NonNullable<Listing['external_source']>,
) {
  const low = formatAmount(source.rent_from_cny)
  const high = formatAmount(source.rent_to_cny)
  return source.rent_from_cny === source.rent_to_cny ? high : `${low}–${high}`
}

export function rentQuoteConflictMessage(listing: Listing) {
  if (!listing.rent_quote_conflict || !listing.external_source) return ''
  const quote = displaySourceRent(listing.external_source)
  const confirmed = formatAmount(listing.monthly_rent_cny)
  return `平台报价 ${quote} 元/月与已确认月租 ${confirmed} 元/月冲突。候选筛选和比较按已确认月租，请核对。`
}

export function isSnapshotFallback(listing: Listing): boolean {
  return listing.external_source?.snapshot_fallback === true
}

export function formatSnapshotFallbackMessage(
  snapshotDate?: string | null,
): string {
  const dateText = snapshotDate?.trim() || '历史'
  return `按 ${dateText} 查询快照保存，实时核验未命中，联系前请先核实在租状态。`
}

// Platform results and their saved candidates have different listing IDs.
export function createSnapshotLookup(workspace: readonly Listing[]) {
  const byId = new Map<string, string>()
  const bySource = new Map<string, string>()
  for (const listing of workspace) {
    if (!listing.external_source) continue
    const message = snapshotFallbackMessage(listing)
    bySource.set(externalReferenceKey(listing.external_source), message)
    if (message) byId.set(listing.id, message)
  }
  return (item: Listing | string): string => {
    if (typeof item === 'string') return byId.get(item) ?? ''
    if (!item.external_source) return ''
    return (
      bySource.get(externalReferenceKey(item.external_source)) ??
      snapshotFallbackMessage(item)
    )
  }
}

export function snapshotFallbackMessage(listing: Listing): string {
  if (!isSnapshotFallback(listing)) return ''
  return formatSnapshotFallbackMessage(
    listing.snapshot_date?.trim() ||
      listing.external_source?.queried_at?.slice(0, 10),
  )
}

export const formatSourceTime = new Intl.DateTimeFormat('zh-CN', {
  dateStyle: 'short',
  timeStyle: 'short',
  timeZone: 'Asia/Shanghai',
})

type SourceCacheStatus = 'live' | 'hit' | 'partial_hit'

export interface SourceStatus {
  provider: ExternalProvider
  label: string
  status:
    | 'ok'
    | 'auth_required'
    | 'verification_required'
    | 'unsupported_city'
    | 'unavailable'
  count: number
  cache_status: SourceCacheStatus | 'none'
  stale?: boolean
  revalidating?: boolean
  updated_at?: string | null
  message: string | null
  setup_command?: string | null
}

export interface ExternalSourceMeta {
  provider: ExternalProvider
  label: string
  enabled: boolean
  supports_city: boolean
  requires_cookie: boolean
  cookie_ready: boolean
  setup_command: string | null
}

export interface ExternalSourcesResponse {
  enabled_providers: ExternalProvider[]
  supported_cities: string[]
  sources: ExternalSourceMeta[]
}

export interface ExternalSearchOptions {
  refresh?: boolean
  providers?: ExternalProvider[]
  keyword?: string
  page?: number
  destination_address?: string | null
  target_district?: string | null
  skip_district_priority?: boolean
  effective_districts?: readonly string[] | null
  signal?: AbortSignal
}

export interface ExternalSearchResult extends ListingSearchResult {
  partial: boolean
  cache_status?: SourceCacheStatus
  cached_at?: string | null
  revalidating?: boolean
  source_statuses?: SourceStatus[]
  district_search?: DistrictSearchMeta | null
}

export interface StreamStartedEvent {
  city: string
  providers: ExternalProvider[]
  keyword: string | null
}

export interface StreamSourceEvent {
  provider: ExternalProvider
  status: SourceStatus
  matches: Listing[]
  pending_confirmation: Listing[]
  partial: boolean
  district_search?: DistrictSearchMeta | null
}

export interface StreamErrorEvent {
  code: string
  message: string
  status: number
  setup_command?: string | null
}

export interface ExternalStreamCallbacks {
  onStarted?: (event: StreamStartedEvent) => void
  onSource?: (event: StreamSourceEvent) => void
}

export type AuthProvider = 'anjuke' | 'beike' | 'lianjia'

export interface AuthSessionStatus {
  session_id: string
  provider: AuthProvider
  label: string
  city: string
  status:
    | 'starting'
    | 'waiting_user'
    | 'completed'
    | 'failed'
    | 'cancelled'
    | 'timeout'
  message: string
  cookie_count: number
  setup_command: string
}

export interface AuthDisconnectResponse {
  provider: AuthProvider
  city: string
  disconnected: boolean
}

export function fetchExternalSources(city?: string, signal?: AbortSignal) {
  const query = city ? `?${new URLSearchParams({ city })}` : ''
  return requestJson<ExternalSourcesResponse>(
    `/api/listings/external/sources${query}`,
    { signal },
  )
}

export function buildExternalSearchQuery(
  filters: ListingFilters,
  options?: ExternalSearchOptions,
) {
  const query = new URLSearchParams({
    city: filters.city,
    max_monthly_rent_cny: String(filters.max_monthly_rent_cny),
    lease_months: String(filters.lease_months),
  })
  if (options?.refresh) query.set('refresh', 'true')
  if (options?.keyword) query.set('keyword', options.keyword)
  if (options?.page && options.page > 1) query.set('page', String(options.page))
  for (const provider of options?.providers ?? [])
    query.append('providers', provider)
  const destination = options?.destination_address?.trim()
  if (destination) query.set('destination_address', destination)
  const targetDistrict = options?.target_district?.trim()
  if (targetDistrict) query.set('target_district', targetDistrict)
  if (options?.skip_district_priority)
    query.set('skip_district_priority', 'true')
  for (const district of options?.effective_districts ?? []) {
    const trimmed = district.trim()
    if (trimmed) query.append('effective_districts', trimmed)
  }
  return query
}

export function fetchExternalListings(
  filters: ListingFilters,
  options?: ExternalSearchOptions,
) {
  const query = buildExternalSearchQuery(filters, options)
  return requestJson<ExternalSearchResult>(
    `/api/listings/external/search?${query}`,
    { signal: options?.signal },
  )
}

export async function streamExternalListings(
  filters: ListingFilters,
  options?: ExternalSearchOptions,
  callbacks?: ExternalStreamCallbacks,
): Promise<ExternalSearchResult> {
  const query = buildExternalSearchQuery(filters, options)
  const response = await fetch(
    `/api/listings/external/search/stream?${query}`,
    {
      headers: { Accept: 'text/event-stream' },
      signal: options?.signal,
    },
  )
  if (response.status === 404 || response.status === 405) {
    return fetchExternalListings(filters, options)
  }
  await requireOk(response)
  const contentType = response.headers.get('Content-Type') ?? ''
  if (contentType.toLowerCase().includes('application/json')) {
    return (await response.json()) as ExternalSearchResult
  }

  for await (const frame of readSseEvents(response, {
    signal: options?.signal,
    invalidContentTypeMessage: '暂时无法接收房源查询进度。',
    onAbort: 'throw',
  })) {
    const payload: unknown = JSON.parse(frame.data)
    if (frame.event === 'started') {
      callbacks?.onStarted?.(payload as StreamStartedEvent)
    } else if (frame.event === 'source') {
      callbacks?.onSource?.(payload as StreamSourceEvent)
    } else if (frame.event === 'completed') {
      return payload as ExternalSearchResult
    } else if (frame.event === 'error') {
      const err = payload as StreamErrorEvent
      throw new ApiError(
        err.message || '暂时无法查询平台房源。',
        err.status,
        err.setup_command ?? undefined,
        err.code || undefined,
      )
    }
  }
  throw new ApiError('房源查询连接中断，请重试。')
}

export function startExternalAuth(provider: AuthProvider, city: string) {
  return requestJson<AuthSessionStatus>('/api/listings/external/auth/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ provider, city }),
  })
}

export function pollExternalAuth(sessionId: string, signal?: AbortSignal) {
  return requestJson<AuthSessionStatus>(
    `/api/listings/external/auth/${encodeURIComponent(sessionId)}`,
    { signal },
  )
}

export function cancelExternalAuth(sessionId: string) {
  return requestJson<AuthSessionStatus>(
    `/api/listings/external/auth/${encodeURIComponent(sessionId)}/cancel`,
    { method: 'POST' },
  )
}

export function disconnectExternalAuth(provider: AuthProvider, city: string) {
  const query = new URLSearchParams({ city })
  return requestJson<AuthDisconnectResponse>(
    `/api/listings/external/auth/${encodeURIComponent(provider)}?${query}`,
    { method: 'DELETE' },
  )
}

export interface ExternalSaveOptions {
  provider?: ExternalProvider
  keyword?: string
  matched_keyword?: string | null
  page?: number
  refresh?: boolean
  workspace_id?: string
}

export function saveExternalListing(
  filters: ListingFilters,
  reference: string,
  options?: ExternalSaveOptions,
) {
  const payload: Record<string, unknown> = {
    ...filters,
    reference,
    ...options,
  }
  if (options && 'matched_keyword' in options) {
    if (options.matched_keyword === undefined) {
      delete payload.matched_keyword
    } else if (options.matched_keyword === null) {
      payload.matched_keyword = null
    } else {
      const trimmed = options.matched_keyword.trim()
      payload.matched_keyword = trimmed || null
    }
  }
  return requestJson<Listing>('/api/listings/external/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function fetchListings(
  filters: ListingFilters | null,
  workspaceId?: string,
): Promise<ListingSearchResult> {
  if (filters) {
    const query = new URLSearchParams({
      city: filters.city,
      max_monthly_rent_cny: String(filters.max_monthly_rent_cny),
      lease_months: String(filters.lease_months),
    })
    if (workspaceId) query.set('workspace_id', workspaceId)
    return requestJson<ListingSearchResult>(`/api/listings/search?${query}`)
  }

  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return {
    matches: await requestJson<Listing[]>(`/api/listings${query}`),
    pending_confirmation: [],
    empty_reason: null,
  }
}

export function createListing(
  data: ListingInput,
  workspaceId?: string,
): Promise<Listing> {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<Listing>(`/api/listings${query}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function compareListings(
  listingIds: string[],
  destination: Place | null,
): Promise<ComparisonResult> {
  return requestJson<ComparisonResult>('/api/listings/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ listing_ids: listingIds, destination }),
  })
}

export function correctListing(
  id: string,
  data: ListingCorrection,
): Promise<Listing> {
  return requestJson<Listing>(`/api/listings/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function deleteListing(
  id: string,
  workspaceId?: string,
): Promise<{ deleted: boolean; id: string }> {
  const query = workspaceId
    ? `?${new URLSearchParams({ workspace_id: workspaceId })}`
    : ''
  return requestJson<{ deleted: boolean; id: string }>(
    `/api/listings/${encodeURIComponent(id)}${query}`,
    {
      method: 'DELETE',
    },
  )
}

export function seedDemoListings(workspaceId: string): Promise<Listing[]> {
  const query = `?${new URLSearchParams({ workspace_id: workspaceId })}`
  return requestJson<Listing[]>(`/api/listings/demo/seed${query}`, {
    method: 'POST',
  })
}

export interface Coordinates {
  lng: number
  lat: number
}

export interface MapListingInput {
  id: string
  title: string
  city: string
  district?: string | null
  address?: string | null
  monthly_rent_cny?: number | null
  source_name?: string | null
}

export interface MapDestinationPoint {
  city: string
  address: string
  coords: Coordinates | null
  precision: 'exact' | 'district_approx' | null
}

export interface MapListingPoint {
  id: string
  title: string
  city: string
  district: string | null
  address: string | null
  monthly_rent_cny: number | null
  source_name: string | null
  coords: Coordinates | null
  precision: 'exact' | 'district_approx' | null
  straight_distance_meters: number | null
  transit_distance_meters: number | null
  duration_seconds: number | null
  commute_status: CommuteStatus
  source: 'demo' | 'amap' | null
}

export interface MapResolveResult {
  mode: 'demo' | 'amap'
  destination: MapDestinationPoint | null
  items: MapListingPoint[]
}

export function resolveListingsMap(
  items: MapListingInput[],
  destination: Place | null,
  signal?: AbortSignal,
): Promise<MapResolveResult> {
  return requestJson<MapResolveResult>('/api/listings/map/resolve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ items, destination }),
    signal,
  })
}

export function formatDistanceLabel(
  meters: number | null | undefined,
  source?: 'demo' | 'amap' | null,
): string {
  if (meters == null || !Number.isFinite(meters)) return ''
  const approx = source === 'demo' ? '约 ' : ''
  if (meters < 1000) return `${approx}${Math.round(meters)} m`
  return `${approx}${(meters / 1000).toFixed(1)} km`
}

export function formatCommuteMinutes(
  seconds: number | null | undefined,
): string {
  if (seconds == null || !Number.isFinite(seconds)) return ''
  const mins = Math.max(1, Math.ceil(seconds / 60))
  return `${mins} 分钟`
}
