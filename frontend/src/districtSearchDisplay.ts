import type { ListingSort } from './listingDisplay'
import {
  formatCommuteMinutes,
  formatDistanceLabel,
  type DistrictSearchMeta,
  type DistrictSearchMode,
  type DistrictSortBasis,
  type ExternalSource,
  type Listing,
  type MapListingPoint,
  type MatchTier,
} from './listings'

export type TierBadgeTone = 'direct' | 'company' | 'adjacent' | 'fallback'

export interface TierBadge {
  tier: MatchTier
  label: string
  tone: TierBadgeTone
}

export interface ListingProximityBadge {
  distanceLabel: string | null
  commuteLabel: string | null
  text: string
}

export type DistrictBannerActionKind = 'citywide' | 'restore_district'

export interface DistrictBannerAction {
  kind: DistrictBannerActionKind
  label: string
}

export interface DistrictSearchBanner {
  mode: Exclude<
    DistrictSearchMode,
    'standard' | 'district_confirmation_required'
  >
  scopeText: string
  fallbackNote: string | null
  sortLabel: string
  toggleAction: DistrictBannerAction | null
}

export interface DistrictConfirmationPrompt {
  title: string
  description: string
  availableDistricts: string[]
  skipLabel: string
}

export function shortDistrictLabel(district?: string | null): string {
  const trimmed = district?.trim() ?? ''
  if (!trimmed) return ''
  if (
    trimmed.length > 2 &&
    trimmed.endsWith('区') &&
    !trimmed.endsWith('新区')
  ) {
    return trimmed.slice(0, -1)
  }
  return trimmed
}

export function formatMatchTierBadge(
  source?: Pick<ExternalSource, 'match_tier' | 'match_district'> | null,
): TierBadge | null {
  const tier = source?.match_tier
  if (!tier) return null
  if (tier === 'keyword_direct') {
    return { tier, label: '关键词直达', tone: 'direct' }
  }
  if (tier === 'company_district') {
    return { tier, label: '公司同区', tone: 'company' }
  }
  if (tier === 'adjacent_district') {
    const shortName = shortDistrictLabel(source.match_district)
    return {
      tier,
      label: shortName ? `邻近区·${shortName}` : '邻近区',
      tone: 'adjacent',
    }
  }
  return { tier, label: '同城兜底', tone: 'fallback' }
}

function formatProximityValues(
  distanceMeters?: number | null,
  durationSeconds?: number | null,
  distanceSource?: 'demo' | 'amap' | null,
): { distanceLabel: string | null; commuteLabel: string | null } {
  const hasDistance =
    distanceMeters != null &&
    Number.isFinite(distanceMeters) &&
    distanceMeters >= 0
  const distanceText = hasDistance
    ? formatDistanceLabel(distanceMeters, distanceSource)
    : ''
  const distanceLabel = distanceText ? `距公司 ${distanceText}` : null

  const hasCommute =
    durationSeconds != null &&
    Number.isFinite(durationSeconds) &&
    durationSeconds > 0
  const commuteText = hasCommute ? formatCommuteMinutes(durationSeconds) : ''
  const commuteLabel = commuteText ? `公交 ${commuteText}` : null

  return { distanceLabel, commuteLabel }
}

export function formatListingProximityBadge(
  source?: Pick<
    ExternalSource,
    'distance_meters' | 'transit_duration_seconds'
  > | null,
  mapPoint?: Pick<
    MapListingPoint,
    'straight_distance_meters' | 'duration_seconds' | 'source'
  > | null,
): ListingProximityBadge | null {
  const fromMap = mapPoint
    ? formatProximityValues(
        mapPoint.straight_distance_meters,
        mapPoint.duration_seconds,
        mapPoint.source,
      )
    : null
  const fromSource = source
    ? formatProximityValues(
        source.distance_meters,
        source.transit_duration_seconds,
      )
    : null

  const distanceLabel =
    fromMap?.distanceLabel ?? fromSource?.distanceLabel ?? null
  const commuteLabel = fromMap?.commuteLabel ?? fromSource?.commuteLabel ?? null

  if (!distanceLabel && !commuteLabel) return null
  return {
    distanceLabel,
    commuteLabel,
    text: [distanceLabel, commuteLabel].filter(Boolean).join(' · '),
  }
}

export function formatDistrictSortBasis(
  sortBasis?: DistrictSortBasis | null,
): string {
  if (sortBasis === 'distance_commute') return '按距离与通勤优先排序'
  if (sortBasis === 'district_then_rent')
    return '按公司同区 > 邻近区 > 月租排序'
  if (sortBasis === 'rent') return '按月租从低到高排序'
  return ''
}

export function buildDistrictSearchBanner(
  meta?: DistrictSearchMeta | null,
  manualSort: ListingSort = 'default',
): DistrictSearchBanner | null {
  if (
    !meta ||
    meta.mode === 'standard' ||
    meta.mode === 'district_confirmation_required'
  ) {
    return null
  }

  const sortLabel =
    manualSort === 'rent'
      ? '当前按月租从低到高排序'
      : manualSort === 'area'
        ? '当前按面积从大到小排序'
        : formatDistrictSortBasis(meta.sort_basis)

  const destination = meta.destination_address?.trim() || null
  const company = meta.company_district?.trim() || null

  if (meta.mode === 'district_priority') {
    const adjacent = meta.adjacent_districts
      .map((district) => shortDistrictLabel(district))
      .filter(Boolean)
    let scopeParts = '周边区域'
    if (company && adjacent.length) {
      scopeParts = `${company} + 邻近区（${adjacent.join('、')}）`
    } else if (company) {
      scopeParts = company
    }
    const scopeText = destination
      ? `已按「${destination}」周边优先：${scopeParts}`
      : `已按公司周边优先：${scopeParts}`
    return {
      mode: 'district_priority',
      scopeText,
      fallbackNote: meta.used_city_fallback
        ? '周边房源较少，已补充同城兜底并排在末尾'
        : null,
      sortLabel,
      toggleAction: { kind: 'citywide', label: '切回全城查看' },
    }
  }

  if (meta.mode === 'keyword_direct') {
    if (!destination && !company) return null
    return {
      mode: 'keyword_direct',
      scopeText: destination
        ? `已按关键词直达筛选（参考目的地：${destination}）`
        : '已按关键词直达筛选',
      fallbackNote: null,
      sortLabel,
      toggleAction: null,
    }
  }

  if (meta.mode === 'cross_district_keyword') {
    return {
      mode: 'cross_district_keyword',
      scopeText: company
        ? `已按指定关键词跨区查找（未强制限定公司所在${company}）`
        : '已按指定关键词跨区查找',
      fallbackNote: null,
      sortLabel,
      toggleAction: null,
    }
  }

  return {
    mode: 'citywide_override',
    scopeText: destination
      ? `当前为全城查看（已暂时关闭「${destination}」周边优先）`
      : '当前为全城查看（已暂时关闭公司周边优先）',
    fallbackNote: null,
    sortLabel,
    toggleAction: { kind: 'restore_district', label: '恢复按公司周边优先' },
  }
}

export function buildDistrictConfirmationPrompt(
  meta?: DistrictSearchMeta | null,
): DistrictConfirmationPrompt | null {
  if (!meta || meta.mode !== 'district_confirmation_required') return null
  const destination = meta.destination_address?.trim() || null
  return {
    title: '补充公司所在行政区',
    description: destination
      ? `暂未识别「${destination}」所属行政区，选择后将按公司所在区与邻近区优先查找；也可先不限区直接同城查找。`
      : '暂未识别通勤目的地所属行政区，选择后将按公司所在区与邻近区优先查找；也可先不限区直接同城查找。',
    availableDistricts: meta.available_districts
      .map((item) => item.trim())
      .filter(Boolean),
    skipLabel: '暂不限区，直接同城查找',
  }
}

export function resolveSaveMatchedKeyword(
  listing: Pick<Listing, 'external_source'>,
): { matched_keyword?: string | null } {
  const source = listing.external_source
  if (!source) return {}
  const keyword = source.matched_keyword?.trim()
  if (keyword) return { matched_keyword: keyword }
  if (source.match_tier === 'city_fallback') return { matched_keyword: null }
  return {}
}

export function effectiveWorkspaceDestination(
  searchCity: string,
  workspaceCity?: string | null,
  workspaceDestination?: string | null,
): string | null {
  const destination = workspaceDestination?.trim()
  if (!destination) return null
  const trimmedWorkspaceCity = workspaceCity?.trim()
  const trimmedSearchCity = searchCity.trim()
  if (
    trimmedWorkspaceCity &&
    trimmedSearchCity &&
    trimmedWorkspaceCity !== trimmedSearchCity
  ) {
    return null
  }
  return destination
}

export function shouldSyncWorkspaceDestinationChange(
  prevDestination: string | null | undefined,
  nextDestination: string | null | undefined,
  hasUserSearched: boolean,
): boolean {
  if (hasUserSearched) return false
  const prev = prevDestination?.trim() || null
  const next = nextDestination?.trim() || null
  return next !== prev
}
