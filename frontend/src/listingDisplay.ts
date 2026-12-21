import { formatAmount, type CorrectionField, type Listing } from './listings'

export const sourceLabels: Record<Listing['source_kind'], string> = {
  demo: '演示',
  manual: '手动录入',
  agent: '对话提取',
  external: '平台房源',
}

export const fieldLabels: Record<CorrectionField, string> = {
  monthly_rent_cny: '月租',
  min_lease_months: '最短租期',
  address: '房源地址',
  monthly_management_fee_cny: '每月物业费',
  agency_fee_cny: '一次性中介费',
  deposit_cny: '可退押金',
}

export function formatFieldValue(
  field: CorrectionField,
  value: string | number | null,
) {
  if (typeof value !== 'number') return value ?? '待补充'
  return field === 'min_lease_months'
    ? `${value} 个月`
    : `${formatAmount(value)} 元`
}

export type ListingSort = 'default' | 'rent' | 'area'

export function sortListings(listings: Listing[], sort: ListingSort) {
  if (sort === 'default') return listings
  return [...listings].sort((a, b) =>
    sort === 'rent'
      ? a.monthly_rent_cny - b.monthly_rent_cny
      : (b.area_sqm ?? -1) - (a.area_sqm ?? -1),
  )
}

export function listingFloor(listing: Listing): string | null {
  const floor = listing.external_source?.floor?.trim()
  return floor || null
}

export function cleanListingTags(
  tags?: readonly string[] | null,
  limit?: number,
): string[] {
  if (!tags?.length) return []
  const cleaned = Array.from(
    new Set(tags.map((tag) => tag.trim()).filter(Boolean)),
  )
  return limit !== undefined ? cleaned.slice(0, limit) : cleaned
}
