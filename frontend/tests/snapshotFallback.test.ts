import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  createSnapshotLookup,
  isSnapshotFallback,
  snapshotFallbackMessage,
  type Listing,
} from '../src/listings'

function makeListing(
  externalOverrides: Partial<NonNullable<Listing['external_source']>> | null,
  overrides: Partial<Listing> = {},
): Listing {
  return {
    id: 'listing-1',
    title: '绿城桂语听澜一居',
    city: '上海',
    district: '普陀',
    layout: '1室1厅',
    area_sqm: 35,
    monthly_rent_cny: 1950,
    min_lease_months: 6,
    source_note: null,
    address: '普陀区光复西路',
    monthly_management_fee_cny: null,
    agency_fee_cny: null,
    deposit_cny: null,
    source_kind: 'external',
    source_name: '安居客',
    snapshot_date: '2026-12-07',
    confirmed_fields: {},
    rent_quote_conflict: false,
    external_source:
      externalOverrides === null
        ? null
        : {
            provider: 'anjuke',
            reference: 'ref-1',
            url: 'https://sh.zu.anjuke.com/fangyuan/ref-1',
            queried_at: '2026-12-07T04:53:56Z',
            rent_from_cny: 1950,
            rent_to_cny: 1950,
            photo_url: null,
            ...externalOverrides,
          },
    ...overrides,
  }
}

describe('snapshot fallback helpers', () => {
  it('detects snapshot_fallback only when explicitly true on external_source', () => {
    assert.equal(isSnapshotFallback(makeListing(null)), false)
    assert.equal(isSnapshotFallback(makeListing({})), false)
    assert.equal(
      isSnapshotFallback(makeListing({ snapshot_fallback: false })),
      false,
    )
    assert.equal(
      isSnapshotFallback(makeListing({ snapshot_fallback: true })),
      true,
    )
  })

  it('builds a transparent caveat message with snapshot date and availability warning', () => {
    const fallbackListing = makeListing({ snapshot_fallback: true })
    const message = snapshotFallbackMessage(fallbackListing)
    assert.match(message, /2026-12-07/)
    assert.match(message, /实时核验未命中/)
    assert.match(message, /在租状态/)

    assert.equal(snapshotFallbackMessage(makeListing({})), '')
  })

  it('shows the saved snapshot date on the original platform result only for the same provider and reference', () => {
    const saved = makeListing({ snapshot_fallback: true }, { id: 'candidate' })
    const original = makeListing(
      {},
      { id: 'offer', snapshot_date: '2026-12-06' },
    )
    const warning = createSnapshotLookup([saved])
    assert.match(warning('candidate'), /2026-12-07.*实时核验未命中/)
    assert.match(
      warning(original),
      /2026-12-07.*实时核验未命中.*联系前请先核实在租状态/,
    )
    assert.equal(warning(makeListing({ reference: 'other' })), '')
    assert.equal(warning(makeListing({ provider: 'beike' })), '')
  })
})
