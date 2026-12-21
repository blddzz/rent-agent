import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  buildDistrictConfirmationPrompt,
  buildDistrictSearchBanner,
  effectiveWorkspaceDestination,
  formatDistrictSortBasis,
  formatListingProximityBadge,
  formatMatchTierBadge,
  resolveSaveMatchedKeyword,
  shortDistrictLabel,
  shouldSyncWorkspaceDestinationChange,
} from '../src/districtSearchDisplay'
import type {
  DistrictSearchMeta,
  ExternalSource,
  MapListingPoint,
} from '../src/listings'

const SNAKE_CASE_CODE = /\b[a-z]+_[a-z_]+\b/

function assertNoInternalLeakage(text: string) {
  assert.equal(
    SNAKE_CASE_CODE.test(text),
    false,
    `Expected no snake_case internal code in user-facing copy: "${text}"`,
  )
}

function makeSource(overrides: Partial<ExternalSource> = {}): ExternalSource {
  return {
    provider: 'wellcee',
    reference: 'ref-1',
    url: 'https://example.com/1',
    queried_at: '2026-12-09T10:00:00+08:00',
    rent_from_cny: 4200,
    rent_to_cny: 4200,
    photo_url: null,
    ...overrides,
  }
}

describe('districtSearchDisplay pure display helpers', () => {
  it('formats short district labels without breaking 新区 or short names', () => {
    assert.equal(shortDistrictLabel('长宁区'), '长宁')
    assert.equal(shortDistrictLabel('石景山区'), '石景山')
    assert.equal(shortDistrictLabel('浦东新区'), '浦东新区')
    assert.equal(shortDistrictLabel('高新区'), '高新区')
    assert.equal(shortDistrictLabel('新区'), '新区')
    assert.equal(shortDistrictLabel('  '), '')
    assert.equal(shortDistrictLabel(null), '')
  })

  it('formats per-listing tier badges for all match tiers', () => {
    assert.deepEqual(
      formatMatchTierBadge(makeSource({ match_tier: 'keyword_direct' })),
      { tier: 'keyword_direct', label: '关键词直达', tone: 'direct' },
    )
    assert.deepEqual(
      formatMatchTierBadge(
        makeSource({
          match_tier: 'company_district',
          match_district: '普陀区',
        }),
      ),
      { tier: 'company_district', label: '公司同区', tone: 'company' },
    )
    assert.deepEqual(
      formatMatchTierBadge(
        makeSource({
          match_tier: 'adjacent_district',
          match_district: '长宁区',
        }),
      ),
      { tier: 'adjacent_district', label: '邻近区·长宁', tone: 'adjacent' },
    )
    assert.deepEqual(
      formatMatchTierBadge(
        makeSource({
          match_tier: 'adjacent_district',
          match_district: '浦东新区',
        }),
      ),
      {
        tier: 'adjacent_district',
        label: '邻近区·浦东新区',
        tone: 'adjacent',
      },
    )
    assert.deepEqual(
      formatMatchTierBadge(makeSource({ match_tier: 'adjacent_district' })),
      { tier: 'adjacent_district', label: '邻近区', tone: 'adjacent' },
    )
    assert.deepEqual(
      formatMatchTierBadge(makeSource({ match_tier: 'city_fallback' })),
      { tier: 'city_fallback', label: '同城兜底', tone: 'fallback' },
    )
    assert.equal(formatMatchTierBadge(makeSource()), null)
    assert.equal(formatMatchTierBadge(null), null)
  })

  it('formats real distance and commute measurements without fabricating or leaking status codes', () => {
    const both = formatListingProximityBadge(
      makeSource({
        distance_meters: 2340,
        transit_duration_seconds: 1500,
        commute_status: 'estimated',
        coord_precision: 'exact',
      }),
    )
    assert.deepEqual(both, {
      distanceLabel: '距公司 2.3 km',
      commuteLabel: '公交 25 分钟',
      text: '距公司 2.3 km · 公交 25 分钟',
    })
    assertNoInternalLeakage(both.text)

    const distanceOnly = formatListingProximityBadge(
      makeSource({
        distance_meters: 850,
        commute_status: 'route_not_found',
        coord_precision: 'exact',
      }),
    )
    assert.deepEqual(distanceOnly, {
      distanceLabel: '距公司 850 m',
      commuteLabel: null,
      text: '距公司 850 m',
    })
    assertNoInternalLeakage(distanceOnly.text)

    const commuteOnly = formatListingProximityBadge(
      makeSource({
        transit_duration_seconds: 910,
        commute_status: 'estimated',
      }),
    )
    assert.deepEqual(commuteOnly, {
      distanceLabel: null,
      commuteLabel: '公交 16 分钟',
      text: '公交 16 分钟',
    })

    const missing = formatListingProximityBadge(
      makeSource({
        commute_status: 'origin_not_found',
        coord_precision: 'district_approx',
      }),
    )
    assert.equal(missing, null)
  })

  it('unifies mapPoint and externalSource proximity badges with identical copy', () => {
    const mapPoint: Pick<
      MapListingPoint,
      'straight_distance_meters' | 'duration_seconds' | 'source'
    > = {
      straight_distance_meters: 2340,
      duration_seconds: 1500,
      source: 'amap',
    }
    const fromMapOnly = formatListingProximityBadge(null, mapPoint)
    const fromSourceOnly = formatListingProximityBadge(
      makeSource({
        distance_meters: 2340,
        transit_duration_seconds: 1500,
      }),
    )
    assert.deepEqual(fromMapOnly, fromSourceOnly)
    assert.deepEqual(fromMapOnly, {
      distanceLabel: '距公司 2.3 km',
      commuteLabel: '公交 25 分钟',
      text: '距公司 2.3 km · 公交 25 分钟',
    })

    const merged = formatListingProximityBadge(
      makeSource({
        distance_meters: 3100,
        transit_duration_seconds: 1800,
      }),
      {
        straight_distance_meters: 1200,
        duration_seconds: null,
        source: 'demo',
      },
    )
    assert.deepEqual(merged, {
      distanceLabel: '距公司 约 1.2 km',
      commuteLabel: '公交 30 分钟',
      text: '距公司 约 1.2 km · 公交 30 分钟',
    })
  })

  it('formats human-readable sort basis labels with zero snake_case leakage', () => {
    const labels = [
      formatDistrictSortBasis('distance_commute'),
      formatDistrictSortBasis('district_then_rent'),
      formatDistrictSortBasis('rent'),
    ]
    assert.deepEqual(labels, [
      '按距离与通勤优先排序',
      '按公司同区 > 邻近区 > 月租排序',
      '按月租从低到高排序',
    ])
    for (const label of labels) assertNoInternalLeakage(label)
    assert.equal(formatDistrictSortBasis(null), '')
  })

  it('builds transparent tier banner copy across modes and respects manual sort override', () => {
    const priorityMeta: DistrictSearchMeta = {
      mode: 'district_priority',
      destination_address: '普陀区新国脉大厦',
      company_district: '普陀区',
      adjacent_districts: ['长宁区', '静安区'],
      used_city_fallback: true,
      sort_basis: 'distance_commute',
      available_districts: [],
      effective_districts: ['普陀区', '长宁区', '静安区'],
    }
    const banner = buildDistrictSearchBanner(priorityMeta)
    assert.ok(banner)
    assert.equal(banner.mode, 'district_priority')
    assert.ok(banner.scopeText.includes('普陀区新国脉大厦'))
    assert.ok(banner.scopeText.includes('普陀区'))
    assert.ok(banner.scopeText.includes('长宁、静安'))
    assert.ok(banner.fallbackNote && banner.fallbackNote.includes('同城兜底'))
    assert.equal(banner.sortLabel, '按距离与通勤优先排序')
    assert.deepEqual(banner.toggleAction, {
      kind: 'citywide',
      label: '切回全城查看',
    })
    assertNoInternalLeakage(
      `${banner.scopeText} ${banner.fallbackNote ?? ''} ${banner.sortLabel}`,
    )

    const manualRentBanner = buildDistrictSearchBanner(priorityMeta, 'rent')
    assert.equal(manualRentBanner?.sortLabel, '当前按月租从低到高排序')

    const manualAreaBanner = buildDistrictSearchBanner(priorityMeta, 'area')
    assert.equal(manualAreaBanner?.sortLabel, '当前按面积从大到小排序')

    const citywideMeta: DistrictSearchMeta = {
      mode: 'citywide_override',
      destination_address: '普陀区新国脉大厦',
      company_district: null,
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'rent',
      available_districts: [],
      effective_districts: [],
    }
    const citywideBanner = buildDistrictSearchBanner(citywideMeta)
    assert.ok(citywideBanner)
    assert.deepEqual(citywideBanner.toggleAction, {
      kind: 'restore_district',
      label: '恢复按公司周边优先',
    })
    assertNoInternalLeakage(
      `${citywideBanner.scopeText} ${citywideBanner.sortLabel}`,
    )

    const crossDistrictMeta: DistrictSearchMeta = {
      mode: 'cross_district_keyword',
      destination_address: '普陀区新国脉大厦',
      company_district: '普陀区',
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'rent',
      available_districts: [],
      effective_districts: [],
    }
    const crossBanner = buildDistrictSearchBanner(crossDistrictMeta)
    assert.ok(crossBanner)
    assert.equal(crossBanner.toggleAction, null)
    assert.ok(crossBanner.scopeText.includes('普陀区'))
    assertNoInternalLeakage(`${crossBanner.scopeText} ${crossBanner.sortLabel}`)

    const keywordDirectMeta: DistrictSearchMeta = {
      mode: 'keyword_direct',
      destination_address: '普陀区新国脉大厦',
      company_district: '普陀区',
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'distance_commute',
      available_districts: [],
      effective_districts: [],
    }
    const keywordBanner = buildDistrictSearchBanner(keywordDirectMeta)
    assert.ok(keywordBanner)
    assert.equal(keywordBanner.toggleAction, null)
    assert.ok(keywordBanner.scopeText.includes('关键词直达'))
    assertNoInternalLeakage(
      `${keywordBanner.scopeText} ${keywordBanner.sortLabel}`,
    )

    assert.equal(
      buildDistrictSearchBanner({
        ...citywideMeta,
        mode: 'standard',
      }),
      null,
    )
    assert.equal(
      buildDistrictSearchBanner({
        ...citywideMeta,
        mode: 'district_confirmation_required',
      }),
      null,
    )
  })

  it('builds confirmation prompt only for district_confirmation_required mode', () => {
    const prompt = buildDistrictConfirmationPrompt({
      mode: 'district_confirmation_required',
      destination_address: '神秘研发中心',
      company_district: null,
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'rent',
      available_districts: ['黄浦区', '普陀区', '  '],
      effective_districts: [],
    })
    assert.ok(prompt)
    assert.equal(prompt.title, '补充公司所在行政区')
    assert.ok(prompt.description.includes('神秘研发中心'))
    assert.deepEqual(prompt.availableDistricts, ['黄浦区', '普陀区'])
    assert.equal(prompt.skipLabel, '暂不限区，直接同城查找')
    assertNoInternalLeakage(`${prompt.title} ${prompt.description}`)

    assert.equal(
      buildDistrictConfirmationPrompt({
        mode: 'district_priority',
        destination_address: '普陀区新国脉大厦',
        company_district: '普陀区',
        adjacent_districts: [],
        used_city_fallback: false,
        sort_basis: 'rent',
        available_districts: [],
        effective_districts: ['普陀区'],
      }),
      null,
    )
  })

  it('resolves save matched_keyword payload including explicit null for city_fallback', () => {
    assert.deepEqual(
      resolveSaveMatchedKeyword({
        external_source: makeSource({
          match_tier: 'company_district',
          matched_keyword: ' 普陀区 ',
        }),
      }),
      { matched_keyword: '普陀区' },
    )

    const fallbackPayload = resolveSaveMatchedKeyword({
      external_source: makeSource({
        match_tier: 'city_fallback',
      }),
    })
    assert.ok(
      Object.prototype.hasOwnProperty.call(fallbackPayload, 'matched_keyword'),
    )
    assert.equal(fallbackPayload.matched_keyword, null)

    const standardPayload = resolveSaveMatchedKeyword({
      external_source: makeSource(),
    })
    assert.equal(
      Object.prototype.hasOwnProperty.call(standardPayload, 'matched_keyword'),
      false,
    )
    assert.deepEqual(resolveSaveMatchedKeyword({ external_source: null }), {})
  })

  it('computes effective workspace destination only when search city matches workspace city', () => {
    assert.equal(
      effectiveWorkspaceDestination('上海', '上海', '  普陀区新国脉大厦  '),
      '普陀区新国脉大厦',
    )
    assert.equal(
      effectiveWorkspaceDestination('杭州', '上海', '普陀区新国脉大厦'),
      null,
    )
    assert.equal(
      effectiveWorkspaceDestination('上海', null, '普陀区新国脉大厦'),
      '普陀区新国脉大厦',
    )
    assert.equal(effectiveWorkspaceDestination('上海', '上海', '   '), null)
  })

  it('syncs workspaceDestination changes only when user has not manually searched', () => {
    assert.equal(
      shouldSyncWorkspaceDestinationChange('老地址', '普陀区新国脉大厦', false),
      true,
    )
    assert.equal(
      shouldSyncWorkspaceDestinationChange(null, '普陀区新国脉大厦', false),
      true,
    )
    assert.equal(
      shouldSyncWorkspaceDestinationChange('普陀区新国脉大厦', null, false),
      true,
    )
    assert.equal(
      shouldSyncWorkspaceDestinationChange(
        ' 普陀区新国脉大厦 ',
        '普陀区新国脉大厦',
        false,
      ),
      false,
    )
    assert.equal(
      shouldSyncWorkspaceDestinationChange('老地址', '普陀区新国脉大厦', true),
      false,
    )
  })
})
