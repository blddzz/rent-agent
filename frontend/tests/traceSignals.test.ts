import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  buildContextMeterState,
  computeContextBudgetUsage,
  extractActiveTemporaryCriteria,
  extractEffectiveCriteria,
  extractExternalMatches,
  extractFollowupError,
  extractListingPreview,
  extractPendingAction,
  extractSearchResult,
  extractTraceStepSummary,
  extractViewingDraft,
  followupErrorMessage,
  formatCompactTokens,
  formatCriteriaTags,
  formatTokenCount,
  formatToolName,
  formatTraceCacheMetrics,
  formatTraceContextMetrics,
  formatTraceStepChain,
  formatTraceToolLabel,
  getContextWatermarkTone,
  hasWorkspaceSynced,
  isDirectReplyTurn,
  parseDistrictSearchMeta,
  resolveSessionEffectiveCriteria,
  shouldShowTraceTimeline,
  type AgentSession,
  type ContextMetrics,
  type Turn,
} from '../src/agent'
import type { AgentConfig } from '../src/integrations'
import {
  buildDistrictSearchBanner,
  formatListingProximityBadge,
  formatMatchTierBadge,
  resolveSaveMatchedKeyword,
} from '../src/districtSearchDisplay'

function makeBaseTurn(
  result: Record<string, unknown>,
  tool = 'search_external_listings',
): Turn {
  return {
    id: 10,
    text: '上海 2000 以内 普陀区新国脉大厦附近',
    reply: '已检索到平台房源',
    mode: 'model',
    trace: {
      tool,
      status: 'ok',
      arguments: { city: '上海', keyword: '普陀区 新国脉大厦' },
      result,
    },
    metrics: {
      load_ms: 8,
      sql_queries: 3,
      estimated_input_tokens: 1200,
      output_reserved: 1200,
      trimmed_tools: 0,
      summarized_turns: 0,
    },
  }
}

describe('agent.ts trace signals', () => {
  it('extracts followup_error code and maps it to a readable Chinese notice', () => {
    const turn = makeBaseTurn({ followup_error: 'context_budget_exceeded' })
    assert.equal(extractFollowupError(turn), 'context_budget_exceeded')
    assert.match(followupErrorMessage('context_budget_exceeded'), /上下文/)
    assert.match(followupErrorMessage('model_unavailable'), /模型/)
    assert.match(
      followupErrorMessage('invalid_model_tool_call'),
      /工具调用|汇总/,
    )
    assert.equal(extractFollowupError(makeBaseTurn({})), null)
  })

  it('detects workspace_synced on top-level trace result or step result', () => {
    assert.equal(
      hasWorkspaceSynced(makeBaseTurn({ workspace_synced: true })),
      true,
    )
    assert.equal(
      hasWorkspaceSynced(makeBaseTurn({ workspace_synced: false })),
      false,
    )

    const multiStepTurn = makeBaseTurn({})
    multiStepTurn.trace.steps = [
      {
        tool: 'search_external_listings',
        arguments: {},
        status: 'ok',
        result: { workspace_synced: true },
      },
    ]
    assert.equal(hasWorkspaceSynced(multiStepTurn), true)
  })

  it('propagates keyword_fallback on extractExternalMatches', () => {
    const turn = makeBaseTurn({
      keyword_fallback: true,
      external_matches: [
        {
          id: 'ext-1',
          title: '黄浦短租单间',
          city: '上海',
          district: '黄浦',
          monthly_rent_cny: 1100,
          source_kind: 'external',
          source_name: '安居客',
          external_source: {
            provider: 'anjuke',
            reference: '4821878358860811',
            url: 'https://sh.zu.anjuke.com/fangyuan/4821878358860811',
            queried_at: '2026-12-07T04:53:56Z',
          },
        },
      ],
      source_statuses: [],
    })

    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.equal(extracted.keywordFallback, true)
    assert.equal(extracted.districtSearch, null)
    assert.equal(extracted.searchArgs.keyword, '普陀区 新国脉大厦')
  })

  it('identifies single-step respond_to_user as a direct reply turn', () => {
    const directTurn = makeBaseTurn({}, 'respond_to_user')
    directTurn.trace.steps = [
      {
        tool: 'respond_to_user',
        arguments: { message: '这三套里第一套通勤最短。' },
        status: 'ok',
        result: {},
      },
    ]
    assert.equal(isDirectReplyTurn(directTurn), true)

    const directNoSteps = makeBaseTurn({}, 'respond_to_user')
    assert.equal(isDirectReplyTurn(directNoSteps), true)

    const multiStepTurn = makeBaseTurn({}, 'compare_listings')
    multiStepTurn.trace.steps = [
      {
        tool: 'compare_listings',
        arguments: {},
        status: 'ok',
        result: {},
      },
      {
        tool: 'respond_to_user',
        arguments: { message: '比较完成。' },
        status: 'ok',
        result: {},
      },
    ]
    assert.equal(isDirectReplyTurn(multiStepTurn), false)
    assert.equal(isDirectReplyTurn(makeBaseTurn({}, 'search_listings')), false)
  })

  it('extracts pending_action when followed by a trailing respond_to_user step', () => {
    const pendingAction = {
      id: 'act-batch-1',
      session_id: 'sess-1',
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '批量保存平台房源到候选',
      summary: '将《A》等 2 套房源保存到当前工作区候选列表',
      preview: { 房源数量: 2, 房源列表: ['A', 'B'] },
      status: 'pending',
      created_at: '2026-12-08T12:00:00Z',
    }
    const turn = makeBaseTurn(
      { pending_action: pendingAction },
      'save_external_candidate',
    )
    turn.trace.status = 'needs_input'
    turn.trace.steps = [
      {
        tool: 'compare_listings',
        arguments: {},
        status: 'ok',
        result: {},
      },
      {
        tool: 'save_external_candidate',
        arguments: { listing_refs: ['ext-1', 'ext-2'] },
        status: 'needs_input',
        result: { pending_action: pendingAction },
      },
      {
        tool: 'respond_to_user',
        arguments: { message: '我推荐这两套，请确认下方审批卡片。' },
        status: 'ok',
        result: {},
      },
    ]

    const extracted = extractPendingAction(turn)
    assert.ok(extracted)
    assert.equal(extracted.id, 'act-batch-1')
    assert.deepEqual(extracted.preview['房源列表'], ['A', 'B'])
  })

  it('preserves snapshot_fallback flag on parsed external listings', () => {
    const turn = makeBaseTurn({
      external_matches: [
        {
          id: 'ext-snap-1',
          title: '绿城桂语听澜一居',
          city: '上海',
          monthly_rent_cny: 1950,
          source_kind: 'external',
          source_name: '安居客',
          snapshot_date: '2026-12-07',
          external_source: {
            provider: 'anjuke',
            reference: 'ref-snap-1',
            url: 'https://sh.zu.anjuke.com/fangyuan/ref-snap-1',
            queried_at: '2026-12-07T04:53:56Z',
            snapshot_fallback: true,
          },
        },
      ],
      source_statuses: [],
    })
    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.equal(
      extracted.matches[0]?.listing.external_source?.snapshot_fallback,
      true,
    )
    assert.equal(extracted.districtSearch, null)
  })

  it('parses trace.result.district_search, extended search_args, and per-listing tier/proximity metadata', () => {
    const turn = makeBaseTurn({
      search_args: {
        city: '上海',
        max_monthly_rent_cny: 5000,
        lease_months: 6,
        providers: ['anjuke', 'beike', 'unknown_provider'],
        keyword: null,
        destination_address: '普陀区新国脉大厦',
        target_district: '普陀区',
        skip_district_priority: false,
        target_count: 6,
      },
      district_search: {
        mode: 'district_priority',
        destination_address: '普陀区新国脉大厦',
        company_district: '普陀区',
        adjacent_districts: ['长宁区', '静安区'],
        used_city_fallback: true,
        sort_basis: 'distance_commute',
        available_districts: [],
        effective_districts: ['普陀区', '长宁区', '静安区'],
      },
      external_matches: [
        {
          id: 'ext-company-1',
          title: '普陀真如地铁口精装一居',
          city: '上海',
          district: '普陀区',
          monthly_rent_cny: 4300,
          source_kind: 'external',
          source_name: '安居客',
          external_source: {
            provider: 'anjuke',
            reference: 'ref-company-1',
            url: 'https://sh.zu.anjuke.com/fangyuan/ref-company-1',
            queried_at: '2026-12-09T10:00:00+08:00',
            match_tier: 'company_district',
            match_district: '普陀区',
            matched_keyword: '普陀区',
            distance_meters: 1520,
            transit_duration_seconds: 1080,
            commute_status: 'estimated',
            coord_precision: 'exact',
          },
        },
        {
          id: 'ext-adj-1',
          title: '长宁中山公园近地铁整租',
          city: '上海',
          district: '长宁区',
          monthly_rent_cny: 4700,
          source_kind: 'external',
          source_name: '贝壳找房',
          external_source: {
            provider: 'beike',
            reference: 'ref-adj-1',
            url: 'https://sh.zu.ke.com/zufang/ref-adj-1.html',
            queried_at: '2026-12-09T10:00:00+08:00',
            match_tier: 'adjacent_district',
            match_district: '长宁区',
            matched_keyword: '长宁区',
            distance_meters: 2800,
            transit_duration_seconds: 1560,
            commute_status: 'estimated',
            coord_precision: 'district_approx',
          },
        },
        {
          id: 'ext-fallback-1',
          title: '浦东张江合租朝南主卧',
          city: '上海',
          district: '浦东新区',
          monthly_rent_cny: 3200,
          source_kind: 'external',
          source_name: '安居客',
          external_source: {
            provider: 'anjuke',
            reference: 'ref-fallback-1',
            url: 'https://sh.zu.anjuke.com/fangyuan/ref-fallback-1',
            queried_at: '2026-12-09T10:00:00+08:00',
            match_tier: 'city_fallback',
            match_district: '浦东新区',
          },
        },
      ],
      source_statuses: [],
    })
    // Simulate a merged multi-step trace where top-level arguments belong to another step
    turn.trace.arguments = { listing_ids: ['ext-company-1'] }

    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.deepEqual(extracted.districtSearch, {
      mode: 'district_priority',
      destination_address: '普陀区新国脉大厦',
      company_district: '普陀区',
      adjacent_districts: ['长宁区', '静安区'],
      used_city_fallback: true,
      sort_basis: 'distance_commute',
      available_districts: [],
      effective_districts: ['普陀区', '长宁区', '静安区'],
    })
    assert.deepEqual(extracted.searchArgs, {
      city: '上海',
      max_monthly_rent_cny: 5000,
      lease_months: 6,
      destination_address: '普陀区新国脉大厦',
      target_district: '普陀区',
      skip_district_priority: false,
    })

    const [companyItem, adjItem, fallbackItem] = extracted.matches
    assert.ok(companyItem && adjItem && fallbackItem)
    assert.equal(
      companyItem.listing.external_source?.match_tier,
      'company_district',
    )
    assert.equal(companyItem.listing.external_source?.match_district, '普陀区')
    assert.equal(companyItem.listing.external_source?.matched_keyword, '普陀区')
    assert.equal(companyItem.listing.external_source?.distance_meters, 1520)
    assert.equal(
      companyItem.listing.external_source?.transit_duration_seconds,
      1080,
    )
    assert.equal(
      companyItem.listing.external_source?.commute_status,
      'estimated',
    )
    assert.equal(companyItem.listing.external_source?.coord_precision, 'exact')

    // Integration with shared districtSearchDisplay helpers
    const banner = buildDistrictSearchBanner(extracted.districtSearch)
    assert.ok(banner)
    assert.ok(banner.scopeText.includes('普陀区新国脉大厦'))
    assert.ok(banner.scopeText.includes('长宁、静安'))
    assert.ok(banner.fallbackNote?.includes('同城兜底'))
    assert.equal(banner.sortLabel, '按距离与通勤优先排序')

    assert.deepEqual(
      formatMatchTierBadge(companyItem.listing.external_source),
      { tier: 'company_district', label: '公司同区', tone: 'company' },
    )
    assert.deepEqual(formatMatchTierBadge(adjItem.listing.external_source), {
      tier: 'adjacent_district',
      label: '邻近区·长宁',
      tone: 'adjacent',
    })
    assert.deepEqual(
      formatMatchTierBadge(fallbackItem.listing.external_source),
      { tier: 'city_fallback', label: '同城兜底', tone: 'fallback' },
    )

    const companyProximity = formatListingProximityBadge(
      companyItem.listing.external_source,
    )
    assert.deepEqual(companyProximity, {
      distanceLabel: '距公司 1.5 km',
      commuteLabel: '公交 18 分钟',
      text: '距公司 1.5 km · 公交 18 分钟',
    })
    const adjProximity = formatListingProximityBadge(
      adjItem.listing.external_source,
    )
    assert.deepEqual(adjProximity, {
      distanceLabel: '距公司 2.8 km',
      commuteLabel: '公交 26 分钟',
      text: '距公司 2.8 km · 公交 26 分钟',
    })

    // Save payload matched_keyword resolution (including explicit null for city_fallback)
    assert.deepEqual(resolveSaveMatchedKeyword(companyItem.listing), {
      matched_keyword: '普陀区',
    })
    assert.deepEqual(resolveSaveMatchedKeyword(adjItem.listing), {
      matched_keyword: '长宁区',
    })
    const fallbackSavePayload = resolveSaveMatchedKeyword(fallbackItem.listing)
    assert.ok(
      Object.prototype.hasOwnProperty.call(
        fallbackSavePayload,
        'matched_keyword',
      ),
    )
    assert.equal(fallbackSavePayload.matched_keyword, null)
  })

  it('safely ignores malformed tier/proximity fields and invalid district_search payloads', () => {
    assert.equal(parseDistrictSearchMeta(null), null)
    assert.equal(parseDistrictSearchMeta({ mode: 'bogus_mode' }), null)

    const turn = makeBaseTurn({
      district_search: { mode: 'unknown_mode' },
      external_matches: [
        {
          id: 'ext-bad-fields',
          title: '徐汇一居',
          city: '上海',
          monthly_rent_cny: 4200,
          source_kind: 'external',
          source_name: 'Wellcee',
          external_source: {
            provider: 'wellcee',
            reference: 'ref-bad-1',
            url: 'https://www.wellcee.com/rent-apartment/ref-bad-1',
            queried_at: '2026-12-09T10:00:00+08:00',
            match_tier: 'invalid_tier',
            match_district: '   ',
            matched_keyword: '',
            distance_meters: -10,
            transit_duration_seconds: Number.NaN,
            commute_status: 'unknown_status',
            coord_precision: 'approx_bad',
          },
        },
      ],
      source_statuses: [],
    })

    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.equal(extracted.districtSearch, null)
    const ext = extracted.matches[0]?.listing.external_source
    assert.ok(ext)
    assert.equal(ext.match_tier, undefined)
    assert.equal(ext.match_district, undefined)
    assert.equal(ext.matched_keyword, undefined)
    assert.equal(ext.distance_meters, undefined)
    assert.equal(ext.transit_duration_seconds, undefined)
    assert.equal(ext.commute_status, undefined)
    assert.equal(ext.coord_precision, undefined)
    assert.equal(formatMatchTierBadge(ext), null)
    assert.equal(formatListingProximityBadge(ext), null)
    assert.deepEqual(
      resolveSaveMatchedKeyword(extracted.matches[0]!.listing),
      {},
    )
  })

  it('handles needs_input district_confirmation_required turns gracefully without rendering empty cards', () => {
    const rawDistrictSearch = {
      mode: 'district_confirmation_required',
      destination_address: '神秘研发中心',
      company_district: null,
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'rent',
      available_districts: ['黄浦区', '普陀区', '长宁区'],
      effective_districts: [],
    }
    const turn = makeBaseTurn({
      search_args: {
        city: '上海',
        max_monthly_rent_cny: 5000,
        lease_months: 6,
        providers: null,
        keyword: null,
        destination_address: '神秘研发中心',
        target_district: null,
        skip_district_priority: false,
        target_count: 6,
      },
      district_search: rawDistrictSearch,
      missing: ['destination_district'],
      external_matches: [],
      ids: [],
      source_statuses: [],
      code: null,
      keyword: null,
    })
    turn.trace.status = 'needs_input'

    assert.equal(extractExternalMatches(turn), null)
    const parsedMeta = parseDistrictSearchMeta(rawDistrictSearch)
    assert.ok(parsedMeta)
    assert.equal(parsedMeta.mode, 'district_confirmation_required')
    assert.deepEqual(parsedMeta.available_districts, [
      '黄浦区',
      '普陀区',
      '长宁区',
    ])
    assert.equal(buildDistrictSearchBanner(parsedMeta), null)
  })

  it('supports keyword_direct tier badges and citywide_override banners from extracted turns', () => {
    const turn = makeBaseTurn({
      search_args: {
        city: '上海',
        max_monthly_rent_cny: 5000,
        lease_months: 6,
        keyword: '新国脉大厦',
        destination_address: '普陀区新国脉大厦',
        skip_district_priority: false,
      },
      district_search: {
        mode: 'keyword_direct',
        destination_address: '普陀区新国脉大厦',
        company_district: '普陀区',
        adjacent_districts: [],
        used_city_fallback: false,
        sort_basis: 'distance_commute',
        available_districts: [],
        effective_districts: ['普陀区'],
      },
      external_matches: [
        {
          id: 'ext-direct-1',
          title: '新国脉大厦步行直达公寓',
          city: '上海',
          district: '普陀区',
          monthly_rent_cny: 4600,
          source_kind: 'external',
          source_name: '龙湖冠寓',
          external_source: {
            provider: 'guanyu',
            reference: 'gy-direct-1',
            url: 'https://www.iguanyu.com/sh/gy-direct-1',
            queried_at: '2026-12-09T10:00:00+08:00',
            match_tier: 'keyword_direct',
            match_district: '普陀区',
            matched_keyword: '新国脉大厦',
            distance_meters: 420,
          },
        },
      ],
      source_statuses: [],
    })

    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    const banner = buildDistrictSearchBanner(extracted.districtSearch)
    assert.ok(banner)
    assert.equal(banner.mode, 'keyword_direct')
    assert.ok(banner.scopeText.includes('关键词直达'))

    const directItem = extracted.matches[0]
    assert.ok(directItem)
    assert.deepEqual(formatMatchTierBadge(directItem.listing.external_source), {
      tier: 'keyword_direct',
      label: '关键词直达',
      tone: 'direct',
    })
    assert.deepEqual(resolveSaveMatchedKeyword(directItem.listing), {
      matched_keyword: '新国脉大厦',
    })
  })

  it('displays list_viewings Chinese name, step chain, and reuses backend count summary in trace timeline', () => {
    const countSummary =
      '当前工作区共有 2 场已确认看房预约、1 份待确认看房草稿，3 套候选房源可约（1 套已下架）'
    const singleStepTurn = makeBaseTurn(
      { appointments: [], drafts: [], availability: [] },
      'list_viewings',
    )
    singleStepTurn.trace.steps = [
      {
        tool: 'list_viewings',
        arguments: {},
        status: 'ok',
        result: { appointments: [], drafts: [], availability: [] },
        summary: `  ${countSummary}  `,
      },
    ]

    assert.equal(formatToolName('list_viewings'), '查看工作区看房安排')
    assert.equal(formatTraceToolLabel(singleStepTurn), '查看工作区看房安排')
    assert.equal(shouldShowTraceTimeline(singleStepTurn), true)
    assert.equal(
      extractTraceStepSummary(singleStepTurn.trace.steps[0]!),
      countSummary,
    )

    const multiStepTurn = makeBaseTurn({}, 'draft_reschedule')
    multiStepTurn.trace.steps = [
      {
        tool: 'list_viewings',
        arguments: {},
        status: 'ok',
        result: {},
        summary: countSummary,
        parallel_group: 1,
      },
      {
        tool: 'draft_reschedule',
        arguments: { appointment_id: 'apt-2' },
        status: 'needs_input',
        result: {},
        summary: '已为《西溪晴雪一居》拟定改期草稿，待确认。',
      },
      {
        tool: 'respond_to_user',
        arguments: { message: '已帮你起草改期方案。' },
        status: 'ok',
        result: {},
        summary: '已帮你起草改期方案。',
      },
    ]
    assert.equal(
      formatTraceStepChain(multiStepTurn.trace.steps),
      '查看工作区看房安排 → 拟定改期 → 整理回复',
    )
    assert.equal(shouldShowTraceTimeline(multiStepTurn), true)

    // Direct reply with summary only should not force a redundant single-step timeline
    const directReplyTurn = makeBaseTurn({}, 'respond_to_user')
    directReplyTurn.trace.steps = [
      {
        tool: 'respond_to_user',
        arguments: { message: '这两套都不错。' },
        status: 'ok',
        result: {},
        summary: '这两套都不错。',
      },
    ]
    assert.equal(formatTraceToolLabel(directReplyTurn), '直接答复')
    assert.equal(shouldShowTraceTimeline(directReplyTurn), false)
  })

  it('extracts targeted draft_reschedule drafts in both ok and needs_input statuses while ignoring ambiguous errors', () => {
    const slot = {
      starts_at: '2026-12-12T14:00:00+08:00',
      ends_at: '2026-12-12T14:30:00+08:00',
      travel_buffer_minutes: 30,
    }
    const modelRescheduleTurn = makeBaseTurn(
      {
        draft_id: 'draft-r2',
        operation: 'reschedule',
        listing_title: '西溪晴雪一居',
        appointment_id: 'apt-2',
        slot,
      },
      'draft_reschedule',
    )
    modelRescheduleTurn.trace.status = 'needs_input'
    modelRescheduleTurn.trace.steps = [
      {
        tool: 'draft_reschedule',
        arguments: { appointment_id: 'apt-2', slot },
        status: 'needs_input',
        result: {
          draft_id: 'draft-r2',
          operation: 'reschedule',
          listing_title: '西溪晴雪一居',
          appointment_id: 'apt-2',
          slot,
        },
        summary: '已保存改期草稿：西溪晴雪一居。',
      },
      {
        tool: 'respond_to_user',
        arguments: { message: '请核对下方改期草稿。' },
        status: 'ok',
        result: {},
      },
    ]

    assert.deepEqual(extractViewingDraft(modelRescheduleTurn), {
      draft_id: 'draft-r2',
      operation: 'reschedule',
      listing_title: '西溪晴雪一居',
      slot,
    })

    const ambiguousRescheduleTurn = makeBaseTurn(
      { code: 'ambiguous_appointment', appointment_ids: ['apt-1', 'apt-2'] },
      'draft_reschedule',
    )
    ambiguousRescheduleTurn.trace.status = 'needs_input'
    ambiguousRescheduleTurn.trace.steps = [
      {
        tool: 'draft_reschedule',
        arguments: { listing_ref: '西溪晴雪一居' },
        status: 'needs_input',
        result: {
          code: 'ambiguous_appointment',
          appointment_ids: ['apt-1', 'apt-2'],
        },
        summary: '该房源存在 2 条已确认看房预约，请指定要改期的预约编号。',
      },
    ]
    assert.equal(extractViewingDraft(ambiguousRescheduleTurn), null)
    assert.equal(shouldShowTraceTimeline(ambiguousRescheduleTurn), true)
    assert.equal(
      extractTraceStepSummary(ambiguousRescheduleTurn.trace.steps[0]!),
      '该房源存在 2 条已确认看房预约，请指定要改期的预约编号。',
    )
  })

  it('maps all 9 active tools, direct_reply, and all 8 legacy tools to readable Chinese labels', () => {
    const activeTools: Record<string, string> = {
      search_listings: '筛选房源',
      save_external_candidate: '加入工作区候选',
      import_listing: '提取并补录',
      compare_listings: '比较费用与通勤',
      list_viewings: '查看工作区看房安排',
      manage_viewing: '管理看房预约',
      rental_knowledge: '检索租房知识',
      update_workspace_preferences: '更新租房偏好',
      record_workspace_memory: '记录决策记忆',
      direct_reply: '直接答复',
    }
    for (const [tool, expected] of Object.entries(activeTools)) {
      assert.equal(formatToolName(tool), expected)
    }

    const legacyTools: Record<string, string> = {
      search_external_listings: '搜索平台房源',
      extract_listing_preview: '提取房源信息',
      draft_viewing: '拟定看房',
      draft_reschedule: '拟定改期',
      confirm_viewing: '确认草稿',
      discard_viewing: '作废草稿',
      respond_to_user: '整理回复',
      ask_user: '询问缺失信息',
    }
    for (const [tool, expected] of Object.entries(legacyTools)) {
      assert.equal(formatToolName(tool), expected)
    }
  })

  it('identifies direct_reply turns (zero-step ok and needs_input) as direct replies and maps final_reply_required', () => {
    const nativeDirect = makeBaseTurn({}, 'direct_reply')
    nativeDirect.trace.steps = []
    assert.equal(isDirectReplyTurn(nativeDirect), true)
    assert.equal(formatTraceToolLabel(nativeDirect), '直接答复')
    assert.equal(shouldShowTraceTimeline(nativeDirect), false)

    const nativeQuestion = makeBaseTurn(
      { missing_fields: ['city'] },
      'direct_reply',
    )
    nativeQuestion.trace.status = 'needs_input'
    nativeQuestion.trace.steps = []
    assert.equal(isDirectReplyTurn(nativeQuestion), true)
    assert.equal(formatTraceToolLabel(nativeQuestion), '直接答复')
    assert.equal(shouldShowTraceTimeline(nativeQuestion), false)

    const multiStepNoRespond = makeBaseTurn({}, 'manage_viewing')
    multiStepNoRespond.trace.steps = [
      {
        tool: 'list_viewings',
        arguments: {},
        status: 'ok',
        result: {},
      },
      {
        tool: 'manage_viewing',
        arguments: { operation: 'create' },
        status: 'needs_input',
        result: {},
      },
    ]
    assert.equal(isDirectReplyTurn(multiStepNoRespond), false)
    assert.equal(
      formatTraceStepChain(multiStepNoRespond.trace.steps),
      '查看工作区看房安排 → 管理看房预约',
    )

    assert.match(followupErrorMessage('final_reply_required'), /直接回复|降级/)
    assert.notEqual(
      followupErrorMessage('final_reply_required'),
      followupErrorMessage('unknown_code_xyz'),
    )
  })

  it('splits search_listings by scope (workspace vs platform), supports parallel dual-scope merged traces with pending_ids, and keeps legacy extract_listing_preview readable', () => {
    const workspaceOnly = makeBaseTurn(
      {
        ids: ['ws-1'],
        pending_ids: ['ws-pending-1'],
        code: null,
        matches: [
          {
            id: 'ws-1',
            title: '西溪晴雪一居',
            city: '杭州',
            monthly_rent_cny: 3600,
          },
        ],
      },
      'search_listings',
    )
    workspaceOnly.trace.arguments = {
      scope: 'workspace',
      city: '杭州',
      max_monthly_rent_cny: 4000,
      lease_months: 12,
    }
    assert.deepEqual(extractSearchResult(workspaceOnly), {
      matches: [
        {
          id: 'ws-1',
          title: '西溪晴雪一居',
          city: '杭州',
          monthly_rent_cny: 3600,
        },
      ],
      pendingIds: ['ws-pending-1'],
      code: null,
    })
    assert.equal(extractExternalMatches(workspaceOnly), null)

    const platformOnly = makeBaseTurn(
      {
        search_args: {
          city: '杭州',
          max_monthly_rent_cny: 4000,
          lease_months: 6,
          keyword: '未来科技城',
        },
        external_matches: [
          {
            id: 'ext-hz-1',
            title: '未来科技城地铁口一居',
            city: '杭州',
            district: '余杭区',
            monthly_rent_cny: 3400,
            source_kind: 'external',
            source_name: '龙湖冠寓',
            external_source: {
              provider: 'guanyu',
              reference: 'gy-hz-1',
              url: 'https://www.iguanyu.com/hz/gy-hz-1',
              queried_at: '2026-12-11T09:00:00+08:00',
            },
          },
        ],
        source_statuses: [
          {
            provider: 'guanyu',
            label: '龙湖冠寓',
            status: 'ok',
            count: 1,
            cache_status: 'live',
            stale: false,
            revalidating: false,
            updated_at: '2026-12-11T09:00:00+08:00',
            message: null,
          },
        ],
      },
      'search_listings',
    )
    platformOnly.trace.arguments = {
      scope: 'platform',
      city: '杭州',
      max_monthly_rent_cny: 4000,
      keyword: '未来科技城',
    }
    assert.equal(extractSearchResult(platformOnly), null)
    const extractedPlatform = extractExternalMatches(platformOnly)
    assert.ok(extractedPlatform)
    assert.equal(extractedPlatform.matches.length, 1)
    assert.equal(
      extractedPlatform.matches[0]?.listing.title,
      '未来科技城地铁口一居',
    )
    assert.equal(extractedPlatform.sourceStatuses.length, 1)
    assert.equal(extractedPlatform.searchArgs.keyword, '未来科技城')

    // Parallel dual-scope turn where backend _merge_trace uses platform step as primary
    // (top.arguments.scope === 'platform', top.result merges matches & external_matches, but omits pending_ids).
    const dualScopeTurn = makeBaseTurn(
      {
        matches: [
          {
            id: 'ws-1',
            title: '西溪晴雪一居',
            city: '杭州',
            monthly_rent_cny: 3600,
          },
        ],
        external_matches: platformOnly.trace.result.external_matches,
        source_statuses: platformOnly.trace.result.source_statuses,
        search_args: platformOnly.trace.result.search_args,
      },
      'search_listings',
    )
    dualScopeTurn.trace.arguments = platformOnly.trace.arguments
    dualScopeTurn.trace.steps = [
      {
        tool: 'search_listings',
        arguments: workspaceOnly.trace.arguments,
        status: 'ok',
        result: workspaceOnly.trace.result,
        parallel_group: 1,
      },
      {
        tool: 'search_listings',
        arguments: platformOnly.trace.arguments,
        status: 'ok',
        result: platformOnly.trace.result,
        parallel_group: 1,
      },
    ]

    const dualWorkspace = extractSearchResult(dualScopeTurn)
    assert.ok(dualWorkspace)
    assert.equal(dualWorkspace.matches.length, 1)
    assert.deepEqual(dualWorkspace.pendingIds, ['ws-pending-1'])

    const dualPlatform = extractExternalMatches(dualScopeTurn)
    assert.ok(dualPlatform)
    assert.equal(dualPlatform.matches.length, 1)
    assert.equal(dualPlatform.matches[0]?.listing.id, 'ext-hz-1')

    // Historical extract_listing_preview turn remains readable for read-only display.
    const legacyPreviewTurn = makeBaseTurn(
      {
        extracted_listing: {
          title: '滨江星光精装一居',
          city: '杭州',
          monthly_rent_cny: 3300,
        },
        risk_notes: ['未说明民水民电'],
        missing_fields: ['min_lease_months'],
      },
      'extract_listing_preview',
    )
    const preview = extractListingPreview(legacyPreviewTurn)
    assert.ok(preview)
    assert.equal(preview.extracted.title, '滨江星光精装一居')
    assert.deepEqual(preview.riskNotes, ['未说明民水民电'])
    assert.deepEqual(preview.missingFields, ['min_lease_months'])
    assert.equal(preview.alreadySaved, false)
  })
})

describe('agent.ts prompt cache metrics formatting', () => {
  it('formats normal cache hits with token counts and hit rate for summary and expanded badges', () => {
    const metrics: Partial<ContextMetrics> = {
      actual_input_tokens: 4000,
      cache_read_tokens: 3000,
      cache_write_tokens: null,
    }
    assert.deepEqual(formatTraceCacheMetrics(metrics), {
      summaryLabel: '缓存命中 75%',
      readBadgeLabel: '缓存命中 3.0k tokens (75%)',
      writeBadgeLabel: null,
      hasHit: true,
    })

    const fractional = formatTraceCacheMetrics({
      actual_input_tokens: 3000,
      cache_read_tokens: 1000,
    })
    assert.ok(fractional)
    assert.equal(fractional.summaryLabel, '缓存命中 33.3%')
    assert.equal(fractional.readBadgeLabel, '缓存命中 1.0k tokens (33.3%)')
    assert.equal(fractional.hasHit, true)

    const small = formatTraceCacheMetrics({
      actual_input_tokens: 1000,
      cache_read_tokens: 250,
    })
    assert.ok(small)
    assert.equal(small.readBadgeLabel, '缓存命中 250 tokens (25%)')
    assert.equal(formatTokenCount(250), '250')
    assert.equal(formatTokenCount(1500), '1.5k')

    const clamped = formatTraceCacheMetrics({
      actual_input_tokens: 1000,
      cache_read_tokens: 1200,
    })
    assert.ok(clamped)
    assert.equal(clamped.summaryLabel, '缓存命中 100%')
    assert.equal(clamped.readBadgeLabel, '缓存命中 1.2k tokens (100%)')
  })

  it('displays explicit zero cache hit when provider reports 0 with valid total input', () => {
    const zeroHit = formatTraceCacheMetrics({
      actual_input_tokens: 2000,
      cache_read_tokens: 0,
      cache_write_tokens: null,
    })
    assert.deepEqual(zeroHit, {
      summaryLabel: '缓存命中 0%',
      readBadgeLabel: '缓存命中 0 tokens (0%)',
      writeBadgeLabel: null,
      hasHit: false,
    })
  })

  it('includes cache write badge when backend reports positive cache_write_tokens and omits zero writes', () => {
    const withHitAndWrite = formatTraceCacheMetrics({
      actual_input_tokens: 5000,
      cache_read_tokens: 3000,
      cache_write_tokens: 1200,
    })
    assert.deepEqual(withHitAndWrite, {
      summaryLabel: '缓存命中 60%',
      readBadgeLabel: '缓存命中 3.0k tokens (60%)',
      writeBadgeLabel: '缓存写入 1.2k tokens',
      hasHit: true,
    })

    const coldCacheCreate = formatTraceCacheMetrics({
      actual_input_tokens: 4000,
      cache_read_tokens: 0,
      cache_write_tokens: 3200,
    })
    assert.deepEqual(coldCacheCreate, {
      summaryLabel: '缓存命中 0%',
      readBadgeLabel: '缓存命中 0 tokens (0%)',
      writeBadgeLabel: '缓存写入 3.2k tokens',
      hasHit: false,
    })

    const warmHitZeroWrite = formatTraceCacheMetrics({
      actual_input_tokens: 4000,
      cache_read_tokens: 3000,
      cache_write_tokens: 0,
    })
    assert.ok(warmHitZeroWrite)
    assert.equal(warmHitZeroWrite.writeBadgeLabel, null)

    const writeOnly = formatTraceCacheMetrics({
      actual_input_tokens: 4000,
      cache_read_tokens: null,
      cache_write_tokens: 1500,
    })
    assert.deepEqual(writeOnly, {
      summaryLabel: null,
      readBadgeLabel: null,
      writeBadgeLabel: '缓存写入 1.5k tokens',
      hasHit: false,
    })
  })

  it('returns null for legacy records missing cache fields or null cache metrics', () => {
    assert.equal(formatTraceCacheMetrics(null), null)
    assert.equal(formatTraceCacheMetrics(undefined), null)
    assert.equal(formatTraceCacheMetrics(makeBaseTurn({}).metrics), null)
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 4000,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 4000,
        cache_read_tokens: null,
        cache_write_tokens: null,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 4000,
        cache_read_tokens: undefined,
        cache_write_tokens: undefined,
      }),
      null,
    )
  })

  it('returns null when actual_input_tokens is missing, zero, negative, or non-finite, or cache counts are invalid', () => {
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 0,
        cache_read_tokens: 1000,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 0,
        cache_read_tokens: 0,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: null,
        cache_read_tokens: 1000,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: undefined,
        cache_read_tokens: 1000,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: -100,
        cache_read_tokens: 50,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: Number.NaN,
        cache_read_tokens: 50,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 800,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 4000,
        cache_read_tokens: -10,
      }),
      null,
    )
    assert.equal(
      formatTraceCacheMetrics({
        actual_input_tokens: 4000,
        cache_read_tokens: Number.NaN,
      }),
      null,
    )
  })
})

function makeAgentConfig(overrides: Partial<AgentConfig> = {}): AgentConfig {
  const contextTokens = overrides.context_tokens ?? 32_000
  const outputTokens = overrides.output_tokens ?? 1_200
  const inputBudget =
    overrides.input_budget_tokens ?? Math.max(0, contextTokens - outputTokens)
  return {
    mode: 'model',
    model_provider: 'responses',
    model_name: 'gpt-5.4',
    context_tokens: contextTokens,
    output_tokens: outputTokens,
    input_budget_tokens: inputBudget,
    default_context_tokens: 32_000,
    default_output_tokens: 1_200,
    source: 'env',
    updated_at: null,
    compaction_high_watermark_percent: 85,
    compaction_low_watermark_percent: 55,
    compaction_min_recent_turns: 4,
    compaction_trigger_tokens: Math.floor((inputBudget * 85) / 100),
    compaction_target_tokens: Math.floor((inputBudget * 55) / 100),
    min_context_tokens: 6_500,
    max_context_tokens: 1_000_000,
    min_output_tokens: 120,
    max_output_tokens: 16_384,
    min_input_budget_tokens: 5_300,
    ...overrides,
  }
}

describe('agent.ts context budget usage, watermark tone, and composer meter state', () => {
  it('computes budget estimated usage ratio accurately, supports >100%, and returns null on missing/invalid fields', () => {
    const normal = computeContextBudgetUsage(14_800, 32_000, 1_200)
    assert.ok(normal)
    assert.equal(normal.inputBudgetTokens, 30_800)
    assert.equal(normal.percent, 48)
    assert.equal(normal.tone, 'neutral')

    const zero = computeContextBudgetUsage(0, 32_000, 1_200)
    assert.ok(zero)
    assert.equal(zero.percent, 0)
    assert.equal(zero.tone, 'neutral')

    const overflow = computeContextBudgetUsage(34_500, 32_000, 1_200)
    assert.ok(overflow)
    assert.equal(overflow.percent, 112)
    assert.equal(overflow.tone, 'danger')

    const exactHundred = computeContextBudgetUsage(30_800, 32_000, 1_200)
    assert.ok(exactHundred)
    assert.equal(exactHundred.percent, 100)
    assert.equal(exactHundred.tone, 'danger')

    // Missing or invalid budget/input must return null rather than 0% or NaN
    assert.equal(computeContextBudgetUsage(14_800, null, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, undefined, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, 0, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, -32_000, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, 1_200, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, 1_000, 1_200), null)
    assert.equal(computeContextBudgetUsage(-10, 32_000, 1_200), null)
    assert.equal(computeContextBudgetUsage(Number.NaN, 32_000, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, Number.NaN, 1_200), null)
    assert.equal(computeContextBudgetUsage(14_800, 32_000, -1), null)
  })

  it('classifies three-tier watermark tones consistently at 64%/65%/84%/85%/100%+ boundaries aligned with backend integer floor thresholds', () => {
    assert.equal(getContextWatermarkTone(0), 'neutral')
    assert.equal(getContextWatermarkTone(64), 'neutral')
    assert.equal(getContextWatermarkTone(64.9), 'neutral')
    assert.equal(getContextWatermarkTone(65), 'warning')
    assert.equal(getContextWatermarkTone(84), 'warning')
    assert.equal(getContextWatermarkTone(84.9), 'warning')
    assert.equal(getContextWatermarkTone(85), 'danger')
    assert.equal(getContextWatermarkTone(99.9), 'danger')
    assert.equal(getContextWatermarkTone(100), 'danger')
    assert.equal(getContextWatermarkTone(112), 'danger')
    assert.equal(getContextWatermarkTone(Number.NaN), 'neutral')

    // Verify floor truncation aligns with backend 85% / 100% thresholds:
    // 10,000 input budget: 6490 -> 64.9% -> displays 64% -> neutral
    const under65 = computeContextBudgetUsage(6_490, 11_200, 1_200)
    assert.ok(under65)
    assert.equal(under65.percent, 64)
    assert.equal(under65.tone, 'neutral')

    // 10,000 input budget: 6500 -> 65.0% -> displays 65% -> warning
    const at65 = computeContextBudgetUsage(6_500, 11_200, 1_200)
    assert.ok(at65)
    assert.equal(at65.percent, 65)
    assert.equal(at65.tone, 'warning')

    // 10,000 input budget: 8490 -> 84.9% -> displays 84% -> warning (never prematurely danger before 85% trigger line)
    const under85 = computeContextBudgetUsage(8_490, 11_200, 1_200)
    assert.ok(under85)
    assert.equal(under85.percent, 84)
    assert.equal(under85.tone, 'warning')

    // 10,000 input budget: 8500 -> 85.0% -> displays 85% -> danger
    const at85 = computeContextBudgetUsage(8_500, 11_200, 1_200)
    assert.ok(at85)
    assert.equal(at85.percent, 85)
    assert.equal(at85.tone, 'danger')

    // 10,000 input budget: 9990 -> 99.9% -> displays 99% -> danger (never prematurely 100% under budget)
    const under100 = computeContextBudgetUsage(9_990, 11_200, 1_200)
    assert.ok(under100)
    assert.equal(under100.percent, 99)
    assert.equal(under100.tone, 'danger')
  })

  it('builds composer context meter state for empty sessions, active turns, overrides, and pending-next-turn config changes', () => {
    assert.equal(buildContextMeterState(null, null), null)
    assert.equal(buildContextMeterState(undefined, undefined), null)

    const envConfig = makeAgentConfig({
      context_tokens: 32_000,
      output_tokens: 1_200,
      source: 'env',
    })

    // Empty session: 0% neutral with .env default source and compaction threshold in tooltip
    const emptyState = buildContextMeterState(envConfig, null)
    assert.ok(emptyState)
    assert.equal(emptyState.hasTurn, false)
    assert.equal(emptyState.percent, 0)
    assert.equal(emptyState.tone, 'neutral')
    assert.equal(emptyState.desktopLabel, '上下文 0% · 32K')
    assert.equal(emptyState.mobileLabel, '0% · 32K')
    assert.equal(emptyState.isOverridden, false)
    assert.equal(emptyState.sourceLabel, '.env 默认值')
    assert.equal(emptyState.pendingNextTurn, false)
    assert.equal(emptyState.pendingNextTurnNote, null)
    assert.equal(emptyState.peakInputTokens, null)
    assert.ok(emptyState.tooltipText.includes('0 / 30,800 tokens'))
    assert.ok(emptyState.tooltipText.includes('26,180 tokens'))
    assert.ok(emptyState.tooltipText.includes('.env 默认值'))

    // Active turn matching current budget with measured peak_input_tokens
    const activeTurn = makeBaseTurn({})
    activeTurn.metrics = {
      ...activeTurn.metrics,
      estimated_input_tokens: 21_560,
      output_reserved: 1_200,
      context_budget_tokens: 32_000,
      peak_input_tokens: 19_420,
      actual_input_tokens: 38_100,
      actual_output_tokens: 1_120,
    }
    const activeState = buildContextMeterState(envConfig, activeTurn)
    assert.ok(activeState)
    assert.equal(activeState.hasTurn, true)
    assert.equal(activeState.percent, 70)
    assert.equal(activeState.tone, 'warning')
    assert.equal(activeState.desktopLabel, '上下文 70% · 32K')
    assert.equal(activeState.mobileLabel, '70% · 32K')
    assert.equal(activeState.pendingNextTurn, false)
    assert.equal(activeState.peakInputTokens, 19_420)
    assert.ok(activeState.tooltipText.includes('21,560 / 30,800 tokens'))
    assert.ok(activeState.tooltipText.includes('19,420 tokens'))

    // User updates budget to 128K custom override while latest turn ran under 32K snapshot
    const override128k = makeAgentConfig({
      context_tokens: 128_000,
      output_tokens: 1_200,
      source: 'override',
    })
    const reconfiguredState = buildContextMeterState(override128k, activeTurn)
    assert.ok(reconfiguredState)
    assert.equal(reconfiguredState.percent, 17) // 21560 / 126800 = 17.003%
    assert.equal(reconfiguredState.tone, 'neutral')
    assert.equal(reconfiguredState.desktopLabel, '上下文 17% · 128K')
    assert.equal(reconfiguredState.mobileLabel, '17% · 128K')
    assert.equal(reconfiguredState.isOverridden, true)
    assert.equal(reconfiguredState.sourceLabel, '自定义覆盖值')
    assert.equal(reconfiguredState.pendingNextTurn, true)
    assert.ok(reconfiguredState.pendingNextTurnNote?.includes('新预算下轮生效'))
    assert.ok(reconfiguredState.pendingNextTurnNote?.includes('32K'))
    assert.ok(reconfiguredState.pendingNextTurnNote?.includes('128K'))
    assert.ok(reconfiguredState.tooltipText.includes('新预算下轮生效'))
    assert.ok(reconfiguredState.tooltipText.includes('自定义覆盖值'))
    assert.ok(reconfiguredState.tooltipText.includes('107,780 tokens'))

    // Changing only output_reserved also flags pendingNextTurn
    const outputChangedConfig = makeAgentConfig({
      context_tokens: 32_000,
      output_tokens: 2_048,
      source: 'override',
    })
    const outputChangedState = buildContextMeterState(
      outputChangedConfig,
      activeTurn,
    )
    assert.ok(outputChangedState)
    assert.equal(outputChangedState.pendingNextTurn, true)
    assert.ok(
      outputChangedState.pendingNextTurnNote?.includes('新预算下轮生效'),
    )

    // 1M preset formatting
    const oneMillionConfig = makeAgentConfig({
      context_tokens: 1_000_000,
      output_tokens: 4_096,
      source: 'override',
    })
    const oneMillionState = buildContextMeterState(oneMillionConfig, null)
    assert.ok(oneMillionState)
    assert.equal(oneMillionState.desktopLabel, '上下文 0% · 1M')
    assert.equal(oneMillionState.mobileLabel, '0% · 1M')
  })
})

describe('agent.ts AgentTraceCard dual-metric context formatting', () => {
  it('formats compact token counts across sub-1K, K, and M ranges', () => {
    assert.equal(formatCompactTokens(850), '850')
    assert.equal(formatCompactTokens(14_800), '14.8K')
    assert.equal(formatCompactTokens(999_950), '1M')
    assert.equal(formatCompactTokens(1_000_000), '1M')
    assert.equal(formatCompactTokens(1_250_000), '1.3M')
  })

  it('distinguishes single-call peak_input_tokens from whole-turn cumulative actual_input_tokens for multi-step and single-step model turns', () => {
    const multiStep = formatTraceContextMetrics({
      estimated_input_tokens: 14_800,
      output_reserved: 1_200,
      context_budget_tokens: 32_000,
      peak_input_tokens: 12_400,
      actual_input_tokens: 28_600,
      actual_output_tokens: 1_200,
      actual_total_tokens: 29_800,
    })
    assert.equal(multiStep.budgetPercent, 48)
    assert.equal(multiStep.tone, 'neutral')
    assert.equal(multiStep.summaryUsageLabel, '估算占比 48%')
    assert.equal(multiStep.usageBadgeLabel, '估算占比 48%（14.8K / 30.8K）')
    assert.equal(multiStep.budgetSnapshotLabel, '上下文预算 32K')
    assert.equal(multiStep.peakInputBadgeLabel, '峰值输入 12.4K tokens')
    assert.equal(multiStep.actualInputBadgeLabel, '累计输入 28.6K tokens')
    assert.equal(multiStep.actualOutputBadgeLabel, '输出 1.2K tokens')
    assert.equal(multiStep.actualTotalBadgeLabel, '总计 29.8K tokens')
    assert.equal(multiStep.hasPeakInput, true)
    assert.equal(multiStep.hasActualTokens, true)

    const singleStep = formatTraceContextMetrics({
      estimated_input_tokens: 8_500,
      output_reserved: 1_200,
      context_budget_tokens: 128_000,
      peak_input_tokens: 8_500,
      actual_input_tokens: 8_500,
      actual_output_tokens: 620,
      actual_total_tokens: 9_120,
    })
    assert.equal(singleStep.budgetPercent, 6)
    assert.equal(singleStep.budgetSnapshotLabel, '上下文预算 128K')
    assert.equal(singleStep.peakInputBadgeLabel, '峰值输入 8.5K tokens')
    assert.equal(singleStep.actualInputBadgeLabel, '累计输入 8.5K tokens')
    assert.equal(singleStep.actualOutputBadgeLabel, '输出 620 tokens')
    assert.equal(singleStep.actualTotalBadgeLabel, '总计 9.1K tokens')
  })

  it('shows budget estimated usage ratio and tone without peak badges in demo mode', () => {
    const demoWarning = formatTraceContextMetrics({
      estimated_input_tokens: 21_560,
      output_reserved: 1_200,
      context_budget_tokens: 32_000,
      peak_input_tokens: null,
      actual_input_tokens: null,
      actual_output_tokens: null,
      actual_total_tokens: null,
    })
    assert.equal(demoWarning.budgetPercent, 70)
    assert.equal(demoWarning.tone, 'warning')
    assert.equal(demoWarning.summaryUsageLabel, '估算占比 70%')
    assert.equal(demoWarning.usageBadgeLabel, '估算占比 70%（21.6K / 30.8K）')
    assert.equal(demoWarning.budgetSnapshotLabel, '上下文预算 32K')
    assert.equal(demoWarning.peakInputBadgeLabel, null)
    assert.equal(demoWarning.actualInputBadgeLabel, null)
    assert.equal(demoWarning.hasPeakInput, false)
    assert.equal(demoWarning.hasActualTokens, false)

    const demoDanger = formatTraceContextMetrics({
      estimated_input_tokens: 27_000,
      output_reserved: 1_200,
      context_budget_tokens: 32_000,
    })
    assert.equal(demoDanger.budgetPercent, 87)
    assert.equal(demoDanger.tone, 'danger')
  })

  it('omits budget ratio and peak badges cleanly on legacy turns missing context_budget_tokens and peak_input_tokens', () => {
    const legacyModel = formatTraceContextMetrics({
      estimated_input_tokens: 1_200,
      output_reserved: 1_200,
      actual_input_tokens: 4_000,
      actual_output_tokens: 500,
      actual_total_tokens: 4_500,
    })
    assert.equal(legacyModel.usage, null)
    assert.equal(legacyModel.budgetPercent, null)
    assert.equal(legacyModel.tone, null)
    assert.equal(legacyModel.summaryUsageLabel, null)
    assert.equal(legacyModel.usageBadgeLabel, null)
    assert.equal(legacyModel.budgetSnapshotLabel, null)
    assert.equal(legacyModel.peakInputBadgeLabel, null)
    assert.equal(legacyModel.hasPeakInput, false)
    assert.equal(legacyModel.hasActualTokens, true)
    assert.equal(legacyModel.actualInputBadgeLabel, '输入 4.0k tokens')
    assert.equal(legacyModel.actualOutputBadgeLabel, '输出 500 tokens')
    assert.equal(legacyModel.actualTotalBadgeLabel, '总计 4.5k tokens')

    const legacyDemo = formatTraceContextMetrics(makeBaseTurn({}).metrics)
    assert.equal(legacyDemo.usage, null)
    assert.equal(legacyDemo.usageBadgeLabel, null)
    assert.equal(legacyDemo.budgetSnapshotLabel, null)
    assert.equal(legacyDemo.peakInputBadgeLabel, null)
    assert.equal(legacyDemo.hasActualTokens, false)

    assert.equal(formatTraceContextMetrics(null).usage, null)
  })
})

describe('agent.ts effective_criteria and temporary_search helpers (#37)', () => {
  it('extracts effective_criteria from search_listings top-level or multi-step traces and formats clean Chinese tags', () => {
    const turn = makeBaseTurn(
      {
        ids: ['ws-1'],
        pending_ids: ['ws-pending-1'],
        code: null,
        effective_criteria: {
          city: '杭州',
          max_monthly_rent_cny: 4500,
          lease_months: 12,
          destination_address: null,
          preferences_text: '安静优先',
        },
        matches: [],
      },
      'search_listings',
    )
    const criteria = extractEffectiveCriteria(turn)
    assert.deepEqual(criteria, {
      city: '杭州',
      max_monthly_rent_cny: 4500,
      lease_months: 12,
      destination_address: null,
      preferences_text: '安静优先',
    })
    assert.deepEqual(formatCriteriaTags(criteria!), [
      '杭州',
      '¥4,500/月',
      '12 个月',
      '偏好：安静优先',
    ])

    // Multi-step trace where effective_criteria lives on a step result
    const stepTurn = makeBaseTurn({}, 'direct_reply')
    stepTurn.trace.steps = [
      {
        tool: 'search_listings',
        arguments: { scope: 'workspace' },
        status: 'ok',
        result: {
          effective_criteria: {
            city: '杭州',
            max_monthly_rent_cny: 4000,
            lease_months: 12,
            destination_address: '西湖文化广场',
            preferences_text: '安静优先',
          },
        },
      },
    ]
    const fromStep = extractEffectiveCriteria(stepTurn)
    assert.deepEqual(formatCriteriaTags(fromStep!), [
      '杭州',
      '¥4,000/月',
      '12 个月',
      '通勤：西湖文化广场',
      '偏好：安静优先',
    ])

    // Empty or malformed effective_criteria returns null cleanly
    assert.equal(extractEffectiveCriteria(makeBaseTurn({})), null)
    assert.equal(
      extractEffectiveCriteria(
        makeBaseTurn({
          effective_criteria: {
            city: '   ',
            max_monthly_rent_cny: -10,
            lease_months: 0,
            destination_address: '',
            preferences_text: null,
          },
        }),
      ),
      null,
    )
  })

  it('separates active temporary_search overrides from long-term workspace defaults and resolves effective criteria', () => {
    const workspace = {
      city: '杭州',
      max_monthly_rent_cny: 4000,
      lease_months: 12,
      destination_address: null,
      preferences_text: '',
    }

    const sessionWithTemp: AgentSession = {
      id: 'sess-temp-1',
      mode: 'demo',
      facts: {
        city: '杭州',
        max_monthly_rent_cny: 4500,
        lease_months: 12,
        temporary_search: {
          max_monthly_rent_cny: 4500,
          preferences_text: '安静优先',
        },
      },
      pending: null,
      summary: '',
      turns: [],
      before: null,
      active_request: null,
    }

    const temp = extractActiveTemporaryCriteria(sessionWithTemp, workspace)
    assert.deepEqual(temp, {
      city: null,
      max_monthly_rent_cny: 4500,
      lease_months: null,
      destination_address: null,
      preferences_text: '安静优先',
    })
    assert.deepEqual(formatCriteriaTags(temp!), ['¥4,500/月', '偏好：安静优先'])

    // Effective session criteria prioritizes temporary_search over workspace defaults
    assert.deepEqual(
      resolveSessionEffectiveCriteria(sessionWithTemp, workspace),
      {
        city: '杭州',
        max_monthly_rent_cny: 4500,
        lease_months: 12,
        destination_address: null,
        preferences_text: '安静优先',
      },
    )

    // After restoring budget ("按原预算找"), only preference remains temporary
    const restoredBudgetSession: AgentSession = {
      ...sessionWithTemp,
      facts: {
        ...sessionWithTemp.facts,
        max_monthly_rent_cny: 4000,
        temporary_search: {
          max_monthly_rent_cny: null,
          preferences_text: '安静优先',
        },
      },
    }
    const afterBudgetRestore = extractActiveTemporaryCriteria(
      restoredBudgetSession,
      workspace,
    )
    assert.deepEqual(afterBudgetRestore, {
      city: null,
      max_monthly_rent_cny: null,
      lease_months: null,
      destination_address: null,
      preferences_text: '安静优先',
    })

    // After approving long-term budget=4500, duplicate temporary budget is deduplicated
    const updatedWorkspace = { ...workspace, max_monthly_rent_cny: 4500 }
    assert.deepEqual(
      extractActiveTemporaryCriteria(sessionWithTemp, updatedWorkspace),
      {
        city: null,
        max_monthly_rent_cny: null,
        lease_months: null,
        destination_address: null,
        preferences_text: '安静优先',
      },
    )

    // Clean / new session without temporary_search returns null
    assert.equal(extractActiveTemporaryCriteria(null, workspace), null)
    assert.equal(
      extractActiveTemporaryCriteria(
        {
          ...sessionWithTemp,
          facts: {
            city: '杭州',
            max_monthly_rent_cny: 4000,
            lease_months: 12,
            temporary_search: null,
          },
        },
        workspace,
      ),
      null,
    )
  })

  it('falls back to effective_criteria in parseExternalSearchArgs when search_args omits fields', () => {
    const turn = makeBaseTurn(
      {
        effective_criteria: {
          city: '杭州',
          max_monthly_rent_cny: 4500,
          lease_months: 12,
          destination_address: '未来科技城',
          preferences_text: '安静优先',
        },
        external_matches: [
          {
            id: 'ext-temp-1',
            title: '未来科技城安静一居',
            city: '杭州',
            monthly_rent_cny: 4300,
            source_kind: 'external',
            source_name: '龙湖冠寓',
            external_source: {
              provider: 'guanyu',
              reference: 'gy-temp-1',
              url: 'https://www.iguanyu.com/hz/gy-temp-1',
              queried_at: '2026-12-12T10:00:00+08:00',
            },
          },
        ],
        source_statuses: [],
      },
      'search_listings',
    )
    turn.trace.arguments = { scope: 'platform' }
    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.equal(extracted.searchArgs.city, '杭州')
    assert.equal(extracted.searchArgs.max_monthly_rent_cny, 4500)
    assert.equal(extracted.searchArgs.lease_months, 12)
    assert.equal(extracted.searchArgs.destination_address, '未来科技城')
  })

  it('extracts platform pending_ids for incomplete candidates alongside external_matches', () => {
    const turn = makeBaseTurn(
      {
        effective_criteria: {
          city: '杭州',
          max_monthly_rent_cny: 4500,
          lease_months: 6,
          destination_address: null,
          preferences_text: '',
        },
        pending_ids: ['unknown'],
        external_matches: [
          {
            id: 'quiet',
            title: '安静庭院',
            city: '杭州',
            monthly_rent_cny: 4300,
            min_lease_months: 6,
            source_kind: 'external',
            source_name: '龙湖冠寓',
            external_source: {
              provider: 'guanyu',
              reference: 'gy-quiet',
              url: 'https://www.iguanyu.com/hz/gy-quiet',
              queried_at: '2026-12-12T10:00:00+08:00',
            },
          },
          {
            id: 'unknown',
            title: '租期待补全',
            city: '杭州',
            monthly_rent_cny: 4100,
            min_lease_months: null,
            source_kind: 'external',
            source_name: '龙湖冠寓',
            external_source: {
              provider: 'guanyu',
              reference: 'gy-unknown',
              url: 'https://www.iguanyu.com/hz/gy-unknown',
              queried_at: '2026-12-12T10:00:00+08:00',
            },
          },
        ],
        source_statuses: [],
      },
      'search_listings',
    )
    turn.trace.arguments = { scope: 'platform' }
    const extracted = extractExternalMatches(turn)
    assert.ok(extracted)
    assert.equal(extracted.matches.length, 2)
    assert.deepEqual(extracted.pendingIds, ['unknown'])
  })
})
