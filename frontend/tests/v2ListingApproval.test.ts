import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { afterEach, describe, it } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createSSRApp, h, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'

import { createV2SessionController } from '../src/v2/sessionController'
import {
  applyApproval,
  applySessionEvent,
  applySessionSnapshot,
  createEmptySessionState,
} from '../src/v2/state'
import {
  parseSearchResultDetails,
  parseToolErrorDetails,
} from '../src/v2/toolDisplay'
import type {
  ApprovalView,
  MessageView,
  SearchListingItem,
  SearchResultView,
  SessionSummary,
  SessionView,
  TaskView,
} from '../src/v2/types'

const originalFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = originalFetch
})

let vueHookRegistered = false
const componentCache = new Map<string, Component>()

async function loadVueComponent(relativePath: string): Promise<Component> {
  const filePath = fileURLToPath(new URL(relativePath, import.meta.url))
  const cached = componentCache.get(filePath)
  if (cached) return cached
  if (!vueHookRegistered) {
    vueHookRegistered = true
    registerHooks({
      load(url, context, nextLoad) {
        const parsed = new URL(url)
        if (parsed.protocol === 'file:' && parsed.pathname.endsWith('.vue')) {
          parsed.search = ''
          const filename = fileURLToPath(parsed)
          const source = readFileSync(filename, 'utf8')
          const { descriptor, errors } = parse(source, { filename })
          if (errors.length > 0) throw errors[0]
          const compiled = compileScript(descriptor, {
            id: `v2-listing-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
            inlineTemplate: true,
          })
          const js = stripTypeScriptTypes(compiled.content, {
            mode: 'transform',
          })
          return { format: 'module', source: js, shortCircuit: true }
        }
        return nextLoad(url, context)
      },
    })
  }
  const mod = (await import(pathToFileURL(filePath).href)) as {
    default: Component
  }
  componentCache.set(filePath, mod.default)
  return mod.default
}

function stripTags(html: string): string {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
}

async function renderComponent(
  relativePath: string,
  props: Record<string, unknown>,
): Promise<{ html: string; visibleText: string }> {
  const component = await loadVueComponent(relativePath)
  const app = createSSRApp({
    render() {
      return h(component, props)
    },
  })
  const html = await renderToString(app)
  return { html, visibleText: stripTags(html) }
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeDummySseResponse(): Response {
  const stream = new ReadableStream<Uint8Array>({
    start() {},
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
  })
}

const makeSummary = (overrides?: Partial<SessionSummary>): SessionSummary => ({
  id: 'sess_a',
  workspace_id: 'default',
  title: '找房保存',
  archived: false,
  history_generation: 0,
  compaction_count: 0,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const makeTask = (overrides?: Partial<TaskView>): TaskView => ({
  id: 'task_1',
  session_id: 'sess_a',
  client_request_id: 'req_1',
  history_generation: 0,
  status: 'waiting_approval',
  step_count: 1,
  stop_requested: false,
  error_code: null,
  error_message: null,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const makeView = (overrides?: Partial<SessionView>): SessionView => ({
  session: makeSummary(),
  messages: [],
  has_more: false,
  next_before_message_id: null,
  active_task: null,
  pending_approval: null,
  approval_history: [],
  inbox_items: [],
  compaction_summary: null,
  context_metrics: {
    context_tokens: 128000,
    output_tokens: 4096,
    input_budget_tokens: 123904,
    latest_input_tokens: null,
    latest_output_tokens: null,
    latest_total_tokens: null,
    total_usage: null,
    compaction_usage: null,
    compaction_count: 0,
  },
  history_generation: 0,
  event_cursor: { buffer_instance_id: 'buf_1', seq: 1 },
  model_configured: true,
  model_config_hint: null,
  ...overrides,
})

function makePlatformSearchResult(
  overrides?: Partial<SearchResultView>,
): SearchResultView {
  const makeItem = (
    idx: number,
    extra: Partial<SearchListingItem> = {},
  ): SearchListingItem => ({
    id: `plat_${idx}`,
    snapshot_id: `${idx}`.repeat(64).slice(0, 64),
    title: `示例房源${idx}`,
    city: '杭州',
    district: '滨江区',
    layout: '1室1厅',
    area_sqm: 40,
    monthly_rent_cny: 3500 + idx * 100,
    min_lease_months: 6,
    source_kind: 'external',
    source_name: '示例公寓',
    snapshot_date: '2026-12-16',
    availability_status: 'unknown',
    verification_status: 'platform_snapshot',
    needs_verification: false,
    verification_note: null,
    rent_quote_conflict: false,
    confirmed_fields: [],
    known_costs: null,
    location_status: 'has_address',
    commute: null,
    dealbreaker_conflicts: [],
    source_note: null,
    provider: 'guanyu',
    reference: `ref_${idx}`,
    queried_at: '2026-12-16T04:00:00+00:00',
    rent_range: [3500 + idx * 100, 3500 + idx * 100],
    snapshot_fallback: false,
    match_tier: null,
    floor: null,
    tags: [],
    url: `https://example.invalid/listings/${idx}`,
    missing_fields: [],
    exclusion_reasons: [],
    ...extra,
  })
  return {
    scope: 'platform',
    source_label: '外部平台房源',
    summary: '外部平台房源：合格 5 套，待补全 2 套，排除 1 套',
    applied_criteria: {
      long_term: {
        city: '杭州',
        max_monthly_rent_cny: 4500,
        lease_months: 6,
        destination_address: null,
      },
      effective: {
        city: '杭州',
        max_monthly_rent_cny: 4500,
        lease_months: 6,
        district: null,
        district_max_rent_overrides: {},
        exclude_ids: [],
        keyword: null,
        destination_address: null,
        page: 1,
        page_size: 20,
        sort_by: 'rent_asc',
      },
      temporary_overrides: {},
    },
    empty_reason: null,
    partial: false,
    cache_status: 'live',
    source_statuses: [],
    partial_failures: [],
    district_search: null,
    stats: {
      total_candidates_scanned: 8,
      matched_count: 5,
      pending_count: 2,
      excluded_count: 1,
      cheapest_qualified: null,
      cheapest_pending: null,
      scope_coverage: 'page',
      is_partial_page: true,
      page: 1,
      page_size: 20,
      has_more: false,
      stats_scope: 'query_page',
      display_scope: 'query_page',
      matched_returned_count: 5,
      pending_returned_count: 2,
    },
    matches: [1, 2, 3, 4, 5].map((i) => makeItem(i)),
    pendingConfirmation: [6, 7].map((i) =>
      makeItem(i, {
        min_lease_months: null,
        missing_fields: ['min_lease_months'],
      }),
    ),
    excluded: [
      makeItem(8, {
        snapshot_id: null,
        monthly_rent_cny: 5500,
        exclusion_reasons: [
          { code: 'over_budget', label: '超出预算', detail: '超出预算上限' },
        ],
      }),
    ],
    warnings: [],
    ...overrides,
  }
}

describe('V2 #66 platform search selection, batch save approval, and manual import', () => {
  it('parses snapshot_id on platform matches and pending_confirmation while excluding excluded items', () => {
    const parsed = parseSearchResultDetails({
      scope: 'platform',
      source_label: '外部平台房源',
      stats: {
        total_candidates_scanned: 3,
        matched_count: 1,
        pending_count: 1,
        excluded_count: 1,
      },
      matches: [
        {
          id: 'm1',
          snapshot_id: 'a'.repeat(64),
          title: '匹配房源',
          monthly_rent_cny: 3600,
        },
      ],
      pending_confirmation: [
        {
          id: 'p1',
          snapshot_id: 'b'.repeat(64),
          title: '待补全房源',
          monthly_rent_cny: 3700,
          missing_fields: ['min_lease_months'],
        },
      ],
      excluded: [
        {
          id: 'e1',
          title: '排除房源',
          monthly_rent_cny: 5200,
          exclusion_reasons: [
            { code: 'over_budget', label: '超出预算', detail: '' },
          ],
        },
      ],
    })
    assert.ok(parsed)
    assert.equal(parsed.matches[0]?.snapshot_id, 'a'.repeat(64))
    assert.equal(parsed.pendingConfirmation[0]?.snapshot_id, 'b'.repeat(64))
    assert.equal(parsed.excluded[0]?.snapshot_id, null)
  })

  it('renders checkboxes on platform matches & pendingConfirmation only, never on excluded or workspace search', async () => {
    const platformResult = makePlatformSearchResult()
    const { html: platHtml, visibleText: platText } = await renderComponent(
      '../src/v2/V2SearchResultCard.vue',
      {
        result: platformResult,
        sessionId: 'sess_a',
        historyGeneration: 0,
        canInitiateSave: true,
      },
    )
    const checkboxCount = (platHtml.match(/type="checkbox"/g) ?? []).length
    assert.equal(checkboxCount, 7)
    assert.match(platText, /发起保存|保存所选/)
    assert.ok(!platHtml.includes('data-listing-id="plat_8" type="checkbox"'))

    const workspaceResult = makePlatformSearchResult({
      scope: 'workspace',
      source_label: '工作区候选房源',
      matches: platformResult.matches.map((m) => ({ ...m, snapshot_id: null })),
      pendingConfirmation: [],
      excluded: [],
    })
    const { html: wsHtml } = await renderComponent(
      '../src/v2/V2SearchResultCard.vue',
      {
        result: workspaceResult,
        sessionId: 'sess_a',
        historyGeneration: 0,
        canInitiateSave: true,
      },
    )
    assert.equal((wsHtml.match(/type="checkbox"/g) ?? []).length, 0)
  })

  it('validates 1..6 platform selection and prevents cross-session/generation submission while reusing current session', async () => {
    const listingApproval = await import('../src/v2/listingApproval')
    const result = makePlatformSearchResult()
    const allIds = [
      ...result.matches.map((m) => m.snapshot_id!),
      ...result.pendingConfirmation.map((p) => p.snapshot_id!),
    ]

    // Empty or >6 rejected
    const emptyRes = listingApproval.selectPlatformSaveSnapshots(result, [], {
      activeSessionId: 'sess_a',
      cardSessionId: 'sess_a',
      activeHistoryGeneration: 0,
      cardHistoryGeneration: 0,
    })
    assert.equal(emptyRes.ok, false)

    const overSixRes = listingApproval.selectPlatformSaveSnapshots(
      result,
      allIds,
      {
        activeSessionId: 'sess_a',
        cardSessionId: 'sess_a',
        activeHistoryGeneration: 0,
        cardHistoryGeneration: 0,
      },
    )
    assert.equal(overSixRes.ok, false)

    // Cross-session and cross-generation rejected
    const crossSession = listingApproval.selectPlatformSaveSnapshots(
      result,
      [allIds[0]],
      {
        activeSessionId: 'sess_b',
        cardSessionId: 'sess_a',
        activeHistoryGeneration: 0,
        cardHistoryGeneration: 0,
      },
    )
    assert.equal(crossSession.ok, false)

    const crossGen = listingApproval.selectPlatformSaveSnapshots(
      result,
      [allIds[0]],
      {
        activeSessionId: 'sess_a',
        cardSessionId: 'sess_a',
        activeHistoryGeneration: 1,
        cardHistoryGeneration: 0,
      },
    )
    assert.equal(crossGen.ok, false)

    // Mix of match + pending (1..6) allowed and reuses current session via sendMessage
    const posted: Array<{ url: string; body: Record<string, unknown> }> = []
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return makeDummySseResponse()
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        const body = JSON.parse(String(init.body)) as Record<string, unknown>
        posted.push({ url, body })
        return jsonResponse(
          {
            accepted: true,
            deduplicated: false,
            history_generation: 0,
            task: makeTask({ status: 'running' }),
            user_message: {
              id: 2,
              session_id: 'sess_a',
              task_id: 'task_1',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: String(body.text) }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:01:00Z',
            },
            event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
          },
          202,
        )
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    const chosen = [result.matches[0], result.pendingConfirmation[0]]
    const outcome = await ctrl.initiatePlatformSave({
      sessionId: 'sess_a',
      historyGeneration: 0,
      result,
      snapshotIds: chosen.map((c) => c.snapshot_id!),
    })
    assert.equal(outcome.ok, true)
    assert.equal(posted.length, 1)
    assert.equal(
      posted[0]?.url,
      '/api/workspaces/default/sessions/sess_a/messages',
    )
    const promptText = String(posted[0]?.body.text)
    assert.ok(promptText.includes(result.matches[0].snapshot_id!))
    assert.ok(promptText.includes(result.pendingConfirmation[0].snapshot_id!))

    // Cross-session call on controller must fail without posting
    const badOutcome = await ctrl.initiatePlatformSave({
      sessionId: 'sess_other',
      historyGeneration: 0,
      result,
      snapshotIds: [result.matches[0].snapshot_id!],
    })
    assert.equal(badOutcome.ok, false)
    assert.equal(posted.length, 1)
    ctrl.dispose()
  })

  it('renders save_external_candidate preview with source, date, sanitized URL, unverified notice, checkboxes, and all outcome states', async () => {
    const sidA = 'a'.repeat(64)
    const sidB = 'b'.repeat(64)
    const sidC = 'c'.repeat(64)
    const baseCard: ApprovalView = {
      id: 'appr_save_1',
      session_id: 'sess_a',
      workspace_id: 'default',
      task_id: 'task_1',
      tool_call_id: 'save_0',
      tool_name: 'save_external_candidate',
      title: '批量保存平台房源',
      summary: '保存 3 套平台房源快照（按本地快照保存，未实时核验在租状态）',
      arguments: {},
      preview: {
        items: [
          {
            snapshot_id: sidA,
            title: '示例·滨江地铁精装一居',
            city: '杭州',
            monthly_rent_cny: 3800,
            source_name: '示例公寓',
            provider: 'guanyu',
            reference: 'sample_hz_bj_3800',
            url: 'https://example.invalid/listings/a',
            queried_at: '2026-12-16T04:00:00+00:00',
            snapshot_date: '2026-12-16',
            matched_keyword: '地铁',
            verification_note:
              '来源：示例公寓，快照日期 2026-12-16，按本地快照保存，未实时核验在租状态，联系前请先核实',
          },
          {
            snapshot_id: sidB,
            title: '示例·西湖古荡地铁开间',
            city: '杭州',
            monthly_rent_cny: 3950,
            source_name: '示例平台',
            provider: 'beike',
            reference: 'sample_hz_xh_3950',
            url: 'javascript:alert(1)',
            queried_at: '2026-12-16T04:00:00+00:00',
            snapshot_date: '2026-12-16',
            matched_keyword: null,
            verification_note:
              '来源：示例平台，快照日期 2026-12-16，按本地快照保存，未实时核验在租状态，联系前请先核实',
          },
          {
            snapshot_id: sidC,
            title: '示例·西湖文三路一居',
            city: '杭州',
            monthly_rent_cny: 4200,
            source_name: '示例公寓',
            provider: 'guanyu',
            reference: 'sample_hz_xh_4200',
            url: 'https://example.invalid/listings/c',
            queried_at: '2026-12-16T04:00:00+00:00',
            snapshot_date: '2026-12-16',
            matched_keyword: null,
            verification_note:
              '来源：示例公寓，快照日期 2026-12-16，按本地快照保存，未实时核验在租状态，联系前请先核实',
          },
        ],
      },
      status: 'pending',
      result: null,
      trigger_message_id: 2,
      created_at: '2026-12-16T04:00:00Z',
      resolved_at: null,
    }

    const pending = await renderComponent('../src/v2/V2ApprovalCard.vue', {
      card: baseCard,
      actionable: true,
    })
    assert.equal((pending.html.match(/type="checkbox"/g) ?? []).length, 3)
    assert.ok(pending.visibleText.includes('示例公寓'))
    assert.ok(pending.visibleText.includes('2026-12-16'))
    assert.ok(pending.visibleText.includes('未实时核验在租状态'))
    assert.ok(pending.html.includes('https://example.invalid/listings/a'))
    assert.equal(pending.html.includes('javascript:alert(1)'), false)
    assert.match(pending.visibleText, /批准/)

    const partial = await renderComponent('../src/v2/V2ApprovalCard.vue', {
      card: {
        ...baseCard,
        status: 'completed',
        result: {
          status: 'completed',
          outcome: 'partial_success',
          narrowed: true,
          items: [
            {
              snapshot_id: sidA,
              title: '示例·滨江地铁精装一居',
              status: 'saved',
              listing_id: 'list_a',
              rent_quote_conflict: true,
            },
            {
              snapshot_id: sidB,
              title: '示例·西湖古荡地铁开间',
              status: 'failed',
              reason: '该房源业务校验未通过，已回滚该套并保留其余结果',
            },
            {
              snapshot_id: sidC,
              title: '示例·西湖文三路一居',
              status: 'unauthorized',
              reason: '租客未勾选授权保存',
            },
          ],
        },
      },
      actionable: false,
    })
    assert.match(partial.visibleText, /部分成功/)
    assert.match(partial.visibleText, /已保存/)
    assert.match(partial.visibleText, /报价冲突/)
    assert.match(partial.visibleText, /未授权/)
    assert.match(partial.visibleText, /失败/)
    assert.ok(partial.visibleText.includes('该房源业务校验未通过'))
    assert.equal(partial.html.includes('<button'), false)

    const zero = await renderComponent('../src/v2/V2ApprovalCard.vue', {
      card: {
        ...baseCard,
        status: 'failed',
        result: {
          status: 'failed',
          outcome: 'failed',
          narrowed: false,
          items: [
            {
              snapshot_id: sidA,
              title: '示例·滨江地铁精装一居',
              status: 'failed',
              reason: '业务校验未通过',
            },
          ],
        },
      },
      actionable: false,
    })
    assert.match(zero.visibleText, /零套成功|执行失败/)
    assert.ok(zero.visibleText.includes('业务校验未通过'))
  })

  it('renders import_listing 3 layers, distinguishes 0 vs empty, and builds confirmed_fields strictly for explicit confirmations', async () => {
    const listingApproval = await import('../src/v2/listingApproval')

    // 1. No confirmed toggles -> undefined (omitted, never {})
    const none = listingApproval.buildImportConfirmedFieldsPayload([
      { field: 'monthly_rent_cny', confirmed: false, rawValue: '3800' },
      { field: 'agency_fee_cny', confirmed: false, rawValue: '0' },
    ])
    assert.deepEqual(none, { ok: true, confirmedFields: undefined })

    // 2. Zero fee confirmed -> numeric 0 preserved!
    const zeroConfirmed = listingApproval.buildImportConfirmedFieldsPayload([
      { field: 'agency_fee_cny', confirmed: true, rawValue: '0' },
      { field: 'deposit_cny', confirmed: false, rawValue: '' },
    ])
    assert.deepEqual(zeroConfirmed, {
      ok: true,
      confirmedFields: { agency_fee_cny: 0 },
    })

    // 3. Empty checked field -> validation error!
    const emptyChecked = listingApproval.buildImportConfirmedFieldsPayload([
      { field: 'monthly_rent_cny', confirmed: true, rawValue: '' },
    ])
    assert.equal(emptyChecked.ok, false)

    const importCard: ApprovalView = {
      id: 'appr_imp_1',
      session_id: 'sess_a',
      workspace_id: 'default',
      task_id: 'task_1',
      tool_call_id: 'imp_0',
      tool_name: 'import_listing',
      title: '导入候选房源',
      summary: '导入房源：示例·滨江手动导入一居（杭州，3800 元/月）',
      arguments: {},
      preview: {
        source_text: '滨江一室一厅 3800/月 免中介费 联系核实最短租期',
        extracted: {
          title: '示例·滨江手动导入一居',
          city: '杭州',
          district: '滨江区',
          layout: '1室1厅',
          area_sqm: 42,
          monthly_rent_cny: 3800,
          min_lease_months: null,
          address: '滨江区示例路88号',
          monthly_management_fee_cny: null,
          agency_fee_cny: 0,
          deposit_cny: 3800,
        },
      },
      status: 'pending',
      result: null,
      trigger_message_id: 2,
      created_at: '2026-12-16T04:00:00Z',
      resolved_at: null,
    }
    const renderedPending = await renderComponent(
      '../src/v2/V2ApprovalCard.vue',
      {
        card: importCard,
        actionable: true,
      },
    )
    assert.ok(renderedPending.visibleText.includes('来源原文'))
    assert.ok(
      renderedPending.visibleText.includes(
        '滨江一室一厅 3800/月 免中介费 联系核实最短租期',
      ),
    )
    assert.ok(renderedPending.visibleText.includes('模型提取'))
    assert.ok(renderedPending.visibleText.includes('明确确认'))
    assert.ok(renderedPending.visibleText.includes('0 元'))
    assert.ok(renderedPending.visibleText.includes('未提取'))

    const renderedCompleted = await renderComponent(
      '../src/v2/V2ApprovalCard.vue',
      {
        card: {
          ...importCard,
          status: 'completed',
          result: {
            status: 'completed',
            listing_id: 'imp_listing_1',
            confirmed_fields: {
              monthly_rent_cny: {
                source_value: 3800,
                value: 3600,
                confirmed_at: '2026-12-16T08:00:00Z',
              },
              agency_fee_cny: {
                source_value: 0,
                value: 0,
                confirmed_at: '2026-12-16T08:00:00Z',
              },
            },
          },
        },
        actionable: false,
      },
    )
    assert.ok(renderedCompleted.visibleText.includes('3600'))
    assert.ok(renderedCompleted.visibleText.includes('0 元'))
  })

  it('shows save outcome in the tool result badge while preserving other outcome labels', async () => {
    const renderSaveToolResult = (
      details: Record<string, unknown>,
      isError = false,
    ) =>
      renderComponent('../src/v2/V2MessageItem.vue', {
        message: {
          id: 10,
          session_id: 'sess_a',
          task_id: 'task_1',
          role: 'tool_result',
          kind: 'tool_result',
          content: [
            {
              type: 'tool_result',
              tool_call_id: 'save_0',
              name: 'save_external_candidate',
              content: '{}',
              is_error: isError,
            },
          ],
          details,
          attachments: [],
          usage: null,
          stop_reason: null,
          truncated: false,
          created_at: '2026-12-16T04:01:00Z',
        } satisfies MessageView,
      })

    const partial = await renderSaveToolResult({
      status: 'completed',
      outcome: 'partial_success',
      narrowed: false,
      items: [
        {
          snapshot_id: 'a'.repeat(64),
          title: '房源A',
          status: 'saved',
          listing_id: 'listing_a',
        },
        {
          snapshot_id: 'b'.repeat(64),
          title: '房源B',
          status: 'failed',
          reason: '业务校验未通过',
        },
        {
          snapshot_id: 'c'.repeat(64),
          title: '房源C',
          status: 'unauthorized',
          reason: '未勾选授权',
        },
      ],
    })
    assert.match(partial.visibleText, /部分成功：已保存 1 套，失败 1 套/)
    assert.match(partial.html, /class="badge badge-warning">部分成功<\/span>/)
    assert.match(partial.html, /class="badge">未授权<\/span>/)

    const fullSuccess = await renderSaveToolResult({
      status: 'completed',
      outcome: 'success',
      narrowed: false,
      items: [
        {
          snapshot_id: 'd'.repeat(64),
          title: '房源D',
          status: 'saved',
          listing_id: 'listing_d',
        },
      ],
    })
    assert.match(fullSuccess.html, /class="badge badge-success">成功<\/span>/)

    const failure = await renderSaveToolResult(
      {
        status: 'failed',
        outcome: 'failed',
        narrowed: false,
        items: [
          {
            snapshot_id: 'e'.repeat(64),
            title: '房源E',
            status: 'failed',
            reason: '业务校验未通过',
          },
        ],
      },
      true,
    )
    assert.match(failure.html, /class="badge badge-error">失败<\/span>/)

    const otherTool = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: {
        id: 11,
        session_id: 'sess_a',
        task_id: 'task_1',
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'search_0',
            name: 'search_listings',
            content: '{}',
            is_error: false,
          },
        ],
        details: null,
        attachments: [],
        usage: null,
        stop_reason: null,
        truncated: false,
        created_at: '2026-12-16T04:01:00Z',
      } satisfies MessageView,
    })
    assert.match(otherTool.html, /class="badge badge-success">成功<\/span>/)
  })

  it('handles decision options, 422 without resync, delayed 202 after SSE terminal, and skipped tool_result display', async () => {
    const sidA = 'a'.repeat(64)
    const saveCard: ApprovalView = {
      id: 'a_save',
      session_id: 'sess_a',
      workspace_id: 'default',
      task_id: 'task_1',
      tool_call_id: 'save_0',
      tool_name: 'save_external_candidate',
      title: '批量保存平台房源',
      summary: '保存 1 套',
      arguments: {},
      preview: { items: [{ snapshot_id: sidA, title: '房源A' }] },
      status: 'pending',
      result: null,
      trigger_message_id: 2,
      created_at: '2026-12-16T04:00:00Z',
      resolved_at: null,
    }

    const calls: Array<Record<string, unknown>> = []
    let snapshotFetches = 0
    let attempt = 0
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return makeDummySseResponse()
      if (init?.method === 'POST' && url.includes('/decision')) {
        attempt += 1
        const body = JSON.parse(String(init.body)) as Record<string, unknown>
        calls.push(body)
        if (attempt === 1) {
          return jsonResponse(
            {
              detail: {
                code: 'invalid_decision',
                message: 'selected_snapshot_ids 必须为非空列表。',
              },
            },
            422,
          )
        }
        return jsonResponse({ ...saveCard, status: 'executing' }, 202)
      }
      snapshotFetches += 1
      return jsonResponse(
        makeView({
          active_task: makeTask(),
          pending_approval: saveCard,
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    assert.equal(snapshotFetches, 1)

    // Empty selected_snapshot_ids blocked locally without calling fetch
    await ctrl.decideApproval('a_save', 'approve', {
      selected_snapshot_ids: [],
    })
    assert.equal(calls.length, 0)
    assert.ok(ctrl.errorMessage.includes('至少勾选'))

    // 422 from server preserves pending card without resync
    await ctrl.decideApproval('a_save', 'approve', {
      selected_snapshot_ids: [sidA],
    })
    assert.equal(calls.length, 1)
    assert.deepEqual(calls[0]?.selected_snapshot_ids, [sidA])
    assert.equal(snapshotFetches, 1)
    assert.equal(ctrl.state.pendingApproval?.status, 'pending')
    assert.ok(ctrl.errorMessage.includes('selected_snapshot_ids'))

    // Skipped tool result reflects replan wording instead of "任务已停止"
    const skipped = parseToolErrorDetails(
      { status: 'skipped', executed: false, tool_name: 'search_listings' },
      'search_listings',
      '原计划已跳过，请重新规划。',
    )
    assert.equal(skipped?.status, 'skipped')
    assert.ok(skipped?.message.includes('原计划已跳过'))

    // Delayed 202 executing after SSE completed cannot revert card status
    let state = applySessionSnapshot(
      createEmptySessionState(),
      makeView({ active_task: makeTask(), pending_approval: saveCard }),
      'replace',
    )
    state = applySessionEvent(state, {
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'approval.updated',
      payload: {
        approval: {
          ...saveCard,
          status: 'completed',
          result: {
            status: 'completed',
            outcome: 'success',
            narrowed: false,
            items: [],
          },
        },
      },
    }).state
    state = applyApproval(state, { ...saveCard, status: 'executing' })
    assert.equal(state.pendingApproval, null)
    assert.equal(state.approvalHistory[0]?.status, 'completed')

    const msgRes = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: {
        id: 9,
        session_id: 'sess_a',
        task_id: 'task_1',
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'followup_0',
            name: 'search_listings',
            content: '原计划已跳过，请重新规划。',
            is_error: true,
          },
        ],
        details: {
          status: 'skipped',
          executed: false,
          tool_name: 'search_listings',
        },
        attachments: [],
        usage: null,
        stop_reason: null,
        truncated: false,
        created_at: '2026-12-16T04:01:00Z',
      } satisfies MessageView,
    })
    assert.ok(msgRes.visibleText.includes('原计划已跳过'))

    // save_external_candidate & import_listing tool_result render human-readable summaries without raw JSON
    const saveToolMsg = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: {
        id: 10,
        session_id: 'sess_a',
        task_id: 'task_1',
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'save_0',
            name: 'save_external_candidate',
            content: '{}',
            is_error: false,
          },
        ],
        details: {
          status: 'completed',
          outcome: 'partial_success',
          narrowed: false,
          items: [
            {
              snapshot_id: sidA,
              title: '房源A',
              status: 'saved',
              listing_id: 'l_a',
              rent_quote_conflict: true,
            },
            {
              snapshot_id: 'b'.repeat(64),
              title: '房源B',
              status: 'failed',
              reason: '业务校验未通过',
            },
          ],
        },
        attachments: [],
        usage: null,
        stop_reason: null,
        truncated: false,
        created_at: '2026-12-16T04:01:00Z',
      } satisfies MessageView,
    })
    assert.ok(saveToolMsg.visibleText.includes('部分成功'))
    assert.ok(saveToolMsg.visibleText.includes('报价冲突'))
    assert.ok(saveToolMsg.visibleText.includes('业务校验未通过'))
    assert.equal(saveToolMsg.html.includes('查看工具输出'), false)

    // Existing preference/memory approval card remains compatible and omits #66 fields
    const prefCard: ApprovalView = {
      id: 'a_pref',
      session_id: 'sess_a',
      workspace_id: 'default',
      task_id: 'task_1',
      tool_call_id: 'pref_0',
      tool_name: 'update_workspace_preferences',
      title: '修改长期找房条件',
      summary: '修改月租上限',
      arguments: {},
      preview: {
        before: { max_monthly_rent_cny: 4500 },
        after: { max_monthly_rent_cny: 4000 },
      },
      status: 'pending',
      result: null,
      trigger_message_id: 2,
      created_at: '2026-12-16T04:00:00Z',
      resolved_at: null,
    }
    const prefHtml = await renderComponent('../src/v2/V2ApprovalCard.vue', {
      card: prefCard,
      actionable: true,
    })
    assert.match(prefHtml.visibleText, /4500.*4000/)

    // CSS keeps mobile responsive tap targets for platform save bar & approval controls
    const css = readFileSync(
      fileURLToPath(new URL('../src/v2/v2.css', import.meta.url)),
      'utf8',
    )
    assert.match(css, /\.v2-platform-save-bar\s*\{/)
    assert.match(
      css,
      /\.v2-platform-save-btn,\s*\.v2-platform-save-clear\s*\{[^}]*min-height:\s*44px/s,
    )
    ctrl.dispose()
  })
})
