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
  applySessionEvent,
  applySessionSnapshot,
  createEmptySessionState,
} from '../src/v2/state'
import {
  buildOrderedToolProgress,
  formatSafeJson,
  parseSearchResultDetails,
  sanitizeExternalUrl,
} from '../src/v2/toolDisplay'
import type {
  MessageView,
  SessionEvent,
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
            id: `v2-tool-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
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

const makeSummary = (overrides?: Partial<SessionSummary>): SessionSummary => ({
  id: 'sess_1',
  workspace_id: 'default',
  title: '找房核验',
  archived: false,
  history_generation: 0,
  compaction_count: 0,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const makeTask = (overrides?: Partial<TaskView>): TaskView => ({
  id: 'task_1',
  session_id: 'sess_1',
  client_request_id: 'req_1',
  history_generation: 0,
  status: 'running',
  step_count: 1,
  stop_requested: false,
  error_code: null,
  error_message: null,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const makeMessage = (
  overrides: Partial<MessageView> & { id: number },
): MessageView => ({
  session_id: 'sess_1',
  task_id: 'task_1',
  role: 'assistant',
  kind: 'assistant',
  content: [],
  details: null,
  attachments: [],
  usage: null,
  stop_reason: null,
  truncated: false,
  created_at: '2026-12-16T04:00:01.000000Z',
  ...overrides,
})

const makeSnapshot = (overrides?: Partial<SessionView>): SessionView => ({
  session: makeSummary(),
  messages: [],
  has_more: false,
  next_before_message_id: null,
  active_task: makeTask(),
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
  event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
  model_configured: true,
  model_config_hint: null,
  ...overrides,
})

const makeProgressEvent = (
  seq: number,
  payload: Record<string, unknown>,
  overrides?: Partial<SessionEvent>,
): SessionEvent => ({
  event_id: `buf_1:${seq}`,
  buffer_instance_id: 'buf_1',
  seq,
  session_id: 'sess_1',
  history_generation: 0,
  type: 'tool.progress',
  payload: {
    task_id: 'task_1',
    batch_message_id: 2,
    step_number: 1,
    tool_call_id: 'call_0',
    tool_name: 'search_listings',
    call_index: 0,
    completion_order: null,
    status: 'started',
    stage: 'started',
    summary: null,
    details: null,
    is_error: false,
    duration_ms: null,
    ...payload,
  },
  ...overrides,
})

function controllableSse() {
  const encoder = new TextEncoder()
  let controller!: ReadableStreamDefaultController<Uint8Array>
  let cancelled = false
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c
    },
    cancel() {
      cancelled = true
    },
  })
  return {
    response: new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
    }),
    push(event: SessionEvent) {
      if (cancelled) return
      const prefix =
        event.type === 'sync_required' ? '' : `id: ${event.event_id}\n`
      controller.enqueue(
        encoder.encode(
          `${prefix}event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`,
        ),
      )
    },
    isCancelled: () => cancelled,
  }
}

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
  }
}

function buildRichPlatformDetails(): Record<string, unknown> {
  return {
    scope: 'platform',
    source_label: '外部平台房源',
    summary:
      '外部平台房源：合格 1 套，待补全 1 套，排除 2 套（第 1 页，部分来源结果）',
    applied_criteria: {
      long_term: {
        city: '杭州',
        max_monthly_rent_cny: 4000,
        lease_months: 6,
        destination_address: '滨江区网商路599号',
      },
      effective: {
        city: '杭州',
        max_monthly_rent_cny: 4000,
        lease_months: 6,
        district: '滨江区',
        district_max_rent_overrides: { 滨江区: 4500 },
        exclude_ids: ['ref_3900'],
        keyword: '地铁',
        destination_address: '滨江区网商路599号',
        page: 1,
        page_size: 20,
        sort_by: 'rent_asc',
      },
      temporary_overrides: {
        district: '滨江区',
        district_max_rent_overrides: { 滨江区: 4500 },
        exclude_ids: ['ref_3900'],
      },
    },
    empty_reason: null,
    partial: true,
    cache_status: 'live',
    source_statuses: [
      {
        provider: 'guanyu',
        label: '龙湖冠寓',
        status: 'ok',
        count: 4,
        cache_status: 'live',
        message: null,
        setup_command: 'uv run secret-login-command',
        stale: false,
        revalidating: false,
        updated_at: '2026-12-16T04:00:00Z',
      },
      {
        provider: 'fang',
        label: '房天下',
        status: 'unavailable',
        count: 0,
        cache_status: 'none',
        message: '请求超时',
        setup_command: 'uv run fang-internal-secret',
        stale: true,
        revalidating: false,
        updated_at: null,
      },
    ],
    district_search: {
      mode: 'district_priority',
      destination_address: '滨江区网商路599号',
      company_district: '滨江区',
      adjacent_districts: ['西湖区'],
      used_city_fallback: false,
      sort_basis: 'district_then_rent',
      available_districts: ['滨江区', '西湖区'],
      effective_districts: ['滨江区'],
    },
    stats: {
      total_candidates_scanned: 4,
      matched_count: 1,
      pending_count: 1,
      excluded_count: 2,
      cheapest_qualified: {
        id: 'p_bj_4400',
        title: '滨江江景大一居',
        monthly_rent_cny: 4400,
        district: '滨江区',
        snapshot_date: '2026-12-16',
        source_kind: 'external',
        stats_scope: 'partial_query_page',
      },
      cheapest_pending: {
        id: 'p_bj_3100_unknown',
        title: '滨江未知租期低价房',
        monthly_rent_cny: 3100,
        district: '滨江区',
        snapshot_date: '2026-12-15',
        source_kind: 'demo',
        stats_scope: 'partial_query_page',
        missing_fields: ['min_lease_months'],
      },
      scope_coverage: 'page',
      is_partial_page: true,
      page: 1,
      page_size: 20,
      has_more: true,
      stats_scope: 'partial_query_page',
      display_scope: 'query_page_slice',
      matched_returned_count: 1,
      pending_returned_count: 1,
    },
    partial_failures: [
      {
        code: 'source_auth_required',
        reason: '外部平台需要完成平台连接授权后才能查询。',
        message:
          'cookie missing at C:\\secret\\cookie.json; run uv run auth-secret',
        setup_command: 'uv run auth-secret',
        host_path: '/host/private',
      },
    ],
    matches: [
      {
        id: 'p_bj_4400',
        title: '滨江江景大一居',
        city: '杭州',
        district: '滨江区',
        layout: '1室1厅',
        area_sqm: 38,
        monthly_rent_cny: 4400,
        min_lease_months: 6,
        source_kind: 'external',
        source_name: '龙湖冠寓',
        snapshot_date: '2026-12-16',
        availability_status: 'available',
        verification_status: 'quote_conflict',
        needs_verification: true,
        verification_note:
          '报价冲突：已确认月租 4400 元，平台最新区间 4500-4600 元，请核对',
        rent_quote_conflict: true,
        confirmed_fields: ['monthly_rent_cny'],
        known_costs: {
          monthly_known_total_cny: 4550,
          first_month_known_outlay_cny: 8950,
          unknown_fields: ['agency_fee_cny'],
        },
        location_status: 'has_address',
        commute: {
          status: 'ok',
          duration_seconds: 1500,
          distance_meters: 4200,
          coord_precision: 'exact',
        },
        dealbreaker_conflicts: ['绝不接受顶楼'],
        source_note: '按 2026-12-16 查询快照展示',
        provider: 'guanyu',
        reference: 'ref_4400',
        queried_at: '2026-12-16T04:00:00Z',
        rent_range: [4500, 4600],
        snapshot_fallback: true,
        match_tier: 'exact',
        floor: '顶楼',
        tags: ['近地铁', '电梯'],
        url: 'https://example.com/gy/4400',
        photo_url: 'https://example.com/secret-host-photo.jpg',
        platform_snapshots: { secret: 'MUST_NOT_RENDER' },
        request_hash: 'hash_secret_123',
        boot_id: 'boot_secret_456',
        structured: { hidden: 'STRUCTURED_SECRET' },
        data_base64: 'BASE64_SECRET_PAYLOAD',
        sha256: 'SHA256_SECRET_DIGEST',
        signature: 'SIG_SECRET_VALUE',
        meta_json: '{"secret":"meta"}',
        active_task_slot: 1,
        workspace_state_hash: 'ws_hash_secret',
      },
    ],
    pending_confirmation: [
      {
        id: 'p_bj_3100_unknown',
        title: '滨江未知租期低价房',
        city: '杭州',
        district: '滨江区',
        layout: '1室0厅',
        area_sqm: 25,
        monthly_rent_cny: 3100,
        min_lease_months: null,
        source_kind: 'demo',
        source_name: '演示房源',
        snapshot_date: '2026-11-01',
        availability_status: 'unknown',
        verification_status: 'demo_snapshot_unverified',
        needs_verification: true,
        verification_note:
          '演示房源历史快照（2026-11-01），不代表当前真实在租信息，联系前请先核实',
        rent_quote_conflict: false,
        confirmed_fields: [],
        known_costs: {
          monthly_known_total_cny: 3100,
          first_month_known_outlay_cny: 3100,
          unknown_fields: [
            'monthly_management_fee_cny',
            'agency_fee_cny',
            'deposit_cny',
          ],
        },
        location_status: 'missing_address_and_district',
        commute: {
          status: 'missing_origin',
          duration_seconds: null,
          distance_meters: null,
          coord_precision: null,
          reason: '缺少地址与有效区位，未合成坐标或距离',
        },
        dealbreaker_conflicts: [],
        missing_fields: ['min_lease_months'],
        url: 'javascript:alert(1)',
      },
    ],
    excluded: [
      {
        id: 'p_bj_3900',
        title: '滨江地铁精装一居',
        city: '杭州',
        district: '滨江区',
        monthly_rent_cny: 3900,
        min_lease_months: 6,
        source_kind: 'external',
        source_name: '龙湖冠寓',
        snapshot_date: '2026-12-16',
        availability_status: 'unknown',
        verification_status: 'platform_snapshot',
        needs_verification: false,
        verification_note: null,
        rent_quote_conflict: false,
        confirmed_fields: [],
        known_costs: {
          monthly_known_total_cny: 3900,
          first_month_known_outlay_cny: 3900,
          unknown_fields: ['deposit_cny'],
        },
        location_status: 'district_only',
        commute: {
          status: 'missing_origin',
          duration_seconds: null,
          distance_meters: null,
          coord_precision: null,
          reason: '仅有行政区位，缺少详细地址，未估算精确通勤耗时',
        },
        dealbreaker_conflicts: [],
        provider: 'guanyu',
        reference: 'ref_3900',
        exclusion_reasons: [
          {
            code: 'excluded_by_request',
            label: '仅本次排除',
            detail: '租客要求本次排除该房源（未修改工作区长期条件或预约）',
          },
        ],
      },
      {
        id: 'h_xh_4400',
        title: '西湖地铁一居',
        city: '杭州',
        district: '西湖区',
        monthly_rent_cny: 4400,
        min_lease_months: 6,
        source_kind: 'manual',
        source_name: '用户手动录入',
        snapshot_date: '2026-12-12',
        availability_status: 'off_market',
        verification_status: 'off_market',
        needs_verification: true,
        verification_note: '该房源已标记下架，不可新建或改期看房预约',
        rent_quote_conflict: false,
        confirmed_fields: [],
        known_costs: {
          monthly_known_total_cny: 4400,
          first_month_known_outlay_cny: 4400,
          unknown_fields: [],
        },
        location_status: 'has_address',
        commute: {
          status: 'not_requested',
          duration_seconds: null,
          distance_meters: null,
          coord_precision: null,
        },
        dealbreaker_conflicts: [],
        exclusion_reasons: [
          {
            code: 'over_budget',
            label: '超出预算',
            detail: '月租 4400 元高于当前预算 4000 元',
          },
        ],
      },
    ],
    warnings: [
      '结果包含演示房源历史快照，不代表当前真实在租状态，联系前请先核实。',
      '存在已确认月租与平台最新报价区间不一致的报价冲突，请核对。',
      '部分房源命中硬性雷区关键词，需进一步核实。',
      '平台仅返回当前查询页（第 1 页）且部分来源失败或未完成，无全站抓全证据；数量与最低月租仅基于本次成功返回记录，不代表平台全量最低价。 当前展示为本页分页子集。',
    ],
    platform_snapshots: { 'guanyu:ref_4400': { secret: 'TOP_LEVEL_SECRET' } },
    structured: { host_only: 'TOP_LEVEL_STRUCTURED' },
    call_index: 1,
    completion_order: 2,
    tool_call_id: 't3_plat',
    tool_name: 'search_listings',
    duration_ms: 128,
    is_error: false,
  }
}

describe('v2/tool.progress state transitions', () => {
  it('tracks concurrent tool calls distinctly by task+batch+call_index+tool_call_id and orders by actual completion order', () => {
    const batchMsg = makeMessage({
      id: 2,
      content: [
        {
          type: 'tool_call',
          id: 't3_plat',
          name: 'search_listings',
          arguments: { scope: 'platform', district: '滨江' },
        },
        {
          type: 'tool_call',
          id: 't3_ws',
          name: 'search_listings',
          arguments: { scope: 'workspace' },
        },
      ],
    })
    let state = applySessionSnapshot(
      createEmptySessionState(),
      makeSnapshot({ messages: [batchMsg] }),
      'replace',
    )

    state = applySessionEvent(
      state,
      makeProgressEvent(3, {
        tool_call_id: 't3_plat',
        call_index: 0,
        status: 'started',
        stage: 'started',
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(4, {
        tool_call_id: 't3_ws',
        call_index: 1,
        status: 'started',
        stage: 'started',
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(5, {
        tool_call_id: 't3_plat',
        call_index: 0,
        status: 'progress',
        stage: 'source_started',
        summary: '正在查询外部平台房源（杭州）',
        details: {
          scope: 'platform',
          city: '杭州',
          providers: ['guanyu', 'fang'],
        },
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(6, {
        tool_call_id: 't3_plat',
        call_index: 0,
        status: 'progress',
        stage: 'source_completed',
        summary: '龙湖冠寓 返回 1 套',
        details: {
          scope: 'platform',
          provider: 'guanyu',
          source_status: {
            provider: 'guanyu',
            label: '龙湖冠寓',
            status: 'ok',
            count: 1,
            cache_status: 'live',
            setup_command: 'SHOULD_STRIP',
          },
        },
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(7, {
        tool_call_id: 't3_plat',
        call_index: 0,
        status: 'progress',
        stage: 'source_completed',
        summary: '房天下 查询异常：请求超时',
        details: {
          scope: 'platform',
          provider: 'fang',
          source_status: {
            provider: 'fang',
            label: '房天下',
            status: 'unavailable',
            count: 0,
            message: '请求超时',
          },
        },
      }),
    ).state
    // call_index 1 finishes FIRST (completion_order = 1) while call_index 0 is still running.
    state = applySessionEvent(
      state,
      makeProgressEvent(8, {
        tool_call_id: 't3_ws',
        call_index: 1,
        completion_order: 1,
        status: 'completed',
        stage: 'completed',
        summary: '工作区候选房源：合格 1 套，待补全 0 套，排除 0 套',
        details: { scope: 'workspace', duration_ms: 12 },
        duration_ms: 12,
      }),
    ).state

    const ordered = buildOrderedToolProgress(state.toolProgress)
    assert.equal(ordered.length, 2)
    assert.equal(ordered[0].toolCallId, 't3_ws')
    assert.equal(ordered[0].completionOrder, 1)
    assert.equal(ordered[0].callIndex, 1)
    assert.equal(ordered[0].scope, 'workspace')
    assert.equal(ordered[1].toolCallId, 't3_plat')
    assert.equal(ordered[1].completionOrder, null)
    assert.equal(ordered[1].scope, 'platform')
    assert.deepEqual(
      ordered[1].sourceStatuses.map((s) => s.provider),
      ['guanyu', 'fang'],
    )
    assert.equal('setup_command' in ordered[1].sourceStatuses[0], false)

    // Duplicate seq is ignored cleanly.
    const dup = applySessionEvent(
      state,
      makeProgressEvent(8, {
        tool_call_id: 't3_ws',
        call_index: 1,
        completion_order: 1,
        status: 'completed',
        stage: 'completed',
        summary: 'duplicate',
      }),
    )
    assert.equal(
      dup.state.toolProgress[ordered[0].key].summary,
      ordered[0].summary,
    )

    // Higher-seq downgrade event (started/progress after completed) must NOT overwrite completion.
    const downgraded = applySessionEvent(
      state,
      makeProgressEvent(9, {
        tool_call_id: 't3_ws',
        call_index: 1,
        status: 'progress',
        stage: 'workspace_search',
        summary: 'late progress',
      }),
    )
    assert.equal(
      downgraded.state.toolProgress[ordered[0].key].status,
      'completed',
    )
    assert.equal(
      downgraded.state.toolProgress[ordered[0].key].completionOrder,
      1,
    )

    // Committing formal result for t3_ws removes only t3_ws progress, keeping t3_plat alive.
    const wsCommitted = makeMessage({
      id: 3,
      role: 'tool_result',
      kind: 'tool_result',
      content: [
        {
          type: 'tool_result',
          tool_call_id: 't3_ws',
          name: 'search_listings',
          content: '{}',
          is_error: false,
        },
      ],
      details: {
        scope: 'workspace',
        source_label: '工作区候选房源',
        summary: '工作区候选房源：合格 1 套，待补全 0 套，排除 0 套',
        call_index: 1,
        completion_order: 1,
        tool_call_id: 't3_ws',
        tool_name: 'search_listings',
        duration_ms: 12,
        is_error: false,
      },
    })
    state = applySessionEvent(downgraded.state, {
      event_id: 'buf_1:10',
      buffer_instance_id: 'buf_1',
      seq: 10,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: { replaces_temp_message_id: null, message: wsCommitted },
    }).state

    const remaining = buildOrderedToolProgress(state.toolProgress)
    assert.equal(remaining.length, 1)
    assert.equal(remaining[0].toolCallId, 't3_plat')
    assert.equal(state.messages.at(-1)?.id, 3)

    // Late tool.progress for already-committed t3_ws must not resurrect a ghost card.
    state = applySessionEvent(
      state,
      makeProgressEvent(11, {
        tool_call_id: 't3_ws',
        call_index: 1,
        status: 'progress',
        stage: 'workspace_search',
        summary: 'ghost',
      }),
    ).state
    assert.equal(buildOrderedToolProgress(state.toolProgress).length, 1)
  })

  it('distinguishes identical tool_call_id reused across batches and replaces only the matching batch entry', () => {
    const batch1 = makeMessage({
      id: 2,
      content: [
        {
          type: 'tool_call',
          id: 'dup_call',
          name: 'search_listings',
          arguments: { scope: 'workspace' },
        },
      ],
    })
    const batch2 = makeMessage({
      id: 5,
      content: [
        {
          type: 'tool_call',
          id: 'dup_call',
          name: 'search_listings',
          arguments: { scope: 'platform' },
        },
      ],
    })
    let state = applySessionSnapshot(
      createEmptySessionState(),
      makeSnapshot({ messages: [batch1, batch2] }),
      'replace',
    )

    state = applySessionEvent(
      state,
      makeProgressEvent(3, {
        batch_message_id: 2,
        tool_call_id: 'dup_call',
        call_index: 0,
        status: 'progress',
        stage: 'workspace_search',
        details: { scope: 'workspace' },
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(4, {
        batch_message_id: 5,
        tool_call_id: 'dup_call',
        call_index: 0,
        status: 'progress',
        stage: 'source_started',
        details: { scope: 'platform', providers: ['guanyu'] },
      }),
    ).state

    assert.equal(buildOrderedToolProgress(state.toolProgress).length, 2)

    // Also distinguishes two calls in the same batch sharing tool_call_id via call_index.
    state = applySessionEvent(
      state,
      makeProgressEvent(5, {
        batch_message_id: 5,
        tool_call_id: 'dup_call',
        call_index: 1,
        status: 'started',
        stage: 'started',
      }),
    ).state
    assert.equal(buildOrderedToolProgress(state.toolProgress).length, 3)

    // Committing result id=3 belongs to batch1 (id=2), leaving batch2 (id=5) entries intact.
    state = applySessionEvent(state, {
      event_id: 'buf_1:6',
      buffer_instance_id: 'buf_1',
      seq: 6,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: makeMessage({
          id: 3,
          role: 'tool_result',
          kind: 'tool_result',
          content: [
            {
              type: 'tool_result',
              tool_call_id: 'dup_call',
              name: 'search_listings',
              content: '{}',
              is_error: false,
            },
          ],
          details: {
            tool_call_id: 'dup_call',
            call_index: 0,
            completion_order: 1,
            tool_name: 'search_listings',
            duration_ms: 5,
            is_error: false,
          },
        }),
      },
    }).state

    const after = buildOrderedToolProgress(state.toolProgress)
    assert.equal(after.length, 2)
    assert.ok(after.every((entry) => entry.batchMessageId === 5))
  })

  it('clears tool progress on terminal task.updated and snapshot replace/resync while keeping it on prepend', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      makeSnapshot({
        messages: [makeMessage({ id: 20 })],
        has_more: true,
        next_before_message_id: 20,
      }),
      'replace',
    )
    state = applySessionEvent(
      state,
      makeProgressEvent(3, {
        batch_message_id: 20,
        tool_call_id: 'live_call',
        call_index: 0,
        status: 'progress',
        stage: 'source_started',
        details: { scope: 'platform', providers: ['guanyu'] },
      }),
    ).state
    assert.equal(Object.keys(state.toolProgress).length, 1)

    // Prepend preserves live progress.
    state = applySessionSnapshot(
      state,
      makeSnapshot({
        messages: [makeMessage({ id: 1 })],
        has_more: false,
        next_before_message_id: null,
      }),
      'prepend',
    )
    assert.equal(Object.keys(state.toolProgress).length, 1)

    // Terminal task clears progress and blocks late progress resurrection.
    const ended = applySessionEvent(state, {
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: { task: makeTask({ status: 'completed' }) },
    }).state
    assert.equal(Object.keys(ended.toolProgress).length, 0)

    const lateAfterEnd = applySessionEvent(
      ended,
      makeProgressEvent(5, {
        batch_message_id: 20,
        tool_call_id: 'live_call',
        call_index: 0,
        status: 'progress',
        stage: 'source_completed',
      }),
    ).state
    assert.equal(Object.keys(lateAfterEnd.toolProgress).length, 0)

    // Resync clears stale progress completely.
    const resynced = applySessionSnapshot(
      state,
      makeSnapshot({
        messages: [makeMessage({ id: 20 })],
        active_task: makeTask(),
        event_cursor: { buffer_instance_id: 'buf_2', seq: 1 },
      }),
      'resync',
    )
    assert.equal(Object.keys(resynced.toolProgress).length, 0)
  })

  it('cleans up tool progress on session switch and ignores cross-session or sync_required stale progress', async () => {
    const streamA = controllableSse()
    const streamB = controllableSse()
    let sseOpen = 0

    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        sseOpen += 1
        return sseOpen === 1 ? streamA.response : streamB.response
      }
      if (url.includes('/sess_b')) {
        return new Response(
          JSON.stringify(
            makeSnapshot({
              session: makeSummary({ id: 'sess_b', title: '会话 B' }),
              active_task: null,
              event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
            }),
          ),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      return new Response(JSON.stringify(makeSnapshot()), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_1')

    streamA.push(
      makeProgressEvent(3, {
        tool_call_id: 'a_call',
        status: 'progress',
        stage: 'source_started',
        summary: '会话 A 查询中',
        details: { scope: 'platform', providers: ['guanyu'] },
      }),
    )
    await flushMicrotasks()
    assert.equal(Object.keys(ctrl.state.toolProgress).length, 1)

    await ctrl.openSession('default', 'sess_b')
    assert.equal(streamA.isCancelled(), true)
    assert.equal(Object.keys(ctrl.state.toolProgress).length, 0)

    // Cross-session event on old stream or wrong session_id never leaks into sess_b.
    streamA.push(
      makeProgressEvent(4, {
        tool_call_id: 'leak_call',
        summary: 'LEAK',
      }),
    )
    streamB.push(
      makeProgressEvent(
        1,
        { tool_call_id: 'wrong_sess', summary: 'LEAK_B' },
        { session_id: 'sess_1' },
      ),
    )
    await flushMicrotasks()
    assert.equal(Object.keys(ctrl.state.toolProgress).length, 0)

    ctrl.dispose()
  })
})

describe('v2/toolDisplay and Vue SSR rendering', () => {
  it('sanitizes forbidden internal fields and unsafe URLs', () => {
    const clean = formatSafeJson({
      scope: 'platform',
      platform_snapshots: { secret: true },
      structured: { secret: true },
      setup_command: 'login',
      data_base64: 'AAA',
      sha256: 'abc',
      signature: 'sig',
      request_hash: 'rh',
      boot_id: 'bid',
      meta_json: '{}',
      active_task_slot: 1,
      workspace_state_hash: 'wsh',
      nested: { ok: 1, structured_json: '{}' },
    })
    assert.ok(clean.includes('"scope": "platform"'))
    assert.ok(clean.includes('"ok": 1'))
    for (const forbidden of [
      'platform_snapshots',
      'structured',
      'structured_json',
      'setup_command',
      'data_base64',
      'sha256',
      'signature',
      'request_hash',
      'boot_id',
      'meta_json',
      'active_task_slot',
      'workspace_state_hash',
    ]) {
      assert.equal(clean.includes(forbidden), false, `leaked ${forbidden}`)
    }

    assert.equal(
      sanitizeExternalUrl('https://example.com/gy/4400'),
      'https://example.com/gy/4400',
    )
    assert.equal(sanitizeExternalUrl('javascript:alert(1)'), null)
    assert.equal(sanitizeExternalUrl('data:text/html,hi'), null)

    const parsed = parseSearchResultDetails(buildRichPlatformDetails())
    assert.ok(parsed)
    assert.equal(parsed.scope, 'platform')
    assert.equal(parsed.stats.stats_scope, 'partial_query_page')
    assert.equal(parsed.stats.display_scope, 'query_page_slice')
    assert.equal(parsed.stats.matched_returned_count, 1)
    assert.equal(parsed.stats.pending_returned_count, 1)
    assert.equal(
      parsed.stats.cheapest_qualified?.stats_scope,
      'partial_query_page',
    )
    assert.equal(
      parsed.stats.cheapest_pending?.stats_scope,
      'partial_query_page',
    )
    assert.deepEqual(parsed.partial_failures, [
      {
        code: 'source_auth_required',
        reason: '外部平台需要完成平台连接授权后才能查询。',
      },
    ])
    assert.equal(parsed.matches[0].url, 'https://example.com/gy/4400')
    assert.equal(parsed.pendingConfirmation[0].url, null)
  })

  it('renders V2ToolProgressCard with source statuses, call/completion indices, and no internal fields', async () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      makeSnapshot(),
      'replace',
    )
    state = applySessionEvent(
      state,
      makeProgressEvent(3, {
        tool_call_id: 't3_plat',
        call_index: 0,
        status: 'progress',
        stage: 'source_completed',
        summary: '房天下 查询异常：请求超时',
        details: {
          scope: 'platform',
          provider: 'fang',
          source_status: {
            provider: 'fang',
            label: '房天下',
            status: 'unavailable',
            count: 0,
            message: '请求超时',
            setup_command: 'SECRET_SETUP_CMD',
          },
        },
      }),
    ).state
    state = applySessionEvent(
      state,
      makeProgressEvent(4, {
        tool_call_id: 't3_ws',
        call_index: 1,
        completion_order: 1,
        status: 'completed',
        stage: 'completed',
        summary: '工作区候选房源：合格 1 套',
        details: { scope: 'workspace', duration_ms: 15 },
        duration_ms: 15,
      }),
    ).state

    const entries = buildOrderedToolProgress(state.toolProgress)
    const { html, visibleText } = await renderComponent(
      '../src/v2/V2ToolProgressCard.vue',
      { entry: entries[0] },
    )
    assert.ok(visibleText.includes('工作区候选房源'))
    assert.ok(visibleText.includes('调用 #2'))
    assert.ok(visibleText.includes('完成 #1'))
    assert.ok(visibleText.includes('t3_ws'))
    assert.ok(visibleText.includes('15 ms'))
    assert.ok(html.includes('data-call-index="1"'))
    assert.ok(html.includes('data-completion-order="1"'))

    const plat = await renderComponent('../src/v2/V2ToolProgressCard.vue', {
      entry: entries[1],
    })
    assert.ok(plat.visibleText.includes('外部平台房源'))
    assert.ok(plat.visibleText.includes('房天下'))
    assert.ok(plat.visibleText.includes('不可用'))
    assert.ok(plat.visibleText.includes('请求超时'))
    assert.equal(plat.html.includes('SECRET_SETUP_CMD'), false)
  })

  it('renders rich search_listings tool_result via V2MessageItem without leaking host/model fields or approval controls', async () => {
    const details = buildRichPlatformDetails()
    const msg = makeMessage({
      id: 4,
      role: 'tool_result',
      kind: 'tool_result',
      content: [
        {
          type: 'tool_result',
          tool_call_id: 't3_plat',
          name: 'search_listings',
          content: '{"scope":"platform","internal_model_marker":"MODEL_RAW"}',
          is_error: false,
        },
      ],
      details,
    })

    const { html, visibleText } = await renderComponent(
      '../src/v2/V2MessageItem.vue',
      { message: msg },
    )

    // Source, order, stable IDs, criteria override vs long-term baseline.
    assert.ok(visibleText.includes('外部平台房源'))
    assert.ok(visibleText.includes('调用 #2'))
    assert.ok(visibleText.includes('完成 #2'))
    assert.ok(visibleText.includes('t3_plat'))
    assert.ok(visibleText.includes('128 ms'))
    assert.ok(visibleText.includes('滨江区'))
    assert.ok(visibleText.includes('4,500') || visibleText.includes('4500'))
    assert.ok(visibleText.includes('4,000') || visibleText.includes('4000'))
    assert.ok(visibleText.includes('ref_3900'))
    assert.ok(visibleText.includes('不改写工作区长期条件'))

    // Separated stats_scope vs display_scope, no full-site claim, local slice only.
    assert.ok(visibleText.includes('统计口径：当前查询页（部分来源）'))
    assert.ok(visibleText.includes('展示范围：本页展示截取'))
    assert.ok(visibleText.includes('本页已返回 4 套（部分来源）'))
    assert.ok(visibleText.includes('合格最低月租（当前查询页/部分来源）'))
    assert.ok(visibleText.includes('4,400'))
    assert.ok(
      visibleText.includes('待补全最低月租（当前查询页/部分来源，不计入合格）'),
    )
    assert.ok(visibleText.includes('3,100'))
    assert.ok(visibleText.includes('本地展示已截取'))
    assert.ok(visibleText.includes('不代表存在下一外部页'))
    assert.equal(visibleText.includes('还有更多页'), false)
    assert.equal(visibleText.includes('基于本次已扫描全量'), false)
    assert.equal(visibleText.includes('全量范围'), false)
    assert.ok(visibleText.includes('source_auth_required'))
    assert.ok(visibleText.includes('外部平台需要完成平台连接授权后才能查询。'))

    // Qualified, pending, excluded, missing fees, commute, snapshot, conflicts, partial failure.
    assert.ok(visibleText.includes('p_bj_4400'))
    assert.ok(visibleText.includes('guanyu:ref_4400'))
    assert.ok(visibleText.includes('p_bj_3100_unknown'))
    assert.ok(visibleText.includes('最短租期'))
    assert.ok(visibleText.includes('仅本次排除'))
    assert.ok(visibleText.includes('超出预算'))
    assert.ok(visibleText.includes('物业费'))
    assert.ok(visibleText.includes('中介费'))
    assert.ok(visibleText.includes('押金'))
    assert.ok(visibleText.includes('未按零估算'))
    assert.ok(visibleText.includes('25 分钟'))
    assert.ok(visibleText.includes('4.2 km'))
    assert.ok(visibleText.includes('缺少地址与有效区位'))
    assert.ok(visibleText.includes('2026-12-16'))
    assert.ok(visibleText.includes('2026-11-01'))
    assert.ok(visibleText.includes('演示房源'))
    assert.ok(visibleText.includes('报价冲突'))
    assert.ok(visibleText.includes('绝不接受顶楼'))
    assert.ok(visibleText.includes('雷区冲突'))
    assert.ok(visibleText.includes('部分来源结果'))
    assert.ok(visibleText.includes('龙湖冠寓'))
    assert.ok(visibleText.includes('房天下'))
    assert.ok(visibleText.includes('请求超时'))

    // Safe external link allowed, javascript URL rejected, no auto-loaded photo_url <img>.
    assert.ok(html.includes('href="https://example.com/gy/4400"'))
    assert.ok(html.includes('rel="noopener noreferrer"'))
    assert.equal(html.includes('javascript:alert(1)'), false)
    assert.equal(html.includes('<img'), false)

    // No forbidden host/model internal fields leaked.
    for (const secret of [
      'MODEL_RAW',
      'MUST_NOT_RENDER',
      'TOP_LEVEL_SECRET',
      'TOP_LEVEL_STRUCTURED',
      'STRUCTURED_SECRET',
      'hash_secret_123',
      'boot_secret_456',
      'BASE64_SECRET_PAYLOAD',
      'SHA256_SECRET_DIGEST',
      'SIG_SECRET_VALUE',
      'ws_hash_secret',
      'secret-login-command',
      'fang-internal-secret',
      'secret-host-photo.jpg',
      'cookie.json',
      'auth-secret',
      '/host/private',
    ]) {
      assert.equal(html.includes(secret), false, `leaked ${secret}`)
    }

    // No approval or save buttons introduced in #64.
    assert.equal(html.includes('<button'), false)
  })

  it('renders empty_reason, error result, approval_required, and skipped states cleanly without action buttons', async () => {
    const emptyDetails = {
      scope: 'workspace',
      source_label: '工作区候选房源',
      summary: '工作区候选房源：合格 0 套，待补全 0 套，排除 1 套',
      applied_criteria: {
        long_term: {
          city: '杭州',
          max_monthly_rent_cny: 4000,
          lease_months: 6,
        },
        effective: {
          city: '杭州',
          max_monthly_rent_cny: 4000,
          lease_months: 6,
          district: null,
          district_max_rent_overrides: {},
          exclude_ids: [],
          keyword: null,
          page: 1,
          page_size: 20,
          sort_by: 'rent_asc',
        },
        temporary_overrides: {},
      },
      empty_reason: 'over_budget',
      partial: false,
      stats: {
        total_candidates_scanned: 1,
        matched_count: 0,
        pending_count: 0,
        excluded_count: 1,
        cheapest_qualified: null,
        cheapest_pending: null,
        scope_coverage: 'full',
        is_partial_page: false,
        page: 1,
        page_size: 20,
        has_more: false,
        stats_scope: 'full_source',
        display_scope: 'all',
        matched_returned_count: 0,
        pending_returned_count: 0,
      },
      matches: [],
      pending_confirmation: [],
      excluded: [],
      warnings: [],
      call_index: 0,
      completion_order: 1,
      tool_call_id: 'c_empty',
      tool_name: 'search_listings',
      duration_ms: 4,
      is_error: false,
    }
    const emptyRes = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 10,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'c_empty',
            name: 'search_listings',
            content: '{}',
            is_error: false,
          },
        ],
        details: emptyDetails,
      }),
    })
    assert.ok(emptyRes.visibleText.includes('统计口径：已扫描全量'))
    assert.ok(emptyRes.visibleText.includes('展示范围：全部匹配'))
    assert.ok(emptyRes.visibleText.includes('全部超出当前预算上限'))
    assert.ok(emptyRes.visibleText.includes('暂无合格最低价'))

    const errRes = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 11,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'c_err',
            name: 'search_listings',
            content: '{}',
            is_error: true,
          },
        ],
        details: {
          status: 'failed',
          error_code: 'missing_search_criteria',
          summary: '缺少必需找房条件',
          message: '缺少必需找房条件：city，请补充城市。',
          scope: 'platform',
          missing_fields: ['city'],
          call_index: 0,
          completion_order: 1,
          tool_call_id: 'c_err',
          tool_name: 'search_listings',
          duration_ms: 1,
          is_error: true,
        },
      }),
    })
    assert.ok(errRes.visibleText.includes('缺少必需找房条件'))
    assert.ok(errRes.visibleText.includes('城市'))
    assert.ok(errRes.visibleText.includes('missing_search_criteria'))

    const blockedRes = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 12,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'c_blk',
            name: 'save_external_candidate',
            content: '{}',
            is_error: true,
          },
        ],
        details: {
          status: 'approval_required',
          error_code: 'approval_required',
          executed: false,
          message: '该写入操作需要租客批准后才能执行，当前阶段未授予写入权限。',
          call_index: 0,
          completion_order: 1,
          tool_call_id: 'c_blk',
          tool_name: 'save_external_candidate',
          duration_ms: 0,
          is_error: true,
        },
      }),
    })
    assert.ok(blockedRes.visibleText.includes('需要批准'))
    assert.ok(blockedRes.visibleText.includes('未执行'))
    assert.equal(blockedRes.html.includes('<button'), false)
  })

  it('separates stats_scope and display_scope for workspace pagination, platform page 1, and legacy payloads', async () => {
    const baseItem = {
      id: 'item_1',
      title: '滨江一居',
      city: '杭州',
      district: '滨江区',
      monthly_rent_cny: 3200,
      min_lease_months: 6,
      source_kind: 'manual',
      source_name: '用户手动录入',
      snapshot_date: '2026-12-01',
      availability_status: 'available',
      verification_status: 'workspace_record',
      needs_verification: false,
      rent_quote_conflict: false,
      confirmed_fields: [],
      known_costs: {
        monthly_known_total_cny: 3200,
        first_month_known_outlay_cny: 3200,
        unknown_fields: [],
      },
      location_status: 'has_address',
      commute: { status: 'not_requested' },
      dealbreaker_conflicts: [],
    }
    const baseCriteria = {
      long_term: { city: '杭州', max_monthly_rent_cny: 4000, lease_months: 6 },
      effective: {
        city: '杭州',
        max_monthly_rent_cny: 4000,
        lease_months: 6,
        district: null,
        district_max_rent_overrides: {},
        exclude_ids: [],
        keyword: null,
        page: 1,
        page_size: 5,
        sort_by: 'rent_asc',
      },
      temporary_overrides: {},
    }

    // 1. Workspace display pagination keeps full_source stats.
    const wsPaged = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 20,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'ws_page_1',
            name: 'search_listings',
            content: '{}',
            is_error: false,
          },
        ],
        details: {
          scope: 'workspace',
          source_label: '工作区候选房源',
          summary:
            '工作区候选房源：合格 25 套，待补全 2 套，排除 3 套（已扫描全部 30 套，当前展示第 1 页）',
          applied_criteria: baseCriteria,
          empty_reason: null,
          partial: false,
          stats: {
            total_candidates_scanned: 30,
            matched_count: 25,
            pending_count: 2,
            excluded_count: 3,
            cheapest_qualified: {
              id: 'item_old',
              title: '早先收藏低价房',
              monthly_rent_cny: 3200,
              district: '滨江区',
              snapshot_date: '2026-11-01',
              source_kind: 'demo',
              stats_scope: 'full_source',
            },
            cheapest_pending: null,
            scope_coverage: 'page',
            is_partial_page: true,
            page: 1,
            page_size: 5,
            has_more: true,
            stats_scope: 'full_source',
            display_scope: 'page',
            matched_returned_count: 1,
            pending_returned_count: 0,
          },
          matches: [baseItem],
          pending_confirmation: [],
          excluded: [],
          warnings: [],
          call_index: 2,
          completion_order: 1,
          tool_call_id: 'ws_page_1',
          tool_name: 'search_listings',
          duration_ms: 9,
          is_error: false,
        },
      }),
    })
    assert.ok(wsPaged.visibleText.includes('调用 #3'))
    assert.ok(wsPaged.visibleText.includes('完成 #1'))
    assert.ok(wsPaged.visibleText.includes('ws_page_1'))
    assert.ok(wsPaged.visibleText.includes('统计口径：已扫描全量'))
    assert.ok(wsPaged.visibleText.includes('展示范围：分页子集'))
    assert.ok(wsPaged.visibleText.includes('已扫描 30 套'))
    assert.ok(wsPaged.visibleText.includes('合格最低月租（已扫描全量）'))
    assert.ok(wsPaged.visibleText.includes('还有更多页'))
    assert.ok(wsPaged.visibleText.includes('共 25 套，本页展示 1 / 25 套'))
    assert.ok(wsPaged.visibleText.includes('基于本次已扫描的全部候选'))
    assert.equal(wsPaged.visibleText.includes('本地展示已截取'), false)

    // 2. Platform page 1 (partial=false) is still query_page, never full-site.
    const platPage1 = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 21,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'plat_p1',
            name: 'search_listings',
            content: '{}',
            is_error: false,
          },
        ],
        details: {
          scope: 'platform',
          source_label: '外部平台房源',
          summary:
            '外部平台房源：合格 1 套，待补全 0 套，排除 0 套（第 1 页，仅当前查询页）',
          applied_criteria: baseCriteria,
          empty_reason: null,
          partial: false,
          stats: {
            total_candidates_scanned: 1,
            matched_count: 1,
            pending_count: 0,
            excluded_count: 0,
            cheapest_qualified: {
              id: 'plat_1',
              title: '平台第一页房源',
              monthly_rent_cny: 3500,
              district: '滨江区',
              snapshot_date: '2026-12-16',
              source_kind: 'external',
              stats_scope: 'query_page',
            },
            cheapest_pending: null,
            scope_coverage: 'page',
            is_partial_page: true,
            page: 1,
            page_size: 20,
            has_more: false,
            stats_scope: 'query_page',
            display_scope: 'query_page',
            matched_returned_count: 1,
            pending_returned_count: 0,
          },
          matches: [{ ...baseItem, id: 'plat_1', source_kind: 'external' }],
          pending_confirmation: [],
          excluded: [],
          warnings: [],
          call_index: 0,
          completion_order: 2,
          tool_call_id: 'plat_p1',
          tool_name: 'search_listings',
          duration_ms: 21,
          is_error: false,
        },
      }),
    })
    assert.ok(platPage1.visibleText.includes('统计口径：仅当前查询页'))
    assert.ok(platPage1.visibleText.includes('展示范围：当前查询页'))
    assert.ok(platPage1.visibleText.includes('本页已返回 1 套'))
    assert.ok(platPage1.visibleText.includes('合格最低月租（仅当前查询页）'))
    assert.ok(platPage1.visibleText.includes('不代表平台全量最低价'))
    assert.equal(platPage1.visibleText.includes('已扫描全量'), false)
    assert.equal(platPage1.visibleText.includes('全量范围'), false)
    assert.equal(platPage1.visibleText.includes('还有更多页'), false)
    assert.equal(platPage1.visibleText.includes('本地展示已截取'), false)

    // 3. Platform query_page_slice clarifies local truncation without implying next external page.
    const platSliced = await renderComponent('../src/v2/V2MessageItem.vue', {
      message: makeMessage({
        id: 22,
        role: 'tool_result',
        kind: 'tool_result',
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'plat_slice',
            name: 'search_listings',
            content: '{}',
            is_error: false,
          },
        ],
        details: {
          scope: 'platform',
          source_label: '外部平台房源',
          summary:
            '外部平台房源：合格 3 套，待补全 0 套，排除 0 套（第 1 页，仅当前查询页）',
          applied_criteria: baseCriteria,
          empty_reason: null,
          partial: false,
          stats: {
            total_candidates_scanned: 3,
            matched_count: 3,
            pending_count: 0,
            excluded_count: 0,
            cheapest_qualified: {
              id: 'plat_s1',
              title: '平台低价房',
              monthly_rent_cny: 3200,
              district: '滨江区',
              snapshot_date: '2026-12-16',
              source_kind: 'external',
              stats_scope: 'query_page',
            },
            cheapest_pending: null,
            scope_coverage: 'page',
            is_partial_page: true,
            page: 1,
            page_size: 1,
            has_more: true,
            stats_scope: 'query_page',
            display_scope: 'query_page_slice',
            matched_returned_count: 1,
            pending_returned_count: 0,
          },
          matches: [{ ...baseItem, id: 'plat_s1', source_kind: 'external' }],
          pending_confirmation: [],
          excluded: [],
          warnings: [],
          call_index: 1,
          completion_order: 3,
          tool_call_id: 'plat_slice',
          tool_name: 'search_listings',
          duration_ms: 19,
          is_error: false,
        },
      }),
    })
    assert.ok(platSliced.visibleText.includes('统计口径：仅当前查询页'))
    assert.ok(platSliced.visibleText.includes('展示范围：本页展示截取'))
    assert.ok(platSliced.visibleText.includes('本地展示已截取'))
    assert.ok(platSliced.visibleText.includes('不代表存在下一外部页'))
    assert.ok(
      platSliced.visibleText.includes('本页已返回 3 套，当前截取展示 1 套'),
    )
    assert.equal(platSliced.visibleText.includes('还有更多页'), false)
    assert.equal(platSliced.visibleText.includes('已扫描全量'), false)

    // 4. Legacy payloads without new fields degrade safely.
    const legacyPlatP1 = parseSearchResultDetails({
      scope: 'platform',
      partial: false,
      applied_criteria: baseCriteria,
      stats: {
        total_candidates_scanned: 2,
        matched_count: 2,
        pending_count: 0,
        excluded_count: 0,
        cheapest_qualified: {
          id: 'leg_p1',
          title: '旧平台房源',
          monthly_rent_cny: 3300,
          district: '滨江区',
          snapshot_date: '2026-12-01',
          source_kind: 'external',
        },
        cheapest_pending: null,
        scope_coverage: 'full',
        is_partial_page: false,
        page: 1,
        page_size: 1,
        has_more: true,
      },
      matches: [{ ...baseItem, id: 'leg_p1' }],
      pending_confirmation: [],
      excluded: [],
      warnings: [],
      partial_failures: [
        null,
        { message: 'raw host path /secret/only' },
        { code: 'source_timeout', message: 'C:\\secret\\diag.log' },
        {
          code: 'source_unavailable',
          reason: '部分来源暂不可用。',
          message: '/secret/ignored',
          setup_command: 'uv run secret',
        },
      ],
    })
    assert.ok(legacyPlatP1)
    assert.equal(legacyPlatP1.stats.stats_scope, 'query_page')
    assert.equal(legacyPlatP1.stats.display_scope, 'query_page_slice')
    assert.equal(legacyPlatP1.stats.matched_returned_count, 1)
    assert.equal(legacyPlatP1.stats.pending_returned_count, 0)
    assert.equal(
      legacyPlatP1.stats.cheapest_qualified?.stats_scope,
      'query_page',
    )
    assert.deepEqual(legacyPlatP1.partial_failures, [
      {
        code: 'source_timeout',
        reason: '部分平台来源查询失败或未完成，请稍后重试。',
      },
      {
        code: 'source_unavailable',
        reason: '部分来源暂不可用。',
      },
    ])

    const legacyPlatP2 = parseSearchResultDetails({
      scope: 'platform',
      partial: false,
      applied_criteria: baseCriteria,
      stats: {
        total_candidates_scanned: 1,
        matched_count: 1,
        pending_count: 0,
        excluded_count: 0,
        cheapest_qualified: null,
        cheapest_pending: null,
        scope_coverage: 'page',
        is_partial_page: true,
        page: 2,
        page_size: 20,
        has_more: false,
      },
      matches: [{ ...baseItem, id: 'leg_p2' }],
      pending_confirmation: [],
      excluded: [],
      warnings: [],
    })
    assert.ok(legacyPlatP2)
    assert.equal(legacyPlatP2.stats.stats_scope, 'query_page')
    assert.equal(legacyPlatP2.stats.display_scope, 'query_page')

    const legacyWsFull = parseSearchResultDetails({
      scope: 'workspace',
      partial: false,
      applied_criteria: baseCriteria,
      stats: {
        total_candidates_scanned: 1,
        matched_count: 1,
        pending_count: 0,
        excluded_count: 0,
        cheapest_qualified: null,
        cheapest_pending: null,
        scope_coverage: 'full',
        is_partial_page: false,
        page: 1,
        page_size: 20,
        has_more: false,
      },
      matches: [baseItem],
      pending_confirmation: [],
      excluded: [],
      warnings: [],
    })
    assert.ok(legacyWsFull)
    assert.equal(legacyWsFull.stats.stats_scope, 'full_source')
    assert.equal(legacyWsFull.stats.display_scope, 'all')
    assert.equal(legacyWsFull.stats.matched_returned_count, 1)
    assert.equal(legacyWsFull.stats.pending_returned_count, 0)
    assert.deepEqual(legacyWsFull.partial_failures, [])

    const legacyWsPaged = parseSearchResultDetails({
      scope: 'workspace',
      partial: false,
      applied_criteria: baseCriteria,
      stats: {
        total_candidates_scanned: 10,
        matched_count: 10,
        pending_count: 0,
        excluded_count: 0,
        cheapest_qualified: null,
        cheapest_pending: null,
        scope_coverage: 'page',
        is_partial_page: true,
        page: 1,
        page_size: 1,
        has_more: true,
      },
      matches: [baseItem],
      pending_confirmation: [],
      excluded: [],
      warnings: [],
    })
    assert.ok(legacyWsPaged)
    assert.equal(legacyWsPaged.stats.stats_scope, 'full_source')
    assert.equal(legacyWsPaged.stats.display_scope, 'page')
    assert.equal(legacyWsPaged.stats.matched_returned_count, 1)
  })

  it('keeps wrapping and mobile layout rules in v2.css for tool progress and search result cards', () => {
    const css = readFileSync(
      fileURLToPath(new URL('../src/v2/v2.css', import.meta.url)),
      'utf8',
    )
    assert.match(css, /\.v2-search-card\s*\{[^}]*min-width:\s*0/s)
    assert.match(css, /\.v2-listing-card\s*\{[^}]*overflow-wrap:\s*anywhere/s)
    assert.match(css, /\.v2-progress-card\s*\{[^}]*min-width:\s*0/s)
    assert.match(css, /@media\s*\(max-width:\s*47\.9375rem\)/s)
  })
})
