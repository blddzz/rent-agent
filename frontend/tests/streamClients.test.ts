import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'

import { ApiError, isAbortError } from '../src/http'
import {
  approvePendingAction,
  rejectPendingAction,
  streamTurn,
  streamWorkspaceTurn,
  TurnEndedError,
  type ActiveTurn,
  type Credentials,
  type StreamCancelledPayload,
  type Turn,
  type TurnProgress,
} from '../src/agent'
import { createTextDocument } from '../src/documents'
import { fetchSystemIntegrations } from '../src/integrations'
import {
  buildExternalSearchQuery,
  fetchExternalListings,
  saveExternalListing,
  streamExternalListings,
  type DistrictSearchMeta,
  type ExternalSearchResult,
  type ListingFilters,
  type StreamSourceEvent,
  type StreamStartedEvent,
} from '../src/listings'
import { createWorkspaceMemory } from '../src/memories'
import { createWorkspaceSkill } from '../src/skills'
import { createDraft } from '../src/viewings'
import { createWorkspace } from '../src/workspaces'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function sseResponse(
  chunks: Array<string | Uint8Array>,
  options?: { status?: number; contentType?: string },
): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(
          typeof chunk === 'string' ? encoder.encode(chunk) : chunk,
        )
      }
      controller.close()
    },
  })
  return new Response(stream, {
    status: options?.status ?? 200,
    headers: {
      'Content-Type':
        options?.contentType ?? 'text/event-stream; charset=utf-8',
    },
  })
}

const sampleFilters: ListingFilters = {
  city: '上海',
  max_monthly_rent_cny: 4500,
  lease_months: 12,
}

const sampleExternalResult: ExternalSearchResult = {
  matches: [],
  pending_confirmation: [],
  empty_reason: null,
  partial: false,
  source_statuses: [],
}

describe('listings.ts platform listing stream & HTTP seam', () => {
  it('falls back to fetchExternalListings on 404 or 405 stream response', async () => {
    for (const status of [404, 405]) {
      const requestedUrls: string[] = []
      globalThis.fetch = async (input) => {
        const url = String(input)
        requestedUrls.push(url)
        if (url.includes('/search/stream')) {
          return new Response('Not Found', { status })
        }
        return jsonResponse(sampleExternalResult, 200)
      }

      const result = await streamExternalListings(sampleFilters)
      assert.deepEqual(result, sampleExternalResult)
      assert.equal(requestedUrls.length, 2)
      assert.ok(
        requestedUrls[0].startsWith('/api/listings/external/search/stream?'),
      )
      assert.ok(requestedUrls[1].startsWith('/api/listings/external/search?'))
    }
  })

  it('supports application/json fast-path on streamExternalListings', async () => {
    globalThis.fetch = async () => jsonResponse(sampleExternalResult, 200)

    const result = await streamExternalListings(sampleFilters)
    assert.deepEqual(result, sampleExternalResult)
  })

  it('dispatches started, source, completed events and flushes trailing EOF completed frame without blank line', async () => {
    const startedEvents: StreamStartedEvent[] = []
    const sourceEvents: StreamSourceEvent[] = []
    const startedPayload: StreamStartedEvent = {
      city: '上海',
      providers: ['wellcee'],
      keyword: '静安',
    }
    const sourcePayload: StreamSourceEvent = {
      provider: 'wellcee',
      status: {
        provider: 'wellcee',
        label: 'Wellcee',
        status: 'ok',
        count: 0,
        cache_status: 'live',
        message: null,
      },
      matches: [],
      pending_confirmation: [],
      partial: false,
    }

    globalThis.fetch = async () =>
      sseResponse([
        `event: started\ndata: ${JSON.stringify(startedPayload)}\n\n`,
        `event: source\ndata: ${JSON.stringify(sourcePayload)}\n\n`,
        `event: completed\ndata: ${JSON.stringify(sampleExternalResult)}`,
      ])

    const result = await streamExternalListings(
      sampleFilters,
      { providers: ['wellcee'], keyword: '静安' },
      {
        onStarted: (event) => startedEvents.push(event),
        onSource: (event) => sourceEvents.push(event),
      },
    )

    assert.deepEqual(startedEvents, [startedPayload])
    assert.deepEqual(sourceEvents, [sourcePayload])
    assert.deepEqual(result, sampleExternalResult)
  })

  it('throws ApiError with metadata on SSE error event and preserves invalid Content-Type message', async () => {
    globalThis.fetch = async () =>
      sseResponse([
        `event: error\ndata: ${JSON.stringify({
          code: 'auth_required',
          message: '请先完成平台连接',
          status: 401,
          setup_command: 'uv run auth',
        })}\n\n`,
      ])

    await assert.rejects(
      () => streamExternalListings(sampleFilters),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.message, '请先完成平台连接')
        assert.equal(cause.status, 401)
        assert.equal(cause.code, 'auth_required')
        assert.equal(cause.setupCommand, 'uv run auth')
        return true
      },
    )

    globalThis.fetch = async () =>
      new Response('<html>oops</html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html' },
      })

    await assert.rejects(
      () => streamExternalListings(sampleFilters),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.message, '暂时无法接收房源查询进度。')
        return true
      },
    )
  })

  it('propagates AbortError on mid-stream abort instead of reporting connection interruption', async () => {
    const controller = new AbortController()
    const encoder = new TextEncoder()

    globalThis.fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(streamController) {
          streamController.enqueue(
            encoder.encode(
              `event: started\ndata: ${JSON.stringify({
                city: '上海',
                providers: ['wellcee'],
                keyword: null,
              })}\n\n`,
            ),
          )
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }

    await assert.rejects(
      () =>
        streamExternalListings(
          sampleFilters,
          { signal: controller.signal },
          {
            onStarted: () => controller.abort(),
          },
        ),
      (cause: unknown) => isAbortError(cause),
    )
  })

  it('parses FastAPI 422 validation error arrays via unified http seam', async () => {
    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: [
            { loc: ['query', 'city'], msg: '   ' },
            { loc: ['query', 'max_monthly_rent_cny'], msg: '预算必须大于 0' },
          ],
        },
        422,
      )

    await assert.rejects(
      () => fetchExternalListings(sampleFilters),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 422)
        assert.equal(cause.message, '预算必须大于 0')
        return true
      },
    )
  })

  it('serializes district search options and repeated effective_districts in buildExternalSearchQuery', () => {
    const query = buildExternalSearchQuery(sampleFilters, {
      keyword: '静安寺',
      page: 2,
      providers: ['guanyu', 'wellcee'],
      destination_address: '  普陀区新国脉大厦  ',
      target_district: ' 普陀区 ',
      skip_district_priority: true,
      effective_districts: ['普陀区', '长宁区', '  '],
    })

    assert.equal(query.get('city'), '上海')
    assert.equal(query.get('max_monthly_rent_cny'), '4500')
    assert.equal(query.get('lease_months'), '12')
    assert.equal(query.get('keyword'), '静安寺')
    assert.equal(query.get('page'), '2')
    assert.deepEqual(query.getAll('providers'), ['guanyu', 'wellcee'])
    assert.equal(query.get('destination_address'), '普陀区新国脉大厦')
    assert.equal(query.get('target_district'), '普陀区')
    assert.equal(query.get('skip_district_priority'), 'true')
    assert.deepEqual(query.getAll('effective_districts'), ['普陀区', '长宁区'])

    const bare = buildExternalSearchQuery(sampleFilters, {
      destination_address: '   ',
      target_district: null,
      skip_district_priority: false,
      effective_districts: [],
    })
    assert.equal(bare.has('destination_address'), false)
    assert.equal(bare.has('target_district'), false)
    assert.equal(bare.has('skip_district_priority'), false)
    assert.equal(bare.has('effective_districts'), false)
  })

  it('serializes matched_keyword string and explicit null in saveExternalListing', async () => {
    const capturedBodies: string[] = []
    globalThis.fetch = async (_input, init) => {
      capturedBodies.push(String(init?.body ?? ''))
      return jsonResponse({ id: 'lst-1', ...sampleFilters, title: '示例' }, 201)
    }

    await saveExternalListing(sampleFilters, 'ref-1', {
      provider: 'wellcee',
      keyword: '新国脉',
      matched_keyword: '普陀区',
      page: 2,
      workspace_id: 'ws-1',
    })
    await saveExternalListing(sampleFilters, 'ref-2', {
      provider: 'wellcee',
      keyword: '新国脉',
      matched_keyword: null,
      page: 1,
      workspace_id: 'ws-1',
    })
    await saveExternalListing(sampleFilters, 'ref-3', {
      provider: 'wellcee',
      keyword: '静安',
    })

    const first = JSON.parse(capturedBodies[0]) as Record<string, unknown>
    assert.equal(first.matched_keyword, '普陀区')
    assert.equal(first.page, 2)

    const second = JSON.parse(capturedBodies[1]) as Record<string, unknown>
    assert.ok(Object.prototype.hasOwnProperty.call(second, 'matched_keyword'))
    assert.equal(second.matched_keyword, null)

    const third = JSON.parse(capturedBodies[2]) as Record<string, unknown>
    assert.equal(
      Object.prototype.hasOwnProperty.call(third, 'matched_keyword'),
      false,
    )
  })

  it('streams district_confirmation_required and district_search metadata cleanly', async () => {
    const confirmationMeta: DistrictSearchMeta = {
      mode: 'district_confirmation_required',
      destination_address: '神秘研发中心',
      company_district: null,
      adjacent_districts: [],
      used_city_fallback: false,
      sort_basis: 'rent',
      available_districts: ['黄浦区', '徐汇区', '普陀区'],
      effective_districts: [],
    }
    const confirmationResult: ExternalSearchResult = {
      matches: [],
      pending_confirmation: [],
      empty_reason: null,
      partial: false,
      source_statuses: [],
      district_search: confirmationMeta,
    }
    const startedEvents: StreamStartedEvent[] = []
    let capturedUrl = ''
    globalThis.fetch = async (input) => {
      capturedUrl = String(input)
      return sseResponse([
        `event: started\ndata: ${JSON.stringify({
          city: '上海',
          providers: [],
          keyword: null,
        })}\n\n`,
        `event: completed\ndata: ${JSON.stringify(confirmationResult)}\n\n`,
      ])
    }

    const confirmation = await streamExternalListings(
      sampleFilters,
      { destination_address: '神秘研发中心' },
      { onStarted: (event) => startedEvents.push(event) },
    )

    assert.ok(
      capturedUrl.includes(
        `destination_address=${encodeURIComponent('神秘研发中心')}`,
      ),
    )
    assert.deepEqual(startedEvents, [
      { city: '上海', providers: [], keyword: null },
    ])
    assert.deepEqual(confirmation.district_search, confirmationMeta)

    const priorityMeta: DistrictSearchMeta = {
      mode: 'district_priority',
      destination_address: '普陀区新国脉大厦',
      company_district: '普陀区',
      adjacent_districts: ['长宁区', '静安区'],
      used_city_fallback: false,
      sort_basis: 'distance_commute',
      available_districts: [],
      effective_districts: ['普陀区', '长宁区'],
    }
    const sourceEvents: StreamSourceEvent[] = []
    globalThis.fetch = async () =>
      sseResponse([
        `event: source\ndata: ${JSON.stringify({
          provider: 'wellcee',
          status: {
            provider: 'wellcee',
            label: 'Wellcee',
            status: 'ok',
            count: 0,
            cache_status: 'live',
            message: null,
          },
          matches: [],
          pending_confirmation: [],
          partial: false,
          district_search: priorityMeta,
        })}\n\n`,
        `event: completed\ndata: ${JSON.stringify({
          ...sampleExternalResult,
          district_search: priorityMeta,
        })}\n\n`,
      ])

    const completed = await streamExternalListings(
      sampleFilters,
      { destination_address: '普陀区新国脉大厦' },
      { onSource: (event) => sourceEvents.push(event) },
    )
    assert.deepEqual(sourceEvents[0]?.district_search, priorityMeta)
    assert.deepEqual(completed.district_search, priorityMeta)
  })
})

const sampleTurnRequest: ActiveTurn = {
  request_id: '0123456789abcdef0123456789abcdef',
  text: '帮我查上海静安 4500 元以内的房源',
  tool: null,
}

const sampleTurn: Turn = {
  id: 11,
  text: sampleTurnRequest.text,
  reply: '已为你筛选上海静安区候选房源。',
  mode: 'demo',
  trace: {
    tool: 'search_listings',
    status: 'ok',
    arguments: { city: '上海' },
    result: { count: 0 },
  },
  metrics: {
    load_ms: 12,
    sql_queries: 3,
    estimated_input_tokens: 420,
    output_reserved: 512,
    trimmed_tools: 0,
    summarized_turns: 0,
  },
}

const sampleCredentials: Credentials = {
  id: 'fedcba9876543210fedcba9876543210',
  token: 'abcdefghijklmnopqrstuvwxyz0123456789ABCDEFG',
}

describe('agent.ts turn streams & pending approval seam', () => {
  it('streams workspace turn progress, delta, and flushes EOF completed without trailing blank line', async () => {
    const progressEvents: TurnProgress[] = []
    const deltas: string[] = []
    const progressPayload: TurnProgress = {
      stage: 'planning',
      step: 1,
    }

    globalThis.fetch = async () =>
      sseResponse([
        `event: progress\ndata: ${JSON.stringify(progressPayload)}\n\n`,
        `event: delta\ndata: ${JSON.stringify({ text: '已为你筛选' })}\n\n`,
        `event: delta\ndata: ${JSON.stringify({ text: '上海静安区候选房源。' })}\n\n`,
        `event: completed\ndata: ${JSON.stringify(sampleTurn)}`,
      ])

    const turn = await streamWorkspaceTurn(
      'ws-1',
      'sess-1',
      sampleTurnRequest,
      {
        onProgress: (event) => {
          progressEvents.push(event)
        },
        onDelta: (chunk) => deltas.push(chunk),
      },
    )

    assert.deepEqual(progressEvents, [progressPayload])
    assert.deepEqual(deltas, ['已为你筛选', '上海静安区候选房源。'])
    assert.deepEqual(turn, sampleTurn)
  })

  it('handles cancelled, failed, interrupted, and invalid Content-Type on streamWorkspaceTurn', async () => {
    const cancelledPayloads: StreamCancelledPayload[] = []
    globalThis.fetch = async () =>
      sseResponse([`event: cancelled\ndata: ${JSON.stringify({})}\n\n`])

    const cancelledResult = await streamWorkspaceTurn(
      'ws-1',
      'sess-1',
      sampleTurnRequest,
      {
        onCancelled: (payload) => cancelledPayloads.push(payload),
      },
    )
    assert.equal(cancelledResult, null)
    assert.deepEqual(cancelledPayloads, [
      { code: 'turn_cancelled', message: '已停止生成。' },
    ])

    globalThis.fetch = async () =>
      sseResponse([
        `event: failed\ndata: ${JSON.stringify({ message: '模型调用超时' })}\n\n`,
      ])
    await assert.rejects(
      () => streamWorkspaceTurn('ws-1', 'sess-1', sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof TurnEndedError)
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.message, '模型调用超时')
        return true
      },
    )

    globalThis.fetch = async () =>
      sseResponse([
        `event: interrupted\ndata: ${JSON.stringify({ message: '流式连接已断开' })}\n\n`,
      ])
    await assert.rejects(
      () => streamWorkspaceTurn('ws-1', 'sess-1', sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause instanceof TurnEndedError, false)
        assert.equal(cause.message, '流式连接已断开')
        return true
      },
    )

    globalThis.fetch = async () =>
      new Response('bad content type', {
        status: 200,
        headers: { 'Content-Type': 'text/plain' },
      })
    await assert.rejects(
      () => streamWorkspaceTurn('ws-1', 'sess-1', sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.message, '暂时无法接收处理进度。')
        return true
      },
    )
  })

  it('returns null on mid-stream abort and fetch AbortError, and throws ApiError on 422/string errors', async () => {
    const controller = new AbortController()
    const encoder = new TextEncoder()
    globalThis.fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(streamController) {
          streamController.enqueue(
            encoder.encode(
              `event: delta\ndata: ${JSON.stringify({ text: '片段' })}\n\n`,
            ),
          )
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }

    const abortedTurn = await streamWorkspaceTurn(
      'ws-1',
      'sess-1',
      sampleTurnRequest,
      {
        signal: controller.signal,
        onDelta: () => controller.abort(),
      },
    )
    assert.equal(abortedTurn, null)

    globalThis.fetch = async () => {
      throw new DOMException('aborted', 'AbortError')
    }
    const fetchAbortedTurn = await streamWorkspaceTurn(
      'ws-1',
      'sess-1',
      sampleTurnRequest,
    )
    assert.equal(fetchAbortedTurn, null)

    const makeReaderAbortResponse = () => {
      let sentFirst = false
      const stream = new ReadableStream<Uint8Array>({
        pull(streamController) {
          if (!sentFirst) {
            sentFirst = true
            streamController.enqueue(
              encoder.encode(
                `event: delta\ndata: ${JSON.stringify({ text: '中断前片段' })}\n\n`,
              ),
            )
            return
          }
          streamController.error(new DOMException('aborted', 'AbortError'))
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }

    const unabortedController = new AbortController()
    globalThis.fetch = async () => makeReaderAbortResponse()
    const readerAbortedWorkspaceTurn = await streamWorkspaceTurn(
      'ws-1',
      'sess-1',
      sampleTurnRequest,
      { signal: unabortedController.signal },
    )
    assert.equal(unabortedController.signal.aborted, false)
    assert.equal(readerAbortedWorkspaceTurn, null)

    globalThis.fetch = async () => makeReaderAbortResponse()
    const readerAbortedLegacyTurn = await streamTurn(
      sampleCredentials,
      sampleTurnRequest,
    )
    assert.equal(readerAbortedLegacyTurn, null)

    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: [{ loc: ['body', 'text'], msg: '消息内容不能为空' }],
        },
        422,
      )
    await assert.rejects(
      () => streamWorkspaceTurn('ws-1', 'sess-1', sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 422)
        assert.equal(cause.message, '消息内容不能为空')
        return true
      },
    )

    globalThis.fetch = async () => jsonResponse({ detail: '会话不存在' }, 404)
    await assert.rejects(
      () => streamWorkspaceTurn('ws-1', 'sess-1', sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 404)
        assert.equal(cause.message, '会话不存在')
        return true
      },
    )
  })

  it('streams legacy credential turn with Authorization header, EOF flush, abort return null, and 422 errors', async () => {
    let capturedAuth: string | null = null
    globalThis.fetch = async (_input, init) => {
      const headers = new Headers(init?.headers)
      capturedAuth = headers.get('Authorization')
      return sseResponse([
        `event: delta\ndata: ${JSON.stringify({ text: '旧凭据回复' })}\n\n`,
        `event: completed\ndata: ${JSON.stringify(sampleTurn)}`,
      ])
    }

    const deltas: string[] = []
    const turn = await streamTurn(sampleCredentials, sampleTurnRequest, {
      onDelta: (chunk) => deltas.push(chunk),
    })

    assert.equal(capturedAuth, `Bearer ${sampleCredentials.token}`)
    assert.deepEqual(deltas, ['旧凭据回复'])
    assert.deepEqual(turn, sampleTurn)

    const controller = new AbortController()
    controller.abort()
    globalThis.fetch = async () => sseResponse([])
    assert.equal(
      await streamTurn(sampleCredentials, sampleTurnRequest, {
        signal: controller.signal,
      }),
      null,
    )

    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: [{ loc: ['body', 'request_id'], msg: 'request_id 格式错误' }],
        },
        422,
      )
    await assert.rejects(
      () => streamTurn(sampleCredentials, sampleTurnRequest),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 422)
        assert.equal(cause.message, 'request_id 格式错误')
        return true
      },
    )
  })

  it('parses FastAPI 422 arrays and preserves dynamic approval fallback message on approve/reject', async () => {
    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: [
            { loc: ['path', 'action_id'], msg: '  ' },
            { loc: ['path', 'action_id'], msg: '待审批操作状态已变更' },
          ],
        },
        422,
      )

    await assert.rejects(
      () => approvePendingAction('ws-1', 'sess-1', 'act-1'),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 422)
        assert.equal(cause.message, '待审批操作状态已变更')
        return true
      },
    )

    globalThis.fetch = async () => new Response('Unavailable', { status: 503 })
    await assert.rejects(
      () => rejectPendingAction('ws-1', 'sess-1', 'act-1'),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 503)
        assert.equal(cause.message, '审批请求失败（HTTP 503）。')
        return true
      },
    )
  })
})

describe('domain clients FastAPI 422 validation error seam', () => {
  const cases: Array<{
    name: string
    expectedMessage: string
    invoke: () => Promise<unknown>
  }> = [
    {
      name: 'workspaces.ts',
      expectedMessage: '工作区名称不能为空',
      invoke: () => createWorkspace({ name: '' }),
    },
    {
      name: 'viewings.ts',
      expectedMessage: '看房时间段不合法',
      invoke: () =>
        createDraft(
          {
            operation: 'create',
            listing_id: 'l-1',
            slot: {
              starts_at: '2026-12-10T10:00:00+08:00',
              ends_at: '2026-12-10T09:00:00+08:00',
              travel_buffer_minutes: 30,
            },
          },
          'ws-1',
        ),
    },
    {
      name: 'documents.ts',
      expectedMessage: '文档正文不能为空',
      invoke: () =>
        createTextDocument('ws-1', {
          title: '租房合同',
          content: '',
          doc_type: 'contract',
        }),
    },
    {
      name: 'memories.ts',
      expectedMessage: '决策记忆内容不能为空',
      invoke: () =>
        createWorkspaceMemory('ws-1', { content: '', category: 'dealbreaker' }),
    },
    {
      name: 'skills.ts',
      expectedMessage: '技能指令不能为空',
      invoke: () =>
        createWorkspaceSkill('ws-1', { name: '合同核查', instructions: '' }),
    },
    {
      name: 'integrations.ts',
      expectedMessage: '集成探测参数无效',
      invoke: () => fetchSystemIntegrations(),
    },
  ]

  for (const testCase of cases) {
    it(`${testCase.name} parses FastAPI 422 array detail into ApiError`, async () => {
      globalThis.fetch = async () =>
        jsonResponse(
          {
            detail: [
              { loc: ['body', 'ignored'], msg: '   ' },
              {
                loc: ['body', 'field'],
                msg: `  ${testCase.expectedMessage}  `,
              },
            ],
          },
          422,
        )

      await assert.rejects(
        () => testCase.invoke(),
        (cause: unknown) => {
          assert.ok(cause instanceof ApiError)
          assert.equal(cause.status, 422)
          assert.equal(cause.message, testCase.expectedMessage)
          return true
        },
      )
    })
  }
})
