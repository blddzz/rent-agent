import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'

import { ApiError, isAbortError } from '../src/http'
import {
  archiveV2Session,
  createV2Session,
  fetchV2Status,
  listV2Sessions,
  readV2Session,
  renameV2Session,
  sendV2Message,
  streamV2SessionEvents,
} from '../src/v2/transport'
import type { SessionEvent, SessionSummary, SessionView } from '../src/v2/types'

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

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(frame))
      }
      controller.close()
    },
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
  })
}

const sampleSummary: SessionSummary = {
  id: 'sess_abc123',
  workspace_id: 'ws/binjiang',
  title: '滨江找房',
  archived: false,
  history_generation: 0,
  compaction_count: 0,
  created_at: '2026-12-16T04:01:00.000000Z',
  updated_at: '2026-12-16T04:01:00.000000Z',
}

const sampleView: SessionView = {
  session: sampleSummary,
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
  event_cursor: { buffer_instance_id: 'buf_01', seq: 0 },
  model_configured: true,
  model_config_hint: null,
}

describe('v2/transport.ts', () => {
  it('fetches /api/v2/status with no-store cache', async () => {
    let seenUrl = ''
    let seenCache: RequestCache | undefined
    globalThis.fetch = async (input, init) => {
      seenUrl = String(input)
      seenCache = init?.cache
      return jsonResponse({
        engine: 'v2',
        db_backend: 'sqlite',
        db_target: 'v2_test.db',
        chroma_dir: 'chroma_v2_test',
        migrations: [],
        model_configured: false,
        model_config_hint: '未配置对话模型',
      })
    }

    const status = await fetchV2Status()
    assert.equal(seenUrl, '/api/v2/status')
    assert.equal(seenCache, 'no-store')
    assert.equal(status.model_configured, false)
    assert.equal(status.model_config_hint, '未配置对话模型')
  })

  it('calls session CRUD endpoints with URL encoding and pagination query params', async () => {
    const calls: Array<{ url: string; method: string; body?: unknown }> = []
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body =
        typeof init?.body === 'string' ? JSON.parse(init.body) : undefined
      calls.push({ url, method, body })

      if (method === 'GET' && url.includes('/sessions/sess_abc123')) {
        return jsonResponse(sampleView)
      }
      if (method === 'GET') return jsonResponse([sampleSummary])
      if (method === 'POST') return jsonResponse(sampleSummary, 201)
      if (method === 'PATCH') {
        return jsonResponse({ ...sampleSummary, title: '新标题' })
      }
      return jsonResponse({ deleted: true, id: 'sess_abc123' })
    }

    const listed = await listV2Sessions('ws/binjiang')
    assert.equal(listed.length, 1)

    const created = await createV2Session('ws/binjiang', '滨江找房')
    assert.equal(created.id, 'sess_abc123')

    const snapshot = await readV2Session('ws/binjiang', 'sess_abc123', {
      beforeMessageId: 12,
      limit: 20,
    })
    assert.equal(snapshot.event_cursor.buffer_instance_id, 'buf_01')

    const renamed = await renameV2Session(
      'ws/binjiang',
      'sess_abc123',
      '新标题',
    )
    assert.equal(renamed.title, '新标题')

    const archived = await archiveV2Session('ws/binjiang', 'sess_abc123')
    assert.equal(archived.deleted, true)

    assert.deepEqual(calls, [
      {
        url: '/api/workspaces/ws%2Fbinjiang/sessions',
        method: 'GET',
        body: undefined,
      },
      {
        url: '/api/workspaces/ws%2Fbinjiang/sessions',
        method: 'POST',
        body: { title: '滨江找房' },
      },
      {
        url: '/api/workspaces/ws%2Fbinjiang/sessions/sess_abc123?before_message_id=12&limit=20',
        method: 'GET',
        body: undefined,
      },
      {
        url: '/api/workspaces/ws%2Fbinjiang/sessions/sess_abc123',
        method: 'PATCH',
        body: { title: '新标题' },
      },
      {
        url: '/api/workspaces/ws%2Fbinjiang/sessions/sess_abc123',
        method: 'DELETE',
        body: undefined,
      },
    ])
  })

  it('preserves HTTP status 202 vs 200 and surfaces ApiError code on 409/503', async () => {
    let callCount = 0
    globalThis.fetch = async () => {
      callCount += 1
      if (callCount === 1) {
        return jsonResponse(
          {
            accepted: true,
            deduplicated: false,
            history_generation: 0,
            task: {
              id: 'task_1',
              session_id: 'sess_abc123',
              client_request_id: 'req_1',
              history_generation: 0,
              status: 'running',
              step_count: 0,
              stop_requested: false,
              error_code: null,
              error_message: null,
              created_at: '2026-12-16T04:01:00.000000Z',
              updated_at: '2026-12-16T04:01:00.000000Z',
            },
            user_message: {
              id: 1,
              session_id: 'sess_abc123',
              task_id: 'task_1',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: 'hello' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:01:00.000000Z',
            },
            event_cursor: { buffer_instance_id: 'buf_01', seq: 2 },
          },
          202,
        )
      }
      if (callCount === 2) {
        return jsonResponse(
          {
            accepted: true,
            deduplicated: true,
            history_generation: 0,
            task: {
              id: 'task_1',
              session_id: 'sess_abc123',
              client_request_id: 'req_1',
              history_generation: 0,
              status: 'running',
              step_count: 0,
              stop_requested: false,
              error_code: null,
              error_message: null,
              created_at: '2026-12-16T04:01:00.000000Z',
              updated_at: '2026-12-16T04:01:00.000000Z',
            },
            user_message: {
              id: 1,
              session_id: 'sess_abc123',
              task_id: 'task_1',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: 'hello' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:01:00.000000Z',
            },
            event_cursor: { buffer_instance_id: 'buf_01', seq: 2 },
          },
          200,
        )
      }
      return jsonResponse(
        {
          detail: {
            code: 'stale_history_generation',
            message: '会话历史已变化。',
          },
        },
        409,
      )
    }

    const first = await sendV2Message('ws/binjiang', 'sess_abc123', {
      client_request_id: 'req_1',
      history_generation: 0,
      text: 'hello',
      attachments: [],
    })
    assert.equal(first.status, 202)
    assert.equal(first.data.deduplicated, false)

    const replay = await sendV2Message('ws/binjiang', 'sess_abc123', {
      client_request_id: 'req_1',
      history_generation: 0,
      text: 'hello',
      attachments: [],
    })
    assert.equal(replay.status, 200)
    assert.equal(replay.data.deduplicated, true)

    await assert.rejects(
      () =>
        sendV2Message('ws/binjiang', 'sess_abc123', {
          client_request_id: 'req_2',
          history_generation: 0,
          text: 'stale',
          attachments: [],
        }),
      (cause: unknown) =>
        cause instanceof ApiError &&
        cause.status === 409 &&
        cause.code === 'stale_history_generation' &&
        cause.message === '会话历史已变化。',
    )
  })

  it('opens SSE with buffer_instance_id and after_seq query params and parses events including sync_required', async () => {
    const deltaEvent: SessionEvent = {
      event_id: 'buf_01:3',
      buffer_instance_id: 'buf_01',
      seq: 3,
      session_id: 'sess_abc123',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_1',
        role: 'assistant',
        delta: '你好',
      },
    }
    const syncEvent: SessionEvent = {
      event_id: 'buf_02:1',
      buffer_instance_id: 'buf_02',
      seq: 1,
      session_id: 'sess_abc123',
      history_generation: 0,
      type: 'sync_required',
      payload: {
        reason: 'buffer_instance_mismatch',
        current_cursor: { buffer_instance_id: 'buf_02', seq: 1 },
      },
    }
    let seenUrl = ''
    let seenAccept: string | null = null
    globalThis.fetch = async (input, init) => {
      seenUrl = String(input)
      seenAccept = new Headers(init?.headers).get('Accept')
      return sseResponse([
        ': keepalive\n\n',
        `id: buf_01:3\nevent: message.delta\ndata: ${JSON.stringify(deltaEvent)}\n\n`,
        `event: sync_required\ndata: ${JSON.stringify(syncEvent)}\n\n`,
      ])
    }

    const received: SessionEvent[] = []
    for await (const ev of streamV2SessionEvents('ws/binjiang', 'sess_abc123', {
      buffer_instance_id: 'buf_01',
      seq: 2,
    })) {
      received.push(ev)
    }

    assert.equal(
      seenUrl,
      '/api/workspaces/ws%2Fbinjiang/sessions/sess_abc123/events?buffer_instance_id=buf_01&after_seq=2',
    )
    assert.equal(seenAccept, 'text/event-stream')
    assert.deepEqual(received, [deltaEvent, syncEvent])
  })

  it('notifies when a valid event stream is established before its first event', async () => {
    let connected = 0
    const controller = new AbortController()
    globalThis.fetch = async () =>
      new Response(new ReadableStream<Uint8Array>(), {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
      })

    const iterator = streamV2SessionEvents('ws/binjiang', 'sess_abc123', null, {
      signal: controller.signal,
      onConnected: () => connected++,
    })
    const pending = iterator.next()
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
    assert.equal(connected, 1)
    controller.abort()
    await pending
  })

  it('does not report an invalid event stream response as connected', async () => {
    let connected = 0
    globalThis.fetch = async () => jsonResponse({ ok: true })

    const iterator = streamV2SessionEvents('ws/binjiang', 'sess_abc123', null, {
      onConnected: () => connected++,
    })
    await assert.rejects(iterator.next())
    assert.equal(connected, 0)
  })

  it('propagates AbortError when cancelled cleanly if onAbort is throw and stops on return', async () => {
    const controller = new AbortController()
    const encoder = new TextEncoder()
    globalThis.fetch = async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(
            encoder.encode(
              `id: buf_01:1\nevent: message.delta\ndata: ${JSON.stringify({
                event_id: 'buf_01:1',
                buffer_instance_id: 'buf_01',
                seq: 1,
                session_id: 'sess_abc123',
                history_generation: 0,
                type: 'message.delta',
                payload: {
                  task_id: 't1',
                  temp_message_id: 'tmp_1',
                  role: 'assistant',
                  delta: '片',
                },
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

    const seen: SessionEvent[] = []
    for await (const ev of streamV2SessionEvents(
      'ws/binjiang',
      'sess_abc123',
      { buffer_instance_id: 'buf_01', seq: 0 },
      { signal: controller.signal, onAbort: 'return' },
    )) {
      seen.push(ev)
      controller.abort()
    }
    assert.equal(seen.length, 1)
    assert.equal(isAbortError(controller.signal.reason), true)

    const throwController = new AbortController()
    await assert.rejects(
      async () => {
        for await (const ev of streamV2SessionEvents(
          'ws/binjiang',
          'sess_abc123',
          { buffer_instance_id: 'buf_01', seq: 0 },
          { signal: throwController.signal, onAbort: 'throw' },
        )) {
          assert.ok(ev.event_id)
          throwController.abort()
        }
      },
      (cause: unknown) => isAbortError(cause),
    )
  })
})
