import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'
import { setImmediate } from 'node:timers/promises'

import { createV2SessionController } from '../src/v2/sessionController'
import type {
  SendMessagePayload,
  SessionEvent,
  SessionSummary,
  SessionView,
} from '../src/v2/types'

import { createWorkspaceFacts } from '../src/v2/workspaceFacts'
import type { Workspace } from '../src/workspaces'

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

function makeSummary(overrides?: Partial<SessionSummary>): SessionSummary {
  return {
    id: 'sess_a',
    workspace_id: 'default',
    title: '会话 A',
    archived: false,
    history_generation: 0,
    compaction_count: 0,
    created_at: '2026-12-16T04:00:00.000000Z',
    updated_at: '2026-12-16T04:00:00.000000Z',
    ...overrides,
  }
}

function makeView(overrides?: Partial<SessionView>): SessionView {
  return {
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
    event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
    model_configured: true,
    model_config_hint: null,
    ...overrides,
  }
}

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
    write(chunk: string) {
      if (!cancelled) controller.enqueue(encoder.encode(chunk))
    },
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
    close() {
      controller.close()
    },
    isCancelled: () => cancelled,
  }
}

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
  }
}

describe('v2/sessionController.ts', () => {
  it('aborts previous SSE stream on session switch and never leaks stale events across sessions', async () => {
    const streamA = controllableSse()
    const streamB = controllableSse()
    let sseOpenCount = 0

    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        sseOpenCount += 1
        return sseOpenCount === 1 ? streamA.response : streamB.response
      }
      if (url.includes('/sess_b')) {
        return jsonResponse(
          makeView({
            session: makeSummary({ id: 'sess_b', title: '会话 B' }),
            event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
          }),
        )
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    assert.equal(ctrl.activeSessionId, 'sess_a')
    assert.equal(sseOpenCount, 1)

    await ctrl.openSession('default', 'sess_b')
    assert.equal(ctrl.activeSessionId, 'sess_b')
    assert.equal(ctrl.state.session?.id, 'sess_b')
    assert.equal(streamA.isCancelled(), true)
    assert.equal(sseOpenCount, 2)

    // Pushing an event onto streamA must not leak into sess_b.
    streamA.push({
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 't_a',
        temp_message_id: 'tmp_a',
        role: 'assistant',
        delta: 'leak',
      },
    })
    await flushMicrotasks()
    assert.equal(Object.keys(ctrl.state.tempMessages).length, 0)

    ctrl.dispose()
    assert.equal(streamB.isCancelled(), true)
  })

  it('reconnects after a clean disconnect with backoff from the last cursor and no snapshot polling', async () => {
    const streams: Array<ReturnType<typeof controllableSse>> = []
    const eventUrls: string[] = []
    const reconnects: Array<() => void> = []
    const delays: number[] = []
    let snapshotReads = 0
    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        eventUrls.push(url)
        const stream = controllableSse()
        streams.push(stream)
        return stream.response
      }
      snapshotReads += 1
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController(
      {},
      {
        reconnectDelayMs: (attempt) => attempt * 125,
        scheduleReconnect: (callback, delayMs) => {
          delays.push(delayMs)
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    await ctrl.openSession('default', 'sess_a')
    streams[0]!.push({
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_1',
        role: 'assistant',
        delta: '已收到',
      },
    })
    await flushMicrotasks()
    streams[0]!.close()
    await flushMicrotasks()

    assert.equal(ctrl.state.connectionState, 'disconnected')
    assert.deepEqual(delays, [125])
    assert.equal(snapshotReads, 1)
    assert.equal(eventUrls.length, 1)

    reconnects[0]!()
    await flushMicrotasks()
    assert.equal(eventUrls.length, 2)
    assert.ok(eventUrls[1]?.includes('buffer_instance_id=buf_1'))
    assert.ok(eventUrls[1]?.includes('after_seq=1'))
    assert.equal(snapshotReads, 1)
    assert.equal(ctrl.state.tempMessages.tmp_1?.text, '已收到')

    streams[1]!.close()
    await flushMicrotasks()
    assert.deepEqual(delays, [125, 250])
    ctrl.dispose()
  })

  it('reconnects a silent stream from its last cursor and reloads on a restarted server', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const streams: Array<ReturnType<typeof controllableSse>> = []
    const eventUrls: string[] = []
    const reconnects: Array<() => void> = []
    const delays: number[] = []
    let snapshots = 0
    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        eventUrls.push(url)
        const stream = controllableSse()
        streams.push(stream)
        return stream.response
      }
      snapshots += 1
      return jsonResponse(
        snapshots === 1
          ? waitingView()
          : makeView({
              event_cursor: { buffer_instance_id: 'buf_2', seq: 0 },
              approval_history: [{ ...approval, status: 'completed' }],
            }),
      )
    }
    const ctrl = createV2SessionController(
      {},
      {
        scheduleReconnect: (callback, delay) => {
          reconnects.push(callback)
          delays.push(delay)
          return () => {}
        },
      },
    )
    try {
      await ctrl.openSession('default', 'sess_a')
      await setImmediate()
      streams[0]!.push({
        event_id: 'buf_1:1',
        buffer_instance_id: 'buf_1',
        seq: 1,
        session_id: 'sess_a',
        history_generation: 0,
        type: 'message.delta',
        payload: {
          task_id: 't1',
          temp_message_id: 'tmp1',
          role: 'assistant',
          delta: '进度',
        },
      })
      await setImmediate()
      assert.equal(ctrl.state.pendingApproval?.status, 'pending')
      t.mock.timers.tick(9_000)
      await setImmediate()
      assert.equal(ctrl.state.connectionState, 'disconnected')
      assert.equal(streams[0]!.isCancelled(), true)
      assert.deepEqual(delays, [250])
      assert.equal(snapshots, 1)
      reconnects[0]!()
      await setImmediate()
      assert.match(eventUrls[1]!, /buffer_instance_id=buf_1&after_seq=1/)
      streams[1]!.push({
        event_id: 'buf_2:0',
        buffer_instance_id: 'buf_2',
        seq: 0,
        session_id: 'sess_a',
        history_generation: 0,
        type: 'sync_required',
        payload: { reason: 'buffer_instance_mismatch' },
      })
      await setImmediate()
      assert.equal(snapshots, 2)
      assert.match(eventUrls[2]!, /buffer_instance_id=buf_2&after_seq=0/)
      assert.equal(ctrl.state.pendingApproval, null)
      assert.equal(ctrl.state.approvalHistory[0]?.status, 'completed')
    } finally {
      ctrl.dispose()
    }
  })

  it('keeps an idle stream alive on comments and data, then reconnects when both stop', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const stream = controllableSse()
    const reconnects: Array<() => void> = []
    globalThis.fetch = async (input) =>
      String(input).includes('/events')
        ? stream.response
        : jsonResponse(makeView())
    const ctrl = createV2SessionController(
      {},
      {
        scheduleReconnect: (callback) => {
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    try {
      await ctrl.openSession('default', 'sess_a')
      await setImmediate()
      t.mock.timers.tick(8_000)
      stream.write(': keepalive\n\n')
      await setImmediate()
      t.mock.timers.tick(8_000)
      stream.push({
        event_id: 'buf_1:1',
        buffer_instance_id: 'buf_1',
        seq: 1,
        session_id: 'sess_a',
        history_generation: 0,
        type: 'task.updated',
        payload: { status: 'running' },
      })
      await setImmediate()
      t.mock.timers.tick(8_000)
      await setImmediate()
      assert.equal(ctrl.state.connectionState, 'connected')
      assert.equal(reconnects.length, 0)
      t.mock.timers.tick(1_000)
      await setImmediate()
      assert.equal(ctrl.state.connectionState, 'disconnected')
      assert.equal(reconnects.length, 1)
    } finally {
      ctrl.dispose()
    }
  })

  it('bounds a hanging connection and does not reconnect after disposal', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    const signals: AbortSignal[] = []
    const reconnects: Array<() => void> = []
    globalThis.fetch = async (input, init) => {
      if (!String(input).includes('/events')) return jsonResponse(makeView())
      const signal = init!.signal!
      signals.push(signal)
      return new Promise<Response>((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(signal.reason), {
          once: true,
        })
      })
    }
    const ctrl = createV2SessionController(
      {},
      {
        scheduleReconnect: (callback) => {
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    await ctrl.openSession('default', 'sess_a')
    t.mock.timers.tick(9_000)
    await setImmediate()
    assert.equal(signals[0]!.aborted, true)
    assert.equal(ctrl.state.connectionState, 'disconnected')
    assert.equal(reconnects.length, 1)
    reconnects[0]!()
    await setImmediate()
    assert.equal(signals.length, 2)
    ctrl.dispose()
    t.mock.timers.tick(20_000)
    await setImmediate()
    assert.equal(signals[1]!.aborted, true)
    assert.equal(reconnects.length, 1)
  })

  it('cancels a scheduled reconnect when the session closes', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] })
    let streams = 0
    globalThis.fetch = async (input) => {
      if (!String(input).includes('/events')) return jsonResponse(makeView())
      streams += 1
      return controllableSse().response
    }
    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    await setImmediate()
    t.mock.timers.tick(9_000)
    await setImmediate()
    assert.equal(ctrl.state.connectionState, 'disconnected')
    ctrl.closeSession()
    t.mock.timers.tick(30_000)
    await setImmediate()
    assert.equal(streams, 1)
    assert.equal(ctrl.activeSessionId, null)
  })

  it('marks a reconnected stream connected as soon as its valid response is open', async () => {
    const streams: Array<ReturnType<typeof controllableSse>> = []
    const reconnects: Array<() => void> = []
    globalThis.fetch = async (input) => {
      if (String(input).includes('/events')) {
        const stream = controllableSse()
        streams.push(stream)
        return stream.response
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController(
      {},
      {
        scheduleReconnect: (callback) => {
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    await ctrl.openSession('default', 'sess_a')
    streams[0]!.close()
    await flushMicrotasks()
    assert.equal(ctrl.state.connectionState, 'disconnected')

    reconnects[0]!()
    await flushMicrotasks()
    assert.equal(streams.length, 2)
    assert.equal(ctrl.state.connectionState, 'connected')

    ctrl.dispose()
  })

  it('keeps the new session resync lock when an older snapshot resolves late', async () => {
    let resolveOldSnapshot!: (response: Response) => void
    const oldSnapshot = new Promise<Response>((resolve) => {
      resolveOldSnapshot = resolve
    })
    const newSnapshotResolvers: Array<(response: Response) => void> = []
    let aReads = 0
    let bReads = 0

    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      if (url.includes('/sess_a')) {
        aReads += 1
        return aReads === 1 ? jsonResponse(makeView()) : oldSnapshot
      }
      bReads += 1
      if (bReads === 1) {
        return jsonResponse(
          makeView({ session: makeSummary({ id: 'sess_b', title: '会话 B' }) }),
        )
      }
      return new Promise<Response>((resolve) =>
        newSnapshotResolvers.push(resolve),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    const oldResync = ctrl.syncNow()
    await flushMicrotasks()

    await ctrl.openSession('default', 'sess_b')
    const newResync = ctrl.syncNow()
    await flushMicrotasks()
    assert.equal(bReads, 2)

    resolveOldSnapshot(
      jsonResponse(
        makeView({
          session: makeSummary({ id: 'sess_a', title: '旧会话快照' }),
        }),
      ),
    )
    await oldResync
    assert.equal(ctrl.state.session?.id, 'sess_b')

    const repeatedResync = ctrl.syncNow()
    await flushMicrotasks()
    for (const resolve of newSnapshotResolvers) {
      resolve(
        jsonResponse(
          makeView({
            session: makeSummary({ id: 'sess_b', title: '会话 B 同步' }),
          }),
        ),
      )
    }
    await Promise.all([newResync, repeatedResync])

    assert.equal(bReads, 2, 'late cleanup must not start another snapshot read')
    assert.equal(ctrl.state.session?.id, 'sess_b')
    assert.equal(ctrl.state.session?.title, '会话 B 同步')
    ctrl.dispose()
  })

  it('keeps a late send response from clearing the draft or crossing into the next session', async () => {
    let finishSend!: (response: Response) => void
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      if (init?.method === 'POST') {
        return new Promise<Response>((resolve) => {
          finishSend = resolve
        })
      }
      return jsonResponse(
        makeView({
          session: makeSummary({ id: 'sess_b', title: '会话 B' }),
          event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    const lateSend = ctrl.sendMessage('仍待发送的草稿', [])
    await ctrl.openSession('default', 'sess_b')
    finishSend(
      jsonResponse(
        {
          deduplicated: false,
          history_generation: 0,
          task: {
            id: 'task_a',
            session_id: 'sess_a',
            client_request_id: 'req_a',
            history_generation: 0,
            status: 'running',
            step_count: 0,
            stop_requested: false,
            error_code: null,
            error_message: null,
            created_at: '2026-12-16T04:00:00.000000Z',
            updated_at: '2026-12-16T04:00:00.000000Z',
          },
          user_message: {
            id: 1,
            session_id: 'sess_a',
            task_id: 'task_a',
            role: 'user',
            kind: 'prompt',
            content: [{ type: 'text', text: '仍待发送的草稿' }],
            details: null,
            attachments: [],
            usage: null,
            stop_reason: null,
            truncated: false,
            created_at: '2026-12-16T04:00:00.000000Z',
          },
          event_cursor: { buffer_instance_id: 'buf_1', seq: 1 },
        },
        202,
      ),
    )

    const outcome = await lateSend
    assert.equal(outcome.ok, false)
    assert.equal(outcome.clearInput, false)
    assert.equal(ctrl.activeSessionId, 'sess_b')
    assert.equal(ctrl.state.session?.id, 'sess_b')
    assert.deepEqual(ctrl.state.messages, [])
    ctrl.dispose()
  })

  it('recovers from a transient SSE request error and accepts resumed events', async () => {
    const recoveredStream = controllableSse()
    const reconnects: Array<() => void> = []
    const delays: number[] = []
    let failFirstStream = true
    globalThis.fetch = async (input) => {
      if (String(input).includes('/events')) {
        if (failFirstStream) {
          failFirstStream = false
          throw new Error('temporary network failure')
        }
        return recoveredStream.response
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController(
      {},
      {
        reconnectDelayMs: (attempt) => attempt * 200,
        scheduleReconnect: (callback, delayMs) => {
          delays.push(delayMs)
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    await ctrl.openSession('default', 'sess_a')
    await flushMicrotasks()
    assert.equal(ctrl.state.connectionState, 'disconnected')
    assert.deepEqual(delays, [200])

    reconnects[0]!()
    await flushMicrotasks()
    recoveredStream.push({
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_resumed',
        role: 'assistant',
        delta: '恢复成功',
      },
    })
    await flushMicrotasks()
    assert.equal(ctrl.state.connectionState, 'connected')
    assert.equal(ctrl.state.tempMessages.tmp_resumed?.text, '恢复成功')
    ctrl.dispose()
  })

  it('refetches snapshot and reopens SSE with new cursor on sync_required', async () => {
    const stream1 = controllableSse()
    const stream2 = controllableSse()
    const snapshotCalls: string[] = []
    const eventUrls: string[] = []
    let snapshotCount = 0

    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        eventUrls.push(url)
        return eventUrls.length === 1 ? stream1.response : stream2.response
      }
      snapshotCalls.push(url)
      snapshotCount += 1
      if (snapshotCount === 1) {
        return jsonResponse(
          makeView({ event_cursor: { buffer_instance_id: 'buf_1', seq: 2 } }),
        )
      }
      return jsonResponse(
        makeView({
          messages: [
            {
              id: 7,
              session_id: 'sess_a',
              task_id: 't_7',
              role: 'assistant',
              kind: 'assistant',
              content: [{ type: 'text', text: '同步后的消息' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: 'stop',
              truncated: false,
              created_at: '2026-12-16T04:05:00.000000Z',
            },
          ],
          event_cursor: { buffer_instance_id: 'buf_2', seq: 1 },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    stream1.push({
      event_id: 'buf_2:1',
      buffer_instance_id: 'buf_2',
      seq: 1,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'sync_required',
      payload: {
        reason: 'buffer_instance_mismatch',
        current_cursor: { buffer_instance_id: 'buf_2', seq: 1 },
      },
    })
    await flushMicrotasks()

    assert.equal(snapshotCalls.length, 2)
    assert.equal(stream1.isCancelled(), true)
    assert.equal(eventUrls.length, 2)
    assert.ok(eventUrls[1].includes('buffer_instance_id=buf_2&after_seq=1'))
    assert.equal(ctrl.state.messages[0]?.id, 7)

    ctrl.dispose()
  })

  it('reuses client_request_id on transient failure retry and preserves input without auto-resend on 409 stale_history_generation', async () => {
    const sentPayloads: SendMessagePayload[] = []
    let sendAttempt = 0
    let snapshotCount = 0

    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) {
        return controllableSse().response
      }
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        const body = JSON.parse(String(init.body)) as SendMessagePayload
        sentPayloads.push(body)
        sendAttempt += 1
        if (sendAttempt === 1) {
          return jsonResponse(
            { detail: { code: 'database_unavailable', message: '数据库繁忙' } },
            503,
          )
        }
        if (sendAttempt === 2) {
          return jsonResponse(
            {
              detail: {
                code: 'stale_history_generation',
                message: '会话历史代次已更新。',
              },
            },
            409,
          )
        }
        return jsonResponse(
          {
            accepted: true,
            deduplicated: false,
            history_generation: 1,
            task: {
              id: 'task_new',
              session_id: 'sess_a',
              client_request_id: body.client_request_id,
              history_generation: 1,
              status: 'running',
              step_count: 0,
              stop_requested: false,
              error_code: null,
              error_message: null,
              created_at: '2026-12-16T04:10:00.000000Z',
              updated_at: '2026-12-16T04:10:00.000000Z',
            },
            user_message: {
              id: 2,
              session_id: 'sess_a',
              task_id: 'task_new',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: body.text }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:10:00.000000Z',
            },
            event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
          },
          202,
        )
      }
      snapshotCount += 1
      return jsonResponse(
        makeView({
          history_generation: snapshotCount >= 2 ? 1 : 0,
          session: makeSummary({
            history_generation: snapshotCount >= 2 ? 1 : 0,
          }),
          event_cursor: { buffer_instance_id: 'buf_1', seq: snapshotCount },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    // First send fails transiently (503 database_unavailable).
    const first = await ctrl.sendMessage('帮我找滨江一居室', [])
    assert.equal(first.ok, false)
    assert.equal(first.clearInput, false)

    // Retry with identical content must reuse client_request_id.
    const second = await ctrl.sendMessage('帮我找滨江一居室', [])
    assert.equal(second.ok, false)
    assert.equal(second.clearInput, false)
    assert.equal(sentPayloads.length, 2)
    assert.equal(
      sentPayloads[1].client_request_id,
      sentPayloads[0].client_request_id,
    )
    // Must refetch snapshot and update history_generation to 1 WITHOUT auto-resending.
    await flushMicrotasks()
    assert.equal(sentPayloads.length, 2)
    assert.equal(ctrl.state.historyGeneration, 1)

    // When the user explicitly clicks send again after reviewing, it uses generation 1 and a new client_request_id.
    const third = await ctrl.sendMessage('帮我找滨江一居室', [])
    assert.equal(third.ok, true)
    assert.equal(third.clearInput, true)
    assert.equal(sentPayloads.length, 3)
    assert.equal(sentPayloads[2].history_generation, 1)
    assert.notEqual(
      sentPayloads[2].client_request_id,
      sentPayloads[0].client_request_id,
    )

    ctrl.dispose()
  })

  it('disables sending when backend returns 503 model_not_configured', async () => {
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) {
        return controllableSse().response
      }
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        return jsonResponse(
          {
            detail: {
              code: 'model_not_configured',
              message: '未配置对话模型：请在后端配置密钥后重试。',
            },
          },
          503,
        )
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    const res = await ctrl.sendMessage('你好', [])
    assert.equal(res.ok, false)
    assert.equal(res.clearInput, false)
    assert.equal(ctrl.state.modelConfigured, false)
    assert.equal(
      ctrl.state.modelConfigHint,
      '未配置对话模型：请在后端配置密钥后重试。',
    )

    ctrl.dispose()
  })

  it('calls onSessionMissing on 404 session_not_found and clears requestId on 503 dispatch_failed', async () => {
    const missing: Array<[string, string]> = []
    const sentIds: string[] = []
    let postCount = 0

    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      if (url.includes('/sess_missing')) {
        return jsonResponse(
          { detail: { code: 'session_not_found', message: '会话不存在' } },
          404,
        )
      }
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        const body = JSON.parse(String(init.body)) as SendMessagePayload
        sentIds.push(body.client_request_id)
        postCount += 1
        if (postCount === 1) {
          return jsonResponse(
            {
              detail: {
                code: 'dispatch_failed',
                message: '后台派发失败。',
              },
            },
            503,
          )
        }
        return jsonResponse(
          {
            accepted: true,
            deduplicated: false,
            history_generation: 0,
            task: {
              id: 'task_2',
              session_id: 'sess_a',
              client_request_id: body.client_request_id,
              history_generation: 0,
              status: 'running',
              step_count: 0,
              stop_requested: false,
              error_code: null,
              error_message: null,
              created_at: '2026-12-16T04:10:00.000000Z',
              updated_at: '2026-12-16T04:10:00.000000Z',
            },
            user_message: {
              id: 2,
              session_id: 'sess_a',
              task_id: 'task_2',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: body.text }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:10:00.000000Z',
            },
            event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
          },
          202,
        )
      }
      return jsonResponse(makeView())
    }

    const ctrl = createV2SessionController({
      onSessionMissing: (ws, sid) => missing.push([ws, sid]),
    })

    const openedMissing = await ctrl.openSession('default', 'sess_missing')
    assert.equal(openedMissing, false)
    assert.deepEqual(missing, [['default', 'sess_missing']])

    await ctrl.openSession('default', 'sess_a')
    const failed = await ctrl.sendMessage('测试派发失败', [])
    assert.equal(failed.ok, false)
    assert.equal(failed.clearInput, false)

    const retried = await ctrl.sendMessage('测试派发失败', [])
    assert.equal(retried.ok, true)
    assert.equal(sentIds.length, 2)
    assert.notEqual(sentIds[0], sentIds[1])

    ctrl.dispose()
  })

  it('stops auto-reconnecting after repeated sync_required responses without polling', async () => {
    const streams: Array<ReturnType<typeof controllableSse>> = []
    const reconnects: Array<() => void> = []
    let fetchCount = 0

    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) {
        const s = controllableSse()
        streams.push(s)
        return s.response
      }
      fetchCount += 1
      return jsonResponse(
        makeView({
          event_cursor: { buffer_instance_id: `buf_${fetchCount}`, seq: 1 },
        }),
      )
    }

    const ctrl = createV2SessionController(
      {},
      {
        scheduleReconnect: (callback) => {
          reconnects.push(callback)
          return () => {}
        },
      },
    )
    await ctrl.openSession('default', 'sess_a')

    for (let i = 0; i < 3; i += 1) {
      const current = streams[streams.length - 1]
      current.push({
        event_id: `buf_x:${i}`,
        buffer_instance_id: 'buf_x',
        seq: i,
        session_id: 'sess_a',
        history_generation: 0,
        type: 'sync_required',
        payload: {
          reason: 'buffer_instance_mismatch',
          current_cursor: { buffer_instance_id: 'buf_x', seq: i },
        },
      })
      await flushMicrotasks()
    }

    streams[3]!.close()
    await flushMicrotasks()
    assert.equal(reconnects.length, 1)
    reconnects[0]!()
    await flushMicrotasks()
    assert.equal(ctrl.state.connectionState, 'connected')
    streams[4]!.push({
      event_id: 'buf_x:4',
      buffer_instance_id: 'buf_x',
      seq: 4,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'sync_required',
      payload: {
        reason: 'buffer_instance_mismatch',
        current_cursor: { buffer_instance_id: 'buf_x', seq: 4 },
      },
    })
    await flushMicrotasks()

    assert.equal(ctrl.state.connectionState, 'error')
    assert.ok(ctrl.state.syncNotice?.includes('重新同步'))
    assert.equal(fetchCount, 4)

    ctrl.dispose()
  })

  it('fetches older page with before_message_id and preserves live cursor', async () => {
    const requestedUrls: string[] = []
    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      requestedUrls.push(url)
      if (url.includes('before_message_id=10')) {
        return jsonResponse(
          makeView({
            messages: [
              {
                id: 5,
                session_id: 'sess_a',
                task_id: 't5',
                role: 'user',
                kind: 'prompt',
                content: [{ type: 'text', text: '更早请求' }],
                details: null,
                attachments: [],
                usage: null,
                stop_reason: null,
                truncated: false,
                created_at: '2026-12-16T03:00:00.000000Z',
              },
            ],
            has_more: false,
            next_before_message_id: null,
            event_cursor: { buffer_instance_id: 'buf_1', seq: 4 },
          }),
        )
      }
      return jsonResponse(
        makeView({
          messages: [
            {
              id: 10,
              session_id: 'sess_a',
              task_id: 't10',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: '最新请求' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:00:00.000000Z',
            },
          ],
          has_more: true,
          next_before_message_id: 10,
          event_cursor: { buffer_instance_id: 'buf_1', seq: 9 },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')
    assert.equal(ctrl.state.hasMore, true)

    const loaded = await ctrl.loadOlderMessages()
    assert.equal(loaded, true)
    assert.ok(requestedUrls[1].includes('before_message_id=10'))
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [5, 10],
    )
    assert.equal(ctrl.state.eventCursor?.seq, 9)
    assert.equal(ctrl.state.hasMore, false)

    ctrl.dispose()
  })

  it('cancels in-flight older pagination on resync and discards late stale-generation results', async () => {
    let resolveOlder!: (res: Response) => void
    const olderPromise = new Promise<Response>((resolve) => {
      resolveOlder = resolve
    })
    let olderSignal: AbortSignal | undefined
    let snapshotCount = 0

    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      if (url.includes('before_message_id=10')) {
        olderSignal = init?.signal ?? undefined
        return olderPromise
      }
      snapshotCount += 1
      if (snapshotCount === 1) {
        return jsonResponse(
          makeView({
            session: makeSummary({ history_generation: 0 }),
            history_generation: 0,
            messages: [
              {
                id: 10,
                session_id: 'sess_a',
                task_id: 't10',
                role: 'user',
                kind: 'prompt',
                content: [{ type: 'text', text: '旧代次消息' }],
                details: null,
                attachments: [],
                usage: null,
                stop_reason: null,
                truncated: false,
                created_at: '2026-12-16T04:00:00.000000Z',
              },
            ],
            has_more: true,
            next_before_message_id: 10,
            event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
          }),
        )
      }
      return jsonResponse(
        makeView({
          session: makeSummary({ history_generation: 1 }),
          history_generation: 1,
          messages: [
            {
              id: 20,
              session_id: 'sess_a',
              task_id: 't20',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: '回退后的新消息' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:10:00.000000Z',
            },
          ],
          has_more: false,
          next_before_message_id: null,
          event_cursor: { buffer_instance_id: 'buf_1', seq: 5 },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    const olderTask = ctrl.loadOlderMessages()
    assert.equal(ctrl.loadingOlder, true)

    const synced = await ctrl.syncNow()
    assert.equal(synced, true)
    assert.equal(olderSignal?.aborted, true)
    assert.equal(ctrl.loadingOlder, false)
    assert.equal(ctrl.state.historyGeneration, 1)
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [20],
    )

    // Even if transport resolves late ignoring abort, stale older messages must not return.
    resolveOlder(
      jsonResponse(
        makeView({
          session: makeSummary({ history_generation: 0 }),
          history_generation: 0,
          messages: [
            {
              id: 5,
              session_id: 'sess_a',
              task_id: 't5',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: '不应回流的旧消息' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T03:00:00.000000Z',
            },
          ],
          has_more: true,
          next_before_message_id: 5,
          event_cursor: { buffer_instance_id: 'buf_1', seq: 1 },
        }),
      ),
    )

    const loaded = await olderTask
    assert.equal(loaded, false)
    assert.equal(ctrl.state.historyGeneration, 1)
    assert.equal(ctrl.state.hasMore, false)
    assert.equal(ctrl.state.nextBeforeMessageId, null)
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [20],
    )

    ctrl.dispose()
  })

  it('ignores mismatched-generation older page and resyncs when older page reports a newer generation', async () => {
    let snapshotCount = 0
    globalThis.fetch = async (input) => {
      const url = String(input)
      if (url.includes('/events')) return controllableSse().response
      if (url.includes('before_message_id=10')) {
        return jsonResponse(
          makeView({
            session: makeSummary({ history_generation: 2 }),
            history_generation: 2,
            messages: [
              {
                id: 3,
                session_id: 'sess_a',
                task_id: 't3',
                role: 'user',
                kind: 'prompt',
                content: [{ type: 'text', text: '新代次残页' }],
                details: null,
                attachments: [],
                usage: null,
                stop_reason: null,
                truncated: false,
                created_at: '2026-12-16T03:00:00.000000Z',
              },
            ],
            has_more: false,
            next_before_message_id: null,
          }),
        )
      }
      snapshotCount += 1
      if (snapshotCount === 1) {
        return jsonResponse(
          makeView({
            history_generation: 1,
            session: makeSummary({ history_generation: 1 }),
            messages: [
              {
                id: 10,
                session_id: 'sess_a',
                task_id: 't10',
                role: 'user',
                kind: 'prompt',
                content: [{ type: 'text', text: '当前消息' }],
                details: null,
                attachments: [],
                usage: null,
                stop_reason: null,
                truncated: false,
                created_at: '2026-12-16T04:00:00.000000Z',
              },
            ],
            has_more: true,
            next_before_message_id: 10,
          }),
        )
      }
      return jsonResponse(
        makeView({
          history_generation: 2,
          session: makeSummary({ history_generation: 2 }),
          messages: [
            {
              id: 30,
              session_id: 'sess_a',
              task_id: 't30',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: '完整新代次快照' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:20:00.000000Z',
            },
          ],
          has_more: false,
          next_before_message_id: null,
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    const loaded = await ctrl.loadOlderMessages()
    assert.equal(loaded, false)
    assert.equal(ctrl.loadingOlder, false)
    await flushMicrotasks()
    assert.equal(snapshotCount, 2)
    assert.equal(ctrl.state.historyGeneration, 2)
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [30],
    )

    ctrl.dispose()
  })

  it('keeps send unlocked when SSE terminal state arrives before delayed 202 running receipt', async () => {
    const stream = controllableSse()
    let resolvePost!: (res: Response) => void
    const postPromise = new Promise<Response>((resolve) => {
      resolvePost = resolve
    })

    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) return stream.response
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        return postPromise
      }
      return jsonResponse(
        makeView({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    const sendPromise = ctrl.sendMessage('帮我查滨江', [])
    await flushMicrotasks()

    stream.push({
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'task.updated',
      payload: {
        task: {
          id: 'task_race',
          session_id: 'sess_a',
          client_request_id: 'req_race',
          history_generation: 0,
          status: 'running',
          step_count: 0,
          stop_requested: false,
          error_code: null,
          error_message: null,
          created_at: '2026-12-16T04:01:00.000000Z',
          updated_at: '2026-12-16T04:01:00.000000Z',
        },
      },
    })
    stream.push({
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: {
          id: 1,
          session_id: 'sess_a',
          task_id: 'task_race',
          role: 'user',
          kind: 'prompt',
          content: [{ type: 'text', text: '帮我查滨江' }],
          details: null,
          attachments: [],
          usage: null,
          stop_reason: null,
          truncated: false,
          created_at: '2026-12-16T04:01:00.000000Z',
        },
      },
    })
    stream.push({
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: {
          id: 2,
          session_id: 'sess_a',
          task_id: 'task_race',
          role: 'assistant',
          kind: 'assistant',
          content: [{ type: 'text', text: '已查到结果' }],
          details: null,
          attachments: [],
          usage: null,
          stop_reason: 'stop',
          truncated: false,
          created_at: '2026-12-16T04:01:01.000000Z',
        },
      },
    })
    stream.push({
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'task.updated',
      payload: {
        task: {
          id: 'task_race',
          session_id: 'sess_a',
          client_request_id: 'req_race',
          history_generation: 0,
          status: 'completed',
          step_count: 0,
          stop_requested: false,
          error_code: null,
          error_message: null,
          created_at: '2026-12-16T04:01:00.000000Z',
          updated_at: '2026-12-16T04:01:01.000000Z',
        },
      },
    })
    await flushMicrotasks()
    assert.equal(ctrl.state.activeTask, null)

    resolvePost(
      jsonResponse(
        {
          accepted: true,
          deduplicated: false,
          history_generation: 0,
          task: {
            id: 'task_race',
            session_id: 'sess_a',
            client_request_id: 'req_race',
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
            session_id: 'sess_a',
            task_id: 'task_race',
            role: 'user',
            kind: 'prompt',
            content: [{ type: 'text', text: '帮我查滨江' }],
            details: null,
            attachments: [],
            usage: null,
            stop_reason: null,
            truncated: false,
            created_at: '2026-12-16T04:01:00.000000Z',
          },
          event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
        },
        202,
      ),
    )

    const outcome = await sendPromise
    assert.equal(outcome.ok, true)
    assert.equal(ctrl.state.activeTask, null)
    assert.equal(ctrl.state.eventCursor?.seq, 4)
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [1, 2],
    )

    ctrl.dispose()
  })

  it('resyncs snapshot on deduplicated 200 retry after stream disconnect and keeps exactly one copy of each message', async () => {
    const stream1 = controllableSse()
    const stream2 = controllableSse()
    const eventUrls: string[] = []
    let snapshotCalls = 0
    let postAttempt = 0
    const sentIds: string[] = []

    globalThis.fetch = async (input, init) => {
      const url = String(input)
      if (url.includes('/events')) {
        eventUrls.push(url)
        return eventUrls.length === 1 ? stream1.response : stream2.response
      }
      if (init?.method === 'POST' && url.endsWith('/messages')) {
        const body = JSON.parse(String(init.body)) as SendMessagePayload
        sentIds.push(body.client_request_id)
        postAttempt += 1
        if (postAttempt === 1) {
          stream1.close()
          return jsonResponse(
            { detail: { code: 'database_unavailable', message: '网络中断' } },
            503,
          )
        }
        return jsonResponse(
          {
            accepted: true,
            deduplicated: true,
            history_generation: 0,
            task: {
              id: 'task_dup',
              session_id: 'sess_a',
              client_request_id: body.client_request_id,
              history_generation: 0,
              status: 'completed',
              step_count: 0,
              stop_requested: false,
              error_code: null,
              error_message: null,
              created_at: '2026-12-16T04:01:00.000000Z',
              updated_at: '2026-12-16T04:01:02.000000Z',
            },
            user_message: {
              id: 1,
              session_id: 'sess_a',
              task_id: 'task_dup',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: body.text }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:01:00.000000Z',
            },
            event_cursor: { buffer_instance_id: 'buf_1', seq: 5 },
          },
          200,
        )
      }
      snapshotCalls += 1
      if (snapshotCalls === 1) {
        return jsonResponse(
          makeView({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
        )
      }
      return jsonResponse(
        makeView({
          messages: [
            {
              id: 1,
              session_id: 'sess_a',
              task_id: 'task_dup',
              role: 'user',
              kind: 'prompt',
              content: [{ type: 'text', text: '重试查房' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: null,
              truncated: false,
              created_at: '2026-12-16T04:01:00.000000Z',
            },
            {
              id: 2,
              session_id: 'sess_a',
              task_id: 'task_dup',
              role: 'assistant',
              kind: 'assistant',
              content: [{ type: 'text', text: '唯一正式回复' }],
              details: null,
              attachments: [],
              usage: null,
              stop_reason: 'stop',
              truncated: false,
              created_at: '2026-12-16T04:01:02.000000Z',
            },
          ],
          active_task: null,
          event_cursor: { buffer_instance_id: 'buf_1', seq: 5 },
        }),
      )
    }

    const ctrl = createV2SessionController()
    await ctrl.openSession('default', 'sess_a')

    const first = await ctrl.sendMessage('重试查房', [])
    assert.equal(first.ok, false)
    await flushMicrotasks()
    assert.equal(ctrl.state.connectionState, 'disconnected')

    const second = await ctrl.sendMessage('重试查房', [])
    assert.equal(second.ok, true)
    assert.equal(second.deduplicated, true)
    assert.equal(sentIds[0], sentIds[1])
    assert.equal(snapshotCalls, 2)
    assert.equal(eventUrls.length, 2)
    assert.ok(eventUrls[1].includes('after_seq=5'))
    assert.equal(ctrl.state.activeTask, null)
    assert.equal(ctrl.state.connectionState, 'connected')
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [1, 2],
    )

    // Duplicate replay on reopened stream must not create duplicate messages.
    stream2.push({
      event_id: 'buf_1:6',
      buffer_instance_id: 'buf_1',
      seq: 6,
      session_id: 'sess_a',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: {
          id: 2,
          session_id: 'sess_a',
          task_id: 'task_dup',
          role: 'assistant',
          kind: 'assistant',
          content: [{ type: 'text', text: '唯一正式回复' }],
          details: null,
          attachments: [],
          usage: null,
          stop_reason: 'stop',
          truncated: false,
          created_at: '2026-12-16T04:01:02.000000Z',
        },
      },
    })
    await flushMicrotasks()
    assert.deepEqual(
      ctrl.state.messages.map((m) => m.id),
      [1, 2],
    )

    ctrl.dispose()
  })
})

const approval = {
  id: 'a1',
  workspace_id: 'default',
  session_id: 'sess_a',
  task_id: 't1',
  trigger_message_id: 42,
  tool_call_id: 'call',
  tool_name: 'update_workspace_preferences',
  title: '修改长期找房条件',
  summary: '修改月租上限',
  arguments: {},
  preview: {
    before: { max_monthly_rent_cny: 3000 },
    after: { max_monthly_rent_cny: 3500 },
  },
  status: 'pending',
  result: null,
  created_at: makeSummary().created_at,
  resolved_at: null,
} as const
const waitingTask = {
  id: 't1',
  session_id: 'sess_a',
  history_generation: 0,
  client_request_id: 'req',
  step_count: 1,
  stop_requested: false,
  status: 'waiting_approval',
  error_code: null,
  error_message: null,
  created_at: approval.created_at,
  updated_at: approval.created_at,
} as const
const waitingView = () =>
  makeView({
    active_task: waitingTask,
    pending_approval: approval,
    approval_history: [approval],
  })

it('approval events update history in place and resume the waiting task', async () => {
  const sse = controllableSse()
  globalThis.fetch = async (input) =>
    String(input).includes('/events')
      ? sse.response
      : jsonResponse(waitingView())
  const ctrl = createV2SessionController()
  await ctrl.openSession('default', 'sess_a')
  let seq = 0
  function push(type: SessionEvent['type'], payload: SessionEvent['payload']) {
    sse.push({
      type,
      payload,
      session_id: 'sess_a',
      history_generation: 0,
      buffer_instance_id: 'buf_1',
      event_id: 'buf_1:' + ++seq,
      seq,
    })
  }
  push('approval.updated', { approval: { ...approval, status: 'executing' } })
  await flushMicrotasks()
  assert.equal(ctrl.state.pendingApproval?.status, 'executing')
  push('approval.updated', { approval: { ...approval, status: 'completed' } })
  push('task.updated', { task: { ...waitingTask, status: 'running' } })
  await flushMicrotasks()
  assert.equal(ctrl.state.pendingApproval, null)
  assert.deepEqual(
    ctrl.state.approvalHistory.map((a) => a.status),
    ['completed'],
  )
  assert.equal(ctrl.state.activeTask?.status, 'running')
  ctrl.dispose()
})

it('approval is explicit, single-flight per card and a late receipt cannot replace the next card', async () => {
  const sse = controllableSse()
  const calls: { url: string; body: Record<string, unknown> }[] = []
  let finish!: (response: Response) => void
  globalThis.fetch = async (input, init) => {
    if (String(input).includes('/events')) return sse.response
    if (init?.method !== 'POST') return jsonResponse(waitingView())
    calls.push({ url: String(input), body: JSON.parse(String(init.body)) })
    return new Promise((resolve) => {
      finish = resolve
    })
  }
  const ctrl = createV2SessionController()
  await ctrl.openSession('default', 'sess_a')
  assert.equal((await ctrl.sendMessage('同意', [])).clearInput, false)
  assert.equal(calls.length, 0)
  const first = ctrl.decideApproval('a1', 'approve')
  void ctrl.decideApproval('a1', 'reject')
  assert.equal(calls.length, 1)
  assert.equal(
    calls[0]!.url,
    '/api/workspaces/default/sessions/sess_a/approvals/a1/decision',
  )
  assert.ok(calls[0]!.body.client_request_id)
  assert.deepEqual(calls[0]!.body, {
    task_id: 't1',
    batch_message_id: 42,
    history_generation: 0,
    client_request_id: calls[0]!.body.client_request_id,
    decision: 'approve',
  })
  for (const [index, card] of [
    { ...approval, status: 'completed' },
    { ...approval, id: 'a2' },
  ].entries()) {
    sse.push({
      type: 'approval.updated',
      payload: { approval: card },
      session_id: 'sess_a',
      history_generation: 0,
      buffer_instance_id: 'buf_1',
      event_id: 'buf_1:' + (index + 1),
      seq: index + 1,
    })
  }
  await flushMicrotasks()
  finish(jsonResponse({ ...approval, status: 'executing' }, 202))
  await first
  assert.equal(ctrl.state.pendingApproval?.id, 'a2')
  assert.equal(ctrl.state.approvalHistory[0]?.status, 'completed')
  const second = ctrl.decideApproval('a2', 'reject')
  assert.equal(calls[1]?.body.decision, 'reject')
  finish(jsonResponse({ ...approval, id: 'a2', status: 'rejected' }, 202))
  await second
  assert.equal(ctrl.state.pendingApproval, null)
  ctrl.dispose()
})

for (const conflict of [true, false])
  it(
    'approval resyncs after ' + (conflict ? '409' : 'lost response'),
    async () => {
      let reads = 0
      globalThis.fetch = async (input, init) => {
        if (String(input).includes('/events')) return controllableSse().response
        if (init?.method === 'POST') {
          if (conflict) return jsonResponse({ detail: 'private' }, 409)
          throw new Error('private')
        }
        return jsonResponse(
          ++reads === 1
            ? waitingView()
            : makeView({
                approval_history: [{ ...approval, status: 'failed' }],
              }),
        )
      }
      const ctrl = createV2SessionController()
      await ctrl.openSession('default', 'sess_a')
      await ctrl.decideApproval('a1', 'approve')
      assert.equal(reads, 2)
      assert.equal(ctrl.state.pendingApproval, null)
      assert.equal(ctrl.state.approvalHistory[0]?.status, 'failed')
      assert.match(ctrl.errorMessage, conflict ? /状态已变化/ : /未能确认/)
      assert.doesNotMatch(ctrl.errorMessage, /private/)
      ctrl.dispose()
    },
  )

it('approval failure after switching sessions cannot resync or warn the new session', async () => {
  let reads = 0
  let fail!: (reason: Error) => void
  globalThis.fetch = async (input, init) => {
    if (String(input).includes('/events')) return controllableSse().response
    if (init?.method === 'POST')
      return new Promise((_resolve, reject) => {
        fail = reject
      })
    reads++
    return jsonResponse(
      String(input).includes('sess_b')
        ? makeView({ session: makeSummary({ id: 'sess_b' }) })
        : waitingView(),
    )
  }
  const ctrl = createV2SessionController()
  await ctrl.openSession('default', 'sess_a')
  const decision = ctrl.decideApproval('a1', 'reject')
  await ctrl.openSession('default', 'sess_b')
  fail(new Error('network'))
  await decision
  assert.equal(reads, 2)
  assert.equal(ctrl.errorMessage, '')
  assert.equal(ctrl.state.decidingId, null)
  assert.deepEqual(ctrl.state.approvalHistory, [])
  ctrl.dispose()
})

const originalWorkspace: Workspace = {
  id: 'default',
  name: '杭州',
  city: '杭州',
  max_monthly_rent_cny: 4500,
  lease_months: null,
  destination_address: null,
  preferences_text: '',
  created_at: approval.created_at,
  updated_at: approval.created_at,
  session_count: 1,
  listing_count: 0,
  pending_count: 0,
}

for (const mode of ['SSE', '409', 'sync']) {
  it(
    'reads workspace facts once after completed approval via ' + mode,
    async () => {
      const stream = controllableSse()
      const completed = { ...approval, status: 'completed' } as const
      let reads = 0
      let first = true
      let current = originalWorkspace
      globalThis.fetch = async (input, init) => {
        if (String(input) === '/api/workspaces') {
          reads++
          return jsonResponse([
            { ...originalWorkspace, max_monthly_rent_cny: 4000 },
          ])
        }
        if (String(input).includes('/events'))
          return stream.response.bodyUsed
            ? controllableSse().response
            : stream.response
        if (init?.method === 'POST') return jsonResponse({}, 409)
        if (first) {
          first = false
          return jsonResponse(waitingView())
        }
        return jsonResponse(makeView({ approval_history: [completed] }))
      }
      const facts = createWorkspaceFacts((rows) => {
        current = rows[0]!
      })
      const ctrl = createV2SessionController({
        onChange: (state) => facts.observe(state.approvalHistory),
      })
      try {
        await ctrl.openSession('default', 'sess_a')
        assert.equal(reads, 0)
        if (mode === 'SSE') {
          stream.push({
            type: 'approval.updated',
            payload: { approval: completed },
            session_id: 'sess_a',
            history_generation: 0,
            buffer_instance_id: 'buf_1',
            event_id: 'buf_1:1',
            seq: 1,
          })
        } else if (mode === '409') await ctrl.decideApproval('a1', 'approve')
        else {
          stream.close()
          await flushMicrotasks()
          assert.equal(ctrl.state.connectionState, 'disconnected')
          await ctrl.syncNow()
        }
        await flushMicrotasks()
        assert.equal(current.max_monthly_rent_cny, 4000)
        if (mode === 'SSE') assert.equal(stream.isCancelled(), false)
        await ctrl.syncNow()
        await flushMicrotasks()
        assert.equal(reads, 1)
        assert.equal(ctrl.activeSessionId, 'sess_a')
      } finally {
        ctrl.dispose()
      }
    },
  )
}

it('blocks a stale editor without changing its original fields', async () => {
  globalThis.fetch = async () =>
    jsonResponse([{ ...originalWorkspace, max_monthly_rent_cny: 4000 }])
  const facts = createWorkspaceFacts(() => {})
  assert.equal(await facts.checkEdit(originalWorkspace), false)
  assert.equal(originalWorkspace.max_monthly_rent_cny, 4500)
})
it('keeps the newest facts when two approvals finish and reads resolve out of order', async () => {
  const requests: ((response: Response) => void)[] = []
  globalThis.fetch = () =>
    new Promise<Response>((resolve) => requests.push(resolve))
  const budgets: (number | null)[] = []
  const facts = createWorkspaceFacts((rows) =>
    budgets.push(rows[0]!.max_monthly_rent_cny),
  )
  const card = { ...approval, status: 'completed' } as const
  facts.observe([card])
  facts.observe([card, { ...card, id: 'a2' }])
  assert.equal(requests.length, 2)
  requests[1]!(
    jsonResponse([{ ...originalWorkspace, max_monthly_rent_cny: 3800 }]),
  )
  await flushMicrotasks(1)
  requests[0]!(jsonResponse([originalWorkspace]))
  await flushMicrotasks(1)
  assert.deepEqual(budgets, [3800])
})

it('retries a failed refresh on a fresh snapshot and allows unchanged criteria', async () => {
  let reads = 0
  let failures = 0
  globalThis.fetch = async () => {
    if (++reads === 1) throw new Error('offline')
    return jsonResponse([{ ...originalWorkspace, session_count: 2 }])
  }
  const facts = createWorkspaceFacts(
    () => {},
    () => failures++,
  )
  const card = { ...approval, status: 'completed' } as const
  facts.observe([card])
  await flushMicrotasks(1)
  assert.equal(failures, 1)
  facts.observe([card])
  await flushMicrotasks(1)
  assert.equal(reads, 2)
  assert.equal(await facts.checkEdit(originalWorkspace), true)
})
