import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'

import type {
  ActiveTurn,
  AgentSession,
  CancelTurnResult,
  Credentials,
  RewindResult,
  Turn,
} from '../src/agent'
import { ApiError } from '../src/http'
import {
  createBrowserSessionStorage,
  createLegacySessionTransport,
  createWorkspaceSessionTransport,
  parseCredentials,
  type KeyValueStorage,
} from '../src/session/transport'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

const VALID_ID = '0123456789abcdef0123456789abcdef'
const VALID_TOKEN = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmno_-'
const VALID_REQUEST_ID = 'fedcba9876543210fedcba9876543210'

const sampleTurn: Turn = {
  id: 3,
  text: '帮我筛选上海 4500 以内',
  reply: '已筛选出 2 套候选房源。',
  mode: 'model',
  trace: {
    tool: 'search_listings',
    status: 'ok',
    arguments: {},
    result: {},
  },
  metrics: {
    load_ms: 8,
    sql_queries: 2,
    estimated_input_tokens: 120,
    output_reserved: 256,
    trimmed_tools: 0,
    summarized_turns: 0,
  },
}

const sampleSession: AgentSession = {
  id: VALID_ID,
  workspace_id: 'ws/alpha',
  title: '上海找房',
  mode: 'model',
  facts: {
    city: '上海',
    max_monthly_rent_cny: 4500,
    lease_months: 12,
  },
  pending: null,
  pending_action: null,
  summary: '',
  turns: [sampleTurn],
  before: 10,
  active_request: null,
}

it('explicit continuation posts just the pause turn and returns the session', async () => {
  globalThis.fetch = async (url, init) => {
    assert.equal(
      String(url),
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}/tasks/task%2F1/continue`,
    )
    assert.equal(init?.method, 'POST')
    assert.deepEqual(JSON.parse(String(init?.body)), { after_turn_id: 7 })
    return jsonResponse(sampleSession)
  }
  const transport = createWorkspaceSessionTransport('ws/alpha', VALID_ID)
  assert.deepEqual(await transport.continueTask?.('task/1', 7), sampleSession)
})

const sampleRewindResult: RewindResult = {
  session: sampleSession,
  rewound_turn_id: 3,
  removed_turns: 1,
  restored_text: '帮我筛选上海 4500 以内',
  had_snapshot: true,
}

const sampleCancelResult: CancelTurnResult = {
  cancelled: true,
  request_id: VALID_REQUEST_ID,
  status: 'cancelling',
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function sseResponse(payload: string): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(payload))
      controller.close()
    },
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
  })
}

function createMemoryKeyValueStorage(): KeyValueStorage & {
  store: Map<string, string>
} {
  const store = new Map<string, string>()
  return {
    store,
    getItem(key: string) {
      return store.get(key) ?? null
    },
    setItem(key: string, value: string) {
      store.set(key, value)
    },
    removeItem(key: string) {
      store.delete(key)
    },
  }
}

describe('session/transport.ts adapters', () => {
  it('previews task inputs and running requests without confirming either', async () => {
    const calls: unknown[] = []
    const preview = {
      version: 'v2',
      restored_text: '优先安静',
      messages: ['优先安静'],
      invalidated_cards: [],
      undo_options: [],
      applied_changes: [],
      verifying: false,
    }
    globalThis.fetch = async (url, init) => {
      calls.push([
        String(url),
        init?.method,
        JSON.parse(String(init?.body)),
        new Headers(init?.headers).get('Authorization'),
      ])
      return jsonResponse(preview)
    }
    assert.deepEqual(
      await createWorkspaceSessionTransport('ws', VALID_ID).previewRewind({
        input_id: 'answer',
      }),
      preview,
    )
    assert.deepEqual(
      await createLegacySessionTransport({
        id: VALID_ID,
        token: VALID_TOKEN,
      }).previewRewind({ request_id: VALID_REQUEST_ID }),
      preview,
    )
    assert.deepEqual(calls, [
      [
        `/api/workspaces/ws/sessions/${VALID_ID}/rewind/preview`,
        'POST',
        { input_id: 'answer' },
        null,
      ],
      [
        `/api/agent/sessions/${VALID_ID}/rewind/preview`,
        'POST',
        { request_id: VALID_REQUEST_ID },
        `Bearer ${VALID_TOKEN}`,
      ],
    ])
  })

  it('delegates workspace transport readSession, streamTurn, rewind, and cancelTurn to workspace endpoints', async () => {
    const calls: Array<{ url: string; method: string; body?: string }> = []
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? init.body : undefined
      calls.push({ url, method, body })

      if (url.endsWith('/turns/stream')) {
        return sseResponse(
          `event: completed\ndata: ${JSON.stringify(sampleTurn)}\n\n`,
        )
      }
      if (url.endsWith('/rewind')) {
        return jsonResponse(sampleRewindResult)
      }
      if (url.endsWith('/cancel')) {
        return jsonResponse(sampleCancelResult)
      }
      if (url.endsWith('/stop')) {
        return jsonResponse({
          ...sampleSession,
          task: {
            id: 'task-1',
            status: 'stopped',
            pending_action_id: null,
          },
        })
      }
      return jsonResponse(sampleSession)
    }

    const transport = createWorkspaceSessionTransport('ws/alpha', VALID_ID)
    assert.equal(transport.mode, 'workspace')
    assert.equal(transport.workspaceId, 'ws/alpha')
    assert.equal(transport.sessionId, VALID_ID)
    assert.equal(transport.canRename, true)
    assert.equal(transport.supportsServerCancel, true)
    assert.equal(typeof transport.cancelTurn, 'function')
    assert.equal(typeof transport.stopTask, 'function')

    const read = await transport.readSession(25)
    assert.deepEqual(read, sampleSession)

    const request: ActiveTurn = {
      request_id: VALID_REQUEST_ID,
      text: '帮我筛选上海 4500 以内',
      exclude_listing_ids: ['A'],
      tool: null,
    }
    const turn = await transport.streamTurn(request)
    assert.deepEqual(turn, sampleTurn)

    const rewound = await transport.rewind(
      { turn_id: 3 },
      'v1',
      ['budget'],
      ['B', 'C'],
    )
    assert.deepEqual(rewound, sampleRewindResult)

    const cancelled = await transport.cancelTurn?.(VALID_REQUEST_ID)
    assert.deepEqual(cancelled, sampleCancelResult)

    const stopped = await transport.stopTask?.('task/1')
    assert.equal(stopped?.task?.status, 'stopped')

    assert.equal(calls.length, 5)
    assert.equal(
      calls[0].url,
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}?before=25`,
    )
    assert.equal(calls[0].method, 'GET')

    assert.equal(
      calls[1].url,
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}/turns/stream`,
    )
    assert.equal(calls[1].method, 'POST')
    assert.deepEqual(JSON.parse(calls[1].body ?? '{}'), {
      request_id: VALID_REQUEST_ID,
      text: '帮我筛选上海 4500 以内',
      exclude_listing_ids: ['A'],
    })

    assert.equal(
      calls[2].url,
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}/rewind`,
    )
    assert.equal(calls[2].method, 'POST')
    assert.deepEqual(JSON.parse(calls[2].body ?? '{}'), {
      turn_id: 3,
      version: 'v1',
      undo_action_ids: ['budget'],
      undo_listing_ids: ['B', 'C'],
    })

    assert.equal(
      calls[3].url,
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}/turns/${VALID_REQUEST_ID}/cancel`,
    )
    assert.equal(calls[3].method, 'POST')

    assert.equal(
      calls[4].url,
      `/api/workspaces/ws%2Falpha/sessions/${VALID_ID}/tasks/task%2F1/stop`,
    )
    assert.equal(calls[4].method, 'POST')
  })

  it('delegates legacy credential transport readSession, streamTurn, and rewind with Bearer auth and no server cancel', async () => {
    const calls: Array<{
      url: string
      method: string
      auth: string | null
      body?: string
    }> = []
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const headers = new Headers(init?.headers)
      const body = typeof init?.body === 'string' ? init.body : undefined
      calls.push({ url, method, auth: headers.get('Authorization'), body })

      if (url.endsWith('/turns/stream')) {
        return sseResponse(
          `event: completed\ndata: ${JSON.stringify(sampleTurn)}\n\n`,
        )
      }
      if (url.endsWith('/rewind')) {
        return jsonResponse(sampleRewindResult)
      }
      return jsonResponse(sampleSession)
    }

    const credentials: Credentials = { id: VALID_ID, token: VALID_TOKEN }
    const transport = createLegacySessionTransport(credentials)
    // Mutating caller object must not mutate transport credentials.
    credentials.token = 'mutated'

    assert.equal(transport.mode, 'legacy')
    assert.equal(transport.workspaceId, null)
    assert.equal(transport.sessionId, VALID_ID)
    assert.equal(transport.canRename, false)
    assert.equal(transport.supportsServerCancel, false)
    assert.equal(transport.cancelTurn, undefined)
    assert.equal(transport.stopTask, undefined)

    const read = await transport.readSession(12)
    assert.deepEqual(read, sampleSession)

    const turn = await transport.streamTurn({
      request_id: VALID_REQUEST_ID,
      text: '继续刚才的筛选',
      tool: null,
    })
    assert.deepEqual(turn, sampleTurn)

    const rewound = await transport.rewind({ turn_id: 3 }, 'v1')
    assert.deepEqual(rewound, sampleRewindResult)

    assert.equal(calls.length, 3)
    assert.equal(calls[0].url, `/api/agent/sessions/${VALID_ID}?before=12`)
    assert.equal(calls[0].auth, `Bearer ${VALID_TOKEN}`)

    assert.equal(calls[1].url, `/api/agent/sessions/${VALID_ID}/turns/stream`)
    assert.equal(calls[1].method, 'POST')
    assert.equal(calls[1].auth, `Bearer ${VALID_TOKEN}`)

    assert.equal(calls[2].url, `/api/agent/sessions/${VALID_ID}/rewind`)
    assert.equal(calls[2].method, 'POST')
    assert.equal(calls[2].auth, `Bearer ${VALID_TOKEN}`)
    assert.deepEqual(JSON.parse(calls[2].body ?? '{}'), {
      turn_id: 3,
      version: 'v1',
      undo_action_ids: [],
    })
  })
})

describe('session/transport.ts parseCredentials', () => {
  it('parses valid 32-hex id and 43-char token and strips extra fields', () => {
    const parsed = parseCredentials(
      JSON.stringify({ id: VALID_ID, token: VALID_TOKEN, extra: 'ignored' }),
    )
    assert.deepEqual(parsed, { id: VALID_ID, token: VALID_TOKEN })
  })

  it('rejects malformed JSON and invalid credential shapes with ApiError', () => {
    const invalidInputs = [
      '',
      'not-json',
      'null',
      '[]',
      '123',
      JSON.stringify({ id: VALID_ID.toUpperCase(), token: VALID_TOKEN }),
      JSON.stringify({ id: 'short', token: VALID_TOKEN }),
      JSON.stringify({ id: VALID_ID, token: `${VALID_TOKEN}x` }),
      JSON.stringify({ id: VALID_ID, token: VALID_TOKEN.slice(0, 42) }),
      JSON.stringify({ id: VALID_ID, token: `${VALID_TOKEN.slice(0, 42)}!` }),
      JSON.stringify({ id: VALID_ID }),
    ]

    for (const raw of invalidInputs) {
      assert.throws(
        () => parseCredentials(raw),
        (err: unknown) =>
          err instanceof ApiError &&
          err.message === '会话凭据格式有误，请检查 JSON 内容。',
      )
    }
  })
})

describe('session/transport.ts createBrowserSessionStorage', () => {
  it('persists and clears workspace session IDs and active turns under exact storage keys', () => {
    const backing = createMemoryKeyValueStorage()
    const storage = createBrowserSessionStorage(backing)

    assert.equal(storage.readSavedThreadId('ws-1'), null)

    storage.saveThreadId('ws-1', VALID_ID)
    assert.equal(backing.store.get('rent-agent-ws-session-ws-1'), VALID_ID)
    assert.equal(storage.readSavedThreadId('ws-1'), VALID_ID)

    storage.saveThreadId('ws-1', null)
    assert.equal(backing.store.has('rent-agent-ws-session-ws-1'), false)
    assert.equal(storage.readSavedThreadId('ws-1'), null)

    // Empty stored value reads back as null.
    backing.store.set('rent-agent-ws-session-ws-1', '')
    assert.equal(storage.readSavedThreadId('ws-1'), null)

    // Persisting active turn omits attachments.
    storage.persistActiveTurn(VALID_ID, {
      request_id: VALID_REQUEST_ID,
      text: '帮我查静安寺通勤',
      exclude_listing_ids: ['A'],
      tool: 'compare_listings',
      attachments: [
        {
          mime_type: 'image/png',
          data_base64: 'AAAA',
          filename: 'room.png',
        },
      ],
    })
    const storedRaw = backing.store.get(`rent-agent-active-turn-${VALID_ID}`)
    assert.ok(storedRaw)
    assert.deepEqual(JSON.parse(storedRaw), {
      request_id: VALID_REQUEST_ID,
      text: '帮我查静安寺通勤',
      exclude_listing_ids: ['A'],
      tool: 'compare_listings',
    })

    assert.deepEqual(storage.readSavedTurn(VALID_ID), {
      request_id: VALID_REQUEST_ID,
      text: '帮我查静安寺通勤',
      exclude_listing_ids: ['A'],
      tool: 'compare_listings',
    })

    // Clearing with mismatched request_id preserves stored turn.
    storage.clearSavedTurn(VALID_ID, '00000000000000000000000000000000')
    assert.notEqual(storage.readSavedTurn(VALID_ID), null)

    // Clearing with matching request_id removes stored turn.
    storage.clearSavedTurn(VALID_ID, VALID_REQUEST_ID)
    assert.equal(storage.readSavedTurn(VALID_ID), null)
    assert.equal(backing.store.has(`rent-agent-active-turn-${VALID_ID}`), false)

    // Clearing without request_id removes unconditionally.
    storage.persistActiveTurn(VALID_ID, {
      request_id: VALID_REQUEST_ID,
      text: '再试一次',
      tool: null,
    })
    storage.clearSavedTurn(VALID_ID)
    assert.equal(storage.readSavedTurn(VALID_ID), null)
  })

  it('tolerates corrupted JSON, invalid active turn schema, unavailable storage, and throwing storage', () => {
    const backing = createMemoryKeyValueStorage()
    const storage = createBrowserSessionStorage(backing)

    backing.store.set(`rent-agent-active-turn-${VALID_ID}`, '{broken-json')
    assert.equal(storage.readSavedTurn(VALID_ID), null)

    backing.store.set(
      `rent-agent-active-turn-${VALID_ID}`,
      JSON.stringify({ request_id: 'invalid-id', text: 'hello', tool: null }),
    )
    assert.equal(storage.readSavedTurn(VALID_ID), null)

    backing.store.set(
      `rent-agent-active-turn-${VALID_ID}`,
      JSON.stringify({ request_id: VALID_REQUEST_ID, text: 123, tool: null }),
    )
    assert.equal(storage.readSavedTurn(VALID_ID), null)

    // Missing browser storage in non-DOM environment safely no-ops.
    const defaultStorage = createBrowserSessionStorage()
    assert.equal(defaultStorage.readSavedThreadId('ws-1'), null)
    assert.equal(defaultStorage.readSavedTurn(VALID_ID), null)
    assert.doesNotThrow(() => {
      defaultStorage.saveThreadId('ws-1', VALID_ID)
      defaultStorage.persistActiveTurn(VALID_ID, {
        request_id: VALID_REQUEST_ID,
        text: 'hello',
        tool: null,
      })
      defaultStorage.clearSavedTurn(VALID_ID, VALID_REQUEST_ID)
    })

    // Throwing storage (e.g. quota exceeded or private browsing security error) never throws.
    const throwingStorage = createBrowserSessionStorage({
      getItem() {
        throw new Error('SecurityError')
      },
      setItem() {
        throw new Error('QuotaExceededError')
      },
      removeItem() {
        throw new Error('SecurityError')
      },
    })
    assert.equal(throwingStorage.readSavedThreadId('ws-1'), null)
    assert.equal(throwingStorage.readSavedTurn(VALID_ID), null)
    assert.doesNotThrow(() => {
      throwingStorage.saveThreadId('ws-1', VALID_ID)
      throwingStorage.saveThreadId('ws-1', null)
      throwingStorage.persistActiveTurn(VALID_ID, {
        request_id: VALID_REQUEST_ID,
        text: 'hello',
        tool: null,
      })
      throwingStorage.clearSavedTurn(VALID_ID)
      throwingStorage.clearSavedTurn(VALID_ID, VALID_REQUEST_ID)
    })
  })
})
