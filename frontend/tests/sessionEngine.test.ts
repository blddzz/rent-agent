import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  approvePendingAction,
  extractPendingAction,
  TurnEndedError,
  type ActiveTurn,
  type AgentSession,
  type CancelTurnResult,
  type CreatedWorkspaceSession,
  type Credentials,
  type PendingAction,
  type RewindResult,
  type SessionSummary,
  type StreamTurnOptions,
  type Turn,
} from '../src/agent'
import { ApiError } from '../src/http'
import {
  extractApprovedSnapshotFallbacks,
  resolveEffectivePendingAction,
} from '../src/session/approvals'
import type { TurnSideEffects } from '../src/session/effects'
import {
  AgentSessionEngine,
  type AgentSessionState,
  type SessionEngineApi,
  type SessionEngineDeps,
  type SessionTimerPort,
} from '../src/session/engine'
import {
  getComposerInteraction,
  getComposerSendBlock,
  getTaskStatusDisplay,
  getTaskInputDisplay,
  partitionTaskInputs,
} from '../src/session/tasks'
import type {
  SessionStoragePort,
  SessionTransport,
} from '../src/session/transport'

const SESSION_A = '0123456789abcdef0123456789abcdef'
const SESSION_B = 'abcdef0123456789abcdef0123456789'
const LEGACY_ID = '11112222333344445555666677778888'
const VALID_TOKEN = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmno_-'
const REQ_1 = 'fedcba9876543210fedcba9876543210'
const REQ_2 = '00112233445566778899aabbccddeeff'

function makeTurn(overrides: Partial<Turn> = {}): Turn {
  return {
    id: 1,
    text: '帮我筛选上海 4500 以内的房源',
    reply: '已为你找到 2 套候选房源。',
    mode: 'model',
    trace: {
      tool: 'search_listings',
      status: 'ok',
      arguments: {},
      result: {},
    },
    metrics: {
      load_ms: 12,
      sql_queries: 3,
      estimated_input_tokens: 180,
      output_reserved: 256,
      trimmed_tools: 0,
      summarized_turns: 0,
    },
    ...overrides,
  }
}

function makeSummary(overrides: Partial<SessionSummary> = {}): SessionSummary {
  return {
    id: SESSION_A,
    workspace_id: 'ws-1',
    title: '上海找房',
    mode: 'model',
    turn_count: 1,
    has_pending: false,
    last_message_preview: '已为你找到 2 套候选房源。',
    updated_at: '2026-12-07T08:00:00Z',
    ...overrides,
  }
}

function makeSession(overrides: Partial<AgentSession> = {}): AgentSession {
  return {
    id: SESSION_A,
    workspace_id: 'ws-1',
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
    turns: [],
    before: null,
    active_request: null,
    ...overrides,
  }
}

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (reason?: unknown) => void
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function createMemoryStorage(): SessionStoragePort & {
  threads: Map<string, string>
  turns: Map<string, ActiveTurn>
} {
  const threads = new Map<string, string>()
  const turns = new Map<string, ActiveTurn>()
  return {
    threads,
    turns,
    readSavedThreadId(workspaceId) {
      return threads.get(workspaceId) ?? null
    },
    saveThreadId(workspaceId, sessionId) {
      if (sessionId) threads.set(workspaceId, sessionId)
      else threads.delete(workspaceId)
    },
    readSavedTurn(sessionId) {
      return turns.get(sessionId) ?? null
    },
    persistActiveTurn(sessionId, request) {
      turns.set(sessionId, {
        request_id: request.request_id,
        text: request.text,
        tool: request.tool,
      })
    },
    clearSavedTurn(sessionId, requestId) {
      if (
        requestId !== undefined &&
        turns.get(sessionId)?.request_id !== requestId
      ) {
        return
      }
      turns.delete(sessionId)
    },
  }
}

interface FakeTimers extends SessionTimerPort {
  pendingCount(): number
  advanceBy(ms: number): void
}

function createFakeTimers(): FakeTimers {
  let now = 0
  let nextId = 1
  const tasks = new Map<number, { due: number; fn: () => void }>()
  return {
    setTimeout(callback, ms) {
      const id = nextId++
      tasks.set(id, { due: now + ms, fn: callback })
      return id
    },
    clearTimeout(handle) {
      if (typeof handle === 'number') {
        tasks.delete(handle)
      }
    },
    pendingCount() {
      return tasks.size
    },
    advanceBy(ms) {
      now += ms
      while (true) {
        let nextEntry: [number, { due: number; fn: () => void }] | null = null
        for (const entry of tasks.entries()) {
          if (entry[1].due <= now) {
            if (!nextEntry || entry[1].due < nextEntry[1].due) {
              nextEntry = entry
            }
          }
        }
        if (!nextEntry) break
        const [id, task] = nextEntry
        tasks.delete(id)
        task.fn()
      }
    },
  }
}

interface FakeTransportHandlers {
  readSession?: (before?: number) => Promise<AgentSession>
  streamTurn?: (
    request: ActiveTurn,
    options?: StreamTurnOptions,
  ) => Promise<Turn | null>
  rewind?: (turnId: number) => Promise<RewindResult>
  cancelTurn?: (requestId: string) => Promise<CancelTurnResult>
}

function createFakeTransport(
  mode: 'workspace' | 'legacy',
  sessionId: string,
  workspaceId: string | null,
  handlers: FakeTransportHandlers = {},
): SessionTransport {
  const base: SessionTransport = {
    mode,
    sessionId,
    workspaceId,
    canRename: mode === 'workspace',
    supportsServerCancel: mode === 'workspace',
    readSession(before?: number) {
      if (handlers.readSession) return handlers.readSession(before)
      return Promise.resolve(makeSession({ id: sessionId }))
    },
    streamTurn(request: ActiveTurn, options?: StreamTurnOptions) {
      if (handlers.streamTurn) return handlers.streamTurn(request, options)
      return Promise.resolve(makeTurn({ text: request.text }))
    },
    async previewRewind() {
      throw new Error('Unexpected preview')
    },
    rewind(target) {
      const turnId = target.turn_id ?? 0
      if (handlers.rewind) return handlers.rewind(turnId)
      return Promise.resolve({
        session: makeSession({ id: sessionId }),
        rewound_turn_id: turnId,
        removed_turns: 1,
        restored_text: '',
        had_snapshot: true,
      })
    },
  }
  if (mode === 'workspace') {
    base.cancelTurn = (requestId: string) => {
      if (handlers.cancelTurn) return handlers.cancelTurn(requestId)
      return Promise.resolve({
        cancelled: true,
        request_id: requestId,
        status: 'cancelling',
      })
    }
  }
  return base
}

function createTestHarness(overrides: Partial<SessionEngineDeps> = {}) {
  const storage = createMemoryStorage()
  const timers = createFakeTimers()
  const sideEffects: TurnSideEffects[] = []
  const answers: string[] = []
  const restoredDrafts: string[] = []
  const deltas: string[] = []
  const resets: string[] = []
  let sessionsChangedCount = 0
  let reqCounter = 0
  const reqIds = [REQ_1, REQ_2]

  const defaultApi: SessionEngineApi = {
    fetchWorkspaceSessions: async () => [],
    createWorkspaceSession: async (wsId) =>
      ({
        id: SESSION_A,
        token: VALID_TOKEN,
        workspace_id: wsId,
        title: '新对话',
      }) satisfies CreatedWorkspaceSession,
    renameWorkspaceSession: async (wsId, sessionId, title) =>
      makeSummary({ id: sessionId, workspace_id: wsId, title }),
    deleteWorkspaceSession: async (_wsId, sessionId) => ({
      deleted: true,
      id: sessionId,
    }),
    approvePendingAction: async (_wsId, _sid, id) =>
      ({
        id,
        session_id: SESSION_A,
        workspace_id: 'ws-1',
        tool: 'save_external_candidate',
        title: '保存候选',
        summary: '已保存',
        preview: {},
        status: 'approved',
        created_at: '2026-12-07T08:00:00Z',
      }) satisfies PendingAction,
    rejectPendingAction: async (_wsId, _sid, id) =>
      ({
        id,
        session_id: SESSION_A,
        workspace_id: 'ws-1',
        tool: 'save_external_candidate',
        title: '保存候选',
        summary: '已拒绝',
        preview: {},
        status: 'rejected',
        created_at: '2026-12-07T08:00:00Z',
      }) satisfies PendingAction,
    createWorkspaceTransport: (wsId, sid) =>
      createFakeTransport('workspace', sid, wsId),
    createLegacyTransport: (creds) =>
      createFakeTransport('legacy', creds.id, null),
    ...overrides.api,
  }

  const states: AgentSessionState[] = []
  const engine = new AgentSessionEngine({
    storage,
    timers,
    yieldPaint: async () => undefined,
    generateRequestId: () => reqIds[reqCounter++] ?? REQ_2,
    now: () => '2026-12-07T09:00:00.000Z',
    onStateChange: (state) => states.push(state),
    onSideEffects: (effects) => sideEffects.push(effects),
    onSessionsChanged: () => {
      sessionsChangedCount += 1
    },
    onAnswerAnnounced: (reply) => answers.push(reply),
    onDraftRestore: (draft) => restoredDrafts.push(draft),
    onStreamDelta: (chunk) => deltas.push(chunk),
    onSessionReset: (reason) => resets.push(reason),
    ...overrides,
    api: defaultApi,
  })

  return {
    engine,
    storage,
    timers,
    states,
    sideEffects,
    answers,
    restoredDrafts,
    deltas,
    resets,
    getSessionsChangedCount: () => sessionsChangedCount,
  }
}

describe('session/engine.ts core lifecycle (workspace & legacy)', () => {
  it('auto-creates a workspace session on first send, streams progress/delta, merges turns, and dispatches side effects', async () => {
    let readCount = 0
    const completedTurn = makeTurn({
      id: 10,
      text: '帮我保存这套房源并记下偏好',
      reply: '已保存房源并更新偏好。',
      trace: {
        tool: 'respond_to_user',
        status: 'ok',
        arguments: {},
        result: {},
        steps: [
          {
            tool: 'save_external_candidate',
            arguments: {},
            status: 'ok',
            result: {},
          },
          {
            tool: 'update_workspace_preferences',
            arguments: {},
            status: 'ok',
            result: {},
          },
        ],
      },
    })

    const observedDuringStream: {
      stepsCount: number
      reply: string
      progress: string
    } = { stepsCount: 0, reply: '', progress: '' }
    let acceptedCalled = false
    let listRefreshCalls = 0
    let createdOnServer = false

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (wsId) => {
          listRefreshCalls += 1
          return createdOnServer
            ? [
                makeSummary({
                  id: SESSION_A,
                  workspace_id: wsId,
                  title: '保存房源会话',
                  turn_count: 1,
                }),
              ]
            : []
        },
        createWorkspaceSession: async (wsId) => {
          createdOnServer = true
          return {
            id: SESSION_A,
            token: VALID_TOKEN,
            workspace_id: wsId,
            title: '新对话',
          }
        },
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () => {
              readCount += 1
              if (readCount === 1) {
                return makeSession({
                  id: sid,
                  workspace_id: wsId,
                  turns: [],
                  before: 5,
                })
              }
              return makeSession({
                id: sid,
                workspace_id: wsId,
                title: '保存房源会话',
                turns: [completedTurn],
                before: null,
              })
            },
            streamTurn: async (request, options) => {
              assert.equal(request.request_id, REQ_1)
              await options?.onProgress?.({ stage: 'planning', step: 1 })
              await options?.onProgress?.({
                stage: 'tool_started',
                tool: 'save_external_candidate',
                step: 1,
              })
              await options?.onProgress?.({
                stage: 'tool_finished',
                tool: 'save_external_candidate',
                status: 'ok',
                step: 1,
                summary: '已加入候选',
                duration_ms: 120,
              })
              options?.onDelta?.('已保存')
              options?.onDelta?.('房源。')
              const snap = harness.engine.getState()
              observedDuringStream.stepsCount = snap.liveSteps.length
              observedDuringStream.reply = snap.streamingReply
              observedDuringStream.progress = snap.progress
              return completedTurn
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    // Workspace initially has 1 session in fetchWorkspaceSessions; create a blank session first.
    harness.engine.createNewSession('ws-1')
    assert.equal(harness.engine.getState().activeSessionId, null)
    assert.equal(harness.engine.getState().session, null)
    assert.equal(harness.storage.readSavedThreadId('ws-1'), null)

    await harness.engine.send('  帮我保存这套房源并记下偏好  ', undefined, {
      onAccepted: () => {
        acceptedCalled = true
      },
    })

    const final = harness.engine.getState()
    assert.equal(acceptedCalled, true)
    assert.equal(observedDuringStream.stepsCount, 1)
    assert.equal(observedDuringStream.reply, '已保存房源。')
    assert.equal(observedDuringStream.progress, '正在生成回复…')
    assert.deepEqual(harness.deltas, ['已保存', '房源。'])

    assert.equal(final.activeSessionId, SESSION_A)
    assert.deepEqual(final.credentials, { id: SESSION_A, token: VALID_TOKEN })
    assert.equal(final.working, false)
    assert.equal(final.activeTurn, null)
    assert.equal(final.streamingReply, '')
    assert.deepEqual(final.liveSteps, [])
    assert.equal(final.session?.turns.length, 1)
    assert.equal(final.session?.turns[0].id, 10)
    // Preserves previous `before` cursor across post-turn session refresh.
    assert.equal(final.session?.before, 5)
    assert.equal(harness.storage.readSavedThreadId('ws-1'), SESSION_A)
    assert.equal(harness.storage.readSavedTurn(SESSION_A), null)
    assert.deepEqual(harness.answers, ['已保存房源并更新偏好。'])
    assert.deepEqual(harness.sideEffects, [
      {
        refreshListings: true,
        refreshWorkspace: true,
        refreshMemories: false,
      },
    ])
    assert.ok(listRefreshCalls >= 2)
    assert.equal(harness.getSessionsChangedCount(), 2)
  })

  it('restores a legacy credential session, streams a turn without workspace list refresh, and rejects invalid credentials', async () => {
    const legacyTurn = makeTurn({
      id: 21,
      text: '记录偏好：不要顶楼',
      reply: '已记入决策记忆。',
      trace: {
        tool: 'record_workspace_memory',
        status: 'ok',
        arguments: {},
        result: {},
      },
    })

    let fetchListCalls = 0
    let legacyReadCount = 0
    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => {
          fetchListCalls += 1
          return []
        },
        createLegacyTransport: (creds: Credentials) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: async () => {
              legacyReadCount += 1
              return makeSession({
                id: creds.id,
                turns: legacyReadCount === 1 ? [] : [legacyTurn],
              })
            },
            streamTurn: async (_req, options) => {
              options?.onDelta?.('已记入决策记忆。')
              return legacyTurn
            },
          }),
      },
    })

    const badOk = await harness.engine.restoreLegacySession('not-valid-json')
    assert.equal(badOk, false)
    assert.equal(
      harness.engine.getState().dialogError,
      '会话凭据格式有误，请检查 JSON 内容。',
    )
    assert.equal(harness.engine.getState().legacyMode, false)

    const validRaw = JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN })
    const ok = await harness.engine.restoreLegacySession(validRaw)
    assert.equal(ok, true)
    assert.equal(harness.engine.getState().legacyMode, true)
    assert.equal(harness.engine.getState().activeSessionId, null)
    assert.deepEqual(harness.engine.getState().credentials, {
      id: LEGACY_ID,
      token: VALID_TOKEN,
    })

    await harness.engine.send('记录偏好：不要顶楼')
    const state = harness.engine.getState()
    assert.equal(state.session?.turns.length, 1)
    assert.equal(state.session?.turns[0].id, 21)
    assert.equal(fetchListCalls, 0)
    assert.equal(harness.getSessionsChangedCount(), 0)
    assert.deepEqual(harness.sideEffects, [
      {
        refreshListings: false,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    ])
  })

  it('renames and deletes workspace sessions, falling back to next session or clearing saved session ID', async () => {
    const summaryA = makeSummary({ id: SESSION_A, title: '原会话 A' })
    const summaryB = makeSummary({ id: SESSION_B, title: '会话 B' })
    let serverList = [summaryA, summaryB]
    const sessionReadIds: string[] = []

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [...serverList],
        renameWorkspaceSession: async (wsId, sid, title) => {
          const updated = makeSummary({ id: sid, workspace_id: wsId, title })
          serverList = serverList.map((s) => (s.id === sid ? updated : s))
          return updated
        },
        deleteWorkspaceSession: async (_wsId, sid) => {
          serverList = serverList.filter((s) => s.id !== sid)
          return { deleted: true, id: sid }
        },
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () => {
              sessionReadIds.push(sid)
              return makeSession({
                id: sid,
                workspace_id: wsId,
                title: serverList.find((s) => s.id === sid)?.title ?? '',
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.equal(harness.engine.getState().activeSessionId, SESSION_A)

    const renamed = await harness.engine.renameSession(
      'ws-1',
      SESSION_A,
      '  重命名后 A  ',
    )
    assert.equal(renamed?.title, '重命名后 A')
    assert.equal(harness.engine.getState().session?.title, '重命名后 A')
    assert.equal(harness.engine.getState().sessions[0].title, '重命名后 A')

    // Delete active session A -> switches to remaining session B.
    const deletedA = await harness.engine.deleteSession('ws-1', SESSION_A)
    assert.equal(deletedA, true)
    assert.equal(harness.engine.getState().activeSessionId, SESSION_B)
    assert.equal(harness.storage.readSavedThreadId('ws-1'), SESSION_B)

    // Delete last session B -> clears active session and saved session ID.
    const deletedB = await harness.engine.deleteSession('ws-1', SESSION_B)
    assert.equal(deletedB, true)
    assert.equal(harness.engine.getState().activeSessionId, null)
    assert.equal(harness.engine.getState().session, null)
    assert.equal(harness.storage.readSavedThreadId('ws-1'), null)
    assert.deepEqual(sessionReadIds, [SESSION_A, SESSION_B])
  })
})

describe('session/engine.ts disconnect recovery and error semantics', () => {
  it('retains activeTurn on 5xx/network disconnect and succeeds on resume with same request_id', async () => {
    const resumedTurn = makeTurn({ id: 30, text: '查通勤', reply: '32 分钟。' })
    const seenRequestIds: string[] = []
    let attempt = 0

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: attempt >= 2 ? [resumedTurn] : [],
              }),
            streamTurn: async (request, options) => {
              attempt += 1
              seenRequestIds.push(request.request_id)
              if (attempt === 1) {
                options?.onDelta?.('部分内容')
                throw new ApiError('连接中断，可以恢复这一轮。')
              }
              return resumedTurn
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.send('查通勤')

    const interrupted = harness.engine.getState()
    assert.equal(interrupted.working, false)
    assert.equal(interrupted.activeTurn?.request_id, REQ_1)
    assert.equal(interrupted.streamingReply, '')
    assert.equal(interrupted.cancelling, false)
    assert.equal(interrupted.progress, '连接中断，可以恢复这一轮。')
    assert.equal(interrupted.error, '连接中断，可以恢复这一轮。')
    assert.deepEqual(harness.restoredDrafts, [])
    assert.equal(harness.storage.readSavedTurn(SESSION_A)?.request_id, REQ_1)

    await harness.engine.resume()
    const recovered = harness.engine.getState()
    assert.deepEqual(seenRequestIds, [REQ_1, REQ_1])
    assert.equal(recovered.activeTurn, null)
    assert.equal(recovered.error, '')
    assert.equal(recovered.session?.turns[0].id, 30)
    assert.equal(harness.storage.readSavedTurn(SESSION_A), null)
  })

  it('clears activeTurn and restores draft on TurnEndedError and 4xx ApiError, while retaining activeTurn on 502', async () => {
    const failures: unknown[] = [
      new TurnEndedError('模型调用超时，本轮已结束。'),
      new ApiError('参数校验失败', 422),
      new ApiError('上游网关异常', 502),
    ]
    let callIdx = 0

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
            streamTurn: async () => {
              throw failures[callIdx++]
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    // 1. TurnEndedError -> clears activeTurn + restores draft.
    await harness.engine.send('第一次提问')
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().error, '模型调用超时，本轮已结束。')
    assert.deepEqual(harness.restoredDrafts, ['第一次提问'])

    // 2. 422 ApiError -> clears activeTurn + restores draft.
    await harness.engine.send('第二次提问')
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().error, '参数校验失败')
    assert.deepEqual(harness.restoredDrafts, ['第一次提问', '第二次提问'])

    // 3. 502 ApiError -> keeps activeTurn for resume and does not restore draft.
    await harness.engine.send('第三次提问')
    assert.equal(harness.engine.getState().activeTurn?.text, '第三次提问')
    assert.equal(
      harness.engine.getState().progress,
      '连接中断，可以恢复这一轮。',
    )
    assert.equal(harness.engine.getState().error, '上游网关异常')
    assert.deepEqual(harness.restoredDrafts, ['第一次提问', '第二次提问'])
  })

  it('automatically resumes saved activeTurn from storage when selecting a session', async () => {
    const recoveredTurn = makeTurn({ id: 44, text: '恢复中的提问' })
    const streamedReqs: ActiveTurn[] = []

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: streamedReqs.length ? [recoveredTurn] : [],
              }),
            streamTurn: async (req) => {
              streamedReqs.push(req)
              return recoveredTurn
            },
          }),
      },
    })

    harness.storage.persistActiveTurn(SESSION_A, {
      request_id: REQ_1,
      text: '恢复中的提问',
      tool: null,
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.equal(streamedReqs[0]?.request_id, REQ_1)
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().session?.turns[0].id, 44)
  })
})

describe('session/engine.ts stop() cancellation and grace timers', () => {
  it('closes cleanly when server returns cancelling and SSE delivers cancelled event', async () => {
    const streamDeferred = createDeferred<Turn | null>()
    let streamOptions: StreamTurnOptions | undefined

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
            streamTurn: async (_req, options) => {
              streamOptions = options
              return streamDeferred.promise
            },
            cancelTurn: async (reqId) => ({
              cancelled: true,
              request_id: reqId,
              status: 'cancelling',
            }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const sendPromise = harness.engine.send('长耗时任务')
    await Promise.resolve()

    await harness.engine.stop()
    assert.equal(harness.engine.getState().cancelling, true)
    assert.equal(harness.engine.getState().progress, '正在停止生成…')
    assert.equal(harness.timers.pendingCount(), 1)

    streamOptions?.onCancelled?.({
      code: 'turn_cancelled',
      message: '已按请求中止。',
    })
    streamDeferred.resolve(null)
    await sendPromise

    const state = harness.engine.getState()
    assert.equal(state.working, false)
    assert.equal(state.cancelling, false)
    assert.equal(state.activeTurn, null)
    assert.equal(state.cancelledNotice, '已按请求中止。')
    assert.equal(harness.timers.pendingCount(), 0)
  })

  it('aborts and finalizes after 2500ms fallback timeout when SSE never emits cancelled', async () => {
    let aborted = false
    const streamDeferred = createDeferred<Turn | null>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
            streamTurn: async (_req, options) => {
              options?.signal?.addEventListener('abort', () => {
                aborted = true
                streamDeferred.resolve(null)
              })
              return streamDeferred.promise
            },
            cancelTurn: async (reqId) => ({
              cancelled: true,
              request_id: reqId,
              status: 'cancelling',
            }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const sendPromise = harness.engine.send('挂起流')
    await Promise.resolve()

    await harness.engine.stop()
    harness.timers.advanceBy(2499)
    assert.equal(aborted, false)
    assert.equal(harness.engine.getState().cancelling, true)

    harness.timers.advanceBy(1)
    assert.equal(aborted, true)
    await sendPromise

    assert.equal(harness.engine.getState().working, false)
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().cancelledNotice, '已停止生成。')
    assert.equal(harness.timers.pendingCount(), 0)
  })

  it('uses 350ms grace timer when server cancel reports not_running', async () => {
    let aborted = false
    const streamDeferred = createDeferred<Turn | null>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
            streamTurn: async (_req, options) => {
              options?.signal?.addEventListener('abort', () => {
                aborted = true
                streamDeferred.resolve(null)
              })
              return streamDeferred.promise
            },
            cancelTurn: async (reqId) => ({
              cancelled: false,
              request_id: reqId,
              status: 'not_running',
            }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const sendPromise = harness.engine.send('未运行任务')
    await Promise.resolve()

    await harness.engine.stop()
    harness.timers.advanceBy(349)
    assert.equal(aborted, false)

    harness.timers.advanceBy(1)
    assert.equal(aborted, true)
    await sendPromise

    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().cancelledNotice, '已停止生成。')
    assert.equal(harness.timers.pendingCount(), 0)
  })

  it('aborts immediately in legacy mode without calling server cancel', async () => {
    let aborted = false
    const streamDeferred = createDeferred<Turn | null>()

    const harness = createTestHarness({
      api: {
        createLegacyTransport: (creds) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: async () => makeSession({ id: creds.id }),
            streamTurn: async (_req, options) => {
              options?.signal?.addEventListener('abort', () => {
                aborted = true
                streamDeferred.resolve(null)
              })
              return streamDeferred.promise
            },
          }),
      },
    })

    await harness.engine.restoreLegacySession(
      JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN }),
    )
    const sendPromise = harness.engine.send('旧凭据流式请求')
    await Promise.resolve()

    await harness.engine.stop()
    assert.equal(aborted, true)
    assert.equal(harness.timers.pendingCount(), 0)
    await sendPromise

    assert.equal(harness.engine.getState().working, false)
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().cancelledNotice, '已停止生成。')
  })

  it('keeps waiting on cancel status completed until SSE delivers turn, and aborts immediately if cancelTurn fails', async () => {
    const completedTurn = makeTurn({
      id: 55,
      text: '快完成的问题',
      reply: '刚好完成。',
    })
    const streamDeferred = createDeferred<Turn | null>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: [completedTurn],
              }),
            streamTurn: async () => streamDeferred.promise,
            cancelTurn: async (reqId) => ({
              cancelled: false,
              request_id: reqId,
              status: 'completed',
            }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const sendPromise = harness.engine.send('快完成的问题')
    await Promise.resolve()

    await harness.engine.stop()
    // Should NOT abort at 350ms because status is 'completed' (retains 2500ms grace timer).
    harness.timers.advanceBy(500)
    assert.equal(harness.engine.getState().cancelling, true)
    assert.equal(harness.timers.pendingCount(), 1)

    streamDeferred.resolve(completedTurn)
    await sendPromise
    assert.equal(harness.engine.getState().activeTurn, null)
    assert.equal(harness.engine.getState().cancelledNotice, '')
    assert.equal(harness.engine.getState().session?.turns[0].id, 55)
    assert.equal(harness.timers.pendingCount(), 0)

    // Now test cancelTurn rejecting -> immediate abort & finalize.
    let aborted = false
    const streamDeferred2 = createDeferred<Turn | null>()
    const harness2 = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
            streamTurn: async (_req, options) => {
              options?.signal?.addEventListener('abort', () => {
                aborted = true
                streamDeferred2.resolve(null)
              })
              return streamDeferred2.promise
            },
            cancelTurn: async () => {
              throw new ApiError('取消接口不可用', 500)
            },
          }),
      },
    })

    await harness2.engine.loadWorkspaceThreads('ws-1')
    const sendPromise2 = harness2.engine.send('取消失败')
    await Promise.resolve()

    await harness2.engine.stop()
    assert.equal(aborted, true)
    assert.equal(harness2.timers.pendingCount(), 0)
    await sendPromise2
    assert.equal(harness2.engine.getState().cancelledNotice, '已停止生成。')
  })
})

describe('session/engine.ts resetSession(), loadOlder(), rewind(), approvals, and race guards', () => {
  it('clears in-flight streams, cancel timers, and approvals across workspace switch, session switch, new session, active delete, and legacy restore', async () => {
    const pendingAction: PendingAction = {
      id: 'act-reset',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存房源',
      summary: '待审批',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }

    const abortCount = { value: 0 }
    const startActiveStreamWithTimerAndApprovalError = async (
      harness: ReturnType<typeof createTestHarness>,
    ) => {
      // Seed an approval error in state.
      await harness.engine.resolveApproval(pendingAction, 'approve')
      assert.ok(harness.engine.getState().approvals.errorById['act-reset'])

      const sendPromise = harness.engine.send('在途流')
      await Promise.resolve()
      await harness.engine.stop()
      assert.equal(harness.timers.pendingCount(), 1)
      return { sendPromise }
    }

    const makeHarness = () =>
      createTestHarness({
        api: {
          fetchWorkspaceSessions: async (wsId) =>
            wsId === 'ws-2'
              ? [makeSummary({ id: SESSION_B, workspace_id: wsId })]
              : [
                  makeSummary({ id: SESSION_A, workspace_id: wsId }),
                  makeSummary({ id: SESSION_B, workspace_id: wsId }),
                ],
          approvePendingAction: async () => {
            throw new ApiError('审批暂时不可用', 503)
          },
          createWorkspaceTransport: (wsId, sid) =>
            createFakeTransport('workspace', sid, wsId, {
              readSession: async () =>
                makeSession({
                  id: sid,
                  workspace_id: wsId,
                  pending_action: sid === SESSION_A ? pendingAction : null,
                }),
              streamTurn: async (_req, options) =>
                new Promise<Turn | null>((resolve) => {
                  options?.signal?.addEventListener('abort', () => {
                    abortCount.value += 1
                    resolve(null)
                  })
                }),
              cancelTurn: async (reqId) => ({
                cancelled: true,
                request_id: reqId,
                status: 'cancelling',
              }),
            }),
          createLegacyTransport: (creds) =>
            createFakeTransport('legacy', creds.id, null, {
              readSession: async () => makeSession({ id: creds.id }),
            }),
        },
      })

    // 1. Workspace switch
    {
      const h = makeHarness()
      await h.engine.loadWorkspaceThreads('ws-1')
      const { sendPromise } =
        await startActiveStreamWithTimerAndApprovalError(h)
      await h.engine.loadWorkspaceThreads('ws-2')
      await sendPromise
      assert.equal(h.timers.pendingCount(), 0)
      assert.deepEqual(h.engine.getState().approvals.errorById, {})
      assert.equal(h.engine.getState().activeTurn, null)
      assert.equal(h.engine.getState().workspaceId, 'ws-2')
    }

    // 2. Session switch
    {
      const h = makeHarness()
      await h.engine.loadWorkspaceThreads('ws-1')
      const { sendPromise } =
        await startActiveStreamWithTimerAndApprovalError(h)
      await h.engine.selectSession('ws-1', SESSION_B)
      await sendPromise
      assert.equal(h.timers.pendingCount(), 0)
      assert.deepEqual(h.engine.getState().approvals.errorById, {})
      assert.equal(h.engine.getState().activeSessionId, SESSION_B)
    }

    // 3. New blank session
    {
      const h = makeHarness()
      await h.engine.loadWorkspaceThreads('ws-1')
      const { sendPromise } =
        await startActiveStreamWithTimerAndApprovalError(h)
      h.engine.createNewSession('ws-1')
      await sendPromise
      assert.equal(h.timers.pendingCount(), 0)
      assert.deepEqual(h.engine.getState().approvals.errorById, {})
      assert.equal(h.engine.getState().activeSessionId, null)
      assert.equal(h.engine.getState().session, null)
    }

    // 4. Delete active session (previously leaked approvals)
    {
      const h = makeHarness()
      await h.engine.loadWorkspaceThreads('ws-1')
      const { sendPromise } =
        await startActiveStreamWithTimerAndApprovalError(h)
      await h.engine.deleteSession('ws-1', SESSION_A)
      await sendPromise
      assert.equal(h.timers.pendingCount(), 0)
      assert.deepEqual(h.engine.getState().approvals.errorById, {})
      assert.deepEqual(h.engine.getState().approvals.resolvedById, {})
      assert.equal(h.engine.getState().activeSessionId, SESSION_B)
    }

    // 5. Legacy credential restore (previously did not abort stream or clear timer/liveSteps)
    {
      const h = makeHarness()
      await h.engine.loadWorkspaceThreads('ws-1')
      const { sendPromise } =
        await startActiveStreamWithTimerAndApprovalError(h)
      const ok = await h.engine.restoreLegacySession(
        JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN }),
      )
      await sendPromise
      assert.equal(ok, true)
      assert.equal(h.timers.pendingCount(), 0)
      assert.equal(h.engine.getState().legacyMode, true)
      assert.equal(h.engine.getState().activeTurn, null)
      assert.equal(h.engine.getState().streamingReply, '')
      assert.deepEqual(h.engine.getState().liveSteps, [])
      assert.equal(h.engine.getState().cancelledNotice, '')
      assert.deepEqual(h.engine.getState().approvals.errorById, {})
    }

    assert.equal(abortCount.value, 5)
  })

  it('deduplicates overlapping turns on loadOlder and discards stale responses after switching session', async () => {
    const turn1 = makeTurn({ id: 1, text: '历史 1' })
    const turn2Old = makeTurn({ id: 2, text: '历史 2', reply: '旧版本' })
    const turn2New = makeTurn({ id: 2, text: '历史 2', reply: '新版本' })
    const turn3 = makeTurn({ id: 3, text: '最近 3' })
    const olderDeferred = createDeferred<AgentSession>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async (before?: number) => {
              if (sid === SESSION_A && before === 2) {
                return olderDeferred.promise
              }
              if (sid === SESSION_A) {
                return makeSession({
                  id: SESSION_A,
                  workspace_id: wsId,
                  turns: [turn2New, turn3],
                  before: 2,
                })
              }
              return makeSession({
                id: SESSION_B,
                workspace_id: wsId,
                turns: [makeTurn({ id: 99, text: 'B 回合' })],
                before: null,
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const loadPromise = harness.engine.loadOlder()
    olderDeferred.resolve(
      makeSession({
        id: SESSION_A,
        turns: [turn1, turn2Old],
        before: null,
      }),
    )
    const didLoad = await loadPromise
    assert.equal(didLoad, true)
    assert.deepEqual(
      harness.engine.getState().session?.turns.map((t) => ({
        id: t.id,
        reply: t.reply,
      })),
      [
        { id: 1, reply: turn1.reply },
        { id: 2, reply: '新版本' },
        { id: 3, reply: turn3.reply },
      ],
    )
    assert.equal(harness.engine.getState().session?.before, null)

    // Now test stale loadOlder discard when switching away before older page returns.
    const staleDeferred = createDeferred<AgentSession>()
    const harness2 = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async (before?: number) => {
              if (sid === SESSION_A && before === 2) {
                return staleDeferred.promise
              }
              if (sid === SESSION_A) {
                return makeSession({
                  id: SESSION_A,
                  workspace_id: wsId,
                  turns: [turn3],
                  before: 2,
                })
              }
              return makeSession({
                id: SESSION_B,
                workspace_id: wsId,
                turns: [makeTurn({ id: 99, text: 'B 独立会话' })],
                before: null,
              })
            },
          }),
      },
    })

    await harness2.engine.loadWorkspaceThreads('ws-1')
    const staleLoad = harness2.engine.loadOlder()
    await harness2.engine.selectSession('ws-1', SESSION_B)
    staleDeferred.resolve(
      makeSession({ id: SESSION_A, turns: [turn1], before: null }),
    )
    const loadedStale = await staleLoad
    assert.equal(loadedStale, false)
    assert.equal(harness2.engine.getState().activeSessionId, SESSION_B)
    assert.deepEqual(
      harness2.engine.getState().session?.turns.map((t) => t.id),
      [99],
    )
  })

  it('刷新后移除另一窗口回退的消息和补答，保留较早的分页历史', async () => {
    const earlier = makeTurn({ id: 1, text: '预算四千' })
    const anchor = makeTurn({ id: 2, text: '找房' })
    const answer = {
      id: 'a',
      task_id: 't',
      kind: 'answer' as const,
      text: '优先地铁',
      sequence: 1,
      status: 'processed' as const,
      after_turn_id: 2,
    }
    let latest = makeSession({
      before: 2,
      turns: [anchor, makeTurn({ id: 3, text: '旧要求' })],
      task_inputs: [answer],
    })
    const { engine } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (ws) => [
          makeSummary({ id: SESSION_A, workspace_id: ws }),
        ],
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            readSession: async (before) =>
              before ? makeSession({ turns: [earlier] }) : latest,
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.loadOlder()
    latest = makeSession({
      before: 2,
      turns: [anchor, makeTurn({ id: 4, text: '优先安静' })],
      task_inputs: [],
    })
    await engine.refreshSession()
    assert.deepEqual(
      engine.getState().session?.turns.map((t) => t.text),
      ['预算四千', '找房', '优先安静'],
    )
    assert.deepEqual(engine.getState().session?.task_inputs, [])
  })

  it('回退后迟到的会话列表不会恢复旧消息预览和待审批标记', async () => {
    const stale = createDeferred<SessionSummary[]>()
    const old = makeSummary({
      last_message_preview: '优先地铁',
      has_pending: true,
    })
    const kept = makeSummary({ last_message_preview: '预算四千' })
    let calls = 0
    const { engine } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () =>
          ++calls === 2 ? stale.promise : [calls === 1 ? old : kept],
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            rewind: async (turnId) => ({
              session: makeSession(),
              rewound_turn_id: turnId,
              removed_turns: 1,
              restored_text: '优先地铁',
              had_snapshot: true,
            }),
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const late = engine.refreshThreadList()
    await engine.rewind({ turn_id: 2 }, 'v1', 'draft')
    assert.deepEqual(engine.getState().sessions, [kept])
    stale.resolve([old])
    await late
    assert.deepEqual(engine.getState().sessions, [kept])
  })

  it('回退后重开不重放其他窗口留下的旧请求，其他会话不受影响', async () => {
    const sent: string[] = []
    const { engine, storage } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary()],
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            streamTurn: async (request) => {
              sent.push(request.text)
              return makeTurn()
            },
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    storage.persistActiveTurn(SESSION_A, {
      request_id: REQ_1,
      text: '过期请求',
      tool: null,
    })
    storage.persistActiveTurn(SESSION_B, {
      request_id: REQ_2,
      text: '别的会话',
      tool: null,
    })
    await engine.rewind({ turn_id: 1 }, 'v1', 'draft')
    await engine.loadWorkspaceThreads('ws-1')
    assert.deepEqual(sent, [])
    assert.equal(storage.readSavedTurn(SESSION_B)?.request_id, REQ_2)
  })

  it('回退确认进行中不能从原卡发起新的审批，核实中不重发也不清除原任务', async () => {
    const card: PendingAction = {
      id: 'card',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'manage_viewing',
      title: '预约',
      summary: '周六',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }
    const original = makeSession({ pending_action: card, turns: [makeTurn()] })
    const result =
      createDeferred<Awaited<ReturnType<SessionTransport['rewind']>>>()
    const writes: string[] = []
    const { engine, restoredDrafts } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary()],
        approvePendingAction: async () => {
          writes.push('approve')
          return card
        },
        createWorkspaceTransport: (ws, sid) => ({
          ...createFakeTransport('workspace', sid, ws, {
            readSession: async () => original,
            streamTurn: async () => {
              writes.push('resend')
              return null
            },
          }),
          rewind: () => result.promise,
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const pending = engine.rewind({ turn_id: 1 }, 'v1', 'resend', '周日')
    await engine.resolveApproval(card, 'approve')
    const preview = {
      version: 'v2',
      restored_text: '周六',
      messages: ['周六'],
      invalidated_cards: [],
      undo_options: [],
      applied_changes: [],
      verifying: true,
    }
    result.resolve({ preview })
    assert.deepEqual(await pending, { preview })
    assert.deepEqual(writes, [])
    assert.deepEqual(restoredDrafts, [])
    assert.deepEqual(engine.getState().session, original)
    assert.equal(engine.getState().rewinding, false)
  })

  for (const [label, target, original] of [
    ['起始请求', { turn_id: 1 }, '月租四千，租十二个月'],
    ['中途引导', { input_id: REQ_1 }, '优先地铁'],
    ['追问补答', { input_id: REQ_2 }, '下午两点以后'],
    ['修改要求', { turn_id: 3 }, '改到周日'],
  ] as const) {
    it(`回退${label}取回原文，取消预览不提交，确认后采用服务端历史和事实`, async () => {
      const earlier = makeTurn({ text: '月租四千，租十二个月' })
      const retained = makeSession({
        turns: 'turn_id' in target && target.turn_id === 1 ? [] : [earlier],
        facts: {
          city: '上海',
          max_monthly_rent_cny: 4000,
          lease_months: 12,
          appointment_id: 'kept',
        },
        task_inputs: [],
      })
      const before = makeSession({
        turns: [earlier, makeTurn({ id: 2 })],
        summary: '已删除的旧要求',
      })
      const late = createDeferred<AgentSession>()
      let reads = 0
      const confirmations: unknown[] = []
      const { engine, restoredDrafts } = createTestHarness({
        api: {
          fetchWorkspaceSessions: async () => [makeSummary()],
          createWorkspaceTransport: (ws, sid) => ({
            ...createFakeTransport('workspace', sid, ws, {
              readSession: async () => (++reads === 1 ? before : late.promise),
            }),
            previewRewind: async (point) => {
              assert.deepEqual(point, target)
              return {
                version: 'v1',
                restored_text: original,
                messages: [original],
                invalidated_cards: [],
                undo_options: [],
                applied_changes: ['预约已生效'],
                verifying: false,
              }
            },
            rewind: async (point, version) => {
              confirmations.push([point, version])
              return {
                session: retained,
                rewound_turn_id: 2,
                removed_turns: 1,
                restored_text: original,
                had_snapshot: true,
              }
            },
          }),
        },
      })
      await engine.loadWorkspaceThreads('ws-1')
      assert.equal(
        (await engine.previewRewind(target))?.restored_text,
        original,
      )
      assert.deepEqual(engine.getState().session, before)
      assert.deepEqual(confirmations, [])
      const refresh = engine.refreshSession()
      const preview = await engine.previewRewind(target)
      assert.ok(preview)
      await engine.rewind(target, preview.version, 'draft')
      late.resolve(before)
      await refresh
      assert.deepEqual(confirmations, [[target, 'v1']])
      assert.deepEqual(restoredDrafts, [original])
      assert.deepEqual(engine.getState().session, retained)
    })
  }

  it('回退重发后，旧流迟到的文字和结束事件不能覆盖新回复或干扰新请求的中止', async () => {
    const first = createDeferred<Turn>()
    const second = createDeferred<Turn | null>()
    const started = createDeferred<void>()
    const streams: StreamTurnOptions[] = []
    const sent: string[] = []
    const { engine, timers } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary()],
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            streamTurn: async (req, opts) => {
              streams.push(opts!)
              sent.push(req.text)
              if (sent.length === 1) return first.promise
              started.resolve()
              return second.promise
            },
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const running = engine.send('地铁')
    const resend = engine.rewind({ request_id: REQ_1 }, 'v1', 'resend', '安静')
    await started.promise
    assert.deepEqual(sent, ['地铁', '安静'])
    assert.equal(streams[0].signal?.aborted, true)
    streams[1].onDelta?.('新回复')
    streams[0].onDelta?.('旧回复')
    assert.equal(engine.getState().streamingReply, '新回复')
    await engine.stop()
    first.resolve(makeTurn())
    await running
    timers.advanceBy(10000)
    assert.equal(streams[1].signal?.aborted, true)
    assert.equal(engine.getState().activeTurn, null)
    second.resolve(null)
    await resend
    assert.deepEqual(engine.getState().session?.turns, [])
  })

  it('回退后的新引导不等待旧引导回执，迟到的错误也不覆盖草稿', async () => {
    const late = createDeferred<never>()
    const sent: string[] = []
    const stream = createDeferred<Turn | null>()
    const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
      readSession: async () => makeSession({ task: runningTask }),
      streamTurn: async (_, opts) => {
        await opts?.onProgress?.({ stage: 'task_started', task_id: 'new' })
        return stream.promise
      },
    })
    transport.steerTask = async (task_id, { text, request_id }) => {
      sent.push(text)
      if (task_id === runningTask.id) return late.promise
      return {
        task_status: 'running',
        input: {
          task_id,
          id: request_id,
          text,
          sequence: 1,
          status: 'pending',
          kind: 'steer',
          after_turn_id: null,
        },
      }
    }
    const { engine, restoredDrafts } = await openTaskSession(transport)
    const old = engine.steerTask('地铁')
    await Promise.resolve()
    await engine.rewind({ turn_id: 1 }, 'v1', 'draft', '新请求')
    const running = engine.send('新请求')
    const next = engine.steerTask('安静')
    await new Promise((resolve) => setImmediate(resolve))
    assert.deepEqual(sent, ['地铁', '安静'])
    late.reject(new Error('旧请求失败'))
    await old
    await next
    assert.deepEqual(restoredDrafts, ['新请求'])
    assert.equal(engine.getState().error, '')
    stream.resolve(null)
    await running
  })

  it('运行中预览回退保留原请求，影响变化后重新确认才清理流和恢复草稿', async () => {
    const stream = createDeferred<Turn>()
    const preview = {
      version: 'v1',
      restored_text: '找房',
      messages: ['找房'],
      invalidated_cards: [],
      undo_options: [],
      applied_changes: [],
      verifying: false,
    }
    const changed = { ...preview, version: 'v2', applied_changes: ['已预约'] }
    const target = { request_id: REQ_1 }
    const { engine, storage, restoredDrafts } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (ws) => [
          makeSummary({ id: SESSION_A, workspace_id: ws }),
        ],
        createWorkspaceTransport: (ws, sid) => ({
          ...createFakeTransport('workspace', sid, ws, {
            streamTurn: () => stream.promise,
          }),
          previewRewind: async (point) => {
            assert.deepEqual(point, target)
            return preview
          },
          rewind: async (point, version) => {
            assert.deepEqual(point, target)
            if (version === 'v1') return { preview: changed }
            assert.equal(version, 'v2')
            return {
              session: makeSession({ id: sid, turns: [] }),
              rewound_turn_id: 0,
              removed_turns: 0,
              restored_text: '找房',
              had_snapshot: false,
            }
          },
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const running = engine.send('找房')
    assert.deepEqual(await engine.previewRewind(target), preview)
    assert.equal(engine.getState().activeTurn?.request_id, REQ_1)
    assert.deepEqual(await engine.rewind(target, 'v1', 'draft'), {
      preview: changed,
    })
    assert.deepEqual(restoredDrafts, [])
    assert.equal(engine.getState().working, true)
    await engine.rewind(target, 'v2', 'draft')
    assert.deepEqual(restoredDrafts, ['找房'])
    assert.equal(storage.readSavedTurn(SESSION_A), null)
    assert.equal(engine.getState().activeTurn, null)
    assert.equal(engine.getState().working, false)
    stream.resolve(makeTurn({ text: '找房' }))
    await running
    assert.deepEqual(engine.getState().session?.turns, [])
  })

  it('重复确认选择性撤销时保留编辑，不重发', async () => {
    const edits: string[] = []
    const submitted: (string[] | undefined)[] = []
    const { engine, restoredDrafts } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (ws) => [
          makeSummary({ id: SESSION_A, workspace_id: ws }),
        ],
        createWorkspaceTransport: (ws, sid) => ({
          ...createFakeTransport('workspace', sid, ws, {
            streamTurn: async (req) => {
              edits.push(req.text)
              return makeTurn()
            },
          }),
          rewind: async (_, __, ids) => {
            submitted.push(ids)
            if (submitted.length === 1) throw new Error('响应中断')
            return {
              session: makeSession({ id: sid, turns: [] }),
              rewound_turn_id: 1,
              removed_turns: 1,
              restored_text: '',
              replayed: true,
              had_snapshot: false,
            }
          },
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.rewind({ turn_id: 1 }, 'v1', 'resend', ' 安静 ', ['budget'])
    assert.deepEqual(edits, [])
    assert.deepEqual(restoredDrafts, [])
    assert.ok(engine.getState().rewindError)
    assert.deepEqual(submitted, [['budget']])
    await engine.rewind({ turn_id: 1 }, 'v1', 'resend', ' 安静 ', ['budget'])
    assert.deepEqual(edits, [])
    assert.deepEqual(restoredDrafts, [' 安静 '])
    assert.deepEqual(submitted, [['budget'], ['budget']])
  })

  it('supports rewind draft, rewind resend (clearing rewinding before send), and discards stale rewind after workspace switch', async () => {
    const turn1 = makeTurn({ id: 1, text: '第一轮' })
    const turn2 = makeTurn({ id: 2, text: '第二轮' })
    const resentTurn = makeTurn({
      id: 3,
      text: '修改后的第二轮',
      reply: '新答复',
    })
    let rewindObservedRewindingDuringSend: boolean | null = null
    let sentText: string | null = null

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (wsId) => [
          makeSummary({ id: SESSION_A, workspace_id: wsId }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: sentText ? [turn1, resentTurn] : [turn1, turn2],
              }),
            rewind: async (turnId) => ({
              session: makeSession({
                id: sid,
                workspace_id: wsId,
                turns: [turn1],
              }),
              rewound_turn_id: turnId,
              removed_turns: 1,
              restored_text: '服务端还原文本',
              had_snapshot: true,
            }),
            streamTurn: async (req) => {
              rewindObservedRewindingDuringSend =
                harness.engine.getState().rewinding
              sentText = req.text
              return resentTurn
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    // Draft mode restores untrimmed nextText to composer.
    const draftRes = await harness.engine.rewind(
      { turn_id: 2 },
      'v1',
      'draft',
      '  保留尾空格  ',
    )
    assert.ok(draftRes && 'rewound_turn_id' in draftRes)
    assert.equal(draftRes.rewound_turn_id, 2)
    assert.deepEqual(harness.restoredDrafts, ['  保留尾空格  '])
    assert.equal(harness.engine.getState().rewinding, false)
    assert.equal(harness.engine.getState().session?.turns.length, 1)

    // Resend mode clears rewinding before send() and trims text.
    const resendRes = await harness.engine.rewind(
      { turn_id: 2 },
      'v1',
      'resend',
      '  修改后的第二轮  ',
    )
    assert.ok(resendRes && 'rewound_turn_id' in resendRes)
    assert.equal(resendRes.rewound_turn_id, 2)
    assert.equal(rewindObservedRewindingDuringSend, false)
    assert.equal(sentText, '修改后的第二轮')
    assert.equal(harness.engine.getState().session?.turns.at(-1)?.id, 3)

    // Stale rewind response after workspace switch is discarded.
    const slowRewind = createDeferred<RewindResult>()
    let sentAfterSwitch = false
    const harness2 = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (wsId) => [
          makeSummary({
            id: wsId === 'ws-1' ? SESSION_A : SESSION_B,
            workspace_id: wsId,
          }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: [makeTurn({ id: wsId === 'ws-1' ? 1 : 200 })],
              }),
            rewind: async () => slowRewind.promise,
            streamTurn: async () => {
              sentAfterSwitch = true
              return resentTurn
            },
          }),
      },
    })

    await harness2.engine.loadWorkspaceThreads('ws-1')
    const rewindPromise = harness2.engine.rewind(
      { turn_id: 1 },
      'v1',
      'resend',
      '重发',
    )
    await harness2.engine.loadWorkspaceThreads('ws-2')
    slowRewind.resolve({
      session: makeSession({ id: SESSION_A, workspace_id: 'ws-1', turns: [] }),
      rewound_turn_id: 1,
      removed_turns: 1,
      restored_text: '重发',
      had_snapshot: true,
    })
    const staleResult = await rewindPromise
    assert.equal(staleResult, null)
    assert.equal(sentAfterSwitch, false)
    assert.equal(harness2.engine.getState().workspaceId, 'ws-2')
    assert.equal(harness2.engine.getState().activeSessionId, SESSION_B)
    assert.equal(harness2.engine.getState().session?.turns[0].id, 200)
  })

  it('resolves approvals via single source of truth without mutating frozen turn.trace and dispatches side effects', async () => {
    const pendingAction: PendingAction = {
      id: 'act-99',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存候选房源',
      summary: '加入工作区候选',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }
    const approvedAction: PendingAction = {
      ...pendingAction,
      status: 'approved',
      resolved_at: '2026-12-07T08:01:00Z',
    }
    const turnWithApproval = makeTurn({
      id: 7,
      trace: {
        tool: 'save_external_candidate',
        status: 'pending_approval',
        arguments: {},
        result: { pending_action: pendingAction },
      },
    })
    Object.freeze(turnWithApproval.trace.result)
    Object.freeze(turnWithApproval.trace)

    let approveCalls = 0
    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction: async () => {
          approveCalls += 1
          return approvedAction
        },
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: pendingAction,
                turns: [turnWithApproval],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const [r1, r2] = await Promise.all([
      harness.engine.resolveApproval(pendingAction, 'approve'),
      harness.engine.resolveApproval(pendingAction, 'approve'),
    ])

    assert.equal(approveCalls, 1)
    assert.equal(r1?.status, 'approved')
    assert.equal(r2, null)
    const state = harness.engine.getState()
    assert.equal(state.approvals.resolvedById['act-99']?.status, 'approved')
    assert.equal(state.session?.pending_action, null)
    assert.equal(
      (state.session?.turns[0].trace.result.pending_action as PendingAction)
        .status,
      'pending',
    )
    assert.deepEqual(harness.sideEffects, [
      {
        refreshListings: true,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    ])
    assert.equal(harness.getSessionsChangedCount(), 1)
  })

  it('discards stale approval completion after session switch and surfaces rewind missing-session errors', async () => {
    const pendingAction: PendingAction = {
      id: 'act-stale',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存候选',
      summary: '待审批',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }
    const approvalDeferred = createDeferred<PendingAction>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        approvePendingAction: async () => approvalDeferred.promise,
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: sid === SESSION_A ? pendingAction : null,
              }),
          }),
      },
    })

    const snapshots: AgentSessionState[] = []
    const unsubscribe = harness.engine.subscribe((snap) => snapshots.push(snap))
    await harness.engine.loadWorkspaceThreads('ws-1')
    const approvalPromise = harness.engine.resolveApproval(
      pendingAction,
      'approve',
    )
    assert.deepEqual(harness.engine.getState().approvals.busyById, {
      'act-stale': 'approve',
    })

    // Switch session before approval completes.
    await harness.engine.selectSession('ws-1', SESSION_B)
    approvalDeferred.resolve({ ...pendingAction, status: 'approved' })
    const staleApproval = await approvalPromise
    assert.equal(staleApproval, null)
    assert.deepEqual(harness.engine.getState().approvals.resolvedById, {})
    assert.deepEqual(harness.sideEffects, [])

    // Create blank unsaved session -> rewind reports missing saved session error.
    harness.engine.createNewSession('ws-1')
    const missingRewind = await harness.engine.rewind(
      { turn_id: 1 },
      'v1',
      'draft',
      '草稿',
    )
    assert.equal(missingRewind, null)
    assert.equal(
      harness.engine.getState().rewindError,
      '当前对话尚未保存，无法回退消息。',
    )

    const countBeforeUnsub = snapshots.length
    unsubscribe()
    harness.engine.resetSession()
    assert.equal(snapshots.length, countBeforeUnsub)
  })

  it('prevents cross-talk during rapid workspace switches', async () => {
    const ws1List = createDeferred<SessionSummary[]>()
    const ws2List = createDeferred<SessionSummary[]>()

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (wsId) =>
          wsId === 'ws-1' ? ws1List.promise : ws2List.promise,
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                title: `会话-${wsId}`,
              }),
          }),
      },
    })

    const load1 = harness.engine.loadWorkspaceThreads('ws-1')
    const load2 = harness.engine.loadWorkspaceThreads('ws-2')

    ws2List.resolve([makeSummary({ id: SESSION_B, workspace_id: 'ws-2' })])
    await load2

    // ws-1 finishes late and must be completely ignored.
    ws1List.resolve([makeSummary({ id: SESSION_A, workspace_id: 'ws-1' })])
    await load1

    const state = harness.engine.getState()
    assert.equal(state.workspaceId, 'ws-2')
    assert.equal(state.activeSessionId, SESSION_B)
    assert.equal(state.session?.title, '会话-ws-2')
    assert.equal(state.sessions.length, 1)
    assert.equal(state.sessions[0].id, SESSION_B)
    assert.equal(state.sessionsLoading, false)

    harness.engine.dispose()
    assert.equal(harness.engine.getState().session, null)
    assert.deepEqual(harness.engine.getState().sessions, [])
  })

  it('supports UI banner state helpers without splitting error/notice sources of truth', async () => {
    const harness = createTestHarness({
      initialWorkspaceId: 'ws-1',
    })

    // 1. UI-originated errors (e.g. image upload validation) and dismiss
    harness.engine.setError('仅支持 JPG、PNG、WebP 格式的房源截图。')
    assert.equal(
      harness.engine.getState().error,
      '仅支持 JPG、PNG、WebP 格式的房源截图。',
    )
    harness.engine.clearError()
    assert.equal(harness.engine.getState().error, '')

    // 2. Dialog error cleared when reopening session sync dialog
    await harness.engine.restoreLegacySession('invalid-json')
    assert.ok(harness.engine.getState().dialogError.length > 0)
    harness.engine.clearDialogError()
    assert.equal(harness.engine.getState().dialogError, '')

    // 3. Rewind error cleared when cancelling or restarting inline turn edit
    harness.engine.createNewSession('ws-1')
    await harness.engine.rewind({ turn_id: 1 }, 'v1', 'draft', '草稿')
    assert.equal(
      harness.engine.getState().rewindError,
      '当前对话尚未保存，无法回退消息。',
    )
    harness.engine.clearRewindError()
    assert.equal(harness.engine.getState().rewindError, '')

    // 4. Cancelled notice cleared when user dismisses the notice bar
    const streamDeferred = createDeferred<Turn | null>()
    const cancelHarness = createTestHarness({
      initialWorkspaceId: 'ws-1',
      api: {
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () => makeSession({ id: sid }),
            streamTurn: async (_req, opts) => {
              opts?.signal?.addEventListener('abort', () => {
                streamDeferred.resolve(null)
              })
              return streamDeferred.promise
            },
            cancelTurn: async (reqId) => ({
              cancelled: true,
              request_id: reqId,
              status: 'not_running',
            }),
          }),
      },
    })
    const sendPromise = cancelHarness.engine.send('帮我找房')
    await Promise.resolve()
    await Promise.resolve()
    await Promise.resolve()
    await cancelHarness.engine.stop()
    cancelHarness.timers.advanceBy(350)
    await sendPromise
    assert.equal(
      cancelHarness.engine.getState().cancelledNotice,
      '已停止生成。',
    )
    cancelHarness.engine.clearCancelledNotice()
    assert.equal(cancelHarness.engine.getState().cancelledNotice, '')
  })

  it('discards stale restoreLegacySession success and dialogError after workspace switch or session reset', async () => {
    const legacySuccessDeferred = createDeferred<AgentSession>()
    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async (wsId) => [
          makeSummary({
            id: wsId === 'ws-2' ? SESSION_B : SESSION_A,
            workspace_id: wsId,
          }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                title: `工作区-${wsId}`,
              }),
          }),
        createLegacyTransport: (creds) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: () => legacySuccessDeferred.promise,
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const rawCreds = JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN })
    const restorePromise = harness.engine.restoreLegacySession(rawCreds)

    // User switches workspace while legacy readSession() is still pending.
    await harness.engine.loadWorkspaceThreads('ws-2')
    legacySuccessDeferred.resolve(
      makeSession({ id: LEGACY_ID, title: '迟到的旧凭据会话' }),
    )
    const restored = await restorePromise

    assert.equal(restored, false)
    assert.equal(harness.engine.getState().legacyMode, false)
    assert.equal(harness.engine.getState().workspaceId, 'ws-2')
    assert.equal(harness.engine.getState().activeSessionId, SESSION_B)
    assert.equal(harness.engine.getState().session?.id, SESSION_B)
    assert.equal(harness.engine.getState().dialogError, '')
    assert.equal(harness.resets.includes('legacy_restore'), false)

    // Now test stale legacy rejection after createNewSession does not write stale dialogError.
    const legacyRejectDeferred = createDeferred<AgentSession>()
    const harness2 = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({ id: sid, workspace_id: wsId }),
          }),
        createLegacyTransport: (creds) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: () => legacyRejectDeferred.promise,
          }),
      },
    })

    await harness2.engine.loadWorkspaceThreads('ws-1')
    const failingRestore = harness2.engine.restoreLegacySession(rawCreds)
    harness2.engine.createNewSession('ws-1')
    legacyRejectDeferred.reject(new ApiError('旧凭据已失效', 401))
    const failedResult = await failingRestore

    assert.equal(failedResult, false)
    assert.equal(harness2.engine.getState().dialogError, '')
    assert.equal(harness2.engine.getState().working, false)
    assert.equal(harness2.engine.getState().legacyMode, false)
  })

  it('preserves prior resolved approvals when workspace selectSession fails', async () => {
    const pendingAction: PendingAction = {
      id: 'act-preserve',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存候选房源',
      summary: '加入工作区候选',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }
    const approvedAction: PendingAction = {
      ...pendingAction,
      status: 'approved',
      resolved_at: '2026-12-07T08:01:00Z',
    }
    const turnWithPending = makeTurn({
      id: 12,
      trace: {
        tool: 'save_external_candidate',
        status: 'pending_approval',
        arguments: {},
        result: { pending_action: pendingAction },
      },
    })
    Object.freeze(turnWithPending.trace.result)

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        approvePendingAction: async () => approvedAction,
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () => {
              if (sid === SESSION_B) {
                throw new ApiError('目标对话读取失败', 500)
              }
              return makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: pendingAction,
                turns: [turnWithPending],
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.resolveApproval(pendingAction, 'approve')
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-preserve']?.status,
      'approved',
    )

    await harness.engine.selectSession('ws-1', SESSION_B)

    const state = harness.engine.getState()
    assert.equal(state.error, '目标对话读取失败')
    assert.equal(state.sessionLoading, false)
    assert.equal(state.activeSessionId, SESSION_A)
    assert.equal(state.session?.id, SESSION_A)
    assert.equal(
      state.approvals.resolvedById['act-preserve']?.status,
      'approved',
    )
  })

  it('preserves legacyMode and credentials when selectSession fails from legacy mode', async () => {
    const legacyFollowUp = makeTurn({
      id: 31,
      text: '继续旧会话',
      reply: '旧会话仍可用。',
    })
    let legacyStreamed = false

    const harness = createTestHarness({
      api: {
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () => {
              throw new ApiError('工作区对话暂不可用', 503)
            },
          }),
        createLegacyTransport: (creds) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: async () =>
              makeSession({
                id: creds.id,
                title: '旧凭据会话',
                turns: legacyStreamed ? [legacyFollowUp] : [],
              }),
            streamTurn: async () => {
              legacyStreamed = true
              return legacyFollowUp
            },
          }),
      },
    })

    const ok = await harness.engine.restoreLegacySession(
      JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN }),
    )
    assert.equal(ok, true)

    await harness.engine.selectSession('ws-1', SESSION_B)

    const afterFail = harness.engine.getState()
    assert.equal(afterFail.error, '工作区对话暂不可用')
    assert.equal(afterFail.sessionLoading, false)
    assert.equal(afterFail.legacyMode, true)
    assert.deepEqual(afterFail.credentials, {
      id: LEGACY_ID,
      token: VALID_TOKEN,
    })
    assert.equal(afterFail.session?.id, LEGACY_ID)
    assert.equal(afterFail.activeSessionId, null)

    // Prior legacy session remains coherent and usable for follow-up sends.
    await harness.engine.send('继续旧会话')
    assert.equal(legacyStreamed, true)
    assert.equal(harness.engine.getState().session?.turns[0]?.id, 31)
  })

  it('discards in-flight resolveApproval completion and errors across rewind()', async () => {
    const pendingAction: PendingAction = {
      id: 'act-rewind',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存候选房源',
      summary: '待审批',
      preview: {},
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
    }
    let currentAction = pendingAction
    const approveDeferred = createDeferred<PendingAction>()
    const rejectDeferred = createDeferred<PendingAction>()
    const turn1 = makeTurn({ id: 1, text: '第一轮' })
    const turn2 = makeTurn({ id: 2, text: '第二轮' })

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction: () => approveDeferred.promise,
        rejectPendingAction: () => rejectDeferred.promise,
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: currentAction,
                turns: [turn1, turn2],
              }),
            rewind: async (turnId) => ({
              session: makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: null,
                turns: [turn1],
              }),
              rewound_turn_id: turnId,
              removed_turns: 1,
              restored_text: '第二轮',
              had_snapshot: true,
            }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const approvalPromise = harness.engine.resolveApproval(
      pendingAction,
      'approve',
    )
    assert.deepEqual(harness.engine.getState().approvals.busyById, {
      'act-rewind': 'approve',
    })

    const rewound = await harness.engine.rewind(
      { turn_id: 2 },
      'v1',
      'draft',
      '修改草稿',
    )
    assert.ok(rewound && 'rewound_turn_id' in rewound)
    assert.equal(rewound.rewound_turn_id, 2)
    assert.deepEqual(harness.engine.getState().approvals.busyById, {})

    approveDeferred.resolve({
      ...pendingAction,
      status: 'approved',
      resolved_at: '2026-12-07T08:05:00Z',
    })
    const staleResolved = await approvalPromise

    assert.equal(staleResolved, null)
    assert.deepEqual(harness.engine.getState().approvals.resolvedById, {})
    assert.deepEqual(harness.engine.getState().approvals.busyById, {})
    assert.deepEqual(harness.engine.getState().approvals.errorById, {})
    assert.deepEqual(harness.sideEffects, [])

    // Also verify a stale approval rejection across rewind does not populate errorById.
    const secondAction: PendingAction = {
      ...pendingAction,
      id: 'act-rewind-err',
    }
    currentAction = secondAction
    await harness.engine.refreshSession()
    const rejectPromise = harness.engine.resolveApproval(secondAction, 'reject')
    assert.equal(
      harness.engine.getState().approvals.busyById[secondAction.id],
      'reject',
    )
    const rewound2 = await harness.engine.rewind(
      { turn_id: 1 },
      'v1',
      'draft',
      '再撤回',
    )
    assert.ok(rewound2 && 'rewound_turn_id' in rewound2)
    assert.equal(rewound2.rewound_turn_id, 1)
    rejectDeferred.reject(new ApiError('审批超时', 504))
    const staleRejected = await rejectPromise

    assert.equal(staleRejected, null)
    assert.deepEqual(harness.engine.getState().approvals.errorById, {})
  })
})

describe('session/engine.ts resolved_actions hydration across session lifecycle', () => {
  function makeApproval(overrides: Partial<PendingAction> = {}): PendingAction {
    return {
      id: 'act-1',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存候选房源',
      summary: '将房源加入本工作区候选列表',
      preview: { title: '静安寺精装一居', monthly_rent_cny: 4300 },
      status: 'pending',
      created_at: '2026-12-07T08:00:00Z',
      ...overrides,
    }
  }

  const saveOptions = ['A', 'B', 'C'].map((id) => ({
    id,
    title: id + '公寓',
    monthly_rent_cny: 3000,
    selected: true,
  }))

  it('posts only the approved save selection in proposal order', async (t) => {
    const pending = makeApproval({ save_options: saveOptions })
    const requests: RequestInit[] = []
    t.mock.method(
      globalThis,
      'fetch',
      async (_url: string, init: RequestInit) => {
        requests.push(init)
        return Response.json({
          ...pending,
          status: 'approved',
          save_options: saveOptions.map((option) => ({
            ...option,
            selected: option.id !== 'B',
          })),
        })
      },
    )
    const { engine } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction,
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            readSession: async () =>
              makeSession({ id: sid, pending_action: pending }),
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.resolveApproval(pending, 'approve', ['C', 'A'])
    assert.equal(requests.length, 1)
    assert.equal(requests[0].method, 'POST')
    assert.deepEqual(JSON.parse(String(requests[0].body)), {
      selected_ids: ['A', 'C'],
    })
    engine.dispose()
  })

  it('blocks an empty save selection but still permits rejection for one listing', async () => {
    const pending = makeApproval({ save_options: saveOptions.slice(0, 1) })
    const calls: string[] = []
    const { engine } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction: async () => {
          calls.push('approve')
          return { ...pending, status: 'approved' }
        },
        rejectPendingAction: async () => {
          calls.push('reject')
          return { ...pending, status: 'rejected' }
        },
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            readSession: async () =>
              makeSession({ id: sid, pending_action: pending }),
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.resolveApproval(pending, 'approve', [])
    await engine.resolveApproval(pending, 'approve')
    await engine.resolveApproval(pending, 'reject')
    assert.deepEqual(calls, ['reject'])
    engine.dispose()
  })

  it('reloads the accepted save selection and explains a conflicting decision', async () => {
    const pending = makeApproval({ save_options: saveOptions })
    const accepted = makeApproval({
      status: 'approved',
      save_options: saveOptions.map((option) => ({
        ...option,
        selected: option.id === 'B',
      })),
    })
    let conflict = false
    const { engine } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction: async () => {
          conflict = true
          throw new ApiError(
            'Conflict',
            409,
            undefined,
            'action_selection_conflict',
          )
        },
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            readSession: async () =>
              makeSession({
                id: sid,
                pending_action: conflict ? null : pending,
                resolved_actions: conflict ? [accepted] : [],
              }),
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.resolveApproval(pending, 'approve', ['A', 'C'])
    const { approvals, session } = engine.getState()
    assert.equal(session?.pending_action, null)
    assert.deepEqual(
      approvals.resolvedById[pending.id].save_options,
      accepted.save_options,
    )
    assert.match(approvals.errorById[pending.id], /已处理.*范围/)
    engine.dispose()
  })

  it('retains a single save selection when replaying an approval from a turn', () => {
    const pending = makeApproval({ save_options: saveOptions.slice(0, 1) })
    const turn = makeTurn({
      trace: {
        tool: pending.tool,
        status: 'pending_approval',
        arguments: {},
        result: { pending_action: pending },
      },
    })
    assert.deepEqual(
      extractPendingAction(turn)?.save_options,
      pending.save_options,
    )
  })

  it('hydrates approved and rejected resolved_actions on reload/selectSession without mutating frozen turn.trace.result', async () => {
    const turn1Pending = makeApproval({ id: 'act-approved', status: 'pending' })
    const turn2Pending = makeApproval({ id: 'act-rejected', status: 'pending' })
    const approvedRecord = makeApproval({
      id: 'act-approved',
      status: 'approved',
      resolved_at: '2026-12-07T08:05:00Z',
    })
    const rejectedRecord = makeApproval({
      id: 'act-rejected',
      status: 'rejected',
      resolved_at: '2026-12-07T08:06:00Z',
    })

    const turn1 = makeTurn({
      id: 1,
      trace: {
        tool: 'save_external_candidate',
        status: 'pending_approval',
        arguments: {},
        result: { pending_action: turn1Pending },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      trace: {
        tool: 'record_workspace_memory',
        status: 'pending_approval',
        arguments: {},
        result: { pending_action: turn2Pending },
      },
    })
    Object.freeze(turn1.trace.result)
    Object.freeze(turn1.trace)
    Object.freeze(turn2.trace.result)
    Object.freeze(turn2.trace)

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                pending_action: null,
                resolved_actions: [approvedRecord, rejectedRecord],
                turns: [turn1, turn2],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    const state = harness.engine.getState()
    assert.equal(
      state.approvals.resolvedById['act-approved']?.status,
      'approved',
    )
    assert.equal(
      state.approvals.resolvedById['act-rejected']?.status,
      'rejected',
    )

    // Cards resolve historical pending traces to their hydrated terminal statuses.
    assert.equal(
      resolveEffectivePendingAction(
        turn1Pending,
        state.session?.pending_action,
        state.approvals.resolvedById,
      )?.status,
      'approved',
    )
    assert.equal(
      resolveEffectivePendingAction(
        turn2Pending,
        state.session?.pending_action,
        state.approvals.resolvedById,
      )?.status,
      'rejected',
    )

    // Frozen turn.trace.result remains strictly immutable ('pending').
    assert.equal(
      (state.session?.turns[0].trace.result.pending_action as PendingAction)
        .status,
      'pending',
    )
    assert.equal(
      (state.session?.turns[1].trace.result.pending_action as PendingAction)
        .status,
      'pending',
    )
  })

  it('switches Session 1 -> Session 2 -> Session 1 cleanly restoring Session 1 resolved_actions without cross-session bleed', async () => {
    const s1Resolved = makeApproval({
      id: 'act-s1',
      session_id: SESSION_A,
      status: 'approved',
      resolved_at: '2026-12-07T08:05:00Z',
    })
    const s2Resolved = makeApproval({
      id: 'act-s2',
      session_id: SESSION_B,
      status: 'rejected',
      resolved_at: '2026-12-07T08:10:00Z',
    })

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                resolved_actions:
                  sid === SESSION_A ? [s1Resolved] : [s2Resolved],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.deepEqual(
      Object.keys(harness.engine.getState().approvals.resolvedById),
      ['act-s1'],
    )
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-s1']?.status,
      'approved',
    )

    // Switch to Session 2 -> Session 1 entries are cleared and only Session 2 entries appear.
    await harness.engine.selectSession('ws-1', SESSION_B)
    assert.deepEqual(
      Object.keys(harness.engine.getState().approvals.resolvedById),
      ['act-s2'],
    )
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-s1'],
      undefined,
    )
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-s2']?.status,
      'rejected',
    )

    // Switch back to Session 1 -> Session 1 resolved_actions restored cleanly without Session 2 bleed.
    await harness.engine.selectSession('ws-1', SESSION_A)
    assert.deepEqual(
      Object.keys(harness.engine.getState().approvals.resolvedById),
      ['act-s1'],
    )
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-s2'],
      undefined,
    )
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-s1']?.status,
      'approved',
    )
  })

  it('retains approved snapshot fallback disclosures across Session 1 -> Session 2 -> Session 1 switching', async () => {
    const fallbackListingId = 'dddddddddddddddddddddddddddddddd'
    const turnPending = makeApproval({
      id: 'act-snap-1',
      session_id: SESSION_A,
      status: 'pending',
    })
    const s1Resolved = makeApproval({
      id: 'act-snap-1',
      session_id: SESSION_A,
      status: 'approved',
      resolved_at: '2026-12-09T08:05:00Z',
      result: {
        listing_id: fallbackListingId,
        listing_ids: [fallbackListingId],
        saved_count: 1,
        snapshot_fallback_ids: [fallbackListingId],
        listings: [
          {
            id: fallbackListingId,
            title: '长宁中山公园精装一居',
            snapshot_date: '2026-12-05',
            source_note:
              '按 2026-12-05 查询快照保存，实时核验未命中，在租状态待核实',
            external_source: {
              provider: 'beike',
              reference: 'ref-snap-1',
              queried_at: '2026-12-05T10:00:00Z',
              snapshot_fallback: true,
            },
          },
        ],
      },
    })

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns:
                  sid === SESSION_A
                    ? [
                        makeTurn({
                          id: 1,
                          text: '保存这套平台房源',
                          reply: '请批准保存。',
                          trace: {
                            tool: 'save_external_candidate',
                            status: 'needs_input',
                            arguments: {},
                            result: { pending_action: turnPending },
                          },
                        }),
                      ]
                    : [],
                resolved_actions: sid === SESSION_A ? [s1Resolved] : [],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.selectSession('ws-1', SESSION_B)
    assert.deepEqual(harness.engine.getState().approvals.resolvedById, {})

    await harness.engine.selectSession('ws-1', SESSION_A)
    const state = harness.engine.getState()
    const effective = resolveEffectivePendingAction(
      turnPending,
      state.session?.pending_action,
      state.approvals.resolvedById,
    )
    const disclosures = extractApprovedSnapshotFallbacks(effective)

    assert.deepEqual(disclosures, [
      {
        title: '长宁中山公园精装一居',
        snapshotDate: '2026-12-05',
        message:
          '按 2026-12-05 查询快照保存，实时核验未命中，联系前请先核实在租状态。',
      },
    ])
  })

  it('hydrates and preserves resolved_actions across restoreLegacySession, loadOlder, rewind, and followTurn', async () => {
    const legacyApproved = makeApproval({
      id: 'act-legacy-1',
      session_id: LEGACY_ID,
      status: 'approved',
      resolved_at: '2026-12-07T08:01:00Z',
    })
    const olderRejected = makeApproval({
      id: 'act-legacy-0',
      session_id: LEGACY_ID,
      status: 'rejected',
      resolved_at: '2026-12-07T07:50:00Z',
    })
    const followTurnExpired = makeApproval({
      id: 'act-legacy-exp',
      session_id: LEGACY_ID,
      status: 'expired',
      resolved_at: '2026-12-07T08:20:00Z',
    })
    const activePending = makeApproval({
      id: 'act-legacy-busy',
      session_id: LEGACY_ID,
      status: 'pending',
    })
    const busyDeferred = createDeferred<PendingAction>()

    const turn1 = makeTurn({ id: 1, text: '第一轮' })
    const turn2 = makeTurn({ id: 2, text: '第二轮' })
    const turn3 = makeTurn({ id: 3, text: '第三轮' })
    let streamed = false

    const harness = createTestHarness({
      api: {
        approvePendingAction: () => busyDeferred.promise,
        createLegacyTransport: (creds) =>
          createFakeTransport('legacy', creds.id, null, {
            readSession: async (before?: number) => {
              if (before === 2) {
                return makeSession({
                  id: creds.id,
                  turns: [turn1],
                  before: null,
                  resolved_actions: [olderRejected, legacyApproved],
                })
              }
              return makeSession({
                id: creds.id,
                pending_action: streamed ? null : activePending,
                resolved_actions: streamed
                  ? [legacyApproved, followTurnExpired]
                  : [legacyApproved],
                turns: streamed ? [turn2, turn3] : [turn2],
                before: 2,
              })
            },
            streamTurn: async () => {
              streamed = true
              return turn3
            },
            rewind: async (turnId) => ({
              session: makeSession({
                id: creds.id,
                turns: [turn1],
                pending_action: null,
                resolved_actions: [olderRejected],
              }),
              rewound_turn_id: turnId,
              removed_turns: 2,
              restored_text: '第二轮',
              had_snapshot: true,
            }),
          }),
      },
    })

    // 1. restoreLegacySession hydrates initial resolved_actions.
    const ok = await harness.engine.restoreLegacySession(
      JSON.stringify({ id: LEGACY_ID, token: VALID_TOKEN }),
    )
    assert.equal(ok, true)
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-legacy-1']?.status,
      'approved',
    )

    // Start an in-flight approval so we can verify loadOlder preserves busyById too.
    const inFlightApproval = harness.engine.resolveApproval(
      activePending,
      'approve',
    )
    assert.deepEqual(harness.engine.getState().approvals.busyById, {
      'act-legacy-busy': 'approve',
    })

    // 2. loadOlder merges older resolved_actions while preserving existing resolved entries and in-flight busyById.
    const loadedOlder = await harness.engine.loadOlder()
    assert.equal(loadedOlder, true)
    const afterOlder = harness.engine.getState()
    assert.equal(
      afterOlder.approvals.resolvedById['act-legacy-0']?.status,
      'rejected',
    )
    assert.equal(
      afterOlder.approvals.resolvedById['act-legacy-1']?.status,
      'approved',
    )
    assert.deepEqual(afterOlder.approvals.busyById, {
      'act-legacy-busy': 'approve',
    })

    // Settle in-flight approval before followTurn & rewind.
    busyDeferred.resolve({
      ...activePending,
      status: 'approved',
      resolved_at: '2026-12-07T08:15:00Z',
    })
    await inFlightApproval
    assert.equal(
      harness.engine.getState().approvals.resolvedById['act-legacy-busy']
        ?.status,
      'approved',
    )

    // 3. followTurn post-turn readSession merges newly resolved/expired actions without dropping prior resolvedById.
    await harness.engine.send('继续发一轮')
    const afterSend = harness.engine.getState()
    assert.equal(
      afterSend.approvals.resolvedById['act-legacy-0']?.status,
      'rejected',
    )
    assert.equal(
      afterSend.approvals.resolvedById['act-legacy-1']?.status,
      'approved',
    )
    assert.equal(
      afterSend.approvals.resolvedById['act-legacy-busy']?.status,
      'approved',
    )
    assert.equal(
      afterSend.approvals.resolvedById['act-legacy-exp']?.status,
      'expired',
    )

    // 4. rewind replaces approvals cleanly with result.session.resolved_actions (dropping rolled-back approvals).
    const rewound = await harness.engine.rewind({ turn_id: 2 }, 'v1', 'draft')
    assert.ok(rewound && 'rewound_turn_id' in rewound)
    assert.equal(rewound.rewound_turn_id, 2)
    const afterRewind = harness.engine.getState()
    assert.deepEqual(Object.keys(afterRewind.approvals.resolvedById), [
      'act-legacy-0',
    ])
    assert.equal(
      afterRewind.approvals.resolvedById['act-legacy-0']?.status,
      'rejected',
    )
    assert.equal(afterRewind.approvals.resolvedById['act-legacy-1'], undefined)
    assert.equal(
      afterRewind.approvals.resolvedById['act-legacy-busy'],
      undefined,
    )
    assert.equal(
      afterRewind.approvals.resolvedById['act-legacy-exp'],
      undefined,
    )
  })

  it('refreshes session viewing facts after approving manage_viewing and preserves pending state on HTTP 409 conflict', async () => {
    const viewingAction: PendingAction = {
      id: 'act-viewing-1',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'manage_viewing',
      title: '新建看房预约',
      summary:
        '新建《西溪晴雪一居》的看房预约（2026-12-12（周六）10:00–10:30）',
      preview: {
        操作类型: '新建',
        房源: '西溪晴雪一居',
        新时段: '2026-12-12（周六）10:00–10:30',
        路程缓冲: '30 分钟',
      },
      status: 'pending',
      created_at: '2026-12-11T08:00:00Z',
    }
    const approvedViewing: PendingAction = {
      ...viewingAction,
      status: 'approved',
      resolved_at: '2026-12-11T08:02:00Z',
      result: {
        operation: 'create',
        listing_id: 'listing-1',
        appointment_id: 'apt-created-1',
      },
    }
    const viewingTurn = makeTurn({
      id: 2,
      text: '安排第一套明天10:00到10:30看房',
      reply: '请批准或拒绝这项操作。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: { operation: 'create', listing_ref: '第一套' },
        result: { pending_action: viewingAction },
      },
    })

    let approved = false
    let failWithConflict = true
    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        approvePendingAction: async () => {
          if (failWithConflict) {
            throw new ApiError(
              '所选时段与已确认看房时间重叠。',
              409,
              undefined,
              'viewing_overlap',
            )
          }
          approved = true
          return approvedViewing
        },
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                facts: {
                  city: '杭州',
                  max_monthly_rent_cny: 4000,
                  lease_months: 12,
                  appointment_id: approved ? 'apt-created-1' : null,
                },
                pending_action: approved ? null : viewingAction,
                resolved_actions: approved ? [approvedViewing] : [],
                turns: [viewingTurn],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    // 1. First attempt hits HTTP 409 conflict: keeps action pending and surfaces error.
    const conflictResult = await harness.engine.resolveApproval(
      viewingAction,
      'approve',
    )
    assert.equal(conflictResult, null)
    const afterConflict = harness.engine.getState()
    assert.equal(
      afterConflict.approvals.errorById['act-viewing-1'],
      '所选时段与已确认看房时间重叠。',
    )
    assert.equal(afterConflict.session?.pending_action?.id, 'act-viewing-1')
    assert.equal(afterConflict.session?.facts.appointment_id, null)
    assert.deepEqual(harness.sideEffects, [])

    // 2. Retry succeeds: session facts.appointment_id refreshes and workspace side effect fires.
    failWithConflict = false
    const okResult = await harness.engine.resolveApproval(
      viewingAction,
      'approve',
    )
    assert.equal(okResult?.status, 'approved')
    const afterApprove = harness.engine.getState()
    assert.equal(afterApprove.approvals.errorById['act-viewing-1'], undefined)
    assert.equal(
      afterApprove.approvals.resolvedById['act-viewing-1']?.status,
      'approved',
    )
    assert.equal(afterApprove.session?.pending_action, null)
    assert.equal(afterApprove.session?.facts.appointment_id, 'apt-created-1')
    assert.deepEqual(harness.sideEffects, [
      {
        refreshListings: false,
        refreshWorkspace: true,
        refreshMemories: false,
      },
    ])
  })

  it('clears streamingReply on tool_started, parallel_started, and planning with reset_reply: true', async () => {
    const snapshots: Array<{ phase: string; reply: string; progress: string }> =
      []
    const completedTurn = makeTurn({
      id: 30,
      text: '帮我找房并查法规',
      reply: '最终干净答复。',
      trace: {
        tool: 'search_listings',
        status: 'ok',
        arguments: { scope: 'workspace' },
        result: {},
      },
    })

    const harness = createTestHarness({
      api: {
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                turns: [completedTurn],
              }),
            streamTurn: async (_request, options) => {
              await options?.onProgress?.({ stage: 'planning', step: 1 })
              options?.onDelta?.('模型前导文本…')
              snapshots.push({
                phase: 'before_tool_started',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })

              // 1. tool_started discards leading preamble text.
              await options?.onProgress?.({
                stage: 'tool_started',
                step: 1,
                tool: 'search_listings',
              })
              snapshots.push({
                phase: 'after_tool_started',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })

              await options?.onProgress?.({
                stage: 'tool_finished',
                step: 1,
                tool: 'search_listings',
                status: 'ok',
                summary: '命中 2 套',
              })

              // 2. parallel_started also discards leading preamble text.
              options?.onDelta?.('并行前导文本…')
              await options?.onProgress?.({
                stage: 'parallel_started',
                step: 2,
                parallel_group: 1,
                tools: ['search_listings', 'rental_knowledge'],
              })
              snapshots.push({
                phase: 'after_parallel_started',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })

              // 3. planning with reset_reply: true discards invalid streamed text on retry/fallback.
              options?.onDelta?.('将被重置的无效回复')
              await options?.onProgress?.({
                stage: 'planning',
                step: 3,
                reset_reply: true,
              })
              snapshots.push({
                phase: 'after_planning_reset',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })

              // 4. Subsequent clean deltas do not contain discarded text.
              options?.onDelta?.('最终干净')
              await options?.onProgress?.({ stage: 'planning', step: 3 })
              snapshots.push({
                phase: 'after_plain_planning',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })
              options?.onDelta?.('答复。')
              snapshots.push({
                phase: 'after_final_deltas',
                reply: harness.engine.getState().streamingReply,
                progress: harness.engine.getState().progress,
              })

              return completedTurn
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.send('帮我找房并查法规')

    assert.equal(snapshots[0]?.reply, '模型前导文本…')
    assert.equal(snapshots[1]?.phase, 'after_tool_started')
    assert.equal(snapshots[1]?.reply, '')
    assert.match(snapshots[1]?.progress ?? '', /正在筛选房源/)
    assert.equal(snapshots[2]?.phase, 'after_parallel_started')
    assert.equal(snapshots[2]?.reply, '')
    assert.match(snapshots[2]?.progress ?? '', /正在并行执行/)
    assert.equal(snapshots[3]?.phase, 'after_planning_reset')
    assert.equal(snapshots[3]?.reply, '')
    assert.match(snapshots[3]?.progress ?? '', /正在规划第 3 步/)
    assert.equal(snapshots[4]?.phase, 'after_plain_planning')
    assert.equal(snapshots[4]?.reply, '最终干净')
    assert.equal(snapshots[5]?.phase, 'after_final_deltas')
    assert.equal(snapshots[5]?.reply, '最终干净答复。')
  })

  it('refreshes workspace and memories on long-term preference/memory approvals and keeps state unchanged on rejection (#37)', async () => {
    const prefRejectAction: PendingAction = {
      id: 'act-pref-reject',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'update_workspace_preferences',
      title: '更新工作区找房偏好',
      summary: '更新当前工作区所列的找房条件与偏好',
      preview: { 月租上限: 4500 },
      status: 'pending',
      created_at: '2026-12-12T08:00:00Z',
    }
    const prefApproveAction: PendingAction = {
      ...prefRejectAction,
      id: 'act-pref-approve',
      created_at: '2026-12-12T08:02:00Z',
    }
    const memAction: PendingAction = {
      id: 'act-mem-approve',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'record_workspace_memory',
      title: '记录工作区决策记忆',
      summary: '将这条记忆写入当前工作区，供后续对话参考',
      preview: { 内容: '安静优先', 类别: 'preference', 置顶: false },
      status: 'pending',
      created_at: '2026-12-12T08:05:00Z',
    }

    let workspaceBudget = 4000
    let activePending: PendingAction | null = prefRejectAction
    const resolvedList: PendingAction[] = []

    const harness = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        rejectPendingAction: async (_wsId, _sid, actionId) => {
          const rejected: PendingAction = {
            ...prefRejectAction,
            id: actionId,
            status: 'rejected',
            resolved_at: '2026-12-12T08:01:00Z',
          }
          activePending = null
          resolvedList.push(rejected)
          return rejected
        },
        approvePendingAction: async (_wsId, _sid, actionId) => {
          if (actionId === prefApproveAction.id) {
            workspaceBudget = 4500
            const approved: PendingAction = {
              ...prefApproveAction,
              status: 'approved',
              resolved_at: '2026-12-12T08:03:00Z',
              result: { workspace_id: 'ws-1', max_monthly_rent_cny: 4500 },
            }
            activePending = null
            resolvedList.push(approved)
            return approved
          }
          const approvedMem: PendingAction = {
            ...memAction,
            status: 'approved',
            resolved_at: '2026-12-12T08:06:00Z',
            result: {
              memory: {
                id: 'mem-1',
                category: 'preference',
                content: '安静优先',
              },
            },
          }
          activePending = null
          resolvedList.push(approvedMem)
          return approvedMem
        },
        createWorkspaceTransport: (wsId, sid) =>
          createFakeTransport('workspace', sid, wsId, {
            readSession: async () =>
              makeSession({
                id: sid,
                workspace_id: wsId,
                facts: {
                  city: '杭州',
                  max_monthly_rent_cny: workspaceBudget,
                  lease_months: 12,
                },
                pending_action: activePending,
                resolved_actions: [...resolvedList],
              }),
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    // 1. Rejecting update_workspace_preferences leaves workspace & memories untouched.
    const rejectedPref = await harness.engine.resolveApproval(
      prefRejectAction,
      'reject',
    )
    assert.equal(rejectedPref?.status, 'rejected')
    assert.equal(
      harness.engine.getState().session?.facts.max_monthly_rent_cny,
      4000,
    )
    assert.deepEqual(harness.sideEffects, [])

    // 2. Approving update_workspace_preferences reloads session facts and triggers workspace + memory refresh.
    activePending = prefApproveAction
    await harness.engine.selectSession('ws-1', SESSION_A, { force: true })
    const approvedPref = await harness.engine.resolveApproval(
      prefApproveAction,
      'approve',
    )
    assert.equal(approvedPref?.status, 'approved')
    assert.equal(
      harness.engine.getState().session?.facts.max_monthly_rent_cny,
      4500,
    )
    assert.deepEqual(harness.sideEffects[0], {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: true,
    })

    // 3. Approving record_workspace_memory triggers memories refresh without redundant listing/workspace reload.
    activePending = memAction
    await harness.engine.selectSession('ws-1', SESSION_A, { force: true })
    const approvedMem = await harness.engine.resolveApproval(
      memAction,
      'approve',
    )
    assert.equal(approvedMem?.status, 'approved')
    assert.deepEqual(harness.sideEffects[1], {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: true,
    })
  })
})

const runningTask = {
  id: 'task-1',
  status: 'running' as const,
  pending_action_id: null,
}
async function openTaskSession(transport: SessionTransport) {
  let id = 0
  const h = createTestHarness({
    generateRequestId: () => String(++id).padStart(32, '0'),
    api: {
      fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
      createWorkspaceTransport: () => transport,
    },
  })
  await h.engine.loadWorkspaceThreads('ws-1')
  return h
}

it('task input history remains attached to both pages after loading older replies', async () => {
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async (before) => {
      const id = before ? 1 : 2
      return makeSession({
        before: before ? null : 2,
        turns: [makeTurn({ id, task_id: 't' + id })],
        task_inputs: [
          {
            id: 'i' + id,
            task_id: 't' + id,
            kind: 'steer',
            text: '滨江' + id,
            status: 'processed',
            sequence: 1,
            after_turn_id: id,
          },
        ],
      })
    },
  })
  const { engine } = await openTaskSession(transport)
  await engine.loadOlder()
  assert.deepEqual(
    engine.getState().session?.task_inputs?.map((i) => i.text),
    ['滨江1', '滨江2'],
  )
})

it('task input during parallel search and streaming keeps original words and committed reply before the continuation', async () => {
  const ready = createDeferred<StreamTurnOptions>()
  const done = createDeferred<Turn>()
  let snapshot = makeSession()
  const messages: string[] = []
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
    streamTurn: async (_, options) => {
      ready.resolve(options!)
      return done.promise
    },
  })
  transport.steerTask = async (task_id, { text, request_id }) => {
    messages.push(text)
    return {
      task_status: 'running',
      input: {
        task_id,
        id: request_id,
        text,
        sequence: messages.length,
        status: 'pending',
        kind: 'steer',
        after_turn_id: null,
      },
    }
  }
  const { engine, answers } = await openTaskSession(transport)
  const sent = engine.send('找房')
  const stream = await ready.promise
  await stream.onProgress?.({ stage: 'task_started', task_id: runningTask.id })
  stream.onDelta?.('前导')
  await stream.onProgress?.({
    stage: 'parallel_started',
    tools: ['search_listings', 'compare_listings'],
  })
  assert.equal(engine.getState().streamingReply, '')
  const words = ['上限 4500', '只看滨江', '  上限改回 4000  ']
  await Promise.all(words.map((text) => engine.steerTask(text)))
  const inputs = engine.getState().session!.task!.inputs!
  assert.deepEqual(
    inputs.map((i) => i.status),
    ['pending', 'pending', 'pending'],
  )
  const first = makeTurn({ id: 1, task_id: runningTask.id, reply: '完整回复' })
  snapshot = makeSession({ task: { ...runningTask, inputs }, turns: [] })
  stream.onDelta?.('完整回复')
  await engine.steerTask('近地铁')
  const processed = engine.getState().session!.task!.inputs!.map((i) => ({
    ...i,
    after_turn_id: 1,
    status: 'processed' as const,
  }))
  snapshot = makeSession({
    task: { ...runningTask, inputs: processed },
    turns: [first],
  })
  await stream.onProgress?.({ stage: 'reply_completed', turn: first })
  stream.onDelta?.('调整')
  assert.equal(engine.getState().streamingReply, '调整')
  const last = makeTurn({
    id: 2,
    text: '',
    task_id: runningTask.id,
    reply: '调整后',
  })
  snapshot = makeSession({
    task: { ...runningTask, status: 'completed', inputs: processed },
    turns: [first, last],
  })
  done.resolve(last)
  await sent
  assert.deepEqual(answers, ['完整回复', '调整后'])
  assert.deepEqual(messages, [...words, '近地铁'])
  assert.deepEqual(
    engine.getState().session?.task?.inputs?.map((i) => i.status),
    Array(4).fill('processed'),
  )
})

const pausedTask = {
  ...runningTask,
  status: 'waiting_continue' as const,
  question: '已查询房源，待比较通勤。',
  continue_after_turn_id: 7,
}

it('explicit continuation shows progress and blocks ordinary messages at the pause', () => {
  const options = {
    taskStatus: pausedTask.status,
    taskQuestion: pausedTask.question,
    working: false,
    hasActiveTurn: false,
    rewinding: false,
    taskPolling: false,
    taskStopping: false,
    legacyMode: false,
    canSteerNow: false,
    hasAnswerTarget: false,
    taskInputSubmitting: false,
  }
  assert.equal(getTaskStatusDisplay(options)?.bannerDetail, pausedTask.question)
  assert.equal(getComposerInteraction(options).mode, 'blocked')
})

it('waiting task controls and banner agree while the last poll settles', () => {
  for (const [taskStatus, reason, label, mode] of [
    ['waiting_continue', 'waiting_continue', '等待继续', 'blocked'],
    ['waiting_approval', 'waiting_approval', '等待审批', 'blocked'],
    ['waiting_input', 'waiting_input', '等待补答', 'answer'],
    ['verifying', 'task_verifying', '核实中', 'blocked'],
  ] as const) {
    const options = {
      taskStatus,
      taskPolling: true,
      working: false,
      hasActiveTurn: false,
      rewinding: false,
      taskStopping: false,
      legacyMode: false,
      canSteerNow: true,
      hasAnswerTarget: true,
      taskInputSubmitting: false,
    }
    assert.equal(getComposerSendBlock(options).reason, reason)
    assert.equal(getComposerInteraction(options).mode, mode)
    assert.equal(getTaskStatusDisplay(options)?.pillLabel, label)
  }
})

it('explicit continuation restores progress without auto-running, submits once and waits for separate approval', async () => {
  let snapshot = makeSession({ task: pausedTask })
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
  })
  const calls: unknown[] = []
  transport.continueTask = async (...args) => {
    calls.push(args)
    return makeSession({ task: runningTask })
  }
  const { engine, timers } = await openTaskSession(transport)
  await engine.refreshSession({ reconnectStream: true })
  assert.equal(engine.getState().session?.task?.question, pausedTask.question)
  assert.deepEqual(calls, [])
  await Promise.all([engine.continueTask(), engine.continueTask()])
  assert.equal(engine.getState().session?.task?.status, 'running')
  snapshot = makeSession({
    task: {
      ...runningTask,
      status: 'waiting_approval',
      pending_action_id: 'a',
    },
  })
  timers.advanceBy(5000)
  await new Promise((resolve) => setImmediate(resolve))
  await engine.continueTask()
  assert.equal(engine.getState().session?.task?.status, 'waiting_approval')
  assert.deepEqual(calls, [['task-1', 7]])
})

it('explicit continuation cannot restore an old card after stopping the paused task', async () => {
  const gate = createDeferred<AgentSession>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => makeSession({ task: pausedTask }),
  })
  transport.continueTask = () => gate.promise
  transport.stopTask = async () =>
    makeSession({ task: { ...runningTask, status: 'stopped' } })
  const { engine, timers } = await openTaskSession(transport)
  const pending = engine.continueTask()
  await engine.stopTask()
  gate.resolve(
    makeSession({
      task: {
        ...runningTask,
        status: 'waiting_approval',
        pending_action_id: 'old',
      },
    }),
  )
  await pending
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(timers.pendingCount(), 0)
})

for (const failure of [new ApiError('过期', 409), new Error('断线')]) {
  it(`explicit continuation rechecks without replay after ${failure.message}`, async () => {
    let snapshot = makeSession({ task: pausedTask })
    const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
      readSession: async () => snapshot,
    })
    let calls = 0
    transport.continueTask = async () => {
      calls++
      snapshot = makeSession({
        task: {
          ...pausedTask,
          continue_after_turn_id: 12,
          question: '待核对费用',
        },
      })
      throw failure
    }
    const { engine } = await openTaskSession(transport)
    await engine.continueTask()
    assert.equal(engine.getState().session?.task?.question, '待核对费用')
    assert.equal(calls, 1)
  })
}

it('explicit continuation retains the pause question after a late steering receipt', async () => {
  let snapshot = makeSession({ task: runningTask })
  const gate = createDeferred<void>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
  })
  transport.steerTask = async (task_id, { request_id, text }) => {
    await gate.promise
    return {
      task_status: 'running',
      input: {
        task_id,
        id: request_id,
        text,
        status: 'pending',
        sequence: 1,
        kind: 'steer',
        after_turn_id: null,
      },
    }
  }
  const { engine } = await openTaskSession(transport)
  const pending = engine.steerTask('滨江')
  snapshot = makeSession({ task: pausedTask })
  await engine.refreshSession()
  gate.resolve()
  await pending
  assert.equal(engine.getState().session?.task?.question, pausedTask.question)
})

it('explicit continuation clears an uncertain receipt notice when a later read confirms completion', async () => {
  let snapshot = makeSession({ task: pausedTask })
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
  })
  transport.continueTask = async () => {
    throw new Error('断线')
  }
  const { engine, timers } = await openTaskSession(transport)
  await engine.continueTask()
  assert.match(engine.getState().error, /核对/)
  snapshot = makeSession({ task: { ...runningTask, status: 'completed' } })
  timers.advanceBy(5000)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(engine.getState().session?.task?.status, 'completed')
  assert.equal(engine.getState().error, '')
})

it('task input answers a restored question once, resumes the same task and waits for separate approval', async () => {
  const question = makeTurn({ id: 4, task_id: runningTask.id, reply: '几点？' })
  let snapshot = makeSession({
    turns: [question],
    task: { ...runningTask, status: 'waiting_input', question: question.reply },
  })
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
  })
  const calls: string[] = []
  transport.answerTask = async (task_id, { text, request_id }) => {
    calls.push(task_id, text)
    const input = {
      id: request_id,
      task_id,
      kind: 'answer' as const,
      status: 'pending' as const,
      text,
      sequence: 1,
      after_turn_id: 4,
    }
    snapshot = makeSession({
      turns: [question, makeTurn({ id: 5, text: '', task_id })],
      task: {
        ...runningTask,
        status: 'waiting_approval',
        pending_action_id: 'a',
        inputs: [{ ...input, status: 'processed' }],
      },
    })
    return { task_status: 'running', input }
  }
  const { engine, timers } = await openTaskSession(transport)
  assert.equal(engine.getState().session?.task?.question, '几点？')
  await Promise.all([
    engine.answerTask(' 下午两点 '),
    engine.answerTask('下午三点'),
  ])
  assert.equal(engine.getState().session?.task?.status, 'running')
  timers.advanceBy(5000)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(engine.getState().session?.task?.status, 'waiting_approval')
  assert.deepEqual(calls, ['task-1', ' 下午两点 '])
})

it('task input receipt arriving after stop cannot restart the task or its poller', async () => {
  const gate = createDeferred<void>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => makeSession({ task: runningTask }),
  })
  transport.steerTask = async (task_id, { request_id, text }) => {
    await gate.promise
    return {
      task_status: 'running',
      input: {
        id: request_id,
        task_id,
        text,
        status: 'pending',
        sequence: 1,
        kind: 'steer',
        after_turn_id: null,
      },
    }
  }
  transport.stopTask = async () =>
    makeSession({ task: { ...runningTask, status: 'stopped' } })
  const { engine, timers } = await openTaskSession(transport)
  const queued = engine.steerTask('滨江')
  await Promise.resolve()
  await engine.stopTask()
  gate.resolve()
  await queued
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(timers.pendingCount(), 0)
})

it('task input reaching completion preserves the original draft and never starts another task', async () => {
  const completed = makeSession({
    task: { ...runningTask, status: 'completed' },
  })
  let snapshot = makeSession({ task: runningTask })
  const requests: string[] = []
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => snapshot,
    streamTurn: async (request) => {
      requests.push(request.text)
      return makeTurn()
    },
  })
  transport.steerTask = async (task_id, { request_id, text }) => {
    snapshot = completed
    return {
      task_status: 'completed',
      input: {
        task_id,
        id: request_id,
        text,
        status: 'unapplied',
        sequence: 1,
        kind: 'steer',
        after_turn_id: 1,
      },
    }
  }
  const { engine, restoredDrafts, timers } = await openTaskSession(transport)
  const raw = '  只看滨江  '
  await engine.steerTask(raw)
  await engine.refreshSession()
  timers.advanceBy(5000)
  assert.deepEqual(requests, [])
  assert.deepEqual(restoredDrafts, [raw])
  assert.equal(engine.getState().lateTaskInputNotice?.taskStatus, 'completed')
  assert.equal(engine.getState().session?.task?.inputs?.[0].text, raw)
  assert.equal(timers.pendingCount(), 0)
})

it('task input stop during the final stream refresh keeps the stopped snapshot', async () => {
  const stale = createDeferred<AgentSession>()
  const reading = createDeferred<void>()
  let finishing = false
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => {
      if (!finishing) return makeSession()
      reading.resolve()
      return stale.promise
    },
    streamTurn: async (_, options) => {
      await options?.onProgress?.({
        stage: 'task_started',
        task_id: runningTask.id,
      })
      finishing = true
      return makeTurn({ task_id: runningTask.id })
    },
  })
  transport.stopTask = async () =>
    makeSession({ task: { ...runningTask, status: 'stopped' } })
  const { engine, timers } = await openTaskSession(transport)
  const sent = engine.send('找房')
  await reading.promise
  await engine.stopTask()
  stale.resolve(makeSession({ task: runningTask }))
  await sent
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(engine.getState().working, false)
  assert.equal(timers.pendingCount(), 0)
})

it('task input answer supersedes an older refresh of the same question', async () => {
  const stale = createDeferred<AgentSession>()
  const question = makeSession({
    task: { ...runningTask, status: 'waiting_input', question: '几点？' },
  })
  let reading = false
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => (reading ? stale.promise : question),
  })
  transport.answerTask = async (task_id, { request_id, text }) => ({
    task_status: 'running',
    input: {
      task_id,
      id: request_id,
      text,
      status: 'pending',
      sequence: 1,
      kind: 'answer',
      after_turn_id: 1,
    },
  })
  const { engine } = await openTaskSession(transport)
  reading = true
  const refresh = engine.refreshSession()
  await engine.answerTask('下午两点')
  stale.resolve(question)
  await refresh
  assert.equal(engine.getState().session?.task?.status, 'running')
  assert.equal(engine.getState().session?.task?.inputs?.[0].text, '下午两点')
  assert.equal(engine.getState().taskPolling, true)
})

it('task input reaching approval during streaming preserves the draft and blocks further steering', async () => {
  const ready = createDeferred<StreamTurnOptions>()
  const done = createDeferred<Turn>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    streamTurn: async (_, options) => {
      ready.resolve(options!)
      return done.promise
    },
  })
  const words: string[] = []
  transport.steerTask = async (task_id, { request_id, text }) => {
    words.push(text)
    return {
      task_status: 'waiting_approval',
      input: {
        id: request_id,
        task_id,
        text,
        status: 'unapplied',
        sequence: 1,
        kind: 'steer',
        after_turn_id: 1,
      },
    }
  }
  const { engine, restoredDrafts } = await openTaskSession(transport)
  const sent = engine.send('约看')
  const stream = await ready.promise
  await stream.onProgress?.({ stage: 'task_started', task_id: runningTask.id })
  await engine.steerTask('周六下午')
  assert.equal(
    engine.getState().lateTaskInputNotice?.taskStatus,
    'waiting_approval',
  )
  assert.deepEqual(restoredDrafts, ['周六下午'])
  await engine.steerTask('周日上午')
  done.resolve(makeTurn())
  await sent
  assert.deepEqual(words, ['周六下午'])
})

it('task input polling and refresh started before stop cannot undo the stop', async () => {
  const stale = createDeferred<AgentSession>()
  let reading = false
  const running = makeSession({ task: runningTask })
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => (reading ? stale.promise : running),
  })
  transport.stopTask = async () =>
    makeSession({ task: { ...runningTask, status: 'stopped' } })
  const { engine, timers } = await openTaskSession(transport)
  reading = true
  timers.advanceBy(5000)
  const refresh = engine.refreshSession()
  await engine.stopTask()
  stale.resolve(running)
  await refresh
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(timers.pendingCount(), 0)
})

it('task input composer allows steering and one text answer, then blocks at approval', () => {
  const running = {
    working: true,
    hasActiveTurn: true,
    rewinding: false,
    legacyMode: false,
    taskStatus: 'running' as const,
    taskPolling: false,
    taskStopping: false,
    canSteerNow: true,
    hasAnswerTarget: false,
    taskInputSubmitting: false,
  }
  for (const state of [
    { ...running, taskPolling: true, taskStatus: 'verifying' as const },
    { ...running, taskRevising: true },
  ]) {
    const interaction = getComposerInteraction(state)
    assert.equal(interaction.mode, 'blocked')
    assert.equal(interaction.textareaDisabled, true)
    assert.equal(interaction.allowAttachments, false)
  }
  const steer = getComposerInteraction(running)
  assert.equal(steer.mode, 'steer')
  assert.equal(steer.allowAttachments, false)
  assert.equal(steer.submitDisabledWhenNonEmpty, false)
  const waiting = {
    ...running,
    working: false,
    hasActiveTurn: false,
    taskStatus: 'waiting_input' as const,
    canSteerNow: false,
    hasAnswerTarget: true,
  }
  assert.equal(getComposerInteraction(waiting).mode, 'answer')
  assert.equal(getComposerInteraction(waiting).allowAttachments, false)
  assert.equal(
    getComposerInteraction({ ...waiting, taskInputSubmitting: true })
      .submitDisabledWhenNonEmpty,
    true,
  )
  assert.equal(
    getComposerInteraction({ ...waiting, taskStatus: 'waiting_approval' }).mode,
    'blocked',
  )
  assert.equal(
    getComposerInteraction({ ...running, taskStopping: true }).mode,
    'blocked',
  )
})

it('task input only shows received after the server acknowledges it', async () => {
  const gate = createDeferred<void>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => makeSession({ task: runningTask }),
  })
  transport.steerTask = async (task_id, { request_id, text }) => {
    await gate.promise
    return {
      task_status: 'running',
      input: {
        task_id,
        id: request_id,
        text,
        status: 'pending',
        sequence: 1,
        kind: 'steer',
        after_turn_id: null,
      },
    }
  }
  const { engine } = await openTaskSession(transport)
  const status = () => {
    const state = engine.getState()
    const items = partitionTaskInputs(
      [],
      state.session?.task,
      state.optimisticTaskInputs,
    ).trailing
    assert.equal(items.length, 1)
    return getTaskInputDisplay(items[0], 'running').statusLabel
  }
  const queued = engine.steerTask('滨江')
  assert.equal(status(), '发送中')
  gate.resolve()
  await queued
  assert.equal(status(), '待处理')
})

it('task input rejected at approval cannot replace a later stop with an outdated notice or refresh', async () => {
  const gate = createDeferred<void>()
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => makeSession({ task: runningTask }),
  })
  transport.steerTask = async (task_id, { request_id, text }) => {
    await gate.promise
    return {
      task_status: 'waiting_approval',
      input: {
        id: request_id,
        task_id,
        text,
        status: 'unapplied',
        sequence: 1,
        kind: 'steer',
        after_turn_id: 1,
      },
    }
  }
  transport.stopTask = async () =>
    makeSession({ task: { ...runningTask, status: 'stopped' } })
  const { engine, restoredDrafts, timers } = await openTaskSession(transport)
  const queued = engine.steerTask('滨江')
  await Promise.resolve()
  await engine.stopTask()
  gate.resolve()
  await queued
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(engine.getState().lateTaskInputNotice?.taskStatus, 'stopped')
  assert.deepEqual(restoredDrafts, ['滨江'])
  assert.equal(timers.pendingCount(), 0)
})

it('keeps polling through a steering receipt racing a focus refresh, then locks input during verification', async () => {
  const stale = createDeferred<AgentSession>()
  const running = makeSession({ task: runningTask })
  const verifying = makeSession({
    task: { ...runningTask, status: 'verifying' },
  })
  let reads = 0
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => {
      reads++
      return reads === 1 ? running : reads === 2 ? stale.promise : verifying
    },
  })
  const sent: string[] = []
  transport.steerTask = async (task_id, { text, request_id }) => {
    assert.equal(task_id, runningTask.id)
    sent.push(text)
    return {
      task_status: 'running',
      input: {
        task_id,
        id: request_id,
        kind: 'steer',
        text,
        status: 'pending',
        sequence: 1,
        after_turn_id: null,
      },
    }
  }
  const { engine, timers } = await openTaskSession(transport)
  const refresh = engine.refreshSession({ silent: true })
  const raw = ' 仅限周六下午 '
  await engine.steerTask(raw)
  stale.resolve(running)
  await refresh
  assert.equal(timers.pendingCount(), 1)
  timers.advanceBy(5000)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(engine.getState().session?.task?.status, 'verifying')
  assert.deepEqual(
    engine.getState().session?.task?.inputs?.map((item) => item.text),
    [raw],
  )
  await engine.steerTask('不要重复写入')
  assert.deepEqual(sent, [raw])
  assert.equal(timers.pendingCount(), 1)
})

it('blocks an answer after losing a stop receipt until the original question is confirmed', async () => {
  const question = makeSession({
    task: { ...runningTask, status: 'waiting_input', question: '几点？' },
  })
  const transport = createFakeTransport('workspace', SESSION_A, 'ws-1', {
    readSession: async () => question,
  })
  transport.stopTask = async () => {
    throw new Error('offline')
  }
  const sent: string[] = []
  transport.answerTask = async (task_id, { text, request_id }) => {
    sent.push(text)
    return {
      task_status: 'running',
      input: {
        task_id,
        id: request_id,
        kind: 'answer',
        text,
        status: 'pending',
        sequence: 1,
        after_turn_id: 1,
      },
    }
  }
  const { engine } = await openTaskSession(transport)
  await engine.stopTask()
  assert.equal(engine.getState().taskStopPendingConfirmation, true)
  await engine.answerTask('下午两点')
  assert.deepEqual(sent, [])
  await engine.refreshSession()
  await engine.answerTask('下午三点')
  assert.deepEqual(sent, ['下午三点'])
})

it('仅本次排除随重发或编辑后的草稿使用一次，切换会话失效', async () => {
  const requests: ActiveTurn[] = []
  const { engine } = createTestHarness({
    api: {
      fetchWorkspaceSessions: async (ws) => [
        makeSummary({ id: SESSION_A, workspace_id: ws }),
      ],
      createWorkspaceTransport: (ws, sid) => ({
        ...createFakeTransport('workspace', sid, ws, {
          streamTurn: async (req) => {
            requests.push(req)
            return makeTurn()
          },
        }),
        rewind: async (_, version, actions, listings) => {
          assert.equal(version, 'v1')
          assert.deepEqual(actions, ['budget'])
          assert.deepEqual(listings, ['B', 'C'])
          return {
            session: makeSession({ id: sid, turns: [] }),
            rewound_turn_id: 1,
            removed_turns: 1,
            restored_text: '找房',
            had_snapshot: false,
          }
        },
      }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  const rewind = (mode: 'draft' | 'resend') =>
    engine.rewind(
      { turn_id: 1 },
      'v1',
      mode,
      '换一批',
      ['budget'],
      ['B', 'C'],
      ['A'],
    )
  await rewind('resend')
  assert.deepEqual(requests[0]?.exclude_listing_ids, ['A'])
  await engine.send('独立找房')
  assert.notEqual(requests[0].request_id, requests[1].request_id)
  assert.equal('exclude_listing_ids' in requests[1], false)
  await rewind('draft')
  assert.equal(requests.length, 2)
  await engine.send('改完了')
  assert.deepEqual(requests[2].exclude_listing_ids, ['A'])
  await rewind('draft')
  await engine.loadWorkspaceThreads('ws-2')
  await engine.send('另找')
  assert.equal('exclude_listing_ids' in requests[3], false)
})

it('重连仅本次排除只沿用同会话同请求的选择', async () => {
  for (const id of [REQ_1, REQ_2]) {
    const requests: ActiveTurn[] = []
    const { engine, storage } = createTestHarness({
      api: {
        fetchWorkspaceSessions: async () => [makeSummary({ id: SESSION_A })],
        createWorkspaceTransport: (ws, sid) =>
          createFakeTransport('workspace', sid, ws, {
            readSession: async () =>
              makeSession({
                id: sid,
                active_request: requests.length
                  ? null
                  : { request_id: id, text: '找房', tool: null },
              }),
            streamTurn: async (req) => {
              requests.push(req)
              return makeTurn()
            },
          }),
      },
    })
    storage.turns.set(SESSION_A, {
      request_id: REQ_1,
      text: '找房',
      tool: null,
      exclude_listing_ids: ['A'],
    })
    await engine.loadWorkspaceThreads('ws-1')
    assert.deepEqual(
      requests[0].exclude_listing_ids,
      id === REQ_1 ? ['A'] : undefined,
    )
  }
})
