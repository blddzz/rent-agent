import { createWorkspaceSessionTransport } from '../src/session/transport'
import { useTaskRevision } from '../src/session/useTaskRevision'
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  approvePendingAction,
  extractPendingAction,
  type ActiveTurn,
  type AgentSession,
  type AgentTask,
  type CreatedWorkspaceSession,
  type PendingAction,
  type SessionSummary,
  type Turn,
} from '../src/agent'
import { ApiError } from '../src/http'
import {
  buildApprovalPreviewView,
  extractApprovedSnapshotFallbacks,
  resolveEffectivePendingAction,
} from '../src/session/approvals'
import type { TurnSideEffects } from '../src/session/effects'
import {
  AgentSessionEngine,
  type SessionEngineApi,
  type SessionEngineDeps,
  type SessionTimerPort,
} from '../src/session/engine'
import {
  canStopSessionTask,
  getComposerSendBlock,
  getEffectiveTaskStatus,
  getTaskStatusDisplay,
  isActiveTurnContinuation,
  isApprovalCardActionable,
  isTaskContinuationTurn,
  isTaskPendingActionRevisable,
} from '../src/session/tasks'
import type {
  SessionStoragePort,
  SessionTransport,
} from '../src/session/transport'

const SESSION_A = '0123456789abcdef0123456789abcdef'
const SESSION_B = 'abcdef0123456789abcdef0123456789'
const TASK_1 = 'task-viewing-001'
const REQ_1 = 'fedcba9876543210fedcba9876543210'
const REQ_2 = '00112233445566778899aabbccddeeff'
const VALID_TOKEN = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmno_-'

function makeViewingAction(
  id: string,
  title: string,
  overrides: Partial<PendingAction> = {},
): PendingAction {
  return {
    id,
    session_id: SESSION_A,
    workspace_id: 'ws-1',
    tool: 'manage_viewing',
    title: `新建看房预约 · ${title}`,
    summary: `为《${title}》新建本地看房预约`,
    preview: {
      操作类型: '新建',
      房源: title,
      新时段: '2035-06-05（周二）09:00–09:30',
      路程缓冲: '30 分钟',
    },
    status: 'pending',
    created_at: '2026-12-12T08:00:00Z',
    ...overrides,
  }
}

function makeTurn(overrides: Partial<Turn> = {}): Turn {
  return {
    id: 1,
    text: '安排 2035-06-05 看房：西湖一居、滨江开间、余杭两居',
    reply: '已为你规划三套看房安排，请先确认第一套。',
    mode: 'demo',
    task_id: TASK_1,
    trace: {
      tool: 'manage_viewing',
      status: 'needs_input',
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
    ...overrides,
  }
}

function makeSummary(overrides: Partial<SessionSummary> = {}): SessionSummary {
  return {
    id: SESSION_A,
    workspace_id: 'ws-1',
    title: '看房排期任务',
    mode: 'demo',
    turn_count: 1,
    has_pending: false,
    last_message_preview: '等待审批',
    updated_at: '2026-12-12T08:00:00Z',
    ...overrides,
  }
}

function makeSession(overrides: Partial<AgentSession> = {}): AgentSession {
  return {
    id: SESSION_A,
    workspace_id: 'ws-1',
    title: '看房排期任务',
    mode: 'demo',
    facts: {
      city: '杭州',
      max_monthly_rent_cny: 4500,
      lease_months: 12,
    },
    pending: null,
    pending_action: null,
    resolved_actions: [],
    task: null,
    summary: '',
    turns: [],
    before: null,
    active_request: null,
    ...overrides,
  }
}

interface FakeTimers extends SessionTimerPort {
  pendingCount(): number
  advanceBy(ms: number): Promise<void>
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
    async advanceBy(ms) {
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
        await Promise.resolve()
        await Promise.resolve()
        await Promise.resolve()
      }
    },
  }
}

function createMemoryStorage(): SessionStoragePort {
  const threads = new Map<string, string>()
  const turns = new Map<string, ActiveTurn>()
  return {
    readSavedThreadId(wsId) {
      return threads.get(wsId) ?? null
    },
    saveThreadId(wsId, sid) {
      if (sid) threads.set(wsId, sid)
      else threads.delete(wsId)
    },
    readSavedTurn(sid) {
      return turns.get(sid) ?? null
    },
    persistActiveTurn(sid, req) {
      turns.set(sid, {
        request_id: req.request_id,
        text: req.text,
        tool: req.tool,
      })
    },
    clearSavedTurn(sid, reqId) {
      if (reqId && turns.get(sid)?.request_id !== reqId) return
      turns.delete(sid)
    },
  }
}

function createTransport(
  sessionId: string,
  workspaceId: string,
  handlers: Partial<
    Pick<
      SessionTransport,
      'readSession' | 'streamTurn' | 'rewind' | 'cancelTurn' | 'stopTask'
    >
  >,
): SessionTransport {
  return {
    mode: 'workspace',
    sessionId,
    workspaceId,
    canRename: true,
    supportsServerCancel: true,
    readSession:
      handlers.readSession ??
      (async () => makeSession({ id: sessionId, workspace_id: workspaceId })),
    streamTurn:
      handlers.streamTurn ??
      (async (req) => makeTurn({ id: 1, text: req.text })),
    async previewRewind() {
      throw new Error('Unexpected preview')
    },
    rewind:
      handlers.rewind ??
      (async (turnId) => ({
        session: makeSession({ id: sessionId, workspace_id: workspaceId }),
        rewound_turn_id: turnId.turn_id ?? 0,
        removed_turns: 1,
        restored_text: '',
        had_snapshot: true,
      })),
    cancelTurn:
      handlers.cancelTurn ??
      (async (reqId) => ({
        cancelled: true,
        request_id: reqId,
        status: 'cancelled',
      })),
    stopTask:
      handlers.stopTask ??
      (async (taskId) =>
        makeSession({
          id: sessionId,
          workspace_id: workspaceId,
          task: { id: taskId, status: 'stopped', pending_action_id: null },
        })),
  }
}

function createHarness(overrides: Partial<SessionEngineDeps> = {}) {
  const timers = createFakeTimers()
  const storage = createMemoryStorage()
  const sideEffects: TurnSideEffects[] = []
  let reqIndex = 0
  const reqIds = [REQ_1, REQ_2]

  const defaultApi: SessionEngineApi = {
    fetchWorkspaceSessions: async () => [makeSummary()],
    createWorkspaceSession: async (wsId) =>
      ({
        id: SESSION_A,
        token: VALID_TOKEN,
        workspace_id: wsId,
        title: '看房排期任务',
      }) satisfies CreatedWorkspaceSession,
    renameWorkspaceSession: async (wsId, sid, title) =>
      makeSummary({ id: sid, workspace_id: wsId, title }),
    deleteWorkspaceSession: async (_wsId, sid) => ({ deleted: true, id: sid }),
    approvePendingAction: async (_wsId, _sid, id) =>
      makeViewingAction(id, '房源', { status: 'approved' }),
    rejectPendingAction: async (_wsId, _sid, id) =>
      makeViewingAction(id, '房源', { status: 'rejected' }),
    createWorkspaceTransport: (wsId, sid) => createTransport(sid, wsId, {}),
    createLegacyTransport: () => {
      throw new Error('unexpected legacy transport')
    },
    ...overrides.api,
  }

  const engine = new AgentSessionEngine({
    storage,
    timers,
    taskPollIntervalMs: 100,
    yieldPaint: async () => undefined,
    generateRequestId: () => reqIds[reqIndex++] ?? REQ_2,
    onSideEffects: (effects) => sideEffects.push(effects),
    ...overrides,
    api: defaultApi,
  })

  return { engine, timers, storage, sideEffects }
}

describe('session/tasks.ts pure task state and display helpers', () => {
  it('identifies continuation segments with task_id and empty text without misclassifying user or legacy turns', () => {
    assert.equal(isTaskContinuationTurn({ task_id: TASK_1, text: '' }), true)
    assert.equal(
      isTaskContinuationTurn({ task_id: TASK_1, text: '安排三套看房' }),
      false,
    )
    assert.equal(isTaskContinuationTurn({ task_id: null, text: '' }), false)
    assert.equal(
      isTaskContinuationTurn({ task_id: undefined, text: '' }),
      false,
    )
    assert.equal(isTaskContinuationTurn(null), false)

    assert.equal(isActiveTurnContinuation({ text: '' }), true)
    assert.equal(
      isActiveTurnContinuation({
        text: '',
        attachments: [{ mime_type: 'image/png', data_base64: 'AA' }],
      }),
      false,
    )
    assert.equal(isActiveTurnContinuation({ text: '继续' }), false)
  })

  it('transitions waiting_approval to running immediately when pending_action_id is resolved locally', () => {
    const actA = makeViewingAction('act-a', '西湖一居')
    const session = makeSession({
      pending_action: actA,
      task: {
        id: TASK_1,
        status: 'waiting_approval',
        pending_action_id: 'act-a',
      },
    })

    assert.equal(getEffectiveTaskStatus(session, {}), 'waiting_approval')
    assert.equal(
      getEffectiveTaskStatus(session, {
        'act-a': { ...actA, status: 'approved' },
      }),
      'running',
    )
    assert.equal(getEffectiveTaskStatus(makeSession({ task: null }), {}), null)
  })

  it('enforces single actionable card, send blocking, stop eligibility, and distinct completed vs stopped display', () => {
    const actA = makeViewingAction('act-a', '西湖一居', { status: 'pending' })
    const actB = makeViewingAction('act-b', '滨江开间', { status: 'pending' })

    assert.equal(
      isApprovalCardActionable({
        effectiveAction: actA,
        activeSessionPending: actA,
        taskStatus: 'waiting_continue',
        isStreamingOrBusy: false,
      }),
      false,
    )
    assert.equal(
      isApprovalCardActionable({
        effectiveAction: actA,
        activeSessionPending: actA,
        isStreamingOrBusy: false,
      }),
      true,
    )
    assert.equal(
      isApprovalCardActionable({
        effectiveAction: actA,
        activeSessionPending: actB,
        isStreamingOrBusy: false,
      }),
      false,
    )
    assert.equal(
      isApprovalCardActionable({
        effectiveAction: actA,
        activeSessionPending: null,
        isStreamingOrBusy: false,
      }),
      false,
    )

    assert.equal(
      getComposerSendBlock({
        working: false,
        hasActiveTurn: false,
        rewinding: false,
        taskStatus: 'waiting_approval',
        taskPolling: false,
        taskStopping: false,
      }).blocked,
      true,
    )
    assert.equal(
      getComposerSendBlock({
        working: false,
        hasActiveTurn: false,
        rewinding: false,
        taskStatus: 'running',
        taskPolling: true,
        taskStopping: false,
      }).blocked,
      true,
    )
    assert.equal(
      getComposerSendBlock({
        working: false,
        hasActiveTurn: false,
        rewinding: false,
        taskStatus: 'completed',
        taskPolling: false,
        taskStopping: false,
      }).blocked,
      false,
    )
    assert.equal(
      getComposerSendBlock({
        working: false,
        hasActiveTurn: false,
        rewinding: false,
        taskStatus: 'stopped',
        taskPolling: false,
        taskStopping: false,
      }).blocked,
      false,
    )

    const waitingSession = makeSession({
      task: {
        id: TASK_1,
        status: 'waiting_approval',
        pending_action_id: 'act-a',
      },
    })
    assert.equal(
      canStopSessionTask({
        session: waitingSession,
        resolvedById: {},
        legacyMode: false,
        taskStopping: false,
      }),
      true,
    )
    assert.equal(
      canStopSessionTask({
        session: waitingSession,
        resolvedById: {},
        legacyMode: true,
        taskStopping: false,
      }),
      false,
    )
    assert.equal(
      canStopSessionTask({
        session: makeSession({
          task: { id: TASK_1, status: 'stopped', pending_action_id: null },
        }),
        resolvedById: {},
        legacyMode: false,
        taskStopping: false,
      }),
      false,
    )

    const runningDisplay = getTaskStatusDisplay({
      taskStatus: 'running',
      working: false,
      taskPolling: true,
      taskStopping: false,
      hasActiveTurn: false,
    })
    const waitingDisplay = getTaskStatusDisplay({
      taskStatus: 'waiting_approval',
      working: false,
      taskPolling: false,
      taskStopping: false,
      hasActiveTurn: false,
    })
    const completedDisplay = getTaskStatusDisplay({
      taskStatus: 'completed',
      working: false,
      taskPolling: false,
      taskStopping: false,
      hasActiveTurn: false,
    })
    const stoppedDisplay = getTaskStatusDisplay({
      taskStatus: 'stopped',
      working: false,
      taskPolling: false,
      taskStopping: false,
      hasActiveTurn: false,
    })

    assert.equal(runningDisplay?.pillLabel, '生成中')
    assert.equal(waitingDisplay?.pillLabel, '等待审批')
    assert.equal(completedDisplay?.pillLabel, '任务已完成')
    assert.equal(stoppedDisplay?.pillLabel, '任务已中止')
    assert.notEqual(completedDisplay?.tone, stoppedDisplay?.tone)
    assert.doesNotMatch(stoppedDisplay?.bannerDetail ?? '', /看房预约/)
    assert.match(stoppedDisplay?.bannerDetail ?? '', /工作区变更/)

    const stoppingDisplay = getTaskStatusDisplay({
      taskStatus: 'waiting_approval',
      working: false,
      taskPolling: false,
      taskStopping: true,
      hasActiveTurn: false,
    })
    assert.doesNotMatch(stoppingDisplay?.bannerDetail ?? '', /看房预约/)
    assert.match(stoppingDisplay?.bannerDetail ?? '', /工作区变更/)
  })

  it('parses failed pending_action from turn trace', () => {
    const failedAction = makeViewingAction('act-fail', '西湖一居', {
      status: 'failed',
      result: { code: 'viewing_overlap', message: '时段重叠' },
    })
    const turn = makeTurn({
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: failedAction },
      },
    })
    const parsed = extractPendingAction(turn)
    assert.equal(parsed?.status, 'failed')
    assert.deepEqual(parsed?.result, {
      code: 'viewing_overlap',
      message: '时段重叠',
    })
  })
})

describe('AgentSessionEngine #36 in-turn approval resumption', () => {
  it('runs sequential approve A -> reject B -> approve C via session polling, pauses ordinary send, and completes cleanly', async () => {
    const actA = makeViewingAction('act-a', '西湖一居')
    const actB = makeViewingAction('act-b', '滨江开间')
    const actC = makeViewingAction('act-c', '余杭两居')
    const approvedA: PendingAction = {
      ...actA,
      status: 'approved',
      resolved_at: '2026-12-12T08:01:00Z',
      result: {
        operation: 'create',
        listing_id: 'l-a',
        appointment_id: 'apt-a',
      },
    }
    const rejectedB: PendingAction = {
      ...actB,
      status: 'rejected',
      resolved_at: '2026-12-12T08:02:00Z',
      result: null,
    }
    const approvedC: PendingAction = {
      ...actC,
      status: 'approved',
      resolved_at: '2026-12-12T08:03:00Z',
      result: {
        operation: 'create',
        listing_id: 'l-c',
        appointment_id: 'apt-c',
      },
    }

    const turn1 = makeTurn({
      id: 1,
      text: '安排三套看房：西湖一居、滨江开间、余杭两居',
      reply: '先确认第一套西湖一居。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actA },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      reply: '西湖一居已预约，请确认第二套滨江开间。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actB },
      },
    })
    const turn3 = makeTurn({
      id: 3,
      text: '',
      reply: '已跳过滨江开间，请确认第三套余杭两居。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actC },
      },
    })
    const turn4 = makeTurn({
      id: 4,
      text: '',
      reply: '全部完成：西湖一居、余杭两居已预约，滨江开间已拒绝。',
      trace: {
        tool: 'direct_reply',
        status: 'ok',
        arguments: {},
        result: {},
      },
    })

    let phase = 0
    let streamCalls = 0
    const sessionForPhase = (): AgentSession => {
      if (phase === 0) {
        return makeSession({
          turns: [turn1],
          pending_action: actA,
          task: {
            id: TASK_1,
            status: 'waiting_approval',
            pending_action_id: actA.id,
          },
        })
      }
      if (phase === 1) {
        return makeSession({
          turns: [turn1],
          pending_action: null,
          resolved_actions: [approvedA],
          task: { id: TASK_1, status: 'running', pending_action_id: null },
        })
      }
      if (phase === 2) {
        return makeSession({
          turns: [turn1, turn2],
          pending_action: actB,
          resolved_actions: [approvedA],
          task: {
            id: TASK_1,
            status: 'waiting_approval',
            pending_action_id: actB.id,
          },
        })
      }
      if (phase === 3) {
        return makeSession({
          turns: [turn1, turn2],
          pending_action: null,
          resolved_actions: [approvedA, rejectedB],
          task: { id: TASK_1, status: 'running', pending_action_id: null },
        })
      }
      if (phase === 4) {
        return makeSession({
          turns: [turn1, turn2, turn3],
          pending_action: actC,
          resolved_actions: [approvedA, rejectedB],
          task: {
            id: TASK_1,
            status: 'waiting_approval',
            pending_action_id: actC.id,
          },
        })
      }
      if (phase === 5) {
        return makeSession({
          turns: [turn1, turn2, turn3],
          pending_action: null,
          resolved_actions: [approvedA, rejectedB, approvedC],
          task: { id: TASK_1, status: 'running', pending_action_id: null },
        })
      }
      return makeSession({
        turns: [turn1, turn2, turn3, turn4],
        pending_action: null,
        resolved_actions: [approvedA, rejectedB, approvedC],
        task: { id: TASK_1, status: 'completed', pending_action_id: null },
      })
    }

    const harness = createHarness({
      api: {
        approvePendingAction: async (_wsId, _sid, id) => {
          if (id === actA.id) {
            phase = 1
            return approvedA
          }
          phase = 5
          return approvedC
        },
        rejectPendingAction: async (_wsId, _sid, id) => {
          assert.equal(id, actB.id)
          phase = 3
          return rejectedB
        },
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => sessionForPhase(),
            streamTurn: async (req) => {
              streamCalls += 1
              return makeTurn({ id: 99, text: req.text, task_id: null })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.equal(
      harness.engine.getState().session?.task?.status,
      'waiting_approval',
    )

    // Ordinary send is disabled while waiting_approval.
    await harness.engine.send('插队发送')
    assert.equal(streamCalls, 0)

    // Approve A -> triggers session refresh (task running) -> starts polling.
    await harness.engine.resolveApproval(actA, 'approve')
    assert.equal(harness.engine.getState().taskPolling, true)
    assert.equal(
      harness.engine.getState().approvals.resolvedById[actA.id]?.status,
      'approved',
    )
    assert.equal(harness.sideEffects.length, 1)

    // Ordinary send remains blocked during running/polling.
    await harness.engine.send('续跑中发消息')
    assert.equal(streamCalls, 0)

    // Poll advances to Turn 2 (continuation segment with text='') & Card B.
    phase = 2
    await harness.timers.advanceBy(100)
    let state = harness.engine.getState()
    assert.equal(state.taskPolling, false)
    assert.equal(state.session?.turns.length, 2)
    assert.equal(isTaskContinuationTurn(state.session?.turns[1]), true)
    assert.equal(state.session?.pending_action?.id, actB.id)

    // Reject B -> refreshes session (running) -> polls -> Turn 3 & Card C.
    await harness.engine.resolveApproval(actB, 'reject')
    assert.equal(harness.engine.getState().taskPolling, true)
    assert.equal(
      harness.engine.getState().approvals.resolvedById[actB.id]?.status,
      'rejected',
    )

    phase = 4
    await harness.timers.advanceBy(100)
    state = harness.engine.getState()
    assert.equal(state.taskPolling, false)
    assert.equal(state.session?.pending_action?.id, actC.id)
    assert.equal(state.session?.turns.length, 3)

    // Approve C -> polls -> Turn 4 final summary & completed.
    await harness.engine.resolveApproval(actC, 'approve')
    assert.equal(harness.engine.getState().taskPolling, true)

    phase = 6
    await harness.timers.advanceBy(100)
    state = harness.engine.getState()
    assert.equal(state.taskPolling, false)
    assert.equal(state.session?.task?.status, 'completed')
    assert.equal(state.session?.turns.length, 4)
    assert.deepEqual(
      state.session?.turns.map((t) => t.text),
      ['安排三套看房：西湖一居、滨江开间、余杭两居', '', '', ''],
    )

    // Sending is re-enabled after completion.
    await harness.engine.send('再帮我查一下合同押金条款')
    assert.equal(streamCalls, 1)
  })

  it('stops task while waiting_approval, expires pending C while preserving approved A, and distinguishes stopped state', async () => {
    const actA = makeViewingAction('act-a', '西湖一居')
    const actC = makeViewingAction('act-c', '余杭两居')
    const approvedA: PendingAction = { ...actA, status: 'approved' }
    const expiredC: PendingAction = { ...actC, status: 'expired' }
    const turn1 = makeTurn({
      id: 1,
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actA },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actC },
      },
    })

    let stopCalledWith = ''
    const harness = createHarness({
      api: {
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () =>
              makeSession({
                turns: [turn1, turn2],
                pending_action: actC,
                resolved_actions: [approvedA],
                task: {
                  id: TASK_1,
                  status: 'waiting_approval',
                  pending_action_id: actC.id,
                },
              }),
            stopTask: async (taskId) => {
              stopCalledWith = taskId
              return makeSession({
                turns: [
                  turn1,
                  turn2,
                  makeTurn({
                    id: 3,
                    text: '',
                    reply: '已中止本轮任务：西湖一居预约保留，余杭两居未办理。',
                    trace: {
                      tool: 'direct_reply',
                      status: 'ok',
                      arguments: {},
                      result: {},
                    },
                  }),
                ],
                pending_action: null,
                resolved_actions: [approvedA, expiredC],
                task: {
                  id: taskId,
                  status: 'stopped',
                  pending_action_id: null,
                },
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const stopped = await harness.engine.stopTask()

    assert.equal(stopCalledWith, TASK_1)
    assert.equal(stopped?.task?.status, 'stopped')
    const state = harness.engine.getState()
    assert.equal(state.session?.task?.status, 'stopped')
    assert.equal(state.session?.pending_action, null)
    assert.equal(
      resolveEffectivePendingAction(
        actA,
        state.session?.pending_action,
        state.approvals.resolvedById,
      )?.status,
      'approved',
    )
    assert.equal(
      resolveEffectivePendingAction(
        actC,
        state.session?.pending_action,
        state.approvals.resolvedById,
      )?.status,
      'expired',
    )
  })

  it('surfaces stop pending confirmation on disconnect and clears it after refreshSession reconciles server state', async () => {
    const actC = makeViewingAction('act-c', '余杭两居')
    const expiredC: PendingAction = { ...actC, status: 'expired' }
    let stoppedOnServer = false

    const harness = createHarness({
      api: {
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () =>
              makeSession({
                pending_action: stoppedOnServer ? null : actC,
                resolved_actions: stoppedOnServer ? [expiredC] : [],
                task: {
                  id: TASK_1,
                  status: stoppedOnServer ? 'stopped' : 'waiting_approval',
                  pending_action_id: stoppedOnServer ? null : actC.id,
                },
              }),
            stopTask: async () => {
              stoppedOnServer = true
              throw new Error('Failed to fetch')
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const res = await harness.engine.stopTask()
    assert.equal(res, null)
    assert.equal(harness.engine.getState().taskStopPendingConfirmation, true)
    assert.match(harness.engine.getState().taskStopNotice, /中止待确认/)

    await harness.engine.refreshSession()
    const reconciled = harness.engine.getState()
    assert.equal(reconciled.taskStopPendingConfirmation, false)
    assert.equal(reconciled.session?.task?.status, 'stopped')
    assert.equal(reconciled.approvals.resolvedById[actC.id]?.status, 'expired')
  })

  it('handles HTTP 200 failed approval in-place and continues polling for backend follow-up', async () => {
    const actA = makeViewingAction('act-a', '西湖一居')
    const failedA: PendingAction = {
      ...actA,
      status: 'failed',
      resolved_at: '2026-12-12T08:05:00Z',
      result: {
        code: 'viewing_overlap',
        message: '该时段与已有预约冲突，未写入日程。',
      },
    }
    const turn1 = makeTurn({
      id: 1,
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actA },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      reply: '西湖一居因时段冲突未能预约，其余事项已汇总。',
      trace: { tool: 'direct_reply', status: 'ok', arguments: {}, result: {} },
    })

    let phase = 0
    const harness = createHarness({
      api: {
        approvePendingAction: async () => {
          phase = 1
          return failedA
        },
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => {
              if (phase === 0) {
                return makeSession({
                  turns: [turn1],
                  pending_action: actA,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: actA.id,
                  },
                })
              }
              if (phase === 1) {
                return makeSession({
                  turns: [turn1],
                  pending_action: null,
                  resolved_actions: [failedA],
                  task: {
                    id: TASK_1,
                    status: 'running',
                    pending_action_id: null,
                  },
                })
              }
              return makeSession({
                turns: [turn1, turn2],
                pending_action: null,
                resolved_actions: [failedA],
                task: {
                  id: TASK_1,
                  status: 'completed',
                  pending_action_id: null,
                },
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    const updated = await harness.engine.resolveApproval(actA, 'approve')
    assert.equal(updated?.status, 'failed')
    assert.deepEqual(harness.sideEffects, [])
    assert.equal(
      harness.engine.getState().approvals.resolvedById[actA.id]?.status,
      'failed',
    )
    assert.equal(harness.engine.getState().taskPolling, true)

    phase = 2
    await harness.timers.advanceBy(100)
    assert.equal(harness.engine.getState().taskPolling, false)
    assert.equal(harness.engine.getState().session?.task?.status, 'completed')
    assert.equal(harness.engine.getState().session?.turns.length, 2)
  })

  it('reconciles dual-window opposite decision 409 by syncing actual server result and resuming polling', async () => {
    const actA = makeViewingAction('act-a', '西湖一居')
    const actB = makeViewingAction('act-b', '滨江开间')
    const approvedInWindow1: PendingAction = {
      ...actA,
      status: 'approved',
      resolved_at: '2026-12-12T08:01:00Z',
      result: {
        operation: 'create',
        listing_id: 'l-a',
        appointment_id: 'apt-a',
      },
    }
    const turn1 = makeTurn({
      id: 1,
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actA },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      reply: '请确认滨江开间。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actB },
      },
    })

    let phase = 0
    const harness = createHarness({
      api: {
        rejectPendingAction: async () => {
          phase = 1
          throw new ApiError(
            '该待审批操作已被批准，不能再拒绝。',
            409,
            undefined,
            'action_already_approved',
          )
        },
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => {
              if (phase === 0) {
                return makeSession({
                  turns: [turn1],
                  pending_action: actA,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: actA.id,
                  },
                })
              }
              if (phase === 1) {
                return makeSession({
                  turns: [turn1],
                  pending_action: null,
                  resolved_actions: [approvedInWindow1],
                  task: {
                    id: TASK_1,
                    status: 'running',
                    pending_action_id: null,
                  },
                })
              }
              return makeSession({
                turns: [turn1, turn2],
                pending_action: actB,
                resolved_actions: [approvedInWindow1],
                task: {
                  id: TASK_1,
                  status: 'waiting_approval',
                  pending_action_id: actB.id,
                },
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    // Window 2 submits opposite decision (reject) after Window 1 approved.
    const result = await harness.engine.resolveApproval(actA, 'reject')
    assert.equal(result, null)

    const afterConflict = harness.engine.getState()
    // Card A updates in-place to actual server status ('approved'), while showing the conflict reason.
    assert.equal(
      afterConflict.approvals.resolvedById[actA.id]?.status,
      'approved',
    )
    assert.equal(
      afterConflict.approvals.errorById[actA.id],
      '该待审批操作已被批准，不能再拒绝。',
    )
    assert.equal(afterConflict.taskPolling, true)
    assert.equal(harness.sideEffects.length, 1)
    assert.equal(harness.sideEffects[0].refreshWorkspace, true)

    // Window 2 continues polling and picks up Card B.
    phase = 2
    await harness.timers.advanceBy(100)
    assert.equal(harness.engine.getState().taskPolling, false)
    assert.equal(harness.engine.getState().session?.pending_action?.id, actB.id)
  })

  it('stops polling when switching sessions and automatically resumes polling on return/reload', async () => {
    const actB = makeViewingAction('act-b', '滨江开间')
    const turn1 = makeTurn({ id: 1 })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      reply: '请确认滨江开间。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actB },
      },
    })

    let sessionATask: AgentTask = {
      id: TASK_1,
      status: 'running',
      pending_action_id: null,
    }
    let sessionATurns: Turn[] = [turn1]
    let sessionAPending: PendingAction | null = null

    const harness = createHarness({
      api: {
        fetchWorkspaceSessions: async () => [
          makeSummary({ id: SESSION_A }),
          makeSummary({ id: SESSION_B, title: '另一会话' }),
        ],
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => {
              if (sid === SESSION_A) {
                return makeSession({
                  id: SESSION_A,
                  turns: sessionATurns,
                  pending_action: sessionAPending,
                  task: sessionATask,
                })
              }
              return makeSession({
                id: SESSION_B,
                title: '另一会话',
                turns: [],
                task: null,
              })
            },
          }),
      },
    })

    // Initial load (simulates refresh during running continuation with active_request=null) -> mounts polling.
    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.equal(harness.engine.getState().taskPolling, true)
    assert.equal(harness.timers.pendingCount(), 1)

    // Switch to Session B -> stops polling cleanly.
    await harness.engine.selectSession('ws-1', SESSION_B)
    assert.equal(harness.engine.getState().activeSessionId, SESSION_B)
    assert.equal(harness.engine.getState().taskPolling, false)
    assert.equal(harness.timers.pendingCount(), 0)

    // Return to Session A while still running -> resumes polling and picks up Card B.
    await harness.engine.selectSession('ws-1', SESSION_A)
    assert.equal(harness.engine.getState().taskPolling, true)

    sessionATask = {
      id: TASK_1,
      status: 'waiting_approval',
      pending_action_id: actB.id,
    }
    sessionATurns = [turn1, turn2]
    sessionAPending = actB

    await harness.timers.advanceBy(100)
    const back = harness.engine.getState()
    assert.equal(back.taskPolling, false)
    assert.equal(back.session?.task?.status, 'waiting_approval')
    assert.equal(back.session?.pending_action?.id, actB.id)
    assert.equal(back.session?.turns.length, 2)
  })
})

describe('AgentSessionEngine #38 cross-type write tasks and snapshot fallback visibility', () => {
  it('recovers the actual approval and snapshot warning after a rejection conflict and a missed refresh', async () => {
    const save = makeViewingAction('save', 'A', {
      tool: 'save_external_candidate',
    })
    const view = makeViewingAction('view', 'A')
    let rejections = 0
    let missedRefresh = false
    const harness = createHarness({
      api: {
        rejectPendingAction: async () => {
          rejections++
          throw new ApiError('该操作已批准', 409)
        },
        createWorkspaceTransport: (ws, sid) =>
          createTransport(sid, ws, {
            readSession: async () => {
              if (rejections && !missedRefresh) {
                missedRefresh = true
                throw new Error('offline')
              }
              const current = rejections ? view : save
              return makeSession({
                turns: rejections
                  ? [
                      makeTurn({
                        id: 2,
                        text: '',
                        reply:
                          'A 按 2026-12-07 查询快照保存，实时核验未命中，联系前请先核实在租状态。',
                      }),
                    ]
                  : [],
                pending_action: current,
                resolved_actions: rejections
                  ? [{ ...save, status: 'approved' }]
                  : [],
                task: {
                  id: TASK_1,
                  status: 'waiting_approval',
                  pending_action_id: current.id,
                },
              })
            },
          }),
      },
    })
    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.resolveApproval(save, 'reject')
    await harness.timers.advanceBy(100)
    const state = harness.engine.getState()
    assert.equal(state.approvals.resolvedById[save.id]?.status, 'approved')
    assert.equal(state.session?.pending_action?.id, view.id)
    assert.match(
      state.answerAnnouncement,
      /2026-12-07.*实时核验未命中.*联系前请先核实在租状态/,
    )
    assert.equal(rejections, 1)
    assert.equal(harness.sideEffects.length, 1)
  })
  it('only submits the current decision when rejecting import, memory and viewing in sequence', async () => {
    const actions = [
      makeViewingAction('import', 'A', {
        tool: 'import_listing',
        title: '补录房源',
        summary: '补录 A',
        preview: { 标题: 'A' },
      }),
      makeViewingAction('memory', 'B', {
        tool: 'record_workspace_memory',
        title: '记录决策记忆',
        summary: '记住偏好',
        preview: { 内容: '优先安静' },
      }),
      makeViewingAction('view', 'B'),
    ]
    const decisions: string[] = []
    const resolved: PendingAction[] = []
    const harness = createHarness({
      api: {
        rejectPendingAction: async (_ws, _sid, id) => {
          decisions.push(id)
          const result: PendingAction = {
            ...actions[resolved.length],
            status: 'rejected',
          }
          resolved.push(result)
          return result
        },
        createWorkspaceTransport: (ws, sid) =>
          createTransport(sid, ws, {
            readSession: async () => {
              const current = actions[resolved.length]
              return makeSession({
                pending_action: current ?? null,
                resolved_actions: [...resolved],
                task: {
                  id: TASK_1,
                  status: current ? 'waiting_approval' : 'completed',
                  pending_action_id: current?.id ?? null,
                },
              })
            },
          }),
      },
    })
    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.resolveApproval(actions[2], 'reject')
    assert.deepEqual(decisions, [])
    for (const action of actions) {
      assert.equal(
        harness.engine.getState().session?.pending_action?.id,
        action.id,
      )
      await harness.engine.resolveApproval(action, 'reject')
      await harness.engine.resolveApproval(action, 'reject')
    }
    assert.deepEqual(decisions, ['import', 'memory', 'view'])
    assert.equal(harness.engine.getState().session?.task?.status, 'completed')
    assert.deepEqual(harness.sideEffects, [])
  })

  it('recovers a missed session refresh after saving without resubmitting or creating an unrequested viewing', async () => {
    const save = makeViewingAction('save-only', 'A', {
      tool: 'save_external_candidate',
      title: '保存平台房源',
      summary: '只保存 A',
      preview: { 房源: 'A' },
    })
    const approved: PendingAction = { ...save, status: 'approved' }
    let writes = 0
    let disconnected = true
    const harness = createHarness({
      api: {
        approvePendingAction: async () => {
          writes++
          return approved
        },
        createWorkspaceTransport: (ws, sid) =>
          createTransport(sid, ws, {
            readSession: async () => {
              if (!writes)
                return makeSession({
                  pending_action: save,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: save.id,
                  },
                })
              if (disconnected) {
                disconnected = false
                throw new Error('offline')
              }
              return makeSession({
                resolved_actions: [approved],
                task: {
                  id: TASK_1,
                  status: 'completed',
                  pending_action_id: null,
                },
                turns: [makeTurn({ text: '只保存 A', reply: '已保存 A' })],
              })
            },
          }),
      },
    })
    await harness.engine.loadWorkspaceThreads('ws-1')
    await harness.engine.resolveApproval(save, 'approve')
    await harness.timers.advanceBy(100)
    const { session } = harness.engine.getState()
    assert.equal(session?.task?.status, 'completed')
    assert.equal(session?.pending_action, null)
    assert.equal(writes, 1)
    assert.equal(harness.sideEffects.length, 1)
  })

  it('chains save_external_candidate (snapshot fallback) -> manage_viewing A -> manage_viewing B with in-place updates and distinct side effects', async () => {
    const snapshotWarning =
      '按 2026-12-07 查询快照保存，实时核验未命中，在租状态待核实，联系前请先核实在租状态。'
    const actSaveA: PendingAction = {
      id: 'act-save-a',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存平台房源到候选',
      summary: '将《绿城桂语听澜一居》保存到当前工作区候选列表',
      preview: {
        房源: '绿城桂语听澜一居',
        城市: '杭州',
        月租: 3600,
        平台: '贝壳找房',
      },
      status: 'pending',
      created_at: '2026-12-12T08:00:00Z',
    }
    const approvedSaveA: PendingAction = {
      ...actSaveA,
      status: 'approved',
      resolved_at: '2026-12-12T08:01:00Z',
      result: {
        listing_id: 'listing-a',
        listing_ids: ['listing-a'],
        saved_count: 1,
        snapshot_fallback_ids: ['listing-a'],
        listings: [
          {
            id: 'listing-a',
            title: '绿城桂语听澜一居',
            snapshot_date: '2026-12-07',
            external_source: {
              provider: 'beike',
              reference: 'ref-a',
              queried_at: '2026-12-07T04:53:56Z',
              snapshot_fallback: true,
            },
          },
        ],
      },
    }
    const actViewA = makeViewingAction('act-view-a', '绿城桂语听澜一居', {
      preview: {
        操作类型: '新建',
        房源: '绿城桂语听澜一居',
        新时段: '2035-06-05（周二）09:00–09:30',
        路程缓冲: '30 分钟',
        时间影响: '在本地日程新增该时段。不会联系房东或中介。',
        在租状态: snapshotWarning,
      },
    })
    const approvedViewA: PendingAction = {
      ...actViewA,
      status: 'approved',
      resolved_at: '2026-12-12T08:02:00Z',
      result: {
        operation: 'create',
        listing_id: 'listing-a',
        appointment_id: 'apt-a',
      },
    }
    const actViewB = makeViewingAction('act-view-b', '滨江星光一居', {
      preview: {
        操作类型: '新建',
        房源: '滨江星光一居',
        新时段: '2035-06-05（周二）10:00–10:30',
        路程缓冲: '30 分钟',
        时间影响: '新增本地看房时段，已预留 30 分钟路程缓冲。',
      },
    })
    const approvedViewB: PendingAction = {
      ...actViewB,
      status: 'approved',
      resolved_at: '2026-12-12T08:03:00Z',
      result: {
        operation: 'create',
        listing_id: 'listing-b',
        appointment_id: 'apt-b',
      },
    }

    const turn1 = makeTurn({
      id: 1,
      text: '保存绿城桂语听澜一居后约看，同时安排已有的滨江星光一居',
      reply: '先请批准保存绿城桂语听澜一居，保存后再依次提请看房预约。',
      trace: {
        tool: 'save_external_candidate',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actSaveA },
      },
    })
    const turn2 = makeTurn({
      id: 2,
      text: '',
      reply: '绿城桂语听澜一居，请核对后批准看房预约。\n\n' + snapshotWarning,
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actViewA },
      },
    })
    const turn3 = makeTurn({
      id: 3,
      text: '',
      reply: '已为绿城桂语听澜一居加入本地日程，请继续批准滨江星光一居。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: actViewB },
      },
    })
    const turn4 = makeTurn({
      id: 4,
      text: '',
      reply: '本轮任务已完成：两套房源均已加入本地看房日程。',
      trace: {
        tool: 'direct_reply',
        status: 'ok',
        arguments: {},
        result: {},
      },
    })

    let phase = 0
    const harness = createHarness({
      api: {
        approvePendingAction: async (_wsId, _sid, id) => {
          if (id === actSaveA.id) {
            phase = 1
            return approvedSaveA
          }
          if (id === actViewA.id) {
            phase = 3
            return approvedViewA
          }
          phase = 5
          return approvedViewB
        },
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => {
              if (phase === 0) {
                return makeSession({
                  turns: [turn1],
                  pending_action: actSaveA,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: actSaveA.id,
                  },
                })
              }
              if (phase === 1) {
                return makeSession({
                  turns: [turn1],
                  pending_action: null,
                  resolved_actions: [approvedSaveA],
                  task: {
                    id: TASK_1,
                    status: 'running',
                    pending_action_id: null,
                  },
                })
              }
              if (phase === 2) {
                return makeSession({
                  turns: [turn1, turn2],
                  pending_action: actViewA,
                  resolved_actions: [approvedSaveA],
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: actViewA.id,
                  },
                })
              }
              if (phase === 3) {
                return makeSession({
                  turns: [turn1, turn2],
                  pending_action: null,
                  resolved_actions: [approvedSaveA, approvedViewA],
                  task: {
                    id: TASK_1,
                    status: 'running',
                    pending_action_id: null,
                  },
                })
              }
              if (phase === 4) {
                return makeSession({
                  turns: [turn1, turn2, turn3],
                  pending_action: actViewB,
                  resolved_actions: [approvedSaveA, approvedViewA],
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: actViewB.id,
                  },
                })
              }
              if (phase === 5) {
                return makeSession({
                  turns: [turn1, turn2, turn3],
                  pending_action: null,
                  resolved_actions: [
                    approvedSaveA,
                    approvedViewA,
                    approvedViewB,
                  ],
                  task: {
                    id: TASK_1,
                    status: 'running',
                    pending_action_id: null,
                  },
                })
              }
              return makeSession({
                turns: [turn1, turn2, turn3, turn4],
                pending_action: null,
                resolved_actions: [approvedSaveA, approvedViewA, approvedViewB],
                task: {
                  id: TASK_1,
                  status: 'completed',
                  pending_action_id: null,
                },
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')
    assert.equal(
      harness.engine.getState().session?.pending_action?.tool,
      'save_external_candidate',
    )

    // 1. Approve Save A -> in-place update + listings/memories refresh + snapshot fallback disclosure + auto-resume polling.
    await harness.engine.resolveApproval(actSaveA, 'approve')
    assert.deepEqual(harness.sideEffects, [
      { refreshListings: true, refreshWorkspace: false, refreshMemories: true },
    ])
    const resolvedSaveA = resolveEffectivePendingAction(
      actSaveA,
      harness.engine.getState().session?.pending_action,
      harness.engine.getState().approvals.resolvedById,
    )
    assert.equal(resolvedSaveA?.status, 'approved')
    const saveFallbacks = extractApprovedSnapshotFallbacks(resolvedSaveA)
    assert.equal(saveFallbacks.length, 1)
    assert.equal(saveFallbacks[0]?.snapshotDate, '2026-12-07')
    assert.equal(harness.engine.getState().taskPolling, true)

    // 2. Auto-resume delivers Viewing A card with pre-approval availability warning and impact text.
    phase = 2
    await harness.timers.advanceBy(100)
    const stateAtViewA = harness.engine.getState()
    assert.equal(stateAtViewA.taskPolling, false)
    assert.match(
      stateAtViewA.answerAnnouncement,
      /2026-12-07.*实时核验未命中.*联系前请先核实在租状态/,
    )
    assert.equal(
      stateAtViewA.session?.turns.at(-1)?.reply,
      stateAtViewA.answerAnnouncement,
    )
    assert.equal(stateAtViewA.session?.pending_action?.id, actViewA.id)
    const viewAPreview = buildApprovalPreviewView(
      stateAtViewA.session?.pending_action?.preview,
    )
    assert.equal(viewAPreview.availabilityWarning, snapshotWarning)
    assert.equal(
      viewAPreview.impactRow?.text,
      '在本地日程新增该时段。不会联系房东或中介。',
    )

    // 3. Approve Viewing A directly (no extra confirmation step) -> workspace refresh + warning preserved on card.
    await harness.engine.resolveApproval(actViewA, 'approve')
    assert.deepEqual(harness.sideEffects.at(-1), {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: false,
    })
    const resolvedViewA = resolveEffectivePendingAction(
      actViewA,
      harness.engine.getState().session?.pending_action,
      harness.engine.getState().approvals.resolvedById,
    )
    assert.equal(resolvedViewA?.status, 'approved')
    assert.equal(
      buildApprovalPreviewView(resolvedViewA?.preview).availabilityWarning,
      snapshotWarning,
    )

    // 4. Auto-resume delivers Viewing B -> Approve Viewing B -> task completes.
    phase = 4
    await harness.timers.advanceBy(100)
    assert.equal(
      harness.engine.getState().session?.pending_action?.id,
      actViewB.id,
    )
    await harness.engine.resolveApproval(actViewB, 'approve')
    phase = 6
    await harness.timers.advanceBy(100)
    const finalState = harness.engine.getState()
    assert.equal(finalState.session?.task?.status, 'completed')
    assert.equal(finalState.session?.turns.length, 4)
    assert.equal(finalState.session?.pending_action, null)
  })

  it('rejects save A, skips dependent viewing A, continues to independent viewing B, and preserves all five write side-effect profiles', async () => {
    const actSaveA: PendingAction = {
      id: 'act-save-reject',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'save_external_candidate',
      title: '保存平台房源到候选',
      summary: '保存 A',
      preview: { 房源: '房源 A' },
      status: 'pending',
      created_at: '2026-12-12T08:00:00Z',
    }
    const rejectedSaveA: PendingAction = {
      ...actSaveA,
      status: 'rejected',
      resolved_at: '2026-12-12T08:01:00Z',
      result: null,
    }
    const actPref: PendingAction = {
      id: 'act-pref',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'update_workspace_preferences',
      title: '更新工作区找房偏好',
      summary: '更新预算上限',
      preview: { 月租上限: 5000 },
      status: 'pending',
      created_at: '2026-12-12T08:02:00Z',
    }
    const approvedPref: PendingAction = {
      ...actPref,
      status: 'approved',
      resolved_at: '2026-12-12T08:03:00Z',
      result: { max_monthly_rent_cny: 5000 },
    }
    const actMemory: PendingAction = {
      id: 'act-memory',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'record_workspace_memory',
      title: '记录工作区决策记忆',
      summary: '记住不要一楼',
      preview: { 内容: '不要一楼', 类别: 'dealbreaker', 置顶: true },
      status: 'pending',
      created_at: '2026-12-12T08:04:00Z',
    }
    const approvedMemory: PendingAction = {
      ...actMemory,
      status: 'approved',
      resolved_at: '2026-12-12T08:05:00Z',
      result: { memory: { id: 'mem-1', content: '不要一楼' } },
    }
    const actImport: PendingAction = {
      id: 'act-import',
      session_id: SESSION_A,
      workspace_id: 'ws-1',
      tool: 'import_listing',
      title: '补录房源到候选',
      summary: '补录房源 C',
      preview: { 标题: '房源 C', 城市: '杭州', 月租: 4100 },
      status: 'pending',
      created_at: '2026-12-12T08:06:00Z',
    }
    const approvedImport: PendingAction = {
      ...actImport,
      status: 'approved',
      resolved_at: '2026-12-12T08:07:00Z',
      result: { listing_id: 'listing-c' },
    }
    const actRescheduleB = makeViewingAction('act-reschedule-b', '房源 B', {
      title: '改期看房预约',
      preview: {
        操作类型: '改期',
        房源: '房源 B',
        原时段: '2035-06-05（周二）09:00–09:30',
        新时段: '2035-06-06（周三）14:00–14:30',
        路程缓冲: '30 分钟',
        时间影响: '改期至新时段，原时段释放，其余预约保留。',
      },
    })
    const approvedRescheduleB: PendingAction = {
      ...actRescheduleB,
      status: 'approved',
      resolved_at: '2026-12-12T08:08:00Z',
      result: {
        operation: 'reschedule',
        listing_id: 'listing-b',
        appointment_id: 'apt-b',
      },
    }

    const proposals = [actSaveA, actPref, actMemory, actImport, actRescheduleB]
    const outcomes = [
      rejectedSaveA,
      approvedPref,
      approvedMemory,
      approvedImport,
      approvedRescheduleB,
    ]
    const turns = proposals.map((action, index) =>
      makeTurn({
        id: index + 1,
        text:
          index === 0
            ? '保存 A 后约看，更新预算再搜索，记录偏好、补录 C 并改期 B'
            : '',
        reply:
          index === 1
            ? '已跳过房源 A 的约看，请确认更新找房条件。'
            : action.summary,
        trace: {
          tool: action.tool,
          status: 'needs_input',
          arguments: {},
          result: { pending_action: action },
        },
      }),
    )
    turns.push(
      makeTurn({
        id: 6,
        text: '',
        reply: '房源 A 已拒绝保存并跳过约看，房源 B 已改期。',
        trace: {
          tool: 'direct_reply',
          status: 'ok',
          arguments: {},
          result: {},
        },
      }),
    )

    let stage = 0
    const decide = (id: string, status: 'rejected' | 'approved') => {
      const outcome = outcomes[stage]
      assert.equal(id, outcome.id)
      assert.equal(status, outcome.status)
      stage++
      return outcome
    }
    const harness = createHarness({
      api: {
        rejectPendingAction: async (_ws, _sid, id) => decide(id, 'rejected'),
        approvePendingAction: async (_ws, _sid, id) => decide(id, 'approved'),
        createWorkspaceTransport: (wsId, sid) =>
          createTransport(sid, wsId, {
            readSession: async () => {
              const pending = proposals[stage]
              return makeSession({
                turns: turns.slice(0, stage + 1),
                facts: {
                  city: '杭州',
                  lease_months: 12,
                  max_monthly_rent_cny: stage >= 2 ? 5000 : 4500,
                },
                pending_action: pending ?? null,
                resolved_actions: outcomes.slice(0, stage),
                task: {
                  id: TASK_1,
                  status: pending ? 'waiting_approval' : 'completed',
                  pending_action_id: pending?.id ?? null,
                },
              })
            },
          }),
      },
    })

    await harness.engine.loadWorkspaceThreads('ws-1')

    // Reject Save A -> no side effects, advances directly to preferences card (skipping A's viewing).
    await harness.engine.resolveApproval(actSaveA, 'reject')
    assert.deepEqual(harness.sideEffects, [])
    assert.equal(
      harness.engine.getState().session?.pending_action?.id,
      actPref.id,
    )

    assert.match(
      harness.engine.getState().answerAnnouncement,
      /跳过房源 A 的约看/,
    )
    assert.equal(
      harness.engine.getState().session?.facts.max_monthly_rent_cny,
      4500,
    )
    // Approve preferences -> refreshWorkspace + refreshMemories.
    await harness.engine.resolveApproval(actPref, 'approve')
    assert.deepEqual(harness.sideEffects.at(-1), {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: true,
    })

    assert.equal(
      harness.engine.getState().session?.facts.max_monthly_rent_cny,
      5000,
    )
    // Approve memory -> refreshMemories only.
    await harness.engine.resolveApproval(actMemory, 'approve')
    assert.deepEqual(harness.sideEffects.at(-1), {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: true,
    })

    // Approve import -> refreshListings + refreshMemories.
    await harness.engine.resolveApproval(actImport, 'approve')
    assert.deepEqual(harness.sideEffects.at(-1), {
      refreshListings: true,
      refreshWorkspace: false,
      refreshMemories: true,
    })

    // Verify reschedule card exposes side-by-side slot comparison before approval.
    const reschedulePreview = buildApprovalPreviewView(
      harness.engine.getState().session?.pending_action?.preview,
    )
    assert.equal(
      reschedulePreview.slotComparison?.originalText,
      '2035-06-05（周二）09:00–09:30',
    )
    assert.equal(
      reschedulePreview.slotComparison?.nextText,
      '2035-06-06（周三）14:00–14:30',
    )

    // Approve viewing reschedule -> refreshWorkspace only, task completes.
    await harness.engine.resolveApproval(actRescheduleB, 'approve')
    assert.deepEqual(harness.sideEffects.at(-1), {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: false,
    })
    assert.equal(harness.engine.getState().session?.task?.status, 'completed')
  })
})

it('locks a disconnected approval until the server confirms the viewing once (#40)', async () => {
  const action = makeViewingAction('first', '西湖一居')
  let writes = 0
  let offline = false
  let latest = makeSession({
    pending_action: action,
    task: {
      id: TASK_1,
      status: 'waiting_approval',
      pending_action_id: action.id,
    },
  })
  const { engine, timers, sideEffects } = createHarness({
    api: {
      approvePendingAction: async () => {
        writes++
        offline = true
        throw new Error('offline')
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => {
            if (offline) throw new Error('offline')
            return latest
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  await engine.resolveApproval(action, 'approve')
  const state = engine.getState()
  assert.equal(
    getEffectiveTaskStatus(state.session, state.approvals.resolvedById),
    'verifying',
  )
  await engine.resolveApproval(action, 'approve')
  assert.equal(writes, 1)
  offline = false
  latest = makeSession({
    resolved_actions: [{ ...action, status: 'approved' }],
    task: { id: TASK_1, status: 'completed', pending_action_id: null },
  })
  await timers.advanceBy(100)
  await engine.refreshSession()
  assert.equal(
    engine.getState().approvals.resolvedById[action.id]?.status,
    'approved',
  )
  assert.equal(sideEffects.length, 1)
  assert.equal(engine.getState().taskPolling, false)
})

it('rechecks a lost stop receipt before accepting any further decision (#40)', async () => {
  const action = makeViewingAction('stop', '西湖一居')
  let stops = 0
  let writes = 0
  const { engine, timers } = createHarness({
    api: {
      approvePendingAction: async () => {
        writes++
        return { ...action, status: 'approved' }
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () =>
            stops
              ? makeSession({
                  task: {
                    id: TASK_1,
                    status: 'stopped',
                    pending_action_id: null,
                  },
                  resolved_actions: [{ ...action, status: 'expired' }],
                })
              : makeSession({
                  pending_action: action,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: action.id,
                  },
                }),
          stopTask: async () => {
            stops++
            throw new Error('lost receipt')
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  await engine.stopTask()
  await engine.stopTask()
  await engine.resolveApproval(action, 'approve')
  assert.equal(stops, 1)
  assert.equal(writes, 0)
  await timers.advanceBy(100)
  assert.equal(engine.getState().taskStopPendingConfirmation, false)
  assert.equal(engine.getState().session?.task?.status, 'stopped')
})

it('ignores late progress from before a stop, even across a new window refresh (#40)', async () => {
  const verifying = makeSession({
    task: { id: TASK_1, status: 'verifying', pending_action_id: 'a' },
  })
  let finish!: (session: AgentSession) => void
  const slow = new Promise<AgentSession>((resolve) => {
    finish = resolve
  })
  let delay = false
  const { engine, timers } = createHarness({
    api: {
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => (delay ? slow : verifying),
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  delay = true
  await timers.advanceBy(100)
  const focus = engine.refreshSession({ silent: true })
  await engine.stopTask()
  finish(verifying)
  await focus
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(engine.getState().taskPolling, false)
})

it('reopens a stopped task without replaying a saved request or polling (#40)', async () => {
  const storage = createMemoryStorage()
  storage.persistActiveTurn(SESSION_A, {
    request_id: REQ_1,
    text: '安排看房',
    tool: null,
  })
  let streams = 0
  const { engine, timers } = createHarness({
    storage,
    api: {
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () =>
            makeSession({
              task: { id: TASK_1, status: 'stopped', pending_action_id: null },
              turns: [makeTurn({ task_id: TASK_1, text: '安排看房' })],
            }),
          streamTurn: async () => {
            streams++
            return makeTurn()
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  assert.equal(streams, 0)
  assert.equal(timers.pendingCount(), 0)
  assert.equal(storage.readSavedTurn(SESSION_A), null)
})

it('follows a decision in a second window through verification to a new card only (#40)', async () => {
  const old = makeViewingAction('old', '西湖一居')
  const replacement = makeViewingAction('new', '西湖一居')
  let latest = makeSession({
    task: { id: TASK_1, status: 'waiting_approval', pending_action_id: old.id },
    pending_action: old,
  })
  let writes = 0
  const { engine, timers, sideEffects } = createHarness({
    api: {
      approvePendingAction: async () => {
        writes++
        return { ...old, status: 'approved' }
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, { readSession: async () => latest }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  latest = makeSession({
    task: { id: TASK_1, status: 'verifying', pending_action_id: old.id },
    resolved_actions: [{ ...old, status: 'verifying' }],
  })
  await timers.advanceBy(5000)
  assert.equal(engine.getState().session?.task?.status, 'verifying')
  await engine.resolveApproval(old, 'approve')
  latest = makeSession({
    task: {
      id: TASK_1,
      status: 'waiting_approval',
      pending_action_id: replacement.id,
    },
    pending_action: replacement,
    resolved_actions: [
      { ...old, status: 'failed', result: { code: 'approval_not_applied' } },
    ],
  })
  await timers.advanceBy(100)
  assert.equal(
    engine.getState().approvals.resolvedById[old.id]?.status,
    'failed',
  )
  assert.equal(engine.getState().session?.pending_action?.id, replacement.id)
  await engine.resolveApproval(old, 'approve')
  assert.equal(writes, 0)
  assert.deepEqual(sideEffects, [])
})

it('reconnects after prolonged outage and keeps an accepted stop locked until the original write settles (#40)', async () => {
  const action = makeViewingAction('writing', '西湖一居', {
    status: 'verifying',
  })
  let online = true
  let stops = 0
  let latest = makeSession({
    task: {
      id: TASK_1,
      status: 'verifying',
      pending_action_id: action.id,
      stop_requested: true,
    },
    resolved_actions: [action],
  })
  const { engine, timers, sideEffects } = createHarness({
    api: {
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => {
            if (!online) throw new Error('offline')
            return latest
          },
          stopTask: async () => {
            stops++
            return latest
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  online = false
  for (let i = 0; i < 21; i++) await timers.advanceBy(100)
  await engine.stopTask()
  assert.equal(stops, 0)
  assert.equal(engine.getState().session?.task?.stop_requested, true)
  online = true
  latest = makeSession({
    task: { id: TASK_1, status: 'stopped', pending_action_id: null },
    resolved_actions: [{ ...action, status: 'approved' }],
  })
  await engine.refreshSession({ silent: true })
  assert.equal(engine.getState().error, '')
  assert.equal(engine.getState().session?.task?.status, 'stopped')
  assert.equal(sideEffects.length, 1)
  assert.equal(timers.pendingCount(), 0)
})

it('keeps the confirmed stop when the approval refresh arrives last (#40)', async () => {
  const action = makeViewingAction('a', '西湖一居')
  const accepted = { ...action, status: 'verifying' as const }
  const verifying = makeSession({
    task: { id: TASK_1, status: 'verifying', pending_action_id: action.id },
    resolved_actions: [accepted],
  })
  let finish!: (session: AgentSession) => void
  const stale = new Promise<AgentSession>((resolve) => {
    finish = resolve
  })
  let reading!: () => void
  const started = new Promise<void>((resolve) => {
    reading = resolve
  })
  let approved = false
  const { engine } = createHarness({
    api: {
      approvePendingAction: async () => {
        approved = true
        return accepted
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => {
            if (approved) {
              reading()
              return stale
            }
            return makeSession({
              pending_action: action,
              task: {
                id: TASK_1,
                status: 'waiting_approval',
                pending_action_id: action.id,
              },
            })
          },
          stopTask: async () => ({
            ...verifying,
            task: { ...verifying.task!, stop_requested: true },
          }),
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  const approval = engine.resolveApproval(action, 'approve')
  await started
  await engine.stopTask()
  finish(verifying)
  await approval
  assert.equal(engine.getState().session?.task?.stop_requested, true)
})

it('blocks approval while reconciling a stop conflict with another window (#40)', async () => {
  const action = makeViewingAction('stop-conflict', '西湖一居')
  const waiting = makeSession({
    pending_action: action,
    task: {
      id: TASK_1,
      status: 'waiting_approval',
      pending_action_id: action.id,
    },
  })
  let writes = 0
  let stopping = false
  let reading!: () => void
  const started = new Promise<void>((resolve) => {
    reading = resolve
  })
  let finish!: (session: AgentSession) => void
  const latest = new Promise<AgentSession>((resolve) => {
    finish = resolve
  })
  const { engine } = createHarness({
    api: {
      approvePendingAction: async () => {
        writes++
        return { ...action, status: 'approved' }
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => {
            if (!stopping) return waiting
            reading()
            return latest
          },
          stopTask: async () => {
            stopping = true
            throw new ApiError('任务状态已变更', 409)
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  const stop = engine.stopTask()
  await started
  const approval = engine.resolveApproval(action, 'approve')
  finish(
    makeSession({
      task: { id: TASK_1, status: 'stopped', pending_action_id: null },
      resolved_actions: [{ ...action, status: 'expired' }],
    }),
  )
  await Promise.all([stop, approval])
  assert.equal(writes, 0)
  assert.equal(
    engine.getState().approvals.resolvedById[action.id]?.status,
    'expired',
  )
  assert.equal(engine.getState().taskStopping, false)
})

it('locks a disputed approval until reconnect confirms the other window’s decision (#40)', async () => {
  const action = makeViewingAction('disputed', '西湖一居')
  let reading!: () => void
  const started = new Promise<void>((resolve) => {
    reading = resolve
  })
  let disconnect!: () => void
  const disconnected = new Promise<void>((resolve) => {
    disconnect = resolve
  })
  let attempts = 0
  let offline = false
  const { engine, timers } = createHarness({
    api: {
      approvePendingAction: async () => {
        attempts++
        offline = true
        throw new ApiError('已在另一窗口处理', 409)
      },
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () => {
            if (offline) {
              reading()
              await disconnected
              throw new Error('offline')
            }
            return attempts
              ? makeSession({
                  task: {
                    id: TASK_1,
                    status: 'completed',
                    pending_action_id: null,
                  },
                  resolved_actions: [{ ...action, status: 'rejected' }],
                })
              : makeSession({
                  pending_action: action,
                  task: {
                    id: TASK_1,
                    status: 'waiting_approval',
                    pending_action_id: action.id,
                  },
                })
          },
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  const first = engine.resolveApproval(action, 'approve')
  await started
  const duplicate = engine.resolveApproval(action, 'approve')
  disconnect()
  await Promise.all([first, duplicate])
  await engine.resolveApproval(action, 'approve')
  assert.equal(attempts, 1)
  offline = false
  await timers.advanceBy(100)
  assert.equal(
    engine.getState().approvals.resolvedById[action.id]?.status,
    'rejected',
  )
  assert.equal(engine.getState().approvals.errorById[action.id], undefined)
})

it('retains the final viewing and stopped task when an older approval receipt arrives late (#40)', async () => {
  const action = makeViewingAction('late', '西湖一居')
  let finish!: (action: PendingAction) => void
  const receipt = new Promise<PendingAction>((resolve) => {
    finish = resolve
  })
  const { engine, timers, sideEffects } = createHarness({
    api: {
      approvePendingAction: async () => receipt,
      createWorkspaceTransport: (ws, sid) =>
        createTransport(sid, ws, {
          readSession: async () =>
            makeSession({
              pending_action: action,
              task: {
                id: TASK_1,
                status: 'waiting_approval',
                pending_action_id: action.id,
              },
            }),
          stopTask: async () =>
            makeSession({
              task: { id: TASK_1, status: 'stopped', pending_action_id: null },
              resolved_actions: [
                {
                  ...action,
                  status: 'approved',
                  result: { appointment_id: 'apt-late' },
                },
              ],
            }),
        }),
    },
  })
  await engine.loadWorkspaceThreads('ws-1')
  const approval = engine.resolveApproval(action, 'approve')
  assert.equal(engine.getState().approvals.busyById[action.id], 'approve')
  await engine.stopTask()
  finish({ ...action, status: 'verifying' })
  await approval
  const state = engine.getState()
  assert.equal(state.session?.task?.status, 'stopped')
  assert.equal(
    state.approvals.resolvedById[action.id]?.result?.appointment_id,
    'apt-late',
  )
  assert.deepEqual(state.approvals.busyById, {})
  assert.equal(sideEffects.length, 1)
  assert.equal(timers.pendingCount(), 0)
})

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

describe('修改要求 (#39)', () => {
  const original = makeViewingAction('act-b', '滨江开间')
  function waiting(
    action: PendingAction,
    overrides: Partial<AgentSession> = {},
  ) {
    return makeSession({
      pending_action: action,
      task: {
        id: TASK_1,
        status: 'waiting_approval',
        pending_action_id: action.id,
      },
      ...overrides,
    })
  }

  it('修改后在同一任务补答，回读新卡并且只批准一次', async (t) => {
    const base = `/api/workspaces/ws-1/sessions/${SESSION_A}`
    const revision = '  改到周日  '
    const answer = ' 下午两点以后 '
    const expired: PendingAction = { ...original, status: 'expired' }
    const next = makeViewingAction('next', '滨江开间')
    const approved: PendingAction = { ...next, status: 'approved' }
    const turns = [
      makeTurn({ id: 1, text: revision, reply: '' }),
      makeTurn({ id: 2, text: '', reply: '周日几点？' }),
    ]
    let snapshot = waiting(original)
    const posts: string[] = []
    t.mock.method(
      globalThis,
      'fetch',
      async (url: string, init?: RequestInit) => {
        if (init?.method !== 'POST') {
          assert.equal(url, base)
          return Response.json(snapshot)
        }
        posts.push(url)
        if (url === `${base}/tasks/${TASK_1}/revise`) {
          assert.deepEqual(JSON.parse(String(init.body)), {
            pending_action_id: original.id,
            text: revision,
          })
          snapshot = makeSession({
            turns,
            resolved_actions: [expired],
            task: {
              id: TASK_1,
              status: 'waiting_input',
              question: turns[1].reply,
              pending_action_id: null,
            },
          })
          return Response.json(snapshot)
        }
        if (url === `${base}/tasks/${TASK_1}/answer`) {
          const input = {
            task_id: TASK_1,
            id: REQ_1,
            kind: 'answer' as const,
            text: answer,
            sequence: 1,
            after_turn_id: 2,
            status: 'pending' as const,
          }
          assert.deepEqual(JSON.parse(String(init.body)), {
            request_id: input.id,
            text: answer,
          })
          snapshot = waiting(next, {
            turns,
            resolved_actions: [expired],
            task: {
              id: TASK_1,
              status: 'waiting_approval',
              pending_action_id: next.id,
              inputs: [{ ...input, status: 'processed' }],
            },
          })
          return Response.json({ task_status: 'running', input })
        }
        assert.equal(url, `${base}/approvals/${next.id}/approve`)
        snapshot = {
          ...snapshot,
          pending_action: null,
          resolved_actions: [expired, approved],
          task: {
            ...snapshot.task!,
            status: 'completed',
            pending_action_id: null,
          },
        }
        return Response.json(approved)
      },
    )
    const { engine, timers } = createHarness({
      api: {
        createWorkspaceTransport: createWorkspaceSessionTransport,
        approvePendingAction,
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.reviseTask(original.id, revision)
    await engine.answerTask(answer)
    await timers.advanceBy(100)
    await new Promise((resolve) => setImmediate(resolve))
    assert.equal(engine.getState().session?.pending_action?.id, next.id)
    assert.equal(await engine.resolveApproval(original, 'approve'), null)
    await Promise.all([
      engine.resolveApproval(next, 'approve'),
      engine.resolveApproval(next, 'approve'),
    ])
    await engine.refreshSession()
    const session = engine.getState().session
    assert.equal(session?.task?.id, TASK_1)
    assert.equal(session?.task?.status, 'completed')
    assert.equal(session?.pending_action, null)
    assert.equal(session?.turns[0]?.text, revision)
    assert.equal(session?.task?.inputs?.[0]?.text, answer)
    assert.equal(session?.task?.inputs?.[0]?.status, 'processed')
    assert.deepEqual(posts, [
      `${base}/tasks/${TASK_1}/revise`,
      `${base}/tasks/${TASK_1}/answer`,
      `${base}/approvals/${next.id}/approve`,
    ])
    engine.dispose()
  })

  it('独立审批卡禁用修改要求，旧版未提供能力时保留原行为', async () => {
    const session = waiting(original)
    const task = session.task!
    const revisable = () =>
      isTaskPendingActionRevisable({
        effectiveAction: original,
        session,
        resolvedById: {},
        legacyMode: false,
      })
    assert.equal(revisable(), true)
    task.can_revise = true
    assert.equal(revisable(), true)
    task.can_revise = false
    assert.equal(revisable(), false)
    const options = {
      taskStatus: task.status,
      working: false,
      hasActiveTurn: false,
      rewinding: false,
      taskPolling: false,
      taskStopping: false,
      canRevise: task.can_revise,
    }
    assert.doesNotMatch(getComposerSendBlock(options).placeholder ?? '', /修改/)
    assert.doesNotMatch(
      getTaskStatusDisplay(options)?.bannerDetail ?? '',
      /修改/,
    )
    let revisions = 0
    const { engine } = createHarness({
      api: {
        createWorkspaceTransport: (ws, sid) => ({
          ...createTransport(sid, ws, { readSession: async () => session }),
          reviseTask: async () => {
            revisions++
            return session
          },
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    assert.equal(engine.getState().session?.task?.can_revise, false)
    assert.equal(await engine.reviseTask(original.id, '全部改到周日'), null)
    assert.equal(revisions, 0)
    engine.dispose()
  })

  it('审批结果核实或中止待确认时禁止修改要求', async () => {
    for (const decision of ['approve', 'stop']) {
      let revisions = 0
      let offline = false
      const disconnect = async () => {
        offline = true
        throw new Error('offline')
      }
      const { engine } = createHarness({
        api: {
          approvePendingAction: disconnect,
          createWorkspaceTransport: (ws, sid) => ({
            ...createTransport(sid, ws, {
              readSession: async () =>
                offline ? disconnect() : waiting(original),
              stopTask: disconnect,
            }),
            reviseTask: async () => {
              revisions++
              return waiting(original)
            },
          }),
        },
      })
      await engine.loadWorkspaceThreads('ws-1')
      if (decision === 'approve') {
        await engine.resolveApproval(original, 'approve')
        assert.equal(engine.getState().session?.task?.status, 'verifying')
      } else {
        await engine.stopTask()
        assert.equal(engine.getState().taskStopPendingConfirmation, true)
      }
      assert.equal(await engine.reviseTask(original.id, '全部改到周日'), null)
      assert.equal(revisions, 0)
      engine.dispose()
    }
  })

  it('修改成功后迟到的后台轮询不能恢复原卡', async () => {
    const stale = deferred<AgentSession>()
    const replacement = makeViewingAction('replacement', '西湖一居')
    let reads = 0
    const { engine, timers } = createHarness({
      api: {
        createWorkspaceTransport: (ws, sid) => ({
          ...createTransport(sid, ws, {
            readSession: async () =>
              ++reads === 1 ? waiting(original) : stale.promise,
          }),
          reviseTask: async () =>
            waiting(replacement, {
              resolved_actions: [
                {
                  ...original,
                  status: 'expired',
                  result: { code: 'task_revised' },
                },
              ],
            }),
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await timers.advanceBy(5000)
    assert.equal(reads, 2)
    await engine.reviseTask(original.id, '全部改到周日')
    stale.resolve(waiting(original))
    await timers.advanceBy(1)
    assert.equal(engine.getState().session?.pending_action?.id, replacement.id)
    assert.equal(
      engine.getState().approvals.resolvedById[original.id]?.status,
      'expired',
    )
    engine.dispose()
  })

  it('修改请求断线后仍同步后台已失效的卡和新提案', async () => {
    const next = makeViewingAction('replanned', '西湖一居')
    let current = waiting(original)
    const { engine, timers } = createHarness({
      api: {
        createWorkspaceTransport: (ws, sid) => ({
          ...createTransport(sid, ws, { readSession: async () => current }),
          reviseTask: async () => {
            throw new Error('offline')
          },
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.reviseTask(original.id, '改到周日')
    current = waiting(next, {
      resolved_actions: [{ ...original, status: 'expired' }],
    })
    await timers.advanceBy(5000)
    assert.equal(engine.getState().session?.pending_action?.id, next.id)
    assert.equal(await engine.resolveApproval(original, 'approve'), null)
    engine.dispose()
  })

  it('打开和取消编辑保留原卡，不提交修改', async () => {
    const { engine } = createHarness({
      api: {
        createWorkspaceTransport: (ws, sid) =>
          createTransport(sid, ws, {
            readSession: async () => waiting(original),
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const editor = useTaskRevision()
    editor.open(original.id)
    editor.draft.value = '全部改到周日'
    assert.equal(editor.actionId.value, original.id)
    editor.cancel()
    assert.equal(editor.actionId.value, null)
    assert.equal(editor.draft.value, '')
    assert.equal(engine.getState().session?.pending_action?.status, 'pending')
    assert.equal(engine.getState().session?.turns.length, 0)
    engine.dispose()
  })

  it('提交失败保留原文与有效卡，重试仅提交修改，改期需另批', async (t) => {
    const text = '  全部改到周日  '
    const next = makeViewingAction('act-a2', '西湖一居', {
      title: '改期 · 西湖一居',
      preview: { 操作类型: '改期', 原时段: '周六 09:00', 新时段: '周日 09:00' },
    })
    const expired: PendingAction = {
      ...original,
      status: 'expired',
      result: { code: 'task_revised' },
    }
    const revision = makeTurn({
      id: 2,
      text,
      reply: '',
      trace: { tool: 'direct_reply', arguments: {}, result: {}, status: 'ok' },
    })
    const requests: unknown[] = []
    t.mock.method(
      globalThis,
      'fetch',
      async (url: string, init?: RequestInit) => {
        if (init?.method !== 'POST') return Response.json(waiting(original))
        requests.push([url, JSON.parse(String(init.body))])
        if (requests.length === 1)
          return Response.json({ detail: '服务暂不可用' }, { status: 503 })
        return Response.json(
          waiting(next, { turns: [revision], resolved_actions: [expired] }),
        )
      },
    )
    const { engine, sideEffects } = createHarness({
      api: { createWorkspaceTransport: createWorkspaceSessionTransport },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const editor = useTaskRevision()
    editor.open(original.id)
    editor.draft.value = text
    const submit = () => editor.submit(engine.reviseTask.bind(engine))
    const first = submit()
    assert.equal(engine.getState().taskRevising, true)
    await first
    assert.equal(editor.draft.value, text)
    assert.equal(editor.actionId.value, original.id)
    assert.equal(engine.getState().taskReviseError, '服务暂不可用')
    assert.equal(engine.getState().session?.pending_action?.id, original.id)
    await submit()
    const expected = [
      `/api/workspaces/ws-1/sessions/${SESSION_A}/tasks/${TASK_1}/revise`,
      { pending_action_id: original.id, text },
    ]
    assert.deepEqual(requests, [expected, expected])
    assert.equal(editor.actionId.value, null)
    assert.equal(engine.getState().session?.turns[0]?.text, text)
    assert.equal(
      engine.getState().approvals.resolvedById[original.id]?.status,
      'expired',
    )
    assert.deepEqual(
      engine.getState().session?.pending_action?.preview,
      next.preview,
    )
    assert.equal(sideEffects.length, 0)
    engine.dispose()
  })

  it('其他窗口修改后提交过期决定，迟到的焦点刷新不能覆盖新取消卡', async () => {
    const cancel = makeViewingAction('cancel-a', '西湖一居', {
      title: '取消看房预约 · 西湖一居',
      preview: { 操作类型: '取消', 原时段: '周六 09:00' },
    })
    const stale = deferred<AgentSession>()
    let reads = 0
    const { engine } = createHarness({
      api: {
        approvePendingAction: async () => {
          throw new ApiError('已失效', 400, undefined, 'action_expired')
        },
        createWorkspaceTransport: (ws, sid) =>
          createTransport(sid, ws, {
            readSession: async () => {
              reads++
              if (reads === 1) return waiting(original)
              if (reads === 2) return stale.promise
              return waiting(cancel, {
                resolved_actions: [
                  {
                    ...original,
                    status: 'expired',
                    result: { code: 'task_revised' },
                  },
                ],
              })
            },
          }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const refresh = engine.refreshSession({ silent: true })
    await engine.resolveApproval(original, 'approve')
    stale.resolve(waiting(original))
    await refresh
    assert.equal(engine.getState().session?.pending_action?.id, cancel.id)
    assert.equal(
      engine.getState().approvals.resolvedById[original.id]?.status,
      'expired',
    )
    engine.dispose()
  })

  it('修改冲突刷新期间锁定旧卡，按最新日程展示冲突原因及待批替代时段', async () => {
    const latest = deferred<AgentSession>()
    const reading = deferred<void>()
    const alternative = makeViewingAction('alt', '滨江开间', {
      preview: { 新时段: '周日 11:30', 路程缓冲: '30 分钟' },
    })
    let conflict = false
    const { engine, sideEffects } = createHarness({
      api: {
        createWorkspaceTransport: (ws, sid) => ({
          ...createTransport(sid, ws, {
            readSession: async () => {
              if (!conflict) return waiting(original)
              reading.resolve()
              return latest.promise
            },
          }),
          reviseTask: async () => {
            conflict = true
            throw new ApiError(
              '请核对进度',
              400,
              undefined,
              'task_revision_conflict',
            )
          },
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    const pending = engine.reviseTask(original.id, '全部改到周日')
    await reading.promise
    assert.equal(engine.getState().taskRevising, true)
    latest.resolve(
      waiting(alternative, {
        resolved_actions: [
          {
            ...original,
            status: 'failed',
            result: { code: 'travel_buffer', message: '路程缓冲不足' },
          },
        ],
      }),
    )
    await pending
    const state = engine.getState()
    assert.equal(state.taskRevising, false)
    assert.equal(
      state.approvals.resolvedById[original.id]?.result?.message,
      '路程缓冲不足',
    )
    assert.equal(state.session?.pending_action?.preview.新时段, '周日 11:30')
    assert.equal(state.session?.pending_action?.status, 'pending')
    assert.equal(sideEffects.length, 0)
    engine.dispose()
  })

  it('修改成功后旧卡不可再批，续跑期间只显示修改原文，轮询后显示新建卡', async () => {
    const announced: string[] = []
    let streamRequests = 0
    const next = makeViewingAction('new-b', '滨江开间')
    const expired: PendingAction = {
      ...original,
      status: 'expired',
      result: { code: 'task_revised' },
    }
    const revision = makeTurn({
      text: '改到周日',
      reply: '',
      trace: { tool: 'direct_reply', status: 'ok', arguments: {}, result: {} },
    })
    const proposal = makeTurn({
      id: 2,
      text: '',
      reply: '请核对新的时段。',
      trace: {
        tool: 'manage_viewing',
        status: 'needs_input',
        arguments: {},
        result: { pending_action: next },
      },
    })
    let reads = 0
    const { engine, timers } = createHarness({
      onAnswerAnnounced: (reply) => announced.push(reply),
      api: {
        createWorkspaceTransport: (ws, sid) => ({
          ...createTransport(sid, ws, {
            readSession: async () =>
              ++reads > 1
                ? waiting(next, {
                    turns: [revision, proposal],
                    resolved_actions: [expired],
                  })
                : waiting(original),
            streamTurn: async () => {
              streamRequests++
              return null
            },
          }),
          reviseTask: async () =>
            makeSession({
              turns: [revision],
              task: { id: TASK_1, status: 'running', pending_action_id: null },
              active_request: null,
              resolved_actions: [expired],
            }),
        }),
      },
    })
    await engine.loadWorkspaceThreads('ws-1')
    await engine.reviseTask(original.id, revision.text)
    assert.equal(engine.getState().taskPolling, true)
    assert.deepEqual(engine.getState().session?.turns, [revision])
    assert.equal(engine.getState().session?.pending_action, null)
    assert.equal(await engine.resolveApproval(original, 'approve'), null)
    assert.deepEqual(announced, [])
    await timers.advanceBy(100)
    assert.equal(streamRequests, 0)
    assert.equal(engine.getState().session?.pending_action?.id, next.id)
    assert.equal(engine.getState().taskPolling, false)
    assert.deepEqual(announced, [proposal.reply])
    assert.deepEqual(
      engine.getState().session?.turns.map((turn) => turn.id),
      [1, 2],
    )
    engine.dispose()
  })
})
