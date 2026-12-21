import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import type { AgentSession, PendingAction, Turn } from '../src/agent'
import { ApiError } from '../src/http'
import { buildNextStepChips } from '../src/session/nextSteps'
import {
  approvalPreviewLabels,
  approvedActionLabel,
  buildApprovalPreviewView,
  canResolvePendingAction,
  clearResolvedSessionPendingAction,
  createEmptyApprovalState,
  extractApprovalFailureDetail,
  extractApprovedSnapshotFallbacks,
  formatApprovalError,
  formatApprovalPreviewRows,
  getActivePendingAction,
  hasActiveSessionAppointment,
  hydrateApprovalStateFromSession,
  isWideApprovalPreviewRow,
  markApprovalBusy,
  markApprovalFailed,
  markApprovalResolved,
  mergeResolvedActionsFromSession,
  resolveEffectivePendingAction,
  runPendingApproval,
  type ApprovalState,
} from '../src/session/approvals'

function makeAction(overrides: Partial<PendingAction> = {}): PendingAction {
  return {
    id: 'act-1',
    session_id: '0123456789abcdef0123456789abcdef',
    workspace_id: 'ws-1',
    tool: 'save_external_candidate',
    title: '保存平台房源到候选',
    summary: '将徐汇滨江一居加入本工作区候选列表',
    preview: { title: '徐汇滨江一居', monthly_rent_cny: 4200 },
    status: 'pending',
    created_at: '2026-12-07T08:00:00Z',
    ...overrides,
  }
}

it('已批准的决策记忆在回退后显示已撤销', () => {
  const action = makeAction({
    tool: 'record_workspace_memory',
    status: 'approved',
  })
  assert.equal(approvedActionLabel(action), '已批准执行')
  assert.equal(
    approvedActionLabel({ ...action, result: { undone: true } }),
    '已批准 · 已撤销',
  )
})

function makeSessionWithPending(action: PendingAction | null): AgentSession {
  const turn: Turn = {
    id: 1,
    text: '帮我保存这套房源',
    reply: '已生成待审批操作，请确认。',
    mode: 'model',
    trace: {
      tool: 'save_external_candidate',
      status: 'pending_approval',
      arguments: {},
      result: action ? { pending_action: action } : {},
    },
    metrics: {
      load_ms: 10,
      sql_queries: 2,
      estimated_input_tokens: 100,
      output_reserved: 256,
      trimmed_tools: 0,
      summarized_turns: 0,
    },
  }
  return {
    id: '0123456789abcdef0123456789abcdef',
    workspace_id: 'ws-1',
    title: '找房会话',
    mode: 'model',
    facts: {
      city: '上海',
      max_monthly_rent_cny: 4500,
      lease_months: 12,
    },
    pending: null,
    pending_action: action,
    summary: '',
    turns: [turn],
    before: null,
    active_request: null,
  }
}

describe('session/approvals.ts pure queries and immutable session updates', () => {
  it('creates fresh empty approval state maps', () => {
    const a = createEmptyApprovalState()
    const b = createEmptyApprovalState()
    assert.deepEqual(a, { resolvedById: {}, busyById: {}, errorById: {} })
    assert.notEqual(a.resolvedById, b.resolvedById)
    assert.notEqual(a.busyById, b.busyById)
    assert.notEqual(a.errorById, b.errorById)
  })

  it('resolves effective pending action with priority resolvedById > matching sessionPending > turnAction', () => {
    const turnAction = makeAction({ id: 'act-1', status: 'pending' })
    const sessionPending = makeAction({
      id: 'act-1',
      status: 'pending',
      summary: '来自会话快照的摘要',
    })
    const otherSessionPending = makeAction({
      id: 'act-2',
      status: 'pending',
      summary: '另一条待审批操作',
    })
    const resolved = makeAction({
      id: 'act-1',
      status: 'approved',
      resolved_at: '2026-12-07T08:05:00Z',
    })

    assert.equal(resolveEffectivePendingAction(null, sessionPending, {}), null)
    assert.equal(
      resolveEffectivePendingAction(undefined, sessionPending, {}),
      null,
    )
    assert.equal(
      resolveEffectivePendingAction(turnAction, otherSessionPending, {}),
      turnAction,
    )
    assert.equal(
      resolveEffectivePendingAction(turnAction, sessionPending, {}),
      sessionPending,
    )
    assert.equal(
      resolveEffectivePendingAction(turnAction, sessionPending, {
        'act-1': resolved,
      }),
      resolved,
    )
  })

  it('computes active pending action on session while honoring resolvedById overrides', () => {
    const pending = makeAction({ id: 'act-1', status: 'pending' })
    const approved = makeAction({ id: 'act-1', status: 'approved' })
    const rejected = makeAction({ id: 'act-1', status: 'rejected' })
    const session = makeSessionWithPending(pending)

    assert.equal(getActivePendingAction(null, {}), null)
    assert.equal(getActivePendingAction(makeSessionWithPending(null), {}), null)
    assert.equal(getActivePendingAction(session, {}), pending)
    assert.equal(getActivePendingAction(session, { 'act-1': approved }), null)
    assert.equal(getActivePendingAction(session, { 'act-1': rejected }), null)
    assert.equal(
      getActivePendingAction(makeSessionWithPending(approved), {}),
      null,
    )
  })

  it('clears matching session.pending_action on a new session reference without mutating turn.trace.result', () => {
    const pending = makeAction({ id: 'act-1', status: 'pending' })
    const approved = makeAction({ id: 'act-1', status: 'approved' })
    const unrelated = makeAction({ id: 'act-2', status: 'approved' })
    const session = makeSessionWithPending(pending)

    Object.freeze(pending)
    Object.freeze(session.turns[0].trace.result)
    Object.freeze(session.turns[0].trace)
    Object.freeze(session.turns[0])
    Object.freeze(session.turns)

    // Unrelated resolution returns the same session reference untouched.
    assert.equal(clearResolvedSessionPendingAction(session, unrelated), session)

    // Matching resolution returns a new session object with pending_action cleared,
    // keeping historical turns and turn.trace.result completely immutable.
    const next = clearResolvedSessionPendingAction(session, approved)
    assert.notEqual(next, session)
    assert.equal(next?.pending_action, null)
    assert.equal(next?.turns, session.turns)
    assert.equal(
      (next?.turns[0].trace.result.pending_action as PendingAction).status,
      'pending',
    )
    assert.equal(session.pending_action, pending)
  })

  it('hydrates approved, rejected, and expired resolved_actions while ignoring pending/invalid entries and keeping turn.trace immutable', () => {
    const turnPendingApproved = makeAction({ id: 'act-app', status: 'pending' })
    const turnPendingRejected = makeAction({ id: 'act-rej', status: 'pending' })
    const approved = makeAction({
      id: 'act-app',
      status: 'approved',
      resolved_at: '2026-12-07T08:05:00Z',
    })
    const rejected = makeAction({
      id: 'act-rej',
      status: 'rejected',
      resolved_at: '2026-12-07T08:06:00Z',
    })
    const expired = makeAction({
      id: 'act-exp',
      status: 'expired',
      resolved_at: '2026-12-07T08:07:00Z',
    })
    const stillPending = makeAction({ id: 'act-still', status: 'pending' })
    const missingId = makeAction({ id: '   ', status: 'approved' })

    const session: AgentSession = {
      ...makeSessionWithPending(null),
      resolved_actions: [
        approved,
        rejected,
        expired,
        stillPending,
        missingId,
        { ...approved, id: '' },
      ],
      turns: [
        {
          ...makeSessionWithPending(turnPendingApproved).turns[0],
          id: 1,
          trace: {
            tool: 'save_external_candidate',
            status: 'pending_approval',
            arguments: {},
            result: { pending_action: turnPendingApproved },
          },
        },
        {
          ...makeSessionWithPending(turnPendingRejected).turns[0],
          id: 2,
          trace: {
            tool: 'record_workspace_memory',
            status: 'pending_approval',
            arguments: {},
            result: { pending_action: turnPendingRejected },
          },
        },
      ],
    }

    for (const turn of session.turns) {
      Object.freeze(turn.trace.result)
      Object.freeze(turn.trace)
      Object.freeze(turn)
    }

    assert.deepEqual(
      hydrateApprovalStateFromSession(null),
      createEmptyApprovalState(),
    )
    assert.deepEqual(
      hydrateApprovalStateFromSession(makeSessionWithPending(null)),
      createEmptyApprovalState(),
    )

    const hydrated = hydrateApprovalStateFromSession(session)
    assert.deepEqual(hydrated.busyById, {})
    assert.deepEqual(hydrated.errorById, {})
    assert.deepEqual(Object.keys(hydrated.resolvedById).sort(), [
      'act-app',
      'act-exp',
      'act-rej',
    ])
    assert.equal(hydrated.resolvedById['act-app'], approved)
    assert.equal(hydrated.resolvedById['act-rej'], rejected)
    assert.equal(hydrated.resolvedById['act-exp'], expired)
    assert.equal(hydrated.resolvedById['act-still'], undefined)

    // resolveEffectivePendingAction resolves historical pending trace cards to terminal statuses.
    assert.equal(
      resolveEffectivePendingAction(
        turnPendingApproved,
        session.pending_action,
        hydrated.resolvedById,
      ),
      approved,
    )
    assert.equal(
      resolveEffectivePendingAction(
        turnPendingRejected,
        session.pending_action,
        hydrated.resolvedById,
      ),
      rejected,
    )
    assert.equal(
      canResolvePendingAction(
        turnPendingApproved,
        session.pending_action,
        hydrated,
      ),
      false,
    )
    assert.equal(
      canResolvePendingAction(
        turnPendingRejected,
        session.pending_action,
        hydrated,
      ),
      false,
    )

    // Historical turn trace remains strictly immutable ('pending').
    assert.equal(
      (session.turns[0].trace.result.pending_action as PendingAction).status,
      'pending',
    )
    assert.equal(
      (session.turns[1].trace.result.pending_action as PendingAction).status,
      'pending',
    )
  })

  it('merges resolved_actions from session while preserving existing resolved entries, busyById, and errorById', () => {
    const existingLocal = makeAction({
      id: 'act-1',
      status: 'approved',
      summary: '本地已批准',
    })
    const duplicateFromServer = makeAction({
      id: 'act-1',
      status: 'approved',
      summary: '服务端旧快照',
    })
    const olderRejected = makeAction({
      id: 'act-0',
      status: 'rejected',
      resolved_at: '2026-12-07T07:50:00Z',
    })
    const pendingIgnored = makeAction({ id: 'act-pending', status: 'pending' })

    const baseState: ApprovalState = {
      resolvedById: { 'act-1': existingLocal },
      busyById: { 'act-busy': 'approve' },
      errorById: { 'act-err': '网络波动' },
    }

    // Empty / null session returns exact same state reference.
    assert.equal(mergeResolvedActionsFromSession(baseState, null), baseState)
    assert.equal(
      mergeResolvedActionsFromSession(baseState, makeSessionWithPending(null)),
      baseState,
    )

    // Session containing only already-known or pending items returns same state reference.
    const unchanged = mergeResolvedActionsFromSession(baseState, {
      ...makeSessionWithPending(null),
      resolved_actions: [duplicateFromServer, pendingIgnored],
    })
    assert.equal(unchanged, baseState)

    // Session containing a new historical resolved action merges without dropping busy/error/existing resolved entries.
    const merged = mergeResolvedActionsFromSession(baseState, {
      ...makeSessionWithPending(null),
      resolved_actions: [olderRejected, duplicateFromServer, pendingIgnored],
    })
    assert.notEqual(merged, baseState)
    assert.equal(merged.resolvedById['act-1'], existingLocal)
    assert.equal(merged.resolvedById['act-0'], olderRejected)
    assert.equal(merged.resolvedById['act-pending'], undefined)
    assert.equal(merged.busyById, baseState.busyById)
    assert.equal(merged.errorById, baseState.errorById)
  })
})

describe('session/approvals.ts state transitions and idempotent coordinator', () => {
  it('tracks immutable busy, resolved, and error maps and checks re-entrancy guards', () => {
    const pending = makeAction({ id: 'act-1', status: 'pending' })
    const approved = makeAction({ id: 'act-1', status: 'approved' })
    const initial = createEmptyApprovalState()

    assert.equal(canResolvePendingAction(pending, pending, initial), true)
    assert.equal(canResolvePendingAction(null, pending, initial), false)

    const busy = markApprovalBusy(initial, 'act-1', 'approve')
    assert.deepEqual(busy.busyById, { 'act-1': 'approve' })
    assert.deepEqual(initial.busyById, {})
    assert.equal(canResolvePendingAction(pending, pending, busy), false)

    const failed = markApprovalFailed(busy, 'act-1', '批准失败')
    assert.deepEqual(failed.busyById, {})
    assert.deepEqual(failed.errorById, { 'act-1': '批准失败' })
    assert.equal(canResolvePendingAction(pending, pending, failed), true)

    const retried = markApprovalBusy(failed, 'act-1', 'reject')
    assert.deepEqual(retried.busyById, { 'act-1': 'reject' })
    assert.deepEqual(retried.errorById, {})

    const resolved = markApprovalResolved(retried, approved)
    assert.deepEqual(resolved.busyById, {})
    assert.deepEqual(resolved.errorById, {})
    assert.equal(resolved.resolvedById['act-1'], approved)
    assert.equal(canResolvePendingAction(pending, pending, resolved), false)

    assert.equal(
      formatApprovalError(new ApiError('后端拒绝', 409), 'approve'),
      '后端拒绝',
    )
    assert.equal(
      formatApprovalError(new Error('network'), 'approve'),
      '批准执行失败，请稍后重试。',
    )
    assert.equal(
      formatApprovalError(new Error('network'), 'reject'),
      '拒绝操作失败，请稍后重试。',
    )
  })

  it('synchronizes single approve/reject, deduplicates concurrent calls, and keeps frozen turn.trace untouched', async () => {
    const pending = makeAction({ id: 'act-1', status: 'pending' })
    const approved = makeAction({
      id: 'act-1',
      status: 'approved',
      resolved_at: '2026-12-07T08:10:00Z',
    })
    let session: AgentSession | null = makeSessionWithPending(pending)
    let state: ApprovalState = createEmptyApprovalState()

    Object.freeze(session.turns[0].trace.result)
    Object.freeze(session.turns[0].trace)

    let approveCalls = 0
    let resolveDeferred!: (value: PendingAction) => void
    const deferred = new Promise<PendingAction>((resolve) => {
      resolveDeferred = resolve
    })

    const api = {
      approvePendingAction: async () => {
        approveCalls += 1
        return deferred
      },
      rejectPendingAction: async () => {
        throw new Error('should not be called')
      },
    }

    const first = runPendingApproval({
      action: pending,
      decision: 'approve',
      workspaceId: 'ws-1',
      sessionId: pending.session_id,
      getApprovalState: () => state,
      setApprovalState: (next) => {
        state = next
      },
      getSession: () => session,
      setSession: (next) => {
        session = next
      },
      api,
    })

    // Mid-flight: busyById is populated and concurrent call from another surface is ignored.
    assert.deepEqual(state.busyById, { 'act-1': 'approve' })
    const duplicate = await runPendingApproval({
      action: pending,
      decision: 'reject',
      workspaceId: 'ws-1',
      sessionId: pending.session_id,
      getApprovalState: () => state,
      setApprovalState: (next) => {
        state = next
      },
      getSession: () => session,
      setSession: (next) => {
        session = next
      },
      api,
    })
    assert.equal(duplicate, null)
    assert.equal(approveCalls, 1)

    resolveDeferred(approved)
    const result = await first
    assert.equal(result, approved)
    assert.deepEqual(state.busyById, {})
    assert.deepEqual(state.errorById, {})
    assert.equal(state.resolvedById['act-1'], approved)
    assert.equal(session?.pending_action, null)
    assert.equal(getActivePendingAction(session, state.resolvedById), null)
    assert.equal(
      resolveEffectivePendingAction(
        pending,
        session?.pending_action,
        state.resolvedById,
      ),
      approved,
    )
    // Historical turn trace remains untouched.
    assert.equal(
      (session?.turns[0].trace.result.pending_action as PendingAction).status,
      'pending',
    )

    // Subsequent attempt after resolution is also a no-op.
    const repeat = await runPendingApproval({
      action: pending,
      decision: 'approve',
      workspaceId: 'ws-1',
      sessionId: pending.session_id,
      getApprovalState: () => state,
      setApprovalState: (next) => {
        state = next
      },
      getSession: () => session,
      setSession: (next) => {
        session = next
      },
      api,
    })
    assert.equal(repeat, null)
    assert.equal(approveCalls, 1)
  })

  it('retains error message on reject/approve failure without mutating session or turn.trace', async () => {
    const pending = makeAction({ id: 'act-fail', status: 'pending' })
    let session: AgentSession | null = makeSessionWithPending(pending)
    const originalSession = session
    let state: ApprovalState = createEmptyApprovalState()

    Object.freeze(session.turns[0].trace.result)

    const result = await runPendingApproval({
      action: pending,
      decision: 'reject',
      workspaceId: 'ws-1',
      sessionId: pending.session_id,
      getApprovalState: () => state,
      setApprovalState: (next) => {
        state = next
      },
      getSession: () => session,
      setSession: (next) => {
        session = next
      },
      api: {
        approvePendingAction: async () => pending,
        rejectPendingAction: async () => {
          throw new ApiError('该待审批操作已过期', 409)
        },
      },
    })

    assert.equal(result, null)
    assert.deepEqual(state.busyById, {})
    assert.deepEqual(state.resolvedById, {})
    assert.deepEqual(state.errorById, { 'act-fail': '该待审批操作已过期' })
    assert.equal(session, originalSession)
    assert.equal(session?.pending_action, pending)
    assert.equal(
      (session?.turns[0].trace.result.pending_action as PendingAction).status,
      'pending',
    )
  })
})

describe('session/approvals.ts approved snapshot fallback disclosures', () => {
  const fallbackIdA = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
  const liveId = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
  const fallbackIdB = 'cccccccccccccccccccccccccccccccc'

  function makeFallbackApprovalResult() {
    return {
      listing_id: fallbackIdA,
      listing_ids: [fallbackIdA, liveId, fallbackIdB],
      saved_count: 3,
      snapshot_fallback_ids: [fallbackIdA, fallbackIdB],
      listings: [
        {
          id: fallbackIdA,
          title: '绿城桂语听澜一居',
          snapshot_date: '2026-12-07',
          source_note:
            '按 2026-12-07 查询快照保存，实时核验未命中，在租状态待核实',
          external_source: {
            provider: 'anjuke',
            reference: 'ref-a',
            url: 'https://sh.zu.anjuke.com/fangyuan/ref-a',
            queried_at: '2026-12-07T04:53:56Z',
            rent_from_cny: 1950,
            rent_to_cny: 1950,
            photo_url: null,
            snapshot_fallback: true,
          },
        },
        {
          id: liveId,
          title: '徐汇滨江实时核验一居',
          snapshot_date: '2026-12-09',
          source_note: null,
          external_source: {
            provider: 'beike',
            reference: 'ref-live',
            url: 'https://sh.zu.ke.com/zufang/ref-live',
            queried_at: '2026-12-09T08:00:00Z',
            rent_from_cny: 4200,
            rent_to_cny: 4200,
            photo_url: null,
            snapshot_fallback: false,
          },
        },
        {
          id: fallbackIdB,
          title: '静安寺精装开间',
          snapshot_date: '',
          source_note:
            '按 2026-12-06 查询快照保存，实时核验未命中，在租状态待核实',
          external_source: {
            provider: 'beike',
            reference: 'ref-b',
            url: 'https://sh.zu.ke.com/zufang/ref-b',
            queried_at: '2026-12-06T09:15:00Z',
            rent_from_cny: 3600,
            rent_to_cny: 3600,
            photo_url: null,
            snapshot_fallback: true,
          },
        },
      ],
    }
  }

  it('extracts per-listing snapshot fallback disclosures after live approval without exposing internal IDs', async () => {
    const pending = makeAction({ id: 'act-fallback', status: 'pending' })
    const approved = makeAction({
      id: 'act-fallback',
      status: 'approved',
      resolved_at: '2026-12-09T08:10:00Z',
      result: makeFallbackApprovalResult(),
    })
    let session: AgentSession | null = makeSessionWithPending(pending)
    let state: ApprovalState = createEmptyApprovalState()

    await runPendingApproval({
      action: pending,
      decision: 'approve',
      workspaceId: 'ws-1',
      sessionId: pending.session_id,
      getApprovalState: () => state,
      setApprovalState: (next) => {
        state = next
      },
      getSession: () => session,
      setSession: (next) => {
        session = next
      },
      api: {
        approvePendingAction: async () => approved,
        rejectPendingAction: async () => pending,
      },
    })

    const effective = resolveEffectivePendingAction(
      pending,
      session?.pending_action,
      state.resolvedById,
    )
    const disclosures = extractApprovedSnapshotFallbacks(effective)

    assert.equal(disclosures.length, 2)
    assert.deepEqual(disclosures[0], {
      title: '绿城桂语听澜一居',
      snapshotDate: '2026-12-07',
      message:
        '按 2026-12-07 查询快照保存，实时核验未命中，联系前请先核实在租状态。',
    })
    assert.deepEqual(disclosures[1], {
      title: '静安寺精装开间',
      snapshotDate: '2026-12-06',
      message:
        '按 2026-12-06 查询快照保存，实时核验未命中，联系前请先核实在租状态。',
    })

    const rendered = disclosures
      .map((item) => `${item.title} ${item.message}`)
      .join('\n')
    assert.doesNotMatch(rendered, new RegExp(fallbackIdA))
    assert.doesNotMatch(rendered, new RegExp(liveId))
    assert.doesNotMatch(rendered, new RegExp(fallbackIdB))
    assert.doesNotMatch(rendered, /snapshot_fallback|ref-a|ref-b/)
  })

  it('preserves snapshot fallback disclosures across session refresh and switching back via resolved_actions', () => {
    const turnPending = makeAction({ id: 'act-reloaded', status: 'pending' })
    const resolvedFromServer = makeAction({
      id: 'act-reloaded',
      status: 'approved',
      resolved_at: '2026-12-09T08:15:00Z',
      result: makeFallbackApprovalResult(),
    })
    const reloadedSession: AgentSession = {
      ...makeSessionWithPending(null),
      resolved_actions: [resolvedFromServer],
      turns: [
        {
          ...makeSessionWithPending(turnPending).turns[0],
          trace: {
            tool: 'save_external_candidate',
            status: 'needs_input',
            arguments: {},
            result: { pending_action: turnPending },
          },
        },
      ],
    }

    const hydrated = hydrateApprovalStateFromSession(reloadedSession)
    const effective = resolveEffectivePendingAction(
      turnPending,
      reloadedSession.pending_action,
      hydrated.resolvedById,
    )
    const disclosures = extractApprovedSnapshotFallbacks(effective)

    assert.equal(disclosures.length, 2)
    assert.equal(disclosures[0]?.title, '绿城桂语听澜一居')
    assert.equal(disclosures[0]?.snapshotDate, '2026-12-07')
    assert.match(disclosures[0]?.message ?? '', /2026-12-07/)
    assert.match(disclosures[0]?.message ?? '', /联系前请先核实在租状态/)
    assert.equal(disclosures[1]?.title, '静安寺精装开间')
    assert.equal(disclosures[1]?.snapshotDate, '2026-12-06')
  })

  it('returns empty disclosures for normal approvals without fallback and non-approved actions', () => {
    const normalSave = makeAction({
      id: 'act-normal',
      status: 'approved',
      result: {
        listing_id: liveId,
        listing_ids: [liveId],
        saved_count: 1,
        snapshot_fallback_ids: [],
        listings: [
          {
            id: liveId,
            title: '徐汇滨江实时核验一居',
            snapshot_date: '2026-12-09',
            external_source: {
              provider: 'beike',
              reference: 'ref-live',
              queried_at: '2026-12-09T08:00:00Z',
              snapshot_fallback: false,
            },
          },
        ],
      },
    })
    const prefUpdate = makeAction({
      id: 'act-pref',
      tool: 'update_workspace_preferences',
      status: 'approved',
      result: { city: '上海', max_monthly_rent_cny: 4500 },
    })
    const pendingWithResult = makeAction({
      id: 'act-pending',
      status: 'pending',
      result: makeFallbackApprovalResult(),
    })
    const rejectedWithResult = makeAction({
      id: 'act-rejected',
      status: 'rejected',
      result: makeFallbackApprovalResult(),
    })

    assert.deepEqual(extractApprovedSnapshotFallbacks(null), [])
    assert.deepEqual(extractApprovedSnapshotFallbacks(normalSave), [])
    assert.deepEqual(extractApprovedSnapshotFallbacks(prefUpdate), [])
    assert.deepEqual(extractApprovedSnapshotFallbacks(pendingWithResult), [])
    assert.deepEqual(extractApprovedSnapshotFallbacks(rejectedWithResult), [])
  })
})

describe('session/approvals.ts manage_viewing preview formatting and HTTP 409 conflicts', () => {
  it('formats real backend manage_viewing localized preview fields without speculative English viewing aliases', () => {
    assert.equal(approvalPreviewLabels['操作类型'], '操作类型')
    assert.equal(approvalPreviewLabels['房源'], '房源')
    assert.equal(approvalPreviewLabels['原时段'], '原时段')
    assert.equal(approvalPreviewLabels['新时段'], '新时段')
    assert.equal(approvalPreviewLabels['路程缓冲'], '路程缓冲')
    assert.equal(approvalPreviewLabels['时间影响'], '时间影响')
    assert.equal(approvalPreviewLabels['在租状态'], '在租状态')

    for (const speculativeKey of [
      'operation',
      'listing',
      'listing_title',
      'original_slot',
      'new_slot',
      'slot',
      'travel_buffer_minutes',
      'appointment_id',
    ]) {
      assert.equal(approvalPreviewLabels[speculativeKey], undefined)
    }

    const createRows = formatApprovalPreviewRows({
      操作类型: '新建',
      房源: '滨江星光一居',
      新时段: '2026-12-12（周六）10:00–10:30',
      路程缓冲: '30 分钟',
    })
    assert.deepEqual(createRows, [
      { key: '操作类型', label: '操作类型', text: '新建' },
      { key: '房源', label: '房源', text: '滨江星光一居' },
      { key: '新时段', label: '新时段', text: '2026-12-12（周六）10:00–10:30' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])

    const rescheduleRows = formatApprovalPreviewRows({
      操作类型: '改期',
      房源: '西溪晴雪一居',
      原时段: '2026-12-12（周六）10:00–10:30',
      新时段: '2026-12-13（周日）14:00–14:30',
      路程缓冲: '30 分钟',
    })
    assert.deepEqual(rescheduleRows, [
      { key: '操作类型', label: '操作类型', text: '改期' },
      { key: '房源', label: '房源', text: '西溪晴雪一居' },
      { key: '原时段', label: '原时段', text: '2026-12-12（周六）10:00–10:30' },
      { key: '新时段', label: '新时段', text: '2026-12-13（周日）14:00–14:30' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])

    const cancelRows = formatApprovalPreviewRows({
      操作类型: '取消',
      房源: '西溪晴雪一居',
      原时段: '2026-12-12（周六）10:00–10:30',
      路程缓冲: '30 分钟',
    })
    assert.deepEqual(cancelRows, [
      { key: '操作类型', label: '操作类型', text: '取消' },
      { key: '房源', label: '房源', text: '西溪晴雪一居' },
      { key: '原时段', label: '原时段', text: '2026-12-12（周六）10:00–10:30' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])

    // Preserves formatting for real localized & English fields on other approval tools.
    const otherRows = formatApprovalPreviewRows({
      月租: 3800,
      月租上限: 4500,
      租期: 12,
      计划租住月数: 6,
      置顶: true,
      类别: 'preference',
      风险提示: ['民水民电待核实'],
      monthly_rent_cny: 4200,
      provider: 'beike',
    })
    assert.deepEqual(otherRows, [
      { key: '月租', label: '月租', text: '¥3,800/月' },
      { key: '月租上限', label: '月租上限', text: '¥4,500/月' },
      { key: '租期', label: '租期', text: '12 个月' },
      { key: '计划租住月数', label: '计划租住月数', text: '6 个月' },
      { key: '置顶', label: '置顶', text: '置顶' },
      { key: '类别', label: '类别', text: '取舍偏好' },
      { key: '风险提示', label: '风险提示', chips: ['民水民电待核实'] },
      { key: 'monthly_rent_cny', label: '月租', text: '¥4,200/月' },
      { key: 'provider', label: '数据源', text: '贝壳找房' },
    ])
  })

  it('surfaces manage_viewing HTTP 409 conflicts without mutating pending session state', async () => {
    const conflicts = [
      { code: 'viewing_overlap', message: '所选时段与已确认看房时间重叠。' },
      {
        code: 'insufficient_travel_buffer',
        message: '与另一套房的看房仅相隔 10 分钟，至少需要 30 分钟路程缓冲。',
      },
      {
        code: 'listing_off_market',
        message: '该房源已标记下架，无法安排或改期。',
      },
      {
        code: 'stale_viewing_draft',
        message: '原预约已变动，请按当前日程重新提交待审批操作。',
      },
    ]

    for (const conflict of conflicts) {
      const action = makeAction({
        id: `act-${conflict.code}`,
        tool: 'manage_viewing',
        title: '新建看房预约',
        summary: '新建《西溪晴雪一居》的看房预约',
        preview: { 操作类型: '新建', 房源: '西溪晴雪一居' },
      })
      let session: AgentSession | null = makeSessionWithPending(action)
      let state: ApprovalState = createEmptyApprovalState()

      const res = await runPendingApproval({
        action,
        decision: 'approve',
        workspaceId: 'ws-1',
        sessionId: action.session_id,
        getApprovalState: () => state,
        setApprovalState: (next) => {
          state = next
        },
        getSession: () => session,
        setSession: (next) => {
          session = next
        },
        api: {
          approvePendingAction: async () => {
            throw new ApiError(conflict.message, 409, undefined, conflict.code)
          },
          rejectPendingAction: async () => action,
        },
      })

      assert.equal(res, null)
      assert.equal(state.errorById[action.id], conflict.message)
      assert.deepEqual(state.busyById, {})
      assert.equal(state.resolvedById[action.id], undefined)
      assert.equal(session?.pending_action, action)
    }

    assert.match(
      formatApprovalError(new ApiError('   ', 409), 'approve'),
      /冲突/,
    )
  })

  it('partitions manage_viewing previews into side-by-side reschedule slots, impact row, and pre-approval snapshot availability warning', () => {
    const snapshotWarning =
      '按 2026-12-07 查询快照保存，实时核验未命中，联系前请先核实在租状态。'

    const createWithSnapshot = buildApprovalPreviewView({
      操作类型: '新建',
      房源: '绿城桂语听澜一居',
      新时段: '2026-12-12（周六）10:00–10:30',
      路程缓冲: '30 分钟',
      时间影响: '新增本地看房时段，不影响其他已确认预约。',
      在租状态: snapshotWarning,
    })
    assert.equal(createWithSnapshot.slotComparison, null)
    assert.deepEqual(createWithSnapshot.rows, [
      { key: '操作类型', label: '操作类型', text: '新建' },
      { key: '房源', label: '房源', text: '绿城桂语听澜一居' },
      { key: '新时段', label: '新时段', text: '2026-12-12（周六）10:00–10:30' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])
    assert.deepEqual(createWithSnapshot.impactRow, {
      key: '时间影响',
      label: '时间影响',
      text: '新增本地看房时段，不影响其他已确认预约。',
    })
    assert.equal(createWithSnapshot.availabilityWarning, snapshotWarning)

    const rescheduleWithSnapshot = buildApprovalPreviewView({
      操作类型: '改期',
      房源: '西溪晴雪一居',
      原时段: '2026-12-12（周六）10:00–10:30',
      新时段: '2026-12-13（周日）14:00–14:30',
      路程缓冲: '30 分钟',
      时间影响: '将原时段调整为新时段，原时段将释放，其余预约保留。',
      在租状态: snapshotWarning,
    })
    assert.deepEqual(rescheduleWithSnapshot.slotComparison, {
      originalLabel: '原时段',
      originalText: '2026-12-12（周六）10:00–10:30',
      nextLabel: '新时段',
      nextText: '2026-12-13（周日）14:00–14:30',
    })
    assert.deepEqual(rescheduleWithSnapshot.rows, [
      { key: '操作类型', label: '操作类型', text: '改期' },
      { key: '房源', label: '房源', text: '西溪晴雪一居' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])
    assert.deepEqual(rescheduleWithSnapshot.impactRow, {
      key: '时间影响',
      label: '时间影响',
      text: '将原时段调整为新时段，原时段将释放，其余预约保留。',
    })
    assert.equal(rescheduleWithSnapshot.availabilityWarning, snapshotWarning)

    const cancelView = buildApprovalPreviewView({
      操作类型: '取消',
      房源: '西溪晴雪一居',
      原时段: '2026-12-12（周六）10:00–10:30',
      路程缓冲: '30 分钟',
      时间影响: '取消后释放原时段，不影响其他已确认预约。',
    })
    assert.equal(cancelView.slotComparison, null)
    assert.deepEqual(cancelView.rows, [
      { key: '操作类型', label: '操作类型', text: '取消' },
      { key: '房源', label: '房源', text: '西溪晴雪一居' },
      { key: '原时段', label: '原时段', text: '2026-12-12（周六）10:00–10:30' },
      { key: '路程缓冲', label: '路程缓冲', text: '30 分钟' },
    ])
    assert.equal(
      cancelView.impactRow?.text,
      '取消后释放原时段，不影响其他已确认预约。',
    )
    assert.equal(cancelView.availabilityWarning, null)

    assert.equal(
      isWideApprovalPreviewRow({
        key: '房源列表',
        label: '房源列表',
        chips: ['房源 A（3500 元/月）'],
      }),
      true,
    )
    assert.equal(
      isWideApprovalPreviewRow({
        key: '时间影响',
        label: '时间影响',
        text: '仅更新本地日程',
      }),
      true,
    )
    assert.equal(
      isWideApprovalPreviewRow({
        key: '房源',
        label: '房源',
        text: '西溪晴雪一居',
      }),
      false,
    )
  })
})

describe('session/nextSteps.ts and hasActiveSessionAppointment viewing resolution order', () => {
  const twoCandidates = [
    {
      id: 'list-1',
      title: '西溪晴雪一居',
      city: '杭州',
      monthly_rent_cny: 3600,
    },
    {
      id: 'list-2',
      title: '滨江星光一居',
      city: '杭州',
      monthly_rent_cny: 3800,
    },
  ]

  function makeViewingAction(
    id: string,
    operation: 'create' | 'reschedule' | 'cancel',
    appointmentId: string,
    overrides: Partial<PendingAction> = {},
  ): PendingAction {
    return makeAction({
      id,
      tool: 'manage_viewing',
      title: '管理看房预约',
      summary: `${operation} ${appointmentId}`,
      preview: { 操作类型: operation, 房源: '西溪晴雪一居' },
      status: 'approved',
      result: {
        operation,
        listing_id: 'list-1',
        appointment_id: appointmentId,
      },
      ...overrides,
    })
  }

  function makeReloadedViewingSession(
    appointmentId: string | null,
    resolvedActions: PendingAction[],
  ): AgentSession {
    return {
      ...makeSessionWithPending(null),
      facts: {
        city: '杭州',
        max_monthly_rent_cny: 4000,
        lease_months: 12,
        candidates: twoCandidates,
        appointment_id: appointmentId,
      },
      resolved_actions: resolvedActions,
    }
  }

  it('avoids stale reschedule shortcut after reload when two cancel cards were approved in reverse proposal order', () => {
    // Cancel Card 1 (apt-1) was proposed first (08:01) and approved LAST (08:04),
    // so session.facts.appointment_id is 'apt-1'.
    // Cancel Card 2 (apt-2) was proposed second (08:02) and approved FIRST (08:03).
    // Backend returns resolved_actions sorted by created_at ASC (proposal order).
    const createApt1 = makeViewingAction('act-create-1', 'create', 'apt-1', {
      created_at: '2026-12-11T07:50:00Z',
      resolved_at: '2026-12-11T07:51:00Z',
    })
    const createApt2 = makeViewingAction('act-create-2', 'create', 'apt-2', {
      created_at: '2026-12-11T07:52:00Z',
      resolved_at: '2026-12-11T07:53:00Z',
    })
    const cancelApt1 = makeViewingAction('act-cancel-1', 'cancel', 'apt-1', {
      created_at: '2026-12-11T08:01:00Z',
      resolved_at: '2026-12-11T08:04:00Z',
    })
    const cancelApt2 = makeViewingAction('act-cancel-2', 'cancel', 'apt-2', {
      created_at: '2026-12-11T08:02:00Z',
      resolved_at: '2026-12-11T08:03:00Z',
    })

    const reloaded = makeReloadedViewingSession('apt-1', [
      createApt1,
      createApt2,
      cancelApt1,
      cancelApt2,
    ])
    const hydrated = hydrateApprovalStateFromSession(reloaded)

    assert.equal(
      hasActiveSessionAppointment(reloaded, hydrated.resolvedById),
      false,
    )

    const chips = buildNextStepChips({
      session: reloaded,
      resolvedActions: hydrated.resolvedById,
      hasActiveTurn: false,
      hasActivePendingAction: false,
      workspace: {
        city: '杭州',
        destination_address: '未来科技城',
        max_monthly_rent_cny: 4000,
        lease_months: 12,
      },
    })
    assert.equal(chips.includes('把刚才的看房改到后天14:00到14:30。'), false)
    assert.deepEqual(chips, [
      '比较前两套，通勤到未来科技城。',
      '安排第一套明天10:00到10:30看房。',
      '把月租预算调到3500元重新筛选。',
    ])
  })

  it('sorts actual resolved_at (including sub-millisecond precision) for the same appointment instead of proposal order', () => {
    // Cancel card proposed BEFORE reschedule card, but approved AFTER (sub-millisecond difference).
    const cancelOlderProposal = makeViewingAction(
      'act-cancel-first-proposal',
      'cancel',
      'apt-1',
      {
        created_at: '2026-12-11T08:01:00Z',
        resolved_at: '2026-12-11T08:05:00.123456Z',
      },
    )
    const rescheduleLaterProposal = makeViewingAction(
      'act-reschedule-second-proposal',
      'reschedule',
      'apt-1',
      {
        created_at: '2026-12-11T08:02:00Z',
        resolved_at: '2026-12-11T08:05:00.123100Z',
      },
    )

    const reloaded = makeReloadedViewingSession('apt-1', [
      cancelOlderProposal,
      rescheduleLaterProposal,
    ])
    const hydrated = hydrateApprovalStateFromSession(reloaded)

    assert.equal(
      hasActiveSessionAppointment(reloaded, hydrated.resolvedById),
      false,
    )
  })

  it('prefers session facts and keeps reschedule shortcut only when the referenced appointment remains active', () => {
    const cancelApt1 = makeViewingAction('act-cancel-1', 'cancel', 'apt-1', {
      created_at: '2026-12-11T08:01:00Z',
      resolved_at: '2026-12-11T08:02:00Z',
    })
    const createApt2 = makeViewingAction('act-create-2', 'create', 'apt-2', {
      created_at: '2026-12-11T08:03:00Z',
      resolved_at: '2026-12-11T08:04:00Z',
    })
    const rejectedCancelApt2 = makeViewingAction(
      'act-reject-cancel-2',
      'cancel',
      'apt-2',
      {
        status: 'rejected',
        result: null,
        created_at: '2026-12-11T08:05:00Z',
        resolved_at: '2026-12-11T08:06:00Z',
      },
    )

    // facts.appointment_id points to active apt-2 (cancel was rejected).
    const activeSession = makeReloadedViewingSession('apt-2', [
      cancelApt1,
      createApt2,
      rejectedCancelApt2,
    ])
    const activeHydrated = hydrateApprovalStateFromSession(activeSession)
    assert.equal(
      hasActiveSessionAppointment(activeSession, activeHydrated.resolvedById),
      true,
    )
    const activeChips = buildNextStepChips({
      session: activeSession,
      resolvedActions: activeHydrated.resolvedById,
      hasActiveTurn: false,
      hasActivePendingAction: false,
      workspace: null,
    })
    assert.equal(activeChips[0], '把刚才的看房改到后天14:00到14:30。')

    // facts.appointment_id cleared to null -> inactive even if resolved_actions has create.
    const clearedSession = makeReloadedViewingSession(null, [createApt2])
    const clearedHydrated = hydrateApprovalStateFromSession(clearedSession)
    assert.equal(
      hasActiveSessionAppointment(clearedSession, clearedHydrated.resolvedById),
      false,
    )

    // Legacy/facts-only appointment_id with no manage_viewing approvals -> active.
    const factsOnlySession = makeReloadedViewingSession('apt-legacy', [])
    assert.equal(hasActiveSessionAppointment(factsOnlySession, {}), true)
  })

  it('hydrates failed approvals, extracts failure detail, and hides next-step chips while a task is active', () => {
    const failedAction = makeAction({
      id: 'act-failed-1',
      tool: 'manage_viewing',
      status: 'failed',
      result: {
        code: 'viewing_overlap',
        message: '所选时段与已有看房预约冲突，未写入日程。',
      },
      resolved_at: '2026-12-12T09:00:00Z',
    })
    const fallbackFailed = makeAction({
      id: 'act-failed-2',
      tool: 'manage_viewing',
      status: 'failed',
      result: null,
    })

    assert.deepEqual(extractApprovalFailureDetail(failedAction), {
      code: 'viewing_overlap',
      message: '所选时段与已有看房预约冲突，未写入日程。',
    })
    assert.deepEqual(extractApprovalFailureDetail(fallbackFailed), {
      code: null,
      message: '操作未能生效，请核对最新日程或房源状态。',
    })
    assert.equal(
      extractApprovalFailureDetail(makeAction({ status: 'approved' })),
      null,
    )

    const session: AgentSession = {
      ...makeSessionWithPending(null),
      resolved_actions: [failedAction],
    }
    const hydrated = hydrateApprovalStateFromSession(session)
    assert.equal(hydrated.resolvedById['act-failed-1']?.status, 'failed')

    assert.deepEqual(
      buildNextStepChips({
        session,
        resolvedActions: hydrated.resolvedById,
        hasActiveTurn: false,
        hasActivePendingAction: false,
        isTaskActive: true,
        workspace: null,
      }),
      [],
    )
  })

  it('uses session temporary_search overrides in buildNextStepChips without altering workspace defaults', () => {
    const workspace = {
      city: '杭州',
      max_monthly_rent_cny: 4000,
      lease_months: 12,
      destination_address: null,
    }
    const baseSession = makeSessionWithPending(null)
    const tempSession: AgentSession = {
      ...baseSession,
      facts: {
        city: '杭州',
        max_monthly_rent_cny: 4000,
        lease_months: 12,
        temporary_search: {
          max_monthly_rent_cny: 4500,
          destination_address: '滨江物联网小镇',
        },
        candidates: [
          {
            id: 'c-1',
            title: '地铁公寓',
            city: '杭州',
            monthly_rent_cny: 3800,
          },
          {
            id: 'c-2',
            title: '安静庭院',
            city: '杭州',
            monthly_rent_cny: 4300,
          },
        ],
      },
    }

    const chips = buildNextStepChips({
      session: tempSession,
      resolvedActions: {},
      hasActiveTurn: false,
      hasActivePendingAction: false,
      workspace,
    })
    assert.equal(chips[0], '比较前两套，通勤到滨江物联网小镇。')
    assert.equal(chips[2], '把月租预算调到4000元重新筛选。')

    // When temporary_search is cleared, falls back to workspace defaults (4000 -> 3500)
    const restoredSession: AgentSession = {
      ...tempSession,
      facts: {
        ...tempSession.facts,
        temporary_search: null,
      },
    }
    const restoredChips = buildNextStepChips({
      session: restoredSession,
      resolvedActions: {},
      hasActiveTurn: false,
      hasActivePendingAction: false,
      workspace,
    })
    assert.equal(restoredChips[0], '比较前两套，通勤到杭州东站。')
    assert.equal(restoredChips[2], '把月租预算调到3500元重新筛选。')
  })
})
