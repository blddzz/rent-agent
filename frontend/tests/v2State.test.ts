import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  applySendMessageResponse,
  applySessionEvent,
  applySessionSnapshot,
  createEmptySessionState,
  invalidatePendingOnGenerationChange,
  prepareDraftSubmission,
  resolveSendErrorAction,
} from '../src/v2/state'
import type {
  MessageAttachmentInput,
  MessageView,
  SessionEvent,
  SessionSummary,
  SessionView,
  TaskView,
} from '../src/v2/types'

const summary = (overrides?: Partial<SessionSummary>): SessionSummary => ({
  id: 'sess_1',
  workspace_id: 'default',
  title: '滨江找房',
  archived: false,
  history_generation: 0,
  compaction_count: 0,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const message = (
  overrides: Partial<MessageView> & { id: number },
): MessageView => ({
  session_id: 'sess_1',
  task_id: 'task_1',
  role: 'user',
  kind: 'prompt',
  content: [{ type: 'text', text: `msg-${overrides.id}` }],
  details: null,
  attachments: [],
  usage: null,
  stop_reason: null,
  truncated: false,
  created_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const task = (overrides?: Partial<TaskView>): TaskView => ({
  id: 'task_1',
  session_id: 'sess_1',
  client_request_id: 'req_1',
  history_generation: 0,
  status: 'running',
  step_count: 0,
  stop_requested: false,
  error_code: null,
  error_message: null,
  created_at: '2026-12-16T04:00:00.000000Z',
  updated_at: '2026-12-16T04:00:00.000000Z',
  ...overrides,
})

const snapshot = (overrides?: Partial<SessionView>): SessionView => ({
  session: summary(),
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
})

describe('v2/state.ts', () => {
  it('streams ephemeral deltas and replaces them atomically by message ID on commit', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        messages: [message({ id: 1 })],
        active_task: task(),
        event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
      }),
      'replace',
    )

    const delta1: SessionEvent = {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_1',
        role: 'assistant',
        delta: '你更倾向',
      },
    }
    const delta2: SessionEvent = {
      ...delta1,
      event_id: 'buf_1:4',
      seq: 4,
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_1',
        role: 'assistant',
        delta: '哪条地铁线？',
      },
    }

    state = applySessionEvent(state, delta1).state
    state = applySessionEvent(state, delta2).state
    assert.equal(state.tempMessages.tmp_1?.text, '你更倾向哪条地铁线？')

    // Replayed duplicate event must be ignored without duplicating delta text.
    const dup = applySessionEvent(state, delta2)
    assert.equal(dup.action, 'none')
    assert.equal(dup.state.tempMessages.tmp_1?.text, '你更倾向哪条地铁线？')

    const finalMsg = message({
      id: 2,
      role: 'assistant',
      kind: 'assistant',
      content: [{ type: 'text', text: '你更倾向靠近哪条地铁线？' }],
      usage: {
        input_tokens: 100,
        output_tokens: 20,
        total_tokens: 120,
        cache_read_tokens: null,
        cache_write_tokens: null,
      },
      stop_reason: 'stop',
    })
    const committed: SessionEvent = {
      event_id: 'buf_1:5',
      buffer_instance_id: 'buf_1',
      seq: 5,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: 'tmp_1',
        message: finalMsg,
      },
    }
    state = applySessionEvent(state, committed).state
    assert.equal(Object.keys(state.tempMessages).length, 0)
    assert.deepEqual(
      state.messages.map((m) => m.id),
      [1, 2],
    )
    assert.equal(state.contextMetrics?.latest_total_tokens, 120)
    assert.equal(state.contextMetrics?.total_usage?.total_tokens, 120)
    assert.equal(state.eventCursor?.seq, 5)
  })

  it('discards ephemeral bubble on message.discarded and records task failure', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        active_task: task(),
        event_cursor: { buffer_instance_id: 'buf_1', seq: 1 },
      }),
      'replace',
    )

    state = applySessionEvent(state, {
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_err',
        role: 'assistant',
        delta: '已收到请求，',
      },
    }).state
    assert.ok(state.tempMessages.tmp_err)

    state = applySessionEvent(state, {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.discarded',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_err',
        reason: 'model_error',
      },
    }).state
    assert.equal(state.tempMessages.tmp_err, undefined)

    state = applySessionEvent(state, {
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: {
        task: task({
          status: 'failed',
          error_code: 'injected_stream_error',
          error_message: '流中异常',
        }),
      },
    }).state
    assert.equal(state.activeTask, null)
    assert.equal(state.lastTaskError?.message, '流中异常')
  })

  it('requests resync on sync_required, buffer mismatch, or newer history_generation without mutating cursor', () => {
    const base = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        messages: [message({ id: 1 })],
        event_cursor: { buffer_instance_id: 'buf_1', seq: 5 },
      }),
      'replace',
    )

    const syncResult = applySessionEvent(base, {
      event_id: 'buf_2:1',
      buffer_instance_id: 'buf_2',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'sync_required',
      payload: {
        reason: 'buffer_instance_mismatch',
        current_cursor: { buffer_instance_id: 'buf_2', seq: 1 },
      },
    })
    assert.equal(syncResult.action, 'resync')
    assert.equal(syncResult.state.eventCursor?.buffer_instance_id, 'buf_1')
    assert.equal(syncResult.state.eventCursor?.seq, 5)
    assert.ok(syncResult.state.syncNotice)

    const staleGen = applySessionEvent(
      applySessionSnapshot(
        createEmptySessionState(),
        snapshot({
          history_generation: 2,
          session: summary({ history_generation: 2 }),
        }),
        'replace',
      ),
      {
        event_id: 'buf_1:6',
        buffer_instance_id: 'buf_1',
        seq: 6,
        session_id: 'sess_1',
        history_generation: 1,
        type: 'message.delta',
        payload: {
          task_id: 't_old',
          temp_message_id: 'tmp_old',
          role: 'assistant',
          delta: 'stale',
        },
      },
    )
    assert.equal(staleGen.action, 'none')
    assert.equal(Object.keys(staleGen.state.tempMessages).length, 0)

    const newerGen = applySessionEvent(base, {
      event_id: 'buf_1:6',
      buffer_instance_id: 'buf_1',
      seq: 6,
      session_id: 'sess_1',
      history_generation: 1,
      type: 'task.updated',
      payload: { task: task({ history_generation: 1 }) },
    })
    assert.equal(newerGen.action, 'resync')

    const wrongSession = applySessionEvent(base, {
      event_id: 'buf_1:6',
      buffer_instance_id: 'buf_1',
      seq: 6,
      session_id: 'sess_other',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 't_other',
        temp_message_id: 'tmp_other',
        role: 'assistant',
        delta: 'leak',
      },
    })
    assert.equal(wrongSession.action, 'none')
    assert.equal(Object.keys(wrongSession.state.tempMessages).length, 0)
  })

  it('requests the shared snapshot invalidation path when an event sequence has a gap', () => {
    const base = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 5 } }),
      'replace',
    )

    const result = applySessionEvent(base, {
      event_id: 'buf_1:7',
      buffer_instance_id: 'buf_1',
      seq: 7,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_gap',
        role: 'assistant',
        delta: '不可安全拼接',
      },
    })

    assert.equal(result.action, 'resync')
    assert.equal(result.reason, 'event_sequence_gap')
    assert.equal(result.state.eventCursor?.seq, 5)
    assert.equal(result.state.tempMessages.tmp_gap, undefined)
  })

  it('merges complete inbox updates once and never requeues a consumed or cancelled item', () => {
    const base = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
      'replace',
    )
    const queued = {
      id: 17,
      session_id: 'sess_1',
      task_id: 'task_1',
      client_request_id: 'req_1',
      text: '再补充预算',
      status: 'queued' as const,
      consumed_message_id: null,
      created_at: '2026-12-16T04:00:00.000000Z',
      consumed_at: null,
    }

    let state = applySessionEvent(base, {
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: { inbox_item: queued },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: {
        inbox_item: {
          ...queued,
          status: 'consumed',
          consumed_message_id: 8,
          consumed_at: '2026-12-16T04:00:01.000000Z',
        },
      },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: { inbox_item: queued },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: { inbox_item: { ...queued, status: 'cancelled' } },
    }).state
    const cancelled = { ...queued, id: 18, client_request_id: 'req_2' }
    state = applySessionEvent(state, {
      event_id: 'buf_1:5',
      buffer_instance_id: 'buf_1',
      seq: 5,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: { inbox_item: { ...cancelled, status: 'cancelled' } },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:6',
      buffer_instance_id: 'buf_1',
      seq: 6,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: { inbox_item: cancelled },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:7',
      buffer_instance_id: 'buf_1',
      seq: 7,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'inbox.updated',
      payload: {
        inbox_item: { ...queued, id: 19, session_id: 'sess_other' },
      },
    }).state

    assert.equal(state.inboxItems.length, 2)
    assert.equal(
      state.inboxItems.find((item) => item.id === 17)?.status,
      'consumed',
    )
    assert.equal(
      state.inboxItems.find((item) => item.id === 17)?.consumed_message_id,
      8,
    )
    assert.equal(
      state.inboxItems.find((item) => item.id === 18)?.status,
      'cancelled',
    )
    assert.equal(state.eventCursor?.seq, 7)
  })

  it('keeps interleaved tool progress paired by call ID when results complete out of order', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        messages: [
          message({
            id: 1,
            role: 'assistant',
            kind: 'assistant',
            content: [
              {
                type: 'tool_call',
                id: 'call_a',
                name: 'search_listings',
                arguments: { scope: 'workspace' },
              },
              {
                type: 'tool_call',
                id: 'call_b',
                name: 'rental_knowledge',
                arguments: { question: '押金规定' },
              },
            ],
          }),
        ],
        active_task: task(),
        event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
      }),
      'replace',
    )

    const progress = (seq: number, index: number, callId: string) =>
      applySessionEvent(state, {
        event_id: `buf_1:${seq}`,
        buffer_instance_id: 'buf_1',
        seq,
        session_id: 'sess_1',
        history_generation: 0,
        type: 'tool.progress',
        payload: {
          task_id: 'task_1',
          batch_message_id: 1,
          call_index: index,
          tool_call_id: callId,
          tool_name: index === 0 ? 'search_listings' : 'rental_knowledge',
          status: 'completed',
          completion_order: index === 0 ? 2 : 1,
        },
      })

    state = progress(1, 0, 'call_a').state
    state = progress(2, 1, 'call_b').state
    assert.equal(Object.keys(state.toolProgress).length, 2)
    assert.deepEqual(
      Object.values(state.toolProgress).map((entry) => [
        entry.toolCallId,
        entry.completionOrder,
      ]),
      [
        ['call_a', 2],
        ['call_b', 1],
      ],
    )

    state = applySessionEvent(state, {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: message({
          id: 2,
          role: 'tool_result',
          kind: 'tool_result',
          content: [
            {
              type: 'tool_result',
              tool_call_id: 'call_a',
              name: 'search_listings',
              content: '查到 2 套房源',
              is_error: false,
            },
          ],
          details: {
            tool_call_id: 'call_a',
            call_index: 0,
            tool_name: 'search_listings',
          },
        }),
      },
    }).state

    assert.deepEqual(
      Object.values(state.toolProgress).map((entry) => entry.toolCallId),
      ['call_b'],
    )
  })

  it('merges older history pages cleanly by ID without losing newer live cursor or active task', () => {
    const liveTask = task({ status: 'running' })
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        messages: [
          message({ id: 5 }),
          message({ id: 6, role: 'assistant', kind: 'assistant' }),
        ],
        has_more: true,
        next_before_message_id: 5,
        active_task: liveTask,
        event_cursor: { buffer_instance_id: 'buf_1', seq: 10 },
      }),
      'replace',
    )

    state = applySessionSnapshot(
      state,
      snapshot({
        messages: [
          message({ id: 1 }),
          message({ id: 2, role: 'assistant', kind: 'assistant' }),
          message({ id: 5 }),
        ],
        has_more: false,
        next_before_message_id: null,
        active_task: null,
        event_cursor: { buffer_instance_id: 'buf_1', seq: 8 },
      }),
      'prepend',
    )

    assert.deepEqual(
      state.messages.map((m) => m.id),
      [1, 2, 5, 6],
    )
    assert.equal(state.hasMore, false)
    assert.equal(state.nextBeforeMessageId, null)
    assert.equal(state.activeTask?.id, 'task_1')
    assert.equal(state.eventCursor?.seq, 10)
  })

  it('drops stale or mismatched-generation prepend pagination snapshots without overwriting current state', () => {
    const current = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        session: summary({ id: 'sess_1', history_generation: 2 }),
        history_generation: 2,
        messages: [message({ id: 20 }), message({ id: 21 })],
        has_more: true,
        next_before_message_id: 20,
        active_task: task({ id: 'task_2', history_generation: 2 }),
        event_cursor: { buffer_instance_id: 'buf_2', seq: 8 },
      }),
      'replace',
    )

    // Older generation pagination result must never overwrite or bring back deleted messages.
    const afterStaleGen = applySessionSnapshot(
      current,
      snapshot({
        session: summary({ id: 'sess_1', history_generation: 1 }),
        history_generation: 1,
        messages: [message({ id: 5 }), message({ id: 6 })],
        has_more: false,
        next_before_message_id: null,
        active_task: null,
        event_cursor: { buffer_instance_id: 'buf_1', seq: 3 },
      }),
      'prepend',
    )
    assert.equal(afterStaleGen, current)
    assert.equal(afterStaleGen.historyGeneration, 2)
    assert.deepEqual(
      afterStaleGen.messages.map((m) => m.id),
      [20, 21],
    )
    assert.equal(afterStaleGen.hasMore, true)
    assert.equal(afterStaleGen.nextBeforeMessageId, 20)
    assert.equal(afterStaleGen.eventCursor?.buffer_instance_id, 'buf_2')
    assert.equal(afterStaleGen.activeTask?.id, 'task_2')

    // Newer generation partial prepend page must not replace current snapshot either.
    const afterNewerGen = applySessionSnapshot(
      current,
      snapshot({
        session: summary({ id: 'sess_1', history_generation: 3 }),
        history_generation: 3,
        messages: [message({ id: 1 })],
        has_more: false,
        next_before_message_id: null,
        active_task: null,
        event_cursor: { buffer_instance_id: 'buf_3', seq: 1 },
      }),
      'prepend',
    )
    assert.equal(afterNewerGen, current)

    // Mismatched session ID prepend page must be ignored completely.
    const afterOtherSession = applySessionSnapshot(
      current,
      snapshot({
        session: summary({ id: 'sess_other', history_generation: 2 }),
        history_generation: 2,
        messages: [message({ id: 1, session_id: 'sess_other' })],
      }),
      'prepend',
    )
    assert.equal(afterOtherSession, current)
  })

  it('reuses client_request_id for identical retries and invalidates on content or generation change', () => {
    let counter = 0
    const nextId = () => `req_${(counter += 1)}`
    const img: MessageAttachmentInput = {
      filename: 'plan.png',
      mime_type: 'image/png',
      data_base64: 'AAAA',
    }

    const first = prepareDraftSubmission(
      null,
      {
        sessionId: 'sess_1',
        historyGeneration: 0,
        text: ' 帮我筛选滨江 ',
        attachments: [img],
      },
      nextId,
    )
    assert.equal(first.clientRequestId, 'req_1')

    const retry = prepareDraftSubmission(
      first,
      {
        sessionId: 'sess_1',
        historyGeneration: 0,
        text: '帮我筛选滨江',
        attachments: [{ ...img }],
      },
      nextId,
    )
    assert.equal(retry.clientRequestId, 'req_1')

    const changedText = prepareDraftSubmission(
      first,
      {
        sessionId: 'sess_1',
        historyGeneration: 0,
        text: '改成西湖区',
        attachments: [{ ...img }],
      },
      nextId,
    )
    assert.equal(changedText.clientRequestId, 'req_2')

    const changedGen = prepareDraftSubmission(
      first,
      {
        sessionId: 'sess_1',
        historyGeneration: 1,
        text: '帮我筛选滨江',
        attachments: [{ ...img }],
      },
      nextId,
    )
    assert.equal(changedGen.clientRequestId, 'req_3')

    assert.equal(invalidatePendingOnGenerationChange(first, 0), first)
    assert.equal(invalidatePendingOnGenerationChange(first, 1), null)
  })

  it('does not mark deduplicated completed replay as activeTask and preserves cursor forward progress', () => {
    const state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 9 } }),
      'replace',
    )
    const { state: next } = applySendMessageResponse(state, {
      accepted: true,
      deduplicated: true,
      history_generation: 0,
      task: task({ status: 'completed' }),
      user_message: message({ id: 1 }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
    })
    assert.equal(next.activeTask, null)
    assert.equal(next.eventCursor?.seq, 9)
    assert.deepEqual(
      next.messages.map((m) => m.id),
      [1],
    )
  })

  it('ignores delayed 202 running receipt after SSE terminal state or newer task without advancing eventCursor', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
      'replace',
    )

    // SSE delivers running -> user -> assistant -> completed before HTTP 202 arrives.
    state = applySessionEvent(state, {
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: { task: task({ id: 'task_1', status: 'running' }) },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: message({ id: 1, task_id: 'task_1' }),
      },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: message({
          id: 2,
          task_id: 'task_1',
          role: 'assistant',
          kind: 'assistant',
        }),
      },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: { task: task({ id: 'task_1', status: 'completed' }) },
    }).state

    const afterDelayedCompleted = applySendMessageResponse(state, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_1', status: 'running' }),
      user_message: message({ id: 1, task_id: 'task_1' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
    })
    assert.equal(afterDelayedCompleted.action, 'none')
    assert.equal(afterDelayedCompleted.state.activeTask, null)
    assert.equal(afterDelayedCompleted.state.eventCursor?.seq, 4)
    assert.deepEqual(
      afterDelayedCompleted.state.messages.map((m) => m.id),
      [1, 2],
    )

    // Failed task terminal error must survive a delayed 202 running receipt.
    let failedState = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
      'replace',
    )
    failedState = applySessionEvent(failedState, {
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: {
        task: task({
          id: 'task_fail',
          status: 'failed',
          error_code: 'model_error',
          error_message: '模型出错',
        }),
      },
    }).state
    const afterDelayedFailed = applySendMessageResponse(failedState, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_fail', status: 'running' }),
      user_message: message({ id: 1, task_id: 'task_fail' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 1 },
    })
    assert.equal(afterDelayedFailed.state.activeTask, null)
    assert.equal(afterDelayedFailed.state.lastTaskError?.message, '模型出错')

    // Delayed 202 running for task_1 must not overwrite active task_2 or waiting_approval.
    const withTask2 = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        active_task: task({
          id: 'task_2',
          status: 'waiting_approval',
          step_count: 1,
        }),
        event_cursor: { buffer_instance_id: 'buf_1', seq: 7 },
      }),
      'replace',
    )
    const afterOtherTask = applySendMessageResponse(withTask2, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_1', status: 'running' }),
      user_message: message({ id: 1, task_id: 'task_1' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
    })
    assert.equal(afterOtherTask.state.activeTask?.id, 'task_2')
    assert.equal(afterOtherTask.state.activeTask?.status, 'waiting_approval')

    const afterDowngrade = applySendMessageResponse(withTask2, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_2', status: 'running', step_count: 0 }),
      user_message: message({ id: 3, task_id: 'task_2' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 9 },
    })
    assert.equal(afterDowngrade.state.activeTask?.status, 'waiting_approval')
    assert.equal(afterDowngrade.state.activeTask?.step_count, 1)
    assert.equal(afterDowngrade.state.eventCursor?.seq, 7)

    // Snapshot with active_task: null and user#1 marks task_1 finished so delayed 202 cannot resurrect it.
    const afterResyncNull = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({
        messages: [message({ id: 1, task_id: 'task_1' })],
        active_task: null,
        event_cursor: { buffer_instance_id: 'buf_1', seq: 3 },
      }),
      'resync',
    )
    const afterResyncDelayed = applySendMessageResponse(afterResyncNull, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_1', status: 'running' }),
      user_message: message({ id: 1, task_id: 'task_1' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
    })
    assert.equal(afterResyncDelayed.state.activeTask, null)
  })

  it('does not advance unconsumed eventCursor on 202 or deduplicated 200 replay so unread SSE assistant message is not skipped', () => {
    let state = applySessionSnapshot(
      createEmptySessionState(),
      snapshot({ event_cursor: { buffer_instance_id: 'buf_1', seq: 0 } }),
      'replace',
    )

    // Normal 202 arrives before SSE seq 1..5.
    const accepted = applySendMessageResponse(state, {
      accepted: true,
      deduplicated: false,
      history_generation: 0,
      task: task({ id: 'task_1', status: 'running' }),
      user_message: message({ id: 1, task_id: 'task_1' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 2 },
    })
    assert.equal(accepted.action, 'none')
    assert.equal(accepted.state.activeTask?.id, 'task_1')
    assert.equal(accepted.state.eventCursor?.seq, 0)

    // Deduplicated 200 replay arrives before unread SSE seq 1..5.
    const replay = applySendMessageResponse(state, {
      accepted: true,
      deduplicated: true,
      history_generation: 0,
      task: task({ id: 'task_1', status: 'completed' }),
      user_message: message({ id: 1, task_id: 'task_1' }),
      event_cursor: { buffer_instance_id: 'buf_1', seq: 5 },
    })
    assert.equal(replay.action, 'resync')
    assert.equal(replay.state.eventCursor?.seq, 0)
    assert.equal(replay.state.activeTask, null)
    assert.deepEqual(
      replay.state.messages.map((m) => m.id),
      [1],
    )

    // Feed unread SSE stream seq 1..5 after replay: must not resurrect task_1, must insert assistant #2 once, and leave no temp bubbles.
    state = replay.state
    state = applySessionEvent(state, {
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: { task: task({ id: 'task_1', status: 'running' }) },
    }).state
    assert.equal(state.activeTask, null)

    state = applySessionEvent(state, {
      event_id: 'buf_1:2',
      buffer_instance_id: 'buf_1',
      seq: 2,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: null,
        message: message({ id: 1, task_id: 'task_1' }),
      },
    }).state
    assert.deepEqual(
      state.messages.map((m) => m.id),
      [1],
    )

    state = applySessionEvent(state, {
      event_id: 'buf_1:3',
      buffer_instance_id: 'buf_1',
      seq: 3,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.delta',
      payload: {
        task_id: 'task_1',
        temp_message_id: 'tmp_1',
        role: 'assistant',
        delta: '残影',
      },
    }).state
    assert.equal(Object.keys(state.tempMessages).length, 0)

    state = applySessionEvent(state, {
      event_id: 'buf_1:4',
      buffer_instance_id: 'buf_1',
      seq: 4,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'message.committed',
      payload: {
        replaces_temp_message_id: 'tmp_1',
        message: message({
          id: 2,
          task_id: 'task_1',
          role: 'assistant',
          kind: 'assistant',
          content: [{ type: 'text', text: '正式助手回复' }],
        }),
      },
    }).state
    state = applySessionEvent(state, {
      event_id: 'buf_1:5',
      buffer_instance_id: 'buf_1',
      seq: 5,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: { task: task({ id: 'task_1', status: 'completed' }) },
    }).state

    assert.deepEqual(
      state.messages.map((m) => m.id),
      [1, 2],
    )
    assert.equal(state.activeTask, null)
    assert.equal(state.eventCursor?.seq, 5)
    assert.equal(Object.keys(state.tempMessages).length, 0)
  })

  it('maps 409/503 send errors to preserve-input, no-auto-resend policies', () => {
    assert.deepEqual(resolveSendErrorAction(409, 'stale_history_generation'), {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(409, 'request_id_conflict'), {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(409, 'active_task_exists'), {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(503, 'model_not_configured'), {
      keepInput: true,
      keepRequestId: false,
      refetch: false,
      markUnconfigured: true,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(503, 'dispatch_failed'), {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(503, 'database_unavailable'), {
      keepInput: true,
      keepRequestId: true,
      refetch: false,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
    assert.deepEqual(resolveSendErrorAction(undefined, undefined), {
      keepInput: true,
      keepRequestId: true,
      refetch: false,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    })
  })
})
