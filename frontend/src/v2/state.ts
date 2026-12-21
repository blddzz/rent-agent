import {
  extractToolResultIdentity,
  getToolProgressStatusRank,
  hasCommittedToolResult,
  makeToolProgressKey,
  mergeSourceStatuses,
  normalizeToolProgressStatus,
  parseSourceStatus,
  resolveBatchMessageIdForToolResult,
} from './toolDisplay'
import {
  ACTIVE_TASK_STATUSES,
  type ApprovalView,
  type CompactionSummaryView,
  type ContextMetricsView,
  type EventCursorView,
  type InboxItemView,
  type InterruptedTaskView,
  type MessageAttachmentInput,
  type MessageView,
  type PendingDraftSubmission,
  type SendMessageResponse,
  type SessionEvent,
  type SessionSummary,
  type SessionView,
  type StreamConnectionState,
  type TaskErrorNotice,
  type TaskView,
  type TempAssistantMessage,
  type TokenUsage,
  type ToolProgressEntry,
} from './types'

export interface V2SessionState {
  session: SessionSummary | null
  messages: MessageView[]
  hasMore: boolean
  nextBeforeMessageId: number | null
  activeTask: TaskView | null
  decidingId: string | null
  pendingApproval: ApprovalView | null
  approvalHistory: ApprovalView[]
  inboxItems: InboxItemView[]
  compactionSummary: CompactionSummaryView | null
  contextMetrics: ContextMetricsView | null
  historyGeneration: number
  eventCursor: EventCursorView | null
  modelConfigured: boolean
  modelConfigHint: string | null
  tempMessages: Record<string, TempAssistantMessage>
  toolProgress: Record<string, ToolProgressEntry>
  terminalTaskIds: readonly string[]
  lastTaskError: TaskErrorNotice | null
  syncNotice: string | null
  connectionState: StreamConnectionState
}

export type SessionEventAction = 'none' | 'resync'

export interface ApplySessionEventResult {
  state: V2SessionState
  action: SessionEventAction
  reason?: string
}

export interface SendErrorAction {
  keepInput: boolean
  keepRequestId: boolean
  refetch: boolean
  markUnconfigured: boolean
  markArchived: boolean
  autoResend: false
}

export function createEmptySessionState(options?: {
  modelConfigured?: boolean
  modelConfigHint?: string | null
}): V2SessionState {
  return {
    session: null,
    messages: [],
    hasMore: false,
    nextBeforeMessageId: null,
    activeTask: null,
    decidingId: null,
    pendingApproval: null,
    approvalHistory: [],
    inboxItems: [],
    compactionSummary: null,
    contextMetrics: null,
    historyGeneration: 0,
    eventCursor: null,
    modelConfigured: options?.modelConfigured ?? true,
    modelConfigHint: options?.modelConfigHint ?? null,
    tempMessages: {},
    toolProgress: {},
    terminalTaskIds: [],
    lastTaskError: null,
    syncNotice: null,
    connectionState: 'idle',
  }
}

export function sortMessagesById(
  messages: readonly MessageView[],
): MessageView[] {
  const byId = new Map<number, MessageView>()
  for (const item of messages) {
    byId.set(item.id, item)
  }
  return [...byId.values()].sort((a, b) => a.id - b.id)
}

function upsertMessage(
  messages: readonly MessageView[],
  incoming: MessageView,
): { messages: MessageView[]; inserted: boolean } {
  const existingIdx = messages.findIndex((item) => item.id === incoming.id)
  if (existingIdx >= 0) {
    const next = [...messages]
    next[existingIdx] = incoming
    return { messages: next, inserted: false }
  }
  const next = [...messages, incoming].sort((a, b) => a.id - b.id)
  return { messages: next, inserted: true }
}

function insertMessageIfMissing(
  messages: readonly MessageView[],
  incoming: MessageView,
): MessageView[] {
  if (messages.some((item) => item.id === incoming.id)) {
    return messages as MessageView[]
  }
  return [...messages, incoming].sort((a, b) => a.id - b.id)
}

const MAX_TERMINAL_TASK_IDS = 256

function recordTerminalTaskId(
  ids: readonly string[],
  taskId: string,
): readonly string[] {
  if (!taskId || ids.includes(taskId)) return ids
  const next = [...ids, taskId]
  return next.length > MAX_TERMINAL_TASK_IDS
    ? next.slice(next.length - MAX_TERMINAL_TASK_IDS)
    : next
}

function collectTerminalTaskIdsFromSnapshot(
  current: V2SessionState,
  view: SessionView,
  mode: 'replace' | 'resync',
): readonly string[] {
  const activeId = view.active_task?.id ?? null
  const reset =
    mode === 'replace' ||
    current.session?.id !== view.session.id ||
    current.historyGeneration !== view.history_generation
  const seen = new Set<string>(reset ? [] : current.terminalTaskIds)
  if (
    mode === 'resync' &&
    !reset &&
    current.activeTask &&
    current.activeTask.id !== activeId
  ) {
    seen.add(current.activeTask.id)
  }
  for (const msg of view.messages) {
    if (msg.task_id && msg.task_id !== activeId) {
      seen.add(msg.task_id)
    }
  }
  if (
    view.last_interrupted_task?.id &&
    view.last_interrupted_task.id !== activeId
  ) {
    seen.add(view.last_interrupted_task.id)
  }
  if (activeId) {
    seen.delete(activeId)
  }
  const values = [...seen]
  return values.length > MAX_TERMINAL_TASK_IDS
    ? values.slice(values.length - MAX_TERMINAL_TASK_IDS)
    : values
}

function isTaskKnownTerminal(state: V2SessionState, taskId: string): boolean {
  return (
    state.terminalTaskIds.includes(taskId) ||
    state.lastTaskError?.taskId === taskId
  )
}

function hasNewerOtherTaskMessage(
  messages: readonly MessageView[],
  messageId: number,
  taskId: string,
): boolean {
  return messages.some(
    (msg) =>
      msg.id > messageId && msg.task_id !== null && msg.task_id !== taskId,
  )
}

function shouldReplaceActiveTask(
  current: TaskView,
  incoming: TaskView,
): boolean {
  if (current.id !== incoming.id) return false

  if (current.stop_requested && !incoming.stop_requested) {
    return false
  }
  if (incoming.step_count < current.step_count) {
    return false
  }
  const currentTs = Date.parse(current.updated_at)
  const incomingTs = Date.parse(incoming.updated_at)
  if (
    !Number.isNaN(currentTs) &&
    !Number.isNaN(incomingTs) &&
    incomingTs < currentTs
  ) {
    return false
  }
  return true
}

function addTokenUsage(base: TokenUsage | null, delta: TokenUsage): TokenUsage {
  if (!base) return { ...delta }
  const cacheRead =
    base.cache_read_tokens !== null || delta.cache_read_tokens !== null
      ? (base.cache_read_tokens ?? 0) + (delta.cache_read_tokens ?? 0)
      : null
  const cacheWrite =
    base.cache_write_tokens !== null || delta.cache_write_tokens !== null
      ? (base.cache_write_tokens ?? 0) + (delta.cache_write_tokens ?? 0)
      : null
  return {
    input_tokens: base.input_tokens + delta.input_tokens,
    output_tokens: base.output_tokens + delta.output_tokens,
    total_tokens: base.total_tokens + delta.total_tokens,
    cache_read_tokens: cacheRead,
    cache_write_tokens: cacheWrite,
  }
}

function deriveTaskError(task: TaskView): TaskErrorNotice | null {
  if (task.status === 'failed') {
    return {
      taskId: task.id,
      status: 'failed',
      code: task.error_code,
      message: task.error_message || '本轮任务执行失败，请核对后重试。',
    }
  }
  if (task.status === 'interrupted') {
    return {
      taskId: task.id,
      status: 'interrupted',
      code: task.error_code,
      message:
        task.error_message || '本轮任务已中断，请核对工作区最新状态后再继续。',
    }
  }
  return null
}

function deriveInterruptedTaskError(
  task: InterruptedTaskView | null | undefined,
): TaskErrorNotice | null {
  if (!task || task.status !== 'interrupted') return null
  return {
    taskId: task.id,
    status: 'interrupted',
    code: task.error_code ?? null,
    message:
      task.error_message || '本轮任务已中断，请核对工作区最新状态后再继续。',
  }
}

function removeTempByTaskId(
  tempMessages: Record<string, TempAssistantMessage>,
  taskId: string,
): Record<string, TempAssistantMessage> {
  let changed = false
  const next: Record<string, TempAssistantMessage> = {}
  for (const [id, entry] of Object.entries(tempMessages)) {
    if (entry.taskId === taskId) {
      changed = true
      continue
    }
    next[id] = entry
  }
  return changed ? next : tempMessages
}

function removeTempById(
  tempMessages: Record<string, TempAssistantMessage>,
  tempId: string | null | undefined,
): Record<string, TempAssistantMessage> {
  if (!tempId || !(tempId in tempMessages)) return tempMessages
  const next = { ...tempMessages }
  delete next[tempId]
  return next
}

function removeToolProgressByTaskId(
  toolProgress: Record<string, ToolProgressEntry>,
  taskId: string,
): Record<string, ToolProgressEntry> {
  let changed = false
  const next: Record<string, ToolProgressEntry> = {}
  for (const [key, entry] of Object.entries(toolProgress)) {
    if (entry.taskId === taskId) {
      changed = true
      continue
    }
    next[key] = entry
  }
  return changed ? next : toolProgress
}

function removeToolProgressForCommittedMessage(
  toolProgress: Record<string, ToolProgressEntry>,
  messages: readonly MessageView[],
  committedMessage: MessageView,
): Record<string, ToolProgressEntry> {
  if (committedMessage.role !== 'tool_result') return toolProgress
  const identity = extractToolResultIdentity(committedMessage)
  if (
    !identity.taskId ||
    (identity.toolCallId === '' && identity.callIndex === null)
  ) {
    return toolProgress
  }
  const resolvedBatchId = resolveBatchMessageIdForToolResult(
    messages,
    committedMessage,
  )
  let changed = false
  const next: Record<string, ToolProgressEntry> = {}
  for (const [key, entry] of Object.entries(toolProgress)) {
    const matchesTask = entry.taskId === identity.taskId
    const matchesBatch =
      resolvedBatchId === null || entry.batchMessageId === resolvedBatchId
    const matchesCallId =
      identity.toolCallId === '' || entry.toolCallId === identity.toolCallId
    const matchesIndex =
      identity.callIndex === null || entry.callIndex === identity.callIndex
    if (matchesTask && matchesBatch && matchesCallId && matchesIndex) {
      changed = true
      continue
    }
    next[key] = entry
  }
  return changed ? next : toolProgress
}

function applyToolProgressPayload(
  current: V2SessionState,
  event: SessionEvent,
): Record<string, ToolProgressEntry> {
  const payload = event.payload
  const taskId = typeof payload.task_id === 'string' ? payload.task_id : ''
  const batchMessageId =
    typeof payload.batch_message_id === 'number' &&
    Number.isFinite(payload.batch_message_id)
      ? payload.batch_message_id
      : null
  const callIndex =
    typeof payload.call_index === 'number' &&
    Number.isFinite(payload.call_index)
      ? payload.call_index
      : null
  const toolCallId =
    typeof payload.tool_call_id === 'string' ? payload.tool_call_id : ''
  const toolName =
    typeof payload.tool_name === 'string' ? payload.tool_name : ''
  if (!taskId || batchMessageId === null || callIndex === null || !toolName) {
    return current.toolProgress
  }
  if (isTaskKnownTerminal(current, taskId)) {
    return current.toolProgress
  }
  if (
    hasCommittedToolResult(current.messages, {
      taskId,
      batchMessageId,
      callIndex,
      toolCallId,
    })
  ) {
    return current.toolProgress
  }

  const key = makeToolProgressKey(taskId, batchMessageId, callIndex, toolCallId)
  const existing = current.toolProgress[key]
  const status = normalizeToolProgressStatus(payload.status)
  const incomingRank = getToolProgressStatusRank(status)
  if (existing && incomingRank < getToolProgressStatusRank(existing.status)) {
    return current.toolProgress
  }

  const rawDetails = isPlainObject(payload.details) ? payload.details : null
  const rawScope = rawDetails?.scope
  const scope =
    rawScope === 'workspace' || rawScope === 'platform'
      ? rawScope
      : (existing?.scope ?? null)
  const providers =
    rawDetails && Array.isArray(rawDetails.providers)
      ? rawDetails.providers.filter(
          (item): item is string => typeof item === 'string',
        )
      : (existing?.providers ?? [])
  const city =
    rawDetails && typeof rawDetails.city === 'string'
      ? rawDetails.city
      : (existing?.city ?? null)
  const keyword =
    rawDetails && typeof rawDetails.keyword === 'string'
      ? rawDetails.keyword
      : (existing?.keyword ?? null)
  const candidateCount =
    rawDetails &&
    typeof rawDetails.candidate_count === 'number' &&
    Number.isFinite(rawDetails.candidate_count)
      ? rawDetails.candidate_count
      : (existing?.candidateCount ?? null)
  const parsedSourceStatus = rawDetails
    ? parseSourceStatus(rawDetails.source_status)
    : null
  const sourceStatuses = parsedSourceStatus
    ? mergeSourceStatuses(existing?.sourceStatuses ?? [], parsedSourceStatus)
    : (existing?.sourceStatuses ?? [])
  const completionOrder =
    typeof payload.completion_order === 'number' &&
    Number.isFinite(payload.completion_order)
      ? payload.completion_order
      : (existing?.completionOrder ?? null)
  const durationMs =
    typeof payload.duration_ms === 'number' &&
    Number.isFinite(payload.duration_ms)
      ? payload.duration_ms
      : (existing?.durationMs ?? null)
  const stepNumber =
    typeof payload.step_number === 'number' &&
    Number.isFinite(payload.step_number)
      ? payload.step_number
      : (existing?.stepNumber ?? null)
  const summary =
    typeof payload.summary === 'string' && payload.summary.trim() !== ''
      ? payload.summary
      : (existing?.summary ?? null)
  const stage =
    typeof payload.stage === 'string' && payload.stage.trim() !== ''
      ? payload.stage
      : (existing?.stage ?? status)
  const rawIsError = Boolean(payload.is_error) || status === 'failed'
  const isError =
    existing && incomingRank === getToolProgressStatusRank(existing.status)
      ? existing.isError || rawIsError
      : rawIsError

  return {
    ...current.toolProgress,
    [key]: {
      key,
      taskId,
      batchMessageId,
      stepNumber,
      toolCallId,
      toolName,
      callIndex,
      completionOrder,
      status,
      stage,
      summary,
      scope,
      providers,
      city,
      keyword,
      candidateCount,
      sourceStatuses,
      isError,
      durationMs,
      firstSeq: existing?.firstSeq ?? event.seq,
      lastSeq: event.seq,
    },
  }
}

function advanceUpdatedAt(
  session: SessionSummary | null,
  candidateIso: string,
): SessionSummary | null {
  if (!session) return null
  const currentTs = Date.parse(session.updated_at)
  const candidateTs = Date.parse(candidateIso)
  if (
    !Number.isNaN(candidateTs) &&
    (Number.isNaN(currentTs) || candidateTs > currentTs)
  ) {
    return { ...session, updated_at: candidateIso }
  }
  return session
}

export function formatSyncReason(reason: string | undefined): string {
  switch (reason) {
    case 'buffer_instance_mismatch':
      return '检测到服务端事件流已重启，正在重新同步会话状态。'
    case 'buffer_rolled_over':
    case 'cursor_expired':
    case 'cursor_out_of_range':
      return '事件缓冲已滚动，正在重新同步最新数据库状态。'
    case 'cursor_ahead':
    case 'invalid_cursor':
      return '事件游标无效，正在重新同步最新数据库状态。'
    case 'subscriber_overflow':
      return '实时事件过多，正在重新同步最新数据库状态。'
    case 'event_sequence_gap':
      return '检测到事件序号缺失，正在重新同步最新数据库状态。'
    case 'history_generation_changed':
      return '会话历史代次已更新，正在重新同步；待发输入已保留且不会自动重发。'
    case 'deduplicated_replay':
      return '检测到重复提交回执，正在同步最新会话状态。'
    default:
      return '正在与服务端数据库重新同步会话状态。'
  }
}

/** Mark the live projection stale and ask the controller to replace it from a snapshot. */
export function invalidateSessionForSync(
  current: V2SessionState,
  reason: string,
): ApplySessionEventResult {
  return {
    state: {
      ...current,
      syncNotice: formatSyncReason(reason),
      connectionState: 'syncing',
    },
    action: 'resync',
    reason,
  }
}

export function applySessionSnapshot(
  current: V2SessionState,
  view: SessionView,
  mode: 'replace' | 'prepend' | 'resync',
): V2SessionState {
  if (mode === 'prepend') {
    if (
      !current.session ||
      current.session.id !== view.session.id ||
      view.history_generation !== current.historyGeneration ||
      view.session.history_generation !== current.historyGeneration
    ) {
      return current
    }
    return {
      ...current,
      messages: sortMessagesById([...view.messages, ...current.messages]),
      hasMore: view.has_more,
      nextBeforeMessageId: view.next_before_message_id,
      modelConfigured: view.model_configured,
      modelConfigHint: view.model_config_hint,
    }
  }

  const resetContext =
    mode === 'replace' ||
    current.session?.id !== view.session.id ||
    current.historyGeneration !== view.history_generation
  const snapshotInterrupted =
    view.active_task === null
      ? deriveInterruptedTaskError(view.last_interrupted_task)
      : null
  let nextLastTaskError: TaskErrorNotice | null
  if (view.active_task !== null) {
    nextLastTaskError = null
  } else if (snapshotInterrupted !== null) {
    nextLastTaskError = snapshotInterrupted
  } else if (resetContext) {
    nextLastTaskError = null
  } else if (
    view.last_interrupted_task === null &&
    current.lastTaskError?.status === 'interrupted'
  ) {
    nextLastTaskError = null
  } else {
    nextLastTaskError = current.lastTaskError
  }

  return {
    ...current,
    session: view.session,
    messages: sortMessagesById(view.messages),
    hasMore: view.has_more,
    nextBeforeMessageId: view.next_before_message_id,
    activeTask: view.active_task,
    pendingApproval: view.pending_approval,
    approvalHistory: view.approval_history,
    inboxItems: view.inbox_items,
    compactionSummary: view.compaction_summary,
    contextMetrics: view.context_metrics,
    historyGeneration: view.history_generation,
    eventCursor: view.event_cursor,
    modelConfigured: view.model_configured,
    modelConfigHint: view.model_config_hint,
    tempMessages: {},
    toolProgress: {},
    terminalTaskIds: collectTerminalTaskIdsFromSnapshot(current, view, mode),
    lastTaskError: nextLastTaskError,
    syncNotice: null,
  }
}

export function applySendMessageResponse(
  current: V2SessionState,
  response: SendMessageResponse,
): ApplySessionEventResult {
  if (!current.session || current.session.id !== response.task.session_id) {
    return { state: current, action: 'none' }
  }
  if (response.history_generation !== current.historyGeneration) {
    return invalidateSessionForSync(current, 'history_generation_changed')
  }

  const messages = insertMessageIfMissing(
    current.messages,
    response.user_message,
  )
  const incomingTask = response.task
  const isTaskActive = ACTIVE_TASK_STATUSES.has(incomingTask.status)
  const knownTerminal = isTaskKnownTerminal(current, incomingTask.id)
  const hasOtherActiveTask =
    current.activeTask !== null && current.activeTask.id !== incomingTask.id
  const hasLaterTask = hasNewerOtherTaskMessage(
    messages,
    response.user_message.id,
    incomingTask.id,
  )

  let activeTask = current.activeTask
  let terminalTaskIds = current.terminalTaskIds
  let tempMessages = current.tempMessages
  let toolProgress = current.toolProgress
  let lastTaskError = current.lastTaskError

  if (!isTaskActive) {
    terminalTaskIds = recordTerminalTaskId(terminalTaskIds, incomingTask.id)
    tempMessages = removeTempByTaskId(tempMessages, incomingTask.id)
    toolProgress = removeToolProgressByTaskId(toolProgress, incomingTask.id)
    if (activeTask?.id === incomingTask.id) {
      activeTask = null
    }
    if (!hasOtherActiveTask && !hasLaterTask) {
      lastTaskError =
        deriveTaskError(incomingTask) ??
        (lastTaskError?.taskId === incomingTask.id ? null : lastTaskError)
    }
  } else if (!knownTerminal && !hasOtherActiveTask && !hasLaterTask) {
    if (!activeTask) {
      activeTask = incomingTask
      lastTaskError = null
    } else if (
      !(
        activeTask.status === 'waiting_approval' &&
        incomingTask.status === 'running'
      ) &&
      shouldReplaceActiveTask(activeTask, incomingTask)
    ) {
      activeTask = incomingTask
      lastTaskError = null
    }
  }

  const baseState: V2SessionState = {
    ...current,
    session: advanceUpdatedAt(current.session, incomingTask.updated_at),
    messages,
    activeTask,
    terminalTaskIds,
    tempMessages,
    toolProgress,
    lastTaskError,
    // Never advance the SSE consumption cursor from an HTTP receipt.
    eventCursor: current.eventCursor,
  }

  if (response.deduplicated) {
    return {
      state: {
        ...baseState,
        syncNotice: formatSyncReason('deduplicated_replay'),
        connectionState: 'syncing',
      },
      action: 'resync',
      reason: 'deduplicated_replay',
    }
  }

  if (
    current.eventCursor &&
    response.event_cursor.buffer_instance_id !==
      current.eventCursor.buffer_instance_id
  ) {
    return invalidateSessionForSync(baseState, 'buffer_instance_mismatch')
  }

  return {
    state: baseState,
    action: 'none',
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function mergeInboxItem(
  items: readonly InboxItemView[],
  incoming: InboxItemView,
): InboxItemView[] {
  const index = items.findIndex((item) => item.id === incoming.id)
  if (index < 0) return [...items, incoming].sort((a, b) => a.id - b.id)

  const previous = items[index]!
  if (
    previous.status !== 'queued' &&
    (incoming.status === 'queued' || incoming.status !== previous.status)
  ) {
    return items as InboxItemView[]
  }
  const next = [...items]
  next[index] = incoming
  return next
}

function parseInboxItem(value: unknown): InboxItemView | null {
  if (!isPlainObject(value)) return null
  if (
    typeof value.id !== 'number' ||
    !Number.isFinite(value.id) ||
    typeof value.session_id !== 'string' ||
    typeof value.task_id !== 'string' ||
    typeof value.client_request_id !== 'string' ||
    typeof value.text !== 'string' ||
    (value.status !== 'queued' &&
      value.status !== 'consumed' &&
      value.status !== 'cancelled')
  ) {
    return null
  }
  return value as unknown as InboxItemView
}

export function applyApproval(
  state: V2SessionState,
  card: ApprovalView,
): V2SessionState {
  if (
    card.session_id !== state.session?.id ||
    card.workspace_id !== state.session.workspace_id
  )
    return state
  const previous = state.approvalHistory.find((item) => item.id === card.id)
  const active = card.status === 'pending' || card.status === 'executing'
  if (
    previous &&
    (previous.status === 'executing'
      ? card.status === 'pending'
      : previous.status !== 'pending')
  )
    return state
  const current = state.pendingApproval
  if (
    active &&
    ((current && current.id !== card.id) ||
      isTaskKnownTerminal(state, card.task_id))
  )
    return state
  return {
    ...state,
    pendingApproval: active ? card : current?.id === card.id ? null : current,
    approvalHistory: previous
      ? state.approvalHistory.map((item) => (item.id === card.id ? card : item))
      : [...state.approvalHistory, card],
  }
}

export function applySessionEvent(
  current: V2SessionState,
  event: SessionEvent,
): ApplySessionEventResult {
  if (!current.session || event.session_id !== current.session.id) {
    return { state: current, action: 'none' }
  }

  if (event.history_generation < current.historyGeneration) {
    return { state: current, action: 'none' }
  }

  if (event.type === 'sync_required') {
    const reason =
      typeof event.payload.reason === 'string'
        ? event.payload.reason
        : 'sync_required'
    return invalidateSessionForSync(current, reason)
  }

  if (event.history_generation > current.historyGeneration) {
    return invalidateSessionForSync(current, 'history_generation_changed')
  }

  if (current.eventCursor) {
    if (event.buffer_instance_id !== current.eventCursor.buffer_instance_id) {
      return invalidateSessionForSync(current, 'buffer_instance_mismatch')
    }
    if (event.seq <= current.eventCursor.seq) {
      return { state: current, action: 'none' }
    }
    if (event.seq > current.eventCursor.seq + 1) {
      return invalidateSessionForSync(current, 'event_sequence_gap')
    }
  }

  const nextCursor: EventCursorView = {
    buffer_instance_id: event.buffer_instance_id,
    seq: event.seq,
  }
  let next: V2SessionState = {
    ...current,
    eventCursor: nextCursor,
  }

  if (event.type === 'approval.updated') {
    const card = event.payload.approval
    if (isPlainObject(card) && typeof card.id === 'string')
      next = applyApproval(next, card as unknown as ApprovalView)
  } else if (event.type === 'task.updated') {
    const rawTask = event.payload.task
    if (isPlainObject(rawTask) && typeof rawTask.id === 'string') {
      const task = rawTask as unknown as TaskView
      const active = ACTIVE_TASK_STATUSES.has(task.status)
      if (!active) {
        const hasOtherActiveTask =
          next.activeTask !== null && next.activeTask.id !== task.id
        next = {
          ...next,
          session: advanceUpdatedAt(next.session, task.updated_at),
          terminalTaskIds: recordTerminalTaskId(next.terminalTaskIds, task.id),
          activeTask: next.activeTask?.id === task.id ? null : next.activeTask,
          tempMessages: removeTempByTaskId(next.tempMessages, task.id),
          toolProgress: removeToolProgressByTaskId(next.toolProgress, task.id),
          lastTaskError: hasOtherActiveTask
            ? next.lastTaskError
            : deriveTaskError(task),
        }
      } else if (!isTaskKnownTerminal(next, task.id)) {
        const previousActive = next.activeTask
        const canApplyActive =
          !previousActive ||
          previousActive.id !== task.id ||
          shouldReplaceActiveTask(previousActive, task)
        if (canApplyActive) {
          next = {
            ...next,
            session: advanceUpdatedAt(next.session, task.updated_at),
            terminalTaskIds:
              previousActive && previousActive.id !== task.id
                ? recordTerminalTaskId(next.terminalTaskIds, previousActive.id)
                : next.terminalTaskIds,
            toolProgress:
              previousActive && previousActive.id !== task.id
                ? removeToolProgressByTaskId(
                    next.toolProgress,
                    previousActive.id,
                  )
                : next.toolProgress,
            activeTask: task,
            lastTaskError: null,
          }
        }
      }
    }
  } else if (event.type === 'inbox.updated') {
    const inboxItem = parseInboxItem(event.payload.inbox_item)
    if (inboxItem?.session_id === current.session.id) {
      next = {
        ...next,
        inboxItems: mergeInboxItem(next.inboxItems, inboxItem),
      }
    }
  } else if (event.type === 'tool.progress') {
    next = {
      ...next,
      toolProgress: applyToolProgressPayload(next, event),
    }
  } else if (event.type === 'message.delta') {
    const taskId = event.payload.task_id
    const tempId = event.payload.temp_message_id
    const delta = event.payload.delta
    if (
      typeof taskId === 'string' &&
      typeof tempId === 'string' &&
      typeof delta === 'string' &&
      !isTaskKnownTerminal(next, taskId)
    ) {
      const prev = next.tempMessages[tempId]
      next = {
        ...next,
        tempMessages: {
          ...next.tempMessages,
          [tempId]: {
            tempMessageId: tempId,
            taskId,
            role: 'assistant',
            text: (prev?.text ?? '') + delta,
          },
        },
      }
    }
  } else if (event.type === 'message.committed') {
    const rawMsg = event.payload.message
    const replacesTempId =
      typeof event.payload.replaces_temp_message_id === 'string'
        ? event.payload.replaces_temp_message_id
        : null
    if (isPlainObject(rawMsg) && typeof rawMsg.id === 'number') {
      const msg = rawMsg as unknown as MessageView
      const { messages, inserted } = upsertMessage(next.messages, msg)
      let contextMetrics = next.contextMetrics
      if (inserted && msg.role === 'assistant' && msg.usage && contextMetrics) {
        contextMetrics = {
          ...contextMetrics,
          latest_input_tokens: msg.usage.input_tokens,
          latest_output_tokens: msg.usage.output_tokens,
          latest_total_tokens: msg.usage.total_tokens,
          total_usage: addTokenUsage(contextMetrics.total_usage, msg.usage),
        }
      }
      next = {
        ...next,
        session: advanceUpdatedAt(next.session, msg.created_at),
        messages,
        contextMetrics,
        tempMessages: removeTempById(next.tempMessages, replacesTempId),
        toolProgress: removeToolProgressForCommittedMessage(
          next.toolProgress,
          messages,
          msg,
        ),
      }
    }
  } else if (event.type === 'message.discarded') {
    const tempId =
      typeof event.payload.temp_message_id === 'string'
        ? event.payload.temp_message_id
        : null
    next = {
      ...next,
      tempMessages: removeTempById(next.tempMessages, tempId),
    }
  }

  return { state: next, action: 'none' }
}

function attachmentsEqual(
  left: readonly MessageAttachmentInput[],
  right: readonly MessageAttachmentInput[],
): boolean {
  if (left.length !== right.length) return false
  for (let i = 0; i < left.length; i += 1) {
    const a = left[i]
    const b = right[i]
    if (
      a.filename !== b.filename ||
      a.mime_type !== b.mime_type ||
      a.data_base64 !== b.data_base64
    ) {
      return false
    }
  }
  return true
}

export function createClientRequestId(): string {
  if (
    typeof crypto !== 'undefined' &&
    typeof crypto.randomUUID === 'function'
  ) {
    return `req_${crypto.randomUUID().replace(/-/g, '')}`
  }
  return `req_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`
}

export function prepareDraftSubmission(
  existing: PendingDraftSubmission | null,
  draft: {
    sessionId: string
    historyGeneration: number
    text: string
    attachments: readonly MessageAttachmentInput[]
  },
  idFactory: () => string = createClientRequestId,
): PendingDraftSubmission {
  const normalizedText = draft.text.trim()
  if (
    existing &&
    existing.sessionId === draft.sessionId &&
    existing.historyGeneration === draft.historyGeneration &&
    existing.text === normalizedText &&
    attachmentsEqual(existing.attachments, draft.attachments)
  ) {
    return existing
  }
  return {
    sessionId: draft.sessionId,
    historyGeneration: draft.historyGeneration,
    clientRequestId: idFactory(),
    text: normalizedText,
    attachments: draft.attachments.map((item) => ({ ...item })),
  }
}

export function invalidatePendingOnGenerationChange(
  existing: PendingDraftSubmission | null,
  currentGeneration: number,
): PendingDraftSubmission | null {
  if (!existing) return null
  return existing.historyGeneration === currentGeneration ? existing : null
}

export function resolveSendErrorAction(
  status: number | undefined,
  code: string | undefined,
): SendErrorAction {
  if (status === 409) {
    if (code === 'session_archived') {
      return {
        keepInput: true,
        keepRequestId: false,
        refetch: true,
        markUnconfigured: false,
        markArchived: true,
        autoResend: false,
      }
    }
    if (
      code === 'stale_history_generation' ||
      code === 'request_id_conflict' ||
      code === 'active_task_exists'
    ) {
      return {
        keepInput: true,
        keepRequestId: false,
        refetch: true,
        markUnconfigured: false,
        markArchived: false,
        autoResend: false,
      }
    }
    return {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    }
  }
  if (status === 503 && code === 'model_not_configured') {
    return {
      keepInput: true,
      keepRequestId: false,
      refetch: false,
      markUnconfigured: true,
      markArchived: false,
      autoResend: false,
    }
  }
  if (status === 503 && code === 'dispatch_failed') {
    return {
      keepInput: true,
      keepRequestId: false,
      refetch: true,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    }
  }
  if (status === 422) {
    return {
      keepInput: true,
      keepRequestId: false,
      refetch: false,
      markUnconfigured: false,
      markArchived: false,
      autoResend: false,
    }
  }
  return {
    keepInput: true,
    keepRequestId: true,
    refetch: false,
    markUnconfigured: false,
    markArchived: false,
    autoResend: false,
  }
}
