import { computed, nextTick, onBeforeUnmount, ref, shallowRef } from 'vue'
import type {
  PendingAction,
  RewindResult,
  RewindTarget,
  TurnAttachment,
} from '../agent'
import { getActivePendingAction, type ApprovalDecision } from './approvals'
import { canStopSessionTask, getEffectiveTaskStatus } from './tasks'
import {
  AgentSessionEngine,
  type AgentSessionState,
  type ResetSessionOptions,
  type ResetSessionReason,
  type SelectSessionOptions,
  type SendTurnOptions,
} from './engine'

const PAINT_YIELD_MS = 60

export interface UseAgentSessionOptions {
  initialWorkspaceId?: string
  onListingsUpdated?: () => void
  onWorkspaceUpdated?: () => void
  onSessionsChanged?: () => void
  onAnswerAnnounced?: (reply: string) => void
  onDraftRestore?: (
    text: string,
    options?: { preserveExisting?: boolean },
  ) => void
  onStreamDelta?: (chunk: string) => void
  onRewindApplied?: (result: RewindResult, mode: 'draft' | 'resend') => void
  onSessionReset?: (reason: ResetSessionReason) => void
}

export function useAgentSession(options: UseAgentSessionOptions = {}) {
  const memoriesRefreshKey = ref(0)
  let paintTimer: ReturnType<typeof setTimeout> | null = null
  let resolvePaint: (() => void) | null = null
  let disposed = false

  function flushPaintTimer() {
    if (paintTimer !== null) {
      clearTimeout(paintTimer)
      paintTimer = null
    }
    if (resolvePaint) {
      const done = resolvePaint
      resolvePaint = null
      done()
    }
  }

  async function yieldPaint(): Promise<void> {
    if (disposed) return
    await nextTick()
    if (disposed) return
    flushPaintTimer()
    await new Promise<void>((resolve) => {
      resolvePaint = resolve
      paintTimer = setTimeout(() => {
        paintTimer = null
        resolvePaint = null
        resolve()
      }, PAINT_YIELD_MS)
    })
  }

  const engine = new AgentSessionEngine({
    initialWorkspaceId: options.initialWorkspaceId,
    yieldPaint,
    onStateChange(nextState) {
      state.value = nextState
    },
    onSideEffects(effects) {
      if (effects.refreshListings) options.onListingsUpdated?.()
      if (effects.refreshWorkspace) options.onWorkspaceUpdated?.()
      if (effects.refreshMemories) memoriesRefreshKey.value += 1
    },
    onSessionsChanged() {
      options.onSessionsChanged?.()
    },
    onAnswerAnnounced(reply) {
      options.onAnswerAnnounced?.(reply)
    },
    onDraftRestore(draft, draftOptions) {
      options.onDraftRestore?.(draft, draftOptions)
    },
    onStreamDelta(chunk) {
      options.onStreamDelta?.(chunk)
    },
    onRewindApplied(result, mode) {
      options.onRewindApplied?.(result, mode)
      // A write may have settled while the preview was open.
      memoriesRefreshKey.value += 1
      options.onWorkspaceUpdated?.()
      options.onListingsUpdated?.()
    },
    onSessionReset(reason) {
      options.onSessionReset?.(reason)
    },
  })

  const state = shallowRef<AgentSessionState>(engine.getState())

  const sessions = computed(() => state.value.sessions)
  const sessionsLoading = computed(() => state.value.sessionsLoading)
  const activeSessionId = computed(() => state.value.activeSessionId)
  const session = computed(() => state.value.session)
  const sessionLoading = computed(() => state.value.sessionLoading)
  const credentials = computed(() => state.value.credentials)
  const legacyMode = computed(() => state.value.legacyMode)
  const working = computed(() => state.value.working)
  const error = computed(() => state.value.error)
  const dialogError = computed(() => state.value.dialogError)
  const activeTurn = computed(() => state.value.activeTurn)
  const progress = computed(() => state.value.progress)
  const liveSteps = computed(() => state.value.liveSteps)
  const streamingReply = computed(() => state.value.streamingReply)
  const cancelling = computed(() => state.value.cancelling)
  const cancelledNotice = computed(() => state.value.cancelledNotice)
  const taskPolling = computed(() => state.value.taskPolling)
  const taskStopping = computed(() => state.value.taskStopping)
  const taskStopNotice = computed(() => state.value.taskStopNotice)
  const taskStopPendingConfirmation = computed(
    () => state.value.taskStopPendingConfirmation,
  )
  const liveTaskId = computed(() => state.value.liveTaskId)
  const streamSegmentCommitted = computed(
    () => state.value.streamSegmentCommitted,
  )
  const optimisticTaskInputs = computed(() => state.value.optimisticTaskInputs)
  const taskInputSubmitting = computed(() => state.value.taskInputSubmitting)
  const lateTaskInputNotice = computed(() => state.value.lateTaskInputNotice)
  const taskRevising = computed(() => state.value.taskRevising)
  const taskReviseError = computed(() => state.value.taskReviseError)
  const answerAnnouncement = computed(() => state.value.answerAnnouncement)
  const rewinding = computed(() => state.value.rewinding)
  const rewindAction = computed(() => state.value.rewindAction)
  const rewindError = computed(() => state.value.rewindError)

  const approvals = computed(() => state.value.approvals)
  const resolvedActions = computed(() => state.value.approvals.resolvedById)
  const approvalBusyById = computed(() => state.value.approvals.busyById)
  const approvalErrorById = computed(() => state.value.approvals.errorById)
  const activePendingAction = computed(() =>
    getActivePendingAction(
      state.value.session,
      state.value.approvals.resolvedById,
    ),
  )
  const effectiveTaskStatus = computed(() =>
    getEffectiveTaskStatus(
      state.value.session,
      state.value.approvals.resolvedById,
    ),
  )
  const canStopTask = computed(() =>
    canStopSessionTask({
      session: state.value.session,
      resolvedById: state.value.approvals.resolvedById,
      legacyMode: state.value.legacyMode,
      liveTaskId: state.value.liveTaskId,
      taskStopping:
        state.value.taskStopping || state.value.taskStopPendingConfirmation,
      taskRevising: state.value.taskRevising,
    }),
  )
  const canSteerTask = computed(() => {
    if (
      state.value.legacyMode ||
      state.value.taskStopping ||
      state.value.rewinding
    ) {
      return false
    }
    if (state.value.working) {
      return Boolean(state.value.liveTaskId)
    }
    return Boolean(
      state.value.session?.task?.id && effectiveTaskStatus.value === 'running',
    )
  })
  const canAnswerTask = computed(
    () =>
      !state.value.legacyMode &&
      !state.value.taskStopping &&
      !state.value.rewinding &&
      !state.value.working &&
      Boolean(state.value.session?.task?.id) &&
      effectiveTaskStatus.value === 'waiting_input',
  )

  onBeforeUnmount(() => {
    disposed = true
    flushPaintTimer()
    engine.dispose()
  })

  return {
    state,
    sessions,
    sessionsLoading,
    activeSessionId,
    session,
    sessionLoading,
    credentials,
    legacyMode,
    working,
    error,
    dialogError,
    activeTurn,
    progress,
    liveSteps,
    streamingReply,
    cancelling,
    cancelledNotice,
    taskPolling,
    taskStopping,
    taskStopNotice,
    taskStopPendingConfirmation,
    liveTaskId,
    streamSegmentCommitted,
    optimisticTaskInputs,
    taskContinuing: computed(() => state.value.taskContinuing),
    taskInputSubmitting,
    lateTaskInputNotice,
    taskRevising,
    taskReviseError,
    effectiveTaskStatus,
    canStopTask,
    canSteerTask,
    canAnswerTask,
    answerAnnouncement,
    rewinding,
    rewindAction,
    rewindError,
    draftExclusions: computed(() => state.value.draftExclusions),
    clearDraftExclusions: () => engine.clearDraftExclusions(),
    approvals,
    resolvedActions,
    approvalRecheckingId: computed(() => state.value.approvalRecheckingId),
    approvalBusyById,
    approvalErrorById,
    activePendingAction,
    memoriesRefreshKey,
    loadWorkspaceThreads: (wsId: string) => engine.loadWorkspaceThreads(wsId),
    selectSession: (
      wsId: string,
      sessionId: string,
      selectOptions?: SelectSessionOptions,
    ) => engine.selectSession(wsId, sessionId, selectOptions),
    createNewSession: (wsId?: string) => engine.createNewSession(wsId),
    restoreLegacySession: (rawCredentials: string) =>
      engine.restoreLegacySession(rawCredentials),
    send: (
      message: string,
      attachments?: TurnAttachment[],
      sendOptions?: SendTurnOptions,
    ) => engine.send(message, attachments, sendOptions),
    resume: () => engine.resume(),
    stop: () => engine.stop(),
    continueTask: () => engine.continueTask(),
    stopTask: () => engine.stopTask(),
    steerTask: (message: string, sendOptions?: SendTurnOptions) =>
      engine.steerTask(message, sendOptions),
    answerTask: (message: string, sendOptions?: SendTurnOptions) =>
      engine.answerTask(message, sendOptions),
    reviseTask: (pendingActionId: string, text: string) =>
      engine.reviseTask(pendingActionId, text),
    refreshSession: (refreshOptions?: {
      silent?: boolean
      reconnectStream?: boolean
    }) => engine.refreshSession(refreshOptions),
    loadOlder: () => engine.loadOlder(),
    previewRewind: (target: RewindTarget) => engine.previewRewind(target),
    rewind: (
      target: RewindTarget,
      version: string,
      mode: 'draft' | 'resend',
      nextText?: string,
      undoActionIds: string[] = [],
      undoListingIds: string[] = [],
      excludeListingIds: string[] = [],
    ) =>
      engine.rewind(
        target,
        version,
        mode,
        nextText,
        undoActionIds,
        undoListingIds,
        excludeListingIds,
      ),
    resolveApproval: (
      action: PendingAction,
      decision: ApprovalDecision,
      selectedIds?: string[],
    ) => engine.resolveApproval(action, decision, selectedIds),
    renameSession: (wsId: string, sessionId: string, title: string) =>
      engine.renameSession(wsId, sessionId, title),
    deleteSession: (wsId: string, sessionId: string) =>
      engine.deleteSession(wsId, sessionId),
    refreshThreadList: (wsId?: string) => engine.refreshThreadList(wsId),
    resetSession: (resetOptions?: ResetSessionOptions) =>
      engine.resetSession(resetOptions),
    setError: (message: string) => engine.setError(message),
    clearError: () => engine.clearError(),
    clearCancelledNotice: () => engine.clearCancelledNotice(),
    clearLateTaskInputNotice: () => engine.clearLateTaskInputNotice(),
    clearTaskReviseError: () => engine.clearTaskReviseError(),
    clearDialogError: () => engine.clearDialogError(),
    clearRewindError: () => engine.clearRewindError(),
  }
}
