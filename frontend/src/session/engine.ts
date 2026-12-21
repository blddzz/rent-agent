import {
  approvePendingAction,
  createWorkspaceSession,
  deleteWorkspaceSession,
  fetchWorkspaceSessions,
  rejectPendingAction,
  renameWorkspaceSession,
  TurnEndedError,
  type ActiveTurn,
  type AgentSession,
  type CreatedWorkspaceSession,
  type Credentials,
  type PendingAction,
  type RewindResult,
  type RewindTarget,
  type RewindPreview,
  type RewindResponse,
  type SessionSummary,
  type StreamCancelledPayload,
  type TaskInput,
  type TaskInputReceipt,
  type Turn,
  type TurnAttachment,
  type TurnProgress,
} from '../agent'
import { ApiError, isAbortError } from '../http'
import {
  clearApprovalError,
  clearResolvedSessionPendingAction,
  createEmptyApprovalState,
  hydrateApprovalStateFromSession,
  markApprovalFailed,
  mergeResolvedActionsFromSession,
  runPendingApproval,
  getSaveOptions,
  type ApprovalDecision,
  type ApprovalState,
} from './approvals'
import {
  deriveApprovalEffects,
  deriveTurnEffects,
  type TurnSideEffects,
} from './effects'
import {
  createInitialProgressState,
  reduceStreamDeltaProgress,
  reduceTurnProgress,
  type LiveStep,
} from './progress'
import {
  buildLateTaskInputNotice,
  findNewTurns,
  findNewlyApprovedActions,
  getEffectiveTaskStatus,
  haveTaskInputsChanged,
  mergeTaskInputs,
  upsertTaskInput,
  type LateTaskInputNotice,
  isActiveTurnContinuation,
  isTaskInProgress,
  isTaskPollingStatus,
  isTaskPendingActionRevisable,
} from './tasks'
import {
  createBrowserSessionStorage,
  createLegacySessionTransport,
  createWorkspaceSessionTransport,
  parseCredentials,
  type SessionStoragePort,
  type SessionTransport,
} from './transport'

const CANCEL_GRACE_MS = 2500
const CANCEL_SETTLED_GRACE_MS = 350
const DEFAULT_TASK_POLL_INTERVAL_MS = 400
const MAX_TASK_POLL_ERRORS = 20
const TASK_CONTINUE_ERROR = '尚未确认任务是否继续，请核对最新进度。'
const TASK_PROGRESS_ERROR =
  '暂时无法获取任务进度，正在重连，也可手动核对最新进度。'

export type ResetSessionReason =
  | 'workspace_switch'
  | 'session_select'
  | 'new_session'
  | 'session_delete'
  | 'legacy_restore'
  | 'manual'
  | 'dispose'

export interface ResetSessionOptions {
  reason?: ResetSessionReason
  clearSession?: boolean
  clearSessionsList?: boolean
  clearCredentials?: boolean
  bumpWorkspaceLoad?: boolean
  bumpSessionLoad?: boolean
}

export interface SelectSessionOptions {
  force?: boolean
}

export interface SendTurnOptions {
  onAccepted?: () => void
}

export interface AgentSessionState {
  readonly workspaceId: string
  readonly sessions: readonly SessionSummary[]
  readonly sessionsLoading: boolean
  readonly activeSessionId: string | null
  readonly session: AgentSession | null
  readonly sessionLoading: boolean
  readonly credentials: Credentials | null
  readonly legacyMode: boolean
  readonly working: boolean
  readonly error: string
  readonly dialogError: string
  readonly activeTurn: ActiveTurn | null
  readonly progress: string
  readonly liveSteps: readonly LiveStep[]
  readonly streamingReply: string
  readonly cancelling: boolean
  readonly cancelledNotice: string
  readonly taskPolling: boolean
  readonly taskContinuing: boolean
  readonly taskStopping: boolean
  readonly taskStopNotice: string
  readonly taskStopPendingConfirmation: boolean
  readonly liveTaskId: string | null
  readonly streamSegmentCommitted: boolean
  readonly optimisticTaskInputs: readonly TaskInput[]
  readonly taskInputSubmitting: boolean
  readonly lateTaskInputNotice: LateTaskInputNotice | null
  readonly taskRevising: boolean
  readonly taskReviseError: string
  readonly answerAnnouncement: string
  readonly rewinding: boolean
  readonly rewindAction: 'draft' | 'resend' | null
  readonly rewindError: string
  readonly draftExclusions: string[]
  readonly approvalRecheckingId: string | null
  readonly approvals: ApprovalState
}

export interface SessionEngineApi {
  fetchWorkspaceSessions(workspaceId: string): Promise<SessionSummary[]>
  createWorkspaceSession(
    workspaceId: string,
    title?: string,
  ): Promise<CreatedWorkspaceSession>
  renameWorkspaceSession(
    workspaceId: string,
    sessionId: string,
    title: string,
  ): Promise<SessionSummary>
  deleteWorkspaceSession(
    workspaceId: string,
    sessionId: string,
  ): Promise<{ deleted: boolean; id: string }>
  approvePendingAction(
    workspaceId: string,
    sessionId: string,
    actionId: string,
    selectedIds?: string[],
  ): Promise<PendingAction>
  rejectPendingAction(
    workspaceId: string,
    sessionId: string,
    actionId: string,
  ): Promise<PendingAction>
  createWorkspaceTransport(
    workspaceId: string,
    sessionId: string,
  ): SessionTransport
  createLegacyTransport(credentials: Credentials): SessionTransport
}

export interface SessionTimerPort {
  setTimeout(callback: () => void, ms: number): unknown
  clearTimeout(handle: unknown): void
}

export interface SessionEngineDeps {
  initialWorkspaceId?: string
  api?: Partial<SessionEngineApi>
  storage?: SessionStoragePort
  timers?: SessionTimerPort
  taskPollIntervalMs?: number
  yieldPaint?: () => Promise<void>
  generateRequestId?: () => string
  now?: () => string
  onStateChange?: (state: AgentSessionState) => void
  onSideEffects?: (effects: TurnSideEffects) => void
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

const defaultApi: SessionEngineApi = {
  fetchWorkspaceSessions,
  createWorkspaceSession,
  renameWorkspaceSession,
  deleteWorkspaceSession,
  approvePendingAction,
  rejectPendingAction,
  createWorkspaceTransport: createWorkspaceSessionTransport,
  createLegacyTransport: createLegacySessionTransport,
}

const defaultTimers: SessionTimerPort = {
  setTimeout(callback, ms) {
    return globalThis.setTimeout(callback, ms)
  },
  clearTimeout(handle) {
    globalThis.clearTimeout(handle as ReturnType<typeof globalThis.setTimeout>)
  },
}

function generateDefaultRequestId(): string {
  const bytes = new Uint8Array(16)
  globalThis.crypto.getRandomValues(bytes)
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join(
    '',
  )
}

function mergeTaskSnapshot(earlier: AgentSession, later: AgentSession) {
  const task = later.task
  if (!task || earlier.task?.id !== task.id || !earlier.task.inputs?.length)
    return task
  return { ...task, inputs: mergeTaskInputs(task.inputs, earlier.task.inputs) }
}

function mergeInputHistory(earlier: AgentSession, later: AgentSession) {
  const items = [...(earlier.task_inputs ?? []), ...(later.task_inputs ?? [])]
  return [
    ...new Map(
      items.map((item) => [item.task_id + ':' + item.id, item]),
    ).values(),
  ]
}

function deduplicateTurnsById(turns: readonly Turn[]): Turn[] {
  const index = new Map<number, Turn>()
  for (const turn of turns) {
    index.set(turn.id, turn)
  }
  return [...index.values()]
}

function hasSideEffects(effects: TurnSideEffects): boolean {
  return (
    effects.refreshListings ||
    effects.refreshWorkspace ||
    effects.refreshMemories
  )
}

export function createInitialSessionState(workspaceId = ''): AgentSessionState {
  return {
    workspaceId,
    sessions: [],
    sessionsLoading: false,
    activeSessionId: null,
    session: null,
    sessionLoading: false,
    credentials: null,
    legacyMode: false,
    working: false,
    error: '',
    dialogError: '',
    activeTurn: null,
    progress: '',
    liveSteps: [],
    streamingReply: '',
    cancelling: false,
    cancelledNotice: '',
    taskPolling: false,
    taskContinuing: false,
    taskStopping: false,
    taskStopNotice: '',
    taskStopPendingConfirmation: false,
    liveTaskId: null,
    streamSegmentCommitted: false,
    optimisticTaskInputs: [],
    taskInputSubmitting: false,
    lateTaskInputNotice: null,
    taskRevising: false,
    taskReviseError: '',
    answerAnnouncement: '',
    rewinding: false,
    rewindAction: null,
    draftExclusions: [],
    rewindError: '',
    approvalRecheckingId: null,
    approvals: createEmptyApprovalState(),
  }
}

export class AgentSessionEngine {
  private state: AgentSessionState
  private readonly api: SessionEngineApi
  private readonly storage: SessionStoragePort
  private readonly timers: SessionTimerPort
  private readonly taskPollIntervalMs: number
  private readonly yieldPaint: () => Promise<void>
  private readonly generateRequestId: () => string
  private readonly now: () => string
  private readonly deps: SessionEngineDeps
  private readonly listeners: Set<(state: AgentSessionState) => void>

  private activeTransport: SessionTransport | null
  private streamAbort: AbortController | null
  private cancelGraceTimer: unknown
  private taskPollTimer: unknown
  private snapshotSequence = 0
  private appliedSnapshot = 0
  private progressRevision = 0
  private taskPollErrorCount: number
  private liveTaskSyncInFlight: boolean
  private liveTaskSyncPending: boolean
  private taskInputQueue: Promise<unknown>
  private latestWorkspaceLoad: number
  private latestSessionLoad: number
  private latestRestoreToken: number
  private activeWorkToken: number
  private sessionEpoch: number
  private restoring: boolean
  private deleting: boolean
  private disposed: boolean

  constructor(deps: SessionEngineDeps = {}) {
    this.deps = deps
    this.api = { ...defaultApi, ...deps.api }
    this.storage = deps.storage ?? createBrowserSessionStorage()
    this.timers = deps.timers ?? defaultTimers
    this.taskPollIntervalMs =
      deps.taskPollIntervalMs ?? DEFAULT_TASK_POLL_INTERVAL_MS
    this.yieldPaint = deps.yieldPaint ?? (() => Promise.resolve())
    this.generateRequestId = deps.generateRequestId ?? generateDefaultRequestId
    this.now = deps.now ?? (() => new Date().toISOString())
    this.listeners = new Set()
    this.state = createInitialSessionState(deps.initialWorkspaceId ?? '')

    this.activeTransport = null
    this.streamAbort = null
    this.cancelGraceTimer = null
    this.taskPollTimer = null
    this.taskPollErrorCount = 0
    this.liveTaskSyncInFlight = false
    this.liveTaskSyncPending = false
    this.taskInputQueue = Promise.resolve()
    this.latestWorkspaceLoad = 0
    this.latestSessionLoad = 0
    this.latestRestoreToken = 0
    this.activeWorkToken = 0
    this.sessionEpoch = 0
    this.restoring = false
    this.deleting = false
    this.disposed = false
  }

  getState(): AgentSessionState {
    return this.state
  }

  subscribe(listener: (state: AgentSessionState) => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private updateState(patch: Partial<AgentSessionState>): void {
    this.state = {
      ...this.state,
      ...patch,
    }
    if (this.disposed) return
    this.deps.onStateChange?.(this.state)
    for (const listener of this.listeners) {
      listener(this.state)
    }
  }

  private clearCancelGraceTimer(): void {
    if (this.cancelGraceTimer !== null) {
      this.timers.clearTimeout(this.cancelGraceTimer)
      this.cancelGraceTimer = null
    }
  }

  private clearTaskPollTimer(): void {
    if (this.taskPollTimer !== null) {
      this.timers.clearTimeout(this.taskPollTimer)
      this.taskPollTimer = null
    }
  }

  private isCurrentTransport(
    transport: SessionTransport,
    epoch: number,
  ): boolean {
    return (
      !this.disposed &&
      this.sessionEpoch === epoch &&
      this.activeTransport === transport &&
      (transport.mode === 'workspace'
        ? transport.workspaceId === this.state.workspaceId &&
          transport.sessionId === this.state.activeSessionId
        : this.state.legacyMode &&
          this.state.credentials?.id === transport.sessionId)
    )
  }

  // Ignore reads overtaken by a newer snapshot or a local task transition.
  private acceptSnapshot(
    transport: SessionTransport,
    epoch: number,
    sequence: number,
  ) {
    if (
      !this.isCurrentTransport(transport, epoch) ||
      sequence < this.appliedSnapshot
    )
      return false
    this.appliedSnapshot = sequence
    return true
  }

  private applySessionSnapshot(
    latest: AgentSession,
    options: {
      preservePagination?: boolean
      resolvedOverride?: PendingAction
      skipApprovalEffectId?: string
      preserveApprovalError?: boolean
      clearStopConfirmation?: boolean
    } = {},
  ): boolean {
    const prevSession = this.state.session
    const prevTurns = prevSession?.turns ?? []
    const prevApprovals = this.state.approvals

    const sameSession = prevSession?.id === latest.id
    // A full history page supersedes its range, including deletions in another window.
    // Older servers omit task_inputs and may return partial task snapshots.
    const fullPage = latest.task_inputs !== undefined
    const older = (id: number | null) =>
      !fullPage || (latest.before != null && id != null && id < latest.before)
    const prefix =
      options.preservePagination && sameSession
        ? prevTurns.filter((turn) => older(turn.id))
        : []
    let mergedSession: AgentSession = {
      ...latest,
      ...(options.preservePagination && sameSession
        ? {
            turns: deduplicateTurnsById([...prefix, ...latest.turns]),
            before:
              prefix.length || !fullPage ? prevSession.before : latest.before,
            task: fullPage
              ? latest.task
              : mergeTaskSnapshot(prevSession, latest),
            task_inputs: mergeInputHistory(
              {
                ...prevSession,
                task_inputs: prevSession.task_inputs?.filter((item) =>
                  older(item.after_turn_id),
                ),
              },
              latest,
            ),
          }
        : {}),
    }

    if (options.resolvedOverride) {
      mergedSession =
        clearResolvedSessionPendingAction(
          mergedSession,
          options.resolvedOverride,
        ) ?? mergedSession
    }

    let nextApprovals = mergeResolvedActionsFromSession(prevApprovals, latest)
    const checkingId = this.state.approvalRecheckingId
    if (checkingId && !options.preserveApprovalError) {
      if (
        mergedSession.pending_action?.id === checkingId &&
        mergedSession.task?.status !== 'verifying'
      ) {
        nextApprovals = markApprovalFailed(
          nextApprovals,
          checkingId,
          '已核对后台状态，当前操作仍待审批，请重新确认。',
        )
      } else {
        nextApprovals = clearApprovalError(nextApprovals, checkingId)
      }
    }
    const newTurns = findNewTurns(prevTurns, mergedSession.turns)
    const newlyApproved = findNewlyApprovedActions(
      prevApprovals.resolvedById,
      nextApprovals.resolvedById,
    )
    const latestNewReply = newTurns.at(-1)?.reply || undefined
    const taskEnded =
      mergedSession.task?.status === 'completed' ||
      mergedSession.task?.status === 'stopped' ||
      !mergedSession.task
    const shouldClearStopPending =
      this.state.taskStopPendingConfirmation &&
      (options.clearStopConfirmation ||
        taskEnded ||
        Boolean(mergedSession.task?.stop_requested))
    const switchedTask =
      (prevSession?.task?.id ?? null) !== (mergedSession.task?.id ?? null)

    this.updateState({
      session: mergedSession,
      ...(this.state.error === TASK_PROGRESS_ERROR ||
      this.state.error === TASK_CONTINUE_ERROR
        ? { error: '' }
        : {}),
      approvalRecheckingId: null,
      approvals: nextApprovals,
      ...(latestNewReply !== undefined
        ? { answerAnnouncement: latestNewReply }
        : {}),
      ...(shouldClearStopPending
        ? { taskStopPendingConfirmation: false, taskStopNotice: '' }
        : {}),
      ...(switchedTask && this.state.lateTaskInputNotice
        ? { lateTaskInputNotice: null }
        : {}),
    })

    if (latestNewReply !== undefined) {
      this.deps.onAnswerAnnounced?.(latestNewReply)
    }

    for (const turn of newTurns) {
      const effects = deriveTurnEffects(turn)
      if (hasSideEffects(effects)) {
        this.deps.onSideEffects?.(effects)
      }
    }

    for (const action of newlyApproved) {
      if (action.id === options.skipApprovalEffectId) continue
      const effects = deriveApprovalEffects(action)
      if (hasSideEffects(effects)) {
        this.deps.onSideEffects?.(effects)
      }
    }

    const prevTaskStatus = prevSession?.task?.status ?? null
    const nextTaskStatus = mergedSession.task?.status ?? null
    const prevTaskQuestion = prevSession?.task?.question ?? null
    const nextTaskQuestion = mergedSession.task?.question ?? null
    const prevTaskPendingId = prevSession?.task?.pending_action_id ?? null
    const nextTaskPendingId = mergedSession.task?.pending_action_id ?? null
    const prevStopRequested = Boolean(prevSession?.task?.stop_requested)
    const nextStopRequested = Boolean(mergedSession.task?.stop_requested)
    const prevPendingId = prevSession?.pending_action?.id ?? null
    const nextPendingId = mergedSession.pending_action?.id ?? null
    const inputsChanged = haveTaskInputsChanged(
      prevSession?.task?.inputs,
      mergedSession.task?.inputs,
    )

    return (
      newTurns.length > 0 ||
      mergedSession.turns.length < prevTurns.length ||
      newlyApproved.length > 0 ||
      nextApprovals !== prevApprovals ||
      prevTaskStatus !== nextTaskStatus ||
      prevTaskQuestion !== nextTaskQuestion ||
      inputsChanged ||
      prevTaskPendingId !== nextTaskPendingId ||
      prevStopRequested !== nextStopRequested ||
      prevPendingId !== nextPendingId
    )
  }

  private hasMutationInFlight(): boolean {
    return (
      this.state.working ||
      this.state.rewinding ||
      this.state.sessionLoading ||
      this.state.taskStopping ||
      this.state.taskRevising ||
      Object.keys(this.state.approvals.busyById).length > 0
    )
  }

  private scheduleTaskPoll(
    transport: SessionTransport,
    epoch: number,
    background = false,
  ): void {
    if (
      !this.isCurrentTransport(transport, epoch) ||
      this.state.taskStopping ||
      this.state.taskRevising
    ) {
      return
    }
    this.clearTaskPollTimer()
    const polling = !background && !this.state.taskStopPendingConfirmation
    if (this.state.taskPolling !== polling)
      this.updateState({ taskPolling: polling })
    this.taskPollTimer = this.timers.setTimeout(
      () => {
        this.taskPollTimer = null
        void this.pollTaskOnce(transport, epoch)
      },
      background ? 5000 : this.taskPollIntervalMs,
    )
  }

  private async pollTaskOnce(
    transport: SessionTransport,
    epoch: number,
  ): Promise<void> {
    if (
      !this.isCurrentTransport(transport, epoch) ||
      this.state.taskStopping ||
      this.state.taskRevising ||
      this.state.working
    ) {
      return
    }
    const sequence = ++this.snapshotSequence
    const revision = ++this.progressRevision
    try {
      const latest = await transport.readSession()
      if (
        revision !== this.progressRevision ||
        !this.acceptSnapshot(transport, epoch, sequence)
      )
        return
      this.taskPollErrorCount = 0

      const changed = this.applySessionSnapshot(latest, {
        clearStopConfirmation: true,
        preservePagination: true,
      })
      if (changed && transport.mode === 'workspace' && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }

      this.syncTaskContinuation(transport, latest, epoch)
    } catch {
      if (
        revision !== this.progressRevision ||
        !this.isCurrentTransport(transport, epoch) ||
        sequence < this.appliedSnapshot
      )
        return
      this.taskPollErrorCount += 1
      if (
        (this.state.session?.task?.status === 'waiting_approval' ||
          this.state.session?.task?.status === 'waiting_continue') &&
        !this.state.taskPolling &&
        !this.state.taskStopPendingConfirmation
      ) {
        this.scheduleTaskPoll(transport, epoch, true)
      } else if (this.taskPollErrorCount < MAX_TASK_POLL_ERRORS) {
        this.scheduleTaskPoll(transport, epoch)
      } else {
        this.scheduleTaskPoll(transport, epoch, true)
        this.updateState({
          taskPolling: false,
          error: TASK_PROGRESS_ERROR,
        })
      }
    }
  }

  private syncTaskContinuation(
    transport: SessionTransport,
    session: AgentSession,
    epoch: number,
  ): void {
    if (!this.isCurrentTransport(transport, epoch)) return
    if (
      session.active_request &&
      !isActiveTurnContinuation(session.active_request) &&
      !this.state.working &&
      !this.state.activeTurn
    ) {
      this.clearTaskPollTimer()
      this.updateState({
        taskPolling: false,
        activeTurn: session.active_request,
      })
      void this.runExclusiveAction(() =>
        this.followTurn(transport, session.active_request!),
      )
      return
    }
    if (
      (isTaskPollingStatus(session.task?.status) ||
        isActiveTurnContinuation(session.active_request)) &&
      !this.state.taskStopping &&
      !this.state.taskRevising
    ) {
      this.taskPollErrorCount = 0
      this.scheduleTaskPoll(transport, epoch)
      return
    }
    if (session.task?.status === 'waiting_approval') {
      this.scheduleTaskPoll(transport, epoch, true)
      return
    }
    this.clearTaskPollTimer()
    if (this.state.taskPolling) {
      this.updateState({ taskPolling: false })
    }
  }

  private async resumeLoadedSessionProgress(
    transport: SessionTransport,
    loaded: AgentSession,
    sessionId: string,
  ): Promise<void> {
    const serverActive = loaded.active_request
    const savedTurn = this.storage.readSavedTurn(sessionId)
    // A persisted task is authoritative, even after it stops or finishes.
    if (
      savedTurn &&
      (loaded.task || serverActive || isActiveTurnContinuation(savedTurn))
    ) {
      this.storage.clearSavedTurn(sessionId, savedTurn.request_id)
    }
    // The session snapshot omits exclusions. Only reattach them to the same request.
    const request =
      serverActive &&
      savedTurn?.request_id === serverActive.request_id &&
      savedTurn.exclude_listing_ids?.length
        ? {
            ...serverActive,
            exclude_listing_ids: savedTurn.exclude_listing_ids,
          }
        : (serverActive ?? (loaded.task ? null : savedTurn))
    if (request && !isActiveTurnContinuation(request)) {
      this.updateState({ activeTurn: request })
      await this.runExclusiveAction(() => this.followTurn(transport, request))
      return
    }

    this.syncTaskContinuation(transport, loaded, this.sessionEpoch)
  }

  private clearActiveTurn(
    sessionId: string | null,
    request: ActiveTurn,
    extraPatch: Partial<AgentSessionState> = {},
  ): void {
    this.clearCancelGraceTimer()
    if (sessionId) {
      this.storage.clearSavedTurn(sessionId, request.request_id)
    }
    this.updateState({
      activeTurn: null,
      progress: '',
      liveSteps: [],
      streamingReply: '',
      cancelling: false,
      liveTaskId: null,
      streamSegmentCommitted: false,
      ...extraPatch,
    })
  }

  private finalizeCancelledTurn(
    sessionId: string | null,
    request: ActiveTurn,
    message = '已停止生成。',
  ): void {
    if (this.state.activeTurn?.request_id !== request.request_id) return
    this.clearActiveTurn(sessionId, request, {
      cancelledNotice: message.trim() || '已停止生成。',
    })
  }

  private resolveCurrentTransport(): SessionTransport | null {
    if (this.activeTransport) return this.activeTransport
    if (this.state.legacyMode && this.state.credentials) {
      this.activeTransport = this.api.createLegacyTransport(
        this.state.credentials,
      )
      return this.activeTransport
    }
    if (
      !this.state.legacyMode &&
      this.state.workspaceId &&
      this.state.activeSessionId
    ) {
      this.activeTransport = this.api.createWorkspaceTransport(
        this.state.workspaceId,
        this.state.activeSessionId,
      )
      return this.activeTransport
    }
    return null
  }

  private async runExclusiveAction(action: () => Promise<void>): Promise<void> {
    if (this.state.working) return
    this.appliedSnapshot = ++this.snapshotSequence
    const workToken = ++this.activeWorkToken
    this.updateState({ working: true, error: '' })
    try {
      await action()
    } catch (cause) {
      if (isAbortError(cause)) return
      if (this.activeWorkToken !== workToken) return
      this.updateState({
        error:
          cause instanceof ApiError ? cause.message : '操作失败，请稍后重试。',
      })
    } finally {
      if (this.activeWorkToken === workToken) {
        this.updateState({ working: false })
      }
    }
  }

  resetSession(options: ResetSessionOptions = {}): void {
    const reason = options.reason ?? 'manual'
    const clearSession = options.clearSession ?? true
    const clearSessionsList = options.clearSessionsList ?? false
    const clearCredentials = options.clearCredentials ?? true
    const bumpWorkspaceLoad = options.bumpWorkspaceLoad ?? false
    const bumpSessionLoad = options.bumpSessionLoad ?? false

    this.clearCancelGraceTimer()
    this.clearTaskPollTimer()
    this.taskPollErrorCount = 0
    this.liveTaskSyncInFlight = false
    this.liveTaskSyncPending = false
    this.streamAbort?.abort()
    this.streamAbort = null
    this.activeTransport = null

    this.sessionEpoch += 1
    this.activeWorkToken += 1
    if (bumpWorkspaceLoad) this.latestWorkspaceLoad += 1
    if (bumpSessionLoad) this.latestSessionLoad += 1
    if (reason !== 'legacy_restore') this.latestRestoreToken += 1

    const patch: Partial<AgentSessionState> = {
      legacyMode: false,
      working: false,
      error: '',
      dialogError: '',
      activeTurn: null,
      progress: '',
      liveSteps: [],
      streamingReply: '',
      cancelling: false,
      cancelledNotice: '',
      taskPolling: false,
      taskContinuing: false,
      taskStopping: false,
      taskStopNotice: '',
      taskStopPendingConfirmation: false,
      liveTaskId: null,
      streamSegmentCommitted: false,
      optimisticTaskInputs: [],
      taskInputSubmitting: false,
      lateTaskInputNotice: null,
      taskRevising: false,
      taskReviseError: '',
      answerAnnouncement: '',
      rewinding: false,
      rewindAction: null,
      draftExclusions: [],
      rewindError: '',
      approvalRecheckingId: null,
      approvals: createEmptyApprovalState(),
      ...(clearSession ? { activeSessionId: null, session: null } : {}),
      ...(clearSessionsList ? { sessions: [] } : {}),
      ...(clearCredentials ? { credentials: null } : {}),
    }

    this.updateState(patch)
    if (!this.disposed) {
      this.deps.onSessionReset?.(reason)
    }
  }

  async loadWorkspaceThreads(wsId: string): Promise<void> {
    this.resetSession({
      reason: 'workspace_switch',
      clearSession: true,
      clearCredentials: true,
      bumpWorkspaceLoad: true,
      bumpSessionLoad: true,
    })
    const token = this.latestWorkspaceLoad
    this.updateState({
      workspaceId: wsId,
      sessionsLoading: true,
    })

    try {
      const list = await this.api.fetchWorkspaceSessions(wsId)
      if (token !== this.latestWorkspaceLoad || wsId !== this.state.workspaceId)
        return
      this.updateState({ sessions: list })
      const savedId = this.storage.readSavedThreadId(wsId)
      const target =
        (savedId ? list.find((item) => item.id === savedId) : null) ??
        list[0] ??
        null
      if (target) {
        await this.selectSession(wsId, target.id)
      } else {
        this.activeTransport = null
        this.updateState({ activeSessionId: null, session: null })
      }
    } catch (cause) {
      if (token !== this.latestWorkspaceLoad || wsId !== this.state.workspaceId)
        return
      this.updateState({
        sessions: [],
        error:
          cause instanceof ApiError
            ? cause.message
            : '无法读取工作区对话历史，请稍后重试。',
      })
    } finally {
      if (token === this.latestWorkspaceLoad) {
        this.updateState({ sessionsLoading: false })
      }
    }
  }

  async selectSession(
    wsId: string,
    sessionId: string,
    options: SelectSessionOptions = {},
  ): Promise<void> {
    if (
      !options.force &&
      wsId === this.state.workspaceId &&
      sessionId === this.state.activeSessionId &&
      !this.state.legacyMode &&
      this.state.session !== null
    ) {
      return
    }

    this.clearCancelGraceTimer()
    this.clearTaskPollTimer()
    this.taskPollErrorCount = 0
    this.liveTaskSyncInFlight = false
    this.liveTaskSyncPending = false
    this.streamAbort?.abort()
    this.streamAbort = null
    this.activeTransport = null
    this.activeWorkToken += 1
    this.latestSessionLoad += 1
    this.latestRestoreToken += 1
    const token = this.latestSessionLoad
    this.updateState({
      sessionLoading: true,
      working: false,
      error: '',
      activeTurn: null,
      progress: '',
      liveSteps: [],
      streamingReply: '',
      cancelling: false,
      cancelledNotice: '',
      taskPolling: false,
      taskContinuing: false,
      taskStopping: false,
      taskStopNotice: '',
      taskStopPendingConfirmation: false,
      liveTaskId: null,
      streamSegmentCommitted: false,
      optimisticTaskInputs: [],
      taskInputSubmitting: false,
      lateTaskInputNotice: null,
      taskRevising: false,
      taskReviseError: '',
      rewinding: false,
      rewindAction: null,
      draftExclusions: [],
      rewindError: '',
    })

    const transport = this.api.createWorkspaceTransport(wsId, sessionId)

    try {
      const loaded = await transport.readSession()
      if (this.disposed || token !== this.latestSessionLoad) return

      this.resetSession({
        reason: 'session_select',
        clearSession: false,
        clearCredentials: true,
      })
      this.activeTransport = transport
      this.updateState({
        workspaceId: wsId,
        activeSessionId: sessionId,
        session: loaded,
        approvals: hydrateApprovalStateFromSession(loaded),
        legacyMode: false,
      })
      this.storage.saveThreadId(wsId, sessionId)
      await this.resumeLoadedSessionProgress(transport, loaded, sessionId)
    } catch (cause) {
      if (this.disposed || token !== this.latestSessionLoad) return
      this.updateState({
        error:
          cause instanceof ApiError
            ? cause.message
            : '加载对话失败，请稍后重试。',
      })
    } finally {
      if (token === this.latestSessionLoad) {
        this.updateState({ sessionLoading: false })
      }
    }
  }

  createNewSession(wsId = this.state.workspaceId): void {
    this.resetSession({
      reason: 'new_session',
      clearSession: true,
      clearCredentials: true,
      bumpSessionLoad: true,
    })
    if (wsId && wsId !== this.state.workspaceId) {
      this.updateState({ workspaceId: wsId })
    }
    if (wsId) {
      this.storage.saveThreadId(wsId, null)
    }
  }

  async restoreLegacySession(rawCredentials: string): Promise<boolean> {
    if (this.restoring || this.state.rewinding) return false
    this.restoring = true
    const restoreToken = ++this.latestRestoreToken
    const wasWorking = this.state.working
    let restoreWorkToken: number | null = null
    if (!wasWorking) {
      restoreWorkToken = ++this.activeWorkToken
      this.updateState({ working: true, dialogError: '', error: '' })
    } else {
      this.updateState({ dialogError: '' })
    }

    try {
      const parsed = parseCredentials(rawCredentials)
      const transport = this.api.createLegacyTransport(parsed)
      const loaded = await transport.readSession()
      if (this.disposed || restoreToken !== this.latestRestoreToken) {
        return false
      }

      this.resetSession({
        reason: 'legacy_restore',
        clearSession: true,
        clearCredentials: true,
        bumpWorkspaceLoad: true,
        bumpSessionLoad: true,
      })
      this.activeTransport = transport
      this.updateState({
        credentials: parsed,
        legacyMode: true,
        session: loaded,
        approvals: hydrateApprovalStateFromSession(loaded),
        activeSessionId: null,
        dialogError: '',
      })
      await this.resumeLoadedSessionProgress(transport, loaded, parsed.id)
      return true
    } catch (cause) {
      if (!this.disposed && restoreToken === this.latestRestoreToken) {
        const shouldResetWorking =
          restoreWorkToken !== null && this.activeWorkToken === restoreWorkToken
        this.updateState({
          dialogError:
            cause instanceof ApiError
              ? cause.message
              : '会话凭据无效或无法读取，请检查后重试。',
          ...(shouldResetWorking ? { working: false } : {}),
        })
      }
      return false
    } finally {
      this.restoring = false
    }
  }

  private getSteerTargetTaskId(): string | null {
    if (
      this.state.legacyMode ||
      this.state.taskStopping ||
      this.state.rewinding
    ) {
      return null
    }
    if (this.state.working) {
      return this.state.liveTaskId
    }
    const task = this.state.session?.task
    const effectiveStatus = getEffectiveTaskStatus(
      this.state.session,
      this.state.approvals.resolvedById,
    )
    if (task?.id && effectiveStatus === 'running') {
      return task.id
    }
    return null
  }

  private getAnswerTargetTaskId(): string | null {
    if (
      this.state.legacyMode ||
      this.state.taskStopping ||
      this.state.rewinding ||
      this.state.working
    ) {
      return null
    }
    const task = this.state.session?.task
    const effectiveStatus = getEffectiveTaskStatus(
      this.state.session,
      this.state.approvals.resolvedById,
    )
    if (task?.id && effectiveStatus === 'waiting_input') {
      return task.id
    }
    return null
  }

  private hasPendingTaskInputs(): boolean {
    if (this.state.optimisticTaskInputs.some((i) => i.status === 'pending')) {
      return true
    }
    return Boolean(
      this.state.session?.task?.inputs?.some((i) => i.status === 'pending'),
    )
  }

  private nextOptimisticSequence(): number {
    let maxSeq = 0
    for (const item of this.state.session?.task?.inputs ?? []) {
      if (item.sequence > maxSeq) maxSeq = item.sequence
    }
    for (const item of this.state.optimisticTaskInputs) {
      if (item.sequence > maxSeq) maxSeq = item.sequence
    }
    return maxSeq + 1
  }

  private async syncLiveTaskInputs(
    transport: SessionTransport,
    epoch: number,
  ): Promise<void> {
    if (!this.isCurrentTransport(transport, epoch)) return
    if (this.liveTaskSyncInFlight) {
      this.liveTaskSyncPending = true
      return
    }
    this.liveTaskSyncInFlight = true
    const requestId = this.state.activeTurn?.request_id
    try {
      const latest = await transport.readSession()
      const session = this.state.session
      if (
        !this.isCurrentTransport(transport, epoch) ||
        !requestId ||
        requestId !== this.state.activeTurn?.request_id ||
        !session?.task ||
        latest.task?.id !== session.task.id
      )
        return
      // Only the stream commits replies. A snapshot may already include a later segment.
      this.updateState({
        session: {
          ...session,
          task: {
            ...session.task,
            inputs: mergeTaskInputs(latest.task.inputs, session.task.inputs),
          },
        },
      })
    } catch {
      // Non-fatal live task sync failure during stream.
    } finally {
      if (this.isCurrentTransport(transport, epoch)) {
        this.liveTaskSyncInFlight = false
        const pending = this.liveTaskSyncPending
        this.liveTaskSyncPending = false
        if (pending && this.state.working)
          void this.syncLiveTaskInputs(transport, epoch)
      }
    }
  }

  private async followTurn(
    transport: SessionTransport,
    request: ActiveTurn,
  ): Promise<void> {
    const epoch = this.sessionEpoch
    const sessionId = transport.sessionId

    const workToken = this.activeWorkToken
    const isCurrent = () =>
      workToken === this.activeWorkToken &&
      !this.disposed &&
      this.sessionEpoch === epoch &&
      this.activeTransport === transport &&
      (transport.mode === 'workspace'
        ? transport.workspaceId === this.state.workspaceId &&
          transport.sessionId === this.state.activeSessionId
        : this.state.legacyMode &&
          this.state.credentials?.id === transport.sessionId)

    if (!isActiveTurnContinuation(request)) {
      this.storage.persistActiveTurn(sessionId, request)
    }
    const controller = new AbortController()
    this.streamAbort = controller
    const initialProgress = createInitialProgressState()
    const initialLiveTaskId =
      transport.mode === 'workspace' &&
      this.state.session?.task?.id &&
      this.state.session.task.status === 'running'
        ? this.state.session.task.id
        : null
    this.updateState({
      streamingReply: '',
      cancelling: false,
      cancelledNotice: '',
      progress: initialProgress.progress,
      liveSteps: initialProgress.steps,
      liveTaskId: initialLiveTaskId,
      streamSegmentCommitted: false,
    })

    try {
      const turn = await transport.streamTurn(request, {
        onProgress: async (event: TurnProgress) => {
          if (!isCurrent()) return
          if (event.stage === 'task_started') {
            const taskId =
              typeof event.task_id === 'string' ? event.task_id.trim() : ''
            if (taskId) {
              const currentSession = this.state.session
              const nextTask =
                currentSession?.task?.id === taskId
                  ? {
                      ...currentSession.task,
                      status: 'running' as const,
                      pending_action_id: null,
                      question: null,
                    }
                  : {
                      id: taskId,
                      status: 'running' as const,
                      pending_action_id: null,
                      question: null,
                      inputs: [],
                    }
              this.updateState({
                liveTaskId: taskId,
                lateTaskInputNotice: null,
                ...(currentSession
                  ? {
                      session: {
                        ...currentSession,
                        task: nextTask,
                      },
                    }
                  : {}),
              })
            }
            return
          }

          if (event.stage === 'reply_completed') {
            const committedTurn = event.turn
            const { state: nextProgress } = reduceTurnProgress(
              {
                progress: this.state.progress,
                steps: [...this.state.liveSteps],
              },
              event,
            )
            const currentSession = this.state.session
            if (currentSession) {
              const mergedTurns = deduplicateTurnsById([
                ...currentSession.turns,
                committedTurn,
              ])
              const currentTask = currentSession.task
              const updatedInputs = currentTask?.inputs?.map((item) =>
                item.after_turn_id === null && item.status === 'pending'
                  ? { ...item, after_turn_id: committedTurn.id }
                  : item,
              )
              const updatedTask = currentTask
                ? {
                    ...currentTask,
                    ...(updatedInputs ? { inputs: updatedInputs } : {}),
                  }
                : null
              const updatedOptimistic = this.state.optimisticTaskInputs.map(
                (item) =>
                  item.after_turn_id === null && item.status === 'pending'
                    ? { ...item, after_turn_id: committedTurn.id }
                    : item,
              )
              this.updateState({
                session: {
                  ...currentSession,
                  turns: mergedTurns,
                  task: updatedTask,
                },
                optimisticTaskInputs: updatedOptimistic,
                streamingReply: '',
                streamSegmentCommitted: true,
                progress: nextProgress.progress,
                liveSteps: nextProgress.steps,
                answerAnnouncement: committedTurn.reply,
              })
              this.deps.onAnswerAnnounced?.(committedTurn.reply)
              const segmentEffects = deriveTurnEffects(committedTurn)
              if (hasSideEffects(segmentEffects)) {
                this.deps.onSideEffects?.(segmentEffects)
              }
            } else {
              this.updateState({
                streamingReply: '',
                streamSegmentCommitted: true,
                progress: nextProgress.progress,
                liveSteps: nextProgress.steps,
              })
            }
            void this.syncLiveTaskInputs(transport, epoch)
            return
          }

          const { state: nextProgress, shouldYieldPaint } = reduceTurnProgress(
            {
              progress: this.state.progress,
              steps: [...this.state.liveSteps],
            },
            event,
          )
          const shouldClearStreamingReply =
            event.stage === 'tool_started' ||
            event.stage === 'parallel_started' ||
            (event.stage === 'planning' && event.reset_reply === true)
          this.updateState({
            progress: nextProgress.progress,
            liveSteps: nextProgress.steps,
            ...(shouldClearStreamingReply ? { streamingReply: '' } : {}),
          })
          if (
            this.hasPendingTaskInputs() &&
            (event.stage === 'planning' ||
              event.stage === 'tool_started' ||
              event.stage === 'parallel_started')
          ) {
            void this.syncLiveTaskInputs(transport, epoch)
          }
          if (shouldYieldPaint) {
            await this.yieldPaint()
          }
        },
        onDelta: (chunk: string) => {
          if (!chunk || !isCurrent()) return
          const wasEmptyReply = this.state.streamingReply === ''
          const nextProgress = reduceStreamDeltaProgress({
            progress: this.state.progress,
            steps: [...this.state.liveSteps],
          })
          this.updateState({
            progress: nextProgress.progress,
            liveSteps: nextProgress.steps,
            streamingReply: this.state.streamingReply + chunk,
          })
          if (wasEmptyReply && this.hasPendingTaskInputs()) {
            void this.syncLiveTaskInputs(transport, epoch)
          }
          this.deps.onStreamDelta?.(chunk)
        },
        onCancelled: (payload: StreamCancelledPayload) => {
          if (!isCurrent()) return
          this.finalizeCancelledTurn(sessionId, request, payload.message)
        },
        signal: controller.signal,
      })

      if (!isCurrent()) return
      if (!turn) {
        if (
          this.state.cancelling &&
          this.state.activeTurn?.request_id === request.request_id
        ) {
          this.finalizeCancelledTurn(sessionId, request, '已停止生成。')
        }
        return
      }

      this.clearActiveTurn(sessionId, request)
      if (!this.state.session) return

      const alreadyPresent = this.state.session.turns.some(
        (item) => item.id === turn.id,
      )
      if (!alreadyPresent) {
        this.updateState({
          session: {
            ...this.state.session,
            turns: [...this.state.session.turns, turn],
          },
          answerAnnouncement: turn.reply,
        })
        this.deps.onAnswerAnnounced?.(turn.reply)
      }

      const latest = await transport.readSession()
      if (!isCurrent() || !this.state.session) return

      this.applySessionSnapshot(latest, { preservePagination: true })

      if (transport.mode === 'workspace' && transport.workspaceId) {
        await this.refreshThreadList(transport.workspaceId)
        if (!isCurrent()) return
        this.deps.onSessionsChanged?.()
      }

      const effects = deriveTurnEffects(turn)
      if (hasSideEffects(effects)) {
        this.deps.onSideEffects?.(effects)
      }

      if (
        isTaskPollingStatus(latest.task?.status) ||
        Boolean(latest.active_request) ||
        latest.task?.status === 'waiting_approval'
      ) {
        this.taskPollErrorCount = 0
        this.scheduleTaskPoll(
          transport,
          epoch,
          latest.task?.status === 'waiting_approval',
        )
      }
    } catch (cause) {
      if (isAbortError(cause) || !isCurrent()) return
      if (
        cause instanceof TurnEndedError ||
        (cause instanceof ApiError &&
          typeof cause.status === 'number' &&
          cause.status > 0 &&
          cause.status < 500)
      ) {
        this.clearActiveTurn(sessionId, request)
        if (request.text) {
          this.updateState({
            draftExclusions: request.exclude_listing_ids ?? [],
          })
          this.deps.onDraftRestore?.(request.text)
        }
        if (cause instanceof ApiError && cause.status === 409) {
          void this.syncSessionAfterConflict(transport, epoch)
        }
      } else {
        this.updateState({
          cancelling: false,
          streamingReply: '',
          progress: '连接中断，可以恢复这一轮。',
        })
      }
      throw cause
    } finally {
      if (this.streamAbort === controller) {
        this.clearCancelGraceTimer()
        this.streamAbort = null
      }
    }
  }

  private async syncSessionAfterConflict(
    transport: SessionTransport,
    epoch: number,
  ): Promise<void> {
    const revision = this.progressRevision
    try {
      const sequence = ++this.snapshotSequence
      const latest = await transport.readSession()
      if (
        revision !== this.progressRevision ||
        !this.acceptSnapshot(transport, epoch, sequence)
      )
        return
      const changed = this.applySessionSnapshot(latest, {
        preservePagination: true,
      })
      if (changed && transport.mode === 'workspace' && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }
      this.syncTaskContinuation(transport, latest, epoch)
    } catch {
      if (
        revision === this.progressRevision &&
        this.isCurrentTransport(transport, epoch) &&
        this.state.session
      ) {
        this.syncTaskContinuation(transport, this.state.session, epoch)
      }
    }
  }

  send(
    message: string,
    attachments?: TurnAttachment[],
    options: SendTurnOptions = {},
  ): Promise<void> {
    const trimmed = message.trim()
    const normalizedAttachments = attachments?.length ? [...attachments] : []
    const taskStatus = getEffectiveTaskStatus(
      this.state.session,
      this.state.approvals.resolvedById,
    )
    if (
      (!trimmed && !normalizedAttachments.length) ||
      this.state.activeTurn ||
      this.state.working ||
      this.state.rewinding ||
      this.state.taskPolling ||
      this.state.taskStopping ||
      this.state.taskRevising ||
      isTaskInProgress(taskStatus)
    ) {
      return Promise.resolve()
    }

    this.updateState({
      cancelledNotice: '',
      taskStopNotice: '',
      taskStopPendingConfirmation: false,
      lateTaskInputNotice: null,
      optimisticTaskInputs: [],
    })

    return this.runExclusiveAction(async () => {
      const exclusions = this.state.draftExclusions
      const request: ActiveTurn = {
        ...(exclusions.length ? { exclude_listing_ids: exclusions } : {}),
        request_id: this.generateRequestId(),
        text: trimmed,
        tool: null,
        ...(normalizedAttachments.length
          ? { attachments: normalizedAttachments }
          : {}),
      }

      if (this.state.legacyMode && this.state.credentials) {
        const transport =
          this.activeTransport ??
          this.api.createLegacyTransport(this.state.credentials)
        this.activeTransport = transport
        options.onAccepted?.()
        this.updateState({
          draftExclusions: [],
          answerAnnouncement: '',
          activeTurn: request,
        })
        await this.followTurn(transport, request)
        return
      }

      const wsId = this.state.workspaceId
      const epoch = this.sessionEpoch
      let targetId = this.state.activeSessionId
      let transport = this.activeTransport

      if (!targetId || !this.state.session) {
        const created = await this.api.createWorkspaceSession(wsId)
        if (wsId !== this.state.workspaceId || epoch !== this.sessionEpoch)
          return
        targetId = created.id
        transport = this.api.createWorkspaceTransport(wsId, created.id)
        this.activeTransport = transport
        this.storage.saveThreadId(wsId, created.id)
        this.updateState({
          credentials: { id: created.id, token: created.token },
          activeSessionId: created.id,
        })

        const loaded = await transport.readSession()
        if (wsId !== this.state.workspaceId || epoch !== this.sessionEpoch)
          return

        const summary: SessionSummary = {
          id: created.id,
          workspace_id: created.workspace_id,
          title: created.title || '新对话',
          mode: loaded.mode,
          turn_count: 0,
          has_pending: false,
          last_message_preview: null,
          updated_at: this.now(),
        }
        this.updateState({
          session: loaded,
          approvals: hydrateApprovalStateFromSession(loaded),
          sessions: [
            summary,
            ...this.state.sessions.filter((item) => item.id !== created.id),
          ],
        })
        this.deps.onSessionsChanged?.()
      } else if (
        !transport ||
        transport.mode !== 'workspace' ||
        transport.workspaceId !== wsId ||
        transport.sessionId !== targetId
      ) {
        transport = this.api.createWorkspaceTransport(wsId, targetId)
        this.activeTransport = transport
      }

      options.onAccepted?.()
      this.updateState({
        draftExclusions: [],
        answerAnnouncement: '',
        activeTurn: request,
      })
      await this.followTurn(transport, request)
    })
  }

  resume(): Promise<void> {
    return this.runExclusiveAction(async () => {
      const currentTurn = this.state.activeTurn
      if (!currentTurn) return
      const transport = this.resolveCurrentTransport()
      if (!transport) return
      await this.followTurn(transport, currentTurn)
    })
  }

  async stop(): Promise<void> {
    const currentTurn = this.state.activeTurn
    if (!this.state.working || !currentTurn || this.state.cancelling) return

    this.updateState({
      cancelling: true,
      progress: '正在停止生成…',
    })
    const reqId = currentTurn.request_id
    const transport = this.resolveCurrentTransport()
    const sid =
      transport?.sessionId ??
      this.state.activeSessionId ??
      this.state.credentials?.id ??
      null

    const abortAndFinalize = (targetSessionId: string | null) => {
      if (this.state.activeTurn?.request_id !== reqId) return
      this.clearCancelGraceTimer()
      this.streamAbort?.abort()
      this.finalizeCancelledTurn(targetSessionId, currentTurn, '已停止生成。')
    }

    const scheduleAbortAndFinalize = (
      targetSessionId: string | null,
      delayMs: number,
    ) => {
      this.clearCancelGraceTimer()
      this.cancelGraceTimer = this.timers.setTimeout(() => {
        this.cancelGraceTimer = null
        abortAndFinalize(targetSessionId)
      }, delayMs)
    }

    scheduleAbortAndFinalize(sid, CANCEL_GRACE_MS)

    if (!transport?.supportsServerCancel || !transport.cancelTurn) {
      abortAndFinalize(sid)
      return
    }

    try {
      const res = await transport.cancelTurn(reqId)
      if (this.state.activeTurn?.request_id !== reqId) return
      if (res.status === 'cancelled' || res.status === 'not_running') {
        scheduleAbortAndFinalize(transport.sessionId, CANCEL_SETTLED_GRACE_MS)
      }
    } catch {
      abortAndFinalize(transport.sessionId)
    }
  }

  async loadOlder(): Promise<boolean> {
    let loaded = false
    await this.runExclusiveAction(async () => {
      const current = this.state.session
      if (!current?.before) return
      const transport = this.resolveCurrentTransport()
      if (!transport) return
      const epoch = this.sessionEpoch
      const page = await transport.readSession(current.before)
      if (
        this.disposed ||
        this.sessionEpoch !== epoch ||
        this.activeTransport !== transport ||
        !this.state.session
      ) {
        return
      }
      const mergedTurns = deduplicateTurnsById([
        ...page.turns,
        ...this.state.session.turns,
      ])
      this.updateState({
        session: {
          ...this.state.session,
          before: page.before,
          task_inputs: mergeInputHistory(page, this.state.session),
          turns: mergedTurns,
        },
        approvals: mergeResolvedActionsFromSession(this.state.approvals, page),
      })
      loaded = true
    })
    return loaded
  }

  async previewRewind(target: RewindTarget): Promise<RewindPreview | null> {
    const transport = this.resolveCurrentTransport()
    if (!transport) throw new ApiError('当前对话尚未保存，无法预览回退。')
    const epoch = this.sessionEpoch
    const preview = await transport.previewRewind(target)
    return this.isCurrentTransport(transport, epoch) ? preview : null
  }

  async rewind(
    target: RewindTarget,
    version: string,
    mode: 'draft' | 'resend',
    nextText?: string,
    undoActionIds: string[] = [],
    undoListingIds: string[] = [],
    excludeListingIds: string[] = [],
  ): Promise<RewindResponse | null> {
    if (
      this.state.rewinding ||
      !version ||
      this.state.taskStopping ||
      this.state.taskRevising
    )
      return null
    const trimmed = mode === 'resend' ? (nextText ?? '').trim() : ''
    if (mode === 'resend' && !trimmed) {
      return null
    }

    const epoch = this.sessionEpoch
    const wsId = this.state.workspaceId
    const isLegacy = this.state.legacyMode
    const transport = this.resolveCurrentTransport()
    const sid =
      transport?.sessionId ??
      this.state.activeSessionId ??
      this.state.session?.id ??
      null

    this.updateState({
      rewinding: true,
      rewindAction: mode,
      rewindError: '',
    })

    try {
      if (isLegacy) {
        if (!this.state.credentials || !transport) {
          throw new ApiError('当前会话凭据不可用，无法回退消息。')
        }
      } else if (!sid || !transport) {
        throw new ApiError('当前对话尚未保存，无法回退消息。')
      }

      const saved = this.storage.readSavedTurn(transport.sessionId)
      const result = await transport.rewind(
        target,
        version,
        undoActionIds,
        undoListingIds,
      )
      if (!this.isCurrentTransport(transport, epoch)) return null
      if ('preview' in result) return result

      this.clearTaskPollTimer()
      this.taskPollErrorCount = 0
      this.sessionEpoch += 1
      this.activeWorkToken += 1
      this.taskInputQueue = Promise.resolve()
      this.liveTaskSyncInFlight = false
      this.liveTaskSyncPending = false
      this.streamAbort?.abort()
      this.streamAbort = null
      if (saved)
        this.storage.clearSavedTurn(transport.sessionId, saved.request_id)
      if (this.state.activeTurn)
        this.clearActiveTurn(transport.sessionId, this.state.activeTurn)
      this.updateState({
        working: false,
        optimisticTaskInputs: [],
        taskInputSubmitting: false,
        lateTaskInputNotice: null,
        answerAnnouncement: '',
        draftExclusions: [...excludeListingIds],
        session: result.session,
        approvalRecheckingId: null,
        approvals: hydrateApprovalStateFromSession(result.session),
        error: '',
        cancelledNotice: '',
        taskPolling: false,
        taskContinuing: false,
        taskStopping: false,
        taskStopNotice: '',
        taskStopPendingConfirmation: false,
        taskRevising: false,
        taskReviseError: '',
        rewindError: '',
        rewinding: false,
        rewindAction: null,
      })

      if (!isLegacy && wsId) {
        void this.refreshThreadList(wsId)
        this.deps.onSessionsChanged?.()
      }

      const appliedMode = result.replayed ? 'draft' : mode
      this.deps.onRewindApplied?.(result, appliedMode)

      if (appliedMode === 'draft') {
        const draft = nextText !== undefined ? nextText : result.restored_text
        this.deps.onDraftRestore?.(draft)
      } else {
        await this.send(trimmed)
      }

      return result
    } catch (cause) {
      if (!this.disposed && this.sessionEpoch === epoch) {
        const fallback =
          mode === 'draft'
            ? '撤回消息失败，请稍后重试。'
            : '回退消息失败，请稍后重试。'
        this.updateState({
          rewindError: cause instanceof ApiError ? cause.message : fallback,
        })
      }
      return null
    } finally {
      if (
        !this.disposed &&
        this.sessionEpoch === epoch &&
        this.state.rewinding
      ) {
        this.updateState({
          rewinding: false,
          rewindAction: null,
        })
      }
    }
  }

  async resolveApproval(
    action: PendingAction,
    decision: ApprovalDecision,
    selectedIds?: string[],
  ): Promise<PendingAction | null> {
    if (
      this.state.rewinding ||
      this.state.taskRevising ||
      this.state.taskStopping
    ) {
      return null
    }
    const targetSessionId =
      action.session_id ||
      this.state.activeSessionId ||
      this.state.session?.id ||
      ''
    const targetWorkspaceId = action.workspace_id || this.state.workspaceId
    if (!targetSessionId || !targetWorkspaceId) return null
    const effectiveTaskStatus = getEffectiveTaskStatus(
      this.state.session,
      this.state.approvals.resolvedById,
    )
    if (
      this.state.taskStopping ||
      this.state.taskStopPendingConfirmation ||
      this.state.approvalRecheckingId === action.id ||
      effectiveTaskStatus === 'verifying' ||
      this.state.approvals.busyById[action.id] ||
      this.state.approvals.resolvedById[action.id] ||
      this.state.session?.id !== targetSessionId ||
      (this.state.session.task &&
        this.state.session.task.pending_action_id !== action.id)
    ) {
      return null
    }

    const options = getSaveOptions(this.state.session.pending_action ?? action)
    const selection = options
      ?.filter((option) => selectedIds?.includes(option.id))
      .map((option) => option.id)
    if (
      decision === 'approve' &&
      selection &&
      (!selection.length || selection.length !== selectedIds?.length)
    )
      return null

    const epoch = this.sessionEpoch
    this.clearTaskPollTimer()
    const revision = ++this.progressRevision
    let approvalFailure: unknown = null
    const updated = await runPendingApproval({
      selectedIds: selection,
      action,
      decision,
      workspaceId: targetWorkspaceId,
      sessionId: targetSessionId,
      getApprovalState: () => this.state.approvals,
      setApprovalState: (approvals) => this.updateState({ approvals }),
      getSession: () => this.state.session,
      setSession: (session) => {
        if (session !== this.state.session) {
          this.updateState({ session })
        }
      },
      api: this.api,
      isCurrent: () =>
        !this.disposed &&
        this.sessionEpoch === epoch &&
        revision === this.progressRevision,
      onError: (cause) => {
        approvalFailure = cause
      },
    })

    if (
      this.disposed ||
      this.sessionEpoch !== epoch ||
      revision !== this.progressRevision
    ) {
      return null
    }

    const transport = this.resolveCurrentTransport()

    if (!updated) {
      const isConflictError =
        approvalFailure instanceof ApiError &&
        (approvalFailure.code === 'action_expired' ||
          approvalFailure.status === 409 ||
          approvalFailure.status === 404 ||
          approvalFailure.status === 410)

      const session = this.state.session
      if (
        !isConflictError &&
        decision === 'approve' &&
        session.task?.pending_action_id === action.id
      ) {
        this.updateState({
          session: {
            ...session,
            task: { ...session.task, status: 'verifying' },
          },
          approvals: clearApprovalError(this.state.approvals, action.id),
        })
      }
      if (transport && transport.sessionId === targetSessionId) {
        this.updateState({ approvalRecheckingId: action.id })
        try {
          const sequence = ++this.snapshotSequence
          const latest = await transport.readSession()
          if (
            revision === this.progressRevision &&
            this.acceptSnapshot(transport, epoch, sequence) &&
            this.state.session
          ) {
            const changed = this.applySessionSnapshot(latest, {
              preservePagination: true,
              preserveApprovalError: isConflictError || !session.task,
            })
            if (!isConflictError) {
              const latestAction = this.state.approvals.resolvedById[action.id]
              const isNowVerifying =
                latest.task?.status === 'verifying' ||
                latestAction?.status === 'verifying'
              const matchesDecision =
                (decision === 'approve' &&
                  latestAction?.status === 'approved') ||
                (decision === 'reject' && latestAction?.status === 'rejected')
              if (
                isNowVerifying ||
                matchesDecision ||
                latestAction?.status === 'failed'
              ) {
                this.updateState({
                  approvals: clearApprovalError(
                    this.state.approvals,
                    action.id,
                  ),
                })
              } else if (latestAction && latestAction.status !== 'pending') {
                this.updateState({
                  approvals: markApprovalFailed(
                    this.state.approvals,
                    action.id,
                    '该待审批操作状态已更新，已同步后台最新结果。',
                  ),
                })
              }
            }
            if (changed && !this.state.legacyMode && this.state.workspaceId) {
              void this.refreshThreadList(this.state.workspaceId)
              this.deps.onSessionsChanged?.()
            }
            this.syncTaskContinuation(transport, latest, epoch)
          }
        } catch {
          if (
            revision === this.progressRevision &&
            this.isCurrentTransport(transport, epoch)
          ) {
            this.updateState({
              approvals: markApprovalFailed(
                this.state.approvals,
                action.id,
                '审批请求连接中断，暂无法确认后台结果；正在核对最新进度，请勿重复提交。',
              ),
            })
            this.taskPollErrorCount = 0
            this.scheduleTaskPoll(transport, epoch)
          }
        }
      }
      return null
    }

    const effects = deriveApprovalEffects(updated)
    if (hasSideEffects(effects)) {
      this.deps.onSideEffects?.(effects)
    }

    if (transport && transport.sessionId === targetSessionId) {
      try {
        const sequence = ++this.snapshotSequence
        const latest = await transport.readSession()
        if (
          revision === this.progressRevision &&
          this.acceptSnapshot(transport, epoch, sequence) &&
          this.state.session
        ) {
          this.applySessionSnapshot(latest, {
            preservePagination: true,
            resolvedOverride: updated,
            skipApprovalEffectId:
              updated.status === 'approved' ? updated.id : undefined,
          })
          this.syncTaskContinuation(transport, latest, epoch)
        }
      } catch {
        if (
          revision === this.progressRevision &&
          this.isCurrentTransport(transport, epoch) &&
          (this.state.session?.task || updated.status === 'verifying')
        ) {
          this.taskPollErrorCount = 0
          this.scheduleTaskPoll(transport, epoch)
        }
      }
    }

    if (
      this.disposed ||
      this.sessionEpoch !== epoch ||
      revision !== this.progressRevision
    ) {
      return null
    }

    if (!this.state.legacyMode && this.state.workspaceId) {
      void this.refreshThreadList(this.state.workspaceId)
      this.deps.onSessionsChanged?.()
    }

    return updated
  }

  steerTask(message: string, options: SendTurnOptions = {}) {
    return this.submitTaskInput('steer', message, options)
  }

  answerTask(message: string, options: SendTurnOptions = {}) {
    return this.submitTaskInput('answer', message, options)
  }

  private async submitTaskInput(
    kind: TaskInput['kind'],
    text: string,
    options: SendTurnOptions,
  ): Promise<TaskInputReceipt | null> {
    const answer = kind === 'answer'
    const taskId = answer
      ? this.getAnswerTargetTaskId()
      : this.getSteerTargetTaskId()
    const transport = this.resolveCurrentTransport()
    const submit = answer ? transport?.answerTask : transport?.steerTask
    if (
      !text.trim() ||
      this.state.taskStopPendingConfirmation ||
      this.state.taskRevising ||
      this.state.session?.task?.stop_requested ||
      !taskId ||
      !transport ||
      !submit ||
      (answer && this.state.taskInputSubmitting)
    )
      return null

    const epoch = this.sessionEpoch
    const id = this.generateRequestId()
    const optimistic: TaskInput = {
      sending: true,
      id,
      task_id: taskId,
      text,
      kind,
      status: 'pending',
      sequence: this.nextOptimisticSequence(),
      after_turn_id: answer
        ? (this.state.session?.turns.at(-1)?.id ?? null)
        : null,
    }
    this.updateState({
      optimisticTaskInputs: [...this.state.optimisticTaskInputs, optimistic],
      ...(answer ? { taskInputSubmitting: true } : {}),
      error: '',
      lateTaskInputNotice: null,
    })
    options.onAccepted?.()

    const run = async () => {
      if (!this.isCurrentTransport(transport, epoch)) return null
      try {
        const receipt = await submit.call(transport, taskId, {
          request_id: id,
          text,
        })
        if (!this.isCurrentTransport(transport, epoch)) return null
        const session = this.state.session
        const task = session?.task
        const late = receipt.input.status === 'unapplied'
        // An old receipt belongs in history, never in another task's composer.
        if (!session || task?.id !== taskId) {
          if (session && late) {
            this.updateState({
              session: {
                ...session,
                task_inputs: upsertTaskInput(
                  session.task_inputs,
                  receipt.input,
                ),
              },
            })
          }
          return receipt
        }
        const current = task.inputs?.find((item) => item.id === id)
        const status =
          !current && task.status === (answer ? 'waiting_input' : 'running')
            ? receipt.task_status
            : task.status
        if (late) {
          this.updateState({
            lateTaskInputNotice: buildLateTaskInputNotice(
              receipt.input,
              status,
            ),
          })
          this.deps.onDraftRestore?.(text, { preserveExisting: true })
        }
        if (status !== task.status) {
          this.appliedSnapshot = ++this.snapshotSequence
          this.clearTaskPollTimer()
        }
        const inputs = current
          ? task.inputs
          : upsertTaskInput(task.inputs, receipt.input)
        this.updateState({
          ...(status !== 'running' ? { liveTaskId: null } : {}),
          ...(!isTaskPollingStatus(status) ? { taskPolling: false } : {}),
          session: {
            ...session,
            task: {
              ...task,
              status,
              inputs,
              question:
                status === 'waiting_input' || status === 'waiting_continue'
                  ? task.question
                  : null,
            },
          },
        })
        if (!this.state.working) {
          if (late && status !== task.status) {
            void this.syncSessionAfterConflict(transport, epoch)
          } else if (isTaskPollingStatus(status) && !this.state.taskPolling) {
            this.taskPollErrorCount = 0
            this.scheduleTaskPoll(transport, epoch)
          }
        }
        return receipt
      } catch (cause) {
        if (
          !this.isCurrentTransport(transport, epoch) ||
          this.state.session?.task?.id !== taskId
        )
          return null
        this.updateState({
          error:
            cause instanceof ApiError
              ? cause.message
              : answer
                ? '提交补答失败，请稍后重试。'
                : '发送中途引导失败，请稍后重试。',
        })
        this.deps.onDraftRestore?.(text, { preserveExisting: true })
        if (
          cause instanceof ApiError &&
          [409, 404, 410].includes(cause.status ?? 0) &&
          !this.state.working &&
          isTaskInProgress(this.state.session?.task?.status ?? null)
        )
          void this.syncSessionAfterConflict(transport, epoch)
        return null
      } finally {
        if (this.isCurrentTransport(transport, epoch))
          this.updateState({
            optimisticTaskInputs: this.state.optimisticTaskInputs.filter(
              (item) => item.id !== id,
            ),
            ...(answer ? { taskInputSubmitting: false } : {}),
          })
      }
    }
    if (answer) return run()
    const queued = this.taskInputQueue.then(run, run)
    this.taskInputQueue = queued
    return queued
  }

  async reviseTask(
    pendingActionId: string,
    text: string,
  ): Promise<AgentSession | null> {
    if (
      this.disposed ||
      this.hasMutationInFlight() ||
      this.state.taskStopPendingConfirmation ||
      this.state.approvalRecheckingId ||
      this.state.activeTurn ||
      this.state.taskPolling
    ) {
      return null
    }

    const trimmed = text.trim()
    if (!trimmed) {
      this.updateState({ taskReviseError: '请输入修改要求后再提交。' })
      return null
    }

    const currentSession = this.state.session
    const targetAction =
      currentSession?.pending_action?.id === pendingActionId
        ? currentSession.pending_action
        : null
    if (
      !currentSession?.task?.id ||
      !isTaskPendingActionRevisable({
        effectiveAction: targetAction,
        session: currentSession,
        resolvedById: this.state.approvals.resolvedById,
        legacyMode: this.state.legacyMode,
      })
    ) {
      return null
    }

    const transport = this.resolveCurrentTransport()
    if (!transport?.reviseTask) {
      return null
    }

    const epoch = this.sessionEpoch
    const taskId = currentSession.task.id
    this.progressRevision++
    this.clearTaskPollTimer()
    this.updateState({
      taskRevising: true,
      taskReviseError: '',
      error: '',
    })

    try {
      const updated = await transport.reviseTask(taskId, pendingActionId, text)
      if (!this.isCurrentTransport(transport, epoch)) {
        return null
      }

      this.applySessionSnapshot(updated, {
        preservePagination: true,
        clearStopConfirmation: true,
      })
      this.updateState({
        taskRevising: false,
        taskReviseError: '',
      })

      if (transport.mode === 'workspace' && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }

      this.syncTaskContinuation(transport, updated, epoch)
      return updated
    } catch (cause) {
      if (!this.isCurrentTransport(transport, epoch)) {
        return null
      }

      const isConflict =
        cause instanceof ApiError &&
        (cause.code === 'task_revision_conflict' ||
          cause.code === 'action_expired' ||
          cause.status === 409 ||
          cause.status === 404 ||
          cause.status === 410)

      const message =
        cause instanceof ApiError && cause.message.trim()
          ? cause.message.trim()
          : isConflict
            ? '待审批操作已变动，请核对任务当前进度。'
            : '修改要求提交失败，请稍后重试。'

      let latest: AgentSession | null = null
      if (isConflict) {
        try {
          latest = await transport.readSession()
        } catch {
          // Keep the editor and its error if the current decision cannot be verified.
        }
        if (!this.isCurrentTransport(transport, epoch)) return null
      }
      const changed =
        latest &&
        this.applySessionSnapshot(latest, {
          preservePagination: true,
          clearStopConfirmation: true,
        })
      this.updateState({
        taskRevising: false,
        taskReviseError: message,
      })
      if (changed && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }
      this.syncTaskContinuation(transport, latest ?? currentSession, epoch)
      return null
    }
  }

  async continueTask(): Promise<void> {
    const task = this.state.session?.task
    const transport = this.resolveCurrentTransport()
    if (
      !transport?.continueTask ||
      task?.status !== 'waiting_continue' ||
      task.continue_after_turn_id == null ||
      task.stop_requested ||
      this.state.taskStopPendingConfirmation ||
      this.state.taskContinuing ||
      this.hasMutationInFlight()
    )
      return

    const epoch = this.sessionEpoch
    const sequence = ++this.snapshotSequence
    this.progressRevision++
    this.clearTaskPollTimer()
    const stillPaused = () => {
      const current = this.state.session?.task
      return (
        this.isCurrentTransport(transport, epoch) &&
        !this.state.taskStopping &&
        !this.state.taskStopPendingConfirmation &&
        current?.id === task.id &&
        current.status === 'waiting_continue' &&
        current.continue_after_turn_id === task.continue_after_turn_id
      )
    }
    this.updateState({ taskContinuing: true, error: '' })
    try {
      const updated = await transport.continueTask(
        task.id,
        task.continue_after_turn_id,
      )
      if (!stillPaused()) return
      // A focus refresh can read the same pause before the POST commits.
      if (sequence < this.appliedSnapshot) {
        await this.refreshSession()
        return
      }
      this.appliedSnapshot = ++this.snapshotSequence
      const changed = this.applySessionSnapshot(updated, {
        preservePagination: true,
      })
      if (changed && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }
      this.syncTaskContinuation(transport, updated, epoch)
    } catch {
      if (!stillPaused()) return
      await this.refreshSession()
      if (stillPaused()) {
        this.updateState({ error: TASK_CONTINUE_ERROR })
        this.scheduleTaskPoll(transport, epoch, true)
      }
    } finally {
      if (this.isCurrentTransport(transport, epoch))
        this.updateState({ taskContinuing: false })
    }
  }

  async stopTask(): Promise<AgentSession | null> {
    const task = this.state.session?.task
    const taskId = this.state.liveTaskId ?? task?.id ?? null
    const effectiveStatus = this.state.liveTaskId
      ? 'running'
      : getEffectiveTaskStatus(
          this.state.session,
          this.state.approvals.resolvedById,
        )
    if (
      !taskId ||
      (task?.id === taskId && task.stop_requested) ||
      this.state.taskStopPendingConfirmation ||
      !isTaskInProgress(effectiveStatus) ||
      this.state.taskStopping ||
      this.state.taskRevising
    ) {
      return null
    }

    const transport = this.resolveCurrentTransport()
    if (!transport?.stopTask) {
      return null
    }

    const epoch = this.sessionEpoch
    this.progressRevision++
    this.clearTaskPollTimer()
    this.updateState({
      taskStopping: true,
      approvals: { ...this.state.approvals, busyById: {} },
      taskPolling: false,
      taskStopNotice: '',
      taskStopPendingConfirmation: false,
      taskReviseError: '',
      error: '',
    })

    try {
      const updated = await transport.stopTask(taskId)
      if (!this.isCurrentTransport(transport, epoch)) {
        return null
      }

      this.appliedSnapshot = ++this.snapshotSequence
      // A stream can still be reading its final snapshot after clearing activeTurn.
      if (this.state.working) this.activeWorkToken += 1
      if (this.state.activeTurn) {
        const active = this.state.activeTurn
        this.streamAbort?.abort()
        this.clearActiveTurn(transport.sessionId, active)
      }

      this.applySessionSnapshot(updated, {
        preservePagination: true,
        clearStopConfirmation: true,
      })
      this.updateState({
        taskStopping: false,
        taskStopPendingConfirmation: false,
        taskStopNotice: '',
        working: false,
        optimisticTaskInputs: [],
        liveTaskId: null,
        streamSegmentCommitted: false,
        taskInputSubmitting: false,
      })

      if (transport.mode === 'workspace' && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }

      this.syncTaskContinuation(transport, updated, epoch)
      return updated
    } catch (cause) {
      if (!this.isCurrentTransport(transport, epoch)) {
        return null
      }

      if (
        cause instanceof ApiError &&
        (cause.status === 409 || cause.status === 404 || cause.status === 410)
      ) {
        try {
          const sequence = ++this.snapshotSequence
          const latest = await transport.readSession()
          if (this.acceptSnapshot(transport, epoch, sequence)) {
            this.applySessionSnapshot(latest, {
              preservePagination: true,
              clearStopConfirmation: true,
            })
            if (transport.mode === 'workspace' && transport.workspaceId) {
              void this.refreshThreadList(transport.workspaceId)
              this.deps.onSessionsChanged?.()
            }
            this.updateState({ taskStopping: false })
            this.syncTaskContinuation(transport, latest, epoch)
          }
        } catch {
          if (this.isCurrentTransport(transport, epoch)) {
            this.updateState({
              taskStopping: false,
              taskStopPendingConfirmation: true,
              taskStopNotice:
                cause.message.trim() ||
                '中止待确认：请核对最新进度或刷新页面。',
            })
            this.scheduleTaskPoll(transport, epoch)
          }
        }
        return null
      }

      this.updateState({
        taskStopping: false,
        taskStopPendingConfirmation: true,
        taskStopNotice:
          cause instanceof ApiError && cause.message.trim()
            ? `中止待确认：${cause.message.trim()}`
            : '中止待确认：未收到服务端回执，正在核对最新进度。',
      })
      this.taskPollErrorCount = 0
      this.scheduleTaskPoll(transport, epoch)
      return null
    }
  }

  async refreshSession(
    options: { silent?: boolean; reconnectStream?: boolean } = {},
  ): Promise<AgentSession | null> {
    if (this.disposed || this.hasMutationInFlight() || !this.state.session) {
      return null
    }
    const transport = this.resolveCurrentTransport()
    if (!transport) return null
    const previous = this.state.session
    const epoch = this.sessionEpoch
    this.clearTaskPollTimer()
    const revision = ++this.progressRevision
    try {
      const sequence = ++this.snapshotSequence
      const latest = await transport.readSession()
      if (
        revision !== this.progressRevision ||
        !this.isCurrentTransport(transport, epoch) ||
        this.hasMutationInFlight() ||
        !this.acceptSnapshot(transport, epoch, sequence)
      ) {
        return null
      }
      // A steering receipt may update the session while a focus refresh owns the poll timer.
      if (this.state.session !== previous) {
        if (this.state.session)
          this.syncTaskContinuation(transport, this.state.session, epoch)
        return null
      }
      const interruptedTurn = this.state.activeTurn
      if (
        interruptedTurn &&
        (!latest.active_request ||
          latest.active_request.request_id !== interruptedTurn.request_id)
      ) {
        this.clearActiveTurn(transport.sessionId, interruptedTurn)
      }
      const changed = this.applySessionSnapshot(latest, {
        preservePagination: true,
        clearStopConfirmation: true,
      })
      if (changed && transport.mode === 'workspace' && transport.workspaceId) {
        void this.refreshThreadList(transport.workspaceId)
        this.deps.onSessionsChanged?.()
      }
      if (
        options.reconnectStream &&
        latest.active_request &&
        this.state.activeTurn?.request_id ===
          latest.active_request.request_id &&
        !this.state.working
      ) {
        this.clearTaskPollTimer()
        this.updateState({ taskPolling: false })
        void this.runExclusiveAction(() =>
          this.followTurn(transport, latest.active_request!),
        )
      } else {
        this.syncTaskContinuation(transport, latest, epoch)
      }
      return latest
    } catch (cause) {
      if (
        revision !== this.progressRevision ||
        !this.isCurrentTransport(transport, epoch)
      )
        return null
      if (
        this.state.taskPolling ||
        this.state.taskStopPendingConfirmation ||
        isTaskPollingStatus(this.state.session?.task?.status)
      )
        this.scheduleTaskPoll(transport, epoch)
      else if (this.state.session?.task?.status === 'waiting_approval')
        this.scheduleTaskPoll(transport, epoch, true)
      if (!options.silent) {
        this.updateState({
          error:
            cause instanceof ApiError
              ? cause.message
              : '核对最新进度失败，请稍后重试。',
        })
      }
      return null
    }
  }

  async renameSession(
    wsId: string,
    sessionId: string,
    title: string,
  ): Promise<SessionSummary | null> {
    const nextTitle = title.trim()
    if (!nextTitle) return null

    try {
      const updated = await this.api.renameWorkspaceSession(
        wsId,
        sessionId,
        nextTitle,
      )
      if (!this.disposed && wsId === this.state.workspaceId) {
        const nextSessions = this.state.sessions.map((row) =>
          row.id === sessionId ? updated : row,
        )
        const nextSession =
          this.state.session &&
          !this.state.legacyMode &&
          this.state.activeSessionId === sessionId
            ? { ...this.state.session, title: updated.title }
            : this.state.session
        this.updateState({
          sessions: nextSessions,
          session: nextSession,
        })
      }
      return updated
    } catch (cause) {
      if (!this.disposed && wsId === this.state.workspaceId) {
        this.updateState({
          error:
            cause instanceof ApiError
              ? cause.message
              : '重命名失败，请稍后重试。',
        })
      }
      return null
    }
  }

  async deleteSession(wsId: string, sessionId: string): Promise<boolean> {
    if (this.deleting) return false
    this.deleting = true
    this.updateState({ error: '' })
    try {
      await this.api.deleteWorkspaceSession(wsId, sessionId)
      this.storage.clearSavedTurn(sessionId)
      if (this.disposed || wsId !== this.state.workspaceId) return true
      const remaining = this.state.sessions.filter(
        (item) => item.id !== sessionId,
      )
      const wasActive =
        !this.state.legacyMode && this.state.activeSessionId === sessionId
      this.updateState({ sessions: remaining })
      this.deps.onSessionsChanged?.()

      if (wasActive) {
        this.resetSession({
          reason: 'session_delete',
          clearSession: true,
          clearCredentials: true,
          bumpSessionLoad: true,
        })
        if (remaining.length > 0) {
          await this.selectSession(wsId, remaining[0].id)
        } else {
          this.storage.saveThreadId(wsId, null)
        }
      }
      return true
    } catch (cause) {
      if (!this.disposed && wsId === this.state.workspaceId) {
        this.updateState({
          error:
            cause instanceof ApiError
              ? cause.message
              : '删除对话失败，请稍后重试。',
        })
      }
      return false
    } finally {
      this.deleting = false
    }
  }

  async refreshThreadList(wsId = this.state.workspaceId): Promise<void> {
    if (!wsId) return
    const epoch = this.sessionEpoch
    try {
      const list = await this.api.fetchWorkspaceSessions(wsId)
      if (
        !this.disposed &&
        epoch === this.sessionEpoch &&
        wsId === this.state.workspaceId
      ) {
        this.updateState({ sessions: list })
      }
    } catch {
      // Non-fatal sidebar refresh failure.
    }
  }

  setError(message: string): void {
    if (this.state.error === message) return
    this.updateState({ error: message })
  }

  clearError(): void {
    this.setError('')
  }

  clearCancelledNotice(): void {
    if (!this.state.cancelledNotice) return
    this.updateState({ cancelledNotice: '' })
  }

  clearTaskReviseError(): void {
    if (!this.state.taskReviseError) return
    this.updateState({ taskReviseError: '' })
  }

  clearLateTaskInputNotice(): void {
    if (!this.state.lateTaskInputNotice) return
    this.updateState({ lateTaskInputNotice: null })
  }

  clearDialogError(): void {
    if (!this.state.dialogError) return
    this.updateState({ dialogError: '' })
  }

  clearDraftExclusions() {
    if (this.state.draftExclusions.length)
      this.updateState({ draftExclusions: [] })
  }

  clearRewindError(): void {
    if (!this.state.rewindError) return
    this.updateState({ rewindError: '' })
  }

  dispose(): void {
    this.disposed = true
    this.resetSession({
      reason: 'dispose',
      clearSession: true,
      clearSessionsList: true,
      clearCredentials: true,
      bumpWorkspaceLoad: true,
      bumpSessionLoad: true,
    })
    this.listeners.clear()
  }
}
