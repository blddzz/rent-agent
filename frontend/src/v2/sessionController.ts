import { ApiError, isAbortError } from '../http'
import {
  applyApproval,
  createClientRequestId,
  applySendMessageResponse,
  applySessionEvent,
  applySessionSnapshot,
  createEmptySessionState,
  formatSyncReason,
  invalidatePendingOnGenerationChange,
  prepareDraftSubmission,
  resolveSendErrorAction,
  type V2SessionState,
} from './state'
import {
  decideV2Approval,
  readV2Session,
  sendV2Message,
  streamV2SessionEvents,
} from './transport'
import { selectPlatformSaveSnapshots } from './listingApproval'
import {
  ACTIVE_TASK_STATUSES,
  DEFAULT_V2_PAGE_LIMIT,
  type ApprovalDecisionOptions,
  type MessageAttachmentInput,
  type PendingDraftSubmission,
  type SearchResultView,
  type SessionSummary,
} from './types'

const MAX_CONSECUTIVE_RESYNCS = 3
const RECONNECT_BACKOFF_MS = [250, 500, 1_000, 2_000, 5_000, 10_000] as const

export interface V2SessionControllerOptions {
  reconnectDelayMs?: (attempt: number) => number
  scheduleReconnect?: (callback: () => void, delayMs: number) => () => void
}

export interface SendMessageOutcome {
  ok: boolean
  clearInput: boolean
  deduplicated?: boolean
  error?: string
  code?: string
}

export interface V2SessionControllerCallbacks {
  onChange?: (state: V2SessionState) => void
  onSessionSummaryUpdated?: (summary: SessionSummary) => void
  onSessionMissing?: (workspaceId: string, sessionId: string) => void
}

function describeSendError(
  error: unknown,
  fallbackMessage: string,
): { message: string; status?: number; code?: string } {
  if (error instanceof ApiError) {
    if (error.status === 409 && error.code === 'stale_history_generation') {
      return {
        status: error.status,
        code: error.code,
        message: `${error.message} 已保留你的输入并刷新会话，未自动重发，请核对后再发送。`,
      }
    }
    if (error.status === 409 && error.code === 'request_id_conflict') {
      return {
        status: error.status,
        code: error.code,
        message: `${error.message} 已刷新会话且未自动重发，请核对后再发送。`,
      }
    }
    if (error.status === 409 && error.code === 'active_task_exists') {
      return {
        status: error.status,
        code: error.code,
        message: `${error.message} 已保留你的输入，请等待当前任务结束。`,
      }
    }
    if (error.status === 409 && error.code === 'session_archived') {
      return {
        status: error.status,
        code: error.code,
        message: `${error.message} 当前会话为只读，已保留你的输入，请切换或新建会话。`,
      }
    }
    if (error.status === 503 && error.code === 'dispatch_failed') {
      return {
        status: error.status,
        code: error.code,
        message: `${error.message} 已保留你的输入并刷新会话，确认后可重新发送。`,
      }
    }
    return {
      status: error.status,
      code: error.code,
      message: error.message,
    }
  }
  return {
    message:
      error instanceof Error && error.message ? error.message : fallbackMessage,
  }
}

export class V2SessionController {
  state: V2SessionState = createEmptySessionState()
  activeWorkspaceId: string | null = null
  activeSessionId: string | null = null
  loading = false
  loadingOlder = false
  sending = false
  errorMessage = ''

  private epoch = 0
  private paginationEpoch = 0
  private snapshotController: AbortController | null = null
  private streamController: AbortController | null = null
  private olderController: AbortController | null = null
  private pendingSubmission: PendingDraftSubmission | null = null
  private consecutiveResyncs = 0
  private reconnectAttempts = 0
  private reconnectCancel: (() => void) | null = null
  private resyncInFlight: Promise<boolean> | null = null
  private readonly callbacks: V2SessionControllerCallbacks
  private readonly options: V2SessionControllerOptions

  constructor(
    callbacks: V2SessionControllerCallbacks = {},
    options: V2SessionControllerOptions = {},
  ) {
    this.callbacks = callbacks
    this.options = options
  }

  private emit() {
    this.callbacks.onChange?.(this.state)
  }

  private decisionController: AbortController | null = null
  private abortRequests() {
    this.cancelScheduledReconnect()
    this.decisionController?.abort()
    this.decisionController = null
    this.paginationEpoch += 1
    this.snapshotController?.abort()
    this.snapshotController = null
    this.streamController?.abort()
    this.streamController = null
    this.olderController?.abort()
    this.olderController = null
  }

  private cancelScheduledReconnect() {
    this.reconnectCancel?.()
    this.reconnectCancel = null
  }

  private reconnectDelay(attempt: number): number {
    if (this.options.reconnectDelayMs) {
      return Math.max(0, this.options.reconnectDelayMs(attempt))
    }
    return RECONNECT_BACKOFF_MS[
      Math.min(attempt - 1, RECONNECT_BACKOFF_MS.length - 1)
    ]!
  }

  private scheduleReconnect(
    myEpoch: number,
    workspaceId: string,
    sessionId: string,
    message: string,
  ) {
    if (myEpoch !== this.epoch || this.activeSessionId !== sessionId) return
    this.cancelScheduledReconnect()
    const attempt = ++this.reconnectAttempts
    const delayMs = this.reconnectDelay(attempt)
    this.state = {
      ...this.state,
      connectionState: 'disconnected',
      syncNotice: `${message} ${Math.ceil(delayMs / 1000)} 秒后自动重连。`,
    }
    this.emit()

    const reconnect = () => {
      this.reconnectCancel = null
      if (
        myEpoch !== this.epoch ||
        this.activeWorkspaceId !== workspaceId ||
        this.activeSessionId !== sessionId
      ) {
        return
      }
      this.state = {
        ...this.state,
        connectionState: 'connecting',
        syncNotice: '正在恢复实时会话连接。',
      }
      this.emit()
      this.startEventLoop(myEpoch, workspaceId, sessionId)
    }
    if (this.options.scheduleReconnect) {
      this.reconnectCancel = this.options.scheduleReconnect(reconnect, delayMs)
    } else {
      const timer = setTimeout(reconnect, delayMs)
      this.reconnectCancel = () => clearTimeout(timer)
    }
  }

  setModelStatus(configured: boolean, hint: string | null) {
    this.state = {
      ...this.state,
      modelConfigured: configured,
      modelConfigHint: hint,
    }
    this.emit()
  }

  updateSessionMeta(summary: SessionSummary) {
    if (this.state.session?.id !== summary.id) return
    this.state = {
      ...this.state,
      session: summary,
    }
    this.emit()
  }

  clearError() {
    this.errorMessage = ''
    this.emit()
  }

  closeSession() {
    this.epoch += 1
    this.abortRequests()
    this.activeWorkspaceId = null
    this.activeSessionId = null
    this.loading = false
    this.loadingOlder = false
    this.sending = false
    this.errorMessage = ''
    this.pendingSubmission = null
    this.consecutiveResyncs = 0
    this.reconnectAttempts = 0
    this.resyncInFlight = null
    this.state = createEmptySessionState({
      modelConfigured: this.state.modelConfigured,
      modelConfigHint: this.state.modelConfigHint,
    })
    this.emit()
  }

  dispose() {
    this.closeSession()
  }

  async openSession(workspaceId: string, sessionId: string): Promise<boolean> {
    this.epoch += 1
    const myEpoch = this.epoch
    this.abortRequests()
    this.activeWorkspaceId = workspaceId
    this.activeSessionId = sessionId
    this.loading = true
    this.loadingOlder = false
    this.sending = false
    this.errorMessage = ''
    this.pendingSubmission = null
    this.consecutiveResyncs = 0
    this.reconnectAttempts = 0
    this.resyncInFlight = null
    this.state = {
      ...createEmptySessionState({
        modelConfigured: this.state.modelConfigured,
        modelConfigHint: this.state.modelConfigHint,
      }),
      connectionState: 'connecting',
    }
    this.emit()

    const controller = new AbortController()
    this.snapshotController = controller

    try {
      const view = await readV2Session(
        workspaceId,
        sessionId,
        { limit: DEFAULT_V2_PAGE_LIMIT },
        controller.signal,
      )
      if (myEpoch !== this.epoch) return false
      this.state = {
        ...applySessionSnapshot(this.state, view, 'replace'),
        connectionState: 'connected',
      }
      this.loading = false
      this.callbacks.onSessionSummaryUpdated?.(view.session)
      this.emit()
      this.startEventLoop(myEpoch, workspaceId, sessionId)
      return true
    } catch (cause) {
      if (isAbortError(cause) || myEpoch !== this.epoch) return false
      this.loading = false
      if (
        cause instanceof ApiError &&
        cause.status === 404 &&
        cause.code === 'session_not_found'
      ) {
        this.errorMessage = '会话不存在或已删除，已返回默认视图。'
        this.state = { ...this.state, connectionState: 'error' }
        this.emit()
        this.callbacks.onSessionMissing?.(workspaceId, sessionId)
        return false
      }
      if (
        cause instanceof ApiError &&
        cause.code === 'legacy_v1_database_detected'
      ) {
        this.state = {
          ...this.state,
          modelConfigured: false,
          modelConfigHint: cause.message,
          connectionState: 'error',
        }
      } else {
        this.state = { ...this.state, connectionState: 'error' }
      }
      this.errorMessage =
        cause instanceof ApiError ? cause.message : '加载会话失败，请重试。'
      this.emit()
      return false
    } finally {
      if (this.snapshotController === controller) {
        this.snapshotController = null
      }
    }
  }

  async syncNow(): Promise<boolean> {
    if (!this.activeWorkspaceId || !this.activeSessionId) return false
    this.consecutiveResyncs = 0
    this.reconnectAttempts = 0
    this.errorMessage = ''
    return this.resyncSession('manual_sync', { reopenStream: true })
  }

  private async resyncSession(
    reason: string,
    options?: { reopenStream?: boolean },
  ): Promise<boolean> {
    if (this.resyncInFlight) return this.resyncInFlight
    const workspaceId = this.activeWorkspaceId
    const sessionId = this.activeSessionId
    if (!workspaceId || !sessionId) return false
    const myEpoch = this.epoch

    const resyncPromiseRef: { current: Promise<boolean> | null } = {
      current: null,
    }
    const run = async (): Promise<boolean> => {
      this.cancelScheduledReconnect()
      this.paginationEpoch += 1
      this.olderController?.abort()
      this.olderController = null
      this.loadingOlder = false
      this.streamController?.abort()
      this.streamController = null
      this.snapshotController?.abort()
      const controller = new AbortController()
      this.snapshotController = controller

      const previousGeneration = this.state.historyGeneration
      this.state = {
        ...this.state,
        connectionState: 'syncing',
        syncNotice: formatSyncReason(reason),
      }
      this.emit()

      try {
        const view = await readV2Session(
          workspaceId,
          sessionId,
          { limit: DEFAULT_V2_PAGE_LIMIT },
          controller.signal,
        )
        if (myEpoch !== this.epoch) return false

        const generationChanged = view.history_generation !== previousGeneration
        this.pendingSubmission = invalidatePendingOnGenerationChange(
          this.pendingSubmission,
          view.history_generation,
        )

        const nextState = applySessionSnapshot(this.state, view, 'resync')
        this.state = {
          ...nextState,
          connectionState: 'connected',
          syncNotice: generationChanged
            ? '会话历史代次已更新，已保留你的输入并停止自动重发。'
            : null,
        }
        this.callbacks.onSessionSummaryUpdated?.(view.session)
        this.emit()

        if (options?.reopenStream !== false) {
          this.startEventLoop(myEpoch, workspaceId, sessionId)
        }
        return true
      } catch (cause) {
        if (isAbortError(cause) || myEpoch !== this.epoch) return false
        if (
          cause instanceof ApiError &&
          cause.status === 404 &&
          cause.code === 'session_not_found'
        ) {
          this.errorMessage = '会话不存在或已删除，已返回默认视图。'
          this.state = { ...this.state, connectionState: 'error' }
          this.emit()
          this.callbacks.onSessionMissing?.(workspaceId, sessionId)
          return false
        }
        this.state = {
          ...this.state,
          connectionState: 'disconnected',
          syncNotice: '同步会话状态失败，请稍后点击「重新同步」。',
        }
        this.errorMessage =
          cause instanceof ApiError ? cause.message : '同步会话失败，请重试。'
        this.emit()
        return false
      } finally {
        if (this.snapshotController === controller) {
          this.snapshotController = null
        }
        if (this.resyncInFlight === resyncPromiseRef.current) {
          this.resyncInFlight = null
        }
      }
    }

    const resyncPromise = run()
    resyncPromiseRef.current = resyncPromise
    this.resyncInFlight = resyncPromise
    return resyncPromise
  }

  private startEventLoop(
    myEpoch: number,
    workspaceId: string,
    sessionId: string,
  ) {
    this.cancelScheduledReconnect()
    this.streamController?.abort()
    const controller = new AbortController()
    this.streamController = controller
    const startCursor = this.state.eventCursor

    void (async () => {
      try {
        for await (const event of streamV2SessionEvents(
          workspaceId,
          sessionId,
          startCursor,
          {
            signal: controller.signal,
            onAbort: 'return',
            onConnected: () => {
              if (
                myEpoch !== this.epoch ||
                controller.signal.aborted ||
                this.streamController !== controller
              ) {
                return
              }
              if (
                this.state.connectionState !== 'connected' ||
                this.state.syncNotice !== null
              ) {
                this.state = {
                  ...this.state,
                  connectionState: 'connected',
                  syncNotice: null,
                }
                this.errorMessage = ''
                this.emit()
              }
            },
          },
        )) {
          if (myEpoch !== this.epoch || controller.signal.aborted) return

          const result = applySessionEvent(this.state, event)
          this.state =
            result.action === 'none'
              ? {
                  ...result.state,
                  connectionState: 'connected',
                  syncNotice: null,
                }
              : result.state
          if (result.action === 'none') this.errorMessage = ''
          if (result.action === 'resync') {
            this.consecutiveResyncs += 1
            if (this.consecutiveResyncs > MAX_CONSECUTIVE_RESYNCS) {
              this.state = {
                ...this.state,
                connectionState: 'error',
                syncNotice:
                  '连续收到同步提示，已暂停自动重连；请点击「重新同步」。',
              }
              this.emit()
              return
            }
            this.emit()
            void this.resyncSession(result.reason ?? 'sync_required', {
              reopenStream: true,
            })
            return
          }

          this.reconnectAttempts = 0
          this.consecutiveResyncs = 0
          if (this.state.session) {
            this.callbacks.onSessionSummaryUpdated?.(this.state.session)
          }
          this.emit()
        }

        if (myEpoch !== this.epoch || controller.signal.aborted) return
        this.scheduleReconnect(
          myEpoch,
          workspaceId,
          sessionId,
          '实时连接已断开。',
        )
      } catch (cause) {
        if (
          isAbortError(cause) ||
          myEpoch !== this.epoch ||
          controller.signal.aborted
        ) {
          return
        }
        if (cause instanceof ApiError) {
          this.errorMessage = cause.message
        }
        if (
          cause instanceof ApiError &&
          cause.status === 404 &&
          cause.code === 'session_not_found'
        ) {
          void this.resyncSession('session_not_found', { reopenStream: false })
          return
        }
        this.scheduleReconnect(
          myEpoch,
          workspaceId,
          sessionId,
          '实时连接异常中断。',
        )
      } finally {
        if (this.streamController === controller) {
          this.streamController = null
        }
      }
    })()
  }

  async loadOlderMessages(): Promise<boolean> {
    const workspaceId = this.activeWorkspaceId
    const sessionId = this.activeSessionId
    const beforeId = this.state.nextBeforeMessageId
    if (
      !workspaceId ||
      !sessionId ||
      !this.state.hasMore ||
      beforeId === null ||
      this.loadingOlder ||
      this.resyncInFlight
    ) {
      return false
    }

    const myEpoch = this.epoch
    const myPaginationEpoch = (this.paginationEpoch += 1)
    const myHistoryGeneration = this.state.historyGeneration
    this.olderController?.abort()
    const controller = new AbortController()
    this.olderController = controller
    this.loadingOlder = true
    this.emit()

    try {
      const view = await readV2Session(
        workspaceId,
        sessionId,
        { beforeMessageId: beforeId, limit: DEFAULT_V2_PAGE_LIMIT },
        controller.signal,
      )
      if (
        myEpoch !== this.epoch ||
        myPaginationEpoch !== this.paginationEpoch ||
        controller.signal.aborted
      ) {
        return false
      }
      if (
        view.session.id !== this.activeSessionId ||
        view.history_generation !== myHistoryGeneration ||
        view.history_generation !== this.state.historyGeneration ||
        view.session.history_generation !== this.state.historyGeneration
      ) {
        this.loadingOlder = false
        if (
          view.session.id === this.activeSessionId &&
          view.history_generation > this.state.historyGeneration
        ) {
          this.state = {
            ...this.state,
            syncNotice: formatSyncReason('history_generation_changed'),
            connectionState: 'syncing',
          }
          this.emit()
          void this.resyncSession('history_generation_changed', {
            reopenStream: true,
          })
          return false
        }
        this.emit()
        return false
      }
      this.state = applySessionSnapshot(this.state, view, 'prepend')
      this.loadingOlder = false
      this.emit()
      return true
    } catch (cause) {
      if (
        isAbortError(cause) ||
        myEpoch !== this.epoch ||
        myPaginationEpoch !== this.paginationEpoch ||
        controller.signal.aborted
      ) {
        return false
      }
      this.loadingOlder = false
      this.errorMessage =
        cause instanceof ApiError ? cause.message : '加载历史消息失败，请重试。'
      this.emit()
      return false
    } finally {
      if (this.olderController === controller) {
        this.olderController = null
      }
    }
  }

  async decideApproval(
    id: string,
    decision: 'approve' | 'reject',
    options?: ApprovalDecisionOptions,
  ) {
    const {
      pendingApproval: card,
      activeTask,
      historyGeneration,
      connectionState,
      decidingId,
    } = this.state
    if (
      !card ||
      card.id !== id ||
      card.status !== 'pending' ||
      card.task_id !== activeTask?.id ||
      activeTask.status !== 'waiting_approval' ||
      card.session_id !== this.activeSessionId ||
      card.workspace_id !== this.activeWorkspaceId ||
      !card.trigger_message_id ||
      connectionState !== 'connected' ||
      decidingId === id
    )
      return

    const payload: {
      task_id: string
      batch_message_id: number
      history_generation: number
      client_request_id: string
      decision: 'approve' | 'reject'
      selected_snapshot_ids?: string[]
      confirmed_fields?: Record<string, string | number>
    } = {
      task_id: card.task_id,
      batch_message_id: card.trigger_message_id,
      history_generation: historyGeneration,
      client_request_id: createClientRequestId(),
      decision,
    }

    if (decision === 'approve') {
      if (
        card.tool_name === 'save_external_candidate' &&
        options?.selected_snapshot_ids !== undefined
      ) {
        if (
          !Array.isArray(options.selected_snapshot_ids) ||
          options.selected_snapshot_ids.length === 0
        ) {
          this.errorMessage = '请至少勾选 1 套房源后再批准。'
          this.emit()
          return
        }
        payload.selected_snapshot_ids = [...options.selected_snapshot_ids]
      } else if (
        card.tool_name === 'import_listing' &&
        options?.confirmed_fields !== undefined &&
        Object.keys(options.confirmed_fields).length > 0
      ) {
        payload.confirmed_fields = { ...options.confirmed_fields }
      }
    }

    const controller = new AbortController()
    this.decisionController?.abort()
    this.decisionController = controller
    this.state = { ...this.state, decidingId: id }
    this.errorMessage = ''
    this.emit()
    const stillCurrent = () =>
      !controller.signal.aborted &&
      this.state.historyGeneration === historyGeneration &&
      this.state.pendingApproval?.id === id
    try {
      const receipt = await decideV2Approval(
        card.workspace_id,
        card.session_id,
        id,
        payload,
        controller.signal,
      )
      if (!stillCurrent()) return
      if (
        receipt.id !== id ||
        receipt.task_id !== card.task_id ||
        receipt.session_id !== card.session_id ||
        receipt.workspace_id !== card.workspace_id ||
        receipt.status === 'pending'
      )
        throw new Error()
      this.state = applyApproval(this.state, receipt)
    } catch (error) {
      if (!stillCurrent()) return
      if (error instanceof ApiError && error.status === 422) {
        this.errorMessage =
          error.message || '审批参数校验失败，请核对所选内容后重试。'
        this.emit()
        return
      }
      this.errorMessage =
        error instanceof ApiError && error.status === 409
          ? '审批状态已变化，请核对同步后的记录。'
          : '未能确认审批结果，请核对同步后的记录。'
      await this.resyncSession('approval_refresh', { reopenStream: true })
    } finally {
      if (this.decisionController === controller) {
        this.decisionController = null
        this.state = { ...this.state, decidingId: null }
        this.emit()
      }
    }
  }

  async initiatePlatformSave(params: {
    sessionId: string
    historyGeneration: number
    result: SearchResultView
    snapshotIds: readonly string[]
  }): Promise<SendMessageOutcome> {
    const selection = selectPlatformSaveSnapshots(
      params.result,
      params.snapshotIds,
      {
        activeSessionId: this.activeSessionId,
        cardSessionId: params.sessionId,
        activeHistoryGeneration: this.state.historyGeneration,
        cardHistoryGeneration: params.historyGeneration,
      },
    )
    if (!selection.ok) {
      this.errorMessage = selection.error
      this.emit()
      return { ok: false, clearInput: false, error: selection.error }
    }
    const outcome = await this.sendMessage(selection.prompt, [])
    if (!outcome.ok && outcome.error && !this.errorMessage) {
      this.errorMessage = outcome.error
      this.emit()
    }
    return outcome
  }

  async sendMessage(
    rawText: string,
    attachments: readonly MessageAttachmentInput[],
  ): Promise<SendMessageOutcome> {
    const workspaceId = this.activeWorkspaceId
    const sessionId = this.activeSessionId
    const session = this.state.session
    if (!workspaceId || !sessionId || !session) {
      return { ok: false, clearInput: false, error: '请先选择或创建会话。' }
    }
    if (session.archived) {
      return {
        ok: false,
        clearInput: false,
        error: '当前会话已归档，请切换或新建会话。',
      }
    }
    if (!this.state.modelConfigured) {
      const hint =
        this.state.modelConfigHint || '未配置对话模型，请先在后端完成配置。'
      return {
        ok: false,
        clearInput: false,
        error: hint,
        code: 'model_not_configured',
      }
    }
    if (this.sending) {
      return { ok: false, clearInput: false, error: '消息正在提交中，请稍候。' }
    }
    if (
      this.state.activeTask &&
      ACTIVE_TASK_STATUSES.has(this.state.activeTask.status)
    ) {
      return {
        ok: false,
        clearInput: false,
        error: '当前会话仍有进行中的任务，请等待完成后再发送。',
        code: 'active_task_exists',
      }
    }
    const text = rawText.trim()
    if (!text && attachments.length === 0) {
      return { ok: false, clearInput: false, error: '请输入消息或添加图片。' }
    }

    const myEpoch = this.epoch
    const pending = prepareDraftSubmission(this.pendingSubmission, {
      sessionId,
      historyGeneration: this.state.historyGeneration,
      text,
      attachments,
    })
    this.pendingSubmission = pending
    this.sending = true
    this.errorMessage = ''
    this.emit()

    try {
      const result = await sendV2Message(workspaceId, sessionId, {
        client_request_id: pending.clientRequestId,
        history_generation: pending.historyGeneration,
        text: pending.text,
        attachments: pending.attachments,
      })
      if (myEpoch !== this.epoch) {
        return { ok: false, clearInput: false }
      }
      this.pendingSubmission = null
      this.sending = false
      const applied = applySendMessageResponse(this.state, result.data)
      this.state = applied.state
      if (this.state.session) {
        this.callbacks.onSessionSummaryUpdated?.(this.state.session)
      }
      this.emit()
      if (applied.action === 'resync') {
        await this.resyncSession(
          applied.reason ?? 'history_generation_changed',
          {
            reopenStream: true,
          },
        )
      }
      return {
        ok: true,
        clearInput: true,
        deduplicated: result.data.deduplicated,
      }
    } catch (cause) {
      if (myEpoch !== this.epoch) {
        return { ok: false, clearInput: false }
      }
      this.sending = false
      const detail = describeSendError(cause, '发送失败，请重试。')
      const action = resolveSendErrorAction(detail.status, detail.code)
      this.pendingSubmission = action.keepRequestId ? pending : null
      this.errorMessage = detail.message
      if (action.markUnconfigured) {
        this.state = {
          ...this.state,
          modelConfigured: false,
          modelConfigHint: detail.message,
        }
      }
      if (action.markArchived && this.state.session) {
        this.state = {
          ...this.state,
          session: { ...this.state.session, archived: true },
        }
      }
      this.emit()
      if (action.refetch) {
        await this.resyncSession(detail.code ?? 'conflict_refresh', {
          reopenStream: true,
        })
      }
      return {
        ok: false,
        clearInput: false,
        error: detail.message,
        code: detail.code,
      }
    }
  }
}

export function createV2SessionController(
  callbacks: V2SessionControllerCallbacks = {},
  options: V2SessionControllerOptions = {},
): V2SessionController {
  return new V2SessionController(callbacks, options)
}
