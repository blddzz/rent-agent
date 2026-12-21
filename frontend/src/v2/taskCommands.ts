import { ApiError, requestJson } from '../http'
import type { SteeringReceipt, TaskCommandReceipt } from './types'

function commandUrl(workspaceId: string, sessionId: string, command: string) {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/sessions/${encodeURIComponent(sessionId)}/${command}`
}

export function createTaskCommandId(): string {
  if (
    typeof crypto !== 'undefined' &&
    typeof crypto.randomUUID === 'function'
  ) {
    return `cmd_${crypto.randomUUID().replace(/-/g, '')}`
  }
  return `cmd_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`
}

export interface TaskCommandScope {
  workspaceId: string
  sessionId: string | null
  taskId: string | null
  historyGeneration: number
  composerEpoch: number
  draftRevision: number
}

export type TaskCommand =
  | { kind: 'steer'; text: string }
  | { kind: 'revise'; approvalId: string; text: string }
  | { kind: 'stop' }

type TextTaskCommand = Exclude<TaskCommand, { kind: 'stop' }>

interface TaskCommandHandlers<T> {
  onSuccess: (result: T, sameDraft: boolean) => void
  onError: (cause: unknown) => void
  sync: () => Promise<unknown>
  onSynced?: () => void
  onSyncError?: (cause: unknown) => void
}

// A command owns its UI updates only while its view and operation are current.
// Keep the request ID until the server gives a definite answer or the intent changes.
export function createTaskCommandRunner(
  getScope: () => TaskCommandScope,
  setBusy: (busy: boolean) => void,
  makeId: () => string = createTaskCommandId,
) {
  let active: object | null = null
  let retry: {
    key: string
    id: string
    command: TaskCommand
    scope: TaskCommandScope
    taskId: string
    uncertain: boolean
  } | null = null

  function reset() {
    const wasBusy = active !== null
    active = null
    retry = null
    if (wasBusy) setBusy(false)
  }

  function forgetDraftRetry() {
    if (retry && retry.command.kind !== 'stop') retry = null
  }

  function pendingTextCommand(
    text: string,
    approvalId: string | null,
  ): {
    command: TextTaskCommand
    taskId: string
  } | null {
    if (
      !retry?.uncertain ||
      retry.command.kind === 'stop' ||
      retry.command.text !== text
    )
      return null
    const now = getScope()
    if (
      now.workspaceId !== retry.scope.workspaceId ||
      now.sessionId !== retry.scope.sessionId ||
      now.historyGeneration !== retry.scope.historyGeneration ||
      now.composerEpoch !== retry.scope.composerEpoch ||
      (now.taskId !== null && now.taskId !== retry.taskId) ||
      (retry.command.kind === 'revise' &&
        approvalId !== null &&
        approvalId !== retry.command.approvalId)
    )
      return null
    return { command: retry.command, taskId: retry.taskId }
  }

  async function run<T>(
    command: TaskCommand,
    send: (requestId: string) => Promise<T>,
    handlers: TaskCommandHandlers<T>,
    retryTaskId?: string,
  ): Promise<void> {
    const scope = { ...getScope() }
    const taskId = scope.taskId ?? retryTaskId
    if (
      active ||
      !scope.workspaceId ||
      !scope.sessionId ||
      !taskId ||
      (retryTaskId !== undefined &&
        (retryTaskId !== taskId || retry?.taskId !== taskId))
    )
      return
    const key = JSON.stringify([
      scope.workspaceId,
      scope.sessionId,
      taskId,
      scope.historyGeneration,
      scope.composerEpoch,
      command.kind,
      command.kind === 'revise' ? command.approvalId : null,
      command.kind === 'stop' ? null : command.text,
    ])
    if (!retry || retry.key !== key) {
      retry = { key, id: makeId(), command, scope, taskId, uncertain: false }
    }
    const attempt = retry
    const owner = {}
    active = owner
    setBusy(true)
    const current = () => {
      const now = getScope()
      return (
        active === owner &&
        now.workspaceId === scope.workspaceId &&
        now.sessionId === scope.sessionId &&
        now.historyGeneration === scope.historyGeneration &&
        now.composerEpoch === scope.composerEpoch &&
        (now.taskId === null || now.taskId === taskId)
      )
    }
    try {
      let result: T
      try {
        result = await send(attempt.id)
      } catch (cause) {
        // A lost response or server failure may have followed a commit.
        const definite =
          cause instanceof ApiError &&
          cause.status !== undefined &&
          cause.status >= 400 &&
          cause.status < 500 &&
          cause.status !== 408
        if (retry === attempt) {
          if (definite) retry = null
          else attempt.uncertain = true
        }
        if (!current()) return
        handlers.onError(cause)
        try {
          await handlers.sync()
          if (current()) handlers.onSynced?.()
        } catch (syncError) {
          if (current()) handlers.onSyncError?.(syncError)
        }
        return
      }
      if (retry === attempt) retry = null
      if (!current()) return
      handlers.onSuccess(
        result,
        getScope().draftRevision === scope.draftRevision,
      )
      if (!current()) return
      try {
        await handlers.sync()
        if (current()) handlers.onSynced?.()
      } catch (syncError) {
        if (current()) handlers.onSyncError?.(syncError)
      }
    } finally {
      if (active === owner) {
        active = null
        setBusy(false)
      }
    }
  }

  return { run, reset, forgetDraftRetry, pendingTextCommand }
}

export function submitSteering(
  workspaceId: string,
  sessionId: string,
  payload: {
    task_id: string
    history_generation: number
    client_request_id: string
    text: string
  },
  signal?: AbortSignal,
): Promise<SteeringReceipt> {
  return requestJson<SteeringReceipt>(
    commandUrl(workspaceId, sessionId, 'steering'),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  )
}

export function submitRevision(
  workspaceId: string,
  sessionId: string,
  payload: {
    task_id: string
    approval_id: string
    history_generation: number
    client_request_id: string
    text: string
  },
  signal?: AbortSignal,
): Promise<TaskCommandReceipt> {
  return requestJson<TaskCommandReceipt>(
    commandUrl(workspaceId, sessionId, 'revise'),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  )
}

export function submitStop(
  workspaceId: string,
  sessionId: string,
  payload: {
    task_id: string
    history_generation: number
    client_request_id: string
  },
  signal?: AbortSignal,
): Promise<TaskCommandReceipt> {
  return requestJson<TaskCommandReceipt>(
    commandUrl(workspaceId, sessionId, 'stop'),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  )
}
