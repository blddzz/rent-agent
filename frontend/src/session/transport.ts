import {
  MAX_EXCLUDED_LISTINGS,
  answerWorkspaceTask,
  cancelWorkspaceTurn,
  continueWorkspaceTask,
  readSession,
  readWorkspaceSession,
  reviseWorkspaceTask,
  rewindSession,
  rewindWorkspaceSession,
  steerWorkspaceTask,
  stopWorkspaceTask,
  streamTurn,
  streamWorkspaceTurn,
  type ActiveTurn,
  type AgentSession,
  type CancelTurnResult,
  type Credentials,
  type RewindTarget,
  type RewindResponse,
  type RewindPreview,
  previewRewindSession,
  previewRewindWorkspaceSession,
  type StreamTurnOptions,
  type TaskInputPayload,
  type TaskInputReceipt,
  type Turn,
} from '../agent'
import { ApiError } from '../http'

const SESSION_ID_PATTERN = /^[a-f0-9]{32}$/
const SESSION_TOKEN_PATTERN = /^[A-Za-z0-9_-]{43}$/
const CREDENTIALS_FORMAT_ERROR = '会话凭据格式有误，请检查 JSON 内容。'

export interface SessionTransport {
  readonly mode: 'workspace' | 'legacy'
  readonly sessionId: string
  readonly workspaceId: string | null
  readonly canRename: boolean
  readonly supportsServerCancel: boolean
  readSession(before?: number): Promise<AgentSession>
  streamTurn(
    request: ActiveTurn,
    options?: StreamTurnOptions,
  ): Promise<Turn | null>
  previewRewind(target: RewindTarget): Promise<RewindPreview>
  rewind(
    target: RewindTarget,
    version: string,
    undoActionIds?: string[],
    undoListingIds?: string[],
  ): Promise<RewindResponse>
  cancelTurn?(requestId: string): Promise<CancelTurnResult>
  continueTask?(taskId: string, afterTurnId: number): Promise<AgentSession>
  stopTask?(taskId: string): Promise<AgentSession>
  steerTask?(
    taskId: string,
    payload: TaskInputPayload,
  ): Promise<TaskInputReceipt>
  answerTask?(
    taskId: string,
    payload: TaskInputPayload,
  ): Promise<TaskInputReceipt>
  reviseTask?(
    taskId: string,
    pendingActionId: string,
    text: string,
  ): Promise<AgentSession>
}

export function createWorkspaceSessionTransport(
  workspaceId: string,
  sessionId: string,
): SessionTransport {
  return {
    mode: 'workspace',
    sessionId,
    workspaceId,
    canRename: true,
    supportsServerCancel: true,
    readSession(before?: number) {
      return readWorkspaceSession(workspaceId, sessionId, before)
    },
    streamTurn(request: ActiveTurn, options?: StreamTurnOptions) {
      return streamWorkspaceTurn(workspaceId, sessionId, request, options)
    },
    previewRewind(target) {
      return previewRewindWorkspaceSession(workspaceId, sessionId, target)
    },
    rewind(target, version, undoActionIds, undoListingIds) {
      return rewindWorkspaceSession(
        workspaceId,
        sessionId,
        target,
        version,
        undoActionIds,
        undoListingIds,
      )
    },
    cancelTurn(requestId: string) {
      return cancelWorkspaceTurn(workspaceId, sessionId, requestId)
    },
    continueTask(taskId: string, afterTurnId: number) {
      return continueWorkspaceTask(workspaceId, sessionId, taskId, afterTurnId)
    },
    stopTask(taskId: string) {
      return stopWorkspaceTask(workspaceId, sessionId, taskId)
    },
    steerTask(taskId: string, payload: TaskInputPayload) {
      return steerWorkspaceTask(workspaceId, sessionId, taskId, payload)
    },
    answerTask(taskId: string, payload: TaskInputPayload) {
      return answerWorkspaceTask(workspaceId, sessionId, taskId, payload)
    },
    reviseTask(taskId: string, pendingActionId: string, text: string) {
      return reviseWorkspaceTask(
        workspaceId,
        sessionId,
        taskId,
        pendingActionId,
        text,
      )
    },
  }
}

export function createLegacySessionTransport(
  credentials: Credentials,
): SessionTransport {
  const snapshot: Credentials = {
    id: credentials.id,
    token: credentials.token,
  }
  return {
    mode: 'legacy',
    sessionId: snapshot.id,
    workspaceId: null,
    canRename: false,
    supportsServerCancel: false,
    readSession(before?: number) {
      return readSession(snapshot, before)
    },
    streamTurn(request: ActiveTurn, options?: StreamTurnOptions) {
      return streamTurn(snapshot, request, options)
    },
    previewRewind(target) {
      return previewRewindSession(snapshot, target)
    },
    rewind(target, version, undoActionIds, undoListingIds) {
      return rewindSession(
        snapshot,
        target,
        version,
        undoActionIds,
        undoListingIds,
      )
    },
  }
}

export function parseCredentials(raw: string): Credentials {
  let item: Partial<Credentials> | null = null
  try {
    item = JSON.parse(raw) as Partial<Credentials> | null
  } catch {
    throw new ApiError(CREDENTIALS_FORMAT_ERROR)
  }
  if (
    !item ||
    typeof item !== 'object' ||
    Array.isArray(item) ||
    typeof item.id !== 'string' ||
    !SESSION_ID_PATTERN.test(item.id) ||
    typeof item.token !== 'string' ||
    !SESSION_TOKEN_PATTERN.test(item.token)
  ) {
    throw new ApiError(CREDENTIALS_FORMAT_ERROR)
  }
  return { id: item.id, token: item.token }
}

export interface KeyValueStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

export interface SessionStoragePort {
  readSavedThreadId(workspaceId: string): string | null
  saveThreadId(workspaceId: string, sessionId: string | null): void
  readSavedTurn(sessionId: string): ActiveTurn | null
  persistActiveTurn(sessionId: string, request: ActiveTurn): void
  clearSavedTurn(sessionId: string, requestId?: string): void
}

function sessionStorageKey(workspaceId: string): string {
  return `rent-agent-ws-session-${workspaceId}`
}

function turnStorageKey(sessionId: string): string {
  return `rent-agent-active-turn-${sessionId}`
}

function resolveDefaultStorage(): KeyValueStorage | null {
  try {
    const candidate = (globalThis as { localStorage?: unknown }).localStorage
    if (
      candidate &&
      typeof candidate === 'object' &&
      typeof (candidate as KeyValueStorage).getItem === 'function' &&
      typeof (candidate as KeyValueStorage).setItem === 'function' &&
      typeof (candidate as KeyValueStorage).removeItem === 'function'
    ) {
      return candidate as KeyValueStorage
    }
  } catch {
    // Ignore restricted storage access.
  }
  return null
}

export function createBrowserSessionStorage(
  storage?: KeyValueStorage | null,
): SessionStoragePort {
  const getStorage = (): KeyValueStorage | null =>
    storage === undefined ? resolveDefaultStorage() : storage

  const readSavedTurn = (sessionId: string): ActiveTurn | null => {
    try {
      const raw = getStorage()?.getItem(turnStorageKey(sessionId))
      if (!raw) return null
      const item = JSON.parse(raw) as Partial<ActiveTurn> | null
      if (
        item &&
        typeof item === 'object' &&
        !Array.isArray(item) &&
        typeof item.request_id === 'string' &&
        SESSION_ID_PATTERN.test(item.request_id) &&
        typeof item.text === 'string'
      ) {
        return {
          request_id: item.request_id,
          ...(Array.isArray(item.exclude_listing_ids) &&
          item.exclude_listing_ids.length &&
          item.exclude_listing_ids.length <= MAX_EXCLUDED_LISTINGS &&
          item.exclude_listing_ids.every((id) => typeof id === 'string')
            ? { exclude_listing_ids: item.exclude_listing_ids }
            : {}),
          text: item.text,
          tool: typeof item.tool === 'string' ? item.tool : null,
        }
      }
    } catch {
      // Server active request can still be resumed.
    }
    return null
  }

  return {
    readSavedThreadId(workspaceId: string): string | null {
      try {
        return getStorage()?.getItem(sessionStorageKey(workspaceId)) || null
      } catch {
        return null
      }
    },

    saveThreadId(workspaceId: string, sessionId: string | null): void {
      try {
        const target = getStorage()
        if (!target) return
        if (sessionId) {
          target.setItem(sessionStorageKey(workspaceId), sessionId)
        } else {
          target.removeItem(sessionStorageKey(workspaceId))
        }
      } catch {
        // Ignore storage errors.
      }
    },

    readSavedTurn,

    persistActiveTurn(sessionId: string, request: ActiveTurn): void {
      try {
        getStorage()?.setItem(
          turnStorageKey(sessionId),
          JSON.stringify({
            request_id: request.request_id,
            ...(request.exclude_listing_ids?.length
              ? { exclude_listing_ids: request.exclude_listing_ids }
              : {}),
            text: request.text,
            tool: request.tool,
          }),
        )
      } catch {
        // Ignore storage errors.
      }
    },

    clearSavedTurn(sessionId: string, requestId?: string): void {
      if (
        requestId !== undefined &&
        readSavedTurn(sessionId)?.request_id !== requestId
      ) {
        return
      }
      try {
        getStorage()?.removeItem(turnStorageKey(sessionId))
      } catch {
        // Ignore storage errors.
      }
    },
  }
}
