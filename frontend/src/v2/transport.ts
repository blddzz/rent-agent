import { ApiError, readSseEvents, requestJson, requireOk } from '../http'
import type {
  ApprovalView,
  EventCursorView,
  SendMessagePayload,
  SendMessageResponse,
  SendMessageResult,
  SessionEvent,
  SessionEventType,
  SessionSummary,
  SessionView,
  V2Status,
} from './types'

const VALID_EVENT_TYPES: ReadonlySet<string> = new Set<SessionEventType>([
  'task.updated',
  'message.delta',
  'message.committed',
  'message.discarded',
  'sync_required',
  'approval.updated',
  'inbox.updated',
  'compaction.updated',
  'tool.progress',
])

function sessionsBase(workspaceId: string): string {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/sessions`
}

function sessionUrl(workspaceId: string, sessionId: string): string {
  return `${sessionsBase(workspaceId)}/${encodeURIComponent(sessionId)}`
}

export function fetchV2Status(signal?: AbortSignal): Promise<V2Status> {
  return requestJson<V2Status>('/api/v2/status', {
    cache: 'no-store',
    signal,
  })
}

export function listV2Sessions(
  workspaceId: string,
  signal?: AbortSignal,
): Promise<SessionSummary[]> {
  return requestJson<SessionSummary[]>(sessionsBase(workspaceId), {
    cache: 'no-store',
    signal,
  })
}

export function createV2Session(
  workspaceId: string,
  title = '',
  signal?: AbortSignal,
): Promise<SessionSummary> {
  return requestJson<SessionSummary>(sessionsBase(workspaceId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
    signal,
  })
}

export function decideV2Approval(
  workspaceId: string,
  sessionId: string,
  approvalId: string,
  payload: {
    task_id: string
    batch_message_id: number
    history_generation: number
    client_request_id: string
    decision: 'approve' | 'reject'
    selected_snapshot_ids?: string[]
    confirmed_fields?: Record<string, string | number>
  },
  signal: AbortSignal,
) {
  return requestJson<ApprovalView>(
    sessionUrl(workspaceId, sessionId) +
      '/approvals/' +
      encodeURIComponent(approvalId) +
      '/decision',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  )
}

export interface ReadV2SessionParams {
  beforeMessageId?: number | null
  limit?: number
}

export function readV2Session(
  workspaceId: string,
  sessionId: string,
  params?: ReadV2SessionParams,
  signal?: AbortSignal,
): Promise<SessionView> {
  const query = new URLSearchParams()
  if (
    params?.beforeMessageId !== undefined &&
    params.beforeMessageId !== null
  ) {
    query.set('before_message_id', String(params.beforeMessageId))
  }
  if (params?.limit !== undefined) {
    query.set('limit', String(params.limit))
  }
  const suffix = query.toString()
  const path = suffix
    ? `${sessionUrl(workspaceId, sessionId)}?${suffix}`
    : sessionUrl(workspaceId, sessionId)
  return requestJson<SessionView>(path, { cache: 'no-store', signal })
}

export function renameV2Session(
  workspaceId: string,
  sessionId: string,
  title: string,
  signal?: AbortSignal,
): Promise<SessionSummary> {
  return requestJson<SessionSummary>(sessionUrl(workspaceId, sessionId), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
    signal,
  })
}

export function archiveV2Session(
  workspaceId: string,
  sessionId: string,
  signal?: AbortSignal,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    sessionUrl(workspaceId, sessionId),
    { method: 'DELETE', signal },
  )
}

export async function sendV2Message(
  workspaceId: string,
  sessionId: string,
  payload: SendMessagePayload,
  signal?: AbortSignal,
): Promise<SendMessageResult> {
  const response = await fetch(
    `${sessionUrl(workspaceId, sessionId)}/messages`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    },
  )
  await requireOk(response)
  const data = (await response.json()) as SendMessageResponse
  return { status: response.status, data }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseSessionEvent(
  eventName: string,
  rawData: string,
): SessionEvent | null {
  let parsed: unknown
  try {
    parsed = JSON.parse(rawData)
  } catch {
    return null
  }
  if (!isPlainRecord(parsed)) return null
  const typeValue =
    typeof parsed.type === 'string' ? parsed.type : eventName.trim()
  if (!VALID_EVENT_TYPES.has(typeValue)) return null
  if (
    typeof parsed.buffer_instance_id !== 'string' ||
    typeof parsed.seq !== 'number' ||
    typeof parsed.session_id !== 'string' ||
    typeof parsed.history_generation !== 'number' ||
    !isPlainRecord(parsed.payload)
  ) {
    return null
  }
  return {
    event_id:
      typeof parsed.event_id === 'string'
        ? parsed.event_id
        : `${parsed.buffer_instance_id}:${parsed.seq}`,
    buffer_instance_id: parsed.buffer_instance_id,
    seq: parsed.seq,
    session_id: parsed.session_id,
    history_generation: parsed.history_generation,
    type: typeValue as SessionEventType,
    payload: parsed.payload,
  }
}

export interface StreamV2EventsOptions {
  signal?: AbortSignal
  onAbort?: 'return' | 'throw'
  onConnected?: () => void
}

// The server sends a comment every 3 seconds while idle. Allow three
// heartbeat intervals, and also bound the initial response wait.
const STREAM_IDLE_TIMEOUT_MS = 9_000

export async function* streamV2SessionEvents(
  workspaceId: string,
  sessionId: string,
  cursor: EventCursorView | null,
  options?: StreamV2EventsOptions,
): AsyncGenerator<SessionEvent, void, void> {
  const query = new URLSearchParams()
  if (cursor) {
    query.set('buffer_instance_id', cursor.buffer_instance_id)
    query.set('after_seq', String(cursor.seq))
  }
  const suffix = query.toString()
  const base = `${sessionUrl(workspaceId, sessionId)}/events`
  const path = suffix ? `${base}?${suffix}` : base

  const connection = new AbortController()
  const signal = options?.signal
  const cancel = () => connection.abort(signal?.reason)
  if (signal?.aborted) cancel()
  else signal?.addEventListener('abort', cancel, { once: true })

  let timedOut = false
  let timer: ReturnType<typeof setTimeout> | undefined
  const armTimeout = () => {
    clearTimeout(timer)
    timer = setTimeout(() => {
      timedOut = true
      connection.abort()
    }, STREAM_IDLE_TIMEOUT_MS)
  }
  armTimeout()
  try {
    const response = await fetch(path, {
      method: 'GET',
      headers: { Accept: 'text/event-stream' },
      cache: 'no-store',
      signal: connection.signal,
    })

    await requireOk(response)
    if (
      !response.body ||
      !(response.headers.get('Content-Type') ?? '')
        .toLowerCase()
        .startsWith('text/event-stream')
    ) {
      throw new ApiError('会话事件流格式无效，请重新同步。')
    }
    armTimeout()
    options?.onConnected?.()

    for await (const frame of readSseEvents(response, {
      signal: connection.signal,
      onAbort: options?.onAbort ?? 'return',
      onActivity: armTimeout,
      invalidContentTypeMessage: '会话事件流格式无效，请重新同步。',
    })) {
      const event = parseSessionEvent(frame.event, frame.data)
      if (event) yield event
    }
    if (timedOut && !signal?.aborted) {
      throw new ApiError('会话事件流长时间无数据，正在恢复连接。')
    }
  } catch (cause) {
    if (timedOut && !signal?.aborted) {
      throw new ApiError('会话事件流长时间无数据，正在恢复连接。')
    }
    throw cause
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', cancel)
    connection.abort()
  }
}
