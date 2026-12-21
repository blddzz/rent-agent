import { requestJson } from '../http'
import { createTaskCommandId } from './taskCommands'
import { formatFieldLabel } from './toolDisplay'
import type {
  MessageView,
  RewindCommand,
  RewindEffect,
  RewindPreview,
  RewindReceipt,
} from './types'

export interface RewindScope {
  workspaceId: string
  sessionId: string
}

export function sameRewindScope(a: RewindScope, b: RewindScope): boolean {
  return a.workspaceId === b.workspaceId && a.sessionId === b.sessionId
}

export function isRewindableMessage(message: MessageView): boolean {
  return (
    message.role === 'user' &&
    (message.kind === 'prompt' ||
      message.kind === 'steer' ||
      message.kind === 'revise')
  )
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function display(value: unknown): string {
  if (value === null || value === undefined || value === '') return '未设置'
  return typeof value === 'string' || typeof value === 'number'
    ? String(value)
    : '未知'
}

export function describeRewindEffect(effect: RewindEffect): string[] {
  const { detail } = effect
  if (effect.target === 'workspace') {
    const before = record(detail.before)
    const after = record(detail.after)
    if (!before || !after) return []
    return Object.keys(after)
      .filter((key) => before[key] !== after[key])
      .map(
        (key) =>
          `${key === 'preferences_text' ? '偏好' : formatFieldLabel(key)}：${display(before[key])} → ${display(after[key])}`,
      )
  }
  if (effect.target === 'viewings') {
    const slot = record(detail.slot)
    return [
      ...(typeof detail.listing_title === 'string'
        ? [detail.listing_title]
        : []),
      ...(typeof slot?.starts_at === 'string'
        ? [slot.starts_at.replace('T', ' ')]
        : []),
    ]
  }
  if (effect.target === 'memories') {
    const after = record(detail.after)
    return typeof after?.content === 'string' ? [after.content] : []
  }
  return []
}

export function createRewindAttempt(
  preview: RewindPreview,
  makeId: () => string = createTaskCommandId,
): RewindCommand {
  return {
    message_id: preview.message_id,
    history_generation: preview.history_generation,
    preview_token: preview.preview_token,
    client_request_id: makeId(),
  }
}

function url(scope: RewindScope): string {
  return `/api/workspaces/${encodeURIComponent(scope.workspaceId)}/sessions/${encodeURIComponent(scope.sessionId)}/rewind`
}

export function previewRewind(
  scope: RewindScope,
  messageId: number,
  generation: number,
  signal?: AbortSignal,
): Promise<RewindPreview> {
  return requestJson<RewindPreview>(url(scope) + '/preview', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message_id: messageId,
      history_generation: generation,
    }),
    signal,
  })
}

export function confirmRewind(
  scope: RewindScope,
  command: RewindCommand,
): Promise<RewindReceipt> {
  return requestJson<RewindReceipt>(url(scope), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(command),
  })
}
