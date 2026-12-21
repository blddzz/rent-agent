export class ApiError extends Error {
  readonly status?: number
  readonly setupCommand?: string
  readonly code?: string

  constructor(
    message: string,
    status?: number,
    setupCommand?: string,
    code?: string,
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.setupCommand = setupCommand
    this.code = code
  }
}

export function isAbortError(cause: unknown): boolean {
  return (
    (cause instanceof DOMException && cause.name === 'AbortError') ||
    (cause instanceof Error && cause.name === 'AbortError')
  )
}

function createAbortError(signal?: AbortSignal): Error | DOMException {
  if (signal && isAbortError(signal.reason)) {
    return signal.reason as Error | DOMException
  }
  return new DOMException('The operation was aborted.', 'AbortError')
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function nonEmptyString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

export type FallbackMessage = string | ((status: number) => string)

export async function parseApiError(
  response: Response,
  fallbackMessage?: FallbackMessage,
): Promise<ApiError> {
  const payload = (await response.json().catch(() => null)) as unknown
  let message: string | undefined
  let setupCommand: string | undefined
  let code: string | undefined

  if (isPlainObject(payload)) {
    const detail = payload.detail
    if (typeof detail === 'string') {
      message = nonEmptyString(detail)
    } else if (isPlainObject(detail)) {
      message = nonEmptyString(detail.message)
      setupCommand = nonEmptyString(detail.setup_command)
      code = nonEmptyString(detail.code)
    } else if (Array.isArray(detail)) {
      for (const item of detail) {
        if (isPlainObject(item)) {
          const itemMsg = nonEmptyString(item.msg)
          if (itemMsg) {
            message = itemMsg
            break
          }
        }
      }
    }

    if (!message) {
      message = nonEmptyString(payload.message)
    }
    if (!code) {
      code = nonEmptyString(payload.code)
    }
  }

  const fallback =
    typeof fallbackMessage === 'function'
      ? fallbackMessage(response.status)
      : fallbackMessage

  return new ApiError(
    message ?? fallback ?? `请求失败（HTTP ${response.status}）。`,
    response.status,
    setupCommand,
    code,
  )
}

export async function requireOk(
  response: Response,
  fallbackMessage?: FallbackMessage,
): Promise<void> {
  if (response.ok) return
  throw await parseApiError(response, fallbackMessage)
}

export interface RequestJsonOptions {
  fallbackMessage?: FallbackMessage
}

export async function requestJson<T>(
  path: string,
  init?: RequestInit,
  options?: RequestJsonOptions,
): Promise<T> {
  const response = await fetch(path, init)
  await requireOk(response, options?.fallbackMessage)
  return response.json() as Promise<T>
}

export interface SseFrame {
  event: string
  data: string
}

export interface ReadSseOptions {
  signal?: AbortSignal
  invalidContentTypeMessage?: string
  fallbackMessage?: FallbackMessage
  onAbort?: 'return' | 'throw'
  /** Called for every nonempty body chunk, including SSE comments. */
  onActivity?: () => void
}

export async function* readSseEvents(
  response: Response,
  options?: ReadSseOptions,
): AsyncGenerator<SseFrame, void, void> {
  await requireOk(response, options?.fallbackMessage)
  const contentType = response.headers.get('Content-Type') ?? ''
  if (
    !response.body ||
    !contentType.toLowerCase().startsWith('text/event-stream')
  ) {
    throw new ApiError(
      options?.invalidContentTypeMessage ?? '暂时无法接收流式事件。',
    )
  }

  const signal = options?.signal
  const onAbort = options?.onAbort ?? 'throw'
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let cancelPromise: Promise<void> | null = null
  const cancelReader = (reason?: unknown): Promise<void> => {
    if (!cancelPromise) {
      cancelPromise = reader.cancel(reason).catch(() => undefined)
    }
    return cancelPromise
  }
  const handleAbort = () => {
    void cancelReader(createAbortError(signal))
  }
  let buffer = ''
  let event = ''
  let data: string[] = []

  const flushFrame = (): SseFrame | null => {
    const frame =
      data.length > 0
        ? { event: event || 'message', data: data.join('\n') }
        : null
    event = ''
    data = []
    return frame
  }

  const parseLine = (rawLine: string): SseFrame | null => {
    const line = rawLine.replace(/\r$/, '')
    if (line.startsWith(':')) return null
    if (line.startsWith('event:')) {
      event = line.slice(6).trim()
      return null
    }
    if (line.startsWith('data:')) {
      const value = line.slice(5)
      data.push(value.startsWith(' ') ? value.slice(1) : value)
      return null
    }
    if (!line) {
      return flushFrame()
    }
    return null
  }

  const checkAborted = (): boolean => {
    if (!signal?.aborted) return false
    if (onAbort === 'return') return true
    throw createAbortError(signal)
  }

  try {
    if (signal) {
      if (checkAborted()) return
      signal.addEventListener('abort', handleAbort, { once: true })
    }

    while (true) {
      if (checkAborted()) return

      let chunk: Awaited<ReturnType<typeof reader.read>>
      try {
        chunk = await reader.read()
      } catch (cause) {
        if (isAbortError(cause) || signal?.aborted) {
          if (onAbort === 'return') return
          throw isAbortError(cause) ? cause : createAbortError(signal)
        }
        throw cause
      }

      if (checkAborted()) return
      if (chunk.done) break

      if (chunk.value.byteLength > 0) options?.onActivity?.()

      buffer += decoder.decode(chunk.value, { stream: true })
      let newline = buffer.indexOf('\n')
      while (newline !== -1) {
        const line = buffer.slice(0, newline)
        buffer = buffer.slice(newline + 1)
        const frame = parseLine(line)
        if (frame) {
          yield frame
          if (checkAborted()) return
        }
        newline = buffer.indexOf('\n')
      }
    }

    if (checkAborted()) return

    buffer += decoder.decode()
    if (buffer.length > 0) {
      const frame = parseLine(buffer)
      if (frame) yield frame
    }
    const trailingFrame = flushFrame()
    if (trailingFrame) yield trailingFrame
  } finally {
    signal?.removeEventListener('abort', handleAbort)
    await cancelReader(signal?.aborted ? createAbortError(signal) : undefined)
    reader.releaseLock()
  }
}
