import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  ApiError,
  isAbortError,
  parseApiError,
  readSseEvents,
  requestJson,
  requireOk,
  type SseFrame,
} from '../src/http'

describe('ApiError and isAbortError', () => {
  it('constructs ApiError with metadata fields and Error prototype', () => {
    const error = new ApiError(
      '需要重新授权',
      401,
      'uv run python -m scripts.auth',
      'auth_required',
    )

    assert.ok(error instanceof Error)
    assert.ok(error instanceof ApiError)
    assert.equal(error.name, 'ApiError')
    assert.equal(error.message, '需要重新授权')
    assert.equal(error.status, 401)
    assert.equal(error.setupCommand, 'uv run python -m scripts.auth')
    assert.equal(error.code, 'auth_required')
  })

  it('recognizes DOMException and Error AbortError values only', () => {
    const domAbort = new DOMException('aborted', 'AbortError')
    const errAbort = new Error('aborted')
    errAbort.name = 'AbortError'
    const otherError = new Error('network failed')

    assert.equal(isAbortError(domAbort), true)
    assert.equal(isAbortError(errAbort), true)
    assert.equal(isAbortError(otherError), false)
    assert.equal(isAbortError(new ApiError('failed', 500)), false)
    assert.equal(isAbortError({ name: 'AbortError' }), false)
    assert.equal(isAbortError(null), false)
  })
})

function jsonResponse(body: unknown, status: number): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

describe('parseApiError and requireOk', () => {
  it('resolves when response status is ok', async () => {
    await assert.doesNotReject(() => requireOk(jsonResponse({ ok: true }, 200)))
  })

  it('extracts trimmed string detail', async () => {
    const error = await parseApiError(
      jsonResponse({ detail: '  预算必须大于 0  ' }, 400),
    )

    assert.equal(error.message, '预算必须大于 0')
    assert.equal(error.status, 400)
    assert.equal(error.code, undefined)
    assert.equal(error.setupCommand, undefined)
  })

  it('extracts object detail message, code, and setup_command', async () => {
    const error = await parseApiError(
      jsonResponse(
        {
          detail: {
            message: '  需要完成平台连接授权  ',
            code: 'auth_required',
            setup_command: 'uv run python -m app.auth',
          },
        },
        401,
      ),
    )

    assert.equal(error.message, '需要完成平台连接授权')
    assert.equal(error.status, 401)
    assert.equal(error.code, 'auth_required')
    assert.equal(error.setupCommand, 'uv run python -m app.auth')
  })

  it('preserves object detail code and setup_command even when detail.message is missing', async () => {
    const error = await parseApiError(
      jsonResponse(
        {
          detail: {
            message: '   ',
            code: 'source_unavailable',
            setup_command: 'uv run setup',
          },
        },
        503,
      ),
      '平台房源暂不可用',
    )

    assert.equal(error.message, '平台房源暂不可用')
    assert.equal(error.status, 503)
    assert.equal(error.code, 'source_unavailable')
    assert.equal(error.setupCommand, 'uv run setup')
  })

  it('extracts first non-empty msg from FastAPI 422 array detail', async () => {
    const response = jsonResponse(
      {
        detail: [
          { loc: ['body', 'city'], msg: '   ' },
          {
            loc: ['body', 'budget'],
            msg: '  Input should be greater than 0  ',
          },
          { loc: ['body', 'lease'], msg: 'Second error' },
        ],
      },
      422,
    )

    await assert.rejects(
      () => requireOk(response),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 422)
        assert.equal(cause.message, 'Input should be greater than 0')
        return true
      },
    )
  })

  it('falls back to top-level payload.message and payload.code when detail is absent or empty', async () => {
    const error = await parseApiError(
      jsonResponse(
        {
          detail: '',
          code: 'action_already_approved',
          message: '  会话已过期  ',
        },
        410,
      ),
    )

    assert.equal(error.message, '会话已过期')
    assert.equal(error.code, 'action_already_approved')
    assert.equal(error.status, 410)
  })

  it('handles non-JSON response with default and custom fallback messages', async () => {
    const defaultErr = await parseApiError(
      new Response('Bad Gateway', { status: 502 }),
    )
    assert.equal(defaultErr.message, '请求失败（HTTP 502）。')
    assert.equal(defaultErr.status, 502)

    const customErr = await parseApiError(
      new Response('Internal Error', { status: 500 }),
      '审批请求失败（HTTP 500）。',
    )
    assert.equal(customErr.message, '审批请求失败（HTTP 500）。')
    assert.equal(customErr.status, 500)
  })
})

describe('requestJson', () => {
  it('returns parsed JSON and forwards path and RequestInit to fetch', async () => {
    const originalFetch = globalThis.fetch
    let capturedInput: string | URL | Request | undefined
    let capturedInit: RequestInit | undefined

    globalThis.fetch = async (input, init) => {
      capturedInput = input
      capturedInit = init
      return jsonResponse({ workspace_id: 'ws-1', count: 3 }, 200)
    }

    try {
      const result = await requestJson<{ workspace_id: string; count: number }>(
        '/api/workspaces',
        { method: 'POST', body: JSON.stringify({ name: '上海找房' }) },
      )

      assert.deepEqual(result, { workspace_id: 'ws-1', count: 3 })
      assert.equal(capturedInput, '/api/workspaces')
      assert.equal(capturedInit?.method, 'POST')
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('throws ApiError with custom fallbackMessage on non-2xx response', async () => {
    const originalFetch = globalThis.fetch
    globalThis.fetch = async () => new Response('Server Error', { status: 503 })

    try {
      await assert.rejects(
        () =>
          requestJson(
            '/api/workspaces/ws-1/sessions/s-1/actions/a-1/approve',
            { method: 'POST' },
            { fallbackMessage: '审批请求失败（HTTP 503）。' },
          ),
        (cause: unknown) => {
          assert.ok(cause instanceof ApiError)
          assert.equal(cause.status, 503)
          assert.equal(cause.message, '审批请求失败（HTTP 503）。')
          return true
        },
      )
    } finally {
      globalThis.fetch = originalFetch
    }
  })
})

function sseResponse(
  chunks: Array<string | Uint8Array>,
  options?: { status?: number; contentType?: string },
): Response {
  const encoder = new TextEncoder()
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(
          typeof chunk === 'string' ? encoder.encode(chunk) : chunk,
        )
      }
      controller.close()
    },
  })
  return new Response(stream, {
    status: options?.status ?? 200,
    headers: {
      'Content-Type':
        options?.contentType ?? 'text/event-stream; charset=utf-8',
    },
  })
}

async function collectFrames(
  response: Response,
  options?: Parameters<typeof readSseEvents>[1],
): Promise<SseFrame[]> {
  const frames: SseFrame[] = []
  for await (const frame of readSseEvents(response, options)) {
    frames.push(frame)
  }
  return frames
}

describe('readSseEvents', () => {
  it('parses multiple SSE events with CRLF, comments, and multiline data', async () => {
    const response = sseResponse([
      ': heartbeat comment\r\n',
      'event: progress\r\n',
      'data: {"step":1}\r\n',
      '\r\n',
      'event: delta\r\n',
      'data: first line\r\n',
      'data: second line\r\n',
      '\r\n',
      'data: unnamed event\n\n',
    ])

    const frames = await collectFrames(response)
    assert.deepEqual(frames, [
      { event: 'progress', data: '{"step":1}' },
      { event: 'delta', data: 'first line\nsecond line' },
      { event: 'message', data: 'unnamed event' },
    ])
  })

  it('decodes multi-byte UTF-8 characters split across stream chunks', async () => {
    const encoder = new TextEncoder()
    const payload = encoder.encode('event: delta\ndata: 静安寺两居室\n\n')
    // Split right in the middle of the 3-byte UTF-8 character '静'
    const splitIndex = payload.indexOf(0xe9) + 1
    assert.ok(splitIndex > 0 && splitIndex < payload.length)

    const response = sseResponse([
      payload.subarray(0, splitIndex),
      payload.subarray(splitIndex),
    ])

    const frames = await collectFrames(response)
    assert.deepEqual(frames, [{ event: 'delta', data: '静安寺两居室' }])
  })

  it('flushes trailing frame at EOF when no trailing newline or blank line is sent', async () => {
    const noNewlineResponse = sseResponse([
      'event: progress\ndata: {"step":1}\n\n',
      'event: completed\ndata: {"turn_id":42}',
    ])
    assert.deepEqual(await collectFrames(noNewlineResponse), [
      { event: 'progress', data: '{"step":1}' },
      { event: 'completed', data: '{"turn_id":42}' },
    ])

    const singleNewlineResponse = sseResponse([
      'event: cancelled\ndata: {"code":"turn_cancelled"}\n',
    ])
    assert.deepEqual(await collectFrames(singleNewlineResponse), [
      { event: 'cancelled', data: '{"code":"turn_cancelled"}' },
    ])

    const trailingCommentResponse = sseResponse([
      'event: delta\ndata: ok\n\n: trailing-comment',
    ])
    assert.deepEqual(await collectFrames(trailingCommentResponse), [
      { event: 'delta', data: 'ok' },
    ])
  })

  it('throws ApiError on invalid Content-Type or non-2xx SSE response', async () => {
    const wrongContentType = sseResponse(['event: delta\ndata: hi\n\n'], {
      contentType: 'text/html; charset=utf-8',
    })

    await assert.rejects(
      () =>
        collectFrames(wrongContentType, {
          invalidContentTypeMessage: '暂时无法接收处理进度。',
        }),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.message, '暂时无法接收处理进度。')
        assert.equal(cause.status, undefined)
        return true
      },
    )

    const httpError = jsonResponse({ detail: '会话不存在' }, 404)
    await assert.rejects(
      () => collectFrames(httpError),
      (cause: unknown) => {
        assert.ok(cause instanceof ApiError)
        assert.equal(cause.status, 404)
        assert.equal(cause.message, '会话不存在')
        return true
      },
    )
  })

  it('ends cleanly on abort when onAbort is return', async () => {
    const encoder = new TextEncoder()
    const abortController = new AbortController()
    let cancelled = false

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('event: progress\ndata: {"step":1}\n\n'),
        )
        // Partial trailing frame that must not be flushed after abort
        controller.enqueue(encoder.encode('event: delta\ndata: partial'))
      },
      cancel() {
        cancelled = true
      },
    })
    const response = new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    })

    const received: SseFrame[] = []
    for await (const frame of readSseEvents(response, {
      signal: abortController.signal,
      onAbort: 'return',
    })) {
      received.push(frame)
      abortController.abort()
    }

    assert.deepEqual(received, [{ event: 'progress', data: '{"step":1}' }])
    assert.equal(cancelled, true)
  })

  it('throws AbortError on mid-stream abort when onAbort is throw', async () => {
    const encoder = new TextEncoder()
    const abortController = new AbortController()
    let cancelled = false

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: started\ndata: {}\n\n'))
      },
      cancel() {
        cancelled = true
      },
    })
    const response = new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    })

    const received: SseFrame[] = []
    await assert.rejects(
      async () => {
        for await (const frame of readSseEvents(response, {
          signal: abortController.signal,
          onAbort: 'throw',
        })) {
          received.push(frame)
          abortController.abort()
        }
      },
      (cause: unknown) => isAbortError(cause),
    )

    assert.deepEqual(received, [{ event: 'started', data: '{}' }])
    assert.equal(cancelled, true)
  })

  it('awaits single upstream cancellation before settling on mid-stream abort for return and throw', async () => {
    for (const onAbort of ['return', 'throw'] as const) {
      const encoder = new TextEncoder()
      const abortController = new AbortController()
      let cancelCalls = 0
      let cancelSettled = false
      let cancelReason: unknown
      let resolveCancel!: () => void
      const cancelGate = new Promise<void>((resolve) => {
        resolveCancel = resolve
      })
      let markCancelStarted!: () => void
      const cancelStarted = new Promise<void>((resolve) => {
        markCancelStarted = resolve
      })

      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode('event: progress\ndata: {"step":1}\n\n'),
          )
          // Partial trailing frame that must not be flushed after abort
          controller.enqueue(encoder.encode('event: delta\ndata: partial'))
        },
        async cancel(reason) {
          cancelCalls += 1
          cancelReason = reason
          markCancelStarted()
          await cancelGate
          cancelSettled = true
        },
      })
      const response = new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })

      const received: SseFrame[] = []
      let consumeSettled = false
      const consumePromise = (async () => {
        for await (const frame of readSseEvents(response, {
          signal: abortController.signal,
          onAbort,
        })) {
          received.push(frame)
          abortController.abort()
        }
      })()
      const observeSettled = consumePromise.then(
        () => {
          consumeSettled = true
        },
        () => {
          consumeSettled = true
        },
      )

      await Promise.race([cancelStarted, observeSettled])
      for (let i = 0; i < 4; i += 1) {
        await Promise.resolve()
      }

      try {
        assert.equal(cancelCalls, 1)
        assert.equal(consumeSettled, false)
        assert.equal(cancelSettled, false)
      } finally {
        resolveCancel()
      }

      if (onAbort === 'return') {
        await consumePromise
      } else {
        await assert.rejects(
          () => consumePromise,
          (cause: unknown) => isAbortError(cause),
        )
      }

      assert.deepEqual(received, [{ event: 'progress', data: '{"step":1}' }])
      assert.equal(cancelCalls, 1)
      assert.equal(isAbortError(cancelReason), true)
      assert.equal(cancelSettled, true)
    }
  })

  it('handles stream reader rejecting with AbortError according to onAbort policy', async () => {
    const makeErroringResponse = () => {
      let sentFirst = false
      const encoder = new TextEncoder()
      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (!sentFirst) {
            sentFirst = true
            controller.enqueue(encoder.encode('event: delta\ndata: hi\n\n'))
            return
          }
          controller.error(new DOMException('aborted', 'AbortError'))
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }

    const returned = await collectFrames(makeErroringResponse(), {
      onAbort: 'return',
    })
    assert.deepEqual(returned, [{ event: 'delta', data: 'hi' }])

    await assert.rejects(
      () => collectFrames(makeErroringResponse(), { onAbort: 'throw' }),
      (cause: unknown) => isAbortError(cause),
    )
  })

  it('cancels the underlying stream when consumer breaks early', async () => {
    const encoder = new TextEncoder()
    let cancelled = false

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: progress\ndata: {"step":1}\n\nevent: completed\ndata: {"ok":true}\n\n',
          ),
        )
        // Intentionally leave stream open to verify early break triggers cancel()
      },
      cancel() {
        cancelled = true
      },
    })
    const response = new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    })

    const received: SseFrame[] = []
    for await (const frame of readSseEvents(response)) {
      received.push(frame)
      if (frame.event === 'completed') break
    }

    assert.deepEqual(received, [
      { event: 'progress', data: '{"step":1}' },
      { event: 'completed', data: '{"ok":true}' },
    ])
    assert.equal(cancelled, true)
  })

  it('handles pre-aborted signal and async abort while reader.read() is pending', async () => {
    const preAborted = new AbortController()
    preAborted.abort()

    let preCancelled = false
    const preStream = new ReadableStream<Uint8Array>({
      cancel() {
        preCancelled = true
      },
    })
    const preFrames = await collectFrames(
      new Response(preStream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
      { signal: preAborted.signal, onAbort: 'return' },
    )
    assert.deepEqual(preFrames, [])
    assert.equal(preCancelled, true)

    const asyncAbort = new AbortController()
    let pendingCancelled = false
    const pendingStream = new ReadableStream<Uint8Array>({
      cancel() {
        pendingCancelled = true
      },
    })
    const pendingResponse = new Response(pendingStream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    })

    queueMicrotask(() => asyncAbort.abort())
    await assert.rejects(
      () =>
        collectFrames(pendingResponse, {
          signal: asyncAbort.signal,
          onAbort: 'throw',
        }),
      (cause: unknown) => isAbortError(cause),
    )
    assert.equal(pendingCancelled, true)
  })
})
