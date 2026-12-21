import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'

import { ApiError } from '../src/http'
import {
  createTaskCommandId,
  createTaskCommandRunner,
  submitRevision,
  submitSteering,
  submitStop,
} from '../src/v2/taskCommands'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (cause: unknown) => void
  const promise = new Promise<T>((yes, no) => {
    resolve = yes
    reject = no
  })
  return { promise, resolve, reject }
}

describe('task command ownership and retries', () => {
  function setup() {
    const scope = {
      workspaceId: 'ws',
      sessionId: 'a' as string | null,
      taskId: 'task' as string | null,
      historyGeneration: 0,
      composerEpoch: 0,
      draftRevision: 0,
    }
    const busy: boolean[] = []
    let sequence = 0
    const runner = createTaskCommandRunner(
      () => ({ ...scope }),
      (value) => busy.push(value),
      () => `id-${++sequence}`,
    )
    const events: string[] = []
    const handlers = {
      onSuccess: (_value: string, sameDraft: boolean) => {
        events.push(`success:${sameDraft}`)
      },
      onError: () => events.push('error'),
      sync: async () => {
        events.push('sync')
      },
      onSynced: () => events.push('synced'),
    }
    return { scope, busy, runner, events, handlers }
  }

  it('ignores late success, errors and finally after switching away and back', async () => {
    const { scope, busy, runner, events, handlers } = setup()
    const old = deferred<string>()
    const newer = deferred<string>()
    const first = runner.run(
      { kind: 'steer', text: '只看滨江' },
      () => old.promise,
      handlers,
    )
    scope.sessionId = 'b'
    scope.composerEpoch++
    runner.reset()
    scope.sessionId = 'a'
    scope.composerEpoch++
    runner.reset()
    const second = runner.run({ kind: 'stop' }, () => newer.promise, handlers)
    old.reject(new Error('late'))
    await first
    assert.deepEqual(events, [])
    assert.deepEqual(busy, [true, false, true])
    newer.resolve('ok')
    await second
    assert.deepEqual(events, ['success:true', 'sync', 'synced'])
    assert.deepEqual(busy, [true, false, true, false])
  })

  it('ignores old receipts after generation changes and late sync completion', async () => {
    const { scope, busy, runner, events, handlers } = setup()
    const old = deferred<string>()
    const first = runner.run(
      { kind: 'steer', text: 'same' },
      () => old.promise,
      handlers,
    )
    scope.historyGeneration++
    runner.reset()
    old.resolve('old')
    await first
    assert.deepEqual(events, [])
    const syncing = deferred<void>()
    const second = runner.run({ kind: 'stop' }, async () => 'ok', {
      ...handlers,
      sync: () => syncing.promise,
    })
    await Promise.resolve()
    runner.reset()
    const pending = deferred<string>()
    const third = runner.run({ kind: 'stop' }, () => pending.promise, handlers)
    syncing.resolve()
    await second
    assert.deepEqual(events, ['success:true'])
    assert.equal(busy.at(-1), true)
    pending.resolve('new')
    await third
    assert.equal(busy.at(-1), false)
  })

  it('does not clear a draft edited and restored while a request is in flight', async () => {
    const { scope, runner, events, handlers } = setup()
    const pending = deferred<string>()
    const run = runner.run(
      { kind: 'steer', text: '只看滨江' },
      () => pending.promise,
      handlers,
    )
    scope.draftRevision += 2
    runner.forgetDraftRetry()
    pending.resolve('ok')
    await run
    assert.deepEqual(events, ['success:false', 'sync', 'synced'])
  })

  it('retains the draft and ends the request ID on an approval conflict', async () => {
    const { runner, handlers } = setup()
    let draft = '只看滨江'
    let conflict: unknown
    const ids: string[] = []
    await runner.run(
      { kind: 'steer', text: draft },
      async (id) => {
        ids.push(id)
        throw new ApiError('请修改要求', 409, undefined, 'approval_pending')
      },
      {
        ...handlers,
        onSuccess: () => {
          draft = ''
        },
        onError: (cause) => {
          conflict = cause
        },
      },
    )
    assert.equal(draft, '只看滨江')
    assert.ok(
      conflict instanceof ApiError && conflict.code === 'approval_pending',
    )
    assert.equal(runner.pendingTextCommand(draft, null), null)
    await runner.run(
      { kind: 'revise', approvalId: 'card', text: draft },
      async (id) => {
        ids.push(id)
        return 'ok'
      },
      handlers,
    )
    assert.deepEqual(ids, ['id-1', 'id-2'])
  })

  it('reuses only uncertain requests for the same command and target', async () => {
    const { scope, runner, handlers } = setup()
    const ids: string[] = []
    const attempt = (cause?: Error) => async (id: string) => {
      ids.push(id)
      if (cause) throw cause
      return 'ok'
    }
    const steer = { kind: 'steer', text: '只看滨江' } as const
    await runner.run(steer, attempt(new TypeError('network')), handlers)
    await runner.run(steer, attempt(new ApiError('unavailable', 503)), handlers)
    await runner.run(steer, attempt(), handlers)
    await runner.run(steer, attempt(new ApiError('修改要求', 409)), handlers)
    await runner.run(steer, attempt(), handlers)
    await runner.run(
      { kind: 'revise', approvalId: 'card-a', text: '改' },
      attempt(new TypeError()),
      handlers,
    )
    await runner.run(
      { kind: 'revise', approvalId: 'card-b', text: '改' },
      attempt(new TypeError()),
      handlers,
    )
    scope.taskId = 'other'
    await runner.run(
      { kind: 'revise', approvalId: 'card-b', text: '改' },
      attempt(new TypeError()),
      handlers,
    )
    scope.historyGeneration++
    await runner.run(
      { kind: 'revise', approvalId: 'card-b', text: '改' },
      attempt(),
      handlers,
    )
    assert.deepEqual(ids.slice(0, 3), ['id-1', 'id-1', 'id-1'])
    assert.deepEqual(ids.slice(3), [
      'id-2',
      'id-3',
      'id-4',
      'id-5',
      'id-6',
      'id-7',
    ])
  })

  it('retries the original command after the task or approval has advanced', async () => {
    const { scope, runner, handlers } = setup()
    const ids: string[] = []
    await runner.run(
      { kind: 'revise', approvalId: 'card-a', text: '只看滨江' },
      async (id) => {
        ids.push(id)
        throw new TypeError('lost response')
      },
      handlers,
    )
    const command = runner.pendingTextCommand('只看滨江', null)
    assert.deepEqual(command, {
      command: { kind: 'revise', approvalId: 'card-a', text: '只看滨江' },
      taskId: 'task',
    })
    assert.equal(runner.pendingTextCommand('只看滨江', 'card-b'), null)
    scope.taskId = null
    assert.deepEqual(runner.pendingTextCommand('只看滨江', null), command)
    assert.ok(command)
    await runner.run(
      command.command,
      async (id) => {
        ids.push(id)
        return 'ok'
      },
      handlers,
      command.taskId,
    )
    assert.deepEqual(ids, ['id-1', 'id-1'])
    assert.equal(runner.pendingTextCommand('只看滨江', null), null)
  })
})

function jsonResponse(body: unknown, status = 202): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

describe('v2 task commands', () => {
  it('uses isolated command routes and keeps raw text in request bodies', async () => {
    const calls: Array<{ url: string; method: string; body: unknown }> = []
    globalThis.fetch = async (input, init) => {
      calls.push({
        url: String(input),
        method: init?.method ?? 'GET',
        body:
          typeof init?.body === 'string' ? JSON.parse(init.body) : undefined,
      })
      return jsonResponse({ accepted: true, deduplicated: false })
    }
    const signal = new AbortController().signal

    await submitSteering(
      'ws/one',
      'sess_a',
      {
        task_id: 'task_a',
        history_generation: 2,
        client_request_id: 'steer-id',
        text: '只看滨江，按租金排序',
      },
      signal,
    )
    await submitRevision(
      'ws/one',
      'sess_a',
      {
        task_id: 'task_a',
        approval_id: 'approval_a',
        history_generation: 2,
        client_request_id: 'revise-id',
        text: 'B 不约了',
      },
      signal,
    )
    await submitStop(
      'ws/one',
      'sess_a',
      {
        task_id: 'task_a',
        history_generation: 2,
        client_request_id: 'stop-id',
      },
      signal,
    )

    assert.deepEqual(calls, [
      {
        url: '/api/workspaces/ws%2Fone/sessions/sess_a/steering',
        method: 'POST',
        body: {
          task_id: 'task_a',
          history_generation: 2,
          client_request_id: 'steer-id',
          text: '只看滨江，按租金排序',
        },
      },
      {
        url: '/api/workspaces/ws%2Fone/sessions/sess_a/revise',
        method: 'POST',
        body: {
          task_id: 'task_a',
          approval_id: 'approval_a',
          history_generation: 2,
          client_request_id: 'revise-id',
          text: 'B 不约了',
        },
      },
      {
        url: '/api/workspaces/ws%2Fone/sessions/sess_a/stop',
        method: 'POST',
        body: {
          task_id: 'task_a',
          history_generation: 2,
          client_request_id: 'stop-id',
        },
      },
    ])
    assert.match(createTaskCommandId(), /^cmd_[a-z0-9_]+$/)
  })

  it('surfaces conflict detail so the composer can keep the rejected input', async () => {
    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: {
            code: 'approval_pending',
            message: '请使用修改要求调整本轮请求。',
          },
        },
        409,
      )

    await assert.rejects(
      () =>
        submitSteering('ws', 'sess', {
          task_id: 'task',
          history_generation: 0,
          client_request_id: 'id',
          text: '只看滨江',
        }),
      (error: unknown) =>
        error instanceof ApiError &&
        error.status === 409 &&
        error.code === 'approval_pending' &&
        error.message === '请使用修改要求调整本轮请求。',
    )
  })
})
