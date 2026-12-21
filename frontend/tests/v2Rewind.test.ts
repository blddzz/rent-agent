import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  confirmRewind,
  createRewindAttempt,
  describeRewindEffect,
  isRewindableMessage,
  sameRewindScope,
} from '../src/v2/rewind'
import type { MessageView, RewindPreview } from '../src/v2/types'
import { applySessionEvent, createEmptySessionState } from '../src/v2/state'
import { createWorkspaceFacts } from '../src/v2/workspaceFacts'

describe('session rewind', () => {
  it('only permits user prompt, steering and revision anchors', () => {
    const message = { role: 'user', kind: 'steer' } as MessageView
    assert.equal(isRewindableMessage(message), true)
    assert.equal(isRewindableMessage({ ...message, kind: 'revise' }), true)
    assert.equal(
      isRewindableMessage({ ...message, role: 'assistant', kind: 'assistant' }),
      false,
    )
  })

  it('keeps the original command identity for a lost response retry', () => {
    const preview = {
      message_id: 12,
      history_generation: 3,
      preview_token: 'a'.repeat(64),
    } as RewindPreview
    const attempt = createRewindAttempt(preview, () => 'request-one')
    assert.deepEqual(attempt, {
      message_id: 12,
      history_generation: 3,
      preview_token: 'a'.repeat(64),
      client_request_id: 'request-one',
    })
    assert.equal(
      sameRewindScope(
        { workspaceId: 'w', sessionId: 's' },
        { workspaceId: 'w', sessionId: 'other' },
      ),
      false,
    )
  })

  it('resends the same command after a lost response', async () => {
    const originalFetch = globalThis.fetch
    const requests: Array<{ path: string; body: unknown }> = []
    const attempt = createRewindAttempt(
      {
        message_id: 12,
        history_generation: 3,
        preview_token: 'a'.repeat(64),
      } as RewindPreview,
      () => 'request-one',
    )
    globalThis.fetch = async (path, init) => {
      requests.push({ path: String(path), body: init?.body })
      if (requests.length === 1) throw new TypeError('response lost')
      return Response.json({ history_generation: 4 })
    }
    try {
      const scope = { workspaceId: 'w', sessionId: 's' }
      await assert.rejects(confirmRewind(scope, attempt), /response lost/)
      const receipt = await confirmRewind(scope, attempt)
      assert.equal(receipt.history_generation, 4)
      assert.deepEqual(requests, [
        {
          path: '/api/workspaces/w/sessions/s/rewind',
          body: JSON.stringify(attempt),
        },
        {
          path: '/api/workspaces/w/sessions/s/rewind',
          body: JSON.stringify(attempt),
        },
      ])
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('ignores a synchronization event from the previous history', () => {
    const state = {
      ...createEmptySessionState(),
      session: { id: 's' } as NonNullable<
        ReturnType<typeof createEmptySessionState>['session']
      >,
      historyGeneration: 2,
    }
    const result = applySessionEvent(state, {
      event_id: 'buf:4',
      buffer_instance_id: 'buf',
      seq: 4,
      session_id: 's',
      history_generation: 1,
      type: 'sync_required',
      payload: { reason: 'history_generation_changed' },
    })
    assert.equal(result.action, 'none')
  })

  it('refreshes workspace facts once when another tab rewinds the session', async () => {
    const originalFetch = globalThis.fetch
    let reads = 0
    const budgets: number[] = []
    globalThis.fetch = async () => {
      reads++
      return Response.json([{ id: 'w', max_monthly_rent_cny: 4000 }])
    }
    try {
      const facts = createWorkspaceFacts((rows) => {
        budgets.push(rows[0]!.max_monthly_rent_cny!)
      })
      const history: never[] = []
      facts.observe(history, { sessionId: 's', generation: 0 })
      facts.observe(history, { sessionId: 's', generation: 1 })
      facts.observe(history, { sessionId: 's', generation: 1 })
      await new Promise((resolve) => setTimeout(resolve, 0))
      assert.equal(reads, 1)
      assert.deepEqual(budgets, [4000])
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('retries a failed workspace refresh on the next synchronized snapshot', async () => {
    const originalFetch = globalThis.fetch
    let reads = 0
    let errors = 0
    const budgets: number[] = []
    globalThis.fetch = async () => {
      if (++reads === 1) throw new TypeError('offline')
      return Response.json([{ id: 'w', max_monthly_rent_cny: 3800 }])
    }
    try {
      const facts = createWorkspaceFacts(
        (rows) => budgets.push(rows[0]!.max_monthly_rent_cny!),
        () => errors++,
      )
      const history: never[] = []
      const version = { sessionId: 's', generation: 1 }
      facts.observe(history, { ...version, generation: 0 })
      facts.observe(history, version)
      await new Promise((resolve) => setTimeout(resolve, 0))
      facts.observe(history, version)
      await new Promise((resolve) => setTimeout(resolve, 0))
      assert.equal(errors, 1)
      assert.equal(reads, 2)
      assert.deepEqual(budgets, [3800])
    } finally {
      globalThis.fetch = originalFetch
    }
  })

  it('shows actual changed fields and viewing details in the preview', () => {
    assert.deepEqual(
      describeRewindEffect({
        approval_id: 'a',
        title: '修改长期找房条件',
        target: 'workspace',
        detail: {
          before: { max_monthly_rent_cny: 4500, city: '杭州' },
          after: { max_monthly_rent_cny: 4000, city: '杭州' },
        },
      }),
      ['月租预算上限：4500 → 4000'],
    )
    assert.deepEqual(
      describeRewindEffect({
        approval_id: 'b',
        title: '新建看房预约',
        target: 'viewings',
        detail: {
          listing_title: '滨江一居',
          slot: { starts_at: '2035-06-03T09:00:00+08:00' },
        },
      }),
      ['滨江一居', '2035-06-03 09:00:00+08:00'],
    )
  })
})
