import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { createCandidateController } from '../src/v2/candidates/controller'
import { parseCandidateComparison } from '../src/v2/candidates/comparison'
import type { CandidatePage } from '../src/v2/candidates/types'

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

function page(total: number): CandidatePage {
  return {
    items: [],
    total,
    qualified_count: 0,
    incomplete_count: 0,
    excluded_count: 0,
    page: 1,
    page_size: 50,
    stats_scope: 'full_workspace',
    display_scope: 'all',
    cheapest_qualified: null,
    cheapest_pending: null,
  }
}

describe('candidate controller', () => {
  it('shows local data before refresh and ignores a previous workspace response', async () => {
    const oldRefresh = deferred<CandidatePage>()
    const events: string[] = []
    const controller = createCandidateController({
      read: async (ws) => {
        events.push('read:' + ws)
        return page(ws === 'a' ? 1 : 2)
      },
      refresh: async (ws) => {
        events.push('refresh:' + ws)
        return ws === 'a' ? oldRefresh.promise : page(2)
      },
      compare: async () => page(0),
      confirm: async () => {},
      remove: async () => {},
      onChange: (s) => {
        if (s.data) events.push('shown:' + s.data.total)
      },
    })
    await controller.open('a')
    assert.ok(events.indexOf('shown:1') < events.indexOf('refresh:a'))
    await controller.open('b')
    oldRefresh.resolve(page(99))
    await new Promise((r) => setImmediate(r))
    assert.equal(controller.state.data?.total, 2)
    controller.dispose()
  })

  it('does not replace a confirmed result with a late refresh', async () => {
    const pending = deferred<CandidatePage>()
    let total = 1
    const controller = createCandidateController({
      read: async () => page(total),
      refresh: async () => pending.promise,
      compare: async () => page(total),
      confirm: async () => {
        total = 3
      },
      remove: async () => {
        total = 0
      },
      onChange: () => {},
    })
    await controller.open('a')
    await controller.confirm('id', { monthly_rent_cny: 3500 })
    pending.resolve(page(1))
    await new Promise((r) => setImmediate(r))
    assert.equal(controller.state.data?.total, 3)
    await controller.remove('id')
    assert.equal(controller.state.data?.total, 0)
    controller.dispose()
  })
})

describe('candidate comparison display', () => {
  it('keeps full scope and missing evidence distinct and rejects malformed data', () => {
    const item = {
      id: 'a',
      title: '示例',
      monthly_rent_cny: 3500,
      snapshot_date: '2026-12-01',
      source_name: '离线来源',
      classification: 'incomplete',
      verification: {
        status: 'not_found',
        quote_conflict: false,
        snapshot_freshness: 'stale',
      },
      known_costs: {
        monthly_known_total_cny: 3500,
        first_month_known_outlay_cny: 3500,
        unknown_fields: ['deposit_cny'],
      },
      commute: {
        status: 'missing_origin',
        duration_seconds: null,
        source: null,
      },
      reasons: [],
    }
    const view = parseCandidateComparison({
      total: 30,
      qualified_count: 28,
      incomplete_count: 2,
      excluded_count: 0,
      stats_scope: 'full_workspace',
      display_scope: 'page',
      page: 2,
      items: [item],
      cheapest_qualified: null,
      cheapest_pending: item,
    })
    assert.equal(view?.total, 30)
    assert.equal(view?.items[0].commute.status, 'missing_origin')
    assert.equal(view?.items[0].verification.snapshot_freshness, 'stale')
    assert.deepEqual(view?.items[0].known_costs.unknown_fields, ['deposit_cny'])
    assert.equal(parseCandidateComparison({ items: [{ title: 'bad' }] }), null)
  })
})
