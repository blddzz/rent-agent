import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'
import {
  buildCandidateCorrection,
  createCorrectionDraft,
  setCorrectionText,
  setCorrectionUnknown,
} from '../src/v2/candidates/correctionForm'
import { createCandidateController } from '../src/v2/candidates/controller'
import { parseCandidateComparison } from '../src/v2/candidates/comparison'
import type { CandidateItem, CandidatePage } from '../src/v2/candidates/types'
import { loadVueSfc, mountVueSfc } from './vueTestMount'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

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

function makeCandidateItem(
  overrides: Partial<CandidateItem['listing']> = {},
): CandidateItem {
  return {
    listing: {
      id: 'cand_1',
      title: '滨江一居',
      city: '杭州',
      district: '滨江区',
      layout: '1室1厅',
      area_sqm: 45,
      monthly_rent_cny: 3500,
      min_lease_months: 12,
      address: '江陵路100号',
      monthly_management_fee_cny: 150,
      agency_fee_cny: 500,
      deposit_cny: 3500,
      source_kind: 'external',
      source_name: '离线来源',
      source_note: null,
      snapshot_date: '2026-12-01',
      confirmed_fields: {},
      rent_quote_conflict: false,
      external_source: null,
      ...overrides,
    },
    verification: {
      status: 'snapshot',
      checked_at: '2026-12-01T00:00:00Z',
      quote_conflict: false,
      snapshot_freshness: 'fresh',
      field_conflicts: {},
    },
    classification: 'qualified',
    reasons: [],
    costs: {
      monthly_known_total_cny: 3650,
      first_month_known_outlay_cny: 7650,
      unknown_fields: [],
    },
    commute: {
      status: 'not_requested',
      source: null,
      duration_seconds: null,
      distance_meters: null,
    },
  }
}

function candidatePageWith(items: CandidateItem[]): CandidatePage {
  return {
    items,
    total: items.length,
    qualified_count: items.length,
    incomplete_count: 0,
    excluded_count: 0,
    page: 1,
    page_size: 50,
    stats_scope: 'full_workspace',
    display_scope: 'all',
    cheapest_qualified: items[0] ?? null,
    cheapest_pending: null,
  }
}

function stubCandidateFetch(item: CandidateItem) {
  const confirms: Array<{ url: string; body: Record<string, unknown> }> = []
  globalThis.fetch = (async (input, init) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (method === 'GET' || url.endsWith('/refresh')) {
      return new Response(JSON.stringify(candidatePageWith([item])), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }
    if (url.endsWith('/confirm')) {
      const body = JSON.parse(String(init?.body ?? '{}')) as Record<
        string,
        unknown
      >
      confirms.push({ url, body })
      return new Response(JSON.stringify(item.listing), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }
    throw new Error(`Unexpected ${method} ${url}`)
  }) as typeof fetch
  return confirms
}

function findFieldInput(
  view: Awaited<ReturnType<typeof mountVueSfc>>,
  fieldName: string,
  labelPrefix: string,
) {
  const byName = view.find(
    (el) => el.tagName === 'input' && el.props.name === fieldName,
  )
  if (byName) return byName
  const label = view.find(
    (el) => el.tagName === 'label' && el.textContent.startsWith(labelPrefix),
  )
  return label?.children.find(
    (child): child is typeof label =>
      'tagName' in child && child.tagName === 'input',
  )
}

describe('V2CandidatesPanel field confirmation', () => {
  it('keeps original values instead of submitting null when typed then cleared, and omits empty fields', async () => {
    const item = makeCandidateItem()
    const confirms = stubCandidateFetch(item)
    const Panel = await loadVueSfc(
      new URL('../src/v2/candidates/V2CandidatesPanel.vue', import.meta.url),
    )
    const view = await mountVueSfc(Panel, {
      workspaceId: 'ws_hz',
      workspaceName: '杭州找房',
    })

    try {
      await view.clickButton('确认字段')
      const form = view.find((el) => el.tagName === 'form')
      assert.ok(form)

      const depositInput = findFieldInput(view, 'deposit_cny', '押金')
      const agencyInput = findFieldInput(view, 'agency_fee_cny', '中介费')
      assert.ok(
        depositInput && agencyInput,
        'expected inputs for deposit_cny and agency_fee_cny',
      )

      // Type and then clear deposit_cny -> must NOT submit null.
      await view.type(depositInput, '3000')
      await view.type(depositInput, '')
      await view.submit(form)
      assert.equal(
        confirms.length,
        0,
        `typing then clearing must not submit null, got: ${JSON.stringify(confirms)}`,
      )

      // Enter whitespace in agency_fee_cny and 0 in deposit_cny -> only deposit_cny: 0 is submitted.
      await view.type(agencyInput, '   ')
      await view.type(depositInput, '0')
      await view.submit(form)
      assert.deepEqual(confirms, [
        {
          url: '/api/workspaces/ws_hz/candidates/cand_1/confirm',
          body: { deposit_cny: 0 },
        },
      ])
    } finally {
      view.unmount()
    }
  })

  it('requires explicit mark-unknown for non-rent fields, allows changing mind, forbids unknown rent, and keeps original value visible', async () => {
    const item = makeCandidateItem({
      monthly_management_fee_cny: 0,
      confirmed_fields: {
        monthly_management_fee_cny: {
          source_value: 150,
          value: 0,
          confirmed_at: '2026-12-10T00:00:00Z',
        },
      },
    })
    const confirms = stubCandidateFetch(item)
    const Panel = await loadVueSfc(
      new URL('../src/v2/candidates/V2CandidatesPanel.vue', import.meta.url),
    )
    const view = await mountVueSfc(Panel, {
      workspaceId: 'ws_hz',
      workspaceName: '杭州找房',
    })

    try {
      await view.clickButton('确认字段')
      const form = view.find((el) => el.tagName === 'form')
      assert.ok(form)

      // Original values stay visible outside placeholder (including unconfirmed deposit 3,500 and confirmed 0 fee).
      const formText = form.textContent
      assert.ok(
        formText.includes('3,500') && formText.includes('0 元（不收）'),
        `expected visible original values in edit form, got: ${formText}`,
      )

      const checkboxes = view.findAll(
        (el) => el.tagName === 'input' && el.props.type === 'checkbox',
      )
      assert.equal(
        checkboxes.length,
        5,
        'expected mark-unknown checkboxes ONLY for the 5 non-rent fields',
      )

      // Toggle unknown on deposit_cny then change mind (uncheck) -> zero requests.
      const depositToggle = view.find(
        (el) =>
          el.tagName === 'input' &&
          el.props.type === 'checkbox' &&
          el.props['data-field'] === 'deposit_cny',
      )
      assert.ok(depositToggle, 'expected mark-unknown checkbox for deposit_cny')
      await view.setChecked(depositToggle, true)
      await view.setChecked(depositToggle, false)
      await view.submit(form)
      assert.equal(confirms.length, 0)

      // Check unknown on deposit_cny and submit -> explicitly sends null.
      await view.setChecked(depositToggle, true)
      await view.submit(form)
      assert.deepEqual(confirms, [
        {
          url: '/api/workspaces/ws_hz/candidates/cand_1/confirm',
          body: { deposit_cny: null },
        },
      ])

      // Re-open edit and verify monthly_rent_cny=0 is rejected with no request.
      await view.clickButton('确认字段')
      const reopenedForm = view.find((el) => el.tagName === 'form')
      assert.ok(reopenedForm)
      const rentInput = view.find(
        (el) => el.tagName === 'input' && el.props.name === 'monthly_rent_cny',
      )
      assert.ok(rentInput)
      await view.type(rentInput, '0')
      await view.submit(reopenedForm)
      assert.equal(confirms.length, 1)
      assert.ok(view.text().includes('月租必须为大于 0 的整数'))
    } finally {
      view.unmount()
    }
  })

  it('rejects invalid numeric input and no-op confirmed values without submitting', async () => {
    const item = makeCandidateItem({
      confirmed_fields: {
        deposit_cny: {
          source_value: 3000,
          value: 3500,
          confirmed_at: '2026-12-10T00:00:00Z',
        },
      },
    })
    const confirms = stubCandidateFetch(item)
    const Panel = await loadVueSfc(
      new URL('../src/v2/candidates/V2CandidatesPanel.vue', import.meta.url),
    )
    const view = await mountVueSfc(Panel, {
      workspaceId: 'ws_hz',
      workspaceName: '杭州找房',
    })

    try {
      await view.clickButton('确认字段')
      const form = view.find((el) => el.tagName === 'form')
      assert.ok(form)
      const depositInput = findFieldInput(view, 'deposit_cny', '押金')
      assert.ok(depositInput)

      await view.type(depositInput, '12.5')
      await view.submit(form)
      assert.equal(confirms.length, 0)

      await view.type(depositInput, '3500')
      await view.submit(form)
      assert.equal(confirms.length, 0)

      await view.type(depositInput, '1e3')
      await view.submit(form)
      assert.equal(confirms.length, 0)
    } finally {
      view.unmount()
    }
  })
})

describe('candidate correction pure helper', () => {
  it('enforces rent cannot be unknown, supports 0 fee and bounds, preserves unconfirmed re-confirm, and skips confirmed no-ops', () => {
    const listing = makeCandidateItem({
      confirmed_fields: {
        agency_fee_cny: {
          source_value: 500,
          value: null,
          confirmed_at: '2026-12-10T00:00:00Z',
        },
      },
    }).listing

    // Forced markUnknown on monthly_rent_cny is ignored by setter and rejected by builder.
    const untouched = setCorrectionUnknown(
      createCorrectionDraft(),
      'monthly_rent_cny',
      true,
    )
    assert.equal(untouched.monthly_rent_cny.markUnknown, false)
    assert.deepEqual(
      buildCandidateCorrection(listing, {
        ...createCorrectionDraft(),
        monthly_rent_cny: { text: '', markUnknown: true },
      }),
      { ok: false, error: '月租不能设为未知。' },
    )

    // Unconfirmed source value can still be explicitly confirmed.
    assert.deepEqual(
      buildCandidateCorrection(
        listing,
        setCorrectionText(createCorrectionDraft(), 'monthly_rent_cny', '3500'),
      ),
      { ok: true, data: { monthly_rent_cny: 3500 }, changed: true },
    )

    // Already confirmed null + markUnknown is a no-op.
    assert.deepEqual(
      buildCandidateCorrection(
        listing,
        setCorrectionUnknown(createCorrectionDraft(), 'agency_fee_cny', true),
      ),
      { ok: true, data: {}, changed: false },
    )

    // Valid fee 0 submits 0; lease 0 and bounds over backend limits fail.
    assert.deepEqual(
      buildCandidateCorrection(
        listing,
        setCorrectionText(
          createCorrectionDraft(),
          'monthly_management_fee_cny',
          ' 0 ',
        ),
      ),
      { ok: true, data: { monthly_management_fee_cny: 0 }, changed: true },
    )
    assert.equal(
      buildCandidateCorrection(
        listing,
        setCorrectionText(createCorrectionDraft(), 'min_lease_months', '0'),
      ).ok,
      false,
    )
    assert.equal(
      buildCandidateCorrection(
        listing,
        setCorrectionText(createCorrectionDraft(), 'min_lease_months', '65536'),
      ).ok,
      false,
    )
    assert.equal(
      buildCandidateCorrection(
        listing,
        setCorrectionText(createCorrectionDraft(), 'deposit_cny', '4294967296'),
      ).ok,
      false,
    )
    assert.equal(
      buildCandidateCorrection(
        listing,
        setCorrectionText(createCorrectionDraft(), 'address', 'a'.repeat(201)),
      ).ok,
      false,
    )
    assert.deepEqual(
      buildCandidateCorrection(
        listing,
        setCorrectionText(
          setCorrectionUnknown(createCorrectionDraft(), 'address', true),
          'address',
          ' 滨江路 8 号 ',
        ),
      ),
      { ok: true, data: { address: '滨江路 8 号' }, changed: true },
    )
  })
})
