import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'
import type { WorkspaceMemory } from '../src/memories'
import type { Workspace } from '../src/workspaces'
import { loadVueSfc, mountVueSfc } from './vueTestMount'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

interface RecordedRequest {
  url: string
  method: string
  body: unknown
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeWorkspace(overrides: Partial<Workspace> = {}): Workspace {
  return {
    id: 'ws_internal_1234567890abcdef1234',
    name: '2026 杭州滨江找房',
    city: '杭州',
    max_monthly_rent_cny: 4500,
    lease_months: 12,
    destination_address: '滨江园区',
    preferences_text: '民水民电',
    created_at: '2026-12-01T00:00:00Z',
    updated_at: '2026-12-20T00:00:00Z',
    session_count: 3,
    listing_count: 7,
    pending_count: 2,
    ...overrides,
  }
}

function makeMemory(overrides: Partial<WorkspaceMemory> = {}): WorkspaceMemory {
  return {
    id: 'mem_001',
    workspace_id: 'ws_hz',
    category: 'dealbreaker',
    content: '不接受一楼潮湿房源',
    source_kind: 'user',
    pinned: true,
    created_at: '2026-12-10T00:00:00Z',
    updated_at: '2026-12-10T00:00:00Z',
    ...overrides,
  }
}

describe('WorkspaceDialog delete confirmation', () => {
  it('displays name, existing accurate counts, all affected types, irreversible warning, and sends zero requests on cancel', async () => {
    const requests: RecordedRequest[] = []
    globalThis.fetch = (async (input, init) => {
      requests.push({
        url: String(input),
        method: init?.method ?? 'GET',
        body: init?.body ? JSON.parse(String(init.body)) : undefined,
      })
      return jsonResponse({
        deleted: true,
        id: 'ws_internal_1234567890abcdef1234',
      })
    }) as typeof fetch

    const WorkspaceDialog = await loadVueSfc(
      new URL('../src/WorkspaceDialog.vue', import.meta.url),
    )
    const deletedIds: string[] = []
    let closedCount = 0
    const ws = makeWorkspace()
    const view = await mountVueSfc(WorkspaceDialog, {
      workspace: ws,
      canDelete: true,
      onDeleted: (id: string) => deletedIds.push(id),
      onClosed: () => closedCount++,
    })

    try {
      await view.clickButton('删除工作区')
      assert.equal(requests.length, 0)

      const text = view.text()
      assert.ok(text.includes(ws.name), `missing workspace name in: ${text}`)
      assert.ok(!text.includes(ws.id), 'must not expose internal workspace id')
      assert.ok(
        text.includes('7') && text.includes('候选房源'),
        `missing listing_count in: ${text}`,
      )
      assert.ok(
        text.includes('3') && text.includes('会话'),
        `missing session_count in: ${text}`,
      )
      assert.ok(
        text.includes('归档'),
        `must clarify archived sessions are excluded from count and also deleted: ${text}`,
      )
      assert.ok(
        text.includes('2') && text.includes('待审批'),
        `missing pending_count in: ${text}`,
      )
      for (const requiredType of [
        '工作区文档',
        '工作区技能',
        '决策记忆',
        '看房草稿',
        '看房预约',
      ]) {
        assert.ok(
          text.includes(requiredType),
          `missing affected type "${requiredType}" in: ${text}`,
        )
      }
      assert.ok(
        text.includes('不可恢复'),
        `missing irreversible notice in: ${text}`,
      )

      const cancelButtons = view.buttonsByText('取消')
      assert.ok(cancelButtons.length >= 1)
      const deleteConfirmCancel = view.find(
        (el) =>
          el.tagName === 'button' &&
          String(el.props.class ?? '').includes('workspace-delete-cancel-btn'),
      )
      assert.ok(deleteConfirmCancel)
      assert.equal(
        view.focusedElement(),
        deleteConfirmCancel,
        'opening delete confirmation should move focus to Cancel',
      )
      await view.click(deleteConfirmCancel)
      assert.equal(requests.length, 0)
      assert.equal(deletedIds.length, 0)
      assert.equal(closedCount, 0)
      assert.equal(view.buttonsByText('确认删除').length, 0)
      const deleteTriggerAgain = view.buttonsByText('删除工作区')[0]
      assert.equal(
        view.focusedElement(),
        deleteTriggerAgain,
        'canceling delete confirmation should restore focus to trigger',
      )

      await view.clickButton('删除工作区')
      assert.equal(requests.length, 0)
      await view.clickButton('确认删除')
      assert.deepEqual(requests, [
        {
          url: `/api/workspaces/${encodeURIComponent(ws.id)}`,
          method: 'DELETE',
          body: undefined,
        },
      ])
      assert.deepEqual(deletedIds, [ws.id])
      assert.equal(closedCount, 1)
    } finally {
      view.unmount()
    }
  })

  it('keeps last-workspace protection and does not offer delete trigger when canDelete is false', async () => {
    const WorkspaceDialog = await loadVueSfc(
      new URL('../src/WorkspaceDialog.vue', import.meta.url),
    )
    const view = await mountVueSfc(WorkspaceDialog, {
      workspace: makeWorkspace(),
      canDelete: false,
    })

    try {
      assert.equal(view.buttonsByText('删除工作区').length, 0)
      assert.equal(view.buttonsByText('确认删除').length, 0)
      assert.ok(view.text().includes('至少保留一个工作区'))
    } finally {
      view.unmount()
    }
  })
})

describe('WorkspaceMemoriesSection manual delete confirmation', () => {
  it('requires explicit confirmation before deleting a single memory and sends zero DELETE requests on cancel', async () => {
    const requests: RecordedRequest[] = []
    const item = makeMemory()
    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      requests.push({ url, method, body: undefined })
      if (method === 'GET') {
        return jsonResponse([item])
      }
      if (method === 'DELETE') {
        return jsonResponse({ deleted: true, id: item.id })
      }
      throw new Error(`Unexpected ${method} ${url}`)
    }) as typeof fetch

    const WorkspaceMemoriesSection = await loadVueSfc(
      new URL('../src/WorkspaceMemoriesSection.vue', import.meta.url),
    )
    const view = await mountVueSfc(WorkspaceMemoriesSection, {
      workspaceId: 'ws_hz',
    })

    try {
      assert.equal(requests.filter((r) => r.method === 'DELETE').length, 0)
      const deleteTrigger = view.find(
        (el) =>
          el.tagName === 'button' && el.props['aria-label'] === '删除记忆',
      )
      assert.ok(deleteTrigger, 'expected delete memory trigger button')

      await view.click(deleteTrigger)
      assert.equal(
        requests.filter((r) => r.method === 'DELETE').length,
        0,
        'clicking delete icon must NOT immediately send DELETE',
      )
      const confirmText = view.text()
      assert.ok(
        confirmText.includes('确认删除') && confirmText.includes('不可恢复'),
        `expected inline confirmation notice, got: ${confirmText}`,
      )

      const confirmCancelBtn = view.buttonsByText('取消')[0]
      assert.equal(
        view.focusedElement(),
        confirmCancelBtn,
        'opening memory delete confirm should focus Cancel',
      )
      await view.click(confirmCancelBtn)
      assert.equal(
        requests.filter((r) => r.method === 'DELETE').length,
        0,
        'canceling must send zero DELETE requests',
      )
      assert.ok(view.text().includes(item.content))
      assert.equal(view.buttonsByText('确认删除').length, 0)
      assert.equal(
        view.focusedElement(),
        deleteTrigger,
        'canceling memory delete confirm should restore focus to delete trigger',
      )

      await view.click(deleteTrigger)
      await view.clickButton('确认删除')
      assert.deepEqual(
        requests.filter((r) => r.method === 'DELETE'),
        [
          {
            url: '/api/workspaces/ws_hz/memories/mem_001',
            method: 'DELETE',
            body: undefined,
          },
        ],
      )
      assert.ok(!view.text().includes(item.content))
    } finally {
      view.unmount()
    }
  })

  it('switches inline confirmation cleanly between memories without deleting either', async () => {
    const first = makeMemory({ id: 'mem_1', content: '第一条记忆' })
    const second = makeMemory({ id: 'mem_2', content: '第二条记忆' })
    const deleteCalls: string[] = []
    globalThis.fetch = (async (input, init) => {
      const method = init?.method ?? 'GET'
      if (method === 'GET') return jsonResponse([first, second])
      if (method === 'DELETE') {
        deleteCalls.push(String(input))
        return jsonResponse({ deleted: true })
      }
      throw new Error(`Unexpected ${method}`)
    }) as typeof fetch

    const WorkspaceMemoriesSection = await loadVueSfc(
      new URL('../src/WorkspaceMemoriesSection.vue', import.meta.url),
    )
    const view = await mountVueSfc(WorkspaceMemoriesSection, {
      workspaceId: 'ws_hz',
    })

    try {
      const triggers = view.findAll(
        (el) =>
          el.tagName === 'button' && el.props['aria-label'] === '删除记忆',
      )
      assert.equal(triggers.length, 2)
      await view.click(triggers[0])
      assert.equal(view.buttonsByText('确认删除').length, 1)
      await view.click(triggers[1])
      assert.equal(view.buttonsByText('确认删除').length, 1)
      assert.equal(deleteCalls.length, 0)
      await view.clickButton('取消')
      assert.equal(view.buttonsByText('确认删除').length, 0)
      assert.equal(deleteCalls.length, 0)
      assert.ok(
        view.text().includes('第一条记忆') &&
          view.text().includes('第二条记忆'),
      )
    } finally {
      view.unmount()
    }
  })
})
