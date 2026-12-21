import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { it } from 'node:test'
import { h } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'
import type { PendingAction } from '../src/agent'

// Compile the real approval card in this test process without a browser or dev server.
const hooks = registerHooks({
  load(url, context, next) {
    if (!url.endsWith('.vue')) return next(url, context)
    const { descriptor } = parse(readFileSync(new URL(url), 'utf8'), {
      filename: url,
    })
    const script = compileScript(descriptor, {
      id: 'approval',
      inlineTemplate: true,
    })
    return {
      format: 'module',
      shortCircuit: true,
      source: stripTypeScriptTypes(script.content),
    }
  },
})
const { default: Card } = await import('../src/AgentApprovalCard.vue')
const { default: History } = await import('../src/AgentApprovalHistory.vue')
hooks.deregister()

function save(selected: string[]): PendingAction {
  return {
    id: 'save',
    session_id: 's',
    workspace_id: 'w',
    tool: 'save_external_candidate',
    title: '保存平台房源',
    summary: '',
    preview: {},
    status: 'pending',
    created_at: '',
    save_options: ['A', 'B', 'C', 'D', 'E', 'F'].map((id) => ({
      id,
      title: id + '公寓',
      monthly_rent_cny: 3500,
      selected: selected.includes(id),
    })),
  }
}

function render(action: PendingAction, resolved?: PendingAction) {
  return renderToString(
    h(Card, {
      action,
      sessionId: 's',
      pendingAction: resolved ? null : action,
      resolvedActions: resolved ? { [action.id]: resolved } : {},
      approvalBusyById: {},
      approvalErrorById: {},
      busy: false,
    }),
  )
}

it('shows all six proposals in order with only the requested listings checked', async () => {
  const html = await render(save(['A', 'C']))
  assert.deepEqual(html.match(/[A-F]公寓/g), [
    'A公寓',
    'B公寓',
    'C公寓',
    'D公寓',
    'E公寓',
    'F公寓',
  ])
  const boxes = html.match(/<input[^>]*type="checkbox"[^>]*>/g) ?? []
  assert.deepEqual(
    boxes.map((box) => box.includes('checked')),
    [true, false, true, false, false, false],
  )
  assert.match(html, /批准保存（2 套）/)
  assert.match(html, /3500 元\/月/)
})

it('disables only approval when no listing is selected', async () => {
  const html = await render(save([]))
  const buttons = html.match(/<button[^>]*>/g)
  assert.ok(buttons && buttons.length === 2)
  assert.match(html, /批准保存（0 套）/)
  assert.match(buttons[0], /disabled/)
  assert.doesNotMatch(buttons[1], /disabled/)
})

it('keeps viewing approval available when the server sends an empty options list', async () => {
  const html = await render({
    ...save([]),
    tool: 'manage_viewing',
    save_options: [],
  })
  assert.match(html, /批准执行/)
  assert.doesNotMatch(html, /批准保存/)
})

it('shows actual selection read-only while verifying and after failure or success', async () => {
  const proposal = save(['A', 'B', 'C'])
  for (const status of ['verifying', 'failed', 'approved'] as const) {
    const html = await render(proposal, {
      ...save(['A', 'C']),
      status,
      result:
        status === 'failed' ? { message: '快照不完整，整批未保存' } : null,
    })
    assert.doesNotMatch(html, /<input|<button/)
    const text = html.replace(/<[^>]+>/g, '').replace(/\s/g, '')
    assert.match(
      text,
      /A公寓3500元\/月已勾选B公寓3500元\/月未选C公寓3500元\/月已勾选/,
    )
    if (status === 'failed') assert.match(text, /快照不完整，整批未保存/)
  }
})

it('retains the source and city without implying that every proposed listing will be saved', async () => {
  const html = await render({
    ...save(['A']),
    summary: '将 6 套平台房源保存到当前工作区候选列表',
    preview: {
      城市: '杭州',
      平台: '示例平台',
      房源列表: ['A公寓（3500 元/月）'],
      房源数量: 6,
    },
  })
  assert.match(html, /示例平台/)
  assert.match(html, /杭州/)
  assert.doesNotMatch(html, /将 6 套平台房源保存/)
  assert.equal(html.match(/A公寓/g)?.length, 1)
})

it('shows all eight decisions after rewind independently of loaded messages', async () => {
  const records: PendingAction[] = Array.from({ length: 8 }, (_, index) => ({
    ...save(['A', 'C']),
    id: String(index),
    status: 'approved',
    result: index >= 4 ? { undone: true } : {},
  }))
  records[0] = {
    ...records[0],
    tool: 'update_workspace_preferences',
    title: '修改找房条件',
    preview: { 月租上限: 5000 },
  }
  records[4] = {
    ...records[4],
    tool: 'record_workspace_memory',
    title: '记录决策记忆',
    preview: { 内容: '偏好阳台可晾晒', 类别: 'preference', 置顶: true },
    resolved_at: '2026-12-13T06:22:30Z',
  }
  const html = await renderToString(
    h(History, {
      sessionId: 's',
      workspaceId: 'w',
      records,
    }),
  )
  const text = html.replace(/<[^>]+>/g, '').replace(/\s/g, '')
  assert.match(text, /审批记录（8）/)
  assert.equal(text.match(/已批准·已撤销/g)?.length, 4)
  assert.equal(text.match(/已批准·已保留/g)?.length, 4)
  assert.match(text, /月租上限¥5,000\/月/)
  assert.match(text, /偏好阳台可晾晒/)
  assert.match(html, /<time datetime="2026-12-13T06:22:30Z"/)
  assert.match(
    text,
    /A公寓3500元\/月已勾选B公寓3500元\/月未选C公寓3500元\/月已勾选/,
  )
  assert.doesNotMatch(html, /<input|<button|<textarea/)
})

it('only lists completed decisions for the current workspace and session', async () => {
  const record = { ...save([]), status: 'rejected' as const }
  const html = await renderToString(
    h(History, {
      sessionId: 's',
      workspaceId: 'w',
      records: [
        record,
        { ...record, id: '2', session_id: 'other', title: '另一会话' },
        { ...record, id: '3', workspace_id: 'other', title: '另一工作区' },
        { ...record, id: '4', status: 'pending', title: '等待批准' },
        { ...record, id: '5', status: 'verifying', title: '正在核实' },
      ],
    }),
  )
  assert.match(html, /审批记录（1）/)
  assert.match(html, /已拒绝/)
  assert.doesNotMatch(html, /另一会话|另一工作区|等待批准|正在核实/)
})

it('只读审批记录按实际保存结果区分撤销、保留、来源更新与复用', async () => {
  const records: PendingAction[] = [
    {
      ...save(['A', 'B', 'C', 'D', 'E']),
      status: 'approved',
      result: {
        listings: ['A', 'B', 'C', 'D', 'E'].map((id) => ({
          id: 'saved-' + id,
          title: id + '公寓',
        })),
        created_listing_ids: ['saved-A', 'saved-B', 'saved-C'],
        existing_listing_ids: ['saved-D', 'saved-E'],
        updated_listing_ids: ['saved-D'],
        undone_listing_ids: ['saved-B', 'saved-C'],
        undone: false,
      },
    },
  ]
  const html = await renderToString(
    h(History, { sessionId: 's', workspaceId: 'w', records }),
  )
  const text = html.replace(/<[^>]+>/g, '').replace(/\s/g, '')
  assert.match(text, /已批准·部分撤销/)
  assert.match(
    text,
    /A公寓已保留B公寓已撤销保存C公寓已撤销保存D公寓复用已有房源，来源已更新E公寓仅复用已有房源/,
  )
  assert.doesNotMatch(html, /该变更未被回退撤销|<input|<button|<textarea/)
})
