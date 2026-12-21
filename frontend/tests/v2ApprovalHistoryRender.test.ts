import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import {
  baseParse,
  NodeTypes,
  type ElementNode,
  type RootNode,
} from '@vue/compiler-dom'
import { parse } from '@vue/compiler-sfc'
import vue from '@vitejs/plugin-vue'
import { compile, createSSRApp, defineComponent } from 'vue'
import { renderToString } from 'vue/server-renderer'
import { createServer, type ViteDevServer } from 'vite'
import { independentApprovalHistory } from '../src/v2/approvalHistory'
import type { ApprovalView } from '../src/v2/types.ts'

// Render the actual viewport template, including its conditional branches. The
// app's network and lifecycle setup are outside this rendering boundary.
function viewport(node: RootNode | ElementNode): ElementNode | undefined {
  for (const child of node.children) {
    if (child.type !== NodeTypes.ELEMENT) continue
    if (
      child.props.some(
        (prop) =>
          prop.type === NodeTypes.ATTRIBUTE &&
          prop.name === 'class' &&
          prop.value?.content === 'agent-viewport',
      )
    )
      return child
    const found = viewport(child)
    if (found) return found
  }
}

const source = readFileSync(
  new URL('../src/v2/V2App.vue', import.meta.url),
  'utf8',
)
const template = parse(source).descriptor.template
assert.ok(template)
const element = viewport(baseParse(template.content))
assert.ok(element)
const render = compile(element.loc.source)
const inert = defineComponent({ render: () => null })
let server: ViteDevServer
let approvalCard: ReturnType<typeof defineComponent>

before(async () => {
  server = await createServer({
    configFile: false,
    plugins: [vue()],
    server: { middlewareMode: true, hmr: false, watch: null },
    appType: 'custom',
    logLevel: 'error',
  })
  approvalCard = (await server.ssrLoadModule('/src/v2/V2ApprovalCard.vue'))
    .default
})
after(async () => server?.close())

const card: ApprovalView = {
  id: 'approval-1',
  session_id: 'session',
  workspace_id: 'workspace',
  task_id: 'task',
  tool_call_id: 'call',
  tool_name: 'save_external_candidate',
  title: '保存所选房源',
  summary: '部分保存',
  arguments: {},
  preview: null,
  status: 'completed',
  result: {
    status: 'completed',
    outcome: 'partial_success',
    items: [
      {
        snapshot_id: 'a'.repeat(64),
        title: '已保存房源',
        status: 'saved',
        listing_id: 'a',
      },
      {
        snapshot_id: 'b'.repeat(64),
        title: '失败房源',
        status: 'failed',
        reason: '校验失败',
      },
    ],
  },
  trigger_message_id: 1,
  created_at: '2026-01-01T00:00:00Z',
  resolved_at: '2026-01-01T00:01:00Z',
}

async function renderViewport(
  approvals: ApprovalView[],
  timeline: Array<ApprovalView | { id: number; role: 'user' }> = [],
) {
  const inlineIds = new Set(
    timeline.flatMap((item) => ('role' in item ? [] : [item.id])),
  )
  const app = createSSRApp({
    render,
    data: () => ({
      controllerLoading: false,
      activeWorkspace: { id: 'workspace' },
      activeSession: { id: 'session' },
      timeline,
      toolProgressList: [],
      tempMessageList: [],
      settledApprovals: independentApprovalHistory(approvals, inlineIds),
      controllerState: { hasMore: false, pendingApproval: null },
      isTaskActive: false,
      controllerSending: false,
      handleVerifyWorkspace: () => {},
      handleInitiatePlatformSave: () => {},
      workspaceCriteriaLabel: '杭州',
      quickStarters: [{ title: '找房', prompt: '帮我找房' }],
      canCompose: true,
    }),
    components: {
      Sparkles: inert,
      FolderKanban: inert,
      Loader2: inert,
      Wrench: inert,
      Plus: inert,
      MessageSquarePlus: inert,
      MarkdownMessage: inert,
      V2RecoveryNotice: inert,
      V2MessageItem: inert,
      V2ToolProgressCard: inert,
      V2ApprovalCard: approvalCard,
    },
  })
  return renderToString(app)
}

test('an empty session retains its welcome and exposes independent approval history', async () => {
  const html = await renderViewport([card])
  assert.match(html, /开始这一轮 V2 对话/)
  assert.match(html, /独立审批历史（1）/)
  assert.match(html, /保存所选房源/)
  assert.match(html, /部分成功/)
  assert.match(html, /已保存房源/)
  assert.match(html, /失败房源/)
  assert.match(html, /has-approval-history/)
  assert.equal((html.match(/data-approval-id="approval-1"/g) ?? []).length, 1)
  assert.doesNotMatch(html, /<button[^>]*>\s*(批准|拒绝)/)
})

test('an empty session without records keeps the welcome without an empty history', async () => {
  const html = await renderViewport([])
  assert.match(html, /开始这一轮 V2 对话/)
  assert.match(html, /帮我找房/)
  assert.doesNotMatch(html, /独立审批历史/)
  assert.doesNotMatch(html, /has-approval-history/)
})

test('an approval shown in the timeline is not repeated in independent history', async () => {
  const independent = {
    ...card,
    id: 'approval-2',
    title: '独立记录',
    trigger_message_id: null,
  }
  const pending = { ...card, id: 'pending', status: 'pending' as const }
  const html = await renderViewport(
    [card, independent, pending],
    [{ id: 1, role: 'user' }, card],
  )
  assert.match(html, /独立审批历史（1）/)
  assert.equal((html.match(/data-approval-id="approval-1"/g) ?? []).length, 1)
  assert.equal((html.match(/data-approval-id="approval-2"/g) ?? []).length, 1)
  assert.doesNotMatch(html, /data-approval-id="pending"/)
})
