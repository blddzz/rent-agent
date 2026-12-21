// Run with node tests/approvalSurface.mjs and a local Playwright installation.
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { createServer } from 'vite'

const { chromium } = createRequire(import.meta.url)(
  process.env.RENT_QA_PLAYWRIGHT || 'playwright',
)
const action = {
  id: 'save',
  session_id: 's',
  workspace_id: 'default',
  tool: 'save_listing',
  title: '保存西兴里开间',
  summary: '保存到候选房源',
  status: 'pending',
  preview: {},
}
const turn = {
  metrics: {},
  id: 1,
  text: '保存西兴里开间后约看，同时安排本地一居',
  reply: '请先确认保存。',
  trace: {
    tool: action.tool,
    status: 'ok',
    arguments: {},
    result: { pending_action: action },
  },
}
const session = {
  id: 's',
  title: '看房安排',
  workspace_id: 'default',
  facts: {},
  turns: [turn],
  pending_action: action,
  task: { id: 'task', status: 'waiting_approval', pending_action_id: 'save' },
}
const server = await createServer({
  logLevel: 'error',
  server: { port: 0, hmr: false },
})
const browser = await chromium.launch({
  executablePath: process.env.RENT_QA_CHROMIUM,
})
try {
  await server.listen()
  let paged = false
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  })
  page.setDefaultTimeout(10000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.route('**/api/**', (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path.endsWith('/stream'))
      return route.fulfill({
        json: {
          matches: [],
          sources: [],
          pending_confirmation: [],
          errors: [],
          warnings: [],
        },
      })
    const json = path.endsWith('/sources')
      ? { sources: [] }
      : path.endsWith('/listings')
        ? { matches: [], incomplete: [] }
        : path.endsWith('/sessions/s')
          ? paged && !url.searchParams.has('before')
            ? { ...session, turns: [], before: 2 }
            : session
          : path.endsWith('/sessions')
            ? [{ id: 's', title: session.title }]
            : path.endsWith('/workspaces')
              ? [{ id: 'default', name: '杭州', city: '杭州' }]
              : []
    return route.fulfill({ json })
  })
  await page.goto(server.resolvedUrls.local[0] + '#agent', {
    waitUntil: 'domcontentloaded',
  })
  const chat = page.getByRole('region', { name: '聊天消息' })
  const inspector = page.getByRole('complementary', { name: '工作区检查器' })
  await inspector.getByText(action.title).waitFor()
  for (const name of ['批准执行', '拒绝']) {
    const button = page.getByRole('button', { name, exact: true })
    assert.equal(await button.count(), 1, name)
    assert.ok(await chat.getByRole('button', { name, exact: true }).isEnabled())
  }
  await inspector.getByRole('button', { name: '定位到审批卡' }).click()
  assert.ok(await chat.locator('[data-approval-id="save"]:focus').count())
  paged = true
  await page.setViewportSize({ width: 390, height: 664 })
  await page.reload({ waitUntil: 'domcontentloaded' })
  const approve = chat.getByRole('button', { name: '批准执行' })
  await approve.waitFor()
  await page.getByRole('button', { name: '切换工作区检查器' }).click()
  await inspector.getByRole('button', { name: '定位到审批卡' }).click()
  await inspector.waitFor({ state: 'hidden' })
  await chat.getByRole('button', { name: '读取更早消息' }).click()
  await chat.getByText(turn.reply).waitFor()
  assert.equal(await approve.count(), 1)
  assert.ok(await approve.isEnabled())
  assert.deepEqual(errors, [])
} finally {
  await browser.close()
  await server.close()
}
