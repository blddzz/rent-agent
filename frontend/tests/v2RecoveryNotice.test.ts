import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { describe, it } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createSSRApp, h, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'

import {
  applySessionEvent,
  applySessionSnapshot,
  createEmptySessionState,
} from '../src/v2/state'
import {
  formatToolStatusCardLabel,
  parseToolErrorDetails,
} from '../src/v2/toolDisplay'
import type {
  ApprovalView,
  InboxItemView,
  MessageView,
  SessionView,
  TaskView,
} from '../src/v2/types'

let vueHookRegistered = false
const componentCache = new Map<string, Component>()

async function loadVueComponent(relativePath: string): Promise<Component> {
  const filePath = fileURLToPath(new URL(relativePath, import.meta.url))
  const cached = componentCache.get(filePath)
  if (cached) return cached
  if (!vueHookRegistered) {
    vueHookRegistered = true
    registerHooks({
      load(url, context, nextLoad) {
        const parsed = new URL(url)
        if (parsed.protocol === 'file:' && parsed.pathname.endsWith('.vue')) {
          parsed.search = ''
          const filename = fileURLToPath(parsed)
          const source = readFileSync(filename, 'utf8')
          const { descriptor, errors } = parse(source, { filename })
          if (errors.length > 0) throw errors[0]
          const compiled = compileScript(descriptor, {
            id: `v2-recovery-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
            inlineTemplate: true,
          })
          const js = stripTypeScriptTypes(compiled.content, {
            mode: 'transform',
          })
          return { format: 'module', source: js, shortCircuit: true }
        }
        return nextLoad(url, context)
      },
    })
  }
  const mod = (await import(pathToFileURL(filePath).href)) as {
    default: Component
  }
  componentCache.set(filePath, mod.default)
  return mod.default
}

function stripTags(html: string): string {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
}

async function renderComponent(
  relativePath: string,
  props: Record<string, unknown>,
): Promise<{ html: string; visibleText: string }> {
  const component = await loadVueComponent(relativePath)
  const app = createSSRApp({
    render() {
      return h(component, props)
    },
  })
  const html = await renderToString(app)
  return { html, visibleText: stripTags(html) }
}

const makeApproval = (overrides?: Partial<ApprovalView>): ApprovalView => ({
  id: 'approval_int_1',
  session_id: 'sess_1',
  workspace_id: 'default',
  task_id: 'task_1',
  tool_call_id: 'call_w1',
  tool_name: 'update_workspace_preferences',
  title: '修改长期找房预算',
  summary: '预算改为 4000',
  arguments: {},
  preview: {
    before: { max_monthly_rent_cny: 4500 },
    after: { max_monthly_rent_cny: 4000 },
  },
  status: 'interrupted',
  result: {
    status: 'interrupted',
    error_code: 'process_interrupted',
    needs_workspace_check: true,
    message:
      '服务重启导致写入执行中断，请核对工作区当前记录；系统不会自动重放。',
    boot_id: 'boot_secret_leak_check',
  },
  trigger_message_id: 2,
  created_at: '2026-12-16T04:00:00.000000Z',
  resolved_at: '2026-12-16T04:01:00.000000Z',
  ...overrides,
})

const makeInboxItem = (overrides?: Partial<InboxItemView>): InboxItemView => ({
  id: 1,
  session_id: 'sess_1',
  task_id: 'task_1',
  client_request_id: 'steer_1',
  text: '先别保存第二套，只看滨江',
  status: 'cancelled',
  consumed_message_id: null,
  created_at: '2026-12-16T04:00:10.000000Z',
  consumed_at: null,
  ...overrides,
})

const makeInterruptedToolMessage = (toolCallId = 'call_r1'): MessageView => ({
  id: 5,
  session_id: 'sess_1',
  task_id: 'task_1',
  role: 'tool_result',
  kind: 'tool_result',
  content: [
    {
      type: 'tool_result',
      tool_call_id: toolCallId,
      name: 'search_listings',
      content: '服务重启导致该调用中断，请核对工作区当前记录。',
      is_error: true,
    },
  ],
  details: {
    status: 'interrupted',
    error_code: 'process_interrupted',
    needs_workspace_check: true,
    tool_call_id: toolCallId,
    tool_name: 'search_listings',
    message: '服务重启导致查询中断，请核对工作区当前记录。',
    is_error: true,
  },
  attachments: [],
  usage: null,
  stop_reason: null,
  truncated: false,
  created_at: '2026-12-16T04:01:00.000000Z',
})

describe('V2ApprovalCard interrupted state', () => {
  it('shows workspace-check warning banner without action buttons or boot_id leak', async () => {
    const cases: ApprovalView[] = [
      makeApproval(),
      makeApproval({
        id: 'approval_save_int',
        tool_name: 'save_external_candidate',
        title: '批量保存平台房源',
        preview: {
          items: [
            {
              snapshot_id: 'snap_1',
              title: '滨江一居',
              monthly_rent_cny: 3600,
              city: '杭州',
              source_name: '示例平台',
            },
          ],
        },
        result: {
          status: 'interrupted',
          message: '服务重启导致保存中断，请核对候选房源。',
          needs_workspace_check: true,
        },
      }),
      makeApproval({
        id: 'approval_import_int',
        tool_name: 'import_listing',
        title: '导入候选房源',
        preview: {
          source_text: '滨江一居 3600 元/月',
          extracted: {
            title: '滨江一居',
            city: '杭州',
            monthly_rent_cny: 3600,
          },
        },
      }),
      makeApproval({
        id: 'approval_view_int',
        tool_name: 'manage_viewing',
        title: '新建看房预约',
        preview: {
          operation_label: '新建',
          listing_title: '滨江一居',
          time_impact: '拟新增周六看房',
        },
      }),
    ]

    for (const card of cases) {
      const { html, visibleText } = await renderComponent(
        '../src/v2/V2ApprovalCard.vue',
        { card, actionable: true, busy: false },
      )
      assert.match(html, /data-approval-status="interrupted"/)
      assert.match(html, /data-approval-interrupted-notice="true"/)
      assert.ok(visibleText.includes('执行中断'), card.id)
      assert.ok(visibleText.includes('核对工作区'), card.id)
      assert.ok(visibleText.includes('不会自动重放'), card.id)
      assert.ok(!visibleText.includes('批准本项'), card.id)
      assert.ok(!visibleText.includes('拒绝'), card.id)
      assert.ok(!html.includes('boot_secret_leak_check'), card.id)
    }
  })
})

describe('V2RecoveryNotice', () => {
  it('renders nothing when there are no interrupted items or cancelled inbox messages', async () => {
    const { html, visibleText } = await renderComponent(
      '../src/v2/V2RecoveryNotice.vue',
      {
        approvals: [makeApproval({ status: 'completed' })],
        inboxItems: [makeInboxItem({ status: 'consumed' })],
        interruptedTask: null,
        messages: [],
      },
    )
    assert.equal(visibleText, '')
    assert.ok(!html.includes('data-recovery-notice'))
  })

  it('displays interrupted task, approvals, tool calls (deduplicated), and cancelled inbox original text', async () => {
    const { html, visibleText } = await renderComponent(
      '../src/v2/V2RecoveryNotice.vue',
      {
        approvals: [makeApproval()],
        inboxItems: [makeInboxItem()],
        interruptedTask: {
          taskId: 'task_1',
          status: 'interrupted',
          code: 'process_interrupted',
          message: '服务重启导致任务中断，请核对工作区当前记录后再继续。',
        },
        messages: [
          makeInterruptedToolMessage('call_w1'), // duplicates approval call_w1 -> must not duplicate row
          makeInterruptedToolMessage('call_r1'),
        ],
        showWorkspaceLinks: true,
      },
    )
    assert.match(html, /data-recovery-notice="true"/)
    assert.ok(visibleText.includes('核对工作区'))
    assert.ok(visibleText.includes('不会自动重放'))
    assert.ok(visibleText.includes('修改长期找房预算'))
    assert.ok(visibleText.includes('先别保存第二套，只看滨江'))
    assert.ok(visibleText.includes('已取消'))
    assert.ok(visibleText.includes('call_r1'))
    assert.ok(!html.includes('boot_secret_leak_check'))
    assert.equal(
      (html.match(/data-recovery-tool-call="call_w1"/g) ?? []).length,
      0,
    )
    assert.equal(
      (html.match(/data-recovery-tool-call="call_r1"/g) ?? []).length,
      1,
    )
    assert.ok(visibleText.includes('查看候选房源'))
    assert.ok(visibleText.includes('查看看房日程'))
    assert.ok(visibleText.includes('核对长期条件'))
  })

  it('does not mislabel explicit-stop cancelled inbox items as crash recovery', async () => {
    const stoppedOnly = await renderComponent(
      '../src/v2/V2RecoveryNotice.vue',
      {
        approvals: [],
        inboxItems: [
          makeInboxItem({
            id: 10,
            task_id: 'task_stopped',
            text: '用户手动停止时取消的引导',
            status: 'cancelled',
            consumed_at: '2026-12-16T04:01:00.000000Z',
          }),
        ],
        interruptedTask: null,
        messages: [],
      },
    )
    assert.equal(stoppedOnly.visibleText, '')
    assert.ok(!stoppedOnly.html.includes('data-recovery-notice'))

    // Even when latest task is interrupted, an inbox item cancelled earlier by explicit stop (consumed_at set) is excluded.
    const mixed = await renderComponent('../src/v2/V2RecoveryNotice.vue', {
      approvals: [],
      inboxItems: [
        makeInboxItem({
          id: 11,
          task_id: 'task_1',
          text: '手动停止取消的引导',
          status: 'cancelled',
          consumed_at: '2026-12-16T04:00:30.000000Z',
        }),
        makeInboxItem({
          id: 12,
          task_id: 'task_1',
          text: '崩溃取消的引导',
          status: 'cancelled',
          consumed_at: null,
        }),
        makeInboxItem({
          id: 13,
          task_id: 'task_stopped_2',
          text: '后续停止任务的引导',
          status: 'cancelled',
          consumed_at: null,
        }),
      ],
      interruptedTask: {
        taskId: 'task_1',
        status: 'interrupted',
        code: 'process_interrupted',
        message: '任务中断',
      },
      messages: [],
      showWorkspaceLinks: true,
    })
    assert.ok(mixed.visibleText.includes('崩溃取消的引导'))
    assert.ok(!mixed.visibleText.includes('手动停止取消的引导'))
    assert.ok(!mixed.visibleText.includes('后续停止任务的引导'))
  })

  it('suppresses duplicate cancelled inbox text when rendered alongside external inbox status', async () => {
    const { html, visibleText } = await renderComponent(
      '../src/v2/V2RecoveryNotice.vue',
      {
        approvals: [],
        inboxItems: [
          makeInboxItem({
            id: 21,
            task_id: 'task_1',
            text: '不要重复展示这句原文',
            status: 'cancelled',
            consumed_at: null,
          }),
        ],
        interruptedTask: {
          taskId: 'task_1',
          status: 'interrupted',
          code: 'process_interrupted',
          message: '任务中断，请核对工作区',
        },
        messages: [],
        showInboxText: false,
        showWorkspaceLinks: true,
      },
    )
    assert.match(html, /data-recovery-inbox-summary="true"/)
    assert.ok(visibleText.includes('已取消 · 未执行'))
    assert.ok(visibleText.includes('1 条'))
    assert.ok(visibleText.includes('中途引导处理状态'))
    assert.ok(!visibleText.includes('不要重复展示这句原文'))
  })

  it('does not falsely report already-committed tool results or settled approvals and scopes dedup by task', async () => {
    const { html, visibleText } = await renderComponent(
      '../src/v2/V2RecoveryNotice.vue',
      {
        approvals: [
          makeApproval({
            id: 'appr_done',
            task_id: 'task_1',
            tool_call_id: 'call_done',
            status: 'completed',
          }),
          makeApproval({
            id: 'appr_int_t1',
            task_id: 'task_1',
            tool_call_id: 'call_shared',
            title: '任务一中断审批',
            status: 'interrupted',
          }),
        ],
        inboxItems: [],
        interruptedTask: null,
        messages: [
          makeInterruptedToolMessage('call_done'),
          {
            ...makeInterruptedToolMessage('call_ok'),
            id: 6,
            details: {
              status: 'completed',
              tool_call_id: 'call_ok',
              tool_name: 'write_note',
              is_error: false,
            },
          },
          {
            ...makeInterruptedToolMessage('call_shared'),
            id: 7,
            task_id: 'task_2',
          },
        ],
      },
    )
    assert.ok(!html.includes('data-recovery-tool-call="call_done"'))
    assert.ok(!html.includes('data-recovery-tool-call="call_ok"'))
    assert.ok(visibleText.includes('任务一中断审批'))
    assert.equal(
      (html.match(/data-recovery-tool-call="call_shared"/g) ?? []).length,
      1,
    )
  })
})

describe('v2 recovery state snapshot and toolDisplay labels', () => {
  const makeSnapshot = (overrides?: Partial<SessionView>): SessionView => ({
    session: {
      id: 'sess_1',
      workspace_id: 'default',
      title: '恢复会话',
      archived: false,
      history_generation: 0,
      compaction_count: 0,
      created_at: '2026-12-16T04:00:00.000000Z',
      updated_at: '2026-12-16T04:00:00.000000Z',
    },
    messages: [],
    has_more: false,
    next_before_message_id: null,
    active_task: null,
    last_interrupted_task: null,
    pending_approval: null,
    approval_history: [],
    inbox_items: [],
    compaction_summary: null,
    context_metrics: {
      context_tokens: 128000,
      output_tokens: 4096,
      input_budget_tokens: 123904,
      latest_input_tokens: null,
      latest_output_tokens: null,
      latest_total_tokens: null,
      total_usage: null,
      compaction_usage: null,
      compaction_count: 0,
    },
    history_generation: 0,
    event_cursor: { buffer_instance_id: 'buf_1', seq: 0 },
    model_configured: true,
    model_config_hint: null,
    ...overrides,
  })

  it('hydrates lastTaskError from snapshot last_interrupted_task and clears it for newer/active tasks', () => {
    const interrupted = {
      id: 'task_int_1',
      status: 'interrupted' as const,
      error_code: 'process_interrupted',
      error_message: '服务重启导致任务中断，请核对工作区当前记录后再继续。',
      updated_at: '2026-12-16T04:01:00.000000Z',
    }
    const replaced = applySessionSnapshot(
      createEmptySessionState(),
      makeSnapshot({ last_interrupted_task: interrupted }),
      'replace',
    )
    assert.deepEqual(replaced.lastTaskError, {
      taskId: 'task_int_1',
      status: 'interrupted',
      code: 'process_interrupted',
      message: '服务重启导致任务中断，请核对工作区当前记录后再继续。',
    })
    assert.ok(replaced.terminalTaskIds.includes('task_int_1'))

    // Stale running event for the interrupted task cannot resurrect it.
    const staleEvent = applySessionEvent(replaced, {
      event_id: 'buf_1:1',
      buffer_instance_id: 'buf_1',
      seq: 1,
      session_id: 'sess_1',
      history_generation: 0,
      type: 'task.updated',
      payload: {
        task: {
          id: 'task_int_1',
          session_id: 'sess_1',
          client_request_id: 'req_1',
          history_generation: 0,
          status: 'running',
          step_count: 0,
          stop_requested: false,
          error_code: null,
          error_message: null,
          created_at: '2026-12-16T04:00:00.000000Z',
          updated_at: '2026-12-16T04:00:00.000000Z',
        } satisfies TaskView,
      },
    }).state
    assert.equal(staleEvent.activeTask, null)

    // Resync with explicit null clears stale interrupted notice.
    const cleared = applySessionSnapshot(
      replaced,
      makeSnapshot({ last_interrupted_task: null }),
      'resync',
    )
    assert.equal(cleared.lastTaskError, null)

    // Resync from null hydrates interrupted task.
    const resynced = applySessionSnapshot(
      cleared,
      makeSnapshot({ last_interrupted_task: interrupted }),
      'resync',
    )
    assert.equal(resynced.lastTaskError?.taskId, 'task_int_1')

    // Active task always takes precedence over last_interrupted_task.
    const withActive = applySessionSnapshot(
      resynced,
      makeSnapshot({
        active_task: {
          id: 'task_live',
          session_id: 'sess_1',
          client_request_id: 'req_live',
          history_generation: 0,
          status: 'running',
          step_count: 0,
          stop_requested: false,
          error_code: null,
          error_message: null,
          created_at: '2026-12-16T04:02:00.000000Z',
          updated_at: '2026-12-16T04:02:00.000000Z',
        },
        last_interrupted_task: interrupted,
      }),
      'resync',
    )
    assert.equal(withActive.lastTaskError, null)

    // Resync with explicit null preserves same-session failed error.
    const failedState = {
      ...cleared,
      lastTaskError: {
        taskId: 'task_fail',
        status: 'failed' as const,
        code: 'model_error',
        message: '模型出错',
      },
    }
    const afterFailedResync = applySessionSnapshot(
      failedState,
      makeSnapshot({ last_interrupted_task: null }),
      'resync',
    )
    assert.equal(afterFailedResync.lastTaskError?.message, '模型出错')
  })

  it('formats interrupted tool status cards distinctly from failures', () => {
    assert.equal(formatToolStatusCardLabel('interrupted'), '执行中断（需核对）')
    const parsed = parseToolErrorDetails(
      { status: 'interrupted', error_code: 'process_interrupted' },
      'write_note',
    )
    assert.ok(parsed)
    assert.equal(parsed.status, 'interrupted')
    assert.equal(parsed.errorCode, 'process_interrupted')
    assert.ok(parsed.message.includes('不会自动重放'))
    assert.ok(parsed.message.includes('核对工作区'))
  })
})
