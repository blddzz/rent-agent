import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { ApiError } from '../src/http'
import {
  AGENT_CONTEXT_PRESETS,
  computeCompactionPreview,
  fetchAgentConfig,
  formatAgentMode,
  formatCompactTokenLimit,
  formatExactTokenCount,
  formatModelProvider,
  groupBuiltinTools,
  resetAgentConfig,
  updateAgentConfig,
  validateAgentBudgetInput,
  type AgentConfig,
  type BuiltinToolInfo,
} from '../src/integrations'

describe('integrations.ts builtin tool panel helpers', () => {
  it('groups viewing tools under 看房日程管理 in category order and preserves backend metadata directly', () => {
    const tools: BuiltinToolInfo[] = [
      {
        name: 'record_workspace_memory',
        label: '记录决策记忆',
        category: 'workspace',
        description: '记录长期决策记忆。',
        read_only: false,
      },
      {
        name: 'list_viewings',
        label: '查看工作区看房安排',
        category: 'viewing',
        description:
          '读取当前工作区全部已确认看房预约、待确认看房草稿及候选房源的在租状态。没有来源记录时在租状态未知。',
        read_only: true,
      },
      {
        name: 'draft_reschedule',
        label: '拟定预约改期',
        category: 'viewing',
        description:
          '拟定改期。先按预约编号，再按房源引用，均省略则用最近确认的预约。',
        read_only: false,
      },
      {
        name: 'search_listings',
        label: '筛选候选房源',
        category: 'search',
        description: '按硬条件筛选候选房源。',
        read_only: true,
      },
      {
        name: 'custom_probe',
        label: '自定义探测',
        category: 'diagnostics',
        description: '扩展分类工具。',
        read_only: true,
      },
    ]

    const groups = groupBuiltinTools(tools)
    assert.deepEqual(
      groups.map((group) => group.category),
      ['search', 'viewing', 'workspace', 'diagnostics'],
    )

    const viewingGroup = groups.find((group) => group.category === 'viewing')
    assert.ok(viewingGroup)
    assert.equal(viewingGroup.label, '看房日程管理')
    assert.deepEqual(viewingGroup.items, [
      {
        name: 'list_viewings',
        label: '查看工作区看房安排',
        category: 'viewing',
        description:
          '读取当前工作区全部已确认看房预约、待确认看房草稿及候选房源的在租状态。没有来源记录时在租状态未知。',
        read_only: true,
      },
      {
        name: 'draft_reschedule',
        label: '拟定预约改期',
        category: 'viewing',
        description:
          '拟定改期。先按预约编号，再按房源引用，均省略则用最近确认的预约。',
        read_only: false,
      },
    ])

    const diagnosticsGroup = groups.find(
      (group) => group.category === 'diagnostics',
    )
    assert.equal(diagnosticsGroup?.label, 'diagnostics')
  })
})

describe('integrations.ts agent config presets and formatters', () => {
  it('exposes the five standard context budget presets in ascending order', () => {
    assert.deepEqual(AGENT_CONTEXT_PRESETS, [
      { label: '32K', tokens: 32_000 },
      { label: '64K', tokens: 64_000 },
      { label: '128K', tokens: 128_000 },
      { label: '200K', tokens: 200_000 },
      { label: '1M', tokens: 1_000_000 },
    ])
  })

  it('formats agent mode, model provider, compact token limit, and token count', () => {
    assert.equal(formatAgentMode('model'), '真实模型')
    assert.equal(formatAgentMode('demo'), '演示回放')
    assert.equal(formatAgentMode('  MODEL '), '真实模型')
    assert.equal(formatAgentMode('custom'), 'custom')
    assert.equal(formatAgentMode(''), '未知模式')

    assert.equal(formatModelProvider('responses'), 'OpenAI Responses')
    assert.equal(formatModelProvider('openai'), 'OpenAI Chat')
    assert.equal(formatModelProvider('anthropic'), 'Anthropic')
    assert.equal(formatModelProvider('custom-api'), 'custom-api')
    assert.equal(formatModelProvider(''), '未知协议')

    assert.equal(formatCompactTokenLimit(32_000), '32K')
    assert.equal(formatCompactTokenLimit(64_000), '64K')
    assert.equal(formatCompactTokenLimit(128_000), '128K')
    assert.equal(formatCompactTokenLimit(200_000), '200K')
    assert.equal(formatCompactTokenLimit(1_000_000), '1M')
    assert.equal(formatCompactTokenLimit(6_500), '6.5K')
    assert.equal(formatCompactTokenLimit(16_384), '16,384')
    assert.equal(formatCompactTokenLimit(120), '120')
    assert.equal(formatCompactTokenLimit(-10), '0')

    assert.equal(formatExactTokenCount(32_000), '32,000')
    assert.equal(formatExactTokenCount(Number.NaN), '—')
  })
})

describe('integrations.ts validateAgentBudgetInput', () => {
  it('enforces context_tokens bounds (6500..1000000) and output_tokens bounds (120..16384)', () => {
    assert.equal(validateAgentBudgetInput(6499, 1200).valid, false)
    assert.ok(validateAgentBudgetInput(6499, 1200).contextError)
    assert.equal(validateAgentBudgetInput(6499, 1200).outputError, null)

    assert.equal(validateAgentBudgetInput(6500, 1200).valid, true)
    assert.equal(validateAgentBudgetInput(1_000_000, 1200).valid, true)

    assert.equal(validateAgentBudgetInput(1_000_001, 1200).valid, false)
    assert.ok(validateAgentBudgetInput(1_000_001, 1200).contextError)

    assert.equal(validateAgentBudgetInput(32_000, 119).valid, false)
    assert.ok(validateAgentBudgetInput(32_000, 119).outputError)
    assert.equal(validateAgentBudgetInput(32_000, 119).contextError, null)

    assert.equal(validateAgentBudgetInput(32_000, 120).valid, true)
    assert.equal(validateAgentBudgetInput(32_000, 16_384).valid, true)

    assert.equal(validateAgentBudgetInput(32_000, 16_385).valid, false)
    assert.ok(validateAgentBudgetInput(32_000, 16_385).outputError)
  })

  it('rejects non-integer, NaN, empty, and malformed inputs', () => {
    for (const bad of [
      Number.NaN,
      Number.POSITIVE_INFINITY,
      32_000.5,
      '32000.5',
      '',
      '   ',
      '32K',
      null,
      undefined,
    ]) {
      const ctxRes = validateAgentBudgetInput(bad, 1200)
      assert.equal(ctxRes.valid, false)
      assert.ok(ctxRes.contextError)

      const outRes = validateAgentBudgetInput(32_000, bad)
      assert.equal(outRes.valid, false)
      assert.ok(outRes.outputError)
    }

    // String integers from <input type="number"> are accepted
    const fromStrings = validateAgentBudgetInput('64000', '2048')
    assert.equal(fromStrings.valid, true)
    assert.equal(fromStrings.contextTokens, 64_000)
    assert.equal(fromStrings.outputTokens, 2_048)
  })

  it('enforces joint input budget constraint (context_tokens - output_tokens >= 5300)', () => {
    const passMin = validateAgentBudgetInput(6500, 1200)
    assert.equal(passMin.valid, true)
    assert.equal(passMin.formError, null)

    const failMin = validateAgentBudgetInput(6500, 1201)
    assert.equal(failMin.valid, false)
    assert.equal(failMin.contextError, null)
    assert.equal(failMin.outputError, null)
    assert.ok(failMin.formError?.includes('5,300'))

    const failMaxOutput = validateAgentBudgetInput(20_000, 16_384)
    assert.equal(failMaxOutput.valid, false)
    assert.equal(failMaxOutput.contextError, null)
    assert.equal(failMaxOutput.outputError, null)
    assert.ok(failMaxOutput.formError?.includes('5,300'))

    const passMaxOutput = validateAgentBudgetInput(21_684, 16_384)
    assert.equal(passMaxOutput.valid, true)
    assert.equal(passMaxOutput.formError, null)
  })
})

describe('integrations.ts computeCompactionPreview', () => {
  it('matches backend integer floor division for ADR-0004 85% -> 55% hysteresis compaction', () => {
    const defaultPreview = computeCompactionPreview(32_000, 1_200)
    assert.deepEqual(defaultPreview, {
      inputBudgetTokens: 30_800,
      triggerTokens: Math.floor((30_800 * 85) / 100), // 26180
      targetTokens: Math.floor((30_800 * 55) / 100), // 16940
      highWatermarkPercent: 85,
      lowWatermarkPercent: 55,
      minRecentTurns: 4,
    })
    assert.equal(defaultPreview.triggerTokens, 26_180)
    assert.equal(defaultPreview.targetTokens, 16_940)

    // Non-divisible input budget verifies floor division (matching Python // 100)
    const oddBudgetPreview = computeCompactionPreview(6_501, 1_200)
    // 5301 * 85 / 100 = 4505.85 -> 4505; 5301 * 55 / 100 = 2915.55 -> 2915
    assert.equal(oddBudgetPreview.inputBudgetTokens, 5_301)
    assert.equal(oddBudgetPreview.triggerTokens, 4_505)
    assert.equal(oddBudgetPreview.targetTokens, 2_915)

    // Large 1M context window
    const largePreview = computeCompactionPreview(1_000_000, 16_384)
    // 983616 * 85 // 100 = 836073; 983616 * 55 // 100 = 540988
    assert.equal(largePreview.inputBudgetTokens, 983_616)
    assert.equal(largePreview.triggerTokens, 836_073)
    assert.equal(largePreview.targetTokens, 540_988)
  })
})

describe('integrations.ts agent config API helpers', () => {
  const sampleConfig: AgentConfig = {
    mode: 'model',
    model_provider: 'responses',
    model_name: 'gpt-5.4',
    context_tokens: 64_000,
    output_tokens: 2_048,
    input_budget_tokens: 61_952,
    default_context_tokens: 32_000,
    default_output_tokens: 1_200,
    source: 'override',
    updated_at: '2026-12-11T06:00:00Z',
    compaction_high_watermark_percent: 85,
    compaction_low_watermark_percent: 55,
    compaction_min_recent_turns: 4,
    compaction_trigger_tokens: 52_659,
    compaction_target_tokens: 34_073,
    min_context_tokens: 6_500,
    max_context_tokens: 1_000_000,
    min_output_tokens: 120,
    max_output_tokens: 16_384,
    min_input_budget_tokens: 5_300,
  }

  it('calls GET/PUT/DELETE /api/system/agent-config and surfaces 422 Chinese detail', async () => {
    const originalFetch = globalThis.fetch
    const calls: Array<{ input: unknown; init?: RequestInit }> = []

    globalThis.fetch = async (input, init) => {
      calls.push({ input, init })
      if (
        init?.method === 'PUT' &&
        init.body === '{"context_tokens":6500,"output_tokens":1201}'
      ) {
        return new Response(
          JSON.stringify({
            detail: [
              {
                type: 'input_budget_too_small',
                loc: ['body'],
                msg: '输入预算（上下文预算减去回复输出预留）至少需要 5300 Token。',
              },
            ],
          }),
          { status: 422, headers: { 'Content-Type': 'application/json' } },
        )
      }
      return new Response(JSON.stringify(sampleConfig), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    }

    try {
      const fetched = await fetchAgentConfig()
      assert.deepEqual(fetched, sampleConfig)
      assert.equal(calls[0]?.input, '/api/system/agent-config')
      assert.equal(calls[0]?.init?.cache, 'no-store')

      const updated = await updateAgentConfig({
        context_tokens: 64_000,
        output_tokens: 2_048,
      })
      assert.deepEqual(updated, sampleConfig)
      assert.equal(calls[1]?.init?.method, 'PUT')
      assert.equal(
        calls[1]?.init?.body,
        JSON.stringify({ context_tokens: 64_000, output_tokens: 2_048 }),
      )

      const reset = await resetAgentConfig()
      assert.deepEqual(reset, sampleConfig)
      assert.equal(calls[2]?.init?.method, 'DELETE')

      await assert.rejects(
        () =>
          updateAgentConfig({ context_tokens: 6_500, output_tokens: 1_201 }),
        (cause: unknown) => {
          assert.ok(cause instanceof ApiError)
          assert.equal(cause.status, 422)
          assert.equal(
            cause.message,
            '输入预算（上下文预算减去回复输出预留）至少需要 5300 Token。',
          )
          return true
        },
      )
    } finally {
      globalThis.fetch = originalFetch
    }
  })
})
