import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import {
  createInitialProgressState,
  formatLiveDuration,
  liveStepKey,
  reduceStreamDeltaProgress,
  reduceTurnProgress,
  type TurnProgressState,
} from '../src/session/progress'

describe('session/progress.ts', () => {
  it('creates fresh initial connection progress state', () => {
    const first = createInitialProgressState()
    const second = createInitialProgressState()

    assert.deepEqual(first, {
      progress: '正在连接助手…',
      steps: [{ step: 0, label: '连接助手', status: 'running' }],
    })
    assert.notEqual(first, second)
    assert.notEqual(first.steps, second.steps)
  })

  it('reduces planning, tool_started, and tool_finished sequentially without mutating input state', () => {
    const initial = createInitialProgressState()
    const snapshot = structuredClone(initial)

    const planned = reduceTurnProgress(initial, { stage: 'planning', step: 1 })
    assert.deepEqual(initial, snapshot)
    assert.equal(planned.shouldYieldPaint, false)
    assert.deepEqual(planned.state, {
      progress: '正在理解需求…',
      steps: [{ step: 1, label: '理解需求', status: 'running' }],
    })

    const started = reduceTurnProgress(planned.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
    })
    assert.equal(started.shouldYieldPaint, true)
    assert.deepEqual(started.state, {
      progress: '正在筛选房源…',
      steps: [
        {
          step: 1,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'running',
          parallel_group: null,
          isParallel: false,
        },
      ],
    })

    const finished = reduceTurnProgress(started.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 1,
      status: 'ok',
      summary: '找到 3 套候选房源',
      duration_ms: 420,
    })
    assert.equal(finished.shouldYieldPaint, false)
    assert.deepEqual(finished.state, {
      progress: '筛选房源 · 找到 3 套候选房源',
      steps: [
        {
          step: 1,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'ok',
          summary: '找到 3 套候选房源',
          duration_ms: 420,
          parallel_group: null,
          isParallel: false,
        },
      ],
    })
  })

  it('reduces multi-step planning with default incrementing step numbers and duplicate planning update', () => {
    const step1 = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
    })
    assert.equal(step1.state.progress, '正在理解需求…')
    assert.equal(step1.state.steps[0].step, 1)

    // Same planning step replaces existing running planning entry rather than duplicating.
    const step1Again = reduceTurnProgress(step1.state, {
      stage: 'planning',
      step: 1,
    })
    assert.equal(step1Again.state.steps.length, 1)

    // Tool without explicit step takes over the last running planning step number.
    const tool1 = reduceTurnProgress(step1Again.state, {
      stage: 'tool_started',
      tool: 'rental_knowledge',
    })
    assert.equal(tool1.state.steps.length, 1)
    assert.equal(tool1.state.steps[0].step, 1)
    assert.equal(tool1.state.steps[0].label, '检索租房知识')

    const tool1Done = reduceTurnProgress(tool1.state, {
      stage: 'tool_finished',
      tool: 'rental_knowledge',
      status: 'ok',
    })
    assert.equal(tool1Done.state.progress, '检索租房知识 · 已完成')

    // Next planning without step increments from maxStep.
    const step2 = reduceTurnProgress(tool1Done.state, { stage: 'planning' })
    assert.equal(step2.state.progress, '正在规划第 2 步…')
    assert.deepEqual(step2.state.steps[1], {
      step: 2,
      label: '规划下一步',
      status: 'running',
    })

    // Next tool_started with explicit step marks prior running planning step ok.
    const tool3 = reduceTurnProgress(step2.state, {
      stage: 'tool_started',
      tool: 'compare_listings',
      step: 3,
    })
    assert.equal(tool3.state.steps[1].status, 'ok')
    assert.equal(tool3.state.steps[2].step, 3)
    assert.equal(tool3.state.steps[2].tool, 'compare_listings')
  })

  it('handles parallel_started with tools, out-of-order tool_finished matching, and empty parallel fallback', () => {
    const planned = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
      step: 1,
    }).state

    const parallel = reduceTurnProgress(planned, {
      stage: 'parallel_started',
      step: 1,
      parallel_group: 7,
      tools: ['search_listings', 'rental_knowledge'],
    })
    assert.equal(parallel.shouldYieldPaint, true)
    assert.equal(
      parallel.state.progress,
      '正在并行执行：筛选房源、检索租房知识…',
    )
    assert.deepEqual(parallel.state.steps, [
      {
        step: 1,
        tool: 'search_listings',
        label: '筛选房源',
        status: 'running',
        parallel_group: 7,
        parallel_index: 0,
        isParallel: true,
      },
      {
        step: 2,
        tool: 'rental_knowledge',
        label: '检索租房知识',
        status: 'running',
        parallel_group: 7,
        parallel_index: 1,
        isParallel: true,
      },
    ])

    // tool_started arrives for the second parallel tool and reuses its parallel slot.
    const toolStarted = reduceTurnProgress(parallel.state, {
      stage: 'tool_started',
      tool: 'rental_knowledge',
      step: 2,
      parallel_group: 7,
    })
    assert.equal(toolStarted.shouldYieldPaint, true)
    assert.equal(toolStarted.state.progress, '正在并行检索租房知识…')
    assert.equal(toolStarted.state.steps.length, 2)
    assert.equal(toolStarted.state.steps[1].isParallel, true)
    assert.equal(toolStarted.state.steps[1].parallel_group, 7)

    // Out-of-order tool_finished for second tool matches by parallel_group even without step.
    const finishedSecond = reduceTurnProgress(toolStarted.state, {
      stage: 'tool_finished',
      tool: 'rental_knowledge',
      status: 'ok',
      summary: '命中 2 条法规证据',
      duration_ms: 85.4,
      parallel_group: 7,
    })
    assert.equal(finishedSecond.state.steps[0].status, 'running')
    assert.equal(finishedSecond.state.steps[1].status, 'ok')
    assert.equal(finishedSecond.state.steps[1].summary, '命中 2 条法规证据')
    assert.equal(finishedSecond.state.steps[1].duration_ms, 85.4)

    // Empty tools array creates a generic parallel placeholder step.
    const emptyParallel = reduceTurnProgress(finishedSecond.state, {
      stage: 'parallel_started',
      tools: [],
    })
    assert.equal(emptyParallel.shouldYieldPaint, true)
    assert.equal(emptyParallel.state.progress, '正在并行执行工具…')
    assert.deepEqual(emptyParallel.state.steps.at(-1), {
      step: 3,
      label: '并行执行工具',
      status: 'running',
      parallel_group: 3,
      isParallel: true,
    })
  })

  it('normalizes tool_finished statuses, handles unknown tools, and appends unmatched finish entries', () => {
    const running: TurnProgressState = {
      progress: '正在处理…',
      steps: [
        {
          step: 1,
          tool: 'custom_probe',
          label: 'custom_probe',
          status: 'running',
        },
      ],
    }

    const blocked = reduceTurnProgress(running, {
      stage: 'tool_finished',
      tool: 'custom_probe',
      status: 'blocked',
      summary: '   ',
    })
    assert.equal(blocked.state.progress, 'custom_probe · 规则拦截')
    assert.equal(blocked.state.steps[0].status, 'blocked')
    assert.equal(blocked.state.steps[0].summary, '规则拦截')

    const unknownStatus = reduceTurnProgress(running, {
      stage: 'tool_finished',
      tool: 'custom_probe',
      status: 'unexpected_status',
    })
    assert.equal(unknownStatus.state.steps[0].status, 'ok')
    assert.equal(unknownStatus.state.progress, 'custom_probe · 已完成')

    const unmatched = reduceTurnProgress(unknownStatus.state, {
      stage: 'tool_finished',
      tool: 'ask_user',
      status: 'needs_input',
      duration_ms: 12,
    })
    assert.equal(unmatched.state.steps.length, 2)
    assert.deepEqual(unmatched.state.steps[1], {
      step: 2,
      tool: 'ask_user',
      label: '询问缺失信息',
      status: 'needs_input',
      summary: '待补充',
      duration_ms: 12,
      parallel_group: null,
      isParallel: false,
    })
  })

  it('closes running planning steps on stream delta without closing running tool steps', () => {
    const initialDelta = reduceStreamDeltaProgress(createInitialProgressState())
    assert.deepEqual(initialDelta, {
      progress: '正在生成回复…',
      steps: [{ step: 0, label: '已连接助手', status: 'ok' }],
    })

    const mixed: TurnProgressState = {
      progress: '正在规划第 2 步…',
      steps: [
        {
          step: 1,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'running',
        },
        { step: 2, label: '规划下一步', status: 'running' },
      ],
    }
    const afterDelta = reduceStreamDeltaProgress(mixed)
    assert.equal(afterDelta.progress, '正在生成回复…')
    assert.equal(afterDelta.steps[0].status, 'running')
    assert.deepEqual(afterDelta.steps[1], {
      step: 2,
      label: '规划下一步',
      status: 'ok',
    })

    const noRunningPlanning: TurnProgressState = {
      progress: '筛选房源 · 已完成',
      steps: [
        {
          step: 1,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'ok',
        },
      ],
    }
    const deltaAfterDone = reduceStreamDeltaProgress(noRunningPlanning)
    assert.equal(deltaAfterDone.progress, '正在生成回复…')
    assert.deepEqual(deltaAfterDone.steps, noRunningPlanning.steps)
  })

  it('matches tool_finished via step, last running tool, and last tool fallbacks', () => {
    // 1. Matches a planning step by explicit step number when tool_started was skipped.
    const fromPlanning = reduceTurnProgress(
      {
        progress: '正在理解需求…',
        steps: [{ step: 1, label: '理解需求', status: 'running' }],
      },
      {
        stage: 'tool_finished',
        tool: 'search_listings',
        step: 1,
        status: 'ok',
        summary: '命中 1 套',
      },
    )
    assert.equal(fromPlanning.state.steps.length, 1)
    assert.equal(fromPlanning.state.steps[0].tool, 'search_listings')
    assert.equal(fromPlanning.state.steps[0].status, 'ok')

    // 2. Matches the latest running occurrence of the same tool when step and parallel_group are absent.
    const twoCalls: TurnProgressState = {
      progress: '正在筛选房源…',
      steps: [
        {
          step: 1,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'ok',
          summary: '第一次',
        },
        {
          step: 2,
          tool: 'search_listings',
          label: '筛选房源',
          status: 'running',
        },
      ],
    }
    const matchedRunning = reduceTurnProgress(twoCalls, {
      stage: 'tool_finished',
      tool: 'search_listings',
      status: 'error',
    })
    assert.equal(matchedRunning.state.steps[0].status, 'ok')
    assert.equal(matchedRunning.state.steps[0].summary, '第一次')
    assert.equal(matchedRunning.state.steps[1].status, 'error')
    assert.equal(matchedRunning.state.steps[1].summary, '执行失败')

    // 3. Falls back to the latest finished entry of the same tool when none is running.
    const updatedLast = reduceTurnProgress(matchedRunning.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      status: 'ok',
      summary: '重试成功',
    })
    assert.equal(updatedLast.state.steps.length, 2)
    assert.equal(updatedLast.state.steps[1].status, 'ok')
    assert.equal(updatedLast.state.steps[1].summary, '重试成功')
  })

  it('formats live durations across sub-100ms, millisecond, second, and invalid boundaries', () => {
    assert.equal(formatLiveDuration(-5), '0 ms')
    assert.equal(formatLiveDuration(Number.NaN), '0 ms')
    assert.equal(formatLiveDuration(Number.POSITIVE_INFINITY), '0 ms')
    assert.equal(formatLiveDuration(0), '0 ms')
    assert.equal(formatLiveDuration(12.34), '12.3 ms')
    assert.equal(formatLiveDuration(99.94), '99.9 ms')
    assert.equal(formatLiveDuration(100), '100 ms')
    assert.equal(formatLiveDuration(456.7), '457 ms')
    assert.equal(formatLiveDuration(1000), '1.0 s')
    assert.equal(formatLiveDuration(2345), '2.3 s')
  })

  it('displays list_viewings Chinese name in parallel and sequential live progress and reuses backend summary', () => {
    const planned = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
      step: 1,
    }).state

    const parallel = reduceTurnProgress(planned, {
      stage: 'parallel_started',
      step: 1,
      parallel_group: 2,
      tools: ['list_viewings', 'search_listings'],
    })
    assert.equal(
      parallel.state.progress,
      '正在并行执行：查看工作区看房安排、筛选房源…',
    )
    assert.equal(parallel.state.steps[0]?.tool, 'list_viewings')
    assert.equal(parallel.state.steps[0]?.label, '查看工作区看房安排')

    const started = reduceTurnProgress(parallel.state, {
      stage: 'tool_started',
      tool: 'list_viewings',
      step: 1,
      parallel_group: 2,
    })
    assert.equal(started.state.progress, '正在并行查看工作区看房安排…')

    const summary =
      '当前工作区共有 2 场已确认看房预约、1 份待确认看房草稿，3 套候选房源可约（1 套已下架）'
    const finished = reduceTurnProgress(started.state, {
      stage: 'tool_finished',
      tool: 'list_viewings',
      step: 1,
      parallel_group: 2,
      status: 'ok',
      summary,
      duration_ms: 28,
    })
    assert.equal(finished.state.progress, `查看工作区看房安排 · ${summary}`)
    assert.equal(finished.state.steps[0]?.label, '查看工作区看房安排')
    assert.equal(finished.state.steps[0]?.summary, summary)
    assert.equal(finished.state.steps[0]?.status, 'ok')
  })

  it('keeps both positional rows and unique keys for parallel same-name search_listings calls using parallel_index', () => {
    const planned = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
      step: 1,
    }).state

    const parallel = reduceTurnProgress(planned, {
      stage: 'parallel_started',
      step: 1,
      parallel_group: 1,
      tools: ['search_listings', 'search_listings'],
    })
    assert.equal(parallel.shouldYieldPaint, true)
    assert.equal(parallel.state.progress, '正在并行执行：筛选房源、筛选房源…')
    assert.equal(parallel.state.steps.length, 2)
    assert.deepEqual(parallel.state.steps, [
      {
        step: 1,
        tool: 'search_listings',
        label: '筛选房源',
        status: 'running',
        parallel_group: 1,
        parallel_index: 0,
        isParallel: true,
      },
      {
        step: 2,
        tool: 'search_listings',
        label: '筛选房源',
        status: 'running',
        parallel_group: 1,
        parallel_index: 1,
        isParallel: true,
      },
    ])

    // Both tool_started events share step=1 and parallel_group=1, distinguished by zero-based parallel_index.
    const started0 = reduceTurnProgress(parallel.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
      parallel_group: 1,
      parallel_index: 0,
    })
    assert.equal(started0.shouldYieldPaint, true)
    assert.equal(started0.state.progress, '正在并行筛选房源…')
    assert.equal(started0.state.steps.length, 2)

    const started1 = reduceTurnProgress(started0.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
      parallel_group: 1,
      parallel_index: 1,
    })
    assert.equal(started1.shouldYieldPaint, true)
    assert.equal(started1.state.steps.length, 2)
    assert.equal(started1.state.steps[0]?.parallel_index, 0)
    assert.equal(started1.state.steps[1]?.parallel_index, 1)
    assert.notEqual(
      liveStepKey(started1.state.steps[0], 0),
      liveStepKey(started1.state.steps[1], 1),
    )

    // Platform search (parallel_index=1) finishes before workspace search (parallel_index=0).
    const finishedPlatform = reduceTurnProgress(started1.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 1,
      parallel_group: 1,
      parallel_index: 1,
      status: 'ok',
      summary: '查到 4 套平台房源',
      duration_ms: 120,
    })
    assert.equal(finishedPlatform.shouldYieldPaint, false)
    assert.equal(
      finishedPlatform.state.progress,
      '筛选房源 · 查到 4 套平台房源',
    )
    assert.equal(finishedPlatform.state.steps.length, 2)
    assert.equal(finishedPlatform.state.steps[0]?.status, 'running')
    assert.equal(finishedPlatform.state.steps[0]?.summary, undefined)
    assert.equal(finishedPlatform.state.steps[1]?.status, 'ok')
    assert.equal(finishedPlatform.state.steps[1]?.summary, '查到 4 套平台房源')
    assert.equal(finishedPlatform.state.steps[1]?.duration_ms, 120)

    // Workspace search (parallel_index=0) finishes second without clobbering row 1.
    const finishedWorkspace = reduceTurnProgress(finishedPlatform.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 1,
      parallel_group: 1,
      parallel_index: 0,
      status: 'ok',
      summary: '工作区匹配 2 套候选房源',
      duration_ms: 185,
    })
    assert.equal(finishedWorkspace.state.steps.length, 2)
    assert.equal(finishedWorkspace.state.steps[0]?.status, 'ok')
    assert.equal(
      finishedWorkspace.state.steps[0]?.summary,
      '工作区匹配 2 套候选房源',
    )
    assert.equal(finishedWorkspace.state.steps[0]?.duration_ms, 185)
    assert.equal(finishedWorkspace.state.steps[1]?.status, 'ok')
    assert.equal(finishedWorkspace.state.steps[1]?.summary, '查到 4 套平台房源')
    assert.equal(finishedWorkspace.state.steps[1]?.duration_ms, 120)

    // Subsequent sequential same-name search_listings at step=2 updates its own running row rather than parallel row 1.
    const nextPlan = reduceTurnProgress(finishedWorkspace.state, {
      stage: 'planning',
      step: 2,
    })
    const seqStart = reduceTurnProgress(nextPlan.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 2,
    })
    const seqFinish = reduceTurnProgress(seqStart.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 2,
      status: 'ok',
      summary: '二次筛选 1 套',
      duration_ms: 42,
    })
    assert.equal(seqFinish.state.steps.length, 3)
    assert.equal(seqFinish.state.steps[1]?.summary, '查到 4 套平台房源')
    assert.equal(seqFinish.state.steps[2]?.status, 'ok')
    assert.equal(seqFinish.state.steps[2]?.summary, '二次筛选 1 套')
  })

  it('keeps duplicate-name parallel tool_started and unmatched parallel tool_finished distinct without parallel_started', () => {
    const planned = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
      step: 1,
    }).state

    const started0 = reduceTurnProgress(planned, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
      parallel_group: 3,
      parallel_index: 0,
    })
    const started1 = reduceTurnProgress(started0.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
      parallel_group: 3,
      parallel_index: 1,
    })
    assert.equal(started1.state.steps.length, 2)
    assert.equal(started1.state.steps[0]?.step, 1)
    assert.equal(started1.state.steps[1]?.step, 1)
    assert.equal(started1.state.steps[0]?.parallel_index, 0)
    assert.equal(started1.state.steps[1]?.parallel_index, 1)
    assert.notEqual(
      liveStepKey(started1.state.steps[0], 0),
      liveStepKey(started1.state.steps[1], 0),
    )

    // Unstarted parallel_index=2 finishing must append a new row instead of overwriting index 0 or 1.
    const finished2 = reduceTurnProgress(started1.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 1,
      parallel_group: 3,
      parallel_index: 2,
      status: 'ok',
      summary: '第三路结果',
    })
    assert.equal(finished2.state.steps.length, 3)
    assert.equal(finished2.state.steps[0]?.status, 'running')
    assert.equal(finished2.state.steps[1]?.status, 'running')
    assert.equal(finished2.state.steps[2]?.status, 'ok')
    assert.equal(finished2.state.steps[2]?.parallel_index, 2)
    assert.equal(finished2.state.steps[2]?.summary, '第三路结果')
  })

  it('remains compatible with older unindexed distinct parallel calls', () => {
    const planned = reduceTurnProgress(createInitialProgressState(), {
      stage: 'planning',
      step: 1,
    }).state

    const parallel = reduceTurnProgress(planned, {
      stage: 'parallel_started',
      step: 1,
      parallel_group: 5,
      tools: ['search_listings', 'list_viewings'],
    })
    const startedSearch = reduceTurnProgress(parallel.state, {
      stage: 'tool_started',
      tool: 'search_listings',
      step: 1,
      parallel_group: 5,
    })
    const startedViewings = reduceTurnProgress(startedSearch.state, {
      stage: 'tool_started',
      tool: 'list_viewings',
      step: 1,
      parallel_group: 5,
    })
    assert.equal(startedViewings.state.steps.length, 2)

    const finishedViewings = reduceTurnProgress(startedViewings.state, {
      stage: 'tool_finished',
      tool: 'list_viewings',
      step: 1,
      parallel_group: 5,
      status: 'ok',
      summary: '已确认看房预约 1 场',
      duration_ms: 19,
    })
    assert.equal(finishedViewings.state.steps[0]?.status, 'running')
    assert.equal(finishedViewings.state.steps[1]?.status, 'ok')
    assert.equal(
      finishedViewings.state.steps[1]?.summary,
      '已确认看房预约 1 场',
    )

    const finishedSearch = reduceTurnProgress(finishedViewings.state, {
      stage: 'tool_finished',
      tool: 'search_listings',
      step: 1,
      parallel_group: 5,
      status: 'ok',
      summary: '找到 3 套候选房源',
      duration_ms: 45,
    })
    assert.equal(finishedSearch.state.steps[0]?.status, 'ok')
    assert.equal(finishedSearch.state.steps[0]?.summary, '找到 3 套候选房源')
    assert.equal(finishedSearch.state.steps[1]?.status, 'ok')
    assert.equal(finishedSearch.state.steps[1]?.summary, '已确认看房预约 1 场')
  })
})
