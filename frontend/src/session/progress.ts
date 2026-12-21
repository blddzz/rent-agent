import { toolNames, toolStatuses, type TurnProgress } from '../agent'

export type LiveStepStatus =
  'running' | 'ok' | 'needs_input' | 'blocked' | 'error'

export interface LiveStep {
  step: number
  tool?: string
  label: string
  status: LiveStepStatus
  summary?: string
  duration_ms?: number | null
  parallel_group?: number | null
  parallel_index?: number | null
  isParallel?: boolean
}

export interface TurnProgressState {
  progress: string
  steps: LiveStep[]
}

export interface TurnProgressTransition {
  state: TurnProgressState
  shouldYieldPaint: boolean
}

function normalizeLiveStatus(status?: string): LiveStepStatus {
  if (
    status === 'ok' ||
    status === 'needs_input' ||
    status === 'blocked' ||
    status === 'error'
  ) {
    return status
  }
  return 'ok'
}

function normalizeParallelIndex(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0
    ? value
    : null
}

export function liveStepKey(item: LiveStep, index: number): string {
  const toolPart = item.tool ?? 'plan'
  if (typeof item.parallel_index === 'number') {
    return `${item.step}-${toolPart}-${item.parallel_group ?? 'parallel'}-${item.parallel_index}`
  }
  return `${item.step}-${toolPart}-${index}`
}

export function createInitialProgressState(): TurnProgressState {
  return {
    progress: '正在连接助手…',
    steps: [{ step: 0, label: '连接助手', status: 'running' }],
  }
}

export function formatLiveDuration(ms: number): string {
  const safe = Number.isFinite(ms) ? Math.max(0, ms) : 0
  if (safe >= 1000) return `${(safe / 1000).toFixed(1)} s`
  return safe >= 100
    ? `${Math.round(safe)} ms`
    : `${Number(safe.toFixed(1))} ms`
}

export function reduceStreamDeltaProgress(
  state: TurnProgressState,
): TurnProgressState {
  const hasRunningPlanning = state.steps.some(
    (item) => !item.tool && item.status === 'running',
  )
  const steps = hasRunningPlanning
    ? state.steps.map((item) =>
        !item.tool && item.status === 'running'
          ? {
              ...item,
              label: item.step === 0 ? '已连接助手' : item.label,
              status: 'ok' as LiveStepStatus,
            }
          : item,
      )
    : state.steps
  return {
    progress: '正在生成回复…',
    steps,
  }
}

export function reduceTurnProgress(
  state: TurnProgressState,
  event: TurnProgress,
): TurnProgressTransition {
  if (event.stage === 'task_started') {
    return {
      state,
      shouldYieldPaint: false,
    }
  }

  if (event.stage === 'reply_completed') {
    return {
      state: {
        progress: '已保留原回复，正在处理中途引导…',
        steps: [{ step: 1, label: '处理中途引导', status: 'running' }],
      },
      shouldYieldPaint: false,
    }
  }

  if (event.stage === 'planning') {
    const cleaned = state.steps.filter((item) => item.step > 0)
    const maxStep = cleaned.reduce((max, item) => Math.max(max, item.step), 0)
    const stepNum =
      typeof event.step === 'number' && event.step > 0
        ? event.step
        : maxStep + 1
    const label = stepNum === 1 ? '理解需求' : '规划下一步'
    const progress =
      stepNum === 1 ? '正在理解需求…' : `正在规划第 ${stepNum} 步…`
    const existingIdx = cleaned.findIndex(
      (item) => item.step === stepNum && !item.tool,
    )
    let steps: LiveStep[]
    if (existingIdx >= 0) {
      cleaned[existingIdx] = { step: stepNum, label, status: 'running' }
      steps = cleaned
    } else {
      steps = [...cleaned, { step: stepNum, label, status: 'running' }]
    }
    return {
      state: { progress, steps },
      shouldYieldPaint: false,
    }
  }

  if (event.stage === 'parallel_started') {
    const cleaned = state.steps
      .filter((item) => item.step > 0)
      .map((item) =>
        !item.tool && item.status === 'running'
          ? { ...item, status: 'ok' as LiveStepStatus }
          : item,
      )
    const maxStep = cleaned.reduce((max, item) => Math.max(max, item.step), 0)
    const baseStep =
      typeof event.step === 'number' && event.step > 0
        ? event.step
        : maxStep + 1
    const group = event.parallel_group ?? baseStep
    const tools = Array.isArray(event.tools) ? event.tools : []
    if (tools.length) {
      const labels = tools.map((t) => toolNames[t] ?? t)
      const progress = `正在并行执行：${labels.join('、')}…`
      const nextSteps = cleaned.filter(
        (item) => !(!item.tool && item.step === baseStep),
      )
      tools.forEach((toolName, idx) => {
        const existingIdx = nextSteps.findIndex(
          (item) =>
            item.tool === toolName &&
            item.status === 'running' &&
            item.parallel_group === group &&
            (item.parallel_index === idx ||
              (item.parallel_index == null && item.step === baseStep + idx)),
        )
        if (existingIdx >= 0) {
          nextSteps[existingIdx] = {
            ...nextSteps[existingIdx],
            parallel_group: group,
            parallel_index: idx,
            isParallel: true,
          }
        } else {
          nextSteps.push({
            step: baseStep + idx,
            tool: toolName,
            label: toolNames[toolName] ?? toolName,
            status: 'running',
            parallel_group: group,
            parallel_index: idx,
            isParallel: true,
          })
        }
      })
      return {
        state: { progress, steps: nextSteps },
        shouldYieldPaint: true,
      }
    }
    return {
      state: {
        progress: '正在并行执行工具…',
        steps: [
          ...cleaned,
          {
            step: baseStep,
            label: '并行执行工具',
            status: 'running',
            parallel_group: group,
            isParallel: true,
          },
        ],
      },
      shouldYieldPaint: true,
    }
  }

  const tool = event.tool
  const label = toolNames[tool] ?? tool
  const parallelGroup = event.parallel_group ?? null
  const parallelIndex = normalizeParallelIndex(event.parallel_index)
  const isParallel = parallelGroup !== null || parallelIndex !== null

  if (event.stage === 'tool_started') {
    const progress = isParallel ? `正在并行${label}…` : `正在${label}…`
    const cleaned = state.steps.filter((item) => item.step > 0)
    const last = cleaned.at(-1)
    let stepNum: number
    if (typeof event.step === 'number' && event.step > 0) {
      stepNum = event.step
    } else if (last && !last.tool && last.status === 'running') {
      stepNum = last.step
    } else {
      const maxStep = cleaned.reduce((max, item) => Math.max(max, item.step), 0)
      stepNum = maxStep + 1
    }

    const nextSteps: LiveStep[] = cleaned.map((item) => {
      if (
        item.tool === tool &&
        (isParallel
          ? item.parallel_group === parallelGroup || item.step === stepNum
          : item.step === stepNum)
      ) {
        return item
      }
      if (!item.tool && item.step === stepNum && !isParallel) {
        return item
      }
      if (item.status === 'running' && !item.tool) {
        return { ...item, status: 'ok' }
      }
      return item
    })

    let targetIdx = -1
    if (parallelIndex !== null) {
      targetIdx = nextSteps.findIndex(
        (item) =>
          item.tool === tool &&
          item.status === 'running' &&
          item.parallel_index === parallelIndex &&
          (parallelGroup !== null
            ? item.parallel_group === parallelGroup
            : item.step === stepNum || item.isParallel),
      )
    } else {
      targetIdx = nextSteps.findIndex(
        (item) =>
          item.tool === tool &&
          item.status === 'running' &&
          (isParallel
            ? item.parallel_group === parallelGroup || item.isParallel
            : item.step === stepNum || item.isParallel),
      )
    }
    if (targetIdx < 0) {
      targetIdx = nextSteps.findIndex(
        (item) => !item.tool && item.step === stepNum,
      )
    }
    const existing = targetIdx >= 0 ? nextSteps[targetIdx] : null
    const resolvedParallelGroup =
      parallelGroup ?? existing?.parallel_group ?? null
    const resolvedParallelIndex =
      parallelIndex ?? existing?.parallel_index ?? null
    const entry: LiveStep = {
      step: existing?.tool === tool ? existing.step : stepNum,
      tool,
      label,
      status: 'running',
      parallel_group: resolvedParallelGroup,
      ...(resolvedParallelIndex !== null
        ? { parallel_index: resolvedParallelIndex }
        : {}),
      isParallel: isParallel || Boolean(existing?.isParallel),
    }
    if (targetIdx >= 0) {
      nextSteps[targetIdx] = entry
    } else {
      nextSteps.push(entry)
    }
    return {
      state: { progress, steps: nextSteps },
      shouldYieldPaint: true,
    }
  }

  const status = normalizeLiveStatus(event.status)
  const statusText = toolStatuses[status] ?? status
  const summary =
    event.summary?.trim() || (status !== 'ok' ? statusText : undefined)
  const progress = summary
    ? `${label} · ${summary}`
    : `${label} · ${statusText}`

  const cleaned = state.steps.filter((item) => item.step > 0)
  let matchIdx = -1
  if (parallelIndex !== null) {
    matchIdx = cleaned.findIndex(
      (item) =>
        item.tool === tool &&
        item.status === 'running' &&
        item.parallel_index === parallelIndex &&
        (parallelGroup !== null
          ? item.parallel_group === parallelGroup
          : item.step === event.step || item.isParallel),
    )
    if (matchIdx < 0) {
      matchIdx = cleaned.findIndex(
        (item) =>
          item.tool === tool &&
          item.parallel_index === parallelIndex &&
          (parallelGroup !== null
            ? item.parallel_group === parallelGroup
            : item.step === event.step || item.isParallel),
      )
    }
  } else {
    if (parallelGroup !== null) {
      matchIdx = cleaned.findIndex(
        (item) =>
          item.tool === tool &&
          item.status === 'running' &&
          item.parallel_group === parallelGroup,
      )
    }
    if (matchIdx < 0 && typeof event.step === 'number' && event.step > 0) {
      matchIdx = cleaned.findIndex(
        (item) =>
          item.step === event.step &&
          item.status === 'running' &&
          (item.tool === tool || !item.tool) &&
          (parallelGroup !== null
            ? item.parallel_group === parallelGroup
            : !item.isParallel),
      )
    }
    if (matchIdx < 0 && typeof event.step === 'number' && event.step > 0) {
      matchIdx = cleaned.findIndex(
        (item) =>
          item.step === event.step &&
          item.status === 'running' &&
          (item.tool === tool || !item.tool),
      )
    }
    if (matchIdx < 0 && typeof event.step === 'number' && event.step > 0) {
      matchIdx = cleaned.findIndex(
        (item) =>
          item.step === event.step && (item.tool === tool || !item.tool),
      )
    }
    if (matchIdx < 0) {
      for (let i = cleaned.length - 1; i >= 0; i -= 1) {
        if (cleaned[i].tool === tool && cleaned[i].status === 'running') {
          matchIdx = i
          break
        }
      }
    }
    if (matchIdx < 0) {
      for (let i = cleaned.length - 1; i >= 0; i -= 1) {
        if (cleaned[i].tool === tool) {
          matchIdx = i
          break
        }
      }
    }
  }

  if (matchIdx >= 0) {
    const prev = cleaned[matchIdx]
    const resolvedParallelGroup = parallelGroup ?? prev.parallel_group ?? null
    const resolvedParallelIndex = parallelIndex ?? prev.parallel_index ?? null
    cleaned[matchIdx] = {
      ...prev,
      tool,
      label,
      status,
      ...(summary ? { summary } : {}),
      ...(event.duration_ms != null ? { duration_ms: event.duration_ms } : {}),
      parallel_group: resolvedParallelGroup,
      ...(resolvedParallelIndex !== null
        ? { parallel_index: resolvedParallelIndex }
        : {}),
      isParallel: isParallel || Boolean(prev.isParallel),
    }
    return {
      state: { progress, steps: cleaned },
      shouldYieldPaint: false,
    }
  }

  const stepNum =
    typeof event.step === 'number' && event.step > 0
      ? event.step
      : cleaned.reduce((max, item) => Math.max(max, item.step), 0) + 1
  return {
    state: {
      progress,
      steps: [
        ...cleaned,
        {
          step: stepNum,
          tool,
          label,
          status,
          ...(summary ? { summary } : {}),
          ...(event.duration_ms != null
            ? { duration_ms: event.duration_ms }
            : {}),
          parallel_group: parallelGroup,
          ...(parallelIndex !== null ? { parallel_index: parallelIndex } : {}),
          isParallel,
        },
      ],
    },
    shouldYieldPaint: false,
  }
}
