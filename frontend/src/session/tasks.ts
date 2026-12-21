import type {
  ActiveTurn,
  AgentSession,
  AgentTask,
  AgentTaskStatus,
  PendingAction,
  TaskInput,
  TaskInputStatus,
  Turn,
} from '../agent'

export function isTaskContinuationTurn(
  turn: Pick<Turn, 'text' | 'task_id'> | null | undefined,
): boolean {
  if (!turn) return false
  return (
    typeof turn.task_id === 'string' &&
    turn.task_id.trim() !== '' &&
    turn.text === ''
  )
}

export function isTaskUserOnlyTurn(
  turn: Pick<Turn, 'text' | 'reply' | 'task_id' | 'trace'> | null | undefined,
): boolean {
  if (!turn) return false
  if (typeof turn.task_id !== 'string' || turn.task_id.trim() === '') {
    return false
  }
  if (turn.text.trim() === '' || turn.reply.trim() !== '') {
    return false
  }
  const hasSteps =
    Array.isArray(turn.trace.steps) && turn.trace.steps.length > 0
  const hasResult =
    turn.trace.result != null && Object.keys(turn.trace.result).length > 0
  return !hasSteps && !hasResult
}

export function isActiveTurnContinuation(
  activeTurn: Pick<ActiveTurn, 'text' | 'attachments'> | null | undefined,
): boolean {
  if (!activeTurn) return false
  return activeTurn.text === '' && !activeTurn.attachments?.length
}

export function getEffectiveTaskStatus(
  session: AgentSession | null | undefined,
  resolvedById: Readonly<Record<string, PendingAction>>,
): AgentTaskStatus | null {
  const task = session?.task
  if (!task) return null
  if (
    task.status === 'waiting_approval' &&
    task.pending_action_id &&
    resolvedById[task.pending_action_id]
  ) {
    return resolvedById[task.pending_action_id].status === 'verifying'
      ? 'verifying'
      : 'running'
  }
  return task.status
}

// A poll may still be settling when the server has already paused the task.
function taskCapabilities(status: AgentTaskStatus | null | undefined) {
  switch (status) {
    case 'running':
      return { input: 'steer', poll: true } as const
    case 'verifying':
      return { input: 'blocked', poll: true } as const
    case 'waiting_approval':
    case 'waiting_continue':
      return { input: 'blocked', poll: false } as const
    case 'waiting_input':
      return { input: 'answer', poll: false } as const
    case 'completed':
    case 'stopped':
    case null:
    case undefined:
      return { input: 'normal', poll: false } as const
  }
}

function taskInputMode(options: {
  taskStatus: AgentTaskStatus | null
  taskPolling: boolean
}) {
  const input = taskCapabilities(options.taskStatus).input
  return input === 'normal' && options.taskPolling ? 'steer' : input
}

export function isTaskInProgress(status: AgentTaskStatus | null): boolean {
  return taskCapabilities(status).input !== 'normal'
}

export function isTaskPollingStatus(
  status: AgentTaskStatus | null | undefined,
): boolean {
  return taskCapabilities(status).poll
}

export interface CanStopSessionTaskOptions {
  session: AgentSession | null | undefined
  resolvedById: Readonly<Record<string, PendingAction>>
  legacyMode: boolean
  taskStopping: boolean
  liveTaskId?: string | null
  taskRevising?: boolean
}

export function canStopSessionTask(
  options: CanStopSessionTaskOptions,
): boolean {
  const {
    session,
    resolvedById,
    legacyMode,
    taskStopping,
    taskRevising = false,
  } = options
  if (legacyMode || taskStopping || taskRevising) return false
  if (options.liveTaskId?.trim())
    return (
      session?.task?.id !== options.liveTaskId || !session.task.stop_requested
    )
  const task = session?.task
  if (!task?.id) return false
  if (task.stop_requested) return false
  const effectiveStatus = getEffectiveTaskStatus(session, resolvedById)
  return isTaskInProgress(effectiveStatus)
}

export interface TaskPendingActionRevisableOptions {
  effectiveAction: PendingAction | null | undefined
  session: AgentSession | null | undefined
  resolvedById: Readonly<Record<string, PendingAction>>
  legacyMode: boolean
}

export function isTaskPendingActionRevisable(
  options: TaskPendingActionRevisableOptions,
): boolean {
  const { effectiveAction, session, resolvedById, legacyMode } = options
  if (legacyMode || !effectiveAction || effectiveAction.status !== 'pending') {
    return false
  }
  const task = session?.task
  if (!task?.id || !task.pending_action_id || task.stop_requested) return false
  if (getEffectiveTaskStatus(session, resolvedById) !== 'waiting_approval') {
    return false
  }
  if (task.can_revise === false) return false
  if (task.pending_action_id !== effectiveAction.id) return false
  const activePending = session?.pending_action
  if (!activePending || activePending.status !== 'pending') return false
  if (activePending.id !== effectiveAction.id) return false
  if (resolvedById[effectiveAction.id]) return false
  return true
}

export interface ApprovalCardActionableOptions {
  effectiveAction: PendingAction | null | undefined
  activeSessionPending: PendingAction | null | undefined
  isStreamingOrBusy: boolean
  taskStatus?: AgentTaskStatus | null
}

export function isApprovalCardActionable(
  options: ApprovalCardActionableOptions,
): boolean {
  const {
    effectiveAction,
    activeSessionPending,
    isStreamingOrBusy,
    taskStatus,
  } = options
  if (!effectiveAction || effectiveAction.status !== 'pending') return false
  if (taskStatus === 'verifying' || taskStatus === 'waiting_continue')
    return false
  if (activeSessionPending) {
    return effectiveAction.id === activeSessionPending.id
  }
  if (taskStatus === 'running') return false
  return isStreamingOrBusy
}

export type ComposerSendBlockReason =
  | 'rewinding'
  | 'working'
  | 'task_running'
  | 'task_verifying'
  | 'task_stopping'
  | 'waiting_continue'
  | 'waiting_input'
  | 'task_revising'
  | 'waiting_approval'
  | null

export interface ComposerSendBlock {
  blocked: boolean
  reason: ComposerSendBlockReason
  placeholder: string | null
}

export interface ComposerSendBlockOptions {
  working: boolean
  hasActiveTurn: boolean
  rewinding: boolean
  taskStatus: AgentTaskStatus | null
  taskPolling: boolean
  taskStopping: boolean
  canRevise?: boolean
  taskStopRequested?: boolean
  taskRevising?: boolean
}

function approvalChoices(canRevise?: boolean): string {
  return canRevise === false ? '批准或拒绝' : '批准、拒绝或修改'
}

export function getComposerSendBlock(
  options: ComposerSendBlockOptions,
): ComposerSendBlock {
  if (options.rewinding) {
    return { blocked: true, reason: 'rewinding', placeholder: null }
  }
  if (options.taskStopping) {
    return {
      blocked: true,
      reason: 'task_stopping',
      placeholder: '正在中止本轮任务，请稍候…',
    }
  }
  if (options.taskRevising) {
    return {
      blocked: true,
      reason: 'task_revising',
      placeholder: '正在提交修改要求，请稍候…',
    }
  }
  if (options.working || options.hasActiveTurn) {
    return { blocked: true, reason: 'working', placeholder: null }
  }
  if (options.taskStatus === 'verifying') {
    return {
      blocked: true,
      reason: 'task_verifying',
      placeholder: options.taskStopRequested
        ? '已受理中止，正在核实已批准的写入结果，核实完成后将结束本轮任务…'
        : '正在核实已批准的写入结果，请等待核实完成或中止剩余事项…',
    }
  }
  if (taskInputMode(options) === 'steer') {
    return {
      blocked: true,
      reason: 'task_running',
      placeholder: '当前任务正在自动续跑，请等待处理完成或中止本轮任务…',
    }
  }
  if (options.taskStatus === 'waiting_continue') {
    return {
      blocked: true,
      reason: 'waiting_continue',
      placeholder: '请选择继续或中止本轮任务，写入仍需单独审批。',
    }
  }
  if (taskInputMode(options) === 'answer') {
    return {
      blocked: true,
      reason: 'waiting_input',
      placeholder: '请直接补答上述问题以继续本轮任务（补答不会自动批准写入）…',
    }
  }
  if (options.taskStatus === 'waiting_approval') {
    return {
      blocked: true,
      reason: 'waiting_approval',
      placeholder: `当前任务正在等待审批，请先${approvalChoices(options.canRevise)}上方待审批操作，也可中止本轮任务…`,
    }
  }
  return { blocked: false, reason: null, placeholder: null }
}

export type ComposerMode = 'normal' | 'steer' | 'answer' | 'blocked'

export interface ComposerInteractionOptions extends ComposerSendBlockOptions {
  legacyMode: boolean
  canSteerNow: boolean
  hasAnswerTarget: boolean
  taskInputSubmitting: boolean
}

export interface ComposerInteraction {
  mode: ComposerMode
  textareaDisabled: boolean
  submitDisabledWhenNonEmpty: boolean
  allowAttachments: boolean
  placeholder: string | null
  submitLabel: string
  hintLabel: string | null
}

export function getComposerInteraction(
  options: ComposerInteractionOptions,
): ComposerInteraction {
  if (
    options.rewinding ||
    options.taskStopping ||
    options.taskRevising ||
    taskInputMode(options) === 'blocked'
  ) {
    return {
      mode: 'blocked',
      textareaDisabled: true,
      submitDisabledWhenNonEmpty: true,
      allowAttachments: false,
      placeholder: getComposerSendBlock(options).placeholder,
      submitLabel: '发送消息',
      hintLabel:
        options.taskStatus === 'waiting_approval'
          ? '等待审批期间普通发送已暂停'
          : '当前任务暂不接受输入',
    }
  }
  if (taskInputMode(options) === 'answer') {
    if (!options.legacyMode && options.hasAnswerTarget) {
      return {
        mode: 'answer',
        textareaDisabled: false,
        submitDisabledWhenNonEmpty: options.taskInputSubmitting,
        allowAttachments: false,
        placeholder:
          '请直接补答上述问题以继续本轮任务（补答不会自动批准写入）…',
        submitLabel: options.taskInputSubmitting ? '提交中…' : '提交补答',
        hintLabel: '正在补答当前追问 · 补答不会自动批准写入',
      }
    }
    return {
      mode: 'blocked',
      textareaDisabled: true,
      submitDisabledWhenNonEmpty: true,
      allowAttachments: false,
      placeholder: '当前任务正在等待补答，请刷新页面或核对最新进度…',
      submitLabel: '发送消息',
      hintLabel: null,
    }
  }
  if (!options.working && options.hasActiveTurn) {
    return {
      mode: 'blocked',
      textareaDisabled: true,
      submitDisabledWhenNonEmpty: true,
      allowAttachments: false,
      placeholder: '连接中断，请先恢复或结束这一轮…',
      submitLabel: '发送消息',
      hintLabel: null,
    }
  }
  if (options.working || taskInputMode(options) === 'steer') {
    if (options.legacyMode) {
      return {
        mode: 'blocked',
        textareaDisabled: true,
        submitDisabledWhenNonEmpty: true,
        allowAttachments: false,
        placeholder: null,
        submitLabel: '发送消息',
        hintLabel: null,
      }
    }
    return {
      mode: 'steer',
      textareaDisabled: false,
      submitDisabledWhenNonEmpty: !options.canSteerNow,
      allowAttachments: false,
      placeholder: options.canSteerNow
        ? '运行中可输入中途引导（如补充预算或区域），当前步骤结束后自动调整…'
        : '正在连接本轮任务，稍候即可发送中途引导…',
      submitLabel: '发送引导',
      hintLabel: options.canSteerNow
        ? '中途引导 · 当前步骤结束后按顺序调整'
        : '正在绑定当前任务，稍候可发送中途引导',
    }
  }
  return {
    mode: 'normal',
    textareaDisabled: false,
    submitDisabledWhenNonEmpty: false,
    allowAttachments: true,
    placeholder: null,
    submitLabel: '发送消息',
    hintLabel: null,
  }
}

export type TaskStatusTone =
  'running' | 'verifying' | 'waiting' | 'completed' | 'stopped'

export interface TaskStatusDisplay {
  tone: TaskStatusTone
  pillLabel: string
  bannerTitle: string
  bannerDetail: string
}

export interface TaskStatusDisplayOptions {
  taskStatus: AgentTaskStatus | null
  working: boolean
  taskPolling: boolean
  taskStopping: boolean
  taskRevising?: boolean
  hasActiveTurn: boolean
  taskQuestion?: string | null
  legacyMode?: boolean
  pendingSteerCount?: number
  canRevise?: boolean
  taskStopRequested?: boolean
}

export function getTaskStatusDisplay(
  options: TaskStatusDisplayOptions,
): TaskStatusDisplay | null {
  const {
    taskStatus,
    working,
    taskPolling,
    taskStopping,
    hasActiveTurn,
    taskQuestion,
    legacyMode = false,
    pendingSteerCount = 0,
    taskStopRequested = false,
    taskRevising = false,
  } = options

  if (taskStopping) {
    return {
      tone: 'running',
      pillLabel: '中止中',
      bannerTitle: '正在中止本轮任务',
      bannerDetail: '正在停止后续未办事项，已生效的工作区变更会保留。',
    }
  }

  if (taskStatus === 'verifying') {
    if (taskStopRequested) {
      return {
        tone: 'verifying',
        pillLabel: '核实中',
        bannerTitle: '核实中 · 已受理中止请求',
        bannerDetail:
          '正在核实已批准的写入结果，不会继续后续事项；核实完成后将结束任务并保留实际生效的变更。',
      }
    }
    return {
      tone: 'verifying',
      pillLabel: '核实中',
      bannerTitle: '核实中 · 正在核实写入结果',
      bannerDetail:
        '已提交的批准正在核实是否生效，核实期间不会重复写入或生成后续审批；如需停止剩余事项，可中止本轮任务。',
    }
  }

  if (taskRevising) {
    return {
      tone: 'running',
      pillLabel: '修改中',
      bannerTitle: '正在提交修改要求',
      bannerDetail:
        '正在提交调整内容并重新规划，已生效的看房预约在变更批准前保持不变。',
    }
  }

  if (taskInputMode({ taskStatus, taskPolling }) === 'steer') {
    let bannerDetail = '普通发送暂不可用，离开或刷新页面后可继续查看最新进度。'
    if (pendingSteerCount > 0) {
      bannerDetail = `已收到 ${pendingSteerCount} 条中途引导，将在当前步骤结束后按顺序调整；可继续补充或中止本轮任务。`
    } else if (!legacyMode) {
      bannerDetail =
        '可在下方输入中途引导（当前步骤结束后调整），或随时中止本轮任务；离开或刷新页面后进度保留。'
    }
    return {
      tone: 'running',
      pillLabel: '生成中',
      bannerTitle: '生成中 · 正在执行本轮任务',
      bannerDetail,
    }
  }

  if (working || hasActiveTurn) {
    return {
      tone: 'running',
      pillLabel: '生成中',
      bannerTitle: '生成中',
      bannerDetail: legacyMode
        ? '助手正在处理当前请求。'
        : '助手正在处理当前请求，运行期间可在下方发送中途引导或中止本轮任务。',
    }
  }

  if (taskStatus === 'waiting_continue') {
    return {
      tone: 'waiting',
      pillLabel: '等待继续',
      bannerTitle: '本轮任务已暂停 · 写入仍需单独审批',
      bannerDetail:
        taskQuestion?.trim() ||
        '本段已达自动执行上限，请选择继续或中止本轮任务。',
    }
  }

  if (taskCapabilities(taskStatus).input === 'answer') {
    const trimmedQuestion = taskQuestion?.trim() ?? ''
    return {
      tone: 'waiting',
      pillLabel: '等待补答',
      bannerTitle: '等待补答',
      bannerDetail: trimmedQuestion
        ? `需补充信息：${trimmedQuestion}（直接文字补答即可继续原任务，补答不会自动批准写入）`
        : '助手需要你补充信息以继续原任务，请在下方直接文字补答或中止本轮任务（补答不会自动批准写入）。',
    }
  }

  if (taskStatus === 'waiting_approval') {
    return {
      tone: 'waiting',
      pillLabel: '等待审批',
      bannerTitle: '等待审批',
      bannerDetail: `请先${approvalChoices(options.canRevise)}当前待审批操作，普通发送已暂停；如需停止其余事项，可中止本轮任务。`,
    }
  }

  if (taskStatus === 'completed') {
    return {
      tone: 'completed',
      pillLabel: '任务已完成',
      bannerTitle: '本轮任务已完成',
      bannerDetail: '所有事项已处理结束，可继续发送新需求。',
    }
  }

  if (taskStatus === 'stopped') {
    return {
      tone: 'stopped',
      pillLabel: '任务已中止',
      bannerTitle: '本轮任务已中止',
      bannerDetail:
        '未处理的待审批操作已失效，待处理引导不再执行；此前已生效的工作区变更已保留。',
    }
  }

  return null
}

export function sortTaskInputs(inputs: readonly TaskInput[]): TaskInput[] {
  return [...inputs].sort((left, right) => {
    if (left.sequence !== right.sequence) {
      return left.sequence - right.sequence
    }
    return left.id.localeCompare(right.id)
  })
}

export function mergeTaskInputs(
  serverInputs: readonly TaskInput[] | null | undefined,
  optimisticInputs: readonly TaskInput[] | null | undefined = [],
): TaskInput[] {
  const byId = new Map<string, TaskInput>()
  for (const item of optimisticInputs ?? []) {
    if (!item || typeof item.id !== 'string' || !item.id.trim()) continue
    byId.set(item.task_id + ':' + item.id, item)
  }
  for (const item of serverInputs ?? []) {
    if (!item || typeof item.id !== 'string' || !item.id.trim()) continue
    byId.set(item.task_id + ':' + item.id, item)
  }
  return sortTaskInputs([...byId.values()])
}

export function upsertTaskInput(
  existing: readonly TaskInput[] | null | undefined,
  nextInput: TaskInput,
): TaskInput[] {
  return mergeTaskInputs([...(existing ?? []), nextInput])
}

export function haveTaskInputsChanged(
  previous: readonly TaskInput[] | null | undefined,
  next: readonly TaskInput[] | null | undefined,
): boolean {
  const prevList = previous ?? []
  const nextList = next ?? []
  if (prevList.length !== nextList.length) return true
  for (let idx = 0; idx < prevList.length; idx += 1) {
    const a = prevList[idx]
    const b = nextList[idx]
    if (
      a.id !== b.id ||
      a.kind !== b.kind ||
      a.text !== b.text ||
      a.status !== b.status ||
      a.sequence !== b.sequence ||
      a.after_turn_id !== b.after_turn_id
    ) {
      return true
    }
  }
  return false
}

export interface PartitionedTaskInputs {
  allInputs: TaskInput[]
  firstTaskTurnId: number | null
  beforeFirstTaskTurn: TaskInput[]
  afterTurnById: Readonly<Record<number, TaskInput[]>>
  trailing: TaskInput[]
}

export function partitionTaskInputs(
  turns: readonly Turn[],
  task: AgentTask | null | undefined,
  optimisticInputs: readonly TaskInput[] = [],
  history: readonly TaskInput[] = [],
): PartitionedTaskInputs {
  const allInputs = mergeTaskInputs(
    [...history, ...(task?.inputs ?? [])],
    optimisticInputs,
  )
  if (!allInputs.length) {
    return {
      allInputs: [],
      firstTaskTurnId: null,
      beforeFirstTaskTurn: [],
      afterTurnById: {},
      trailing: [],
    }
  }

  const turnIds = new Set<number>(turns.map((turn) => turn.id))
  const firstTaskTurn = task?.id
    ? (turns.find((turn) => turn.task_id === task.id) ?? null)
    : null
  const firstTaskTurnId = firstTaskTurn?.id ?? null

  const beforeFirstTaskTurn: TaskInput[] = []
  const afterTurnById: Record<number, TaskInput[]> = {}
  const trailing: TaskInput[] = []

  for (const item of allInputs) {
    if (item.after_turn_id !== null && turnIds.has(item.after_turn_id)) {
      const bucket = afterTurnById[item.after_turn_id] ?? []
      bucket.push(item)
      afterTurnById[item.after_turn_id] = bucket
      continue
    }
    if (
      item.after_turn_id === null &&
      firstTaskTurnId !== null &&
      item.status === 'processed'
    ) {
      beforeFirstTaskTurn.push(item)
      continue
    }
    trailing.push(item)
  }

  return {
    allInputs,
    firstTaskTurnId,
    beforeFirstTaskTurn,
    afterTurnById,
    trailing,
  }
}

export interface TaskInputDisplay {
  kindLabel: string
  statusLabel: string
  statusTone: TaskInputStatus
  detail: string
  canRestoreToComposer: boolean
}

export function describeTaskStatusLabel(
  status: AgentTaskStatus | null | undefined,
): string {
  if (status === 'verifying') return '核实中'
  if (status === 'waiting_approval') return '等待审批'
  if (status === 'waiting_continue') return '等待继续'
  if (status === 'waiting_input') return '等待补答'
  if (status === 'completed') return '已完成'
  if (status === 'stopped') return '已中止'
  if (status === 'running') return '执行中'
  return '状态已变更'
}

export function getTaskInputDisplay(
  input: TaskInput,
  taskStatus: AgentTaskStatus | null | undefined,
): TaskInputDisplay {
  const kindLabel = input.kind === 'answer' ? '补答' : '中途引导'

  if (input.sending) {
    return {
      kindLabel,
      statusLabel: '发送中',
      statusTone: 'pending',
      detail: '正在等待服务端确认。',
      canRestoreToComposer: false,
    }
  }

  if (input.status === 'processed') {
    return {
      kindLabel,
      statusLabel: '已处理',
      statusTone: 'processed',
      detail:
        input.kind === 'answer'
          ? '已纳入当前任务继续处理'
          : '已在步骤结束后纳入调整',
      canRestoreToComposer: false,
    }
  }

  if (input.status === 'pending') {
    if (taskStatus === 'stopped') {
      return {
        kindLabel,
        statusLabel: '已中止未执行',
        statusTone: 'unapplied',
        detail: '本轮任务已中止，该输入不再执行。',
        canRestoreToComposer: true,
      }
    }
    return {
      kindLabel,
      statusLabel: '待处理',
      statusTone: 'pending',
      detail:
        input.kind === 'answer'
          ? '已收到，正在继续原任务'
          : '已收到，当前步骤结束后调整',
      canRestoreToComposer: false,
    }
  }

  // status === 'unapplied'
  let detail = '该输入未应用到当前任务，已保留原文且未作为新请求发送。'
  if (taskStatus === 'waiting_approval') {
    detail = '输入到达时任务已进入审批，已保留原文且未作为新请求发送。'
  } else if (taskStatus === 'completed') {
    detail = '输入到达时任务已结束，已保留原文且未作为新请求发送。'
  } else if (taskStatus === 'stopped') {
    detail = '输入到达时任务已中止，已保留原文且未继续执行。'
  } else if (taskStatus === 'waiting_input') {
    detail = '输入到达时任务正在等待补答，请直接补答当前追问。'
  }

  return {
    kindLabel,
    statusLabel: '未应用',
    statusTone: 'unapplied',
    detail,
    canRestoreToComposer: true,
  }
}

export interface LateTaskInputNotice {
  input: TaskInput
  taskStatus: AgentTaskStatus
  title: string
  detail: string
}

export function buildLateTaskInputNotice(
  input: TaskInput,
  taskStatus: AgentTaskStatus,
): LateTaskInputNotice {
  const display = getTaskInputDisplay(input, taskStatus)
  const statusName = describeTaskStatusLabel(taskStatus)
  return {
    input,
    taskStatus,
    title: `${display.kindLabel}未应用 · 当前任务${statusName}`,
    detail: display.detail,
  }
}

export function findNewTurns(
  previousTurns: readonly Turn[],
  nextTurns: readonly Turn[],
): Turn[] {
  const seen = new Set<number>(previousTurns.map((turn) => turn.id))
  return nextTurns.filter((turn) => !seen.has(turn.id))
}

export function findNewlyApprovedActions(
  previousResolved: Readonly<Record<string, PendingAction>>,
  nextResolved: Readonly<Record<string, PendingAction>>,
): PendingAction[] {
  const newlyApproved: PendingAction[] = []
  for (const [id, action] of Object.entries(nextResolved)) {
    if (action.status !== 'approved') continue
    if (previousResolved[id]?.status === 'approved') continue
    newlyApproved.push(action)
  }
  return newlyApproved
}
