<script setup lang="ts">
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  ArrowUp,
  BookOpen,
  CalendarDays,
  Check,
  ChevronDown,
  FolderKanban,
  House,
  ImagePlus,
  Loader2,
  MessageSquarePlus,
  Monitor,
  Moon,
  PanelLeft,
  Pencil,
  Settings,
  Plus,
  RefreshCw,
  Settings2,
  Sparkles,
  Sun,
  Trash2,
  WifiOff,
  Wrench,
  X,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  shallowRef,
  useTemplateRef,
  watch,
} from 'vue'
import WorkspaceDialog from '../WorkspaceDialog.vue'
import V2MemoriesDialog from './V2MemoriesDialog.vue'
import V2RewindDialog from './V2RewindDialog.vue'
import V2ConfigEvalPanel from './config/V2ConfigEvalPanel.vue'
import V2KnowledgePanel from './knowledge/V2KnowledgePanel.vue'
import V2CandidatesPanel from './candidates/V2CandidatesPanel.vue'
import V2ViewingsPanel from './viewings/V2ViewingsPanel.vue'
import { ApiError } from '../http'
import {
  isSupportedImageFile,
  prepareImageAttachment,
  type PendingImage,
} from '../imageUpload'
import { MarkdownMessage } from '../markdown'
import { useTheme } from '../theme'
import {
  formatRelativeTime,
  timeBucketFor,
  type TimeBucket,
  type Workspace,
} from '../workspaces'
import { createWorkspaceFacts } from './workspaceFacts'
import { sameRewindScope } from './rewind'
import { independentApprovalHistory } from './approvalHistory'
import V2ApprovalCard from './V2ApprovalCard.vue'
import V2MessageItem from './V2MessageItem.vue'
import V2RecoveryNotice from './V2RecoveryNotice.vue'
import V2ToolProgressCard from './V2ToolProgressCard.vue'
import {
  beginWorkspaceTransition,
  createV2AsyncScope,
  reconcileDraftAfterSend,
  runCreateSession,
  runImagePickBatch,
  runWorkspaceLoad,
} from './composerGuard'
import { createV2SessionController } from './sessionController'
import {
  createTaskCommandRunner,
  submitRevision,
  submitSteering,
  submitStop,
} from './taskCommands'
import { createEmptySessionState, type V2SessionState } from './state'
import { buildOrderedToolProgress } from './toolDisplay'
import {
  readV2SavedSessionId,
  readV2SavedWorkspaceId,
  saveV2SessionId,
  saveV2WorkspaceId,
} from './storage'
import {
  archiveV2Session,
  createV2Session,
  fetchV2Status,
  listV2Sessions,
  renameV2Session,
} from './transport'
import {
  ACTIVE_TASK_STATUSES,
  MAX_V2_ATTACHMENTS,
  MAX_V2_TEXT_LENGTH,
  type MessageAttachmentInput,
  type SearchResultView,
  type SessionSummary,
  type V2Status,
  type RewindTarget,
} from './types'

const { theme, themeLabel, nextThemeLabel, cycleTheme } = useTheme()
const themeIcon = computed(() =>
  theme.value === 'light' ? Sun : theme.value === 'dark' ? Moon : Monitor,
)

const v2Status = ref<V2Status | null>(null)
const statusError = ref('')

const workspaces = ref<Workspace[]>([])
const knowledgePanelOpen = ref(false)
const candidatesPanelOpen = ref(false)
const viewingsPanelOpen = ref(false)
const configPanelOpen = ref(false)
const memoriesPanelOpen = ref(false)
const rewindMessageId = ref<number | null>(null)
const workspacesLoading = ref(true)
const workspaceId = ref('')
const wsMenuOpen = ref(false)
const wsMenuRoot = useTemplateRef<HTMLElement>('rail-ws-menu')
const workspaceDialogOpen = ref(false)
const editingWorkspace = ref<Workspace | null>(null)

const sessions = ref<SessionSummary[]>([])
const sessionsLoading = ref(false)
const sessionsError = ref('')
const creatingSession = ref(false)

const renamingId = ref<string | null>(null)
const renameDraft = ref('')
const renameSaving = ref(false)
const headerRenaming = ref(false)
const headerRenameDraft = ref('')
const headerRenameInput = useTemplateRef<HTMLInputElement>(
  'header-rename-input',
)
const archivingId = ref<string | null>(null)
const archiveBusy = ref(false)

const leftOpen = ref(true)
const isMobileViewport = ref(false)
let mobileMedia: MediaQueryList | null = null

const draft = ref('')
const taskCommandBusy = ref(false)
const taskCommandNotice = ref('')
const taskCommandError = ref('')
const pendingImages = ref<PendingImage[]>([])
const imageProcessing = ref(false)
const attachmentError = ref('')
const imageInput = useTemplateRef<HTMLInputElement>('image-file-input')
const composerInput = useTemplateRef<HTMLTextAreaElement>('composer-input')
const viewportEl = useTemplateRef<HTMLElement>('messages-viewport')

const controllerState = shallowRef<V2SessionState>(createEmptySessionState())
const controllerLoading = ref(false)
const controllerLoadingOlder = ref(false)
const controllerSending = ref(false)
const controllerError = ref('')

const asyncScope = createV2AsyncScope()
let activeImageBatchCount = 0

function syncControllerMeta() {
  controllerState.value = controller.state
  controllerLoading.value = controller.loading
  controllerLoadingOlder.value = controller.loadingOlder
  controllerSending.value = controller.sending
  controllerError.value = controller.errorMessage
}

function upsertSessionSummary(summary: SessionSummary) {
  if (summary.workspace_id !== workspaceId.value) return
  const existingIdx = sessions.value.findIndex((s) => s.id === summary.id)
  const next = [...sessions.value]
  if (existingIdx >= 0) {
    next[existingIdx] = summary
  } else {
    next.unshift(summary)
  }
  next.sort((a, b) => {
    const tDiff = Date.parse(b.updated_at) - Date.parse(a.updated_at)
    if (!Number.isNaN(tDiff) && tDiff !== 0) return tDiff
    return a.id.localeCompare(b.id)
  })
  sessions.value = next
}

const refreshFailure = '找房条件刷新失败，请重新同步。'
const workspaceFacts = createWorkspaceFacts(
  (rows) => {
    if (asyncScope.unmounted) return
    if (sessionsError.value === refreshFailure) sessionsError.value = ''
    workspaces.value = workspaces.value.map(
      (ws) => rows.find((row) => row.id === ws.id) ?? ws,
    )
  },
  () => {
    if (!asyncScope.unmounted) sessionsError.value = refreshFailure
  },
)

const controller = createV2SessionController({
  onChange: (state) => {
    if (asyncScope.unmounted) return
    workspaceFacts.observe(
      state.approvalHistory,
      state.session
        ? { sessionId: state.session.id, generation: state.historyGeneration }
        : undefined,
    )
    syncControllerMeta()
  },
  onSessionSummaryUpdated: (summary) => {
    if (!asyncScope.unmounted) upsertSessionSummary(summary)
  },
  onSessionMissing: (missingWsId, missingSessionId) => {
    saveV2SessionId(missingWsId, null)
    if (asyncScope.unmounted || missingWsId !== workspaceId.value) return
    sessions.value = sessions.value.filter(
      (item) => item.id !== missingSessionId,
    )
    if (controller.activeSessionId === missingSessionId) {
      resetComposer()
      controller.closeSession()
      syncControllerMeta()
    }
  },
})

let draftRevision = 0
const taskCommands = createTaskCommandRunner(
  () => ({
    workspaceId: workspaceId.value,
    sessionId: controller.activeSessionId,
    taskId: controllerState.value.activeTask?.id ?? null,
    historyGeneration: controllerState.value.historyGeneration,
    composerEpoch: asyncScope.composerEpoch,
    draftRevision,
  }),
  (busy) => {
    taskCommandBusy.value = busy
  },
)

function resetTaskCommands() {
  taskCommands.reset()
  taskCommandNotice.value = ''
  taskCommandError.value = ''
}

watch(
  draft,
  () => {
    draftRevision++
    taskCommands.forgetDraftRetry()
  },
  { flush: 'sync' },
)

watch(() => controllerState.value.historyGeneration, resetTaskCommands, {
  flush: 'sync',
})
watch(
  () => controllerState.value.activeTask?.id,
  (id) => {
    if (id) resetTaskCommands()
  },
  { flush: 'sync' },
)

const activeWorkspace = computed(
  () => workspaces.value.find((ws) => ws.id === workspaceId.value) ?? null,
)

const timeline = computed(() => {
  const { messages, approvalHistory, pendingApproval } = controllerState.value
  const cards = new Map(approvalHistory.map((card) => [card.id, card]))
  if (pendingApproval) cards.set(pendingApproval.id, pendingApproval)
  const entries: Array<
    (typeof messages)[number] | (typeof approvalHistory)[number]
  > = []
  const groups = new Map<number, typeof approvalHistory>()
  for (const card of cards.values()) {
    const key = card.trigger_message_id ?? -1
    const group = groups.get(key) ?? []
    group.push(card)
    groups.set(key, group)
  }
  for (const msg of messages) {
    entries.push(msg, ...(groups.get(msg.id) ?? []))
    groups.delete(msg.id)
  }
  return entries
})
const settledApprovals = computed(() =>
  independentApprovalHistory(
    controllerState.value.approvalHistory,
    new Set(
      timeline.value.flatMap((item) => ('role' in item ? [] : [item.id])),
    ),
  ),
)
const activeSession = computed(() => controllerState.value.session)

const isTaskActive = computed(() =>
  Boolean(
    controllerState.value.activeTask &&
    ACTIVE_TASK_STATUSES.has(controllerState.value.activeTask.status),
  ),
)

const isModelConfigured = computed(() => {
  if (statusError.value && !v2Status.value) return false
  return controllerState.value.modelConfigured
})

watch(workspaceId, () => {
  candidatesPanelOpen.value = false
  viewingsPanelOpen.value = false
  knowledgePanelOpen.value = false
  configPanelOpen.value = false
  memoriesPanelOpen.value = false
  rewindMessageId.value = null
})

watch(
  () => controllerState.value.session?.id,
  () => {
    rewindMessageId.value = null
  },
)

const modelConfigHint = computed(() => {
  if (statusError.value && !v2Status.value) return statusError.value
  return (
    controllerState.value.modelConfigHint ||
    v2Status.value?.model_config_hint ||
    '未配置对话模型：请在后端配置对话模型提供商与密钥后重试。工作区、房源、日程、记忆、技能与文档功能不受影响。'
  )
})

const groupedSessions = computed(() => {
  const order: TimeBucket[] = ['今天', '近 7 天', '更早']
  const buckets = new Map<TimeBucket, SessionSummary[]>()
  for (const label of order) buckets.set(label, [])
  for (const item of sessions.value) {
    const bucket = timeBucketFor(item.updated_at)
    buckets.get(bucket)?.push(item)
  }
  return order
    .map((label) => ({ label, items: buckets.get(label) ?? [] }))
    .filter((group) => group.items.length > 0)
})

const tempMessageList = computed(() =>
  Object.values(controllerState.value.tempMessages),
)

const toolProgressList = computed(() =>
  buildOrderedToolProgress(controllerState.value.toolProgress),
)

const composerDisabledReason = computed(() => {
  if (!activeWorkspace.value) return '请先创建或选择工作区'
  if (!activeSession.value) return '请先创建或选择会话'
  if (activeSession.value.archived) return '当前会话已归档，仅支持回查'
  if (!isModelConfigured.value) return '未配置对话模型，发送已禁用'
  if (controllerState.value.pendingApproval?.status === 'pending')
    return '输入修改要求并提交，或在审批卡上批准、拒绝'
  if (isTaskActive.value) return '输入补充要求并提交为中途引导'
  return ''
})

const canCompose = computed(() => composerDisabledReason.value === '')

const canSendTaskCommand = computed(() => {
  const task = controllerState.value.activeTask
  return Boolean(
    task &&
    ACTIVE_TASK_STATUSES.has(task.status) &&
    activeWorkspace.value &&
    activeSession.value &&
    !activeSession.value.archived &&
    isModelConfigured.value &&
    controllerState.value.connectionState === 'connected' &&
    !taskCommandBusy.value,
  )
})

const taskInboxItems = computed(() => {
  const taskId = controllerState.value.activeTask?.id
  if (!taskId) return []
  return controllerState.value.inboxItems
    .filter((item) => item.task_id === taskId)
    .sort((a, b) => a.id - b.id)
})

const canSend = computed(() => {
  if (
    (!canCompose.value && !canSendTaskCommand.value) ||
    controllerState.value.connectionState === 'syncing' ||
    controllerSending.value ||
    taskCommandBusy.value ||
    imageProcessing.value
  ) {
    return false
  }
  if (canSendTaskCommand.value) return draft.value.trim().length > 0
  return draft.value.trim().length > 0 || pendingImages.value.length > 0
})

const connectionLabel = computed(() => {
  switch (controllerState.value.connectionState) {
    case 'connected':
      return '实时同步'
    case 'connecting':
      return '连接中'
    case 'syncing':
      return '同步中'
    case 'disconnected':
      return '连接断开'
    case 'error':
      return '同步异常'
    default:
      return '未连接'
  }
})

const contextSummaryText = computed(() => {
  const metrics = controllerState.value.contextMetrics
  if (!metrics) return ''
  const latest = metrics.latest_input_tokens
  if (latest === null) {
    return `上下文预算 ${metrics.input_budget_tokens.toLocaleString()} Token`
  }
  return `上下文 ${latest.toLocaleString()} / ${metrics.input_budget_tokens.toLocaleString()} Token`
})

const workspaceCriteriaLabel = computed(() => {
  const ws = activeWorkspace.value
  if (!ws) return ''
  const parts: string[] = [ws.name]
  if (ws.city) parts.push(ws.city)
  if (ws.max_monthly_rent_cny) parts.push(`≤${ws.max_monthly_rent_cny} 元`)
  if (ws.lease_months) parts.push(`${ws.lease_months} 个月`)
  return parts.join(' · ')
})

const quickStarters = [
  {
    title: '发起找房需求',
    prompt: '帮我筛选适合的滨江一居室',
  },
  {
    title: '比较已知费用',
    prompt: '帮我梳理比较候选房源时需要核对的费用项',
  },
  {
    title: '看房前核对',
    prompt: '整理一下预约看房前需要确认的问题',
  },
] as const

function revokePendingImages() {
  for (const item of pendingImages.value) {
    URL.revokeObjectURL(item.previewUrl)
  }
  pendingImages.value = []
  attachmentError.value = ''
}

function resetComposer() {
  asyncScope.bumpComposer()
  resetTaskCommands()
  activeImageBatchCount = 0
  imageProcessing.value = false
  draft.value = ''
  revokePendingImages()
}

function clearSessionPanelState() {
  sessions.value = []
  sessionsError.value = ''
  sessionsLoading.value = false
  renamingId.value = null
  headerRenaming.value = false
  archivingId.value = null
  creatingSession.value = false
  renameSaving.value = false
  archiveBusy.value = false
}

function unbindWorkspaceSession() {
  asyncScope.bumpSessions()
  asyncScope.bumpSessionOpen()
  asyncScope.bumpCreateOp()
  asyncScope.bumpRenameOp()
  asyncScope.bumpArchiveOp()
  resetComposer()
  clearSessionPanelState()
  controller.closeSession()
  syncControllerMeta()
}

function buildAttachmentInputs(): MessageAttachmentInput[] {
  return pendingImages.value.map((item, idx) => {
    const ext = item.attachment.mime_type.split('/')[1] || 'png'
    return {
      filename: item.attachment.filename?.trim() || `image-${idx + 1}.${ext}`,
      mime_type: item.attachment.mime_type,
      data_base64: item.attachment.data_base64,
    }
  })
}

async function scrollToBottom() {
  await nextTick()
  const el = viewportEl.value
  if (!el) return
  el.scrollTop = el.scrollHeight
}

watch(
  () => [
    controllerState.value.messages.length,
    controllerState.value.pendingApproval?.id,
    toolProgressList.value
      .map(
        (item) =>
          `${item.key}:${item.status}:${item.completionOrder ?? ''}:${item.sourceStatuses.length}`,
      )
      .join(','),
    tempMessageList.value.map((item) => item.text.length).join(','),
  ],
  () => {
    const el = viewportEl.value
    if (!el || controllerLoadingOlder.value) return
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    if (distanceFromBottom < 180) {
      void scrollToBottom()
    }
  },
)

async function loadStatus() {
  statusError.value = ''
  try {
    const status = await fetchV2Status()
    if (asyncScope.unmounted) return
    v2Status.value = status
    controller.setModelStatus(status.model_configured, status.model_config_hint)
  } catch (cause) {
    if (asyncScope.unmounted) return
    const message =
      cause instanceof ApiError
        ? cause.message
        : '无法连接 V2 服务状态接口，请检查测试应用是否已启动。'
    statusError.value = message
    controller.setModelStatus(false, message)
  }
}

async function loadWorkspaces(preferredId?: string) {
  await runWorkspaceLoad({
    scope: asyncScope,
    preferredId,
    fetchList: workspaceFacts.read,
    readSavedWorkspaceId: readV2SavedWorkspaceId,
    saveWorkspaceId: saveV2WorkspaceId,
    getWorkspaceId: () => workspaceId.value,
    setWorkspaceId: (id) => {
      workspaceId.value = id
    },
    setWorkspaces: (list) => {
      workspaces.value = list
    },
    setLoading: (loading) => {
      workspacesLoading.value = loading
    },
    getBoundWorkspaceId: () => controller.activeWorkspaceId,
    hasActiveSession: () => Boolean(controller.activeSessionId),
    unbindController: unbindWorkspaceSession,
    loadSessions: (targetWsId) => loadSessions(targetWsId),
    onError: (cause) => {
      sessionsError.value =
        cause instanceof ApiError ? cause.message : '加载工作区失败。'
    },
  })
}

async function loadSessions(wsId: string, preferredSessionId?: string | null) {
  if (!wsId || wsId !== workspaceId.value) return
  if (
    controller.activeWorkspaceId !== null &&
    controller.activeWorkspaceId !== wsId
  ) {
    unbindWorkspaceSession()
  }
  const myEpoch = asyncScope.bumpSessions()
  sessionsLoading.value = true
  sessionsError.value = ''
  try {
    const list = await listV2Sessions(wsId)
    if (
      asyncScope.unmounted ||
      myEpoch !== asyncScope.sessionsEpoch ||
      wsId !== workspaceId.value
    ) {
      return
    }
    sessions.value = list

    const candidateId = preferredSessionId ?? readV2SavedSessionId(wsId)
    const matched = candidateId
      ? list.find((item) => item.id === candidateId)
      : null
    if (candidateId && !matched) {
      // Clear stale saved session ID cleanly when missing from DB (D6).
      saveV2SessionId(wsId, null)
    }
    const target = matched ?? list[0] ?? null
    if (target) {
      await openSession(target.id)
    } else {
      resetComposer()
      controller.closeSession()
      syncControllerMeta()
    }
  } catch (cause) {
    if (
      asyncScope.unmounted ||
      myEpoch !== asyncScope.sessionsEpoch ||
      wsId !== workspaceId.value
    ) {
      return
    }
    sessionsError.value =
      cause instanceof ApiError ? cause.message : '加载会话列表失败。'
  } finally {
    if (!asyncScope.unmounted && myEpoch === asyncScope.sessionsEpoch) {
      sessionsLoading.value = false
    }
  }
}

async function selectWorkspace(wsId: string) {
  wsMenuOpen.value = false
  if (wsId === workspaceId.value) return
  beginWorkspaceTransition({
    scope: asyncScope,
    nextWorkspaceId: wsId,
    resetComposer,
    clearSessions: clearSessionPanelState,
    closeController: () => {
      controller.closeSession()
      syncControllerMeta()
    },
    setWorkspaceId: (id) => {
      workspaceId.value = id
    },
    saveWorkspaceId: saveV2WorkspaceId,
  })
  await loadSessions(wsId)
}

async function openSession(sessionId: string): Promise<boolean> {
  const targetWsId = workspaceId.value
  if (!targetWsId) return false
  if (
    controller.activeWorkspaceId === targetWsId &&
    controller.activeSessionId === sessionId &&
    controllerState.value.session
  ) {
    if (isMobileViewport.value) leftOpen.value = false
    return true
  }
  const myOpenEpoch = asyncScope.bumpSessionOpen()
  resetComposer()
  renamingId.value = null
  headerRenaming.value = false
  archivingId.value = null
  saveV2SessionId(targetWsId, sessionId)
  if (isMobileViewport.value) leftOpen.value = false
  const ok = await controller.openSession(targetWsId, sessionId)
  if (
    asyncScope.unmounted ||
    myOpenEpoch !== asyncScope.sessionOpenEpoch ||
    workspaceId.value !== targetWsId
  ) {
    return false
  }
  syncControllerMeta()
  if (ok) {
    void scrollToBottom()
  }
  return ok
}

async function handleCreateSession() {
  if (!workspaceId.value || creatingSession.value) return
  const targetWsId = workspaceId.value
  sessionsError.value = ''
  await runCreateSession({
    scope: asyncScope,
    workspaceId: targetWsId,
    getWorkspaceId: () => workspaceId.value,
    create: () => createV2Session(targetWsId, ''),
    setCreating: (val) => {
      creatingSession.value = val
    },
    onUpsert: upsertSessionSummary,
    onOpen: (sessionId) => openSession(sessionId),
    onFocus: async () => {
      await nextTick()
      if (canCompose.value) composerInput.value?.focus()
    },
    onError: (cause) => {
      sessionsError.value =
        cause instanceof ApiError ? cause.message : '创建会话失败。'
    },
  })
}

function startRailRename(item: SessionSummary) {
  renamingId.value = item.id
  renameDraft.value = item.title
  archivingId.value = null
}

async function submitRailRename(item: SessionSummary) {
  if (renameSaving.value || !workspaceId.value) return
  const targetWsId = workspaceId.value
  const mySessionsEpoch = asyncScope.sessionsEpoch
  const myRenameOp = asyncScope.bumpRenameOp()
  const title = renameDraft.value.trim()
  renameSaving.value = true
  sessionsError.value = ''
  try {
    const updated = await renameV2Session(targetWsId, item.id, title)
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    upsertSessionSummary(updated)
    controller.updateSessionMeta(updated)
    if (renamingId.value === item.id) {
      renamingId.value = null
    }
  } catch (cause) {
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    sessionsError.value =
      cause instanceof ApiError ? cause.message : '重命名会话失败。'
    if (cause instanceof ApiError && cause.status === 409) {
      await loadSessions(targetWsId, controller.activeSessionId)
    }
  } finally {
    if (!asyncScope.unmounted && asyncScope.renameOpEpoch === myRenameOp) {
      renameSaving.value = false
    }
  }
}

async function startHeaderRename() {
  if (!activeSession.value || activeSession.value.archived) return
  headerRenaming.value = true
  headerRenameDraft.value = activeSession.value.title
  await nextTick()
  headerRenameInput.value?.select()
}

async function submitHeaderRename() {
  if (!activeSession.value || !workspaceId.value || renameSaving.value) return
  const targetWsId = workspaceId.value
  const targetSessionId = activeSession.value.id
  const mySessionsEpoch = asyncScope.sessionsEpoch
  const myRenameOp = asyncScope.bumpRenameOp()
  renameSaving.value = true
  sessionsError.value = ''
  try {
    const updated = await renameV2Session(
      targetWsId,
      targetSessionId,
      headerRenameDraft.value.trim(),
    )
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    upsertSessionSummary(updated)
    controller.updateSessionMeta(updated)
    if (controller.activeSessionId === targetSessionId) {
      headerRenaming.value = false
    }
  } catch (cause) {
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    sessionsError.value =
      cause instanceof ApiError ? cause.message : '重命名会话失败。'
  } finally {
    if (!asyncScope.unmounted && asyncScope.renameOpEpoch === myRenameOp) {
      renameSaving.value = false
    }
  }
}

async function confirmArchive(item: SessionSummary) {
  if (!workspaceId.value || archiveBusy.value) return
  const targetWsId = workspaceId.value
  const mySessionsEpoch = asyncScope.sessionsEpoch
  const myArchiveOp = asyncScope.bumpArchiveOp()
  archiveBusy.value = true
  sessionsError.value = ''
  try {
    await archiveV2Session(targetWsId, item.id)
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    if (archivingId.value === item.id) {
      archivingId.value = null
    }
    sessions.value = sessions.value.filter((entry) => entry.id !== item.id)
    if (controller.activeSessionId === item.id) {
      saveV2SessionId(targetWsId, null)
      resetComposer()
      controller.closeSession()
      syncControllerMeta()
      const next = sessions.value[0]
      if (next) {
        await openSession(next.id)
      }
    }
  } catch (cause) {
    if (
      asyncScope.unmounted ||
      workspaceId.value !== targetWsId ||
      asyncScope.sessionsEpoch !== mySessionsEpoch
    ) {
      return
    }
    sessionsError.value =
      cause instanceof ApiError ? cause.message : '归档会话失败。'
  } finally {
    if (!asyncScope.unmounted && asyncScope.archiveOpEpoch === myArchiveOp) {
      archiveBusy.value = false
    }
  }
}

async function handleLoadOlder() {
  const el = viewportEl.value
  const prevHeight = el?.scrollHeight ?? 0
  const prevTop = el?.scrollTop ?? 0
  const ok = await controller.loadOlderMessages()
  syncControllerMeta()
  if (ok && el) {
    await nextTick()
    el.scrollTop = prevTop + (el.scrollHeight - prevHeight)
  }
}

async function handleSyncNow() {
  await controller.syncNow()
  syncControllerMeta()
}

async function handleInitiatePlatformSave(payload: {
  sessionId: string
  historyGeneration: number
  result: SearchResultView
  snapshotIds: string[]
}) {
  if (
    !canCompose.value ||
    controllerSending.value ||
    controllerState.value.connectionState !== 'connected'
  ) {
    return
  }
  const outcome = await controller.initiatePlatformSave(payload)
  if (asyncScope.unmounted) return
  syncControllerMeta()
  if (outcome.ok) {
    void scrollToBottom()
  }
}

async function handleSend() {
  if (isTaskActive.value || pendingTaskTextCommand()) {
    await handleTaskCommandSend()
    return
  }
  if (
    !canSend.value ||
    !activeWorkspace.value ||
    controller.activeWorkspaceId !== workspaceId.value ||
    !controller.activeSessionId
  ) {
    return
  }
  const sentWorkspaceId = workspaceId.value
  const sentSessionId = controller.activeSessionId
  const sentComposerEpoch = asyncScope.composerEpoch
  const textToSend = draft.value
  const sentImageIds = pendingImages.value.map((item) => item.id)
  const attachments = buildAttachmentInputs()
  const outcome = await controller.sendMessage(textToSend, attachments)
  if (asyncScope.unmounted) return
  syncControllerMeta()
  if (
    outcome.ok &&
    outcome.clearInput &&
    sentComposerEpoch === asyncScope.composerEpoch &&
    workspaceId.value === sentWorkspaceId &&
    controller.activeSessionId === sentSessionId
  ) {
    const reconciled = reconcileDraftAfterSend(
      draft.value,
      pendingImages.value,
      { text: textToSend, imageIds: sentImageIds },
      (url) => URL.revokeObjectURL(url),
    )
    draft.value = reconciled.draft
    pendingImages.value = reconciled.images
    void scrollToBottom()
  }
}

function pendingTaskTextCommand() {
  const approval = controllerState.value.pendingApproval
  return taskCommands.pendingTextCommand(
    draft.value.trim(),
    approval?.status === 'pending' ? approval.id : null,
  )
}

async function handleTaskCommandSend() {
  const task = controllerState.value.activeTask
  const wsId = workspaceId.value
  const sessionId = controller.activeSessionId
  const rawText = draft.value
  const text = rawText.trim()
  const retry = pendingTaskTextCommand()
  if (
    !wsId ||
    !sessionId ||
    !text ||
    !canSend.value ||
    (!canSendTaskCommand.value && !retry) ||
    taskCommandBusy.value ||
    !activeWorkspace.value ||
    !activeSession.value ||
    activeSession.value.archived ||
    !isModelConfigured.value ||
    controllerState.value.connectionState !== 'connected' ||
    controller.activeWorkspaceId !== wsId
  )
    return
  const approval = controllerState.value.pendingApproval
  const taskId = retry?.taskId ?? task?.id
  if (!taskId) return
  const command =
    retry?.command ??
    (approval?.status === 'pending' && task?.status === 'waiting_approval'
      ? { kind: 'revise' as const, approvalId: approval.id, text }
      : task?.status === 'running'
        ? { kind: 'steer' as const, text }
        : null)
  if (!command) return
  taskCommandError.value = ''
  taskCommandNotice.value = ''
  const generation = controllerState.value.historyGeneration
  const handlers = taskCommandHandlers()
  const clearSentDraft = (sameDraft: boolean) => {
    if (sameDraft && draft.value === rawText) draft.value = ''
  }
  if (command.kind === 'revise') {
    await taskCommands.run(
      command,
      (requestId) =>
        submitRevision(wsId, sessionId, {
          task_id: taskId,
          approval_id: command.approvalId,
          history_generation: generation,
          client_request_id: requestId,
          text,
        }),
      {
        ...handlers,
        onSuccess: (_receipt, sameDraft) => {
          clearSentDraft(sameDraft)
          taskCommandNotice.value = '修改要求已提交，助手正在按新要求重新规划。'
        },
      },
      retry?.taskId,
    )
  } else {
    await taskCommands.run(
      command,
      (requestId) =>
        submitSteering(wsId, sessionId, {
          task_id: taskId,
          history_generation: generation,
          client_request_id: requestId,
          text,
        }),
      {
        ...handlers,
        onSuccess: (receipt, sameDraft) => {
          clearSentDraft(sameDraft)
          taskCommandNotice.value = receipt.deduplicated
            ? '这条中途引导已收到，助手会按原顺序处理。'
            : '中途引导已收到，当前步骤结束后逐条处理。'
        },
      },
      retry?.taskId,
    )
  }
}

function taskCommandHandlers() {
  return {
    onError: (cause: unknown) => {
      if (cause instanceof ApiError && cause.status === 409) {
        taskCommandError.value =
          cause.code === 'approval_pending'
            ? '当前已有待审批卡，请修改要求后重新提交。'
            : `任务状态已变化，请核对并修改要求后重试。${cause.message}`
      } else {
        taskCommandError.value =
          cause instanceof ApiError
            ? cause.message
            : '提交任务要求失败，输入仍保留；请同步后核对。'
      }
    },
    sync: () => controller.syncNow(),
    onSynced: syncControllerMeta,
  }
}

async function handleStopTask() {
  const task = controllerState.value.activeTask
  const wsId = workspaceId.value
  const sessionId = controller.activeSessionId
  if (
    !task ||
    !wsId ||
    !sessionId ||
    taskCommandBusy.value ||
    controller.activeWorkspaceId !== wsId
  )
    return
  taskCommandError.value = ''
  taskCommandNotice.value = ''
  const generation = controllerState.value.historyGeneration
  await taskCommands.run(
    { kind: 'stop' },
    (requestId) =>
      submitStop(wsId, sessionId, {
        task_id: task.id,
        history_generation: generation,
        client_request_id: requestId,
      }),
    {
      ...taskCommandHandlers(),
      onSuccess: (receipt) => {
        taskCommandNotice.value =
          receipt.task.status === 'stopped'
            ? '本轮任务已停止，已生效的变更会保留。'
            : '已收到停止请求，当前操作完成后将停止后续步骤。'
      },
      onError: (cause) => {
        taskCommandError.value =
          cause instanceof ApiError
            ? cause.message
            : '停止请求未能确认，请同步会话核对实际进度。'
      },
    },
  )
}

function handleComposerKeydown(event: KeyboardEvent) {
  if (event.isComposing || event.key !== 'Enter' || event.shiftKey) return
  event.preventDefault()
  void handleSend()
}

async function applyStarter(prompt: string) {
  if (!canCompose.value) return
  draft.value = prompt
  await handleSend()
}

async function handleImagePicked(event: Event) {
  const input = event.target as HTMLInputElement
  const files = input.files ? [...input.files] : []
  input.value = ''
  if (!files.length || !canCompose.value) return

  const myComposerEpoch = asyncScope.composerEpoch
  const targetWorkspaceId = workspaceId.value
  const targetSessionId = controller.activeSessionId
  const isCurrent = () =>
    !asyncScope.unmounted &&
    myComposerEpoch === asyncScope.composerEpoch &&
    workspaceId.value === targetWorkspaceId &&
    controller.activeSessionId === targetSessionId

  attachmentError.value = ''
  activeImageBatchCount += 1
  imageProcessing.value = true
  try {
    await runImagePickBatch({
      files,
      maxAttachments: MAX_V2_ATTACHMENTS,
      isSupported: isSupportedImageFile,
      prepare: prepareImageAttachment,
      revokeUrl: (url) => URL.revokeObjectURL(url),
      isCurrent,
      getCurrentCount: () => pendingImages.value.length,
      onAppend: (prepared) => {
        pendingImages.value = [...pendingImages.value, prepared]
      },
      onError: (message) => {
        attachmentError.value = message
      },
    })
  } finally {
    if (!asyncScope.unmounted && myComposerEpoch === asyncScope.composerEpoch) {
      activeImageBatchCount = Math.max(0, activeImageBatchCount - 1)
      imageProcessing.value = activeImageBatchCount > 0
    }
  }
}

function removePendingImage(id: string) {
  const target = pendingImages.value.find((item) => item.id === id)
  if (target) URL.revokeObjectURL(target.previewUrl)
  pendingImages.value = pendingImages.value.filter((item) => item.id !== id)
  attachmentError.value = ''
}

function openWorkspaceDialog(ws: Workspace | null) {
  wsMenuOpen.value = false
  editingWorkspace.value = ws
  workspaceDialogOpen.value = true
}

function handleVerifyWorkspace(
  target: 'candidates' | 'viewings' | 'workspace',
) {
  if (!activeWorkspace.value) return
  if (target === 'candidates') {
    candidatesPanelOpen.value = true
    return
  }
  if (target === 'viewings') {
    viewingsPanelOpen.value = true
    return
  }
  openWorkspaceDialog(activeWorkspace.value)
}

function navigateRewindTarget(target: RewindTarget) {
  if (target === 'memories') {
    memoriesPanelOpen.value = true
  } else {
    handleVerifyWorkspace(target)
  }
}

async function handleRewound(text: string) {
  const sessionId = controller.activeSessionId
  if (!sessionId) return
  const scope = { workspaceId: workspaceId.value, sessionId }
  rewindMessageId.value = null
  resetComposer()
  const composerEpoch = asyncScope.composerEpoch
  draft.value = text
  void controller.syncNow()
  await nextTick()
  if (
    composerEpoch !== asyncScope.composerEpoch ||
    !controller.activeSessionId ||
    !sameRewindScope(scope, {
      workspaceId: workspaceId.value,
      sessionId: controller.activeSessionId,
    })
  )
    return
  composerInput.value?.focus()
}

// WorkspaceDialog submits all fields. Keep its draft intact and only let
// its own submit handler run after checking the snapshot it opened with.
const checkingForms = new WeakSet<HTMLFormElement>()
let verifiedForm: HTMLFormElement | null = null
async function guardWorkspaceSubmit(event: SubmitEvent) {
  const form = event.target
  const original = editingWorkspace.value
  if (!original || !(form instanceof HTMLFormElement) || form === verifiedForm)
    return
  event.preventDefault()
  event.stopPropagation()
  if (checkingForms.has(form)) return
  checkingForms.add(form)
  try {
    let message = ''
    try {
      if (!(await workspaceFacts.checkEdit(original))) {
        message =
          '工作区条件已变更，请保留你的修改并重新打开编辑框核对后再保存。'
      }
    } catch {
      message = '无法核对最新找房条件，请稍后重试。'
    }
    if (
      !form.isConnected ||
      !workspaceDialogOpen.value ||
      editingWorkspace.value !== original
    )
      return
    if (message) {
      const input = form.querySelector<HTMLInputElement>('input[name="name"]')
      input?.setCustomValidity(message)
      input?.reportValidity()
      input?.setCustomValidity('')
      return
    }
    verifiedForm = form
    form.requestSubmit()
  } finally {
    verifiedForm = null
    checkingForms.delete(form)
  }
}

async function handleWorkspaceSaved(saved: Workspace, isNew: boolean) {
  if (isNew) {
    beginWorkspaceTransition({
      scope: asyncScope,
      nextWorkspaceId: saved.id,
      resetComposer,
      clearSessions: clearSessionPanelState,
      closeController: () => {
        controller.closeSession()
        syncControllerMeta()
      },
      setWorkspaceId: (id) => {
        workspaceId.value = id
      },
      saveWorkspaceId: saveV2WorkspaceId,
    })
    workspaces.value = [
      ...workspaces.value.filter((ws) => ws.id !== saved.id),
      saved,
    ]
    await loadWorkspaces(saved.id)
    return
  }

  workspaces.value = workspaces.value.map((ws) =>
    ws.id === saved.id ? saved : ws,
  )
  await loadWorkspaces(workspaceId.value || saved.id)
}

async function handleWorkspaceDeleted(deletedId: string) {
  saveV2SessionId(deletedId, null)
  const remaining = workspaces.value.filter((ws) => ws.id !== deletedId)
  workspaces.value = remaining
  const fallback = remaining[0]?.id ?? undefined

  if (
    deletedId === workspaceId.value ||
    deletedId === controller.activeWorkspaceId
  ) {
    beginWorkspaceTransition({
      scope: asyncScope,
      nextWorkspaceId: null,
      resetComposer,
      clearSessions: clearSessionPanelState,
      closeController: () => {
        controller.closeSession()
        syncControllerMeta()
      },
      setWorkspaceId: (id) => {
        workspaceId.value = id
      },
      saveWorkspaceId: saveV2WorkspaceId,
    })
    await loadWorkspaces(fallback)
    return
  }

  if (readV2SavedWorkspaceId() === deletedId) {
    saveV2WorkspaceId(null)
  }
  await loadWorkspaces(workspaceId.value || fallback)
}

function handleDocumentPointerDown(event: PointerEvent) {
  if (!wsMenuOpen.value) return
  const target = event.target as Node | null
  if (target && wsMenuRoot.value && !wsMenuRoot.value.contains(target)) {
    wsMenuOpen.value = false
  }
}

function handleViewportChange() {
  const mobile = mobileMedia?.matches ?? false
  isMobileViewport.value = mobile
  leftOpen.value = !mobile
}

onMounted(() => {
  if (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function'
  ) {
    mobileMedia = window.matchMedia('(max-width: 52rem)')
    handleViewportChange()
    mobileMedia.addEventListener('change', handleViewportChange)
  }
  document.addEventListener('pointerdown', handleDocumentPointerDown)
  void loadStatus().finally(() => {
    if (!asyncScope.unmounted) {
      void loadWorkspaces()
    }
  })
})

onBeforeUnmount(() => {
  asyncScope.dispose()
  mobileMedia?.removeEventListener('change', handleViewportChange)
  document.removeEventListener('pointerdown', handleDocumentPointerDown)
  resetComposer()
  controller.dispose()
})
</script>

<template>
  <header class="app-header">
    <div class="shell app-bar v2-top-bar">
      <div class="app-brand-group">
        <a class="app-name" href="/v2.html">
          <span class="taste-mark" aria-hidden="true"></span>
          <span class="app-name-text">租房 Agent</span>
        </a>
        <span class="v2-engine-badge">V2 会话</span>
      </div>

      <div class="v2-top-status">
        <span class="agent-mode-pill" :class="{ 'is-live': isModelConfigured }">
          <span class="agent-mode-dot" aria-hidden="true"></span>
          <span>{{ isModelConfigured ? '模型已配置' : '未配置模型' }}</span>
        </span>
        <span v-if="v2Status" class="v2-engine-badge">
          {{ v2Status.db_backend.toUpperCase() }}
        </span>
      </div>

      <div class="app-actions">
        <button
          type="button"
          class="app-utility v2-header-tool-btn"
          aria-label="打开看房日程"
          title="看房日程"
          :disabled="!activeWorkspace"
          @click="viewingsPanelOpen = true"
        >
          <CalendarDays :size="17" aria-hidden="true" />
          <span class="v2-header-tool-label">看房日程</span>
        </button>
        <button
          type="button"
          class="app-utility v2-header-tool-btn"
          aria-label="打开候选房源"
          title="候选房源"
          :disabled="!activeWorkspace"
          @click="candidatesPanelOpen = true"
        >
          <House :size="17" aria-hidden="true" />
          <span class="v2-header-tool-label">候选房源</span>
        </button>
        <button
          type="button"
          class="app-utility v2-header-tool-btn"
          aria-label="打开租房法规库与工作区文档"
          title="法规与文档"
          :disabled="!activeWorkspace"
          @click="knowledgePanelOpen = true"
        >
          <BookOpen :size="17" aria-hidden="true" />
          <span class="v2-header-tool-label">法规与文档</span>
        </button>
        <button
          type="button"
          class="app-utility v2-header-tool-btn"
          aria-label="查看模型配置与评测报告"
          title="配置与评测"
          @click="configPanelOpen = true"
        >
          <Settings :size="17" aria-hidden="true" />
          <span class="v2-header-tool-label">配置与评测</span>
        </button>
        <a class="app-utility" href="/" aria-label="返回 V1">
          <ArrowLeft :size="15" aria-hidden="true" />
          <span class="app-utility-label">返回 V1</span>
        </a>
        <button
          type="button"
          class="theme-toggle"
          :aria-label="`当前主题：${themeLabel}，切换为${nextThemeLabel}`"
          :title="`当前：${themeLabel}`"
          @click="cycleTheme"
        >
          <span class="theme-ico">
            <component :is="themeIcon" :size="16" aria-hidden="true" />
          </span>
        </button>
      </div>
    </div>
  </header>

  <main class="shell agent-page v2-page" tabindex="-1">
    <div
      class="agent-shell is-right-collapsed v2-shell"
      :class="{ 'is-left-collapsed': !leftOpen && !isMobileViewport }"
    >
      <div
        v-if="isMobileViewport && leftOpen"
        class="v2-rail-backdrop"
        aria-hidden="true"
        @click="leftOpen = false"
      ></div>

      <aside
        class="agent-left-rail"
        :class="{
          'is-collapsed': !leftOpen && !isMobileViewport,
          'is-open': leftOpen && isMobileViewport,
        }"
        aria-label="工作区与会话列表"
      >
        <div ref="rail-ws-menu" class="agent-left-ws-bar">
          <button
            type="button"
            class="agent-ws-trigger"
            aria-haspopup="listbox"
            :aria-expanded="wsMenuOpen"
            @click="wsMenuOpen = !wsMenuOpen"
          >
            <span class="agent-ws-icon" aria-hidden="true">
              <FolderKanban :size="14" />
            </span>
            <span class="agent-ws-copy">
              <span class="agent-ws-name">
                {{ activeWorkspace?.name || '暂无工作区' }}
              </span>
              <span class="agent-ws-sub">
                {{
                  activeWorkspace?.city ||
                  (workspacesLoading ? '加载中…' : '点击选择或新建')
                }}
              </span>
            </span>
            <ChevronDown
              :size="15"
              class="agent-ws-chevron"
              :class="{ rotated: wsMenuOpen }"
              aria-hidden="true"
            />
          </button>

          <button
            v-if="activeWorkspace"
            type="button"
            class="agent-icon-subtle"
            title="编辑当前工作区"
            aria-label="编辑当前工作区"
            @click="openWorkspaceDialog(activeWorkspace)"
          >
            <Settings2 :size="15" aria-hidden="true" />
          </button>

          <div
            v-if="wsMenuOpen"
            class="agent-ws-popover liquid-glass-panel"
            role="menu"
          >
            <ul class="agent-ws-list" role="listbox" aria-label="选择工作区">
              <li v-for="ws in workspaces" :key="ws.id" role="presentation">
                <button
                  type="button"
                  role="option"
                  class="agent-ws-option"
                  :aria-checked="ws.id === workspaceId"
                  :aria-selected="ws.id === workspaceId"
                  @click="selectWorkspace(ws.id)"
                >
                  <span class="agent-ws-option-main">
                    <span class="agent-ws-option-name">{{ ws.name }}</span>
                    <span class="agent-ws-option-meta">
                      {{ ws.city || '未设城市' }} ·
                      {{ ws.session_count }} 个会话
                    </span>
                  </span>
                  <Check
                    v-if="ws.id === workspaceId"
                    :size="15"
                    class="agent-ws-check"
                    aria-hidden="true"
                  />
                </button>
              </li>
            </ul>
            <button
              type="button"
              class="agent-ws-create-btn"
              @click="openWorkspaceDialog(null)"
            >
              <Plus :size="14" aria-hidden="true" />
              新建工作区
            </button>
          </div>
        </div>

        <div class="agent-left-action">
          <button
            type="button"
            class="agent-new-thread-btn secondary"
            :disabled="!activeWorkspace || creatingSession"
            @click="handleCreateSession"
          >
            <Loader2
              v-if="creatingSession"
              :size="15"
              class="spin-icon"
              aria-hidden="true"
            />
            <MessageSquarePlus v-else :size="15" aria-hidden="true" />
            <span>新建会话</span>
          </button>
        </div>

        <div class="agent-thread-scroll">
          <div v-if="sessionsError" class="v2-notice-banner is-warning">
            <AlertCircle :size="14" aria-hidden="true" />
            <div class="v2-notice-banner-copy">
              <span>{{ sessionsError }}</span>
            </div>
          </div>

          <div
            v-if="workspacesLoading || sessionsLoading"
            class="agent-thread-loading"
          >
            <Loader2 :size="18" class="spin-icon" aria-hidden="true" />
            <span>加载会话列表…</span>
          </div>

          <div v-else-if="!activeWorkspace" class="agent-thread-empty">
            <span class="agent-thread-empty-title">还没有工作区</span>
            <span class="agent-thread-empty-hint">
              先创建一个工作区来保存城市、预算与会话记录。
            </span>
            <button
              type="button"
              class="v2-ws-empty-btn"
              @click="openWorkspaceDialog(null)"
            >
              <Plus :size="14" aria-hidden="true" />
              创建工作区
            </button>
          </div>

          <div v-else-if="sessions.length === 0" class="agent-thread-empty">
            <span class="agent-thread-empty-title">当前工作区暂无会话</span>
            <span class="agent-thread-empty-hint">
              点击上方「新建会话」开始 V2 对话。
            </span>
          </div>

          <div v-else class="agent-thread-groups">
            <section
              v-for="group in groupedSessions"
              :key="group.label"
              class="agent-thread-group"
            >
              <h3 class="agent-thread-group-label">{{ group.label }}</h3>
              <ul class="agent-thread-list">
                <li
                  v-for="item in group.items"
                  :key="item.id"
                  class="agent-thread-row"
                  :class="{ 'is-active': item.id === activeSession?.id }"
                  :data-session-id="item.id"
                >
                  <form
                    v-if="renamingId === item.id"
                    class="agent-thread-rename-form"
                    @submit.prevent="submitRailRename(item)"
                  >
                    <input
                      v-model="renameDraft"
                      type="text"
                      maxlength="120"
                      aria-label="新会话标题"
                      placeholder="输入会话标题"
                      :disabled="renameSaving"
                      @keydown.esc="renamingId = null"
                      @blur="renamingId = null"
                    />
                  </form>

                  <div
                    v-else-if="archivingId === item.id"
                    class="agent-thread-delete-bar"
                  >
                    <span>归档此会话？</span>
                    <div class="agent-thread-delete-actions">
                      <button
                        type="button"
                        class="agent-mini-danger"
                        :disabled="archiveBusy"
                        @click="confirmArchive(item)"
                      >
                        归档
                      </button>
                      <button
                        type="button"
                        class="agent-mini-cancel"
                        :disabled="archiveBusy"
                        @click="archivingId = null"
                      >
                        取消
                      </button>
                    </div>
                  </div>

                  <template v-else>
                    <button
                      type="button"
                      class="agent-thread-select"
                      :aria-current="
                        item.id === activeSession?.id ? 'page' : undefined
                      "
                      @click="openSession(item.id)"
                    >
                      <span class="agent-thread-top">
                        <span class="agent-thread-title">
                          {{ item.title || '新会话' }}
                        </span>
                        <span
                          v-if="item.history_generation > 0"
                          class="v2-gen-chip"
                        >
                          G{{ item.history_generation }}
                        </span>
                      </span>
                      <span class="agent-thread-meta">
                        <span class="agent-thread-preview">{{ item.id }}</span>
                        <span class="agent-thread-time">
                          {{ formatRelativeTime(item.updated_at) }}
                        </span>
                      </span>
                    </button>

                    <div class="agent-thread-actions">
                      <button
                        type="button"
                        class="agent-row-icon-btn"
                        aria-label="重命名会话"
                        title="重命名"
                        @click.stop="startRailRename(item)"
                      >
                        <Pencil :size="13" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        class="agent-row-icon-btn is-danger"
                        aria-label="归档会话"
                        title="归档"
                        @click.stop="archivingId = item.id"
                      >
                        <Trash2 :size="13" aria-hidden="true" />
                      </button>
                    </div>
                  </template>
                </li>
              </ul>
            </section>
          </div>
        </div>
      </aside>

      <section class="agent-main" aria-label="V2 会话内容">
        <div class="agent-header">
          <div class="agent-header-left">
            <button
              type="button"
              class="agent-icon-subtle"
              :aria-label="leftOpen ? '收起会话列表' : '展开会话列表'"
              :title="leftOpen ? '收起侧栏' : '展开侧栏'"
              @click="leftOpen = !leftOpen"
            >
              <PanelLeft :size="17" aria-hidden="true" />
            </button>

            <div class="agent-thread-heading">
              <form
                v-if="headerRenaming"
                class="agent-header-rename-form"
                @submit.prevent="submitHeaderRename"
              >
                <input
                  ref="header-rename-input"
                  v-model="headerRenameDraft"
                  type="text"
                  maxlength="120"
                  aria-label="编辑会话标题"
                  :disabled="renameSaving"
                  @keydown.esc="headerRenaming = false"
                  @blur="headerRenaming = false"
                />
              </form>
              <template v-else>
                <h1 class="agent-header-title">
                  {{
                    activeSession
                      ? activeSession.title || '新会话'
                      : 'V2 会话工作台'
                  }}
                </h1>
                <button
                  v-if="activeSession && !activeSession.archived"
                  type="button"
                  class="agent-title-edit-btn"
                  aria-label="重命名当前会话"
                  @click="startHeaderRename"
                >
                  <Pencil :size="13" aria-hidden="true" />
                </button>
              </template>
            </div>
          </div>

          <div class="v2-header-status">
            <span
              v-if="activeSession && controllerState.historyGeneration > 0"
              class="v2-gen-chip"
              :data-history-generation="controllerState.historyGeneration"
            >
              代次 {{ controllerState.historyGeneration }}
            </span>

            <span
              v-if="controllerState.activeTask"
              class="agent-task-pill"
              :class="
                controllerState.activeTask.status === 'waiting_approval'
                  ? 'is-waiting'
                  : 'is-running'
              "
              :data-task-status="controllerState.activeTask.status"
            >
              <span class="agent-task-pill-dot" aria-hidden="true"></span>
              <span>
                {{
                  controllerState.activeTask.status === 'waiting_approval'
                    ? '等待审批'
                    : '任务运行中'
                }}
              </span>
            </span>

            <span
              v-if="activeSession"
              class="v2-sync-pill"
              :class="`is-${controllerState.connectionState}`"
              :data-connection-state="controllerState.connectionState"
            >
              <span class="v2-sync-pill-dot" aria-hidden="true"></span>
              <span>{{ connectionLabel }}</span>
            </span>

            <button
              type="button"
              class="secondary v2-sync-btn"
              :disabled="!activeSession || controllerLoading"
              title="从数据库重新拉取快照并重建事件流"
              @click="handleSyncNow"
            >
              <RefreshCw
                :size="14"
                :class="{
                  'spin-icon':
                    controllerState.connectionState === 'syncing' ||
                    controllerLoading,
                }"
                aria-hidden="true"
              />
              <span class="v2-sync-label">重新同步</span>
            </button>
          </div>
        </div>

        <div
          v-if="!isModelConfigured"
          class="v2-notice-banner is-warning"
          role="status"
          data-banner="model-unconfigured"
        >
          <AlertTriangle :size="16" aria-hidden="true" />
          <div class="v2-notice-banner-copy">
            <strong>当前无法发送助手消息</strong>
            <span>{{ modelConfigHint }}</span>
          </div>
        </div>

        <div
          v-if="controllerState.syncNotice"
          class="v2-notice-banner is-sync"
          role="status"
          data-banner="sync-notice"
        >
          <WifiOff
            v-if="
              controllerState.connectionState === 'disconnected' ||
              controllerState.connectionState === 'error'
            "
            :size="15"
            aria-hidden="true"
          />
          <RefreshCw v-else :size="15" class="spin-icon" aria-hidden="true" />
          <div class="v2-notice-banner-copy">
            <span>{{ controllerState.syncNotice }}</span>
          </div>
          <button
            v-if="
              controllerState.connectionState === 'disconnected' ||
              controllerState.connectionState === 'error'
            "
            type="button"
            class="secondary v2-banner-action"
            @click="handleSyncNow"
          >
            重新同步
          </button>
        </div>

        <div
          v-if="activeSession?.archived"
          class="v2-notice-banner"
          role="status"
        >
          <AlertCircle :size="15" aria-hidden="true" />
          <div class="v2-notice-banner-copy">
            <span>当前会话已归档，仅支持只读回查，请新建或切换其他会话。</span>
          </div>
        </div>

        <div
          v-if="controllerError"
          class="agent-error-banner"
          role="alert"
          data-banner="command-error"
        >
          <AlertCircle :size="16" aria-hidden="true" />
          <span>{{ controllerError }}</span>
          <button
            type="button"
            class="agent-banner-dismiss"
            aria-label="关闭错误提示"
            @click="
              () => {
                controller.clearError()
                syncControllerMeta()
              }
            "
          >
            <X :size="15" aria-hidden="true" />
          </button>
        </div>

        <div
          v-if="controllerState.lastTaskError"
          class="agent-error-banner"
          role="alert"
          data-banner="task-error"
        >
          <AlertTriangle :size="16" aria-hidden="true" />
          <span>
            任务{{
              controllerState.lastTaskError.status === 'interrupted'
                ? '已中断'
                : '执行失败'
            }}：{{ controllerState.lastTaskError.message }}
          </span>
        </div>

        <div
          ref="messages-viewport"
          class="agent-viewport"
          role="log"
          aria-live="polite"
          :aria-busy="
            controllerLoading ||
            (isTaskActive && !controllerState.pendingApproval)
          "
        >
          <div v-if="controllerLoading" class="agent-loading-state">
            <Loader2 :size="22" class="spin-icon" aria-hidden="true" />
            <span>正在加载会话快照…</span>
          </div>

          <div v-else-if="!activeWorkspace" class="agent-welcome">
            <div class="agent-welcome-emblem" aria-hidden="true">
              <FolderKanban :size="24" />
            </div>
            <h2>先创建一个找房工作区</h2>
            <p class="agent-welcome-sub">
              工作区保存城市、预算上限与租期等长期找房条件，会话记录按工作区隔离。
            </p>
            <div class="v2-empty-workspace-actions">
              <button type="button" @click="openWorkspaceDialog(null)">
                <Plus :size="15" aria-hidden="true" />
                创建工作区
              </button>
            </div>
          </div>

          <div v-else-if="!activeSession" class="agent-welcome">
            <div class="agent-welcome-emblem" aria-hidden="true">
              <MessageSquarePlus :size="24" />
            </div>
            <h2>选择或新建一条 V2 会话</h2>
            <p class="agent-welcome-sub">
              本页面通过单会话快照与 SSE
              实时同步消息，刷新页面后从数据库读回完整记录。
            </p>
            <div class="agent-welcome-ws-chip">
              <FolderKanban :size="14" aria-hidden="true" />
              <span>{{ workspaceCriteriaLabel }}</span>
            </div>
            <div class="v2-empty-workspace-actions">
              <button
                type="button"
                :disabled="creatingSession"
                @click="handleCreateSession"
              >
                <MessageSquarePlus :size="15" aria-hidden="true" />
                新建会话
              </button>
            </div>
          </div>

          <div
            v-else-if="
              timeline.length === 0 &&
              toolProgressList.length === 0 &&
              tempMessageList.length === 0
            "
            class="agent-welcome"
            :class="{ 'has-approval-history': settledApprovals.length > 0 }"
          >
            <div class="agent-welcome-emblem" aria-hidden="true">
              <Sparkles :size="24" />
            </div>
            <h2>开始这一轮 V2 对话</h2>
            <p class="agent-welcome-sub">
              发送请求后立即持久化并异步流式返回；临时增量完成后按真实消息 ID
              整体替换。
            </p>
            <div class="agent-welcome-ws-chip">
              <FolderKanban :size="14" aria-hidden="true" />
              <span>{{ workspaceCriteriaLabel }}</span>
            </div>
            <ul class="agent-starter-grid">
              <li v-for="starter in quickStarters" :key="starter.prompt">
                <button
                  type="button"
                  class="agent-starter-card"
                  :disabled="!canCompose"
                  @click="applyStarter(starter.prompt)"
                >
                  <span class="agent-starter-copy">
                    <strong>{{ starter.title }}</strong>
                    <span>{{ starter.prompt }}</span>
                  </span>
                </button>
              </li>
            </ul>
          </div>

          <div v-else class="agent-stream">
            <div v-if="controllerState.hasMore" class="agent-load-older">
              <button
                type="button"
                class="secondary agent-older-btn"
                :disabled="controllerLoadingOlder"
                @click="handleLoadOlder"
              >
                <Loader2
                  v-if="controllerLoadingOlder"
                  :size="14"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <span>{{
                  controllerLoadingOlder ? '加载中…' : '加载更早消息'
                }}</span>
              </button>
            </div>

            <V2RecoveryNotice
              :approvals="controllerState.approvalHistory"
              :inbox-items="controllerState.inboxItems"
              :interrupted-task="controllerState.lastTaskError"
              :messages="controllerState.messages"
              :show-workspace-links="Boolean(activeWorkspace)"
              :show-inbox-text="isTaskActive"
              @verify-workspace="handleVerifyWorkspace"
            />

            <ol class="v2-messages">
              <template v-for="item in timeline" :key="item.id">
                <V2MessageItem
                  v-if="'role' in item"
                  :message="item"
                  :session-id="activeSession?.id ?? null"
                  :history-generation="controllerState.historyGeneration"
                  :can-initiate-save="
                    canCompose &&
                    !controllerSending &&
                    controllerState.connectionState === 'connected'
                  "
                  :saving="controllerSending"
                  :can-rewind="
                    !activeSession?.archived &&
                    controllerState.connectionState === 'connected' &&
                    !controllerSending &&
                    !taskCommandBusy
                  "
                  @rewind="rewindMessageId = $event"
                  @initiate-save="handleInitiatePlatformSave"
                />
                <V2ApprovalCard
                  v-else
                  :card="item"
                  :busy="controllerState.decidingId === item.id"
                  :actionable="
                    controllerState.pendingApproval?.id === item.id &&
                    controllerState.activeTask?.id === item.task_id &&
                    controllerState.activeTask.status === 'waiting_approval' &&
                    controllerState.connectionState === 'connected' &&
                    !!item.trigger_message_id
                  "
                  @decide="
                    (id, decision, options) =>
                      controller.decideApproval(id, decision, options)
                  "
                />
              </template>
              <li
                v-if="toolProgressList.length > 0"
                class="v2-msg-item"
                data-tool-progress-list="true"
                aria-label="工具执行进度"
              >
                <div class="v2-tool-result-row">
                  <span class="agent-msg-avatar is-pulsing" aria-hidden="true">
                    <Wrench :size="14" />
                  </span>
                  <div class="v2-progress-stack">
                    <V2ToolProgressCard
                      v-for="entry in toolProgressList"
                      :key="entry.key"
                      :entry="entry"
                    />
                  </div>
                </div>
              </li>

              <li
                v-for="temp in tempMessageList"
                :key="temp.tempMessageId"
                class="v2-msg-item"
                :data-temp-message-id="temp.tempMessageId"
                :data-task-id="temp.taskId"
              >
                <div class="agent-assistant-row">
                  <span class="agent-msg-avatar is-pulsing" aria-hidden="true">
                    <Sparkles :size="15" />
                  </span>
                  <div class="agent-assistant-body">
                    <span class="v2-temp-badge">
                      <span class="v2-pending-dot" aria-hidden="true"></span>
                      临时流式内容 · 生成中
                    </span>
                    <div class="agent-prose">
                      <MarkdownMessage :value="temp.text" :streaming="true" />
                    </div>
                  </div>
                </div>
              </li>

              <li
                v-if="
                  isTaskActive &&
                  !controllerState.pendingApproval &&
                  toolProgressList.length === 0 &&
                  tempMessageList.length === 0
                "
                class="v2-msg-item"
                data-waiting-indicator="true"
              >
                <div class="agent-assistant-row">
                  <span class="agent-msg-avatar is-pulsing" aria-hidden="true">
                    <Sparkles :size="15" />
                  </span>
                  <div class="v2-waiting-row">
                    <Loader2 :size="15" class="spin-icon" aria-hidden="true" />
                    <span>正在等待助手响应…</span>
                  </div>
                </div>
              </li>
            </ol>
          </div>
          <details
            v-if="
              !controllerLoading &&
              activeWorkspace &&
              activeSession &&
              settledApprovals.length
            "
            class="v2-approval-history"
          >
            <summary>独立审批历史（{{ settledApprovals.length }}）</summary>
            <p class="muted">回退后仍可查看审批与执行记录。</p>
            <ol class="v2-messages">
              <V2ApprovalCard
                v-for="card in settledApprovals"
                :key="card.id"
                :card="card"
                :actionable="false"
              />
            </ol>
          </details>
        </div>

        <div v-if="isTaskActive" class="v2-task-command-toolbar">
          <div class="v2-task-command-copy">
            <strong>
              {{
                controllerState.pendingApproval?.status === 'pending'
                  ? '助手正在等待审批'
                  : controllerState.activeTask?.stop_requested
                    ? '正在停止本轮任务'
                    : '助手正在处理本轮任务'
              }}
            </strong>
            <span v-if="controllerState.pendingApproval?.status === 'pending'">
              输入并提交修改要求后，当前审批卡会失效并按新要求重新规划。
            </span>
            <span v-else
              >补充要求会按接收顺序排队，在当前步骤结束后逐条处理。</span
            >
          </div>
          <ul v-if="taskInboxItems.length" class="v2-inbox-status-list">
            <li v-for="item in taskInboxItems" :key="item.id">
              <span>{{ item.text }}</span>
              <strong>{{
                item.status === 'queued'
                  ? '排队中'
                  : item.status === 'consumed'
                    ? '已处理'
                    : '已取消'
              }}</strong>
            </li>
          </ul>
          <p
            v-if="taskCommandNotice"
            class="v2-task-command-notice"
            role="status"
          >
            {{ taskCommandNotice }}
          </p>
          <p v-if="taskCommandError" class="v2-task-command-error" role="alert">
            {{ taskCommandError }} 输入内容已保留。
          </p>
          <button
            type="button"
            class="secondary v2-stop-task-btn"
            :disabled="
              taskCommandBusy || controllerState.activeTask?.stop_requested
            "
            @click="handleStopTask"
          >
            <Loader2
              v-if="taskCommandBusy"
              :size="14"
              class="spin-icon"
              aria-hidden="true"
            />
            <X v-else :size="14" aria-hidden="true" />
            停止本轮
          </button>
        </div>

        <div
          v-else-if="controllerState.inboxItems.length"
          class="v2-completed-inbox-status"
          aria-label="中途引导处理状态"
        >
          <strong>中途引导处理状态</strong>
          <ul class="v2-inbox-status-list">
            <li v-for="item in controllerState.inboxItems" :key="item.id">
              <span>{{ item.text }}</span>
              <strong>{{
                item.status === 'queued'
                  ? '排队中'
                  : item.status === 'consumed'
                    ? '已处理'
                    : '已取消'
              }}</strong>
            </li>
          </ul>
        </div>

        <div class="v2-composer-dock">
          <form class="v2-composer-form" @submit.prevent="handleSend">
            <div class="agent-composer">
              <div
                v-if="pendingImages.length > 0 || imageProcessing"
                class="agent-composer-attachments"
              >
                <div
                  v-for="item in pendingImages"
                  :key="item.id"
                  class="agent-thumb-item"
                >
                  <img
                    :src="item.previewUrl"
                    :alt="item.attachment.filename || '待发送图片'"
                    class="agent-thumb-img"
                  />
                  <button
                    type="button"
                    class="agent-thumb-remove"
                    aria-label="移除图片"
                    @click="removePendingImage(item.id)"
                  >
                    <X :size="12" aria-hidden="true" />
                  </button>
                </div>
                <div v-if="imageProcessing" class="agent-thumb-loading">
                  <Loader2 :size="16" class="spin-icon" aria-hidden="true" />
                </div>
              </div>

              <textarea
                ref="composer-input"
                v-model="draft"
                rows="2"
                :maxlength="MAX_V2_TEXT_LENGTH"
                :disabled="
                  !activeSession ||
                  activeSession.archived ||
                  (!canCompose && !canSendTaskCommand)
                "
                :placeholder="
                  isTaskActive
                    ? controllerState.pendingApproval?.status === 'pending'
                      ? '输入修改后的本轮要求，提交后助手会重新规划…'
                      : '输入要补充的要求，提交后将在当前步骤结束时处理…'
                    : composerDisabledReason ||
                      '输入你的租房问题，Enter 发送，Shift+Enter 换行…'
                "
                aria-label="会话消息输入"
                @keydown="handleComposerKeydown"
              ></textarea>

              <div class="agent-composer-footer">
                <div class="agent-composer-tools">
                  <input
                    ref="image-file-input"
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    multiple
                    class="visually-hidden"
                    @change="handleImagePicked"
                  />
                  <button
                    type="button"
                    class="agent-attach-btn"
                    aria-label="添加图片附件"
                    title="添加图片（最多 4 张）"
                    :disabled="
                      !canCompose ||
                      imageProcessing ||
                      pendingImages.length >= MAX_V2_ATTACHMENTS
                    "
                    @click="imageInput?.click()"
                  >
                    <ImagePlus :size="16" aria-hidden="true" />
                  </button>
                  <span v-if="contextSummaryText" class="v2-context-chip">
                    {{ contextSummaryText }}
                  </span>
                  <span
                    v-if="
                      controllerError && (draft.trim() || pendingImages.length)
                    "
                    class="agent-composer-hint"
                  >
                    已保留当前输入，可核对后重试
                  </span>
                </div>

                <button
                  type="submit"
                  class="agent-send-btn"
                  :aria-label="
                    isTaskActive
                      ? controllerState.pendingApproval?.status === 'pending'
                        ? '提交修改要求'
                        : '发送中途引导'
                      : '发送消息'
                  "
                  :title="composerDisabledReason || '发送消息'"
                  :disabled="!canSend"
                >
                  <Loader2
                    v-if="controllerSending"
                    :size="17"
                    class="spin-icon"
                    aria-hidden="true"
                  />
                  <ArrowUp v-else :size="17" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div
              v-if="attachmentError"
              class="v2-composer-note is-warning"
              role="alert"
            >
              <span>{{ attachmentError }}</span>
            </div>
            <div v-else class="v2-composer-note">
              <span
                v-if="
                  isTaskActive &&
                  controllerState.pendingApproval?.status === 'pending'
                "
              >
                提交修改要求会使当前审批卡失效，已生效的变更会保留。
              </span>
              <span v-else-if="isTaskActive">
                输入原文会排队保留；停止本轮不会撤销已经提交的变更。
              </span>
              <span v-else>
                图片仅用于本次推理，数据库只持久化占位符与安全元信息。
              </span>
              <span>
                历史代次 {{ controllerState.historyGeneration }} · 无自动重发
              </span>
            </div>
          </form>
        </div>
      </section>
    </div>
  </main>

  <V2KnowledgePanel
    v-if="knowledgePanelOpen && activeWorkspace"
    :key="activeWorkspace.id"
    :workspace-id="activeWorkspace.id"
    :workspace-name="activeWorkspace.name"
    @close="knowledgePanelOpen = false"
  />
  <V2CandidatesPanel
    v-if="candidatesPanelOpen && activeWorkspace"
    :key="activeWorkspace.id"
    :workspace-id="activeWorkspace.id"
    :workspace-name="activeWorkspace.name"
    @close="candidatesPanelOpen = false"
  />
  <V2ViewingsPanel
    v-if="viewingsPanelOpen && activeWorkspace"
    :key="activeWorkspace.id"
    :workspace-id="activeWorkspace.id"
    :workspace-name="activeWorkspace.name"
    @close="viewingsPanelOpen = false"
  />
  <V2ConfigEvalPanel v-if="configPanelOpen" @close="configPanelOpen = false" />
  <V2RewindDialog
    v-if="rewindMessageId !== null && activeSession && workspaceId"
    :key="workspaceId + ':' + activeSession.id + ':' + rewindMessageId"
    :scope="{ workspaceId, sessionId: activeSession.id }"
    :message-id="rewindMessageId"
    :generation="controllerState.historyGeneration"
    :has-draft="Boolean(draft || pendingImages.length)"
    @close="rewindMessageId = null"
    @navigate="navigateRewindTarget"
    @rewound="handleRewound"
  />
  <V2MemoriesDialog
    v-if="memoriesPanelOpen && activeWorkspace"
    :workspace-id="activeWorkspace.id"
    @close="memoriesPanelOpen = false"
  />
  <WorkspaceDialog
    v-if="workspaceDialogOpen"
    :workspace="editingWorkspace"
    :can-delete="workspaces.length > 1"
    @submit.capture="guardWorkspaceSubmit"
    @saved="handleWorkspaceSaved"
    @deleted="handleWorkspaceDeleted"
    @closed="workspaceDialogOpen = false"
  />
</template>
