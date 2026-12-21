<script setup lang="ts">
import { useTaskRevision } from './session/useTaskRevision'
import {
  AlertCircle,
  ArrowUp,
  Blocks,
  CalendarClock,
  CalendarPlus,
  Check,
  CheckCircle2,
  ChevronDown,
  FolderKanban,
  HelpCircle,
  History,
  Image as ImageIcon,
  ImagePlus,
  KeyRound,
  Loader2,
  MapPin,
  MessageSquare,
  MessageSquarePlus,
  PanelLeft,
  PanelRight,
  Pencil,
  Plus,
  RotateCcw,
  Scale,
  Search,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  SquarePen,
  Trash2,
  WifiOff,
  X,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  useId,
  useTemplateRef,
  watch,
} from 'vue'
import AgentApprovalCard from './AgentApprovalCard.vue'
import AgentApprovalHistory from './AgentApprovalHistory.vue'
import ApprovalPreview from './ApprovalPreview.vue'
import AgentSessionDialog from './AgentSessionDialog.vue'
import AgentRewindDialog from './AgentRewindDialog.vue'
import AgentTaskInputs from './AgentTaskInputs.vue'
import AgentTraceCard from './AgentTraceCard.vue'
import AgentTurnCards from './AgentTurnCards.vue'
import IntegrationsDialog from './IntegrationsDialog.vue'
import RentalMapDialog from './RentalMapDialog.vue'
import RentalMapView from './RentalMapView.vue'
import SourceAuthDialog from './SourceAuthDialog.vue'
import WorkspaceDocumentPreviewDialog from './WorkspaceDocumentPreviewDialog.vue'
import WorkspaceDocumentsPanel from './WorkspaceDocumentsPanel.vue'
import WorkspaceMemoriesSection from './WorkspaceMemoriesSection.vue'
import WorkspaceSkillsSection from './WorkspaceSkillsSection.vue'
import {
  buildContextMeterState,
  chineseOrdinals,
  extractActiveTemporaryCriteria,
  extractMapContext,
  extractPendingAction,
  extractViewingDraft,
  formatCriteriaTags,
  resolveSessionEffectiveCriteria,
  type PendingAction,
  type SessionSummary,
  type TraceExternalSearchResult,
  type Turn,
  type RewindTarget,
} from './agent'
import { fetchWorkspaceDocuments, type WorkspaceDocument } from './documents'
import { ApiError } from './http'
import {
  isSupportedImageFile,
  MAX_PENDING_IMAGES,
  prepareImageAttachment,
  type PendingImage,
} from './imageUpload'
import { fetchAgentConfig, type AgentConfig } from './integrations'
import {
  createSnapshotLookup,
  displayRent,
  fetchExternalSources,
  formatAmount,
  isSnapshotFallback,
  resolveListingsMap,
  snapshotFallbackMessage,
  type AuthProvider,
  type ExternalProvider,
  type ExternalSourceMeta,
  type Listing,
  type MapResolveResult,
  type SourceStatus,
} from './listings'
import { MarkdownMessage } from './markdown'
import { approvalSummary, type ApprovalDecision } from './session/approvals'
import { buildNextStepChips, CITY_DESTINATIONS } from './session/nextSteps'
import { formatLiveDuration, liveStepKey } from './session/progress'
import {
  getComposerInteraction,
  getComposerSendBlock,
  getTaskStatusDisplay,
  isActiveTurnContinuation,
  isTaskContinuationTurn,
  partitionTaskInputs,
  isTaskPendingActionRevisable,
  isTaskUserOnlyTurn,
} from './session/tasks'
import { useAgentSession } from './session/useAgentSession'
import {
  createChatAuthNoticeController,
  type ChatAuthConnectedNotice,
} from './sourceAuthFlow'
import { showSlot } from './viewings'
import {
  formatRelativeTime,
  timeBucketFor,
  type TimeBucket,
  type Workspace,
} from './workspaces'
import { useSlidingPill } from './useSlidingPill'

const props = defineProps<{
  workspaces: Workspace[]
  activeWorkspace: Workspace | null
  workspaceId: string
  workspaceListings: Listing[]
  savedReferences: ReadonlySet<string>
}>()

const emit = defineEmits<{
  selectWorkspace: [workspaceId: string]
  openWorkspaceDialog: [workspace: Workspace | null]
  sessionsChanged: []
  listingsUpdated: []
  removeListing: [listing: Listing]
  workspaceUpdated: []
}>()

const text = ref('')
const dialogOpen = ref(false)
const integrationsDialogOpen = ref(false)
const integrationsFocusSection = ref<'agent-config' | null>(null)
const agentConfig = ref<AgentConfig | null>(null)
const contextMeterTooltipId = useId()

const pendingImages = ref<PendingImage[]>([])
const imageProcessing = ref(false)
const isDragOver = ref(false)
let dragDepth = 0

const authDialogOpen = ref(false)
const authInitialProvider = ref<AuthProvider | null>(null)
const authSources = ref<ExternalSourceMeta[]>([])
const authStatuses = ref<Partial<Record<ExternalProvider, SourceStatus>>>({})
const authTriggerSearchArgs = ref<
  TraceExternalSearchResult['searchArgs'] | null
>(null)
const authConnectedNotice = ref<ChatAuthConnectedNotice | null>(null)
const chatAuthNotice = createChatAuthNoticeController({
  canSubmit: () => !isBusyForNewTurn.value,
  submit: (prompt) => {
    void submit(prompt)
  },
  onChange: (next) => {
    authConnectedNotice.value = next
  },
})

const workspaceDocuments = ref<WorkspaceDocument[]>([])
const documentsLoading = ref(false)
const documentsError = ref('')
const citationPreview = ref<{
  documentId: string
  sectionLabel: string | null
} | null>(null)

const leftOpen = ref(true)
const rightOpen = ref(true)
const isMediumViewport = ref(false)
const isMobileViewport = ref(false)
const inspectorTab = ref<'context' | 'listings' | 'map' | 'docs'>('context')
const pinnedTurnMap = ref<MapResolveResult | null>(null)
const workspaceResolvedMap = ref<MapResolveResult | null>(null)
const workspaceMapLoading = ref(false)
const mapSelectedId = ref<string | null>(null)
const mapModalOpen = ref(false)
let mapResolveController: AbortController | null = null

const railWsMenuOpen = ref(false)
const railWsMenuRoot = useTemplateRef<HTMLElement>('rail-ws-menu')

const renamingId = ref<string | null>(null)
const renameDraft = ref('')
const renameSaving = ref(false)
const deletingId = ref<string | null>(null)
const deleteBusy = ref(false)
const confirmRemoveListingId = ref<string | null>(null)

const headerRenaming = ref(false)
const headerRenameDraft = ref('')
const headerRenameInput = useTemplateRef<HTMLInputElement>(
  'header-rename-input',
)

const rewindTarget = ref<RewindTarget | null>(null)

const revision = useTaskRevision()
const { actionId: revisingActionId, draft: reviseDraft } = revision
const reviseValidationError = ref('')

const input = useTemplateRef<HTMLTextAreaElement>('agent-input')
const imageInput = useTemplateRef<HTMLInputElement>('image-file-input')
const messages = useTemplateRef<HTMLElement>('agent-messages')

let scrollRafId: number | null = null
let latestDocumentsLoad = 0
let mediumMedia: MediaQueryList | null = null
let mobileMedia: MediaQueryList | null = null

const {
  sessions,
  sessionsLoading,
  activeSessionId,
  session,
  sessionLoading,
  credentials,
  legacyMode,
  working,
  error,
  dialogError,
  activeTurn,
  progress,
  liveSteps,
  streamingReply,
  cancelling,
  cancelledNotice,
  taskPolling,
  taskStopping,
  taskStopNotice,
  taskStopPendingConfirmation,
  streamSegmentCommitted,
  optimisticTaskInputs,
  taskInputSubmitting,
  lateTaskInputNotice,
  taskRevising,
  taskReviseError,
  effectiveTaskStatus,
  canStopTask,
  canSteerTask,
  canAnswerTask,
  answerAnnouncement,
  rewinding,
  rewindAction,
  rewindError: editError,
  draftExclusions,
  clearDraftExclusions,
  resolvedActions,
  approvalBusyById,
  approvalRecheckingId,
  approvalErrorById,
  activePendingAction,
  memoriesRefreshKey,
  loadWorkspaceThreads,
  selectSession,
  createNewSession,
  restoreLegacySession: restoreLegacySessionInEngine,
  send: sendSessionTurn,
  resume: resumeTurn,
  stop: handleStopGeneration,
  continueTask,
  taskContinuing,
  stopTask,
  steerTask,
  answerTask,
  reviseTask,
  refreshSession,
  loadOlder: loadOlderInEngine,
  previewRewind,
  rewind: rewindSessionTurn,
  resolveApproval,
  renameSession,
  deleteSession,
  setError,
  clearError,
  clearCancelledNotice,
  clearLateTaskInputNotice,
  clearTaskReviseError,
  clearDialogError,
  clearRewindError,
} = useAgentSession({
  initialWorkspaceId: props.workspaceId,
  onListingsUpdated: () => emit('listingsUpdated'),
  onWorkspaceUpdated: () => emit('workspaceUpdated'),
  onSessionsChanged: () => emit('sessionsChanged'),
  onDraftRestore: (draft, draftOptions) => {
    if (draftOptions?.preserveExisting && text.value.trim()) {
      return
    }
    text.value = draft
  },
  onStreamDelta: () => {
    if (isViewportNearBottom()) {
      void nextTick(scheduleStreamAutoScroll)
    }
  },
  onRewindApplied: (_result, mode) => {
    pinnedTurnMap.value = null
    citationPreview.value = null
    chatAuthNotice.dismiss()
    authTriggerSearchArgs.value = null
    clearReviseEditState()
    clearTurnEditState()
    if (mode === 'draft')
      void nextTick(() => {
        resizeComposer()
        input.value?.focus()
        input.value?.setSelectionRange(text.value.length, text.value.length)
      })
    if (mode === 'resend') {
      if (isMediumViewport.value) rightOpen.value = false
      if (isMobileViewport.value) leftOpen.value = false
    }
  },
  onSessionReset: (reason) => {
    headerRenaming.value = false
    clearTurnEditState()
    clearReviseEditState()
    chatAuthNotice.dismiss()
    authTriggerSearchArgs.value = null
    if (reason === 'workspace_switch') {
      renamingId.value = null
      deletingId.value = null
      confirmRemoveListingId.value = null
    } else if (reason === 'new_session') {
      renamingId.value = null
      deletingId.value = null
    } else if (reason === 'session_delete') {
      deletingId.value = null
    } else if (reason === 'legacy_restore') {
      dialogOpen.value = false
    }
  },
})

const inspectorTabsRef = useTemplateRef<HTMLElement>('inspector-tabs-root')
const {
  activePillStyle: inspectorActivePillStyle,
  hoverPillStyle: inspectorHoverPillStyle,
  onPointerOver: onInspectorPointerOver,
  onPointerLeave: onInspectorPointerLeave,
} = useSlidingPill(inspectorTabsRef, {
  itemSelector: '[data-pill-item]',
  activeSelector: '[aria-selected="true"]',
  watchSources: [
    inspectorTab,
    rightOpen,
    () => props.workspaceListings.length,
    () => workspaceDocuments.value.length,
    () => session.value?.pending,
    () => session.value?.pending_action,
  ],
})

const sourceKindLabels: Record<Listing['source_kind'], string> = {
  demo: '演示',
  manual: '手动',
  agent: '助手',
  external: '平台',
}

const isTaskVerifying = computed(
  () => effectiveTaskStatus.value === 'verifying',
)

const isTaskRunning = computed(
  () =>
    effectiveTaskStatus.value === 'running' ||
    (taskPolling.value && !isTaskVerifying.value),
)

const isTaskWaitingInput = computed(
  () => effectiveTaskStatus.value === 'waiting_input',
)

const isTaskWaitingApproval = computed(
  () => effectiveTaskStatus.value === 'waiting_approval',
)

const partitionedTaskInputs = computed(() =>
  partitionTaskInputs(
    session.value?.turns ?? [],
    session.value?.task,
    optimisticTaskInputs.value,
    session.value?.task_inputs,
  ),
)

const pendingSteerCount = computed(
  () =>
    partitionedTaskInputs.value.allInputs.filter(
      (item) =>
        !item.sending && item.kind === 'steer' && item.status === 'pending',
    ).length,
)

const isTaskStopRequested = computed(() =>
  Boolean(session.value?.task?.stop_requested),
)

const isTaskActive = computed(
  () =>
    isTaskRunning.value ||
    isTaskVerifying.value ||
    isTaskWaitingInput.value ||
    effectiveTaskStatus.value === 'waiting_continue' ||
    isTaskWaitingApproval.value,
)

const composerSendBlock = computed(() =>
  getComposerSendBlock({
    working: working.value,
    hasActiveTurn: Boolean(activeTurn.value),
    rewinding: rewinding.value,
    taskStatus: effectiveTaskStatus.value,
    taskPolling: taskPolling.value,
    taskStopping: taskStopping.value,
    taskStopRequested: isTaskStopRequested.value,
    taskRevising: taskRevising.value,
    canRevise: Boolean(revisablePendingActionId.value),
  }),
)

const composerInteraction = computed(() =>
  getComposerInteraction({
    working: working.value,
    hasActiveTurn: Boolean(activeTurn.value),
    rewinding: rewinding.value,
    legacyMode: legacyMode.value,
    taskStatus: effectiveTaskStatus.value,
    taskPolling: taskPolling.value,
    taskStopping: taskStopping.value || taskStopPendingConfirmation.value,
    taskRevising: taskRevising.value,
    canRevise: Boolean(revisablePendingActionId.value),
    taskStopRequested: isTaskStopRequested.value,
    canSteerNow: canSteerTask.value,
    hasAnswerTarget: canAnswerTask.value,
    taskInputSubmitting: taskInputSubmitting.value,
  }),
)

const isBusyForNewTurn = computed(() => composerSendBlock.value.blocked)

const taskStatusDisplay = computed(() =>
  getTaskStatusDisplay({
    taskStatus: effectiveTaskStatus.value,
    working: working.value,
    taskPolling: taskPolling.value,
    taskStopping: taskStopping.value,
    taskRevising: taskRevising.value,
    canRevise: Boolean(revisablePendingActionId.value),
    hasActiveTurn: Boolean(activeTurn.value),
    taskStopRequested: isTaskStopRequested.value,
    taskQuestion: session.value?.task?.question ?? null,
    legacyMode: legacyMode.value,
    pendingSteerCount: pendingSteerCount.value,
  }),
)

const isLiveTurnContinuation = computed(
  () =>
    isActiveTurnContinuation(activeTurn.value) || streamSegmentCommitted.value,
)

const revisablePendingActionId = computed<string | null>(() => {
  const action = activePendingAction.value
  if (
    !action ||
    approvalRecheckingId.value ||
    taskStopPendingConfirmation.value ||
    !isTaskPendingActionRevisable({
      effectiveAction: action,
      session: session.value,
      resolvedById: resolvedActions.value,
      legacyMode: legacyMode.value,
    })
  ) {
    return null
  }
  return action.id
})

const effectiveReviseError = computed(
  () => reviseValidationError.value || taskReviseError.value,
)

const canStopGeneration = computed(
  () => working.value && Boolean(activeTurn.value?.request_id),
)

const showComposerStopTask = computed(
  () =>
    (canStopTask.value || taskStopping.value) &&
    (working.value ||
      isTaskRunning.value ||
      isTaskVerifying.value ||
      isTaskWaitingInput.value ||
      taskStopping.value),
)

const showComposerStopGeneration = computed(
  () =>
    !showComposerStopTask.value &&
    !taskStopPendingConfirmation.value &&
    canStopGeneration.value,
)

const composerSubmitDisabled = computed(() => {
  const interaction = composerInteraction.value
  if (interaction.mode === 'blocked') return true
  if (interaction.mode === 'steer' || interaction.mode === 'answer') {
    return !text.value.trim() || interaction.submitDisabledWhenNonEmpty
  }
  return (
    isBusyForNewTurn.value ||
    imageProcessing.value ||
    (!text.value.trim() && !pendingImages.value.length)
  )
})

const approvalRecords = computed(() => Object.values(resolvedActions.value))

const hasApprovedViewingInSession = computed(() => {
  if (session.value?.facts.appointment_id) return true
  return approvalRecords.value.some(
    (action) =>
      action.tool === 'manage_viewing' && action.status === 'approved',
  )
})

const latestSessionTurn = computed<Turn | null>(() => {
  const turns = session.value?.turns ?? []
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const turn = turns[i]
    if (turn && !isTaskUserOnlyTurn(turn)) {
      return turn
    }
  }
  return turns.at(-1) ?? null
})

const contextMeter = computed(() =>
  buildContextMeterState(agentConfig.value, latestSessionTurn.value),
)

const activeSummary = computed(
  () =>
    sessions.value.find((item) => item.id === activeSessionId.value) ?? null,
)

const activeThreadTitle = computed(() => {
  const title = session.value?.title ?? activeSummary.value?.title ?? ''
  return title.trim() || '新对话'
})

const workspaceSubtitle = computed(() => {
  const ws = props.activeWorkspace
  if (!ws) return '未设置条件'
  const parts: string[] = []
  if (ws.city) parts.push(ws.city)
  if (ws.max_monthly_rent_cny)
    parts.push(`¥${formatAmount(ws.max_monthly_rent_cny)}/月`)
  if (ws.lease_months) parts.push(`${ws.lease_months}个月`)
  return parts.length ? parts.join(' · ') : '点击右侧设置找房条件'
})

const groupedSessions = computed(() => {
  const buckets: Record<TimeBucket, SessionSummary[]> = {
    今天: [],
    '近 7 天': [],
    更早: [],
  }
  const now = Date.now()
  for (const item of sessions.value) {
    buckets[timeBucketFor(item.updated_at, now)].push(item)
  }
  const order: TimeBucket[] = ['今天', '近 7 天', '更早']
  return order
    .filter((label) => buckets[label].length > 0)
    .map((label) => ({ label, items: buckets[label] }))
})

const starterCards = computed(() => {
  const ws = props.activeWorkspace
  const city = ws?.city?.trim() || ''
  if (!city) {
    return [
      {
        icon: Search,
        title: '从零设定找房条件',
        desc: '确认城市、预算、租期与通勤目的地',
        prompt:
          '我想开始找房，先帮我确认目标城市、月租预算、租期和通勤目的地，再帮我搜索真实房源。',
        hint: '',
      },
      {
        icon: ImagePlus,
        title: '解析房源截图或文案',
        desc: '粘贴中介文字或直接拖入房源截图',
        prompt:
          '帮我整理房源信息并记入候选列表（可粘贴中介发来的房源文字，或直接粘贴/拖入截图）：',
        hint: '',
      },
      {
        icon: SlidersHorizontal,
        title: '记录硬性雷区与偏好',
        desc: '如避开一楼/顶楼、必须民水民电',
        prompt: '记住我的偏好：不接受一楼和顶楼，必须民水民电且有独立卫浴。',
        hint: '',
      },
      {
        icon: Scale,
        title: '查询租房法规与押金',
        desc: '核查押金上限、转租与退租避坑点',
        prompt: '首次租房签合同，押金上限、转租和提前退租有哪些常见注意事项？',
        hint: '',
      },
    ]
  }
  const budget = ws?.max_monthly_rent_cny || 3500
  const lease = ws?.lease_months || 6
  const destination =
    ws?.destination_address?.trim() || CITY_DESTINATIONS[city] || `${city}站`
  const sampleTitle =
    city === '上海'
      ? '徐汇滨江一居'
      : city === '北京'
        ? '朝阳望京一居'
        : city === '深圳'
          ? '南山科技园一居'
          : '滨江星光一居'
  const sampleRent = Math.max(1500, Math.round((budget * 0.9) / 100) * 100)
  return [
    {
      icon: Search,
      title: `搜${city}真实房源并算通勤`,
      desc: `¥${formatAmount(budget)} 内，测算到${destination}通勤`,
      prompt: `帮我在${city}找 ${budget} 元以内的真实房源，挑最便宜的两套算一下到${destination}的通勤。`,
      hint: '',
    },
    {
      icon: ImagePlus,
      title: '解析房源截图或文案',
      desc: '补录候选并核对租金与最短租期',
      prompt: `帮我补录${city}房源：${sampleTitle}，月租${sampleRent}元，最短租期${lease}个月。`,
      hint: '',
    },
    {
      icon: SlidersHorizontal,
      title: '记录硬性雷区与偏好',
      desc: '如避开一楼/顶楼、必须民水民电',
      prompt: '记住我的偏好：不接受一楼和顶楼，必须民水民电且有独立卫浴。',
      hint: '',
    },
    {
      icon: Scale,
      title: '查询租房法规与押金',
      desc: '核查租赁企业押金上限与合规条款',
      prompt: '北京住房租赁企业向租客收押金，一般最多多少？',
      hint: '',
    },
  ]
})

const candidates = computed(() => session.value?.facts.candidates ?? [])

const workspaceCity = computed(
  () => props.activeWorkspace?.city ?? session.value?.facts.city ?? null,
)
const workspaceBudget = computed(
  () =>
    props.activeWorkspace?.max_monthly_rent_cny ??
    session.value?.facts.max_monthly_rent_cny ??
    null,
)
const workspaceLease = computed(
  () =>
    props.activeWorkspace?.lease_months ??
    session.value?.facts.lease_months ??
    null,
)

const sessionEffectiveCriteria = computed(() =>
  resolveSessionEffectiveCriteria(session.value, props.activeWorkspace),
)
const effectiveCity = computed(() => sessionEffectiveCriteria.value.city)
const effectiveBudget = computed(
  () => sessionEffectiveCriteria.value.max_monthly_rent_cny,
)
const effectiveLease = computed(
  () => sessionEffectiveCriteria.value.lease_months,
)

const temporaryCriteriaTags = computed(() => {
  const activeTemp = extractActiveTemporaryCriteria(
    session.value,
    props.activeWorkspace,
  )
  return activeTemp ? formatCriteriaTags(activeTemp) : []
})

const activeApprovalTurn = computed(() => {
  const id = activePendingAction.value?.id
  if (!id) return
  return session.value?.turns.find(
    (turn) =>
      !isTaskUserOnlyTurn(turn) && extractPendingAction(turn)?.id === id,
  )
})

async function locateApproval() {
  closeDrawers()
  await nextTick()
  const card = messages.value?.querySelector<HTMLElement>(
    '[data-approval-status="pending"]',
  )
  card?.focus({ preventScroll: true })
  card?.scrollIntoView({ block: 'center' })
}

const approvalCardProps = computed(() => ({
  pendingAction: activePendingAction.value,
  resolvedActions: resolvedActions.value,
  approvalBusyById: approvalBusyById.value,
  approvalErrorById: approvalErrorById.value,
  busy:
    working.value ||
    !!activeTurn.value ||
    rewinding.value ||
    isTaskRunning.value ||
    isTaskVerifying.value ||
    taskStopping.value ||
    taskStopPendingConfirmation.value ||
    !!approvalRecheckingId.value,
  canStopTask: canStopTask.value,
  taskStopping: taskStopping.value,
  taskStatus: effectiveTaskStatus.value,
  taskPendingActionId: session.value?.task?.pending_action_id ?? null,
  taskStopRequested: isTaskStopRequested.value,
  canReviseActionId: revisablePendingActionId.value,
  revisingActionId: revisingActionId.value,
  reviseDraft: reviseDraft.value,
  taskRevising: taskRevising.value,
  reviseError: effectiveReviseError.value,
  sessionId: activeSessionId.value ?? session.value?.id ?? null,
  onResolveApproval: handleResolveApproval,
  onStopTask: handleStopCurrentTask,
  onOpenRevise: openReviseForAction,
  onUpdateReviseDraft: updateReviseDraft,
  onCancelRevise: cancelReviseEdit,
  onSubmitRevise: submitReviseForAction,
}))

const snapshotWarning = computed(() =>
  createSnapshotLookup(props.workspaceListings),
)

const hasAnyPending = computed(
  () => Boolean(session.value?.pending) || Boolean(activePendingAction.value),
)

const latestPendingTurnId = computed(() => {
  const current = session.value
  if (!current?.pending) return null
  for (let i = current.turns.length - 1; i >= 0; i -= 1) {
    const turn = current.turns[i]
    if (extractViewingDraft(turn)?.draft_id === current.pending.draft_id) {
      return turn.id
    }
  }
  return null
})

const nextStepChips = computed<string[]>(() =>
  buildNextStepChips({
    session: session.value,
    resolvedActions: resolvedActions.value,
    hasActiveTurn: Boolean(activeTurn.value),
    hasActivePendingAction: Boolean(activePendingAction.value),
    isTaskActive: isTaskActive.value,
    workspace: props.activeWorkspace,
  }),
)

const showBackdrop = computed(
  () =>
    (isMobileViewport.value && (leftOpen.value || rightOpen.value)) ||
    (isMediumViewport.value && !isMobileViewport.value && rightOpen.value),
)

const shellClasses = computed(() => ({
  'is-left-collapsed': !isMobileViewport.value && !leftOpen.value,
  'is-right-collapsed': !isMediumViewport.value && !rightOpen.value,
}))

function clearScrollRaf() {
  if (scrollRafId !== null) {
    window.cancelAnimationFrame(scrollRafId)
    scrollRafId = null
  }
}

function isViewportNearBottom(threshold = 140): boolean {
  const el = messages.value
  if (!el) return true
  return el.scrollHeight - el.scrollTop - el.clientHeight <= threshold
}

function scheduleStreamAutoScroll() {
  if (scrollRafId !== null) return
  scrollRafId = window.requestAnimationFrame(() => {
    scrollRafId = null
    const el = messages.value
    if (!el) return
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  })
}

function clearPendingImages() {
  for (const item of pendingImages.value) {
    URL.revokeObjectURL(item.previewUrl)
  }
  pendingImages.value = []
}

function removePendingImage(id: string) {
  const target = pendingImages.value.find((item) => item.id === id)
  if (target) URL.revokeObjectURL(target.previewUrl)
  pendingImages.value = pendingImages.value.filter((item) => item.id !== id)
}

async function addImageFiles(files: File[]) {
  if (!files.length || !composerInteraction.value.allowAttachments) return
  const supported: File[] = []
  let rejectedFormat = false
  for (const file of files) {
    if (isSupportedImageFile(file)) supported.push(file)
    else rejectedFormat = true
  }
  if (rejectedFormat) {
    setError('仅支持 JPG、PNG、WebP 格式的房源截图。')
  }
  if (!supported.length) return

  const remaining = MAX_PENDING_IMAGES - pendingImages.value.length
  if (remaining <= 0) {
    setError(`单次最多上传 ${MAX_PENDING_IMAGES} 张房源截图。`)
    return
  }
  if (supported.length > remaining) {
    setError(
      `单次最多上传 ${MAX_PENDING_IMAGES} 张房源截图，已选取前 ${remaining} 张。`,
    )
  }

  const batch = supported.slice(0, remaining)
  imageProcessing.value = true
  try {
    for (const file of batch) {
      const prepared = await prepareImageAttachment(file)
      pendingImages.value = [...pendingImages.value, prepared]
    }
    if (!rejectedFormat && supported.length <= remaining) {
      clearError()
    }
    await nextTick()
    input.value?.focus()
  } catch (cause) {
    setError(
      cause instanceof Error ? cause.message : '图片处理失败，请更换截图重试。',
    )
  } finally {
    imageProcessing.value = false
  }
}

function openImagePicker() {
  if (!composerInteraction.value.allowAttachments || imageProcessing.value)
    return
  imageInput.value?.click()
}

function handleImageFileChange(event: Event) {
  const target = event.target as HTMLInputElement | null
  const files = target?.files ? Array.from(target.files) : []
  if (target) target.value = ''
  if (files.length) void addImageFiles(files)
}

function handleComposerPaste(event: ClipboardEvent) {
  const items = event.clipboardData?.items
  if (!items) return
  const imageFiles: File[] = []
  for (const item of Array.from(items)) {
    if (item.kind === 'file' && item.type.startsWith('image/')) {
      const file = item.getAsFile()
      if (file) imageFiles.push(file)
    }
  }
  if (!imageFiles.length) return
  event.preventDefault()
  void addImageFiles(imageFiles)
}

function hasDraggedFiles(event: DragEvent): boolean {
  return Array.from(event.dataTransfer?.types ?? []).includes('Files')
}

function handleComposerDragEnter(event: DragEvent) {
  if (!hasDraggedFiles(event)) return
  event.preventDefault()
  dragDepth += 1
  isDragOver.value = true
}

function handleComposerDragOver(event: DragEvent) {
  if (!hasDraggedFiles(event)) return
  event.preventDefault()
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
}

function handleComposerDragLeave(event: DragEvent) {
  if (!hasDraggedFiles(event) && dragDepth === 0) return
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) isDragOver.value = false
}

function handleComposerDrop(event: DragEvent) {
  event.preventDefault()
  dragDepth = 0
  isDragOver.value = false
  const files = Array.from(event.dataTransfer?.files ?? [])
  if (files.length) void addImageFiles(files)
}

const authCity = computed(() => effectiveCity.value || '杭州')

const latestTurnMapContext = computed<MapResolveResult | null>(() => {
  const turns = session.value?.turns ?? []
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const turn = turns[i]
    if (!turn) continue
    const ctx = extractMapContext(turn)
    if (ctx && (ctx.items.length > 0 || ctx.destination?.coords)) {
      return ctx
    }
  }
  return null
})

const displayedMapData = computed<MapResolveResult | null>(
  () =>
    pinnedTurnMap.value ??
    latestTurnMapContext.value ??
    workspaceResolvedMap.value,
)

async function loadWorkspaceMap() {
  mapResolveController?.abort()
  const destAddr = props.activeWorkspace?.destination_address?.trim() || ''
  const destCity =
    effectiveCity.value || props.workspaceListings[0]?.city || '杭州'
  const destination = destAddr ? { city: destCity, address: destAddr } : null
  const items = props.workspaceListings.slice(0, 12).map((item) => ({
    id: item.id,
    title: item.title,
    city: item.city,
    district: item.district,
    address: item.address,
    monthly_rent_cny: item.monthly_rent_cny,
    source_name: item.source_name,
  }))
  if (!items.length && !destination) {
    workspaceResolvedMap.value = null
    return
  }
  const controller = new AbortController()
  mapResolveController = controller
  workspaceMapLoading.value = true
  try {
    const resolved = await resolveListingsMap(
      items,
      destination,
      controller.signal,
    )
    if (!controller.signal.aborted) {
      workspaceResolvedMap.value = resolved
    }
  } catch {
    // Non-critical map load failure; keep existing state.
  } finally {
    if (mapResolveController === controller) {
      workspaceMapLoading.value = false
    }
  }
}

function openWorkspaceMapTab() {
  inspectorTab.value = 'map'
  if (!displayedMapData.value) {
    void loadWorkspaceMap()
  }
}

function handleOpenTurnMap(payload: {
  mapData: MapResolveResult
  selectedId?: string
}) {
  pinnedTurnMap.value = payload.mapData
  mapSelectedId.value =
    payload.selectedId ?? payload.mapData.items[0]?.id ?? null
  if (isMobileViewport.value) {
    mapModalOpen.value = true
  } else {
    rightOpen.value = true
    inspectorTab.value = 'map'
  }
}

watch(
  [
    () => props.workspaceId,
    () => props.workspaceListings,
    () => props.activeWorkspace?.destination_address,
  ],
  () => {
    pinnedTurnMap.value = null
    if (inspectorTab.value === 'map' && !latestTurnMapContext.value) {
      void loadWorkspaceMap()
    }
  },
)

onBeforeUnmount(() => {
  mapResolveController?.abort()
})

async function loadAuthSources(
  cityName: string,
  fallbackStatuses: SourceStatus[],
) {
  try {
    const response = await fetchExternalSources(cityName)
    authSources.value = response.sources.filter((item) => item.enabled)
  } catch {
    if (!authSources.value.length && fallbackStatuses.length) {
      authSources.value = fallbackStatuses.map((status) => ({
        provider: status.provider,
        label: status.label,
        enabled: true,
        supports_city: status.status !== 'unsupported_city',
        requires_cookie: status.provider === 'beike',
        cookie_ready: status.status === 'ok',
        setup_command: status.setup_command ?? null,
      }))
    }
  }
}

async function openSourceAuthDialog(payload: {
  provider: AuthProvider
  statuses: SourceStatus[]
  searchArgs?: TraceExternalSearchResult['searchArgs']
}) {
  const statusMap: Partial<Record<ExternalProvider, SourceStatus>> = {}
  for (const item of payload.statuses) {
    statusMap[item.provider] = item
  }
  authStatuses.value = statusMap
  authInitialProvider.value = payload.provider
  authTriggerSearchArgs.value = payload.searchArgs ?? null
  await loadAuthSources(authCity.value, payload.statuses)
  authDialogOpen.value = true
}

function handleAuthDialogClosed() {
  authDialogOpen.value = false
  authInitialProvider.value = null
}

function reloadAuthSourcesFromStatuses() {
  void loadAuthSources(
    authCity.value,
    Object.values(authStatuses.value).filter((s): s is SourceStatus =>
      Boolean(s),
    ),
  )
}

function handleAuthConnected(provider: AuthProvider) {
  reloadAuthSourcesFromStatuses()
  chatAuthNotice.onConnected({
    provider,
    sources: authSources.value,
    statuses: authStatuses.value,
    searchArgs: authTriggerSearchArgs.value,
    effectiveCity: effectiveCity.value,
    effectiveBudget: effectiveBudget.value,
    effectiveLease: effectiveLease.value,
  })
}

function handleAuthDisconnected(provider: AuthProvider) {
  reloadAuthSourcesFromStatuses()
  chatAuthNotice.onDisconnected(provider)
}

function dismissAuthConnectedNotice() {
  chatAuthNotice.dismiss()
}

function triggerAuthResearch() {
  chatAuthNotice.triggerResearch()
}

async function loadWorkspaceDocuments(wsId: string) {
  const token = ++latestDocumentsLoad
  documentsLoading.value = true
  documentsError.value = ''
  try {
    const list = await fetchWorkspaceDocuments(wsId)
    if (token !== latestDocumentsLoad || wsId !== props.workspaceId) return
    workspaceDocuments.value = list
  } catch (cause) {
    if (token !== latestDocumentsLoad || wsId !== props.workspaceId) return
    workspaceDocuments.value = []
    documentsError.value =
      cause instanceof ApiError
        ? cause.message
        : '无法读取工作区知识库文档，请稍后重试。'
  } finally {
    if (token === latestDocumentsLoad) documentsLoading.value = false
  }
}

function handleDocumentCreated(doc: WorkspaceDocument) {
  workspaceDocuments.value = [
    doc,
    ...workspaceDocuments.value.filter((item) => item.id !== doc.id),
  ]
}

function handleDocumentDeleted(docId: string) {
  workspaceDocuments.value = workspaceDocuments.value.filter(
    (item) => item.id !== docId,
  )
  if (citationPreview.value?.documentId === docId) {
    citationPreview.value = null
  }
}

function handlePreviewCitationDocument(payload: {
  documentId: string
  sectionLabel: string | null
}) {
  citationPreview.value = payload
}

function clearReviseEditState() {
  revision.cancel()
  reviseValidationError.value = ''
  clearTaskReviseError()
}

function openReviseForAction(actionId: string) {
  if (
    revisablePendingActionId.value !== actionId ||
    taskRevising.value ||
    taskStopping.value ||
    working.value ||
    Boolean(activeTurn.value) ||
    rewinding.value ||
    isTaskRunning.value ||
    Object.keys(approvalBusyById.value).length > 0
  ) {
    return
  }
  revision.open(actionId)
  reviseValidationError.value = ''
  clearTaskReviseError()
}

function updateReviseDraft(nextText: string) {
  reviseDraft.value = nextText
  if (reviseValidationError.value && nextText.trim()) {
    reviseValidationError.value = ''
  }
}

function cancelReviseEdit() {
  if (taskRevising.value) return
  clearReviseEditState()
}

async function submitReviseForAction(actionId: string) {
  if (taskRevising.value || revisingActionId.value !== actionId) return
  const trimmed = reviseDraft.value.trim()
  if (!trimmed) {
    reviseValidationError.value = '请输入修改要求后再提交。'
    return
  }
  reviseValidationError.value = ''
  clearTaskReviseError()
  await revision.submit(reviseTask)
}

function handleResolveApproval(payload: {
  action: PendingAction
  decision: ApprovalDecision
  selectedIds?: string[]
}) {
  if (taskRevising.value) return
  clearReviseEditState()
  void resolveApproval(payload.action, payload.decision, payload.selectedIds)
}

function handleStopCurrentTask() {
  if (taskRevising.value) return
  clearReviseEditState()
  void stopTask()
}

function handleRefreshSessionProgress() {
  void refreshSession({ reconnectStream: true })
}

async function createAndSelectThread(focusComposer = true) {
  if (working.value || rewinding.value || taskRevising.value) return
  createNewSession(props.workspaceId)
  if (isMobileViewport.value) leftOpen.value = false

  if (focusComposer) {
    await nextTick()
    input.value?.focus()
  }
}

function selectThread(sessionId: string) {
  if (isMobileViewport.value) leftOpen.value = false
  if (sessionId === activeSessionId.value && !legacyMode.value && session.value)
    return
  renamingId.value = null
  deletingId.value = null
  chatAuthNotice.dismiss()
  authTriggerSearchArgs.value = null
  void selectSession(props.workspaceId, sessionId)
}

function handleComposerSubmit() {
  const mode = composerInteraction.value.mode
  if (mode === 'steer') {
    const message = text.value
    if (!message || !canSteerTask.value) return
    void steerTask(message, {
      onAccepted: () => {
        text.value = ''
      },
    })
    return
  }
  if (mode === 'answer') {
    const message = text.value
    if (!message || !canAnswerTask.value || taskInputSubmitting.value) return
    void answerTask(message, {
      onAccepted: () => {
        text.value = ''
      },
    })
    return
  }
  if (mode === 'normal') {
    void submit()
  }
}

async function restoreDraftToComposer(rawText: string) {
  if (composerInteraction.value.textareaDisabled) return
  clearDraftExclusions()
  text.value = rawText
  await nextTick()
  resizeComposer()
  input.value?.focus()
  input.value?.setSelectionRange(rawText.length, rawText.length)
}

function submit(messageOverride?: string) {
  const fromComposer = messageOverride === undefined
  const message = fromComposer ? text.value.trim() : messageOverride.trim()
  const attachments = fromComposer
    ? pendingImages.value.map((item) => item.attachment)
    : []
  if (
    (!message && !attachments.length) ||
    isBusyForNewTurn.value ||
    (fromComposer && imageProcessing.value)
  ) {
    return
  }
  clearTurnEditState()
  chatAuthNotice.dismiss()
  if (isMediumViewport.value) rightOpen.value = false
  if (isMobileViewport.value) leftOpen.value = false

  if (!fromComposer) clearDraftExclusions()
  return sendSessionTurn(message, attachments, {
    onAccepted: () => {
      if (fromComposer) {
        text.value = ''
        clearPendingImages()
      }
    },
  })
}

async function loadOlder() {
  const viewport = messages.value
  const previousHeight = viewport?.scrollHeight ?? 0
  const loaded = await loadOlderInEngine()
  if (!loaded) return
  await nextTick()
  if (viewport) {
    viewport.scrollTop += viewport.scrollHeight - previousHeight
    if (!session.value?.before) viewport.focus({ preventScroll: true })
  }
}

async function restoreLegacySession(raw: string) {
  if (working.value || rewinding.value || taskRevising.value) return
  await restoreLegacySessionInEngine(raw)
}

/* ── Inline Thread Rename & Delete ───────────────────────────────────────── */
function startRowRename(item: SessionSummary) {
  deletingId.value = null
  renamingId.value = item.id
  renameDraft.value = item.title
  void nextTick(() => {
    const el = document.querySelector<HTMLInputElement>(
      `input[data-rename-thread="${item.id}"]`,
    )
    el?.focus()
    el?.select()
  })
}

function cancelRowRename() {
  renamingId.value = null
  renameDraft.value = ''
}

async function commitRowRename(item: SessionSummary) {
  if (renameSaving.value || renamingId.value !== item.id) return
  const nextTitle = renameDraft.value.trim()
  if (!nextTitle || nextTitle === item.title) {
    cancelRowRename()
    return
  }
  renameSaving.value = true
  try {
    const updated = await renameSession(props.workspaceId, item.id, nextTitle)
    if (updated) cancelRowRename()
  } finally {
    renameSaving.value = false
  }
}

function startHeaderRename() {
  if (!activeSessionId.value || legacyMode.value) return
  headerRenaming.value = true
  headerRenameDraft.value = activeThreadTitle.value
  void nextTick(() => {
    headerRenameInput.value?.focus()
    headerRenameInput.value?.select()
  })
}

function cancelHeaderRename() {
  headerRenaming.value = false
  headerRenameDraft.value = ''
}

async function commitHeaderRename() {
  if (!headerRenaming.value || !activeSessionId.value || renameSaving.value)
    return
  const sessionId = activeSessionId.value
  const nextTitle = headerRenameDraft.value.trim()
  if (!nextTitle || nextTitle === activeThreadTitle.value) {
    cancelHeaderRename()
    return
  }
  renameSaving.value = true
  try {
    const updated = await renameSession(props.workspaceId, sessionId, nextTitle)
    if (updated) cancelHeaderRename()
  } finally {
    renameSaving.value = false
  }
}

function requestDeleteThread(id: string) {
  renamingId.value = null
  deletingId.value = id
}

async function confirmDeleteThread(id: string) {
  if (deleteBusy.value) return
  deleteBusy.value = true
  try {
    const deleted = await deleteSession(props.workspaceId, id)
    if (deleted) {
      deletingId.value = null
    }
  } finally {
    deleteBusy.value = false
  }
}

function clearTurnEditState() {
  rewindTarget.value = null
  clearRewindError()
}

/* ── Composer & Panel Toggles ────────────────────────────────────────────── */
function handleComposerInput() {
  resizeComposer()
  if (!text.value.trim()) clearDraftExclusions()
}

function resizeComposer() {
  const el = input.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`
}

function handleComposerEnter(event: KeyboardEvent) {
  if (event.isComposing || event.shiftKey) return
  event.preventDefault()
  handleComposerSubmit()
}

async function prefillPrompt(prompt: string) {
  clearDraftExclusions()
  text.value = prompt
  if (isMediumViewport.value) rightOpen.value = false
  if (isMobileViewport.value) leftOpen.value = false
  await nextTick()
  resizeComposer()
  input.value?.focus()
}

function prefillCandidate(index: number) {
  const ordinal = chineseOrdinals[index] ?? String(index + 1)
  void prefillPrompt(`安排第${ordinal}套明天10:00到10:30看房。`)
}

function askAboutSavedListing(listing: Listing) {
  void prefillPrompt(
    `帮我分析一下本工作区候选「${listing.title}」的费用、通勤和注意事项。`,
  )
}

function toggleLeftRail() {
  const next = !leftOpen.value
  leftOpen.value = next
  if (next && isMobileViewport.value) rightOpen.value = false
}

function toggleRightRail() {
  const next = !rightOpen.value
  rightOpen.value = next
  if (next && isMobileViewport.value) leftOpen.value = false
}

function closeDrawers() {
  if (isMobileViewport.value) leftOpen.value = false
  if (isMediumViewport.value) rightOpen.value = false
}

function openSessionDialog() {
  clearDialogError()
  dialogOpen.value = true
}

function openIntegrationsDialog(focusSection: 'agent-config' | null = null) {
  integrationsFocusSection.value = focusSection
  integrationsDialogOpen.value = true
}

function handleIntegrationsDialogClosed() {
  integrationsDialogOpen.value = false
  integrationsFocusSection.value = null
}

function handleAgentConfigUpdated(config: AgentConfig) {
  agentConfig.value = config
}

async function loadAgentConfig() {
  try {
    agentConfig.value = await fetchAgentConfig()
  } catch {
    // Non-critical metadata fetch; composer remains usable if endpoint fails.
  }
}

function handleWorkspacePick(wsId: string) {
  railWsMenuOpen.value = false
  if (wsId !== props.workspaceId) emit('selectWorkspace', wsId)
}

function handleNewWorkspaceFromRail() {
  railWsMenuOpen.value = false
  emit('openWorkspaceDialog', null)
}

function handleEditWorkspaceFromRail() {
  railWsMenuOpen.value = false
  emit('openWorkspaceDialog', props.activeWorkspace)
}

function syncResponsivePanels(initial = false) {
  const mobile = mobileMedia?.matches ?? false
  const medium = mediumMedia?.matches ?? false
  const prevMobile = isMobileViewport.value
  const prevMedium = isMediumViewport.value
  isMobileViewport.value = mobile
  isMediumViewport.value = medium

  if (initial) {
    leftOpen.value = !mobile
    rightOpen.value = !medium
    return
  }
  if (mobile && !prevMobile) {
    leftOpen.value = false
    rightOpen.value = false
  } else if (!mobile && prevMobile) {
    leftOpen.value = true
  }
  if (medium && !prevMedium) {
    rightOpen.value = false
  } else if (!medium && prevMedium) {
    rightOpen.value = true
  }
}

function handleDocumentPointerDown(event: PointerEvent) {
  if (!railWsMenuOpen.value) return
  const target = event.target as Node | null
  if (target && railWsMenuRoot.value?.contains(target)) return
  railWsMenuOpen.value = false
}

function handleEscape(event: KeyboardEvent) {
  if (event.key !== 'Escape' || rewindTarget.value) return
  if (railWsMenuOpen.value) {
    railWsMenuOpen.value = false
    return
  }
  if (renamingId.value) {
    cancelRowRename()
    return
  }
  if (headerRenaming.value) {
    cancelHeaderRename()
    return
  }
  if (revisingActionId.value !== null) {
    if (!taskRevising.value) {
      const closedActionId = revisingActionId.value
      cancelReviseEdit()
      void nextTick(() => {
        document
          .querySelector<HTMLButtonElement>(
            `button[data-revise-trigger="${closedActionId}"]`,
          )
          ?.focus()
      })
    }
    return
  }
  if (deletingId.value) {
    deletingId.value = null
    return
  }
  if (showBackdrop.value) {
    closeDrawers()
  }
}

watch(text, () => {
  void nextTick(resizeComposer)
})

watch(
  () => props.workspaceId,
  (wsId) => {
    railWsMenuOpen.value = false
    citationPreview.value = null
    void loadWorkspaceThreads(wsId)
    void loadWorkspaceDocuments(wsId)
  },
  { immediate: true },
)

watch(
  [() => session.value?.id, () => session.value?.turns.at(-1)?.id],
  ([nextSessionId, nextTurnId], [prevSessionId, prevTurnId]) => {
    if (!nextSessionId || nextTurnId == null) return
    if (
      !agentConfig.value ||
      (nextSessionId === prevSessionId && nextTurnId !== prevTurnId)
    ) {
      void loadAgentConfig()
    }
  },
)

watch(
  [
    () => session.value?.id,
    () => session.value?.turns.at(-1)?.id,
    () => activeTurn.value?.request_id,
    () => activePendingAction.value?.id,
    () => liveSteps.value.length,
    () => isTaskRunning.value,
    () => isTaskVerifying.value,
    () => isTaskStopRequested.value,
    () => session.value?.task?.status,
    () => partitionedTaskInputs.value.allInputs.length,
    () => lateTaskInputNotice.value?.input.id,
  ],
  () => {
    if (messages.value) messages.value.scrollTop = messages.value.scrollHeight
  },
  { flush: 'post' },
)

watch(revisablePendingActionId, (nextId) => {
  if (
    revisingActionId.value &&
    revisingActionId.value !== nextId &&
    !taskRevising.value
  ) {
    revision.cancel()
    reviseValidationError.value = ''
  }
})

function handleMediaChange() {
  syncResponsivePanels(false)
}

let lastAutoRefreshAt = 0
const AUTO_REFRESH_COOLDOWN_MS = 800

function shouldAutoRefreshSession(): boolean {
  if (
    !session.value ||
    working.value ||
    rewinding.value ||
    sessionLoading.value ||
    taskStopping.value ||
    taskRevising.value ||
    Object.keys(approvalBusyById.value).length > 0
  ) {
    return false
  }
  return (
    isTaskActive.value ||
    Boolean(activePendingAction.value) ||
    taskStopPendingConfirmation.value ||
    Boolean(activeTurn.value)
  )
}

function triggerSilentSessionRefresh(
  options: { force?: boolean; reconnectStream?: boolean } = {},
) {
  if (!shouldAutoRefreshSession()) return
  const now = Date.now()
  if (!options.force && now - lastAutoRefreshAt < AUTO_REFRESH_COOLDOWN_MS) {
    return
  }
  lastAutoRefreshAt = now
  void refreshSession({
    silent: true,
    reconnectStream: options.reconnectStream,
  })
}

function handleVisibilityChange() {
  if (document.visibilityState !== 'visible') return
  triggerSilentSessionRefresh()
}

function handleWindowFocus() {
  triggerSilentSessionRefresh()
}

function handleWindowOnline() {
  triggerSilentSessionRefresh({ force: true, reconnectStream: true })
}

onMounted(() => {
  mediumMedia = window.matchMedia('(max-width: 72rem)')
  mobileMedia = window.matchMedia('(max-width: 52rem)')
  syncResponsivePanels(true)
  mediumMedia.addEventListener('change', handleMediaChange)
  mobileMedia.addEventListener('change', handleMediaChange)
  window.addEventListener('keydown', handleEscape)
  window.addEventListener('focus', handleWindowFocus)
  window.addEventListener('online', handleWindowOnline)
  document.addEventListener('pointerdown', handleDocumentPointerDown)
  document.addEventListener('visibilitychange', handleVisibilityChange)
  void loadAgentConfig()
})

onBeforeUnmount(() => {
  mediumMedia?.removeEventListener('change', handleMediaChange)
  mobileMedia?.removeEventListener('change', handleMediaChange)
  window.removeEventListener('keydown', handleEscape)
  window.removeEventListener('focus', handleWindowFocus)
  window.removeEventListener('online', handleWindowOnline)
  document.removeEventListener('pointerdown', handleDocumentPointerDown)
  document.removeEventListener('visibilitychange', handleVisibilityChange)
  clearScrollRaf()
  clearPendingImages()
})
</script>

<template>
  <main class="shell agent-page" data-page="agent" tabindex="-1">
    <AgentRewindDialog
      v-if="rewindTarget"
      :target="rewindTarget"
      :load="previewRewind"
      :confirm="rewindSessionTurn"
      :action="rewindAction"
      :error="editError"
      @cancel="clearTurnEditState"
    />
    <div class="agent-shell" :class="shellClasses">
      <!-- Left Rail: Workspace & Conversation History -->
      <aside
        id="agent-history-rail"
        class="agent-left-rail"
        :class="{
          'is-open': leftOpen,
          'is-collapsed': !isMobileViewport && !leftOpen,
        }"
        :inert="isMobileViewport && !leftOpen"
        aria-label="工作区与对话历史"
      >
        <div ref="rail-ws-menu" class="agent-left-ws-bar">
          <button
            type="button"
            class="agent-ws-trigger"
            aria-haspopup="menu"
            :aria-expanded="railWsMenuOpen"
            @click="railWsMenuOpen = !railWsMenuOpen"
          >
            <span class="agent-ws-icon" aria-hidden="true">
              <FolderKanban :size="15" />
            </span>
            <span class="agent-ws-copy">
              <span class="agent-ws-name">{{
                activeWorkspace?.name ?? '默认工作区'
              }}</span>
              <span class="agent-ws-sub">{{ workspaceSubtitle }}</span>
            </span>
            <ChevronDown
              :size="14"
              class="agent-ws-chevron"
              :class="{ rotated: railWsMenuOpen }"
              aria-hidden="true"
            />
          </button>

          <button
            type="button"
            class="agent-icon-subtle"
            title="编辑工作区条件与偏好"
            aria-label="编辑工作区条件与偏好"
            @click="handleEditWorkspaceFromRail"
          >
            <Settings2 :size="15" aria-hidden="true" />
          </button>

          <button
            v-if="isMobileViewport"
            type="button"
            class="agent-icon-subtle"
            aria-label="收起对话历史"
            @click="leftOpen = false"
          >
            <X :size="16" aria-hidden="true" />
          </button>

          <div
            v-if="railWsMenuOpen"
            class="agent-ws-popover liquid-glass-panel"
            role="menu"
            aria-label="切换工作区"
          >
            <ul class="agent-ws-list" role="list">
              <li v-for="ws in workspaces" :key="ws.id">
                <button
                  type="button"
                  role="menuitemradio"
                  class="agent-ws-option"
                  :aria-checked="ws.id === workspaceId"
                  @click="handleWorkspacePick(ws.id)"
                >
                  <span class="agent-ws-option-main">
                    <span class="agent-ws-option-name">{{ ws.name }}</span>
                    <span class="agent-ws-option-meta">
                      {{ ws.city ? `${ws.city} · ` : ''
                      }}{{ ws.session_count }} 对话 ·
                      {{ ws.listing_count }} 候选
                    </span>
                  </span>
                  <Check
                    v-if="ws.id === workspaceId"
                    :size="14"
                    class="agent-ws-check"
                    aria-hidden="true"
                  />
                </button>
              </li>
            </ul>
            <button
              type="button"
              class="agent-ws-create-btn"
              @click="handleNewWorkspaceFromRail"
            >
              <Plus :size="14" aria-hidden="true" />
              新建工作区
            </button>
          </div>
        </div>

        <div class="agent-left-action">
          <button
            type="button"
            class="agent-new-thread-btn liquid-glass-control"
            :disabled="working || rewinding || taskRevising"
            @click="createAndSelectThread(true)"
          >
            <SquarePen :size="15" aria-hidden="true" />
            <span>新建对话</span>
          </button>
        </div>

        <div class="agent-thread-scroll" role="region" aria-label="对话列表">
          <div
            v-if="sessionsLoading && !sessions.length"
            class="agent-thread-loading"
            role="status"
          >
            <Loader2 :size="16" class="spin-icon" aria-hidden="true" />
            <span>加载对话历史…</span>
          </div>

          <div v-else-if="!sessions.length" class="agent-thread-empty">
            <MessageSquare :size="20" aria-hidden="true" />
            <p class="agent-thread-empty-title">暂无历史对话</p>
            <p class="agent-thread-empty-hint">
              在右侧直接输入需求，或点击上方新建对话。
            </p>
          </div>

          <div v-else class="agent-thread-groups">
            <section
              v-for="group in groupedSessions"
              :key="group.label"
              class="agent-thread-group"
              :aria-label="group.label"
            >
              <h3 class="agent-thread-group-label">{{ group.label }}</h3>
              <ul class="agent-thread-list" role="list">
                <li
                  v-for="item in group.items"
                  :key="item.id"
                  class="agent-thread-row press"
                  :class="{
                    'is-active': !legacyMode && item.id === activeSessionId,
                    'is-editing': renamingId === item.id,
                    'is-deleting': deletingId === item.id,
                  }"
                >
                  <form
                    v-if="renamingId === item.id"
                    class="agent-thread-rename-form"
                    @submit.prevent="commitRowRename(item)"
                  >
                    <input
                      v-model="renameDraft"
                      :data-rename-thread="item.id"
                      type="text"
                      maxlength="80"
                      required
                      aria-label="重命名对话"
                      :disabled="renameSaving"
                      @keydown.escape.prevent="cancelRowRename"
                      @blur="commitRowRename(item)"
                    />
                  </form>

                  <div
                    v-else-if="deletingId === item.id"
                    class="agent-thread-delete-bar"
                    role="alert"
                  >
                    <span>删除此对话？</span>
                    <div class="agent-thread-delete-actions">
                      <button
                        type="button"
                        class="agent-mini-danger"
                        :disabled="deleteBusy"
                        @click="confirmDeleteThread(item.id)"
                      >
                        {{ deleteBusy ? '…' : '删除' }}
                      </button>
                      <button
                        type="button"
                        class="agent-mini-cancel"
                        :disabled="deleteBusy"
                        @click="deletingId = null"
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
                        !legacyMode && item.id === activeSessionId
                          ? 'true'
                          : undefined
                      "
                      @click="selectThread(item.id)"
                    >
                      <span class="agent-thread-top">
                        <span class="agent-thread-title">{{
                          item.title || '新对话'
                        }}</span>
                        <span
                          v-if="item.has_pending"
                          class="agent-pending-dot"
                          title="有待审批操作"
                          aria-label="有待审批操作"
                        ></span>
                      </span>
                      <span class="agent-thread-meta">
                        <span class="agent-thread-preview">
                          {{
                            item.last_message_preview ||
                            (item.turn_count
                              ? `${item.turn_count} 轮对话`
                              : '空白对话')
                          }}
                        </span>
                        <span class="agent-thread-time">
                          {{ formatRelativeTime(item.updated_at) }}
                        </span>
                      </span>
                    </button>

                    <div class="agent-thread-actions">
                      <button
                        type="button"
                        class="agent-row-icon-btn"
                        title="重命名对话"
                        aria-label="重命名对话"
                        @click.stop="startRowRename(item)"
                      >
                        <Pencil :size="13" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        class="agent-row-icon-btn is-danger"
                        title="删除对话"
                        aria-label="删除对话"
                        @click.stop="requestDeleteThread(item.id)"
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

      <!-- Center Pane: Main Conversation Stream -->
      <section class="agent-main" aria-labelledby="agent-workspace-title">
        <header class="agent-header">
          <div class="agent-header-left">
            <button
              type="button"
              class="agent-icon-subtle agent-rail-toggle"
              :class="{ 'is-active': leftOpen }"
              aria-label="切换对话列表"
              :aria-expanded="leftOpen"
              aria-controls="agent-history-rail"
              title="切换左侧对话列表"
              @click="toggleLeftRail"
            >
              <PanelLeft :size="17" aria-hidden="true" />
            </button>

            <div class="agent-thread-heading">
              <form
                v-if="headerRenaming"
                class="agent-header-rename-form"
                @submit.prevent="commitHeaderRename"
              >
                <input
                  ref="header-rename-input"
                  v-model="headerRenameDraft"
                  type="text"
                  maxlength="80"
                  required
                  aria-label="编辑当前对话标题"
                  :disabled="renameSaving"
                  @keydown.escape.prevent="cancelHeaderRename"
                  @blur="commitHeaderRename"
                />
              </form>
              <template v-else>
                <h1
                  id="agent-workspace-title"
                  class="agent-header-title"
                  :class="{ 'is-editable': !!activeSessionId && !legacyMode }"
                  :title="
                    activeSessionId && !legacyMode
                      ? '双击或点击右侧铅笔重命名'
                      : undefined
                  "
                  @dblclick="startHeaderRename"
                >
                  {{ activeThreadTitle }}
                </h1>
                <button
                  v-if="activeSessionId && !legacyMode"
                  type="button"
                  class="agent-title-edit-btn"
                  title="重命名当前对话"
                  aria-label="重命名当前对话"
                  @click="startHeaderRename"
                >
                  <Pencil :size="13" aria-hidden="true" />
                </button>
              </template>
            </div>
          </div>

          <div class="agent-header-actions">
            <span
              v-if="
                taskStatusDisplay &&
                (session?.task || isTaskRunning || isTaskVerifying || working)
              "
              class="agent-task-pill"
              :class="`is-${taskStatusDisplay.tone}`"
              :data-task-status="effectiveTaskStatus ?? 'running'"
              role="status"
            >
              <span class="agent-task-pill-dot" aria-hidden="true"></span>
              {{ taskStatusDisplay.pillLabel }}
            </span>

            <span
              v-if="session"
              class="agent-mode-pill"
              :class="{ 'is-live': session.mode === 'model' }"
            >
              <span class="agent-mode-dot" aria-hidden="true"></span>
              {{ session.mode === 'model' ? '真实模型' : '演示回放' }}
            </span>

            <button
              type="button"
              class="agent-icon-subtle"
              title="Agent 配置与集成"
              aria-label="Agent 配置与集成"
              @click="openIntegrationsDialog(null)"
            >
              <Blocks :size="16" aria-hidden="true" />
            </button>

            <button
              type="button"
              class="agent-icon-subtle"
              title="跨设备会话凭据同步"
              aria-label="会话同步与恢复"
              @click="openSessionDialog"
            >
              <KeyRound :size="16" aria-hidden="true" />
            </button>

            <button
              type="button"
              class="agent-icon-subtle agent-rail-toggle"
              :class="{ 'is-active': rightOpen }"
              aria-label="切换工作区检查器"
              :aria-expanded="rightOpen"
              aria-controls="agent-context-rail"
              title="切换右侧上下文、候选与知识库面板"
              @click="toggleRightRail"
            >
              <PanelRight :size="17" aria-hidden="true" />
              <span
                v-if="hasAnyPending"
                class="agent-toggle-dot"
                :aria-label="
                  activePendingAction ? '有待审批操作' : '有历史看房草稿'
                "
              ></span>
            </button>
          </div>
        </header>

        <AgentApprovalHistory
          v-if="!legacyMode && session && session.id === activeSessionId"
          :key="session.id"
          :session-id="session.id"
          :workspace-id="workspaceId"
          :records="approvalRecords"
        />

        <div v-if="error" class="agent-error-banner" role="alert">
          <AlertCircle :size="16" aria-hidden="true" />
          <span>{{ error }}</span>
          <button
            type="button"
            class="agent-banner-dismiss"
            aria-label="关闭提示"
            @click="clearError"
          >
            <X :size="15" aria-hidden="true" />
          </button>
        </div>

        <div
          ref="agent-messages"
          class="agent-viewport"
          tabindex="0"
          role="region"
          aria-label="聊天消息"
        >
          <div
            v-if="sessionLoading && !session"
            class="agent-loading-state"
            role="status"
          >
            <Loader2 :size="20" class="spin-icon" aria-hidden="true" />
            <span>正在读取对话记录…</span>
          </div>

          <div
            v-else-if="
              (!session || !session.turns.length) &&
              !activePendingAction &&
              !partitionedTaskInputs.allInputs.length &&
              !activeTurn &&
              !isTaskRunning &&
              !isTaskVerifying
            "
            class="agent-welcome"
          >
            <div class="agent-welcome-emblem" aria-hidden="true">
              <Sparkles :size="24" />
            </div>
            <h2>今天想找什么样的房子？</h2>
            <p class="agent-welcome-sub">
              告诉我城市、预算、通勤目的地或租房法规问题，我来帮你筛房、算费用、排看房。
            </p>
            <div v-if="activeWorkspace" class="agent-welcome-ws-chip">
              <FolderKanban :size="13" aria-hidden="true" />
              <span>{{ activeWorkspace.name }}</span>
              <span v-if="activeWorkspace.city" class="agent-ws-chip-sep"
                >· {{ activeWorkspace.city }}</span
              >
              <span
                v-if="activeWorkspace.max_monthly_rent_cny"
                class="agent-ws-chip-sep"
              >
                · ¥{{ formatAmount(activeWorkspace.max_monthly_rent_cny) }}/月
              </span>
              <span
                v-if="activeWorkspace.destination_address"
                class="agent-ws-chip-sep"
              >
                · 往 {{ activeWorkspace.destination_address }}
              </span>
            </div>
            <ul class="agent-starter-grid" role="list">
              <li v-for="card in starterCards" :key="card.title">
                <button
                  type="button"
                  class="agent-starter-card press"
                  :disabled="isBusyForNewTurn"
                  @click="submit(card.prompt)"
                >
                  <span class="agent-starter-icon" aria-hidden="true">
                    <component :is="card.icon" :size="17" />
                  </span>
                  <span class="agent-starter-copy">
                    <strong>{{ card.title }}</strong>
                    <span>{{ card.desc }}</span>
                    <em v-if="card.hint" class="agent-starter-hint">
                      {{ card.hint }}
                    </em>
                  </span>
                </button>
              </li>
            </ul>
          </div>

          <div v-else class="agent-stream">
            <div v-if="session?.before" class="agent-load-older">
              <button
                type="button"
                class="secondary agent-older-btn"
                :disabled="working || rewinding || taskRevising"
                @click="loadOlder"
              >
                <History :size="15" aria-hidden="true" />
                读取更早消息
              </button>
            </div>

            <ol class="agent-turns">
              <li
                v-for="turn in session?.turns ?? []"
                :key="turn.id"
                class="agent-turn"
                :class="{
                  'is-task-continuation': isTaskContinuationTurn(turn),
                  'is-task-revision': isTaskUserOnlyTurn(turn),
                }"
              >
                <div
                  v-if="!isTaskContinuationTurn(turn)"
                  class="agent-user-row"
                >
                  <button
                    v-if="turn.text?.trim()"
                    type="button"
                    class="agent-turn-edit-btn"
                    title="回退并重新编辑"
                    aria-label="重新编辑"
                    :disabled="rewinding || taskStopping || taskRevising"
                    @click="rewindTarget = { turn_id: turn.id }"
                  >
                    <Pencil :size="14" aria-hidden="true" />
                  </button>
                  <p class="agent-user-bubble">
                    <span class="visually-hidden">你说：</span>
                    <span
                      v-if="isTaskUserOnlyTurn(turn)"
                      class="agent-user-revision-tag"
                    >
                      修改要求
                    </span>
                    <span>{{ turn.text || '（已发送房源截图）' }}</span>
                  </p>
                </div>

                <AgentTaskInputs
                  v-if="turn.id === partitionedTaskInputs.firstTaskTurnId"
                  :rewind-disabled="rewinding || taskStopping || taskRevising"
                  :inputs="partitionedTaskInputs.beforeFirstTaskTurn"
                  :task-status="effectiveTaskStatus"
                  :can-restore-to-composer="false"
                  @rewind="rewindTarget = { input_id: $event }"
                />
                <div
                  v-if="!isTaskUserOnlyTurn(turn)"
                  class="agent-assistant-row"
                >
                  <span class="agent-msg-avatar" aria-hidden="true">
                    <Sparkles :size="15" />
                  </span>
                  <div class="agent-assistant-body">
                    <div v-if="turn.reply" class="agent-prose">
                      <MarkdownMessage :value="turn.reply" />
                    </div>
                    <AgentTurnCards
                      :turn="turn"
                      :pending="session?.pending ?? null"
                      :is-latest-pending-turn="turn.id === latestPendingTurnId"
                      :busy="approvalCardProps.busy"
                      :workspace-id="workspaceId"
                      :saved-references="savedReferences"
                      :snapshot-warning="snapshotWarning"
                      :effective-city="effectiveCity"
                      :effective-budget="effectiveBudget"
                      :effective-lease="effectiveLease"
                      @prefill="prefillPrompt"
                      @listing-saved="emit('listingsUpdated')"
                      @preview-document="handlePreviewCitationDocument"
                      @open-source-auth="openSourceAuthDialog"
                      @open-map="handleOpenTurnMap"
                    >
                      <template #approval="{ action }">
                        <AgentApprovalCard
                          v-if="
                            action.id !== activePendingAction?.id ||
                            turn.id === activeApprovalTurn?.id
                          "
                          :action="action"
                          v-bind="approvalCardProps"
                        />
                      </template>
                    </AgentTurnCards>
                    <AgentTraceCard :turn="turn" />
                  </div>
                </div>
                <AgentTaskInputs
                  :rewind-disabled="rewinding || taskStopping || taskRevising"
                  :inputs="partitionedTaskInputs.afterTurnById[turn.id] ?? []"
                  :task-status="
                    turn.task_id === session?.task?.id
                      ? effectiveTaskStatus
                      : null
                  "
                  :can-restore-to-composer="
                    !composerInteraction.textareaDisabled
                  "
                  @rewind="rewindTarget = { input_id: $event }"
                  @restore-draft="restoreDraftToComposer"
                />
              </li>

              <li
                v-if="activeTurn"
                class="agent-turn agent-turn-live"
                :class="{
                  'is-task-continuation': isLiveTurnContinuation,
                }"
              >
                <div v-if="!isLiveTurnContinuation" class="agent-user-row">
                  <button
                    type="button"
                    class="agent-turn-edit-btn"
                    title="回退并重新编辑"
                    aria-label="重新编辑"
                    :disabled="rewinding || taskStopping || taskRevising"
                    @click="
                      rewindTarget = { request_id: activeTurn.request_id }
                    "
                  >
                    <Pencil :size="14" aria-hidden="true" />
                  </button>
                  <div class="agent-user-bubble">
                    <span class="visually-hidden">你说：</span>
                    <span
                      v-if="activeTurn.attachments?.length"
                      class="agent-user-attach-tag"
                    >
                      <ImageIcon :size="13" aria-hidden="true" />
                      已附 {{ activeTurn.attachments.length }} 张房源截图
                    </span>
                    <span v-if="activeTurn.text">{{ activeTurn.text }}</span>
                  </div>
                </div>

                <div class="agent-assistant-row">
                  <span
                    class="agent-msg-avatar"
                    :class="{ 'is-pulsing': working }"
                    aria-hidden="true"
                  >
                    <Sparkles :size="15" />
                  </span>
                  <div class="agent-assistant-body">
                    <template v-if="working">
                      <div
                        class="agent-live-timeline"
                        role="status"
                        aria-live="polite"
                      >
                        <ol class="agent-live-step-list" role="list">
                          <li
                            v-for="(item, idx) in liveSteps"
                            :key="liveStepKey(item, idx)"
                            class="agent-live-step-item"
                            :class="`is-${item.status}`"
                          >
                            <span
                              class="agent-live-step-icon"
                              aria-hidden="true"
                            >
                              <Loader2
                                v-if="item.status === 'running'"
                                :size="13"
                                class="spin-icon"
                              />
                              <Check
                                v-else-if="item.status === 'ok'"
                                :size="13"
                              />
                              <AlertCircle
                                v-else-if="item.status === 'error'"
                                :size="13"
                              />
                              <HelpCircle v-else :size="13" />
                            </span>
                            <span class="agent-live-step-copy">
                              <span class="agent-live-step-label">
                                <span
                                  v-if="item.step > 0"
                                  class="agent-live-step-num num"
                                  >{{ item.step }}.</span
                                >
                                {{ item.label
                                }}{{
                                  item.status === 'running' &&
                                  !item.label.endsWith('…')
                                    ? '…'
                                    : ''
                                }}
                              </span>
                              <span
                                v-if="
                                  item.isParallel || item.parallel_group != null
                                "
                                class="agent-parallel-pill"
                              >
                                并行
                              </span>
                              <span
                                v-if="item.duration_ms != null"
                                class="agent-live-step-duration num"
                              >
                                {{ formatLiveDuration(item.duration_ms) }}
                              </span>
                              <span
                                v-if="item.summary"
                                class="agent-live-step-summary"
                              >
                                {{ item.summary }}
                              </span>
                            </span>
                          </li>
                        </ol>
                        <span class="visually-hidden">{{ progress }}</span>
                      </div>

                      <div
                        v-if="streamingReply"
                        class="agent-prose agent-streaming-prose"
                        aria-live="polite"
                      >
                        <MarkdownMessage :value="streamingReply" streaming />
                      </div>
                    </template>

                    <div
                      v-else
                      class="agent-interrupted-card"
                      role="status"
                      aria-live="polite"
                    >
                      <div class="agent-interrupted-copy">
                        <WifiOff :size="16" aria-hidden="true" />
                        <div>
                          <p class="agent-interrupted-title">
                            {{ progress || '连接中断，可以恢复这一轮。' }}
                          </p>
                          <p class="field-note">
                            服务端已保留本轮进度，恢复不会重复写入。
                          </p>
                        </div>
                      </div>
                      <button
                        type="button"
                        class="secondary"
                        @click="resumeTurn"
                      >
                        <RotateCcw :size="15" aria-hidden="true" /> 恢复这一轮
                      </button>
                    </div>
                  </div>
                </div>
              </li>

              <li
                v-else-if="isTaskRunning || isTaskVerifying || taskStopping"
                class="agent-turn agent-turn-live is-task-continuation"
                :data-task-live="
                  taskStopping
                    ? 'stopping'
                    : isTaskVerifying
                      ? 'verifying'
                      : 'running'
                "
              >
                <div class="agent-assistant-row">
                  <span class="agent-msg-avatar is-pulsing" aria-hidden="true">
                    <Sparkles :size="15" />
                  </span>
                  <div class="agent-assistant-body">
                    <div
                      class="agent-live-timeline agent-task-live-card"
                      role="status"
                      aria-live="polite"
                    >
                      <div class="agent-live-step-item is-running">
                        <span class="agent-live-step-icon" aria-hidden="true">
                          <Loader2 :size="13" class="spin-icon" />
                        </span>
                        <span class="agent-live-step-copy">
                          <span class="agent-live-step-label">
                            {{
                              taskStopping || taskStopPendingConfirmation
                                ? '正在中止本轮任务…'
                                : isTaskVerifying && isTaskStopRequested
                                  ? '核实中 · 已受理中止，正在核实已批准的写入结果…'
                                  : isTaskVerifying
                                    ? '核实中 · 正在核实已批准的写入结果…'
                                    : '生成中 · 正在自动续跑本轮任务…'
                            }}
                          </span>
                          <span class="agent-live-step-summary">
                            {{
                              isTaskVerifying && isTaskStopRequested
                                ? '核实期间不会生成新的待审批操作；核实完成后将中止剩余事项并保留已生效的变更。'
                                : isTaskVerifying
                                  ? '结果明确前不会重复写入或发出替代审批卡，可等待核实完成或中止剩余事项。'
                                  : '服务端已持久化进度，刷新或切换会话后仍可查看最新结果。'
                            }}
                          </span>
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              </li>
              <li
                v-if="partitionedTaskInputs.trailing.length"
                class="agent-turn"
              >
                <AgentTaskInputs
                  :rewind-disabled="rewinding || taskStopping || taskRevising"
                  :inputs="partitionedTaskInputs.trailing"
                  :task-status="effectiveTaskStatus"
                  :can-restore-to-composer="
                    !composerInteraction.textareaDisabled
                  "
                  @rewind="rewindTarget = { input_id: $event }"
                  @restore-draft="restoreDraftToComposer"
                />
              </li>
            </ol>
            <!-- The proposal may still be on an older page. -->
            <AgentApprovalCard
              v-if="activePendingAction && !activeApprovalTurn"
              :action="activePendingAction"
              v-bind="approvalCardProps"
            />
          </div>
        </div>

        <p class="visually-hidden" role="status">{{ answerAnnouncement }}</p>

        <div class="agent-composer-dock">
          <div
            v-if="lateTaskInputNotice"
            class="agent-cancelled-notice"
            role="status"
          >
            <span
              >{{ lateTaskInputNotice.title }}。{{
                lateTaskInputNotice.detail
              }}</span
            >
            <button
              type="button"
              class="agent-cancelled-dismiss"
              aria-label="关闭未应用提示"
              @click="clearLateTaskInputNotice"
            >
              <X :size="14" />
            </button>
          </div>
          <div
            v-if="authConnectedNotice"
            class="agent-auth-connected-banner"
            role="status"
            aria-live="polite"
          >
            <div class="agent-auth-connected-copy">
              <CheckCircle2
                :size="16"
                class="agent-auth-connected-icon"
                aria-hidden="true"
              />
              <span>{{ authConnectedNotice.message }}</span>
            </div>
            <div class="agent-auth-connected-actions">
              <button
                type="button"
                class="agent-auth-research-btn press"
                :disabled="isBusyForNewTurn"
                @click="triggerAuthResearch"
              >
                <Search :size="14" aria-hidden="true" />
                <span>重新找房</span>
              </button>
              <button
                type="button"
                class="agent-cancelled-dismiss"
                aria-label="关闭平台连接成功提示"
                @click="dismissAuthConnectedNotice"
              >
                <X :size="14" aria-hidden="true" />
              </button>
            </div>
          </div>

          <div
            v-if="taskStopPendingConfirmation"
            class="agent-task-banner is-warning"
            role="alert"
            aria-live="polite"
          >
            <div class="agent-task-banner-copy">
              <AlertCircle
                :size="15"
                class="agent-task-banner-icon"
                aria-hidden="true"
              />
              <div class="agent-task-banner-text">
                <strong>中止待确认</strong>
                <span>{{
                  taskStopNotice || '未收到服务端回执，请核对最新进度。'
                }}</span>
              </div>
            </div>
            <div class="agent-task-banner-actions">
              <button
                type="button"
                class="secondary agent-task-banner-btn"
                @click="handleRefreshSessionProgress"
              >
                <RotateCcw :size="13" aria-hidden="true" />
                核对进度
              </button>
            </div>
          </div>

          <div
            v-else-if="session?.task && taskStatusDisplay"
            class="agent-task-banner"
            :class="`is-${taskStatusDisplay.tone}`"
            :data-task-banner-status="effectiveTaskStatus"
            :data-task-stop-requested="isTaskStopRequested ? 'true' : undefined"
            role="status"
            aria-live="polite"
          >
            <div class="agent-task-banner-copy">
              <Loader2
                v-if="
                  taskStatusDisplay.tone === 'running' ||
                  taskStatusDisplay.tone === 'verifying'
                "
                :size="15"
                class="agent-task-banner-icon spin-icon"
                aria-hidden="true"
              />
              <ShieldCheck
                v-else-if="taskStatusDisplay.tone === 'waiting'"
                :size="15"
                class="agent-task-banner-icon"
                aria-hidden="true"
              />
              <CheckCircle2
                v-else-if="taskStatusDisplay.tone === 'completed'"
                :size="15"
                class="agent-task-banner-icon"
                aria-hidden="true"
              />
              <Square
                v-else
                :size="12"
                fill="currentColor"
                class="agent-task-banner-icon"
                aria-hidden="true"
              />
              <div class="agent-task-banner-text">
                <strong>{{ taskStatusDisplay.bannerTitle }}</strong>
                <span>{{ taskStatusDisplay.bannerDetail }}</span>
              </div>
            </div>
            <div class="agent-task-banner-actions">
              <button
                v-if="
                  (isTaskRunning || isTaskVerifying) &&
                  !taskPolling &&
                  !taskStopping &&
                  !working
                "
                type="button"
                class="secondary agent-task-banner-btn"
                @click="handleRefreshSessionProgress"
              >
                <RotateCcw :size="13" aria-hidden="true" />
                核对进度
              </button>
              <button
                v-if="
                  effectiveTaskStatus === 'waiting_continue' &&
                  !legacyMode &&
                  !taskStopping
                "
                type="button"
                class="agent-task-banner-btn press"
                :disabled="
                  taskContinuing ||
                  working ||
                  rewinding ||
                  session.task.continue_after_turn_id == null
                "
                @click="continueTask()"
              >
                {{ taskContinuing ? '正在继续…' : '继续本轮任务' }}
              </button>
              <button
                v-if="canStopTask"
                type="button"
                class="secondary agent-task-stop-btn press"
                :disabled="taskStopping"
                @click="handleStopCurrentTask"
              >
                <Loader2
                  v-if="taskStopping"
                  :size="13"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <Square
                  v-else
                  :size="11"
                  fill="currentColor"
                  aria-hidden="true"
                />
                {{ taskStopping ? '中止中…' : '中止本轮任务' }}
              </button>
              <a
                v-else-if="
                  (effectiveTaskStatus === 'completed' ||
                    effectiveTaskStatus === 'stopped') &&
                  hasApprovedViewingInSession
                "
                href="#viewings"
                class="agent-shortcut-link agent-task-schedule-link"
              >
                前往「看房日程」
              </a>
            </div>
          </div>

          <div
            v-if="cancelledNotice"
            class="agent-cancelled-notice"
            role="status"
            aria-live="polite"
          >
            <Square
              :size="12"
              class="agent-cancelled-icon"
              aria-hidden="true"
            />
            <span>{{ cancelledNotice }}</span>
            <button
              type="button"
              class="agent-cancelled-dismiss"
              aria-label="关闭已停止提示"
              @click="clearCancelledNotice"
            >
              <X :size="14" aria-hidden="true" />
            </button>
          </div>

          <div
            v-if="nextStepChips.length"
            class="agent-followups"
            aria-label="推荐下一步"
          >
            <button
              v-for="chip in nextStepChips"
              :key="chip"
              type="button"
              class="agent-followup-chip"
              :disabled="isBusyForNewTurn"
              @click="submit(chip)"
            >
              <Sparkles :size="13" aria-hidden="true" />
              <span>{{ chip }}</span>
            </button>
          </div>

          <form
            class="agent-composer liquid-glass"
            :class="{ 'is-drag-over': isDragOver }"
            @submit.prevent="handleComposerSubmit"
            @dragenter="handleComposerDragEnter"
            @dragover="handleComposerDragOver"
            @dragleave="handleComposerDragLeave"
            @drop="handleComposerDrop"
          >
            <div
              v-if="pendingImages.length || imageProcessing"
              class="agent-composer-attachments"
              role="region"
              aria-label="待发送房源截图"
            >
              <div
                v-for="item in pendingImages"
                :key="item.id"
                class="agent-thumb-item"
              >
                <img
                  :src="item.previewUrl"
                  :alt="item.attachment.filename || '房源截图预览'"
                  class="agent-thumb-img"
                />
                <button
                  type="button"
                  class="agent-thumb-remove"
                  aria-label="移除图片"
                  :disabled="isBusyForNewTurn"
                  @click="removePendingImage(item.id)"
                >
                  <X :size="12" aria-hidden="true" />
                </button>
              </div>
              <div
                v-if="imageProcessing"
                class="agent-thumb-loading"
                role="status"
              >
                <Loader2 :size="15" class="spin-icon" aria-hidden="true" />
              </div>
            </div>

            <div v-if="isDragOver" class="agent-drop-hint" aria-hidden="true">
              <ImagePlus :size="15" />
              <span
                >松开即可添加房源截图（最多 {{ MAX_PENDING_IMAGES }} 张）</span
              >
            </div>

            <div v-if="draftExclusions.length" role="status">
              仅下次发送时排除 {{ draftExclusions.length }} 套候选房源
              <button
                class="secondary"
                type="button"
                @click="clearDraftExclusions"
              >
                取消排除
              </button>
            </div>
            <textarea
              ref="agent-input"
              v-model="text"
              rows="1"
              maxlength="2000"
              aria-label="输入租房需求"
              :placeholder="
                composerInteraction.placeholder ??
                (pendingImages.length
                  ? '可补充说明（如：提取房源并按当前预算检查），或直接发送图片…'
                  : activeWorkspace?.city
                    ? `在「${activeWorkspace.name}」提问：搜平台房源、粘贴截图、算通勤或查法规…`
                    : '告诉我城市、预算、通勤需求，或粘贴/拖入房源截图…')
              "
              :disabled="composerInteraction.textareaDisabled"
              @input="handleComposerInput"
              @paste="handleComposerPaste"
              @keydown.enter="handleComposerEnter"
            />
            <div class="agent-composer-footer">
              <div class="agent-composer-tools">
                <input
                  ref="image-file-input"
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  multiple
                  class="visually-hidden"
                  @change="handleImageFileChange"
                />
                <button
                  type="button"
                  class="agent-attach-btn press"
                  aria-label="上传房源截图"
                  :title="`上传房源截图（最多 ${MAX_PENDING_IMAGES} 张，支持粘贴或拖放）`"
                  :disabled="
                    !composerInteraction.allowAttachments ||
                    imageProcessing ||
                    pendingImages.length >= MAX_PENDING_IMAGES
                  "
                  @click="openImagePicker"
                >
                  <ImagePlus :size="17" aria-hidden="true" />
                </button>

                <div v-if="contextMeter" class="agent-context-meter-wrap">
                  <button
                    type="button"
                    class="agent-context-meter press num"
                    :class="[
                      `is-${contextMeter.tone}`,
                      {
                        'is-overridden': contextMeter.isOverridden,
                        'is-pending-next': contextMeter.pendingNextTurn,
                      },
                    ]"
                    :aria-label="contextMeter.ariaLabel"
                    :aria-describedby="contextMeterTooltipId"
                    @click="openIntegrationsDialog('agent-config')"
                  >
                    <span
                      class="agent-context-meter-dot"
                      aria-hidden="true"
                    ></span>
                    <span class="agent-context-meter-label-desktop">
                      {{ contextMeter.desktopLabel }}
                    </span>
                    <span class="agent-context-meter-label-mobile">
                      {{ contextMeter.mobileLabel }}
                    </span>
                    <span
                      v-if="contextMeter.isOverridden"
                      class="agent-context-meter-override"
                      aria-hidden="true"
                    >
                      自定义
                    </span>
                    <span
                      v-if="contextMeter.isOverridden"
                      class="agent-context-meter-override-dot"
                      aria-hidden="true"
                    ></span>
                  </button>

                  <div
                    :id="contextMeterTooltipId"
                    class="agent-context-tooltip"
                    role="tooltip"
                  >
                    <div class="agent-context-tooltip-head">
                      <span class="agent-context-tooltip-title"
                        >上下文水位</span
                      >
                      <span
                        class="agent-context-tooltip-source"
                        :class="
                          contextMeter.isOverridden ? 'is-override' : 'is-env'
                        "
                      >
                        {{ contextMeter.sourceLabel }}
                      </span>
                    </div>
                    <dl class="agent-context-tooltip-list num">
                      <div
                        v-for="row in contextMeter.detailRows"
                        :key="row.label"
                        class="agent-context-tooltip-row"
                      >
                        <dt>{{ row.label }}</dt>
                        <dd>{{ row.value }}</dd>
                      </div>
                    </dl>
                    <p
                      v-if="contextMeter.pendingNextTurnNote"
                      class="agent-context-tooltip-pending"
                    >
                      {{ contextMeter.pendingNextTurnNote }}
                    </p>
                    <p class="agent-context-tooltip-hint">
                      点击打开上下文预算配置
                    </p>
                  </div>
                </div>

                <span class="agent-composer-hint">
                  {{
                    composerInteraction.hintLabel ??
                    'Enter 发送 · Shift + Enter 换行 · 支持粘贴/拖入截图'
                  }}
                </span>
              </div>
              <button
                v-if="showComposerStopGeneration"
                type="button"
                class="agent-stop-btn press"
                :class="{ 'is-cancelling': cancelling }"
                aria-label="停止生成"
                title="停止生成"
                :disabled="cancelling"
                @click="handleStopGeneration"
              >
                <Loader2
                  v-if="cancelling"
                  :size="16"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <Square
                  v-else
                  :size="13"
                  fill="currentColor"
                  aria-hidden="true"
                />
              </button>
              <button
                v-else-if="showComposerStopTask"
                type="button"
                class="agent-stop-btn press"
                :class="{ 'is-cancelling': taskStopping }"
                aria-label="中止本轮任务"
                title="中止本轮任务"
                :disabled="taskStopping"
                @click="handleStopCurrentTask"
              >
                <Loader2
                  v-if="taskStopping"
                  :size="16"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <Square
                  v-else
                  :size="13"
                  fill="currentColor"
                  aria-hidden="true"
                />
              </button>
              <button
                v-if="
                  composerInteraction.mode !== 'blocked' ||
                  (!showComposerStopGeneration && !showComposerStopTask)
                "
                type="submit"
                class="agent-send-btn"
                :aria-label="composerInteraction.submitLabel"
                :title="composerInteraction.submitLabel"
                :disabled="composerSubmitDisabled"
              >
                <Loader2
                  v-if="taskInputSubmitting"
                  :size="17"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <ArrowUp v-else :size="17" aria-hidden="true" />
              </button>
            </div>
          </form>
        </div>
      </section>

      <!-- Mobile / Medium Drawer Backdrop -->
      <div
        v-if="showBackdrop"
        class="agent-drawer-backdrop"
        aria-hidden="true"
        @click="closeDrawers"
      ></div>

      <!-- Right Rail: Workspace Inspector -->
      <aside
        id="agent-context-rail"
        class="agent-context-rail"
        :class="{
          'is-open': rightOpen,
          'is-collapsed': !isMediumViewport && !rightOpen,
        }"
        :inert="isMediumViewport && !rightOpen"
        aria-label="工作区检查器"
      >
        <div class="agent-rail-head">
          <div
            ref="inspector-tabs-root"
            class="agent-inspector-tabs sliding-pill-track"
            role="tablist"
            aria-label="检查器视图"
            @pointerover="onInspectorPointerOver"
            @pointerleave="onInspectorPointerLeave"
          >
            <span
              class="sliding-pill-hover"
              :style="inspectorHoverPillStyle"
              aria-hidden="true"
            ></span>
            <span
              class="sliding-pill-active"
              :style="inspectorActivePillStyle"
              aria-hidden="true"
            ></span>
            <button
              type="button"
              role="tab"
              data-pill-item
              class="agent-inspector-tab"
              :aria-selected="inspectorTab === 'context'"
              @click="inspectorTab = 'context'"
            >
              上下文
              <span
                v-if="hasAnyPending"
                class="agent-pending-dot"
                :aria-label="
                  activePendingAction ? '有待审批操作' : '有历史看房草稿'
                "
              ></span>
            </button>
            <button
              type="button"
              role="tab"
              data-pill-item
              class="agent-inspector-tab"
              :aria-selected="inspectorTab === 'listings'"
              @click="inspectorTab = 'listings'"
            >
              本区候选
              <span v-if="workspaceListings.length" class="agent-tab-badge num">
                {{ workspaceListings.length }}
              </span>
            </button>
            <button
              type="button"
              role="tab"
              data-pill-item
              class="agent-inspector-tab"
              :aria-selected="inspectorTab === 'map'"
              @click="openWorkspaceMapTab"
            >
              地图
            </button>
            <button
              type="button"
              role="tab"
              data-pill-item
              class="agent-inspector-tab"
              :aria-selected="inspectorTab === 'docs'"
              @click="inspectorTab = 'docs'"
            >
              知识库
              <span
                v-if="workspaceDocuments.length"
                class="agent-tab-badge num"
              >
                {{ workspaceDocuments.length }}
              </span>
            </button>
          </div>
          <button
            v-if="isMediumViewport"
            type="button"
            class="agent-icon-subtle"
            aria-label="收起工作区检查器"
            @click="rightOpen = false"
          >
            <X :size="16" aria-hidden="true" />
          </button>
        </div>

        <!-- Tab 1: 上下文 -->
        <div
          v-if="inspectorTab === 'context'"
          class="agent-rail-scroll"
          role="tabpanel"
        >
          <section
            v-if="activePendingAction"
            class="agent-rail-section"
            aria-labelledby="ctx-pending-action-title"
          >
            <h3 id="ctx-pending-action-title" class="agent-rail-label">
              待审批操作
            </h3>
            <div
              class="agent-rail-pending agent-rail-approval"
              :data-approval-id="activePendingAction.id"
              :data-approval-tool="activePendingAction.tool"
            >
              <span class="badge badge-warning">
                <ShieldCheck :size="14" aria-hidden="true" />
                待审批操作
              </span>
              <p class="agent-rail-pending-title">
                {{ activePendingAction.title }}
              </p>
              <p
                v-if="approvalSummary(activePendingAction)"
                class="agent-rail-approval-summary"
              >
                {{ approvalSummary(activePendingAction) }}
              </p>
              <ApprovalPreview :preview="activePendingAction.preview" />
              <p
                v-if="activePendingAction.tool === 'manage_viewing'"
                class="agent-approval-local-note"
              >
                批准后仅更新本地看房日程，不会自动联系房东或中介。
              </p>
              <button type="button" class="secondary" @click="locateApproval">
                定位到审批卡
              </button>
            </div>
          </section>

          <section class="agent-rail-section" aria-labelledby="ctx-ws-title">
            <div class="agent-rail-label-row">
              <h3 id="ctx-ws-title" class="agent-rail-label">
                工作区条件 &amp; 偏好档案
              </h3>
              <button
                type="button"
                class="agent-rail-link-btn"
                @click="emit('openWorkspaceDialog', activeWorkspace)"
              >
                <Pencil :size="12" aria-hidden="true" />
                编辑
              </button>
            </div>

            <dl class="agent-stat-grid">
              <div
                class="agent-stat-tile"
                :class="{ 'is-set': Boolean(workspaceCity) }"
              >
                <dt>城市</dt>
                <dd>{{ workspaceCity ?? '待补充' }}</dd>
              </div>
              <div
                class="agent-stat-tile"
                :class="{ 'is-set': Boolean(workspaceLease) }"
              >
                <dt>计划租期</dt>
                <dd>
                  {{ workspaceLease ? `${workspaceLease} 个月` : '待补充' }}
                </dd>
              </div>
              <div
                class="agent-stat-tile agent-stat-wide"
                :class="{ 'is-set': Boolean(workspaceBudget) }"
              >
                <dt>月租上限</dt>
                <dd>
                  {{
                    workspaceBudget
                      ? `¥${formatAmount(workspaceBudget)}/月`
                      : '待补充'
                  }}
                </dd>
              </div>
              <div
                v-if="activeWorkspace?.destination_address"
                class="agent-stat-tile agent-stat-wide is-set"
              >
                <dt>公司 / 通勤地</dt>
                <dd class="agent-stat-dest">
                  <MapPin :size="13" aria-hidden="true" />
                  <span>{{ activeWorkspace.destination_address }}</span>
                </dd>
              </div>
              <button
                v-else
                type="button"
                class="agent-stat-tile agent-stat-wide agent-stat-btn"
                @click="emit('openWorkspaceDialog', activeWorkspace)"
              >
                <dt>公司 / 通勤地</dt>
                <dd>+ 设置公司地址以测算距离</dd>
              </button>
            </dl>

            <div
              v-if="activeWorkspace?.preferences_text"
              class="agent-pref-card"
            >
              <span class="agent-pref-label">租房偏好</span>
              <p class="agent-pref-text">
                {{ activeWorkspace.preferences_text }}
              </p>
            </div>
            <button
              v-else
              type="button"
              class="agent-pref-add"
              @click="emit('openWorkspaceDialog', activeWorkspace)"
            >
              + 添加偏好档案（如禁顶楼、独立卫浴、民水民电）
            </button>

            <div
              v-if="temporaryCriteriaTags.length"
              class="agent-temp-criteria-card"
              role="note"
              aria-label="本次临时找房条件"
            >
              <div class="agent-temp-criteria-head">
                <span class="agent-temp-criteria-label">临时找房条件</span>
                <span class="agent-temp-criteria-scope">仅当前会话生效</span>
              </div>
              <ul class="agent-temp-criteria-tags num" role="list">
                <li
                  v-for="(tag, idx) in temporaryCriteriaTags"
                  :key="`temp-criteria-${idx}-${tag}`"
                  class="agent-temp-criteria-tag"
                >
                  {{ tag }}
                </li>
              </ul>
            </div>
          </section>

          <WorkspaceMemoriesSection
            :workspace-id="workspaceId"
            :refresh-trigger="memoriesRefreshKey"
          />

          <WorkspaceSkillsSection :workspace-id="workspaceId" />

          <section
            v-if="session?.pending"
            class="agent-rail-section"
            aria-labelledby="ctx-pending-title"
          >
            <h3 id="ctx-pending-title" class="agent-rail-label">
              历史看房草稿
            </h3>
            <div class="agent-rail-pending">
              <span class="badge badge-warning">
                <CalendarClock :size="14" aria-hidden="true" />
                {{
                  session.pending.operation === 'create'
                    ? '历史看房草稿 · 只读'
                    : '历史改期草稿 · 只读'
                }}
              </span>
              <p class="agent-rail-pending-title">
                {{ session.pending.listing_title }}
              </p>
              <p class="agent-rail-pending-slot">
                {{ showSlot(session.pending.slot) }}
              </p>
              <p class="agent-rail-approval-summary">
                旧会话遗留的看房草稿已改为只读提示，请前往「看房日程」页查看或处理。
              </p>
              <div class="agent-rail-pending-actions">
                <a href="#viewings" class="agent-shortcut-link">
                  前往「看房日程」
                </a>
              </div>
            </div>
          </section>

          <section
            class="agent-rail-section"
            aria-labelledby="ctx-candidates-title"
          >
            <div class="agent-rail-label-row">
              <h3 id="ctx-candidates-title" class="agent-rail-label">
                当前对话候选（可引用）
              </h3>
              <span v-if="candidates.length" class="agent-rail-count">
                {{ candidates.length }} 套
              </span>
            </div>

            <ul
              v-if="candidates.length"
              class="agent-candidate-list"
              role="list"
            >
              <li v-for="(item, index) in candidates" :key="item.id">
                <button
                  type="button"
                  class="agent-candidate-item press"
                  :disabled="isBusyForNewTurn"
                  :title="`点击预约第${chineseOrdinals[index] ?? index + 1}套看房`"
                  @click="prefillCandidate(index)"
                >
                  <span class="agent-ordinal-badge">#{{ index + 1 }}</span>
                  <span class="agent-candidate-info">
                    <span class="agent-candidate-title">{{ item.title }}</span>
                    <span class="agent-candidate-meta">
                      {{ item.city }} · ¥{{
                        formatAmount(item.monthly_rent_cny)
                      }}/月
                    </span>
                  </span>
                  <CalendarPlus
                    :size="15"
                    class="agent-candidate-action"
                    aria-hidden="true"
                  />
                </button>
              </li>
            </ul>
            <p v-else class="agent-rail-empty">
              筛选或补录房源后，这里会列出可用「第一套 / 前两套」引用的候选。
            </p>
          </section>

          <section
            v-if="session?.summary"
            class="agent-rail-section"
            aria-label="记忆摘要"
          >
            <details class="agent-summary-card">
              <summary>
                <span>记忆摘要</span>
                <ChevronDown
                  :size="15"
                  class="agent-summary-chevron"
                  aria-hidden="true"
                />
              </summary>
              <p class="agent-summary-body">{{ session.summary }}</p>
            </details>
          </section>
        </div>

        <!-- Tab 2: 本区候选 -->
        <div
          v-else-if="inspectorTab === 'listings'"
          class="agent-rail-scroll"
          role="tabpanel"
        >
          <div class="agent-saved-shortcuts">
            <a href="#candidates" class="agent-shortcut-link">全部候选</a>
            <a href="#compare" class="agent-shortcut-link">比较房源</a>
          </div>

          <ul
            v-if="workspaceListings.length"
            class="agent-saved-list"
            role="list"
          >
            <li
              v-for="listing in workspaceListings"
              :key="listing.id"
              class="agent-saved-card press"
            >
              <div class="agent-saved-top">
                <p class="agent-saved-title" :title="listing.title">
                  {{ listing.title }}
                </p>
                <span
                  v-if="isSnapshotFallback(listing)"
                  class="badge badge-warning agent-saved-snapshot-badge"
                  :title="snapshotFallbackMessage(listing)"
                >
                  快照待核实
                </span>
                <span class="agent-saved-source">
                  {{
                    listing.source_kind === 'external'
                      ? listing.source_name
                      : sourceKindLabels[listing.source_kind]
                  }}
                </span>
              </div>
              <p
                v-if="isSnapshotFallback(listing)"
                class="agent-saved-snapshot-note"
                role="note"
              >
                {{ snapshotFallbackMessage(listing) }}
              </p>
              <div class="agent-saved-bottom">
                <span class="agent-saved-meta">
                  <span>{{ listing.district || listing.city }}</span>
                  <strong class="agent-saved-price"
                    >¥{{ displayRent(listing) }}/月</strong
                  >
                </span>
                <div
                  v-if="confirmRemoveListingId === listing.id"
                  class="agent-saved-confirm"
                  role="group"
                  aria-label="确认移除候选"
                >
                  <button
                    type="button"
                    class="agent-saved-confirm-danger"
                    @click="
                      () => {
                        confirmRemoveListingId = null
                        emit('removeListing', listing)
                      }
                    "
                  >
                    移除
                  </button>
                  <button
                    type="button"
                    class="agent-saved-confirm-cancel"
                    @click="confirmRemoveListingId = null"
                  >
                    取消
                  </button>
                </div>
                <div v-else class="agent-saved-actions">
                  <button
                    type="button"
                    class="agent-ask-btn"
                    :disabled="isBusyForNewTurn"
                    @click="askAboutSavedListing(listing)"
                  >
                    <MessageSquarePlus :size="13" aria-hidden="true" />
                    问助手
                  </button>
                  <button
                    type="button"
                    class="agent-row-icon-btn is-danger"
                    :aria-label="`移除候选 ${listing.title}`"
                    title="从候选移除"
                    @click="confirmRemoveListingId = listing.id"
                  >
                    <Trash2 :size="13" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </li>
          </ul>

          <div v-else class="agent-rail-empty-box">
            <p class="agent-rail-empty">
              当前工作区暂无已保存的候选房源。可以在找房页收藏，或在对话中让助手帮你补录。
            </p>
            <a href="#find" class="agent-shortcut-link">去搜索平台房源</a>
          </div>
        </div>

        <!-- Tab 3: 地图 -->
        <div
          v-else-if="inspectorTab === 'map'"
          class="agent-rail-map-pane"
          role="tabpanel"
        >
          <RentalMapView
            :map-data="displayedMapData"
            :loading="workspaceMapLoading"
            :selected-id="mapSelectedId"
            :compact="true"
            :expandable="true"
            :expanded="false"
            @select="(id) => (mapSelectedId = id)"
            @toggle-expand="mapModalOpen = true"
            @focus-company="emit('openWorkspaceDialog', activeWorkspace)"
          />
        </div>

        <!-- Tab 4: 知识库 -->
        <WorkspaceDocumentsPanel
          v-else
          :workspace-id="workspaceId"
          :documents="workspaceDocuments"
          :loading="documentsLoading"
          :load-error="documentsError"
          :busy="isBusyForNewTurn"
          @ask-doc="prefillPrompt"
          @created="handleDocumentCreated"
          @deleted="handleDocumentDeleted"
          @retry="loadWorkspaceDocuments(workspaceId)"
        />
      </aside>
    </div>

    <AgentSessionDialog
      v-if="dialogOpen"
      :credentials="credentials"
      :busy="working"
      :restore-error="dialogError"
      @closed="dialogOpen = false"
      @restore="restoreLegacySession"
      @new-session="
        () => {
          dialogOpen = false
          void createAndSelectThread(true)
        }
      "
    />

    <SourceAuthDialog
      v-if="authDialogOpen"
      :city="authCity"
      :sources="authSources"
      :source-statuses="authStatuses"
      :initial-provider="authInitialProvider"
      @closed="handleAuthDialogClosed"
      @connected="handleAuthConnected"
      @disconnected="handleAuthDisconnected"
    />

    <WorkspaceDocumentPreviewDialog
      v-if="citationPreview"
      :workspace-id="workspaceId"
      :document-id="citationPreview.documentId"
      :highlight-section="citationPreview.sectionLabel"
      :busy="isBusyForNewTurn"
      @closed="citationPreview = null"
      @ask-doc="prefillPrompt"
    />

    <IntegrationsDialog
      v-if="integrationsDialogOpen"
      :focus-section="integrationsFocusSection"
      @closed="handleIntegrationsDialogClosed"
      @agent-config-updated="handleAgentConfigUpdated"
    />

    <RentalMapDialog
      v-if="mapModalOpen"
      :map-data="displayedMapData"
      :loading="workspaceMapLoading"
      :selected-id="mapSelectedId"
      @closed="mapModalOpen = false"
      @select="(id) => (mapSelectedId = id)"
    />
  </main>
</template>
