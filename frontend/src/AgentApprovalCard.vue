<script setup lang="ts">
import {
  AlertTriangle,
  ArrowUp,
  Check,
  CheckCircle2,
  Loader2,
  Pencil,
  ShieldCheck,
  Square,
  X,
} from 'lucide-vue-next'
import { computed, nextTick, ref, useId, useTemplateRef, watch } from 'vue'
import ApprovalPreview from './ApprovalPreview.vue'
import type { AgentTaskStatus, ApprovalStatus, PendingAction } from './agent'
import {
  extractApprovalFailureDetail,
  extractApprovedSnapshotFallbacks,
  formatApprovalExpiredMessage,
  resolveEffectivePendingAction,
  approvalSummary,
  approvedActionLabel,
  partiallyUndone,
  savedListingReceipts,
  getSaveOptions,
  type ApprovalDecision,
} from './session/approvals'
import { isApprovalCardActionable } from './session/tasks'

const props = defineProps<{
  action: PendingAction
  history?: boolean
  sessionId: string | null
  pendingAction: PendingAction | null
  resolvedActions: Readonly<Record<string, PendingAction>>
  approvalBusyById: Readonly<Record<string, ApprovalDecision>>
  approvalErrorById: Readonly<Record<string, string>>
  busy: boolean
  canStopTask?: boolean
  taskStopping?: boolean
  taskStatus?: AgentTaskStatus | null
  taskPendingActionId?: string | null
  taskStopRequested?: boolean
  canReviseActionId?: string | null
  revisingActionId?: string | null
  reviseDraft?: string
  taskRevising?: boolean
  reviseError?: string
}>()
const emit = defineEmits<{
  resolveApproval: [
    payload: {
      action: PendingAction
      decision: ApprovalDecision
      selectedIds?: string[]
    },
  ]
  stopTask: []
  openRevise: [actionId: string]
  updateReviseDraft: [text: string]
  cancelRevise: []
  submitRevise: [actionId: string]
}>()
const effectivePendingAction = computed<PendingAction | null>(() =>
  resolveEffectivePendingAction(
    props.action,
    props.pendingAction,
    props.resolvedActions,
  ),
)

const approvalBusy = computed<ApprovalDecision | null>(() => {
  const id = effectivePendingAction.value?.id
  return id ? (props.approvalBusyById[id] ?? null) : null
})

const approvalError = computed<string>(() => {
  const id = effectivePendingAction.value?.id
  return id ? (props.approvalErrorById[id] ?? '') : ''
})

const effectiveApprovalStatus = computed<ApprovalStatus | null>(
  () => effectivePendingAction.value?.status ?? null,
)

const isActionablePending = computed(() =>
  isApprovalCardActionable({
    effectiveAction: effectivePendingAction.value,
    activeSessionPending: props.pendingAction,
    isStreamingOrBusy: props.busy,
    taskStatus: props.taskStatus,
  }),
)

const displayApprovalStatus = computed<ApprovalStatus | null>(() => {
  const status = effectiveApprovalStatus.value
  if (status === 'verifying') return 'verifying'
  if (
    status === 'pending' &&
    props.taskStatus === 'verifying' &&
    effectivePendingAction.value?.id &&
    props.taskPendingActionId === effectivePendingAction.value.id
  ) {
    return 'verifying'
  }
  if (status === 'pending' && !isActionablePending.value) {
    return 'expired'
  }
  return status
})

const saveOptions = computed(() => getSaveOptions(effectivePendingAction.value))
const preview = computed(() => {
  const fields = effectivePendingAction.value?.preview ?? {}
  if (!saveOptions.value) return fields
  return Object.fromEntries(
    Object.entries(fields).filter(
      ([key]) => !['房源', '月租', '房源列表', '房源数量'].includes(key),
    ),
  )
})
const selectedIds = ref<string[]>([])
const noSelection = computed(
  () => Boolean(saveOptions.value) && !selectedIds.value.length,
)
watch(
  [() => effectivePendingAction.value?.id, () => Boolean(saveOptions.value)],
  () => {
    selectedIds.value =
      saveOptions.value
        ?.filter((option) => option.selected)
        .map((option) => option.id) ?? []
  },
  { immediate: true },
)

const approvalSnapshotFallbacks = computed(() =>
  extractApprovedSnapshotFallbacks(effectivePendingAction.value),
)

const approvalFailureDetail = computed(() =>
  extractApprovalFailureDetail(effectivePendingAction.value),
)

const receipts = computed(() =>
  savedListingReceipts(effectivePendingAction.value),
)
const partial = computed(() => partiallyUndone(effectivePendingAction.value))
const approvalStatusLabel = computed(() => {
  const status = displayApprovalStatus.value
  if (status === 'verifying') return '核实中'
  if (
    status === 'approved' &&
    props.history &&
    !partial.value &&
    effectivePendingAction.value?.result?.undone !== true
  )
    return '已批准 · 已保留'
  if (status === 'approved')
    return approvedActionLabel(effectivePendingAction.value)
  if (status === 'rejected') return '已拒绝'
  if (status === 'failed') {
    return approvalFailureDetail.value?.code === 'approval_not_applied'
      ? '核实未生效'
      : '执行失败'
  }
  if (status === 'expired') return '已失效'
  return '待审批操作'
})

const isViewingApproval = computed(
  () => effectivePendingAction.value?.tool === 'manage_viewing',
)

const approvalExpiredMessage = computed(() =>
  formatApprovalExpiredMessage(effectivePendingAction.value),
)

const reviseInputId = useId()
const reviseTextareaRef = useTemplateRef<HTMLTextAreaElement>('revise-textarea')
const reviseTriggerRef = useTemplateRef<HTMLButtonElement>('revise-trigger-btn')

const canReviseThisCard = computed(
  () =>
    isActionablePending.value &&
    Boolean(props.canReviseActionId) &&
    effectivePendingAction.value?.id === props.canReviseActionId,
)

const isReviseOpen = computed(
  () =>
    canReviseThisCard.value &&
    props.revisingActionId === effectivePendingAction.value?.id,
)

function resizeReviseTextarea(el?: HTMLTextAreaElement | null) {
  const target = el ?? reviseTextareaRef.value
  if (!target) return
  target.style.height = 'auto'
  target.style.height = `${Math.min(target.scrollHeight, 180)}px`
}

watch(isReviseOpen, (open, wasOpen) => {
  if (open && !wasOpen) {
    void nextTick(() => {
      const el = reviseTextareaRef.value
      if (!el) return
      resizeReviseTextarea(el)
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
      el.focus()
      const end = el.value.length
      el.setSelectionRange(end, end)
    })
  }
})

function handleApprovalDecision(decision: ApprovalDecision) {
  const action = effectivePendingAction.value
  const targetSessionId = action?.session_id || props.sessionId
  if (
    !action ||
    !targetSessionId ||
    !isActionablePending.value ||
    props.busy ||
    props.taskStopping ||
    props.taskRevising ||
    approvalBusy.value !== null
  ) {
    return
  }
  if (decision === 'approve' && saveOptions.value) {
    if (noSelection.value) return
    emit('resolveApproval', {
      action,
      decision,
      selectedIds: [...selectedIds.value],
    })
    return
  }
  emit('resolveApproval', { action, decision })
}

function handleStopTask() {
  if (
    !props.canStopTask ||
    props.taskStopping ||
    props.taskRevising ||
    approvalBusy.value !== null
  ) {
    return
  }
  emit('stopTask')
}

function handleOpenRevise() {
  const action = effectivePendingAction.value
  if (
    !action ||
    !canReviseThisCard.value ||
    props.busy ||
    props.taskStopping ||
    props.taskRevising ||
    approvalBusy.value !== null
  ) {
    return
  }
  if (isReviseOpen.value) {
    reviseTextareaRef.value?.focus()
    return
  }
  emit('openRevise', action.id)
}

function handleReviseInput(event: Event) {
  const target = event.target as HTMLTextAreaElement | null
  if (!target) return
  resizeReviseTextarea(target)
  emit('updateReviseDraft', target.value)
}

function handleCancelRevise() {
  if (props.taskRevising) return
  emit('cancelRevise')
  void nextTick(() => {
    reviseTriggerRef.value?.focus()
  })
}

function handleSubmitRevise() {
  const action = effectivePendingAction.value
  if (
    !action ||
    !isReviseOpen.value ||
    props.busy ||
    props.taskStopping ||
    props.taskRevising ||
    approvalBusy.value !== null
  ) {
    return
  }
  emit('submitRevise', action.id)
}

function handleReviseEnter(event: KeyboardEvent) {
  if (event.isComposing || event.shiftKey) return
  event.preventDefault()
  if (props.taskRevising) return
  handleSubmitRevise()
}
</script>
<template>
  <!-- Structured HITL Approval Card -->
  <div
    v-if="effectivePendingAction && displayApprovalStatus"
    class="agent-approval-card"
    tabindex="-1"
    :class="`is-${displayApprovalStatus}`"
    :data-approval-record-id="history ? effectivePendingAction.id : undefined"
    :data-approval-id="history ? undefined : effectivePendingAction.id"
    :data-approval-status="history ? undefined : displayApprovalStatus"
    :data-approval-tool="history ? undefined : effectivePendingAction.tool"
    role="region"
    :aria-label="history ? '审批记录' : '待审批操作卡'"
  >
    <div class="agent-approval-head">
      <div class="agent-approval-head-left">
        <span
          class="agent-approval-icon"
          :class="`is-${displayApprovalStatus}`"
          aria-hidden="true"
        >
          <Loader2
            v-if="displayApprovalStatus === 'verifying'"
            :size="15"
            class="spin-icon"
          />
          <AlertTriangle
            v-else-if="displayApprovalStatus === 'failed'"
            :size="15"
          />
          <ShieldCheck v-else :size="15" />
        </span>
        <span
          class="agent-approval-status"
          :class="`is-${displayApprovalStatus}`"
        >
          {{ approvalStatusLabel }}
        </span>
      </div>
      <time
        v-if="history && effectivePendingAction.resolved_at"
        :datetime="effectivePendingAction.resolved_at"
        class="agent-approval-summary num"
      >
        {{
          new Date(effectivePendingAction.resolved_at).toLocaleString('zh-CN')
        }}
      </time>
      <strong class="agent-approval-title">
        {{ effectivePendingAction.title }}
      </strong>
    </div>

    <p
      v-if="
        (!saveOptions || displayApprovalStatus === 'pending') &&
        approvalSummary(effectivePendingAction)
      "
      class="agent-approval-summary"
    >
      {{ approvalSummary(effectivePendingAction) }}
    </p>

    <div
      v-if="saveOptions && displayApprovalStatus === 'pending'"
      class="agent-save-options"
      role="group"
      aria-label="选择要保存的房源"
    >
      <label
        v-for="option in saveOptions"
        :key="option.id"
        class="agent-save-option"
      >
        <input
          v-model="selectedIds"
          type="checkbox"
          :value="option.id"
          :disabled="
            busy ||
            taskStopping ||
            taskRevising ||
            isReviseOpen ||
            approvalBusy !== null
          "
        />
        <span>{{ option.title }}</span>
        <span class="num">{{ option.monthly_rent_cny }} 元/月</span>
      </label>
    </div>
    <ul
      v-else-if="saveOptions && effectiveApprovalStatus !== 'pending'"
      class="agent-save-options"
      aria-label="保存提案"
    >
      <li
        v-for="option in saveOptions"
        :key="option.id"
        class="agent-save-option"
      >
        <span>{{ option.title }}</span>
        <span class="num">{{ option.monthly_rent_cny }} 元/月</span>
        <strong v-if="displayApprovalStatus !== 'expired'">{{
          option.selected ? '已勾选' : '未选'
        }}</strong>
      </li>
    </ul>
    <ApprovalPreview :preview="preview" />

    <p
      v-if="displayApprovalStatus === 'pending' && isViewingApproval"
      class="agent-approval-local-note"
    >
      批准后仅更新本地看房日程，不会自动联系房东或中介。
    </p>

    <div v-if="approvalError" class="agent-approval-error" role="alert">
      <AlertTriangle :size="14" aria-hidden="true" />
      <div class="agent-approval-error-copy">
        <span>{{ approvalError }}</span>
        <a
          v-if="isViewingApproval"
          href="#viewings"
          class="agent-approval-viewings-link"
        >
          前往「看房日程」核对
        </a>
      </div>
    </div>

    <div
      v-if="displayApprovalStatus === 'pending'"
      class="agent-approval-actions"
    >
      <button
        type="button"
        class="agent-approval-approve-btn press"
        :disabled="
          noSelection ||
          busy ||
          taskStopping ||
          taskRevising ||
          approvalBusy !== null
        "
        @click="handleApprovalDecision('approve')"
      >
        <Loader2
          v-if="approvalBusy === 'approve'"
          :size="14"
          class="spin-icon"
          aria-hidden="true"
        />
        <Check v-else :size="14" aria-hidden="true" />
        {{
          approvalBusy === 'approve'
            ? '执行中…'
            : saveOptions
              ? `批准保存（${selectedIds.length} 套）`
              : '批准执行'
        }}
      </button>
      <button
        type="button"
        class="secondary agent-approval-reject-btn press"
        :disabled="
          busy || taskStopping || taskRevising || approvalBusy !== null
        "
        @click="handleApprovalDecision('reject')"
      >
        <Loader2
          v-if="approvalBusy === 'reject'"
          :size="14"
          class="spin-icon"
          aria-hidden="true"
        />
        <X v-else :size="14" aria-hidden="true" />
        {{ approvalBusy === 'reject' ? '处理中…' : '拒绝' }}
      </button>
      <button
        v-if="canReviseThisCard"
        ref="revise-trigger-btn"
        type="button"
        class="secondary agent-approval-revise-btn press"
        :class="{ 'is-active': isReviseOpen }"
        :data-revise-trigger="effectivePendingAction.id"
        :aria-expanded="isReviseOpen"
        :disabled="
          busy || taskStopping || taskRevising || approvalBusy !== null
        "
        @click="handleOpenRevise"
      >
        <Pencil :size="14" aria-hidden="true" />
        修改要求
      </button>
      <button
        v-if="canStopTask"
        type="button"
        class="secondary agent-approval-stop-btn press"
        :disabled="
          busy || taskStopping || taskRevising || approvalBusy !== null
        "
        @click="handleStopTask"
      >
        <Loader2
          v-if="taskStopping"
          :size="14"
          class="spin-icon"
          aria-hidden="true"
        />
        <Square v-else :size="12" fill="currentColor" aria-hidden="true" />
        {{ taskStopping ? '中止中…' : '中止本轮任务' }}
      </button>
    </div>

    <div
      v-if="isReviseOpen"
      class="agent-approval-revise-editor"
      :data-revise-action-id="effectivePendingAction.id"
      role="region"
      aria-label="修改本轮要求"
    >
      <label :for="reviseInputId" class="agent-approval-revise-label">
        修改本轮要求
      </label>
      <p class="agent-approval-revise-hint">
        用自然语言调整整个请求。提交成功后当前待审批操作失效并重新规划，已生效的看房预约在变更批准前保持不变；提交修改不代表批准写入。
      </p>
      <textarea
        :id="reviseInputId"
        ref="revise-textarea"
        :data-revise-input="effectivePendingAction.id"
        :value="reviseDraft ?? ''"
        class="agent-approval-revise-textarea"
        rows="2"
        maxlength="2000"
        placeholder="例如：全部改到周日下午，或取消西湖一居的看房预约…"
        :disabled="taskRevising"
        @input="handleReviseInput"
        @keydown.enter="handleReviseEnter"
        @keydown.escape.prevent.stop="handleCancelRevise"
      />
      <div v-if="reviseError" class="agent-approval-error" role="alert">
        <AlertTriangle :size="14" aria-hidden="true" />
        <div class="agent-approval-error-copy">
          <span>{{ reviseError }}</span>
        </div>
      </div>
      <div class="agent-approval-revise-actions">
        <button
          type="button"
          class="secondary agent-approval-revise-cancel-btn press"
          :disabled="taskRevising"
          @click="handleCancelRevise"
        >
          取消
        </button>
        <button
          type="button"
          class="agent-approval-revise-submit-btn press"
          :disabled="taskRevising || !(reviseDraft ?? '').trim()"
          @click="handleSubmitRevise"
        >
          <Loader2
            v-if="taskRevising"
            :size="14"
            class="spin-icon"
            aria-hidden="true"
          />
          <ArrowUp v-else :size="14" aria-hidden="true" />
          {{ taskRevising ? '提交中…' : '提交修改' }}
        </button>
      </div>
    </div>

    <p
      v-else-if="displayApprovalStatus === 'verifying'"
      class="agent-approval-resolved-note is-verifying"
      role="status"
    >
      <Loader2 :size="14" class="spin-icon" aria-hidden="true" />
      <span v-if="taskStopRequested">
        已受理中止，正在核实本次写入是否实际生效；核实完成后将停止剩余事项并保留已生效的变更。
      </span>
      <span v-else>
        已提交批准，正在核实写入是否实际生效；核实完成前不会重复写入或生成后续审批。
      </span>
    </p>

    <template v-else-if="displayApprovalStatus === 'approved'">
      <p class="agent-approval-resolved-note is-approved" role="status">
        <CheckCircle2 :size="14" aria-hidden="true" />
        <span v-if="effectivePendingAction.result?.undone === true"
          >回退对话时已撤销这项变更。</span
        >
        <span v-else-if="partial"
          >回退时已撤销部分房源的保存，其他房源已保留。</span
        >
        <span v-else-if="history"
          >该变更未被回退撤销，当前状态以工作区为准。</span
        >
        <span v-else-if="isViewingApproval">
          已批准执行，本地看房日程已更新（未联系房东或中介）。
          <a href="#viewings" class="agent-approval-viewings-link">
            前往「看房日程」查看
          </a>
        </span>
        <span v-else>已批准执行，工作区数据已实时同步。</span>
      </p>

      <ul
        v-if="receipts.length"
        class="agent-save-options"
        aria-label="实际保存结果"
      >
        <li v-for="row in receipts" :key="row.id" class="agent-save-option">
          <span>{{ row.title }}</span><strong>{{ row.outcome }}</strong>
        </li>
      </ul>
      <div
        v-if="approvalSnapshotFallbacks.length"
        class="agent-approval-snapshot-disclosure"
        role="note"
        aria-label="历史快照回退提示"
      >
        <p class="agent-approval-snapshot-head">
          <AlertTriangle :size="14" aria-hidden="true" />
          <span>以下房源已按历史快照保存，联系前请先核实在租状态</span>
        </p>
        <ul class="agent-approval-snapshot-list" role="list">
          <li
            v-for="(item, idx) in approvalSnapshotFallbacks"
            :key="`approval-fallback-${idx}-${item.title}`"
            class="agent-approval-snapshot-item"
          >
            <strong class="agent-approval-snapshot-title">{{
              item.title
            }}</strong>
            <span class="agent-approval-snapshot-message">{{
              item.message
            }}</span>
          </li>
        </ul>
      </div>
    </template>

    <div
      v-else-if="displayApprovalStatus === 'failed'"
      class="agent-approval-resolved-note is-failed"
      role="status"
    >
      <AlertTriangle :size="14" aria-hidden="true" />
      <div class="agent-approval-error-copy">
        <span>{{
          approvalFailureDetail?.message ??
          '操作未能生效，请核对最新日程或房源状态。'
        }}</span>
        <a
          v-if="isViewingApproval"
          href="#viewings"
          class="agent-approval-viewings-link"
        >
          前往「看房日程」核对
        </a>
      </div>
    </div>

    <p
      v-else-if="displayApprovalStatus === 'expired'"
      class="agent-approval-resolved-note is-rejected"
      role="status"
    >
      <X :size="14" aria-hidden="true" />
      <span>{{ approvalExpiredMessage }}</span>
    </p>

    <p
      v-else-if="displayApprovalStatus === 'rejected'"
      class="agent-approval-resolved-note is-rejected"
      role="status"
    >
      <X :size="14" aria-hidden="true" />
      <span>已拒绝本次操作，未更改工作区数据。</span>
    </p>
  </div>
</template>
