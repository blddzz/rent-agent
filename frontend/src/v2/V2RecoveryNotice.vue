<script setup lang="ts">
import { AlertTriangle } from 'lucide-vue-next'
import { computed } from 'vue'
import {
  extractToolResultIdentity,
  resolveBatchMessageIdForToolResult,
} from './toolDisplay'
import type {
  ApprovalView,
  InboxItemView,
  MessageView,
  TaskErrorNotice,
} from './types'

const props = withDefaults(
  defineProps<{
    approvals?: readonly ApprovalView[]
    inboxItems?: readonly InboxItemView[]
    interruptedTask?: TaskErrorNotice | null
    messages?: readonly MessageView[]
    showWorkspaceLinks?: boolean
    showInboxText?: boolean
  }>(),
  {
    approvals: () => [],
    inboxItems: () => [],
    interruptedTask: null,
    messages: () => [],
    showWorkspaceLinks: false,
    showInboxText: true,
  },
)

const emit = defineEmits<{
  verifyWorkspace: [target: 'candidates' | 'viewings' | 'workspace']
}>()

const interruptedApprovals = computed(() =>
  props.approvals
    .filter((card) => card.status === 'interrupted')
    .map((card) => {
      const rawMessage = card.result?.message
      const message =
        typeof rawMessage === 'string' && rawMessage.trim() !== ''
          ? rawMessage.trim()
          : '服务重启导致执行结果未确认；系统不会自动重放，请先核对工作区当前记录。'
      return {
        id: card.id,
        taskId: card.task_id,
        toolCallId: card.tool_call_id,
        title: card.title,
        message,
      }
    }),
)

const interruptedToolCalls = computed(() => {
  const approvalKeys = new Set(
    interruptedApprovals.value
      .filter((item) => item.toolCallId !== '')
      .map((item) => `${item.taskId}\0${item.toolCallId}`),
  )
  const settledApprovalKeys = new Set<string>()
  for (const card of props.approvals) {
    if (
      card.tool_call_id &&
      (card.status === 'completed' ||
        card.status === 'rejected' ||
        card.status === 'failed')
    ) {
      settledApprovalKeys.add(`${card.task_id}\0${card.tool_call_id}`)
    }
  }
  const settledToolKeys = new Set<string>()
  for (const msg of props.messages) {
    if (msg.role !== 'tool_result') continue
    if (msg.details?.status === 'interrupted') continue
    const identity = extractToolResultIdentity(msg)
    if (!identity.toolCallId) continue
    const taskKey = identity.taskId ?? ''
    const batchId = resolveBatchMessageIdForToolResult(props.messages, msg)
    settledToolKeys.add(
      `${taskKey}\0${batchId !== null ? batchId : ''}\0${identity.toolCallId}`,
    )
  }
  const seen = new Set<string>()
  const result: Array<{
    key: string
    taskId: string
    toolCallId: string
    toolName: string
    message: string
  }> = []
  for (const msg of props.messages) {
    if (msg.role !== 'tool_result') continue
    const details = msg.details
    if (!details || details.status !== 'interrupted') continue
    const identity = extractToolResultIdentity(msg)
    const taskKey = identity.taskId ?? ''
    const batchId = identity.toolCallId
      ? resolveBatchMessageIdForToolResult(props.messages, msg)
      : null
    if (identity.toolCallId) {
      const callKey = `${taskKey}\0${identity.toolCallId}`
      if (approvalKeys.has(callKey) || settledApprovalKeys.has(callKey)) {
        continue
      }
      const batchKey = `${taskKey}\0${batchId !== null ? batchId : ''}\0${identity.toolCallId}`
      const unbatchedKey = `${taskKey}\0\0${identity.toolCallId}`
      if (
        settledToolKeys.has(batchKey) ||
        (batchId !== null && settledToolKeys.has(unbatchedKey))
      ) {
        continue
      }
    }
    const dedupKey = identity.toolCallId
      ? `${taskKey}\0${batchId !== null ? batchId : ''}\0${identity.toolCallId}`
      : `msg-${msg.id}`
    if (seen.has(dedupKey)) continue
    seen.add(dedupKey)
    const rawMessage = details.message
    const message =
      typeof rawMessage === 'string' && rawMessage.trim() !== ''
        ? rawMessage.trim()
        : '服务重启导致该调用中断，未确认是否完成；请核对工作区当前记录。'
    result.push({
      key: dedupKey,
      taskId: taskKey,
      toolCallId: identity.toolCallId,
      toolName: identity.toolName || 'tool',
      message,
    })
  }
  return result
})

const interruptedTaskIds = computed(() => {
  const ids = new Set<string>()
  if (props.interruptedTask?.status === 'interrupted') {
    ids.add(props.interruptedTask.taskId)
  }
  for (const item of interruptedApprovals.value) {
    if (item.taskId) ids.add(item.taskId)
  }
  for (const item of interruptedToolCalls.value) {
    if (item.taskId) ids.add(item.taskId)
  }
  return ids
})

const cancelledInboxItems = computed(() => {
  const seen = new Set<number>()
  const result: InboxItemView[] = []
  for (const item of props.inboxItems) {
    if (
      item.status !== 'cancelled' ||
      item.consumed_at !== null ||
      !interruptedTaskIds.value.has(item.task_id) ||
      seen.has(item.id)
    ) {
      continue
    }
    seen.add(item.id)
    result.push(item)
  }
  return result
})

const hasInterruptedTask = computed(
  () => props.interruptedTask?.status === 'interrupted',
)

const hasNotice = computed(
  () =>
    hasInterruptedTask.value ||
    interruptedApprovals.value.length > 0 ||
    interruptedToolCalls.value.length > 0 ||
    cancelledInboxItems.value.length > 0,
)
</script>

<template>
  <section
    v-if="hasNotice"
    class="v2-notice-banner is-warning v2-recovery-notice"
    role="alert"
    aria-label="服务中断与核对提示"
    data-recovery-notice="true"
  >
    <AlertTriangle :size="16" aria-hidden="true" />
    <div class="v2-notice-banner-copy v2-recovery-body">
      <strong>检测到中断记录，请核对工作区</strong>
      <p class="v2-recovery-summary">
        服务重启后不会自动调用模型或重放写入操作，请先核对工作区中的候选房源、看房日程与长期条件，再继续对话。
      </p>

      <p
        v-if="hasInterruptedTask && interruptedTask"
        class="v2-recovery-task-msg"
        data-recovery-task-id="true"
      >
        {{
          interruptedTask.message ||
          '本轮任务已中断，请核对工作区最新状态后再继续。'
        }}
      </p>

      <ul
        v-if="interruptedApprovals.length > 0"
        class="v2-recovery-list"
        aria-label="中断的审批项"
      >
        <li
          v-for="item in interruptedApprovals"
          :key="item.id"
          class="v2-recovery-item"
          :data-recovery-approval="item.id"
        >
          <div class="v2-recovery-item-head">
            <strong>{{ item.title }}</strong>
            <span class="badge badge-warning">执行中断</span>
          </div>
          <p class="v2-recovery-item-note">{{ item.message }}</p>
        </li>
      </ul>

      <ul
        v-if="interruptedToolCalls.length > 0"
        class="v2-recovery-list"
        aria-label="中断的工具调用"
      >
        <li
          v-for="item in interruptedToolCalls"
          :key="item.key"
          class="v2-recovery-item"
          :data-recovery-tool-call="item.toolCallId || item.key"
        >
          <div class="v2-recovery-item-head">
            <strong>{{ item.toolName }}</strong>
            <span v-if="item.toolCallId" class="v2-recovery-id">
              {{ item.toolCallId }}
            </span>
            <span class="badge badge-warning">调用中断</span>
          </div>
          <p class="v2-recovery-item-note">{{ item.message }}</p>
        </li>
      </ul>

      <div
        v-if="cancelledInboxItems.length > 0"
        class="v2-recovery-inbox"
        aria-label="已取消的未消费引导"
      >
        <template v-if="showInboxText">
          <p class="v2-recovery-inbox-title">
            以下未消费中途引导因服务中断已取消（未执行），原文保留供参考：
          </p>
          <ul class="v2-recovery-list">
            <li
              v-for="entry in cancelledInboxItems"
              :key="entry.id"
              class="v2-recovery-item is-inbox"
              :data-recovery-inbox="entry.id"
            >
              <div class="v2-recovery-item-head">
                <span class="badge">已取消 · 未执行</span>
              </div>
              <p class="v2-recovery-inbox-text">{{ entry.text }}</p>
            </li>
          </ul>
        </template>
        <p
          v-else
          class="v2-recovery-inbox-title"
          data-recovery-inbox-summary="true"
        >
          <span class="badge">已取消 · 未执行</span>
          有 {{ cancelledInboxItems.length }}
          条未消费中途引导因服务中断已取消（未执行），原文见下方「中途引导处理状态」。
        </p>
      </div>

      <div v-if="showWorkspaceLinks" class="v2-recovery-actions">
        <button
          type="button"
          class="secondary v2-banner-action"
          @click="emit('verifyWorkspace', 'candidates')"
        >
          查看候选房源
        </button>
        <button
          type="button"
          class="secondary v2-banner-action"
          @click="emit('verifyWorkspace', 'viewings')"
        >
          查看看房日程
        </button>
        <button
          type="button"
          class="secondary v2-banner-action"
          @click="emit('verifyWorkspace', 'workspace')"
        >
          核对长期条件
        </button>
      </div>
    </div>
  </section>
</template>

<style scoped>
.v2-recovery-notice {
  min-width: 0;
  overflow-wrap: anywhere;
}
.v2-recovery-body {
  display: grid;
  gap: 0.45rem;
}
.v2-recovery-summary,
.v2-recovery-task-msg,
.v2-recovery-item-note,
.v2-recovery-inbox-title {
  margin: 0;
  font-size: 0.8rem;
  line-height: 1.45;
}
.v2-recovery-list {
  display: grid;
  gap: 0.38rem;
  margin: 0;
  padding: 0;
  list-style: none;
}
.v2-recovery-item {
  display: grid;
  gap: 0.2rem;
  padding: 0.46rem 0.62rem;
  border: 1px solid var(--warning-border);
  border-radius: 10px;
  background: var(--surface);
  color: var(--ink);
}
.v2-recovery-item.is-inbox {
  border-color: var(--border);
}
.v2-recovery-item-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem 0.5rem;
}
.v2-recovery-id {
  font-size: 0.72rem;
  color: var(--secondary);
}
.v2-recovery-item-note {
  color: var(--secondary);
}
.v2-recovery-inbox {
  display: grid;
  gap: 0.32rem;
}
.v2-recovery-inbox-text {
  margin: 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 0.82rem;
  color: var(--ink);
}
.v2-recovery-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.15rem;
}
@media (max-width: 520px) {
  .v2-recovery-actions button {
    min-height: 44px;
    flex: 1 1 auto;
  }
}
</style>
