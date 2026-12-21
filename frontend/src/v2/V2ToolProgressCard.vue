<script setup lang="ts">
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  MinusCircle,
  ShieldAlert,
} from 'lucide-vue-next'
import { computed } from 'vue'
import {
  formatCacheStatusLabel,
  formatScopeLabel,
  formatSourceStateLabel,
  formatToolProgressStatusLabel,
} from './toolDisplay'
import type { ToolProgressEntry } from './types'

const props = defineProps<{
  entry: ToolProgressEntry
}>()

const isActive = computed(
  () => props.entry.status === 'started' || props.entry.status === 'progress',
)

const statusBadgeClass = computed(() => {
  switch (props.entry.status) {
    case 'completed':
      return 'badge-success'
    case 'failed':
      return 'badge-error'
    case 'blocked':
      return 'badge-warning'
    case 'skipped':
      return ''
    default:
      return 'v2-badge-brand'
  }
})

const scopeLabel = computed(() =>
  props.entry.scope ? formatScopeLabel(props.entry.scope) : '',
)

const statusLabel = computed(() =>
  formatToolProgressStatusLabel(props.entry.status),
)

const providerText = computed(() => props.entry.providers.join('、'))

function sourceBadgeClass(status: string): string {
  if (status === 'ok') return 'badge-success'
  if (status === 'auth_required' || status === 'verification_required') {
    return 'badge-warning'
  }
  return 'badge-error'
}
</script>

<template>
  <div
    class="v2-progress-card"
    :class="`is-${entry.status}`"
    :data-tool-progress-key="entry.key"
    :data-task-id="entry.taskId"
    :data-batch-message-id="entry.batchMessageId"
    :data-call-index="entry.callIndex"
    :data-completion-order="entry.completionOrder ?? undefined"
    :data-tool-call-id="entry.toolCallId"
  >
    <div class="v2-progress-head">
      <div class="v2-progress-title">
        <Loader2
          v-if="isActive"
          :size="14"
          class="spin-icon v2-icon-brand"
          aria-hidden="true"
        />
        <CheckCircle2
          v-else-if="entry.status === 'completed'"
          :size="14"
          class="v2-icon-success"
          aria-hidden="true"
        />
        <ShieldAlert
          v-else-if="entry.status === 'blocked'"
          :size="14"
          class="v2-icon-warning"
          aria-hidden="true"
        />
        <MinusCircle
          v-else-if="entry.status === 'skipped'"
          :size="14"
          class="v2-icon-muted"
          aria-hidden="true"
        />
        <AlertTriangle
          v-else
          :size="14"
          class="v2-icon-error"
          aria-hidden="true"
        />
        <strong class="v2-progress-name">
          {{ scopeLabel || entry.toolName }}
        </strong>
        <span v-if="scopeLabel" class="v2-tool-subtle-name">
          {{ entry.toolName }}
        </span>
      </div>

      <span class="badge" :class="statusBadgeClass">{{ statusLabel }}</span>
    </div>

    <div class="v2-tool-meta-row">
      <span class="v2-meta-chip" :title="`call_index: ${entry.callIndex}`">
        调用 #{{ entry.callIndex + 1 }}
      </span>
      <span
        v-if="entry.completionOrder !== null"
        class="v2-meta-chip is-accent"
      >
        完成 #{{ entry.completionOrder }}
      </span>
      <span v-if="entry.durationMs !== null" class="v2-meta-chip">
        {{ entry.durationMs }} ms
      </span>
      <span v-if="entry.toolCallId" class="v2-id-chip">
        {{ entry.toolCallId }}
      </span>
      <span v-if="entry.city" class="v2-meta-chip">{{ entry.city }}</span>
      <span v-if="entry.keyword" class="v2-meta-chip">
        关键词：{{ entry.keyword }}
      </span>
      <span v-if="entry.candidateCount !== null" class="v2-meta-chip">
        扫描 {{ entry.candidateCount }} 套
      </span>
    </div>

    <p v-if="entry.summary" class="v2-progress-summary">{{ entry.summary }}</p>

    <div
      v-if="entry.sourceStatuses.length > 0"
      class="v2-source-status-list"
      aria-label="来源查询进度"
    >
      <div
        v-for="src in entry.sourceStatuses"
        :key="src.provider"
        class="v2-source-chip"
        :class="`is-${src.status}`"
      >
        <span class="v2-source-chip-label">{{ src.label }}</span>
        <span class="badge" :class="sourceBadgeClass(src.status)">
          {{ formatSourceStateLabel(src.status) }}
        </span>
        <span v-if="src.status === 'ok'" class="v2-source-chip-meta">
          {{ src.count }} 套
        </span>
        <span
          v-if="formatCacheStatusLabel(src.cache_status)"
          class="v2-source-chip-meta"
        >
          {{ formatCacheStatusLabel(src.cache_status) }}
        </span>
        <span v-if="src.stale" class="badge badge-warning">缓存待刷新</span>
        <span v-if="src.revalidating" class="v2-source-chip-meta">刷新中</span>
        <span v-if="src.message" class="v2-source-chip-msg">
          {{ src.message }}
        </span>
      </div>
    </div>
    <p v-else-if="providerText" class="v2-progress-providers">
      目标来源：{{ providerText }}
    </p>
  </div>
</template>
