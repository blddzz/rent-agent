<script setup lang="ts">
import { AlertCircle, Check, CornerDownLeft, Loader2 } from 'lucide-vue-next'
import type { AgentTaskStatus, TaskInput } from './agent'
import { getTaskInputDisplay } from './session/tasks'

const props = defineProps<{
  inputs: readonly TaskInput[]
  taskStatus: AgentTaskStatus | null
  canRestoreToComposer: boolean
  rewindDisabled: boolean
}>()

const emit = defineEmits<{
  restoreDraft: [text: string]
  rewind: [id: string]
}>()

function displayFor(item: TaskInput) {
  return getTaskInputDisplay(item, props.taskStatus)
}
</script>

<template>
  <ul
    v-if="inputs.length"
    class="agent-task-input-list"
    role="list"
    aria-label="任务中途输入记录"
  >
    <li
      v-for="item in inputs"
      :key="item.task_id + item.id"
      class="agent-task-input-row"
      :data-task-input-id="item.id"
      :data-task-input-kind="item.kind"
      :data-task-input-status="item.status"
      :data-task-input-sequence="item.sequence"
    >
      <div
        class="agent-task-input-card"
        :class="[`is-${displayFor(item).statusTone}`, `is-kind-${item.kind}`]"
      >
        <div class="agent-task-input-head">
          <span class="agent-task-input-meta">
            <span class="agent-task-input-seq num">#{{ item.sequence }}</span>
            <span class="agent-task-input-kind">
              {{ displayFor(item).kindLabel }}
            </span>
          </span>
          <span
            class="agent-task-input-status"
            :class="`is-${displayFor(item).statusTone}`"
          >
            <Loader2
              v-if="displayFor(item).statusTone === 'pending'"
              :size="11"
              class="spin-icon"
              aria-hidden="true"
            />
            <Check
              v-else-if="displayFor(item).statusTone === 'processed'"
              :size="11"
              aria-hidden="true"
            />
            <AlertCircle v-else :size="11" aria-hidden="true" />
            {{ displayFor(item).statusLabel }}
          </span>
        </div>

        <p class="agent-task-input-text">{{ item.text }}</p>

        <div class="agent-task-input-foot">
          <span class="agent-task-input-detail">
            {{ displayFor(item).detail }}
          </span>
          <button
            v-if="!item.sending && item.text.trim()"
            type="button"
            class="agent-task-input-restore-btn"
            :disabled="rewindDisabled"
            @click="emit('rewind', item.id)"
          >
            回退并重新编辑
          </button>
          <button
            v-if="displayFor(item).canRestoreToComposer && canRestoreToComposer"
            type="button"
            class="agent-task-input-restore-btn"
            @click="emit('restoreDraft', item.text)"
          >
            <CornerDownLeft :size="12" aria-hidden="true" />
            填回输入框
          </button>
        </div>
      </div>
    </li>
  </ul>
</template>

<style scoped>
.agent-task-input-list {
  display: grid;
  gap: 0.5rem;
  list-style: none;
  padding: 0;
  margin: 0.5rem 0;
}
.agent-task-input-card {
  width: fit-content;
  max-width: min(95%, 34rem);
  margin-left: auto;
  padding: 0.6rem 0.9rem;
  border: 1px solid var(--brand-border);
  background: var(--brand-soft);
  border-radius: 16px 16px 5px 16px;
  overflow-wrap: anywhere;
}
.agent-task-input-head,
.agent-task-input-meta,
.agent-task-input-status,
.agent-task-input-foot,
.agent-task-input-restore-btn {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  flex-wrap: wrap;
}
.agent-task-input-head,
.agent-task-input-foot {
  justify-content: space-between;
  gap: 0.5rem;
  color: var(--secondary);
  font-size: 0.76rem;
}
.agent-task-input-kind,
.agent-task-input-status,
.agent-task-input-restore-btn {
  font-weight: 600;
  color: var(--brand-text);
}
.agent-task-input-text {
  white-space: pre-wrap;
  margin: 0.35rem 0;
  line-height: 1.5;
}
.agent-task-input-restore-btn {
  border: none;
  background: transparent;
  padding: 0.25rem;
  cursor: pointer;
}
.agent-task-input-card.is-unapplied {
  background: var(--control);
  border-color: var(--lgEdge);
}
</style>
