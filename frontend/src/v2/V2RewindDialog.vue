<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, useId } from 'vue'
import { ApiError } from '../http'
import { useModalDialog } from '../useModalDialog'
import {
  confirmRewind,
  createRewindAttempt,
  describeRewindEffect,
  previewRewind,
  type RewindScope,
} from './rewind'
import type { RewindCommand, RewindPreview, RewindTarget } from './types'

const props = defineProps<{
  scope: RewindScope
  messageId: number
  generation: number
  hasDraft: boolean
}>()
const emit = defineEmits<{
  close: []
  rewound: [text: string]
  navigate: [target: RewindTarget]
}>()
const titleId = useId()
const loading = ref(false)
const confirming = ref(false)
const error = ref('')
const preview = ref<RewindPreview | null>(null)
const editedText = ref('')
const needsRefresh = ref(false)
let attempt: RewindCommand | null = null
let alive = true
let initialized = false
let controller: AbortController | null = null
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('close'),
  () => !confirming.value,
)
const targetLabels: Record<RewindTarget, string> = {
  candidates: '查看候选',
  viewings: '查看日程',
  workspace: '查看工作区',
  memories: '查看记忆',
}

async function refresh() {
  controller?.abort()
  controller = new AbortController()
  loading.value = true
  error.value = ''
  preview.value = null
  attempt = null
  needsRefresh.value = false
  try {
    const result = await previewRewind(
      props.scope,
      props.messageId,
      props.generation,
      controller.signal,
    )
    if (alive) {
      if (!initialized) {
        editedText.value = result.text
        initialized = true
      }
      preview.value = result
    }
  } catch (cause) {
    if (alive) {
      error.value =
        cause instanceof ApiError ? cause.message : '无法加载回退预览。'
      needsRefresh.value = true
    }
  } finally {
    if (alive) loading.value = false
  }
}

async function confirm() {
  if (!preview.value || confirming.value || needsRefresh.value) return
  attempt ??= createRewindAttempt(preview.value)
  confirming.value = true
  error.value = ''
  try {
    await confirmRewind(props.scope, attempt)
    if (alive) emit('rewound', editedText.value)
  } catch (cause) {
    if (alive) {
      error.value =
        cause instanceof ApiError
          ? cause.message
          : '未收到回退结果。可重试以核对同一次操作。'
      if (
        cause instanceof ApiError &&
        cause.status !== undefined &&
        cause.status >= 400 &&
        cause.status < 500
      ) {
        needsRefresh.value = true
      }
    }
  } finally {
    if (alive) confirming.value = false
  }
}

function navigate(target: RewindTarget) {
  emit('navigate', target)
  close()
}

onMounted(() => void refresh())
onBeforeUnmount(() => {
  alive = false
  controller?.abort()
})
</script>

<template>
  <dialog
    ref="dialog"
    class="modal v2-rewind-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 :id="titleId">预览会话回退</h2>
        <p class="muted">回到这条消息发出之前，已生效的工作区变更会保留。</p>
      </div>
    </header>
    <p v-if="loading" role="status">正在核对会话与工作区…</p>
    <template v-if="preview">
      <h3>重新编辑的消息</h3>
      <label class="v2-rewind-edit">
        编辑后放入输入框，确认回退不会发送消息。
        <textarea v-model="editedText" rows="4" :disabled="confirming" />
      </label>
      <p v-if="preview.has_attachments" class="muted">图片需要重新选择。</p>
      <h3>保留的工作区变更</h3>
      <p v-if="!preview.effects.length" class="muted">
        此范围没有已生效的变更。
      </p>
      <ul v-else class="v2-rewind-effects">
        <li v-for="(effect, index) in preview.effects" :key="index">
          <div>
            <strong>{{ effect.title }}</strong>
            <small v-for="line in describeRewindEffect(effect)" :key="line">
              {{ line }}
            </small>
          </div>
          <button
            type="button"
            class="secondary"
            @click="navigate(effect.target)"
          >
            {{ targetLabels[effect.target] }}
          </button>
        </li>
      </ul>
      <p class="muted">审批记录独立保留。回退不会撤销工作区操作。</p>
      <p v-if="hasDraft" class="muted">确认后将用原消息替换当前输入框内容。</p>
    </template>
    <p v-if="error" class="agent-error-banner" role="alert">{{ error }}</p>
    <footer class="v2-rewind-actions">
      <button
        type="button"
        class="secondary"
        :disabled="confirming"
        @click="close"
      >
        取消
      </button>
      <button
        v-if="needsRefresh"
        type="button"
        class="secondary"
        :disabled="loading || confirming"
        @click="refresh"
      >
        重新预览
      </button>
      <button
        type="button"
        :disabled="!preview || loading || confirming || needsRefresh"
        @click="confirm"
      >
        {{ confirming ? '正在回退…' : '确认回退并编辑' }}
      </button>
    </footer>
  </dialog>
</template>
