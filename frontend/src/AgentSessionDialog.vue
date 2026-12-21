<script setup lang="ts">
import { Check, Copy, KeyRound, Plus, RotateCcw, X } from 'lucide-vue-next'
import { computed, onBeforeUnmount, ref, useId, useTemplateRef } from 'vue'
import type { Credentials } from './agent'
import { useModalDialog } from './useModalDialog'

const props = defineProps<{
  credentials: Credentials | null
  busy: boolean
  restoreError: string
}>()

const emit = defineEmits<{
  closed: []
  restore: [rawCredentials: string]
  newSession: []
}>()

const titleId = useId()
const reconnect = ref('')
const copied = ref(false)
const copyNote = ref('')
const codeEl = useTemplateRef<HTMLElement>('credentials-code')
let copyTimer: ReturnType<typeof setTimeout> | null = null

const serialized = computed(() =>
  props.credentials ? JSON.stringify(props.credentials) : '',
)

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('closed'),
  () => !props.busy,
)

onBeforeUnmount(() => {
  if (copyTimer) clearTimeout(copyTimer)
})

async function copyCredentials() {
  if (!serialized.value) return
  try {
    await navigator.clipboard.writeText(serialized.value)
    copied.value = true
    copyNote.value = '已复制到剪贴板'
  } catch {
    const selection = window.getSelection()
    if (selection && codeEl.value) {
      const range = document.createRange()
      range.selectNodeContents(codeEl.value)
      selection.removeAllRanges()
      selection.addRange(range)
    }
    copied.value = false
    copyNote.value = '已选中凭据文本，请手动复制'
  }
  if (copyTimer) clearTimeout(copyTimer)
  copyTimer = setTimeout(() => {
    copied.value = false
    copyNote.value = ''
  }, 2400)
}

function submitRestore() {
  const value = reconnect.value.trim()
  if (!value || props.busy) return
  emit('restore', value)
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal session-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 :id="titleId" class="icon-heading">
          <KeyRound :size="20" aria-hidden="true" /> 会话同步与恢复
        </h2>
        <p class="muted">
          凭据用于跨设备或刷新后回到同一服务端会话，请妥善保存。
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭会话同步窗口"
        :disabled="busy"
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <div class="session-dialog-body">
      <section v-if="credentials" class="session-card">
        <div class="session-card-head">
          <div>
            <h3>当前会话凭据</h3>
            <p class="field-note">复制后可在手机或其他浏览器中续聊</p>
          </div>
          <button
            type="button"
            class="secondary session-copy-btn"
            @click="copyCredentials"
          >
            <Check v-if="copied" :size="16" aria-hidden="true" />
            <Copy v-else :size="16" aria-hidden="true" />
            {{ copied ? '已复制' : '一键复制' }}
          </button>
        </div>
        <div class="session-code-box">
          <code ref="credentials-code">{{ serialized }}</code>
        </div>
        <p v-if="copyNote" class="session-copy-note" role="status">
          {{ copyNote }}
        </p>
      </section>

      <section class="session-card">
        <h3>从凭据恢复会话</h3>
        <p class="field-note">
          粘贴之前保存的 JSON 凭据，立即拉取该会话的找房条件、候选与历史记录。
        </p>
        <form class="session-restore-form" @submit.prevent="submitRestore">
          <textarea
            v-model="reconnect"
            rows="3"
            required
            maxlength="160"
            autocomplete="off"
            aria-label="粘贴会话凭据"
            placeholder='{"id":"...","token":"..."}'
            :disabled="busy"
          />
          <p v-if="restoreError" class="session-error" role="alert">
            {{ restoreError }}
          </p>
          <div class="session-form-actions">
            <button type="submit" :disabled="busy || !reconnect.trim()">
              <RotateCcw :size="16" aria-hidden="true" />
              {{ busy ? '正在恢复…' : '恢复此会话' }}
            </button>
          </div>
        </form>
      </section>
    </div>

    <footer class="dialog-actions session-dialog-footer">
      <button
        type="button"
        class="secondary"
        :disabled="busy"
        @click="emit('newSession')"
      >
        <Plus :size="16" aria-hidden="true" /> 新建空白会话
      </button>
      <button type="button" class="secondary" :disabled="busy" @click="close">
        关闭
      </button>
    </footer>
  </dialog>
</template>
