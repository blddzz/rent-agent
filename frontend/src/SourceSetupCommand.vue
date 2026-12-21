<script setup lang="ts">
import { ref, useTemplateRef, watch } from 'vue'

const props = defineProps<{ command: string; label?: string }>()
const commandText = useTemplateRef<HTMLElement>('commandText')
const feedback = ref('')
watch(
  () => props.command,
  () => (feedback.value = ''),
)

async function copyCommand() {
  try {
    await navigator.clipboard.writeText(props.command)
    feedback.value = '已复制命令。'
  } catch {
    const selection = window.getSelection()
    if (!selection || !commandText.value) return
    const range = document.createRange()
    range.selectNodeContents(commandText.value)
    selection.removeAllRanges()
    selection.addRange(range)
    feedback.value = '命令已选中，请复制。'
  }
}
</script>

<template>
  <div class="source-setup">
    <code ref="commandText">{{ command }}</code>
    <div class="source-setup-actions">
      <button
        type="button"
        class="secondary"
        :aria-label="label ? `复制${label}设置命令` : undefined"
        @click="copyCommand"
      >
        复制命令
      </button>
      <span role="status">{{ feedback }}</span>
    </div>
  </div>
</template>
