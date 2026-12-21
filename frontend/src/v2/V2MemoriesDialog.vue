<script setup lang="ts">
import { useId } from 'vue'
import WorkspaceMemoriesSection from '../WorkspaceMemoriesSection.vue'
import { useModalDialog } from '../useModalDialog'

defineProps<{ workspaceId: string }>()
const emit = defineEmits<{ close: [] }>()
const titleId = useId()
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() =>
  emit('close'),
)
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
      <h2 :id="titleId">工作区记忆</h2>
      <button type="button" class="secondary" @click="close">关闭</button>
    </header>
    <WorkspaceMemoriesSection :workspace-id="workspaceId" />
  </dialog>
</template>
