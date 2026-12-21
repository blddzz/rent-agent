<script setup lang="ts">
import { X } from 'lucide-vue-next'
import { useId } from 'vue'
import RentalMapView from './RentalMapView.vue'
import type { MapResolveResult } from './listings'
import { useModalDialog } from './useModalDialog'

defineProps<{
  mapData: MapResolveResult | null
  loading: boolean
  selectedId: string | null
}>()

const emit = defineEmits<{
  closed: []
  select: [id: string]
}>()

const titleId = useId()
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() => {
  emit('closed')
})
</script>

<template>
  <dialog
    ref="dialog"
    class="modal rental-map-modal"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 :id="titleId">房源与公司位置地图</h2>
        <p class="muted">
          点击任意价格标签查看与公司的直线距离及公交预计通勤。
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭地图弹窗"
        autofocus
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <RentalMapView
      :map-data="mapData"
      :loading="loading"
      :selected-id="selectedId"
      :compact="false"
      :expandable="true"
      :expanded="true"
      @select="(id) => emit('select', id)"
      @toggle-expand="close"
    />
  </dialog>
</template>
