<script setup lang="ts">
import { Home } from 'lucide-vue-next'
import { ref } from 'vue'

defineProps<{ src?: string | null; title: string }>()
const failedSource = ref<string | null>(null)
</script>

<template>
  <img
    v-if="src && src !== failedSource"
    :key="src"
    :src="src"
    :alt="`${title}的房源图片`"
    loading="lazy"
    decoding="async"
    referrerpolicy="no-referrer"
    @error="failedSource = src"
  />
  <div v-else class="photo-placeholder">
    <Home :size="34" :stroke-width="1.5" aria-hidden="true" />
    <span>暂无房源照片</span>
  </div>
</template>
