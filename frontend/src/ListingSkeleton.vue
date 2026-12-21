<script setup lang="ts">
defineProps<{ message: string }>()
</script>

<template>
  <div role="status">
    <p class="visually-hidden">{{ message }}</p>
    <div class="listing-grid" aria-hidden="true">
      <div v-for="index in 3" :key="index" class="listing-skeleton">
        <div class="skeleton-block skeleton-image"></div>
        <div class="skeleton-block skeleton-price"></div>
        <div class="skeleton-block skeleton-title"></div>
        <div class="skeleton-block skeleton-meta"></div>
      </div>
    </div>
  </div>
</template>
