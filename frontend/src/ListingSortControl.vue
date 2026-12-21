<script setup lang="ts">
import { ArrowDownUp } from 'lucide-vue-next'
import type { ListingSort } from './listingDisplay'
import UiSelect, { type UiSelectOption } from './UiSelect.vue'

const sort = defineModel<ListingSort>({ required: true })

const sortOptions: readonly UiSelectOption[] = [
  { value: 'default', label: '综合排序' },
  { value: 'rent', label: '月租从低到高' },
  { value: 'area', label: '面积从大到小' },
]

function updateSort(value: string) {
  if (value === 'default' || value === 'rent' || value === 'area') {
    sort.value = value
  }
}
</script>

<template>
  <UiSelect
    :model-value="sort"
    :options="sortOptions"
    aria-label="房源排序"
    variant="pill"
    align="right"
    @update:model-value="updateSort"
  >
    <template #leading>
      <ArrowDownUp :size="15" aria-hidden="true" />
    </template>
  </UiSelect>
</template>
