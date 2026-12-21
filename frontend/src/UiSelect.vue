<script setup lang="ts">
import { Check, ChevronDown } from 'lucide-vue-next'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'

export interface UiSelectOption {
  value: string
  label: string
  disabled?: boolean
}

const props = withDefaults(
  defineProps<{
    modelValue: string
    options: readonly UiSelectOption[]
    placeholder?: string
    ariaLabel?: string
    variant?: 'pill' | 'field'
    align?: 'left' | 'right'
    disabled?: boolean
  }>(),
  {
    placeholder: '请选择',
    ariaLabel: undefined,
    variant: 'field',
    align: 'left',
    disabled: false,
  },
)

const emit = defineEmits<{
  'update:modelValue': [value: string]
}>()

const rootEl = ref<HTMLElement | null>(null)
const triggerEl = ref<HTMLButtonElement | null>(null)
const open = ref(false)
const activeIndex = ref(-1)

const selectedOption = computed(
  () => props.options.find((opt) => opt.value === props.modelValue) ?? null,
)

const displayLabel = computed(
  () => selectedOption.value?.label ?? props.placeholder,
)

function findFirstEnabledIndex(startFrom = 0, step: 1 | -1 = 1): number {
  const total = props.options.length
  if (total === 0) return -1
  let idx = startFrom
  for (let i = 0; i < total; i += 1) {
    if (idx < 0) idx = total - 1
    if (idx >= total) idx = 0
    if (!props.options[idx]?.disabled) return idx
    idx += step
  }
  return -1
}

function openMenu() {
  if (props.disabled || props.options.length === 0) return
  open.value = true
  const currentIdx = props.options.findIndex(
    (opt) => opt.value === props.modelValue && !opt.disabled,
  )
  activeIndex.value = currentIdx >= 0 ? currentIdx : findFirstEnabledIndex(0, 1)
}

function closeMenu(restoreFocus = false) {
  open.value = false
  activeIndex.value = -1
  if (restoreFocus) {
    triggerEl.value?.focus()
  }
}

function toggleMenu() {
  if (open.value) closeMenu()
  else openMenu()
}

function selectOption(opt: UiSelectOption) {
  if (opt.disabled) return
  emit('update:modelValue', opt.value)
  closeMenu(true)
}

function handleKeydown(event: KeyboardEvent) {
  if (props.disabled) return

  if (!open.value) {
    if (
      event.key === 'ArrowDown' ||
      event.key === 'ArrowUp' ||
      event.key === 'Enter' ||
      event.key === ' '
    ) {
      event.preventDefault()
      openMenu()
    }
    return
  }

  if (event.key === 'Escape') {
    event.preventDefault()
    closeMenu(true)
    return
  }

  if (event.key === 'Tab') {
    closeMenu()
    return
  }

  if (event.key === 'ArrowDown') {
    event.preventDefault()
    const nextStart = activeIndex.value + 1
    activeIndex.value = findFirstEnabledIndex(nextStart, 1)
    return
  }

  if (event.key === 'ArrowUp') {
    event.preventDefault()
    const prevStart =
      activeIndex.value <= 0 ? props.options.length - 1 : activeIndex.value - 1
    activeIndex.value = findFirstEnabledIndex(prevStart, -1)
    return
  }

  if (event.key === 'Home') {
    event.preventDefault()
    activeIndex.value = findFirstEnabledIndex(0, 1)
    return
  }

  if (event.key === 'End') {
    event.preventDefault()
    activeIndex.value = findFirstEnabledIndex(props.options.length - 1, -1)
    return
  }

  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault()
    const candidate = props.options[activeIndex.value]
    if (candidate && !candidate.disabled) {
      selectOption(candidate)
    }
  }
}

function handleDocumentPointerDown(event: PointerEvent) {
  if (!open.value) return
  const target = event.target as Node | null
  if (target && rootEl.value && !rootEl.value.contains(target)) {
    closeMenu()
  }
}

watch(
  () => props.disabled,
  (isDisabled) => {
    if (isDisabled && open.value) closeMenu()
  },
)

onMounted(() => {
  document.addEventListener('pointerdown', handleDocumentPointerDown)
})

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', handleDocumentPointerDown)
})
</script>

<template>
  <div
    ref="rootEl"
    class="ui-select"
    :class="[
      `ui-select--${variant}`,
      `ui-select--align-${align}`,
      { 'is-open': open, 'is-disabled': disabled },
    ]"
    @keydown="handleKeydown"
  >
    <button
      ref="triggerEl"
      type="button"
      class="ui-select-trigger"
      :class="{ 'is-placeholder': !selectedOption }"
      :disabled="disabled"
      :aria-label="ariaLabel"
      :title="selectedOption ? displayLabel : undefined"
      aria-haspopup="listbox"
      :aria-expanded="open"
      @click="toggleMenu"
    >
      <span class="ui-select-trigger-main">
        <span v-if="$slots.leading" class="ui-select-leading">
          <slot name="leading" />
        </span>
        <span class="ui-select-label">{{ displayLabel }}</span>
      </span>
      <ChevronDown
        :size="15"
        class="ui-select-chevron"
        :class="{ 'is-rotated': open }"
        aria-hidden="true"
      />
    </button>

    <ul
      v-if="open"
      class="ui-select-menu"
      role="listbox"
      :aria-label="ariaLabel || placeholder"
    >
      <li
        v-for="(option, index) in options"
        :key="option.value"
        role="presentation"
      >
        <button
          type="button"
          role="option"
          class="ui-select-option"
          :class="{
            'is-selected': option.value === modelValue,
            'is-active': index === activeIndex,
            'is-disabled': option.disabled,
          }"
          :aria-selected="option.value === modelValue"
          :disabled="option.disabled"
          :title="option.label"
          @mouseenter="!option.disabled && (activeIndex = index)"
          @click="selectOption(option)"
        >
          <span class="ui-select-option-label">{{ option.label }}</span>
          <Check
            v-if="option.value === modelValue"
            :size="15"
            class="ui-select-check"
            aria-hidden="true"
          />
        </button>
      </li>
      <li v-if="options.length === 0" class="ui-select-empty" role="note">
        暂无可选项
      </li>
    </ul>
  </div>
</template>
