<script setup lang="ts">
import { Calendar, ChevronLeft, ChevronRight, Clock } from 'lucide-vue-next'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'

const props = withDefaults(
  defineProps<{
    modelValue: string
    placeholder?: string
    ariaLabel?: string
    disabled?: boolean
  }>(),
  {
    placeholder: '选择日期与时间',
    ariaLabel: undefined,
    disabled: false,
  },
)

const emit = defineEmits<{
  'update:modelValue': [value: string]
}>()

const rootEl = ref<HTMLElement | null>(null)
const triggerEl = ref<HTMLButtonElement | null>(null)
const open = ref(false)
const openUp = ref(false)

const weekdays = ['日', '一', '二', '三', '四', '五', '六'] as const
const timeSlots: string[] = []
for (let h = 8; h <= 21; h += 1) {
  const hh = String(h).padStart(2, '0')
  timeSlots.push(`${hh}:00`, `${hh}:30`)
}

function pad2(n: number) {
  return String(n).padStart(2, '0')
}

function todayBeijing(): { year: number; month: number; day: number } {
  const fmt = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  })
  const [y, m, d] = fmt.format(new Date()).split('-').map(Number)
  return { year: y || 2026, month: (m || 1) - 1, day: d || 1 }
}

const todayInfo = todayBeijing()
const todayStr = `${todayInfo.year}-${pad2(todayInfo.month + 1)}-${pad2(todayInfo.day)}`

const parsed = computed(() => {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$/.exec(
    props.modelValue.trim(),
  )
  if (!match) return null
  return {
    date: `${match[1]}-${match[2]}-${match[3]}`,
    time: `${match[4]}:${match[5]}`,
    year: Number(match[1]),
    month: Number(match[2]) - 1,
    day: Number(match[3]),
  }
})

const viewYear = ref(parsed.value?.year ?? todayInfo.year)
const viewMonth = ref(parsed.value?.month ?? todayInfo.month)

const displayText = computed(() => {
  if (!parsed.value) return props.placeholder
  return `${parsed.value.date}  ${parsed.value.time}`
})

interface CalendarCell {
  dateStr: string
  day: number
  inMonth: boolean
  isToday: boolean
  isSelected: boolean
}

const calendarCells = computed<CalendarCell[]>(() => {
  const y = viewYear.value
  const m = viewMonth.value
  const firstDow = new Date(y, m, 1).getDay()
  const daysInMonth = new Date(y, m + 1, 0).getDate()
  const prevMonthDays = new Date(y, m, 0).getDate()
  const cells: CalendarCell[] = []

  for (let i = firstDow - 1; i >= 0; i -= 1) {
    const d = prevMonthDays - i
    const prevDate = new Date(y, m - 1, d)
    const str = `${prevDate.getFullYear()}-${pad2(prevDate.getMonth() + 1)}-${pad2(d)}`
    cells.push({
      dateStr: str,
      day: d,
      inMonth: false,
      isToday: str === todayStr,
      isSelected: parsed.value?.date === str,
    })
  }

  for (let d = 1; d <= daysInMonth; d += 1) {
    const str = `${y}-${pad2(m + 1)}-${pad2(d)}`
    cells.push({
      dateStr: str,
      day: d,
      inMonth: true,
      isToday: str === todayStr,
      isSelected: parsed.value?.date === str,
    })
  }

  const remaining = 42 - cells.length
  for (let d = 1; d <= remaining; d += 1) {
    const nextDate = new Date(y, m + 1, d)
    const str = `${nextDate.getFullYear()}-${pad2(nextDate.getMonth() + 1)}-${pad2(d)}`
    cells.push({
      dateStr: str,
      day: d,
      inMonth: false,
      isToday: str === todayStr,
      isSelected: parsed.value?.date === str,
    })
  }

  return cells
})

function syncViewToValue() {
  if (parsed.value) {
    viewYear.value = parsed.value.year
    viewMonth.value = parsed.value.month
  } else {
    viewYear.value = todayInfo.year
    viewMonth.value = todayInfo.month
  }
}

function toggleOpen() {
  if (props.disabled) return
  if (open.value) {
    open.value = false
  } else {
    syncViewToValue()
    const rect = triggerEl.value?.getBoundingClientRect()
    openUp.value = Boolean(
      rect && window.innerHeight - rect.bottom < 340 && rect.top > 340,
    )
    open.value = true
  }
}

function close(restoreFocus = false) {
  open.value = false
  if (restoreFocus) triggerEl.value?.focus()
}

function shiftMonth(delta: number) {
  const next = new Date(viewYear.value, viewMonth.value + delta, 1)
  viewYear.value = next.getFullYear()
  viewMonth.value = next.getMonth()
}

function selectDate(dateStr: string) {
  const timePart = parsed.value?.time ?? '10:00'
  emit('update:modelValue', `${dateStr}T${timePart}`)
  const [y, m] = dateStr.split('-').map(Number)
  if (y && m) {
    viewYear.value = y
    viewMonth.value = m - 1
  }
}

function selectTime(timeStr: string) {
  const datePart = parsed.value?.date ?? todayStr
  emit('update:modelValue', `${datePart}T${timeStr}`)
  close(true)
}

function pickToday() {
  selectDate(todayStr)
}

function clearValue() {
  emit('update:modelValue', '')
  close(true)
}

function handleKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && open.value) {
    event.preventDefault()
    close(true)
  }
}

function handleDocumentPointerDown(event: PointerEvent) {
  if (!open.value) return
  const target = event.target as Node | null
  if (target && rootEl.value && !rootEl.value.contains(target)) {
    close()
  }
}

watch(
  () => props.disabled,
  (isDisabled) => {
    if (isDisabled && open.value) close()
  },
)

onMounted(() => {
  document.addEventListener('pointerdown', handleDocumentPointerDown)
})

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', handleDocumentPointerDown)
})

defineExpose({
  focus: () => triggerEl.value?.focus(),
})
</script>

<template>
  <div
    ref="rootEl"
    class="ui-dt"
    :class="{ 'is-open': open, 'is-up': openUp, 'is-disabled': disabled }"
    @keydown="handleKeydown"
  >
    <button
      ref="triggerEl"
      type="button"
      class="ui-dt-trigger num"
      :class="{ 'is-placeholder': !parsed }"
      :disabled="disabled"
      :aria-label="ariaLabel"
      aria-haspopup="dialog"
      :aria-expanded="open"
      @click="toggleOpen"
    >
      <span class="ui-dt-value">{{ displayText }}</span>
      <Calendar :size="16" class="ui-dt-icon" aria-hidden="true" />
    </button>

    <div
      v-if="open"
      class="ui-dt-popover"
      role="dialog"
      :aria-label="ariaLabel || '选择日期与时间'"
    >
      <div class="ui-dt-body">
        <div class="ui-dt-calendar">
          <div class="ui-dt-cal-header">
            <button
              type="button"
              class="ui-dt-nav-btn"
              aria-label="上个月"
              @click="shiftMonth(-1)"
            >
              <ChevronLeft :size="15" aria-hidden="true" />
            </button>
            <span class="ui-dt-month-label num">
              {{ viewYear }}年 {{ viewMonth + 1 }}月
            </span>
            <button
              type="button"
              class="ui-dt-nav-btn"
              aria-label="下个月"
              @click="shiftMonth(1)"
            >
              <ChevronRight :size="15" aria-hidden="true" />
            </button>
          </div>

          <div class="ui-dt-weekdays" aria-hidden="true">
            <span v-for="day in weekdays" :key="day">{{ day }}</span>
          </div>

          <div class="ui-dt-days">
            <button
              v-for="cell in calendarCells"
              :key="cell.dateStr"
              type="button"
              class="ui-dt-day num"
              :class="{
                'is-muted': !cell.inMonth,
                'is-today': cell.isToday,
                'is-selected': cell.isSelected,
              }"
              :aria-pressed="cell.isSelected"
              @click="selectDate(cell.dateStr)"
            >
              {{ cell.day }}
            </button>
          </div>
        </div>

        <div class="ui-dt-times">
          <div class="ui-dt-times-head">
            <Clock :size="13" aria-hidden="true" />
            <span>时间</span>
          </div>
          <div class="ui-dt-times-list">
            <button
              v-for="slot in timeSlots"
              :key="slot"
              type="button"
              class="ui-dt-time-btn num"
              :class="{ 'is-selected': parsed?.time === slot }"
              @click="selectTime(slot)"
            >
              {{ slot }}
            </button>
          </div>
        </div>
      </div>

      <div class="ui-dt-footer">
        <button type="button" class="ui-dt-foot-btn" @click="pickToday">
          今天
        </button>
        <div class="ui-dt-foot-right">
          <button
            v-if="parsed"
            type="button"
            class="ui-dt-foot-btn"
            @click="clearValue"
          >
            清空
          </button>
          <button type="button" class="ui-dt-foot-done" @click="close(true)">
            完成
          </button>
        </div>
      </div>
    </div>
  </div>
</template>
