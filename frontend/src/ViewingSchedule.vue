<script setup lang="ts">
import {
  AlertTriangle,
  CalendarCheck,
  CalendarPlus,
  Check,
  Clipboard,
  Clock,
  Heart,
  Search,
  SlidersHorizontal,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  useTemplateRef,
  watch,
} from 'vue'
import { ApiError } from './http'
import UiDateTimePicker from './UiDateTimePicker.vue'
import UiSelect, { type UiSelectOption } from './UiSelect.vue'
import {
  beijingInput,
  confirmDraft,
  createDraft,
  discardDraft,
  fetchSchedule,
  showSlot,
  updateAvailability,
  type Appointment,
  type DraftRequest,
  type ViewingDraft,
  type ViewingSchedule,
} from './viewings'

const props = defineProps<{
  initialListingId: string
  workspaceId: string
}>()
const board = ref<ViewingSchedule | null>(null)
const loading = ref(false)
const loadError = ref(false)
const working = ref(false)
const feedback = ref<{ error: boolean; text: string } | null>(null)
const feedbackElement = useTemplateRef<HTMLParagraphElement>('viewing-feedback')
const startInput =
  useTemplateRef<InstanceType<typeof UiDateTimePicker>>('viewing-start')

const listingId = ref(props.initialListingId)
const startsAt = ref('')
const endsAt = ref('')
const buffer = ref(30)
const editing = ref<Appointment | null>(null)
const statusListingId = ref('')
const availability = ref<'available' | 'off_market'>('off_market')
const sourceNote = ref('')
const copyFeedback = ref<Record<string, 'copied' | 'error'>>({})
const copyTimers = new Map<string, number>()
let disposed = false
const confirmedAppointments = computed(
  () =>
    board.value?.appointments.filter(({ status }) => status === 'confirmed') ??
    [],
)
const bookingListingOptions = computed<UiSelectOption[]>(() =>
  (board.value?.candidates ?? []).map((candidate) => {
    const isOff = candidate.availability?.status === 'off_market'
    return {
      value: candidate.id,
      label: `${candidate.city} · ${candidate.title}${isOff ? '（已下架）' : ''}`,
      disabled: isOff,
    }
  }),
)
const statusListingOptions = computed<UiSelectOption[]>(() =>
  (board.value?.candidates ?? []).map((candidate) => ({
    value: candidate.id,
    label: `${candidate.city} · ${candidate.title}`,
  })),
)
const availabilityOptions: readonly UiSelectOption[] = [
  { value: 'off_market', label: '已下架' },
  { value: 'available', label: '可安排看房' },
]

function updateAvailabilityChoice(value: string) {
  if (value === 'off_market' || value === 'available') {
    availability.value = value
  }
}
const affectedListings = computed(
  () =>
    new Set(
      [
        ...confirmedAppointments.value.map(({ listing_id }) => listing_id),
        ...(board.value?.drafts ?? [])
          .filter(({ operation }) => operation !== 'cancel')
          .map(({ listing_id }) => listing_id),
      ].filter(offMarket),
    ).size,
)

const candidates = computed(
  () => new Map(board.value?.candidates.map((item) => [item.id, item])),
)
const appointments = computed(
  () => new Map(board.value?.appointments.map((item) => [item.id, item])),
)
const statusCandidate = computed(() =>
  candidates.value.get(statusListingId.value),
)
const selectedOffMarket = computed(
  () =>
    candidates.value.get(listingId.value)?.availability?.status ===
    'off_market',
)
const operationNames = { create: '新约', reschedule: '改期', cancel: '取消' }
const quickTimes = ['10:00', '14:00', '16:00', '19:00'] as const

function beijingDateOffset(daysOffset: number) {
  const now = new Date()
  const bjNow = new Date(now.getTime() + 8 * 3600 * 1000)
  bjNow.setUTCDate(bjNow.getUTCDate() + daysOffset)
  const y = bjNow.getUTCFullYear()
  const m = String(bjNow.getUTCMonth() + 1).padStart(2, '0')
  const d = String(bjNow.getUTCDate()).padStart(2, '0')
  return `${y}-${m}-${d}`
}

const quickDates = computed(() => {
  const now = new Date()
  const bjNow = new Date(now.getTime() + 8 * 3600 * 1000)
  const dow = bjNow.getUTCDay()
  const toSat = (6 - dow + 7) % 7 || 7
  const toSun = (7 - dow) % 7 || 7
  const items = [
    { label: '明天', date: beijingDateOffset(1) },
    { label: '后天', date: beijingDateOffset(2) },
    { label: '本周六', date: beijingDateOffset(toSat) },
    { label: '本周日', date: beijingDateOffset(toSun) },
  ]
  const seen = new Set<string>()
  return items.filter((item) => {
    if (seen.has(item.date)) return false
    seen.add(item.date)
    return true
  })
})

const selectedDatePart = computed(() => startsAt.value.slice(0, 10))
const selectedTimePart = computed(() => startsAt.value.slice(11, 16))

function applyQuickSlot(dateStr: string, timeStr: string) {
  const [hStr, mStr] = timeStr.split(':')
  const startMinutes = Number(hStr) * 60 + Number(mStr)
  const endMinutes = Math.min(23 * 60 + 55, startMinutes + 30)
  const endH = String(Math.floor(endMinutes / 60)).padStart(2, '0')
  const endM = String(endMinutes % 60).padStart(2, '0')
  startsAt.value = `${dateStr}T${timeStr}`
  endsAt.value = `${dateStr}T${endH}:${endM}`
}

function pickQuickDate(dateStr: string) {
  const timeStr = selectedTimePart.value || '14:00'
  applyQuickSlot(dateStr, timeStr)
}

function pickQuickTime(timeStr: string) {
  const dateStr =
    selectedDatePart.value || quickDates.value[0]?.date || beijingDateOffset(1)
  applyQuickSlot(dateStr, timeStr)
}

function listingName(id: string) {
  return candidates.value.get(id)?.title ?? id
}

function offMarket(id: string) {
  return candidates.value.get(id)?.availability?.status === 'off_market'
}

function draftIssue(draft: ViewingDraft) {
  if (draft.appointment_id) {
    const current = appointments.value.get(draft.appointment_id)
    if (
      current?.status !== 'confirmed' ||
      current.revision !== draft.appointment_revision
    ) {
      return '原预约已变动，请作废此草稿后重新安排。'
    }
  }
  if (draft.operation !== 'cancel' && offMarket(draft.listing_id)) {
    return '房源已下架，此草稿暂无法确认。'
  }
  return ''
}

async function reload() {
  loading.value = true
  loadError.value = false
  try {
    board.value = await fetchSchedule(props.workspaceId)
  } catch {
    loadError.value = true
  } finally {
    loading.value = false
  }
}

async function reportError(text: string) {
  feedback.value = { error: true, text }
  await nextTick()
  feedbackElement.value?.focus()
}

async function perform(
  action: () => Promise<unknown>,
  message: string,
  onSuccess?: () => void,
) {
  if (working.value) return
  working.value = true
  feedback.value = null
  try {
    await action()
    onSuccess?.()
    feedback.value = { error: false, text: message }
    await reload()
  } catch (error) {
    await reload()
    await reportError(
      error instanceof ApiError ? error.message : '操作失败，请稍后重试。',
    )
  } finally {
    working.value = false
  }
}

function clearSlot() {
  editing.value = null
  startsAt.value = ''
  endsAt.value = ''
  buffer.value = 30
}

async function beginReschedule(appointment: Appointment) {
  editing.value = appointment
  startsAt.value = beijingInput(appointment.slot.starts_at)
  endsAt.value = beijingInput(appointment.slot.ends_at)
  buffer.value = appointment.slot.travel_buffer_minutes
  await nextTick()
  startInput.value?.focus()
}

async function submitSlot() {
  if (!editing.value && !listingId.value) {
    await reportError('请先选择要看房的房源。')
    return
  }
  if (!startsAt.value || !endsAt.value) {
    await reportError('请先选择看房开始和结束时间。')
    return
  }
  if (endsAt.value <= startsAt.value) {
    await reportError('结束时间必须晚于开始时间。')
    return
  }
  const slot = {
    starts_at: `${startsAt.value}+08:00`,
    ends_at: `${endsAt.value}+08:00`,
    travel_buffer_minutes: Number(buffer.value),
  }
  const data: DraftRequest = editing.value
    ? { operation: 'reschedule', appointment_id: editing.value.id, slot }
    : { operation: 'create', listing_id: listingId.value, slot }
  await perform(
    () => createDraft(data, props.workspaceId),
    '草稿已保存，请在待确认草稿中核对。',
    clearSlot,
  )
}

async function submitAvailability() {
  if (!statusListingId.value) {
    await reportError('请先选择要更新状态的房源。')
    return
  }
  return perform(
    () =>
      updateAvailability(
        statusListingId.value,
        {
          status: availability.value,
          source_note: sourceNote.value,
        },
        props.workspaceId,
      ),
    '已保存房源状态和来源。',
    () => {
      sourceNote.value = ''
    },
  )
}

function contactText(draft: ViewingDraft) {
  const title = listingName(draft.listing_id)
  const slot = showSlot(draft.slot)
  if (draft.operation === 'cancel')
    return `您好，我想取消 ${slot} 看「${title}」的安排。给您添麻烦了。`
  if (draft.operation === 'reschedule')
    return `您好，我想把「${title}」的看房改到 ${slot}。请问这个时间方便吗？`
  return `您好，我想预约 ${slot} 看「${title}」。请问这个时间方便吗？`
}

async function copyContact(draft: ViewingDraft) {
  let status: 'copied' | 'error' = 'copied'
  try {
    await navigator.clipboard.writeText(contactText(draft))
  } catch {
    status = 'error'
  }
  if (disposed) return
  window.clearTimeout(copyTimers.get(draft.id))
  copyTimers.delete(draft.id)
  copyFeedback.value[draft.id] = status
  if (status === 'copied') {
    copyTimers.set(
      draft.id,
      window.setTimeout(() => {
        delete copyFeedback.value[draft.id]
        copyTimers.delete(draft.id)
      }, 2500),
    )
  }
}

watch(
  () => props.workspaceId,
  () => {
    clearSlot()
    listingId.value = ''
    statusListingId.value = ''
    feedback.value = null
    board.value = null
    void reload()
  },
)

onMounted(reload)
onBeforeUnmount(() => {
  disposed = true
  for (const timer of copyTimers.values()) window.clearTimeout(timer)
  copyTimers.clear()
})
</script>

<template>
  <main class="shell" data-page="viewings" tabindex="-1">
    <div class="intro">
      <h1>看房日程</h1>
      <p>时间为北京时间。不同房源之间按两项预约中较大的预留时间检查缓冲。</p>
    </div>
    <p v-if="loading && !board" class="notice" role="status">
      正在读取看房日程…
    </p>
    <div v-if="loadError" class="notice schedule-notice">
      <p role="alert">看房日程读取失败，请稍后重试。</p>
      <button type="button" :disabled="loading || working" @click="reload">
        重新读取日程
      </button>
    </div>
    <p
      v-if="feedback"
      ref="viewing-feedback"
      class="schedule-feedback"
      :class="{ 'form-error': feedback.error }"
      :role="feedback.error ? 'alert' : 'status'"
      tabindex="-1"
    >
      {{ feedback.text }}
    </p>

    <template v-if="board">
      <div
        v-if="
          board.candidates.length === 0 &&
          board.drafts.length === 0 &&
          board.appointments.length === 0
        "
        class="notice candidates-empty-state"
        role="status"
      >
        <p class="candidates-empty-title">当前工作区还没有可预约看房的候选</p>
        <p class="candidates-empty-desc">
          先在「找房」页收藏或去「候选」页补录心仪房源，就能在这里统一安排看房时段、自动检查时间冲突与路程缓冲。
        </p>
        <div class="candidates-empty-actions">
          <a href="#find" class="button-link">
            <Search :size="16" aria-hidden="true" /> 去搜索平台房源
          </a>
          <a href="#candidates" class="button-link secondary">
            <Heart :size="16" aria-hidden="true" /> 前往候选房源
          </a>
        </div>
      </div>

      <template v-else>
        <dl class="schedule-overview" aria-label="日程概览">
          <div class="badge" :class="{ 'badge-warning': board.drafts.length }">
            <Clock :size="17" aria-hidden="true" />
            <dt>待确认草稿</dt>
            <dd>{{ board.drafts.length }} 项</dd>
          </div>
          <div
            class="badge"
            :class="{ 'badge-success': confirmedAppointments.length }"
          >
            <CalendarCheck :size="17" aria-hidden="true" />
            <dt>已确认预约</dt>
            <dd>{{ confirmedAppointments.length }} 项</dd>
          </div>
          <div class="badge" :class="{ 'badge-error': affectedListings }">
            <AlertTriangle :size="17" aria-hidden="true" />
            <dt>下架需处理</dt>
            <dd>{{ affectedListings }} 套</dd>
          </div>
        </dl>
        <div class="schedule-grid">
          <section class="control-panel" aria-labelledby="viewing-form-title">
            <h2 id="viewing-form-title" class="icon-heading">
              <CalendarPlus :size="20" aria-hidden="true" />
              {{ editing ? '拟定改期' : '安排看房' }}
            </h2>
            <p v-if="editing" class="muted">
              {{ listingName(editing.listing_id) }} · 原时段
              {{ showSlot(editing.slot) }}
            </p>
            <form @submit.prevent="submitSlot">
              <fieldset :disabled="working || loadError">
                <div class="form-grid">
                  <div v-if="!editing" class="wide-field ui-field-group">
                    <span class="ui-field-label">看房房源</span>
                    <UiSelect
                      v-model="listingId"
                      :options="bookingListingOptions"
                      placeholder="请选择房源"
                      aria-label="看房房源"
                      variant="field"
                      :disabled="working || loadError"
                    />
                  </div>
                  <div class="wide-field viewing-quick-pickers">
                    <div class="viewing-quick-row">
                      <span class="viewing-quick-label">快捷日期</span>
                      <div
                        class="viewing-quick-chips"
                        role="group"
                        aria-label="快捷日期"
                      >
                        <button
                          v-for="item in quickDates"
                          :key="item.date"
                          type="button"
                          class="chip viewing-quick-chip"
                          :aria-pressed="selectedDatePart === item.date"
                          @click="pickQuickDate(item.date)"
                        >
                          {{ item.label }}
                        </button>
                      </div>
                    </div>
                    <div class="viewing-quick-row">
                      <span class="viewing-quick-label">常用时段</span>
                      <div
                        class="viewing-quick-chips"
                        role="group"
                        aria-label="常用时段"
                      >
                        <button
                          v-for="slot in quickTimes"
                          :key="slot"
                          type="button"
                          class="chip viewing-quick-chip num"
                          :aria-pressed="selectedTimePart === slot"
                          @click="pickQuickTime(slot)"
                        >
                          {{ slot }}
                        </button>
                      </div>
                    </div>
                  </div>
                  <div class="ui-field-group">
                    <span class="ui-field-label">开始时间</span>
                    <UiDateTimePicker
                      ref="viewing-start"
                      v-model="startsAt"
                      placeholder="选择开始时间"
                      aria-label="开始时间"
                      :disabled="working || loadError"
                    />
                  </div>
                  <div class="ui-field-group">
                    <span class="ui-field-label">结束时间</span>
                    <UiDateTimePicker
                      v-model="endsAt"
                      placeholder="选择结束时间"
                      aria-label="结束时间"
                      :disabled="working || loadError"
                    />
                  </div>
                  <label
                    >路程缓冲（分钟）<input
                      v-model.number="buffer"
                      type="number"
                      min="1"
                      max="1440"
                      inputmode="numeric"
                      required
                  /></label>
                </div>
                <p
                  v-if="!editing && selectedOffMarket"
                  class="form-feedback form-error"
                >
                  该房源已下架，请选择其他房源。
                </p>
                <div class="form-actions">
                  <button
                    type="submit"
                    :disabled="!editing && selectedOffMarket"
                  >
                    {{ editing ? '保存改期草稿' : '保存看房草稿' }}
                  </button>
                  <button
                    v-if="editing"
                    type="button"
                    class="secondary"
                    @click="clearSlot"
                  >
                    退出改期
                  </button>
                </div>
              </fieldset>
            </form>
          </section>

          <div class="schedule-records">
            <section
              class="control-panel"
              aria-labelledby="viewing-drafts-title"
            >
              <h2 id="viewing-drafts-title">待确认草稿</h2>
              <p v-if="board.drafts.length" class="muted">
                确认后更新你的日程。需要联系对方时，可查看下方文案。
              </p>
              <p v-if="board.drafts.length === 0" class="muted">
                暂无待确认草稿。
              </p>
              <ul v-else class="schedule-list" role="list">
                <li
                  v-for="draft in board.drafts"
                  :key="draft.id"
                  class="schedule-row timeline-card"
                  :class="
                    draftIssue(draft) ? 'timeline-error' : 'timeline-draft'
                  "
                >
                  <div class="timeline-heading">
                    <h3>{{ listingName(draft.listing_id) }}</h3>
                    <span class="badge badge-warning"
                      >{{ operationNames[draft.operation] }} · 待确认</span
                    >
                  </div>
                  <p>
                    {{ showSlot(draft.slot) }} · 预留
                    {{ draft.slot.travel_buffer_minutes }} 分钟
                  </p>
                  <p v-if="draftIssue(draft)" class="timeline-alert">
                    <AlertTriangle :size="17" aria-hidden="true" />
                    {{ draftIssue(draft) }}
                  </p>
                  <details class="contact-note">
                    <summary>查看联系草稿</summary>
                    <p class="contact-copy">{{ contactText(draft) }}</p>
                    <button
                      type="button"
                      class="secondary"
                      @click="copyContact(draft)"
                    >
                      <Check
                        v-if="copyFeedback[draft.id] === 'copied'"
                        :size="16"
                        aria-hidden="true"
                      />
                      <Clipboard v-else :size="16" aria-hidden="true" />
                      {{
                        copyFeedback[draft.id] === 'copied'
                          ? '已复制'
                          : '复制文案'
                      }}
                    </button>
                    <p class="visually-hidden" role="status">
                      {{
                        copyFeedback[draft.id] === 'copied'
                          ? '联系文案已复制'
                          : ''
                      }}
                    </p>
                    <p
                      v-if="copyFeedback[draft.id] === 'error'"
                      class="form-feedback form-error"
                      role="alert"
                    >
                      无法访问剪贴板，请选中文案手动复制。
                    </p>
                  </details>
                  <div class="form-actions">
                    <button
                      type="button"
                      :disabled="working || loadError || !!draftIssue(draft)"
                      @click="
                        perform(
                          () => confirmDraft(draft.id, props.workspaceId),
                          '已确认，日程已更新。',
                        )
                      "
                    >
                      确认{{ operationNames[draft.operation] }}
                    </button>
                    <button
                      type="button"
                      class="secondary"
                      :disabled="working || loadError"
                      @click="
                        perform(
                          () => discardDraft(draft.id, props.workspaceId),
                          '草稿已作废。',
                        )
                      "
                    >
                      作废草稿
                    </button>
                  </div>
                </li>
              </ul>
            </section>
            <section
              class="control-panel"
              aria-labelledby="viewing-appointments-title"
            >
              <h2 id="viewing-appointments-title">预约记录</h2>
              <p v-if="board.appointments.length === 0" class="muted">
                暂无预约记录。
              </p>
              <ul v-else class="schedule-list" role="list">
                <li
                  v-for="appointment in board.appointments"
                  :key="appointment.id"
                  class="schedule-row timeline-card"
                  :class="
                    appointment.status === 'confirmed'
                      ? offMarket(appointment.listing_id)
                        ? 'timeline-error'
                        : 'timeline-confirmed'
                      : ''
                  "
                >
                  <div class="timeline-heading">
                    <h3>{{ listingName(appointment.listing_id) }}</h3>
                    <span
                      class="badge"
                      :class="{
                        'badge-success': appointment.status === 'confirmed',
                      }"
                      >{{
                        appointment.status === 'confirmed' ? '已确认' : '已取消'
                      }}</span
                    >
                  </div>
                  <p>
                    {{ showSlot(appointment.slot) }} · 预留
                    {{ appointment.slot.travel_buffer_minutes }} 分钟
                  </p>
                  <template v-if="appointment.status === 'confirmed'">
                    <p
                      v-if="offMarket(appointment.listing_id)"
                      class="timeline-alert"
                    >
                      <AlertTriangle :size="17" aria-hidden="true" />
                      房源已下架，预约待处理。
                    </p>
                    <div class="form-actions">
                      <button
                        type="button"
                        class="secondary"
                        :disabled="
                          working ||
                          loadError ||
                          offMarket(appointment.listing_id)
                        "
                        @click="beginReschedule(appointment)"
                      >
                        拟定改期
                      </button>
                      <button
                        type="button"
                        class="secondary"
                        :disabled="working || loadError"
                        @click="
                          perform(
                            () =>
                              createDraft(
                                {
                                  operation: 'cancel',
                                  appointment_id: appointment.id,
                                },
                                props.workspaceId,
                              ),
                            '取消草稿已保存，请确认。',
                          )
                        "
                      >
                        生成取消草稿
                      </button>
                    </div>
                  </template>
                </li>
              </ul>
            </section>
          </div>
        </div>

        <details class="control-panel import-panel availability-panel">
          <summary>
            <SlidersHorizontal :size="18" aria-hidden="true" /> 更新房源可约状态
          </summary>
          <form @submit.prevent="submitAvailability">
            <fieldset :disabled="working || loadError">
              <div class="form-grid">
                <div class="ui-field-group">
                  <span class="ui-field-label">要更新的房源</span>
                  <UiSelect
                    v-model="statusListingId"
                    :options="statusListingOptions"
                    placeholder="请选择房源"
                    aria-label="要更新的房源"
                    variant="field"
                    :disabled="working || loadError"
                  />
                </div>
                <div class="ui-field-group">
                  <span class="ui-field-label">房源状态</span>
                  <UiSelect
                    :model-value="availability"
                    :options="availabilityOptions"
                    aria-label="房源状态"
                    variant="field"
                    :disabled="working || loadError"
                    @update:model-value="updateAvailabilityChoice"
                  />
                </div>
                <p
                  v-if="statusCandidate?.availability"
                  class="muted wide-field"
                >
                  当前：{{
                    statusCandidate.availability.status === 'off_market'
                      ? '已下架'
                      : '可安排看房'
                  }}
                  · 来源 {{ statusCandidate.availability.source_note }}
                </p>
                <label class="wide-field"
                  >状态来源
                  <input
                    v-model.trim="sourceNote"
                    required
                    maxlength="500"
                    pattern=".*\S.*"
                    placeholder="例如 房源页面显示已下架"
                  />
                </label>
              </div>
              <button type="submit">保存房源状态</button>
            </fieldset>
          </form>
        </details>
      </template>
    </template>
  </main>
</template>
