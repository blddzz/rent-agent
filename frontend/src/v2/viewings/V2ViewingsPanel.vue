<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, useId } from 'vue'
import { useModalDialog } from '../../useModalDialog'
import {
  beijingInput,
  confirmDraft,
  createDraft,
  discardDraft,
  fetchSchedule,
  showSlot,
  type DraftRequest,
  type ViewingCandidate,
  type ViewingSchedule,
} from '../../viewings'

const props = defineProps<{ workspaceId: string; workspaceName: string }>()
const emit = defineEmits<{ close: [] }>()
const titleId = useId()
const dialog = ref<HTMLDialogElement | null>(null)
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() =>
  emit('close'),
)
const schedule = ref<ViewingSchedule | null>(null)
const loading = ref(false)
const saving = ref(false)
const error = ref('')
const selectedListingId = ref('')
const selectedAppointmentId = ref('')
const operation = ref<'create' | 'reschedule'>('create')
const startsAt = ref(defaultTime())
const endsAt = ref(defaultEnd())
const travelBuffer = ref('30')
const message = ref('')
const copying = ref(false)

const candidatesById = computed(
  () =>
    new Map((schedule.value?.candidates ?? []).map((item) => [item.id, item])),
)

function defaultTime() {
  const next = new Date(Date.now() + 60 * 60 * 1000)
  next.setMinutes(Math.ceil(next.getMinutes() / 30) * 30, 0, 0)
  return beijingInput(next.toISOString())
}

function defaultEnd() {
  const next = new Date(Date.now() + 90 * 60 * 1000)
  next.setMinutes(Math.ceil(next.getMinutes() / 30) * 30, 0, 0)
  return beijingInput(next.toISOString())
}

function toBeijingIso(value: string): string {
  if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(value)) {
    throw new Error('请填写有效的北京时间。')
  }
  return `${value}:00+08:00`
}

async function refresh() {
  loading.value = true
  error.value = ''
  try {
    schedule.value = await fetchSchedule(props.workspaceId)
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '读取看房日程失败。'
  } finally {
    loading.value = false
  }
}

function startCreate(candidate: ViewingCandidate) {
  operation.value = 'create'
  selectedListingId.value = candidate.id
  selectedAppointmentId.value = ''
  startsAt.value = defaultTime()
  endsAt.value = defaultEnd()
  message.value = ''
}

function startReschedule(appointmentId: string) {
  const appointment = schedule.value?.appointments.find(
    (item) => item.id === appointmentId,
  )
  if (!appointment) return
  operation.value = 'reschedule'
  selectedAppointmentId.value = appointment.id
  selectedListingId.value = appointment.listing_id
  startsAt.value = beijingInput(appointment.slot.starts_at)
  endsAt.value = beijingInput(appointment.slot.ends_at)
  travelBuffer.value = String(appointment.slot.travel_buffer_minutes)
  message.value = ''
}

function cancelForm() {
  selectedListingId.value = ''
  selectedAppointmentId.value = ''
  message.value = ''
}

async function createScheduleDraft() {
  if (saving.value || !schedule.value) return
  const buffer = Number(travelBuffer.value)
  if (!Number.isInteger(buffer) || buffer < 1 || buffer > 1440) {
    error.value = '路程缓冲须为 1 至 1440 分钟。'
    return
  }
  saving.value = true
  error.value = ''
  try {
    const slot = {
      starts_at: toBeijingIso(startsAt.value),
      ends_at: toBeijingIso(endsAt.value),
      travel_buffer_minutes: buffer,
    }
    const request: DraftRequest =
      operation.value === 'create'
        ? { operation: 'create', listing_id: selectedListingId.value, slot }
        : {
            operation: 'reschedule',
            appointment_id: selectedAppointmentId.value,
            slot,
          }
    await createDraft(request, props.workspaceId)
    cancelForm()
    await refresh()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '创建看房草稿失败。'
  } finally {
    saving.value = false
  }
}

async function createCancelDraft(appointmentId: string) {
  if (saving.value) return
  saving.value = true
  error.value = ''
  try {
    await createDraft(
      { operation: 'cancel', appointment_id: appointmentId },
      props.workspaceId,
    )
    await refresh()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '创建取消草稿失败。'
  } finally {
    saving.value = false
  }
}

async function confirm(id: string) {
  if (saving.value) return
  saving.value = true
  error.value = ''
  try {
    await confirmDraft(id, props.workspaceId)
    await refresh()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '确认看房草稿失败。'
  } finally {
    saving.value = false
  }
}

async function discard(id: string) {
  if (saving.value) return
  saving.value = true
  error.value = ''
  try {
    await discardDraft(id, props.workspaceId)
    await refresh()
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '丢弃看房草稿失败。'
  } finally {
    saving.value = false
  }
}

function prepareMessage(candidate: ViewingCandidate, slot?: string) {
  const proposed = slot ?? toBeijingIso(startsAt.value)
  const when = new Intl.DateTimeFormat('zh-CN', {
    timeZone: 'Asia/Shanghai',
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(new Date(proposed))
  message.value = `您好，我想咨询《${candidate.title}》是否方便在 ${when} 看房？请问这个时间可以吗？`
}

function prepareMessageForListing(listingId: string, slot?: string) {
  const candidate = candidatesById.value.get(listingId)
  if (!candidate) {
    error.value = '候选房源已不在当前工作区，请刷新日程后重试。'
    return
  }
  prepareMessage(candidate, slot)
}

async function copyMessage() {
  if (!message.value || !navigator.clipboard) {
    error.value = '当前浏览器无法访问剪贴板，请手动复制话术。'
    return
  }
  try {
    await navigator.clipboard.writeText(message.value)
    copying.value = true
    window.setTimeout(() => (copying.value = false), 1600)
  } catch {
    error.value = '复制失败，请手动复制话术。'
  }
}

onMounted(() => {
  dialog.value?.showModal()
  void refresh()
})
onBeforeUnmount(() => dialog.value?.close())
</script>

<template>
  <dialog
    ref="dialog"
    class="v2-viewings-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="v2-viewings-header">
      <div>
        <h2 :id="titleId">看房日程</h2>
        <span>{{ workspaceName }} · 独立于会话审批 · 不需要配置模型</span>
      </div>
      <div class="v2-viewings-header-actions">
        <button type="button" :disabled="loading" @click="refresh">刷新</button>
        <button type="button" @click="close">关闭</button>
      </div>
    </header>

    <div class="v2-viewings-body">
      <p class="v2-viewings-note">
        这里创建的是看房草稿。确认草稿只更新本地日程，不会联系房东或中介。
      </p>
      <p v-if="error" role="alert" class="v2-viewings-error">{{ error }}</p>
      <p v-if="loading && !schedule" role="status">正在读取本地日程…</p>

      <form
        v-if="selectedListingId"
        class="v2-viewings-form"
        @submit.prevent="createScheduleDraft"
      >
        <h3>
          {{ operation === 'create' ? '新建看房草稿' : '改期草稿' }} ·
          {{
            candidatesById.get(selectedListingId)?.title ?? selectedListingId
          }}
        </h3>
        <label>
          开始时间（北京时间）
          <input v-model="startsAt" type="datetime-local" required />
        </label>
        <label>
          结束时间（北京时间）
          <input v-model="endsAt" type="datetime-local" required />
        </label>
        <label>
          路程缓冲（分钟）
          <input
            v-model="travelBuffer"
            type="number"
            min="1"
            max="1440"
            required
          />
        </label>
        <div class="v2-viewings-header-actions">
          <button type="submit" :disabled="saving">
            {{ saving ? '保存中…' : '保存草稿' }}
          </button>
          <button type="button" :disabled="saving" @click="cancelForm">
            取消编辑
          </button>
          <button
            type="button"
            :disabled="!selectedListingId"
            @click="prepareMessageForListing(selectedListingId)"
          >
            生成约看话术
          </button>
        </div>
        <label v-if="message" class="v2-viewings-message">
          约看话术（仅供复制，不会自动发送）
          <textarea v-model="message" rows="3" />
        </label>
        <button v-if="message" type="button" @click="copyMessage">
          {{ copying ? '已复制' : '复制话术' }}
        </button>
      </form>

      <section aria-labelledby="viewings-appointments-title">
        <h3 id="viewings-appointments-title">已确认看房预约</h3>
        <p v-if="!schedule?.appointments.length">当前没有已确认预约。</p>
        <article
          v-for="appointment in schedule?.appointments ?? []"
          :key="appointment.id"
          class="v2-viewings-card"
        >
          <div>
            <strong>{{
              candidatesById.get(appointment.listing_id)?.title ??
              appointment.listing_id
            }}</strong>
            <span
              >{{ appointment.status === 'confirmed' ? '已确认' : '已取消' }} ·
              修订 {{ appointment.revision }}</span
            >
            <p>
              {{ showSlot(appointment.slot) }} · 路程缓冲
              {{ appointment.slot.travel_buffer_minutes }} 分钟
            </p>
          </div>
          <div class="v2-viewings-header-actions">
            <button
              v-if="appointment.status === 'confirmed'"
              type="button"
              :disabled="saving"
              @click="startReschedule(appointment.id)"
            >
              改期草稿
            </button>
            <button
              v-if="appointment.status === 'confirmed'"
              type="button"
              :disabled="saving"
              @click="createCancelDraft(appointment.id)"
            >
              取消草稿
            </button>
            <button
              type="button"
              @click="
                prepareMessageForListing(
                  appointment.listing_id,
                  appointment.slot.starts_at,
                )
              "
            >
              生成约看话术
            </button>
          </div>
        </article>
      </section>

      <section aria-labelledby="viewings-drafts-title">
        <h3 id="viewings-drafts-title">待确认看房草稿</h3>
        <p v-if="!schedule?.drafts.length">当前没有待确认草稿。</p>
        <article
          v-for="draft in schedule?.drafts ?? []"
          :key="draft.id"
          class="v2-viewings-card"
        >
          <div>
            <strong>{{
              candidatesById.get(draft.listing_id)?.title ?? draft.listing_id
            }}</strong>
            <span>{{
              { create: '新建', reschedule: '改期', cancel: '取消' }[
                draft.operation
              ]
            }}</span>
            <p>
              {{ showSlot(draft.slot) }} · 路程缓冲
              {{ draft.slot.travel_buffer_minutes }} 分钟
            </p>
          </div>
          <div class="v2-viewings-header-actions">
            <button type="button" :disabled="saving" @click="confirm(draft.id)">
              确认草稿
            </button>
            <button type="button" :disabled="saving" @click="discard(draft.id)">
              丢弃
            </button>
          </div>
        </article>
      </section>

      <section aria-labelledby="viewings-candidates-title">
        <h3 id="viewings-candidates-title">已保存候选房源</h3>
        <p v-if="!schedule?.candidates.length">
          还没有候选房源。先在候选房源中保存或手动添加。
        </p>
        <article
          v-for="candidate in schedule?.candidates ?? []"
          :key="candidate.id"
          class="v2-viewings-card"
        >
          <div>
            <strong>{{ candidate.title }}</strong>
            <span
              >{{ candidate.city }} ·
              {{
                candidate.availability?.status === 'available'
                  ? '来源报告可约'
                  : candidate.availability?.status === 'off_market'
                    ? '来源报告已下架'
                    : '在租状态未知'
              }}</span
            >
            <p v-if="candidate.availability">
              {{ candidate.availability.source_note }}
            </p>
          </div>
          <button
            type="button"
            :disabled="
              saving || candidate.availability?.status === 'off_market'
            "
            @click="startCreate(candidate)"
          >
            新建看房草稿
          </button>
        </article>
      </section>
    </div>
  </dialog>
</template>

<style scoped>
.v2-viewings-dialog {
  width: min(850px, calc(100vw - 24px));
  max-height: min(90vh, 960px);
  padding: 0;
  border: 1px solid var(--border, #bbb);
  border-radius: 16px;
  color: var(--text, #222);
  background: var(--surface, #fff);
}
.v2-viewings-dialog::backdrop {
  background: #0007;
}
.v2-viewings-header,
.v2-viewings-header-actions,
.v2-viewings-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.v2-viewings-header {
  padding: 16px 20px;
  border-bottom: 1px solid #8885;
}
.v2-viewings-header h2 {
  margin: 0 0 4px;
}
.v2-viewings-header span,
.v2-viewings-card span {
  display: block;
  opacity: 0.75;
  font-size: 0.9em;
}
.v2-viewings-body {
  padding: 16px 20px;
  overflow: auto;
  max-height: 78vh;
}
.v2-viewings-body section {
  margin-top: 22px;
}
.v2-viewings-card,
.v2-viewings-form {
  border: 1px solid #8885;
  border-radius: 10px;
  padding: 12px;
  margin: 10px 0;
}
.v2-viewings-card p {
  margin: 6px 0 0;
}
.v2-viewings-form label {
  display: grid;
  gap: 4px;
  margin: 9px 0;
}
.v2-viewings-form input,
.v2-viewings-form textarea,
.v2-viewings-dialog button {
  font: inherit;
  padding: 7px 10px;
  border: 1px solid #8887;
  border-radius: 7px;
  color: inherit;
  background: transparent;
}
.v2-viewings-dialog button:not(:disabled) {
  cursor: pointer;
}
.v2-viewings-dialog button:disabled {
  opacity: 0.5;
}
.v2-viewings-note {
  padding: 10px;
  border-radius: 8px;
  background: #8881;
}
.v2-viewings-error {
  color: #a21;
}
.v2-viewings-message textarea {
  width: 100%;
  resize: vertical;
}
@media (max-width: 600px) {
  .v2-viewings-header,
  .v2-viewings-body {
    padding: 12px;
  }
  .v2-viewings-header-actions {
    justify-content: flex-start;
  }
  .v2-viewings-card > div:first-child {
    width: 100%;
  }
}
</style>
