<script setup lang="ts">
import {
  computed,
  onBeforeUnmount,
  onMounted,
  ref,
  shallowRef,
  useId,
} from 'vue'
import { useModalDialog } from '../../useModalDialog'
import {
  formatAmount,
  type CorrectionField,
  type ListingInput,
} from '../../listings'
import {
  CANDIDATE_CORRECTION_FIELDS,
  CANDIDATE_CORRECTION_LABELS,
  buildCandidateCorrection,
  createCorrectionDraft,
  describeCorrectionField,
  setCorrectionText,
  setCorrectionUnknown,
  type CandidateCorrectionDraft,
} from './correctionForm'
import {
  compareCandidates,
  confirmCandidate,
  createCandidate,
  readCandidates,
  refreshCandidates,
  removeCandidate,
} from './api'
import { createCandidateController, type CandidateState } from './controller'
import type { CandidateItem } from './types'

const props = defineProps<{ workspaceId: string; workspaceName: string }>()
const emit = defineEmits<{ close: [] }>()
const titleId = useId()
const fieldIdPrefix = useId()
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() =>
  emit('close'),
)
const state = shallowRef<CandidateState>({
  data: null,
  loading: false,
  refreshing: false,
  saving: false,
  comparing: false,
  error: '',
  page: 1,
})
const controller = createCandidateController({
  read: readCandidates,
  refresh: refreshCandidates,
  compare: compareCandidates,
  confirm: confirmCandidate,
  create: createCandidate,
  remove: removeCandidate,
  onChange: (next) => {
    state.value = next
  },
})
const editing = ref<CandidateItem | null>(null)
const creating = ref(false)
const deleting = ref<string | null>(null)
const formError = ref('')
const draft = ref<CandidateCorrectionDraft>(createCorrectionDraft())
const newDraft = ref({
  title: '',
  city: '',
  district: '',
  rent: '',
  lease: '',
  address: '',
})
const pages = computed(() =>
  Math.max(1, Math.ceil((state.value.data?.total ?? 0) / 50)),
)
const statusLabels: Record<CandidateItem['verification']['status'], string> = {
  snapshot: '历史快照，当前在租待核实',
  local_only: '本地记录',
  verified: '已取得来源记录',
  timeout: '来源核验超时，保留本地快照',
  not_found: '来源未命中，不能判断已下架',
  off_market: '来源明确报告下架',
  unavailable: '来源暂不可用，保留本地快照',
}
const classLabels: Record<CandidateItem['classification'], string> = {
  qualified: '符合条件',
  incomplete: '待补全',
  excluded: '不合格',
  criteria_missing: '缺少工作区条件',
}
const feeLabels: Record<string, string> = {
  monthly_management_fee_cny: '月管理费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
}
const fieldLabels: Record<string, string> = CANDIDATE_CORRECTION_LABELS
const freshnessLabels = {
  fresh: '来源快照在有效期内',
  stale: '来源快照已过期，状态待核实',
  historical: '历史快照',
  unknown: '来源时效未知',
}
function edit(item: CandidateItem) {
  editing.value = item
  creating.value = false
  formError.value = ''
  draft.value = createCorrectionDraft()
}
function updateFieldText(field: CorrectionField, value: string) {
  formError.value = ''
  draft.value = setCorrectionText(draft.value, field, value)
}
function toggleUnknown(field: CorrectionField, markUnknown: boolean) {
  formError.value = ''
  draft.value = setCorrectionUnknown(draft.value, field, markUnknown)
}
async function saveEdit() {
  if (!editing.value) return
  formError.value = ''
  const result = buildCandidateCorrection(editing.value.listing, draft.value)
  if (!result.ok) {
    formError.value = result.error
    return
  }
  if (!result.changed) {
    formError.value = '未修改或选择要确认的字段（留空会保留原值），未提交。'
    return
  }
  if (await controller.confirm(editing.value.listing.id, result.data)) {
    editing.value = null
  }
}
async function saveNew() {
  const d = newDraft.value
  const rent = Number(d.rent),
    lease = d.lease ? Number(d.lease) : null
  if (
    !d.title.trim() ||
    !d.city.trim() ||
    !Number.isSafeInteger(rent) ||
    rent < 1 ||
    (lease !== null && (!Number.isSafeInteger(lease) || lease < 1))
  ) {
    formError.value = '请填写标题、城市和有效月租；租期可稍后补全。'
    return
  }
  const data: ListingInput = {
    title: d.title.trim(),
    city: d.city.trim(),
    district: d.district.trim() || null,
    monthly_rent_cny: rent,
    min_lease_months: lease,
    address: d.address.trim() || null,
    layout: null,
    area_sqm: null,
    source_note: null,
  }
  if (await controller.create(data)) creating.value = false
}
function beginCreate() {
  editing.value = null
  creating.value = true
  formError.value = ''
  newDraft.value = {
    title: '',
    city: '',
    district: '',
    rent: '',
    lease: '',
    address: '',
  }
}
async function remove() {
  if (deleting.value && (await controller.remove(deleting.value)))
    deleting.value = null
}
function displayTime(value: string | null) {
  return value
    ? new Date(value).toLocaleString('zh-CN', {
        timeZone: 'Asia/Shanghai',
        hour12: false,
      })
    : '尚未核验'
}
function sourceUrl(value: string | undefined): string | null {
  if (!value) return null
  try {
    const url = new URL(value)
    return (url.protocol === 'http:' || url.protocol === 'https:') &&
      !url.username &&
      !url.password
      ? url.href
      : null
  } catch {
    return null
  }
}
function commuteLabel(item: CandidateItem) {
  const trip = item.commute
  if (trip.status === 'estimated' && trip.duration_seconds !== null)
    return `约 ${Math.ceil(trip.duration_seconds / 60)} 分钟（${trip.source === 'demo' ? '演示估算' : '路线估算'}）`
  return (
    (
      {
        not_requested: '未测算',
        missing_origin: '缺少地址，通勤未知',
        origin_not_found: '起点未知',
        destination_not_found: '目的地未知',
        route_not_found: '未查到路线',
        service_unavailable: '通勤服务不可用',
      } as Record<string, string>
    )[trip.status] ?? '通勤未知'
  )
}
onMounted(() => {
  void controller.open(props.workspaceId)
})
onBeforeUnmount(() => controller.dispose())
</script>

<template>
  <dialog
    ref="dialog"
    class="candidate-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="candidate-header">
      <div>
        <h2 :id="titleId">候选房源</h2>
        <span>{{ workspaceName }}</span>
      </div>
      <button type="button" @click="close">关闭</button>
    </header>
    <div class="candidate-body">
      <div class="candidate-actions">
        <button
          type="button"
          :disabled="state.refreshing || state.saving"
          @click="controller.refresh(true)"
        >
          强制核验
        </button>
        <button type="button" :disabled="state.saving" @click="beginCreate">
          手动添加
        </button>
        <button
          type="button"
          :disabled="state.loading"
          @click="controller.setComparing(!state.comparing)"
        >
          {{ state.comparing ? '返回候选' : '比较费用与通勤' }}
        </button>
      </div>
      <p v-if="state.refreshing" role="status">
        已显示本地记录，正在后台核验来源…
      </p>
      <p v-if="state.error" role="alert">{{ state.error }}</p>
      <p v-if="state.loading && !state.data" role="status">正在加载本地候选…</p>
      <form v-if="creating" class="candidate-form" @submit.prevent="saveNew">
        <h3>手动添加候选</h3>
        <label
          >标题<input v-model="newDraft.title" required maxlength="120"
        /></label>
        <label
          >城市<input v-model="newDraft.city" required maxlength="40"
        /></label>
        <label>区位<input v-model="newDraft.district" maxlength="40" /></label>
        <label
          >月租<input v-model="newDraft.rent" inputmode="numeric" required
        /></label>
        <label
          >最短租期（月）<input v-model="newDraft.lease" inputmode="numeric"
        /></label>
        <label>地址<input v-model="newDraft.address" maxlength="200" /></label>
        <button :disabled="state.saving">保存候选</button>
        <button type="button" @click="creating = false">取消</button>
      </form>
      <form v-if="editing" class="candidate-form" @submit.prevent="saveEdit">
        <h3>确认字段 · {{ editing.listing.title }}</h3>
        <p class="candidate-form-hint">
          未填写或清空后保留原值；非月租字段可显式勾选“标为未知”并可随时取消；金额填
          0 表示不收；月租不能设为未知。来源原值和确认值分别保留。
        </p>
        <div
          v-for="meta in CANDIDATE_CORRECTION_FIELDS"
          :key="meta.key"
          class="candidate-field-row"
        >
          <div class="candidate-field-head">
            <label :for="`${fieldIdPrefix}-${meta.key}`">{{
              meta.label
            }}</label>
            <label v-if="meta.allowUnknown" class="candidate-unknown-toggle">
              <input
                type="checkbox"
                :data-field="meta.key"
                :checked="draft[meta.key].markUnknown"
                :disabled="state.saving"
                @change="
                  toggleUnknown(
                    meta.key,
                    ($event.target as HTMLInputElement).checked,
                  )
                "
              />
              <span>标为未知</span>
            </label>
            <span v-else class="candidate-required-note">必填，不能未知</span>
          </div>
          <input
            :id="`${fieldIdPrefix}-${meta.key}`"
            :name="meta.key"
            type="text"
            :inputmode="meta.kind === 'text' ? undefined : 'numeric'"
            :maxlength="meta.kind === 'text' ? meta.max : undefined"
            :value="draft[meta.key].text"
            :disabled="state.saving || draft[meta.key].markUnknown"
            :placeholder="
              draft[meta.key].markUnknown ? '保存后将标为未知' : '留空保留原值'
            "
            :aria-describedby="`${fieldIdPrefix}-${meta.key}-note`"
            @input="
              updateFieldText(
                meta.key,
                ($event.target as HTMLInputElement).value,
              )
            "
          />
          <small
            :id="`${fieldIdPrefix}-${meta.key}-note`"
            class="candidate-field-note"
          >
            {{ describeCorrectionField(editing.listing, meta) }}
            <template v-if="draft[meta.key].markUnknown">
              · 待提交：标为未知
            </template>
          </small>
        </div>
        <div class="candidate-actions">
          <button :disabled="state.saving">保存确认</button>
          <button
            type="button"
            @click="
              () => {
                editing = null
                formError = ''
              }
            "
          >
            取消
          </button>
        </div>
      </form>
      <p v-if="formError && (editing || creating)" role="alert">
        {{ formError }}
      </p>
      <template v-if="state.data">
        <p>
          全工作区 {{ state.data.total }} 套 · 合格
          {{ state.data.qualified_count }} · 待补全
          {{ state.data.incomplete_count }} · 排除
          {{ state.data.excluded_count }}。 最低合格月租按所示来源记录计算。
        </p>
        <p v-if="state.data.cheapest_qualified">
          合格最低：{{ state.data.cheapest_qualified.listing.title }} ·
          {{
            formatAmount(state.data.cheapest_qualified.listing.monthly_rent_cny)
          }}
          元/月
        </p>
        <p v-if="state.data.cheapest_pending">
          待补全最低：{{ state.data.cheapest_pending.listing.title }} ·
          {{
            formatAmount(state.data.cheapest_pending.listing.monthly_rent_cny)
          }}
          元/月
        </p>
        <p v-if="!state.data.total">暂无候选，可手动添加或从助手审批保存。</p>
        <article
          v-for="item in state.data.items"
          :key="item.listing.id"
          class="candidate-card"
        >
          <h3>
            {{ item.listing.title }} · {{ classLabels[item.classification] }}
          </h3>
          <p>
            {{ item.listing.city }} {{ item.listing.district }}
            {{ item.listing.address || '地址未知' }} ·
            {{ formatAmount(item.listing.monthly_rent_cny) }} 元/月 · 最短租期
            {{ item.listing.min_lease_months ?? '未知' }} 月
          </p>
          <p>
            {{ item.listing.source_name }} · 快照
            {{ item.listing.snapshot_date }} ·
            {{ statusLabels[item.verification.status] }} ·
            {{ displayTime(item.verification.checked_at) }} ·
            {{ freshnessLabels[item.verification.snapshot_freshness] }}
          </p>
          <p v-if="item.listing.external_source">
            来源查询 {{ displayTime(item.listing.external_source.queried_at) }}
            <a
              v-if="sourceUrl(item.listing.external_source.url)"
              :href="sourceUrl(item.listing.external_source.url)!"
              target="_blank"
              rel="noopener noreferrer"
              >查看来源</a
            >
          </p>
          <p v-if="item.listing.source_note">{{ item.listing.source_note }}</p>
          <p v-if="item.verification.quote_conflict" role="alert">
            报价冲突：已确认 {{ item.listing.monthly_rent_cny }} 元，来源
            {{ item.listing.external_source?.rent_from_cny }}–{{
              item.listing.external_source?.rent_to_cny
            }}
            元，请核对。
          </p>
          <template
            v-for="(conflict, field) in item.verification.field_conflicts"
            :key="field"
          >
            <p v-if="field !== 'monthly_rent_cny'" role="alert">
              {{ fieldLabels[field] || field }}冲突：来源
              {{ conflict.source_value }}，已确认
              {{ conflict.confirmed_value }}，请核对。
            </p>
          </template>
          <p v-if="item.reasons.length">{{ item.reasons.join('；') }}</p>
          <p v-if="state.comparing">
            已知月费用 {{ formatAmount(item.costs.monthly_known_total_cny) }} 元
            · 首月已知支出
            {{ formatAmount(item.costs.first_month_known_outlay_cny) }} 元 ·
            缺项：{{
              item.costs.unknown_fields
                .map((f) => feeLabels[f] || f)
                .join('、') || '无'
            }}
          </p>
          <p v-if="state.comparing">通勤：{{ commuteLabel(item) }}</p>
          <div class="candidate-actions">
            <button type="button" @click="edit(item)">确认字段</button>
            <button type="button" @click="deleting = item.listing.id">
              删除
            </button>
          </div>
          <div v-if="deleting === item.listing.id">
            <span>删除此候选及关联看房记录？</span>
            <button type="button" :disabled="state.saving" @click="remove">
              确认删除
            </button>
            <button type="button" @click="deleting = null">取消</button>
          </div>
        </article>
        <nav v-if="pages > 1" aria-label="候选分页" class="candidate-actions">
          <button
            :disabled="state.page <= 1"
            @click="controller.setPage(state.page - 1)"
          >
            上一页
          </button>
          <span>{{ state.page }} / {{ pages }}</span>
          <button
            :disabled="state.page >= pages"
            @click="controller.setPage(state.page + 1)"
          >
            下一页
          </button>
        </nav>
      </template>
    </div>
  </dialog>
</template>

<style scoped>
.candidate-dialog {
  width: min(760px, calc(100vw - 24px));
  max-height: min(88vh, 900px);
  padding: 0;
  border: 1px solid var(--border, #bbb);
  border-radius: 16px;
  color: var(--text, #222);
  background: var(--surface, #fff);
}
.candidate-dialog::backdrop {
  background: #0007;
}
.candidate-header,
.candidate-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.candidate-header {
  padding: 16px 20px;
  border-bottom: 1px solid #8885;
}
.candidate-header h2,
.candidate-card h3,
.candidate-form h3 {
  margin: 0;
}
.candidate-body {
  padding: 16px 20px;
  overflow: auto;
  max-height: 72vh;
}
.candidate-actions {
  justify-content: flex-start;
}
.candidate-card,
.candidate-form {
  border: 1px solid #8885;
  border-radius: 10px;
  padding: 12px;
  margin: 10px 0;
}
.candidate-card p,
.candidate-body > p {
  margin: 8px 0;
  overflow-wrap: anywhere;
}
.candidate-form label {
  display: grid;
  gap: 4px;
  margin: 8px 0;
}
.candidate-form-hint {
  margin: 6px 0 10px;
  font-size: 0.88em;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
.candidate-field-row {
  display: grid;
  gap: 4px;
  margin: 10px 0;
}
.candidate-field-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 12px;
}
.candidate-field-head > label:first-child {
  margin: 0;
  font-weight: 600;
}
.candidate-form .candidate-unknown-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  font-size: 0.9em;
  cursor: pointer;
}
.candidate-unknown-toggle input {
  width: 16px;
  height: 16px;
  margin: 0;
}
.candidate-required-note,
.candidate-field-note {
  font-size: 0.84em;
  line-height: 1.4;
  opacity: 0.85;
  overflow-wrap: anywhere;
}
.candidate-dialog button,
.candidate-form input[type='text'],
.candidate-form input:not([type]) {
  font: inherit;
  padding: 6px 10px;
  border: 1px solid #8887;
  border-radius: 6px;
  color: inherit;
  background: transparent;
}
@media (max-width: 640px) {
  .candidate-unknown-toggle,
  .candidate-dialog button {
    min-height: 36px;
  }
}
.candidate-dialog button:not(:disabled) {
  cursor: pointer;
}
.candidate-dialog button:disabled {
  opacity: 0.5;
}
</style>
