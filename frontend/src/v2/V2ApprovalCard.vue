<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  IMPORT_CONFIRMABLE_FIELDS,
  IMPORT_EXTRACTED_FIELDS,
  buildImportConfirmedFieldsPayload,
  createInitialImportDrafts,
  formatImportFieldValue,
  parseImportListingPreview,
  parseImportListingResult,
  parseSaveCandidatePreview,
  parseSaveCandidateResult,
  type ImportFieldDraft,
} from './listingApproval'
import { formatCurrency } from './toolDisplay'
import { showSlot, type ViewingSlot } from '../viewings'
import type {
  ApprovalDecisionOptions,
  ApprovalStatus,
  ApprovalView,
} from './types'

const props = defineProps<{
  card: ApprovalView
  actionable: boolean
  busy?: boolean
}>()

const emit = defineEmits<{
  decide: [
    id: string,
    decision: 'approve' | 'reject',
    options?: ApprovalDecisionOptions,
  ]
}>()

const statuses: Record<ApprovalStatus, string> = {
  pending: '待审批',
  executing: '执行中',
  completed: '已批准 · 已完成',
  failed: '执行失败',
  interrupted: '执行中断',
  rejected: '已拒绝',
  cancelled: '已取消',
}

const labels = {
  city: '城市',
  max_monthly_rent_cny: '月租上限',
  lease_months: '计划租期',
  destination_address: '通勤目的地',
  preferences_text: '偏好',
  content: '记忆内容',
  category: '记忆类型',
  pinned: '置顶',
  source_kind: '来源',
}

const categories = new Map([
  ['dealbreaker', '不可接受条件'],
  ['preference', '偏好'],
  ['decision', '决定'],
  ['fact', '事实'],
])

const isSaveExternal = computed(
  () => props.card.tool_name === 'save_external_candidate',
)
const isImportListing = computed(
  () => props.card.tool_name === 'import_listing',
)
const isManageViewing = computed(
  () => props.card.tool_name === 'manage_viewing',
)
const viewingPreview = computed(() => {
  const preview = props.card.preview
  if (
    !isManageViewing.value ||
    !preview ||
    typeof preview.operation_label !== 'string' ||
    typeof preview.listing_title !== 'string' ||
    typeof preview.time_impact !== 'string'
  ) {
    return null
  }
  const asSlot = (value: unknown): ViewingSlot | null => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return null
    const slot = value as Record<string, unknown>
    if (
      typeof slot.starts_at !== 'string' ||
      typeof slot.ends_at !== 'string' ||
      typeof slot.travel_buffer_minutes !== 'number'
    ) {
      return null
    }
    return {
      starts_at: slot.starts_at,
      ends_at: slot.ends_at,
      travel_buffer_minutes: slot.travel_buffer_minutes,
    }
  }
  return {
    operationLabel: preview.operation_label,
    listingTitle: preview.listing_title,
    appointmentId:
      typeof preview.appointment_id === 'string'
        ? preview.appointment_id
        : null,
    appointmentRevision:
      typeof preview.appointment_revision === 'number'
        ? preview.appointment_revision
        : null,
    availabilityStatusLabel:
      typeof preview.availability_status_label === 'string'
        ? preview.availability_status_label
        : '未提供房源状态',
    oldSlot: asSlot(preview.old_slot),
    newSlot: asSlot(preview.new_slot),
    buffer:
      typeof preview.travel_buffer_minutes === 'number'
        ? preview.travel_buffer_minutes
        : null,
    availabilityNote:
      typeof preview.availability_note === 'string'
        ? preview.availability_note
        : null,
    timeImpact: preview.time_impact,
  }
})

const savePreviewItems = computed(() =>
  isSaveExternal.value ? parseSaveCandidatePreview(props.card.preview) : [],
)
const saveResultView = computed(() =>
  isSaveExternal.value ? parseSaveCandidateResult(props.card.result) : null,
)
const selectedSnapshotIds = ref<string[]>([])

watch(
  () =>
    [
      props.card.id,
      props.card.tool_name,
      savePreviewItems.value.map((item) => item.snapshot_id).join(','),
    ] as const,
  () => {
    selectedSnapshotIds.value = savePreviewItems.value.map(
      (item) => item.snapshot_id,
    )
  },
  { immediate: true },
)

const importPreview = computed(() =>
  isImportListing.value ? parseImportListingPreview(props.card.preview) : null,
)
const importResult = computed(() =>
  isImportListing.value ? parseImportListingResult(props.card.result) : null,
)
const importDrafts = ref<ImportFieldDraft[]>([])
const importValidationError = ref('')

watch(
  () => [props.card.id, props.card.tool_name] as const,
  () => {
    importDrafts.value = isImportListing.value
      ? createInitialImportDrafts(importPreview.value?.extracted ?? null)
      : []
    importValidationError.value = ''
  },
  { immediate: true },
)

function format(key: string, value: unknown) {
  if (value === null || value === '') return '未设置'
  if (key === 'pinned' && typeof value === 'boolean') return value ? '是' : '否'
  if (key === 'category') return categories.get(String(value)) ?? '未知'
  if (key === 'source_kind')
    return value === 'agent' ? '助手' : value === 'user' ? '用户' : '未知'
  if (key === 'max_monthly_rent_cny' && typeof value === 'number')
    return value + ' 元/月'
  if (key === 'lease_months' && typeof value === 'number')
    return value + ' 个月'
  return typeof value === 'string' ? value : '未知'
}

function fields(value: unknown) {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

const rows = computed(() => {
  if (isSaveExternal.value || isImportListing.value) return []
  const before = fields(props.card.preview?.before)
  const after = fields(props.card.preview?.after)
  return Object.entries(labels)
    .filter(([key]) => Object.hasOwn(after, key))
    .map(([key, label]) => ({
      label,
      before:
        props.card.preview?.before === null ? '无' : format(key, before[key]),
      after: format(key, after[key]),
    }))
})

const headerStatusLabel = computed(() => {
  if (isSaveExternal.value && saveResultView.value) {
    if (saveResultView.value.outcome === 'partial_success') {
      return '已批准 · 部分成功'
    }
    if (
      saveResultView.value.outcome === 'failed' ||
      props.card.status === 'failed'
    ) {
      return '执行失败 · 零套成功'
    }
    if (
      saveResultView.value.outcome === 'success' &&
      saveResultView.value.narrowed
    ) {
      return '已批准 · 已按勾选保存'
    }
  }
  return statuses[props.card.status]
})

const interruptedNoticeMessage = computed(() => {
  if (props.card.status !== 'interrupted') return ''
  const raw = props.card.result?.message
  const base =
    typeof raw === 'string' && raw.trim() !== ''
      ? raw.trim()
      : '服务中断导致本项审批执行结果未确认；系统不会自动重放写入，请先核对工作区当前记录。'
  const replayNote = base.includes('不会自动重放')
    ? ''
    : ' 系统不会自动重放写入。'
  return `${base}${replayNote}`
})

const hasValidPreview = computed(() => {
  if (isSaveExternal.value) return savePreviewItems.value.length > 0
  if (isImportListing.value) return importPreview.value !== null
  if (isManageViewing.value) return viewingPreview.value !== null
  return rows.value.length > 0
})

const approveDisabled = computed(() => {
  if (!props.actionable || props.busy || !hasValidPreview.value) return true
  if (isSaveExternal.value && selectedSnapshotIds.value.length === 0) {
    return true
  }
  return false
})

function importFieldLabel(field: string): string {
  return (
    IMPORT_CONFIRMABLE_FIELDS.find((item) => item.field === field)?.label ??
    field
  )
}

function importFieldMeta(field: string) {
  return IMPORT_CONFIRMABLE_FIELDS.find((item) => item.field === field)
}

function onDraftInput(draft: ImportFieldDraft) {
  draft.confirmed = true
  importValidationError.value = ''
}

function handleApproveClick() {
  if (approveDisabled.value) return
  if (isSaveExternal.value) {
    if (selectedSnapshotIds.value.length === 0) return
    emit('decide', props.card.id, 'approve', {
      selected_snapshot_ids: [...selectedSnapshotIds.value],
    })
    return
  }
  if (isImportListing.value) {
    const built = buildImportConfirmedFieldsPayload(importDrafts.value)
    if (!built.ok) {
      importValidationError.value = built.error
      return
    }
    importValidationError.value = ''
    if (built.confirmedFields) {
      emit('decide', props.card.id, 'approve', {
        confirmed_fields: built.confirmedFields,
      })
    } else {
      emit('decide', props.card.id, 'approve')
    }
    return
  }
  emit('decide', props.card.id, 'approve')
}

function handleRejectClick() {
  if (!props.actionable || props.busy) return
  importValidationError.value = ''
  emit('decide', props.card.id, 'reject')
}

function saveResultStatusLabel(status: 'saved' | 'unauthorized' | 'failed') {
  switch (status) {
    case 'saved':
      return '已保存'
    case 'unauthorized':
      return '未授权'
    case 'failed':
      return '失败'
  }
}

function saveResultBadgeClass(status: 'saved' | 'unauthorized' | 'failed') {
  switch (status) {
    case 'saved':
      return 'badge-success'
    case 'unauthorized':
      return ''
    case 'failed':
      return 'badge-error'
  }
}
</script>

<template>
  <li
    class="v2-approval"
    :data-approval-id="card.id"
    :data-approval-tool="card.tool_name"
    :data-approval-status="card.status"
  >
    <header>
      <strong>{{ card.title }}</strong>
      <span role="status">{{ headerStatusLabel }}</span>
    </header>

    <template v-if="isSaveExternal">
      <div
        v-if="saveResultView && saveResultView.items.length > 0"
        class="v2-approval-section"
      >
        <p
          v-if="saveResultView.outcome === 'partial_success'"
          class="v2-approval-banner is-warning"
          role="status"
        >
          部分成功：已保存通过校验的房源，未通过项已按单套保存点回滚；本批后续原计划已跳过，助手将重新规划。
        </p>
        <p
          v-else-if="
            saveResultView.outcome === 'failed' || card.status === 'failed'
          "
          class="v2-approval-banner is-error"
          role="status"
        >
          零套成功：所选房源均未保存（已回滚），本批后续原计划已跳过，助手将重新规划。
        </p>
        <p
          v-else-if="saveResultView.narrowed"
          class="v2-approval-banner is-info"
          role="status"
        >
          已按缩小后的勾选范围保存，未勾选项记为未授权（不计失败），本批后续原计划已跳过。
        </p>

        <ul class="v2-save-result-list" aria-label="逐项保存结果">
          <li
            v-for="item in saveResultView.items"
            :key="item.snapshot_id"
            class="v2-save-result-item"
            :class="`is-${item.status}`"
          >
            <div class="v2-save-result-head">
              <strong>{{ item.title }}</strong>
              <div class="v2-chip-row">
                <span class="badge" :class="saveResultBadgeClass(item.status)">
                  {{ saveResultStatusLabel(item.status) }}
                </span>
                <span
                  v-if="item.rent_quote_conflict"
                  class="badge badge-warning"
                >
                  报价冲突
                </span>
              </div>
            </div>
            <p v-if="item.rent_quote_conflict" class="v2-save-item-note">
              已保留工作区确认月租，平台最新报价与确认值不一致，请核对。
            </p>
            <p v-if="item.reason" class="v2-save-item-note">
              {{ item.reason }}
            </p>
          </li>
        </ul>
      </div>

      <div v-else-if="savePreviewItems.length > 0" class="v2-approval-section">
        <p
          v-if="card.status === 'failed'"
          class="v2-approval-banner is-error"
          role="status"
        >
          整批保存事务已回滚，所有房源均未落库，请核对工作区候选列表。
        </p>
        <p class="v2-approval-hint">
          以下按本地搜索快照保存，未实时核验在租状态；可取消勾选以缩小本次保存范围。
        </p>
        <ul class="v2-save-preview-list" aria-label="待保存平台房源快照">
          <li
            v-for="item in savePreviewItems"
            :key="item.snapshot_id"
            class="v2-save-preview-item"
          >
            <div class="v2-save-preview-top">
              <label v-if="card.status === 'pending'" class="v2-save-check">
                <input
                  v-model="selectedSnapshotIds"
                  type="checkbox"
                  :value="item.snapshot_id"
                  :disabled="!actionable || busy"
                  :aria-label="`授权保存 ${item.title}`"
                />
                <strong>{{ item.title }}</strong>
              </label>
              <strong v-else>{{ item.title }}</strong>
              <span class="v2-save-price">
                {{
                  item.monthly_rent_cny !== null
                    ? `${formatCurrency(item.monthly_rent_cny)}/月`
                    : '月租未知'
                }}
              </span>
            </div>
            <div class="v2-save-preview-meta">
              <span v-if="item.city">{{ item.city }}</span>
              <span v-if="item.source_name">来源：{{ item.source_name }}</span>
              <span v-if="item.provider && item.reference">
                {{ item.provider }}:{{ item.reference }}
              </span>
              <span v-if="item.snapshot_date">
                快照日期：{{ item.snapshot_date }}
              </span>
              <span v-if="item.queried_at">
                查询时间：{{ item.queried_at }}
              </span>
              <span v-if="item.matched_keyword" class="v2-meta-chip">
                关键词：{{ item.matched_keyword }}
              </span>
              <a
                v-if="item.url"
                :href="item.url"
                target="_blank"
                rel="noopener noreferrer"
                class="v2-listing-link"
              >
                查看原链接
              </a>
            </div>
            <p class="v2-save-item-note">
              {{
                item.verification_note ||
                '按本地快照保存，未实时核验在租状态，联系前请先核实'
              }}
            </p>
          </li>
        </ul>
      </div>
      <p v-else>暂无变更预览，请重新同步后核对。</p>
    </template>

    <template v-else-if="isImportListing">
      <div v-if="importPreview" class="v2-approval-section">
        <div class="v2-import-layer">
          <h4>1. 来源原文</h4>
          <p class="v2-import-source-text">{{ importPreview.sourceText }}</p>
        </div>

        <div class="v2-import-layer">
          <h4>2. 模型提取字段</h4>
          <table>
            <thead>
              <tr>
                <th>字段</th>
                <th>提取值</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in IMPORT_EXTRACTED_FIELDS" :key="item.key">
                <th scope="row">{{ item.label }}</th>
                <td>
                  {{
                    formatImportFieldValue(
                      item.key,
                      importPreview.extracted[item.key],
                      '未提取',
                    )
                  }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="v2-import-layer">
          <h4>3. 明确确认字段</h4>
          <template v-if="card.status === 'pending'">
            <p class="v2-approval-hint">
              仅勾选并填写你明确核实过的字段才会作为字段确认提交；未勾选项保持仅模型提取值。
            </p>
            <ul class="v2-import-confirm-list">
              <li
                v-for="draft in importDrafts"
                :key="draft.field"
                class="v2-import-confirm-row"
              >
                <label class="v2-import-confirm-toggle">
                  <input
                    v-model="draft.confirmed"
                    type="checkbox"
                    :disabled="!actionable || busy"
                    @change="importValidationError = ''"
                  />
                  <span>{{ importFieldLabel(draft.field) }}</span>
                </label>
                <span class="v2-import-extracted-ref">
                  提取：{{
                    formatImportFieldValue(
                      draft.field,
                      importPreview.extracted[draft.field],
                      '未提取',
                    )
                  }}
                </span>
                <input
                  v-model="draft.rawValue"
                  type="text"
                  class="v2-import-input"
                  :inputmode="
                    importFieldMeta(draft.field)?.kind === 'text'
                      ? 'text'
                      : 'numeric'
                  "
                  :disabled="!actionable || busy"
                  :aria-label="`明确确认 ${importFieldLabel(draft.field)}`"
                  :placeholder="
                    importFieldMeta(draft.field)?.kind === 'non_negative_int'
                      ? '可填 0（留空不确认）'
                      : '留空不确认'
                  "
                  @input="onDraftInput(draft)"
                />
              </li>
            </ul>
            <p
              v-if="importValidationError"
              class="v2-approval-banner is-error"
              role="alert"
            >
              {{ importValidationError }}
            </p>
          </template>
          <template v-else-if="importResult">
            <table v-if="Object.keys(importResult.confirmedFields).length > 0">
              <thead>
                <tr>
                  <th>确认字段</th>
                  <th>来源/提取值</th>
                  <th>明确确认值</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="(entry, field) in importResult.confirmedFields"
                  :key="field"
                >
                  <th scope="row">{{ importFieldLabel(field) }}</th>
                  <td>
                    {{
                      formatImportFieldValue(
                        field,
                        entry.source_value,
                        '未提取',
                      )
                    }}
                  </td>
                  <td>
                    {{ formatImportFieldValue(field, entry.value, '未设置') }}
                  </td>
                </tr>
              </tbody>
            </table>
            <p v-else class="v2-approval-hint">
              本次未追加明确字段确认，已保留来源原文与模型提取值。
            </p>
          </template>
        </div>
      </div>
      <p v-else>暂无变更预览，请重新同步后核对。</p>
    </template>

    <template v-else-if="isManageViewing">
      <div v-if="viewingPreview" class="v2-approval-section">
        <p>
          {{ viewingPreview.operationLabel }}《{{
            viewingPreview.listingTitle
          }}》的看房预约
        </p>
        <p v-if="viewingPreview.appointmentId">
          原预约 {{ viewingPreview.appointmentId }} · 修订版本
          {{ viewingPreview.appointmentRevision ?? '未知' }}
        </p>
        <p>房源状态：{{ viewingPreview.availabilityStatusLabel }}</p>
        <dl class="v2-viewing-approval-details">
          <template v-if="viewingPreview.oldSlot">
            <dt>原时段</dt>
            <dd>{{ showSlot(viewingPreview.oldSlot) }}</dd>
          </template>
          <template v-if="viewingPreview.newSlot">
            <dt>新时段</dt>
            <dd>{{ showSlot(viewingPreview.newSlot) }}</dd>
          </template>
          <dt>路程缓冲</dt>
          <dd>
            {{
              viewingPreview.buffer === null
                ? '沿用原预约'
                : `${viewingPreview.buffer} 分钟`
            }}
          </dd>
        </dl>
        <p
          v-if="viewingPreview.availabilityNote"
          class="v2-approval-banner is-warning"
        >
          {{ viewingPreview.availabilityNote }}
        </p>
        <p class="v2-approval-hint">{{ viewingPreview.timeImpact }}</p>
        <p v-if="card.status === 'failed'" class="v2-approval-banner is-error">
          当前预约没有按本提案变更。助手将基于最新日程继续检查原请求中的其他事项。
        </p>
      </div>
      <p v-else>暂无预约变更预览，请重新同步后核对。</p>
    </template>

    <template v-else>
      <table v-if="rows.length">
        <thead>
          <tr>
            <th>项目</th>
            <th>变更前</th>
            <th>拟变更为</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in rows" :key="row.label">
            <th scope="row">{{ row.label }}</th>
            <td>{{ row.before }}</td>
            <td>{{ row.after }}</td>
          </tr>
        </tbody>
      </table>
      <p v-else>暂无变更预览，请重新同步后核对。</p>
    </template>

    <template v-if="card.status === 'pending'">
      <p>仅批准本项，执行成功后生效。文字回复不能代替审批。</p>
      <p
        v-if="isSaveExternal && selectedSnapshotIds.length === 0"
        class="v2-approval-banner is-warning"
        role="status"
      >
        请至少勾选 1 套房源后再批准，或点击「拒绝」。
      </p>
      <footer>
        <button
          type="button"
          class="secondary"
          :disabled="!actionable || busy"
          @click="handleRejectClick"
        >
          拒绝
        </button>
        <button
          type="button"
          :disabled="approveDisabled"
          @click="handleApproveClick"
        >
          {{
            isSaveExternal
              ? `批准保存（${selectedSnapshotIds.length} 套）`
              : '批准本项'
          }}
        </button>
      </footer>
      <small v-if="busy" role="status">正在提交决定…</small>
    </template>
    <p v-else-if="card.status === 'failed'">
      请核对工作区当前记录，拟变更内容不代表执行结果。
    </p>
    <p
      v-else-if="card.status === 'interrupted'"
      class="v2-approval-banner is-warning v2-approval-interrupted-banner"
      role="alert"
      data-approval-interrupted-notice="true"
    >
      {{ interruptedNoticeMessage }} 拟变更内容不代表执行结果，请核对工作区。
    </p>
  </li>
</template>

<style scoped>
.v2-approval {
  min-width: 0;
  overflow-wrap: anywhere;
  border: 1px solid var(--border);
  background: var(--surface);
  padding: clamp(0.75rem, 3vw, 1.2rem);
  border-radius: var(--radius-control);
  font-size: 0.9rem;
}
.v2-approval[data-approval-status='pending'],
.v2-approval[data-approval-status='interrupted'] {
  border-color: var(--warning-border);
}
.v2-approval-interrupted-banner {
  margin-top: 0.7rem;
}
.v2-viewing-approval-details {
  display: grid;
  grid-template-columns: minmax(6rem, 0.35fr) minmax(0, 1fr);
  gap: 0.35rem 0.7rem;
  margin: 0.75rem 0;
}
.v2-viewing-approval-details dt {
  color: var(--secondary);
}
.v2-viewing-approval-details dd {
  margin: 0;
}
header,
footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  flex-wrap: wrap;
}
header span,
p,
small {
  color: var(--secondary);
  font-size: 0.82rem;
}
table {
  table-layout: fixed;
  width: 100%;
  border-collapse: collapse;
  margin-top: 0.7rem;
  text-align: left;
}
th,
td {
  vertical-align: top;
  padding: 0.45rem 0.2rem;
  border-top: 1px solid var(--border);
  white-space: pre-wrap;
}
th {
  font-size: 0.82rem;
  color: var(--secondary);
}
th:first-child {
  width: 28%;
}
footer {
  justify-content: flex-end;
  margin-top: 0.7rem;
}
button {
  min-height: 44px;
}
.v2-approval-section {
  display: grid;
  gap: 0.65rem;
  margin-top: 0.65rem;
}
.v2-approval-hint {
  margin: 0;
}
.v2-approval-banner {
  margin: 0;
  padding: 0.48rem 0.68rem;
  border-radius: 10px;
  border: 1px solid var(--border);
  font-size: 0.8rem;
  line-height: 1.45;
}
.v2-approval-banner.is-warning {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}
.v2-approval-banner.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}
.v2-approval-banner.is-info {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}
.v2-save-preview-list,
.v2-save-result-list,
.v2-import-confirm-list {
  display: grid;
  gap: 0.5rem;
  margin: 0;
  padding: 0;
  list-style: none;
}
.v2-save-preview-item,
.v2-save-result-item,
.v2-import-layer {
  display: grid;
  gap: 0.32rem;
  padding: 0.58rem 0.72rem;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--canvas);
  min-width: 0;
}
.v2-save-result-item.is-saved {
  border-color: var(--success-border);
}
.v2-save-result-item.is-failed {
  border-color: var(--error-border);
}
.v2-save-preview-top,
.v2-save-result-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem 0.6rem;
}
.v2-save-check {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  min-height: 36px;
  cursor: pointer;
}
.v2-save-price {
  font-weight: 650;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.v2-save-preview-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.25rem 0.6rem;
  font-size: 0.76rem;
  color: var(--secondary);
}
.v2-save-item-note {
  margin: 0;
  font-size: 0.76rem;
  color: var(--secondary);
}
.v2-import-layer h4 {
  margin: 0;
  font-size: 0.84rem;
  color: var(--ink);
}
.v2-import-source-text {
  margin: 0;
  white-space: pre-wrap;
  color: var(--ink);
}
.v2-import-confirm-row {
  display: grid;
  grid-template-columns: minmax(6.5rem, auto) minmax(6rem, auto) minmax(0, 1fr);
  align-items: center;
  gap: 0.45rem 0.6rem;
  padding: 0.35rem 0;
  border-top: 1px solid var(--border);
}
.v2-import-confirm-toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  min-height: 36px;
  font-size: 0.82rem;
  cursor: pointer;
}
.v2-import-extracted-ref {
  font-size: 0.76rem;
  color: var(--secondary);
}
.v2-import-input {
  width: 100%;
  min-width: 0;
  min-height: 38px;
  box-sizing: border-box;
}
@media (max-width: 520px) {
  button {
    flex: 1;
  }
  td {
    font-size: 0.82rem;
  }
  .v2-import-confirm-row {
    grid-template-columns: minmax(0, 1fr);
  }
  .v2-save-check,
  .v2-import-confirm-toggle {
    min-height: 44px;
  }
  .v2-import-input {
    min-height: 44px;
  }
}
</style>
