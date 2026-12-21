<script setup lang="ts">
import {
  AlertTriangle,
  ExternalLink,
  MapPin,
  ShieldAlert,
} from 'lucide-vue-next'
import { computed, ref, watch } from 'vue'
import {
  MAX_BATCH_SAVE_ITEMS,
  selectPlatformSaveSnapshots,
} from './listingApproval'
import {
  formatAvailabilityLabel,
  formatCacheStatusLabel,
  formatCheapestScopeSuffix,
  formatCommuteSummary,
  formatCurrency,
  formatDisplayScopeLabel,
  formatDistrictSearchMode,
  formatEmptyReason,
  formatExclusionSummary,
  formatFieldLabel,
  formatLocationStatusLabel,
  formatSearchStatsNote,
  formatSortByLabel,
  formatSourceKindLabel,
  formatSourceStateLabel,
  formatStatsScopeLabel,
  formatVerificationLabel,
  isQueryPageStatsScope,
} from './toolDisplay'
import type { SearchListingItem, SearchResultView } from './types'

const props = defineProps<{
  result: SearchResultView
  sessionId?: string | null
  historyGeneration?: number
  canInitiateSave?: boolean
  saving?: boolean
}>()

const emit = defineEmits<{
  initiateSave: [
    payload: {
      sessionId: string
      historyGeneration: number
      result: SearchResultView
      snapshotIds: string[]
    },
  ]
}>()

const selectedSnapshotIds = ref<string[]>([])
const selectionError = ref('')

watch(
  [() => props.sessionId, () => props.historyGeneration, () => props.result],
  () => {
    selectedSnapshotIds.value = []
    selectionError.value = ''
  },
)

const hasSelectablePlatformItems = computed(
  () =>
    props.result.scope === 'platform' &&
    [...props.result.matches, ...props.result.pendingConfirmation].some(
      (item) => Boolean(item.snapshot_id),
    ),
)

function isItemDisabled(snapshotId: string): boolean {
  if (!props.canInitiateSave || props.saving) return true
  if (selectedSnapshotIds.value.includes(snapshotId)) return false
  return selectedSnapshotIds.value.length >= MAX_BATCH_SAVE_ITEMS
}

function clearSelection() {
  selectedSnapshotIds.value = []
  selectionError.value = ''
}

function handleInitiateSave() {
  selectionError.value = ''
  const targetSessionId = props.sessionId ?? null
  const targetGen = props.historyGeneration ?? 0
  const checked = selectPlatformSaveSnapshots(
    props.result,
    selectedSnapshotIds.value,
    {
      activeSessionId: targetSessionId,
      cardSessionId: targetSessionId,
      activeHistoryGeneration: targetGen,
      cardHistoryGeneration: targetGen,
    },
  )
  if (!checked.ok) {
    selectionError.value = checked.error
    return
  }
  emit('initiateSave', {
    sessionId: targetSessionId!,
    historyGeneration: targetGen,
    result: props.result,
    snapshotIds: checked.snapshotIds,
  })
  selectedSnapshotIds.value = []
}

const cacheLabel = computed(() =>
  formatCacheStatusLabel(props.result.cache_status),
)

const longTermBaseline = computed(() => {
  const lt = props.result.applied_criteria.long_term
  const parts: string[] = []
  if (lt.city) parts.push(lt.city)
  if (lt.max_monthly_rent_cny !== null) {
    parts.push(`≤${formatCurrency(lt.max_monthly_rent_cny)}/月`)
  }
  if (lt.lease_months !== null) parts.push(`计划 ${lt.lease_months} 个月`)
  if (lt.destination_address) parts.push(`目的地：${lt.destination_address}`)
  return parts.join(' · ')
})

const temporaryOverrideChips = computed(() => {
  const ov = props.result.applied_criteria.temporary_overrides
  const eff = props.result.applied_criteria.effective
  const chips: string[] = []
  if (ov.city) chips.push(`临时城市：${ov.city}`)
  if (ov.max_monthly_rent_cny !== undefined) {
    chips.push(`临时预算：≤${formatCurrency(ov.max_monthly_rent_cny)}/月`)
  }
  if (ov.lease_months !== undefined) {
    chips.push(`临时租期：${ov.lease_months} 个月`)
  }
  if (ov.district) chips.push(`限定行政区：${ov.district}`)
  if (ov.district_max_rent_overrides) {
    for (const [district, rent] of Object.entries(
      ov.district_max_rent_overrides,
    )) {
      chips.push(`${district}临时放宽：≤${formatCurrency(rent)}/月`)
    }
  }
  if (ov.exclude_ids && ov.exclude_ids.length > 0) {
    chips.push(`仅本次排除：${ov.exclude_ids.join('、')}`)
  }
  if ('destination_address' in ov) {
    chips.push(`临时目的地：${ov.destination_address || '已清空'}`)
  }
  if (eff.keyword) chips.push(`关键词：${eff.keyword}`)
  return chips
})

const sortLabel = computed(() =>
  formatSortByLabel(props.result.applied_criteria.effective.sort_by),
)

const districtMetaSummary = computed(() => {
  const meta = props.result.district_search
  if (!meta) return ''
  const parts: string[] = []
  const modeLabel = formatDistrictSearchMode(meta.mode)
  if (modeLabel) parts.push(modeLabel)
  if (meta.company_district) parts.push(`参考区：${meta.company_district}`)
  if (meta.effective_districts.length > 0) {
    parts.push(`覆盖区：${meta.effective_districts.join('、')}`)
  }
  if (meta.used_city_fallback) parts.push('已回退全城查询')
  return parts.join(' · ')
})

const isPlatformQueryPage = computed(() =>
  isQueryPageStatsScope(props.result.stats.stats_scope),
)

const statsScopeLabel = computed(() =>
  formatStatsScopeLabel(props.result.stats.stats_scope),
)

const displayScopeLabel = computed(() =>
  formatDisplayScopeLabel(props.result.stats.display_scope),
)

const scannedCountLabel = computed(() => {
  const count = props.result.stats.total_candidates_scanned
  switch (props.result.stats.stats_scope) {
    case 'partial_source':
      return `已返回 ${count} 套（局部来源）`
    case 'query_page':
      return `本页已返回 ${count} 套`
    case 'partial_query_page':
      return `本页已返回 ${count} 套（部分来源）`
    default:
      return `已扫描 ${count} 套`
  }
})

const hasMoreLabel = computed(() => {
  if (!props.result.stats.has_more) return ''
  return isPlatformQueryPage.value ? ' · 本地展示已截取' : ' · 还有更多页'
})

const statsNote = computed(() => formatSearchStatsNote(props.result.stats))

const cheapestQualifiedLabel = computed(() => {
  const scope =
    props.result.stats.cheapest_qualified?.stats_scope ??
    props.result.stats.stats_scope
  return `合格最低月租（${formatCheapestScopeSuffix(scope)}）`
})

const cheapestPendingLabel = computed(() => {
  const scope =
    props.result.stats.cheapest_pending?.stats_scope ??
    props.result.stats.stats_scope
  return `待补全最低月租（${formatCheapestScopeSuffix(scope)}，不计入合格）`
})

const excludedSummaryText = computed(() =>
  formatExclusionSummary(props.result.excluded),
)

function sectionCountLabel(total: number): string {
  if (isPlatformQueryPage.value) return `本页 ${total} 套`
  if (props.result.stats.stats_scope === 'partial_source') {
    return `已返回 ${total} 套`
  }
  return `${total} 套`
}

function sectionSliceSubtitle(shown: number, total: number): string {
  if (shown >= total) return ''
  if (props.result.stats.display_scope === 'query_page_slice') {
    return `本页已返回 ${total} 套，当前截取展示 ${shown} 套`
  }
  if (props.result.stats.display_scope === 'page') {
    return `共 ${total} 套，本页展示 ${shown} / ${total} 套`
  }
  return `当前展示 ${shown} / ${total} 套`
}

const sections = computed(() => {
  const list: Array<{
    key: 'matches' | 'pending'
    title: string
    subtitle: string
    items: SearchListingItem[]
  }> = []
  if (props.result.matches.length > 0) {
    const total = props.result.stats.matched_count
    const shown = props.result.stats.matched_returned_count
    list.push({
      key: 'matches',
      title: `合格候选（${sectionCountLabel(total)}）`,
      subtitle: sectionSliceSubtitle(shown, total),
      items: props.result.matches,
    })
  }
  if (props.result.pendingConfirmation.length > 0) {
    const total = props.result.stats.pending_count
    const shown = props.result.stats.pending_returned_count
    list.push({
      key: 'pending',
      title: `待补全候选（${sectionCountLabel(total)}）`,
      subtitle:
        sectionSliceSubtitle(shown, total) ||
        '缺少必需字段，暂不计入合格最低价',
      items: props.result.pendingConfirmation,
    })
  }
  return list
})

function sourceBadgeClass(status: string): string {
  if (status === 'ok') return 'badge-success'
  if (status === 'auth_required' || status === 'verification_required') {
    return 'badge-warning'
  }
  return 'badge-error'
}

function verificationBadgeClass(item: SearchListingItem): string {
  if (
    item.availability_status === 'off_market' ||
    item.verification_status === 'off_market'
  ) {
    return 'badge-error'
  }
  if (
    item.rent_quote_conflict ||
    item.needs_verification ||
    item.snapshot_fallback ||
    item.source_kind === 'demo'
  ) {
    return 'badge-warning'
  }
  return 'badge-success'
}

function formatMissingFields(fields: readonly string[]): string {
  return fields.map((field) => formatFieldLabel(field)).join('、')
}
</script>

<template>
  <div class="v2-search-card" :data-search-scope="result.scope">
    <div class="v2-search-head">
      <div class="v2-search-head-badges">
        <span
          class="badge"
          :class="
            result.scope === 'platform' ? 'v2-badge-brand' : 'badge-success'
          "
        >
          {{ result.source_label }}
        </span>
        <span v-if="cacheLabel" class="v2-meta-chip">{{ cacheLabel }}</span>
        <span v-if="result.partial" class="badge badge-warning">
          <AlertTriangle :size="12" aria-hidden="true" />
          部分来源结果
        </span>
      </div>
      <p v-if="result.summary" class="v2-search-summary">
        {{ result.summary }}
      </p>
    </div>

    <div
      v-if="longTermBaseline || temporaryOverrideChips.length > 0"
      class="v2-criteria-box"
    >
      <div v-if="longTermBaseline" class="v2-criteria-line">
        <span class="v2-criteria-label">长期条件基线：</span>
        <span>{{ longTermBaseline }}</span>
        <span v-if="sortLabel" class="v2-meta-chip">{{ sortLabel }}</span>
      </div>
      <div
        v-if="temporaryOverrideChips.length > 0"
        class="v2-criteria-overrides"
      >
        <span class="v2-criteria-label is-temp">
          本次临时条件（不改写工作区长期条件）：
        </span>
        <div class="v2-chip-row">
          <span
            v-for="chip in temporaryOverrideChips"
            :key="chip"
            class="v2-override-chip"
          >
            {{ chip }}
          </span>
        </div>
      </div>
      <div v-if="districtMetaSummary" class="v2-criteria-line">
        <span class="v2-criteria-label">区位策略：</span>
        <span>{{ districtMetaSummary }}</span>
      </div>
    </div>

    <div
      v-if="result.source_statuses.length > 0"
      class="v2-source-status-list"
      aria-label="各来源查询状态"
    >
      <div
        v-for="src in result.source_statuses"
        :key="src.provider"
        class="v2-source-chip"
        :class="`is-${src.status}`"
      >
        <span class="v2-source-chip-label">{{ src.label }}</span>
        <span class="badge" :class="sourceBadgeClass(src.status)">
          {{ formatSourceStateLabel(src.status) }}
        </span>
        <span v-if="src.status === 'ok'" class="v2-source-chip-meta">
          {{ src.count }} 套
        </span>
        <span
          v-if="formatCacheStatusLabel(src.cache_status)"
          class="v2-source-chip-meta"
        >
          {{ formatCacheStatusLabel(src.cache_status) }}
        </span>
        <span v-if="src.stale" class="badge badge-warning">缓存待刷新</span>
        <span v-if="src.revalidating" class="v2-source-chip-meta">刷新中</span>
        <span v-if="src.message" class="v2-source-chip-msg">
          {{ src.message }}
        </span>
      </div>
    </div>

    <div
      v-if="result.partial_failures.length > 0"
      class="v2-warning-list"
      role="note"
      aria-label="部分来源失效提示"
    >
      <div
        v-for="(failure, fIdx) in result.partial_failures"
        :key="`${failure.code}-${fIdx}`"
        class="v2-warning-line"
      >
        <AlertTriangle :size="13" aria-hidden="true" />
        <span>
          部分来源查询异常（{{ failure.code }}）：{{ failure.reason }}
        </span>
      </div>
    </div>

    <div class="v2-stats-box">
      <div class="v2-stats-row">
        <span class="v2-meta-chip">
          {{ scannedCountLabel }}
        </span>
        <span class="v2-meta-chip is-success">
          合格 {{ result.stats.matched_count }} 套
        </span>
        <span class="v2-meta-chip is-warning">
          待补全 {{ result.stats.pending_count }} 套
        </span>
        <span class="v2-meta-chip">
          排除 {{ result.stats.excluded_count }} 套
        </span>
        <span
          class="badge"
          :class="
            result.stats.stats_scope !== 'full_source' ? 'badge-warning' : ''
          "
        >
          {{ statsScopeLabel }}
        </span>
        <span
          class="badge"
          :class="result.stats.display_scope !== 'all' ? 'badge-warning' : ''"
        >
          {{ displayScopeLabel }}
        </span>
        <span class="v2-meta-chip">
          第 {{ result.stats.page }} 页 · 每页 {{ result.stats.page_size }} 套
          <template v-if="hasMoreLabel">{{ hasMoreLabel }}</template>
        </span>
      </div>
      <p v-if="statsNote" class="v2-stats-note">
        {{ statsNote }}
      </p>

      <div class="v2-cheapest-grid">
        <div class="v2-cheapest-item">
          <span class="v2-cheapest-label">{{ cheapestQualifiedLabel }}</span>
          <template v-if="result.stats.cheapest_qualified">
            <strong class="v2-cheapest-price">
              {{
                formatCurrency(
                  result.stats.cheapest_qualified.monthly_rent_cny,
                )
              }}/月
            </strong>
            <span class="v2-cheapest-meta">
              {{ result.stats.cheapest_qualified.title }} ·
              {{ result.stats.cheapest_qualified.id }}
              <template v-if="result.stats.cheapest_qualified.snapshot_date">
                · 快照 {{ result.stats.cheapest_qualified.snapshot_date }}
              </template>
            </span>
          </template>
          <span v-else class="v2-cheapest-empty">暂无合格最低价</span>
        </div>

        <div class="v2-cheapest-item is-pending">
          <span class="v2-cheapest-label">{{ cheapestPendingLabel }}</span>
          <template v-if="result.stats.cheapest_pending">
            <strong class="v2-cheapest-price">
              {{
                formatCurrency(result.stats.cheapest_pending.monthly_rent_cny)
              }}/月
            </strong>
            <span class="v2-cheapest-meta">
              {{ result.stats.cheapest_pending.title }} ·
              {{ result.stats.cheapest_pending.id }}
              <template
                v-if="result.stats.cheapest_pending.missing_fields.length > 0"
              >
                · 缺
                {{
                  formatMissingFields(
                    result.stats.cheapest_pending.missing_fields,
                  )
                }}
              </template>
            </span>
          </template>
          <span v-else class="v2-cheapest-empty">无待补全候选</span>
        </div>
      </div>
    </div>

    <div v-if="result.warnings.length > 0" class="v2-warning-list" role="note">
      <div
        v-for="warning in result.warnings"
        :key="warning"
        class="v2-warning-line"
      >
        <AlertTriangle :size="13" aria-hidden="true" />
        <span>{{ warning }}</span>
      </div>
    </div>

    <div v-if="result.matches.length === 0" class="v2-empty-reason-box">
      <strong>当前无合格房源</strong>
      <span>{{ formatEmptyReason(result.empty_reason) }}</span>
    </div>

    <section
      v-for="section in sections"
      :key="section.key"
      class="v2-listing-section"
    >
      <div class="v2-listing-section-head">
        <h4>{{ section.title }}</h4>
        <span v-if="section.subtitle" class="v2-listing-section-sub">
          {{ section.subtitle }}
        </span>
      </div>

      <ul class="v2-listing-list">
        <li
          v-for="item in section.items"
          :key="`${section.key}-${item.id}`"
          class="v2-listing-card"
          :class="{
            'is-pending': section.key === 'pending',
            'is-warning':
              item.rent_quote_conflict || item.dealbreaker_conflicts.length > 0,
          }"
          :data-listing-id="item.id"
        >
          <div class="v2-listing-top">
            <label
              v-if="result.scope === 'platform' && item.snapshot_id"
              class="v2-listing-select"
            >
              <input
                v-model="selectedSnapshotIds"
                type="checkbox"
                :value="item.snapshot_id"
                :disabled="isItemDisabled(item.snapshot_id)"
                :aria-label="`选择保存 ${item.title}`"
                @change="selectionError = ''"
              />
              <span>加入保存</span>
            </label>
            <div class="v2-listing-title-group">
              <strong class="v2-listing-title">{{ item.title }}</strong>
              <div class="v2-chip-row">
                <span class="v2-id-chip">{{ item.id }}</span>
                <span v-if="item.provider && item.reference" class="v2-id-chip">
                  {{ item.provider }}:{{ item.reference }}
                </span>
              </div>
            </div>
            <div class="v2-listing-price-box">
              <strong class="v2-listing-price">
                {{ formatCurrency(item.monthly_rent_cny) }}/月
              </strong>
              <span v-if="item.rent_range" class="v2-listing-rent-range">
                区间 {{ formatCurrency(item.rent_range[0]) }}–{{
                  formatCurrency(item.rent_range[1])
                }}
              </span>
            </div>
          </div>

          <div class="v2-listing-specs">
            <span v-if="item.district">{{ item.district }}</span>
            <span v-if="item.layout">{{ item.layout }}</span>
            <span v-if="item.area_sqm !== null">{{ item.area_sqm }}㎡</span>
            <span v-if="item.floor">{{ item.floor }}</span>
            <span>
              {{
                item.min_lease_months !== null
                  ? `最短租期 ${item.min_lease_months} 个月`
                  : '最短租期未知'
              }}
            </span>
          </div>

          <div class="v2-chip-row">
            <span
              class="badge"
              :class="item.source_kind === 'demo' ? 'badge-warning' : ''"
            >
              {{ formatSourceKindLabel(item.source_kind) }}
              <template v-if="item.source_name">
                · {{ item.source_name }}
              </template>
            </span>
            <span
              class="badge"
              :class="
                item.availability_status === 'off_market'
                  ? 'badge-error'
                  : item.availability_status === 'available'
                    ? 'badge-success'
                    : ''
              "
            >
              {{ formatAvailabilityLabel(item.availability_status) }}
            </span>
            <span class="badge" :class="verificationBadgeClass(item)">
              {{ formatVerificationLabel(item.verification_status) }}
            </span>
            <span v-if="item.rent_quote_conflict" class="badge badge-warning">
              报价冲突
            </span>
            <span
              v-if="item.dealbreaker_conflicts.length > 0"
              class="badge badge-error"
            >
              <ShieldAlert :size="12" aria-hidden="true" />
              雷区冲突
            </span>
            <span
              v-if="item.missing_fields.length > 0"
              class="badge badge-warning"
            >
              待补全：{{ formatMissingFields(item.missing_fields) }}
            </span>
            <span
              v-if="item.confirmed_fields.length > 0"
              class="badge badge-success"
            >
              已确认：{{ formatMissingFields(item.confirmed_fields) }}
            </span>
          </div>

          <p
            v-if="item.verification_note"
            class="v2-listing-alert"
            :class="{ 'is-error': item.availability_status === 'off_market' }"
          >
            {{ item.verification_note }}
          </p>
          <p
            v-if="item.dealbreaker_conflicts.length > 0"
            class="v2-listing-alert is-error"
          >
            命中硬性雷区：{{ item.dealbreaker_conflicts.join('；') }}
          </p>
          <p v-if="item.source_note" class="v2-listing-note">
            来源说明：{{ item.source_note }}
          </p>

          <div v-if="item.known_costs" class="v2-listing-detail-line">
            <span>
              已知费用口径：月度已知总计
              {{ formatCurrency(item.known_costs.monthly_known_total_cny) }} ·
              首月已知支出
              {{
                formatCurrency(item.known_costs.first_month_known_outlay_cny)
              }}
            </span>
            <span
              v-if="item.known_costs.unknown_fields.length > 0"
              class="v2-listing-missing"
            >
              缺失费用项：{{
                formatMissingFields(item.known_costs.unknown_fields)
              }}（未按零估算）
            </span>
            <span v-else class="v2-listing-ok">费用项齐全</span>
          </div>

          <div class="v2-listing-detail-line">
            <span class="v2-listing-loc">
              <MapPin :size="12" aria-hidden="true" />
              {{ formatLocationStatusLabel(item.location_status) }}
            </span>
            <span>通勤：{{ formatCommuteSummary(item.commute) }}</span>
          </div>

          <div class="v2-listing-foot">
            <span v-if="item.snapshot_date">
              快照日期：{{ item.snapshot_date }}
            </span>
            <span v-if="item.queried_at">查询时间：{{ item.queried_at }}</span>
            <a
              v-if="item.url"
              :href="item.url"
              target="_blank"
              rel="noopener noreferrer"
              class="v2-listing-link"
            >
              <span>查看原链接</span>
              <ExternalLink :size="12" aria-hidden="true" />
            </a>
          </div>
        </li>
      </ul>
    </section>

    <div
      v-if="hasSelectablePlatformItems"
      class="v2-platform-save-bar"
      data-platform-save-bar="true"
      role="region"
      aria-label="批量保存平台房源操作"
    >
      <div class="v2-platform-save-meta">
        <strong>
          已勾选 {{ selectedSnapshotIds.length }} /
          {{ MAX_BATCH_SAVE_ITEMS }} 套
        </strong>
        <span
          >可在合格与待补全候选中勾选 1～6 套，在当前会话发起保存审批。</span
        >
        <span
          v-if="selectionError"
          class="v2-listing-alert is-error"
          role="alert"
        >
          {{ selectionError }}
        </span>
      </div>
      <div class="v2-platform-save-actions">
        <button
          v-if="selectedSnapshotIds.length > 0"
          type="button"
          class="secondary v2-platform-save-clear"
          :disabled="Boolean(saving)"
          @click="clearSelection"
        >
          清空
        </button>
        <button
          type="button"
          class="v2-platform-save-btn"
          :disabled="
            selectedSnapshotIds.length === 0 ||
            selectedSnapshotIds.length > MAX_BATCH_SAVE_ITEMS ||
            !canInitiateSave ||
            Boolean(saving)
          "
          @click="handleInitiateSave"
        >
          {{
            saving
              ? '正在发起…'
              : `发起保存（${selectedSnapshotIds.length} 套）`
          }}
        </button>
      </div>
    </div>

    <details
      v-if="result.excluded.length > 0"
      class="v2-excluded-details"
      :data-excluded-count="result.excluded.length"
    >
      <summary>
        <span>已排除房源（{{ result.stats.excluded_count }} 套）</span>
        <span v-if="excludedSummaryText" class="v2-excluded-summary">
          {{ excludedSummaryText }}
        </span>
      </summary>
      <ul class="v2-listing-list v2-excluded-list">
        <li
          v-for="item in result.excluded"
          :key="`excl-${item.id}`"
          class="v2-listing-card is-excluded"
          :data-listing-id="item.id"
        >
          <div class="v2-listing-top">
            <div class="v2-listing-title-group">
              <strong class="v2-listing-title">{{ item.title }}</strong>
              <div class="v2-chip-row">
                <span class="v2-id-chip">{{ item.id }}</span>
                <span v-if="item.provider && item.reference" class="v2-id-chip">
                  {{ item.provider }}:{{ item.reference }}
                </span>
              </div>
            </div>
            <strong class="v2-listing-price">
              {{ formatCurrency(item.monthly_rent_cny) }}/月
            </strong>
          </div>

          <div class="v2-chip-row">
            <span
              v-for="(reason, rIdx) in item.exclusion_reasons"
              :key="`${reason.code}-${rIdx}`"
              class="badge badge-warning"
            >
              {{ reason.label }}
            </span>
            <span v-if="item.snapshot_date" class="v2-meta-chip">
              快照 {{ item.snapshot_date }}
            </span>
          </div>

          <p
            v-for="(reason, rIdx) in item.exclusion_reasons"
            :key="`detail-${reason.code}-${rIdx}`"
            class="v2-listing-note"
          >
            {{ reason.detail }}
          </p>
        </li>
      </ul>
    </details>
  </div>
</template>
