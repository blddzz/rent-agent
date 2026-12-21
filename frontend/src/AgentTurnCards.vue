<script setup lang="ts">
import {
  AlertTriangle,
  BookOpen,
  CalendarClock,
  CalendarPlus,
  Check,
  CheckCircle2,
  Compass,
  ExternalLink,
  FileSearch,
  FileText,
  Heart,
  Loader2,
  Map as MapIcon,
  MapPin,
  Navigation,
  Plug,
  SlidersHorizontal,
  TrainFront,
} from 'lucide-vue-next'
import { computed, ref } from 'vue'
import ListingPhoto from './ListingPhoto.vue'
import {
  chineseOrdinals,
  extractCitations,
  extractCompareItems,
  extractEffectiveCriteria,
  extractExternalMatches,
  extractListingPreview,
  extractMapContext,
  extractPendingAction,
  extractPreferencesUpdate,
  extractSearchResult,
  extractViewingDraft,
  formatCriteriaTags,
  type AgentSession,
  type ExternalMatchCardItem,
  type TraceCitation,
  type TraceCompareItem,
  type TraceExternalSearchResult,
  type Turn,
} from './agent'
import {
  buildDistrictSearchBanner,
  formatListingProximityBadge,
  formatMatchTierBadge,
  resolveSaveMatchedKeyword,
  type ListingProximityBadge,
  type TierBadge,
} from './districtSearchDisplay'
import { ApiError } from './http'
import {
  UNLIMITED_BUDGET_CNY,
  createListing,
  displayRent,
  externalReferenceKey,
  formatAmount,
  isSafeHttpUrl,
  type Listing,
  saveExternalListing,
  type AuthProvider,
  type MapListingPoint,
  type MapResolveResult,
  type SourceStatus,
} from './listings'
import { showSlot } from './viewings'

const props = defineProps<{
  turn: Turn
  pending: AgentSession['pending']
  isLatestPendingTurn: boolean
  busy: boolean
  workspaceId: string
  savedReferences: ReadonlySet<string>
  snapshotWarning: (item: Listing | string) => string
  effectiveCity: string | null
  effectiveBudget: number | null
  effectiveLease: number | null
}>()

const emit = defineEmits<{
  prefill: [prompt: string]
  listingSaved: []
  previewDocument: [
    payload: { documentId: string; sectionLabel: string | null },
  ]
  openSourceAuth: [
    payload: {
      provider: AuthProvider
      statuses: SourceStatus[]
      searchArgs?: TraceExternalSearchResult['searchArgs']
    },
  ]
  openMap: [payload: { mapData: MapResolveResult; selectedId?: string }]
}>()

const turnPendingAction = computed(() => extractPendingAction(props.turn))
const effectiveCriteria = computed(() => extractEffectiveCriteria(props.turn))
const effectiveCriteriaTags = computed(() =>
  effectiveCriteria.value ? formatCriteriaTags(effectiveCriteria.value) : [],
)
const searchResult = computed(() => extractSearchResult(props.turn))
const externalResult = computed(() => extractExternalMatches(props.turn))
const districtBanner = computed(() =>
  buildDistrictSearchBanner(externalResult.value?.districtSearch),
)
const listingPreview = computed(() => extractListingPreview(props.turn))
const preferencesUpdate = computed(() => extractPreferencesUpdate(props.turn))
const compareItems = computed(() => extractCompareItems(props.turn))
const viewingDraft = computed(() => extractViewingDraft(props.turn))
const citations = computed(() => extractCitations(props.turn))
const turnMapContext = computed(() => extractMapContext(props.turn))
const mapPointById = computed(() => {
  const index = new Map<string, MapListingPoint>()
  for (const pt of turnMapContext.value?.items ?? []) {
    index.set(pt.id, pt)
  }
  return index
})

interface ExternalCardSignals {
  tier: TierBadge | null
  distanceLabel: string | null
  commuteLabel: string | null
}

const externalCardSignalsByKey = computed(() => {
  const index = new Map<string, ExternalCardSignals>()
  for (const item of externalResult.value?.matches ?? []) {
    const tier = formatMatchTierBadge(item.listing.external_source)
    const proximity = formatListingProximityBadge(
      item.listing.external_source,
      mapPointById.value.get(item.listing.id),
    )
    if (tier || proximity) {
      index.set(externalItemKey(item), {
        tier,
        distanceLabel: proximity?.distanceLabel ?? null,
        commuteLabel: proximity?.commuteLabel ?? null,
      })
    }
  }
  return index
})

const localCardProximityById = computed(() => {
  const index = new Map<string, ListingProximityBadge>()
  for (const item of searchResult.value?.matches ?? []) {
    const proximity = formatListingProximityBadge(
      null,
      mapPointById.value.get(item.id),
    )
    if (proximity) {
      index.set(item.id, proximity)
    }
  }
  return index
})

function openTurnMap(selectedId?: string) {
  if (!turnMapContext.value) return
  emit('openMap', { mapData: turnMapContext.value, selectedId })
}

const optimisticSaved = ref(new Set<string>())
const savingExternalKeys = ref(new Set<string>())
const externalErrors = ref<Record<string, string>>({})

const showPendingDraft = computed(
  () =>
    props.isLatestPendingTurn &&
    props.pending !== null &&
    viewingDraft.value !== null &&
    props.pending.draft_id === viewingDraft.value.draft_id,
)

const authNeededStatuses = computed(() => {
  const statuses = externalResult.value?.sourceStatuses ?? []
  return statuses.filter(
    (status): status is SourceStatus & { provider: AuthProvider } =>
      (status.status === 'auth_required' ||
        status.status === 'verification_required') &&
      (status.provider === 'anjuke' ||
        status.provider === 'beike' ||
        status.provider === 'lianjia'),
  )
})

const hasAnyCards = computed(
  () =>
    turnPendingAction.value !== null ||
    effectiveCriteriaTags.value.length > 0 ||
    Boolean(searchResult.value?.matches.length) ||
    Boolean(searchResult.value?.pendingIds.length) ||
    Boolean(externalResult.value?.matches.length) ||
    authNeededStatuses.value.length > 0 ||
    listingPreview.value !== null ||
    preferencesUpdate.value !== null ||
    compareItems.value.length > 0 ||
    showPendingDraft.value ||
    citations.value.length > 0,
)

const bestMonthlyTotal = computed(() => {
  if (compareItems.value.length < 2) return null
  const complete = compareItems.value.filter(
    (item) => !item.costs.unknown_fields.includes('monthly_management_fee_cny'),
  )
  if (complete.length < 2) return null
  const values = complete.map((item) => item.costs.monthly_known_total_cny)
  return new Set(values).size > 1 ? Math.min(...values) : null
})

function ordinalLabel(index: number) {
  return chineseOrdinals[index] ?? String(index + 1)
}

function scheduleListing(index: number) {
  emit('prefill', `安排第${ordinalLabel(index)}套明天10:00到10:30看房。`)
}

function externalItemKey(item: ExternalMatchCardItem): string {
  return item.listing.external_source
    ? externalReferenceKey(item.listing.external_source)
    : item.listing.id
}

function isExternalSaved(item: ExternalMatchCardItem): boolean {
  const key = externalItemKey(item)
  return props.savedReferences.has(key) || optimisticSaved.value.has(key)
}

function externalMetaText(item: ExternalMatchCardItem): string {
  const parts: string[] = []
  if (item.listing.district) parts.push(item.listing.district)
  else if (item.listing.city) parts.push(item.listing.city)
  if (item.listing.layout) parts.push(item.listing.layout)
  if (item.listing.area_sqm) parts.push(`${item.listing.area_sqm}㎡`)
  return parts.join(' · ')
}

async function saveExternalCard(item: ExternalMatchCardItem) {
  const key = externalItemKey(item)
  if (isExternalSaved(item) || savingExternalKeys.value.has(key)) return

  const nextErrors = { ...externalErrors.value }
  delete nextErrors[key]
  externalErrors.value = nextErrors

  const nextSaving = new Set(savingExternalKeys.value)
  nextSaving.add(key)
  savingExternalKeys.value = nextSaving

  const nextOptimistic = new Set(optimisticSaved.value)
  nextOptimistic.add(key)
  optimisticSaved.value = nextOptimistic

  try {
    const ext = item.listing.external_source
    if (ext) {
      const args = externalResult.value?.searchArgs
      const city =
        args?.city || item.listing.city || props.effectiveCity || '杭州'
      const budget =
        args?.max_monthly_rent_cny ??
        props.effectiveBudget ??
        UNLIMITED_BUDGET_CNY
      const lease =
        args?.lease_months ??
        props.effectiveLease ??
        item.listing.min_lease_months ??
        6
      await saveExternalListing(
        {
          city,
          max_monthly_rent_cny: budget,
          lease_months: lease,
        },
        ext.reference,
        {
          provider: ext.provider,
          ...(args?.keyword ? { keyword: args.keyword } : {}),
          ...resolveSaveMatchedKeyword(item.listing),
          workspace_id: props.workspaceId,
        },
      )
    } else {
      await createListing(
        {
          title: item.listing.title,
          city: item.listing.city,
          district: item.listing.district,
          layout: item.listing.layout,
          area_sqm: item.listing.area_sqm,
          monthly_rent_cny: item.listing.monthly_rent_cny,
          min_lease_months: item.listing.min_lease_months,
          source_note: item.listing.source_note ?? item.listing.source_name,
          address: item.listing.address,
        },
        props.workspaceId,
      )
    }
    emit('listingSaved')
  } catch (cause) {
    const rolledBack = new Set(optimisticSaved.value)
    rolledBack.delete(key)
    optimisticSaved.value = rolledBack
    externalErrors.value = {
      ...externalErrors.value,
      [key]:
        cause instanceof ApiError
          ? cause.message
          : '加入候选失败，请稍后重试。',
    }
  } finally {
    const doneSaving = new Set(savingExternalKeys.value)
    doneSaving.delete(key)
    savingExternalKeys.value = doneSaving
  }
}

function openAuthForProvider(provider: AuthProvider) {
  emit('openSourceAuth', {
    provider,
    statuses: externalResult.value?.sourceStatuses ?? [],
    searchArgs: externalResult.value?.searchArgs,
  })
}

const extractedFieldLabels: Record<string, string> = {
  title: '房源标题',
  city: '城市',
  district: '行政区',
  layout: '户型',
  area_sqm: '面积',
  monthly_rent_cny: '月租',
  min_lease_months: '最短租期',
  address: '详细地址',
  monthly_management_fee_cny: '物业费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
  source_note: '来源备注',
}

function formatMissingField(field: string) {
  return extractedFieldLabels[field] ?? field
}

const previewFields = computed(() => {
  const preview = listingPreview.value
  if (!preview) return []
  const ext = preview.extracted
  const items: Array<{ label: string; value: string }> = []
  const location = [ext.city, ext.district].filter(Boolean).join(' · ')
  if (location) items.push({ label: '城市与区域', value: location })
  if (ext.layout) items.push({ label: '户型', value: ext.layout })
  if (typeof ext.area_sqm === 'number') {
    items.push({ label: '面积', value: `${ext.area_sqm} ㎡` })
  }
  if (typeof ext.min_lease_months === 'number') {
    items.push({ label: '最短租期', value: `${ext.min_lease_months} 个月` })
  }
  if (ext.address) items.push({ label: '地址', value: ext.address })
  if (typeof ext.deposit_cny === 'number') {
    items.push({ label: '押金', value: `¥${formatAmount(ext.deposit_cny)}` })
  }
  if (typeof ext.monthly_management_fee_cny === 'number') {
    items.push({
      label: '物业费',
      value: `¥${formatAmount(ext.monthly_management_fee_cny)}/月`,
    })
  }
  if (typeof ext.agency_fee_cny === 'number') {
    items.push({
      label: '中介费',
      value: `¥${formatAmount(ext.agency_fee_cny)}`,
    })
  }
  return items
})

const isPreviewAlreadySaved = computed(() =>
  Boolean(listingPreview.value?.alreadySaved),
)

function formatCommute(item: TraceCompareItem) {
  const { commute } = item
  if (commute.duration_seconds !== null) {
    const mins = Math.ceil(commute.duration_seconds / 60)
    const prefix = commute.source === 'demo' ? '演示估算' : '高德预计'
    return { text: `${prefix} ${mins} 分钟`, tone: 'ok' as const }
  }
  const messages: Record<string, string> = {
    not_requested: '未指定通勤目的地',
    missing_origin: '缺少房源地址',
    origin_not_found: '无法定位房源地址',
    destination_not_found: '无法定位目的地',
    route_not_found: '未查到公共交通路线',
    service_unavailable: '地图服务暂不可用',
  }
  return {
    text: messages[commute.status] ?? '暂未查到通勤路线',
    tone:
      commute.status === 'not_requested'
        ? ('muted' as const)
        : ('warn' as const),
  }
}

const fieldLabels: Record<string, string> = {
  monthly_management_fee_cny: '物业费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
}

function formatUnknownFields(fields: string[]) {
  return fields.map((field) => fieldLabels[field] ?? field).join('、')
}

function isWorkspaceDocCitation(citation: TraceCitation): boolean {
  return (
    citation.source_kind === 'workspace_doc' || !isSafeHttpUrl(citation.url)
  )
}

function handleWorkspaceDocCitation(citation: TraceCitation) {
  if (citation.document_id) {
    emit('previewDocument', {
      documentId: citation.document_id,
      sectionLabel: citation.article || null,
    })
    return
  }
  const section = citation.article ? `「${citation.article}」` : ''
  emit(
    'prefill',
    `请展开解读工作区文档《${citation.title}》${section}的具体条款，并结合当地租房法规分析风险。`,
  )
}
</script>

<template>
  <div v-if="hasAnyCards" class="agent-turn-cards">
    <slot
      v-if="turnPendingAction"
      name="approval"
      :action="turnPendingAction"
    />
    <!-- Effective Search Criteria Strip -->
    <div
      v-if="effectiveCriteriaTags.length"
      class="agent-effective-criteria"
      role="note"
      aria-label="本次有效筛选条件"
    >
      <span class="agent-effective-criteria-label">
        <SlidersHorizontal :size="12" aria-hidden="true" />
        本次条件
      </span>
      <ul class="agent-effective-criteria-tags num" role="list">
        <li
          v-for="(tag, idx) in effectiveCriteriaTags"
          :key="`criteria-${idx}-${tag}`"
          class="agent-effective-criteria-tag"
        >
          {{ tag }}
        </li>
      </ul>
    </div>

    <!-- External Live Listings Photo Cards -->
    <div
      v-if="
        externalResult &&
        (externalResult.matches.length || authNeededStatuses.length)
      "
      class="agent-external-block"
    >
      <div
        v-if="districtBanner"
        class="agent-district-banner"
        :class="`is-${districtBanner.mode}`"
        role="note"
      >
        <Compass
          :size="14"
          class="agent-district-banner-icon"
          aria-hidden="true"
        />
        <div class="agent-district-banner-copy">
          <span class="agent-district-banner-scope">{{
            districtBanner.scopeText
          }}</span>
          <span
            v-if="districtBanner.fallbackNote"
            class="agent-district-banner-fallback"
          >
            {{ districtBanner.fallbackNote }}
          </span>
          <span
            v-if="districtBanner.sortLabel"
            class="agent-district-banner-sort"
          >
            {{ districtBanner.sortLabel }}
          </span>
        </div>
      </div>

      <div
        v-else-if="externalResult.keywordFallback"
        class="agent-keyword-fallback-notice"
        role="note"
      >
        <AlertTriangle :size="14" aria-hidden="true" />
        <span>
          未在{{
            externalResult.searchArgs.keyword
              ? `「${externalResult.searchArgs.keyword}」`
              : '目标关键词'
          }}附近直接命中，以下展示同城预算内平台房源（已按通勤/价格排序）。
        </span>
      </div>

      <div
        v-if="turnMapContext && turnMapContext.items.some((pt) => pt.coords)"
        class="turn-map-trigger-bar"
      >
        <span class="turn-map-trigger-copy">
          <MapIcon :size="15" aria-hidden="true" />
          <span>
            已计算这 {{ turnMapContext.items.length }} 套房源与
            <strong v-if="turnMapContext.destination?.address">
              「{{ turnMapContext.destination.address }}」
            </strong>
            <template v-else>公司</template>
            的位置距离
          </span>
        </span>
        <button
          type="button"
          class="turn-map-trigger-btn"
          @click="openTurnMap()"
        >
          在地图中查看
        </button>
      </div>

      <ul
        v-if="externalResult.matches.length"
        class="agent-external-grid"
        role="list"
      >
        <li
          v-for="(item, index) in externalResult.matches.slice(0, 6)"
          :key="externalItemKey(item)"
          class="agent-external-card press"
        >
          <div class="agent-external-media">
            <ListingPhoto :src="item.photoUrl" :title="item.listing.title" />
            <span class="agent-ext-source-badge">
              {{ item.listing.source_name }}
            </span>
            <span class="agent-ext-ordinal-badge num">#{{ index + 1 }}</span>
          </div>

          <div class="agent-external-body">
            <div class="agent-external-title-row">
              <p class="agent-external-title" :title="item.listing.title">
                {{ item.listing.title }}
              </p>
              <a
                v-if="isSafeHttpUrl(item.listing.external_source?.url)"
                class="agent-external-link"
                :href="item.listing.external_source?.url"
                target="_blank"
                rel="noopener noreferrer"
                title="查看平台原始房源"
                :aria-label="`在${item.listing.source_name}查看${item.listing.title}`"
              >
                <ExternalLink :size="13" aria-hidden="true" />
              </a>
            </div>

            <div class="agent-external-price-row">
              <strong class="agent-match-price num">
                ¥{{ displayRent(item.listing) }}<span>/月</span>
              </strong>
              <span v-if="externalMetaText(item)" class="agent-external-meta">
                {{ externalMetaText(item) }}
              </span>
            </div>

            <div
              v-if="externalCardSignalsByKey.has(externalItemKey(item))"
              class="turn-card-distance-row num"
            >
              <span
                v-if="externalCardSignalsByKey.get(externalItemKey(item))?.tier"
                class="agent-tier-badge"
                :class="`tier-${externalCardSignalsByKey.get(externalItemKey(item))?.tier?.tone}`"
              >
                {{
                  externalCardSignalsByKey.get(externalItemKey(item))?.tier
                    ?.label
                }}
              </span>
              <span
                v-if="
                  externalCardSignalsByKey.get(externalItemKey(item))
                    ?.distanceLabel
                "
                class="turn-card-distance-pill"
              >
                <Navigation :size="11" aria-hidden="true" />
                {{
                  externalCardSignalsByKey.get(externalItemKey(item))
                    ?.distanceLabel
                }}
              </span>
              <span
                v-if="
                  externalCardSignalsByKey.get(externalItemKey(item))
                    ?.commuteLabel
                "
                class="turn-card-distance-pill"
              >
                <TrainFront :size="11" aria-hidden="true" />
                {{
                  externalCardSignalsByKey.get(externalItemKey(item))
                    ?.commuteLabel
                }}
              </span>
            </div>

            <p
              v-if="snapshotWarning(item.listing)"
              class="agent-listing-snapshot-note"
              role="note"
            >
              {{ snapshotWarning(item.listing) }}
            </p>

            <p
              v-if="externalErrors[externalItemKey(item)]"
              class="agent-card-inline-error"
              role="alert"
            >
              {{ externalErrors[externalItemKey(item)] }}
            </p>

            <div class="agent-external-actions">
              <button
                type="button"
                class="agent-inline-action"
                :class="{ 'is-saved': isExternalSaved(item) }"
                :disabled="
                  isExternalSaved(item) ||
                  savingExternalKeys.has(externalItemKey(item))
                "
                @click="saveExternalCard(item)"
              >
                <Loader2
                  v-if="savingExternalKeys.has(externalItemKey(item))"
                  :size="13"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <Check
                  v-else-if="isExternalSaved(item)"
                  :size="13"
                  aria-hidden="true"
                />
                <Heart v-else :size="13" aria-hidden="true" />
                {{ isExternalSaved(item) ? '已在候选' : '加入候选' }}
              </button>
              <button
                type="button"
                class="agent-inline-action"
                :disabled="busy"
                @click="scheduleListing(index)"
              >
                <CalendarPlus :size="13" aria-hidden="true" />
                安排看房
              </button>
            </div>
          </div>
        </li>
      </ul>

      <p v-if="externalResult.pendingIds?.length" class="agent-pending-hint">
        其中
        {{ externalResult.pendingIds.length }}
        套为待补全候选（符合城市与预算，缺少最短租期信息）。
      </p>

      <div
        v-if="authNeededStatuses.length"
        class="agent-auth-strip"
        role="region"
        aria-label="需要连接的房源来源"
      >
        <button
          v-for="status in authNeededStatuses"
          :key="status.provider"
          type="button"
          class="agent-auth-pill press"
          @click="openAuthForProvider(status.provider)"
        >
          <Plug :size="13" aria-hidden="true" />
          <span>
            {{ status.label
            }}{{
              status.status === 'verification_required'
                ? '需要验证 · 去验证'
                : '未连接 · 去连接'
            }}
          </span>
        </button>
      </div>
    </div>

    <!-- Screenshot / Broker-Text Extracted Listing Preview Card -->
    <div
      v-if="listingPreview"
      class="agent-extracted-card"
      role="region"
      aria-label="提取的房源信息预览"
    >
      <div class="agent-extracted-head">
        <span class="badge agent-extracted-badge">
          <FileSearch :size="13" aria-hidden="true" />
          提取房源预览
        </span>
        <strong
          v-if="listingPreview.extracted.monthly_rent_cny"
          class="agent-match-price num"
        >
          ¥{{ formatAmount(listingPreview.extracted.monthly_rent_cny)
          }}<span>/月</span>
        </strong>
        <span v-else class="agent-extracted-rent-missing">月租待补充</span>
      </div>

      <p class="agent-extracted-title">
        {{ listingPreview.extracted.title || '待补充房源标题' }}
      </p>

      <dl v-if="previewFields.length" class="agent-extracted-grid num">
        <div
          v-for="field in previewFields"
          :key="field.label"
          class="agent-extracted-field"
        >
          <dt>{{ field.label }}</dt>
          <dd>{{ field.value }}</dd>
        </div>
      </dl>

      <div v-if="listingPreview.missingFields.length" class="agent-missing-row">
        <span class="agent-missing-label">待核实字段</span>
        <ul class="agent-missing-list" role="list">
          <li
            v-for="field in listingPreview.missingFields"
            :key="field"
            class="agent-missing-chip"
          >
            {{ formatMissingField(field) }}
          </li>
        </ul>
      </div>

      <div
        v-if="listingPreview.riskNotes.length"
        class="agent-risk-box"
        role="note"
      >
        <div class="agent-risk-head">
          <AlertTriangle :size="14" aria-hidden="true" />
          <span>风险与避坑提示</span>
        </div>
        <ul class="agent-risk-list">
          <li v-for="(note, idx) in listingPreview.riskNotes" :key="idx">
            {{ note }}
          </li>
        </ul>
      </div>

      <div class="agent-extracted-footer">
        <span v-if="isPreviewAlreadySaved" class="agent-saved-pill">
          <CheckCircle2 :size="14" aria-hidden="true" />
          已加入本区候选
        </span>
        <span v-else class="field-note">
          历史提取记录（只读），如需补录请在会话中让助手发起补录审批。
        </span>
      </div>
    </div>

    <!-- Workspace Preferences Updated Confirmation Pill -->
    <div v-if="preferencesUpdate" class="agent-pref-updated-card" role="status">
      <div class="agent-pref-updated-head">
        <CheckCircle2
          :size="15"
          class="agent-pref-updated-icon"
          aria-hidden="true"
        />
        <strong>已同步到工作区偏好档案</strong>
      </div>
      <p
        v-if="preferencesUpdate.preferencesText"
        class="agent-pref-updated-note"
      >
        {{ preferencesUpdate.preferencesText }}
      </p>
      <div
        v-if="
          preferencesUpdate.destinationAddress ||
          preferencesUpdate.city ||
          preferencesUpdate.maxMonthlyRentCny ||
          preferencesUpdate.leaseMonths
        "
        class="agent-pref-updated-tags num"
      >
        <span
          v-if="preferencesUpdate.destinationAddress"
          class="agent-pref-tag"
        >
          <MapPin :size="12" aria-hidden="true" />
          目的地：{{ preferencesUpdate.destinationAddress }}
        </span>
        <span v-if="preferencesUpdate.city" class="agent-pref-tag">
          城市：{{ preferencesUpdate.city }}
        </span>
        <span v-if="preferencesUpdate.maxMonthlyRentCny" class="agent-pref-tag">
          预算：¥{{ formatAmount(preferencesUpdate.maxMonthlyRentCny) }}/月
        </span>
        <span v-if="preferencesUpdate.leaseMonths" class="agent-pref-tag">
          租期：{{ preferencesUpdate.leaseMonths }} 个月
        </span>
      </div>
    </div>

    <!-- Local Workspace Search Cards -->
    <div v-if="searchResult" class="agent-search-block">
      <div
        v-if="
          turnMapContext &&
          turnMapContext.items.some((pt) => pt.coords) &&
          !(
            externalResult &&
            (externalResult.matches.length || authNeededStatuses.length)
          )
        "
        class="turn-map-trigger-bar"
      >
        <span class="turn-map-trigger-copy">
          <MapIcon :size="15" aria-hidden="true" />
          <span>
            已计算 {{ turnMapContext.items.length }} 套候选与
            <strong v-if="turnMapContext.destination?.address">
              「{{ turnMapContext.destination.address }}」
            </strong>
            <template v-else>公司</template>
            的位置距离
          </span>
        </span>
        <button
          type="button"
          class="turn-map-trigger-btn"
          @click="openTurnMap()"
        >
          在地图中查看
        </button>
      </div>
      <ul
        v-if="searchResult.matches.length"
        class="agent-match-grid"
        role="list"
      >
        <li
          v-for="(item, index) in searchResult.matches.slice(0, 6)"
          :key="item.id"
          class="agent-match-card press"
        >
          <div class="agent-match-top">
            <span class="agent-ordinal-badge num">#{{ index + 1 }}</span>
            <span class="agent-match-city">
              <MapPin :size="12" aria-hidden="true" />
              {{ item.city }}
            </span>
          </div>
          <p class="agent-match-title">{{ item.title }}</p>
          <div
            v-if="localCardProximityById.has(item.id)"
            class="turn-card-distance-row num"
          >
            <span
              v-if="localCardProximityById.get(item.id)?.distanceLabel"
              class="turn-card-distance-pill"
            >
              <Navigation :size="11" aria-hidden="true" />
              {{ localCardProximityById.get(item.id)?.distanceLabel }}
            </span>
            <span
              v-if="localCardProximityById.get(item.id)?.commuteLabel"
              class="turn-card-distance-pill"
            >
              <TrainFront :size="11" aria-hidden="true" />
              {{ localCardProximityById.get(item.id)?.commuteLabel }}
            </span>
          </div>
          <p
            v-if="snapshotWarning(item.id)"
            class="agent-listing-snapshot-note"
            role="note"
          >
            {{ snapshotWarning(item.id) }}
          </p>
          <div class="agent-match-footer">
            <strong class="agent-match-price num">
              ¥{{ formatAmount(item.monthly_rent_cny) }}<span>/月</span>
            </strong>
            <button
              type="button"
              class="agent-inline-action"
              :disabled="busy"
              @click="scheduleListing(index)"
            >
              <CalendarPlus :size="14" aria-hidden="true" />
              安排看房
            </button>
          </div>
        </li>
      </ul>
      <p v-if="searchResult.pendingIds.length" class="agent-pending-hint">
        另有
        {{ searchResult.pendingIds.length }}
        套待补全候选（符合城市与预算，缺少最短租期信息）。
      </p>
    </div>

    <!-- Comparison Mini-Cards -->
    <ul v-if="compareItems.length" class="agent-compare-grid" role="list">
      <li
        v-for="item in compareItems"
        :key="item.listing.id"
        class="agent-compare-card press"
      >
        <div class="agent-compare-head">
          <p class="agent-compare-title">{{ item.listing.title }}</p>
          <span class="agent-match-city">{{ item.listing.city }}</span>
        </div>
        <dl class="agent-compare-costs num">
          <div
            :class="{
              'is-best':
                bestMonthlyTotal !== null &&
                !item.costs.unknown_fields.includes(
                  'monthly_management_fee_cny',
                ) &&
                item.costs.monthly_known_total_cny === bestMonthlyTotal,
            }"
          >
            <dt>每月已知</dt>
            <dd>¥{{ formatAmount(item.costs.monthly_known_total_cny) }}</dd>
          </div>
          <div>
            <dt>首月已知</dt>
            <dd>
              ¥{{ formatAmount(item.costs.first_month_known_outlay_cny) }}
            </dd>
          </div>
        </dl>
        <p v-if="item.costs.unknown_fields.length" class="agent-compare-note">
          待补充：{{ formatUnknownFields(item.costs.unknown_fields) }}
        </p>
        <p v-if="item.listing.uses_source_range" class="agent-compare-note">
          按平台报价上限估算
        </p>
        <p
          v-if="snapshotWarning(item.listing.id)"
          class="agent-listing-snapshot-note"
          role="note"
        >
          {{ snapshotWarning(item.listing.id) }}
        </p>
        <div
          class="agent-commute-pill"
          :class="`is-${formatCommute(item).tone}`"
        >
          <TrainFront :size="13" aria-hidden="true" />
          <span>{{ formatCommute(item).text }}</span>
        </div>
      </li>
    </ul>

    <!-- Legacy Pending Viewing Draft Notice (Read-Only) -->
    <div
      v-if="showPendingDraft && pending"
      class="agent-draft-card"
      role="region"
      aria-label="历史看房草稿提示"
    >
      <div class="agent-draft-head">
        <span class="badge badge-warning">
          <CalendarClock :size="14" aria-hidden="true" />
          {{
            pending.operation === 'create'
              ? '历史看房草稿（只读）'
              : '历史改期草稿（只读）'
          }}
        </span>
        <span class="agent-draft-meta">
          会话看房已切换为统一待审批操作，请前往「看房日程」页处理
        </span>
      </div>
      <p class="agent-draft-title">{{ pending.listing_title }}</p>
      <p class="agent-draft-slot">{{ showSlot(pending.slot) }}（北京时间）</p>
      <div class="agent-draft-actions">
        <a href="#viewings" class="agent-draft-link">前往「看房日程」页处理</a>
      </div>
    </div>

    <!-- Dual-Source Citations Strip (Official Regulations + Workspace Docs) -->
    <ul
      v-if="citations.length"
      class="agent-citation-strip"
      role="list"
      aria-label="引用依据"
    >
      <li v-for="citation in citations" :key="citation.id">
        <button
          v-if="isWorkspaceDocCitation(citation)"
          type="button"
          class="agent-citation-chip is-workspace-doc press"
          :title="
            citation.document_id
              ? `点击预览《${citation.title}》切片`
              : `点击追问《${citation.title}》`
          "
          @click="handleWorkspaceDocCitation(citation)"
        >
          <FileText :size="14" class="agent-citation-icon" aria-hidden="true" />
          <span class="agent-citation-kind">工作区文档</span>
          <span class="agent-citation-title">
            {{
              citation.article
                ? `${citation.title} · ${citation.article}`
                : citation.title
            }}
          </span>
        </button>
        <a
          v-else
          class="agent-citation-chip press"
          :href="citation.url"
          target="_blank"
          rel="noopener noreferrer"
        >
          <BookOpen :size="14" class="agent-citation-icon" aria-hidden="true" />
          <span class="agent-citation-title">
            {{ citation.title }} {{ citation.article }}
          </span>
          <span v-if="citation.region" class="agent-citation-region">{{
            citation.region
          }}</span>
          <ExternalLink
            :size="13"
            class="agent-citation-ext"
            aria-hidden="true"
          />
        </a>
      </li>
    </ul>
  </div>
</template>
