<script setup lang="ts">
import { Heart, Medal, Search, X } from 'lucide-vue-next'
import { computed, ref, watch } from 'vue'
import RentalMapView from './RentalMapView.vue'
import {
  compareListings,
  formatAmount,
  displayRent,
  isSnapshotFallback,
  maxComparedListings,
  resolveListingsMap,
  snapshotFallbackMessage,
  usesSourceRange,
  type CommuteStatus,
  type ComparisonItem,
  type ComparisonResult,
  type CorrectionField,
  type Listing,
  type MapResolveResult,
  type Place,
} from './listings'

const props = defineProps<{ selected: Listing[]; active: boolean }>()
const emit = defineEmits<{
  edit: [listing: Listing]
  remove: [listing: Listing]
}>()

const destinationCity = ref('')
const destinationAddress = ref('')
const destination = computed<Place | null>(() =>
  destinationCity.value && destinationAddress.value
    ? { city: destinationCity.value, address: destinationAddress.value }
    : null,
)
const result = ref<ComparisonResult | null>(null)
const mapData = ref<MapResolveResult | null>(null)
const mapLoading = ref(false)
const busy = ref(false)
const error = ref('')
const compared = ref(false)
let latestRequest = 0
let appliedDestination: Place | null = null

type FeeRow = {
  label: string
  value: (item: ComparisonItem) => number | null
  field?: CorrectionField
  total?: boolean
  rank?: { requiredKnown: ComparisonItem['costs']['unknown_fields'] }
}

const feeRows: FeeRow[] = [
  {
    label: '月租',
    value: ({ listing }) => listing.monthly_rent_cny,
    field: 'monthly_rent_cny',
    rank: { requiredKnown: [] },
  },
  {
    label: '每月物业费',
    value: ({ listing }) => listing.monthly_management_fee_cny,
    field: 'monthly_management_fee_cny',
  },
  {
    label: '每月已知合计',
    value: ({ costs }) => costs.monthly_known_total_cny,
    total: true,
    rank: { requiredKnown: ['monthly_management_fee_cny'] },
  },
  {
    label: '一次性中介费',
    value: ({ listing }) => listing.agency_fee_cny,
    field: 'agency_fee_cny',
  },
  {
    label: '可退押金',
    value: ({ listing }) => listing.deposit_cny,
    field: 'deposit_cny',
  },
  {
    label: '首月已知支出',
    value: ({ costs }) => costs.first_month_known_outlay_cny,
    total: true,
    rank: {
      requiredKnown: [
        'monthly_management_fee_cny',
        'agency_fee_cny',
        'deposit_cny',
      ],
    },
  },
]

const commuteMessages: Record<CommuteStatus, string> = {
  estimated: '预计',
  not_requested: '未填写目的地',
  missing_origin: '缺少房源地址',
  origin_not_found: '无法定位房源地址',
  destination_not_found: '无法定位目的地',
  route_not_found: '未查到公共交通路线',
  service_unavailable: '地图服务暂不可用',
}

function displayFee(value: number | null) {
  return value === null ? '待补充' : `${formatAmount(value)} 元`
}

function lowest(
  items: ComparisonItem[],
  value: (item: ComparisonItem) => number | null,
) {
  const values = items.map(value).filter((amount) => amount !== null)
  return values.length >= 2 && new Set(values).size > 1
    ? Math.min(...values)
    : undefined
}

function rankableFee(row: FeeRow, item: ComparisonItem) {
  if (
    !row.rank ||
    row.rank.requiredKnown.some((fee) =>
      item.costs.unknown_fields.includes(fee),
    )
  ) {
    return null
  }
  return row.value(item)
}

function commuteMinutes({ commute }: ComparisonItem) {
  return commute.duration_seconds === null
    ? null
    : Math.ceil(commute.duration_seconds / 60)
}

const bestFees = computed(
  () =>
    new Map(
      feeRows
        .filter((row) => row.rank)
        .map((row) => [
          row.label,
          lowest(result.value?.items ?? [], (item) => rankableFee(row, item)),
        ]),
    ),
)
const fastest = computed(() =>
  lowest(result.value?.items ?? [], (item) =>
    item.commute.status === 'estimated' ? commuteMinutes(item) : null,
  ),
)

function isLowest(row: FeeRow, item: ComparisonItem) {
  return bestFees.value.get(row.label) === rankableFee(row, item)
}

function isFastest(item: ComparisonItem) {
  return (
    item.commute.status === 'estimated' &&
    fastest.value === commuteMinutes(item)
  )
}

watch(
  [() => props.active, () => props.selected],
  ([active], [wasActive]) => {
    latestRequest += 1
    busy.value = false
    result.value = null
    error.value = ''
    if (!active) {
      compared.value = false
      return
    }
    void loadComparison(wasActive ? appliedDestination : destination.value)
  },
  { immediate: true },
)

function submit() {
  void loadComparison(destination.value)
}

async function loadComparison(destination: Place | null) {
  if (busy.value || props.selected.length === 0) return
  const request = ++latestRequest
  appliedDestination = destination
  result.value = null
  error.value = ''
  busy.value = true
  try {
    const comparison = await compareListings(
      props.selected.map(({ id }) => id),
      destination,
    )
    if (request === latestRequest) {
      result.value = comparison
      compared.value = true
      mapLoading.value = true
      void resolveListingsMap(
        comparison.items.map(({ listing }) => ({
          id: listing.id,
          title: listing.title,
          city: listing.city,
          district: listing.district,
          address: listing.address,
          monthly_rent_cny: listing.monthly_rent_cny,
          source_name: listing.source_name,
        })),
        comparison.destination,
      )
        .then((resolved) => {
          if (request === latestRequest) mapData.value = resolved
        })
        .catch(() => {
          if (request === latestRequest) mapData.value = null
        })
        .finally(() => {
          if (request === latestRequest) mapLoading.value = false
        })
    }
  } catch {
    if (request === latestRequest)
      error.value = '比较结果加载失败，请稍后重试。'
  } finally {
    if (request === latestRequest) busy.value = false
  }
}
</script>

<template>
  <section
    class="control-panel comparison-panel"
    aria-labelledby="compare-title"
  >
    <h2 id="compare-title">费用与通勤比较</h2>
    <div v-if="selected.length === 0" class="compare-empty-state" role="status">
      <p class="candidates-empty-desc">
        在候选房源卡片右上角点击「比较」图标（最多 6
        套），即可并排对比月租、首月已知支出与到公司/地铁站的公交通勤时间。
      </p>
      <div class="candidates-empty-actions">
        <a href="#candidates" class="button-link">
          <Heart :size="16" aria-hidden="true" /> 前往候选房源勾选
        </a>
        <a href="#find" class="button-link secondary">
          <Search :size="16" aria-hidden="true" /> 去搜索平台房源
        </a>
      </div>
    </div>
    <template v-else>
      <p class="selection-caption" role="status">
        已选 {{ selected.length }} / {{ maxComparedListings }} 套
      </p>
      <ul class="selection-list" role="list">
        <li v-for="listing in selected" :key="listing.id">
          {{ listing.title }}
          <button
            type="button"
            class="icon-button secondary"
            :aria-label="`移除 ${listing.title}`"
            @click="emit('remove', listing)"
          >
            <X :size="16" aria-hidden="true" />
          </button>
        </li>
      </ul>
      <form @submit.prevent="submit">
        <div class="form-grid destination-grid">
          <label>
            目的地城市（可选）
            <input
              v-model.trim="destinationCity"
              type="text"
              maxlength="40"
              :required="!!destinationAddress"
              placeholder="例如 杭州"
            />
          </label>
          <label>
            公交通勤目的地（可选）
            <input
              v-model.trim="destinationAddress"
              type="text"
              maxlength="200"
              :required="!!destinationCity"
              placeholder="例如 杭州东站"
            />
          </label>
        </div>
        <button type="submit" :disabled="busy">
          {{ busy ? '正在比较…' : compared ? '重新比较' : '开始比较' }}
        </button>
      </form>
      <p v-if="error" class="form-feedback form-error" role="alert">
        {{ error }}
      </p>
      <p v-else-if="busy" class="form-feedback" role="status">
        正在读取比较结果…
      </p>

      <div v-if="result" class="comparison-result">
        <h3>比较结果</h3>
        <p v-if="result.destination" class="muted">
          公司 / 公共交通目的地：{{ result.destination.city }} ·
          {{ result.destination.address }}
        </p>
        <RentalMapView
          v-if="mapData || mapLoading"
          :map-data="mapData"
          :loading="mapLoading"
          class="comparison-map"
        />
        <div
          class="comparison-scroll"
          role="region"
          aria-label="费用和通勤对照表"
          tabindex="0"
        >
          <table>
            <thead>
              <tr>
                <th scope="col">比较项目</th>
                <th
                  v-for="item in result.items"
                  :key="item.listing.id"
                  scope="col"
                >
                  {{ item.listing.title }}
                  <span
                    v-if="isSnapshotFallback(item.listing)"
                    class="badge badge-warning field-note"
                    :title="snapshotFallbackMessage(item.listing)"
                  >
                    快照待核实
                  </span>
                  <p
                    v-if="isSnapshotFallback(item.listing)"
                    class="listing-snapshot-caveat comparison-snapshot-caveat"
                    role="note"
                  >
                    {{ snapshotFallbackMessage(item.listing) }}
                  </p>
                  <button
                    type="button"
                    class="secondary table-action"
                    :aria-label="`核对 ${item.listing.title}`"
                    @click="emit('edit', item.listing)"
                  >
                    核对信息
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="row in feeRows"
                :key="row.label"
                :class="{ 'comparison-total': row.total }"
              >
                <th scope="row">{{ row.label }}</th>
                <td
                  v-for="item in result.items"
                  :key="item.listing.id"
                  :class="{
                    'best-cell': isLowest(row, item),
                  }"
                >
                  {{
                    row.field === 'monthly_rent_cny'
                      ? `${displayRent(item.listing)} 元`
                      : displayFee(row.value(item))
                  }}
                  <span
                    v-if="isLowest(row, item)"
                    class="badge badge-success field-note"
                  >
                    <Medal :size="14" aria-hidden="true" /> 最低
                  </span>
                  <span
                    v-if="
                      (row.total || row.field === 'monthly_rent_cny') &&
                      usesSourceRange(item.listing)
                    "
                    class="field-note"
                    >按报价上限估算</span
                  >
                  <span
                    v-if="row.field && item.listing.confirmed_fields[row.field]"
                    class="badge badge-success field-note"
                    >已确认</span
                  >
                </td>
              </tr>
              <tr>
                <th scope="row">房源地址</th>
                <td v-for="item in result.items" :key="item.listing.id">
                  {{ item.listing.address ?? '待补充' }}
                  <span
                    v-if="item.listing.confirmed_fields.address"
                    class="field-note"
                    >已确认</span
                  >
                </td>
              </tr>
              <tr>
                <th scope="row">单程公共交通</th>
                <td
                  v-for="item in result.items"
                  :key="item.listing.id"
                  :class="{
                    'best-cell': isFastest(item),
                  }"
                >
                  <template v-if="item.commute.duration_seconds !== null">
                    {{ item.commute.source === 'demo' ? '演示估算' : '预计' }}
                    {{ commuteMinutes(item) }} 分钟
                  </template>
                  <template v-else>{{
                    commuteMessages[item.commute.status]
                  }}</template>
                  <span
                    v-if="isFastest(item)"
                    class="badge badge-success field-note"
                  >
                    <Medal :size="14" aria-hidden="true" /> 最快
                  </span>
                  <span v-if="item.commute.source" class="field-note">{{
                    item.commute.source === 'amap'
                      ? '高德地图 MCP'
                      : '固定演示数据'
                  }}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="comparison-basis muted">
          每月已知合计为月租加已知物业费。首月已知支出按先付 1
          个月租金估算，加上已知中介费和押金。水电燃气等费用需另行核对。
        </p>
      </div>
    </template>
  </section>
</template>
