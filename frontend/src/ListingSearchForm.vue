<script setup lang="ts">
import { Check, ChevronDown, Loader2, MapPin, Search, X } from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  useId,
  useTemplateRef,
  watch,
} from 'vue'
import {
  UNLIMITED_BUDGET_CNY,
  formatAmount,
  type CandidateFilters,
  type ExternalSearchOptions,
  type ListingFilters,
} from './listings'

type PopoverKind = 'city' | 'budget' | 'lease'

const props = defineProps<{
  busy: boolean
  filters?: ListingFilters | null
  candidateFilters?: CandidateFilters | null
  keyword?: string
  external?: boolean
  supportedCities?: string[]
  candidateCities?: string[]
}>()

const emit = defineEmits<{
  search: [filters: ListingFilters, options?: ExternalSearchOptions]
  filterCandidates: [filters: CandidateFilters | null]
  cityChange: [city: string]
  clear: []
}>()

const popularCities = [
  '杭州',
  '北京',
  '上海',
  '深圳',
  '广州',
  '成都',
  '武汉',
  '南京',
  '苏州',
  '天津',
  '重庆',
  '西安',
]

const budgetPresets = [
  { label: '不限', value: UNLIMITED_BUDGET_CNY },
  { label: '¥2,000 内', value: 2000 },
  { label: '¥3,000 内', value: 3000 },
  { label: '¥3,500 内', value: 3500 },
  { label: '¥4,500 内', value: 4500 },
  { label: '¥6,000 内', value: 6000 },
]

const leasePresets = [
  { label: '1 个月', value: 1 },
  { label: '3 个月', value: 3 },
  { label: '6 个月', value: 6 },
  { label: '12 个月', value: 12 },
]

const barRoot = useTemplateRef<HTMLElement>('barRoot')
const cityTrigger = useTemplateRef<HTMLButtonElement>('cityTrigger')
const budgetTrigger = useTemplateRef<HTMLButtonElement>('budgetTrigger')
const leaseTrigger = useTemplateRef<HTMLButtonElement>('leaseTrigger')
const cityFilterInput = useTemplateRef<HTMLInputElement>('cityFilterInput')
const keywordInput = useTemplateRef<HTMLInputElement>('keywordInput')

const cityPopoverId = useId()
const budgetPopoverId = useId()
const leasePopoverId = useId()

const city = ref('')
const rent = ref<number | string>('')
const lease = ref<number | string>('')
const keywordText = ref('')

const openPopover = ref<PopoverKind | null>(null)
const cityQuery = ref('')
const customBudget = ref<string | number>('')
const budgetError = ref('')
const customLease = ref<string | number>('')
const leaseError = ref('')

const availableCities = computed(() => {
  const merged: string[] = []
  for (const item of props.candidateCities ?? []) {
    if (item && !merged.includes(item)) merged.push(item)
  }
  for (const item of popularCities) {
    if (!merged.includes(item)) merged.push(item)
  }
  for (const item of props.supportedCities ?? []) {
    if (item && !merged.includes(item)) merged.push(item)
  }
  return merged
})

const filteredCities = computed(() => {
  const query = cityQuery.value.trim()
  if (!query) return availableCities.value
  return availableCities.value.filter((item) => item.includes(query))
})

const cityPillLabel = computed(() => {
  const trimmed = city.value.trim()
  if (trimmed) return trimmed
  return props.external ? '选择城市' : '全部城市'
})

const budgetPillLabel = computed(() => {
  const value = Number(rent.value)
  if (!Number.isFinite(value) || value <= 0 || value >= UNLIMITED_BUDGET_CNY)
    return '不限预算'
  return `¥${formatAmount(value)} 内`
})

const leasePillLabel = computed(() => {
  const value = Number(lease.value)
  if (Number.isFinite(value) && value > 0) return `${value} 个月`
  return props.external ? '租期' : '不限租期'
})

const isBudgetActive = computed(() => {
  const value = Number(rent.value)
  return Number.isFinite(value) && value > 0 && value < UNLIMITED_BUDGET_CNY
})

const isLeaseActive = computed(() => {
  const value = Number(lease.value)
  return Number.isFinite(value) && value > 0
})

watch(
  () => [props.external, props.filters, props.candidateFilters] as const,
  ([external, filters, candidateFilters]) => {
    if (external) {
      city.value = filters?.city ?? '杭州'
      rent.value = filters?.max_monthly_rent_cny ?? 3500
      lease.value = filters?.lease_months ?? 6
    } else {
      city.value = candidateFilters?.city ?? ''
      rent.value = candidateFilters?.max_monthly_rent_cny ?? ''
      lease.value = candidateFilters?.lease_months ?? ''
      keywordText.value = candidateFilters?.keyword ?? ''
    }
  },
  { immediate: true },
)

watch(
  () => props.keyword,
  (value) => {
    if (value !== undefined && value !== keywordText.value) {
      keywordText.value = value
    }
  },
)

watch(city, (value) => {
  if (props.external) emit('cityChange', value.trim())
})

function emitExternalSearch() {
  const trimmedCity = city.value.trim() || '杭州'
  const parsedRent = Number(rent.value)
  const parsedLease = Number(lease.value)
  emit(
    'search',
    {
      city: trimmedCity,
      max_monthly_rent_cny:
        Number.isFinite(parsedRent) && parsedRent > 0
          ? parsedRent
          : UNLIMITED_BUDGET_CNY,
      lease_months:
        Number.isFinite(parsedLease) && parsedLease > 0 ? parsedLease : 6,
    },
    {
      keyword: keywordText.value.trim() || undefined,
    },
  )
}

function emitCandidateFilter() {
  const trimmedCity = city.value.trim() || null
  const parsedRent = Number(rent.value)
  const maxRent =
    Number.isFinite(parsedRent) &&
    parsedRent > 0 &&
    parsedRent < UNLIMITED_BUDGET_CNY
      ? parsedRent
      : null
  const parsedLease = Number(lease.value)
  const leaseMonths =
    Number.isFinite(parsedLease) && parsedLease > 0 ? parsedLease : null
  const kw = keywordText.value.trim() || null
  if (!trimmedCity && maxRent === null && leaseMonths === null && !kw) {
    emit('filterCandidates', null)
    emit('clear')
    return
  }
  emit('filterCandidates', {
    city: trimmedCity,
    max_monthly_rent_cny: maxRent,
    lease_months: leaseMonths,
    keyword: kw,
  })
}

function triggerApply() {
  if (props.external) {
    emitExternalSearch()
  } else {
    emitCandidateFilter()
  }
}

function submitSearch() {
  closePopover()
  triggerApply()
}

function clearKeyword() {
  keywordText.value = ''
  triggerApply()
  void nextTick(() => keywordInput.value?.focus())
}

function togglePopover(kind: PopoverKind) {
  if (openPopover.value === kind) {
    closePopover()
    return
  }
  openPopover.value = kind
  budgetError.value = ''
  leaseError.value = ''
  if (kind === 'city') {
    cityQuery.value = ''
    void nextTick(() => cityFilterInput.value?.focus())
  } else if (kind === 'budget') {
    const current = Number(rent.value)
    customBudget.value =
      Number.isFinite(current) && current > 0 && current < UNLIMITED_BUDGET_CNY
        ? String(current)
        : ''
  } else if (kind === 'lease') {
    const current = Number(lease.value)
    customLease.value =
      Number.isFinite(current) && current > 0 ? String(current) : ''
  }
}

function closePopover(restoreFocus = false) {
  const previous = openPopover.value
  if (!previous) return
  openPopover.value = null
  if (!restoreFocus) return
  const trigger =
    previous === 'city'
      ? cityTrigger.value
      : previous === 'budget'
        ? budgetTrigger.value
        : leaseTrigger.value
  void nextTick(() => trigger?.focus())
}

function selectCity(option: string) {
  city.value = option
  closePopover()
  triggerApply()
}

function applyCityFilterEnter() {
  const trimmed = cityQuery.value.trim()
  if (!trimmed) {
    if (!props.external) selectCity('')
    return
  }
  const exact = filteredCities.value.find((item) => item === trimmed)
  selectCity(exact ?? filteredCities.value[0] ?? trimmed)
}

function selectBudget(value: number) {
  rent.value = !props.external && value >= UNLIMITED_BUDGET_CNY ? '' : value
  budgetError.value = ''
  closePopover()
  triggerApply()
}

function applyCustomBudget() {
  const raw = String(customBudget.value ?? '').trim()
  if (!raw) {
    selectBudget(UNLIMITED_BUDGET_CNY)
    return
  }
  const parsed = Number(raw)
  if (
    !Number.isInteger(parsed) ||
    parsed < 1 ||
    parsed > UNLIMITED_BUDGET_CNY
  ) {
    budgetError.value = `请输入 1 到 ${formatAmount(UNLIMITED_BUDGET_CNY)} 的整数`
    return
  }
  selectBudget(parsed)
}

function selectLease(months: number | null) {
  lease.value = months ?? ''
  leaseError.value = ''
  closePopover()
  triggerApply()
}

function applyCustomLease() {
  const raw = String(customLease.value ?? '').trim()
  if (!raw && !props.external) {
    selectLease(null)
    return
  }
  const parsed = Number(raw)
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 120) {
    leaseError.value = '请输入 1 到 120 之间的月数'
    return
  }
  selectLease(parsed)
}

function handleDocumentPointerDown(event: PointerEvent) {
  if (!openPopover.value) return
  const target = event.target as Node | null
  if (target && barRoot.value?.contains(target)) return
  closePopover()
}

function handleDocumentKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && openPopover.value) {
    event.preventDefault()
    closePopover(true)
  }
}

onMounted(() => {
  document.addEventListener('pointerdown', handleDocumentPointerDown)
  document.addEventListener('keydown', handleDocumentKeydown)
})

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', handleDocumentPointerDown)
  document.removeEventListener('keydown', handleDocumentKeydown)
})
</script>

<template>
  <section
    ref="barRoot"
    class="search-bar-shell"
    :aria-label="external ? '平台房源筛选' : '候选房源筛选'"
  >
    <form class="search-pill-bar liquid-glass" @submit.prevent="submitSearch">
      <div class="search-segment search-segment-city">
        <button
          ref="cityTrigger"
          type="button"
          class="search-pill-trigger"
          :class="{
            'is-open': openPopover === 'city',
            'is-active': !external && Boolean(city.trim()),
          }"
          aria-haspopup="dialog"
          :aria-expanded="openPopover === 'city'"
          :aria-controls="cityPopoverId"
          @click="togglePopover('city')"
        >
          <MapPin :size="17" class="segment-icon" aria-hidden="true" />
          <span class="segment-value">{{ cityPillLabel }}</span>
          <ChevronDown
            :size="15"
            class="segment-chevron"
            :class="{ rotated: openPopover === 'city' }"
            aria-hidden="true"
          />
        </button>

        <div
          v-if="openPopover === 'city'"
          :id="cityPopoverId"
          class="filter-popover city-popover liquid-glass-panel"
          role="dialog"
          aria-label="选择城市"
        >
          <div class="popover-search-row">
            <Search :size="15" aria-hidden="true" />
            <input
              ref="cityFilterInput"
              v-model="cityQuery"
              type="text"
              maxlength="40"
              placeholder="搜索城市，如 上海"
              aria-label="搜索城市"
              @keydown.enter.prevent="applyCityFilterEnter"
            />
          </div>
          <div v-if="!external && !cityQuery.trim()" class="city-all-row">
            <button
              type="button"
              class="popover-option press"
              :aria-pressed="!city.trim()"
              @click="selectCity('')"
            >
              <span>全部城市</span>
              <Check v-if="!city.trim()" :size="14" aria-hidden="true" />
            </button>
          </div>
          <div
            v-if="filteredCities.length"
            class="city-grid"
            role="group"
            :aria-label="external ? '热门城市' : '可选城市'"
          >
            <button
              v-for="option in filteredCities"
              :key="option"
              type="button"
              class="popover-option press"
              :aria-pressed="city.trim() === option"
              @click="selectCity(option)"
            >
              <span>{{ option }}</span>
              <Check
                v-if="city.trim() === option"
                :size="14"
                aria-hidden="true"
              />
            </button>
          </div>
          <div v-else class="popover-empty">
            <p class="muted">未找到预设城市</p>
            <button
              type="button"
              class="secondary popover-apply-btn"
              @click="applyCityFilterEnter"
            >
              筛选「{{ cityQuery.trim() }}」
            </button>
          </div>
        </div>
      </div>

      <span class="search-divider" aria-hidden="true"></span>

      <div class="search-segment search-segment-keyword">
        <Search :size="17" class="keyword-icon" aria-hidden="true" />
        <input
          ref="keywordInput"
          v-model="keywordText"
          name="keyword"
          type="text"
          enterkeyhint="search"
          maxlength="40"
          class="keyword-inline-input"
          :placeholder="
            external ? '搜小区、地铁站、商圈…' : '搜标题、区域、地址…'
          "
          aria-label="关键词搜索"
          @focus="closePopover()"
        />
        <button
          v-if="keywordText"
          type="button"
          class="keyword-clear-btn"
          aria-label="清空关键词"
          @click="clearKeyword"
        >
          <X :size="15" aria-hidden="true" />
        </button>
      </div>

      <span class="search-divider desktop-only" aria-hidden="true"></span>

      <div class="search-segment search-segment-budget">
        <button
          ref="budgetTrigger"
          type="button"
          class="search-pill-trigger"
          :class="{
            'is-open': openPopover === 'budget',
            'is-active': isBudgetActive,
          }"
          aria-haspopup="dialog"
          :aria-expanded="openPopover === 'budget'"
          :aria-controls="budgetPopoverId"
          @click="togglePopover('budget')"
        >
          <span class="segment-value">{{ budgetPillLabel }}</span>
          <ChevronDown
            :size="15"
            class="segment-chevron"
            :class="{ rotated: openPopover === 'budget' }"
            aria-hidden="true"
          />
        </button>

        <div
          v-if="openPopover === 'budget'"
          :id="budgetPopoverId"
          class="filter-popover budget-popover liquid-glass-panel"
          role="dialog"
          aria-label="选择月租预算"
        >
          <p class="popover-title">月租上限</p>
          <div class="preset-grid" role="group" aria-label="快捷预算">
            <button
              v-for="preset in budgetPresets"
              :key="preset.value"
              type="button"
              class="popover-option press num"
              :aria-pressed="
                preset.value >= UNLIMITED_BUDGET_CNY
                  ? !isBudgetActive
                  : Number(rent) === preset.value
              "
              @click="selectBudget(preset.value)"
            >
              {{ preset.label }}
            </button>
          </div>
          <div class="popover-custom">
            <label class="popover-custom-label">
              <span>自定义上限（元/月）</span>
              <div class="popover-custom-row">
                <input
                  v-model="customBudget"
                  type="number"
                  inputmode="numeric"
                  class="no-spinner"
                  min="1"
                  :max="UNLIMITED_BUDGET_CNY"
                  placeholder="如 4000，留空不限"
                  @keydown.enter.prevent="applyCustomBudget"
                />
                <button
                  type="button"
                  class="popover-apply-btn"
                  @click="applyCustomBudget"
                >
                  应用
                </button>
              </div>
            </label>
            <p v-if="budgetError" class="popover-error" role="alert">
              {{ budgetError }}
            </p>
          </div>
        </div>
      </div>

      <span class="search-divider" aria-hidden="true"></span>

      <div class="search-segment search-segment-lease">
        <button
          ref="leaseTrigger"
          type="button"
          class="search-pill-trigger"
          :class="{
            'is-open': openPopover === 'lease',
            'is-active': !external && isLeaseActive,
          }"
          aria-haspopup="dialog"
          :aria-expanded="openPopover === 'lease'"
          :aria-controls="leasePopoverId"
          @click="togglePopover('lease')"
        >
          <span class="segment-value">{{ leasePillLabel }}</span>
          <ChevronDown
            :size="15"
            class="segment-chevron"
            :class="{ rotated: openPopover === 'lease' }"
            aria-hidden="true"
          />
        </button>

        <div
          v-if="openPopover === 'lease'"
          :id="leasePopoverId"
          class="filter-popover lease-popover liquid-glass-panel"
          role="dialog"
          aria-label="选择计划租期"
        >
          <p class="popover-title">计划租期</p>
          <div
            class="preset-grid preset-grid-2"
            role="group"
            aria-label="快捷租期"
          >
            <button
              v-if="!external"
              type="button"
              class="popover-option press"
              :aria-pressed="!isLeaseActive"
              @click="selectLease(null)"
            >
              不限租期
            </button>
            <button
              v-for="preset in leasePresets"
              :key="preset.value"
              type="button"
              class="popover-option press num"
              :aria-pressed="Number(lease) === preset.value"
              @click="selectLease(preset.value)"
            >
              {{ preset.label }}
            </button>
          </div>
          <div class="popover-custom">
            <label class="popover-custom-label">
              <span>自定义租期（月）</span>
              <div class="popover-custom-row">
                <input
                  v-model="customLease"
                  type="number"
                  inputmode="numeric"
                  class="no-spinner"
                  min="1"
                  max="120"
                  :placeholder="external ? '如 9' : '如 9，留空不限'"
                  @keydown.enter.prevent="applyCustomLease"
                />
                <button
                  type="button"
                  class="popover-apply-btn"
                  @click="applyCustomLease"
                >
                  应用
                </button>
              </div>
            </label>
            <p v-if="leaseError" class="popover-error" role="alert">
              {{ leaseError }}
            </p>
          </div>
        </div>
      </div>

      <button
        type="submit"
        class="search-submit-pill"
        :aria-label="
          external
            ? busy
              ? '正在搜索，点击重新搜索'
              : '搜索房源'
            : '筛选候选房源'
        "
      >
        <Loader2 v-if="busy" :size="18" class="spin-icon" aria-hidden="true" />
        <Search v-else :size="18" aria-hidden="true" />
        <span class="search-submit-label">{{
          external ? '搜索' : '筛选'
        }}</span>
      </button>
    </form>
  </section>
</template>
