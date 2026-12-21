<script setup lang="ts">
import {
  AlertCircle,
  CheckCircle2,
  Compass,
  Loader2,
  MapPin,
  Plug,
  RefreshCw,
  SearchX,
} from 'lucide-vue-next'
import {
  computed,
  onBeforeUnmount,
  onMounted,
  ref,
  useTemplateRef,
  watch,
} from 'vue'
import ListingCards from './ListingCards.vue'
import ListingSearchForm from './ListingSearchForm.vue'
import ListingSkeleton from './ListingSkeleton.vue'
import ListingSortControl from './ListingSortControl.vue'
import SourceAuthDialog from './SourceAuthDialog.vue'
import UiSelect, { type UiSelectOption } from './UiSelect.vue'
import {
  buildDistrictConfirmationPrompt,
  buildDistrictSearchBanner,
  effectiveWorkspaceDestination,
  resolveSaveMatchedKeyword,
  shouldSyncWorkspaceDestinationChange,
  type DistrictBannerActionKind,
} from './districtSearchDisplay'
import { ApiError } from './http'
import { sortListings, type ListingSort } from './listingDisplay'
import { useSlidingPill } from './useSlidingPill'
import {
  UNLIMITED_BUDGET_CNY,
  externalReferenceKey,
  fetchExternalListings,
  fetchExternalSources,
  formatAmount,
  formatSourceTime,
  rentQuoteConflictMessage,
  saveExternalListing,
  streamExternalListings,
  type AuthProvider,
  type DistrictSearchMeta,
  type EmptyReason,
  type ExternalProvider,
  type ExternalSearchOptions,
  type ExternalSourceMeta,
  type Listing,
  type ListingFilters,
  type SourceStatus,
} from './listings'

const props = defineProps<{
  active: boolean
  savedReferences: ReadonlySet<string>
  workspaceId: string
  workspaceCity?: string | null
  workspaceMaxRent?: number | null
  workspaceLeaseMonths?: number | null
  workspaceDestination?: string | null
}>()
const emit = defineEmits<{ saved: [listing: Listing] }>()

const defaultFilters: ListingFilters = {
  city: '杭州',
  max_monthly_rent_cny: 3500,
  lease_months: 6,
}

const formatShortTime = new Intl.DateTimeFormat('zh-CN', {
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
  timeZone: 'Asia/Shanghai',
})

const emptyMessages: Record<EmptyReason, string> = {
  no_city_matches: '该城市暂无符合条件的平台房源，试试更换城市或关键词。',
  over_budget: '当前预算内暂无挂牌房源，试试调高预算或选择不限预算。',
  lease_unconfirmed: '暂无已确认满足租期的房源。',
  lease_too_short: '预算内房源的最短租期均超过计划租期，试试调整租期。',
}

type PlatformScope = 'all' | ExternalProvider

interface PaginationState {
  page: number
  noMore: boolean
}

interface ToastAction {
  label: string
  provider: AuthProvider
}

function createInitialPagination(): Record<PlatformScope, PaginationState> {
  return {
    all: { page: 1, noMore: false },
    guanyu: { page: 1, noMore: false },
    fang: { page: 1, noMore: false },
    wellcee: { page: 1, noMore: false },
    anjuke: { page: 1, noMore: false },
    beike: { page: 1, noMore: false },
    lianjia: { page: 1, noMore: false },
  }
}

const city = ref(defaultFilters.city)
const filters = ref<ListingFilters>({ ...defaultFilters })
const lastOptions = ref<ExternalSearchOptions>({})
const sort = ref<ListingSort>('default')
const activePlatform = ref<PlatformScope>('all')

const sourceMetadata = ref<ExternalSourceMeta[]>([])
const supportedCities = ref<string[]>([])
const sourcesLoaded = ref(false)
const metadataCity = ref('')

const streaming = ref(false)
const revalidating = ref(false)
const hasCompletedOnce = ref(false)
const maxPage = 5
const paginationByScope = ref<Record<PlatformScope, PaginationState>>(
  createInitialPagination(),
)
const currentPage = computed(
  () => paginationByScope.value[activePlatform.value].page,
)
const noMorePages = computed(
  () => paginationByScope.value[activePlatform.value].noMore,
)
const loadingMore = ref(false)
const pendingProviders = ref<ExternalProvider[]>([])
const displayedMatches = ref<Listing[]>([])
const displayedPending = ref<Listing[]>([])
const displayedEmptyReason = ref<EmptyReason | null>(null)
const districtSearch = ref<DistrictSearchMeta | null>(null)
const selectedTargetDistrict = ref<string | null>(null)
const skipDistrictPriority = ref(false)
const confirmationDistrictSelection = ref('')
const sourceStatuses = ref<Partial<Record<ExternalProvider, SourceStatus>>>({})
const lastUpdatedAt = ref<string | null>(null)
const listingSourcePages = new Map<string, number>()

const error = ref('')
const refreshingId = ref('')
const savingIds = ref(new Set<string>())
const optimisticSaved = ref(new Set<string>())
const effectiveSavedReferences = computed(() => {
  const merged = new Set(props.savedReferences)
  for (const key of optimisticSaved.value) merged.add(key)
  return merged
})
const feedback = ref<
  Record<string, { kind: 'error' | 'warning' | 'saved'; text: string }>
>({})
const toast = ref<{
  kind: 'saved' | 'info'
  text: string
  link?: boolean
  action?: ToastAction
} | null>(null)

const authDialogOpen = ref(false)
const authInitialProvider = ref<AuthProvider | null>(null)
const platformTabsRef = useTemplateRef<HTMLElement>('platform-tabs-root')

let searchController: AbortController | undefined
let loadMoreController: AbortController | undefined
let sourcesController: AbortController | undefined
let revalidateController: AbortController | undefined
let revalidateTimer: ReturnType<typeof setTimeout> | undefined
let toastTimer: ReturnType<typeof setTimeout> | undefined

function setScopePagination(
  scope: PlatformScope,
  patch: Partial<PaginationState>,
) {
  paginationByScope.value = {
    ...paginationByScope.value,
    [scope]: {
      ...paginationByScope.value[scope],
      ...patch,
    },
  }
}

function resetAllPagination() {
  paginationByScope.value = createInitialPagination()
}

function hasAnyPaginatedScope() {
  return Object.values(paginationByScope.value).some((state) => state.page > 1)
}

function abortLoadMore() {
  loadMoreController?.abort()
  loadMoreController = undefined
  loadingMore.value = false
}

function recordListingPages(listings: readonly Listing[], page: number) {
  for (const item of listings) {
    if (!item.external_source) continue
    const refKey = externalReferenceKey(item.external_source)
    if (!listingSourcePages.has(refKey)) {
      listingSourcePages.set(refKey, page)
    }
  }
}

function stopRevalidateFollowUp() {
  if (revalidateTimer) clearTimeout(revalidateTimer)
  revalidateTimer = undefined
  revalidateController?.abort()
  revalidateController = undefined
}

function resetDistrictOverrides() {
  selectedTargetDistrict.value = null
  skipDistrictPriority.value = false
  confirmationDistrictSelection.value = ''
}

function activeSearchOptions(
  source: ExternalSearchOptions = lastOptions.value,
): Pick<
  ExternalSearchOptions,
  | 'keyword'
  | 'destination_address'
  | 'target_district'
  | 'skip_district_priority'
> {
  return {
    keyword: source.keyword,
    destination_address: source.destination_address || undefined,
    target_district: source.skip_district_priority
      ? undefined
      : source.target_district || undefined,
    skip_district_priority: source.skip_district_priority || undefined,
  }
}

function scheduleRevalidateFollowUp(
  criteria: ListingFilters,
  searchOptions: ExternalSearchOptions,
  attempt = 1,
) {
  stopRevalidateFollowUp()
  const delayMs = attempt === 1 ? 3500 : 5000
  revalidateTimer = setTimeout(() => {
    revalidateTimer = undefined
    const controller = new AbortController()
    revalidateController = controller
    void fetchExternalListings(criteria, {
      ...activeSearchOptions(searchOptions),
      signal: controller.signal,
    })
      .then((latest) => {
        if (controller.signal.aborted) return
        if (hasAnyPaginatedScope()) {
          revalidating.value = false
          return
        }
        displayedMatches.value = latest.matches
        displayedPending.value = latest.pending_confirmation
        displayedEmptyReason.value = latest.empty_reason
        if (latest.district_search !== undefined) {
          districtSearch.value = latest.district_search ?? null
        }
        listingSourcePages.clear()
        recordListingPages(latest.matches, 1)
        recordListingPages(latest.pending_confirmation, 1)
        if (latest.source_statuses?.length) {
          const nextStatuses: Partial<Record<ExternalProvider, SourceStatus>> =
            {}
          for (const status of latest.source_statuses) {
            nextStatuses[status.provider] = status
          }
          sourceStatuses.value = nextStatuses
        }
        lastUpdatedAt.value =
          latest.cached_at ??
          latest.source_statuses?.find((s) => s.updated_at)?.updated_at ??
          new Date().toISOString()
        if (latest.revalidating && attempt < 2) {
          scheduleRevalidateFollowUp(criteria, searchOptions, attempt + 1)
        } else {
          revalidating.value = false
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) revalidating.value = false
      })
      .finally(() => {
        if (revalidateController === controller) {
          revalidateController = undefined
        }
      })
  }, delayMs)
}

function showToast(
  text: string,
  kind: 'saved' | 'info' = 'saved',
  options?: { link?: boolean; action?: ToastAction } | boolean,
) {
  if (toastTimer) clearTimeout(toastTimer)
  const resolved =
    typeof options === 'boolean' ? { link: options } : (options ?? {})
  toast.value = {
    kind,
    text,
    link: resolved.link,
    action: resolved.action,
  }
  toastTimer = setTimeout(
    () => {
      toast.value = null
    },
    resolved.action ? 6500 : 4200,
  )
}

function triggerToastAction(action: ToastAction) {
  toast.value = null
  if (toastTimer) {
    clearTimeout(toastTimer)
    toastTimer = undefined
  }
  openAuthDialog(action.provider)
}

onBeforeUnmount(() => {
  searchController?.abort()
  loadMoreController?.abort()
  sourcesController?.abort()
  stopRevalidateFollowUp()
  if (toastTimer) clearTimeout(toastTimer)
})

function isAuthProvider(provider: ExternalProvider): provider is AuthProvider {
  return provider === 'anjuke' || provider === 'beike' || provider === 'lianjia'
}

async function loadSources(targetCity: string) {
  sourcesController?.abort()
  const controller = new AbortController()
  sourcesController = controller
  try {
    const response = await fetchExternalSources(
      targetCity || undefined,
      controller.signal,
    )
    if (controller.signal.aborted) return
    sourceMetadata.value = response.sources
    supportedCities.value = response.supported_cities
    metadataCity.value = targetCity
    sourcesLoaded.value = true
  } catch {
    if (!controller.signal.aborted) {
      metadataCity.value = ''
      sourcesLoaded.value = true
    }
  }
}

watch(
  city,
  (value) => {
    void loadSources(value)
  },
  { immediate: true },
)

const enabledSources = computed(() =>
  sourceMetadata.value.filter((source) => source.enabled),
)

const externalDisabled = computed(
  () => sourcesLoaded.value && enabledSources.value.length === 0,
)

const allListings = computed(() => [
  ...displayedMatches.value,
  ...displayedPending.value,
])

const countsByProvider = computed(() => {
  const counts: Partial<Record<ExternalProvider, number>> = {}
  for (const listing of allListings.value) {
    const provider = listing.external_source?.provider
    if (!provider) continue
    counts[provider] = (counts[provider] ?? 0) + 1
  }
  return counts
})

const platformTabs = computed(() => {
  const sources = enabledSources.value
  const items = sources.map((source) => {
    const status = sourceStatuses.value[source.provider]
    const count = countsByProvider.value[source.provider] ?? 0
    const isPending = pendingProviders.value.includes(source.provider)
    const unsupported =
      (metadataCity.value === filters.value.city && !source.supports_city) ||
      status?.status === 'unsupported_city'
    const needsVerification =
      status?.status === 'verification_required' ||
      status?.status === 'auth_required'
    const needsInitialConnect =
      metadataCity.value === filters.value.city &&
      source.supports_city &&
      source.requires_cookie &&
      !source.cookie_ready
    const needsAuth =
      !unsupported &&
      isAuthProvider(source.provider) &&
      (needsVerification || needsInitialConnect)
    const badgeLabel =
      status?.status === 'verification_required' ? '验证' : '连接'
    return {
      provider: source.provider,
      label: source.label,
      count,
      isPending,
      unsupported,
      needsAuth,
      badgeLabel,
      status,
    }
  })
  return items
})

const hasAuthAttention = computed(() =>
  platformTabs.value.some((tab) => tab.needsAuth),
)

const {
  activePillStyle: platformActivePillStyle,
  hoverPillStyle: platformHoverPillStyle,
  onPointerOver: onPlatformPointerOver,
  onPointerLeave: onPlatformPointerLeave,
} = useSlidingPill(platformTabsRef, {
  itemSelector: '[data-pill-item]',
  activeSelector: '[aria-selected="true"]',
  watchSources: [activePlatform, platformTabs, allListings],
})

const visibleListings = computed(() => {
  const base =
    activePlatform.value === 'all'
      ? allListings.value
      : allListings.value.filter(
          (item) => item.external_source?.provider === activePlatform.value,
        )
  return sortListings(base, sort.value)
})

const showColdSkeleton = computed(
  () => streaming.value && allListings.value.length === 0 && !error.value,
)

const showUpdatingOverlay = computed(
  () => streaming.value && allListings.value.length > 0,
)

const updatedLabel = computed(() => {
  if (streaming.value) return '正在同步…'
  if (revalidating.value) return '后台更新中…'
  if (!lastUpdatedAt.value) return ''
  const date = new Date(lastUpdatedAt.value)
  if (Number.isNaN(date.getTime())) return ''
  return `${formatShortTime.format(date)} 更新`
})

const updatedFullTitle = computed(() => {
  if (!lastUpdatedAt.value) return undefined
  const date = new Date(lastUpdatedAt.value)
  return Number.isNaN(date.getTime())
    ? undefined
    : `更新于 ${formatSourceTime.format(date)}`
})

const activeTabInfo = computed(() =>
  activePlatform.value === 'all'
    ? null
    : (platformTabs.value.find(
        (tab) => tab.provider === activePlatform.value,
      ) ?? null),
)

const canRelaxBudget = computed(
  () => filters.value.max_monthly_rent_cny < UNLIMITED_BUDGET_CNY,
)

const hasKeyword = computed(() => Boolean(lastOptions.value.keyword))

const confirmationPrompt = computed(() =>
  buildDistrictConfirmationPrompt(districtSearch.value),
)

const confirmationDistrictOptions = computed<UiSelectOption[]>(() =>
  (confirmationPrompt.value?.availableDistricts ?? []).map((district) => ({
    value: district,
    label: district,
  })),
)

const districtBanner = computed(() =>
  buildDistrictSearchBanner(districtSearch.value, sort.value),
)

function destinationForCity(targetCity: string): string | null {
  return effectiveWorkspaceDestination(
    targetCity,
    props.workspaceCity,
    props.workspaceDestination,
  )
}

function buildActiveDistrictOptions(
  targetCity: string,
  overrides: Partial<
    Pick<
      ExternalSearchOptions,
      'destination_address' | 'target_district' | 'skip_district_priority'
    >
  > = {},
): Pick<
  ExternalSearchOptions,
  'destination_address' | 'target_district' | 'skip_district_priority'
> {
  const destination =
    'destination_address' in overrides
      ? (overrides.destination_address ?? null)
      : destinationForCity(targetCity)
  const targetDistrict =
    'target_district' in overrides
      ? (overrides.target_district ?? null)
      : selectedTargetDistrict.value
  const skip =
    'skip_district_priority' in overrides
      ? Boolean(overrides.skip_district_priority)
      : skipDistrictPriority.value
  return {
    destination_address: destination || undefined,
    target_district: skip ? undefined : targetDistrict || undefined,
    skip_district_priority: skip || undefined,
  }
}

function openAuthDialog(provider: AuthProvider | null = null) {
  authInitialProvider.value = provider
  authDialogOpen.value = true
}

function closeAuthDialog() {
  authDialogOpen.value = false
  authInitialProvider.value = null
}

function selectPlatformTab(
  provider: PlatformScope,
  needsAuth = false,
  count = 0,
) {
  if (
    provider !== 'all' &&
    needsAuth &&
    count === 0 &&
    isAuthProvider(provider)
  ) {
    openAuthDialog(provider)
    return
  }
  if (activePlatform.value === provider) return
  abortLoadMore()
  activePlatform.value = provider
}

function mergeBuckets(
  matchesByProvider: Map<ExternalProvider, Listing[]>,
  pendingByProvider: Map<ExternalProvider, Listing[]>,
) {
  const matches: Listing[] = []
  const pending: Listing[] = []
  for (const items of matchesByProvider.values()) matches.push(...items)
  for (const items of pendingByProvider.values()) pending.push(...items)
  displayedMatches.value = matches
  displayedPending.value = pending
  listingSourcePages.clear()
  recordListingPages(matches, 1)
  recordListingPages(pending, 1)
}

async function search(
  criteria: ListingFilters,
  options: ExternalSearchOptions = {},
) {
  const cityChanged = criteria.city !== filters.value.city
  searchController?.abort()
  abortLoadMore()
  stopRevalidateFollowUp()
  const controller = new AbortController()
  searchController = controller

  filters.value = { ...criteria }
  city.value = criteria.city
  const resolvedOptions: ExternalSearchOptions = activeSearchOptions(options)
  lastOptions.value = resolvedOptions
  resetAllPagination()
  listingSourcePages.clear()
  if (cityChanged) {
    activePlatform.value = 'all'
    displayedMatches.value = []
    displayedPending.value = []
    displayedEmptyReason.value = null
    districtSearch.value = null
    sourceStatuses.value = {}
    lastUpdatedAt.value = null
  }

  streaming.value = true
  revalidating.value = false
  error.value = ''
  feedback.value = {}
  pendingProviders.value = enabledSources.value
    .filter((source) => source.supports_city)
    .map((source) => source.provider)

  const matchesByProvider = new Map<ExternalProvider, Listing[]>()
  const pendingByProvider = new Map<ExternalProvider, Listing[]>()
  let swappedToNewResults = false

  try {
    const finalResult = await streamExternalListings(
      criteria,
      {
        ...resolvedOptions,
        refresh: options.refresh,
        signal: controller.signal,
      },
      {
        onStarted(event) {
          if (controller.signal.aborted) return
          pendingProviders.value = [...event.providers]
        },
        onSource(event) {
          if (controller.signal.aborted) return
          sourceStatuses.value = {
            ...sourceStatuses.value,
            [event.provider]: event.status,
          }
          pendingProviders.value = pendingProviders.value.filter(
            (provider) => provider !== event.provider,
          )
          if (event.district_search) {
            districtSearch.value = event.district_search
          }
          if (event.status.updated_at) {
            lastUpdatedAt.value = event.status.updated_at
          }
          if (event.status.revalidating) {
            revalidating.value = true
          }
          matchesByProvider.set(event.provider, event.matches)
          pendingByProvider.set(event.provider, event.pending_confirmation)

          const incomingCount =
            event.matches.length + event.pending_confirmation.length
          if (swappedToNewResults || incomingCount > 0) {
            swappedToNewResults = true
            mergeBuckets(matchesByProvider, pendingByProvider)
          }
        },
      },
    )

    if (controller.signal.aborted) return

    districtSearch.value = finalResult.district_search ?? null
    if (districtSearch.value?.mode === 'district_confirmation_required') {
      confirmationDistrictSelection.value = ''
      displayedMatches.value = []
      displayedPending.value = []
      displayedEmptyReason.value = null
    } else {
      displayedMatches.value = finalResult.matches
      displayedPending.value = finalResult.pending_confirmation
      displayedEmptyReason.value = finalResult.empty_reason
    }
    listingSourcePages.clear()
    recordListingPages(displayedMatches.value, 1)
    recordListingPages(displayedPending.value, 1)
    revalidating.value = Boolean(finalResult.revalidating)
    if (finalResult.source_statuses?.length) {
      const nextStatuses: Partial<Record<ExternalProvider, SourceStatus>> = {}
      for (const status of finalResult.source_statuses) {
        nextStatuses[status.provider] = status
      }
      sourceStatuses.value = nextStatuses
    }
    lastUpdatedAt.value =
      finalResult.cached_at ??
      finalResult.source_statuses?.find((s) => s.updated_at)?.updated_at ??
      new Date().toISOString()
    pendingProviders.value = []
    hasCompletedOnce.value = true
    if (revalidating.value) {
      scheduleRevalidateFollowUp({ ...criteria }, { ...resolvedOptions })
    }
  } catch (cause) {
    if (
      controller.signal.aborted ||
      (cause instanceof Error && cause.name === 'AbortError')
    )
      return
    pendingProviders.value = []
    if (
      displayedMatches.value.some((item) => item.city !== criteria.city) ||
      displayedPending.value.some((item) => item.city !== criteria.city)
    ) {
      displayedMatches.value = []
      displayedPending.value = []
      displayedEmptyReason.value = null
    }
    if (cause instanceof ApiError) {
      error.value = cause.setupCommand
        ? `${cause.message.split('。')[0]}。`
        : cause.message
    } else {
      error.value = '暂时无法查询平台房源，请稍后重试。'
    }
  } finally {
    if (searchController === controller) {
      searchController = undefined
      streaming.value = false
    }
  }
}

function appendUniqueListings(
  existing: readonly Listing[],
  incoming: readonly Listing[],
) {
  const seen = new Set(existing.map((item) => item.id))
  const seenRefs = new Set(
    existing
      .map((item) =>
        item.external_source ? externalReferenceKey(item.external_source) : '',
      )
      .filter(Boolean),
  )
  const added: Listing[] = []
  for (const item of incoming) {
    const refKey = item.external_source
      ? externalReferenceKey(item.external_source)
      : ''
    if (seen.has(item.id) || (refKey && seenRefs.has(refKey))) continue
    seen.add(item.id)
    if (refKey) seenRefs.add(refKey)
    added.push(item)
  }
  return added
}

function describeAuthBlocked(statuses: readonly SourceStatus[]): {
  summary: string
  action?: ToastAction
} {
  const loginLabels = statuses
    .filter((s) => s.status === 'auth_required')
    .map((s) => s.label)
  const verifyLabels = statuses
    .filter((s) => s.status === 'verification_required')
    .map((s) => s.label)
  const parts: string[] = []
  if (loginLabels.length) parts.push(`${loginLabels.join('、')}需要登录`)
  if (verifyLabels.length) parts.push(`${verifyLabels.join('、')}需要安全验证`)

  const firstAuth = statuses.find((s) => isAuthProvider(s.provider))
  const action: ToastAction | undefined =
    firstAuth && isAuthProvider(firstAuth.provider)
      ? {
          label:
            firstAuth.status === 'verification_required' ? '去验证' : '去连接',
          provider: firstAuth.provider,
        }
      : undefined
  return { summary: parts.join('，'), action }
}

async function loadMore() {
  if (
    streaming.value ||
    loadingMore.value ||
    noMorePages.value ||
    currentPage.value >= maxPage
  ) {
    return
  }
  stopRevalidateFollowUp()
  revalidating.value = false
  abortLoadMore()

  const controller = new AbortController()
  loadMoreController = controller
  loadingMore.value = true
  const scope = activePlatform.value
  const nextPage = paginationByScope.value[scope].page + 1
  const providers = scope === 'all' ? undefined : [scope]

  try {
    const activeEffectiveDistricts = districtSearch.value?.effective_districts
      ?.length
      ? [...districtSearch.value.effective_districts]
      : undefined
    const nextResult = await fetchExternalListings(filters.value, {
      ...activeSearchOptions(),
      effective_districts: activeEffectiveDistricts,
      providers,
      page: nextPage,
      signal: controller.signal,
    })
    if (controller.signal.aborted) return

    const existingAll = allListings.value
    const addedMatches = appendUniqueListings(existingAll, nextResult.matches)
    const addedPending = appendUniqueListings(
      [...existingAll, ...addedMatches],
      nextResult.pending_confirmation,
    )
    if (addedMatches.length) {
      displayedMatches.value = [...displayedMatches.value, ...addedMatches]
      recordListingPages(addedMatches, nextPage)
    }
    if (addedPending.length) {
      displayedPending.value = [...displayedPending.value, ...addedPending]
      recordListingPages(addedPending, nextPage)
    }

    const totalAdded = addedMatches.length + addedPending.length
    const authBlockedList = (nextResult.source_statuses ?? []).filter(
      (status) =>
        status.status === 'auth_required' ||
        status.status === 'verification_required',
    )
    if (authBlockedList.length) {
      const nextStatuses = { ...sourceStatuses.value }
      for (const status of authBlockedList) {
        nextStatuses[status.provider] = status
      }
      sourceStatuses.value = nextStatuses
    }

    if (totalAdded > 0) {
      setScopePagination(scope, {
        page: nextPage,
        noMore: nextPage >= maxPage,
      })
      if (authBlockedList.length) {
        const { summary, action } = describeAuthBlocked(authBlockedList)
        showToast(
          `已加载第 ${nextPage} 页，新增 ${totalAdded} 套房源；${summary}`,
          'info',
          { action },
        )
      } else {
        showToast(`已加载第 ${nextPage} 页，新增 ${totalAdded} 套房源`, 'info')
      }
    } else if (authBlockedList.length) {
      const { summary, action } = describeAuthBlocked(authBlockedList)
      showToast(action ? `${summary}，点击右侧按钮一键完成` : summary, 'info', {
        action,
      })
    } else {
      setScopePagination(scope, { noMore: true })
      showToast('已加载当前筛选下的全部房源', 'info')
    }
  } catch (cause) {
    if (
      controller.signal.aborted ||
      (cause instanceof Error && cause.name === 'AbortError')
    ) {
      return
    }
    const isAuthWallError =
      cause instanceof ApiError &&
      (cause.code === 'source_auth_required' ||
        cause.code === 'source_verification_required' ||
        Boolean(cause.setupCommand))
    if (isAuthWallError) {
      const blockedStatus: 'auth_required' | 'verification_required' =
        cause.code === 'source_verification_required'
          ? 'verification_required'
          : 'auth_required'
      const actionLabel =
        blockedStatus === 'verification_required' ? '去验证' : '去连接'
      const reasonText =
        blockedStatus === 'verification_required' ? '需要安全验证' : '需要登录'

      if (scope !== 'all') {
        const meta = enabledSources.value.find((s) => s.provider === scope)
        const existingStatus = sourceStatuses.value[scope]
        const providerLabel = meta?.label ?? existingStatus?.label ?? scope
        sourceStatuses.value = {
          ...sourceStatuses.value,
          [scope]: {
            provider: scope,
            label: providerLabel,
            status: blockedStatus,
            count: countsByProvider.value[scope] ?? existingStatus?.count ?? 0,
            cache_status: existingStatus?.cache_status ?? 'none',
            updated_at: new Date().toISOString(),
            message: cause.message,
            setup_command:
              cause.setupCommand ??
              existingStatus?.setup_command ??
              meta?.setup_command ??
              null,
          },
        }
        const action: ToastAction | undefined = isAuthProvider(scope)
          ? { label: actionLabel, provider: scope }
          : undefined
        showToast(
          action
            ? `${providerLabel}翻页${reasonText}，点击右侧按钮一键完成`
            : `${providerLabel}翻页${reasonText}`,
          'info',
          { action },
        )
      } else {
        const fallbackAuth = enabledSources.value.find(
          (s) => s.supports_city && isAuthProvider(s.provider),
        )
        const action: ToastAction | undefined =
          fallbackAuth && isAuthProvider(fallbackAuth.provider)
            ? { label: actionLabel, provider: fallbackAuth.provider }
            : undefined
        showToast(`翻页${reasonText}，可在「平台连接」一键完成`, 'info', {
          action,
        })
      }
    } else {
      showToast(
        cause instanceof ApiError
          ? cause.message
          : '加载下一页失败，请稍后重试',
        'info',
      )
    }
  } finally {
    if (loadMoreController === controller) {
      loadMoreController = undefined
      loadingMore.value = false
    }
  }
}

async function refreshSingleProvider(provider: AuthProvider) {
  abortLoadMore()
  const currentFilters = { ...filters.value }
  const currentOptions: ExternalSearchOptions = activeSearchOptions()
  if (!pendingProviders.value.includes(provider)) {
    pendingProviders.value = [...pendingProviders.value, provider]
  }
  try {
    const partialResult = await streamExternalListings(
      currentFilters,
      {
        ...currentOptions,
        providers: [provider],
        refresh: true,
      },
      {
        onSource(event) {
          sourceStatuses.value = {
            ...sourceStatuses.value,
            [event.provider]: event.status,
          }
          if (!districtSearch.value && event.district_search) {
            districtSearch.value = event.district_search
          }
        },
      },
    )
    if (!districtSearch.value && partialResult.district_search) {
      districtSearch.value = partialResult.district_search
    }
    const keepOther = (item: Listing) =>
      item.external_source?.provider !== provider
    displayedMatches.value = [
      ...displayedMatches.value.filter(keepOther),
      ...partialResult.matches,
    ]
    displayedPending.value = [
      ...displayedPending.value.filter(keepOther),
      ...partialResult.pending_confirmation,
    ]
    const keyPrefix = `${provider}:`
    for (const key of Array.from(listingSourcePages.keys())) {
      if (key.startsWith(keyPrefix)) listingSourcePages.delete(key)
    }
    recordListingPages(partialResult.matches, 1)
    recordListingPages(partialResult.pending_confirmation, 1)
    setScopePagination(provider, { page: 1, noMore: false })
    setScopePagination('all', { noMore: false })
    if (partialResult.source_statuses?.length) {
      const next = { ...sourceStatuses.value }
      for (const status of partialResult.source_statuses) {
        next[status.provider] = status
      }
      sourceStatuses.value = next
    }
    lastUpdatedAt.value = partialResult.cached_at ?? new Date().toISOString()
    const added =
      partialResult.matches.length + partialResult.pending_confirmation.length
    const label =
      enabledSources.value.find((s) => s.provider === provider)?.label ??
      provider
    showToast(
      added > 0 ? `已连接${label}，同步了 ${added} 套房源` : `已连接${label}`,
      'info',
    )
  } catch {
    void search(currentFilters, { ...currentOptions, refresh: true })
  } finally {
    pendingProviders.value = pendingProviders.value.filter(
      (item) => item !== provider,
    )
  }
}

async function handleSourceConnected(provider: AuthProvider) {
  await loadSources(filters.value.city)
  void refreshSingleProvider(provider)
}

async function handleSourceDisconnected(provider: AuthProvider) {
  await loadSources(filters.value.city)
  const nextStatuses = { ...sourceStatuses.value }
  delete nextStatuses[provider]
  sourceStatuses.value = nextStatuses
  setScopePagination(provider, { page: 1, noMore: false })
  if (activePlatform.value === provider) selectPlatformTab('all')
}

async function save(listing: Listing, refresh = false) {
  if (!listing.external_source || savingIds.value.has(listing.id)) return
  const refKey = externalReferenceKey(listing.external_source)
  if (!refresh && effectiveSavedReferences.value.has(refKey)) return

  const selection = filters.value
  delete feedback.value[listing.id]
  const nextSaving = new Set(savingIds.value)
  nextSaving.add(listing.id)
  savingIds.value = nextSaving

  if (refresh) {
    refreshingId.value = listing.id
  } else {
    const nextOptimistic = new Set(optimisticSaved.value)
    nextOptimistic.add(refKey)
    optimisticSaved.value = nextOptimistic
    showToast(`已将「${listing.title}」加入候选`, 'saved', true)
  }

  try {
    const matchedKeywordPayload = resolveSaveMatchedKeyword(listing)
    const stored = await saveExternalListing(
      selection,
      listing.external_source.reference,
      {
        provider: listing.external_source.provider,
        keyword: lastOptions.value.keyword,
        ...matchedKeywordPayload,
        page: listingSourcePages.get(refKey) ?? 1,
        workspace_id: props.workspaceId,
        ...(refresh ? { refresh: true } : {}),
      },
    )
    const conflict = rentQuoteConflictMessage(stored)
    if (conflict) {
      let text = `已更新平台报价。${conflict}`
      if (
        selection.max_monthly_rent_cny < UNLIMITED_BUDGET_CNY &&
        stored.monthly_rent_cny > selection.max_monthly_rent_cny
      )
        text += `这条候选超出本次 ${formatAmount(selection.max_monthly_rent_cny)} 元预算，按该预算筛选时会被排除。`
      feedback.value[listing.id] = { kind: 'warning', text }
    } else if (refresh) {
      showToast('已更新候选报价', 'saved', true)
    }
    emit('saved', stored)
  } catch (cause) {
    if (!refresh) {
      const rolledBack = new Set(optimisticSaved.value)
      rolledBack.delete(refKey)
      optimisticSaved.value = rolledBack
      toast.value = null
    }
    feedback.value[listing.id] = {
      kind: 'error',
      text:
        cause instanceof ApiError ? cause.message : '保存失败，请稍后重试。',
    }
  } finally {
    const doneSaving = new Set(savingIds.value)
    doneSaving.delete(listing.id)
    savingIds.value = doneSaving
    if (refreshingId.value === listing.id) refreshingId.value = ''
    if (!refresh && props.savedReferences.has(refKey)) {
      const cleaned = new Set(optimisticSaved.value)
      cleaned.delete(refKey)
      optimisticSaved.value = cleaned
    }
  }
}

function relaxBudget() {
  hasUserSearched = true
  void search(
    { ...filters.value, max_monthly_rent_cny: UNLIMITED_BUDGET_CNY },
    {
      keyword: lastOptions.value.keyword,
      ...buildActiveDistrictOptions(filters.value.city),
    },
  )
}

function resetKeyword() {
  hasUserSearched = true
  void search(
    { ...filters.value },
    {
      keyword: undefined,
      ...buildActiveDistrictOptions(filters.value.city),
    },
  )
}

function pickCompanyDistrict(district: string) {
  const trimmed = district.trim()
  if (!trimmed) return
  confirmationDistrictSelection.value = trimmed
  selectedTargetDistrict.value = trimmed
  skipDistrictPriority.value = false
  hasUserSearched = true
  void search(
    { ...filters.value },
    {
      keyword: lastOptions.value.keyword,
      ...buildActiveDistrictOptions(filters.value.city, {
        target_district: trimmed,
        skip_district_priority: false,
      }),
    },
  )
}

function skipDistrictPriorityAndSearch() {
  skipDistrictPriority.value = true
  hasUserSearched = true
  void search(
    { ...filters.value },
    {
      keyword: lastOptions.value.keyword,
      ...buildActiveDistrictOptions(filters.value.city, {
        skip_district_priority: true,
      }),
    },
  )
}

function toggleDistrictPriority(kind: DistrictBannerActionKind) {
  if (kind === 'citywide') {
    skipDistrictPriorityAndSearch()
    return
  }
  skipDistrictPriority.value = false
  hasUserSearched = true
  void search(
    { ...filters.value },
    {
      keyword: lastOptions.value.keyword,
      ...buildActiveDistrictOptions(filters.value.city, {
        skip_district_priority: false,
      }),
    },
  )
}

let hasUserSearched = false

function buildWorkspaceFilters(): ListingFilters {
  return {
    city: props.workspaceCity?.trim() || defaultFilters.city,
    max_monthly_rent_cny:
      props.workspaceMaxRent && props.workspaceMaxRent > 0
        ? props.workspaceMaxRent
        : defaultFilters.max_monthly_rent_cny,
    lease_months:
      props.workspaceLeaseMonths && props.workspaceLeaseMonths > 0
        ? props.workspaceLeaseMonths
        : defaultFilters.lease_months,
  }
}

function syncFromWorkspace(force = false) {
  const next = buildWorkspaceFilters()
  const nextDestination = destinationForCity(next.city)
  const currentDestination = lastOptions.value.destination_address ?? null
  const changed =
    next.city !== filters.value.city ||
    next.max_monthly_rent_cny !== filters.value.max_monthly_rent_cny ||
    next.lease_months !== filters.value.lease_months ||
    nextDestination !== currentDestination
  if (!force && !changed) return
  city.value = next.city
  resetDistrictOverrides()
  void search(next, {
    keyword: undefined,
    destination_address: nextDestination,
    target_district: null,
    skip_district_priority: false,
  })
}

function handleUserSearch(
  criteria: ListingFilters,
  options?: ExternalSearchOptions,
) {
  hasUserSearched = true
  const cityChanged = criteria.city !== filters.value.city
  if (cityChanged) {
    resetDistrictOverrides()
  }
  void search(criteria, {
    keyword: options?.keyword,
    ...buildActiveDistrictOptions(criteria.city),
  })
}

watch(
  () => props.workspaceId,
  () => {
    const hadOverride = Boolean(
      lastOptions.value.keyword ||
      lastOptions.value.target_district ||
      lastOptions.value.skip_district_priority,
    )
    optimisticSaved.value = new Set()
    feedback.value = {}
    resetDistrictOverrides()
    districtSearch.value = null
    hasUserSearched = false
    syncFromWorkspace(hadOverride)
  },
)

watch(
  () => props.workspaceDestination,
  (nextValue, prevValue) => {
    if (
      !shouldSyncWorkspaceDestinationChange(
        prevValue,
        nextValue,
        hasUserSearched,
      )
    ) {
      return
    }
    resetDistrictOverrides()
    syncFromWorkspace(false)
  },
)

watch(
  [
    () => props.workspaceCity,
    () => props.workspaceMaxRent,
    () => props.workspaceLeaseMonths,
    () => props.workspaceDestination,
    sourcesLoaded,
  ],
  ([, , , , loaded]) => {
    if (!loaded || hasUserSearched) return
    syncFromWorkspace(false)
  },
)

onMounted(() => {
  const initialFilters = buildWorkspaceFilters()
  city.value = initialFilters.city
  void search(initialFilters, {
    destination_address: destinationForCity(initialFilters.city),
  })
})
</script>

<template>
  <section class="find-hero-banner" aria-labelledby="find-title">
    <img
      src="/hero-living.jpg"
      alt=""
      aria-hidden="true"
      class="find-hero-photo"
    />
    <div class="find-hero-scrim" aria-hidden="true"></div>
    <div class="shell find-hero-inner">
      <div class="find-hero-copy">
        <h1 id="find-title">找到合心意的房子</h1>
        <p>实时聚合平台房源、测算通勤与真实支出，把租房决策变轻松。</p>
      </div>

      <ListingSearchForm
        external
        :filters="filters"
        :keyword="lastOptions.keyword ?? ''"
        :supported-cities="supportedCities"
        :busy="streaming"
        @search="handleUserSearch"
        @city-change="city = $event"
      />
    </div>
  </section>

  <div class="external-search shell">
    <div
      v-if="toast"
      class="find-toast island"
      :class="`find-toast-${toast.kind}`"
      role="status"
      aria-live="polite"
    >
      <span class="live-dot" aria-hidden="true"></span>
      <CheckCircle2 :size="16" class="toast-icon" aria-hidden="true" />
      <span>{{ toast.text }}</span>
      <a v-if="toast.link" href="#candidates" class="toast-link">查看候选</a>
      <button
        v-if="toast.action"
        type="button"
        class="toast-link toast-action"
        @click="triggerToastAction(toast.action)"
      >
        {{ toast.action.label }}
      </button>
    </div>

    <div v-if="!externalDisabled" class="find-toolbar">
      <div
        ref="platform-tabs-root"
        class="platform-tabs sliding-pill-track"
        role="tablist"
        aria-label="按平台筛选已加载房源"
        @pointerover="onPlatformPointerOver"
        @pointerleave="onPlatformPointerLeave"
      >
        <span
          class="sliding-pill-hover"
          :style="platformHoverPillStyle"
          aria-hidden="true"
        ></span>
        <span
          class="sliding-pill-active"
          :style="platformActivePillStyle"
          aria-hidden="true"
        ></span>
        <button
          type="button"
          role="tab"
          data-pill-item
          class="platform-tab"
          :aria-selected="activePlatform === 'all'"
          @click="selectPlatformTab('all')"
        >
          <span>全部</span>
          <span
            v-if="allListings.length || hasCompletedOnce"
            class="tab-count num"
          >
            {{ allListings.length }}
          </span>
        </button>

        <button
          v-for="tab in platformTabs"
          :key="tab.provider"
          type="button"
          role="tab"
          data-pill-item
          class="platform-tab"
          :class="{
            'is-muted': tab.unsupported,
            'needs-auth': tab.needsAuth && tab.count === 0,
          }"
          :aria-selected="activePlatform === tab.provider"
          :disabled="tab.unsupported"
          @click="selectPlatformTab(tab.provider, tab.needsAuth, tab.count)"
        >
          <span
            v-if="tab.isPending"
            class="tab-live-dot"
            aria-hidden="true"
          ></span>
          <span>{{ tab.label }}</span>
          <span v-if="tab.needsAuth && tab.count === 0" class="tab-auth-pill">
            {{ tab.badgeLabel }}
          </span>
          <span v-else-if="tab.unsupported" class="tab-muted-tag">
            暂不支持
          </span>
          <span
            v-else-if="tab.count > 0 || (!tab.isPending && hasCompletedOnce)"
            class="tab-count num"
          >
            {{ tab.count }}
          </span>
        </button>
      </div>

      <div class="toolbar-utilities">
        <span
          v-if="updatedLabel"
          class="toolbar-timestamp num"
          :title="updatedFullTitle"
          role="status"
        >
          {{ updatedLabel }}
        </span>

        <button
          type="button"
          class="icon-button liquid-glass-control toolbar-icon-btn"
          aria-label="刷新最新房源"
          title="刷新最新房源"
          @click="search(filters, { ...lastOptions, refresh: true })"
        >
          <RefreshCw
            :size="16"
            :class="{ 'spin-icon': streaming || revalidating }"
            aria-hidden="true"
          />
        </button>

        <ListingSortControl v-model="sort" />

        <button
          type="button"
          class="liquid-glass-control toolbar-auth-btn"
          :class="{ 'has-attention': hasAuthAttention }"
          @click="openAuthDialog(null)"
        >
          <Plug :size="15" aria-hidden="true" />
          <span>平台连接</span>
          <span
            v-if="hasAuthAttention"
            class="attention-dot"
            aria-hidden="true"
          ></span>
        </button>
      </div>
    </div>

    <div
      v-if="!externalDisabled && districtBanner && !confirmationPrompt"
      class="district-banner"
      :class="`district-banner--${districtBanner.mode}`"
      role="status"
      aria-live="polite"
    >
      <div class="district-banner-main">
        <Compass :size="15" class="district-banner-icon" aria-hidden="true" />
        <span class="district-banner-scope">{{
          districtBanner.scopeText
        }}</span>
        <span
          v-if="districtBanner.fallbackNote"
          class="district-banner-fallback"
        >
          {{ districtBanner.fallbackNote }}
        </span>
        <span v-if="districtBanner.sortLabel" class="district-banner-sort">
          {{ districtBanner.sortLabel }}
        </span>
      </div>
      <button
        v-if="districtBanner.toggleAction"
        type="button"
        class="secondary district-banner-toggle"
        :disabled="streaming"
        @click="toggleDistrictPriority(districtBanner.toggleAction.kind)"
      >
        {{ districtBanner.toggleAction.label }}
      </button>
    </div>

    <div
      v-if="!externalDisabled && error && allListings.length === 0"
      class="find-empty-state find-error-state"
      role="alert"
    >
      <AlertCircle :size="28" aria-hidden="true" />
      <h2>房源查询遇到问题</h2>
      <p class="muted">{{ error }}</p>
      <div class="empty-actions">
        <button
          type="button"
          @click="search(filters, { ...lastOptions, refresh: true })"
        >
          重试查询
        </button>
        <button type="button" class="secondary" @click="openAuthDialog(null)">
          <Plug :size="16" aria-hidden="true" />
          管理平台连接
        </button>
      </div>
    </div>

    <section
      v-else-if="!externalDisabled && showColdSkeleton"
      class="find-results"
      aria-label="正在加载平台房源"
    >
      <ListingSkeleton message="正在查询平台房源…" />
    </section>

    <section
      v-else-if="!externalDisabled"
      class="find-results"
      :class="{ 'is-updating': showUpdatingOverlay }"
      aria-label="平台房源列表"
    >
      <p
        v-if="error && allListings.length > 0"
        class="inline-error-bar"
        role="alert"
      >
        <AlertCircle :size="16" aria-hidden="true" />
        <span>{{ error }}</span>
      </p>

      <div
        v-if="confirmationPrompt"
        class="district-confirm-bar"
        role="region"
        aria-labelledby="district-confirm-title"
      >
        <div class="district-confirm-copy">
          <div class="district-confirm-head">
            <MapPin
              :size="18"
              class="district-confirm-icon"
              aria-hidden="true"
            />
            <h2 id="district-confirm-title">{{ confirmationPrompt.title }}</h2>
          </div>
          <p class="muted">{{ confirmationPrompt.description }}</p>
        </div>
        <div class="district-confirm-actions">
          <UiSelect
            v-if="confirmationDistrictOptions.length"
            v-model="confirmationDistrictSelection"
            :options="confirmationDistrictOptions"
            placeholder="选择公司所在行政区"
            aria-label="选择公司所在行政区"
            variant="field"
            :disabled="streaming"
            @update:model-value="pickCompanyDistrict"
          />
          <button
            type="button"
            class="secondary district-confirm-skip"
            :disabled="streaming"
            @click="skipDistrictPriorityAndSearch"
          >
            {{ confirmationPrompt.skipLabel }}
          </button>
        </div>
      </div>

      <div
        v-else-if="visibleListings.length === 0 && hasCompletedOnce"
        class="find-empty-state"
        role="status"
      >
        <SearchX :size="32" aria-hidden="true" />
        <template v-if="activeTabInfo?.needsAuth">
          <h2>{{ activeTabInfo.label }}尚未连接</h2>
          <p class="muted">
            连接{{ activeTabInfo.label }}后即可查看{{
              filters.city
            }}的实时在租房源。
          </p>
          <div class="empty-actions">
            <button
              type="button"
              @click="
                isAuthProvider(activeTabInfo.provider) &&
                openAuthDialog(activeTabInfo.provider)
              "
            >
              <Plug :size="16" aria-hidden="true" />
              去登录连接
            </button>
            <button
              type="button"
              class="secondary"
              @click="selectPlatformTab('all')"
            >
              查看全部平台
            </button>
          </div>
        </template>
        <template v-else>
          <h2>暂未找到符合条件的房源</h2>
          <p class="muted">
            {{
              displayedEmptyReason
                ? emptyMessages[displayedEmptyReason]
                : '试试放宽预算上限、清空关键词或切换其他平台。'
            }}
          </p>
          <div class="empty-actions">
            <button v-if="canRelaxBudget" type="button" @click="relaxBudget">
              不限预算查看
            </button>
            <button
              v-if="hasKeyword"
              type="button"
              class="secondary"
              @click="resetKeyword"
            >
              清空关键词
            </button>
            <button
              v-if="activePlatform !== 'all'"
              type="button"
              class="secondary"
              @click="selectPlatformTab('all')"
            >
              查看全部平台
            </button>
          </div>
        </template>
      </div>

      <ListingCards
        v-else-if="visibleListings.length > 0"
        :active="active"
        :listings="visibleListings"
        :saved-references="effectiveSavedReferences"
        :busy="!!refreshingId"
        :saving-id="refreshingId"
        external-search
        @save="save"
        @refresh="save($event, true)"
      >
        <template #after-actions="{ listing }">
          <div
            v-if="feedback[listing.id]"
            class="card-feedback"
            :class="`feedback-${feedback[listing.id]?.kind}`"
          >
            <p
              :role="
                feedback[listing.id]?.kind === 'error' ? 'alert' : 'status'
              "
            >
              {{ feedback[listing.id]?.text }}
            </p>
            <a
              v-if="feedback[listing.id]?.kind !== 'error'"
              href="#candidates"
              class="text-action"
              >查看候选</a
            >
          </div>
        </template>
      </ListingCards>

      <div
        v-if="
          !confirmationPrompt &&
          visibleListings.length > 0 &&
          hasCompletedOnce &&
          !streaming
        "
        class="find-load-more"
      >
        <button
          v-if="!noMorePages && currentPage < maxPage"
          type="button"
          class="secondary find-load-more-btn"
          :disabled="loadingMore"
          @click="loadMore"
        >
          <Loader2
            v-if="loadingMore"
            :size="16"
            class="spin-icon"
            aria-hidden="true"
          />
          <span>{{
            loadingMore
              ? `正在加载第 ${currentPage + 1} 页…`
              : `加载更多房源（第 ${currentPage + 1} 页）`
          }}</span>
        </button>
        <p v-else class="field-note find-load-more-done">
          已展示当前条件下的全部已加载房源（共 {{ visibleListings.length }} 套）
        </p>
      </div>
    </section>

    <template v-if="externalDisabled">
      <slot />
    </template>
  </div>

  <SourceAuthDialog
    v-if="authDialogOpen"
    :city="filters.city"
    :sources="enabledSources"
    :source-statuses="sourceStatuses"
    :initial-provider="authInitialProvider"
    @closed="closeAuthDialog"
    @connected="handleSourceConnected"
    @disconnected="handleSourceDisconnected"
  />
</template>
