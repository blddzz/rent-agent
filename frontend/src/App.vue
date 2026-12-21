<script setup lang="ts">
import {
  ArrowLeft,
  CalendarDays,
  ChartNoAxesColumn,
  Check,
  ChevronDown,
  FolderKanban,
  Heart,
  MessageCircle,
  Monitor,
  Moon,
  Plus,
  Scale,
  Search,
  Settings2,
  Sun,
  X,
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
import AgentWorkspace from './AgentWorkspace.vue'
import EvaluationReport from './EvaluationReport.vue'
import ExternalListingSearch from './ExternalListingSearch.vue'
import ListingCards from './ListingCards.vue'
import ListingComparison from './ListingComparison.vue'
import ListingCorrectionDialog from './ListingCorrectionDialog.vue'
import ListingImportForm from './ListingImportForm.vue'
import ListingSearchForm from './ListingSearchForm.vue'
import ListingSkeleton from './ListingSkeleton.vue'
import ListingSortControl from './ListingSortControl.vue'
import ViewingSchedule from './ViewingSchedule.vue'
import WorkspaceDialog from './WorkspaceDialog.vue'
import { ApiError } from './http'
import { sortListings, type ListingSort } from './listingDisplay'
import {
  deleteListing,
  externalReferenceKey,
  fetchListings,
  filterCandidateListings,
  formatAmount,
  maxComparedListings,
  seedDemoListings,
  type CandidateFilters,
  type EmptyReason,
  type Listing,
  type ListingSearchResult,
} from './listings'
import {
  fetchWorkspaces,
  readSavedWorkspaceId,
  saveWorkspaceId,
  type Workspace,
} from './workspaces'
import { useTheme } from './theme'
import { useSlidingPill } from './useSlidingPill'

type ListingState =
  | { status: 'loading' | 'error' }
  | { status: 'ready'; result: ListingSearchResult }

const emptyMessages: Record<EmptyReason, string> = {
  no_city_matches: '该城市暂无候选房源。',
  over_budget: '该城市暂无月租在预算内的房源。',
  lease_unconfirmed: '暂无已确认满足租期的房源，租期缺失的房源可在下方查看。',
  lease_too_short: '预算内房源的最短租期均超过你的计划租期。',
}
const state = ref<ListingState>({ status: 'loading' })
const activeFilters = ref<CandidateFilters | null>(null)
const sort = ref<ListingSort>('default')
const candidateCities = computed(() => {
  const seen = new Set<string>()
  for (const item of catalog.value.values()) {
    if (item.city) seen.add(item.city)
  }
  return [...seen]
})
const activeFilterSummary = computed(() => {
  const f = activeFilters.value
  if (!f) return ''
  const parts: string[] = []
  if (f.city) parts.push(f.city)
  if (f.keyword) parts.push(`关键词「${f.keyword}」`)
  if (f.max_monthly_rent_cny !== null)
    parts.push(`月租上限 ${formatAmount(f.max_monthly_rent_cny)} 元`)
  if (f.lease_months !== null) parts.push(`计划租期 ${f.lease_months} 个月`)
  return parts.join(' · ')
})
const candidateMatches = computed(() => {
  if (state.value.status !== 'ready') return []
  const listings = [...state.value.result.matches].sort(
    (a, b) =>
      Number(a.source_kind === 'demo') - Number(b.source_kind === 'demo'),
  )
  return sortListings(listings, sort.value)
})

const workspaces = ref<Workspace[]>([])
const activeWorkspaceId = ref<string>(readSavedWorkspaceId() ?? 'default')
const activeWorkspace = computed(
  () =>
    workspaces.value.find((ws) => ws.id === activeWorkspaceId.value) ??
    workspaces.value[0] ??
    null,
)
const wsMenuOpen = ref(false)
const wsMenuRoot = useTemplateRef<HTMLElement>('ws-switcher-root')
const workspaceDialogOpen = ref(false)
const editingWorkspace = ref<Workspace | null>(null)

const catalog = ref(new Map<string, Listing>())
const catalogStatus = ref<'loading' | 'ready' | 'error'>('loading')
const workspaceListings = computed(() => [...catalog.value.values()])
const candidateCount = computed(() => catalog.value.size)
const sampleListings = computed(() =>
  [...catalog.value.values()]
    .filter((item) => item.source_kind === 'demo')
    .slice(0, 3),
)
const savedReferences = computed(
  () =>
    new Set(
      [...catalog.value.values()].flatMap((listing) =>
        listing.external_source
          ? [externalReferenceKey(listing.external_source)]
          : [],
      ),
    ),
)
const selectionKey = 'rent-agent-comparison'
const selection = ref(readSelection())
const selectedIds = computed(() => new Set(selection.value))
const selected = computed(() =>
  selection.value.flatMap((id) => {
    const listing = catalog.value.get(id)
    return listing ? [listing] : []
  }),
)

const editing = ref<Listing | null>(null)
const showImport = ref(false)
const savedMessage = ref('')
const candidateActionError = ref('')
const removingListingId = ref('')
const seedingDemo = ref(false)
const destinations = {
  '#find': 'find',
  '#candidates': 'candidates',
  '#compare': 'compare',
  '#viewings': 'viewings',
  '#agent': 'agent',
  '#evaluation': 'evaluation',
} as const
type Page = (typeof destinations)[keyof typeof destinations]
const navItems = [
  { page: 'find', label: '找房', icon: Search },
  { page: 'candidates', label: '候选', icon: Heart },
  { page: 'agent', label: '对话', icon: MessageCircle },
  { page: 'viewings', label: '看房日程', icon: CalendarDays },
] as const
const page = ref<Page>(readPage())
const { theme, themeLabel, nextThemeLabel, cycleTheme } = useTheme()
const themeIcon = computed(() =>
  theme.value === 'light' ? Sun : theme.value === 'dark' ? Moon : Monitor,
)
const navRef = useTemplateRef<HTMLElement>('app-nav-root')
const {
  activePillStyle: navActivePillStyle,
  hoverPillStyle: navHoverPillStyle,
  onPointerOver: onNavPointerOver,
  onPointerLeave: onNavPointerLeave,
} = useSlidingPill(navRef, {
  itemSelector: '[data-pill-item]',
  activeSelector: '[aria-current]',
  watchSources: [page, candidateCount],
})
const pageTitles: Record<Page, string> = {
  find: '找房',
  candidates: '候选房源',
  compare: '比较房源',
  viewings: '看房日程',
  agent: '租房对话',
  evaluation: '评测结果',
}
const viewingListingId = ref('')
let latestRequest = 0
let latestCatalog = 0
let latestWorkspacesRefresh = 0

function readSelection(): string[] {
  try {
    const ids: unknown = JSON.parse(
      sessionStorage.getItem(selectionKey) ?? '[]',
    )
    if (Array.isArray(ids)) {
      return [
        ...new Set(
          ids.filter((id): id is string => typeof id === 'string' && !!id),
        ),
      ].slice(0, maxComparedListings)
    }
  } catch {
    // Browser storage may be unavailable or contain an outdated value.
  }
  return []
}

watch(
  selection,
  (ids) => {
    try {
      sessionStorage.setItem(selectionKey, JSON.stringify(ids))
    } catch {
      // In-memory comparison remains available if browser storage is blocked.
    }
  },
  { flush: 'sync' },
)

function readPage(): Page {
  return (
    destinations[window.location.hash as keyof typeof destinations] ?? 'find'
  )
}

async function syncPage() {
  const destination = readPage()
  if (destination === page.value) return
  const previous = page.value
  showImport.value = false
  editing.value = null
  page.value = destination
  if (destination !== 'viewings') viewingListingId.value = ''
  if (destination === 'candidates') void refreshCandidates()
  if (destination === 'find' && previous === 'agent') void refreshCandidates()
  if (
    destination === 'compare' &&
    selectedIds.value.size &&
    !selected.value.length &&
    catalogStatus.value !== 'loading'
  ) {
    void refreshCatalog()
  }
  await nextTick()
  window.scrollTo(0, 0)
  focusMain()
}

function focusMain() {
  document
    .querySelector<HTMLElement>(`main[data-page="${page.value}"]`)
    ?.focus({ preventScroll: true })
}

function openViewings(listing: Listing) {
  viewingListingId.value = listing.id
  window.location.hash = '#viewings'
}

function toggleListing(listing: Listing) {
  if (selectedIds.value.has(listing.id)) {
    selection.value = selection.value.filter((id) => id !== listing.id)
  } else if (selection.value.length < maxComparedListings) {
    selection.value = [...selection.value, listing.id]
  }
}

async function clearComparison() {
  selection.value = []
  await nextTick()
  focusMain()
}

function openCorrection(listing: Listing) {
  savedMessage.value = ''
  editing.value = listing
}

function applyCorrection(listing: Listing) {
  savedMessage.value = `已保存「${listing.title}」的修正。`
  void refreshCandidates()
}

function listingImported(message: string) {
  candidateActionError.value = ''
  savedMessage.value = message
  void refreshCandidates()
  void refreshWorkspaces()
}

async function handleRemoveListing(listing: Listing) {
  if (removingListingId.value) return
  removingListingId.value = listing.id
  candidateActionError.value = ''
  savedMessage.value = ''
  try {
    await deleteListing(listing.id, activeWorkspaceId.value)
    const nextCatalog = new Map(catalog.value)
    nextCatalog.delete(listing.id)
    catalog.value = nextCatalog
    if (selection.value.includes(listing.id)) {
      selection.value = selection.value.filter((id) => id !== listing.id)
    }
    if (editing.value?.id === listing.id) editing.value = null
    savedMessage.value = `已将「${listing.title}」从候选列表移除。`
    await refreshCandidates()
    void refreshWorkspaces()
  } catch (cause) {
    candidateActionError.value =
      cause instanceof ApiError
        ? cause.message
        : '移除候选房源失败，请稍后重试。'
  } finally {
    removingListingId.value = ''
  }
}

async function handleSeedDemoListings() {
  if (seedingDemo.value) return
  seedingDemo.value = true
  candidateActionError.value = ''
  savedMessage.value = ''
  try {
    await seedDemoListings(activeWorkspaceId.value)
    savedMessage.value = '已导入 6 套演示样本房源，体验完可随时单条移除。'
    await loadListings(null)
    void refreshWorkspaces()
  } catch (cause) {
    candidateActionError.value =
      cause instanceof ApiError
        ? cause.message
        : '导入演示房源失败，请稍后重试。'
  } finally {
    seedingDemo.value = false
  }
}

function externalSaved(listing: Listing) {
  catalog.value.set(listing.id, listing)
  void refreshCandidates()
  void refreshWorkspaces()
}

function handleAgentListingsChanged() {
  void refreshCandidates()
  void refreshWorkspaces()
}

async function refreshWorkspaces() {
  const token = ++latestWorkspacesRefresh
  try {
    const list = await fetchWorkspaces()
    if (token !== latestWorkspacesRefresh) return
    workspaces.value = list
    if (list.length && !list.some((ws) => ws.id === activeWorkspaceId.value)) {
      const fallback = list.find((ws) => ws.id === 'default')?.id ?? list[0].id
      selectWorkspace(fallback)
    }
  } catch {
    // Keep existing workspace state if list refresh fails.
  }
}

function selectWorkspace(nextId: string) {
  wsMenuOpen.value = false
  if (nextId === activeWorkspaceId.value) return
  activeWorkspaceId.value = nextId
  saveWorkspaceId(nextId)
  selection.value = []
  activeFilters.value = null
  savedMessage.value = ''
  candidateActionError.value = ''
  viewingListingId.value = ''
  editing.value = null
  showImport.value = false
  void loadListings(null)
}

function openWorkspaceDialog(workspace: Workspace | null) {
  wsMenuOpen.value = false
  editingWorkspace.value = workspace
  workspaceDialogOpen.value = true
}

function handleWorkspaceSaved(saved: Workspace, isNew: boolean) {
  const exists = workspaces.value.some((ws) => ws.id === saved.id)
  workspaces.value = exists
    ? workspaces.value.map((ws) => (ws.id === saved.id ? saved : ws))
    : [saved, ...workspaces.value]
  if (isNew) {
    selectWorkspace(saved.id)
  }
  void refreshWorkspaces()
}

function handleWorkspaceDeleted(deletedId: string) {
  const remaining = workspaces.value.filter((ws) => ws.id !== deletedId)
  workspaces.value = remaining
  if (activeWorkspaceId.value === deletedId) {
    const fallback =
      remaining.find((ws) => ws.id === 'default')?.id ??
      remaining[0]?.id ??
      'default'
    selectWorkspace(fallback)
  }
  void refreshWorkspaces()
}

function handleHeaderPointerDown(event: PointerEvent) {
  if (!wsMenuOpen.value) return
  const target = event.target as Node | null
  if (target && wsMenuRoot.value?.contains(target)) return
  wsMenuOpen.value = false
}

function handleHeaderKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape' && wsMenuOpen.value) {
    wsMenuOpen.value = false
  }
}

async function loadCatalog() {
  const request = ++latestCatalog
  const wsId = activeWorkspaceId.value
  catalogStatus.value = 'loading'
  try {
    const result = await fetchListings(null, wsId)
    if (request === latestCatalog && wsId === activeWorkspaceId.value) {
      catalog.value = new Map(
        result.matches.map((listing) => [listing.id, listing]),
      )
      const valid = selection.value.filter((id) => catalog.value.has(id))
      if (valid.length !== selection.value.length) selection.value = valid
      catalogStatus.value = 'ready'
    }
    return result
  } catch (cause) {
    if (request === latestCatalog && wsId === activeWorkspaceId.value)
      catalogStatus.value = 'error'
    throw cause
  }
}

function refreshCatalog() {
  return loadCatalog().catch(() => undefined)
}

async function loadListings(filters = activeFilters.value) {
  activeFilters.value = filters
  const request = ++latestRequest
  const wsId = activeWorkspaceId.value
  state.value = { status: 'loading' }
  try {
    let result: ListingSearchResult
    if (!filters) {
      result = await loadCatalog()
    } else if (
      filters.city &&
      filters.max_monthly_rent_cny !== null &&
      filters.lease_months !== null &&
      !filters.keyword
    ) {
      result = await fetchListings(
        {
          city: filters.city,
          max_monthly_rent_cny: filters.max_monthly_rent_cny,
          lease_months: filters.lease_months,
        },
        wsId,
      )
    } else {
      const all =
        catalogStatus.value === 'ready'
          ? [...catalog.value.values()]
          : (await loadCatalog()).matches
      result = filterCandidateListings(all, filters)
    }
    if (request === latestRequest && wsId === activeWorkspaceId.value)
      state.value = { status: 'ready', result }
  } catch {
    if (request === latestRequest && wsId === activeWorkspaceId.value)
      state.value = { status: 'error' }
  }
}

function refreshCandidates() {
  if (!activeFilters.value) return loadListings(null)
  return Promise.all([refreshCatalog(), loadListings()])
}

onMounted(() => {
  window.addEventListener('hashchange', syncPage)
  document.addEventListener('pointerdown', handleHeaderPointerDown)
  document.addEventListener('keydown', handleHeaderKeydown)
  void (async () => {
    try {
      const list = await fetchWorkspaces()
      workspaces.value = list
      const savedId = readSavedWorkspaceId()
      const resolvedId =
        (savedId && list.some((ws) => ws.id === savedId) ? savedId : null) ??
        list.find((ws) => ws.id === 'default')?.id ??
        list[0]?.id ??
        'default'
      if (resolvedId !== activeWorkspaceId.value) {
        activeWorkspaceId.value = resolvedId
      }
      saveWorkspaceId(resolvedId)
    } catch {
      // Fallback to activeWorkspaceId ('default') if workspace API is temporarily unavailable.
    }
    void loadListings()
  })()
})
onBeforeUnmount(() => {
  window.removeEventListener('hashchange', syncPage)
  document.removeEventListener('pointerdown', handleHeaderPointerDown)
  document.removeEventListener('keydown', handleHeaderKeydown)
})
watch(
  page,
  (current) => {
    document.title = `${pageTitles[current]} · 租房 Agent`
  },
  { immediate: true },
)
</script>

<template>
  <header class="app-header">
    <div class="app-header-glass liquid-glass" aria-hidden="true"></div>
    <button type="button" class="skip-link" @click="focusMain">
      跳到页面内容
    </button>
    <div class="shell app-bar">
      <div class="app-brand-group">
        <a href="#find" class="app-name">
          <span class="taste-mark" aria-hidden="true"></span>
          <span class="app-name-text">租房 Agent</span>
        </a>

        <div ref="ws-switcher-root" class="ws-switcher">
          <button
            type="button"
            class="ws-switcher-pill liquid-glass-control"
            :class="{ 'is-open': wsMenuOpen }"
            aria-haspopup="menu"
            :aria-expanded="wsMenuOpen"
            aria-label="切换工作区"
            @click="wsMenuOpen = !wsMenuOpen"
          >
            <FolderKanban :size="14" class="ws-pill-icon" aria-hidden="true" />
            <span class="ws-pill-label">{{
              activeWorkspace?.name ?? '默认工作区'
            }}</span>
            <span
              v-if="activeWorkspace?.pending_count"
              class="ws-pill-dot"
              aria-label="有待审批操作"
            ></span>
            <ChevronDown
              :size="14"
              class="ws-pill-chevron"
              :class="{ rotated: wsMenuOpen }"
              aria-hidden="true"
            />
          </button>

          <div
            v-if="wsMenuOpen"
            class="ws-popover liquid-glass-panel"
            role="menu"
            aria-label="工作区列表"
          >
            <div class="ws-popover-header">
              <span>找房工作区</span>
              <span class="ws-popover-count num">{{ workspaces.length }}</span>
            </div>

            <ul class="ws-popover-list" role="list">
              <li
                v-for="ws in workspaces"
                :key="ws.id"
                class="ws-popover-row press"
                :class="{ 'is-active': ws.id === activeWorkspaceId }"
              >
                <button
                  type="button"
                  role="menuitemradio"
                  class="ws-popover-item"
                  :aria-checked="ws.id === activeWorkspaceId"
                  @click="selectWorkspace(ws.id)"
                >
                  <span class="ws-item-top">
                    <span class="ws-item-name">{{ ws.name }}</span>
                    <span v-if="ws.city" class="ws-item-city">{{
                      ws.city
                    }}</span>
                    <span
                      v-if="ws.pending_count"
                      class="ws-pill-dot"
                      title="有待审批操作"
                    ></span>
                  </span>
                  <span class="ws-item-meta num">
                    {{ ws.session_count }} 对话 · {{ ws.listing_count }} 候选
                    <template v-if="ws.max_monthly_rent_cny">
                      · ¥{{ formatAmount(ws.max_monthly_rent_cny) }}/月
                    </template>
                  </span>
                </button>
                <div class="ws-row-trail">
                  <Check
                    v-if="ws.id === activeWorkspaceId"
                    :size="14"
                    class="ws-item-check"
                    aria-hidden="true"
                  />
                  <button
                    type="button"
                    class="ws-item-edit"
                    :title="`编辑「${ws.name}」`"
                    :aria-label="`编辑「${ws.name}」`"
                    @click.stop="openWorkspaceDialog(ws)"
                  >
                    <Settings2 :size="14" aria-hidden="true" />
                  </button>
                </div>
              </li>
            </ul>

            <div class="ws-popover-footer">
              <button
                type="button"
                class="ws-popover-create press"
                @click="openWorkspaceDialog(null)"
              >
                <Plus :size="15" aria-hidden="true" />
                新建工作区
              </button>
            </div>
          </div>
        </div>
      </div>
      <nav
        ref="app-nav-root"
        class="app-nav sliding-pill-track"
        aria-label="主导航"
        @pointerover="onNavPointerOver"
        @pointerleave="onNavPointerLeave"
      >
        <span
          class="sliding-pill-hover"
          :style="navHoverPillStyle"
          aria-hidden="true"
        ></span>
        <span
          class="sliding-pill-active"
          :style="navActivePillStyle"
          aria-hidden="true"
        ></span>
        <a
          v-for="item in navItems"
          :key="item.page"
          data-pill-item
          :href="`#${item.page}`"
          :aria-current="
            page === item.page
              ? 'page'
              : page === 'compare' && item.page === 'candidates'
                ? 'location'
                : undefined
          "
        >
          <component :is="item.icon" :size="17" aria-hidden="true" />
          <span>{{ item.label }}</span>
          <span
            v-if="item.page === 'candidates' && candidateCount"
            class="nav-count num"
            :aria-label="`${candidateCount} 套候选`"
            >{{ candidateCount }}</span
          >
        </a>
      </nav>
      <div class="app-actions">
        <a
          href="#evaluation"
          class="app-utility"
          :aria-current="page === 'evaluation' ? 'page' : undefined"
          aria-label="评测结果"
          title="评测结果"
          ><ChartNoAxesColumn :size="17" aria-hidden="true" /><span
            class="app-utility-label"
            >评测结果</span
          ></a
        >
        <button
          type="button"
          class="theme-toggle liquid-glass-control"
          :aria-label="`当前外观：${themeLabel}，点击切换为${nextThemeLabel}`"
          :title="`外观：${themeLabel}（点击切换为${nextThemeLabel}）`"
          @click="cycleTheme"
        >
          <span :key="theme" class="theme-ico" aria-hidden="true">
            <component :is="themeIcon" :size="16" />
          </span>
        </button>
      </div>
    </div>
  </header>

  <div
    v-if="selected.length && (page === 'find' || page === 'candidates')"
    class="compare-tray island"
  >
    <span class="compare-tray-status num" role="status">
      <span class="live-dot" aria-hidden="true"></span>
      已选 {{ selectedIds.size }} / {{ maxComparedListings }} 套
    </span>
    <a href="#compare" class="button-link"
      ><Scale :size="16" aria-hidden="true" /> 查看比较</a
    >
    <button
      type="button"
      class="icon-button tray-clear"
      aria-label="清空比较选择"
      @click="clearComparison"
    >
      <X :size="17" aria-hidden="true" />
    </button>
  </div>

  <main
    v-show="page === 'find'"
    class="find-page"
    data-page="find"
    tabindex="-1"
  >
    <ExternalListingSearch
      :active="page === 'find'"
      :saved-references="savedReferences"
      :workspace-id="activeWorkspaceId"
      :workspace-city="activeWorkspace?.city ?? null"
      :workspace-max-rent="activeWorkspace?.max_monthly_rent_cny ?? null"
      :workspace-lease-months="activeWorkspace?.lease_months ?? null"
      :workspace-destination="activeWorkspace?.destination_address ?? null"
      @saved="externalSaved"
    >
      <section
        v-if="sampleListings.length"
        class="results sample-results shell"
        aria-labelledby="samples-title"
      >
        <div class="section-heading">
          <div>
            <h2 id="samples-title">演示房源</h2>
            <p class="muted">合成演示样本 · 租金为示例值</p>
          </div>
          <a href="#candidates" class="text-action">浏览候选房源</a>
        </div>
        <ListingCards
          :active="page === 'find'"
          :listings="sampleListings"
          :selected-ids="selectedIds"
          :removing-id="removingListingId"
          @toggle="toggleListing"
          @edit="openCorrection"
          @viewing="openViewings"
          @remove="handleRemoveListing"
        />
      </section>
    </ExternalListingSearch>
  </main>

  <main
    v-show="page === 'candidates'"
    class="shell"
    data-page="candidates"
    tabindex="-1"
  >
    <div class="intro page-heading">
      <div>
        <h1>候选房源</h1>
        <p>查看已保存的房源，核对信息后比较或安排看房。</p>
      </div>
      <button type="button" @click="showImport = true">
        <Plus :size="19" aria-hidden="true" /> 添加房源
      </button>
    </div>

    <ListingSearchForm
      v-if="candidateCount > 0 || activeFilters !== null"
      :busy="state.status === 'loading'"
      :candidate-filters="activeFilters"
      :candidate-cities="candidateCities"
      @filter-candidates="loadListings"
      @clear="loadListings(null)"
    />
    <ListingImportForm
      v-if="showImport"
      :filtered="activeFilters !== null"
      :workspace-id="activeWorkspaceId"
      :default-city="activeWorkspace?.city ?? ''"
      @imported="listingImported"
      @closed="showImport = false"
    />
    <p v-if="savedMessage" class="form-feedback saved-feedback" role="status">
      {{ savedMessage }}
    </p>
    <p
      v-if="candidateActionError"
      class="form-feedback form-error"
      role="alert"
    >
      {{ candidateActionError }}
    </p>
    <section class="results" aria-labelledby="results-title">
      <div class="section-heading">
        <div>
          <h2 id="results-title">
            {{ activeFilters ? '筛选结果' : '全部候选' }}
          </h2>
          <p v-if="activeFilters" class="muted">
            {{ activeFilterSummary }}
            <button
              type="button"
              class="text-action candidate-clear-filter-btn"
              @click="loadListings(null)"
            >
              清空筛选
            </button>
          </p>
        </div>
        <div class="section-tools">
          <p v-if="state.status === 'ready'" class="result-count" role="status">
            {{ state.result.matches.length }} 套
          </p>
          <ListingSortControl v-if="candidateCount > 0" v-model="sort" />
        </div>
      </div>

      <ListingSkeleton
        v-if="state.status === 'loading'"
        message="正在加载房源…"
      />
      <div v-else-if="state.status === 'error'" class="notice">
        <p role="alert">房源加载失败，请稍后重试。</p>
        <button type="button" @click="loadListings()">重新加载</button>
      </div>
      <template v-else-if="state.status === 'ready'">
        <div
          v-if="state.result.matches.length === 0 && !activeFilters"
          class="notice candidates-empty-state"
          role="status"
        >
          <p class="candidates-empty-title">当前工作区还没有候选房源</p>
          <p class="candidates-empty-desc">
            你可以先去「找房」页搜索并收藏心仪房源，也可以手动补录中介发来的房源文字或截图，再统一比较租金与通勤。
          </p>
          <div class="candidates-empty-actions">
            <a href="#find" class="button-link">
              <Search :size="16" aria-hidden="true" /> 去搜索平台房源
            </a>
            <button type="button" class="secondary" @click="showImport = true">
              <Plus :size="16" aria-hidden="true" /> 手动补录房源
            </button>
          </div>
          <p class="candidates-empty-demo">
            <button
              type="button"
              class="text-action"
              :disabled="seedingDemo"
              @click="handleSeedDemoListings"
            >
              {{
                seedingDemo
                  ? '正在导入 6 套演示样本…'
                  : '想先试用比较与看房功能？导入 6 套演示样本'
              }}
            </button>
          </p>
        </div>
        <p
          v-else-if="state.result.matches.length === 0"
          class="notice"
          role="status"
        >
          {{
            state.result.empty_reason
              ? emptyMessages[state.result.empty_reason]
              : '暂无候选房源。'
          }}
        </p>
        <ListingCards
          v-else
          :active="page === 'candidates'"
          :listings="candidateMatches"
          :selected-ids="selectedIds"
          :removing-id="removingListingId"
          @toggle="toggleListing"
          @edit="openCorrection"
          @viewing="openViewings"
          @remove="handleRemoveListing"
        />
      </template>
    </section>

    <section
      v-if="
        state.status === 'ready' && state.result.pending_confirmation.length
      "
      class="results pending-results"
      aria-labelledby="pending-title"
    >
      <div class="section-heading">
        <div>
          <h2 id="pending-title">租期待确认</h2>
          <p class="muted">符合城市和月租条件，最短租期未知。</p>
        </div>
        <p class="result-count" role="status">
          {{ state.result.pending_confirmation.length }} 套
        </p>
      </div>
      <ListingCards
        :active="page === 'candidates'"
        :listings="sortListings(state.result.pending_confirmation, sort)"
        :selected-ids="selectedIds"
        :removing-id="removingListingId"
        @toggle="toggleListing"
        @edit="openCorrection"
        @viewing="openViewings"
        @remove="handleRemoveListing"
      />
    </section>
  </main>

  <main
    v-show="page === 'compare'"
    class="shell"
    data-page="compare"
    tabindex="-1"
  >
    <div class="intro">
      <a href="#candidates" class="text-action"
        ><ArrowLeft :size="16" aria-hidden="true" /> 返回候选房源</a
      >
      <h1>比较房源</h1>
    </div>
    <div v-if="selectedIds.size && !selected.length" class="notice">
      <template v-if="catalogStatus === 'error'">
        <p role="alert">比较选择恢复失败，请重新读取候选房源。</p>
        <button type="button" @click="refreshCatalog">重新读取</button>
      </template>
      <p v-else role="status">正在恢复比较选择…</p>
    </div>
    <ListingComparison
      v-else
      :selected="selected"
      :active="page === 'compare'"
      @edit="openCorrection"
      @remove="toggleListing"
    />
  </main>

  <ViewingSchedule
    v-if="page === 'viewings'"
    :initial-listing-id="viewingListingId"
    :workspace-id="activeWorkspaceId"
  />
  <AgentWorkspace
    v-if="page === 'agent'"
    :workspaces="workspaces"
    :active-workspace="activeWorkspace"
    :workspace-id="activeWorkspaceId"
    :workspace-listings="workspaceListings"
    :saved-references="savedReferences"
    @select-workspace="selectWorkspace"
    @open-workspace-dialog="openWorkspaceDialog"
    @sessions-changed="refreshWorkspaces"
    @listings-updated="handleAgentListingsChanged"
    @remove-listing="handleRemoveListing"
    @workspace-updated="refreshWorkspaces"
  />
  <EvaluationReport v-if="page === 'evaluation'" />

  <ListingCorrectionDialog
    v-if="editing"
    :listing="editing"
    @saved="applyCorrection"
    @closed="editing = null"
  />

  <WorkspaceDialog
    v-if="workspaceDialogOpen"
    :workspace="editingWorkspace"
    :can-delete="workspaces.length > 1"
    @saved="handleWorkspaceSaved"
    @deleted="handleWorkspaceDeleted"
    @closed="workspaceDialogOpen = false"
  />
</template>
