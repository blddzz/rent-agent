<script setup lang="ts">
import {
  CalendarDays,
  Check,
  ExternalLink,
  Heart,
  Loader2,
  MapPin,
  Navigation,
  Scale,
  TrainFront,
  Trash2,
} from 'lucide-vue-next'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import ListingDetailDialog from './ListingDetailDialog.vue'
import ListingPhoto from './ListingPhoto.vue'
import {
  formatListingProximityBadge,
  formatMatchTierBadge,
  type ListingProximityBadge,
  type TierBadge,
} from './districtSearchDisplay'
import { cleanListingTags, listingFloor, sourceLabels } from './listingDisplay'
import {
  displayRent,
  externalReferenceKey,
  formatSourceTime,
  isSafeHttpUrl,
  isSnapshotFallback,
  maxComparedListings,
  rentQuoteConflictMessage,
  snapshotFallbackMessage,
  usesSourceRange,
  type Listing,
} from './listings'

const props = defineProps<{
  active: boolean
  listings: Listing[]
  selectedIds?: ReadonlySet<string>
  savedReferences?: ReadonlySet<string>
  externalSearch?: boolean
  busy?: boolean
  savingId?: string
  removingId?: string
}>()
const emit = defineEmits<{
  toggle: [listing: Listing]
  edit: [listing: Listing]
  viewing: [listing: Listing]
  save: [listing: Listing]
  refresh: [listing: Listing]
  remove: [listing: Listing]
}>()
const details = ref<Listing | null>(null)
const confirmRemoveId = ref<string | null>(null)
const poppingIds = ref(new Set<string>())
const popTimers = new Map<string, ReturnType<typeof setTimeout>>()

function triggerSave(listing: Listing) {
  const next = new Set(poppingIds.value)
  next.add(listing.id)
  poppingIds.value = next
  const existing = popTimers.get(listing.id)
  if (existing) clearTimeout(existing)
  popTimers.set(
    listing.id,
    setTimeout(() => {
      const cleaned = new Set(poppingIds.value)
      cleaned.delete(listing.id)
      poppingIds.value = cleaned
      popTimers.delete(listing.id)
    }, 420),
  )
  emit('save', listing)
}

onBeforeUnmount(() => {
  for (const timer of popTimers.values()) clearTimeout(timer)
  popTimers.clear()
})

watch(
  () => props.active,
  (active) => {
    if (!active) {
      details.value = null
      confirmRemoveId.value = null
    }
  },
)

watch(
  () => props.listings,
  (next) => {
    if (
      confirmRemoveId.value &&
      !next.some((item) => item.id === confirmRemoveId.value)
    ) {
      confirmRemoveId.value = null
    }
  },
)

function confirmRemove(listing: Listing) {
  confirmRemoveId.value = null
  emit('remove', listing)
}

function saved(listing: Listing) {
  return (
    !!listing.external_source &&
    !!props.savedReferences?.has(externalReferenceKey(listing.external_source))
  )
}

function compareLimit(listing: Listing) {
  return (
    !!props.selectedIds &&
    props.selectedIds.size >= maxComparedListings &&
    !props.selectedIds.has(listing.id)
  )
}

function externalMetaParts(listing: Listing) {
  const parts: { text: string; muted?: boolean }[] = []
  const place = [listing.city, listing.district].filter(Boolean).join(' · ')
  if (place) parts.push({ text: place })
  if (listing.layout) parts.push({ text: listing.layout })
  if (listing.area_sqm !== null) parts.push({ text: `${listing.area_sqm}㎡` })
  const floor = listingFloor(listing)
  if (floor) {
    parts.push({ text: floor })
  }
  if (listing.min_lease_months !== null) {
    parts.push({ text: `${listing.min_lease_months}个月起租` })
  } else {
    parts.push({ text: '租期详询', muted: true })
  }
  return parts
}

function listingHighlightTags(listing: Listing) {
  return cleanListingTags(listing.external_source?.tags, 4)
}

const districtBadgesById = computed(() => {
  const map = new Map<
    string,
    { tier: TierBadge | null; proximity: ListingProximityBadge | null }
  >()
  for (const listing of props.listings) {
    const tier = formatMatchTierBadge(listing.external_source)
    const proximity = formatListingProximityBadge(listing.external_source)
    if (tier || proximity) {
      map.set(listing.id, { tier, proximity })
    }
  }
  return map
})
</script>

<template>
  <ul class="listing-grid" role="list">
    <li
      v-for="(listing, cardIndex) in listings"
      :key="listing.id"
      class="listing press"
      :class="{
        'listing-external-card': externalSearch,
        'feed-in': cardIndex < 8,
      }"
      :style="cardIndex < 8 ? { '--feed-i': cardIndex } : undefined"
    >
      <div
        class="listing-media"
        :class="{ 'is-clickable': externalSearch }"
        @click="externalSearch && (details = listing)"
      >
        <ListingPhoto
          :src="listing.external_source?.photo_url"
          :title="listing.title"
        />
        <span class="badge media-badge">{{
          listing.source_kind === 'external'
            ? listing.source_name
            : sourceLabels[listing.source_kind]
        }}</span>
        <button
          v-if="externalSearch"
          type="button"
          class="icon-button liquid-glass-control save-toggle"
          :class="{
            'is-saved': saved(listing),
            'is-saving': savingId === listing.id,
            'is-popping': poppingIds.has(listing.id),
          }"
          :aria-label="
            savingId === listing.id
              ? `正在保存：${listing.title}`
              : saved(listing)
                ? `已在候选：${listing.title}`
                : `加入候选：${listing.title}`
          "
          :aria-pressed="saved(listing)"
          :disabled="busy || saved(listing)"
          :title="saved(listing) ? '已在候选' : '加入候选'"
          @click.stop="triggerSave(listing)"
        >
          <Loader2
            v-if="savingId === listing.id"
            :size="18"
            class="spin-icon"
            aria-hidden="true"
          />
          <Heart
            v-else
            :size="18"
            :fill="saved(listing) ? 'currentColor' : 'none'"
            aria-hidden="true"
          />
        </button>
        <button
          v-else
          type="button"
          class="icon-button liquid-glass-control compare-toggle"
          :aria-label="`加入比较：${listing.title}`"
          :aria-pressed="selectedIds?.has(listing.id) ?? false"
          :disabled="compareLimit(listing)"
          @click="emit('toggle', listing)"
        >
          <Check
            v-if="selectedIds?.has(listing.id)"
            :size="19"
            aria-hidden="true"
          />
          <Scale v-else :size="19" aria-hidden="true" />
        </button>
      </div>

      <div v-if="externalSearch" class="listing-body listing-body-external">
        <div class="listing-price">
          <p class="rent num">
            <strong>¥{{ displayRent(listing) }}</strong>
            <span>/月</span>
            <span
              v-if="usesSourceRange(listing)"
              class="rent-range-note"
              title="按平台报价区间上限参与预算比较"
              >· 区间报价</span
            >
          </p>
          <div v-if="listing.rent_quote_conflict" class="badge-row">
            <span
              class="badge badge-error"
              :title="rentQuoteConflictMessage(listing)"
              >报价冲突</span
            >
          </div>
        </div>

        <div
          v-if="districtBadgesById.has(listing.id)"
          class="listing-district-row"
        >
          <span
            v-if="districtBadgesById.get(listing.id)?.tier"
            class="listing-tier-badge"
            :class="`tier-${districtBadgesById.get(listing.id)?.tier?.tone}`"
          >
            {{ districtBadgesById.get(listing.id)?.tier?.label }}
          </span>
          <span
            v-if="districtBadgesById.get(listing.id)?.proximity?.distanceLabel"
            class="listing-proximity-badge num"
          >
            <Navigation :size="12" aria-hidden="true" />
            {{ districtBadgesById.get(listing.id)?.proximity?.distanceLabel }}
          </span>
          <span
            v-if="districtBadgesById.get(listing.id)?.proximity?.commuteLabel"
            class="listing-proximity-badge num"
          >
            <TrainFront :size="12" aria-hidden="true" />
            {{ districtBadgesById.get(listing.id)?.proximity?.commuteLabel }}
          </span>
        </div>

        <h3 class="listing-title-wrap">
          <button
            type="button"
            class="listing-title-button"
            @click="details = listing"
          >
            <span>{{ listing.title }}</span>
          </button>
        </h3>

        <p class="listing-summary-line">
          <template
            v-for="(part, index) in externalMetaParts(listing)"
            :key="`${listing.id}-meta-${index}`"
          >
            <span v-if="index > 0" class="meta-dot" aria-hidden="true">·</span>
            <span :class="{ 'meta-muted': part.muted }">{{ part.text }}</span>
          </template>
        </p>

        <ul
          v-if="listingHighlightTags(listing).length"
          class="listing-tags"
          role="list"
          aria-label="房源亮点标签"
        >
          <li
            v-for="(tag, tagIndex) in listingHighlightTags(listing)"
            :key="`${listing.id}-tag-${tagIndex}-${tag}`"
            class="listing-tag-chip"
            :title="tag"
          >
            {{ tag }}
          </li>
        </ul>

        <slot name="after-actions" :listing="listing" />
      </div>

      <div v-else class="listing-body">
        <div class="listing-price">
          <p class="rent num">
            <strong>¥{{ displayRent(listing) }}</strong> <span>/月</span>
          </p>
          <div
            v-if="
              usesSourceRange(listing) ||
              listing.min_lease_months === null ||
              listing.rent_quote_conflict ||
              isSnapshotFallback(listing)
            "
            class="badge-row"
          >
            <span v-if="usesSourceRange(listing)" class="badge"
              >按上限比较</span
            >
            <span
              v-if="listing.min_lease_months === null"
              class="badge badge-warning"
              >租期待确认</span
            >
            <span
              v-if="isSnapshotFallback(listing)"
              class="badge badge-warning"
              :title="snapshotFallbackMessage(listing)"
              >快照待核实</span
            >
            <span
              v-if="listing.rent_quote_conflict"
              class="badge badge-error"
              :title="rentQuoteConflictMessage(listing)"
              >报价冲突</span
            >
          </div>
        </div>
        <h3>
          <button
            type="button"
            class="listing-title-button"
            @click="details = listing"
          >
            <span>{{ listing.title }}</span>
          </button>
        </h3>
        <p class="listing-meta">
          <MapPin :size="16" aria-hidden="true" />
          <span>{{
            [listing.city, listing.district].filter(Boolean).join(' · ')
          }}</span>
        </p>
        <ul class="listing-specs" role="list" aria-label="房源规格">
          <li v-if="listing.layout">{{ listing.layout }}</li>
          <li v-if="listing.area_sqm !== null">{{ listing.area_sqm }} ㎡</li>
          <li v-if="listingFloor(listing)">
            {{ listingFloor(listing) }}
          </li>
          <li v-if="listing.min_lease_months !== null">
            最短 {{ listing.min_lease_months }} 个月
          </li>
          <li
            v-if="Object.keys(listing.confirmed_fields).length"
            class="badge-success"
          >
            有已确认字段
          </li>
        </ul>
        <ul
          v-if="listingHighlightTags(listing).length"
          class="listing-tags"
          role="list"
          aria-label="房源亮点标签"
        >
          <li
            v-for="(tag, tagIndex) in listingHighlightTags(listing)"
            :key="`${listing.id}-candidate-tag-${tagIndex}-${tag}`"
            class="listing-tag-chip"
            :title="tag"
          >
            {{ tag }}
          </li>
        </ul>
        <p
          v-if="isSnapshotFallback(listing)"
          class="listing-snapshot-caveat"
          role="note"
        >
          {{ snapshotFallbackMessage(listing) }}
        </p>
        <div class="provenance">
          <a
            v-if="
              listing.external_source &&
              isSafeHttpUrl(listing.external_source.url)
            "
            :href="listing.external_source.url"
            target="_blank"
            rel="noopener noreferrer"
          >
            {{ listing.source_name }}原始页面
            <ExternalLink :size="14" aria-hidden="true" />
          </a>
          <span v-else>{{ listing.source_name }}</span>
          <time
            v-if="listing.external_source"
            :datetime="listing.external_source.queried_at"
          >
            查询于
            {{
              formatSourceTime.format(
                new Date(listing.external_source.queried_at),
              )
            }}
          </time>
          <time v-else :datetime="listing.snapshot_date"
            >快照 {{ listing.snapshot_date }}</time
          >
        </div>
        <div class="listing-actions">
          <template v-if="confirmRemoveId === listing.id">
            <div
              class="listing-remove-confirm"
              role="group"
              aria-label="确认移除房源"
            >
              <span class="listing-remove-label">确认移出候选？</span>
              <div class="listing-remove-buttons">
                <button
                  type="button"
                  class="listing-remove-danger"
                  :disabled="removingId === listing.id"
                  @click="confirmRemove(listing)"
                >
                  {{ removingId === listing.id ? '移除中…' : '确认移除' }}
                </button>
                <button
                  type="button"
                  class="secondary"
                  :disabled="removingId === listing.id"
                  @click="confirmRemoveId = null"
                >
                  取消
                </button>
              </div>
            </div>
          </template>
          <template v-else>
            <button
              type="button"
              class="secondary"
              :aria-label="`查看详情 ${listing.title}`"
              @click="details = listing"
            >
              查看详情
            </button>
            <button
              type="button"
              class="secondary"
              :aria-label="`核对 ${listing.title}`"
              @click="emit('edit', listing)"
            >
              核对信息
            </button>
            <button
              type="button"
              class="secondary"
              :aria-label="`安排看房 ${listing.title}`"
              @click="emit('viewing', listing)"
            >
              <CalendarDays :size="16" aria-hidden="true" /> 看房
            </button>
            <button
              type="button"
              class="secondary listing-remove-btn"
              :aria-label="`移除候选 ${listing.title}`"
              title="从候选移除"
              :disabled="removingId === listing.id"
              @click="confirmRemoveId = listing.id"
            >
              <Loader2
                v-if="removingId === listing.id"
                :size="15"
                class="spin-icon"
                aria-hidden="true"
              />
              <Trash2 v-else :size="15" aria-hidden="true" />
              <span class="visually-hidden">移除</span>
            </button>
          </template>
        </div>
        <slot name="after-actions" :listing="listing" />
      </div>
    </li>
  </ul>
  <ListingDetailDialog
    v-if="details"
    :listing="details"
    :external-search="externalSearch"
    :can-refresh="saved(details)"
    :busy="busy"
    :selected="selectedIds?.has(details.id) ?? false"
    :compare-disabled="compareLimit(details)"
    @closed="details = null"
    @edit="emit('edit', $event)"
    @viewing="emit('viewing', $event)"
    @toggle="emit('toggle', $event)"
    @refresh="emit('refresh', $event)"
    @save="emit('save', $event)"
  />
</template>
