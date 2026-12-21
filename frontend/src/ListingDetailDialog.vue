<script setup lang="ts">
import {
  AlertTriangle,
  CalendarDays,
  ExternalLink,
  Heart,
  Scale,
  X,
} from 'lucide-vue-next'
import { computed, useId } from 'vue'
import ListingPhoto from './ListingPhoto.vue'
import {
  formatListingProximityBadge,
  formatMatchTierBadge,
} from './districtSearchDisplay'
import {
  cleanListingTags,
  fieldLabels,
  formatFieldValue,
  listingFloor,
  sourceLabels,
} from './listingDisplay'
import {
  displayRent,
  displaySourceRent,
  formatSourceTime,
  isSafeHttpUrl,
  isSnapshotFallback,
  rentQuoteConflictMessage,
  snapshotFallbackMessage,
  usesSourceRange,
  type Listing,
} from './listings'
import { useModalDialog } from './useModalDialog'

const props = defineProps<{
  listing: Listing
  externalSearch?: boolean
  canRefresh?: boolean
  busy?: boolean
  selected: boolean
  compareDisabled: boolean
}>()
const emit = defineEmits<{
  closed: []
  toggle: [listing: Listing]
  edit: [listing: Listing]
  viewing: [listing: Listing]
  refresh: [listing: Listing]
  save: [listing: Listing]
}>()
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() =>
  emit('closed'),
)
const titleId = useId()
const detailFloor = computed(() => listingFloor(props.listing))
const detailTags = computed(() =>
  cleanListingTags(props.listing.external_source?.tags),
)
const detailTierBadge = computed(() =>
  formatMatchTierBadge(props.listing.external_source),
)
const detailProximity = computed(() =>
  formatListingProximityBadge(props.listing.external_source),
)

function proceed(action: 'edit' | 'viewing' | 'refresh' | 'save') {
  close()
  if (action === 'edit') emit('edit', props.listing)
  if (action === 'viewing') emit('viewing', props.listing)
  if (action === 'refresh') emit('refresh', props.listing)
  if (action === 'save') emit('save', props.listing)
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal listing-detail"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <span class="badge">{{
          listing.source_kind === 'external'
            ? listing.source_name
            : sourceLabels[listing.source_kind]
        }}</span>
        <h2 :id="titleId">{{ listing.title }}</h2>
        <p class="muted">
          {{
            [listing.city, listing.district, listing.layout]
              .filter(Boolean)
              .join(' · ')
          }}
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭房源详情"
        autofocus
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <div class="listing-media detail-media">
      <ListingPhoto
        :src="listing.external_source?.photo_url"
        :title="listing.title"
      />
    </div>
    <div class="badge-row detail-price">
      <p class="rent">
        <strong>¥{{ displayRent(listing) }}</strong> <span>/月</span>
      </p>
      <span v-if="usesSourceRange(listing)" class="badge badge-warning"
        >按报价上限比较</span
      >
    </div>
    <p v-if="listing.rent_quote_conflict" class="notice feedback-warning">
      <AlertTriangle :size="18" aria-hidden="true" />
      {{ rentQuoteConflictMessage(listing) }}
    </p>
    <p v-if="isSnapshotFallback(listing)" class="notice feedback-warning">
      <AlertTriangle :size="18" aria-hidden="true" />
      {{ snapshotFallbackMessage(listing) }}
    </p>
    <dl class="detail-facts">
      <div>
        <dt>完整地址</dt>
        <dd>{{ listing.address ?? '待补充' }}</dd>
      </div>
      <div>
        <dt>最短租期</dt>
        <dd>
          {{
            listing.min_lease_months === null
              ? '待确认'
              : `${listing.min_lease_months} 个月`
          }}
        </dd>
      </div>
      <div v-if="listing.area_sqm !== null">
        <dt>面积</dt>
        <dd>{{ listing.area_sqm }} ㎡</dd>
      </div>
      <div v-if="detailFloor">
        <dt>楼层</dt>
        <dd>{{ detailFloor }}</dd>
      </div>
      <div v-if="detailTierBadge">
        <dt>区域归属</dt>
        <dd>{{ detailTierBadge.label }}</dd>
      </div>
      <div v-if="detailProximity">
        <dt>通勤测算</dt>
        <dd class="num">{{ detailProximity.text }}</dd>
      </div>
      <template v-if="listing.external_source">
        <div>
          <dt>平台报价</dt>
          <dd>{{ displaySourceRent(listing.external_source) }} 元/月</dd>
        </div>
        <div>
          <dt>来源</dt>
          <dd>
            <a
              v-if="isSafeHttpUrl(listing.external_source.url)"
              :href="listing.external_source.url"
              target="_blank"
              rel="noopener noreferrer"
            >
              {{ listing.source_name }}原始页面
              <ExternalLink :size="15" aria-hidden="true" />
            </a>
            <span v-else>{{ listing.source_name }}</span>
          </dd>
        </div>
        <div>
          <dt>查询时间</dt>
          <dd>
            <time :datetime="listing.external_source.queried_at">{{
              formatSourceTime.format(
                new Date(listing.external_source.queried_at),
              )
            }}</time>
          </dd>
        </div>
      </template>
      <template v-else>
        <div>
          <dt>来源</dt>
          <dd>{{ listing.source_name }}</dd>
        </div>
        <div>
          <dt>快照日期</dt>
          <dd>
            <time :datetime="listing.snapshot_date">{{
              listing.snapshot_date
            }}</time>
          </dd>
        </div>
      </template>
    </dl>
    <section v-if="detailTags.length" class="detail-section">
      <h3>房源标签</h3>
      <ul class="listing-tags detail-tags" role="list">
        <li
          v-for="(tag, tagIndex) in detailTags"
          :key="`${listing.id}-detail-tag-${tagIndex}-${tag}`"
          class="listing-tag-chip"
          :title="tag"
        >
          {{ tag }}
        </li>
      </ul>
    </section>
    <section class="detail-section">
      <h3>已确认字段</h3>
      <ul
        v-if="Object.keys(listing.confirmed_fields).length"
        class="confirmed-fields"
        role="list"
      >
        <template v-for="(label, field) in fieldLabels" :key="field">
          <li v-if="listing.confirmed_fields[field]">
            <strong
              >{{ label }} ·
              {{
                formatFieldValue(field, listing.confirmed_fields[field].value)
              }}</strong
            >
            <span class="badge badge-success">用户已确认</span>
            <p class="muted">
              来源记录
              {{
                formatFieldValue(
                  field,
                  listing.confirmed_fields[field].source_value,
                )
              }}
              ·
              <time :datetime="listing.confirmed_fields[field].confirmed_at">{{
                formatSourceTime.format(
                  new Date(listing.confirmed_fields[field].confirmed_at),
                )
              }}</time>
            </p>
          </li>
        </template>
      </ul>
      <p v-else class="muted">暂无已确认字段。</p>
    </section>
    <section class="detail-section">
      <h3>来源备注</h3>
      <p class="source-note muted">
        {{ listing.source_note ?? '暂无来源备注。' }}
      </p>
    </section>
    <footer v-if="!externalSearch" class="dialog-actions">
      <button type="button" class="secondary" @click="proceed('edit')">
        核对信息
      </button>
      <button
        type="button"
        class="secondary"
        :disabled="compareDisabled"
        @click="emit('toggle', listing)"
      >
        <Scale :size="17" aria-hidden="true" />
        {{ selected ? '移出比较' : '加入比较' }}
      </button>
      <button type="button" @click="proceed('viewing')">
        <CalendarDays :size="17" aria-hidden="true" /> 安排看房
      </button>
    </footer>
    <footer v-else class="dialog-actions">
      <button
        v-if="canRefresh"
        type="button"
        class="secondary"
        :disabled="busy"
        @click="proceed('refresh')"
      >
        更新候选报价
      </button>
      <button v-else type="button" :disabled="busy" @click="proceed('save')">
        <Heart :size="17" aria-hidden="true" /> 加入候选
      </button>
    </footer>
  </dialog>
</template>
