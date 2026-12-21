<script setup lang="ts">
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import {
  Building2,
  LocateFixed,
  MapPin,
  Maximize2,
  Minimize2,
  Navigation,
  TrainFront,
} from 'lucide-vue-next'
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  formatAmount,
  formatCommuteMinutes,
  formatDistanceLabel,
  type MapListingPoint,
  type MapResolveResult,
} from './listings'

const props = withDefaults(
  defineProps<{
    mapData: MapResolveResult | null
    loading?: boolean
    compact?: boolean
    selectedId?: string | null
    expandable?: boolean
    expanded?: boolean
  }>(),
  {
    loading: false,
    compact: false,
    selectedId: null,
    expandable: false,
    expanded: false,
  },
)

const emit = defineEmits<{
  select: [id: string]
  toggleExpand: []
  focusCompany: []
}>()

const mapHostRef = ref<HTMLElement | null>(null)
const localSelectedId = ref<string | null>(props.selectedId)

let map: L.Map | null = null
let markersLayer: L.LayerGroup | null = null
let lineLayer: L.LayerGroup | null = null
let resizeObserver: ResizeObserver | null = null

watch(
  () => props.selectedId,
  (val) => {
    localSelectedId.value = val
  },
)

const plottedItems = computed(() =>
  (props.mapData?.items ?? []).filter((item) => item.coords !== null),
)

const activeItem = computed<MapListingPoint | null>(() => {
  if (!plottedItems.value.length) return null
  if (localSelectedId.value) {
    const found = plottedItems.value.find(
      (item) => item.id === localSelectedId.value,
    )
    if (found) return found
  }
  return plottedItems.value[0] ?? null
})

const hasAnyPoint = computed(
  () =>
    plottedItems.value.length > 0 ||
    Boolean(props.mapData?.destination?.coords),
)

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
}

function chooseItem(id: string) {
  localSelectedId.value = id
  emit('select', id)
  renderOverlay(false)
}

function initMap() {
  if (!mapHostRef.value || map) return
  map = L.map(mapHostRef.value, {
    center: [30.2741, 120.1551],
    zoom: 12,
    zoomControl: false,
    attributionControl: false,
  })
  L.control.zoom({ position: 'bottomright' }).addTo(map)
  // Amap GCJ-02 standard Chinese road tiles (fast in China, zero coordinate offset with Amap MCP).
  L.tileLayer(
    'https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=2&style=8&x={x}&y={y}&z={z}',
    {
      subdomains: ['1', '2', '3', '4'],
      maxZoom: 18,
      minZoom: 4,
    },
  ).addTo(map)
  lineLayer = L.layerGroup().addTo(map)
  markersLayer = L.layerGroup().addTo(map)

  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => {
      map?.invalidateSize({ animate: false })
    })
    resizeObserver.observe(mapHostRef.value)
  }
}

function renderOverlay(shouldFitBounds: boolean) {
  if (!map || !markersLayer || !lineLayer) return
  markersLayer.clearLayers()
  lineLayer.clearLayers()

  const data = props.mapData
  if (!data) return

  const boundsPoints: L.LatLngExpression[] = []
  const dest = data.destination
  const destCoords = dest?.coords ?? null

  if (dest && destCoords) {
    const destLatLng: L.LatLngExpression = [destCoords.lat, destCoords.lng]
    boundsPoints.push(destLatLng)
    const shortName =
      dest.address.length > 10 ? `${dest.address.slice(0, 10)}…` : dest.address
    const companyLabel = props.compact ? '公司' : `公司 · ${shortName}`
    const companyIcon = L.divIcon({
      className: 'rmap-pin-wrap rmap-pin-company-wrap',
      html: `<div class="rmap-pin-company" title="${escapeHtml(dest.address)}"><span class="rmap-pin-dot"></span><span>${escapeHtml(companyLabel)}</span></div>`,
      iconSize: [0, 0],
      iconAnchor: [0, 16],
    })
    L.marker(destLatLng, {
      icon: companyIcon,
      zIndexOffset: 900,
    })
      .on('click', () => emit('focusCompany'))
      .addTo(markersLayer)
  }

  const selected = activeItem.value

  for (const item of plottedItems.value) {
    if (!item.coords) continue
    const latLng: L.LatLngExpression = [item.coords.lat, item.coords.lng]
    boundsPoints.push(latLng)
    const isSelected = selected?.id === item.id
    const rentText =
      item.monthly_rent_cny != null
        ? formatAmount(item.monthly_rent_cny)
        : item.title.slice(0, 5)
    const pinIcon = L.divIcon({
      className: `rmap-pin-wrap ${isSelected ? 'is-selected' : ''}`,
      html: `<div class="rmap-pin-price ${isSelected ? 'is-selected' : ''}">${escapeHtml(rentText)}</div>`,
      iconSize: [0, 0],
      iconAnchor: [0, 15],
    })
    L.marker(latLng, {
      icon: pinIcon,
      zIndexOffset: isSelected ? 700 : 300,
    })
      .on('click', () => chooseItem(item.id))
      .addTo(markersLayer)
  }

  // Draw dashed connection line between the selected listing and company with midpoint distance label.
  if (selected?.coords && destCoords) {
    const from: [number, number] = [selected.coords.lat, selected.coords.lng]
    const to: [number, number] = [destCoords.lat, destCoords.lng]
    const lineColor =
      getComputedStyle(document.documentElement)
        .getPropertyValue('--ink')
        .trim() || 'currentColor'
    L.polyline([from, to], {
      color: lineColor,
      weight: 2.2,
      opacity: 0.78,
      dashArray: '6 6',
    }).addTo(lineLayer)

    const dist = formatDistanceLabel(
      selected.straight_distance_meters,
      selected.source,
    )
    const mins = formatCommuteMinutes(selected.duration_seconds)
    const midLabel = [dist, mins].filter(Boolean).join(' · ')
    if (midLabel) {
      const mid: [number, number] = [
        (from[0] + to[0]) / 2,
        (from[1] + to[1]) / 2,
      ]
      const midIcon = L.divIcon({
        className: 'rmap-pin-wrap rmap-pin-mid-wrap',
        html: `<div class="rmap-mid-badge">${escapeHtml(midLabel)}</div>`,
        iconSize: [0, 0],
        iconAnchor: [0, 12],
      })
      L.marker(mid, {
        icon: midIcon,
        interactive: false,
        zIndexOffset: 500,
      }).addTo(lineLayer)
    }
  }

  if (shouldFitBounds && boundsPoints.length > 0) {
    if (boundsPoints.length === 1) {
      map.setView(boundsPoints[0], 14, { animate: false })
    } else {
      map.fitBounds(L.latLngBounds(boundsPoints), {
        padding: [42, 42],
        maxZoom: 15,
        animate: false,
      })
    }
  }
}

function recenter() {
  renderOverlay(true)
}

watch(
  () => props.mapData,
  async () => {
    await nextTick()
    if (!map && mapHostRef.value) initMap()
    map?.invalidateSize({ animate: false })
    renderOverlay(true)
  },
  { deep: true },
)

watch(
  () => props.expanded,
  async () => {
    await nextTick()
    setTimeout(() => {
      map?.invalidateSize({ animate: false })
      renderOverlay(true)
    }, 60)
  },
)

onMounted(async () => {
  await nextTick()
  initMap()
  renderOverlay(true)
})

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
  resizeObserver = null
  map?.remove()
  map = null
  markersLayer = null
  lineLayer = null
})
</script>

<template>
  <section
    class="rental-map-shell"
    :class="{ 'is-compact': compact, 'is-expanded': expanded }"
    aria-label="房源与公司位置地图"
  >
    <header class="rental-map-bar">
      <div class="rental-map-meta">
        <span class="rental-map-stat">
          <MapPin :size="14" aria-hidden="true" />
          <strong class="num">{{ plottedItems.length }}</strong> 套定位
        </span>
        <span
          v-if="mapData?.destination?.address"
          class="rental-map-company-chip"
          :title="mapData.destination.address"
        >
          <Building2 :size="13" aria-hidden="true" />
          {{ mapData.destination.address }}
        </span>
        <span
          v-if="mapData"
          class="rental-map-mode-badge"
          :class="{ 'is-demo': mapData.mode === 'demo' }"
        >
          {{ mapData.mode === 'amap' ? '高德精准坐标' : '区域示意定位' }}
        </span>
      </div>

      <div class="rental-map-tools">
        <button
          v-if="hasAnyPoint"
          type="button"
          class="rental-map-tool-btn"
          title="重新居中全部点位"
          aria-label="重新居中全部点位"
          @click="recenter"
        >
          <LocateFixed :size="14" aria-hidden="true" />
        </button>
        <button
          v-if="expandable"
          type="button"
          class="rental-map-tool-btn"
          :title="expanded ? '收起地图' : '放大查看地图'"
          :aria-label="expanded ? '收起地图' : '放大查看地图'"
          @click="emit('toggleExpand')"
        >
          <Minimize2 v-if="expanded" :size="14" aria-hidden="true" />
          <Maximize2 v-else :size="14" aria-hidden="true" />
        </button>
      </div>
    </header>

    <p v-if="mapData?.mode === 'demo'" class="rental-map-hint">
      当前使用区域/地标示意定位。在 <code>backend/.env</code> 填入免费高德 Web
      服务
      Key（<code>RENT_MAP_PROVIDER=amap</code>）后即刻切换精准经纬度与真实公交通勤。
    </p>

    <div class="rental-map-stage">
      <div ref="mapHostRef" class="rental-map-canvas" />

      <div v-if="loading" class="rental-map-overlay" role="status">
        正在解析房源与公司位置…
      </div>
      <div
        v-else-if="!hasAnyPoint"
        class="rental-map-overlay is-empty"
        role="status"
      >
        <MapPin :size="20" aria-hidden="true" />
        <span
          >先在对话或找房页搜索房源，或在工作区填写公司地址即可在地图中查看。</span
        >
      </div>
    </div>

    <div v-if="activeItem" class="rental-map-active-card">
      <div class="rental-map-active-head">
        <strong class="rental-map-active-title">{{ activeItem.title }}</strong>
        <span
          v-if="activeItem.monthly_rent_cny != null"
          class="rental-map-active-rent num"
        >
          {{ formatAmount(activeItem.monthly_rent_cny) }}/月
        </span>
      </div>
      <div class="rental-map-active-sub">
        <span v-if="activeItem.address || activeItem.district">
          {{ activeItem.address || activeItem.district }}
        </span>
        <span v-if="activeItem.source_name" class="rental-map-source-pill">
          {{ activeItem.source_name }}
        </span>
      </div>
      <div
        v-if="
          activeItem.straight_distance_meters != null ||
          activeItem.duration_seconds != null
        "
        class="rental-map-active-metrics"
      >
        <span
          v-if="activeItem.straight_distance_meters != null"
          class="rental-map-metric-chip num"
        >
          <Navigation :size="12" aria-hidden="true" />
          距公司
          {{
            formatDistanceLabel(
              activeItem.straight_distance_meters,
              activeItem.source,
            )
          }}
        </span>
        <span
          v-if="activeItem.duration_seconds != null"
          class="rental-map-metric-chip num"
        >
          <TrainFront :size="12" aria-hidden="true" />
          公交 {{ formatCommuteMinutes(activeItem.duration_seconds) }}
        </span>
      </div>
    </div>

    <ul
      v-if="plottedItems.length > 1"
      class="rental-map-strip"
      role="list"
      aria-label="地图房源切换"
    >
      <li v-for="item in plottedItems" :key="item.id">
        <button
          type="button"
          class="rental-map-strip-item"
          :class="{ 'is-selected': activeItem?.id === item.id }"
          @click="chooseItem(item.id)"
        >
          <span class="rental-map-strip-title">{{ item.title }}</span>
          <span class="rental-map-strip-right num">
            <template v-if="item.straight_distance_meters != null">
              {{
                formatDistanceLabel(item.straight_distance_meters, item.source)
              }}
            </template>
            <template v-else-if="item.monthly_rent_cny != null">
              {{ formatAmount(item.monthly_rent_cny) }}
            </template>
          </span>
        </button>
      </li>
    </ul>
  </section>
</template>
