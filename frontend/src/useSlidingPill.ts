import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  watch,
  type CSSProperties,
  type Ref,
  type WatchSource,
} from 'vue'

interface PillRect {
  x: number
  y: number
  width: number
  height: number
}

interface SlidingPillOptions {
  itemSelector: string
  activeSelector: string
  watchSources?: WatchSource<unknown>[]
}

function measureRelative(
  container: HTMLElement,
  element: HTMLElement,
): PillRect | null {
  const containerRect = container.getBoundingClientRect()
  const itemRect = element.getBoundingClientRect()
  if (itemRect.width <= 0 || itemRect.height <= 0) return null
  return {
    x:
      itemRect.left -
      containerRect.left -
      container.clientLeft +
      container.scrollLeft,
    y:
      itemRect.top -
      containerRect.top -
      container.clientTop +
      container.scrollTop,
    width: itemRect.width,
    height: itemRect.height,
  }
}

export function useSlidingPill(
  containerRef: Ref<HTMLElement | null>,
  options: SlidingPillOptions,
) {
  const activeRect = ref<PillRect | null>(null)
  const activeAnimated = ref(false)

  const hoverRect = ref<PillRect | null>(null)
  const hoverVisible = ref(false)
  const hoverAnimated = ref(false)

  let hoveredElement: HTMLElement | null = null
  let resizeObserver: ResizeObserver | null = null
  let mutationObserver: MutationObserver | null = null
  let rafId = 0

  function measureActive() {
    const container = containerRef.value
    if (!container) {
      activeRect.value = null
      return
    }
    const activeEl = container.querySelector<HTMLElement>(
      options.activeSelector,
    )
    if (!activeEl) {
      activeRect.value = null
      return
    }
    const rect = measureRelative(container, activeEl)
    if (!rect) {
      activeRect.value = null
      return
    }
    const hadPrevious = activeRect.value !== null
    activeRect.value = rect
    if (!hadPrevious && !activeAnimated.value) {
      cancelAnimationFrame(rafId)
      rafId = requestAnimationFrame(() => {
        activeAnimated.value = true
      })
    }
  }

  function measureHover() {
    const container = containerRef.value
    if (!container || !hoveredElement || !container.contains(hoveredElement)) {
      hoverVisible.value = false
      hoverAnimated.value = false
      return
    }
    const rect = measureRelative(container, hoveredElement)
    if (!rect) {
      hoverVisible.value = false
      return
    }
    hoverRect.value = rect
  }

  function scheduleMeasure() {
    void nextTick(() => {
      measureActive()
      if (hoverVisible.value) measureHover()
    })
  }

  function onPointerOver(event: PointerEvent) {
    if (event.pointerType === 'touch') return
    const container = containerRef.value
    const target = event.target as HTMLElement | null
    if (!container || !target) return
    const item = target.closest<HTMLElement>(options.itemSelector)
    if (!item || !container.contains(item)) return
    if (item.hasAttribute('disabled')) {
      hoverVisible.value = false
      hoverAnimated.value = false
      hoveredElement = null
      return
    }
    if (item === hoveredElement && hoverVisible.value) return
    const rect = measureRelative(container, item)
    if (!rect) return

    const wasVisible = hoverVisible.value
    hoveredElement = item
    hoverRect.value = rect
    if (!wasVisible) {
      hoverAnimated.value = false
      hoverVisible.value = true
      requestAnimationFrame(() => {
        if (hoverVisible.value) hoverAnimated.value = true
      })
    } else {
      hoverAnimated.value = true
    }
  }

  function onPointerLeave() {
    hoveredElement = null
    hoverVisible.value = false
    hoverAnimated.value = false
  }

  const activePillStyle = computed<CSSProperties>(() => {
    const rect = activeRect.value
    if (!rect) return { opacity: 0 }
    return {
      opacity: 1,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
      transform: `translate3d(${rect.x}px, ${rect.y}px, 0)`,
      transition: activeAnimated.value ? undefined : 'none',
    }
  })

  const hoverPillStyle = computed<CSSProperties>(() => {
    const rect = hoverRect.value
    if (!rect || !hoverVisible.value) {
      return rect
        ? {
            opacity: 0,
            width: `${rect.width}px`,
            height: `${rect.height}px`,
            transform: `translate3d(${rect.x}px, ${rect.y}px, 0)`,
            transition: 'opacity 180ms ease',
          }
        : { opacity: 0 }
    }
    return {
      opacity: 1,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
      transform: `translate3d(${rect.x}px, ${rect.y}px, 0)`,
      transition: hoverAnimated.value ? undefined : 'opacity 160ms ease',
    }
  })

  function attachObservers(container: HTMLElement | null) {
    resizeObserver?.disconnect()
    mutationObserver?.disconnect()
    if (!container) return

    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(() => {
        measureActive()
        if (hoverVisible.value) measureHover()
      })
      resizeObserver.observe(container)
    }

    if (typeof MutationObserver !== 'undefined') {
      mutationObserver = new MutationObserver(() => {
        scheduleMeasure()
      })
      mutationObserver.observe(container, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['aria-current', 'aria-selected', 'class'],
      })
    }

    scheduleMeasure()
  }

  watch(containerRef, (el) => {
    activeAnimated.value = false
    attachObservers(el)
  })

  if (options.watchSources?.length) {
    watch(options.watchSources, scheduleMeasure, { flush: 'post' })
  }

  onMounted(() => {
    attachObservers(containerRef.value)
    window.addEventListener('resize', scheduleMeasure)
  })

  onBeforeUnmount(() => {
    cancelAnimationFrame(rafId)
    resizeObserver?.disconnect()
    mutationObserver?.disconnect()
    window.removeEventListener('resize', scheduleMeasure)
  })

  return {
    activePillStyle,
    hoverPillStyle,
    onPointerOver,
    onPointerLeave,
    measure: scheduleMeasure,
  }
}
