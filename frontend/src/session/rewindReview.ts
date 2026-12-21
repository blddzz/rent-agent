import { ref, shallowRef } from 'vue'
import {
  MAX_EXCLUDED_LISTINGS,
  type RewindPreview,
  type UndoOption,
} from '../agent'
import { showSlot, type Appointment } from '../viewings'
import { approvalPreviewLabels, formatApprovalPreviewRows } from './approvals'

export function undoKey(option: UndoOption) {
  return JSON.stringify([option.action_id, option.listing_id ?? null])
}

function appointmentText(value: Appointment | null) {
  if (!value) return '无预约记录'
  const status = value.status === 'cancelled' ? '已取消' : '已确认'
  return `${status} · ${showSlot(value.slot)}（路程缓冲 ${value.slot.travel_buffer_minutes} 分钟，版本 ${value.revision}）`
}

export function describeUndo(option: UndoOption) {
  if (option.tool === 'manage_viewing') {
    const operation = {
      create: '新建',
      reschedule: '改期',
      cancel: '取消',
      unknown: '变更',
    }[option.operation]
    const title = option.listing_title || '房源名称未知'
    const before =
      option.operation === 'create'
        ? '无预约'
        : option.before
          ? appointmentText(option.before)
          : '原时段未知'
    return {
      change:
        option.operation === 'unknown'
          ? `看房预约 · ${title} · 无法核对历史变更`
          : `${operation}看房预约 · ${title} · ${before} → ${appointmentText(option.after)}`,
      warning: option.restore_warning
        ? `单独恢复可能冲突（${option.restore_warning}），可组合选择，确认时将一起核对日程。`
        : '',
      current: appointmentText(option.current),
      restore: option.blocked_reason
        ? '保留现状'
        : option.operation === 'create' && !option.restore
          ? '移除本次看房日程，保留审批记录'
          : appointmentText(option.restore),
    }
  }
  if (option.listing_id) {
    const title = String(option.after?.title ?? option.listing_id)
    return {
      change: '保存候选房源 · ' + title,
      current: option.current
        ? String(option.current.title ?? title)
        : '记录不存在',
      restore: option.blocked_reason ? '保留现状' : '删除这套候选房源',
    }
  }
  const memory = option.tool === 'record_workspace_memory'
  const subject = memory ? '决策记忆' : '长期找房条件'
  const fields = memory
    ? ['content', 'category', 'pinned', 'source_kind']
    : [
        'city',
        'max_monthly_rent_cny',
        'lease_months',
        'preferences_text',
        'destination_address',
      ]
  const keys = fields.filter(
    (key) =>
      option.operation === 'unknown' ||
      key in (option.after ?? {}) ||
      key in (option.before ?? {}),
  )
  function describe(record: Record<string, unknown> | null) {
    if (!record) return '记录不存在'
    return (
      keys
        .filter((key) => key in record)
        .map((key) => {
          if (key === 'source_kind')
            return record[key] === 'user' ? '用户记录' : '助手记录'
          const [row] = formatApprovalPreviewRows({ [key]: record[key] })
          return approvalPreviewLabels[key] + '：' + (row?.text ?? '未设置')
        })
        .join('，') || '暂无详情'
    )
  }
  const after = describe(option.after)
  const change = {
    create: '新增' + subject + ' · ' + after,
    update: '修改' + subject + ' · ' + describe(option.before) + ' → ' + after,
    reuse: '复用' + subject + ' · ' + after,
    unknown: subject + ' · 缺少原值，无法核对历史变更',
  }[option.operation]
  return {
    change,
    current: describe(option.current),
    restore: option.blocked_reason
      ? '保留现状'
      : option.operation === 'create' && !option.restore
        ? '删除这条新增的决策记忆'
        : describe(option.restore),
  }
}

function previewChanges(previous: RewindPreview, next: RewindPreview) {
  const changes: string[] = next.selection_error ? [next.selection_error] : []
  for (const [key, label] of [
    ['messages', '将删除的消息'],
    ['invalidated_cards', '将失效的审批卡'],
    ['applied_changes', '已生效变更'],
  ] as const) {
    const a = previous[key],
      b = next[key]
    if (a.length !== b.length)
      changes.push(label + '从 ' + a.length + ' 项变为 ' + b.length + ' 项')
    else if (a.some((item, i) => item !== b[i]))
      changes.push(label + '的内容已更新')
  }
  const old = new Map(previous.undo_options.map((o) => [undoKey(o), o]))
  next.undo_options.forEach((item, index) => {
    const before = old.get(undoKey(item))
    if (!before || JSON.stringify(before) !== JSON.stringify(item)) {
      const previousValue = before && describeUndo(before).current
      const current = describeUndo(item).current
      const detail =
        previousValue && current !== previousValue
          ? `当前值已变化（${previousValue} → ${current}）`
          : before
            ? '已变化'
            : '为新增项'
      changes.push(`第 ${index + 1} 项${detail}。${item.blocked_reason ?? ''}`)
    }
    old.delete(undoKey(item))
  })
  if (old.size) changes.push('原有 ' + old.size + ' 项已移出撤销范围')
  return changes.length ? changes : ['审批状态或回退范围已变化']
}

export function useRewindReview() {
  const preview = shallowRef<RewindPreview | null>(null)
  const undoListings = ref<string[]>([])
  const excluded = ref<string[]>([])
  function canExclude(id: string) {
    return (
      excluded.value.length < MAX_EXCLUDED_LISTINGS ||
      excluded.value.includes(id)
    )
  }
  function toggleExcluded(option: UndoOption) {
    const id = option.listing_id
    if (!id || !option.current || !canExclude(id)) return
    undoListings.value = undoListings.value.filter((x) => x !== id)
    excluded.value = excluded.value.includes(id)
      ? excluded.value.filter((x) => x !== id)
      : [...excluded.value, id]
  }
  const selected = ref<string[]>([])
  const changes = ref<string[]>([])
  const draft = ref('')
  const hadImages = ref(false)
  function present(value: RewindPreview) {
    if (!preview.value) {
      const marker = /\r?\n?\[附带\s+\d+\s*张图片(?:：[^\]]*)?\]$/
      hadImages.value = marker.test(value.restored_text)
      draft.value = value.restored_text.replace(marker, '')
    } else changes.value = previewChanges(preview.value, value)
    undoListings.value = []
    excluded.value = []
    selected.value = []
    preview.value = value
  }
  function canSelect(option: UndoOption) {
    return (
      !option.blocked_reason &&
      option.requires.every((id) => selected.value.includes(id))
    )
  }
  function toggle(option: UndoOption) {
    if (!canSelect(option)) return
    const id = option.listing_id
    if (id) {
      excluded.value = excluded.value.filter((x) => x !== id)
      undoListings.value = undoListings.value.includes(id)
        ? undoListings.value.filter((x) => x !== id)
        : [...undoListings.value, id]
      return
    }
    const ids = new Set(selected.value)
    if (ids.has(option.action_id)) ids.delete(option.action_id)
    else ids.add(option.action_id)
    // Options arrive newest first. Drop older dependent selections on deselect.
    const kept = new Set<string>()
    for (const item of preview.value?.undo_options ?? []) {
      if (
        !item.listing_id &&
        ids.has(item.action_id) &&
        !item.blocked_reason &&
        item.requires.every((id) => kept.has(id))
      )
        kept.add(item.action_id)
    }
    selected.value = [...kept]
  }
  return {
    preview,
    undoListings,
    excluded,
    canExclude,
    toggleExcluded,
    selected,
    changes,
    draft,
    hadImages,
    present,
    canSelect,
    toggle,
  }
}
