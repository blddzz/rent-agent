import { it } from 'node:test'
import assert from 'node:assert/strict'
import { describeUndo, useRewindReview } from '../src/session/rewindReview'
import type { UndoOption } from '../src/agent'

it('分清历史修改、当前值和还原值，新增才提示删除', () => {
  const row = describeUndo(older)
  assert.match(row.change, /月租上限.*4,?000.*→.*4,?500/)
  assert.match(row.current, /5,?000/)
  assert.doesNotMatch(row.current, /上海/)
  assert.match(row.restore, /4,?000/)
  const memory = {
    content: '安静',
    category: 'preference',
    pinned: false,
    id: 'private-id',
  }
  const create: UndoOption = {
    ...budget,
    tool: 'record_workspace_memory',
    operation: 'create',
    before: null,
    after: memory,
    current: memory,
    restore: null,
  }
  assert.match(describeUndo(create).change, /安静.*取舍偏好/)
  assert.doesNotMatch(describeUndo(create).current, /private-id/)
  assert.match(describeUndo(create).restore, /删除/)
  assert.equal(
    describeUndo({
      ...create,
      operation: 'reuse',
      before: memory,
      blocked_reason: '重复引用',
    }).restore,
    '保留现状',
  )
  assert.match(
    describeUndo({
      ...create,
      operation: 'update',
      before: { ...memory, pinned: true },
      restore: { ...memory, pinned: true },
    }).restore,
    /置顶状态：置顶/,
  )
})

const budget: UndoOption = {
  tool: 'update_workspace_preferences',
  operation: 'update',
  action_id: 'new',
  current: { max_monthly_rent_cny: 5000, city: '上海' },
  before: { max_monthly_rent_cny: 4500 },
  after: { max_monthly_rent_cny: 5000 },
  restore: { max_monthly_rent_cny: 4500 },
  requires: [],
  blocked_reason: null,
}
const older: UndoOption = {
  ...budget,
  action_id: 'old',
  requires: ['new'],
  before: { max_monthly_rent_cny: 4000 },
  after: budget.before,
  restore: { max_monthly_rent_cny: 4000 },
}
const preview = {
  version: 'v1',
  messages: ['找房'],
  invalidated_cards: [],
  applied_changes: [],
  restored_text: '找房',
  verifying: false,
  undo_options: [budget, older],
}
it('只回退默认保留全部变更，连续撤销不能跳选，预览变化清空授权并保留编辑', () => {
  const review = useRewindReview()
  review.present(preview)
  assert.deepEqual(review.selected.value, [])
  review.toggle(older)
  assert.deepEqual(review.selected.value, [])
  review.toggle(budget)
  assert.deepEqual(review.selected.value, ['new'])
  review.toggle(older)
  assert.deepEqual(review.selected.value, ['new', 'old'])
  review.toggle(budget)
  assert.deepEqual(review.selected.value, [])
  review.toggle(budget)
  review.draft.value = '修改后的找房要求'
  const protectedItem = {
    ...budget,
    current: { max_monthly_rent_cny: 5300 },
    blocked_reason: '其他会话已更新此记录。',
    restore: null,
  }
  review.present({ ...preview, version: 'v2', undo_options: [protectedItem] })
  assert.deepEqual(review.selected.value, [])
  assert.equal(review.draft.value, '修改后的找房要求')
  assert.match(review.changes.value.join(''), /其他会话已更新/)
  assert.match(review.changes.value.join(''), /5,?000.*→.*5,?300/)
  review.toggle(protectedItem)
  assert.deepEqual(review.selected.value, [])
})

it('同批按套撤销或仅本次排除，关联保护与新预览分别生效', () => {
  const listing = (
    id: string,
    blocked_reason: string | null = null,
  ): UndoOption => ({
    ...budget,
    action_id: 'batch',
    listing_id: id,
    tool: 'save_external_candidate',
    operation: 'create',
    before: null,
    restore: null,
    after: { title: id + '公寓' },
    current: { title: id + '公寓' },
    blocked_reason,
  })
  const a = listing('A', '关联看房预约'),
    b = listing('B'),
    c = listing('C'),
    d = { ...listing('D', '已删除'), current: null }
  const review = useRewindReview()
  review.present({ ...preview, undo_options: [a, b, c, d, budget] })
  assert.match(describeUndo(b).change, /保存.*B公寓/)
  assert.match(describeUndo(b).restore, /删除.*候选房源/)
  assert.equal(describeUndo(a).restore, '保留现状')
  assert.deepEqual(review.undoListings.value, [])
  assert.deepEqual(review.excluded.value, [])
  review.toggle(a)
  review.toggleExcluded(d)
  review.toggleExcluded(a)
  review.toggle(b)
  review.toggleExcluded(b)
  assert.deepEqual(review.undoListings.value, [])
  review.toggle(b)
  review.toggle(c)
  review.toggle(budget)
  assert.deepEqual(review.selected.value, ['new'])
  assert.deepEqual(review.undoListings.value, ['B', 'C'])
  assert.deepEqual(review.excluded.value, ['A'])
  review.draft.value = '换一批'
  review.present({
    ...preview,
    version: '2',
    undo_options: [a, listing('B', '已有字段确认'), c, d, budget],
  })
  assert.deepEqual(review.changes.value, ['第 2 项已变化。已有字段确认'])
  assert.deepEqual(review.undoListings.value, [])
  assert.deepEqual(review.excluded.value, [])
  assert.equal(review.draft.value, '换一批')
})

it('单次排除不超过流式请求允许的 100 套，达到上限后仍能取消', () => {
  const review = useRewindReview()
  const rows = Array.from({ length: 101 }, (_, i): UndoOption => ({
    ...budget,
    tool: 'save_external_candidate',
    listing_id: String(i),
  }))
  review.present({ ...preview, undo_options: rows })
  rows.forEach(review.toggleExcluded)
  assert.equal(review.excluded.value.length, 100)
  review.toggleExcluded(rows[0])
  review.toggleExcluded(rows[100])
  assert.ok(review.excluded.value.includes('100'))
})

const original = {
  id: 'private-id',
  listing_id: 'listing-b',
  revision: 1,
  status: 'confirmed' as const,
  slot: {
    starts_at: '2026-12-13T06:00:00Z',
    ends_at: '2026-12-13T07:00:00Z',
    travel_buffer_minutes: 30,
  },
}
const later = {
  ...original,
  revision: 2,
  slot: {
    ...original.slot,
    starts_at: '2026-12-13T08:00:00Z',
    ends_at: '2026-12-13T09:00:00Z',
  },
}
const cancelled = { ...later, revision: 3, status: 'cancelled' as const }
const move: Extract<UndoOption, { tool: 'manage_viewing' }> = {
  ...budget,
  tool: 'manage_viewing',
  listing_id: null,
  listing_title: 'B公寓',
  operation: 'reschedule',
  before: original,
  after: later,
  current: cancelled,
  restore: original,
  requires: ['cancel'],
}
it('预约按北京时间区分改期前后、现状和恢复安排，移除新建保留审批记录', () => {
  const row = describeUndo(move)
  assert.match(row.change, /改期.*B公寓.*14:00.*15:00.*→.*16:00.*17:00/)
  assert.match(row.current, /已取消.*16:00.*17:00/)
  assert.match(row.restore, /已确认.*14:00.*15:00/)
  assert.doesNotMatch(JSON.stringify(row), /private-id|listing-b|starts_at/)
  const create = describeUndo({
    ...move,
    operation: 'create',
    before: null,
    after: original,
    restore: null,
  })
  assert.match(create.restore, /移除.*日程.*保留审批记录/)
  const cancel = describeUndo({
    ...move,
    operation: 'cancel',
    before: later,
    after: cancelled,
    restore: later,
  })
  assert.match(cancel.change, /取消.*已确认.*→.*已取消/)
  assert.match(cancel.restore, /已确认.*16:00/)
})

it('单独恢复警告允许组合撤销，冲突返回原原因并清空选择，可保留编辑重新确认', () => {
  const review = useRewindReview()
  const cancel: UndoOption = {
    ...move,
    action_id: 'cancel',
    operation: 'cancel',
    requires: [],
    before: later,
    after: cancelled,
    restore: later,
    restore_warning: '路程缓冲不足',
  }
  const blocked: UndoOption = {
    ...move,
    action_id: 'c',
    listing_title: 'C公寓',
    requires: [],
    blocked_reason: '已下架',
    restore: null,
  }
  const plan = { ...preview, undo_options: [cancel, move, blocked] }
  review.present(plan)
  assert.deepEqual(review.selected.value, [])
  review.toggle(blocked)
  review.toggle(move)
  assert.deepEqual(review.selected.value, [])
  assert.match(describeUndo(cancel).warning ?? '', /单独恢复.*路程缓冲不足/)
  review.toggle(cancel)
  review.toggle(move)
  assert.deepEqual(review.selected.value, ['cancel', 'new'])
  review.draft.value = '只改 B'
  review.present({ ...plan, selection_error: '原时段与另一场看房重叠' })
  assert.deepEqual(review.changes.value, ['原时段与另一场看房重叠'])
  assert.deepEqual(review.selected.value, [])
  assert.equal(review.draft.value, '只改 B')
  review.toggle(cancel)
  assert.deepEqual(review.selected.value, ['cancel'])
  assert.deepEqual(review.undoListings.value, [])
})

it('无法核对的预约只展示当前事实，保留现状且禁止勾选', () => {
  const item: UndoOption = {
    ...move,
    operation: 'unknown',
    before: null,
    after: null,
    restore: null,
    requires: [],
    blocked_reason: '缺少变更前的记录，无法安全还原。',
  }
  const row = describeUndo(item)
  assert.match(row.change, /B公寓.*无法核对历史变更/)
  assert.match(row.current, /已取消/)
  assert.equal(row.restore, '保留现状')
  const review = useRewindReview()
  review.present({ ...preview, undo_options: [item] })
  assert.equal(review.canSelect(item), false)
})
