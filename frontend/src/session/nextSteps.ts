import {
  resolveSessionEffectiveCriteria,
  type AgentSession,
  type PendingAction,
} from '../agent'
import type { Workspace } from '../workspaces'
import { hasActiveSessionAppointment } from './approvals'

export const CITY_DESTINATIONS: Readonly<Record<string, string>> = {
  杭州: '杭州东站',
  上海: '人民广场',
  北京: '国贸',
  深圳: '福田站',
  广州: '珠江新城',
  成都: '春熙路',
  南京: '新街口',
  苏州: '苏州园区站',
}

export interface NextStepChipsOptions {
  session: AgentSession | null | undefined
  resolvedActions: Readonly<Record<string, PendingAction>>
  hasActiveTurn: boolean
  hasActivePendingAction: boolean
  isTaskActive?: boolean
  workspace: Pick<
    Workspace,
    'city' | 'destination_address' | 'max_monthly_rent_cny' | 'lease_months'
  > | null
}

export function buildNextStepChips(options: NextStepChipsOptions): string[] {
  const {
    session,
    resolvedActions,
    hasActiveTurn,
    hasActivePendingAction,
    isTaskActive = false,
    workspace,
  } = options
  if (
    !session ||
    !session.turns.length ||
    hasActiveTurn ||
    hasActivePendingAction ||
    isTaskActive
  ) {
    return []
  }

  const lastTool = session.turns.at(-1)?.trace.tool
  const hasActiveAppointment = hasActiveSessionAppointment(
    session,
    resolvedActions,
  )
  const effective = resolveSessionEffectiveCriteria(session, workspace)
  const candidates = session.facts.candidates ?? []
  const count = candidates.length
  const city = effective.city ?? candidates[0]?.city ?? '杭州'
  const destination =
    effective.destination_address || CITY_DESTINATIONS[city] || `${city}站`
  const budget = effective.max_monthly_rent_cny
  const lease = effective.lease_months ?? 12

  if (count >= 2) {
    if (hasActiveAppointment) {
      return [
        '把刚才的看房改到后天14:00到14:30。',
        `比较前两套，通勤到${destination}。`,
      ]
    }
    if (lastTool === 'compare_listings') {
      return [
        '安排第一套明天10:00到10:30看房。',
        '安排第二套明天14:00到14:30看房。',
      ]
    }
    const chips = [
      `比较前两套，通勤到${destination}。`,
      '安排第一套明天10:00到10:30看房。',
    ]
    if (budget && budget >= 2000) {
      const tighter = Math.max(1000, budget - 500)
      chips.push(`把月租预算调到${tighter}元重新筛选。`)
    }
    return chips
  }

  if (count === 1) {
    if (hasActiveAppointment) {
      return ['把刚才的看房改到后天14:00到14:30。']
    }
    return [
      '安排第一套明天10:00到10:30看房。',
      `帮我在${city}找房，月租预算${budget ?? 4000}元，租${lease}个月。`,
    ]
  }

  return [
    `帮我在${city}找房，月租预算${budget ?? 4000}元，租${lease}个月。`,
    '出租人无正当理由可以扣押金吗？',
  ]
}
