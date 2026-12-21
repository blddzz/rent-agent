import type { ApprovalView } from './types'

export function independentApprovalHistory(
  approvals: ApprovalView[],
  inlineIds: ReadonlySet<string>,
): ApprovalView[] {
  return approvals.filter(
    (card) =>
      card.status !== 'pending' &&
      card.status !== 'executing' &&
      !inlineIds.has(card.id),
  )
}
