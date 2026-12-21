import type { TraceExternalSearchResult } from './agent'
import {
  UNLIMITED_BUDGET_CNY,
  type AuthProvider,
  type ExternalSourceMeta,
  type SourceStatus,
} from './listings'

export const AUTH_AUTO_CLOSE_DELAY_MS = 1200

export const AUTH_PROVIDER_LABELS: Readonly<Record<AuthProvider, string>> = {
  anjuke: '安居客',
  beike: '贝壳找房',
  lianjia: '链家',
}

export type AuthDialogEntryMode = 'single_source' | 'manager'

export function resolveAuthDialogEntryMode(
  initialProvider?: AuthProvider | null,
): AuthDialogEntryMode {
  return initialProvider ? 'single_source' : 'manager'
}

export function shouldAutoCloseAuthDialog(
  initialProvider: AuthProvider | null | undefined,
  completedProvider: AuthProvider,
): boolean {
  return (
    resolveAuthDialogEntryMode(initialProvider) === 'single_source' &&
    initialProvider === completedProvider
  )
}

export interface AutoCloseTimerScheduler {
  setTimer?: (callback: () => void, delayMs: number) => unknown
  clearTimer?: (handle: unknown) => void
  delayMs?: number
}

export interface AutoCloseController {
  schedule: () => void
  cancel: () => void
  isPending: () => boolean
}

export function createAutoCloseController(
  onClose: () => void,
  options: AutoCloseTimerScheduler = {},
): AutoCloseController {
  const setTimer =
    options.setTimer ?? ((cb, ms) => globalThis.setTimeout(cb, ms))
  const clearTimer =
    options.clearTimer ??
    ((handle) =>
      globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>))
  const delayMs = options.delayMs ?? AUTH_AUTO_CLOSE_DELAY_MS

  let handle: unknown = null

  function cancel() {
    if (handle === null) return
    const current = handle
    handle = null
    clearTimer(current)
  }

  function schedule() {
    cancel()
    handle = setTimer(() => {
      handle = null
      onClose()
    }, delayMs)
  }

  return {
    schedule,
    cancel,
    isPending: () => handle !== null,
  }
}

export function authCompletedHeading(): string {
  return '验证成功，已自动关闭验证窗口'
}

export function authCompletedMessage(
  providerLabel: string,
  autoClosing: boolean,
): string {
  return autoClosing
    ? `${providerLabel}已完成平台连接，本弹窗即将自动关闭…`
    : `${providerLabel}已完成平台连接，可继续连接其他房源来源或点击完成。`
}

export function authDialogFooterHint(
  initialProvider: AuthProvider | null | undefined,
  autoClosing: boolean,
): string {
  if (autoClosing) return '验证成功，已自动关闭验证窗口，即将关闭本弹窗…'
  if (resolveAuthDialogEntryMode(initialProvider) === 'single_source') {
    return '验证成功后将自动关闭验证窗口与本弹窗'
  }
  return '可依次连接多个房源来源，完成后点击「完成」关闭'
}

export function resolveAuthProviderLabel(
  provider: AuthProvider,
  sources?: readonly ExternalSourceMeta[],
  statuses?: Partial<Record<string, SourceStatus>>,
): string {
  const fromSources = sources?.find((item) => item.provider === provider)?.label
  if (fromSources?.trim()) return fromSources.trim()
  const fromStatuses = statuses?.[provider]?.label
  if (fromStatuses?.trim()) return fromStatuses.trim()
  return AUTH_PROVIDER_LABELS[provider]
}

export interface ChatResearchPromptContext {
  searchArgs?: TraceExternalSearchResult['searchArgs'] | null
  effectiveCity?: string | null
  effectiveBudget?: number | null
  effectiveLease?: number | null
}

export function buildChatResearchPrompt(
  context: ChatResearchPromptContext = {},
): string {
  const city =
    context.searchArgs?.city?.trim() || context.effectiveCity?.trim() || ''
  const keyword = context.searchArgs?.keyword?.trim() || ''
  const destinationAddress =
    context.searchArgs?.destination_address?.trim() || ''
  const targetDistrict = context.searchArgs?.target_district?.trim() || ''
  const skipDistrictPriority =
    context.searchArgs?.skip_district_priority === true
  const rawBudget =
    context.searchArgs?.max_monthly_rent_cny ?? context.effectiveBudget ?? null
  const budget =
    typeof rawBudget === 'number' &&
    rawBudget > 0 &&
    rawBudget < UNLIMITED_BUDGET_CNY
      ? rawBudget
      : null
  const rawLease =
    context.searchArgs?.lease_months ?? context.effectiveLease ?? null
  const lease = typeof rawLease === 'number' && rawLease > 0 ? rawLease : null

  const scopeParts: string[] = []
  if (city && keyword) {
    scopeParts.push(`${city}「${keyword}」附近`)
  } else if (city) {
    scopeParts.push(city)
  } else if (keyword) {
    scopeParts.push(`「${keyword}」附近`)
  }

  if (skipDistrictPriority) {
    scopeParts.push('全城找房')
  } else if (targetDistrict) {
    if (destinationAddress && destinationAddress !== keyword) {
      scopeParts.push(
        `通勤目的地「${destinationAddress}」（${targetDistrict}优先）`,
      )
    } else if (!keyword || !keyword.includes(targetDistrict)) {
      scopeParts.push(`${targetDistrict}优先`)
    }
  } else if (destinationAddress && destinationAddress !== keyword) {
    scopeParts.push(`通勤目的地「${destinationAddress}」附近`)
  }

  if (budget !== null) scopeParts.push(`预算 ${budget} 元以内`)
  if (lease !== null) scopeParts.push(`租期 ${lease} 个月`)

  if (!scopeParts.length) {
    return '已完成平台连接，请按当前条件重新帮我查找平台房源。'
  }
  return `已完成平台连接，请重新帮我查找${scopeParts.join('、')}的平台房源。`
}

export interface ChatAuthConnectedNotice {
  provider: AuthProvider
  providerLabel: string
  message: string
  researchPrompt: string
}

export interface ChatAuthConnectedNoticeInput extends ChatResearchPromptContext {
  provider: AuthProvider
  sources?: readonly ExternalSourceMeta[]
  statuses?: Partial<Record<string, SourceStatus>>
}

export function createChatAuthConnectedNotice(
  input: ChatAuthConnectedNoticeInput,
): ChatAuthConnectedNotice {
  const providerLabel = resolveAuthProviderLabel(
    input.provider,
    input.sources,
    input.statuses,
  )
  return {
    provider: input.provider,
    providerLabel,
    message: `已完成${providerLabel}平台连接，验证窗口已自动关闭。`,
    researchPrompt: buildChatResearchPrompt({
      searchArgs: input.searchArgs,
      effectiveCity: input.effectiveCity,
      effectiveBudget: input.effectiveBudget,
      effectiveLease: input.effectiveLease,
    }),
  }
}

export interface ChatAuthNoticeController {
  getNotice: () => ChatAuthConnectedNotice | null
  onConnected: (input: ChatAuthConnectedNoticeInput) => ChatAuthConnectedNotice
  onDisconnected: (provider: AuthProvider) => void
  dismiss: () => void
  triggerResearch: () => boolean
}

export function createChatAuthNoticeController(options: {
  canSubmit: () => boolean
  submit: (prompt: string) => void
  onChange?: (notice: ChatAuthConnectedNotice | null) => void
}): ChatAuthNoticeController {
  let notice: ChatAuthConnectedNotice | null = null

  function setNotice(next: ChatAuthConnectedNotice | null) {
    notice = next
    options.onChange?.(notice)
  }

  return {
    getNotice: () => notice,
    onConnected(input) {
      const next = createChatAuthConnectedNotice(input)
      setNotice(next)
      return next
    },
    onDisconnected(provider) {
      if (notice?.provider === provider) {
        setNotice(null)
      }
    },
    dismiss() {
      if (notice !== null) {
        setNotice(null)
      }
    },
    triggerResearch() {
      if (!notice || !options.canSubmit()) return false
      const prompt = notice.researchPrompt
      setNotice(null)
      options.submit(prompt)
      return true
    },
  }
}
