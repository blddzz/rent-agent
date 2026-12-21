import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { UNLIMITED_BUDGET_CNY } from '../src/listings'
import {
  AUTH_AUTO_CLOSE_DELAY_MS,
  authCompletedHeading,
  authCompletedMessage,
  authDialogFooterHint,
  buildChatResearchPrompt,
  createAutoCloseController,
  createChatAuthConnectedNotice,
  createChatAuthNoticeController,
  resolveAuthDialogEntryMode,
  resolveAuthProviderLabel,
  shouldAutoCloseAuthDialog,
} from '../src/sourceAuthFlow'

interface FakeTimerTask {
  id: number
  delayMs: number
  callback: () => void
  cancelled: boolean
}

function createFakeScheduler() {
  let nextId = 1
  const tasks: FakeTimerTask[] = []

  return {
    tasks,
    setTimer(callback: () => void, delayMs: number) {
      const task: FakeTimerTask = {
        id: nextId++,
        delayMs,
        callback,
        cancelled: false,
      }
      tasks.push(task)
      return task.id
    },
    clearTimer(handle: unknown) {
      const found = tasks.find((task) => task.id === handle)
      if (found) found.cancelled = true
    },
    fireLatest() {
      const active = [...tasks].reverse().find((task) => !task.cancelled)
      assert.ok(active, 'expected an active timer to fire')
      active.callback()
    },
  }
}

describe('sourceAuthFlow dialog entry mode & auto-close', () => {
  it('distinguishes single-source quick entry from top manager entry', () => {
    assert.equal(resolveAuthDialogEntryMode('beike'), 'single_source')
    assert.equal(resolveAuthDialogEntryMode('anjuke'), 'single_source')
    assert.equal(resolveAuthDialogEntryMode('lianjia'), 'single_source')
    assert.equal(resolveAuthDialogEntryMode(null), 'manager')
    assert.equal(resolveAuthDialogEntryMode(undefined), 'manager')
  })

  it('auto-closes only when single-source target provider completes', () => {
    assert.equal(shouldAutoCloseAuthDialog('beike', 'beike'), true)
    assert.equal(shouldAutoCloseAuthDialog('anjuke', 'anjuke'), true)
    assert.equal(shouldAutoCloseAuthDialog('lianjia', 'lianjia'), true)

    assert.equal(shouldAutoCloseAuthDialog(null, 'beike'), false)
    assert.equal(shouldAutoCloseAuthDialog(undefined, 'anjuke'), false)
    assert.equal(shouldAutoCloseAuthDialog('beike', 'lianjia'), false)
  })

  it('schedules auto-close with 1200ms delay and closes once when fired', () => {
    const scheduler = createFakeScheduler()
    let closedCount = 0
    const controller = createAutoCloseController(
      () => {
        closedCount += 1
      },
      {
        setTimer: scheduler.setTimer,
        clearTimer: scheduler.clearTimer,
      },
    )

    assert.equal(AUTH_AUTO_CLOSE_DELAY_MS, 1200)
    assert.equal(controller.isPending(), false)

    controller.schedule()
    assert.equal(controller.isPending(), true)
    assert.equal(scheduler.tasks.length, 1)
    assert.equal(scheduler.tasks[0]?.delayMs, 1200)
    assert.equal(closedCount, 0)

    scheduler.fireLatest()
    assert.equal(controller.isPending(), false)
    assert.equal(closedCount, 1)
  })

  it('cancels pending timer cleanly on manual close, unmount, or restart', () => {
    const scheduler = createFakeScheduler()
    let closedCount = 0
    const controller = createAutoCloseController(
      () => {
        closedCount += 1
      },
      {
        setTimer: scheduler.setTimer,
        clearTimer: scheduler.clearTimer,
      },
    )

    controller.cancel()
    assert.equal(controller.isPending(), false)

    controller.schedule()
    assert.equal(controller.isPending(), true)
    controller.cancel()
    assert.equal(controller.isPending(), false)
    assert.equal(scheduler.tasks[0]?.cancelled, true)
    assert.equal(closedCount, 0)
  })

  it('replaces any pending timer on re-schedule so it never double-closes', () => {
    const scheduler = createFakeScheduler()
    let closedCount = 0
    const controller = createAutoCloseController(
      () => {
        closedCount += 1
      },
      {
        setTimer: scheduler.setTimer,
        clearTimer: scheduler.clearTimer,
      },
    )

    controller.schedule()
    controller.schedule()

    assert.equal(scheduler.tasks.length, 2)
    assert.equal(scheduler.tasks[0]?.cancelled, true)
    assert.equal(scheduler.tasks[1]?.cancelled, false)

    scheduler.fireLatest()
    assert.equal(closedCount, 1)
    assert.equal(controller.isPending(), false)
  })

  it('provides clear, glossary-compliant completion copy for both entry modes', () => {
    const heading = authCompletedHeading()
    assert.match(heading, /验证成功/)
    assert.match(heading, /自动关闭验证窗口/)

    const autoCloseMsg = authCompletedMessage('贝壳找房', true)
    assert.match(autoCloseMsg, /贝壳找房/)
    assert.match(autoCloseMsg, /平台连接/)
    assert.match(autoCloseMsg, /自动关闭/)
    assert.doesNotMatch(autoCloseMsg, /登录态|渠道|Provider|Auth Session/)

    const managerMsg = authCompletedMessage('安居客', false)
    assert.match(managerMsg, /安居客/)
    assert.match(managerMsg, /房源来源/)
    assert.doesNotMatch(managerMsg, /登录态|渠道|Provider|Auth Session/)

    assert.match(authDialogFooterHint('beike', false), /自动关闭/)
    assert.match(authDialogFooterHint('beike', true), /自动关闭/)
    assert.match(authDialogFooterHint(null, false), /房源来源/)
  })
})

describe('sourceAuthFlow chat post-auth banner & explicit re-search', () => {
  it('resolves human-readable Chinese labels for auth providers', () => {
    assert.equal(
      resolveAuthProviderLabel(
        'beike',
        [
          {
            provider: 'beike',
            label: '贝壳找房',
            enabled: true,
            supports_city: true,
            requires_cookie: true,
            cookie_ready: true,
            setup_command: null,
          },
        ],
        {},
      ),
      '贝壳找房',
    )

    assert.equal(
      resolveAuthProviderLabel('anjuke', [], {
        anjuke: {
          provider: 'anjuke',
          label: '安居客',
          status: 'verification_required',
          count: 0,
          cache_status: 'none',
          message: null,
        },
      }),
      '安居客',
    )

    assert.equal(resolveAuthProviderLabel('lianjia'), '链家')
  })

  it('builds structured platform-listing re-search prompts from searchArgs and workspace fallbacks', () => {
    const full = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        keyword: '普陀区新国脉大厦',
        max_monthly_rent_cny: 5000,
        lease_months: 6,
      },
      effectiveCity: '杭州',
      effectiveBudget: 3500,
      effectiveLease: 12,
    })
    assert.match(full, /平台连接/)
    assert.match(full, /上海「普陀区新国脉大厦」附近/)
    assert.match(full, /预算 5000 元以内/)
    assert.match(full, /租期 6 个月/)
    assert.match(full, /平台房源/)

    const fallback = buildChatResearchPrompt({
      searchArgs: { max_monthly_rent_cny: UNLIMITED_BUDGET_CNY },
      effectiveCity: '杭州',
      effectiveBudget: 4000,
      effectiveLease: 12,
    })
    assert.match(fallback, /杭州/)
    assert.doesNotMatch(fallback, /999999/)
    assert.match(fallback, /租期 12 个月/)
    assert.match(fallback, /平台房源/)

    const minimal = buildChatResearchPrompt({})
    assert.match(minimal, /平台连接/)
    assert.match(minimal, /平台房源/)
  })

  it('preserves skip_district_priority, target_district, and destination_address in re-search prompts', () => {
    const citywide = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        destination_address: '普陀区新国脉大厦',
        target_district: '普陀区',
        skip_district_priority: true,
        max_monthly_rent_cny: 5000,
        lease_months: 6,
      },
    })
    assert.match(citywide, /上海/)
    assert.match(citywide, /全城找房/)
    assert.doesNotMatch(citywide, /普陀区优先/)
    assert.doesNotMatch(citywide, /新国脉大厦/)
    assert.match(citywide, /预算 5000 元以内/)
    assert.match(citywide, /租期 6 个月/)

    const districtOnly = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        target_district: '普陀区',
        max_monthly_rent_cny: 4500,
      },
    })
    assert.match(districtOnly, /上海/)
    assert.match(districtOnly, /普陀区优先/)
    assert.match(districtOnly, /预算 4500 元以内/)

    const destinationAndDistrict = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        destination_address: '神秘研发中心',
        target_district: '普陀区',
        max_monthly_rent_cny: 4500,
      },
    })
    assert.match(destinationAndDistrict, /通勤目的地「神秘研发中心」/)
    assert.match(destinationAndDistrict, /普陀区优先/)

    const destinationOnly = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        destination_address: '普陀区新国脉大厦',
        max_monthly_rent_cny: 5000,
      },
    })
    assert.match(destinationOnly, /上海/)
    assert.match(destinationOnly, /通勤目的地「普陀区新国脉大厦」附近/)
    assert.match(destinationOnly, /预算 5000 元以内/)

    const sameKeywordAndDestination = buildChatResearchPrompt({
      searchArgs: {
        city: '上海',
        keyword: '普陀区新国脉大厦',
        destination_address: '普陀区新国脉大厦',
      },
    })
    assert.equal(
      sameKeywordAndDestination.match(/普陀区新国脉大厦/g)?.length,
      1,
    )
  })

  it('shows post-auth banner without auto-resending and submits only on explicit click', () => {
    const submitted: string[] = []
    const observed: Array<ReturnType<
      typeof createChatAuthConnectedNotice
    > | null> = []
    let busy = false

    const controller = createChatAuthNoticeController({
      canSubmit: () => !busy,
      submit: (prompt) => {
        submitted.push(prompt)
      },
      onChange: (next) => {
        observed.push(next)
      },
    })

    const notice = controller.onConnected({
      provider: 'beike',
      searchArgs: {
        city: '上海',
        max_monthly_rent_cny: 5000,
        keyword: '普陀区',
      },
    })

    assert.equal(submitted.length, 0, 'must never auto-resend on @connected')
    assert.equal(controller.getNotice()?.provider, 'beike')
    assert.match(notice.message, /贝壳找房/)
    assert.match(notice.message, /平台连接/)
    assert.match(notice.message, /自动关闭/)
    assert.equal(observed.length, 1)

    // Busy guard: does not submit or clear banner while a turn is active
    busy = true
    assert.equal(controller.triggerResearch(), false)
    assert.equal(submitted.length, 0)
    assert.ok(controller.getNotice())

    // Explicit click when idle: submits once and clears banner
    busy = false
    assert.equal(controller.triggerResearch(), true)
    assert.equal(submitted.length, 1)
    assert.equal(submitted[0], notice.researchPrompt)
    assert.equal(controller.getNotice(), null)

    // Idempotent second click does nothing
    assert.equal(controller.triggerResearch(), false)
    assert.equal(submitted.length, 1)
  })

  it('clears banner on dismiss or disconnect of matching provider without submitting', () => {
    const submitted: string[] = []
    const controller = createChatAuthNoticeController({
      canSubmit: () => true,
      submit: (prompt) => submitted.push(prompt),
    })

    controller.onConnected({ provider: 'anjuke', effectiveCity: '杭州' })
    controller.onDisconnected('beike')
    assert.equal(controller.getNotice()?.provider, 'anjuke')

    controller.onDisconnected('anjuke')
    assert.equal(controller.getNotice(), null)

    controller.onConnected({ provider: 'lianjia', effectiveCity: '北京' })
    controller.dismiss()
    assert.equal(controller.getNotice(), null)
    assert.equal(submitted.length, 0)
  })
})
