import assert from 'node:assert/strict'
import { afterEach, describe, it } from 'node:test'
import { effectScope } from 'vue'

import { ApiError } from '../src/http'
import {
  canResetWorkspaceSkillToDefault,
  createWorkspaceSkill,
  fetchWorkspaceSkills,
  resetWorkspaceSkillToDefault,
  SKILL_CATEGORIES,
  skillCategoryLabels,
  updateWorkspaceSkill,
  VIEWING_ROUTE_SKILL_ID,
  type SkillCategory,
  type WorkspaceSkill,
} from '../src/skills'
import { useWorkspaceSkillReset } from '../src/workspaceSkillReset'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

describe('skills.ts workspace skill categories and API client', () => {
  it('exposes viewing category with Chinese UI label 看房安排 alongside existing categories', () => {
    const viewingCategory: SkillCategory = 'viewing'

    assert.deepEqual(SKILL_CATEGORIES, [
      'contract',
      'screening',
      'commute',
      'viewing',
      'custom',
    ])
    assert.equal(skillCategoryLabels[viewingCategory], '看房安排')
    assert.deepEqual(skillCategoryLabels, {
      contract: '合同审查',
      screening: '房源核查',
      commute: '通勤决策',
      viewing: '看房安排',
      custom: '自定义',
    })
  })

  it('fetches workspace skills including default-enabled built-in viewing skill and toggles it via PATCH', async () => {
    const builtinViewingSkill: WorkspaceSkill = {
      id: 'viewing_route_and_outreach',
      workspace_id: 'ws-1',
      name: '看房路线与约看话术',
      summary: '结合现有看房预约、区域顺路与路程缓冲给出看房编排与约看话术',
      category: 'viewing',
      instructions: '先查候选房源和现有看房预约，再结合路程缓冲给出约看话术。',
      enabled: true,
      is_builtin: true,
      updated_at: '2026-12-09T08:00:00Z',
    }

    const calls: Array<{ url: string; init?: RequestInit }> = []
    globalThis.fetch = async (input, init) => {
      const url = String(input)
      calls.push({ url, init })
      if (!init?.method || init.method === 'GET') {
        return jsonResponse([builtinViewingSkill])
      }
      if (init.method === 'PATCH') {
        const body = JSON.parse(String(init.body)) as Partial<WorkspaceSkill>
        return jsonResponse({ ...builtinViewingSkill, ...body })
      }
      throw new Error(`Unexpected request: ${init.method} ${url}`)
    }

    const listed = await fetchWorkspaceSkills('ws-1')
    assert.equal(listed.length, 1)
    assert.equal(listed[0]?.name, '看房路线与约看话术')
    assert.equal(listed[0]?.category, 'viewing')
    assert.equal(listed[0]?.enabled, true)
    assert.equal(listed[0]?.is_builtin, true)
    assert.equal(skillCategoryLabels[listed[0]!.category], '看房安排')
    assert.equal(calls[0]?.url, '/api/workspaces/ws-1/skills')
    assert.equal(calls[0]?.init?.cache, 'no-store')

    const disabled = await updateWorkspaceSkill(
      'ws-1',
      builtinViewingSkill.id,
      { enabled: false },
    )
    assert.equal(disabled.enabled, false)
    assert.equal(
      calls[1]?.url,
      '/api/workspaces/ws-1/skills/viewing_route_and_outreach',
    )
    assert.equal(calls[1]?.init?.method, 'PATCH')
    assert.deepEqual(JSON.parse(String(calls[1]?.init?.body)), {
      enabled: false,
    })

    const reenabled = await updateWorkspaceSkill(
      'ws-1',
      builtinViewingSkill.id,
      { enabled: true },
    )
    assert.equal(reenabled.enabled, true)
    assert.deepEqual(JSON.parse(String(calls[2]?.init?.body)), {
      enabled: true,
    })
  })

  it('creates custom workspace skills under viewing category via POST', async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = []
    globalThis.fetch = async (input, init) => {
      calls.push({ url: String(input), init })
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>
      return jsonResponse(
        {
          id: 'custom-viewing-1',
          workspace_id: 'ws-1',
          name: body.name,
          summary: body.summary,
          category: body.category,
          instructions: body.instructions,
          enabled: body.enabled,
          is_builtin: false,
          updated_at: '2026-12-09T08:05:00Z',
        },
        201,
      )
    }

    const created = await createWorkspaceSkill('ws-1', {
      name: '周末集中看房核查',
      summary: '周末分上午下午两批看房并核对门禁',
      category: 'viewing',
      instructions: '优先把同一地铁线的候选排在同半天，并预留路程缓冲。',
    })

    assert.equal(created.category, 'viewing')
    assert.equal(skillCategoryLabels[created.category], '看房安排')
    assert.equal(calls[0]?.url, '/api/workspaces/ws-1/skills')
    assert.equal(calls[0]?.init?.method, 'POST')
    assert.deepEqual(JSON.parse(String(calls[0]?.init?.body)), {
      name: '周末集中看房核查',
      summary: '周末分上午下午两批看房并核对门禁',
      category: 'viewing',
      instructions: '优先把同一地铁线的候选排在同半天，并预留路程缓冲。',
      enabled: true,
    })
  })

  it('restores a built-in workspace skill via PATCH with standalone reset_to_default payload', async () => {
    const restoredViewingSkill: WorkspaceSkill = {
      id: 'viewing_route',
      workspace_id: 'ws/1',
      name: '看房路线与约看话术',
      summary:
        '结合候选房源和已有看房安排，按片区分批规划路线并起草约看及缺项核实话术',
      category: 'viewing',
      instructions:
        '规划看房时用 search_listings 查候选，用 list_viewings 核对看房预约。',
      enabled: true,
      is_builtin: true,
      updated_at: '2026-12-09T08:00:00Z',
    }

    const calls: Array<{ url: string; init?: RequestInit }> = []
    globalThis.fetch = async (input, init) => {
      calls.push({ url: String(input), init })
      return jsonResponse(restoredViewingSkill)
    }

    const result = await resetWorkspaceSkillToDefault('ws/1', 'viewing_route')

    assert.deepEqual(result, restoredViewingSkill)
    assert.equal(calls.length, 1)
    assert.equal(calls[0]?.url, '/api/workspaces/ws%2F1/skills/viewing_route')
    assert.equal(calls[0]?.init?.method, 'PATCH')
    assert.deepEqual(calls[0]?.init?.headers, {
      'Content-Type': 'application/json',
    })
    assert.deepEqual(JSON.parse(String(calls[0]?.init?.body)), {
      reset_to_default: true,
    })
  })

  it('surfaces backend ApiError message when resetting a skill without built-in default fails', async () => {
    globalThis.fetch = async () =>
      jsonResponse(
        {
          detail: {
            code: 'skill_has_no_default',
            message: '自定义技能没有内置默认值。',
          },
        },
        409,
      )

    await assert.rejects(
      () => resetWorkspaceSkillToDefault('ws-1', 'custom-1'),
      (error: unknown) => {
        assert.ok(error instanceof ApiError)
        assert.equal(error.status, 409)
        assert.equal(error.code, 'skill_has_no_default')
        assert.equal(error.message, '自定义技能没有内置默认值。')
        return true
      },
    )
  })

  it('limits restore-default capability to the built-in viewing_route skill while keeping legacy built-ins unchanged', () => {
    assert.equal(VIEWING_ROUTE_SKILL_ID, 'viewing_route')
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'viewing_route', is_builtin: true }),
      ),
      true,
    )
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'contract_audit', is_builtin: true }),
      ),
      false,
    )
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'first_rent_checklist', is_builtin: true }),
      ),
      false,
    )
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'commute_first', is_builtin: true }),
      ),
      false,
    )
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'viewing_route', is_builtin: false }),
      ),
      false,
    )
    assert.equal(
      canResetWorkspaceSkillToDefault(
        makeSkill({ id: 'custom-1', is_builtin: false }),
      ),
      false,
    )
  })
})

function makeSkill(overrides: Partial<WorkspaceSkill> = {}): WorkspaceSkill {
  return {
    id: 'viewing_route',
    workspace_id: 'ws-1',
    name: '看房路线与约看话术',
    summary: '已自定义修改的看房简介',
    category: 'viewing',
    instructions: '已自定义修改的看房指令。',
    enabled: false,
    is_builtin: true,
    updated_at: '2026-12-09T09:00:00Z',
    ...overrides,
  }
}

function createResetHarness(initialWorkspaceId = 'ws-1') {
  const state = {
    workspaceId: initialWorkspaceId,
    busySkillIds: new Set<string>(),
  }
  const reset = useWorkspaceSkillReset({
    workspaceId: () => state.workspaceId,
    isSkillBusy: (skillId) => state.busySkillIds.has(skillId),
  })
  return { state, reset }
}

describe('WorkspaceSkillsSection built-in skill reset flow', () => {
  it('protects overwrite semantics with two-step confirmation and ignores custom, legacy built-in, or busy skills', async () => {
    const viewingSkill = makeSkill()
    const customSkill = makeSkill({
      id: 'custom-1',
      name: '周末看房清单',
      is_builtin: false,
      category: 'custom',
    })
    const legacyBuiltins = [
      makeSkill({
        id: 'contract_audit',
        name: '合同霸王条款审查',
        category: 'contract',
      }),
      makeSkill({
        id: 'first_rent_checklist',
        name: '首租避坑核查',
        category: 'screening',
      }),
      makeSkill({
        id: 'commute_first',
        name: '通勤优先决策',
        category: 'commute',
      }),
    ]
    const { state, reset } = createResetHarness()

    let fetchCount = 0
    globalThis.fetch = async () => {
      fetchCount += 1
      return jsonResponse(viewingSkill)
    }

    // Custom and legacy built-in skills cannot be reset to default
    assert.equal(reset.requestReset(customSkill), false)
    assert.deepEqual(await reset.confirmReset(customSkill), {
      status: 'ignored',
    })
    for (const legacy of legacyBuiltins) {
      assert.equal(reset.requestReset(legacy), false)
      assert.deepEqual(await reset.confirmReset(legacy), {
        status: 'ignored',
      })
    }
    assert.equal(reset.resettingId.value, null)

    // Busy skills (e.g. toggling or saving) cannot enter reset confirmation
    state.busySkillIds.add(viewingSkill.id)
    assert.equal(reset.requestReset(viewingSkill), false)
    assert.equal(reset.resettingId.value, null)
    state.busySkillIds.delete(viewingSkill.id)

    // Confirming without first requesting reset is rejected
    assert.deepEqual(await reset.confirmReset(viewingSkill), {
      status: 'ignored',
    })
    assert.equal(fetchCount, 0)

    // Step 1 opens inline confirmation without issuing PATCH
    assert.equal(reset.requestReset(viewingSkill), true)
    assert.equal(reset.resettingId.value, viewingSkill.id)
    assert.equal(reset.resetBusyId.value, null)
    assert.equal(fetchCount, 0)

    // Cancelling closes confirmation cleanly without issuing PATCH
    assert.equal(reset.cancelReset(), true)
    assert.equal(reset.resettingId.value, null)
    assert.equal(reset.cancelReset(), false)
    assert.equal(fetchCount, 0)
  })

  it('tracks reactive loading state and returns restored viewing_route skill on success', async () => {
    const editedViewing = makeSkill({
      id: 'viewing_route',
      summary: '用户自定义简介',
      instructions: '用户自定义指令',
      enabled: false,
    })
    const restoredViewing: WorkspaceSkill = {
      id: 'viewing_route',
      workspace_id: 'ws-1',
      name: '看房路线与约看话术',
      summary:
        '结合候选房源和已有看房安排，按片区分批规划路线并起草约看及缺项核实话术',
      category: 'viewing',
      instructions:
        '规划看房时用 search_listings 查候选，用 list_viewings 核对看房预约。',
      enabled: true,
      is_builtin: true,
      updated_at: '2026-12-09T08:00:00Z',
    }

    const { reset } = createResetHarness()

    let resolveFetch!: (response: Response) => void
    const calls: Array<{ url: string; init?: RequestInit }> = []
    globalThis.fetch = (input, init) => {
      calls.push({ url: String(input), init })
      return new Promise<Response>((resolve) => {
        resolveFetch = resolve
      })
    }

    assert.equal(reset.requestReset(editedViewing), true)
    const pendingReset = reset.confirmReset(editedViewing)

    // Observable loading state while PATCH is in-flight
    assert.equal(reset.resetBusyId.value, editedViewing.id)
    assert.equal(reset.resettingId.value, editedViewing.id)
    assert.equal(reset.cancelReset(), false)
    assert.deepEqual(await reset.confirmReset(editedViewing), {
      status: 'ignored',
    })
    assert.equal(calls.length, 1)
    assert.equal(calls[0]?.url, '/api/workspaces/ws-1/skills/viewing_route')
    assert.equal(calls[0]?.init?.method, 'PATCH')
    assert.deepEqual(JSON.parse(String(calls[0]?.init?.body)), {
      reset_to_default: true,
    })

    resolveFetch(jsonResponse(restoredViewing))
    assert.deepEqual(await pendingReset, {
      status: 'restored',
      skill: restoredViewing,
    })

    assert.equal(reset.resetBusyId.value, null)
    assert.equal(reset.resettingId.value, null)
  })

  it('returns friendly failure message and keeps confirmation open when reset fails', async () => {
    const editedSkill = makeSkill({
      summary: '保留中的简介',
      instructions: '保留中的指令',
      enabled: false,
    })
    const { reset } = createResetHarness()

    globalThis.fetch = async () =>
      jsonResponse({ detail: '工作区技能数据库暂时不可用。' }, 503)

    assert.equal(reset.requestReset(editedSkill), true)
    assert.deepEqual(await reset.confirmReset(editedSkill), {
      status: 'failed',
      message: '工作区技能数据库暂时不可用。',
    })

    assert.equal(reset.resetBusyId.value, null)
    assert.equal(reset.resettingId.value, editedSkill.id)

    // Retrying after a network error returns friendly fallback without internal codes
    globalThis.fetch = async () => {
      throw new TypeError('Failed to fetch')
    }
    const networkFailure = await reset.confirmReset(editedSkill)
    assert.deepEqual(networkFailure, {
      status: 'failed',
      message: '恢复默认设置失败，请稍后重试。',
    })
    assert.doesNotMatch(networkFailure.message, /[a-z]+_[a-z]+/i)
    assert.equal(reset.resetBusyId.value, null)
    assert.equal(reset.resettingId.value, editedSkill.id)
  })

  it('ignores stale reset resolution and failure after switching workspaces', async () => {
    const ws1Skill = makeSkill({ workspace_id: 'ws-1', enabled: false })
    const ws2Skill = makeSkill({
      workspace_id: 'ws-2',
      summary: '工作区 2 的简介',
      instructions: '工作区 2 的指令',
      enabled: false,
    })
    const { state, reset } = createResetHarness('ws-1')

    let resolveWs1!: (response: Response) => void
    globalThis.fetch = () =>
      new Promise<Response>((resolve) => {
        resolveWs1 = resolve
      })

    assert.equal(reset.requestReset(ws1Skill), true)
    const pendingWs1 = reset.confirmReset(ws1Skill)
    assert.equal(reset.resetBusyId.value, ws1Skill.id)

    // Switch to workspace 2 before ws-1 reset settles
    state.workspaceId = 'ws-2'
    reset.invalidate()
    assert.equal(reset.resettingId.value, null)
    assert.equal(reset.resetBusyId.value, null)

    // Start a fresh confirmation in workspace 2
    assert.equal(reset.requestReset(ws2Skill), true)

    // Stale ws-1 response arrives: must be ignored and keep ws-2 state intact
    resolveWs1(
      jsonResponse({
        ...ws1Skill,
        summary: '工作区 1 默认简介',
        enabled: true,
      }),
    )
    assert.deepEqual(await pendingWs1, { status: 'ignored' })
    assert.equal(reset.resettingId.value, ws2Skill.id)
    assert.equal(reset.resetBusyId.value, null)

    // Stale failure after switching workspaces is also ignored
    let rejectWs2!: (error: unknown) => void
    globalThis.fetch = () =>
      new Promise<Response>((_resolve, reject) => {
        rejectWs2 = reject
      })
    const pendingWs2 = reset.confirmReset(ws2Skill)
    assert.equal(reset.resetBusyId.value, ws2Skill.id)

    state.workspaceId = 'ws-3'
    reset.invalidate()
    rejectWs2(new TypeError('Failed to fetch'))
    assert.deepEqual(await pendingWs2, { status: 'ignored' })
    assert.equal(reset.resettingId.value, null)
    assert.equal(reset.resetBusyId.value, null)
  })

  it('invalidates in-flight reset requests on scope disposal so late responses never trigger post-unmount updates', async () => {
    const editedSkill = makeSkill({ enabled: false })
    const scope = effectScope()
    const reset = scope.run(() =>
      useWorkspaceSkillReset({
        workspaceId: () => 'ws-1',
      }),
    )!

    let resolveLate!: (response: Response) => void
    globalThis.fetch = () =>
      new Promise<Response>((resolve) => {
        resolveLate = resolve
      })

    assert.equal(reset.requestReset(editedSkill), true)
    const pendingLateSuccess = reset.confirmReset(editedSkill)
    assert.equal(reset.resetBusyId.value, editedSkill.id)

    // Simulate component unmount via Vue effectScope disposal
    scope.stop()
    assert.equal(reset.resettingId.value, null)
    assert.equal(reset.resetBusyId.value, null)

    resolveLate(jsonResponse({ ...editedSkill, enabled: true }))
    assert.deepEqual(await pendingLateSuccess, { status: 'ignored' })
    assert.equal(reset.resettingId.value, null)
    assert.equal(reset.resetBusyId.value, null)

    // Late rejection after unmount is also ignored
    const scope2 = effectScope()
    const reset2 = scope2.run(() =>
      useWorkspaceSkillReset({
        workspaceId: () => 'ws-1',
      }),
    )!
    let rejectLate!: (error: unknown) => void
    globalThis.fetch = () =>
      new Promise<Response>((_resolve, reject) => {
        rejectLate = reject
      })

    assert.equal(reset2.requestReset(editedSkill), true)
    const pendingLateError = reset2.confirmReset(editedSkill)
    scope2.stop()
    rejectLate(new TypeError('Failed to fetch'))
    assert.deepEqual(await pendingLateError, { status: 'ignored' })
    assert.equal(reset2.resettingId.value, null)
    assert.equal(reset2.resetBusyId.value, null)
  })
})
