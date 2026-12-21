import { getCurrentScope, onScopeDispose, ref } from 'vue'
import { ApiError } from './http'
import {
  canResetWorkspaceSkillToDefault,
  resetWorkspaceSkillToDefault,
  type WorkspaceSkill,
} from './skills'

export type WorkspaceSkillResetOutcome =
  | { status: 'restored'; skill: WorkspaceSkill }
  | { status: 'failed'; message: string }
  | { status: 'ignored' }

export interface UseWorkspaceSkillResetOptions {
  workspaceId: () => string
  isSkillBusy?: (skillId: string) => boolean
}

export function useWorkspaceSkillReset(options: UseWorkspaceSkillResetOptions) {
  const resettingId = ref<string | null>(null)
  const resetBusyId = ref<string | null>(null)
  let activeToken = 0

  function requestReset(skill: WorkspaceSkill): boolean {
    if (
      !canResetWorkspaceSkillToDefault(skill) ||
      resetBusyId.value !== null ||
      options.isSkillBusy?.(skill.id)
    ) {
      return false
    }
    resettingId.value = skill.id
    return true
  }

  function cancelReset(): boolean {
    if (resetBusyId.value !== null || resettingId.value === null) {
      return false
    }
    resettingId.value = null
    return true
  }

  async function confirmReset(
    skill: WorkspaceSkill,
  ): Promise<WorkspaceSkillResetOutcome> {
    if (
      !canResetWorkspaceSkillToDefault(skill) ||
      resetBusyId.value !== null ||
      resettingId.value !== skill.id ||
      options.isSkillBusy?.(skill.id)
    ) {
      return { status: 'ignored' }
    }

    const wsId = options.workspaceId()
    const token = ++activeToken
    resetBusyId.value = skill.id

    try {
      const restored = await resetWorkspaceSkillToDefault(wsId, skill.id)
      if (token !== activeToken || wsId !== options.workspaceId()) {
        return { status: 'ignored' }
      }
      resettingId.value = null
      return { status: 'restored', skill: restored }
    } catch (cause) {
      if (token !== activeToken || wsId !== options.workspaceId()) {
        return { status: 'ignored' }
      }
      return {
        status: 'failed',
        message:
          cause instanceof ApiError
            ? cause.message
            : '恢复默认设置失败，请稍后重试。',
      }
    } finally {
      if (token === activeToken) {
        resetBusyId.value = null
      }
    }
  }

  function invalidate() {
    activeToken += 1
    resettingId.value = null
    resetBusyId.value = null
  }

  if (getCurrentScope()) {
    onScopeDispose(invalidate)
  }

  return {
    resettingId,
    resetBusyId,
    requestReset,
    cancelReset,
    confirmReset,
    invalidate,
  }
}
