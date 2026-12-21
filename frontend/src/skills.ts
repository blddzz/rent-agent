import { requestJson } from './http'

export type SkillCategory =
  'contract' | 'screening' | 'commute' | 'viewing' | 'custom'

export interface WorkspaceSkill {
  id: string
  workspace_id: string
  name: string
  summary: string
  category: SkillCategory
  instructions: string
  enabled: boolean
  is_builtin: boolean
  updated_at: string
}

export interface WorkspaceSkillCreateInput {
  name: string
  summary?: string
  category?: SkillCategory
  instructions: string
  enabled?: boolean
}

export interface WorkspaceSkillUpdateInput {
  enabled?: boolean
  name?: string
  summary?: string
  category?: SkillCategory
  instructions?: string
}

export const SKILL_CATEGORIES: readonly SkillCategory[] = [
  'contract',
  'screening',
  'commute',
  'viewing',
  'custom',
]

export const VIEWING_ROUTE_SKILL_ID = 'viewing_route'

export function canResetWorkspaceSkillToDefault(
  skill: Pick<WorkspaceSkill, 'id' | 'is_builtin'>,
): boolean {
  return skill.is_builtin && skill.id === VIEWING_ROUTE_SKILL_ID
}

export const skillCategoryLabels: Record<SkillCategory, string> = {
  contract: '合同审查',
  screening: '房源核查',
  commute: '通勤决策',
  viewing: '看房安排',
  custom: '自定义',
}

function workspaceSkillsRoute(workspaceId: string): string {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/skills`
}

export function fetchWorkspaceSkills(
  workspaceId: string,
): Promise<WorkspaceSkill[]> {
  return requestJson<WorkspaceSkill[]>(workspaceSkillsRoute(workspaceId), {
    cache: 'no-store',
  })
}

export function createWorkspaceSkill(
  workspaceId: string,
  input: WorkspaceSkillCreateInput,
): Promise<WorkspaceSkill> {
  return requestJson<WorkspaceSkill>(workspaceSkillsRoute(workspaceId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name: input.name.trim(),
      summary: input.summary?.trim() ?? '',
      category: input.category ?? 'custom',
      instructions: input.instructions.trim(),
      enabled: input.enabled ?? true,
    }),
  })
}

export function updateWorkspaceSkill(
  workspaceId: string,
  skillId: string,
  patch: WorkspaceSkillUpdateInput,
): Promise<WorkspaceSkill> {
  const body: WorkspaceSkillUpdateInput = {}
  if (patch.enabled !== undefined) body.enabled = patch.enabled
  if (patch.name !== undefined) body.name = patch.name.trim()
  if (patch.summary !== undefined) body.summary = patch.summary.trim()
  if (patch.category !== undefined) body.category = patch.category
  if (patch.instructions !== undefined) {
    body.instructions = patch.instructions.trim()
  }

  return requestJson<WorkspaceSkill>(
    `${workspaceSkillsRoute(workspaceId)}/${encodeURIComponent(skillId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
  )
}

export function resetWorkspaceSkillToDefault(
  workspaceId: string,
  skillId: string,
): Promise<WorkspaceSkill> {
  return requestJson<WorkspaceSkill>(
    `${workspaceSkillsRoute(workspaceId)}/${encodeURIComponent(skillId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reset_to_default: true }),
    },
  )
}

export function deleteWorkspaceSkill(
  workspaceId: string,
  skillId: string,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${workspaceSkillsRoute(workspaceId)}/${encodeURIComponent(skillId)}`,
    { method: 'DELETE' },
  )
}
