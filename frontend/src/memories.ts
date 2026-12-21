import { requestJson } from './http'

export type MemoryCategory = 'dealbreaker' | 'preference' | 'decision' | 'fact'

export interface WorkspaceMemory {
  id: string
  workspace_id: string
  category: MemoryCategory
  content: string
  source_kind: 'user' | 'agent' | string
  pinned: boolean
  created_at: string
  updated_at: string
}

export interface WorkspaceMemoryCreateInput {
  content: string
  category?: MemoryCategory
  pinned?: boolean
}

export interface WorkspaceMemoryUpdateInput {
  content?: string
  category?: MemoryCategory
  pinned?: boolean
}

export const MEMORY_CATEGORIES: readonly MemoryCategory[] = [
  'dealbreaker',
  'preference',
  'decision',
  'fact',
]

export const memoryCategoryLabels: Record<MemoryCategory, string> = {
  dealbreaker: '硬性雷区',
  preference: '取舍偏好',
  decision: '决策记录',
  fact: '个人情况',
}

function workspaceMemoriesRoute(workspaceId: string): string {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/memories`
}

export function fetchWorkspaceMemories(
  workspaceId: string,
): Promise<WorkspaceMemory[]> {
  return requestJson<WorkspaceMemory[]>(workspaceMemoriesRoute(workspaceId), {
    cache: 'no-store',
  })
}

export function createWorkspaceMemory(
  workspaceId: string,
  input: WorkspaceMemoryCreateInput,
): Promise<WorkspaceMemory> {
  const body: WorkspaceMemoryCreateInput = {
    content: input.content.trim(),
  }
  if (input.category !== undefined) body.category = input.category
  if (input.pinned !== undefined) body.pinned = input.pinned

  return requestJson<WorkspaceMemory>(workspaceMemoriesRoute(workspaceId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function updateWorkspaceMemory(
  workspaceId: string,
  memoryId: string,
  patch: WorkspaceMemoryUpdateInput,
): Promise<WorkspaceMemory> {
  const body: WorkspaceMemoryUpdateInput = {}
  if (patch.content !== undefined) body.content = patch.content.trim()
  if (patch.category !== undefined) body.category = patch.category
  if (patch.pinned !== undefined) body.pinned = patch.pinned

  return requestJson<WorkspaceMemory>(
    `${workspaceMemoriesRoute(workspaceId)}/${encodeURIComponent(memoryId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
  )
}

export function deleteWorkspaceMemory(
  workspaceId: string,
  memoryId: string,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${workspaceMemoriesRoute(workspaceId)}/${encodeURIComponent(memoryId)}`,
    { method: 'DELETE' },
  )
}
