import { requestJson } from './http'

export interface Workspace {
  id: string
  name: string
  city: string | null
  max_monthly_rent_cny: number | null
  lease_months: number | null
  destination_address: string | null
  preferences_text: string
  created_at: string
  updated_at: string
  session_count: number
  listing_count: number
  pending_count: number
}

export interface WorkspaceCreateInput {
  name: string
  city?: string | null
  max_monthly_rent_cny?: number | null
  lease_months?: number | null
  destination_address?: string | null
  preferences_text?: string
}

export interface WorkspaceUpdateInput {
  name?: string
  city?: string | null
  max_monthly_rent_cny?: number | null
  lease_months?: number | null
  destination_address?: string | null
  preferences_text?: string
}

export const WORKSPACE_STORAGE_KEY = 'rent-agent-workspace-id'

const route = '/api/workspaces'

export function fetchWorkspaces(): Promise<Workspace[]> {
  return requestJson<Workspace[]>(route, { cache: 'no-store' })
}

export function createWorkspace(
  data: WorkspaceCreateInput,
): Promise<Workspace> {
  return requestJson<Workspace>(route, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function updateWorkspace(
  workspaceId: string,
  data: WorkspaceUpdateInput,
): Promise<Workspace> {
  return requestJson<Workspace>(`${route}/${encodeURIComponent(workspaceId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
}

export function deleteWorkspace(
  workspaceId: string,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${route}/${encodeURIComponent(workspaceId)}`,
    { method: 'DELETE' },
  )
}

export function readSavedWorkspaceId(): string | null {
  try {
    const value = localStorage.getItem(WORKSPACE_STORAGE_KEY)?.trim()
    return value || null
  } catch {
    return null
  }
}

export function saveWorkspaceId(id: string): void {
  try {
    localStorage.setItem(WORKSPACE_STORAGE_KEY, id)
  } catch {
    // Browser storage may be unavailable.
  }
}

export function formatRelativeTime(iso: string, now = Date.now()): string {
  const date = new Date(iso)
  const ts = date.getTime()
  if (Number.isNaN(ts)) return ''
  const diffSec = Math.max(0, Math.floor((now - ts) / 1000))
  if (diffSec < 60) return '刚刚'
  const diffMin = Math.floor(diffSec / 60)
  if (diffMin < 60) return `${diffMin} 分钟前`
  const diffHour = Math.floor(diffMin / 60)
  if (diffHour < 24) {
    const nowDate = new Date(now)
    if (
      date.getFullYear() === nowDate.getFullYear() &&
      date.getMonth() === nowDate.getMonth() &&
      date.getDate() === nowDate.getDate()
    ) {
      return `${diffHour} 小时前`
    }
    return '昨天'
  }
  const diffDay = Math.floor(diffHour / 24)
  if (diffDay === 1) return '昨天'
  if (diffDay < 7) return `${diffDay} 天前`
  return `${date.getMonth() + 1}/${date.getDate()}`
}

export type TimeBucket = '今天' | '近 7 天' | '更早'

export function timeBucketFor(iso: string, now = Date.now()): TimeBucket {
  const date = new Date(iso)
  const ts = date.getTime()
  if (Number.isNaN(ts)) return '更早'
  const todayStart = new Date(now)
  todayStart.setHours(0, 0, 0, 0)
  if (ts >= todayStart.getTime()) return '今天'
  const weekStart = todayStart.getTime() - 6 * 24 * 60 * 60 * 1000
  if (ts >= weekStart) return '近 7 天'
  return '更早'
}
