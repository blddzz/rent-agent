export const V2_WORKSPACE_STORAGE_KEY = 'rent-agent-v2-workspace-id'
const V2_SESSION_KEY_PREFIX = 'rent-agent-v2-ws-session-'

export function readV2SavedWorkspaceId(): string | null {
  try {
    const raw = localStorage.getItem(V2_WORKSPACE_STORAGE_KEY)?.trim()
    return raw || null
  } catch {
    return null
  }
}

export function saveV2WorkspaceId(workspaceId: string | null): void {
  try {
    if (workspaceId) {
      localStorage.setItem(V2_WORKSPACE_STORAGE_KEY, workspaceId)
    } else {
      localStorage.removeItem(V2_WORKSPACE_STORAGE_KEY)
    }
  } catch {
    // Storage may be blocked in restricted browser contexts.
  }
}

export function readV2SavedSessionId(workspaceId: string): string | null {
  if (!workspaceId) return null
  try {
    const raw = localStorage
      .getItem(`${V2_SESSION_KEY_PREFIX}${workspaceId}`)
      ?.trim()
    return raw || null
  } catch {
    return null
  }
}

export function saveV2SessionId(
  workspaceId: string,
  sessionId: string | null,
): void {
  if (!workspaceId) return
  try {
    const key = `${V2_SESSION_KEY_PREFIX}${workspaceId}`
    if (sessionId) {
      localStorage.setItem(key, sessionId)
    } else {
      localStorage.removeItem(key)
    }
  } catch {
    // Storage may be blocked in restricted browser contexts.
  }
}
