import {
  fetchWorkspaces,
  type Workspace,
  type WorkspaceUpdateInput,
} from '../workspaces'
import type { ApprovalView } from './types'

const editableFields: (keyof WorkspaceUpdateInput)[] = [
  'name',
  'city',
  'max_monthly_rent_cny',
  'lease_months',
  'destination_address',
  'preferences_text',
]

export function createWorkspaceFacts(
  apply: (rows: Workspace[]) => void,
  onError: () => void = () => {},
) {
  const seen = new Set<string>()
  let lastHistory: ApprovalView[] | undefined
  let lastVersion: { sessionId: string; generation: number } | undefined
  let refreshNeeded = false
  let latest: Promise<Workspace[]> | undefined

  // Full loads and background refreshes share ordering, but only full loads
  // may choose a workspace or change the session binding.
  function startRead() {
    latest = fetchWorkspaces()
    return latest
  }

  async function read() {
    let request = startRead()
    for (;;) {
      try {
        const rows = await request
        if (request === latest) return rows
      } catch (error) {
        if (request === latest) throw error
      }
      request = latest!
    }
  }

  function observe(
    history: ApprovalView[],
    version?: { sessionId: string; generation: number },
  ) {
    if (
      version &&
      lastVersion?.sessionId === version.sessionId &&
      version.generation > lastVersion.generation
    ) {
      refreshNeeded = true
    }
    lastVersion = version
    if (history === lastHistory && !refreshNeeded) return
    lastHistory = history
    const ids = history
      .filter(
        (card) =>
          (card.tool_name === 'update_workspace_preferences' ||
            card.tool_name === 'save_external_candidate' ||
            card.tool_name === 'import_listing') &&
          card.status === 'completed' &&
          !seen.has(card.id),
      )
      .map((card) => card.id)
    if (!ids.length && !refreshNeeded) return
    const refreshForRewind = refreshNeeded
    refreshNeeded = false
    ids.forEach((id) => seen.add(id))
    const request = startRead()
    void request.then(
      (rows) => {
        if (request === latest) apply(rows)
      },
      () => {
        ids.forEach((id) => seen.delete(id))
        if (request === latest) {
          if (refreshForRewind) refreshNeeded = true
          onError()
        }
      },
    )
  }

  async function checkEdit(original: Workspace) {
    const request = startRead()
    const rows = await request
    if (request !== latest) return false
    apply(rows)
    const current = rows.find((row) => row.id === original.id)
    return (
      !!current &&
      editableFields.every((field) => original[field] === current[field])
    )
  }
  return { read, observe, checkEdit }
}
