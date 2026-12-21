import {
  hasWorkspaceSynced,
  turnExecutedTools,
  type PendingAction,
  type Turn,
} from '../agent'

export interface TurnSideEffects {
  refreshListings: boolean
  refreshWorkspace: boolean
  refreshMemories: boolean
}

const NO_SIDE_EFFECTS: TurnSideEffects = {
  refreshListings: false,
  refreshWorkspace: false,
  refreshMemories: false,
}

const LISTING_MUTATION_TOOLS = [
  'import_listing',
  'save_external_candidate',
] as const

const TURN_LISTING_TOOLS = [...LISTING_MUTATION_TOOLS] as const

const TURN_WORKSPACE_TOOLS = ['update_workspace_preferences'] as const

const TURN_MEMORY_TOOLS = ['record_workspace_memory'] as const

const VIEWING_APPROVAL_TOOLS = ['manage_viewing'] as const

const LISTING_APPROVAL_TOOL_SET: ReadonlySet<string> = new Set(
  LISTING_MUTATION_TOOLS,
)
const WORKSPACE_TOOL_SET: ReadonlySet<string> = new Set(TURN_WORKSPACE_TOOLS)
const MEMORY_TOOL_SET: ReadonlySet<string> = new Set(TURN_MEMORY_TOOLS)
const VIEWING_APPROVAL_TOOL_SET: ReadonlySet<string> = new Set(
  VIEWING_APPROVAL_TOOLS,
)

export function deriveTurnEffects(turn: Turn): TurnSideEffects {
  return {
    refreshListings: turnExecutedTools(turn, TURN_LISTING_TOOLS),
    refreshWorkspace:
      turnExecutedTools(turn, TURN_WORKSPACE_TOOLS) || hasWorkspaceSynced(turn),
    refreshMemories: turnExecutedTools(turn, TURN_MEMORY_TOOLS),
  }
}

export function deriveApprovalEffects(action: PendingAction): TurnSideEffects {
  if (action.status !== 'approved') {
    return { ...NO_SIDE_EFFECTS }
  }
  if (LISTING_APPROVAL_TOOL_SET.has(action.tool)) {
    return {
      refreshListings: true,
      refreshWorkspace: false,
      refreshMemories: true,
    }
  }
  if (WORKSPACE_TOOL_SET.has(action.tool)) {
    return {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: true,
    }
  }
  if (MEMORY_TOOL_SET.has(action.tool)) {
    return {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: true,
    }
  }
  if (VIEWING_APPROVAL_TOOL_SET.has(action.tool)) {
    return {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: false,
    }
  }
  return {
    refreshListings: true,
    refreshWorkspace: true,
    refreshMemories: true,
  }
}
