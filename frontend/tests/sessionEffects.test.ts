import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import type { PendingAction, TraceStep, Turn } from '../src/agent'
import {
  deriveApprovalEffects,
  deriveTurnEffects,
} from '../src/session/effects'

function makeTurn(tool: string, status = 'ok', steps?: TraceStep[]): Turn {
  return {
    id: 1,
    text: '帮我处理一下',
    reply: '已处理',
    mode: 'model',
    trace: {
      tool,
      status,
      arguments: {},
      result: {},
      ...(steps ? { steps } : {}),
    },
    metrics: {
      load_ms: 10,
      sql_queries: 2,
      estimated_input_tokens: 100,
      output_reserved: 256,
      trimmed_tools: 0,
      summarized_turns: 0,
    },
  }
}

function makePendingAction(
  tool: PendingAction['tool'],
  status: PendingAction['status'],
): PendingAction {
  return {
    id: 'act-1',
    session_id: '0123456789abcdef0123456789abcdef',
    workspace_id: 'ws-1',
    tool,
    title: '待审批操作',
    summary: '需要确认后写入工作区',
    preview: {},
    status,
    created_at: '2026-12-07T08:00:00Z',
  }
}

describe('session/effects.ts', () => {
  it('derives side effects from top-level trace tools when status is ok', () => {
    for (const listingTool of ['import_listing', 'save_external_candidate']) {
      assert.deepEqual(deriveTurnEffects(makeTurn(listingTool, 'ok')), {
        refreshListings: true,
        refreshWorkspace: false,
        refreshMemories: false,
      })
    }

    assert.deepEqual(deriveTurnEffects(makeTurn('confirm_viewing', 'ok')), {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: false,
    })

    assert.deepEqual(
      deriveTurnEffects(makeTurn('update_workspace_preferences', 'ok')),
      {
        refreshListings: false,
        refreshWorkspace: true,
        refreshMemories: false,
      },
    )

    assert.deepEqual(
      deriveTurnEffects(makeTurn('record_workspace_memory', 'ok')),
      {
        refreshListings: false,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    )

    assert.deepEqual(deriveTurnEffects(makeTurn('search_listings', 'ok')), {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: false,
    })

    assert.deepEqual(deriveTurnEffects(makeTurn('list_viewings', 'ok')), {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: false,
    })
  })

  it('refreshes workspace when trace.result.workspace_synced is true', () => {
    const turn = makeTurn('search_external_listings', 'ok')
    turn.trace.result = { workspace_synced: true }

    assert.deepEqual(deriveTurnEffects(turn), {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: false,
    })

    const askTurn = makeTurn('ask_user', 'needs_input')
    askTurn.trace.result = { workspace_synced: true }

    assert.deepEqual(deriveTurnEffects(askTurn), {
      refreshListings: false,
      refreshWorkspace: true,
      refreshMemories: false,
    })
  })

  it('derives combined side effects across multi-step trace.steps chains', () => {
    const turn = makeTurn('respond_to_user', 'ok', [
      {
        tool: 'save_external_candidate',
        arguments: {},
        status: 'ok',
        result: {},
      },
      {
        tool: 'update_workspace_preferences',
        arguments: {},
        status: 'ok',
        result: {},
      },
      {
        tool: 'record_workspace_memory',
        arguments: {},
        status: 'ok',
        result: {},
      },
    ])

    assert.deepEqual(deriveTurnEffects(turn), {
      refreshListings: true,
      refreshWorkspace: true,
      refreshMemories: true,
    })
  })

  it('does not trigger turn side effects when tool status is not ok', () => {
    for (const status of [
      'pending_approval',
      'awaiting_approval',
      'blocked',
      'error',
      'needs_input',
    ]) {
      assert.deepEqual(deriveTurnEffects(makeTurn('import_listing', status)), {
        refreshListings: false,
        refreshWorkspace: false,
        refreshMemories: false,
      })
    }

    const failedStepsTurn = makeTurn('respond_to_user', 'ok', [
      {
        tool: 'save_external_candidate',
        arguments: {},
        status: 'pending_approval',
        result: {},
      },
      {
        tool: 'update_workspace_preferences',
        arguments: {},
        status: 'error',
        result: {},
      },
      {
        tool: 'record_workspace_memory',
        arguments: {},
        status: 'blocked',
        result: {},
      },
    ])

    assert.deepEqual(deriveTurnEffects(failedStepsTurn), {
      refreshListings: false,
      refreshWorkspace: false,
      refreshMemories: false,
    })
  })

  it('derives approval side effects matching AgentWorkspace handleActionResolved rules', () => {
    assert.deepEqual(
      deriveApprovalEffects(
        makePendingAction('save_external_candidate', 'approved'),
      ),
      {
        refreshListings: true,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    )

    assert.deepEqual(
      deriveApprovalEffects(makePendingAction('import_listing', 'approved')),
      {
        refreshListings: true,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    )

    assert.deepEqual(
      deriveApprovalEffects(
        makePendingAction('update_workspace_preferences', 'approved'),
      ),
      {
        refreshListings: false,
        refreshWorkspace: true,
        refreshMemories: true,
      },
    )

    assert.deepEqual(
      deriveApprovalEffects(
        makePendingAction('record_workspace_memory', 'approved'),
      ),
      {
        refreshListings: false,
        refreshWorkspace: false,
        refreshMemories: true,
      },
    )

    assert.deepEqual(
      deriveApprovalEffects(makePendingAction('manage_viewing', 'approved')),
      {
        refreshListings: false,
        refreshWorkspace: true,
        refreshMemories: false,
      },
    )

    assert.deepEqual(
      deriveApprovalEffects(
        makePendingAction('unknown_future_tool', 'approved'),
      ),
      {
        refreshListings: true,
        refreshWorkspace: true,
        refreshMemories: true,
      },
    )
  })

  it('returns all false approval side effects when pending action is rejected or still pending', () => {
    for (const status of ['rejected', 'pending'] as const) {
      for (const tool of [
        'save_external_candidate',
        'import_listing',
        'update_workspace_preferences',
        'record_workspace_memory',
        'manage_viewing',
      ] as const) {
        assert.deepEqual(
          deriveApprovalEffects(makePendingAction(tool, status)),
          {
            refreshListings: false,
            refreshWorkspace: false,
            refreshMemories: false,
          },
        )
      }
    }
  })
})
