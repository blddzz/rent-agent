import assert from 'node:assert/strict'
import { afterEach, beforeEach, describe, it } from 'node:test'

import type { PendingImage } from '../src/imageUpload'
import {
  beginWorkspaceTransition,
  createV2AsyncScope,
  reconcileDraftAfterSend,
  runCreateSession,
  runImagePickBatch,
  runWorkspaceLoad,
} from '../src/v2/composerGuard'
import {
  V2_WORKSPACE_STORAGE_KEY,
  readV2SavedSessionId,
  readV2SavedWorkspaceId,
  saveV2SessionId,
  saveV2WorkspaceId,
} from '../src/v2/storage'
import type { SessionSummary } from '../src/v2/types'
import { WORKSPACE_STORAGE_KEY, type Workspace } from '../src/workspaces'

const originalLocalStorage = globalThis.localStorage

function createMemoryStorage(): Storage {
  const data = new Map<string, string>()
  return {
    get length() {
      return data.size
    },
    clear() {
      data.clear()
    },
    getItem(key: string) {
      return data.has(key) ? (data.get(key) ?? null) : null
    },
    key(index: number) {
      return [...data.keys()][index] ?? null
    },
    removeItem(key: string) {
      data.delete(key)
    },
    setItem(key: string, value: string) {
      data.set(key, String(value))
    },
  }
}

function makeImage(id: string, filename = `${id}.png`): PendingImage {
  return {
    id,
    previewUrl: `blob:${id}`,
    attachment: {
      filename,
      mime_type: 'image/png',
      data_base64: `b64_${id}`,
    },
  }
}

function makeWorkspace(id: string, name = id): Workspace {
  return {
    id,
    name,
    city: '杭州',
    max_monthly_rent_cny: 4000,
    lease_months: 12,
    destination_address: null,
    preferences_text: '',
    created_at: '2026-12-16T04:00:00.000000Z',
    updated_at: '2026-12-16T04:00:00.000000Z',
    session_count: 1,
    listing_count: 0,
    pending_count: 0,
  }
}

function makeSession(id: string, workspaceId: string): SessionSummary {
  return {
    id,
    workspace_id: workspaceId,
    title: id,
    archived: false,
    history_generation: 0,
    compaction_count: 0,
    created_at: '2026-12-16T04:00:00.000000Z',
    updated_at: '2026-12-16T04:00:00.000000Z',
  }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

describe('v2/storage.ts workspace isolation', () => {
  beforeEach(() => {
    globalThis.localStorage = createMemoryStorage()
  })

  afterEach(() => {
    globalThis.localStorage = originalLocalStorage
  })

  it('uses an independent localStorage key for V2 workspace selection and never touches V1 key', () => {
    assert.notEqual(V2_WORKSPACE_STORAGE_KEY, WORKSPACE_STORAGE_KEY)
    globalThis.localStorage.setItem(WORKSPACE_STORAGE_KEY, 'v1_ws')

    assert.equal(readV2SavedWorkspaceId(), null)

    saveV2WorkspaceId('v2_ws')
    assert.equal(readV2SavedWorkspaceId(), 'v2_ws')
    assert.equal(
      globalThis.localStorage.getItem(WORKSPACE_STORAGE_KEY),
      'v1_ws',
    )

    saveV2WorkspaceId(null)
    assert.equal(readV2SavedWorkspaceId(), null)
    assert.equal(
      globalThis.localStorage.getItem(WORKSPACE_STORAGE_KEY),
      'v1_ws',
    )

    saveV2SessionId('v2_ws', 'sess_1')
    assert.equal(readV2SavedSessionId('v2_ws'), 'sess_1')
  })
})

describe('v2/composerGuard.ts', () => {
  it('reconciles draft after send without clearing newly edited text or newly added attachments', () => {
    const revoked: string[] = []
    const img1 = makeImage('img1')
    const img2 = makeImage('img2')

    // Unchanged draft + sent image clears both and revokes sent image preview URL.
    const exact = reconcileDraftAfterSend(
      '查滨江一居室',
      [img1],
      { text: '查滨江一居室', imageIds: ['img1'] },
      (url) => revoked.push(url),
    )
    assert.equal(exact.draft, '')
    assert.deepEqual(exact.images, [])
    assert.equal(exact.removedCount, 1)
    assert.deepEqual(revoked, ['blob:img1'])

    // User edited text and added img2 while img1 was sending: preserve both new text and img2.
    revoked.length = 0
    const edited = reconcileDraftAfterSend(
      '补充要求：近地铁',
      [img1, img2],
      { text: '查滨江一居室', imageIds: ['img1'] },
      (url) => revoked.push(url),
    )
    assert.equal(edited.draft, '补充要求：近地铁')
    assert.deepEqual(
      edited.images.map((item) => item.id),
      ['img2'],
    )
    assert.deepEqual(revoked, ['blob:img1'])

    // User manually removed img1 during send and added img2: must not double-revoke img1.
    revoked.length = 0
    const replaced = reconcileDraftAfterSend(
      '查滨江一居室',
      [img2],
      { text: '查滨江一居室', imageIds: ['img1'] },
      (url) => revoked.push(url),
    )
    assert.equal(replaced.draft, '')
    assert.deepEqual(
      replaced.images.map((item) => item.id),
      ['img2'],
    )
    assert.deepEqual(revoked, [])
  })

  it('drops stale image compression results and revokes preview URLs after session switch', async () => {
    const first = deferred<PendingImage>()
    const appended: PendingImage[] = []
    const errors: string[] = []
    const revoked: string[] = []
    let current = true
    let prepareCalls = 0

    const file1 = new File(['a'], '1.png', { type: 'image/png' })
    const file2 = new File(['b'], '2.png', { type: 'image/png' })

    const batch = runImagePickBatch({
      files: [file1, file2],
      maxAttachments: 4,
      isSupported: () => true,
      prepare: async () => {
        prepareCalls += 1
        return first.promise
      },
      revokeUrl: (url) => revoked.push(url),
      isCurrent: () => current,
      getCurrentCount: () => appended.length,
      onAppend: (img) => appended.push(img),
      onError: (msg) => errors.push(msg),
    })

    // User switches session while the first image is still compressing.
    current = false
    first.resolve(makeImage('stale'))
    await batch

    assert.equal(prepareCalls, 1)
    assert.deepEqual(appended, [])
    assert.deepEqual(errors, [])
    assert.deepEqual(revoked, ['blob:stale'])

    // Also revoke when compression resolves after capacity was filled concurrently.
    const overflowRevoked: string[] = []
    const overflowErrors: string[] = []
    const existing: PendingImage[] = [makeImage('e1')]
    const overflow = deferred<PendingImage>()
    const file3 = new File(['c'], '3.png', { type: 'image/png' })
    const overflowBatch = runImagePickBatch({
      files: [file3],
      maxAttachments: 2,
      isSupported: () => true,
      prepare: async () => overflow.promise,
      revokeUrl: (url) => overflowRevoked.push(url),
      isCurrent: () => true,
      getCurrentCount: () => existing.length,
      onAppend: (img) => existing.push(img),
      onError: (msg) => overflowErrors.push(msg),
    })
    // Another batch finishes first and fills the remaining slot while file3 is compressing.
    const fasterBatch = runImagePickBatch({
      files: [new File(['d'], '4.png', { type: 'image/png' })],
      maxAttachments: 2,
      isSupported: () => true,
      prepare: async () => makeImage('e2'),
      revokeUrl: (url) => overflowRevoked.push(url),
      isCurrent: () => true,
      getCurrentCount: () => existing.length,
      onAppend: (img) => existing.push(img),
      onError: (msg) => overflowErrors.push(msg),
    })
    await fasterBatch
    overflow.resolve(makeImage('overflow'))
    await overflowBatch

    assert.deepEqual(
      existing.map((item) => item.id),
      ['e1', 'e2'],
    )
    assert.deepEqual(overflowRevoked, ['blob:overflow'])
    assert.equal(overflowErrors.length, 1)
  })

  it('unbinds old controller before switching workspace or loading a new workspace list', async () => {
    const scope = createV2AsyncScope()
    const events: string[] = []
    let workspaceId = 'ws_old'
    let boundWorkspaceId: string | null = 'ws_old'
    let activeSessionId: string | null = 'sess_old'
    let savedWorkspaceId: string | null = 'ws_old'

    beginWorkspaceTransition({
      scope,
      nextWorkspaceId: 'ws_new',
      resetComposer: () => events.push('reset-composer'),
      clearSessions: () => events.push('clear-sessions'),
      closeController: () => {
        boundWorkspaceId = null
        activeSessionId = null
        events.push('close-controller')
      },
      setWorkspaceId: (id) => {
        workspaceId = id
        events.push(`set-ws:${id}`)
      },
      saveWorkspaceId: (id) => {
        savedWorkspaceId = id
        events.push(`save-ws:${id ?? 'null'}`)
      },
    })

    assert.equal(boundWorkspaceId, null)
    assert.equal(activeSessionId, null)
    assert.equal(workspaceId, 'ws_new')
    assert.equal(savedWorkspaceId, 'ws_new')
    assert.ok(
      events.indexOf('close-controller') < events.indexOf('set-ws:ws_new'),
    )

    // Simulate loadWorkspaces discovering a different workspace while old controller is bound.
    events.length = 0
    workspaceId = 'ws_deleted'
    boundWorkspaceId = 'ws_deleted'
    activeSessionId = 'sess_deleted'
    const fetchGate = deferred<Workspace[]>()
    let loading = false

    const loadPromise = runWorkspaceLoad({
      scope,
      preferredId: 'ws_fallback',
      fetchList: () => fetchGate.promise,
      readSavedWorkspaceId: () => 'ws_deleted',
      saveWorkspaceId: (id) => {
        savedWorkspaceId = id
        events.push(`save-ws:${id ?? 'null'}`)
      },
      getWorkspaceId: () => workspaceId,
      setWorkspaceId: (id) => {
        workspaceId = id
        events.push(`set-ws:${id}`)
      },
      setWorkspaces: () => events.push('set-workspaces'),
      setLoading: (val) => {
        loading = val
      },
      getBoundWorkspaceId: () => boundWorkspaceId,
      hasActiveSession: () => activeSessionId !== null,
      unbindController: () => {
        boundWorkspaceId = null
        activeSessionId = null
        events.push('unbind-controller')
      },
      loadSessions: async (wsId) => {
        assert.equal(boundWorkspaceId, null)
        events.push(`load-sessions:${wsId}`)
      },
      onError: () => events.push('error'),
    })

    assert.equal(loading, true)
    fetchGate.resolve([makeWorkspace('ws_fallback')])
    await loadPromise

    assert.equal(loading, false)
    assert.equal(workspaceId, 'ws_fallback')
    assert.equal(savedWorkspaceId, 'ws_fallback')
    assert.ok(
      events.indexOf('unbind-controller') <
        events.indexOf('set-ws:ws_fallback'),
    )
    assert.ok(
      events.indexOf('unbind-controller') <
        events.indexOf('load-sessions:ws_fallback'),
    )
  })

  it('prevents async session creation from leaking into a switched workspace or overriding a newly opened session', async () => {
    const scope = createV2AsyncScope()
    let workspaceId = 'ws_a'
    const upserted: SessionSummary[] = []
    const opened: string[] = []
    const focused: string[] = []
    const errors: string[] = []
    let creating = false

    const createCrossWs = deferred<SessionSummary>()
    const p1 = runCreateSession({
      scope,
      workspaceId: 'ws_a',
      getWorkspaceId: () => workspaceId,
      create: () => createCrossWs.promise,
      setCreating: (val) => {
        creating = val
      },
      onUpsert: (s) => {
        upserted.push(s)
      },
      onOpen: async (id) => {
        opened.push(id)
        return true
      },
      onFocus: () => {
        focused.push('focused')
      },
      onError: () => {
        errors.push('err')
      },
    })
    assert.equal(creating, true)

    // User switches to ws_b while create in ws_a is still in flight.
    scope.invalidateWorkspaceOps()
    workspaceId = 'ws_b'
    creating = false
    createCrossWs.resolve(makeSession('sess_from_a', 'ws_a'))
    const ok1 = await p1

    assert.equal(ok1, false)
    assert.deepEqual(upserted, [])
    assert.deepEqual(opened, [])
    assert.deepEqual(focused, [])
    assert.deepEqual(errors, [])

    // Same workspace: user opens another session while create is in flight.
    const upserted2: SessionSummary[] = []
    const opened2: string[] = []
    const focused2: string[] = []
    const errors2: string[] = []
    const createSameWs = deferred<SessionSummary>()
    const p2 = runCreateSession({
      scope,
      workspaceId: 'ws_b',
      getWorkspaceId: () => workspaceId,
      create: () => createSameWs.promise,
      setCreating: (val) => {
        creating = val
      },
      onUpsert: (s) => {
        upserted2.push(s)
      },
      onOpen: async (id) => {
        opened2.push(id)
        return true
      },
      onFocus: () => {
        focused2.push('focused')
      },
      onError: () => {
        errors2.push('err')
      },
    })
    scope.bumpSessionOpen()
    createSameWs.resolve(makeSession('sess_created_b', 'ws_b'))
    const ok2 = await p2

    assert.equal(ok2, false)
    assert.deepEqual(
      upserted2.map((s) => s.id),
      ['sess_created_b'],
    )
    assert.deepEqual(opened2, [])
    assert.deepEqual(focused2, [])
    assert.deepEqual(errors2, [])
    assert.equal(creating, false)
  })
})
