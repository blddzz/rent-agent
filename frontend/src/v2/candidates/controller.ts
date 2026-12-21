import { isAbortError } from '../../http'
import type { ListingCorrection, ListingInput } from '../../listings'
import type { CandidatePage } from './types'

interface Dependencies {
  read: (
    ws: string,
    page: number,
    signal: AbortSignal,
  ) => Promise<CandidatePage>
  refresh: (
    ws: string,
    force: boolean,
    signal: AbortSignal,
  ) => Promise<CandidatePage>
  compare: (
    ws: string,
    page: number,
    signal: AbortSignal,
  ) => Promise<CandidatePage>
  confirm: (ws: string, id: string, data: ListingCorrection) => Promise<unknown>
  create?: (ws: string, data: ListingInput) => Promise<unknown>
  remove: (ws: string, id: string) => Promise<unknown>
  onChange: (state: CandidateState) => void
}

export interface CandidateState {
  data: CandidatePage | null
  loading: boolean
  refreshing: boolean
  saving: boolean
  comparing: boolean
  error: string
  page: number
}

export function createCandidateController(deps: Dependencies) {
  const state: CandidateState = {
    data: null,
    loading: false,
    refreshing: false,
    saving: false,
    comparing: false,
    error: '',
    page: 1,
  }
  let workspace = ''
  let generation = 0
  let revision = 0
  let loadId = 0
  let abort = new AbortController()
  const emit = () => deps.onChange({ ...state })
  const valid = (g: number, r: number) => generation === g && revision === r
  const fail = (error: unknown) => {
    if (!isAbortError(error))
      state.error =
        error instanceof Error ? error.message : '操作失败，请重试。'
  }

  async function load() {
    const g = generation,
      r = revision,
      id = ++loadId
    state.loading = true
    state.error = ''
    emit()
    try {
      const data = await (state.comparing
        ? deps.compare(workspace, state.page, abort.signal)
        : deps.read(workspace, state.page, abort.signal))
      if (valid(g, r) && id === loadId) state.data = data
    } catch (error) {
      if (valid(g, r) && id === loadId) fail(error)
    } finally {
      if (valid(g, r) && id === loadId) {
        state.loading = false
        emit()
      }
    }
  }

  async function refresh(force = false) {
    const g = generation,
      r = revision
    state.refreshing = true
    state.error = ''
    emit()
    try {
      await deps.refresh(workspace, force, abort.signal)
      if (valid(g, r)) await load()
    } catch (error) {
      if (valid(g, r)) fail(error)
    } finally {
      if (valid(g, r)) {
        state.refreshing = false
        emit()
      }
    }
  }

  async function open(ws: string) {
    abort.abort()
    abort = new AbortController()
    generation++
    revision = 0
    workspace = ws
    Object.assign(state, {
      data: null,
      loading: false,
      refreshing: false,
      saving: false,
      comparing: false,
      error: '',
      page: 1,
    })
    const g = generation
    await load()
    if (g === generation && state.data) void refresh()
  }

  async function mutate(action: (ws: string) => Promise<unknown>) {
    if (state.saving) return false
    const g = generation,
      ws = workspace
    revision++
    state.saving = true
    state.refreshing = false
    state.loading = false
    state.error = ''
    emit()
    const r = revision
    try {
      await action(ws)
      if (valid(g, r)) await load()
      return valid(g, r)
    } catch (error) {
      if (valid(g, r)) fail(error)
      return false
    } finally {
      if (valid(g, r)) {
        state.saving = false
        emit()
      }
    }
  }

  return {
    state,
    open,
    refresh,
    async setPage(page: number) {
      state.page = Math.max(1, page)
      await load()
    },
    async setComparing(value: boolean) {
      state.comparing = value
      state.page = 1
      await load()
    },
    confirm: (id: string, data: ListingCorrection) =>
      mutate((ws) => deps.confirm(ws, id, data)),
    create: (data: ListingInput) =>
      mutate((ws) => {
        if (!deps.create) throw new Error('无法创建候选。')
        return deps.create(ws, data)
      }),
    remove: (id: string) => mutate((ws) => deps.remove(ws, id)),
    dispose() {
      generation++
      abort.abort()
    },
  }
}
