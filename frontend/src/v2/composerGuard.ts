import type { PendingImage } from '../imageUpload'
import type { Workspace } from '../workspaces'
import type { SessionSummary } from './types'

export interface SentDraftSnapshot {
  text: string
  imageIds: readonly string[]
}

export interface ReconciledDraft {
  draft: string
  images: PendingImage[]
  removedCount: number
}

export function reconcileDraftAfterSend(
  currentDraft: string,
  currentImages: readonly PendingImage[],
  snapshot: SentDraftSnapshot,
  revokeUrl: (url: string) => void,
): ReconciledDraft {
  const sentIds = new Set(snapshot.imageIds)
  const remainingImages: PendingImage[] = []
  let removedCount = 0

  for (const item of currentImages) {
    if (sentIds.has(item.id)) {
      revokeUrl(item.previewUrl)
      removedCount += 1
    } else {
      remainingImages.push(item)
    }
  }

  return {
    draft: currentDraft === snapshot.text ? '' : currentDraft,
    images: remainingImages,
    removedCount,
  }
}

export interface ImagePickBatchOptions {
  files: readonly File[]
  maxAttachments: number
  isSupported: (file: File) => boolean
  prepare: (file: File) => Promise<PendingImage>
  revokeUrl: (url: string) => void
  isCurrent: () => boolean
  getCurrentCount: () => number
  onAppend: (image: PendingImage) => void
  onError: (message: string) => void
}

export async function runImagePickBatch(
  options: ImagePickBatchOptions,
): Promise<void> {
  if (!options.files.length || !options.isCurrent()) return
  const available = options.maxAttachments - options.getCurrentCount()
  if (available <= 0) {
    options.onError(`单条消息最多添加 ${options.maxAttachments} 张图片。`)
    return
  }

  try {
    for (const file of options.files.slice(0, available)) {
      if (!options.isCurrent()) return
      if (!options.isSupported(file)) {
        options.onError('仅支持 JPG、PNG、WebP 图片格式。')
        continue
      }
      const prepared = await options.prepare(file)
      if (!options.isCurrent()) {
        options.revokeUrl(prepared.previewUrl)
        return
      }
      if (options.getCurrentCount() >= options.maxAttachments) {
        options.revokeUrl(prepared.previewUrl)
        options.onError(
          `单条消息最多添加 ${options.maxAttachments} 张图片，已忽略多余文件。`,
        )
        return
      }
      options.onAppend(prepared)
    }
    if (options.isCurrent() && options.files.length > available) {
      options.onError(
        `单条消息最多添加 ${options.maxAttachments} 张图片，已忽略多余文件。`,
      )
    }
  } catch (cause) {
    if (options.isCurrent()) {
      options.onError(
        cause instanceof Error ? cause.message : '图片处理失败，请重试。',
      )
    }
  }
}

export interface V2AsyncScope {
  workspacesEpoch: number
  sessionsEpoch: number
  sessionOpenEpoch: number
  composerEpoch: number
  createOpEpoch: number
  renameOpEpoch: number
  archiveOpEpoch: number
  unmounted: boolean
  bumpWorkspaces(): number
  bumpSessions(): number
  bumpSessionOpen(): number
  bumpComposer(): number
  bumpCreateOp(): number
  bumpRenameOp(): number
  bumpArchiveOp(): number
  invalidateWorkspaceOps(): void
  dispose(): void
}

export function createV2AsyncScope(): V2AsyncScope {
  return {
    workspacesEpoch: 0,
    sessionsEpoch: 0,
    sessionOpenEpoch: 0,
    composerEpoch: 0,
    createOpEpoch: 0,
    renameOpEpoch: 0,
    archiveOpEpoch: 0,
    unmounted: false,
    bumpWorkspaces() {
      this.workspacesEpoch += 1
      return this.workspacesEpoch
    },
    bumpSessions() {
      this.sessionsEpoch += 1
      return this.sessionsEpoch
    },
    bumpSessionOpen() {
      this.sessionOpenEpoch += 1
      return this.sessionOpenEpoch
    },
    bumpComposer() {
      this.composerEpoch += 1
      return this.composerEpoch
    },
    bumpCreateOp() {
      this.createOpEpoch += 1
      return this.createOpEpoch
    },
    bumpRenameOp() {
      this.renameOpEpoch += 1
      return this.renameOpEpoch
    },
    bumpArchiveOp() {
      this.archiveOpEpoch += 1
      return this.archiveOpEpoch
    },
    invalidateWorkspaceOps() {
      this.workspacesEpoch += 1
      this.sessionsEpoch += 1
      this.sessionOpenEpoch += 1
      this.composerEpoch += 1
      this.createOpEpoch += 1
      this.renameOpEpoch += 1
      this.archiveOpEpoch += 1
    },
    dispose() {
      this.unmounted = true
      this.invalidateWorkspaceOps()
    },
  }
}

export interface BeginWorkspaceTransitionOptions {
  scope: V2AsyncScope
  nextWorkspaceId: string | null
  resetComposer: () => void
  clearSessions: () => void
  closeController: () => void
  setWorkspaceId: (workspaceId: string) => void
  saveWorkspaceId: (workspaceId: string | null) => void
}

export function beginWorkspaceTransition(
  options: BeginWorkspaceTransitionOptions,
): void {
  options.scope.invalidateWorkspaceOps()
  options.resetComposer()
  options.clearSessions()
  // Always unbind the previous controller before exposing the next workspace ID.
  options.closeController()
  options.setWorkspaceId(options.nextWorkspaceId ?? '')
  options.saveWorkspaceId(options.nextWorkspaceId)
}

export interface RunWorkspaceLoadOptions {
  scope: V2AsyncScope
  preferredId?: string
  fetchList: () => Promise<Workspace[]>
  readSavedWorkspaceId: () => string | null
  saveWorkspaceId: (workspaceId: string | null) => void
  getWorkspaceId: () => string
  setWorkspaceId: (workspaceId: string) => void
  setWorkspaces: (list: Workspace[]) => void
  setLoading: (loading: boolean) => void
  getBoundWorkspaceId: () => string | null
  hasActiveSession: () => boolean
  unbindController: () => void
  loadSessions: (workspaceId: string) => Promise<void>
  onError: (cause: unknown) => void
}

export async function runWorkspaceLoad(
  options: RunWorkspaceLoadOptions,
): Promise<void> {
  const myEpoch = options.scope.bumpWorkspaces()
  options.setLoading(true)
  try {
    const list = await options.fetchList()
    if (options.scope.unmounted || myEpoch !== options.scope.workspacesEpoch) {
      return
    }
    options.setWorkspaces(list)
    const saved = options.preferredId ?? options.readSavedWorkspaceId()
    const target = list.find((ws) => ws.id === saved) ?? list[0] ?? null
    if (!target) {
      options.unbindController()
      options.setWorkspaceId('')
      options.saveWorkspaceId(null)
      return
    }

    const currentWsId = options.getWorkspaceId()
    const boundWsId = options.getBoundWorkspaceId()
    const needsSwitch =
      target.id !== currentWsId ||
      (boundWsId !== null && boundWsId !== target.id)
    if (needsSwitch) {
      options.unbindController()
    }
    options.setWorkspaceId(target.id)
    options.saveWorkspaceId(target.id)
    if (needsSwitch || boundWsId !== target.id || !options.hasActiveSession()) {
      await options.loadSessions(target.id)
    }
  } catch (cause) {
    if (!options.scope.unmounted && myEpoch === options.scope.workspacesEpoch) {
      options.onError(cause)
    }
  } finally {
    if (!options.scope.unmounted && myEpoch === options.scope.workspacesEpoch) {
      options.setLoading(false)
    }
  }
}

export interface RunCreateSessionOptions {
  scope: V2AsyncScope
  workspaceId: string
  getWorkspaceId: () => string
  create: () => Promise<SessionSummary>
  setCreating: (creating: boolean) => void
  onUpsert: (summary: SessionSummary) => void
  onOpen: (sessionId: string) => Promise<boolean>
  onFocus?: () => void | Promise<void>
  onError: (cause: unknown) => void
}

export async function runCreateSession(
  options: RunCreateSessionOptions,
): Promise<boolean> {
  const targetWsId = options.workspaceId
  if (!targetWsId) return false
  const mySessionsEpoch = options.scope.sessionsEpoch
  const myOpenEpoch = options.scope.sessionOpenEpoch
  const myCreateOp = options.scope.bumpCreateOp()
  options.setCreating(true)
  try {
    const created = await options.create()
    if (
      options.scope.unmounted ||
      options.getWorkspaceId() !== targetWsId ||
      options.scope.sessionsEpoch !== mySessionsEpoch
    ) {
      return false
    }
    options.onUpsert(created)
    if (options.scope.sessionOpenEpoch !== myOpenEpoch) {
      return false
    }
    const opened = await options.onOpen(created.id)
    if (
      opened &&
      !options.scope.unmounted &&
      options.getWorkspaceId() === targetWsId &&
      options.scope.sessionsEpoch === mySessionsEpoch
    ) {
      await options.onFocus?.()
    }
    return opened
  } catch (cause) {
    if (
      !options.scope.unmounted &&
      options.getWorkspaceId() === targetWsId &&
      options.scope.sessionsEpoch === mySessionsEpoch
    ) {
      options.onError(cause)
    }
    return false
  } finally {
    if (
      !options.scope.unmounted &&
      options.scope.createOpEpoch === myCreateOp
    ) {
      options.setCreating(false)
    }
  }
}
