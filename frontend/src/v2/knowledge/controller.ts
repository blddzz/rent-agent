import { ApiError, isAbortError } from '../../http'
import {
  answerKnowledge,
  buildKnowledgeQueryPayload,
  deleteKnowledgeDocument,
  fetchKnowledgeDocumentDetail,
  fetchKnowledgeStatus,
  listKnowledgeDocuments,
  pasteKnowledgeDocument,
  searchKnowledge,
  uploadKnowledgeDocument,
  validateDocumentFile,
  validatePasteDocumentInput,
} from './api'
import { DEFAULT_NO_MODEL_HINT, assessKnowledgeAnswer } from './evidence'
import type {
  DocType,
  KnowledgeAnswerAssessment,
  KnowledgeQueryDraft,
  KnowledgeQueryMode,
  KnowledgeQueryResult,
  KnowledgePasteDraft,
  KnowledgeRetrievalResult,
  KnowledgeUploadDraft,
  V2KnowledgeStatus,
  WorkspaceDocument,
  WorkspaceDocumentDetail,
} from './types'

export interface V2KnowledgePanelState {
  workspaceId: string
  status: V2KnowledgeStatus | null
  statusLoading: boolean
  statusError: string
  synthesisAvailable: boolean | null
  modelConfigHint: string
  documents: WorkspaceDocument[]
  docsLoading: boolean
  docsError: string
  previewDocId: string | null
  previewDoc: WorkspaceDocumentDetail | null
  previewLoading: boolean
  previewError: string
  previewHighlightSection: string | null
  deletingDocId: string | null
  deleteBusy: boolean
  uploadDraft: KnowledgeUploadDraft
  uploading: boolean
  pasteDraft: KnowledgePasteDraft
  pasting: boolean
  docFormError: string
  docStatusMessage: string
  queryDraft: KnowledgeQueryDraft
  queryLoading: boolean
  queryModeRunning: KnowledgeQueryMode | null
  queryError: string
  lastMode: KnowledgeQueryMode | null
  resultEngine: V2KnowledgeStatus['rag_engine'] | null
  retrieval: KnowledgeRetrievalResult | null
  answer: KnowledgeQueryResult | null
  answerAssessment: KnowledgeAnswerAssessment | null
}

function createEmptyQueryDraft(): KnowledgeQueryDraft {
  return {
    question: '',
    region: '',
    as_of: '',
    hybrid: true,
    use_rerank: true,
  }
}

function createEmptyPasteDraft(): KnowledgePasteDraft {
  return {
    title: '',
    content: '',
    doc_type: 'contract',
  }
}

function createEmptyUploadDraft(): KnowledgeUploadDraft {
  return {
    file: null,
    title: '',
    doc_type: 'contract',
  }
}

export function createEmptyKnowledgeState(): V2KnowledgePanelState {
  return {
    workspaceId: '',
    status: null,
    statusLoading: false,
    statusError: '',
    synthesisAvailable: null,
    modelConfigHint: '',
    documents: [],
    docsLoading: false,
    docsError: '',
    previewDocId: null,
    previewDoc: null,
    previewLoading: false,
    previewError: '',
    previewHighlightSection: null,
    deletingDocId: null,
    deleteBusy: false,
    uploadDraft: createEmptyUploadDraft(),
    uploading: false,
    pasteDraft: createEmptyPasteDraft(),
    pasting: false,
    docFormError: '',
    docStatusMessage: '',
    queryDraft: createEmptyQueryDraft(),
    queryLoading: false,
    queryModeRunning: null,
    queryError: '',
    lastMode: null,
    resultEngine: null,
    retrieval: null,
    answer: null,
    answerAssessment: null,
  }
}

type AbortSlot =
  'status' | 'docs' | 'preview' | 'query' | 'upload' | 'paste' | 'delete'

export interface V2KnowledgeControllerOptions {
  onChange?: (state: V2KnowledgePanelState) => void
}

export function createV2KnowledgeController(
  options: V2KnowledgeControllerOptions = {},
) {
  let state: V2KnowledgePanelState = createEmptyKnowledgeState()
  let disposed = false
  let workspaceEpoch = 0
  let statusEpoch = 0
  let docsEpoch = 0
  let previewEpoch = 0
  let queryEpoch = 0
  let uploadEpoch = 0
  let pasteEpoch = 0
  let deleteEpoch = 0

  const controllers = new Map<AbortSlot, AbortController>()

  function notify() {
    if (disposed) return
    options.onChange?.({
      ...state,
      uploadDraft: { ...state.uploadDraft },
      pasteDraft: { ...state.pasteDraft },
      queryDraft: { ...state.queryDraft },
    })
  }

  function update(patch: Partial<V2KnowledgePanelState>) {
    state = { ...state, ...patch }
    notify()
  }

  function abortSlot(slot: AbortSlot) {
    const active = controllers.get(slot)
    if (active) {
      controllers.delete(slot)
      active.abort()
    }
  }

  function abortAll() {
    for (const active of controllers.values()) {
      active.abort()
    }
    controllers.clear()
  }

  function startSlot(slot: AbortSlot): AbortController {
    abortSlot(slot)
    const next = new AbortController()
    controllers.set(slot, next)
    return next
  }

  function releaseSlot(slot: AbortSlot, controller: AbortController) {
    if (controllers.get(slot) === controller) {
      controllers.delete(slot)
    }
  }

  function errorMessage(cause: unknown, fallback: string): string {
    return cause instanceof ApiError ? cause.message : fallback
  }

  function clearWorkspaceData(nextWorkspaceId: string) {
    state = {
      ...createEmptyKnowledgeState(),
      workspaceId: nextWorkspaceId,
      status: nextWorkspaceId ? state.status : null,
      synthesisAvailable: nextWorkspaceId ? state.synthesisAvailable : null,
      modelConfigHint: nextWorkspaceId ? state.modelConfigHint : '',
    }
    notify()
  }

  function isSameWorkspace(wsId: string, wsEpoch: number): boolean {
    return !disposed && wsEpoch === workspaceEpoch && state.workspaceId === wsId
  }

  async function loadStatus(): Promise<boolean> {
    if (disposed) return false
    const myEpoch = ++statusEpoch
    const ac = startSlot('status')
    update({ statusLoading: true, statusError: '' })
    try {
      const status = await fetchKnowledgeStatus(ac.signal)
      if (disposed || myEpoch !== statusEpoch || ac.signal.aborted) return false
      update({
        status,
        statusLoading: false,
        statusError: '',
        synthesisAvailable: status.model_configured,
        modelConfigHint:
          status.model_config_hint ||
          (status.model_configured ? '' : DEFAULT_NO_MODEL_HINT),
      })
      return true
    } catch (cause) {
      if (
        disposed ||
        myEpoch !== statusEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        statusLoading: false,
        statusError: errorMessage(cause, '无法读取租房法规库与模型状态。'),
      })
      return false
    } finally {
      releaseSlot('status', ac)
    }
  }

  async function loadDocuments(): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed || !wsId) return false
    const wsEpoch = workspaceEpoch
    const myEpoch = ++docsEpoch
    const ac = startSlot('docs')
    update({ docsLoading: true, docsError: '' })
    try {
      const docs = await listKnowledgeDocuments(wsId, ac.signal)
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== docsEpoch) return false
      update({ documents: docs, docsLoading: false, docsError: '' })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== docsEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        docsLoading: false,
        docsError: errorMessage(cause, '无法加载工作区文档列表。'),
      })
      return false
    } finally {
      releaseSlot('docs', ac)
    }
  }

  async function bindWorkspace(nextWorkspaceId: string): Promise<void> {
    if (disposed) return
    const trimmed = nextWorkspaceId.trim()
    workspaceEpoch += 1
    statusEpoch += 1
    docsEpoch += 1
    previewEpoch += 1
    queryEpoch += 1
    uploadEpoch += 1
    pasteEpoch += 1
    deleteEpoch += 1
    abortAll()
    clearWorkspaceData(trimmed)
    if (!trimmed) return
    await Promise.all([loadStatus(), loadDocuments()])
  }

  function unbind(): void {
    workspaceEpoch += 1
    statusEpoch += 1
    docsEpoch += 1
    previewEpoch += 1
    queryEpoch += 1
    uploadEpoch += 1
    pasteEpoch += 1
    deleteEpoch += 1
    abortAll()
    state = createEmptyKnowledgeState()
    notify()
  }

  function dispose(): void {
    unbind()
    disposed = true
  }

  function setQueryDraft(patch: Partial<KnowledgeQueryDraft>): void {
    update({
      queryDraft: { ...state.queryDraft, ...patch },
      queryError: '',
    })
  }

  function setPasteDraft(patch: Partial<KnowledgePasteDraft>): void {
    update({
      pasteDraft: { ...state.pasteDraft, ...patch },
      docFormError: '',
    })
  }

  function setUploadTitle(title: string): void {
    update({
      uploadDraft: { ...state.uploadDraft, title },
      docFormError: '',
    })
  }

  function setUploadType(docType: DocType): void {
    update({
      uploadDraft: { ...state.uploadDraft, doc_type: docType },
      docFormError: '',
    })
  }

  function selectUploadFile(file: File | null): boolean {
    if (!file) {
      update({
        uploadDraft: { ...state.uploadDraft, file: null },
        docFormError: '',
      })
      return false
    }
    const validationError = validateDocumentFile(file)
    if (validationError) {
      update({
        uploadDraft: { ...state.uploadDraft, file: null },
        docFormError: validationError,
      })
      return false
    }
    update({
      uploadDraft: { ...state.uploadDraft, file },
      docFormError: '',
      docStatusMessage: '',
    })
    return true
  }

  async function submitUploadDocument(): Promise<boolean> {
    const wsId = state.workspaceId
    const file = state.uploadDraft.file
    if (disposed || !wsId || !file || state.uploading) return false
    const validationError = validateDocumentFile(file)
    if (validationError) {
      update({ docFormError: validationError })
      return false
    }
    const wsEpoch = workspaceEpoch
    const myEpoch = ++uploadEpoch
    const ac = startSlot('upload')
    const title = state.uploadDraft.title.trim() || undefined
    const docType = state.uploadDraft.doc_type
    update({ uploading: true, docFormError: '', docStatusMessage: '' })
    try {
      const created = await uploadKnowledgeDocument(
        wsId,
        file,
        { title, doc_type: docType },
        ac.signal,
      )
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== uploadEpoch) {
        return false
      }
      const nextDocs = [
        created,
        ...state.documents.filter((doc) => doc.id !== created.id),
      ]
      update({
        uploading: false,
        documents: nextDocs,
        uploadDraft: { ...createEmptyUploadDraft(), doc_type: docType },
        docStatusMessage: `已导入《${created.title}》（${created.chunk_count} 个切片）`,
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== uploadEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        uploading: false,
        docFormError: errorMessage(cause, '文档上传解析失败，请稍后重试。'),
      })
      return false
    } finally {
      releaseSlot('upload', ac)
    }
  }

  async function submitPasteDocument(): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed || !wsId || state.pasting) return false
    const validated = validatePasteDocumentInput(state.pasteDraft)
    if (!validated.ok) {
      update({ docFormError: validated.error })
      return false
    }
    const wsEpoch = workspaceEpoch
    const myEpoch = ++pasteEpoch
    const ac = startSlot('paste')
    update({ pasting: true, docFormError: '', docStatusMessage: '' })
    try {
      const created = await pasteKnowledgeDocument(
        wsId,
        validated.payload,
        ac.signal,
      )
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== pasteEpoch) {
        return false
      }
      const nextDocs = [
        created,
        ...state.documents.filter((doc) => doc.id !== created.id),
      ]
      update({
        pasting: false,
        documents: nextDocs,
        pasteDraft: {
          ...createEmptyPasteDraft(),
          doc_type: validated.payload.doc_type,
        },
        docStatusMessage: `已导入《${created.title}》（${created.chunk_count} 个切片）`,
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== pasteEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        pasting: false,
        docFormError: errorMessage(cause, '文本导入失败，请检查内容后重试。'),
      })
      return false
    } finally {
      releaseSlot('paste', ac)
    }
  }

  async function openDocumentPreview(
    documentId: string,
    highlightSection?: string | null,
  ): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed || !wsId || !documentId) return false
    const wsEpoch = workspaceEpoch
    const myEpoch = ++previewEpoch
    const ac = startSlot('preview')
    update({
      previewDocId: documentId,
      previewDoc: null,
      previewLoading: true,
      previewError: '',
      previewHighlightSection: highlightSection?.trim() || null,
    })
    try {
      const detail = await fetchKnowledgeDocumentDetail(
        wsId,
        documentId,
        ac.signal,
      )
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== previewEpoch) {
        return false
      }
      update({
        previewDoc: detail,
        previewLoading: false,
        previewError: '',
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== previewEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        previewDoc: null,
        previewLoading: false,
        previewError: errorMessage(cause, '无法读取文档切片内容，请稍后重试。'),
      })
      return false
    } finally {
      releaseSlot('preview', ac)
    }
  }

  function closeDocumentPreview(): void {
    previewEpoch += 1
    abortSlot('preview')
    update({
      previewDocId: null,
      previewDoc: null,
      previewLoading: false,
      previewError: '',
      previewHighlightSection: null,
    })
  }

  function requestDeleteDocument(documentId: string): void {
    update({ deletingDocId: documentId, docFormError: '' })
  }

  function cancelDeleteDocument(): void {
    update({ deletingDocId: null })
  }

  async function confirmDeleteDocument(documentId: string): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed || !wsId || !documentId || state.deleteBusy) return false
    const wsEpoch = workspaceEpoch
    const myEpoch = ++deleteEpoch
    const ac = startSlot('delete')
    update({ deleteBusy: true, docFormError: '', docStatusMessage: '' })
    try {
      await deleteKnowledgeDocument(wsId, documentId, ac.signal)
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== deleteEpoch) {
        return false
      }
      const nextDocs = state.documents.filter((doc) => doc.id !== documentId)
      const clearPreview = state.previewDocId === documentId
      if (clearPreview) {
        previewEpoch += 1
        abortSlot('preview')
      }
      update({
        deleteBusy: false,
        deletingDocId: null,
        documents: nextDocs,
        previewDocId: clearPreview ? null : state.previewDocId,
        previewDoc: clearPreview ? null : state.previewDoc,
        previewLoading: clearPreview ? false : state.previewLoading,
        previewError: clearPreview ? '' : state.previewError,
        previewHighlightSection: clearPreview
          ? null
          : state.previewHighlightSection,
        docStatusMessage: '已删除该工作区文档。',
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== deleteEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        deleteBusy: false,
        docFormError: errorMessage(cause, '删除文档失败，请稍后重试。'),
      })
      return false
    } finally {
      releaseSlot('delete', ac)
    }
  }

  async function runSearch(): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed) return false
    if (!wsId) {
      update({ queryError: '请先创建或选择工作区后再检索。' })
      return false
    }
    const validated = buildKnowledgeQueryPayload(state.queryDraft)
    if (!validated.ok) {
      update({ queryError: validated.error })
      return false
    }
    const wsEpoch = workspaceEpoch
    const myEpoch = ++queryEpoch
    const ac = startSlot('query')
    update({
      queryLoading: true,
      queryModeRunning: 'search',
      queryError: '',
    })
    try {
      const resultEngine = state.status?.rag_engine ?? null
      const result = await searchKnowledge(wsId, validated.payload, ac.signal)
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== queryEpoch) {
        return false
      }
      update({
        queryLoading: false,
        queryModeRunning: null,
        queryError: '',
        lastMode: 'search',
        resultEngine,
        retrieval: result,
        answer: null,
        answerAssessment: null,
        synthesisAvailable: result.synthesis_available,
        modelConfigHint:
          result.model_config_hint ||
          (result.synthesis_available ? '' : DEFAULT_NO_MODEL_HINT),
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== queryEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        queryLoading: false,
        queryModeRunning: null,
        queryError: errorMessage(cause, '检索失败，请稍后重试。'),
      })
      return false
    } finally {
      releaseSlot('query', ac)
    }
  }

  async function runAnswer(): Promise<boolean> {
    const wsId = state.workspaceId
    if (disposed) return false
    if (!wsId) {
      update({ queryError: '请先创建或选择工作区后再发起综合回答。' })
      return false
    }
    if (state.synthesisAvailable !== true) {
      update({
        queryError:
          state.modelConfigHint ||
          state.status?.model_config_hint ||
          DEFAULT_NO_MODEL_HINT,
      })
      return false
    }
    const validated = buildKnowledgeQueryPayload(state.queryDraft)
    if (!validated.ok) {
      update({ queryError: validated.error })
      return false
    }
    const wsEpoch = workspaceEpoch
    const myEpoch = ++queryEpoch
    const ac = startSlot('query')
    update({
      queryLoading: true,
      queryModeRunning: 'answer',
      queryError: '',
    })
    try {
      const resultEngine = state.status?.rag_engine ?? null
      const result = await answerKnowledge(wsId, validated.payload, ac.signal)
      if (!isSameWorkspace(wsId, wsEpoch) || myEpoch !== queryEpoch) {
        return false
      }
      const assessment = assessKnowledgeAnswer(result)
      update({
        queryLoading: false,
        queryModeRunning: null,
        queryError: '',
        lastMode: 'answer',
        resultEngine,
        retrieval: null,
        answer: result,
        answerAssessment: assessment,
        synthesisAvailable: result.synthesis_available,
        modelConfigHint:
          result.model_config_hint ||
          (result.synthesis_available ? '' : DEFAULT_NO_MODEL_HINT),
      })
      return true
    } catch (cause) {
      if (
        !isSameWorkspace(wsId, wsEpoch) ||
        myEpoch !== queryEpoch ||
        ac.signal.aborted ||
        isAbortError(cause)
      ) {
        return false
      }
      update({
        queryLoading: false,
        queryModeRunning: null,
        queryError: errorMessage(
          cause,
          '综合回答生成失败，可改用“检索证据”核对证据片段。',
        ),
      })
      return false
    } finally {
      releaseSlot('query', ac)
    }
  }

  return {
    get state() {
      return state
    },
    bindWorkspace,
    unbind,
    dispose,
    loadStatus,
    loadDocuments,
    setQueryDraft,
    setPasteDraft,
    setUploadTitle,
    setUploadType,
    selectUploadFile,
    submitUploadDocument,
    submitPasteDocument,
    openDocumentPreview,
    closeDocumentPreview,
    requestDeleteDocument,
    cancelDeleteDocument,
    confirmDeleteDocument,
    runSearch,
    runAnswer,
  }
}
