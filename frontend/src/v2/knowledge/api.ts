import {
  ALLOWED_DOC_EXTENSIONS,
  DOC_TYPES,
  MAX_DOC_FILE_BYTES,
  docTypeLabels,
  formatFileSize,
  validateDocumentFile,
  type CreateTextDocumentInput,
  type DocType,
  type UploadDocumentOptions,
  type WorkspaceDocument,
  type WorkspaceDocumentDetail,
} from '../../documents'
import { requestJson } from '../../http'
import type {
  KnowledgePasteDraft,
  KnowledgeQueryDraft,
  KnowledgeQueryRequest,
  KnowledgeQueryResult,
  KnowledgeRetrievalResult,
  V2KnowledgeStatus,
} from './types'

export {
  ALLOWED_DOC_EXTENSIONS,
  DOC_TYPES,
  MAX_DOC_FILE_BYTES,
  docTypeLabels,
  formatFileSize,
  validateDocumentFile,
}

export const MAX_QUESTION_LENGTH = 2000
export const MAX_REGION_LENGTH = 60
export const MAX_DOC_TITLE_LENGTH = 120
export const MAX_DOC_TEXT_LENGTH = 200_000
export const MAX_WORKSPACE_DOCUMENTS = 30

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/

function documentsRoute(workspaceId: string): string {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/documents`
}

function knowledgeRoute(workspaceId: string): string {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/knowledge`
}

function isValidIsoDate(value: string): boolean {
  if (!ISO_DATE_RE.test(value)) return false
  const [year, month, day] = value.split('-').map(Number)
  const parsed = new Date(Date.UTC(year, month - 1, day))
  return (
    parsed.getUTCFullYear() === year &&
    parsed.getUTCMonth() === month - 1 &&
    parsed.getUTCDate() === day
  )
}

export type ValidationResult<T> =
  { ok: true; payload: T } | { ok: false; error: string }

export function buildKnowledgeQueryPayload(
  draft: KnowledgeQueryDraft,
): ValidationResult<KnowledgeQueryRequest> {
  const question = draft.question.trim()
  if (!question) {
    return { ok: false, error: '请输入需要检索或核对的租房问题。' }
  }
  if (question.length > MAX_QUESTION_LENGTH) {
    return {
      ok: false,
      error: `问题不能超过 ${MAX_QUESTION_LENGTH} 个字符，请精简后再试。`,
    }
  }
  const region = draft.region.trim()
  if (region.length > MAX_REGION_LENGTH) {
    return {
      ok: false,
      error: `地区名称不能超过 ${MAX_REGION_LENGTH} 个字符。`,
    }
  }
  const asOf = draft.as_of.trim()
  if (asOf && !isValidIsoDate(asOf)) {
    return {
      ok: false,
      error: '日期格式应为 YYYY-MM-DD（例如 2026-12-16）。',
    }
  }
  const payload: KnowledgeQueryRequest = {
    question,
    hybrid: draft.hybrid,
    use_rerank: draft.use_rerank,
  }
  if (region) payload.region = region
  if (asOf) payload.as_of = asOf
  return { ok: true, payload }
}

export function validatePasteDocumentInput(
  draft: KnowledgePasteDraft,
): ValidationResult<CreateTextDocumentInput> {
  const title = draft.title.trim()
  if (!title) {
    return { ok: false, error: '请填写文档标题。' }
  }
  if (title.length > MAX_DOC_TITLE_LENGTH) {
    return {
      ok: false,
      error: `文档标题不能超过 ${MAX_DOC_TITLE_LENGTH} 个字符。`,
    }
  }
  const content = draft.content.trim()
  if (!content) {
    return { ok: false, error: '请粘贴需要导入的合同条款或看房笔记内容。' }
  }
  if (content.length > MAX_DOC_TEXT_LENGTH) {
    return {
      ok: false,
      error: `文档正文不能超过 ${MAX_DOC_TEXT_LENGTH} 个字符。`,
    }
  }
  const docType: DocType = DOC_TYPES.includes(draft.doc_type)
    ? draft.doc_type
    : 'contract'
  return { ok: true, payload: { title, content, doc_type: docType } }
}

export function fetchKnowledgeStatus(
  signal?: AbortSignal,
): Promise<V2KnowledgeStatus> {
  return requestJson<V2KnowledgeStatus>(
    '/api/v2/knowledge/status',
    { cache: 'no-store', signal },
    { fallbackMessage: '无法读取租房法规库与模型状态。' },
  )
}

export function listKnowledgeDocuments(
  workspaceId: string,
  signal?: AbortSignal,
): Promise<WorkspaceDocument[]> {
  return requestJson<WorkspaceDocument[]>(
    documentsRoute(workspaceId),
    { cache: 'no-store', signal },
    { fallbackMessage: '无法加载工作区文档列表。' },
  )
}

export function uploadKnowledgeDocument(
  workspaceId: string,
  file: File,
  options: UploadDocumentOptions,
  signal?: AbortSignal,
): Promise<WorkspaceDocument> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('doc_type', options.doc_type)
  const trimmedTitle = options.title?.trim()
  if (trimmedTitle) {
    formData.append('title', trimmedTitle)
  }
  return requestJson<WorkspaceDocument>(
    documentsRoute(workspaceId),
    { method: 'POST', body: formData, signal },
    { fallbackMessage: '文档上传解析失败，请检查文件后重试。' },
  )
}

export function pasteKnowledgeDocument(
  workspaceId: string,
  input: CreateTextDocumentInput,
  signal?: AbortSignal,
): Promise<WorkspaceDocument> {
  return requestJson<WorkspaceDocument>(
    `${documentsRoute(workspaceId)}/text`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: input.title.trim(),
        content: input.content.trim(),
        doc_type: input.doc_type,
      }),
      signal,
    },
    { fallbackMessage: '文本导入失败，请检查内容后重试。' },
  )
}

export function fetchKnowledgeDocumentDetail(
  workspaceId: string,
  documentId: string,
  signal?: AbortSignal,
): Promise<WorkspaceDocumentDetail> {
  return requestJson<WorkspaceDocumentDetail>(
    `${documentsRoute(workspaceId)}/${encodeURIComponent(documentId)}`,
    { cache: 'no-store', signal },
    { fallbackMessage: '无法读取文档切片内容。' },
  )
}

export function deleteKnowledgeDocument(
  workspaceId: string,
  documentId: string,
  signal?: AbortSignal,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${documentsRoute(workspaceId)}/${encodeURIComponent(documentId)}`,
    { method: 'DELETE', signal },
    { fallbackMessage: '删除工作区文档失败。' },
  )
}

export function searchKnowledge(
  workspaceId: string,
  input: KnowledgeQueryRequest,
  signal?: AbortSignal,
): Promise<KnowledgeRetrievalResult> {
  return requestJson<KnowledgeRetrievalResult>(
    `${knowledgeRoute(workspaceId)}/search`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
      signal,
    },
    { fallbackMessage: '本地法规与工作区文档检索失败。' },
  )
}

export function answerKnowledge(
  workspaceId: string,
  input: KnowledgeQueryRequest,
  signal?: AbortSignal,
): Promise<KnowledgeQueryResult> {
  return requestJson<KnowledgeQueryResult>(
    `${knowledgeRoute(workspaceId)}/answer`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(input),
      signal,
    },
    { fallbackMessage: '综合回答生成失败，可继续查阅本地检索结果。' },
  )
}
