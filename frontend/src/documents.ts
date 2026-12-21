import { requestJson } from './http'

export type DocType = 'contract' | 'guide' | 'regulation' | 'note'

export interface WorkspaceDocument {
  id: string
  workspace_id: string
  title: string
  filename: string
  doc_type: DocType
  mime_type: string
  char_count: number
  chunk_count: number
  created_at: string
}

export interface WorkspaceDocumentChunk {
  id: string
  chunk_index: number
  section_label: string
  text: string
}

export interface WorkspaceDocumentDetail extends WorkspaceDocument {
  chunks: WorkspaceDocumentChunk[]
}

export interface CreateTextDocumentInput {
  title: string
  content: string
  doc_type: DocType
}

export interface UploadDocumentOptions {
  title?: string
  doc_type: DocType
}

export const DOC_TYPES: readonly DocType[] = [
  'contract',
  'guide',
  'regulation',
  'note',
]

export const docTypeLabels: Record<DocType, string> = {
  contract: '租赁合同',
  guide: '避坑攻略',
  regulation: '地方补充',
  note: '看房笔记',
}

export const ALLOWED_DOC_EXTENSIONS = [
  '.pdf',
  '.md',
  '.markdown',
  '.txt',
] as const

export const MAX_DOC_FILE_BYTES = 5 * 1024 * 1024

function workspaceDocumentsRoute(workspaceId: string) {
  return `/api/workspaces/${encodeURIComponent(workspaceId)}/documents`
}

export function validateDocumentFile(file: File): string | null {
  const lowerName = file.name.toLowerCase()
  const hasAllowedExt = ALLOWED_DOC_EXTENSIONS.some((ext) =>
    lowerName.endsWith(ext),
  )
  if (!hasAllowedExt) {
    return '仅支持上传 .pdf、.md、.markdown 或 .txt 格式的文档。'
  }
  if (file.size <= 0) {
    return '文件内容为空，请检查后重新选择。'
  }
  if (file.size > MAX_DOC_FILE_BYTES) {
    return '单个文档不能超过 5 MB，请精简后再上传。'
  }
  return null
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function buildDocumentAskPrompt(
  doc: Pick<WorkspaceDocument, 'title' | 'doc_type'>,
): string {
  if (doc.doc_type === 'contract') {
    return `请结合当地租房法规，帮我核查《${doc.title}》里的押金、违约退租和隐性费用条款是否有风险。`
  }
  if (doc.doc_type === 'guide') {
    return `请结合当地租房法规和《${doc.title}》的避坑要点，帮我梳理当前租房最需要警惕的风险。`
  }
  if (doc.doc_type === 'regulation') {
    return `请结合《${doc.title}》和内置租房法规，帮我解读与当前找房条件相关的重点规定。`
  }
  return `请结合《${doc.title}》里的看房笔记和当地租房法规，帮我核查费用、条款和潜在风险。`
}

export function fetchWorkspaceDocuments(
  workspaceId: string,
): Promise<WorkspaceDocument[]> {
  return requestJson<WorkspaceDocument[]>(workspaceDocumentsRoute(workspaceId))
}

export async function uploadWorkspaceDocument(
  workspaceId: string,
  file: File,
  options: UploadDocumentOptions,
): Promise<WorkspaceDocument> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('doc_type', options.doc_type)
  const trimmedTitle = options.title?.trim()
  if (trimmedTitle) {
    formData.append('title', trimmedTitle)
  }
  return requestJson<WorkspaceDocument>(workspaceDocumentsRoute(workspaceId), {
    method: 'POST',
    body: formData,
  })
}

export function createTextDocument(
  workspaceId: string,
  input: CreateTextDocumentInput,
): Promise<WorkspaceDocument> {
  return requestJson<WorkspaceDocument>(
    `${workspaceDocumentsRoute(workspaceId)}/text`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: input.title.trim(),
        content: input.content.trim(),
        doc_type: input.doc_type,
      }),
    },
  )
}

export function fetchDocumentDetail(
  workspaceId: string,
  documentId: string,
): Promise<WorkspaceDocumentDetail> {
  return requestJson<WorkspaceDocumentDetail>(
    `${workspaceDocumentsRoute(workspaceId)}/${encodeURIComponent(documentId)}`,
  )
}

export function deleteWorkspaceDocument(
  workspaceId: string,
  documentId: string,
): Promise<{ deleted: boolean; id: string }> {
  return requestJson<{ deleted: boolean; id: string }>(
    `${workspaceDocumentsRoute(workspaceId)}/${encodeURIComponent(documentId)}`,
    { method: 'DELETE' },
  )
}
