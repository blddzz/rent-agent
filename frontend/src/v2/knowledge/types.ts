export type {
  CreateTextDocumentInput,
  DocType,
  UploadDocumentOptions,
  WorkspaceDocument,
  WorkspaceDocumentChunk,
  WorkspaceDocumentDetail,
} from '../../documents'

export type KnowledgeSourceKind = 'official' | 'workspace_doc'

export type SynthesisStatus =
  'generated' | 'no_evidence' | 'model_not_configured'

export type RagProvider = 'auto' | 'siliconflow' | 'local'
export type RagBackend = 'siliconflow' | 'local'
export type RagFallbackReason =
  'configured_local' | 'missing_api_key' | 'cooldown'

export interface RagEngineInfo {
  configured_provider: RagProvider
  active_backend: RagBackend
  embedding_model: string
  dimensions: number
  hybrid_bm25_rrf: boolean
  rerank_enabled: boolean
  rerank_model: string
  cooldown_active: boolean
  fallback_reason: RagFallbackReason | null
}

export interface V2KnowledgeStatus {
  chroma_dir: string
  corpus_name: string
  source_count: number
  passage_count: number
  rag_engine: RagEngineInfo
  model_configured: boolean
  model_config_hint: string | null
}

export interface KnowledgeEvidenceItem {
  id: string
  source_kind: KnowledgeSourceKind
  source_label: string
  title: string
  article: string
  region: string
  effective: string
  until: string | null
  scope: string | null
  url: string
  document_id: string | null
  text: string
}

export interface KnowledgeQueryRequest {
  question: string
  region?: string | null
  as_of?: string | null
  hybrid?: boolean
  use_rerank?: boolean
}

export interface KnowledgeRetrievalResult {
  query: string
  region: string | null
  as_of: string
  evidence: KnowledgeEvidenceItem[]
  retrieval_mode: string | null
  embedding_backend: string | null
  reranked: boolean
  synthesis_available: boolean
  model_config_hint: string | null
}

export interface KnowledgeQueryResult {
  query: string
  region: string | null
  as_of: string
  synthesis_available: boolean
  synthesis_status: SynthesisStatus
  answer: string | null
  message: string | null
  insufficient: boolean | null
  citations: KnowledgeEvidenceItem[]
  evidence: KnowledgeEvidenceItem[]
  retrieval_mode: string | null
  embedding_backend: string | null
  reranked: boolean
  model_config_hint: string | null
}

export type KnowledgeTab = 'search' | 'documents'
export type KnowledgeIngestMode = 'upload' | 'text'
export type KnowledgeQueryMode = 'search' | 'answer'

export interface KnowledgeQueryDraft {
  question: string
  region: string
  as_of: string
  hybrid: boolean
  use_rerank: boolean
}

export interface KnowledgePasteDraft {
  title: string
  content: string
  doc_type: import('../../documents').DocType
}

export interface KnowledgeUploadDraft {
  file: File | null
  title: string
  doc_type: import('../../documents').DocType
}

export type AnswerAssessmentMode =
  | 'model_not_configured'
  | 'no_evidence'
  | 'insufficient'
  | 'unverified'
  | 'verified'

export interface KnowledgeAnswerAssessment {
  mode: AnswerAssessmentMode
  title: string
  notice: string | null
  answerText: string | null
  verifiedCitations: KnowledgeEvidenceItem[]
  unverifiedCitationIds: string[]
}
