import { sanitizeExternalUrl } from '../toolDisplay'
import type {
  KnowledgeAnswerAssessment,
  KnowledgeEvidenceItem,
  KnowledgeQueryDraft,
  KnowledgeQueryResult,
  KnowledgeRetrievalResult,
  RagFallbackReason,
  WorkspaceDocumentChunk,
} from './types'

export const DEFAULT_NO_MODEL_HINT =
  '未配置对话模型，综合回答不可用。仍可检索租房法规与当前工作区文档。'

const INSUFFICIENT_NOTICE =
  '现有证据不足，无法据此作出推断或得出合同义务结论。请补充适用地区、租赁类型或上传相关合同文档后核对。'

const NO_EVIDENCE_NOTICE =
  '未在租房法规库与当前工作区文档中检索到相关证据片段。请更换关键词、调整地区或日期，或补充上传工作区文档。'

const UNVERIFIED_CITATION_NOTICE =
  '返回的综合回答缺少可与检索片段核对的引用出处，已隐藏回答正文，请直接核对下方原文证据。'

function displayText(value: unknown): string | null {
  const text = nonEmptyString(value)
  if (!text || /^(?:\{[\s\S]*\}|\[[\s\S]*\])$|^```(?:json)?\s/i.test(text))
    return null
  return text
}

export function assessKnowledgeAnswer(
  result: KnowledgeQueryResult,
): KnowledgeAnswerAssessment {
  const evidenceById = new Map(result.evidence.map((item) => [item.id, item]))
  const verifiedCitations: KnowledgeEvidenceItem[] = []
  const unverifiedCitationIds: string[] = []
  const seen = new Set<string>()

  for (const citation of result.citations) {
    const cid = typeof citation.id === 'string' ? citation.id.trim() : ''
    if (!cid || seen.has(cid)) continue
    seen.add(cid)
    const matched = evidenceById.get(cid)
    if (
      matched &&
      matched.text === citation.text &&
      matched.source_kind === citation.source_kind &&
      matched.document_id === citation.document_id
    ) {
      verifiedCitations.push(matched)
    } else {
      unverifiedCitationIds.push(cid)
    }
  }

  if (result.synthesis_status === 'model_not_configured') {
    return {
      mode: 'model_not_configured',
      title: '综合回答不可用（未配置对话模型）',
      notice:
        displayText(result.message) ||
        displayText(result.model_config_hint) ||
        DEFAULT_NO_MODEL_HINT,
      answerText: null,
      verifiedCitations: [],
      unverifiedCitationIds: [],
    }
  }

  if (result.synthesis_status === 'no_evidence') {
    return {
      mode: 'no_evidence',
      title: '未检索到可用证据',
      notice: NO_EVIDENCE_NOTICE,
      answerText: null,
      verifiedCitations: [],
      unverifiedCitationIds: [],
    }
  }

  if (result.synthesis_status !== 'generated') {
    return {
      mode: 'unverified',
      title: '综合回答状态无法核对，已隐藏回答',
      notice: UNVERIFIED_CITATION_NOTICE,
      answerText: null,
      verifiedCitations,
      unverifiedCitationIds,
    }
  }

  if (result.insufficient !== false) {
    return {
      mode: 'insufficient',
      title: '依据不足，未展示推断',
      notice: INSUFFICIENT_NOTICE,
      answerText: null,
      verifiedCitations,
      unverifiedCitationIds,
    }
  }

  const trimmedAnswer = displayText(result.answer)
  if (
    result.synthesis_available !== true ||
    !trimmedAnswer ||
    verifiedCitations.length === 0 ||
    unverifiedCitationIds.length > 0
  ) {
    return {
      mode: 'unverified',
      title: '引用未能核对，已隐藏回答',
      notice: UNVERIFIED_CITATION_NOTICE,
      answerText: null,
      verifiedCitations,
      unverifiedCitationIds,
    }
  }

  return {
    mode: 'verified',
    title: '综合回答（基于已核对证据）',
    notice: null,
    answerText: trimmedAnswer,
    verifiedCitations,
    unverifiedCitationIds: [],
  }
}

export function formatEvidenceDateLabel(item: KnowledgeEvidenceItem): string {
  if (item.source_kind === 'workspace_doc') {
    return `导入 ${item.effective}`
  }
  if (item.until) {
    return `生效 ${item.effective}（至 ${item.until} 前）`
  }
  return `生效 ${item.effective}`
}

function isDegradedFromOnline(
  configuredProvider: string | null | undefined,
  fallbackReason: RagFallbackReason | string | null | undefined,
): boolean {
  return configuredProvider === 'siliconflow' || fallbackReason === 'cooldown'
}

export function formatRagEngineStatusLabel(
  engine:
    | {
        configured_provider?: string | null
        active_backend?: string | null
        rerank_enabled?: boolean
        cooldown_active?: boolean
        fallback_reason?: RagFallbackReason | string | null
      }
    | null
    | undefined,
): { label: string; tone: 'neutral' | 'warning' | 'accent'; note: string } {
  if (!engine) {
    return { label: '检索方式待确认', tone: 'neutral', note: '' }
  }
  const configured = engine.configured_provider ?? null
  const active = engine.active_backend ?? null
  const reason = engine.fallback_reason ?? null

  if (active === 'siliconflow') {
    const rerankOn = engine.rerank_enabled === true
    return {
      label: rerankOn ? '在线向量（含重排序）' : '在线向量',
      tone: 'accent',
      note: `已启用在线向量服务；检索与建立索引可能发送问题及同工作区文档片段${rerankOn ? '，重排序会再发送候选片段' : ''}。`,
    }
  }
  if (active === 'local') {
    if (configured === 'local' || reason === 'configured_local') {
      return {
        label: '本地向量',
        tone: 'neutral',
        note: '当前配置为本地向量检索。',
      }
    }
    if (reason === 'cooldown' || engine.cooldown_active === true) {
      return {
        label: '本地向量（已降级）',
        tone: 'warning',
        note: '在线向量服务冷却中，当前暂用本地向量检索；这不代表此前请求未发往服务商。',
      }
    }
    if (reason === 'missing_api_key') {
      if (configured === 'siliconflow') {
        return {
          label: '本地向量（未配密钥降级）',
          tone: 'warning',
          note: '已配置在线向量但缺少密钥，当前暂用本地向量检索；无法保证先前配置未触发外发。',
        }
      }
      return {
        label: '本地向量（未启用在线向量）',
        tone: 'neutral',
        note: '未配置在线向量密钥，当前使用本地向量检索。',
      }
    }
    if (configured === 'siliconflow') {
      return {
        label: '本地向量（已降级）',
        tone: 'warning',
        note: '当前回退为本地向量检索；这不代表此前请求未发往服务商。',
      }
    }
    return { label: '本地向量', tone: 'neutral', note: '' }
  }
  return { label: '检索方式未知', tone: 'neutral', note: '' }
}

export function formatRetrievalBackendNotice(
  embeddingBackend: string | null | undefined,
  configuredProvider: string | null | undefined,
  fallbackReason: RagFallbackReason | string | null | undefined,
): string {
  const degraded = isDegradedFromOnline(configuredProvider, fallbackReason)
  if (embeddingBackend === 'mixed') {
    return degraded
      ? '本次结果混用了在线向量与本地向量（部分已降级）；回退只能说明本次结果如何得到，不能保证服务商未收到先前请求。'
      : '本次结果混用了在线向量与本地向量（不同资料来源实际检索方式不同）；这不代表没有请求发往在线服务商。'
  }
  if (embeddingBackend === 'local' && degraded) {
    return '本次结果已降级为本地向量检索；回退只能说明本次结果如何得到，不能保证服务商未收到先前请求。'
  }
  return ''
}

export function formatRetrievalMeta(meta: {
  retrieval_mode: string | null
  embedding_backend: string | null
  reranked: boolean
  configured_provider?: string | null
  fallback_reason?: RagFallbackReason | string | null
}): string[] {
  const chips: string[] = []
  if (meta.retrieval_mode === 'hybrid') {
    chips.push('混合检索')
  } else if (meta.retrieval_mode === 'vector') {
    chips.push('向量检索')
  } else if (meta.retrieval_mode === 'keyword') {
    chips.push('关键词检索')
  } else if (meta.retrieval_mode) {
    chips.push(meta.retrieval_mode)
  }

  const degraded = isDegradedFromOnline(
    meta.configured_provider,
    meta.fallback_reason,
  )
  if (meta.embedding_backend === 'local') {
    chips.push(degraded ? '本地向量（已降级）' : '本地向量')
  } else if (meta.embedding_backend === 'siliconflow') {
    chips.push('在线向量')
  } else if (meta.embedding_backend === 'mixed') {
    chips.push(
      degraded ? '混用向量（本地/在线，部分降级）' : '混用向量（本地/在线）',
    )
  } else {
    chips.push('向量方式未知')
  }

  chips.push(meta.reranked ? '已重排序' : '未重排序')
  return chips
}

export function formatFallbackReason(reason: RagFallbackReason | null): string {
  switch (reason) {
    case 'configured_local':
      return '已配置使用本地向量检索'
    case 'missing_api_key':
      return '未配置在线向量密钥，当前使用本地向量检索'
    case 'cooldown':
      return '在线向量服务冷却中，当前暂用本地向量检索；不代表此前请求未发往服务商'
    default:
      return ''
  }
}

export function safeEvidenceUrl(item: KnowledgeEvidenceItem): string | null {
  return sanitizeExternalUrl(item.url)
}

export function isHighlightedDocumentChunk(
  chunk: Pick<WorkspaceDocumentChunk, 'section_label'>,
  targetSection: string | null | undefined,
): boolean {
  const target = targetSection?.trim()
  if (!target) return false
  const label = chunk.section_label.trim()
  if (!label) return false
  return label === target || label.includes(target) || target.includes(label)
}

export function isQueryResultStale(
  draft: KnowledgeQueryDraft,
  lastResult: Pick<
    KnowledgeRetrievalResult | KnowledgeQueryResult,
    'query' | 'region' | 'as_of'
  > | null,
): boolean {
  if (!lastResult) return false
  if (draft.question.trim() !== lastResult.query.trim()) return true
  const draftRegion = draft.region.trim()
  const resultRegion = (lastResult.region ?? '').trim()
  if (draftRegion && draftRegion !== resultRegion) return true
  const draftDate = draft.as_of.trim()
  if (draftDate && draftDate !== lastResult.as_of) return true
  return false
}

export type KnowledgeToolResultView =
  | {
      kind: 'result'
      query: string
      region: string | null
      asOf: string
      retrievalMode: string | null
      embeddingBackend: string | null
      reranked: boolean
      result: KnowledgeQueryResult
      assessment: KnowledgeAnswerAssessment
      evidence: KnowledgeEvidenceItem[]
    }
  | {
      kind: 'generation_error'
      query: string
      region: string | null
      asOf: string
      retrievalMode: string | null
      embeddingBackend: string | null
      reranked: boolean
      errorCode: string | null
      message: string
      evidence: KnowledgeEvidenceItem[]
    }

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function nonEmptyString(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

function parseKnowledgeEvidenceItem(
  raw: unknown,
): KnowledgeEvidenceItem | null {
  if (!isPlainRecord(raw)) return null
  const id = nonEmptyString(raw.id)
  const sourceKind = raw.source_kind
  if (sourceKind !== 'official' && sourceKind !== 'workspace_doc') return null
  const title = nonEmptyString(raw.title)
  const text = nonEmptyString(raw.text)
  const effective = nonEmptyString(raw.effective)
  if (!id || !title || text === null || !effective) return null
  const defaultLabel = sourceKind === 'official' ? '官方规定' : '工作区文档'
  return {
    id,
    source_kind: sourceKind,
    source_label: nonEmptyString(raw.source_label) ?? defaultLabel,
    title,
    article: typeof raw.article === 'string' ? raw.article.trim() : '',
    region:
      nonEmptyString(raw.region) ??
      (sourceKind === 'workspace_doc' ? '工作区私有' : '全国'),
    effective,
    until: nonEmptyString(raw.until),
    scope: nonEmptyString(raw.scope),
    url: typeof raw.url === 'string' ? raw.url : '',
    document_id: nonEmptyString(raw.document_id),
    text,
  }
}

function parseEvidenceList(raw: unknown): KnowledgeEvidenceItem[] {
  if (!Array.isArray(raw)) return []
  const items: KnowledgeEvidenceItem[] = []
  for (const entry of raw) {
    const parsed = parseKnowledgeEvidenceItem(entry)
    if (parsed) items.push(parsed)
  }
  return items
}

export function parseKnowledgeToolDetails(
  details: unknown,
): KnowledgeToolResultView | null {
  if (!isPlainRecord(details)) return null
  const status = details.synthesis_status
  const query = nonEmptyString(details.query)
  const asOf = nonEmptyString(details.as_of)
  if (!query || !asOf) return null

  const region = nonEmptyString(details.region)
  const retrievalMode = nonEmptyString(details.retrieval_mode)
  const embeddingBackend = nonEmptyString(details.embedding_backend)
  const reranked = details.reranked === true
  const evidence = parseEvidenceList(details.evidence)

  if (status === 'generation_error') {
    return {
      kind: 'generation_error',
      query,
      region,
      asOf,
      retrievalMode,
      embeddingBackend,
      reranked,
      errorCode: nonEmptyString(details.error_code),
      message:
        displayText(details.message) ??
        '证据综合生成失败，已保留本次检索到的证据片段供核对。',
      evidence,
    }
  }

  if (
    status !== 'generated' &&
    status !== 'no_evidence' &&
    status !== 'model_not_configured'
  ) {
    return null
  }

  const citations = parseEvidenceList(details.citations)
  const completeCitations =
    Array.isArray(details.citations) &&
    citations.length === details.citations.length
  const result: KnowledgeQueryResult = {
    query,
    region,
    as_of: asOf,
    synthesis_available: details.synthesis_available === true,
    synthesis_status: status,
    answer:
      completeCitations && typeof details.answer === 'string'
        ? details.answer
        : null,
    message: nonEmptyString(details.message),
    insufficient:
      typeof details.insufficient === 'boolean' ? details.insufficient : null,
    citations,
    evidence,
    retrieval_mode: retrievalMode,
    embedding_backend: embeddingBackend,
    reranked,
    model_config_hint: nonEmptyString(details.model_config_hint),
  }

  return {
    kind: 'result',
    query,
    region,
    asOf,
    retrievalMode,
    embeddingBackend,
    reranked,
    result,
    assessment: assessKnowledgeAnswer(result),
    evidence,
  }
}
