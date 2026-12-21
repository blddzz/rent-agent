import type {
  EvalMetricSummary,
  EvalModeKind,
  ModelProviderKind,
  SafeEvalSection,
  SafeEvaluationReport,
  SafeEvaluationResult,
  SafeModelConfigSummary,
} from './types'

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/
const SAFE_BASENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const SECRET_RE =
  /(?:sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{12,}|\bBearer\s+\S+|(?:api[_-]?key|model[_-]?key|access[_-]?token|refresh[_-]?token|secret|password)\s*[:=]\s*\S+)/i
const JSON_FENCE_RE = /```(?:json)?[\s\S]*```/i

const PROVIDER_LABELS: Record<ModelProviderKind, string> = {
  responses: 'OpenAI Responses',
  openai: 'OpenAI Chat Completions',
  anthropic: 'Anthropic Messages',
}

const MODE_LABELS: Record<EvalModeKind, string> = {
  demo: '演示模式',
  model: '真实模型',
  offline: '离线模式',
}

const SPLIT_LABELS: Record<string, string> = {
  all: '全部',
  dev: '开发集',
  holdout: '留出集',
}

const TOOL_METRIC_LABELS: ReadonlyArray<readonly [string, string]> = [
  ['extraction', '字段提取'],
  ['screening', '硬条件筛选'],
  ['schedule', '看房日程'],
  ['tool', '工具执行'],
  ['tool_choice', '工具选择'],
  ['model_tool_choice', '模型工具选择'],
  ['parameters', '参数准确'],
  ['end_to_end', '端到端'],
]

const RAG_METRIC_LABELS: ReadonlyArray<readonly [string, string]> = [
  ['hit_at_5', 'Top-5 命中'],
  ['all_evidence_at_5', '证据全覆盖@5'],
  ['answers', '回答通过'],
  ['dev_answers', '开发集回答'],
  ['holdout_answers', '留出集回答'],
  ['deposit_answers', '押金断言'],
  ['grading_review', '待人工复核'],
  ['regional_rule_misuse', '跨区规则误用'],
  ['abstention', '依据不足拒答'],
  ['no_model_boundary', '无模型边界校验'],
]

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function asPositiveInt(value: unknown): number | null {
  return typeof value === 'number' &&
    Number.isInteger(value) &&
    Number.isFinite(value) &&
    value > 0
    ? value
    : null
}

function asNonNegativeInt(value: unknown): number | null {
  return typeof value === 'number' &&
    Number.isInteger(value) &&
    Number.isFinite(value) &&
    value >= 0
    ? value
    : null
}

function looksLikeJsonBlob(text: string): boolean {
  if (JSON_FENCE_RE.test(text)) return true
  if (
    (text.startsWith('{') && text.endsWith('}')) ||
    (text.startsWith('[') && text.endsWith(']'))
  ) {
    return true
  }
  return false
}

function sanitizeSafeText(value: unknown, maxLen = 280): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed || trimmed.length > maxLen) return null
  if (
    SECRET_RE.test(trimmed) ||
    /[\\/{}[\]]/.test(trimmed) ||
    looksLikeJsonBlob(trimmed)
  ) {
    return null
  }
  return trimmed
}

function sanitizeSafeIdentifier(value: unknown, maxLen = 80): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed || trimmed.length > maxLen) return null
  if (
    /[\r\n\t/\\:]/.test(trimmed) ||
    trimmed.includes('..') ||
    SECRET_RE.test(trimmed) ||
    looksLikeJsonBlob(trimmed)
  ) {
    return null
  }
  return trimmed
}

function sanitizeSafeDirName(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed) return null
  if (trimmed.includes('..') || !SAFE_BASENAME_RE.test(trimmed)) return null
  if (SECRET_RE.test(trimmed)) return null
  return trimmed
}

function sanitizeSafeModelUrl(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const trimmed = value.trim()
  if (!trimmed) return null
  if (
    SECRET_RE.test(trimmed) ||
    trimmed.includes('\\') ||
    trimmed.includes('..') ||
    looksLikeJsonBlob(trimmed)
  ) {
    return null
  }
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null
    }
    if (parsed.username || parsed.password || parsed.search || parsed.hash) {
      return null
    }

    return parsed.origin
  } catch {
    return null
  }
}

function hasNonEmptyString(value: unknown): boolean {
  return typeof value === 'string' && value.trim().length > 0
}

export function sanitizeModelConfig(
  raw: unknown,
): SafeModelConfigSummary | null {
  if (!isPlainRecord(raw)) return null
  if (typeof raw.model_configured !== 'boolean') return null

  const contextTokens = asPositiveInt(raw.context_tokens)
  const outputTokens = asPositiveInt(raw.output_tokens)
  const inputBudgetTokens = asPositiveInt(raw.input_budget_tokens)
  if (
    contextTokens === null ||
    outputTokens === null ||
    inputBudgetTokens === null
  ) {
    return null
  }

  let redactedFieldCount = 0

  const rawProvider = raw.model_provider
  const modelProvider: ModelProviderKind | null =
    rawProvider === 'responses' ||
    rawProvider === 'openai' ||
    rawProvider === 'anthropic'
      ? rawProvider
      : null

  const modelName = sanitizeSafeIdentifier(raw.model_name)
  if (hasNonEmptyString(raw.model_name) && modelName === null) {
    redactedFieldCount += 1
  }

  const modelUrl = sanitizeSafeModelUrl(raw.model_url)
  if (hasNonEmptyString(raw.model_url) && modelUrl === null) {
    redactedFieldCount += 1
  }

  const chromaDir = sanitizeSafeDirName(raw.chroma_dir)
  if (hasNonEmptyString(raw.chroma_dir) && chromaDir === null) {
    redactedFieldCount += 1
  }

  let modelConfigHint: string | null = null
  if (!raw.model_configured) {
    modelConfigHint = sanitizeSafeText(raw.model_config_hint)
    if (hasNonEmptyString(raw.model_config_hint) && modelConfigHint === null) {
      redactedFieldCount += 1
    }
  }

  return {
    modelConfigured: raw.model_configured,
    modelConfigHint,
    modelProvider,
    modelProviderLabel: modelProvider
      ? PROVIDER_LABELS[modelProvider]
      : '未指定',
    modelName,
    modelUrl,
    supportsVision:
      typeof raw.supports_vision === 'boolean' ? raw.supports_vision : null,
    contextTokens,
    outputTokens,
    inputBudgetTokens,
    minContextTokens: asPositiveInt(raw.min_context_tokens),
    maxContextTokens: asPositiveInt(raw.max_context_tokens),
    minOutputTokens: asPositiveInt(raw.min_output_tokens),
    maxOutputTokens: asPositiveInt(raw.max_output_tokens),
    minInputBudgetTokens: asPositiveInt(raw.min_input_budget_tokens),
    chromaDir,
    redactedFieldCount,
  }
}

function extractMetrics(
  summary: unknown,
  allowlist: ReadonlyArray<readonly [string, string]>,
): EvalMetricSummary[] {
  if (!isPlainRecord(summary)) return []
  const metrics: EvalMetricSummary[] = []
  for (const [key, label] of allowlist) {
    const entry = summary[key]
    if (!isPlainRecord(entry)) continue
    const passed = asNonNegativeInt(entry.passed)
    const total = asNonNegativeInt(entry.total)
    if (passed === null || total === null || passed > total) continue
    metrics.push({
      key,
      label,
      passed,
      total,
      evaluated: typeof entry.evaluated === 'boolean' ? entry.evaluated : null,
    })
  }
  return metrics
}

function sanitizeSingleReport(raw: unknown): SafeEvaluationReport | null {
  if (!isPlainRecord(raw)) return null

  const mode: EvalModeKind | null =
    raw.mode === 'demo' || raw.mode === 'model' || raw.mode === 'offline'
      ? raw.mode
      : null
  const model = sanitizeSafeIdentifier(raw.model)
  const caseVersion = sanitizeSafeIdentifier(raw.case_version)
  const corpus = sanitizeSafeDirName(raw.corpus)
  const asOf =
    typeof raw.as_of === 'string' && ISO_DATE_RE.test(raw.as_of.trim())
      ? raw.as_of.trim()
      : null
  const splitLabel =
    typeof raw.split === 'string' && Object.hasOwn(SPLIT_LABELS, raw.split)
      ? SPLIT_LABELS[raw.split]
      : null
  const onlineEmbeddings =
    typeof raw.online_embeddings === 'boolean' ? raw.online_embeddings : null

  const sections: SafeEvalSection[] = []

  if (isPlainRecord(raw.tools)) {
    const metrics = extractMetrics(raw.tools.summary, TOOL_METRIC_LABELS)
    if (metrics.length > 0) {
      sections.push({ key: 'tools', title: '工具评测汇总', metrics })
    }
  }

  if (isPlainRecord(raw.rag)) {
    if (isPlainRecord(raw.rag.vector)) {
      const metrics = extractMetrics(raw.rag.vector.summary, RAG_METRIC_LABELS)
      if (metrics.length > 0) {
        sections.push({ key: 'rag-vector', title: '纯向量检索', metrics })
      }
    }
    if (isPlainRecord(raw.rag.filtered)) {
      const metrics = extractMetrics(
        raw.rag.filtered.summary,
        RAG_METRIC_LABELS,
      )
      if (metrics.length > 0) {
        sections.push({ key: 'rag-filtered', title: '过滤混合检索', metrics })
      }
    }
  }

  const hasMetadata = Boolean(mode || model || caseVersion || asOf)
  if (!hasMetadata && sections.length === 0) {
    return null
  }

  return {
    mode,
    modeLabel: mode ? MODE_LABELS[mode] : '未知模式',
    model,
    caseVersion,
    corpus,
    asOf,
    splitLabel,
    onlineEmbeddings,
    sections,
    hasSummaryMetrics: sections.length > 0,
  }
}

export function sanitizeEvaluationResponse(raw: unknown): SafeEvaluationResult {
  if (!isPlainRecord(raw) || !Array.isArray(raw.reports)) {
    return {
      reports: [],
      skippedInvalidCount: 0,
      invalidPayload: true,
    }
  }
  const reports: SafeEvaluationReport[] = []
  let skippedInvalidCount = 0
  for (const item of raw.reports) {
    const parsed = sanitizeSingleReport(item)
    if (parsed) {
      reports.push(parsed)
    } else {
      skippedInvalidCount += 1
    }
  }
  return {
    reports,
    skippedInvalidCount,
    invalidPayload: false,
  }
}
