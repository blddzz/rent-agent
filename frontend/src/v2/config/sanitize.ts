import type {
  ChatSettingsDraft,
  ChatSettingsPayload,
  EvalMetricSummary,
  EvalModeKind,
  ModelProviderKind,
  SafeEvalSection,
  SafeEvaluationReport,
  SafeEvaluationResult,
  SafeModelConfigSummary,
  SafeModelSettingsStatus,
  SettingsValidationResult,
  VectorSettingsDraft,
  VectorSettingsPayload,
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

const MAX_SETTINGS_URL_LENGTH = 512
const MAX_SETTINGS_MODEL_LENGTH = 128
const MAX_SETTINGS_API_KEY_LENGTH = 512
const SETTINGS_MODEL_RE = /^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$/
const IPV4_LOOPBACK_RE = /^127(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}$/
const IPV4_UNSPECIFIED = '0.0.0.0'
const IPV6_UNSPECIFIED = '[::]'

function hasAsciiControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i)
    if (code < 0x20 || code === 0x7f) return true
  }
  return false
}

function isPureAscii(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    if (value.charCodeAt(i) > 0x7f) return false
  }
  return true
}

function isLoopbackHost(hostname: string): boolean {
  const lowered = hostname.toLowerCase()
  return (
    lowered === 'localhost' ||
    lowered === '[::1]' ||
    IPV4_LOOPBACK_RE.test(lowered)
  )
}

function normalizeSettingsUrl(
  raw: string,
  label: string,
): { ok: true; url: string; origin: string } | { ok: false; error: string } {
  const trimmed = raw.trim()
  if (!trimmed || trimmed.length > MAX_SETTINGS_URL_LENGTH) {
    return { ok: false, error: `请填写有效的${label}。` }
  }
  if (
    hasAsciiControlChars(trimmed) ||
    !isPureAscii(trimmed) ||
    /[\s\\?#]/.test(trimmed)
  ) {
    return { ok: false, error: `${label}包含不允许的字符。` }
  }
  let parsed: URL
  try {
    parsed = new URL(trimmed)
  } catch {
    return { ok: false, error: `${label}格式不合法。` }
  }
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    return { ok: false, error: `${label}仅支持 HTTPS 或本机 HTTP 地址。` }
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    return {
      ok: false,
      error: `${label}不允许包含账号密码、查询参数或片段。`,
    }
  }
  const host = parsed.hostname.toLowerCase()
  if (host === IPV4_UNSPECIFIED || host === IPV6_UNSPECIFIED) {
    return { ok: false, error: `${label}不允许使用未指定地址。` }
  }
  if (parsed.protocol === 'http:' && !isLoopbackHost(host)) {
    return {
      ok: false,
      error: `外部${label}必须使用 HTTPS，HTTP 仅限本机回环地址。`,
    }
  }
  const pathname = parsed.pathname
  if (
    pathname.includes('//') ||
    pathname.split('/').some((seg) => seg === '..')
  ) {
    return { ok: false, error: `${label}路径不合法。` }
  }
  const cleanPath = pathname.replace(/\/+$/, '')
  return {
    ok: true,
    url: `${parsed.origin}${cleanPath}`,
    origin: parsed.origin,
  }
}

function validateSettingsModelName(
  raw: string,
  label: string,
): { ok: true; value: string } | { ok: false; error: string } {
  if (hasAsciiControlChars(raw) || raw.length > MAX_SETTINGS_MODEL_LENGTH) {
    return { ok: false, error: `${label}包含非法字符或超出长度限制。` }
  }
  const cleaned = raw.trim()
  if (!cleaned || cleaned.includes('..') || !SETTINGS_MODEL_RE.test(cleaned)) {
    return { ok: false, error: `请填写有效的${label}。` }
  }
  return { ok: true, value: cleaned }
}

function validateSettingsApiKey(
  raw: string,
): { ok: true; value: string } | { ok: false; error: string } {
  if (
    raw.length > MAX_SETTINGS_API_KEY_LENGTH ||
    hasAsciiControlChars(raw) ||
    !isPureAscii(raw)
  ) {
    return { ok: false, error: '密钥包含不支持的字符或超出长度限制。' }
  }
  const cleaned = raw.trim()
  if (!cleaned) {
    return { ok: false, error: '启用时必须重新输入 API 密钥。' }
  }
  return { ok: true, value: cleaned }
}

export function sanitizeModelSettingsStatus(
  raw: unknown,
): SafeModelSettingsStatus | null {
  if (!isPlainRecord(raw)) return null
  if (raw.chat_enabled !== null && typeof raw.chat_enabled !== 'boolean') {
    return null
  }
  if (
    typeof raw.vector_enabled !== 'boolean' ||
    typeof raw.rerank_enabled !== 'boolean' ||
    typeof raw.restart_required !== 'boolean'
  ) {
    return null
  }
  return {
    chatEnabled: raw.chat_enabled,
    vectorEnabled: raw.vector_enabled,
    rerankEnabled: raw.rerank_enabled,
    restartRequired: raw.restart_required,
  }
}

export function buildChatSettingsEnablePayload(
  draft: ChatSettingsDraft,
): SettingsValidationResult<ChatSettingsPayload> {
  if (
    draft.provider !== 'responses' &&
    draft.provider !== 'openai' &&
    draft.provider !== 'anthropic'
  ) {
    return {
      ok: false,
      error: '请选择有效的对话模型协议。',
    }
  }
  const url = normalizeSettingsUrl(draft.url, '对话兼容基址')
  if (!url.ok) return url
  const model = validateSettingsModelName(draft.model, '对话模型名称')
  if (!model.ok) return model
  const apiKey = validateSettingsApiKey(draft.apiKey)
  if (!apiKey.ok) return apiKey
  return {
    ok: true,
    payload: {
      enabled: true,
      provider: draft.provider,
      url: url.url,
      model: model.value,
      api_key: apiKey.value,
    },
  }
}

export function buildVectorSettingsEnablePayload(
  draft: VectorSettingsDraft,
): SettingsValidationResult<VectorSettingsPayload> {
  if (draft.consent !== true) {
    return {
      ok: false,
      error: '启用在线向量前必须勾选同意说明。',
    }
  }
  const url = normalizeSettingsUrl(draft.url, '向量接口地址')
  if (!url.ok) return url
  const model = validateSettingsModelName(draft.model, '向量模型名称')
  if (!model.ok) return model
  const apiKey = validateSettingsApiKey(draft.apiKey)
  if (!apiKey.ok) return apiKey

  const rawRerankUrl = draft.rerankUrl.trim()
  const rawRerankModel = draft.rerankModel.trim()
  if (!rawRerankUrl && !rawRerankModel) {
    return {
      ok: true,
      payload: {
        enabled: true,
        url: url.url,
        model: model.value,
        api_key: apiKey.value,
        consent: true,
      },
    }
  }
  if (!rawRerankUrl || !rawRerankModel) {
    return {
      ok: false,
      error: '精排地址与精排模型需同时填写，或同时留空。',
    }
  }
  const rerankUrl = normalizeSettingsUrl(rawRerankUrl, '精排接口地址')
  if (!rerankUrl.ok) return rerankUrl
  if (rerankUrl.origin !== url.origin) {
    return {
      ok: false,
      error: '精排地址必须与向量地址同源（协议、域名与端口一致）。',
    }
  }
  const rerankModel = validateSettingsModelName(rawRerankModel, '精排模型名称')
  if (!rerankModel.ok) return rerankModel
  return {
    ok: true,
    payload: {
      enabled: true,
      url: url.url,
      model: model.value,
      api_key: apiKey.value,
      consent: true,
      rerank_url: rerankUrl.url,
      rerank_model: rerankModel.value,
    },
  }
}
