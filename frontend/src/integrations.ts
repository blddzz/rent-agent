import { requestJson } from './http'

export interface BuiltinToolInfo {
  name: string
  label: string
  category:
    'search' | 'comparison' | 'viewing' | 'knowledge' | 'workspace' | string
  description: string
  read_only: boolean
}

export interface McpServerInfo {
  id: string
  name: string
  transport: string
  endpoint: string
  mode: 'amap' | 'demo' | string
  configured: boolean
  tools: string[]
  description: string
}

export interface RagEngineInfo {
  configured_provider: 'auto' | 'siliconflow' | 'local' | string
  active_backend: 'siliconflow' | 'local' | string
  embedding_model: string
  dimensions: number
  hybrid_bm25_rrf: boolean
  rerank_enabled: boolean
  rerank_model: string
  cooldown_active: boolean
  fallback_reason: string | null
}

export interface AgentConfig {
  mode: 'demo' | 'model' | string
  model_provider: 'responses' | 'openai' | 'anthropic' | string
  model_name: string
  context_tokens: number
  output_tokens: number
  input_budget_tokens: number
  default_context_tokens: number
  default_output_tokens: number
  source: 'env' | 'override' | string
  updated_at: string | null
  compaction_high_watermark_percent: number
  compaction_low_watermark_percent: number
  compaction_min_recent_turns: number
  compaction_trigger_tokens: number
  compaction_target_tokens: number
  min_context_tokens: number
  max_context_tokens: number
  min_output_tokens: number
  max_output_tokens: number
  min_input_budget_tokens: number
}

export interface AgentConfigUpdate {
  context_tokens: number
  output_tokens: number
}

export interface AgentContextPreset {
  label: string
  tokens: number
}

export interface AgentBudgetBounds {
  minContextTokens: number
  maxContextTokens: number
  minOutputTokens: number
  maxOutputTokens: number
  minInputBudgetTokens: number
}

export interface AgentBudgetValidationResult {
  valid: boolean
  contextTokens: number | null
  outputTokens: number | null
  contextError: string | null
  outputError: string | null
  formError: string | null
  errors: string[]
}

export interface CompactionPolicyOptions {
  highWatermarkPercent?: number
  lowWatermarkPercent?: number
  minRecentTurns?: number
}

export interface CompactionPreview {
  inputBudgetTokens: number
  triggerTokens: number
  targetTokens: number
  highWatermarkPercent: number
  lowWatermarkPercent: number
  minRecentTurns: number
}

export interface SystemIntegrations {
  builtin_tools: BuiltinToolInfo[]
  mcp_servers: McpServerInfo[]
  rag_engine?: RagEngineInfo
  agent_config?: AgentConfig
}

export interface McpProbeResult {
  server_id: string
  status: 'ok' | 'demo_fallback' | 'unconfigured' | 'error'
  mode: 'amap' | 'demo' | string
  latency_ms: number
  discovered_tools: string[]
  message: string
}

export interface RagProbeResult {
  status: 'ok' | 'local_fallback' | 'unconfigured' | 'error'
  provider: 'siliconflow' | 'local' | string
  embedding_model: string
  dimensions: number
  embedding_latency_ms: number
  rerank_enabled: boolean
  rerank_model: string
  rerank_ok: boolean | null
  rerank_latency_ms: number | null
  message: string
}

export const TOOL_CATEGORY_ORDER = [
  'search',
  'comparison',
  'viewing',
  'knowledge',
  'workspace',
] as const

export const toolCategoryLabels: Record<string, string> = {
  search: '房源检索与录入',
  comparison: '费用与通勤比较',
  viewing: '看房日程管理',
  knowledge: '租房知识库',
  workspace: '工作区与记忆',
}

export interface BuiltinToolGroup {
  category: string
  label: string
  items: BuiltinToolInfo[]
}

export function formatToolCategory(category: string): string {
  return toolCategoryLabels[category] ?? category
}

export function groupBuiltinTools(
  tools: readonly BuiltinToolInfo[],
): BuiltinToolGroup[] {
  const buckets = new Map<string, BuiltinToolInfo[]>()
  for (const tool of tools) {
    const key = tool.category || 'other'
    const list = buckets.get(key)
    if (list) list.push(tool)
    else buckets.set(key, [tool])
  }

  const ordered: BuiltinToolGroup[] = []
  for (const key of TOOL_CATEGORY_ORDER) {
    const items = buckets.get(key)
    if (items?.length) {
      ordered.push({
        category: key,
        label: formatToolCategory(key),
        items,
      })
      buckets.delete(key)
    }
  }
  for (const [key, items] of buckets.entries()) {
    if (items.length) {
      ordered.push({
        category: key,
        label: formatToolCategory(key),
        items,
      })
    }
  }
  return ordered
}

export function formatMcpTransport(transport: string): string {
  const normalized = transport.trim().toLowerCase()
  if (
    normalized === 'streamable-http' ||
    normalized === 'streamable_http' ||
    normalized === 'streamable http'
  ) {
    return 'Streamable HTTP'
  }
  if (normalized === 'sse') return 'SSE'
  if (normalized === 'stdio') return 'Stdio'
  return transport || 'Streamable HTTP'
}

export function formatRagBackend(backend: string): string {
  const normalized = backend.trim().toLowerCase()
  if (normalized === 'siliconflow') return '硅基流动语义向量'
  if (normalized === 'local') return '本地字符向量兜底'
  return backend.trim() || '未知向量引擎'
}

export function formatRagFallbackReason(
  reason: string | null | undefined,
): string {
  if (!reason) return ''
  const normalized = reason.trim().toLowerCase()
  if (normalized === 'configured_local') return '已指定本地模式'
  if (normalized === 'missing_api_key') return '未配置 API Key'
  if (normalized === 'cooldown') return '上游异常冷却降级中'
  return reason.trim()
}

export const AGENT_CONTEXT_PRESETS: readonly AgentContextPreset[] = [
  { label: '32K', tokens: 32_000 },
  { label: '64K', tokens: 64_000 },
  { label: '128K', tokens: 128_000 },
  { label: '200K', tokens: 200_000 },
  { label: '1M', tokens: 1_000_000 },
] as const

export const DEFAULT_AGENT_BUDGET_BOUNDS: AgentBudgetBounds = {
  minContextTokens: 6_500,
  maxContextTokens: 1_000_000,
  minOutputTokens: 120,
  maxOutputTokens: 16_384,
  minInputBudgetTokens: 5_300,
}

export const DEFAULT_COMPACTION_POLICY: Required<CompactionPolicyOptions> = {
  highWatermarkPercent: 85,
  lowWatermarkPercent: 55,
  minRecentTurns: 4,
}

export function formatAgentMode(mode: string): string {
  const normalized = mode.trim().toLowerCase()
  if (normalized === 'model') return '真实模型'
  if (normalized === 'demo') return '演示回放'
  return mode.trim() || '未知模式'
}

export function formatModelProvider(provider: string): string {
  const normalized = provider.trim().toLowerCase()
  if (normalized === 'responses') return 'OpenAI Responses'
  if (normalized === 'openai') return 'OpenAI Chat'
  if (normalized === 'anthropic') return 'Anthropic'
  return provider.trim() || '未知协议'
}

export function formatExactTokenCount(tokens: number): string {
  if (!Number.isFinite(tokens)) return '—'
  return Math.trunc(tokens).toLocaleString('en-US')
}

export function formatCompactTokenLimit(tokens: number): string {
  if (!Number.isFinite(tokens) || tokens < 0) return '0'
  const whole = Math.trunc(tokens)
  if (whole >= 1_000_000) {
    if (whole % 1_000_000 === 0) return `${whole / 1_000_000}M`
    if (whole % 100_000 === 0) return `${(whole / 1_000_000).toFixed(1)}M`
    return whole.toLocaleString('en-US')
  }
  if (whole >= 1_000) {
    if (whole % 1_000 === 0) return `${whole / 1_000}K`
    if (whole % 100 === 0) return `${(whole / 1_000).toFixed(1)}K`
    return whole.toLocaleString('en-US')
  }
  return String(whole)
}

export function getAgentBudgetBounds(
  config?: AgentConfig | null,
): AgentBudgetBounds {
  if (!config) return { ...DEFAULT_AGENT_BUDGET_BOUNDS }
  return {
    minContextTokens: config.min_context_tokens,
    maxContextTokens: config.max_context_tokens,
    minOutputTokens: config.min_output_tokens,
    maxOutputTokens: config.max_output_tokens,
    minInputBudgetTokens: config.min_input_budget_tokens,
  }
}

export function parseStrictIntegerInput(
  value: number | string | null | undefined,
): number | null {
  if (typeof value === 'number') {
    return Number.isSafeInteger(value) ? value : null
  }
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed || !/^[+-]?\d+$/.test(trimmed)) return null
    const parsed = Number(trimmed)
    return Number.isSafeInteger(parsed) ? parsed : null
  }
  return null
}

export function validateAgentBudgetInput(
  contextTokens: number | string | null | undefined,
  outputTokens: number | string | null | undefined,
  bounds?: Partial<AgentBudgetBounds>,
): AgentBudgetValidationResult {
  const limits: AgentBudgetBounds = {
    ...DEFAULT_AGENT_BUDGET_BOUNDS,
    ...bounds,
  }
  const parsedContext = parseStrictIntegerInput(contextTokens)
  const parsedOutput = parseStrictIntegerInput(outputTokens)

  let contextError: string | null = null
  if (
    parsedContext === null ||
    parsedContext < limits.minContextTokens ||
    parsedContext > limits.maxContextTokens
  ) {
    contextError = `上下文预算须为 ${formatExactTokenCount(limits.minContextTokens)} 至 ${formatExactTokenCount(limits.maxContextTokens)} 之间的整数。`
  }

  let outputError: string | null = null
  if (
    parsedOutput === null ||
    parsedOutput < limits.minOutputTokens ||
    parsedOutput > limits.maxOutputTokens
  ) {
    outputError = `回复输出预留须为 ${formatExactTokenCount(limits.minOutputTokens)} 至 ${formatExactTokenCount(limits.maxOutputTokens)} 之间的整数。`
  }

  let formError: string | null = null
  if (
    !contextError &&
    !outputError &&
    parsedContext !== null &&
    parsedOutput !== null &&
    parsedContext - parsedOutput < limits.minInputBudgetTokens
  ) {
    formError = `可用输入预算（上下文预算减去回复输出预留）至少需要 ${formatExactTokenCount(limits.minInputBudgetTokens)} Token。`
  }

  const errors = [contextError, outputError, formError].filter(
    (item): item is string => item !== null,
  )

  return {
    valid: errors.length === 0,
    contextTokens: parsedContext,
    outputTokens: parsedOutput,
    contextError,
    outputError,
    formError,
    errors,
  }
}

export function computeCompactionPreview(
  contextTokens: number,
  outputTokens: number,
  options?: CompactionPolicyOptions,
): CompactionPreview {
  const highWatermarkPercent =
    options?.highWatermarkPercent ??
    DEFAULT_COMPACTION_POLICY.highWatermarkPercent
  const lowWatermarkPercent =
    options?.lowWatermarkPercent ??
    DEFAULT_COMPACTION_POLICY.lowWatermarkPercent
  const minRecentTurns =
    options?.minRecentTurns ?? DEFAULT_COMPACTION_POLICY.minRecentTurns

  const inputBudgetTokens =
    Number.isFinite(contextTokens) && Number.isFinite(outputTokens)
      ? Math.max(0, Math.trunc(contextTokens) - Math.trunc(outputTokens))
      : 0

  return {
    inputBudgetTokens,
    triggerTokens: Math.floor((inputBudgetTokens * highWatermarkPercent) / 100),
    targetTokens: Math.floor((inputBudgetTokens * lowWatermarkPercent) / 100),
    highWatermarkPercent,
    lowWatermarkPercent,
    minRecentTurns,
  }
}

export function fetchSystemIntegrations(): Promise<SystemIntegrations> {
  return requestJson<SystemIntegrations>('/api/system/integrations', {
    cache: 'no-store',
  })
}

export function fetchAgentConfig(): Promise<AgentConfig> {
  return requestJson<AgentConfig>('/api/system/agent-config', {
    cache: 'no-store',
  })
}

export function updateAgentConfig(
  payload: AgentConfigUpdate,
): Promise<AgentConfig> {
  return requestJson<AgentConfig>('/api/system/agent-config', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function resetAgentConfig(): Promise<AgentConfig> {
  return requestJson<AgentConfig>('/api/system/agent-config', {
    method: 'DELETE',
  })
}

export function probeAmapMcp(): Promise<McpProbeResult> {
  return requestJson<McpProbeResult>('/api/system/mcp/amap/test', {
    method: 'POST',
  })
}

export function probeRagEmbedding(): Promise<RagProbeResult> {
  return requestJson<RagProbeResult>('/api/system/rag/embedding/test', {
    method: 'POST',
  })
}
