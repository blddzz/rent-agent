export type ConfigEvalTab = 'model' | 'evaluation'

export type ModelProviderKind = 'responses' | 'openai' | 'anthropic'

export interface SafeModelConfigSummary {
  modelConfigured: boolean
  modelConfigHint: string | null
  modelProvider: ModelProviderKind | null
  modelProviderLabel: string
  modelName: string | null
  modelUrl: string | null
  supportsVision: boolean | null
  contextTokens: number
  outputTokens: number
  inputBudgetTokens: number
  minContextTokens: number | null
  maxContextTokens: number | null
  minOutputTokens: number | null
  maxOutputTokens: number | null
  minInputBudgetTokens: number | null
  chromaDir: string | null
  redactedFieldCount: number
}

export type EvalModeKind = 'demo' | 'model' | 'offline'

export interface EvalMetricSummary {
  key: string
  label: string
  passed: number
  total: number
  evaluated: boolean | null
}

export interface SafeEvalSection {
  key: string
  title: string
  metrics: EvalMetricSummary[]
}

export interface SafeEvaluationReport {
  mode: EvalModeKind | null
  modeLabel: string
  model: string | null
  caseVersion: string | null
  corpus: string | null
  asOf: string | null
  splitLabel: string | null
  onlineEmbeddings: boolean | null
  sections: SafeEvalSection[]
  hasSummaryMetrics: boolean
}

export interface SafeEvaluationResult {
  reports: SafeEvaluationReport[]
  skippedInvalidCount: number
  invalidPayload: boolean
}

export interface SafeModelSettingsStatus {
  chatEnabled: boolean | null
  vectorEnabled: boolean
  rerankEnabled: boolean
  restartRequired: boolean
}

export type ModelSettingsKind = 'chat' | 'vector'

export interface ChatSettingsDraft {
  provider: ModelProviderKind
  url: string
  model: string
  apiKey: string
}

export interface VectorSettingsDraft {
  url: string
  model: string
  apiKey: string
  consent: boolean
  rerankUrl: string
  rerankModel: string
}

export type ChatSettingsPayload =
  | { enabled: false }
  | {
      enabled: true
      provider: ModelProviderKind
      url: string
      model: string
      api_key: string
    }

export type VectorSettingsPayload =
  | { enabled: false }
  | {
      enabled: true
      url: string
      model: string
      api_key: string
      consent: true
      rerank_url?: string
      rerank_model?: string
    }

export type SettingsValidationResult<T> =
  { ok: true; payload: T } | { ok: false; error: string }
