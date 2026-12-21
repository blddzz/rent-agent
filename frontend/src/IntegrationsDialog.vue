<script setup lang="ts">
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Blocks,
  Check,
  CheckCircle2,
  Info,
  Loader2,
  Plug,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Wrench,
  X,
  XCircle,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  useId,
  watch,
} from 'vue'
import {
  AGENT_CONTEXT_PRESETS,
  computeCompactionPreview,
  fetchAgentConfig,
  fetchSystemIntegrations,
  formatAgentMode,
  formatCompactTokenLimit,
  formatExactTokenCount,
  formatMcpTransport,
  formatModelProvider,
  formatRagBackend,
  formatRagFallbackReason,
  getAgentBudgetBounds,
  groupBuiltinTools,
  probeAmapMcp,
  probeRagEmbedding,
  resetAgentConfig,
  updateAgentConfig,
  validateAgentBudgetInput,
  type AgentConfig,
  type McpProbeResult,
  type McpServerInfo,
  type RagEngineInfo,
  type RagProbeResult,
  type SystemIntegrations,
} from './integrations'
import { ApiError } from './http'
import { useModalDialog } from './useModalDialog'

const props = withDefaults(
  defineProps<{
    focusSection?: 'agent-config' | null
  }>(),
  {
    focusSection: null,
  },
)

const emit = defineEmits<{
  closed: []
  agentConfigUpdated: [config: AgentConfig]
}>()

const titleId = useId()
const contextInputId = useId()
const contextHintId = useId()
const outputInputId = useId()
const outputHintId = useId()

const agentConfigSection = ref<HTMLElement | null>(null)
const contextTokensInput = ref<HTMLInputElement | null>(null)
const agentConfigHighlighted = ref(false)
let highlightTimer: ReturnType<typeof setTimeout> | null = null

const integrations = ref<SystemIntegrations | null>(null)
const loading = ref(true)
const loadError = ref('')

const contextTokensText = ref('')
const outputTokensText = ref('')
const savingAgentConfig = ref(false)
const resettingAgentConfig = ref(false)
const agentConfigError = ref('')
const agentConfigErrorTitle = ref('配置保存失败')
const agentConfigSuccess = ref('')

const probingServerId = ref<string | null>(null)
const probeResults = ref<Record<string, McpProbeResult>>({})
const probeErrors = ref<Record<string, string>>({})

const probingRag = ref(false)
const ragProbeResult = ref<RagProbeResult | null>(null)
const ragProbeError = ref('')

let loadToken = 0

const isAgentConfigBusy = computed(
  () => savingAgentConfig.value || resettingAgentConfig.value,
)

const isBusy = computed(
  () =>
    probingServerId.value !== null ||
    probingRag.value ||
    isAgentConfigBusy.value,
)

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('closed'),
  () => !isBusy.value,
)

const agentConfig = computed<AgentConfig | null>(
  () => integrations.value?.agent_config ?? null,
)

const agentModeBadge = computed(() => {
  const mode = agentConfig.value?.mode ?? ''
  const isLive = mode.trim().toLowerCase() === 'model'
  return {
    label: formatAgentMode(mode),
    toneClass: isLive ? 'badge-success' : 'badge-warning',
    live: isLive,
  }
})

const isOverrideSource = computed(
  () => agentConfig.value?.source.trim().toLowerCase() === 'override',
)

const budgetBounds = computed(() => getAgentBudgetBounds(agentConfig.value))

const budgetValidation = computed(() =>
  validateAgentBudgetInput(
    contextTokensText.value,
    outputTokensText.value,
    budgetBounds.value,
  ),
)

const parsedContextTokens = computed(() => budgetValidation.value.contextTokens)
const parsedOutputTokens = computed(() => budgetValidation.value.outputTokens)

const hasComputablePreview = computed(
  () =>
    parsedContextTokens.value !== null &&
    parsedOutputTokens.value !== null &&
    parsedContextTokens.value >= parsedOutputTokens.value,
)

const compactionPreview = computed(() => {
  const cfg = agentConfig.value
  const contextVal = parsedContextTokens.value ?? cfg?.context_tokens ?? 0
  const outputVal = parsedOutputTokens.value ?? cfg?.output_tokens ?? 0
  return computeCompactionPreview(contextVal, outputVal, {
    highWatermarkPercent: cfg?.compaction_high_watermark_percent,
    lowWatermarkPercent: cfg?.compaction_low_watermark_percent,
    minRecentTurns: cfg?.compaction_min_recent_turns,
  })
})

const hasUnsavedBudgetChanges = computed(() => {
  const cfg = agentConfig.value
  if (!cfg) return false
  return (
    parsedContextTokens.value !== cfg.context_tokens ||
    parsedOutputTokens.value !== cfg.output_tokens
  )
})

function syncAgentConfigForm(config: AgentConfig) {
  contextTokensText.value = String(config.context_tokens)
  outputTokensText.value = String(config.output_tokens)
}

function clearAgentConfigFeedback() {
  if (agentConfigError.value) agentConfigError.value = ''
  if (agentConfigSuccess.value) agentConfigSuccess.value = ''
}

function applyContextPreset(tokens: number) {
  if (isAgentConfigBusy.value) return
  contextTokensText.value = String(tokens)
  clearAgentConfigFeedback()
}

async function focusAgentConfigSection() {
  if (!agentConfig.value) return
  await nextTick()
  agentConfigSection.value?.scrollIntoView({
    block: 'start',
    behavior: 'smooth',
  })
  contextTokensInput.value?.focus({ preventScroll: true })
  agentConfigHighlighted.value = true
  if (highlightTimer) clearTimeout(highlightTimer)
  highlightTimer = setTimeout(() => {
    agentConfigHighlighted.value = false
    highlightTimer = null
  }, 1800)
}

const ragEngine = computed<RagEngineInfo | null>(
  () => integrations.value?.rag_engine ?? null,
)

const ragStatusBadge = computed(() => {
  const engine = ragEngine.value
  if (!engine) return null
  const isSiliconFlow =
    engine.active_backend.trim().toLowerCase() === 'siliconflow'
  return {
    label: formatRagBackend(engine.active_backend),
    toneClass: isSiliconFlow ? 'badge-success' : 'badge-warning',
    live: isSiliconFlow && !engine.cooldown_active,
  }
})

const ragConfiguredModeLabel = computed(() => {
  const provider = ragEngine.value?.configured_provider.trim().toLowerCase()
  if (provider === 'auto') return '自动路由'
  if (provider === 'siliconflow') return '硅基流动'
  if (provider === 'local') return '本地模式'
  return ragEngine.value?.configured_provider ?? ''
})

const ragFallbackNotice = computed(() => {
  const engine = ragEngine.value
  if (!engine) return ''
  if (engine.cooldown_active) {
    if (
      engine.fallback_reason &&
      engine.fallback_reason.trim().toLowerCase() !== 'cooldown'
    ) {
      return `${formatRagFallbackReason('cooldown')}（${formatRagFallbackReason(engine.fallback_reason)}）`
    }
    return formatRagFallbackReason('cooldown')
  }
  return formatRagFallbackReason(engine.fallback_reason)
})

const groupedBuiltinTools = computed(() =>
  groupBuiltinTools(integrations.value?.builtin_tools ?? []),
)

function serverStatusBadge(server: McpServerInfo): {
  label: string
  toneClass: string
  live: boolean
} {
  if (server.configured && server.mode !== 'demo') {
    return { label: '已配置实连', toneClass: 'badge-success', live: true }
  }
  if (server.mode === 'demo') {
    return { label: '本地演示模式', toneClass: 'badge-warning', live: false }
  }
  return { label: '未填 Key', toneClass: 'badge-error', live: false }
}

function probeBannerMeta(result: McpProbeResult): {
  toneClass: 'is-ok' | 'is-warning' | 'is-error'
  title: string
} {
  if (result.status === 'ok') {
    return { toneClass: 'is-ok', title: '实连探测成功' }
  }
  if (result.status === 'demo_fallback') {
    return { toneClass: 'is-warning', title: '本地演示模式' }
  }
  if (result.status === 'unconfigured') {
    return { toneClass: 'is-warning', title: '未配置 Key' }
  }
  return { toneClass: 'is-error', title: '连通性探测失败' }
}

async function loadIntegrations() {
  const token = ++loadToken
  loading.value = true
  loadError.value = ''
  clearAgentConfigFeedback()
  try {
    const loaded = await fetchSystemIntegrations()
    if (token !== loadToken) return
    let resolvedConfig = loaded.agent_config
    if (!resolvedConfig) {
      try {
        resolvedConfig = await fetchAgentConfig()
      } catch {
        // Keep rendering other integration sections if fallback fails.
      }
      if (token !== loadToken) return
    }
    const nextIntegrations: SystemIntegrations = resolvedConfig
      ? { ...loaded, agent_config: resolvedConfig }
      : loaded
    integrations.value = nextIntegrations
    if (resolvedConfig) {
      syncAgentConfigForm(resolvedConfig)
      emit('agentConfigUpdated', resolvedConfig)
      if (props.focusSection === 'agent-config') {
        void focusAgentConfigSection()
      }
    }
  } catch (cause) {
    if (token !== loadToken) return
    loadError.value =
      cause instanceof ApiError
        ? cause.message
        : '无法读取 Agent 配置与集成状态，请稍后重试。'
  } finally {
    if (token === loadToken) loading.value = false
  }
}

async function saveAgentConfig() {
  if (
    isAgentConfigBusy.value ||
    !integrations.value ||
    !budgetValidation.value.valid ||
    budgetValidation.value.contextTokens === null ||
    budgetValidation.value.outputTokens === null ||
    !hasUnsavedBudgetChanges.value
  ) {
    return
  }

  savingAgentConfig.value = true
  agentConfigError.value = ''
  agentConfigSuccess.value = ''
  try {
    const updated = await updateAgentConfig({
      context_tokens: budgetValidation.value.contextTokens,
      output_tokens: budgetValidation.value.outputTokens,
    })
    integrations.value = {
      ...integrations.value,
      agent_config: updated,
    }
    syncAgentConfigForm(updated)
    agentConfigSuccess.value = `已保存自定义上下文预算（${formatExactTokenCount(updated.context_tokens)} / ${formatExactTokenCount(updated.output_tokens)} Token），后续回合立即生效。`
    emit('agentConfigUpdated', updated)
  } catch (cause) {
    agentConfigErrorTitle.value = '配置保存失败'
    agentConfigError.value =
      cause instanceof ApiError
        ? cause.message
        : '保存 Agent 上下文预算失败，请稍后重试。'
  } finally {
    savingAgentConfig.value = false
  }
}

async function resetToEnvDefault() {
  if (
    isAgentConfigBusy.value ||
    !integrations.value ||
    !agentConfig.value ||
    !isOverrideSource.value
  ) {
    return
  }

  resettingAgentConfig.value = true
  agentConfigError.value = ''
  agentConfigSuccess.value = ''
  try {
    const reset = await resetAgentConfig()
    integrations.value = {
      ...integrations.value,
      agent_config: reset,
    }
    syncAgentConfigForm(reset)
    agentConfigSuccess.value = `已恢复为 .env 默认配置（${formatExactTokenCount(reset.context_tokens)} / ${formatExactTokenCount(reset.output_tokens)} Token）。`
    emit('agentConfigUpdated', reset)
  } catch (cause) {
    agentConfigErrorTitle.value = '恢复默认配置失败'
    agentConfigError.value =
      cause instanceof ApiError
        ? cause.message
        : '恢复 .env 默认配置失败，请稍后重试。'
  } finally {
    resettingAgentConfig.value = false
  }
}

async function testServerConnectivity(server: McpServerInfo) {
  if (probingServerId.value !== null) return
  probingServerId.value = server.id
  const nextErrors = { ...probeErrors.value }
  delete nextErrors[server.id]
  probeErrors.value = nextErrors

  try {
    const result = await probeAmapMcp()
    probeResults.value = {
      ...probeResults.value,
      [server.id]: result,
    }
  } catch (cause) {
    const nextResults = { ...probeResults.value }
    delete nextResults[server.id]
    probeResults.value = nextResults
    probeErrors.value = {
      ...probeErrors.value,
      [server.id]:
        cause instanceof ApiError
          ? cause.message
          : 'MCP 连通性探测请求失败，请检查后端服务状态。',
    }
  } finally {
    probingServerId.value = null
  }
}

function ragProbeBannerMeta(result: RagProbeResult): {
  toneClass: 'is-ok' | 'is-warning' | 'is-error'
  title: string
} {
  if (result.status === 'ok') {
    return { toneClass: 'is-ok', title: '语义向量探测成功' }
  }
  if (result.status === 'local_fallback') {
    return { toneClass: 'is-warning', title: '本地兜底模式' }
  }
  if (result.status === 'unconfigured') {
    return { toneClass: 'is-warning', title: '未配置 API Key' }
  }
  return { toneClass: 'is-error', title: '语义向量探测失败' }
}

function ragRerankStatusText(result: RagProbeResult): string {
  if (result.rerank_ok === true) {
    return result.rerank_latency_ms !== null
      ? `重排正常 · ${Math.round(result.rerank_latency_ms)} ms`
      : '重排正常'
  }
  if (result.rerank_ok === false) {
    return result.rerank_latency_ms !== null
      ? `重排异常 · ${Math.round(result.rerank_latency_ms)} ms`
      : '重排异常'
  }
  return '已启用重排（未触发）'
}

async function testRagEmbedding() {
  if (probingRag.value) return
  probingRag.value = true
  ragProbeError.value = ''
  try {
    ragProbeResult.value = await probeRagEmbedding()
  } catch (cause) {
    ragProbeResult.value = null
    ragProbeError.value =
      cause instanceof ApiError
        ? cause.message
        : '语义向量探测请求失败，请检查后端服务状态。'
  } finally {
    probingRag.value = false
  }
}

watch(
  () => props.focusSection,
  (section) => {
    if (section === 'agent-config' && agentConfig.value) {
      void focusAgentConfigSection()
    }
  },
)

onMounted(() => {
  void loadIntegrations()
})

onBeforeUnmount(() => {
  if (highlightTimer) {
    clearTimeout(highlightTimer)
    highlightTimer = null
  }
})
</script>

<template>
  <dialog
    ref="dialog"
    class="modal integrations-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading integrations-dialog-header">
      <div class="integrations-heading-copy">
        <h2 :id="titleId" class="icon-heading">
          <Blocks :size="20" aria-hidden="true" />
          Agent 配置与集成
        </h2>
        <p class="muted">
          管理模型运行概览与上下文预算，检查高德地图 MCP、语义 RAG
          检索引擎接入状态与实时探测结果，并查看 Agent 内置工具权限清单。
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭 Agent 配置与集成窗口"
        :disabled="isBusy"
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <div class="integrations-dialog-body">
      <div
        v-if="loading && !integrations"
        class="integrations-state"
        role="status"
      >
        <Loader2 :size="18" class="spin-icon" aria-hidden="true" />
        <span>正在读取 Agent 配置与集成信息…</span>
      </div>

      <div
        v-else-if="loadError && !integrations"
        class="integrations-load-error"
        role="alert"
      >
        <AlertCircle :size="16" aria-hidden="true" />
        <span>{{ loadError }}</span>
        <button
          type="button"
          class="secondary integrations-retry-btn"
          @click="loadIntegrations"
        >
          <RotateCcw :size="14" aria-hidden="true" />
          重试
        </button>
      </div>

      <template v-else-if="integrations">
        <p v-if="loadError" class="integrations-inline-error" role="alert">
          <AlertCircle :size="15" aria-hidden="true" />
          <span>{{ loadError }}</span>
        </p>

        <!-- Section 1: Agent 模型与上下文预算 -->
        <section
          v-if="agentConfig"
          ref="agentConfigSection"
          class="integrations-section agent-config-section"
          :class="{ 'is-focus-highlight': agentConfigHighlighted }"
          aria-labelledby="integrations-agent-config-title"
        >
          <div class="integrations-section-head">
            <h3 id="integrations-agent-config-title" class="icon-heading">
              <SlidersHorizontal :size="16" aria-hidden="true" />
              Agent 模型与上下文预算
            </h3>
            <span
              class="badge agent-source-badge"
              :class="isOverrideSource ? 'is-override' : 'is-env'"
            >
              {{ isOverrideSource ? '自定义覆盖值' : '.env 默认值' }}
            </span>
          </div>

          <div class="mcp-server-card agent-config-card">
            <!-- 只读模型概览栏 -->
            <div class="agent-overview-bar" aria-label="模型运行概览">
              <div class="agent-overview-item">
                <span class="agent-overview-label">运行模式</span>
                <span class="badge" :class="agentModeBadge.toneClass">
                  <span
                    v-if="agentModeBadge.live"
                    class="live-dot"
                    aria-hidden="true"
                  />
                  {{ agentModeBadge.label }}
                </span>
              </div>

              <div class="agent-overview-item">
                <span class="agent-overview-label">模型协议</span>
                <span class="agent-overview-value">
                  {{ formatModelProvider(agentConfig.model_provider) }}
                </span>
              </div>

              <div class="agent-overview-item agent-overview-model">
                <span class="agent-overview-label">模型名称</span>
                <code
                  v-if="agentConfig.model_name.trim()"
                  class="mcp-endpoint-pill agent-model-name-pill"
                >
                  {{ agentConfig.model_name.trim() }}
                </code>
                <span v-else class="agent-overview-empty">未配置模型名称</span>
              </div>
            </div>

            <p
              v-if="agentConfig.mode.trim().toLowerCase() === 'demo'"
              class="agent-demo-notice"
              role="status"
            >
              <Info :size="14" aria-hidden="true" />
              <span>
                当前处于演示回放模式，上下文预算仍作用于离线压缩模拟，切换为真实模型后将同步生效。
              </span>
            </p>

            <!-- 上下文预算与输出预留编辑表单 -->
            <form
              class="agent-budget-form"
              novalidate
              @submit.prevent="saveAgentConfig"
            >
              <div class="agent-budget-field">
                <div class="agent-field-head">
                  <label :for="contextInputId">上下文预算（Tokens）</label>
                  <span class="agent-field-meta num">
                    <span
                      v-if="
                        parsedContextTokens !== null && parsedContextTokens > 0
                      "
                      class="agent-compact-pill"
                    >
                      {{ formatCompactTokenLimit(parsedContextTokens) }}
                    </span>
                    <span
                      >默认
                      {{
                        formatExactTokenCount(
                          agentConfig.default_context_tokens,
                        )
                      }}</span
                    >
                  </span>
                </div>

                <div
                  class="agent-preset-group"
                  role="group"
                  aria-label="上下文预算快捷档位"
                >
                  <button
                    v-for="preset in AGENT_CONTEXT_PRESETS"
                    :key="preset.label"
                    type="button"
                    class="secondary agent-preset-btn num"
                    :class="{
                      'is-active': parsedContextTokens === preset.tokens,
                    }"
                    :aria-pressed="parsedContextTokens === preset.tokens"
                    :disabled="isAgentConfigBusy"
                    @click="applyContextPreset(preset.tokens)"
                  >
                    {{ preset.label }}
                  </button>
                </div>

                <input
                  :id="contextInputId"
                  ref="contextTokensInput"
                  v-model="contextTokensText"
                  type="number"
                  inputmode="numeric"
                  class="num"
                  :class="{
                    'is-invalid': Boolean(budgetValidation.contextError),
                  }"
                  :min="budgetBounds.minContextTokens"
                  :max="budgetBounds.maxContextTokens"
                  step="1000"
                  :disabled="isAgentConfigBusy"
                  :aria-invalid="Boolean(budgetValidation.contextError)"
                  :aria-describedby="contextHintId"
                  @input="clearAgentConfigFeedback"
                />

                <p
                  v-if="budgetValidation.contextError"
                  class="agent-field-error"
                  role="alert"
                >
                  <AlertCircle :size="14" aria-hidden="true" />
                  <span>{{ budgetValidation.contextError }}</span>
                </p>

                <p :id="contextHintId" class="field-note agent-field-hint">
                  支持
                  {{ formatExactTokenCount(budgetBounds.minContextTokens) }} ~
                  {{ formatExactTokenCount(budgetBounds.maxContextTokens) }}
                  Token；请勿超过当前模型实际支持的上下文窗口。
                </p>
              </div>

              <div class="agent-budget-field">
                <div class="agent-field-head">
                  <label :for="outputInputId">回复输出预留（Tokens）</label>
                  <span class="agent-field-meta num">
                    <span
                      >默认
                      {{
                        formatExactTokenCount(agentConfig.default_output_tokens)
                      }}</span
                    >
                  </span>
                </div>

                <input
                  :id="outputInputId"
                  v-model="outputTokensText"
                  type="number"
                  inputmode="numeric"
                  class="num"
                  :class="{
                    'is-invalid': Boolean(budgetValidation.outputError),
                  }"
                  :min="budgetBounds.minOutputTokens"
                  :max="budgetBounds.maxOutputTokens"
                  step="100"
                  :disabled="isAgentConfigBusy"
                  :aria-invalid="Boolean(budgetValidation.outputError)"
                  :aria-describedby="outputHintId"
                  @input="clearAgentConfigFeedback"
                />

                <p
                  v-if="budgetValidation.outputError"
                  class="agent-field-error"
                  role="alert"
                >
                  <AlertCircle :size="14" aria-hidden="true" />
                  <span>{{ budgetValidation.outputError }}</span>
                </p>

                <p :id="outputHintId" class="field-note agent-field-hint">
                  支持
                  {{ formatExactTokenCount(budgetBounds.minOutputTokens) }} ~
                  {{ formatExactTokenCount(budgetBounds.maxOutputTokens) }}
                  Token，用于单轮模型回复预留。
                </p>
              </div>

              <p
                v-if="budgetValidation.formError"
                class="agent-field-error agent-form-error"
                role="alert"
              >
                <AlertCircle :size="15" aria-hidden="true" />
                <span>{{ budgetValidation.formError }}</span>
              </p>

              <!-- 实时换算面板（只读） -->
              <div
                class="agent-preview-panel"
                :class="{ 'is-invalid-state': !budgetValidation.valid }"
                aria-label="实时上下文预算与压缩水位换算"
              >
                <div class="agent-preview-head">
                  <span class="agent-preview-title">实时上下文预算换算</span>
                  <span class="agent-preview-tag">
                    滞回压缩 · {{ compactionPreview.highWatermarkPercent }}% →
                    {{ compactionPreview.lowWatermarkPercent }}%
                  </span>
                </div>

                <dl class="agent-preview-grid">
                  <div class="agent-preview-metric">
                    <dt>可用输入预算</dt>
                    <dd class="num">
                      {{
                        hasComputablePreview
                          ? formatExactTokenCount(
                              compactionPreview.inputBudgetTokens,
                            )
                          : '—'
                      }}
                    </dd>
                    <span class="agent-preview-sub">上下文 − 输出预留</span>
                  </div>

                  <div class="agent-preview-metric">
                    <dt>触发批量压缩</dt>
                    <dd class="num">
                      {{
                        hasComputablePreview
                          ? formatExactTokenCount(
                              compactionPreview.triggerTokens,
                            )
                          : '—'
                      }}
                    </dd>
                    <span class="agent-preview-sub">
                      超 {{ compactionPreview.highWatermarkPercent }}% 水位
                    </span>
                  </div>

                  <div class="agent-preview-metric">
                    <dt>压回目标水位</dt>
                    <dd class="num">
                      {{
                        hasComputablePreview
                          ? formatExactTokenCount(
                              compactionPreview.targetTokens,
                            )
                          : '—'
                      }}
                    </dd>
                    <span class="agent-preview-sub">
                      压回 {{ compactionPreview.lowWatermarkPercent }}% 水位
                    </span>
                  </div>

                  <div class="agent-preview-metric">
                    <dt>保底保留原文</dt>
                    <dd class="num">
                      最近 {{ compactionPreview.minRecentTurns }} 轮
                    </dd>
                    <span class="agent-preview-sub">不参与历史压缩</span>
                  </div>
                </dl>

                <p class="agent-preview-caption">
                  <template v-if="hasComputablePreview">
                    可用输入预算约
                    <strong class="num">{{
                      formatExactTokenCount(compactionPreview.inputBudgetTokens)
                    }}</strong>
                    Token；超
                    <strong class="num"
                      >{{ compactionPreview.highWatermarkPercent }}%</strong
                    >（约
                    <strong class="num">{{
                      formatExactTokenCount(compactionPreview.triggerTokens)
                    }}</strong>
                    Token）触发批量压缩，一次性压回
                    <strong class="num"
                      >{{ compactionPreview.lowWatermarkPercent }}%</strong
                    >（约
                    <strong class="num">{{
                      formatExactTokenCount(compactionPreview.targetTokens)
                    }}</strong>
                    Token），保底保留最近
                    <strong class="num">{{
                      compactionPreview.minRecentTurns
                    }}</strong>
                    轮。
                  </template>
                  <template v-else>
                    请输入有效的上下文预算与回复输出预留，以实时计算可用输入预算与批量压缩阈值。
                  </template>
                </p>
              </div>

              <div class="agent-budget-actions">
                <span class="agent-default-ref num">
                  默认
                  {{
                    formatExactTokenCount(agentConfig.default_context_tokens)
                  }}
                  /
                  {{ formatExactTokenCount(agentConfig.default_output_tokens) }}
                </span>

                <div class="agent-budget-action-buttons">
                  <button
                    type="button"
                    class="secondary agent-action-btn"
                    :disabled="isAgentConfigBusy || !isOverrideSource"
                    @click="resetToEnvDefault"
                  >
                    <Loader2
                      v-if="resettingAgentConfig"
                      :size="14"
                      class="spin-icon"
                      aria-hidden="true"
                    />
                    <RotateCcw v-else :size="14" aria-hidden="true" />
                    {{ resettingAgentConfig ? '恢复中…' : '恢复 .env 默认' }}
                  </button>

                  <button
                    type="submit"
                    class="agent-action-btn"
                    :disabled="
                      isAgentConfigBusy ||
                      !budgetValidation.valid ||
                      !hasUnsavedBudgetChanges
                    "
                  >
                    <Loader2
                      v-if="savingAgentConfig"
                      :size="14"
                      class="spin-icon"
                      aria-hidden="true"
                    />
                    <Check v-else :size="14" aria-hidden="true" />
                    {{ savingAgentConfig ? '保存中…' : '保存配置' }}
                  </button>
                </div>
              </div>

              <div
                v-if="agentConfigError"
                class="mcp-probe-banner is-error"
                role="alert"
              >
                <div class="mcp-probe-banner-head">
                  <span class="mcp-probe-banner-title">
                    <XCircle :size="15" aria-hidden="true" />
                    <strong>{{ agentConfigErrorTitle }}</strong>
                  </span>
                </div>
                <p class="mcp-probe-message">{{ agentConfigError }}</p>
              </div>

              <div
                v-else-if="agentConfigSuccess"
                class="mcp-probe-banner is-ok"
                role="status"
                aria-live="polite"
              >
                <div class="mcp-probe-banner-head">
                  <span class="mcp-probe-banner-title">
                    <CheckCircle2 :size="15" aria-hidden="true" />
                    <strong>配置已更新</strong>
                  </span>
                </div>
                <p class="mcp-probe-message">{{ agentConfigSuccess }}</p>
              </div>
            </form>
          </div>
        </section>

        <!-- Section 2: MCP 外部服务 -->
        <section
          class="integrations-section"
          aria-labelledby="integrations-mcp-title"
        >
          <div class="integrations-section-head">
            <h3 id="integrations-mcp-title" class="icon-heading">
              <Plug :size="16" aria-hidden="true" />
              MCP 外部服务
            </h3>
            <span class="badge num">
              {{ integrations.mcp_servers.length }} 项
            </span>
          </div>

          <p v-if="!integrations.mcp_servers.length" class="integrations-empty">
            当前未注册外部 MCP 服务。
          </p>

          <ul v-else class="mcp-server-list" role="list">
            <li
              v-for="server in integrations.mcp_servers"
              :key="server.id"
              class="mcp-server-card"
            >
              <div class="mcp-server-top">
                <div class="mcp-server-title-group">
                  <strong class="mcp-server-name">{{ server.name }}</strong>
                  <span
                    class="badge"
                    :class="serverStatusBadge(server).toneClass"
                  >
                    <span
                      v-if="serverStatusBadge(server).live"
                      class="live-dot"
                      aria-hidden="true"
                    />
                    {{ serverStatusBadge(server).label }}
                  </span>
                </div>

                <button
                  type="button"
                  class="secondary mcp-probe-btn"
                  :disabled="probingServerId !== null"
                  @click="testServerConnectivity(server)"
                >
                  <Loader2
                    v-if="probingServerId === server.id"
                    :size="15"
                    class="spin-icon"
                    aria-hidden="true"
                  />
                  <Activity v-else :size="15" aria-hidden="true" />
                  {{ probingServerId === server.id ? '测试中…' : '测试连通性' }}
                </button>
              </div>

              <p v-if="server.description" class="mcp-server-desc">
                {{ server.description }}
              </p>

              <div class="mcp-meta-pills">
                <span class="mcp-transport-pill">
                  {{ formatMcpTransport(server.transport) }}
                </span>
                <code v-if="server.endpoint" class="mcp-endpoint-pill">
                  {{ server.endpoint }}
                </code>
              </div>

              <div v-if="server.tools.length" class="mcp-tools-block">
                <span class="mcp-tools-label">声明工具</span>
                <ul class="mcp-tool-chips" role="list">
                  <li v-for="tool in server.tools" :key="tool">
                    <code class="mcp-tool-chip">{{ tool }}</code>
                  </li>
                </ul>
              </div>

              <!-- Probe Result Banner -->
              <div
                v-if="probeResults[server.id]"
                class="mcp-probe-banner"
                :class="probeBannerMeta(probeResults[server.id]).toneClass"
                role="status"
                aria-live="polite"
              >
                <div class="mcp-probe-banner-head">
                  <span class="mcp-probe-banner-title">
                    <CheckCircle2
                      v-if="probeResults[server.id].status === 'ok'"
                      :size="15"
                      aria-hidden="true"
                    />
                    <XCircle
                      v-else-if="probeResults[server.id].status === 'error'"
                      :size="15"
                      aria-hidden="true"
                    />
                    <AlertTriangle v-else :size="15" aria-hidden="true" />
                    <strong>{{
                      probeBannerMeta(probeResults[server.id]).title
                    }}</strong>
                  </span>
                  <span class="mcp-latency-pill num">
                    {{ Math.round(probeResults[server.id].latency_ms) }} ms
                  </span>
                </div>

                <p class="mcp-probe-message">
                  {{ probeResults[server.id].message }}
                </p>

                <div
                  v-if="probeResults[server.id].discovered_tools.length"
                  class="mcp-discovered-block"
                >
                  <span class="mcp-tools-label">已发现工具</span>
                  <ul class="mcp-tool-chips" role="list">
                    <li
                      v-for="tool in probeResults[server.id].discovered_tools"
                      :key="tool"
                    >
                      <code class="mcp-tool-chip">{{ tool }}</code>
                    </li>
                  </ul>
                </div>
              </div>

              <div
                v-else-if="probeErrors[server.id]"
                class="mcp-probe-banner is-error"
                role="alert"
              >
                <div class="mcp-probe-banner-head">
                  <span class="mcp-probe-banner-title">
                    <XCircle :size="15" aria-hidden="true" />
                    <strong>连通性探测失败</strong>
                  </span>
                </div>
                <p class="mcp-probe-message">{{ probeErrors[server.id] }}</p>
              </div>
            </li>
          </ul>
        </section>

        <!-- Section 3: 语义 RAG 检索引擎 -->
        <section
          v-if="ragEngine"
          class="integrations-section"
          aria-labelledby="integrations-rag-title"
        >
          <div class="integrations-section-head">
            <h3 id="integrations-rag-title" class="icon-heading">
              <Sparkles :size="16" aria-hidden="true" />
              语义 RAG 检索引擎
            </h3>
            <span v-if="ragConfiguredModeLabel" class="badge">
              策略 · {{ ragConfiguredModeLabel }}
            </span>
          </div>

          <div class="mcp-server-card rag-engine-card">
            <div class="mcp-server-top">
              <div class="mcp-server-title-group">
                <strong class="mcp-server-name">租房知识库混合检索</strong>
                <span
                  v-if="ragStatusBadge"
                  class="badge"
                  :class="ragStatusBadge.toneClass"
                >
                  <span
                    v-if="ragStatusBadge.live"
                    class="live-dot"
                    aria-hidden="true"
                  />
                  {{ ragStatusBadge.label }}
                </span>
              </div>

              <button
                type="button"
                class="secondary mcp-probe-btn"
                :disabled="probingRag"
                @click="testRagEmbedding"
              >
                <Loader2
                  v-if="probingRag"
                  :size="15"
                  class="spin-icon"
                  aria-hidden="true"
                />
                <Activity v-else :size="15" aria-hidden="true" />
                {{ probingRag ? '探测中…' : '测试语义向量' }}
              </button>
            </div>

            <div class="mcp-meta-pills">
              <code v-if="ragEngine.embedding_model" class="mcp-endpoint-pill">
                {{ ragEngine.embedding_model }}
              </code>
              <span v-if="ragEngine.dimensions > 0" class="rag-spec-pill num">
                {{ ragEngine.dimensions }} 维
              </span>
              <span v-if="ragEngine.hybrid_bm25_rrf" class="mcp-transport-pill">
                BM25 + 向量 RRF 混合检索
              </span>
              <span v-if="ragEngine.rerank_enabled" class="rag-rerank-pill">
                门控 Rerank<template v-if="ragEngine.rerank_model">
                  ·
                  <code class="rag-inline-code">{{
                    ragEngine.rerank_model
                  }}</code></template
                >
              </span>
            </div>

            <p
              v-if="ragFallbackNotice"
              class="rag-fallback-notice"
              role="status"
            >
              <AlertTriangle :size="14" aria-hidden="true" />
              <span>{{ ragFallbackNotice }}</span>
            </p>

            <!-- RAG Probe Result Banner -->
            <div
              v-if="ragProbeResult"
              class="mcp-probe-banner"
              :class="ragProbeBannerMeta(ragProbeResult).toneClass"
              role="status"
              aria-live="polite"
            >
              <div class="mcp-probe-banner-head">
                <span class="mcp-probe-banner-title">
                  <CheckCircle2
                    v-if="ragProbeResult.status === 'ok'"
                    :size="15"
                    aria-hidden="true"
                  />
                  <XCircle
                    v-else-if="ragProbeResult.status === 'error'"
                    :size="15"
                    aria-hidden="true"
                  />
                  <AlertTriangle v-else :size="15" aria-hidden="true" />
                  <strong>{{
                    ragProbeBannerMeta(ragProbeResult).title
                  }}</strong>
                </span>
                <div class="rag-probe-metrics">
                  <span class="mcp-latency-pill num">
                    {{ Math.round(ragProbeResult.embedding_latency_ms) }} ms
                  </span>
                  <span
                    v-if="ragProbeResult.dimensions > 0"
                    class="mcp-latency-pill num"
                  >
                    {{ ragProbeResult.dimensions }} 维
                  </span>
                </div>
              </div>

              <p class="mcp-probe-message">
                {{ ragProbeResult.message }}
              </p>

              <div
                v-if="
                  ragProbeResult.rerank_enabled ||
                  ragProbeResult.rerank_ok !== null
                "
                class="rag-rerank-probe-row"
              >
                <span
                  class="rag-rerank-probe-pill num"
                  :class="
                    ragProbeResult.rerank_ok === true
                      ? 'is-ok'
                      : ragProbeResult.rerank_ok === false
                        ? 'is-error'
                        : 'is-muted'
                  "
                >
                  {{ ragRerankStatusText(ragProbeResult) }}
                </span>
                <code v-if="ragProbeResult.rerank_model" class="mcp-tool-chip">
                  {{ ragProbeResult.rerank_model }}
                </code>
              </div>
            </div>

            <div
              v-else-if="ragProbeError"
              class="mcp-probe-banner is-error"
              role="alert"
            >
              <div class="mcp-probe-banner-head">
                <span class="mcp-probe-banner-title">
                  <XCircle :size="15" aria-hidden="true" />
                  <strong>语义向量探测失败</strong>
                </span>
              </div>
              <p class="mcp-probe-message">{{ ragProbeError }}</p>
            </div>
          </div>
        </section>

        <!-- Section 4: 内置 Agent 工具清单 -->
        <section
          class="integrations-section"
          aria-labelledby="integrations-tools-title"
        >
          <div class="integrations-section-head">
            <h3 id="integrations-tools-title" class="icon-heading">
              <Wrench :size="16" aria-hidden="true" />
              内置 Agent 工具清单
            </h3>
            <span class="badge num">
              共 {{ integrations.builtin_tools.length }} 项
            </span>
          </div>

          <p v-if="!groupedBuiltinTools.length" class="integrations-empty">
            暂无内置工具注册记录。
          </p>

          <div v-else class="builtin-tool-groups">
            <div
              v-for="group in groupedBuiltinTools"
              :key="group.category"
              class="builtin-tool-group"
            >
              <div class="builtin-group-head">
                <h4 class="builtin-group-title">{{ group.label }}</h4>
                <span class="builtin-group-count num">
                  {{ group.items.length }}
                </span>
              </div>

              <ul class="builtin-tool-list" role="list">
                <li
                  v-for="tool in group.items"
                  :key="tool.name"
                  class="builtin-tool-row"
                >
                  <div class="builtin-tool-top">
                    <div class="builtin-tool-identity">
                      <strong class="builtin-tool-label">{{
                        tool.label
                      }}</strong>
                      <code class="builtin-tool-name">{{ tool.name }}</code>
                    </div>
                    <span
                      class="builtin-access-pill"
                      :class="tool.read_only ? 'is-readonly' : 'is-write'"
                    >
                      {{ tool.read_only ? '只读' : '写入/需确认' }}
                    </span>
                  </div>
                  <p v-if="tool.description" class="builtin-tool-desc">
                    {{ tool.description }}
                  </p>
                </li>
              </ul>
            </div>
          </div>
        </section>
      </template>
    </div>

    <footer class="dialog-actions integrations-dialog-footer">
      <button
        type="button"
        class="secondary"
        :disabled="loading || isBusy"
        @click="loadIntegrations"
      >
        <RotateCcw
          :size="15"
          :class="{ 'spin-icon': loading }"
          aria-hidden="true"
        />
        刷新清单
      </button>
      <button type="button" class="secondary" :disabled="isBusy" @click="close">
        关闭
      </button>
    </footer>
  </dialog>
</template>
