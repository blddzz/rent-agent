<script setup lang="ts">
import {
  AlertCircle,
  AlertTriangle,
  BarChart3,
  Cpu,
  Loader2,
  RotateCcw,
  ShieldCheck,
  X,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  useId,
  useTemplateRef,
} from 'vue'
import { isAbortError } from '../../http'
import { useModalDialog } from '../../useModalDialog'
import {
  ModelSettingsApiError,
  fetchV2Evaluation,
  fetchV2ModelConfig,
  fetchV2ModelSettings,
} from './api'
import type {
  ConfigEvalTab,
  SafeEvaluationResult,
  SafeModelConfigSummary,
  SafeModelSettingsStatus,
} from './types'
import V2ModelSettingsSection from './V2ModelSettingsSection.vue'

const props = withDefaults(
  defineProps<{
    initialTab?: ConfigEvalTab
  }>(),
  {
    initialTab: 'model',
  },
)

const emit = defineEmits<{
  close: []
}>()

const titleId = useId()
const modelTabId = useId()
const evalTabId = useId()
const modelPanelId = useId()
const evalPanelId = useId()

const modelTabRef = useTemplateRef<HTMLButtonElement>('model-tab')
const evalTabRef = useTemplateRef<HTMLButtonElement>('eval-tab')
const settingsSectionRef =
  useTemplateRef<InstanceType<typeof V2ModelSettingsSection>>(
    'settings-section',
  )

const activeTab = ref<ConfigEvalTab>(props.initialTab)

const modelConfig = ref<SafeModelConfigSummary | null>(null)
const modelLoading = ref(false)
const modelError = ref('')

const modelSettings = ref<SafeModelSettingsStatus | null>(null)
const settingsLoading = ref(false)
const settingsError = ref('')

const evalResult = ref<SafeEvaluationResult | null>(null)
const evalLoading = ref(false)
const evalError = ref('')

let modelAbort: AbortController | null = null
let settingsAbort: AbortController | null = null
let settingsSeq = 0
let evalAbort: AbortController | null = null
let disposed = false

const budgetRangeText = computed(() => {
  const cfg = modelConfig.value
  if (!cfg) return ''
  const parts: string[] = []
  if (cfg.minContextTokens !== null && cfg.maxContextTokens !== null) {
    parts.push(
      `总窗口 ${cfg.minContextTokens.toLocaleString()}–${cfg.maxContextTokens.toLocaleString()}`,
    )
  }
  if (cfg.minOutputTokens !== null && cfg.maxOutputTokens !== null) {
    parts.push(
      `输出 ${cfg.minOutputTokens.toLocaleString()}–${cfg.maxOutputTokens.toLocaleString()}`,
    )
  }
  if (cfg.minInputBudgetTokens !== null) {
    parts.push(`输入下限 ${cfg.minInputBudgetTokens.toLocaleString()}`)
  }
  return parts.join(' · ')
})

function abortRequests() {
  modelAbort?.abort()
  modelAbort = null
  settingsSeq += 1
  settingsAbort?.abort()
  settingsAbort = null
  evalAbort?.abort()
  evalAbort = null
}

async function loadModelSettings() {
  settingsAbort?.abort()
  const ac = new AbortController()
  const seq = ++settingsSeq
  settingsAbort = ac
  settingsLoading.value = true
  settingsError.value = ''
  try {
    const data = await fetchV2ModelSettings(ac.signal)
    if (
      disposed ||
      ac.signal.aborted ||
      settingsAbort !== ac ||
      seq !== settingsSeq
    ) {
      return
    }
    modelSettings.value = data
  } catch (cause) {
    if (
      disposed ||
      ac.signal.aborted ||
      settingsAbort !== ac ||
      seq !== settingsSeq ||
      isAbortError(cause)
    ) {
      return
    }
    modelSettings.value = null
    settingsError.value =
      cause instanceof ModelSettingsApiError
        ? cause.message
        : '无法读取本机模型设置状态。'
  } finally {
    if (!disposed && settingsAbort === ac && seq === settingsSeq) {
      settingsLoading.value = false
      settingsAbort = null
    }
  }
}

function handleSettingsUpdated(next: SafeModelSettingsStatus) {
  settingsSeq += 1
  settingsAbort?.abort()
  settingsAbort = null
  settingsLoading.value = false
  settingsError.value = ''
  modelSettings.value = next
}

async function loadModelConfig() {
  modelAbort?.abort()
  const ac = new AbortController()
  modelAbort = ac
  modelLoading.value = true
  modelError.value = ''
  try {
    const data = await fetchV2ModelConfig(ac.signal)
    if (disposed || ac.signal.aborted || modelAbort !== ac) return
    modelConfig.value = data
  } catch (cause) {
    if (disposed || ac.signal.aborted || isAbortError(cause)) return
    modelConfig.value = null
    modelError.value = '无法读取模型配置摘要。'
  } finally {
    if (!disposed && modelAbort === ac) {
      modelLoading.value = false
      modelAbort = null
    }
  }
}

async function loadEvaluation() {
  evalAbort?.abort()
  const ac = new AbortController()
  evalAbort = ac
  evalLoading.value = true
  evalError.value = ''
  try {
    const data = await fetchV2Evaluation(ac.signal)
    if (disposed || ac.signal.aborted || evalAbort !== ac) return
    evalResult.value = data
  } catch (cause) {
    if (disposed || ac.signal.aborted || isAbortError(cause)) return
    evalResult.value = null
    evalError.value = '无法读取评测报告汇总。'
  } finally {
    if (!disposed && evalAbort === ac) {
      evalLoading.value = false
      evalAbort = null
    }
  }
}

function selectTab(tab: ConfigEvalTab) {
  if (tab !== 'model') {
    settingsSectionRef.value?.clearSecrets()
  }
  activeTab.value = tab
  if (tab === 'model') {
    if (!modelConfig.value && !modelLoading.value) void loadModelConfig()
    if (!modelSettings.value && !settingsLoading.value) void loadModelSettings()
  }
  if (tab === 'evaluation' && !evalResult.value && !evalLoading.value) {
    void loadEvaluation()
  }
}

function handleTabKeydown(event: KeyboardEvent) {
  let target: ConfigEvalTab | null = null
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    target = activeTab.value === 'model' ? 'evaluation' : 'model'
  } else if (event.key === 'Home') {
    target = 'model'
  } else if (event.key === 'End') {
    target = 'evaluation'
  }
  if (!target) return
  event.preventDefault()
  selectTab(target)
  void nextTick(() => {
    if (target === 'model') modelTabRef.value?.focus()
    else evalTabRef.value?.focus()
  })
}

function handleRefreshActive() {
  if (activeTab.value === 'model') {
    void loadModelConfig()
    void loadModelSettings()
  } else {
    void loadEvaluation()
  }
}

function handleDismiss() {
  settingsSectionRef.value?.clearSecrets()
  abortRequests()
  emit('close')
}

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  handleDismiss,
  () => true,
)

onMounted(() => {
  if (activeTab.value === 'model') {
    void loadModelConfig()
    void loadModelSettings()
  } else {
    void loadEvaluation()
  }
})

onBeforeUnmount(() => {
  disposed = true
  settingsSectionRef.value?.clearSecrets()
  abortRequests()
})
</script>

<template>
  <dialog
    ref="dialog"
    class="v2-cfg-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <div class="v2-cfg-shell">
      <header class="v2-cfg-head">
        <div class="v2-cfg-title-group">
          <div class="v2-cfg-title-row">
            <Cpu :size="18" class="v2-cfg-head-icon" aria-hidden="true" />
            <h2 :id="titleId" class="v2-cfg-title">模型配置与评测报告</h2>
            <span class="v2-cfg-pill is-accent">本机设置</span>
          </div>
          <p class="v2-cfg-sub">
            管理本机对话与在线向量设置，并查看脱敏运行状态与评测摘要；不回显密钥、本地路径及原始明细。
          </p>
        </div>

        <button
          type="button"
          class="v2-cfg-icon-btn"
          aria-label="关闭模型配置与评测面板"
          autofocus
          @click="close"
        >
          <X :size="18" aria-hidden="true" />
        </button>
      </header>

      <div class="v2-cfg-toolbar">
        <nav class="v2-cfg-tabs" role="tablist" aria-label="配置与评测视图">
          <button
            :id="modelTabId"
            ref="model-tab"
            type="button"
            role="tab"
            class="v2-cfg-tab"
            :aria-selected="activeTab === 'model'"
            :aria-controls="modelPanelId"
            :tabindex="activeTab === 'model' ? 0 : -1"
            @click="selectTab('model')"
            @keydown="handleTabKeydown"
          >
            <Cpu :size="14" aria-hidden="true" />
            <span>模型与预算配置</span>
          </button>
          <button
            :id="evalTabId"
            ref="eval-tab"
            type="button"
            role="tab"
            class="v2-cfg-tab"
            :aria-selected="activeTab === 'evaluation'"
            :aria-controls="evalPanelId"
            :tabindex="activeTab === 'evaluation' ? 0 : -1"
            @click="selectTab('evaluation')"
            @keydown="handleTabKeydown"
          >
            <BarChart3 :size="14" aria-hidden="true" />
            <span>评测报告</span>
          </button>
        </nav>

        <button
          type="button"
          class="v2-cfg-refresh-btn"
          :disabled="
            activeTab === 'model'
              ? modelLoading || settingsLoading
              : evalLoading
          "
          @click="handleRefreshActive"
        >
          <RotateCcw
            :size="13"
            :class="{
              'v2-cfg-spin':
                activeTab === 'model'
                  ? modelLoading || settingsLoading
                  : evalLoading,
            }"
            aria-hidden="true"
          />
          <span>重新读取</span>
        </button>
      </div>

      <div class="v2-cfg-body">
        <!-- Tab 1: Model Config -->
        <section
          v-show="activeTab === 'model'"
          :id="modelPanelId"
          role="tabpanel"
          :aria-labelledby="modelTabId"
          class="v2-cfg-section"
        >
          <div
            v-if="modelSettings?.restartRequired"
            class="v2-cfg-banner is-warning"
            role="status"
          >
            <AlertTriangle :size="15" aria-hidden="true" />
            <div class="v2-cfg-banner-copy">
              <strong>对话模型设置已变更，重启后端服务后生效</strong>
              <span>
                下方“当前运行对话状态”仍显示重启前的运行配置；向量与重排序设置保存后即时生效。
              </span>
            </div>
          </div>

          <h3 class="v2-cfg-subhead">当前运行对话状态与预算</h3>

          <div v-if="modelLoading" class="v2-cfg-state" role="status">
            <Loader2 :size="17" class="v2-cfg-spin" aria-hidden="true" />
            <span>正在读取模型配置摘要…</span>
          </div>

          <div
            v-else-if="modelError"
            class="v2-cfg-banner is-error"
            role="alert"
          >
            <AlertCircle :size="15" aria-hidden="true" />
            <div class="v2-cfg-banner-copy">
              <strong>配置摘要读取失败</strong>
              <span>{{ modelError }}</span>
            </div>
          </div>

          <template v-else-if="modelConfig">
            <div
              class="v2-cfg-banner"
              :class="modelConfig.modelConfigured ? 'is-success' : 'is-warning'"
              role="status"
            >
              <ShieldCheck
                v-if="modelConfig.modelConfigured"
                :size="15"
                aria-hidden="true"
              />
              <AlertTriangle v-else :size="15" aria-hidden="true" />
              <div class="v2-cfg-banner-copy">
                <strong>
                  {{
                    modelConfig.modelConfigured
                      ? '当前运行：已配置对话模型'
                      : '当前运行：未配置对话模型（发送已禁用）'
                  }}
                </strong>
                <span v-if="!modelConfig.modelConfigured">
                  {{
                    modelConfig.modelConfigHint ||
                    '可在下方“本机模型设置”配置并重启服务；工作区、房源、日程与法规文档检索仍可使用。'
                  }}
                </span>
                <span v-else>
                  对话请求由后端发起，模型密钥不会下发到前端。
                </span>
              </div>
            </div>

            <div
              v-if="modelConfig.redactedFieldCount > 0"
              class="v2-cfg-banner is-warning"
              role="note"
            >
              <AlertTriangle :size="15" aria-hidden="true" />
              <div class="v2-cfg-banner-copy">
                <span>
                  已隐藏
                  {{ modelConfig.redactedFieldCount }}
                  项不符合安全格式的字段（如路径、密钥或非预期内容）。
                </span>
              </div>
            </div>

            <dl class="v2-cfg-grid">
              <div class="v2-cfg-cell">
                <dt>协议类型</dt>
                <dd>{{ modelConfig.modelProviderLabel }}</dd>
              </div>
              <div class="v2-cfg-cell">
                <dt>模型名称</dt>
                <dd>{{ modelConfig.modelName || '未设置' }}</dd>
              </div>
              <div class="v2-cfg-cell is-wide">
                <dt>服务地址（脱敏）</dt>
                <dd>{{ modelConfig.modelUrl || '未提供或已隐藏' }}</dd>
              </div>
              <div class="v2-cfg-cell">
                <dt>图片理解</dt>
                <dd>
                  {{
                    modelConfig.supportsVision === true
                      ? '支持'
                      : modelConfig.supportsVision === false
                        ? '不支持'
                        : '未提供'
                  }}
                </dd>
              </div>
              <div class="v2-cfg-cell">
                <dt>向量目录名</dt>
                <dd>{{ modelConfig.chromaDir || '未提供或已隐藏' }}</dd>
              </div>
              <div class="v2-cfg-cell">
                <dt>总窗口上限</dt>
                <dd>{{ modelConfig.contextTokens.toLocaleString() }} Token</dd>
              </div>
              <div class="v2-cfg-cell">
                <dt>预留输出</dt>
                <dd>{{ modelConfig.outputTokens.toLocaleString() }} Token</dd>
              </div>
              <div class="v2-cfg-cell is-wide">
                <dt>输入预算</dt>
                <dd>
                  {{ modelConfig.inputBudgetTokens.toLocaleString() }} Token
                </dd>
              </div>
            </dl>

            <p v-if="budgetRangeText" class="v2-cfg-note">
              允许范围：{{ budgetRangeText }}（单位：Token）。
            </p>
          </template>

          <div v-else class="v2-cfg-state">
            <span>暂未加载配置摘要，请点击“重新读取”。</span>
          </div>

          <V2ModelSettingsSection
            ref="settings-section"
            :status="modelSettings"
            :status-loading="settingsLoading"
            :status-error="settingsError"
            @updated="handleSettingsUpdated"
            @retry-status="loadModelSettings"
          />
        </section>

        <!-- Tab 2: Evaluation Reports -->
        <section
          v-show="activeTab === 'evaluation'"
          :id="evalPanelId"
          role="tabpanel"
          :aria-labelledby="evalTabId"
          class="v2-cfg-section"
        >
          <div v-if="evalLoading" class="v2-cfg-state" role="status">
            <Loader2 :size="17" class="v2-cfg-spin" aria-hidden="true" />
            <span>正在读取评测报告汇总…</span>
          </div>

          <div
            v-else-if="evalError"
            class="v2-cfg-banner is-error"
            role="alert"
          >
            <AlertCircle :size="15" aria-hidden="true" />
            <div class="v2-cfg-banner-copy">
              <strong>评测报告读取失败</strong>
              <span>{{ evalError }}</span>
            </div>
          </div>

          <template v-else-if="evalResult">
            <div
              v-if="evalResult.invalidPayload"
              class="v2-cfg-banner is-warning"
              role="note"
            >
              <AlertTriangle :size="15" aria-hidden="true" />
              <div class="v2-cfg-banner-copy">
                <span>评测接口返回格式无法核对，未展示原始数据。</span>
              </div>
            </div>

            <div
              v-else-if="evalResult.skippedInvalidCount > 0"
              class="v2-cfg-banner is-warning"
              role="note"
            >
              <AlertTriangle :size="15" aria-hidden="true" />
              <div class="v2-cfg-banner-copy">
                <span>
                  已跳过
                  {{ evalResult.skippedInvalidCount }}
                  份格式无效或缺少安全汇总字段的报告。
                </span>
              </div>
            </div>

            <div
              v-if="evalResult.reports.length === 0"
              class="v2-cfg-empty"
              role="status"
            >
              <BarChart3 :size="20" aria-hidden="true" />
              <strong>暂无评测报告</strong>
              <span>
                当前后端评测结果目录没有可展示的安全汇总报告。请先运行离线或模型评测脚本后再刷新。
              </span>
            </div>

            <ul v-else class="v2-cfg-report-list">
              <li
                v-for="(report, idx) in evalResult.reports"
                :key="`${report.modeLabel}-${report.caseVersion ?? 'v'}-${report.asOf ?? idx}-${idx}`"
                class="v2-cfg-report-card"
              >
                <header class="v2-cfg-report-head">
                  <span class="v2-cfg-pill is-accent">{{
                    report.modeLabel
                  }}</span>
                  <span v-if="report.model" class="v2-cfg-pill">
                    模型：{{ report.model }}
                  </span>
                  <span v-if="report.caseVersion" class="v2-cfg-pill">
                    版本：{{ report.caseVersion }}
                  </span>
                  <span v-if="report.splitLabel" class="v2-cfg-pill">
                    分组：{{ report.splitLabel }}
                  </span>
                  <span v-if="report.corpus" class="v2-cfg-pill">
                    语料：{{ report.corpus }}
                  </span>
                  <span v-if="report.asOf" class="v2-cfg-pill">
                    基准日：{{ report.asOf }}
                  </span>
                  <span
                    v-if="report.onlineEmbeddings !== null"
                    class="v2-cfg-pill"
                  >
                    {{ report.onlineEmbeddings ? '在线向量' : '本地离线向量' }}
                  </span>
                </header>

                <p v-if="!report.hasSummaryMetrics" class="v2-cfg-note">
                  此报告不包含兼容的汇总指标，未展示原始明细。
                </p>

                <div
                  v-for="section in report.sections"
                  :key="section.key"
                  class="v2-cfg-eval-section"
                >
                  <h3>{{ section.title }}</h3>
                  <dl class="v2-cfg-metric-grid">
                    <div
                      v-for="metric in section.metrics"
                      :key="metric.key"
                      class="v2-cfg-metric-cell"
                    >
                      <dt>{{ metric.label }}</dt>
                      <dd>
                        <template v-if="metric.evaluated === false">
                          未评测（{{ metric.total }} 题）
                        </template>
                        <template v-else>
                          {{ metric.passed }} / {{ metric.total }}
                        </template>
                      </dd>
                    </div>
                  </dl>
                </div>
              </li>
            </ul>
          </template>

          <div v-else class="v2-cfg-state">
            <span>暂未加载评测报告，请点击“重新读取”。</span>
          </div>
        </section>
      </div>
    </div>
  </dialog>
</template>

<style scoped>
.v2-cfg-dialog {
  width: min(46rem, calc(100vw - 1.5rem));
  max-width: calc(100vw - 1.5rem);
  max-height: min(88svh, 52rem);
  margin: auto;
  padding: 0;
  border: 1px solid var(--border);
  border-radius: 16px;
  background: var(--canvas);
  color: var(--ink);
  box-shadow: var(--popover-shadow, var(--card-shadow));
  overflow: hidden;
}

.v2-cfg-dialog::backdrop {
  background: var(--backdrop);
}

.v2-cfg-shell {
  display: flex;
  flex-direction: column;
  max-height: min(88svh, 52rem);
  min-height: 0;
}

.v2-cfg-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 1rem 1.15rem 0.75rem;
  border-bottom: 1px solid var(--border);
  flex: none;
}

.v2-cfg-title-group {
  display: grid;
  gap: 0.28rem;
  min-width: 0;
}

.v2-cfg-title-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
}

.v2-cfg-head-icon {
  color: var(--brand);
  flex: none;
}

.v2-cfg-title {
  margin: 0;
  font-size: 1rem;
  font-weight: 680;
  color: var(--ink);
}

.v2-cfg-sub {
  margin: 0;
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.45;
}

.v2-cfg-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border: 1px solid transparent;
  border-radius: var(--radius-control);
  background: transparent;
  color: var(--secondary);
  cursor: pointer;
  flex: none;
}

.v2-cfg-icon-btn:hover {
  background: var(--control);
  color: var(--ink);
}

.v2-cfg-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.55rem 1.15rem 0;
  border-bottom: 1px solid var(--border);
  flex: none;
}

.v2-cfg-tabs {
  display: flex;
  gap: 0.25rem;
  min-width: 0;
}

.v2-cfg-tab {
  display: inline-flex;
  align-items: center;
  gap: 0.36rem;
  min-height: 38px;
  padding: 0.35rem 0.75rem;
  border: 0;
  border-bottom: 2px solid transparent;
  border-radius: var(--radius-control) var(--radius-control) 0 0;
  background: transparent;
  color: var(--muted);
  font: inherit;
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}

.v2-cfg-tab:hover {
  background: var(--control);
  color: var(--ink);
}

.v2-cfg-tab[aria-selected='true'] {
  border-bottom-color: var(--brand);
  color: var(--ink);
}

.v2-cfg-refresh-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  min-height: 32px;
  margin-bottom: 0.35rem;
  padding: 0.2rem 0.62rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--surface);
  color: var(--secondary);
  font: inherit;
  font-size: 0.78rem;
  font-weight: 560;
  cursor: pointer;
}

.v2-cfg-refresh-btn:hover:not(:disabled) {
  color: var(--ink);
  border-color: var(--brand-border);
}

.v2-cfg-refresh-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.v2-cfg-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
  padding: 1rem 1.15rem 1.2rem;
}

.v2-cfg-section {
  display: grid;
  gap: 0.85rem;
  min-width: 0;
}

.v2-cfg-pill {
  display: inline-flex;
  align-items: center;
  padding: 0.08rem 0.5rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--surface);
  color: var(--secondary);
  font-size: 0.72rem;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.v2-cfg-pill.is-accent {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-cfg-banner {
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  padding: 0.62rem 0.78rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  font-size: 0.82rem;
  line-height: 1.48;
}

.v2-cfg-banner > svg {
  margin-top: 0.16rem;
  flex: none;
}

.v2-cfg-banner.is-success {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-cfg-banner.is-warning {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}

.v2-cfg-banner.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}

.v2-cfg-banner-copy {
  display: grid;
  gap: 0.14rem;
  min-width: 0;
}

.v2-cfg-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.6rem;
  margin: 0;
}

.v2-cfg-cell {
  display: grid;
  gap: 0.2rem;
  min-width: 0;
  padding: 0.62rem 0.78rem;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--surface);
}

.v2-cfg-cell.is-wide {
  grid-column: 1 / -1;
}

.v2-cfg-cell dt {
  font-size: 0.73rem;
  color: var(--muted);
  font-weight: 560;
}

.v2-cfg-cell dd {
  margin: 0;
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}

.v2-cfg-note {
  margin: 0;
  font-size: 0.75rem;
  color: var(--muted);
  line-height: 1.45;
}

.v2-cfg-subhead {
  margin: 0;
  font-size: 0.84rem;
  font-weight: 660;
  color: var(--ink);
}

.v2-cfg-state,
.v2-cfg-empty {
  display: grid;
  justify-items: center;
  gap: 0.4rem;
  padding: 1.6rem 1rem;
  border: 1px dashed var(--border);
  border-radius: 12px;
  background: var(--surface-subtle);
  color: var(--secondary);
  font-size: 0.84rem;
  text-align: center;
}

.v2-cfg-state {
  display: flex;
  justify-content: center;
  align-items: center;
}

.v2-cfg-empty strong {
  color: var(--ink);
}

.v2-cfg-report-list {
  display: grid;
  gap: 0.75rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.v2-cfg-report-card {
  display: grid;
  gap: 0.65rem;
  min-width: 0;
  padding: 0.82rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: 14px;
  background: var(--surface);
}

.v2-cfg-report-head {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}

.v2-cfg-eval-section {
  display: grid;
  gap: 0.42rem;
}

.v2-cfg-eval-section h3 {
  margin: 0;
  font-size: 0.82rem;
  font-weight: 650;
  color: var(--ink);
}

.v2-cfg-metric-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr));
  gap: 0.42rem;
  margin: 0;
}

.v2-cfg-metric-cell {
  display: grid;
  gap: 0.14rem;
  padding: 0.46rem 0.62rem;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--canvas);
}

.v2-cfg-metric-cell dt {
  font-size: 0.72rem;
  color: var(--muted);
}

.v2-cfg-metric-cell dd {
  margin: 0;
  font-size: 0.84rem;
  font-weight: 650;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

.v2-cfg-spin {
  animation: v2-cfg-spin 0.9s linear infinite;
}

@keyframes v2-cfg-spin {
  to {
    transform: rotate(360deg);
  }
}

@media (max-width: 47.9375rem) {
  .v2-cfg-dialog {
    width: calc(100vw - 0.75rem);
    max-width: calc(100vw - 0.75rem);
    max-height: 92svh;
    border-radius: 14px;
  }

  .v2-cfg-head,
  .v2-cfg-toolbar,
  .v2-cfg-body {
    padding-inline: 0.85rem;
  }

  .v2-cfg-grid {
    grid-template-columns: minmax(0, 1fr);
  }

  .v2-cfg-icon-btn,
  .v2-cfg-tab,
  .v2-cfg-refresh-btn {
    min-height: 40px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .v2-cfg-spin {
    animation: none;
  }
}
</style>
