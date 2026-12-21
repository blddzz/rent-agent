<script setup lang="ts">
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  HelpCircle,
  ShieldAlert,
} from 'lucide-vue-next'
import { computed, ref, useId } from 'vue'
import {
  decisionSourceNames,
  extractFollowupError,
  extractTraceStepSummary,
  followupErrorMessage,
  formatCompactTokens,
  formatToolName,
  formatTraceCacheMetrics,
  formatTraceContextMetrics,
  formatTraceStepChain,
  formatTraceToolLabel,
  hasWorkspaceSynced,
  isDirectReplyTurn,
  shouldShowTraceTimeline,
  toolStatuses,
  type TraceStep,
  type Turn,
} from './agent'

const props = defineProps<{ turn: Turn }>()

const expanded = ref(false)
const panelId = useId()

const traceSteps = computed<TraceStep[]>(() => props.turn.trace.steps ?? [])
const isMultiStep = computed(() => traceSteps.value.length > 1)
const showStepTimeline = computed(() => shouldShowTraceTimeline(props.turn))
const hasStepDuration = computed(() =>
  traceSteps.value.some((step) => step.duration_ms != null),
)

const directReply = computed(() => isDirectReplyTurn(props.turn))

const toolLabel = computed(() => formatTraceToolLabel(props.turn))

const stepChainLabel = computed(() => formatTraceStepChain(traceSteps.value))

const statusLabel = computed(
  () => toolStatuses[props.turn.trace.status] ?? props.turn.trace.status,
)

function toneForStatus(status: string): 'ok' | 'error' | 'warning' {
  if (status === 'ok') return 'ok'
  if (status === 'error') return 'error'
  return 'warning'
}

const followupError = computed(() => extractFollowupError(props.turn))
const followupErrorText = computed(() =>
  followupError.value ? followupErrorMessage(followupError.value) : '',
)
const workspaceSynced = computed(() => hasWorkspaceSynced(props.turn))

const statusTone = computed<'ok' | 'error' | 'warning'>(() => {
  const base = toneForStatus(props.turn.trace.status)
  if (base === 'ok' && followupError.value) return 'warning'
  return base
})

const sourceLabel = computed(() => {
  const source = props.turn.trace.decision_source
  return source ? (decisionSourceNames[source] ?? source) : ''
})

function stepToolLabel(tool: string) {
  return formatToolName(tool)
}

function stepSummaryText(step: TraceStep) {
  return extractTraceStepSummary(step)
}

function stepStatusLabel(status: string) {
  return toolStatuses[status] ?? status
}

function stepSourceLabel(source?: string | null) {
  return source ? (decisionSourceNames[source] ?? source) : ''
}

function formatMs(ms: number) {
  const safe = Number.isFinite(ms) ? Math.max(0, ms) : 0
  return safe >= 100
    ? `${Math.round(safe)} ms`
    : `${Number(safe.toFixed(1))} ms`
}

function formatDuration(ms: number) {
  const safe = Number.isFinite(ms) ? Math.max(0, ms) : 0
  if (safe >= 1000) return `${(safe / 1000).toFixed(1)} s`
  return formatMs(safe)
}

const totalDurationLabel = computed(() => {
  const value = props.turn.metrics.total_duration_ms
  return typeof value === 'number' && Number.isFinite(value)
    ? formatDuration(value)
    : ''
})

const tokenSummaryLabel = computed(() => {
  const m = props.turn.metrics
  if (m.actual_input_tokens != null && m.actual_output_tokens != null) {
    return `${formatCompactTokens(m.actual_input_tokens)} 输入 / ${formatCompactTokens(m.actual_output_tokens)} 输出 tokens`
  }
  if (m.actual_input_tokens != null) {
    return `${formatCompactTokens(m.actual_input_tokens)} 输入 tokens`
  }
  if (m.actual_output_tokens != null) {
    return `${formatCompactTokens(m.actual_output_tokens)} 输出 tokens`
  }
  return `${formatCompactTokens(m.estimated_input_tokens)} tokens`
})

const contextMetrics = computed(() =>
  formatTraceContextMetrics(props.turn.metrics),
)

const cacheMetrics = computed(() => formatTraceCacheMetrics(props.turn.metrics))

const hasParallelSteps = computed(
  () => (props.turn.metrics.parallel_steps ?? 0) > 0,
)

const waterfallMaxMs = computed(() => {
  const stepMax = traceSteps.value.reduce((max, step) => {
    const d =
      typeof step.duration_ms === 'number' && Number.isFinite(step.duration_ms)
        ? Math.max(0, step.duration_ms)
        : 0
    return Math.max(max, d)
  }, 0)
  const total =
    typeof props.turn.metrics.total_duration_ms === 'number' &&
    Number.isFinite(props.turn.metrics.total_duration_ms)
      ? Math.max(0, props.turn.metrics.total_duration_ms)
      : 0
  return Math.max(stepMax, total, 1)
})

function waterfallPercent(durationMs: number): number {
  if (!Number.isFinite(durationMs) || durationMs <= 0) return 4
  const ratio = (durationMs / waterfallMaxMs.value) * 100
  return Math.min(100, Math.max(4, Math.round(ratio)))
}

interface RagTraceBadge {
  backendLabel: string
  isSemantic: boolean
  reranked: boolean
}

function extractRagBadge(
  tool: string,
  result: Record<string, unknown> | null | undefined,
): RagTraceBadge | null {
  if (tool !== 'rental_knowledge' || !result) return null
  const rawBackend =
    typeof result.embedding_backend === 'string'
      ? result.embedding_backend.trim()
      : ''
  const reranked = result.reranked === true
  if (!rawBackend && !reranked) return null

  const normalized = rawBackend.toLowerCase()
  const isSemantic = normalized === 'siliconflow'
  const backendLabel = isSemantic
    ? 'BGE-M3 + BM25 RRF'
    : normalized === 'local'
      ? '本地混合检索'
      : rawBackend
  return {
    backendLabel,
    isSemantic,
    reranked,
  }
}

function stepRagBadge(step: TraceStep): RagTraceBadge | null {
  return extractRagBadge(step.tool, step.result)
}

const hasStepRagBadge = computed(() =>
  traceSteps.value.some((step) => stepRagBadge(step) !== null),
)

const turnRagBadge = computed<RagTraceBadge | null>(() => {
  const direct = extractRagBadge(props.turn.trace.tool, props.turn.trace.result)
  if (direct) return direct
  for (const step of [...traceSteps.value].reverse()) {
    const badge = stepRagBadge(step)
    if (badge) return badge
  }
  return null
})
</script>

<template>
  <div class="agent-trace" :class="{ 'is-open': expanded }">
    <button
      type="button"
      class="agent-trace-summary"
      :aria-expanded="expanded"
      :aria-controls="panelId"
      @click="expanded = !expanded"
    >
      <span
        class="agent-trace-pill press num"
        :class="[`is-${statusTone}`, { 'is-direct-reply': directReply }]"
      >
        <CheckCircle2
          v-if="statusTone === 'ok'"
          :size="14"
          class="agent-trace-icon"
          aria-hidden="true"
        />
        <AlertCircle
          v-else-if="statusTone === 'error'"
          :size="14"
          class="agent-trace-icon"
          aria-hidden="true"
        />
        <ShieldAlert
          v-else-if="turn.trace.status === 'blocked'"
          :size="14"
          class="agent-trace-icon"
          aria-hidden="true"
        />
        <HelpCircle
          v-else
          :size="14"
          class="agent-trace-icon"
          aria-hidden="true"
        />

        <template v-if="isMultiStep">
          <span class="agent-trace-step-count">
            {{ traceSteps.length }} 步执行
          </span>
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <span class="agent-trace-tool agent-trace-chain">
            {{ stepChainLabel }}
          </span>
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <template v-if="totalDurationLabel">
            <span class="agent-trace-duration">
              {{ totalDurationLabel }}
            </span>
            <span class="agent-trace-sep" aria-hidden="true">·</span>
            <span class="agent-trace-load">
              上下文 {{ formatMs(turn.metrics.load_ms) }}
            </span>
          </template>
          <span v-else>{{ formatMs(turn.metrics.load_ms) }}</span>
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <span>{{ tokenSummaryLabel }}</span>
        </template>
        <template v-else>
          <span class="agent-trace-tool">{{ toolLabel }}</span>
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <template v-if="totalDurationLabel">
            <span class="agent-trace-duration">
              {{ totalDurationLabel }}
            </span>
            <span class="agent-trace-sep" aria-hidden="true">·</span>
            <span class="agent-trace-load">
              上下文 {{ formatMs(turn.metrics.load_ms) }}
            </span>
          </template>
          <span v-else>{{ formatMs(turn.metrics.load_ms) }}</span>
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <span>{{ tokenSummaryLabel }}</span>
        </template>

        <template v-if="contextMetrics.summaryUsageLabel">
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <span
            class="agent-trace-budget"
            :class="contextMetrics.tone ? `is-${contextMetrics.tone}` : ''"
          >
            {{ contextMetrics.summaryUsageLabel }}
          </span>
        </template>

        <template v-if="cacheMetrics?.summaryLabel">
          <span class="agent-trace-sep" aria-hidden="true">·</span>
          <span
            class="agent-trace-cache"
            :class="{ 'is-hit': cacheMetrics.hasHit }"
          >
            {{ cacheMetrics.summaryLabel }}
          </span>
        </template>

        <span
          v-if="hasParallelSteps"
          class="agent-parallel-pill agent-trace-parallel-badge"
        >
          并行执行
        </span>

        <span
          v-if="followupError"
          class="badge badge-warning agent-trace-degraded-badge"
          :title="followupErrorText"
        >
          已降级
        </span>

        <ChevronDown
          :size="14"
          class="agent-trace-chevron"
          aria-hidden="true"
        />
      </span>
    </button>

    <div
      :id="panelId"
      class="agent-trace-collapse"
      :class="{ 'is-open': expanded }"
      :aria-hidden="!expanded"
    >
      <div class="agent-trace-collapse-inner">
        <div class="agent-trace-body">
          <ol
            v-if="showStepTimeline"
            class="agent-trace-timeline"
            role="list"
            :aria-label="
              isMultiStep
                ? '多步执行时间线'
                : hasStepDuration
                  ? '工具执行耗时'
                  : '工具执行明细'
            "
          >
            <li
              v-for="(step, idx) in traceSteps"
              :key="`${idx}-${step.tool}`"
              class="agent-trace-step"
              :class="`is-${toneForStatus(step.status)}`"
            >
              <span class="agent-trace-step-index num">{{ idx + 1 }}</span>
              <div class="agent-trace-step-content">
                <div class="agent-trace-step-head">
                  <strong class="agent-trace-step-name">
                    {{ stepToolLabel(step.tool) }}
                  </strong>
                  <span
                    class="badge agent-trace-step-badge"
                    :class="
                      toneForStatus(step.status) === 'ok'
                        ? 'badge-success'
                        : toneForStatus(step.status) === 'error'
                          ? 'badge-error'
                          : 'badge-warning'
                    "
                  >
                    {{ stepStatusLabel(step.status) }}
                  </span>
                  <span
                    v-if="step.parallel_group != null"
                    class="agent-parallel-pill"
                  >
                    并行
                  </span>
                  <span
                    v-if="stepRagBadge(step)?.backendLabel"
                    class="badge agent-trace-step-badge"
                    :class="{
                      'badge-brand': stepRagBadge(step)?.isSemantic,
                    }"
                  >
                    {{ stepRagBadge(step)?.backendLabel }}
                  </span>
                  <span
                    v-if="stepRagBadge(step)?.reranked"
                    class="badge badge-success agent-trace-step-badge"
                  >
                    已精排
                  </span>
                  <span
                    v-if="stepSourceLabel(step.decision_source)"
                    class="agent-trace-step-source"
                  >
                    {{ stepSourceLabel(step.decision_source) }}
                  </span>
                </div>
                <div
                  v-if="step.duration_ms != null"
                  class="agent-waterfall-row"
                >
                  <div class="agent-waterfall-track" aria-hidden="true">
                    <span
                      class="agent-waterfall-fill"
                      :class="[
                        `is-${toneForStatus(step.status)}`,
                        { 'is-parallel': step.parallel_group != null },
                      ]"
                      :style="{
                        width: `${waterfallPercent(step.duration_ms)}%`,
                      }"
                    ></span>
                  </div>
                  <span class="agent-waterfall-duration num">
                    {{ formatDuration(step.duration_ms) }}
                  </span>
                </div>
                <p
                  v-if="stepSummaryText(step)"
                  class="agent-trace-step-summary"
                >
                  {{ stepSummaryText(step) }}
                </p>
              </div>
            </li>
          </ol>

          <ul class="agent-trace-metrics num" role="list">
            <li v-if="!isMultiStep" class="badge">工具 · {{ toolLabel }}</li>
            <li
              v-if="!isMultiStep"
              class="badge"
              :class="
                statusTone === 'ok'
                  ? 'badge-success'
                  : statusTone === 'error'
                    ? 'badge-error'
                    : 'badge-warning'
              "
            >
              {{ statusLabel }}
            </li>
            <li v-if="sourceLabel" class="badge">决策 · {{ sourceLabel }}</li>
            <li v-if="hasParallelSteps" class="badge badge-brand">
              并行 {{ turn.metrics.parallel_steps }} 步
            </li>
            <li v-if="followupErrorText" class="badge badge-warning">
              {{ followupErrorText }}
            </li>
            <li v-if="workspaceSynced" class="badge badge-success">
              已同步工作区条件
            </li>
            <li
              v-if="
                (!isMultiStep || !hasStepRagBadge) && turnRagBadge?.backendLabel
              "
              class="badge"
              :class="{ 'badge-brand': turnRagBadge.isSemantic }"
            >
              {{ turnRagBadge.backendLabel }}
            </li>
            <li
              v-if="
                (!isMultiStep || !hasStepRagBadge) && turnRagBadge?.reranked
              "
              class="badge badge-success"
            >
              已精排
            </li>
            <li v-if="totalDurationLabel" class="badge">
              总耗时 {{ totalDurationLabel }}
            </li>
            <li class="badge">上下文 {{ formatMs(turn.metrics.load_ms) }}</li>
            <li class="badge">{{ turn.metrics.sql_queries }} 条 SQL</li>
            <li class="badge">缩减 {{ turn.metrics.trimmed_tools }} 条工具</li>
            <li class="badge">摘要 {{ turn.metrics.summarized_turns }} 轮</li>
            <li
              v-if="contextMetrics.usageBadgeLabel"
              class="badge agent-trace-usage-badge"
              :class="
                contextMetrics.tone === 'danger'
                  ? 'badge-error'
                  : contextMetrics.tone === 'warning'
                    ? 'badge-warning'
                    : ''
              "
            >
              {{ contextMetrics.usageBadgeLabel }}
            </li>
            <li
              v-if="contextMetrics.budgetSnapshotLabel"
              class="badge agent-trace-budget-badge"
            >
              {{ contextMetrics.budgetSnapshotLabel }}
            </li>
            <li
              v-if="contextMetrics.peakInputBadgeLabel"
              class="badge badge-brand agent-trace-peak-badge"
              title="本轮多次模型调用中单次输入 Token 峰值（反映实际上下文窗口占用）"
            >
              {{ contextMetrics.peakInputBadgeLabel }}
            </li>
            <template v-if="contextMetrics.hasActualTokens">
              <li
                v-if="contextMetrics.actualInputBadgeLabel"
                class="badge"
                :title="
                  contextMetrics.hasPeakInput
                    ? '本轮所有模型调用步骤的累计输入 Token'
                    : undefined
                "
              >
                {{ contextMetrics.actualInputBadgeLabel }}
              </li>
              <li v-if="contextMetrics.actualOutputBadgeLabel" class="badge">
                {{ contextMetrics.actualOutputBadgeLabel }}
              </li>
              <li v-if="contextMetrics.actualTotalBadgeLabel" class="badge">
                {{ contextMetrics.actualTotalBadgeLabel }}
              </li>
            </template>
            <li v-else class="badge">
              输入约 {{ turn.metrics.estimated_input_tokens }} tokens
            </li>
            <li
              v-if="cacheMetrics?.readBadgeLabel"
              class="badge agent-trace-cache-badge"
              :class="{ 'badge-success': cacheMetrics.hasHit }"
            >
              {{ cacheMetrics.readBadgeLabel }}
            </li>
            <li
              v-if="cacheMetrics?.writeBadgeLabel"
              class="badge agent-trace-cache-write-badge"
            >
              {{ cacheMetrics.writeBadgeLabel }}
            </li>
            <li class="badge">
              预留 {{ turn.metrics.output_reserved }} tokens
            </li>
          </ul>

          <details v-if="expanded" class="agent-raw-json">
            <summary>查看原始 JSON</summary>
            <pre class="trace-data">{{
              JSON.stringify(turn.trace, null, 2)
            }}</pre>
          </details>
        </div>
      </div>
    </div>
  </div>
</template>
