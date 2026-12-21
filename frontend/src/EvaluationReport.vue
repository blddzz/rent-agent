<script setup lang="ts">
import {
  ArrowDown,
  ArrowUp,
  Blocks,
  ChartNoAxesColumn,
  Compass,
  Cpu,
  Database,
  FlaskConical,
  Library,
  Sparkles,
  Zap,
} from 'lucide-vue-next'
import { computed, onMounted, ref } from 'vue'
import IntegrationsDialog from './IntegrationsDialog.vue'
import {
  readEvaluation,
  type Count,
  type EvaluationGroup,
  type Report,
} from './agent'
import {
  fetchSystemIntegrations,
  type RagEngineInfo,
  type SystemIntegrations,
} from './integrations'
import { fetchSystemStatus, type SystemStatus } from './system'

const reports = ref<Report[] | null>(null)
const failed = ref(false)
const systemStatus = ref<SystemStatus | null>(null)
const integrations = ref<SystemIntegrations | null>(null)
const integrationsDialogOpen = ref(false)

const listingProviderNames: Record<string, string> = {
  guanyu: '龙湖冠寓',
  fang: '房天下',
  wellcee: 'Wellcee',
  anjuke: '安居客',
  beike: '贝壳',
  lianjia: '链家',
}

const listingProviderLabels = computed(() =>
  (systemStatus.value?.listing_providers ?? [])
    .map((provider) => listingProviderNames[provider] ?? provider)
    .filter((label) => label.length > 0),
)

const hasExternalIntegrations = computed(
  () =>
    systemStatus.value?.map_provider === 'amap' ||
    listingProviderLabels.value.length > 0,
)

const ragEngine = computed<RagEngineInfo | null>(
  () => integrations.value?.rag_engine ?? null,
)

const ragTileValue = computed(() => {
  const engine = ragEngine.value
  if (!engine) return ''
  return engine.active_backend.trim().toLowerCase() === 'siliconflow'
    ? 'BGE-M3 混合检索'
    : '本地混合检索'
})

const ragTileSub = computed(() => {
  const engine = ragEngine.value
  if (!engine) return ''
  const isSiliconFlow =
    engine.active_backend.trim().toLowerCase() === 'siliconflow'
  const dimLabel = isSiliconFlow
    ? engine.dimensions > 0
      ? `${engine.dimensions} 维`
      : '语义向量'
    : engine.dimensions > 0
      ? `${engine.dimensions} 维哈希`
      : '本地哈希'
  const hybridSuffix = engine.hybrid_bm25_rrf ? ' + BM25 RRF' : ''
  const rerankSuffix = engine.rerank_enabled ? ' · 门控 Rerank' : ''
  return `${dimLabel}${hybridSuffix}${rerankSuffix}`
})

const ragTileActive = computed(() => {
  const engine = ragEngine.value
  if (!engine) return false
  return (
    engine.active_backend.trim().toLowerCase() === 'siliconflow' &&
    !engine.cooldown_active
  )
})
const tools: Record<string, string> = {
  extraction: '信息提取',
  screening: '硬条件筛选',
  schedule: '日程',
  tool: '指代与通勤参数',
  tool_choice: '工具选择',
  parameters: '关键参数',
  end_to_end: '整条用例',
}
const rag: Record<string, string> = {
  hit_at_5: '前 5 条命中有效证据',
  all_evidence_at_5: '前 5 条证据找齐',
  answers: '回答通过',
  grading_review: '回答待复核',
  regional_rule_misuse: '地区／版本误用',
  abstention: '证据不足时说明缺口',
  holdout_answers: '留出题回答通过',
}
const stages: Record<string, string> = {
  tool: '工具选择',
  parameters: '关键参数',
  state: '业务结果或状态变化',
  model: '模型服务',
  retrieval: '检索缺证据',
  evidence_selection: '证据采用',
  generation: '回答生成',
  grading_review: '回答待人工复核',
  model_oracle: '正确证据重跑失败',
}

function amount(count?: Count) {
  return count?.total
    ? `${count.passed} / ${count.total}（${Math.round((100 * count.passed) / count.total)}%）`
    : '—'
}

function problems(group: EvaluationGroup) {
  return group.cases.filter((item) => !item.passed)
}

function failureStages(item: EvaluationGroup['cases'][number]) {
  const codes = item.failures?.length
    ? item.failures
    : item.failure
      ? [item.failure]
      : []
  return codes.length
    ? codes.map((code) => stages[code] ?? code)
    : ['核对分项结果']
}

function rate(count?: Count) {
  return count?.total ? count.passed / count.total : undefined
}

function change(group: NonNullable<Report['rag']>, metric: string) {
  const vector = rate(group.vector.summary[metric])
  const filtered = rate(group.filtered.summary[metric])
  return filtered === undefined || vector === undefined ? 0 : filtered - vector
}

function lowerIsBetter(metric: string) {
  return metric === 'regional_rule_misuse' || metric === 'grading_review'
}

function hasImprovement(group: NonNullable<Report['rag']>, metric: string) {
  return change(group, metric) * (lowerIsBetter(metric) ? -1 : 1) > 0
}

let loadGeneration = 0

async function load() {
  const current = ++loadGeneration
  failed.value = false
  const statusPromise = fetchSystemStatus().then((status) => {
    if (current === loadGeneration) {
      systemStatus.value = status
    }
  })
  const integrationsPromise = fetchSystemIntegrations()
    .then((data) => {
      if (current === loadGeneration) {
        integrations.value = data
      }
    })
    .catch(() => {
      // Non-blocking: #evaluation renders cleanly even if integrations fail.
    })
  const evaluationPromise = readEvaluation()
    .then((data) => {
      if (current === loadGeneration) {
        reports.value = data.reports
      }
    })
    .catch(() => {
      if (current === loadGeneration) {
        failed.value = true
      }
    })
  await Promise.all([statusPromise, integrationsPromise, evaluationPromise])
}

onMounted(load)
</script>

<template>
  <main class="shell" data-page="evaluation" tabindex="-1">
    <div class="intro">
      <h1>评测结果</h1>
      <p>查看工具调用、业务结果、RAG 检索与回答的分项得分。</p>
    </div>
    <section
      v-if="systemStatus"
      class="control-panel system-status-panel"
      aria-label="运行环境与存储架构"
    >
      <header class="system-status-header">
        <h2 class="system-status-title">运行环境与存储架构</h2>
        <div class="system-status-header-actions">
          <button
            type="button"
            class="secondary chip system-integrations-btn"
            title="Agent 配置与集成"
            aria-label="Agent 配置与集成"
            @click="integrationsDialogOpen = true"
          >
            <Blocks :size="14" aria-hidden="true" />
            Agent 配置与集成
          </button>
          <span class="badge system-status-live">
            <span class="system-status-dot is-active" aria-hidden="true" />
            实时配置
          </span>
        </div>
      </header>
      <dl class="system-status-grid">
        <div class="system-status-tile" tabindex="0">
          <dt class="system-tile-label">
            <span class="system-tile-icon" aria-hidden="true">
              <Database :size="15" />
            </span>
            <span>持久化存储</span>
            <span class="system-status-dot is-active" aria-hidden="true" />
          </dt>
          <dd class="system-tile-body">
            <strong class="system-tile-value">{{
              systemStatus.db_backend === 'mysql' ? 'MySQL 8' : 'SQLite'
            }}</strong>
            <span class="system-tile-sub">{{
              systemStatus.db_backend === 'mysql'
                ? '服务端事务存储'
                : '本地零配置 WAL'
            }}</span>
          </dd>
        </div>

        <div class="system-status-tile" tabindex="0">
          <dt class="system-tile-label">
            <span class="system-tile-icon" aria-hidden="true">
              <Zap :size="15" />
            </span>
            <span>房源缓存</span>
            <span class="system-status-dot is-active" aria-hidden="true" />
          </dt>
          <dd class="system-tile-body">
            <strong class="system-tile-value">{{
              systemStatus.cache_backend === 'redis' ? 'Redis SWR' : '内存 SWR'
            }}</strong>
            <span class="system-tile-sub">{{
              systemStatus.cache_backend === 'redis'
                ? '跨进程共享缓存'
                : '进程内零依赖缓存'
            }}</span>
          </dd>
        </div>

        <div class="system-status-tile" tabindex="0">
          <dt class="system-tile-label">
            <span class="system-tile-icon" aria-hidden="true">
              <Cpu :size="15" />
            </span>
            <span>Agent 引擎</span>
            <span
              class="system-status-dot"
              :class="{ 'is-active': systemStatus.agent_mode === 'model' }"
              aria-hidden="true"
            />
          </dt>
          <dd class="system-tile-body">
            <strong class="system-tile-value">{{
              systemStatus.agent_mode === 'model' ? '真实模型' : '离线演示'
            }}</strong>
            <span class="system-tile-sub">{{
              systemStatus.agent_mode === 'model'
                ? '多步 ReAct + 多模态'
                : '固定策略回放'
            }}</span>
          </dd>
        </div>

        <div class="system-status-tile" tabindex="0">
          <dt class="system-tile-label">
            <span class="system-tile-icon" aria-hidden="true">
              <Compass :size="15" />
            </span>
            <span>外部集成</span>
            <span
              class="system-status-dot"
              :class="{ 'is-active': hasExternalIntegrations }"
              aria-hidden="true"
            />
          </dt>
          <dd class="system-tile-body">
            <strong class="system-tile-value">{{
              systemStatus.map_provider === 'amap'
                ? '高德地图 MCP'
                : '演示通勤估算'
            }}</strong>
            <span v-if="listingProviderLabels.length" class="system-tile-tags">
              <span
                v-for="label in listingProviderLabels"
                :key="label"
                class="system-provider-tag"
                >{{ label }}</span
              >
            </span>
            <span v-else class="system-tile-sub">仅本地样本</span>
          </dd>
        </div>

        <div v-if="ragEngine" class="system-status-tile" tabindex="0">
          <dt class="system-tile-label">
            <span class="system-tile-icon" aria-hidden="true">
              <Sparkles :size="15" />
            </span>
            <span>语义 RAG 检索</span>
            <span
              class="system-status-dot"
              :class="{ 'is-active': ragTileActive }"
              aria-hidden="true"
            />
          </dt>
          <dd class="system-tile-body">
            <strong class="system-tile-value">{{ ragTileValue }}</strong>
            <span class="system-tile-sub">{{ ragTileSub }}</span>
          </dd>
        </div>
      </dl>
    </section>
    <div v-if="failed" class="notice">
      <p role="alert">评测读取失败。</p>
      <button type="button" @click="load">重试</button>
    </div>
    <p v-else-if="reports === null" class="notice" role="status">
      正在读取评测…
    </p>
    <p v-else-if="reports.length === 0" class="notice">暂无评测报告。</p>
    <section
      v-for="report in reports"
      :key="`${report.mode}-${report.model}-${report.split}`"
      class="control-panel evaluation-panel"
    >
      <header class="report-heading">
        <h2 class="icon-heading">
          <FlaskConical :size="20" aria-hidden="true" />
          {{ report.mode === 'model' ? report.model : '固定回放报告' }}
        </h2>
        <div class="badge-row">
          <span
            class="badge"
            :class="{ 'badge-success': report.mode === 'model' }"
            >{{ report.mode === 'model' ? '真实模型' : '固定回放' }}</span
          >
          <span class="badge">{{
            report.split === 'all'
              ? '全部题目'
              : report.split === 'holdout'
                ? '留出题'
                : '开发题'
          }}</span>
          <span class="badge"
            >法规快照
            <time :datetime="report.as_of">{{ report.as_of }}</time></span
          >
        </div>
      </header>
      <template v-if="report.tools">
        <h3 class="icon-heading">
          <ChartNoAxesColumn :size="19" aria-hidden="true" /> 工具与业务规则
        </h3>
        <dl class="eval-metrics">
          <div v-for="(label, key) in tools" :key="key">
            <dt>{{ label }}</dt>
            <dd>
              {{ amount(report.tools.summary[key]) }}
              <progress
                v-if="report.tools.summary[key]?.total"
                :aria-label="`${label}通过率`"
                :value="report.tools.summary[key].passed"
                :max="report.tools.summary[key].total"
                :class="
                  report.tools.summary[key].passed ===
                  report.tools.summary[key].total
                    ? 'rate-success'
                    : report.tools.summary[key].passed
                      ? 'rate-partial'
                      : 'rate-error'
                "
              />
            </dd>
          </div>
        </dl>
        <details
          v-for="item in problems(report.tools)"
          :key="item.id"
          class="contact-note"
        >
          <summary class="failure-summary">
            <strong>{{ item.id }}</strong>
            <span
              v-for="stage in failureStages(item)"
              :key="stage"
              class="badge badge-error"
              >{{ stage }}</span
            >
          </summary>
          <pre class="trace-data">{{ JSON.stringify(item, null, 2) }}</pre>
        </details>
      </template>
      <template v-if="report.rag">
        <h3 class="icon-heading">
          <Library :size="19" aria-hidden="true" /> RAG 检索和回答
        </h3>
        <div
          class="comparison-scroll"
          role="region"
          aria-label="RAG 策略对照"
          tabindex="0"
        >
          <table>
            <thead>
              <tr>
                <th scope="col">指标</th>
                <th scope="col">纯向量</th>
                <th scope="col">地区和版本过滤</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(label, key) in rag" :key="key">
                <th scope="row">{{ label }}</th>
                <td>{{ amount(report.rag.vector.summary[key]) }}</td>
                <td :class="{ 'best-cell': hasImprovement(report.rag, key) }">
                  {{ amount(report.rag.filtered.summary[key]) }}
                  <span
                    v-if="hasImprovement(report.rag, key)"
                    class="badge badge-success field-note"
                  >
                    <ArrowDown
                      v-if="lowerIsBetter(key)"
                      :size="14"
                      aria-hidden="true"
                    />
                    <ArrowUp v-else :size="14" aria-hidden="true" />
                    {{ lowerIsBetter(key) ? '下降' : '提升' }}
                    {{
                      Number(
                        (Math.abs(change(report.rag, key)) * 100).toFixed(1),
                      )
                    }}
                    个百分点
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-for="(group, key) in report.rag" :key="key">
          <h4>{{ key === 'vector' ? '纯向量失败用例' : '过滤后失败用例' }}</h4>
          <p v-if="!problems(group).length" class="muted">全部通过。</p>
          <details
            v-for="item in problems(group)"
            :key="item.id"
            class="contact-note"
          >
            <summary class="failure-summary">
              <strong>{{ item.id }}</strong>
              <span
                v-for="stage in failureStages(item)"
                :key="stage"
                class="badge badge-error"
                >{{ stage }}</span
              >
            </summary>
            <pre class="trace-data">{{ JSON.stringify(item, null, 2) }}</pre>
          </details>
        </div>
      </template>
    </section>

    <IntegrationsDialog
      v-if="integrationsDialogOpen"
      @closed="integrationsDialogOpen = false"
      @agent-config-updated="
        (config) => {
          if (integrations)
            integrations = { ...integrations, agent_config: config }
        }
      "
    />
  </main>
</template>
