<script setup lang="ts">
import {
  AlertTriangle,
  Brain,
  Image as ImageIcon,
  MinusCircle,
  ShieldAlert,
  Sparkles,
  Wrench,
} from 'lucide-vue-next'
import { computed } from 'vue'
import { MarkdownMessage } from '../markdown'
import { buildMessageImageDisplayItems } from './imageDisplay'
import { isRewindableMessage } from './rewind'
import V2KnowledgeResultCard from './knowledge/V2KnowledgeResultCard.vue'
import V2CandidateCompareCard from './candidates/V2CandidateCompareCard.vue'
import { parseKnowledgeToolDetails } from './knowledge/evidence'
import {
  formatImportFieldValue,
  parseListingWriteToolResult,
} from './listingApproval'
import {
  extractToolResultIdentity,
  formatCacheStatusLabel,
  formatFieldLabel,
  formatSafeJson,
  formatScopeLabel,
  formatSourceStateLabel,
  formatToolStatusCardLabel,
  parseSearchResultDetails,
  parseToolErrorDetails,
  summarizeToolCallArguments,
} from './toolDisplay'
import type {
  MessageView,
  PublicThinkingBlock,
  SearchResultView,
  TextBlock,
  ToolCallBlock,
  ToolResultBlock,
} from './types'
import V2SearchResultCard from './V2SearchResultCard.vue'

const props = defineProps<{
  message: MessageView
  sessionId?: string | null
  historyGeneration?: number
  canInitiateSave?: boolean
  saving?: boolean
  canRewind?: boolean
}>()

const emit = defineEmits<{
  rewind: [messageId: number]
  initiateSave: [
    payload: {
      sessionId: string
      historyGeneration: number
      result: SearchResultView
      snapshotIds: string[]
    },
  ]
}>()

const textBlocks = computed(() =>
  props.message.content.filter((b): b is TextBlock => b.type === 'text'),
)

const thinkingBlocks = computed(() =>
  props.message.content.filter(
    (b): b is PublicThinkingBlock => b.type === 'thinking',
  ),
)

const imageDisplayItems = computed(() =>
  buildMessageImageDisplayItems(props.message),
)

const toolCallBlocks = computed(() =>
  props.message.content.filter(
    (b): b is ToolCallBlock => b.type === 'tool_call',
  ),
)

const toolResultBlocks = computed(() =>
  props.message.content.filter(
    (b): b is ToolResultBlock => b.type === 'tool_result',
  ),
)

const toolIdentity = computed(() => extractToolResultIdentity(props.message))

const searchResultView = computed(() => {
  if (props.message.role !== 'tool_result') return null
  if (
    toolIdentity.value.toolName !== 'search_listings' &&
    toolResultBlocks.value[0]?.name !== 'search_listings'
  ) {
    return null
  }
  return parseSearchResultDetails(props.message.details)
})

const isKnowledgeTool = computed(() => {
  if (props.message.role !== 'tool_result') return false
  return (
    toolIdentity.value.toolName === 'rental_knowledge' ||
    toolResultBlocks.value[0]?.name === 'rental_knowledge'
  )
})

const isCompareTool = computed(
  () =>
    props.message.role === 'tool_result' &&
    (toolIdentity.value.toolName === 'compare_listings' ||
      toolResultBlocks.value[0]?.name === 'compare_listings'),
)

const knowledgeResultView = computed(() => {
  if (!isKnowledgeTool.value) return null
  return parseKnowledgeToolDetails(props.message.details)
})

const listingWriteSummary = computed(() => {
  if (props.message.role !== 'tool_result') return null
  if (
    searchResultView.value ||
    knowledgeResultView.value ||
    isCompareTool.value
  )
    return null
  return parseListingWriteToolResult(
    toolIdentity.value.toolName || toolResultBlocks.value[0]?.name || '',
    props.message.details,
  )
})

const isPartialSaveResult = computed(
  () => listingWriteSummary.value?.saveResult?.outcome === 'partial_success',
)

const toolStatusCard = computed(() => {
  if (
    props.message.role !== 'tool_result' ||
    searchResultView.value ||
    knowledgeResultView.value ||
    isCompareTool.value ||
    listingWriteSummary.value
  ) {
    return null
  }
  return parseToolErrorDetails(
    props.message.details,
    toolIdentity.value.toolName || toolResultBlocks.value[0]?.name || '',
    toolResultBlocks.value[0]?.content ?? '',
  )
})

const knowledgeBadgeInfo = computed(() => {
  const view = knowledgeResultView.value
  if (!view) return null
  if (view.kind === 'generation_error') {
    return { cls: 'badge-error', label: '综合生成失败' }
  }
  if (view.result.synthesis_status === 'model_not_configured') {
    return { cls: 'badge-warning', label: '仅检索（未综合）' }
  }
  if (view.result.synthesis_status === 'no_evidence') {
    return { cls: '', label: '无证据' }
  }
  if (view.assessment.mode === 'insufficient') {
    return { cls: 'badge-warning', label: '依据不足' }
  }
  if (view.assessment.mode === 'unverified') {
    return { cls: 'badge-warning', label: '引用待核对' }
  }
  return { cls: 'badge-success', label: '引用已核对' }
})

const safeFallbackDetailsJson = computed(() => {
  if (!props.message.details) return ''
  return formatSafeJson(props.message.details)
})

const combinedAssistantText = computed(() =>
  textBlocks.value.map((block) => block.text).join('\n\n'),
)

const kindLabel = computed(() => {
  if (props.message.kind === 'steer') return '中途引导'
  if (props.message.kind === 'revise') return '修改要求'
  return ''
})

const stopReasonLabel = computed(() => {
  switch (props.message.stop_reason) {
    case 'length':
      return '达到长度上限'
    case 'error':
      return '异常结束'
    case 'cancelled':
      return '已中止'
    default:
      return ''
  }
})

function safeContentPreview(raw: string): string {
  try {
    return formatSafeJson(JSON.parse(raw))
  } catch {
    return raw
  }
}

function toolCallMeta(call: ToolCallBlock) {
  return summarizeToolCallArguments(call.name, call.arguments)
}

function toolResultBadgeClass(status: string): string {
  if (status === 'approval_required') return 'badge-warning'
  if (status === 'skipped') return ''
  return 'badge-error'
}

function sourceBadgeClass(status: string): string {
  if (status === 'ok') return 'badge-success'
  if (status === 'auth_required' || status === 'verification_required') {
    return 'badge-warning'
  }
  return 'badge-error'
}
</script>

<template>
  <li
    class="v2-msg-item"
    :data-message-id="message.id"
    :data-message-role="message.role"
    :data-message-kind="message.kind"
  >
    <template v-if="message.role === 'user'">
      <div class="agent-user-row">
        <div class="agent-user-bubble">
          <span v-if="kindLabel" class="agent-user-revision-tag">
            {{ kindLabel }}
          </span>
          <p v-for="(block, idx) in textBlocks" :key="idx" class="v2-user-text">
            {{ block.text }}
          </p>
          <button
            v-if="canRewind && isRewindableMessage(message)"
            type="button"
            class="v2-rewind-link"
            @click="emit('rewind', message.id)"
          >
            回退并编辑
          </button>
          <div v-if="imageDisplayItems.length > 0" class="v2-attach-list">
            <div
              v-for="(item, idx) in imageDisplayItems"
              :key="`${item.placeholder}-${idx}`"
              class="v2-attach-note"
            >
              <ImageIcon class="v2-attach-icon" :size="13" aria-hidden="true" />
              <div class="v2-attach-copy">
                <span class="v2-attach-placeholder">{{
                  item.placeholder
                }}</span>
                <span v-if="item.metaItems.length > 0" class="v2-attach-meta">
                  <span
                    v-for="(meta, metaIdx) in item.metaItems"
                    :key="`${meta}-${metaIdx}`"
                    class="v2-attach-meta-item"
                  >
                    {{ meta }}
                  </span>
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
      <div class="v2-msg-meta is-user">
        <span>#{{ message.id }}</span>
      </div>
    </template>

    <template v-else-if="message.role === 'assistant'">
      <div class="agent-assistant-row">
        <span class="agent-msg-avatar" aria-hidden="true">
          <Sparkles :size="15" />
        </span>
        <div class="agent-assistant-body">
          <details
            v-for="(block, idx) in thinkingBlocks"
            :key="`think-${idx}`"
            class="v2-thinking-card"
          >
            <summary>
              <Brain :size="14" aria-hidden="true" />
              <span>思考过程</span>
            </summary>
            <div class="v2-card-body">{{ block.text }}</div>
          </details>

          <div v-if="combinedAssistantText" class="agent-prose">
            <MarkdownMessage :value="combinedAssistantText" />
          </div>

          <div
            v-if="imageDisplayItems.length > 0"
            class="v2-attach-list is-assistant"
          >
            <div
              v-for="(item, idx) in imageDisplayItems"
              :key="`${item.placeholder}-${idx}`"
              class="v2-attach-note"
            >
              <ImageIcon class="v2-attach-icon" :size="13" aria-hidden="true" />
              <div class="v2-attach-copy">
                <span class="v2-attach-placeholder">{{
                  item.placeholder
                }}</span>
                <span v-if="item.metaItems.length > 0" class="v2-attach-meta">
                  <span
                    v-for="(meta, metaIdx) in item.metaItems"
                    :key="`${meta}-${metaIdx}`"
                    class="v2-attach-meta-item"
                  >
                    {{ meta }}
                  </span>
                </span>
              </div>
            </div>
          </div>

          <details
            v-for="(call, callIdx) in toolCallBlocks"
            :key="`${call.id}-${callIdx}`"
            class="v2-tool-card"
            :data-call-index="callIdx"
            :data-tool-call-id="call.id"
          >
            <summary>
              <Wrench :size="14" aria-hidden="true" />
              <span>工具调用：{{ toolCallMeta(call).label }}</span>
              <span class="v2-meta-chip">调用 #{{ callIdx + 1 }}</span>
              <span
                v-if="toolCallMeta(call).summary"
                class="v2-tool-summary-inline"
              >
                {{ toolCallMeta(call).summary }}
              </span>
            </summary>
            <div class="v2-card-body">
              <pre class="v2-code-block">{{
                formatSafeJson(call.arguments)
              }}</pre>
            </div>
          </details>

          <div class="v2-msg-meta">
            <span>#{{ message.id }}</span>
            <span v-if="message.truncated" class="badge badge-warning">
              <AlertTriangle :size="12" aria-hidden="true" />
              内容已截断
            </span>
            <span v-if="stopReasonLabel" class="badge">
              {{ stopReasonLabel }}
            </span>
            <span v-if="message.usage">
              输入 {{ message.usage.input_tokens }} · 输出
              {{ message.usage.output_tokens }} Token
            </span>
          </div>
        </div>
      </div>
    </template>

    <template v-else>
      <div class="v2-tool-result-row">
        <span class="agent-msg-avatar" aria-hidden="true">
          <Wrench :size="14" />
        </span>
        <div
          class="v2-tool-result-card"
          :data-call-index="toolIdentity.callIndex ?? undefined"
          :data-completion-order="toolIdentity.completionOrder ?? undefined"
          :data-tool-call-id="toolIdentity.toolCallId || undefined"
        >
          <div class="v2-tool-result-meta">
            <span class="v2-tool-result-title">
              工具结果：{{
                searchResultView
                  ? searchResultView.source_label
                  : isKnowledgeTool
                    ? '租房知识检索'
                    : toolIdentity.toolName ||
                      toolResultBlocks[0]?.name ||
                      'tool'
              }}
            </span>
            <span
              class="badge"
              :class="
                knowledgeBadgeInfo
                  ? knowledgeBadgeInfo.cls
                  : toolStatusCard
                    ? toolResultBadgeClass(toolStatusCard.status)
                    : isPartialSaveResult
                      ? 'badge-warning'
                      : toolIdentity.isError
                        ? 'badge-error'
                        : 'badge-success'
              "
            >
              {{
                knowledgeBadgeInfo
                  ? knowledgeBadgeInfo.label
                  : toolStatusCard
                    ? formatToolStatusCardLabel(toolStatusCard.status)
                    : isPartialSaveResult
                      ? '部分成功'
                      : toolIdentity.isError
                        ? '失败'
                        : '成功'
              }}
            </span>
            <span
              v-if="toolIdentity.callIndex !== null"
              class="v2-meta-chip"
              :title="`call_index: ${toolIdentity.callIndex}`"
            >
              调用 #{{ toolIdentity.callIndex + 1 }}
            </span>
            <span
              v-if="toolIdentity.completionOrder !== null"
              class="v2-meta-chip is-accent"
            >
              完成 #{{ toolIdentity.completionOrder }}
            </span>
            <span v-if="toolIdentity.durationMs !== null" class="v2-meta-chip">
              {{ toolIdentity.durationMs }} ms
            </span>
            <span v-if="toolIdentity.toolCallId" class="v2-id-chip">
              {{ toolIdentity.toolCallId }}
            </span>
          </div>

          <V2SearchResultCard
            v-if="searchResultView"
            :result="searchResultView"
            :session-id="sessionId"
            :history-generation="historyGeneration"
            :can-initiate-save="canInitiateSave"
            :saving="saving"
            @initiate-save="$emit('initiateSave', $event)"
          />

          <V2KnowledgeResultCard
            v-else-if="knowledgeResultView"
            :result="knowledgeResultView"
          />

          <V2CandidateCompareCard
            v-else-if="isCompareTool"
            :details="message.details"
          />

          <div
            v-else-if="listingWriteSummary"
            class="v2-listing-write-card"
            :class="`is-${listingWriteSummary.status}`"
          >
            <p class="v2-tool-status-message">
              <strong>{{ listingWriteSummary.headline }}</strong>
            </p>
            <ul
              v-if="
                listingWriteSummary.saveResult &&
                listingWriteSummary.saveResult.items.length > 0
              "
              class="v2-write-item-list"
            >
              <li
                v-for="item in listingWriteSummary.saveResult.items"
                :key="item.snapshot_id"
                class="v2-write-item-row"
              >
                <span>{{ item.title }}</span>
                <span class="v2-chip-row">
                  <span
                    class="badge"
                    :class="
                      item.status === 'saved'
                        ? 'badge-success'
                        : item.status === 'failed'
                          ? 'badge-error'
                          : ''
                    "
                  >
                    {{
                      item.status === 'saved'
                        ? '已保存'
                        : item.status === 'unauthorized'
                          ? '未授权'
                          : '失败'
                    }}
                  </span>
                  <span
                    v-if="item.rent_quote_conflict"
                    class="badge badge-warning"
                  >
                    报价冲突
                  </span>
                </span>
                <span v-if="item.reason" class="v2-write-item-reason">
                  {{ item.reason }}
                </span>
              </li>
            </ul>
            <ul
              v-else-if="
                listingWriteSummary.importResult &&
                Object.keys(listingWriteSummary.importResult.confirmedFields)
                  .length > 0
              "
              class="v2-write-item-list"
            >
              <li
                v-for="(entry, field) in listingWriteSummary.importResult
                  .confirmedFields"
                :key="field"
                class="v2-write-item-row"
              >
                <span>{{ formatFieldLabel(field) }}</span>
                <span>
                  提取：{{
                    formatImportFieldValue(field, entry.source_value, '未提取')
                  }}
                  → 确认：{{
                    formatImportFieldValue(field, entry.value, '未设置')
                  }}
                </span>
              </li>
            </ul>
          </div>

          <div
            v-else-if="toolStatusCard"
            class="v2-tool-status-card"
            :class="`is-${toolStatusCard.status}`"
          >
            <div class="v2-tool-status-head">
              <ShieldAlert
                v-if="toolStatusCard.status === 'approval_required'"
                :size="15"
                aria-hidden="true"
              />
              <MinusCircle
                v-else-if="toolStatusCard.status === 'skipped'"
                :size="15"
                aria-hidden="true"
              />
              <AlertTriangle v-else :size="15" aria-hidden="true" />
              <strong>{{
                formatToolStatusCardLabel(toolStatusCard.status)
              }}</strong>
              <span v-if="toolStatusCard.scope" class="v2-meta-chip">
                {{ formatScopeLabel(toolStatusCard.scope) }}
              </span>
              <span v-if="toolStatusCard.errorCode" class="v2-id-chip">
                {{ toolStatusCard.errorCode }}
              </span>
            </div>
            <p class="v2-tool-status-message">{{ toolStatusCard.message }}</p>
            <div
              v-if="toolStatusCard.missingFields.length > 0"
              class="v2-chip-row"
            >
              <span
                v-for="field in toolStatusCard.missingFields"
                :key="field"
                class="badge badge-warning"
              >
                缺少：{{ formatFieldLabel(field) }}
              </span>
            </div>
            <div
              v-if="toolStatusCard.sourceStatuses.length > 0"
              class="v2-source-status-list"
            >
              <div
                v-for="src in toolStatusCard.sourceStatuses"
                :key="src.provider"
                class="v2-source-chip"
                :class="`is-${src.status}`"
              >
                <span class="v2-source-chip-label">{{ src.label }}</span>
                <span class="badge" :class="sourceBadgeClass(src.status)">
                  {{ formatSourceStateLabel(src.status) }}
                </span>
                <span
                  v-if="formatCacheStatusLabel(src.cache_status)"
                  class="v2-source-chip-meta"
                >
                  {{ formatCacheStatusLabel(src.cache_status) }}
                </span>
                <span v-if="src.message" class="v2-source-chip-msg">
                  {{ src.message }}
                </span>
              </div>
            </div>
          </div>

          <div
            v-else-if="isKnowledgeTool"
            class="v2-tool-status-card is-skipped"
            role="note"
          >
            <div class="v2-tool-status-head">
              <AlertTriangle :size="15" aria-hidden="true" />
              <strong>租房知识检索</strong>
            </div>
            <p class="v2-tool-status-message">
              知识检索结果格式无法核对，已隐藏原始输出，请在「法规与文档」面板中重新检索。
            </p>
          </div>

          <template v-else>
            <details
              v-for="(result, idx) in toolResultBlocks"
              :key="`${result.tool_call_id}-${idx}`"
              class="v2-tool-card"
            >
              <summary>
                <span>查看工具输出（{{ result.name }}）</span>
              </summary>
              <div class="v2-card-body">
                <pre class="v2-code-block">{{
                  safeFallbackDetailsJson || safeContentPreview(result.content)
                }}</pre>
              </div>
            </details>
          </template>

          <div class="v2-msg-meta">
            <span>#{{ message.id }}</span>
          </div>
        </div>
      </div>
    </template>
  </li>
</template>
