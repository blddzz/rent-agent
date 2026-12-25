<script setup lang="ts">
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  BookMarked,
  CheckCircle2,
  ExternalLink,
  Eye,
  FilePlus2,
  FileText,
  Loader2,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  onMounted,
  ref,
  shallowRef,
  useId,
  useTemplateRef,
  watch,
} from 'vue'
import { formatAmount } from '../../listings'
import { useModalDialog } from '../../useModalDialog'
import { formatRelativeTime } from '../../workspaces'
import {
  ALLOWED_DOC_EXTENSIONS,
  DOC_TYPES,
  MAX_DOC_TEXT_LENGTH,
  MAX_DOC_TITLE_LENGTH,
  MAX_QUESTION_LENGTH,
  MAX_REGION_LENGTH,
  MAX_WORKSPACE_DOCUMENTS,
  docTypeLabels,
  formatFileSize,
} from './api'
import {
  createEmptyKnowledgeState,
  createV2KnowledgeController,
  type V2KnowledgePanelState,
} from './controller'
import {
  DEFAULT_NO_MODEL_HINT,
  formatEvidenceDateLabel,
  formatFallbackReason,
  formatRagEngineStatusLabel,
  formatRetrievalBackendNotice,
  formatRetrievalMeta,
  isHighlightedDocumentChunk,
  isQueryResultStale,
  safeEvidenceUrl,
} from './evidence'
import type {
  DocType,
  KnowledgeEvidenceItem,
  KnowledgeIngestMode,
  KnowledgeTab,
} from './types'

const props = defineProps<{
  workspaceId: string
  workspaceName: string
}>()

const emit = defineEmits<{
  close: []
}>()

const titleId = useId()
const searchTabId = useId()
const docsTabId = useId()
const searchPanelId = useId()
const docsPanelId = useId()
const modelHintId = useId()
const uploadTabId = useId()
const pasteTabId = useId()
const uploadPanelId = useId()
const pastePanelId = useId()

const activeTab = ref<KnowledgeTab>('search')
const ingestMode = ref<KnowledgeIngestMode>('upload')
const isDragOver = ref(false)
let dragDepth = 0

const searchTabRef = useTemplateRef<HTMLButtonElement>('search-tab')
const docsTabRef = useTemplateRef<HTMLButtonElement>('docs-tab')
const uploadTabRef = useTemplateRef<HTMLButtonElement>('upload-tab')
const pasteTabRef = useTemplateRef<HTMLButtonElement>('paste-tab')
const fileInputRef = useTemplateRef<HTMLInputElement>('doc-file-input')
const bodyScrollRef = useTemplateRef<HTMLElement>('panel-body')
const highlightedEvidenceId = ref<string | null>(null)
const pendingDocPreviewFocus = ref(false)

const panelState = shallowRef<V2KnowledgePanelState>(
  createEmptyKnowledgeState(),
)

const controller = createV2KnowledgeController({
  onChange: (next) => {
    panelState.value = next
  },
})

const acceptAttr = `${ALLOWED_DOC_EXTENSIONS.join(',')},application/pdf,text/markdown,text/plain`

const activeResult = computed(() =>
  panelState.value.lastMode === 'answer'
    ? panelState.value.answer
    : panelState.value.retrieval,
)

const evidenceList = computed<KnowledgeEvidenceItem[]>(
  () => activeResult.value?.evidence ?? [],
)

const citedIdSet = computed(() => {
  const assessment = panelState.value.answerAssessment
  if (!assessment) return new Set<string>()
  return new Set(assessment.verifiedCitations.map((item) => item.id))
})

const ragEngineStatus = computed(() =>
  formatRagEngineStatusLabel(panelState.value.status?.rag_engine),
)

const retrievalMetaChips = computed(() => {
  const current = activeResult.value
  if (!current) return []
  return formatRetrievalMeta({
    retrieval_mode: current.retrieval_mode,
    embedding_backend: current.embedding_backend,
    reranked: current.reranked,
    configured_provider: panelState.value.resultEngine?.configured_provider,
    fallback_reason: panelState.value.resultEngine?.fallback_reason,
  })
})

const retrievalBackendNotice = computed(() => {
  const current = activeResult.value
  if (!current) return ''
  return formatRetrievalBackendNotice(
    current.embedding_backend,
    panelState.value.resultEngine?.configured_provider,
    panelState.value.resultEngine?.fallback_reason,
  )
})

const fallbackReasonText = computed(() =>
  formatFallbackReason(
    panelState.value.status?.rag_engine.fallback_reason ?? null,
  ),
)

const isResultStale = computed(() =>
  isQueryResultStale(panelState.value.queryDraft, activeResult.value),
)

const canSearch = computed(
  () =>
    Boolean(props.workspaceId.trim()) &&
    !panelState.value.queryLoading &&
    panelState.value.queryDraft.question.trim().length > 0,
)

const canAnswer = computed(
  () =>
    canSearch.value &&
    panelState.value.synthesisAvailable === true &&
    !panelState.value.queryLoading,
)

const synthesisDisabledHint = computed(() => {
  if (!props.workspaceId.trim()) return '请先选择工作区。'
  if (panelState.value.synthesisAvailable === false) {
    return panelState.value.modelConfigHint || DEFAULT_NO_MODEL_HINT
  }
  if (panelState.value.synthesisAvailable === null) {
    return panelState.value.statusError
      ? `暂无法确认模型状态：${panelState.value.statusError}；仍可使用“检索证据”查阅法规与文档。`
      : '正在核对模型配置状态；确认可用后才可点击综合回答，仍可先使用“检索证据”。'
  }
  return '点击“综合回答”时，所选证据片段会发送至对话模型服务；“检索证据”不调用对话模型。'
})

function resetLocalUi() {
  activeTab.value = 'search'
  ingestMode.value = 'upload'
  isDragOver.value = false
  dragDepth = 0
  highlightedEvidenceId.value = null
  pendingDocPreviewFocus.value = false
}

function handleDismiss() {
  resetLocalUi()
  controller.unbind()
  emit('close')
}

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  handleDismiss,
  () => true,
)

onMounted(() => {
  void controller.bindWorkspace(props.workspaceId)
})

watch(
  () => props.workspaceId,
  (nextId, prevId) => {
    if (nextId === prevId) return
    resetLocalUi()
    void controller.bindWorkspace(nextId)
  },
)

onBeforeUnmount(() => {
  controller.dispose()
})

function handleMainTabKeydown(event: KeyboardEvent) {
  let target: KnowledgeTab | null = null
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    target = activeTab.value === 'search' ? 'documents' : 'search'
  } else if (event.key === 'Home') {
    target = 'search'
  } else if (event.key === 'End') {
    target = 'documents'
  }
  if (!target) return
  event.preventDefault()
  activeTab.value = target
  void nextTick(() => {
    if (target === 'search') searchTabRef.value?.focus()
    else docsTabRef.value?.focus()
  })
}

function handleIngestTabKeydown(event: KeyboardEvent) {
  let target: KnowledgeIngestMode | null = null
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    target = ingestMode.value === 'upload' ? 'text' : 'upload'
  } else if (event.key === 'Home') {
    target = 'upload'
  } else if (event.key === 'End') {
    target = 'text'
  }
  if (!target) return
  event.preventDefault()
  ingestMode.value = target
  void nextTick(() => {
    if (target === 'upload') uploadTabRef.value?.focus()
    else pasteTabRef.value?.focus()
  })
}

function evidenceDomId(id: string): string {
  return `v2-kb-ev-${id.replace(/[^a-zA-Z0-9_-]/g, '_')}`
}

async function jumpToEvidence(evidenceId: string) {
  highlightedEvidenceId.value = evidenceId
  await nextTick()
  const target = bodyScrollRef.value?.querySelector<HTMLElement>(
    `[data-evidence-id="${CSS.escape(evidenceId)}"]`,
  )
  if (target) {
    target.scrollIntoView({ behavior: 'smooth', block: 'center' })
    target.focus({ preventScroll: true })
  }
}

async function openEvidenceDocumentPreview(item: KnowledgeEvidenceItem) {
  if (!item.document_id) return
  activeTab.value = 'documents'
  pendingDocPreviewFocus.value = true
  const loaded = await controller.openDocumentPreview(
    item.document_id,
    item.article,
  )
  if (!loaded || !pendingDocPreviewFocus.value) return
  await nextTick()
  const root = bodyScrollRef.value
  const chunk = root?.querySelector<HTMLElement>(
    '.v2-kb-chunk-card.is-highlighted',
  )
  if (chunk) {
    chunk.scrollIntoView({ behavior: 'smooth', block: 'center' })
    chunk.focus({ preventScroll: true })
  } else {
    root
      ?.querySelector<HTMLElement>('.v2-kb-preview-card')
      ?.focus({ preventScroll: true })
  }
  pendingDocPreviewFocus.value = false
}

async function handleOpenDocPreview(docId: string) {
  const loaded = await controller.openDocumentPreview(docId, null)
  if (!loaded) return
  await nextTick()
  bodyScrollRef.value
    ?.querySelector<HTMLElement>('.v2-kb-preview-card')
    ?.focus({ preventScroll: true })
}

async function handleSearchSubmit() {
  highlightedEvidenceId.value = null
  await controller.runSearch()
}

async function handleAnswerClick() {
  highlightedEvidenceId.value = null
  await controller.runAnswer()
}

function openFilePicker() {
  if (panelState.value.uploading) return
  fileInputRef.value?.click()
}

function handleFileInputChange(event: Event) {
  const target = event.target as HTMLInputElement | null
  const file = target?.files?.[0] ?? null
  if (target) target.value = ''
  controller.selectUploadFile(file)
}

function hasDraggedFiles(event: DragEvent): boolean {
  return Array.from(event.dataTransfer?.types ?? []).includes('Files')
}

function handleDragEnter(event: DragEvent) {
  if (!hasDraggedFiles(event) || panelState.value.uploading) return
  event.preventDefault()
  dragDepth += 1
  isDragOver.value = true
}

function handleDragOver(event: DragEvent) {
  if (!hasDraggedFiles(event) || panelState.value.uploading) return
  event.preventDefault()
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
}

function handleDragLeave(event: DragEvent) {
  if (!hasDraggedFiles(event) && dragDepth === 0) return
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) isDragOver.value = false
}

function handleDrop(event: DragEvent) {
  event.preventDefault()
  dragDepth = 0
  isDragOver.value = false
  if (panelState.value.uploading) return
  const file = event.dataTransfer?.files?.[0] ?? null
  controller.selectUploadFile(file)
}

async function requestDeleteWithFocus(docId: string) {
  controller.requestDeleteDocument(docId)
  await nextTick()
  bodyScrollRef.value
    ?.querySelector<HTMLButtonElement>(
      `[data-cancel-delete="${CSS.escape(docId)}"]`,
    )
    ?.focus()
}

function onQuestionInput(event: Event) {
  const target = event.target as HTMLTextAreaElement
  controller.setQueryDraft({ question: target.value })
}

function onRegionInput(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setQueryDraft({ region: target.value })
}

function onAsOfInput(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setQueryDraft({ as_of: target.value })
}

function onHybridChange(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setQueryDraft({ hybrid: target.checked })
}

function onRerankChange(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setQueryDraft({ use_rerank: target.checked })
}

function onUploadTitleInput(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setUploadTitle(target.value)
}

function onPasteTitleInput(event: Event) {
  const target = event.target as HTMLInputElement
  controller.setPasteDraft({ title: target.value })
}

function onPasteContentInput(event: Event) {
  const target = event.target as HTMLTextAreaElement
  controller.setPasteDraft({ content: target.value })
}

function setPasteDocType(kind: DocType) {
  controller.setPasteDraft({ doc_type: kind })
}
</script>

<template>
  <dialog
    ref="dialog"
    class="v2-kb-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <div class="v2-kb-shell">
      <header class="v2-kb-header">
        <div class="v2-kb-heading">
          <div class="v2-kb-title-row">
            <BookMarked :size="18" class="v2-kb-head-icon" aria-hidden="true" />
            <h2 :id="titleId" class="v2-kb-title">法规与工作区文档</h2>
            <span class="v2-kb-ws-pill" :title="workspaceName">
              {{ workspaceName || '未命名工作区' }}
            </span>
          </div>
          <div class="v2-kb-status-strip">
            <span v-if="panelState.status" class="v2-kb-chip">
              法规语料 {{ panelState.status.source_count }} 份 ·
              {{ panelState.status.passage_count }} 条
            </span>
            <span
              v-if="panelState.status"
              class="v2-kb-chip"
              :class="{
                'is-warning': ragEngineStatus.tone === 'warning',
                'is-accent': ragEngineStatus.tone === 'accent',
              }"
            >
              {{ ragEngineStatus.label }}
            </span>
            <span
              class="v2-kb-chip"
              :class="{
                'is-success': panelState.synthesisAvailable === true,
                'is-warning': panelState.synthesisAvailable === false,
              }"
            >
              {{
                panelState.synthesisAvailable === true
                  ? '对话模型已就绪'
                  : panelState.synthesisAvailable === false
                    ? '未配置对话模型'
                    : '模型状态待确认'
              }}
            </span>
            <span
              v-if="panelState.statusLoading"
              class="v2-kb-status-inline"
              role="status"
            >
              <Loader2 :size="12" class="v2-kb-spin" aria-hidden="true" />
              正在检查状态
            </span>
          </div>
        </div>

        <button
          type="button"
          class="v2-kb-icon-btn"
          aria-label="关闭知识与文档面板"
          autofocus
          @click="close"
        >
          <X :size="18" aria-hidden="true" />
        </button>
      </header>

      <div
        v-if="panelState.status && ragEngineStatus.tone !== 'neutral'"
        class="v2-kb-banner"
        :class="ragEngineStatus.tone === 'warning' ? 'is-warning' : 'is-accent'"
        role="note"
      >
        <AlertTriangle :size="15" aria-hidden="true" />
        <div class="v2-kb-banner-copy">
          <span>{{ ragEngineStatus.note }}</span>
        </div>
      </div>

      <div
        v-if="panelState.synthesisAvailable === false"
        class="v2-kb-banner is-warning"
        role="note"
      >
        <AlertTriangle :size="15" aria-hidden="true" />
        <div class="v2-kb-banner-copy">
          <strong>当前未配置对话模型，综合回答不可用</strong>
          <span>
            {{ panelState.modelConfigHint || DEFAULT_NO_MODEL_HINT }}
          </span>
        </div>
      </div>
      <div
        v-else-if="panelState.statusError"
        class="v2-kb-banner is-error"
        role="alert"
      >
        <AlertCircle :size="15" aria-hidden="true" />
        <div class="v2-kb-banner-copy">
          <strong>状态读取失败</strong>
          <span>{{ panelState.statusError }}</span>
        </div>
        <button
          type="button"
          class="v2-kb-btn-secondary v2-kb-btn-sm"
          :disabled="panelState.statusLoading"
          @click="controller.loadStatus()"
        >
          <RotateCcw :size="13" aria-hidden="true" />
          重试
        </button>
      </div>

      <nav class="v2-kb-tabs" role="tablist" aria-label="知识面板视图">
        <button
          :id="searchTabId"
          ref="search-tab"
          type="button"
          role="tab"
          class="v2-kb-tab"
          :aria-selected="activeTab === 'search'"
          :aria-controls="searchPanelId"
          :tabindex="activeTab === 'search' ? 0 : -1"
          @click="activeTab = 'search'"
          @keydown="handleMainTabKeydown"
        >
          <Search :size="14" aria-hidden="true" />
          <span>法规与文档检索</span>
        </button>
        <button
          :id="docsTabId"
          ref="docs-tab"
          type="button"
          role="tab"
          class="v2-kb-tab"
          :aria-selected="activeTab === 'documents'"
          :aria-controls="docsPanelId"
          :tabindex="activeTab === 'documents' ? 0 : -1"
          @click="activeTab = 'documents'"
          @keydown="handleMainTabKeydown"
        >
          <FileText :size="14" aria-hidden="true" />
          <span>工作区文档</span>
          <span v-if="panelState.documents.length" class="v2-kb-tab-count">
            {{ panelState.documents.length }}
          </span>
        </button>
      </nav>

      <div ref="panel-body" class="v2-kb-body">
        <!-- Tab 1: Retrieval & Explicit Answer -->
        <section
          v-show="activeTab === 'search'"
          :id="searchPanelId"
          role="tabpanel"
          :aria-labelledby="searchTabId"
          class="v2-kb-section"
        >
          <form class="v2-kb-search-form" @submit.prevent="handleSearchSubmit">
            <label class="v2-kb-field">
              <span class="v2-kb-label">检索或核对问题</span>
              <textarea
                :value="panelState.queryDraft.question"
                rows="3"
                :maxlength="MAX_QUESTION_LENGTH"
                class="v2-kb-textarea"
                placeholder="例如：押金最多收几个月？合同里的提前退租违约金怎么算？"
                :disabled="panelState.queryLoading"
                @input="onQuestionInput"
              />
            </label>

            <div class="v2-kb-filter-row">
              <label class="v2-kb-field">
                <span class="v2-kb-label">适用地区（可选）</span>
                <input
                  :value="panelState.queryDraft.region"
                  type="text"
                  :maxlength="MAX_REGION_LENGTH"
                  class="v2-kb-input"
                  placeholder="留空默认按工作区城市匹配"
                  :disabled="panelState.queryLoading"
                  @input="onRegionInput"
                />
              </label>
              <label class="v2-kb-field">
                <span class="v2-kb-label">生效基准日（可选）</span>
                <input
                  :value="panelState.queryDraft.as_of"
                  type="date"
                  class="v2-kb-input"
                  :disabled="panelState.queryLoading"
                  @input="onAsOfInput"
                />
              </label>
            </div>

            <details class="v2-kb-options">
              <summary>检索选项</summary>
              <div class="v2-kb-option-checks">
                <label class="v2-kb-check">
                  <input
                    type="checkbox"
                    :checked="panelState.queryDraft.hybrid"
                    :disabled="panelState.queryLoading"
                    @change="onHybridChange"
                  />
                  <span>混合检索（向量 + 关键词）</span>
                </label>
                <label class="v2-kb-check">
                  <input
                    type="checkbox"
                    :checked="panelState.queryDraft.use_rerank"
                    :disabled="panelState.queryLoading"
                    @change="onRerankChange"
                  />
                  <span>启用重排序（服务端启用时发送候选片段）</span>
                </label>
                <p v-if="fallbackReasonText" class="v2-kb-muted-note">
                  {{ fallbackReasonText }}
                </p>
              </div>
            </details>

            <div class="v2-kb-action-bar">
              <button
                type="submit"
                class="v2-kb-btn-primary"
                :disabled="!canSearch"
              >
                <Loader2
                  v-if="
                    panelState.queryLoading &&
                    panelState.queryModeRunning === 'search'
                  "
                  :size="15"
                  class="v2-kb-spin"
                  aria-hidden="true"
                />
                <Search v-else :size="15" aria-hidden="true" />
                <span>检索证据</span>
              </button>

              <button
                type="button"
                class="v2-kb-btn-secondary"
                :disabled="!canAnswer"
                :aria-describedby="modelHintId"
                @click="handleAnswerClick"
              >
                <Loader2
                  v-if="
                    panelState.queryLoading &&
                    panelState.queryModeRunning === 'answer'
                  "
                  :size="15"
                  class="v2-kb-spin"
                  aria-hidden="true"
                />
                <Sparkles v-else :size="15" aria-hidden="true" />
                <span>综合回答</span>
              </button>

              <p :id="modelHintId" class="v2-kb-action-hint">
                {{ synthesisDisabledHint }}
              </p>
            </div>
          </form>

          <p
            v-if="panelState.queryError"
            class="v2-kb-feedback is-error"
            role="alert"
          >
            <AlertCircle :size="15" aria-hidden="true" />
            <span>{{ panelState.queryError }}</span>
          </p>

          <div
            v-if="panelState.queryLoading"
            class="v2-kb-loading-state"
            role="status"
          >
            <Loader2 :size="17" class="v2-kb-spin" aria-hidden="true" />
            <span>
              {{
                panelState.queryModeRunning === 'answer'
                  ? '正在检索证据并生成综合回答…'
                  : '正在检索租房法规与当前工作区文档…'
              }}
            </span>
          </div>

          <template v-else-if="activeResult">
            <div class="v2-kb-result-head">
              <div class="v2-kb-result-badges">
                <span
                  class="v2-kb-mode-badge"
                  :class="
                    panelState.lastMode === 'answer'
                      ? 'is-answer'
                      : 'is-retrieval'
                  "
                >
                  {{
                    panelState.lastMode === 'answer'
                      ? '综合回答（用户显式触发）'
                      : '仅检索证据（未调用对话模型）'
                  }}
                </span>
                <span class="v2-kb-chip">
                  地区：{{ activeResult.region || '全国/默认' }}
                </span>
                <span class="v2-kb-chip">
                  基准日：{{ activeResult.as_of }}
                </span>
                <span
                  v-for="chip in retrievalMetaChips"
                  :key="chip"
                  class="v2-kb-chip"
                >
                  {{ chip }}
                </span>
              </div>
              <p
                v-if="retrievalBackendNotice"
                class="v2-kb-stale-note"
                role="note"
              >
                {{ retrievalBackendNotice }}
              </p>
              <p v-if="isResultStale" class="v2-kb-stale-note" role="note">
                查询条件已修改，以下仍为上一次“{{
                  activeResult.query
                }}”的结果，重新检索后更新。
              </p>
            </div>

            <!-- Answer Card (explicit mode only) -->
            <article
              v-if="
                panelState.lastMode === 'answer' && panelState.answerAssessment
              "
              class="v2-kb-answer-card"
              :class="`is-${panelState.answerAssessment.mode}`"
              :role="
                panelState.answerAssessment.mode === 'verified'
                  ? 'region'
                  : 'note'
              "
              aria-label="综合回答结果"
            >
              <header class="v2-kb-answer-head">
                <ShieldCheck
                  v-if="panelState.answerAssessment.mode === 'verified'"
                  :size="16"
                  aria-hidden="true"
                />
                <AlertTriangle v-else :size="16" aria-hidden="true" />
                <strong>{{ panelState.answerAssessment.title }}</strong>
              </header>

              <p
                v-if="panelState.answerAssessment.notice"
                class="v2-kb-answer-notice"
              >
                {{ panelState.answerAssessment.notice }}
              </p>

              <p
                v-if="
                  panelState.answerAssessment.mode === 'verified' &&
                  panelState.answerAssessment.answerText
                "
                class="v2-kb-answer-text"
              >
                {{ panelState.answerAssessment.answerText }}
              </p>

              <div
                v-if="panelState.answerAssessment.verifiedCitations.length > 0"
                class="v2-kb-citations"
              >
                <span class="v2-kb-citations-label">可核对引用：</span>
                <div class="v2-kb-citation-list">
                  <button
                    v-for="(cite, idx) in panelState.answerAssessment
                      .verifiedCitations"
                    :key="cite.id"
                    type="button"
                    class="v2-kb-citation-chip"
                    @click="jumpToEvidence(cite.id)"
                  >
                    <span class="v2-kb-citation-num">[{{ idx + 1 }}]</span>
                    <span>《{{ cite.title }}》· {{ cite.article }}</span>
                  </button>
                </div>
              </div>
            </article>

            <!-- Evidence List -->
            <div class="v2-kb-evidence-section">
              <div class="v2-kb-subhead">
                <h3>证据片段（{{ evidenceList.length }} 条）</h3>
                <span class="v2-kb-muted-note">
                  区分官方规定与工作区文档，引用以原文片段为准
                </span>
              </div>

              <div
                v-if="evidenceList.length === 0"
                class="v2-kb-empty-box"
                role="status"
              >
                <BookMarked :size="18" aria-hidden="true" />
                <p>未检索到相关证据片段</p>
                <span>
                  可尝试缩短问题关键词、留空地区扩大至全国，或在“工作区文档”中补充上传合同与笔记。
                </span>
              </div>

              <ol v-else class="v2-kb-evidence-list" role="list">
                <li
                  v-for="item in evidenceList"
                  :id="evidenceDomId(item.id)"
                  :key="item.id"
                  tabindex="-1"
                  class="v2-kb-evidence-card"
                  :class="{
                    'is-cited': citedIdSet.has(item.id),
                    'is-highlighted': highlightedEvidenceId === item.id,
                  }"
                  :data-evidence-id="item.id"
                >
                  <header class="v2-kb-evidence-head">
                    <div class="v2-kb-evidence-badges">
                      <span
                        class="v2-kb-source-badge"
                        :class="
                          item.source_kind === 'official'
                            ? 'is-official'
                            : 'is-doc'
                        "
                      >
                        {{ item.source_label }}
                      </span>
                      <span
                        v-if="citedIdSet.has(item.id)"
                        class="v2-kb-chip is-success"
                      >
                        回答已引用
                      </span>
                      <span v-if="item.scope" class="v2-kb-chip">
                        {{ item.scope }}
                      </span>
                    </div>
                    <code class="v2-kb-evidence-id">{{ item.id }}</code>
                  </header>

                  <h4 class="v2-kb-evidence-title">
                    《{{ item.title }}》
                    <span class="v2-kb-evidence-article">{{
                      item.article
                    }}</span>
                  </h4>

                  <p class="v2-kb-evidence-meta">
                    <span>地区：{{ item.region }}</span>
                    <span aria-hidden="true">·</span>
                    <span>{{ formatEvidenceDateLabel(item) }}</span>
                  </p>

                  <p class="v2-kb-evidence-text">{{ item.text }}</p>

                  <footer class="v2-kb-evidence-actions">
                    <button
                      v-if="
                        item.source_kind === 'workspace_doc' && item.document_id
                      "
                      type="button"
                      class="v2-kb-link-btn"
                      @click="openEvidenceDocumentPreview(item)"
                    >
                      <Eye :size="13" aria-hidden="true" />
                      <span>预览原文切片</span>
                    </button>
                    <a
                      v-if="safeEvidenceUrl(item)"
                      :href="safeEvidenceUrl(item)!"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="v2-kb-link-btn"
                    >
                      <span>查看官方来源</span>
                      <ExternalLink :size="13" aria-hidden="true" />
                    </a>
                  </footer>
                </li>
              </ol>
            </div>
          </template>

          <div v-else class="v2-kb-empty-box">
            <Search :size="18" aria-hidden="true" />
            <p>输入问题后点击“检索证据”</p>
            <span>
              打开面板不会自动调用对话模型；无模型时也可检索法规库与当前工作区文档。
            </span>
          </div>
        </section>

        <!-- Tab 2: Workspace Documents -->
        <section
          v-show="activeTab === 'documents'"
          :id="docsPanelId"
          role="tabpanel"
          :aria-labelledby="docsTabId"
          class="v2-kb-section"
        >
          <div class="v2-kb-ingest-card">
            <div
              class="v2-kb-subtabs"
              role="tablist"
              aria-label="工作区文档导入方式"
            >
              <button
                :id="uploadTabId"
                ref="upload-tab"
                type="button"
                role="tab"
                class="v2-kb-subtab"
                :aria-selected="ingestMode === 'upload'"
                :aria-controls="uploadPanelId"
                :tabindex="ingestMode === 'upload' ? 0 : -1"
                @click="ingestMode = 'upload'"
                @keydown="handleIngestTabKeydown"
              >
                <Upload :size="13" aria-hidden="true" />
                <span>上传文件</span>
              </button>
              <button
                :id="pasteTabId"
                ref="paste-tab"
                type="button"
                role="tab"
                class="v2-kb-subtab"
                :aria-selected="ingestMode === 'text'"
                :aria-controls="pastePanelId"
                :tabindex="ingestMode === 'text' ? 0 : -1"
                @click="ingestMode = 'text'"
                @keydown="handleIngestTabKeydown"
              >
                <FilePlus2 :size="13" aria-hidden="true" />
                <span>粘贴文本</span>
              </button>
            </div>

            <!-- Upload -->
            <form
              v-show="ingestMode === 'upload'"
              :id="uploadPanelId"
              role="tabpanel"
              :aria-labelledby="uploadTabId"
              class="v2-kb-doc-form"
              @submit.prevent="controller.submitUploadDocument()"
            >
              <input
                ref="doc-file-input"
                type="file"
                :accept="acceptAttr"
                class="v2-kb-visually-hidden"
                :disabled="panelState.uploading"
                @change="handleFileInputChange"
              />

              <div
                class="v2-kb-dropzone"
                :class="{
                  'is-drag-over': isDragOver,
                  'has-file': panelState.uploadDraft.file !== null,
                }"
                role="button"
                tabindex="0"
                :aria-disabled="panelState.uploading ? 'true' : undefined"
                @click="openFilePicker"
                @keydown.enter.prevent="openFilePicker"
                @keydown.space.prevent="openFilePicker"
                @dragenter="handleDragEnter"
                @dragover="handleDragOver"
                @dragleave="handleDragLeave"
                @drop="handleDrop"
              >
                <template v-if="panelState.uploadDraft.file">
                  <div class="v2-kb-picked-file">
                    <FileText :size="16" aria-hidden="true" />
                    <div class="v2-kb-picked-copy">
                      <strong>{{ panelState.uploadDraft.file.name }}</strong>
                      <span>
                        {{ formatFileSize(panelState.uploadDraft.file.size) }} ·
                        点击可更换
                      </span>
                    </div>
                    <button
                      type="button"
                      class="v2-kb-icon-btn"
                      aria-label="移除已选文件"
                      @click.stop="controller.selectUploadFile(null)"
                    >
                      <X :size="14" aria-hidden="true" />
                    </button>
                  </div>
                </template>
                <template v-else>
                  <Upload :size="17" aria-hidden="true" />
                  <strong>点击选择或拖入文档</strong>
                  <span>支持 PDF / MD / TXT · 单文件 ≤ 5 MB</span>
                </template>
              </div>

              <div class="v2-kb-filter-row">
                <label class="v2-kb-field">
                  <span class="v2-kb-label">自定义标题（可选）</span>
                  <input
                    :value="panelState.uploadDraft.title"
                    type="text"
                    :maxlength="MAX_DOC_TITLE_LENGTH"
                    class="v2-kb-input"
                    placeholder="留空默认使用文件名"
                    :disabled="panelState.uploading"
                    @input="onUploadTitleInput"
                  />
                </label>

                <div class="v2-kb-field">
                  <span class="v2-kb-label">文档类型</span>
                  <div
                    class="v2-kb-type-group"
                    role="group"
                    aria-label="上传文档类型"
                  >
                    <button
                      v-for="kind in DOC_TYPES"
                      :key="kind"
                      type="button"
                      class="v2-kb-type-pill"
                      :aria-pressed="panelState.uploadDraft.doc_type === kind"
                      :disabled="panelState.uploading"
                      @click="controller.setUploadType(kind)"
                    >
                      {{ docTypeLabels[kind] }}
                    </button>
                  </div>
                </div>
              </div>

              <div class="v2-kb-action-bar">
                <button
                  type="submit"
                  class="v2-kb-btn-primary"
                  :disabled="
                    panelState.uploading || !panelState.uploadDraft.file
                  "
                >
                  <Loader2
                    v-if="panelState.uploading"
                    :size="15"
                    class="v2-kb-spin"
                    aria-hidden="true"
                  />
                  <Upload v-else :size="15" aria-hidden="true" />
                  <span>
                    {{ panelState.uploading ? '正在解析切片…' : '上传并导入' }}
                  </span>
                </button>
              </div>
            </form>

            <!-- Paste Text -->
            <form
              v-show="ingestMode === 'text'"
              :id="pastePanelId"
              role="tabpanel"
              :aria-labelledby="pasteTabId"
              class="v2-kb-doc-form"
              @submit.prevent="controller.submitPasteDocument()"
            >
              <label class="v2-kb-field">
                <span class="v2-kb-label">文档标题</span>
                <input
                  :value="panelState.pasteDraft.title"
                  type="text"
                  :maxlength="MAX_DOC_TITLE_LENGTH"
                  required
                  class="v2-kb-input"
                  placeholder="例如：滨江公寓租赁补充协议"
                  :disabled="panelState.pasting"
                  @input="onPasteTitleInput"
                />
              </label>

              <div class="v2-kb-field">
                <span class="v2-kb-label">文档类型</span>
                <div
                  class="v2-kb-type-group"
                  role="group"
                  aria-label="粘贴文档类型"
                >
                  <button
                    v-for="kind in DOC_TYPES"
                    :key="kind"
                    type="button"
                    class="v2-kb-type-pill"
                    :aria-pressed="panelState.pasteDraft.doc_type === kind"
                    :disabled="panelState.pasting"
                    @click="setPasteDocType(kind)"
                  >
                    {{ docTypeLabels[kind] }}
                  </button>
                </div>
              </div>

              <label class="v2-kb-field">
                <span class="v2-kb-label">粘贴合同条款或看房笔记</span>
                <textarea
                  :value="panelState.pasteDraft.content"
                  rows="5"
                  :maxlength="MAX_DOC_TEXT_LENGTH"
                  required
                  class="v2-kb-textarea"
                  placeholder="粘贴押金退还、提前退租违约金、水电物业约定或看房记录…"
                  :disabled="panelState.pasting"
                  @input="onPasteContentInput"
                />
              </label>

              <div class="v2-kb-action-bar">
                <button
                  type="submit"
                  class="v2-kb-btn-primary"
                  :disabled="
                    panelState.pasting ||
                    !panelState.pasteDraft.title.trim() ||
                    !panelState.pasteDraft.content.trim()
                  "
                >
                  <Loader2
                    v-if="panelState.pasting"
                    :size="15"
                    class="v2-kb-spin"
                    aria-hidden="true"
                  />
                  <FilePlus2 v-else :size="15" aria-hidden="true" />
                  <span>
                    {{ panelState.pasting ? '正在切片导入…' : '导入文本' }}
                  </span>
                </button>
              </div>
            </form>

            <p
              v-if="panelState.docFormError"
              class="v2-kb-feedback is-error"
              role="alert"
            >
              <AlertCircle :size="14" aria-hidden="true" />
              <span>{{ panelState.docFormError }}</span>
            </p>
            <p
              v-else-if="panelState.docStatusMessage"
              class="v2-kb-feedback is-success"
              role="status"
            >
              <CheckCircle2 :size="14" aria-hidden="true" />
              <span>{{ panelState.docStatusMessage }}</span>
            </p>
          </div>

          <!-- Inline Chunk Preview -->
          <article
            v-if="panelState.previewDocId"
            class="v2-kb-preview-card"
            tabindex="-1"
            aria-label="文档切片预览"
          >
            <header class="v2-kb-preview-head">
              <div class="v2-kb-preview-copy">
                <div class="v2-kb-evidence-badges">
                  <span
                    v-if="panelState.previewDoc"
                    class="v2-kb-source-badge is-doc"
                  >
                    {{ docTypeLabels[panelState.previewDoc.doc_type] }}
                  </span>
                  <span v-if="panelState.previewDoc" class="v2-kb-chip">
                    {{ panelState.previewDoc.chunk_count }} 切片 ·
                    {{ formatAmount(panelState.previewDoc.char_count) }} 字
                  </span>
                  <span
                    v-if="panelState.previewHighlightSection"
                    class="v2-kb-chip is-success"
                  >
                    定位段落：{{ panelState.previewHighlightSection }}
                  </span>
                </div>
                <h3>
                  {{ panelState.previewDoc?.title ?? '文档切片预览' }}
                </h3>
                <p v-if="panelState.previewDoc" class="v2-kb-muted-note">
                  {{ panelState.previewDoc.filename }}
                  <span
                    v-if="formatRelativeTime(panelState.previewDoc.created_at)"
                  >
                    · 导入于
                    {{ formatRelativeTime(panelState.previewDoc.created_at) }}
                  </span>
                </p>
              </div>
              <button
                type="button"
                class="v2-kb-btn-secondary v2-kb-btn-sm"
                @click="controller.closeDocumentPreview()"
              >
                <ArrowLeft :size="13" aria-hidden="true" />
                <span>收起预览</span>
              </button>
            </header>

            <div
              v-if="panelState.previewLoading"
              class="v2-kb-loading-state"
              role="status"
            >
              <Loader2 :size="16" class="v2-kb-spin" aria-hidden="true" />
              <span>正在读取切片内容…</span>
            </div>

            <div
              v-else-if="panelState.previewError"
              class="v2-kb-feedback is-error"
              role="alert"
            >
              <AlertCircle :size="14" aria-hidden="true" />
              <span>{{ panelState.previewError }}</span>
              <button
                type="button"
                class="v2-kb-btn-secondary v2-kb-btn-sm"
                @click="
                  controller.openDocumentPreview(
                    panelState.previewDocId,
                    panelState.previewHighlightSection,
                  )
                "
              >
                <RotateCcw :size="12" aria-hidden="true" />
                重试
              </button>
            </div>

            <p
              v-else-if="
                !panelState.previewDoc || !panelState.previewDoc.chunks.length
              "
              class="v2-kb-muted-note"
            >
              该文档暂无可预览的切片内容。
            </p>

            <ol v-else class="v2-kb-chunk-list" role="list">
              <li
                v-for="chunk in panelState.previewDoc.chunks"
                :key="chunk.id"
                tabindex="-1"
                class="v2-kb-chunk-card"
                :class="{
                  'is-highlighted': isHighlightedDocumentChunk(
                    chunk,
                    panelState.previewHighlightSection,
                  ),
                }"
              >
                <header class="v2-kb-chunk-head">
                  <span class="v2-kb-chip">#{{ chunk.chunk_index + 1 }}</span>
                  <strong>
                    {{
                      chunk.section_label || `第 ${chunk.chunk_index + 1} 段`
                    }}
                  </strong>
                  <span
                    v-if="
                      isHighlightedDocumentChunk(
                        chunk,
                        panelState.previewHighlightSection,
                      )
                    "
                    class="v2-kb-chip is-success"
                  >
                    引用段落
                  </span>
                </header>
                <p class="v2-kb-evidence-text">{{ chunk.text }}</p>
              </li>
            </ol>
          </article>

          <!-- Document List -->
          <div class="v2-kb-doc-list-section">
            <div class="v2-kb-subhead">
              <h3>当前工作区文档</h3>
              <span class="v2-kb-muted-note">
                {{ panelState.documents.length }} /
                {{ MAX_WORKSPACE_DOCUMENTS }} 份
              </span>
            </div>

            <div
              v-if="panelState.docsLoading && !panelState.documents.length"
              class="v2-kb-loading-state"
              role="status"
            >
              <Loader2 :size="16" class="v2-kb-spin" aria-hidden="true" />
              <span>正在加载工作区文档…</span>
            </div>

            <div
              v-else-if="panelState.docsError && !panelState.documents.length"
              class="v2-kb-feedback is-error"
              role="alert"
            >
              <AlertCircle :size="14" aria-hidden="true" />
              <span>{{ panelState.docsError }}</span>
              <button
                type="button"
                class="v2-kb-btn-secondary v2-kb-btn-sm"
                @click="controller.loadDocuments()"
              >
                <RotateCcw :size="12" aria-hidden="true" />
                重新加载
              </button>
            </div>

            <ul
              v-else-if="panelState.documents.length"
              class="v2-kb-doc-list"
              role="list"
            >
              <li
                v-for="doc in panelState.documents"
                :key="doc.id"
                class="v2-kb-doc-card"
                :class="{
                  'is-previewing': panelState.previewDocId === doc.id,
                  'is-deleting': panelState.deletingDocId === doc.id,
                }"
              >
                <div class="v2-kb-doc-card-main">
                  <div class="v2-kb-evidence-badges">
                    <span class="v2-kb-source-badge is-doc">
                      {{ docTypeLabels[doc.doc_type] }}
                    </span>
                    <span class="v2-kb-muted-note">
                      {{ doc.chunk_count }} 切片 ·
                      {{ formatAmount(doc.char_count) }} 字
                    </span>
                    <span
                      v-if="formatRelativeTime(doc.created_at)"
                      class="v2-kb-muted-note"
                    >
                      · {{ formatRelativeTime(doc.created_at) }}
                    </span>
                  </div>
                  <p class="v2-kb-doc-title" :title="doc.title">
                    {{ doc.title }}
                  </p>
                </div>

                <div
                  v-if="panelState.deletingDocId === doc.id"
                  class="v2-kb-delete-confirm"
                  role="alert"
                >
                  <span>确认删除《{{ doc.title }}》？</span>
                  <div class="v2-kb-delete-actions">
                    <button
                      type="button"
                      class="v2-kb-btn-danger"
                      :disabled="panelState.deleteBusy"
                      @click="controller.confirmDeleteDocument(doc.id)"
                    >
                      {{ panelState.deleteBusy ? '删除中…' : '确认删除' }}
                    </button>
                    <button
                      type="button"
                      class="v2-kb-btn-secondary v2-kb-btn-sm"
                      :data-cancel-delete="doc.id"
                      :disabled="panelState.deleteBusy"
                      @click="controller.cancelDeleteDocument()"
                    >
                      取消
                    </button>
                  </div>
                </div>

                <div v-else class="v2-kb-doc-actions">
                  <button
                    type="button"
                    class="v2-kb-btn-secondary v2-kb-btn-sm"
                    @click="handleOpenDocPreview(doc.id)"
                  >
                    <Eye :size="13" aria-hidden="true" />
                    <span>预览切片</span>
                  </button>
                  <button
                    type="button"
                    class="v2-kb-btn-ghost-danger v2-kb-btn-sm"
                    :aria-label="`删除文档 ${doc.title}`"
                    @click="requestDeleteWithFocus(doc.id)"
                  >
                    <Trash2 :size="13" aria-hidden="true" />
                    <span>删除</span>
                  </button>
                </div>
              </li>
            </ul>

            <div v-else class="v2-kb-empty-box">
              <BookMarked :size="18" aria-hidden="true" />
              <p>当前工作区暂无文档</p>
              <span>
                上传或粘贴的合同、避坑攻略与看房笔记仅保存在当前工作区，切换工作区时严格隔离。
              </span>
            </div>
          </div>
        </section>
      </div>

      <footer class="v2-kb-footer">
        <p class="v2-kb-footer-note">
          检索数据来自内置法规语料与当前工作区文档；若启用在线向量或重排序，查询与文档片段可能发送至所配服务商。无运行时演示答案，不自动调用对话模型。
        </p>
        <button type="button" class="v2-kb-btn-secondary" @click="close">
          关闭
        </button>
      </footer>
    </div>
  </dialog>
</template>

<style scoped>
.v2-kb-dialog {
  padding: 0;
  border: 1px solid var(--border);
  border-radius: var(--radius-dialog);
  background: var(--canvas);
  color: var(--ink);
  width: min(920px, calc(100vw - 24px));
  max-width: 920px;
  max-height: min(88dvh, 860px);
  box-shadow: var(--shadow-raised);
  overflow: hidden;
}

.v2-kb-dialog::backdrop {
  background: var(--backdrop);
  backdrop-filter: blur(4px);
}

.v2-kb-shell {
  display: flex;
  flex-direction: column;
  max-height: min(88dvh, 860px);
  min-width: 0;
}

.v2-kb-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 1rem 1.15rem 0.85rem;
  border-bottom: 1px solid var(--border);
  background: var(--canvas);
  flex: none;
}

.v2-kb-heading {
  display: grid;
  gap: 0.45rem;
  min-width: 0;
}

.v2-kb-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.45rem;
  min-width: 0;
}

.v2-kb-head-icon {
  color: var(--secondary);
  flex: none;
}

.v2-kb-title {
  margin: 0;
  font-size: 1.05rem;
  font-weight: 680;
  letter-spacing: -0.015em;
  color: var(--ink);
}

.v2-kb-ws-pill {
  display: inline-flex;
  align-items: center;
  max-width: 16rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  padding: 0.14rem 0.56rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--surface);
  color: var(--secondary);
  font-size: 0.75rem;
  font-weight: 600;
}

.v2-kb-status-strip {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.35rem;
}

.v2-kb-status-inline {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  color: var(--muted);
  font-size: 0.74rem;
}

.v2-kb-chip {
  display: inline-flex;
  align-items: center;
  padding: 0.12rem 0.48rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--surface-subtle);
  color: var(--secondary);
  font-size: 0.72rem;
  font-weight: 560;
  line-height: 1.35;
}

.v2-kb-chip.is-success {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-kb-chip.is-warning {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}

.v2-kb-chip.is-accent {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-kb-banner {
  display: flex;
  align-items: flex-start;
  gap: 0.55rem;
  margin: 0.75rem 1.15rem 0;
  padding: 0.62rem 0.78rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  font-size: 0.82rem;
  line-height: 1.48;
  flex: none;
}

.v2-kb-banner > svg {
  margin-top: 0.16rem;
  flex: none;
}

.v2-kb-banner.is-warning {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}

.v2-kb-banner.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}

.v2-kb-banner.is-accent {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-kb-banner-copy {
  display: grid;
  gap: 0.14rem;
  flex: 1;
  min-width: 0;
}

.v2-kb-tabs {
  display: flex;
  gap: 0.35rem;
  padding: 0.65rem 1.15rem 0;
  border-bottom: 1px solid var(--border);
  flex: none;
}

.v2-kb-tab {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  min-height: 38px;
  padding: 0.4rem 0.82rem;
  border: 0;
  border-bottom: 2px solid transparent;
  border-radius: var(--radius-control) var(--radius-control) 0 0;
  background: transparent;
  color: var(--muted);
  font: inherit;
  font-size: 0.86rem;
  font-weight: 600;
  cursor: pointer;
  transition:
    color var(--transition),
    background var(--transition),
    border-color var(--transition);
}

.v2-kb-tab:hover {
  background: var(--control);
  color: var(--ink);
}

.v2-kb-tab[aria-selected='true'] {
  border-bottom-color: var(--brand);
  color: var(--ink);
}

.v2-kb-tab-count {
  padding: 0.04rem 0.42rem;
  border-radius: var(--radius-pill);
  background: var(--surface);
  color: var(--secondary);
  font-size: 0.72rem;
  font-variant-numeric: tabular-nums;
}

.v2-kb-body {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
  padding: 1rem 1.15rem 1.2rem;
}

.v2-kb-section {
  display: grid;
  gap: 1rem;
  min-width: 0;
}

.v2-kb-search-form,
.v2-kb-doc-form {
  display: grid;
  gap: 0.78rem;
  min-width: 0;
}

.v2-kb-ingest-card {
  display: grid;
  gap: 0.8rem;
  padding: 0.9rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  background: var(--surface-subtle);
}

.v2-kb-subtabs {
  display: inline-flex;
  width: fit-content;
  max-width: 100%;
  padding: 0.2rem;
  gap: 0.2rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--surface);
}

.v2-kb-subtab {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  min-height: 32px;
  padding: 0.25rem 0.7rem;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: var(--secondary);
  font: inherit;
  font-size: 0.82rem;
  font-weight: 580;
  cursor: pointer;
}

.v2-kb-subtab[aria-selected='true'] {
  background: var(--canvas);
  color: var(--ink);
  box-shadow: var(--card-shadow);
}

.v2-kb-filter-row {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
}

.v2-kb-field {
  display: grid;
  gap: 0.34rem;
  min-width: 0;
}

.v2-kb-label {
  color: var(--secondary);
  font-size: 0.8rem;
  font-weight: 600;
}

.v2-kb-input,
.v2-kb-textarea {
  width: 100%;
  min-width: 0;
  padding: 0.56rem 0.72rem;
  border: 1px solid var(--input-border);
  border-radius: var(--radius-control);
  background: var(--canvas);
  color: var(--ink);
  font: inherit;
  font-size: 0.88rem;
  line-height: 1.5;
  transition:
    border-color var(--transition),
    box-shadow var(--transition);
}

.v2-kb-textarea {
  resize: vertical;
  min-height: 82px;
}

.v2-kb-input:focus-visible,
.v2-kb-textarea:focus-visible,
.v2-kb-tab:focus-visible,
.v2-kb-subtab:focus-visible,
.v2-kb-icon-btn:focus-visible,
.v2-kb-btn-primary:focus-visible,
.v2-kb-btn-secondary:focus-visible,
.v2-kb-btn-danger:focus-visible,
.v2-kb-btn-ghost-danger:focus-visible,
.v2-kb-type-pill:focus-visible,
.v2-kb-dropzone:focus-visible,
.v2-kb-citation-chip:focus-visible,
.v2-kb-link-btn:focus-visible,
.v2-kb-evidence-card:focus-visible,
.v2-kb-preview-card:focus-visible,
.v2-kb-chunk-card:focus-visible {
  outline: none;
  box-shadow: var(--focus-shadow);
  border-color: var(--brand-border);
}

.v2-kb-options {
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--surface-subtle);
  padding: 0.1rem 0.75rem;
}

.v2-kb-options > summary {
  cursor: pointer;
  padding: 0.48rem 0;
  color: var(--secondary);
  font-size: 0.8rem;
  font-weight: 600;
}

.v2-kb-option-checks {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem 1.2rem;
  padding: 0 0 0.65rem;
}

.v2-kb-check {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  color: var(--secondary);
  font-size: 0.82rem;
  cursor: pointer;
}

.v2-kb-action-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
}

.v2-kb-action-hint {
  margin: 0;
  flex: 1 1 220px;
  color: var(--muted);
  font-size: 0.78rem;
  line-height: 1.45;
}

.v2-kb-btn-primary,
.v2-kb-btn-secondary,
.v2-kb-btn-danger,
.v2-kb-btn-ghost-danger,
.v2-kb-icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.36rem;
  min-height: 38px;
  padding: 0.42rem 0.88rem;
  border-radius: var(--radius-control);
  font: inherit;
  font-size: 0.85rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  transition:
    background var(--transition),
    border-color var(--transition),
    opacity var(--transition);
}

.v2-kb-btn-sm {
  min-height: 32px;
  padding: 0.24rem 0.64rem;
  font-size: 0.78rem;
}

.v2-kb-btn-primary {
  border: 1px solid transparent;
  background: var(--button-fill);
  color: var(--on-brand);
}

.v2-kb-btn-primary:hover:not(:disabled) {
  background: var(--button-hover);
}

.v2-kb-btn-secondary {
  border: 1px solid var(--border);
  background: var(--canvas);
  color: var(--ink);
}

.v2-kb-btn-secondary:hover:not(:disabled) {
  background: var(--surface);
}

.v2-kb-btn-danger {
  border: 1px solid transparent;
  background: var(--error);
  color: #ffffff;
  min-height: 32px;
  padding: 0.24rem 0.68rem;
  font-size: 0.78rem;
}

.v2-kb-btn-ghost-danger {
  border: 1px solid var(--error-border);
  background: transparent;
  color: var(--error-text);
}

.v2-kb-btn-ghost-danger:hover:not(:disabled) {
  background: var(--error-soft);
}

.v2-kb-icon-btn {
  min-width: 34px;
  min-height: 34px;
  padding: 0;
  border: 1px solid var(--border);
  background: var(--canvas);
  color: var(--secondary);
  flex: none;
}

.v2-kb-icon-btn:hover:not(:disabled) {
  background: var(--surface);
  color: var(--ink);
}

.v2-kb-btn-primary:disabled,
.v2-kb-btn-secondary:disabled,
.v2-kb-btn-danger:disabled,
.v2-kb-btn-ghost-danger:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.v2-kb-feedback {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  margin: 0;
  padding: 0.58rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  font-size: 0.82rem;
  line-height: 1.45;
}

.v2-kb-feedback.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}

.v2-kb-feedback.is-success {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-kb-loading-state {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 1.6rem 1rem;
  border: 1px dashed var(--border);
  border-radius: var(--radius-card);
  color: var(--secondary);
  font-size: 0.85rem;
}

.v2-kb-result-head {
  display: grid;
  gap: 0.42rem;
}

.v2-kb-result-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
}

.v2-kb-mode-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.14rem 0.58rem;
  border-radius: var(--radius-pill);
  font-size: 0.74rem;
  font-weight: 650;
}

.v2-kb-mode-badge.is-retrieval {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
}

.v2-kb-mode-badge.is-answer {
  border: 1px solid var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-kb-stale-note {
  margin: 0;
  color: var(--warning-text);
  font-size: 0.79rem;
}

.v2-kb-answer-card {
  display: grid;
  gap: 0.65rem;
  padding: 0.9rem 1rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  background: var(--surface-subtle);
}

.v2-kb-answer-card.is-verified {
  border-color: var(--success-border);
  background: var(--success-soft);
}

.v2-kb-answer-card.is-model_not_configured,
.v2-kb-answer-card.is-insufficient,
.v2-kb-answer-card.is-no_evidence,
.v2-kb-answer-card.is-unverified {
  border-color: var(--warning-border);
  background: var(--warning-soft);
}

.v2-kb-answer-head {
  display: flex;
  align-items: center;
  gap: 0.42rem;
  color: var(--ink);
  font-size: 0.9rem;
}

.v2-kb-answer-notice {
  margin: 0;
  color: var(--warning-text);
  font-size: 0.85rem;
  line-height: 1.55;
}

.v2-kb-answer-text {
  margin: 0;
  color: var(--ink);
  font-size: 0.9rem;
  line-height: 1.65;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.v2-kb-citations {
  display: grid;
  gap: 0.35rem;
}

.v2-kb-citations-label {
  color: var(--secondary);
  font-size: 0.78rem;
  font-weight: 600;
}

.v2-kb-citation-list {
  display: flex;
  flex-wrap: wrap;
  gap: 0.38rem;
}

.v2-kb-citation-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  max-width: 100%;
  padding: 0.22rem 0.56rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--canvas);
  color: var(--ink);
  font: inherit;
  font-size: 0.76rem;
  font-weight: 560;
  cursor: pointer;
  overflow-wrap: anywhere;
  text-align: left;
}

.v2-kb-citation-chip:hover {
  background: var(--surface);
}

.v2-kb-citation-num {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

.v2-kb-evidence-section,
.v2-kb-doc-list-section {
  display: grid;
  gap: 0.65rem;
  min-width: 0;
}

.v2-kb-subhead {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.35rem 0.75rem;
}

.v2-kb-subhead h3 {
  margin: 0;
  font-size: 0.9rem;
  font-weight: 650;
  color: var(--ink);
}

.v2-kb-muted-note {
  margin: 0;
  color: var(--muted);
  font-size: 0.76rem;
}

.v2-kb-evidence-list,
.v2-kb-doc-list,
.v2-kb-chunk-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 0.65rem;
  min-width: 0;
}

.v2-kb-evidence-card {
  display: grid;
  gap: 0.45rem;
  padding: 0.85rem 0.95rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  background: var(--canvas);
  min-width: 0;
  transition:
    border-color var(--transition),
    box-shadow var(--transition);
}

.v2-kb-evidence-card.is-cited {
  border-color: var(--success-border);
}

.v2-kb-evidence-card.is-highlighted {
  border-color: var(--brand);
  box-shadow: var(--focus-shadow);
}

.v2-kb-evidence-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.35rem 0.6rem;
}

.v2-kb-evidence-badges {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.32rem;
}

.v2-kb-source-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.12rem 0.5rem;
  border-radius: var(--radius-pill);
  font-size: 0.72rem;
  font-weight: 650;
}

.v2-kb-source-badge.is-official {
  border: 1px solid var(--brand-border);
  background: var(--surface);
  color: var(--ink);
}

.v2-kb-source-badge.is-doc {
  border: 1px solid var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-kb-evidence-id {
  color: var(--muted);
  font-size: 0.7rem;
  overflow-wrap: anywhere;
}

.v2-kb-evidence-title {
  margin: 0;
  font-size: 0.9rem;
  font-weight: 650;
  color: var(--ink);
  overflow-wrap: anywhere;
}

.v2-kb-evidence-article {
  margin-left: 0.25rem;
  color: var(--secondary);
  font-weight: 560;
}

.v2-kb-evidence-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem 0.45rem;
  margin: 0;
  color: var(--muted);
  font-size: 0.76rem;
}

.v2-kb-evidence-text {
  margin: 0;
  color: var(--secondary);
  font-size: 0.85rem;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.v2-kb-evidence-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

.v2-kb-link-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.24rem 0.58rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--surface-subtle);
  color: var(--ink);
  font: inherit;
  font-size: 0.77rem;
  font-weight: 580;
  text-decoration: none;
  cursor: pointer;
}

.v2-kb-link-btn:hover {
  background: var(--surface);
}

.v2-kb-empty-box {
  display: grid;
  justify-items: center;
  text-align: center;
  gap: 0.3rem;
  padding: 1.65rem 1rem;
  border: 1px dashed var(--border);
  border-radius: var(--radius-card);
  color: var(--muted);
  font-size: 0.82rem;
}

.v2-kb-empty-box p {
  margin: 0;
  color: var(--secondary);
  font-size: 0.88rem;
  font-weight: 620;
}

.v2-kb-dropzone {
  display: grid;
  justify-items: center;
  gap: 0.22rem;
  padding: 1.1rem 0.9rem;
  border: 1.5px dashed var(--input-border);
  border-radius: var(--radius-card);
  background: var(--canvas);
  color: var(--secondary);
  font-size: 0.82rem;
  cursor: pointer;
  text-align: center;
  transition:
    border-color var(--transition),
    background var(--transition);
}

.v2-kb-dropzone.is-drag-over,
.v2-kb-dropzone:hover {
  border-color: var(--brand);
  background: var(--surface);
}

.v2-kb-dropzone.has-file {
  border-style: solid;
  padding: 0.68rem 0.8rem;
}

.v2-kb-picked-file {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  width: 100%;
  min-width: 0;
  text-align: left;
}

.v2-kb-picked-copy {
  display: grid;
  gap: 0.1rem;
  flex: 1;
  min-width: 0;
}

.v2-kb-picked-copy strong {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--ink);
  font-size: 0.84rem;
}

.v2-kb-picked-copy span {
  color: var(--muted);
  font-size: 0.74rem;
}

.v2-kb-type-group {
  display: flex;
  flex-wrap: wrap;
  gap: 0.32rem;
}

.v2-kb-type-pill {
  min-height: 32px;
  padding: 0.2rem 0.62rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--canvas);
  color: var(--secondary);
  font: inherit;
  font-size: 0.78rem;
  font-weight: 560;
  cursor: pointer;
}

.v2-kb-type-pill[aria-pressed='true'] {
  border-color: var(--brand);
  background: var(--button-fill);
  color: var(--on-brand);
}

.v2-kb-doc-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.65rem;
  padding: 0.78rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  background: var(--canvas);
  min-width: 0;
}

.v2-kb-doc-card.is-previewing {
  border-color: var(--brand-border);
  background: var(--surface-subtle);
}

.v2-kb-doc-card.is-deleting {
  border-color: var(--error-border);
  background: var(--error-soft);
}

.v2-kb-doc-card-main {
  display: grid;
  gap: 0.25rem;
  flex: 1 1 240px;
  min-width: 0;
}

.v2-kb-doc-title {
  margin: 0;
  color: var(--ink);
  font-size: 0.9rem;
  font-weight: 630;
  overflow-wrap: anywhere;
}

.v2-kb-doc-actions,
.v2-kb-delete-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.42rem;
}

.v2-kb-delete-confirm {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.45rem 0.65rem;
  color: var(--error-text);
  font-size: 0.8rem;
  font-weight: 600;
}

.v2-kb-preview-card {
  display: grid;
  gap: 0.72rem;
  padding: 0.92rem;
  border: 1px solid var(--brand-border);
  border-radius: var(--radius-card);
  background: var(--surface-subtle);
}

.v2-kb-preview-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.6rem;
}

.v2-kb-preview-copy {
  display: grid;
  gap: 0.24rem;
  min-width: 0;
}

.v2-kb-preview-copy h3 {
  margin: 0;
  font-size: 0.96rem;
  color: var(--ink);
  overflow-wrap: anywhere;
}

.v2-kb-chunk-card {
  display: grid;
  gap: 0.38rem;
  padding: 0.75rem 0.85rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--canvas);
}

.v2-kb-chunk-card.is-highlighted {
  border-color: var(--success-border);
  background: var(--success-soft);
}

.v2-kb-chunk-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.38rem;
  font-size: 0.82rem;
  color: var(--ink);
}

.v2-kb-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.6rem 1rem;
  padding: 0.75rem 1.15rem;
  border-top: 1px solid var(--border);
  background: var(--canvas);
  flex: none;
}

.v2-kb-footer-note {
  margin: 0;
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.4;
}

.v2-kb-visually-hidden {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

.v2-kb-spin {
  animation: v2-kb-spin 0.85s linear infinite;
}

@keyframes v2-kb-spin {
  from {
    transform: rotate(0deg);
  }
  to {
    transform: rotate(360deg);
  }
}

@media (max-width: 720px) {
  .v2-kb-dialog {
    width: 100vw;
    max-width: 100vw;
    height: 100dvh;
    max-height: 100dvh;
    margin: 0;
    border-radius: 0;
    border: 0;
  }

  .v2-kb-shell {
    height: 100dvh;
    max-height: 100dvh;
  }

  .v2-kb-header,
  .v2-kb-body,
  .v2-kb-footer {
    padding-inline: 0.9rem;
  }

  .v2-kb-tabs {
    padding-inline: 0.9rem;
  }

  .v2-kb-filter-row {
    grid-template-columns: minmax(0, 1fr);
  }

  .v2-kb-action-bar > .v2-kb-btn-primary,
  .v2-kb-action-bar > .v2-kb-btn-secondary {
    flex: 1 1 auto;
    min-height: 44px;
  }

  .v2-kb-doc-actions,
  .v2-kb-delete-confirm {
    width: 100%;
  }

  .v2-kb-doc-actions > button {
    flex: 1 1 auto;
    min-height: 40px;
  }

  .v2-kb-footer > .v2-kb-btn-secondary {
    width: 100%;
    min-height: 44px;
  }
}
</style>
