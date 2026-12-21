<script setup lang="ts">
import {
  AlertCircle,
  FileText,
  Loader2,
  MessageSquarePlus,
  RotateCcw,
  X,
} from 'lucide-vue-next'
import { nextTick, ref, useId, watch } from 'vue'
import {
  buildDocumentAskPrompt,
  docTypeLabels,
  fetchDocumentDetail,
  type WorkspaceDocumentChunk,
  type WorkspaceDocumentDetail,
} from './documents'
import { ApiError } from './http'
import { formatAmount } from './listings'
import { useModalDialog } from './useModalDialog'
import { formatRelativeTime } from './workspaces'

const props = defineProps<{
  workspaceId: string
  documentId: string
  highlightSection?: string | null
  busy?: boolean
}>()

const emit = defineEmits<{
  closed: []
  askDoc: [prompt: string]
}>()

const titleId = useId()
const detail = ref<WorkspaceDocumentDetail | null>(null)
const loading = ref(true)
const error = ref('')
let loadToken = 0

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() =>
  emit('closed'),
)

function isHighlightedChunk(chunk: WorkspaceDocumentChunk): boolean {
  const target = props.highlightSection?.trim()
  if (!target) return false
  const label = chunk.section_label.trim()
  if (!label) return false
  return label === target || label.includes(target) || target.includes(label)
}

async function loadDetail() {
  const token = ++loadToken
  loading.value = true
  error.value = ''
  try {
    const loaded = await fetchDocumentDetail(
      props.workspaceId,
      props.documentId,
    )
    if (token !== loadToken) return
    detail.value = loaded
    if (props.highlightSection) {
      await nextTick()
      const highlighted = document.querySelector<HTMLElement>(
        '.doc-chunk-card.is-highlighted',
      )
      highlighted?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  } catch (cause) {
    if (token !== loadToken) return
    detail.value = null
    error.value =
      cause instanceof ApiError
        ? cause.message
        : '无法读取文档切片内容，请稍后重试。'
  } finally {
    if (token === loadToken) loading.value = false
  }
}

function askAssistant() {
  if (!detail.value || props.busy) return
  const prompt = buildDocumentAskPrompt(detail.value)
  close()
  emit('askDoc', prompt)
}

watch(
  [() => props.workspaceId, () => props.documentId],
  () => {
    void loadDetail()
  },
  { immediate: true },
)
</script>

<template>
  <dialog
    ref="dialog"
    class="modal doc-preview-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div class="doc-preview-heading-copy">
        <div v-if="detail" class="badge-row">
          <span
            class="badge ws-doc-type-badge"
            :class="`is-${detail.doc_type}`"
          >
            {{ docTypeLabels[detail.doc_type] }}
          </span>
          <span class="badge num">
            {{ detail.chunk_count }} 切片 ·
            {{ formatAmount(detail.char_count) }}
            字
          </span>
        </div>
        <h2 :id="titleId" class="icon-heading doc-preview-title">
          <FileText :size="19" aria-hidden="true" />
          <span>{{ detail?.title ?? '文档切片预览' }}</span>
        </h2>
        <p v-if="detail" class="muted doc-preview-subtitle">
          <span>{{ detail.filename }}</span>
          <span v-if="formatRelativeTime(detail.created_at)">
            · 导入于 {{ formatRelativeTime(detail.created_at) }}
          </span>
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭文档预览"
        autofocus
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <div class="doc-preview-body">
      <div v-if="loading" class="doc-preview-state" role="status">
        <Loader2 :size="18" class="spin-icon" aria-hidden="true" />
        <span>正在读取文档切片…</span>
      </div>

      <div v-else-if="error" class="doc-preview-error" role="alert">
        <AlertCircle :size="17" aria-hidden="true" />
        <span>{{ error }}</span>
        <button
          type="button"
          class="secondary doc-preview-retry"
          @click="loadDetail"
        >
          <RotateCcw :size="14" aria-hidden="true" /> 重试
        </button>
      </div>

      <p v-else-if="!detail || !detail.chunks.length" class="doc-preview-empty">
        该文档暂无可预览的文本切片。
      </p>

      <ol v-else class="doc-chunk-list" role="list">
        <li
          v-for="chunk in detail.chunks"
          :key="chunk.id"
          class="doc-chunk-card"
          :class="{ 'is-highlighted': isHighlightedChunk(chunk) }"
        >
          <div class="doc-chunk-head">
            <span class="doc-chunk-index num"
              >#{{ chunk.chunk_index + 1 }}</span
            >
            <strong class="doc-chunk-section">
              {{ chunk.section_label || `第 ${chunk.chunk_index + 1} 段` }}
            </strong>
            <span
              v-if="isHighlightedChunk(chunk)"
              class="badge doc-chunk-cited-badge"
            >
              引用段落
            </span>
          </div>
          <p class="doc-chunk-text">{{ chunk.text }}</p>
        </li>
      </ol>
    </div>

    <footer class="dialog-actions doc-preview-footer">
      <button
        v-if="detail"
        type="button"
        :disabled="busy"
        @click="askAssistant"
      >
        <MessageSquarePlus :size="16" aria-hidden="true" />
        问助手核查
      </button>
      <button type="button" class="secondary" @click="close">关闭</button>
    </footer>
  </dialog>
</template>
