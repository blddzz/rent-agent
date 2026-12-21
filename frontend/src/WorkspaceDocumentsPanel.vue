<script setup lang="ts">
import {
  AlertCircle,
  BookMarked,
  CheckCircle2,
  Eye,
  FilePlus2,
  FileText,
  Loader2,
  MessageSquarePlus,
  RotateCcw,
  Trash2,
  Upload,
  X,
} from 'lucide-vue-next'
import { onBeforeUnmount, ref, useTemplateRef, watch } from 'vue'
import WorkspaceDocumentPreviewDialog from './WorkspaceDocumentPreviewDialog.vue'
import {
  ALLOWED_DOC_EXTENSIONS,
  buildDocumentAskPrompt,
  createTextDocument,
  deleteWorkspaceDocument,
  DOC_TYPES,
  docTypeLabels,
  formatFileSize,
  uploadWorkspaceDocument,
  validateDocumentFile,
  type DocType,
  type WorkspaceDocument,
} from './documents'
import { ApiError } from './http'
import { formatAmount } from './listings'
import { useSlidingPill } from './useSlidingPill'
import { formatRelativeTime } from './workspaces'

const props = defineProps<{
  workspaceId: string
  documents: WorkspaceDocument[]
  loading: boolean
  loadError: string
  busy: boolean
}>()

const emit = defineEmits<{
  askDoc: [prompt: string]
  created: [doc: WorkspaceDocument]
  deleted: [docId: string]
  retry: []
}>()

const inputMode = ref<'upload' | 'text'>('upload')
const modeTabsRef = useTemplateRef<HTMLElement>('doc-mode-tabs')
const {
  activePillStyle: modeActivePillStyle,
  hoverPillStyle: modeHoverPillStyle,
  onPointerOver: onModePointerOver,
  onPointerLeave: onModePointerLeave,
} = useSlidingPill(modeTabsRef, {
  itemSelector: '[data-pill-item]',
  activeSelector: '[aria-selected="true"]',
  watchSources: [inputMode],
})

const fileInput = useTemplateRef<HTMLInputElement>('doc-file-input')
const selectedFile = ref<File | null>(null)
const uploadTitle = ref('')
const uploadType = ref<DocType>('contract')
const uploading = ref(false)
const isDragOver = ref(false)
let dragDepth = 0

const textTitle = ref('')
const textContent = ref('')
const textType = ref<DocType>('contract')
const submittingText = ref(false)

const formError = ref('')
const statusMessage = ref('')
let statusTimer: ReturnType<typeof setTimeout> | null = null

const previewDocId = ref<string | null>(null)
const deletingDocId = ref<string | null>(null)
const deleteBusy = ref(false)

const acceptAttr = `${ALLOWED_DOC_EXTENSIONS.join(',')},application/pdf,text/markdown,text/plain`

function showStatus(message: string) {
  statusMessage.value = message
  if (statusTimer) clearTimeout(statusTimer)
  statusTimer = setTimeout(() => {
    statusMessage.value = ''
  }, 3200)
}

function resetLocalTransientState() {
  formError.value = ''
  statusMessage.value = ''
  deletingDocId.value = null
  previewDocId.value = null
  isDragOver.value = false
  dragDepth = 0
}

watch(
  () => props.workspaceId,
  () => {
    selectedFile.value = null
    uploadTitle.value = ''
    textTitle.value = ''
    textContent.value = ''
    resetLocalTransientState()
  },
)

watch(inputMode, () => {
  formError.value = ''
})

onBeforeUnmount(() => {
  if (statusTimer) clearTimeout(statusTimer)
})

function openFilePicker() {
  if (uploading.value) return
  fileInput.value?.click()
}

function pickFile(file: File | null) {
  formError.value = ''
  if (!file) return
  const validationError = validateDocumentFile(file)
  if (validationError) {
    selectedFile.value = null
    formError.value = validationError
    return
  }
  selectedFile.value = file
}

function handleFileInputChange(event: Event) {
  const target = event.target as HTMLInputElement | null
  const file = target?.files?.[0] ?? null
  if (target) target.value = ''
  pickFile(file)
}

function hasDraggedFiles(event: DragEvent): boolean {
  return Array.from(event.dataTransfer?.types ?? []).includes('Files')
}

function handleDropzoneDragEnter(event: DragEvent) {
  if (!hasDraggedFiles(event) || uploading.value) return
  event.preventDefault()
  dragDepth += 1
  isDragOver.value = true
}

function handleDropzoneDragOver(event: DragEvent) {
  if (!hasDraggedFiles(event) || uploading.value) return
  event.preventDefault()
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'
}

function handleDropzoneDragLeave(event: DragEvent) {
  if (!hasDraggedFiles(event) && dragDepth === 0) return
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) isDragOver.value = false
}

function handleDropzoneDrop(event: DragEvent) {
  event.preventDefault()
  dragDepth = 0
  isDragOver.value = false
  if (uploading.value) return
  const file = event.dataTransfer?.files?.[0] ?? null
  pickFile(file)
}

function clearSelectedFile() {
  selectedFile.value = null
  formError.value = ''
}

async function submitFileUpload() {
  const file = selectedFile.value
  if (!file || uploading.value) return
  const validationError = validateDocumentFile(file)
  if (validationError) {
    formError.value = validationError
    return
  }
  const wsId = props.workspaceId
  uploading.value = true
  formError.value = ''
  try {
    const created = await uploadWorkspaceDocument(wsId, file, {
      title: uploadTitle.value.trim() || undefined,
      doc_type: uploadType.value,
    })
    if (wsId !== props.workspaceId) return
    selectedFile.value = null
    uploadTitle.value = ''
    emit('created', created)
    showStatus(`已导入《${created.title}》（${created.chunk_count} 切片）`)
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    formError.value =
      cause instanceof ApiError
        ? cause.message
        : '文档上传解析失败，请稍后重试。'
  } finally {
    uploading.value = false
  }
}

async function submitTextImport() {
  if (submittingText.value) return
  const title = textTitle.value.trim()
  const content = textContent.value.trim()
  if (!title) {
    formError.value = '请填写文档标题。'
    return
  }
  if (!content) {
    formError.value = '请粘贴需要导入的合同条款或看房笔记内容。'
    return
  }
  const wsId = props.workspaceId
  submittingText.value = true
  formError.value = ''
  try {
    const created = await createTextDocument(wsId, {
      title,
      content,
      doc_type: textType.value,
    })
    if (wsId !== props.workspaceId) return
    textTitle.value = ''
    textContent.value = ''
    emit('created', created)
    showStatus(`已导入《${created.title}》（${created.chunk_count} 切片）`)
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    formError.value =
      cause instanceof ApiError
        ? cause.message
        : '文本导入失败，请检查内容后重试。'
  } finally {
    submittingText.value = false
  }
}

function askAboutDoc(doc: WorkspaceDocument) {
  if (props.busy) return
  emit('askDoc', buildDocumentAskPrompt(doc))
}

function requestDeleteDoc(docId: string) {
  deletingDocId.value = docId
  formError.value = ''
}

async function confirmDeleteDoc(docId: string) {
  if (deleteBusy.value) return
  const wsId = props.workspaceId
  deleteBusy.value = true
  formError.value = ''
  try {
    await deleteWorkspaceDocument(wsId, docId)
    if (wsId !== props.workspaceId) return
    deletingDocId.value = null
    if (previewDocId.value === docId) previewDocId.value = null
    emit('deleted', docId)
    showStatus('已从工作区知识库移除该文档')
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    formError.value =
      cause instanceof ApiError ? cause.message : '删除文档失败，请稍后重试。'
  } finally {
    deleteBusy.value = false
  }
}
</script>

<template>
  <div class="agent-rail-scroll ws-docs-panel" role="tabpanel">
    <!-- Upload / Text Paste Switcher -->
    <section
      class="agent-rail-section ws-doc-ingest-card"
      aria-label="导入工作区文档"
    >
      <div
        ref="doc-mode-tabs"
        class="ws-doc-mode-tabs sliding-pill-track"
        role="tablist"
        aria-label="文档导入方式"
        @pointerover="onModePointerOver"
        @pointerleave="onModePointerLeave"
      >
        <span
          class="sliding-pill-hover"
          :style="modeHoverPillStyle"
          aria-hidden="true"
        ></span>
        <span
          class="sliding-pill-active"
          :style="modeActivePillStyle"
          aria-hidden="true"
        ></span>
        <button
          type="button"
          role="tab"
          data-pill-item
          class="ws-doc-mode-tab"
          :aria-selected="inputMode === 'upload'"
          @click="inputMode = 'upload'"
        >
          <Upload :size="13" aria-hidden="true" />
          <span>上传文件</span>
        </button>
        <button
          type="button"
          role="tab"
          data-pill-item
          class="ws-doc-mode-tab"
          :aria-selected="inputMode === 'text'"
          @click="inputMode = 'text'"
        >
          <FilePlus2 :size="13" aria-hidden="true" />
          <span>粘贴文本</span>
        </button>
      </div>

      <!-- Mode 1: File Upload -->
      <form
        v-if="inputMode === 'upload'"
        class="ws-doc-form"
        @submit.prevent="submitFileUpload"
      >
        <input
          ref="doc-file-input"
          type="file"
          :accept="acceptAttr"
          class="visually-hidden"
          :disabled="uploading"
          @change="handleFileInputChange"
        />

        <div
          class="ws-doc-dropzone liquid-glass-control"
          :class="{
            'is-drag-over': isDragOver,
            'has-file': selectedFile !== null,
            'is-busy': uploading,
          }"
          role="button"
          tabindex="0"
          :aria-disabled="uploading ? 'true' : undefined"
          @click="openFilePicker"
          @keydown.enter.prevent="openFilePicker"
          @keydown.space.prevent="openFilePicker"
          @dragenter="handleDropzoneDragEnter"
          @dragover="handleDropzoneDragOver"
          @dragleave="handleDropzoneDragLeave"
          @drop="handleDropzoneDrop"
        >
          <template v-if="uploading">
            <Loader2
              :size="18"
              class="spin-icon ws-doc-drop-icon"
              aria-hidden="true"
            />
            <span class="ws-doc-drop-title">正在解析并切片入库…</span>
            <span class="ws-doc-drop-hint">{{ selectedFile?.name }}</span>
          </template>
          <template v-else-if="selectedFile">
            <div class="ws-doc-picked-row">
              <FileText
                :size="16"
                class="ws-doc-drop-icon"
                aria-hidden="true"
              />
              <div class="ws-doc-picked-meta">
                <span class="ws-doc-picked-name" :title="selectedFile.name">
                  {{ selectedFile.name }}
                </span>
                <span class="ws-doc-drop-hint num">
                  {{ formatFileSize(selectedFile.size) }} · 点击可更换
                </span>
              </div>
              <button
                type="button"
                class="ws-doc-clear-file"
                aria-label="移除已选文件"
                @click.stop="clearSelectedFile"
              >
                <X :size="13" aria-hidden="true" />
              </button>
            </div>
          </template>
          <template v-else>
            <Upload :size="17" class="ws-doc-drop-icon" aria-hidden="true" />
            <span class="ws-doc-drop-title">点击选择或拖入文档</span>
            <span class="ws-doc-drop-hint"
              >支持 PDF / MD / TXT · 单文件 ≤ 5 MB</span
            >
          </template>
        </div>

        <input
          v-model="uploadTitle"
          type="text"
          maxlength="120"
          class="ws-doc-input"
          aria-label="自定义文档标题（可选）"
          placeholder="自定义标题（可选，留空用文件名）"
          :disabled="uploading"
        />

        <div class="ws-doc-field">
          <span class="ws-doc-field-label">文档类型</span>
          <div class="ws-doc-type-group" role="group" aria-label="文档类型">
            <button
              v-for="kind in DOC_TYPES"
              :key="kind"
              type="button"
              class="ws-doc-type-pill"
              :aria-pressed="uploadType === kind"
              :disabled="uploading"
              @click="uploadType = kind"
            >
              {{ docTypeLabels[kind] }}
            </button>
          </div>
        </div>

        <button
          type="submit"
          class="ws-doc-submit-btn"
          :disabled="uploading || !selectedFile"
        >
          <Loader2
            v-if="uploading"
            :size="14"
            class="spin-icon"
            aria-hidden="true"
          />
          <Upload v-else :size="14" aria-hidden="true" />
          {{ uploading ? '正在导入…' : '上传并导入知识库' }}
        </button>
      </form>

      <!-- Mode 2: Paste Text -->
      <form v-else class="ws-doc-form" @submit.prevent="submitTextImport">
        <label class="ws-doc-field">
          <span>文档标题</span>
          <input
            v-model="textTitle"
            type="text"
            maxlength="120"
            required
            class="ws-doc-input"
            placeholder="例如：滨江公寓租赁补充协议"
            :disabled="submittingText"
          />
        </label>

        <div class="ws-doc-field">
          <span class="ws-doc-field-label">类型</span>
          <div class="ws-doc-type-group" role="group" aria-label="文档类型">
            <button
              v-for="kind in DOC_TYPES"
              :key="kind"
              type="button"
              class="ws-doc-type-pill"
              :aria-pressed="textType === kind"
              :disabled="submittingText"
              @click="textType = kind"
            >
              {{ docTypeLabels[kind] }}
            </button>
          </div>
        </div>

        <label class="ws-doc-field">
          <span>粘贴合同条款或看房笔记</span>
          <textarea
            v-model="textContent"
            rows="4"
            maxlength="50000"
            required
            class="ws-doc-textarea"
            placeholder="粘贴押金退还、提前退租违约金、物业水电约定或看房记录…"
            :disabled="submittingText"
          />
        </label>

        <button
          type="submit"
          class="ws-doc-submit-btn"
          :disabled="submittingText || !textTitle.trim() || !textContent.trim()"
        >
          <Loader2
            v-if="submittingText"
            :size="14"
            class="spin-icon"
            aria-hidden="true"
          />
          <FilePlus2 v-else :size="14" aria-hidden="true" />
          {{ submittingText ? '正在切片导入…' : '导入知识库' }}
        </button>
      </form>

      <p v-if="formError" class="ws-doc-feedback is-error" role="alert">
        <AlertCircle :size="14" aria-hidden="true" />
        <span>{{ formError }}</span>
      </p>
      <p
        v-else-if="statusMessage"
        class="ws-doc-feedback is-success"
        role="status"
      >
        <CheckCircle2 :size="14" aria-hidden="true" />
        <span>{{ statusMessage }}</span>
      </p>
    </section>

    <!-- Document List Section -->
    <section class="agent-rail-section" aria-labelledby="ws-docs-list-title">
      <div class="agent-rail-label-row">
        <h3 id="ws-docs-list-title" class="agent-rail-label">本工作区文档</h3>
        <span v-if="documents.length" class="agent-rail-count num">
          {{ documents.length }} 份
        </span>
      </div>

      <div
        v-if="loading && !documents.length"
        class="ws-doc-state"
        role="status"
      >
        <Loader2 :size="15" class="spin-icon" aria-hidden="true" />
        <span>正在加载知识库…</span>
      </div>

      <div
        v-else-if="loadError && !documents.length"
        class="ws-doc-load-error"
        role="alert"
      >
        <p>{{ loadError }}</p>
        <button
          type="button"
          class="secondary ws-doc-retry-btn"
          @click="emit('retry')"
        >
          <RotateCcw :size="13" aria-hidden="true" />
          重新加载
        </button>
      </div>

      <ul v-else-if="documents.length" class="ws-doc-list" role="list">
        <li
          v-for="doc in documents"
          :key="doc.id"
          class="ws-doc-card press"
          :class="{ 'is-deleting': deletingDocId === doc.id }"
        >
          <div class="ws-doc-card-head">
            <span class="ws-doc-type-badge" :class="`is-${doc.doc_type}`">
              {{ docTypeLabels[doc.doc_type] }}
            </span>
            <span class="ws-doc-time">
              {{ formatRelativeTime(doc.created_at) }}
            </span>
          </div>

          <p class="ws-doc-title" :title="doc.title">{{ doc.title }}</p>

          <p class="ws-doc-meta num">
            <span>{{ doc.chunk_count }} 切片</span>
            <span aria-hidden="true">·</span>
            <span>{{ formatAmount(doc.char_count) }} 字</span>
          </p>

          <div
            v-if="deletingDocId === doc.id"
            class="ws-doc-delete-confirm"
            role="alert"
          >
            <span>确认删除此文档？</span>
            <div class="ws-doc-delete-btns">
              <button
                type="button"
                class="agent-mini-danger"
                :disabled="deleteBusy"
                @click="confirmDeleteDoc(doc.id)"
              >
                {{ deleteBusy ? '删除中…' : '确认删除' }}
              </button>
              <button
                type="button"
                class="agent-mini-cancel"
                :disabled="deleteBusy"
                @click="deletingDocId = null"
              >
                取消
              </button>
            </div>
          </div>

          <div v-else class="ws-doc-actions">
            <button
              type="button"
              class="ws-doc-action-btn is-primary"
              :disabled="busy"
              @click="askAboutDoc(doc)"
            >
              <MessageSquarePlus :size="13" aria-hidden="true" />
              <span>问助手核查</span>
            </button>
            <button
              type="button"
              class="ws-doc-action-btn"
              @click="previewDocId = doc.id"
            >
              <Eye :size="13" aria-hidden="true" />
              <span>预览切片</span>
            </button>
            <button
              type="button"
              class="ws-doc-action-btn is-danger"
              aria-label="删除文档"
              title="删除文档"
              @click="requestDeleteDoc(doc.id)"
            >
              <Trash2 :size="13" aria-hidden="true" />
              <span>删除</span>
            </button>
          </div>
        </li>
      </ul>

      <div v-else class="ws-doc-empty">
        <span class="ws-doc-empty-icon" aria-hidden="true">
          <BookMarked :size="18" />
        </span>
        <p class="ws-doc-empty-title">暂无工作区私有文档</p>
        <p class="ws-doc-empty-copy">
          上传的 PDF / MD / TXT
          租赁合同、避坑攻略或看房笔记仅保存在当前工作区，对话时会自动与内置官方租房法规交叉核查并标注来源。
        </p>
      </div>
    </section>

    <WorkspaceDocumentPreviewDialog
      v-if="previewDocId"
      :workspace-id="workspaceId"
      :document-id="previewDocId"
      :busy="busy"
      @closed="previewDocId = null"
      @ask-doc="emit('askDoc', $event)"
    />
  </div>
</template>
