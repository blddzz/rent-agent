<script setup lang="ts">
import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  Pin,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
} from 'lucide-vue-next'
import {
  computed,
  nextTick,
  onBeforeUnmount,
  ref,
  useId,
  watch,
  type ComponentPublicInstance,
} from 'vue'
import { ApiError } from './http'
import {
  createWorkspaceMemory,
  deleteWorkspaceMemory,
  fetchWorkspaceMemories,
  MEMORY_CATEGORIES,
  memoryCategoryLabels,
  updateWorkspaceMemory,
  type MemoryCategory,
  type WorkspaceMemory,
} from './memories'

const props = defineProps<{
  workspaceId: string
  refreshTrigger?: number
}>()

const memories = ref<WorkspaceMemory[]>([])
const loading = ref(false)
const loadError = ref('')
const actionError = ref('')
const statusMessage = ref('')

const addOpen = ref(false)
const addCategory = ref<MemoryCategory>('dealbreaker')
const addContent = ref('')
const creating = ref(false)
const createError = ref('')

const pinningIds = ref<Set<string>>(new Set())
const deletingIds = ref<Set<string>>(new Set())
const pendingDeleteId = ref<string | null>(null)
const deleteConfirmTitleId = useId()
const deleteConfirmDescId = useId()
const cancelDeleteRefs = new Map<string, HTMLButtonElement>()
const deleteTriggerRefs = new Map<string, HTMLButtonElement>()

function setElementRef(
  target: Map<string, HTMLButtonElement>,
  memoryId: string,
  el: Element | ComponentPublicInstance | null,
) {
  if (el && 'focus' in el && typeof el.focus === 'function') {
    target.set(memoryId, el as HTMLButtonElement)
  } else {
    target.delete(memoryId)
  }
}

let loadToken = 0
let statusTimer: ReturnType<typeof setTimeout> | null = null

const sortedMemories = computed(() => {
  const pinned: WorkspaceMemory[] = []
  const regular: WorkspaceMemory[] = []
  for (const item of memories.value) {
    if (item.pinned) pinned.push(item)
    else regular.push(item)
  }
  return [...pinned, ...regular]
})

function showStatus(message: string) {
  statusMessage.value = message
  if (statusTimer) clearTimeout(statusTimer)
  statusTimer = setTimeout(() => {
    statusMessage.value = ''
  }, 3000)
}

function resetTransientState() {
  actionError.value = ''
  statusMessage.value = ''
  addOpen.value = false
  addCategory.value = 'dealbreaker'
  addContent.value = ''
  createError.value = ''
  pinningIds.value = new Set()
  deletingIds.value = new Set()
  pendingDeleteId.value = null
}

async function loadMemories(wsId = props.workspaceId, silent = false) {
  const token = ++loadToken
  if (!silent) {
    loading.value = true
    loadError.value = ''
  }
  try {
    const list = await fetchWorkspaceMemories(wsId)
    if (token !== loadToken || wsId !== props.workspaceId) return
    memories.value = list
    if (
      pendingDeleteId.value &&
      !list.some((item) => item.id === pendingDeleteId.value)
    ) {
      pendingDeleteId.value = null
    }
    loadError.value = ''
  } catch (cause) {
    if (token !== loadToken || wsId !== props.workspaceId) return
    if (!silent) {
      memories.value = []
      loadError.value =
        cause instanceof ApiError
          ? cause.message
          : '无法读取决策记忆列表，请稍后重试。'
    }
  } finally {
    if (token === loadToken) loading.value = false
  }
}

function toggleAddForm() {
  addOpen.value = !addOpen.value
  createError.value = ''
  actionError.value = ''
}

function cancelAdd() {
  addOpen.value = false
  addCategory.value = 'dealbreaker'
  addContent.value = ''
  createError.value = ''
}

async function submitAdd() {
  if (creating.value) return
  const trimmed = addContent.value.trim()
  if (!trimmed) {
    createError.value = '请输入需要记住的租房条件或决策。'
    return
  }

  const wsId = props.workspaceId
  creating.value = true
  createError.value = ''
  actionError.value = ''

  try {
    const created = await createWorkspaceMemory(wsId, {
      content: trimmed,
      category: addCategory.value,
      pinned: addCategory.value === 'dealbreaker',
    })
    if (wsId !== props.workspaceId) return
    memories.value = [
      created,
      ...memories.value.filter((item) => item.id !== created.id),
    ]
    cancelAdd()
    showStatus('已保存到工作区决策记忆')
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    createError.value =
      cause instanceof ApiError ? cause.message : '保存记忆失败，请稍后重试。'
  } finally {
    creating.value = false
  }
}

async function togglePin(memory: WorkspaceMemory) {
  if (pinningIds.value.has(memory.id) || deletingIds.value.has(memory.id)) {
    return
  }

  const wsId = props.workspaceId
  const prevPinned = memory.pinned
  const nextPinned = !prevPinned

  actionError.value = ''
  pendingDeleteId.value = null
  const nextBusy = new Set(pinningIds.value)
  nextBusy.add(memory.id)
  pinningIds.value = nextBusy

  memories.value = memories.value.map((item) =>
    item.id === memory.id ? { ...item, pinned: nextPinned } : item,
  )

  try {
    const updated = await updateWorkspaceMemory(wsId, memory.id, {
      pinned: nextPinned,
    })
    if (wsId !== props.workspaceId) return
    memories.value = memories.value.map((item) =>
      item.id === memory.id ? updated : item,
    )
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    memories.value = memories.value.map((item) =>
      item.id === memory.id ? { ...item, pinned: prevPinned } : item,
    )
    actionError.value =
      cause instanceof ApiError
        ? cause.message
        : '更新置顶状态失败，已恢复原状态。'
  } finally {
    const cleared = new Set(pinningIds.value)
    cleared.delete(memory.id)
    pinningIds.value = cleared
  }
}

async function requestDeleteMemory(memory: WorkspaceMemory) {
  if (deletingIds.value.has(memory.id) || pinningIds.value.has(memory.id)) {
    return
  }
  actionError.value = ''
  pendingDeleteId.value = memory.id
  await nextTick()
  cancelDeleteRefs.get(memory.id)?.focus()
}

async function cancelDeleteMemory(memoryId: string) {
  if (deletingIds.value.has(memoryId)) return
  pendingDeleteId.value = null
  await nextTick()
  deleteTriggerRefs.get(memoryId)?.focus()
}

async function confirmRemoveMemory(memory: WorkspaceMemory) {
  if (pendingDeleteId.value !== memory.id) return
  pendingDeleteId.value = null
  await removeMemory(memory)
}

async function removeMemory(memory: WorkspaceMemory) {
  if (deletingIds.value.has(memory.id) || pinningIds.value.has(memory.id)) {
    return
  }

  const wsId = props.workspaceId
  const previousList = [...memories.value]

  actionError.value = ''
  const nextBusy = new Set(deletingIds.value)
  nextBusy.add(memory.id)
  deletingIds.value = nextBusy

  memories.value = memories.value.filter((item) => item.id !== memory.id)

  try {
    await deleteWorkspaceMemory(wsId, memory.id)
    if (wsId !== props.workspaceId) return
    showStatus('已移除该条决策记忆')
  } catch (cause) {
    if (wsId !== props.workspaceId) return
    memories.value = previousList
    actionError.value =
      cause instanceof ApiError ? cause.message : '删除记忆失败，已恢复该条目。'
  } finally {
    const cleared = new Set(deletingIds.value)
    cleared.delete(memory.id)
    deletingIds.value = cleared
  }
}

watch(
  () => props.workspaceId,
  (wsId) => {
    resetTransientState()
    if (wsId) void loadMemories(wsId, false)
  },
  { immediate: true },
)

watch(
  () => props.refreshTrigger,
  (next, prev) => {
    if (next !== undefined && next !== prev && props.workspaceId) {
      void loadMemories(props.workspaceId, true)
    }
  },
)

onBeforeUnmount(() => {
  if (statusTimer) clearTimeout(statusTimer)
})
</script>

<template>
  <section
    class="agent-rail-section ws-memories-section"
    aria-labelledby="ctx-memories-title"
  >
    <div class="agent-rail-label-row ws-memories-head">
      <div class="ws-memories-title-group">
        <h3 id="ctx-memories-title" class="agent-rail-label">决策记忆</h3>
        <span
          v-if="(!loading || memories.length) && !loadError"
          class="ws-memory-count-pill num"
        >
          {{ memories.length }}
        </span>
      </div>
      <button
        type="button"
        class="agent-rail-link-btn ws-memory-add-btn"
        :aria-expanded="addOpen"
        @click="toggleAddForm"
      >
        <X v-if="addOpen" :size="12" aria-hidden="true" />
        <Plus v-else :size="12" aria-hidden="true" />
        {{ addOpen ? '收起' : '添加' }}
      </button>
    </div>

    <p
      v-if="actionError"
      class="ws-doc-feedback is-error ws-memory-feedback"
      role="alert"
    >
      <AlertCircle :size="14" aria-hidden="true" />
      <span>{{ actionError }}</span>
    </p>

    <p
      v-else-if="statusMessage"
      class="ws-doc-feedback is-success ws-memory-feedback"
      role="status"
    >
      <CheckCircle2 :size="14" aria-hidden="true" />
      <span>{{ statusMessage }}</span>
    </p>

    <!-- Compact Inline Add Memory Form -->
    <form
      v-if="addOpen"
      class="ws-memory-create-card"
      @submit.prevent="submitAdd"
    >
      <div class="ws-doc-field">
        <span class="ws-doc-field-label">分类</span>
        <div class="ws-memory-cat-group" role="group" aria-label="选择记忆分类">
          <button
            v-for="cat in MEMORY_CATEGORIES"
            :key="cat"
            type="button"
            class="ws-memory-cat-pill"
            :class="`is-${cat}`"
            :aria-pressed="addCategory === cat"
            :disabled="creating"
            @click="addCategory = cat"
          >
            {{ memoryCategoryLabels[cat] }}
          </button>
        </div>
      </div>

      <label class="ws-doc-field">
        <span class="visually-hidden">记忆内容</span>
        <input
          v-model="addContent"
          type="text"
          class="ws-doc-input"
          required
          maxlength="300"
          placeholder="例如：不接受隔断房、通勤超过45分钟不考虑"
          :disabled="creating"
        />
      </label>

      <p v-if="createError" class="ws-doc-feedback is-error" role="alert">
        <AlertCircle :size="14" aria-hidden="true" />
        <span>{{ createError }}</span>
      </p>

      <div class="ws-memory-form-actions">
        <button
          type="button"
          class="secondary ws-memory-cancel-btn"
          :disabled="creating"
          @click="cancelAdd"
        >
          取消
        </button>
        <button
          type="submit"
          class="ws-memory-save-btn"
          :disabled="creating || !addContent.trim()"
        >
          <Loader2
            v-if="creating"
            :size="13"
            class="spin-icon"
            aria-hidden="true"
          />
          {{ creating ? '保存中…' : '保存' }}
        </button>
      </div>
    </form>

    <!-- Loading / Error / Empty States -->
    <div
      v-if="loading && !memories.length"
      class="ws-doc-state ws-memory-state"
      role="status"
    >
      <Loader2 :size="15" class="spin-icon" aria-hidden="true" />
      <span>加载决策记忆…</span>
    </div>

    <div v-else-if="loadError" class="ws-doc-load-error" role="alert">
      <p>{{ loadError }}</p>
      <button
        type="button"
        class="secondary ws-doc-retry-btn"
        @click="loadMemories(workspaceId, false)"
      >
        <RotateCcw :size="13" aria-hidden="true" />
        重试
      </button>
    </div>

    <p v-else-if="!memories.length" class="agent-rail-empty ws-memory-empty">
      助手在对话中识别到的硬性雷区与租房决策，仅在你批准后才会写入这里，可随时置顶或移除。
    </p>

    <!-- Memory Cards -->
    <ul v-else class="ws-memory-list" role="list">
      <li
        v-for="item in sortedMemories"
        :key="item.id"
        class="ws-memory-card"
        :class="{ 'is-pinned': item.pinned }"
      >
        <div class="ws-memory-card-top">
          <div class="ws-memory-badges">
            <span class="ws-memory-cat-tag" :class="`is-${item.category}`">
              {{ memoryCategoryLabels[item.category] ?? item.category }}
            </span>
            <span
              v-if="item.source_kind === 'agent'"
              class="ws-memory-agent-badge"
            >
              <Sparkles :size="10" aria-hidden="true" />
              AI 提议
            </span>
          </div>

          <div class="ws-memory-item-actions">
            <button
              type="button"
              class="ws-memory-icon-btn"
              :class="{ 'is-pinned': item.pinned }"
              :aria-pressed="item.pinned"
              :aria-label="item.pinned ? '取消置顶记忆' : '置顶记忆'"
              :title="item.pinned ? '取消置顶' : '置顶此记忆'"
              :disabled="
                pinningIds.has(item.id) ||
                deletingIds.has(item.id) ||
                pendingDeleteId === item.id
              "
              @click="togglePin(item)"
            >
              <Pin :size="12" aria-hidden="true" />
            </button>
            <button
              :ref="(el) => setElementRef(deleteTriggerRefs, item.id, el)"
              type="button"
              class="ws-memory-icon-btn is-danger"
              aria-label="删除记忆"
              title="删除此记忆"
              :aria-expanded="pendingDeleteId === item.id"
              :disabled="deletingIds.has(item.id) || pinningIds.has(item.id)"
              @click="requestDeleteMemory(item)"
            >
              <Trash2 :size="12" aria-hidden="true" />
            </button>
          </div>
        </div>

        <p class="ws-memory-content">{{ item.content }}</p>

        <div
          v-if="pendingDeleteId === item.id"
          class="ws-memory-delete-confirm"
          role="group"
          :aria-labelledby="deleteConfirmTitleId"
          :aria-describedby="deleteConfirmDescId"
        >
          <div class="ws-memory-delete-copy" role="alert">
            <strong :id="deleteConfirmTitleId">确认删除这条决策记忆？</strong>
            <span :id="deleteConfirmDescId">
              将移除该“{{
                memoryCategoryLabels[item.category] ?? item.category
              }}”条目，应用内不可恢复；后续会话不再参考这条记录。
            </span>
          </div>
          <div class="ws-memory-delete-actions">
            <button
              :ref="(el) => setElementRef(cancelDeleteRefs, item.id, el)"
              type="button"
              class="secondary ws-memory-delete-cancel-btn"
              :disabled="deletingIds.has(item.id)"
              @click="cancelDeleteMemory(item.id)"
            >
              取消
            </button>
            <button
              type="button"
              class="ws-memory-delete-confirm-btn"
              :disabled="deletingIds.has(item.id) || pinningIds.has(item.id)"
              @click="confirmRemoveMemory(item)"
            >
              {{ deletingIds.has(item.id) ? '删除中…' : '确认删除' }}
            </button>
          </div>
        </div>
      </li>
    </ul>
  </section>
</template>

<style scoped>
.ws-memory-delete-confirm {
  display: grid;
  gap: 0.48rem;
  margin-top: 0.55rem;
  padding: 0.6rem 0.7rem;
  border: 1px solid var(--error-border);
  border-radius: 9px;
  background: var(--error-soft);
}

.ws-memory-delete-copy {
  display: grid;
  gap: 0.18rem;
  font-size: 0.78rem;
  line-height: 1.45;
  color: var(--error-text);
  overflow-wrap: anywhere;
}

.ws-memory-delete-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 0.4rem;
}

.ws-memory-delete-cancel-btn,
.ws-memory-delete-confirm-btn {
  min-height: 32px;
  padding: 0.25rem 0.65rem;
  font-size: 0.78rem;
}

.ws-memory-delete-confirm-btn {
  border: 1px solid var(--error);
  border-radius: 7px;
  background: var(--error);
  color: var(--on-brand);
}

.ws-memory-delete-confirm-btn:hover:not(:disabled) {
  background: var(--error-text);
  border-color: var(--error-text);
}

@media (max-width: 640px) {
  .ws-memory-delete-cancel-btn,
  .ws-memory-delete-confirm-btn {
    flex: 1 1 6rem;
    min-height: 38px;
  }
}
</style>
