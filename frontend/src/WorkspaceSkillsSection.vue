<script setup lang="ts">
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Loader2,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
} from 'lucide-vue-next'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { ApiError } from './http'
import {
  canResetWorkspaceSkillToDefault,
  createWorkspaceSkill,
  deleteWorkspaceSkill,
  fetchWorkspaceSkills,
  SKILL_CATEGORIES,
  skillCategoryLabels,
  updateWorkspaceSkill,
  type SkillCategory,
  type WorkspaceSkill,
} from './skills'
import { useWorkspaceSkillReset } from './workspaceSkillReset'

const props = defineProps<{
  workspaceId: string
}>()

const skills = ref<WorkspaceSkill[]>([])
const loading = ref(false)
const loadError = ref('')
const actionError = ref('')
const statusMessage = ref('')

const togglingIds = ref<Set<string>>(new Set())

const sectionOpen = ref(false)
const createOpen = ref(false)
const createName = ref('')
const createSummary = ref('')
const createCategory = ref<SkillCategory>('custom')
const createInstructions = ref('')
const creating = ref(false)
const createError = ref('')

const expandedId = ref<string | null>(null)
const editName = ref('')
const editSummary = ref('')
const editCategory = ref<SkillCategory>('custom')
const editInstructions = ref('')
const savingEditId = ref<string | null>(null)
const editError = ref('')

const deletingId = ref<string | null>(null)
const deleteBusyId = ref<string | null>(null)

let loadToken = 0
let unmounted = false
let statusTimer: ReturnType<typeof setTimeout> | null = null

function isSkillBusy(skillId: string): boolean {
  return (
    togglingIds.value.has(skillId) ||
    savingEditId.value === skillId ||
    deleteBusyId.value === skillId
  )
}

const {
  resettingId,
  resetBusyId,
  requestReset,
  cancelReset,
  confirmReset,
  invalidate: invalidateReset,
} = useWorkspaceSkillReset({
  workspaceId: () => props.workspaceId,
  isSkillBusy,
})

const enabledCount = computed(
  () => skills.value.filter((item) => item.enabled).length,
)

function showStatus(message: string) {
  if (unmounted) return
  statusMessage.value = message
  if (statusTimer) clearTimeout(statusTimer)
  statusTimer = setTimeout(() => {
    statusTimer = null
    statusMessage.value = ''
  }, 3000)
}

function populateEditDraft(skill: WorkspaceSkill) {
  editName.value = skill.name
  editSummary.value = skill.summary
  editCategory.value = skill.category
  editInstructions.value = skill.instructions
  editError.value = ''
}

function resetTransientState() {
  actionError.value = ''
  statusMessage.value = ''
  if (statusTimer) {
    clearTimeout(statusTimer)
    statusTimer = null
  }
  createOpen.value = false
  createName.value = ''
  createSummary.value = ''
  createCategory.value = 'custom'
  createInstructions.value = ''
  createError.value = ''
  expandedId.value = null
  editError.value = ''
  deletingId.value = null
  invalidateReset()
  togglingIds.value = new Set()
}

async function loadSkills(wsId = props.workspaceId) {
  const token = ++loadToken
  loading.value = true
  loadError.value = ''
  try {
    const list = await fetchWorkspaceSkills(wsId)
    if (unmounted || token !== loadToken || wsId !== props.workspaceId) return
    skills.value = list
  } catch (cause) {
    if (unmounted || token !== loadToken || wsId !== props.workspaceId) return
    skills.value = []
    loadError.value =
      cause instanceof ApiError
        ? cause.message
        : '无法读取场景技能列表，请稍后重试。'
  } finally {
    if (!unmounted && token === loadToken) loading.value = false
  }
}

function toggleCreateForm() {
  createOpen.value = !createOpen.value
  if (createOpen.value) {
    sectionOpen.value = true
  }
  createError.value = ''
  actionError.value = ''
  if (createOpen.value) {
    deletingId.value = null
    cancelReset()
  }
}

function cancelCreate() {
  createOpen.value = false
  createName.value = ''
  createSummary.value = ''
  createCategory.value = 'custom'
  createInstructions.value = ''
  createError.value = ''
}

async function submitCreate() {
  if (creating.value) return
  const trimmedName = createName.value.trim()
  const trimmedInstructions = createInstructions.value.trim()
  if (!trimmedName) {
    createError.value = '请填写技能名称。'
    return
  }
  if (!trimmedInstructions) {
    createError.value = '请填写 Markdown 指令内容。'
    return
  }

  const wsId = props.workspaceId
  creating.value = true
  createError.value = ''
  actionError.value = ''

  try {
    const created = await createWorkspaceSkill(wsId, {
      name: trimmedName,
      summary: createSummary.value.trim(),
      category: createCategory.value,
      instructions: trimmedInstructions,
      enabled: true,
    })
    if (unmounted || wsId !== props.workspaceId) return
    skills.value = [
      ...skills.value.filter((item) => item.id !== created.id),
      created,
    ]
    cancelCreate()
    showStatus(`已创建并启用「${created.name}」`)
  } catch (cause) {
    if (unmounted || wsId !== props.workspaceId) return
    createError.value =
      cause instanceof ApiError ? cause.message : '创建技能失败，请稍后重试。'
  } finally {
    if (!unmounted) creating.value = false
  }
}

async function toggleSkill(skill: WorkspaceSkill) {
  if (isSkillBusy(skill.id) || resetBusyId.value === skill.id) {
    return
  }
  if (resettingId.value === skill.id) {
    cancelReset()
  }

  const wsId = props.workspaceId
  const prevEnabled = skill.enabled
  const nextEnabled = !prevEnabled

  actionError.value = ''
  const nextBusy = new Set(togglingIds.value)
  nextBusy.add(skill.id)
  togglingIds.value = nextBusy

  // Optimistic toggle
  skills.value = skills.value.map((item) =>
    item.id === skill.id ? { ...item, enabled: nextEnabled } : item,
  )

  try {
    const updated = await updateWorkspaceSkill(wsId, skill.id, {
      enabled: nextEnabled,
    })
    if (unmounted || wsId !== props.workspaceId) return
    skills.value = skills.value.map((item) =>
      item.id === skill.id ? updated : item,
    )
  } catch (cause) {
    if (unmounted || wsId !== props.workspaceId) return
    // Rollback on error
    skills.value = skills.value.map((item) =>
      item.id === skill.id ? { ...item, enabled: prevEnabled } : item,
    )
    actionError.value =
      cause instanceof ApiError
        ? cause.message
        : `切换「${skill.name}」状态失败，已恢复原状态。`
  } finally {
    if (!unmounted) {
      const cleared = new Set(togglingIds.value)
      cleared.delete(skill.id)
      togglingIds.value = cleared
    }
  }
}

function toggleExpandSkill(skill: WorkspaceSkill) {
  editError.value = ''
  actionError.value = ''
  if (expandedId.value === skill.id) {
    expandedId.value = null
    return
  }
  deletingId.value = null
  cancelReset()
  expandedId.value = skill.id
  populateEditDraft(skill)
}

function cancelEdit() {
  expandedId.value = null
  editError.value = ''
}

function hasEditChanges(skill: WorkspaceSkill): boolean {
  if (editInstructions.value.trim() !== skill.instructions.trim()) return true
  if (editSummary.value.trim() !== skill.summary.trim()) return true
  if (!skill.is_builtin) {
    if (editName.value.trim() !== skill.name.trim()) return true
    if (editCategory.value !== skill.category) return true
  }
  return false
}

async function submitEdit(skill: WorkspaceSkill) {
  if (savingEditId.value !== null || resetBusyId.value === skill.id) return
  if (resettingId.value === skill.id) {
    cancelReset()
  }
  const trimmedInstructions = editInstructions.value.trim()
  const trimmedName = editName.value.trim()

  if (!skill.is_builtin && !trimmedName) {
    editError.value = '技能名称不能为空。'
    return
  }
  if (!trimmedInstructions) {
    editError.value = 'Markdown 指令内容不能为空。'
    return
  }

  const wsId = props.workspaceId
  savingEditId.value = skill.id
  editError.value = ''
  actionError.value = ''

  try {
    const patch = skill.is_builtin
      ? {
          summary: editSummary.value.trim(),
          instructions: trimmedInstructions,
        }
      : {
          name: trimmedName,
          summary: editSummary.value.trim(),
          category: editCategory.value,
          instructions: trimmedInstructions,
        }
    const updated = await updateWorkspaceSkill(wsId, skill.id, patch)
    if (unmounted || wsId !== props.workspaceId) return
    skills.value = skills.value.map((item) =>
      item.id === skill.id ? updated : item,
    )
    expandedId.value = null
    showStatus(`已更新「${updated.name}」指令`)
  } catch (cause) {
    if (unmounted || wsId !== props.workspaceId) return
    editError.value =
      cause instanceof ApiError ? cause.message : '保存指令失败，请稍后重试。'
  } finally {
    if (!unmounted) savingEditId.value = null
  }
}

function requestResetSkill(skill: WorkspaceSkill) {
  if (!requestReset(skill)) return
  deletingId.value = null
  actionError.value = ''
}

async function confirmResetSkill(skill: WorkspaceSkill) {
  if (resetBusyId.value !== null) return
  const pending = confirmReset(skill)
  if (resetBusyId.value !== skill.id) return
  actionError.value = ''
  if (expandedId.value === skill.id) editError.value = ''

  const outcome = await pending
  if (unmounted) return
  if (outcome.status === 'restored') {
    const restored = outcome.skill
    skills.value = skills.value.map((item) =>
      item.id === restored.id ? restored : item,
    )
    if (expandedId.value === restored.id) {
      populateEditDraft(restored)
    }
    showStatus(`已恢复「${restored.name}」默认设置`)
  } else if (outcome.status === 'failed') {
    actionError.value = outcome.message
  }
}

function requestDeleteSkill(skillId: string) {
  deletingId.value = skillId
  cancelReset()
  if (expandedId.value === skillId) expandedId.value = null
  actionError.value = ''
}

async function confirmDeleteSkill(skill: WorkspaceSkill) {
  if (deleteBusyId.value !== null || skill.is_builtin) return
  const wsId = props.workspaceId
  deleteBusyId.value = skill.id
  actionError.value = ''

  try {
    await deleteWorkspaceSkill(wsId, skill.id)
    if (unmounted || wsId !== props.workspaceId) return
    skills.value = skills.value.filter((item) => item.id !== skill.id)
    deletingId.value = null
    if (expandedId.value === skill.id) expandedId.value = null
    showStatus(`已删除自定义技能「${skill.name}」`)
  } catch (cause) {
    if (unmounted || wsId !== props.workspaceId) return
    actionError.value =
      cause instanceof ApiError ? cause.message : '删除技能失败，请稍后重试。'
  } finally {
    if (!unmounted) deleteBusyId.value = null
  }
}

watch(
  () => props.workspaceId,
  (wsId) => {
    resetTransientState()
    if (wsId) void loadSkills(wsId)
  },
  { immediate: true },
)

onBeforeUnmount(() => {
  unmounted = true
  loadToken += 1
  invalidateReset()
  if (statusTimer) {
    clearTimeout(statusTimer)
    statusTimer = null
  }
})
</script>

<template>
  <section
    class="agent-rail-section ws-skills-section"
    aria-labelledby="ctx-skills-title"
  >
    <div class="agent-rail-label-row ws-skills-head">
      <button
        type="button"
        class="ws-skills-collapse-btn"
        :aria-expanded="sectionOpen"
        @click="sectionOpen = !sectionOpen"
      >
        <h3 id="ctx-skills-title" class="agent-rail-label">场景技能</h3>
        <span
          v-if="(!loading || skills.length) && !loadError"
          class="ws-skill-count-pill num"
        >
          已启用 {{ enabledCount }}/{{ skills.length }}
        </span>
        <ChevronDown
          :size="14"
          class="ws-skills-chevron"
          :class="{ 'is-open': sectionOpen }"
          aria-hidden="true"
        />
      </button>
      <button
        type="button"
        class="agent-rail-link-btn ws-skill-new-btn"
        :aria-expanded="createOpen"
        @click="toggleCreateForm"
      >
        <X v-if="createOpen" :size="12" aria-hidden="true" />
        <Plus v-else :size="12" aria-hidden="true" />
        {{ createOpen ? '收起' : '新建' }}
      </button>
    </div>

    <div v-if="sectionOpen || createOpen" class="ws-skills-body">
      <p
        v-if="actionError"
        class="ws-doc-feedback is-error ws-skill-feedback"
        role="alert"
      >
        <AlertCircle :size="14" aria-hidden="true" />
        <span>{{ actionError }}</span>
      </p>

      <p
        v-else-if="statusMessage"
        class="ws-doc-feedback is-success ws-skill-feedback"
        role="status"
      >
        <CheckCircle2 :size="14" aria-hidden="true" />
        <span>{{ statusMessage }}</span>
      </p>

      <!-- Inline Create Custom Skill Form -->
      <form
        v-if="createOpen"
        class="ws-skill-create-card"
        @submit.prevent="submitCreate"
      >
        <div class="ws-skill-form-head">
          <span class="ws-skill-form-title">
            <Sparkles :size="13" aria-hidden="true" />
            新建自定义技能
          </span>
        </div>

        <label class="ws-doc-field">
          <span>技能名称</span>
          <input
            v-model="createName"
            type="text"
            class="ws-doc-input"
            required
            maxlength="80"
            placeholder="例如 合租室友协议核查"
            :disabled="creating"
          />
        </label>

        <label class="ws-doc-field">
          <span>一句话简介（可选）</span>
          <input
            v-model="createSummary"
            type="text"
            class="ws-doc-input"
            maxlength="160"
            placeholder="例如 核查水电均摊、卫生轮值与转租约定"
            :disabled="creating"
          />
        </label>

        <div class="ws-doc-field">
          <span class="ws-doc-field-label">分类</span>
          <div class="ws-doc-type-group" role="group" aria-label="选择技能分类">
            <button
              v-for="cat in SKILL_CATEGORIES"
              :key="cat"
              type="button"
              class="ws-doc-type-pill"
              :aria-pressed="createCategory === cat"
              :disabled="creating"
              @click="createCategory = cat"
            >
              {{ skillCategoryLabels[cat] }}
            </button>
          </div>
        </div>

        <label class="ws-doc-field">
          <span>Markdown 指令内容</span>
          <textarea
            v-model="createInstructions"
            class="ws-doc-textarea ws-skill-textarea"
            rows="4"
            required
            maxlength="4000"
            placeholder="- 优先检查水电燃气均摊方式&#10;- 若发现模糊条款，给出逐条修改建议与谈判话术"
            :disabled="creating"
          />
        </label>

        <p v-if="createError" class="ws-doc-feedback is-error" role="alert">
          <AlertCircle :size="14" aria-hidden="true" />
          <span>{{ createError }}</span>
        </p>

        <div class="ws-skill-form-actions">
          <button
            type="button"
            class="secondary ws-skill-cancel-btn"
            :disabled="creating"
            @click="cancelCreate"
          >
            取消
          </button>
          <button
            type="submit"
            class="ws-skill-save-btn"
            :disabled="
              creating || !createName.trim() || !createInstructions.trim()
            "
          >
            <Loader2
              v-if="creating"
              :size="13"
              class="spin-icon"
              aria-hidden="true"
            />
            {{ creating ? '创建中…' : '创建并启用' }}
          </button>
        </div>
      </form>

      <!-- Loading / Error / Empty States -->
      <div
        v-if="loading && !skills.length"
        class="ws-doc-state ws-skill-state"
        role="status"
      >
        <Loader2 :size="15" class="spin-icon" aria-hidden="true" />
        <span>加载场景技能…</span>
      </div>

      <div v-else-if="loadError" class="ws-doc-load-error" role="alert">
        <p>{{ loadError }}</p>
        <button
          type="button"
          class="secondary ws-doc-retry-btn"
          @click="loadSkills(workspaceId)"
        >
          <RotateCcw :size="13" aria-hidden="true" />
          重试
        </button>
      </div>

      <p v-else-if="!skills.length" class="agent-rail-empty">
        当前工作区暂无场景技能，点击右上角「+ 新建」可添加自定义租房核查指令。
      </p>

      <!-- Skill Cards -->
      <ul v-else class="ws-skill-list" role="list">
        <li
          v-for="skill in skills"
          :key="skill.id"
          class="ws-skill-card"
          :class="{
            'is-enabled': skill.enabled,
            'is-deleting': deletingId === skill.id,
            'is-resetting': resettingId === skill.id,
          }"
        >
          <div class="ws-skill-card-top">
            <div class="ws-skill-card-copy">
              <p class="ws-skill-name">{{ skill.name }}</p>
              <div class="ws-skill-tags">
                <span v-if="skill.is_builtin" class="ws-skill-builtin-tag">
                  内置
                </span>
                <span class="ws-skill-cat-tag" :class="`is-${skill.category}`">
                  {{ skillCategoryLabels[skill.category] ?? skill.category }}
                </span>
              </div>
            </div>

            <button
              type="button"
              role="switch"
              class="skill-switch"
              :class="{ 'is-checked': skill.enabled }"
              :aria-checked="skill.enabled"
              :aria-label="`${skill.enabled ? '停用' : '启用'}技能：${skill.name}`"
              :disabled="isSkillBusy(skill.id) || resetBusyId === skill.id"
              @click="toggleSkill(skill)"
            >
              <span class="skill-switch-thumb" aria-hidden="true" />
            </button>
          </div>

          <p v-if="skill.summary" class="ws-skill-summary">
            {{ skill.summary }}
          </p>

          <!-- Two-step Inline Delete Confirm -->
          <div
            v-if="deletingId === skill.id"
            class="ws-doc-delete-confirm ws-skill-delete-confirm"
            role="alert"
          >
            <span>确认删除此技能？</span>
            <div class="ws-doc-delete-btns">
              <button
                type="button"
                class="agent-mini-danger"
                :disabled="deleteBusyId === skill.id"
                @click="confirmDeleteSkill(skill)"
              >
                {{ deleteBusyId === skill.id ? '删除中…' : '确认删除' }}
              </button>
              <button
                type="button"
                class="agent-mini-cancel"
                :disabled="deleteBusyId === skill.id"
                @click="deletingId = null"
              >
                取消
              </button>
            </div>
          </div>

          <!-- Two-step Inline Reset Confirm -->
          <div
            v-else-if="resettingId === skill.id"
            class="ws-skill-reset-confirm"
            role="alert"
          >
            <span>恢复默认将覆盖当前文案与启用状态，确认恢复？</span>
            <div class="ws-doc-delete-btns">
              <button
                type="button"
                class="ws-skill-reset-confirm-btn"
                :disabled="resetBusyId === skill.id"
                @click="confirmResetSkill(skill)"
              >
                <Loader2
                  v-if="resetBusyId === skill.id"
                  :size="12"
                  class="spin-icon"
                  aria-hidden="true"
                />
                {{ resetBusyId === skill.id ? '恢复中…' : '确认恢复' }}
              </button>
              <button
                type="button"
                class="agent-mini-cancel"
                :disabled="resetBusyId === skill.id"
                @click="cancelReset"
              >
                取消
              </button>
            </div>
          </div>

          <!-- Card Footer Actions -->
          <div v-else class="ws-skill-card-actions">
            <button
              type="button"
              class="ws-skill-disclosure-btn"
              :aria-expanded="expandedId === skill.id"
              :disabled="resetBusyId === skill.id"
              @click="toggleExpandSkill(skill)"
            >
              <span>{{
                expandedId === skill.id ? '收起指令' : '查看/编辑指令'
              }}</span>
              <ChevronDown
                :size="13"
                class="ws-skill-chevron"
                :class="{ 'is-open': expandedId === skill.id }"
                aria-hidden="true"
              />
            </button>

            <button
              v-if="canResetWorkspaceSkillToDefault(skill)"
              type="button"
              class="ws-skill-reset-btn"
              :aria-label="`恢复默认技能：${skill.name}`"
              :disabled="resetBusyId !== null || isSkillBusy(skill.id)"
              @click="requestResetSkill(skill)"
            >
              <RotateCcw :size="12" aria-hidden="true" />
              恢复默认
            </button>

            <button
              v-else-if="!skill.is_builtin"
              type="button"
              class="ws-skill-delete-btn"
              :aria-label="`删除技能：${skill.name}`"
              :disabled="deleteBusyId !== null"
              @click="requestDeleteSkill(skill.id)"
            >
              <Trash2 :size="12" aria-hidden="true" />
              删除
            </button>
          </div>

          <!-- Expandable Instruction Editor -->
          <form
            v-if="expandedId === skill.id"
            class="ws-skill-editor"
            @submit.prevent="submitEdit(skill)"
          >
            <template v-if="!skill.is_builtin">
              <label class="ws-doc-field">
                <span>技能名称</span>
                <input
                  v-model="editName"
                  type="text"
                  class="ws-doc-input"
                  required
                  maxlength="80"
                  :disabled="savingEditId === skill.id"
                />
              </label>

              <div class="ws-doc-field">
                <span class="ws-doc-field-label">分类</span>
                <div
                  class="ws-doc-type-group"
                  role="group"
                  aria-label="修改技能分类"
                >
                  <button
                    v-for="cat in SKILL_CATEGORIES"
                    :key="cat"
                    type="button"
                    class="ws-doc-type-pill"
                    :aria-pressed="editCategory === cat"
                    :disabled="savingEditId === skill.id"
                    @click="editCategory = cat"
                  >
                    {{ skillCategoryLabels[cat] }}
                  </button>
                </div>
              </div>
            </template>

            <label class="ws-doc-field">
              <span>一句话简介</span>
              <input
                v-model="editSummary"
                type="text"
                class="ws-doc-input"
                maxlength="160"
                placeholder="简短描述适用场景"
                :disabled="
                  savingEditId === skill.id || resetBusyId === skill.id
                "
              />
            </label>

            <label class="ws-doc-field">
              <span>Markdown 指令内容</span>
              <textarea
                v-model="editInstructions"
                class="ws-doc-textarea ws-skill-textarea"
                rows="5"
                required
                maxlength="4000"
                :disabled="
                  savingEditId === skill.id || resetBusyId === skill.id
                "
              />
            </label>

            <p v-if="editError" class="ws-doc-feedback is-error" role="alert">
              <AlertCircle :size="14" aria-hidden="true" />
              <span>{{ editError }}</span>
            </p>

            <div class="ws-skill-form-actions">
              <button
                type="button"
                class="secondary ws-skill-cancel-btn"
                :disabled="
                  savingEditId === skill.id || resetBusyId === skill.id
                "
                @click="cancelEdit"
              >
                取消
              </button>
              <button
                type="submit"
                class="ws-skill-save-btn"
                :disabled="
                  savingEditId === skill.id ||
                  resetBusyId === skill.id ||
                  !editInstructions.trim() ||
                  (!skill.is_builtin && !editName.trim()) ||
                  !hasEditChanges(skill)
                "
              >
                <Loader2
                  v-if="savingEditId === skill.id"
                  :size="13"
                  class="spin-icon"
                  aria-hidden="true"
                />
                {{ savingEditId === skill.id ? '保存中…' : '保存指令' }}
              </button>
            </div>
          </form>
        </li>
      </ul>
    </div>
  </section>
</template>
