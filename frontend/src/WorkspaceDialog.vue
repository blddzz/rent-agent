<script setup lang="ts">
import { FolderKanban, Trash2, X } from 'lucide-vue-next'
import { computed, nextTick, ref, useId, useTemplateRef } from 'vue'
import { ApiError } from './http'
import { useModalDialog } from './useModalDialog'
import {
  createWorkspace,
  deleteWorkspace,
  updateWorkspace,
  type Workspace,
} from './workspaces'

const props = defineProps<{
  workspace: Workspace | null
  canDelete: boolean
}>()

const emit = defineEmits<{
  saved: [workspace: Workspace, isNew: boolean]
  deleted: [workspaceId: string]
  closed: []
}>()

const quickCities = [
  '杭州',
  '上海',
  '北京',
  '深圳',
  '广州',
  '成都',
  '南京',
  '苏州',
] as const

const titleId = useId()
const deleteTitleId = useId()
const deleteDescId = useId()
const deleteTriggerBtn = useTemplateRef<HTMLButtonElement>('deleteTriggerBtn')
const cancelDeleteBtn = useTemplateRef<HTMLButtonElement>('cancelDeleteBtn')
const isEditing = computed(() => props.workspace !== null)

const name = ref(props.workspace?.name ?? '')
const city = ref(props.workspace?.city ?? '')
const maxRent = ref<string | number>(
  props.workspace?.max_monthly_rent_cny != null
    ? String(props.workspace.max_monthly_rent_cny)
    : '',
)
const leaseMonths = ref<string | number>(
  props.workspace?.lease_months != null
    ? String(props.workspace.lease_months)
    : '',
)
const destinationAddress = ref(props.workspace?.destination_address ?? '')
const preferencesText = ref(props.workspace?.preferences_text ?? '')

const saving = ref(false)
const confirmingDelete = ref(false)
const deleting = ref(false)
const error = ref('')

const busy = computed(() => saving.value || deleting.value)

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('closed'),
  () => !busy.value,
)

function parseOptionalInt(raw: string): number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  const value = Number(trimmed)
  return Number.isInteger(value) && value > 0 ? value : null
}

function selectQuickCity(option: string) {
  city.value = city.value.trim() === option ? '' : option
}

async function submit() {
  if (busy.value) return
  const trimmedName = name.value.trim()
  if (!trimmedName) {
    error.value = '请填写工作区名称。'
    return
  }

  const rentRaw = String(maxRent.value ?? '').trim()
  const parsedRent = parseOptionalInt(rentRaw)
  if (rentRaw && parsedRent === null) {
    error.value = '月租预算上限需为大于 0 的整数。'
    return
  }

  const leaseRaw = String(leaseMonths.value ?? '').trim()
  const parsedLease = parseOptionalInt(leaseRaw)
  if (leaseRaw && (parsedLease === null || parsedLease > 120)) {
    error.value = '计划租期需为 1 到 120 之间的整数。'
    return
  }

  saving.value = true
  error.value = ''
  const payload = {
    name: trimmedName,
    city: city.value.trim() || null,
    max_monthly_rent_cny: parsedRent,
    lease_months: parsedLease,
    destination_address: destinationAddress.value.trim() || null,
    preferences_text: preferencesText.value.trim(),
  }

  try {
    const saved = props.workspace
      ? await updateWorkspace(props.workspace.id, payload)
      : await createWorkspace(payload)
    emit('saved', saved, !props.workspace)
    close()
  } catch (cause) {
    error.value =
      cause instanceof ApiError ? cause.message : '保存失败，请稍后重试。'
  } finally {
    saving.value = false
  }
}

async function openDeleteConfirm() {
  if (!props.workspace || busy.value || !props.canDelete) return
  confirmingDelete.value = true
  await nextTick()
  cancelDeleteBtn.value?.focus()
}

async function cancelDeleteConfirm() {
  if (busy.value) return
  confirmingDelete.value = false
  await nextTick()
  deleteTriggerBtn.value?.focus()
}

async function confirmRemove() {
  if (!props.workspace || busy.value || !props.canDelete) return
  deleting.value = true
  error.value = ''
  try {
    await deleteWorkspace(props.workspace.id)
    emit('deleted', props.workspace.id)
    close()
  } catch (cause) {
    error.value =
      cause instanceof ApiError ? cause.message : '删除失败，请稍后重试。'
    confirmingDelete.value = false
  } finally {
    deleting.value = false
  }
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal workspace-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 :id="titleId" class="icon-heading">
          <FolderKanban :size="20" aria-hidden="true" />
          {{ isEditing ? '编辑工作区' : '新建找房工作区' }}
        </h2>
        <p class="muted">
          按找房计划隔离对话、候选房源与看房日程，条件会自动同步到助手上下文。
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭工作区设置"
        :disabled="busy"
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <form @submit.prevent="submit">
      <fieldset :disabled="busy">
        <legend class="visually-hidden">工作区信息</legend>
        <div class="form-grid">
          <label class="wide-field">
            工作区名称
            <input
              v-model="name"
              name="name"
              type="text"
              required
              maxlength="80"
              pattern=".*\S.*"
              placeholder="例如 2026 杭州找房"
            />
          </label>

          <div class="wide-field workspace-city-field">
            <label>
              目标城市（可选）
              <input
                v-model="city"
                name="city"
                type="text"
                maxlength="40"
                placeholder="例如 杭州"
              />
            </label>
            <div
              class="workspace-quick-cities"
              role="group"
              aria-label="快捷城市"
            >
              <button
                v-for="option in quickCities"
                :key="option"
                type="button"
                class="chip workspace-city-chip"
                :aria-pressed="city.trim() === option"
                @click="selectQuickCity(option)"
              >
                {{ option }}
              </button>
            </div>
          </div>

          <label>
            月租预算上限（元/月，可选）
            <input
              v-model="maxRent"
              name="max_monthly_rent_cny"
              type="number"
              inputmode="numeric"
              class="no-spinner"
              min="1"
              max="4294967295"
              placeholder="例如 4000"
            />
          </label>

          <label>
            计划租期（个月，可选）
            <input
              v-model="leaseMonths"
              name="lease_months"
              type="number"
              inputmode="numeric"
              class="no-spinner"
              min="1"
              max="120"
              placeholder="例如 12"
            />
          </label>

          <label class="wide-field">
            通勤目的地地址（可选）
            <input
              v-model="destinationAddress"
              name="destination_address"
              type="text"
              maxlength="120"
              placeholder="例如 杭州东站 / 阿里巴巴西溪园区"
            />
          </label>

          <label class="note-field">
            租房偏好档案（可选）
            <textarea
              v-model="preferencesText"
              name="preferences_text"
              rows="3"
              maxlength="1000"
              placeholder="例如 不接受一楼/顶楼、必须独立卫浴、民水民电、近地铁步行10分钟内"
            />
            <span class="field-note">
              助手将在本工作区的所有对话中参考这些偏好。
            </span>
          </label>
        </div>

        <p v-if="error" class="form-feedback form-error" role="alert">
          {{ error }}
        </p>

        <section
          v-if="isEditing && canDelete && confirmingDelete && workspace"
          class="workspace-delete-confirm workspace-delete-panel"
          role="group"
          :aria-labelledby="deleteTitleId"
          :aria-describedby="deleteDescId"
        >
          <div class="workspace-delete-warning" role="alert">
            <p :id="deleteTitleId" class="workspace-delete-title">
              确认删除工作区“{{ workspace.name }}”？
            </p>
            <ul class="workspace-delete-counts">
              <li>候选房源：{{ workspace.listing_count }} 套</li>
              <li>
                未归档会话：{{ workspace.session_count }}
                个（不含已归档；已归档会话也将一并删除）
              </li>
              <li>
                待审批相关记录：{{ workspace.pending_count }}（未归档范围）
              </li>
            </ul>
            <p :id="deleteDescId" class="workspace-delete-detail">
              同时删除以下全部关联数据：会话（含已归档会话、任务、消息与审批记录）、候选房源、工作区文档、工作区技能、决策记忆、看房草稿、已确认的看房预约及在租核验记录。应用内不可恢复，请核对后再确认删除。
            </p>
          </div>
          <div class="workspace-delete-actions">
            <button
              ref="cancelDeleteBtn"
              type="button"
              class="secondary workspace-delete-cancel-btn"
              :disabled="busy"
              @click="cancelDeleteConfirm"
            >
              取消
            </button>
            <button
              type="button"
              class="workspace-delete-confirm-btn"
              :disabled="busy"
              @click="confirmRemove"
            >
              {{ deleting ? '删除中…' : '确认删除' }}
            </button>
          </div>
        </section>

        <footer class="dialog-actions workspace-dialog-footer">
          <div class="workspace-danger-zone">
            <template v-if="isEditing && canDelete">
              <button
                v-if="!confirmingDelete"
                ref="deleteTriggerBtn"
                type="button"
                class="secondary workspace-delete-trigger"
                :disabled="busy"
                @click="openDeleteConfirm"
              >
                <Trash2 :size="15" aria-hidden="true" />
                删除工作区
              </button>
            </template>
            <span v-else-if="isEditing" class="field-note">
              至少保留一个工作区
            </span>
          </div>

          <div class="workspace-submit-actions">
            <button
              type="button"
              class="secondary"
              :disabled="busy"
              @click="close"
            >
              取消
            </button>
            <button type="submit" :disabled="busy || !name.trim()">
              {{ saving ? '保存中…' : isEditing ? '保存修改' : '创建工作区' }}
            </button>
          </div>
        </footer>
      </fieldset>
    </form>
  </dialog>
</template>

<style scoped>
.workspace-delete-panel {
  display: grid;
  gap: 0.65rem;
  margin-top: 0.9rem;
  padding: 0.85rem 0.95rem;
  border: 1px solid var(--error-border);
  border-radius: 12px;
  background: var(--error-soft);
  font-weight: 400;
}

.workspace-delete-warning {
  display: grid;
  gap: 0.45rem;
  color: var(--error-text);
  overflow-wrap: anywhere;
}

.workspace-delete-title {
  margin: 0;
  font-size: 0.92rem;
  font-weight: 700;
}

.workspace-delete-counts {
  margin: 0;
  padding-left: 1.2rem;
  display: grid;
  gap: 0.2rem;
  font-size: 0.84rem;
}

.workspace-delete-detail {
  margin: 0;
  font-size: 0.83rem;
  line-height: 1.5;
}

.workspace-delete-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 0.5rem;
}

@media (max-width: 640px) {
  .workspace-delete-actions {
    justify-content: stretch;
  }

  .workspace-delete-actions button {
    flex: 1 1 8rem;
    min-height: 40px;
  }
}
</style>
