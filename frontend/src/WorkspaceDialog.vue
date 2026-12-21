<script setup lang="ts">
import { FolderKanban, Trash2, X } from 'lucide-vue-next'
import { computed, ref, useId } from 'vue'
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

        <footer class="dialog-actions workspace-dialog-footer">
          <div class="workspace-danger-zone">
            <template v-if="isEditing && canDelete">
              <div
                v-if="confirmingDelete"
                class="workspace-delete-confirm"
                role="alert"
              >
                <span>确认删除此工作区？</span>
                <button
                  type="button"
                  class="workspace-delete-confirm-btn"
                  :disabled="busy"
                  @click="confirmRemove"
                >
                  {{ deleting ? '删除中…' : '确认删除' }}
                </button>
                <button
                  type="button"
                  class="secondary workspace-delete-cancel-btn"
                  :disabled="busy"
                  @click="confirmingDelete = false"
                >
                  取消
                </button>
              </div>
              <button
                v-else
                type="button"
                class="secondary workspace-delete-trigger"
                :disabled="busy"
                @click="confirmingDelete = true"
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
