<script setup lang="ts">
import { X } from 'lucide-vue-next'
import { ref } from 'vue'
import { createListing } from './listings'
import { useModalDialog } from './useModalDialog'

const props = defineProps<{
  filtered: boolean
  workspaceId: string
  defaultCity?: string
}>()
const emit = defineEmits<{ imported: [message: string]; closed: [] }>()
const saving = ref(false)
const error = ref('')
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('closed'),
  () => !saving.value,
)

async function submit(event: SubmitEvent) {
  if (saving.value) return

  const form = event.currentTarget as HTMLFormElement
  const fields = new FormData(form)
  saving.value = true
  error.value = ''
  try {
    const listing = await createListing(
      {
        title: String(fields.get('title')).trim(),
        city: String(fields.get('city')).trim(),
        district: String(fields.get('district')).trim() || null,
        layout: String(fields.get('layout')).trim() || null,
        area_sqm: Number(fields.get('area_sqm')) || null,
        monthly_rent_cny: Number(fields.get('monthly_rent_cny')),
        min_lease_months: Number(fields.get('min_lease_months')) || null,
        source_note: String(fields.get('source_note')).trim()
          ? String(fields.get('source_note'))
          : null,
      },
      props.workspaceId,
    )
    emit(
      'imported',
      `已添加「${listing.title}」。${props.filtered ? '可选择“查看全部”浏览完整候选列表。' : ''}`,
    )
    close()
  } catch {
    error.value = '房源保存失败，请稍后重试。'
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal"
    aria-labelledby="import-title"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 id="import-title">添加房源</h2>
        <p class="muted">保存到候选列表，选填信息可稍后核对。</p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭添加房源"
        :disabled="saving"
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>
    <form @submit.prevent="submit">
      <fieldset :disabled="saving">
        <legend class="visually-hidden">填写候选房源</legend>
        <div class="form-grid">
          <label>
            房源名称
            <input
              name="title"
              type="text"
              required
              maxlength="120"
              pattern=".*\S.*"
            />
          </label>
          <label>
            所在城市
            <input
              name="city"
              type="text"
              :value="props.defaultCity ?? ''"
              required
              maxlength="40"
              pattern=".*\S.*"
            />
          </label>
          <label>
            月租（元）
            <input
              name="monthly_rent_cny"
              type="number"
              inputmode="numeric"
              required
              min="1"
              max="4294967295"
            />
          </label>
          <label>
            最短租期（月，可选）
            <input
              name="min_lease_months"
              type="number"
              inputmode="numeric"
              min="1"
              max="65535"
            />
          </label>
          <label>
            区域（可选）
            <input name="district" type="text" maxlength="40" />
          </label>
          <label>
            户型（可选）
            <input name="layout" type="text" maxlength="40" />
          </label>
          <label>
            面积（㎡，可选）
            <input
              name="area_sqm"
              type="number"
              inputmode="numeric"
              min="1"
              max="65535"
            />
          </label>
          <label class="note-field">
            来源备注（可选）
            <textarea
              name="source_note"
              rows="2"
              maxlength="500"
              placeholder="例如 房源链接或中介提供的信息"
            />
          </label>
        </div>
        <div class="form-actions">
          <button type="submit">
            {{ saving ? '正在保存…' : '添加到候选' }}
          </button>
          <button type="button" class="secondary" @click="close">取消</button>
        </div>
      </fieldset>
      <p v-if="error" class="form-feedback form-error" role="alert">
        {{ error }}
      </p>
    </form>
  </dialog>
</template>
