<script setup lang="ts">
import { X } from 'lucide-vue-next'
import { fieldLabels, formatFieldValue } from './listingDisplay'
import { ref } from 'vue'
import {
  correctListing,
  displaySourceRent,
  type CorrectionField,
  type Listing,
} from './listings'
import { useModalDialog } from './useModalDialog'

const props = defineProps<{ listing: Listing }>()
const emit = defineEmits<{ saved: [listing: Listing]; closed: [] }>()
const saving = ref(false)
const message = ref('')
const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(
  () => emit('closed'),
  () => !saving.value,
)

const fields: {
  key: CorrectionField
  min?: number
  max?: number
  required?: boolean
}[] = [
  {
    key: 'monthly_rent_cny',
    min: 1,
    max: 4294967295,
    required: true,
  },
  { key: 'min_lease_months', min: 1, max: 65535 },
  { key: 'address' },
  {
    key: 'monthly_management_fee_cny',
    min: 0,
    max: 4294967295,
  },
  {
    key: 'agency_fee_cny',
    min: 0,
    max: 4294967295,
  },
  { key: 'deposit_cny', min: 0, max: 4294967295 },
]

function sourceValue(field: CorrectionField) {
  const confirmation = props.listing.confirmed_fields[field]
  return confirmation ? confirmation.source_value : props.listing[field]
}

async function submit(event: SubmitEvent) {
  if (saving.value) return
  const data = new FormData(event.currentTarget as HTMLFormElement)
  const changes = Object.fromEntries(
    fields.flatMap(({ key }) => {
      const text = String(data.get(key)).trim()
      const value = text === '' ? null : key === 'address' ? text : Number(text)
      return value === props.listing[key] ? [] : [[key, value]]
    }),
  )
  if (Object.keys(changes).length === 0) {
    message.value = '当前没有需要保存的修改。'
    return
  }

  saving.value = true
  message.value = ''
  try {
    emit('saved', await correctListing(props.listing.id, changes))
    close()
  } catch {
    message.value = '修正保存失败，请稍后重试。'
  } finally {
    saving.value = false
  }
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal correction-dialog"
    aria-labelledby="correction-title"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 id="correction-title">核对房源信息</h2>
        <p class="muted">{{ listing.title }}</p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭核对房源信息"
        :disabled="saving"
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>
    <p class="muted">可选项留空表示未知，填写 0 表示已知金额为零。</p>
    <form @submit.prevent="submit">
      <fieldset :disabled="saving">
        <legend class="visually-hidden">房源费用、租期及地址</legend>
        <div class="form-grid correction-grid">
          <div
            v-for="field in fields"
            :key="field.key"
            :class="{ 'wide-field': field.key === 'address' }"
          >
            <label>
              {{ fieldLabels[field.key]
              }}{{
                field.key === 'address'
                  ? ''
                  : field.key === 'min_lease_months'
                    ? '（月）'
                    : '（元）'
              }}
              <input
                :name="field.key"
                :type="field.key === 'address' ? 'text' : 'number'"
                :inputmode="field.key === 'address' ? undefined : 'numeric'"
                :maxlength="field.key === 'address' ? 200 : undefined"
                :min="field.min"
                :max="field.max"
                :required="field.required"
                :value="listing[field.key] ?? ''"
                :aria-describedby="`source-${field.key}`"
              />
            </label>
            <div :id="`source-${field.key}`" class="correction-notes">
              <span
                v-if="listing.confirmed_fields[field.key]"
                class="badge badge-success"
              >
                已确认 ·
                {{ formatFieldValue(field.key, listing[field.key]) }}
              </span>
              <span class="field-note">
                <template
                  v-if="
                    field.key === 'monthly_rent_cny' && listing.external_source
                  "
                >
                  平台报价 ·
                  {{ displaySourceRent(listing.external_source) }} 元/月
                </template>
                <template v-else>
                  来源记录 ·
                  {{ formatFieldValue(field.key, sourceValue(field.key)) }}
                </template>
              </span>
            </div>
          </div>
        </div>
        <div class="form-actions">
          <button type="submit">{{ saving ? '正在保存…' : '保存修正' }}</button>
          <button type="button" class="secondary" @click="close">取消</button>
        </div>
      </fieldset>
      <p v-if="message" class="form-feedback form-error" role="alert">
        {{ message }}
      </p>
    </form>
  </dialog>
</template>
