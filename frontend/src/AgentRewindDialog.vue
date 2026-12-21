<script setup lang="ts">
import { computed, nextTick, onMounted, ref, useTemplateRef } from 'vue'
import {
  MAX_EXCLUDED_LISTINGS,
  type RewindPreview,
  type RewindResponse,
  type RewindTarget,
} from './agent'
import { undoKey, describeUndo, useRewindReview } from './session/rewindReview'
import { ApiError } from './http'

type Mode = 'draft' | 'resend'
const props = defineProps<{
  target: RewindTarget
  load: (target: RewindTarget) => Promise<RewindPreview | null>
  confirm: (
    target: RewindTarget,
    version: string,
    mode: Mode,
    text: string,
    undoActionIds: string[],
    undoListingIds: string[],
    excludeListingIds: string[],
  ) => Promise<RewindResponse | null>
  action: Mode | null
  error: string
}>()
const emit = defineEmits<{ cancel: [] }>()
const dialog = useTemplateRef<HTMLDialogElement>('dialog')
const {
  preview,
  changes,
  draft,
  hadImages,
  selected,
  undoListings,
  excluded,
  canExclude,
  toggleExcluded,
  canSelect,
  toggle,
  present: review,
} = useRewindReview()
const options = computed(() => {
  const items = preview.value?.undo_options ?? []
  const positions = new Map(
    items.map((item, index) => [item.action_id, index + 1]),
  )
  return items.map((option) => ({
    option,
    ...describeUndo(option),
    requiredPositions: option.requires
      .map((id) => positions.get(id))
      .join('、'),
  }))
})
const impactsPanel = useTemplateRef<HTMLDivElement>('impactsPanel')
const loading = ref(false)
const loadError = ref('')

const impacts = computed(() => [
  { title: '将删除的消息', items: preview.value?.messages },
  { title: '将失效的审批卡', items: preview.value?.invalidated_cards },
  { title: '已生效变更', items: preview.value?.applied_changes },
])

function present(value: RewindPreview) {
  review(value)
  void nextTick(() => {
    dialog.value?.focus()
    if (impactsPanel.value) impactsPanel.value.scrollTop = 0
    if (dialog.value) dialog.value.scrollTop = 0
  })
}

async function refresh() {
  if (loading.value || props.action) return
  loading.value = true
  loadError.value = ''
  try {
    const value = await props.load(props.target)
    if (value) present(value)
    else emit('cancel')
  } catch (cause) {
    loadError.value =
      cause instanceof ApiError ? cause.message : '无法加载回退预览，请重试。'
  } finally {
    loading.value = false
  }
}

async function apply(mode: Mode) {
  const current = preview.value
  if (
    !current ||
    current.verifying ||
    loading.value ||
    props.action ||
    loadError.value
  )
    return
  const result = await props.confirm(
    props.target,
    current.version,
    mode,
    draft.value,
    [...selected.value],
    [...undoListings.value],
    [...excluded.value],
  )
  if (result && 'preview' in result) present(result.preview)
}

onMounted(() => {
  dialog.value?.showModal()
  void refresh()
})
</script>

<template>
  <dialog
    ref="dialog"
    class="rewind-dialog"
    aria-labelledby="rewind-title"
    @cancel.prevent="!action && emit('cancel')"
  >
    <div class="agent-edit-card">
      <h2 id="rewind-title">回退并重新编辑</h2>
      <p class="agent-edit-notice">
        确认后将停止原任务，删除所选消息及之后的对话、搜索结果和工具轨迹。未勾选的工作区变更会保留。
      </p>
      <p v-if="loading" role="status">正在加载回退预览…</p>
      <p v-else-if="loadError || error" role="alert" class="agent-edit-error">
        {{ loadError || error }}
      </p>
      <template v-if="preview">
        <p v-if="preview.verifying" role="status">
          正在核实已受理的写入。请刷新预览，核对结果后再确认。
        </p>
        <p v-if="changes.length" role="alert">
          {{
            preview.selection_error ? '所选变更未生效' : '回退影响已更新'
          }}，已清空勾选，请重新核对并选择。
        </p>
        <div
          ref="impactsPanel"
          class="impacts"
          tabindex="0"
          role="region"
          aria-label="回退影响"
        >
          <ul v-if="changes.length">
            <li v-for="change in changes" :key="change">{{ change }}</li>
          </ul>
          <section v-if="options.length">
            <h3>选择要撤销的变更（从新到旧）</h3>
            <p
              v-if="options.some((row) => row.option.tool === 'manage_viewing')"
            >
              时段均为北京时间。连续撤销同一预约时，以所选最早一项的撤销结果为准。仅更新本地日程，不会联系房东或中介。
            </p>
            <p v-if="options.some((row) => row.option.listing_id)">
              撤销保存会删除所选候选房源。仅本次排除会保留房源和关联记录，只在本次重新推荐时跳过，不影响以后找房。两项互斥。
            </p>
            <div v-for="(row, index) in options" :key="undoKey(row.option)">
              <label class="undo-row">
                <input
                  type="checkbox"
                  :checked="
                    row.option.listing_id
                      ? undoListings.includes(row.option.listing_id)
                      : selected.includes(row.option.action_id)
                  "
                  :disabled="
                    !!action ||
                    loading ||
                    preview.verifying ||
                    !canSelect(row.option)
                  "
                  @change="toggle(row.option)"
                />
                <span>
                  <strong>{{ index + 1 }}. {{ row.change }}</strong>
                  <span v-if="row.option.listing_id">撤销保存</span>
                  <span>当前：{{ row.current }}</span>
                  <span>撤销后：{{ row.restore }}</span>
                  <span v-if="row.warning">{{ row.warning }}</span>
                  <span v-if="row.option.blocked_reason"
                    >不可撤销：{{ row.option.blocked_reason }}</span
                  >
                  <span v-else-if="row.option.requires.length"
                    >需同时勾选第
                    {{ row.requiredPositions }}
                    项</span
                  >
                </span>
              </label>
              <label
                v-if="row.option.listing_id && row.option.current"
                class="undo-row"
              >
                <input
                  type="checkbox"
                  :checked="excluded.includes(row.option.listing_id)"
                  :disabled="
                    !!action ||
                    loading ||
                    preview.verifying ||
                    !canExclude(row.option.listing_id)
                  "
                  @change="toggleExcluded(row.option)"
                />
                <span>仅本次排除 · {{ row.current }}</span>
              </label>
            </div>
          </section>
          <section v-for="group in impacts" :key="group.title">
            <h3>{{ group.title }}（{{ group.items?.length }}）</h3>
            <ul v-if="group.items?.length">
              <li v-for="(item, index) in group.items" :key="index">
                {{ item }}
              </li>
            </ul>
            <p v-else>无</p>
          </section>
        </div>
        <p v-if="options.length" role="status">
          <span v-if="selected.length || undoListings.length"
            >回退时一并撤销
            {{ selected.length + undoListings.length }} 项变更（含撤销保存
            {{ undoListings.length }} 套）</span
          >
          <span v-else>只回退对话，保留全部工作区变更</span>
          <span v-if="excluded.length"
            >，仅本次排除 {{ excluded.length }} 套<span
              v-if="excluded.length === MAX_EXCLUDED_LISTINGS"
              >（已达上限）</span
            ></span
          >
        </p>
        <label for="rewind-text">重新编辑消息</label>
        <textarea
          id="rewind-text"
          v-model="draft"
          class="agent-edit-textarea"
          rows="3"
          maxlength="2000"
          aria-label="修改要重新发送的消息"
          :disabled="!!action"
        />
        <p v-if="hadImages" class="agent-edit-image-note">
          原消息含房源图片，如需带图，请撤回到输入框后重新上传。
        </p>
      </template>
      <div class="agent-edit-actions">
        <button
          type="button"
          class="agent-edit-cancel-btn"
          :disabled="!!action"
          @click="emit('cancel')"
        >
          取消
        </button>
        <button
          v-if="loadError || preview?.verifying"
          type="button"
          class="secondary"
          :disabled="loading"
          @click="refresh"
        >
          刷新预览
        </button>
        <template v-else-if="preview">
          <button
            type="button"
            class="secondary agent-edit-draft-btn"
            :disabled="!!action || loading"
            @click="apply('draft')"
          >
            {{ action === 'draft' ? '撤回中…' : '撤回到输入框' }}
          </button>
          <button
            type="button"
            class="agent-edit-submit-btn"
            :disabled="!!action || loading || !draft.trim()"
            @click="apply('resend')"
          >
            {{ action === 'resend' ? '回退中…' : '回退并重发' }}
          </button>
        </template>
      </div>
    </div>
  </dialog>
</template>

<style scoped>
.rewind-dialog {
  width: min(38rem, calc(100% - 2rem));
  max-height: 90dvh;
  margin: auto;
  padding: 0;
  border: 0;
  border-radius: var(--radius-card);
  background: var(--surface-elevated);
  color: var(--ink);
}
.rewind-dialog::backdrop {
  background: rgb(0 0 0 / 40%);
}
.agent-edit-card {
  grid-template-columns: minmax(0, 1fr);
}
h2 {
  font-size: 1.1rem;
}
.impacts {
  max-height: 32dvh;
  overflow: auto;
  overflow-wrap: anywhere;
  background: var(--surface-subtle);
  border-radius: var(--radius-control);
  padding: 0.75rem;
  font-size: 0.86rem;
}
.undo-row {
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  padding: 0.6rem 0;
  line-height: 1.5;
  cursor: pointer;
}
.undo-row input {
  flex: none;
  width: 1rem;
  height: 1rem;
  margin-top: 0.15rem;
}
.undo-row span {
  display: block;
  min-width: 0;
}
.undo-row:has(:disabled) {
  cursor: default;
}
h3 {
  font-size: 0.88rem;
  margin: 0 0 0.3rem;
}
section + section {
  margin-top: 0.75rem;
}
ul {
  margin: 0;
  padding-left: 1.25rem;
  white-space: pre-wrap;
}
</style>
