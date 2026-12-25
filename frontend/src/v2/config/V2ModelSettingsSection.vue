<script setup lang="ts">
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  RotateCcw,
  ShieldCheck,
} from 'lucide-vue-next'
import { computed, onBeforeUnmount, reactive, ref, useId, watch } from 'vue'
import { isAbortError } from '../../http'
import { ModelSettingsApiError, saveV2ModelSettings } from './api'
import {
  buildChatSettingsEnablePayload,
  buildVectorSettingsEnablePayload,
} from './sanitize'
import type {
  ChatSettingsPayload,
  ModelProviderKind,
  ModelSettingsKind,
  SafeModelSettingsStatus,
  VectorSettingsPayload,
} from './types'

type SubmitMode = 'enable' | 'disable'
type PreparedSubmission =
  | {
      ok: true
      payload: ChatSettingsPayload | VectorSettingsPayload
      successMessage: (next: SafeModelSettingsStatus) => string
      fallbackError: string
    }
  | { ok: false; error: string }

const props = defineProps<{
  status: SafeModelSettingsStatus | null
  statusLoading: boolean
  statusError: string
}>()

const emit = defineEmits<{
  updated: [status: SafeModelSettingsStatus, kind: ModelSettingsKind]
  retryStatus: []
}>()

const bodyId = useId()
const chatProviderId = useId()
const chatUrlId = useId()
const chatModelId = useId()
const chatKeyId = useId()
const vectorUrlId = useId()
const vectorModelId = useId()
const vectorKeyId = useId()
const vectorConsentId = useId()
const rerankUrlId = useId()
const rerankModelId = useId()

const expanded = ref(false)

const chatProvider = ref<ModelProviderKind>('responses')
const chatUrl = ref('')
const chatModel = ref('')
const chatApiKey = ref('')

const vectorUrl = ref('')
const vectorModel = ref('')
const vectorApiKey = ref('')
const vectorConsent = ref(false)
const rerankUrl = ref('')
const rerankModel = ref('')

// Share one saving state across both cards so concurrent saves cannot race.
const savingKind = ref<ModelSettingsKind | null>(null)
const saving = computed(() => savingKind.value !== null)
const errors = reactive<Record<ModelSettingsKind, string>>({
  chat: '',
  vector: '',
})
const successes = reactive<Record<ModelSettingsKind, string>>({
  chat: '',
  vector: '',
})

let saveAbort: AbortController | null = null
let disposed = false

const chatStatusLabel = computed(() => {
  if (!props.status) return '待确认'
  if (props.status.chatEnabled === null) return '沿用旧配置'
  return props.status.chatEnabled ? '已启用' : '已停用'
})

const vectorStatusLabel = computed(() => {
  if (!props.status) return '待确认'
  if (!props.status.vectorEnabled) return '本地检索'
  return props.status.rerankEnabled ? '已启用（含重排序）' : '已启用在线向量'
})

function clearServiceSecrets(kind: ModelSettingsKind) {
  if (kind === 'chat') {
    chatApiKey.value = ''
  } else {
    vectorApiKey.value = ''
    vectorConsent.value = false
  }
}

function clearSecrets() {
  clearServiceSecrets('chat')
  clearServiceSecrets('vector')
}

function abortSave() {
  saveAbort?.abort()
  saveAbort = null
}

function prepareSubmission(
  kind: ModelSettingsKind,
  mode: SubmitMode,
): PreparedSubmission {
  if (mode === 'disable') {
    return {
      ok: true,
      payload: { enabled: false },
      successMessage: () =>
        kind === 'chat'
          ? '已停用对话模型设置，重启后端服务后生效。'
          : '已停用在线向量并切回本地检索，即时生效。',
      fallbackError:
        kind === 'chat'
          ? '对话模型停用失败，未显示原始服务响应。'
          : '停用在线向量失败，未显示原始服务响应。',
    }
  }
  if (kind === 'chat') {
    const validated = buildChatSettingsEnablePayload({
      provider: chatProvider.value,
      url: chatUrl.value,
      model: chatModel.value,
      apiKey: chatApiKey.value,
    })
    if (!validated.ok) return validated
    return {
      ok: true,
      payload: validated.payload,
      successMessage: () => '已保存对话模型设置，重启后端服务后生效。',
      fallbackError: '对话模型设置保存失败，未显示原始服务响应。',
    }
  }
  const validated = buildVectorSettingsEnablePayload({
    url: vectorUrl.value,
    model: vectorModel.value,
    apiKey: vectorApiKey.value,
    consent: vectorConsent.value,
    rerankUrl: rerankUrl.value,
    rerankModel: rerankModel.value,
  })
  if (!validated.ok) return validated
  return {
    ok: true,
    payload: validated.payload,
    successMessage: (next) =>
      next.rerankEnabled
        ? '已保存在线向量与重排序设置并即时生效。'
        : '已保存在线向量设置并即时生效。',
    fallbackError: '在线向量设置保存失败，未显示原始服务响应。',
  }
}

async function submitSettings(kind: ModelSettingsKind, mode: SubmitMode) {
  if (saving.value) return
  errors[kind] = ''
  successes[kind] = ''
  const prepared = prepareSubmission(kind, mode)
  if (!prepared.ok) {
    errors[kind] = prepared.error
    return
  }
  const ac = new AbortController()
  saveAbort = ac
  savingKind.value = kind
  try {
    const next = await saveV2ModelSettings(kind, prepared.payload, ac.signal)
    if (disposed || ac.signal.aborted || saveAbort !== ac) return
    clearServiceSecrets(kind)
    successes[kind] = prepared.successMessage(next)
    emit('updated', next, kind)
  } catch (cause) {
    if (
      disposed ||
      ac.signal.aborted ||
      saveAbort !== ac ||
      isAbortError(cause)
    ) {
      return
    }
    errors[kind] =
      cause instanceof ModelSettingsApiError
        ? cause.message
        : prepared.fallbackError
  } finally {
    if (!disposed && saveAbort === ac) {
      savingKind.value = null
      saveAbort = null
    }
  }
}

function inputValue(event: Event): string {
  return (event.target as HTMLInputElement).value
}

function checkboxChecked(event: Event): boolean {
  return (event.target as HTMLInputElement).checked
}

function onChatProviderChange(event: Event) {
  const value = (event.target as HTMLSelectElement).value
  if (value === 'responses' || value === 'openai' || value === 'anthropic') {
    chatProvider.value = value
  }
}

function onChatUrlInput(event: Event) {
  const next = inputValue(event)
  if (next !== chatUrl.value) {
    chatUrl.value = next
    clearServiceSecrets('chat')
  }
}

function onVectorUrlInput(event: Event) {
  const next = inputValue(event)
  if (next !== vectorUrl.value) {
    vectorUrl.value = next
    clearServiceSecrets('vector')
  }
}

function onRerankInput(field: 'url' | 'model', event: Event) {
  const next = inputValue(event)
  const target = field === 'url' ? rerankUrl : rerankModel
  if (next !== target.value) {
    target.value = next
    vectorConsent.value = false
  }
}

watch(expanded, (isOpen) => {
  if (!isOpen) clearSecrets()
})

onBeforeUnmount(() => {
  disposed = true
  clearSecrets()
  abortSave()
})

defineExpose({ clearSecrets })
</script>

<template>
  <section class="v2-ms-root" aria-label="本机模型设置">
    <div class="v2-ms-head">
      <div class="v2-ms-head-copy">
        <div class="v2-ms-title-row">
          <h3 class="v2-ms-title">本机模型设置</h3>
          <span class="v2-ms-pill">对话：{{ chatStatusLabel }}</span>
          <span
            class="v2-ms-pill"
            :class="{ 'is-accent': Boolean(status?.vectorEnabled) }"
          >
            向量：{{ vectorStatusLabel }}
          </span>
          <span v-if="status?.restartRequired" class="v2-ms-pill is-warning">
            重启后生效
          </span>
        </div>
        <p class="v2-ms-sub">
          仅限本机全工作区使用；密钥不回显、不缓存、不写入浏览器存储。
        </p>
      </div>

      <button
        type="button"
        class="v2-ms-toggle"
        :aria-expanded="expanded"
        :aria-controls="bodyId"
        @click="expanded = !expanded"
      >
        <span>{{ expanded ? '收起设置' : '展开设置' }}</span>
        <ChevronUp v-if="expanded" :size="14" aria-hidden="true" />
        <ChevronDown v-else :size="14" aria-hidden="true" />
      </button>
    </div>

    <div v-if="statusError" class="v2-ms-banner is-error" role="alert">
      <AlertCircle :size="14" aria-hidden="true" />
      <span class="v2-ms-banner-text">{{ statusError }}</span>
      <button
        type="button"
        class="v2-ms-btn-secondary v2-ms-btn-sm"
        :disabled="statusLoading || saving"
        @click="emit('retryStatus')"
      >
        <RotateCcw :size="12" aria-hidden="true" />
        重试
      </button>
    </div>

    <div v-if="expanded" :id="bodyId" class="v2-ms-body">
      <p class="v2-ms-scope-note" role="note">
        此设置作用于本机所有工作区。对话模型保存或停用后需<strong>重启后端服务后生效</strong>；在线向量与重排序<strong>即时生效</strong>。每次启用或更换服务均需重新输入密钥，修改服务地址会自动清空该服务未保存密码并撤回同意，修改重排序配置需重新同意，收起、切换标签或关闭面板时自动清空密码栏并撤回同意。
      </p>

      <article class="v2-ms-card">
        <header class="v2-ms-card-head">
          <h4>对话模型（重启后生效）</h4>
          <span class="v2-ms-pill">{{ chatStatusLabel }}</span>
        </header>

        <p v-if="status?.chatEnabled === null" class="v2-ms-hint">
          当前未在此处覆盖对话配置，沿用后端原有环境变量配置。
        </p>

        <div
          v-if="status?.restartRequired"
          class="v2-ms-banner is-warning"
          role="status"
        >
          <AlertTriangle :size="14" aria-hidden="true" />
          <span class="v2-ms-banner-text">
            对话设置已变更，需重启后端服务后生效；上方运行状态仍为重启前配置。
          </span>
        </div>

        <form
          class="v2-ms-form"
          autocomplete="off"
          @submit.prevent="submitSettings('chat', 'enable')"
        >
          <div class="v2-ms-grid">
            <div class="v2-ms-field">
              <label :for="chatProviderId" class="v2-ms-label">对话协议</label>
              <select
                :id="chatProviderId"
                :value="chatProvider"
                class="v2-ms-input"
                :disabled="saving"
                @change="onChatProviderChange"
              >
                <option value="responses">OpenAI Responses（responses）</option>
                <option value="openai">
                  OpenAI Chat Completions（openai）
                </option>
                <option value="anthropic">
                  Anthropic Messages（anthropic）
                </option>
              </select>
            </div>

            <div class="v2-ms-field">
              <label :for="chatModelId" class="v2-ms-label">对话模型名称</label>
              <input
                :id="chatModelId"
                :value="chatModel"
                type="text"
                class="v2-ms-input"
                autocomplete="off"
                spellcheck="false"
                placeholder="填写目标模型名称"
                :disabled="saving"
                @input="chatModel = inputValue($event)"
              />
            </div>

            <div class="v2-ms-field is-wide">
              <label :for="chatUrlId" class="v2-ms-label">对话兼容基址</label>
              <input
                :id="chatUrlId"
                :value="chatUrl"
                type="url"
                class="v2-ms-input"
                autocomplete="off"
                spellcheck="false"
                placeholder="例如 https://api.example.com/v1（外部地址需 HTTPS）"
                :disabled="saving"
                @input="onChatUrlInput"
              />
            </div>

            <div class="v2-ms-field is-wide">
              <label :for="chatKeyId" class="v2-ms-label">对话 API 密钥</label>
              <input
                :id="chatKeyId"
                :value="chatApiKey"
                type="password"
                class="v2-ms-input"
                autocomplete="new-password"
                spellcheck="false"
                placeholder="启用或更换时需重新输入（不回显）"
                :disabled="saving"
                @input="chatApiKey = inputValue($event)"
              />
            </div>
          </div>

          <p v-if="errors.chat" class="v2-ms-banner is-error" role="alert">
            <AlertCircle :size="14" aria-hidden="true" />
            <span class="v2-ms-banner-text">{{ errors.chat }}</span>
          </p>
          <p
            v-else-if="successes.chat"
            class="v2-ms-banner is-success"
            role="status"
          >
            <CheckCircle2 :size="14" aria-hidden="true" />
            <span class="v2-ms-banner-text">{{ successes.chat }}</span>
          </p>

          <div class="v2-ms-actions">
            <button type="submit" class="v2-ms-btn-primary" :disabled="saving">
              <Loader2
                v-if="savingKind === 'chat'"
                :size="14"
                class="v2-ms-spin"
                aria-hidden="true"
              />
              <span>
                {{ savingKind === 'chat' ? '保存中…' : '保存并启用对话模型' }}
              </span>
            </button>
            <button
              type="button"
              class="v2-ms-btn-secondary"
              :disabled="saving || status?.chatEnabled === false"
              @click="submitSettings('chat', 'disable')"
            >
              停用对话模型
            </button>
          </div>
        </form>
      </article>

      <article class="v2-ms-card">
        <header class="v2-ms-card-head">
          <h4>在线向量与重排序（即时生效）</h4>
          <span
            class="v2-ms-pill"
            :class="{ 'is-accent': Boolean(status?.vectorEnabled) }"
          >
            {{ vectorStatusLabel }}
          </span>
        </header>

        <div class="v2-ms-banner is-warning" role="note">
          <AlertTriangle :size="14" aria-hidden="true" />
          <div class="v2-ms-banner-copy">
            <strong>启用在线向量前请知晓数据发送范围</strong>
            <span>
              查询问题及建立索引时的文档片段可能发送至所填服务商（首次检索或补建索引时，同一工作区内的其他资料片段也可能被一并发送）。如同时配置重排序，候选片段会再发送至该同源服务。
            </span>
            <span>
              在「法规与文档」中主动点击“综合回答”时，所选证据片段会另行交由对话模型服务处理。停用仅阻止之后的在线检索，无法撤回已发出的数据。
            </span>
          </div>
        </div>

        <form
          class="v2-ms-form"
          autocomplete="off"
          @submit.prevent="submitSettings('vector', 'enable')"
        >
          <div class="v2-ms-grid">
            <div class="v2-ms-field is-wide">
              <label :for="vectorUrlId" class="v2-ms-label">向量接口地址</label>
              <input
                :id="vectorUrlId"
                :value="vectorUrl"
                type="url"
                class="v2-ms-input"
                autocomplete="off"
                spellcheck="false"
                placeholder="完整接口地址，例如 https://api.example.com/v1/embeddings"
                :disabled="saving"
                @input="onVectorUrlInput"
              />
            </div>

            <div class="v2-ms-field">
              <label :for="vectorModelId" class="v2-ms-label"
                >向量模型名称</label
              >
              <input
                :id="vectorModelId"
                :value="vectorModel"
                type="text"
                class="v2-ms-input"
                autocomplete="off"
                spellcheck="false"
                placeholder="填写向量模型名称"
                :disabled="saving"
                @input="vectorModel = inputValue($event)"
              />
            </div>

            <div class="v2-ms-field">
              <label :for="vectorKeyId" class="v2-ms-label"
                >向量 API 密钥</label
              >
              <input
                :id="vectorKeyId"
                :value="vectorApiKey"
                type="password"
                class="v2-ms-input"
                autocomplete="new-password"
                spellcheck="false"
                placeholder="启用或更换时需重新输入"
                :disabled="saving"
                @input="vectorApiKey = inputValue($event)"
              />
            </div>
          </div>

          <details class="v2-ms-advanced">
            <summary>高级选项：重排序（可选，需与向量同源）</summary>
            <div class="v2-ms-grid v2-ms-advanced-body">
              <div class="v2-ms-field is-wide">
                <label :for="rerankUrlId" class="v2-ms-label"
                  >精排接口地址</label
                >
                <input
                  :id="rerankUrlId"
                  :value="rerankUrl"
                  type="url"
                  class="v2-ms-input"
                  autocomplete="off"
                  spellcheck="false"
                  placeholder="完整接口地址，例如 https://api.example.com/v1/rerank"
                  :disabled="saving"
                  @input="onRerankInput('url', $event)"
                />
              </div>
              <div class="v2-ms-field is-wide">
                <label :for="rerankModelId" class="v2-ms-label"
                  >精排模型名称</label
                >
                <input
                  :id="rerankModelId"
                  :value="rerankModel"
                  type="text"
                  class="v2-ms-input"
                  autocomplete="off"
                  spellcheck="false"
                  placeholder="填写精排模型名称"
                  :disabled="saving"
                  @input="onRerankInput('model', $event)"
                />
              </div>
              <p class="v2-ms-hint is-wide">
                精排地址与模型必须同时填写或同时留空，且协议、域名与端口必须与向量地址一致。修改精排配置后需重新勾选同意。
              </p>
            </div>
          </details>

          <label :for="vectorConsentId" class="v2-ms-consent">
            <input
              :id="vectorConsentId"
              :checked="vectorConsent"
              type="checkbox"
              :disabled="saving"
              @change="vectorConsent = checkboxChecked($event)"
            />
            <span>
              我已知晓并同意将查询问题、建索引文档片段（含同工作区其他资料）及可选重排序候选片段发送至上述服务。
            </span>
          </label>

          <p v-if="!vectorConsent" class="v2-ms-hint">
            未勾选同意说明前不会启用在线向量；未配置对话模型时仍可检索证据，不可综合回答。
          </p>

          <p v-if="errors.vector" class="v2-ms-banner is-error" role="alert">
            <AlertCircle :size="14" aria-hidden="true" />
            <span class="v2-ms-banner-text">{{ errors.vector }}</span>
          </p>
          <p
            v-else-if="successes.vector"
            class="v2-ms-banner is-success"
            role="status"
          >
            <ShieldCheck :size="14" aria-hidden="true" />
            <span class="v2-ms-banner-text">{{ successes.vector }}</span>
          </p>

          <div class="v2-ms-actions">
            <button
              type="submit"
              class="v2-ms-btn-primary"
              :disabled="saving || !vectorConsent"
            >
              <Loader2
                v-if="savingKind === 'vector'"
                :size="14"
                class="v2-ms-spin"
                aria-hidden="true"
              />
              <span>
                {{ savingKind === 'vector' ? '保存中…' : '保存并启用在线向量' }}
              </span>
            </button>
            <button
              type="button"
              class="v2-ms-btn-secondary"
              :disabled="saving || !status?.vectorEnabled"
              @click="submitSettings('vector', 'disable')"
            >
              停用在线向量
            </button>
          </div>
        </form>
      </article>
    </div>
  </section>
</template>

<style scoped>
.v2-ms-root,
.v2-ms-card,
.v2-ms-body,
.v2-ms-form,
.v2-ms-field,
.v2-ms-head-copy,
.v2-ms-banner-copy {
  display: grid;
  min-width: 0;
}

.v2-ms-root {
  gap: 0.72rem;
  padding: 0.82rem 0.9rem;
  border: 1px solid var(--border);
  border-radius: 14px;
  background: var(--surface);
}

.v2-ms-body {
  gap: 0.78rem;
  padding-top: 0.55rem;
  border-top: 1px solid var(--border);
}

.v2-ms-card {
  gap: 0.62rem;
  padding: 0.78rem 0.86rem;
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--canvas);
}

.v2-ms-form {
  gap: 0.62rem;
}

.v2-ms-head,
.v2-ms-card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.35rem 0.6rem;
}

.v2-ms-head {
  align-items: flex-start;
}

.v2-ms-card-head {
  align-items: center;
}

.v2-ms-head-copy {
  gap: 0.24rem;
  flex: 1 1 14rem;
}

.v2-ms-title-row,
.v2-ms-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}

.v2-ms-title-row {
  align-items: center;
}

.v2-ms-title,
.v2-ms-card-head h4 {
  margin: 0;
  font-weight: 660;
  color: var(--ink);
}

.v2-ms-title {
  font-size: 0.92rem;
}

.v2-ms-card-head h4 {
  font-size: 0.85rem;
}

.v2-ms-sub,
.v2-ms-scope-note,
.v2-ms-hint {
  margin: 0;
  font-size: 0.75rem;
  color: var(--muted);
  line-height: 1.48;
}

.v2-ms-scope-note {
  color: var(--secondary);
  padding: 0.52rem 0.68rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--canvas);
}

.v2-ms-pill {
  display: inline-flex;
  align-items: center;
  padding: 0.08rem 0.48rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-pill);
  background: var(--canvas);
  color: var(--secondary);
  font-size: 0.71rem;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.v2-ms-pill.is-accent {
  border-color: var(--brand-border);
  background: var(--brand-soft);
  color: var(--brand-text);
}

.v2-ms-pill.is-warning,
.v2-ms-banner.is-warning {
  border-color: var(--warning-border);
  background: var(--warning-soft);
  color: var(--warning-text);
}

.v2-ms-toggle,
.v2-ms-btn-primary,
.v2-ms-btn-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.34rem;
  min-height: 36px;
  padding: 0.32rem 0.76rem;
  border-radius: var(--radius-control);
  font: inherit;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}

.v2-ms-toggle,
.v2-ms-btn-secondary {
  border: 1px solid var(--border);
  background: var(--canvas);
  color: var(--ink);
}

.v2-ms-toggle:hover:not(:disabled),
.v2-ms-btn-secondary:hover:not(:disabled) {
  border-color: var(--brand-border);
  background: var(--control);
}

.v2-ms-btn-primary {
  border: 1px solid transparent;
  background: var(--button-fill);
  color: var(--on-brand);
}

.v2-ms-btn-primary:hover:not(:disabled) {
  background: var(--button-hover);
}

.v2-ms-btn-primary:disabled,
.v2-ms-btn-secondary:disabled {
  opacity: 0.52;
  cursor: not-allowed;
}

.v2-ms-btn-sm {
  min-height: 30px;
  padding: 0.2rem 0.56rem;
  font-size: 0.74rem;
}

.v2-ms-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.56rem;
  min-width: 0;
}

.v2-ms-field {
  gap: 0.24rem;
}

.v2-ms-field.is-wide,
.v2-ms-hint.is-wide {
  grid-column: 1 / -1;
}

.v2-ms-label {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--secondary);
}

.v2-ms-input {
  width: 100%;
  min-width: 0;
  min-height: 36px;
  padding: 0.36rem 0.62rem;
  border: 1px solid var(--input-border);
  border-radius: var(--radius-control);
  background: var(--canvas);
  color: var(--ink);
  font: inherit;
  font-size: 0.82rem;
}

.v2-ms-input:focus-visible,
.v2-ms-toggle:focus-visible,
.v2-ms-btn-primary:focus-visible,
.v2-ms-btn-secondary:focus-visible {
  outline: none;
  border-color: var(--brand-border);
  box-shadow: var(--focus-shadow);
}

.v2-ms-advanced {
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--surface-subtle);
  padding: 0.1rem 0.68rem;
}

.v2-ms-advanced > summary {
  cursor: pointer;
  padding: 0.42rem 0;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--secondary);
}

.v2-ms-advanced-body {
  padding-bottom: 0.62rem;
}

.v2-ms-consent {
  display: flex;
  align-items: flex-start;
  gap: 0.46rem;
  font-size: 0.78rem;
  color: var(--ink);
  line-height: 1.48;
  cursor: pointer;
}

.v2-ms-consent > input {
  width: 1rem;
  height: 1rem;
  min-height: 0;
  padding: 0;
  margin: 0.1rem 0 0;
  flex: none;
}

.v2-ms-banner {
  display: flex;
  align-items: flex-start;
  gap: 0.44rem;
  margin: 0;
  padding: 0.52rem 0.66rem;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  font-size: 0.76rem;
  line-height: 1.48;
}

.v2-ms-banner > svg {
  margin-top: 0.16rem;
  flex: none;
}

.v2-ms-banner-text {
  flex: 1;
  min-width: 0;
  overflow-wrap: anywhere;
}

.v2-ms-banner-copy {
  gap: 0.16rem;
}

.v2-ms-banner.is-error {
  border-color: var(--error-border);
  background: var(--error-soft);
  color: var(--error-text);
}

.v2-ms-banner.is-success {
  border-color: var(--success-border);
  background: var(--success-soft);
  color: var(--success);
}

.v2-ms-spin {
  animation: v2-ms-spin 0.9s linear infinite;
}

@keyframes v2-ms-spin {
  to {
    transform: rotate(360deg);
  }
}

@media (max-width: 47.9375rem) {
  .v2-ms-root,
  .v2-ms-card {
    padding: 0.72rem;
  }

  .v2-ms-grid {
    grid-template-columns: minmax(0, 1fr);
  }

  .v2-ms-toggle,
  .v2-ms-actions > button {
    flex: 1 1 auto;
    min-height: 40px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .v2-ms-spin {
    animation: none;
  }
}
</style>
