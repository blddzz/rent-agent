<script setup lang="ts">
import {
  AlertCircle,
  Building2,
  CheckCircle2,
  ExternalLink,
  Loader2,
  Plug,
  Unplug,
  X,
} from 'lucide-vue-next'
import { computed, onBeforeUnmount, ref, useId } from 'vue'
import SourceSetupCommand from './SourceSetupCommand.vue'
import { ApiError } from './http'
import {
  cancelExternalAuth,
  disconnectExternalAuth,
  pollExternalAuth,
  startExternalAuth,
  type AuthProvider,
  type AuthSessionStatus,
  type ExternalProvider,
  type ExternalSourceMeta,
  type SourceStatus,
} from './listings'
import {
  authCompletedHeading,
  authCompletedMessage,
  authDialogFooterHint,
  createAutoCloseController,
  shouldAutoCloseAuthDialog,
} from './sourceAuthFlow'
import { useModalDialog } from './useModalDialog'

const props = defineProps<{
  city: string
  sources: ExternalSourceMeta[]
  sourceStatuses?: Partial<Record<ExternalProvider, SourceStatus>>
  initialProvider?: AuthProvider | null
}>()

const emit = defineEmits<{
  closed: []
  connected: [provider: AuthProvider]
  disconnected: [provider: AuthProvider]
}>()

const titleId = useId()
const sessions = ref<Partial<Record<AuthProvider, AuthSessionStatus>>>({})
const actionErrors = ref<Partial<Record<AuthProvider, string>>>({})
const startingProvider = ref<AuthProvider | null>(null)
const disconnectingProvider = ref<AuthProvider | null>(null)
const cancellingProvider = ref<AuthProvider | null>(null)
const autoCloseProvider = ref<AuthProvider | null>(null)

const pollTimers = new Map<AuthProvider, ReturnType<typeof setTimeout>>()
const pollControllers = new Map<AuthProvider, AbortController>()
let unmounted = false

function isAuthProvider(provider: ExternalProvider): provider is AuthProvider {
  return provider === 'anjuke' || provider === 'beike' || provider === 'lianjia'
}

function isSessionActive(session?: AuthSessionStatus) {
  return session?.status === 'starting' || session?.status === 'waiting_user'
}

function stopPolling(provider?: AuthProvider) {
  if (provider) {
    const timer = pollTimers.get(provider)
    if (timer) clearTimeout(timer)
    pollTimers.delete(provider)
    pollControllers.get(provider)?.abort()
    pollControllers.delete(provider)
    return
  }
  for (const timer of pollTimers.values()) clearTimeout(timer)
  pollTimers.clear()
  for (const controller of pollControllers.values()) controller.abort()
  pollControllers.clear()
}

function cancelAutoClose() {
  autoClose.cancel()
  autoCloseProvider.value = null
}

function cancelActiveSessionsOnClose() {
  cancelAutoClose()
  stopPolling()
  for (const provider of ['anjuke', 'beike', 'lianjia'] as const) {
    const current = sessions.value[provider]
    if (current && isSessionActive(current)) {
      void cancelExternalAuth(current.session_id).catch(() => undefined)
    }
  }
}

const { close, dismissBackdrop, dismissOnCancel } = useModalDialog(() => {
  cancelActiveSessionsOnClose()
  emit('closed')
})

const autoClose = createAutoCloseController(() => {
  autoCloseProvider.value = null
  close()
})

function handleAuthCompleted(provider: AuthProvider) {
  stopPolling(provider)
  emit('connected', provider)
  if (shouldAutoCloseAuthDialog(props.initialProvider, provider)) {
    autoCloseProvider.value = provider
    autoClose.schedule()
  }
}

onBeforeUnmount(() => {
  unmounted = true
  cancelActiveSessionsOnClose()
})

const orderedSources = computed(() => {
  const list = [...props.sources]
  if (!props.initialProvider) return list
  return list.sort((a, b) => {
    if (a.provider === props.initialProvider) return -1
    if (b.provider === props.initialProvider) return 1
    return 0
  })
})

function sourceState(source: ExternalSourceMeta) {
  const live = props.sourceStatuses?.[source.provider]
  const session = isAuthProvider(source.provider)
    ? sessions.value[source.provider]
    : undefined

  if (session?.status === 'completed') {
    return {
      kind: 'success' as const,
      label: '已连接',
      needsAction: false,
      connected: true,
    }
  }
  if (!source.supports_city || live?.status === 'unsupported_city') {
    return {
      kind: 'muted' as const,
      label: `暂不支持${props.city}`,
      needsAction: false,
      connected: false,
    }
  }
  if (
    live?.status === 'verification_required' ||
    live?.status === 'auth_required'
  ) {
    return {
      kind: 'warning' as const,
      label: live.status === 'verification_required' ? '需要验证' : '需要登录',
      needsAction: true,
      connected: source.cookie_ready,
    }
  }
  if (!source.requires_cookie) {
    return {
      kind: 'success' as const,
      label: source.cookie_ready ? '已连接' : '直连可用',
      needsAction: false,
      connected: source.cookie_ready,
    }
  }
  if (source.cookie_ready) {
    return {
      kind: 'success' as const,
      label: '已连接',
      needsAction: false,
      connected: true,
    }
  }
  return {
    kind: 'neutral' as const,
    label: '未连接',
    needsAction: true,
    connected: false,
  }
}

function setupCommandFor(source: ExternalSourceMeta) {
  const sessionCmd = isAuthProvider(source.provider)
    ? sessions.value[source.provider]?.setup_command
    : null
  const statusCmd = props.sourceStatuses?.[source.provider]?.setup_command
  return sessionCmd || statusCmd || source.setup_command || ''
}

function schedulePoll(provider: AuthProvider, sessionId: string) {
  stopPolling(provider)
  const timer = setTimeout(() => {
    void pollOnce(provider, sessionId)
  }, 1000)
  pollTimers.set(provider, timer)
}

async function pollOnce(provider: AuthProvider, sessionId: string) {
  if (unmounted) return
  const controller = new AbortController()
  pollControllers.set(provider, controller)
  try {
    const latest = await pollExternalAuth(sessionId, controller.signal)
    if (unmounted || controller.signal.aborted) return
    sessions.value = { ...sessions.value, [provider]: latest }
    if (latest.status === 'starting' || latest.status === 'waiting_user') {
      schedulePoll(provider, sessionId)
    } else if (latest.status === 'completed') {
      handleAuthCompleted(provider)
    } else {
      stopPolling(provider)
    }
  } catch (cause) {
    if (
      unmounted ||
      controller.signal.aborted ||
      (cause instanceof Error && cause.name === 'AbortError')
    )
      return
    stopPolling(provider)
    actionErrors.value = {
      ...actionErrors.value,
      [provider]:
        cause instanceof ApiError
          ? cause.message
          : '无法获取登录状态，请重试或改用命令行方式。',
    }
  }
}

async function beginAuth(provider: AuthProvider) {
  if (startingProvider.value || disconnectingProvider.value) return
  cancelAutoClose()
  stopPolling(provider)
  actionErrors.value = { ...actionErrors.value, [provider]: '' }
  startingProvider.value = provider
  try {
    const started = await startExternalAuth(provider, props.city)
    if (unmounted) return
    sessions.value = { ...sessions.value, [provider]: started }
    if (started.status === 'completed') {
      handleAuthCompleted(provider)
    } else if (
      started.status === 'starting' ||
      started.status === 'waiting_user'
    ) {
      schedulePoll(provider, started.session_id)
    }
  } catch (cause) {
    if (unmounted) return
    actionErrors.value = {
      ...actionErrors.value,
      [provider]:
        cause instanceof ApiError
          ? cause.message
          : '启动浏览器连接失败，可使用下方命令行方式。',
    }
  } finally {
    if (startingProvider.value === provider) startingProvider.value = null
  }
}

async function cancelAuth(provider: AuthProvider) {
  const current = sessions.value[provider]
  if (!current || cancellingProvider.value) return
  cancelAutoClose()
  stopPolling(provider)
  cancellingProvider.value = provider
  try {
    const cancelled = await cancelExternalAuth(current.session_id)
    if (!unmounted) {
      sessions.value = { ...sessions.value, [provider]: cancelled }
    }
  } catch (cause) {
    if (!unmounted) {
      actionErrors.value = {
        ...actionErrors.value,
        [provider]:
          cause instanceof ApiError ? cause.message : '取消连接失败。',
      }
    }
  } finally {
    if (cancellingProvider.value === provider) cancellingProvider.value = null
  }
}

async function disconnect(provider: AuthProvider) {
  if (disconnectingProvider.value) return
  cancelAutoClose()
  stopPolling(provider)
  actionErrors.value = { ...actionErrors.value, [provider]: '' }
  disconnectingProvider.value = provider
  try {
    await disconnectExternalAuth(provider, props.city)
    if (!unmounted) {
      const next = { ...sessions.value }
      delete next[provider]
      sessions.value = next
      emit('disconnected', provider)
    }
  } catch (cause) {
    if (!unmounted) {
      actionErrors.value = {
        ...actionErrors.value,
        [provider]:
          cause instanceof ApiError ? cause.message : '断开连接失败，请重试。',
      }
    }
  } finally {
    if (disconnectingProvider.value === provider)
      disconnectingProvider.value = null
  }
}
</script>

<template>
  <dialog
    ref="dialog"
    class="modal auth-dialog"
    :aria-labelledby="titleId"
    @cancel="dismissOnCancel"
    @click="dismissBackdrop"
  >
    <header class="dialog-heading">
      <div>
        <h2 :id="titleId">平台连接</h2>
        <p class="muted">
          管理实时房源来源（当前查看「{{
            city
          }}」，同平台连接状态跨城市通用，仅保存在你的本机环境）。
        </p>
      </div>
      <button
        type="button"
        class="icon-button secondary"
        aria-label="关闭平台连接窗口"
        autofocus
        @click="close"
      >
        <X :size="20" aria-hidden="true" />
      </button>
    </header>

    <ul class="auth-source-list" role="list">
      <li
        v-for="source in orderedSources"
        :key="source.provider"
        class="auth-source-card"
        :class="{ 'is-highlighted': initialProvider === source.provider }"
      >
        <div class="auth-source-head">
          <div class="auth-source-title">
            <span class="auth-source-icon" aria-hidden="true">
              <Building2 :size="18" />
            </span>
            <div>
              <h3>{{ source.label }}</h3>
              <p class="field-note">
                <template v-if="source.provider === 'guanyu'">
                  无需登录，直连获取 12 城官方挂牌房源
                </template>
                <template v-else-if="source.provider === 'fang'">
                  无需登录，直连获取 12
                  城房天下在租房源（支持按预算与关键词直筛）
                </template>
                <template v-else-if="source.provider === 'wellcee'">
                  无需登录，直连获取 12 城 Wellcee 个人直租与合租房源
                </template>
                <template v-else-if="source.provider === 'beike'">
                  需在本机浏览器登录一次，连接状态在贝壳找房各支持城市通用
                </template>
                <template v-else-if="source.provider === 'lianjia'">
                  首页支持直连查询，翻页或关键词搜索触发登录时可在此一键连接（各城市通用）
                </template>
                <template v-else>
                  支持直连查询，触发安全验证时可在此一键完成（各城市通用）
                </template>
              </p>
            </div>
          </div>

          <span
            class="badge"
            :class="{
              'badge-success': sourceState(source).kind === 'success',
              'badge-warning': sourceState(source).kind === 'warning',
            }"
          >
            {{ sourceState(source).label }}
          </span>
        </div>

        <template
          v-if="isAuthProvider(source.provider) && source.supports_city"
        >
          <div
            v-if="sessions[source.provider]"
            class="auth-session-box"
            :class="`auth-status-${sessions[source.provider]?.status}`"
            role="status"
            aria-live="polite"
          >
            <div class="auth-session-row">
              <Loader2
                v-if="isSessionActive(sessions[source.provider])"
                :size="18"
                class="spin-icon"
                aria-hidden="true"
              />
              <CheckCircle2
                v-else-if="sessions[source.provider]?.status === 'completed'"
                :size="18"
                aria-hidden="true"
              />
              <AlertCircle v-else :size="18" aria-hidden="true" />
              <div class="auth-session-copy">
                <p class="auth-session-heading">
                  <template
                    v-if="sessions[source.provider]?.status === 'starting'"
                  >
                    正在打开本机浏览器…
                  </template>
                  <template
                    v-else-if="
                      sessions[source.provider]?.status === 'waiting_user'
                    "
                  >
                    等待你在浏览器中完成登录或验证
                  </template>
                  <template
                    v-else-if="
                      sessions[source.provider]?.status === 'completed'
                    "
                  >
                    {{ authCompletedHeading() }}
                  </template>
                  <template
                    v-else-if="
                      sessions[source.provider]?.status === 'cancelled'
                    "
                  >
                    已取消本次连接
                  </template>
                  <template
                    v-else-if="sessions[source.provider]?.status === 'timeout'"
                  >
                    等待验证超时，请重新发起
                  </template>
                  <template v-else>连接未完成</template>
                </p>
                <p class="auth-session-message">
                  {{
                    sessions[source.provider]?.status === 'completed'
                      ? authCompletedMessage(
                          source.label,
                          autoCloseProvider === source.provider,
                        )
                      : sessions[source.provider]?.message ||
                        (sessions[source.provider]?.status === 'waiting_user'
                          ? '请在弹出的浏览器中完成登录或验证，看到房源后将自动完成连接…'
                          : '')
                  }}
                </p>
              </div>
            </div>

            <div
              v-if="isSessionActive(sessions[source.provider])"
              class="auth-session-actions"
            >
              <button
                type="button"
                class="secondary"
                :disabled="cancellingProvider === source.provider"
                @click="cancelAuth(source.provider)"
              >
                {{
                  cancellingProvider === source.provider ? '正在取消…' : '取消'
                }}
              </button>
            </div>
          </div>

          <p
            v-if="actionErrors[source.provider]"
            class="auth-inline-error"
            role="alert"
          >
            {{ actionErrors[source.provider] }}
          </p>

          <div
            v-if="!isSessionActive(sessions[source.provider])"
            class="auth-card-actions"
          >
            <button
              type="button"
              :class="{
                secondary:
                  !sourceState(source).needsAction &&
                  sessions[source.provider]?.status !== 'failed' &&
                  sessions[source.provider]?.status !== 'timeout',
              }"
              :disabled="
                startingProvider !== null || disconnectingProvider !== null
              "
              @click="beginAuth(source.provider)"
            >
              <Loader2
                v-if="startingProvider === source.provider"
                :size="16"
                class="spin-icon"
                aria-hidden="true"
              />
              <ExternalLink v-else :size="16" aria-hidden="true" />
              {{
                startingProvider === source.provider
                  ? '正在启动浏览器…'
                  : sourceState(source).connected
                    ? '重新验证连接'
                    : '去登录连接'
              }}
            </button>

            <button
              v-if="sourceState(source).connected"
              type="button"
              class="secondary auth-disconnect-btn"
              :disabled="
                disconnectingProvider !== null || startingProvider !== null
              "
              @click="disconnect(source.provider)"
            >
              <Unplug :size="15" aria-hidden="true" />
              {{
                disconnectingProvider === source.provider
                  ? '正在断开…'
                  : '断开连接'
              }}
            </button>
          </div>

          <details
            v-if="setupCommandFor(source)"
            class="auth-cli-fallback"
            :open="
              sessions[source.provider]?.status === 'failed' ||
              Boolean(actionErrors[source.provider])
            "
          >
            <summary>高级：终端命令行方式</summary>
            <p class="field-note">
              若本机无法弹出浏览器，可在 <code>backend</code> 目录运行以下命令：
            </p>
            <SourceSetupCommand
              :command="setupCommandFor(source)"
              :label="source.label"
            />
          </details>
        </template>
      </li>
    </ul>

    <footer class="dialog-actions auth-dialog-footer">
      <span class="field-note auth-footer-hint">
        <Plug :size="14" aria-hidden="true" />
        {{ authDialogFooterHint(initialProvider, autoCloseProvider !== null) }}
      </span>
      <button type="button" class="secondary" @click="close">完成</button>
    </footer>
  </dialog>
</template>
