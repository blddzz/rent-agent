import { isAbortError, requestJson } from '../../http'
import {
  sanitizeEvaluationResponse,
  sanitizeModelConfig,
  sanitizeModelSettingsStatus,
} from './sanitize'
import type {
  ChatSettingsPayload,
  ModelSettingsKind,
  SafeEvaluationResult,
  SafeModelConfigSummary,
  SafeModelSettingsStatus,
  VectorSettingsPayload,
} from './types'

const SETTINGS_ENDPOINT = '/api/v2/model-settings'
const SETTINGS_HEADER_NAME = 'X-Rent-Settings'
const SETTINGS_HEADER_VALUE = '1'

const SAFE_SETTINGS_ERROR_MESSAGES: Record<string, string> = {
  forbidden_client: '仅允许从本机工作台访问模型设置。',
  forbidden_host: '仅允许本机访问模型设置接口。',
  forbidden_origin: '已拒绝非本机或跨源请求，请从本机工作台访问。',
  missing_settings_header: '缺少必需的设置请求头，已拒绝保存。',
  invalid_settings_kind: '不支持的模型设置类别。',
  unsupported_media_type: '请求格式不受支持，请刷新页面后重试。',
  invalid_content_length: '请求内容异常，未能保存。',
  payload_too_large: '提交内容超出大小限制。',
  invalid_json: '请求内容无法解析，未能保存。',
  invalid_request: '请求参数不合法，请检查后重试。',
  invalid_payload: '请求参数不合法，请检查后重试。',
  invalid_settings:
    '设置未通过校验，请检查地址、模型、密钥和同意选项。若启用精排，地址须与向量服务同源。',
  settings_io_error: '模型设置文件读写失败，请检查文件大小与访问权限。',
  unsafe_settings_file: '模型设置文件状态异常，后端已拒绝读写。',
}

export class ModelSettingsApiError extends Error {
  readonly status?: number
  readonly code?: string

  constructor(message: string, status?: number, code?: string) {
    super(message)
    this.name = 'ModelSettingsApiError'
    this.status = status
    this.code = code
  }
}

function fallbackSettingsErrorMessage(status: number): string {
  if (status === 403) return SAFE_SETTINGS_ERROR_MESSAGES.forbidden_client
  if (status === 413) return '提交内容超出大小限制。'
  if (status === 415) return '请求格式不受支持。'
  if (status === 422) {
    return '设置参数未通过校验，请检查地址、模型、密钥和同意选项后重试。'
  }
  if (status >= 500) {
    return '后端保存或读取模型设置失败，未显示原始服务响应。'
  }
  return '模型设置操作失败，未显示原始服务响应。'
}

async function parseSafeSettingsError(
  response: Response,
): Promise<ModelSettingsApiError> {
  // Never surface response body text or detail.message; allowlist detail.code only.
  const payload = (await response.json().catch(() => null)) as unknown
  let code: string | undefined
  if (
    typeof payload === 'object' &&
    payload !== null &&
    !Array.isArray(payload)
  ) {
    const detail = (payload as Record<string, unknown>).detail
    if (
      typeof detail === 'object' &&
      detail !== null &&
      !Array.isArray(detail)
    ) {
      const rawCode = (detail as Record<string, unknown>).code
      if (
        typeof rawCode === 'string' &&
        Object.hasOwn(SAFE_SETTINGS_ERROR_MESSAGES, rawCode)
      ) {
        code = rawCode
      }
    }
  }
  const message = code
    ? SAFE_SETTINGS_ERROR_MESSAGES[code]
    : fallbackSettingsErrorMessage(response.status)
  return new ModelSettingsApiError(message, response.status, code)
}

async function requestModelSettings(
  path: string,
  init: RequestInit,
): Promise<SafeModelSettingsStatus> {
  let response: Response
  try {
    response = await fetch(path, {
      ...init,
      cache: 'no-store',
      credentials: 'same-origin',
    })
  } catch (cause) {
    if (isAbortError(cause)) throw cause
    throw new ModelSettingsApiError('网络异常，无法连接本机模型设置接口。')
  }
  if (!response.ok) {
    throw await parseSafeSettingsError(response)
  }
  const raw = (await response.json().catch(() => null)) as unknown
  const parsed = sanitizeModelSettingsStatus(raw)
  if (!parsed) {
    throw new ModelSettingsApiError(
      '模型设置接口返回格式无法核对，未展示原始数据。',
      response.status,
    )
  }
  return parsed
}

export async function fetchV2ModelConfig(
  signal?: AbortSignal,
): Promise<SafeModelConfigSummary> {
  const raw = await requestJson<unknown>('/api/v2/model-config', {
    method: 'GET',
    signal,
  })
  const parsed = sanitizeModelConfig(raw)
  if (!parsed) {
    throw new Error('模型配置接口返回格式无法核对，未展示原始数据。')
  }
  return parsed
}

export async function fetchV2Evaluation(
  signal?: AbortSignal,
): Promise<SafeEvaluationResult> {
  const raw = await requestJson<unknown>('/api/v2/evaluation', {
    method: 'GET',
    signal,
  })
  return sanitizeEvaluationResponse(raw)
}

export function fetchV2ModelSettings(
  signal?: AbortSignal,
): Promise<SafeModelSettingsStatus> {
  return requestModelSettings(SETTINGS_ENDPOINT, {
    method: 'GET',
    signal,
  })
}

export function saveV2ModelSettings(
  kind: ModelSettingsKind,
  payload: ChatSettingsPayload | VectorSettingsPayload,
  signal?: AbortSignal,
): Promise<SafeModelSettingsStatus> {
  if (kind !== 'chat' && kind !== 'vector') {
    throw new ModelSettingsApiError('不支持的模型设置类别。')
  }
  const wirePayload =
    payload.enabled === false ? ({ enabled: false } as const) : payload
  return requestModelSettings(`${SETTINGS_ENDPOINT}/${kind}`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      [SETTINGS_HEADER_NAME]: SETTINGS_HEADER_VALUE,
    },
    body: JSON.stringify(wirePayload),
    signal,
  })
}
