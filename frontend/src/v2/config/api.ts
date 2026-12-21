import { requestJson } from '../../http'
import { sanitizeEvaluationResponse, sanitizeModelConfig } from './sanitize'
import type { SafeEvaluationResult, SafeModelConfigSummary } from './types'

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
