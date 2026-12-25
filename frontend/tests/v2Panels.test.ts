import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { afterEach, describe, it } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createSSRApp, h, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'

import { fetchV2Evaluation, fetchV2ModelConfig } from '../src/v2/config/api'
import {
  sanitizeEvaluationResponse,
  sanitizeModelConfig,
} from '../src/v2/config/sanitize'
import { parseKnowledgeToolDetails } from '../src/v2/knowledge/evidence'
import type { MessageView } from '../src/v2/types'

const originalFetch = globalThis.fetch

afterEach(() => {
  globalThis.fetch = originalFetch
})

let vueHookRegistered = false
const componentCache = new Map<string, Component>()

async function loadVueComponent(relativePath: string): Promise<Component> {
  const filePath = fileURLToPath(new URL(relativePath, import.meta.url))
  const cached = componentCache.get(filePath)
  if (cached) return cached
  if (!vueHookRegistered) {
    vueHookRegistered = true
    registerHooks({
      load(url, context, nextLoad) {
        const parsed = new URL(url)
        if (parsed.protocol === 'file:' && parsed.pathname.endsWith('.vue')) {
          parsed.search = ''
          const filename = fileURLToPath(parsed)
          const source = readFileSync(filename, 'utf8')
          const { descriptor, errors } = parse(source, { filename })
          if (errors.length > 0) throw errors[0]
          const compiled = compileScript(descriptor, {
            id: `v2-panels-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
            inlineTemplate: true,
          })
          const js = stripTypeScriptTypes(compiled.content, {
            mode: 'transform',
          })
          return { format: 'module', source: js, shortCircuit: true }
        }
        return nextLoad(url, context)
      },
    })
  }
  const mod = (await import(pathToFileURL(filePath).href)) as {
    default: Component
  }
  componentCache.set(filePath, mod.default)
  return mod.default
}

function stripTags(html: string): string {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeToolResultMessage(
  details: Record<string, unknown> | null,
  overrides?: Partial<MessageView>,
): MessageView {
  return {
    id: 50,
    session_id: 'sess_kb',
    task_id: 'task_kb',
    role: 'tool_result',
    kind: 'tool_result',
    content: [
      {
        type: 'tool_result',
        tool_call_id: 'call_kb_1',
        name: 'rental_knowledge',
        content: '{"raw":"never-show-this-raw-json"}',
        is_error: false,
      },
    ],
    details,
    attachments: [],
    usage: null,
    stop_reason: null,
    truncated: false,
    created_at: '2026-12-16T06:00:00Z',
    ...overrides,
  }
}

const officialItem = {
  id: 'law_hz_01',
  source_kind: 'official',
  source_label: '官方规定',
  title: '住房租赁条例（示例）',
  article: '第二十条',
  region: '杭州',
  effective: '2025-09-01',
  until: '2030-01-01',
  scope: '住宅租赁',
  url: 'https://example.gov.cn/rent-rule',
  document_id: null,
  text: '出租人不得无故扣押承租人押金。',
  secret_extra: 'should_not_render_extra_field',
}

const docItem = {
  id: 'doc_1:c000',
  source_kind: 'workspace_doc',
  source_label: '工作区文档',
  title: '滨江合同（示例）',
  article: '第三条 押金',
  region: '工作区私有',
  effective: '2026-12-16',
  until: null,
  scope: null,
  url: 'javascript:alert(1)',
  document_id: 'doc_1',
  text: '甲方收取两个月租金作为押金。',
}

describe('V2 rental_knowledge tool result rendering', () => {
  it('renders verified answer with clickable citations and evidence without raw JSON', async () => {
    const MessageItem = await loadVueComponent('../src/v2/V2MessageItem.vue')
    const msg = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      tool_call_id: 'call_kb_1',
      call_index: 0,
      query: '押金退还怎么约定',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: true,
      synthesis_status: 'generated',
      answer: '根据合同第三条与条例第二十条，押金收取与退还需按约定执行。',
      message: null,
      insufficient: false,
      citations: [docItem, officialItem],
      evidence: [officialItem, docItem],
      retrieval_mode: 'hybrid',
      embedding_backend: 'local',
      reranked: false,
      model_config_hint: null,
      structured: { secret: 'must_not_appear' },
    })

    const app = createSSRApp({
      render() {
        return h(MessageItem, { message: msg })
      },
    })
    const html = await renderToString(app)
    const text = stripTags(html)

    assert.ok(text.includes('租房知识检索'))
    assert.ok(
      text.includes(
        '根据合同第三条与条例第二十条，押金收取与退还需按约定执行。',
      ),
    )
    assert.ok(text.includes('《住房租赁条例（示例）》'))
    assert.ok(text.includes('《滨江合同（示例）》'))
    assert.ok(text.includes('出租人不得无故扣押承租人押金。'))
    assert.ok(text.includes('回答已引用'))
    assert.ok(text.includes('混合检索'))
    assert.ok(text.includes('本地向量'))
    assert.ok(html.includes('https://example.gov.cn/rent-rule'))
    assert.ok(!html.includes('javascript:'))
    assert.ok(!html.includes('<pre'))
    assert.ok(!html.includes('never-show-this-raw-json'))
    assert.ok(!html.includes('must_not_appear'))
    assert.ok(!html.includes('should_not_render_extra_field'))
  })

  it('hides answer when insufficient is missing or citations cannot be verified', async () => {
    const MessageItem = await loadVueComponent('../src/v2/V2MessageItem.vue')

    const missingInsufficient = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      query: '隔音好不好',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: true,
      synthesis_status: 'generated',
      answer: '未核实的违约金结论绝对不能出现',
      message: null,
      citations: [officialItem],
      evidence: [officialItem],
      retrieval_mode: 'hybrid',
      embedding_backend: 'local',
      reranked: false,
    })

    const html1 = await renderToString(
      createSSRApp({
        render: () => h(MessageItem, { message: missingInsufficient }),
      }),
    )
    assert.ok(!html1.includes('未核实的违约金结论绝对不能出现'))
    assert.ok(stripTags(html1).includes('依据不足'))
    assert.ok(stripTags(html1).includes('出租人不得无故扣押承租人押金。'))

    const ghostCitation = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      query: '退租通知期',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: true,
      synthesis_status: 'generated',
      answer: '幽灵引用回答绝对不能出现',
      message: null,
      insufficient: false,
      citations: [{ ...officialItem, id: 'ghost_99' }],
      evidence: [officialItem],
      retrieval_mode: 'vector',
      embedding_backend: 'local',
      reranked: true,
    })

    const html2 = await renderToString(
      createSSRApp({
        render: () => h(MessageItem, { message: ghostCitation }),
      }),
    )
    assert.ok(!html2.includes('幽灵引用回答绝对不能出现'))
    assert.ok(stripTags(html2).includes('引用未能核对'))
    assert.ok(stripTags(html2).includes('ghost_99'))
    assert.ok(stripTags(html2).includes('已重排序'))
  })

  it('renders model_not_configured and generation_error with local evidence and no raw JSON', async () => {
    const MessageItem = await loadVueComponent('../src/v2/V2MessageItem.vue')

    const noModelMsg = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      query: '押金规定',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: false,
      synthesis_status: 'model_not_configured',
      answer: null,
      message:
        '未配置对话模型，综合回答不可用。以下为本地检索到的相关证据片段。',
      insufficient: null,
      citations: [],
      evidence: [officialItem],
      retrieval_mode: 'hybrid',
      embedding_backend: 'local',
      reranked: false,
      model_config_hint: '请在后端环境变量中配置。',
    })
    const htmlNoModel = await renderToString(
      createSSRApp({ render: () => h(MessageItem, { message: noModelMsg }) }),
    )
    const textNoModel = stripTags(htmlNoModel)
    assert.ok(!textNoModel.includes('仅本地检索'))
    assert.ok(textNoModel.includes('仅检索（未综合）'))
    assert.ok(textNoModel.includes('未配置对话模型，综合回答不可用'))
    assert.ok(textNoModel.includes('出租人不得无故扣押承租人押金。'))
    assert.ok(!htmlNoModel.includes('<pre'))

    const mixedOnlineMsg = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      query: '押金规定',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: false,
      synthesis_status: 'model_not_configured',
      answer: null,
      message: '未配置对话模型，综合回答不可用。',
      insufficient: null,
      citations: [],
      evidence: [officialItem],
      retrieval_mode: 'hybrid',
      embedding_backend: 'mixed',
      reranked: true,
    })
    const htmlMixed = await renderToString(
      createSSRApp({
        render: () => h(MessageItem, { message: mixedOnlineMsg }),
      }),
    )
    const textMixed = stripTags(htmlMixed)
    assert.ok(!textMixed.includes('仅本地检索'))
    assert.ok(!textMixed.includes('SiliconFlow'))
    assert.ok(textMixed.includes('混用向量（本地/在线）'))
    assert.ok(textMixed.includes('已重排序'))

    const genErrMsg = makeToolResultMessage(
      {
        tool_name: 'rental_knowledge',
        is_error: true,
        query: '违约责任',
        region: '杭州',
        as_of: '2026-12-16',
        synthesis_available: false,
        synthesis_status: 'generation_error',
        error_code: 'unverified_citations',
        message: '模型回答的引用无法核查。',
        answer: '不应展示的错误回答',
        citations: [],
        evidence: [docItem],
        retrieved_ids: ['doc_1:c000'],
        retrieval_mode: 'hybrid',
        embedding_backend: 'local',
        reranked: false,
      },
      {
        content: [
          {
            type: 'tool_result',
            tool_call_id: 'call_kb_1',
            name: 'rental_knowledge',
            content: 'error raw content',
            is_error: true,
          },
        ],
      },
    )
    const htmlErr = await renderToString(
      createSSRApp({ render: () => h(MessageItem, { message: genErrMsg }) }),
    )
    const textErr = stripTags(htmlErr)
    assert.ok(textErr.includes('综合生成失败'))
    assert.ok(textErr.includes('unverified_citations'))
    assert.ok(textErr.includes('模型回答的引用无法核查。'))
    assert.ok(textErr.includes('甲方收取两个月租金作为押金。'))
    assert.ok(!htmlErr.includes('不应展示的错误回答'))
    assert.ok(!htmlErr.includes('<pre'))
  })

  it('never falls back to raw JSON when rental_knowledge details are malformed or empty', async () => {
    const MessageItem = await loadVueComponent('../src/v2/V2MessageItem.vue')
    const malformed = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      unexpected_dump: '{"leak":"secret"}',
    })
    const html = await renderToString(
      createSSRApp({ render: () => h(MessageItem, { message: malformed }) }),
    )
    assert.ok(!html.includes('<pre'))
    assert.ok(!html.includes('never-show-this-raw-json'))
    assert.ok(!html.includes('unexpected_dump'))
    assert.ok(stripTags(html).includes('格式无法核对'))

    const toolErr = makeToolResultMessage({
      tool_name: 'rental_knowledge',
      is_error: true,
      code: 'invalid_arguments',
      message: '知识检索工具参数无效。',
    })
    assert.equal(parseKnowledgeToolDetails(toolErr.details), null)
    const htmlErr = await renderToString(
      createSSRApp({ render: () => h(MessageItem, { message: toolErr }) }),
    )
    assert.ok(stripTags(htmlErr).includes('知识检索工具参数无效。'))
    assert.ok(!htmlErr.includes('<pre'))
  })
})

describe('v2/config sanitize and api', () => {
  it('accepts safe model config fields and redacts keys, paths, and raw JSON blobs', () => {
    const safeHint =
      '未配置对话模型（缺少 RENT_AGENT_MODEL_KEY）：请在后端环境变量或 .env 中补全后重试。工作区、房源、日程、记忆、技能与文档功能不受影响。'

    const unconfigured = sanitizeModelConfig({
      model_configured: false,
      model_config_hint: safeHint,
      model_provider: 'responses',
      model_name: '',
      model_url: 'https://api.openai.com/v1',
      supports_vision: true,
      context_tokens: 128000,
      output_tokens: 4096,
      input_budget_tokens: 123904,
      min_context_tokens: 16000,
      max_context_tokens: 1000000,
      min_output_tokens: 120,
      max_output_tokens: 16384,
      min_input_budget_tokens: 12000,
      chroma_dir: 'chroma_v2',
      model_key: 'sk-should-never-appear-123456',
      api_key: 'Bearer super-secret-token',
    })
    assert.ok(unconfigured)
    assert.equal(unconfigured.modelConfigured, false)
    assert.equal(unconfigured.modelConfigHint, safeHint)
    assert.equal(unconfigured.modelProviderLabel, 'OpenAI Responses')
    assert.equal(unconfigured.modelUrl, 'https://api.openai.com')
    assert.equal(unconfigured.chromaDir, 'chroma_v2')
    assert.equal(unconfigured.redactedFieldCount, 0)
    assert.ok(!JSON.stringify(unconfigured).includes('sk-should-never-appear'))

    const privateConfig = sanitizeModelConfig({
      model_configured: false,
      model_config_hint: '请打开 /data/private/config',
      model_url: 'https://example.org/private/tenant-key',
      context_tokens: 128000,
      output_tokens: 4096,
      input_budget_tokens: 123904,
    })
    assert.equal(privateConfig?.modelConfigHint, null)
    assert.equal(privateConfig?.modelUrl, 'https://example.org')

    const hostile = sanitizeModelConfig({
      model_configured: false,
      model_config_hint:
        '密钥错误：api_key=sk-1234567890abcdef 请检查 D:\\secret\\.env',
      model_provider: 'openai',
      model_name: '{"raw":"json"}',
      model_url: 'https://user:pass@api.example.com/v1?api_key=sk-9999999999',
      supports_vision: false,
      context_tokens: 64000,
      output_tokens: 2048,
      input_budget_tokens: 61952,
      chroma_dir: 'D:\\Code\\rent-agent\\backend\\chroma_v2',
    })
    assert.ok(hostile)
    assert.equal(hostile.modelConfigHint, null)
    assert.equal(hostile.modelName, null)
    assert.equal(hostile.modelUrl, null)
    assert.equal(hostile.chromaDir, null)
    assert.equal(hostile.redactedFieldCount, 4)

    const unixPath = sanitizeModelConfig({
      model_configured: true,
      model_provider: 'anthropic',
      model_name: 'claude-test-model',
      model_url: 'https://api.anthropic.com',
      context_tokens: 128000,
      output_tokens: 4096,
      input_budget_tokens: 123904,
      chroma_dir: '/var/lib/rent/chroma_v2',
    })
    assert.ok(unixPath)
    assert.equal(unixPath.modelProviderLabel, 'Anthropic Messages')
    assert.equal(unixPath.modelUrl, 'https://api.anthropic.com')
    assert.equal(unixPath.chromaDir, null)
    assert.equal(unixPath.redactedFieldCount, 1)

    assert.equal(sanitizeModelConfig({ context_tokens: 'bad' }), null)
  })

  it('summarizes evaluation reports safely, handles empty reports, and drops invalid entries', () => {
    const empty = sanitizeEvaluationResponse({ reports: [] })
    assert.deepEqual(empty, {
      reports: [],
      skippedInvalidCount: 0,
      invalidPayload: false,
    })

    const bad = sanitizeEvaluationResponse('{"not":"an-object"}')
    assert.equal(bad.reports.length, 0)
    assert.equal(bad.invalidPayload, true)

    const mixed = sanitizeEvaluationResponse({
      reports: [
        {
          mode: 'offline',
          model: 'no-model-offline',
          case_version: 'v2-rag-24',
          corpus: 'knowledge.json',
          as_of: '2026-12-16',
          split: 'all',
          online_embeddings: false,
          secret_path:
            'D:\\Code\\rent-agent\\backend\\evals\\results\\secret.json',
          rag: {
            vector: {
              cases: [{ id: 'R1', raw_trace: 'MUST_NOT_LEAK_CASE_DETAIL' }],
              summary: {
                hit_at_5: { passed: 21, total: 21 },
                answers: { passed: 0, total: 24, evaluated: false },
                no_model_boundary: { passed: 24, total: 24 },
                secret_metric: { passed: 1, total: 1 },
              },
            },
            filtered: {
              summary: {
                hit_at_5: { passed: 21, total: 21 },
                all_evidence_at_5: { passed: 21, total: 21 },
              },
            },
          },
        },
        {
          mode: 'model',
          model: 'D:\\models\\sk-1234567890abcdef',
          case_version: 'round4-v4',
          as_of: '2026-12-01',
          split: 'all',
          tools: {
            cases: [{ id: 'T01', arguments: { secret: 'NEVER' } }],
            summary: {
              extraction: { passed: 3, total: 3 },
              end_to_end: { passed: 14, total: 14 },
            },
          },
        },
        'not-an-object',
        { random_noise: 123 },
      ],
    })

    assert.equal(mixed.invalidPayload, false)
    assert.equal(mixed.skippedInvalidCount, 2)
    assert.equal(mixed.reports.length, 2)

    const offline = mixed.reports[0]
    assert.equal(offline.modeLabel, '离线模式')
    assert.equal(offline.model, 'no-model-offline')
    assert.equal(offline.corpus, 'knowledge.json')
    const serialized = JSON.stringify(mixed)
    assert.ok(!serialized.includes('MUST_NOT_LEAK_CASE_DETAIL'))
    assert.ok(!serialized.includes('secret_path'))
    assert.ok(!serialized.includes('sk-1234567890abcdef'))
    assert.ok(!serialized.includes('secret_metric'))
    assert.ok(!serialized.includes('NEVER'))

    const answersMetric = offline.sections[0].metrics.find(
      (m) => m.key === 'answers',
    )
    assert.equal(answersMetric?.evaluated, false)
    assert.equal(mixed.reports[1].model, null)
    assert.equal(mixed.reports[1].sections[0].title, '工具评测汇总')
  })

  it('calls GET /api/v2/model-config and /api/v2/evaluation with AbortSignal', async () => {
    const requested: Array<{
      url: string
      method: string
      hasSignal: boolean
    }> = []
    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      requested.push({
        url,
        method: init?.method ?? 'GET',
        hasSignal: Boolean(init?.signal),
      })
      if (url === '/api/v2/model-config') {
        return jsonResponse({
          model_configured: false,
          model_config_hint: '未配置对话模型。',
          model_provider: 'responses',
          model_name: '',
          model_url: 'https://api.openai.com/v1',
          supports_vision: true,
          context_tokens: 128000,
          output_tokens: 4096,
          input_budget_tokens: 123904,
          chroma_dir: 'chroma_v2',
        })
      }
      if (url === '/api/v2/evaluation') {
        return jsonResponse({ reports: [] })
      }
      throw new Error(`Unexpected url: ${url}`)
    }) as typeof fetch

    const ac = new AbortController()
    const cfg = await fetchV2ModelConfig(ac.signal)
    const evalRes = await fetchV2Evaluation(ac.signal)

    assert.equal(cfg.modelConfigured, false)
    assert.equal(evalRes.reports.length, 0)
    assert.deepEqual(requested, [
      { url: '/api/v2/model-config', method: 'GET', hasSignal: true },
      { url: '/api/v2/evaluation', method: 'GET', hasSignal: true },
    ])
  })
})

describe('V2ConfigEvalPanel.vue and V2App.vue integration', () => {
  it('renders accessible read-only config/eval dialog without legacy imports or raw JSON dumps', async () => {
    const sfcPath = fileURLToPath(
      new URL('../src/v2/config/V2ConfigEvalPanel.vue', import.meta.url),
    )
    const source = readFileSync(sfcPath, 'utf8')
    assert.match(source, /<style\s+scoped>/)
    assert.match(source, /@media\s*\(max-width:/)
    assert.doesNotMatch(source, /<pre\b/)
    assert.doesNotMatch(source, /JSON\.stringify/)

    const Panel = await loadVueComponent(
      '../src/v2/config/V2ConfigEvalPanel.vue',
    )
    const html = await renderToString(
      createSSRApp({
        render: () => h(Panel, { initialTab: 'model' }),
      }),
    )
    const text = stripTags(html)
    assert.match(html, /<dialog\b/)
    assert.ok(text.includes('模型与预算配置'))
    assert.ok(text.includes('评测报告'))
    assert.ok(!text.includes('只读'))
    assert.ok(text.includes('本机设置'))
  })

  it('wires V2KnowledgePanel and V2ConfigEvalPanel into V2App.vue for desktop, mobile, and workspace switching', async () => {
    const appPath = fileURLToPath(
      new URL('../src/v2/V2App.vue', import.meta.url),
    )
    const source = readFileSync(appPath, 'utf8')
    const cssPath = fileURLToPath(new URL('../src/v2/v2.css', import.meta.url))
    const css = readFileSync(cssPath, 'utf8')

    // Knowledge panel props, events, and cleanup on workspace switch.
    assert.match(
      source,
      /import\s+V2KnowledgePanel\s+from\s+'\.\/knowledge\/V2KnowledgePanel\.vue'/,
    )
    assert.match(source, /:workspace-id="activeWorkspace\.id"/)
    assert.match(source, /:workspace-name="activeWorkspace\.name"/)
    assert.match(source, /@close="knowledgePanelOpen\s*=\s*false"/)
    assert.match(source, /knowledgePanelOpen\.value\s*=\s*false/)
    assert.match(source, /V2ConfigEvalPanel/)

    // Desktop & mobile accessible buttons inside top bar actions (not hidden in .v2-top-status).
    assert.match(source, /aria-label="打开租房法规库与工作区文档"/)
    assert.match(source, /aria-label="查看模型配置与评测报告"/)
    assert.match(css, /\.v2-header-tool-btn/)
    assert.match(
      css,
      /@media\s*\(max-width:\s*52rem\)[\s\S]*\.v2-header-tool-label[^{]*\{\s*display:\s*none;/,
    )

    const V2App = await loadVueComponent('../src/v2/V2App.vue')
    const html = await renderToString(createSSRApp({ render: () => h(V2App) }))
    const text = stripTags(html)
    assert.ok(text.includes('法规与文档'))
    assert.ok(text.includes('配置与评测'))
    assert.match(html, /aria-label="查看模型配置与评测报告"/)
  })
})
