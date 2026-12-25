import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { afterEach, describe, it } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createSSRApp, h, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'

import {
  answerKnowledge,
  buildKnowledgeQueryPayload,
  deleteKnowledgeDocument,
  fetchKnowledgeDocumentDetail,
  fetchKnowledgeStatus,
  listKnowledgeDocuments,
  pasteKnowledgeDocument,
  searchKnowledge,
  uploadKnowledgeDocument,
  validatePasteDocumentInput,
} from '../src/v2/knowledge/api'
import { createV2KnowledgeController } from '../src/v2/knowledge/controller'
import {
  assessKnowledgeAnswer,
  formatEvidenceDateLabel,
  formatRagEngineStatusLabel,
  formatRetrievalBackendNotice,
  formatRetrievalMeta,
  isHighlightedDocumentChunk,
  isQueryResultStale,
  parseKnowledgeToolDetails,
  safeEvidenceUrl,
} from '../src/v2/knowledge/evidence'
import type {
  KnowledgeEvidenceItem,
  KnowledgeQueryResult,
  KnowledgeRetrievalResult,
  V2KnowledgeStatus,
  WorkspaceDocument,
  WorkspaceDocumentDetail,
} from '../src/v2/knowledge/types'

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
            id: `v2-kb-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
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

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function createDeferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const makeStatus = (
  overrides?: Partial<V2KnowledgeStatus>,
): V2KnowledgeStatus => ({
  chroma_dir: 'chroma_v2',
  corpus_name: 'knowledge.json',
  source_count: 6,
  passage_count: 18,
  rag_engine: {
    configured_provider: 'auto',
    active_backend: 'local',
    embedding_model: 'local-char-ngram-2048',
    dimensions: 2048,
    hybrid_bm25_rrf: true,
    rerank_enabled: false,
    rerank_model: 'BAAI/bge-reranker-v2-m3',
    cooldown_active: false,
    fallback_reason: 'missing_api_key',
  },
  model_configured: false,
  model_config_hint: '未配置对话模型：请在后端 .env 配置模型密钥后重试。',
  ...overrides,
})

const makeDocument = (
  overrides?: Partial<WorkspaceDocument>,
): WorkspaceDocument => ({
  id: 'doc_1',
  workspace_id: 'ws_a',
  title: '星河寓租赁合同',
  filename: 'contract.md',
  doc_type: 'contract',
  mime_type: 'text/markdown',
  char_count: 680,
  chunk_count: 2,
  created_at: '2026-12-16T04:00:00Z',
  ...overrides,
})

const makeDetail = (
  overrides?: Partial<WorkspaceDocumentDetail>,
): WorkspaceDocumentDetail => ({
  ...makeDocument(),
  chunks: [
    {
      id: 'doc_1:c000',
      chunk_index: 0,
      section_label: '第三条 押金',
      text: '甲方收取两个月租金作为押金。',
    },
    {
      id: 'doc_1:c001',
      chunk_index: 1,
      section_label: '第七条 退租',
      text: '乙方提前退租需提前三十日书面通知。',
    },
  ],
  ...overrides,
})

const officialEvidence: KnowledgeEvidenceItem = {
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
}

const docEvidence: KnowledgeEvidenceItem = {
  id: 'doc_1:c000',
  source_kind: 'workspace_doc',
  source_label: '工作区文档',
  title: '星河寓租赁合同',
  article: '第三条 押金',
  region: '工作区私有',
  effective: '2026-12-16',
  until: null,
  scope: null,
  url: '',
  document_id: 'doc_1',
  text: '甲方收取两个月租金作为押金。',
}

const makeRetrieval = (
  overrides?: Partial<KnowledgeRetrievalResult>,
): KnowledgeRetrievalResult => ({
  query: '押金怎么退',
  region: '杭州',
  as_of: '2026-12-16',
  evidence: [officialEvidence, docEvidence],
  retrieval_mode: 'hybrid',
  embedding_backend: 'local',
  reranked: false,
  synthesis_available: false,
  model_config_hint: '未配置对话模型：请在后端 .env 配置模型密钥后重试。',
  ...overrides,
})

const makeAnswer = (
  overrides?: Partial<KnowledgeQueryResult>,
): KnowledgeQueryResult => ({
  query: '押金怎么退',
  region: '杭州',
  as_of: '2026-12-16',
  synthesis_available: true,
  synthesis_status: 'generated',
  answer: '根据合同第三条和条例第二十条，押金收取与退还需按约定执行。',
  message: null,
  insufficient: false,
  citations: [docEvidence, officialEvidence],
  evidence: [officialEvidence, docEvidence],
  retrieval_mode: 'hybrid',
  embedding_backend: 'local',
  reranked: false,
  model_config_hint: null,
  ...overrides,
})

describe('v2/knowledge/api contracts', () => {
  it('validates knowledge query and pasted document payloads', () => {
    const empty = buildKnowledgeQueryPayload({
      question: '   ',
      region: '',
      as_of: '',
      hybrid: true,
      use_rerank: true,
    })
    assert.equal(empty.ok, false)

    const badDate = buildKnowledgeQueryPayload({
      question: '押金',
      region: '杭州',
      as_of: '2026/12/16',
      hybrid: true,
      use_rerank: false,
    })
    assert.equal(badDate.ok, false)

    const badCalendarDate = buildKnowledgeQueryPayload({
      question: '押金',
      region: '杭州',
      as_of: '2026-02-30',
      hybrid: true,
      use_rerank: false,
    })
    assert.equal(badCalendarDate.ok, false)

    const longRegion = buildKnowledgeQueryPayload({
      question: '押金',
      region: '杭'.repeat(61),
      as_of: '',
      hybrid: true,
      use_rerank: true,
    })
    assert.equal(longRegion.ok, false)

    const valid = buildKnowledgeQueryPayload({
      question: '  押金怎么退  ',
      region: ' 杭州 ',
      as_of: '2026-12-16',
      hybrid: true,
      use_rerank: false,
    })
    assert.equal(valid.ok, true)
    assert.deepEqual(valid.payload, {
      question: '押金怎么退',
      region: '杭州',
      as_of: '2026-12-16',
      hybrid: true,
      use_rerank: false,
    })

    assert.equal(
      validatePasteDocumentInput({
        title: '   ',
        content: '正文',
        doc_type: 'contract',
      }).ok,
      false,
    )
    assert.equal(
      validatePasteDocumentInput({
        title: '标题',
        content: '  ',
        doc_type: 'note',
      }).ok,
      false,
    )
    const pasteOk = validatePasteDocumentInput({
      title: ' 补充协议 ',
      content: ' 条款内容 ',
      doc_type: 'contract',
    })
    assert.equal(pasteOk.ok, true)
    assert.deepEqual(pasteOk.payload, {
      title: '补充协议',
      content: '条款内容',
      doc_type: 'contract',
    })
  })

  it('calls V2 knowledge and document endpoints with AbortSignal and expected bodies', async () => {
    const calls: Array<{
      url: string
      method: string
      hasSignal: boolean
      body: unknown
    }> = []
    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body =
        init?.body instanceof FormData
          ? Object.fromEntries(init.body.entries())
          : typeof init?.body === 'string'
            ? JSON.parse(init.body)
            : null
      calls.push({ url, method, hasSignal: Boolean(init?.signal), body })
      if (url === '/api/v2/knowledge/status') return jsonResponse(makeStatus())
      if (url === '/api/workspaces/ws%201/documents' && method === 'GET') {
        return jsonResponse([makeDocument()])
      }
      if (url === '/api/workspaces/ws%201/documents' && method === 'POST') {
        return jsonResponse(makeDocument(), 201)
      }
      if (url === '/api/workspaces/ws%201/documents/text') {
        return jsonResponse(makeDocument(), 201)
      }
      if (
        url === '/api/workspaces/ws%201/documents/doc%2F1' &&
        method === 'GET'
      ) {
        return jsonResponse(makeDetail())
      }
      if (
        url === '/api/workspaces/ws%201/documents/doc%2F1' &&
        method === 'DELETE'
      ) {
        return jsonResponse({ deleted: true, id: 'doc/1' })
      }
      if (url === '/api/workspaces/ws%201/knowledge/search') {
        return jsonResponse(makeRetrieval())
      }
      if (url === '/api/workspaces/ws%201/knowledge/answer') {
        return jsonResponse(makeAnswer())
      }
      throw new Error(`Unexpected call: ${method} ${url}`)
    }) as typeof fetch

    const ac = new AbortController()
    await fetchKnowledgeStatus(ac.signal)
    await listKnowledgeDocuments('ws 1', ac.signal)
    const file = new File(['hello'], 'lease.txt', { type: 'text/plain' })
    await uploadKnowledgeDocument(
      'ws 1',
      file,
      { title: '自定义标题', doc_type: 'contract' },
      ac.signal,
    )
    await pasteKnowledgeDocument(
      'ws 1',
      { title: '看房笔记', content: '门窗完好', doc_type: 'note' },
      ac.signal,
    )
    await fetchKnowledgeDocumentDetail('ws 1', 'doc/1', ac.signal)
    await deleteKnowledgeDocument('ws 1', 'doc/1', ac.signal)
    await searchKnowledge(
      'ws 1',
      { question: '押金', region: '杭州', hybrid: true, use_rerank: true },
      ac.signal,
    )
    await answerKnowledge(
      'ws 1',
      { question: '押金', region: '杭州', hybrid: true, use_rerank: true },
      ac.signal,
    )

    assert.equal(calls.length, 8)
    for (const call of calls) {
      assert.equal(call.hasSignal, true, `missing signal on ${call.url}`)
    }
    assert.equal(calls[2].method, 'POST')
    assert.equal(
      (calls[2].body as Record<string, unknown>).doc_type,
      'contract',
    )
    assert.equal((calls[2].body as Record<string, unknown>).title, '自定义标题')
    assert.deepEqual(calls[3].body, {
      title: '看房笔记',
      content: '门窗完好',
      doc_type: 'note',
    })
    assert.deepEqual(calls[6].body, {
      question: '押金',
      region: '杭州',
      hybrid: true,
      use_rerank: true,
    })
    assert.equal(calls[7].url, '/api/workspaces/ws%201/knowledge/answer')
  })
})

describe('v2/knowledge/evidence verification and display', () => {
  it('suppresses inferred answer text when evidence is insufficient or citations are unverified', () => {
    const noModel = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_available: false,
        synthesis_status: 'model_not_configured',
        answer: null,
        message: '未配置对话模型，综合回答不可用。',
        insufficient: null,
        citations: [],
      }),
    )
    assert.equal(noModel.mode, 'model_not_configured')
    assert.equal(noModel.answerText, null)

    const noEv = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'no_evidence',
        answer: '不应该展示的推断文本',
        insufficient: true,
        citations: [],
        evidence: [],
      }),
    )
    assert.equal(noEv.mode, 'no_evidence')
    assert.equal(noEv.answerText, null)

    const insufficient = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generated',
        answer: '虽然依据不足但我猜违约金是两个月',
        insufficient: true,
        citations: [docEvidence],
      }),
    )
    assert.equal(insufficient.mode, 'insufficient')
    assert.equal(insufficient.answerText, null)
    assert.deepEqual(
      insufficient.verifiedCitations.map((c) => c.id),
      ['doc_1:c000'],
    )

    const missingInsufficient = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generated',
        answer: '缺少 insufficient 字段时不应展示回答',
        citations: [docEvidence],
        insufficient: undefined as unknown as boolean | null,
      }),
    )
    assert.equal(missingInsufficient.mode, 'insufficient')
    assert.equal(missingInsufficient.answerText, null)

    const stringFalseInsufficient = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generated',
        answer: '非布尔 false 不应展示回答',
        citations: [docEvidence],
        insufficient: 'false' as unknown as boolean | null,
      }),
    )
    assert.equal(stringFalseInsufficient.mode, 'insufficient')
    assert.equal(stringFalseInsufficient.answerText, null)

    const unknownStatus = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generation_error' as unknown as 'generated',
        answer: '未知状态不应展示回答',
        insufficient: false,
        citations: [docEvidence],
      }),
    )
    assert.equal(unknownStatus.mode, 'unverified')
    assert.equal(unknownStatus.answerText, null)

    const unverified = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generated',
        answer: '无来源引用不应展示',
        insufficient: false,
        citations: [{ ...officialEvidence, id: 'missing_id' }],
      }),
    )
    assert.equal(unverified.mode, 'unverified')
    assert.equal(unverified.answerText, null)

    const emptyCitations = assessKnowledgeAnswer(
      makeAnswer({
        synthesis_status: 'generated',
        answer: '空引用不应展示',
        insufficient: false,
        citations: [],
      }),
    )
    assert.equal(emptyCitations.mode, 'unverified')
    assert.equal(emptyCitations.answerText, null)

    const verified = assessKnowledgeAnswer(makeAnswer())
    assert.equal(verified.mode, 'verified')
    assert.equal(
      verified.answerText,
      '根据合同第三条和条例第二十条，押金收取与退还需按约定执行。',
    )
    assert.deepEqual(
      verified.verifiedCitations.map((c) => c.id),
      ['doc_1:c000', 'law_hz_01'],
    )
  })

  it('formats source dates, retrieval meta, safe urls, section highlight, and stale query detection', () => {
    assert.equal(
      formatEvidenceDateLabel(officialEvidence),
      '生效 2025-09-01（至 2030-01-01 前）',
    )
    assert.equal(formatEvidenceDateLabel(docEvidence), '导入 2026-12-16')
    assert.equal(
      safeEvidenceUrl({ ...officialEvidence, url: 'javascript:alert(1)' }),
      null,
    )
    assert.equal(
      safeEvidenceUrl(officialEvidence),
      'https://example.gov.cn/rent-rule',
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'local',
        reranked: false,
      }),
      ['混合检索', '本地向量', '未重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'siliconflow',
        reranked: true,
        configured_provider: 'siliconflow',
      }),
      ['混合检索', '在线向量', '已重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'mixed',
        reranked: false,
      }),
      ['混合检索', '混用向量（本地/在线）', '未重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'mixed',
        reranked: true,
        configured_provider: 'siliconflow',
      }),
      ['混合检索', '混用向量（本地/在线，部分降级）', '已重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'vector',
        embedding_backend: 'local',
        reranked: false,
        configured_provider: 'siliconflow',
      }),
      ['向量检索', '本地向量（已降级）', '未重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'local',
        reranked: false,
        configured_provider: 'auto',
        fallback_reason: 'cooldown',
      }),
      ['混合检索', '本地向量（已降级）', '未重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: null,
        reranked: false,
      }),
      ['混合检索', '向量方式未知', '未重排序'],
    )
    assert.deepEqual(
      formatRetrievalMeta({
        retrieval_mode: 'hybrid',
        embedding_backend: 'unexpected_vendor',
        reranked: false,
      }),
      ['混合检索', '向量方式未知', '未重排序'],
    )

    const onlineStatus = formatRagEngineStatusLabel({
      configured_provider: 'siliconflow',
      active_backend: 'siliconflow',
      rerank_enabled: true,
      cooldown_active: false,
      fallback_reason: null,
    })
    assert.equal(onlineStatus.label, '在线向量（含重排序）')
    assert.equal(onlineStatus.tone, 'accent')
    assert.ok(!onlineStatus.label.includes('SiliconFlow'))

    const degradedStatus = formatRagEngineStatusLabel({
      configured_provider: 'siliconflow',
      active_backend: 'local',
      rerank_enabled: false,
      cooldown_active: true,
      fallback_reason: 'cooldown',
    })
    assert.equal(degradedStatus.label, '本地向量（已降级）')
    assert.equal(degradedStatus.tone, 'warning')
    assert.match(degradedStatus.note, /不能保证|不代表/)

    const unknownStatus = formatRagEngineStatusLabel({
      configured_provider: 'mystery',
      active_backend: 'mystery',
      rerank_enabled: false,
      cooldown_active: false,
      fallback_reason: null,
    })
    assert.equal(unknownStatus.label, '检索方式未知')
    assert.equal(
      formatRetrievalBackendNotice('local', 'siliconflow', null),
      '本次结果已降级为本地向量检索；回退只能说明本次结果如何得到，不能保证服务商未收到先前请求。',
    )
    assert.match(formatRetrievalBackendNotice('mixed', 'auto', null), /混用/)
    assert.equal(
      formatRetrievalBackendNotice('local', 'local', 'configured_local'),
      '',
    )
    assert.equal(
      isHighlightedDocumentChunk(
        { section_label: '第三条 押金' },
        '第三条 押金',
      ),
      true,
    )
    assert.equal(
      isQueryResultStale(
        {
          question: '新问题',
          region: '杭州',
          as_of: '2026-12-16',
          hybrid: true,
          use_rerank: true,
        },
        makeRetrieval(),
      ),
      true,
    )
  })

  it('rejects raw JSON and unavailable synthesis even with a matching citation', () => {
    for (const overrides of [
      { answer: '{"answer":"原始内容"}' },
      { synthesis_available: false },
    ]) {
      assert.equal(
        assessKnowledgeAnswer(makeAnswer(overrides)).answerText,
        null,
      )
    }
  })

  it('keeps local evidence but hides answers with partially malformed citations', () => {
    const parsed = parseKnowledgeToolDetails({
      query: '押金规定',
      as_of: '2026-12-16',
      synthesis_status: 'generated',
      synthesis_available: true,
      insufficient: false,
      answer: '不可展示',
      citations: [officialEvidence, { id: 'unknown' }],
      evidence: [officialEvidence],
    })
    assert.ok(parsed && parsed.kind === 'result')
    assert.equal(parsed.assessment.answerText, null)
    assert.equal(parsed.evidence.length, 1)
  })

  it('parses rental_knowledge tool details safely and drops unsafe extra fields', () => {
    const parsed = parseKnowledgeToolDetails({
      query: '押金规定',
      region: '杭州',
      as_of: '2026-12-16',
      synthesis_available: true,
      synthesis_status: 'generated',
      answer: '按约定执行。',
      message: null,
      insufficient: undefined,
      citations: [officialEvidence],
      evidence: [{ ...officialEvidence, structured: { leak: 'no' } }],
      retrieval_mode: 'hybrid',
      embedding_backend: 'local',
      reranked: false,
      model_config_hint: null,
      extra_secret: 'must_strip',
    })
    assert.ok(parsed)
    assert.equal(parsed.kind, 'result')
    assert.equal(parsed.assessment.mode, 'insufficient')
    assert.equal(parsed.assessment.answerText, null)
    assert.ok(!JSON.stringify(parsed).includes('must_strip'))
    assert.ok(!JSON.stringify(parsed).includes('leak'))

    const genErr = parseKnowledgeToolDetails({
      query: '违约金',
      region: null,
      as_of: '2026-12-16',
      synthesis_available: false,
      synthesis_status: 'generation_error',
      error_code: 'output_truncated',
      message: '模型证据回答被长度上限截断。',
      answer: '不应该被解析为展示回答',
      citations: [officialEvidence],
      evidence: [docEvidence],
      retrieval_mode: 'vector',
      embedding_backend: 'local',
      reranked: false,
    })
    assert.ok(genErr)
    assert.equal(genErr.kind, 'generation_error')
    assert.equal(genErr.errorCode, 'output_truncated')
    assert.equal(genErr.evidence.length, 1)

    assert.equal(
      parseKnowledgeToolDetails({
        code: 'invalid_arguments',
        message: '参数无效',
      }),
      null,
    )
    assert.equal(parseKnowledgeToolDetails({ foo: 'bar' }), null)
  })
})

describe('v2/knowledge/controller lifecycle and isolation', () => {
  it('only loads status and documents on bind; keeps search working without model and blocks auto answer', async () => {
    const requested: string[] = []
    globalThis.fetch = (async (input) => {
      const url = String(input)
      requested.push(url)
      if (url === '/api/v2/knowledge/status') {
        return jsonResponse(makeStatus({ model_configured: false }))
      }
      if (url === '/api/workspaces/ws_a/documents') {
        return jsonResponse([makeDocument()])
      }
      if (url === '/api/workspaces/ws_a/knowledge/search') {
        return jsonResponse(makeRetrieval({ synthesis_available: false }))
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('ws_a')

    assert.deepEqual(requested, [
      '/api/v2/knowledge/status',
      '/api/workspaces/ws_a/documents',
    ])
    assert.equal(ctrl.state.synthesisAvailable, false)
    assert.equal(ctrl.state.documents.length, 1)

    ctrl.setQueryDraft({ question: '押金怎么退', region: '杭州' })
    const searched = await ctrl.runSearch()
    assert.equal(searched, true)
    assert.equal(ctrl.state.lastMode, 'search')
    assert.equal(ctrl.state.retrieval?.evidence.length, 2)
    assert.equal(ctrl.state.answer, null)

    // Explicit answer click when model is unconfigured must NOT hit /knowledge/answer.
    const answered = await ctrl.runAnswer()
    assert.equal(answered, false)
    assert.equal(
      requested.some((u) => u.endsWith('/knowledge/answer')),
      false,
    )
    assert.equal(
      requested.some((u) => u.endsWith('/embedding/test')),
      false,
    )
    assert.match(ctrl.state.queryError, /未配置对话模型/)
  })

  it('aborts in-flight requests, clears evidence/drafts, and drops stale responses on workspace switch and close', async () => {
    const docsADeferred = createDeferred<Response>()
    const searchADeferred = createDeferred<Response>()
    const signals: Record<string, AbortSignal | undefined> = {}

    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const signal = init?.signal as AbortSignal | undefined
      if (url === '/api/v2/knowledge/status') {
        return jsonResponse(makeStatus({ model_configured: true }))
      }
      if (url === '/api/workspaces/ws_a/documents') {
        signals.docsA = signal
        return docsADeferred.promise
      }
      if (url === '/api/workspaces/ws_a/knowledge/search') {
        signals.searchA = signal
        return searchADeferred.promise
      }
      if (url === '/api/workspaces/ws_b/documents') {
        signals.docsB = signal
        return jsonResponse([
          makeDocument({ id: 'doc_b', workspace_id: 'ws_b', title: 'B 合同' }),
        ])
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    const bindAPromise = ctrl.bindWorkspace('ws_a')
    ctrl.setQueryDraft({ question: 'A 工作区草稿', region: '杭州' })
    ctrl.setPasteDraft({ title: 'A 草稿标题', content: 'A 草稿正文' })
    const searchAPromise = ctrl.runSearch()

    // Switch immediately to ws_b before ws_a responses arrive.
    await ctrl.bindWorkspace('ws_b')

    assert.equal(signals.docsA?.aborted, true)
    assert.equal(signals.searchA?.aborted, true)
    assert.equal(ctrl.state.queryDraft.question, '')
    assert.equal(ctrl.state.pasteDraft.title, '')
    assert.equal(ctrl.state.retrieval, null)
    assert.equal(ctrl.state.answer, null)
    assert.deepEqual(
      ctrl.state.documents.map((d) => d.id),
      ['doc_b'],
    )

    // Resolving delayed ws_a responses must NOT pollute ws_b state.
    docsADeferred.resolve(
      jsonResponse([
        makeDocument({ id: 'doc_a', workspace_id: 'ws_a', title: 'A 合同' }),
      ]),
    )
    searchADeferred.resolve(jsonResponse(makeRetrieval()))
    await Promise.all([bindAPromise, searchAPromise])

    assert.deepEqual(
      ctrl.state.documents.map((d) => d.id),
      ['doc_b'],
    )
    assert.equal(ctrl.state.retrieval, null)
    assert.equal(ctrl.state.queryError, '')

    // Closing unbinds and wipes everything including drafts and docs.
    ctrl.setQueryDraft({ question: '即将关闭的草稿' })
    ctrl.unbind()
    assert.equal(ctrl.state.workspaceId, '')
    assert.equal(ctrl.state.documents.length, 0)
    assert.equal(ctrl.state.queryDraft.question, '')
    assert.equal(ctrl.state.retrieval, null)
  })

  it('keeps the retrieval context of a previous result when settings refresh', async () => {
    const status = makeStatus({ model_configured: true })
    status.rag_engine.configured_provider = 'siliconflow'
    status.rag_engine.fallback_reason = 'cooldown'
    globalThis.fetch = (async (input) => {
      switch (String(input)) {
        case '/api/v2/knowledge/status':
          return jsonResponse(status)
        case '/api/workspaces/ws_a/documents':
          return jsonResponse([])
        case '/api/workspaces/ws_a/knowledge/search':
          return jsonResponse(makeRetrieval({ synthesis_available: true }))
        case '/api/workspaces/ws_a/knowledge/answer':
          return jsonResponse(makeAnswer())
        default:
          throw new Error('Unexpected request')
      }
    }) as typeof fetch
    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('ws_a')
    ctrl.setQueryDraft({ question: '退租违约金' })
    assert.equal(await ctrl.runSearch(), true)
    status.rag_engine.configured_provider = 'local'
    status.rag_engine.fallback_reason = 'configured_local'
    assert.equal(await ctrl.loadStatus(), true)
    assert.equal(ctrl.state.status?.rag_engine.configured_provider, 'local')
    assert.equal(ctrl.state.resultEngine?.fallback_reason, 'cooldown')
    assert.equal(await ctrl.runAnswer(), true)
    assert.equal(ctrl.state.resultEngine?.fallback_reason, 'configured_local')
    ctrl.unbind()
    assert.equal(ctrl.state.resultEngine, null)
  })

  it('handles explicit answer returning model_not_configured and insufficient evidence honestly', async () => {
    let callCount = 0
    globalThis.fetch = (async (input) => {
      const url = String(input)
      if (url === '/api/v2/knowledge/status') {
        return jsonResponse(makeStatus({ model_configured: true }))
      }
      if (url === '/api/workspaces/ws_a/documents') {
        return jsonResponse([])
      }
      if (url === '/api/workspaces/ws_a/knowledge/answer') {
        callCount += 1
        if (callCount === 1) {
          return jsonResponse(
            makeAnswer({
              synthesis_available: false,
              synthesis_status: 'model_not_configured',
              answer: null,
              message: '未配置对话模型，综合回答不可用。以下为本地检索结果。',
              insufficient: null,
              citations: [],
            }),
          )
        }
        return jsonResponse(
          makeAnswer({
            synthesis_status: 'generated',
            answer: '不该展示的推测结论',
            insufficient: true,
            citations: [officialEvidence],
          }),
        )
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('ws_a')
    ctrl.setQueryDraft({ question: '退租违约金' })

    const ok1 = await ctrl.runAnswer()
    assert.equal(ok1, true)
    assert.equal(ctrl.state.synthesisAvailable, false)
    assert.equal(ctrl.state.answerAssessment?.mode, 'model_not_configured')
    assert.equal(ctrl.state.answerAssessment?.answerText, null)
    assert.equal(ctrl.state.answer?.evidence.length, 2)

    // Re-sync status to model_configured=true to test insufficient evidence handling.
    await ctrl.loadStatus()
    const ok2 = await ctrl.runAnswer()
    assert.equal(ok2, true)
    assert.equal(ctrl.state.answerAssessment?.mode, 'insufficient')
    assert.equal(ctrl.state.answerAssessment?.answerText, null)
  })

  it('supports paste, upload, chunk preview, and delete confirmation clearing matching preview', async () => {
    let docs = [makeDocument()]
    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      if (url === '/api/v2/knowledge/status') return jsonResponse(makeStatus())
      if (url === '/api/workspaces/ws_a/documents' && method === 'GET') {
        return jsonResponse(docs)
      }
      if (url === '/api/workspaces/ws_a/documents/text' && method === 'POST') {
        const created = makeDocument({ id: 'doc_2', title: '看房笔记' })
        docs = [created, ...docs]
        return jsonResponse(created, 201)
      }
      if (url === '/api/workspaces/ws_a/documents' && method === 'POST') {
        const created = makeDocument({ id: 'doc_3', title: '上传合同' })
        docs = [created, ...docs]
        return jsonResponse(created, 201)
      }
      if (url === '/api/workspaces/ws_a/documents/doc_1' && method === 'GET') {
        return jsonResponse(makeDetail())
      }
      if (
        url === '/api/workspaces/ws_a/documents/doc_1' &&
        method === 'DELETE'
      ) {
        docs = docs.filter((item) => item.id !== 'doc_1')
        return jsonResponse({ deleted: true, id: 'doc_1' })
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('ws_a')

    ctrl.setPasteDraft({
      title: '看房笔记',
      content: '已确认门窗完好。',
      doc_type: 'note',
    })
    assert.equal(await ctrl.submitPasteDocument(), true)
    assert.equal(ctrl.state.pasteDraft.title, '')
    assert.equal(
      ctrl.state.documents.some((d) => d.id === 'doc_2'),
      true,
    )

    ctrl.selectUploadFile(
      new File(['押金条款'], 'extra.md', { type: 'text/markdown' }),
    )
    assert.equal(await ctrl.submitUploadDocument(), true)
    assert.equal(ctrl.state.uploadDraft.file, null)
    assert.equal(
      ctrl.state.documents.some((d) => d.id === 'doc_3'),
      true,
    )

    assert.equal(await ctrl.openDocumentPreview('doc_1', '第三条 押金'), true)
    assert.equal(ctrl.state.previewDoc?.id, 'doc_1')
    assert.equal(ctrl.state.previewHighlightSection, '第三条 押金')

    ctrl.requestDeleteDocument('doc_1')
    assert.equal(ctrl.state.deletingDocId, 'doc_1')
    assert.equal(await ctrl.confirmDeleteDocument('doc_1'), true)
    assert.equal(ctrl.state.deletingDocId, null)
    assert.equal(ctrl.state.previewDoc, null)
    assert.equal(
      ctrl.state.documents.some((d) => d.id === 'doc_1'),
      false,
    )
  })

  it('drops delayed earlier search responses and swallows AbortError without flashing errors', async () => {
    const first = createDeferred<Response>()
    const second = createDeferred<Response>()
    let searchCalls = 0
    let firstSignal: AbortSignal | undefined

    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      if (url === '/api/v2/knowledge/status') return jsonResponse(makeStatus())
      if (url === '/api/workspaces/ws_a/documents') return jsonResponse([])
      if (url === '/api/workspaces/ws_a/knowledge/search') {
        searchCalls += 1
        if (searchCalls === 1) {
          firstSignal = init?.signal as AbortSignal | undefined
          return first.promise
        }
        return second.promise
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('ws_a')

    ctrl.setQueryDraft({ question: '旧查询' })
    const p1 = ctrl.runSearch()
    ctrl.setQueryDraft({ question: '新查询' })
    const p2 = ctrl.runSearch()

    assert.equal(firstSignal?.aborted, true)

    second.resolve(
      jsonResponse(makeRetrieval({ query: '新查询', evidence: [docEvidence] })),
    )
    assert.equal(await p2, true)

    first.reject(new DOMException('aborted', 'AbortError'))
    assert.equal(await p1, false)

    assert.equal(ctrl.state.retrieval?.query, '新查询')
    assert.equal(ctrl.state.queryError, '')
    assert.equal(ctrl.state.queryLoading, false)
  })

  it('does not issue network requests when bound to an empty workspace id', async () => {
    let calls = 0
    globalThis.fetch = (async () => {
      calls += 1
      throw new Error('Should not fetch')
    }) as typeof fetch

    const ctrl = createV2KnowledgeController()
    await ctrl.bindWorkspace('   ')
    assert.equal(calls, 0)
    assert.equal(await ctrl.runSearch(), false)
    assert.match(ctrl.state.queryError, /工作区/)
  })
})

describe('v2/knowledge/V2KnowledgePanel.vue SSR & boundaries', () => {
  it('renders accessible dialog popup without legacy Agent imports or demo fallbacks', async () => {
    const sfcPath = fileURLToPath(
      new URL('../src/v2/knowledge/V2KnowledgePanel.vue', import.meta.url),
    )
    const source = readFileSync(sfcPath, 'utf8')
    assert.match(source, /<style\s+scoped>/)
    assert.match(source, /@media\s*\(max-width:/)
    assert.match(source, /defineProps<\{[\s\S]*workspaceId:\s*string/)
    assert.match(source, /workspaceName:\s*string/)
    assert.match(source, /defineEmits<\{[\s\S]*close:\s*\[\]/)
    assert.doesNotMatch(
      source,
      /['"]\.\.\/\.\.\/(agent|session\/|Agent|WorkspaceDocumentsPanel|WorkspaceDocumentPreviewDialog)/,
    )

    const comp = await loadVueComponent(
      '../src/v2/knowledge/V2KnowledgePanel.vue',
    )
    const app = createSSRApp({
      render() {
        return h(comp, {
          workspaceId: 'ws_demo',
          workspaceName: '滨江一居找房',
        })
      },
    })
    const html = await renderToString(app)
    assert.match(html, /<dialog\b/)
    assert.match(html, /滨江一居找房/)
    assert.match(html, /法规与文档检索/)
    assert.match(html, /工作区文档/)
    assert.match(html, /检索证据/)
    assert.match(html, /综合回答/)
    assert.ok(!source.includes('仅本地检索'))
    assert.ok(!source.includes('SiliconFlow'))
  })
})
