import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { afterEach, describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'

import { fetchV2ModelSettings, saveV2ModelSettings } from '../src/v2/config/api'
import {
  buildChatSettingsEnablePayload,
  buildVectorSettingsEnablePayload,
  sanitizeModelSettingsStatus,
} from '../src/v2/config/sanitize'
import type { SafeModelSettingsStatus } from '../src/v2/config/types'
import { loadVueSfc, mountVueSfc, type FakeElement } from './vueTestMount'

const originalFetch = globalThis.fetch
const originalConsoleError = console.error
const originalConsoleWarn = console.warn
const originalConsoleLog = console.log

afterEach(() => {
  globalThis.fetch = originalFetch
  console.error = originalConsoleError
  console.warn = originalConsoleWarn
  console.log = originalConsoleLog
})

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeStatus(
  overrides: Partial<SafeModelSettingsStatus> = {},
): SafeModelSettingsStatus {
  return {
    chatEnabled: null,
    vectorEnabled: false,
    rerankEnabled: false,
    restartRequired: false,
    ...overrides,
  }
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

function findInputByLabel(
  mounted: Awaited<ReturnType<typeof mountVueSfc>>,
  labelText: string,
): FakeElement {
  const label = mounted.find(
    (el) => el.tagName === 'label' && el.textContent.includes(labelText),
  )
  assert.ok(label, `Missing label containing "${labelText}"`)
  const forId = label.getAttribute('for')
  if (forId) {
    const target = mounted.find((el) => el.id === forId)
    assert.ok(target, `Missing input with id "${forId}" for "${labelText}"`)
    return target
  }
  const nested = mounted.findAll(
    (el) =>
      (el.tagName === 'input' ||
        el.tagName === 'select' ||
        el.tagName === 'textarea') &&
      isDescendant(el, label),
  )[0]
  assert.ok(nested, `Missing nested control for "${labelText}"`)
  return nested
}

function isDescendant(node: FakeElement, ancestor: FakeElement): boolean {
  let cursor = node.parentNode
  while (cursor) {
    if (cursor === ancestor) return true
    cursor = cursor.parentNode
  }
  return false
}

describe('v2/config model-settings sanitization and validation', () => {
  it('accepts strictly safe status booleans/null and strips unexpected fields', () => {
    const parsed = sanitizeModelSettingsStatus({
      chat_enabled: null,
      vector_enabled: true,
      rerank_enabled: false,
      restart_required: true,
      api_key: 'sk-must-not-pass-123456',
      model_url: 'https://secret.example.test',
    })
    assert.deepEqual(parsed, {
      chatEnabled: null,
      vectorEnabled: true,
      rerankEnabled: false,
      restartRequired: true,
    })
    assert.ok(!JSON.stringify(parsed).includes('sk-must-not-pass'))

    for (const invalid of [
      null,
      'invalid',
      [],
      {
        chat_enabled: 'true',
        vector_enabled: false,
        rerank_enabled: false,
        restart_required: false,
      },
      {
        chat_enabled: true,
        vector_enabled: 1,
        rerank_enabled: false,
        restart_required: false,
      },
      {
        chat_enabled: true,
        vector_enabled: false,
        rerank_enabled: null,
        restart_required: false,
      },
      {
        chat_enabled: true,
        vector_enabled: false,
        rerank_enabled: false,
      },
    ]) {
      assert.equal(sanitizeModelSettingsStatus(invalid), null)
    }
  })

  it('validates chat enable payload and never echoes secret in error messages', () => {
    const valid = buildChatSettingsEnablePayload({
      provider: 'anthropic',
      url: 'https://api.example.test/v1/',
      model: 'claude-test-1',
      apiKey: 'fake-chat-secret-123',
    })
    assert.equal(valid.ok, true)
    assert.deepEqual(valid.payload, {
      enabled: true,
      provider: 'anthropic',
      url: 'https://api.example.test/v1',
      model: 'claude-test-1',
      api_key: 'fake-chat-secret-123',
    })

    const loopbackHttp = buildChatSettingsEnablePayload({
      provider: 'openai',
      url: 'http://127.0.0.1:11434/v1',
      model: 'local-model',
      apiKey: 'local-token',
    })
    assert.equal(loopbackHttp.ok, true)

    const badCases = [
      {
        provider: 'invalid' as 'openai',
        url: 'https://api.example.test/v1',
        model: 'gpt-test',
        apiKey: 'fake-secret-a',
      },
      {
        provider: 'openai' as const,
        url: 'http://api.example.test/v1',
        model: 'gpt-test',
        apiKey: 'fake-secret-b',
      },
      {
        provider: 'openai' as const,
        url: 'https://user:pass@api.example.test/v1?key=sk-99999999',
        model: 'gpt-test',
        apiKey: 'fake-secret-c',
      },
      {
        provider: 'responses' as const,
        url: 'https://api.example.test/v1',
        model: '../bad-model',
        apiKey: 'fake-secret-d',
      },
      {
        provider: 'responses' as const,
        url: 'https://api.example.test/v1',
        model: 'gpt-test',
        apiKey: '   ',
      },
      {
        provider: 'responses' as const,
        url: 'https://api.example.test/v1',
        model: 'gpt-test',
        apiKey: '秘密密钥-non-ascii',
      },
    ]

    for (const draft of badCases) {
      const res = buildChatSettingsEnablePayload(draft)
      assert.equal(res.ok, false)
      assert.ok(!res.error.includes(draft.apiKey.trim() || '__never__'))
      assert.ok(!res.error.includes('sk-99999999'))
    }
  })

  it('requires explicit consent and paired same-origin rerank settings for vector enable', () => {
    const noConsent = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-1',
      consent: false,
      rerankUrl: '',
      rerankModel: '',
    })
    assert.equal(noConsent.ok, false)
    assert.match(noConsent.error, /同意/)

    const onlyRerankUrl = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-2',
      consent: true,
      rerankUrl: 'https://vec.example.test/v1/rerank',
      rerankModel: '',
    })
    assert.equal(onlyRerankUrl.ok, false)
    assert.match(onlyRerankUrl.error, /同时/)

    const onlyRerankModel = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-3',
      consent: true,
      rerankUrl: '',
      rerankModel: 'rerank-test',
    })
    assert.equal(onlyRerankModel.ok, false)
    assert.match(onlyRerankModel.error, /同时/)

    const crossOriginRerank = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-4',
      consent: true,
      rerankUrl: 'https://other.example.test/v1/rerank',
      rerankModel: 'rerank-test',
    })
    assert.equal(crossOriginRerank.ok, false)
    assert.match(crossOriginRerank.error, /同源/)

    const diffPortRerank = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-5',
      consent: true,
      rerankUrl: 'https://vec.example.test:8443/v1/rerank',
      rerankModel: 'rerank-test',
    })
    assert.equal(diffPortRerank.ok, false)
    assert.match(diffPortRerank.error, /同源/)

    const withoutRerank = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-6',
      consent: true,
      rerankUrl: '',
      rerankModel: '',
    })
    assert.equal(withoutRerank.ok, true)
    assert.deepEqual(withoutRerank.payload, {
      enabled: true,
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      api_key: 'fake-vec-secret-6',
      consent: true,
    })

    const withRerank = buildVectorSettingsEnablePayload({
      url: 'https://vec.example.test:443/v1/embeddings',
      model: 'bge-test',
      apiKey: 'fake-vec-secret-7',
      consent: true,
      rerankUrl: 'https://vec.example.test/v1/rerank',
      rerankModel: 'rerank-test',
    })
    assert.equal(withRerank.ok, true)
    assert.deepEqual(withRerank.payload, {
      enabled: true,
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      api_key: 'fake-vec-secret-7',
      consent: true,
      rerank_url: 'https://vec.example.test/v1/rerank',
      rerank_model: 'rerank-test',
    })
  })
})

describe('v2/config model-settings HTTP contract and error redaction', () => {
  it('uses no-store, same-origin, X-Rent-Settings: 1, JSON content type, and strict disable payload', async () => {
    const calls: Array<{
      url: string
      method: string
      cache: RequestCache | undefined
      credentials: RequestCredentials | undefined
      headers: Headers
      body: string | null
      hasSignal: boolean
    }> = []

    globalThis.fetch = (async (input, init) => {
      calls.push({
        url: String(input),
        method: init?.method ?? 'GET',
        cache: init?.cache,
        credentials: init?.credentials,
        headers: new Headers(init?.headers),
        body: typeof init?.body === 'string' ? init.body : null,
        hasSignal: Boolean(init?.signal),
      })
      return jsonResponse({
        chat_enabled: false,
        vector_enabled: false,
        rerank_enabled: false,
        restart_required: true,
      })
    }) as typeof fetch

    const ac = new AbortController()
    const status = await fetchV2ModelSettings(ac.signal)
    assert.deepEqual(status, {
      chatEnabled: false,
      vectorEnabled: false,
      rerankEnabled: false,
      restartRequired: true,
    })

    await saveV2ModelSettings(
      'chat',
      { enabled: false, api_key: 'must-strip' } as { enabled: false },
      ac.signal,
    )
    await saveV2ModelSettings(
      'vector',
      {
        enabled: true,
        url: 'https://vec.example.test/v1/embeddings',
        model: 'bge-test',
        api_key: 'fake-vec-key',
        consent: true,
      },
      ac.signal,
    )

    assert.equal(calls.length, 3)
    assert.equal(calls[0].url, '/api/v2/model-settings')
    assert.equal(calls[0].method, 'GET')
    assert.equal(calls[0].cache, 'no-store')
    assert.equal(calls[0].credentials, 'same-origin')
    assert.equal(calls[0].hasSignal, true)

    assert.equal(calls[1].url, '/api/v2/model-settings/chat')
    assert.equal(calls[1].method, 'PUT')
    assert.equal(calls[1].cache, 'no-store')
    assert.equal(calls[1].credentials, 'same-origin')
    assert.equal(calls[1].headers.get('X-Rent-Settings'), '1')
    assert.equal(calls[1].headers.get('Content-Type'), 'application/json')
    assert.equal(calls[1].body, '{"enabled":false}')

    assert.equal(calls[2].url, '/api/v2/model-settings/vector')
    assert.equal(calls[2].method, 'PUT')
    assert.equal(calls[2].headers.get('X-Rent-Settings'), '1')
    assert.equal(calls[2].headers.get('Content-Type'), 'application/json')
    assert.deepEqual(JSON.parse(calls[2].body ?? '{}'), {
      enabled: true,
      url: 'https://vec.example.test/v1/embeddings',
      model: 'bge-test',
      api_key: 'fake-vec-key',
      consent: true,
    })
  })

  it('recognizes the actual access, validation and file errors without echoing input', async () => {
    for (const [status, code, hint] of [
      [403, 'forbidden_client', /本机.*访问/],
      [422, 'invalid_settings', /校验/],
      [500, 'settings_io_error', /文件/],
    ] as const) {
      globalThis.fetch = (async () =>
        jsonResponse(
          { detail: { code, message: 'raw-private' } },
          status,
        )) as typeof fetch
      await assert.rejects(fetchV2ModelSettings(), (error: unknown) => {
        assert.ok(error instanceof Error && 'code' in error)
        assert.equal(error.code, code)
        assert.match(error.message, hint)
        assert.doesNotMatch(error.message, /raw-private/)
        return true
      })
    }
  })

  it('never displays raw server body text or arbitrary detail.message on errors', async () => {
    const rawSecret = 'sk-LEAKED-RAW-SERVER-BODY-987654'
    globalThis.fetch = (async () =>
      jsonResponse(
        {
          detail: {
            code: 'invalid_settings',
            message: `RAW_SERVER_LEAK ${rawSecret}`,
          },
        },
        422,
      )) as typeof fetch

    await assert.rejects(
      () => saveV2ModelSettings('vector', { enabled: false }),
      (error: unknown) => {
        assert.ok(error instanceof Error)
        assert.ok(!error.message.includes(rawSecret))
        assert.ok(!error.message.includes('RAW_SERVER_LEAK'))
        assert.match(error.message, /同源/)
        return true
      },
    )

    globalThis.fetch = (async () =>
      new Response(`<html>${rawSecret}</html>`, {
        status: 502,
        headers: { 'Content-Type': 'text/html' },
      })) as typeof fetch

    await assert.rejects(
      () => fetchV2ModelSettings(),
      (error: unknown) => {
        assert.ok(error instanceof Error)
        assert.ok(!error.message.includes(rawSecret))
        assert.ok(!error.message.includes('<html'))
        return true
      },
    )

    globalThis.fetch = (async () =>
      jsonResponse({ invalid_shape: rawSecret }, 200)) as typeof fetch

    await assert.rejects(
      () => fetchV2ModelSettings(),
      (error: unknown) => {
        assert.ok(error instanceof Error)
        assert.ok(!error.message.includes(rawSecret))
        assert.match(error.message, /无法核对/)
        return true
      },
    )
  })
})

describe('V2ModelSettingsSection.vue interactive security behavior', () => {
  it('stays collapsed by default, clears passwords on collapse/success/unmount, requires consent, and never leaks secrets', async () => {
    const logged: string[] = []
    console.log = (...args: unknown[]) => logged.push(args.join(' '))
    console.warn = (...args: unknown[]) => logged.push(args.join(' '))
    console.error = (...args: unknown[]) => logged.push(args.join(' '))

    const requests: Array<{ url: string; method: string; body: string }> = []
    const leakedBody = 'sk-SERVER-ECHO-MUST-NOT-SHOW'
    let failNextVector = true

    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? init.body : ''
      requests.push({ url, method, body })
      if (url === '/api/v2/model-settings/chat') {
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: false,
          rerank_enabled: false,
          restart_required: true,
        })
      }
      if (url === '/api/v2/model-settings/vector') {
        if (failNextVector) {
          failNextVector = false
          return jsonResponse(
            {
              detail: {
                code: 'unknown_backend_code',
                message: `echoed ${leakedBody}`,
              },
            },
            500,
          )
        }
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: true,
          rerank_enabled: true,
          restart_required: true,
        })
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const Section = await loadVueSfc(
      new URL('../src/v2/config/V2ModelSettingsSection.vue', import.meta.url),
    )
    const updatedEvents: Array<{
      status: SafeModelSettingsStatus
      kind: string
    }> = []
    const mounted = await mountVueSfc(Section, {
      status: makeStatus({ chatEnabled: null, vectorEnabled: false }),
      statusLoading: false,
      statusError: '',
      onUpdated: (next: SafeModelSettingsStatus, kind: string) => {
        updatedEvents.push({ status: next, kind })
      },
    })

    // Collapsed by default: no secret inputs rendered, safe summary visible.
    assert.ok(mounted.text().includes('沿用旧配置'))
    assert.ok(
      mounted.findAll((el) => el.getAttribute('type') === 'password').length ===
        0,
    )

    // Expand settings sub-panel.
    await mounted.clickButton('展开设置')
    const expandedText = mounted.text()
    assert.match(expandedText, /重启.*生效/)
    assert.match(expandedText, /即时生效/)
    assert.match(expandedText, /全工作区/)
    assert.match(expandedText, /其他.*片段|同.*工作区.*其他/)
    assert.match(expandedText, /重排序/)
    assert.match(expandedText, /综合回答/)
    assert.ok(!expandedText.includes('SiliconFlow'))

    // Password inputs use new-password; forms disable autocomplete.
    const forms = mounted.findAll((el) => el.tagName === 'form')
    assert.equal(forms.length, 2)
    for (const form of forms) {
      assert.equal(form.getAttribute('autocomplete'), 'off')
    }
    const pwInputs = mounted.findAll(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'password',
    )
    assert.equal(pwInputs.length, 2)
    for (const pw of pwInputs) {
      assert.equal(pw.getAttribute('autocomplete'), 'new-password')
    }

    // Chat save clears password immediately and emits updated status.
    const chatSecret = 'fake-chat-pw-111'
    await mounted.type(
      findInputByLabel(mounted, '对话兼容基址'),
      'https://chat.example.test/v1',
    )
    await mounted.type(
      findInputByLabel(mounted, '对话模型名称'),
      'chat-model-1',
    )
    await mounted.type(findInputByLabel(mounted, '对话 API 密钥'), chatSecret)
    await mounted.submit(forms[0])

    assert.equal(requests.length, 1)
    assert.equal(requests[0].url, '/api/v2/model-settings/chat')
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')
    assert.ok(!mounted.text().includes(chatSecret))
    assert.equal(updatedEvents.length, 1)
    assert.equal(updatedEvents[0].kind, 'chat')
    assert.equal(updatedEvents[0].status.restartRequired, true)

    // Vector save without consent must be blocked even on direct form submit.
    const vecSecret = 'fake-vec-pw-222'
    await mounted.type(
      findInputByLabel(mounted, '向量接口地址'),
      'https://vec.example.test/v1/embeddings',
    )
    await mounted.type(findInputByLabel(mounted, '向量模型名称'), 'embed-1')
    await mounted.type(findInputByLabel(mounted, '向量 API 密钥'), vecSecret)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 1)
    assert.match(mounted.text(), /同意/)

    // Check consent and fill paired same-origin rerank -> consent is revoked and submit stays blocked.
    const consentBox = mounted.find(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
    )
    assert.ok(consentBox)
    await mounted.setChecked(consentBox, true)
    await mounted.type(
      findInputByLabel(mounted, '精排接口地址'),
      'https://vec.example.test/v1/rerank',
    )
    assert.equal(consentBox.checked, false)
    await mounted.type(findInputByLabel(mounted, '精排模型名称'), 'rerank-1')
    assert.equal(consentBox.checked, false)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 1)

    // Re-check consent -> first request returns 500 with secret body.
    await mounted.setChecked(consentBox, true)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 2)
    assert.ok(!mounted.text().includes(leakedBody))
    assert.match(mounted.text(), /未显示原始服务响应|保存或读取模型设置失败/)

    // Retry succeeds -> clears vector API key and resets consent checkbox.
    await mounted.submit(forms[1])
    assert.equal(requests.length, 3)
    assert.equal(findInputByLabel(mounted, '向量 API 密钥').value, '')
    assert.equal(consentBox.checked, false)
    assert.ok(!mounted.text().includes(vecSecret))

    // Collapse clears any newly typed secret and revokes consent.
    await mounted.type(
      findInputByLabel(mounted, '对话 API 密钥'),
      'draft-secret-333',
    )
    await mounted.setChecked(consentBox, true)
    await mounted.clickButton('收起设置')
    await mounted.clickButton('展开设置')
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')
    assert.equal(
      mounted.find(
        (el) =>
          el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
      )?.checked,
      false,
    )
    assert.ok(!mounted.text().includes('draft-secret-333'))

    // Disable chat sends strictly {enabled:false}.
    await mounted.clickButton('停用对话模型')
    assert.equal(requests[3].url, '/api/v2/model-settings/chat')
    assert.equal(requests[3].body, '{"enabled":false}')

    // No secrets logged to console.
    const allLogs = logged.join('\n')
    assert.ok(!allLogs.includes(chatSecret))
    assert.ok(!allLogs.includes(vecSecret))
    assert.ok(!allLogs.includes(leakedBody))

    // Static check: no storage persistence APIs used.
    const source = readFileSync(
      fileURLToPath(
        new URL('../src/v2/config/V2ModelSettingsSection.vue', import.meta.url),
      ),
      'utf8',
    )
    assert.doesNotMatch(source, /localStorage|sessionStorage|document\.cookie/)
    assert.doesNotMatch(source, /console\.(log|info|debug|warn|error)/)

    mounted.unmount()
  })

  it('clears unsaved secret and consent on service URL change, requires re-consent on rerank edit, and prevents reusing old keys', async () => {
    const requests: Array<{ url: string; method: string; body: string }> = []
    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? init.body : ''
      requests.push({ url, method, body })
      if (url === '/api/v2/model-settings/chat') {
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: false,
          rerank_enabled: false,
          restart_required: true,
        })
      }
      if (url === '/api/v2/model-settings/vector') {
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: true,
          rerank_enabled: true,
          restart_required: true,
        })
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const Section = await loadVueSfc(
      new URL('../src/v2/config/V2ModelSettingsSection.vue', import.meta.url),
    )
    const mounted = await mountVueSfc(Section, {
      status: makeStatus({ chatEnabled: null, vectorEnabled: false }),
      statusLoading: false,
      statusError: '',
    })

    await mounted.clickButton('展开设置')
    const forms = mounted.findAll((el) => el.tagName === 'form')
    const consentBox = mounted.find(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
    )
    assert.ok(consentBox)

    // Fill service A for both chat and vector.
    await mounted.type(
      findInputByLabel(mounted, '对话兼容基址'),
      'https://chat-a.example.test/v1',
    )
    await mounted.type(findInputByLabel(mounted, '对话模型名称'), 'chat-a')
    await mounted.type(
      findInputByLabel(mounted, '对话 API 密钥'),
      'secret-chat-a',
    )
    await mounted.type(
      findInputByLabel(mounted, '向量接口地址'),
      'https://vec-a.example.test/v1/embeddings',
    )
    await mounted.type(findInputByLabel(mounted, '向量模型名称'), 'vec-a')
    await mounted.type(
      findInputByLabel(mounted, '向量 API 密钥'),
      'secret-vec-a',
    )
    await mounted.setChecked(consentBox, true)

    // Changing vector URL clears vector key and revokes consent, without clearing chat key.
    await mounted.type(
      findInputByLabel(mounted, '向量接口地址'),
      'https://vec-b.example.test/v1/embeddings',
    )
    assert.equal(findInputByLabel(mounted, '向量 API 密钥').value, '')
    assert.equal(consentBox.checked, false)
    assert.equal(
      findInputByLabel(mounted, '对话 API 密钥').value,
      'secret-chat-a',
    )
    await mounted.submit(forms[1])
    assert.equal(requests.length, 0)

    // Changing chat URL clears chat key and blocks submitting secret-chat-a to B.
    await mounted.type(
      findInputByLabel(mounted, '对话兼容基址'),
      'https://chat-b.example.test/v1',
    )
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')
    await mounted.submit(forms[0])
    assert.equal(requests.length, 0)

    // New chat key submits to B and clears afterward so a follow-up submit cannot reuse it.
    await mounted.type(
      findInputByLabel(mounted, '对话 API 密钥'),
      'secret-chat-b',
    )
    await mounted.submit(forms[0])
    assert.equal(requests.length, 1)
    assert.equal(
      JSON.parse(requests[0].body).url,
      'https://chat-b.example.test/v1',
    )
    assert.equal(JSON.parse(requests[0].body).api_key, 'secret-chat-b')
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')
    await mounted.submit(forms[0])
    assert.equal(requests.length, 1)

    // Vector re-consent required when editing either rerank URL or rerank model.
    await mounted.type(
      findInputByLabel(mounted, '向量 API 密钥'),
      'secret-vec-b',
    )
    await mounted.setChecked(consentBox, true)
    await mounted.type(
      findInputByLabel(mounted, '精排接口地址'),
      'https://vec-b.example.test/v1/rerank',
    )
    assert.equal(consentBox.checked, false)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 1)

    await mounted.setChecked(consentBox, true)
    await mounted.type(findInputByLabel(mounted, '精排模型名称'), 'rerank-b')
    assert.equal(consentBox.checked, false)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 1)

    await mounted.setChecked(consentBox, true)
    await mounted.submit(forms[1])
    assert.equal(requests.length, 2)
    assert.deepEqual(JSON.parse(requests[1].body), {
      enabled: true,
      url: 'https://vec-b.example.test/v1/embeddings',
      model: 'vec-a',
      api_key: 'secret-vec-b',
      consent: true,
      rerank_url: 'https://vec-b.example.test/v1/rerank',
      rerank_model: 'rerank-b',
    })
    assert.equal(findInputByLabel(mounted, '向量 API 密钥').value, '')
    assert.equal(consentBox.checked, false)
    assert.ok(!mounted.text().includes('secret-chat-a'))
    assert.ok(!mounted.text().includes('secret-vec-a'))

    mounted.unmount()
  })

  it('serializes saves across both forms with a shared saving state and blocks duplicate submits', async () => {
    const chatDeferred = createDeferred<Response>()
    const vectorDeferred = createDeferred<Response>()
    const requests: Array<{ url: string; method: string; body: string }> = []

    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? init.body : ''
      requests.push({ url, method, body })
      if (url === '/api/v2/model-settings/chat') return chatDeferred.promise
      if (url === '/api/v2/model-settings/vector') return vectorDeferred.promise
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const Section = await loadVueSfc(
      new URL('../src/v2/config/V2ModelSettingsSection.vue', import.meta.url),
    )
    const mounted = await mountVueSfc(Section, {
      status: makeStatus({ chatEnabled: true, vectorEnabled: true }),
      statusLoading: false,
      statusError: '',
    })

    await mounted.clickButton('展开设置')
    const forms = mounted.findAll((el) => el.tagName === 'form')
    const consentBox = mounted.find(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
    )
    assert.ok(consentBox)

    await mounted.type(
      findInputByLabel(mounted, '对话兼容基址'),
      'https://chat.example.test/v1',
    )
    await mounted.type(findInputByLabel(mounted, '对话模型名称'), 'chat-1')
    await mounted.type(findInputByLabel(mounted, '对话 API 密钥'), 'pw-chat-1')
    await mounted.type(
      findInputByLabel(mounted, '向量接口地址'),
      'https://vec.example.test/v1/embeddings',
    )
    await mounted.type(findInputByLabel(mounted, '向量模型名称'), 'vec-1')
    await mounted.type(findInputByLabel(mounted, '向量 API 密钥'), 'pw-vec-1')
    await mounted.setChecked(consentBox, true)

    // Start chat save and leave it pending.
    await mounted.submit(forms[0])
    assert.equal(requests.length, 1)
    assert.equal(requests[0].url, '/api/v2/model-settings/chat')

    // All controls across BOTH forms are disabled while saving.
    assert.equal(findInputByLabel(mounted, '向量接口地址').disabled, true)
    assert.equal(findInputByLabel(mounted, '对话兼容基址').disabled, true)
    assert.equal(consentBox.disabled, true)
    assert.equal(mounted.buttonsByText('停用对话模型')[0].disabled, true)
    assert.equal(mounted.buttonsByText('停用在线向量')[0].disabled, true)

    // Even direct submit events cannot trigger duplicate or concurrent PUTs.
    await mounted.submit(forms[0])
    await mounted.submit(forms[1])
    assert.equal(requests.length, 1)

    // Resolve chat save -> controls unlock and vector save can proceed.
    chatDeferred.resolve(
      jsonResponse({
        chat_enabled: true,
        vector_enabled: true,
        rerank_enabled: false,
        restart_required: true,
      }),
    )
    await mounted.flush()
    assert.equal(findInputByLabel(mounted, '向量接口地址').disabled, false)
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')

    // Start vector save and leave it pending -> chat form must also lock.
    await mounted.submit(forms[1])
    assert.equal(requests.length, 2)
    assert.equal(requests[1].url, '/api/v2/model-settings/vector')
    assert.equal(findInputByLabel(mounted, '对话兼容基址').disabled, true)
    await mounted.submit(forms[0])
    assert.equal(requests.length, 2)

    vectorDeferred.resolve(
      jsonResponse({
        chat_enabled: true,
        vector_enabled: true,
        rerank_enabled: false,
        restart_required: true,
      }),
    )
    await mounted.flush()
    assert.equal(findInputByLabel(mounted, '对话兼容基址').disabled, false)
    assert.equal(findInputByLabel(mounted, '向量 API 密钥').value, '')
    assert.equal(consentBox.checked, false)

    mounted.unmount()
  })
})

describe('V2ConfigEvalPanel.vue integration with model-settings', () => {
  it('replaces read-only claim, keeps budget/eval summaries, and shows restart notice', async () => {
    globalThis.fetch = (async (input) => {
      const url = String(input)
      if (url === '/api/v2/model-config') {
        return jsonResponse({
          model_configured: true,
          model_provider: 'openai',
          model_name: 'running-model',
          model_url: 'https://run.example.test/v1',
          supports_vision: false,
          context_tokens: 128000,
          output_tokens: 4096,
          input_budget_tokens: 123904,
          chroma_dir: 'chroma_v2',
        })
      }
      if (url === '/api/v2/model-settings') {
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: false,
          rerank_enabled: false,
          restart_required: true,
        })
      }
      if (url === '/api/v2/evaluation') {
        return jsonResponse({ reports: [] })
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const Panel = await loadVueSfc(
      new URL('../src/v2/config/V2ConfigEvalPanel.vue', import.meta.url),
    )
    const mounted = await mountVueSfc(Panel, { initialTab: 'model' })
    const text = mounted.text()
    assert.ok(!text.includes('只读'))
    assert.ok(text.includes('running-model'))
    assert.ok(text.includes('128,000'))
    assert.ok(text.includes('123,904'))
    assert.match(text, /重启后端服务后生效/)
    assert.ok(text.includes('本机模型设置'))

    // Switching away from model tab clears entered passwords and revokes consent.
    await mounted.clickButton('展开设置')
    const consentBox = mounted.find(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
    )
    assert.ok(consentBox)
    await mounted.type(
      findInputByLabel(mounted, '对话 API 密钥'),
      'tab-switch-secret-444',
    )
    await mounted.type(
      findInputByLabel(mounted, '向量 API 密钥'),
      'tab-switch-vec-555',
    )
    await mounted.setChecked(consentBox, true)
    await mounted.clickButton('评测报告')
    await mounted.clickButton('模型与预算配置')
    assert.equal(findInputByLabel(mounted, '对话 API 密钥').value, '')
    assert.equal(findInputByLabel(mounted, '向量 API 密钥').value, '')
    assert.equal(consentBox.checked, false)
    assert.ok(!mounted.text().includes('tab-switch-secret-444'))
    assert.ok(!mounted.text().includes('tab-switch-vec-555'))

    mounted.unmount()
  })

  it('ignores stale in-flight GET responses and failures that settle after a newer PUT', async () => {
    const firstGet = createDeferred<Response>()
    const secondGet = createDeferred<Response>()
    const getSignals: Array<AbortSignal | null | undefined> = []
    let getCount = 0

    globalThis.fetch = (async (input, init) => {
      const url = String(input)
      if (url === '/api/v2/model-config') {
        return jsonResponse({
          model_configured: true,
          model_provider: 'openai',
          model_name: 'running-model',
          model_url: 'https://run.example.test/v1',
          supports_vision: false,
          context_tokens: 128000,
          output_tokens: 4096,
          input_budget_tokens: 123904,
          chroma_dir: 'chroma_v2',
        })
      }
      if (url === '/api/v2/model-settings') {
        getCount += 1
        getSignals.push(init?.signal)
        if (getCount === 1) return firstGet.promise
        if (getCount === 2) return secondGet.promise
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: false,
          rerank_enabled: false,
          restart_required: true,
        })
      }
      if (url === '/api/v2/model-settings/vector') {
        return jsonResponse({
          chat_enabled: null,
          vector_enabled: true,
          rerank_enabled: true,
          restart_required: false,
        })
      }
      if (url === '/api/v2/model-settings/chat') {
        return jsonResponse({
          chat_enabled: true,
          vector_enabled: true,
          rerank_enabled: true,
          restart_required: true,
        })
      }
      throw new Error(`Unexpected request: ${url}`)
    }) as typeof fetch

    const Panel = await loadVueSfc(
      new URL('../src/v2/config/V2ConfigEvalPanel.vue', import.meta.url),
    )
    const mounted = await mountVueSfc(Panel, { initialTab: 'model' })
    assert.equal(getCount, 1)

    await mounted.clickButton('展开设置')
    const forms = mounted.findAll((el) => el.tagName === 'form')
    const consentBox = mounted.find(
      (el) => el.tagName === 'input' && el.getAttribute('type') === 'checkbox',
    )
    assert.ok(consentBox)

    await mounted.type(
      findInputByLabel(mounted, '向量接口地址'),
      'https://vec.example.test/v1/embeddings',
    )
    await mounted.type(findInputByLabel(mounted, '向量模型名称'), 'embed-1')
    await mounted.type(findInputByLabel(mounted, '向量 API 密钥'), 'pw-vec-1')
    await mounted.setChecked(consentBox, true)
    await mounted.submit(forms[1])

    assert.match(mounted.text(), /已启用（含重排序）/)
    assert.equal(getSignals[0]?.aborted, true)

    // Even if stale GET #1 ignores AbortSignal and resolves later with disabled state,
    // freshly saved enabled status must stay visible.
    firstGet.resolve(
      jsonResponse({
        chat_enabled: null,
        vector_enabled: false,
        rerank_enabled: false,
        restart_required: false,
      }),
    )
    await mounted.flush()
    assert.match(mounted.text(), /已启用（含重排序）/)
    assert.ok(!mounted.text().includes('向量：本地检索'))

    // Start GET #2, complete chat PUT before GET #2 rejects with 500 -> must not wipe state.
    await mounted.clickButton('重新读取')
    assert.equal(getCount, 2)
    await mounted.type(
      findInputByLabel(mounted, '对话兼容基址'),
      'https://chat.example.test/v1',
    )
    await mounted.type(findInputByLabel(mounted, '对话模型名称'), 'chat-1')
    await mounted.type(findInputByLabel(mounted, '对话 API 密钥'), 'pw-chat-1')
    await mounted.submit(forms[0])
    assert.match(mounted.text(), /对话：已启用/)
    assert.match(mounted.text(), /重启后生效/)
    assert.equal(getSignals[1]?.aborted, true)

    secondGet.resolve(
      jsonResponse(
        { detail: { code: 'settings_io_error', message: 'boom' } },
        500,
      ),
    )
    await mounted.flush()
    assert.match(mounted.text(), /对话：已启用/)
    assert.match(mounted.text(), /已启用（含重排序）/)
    assert.ok(!mounted.text().includes('读取模型设置失败'))

    // A fresh GET #3 started AFTER the PUT still updates normally.
    await mounted.clickButton('重新读取')
    assert.equal(getCount, 3)
    assert.match(mounted.text(), /向量：本地检索/)

    mounted.unmount()
  })
})
