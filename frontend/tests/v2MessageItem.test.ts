import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { describe, it } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createSSRApp, h, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'
import { renderToString } from 'vue/server-renderer'

import type { MessageView } from '../src/v2/types'

const messageItemPath = fileURLToPath(
  new URL('../src/v2/V2MessageItem.vue', import.meta.url),
)
const messageItemUrl = pathToFileURL(messageItemPath).href
const cssPath = fileURLToPath(new URL('../src/v2/v2.css', import.meta.url))

let sfcHookRegistered = false
let cachedComponent: Component | null = null

async function loadMessageItemComponent(): Promise<Component> {
  if (cachedComponent) return cachedComponent
  if (!sfcHookRegistered) {
    sfcHookRegistered = true
    registerHooks({
      load(url, context, nextLoad) {
        const parsed = new URL(url)
        if (parsed.protocol === 'file:' && parsed.pathname.endsWith('.vue')) {
          parsed.search = ''
          const filename = fileURLToPath(parsed)
          const source = readFileSync(filename, 'utf8')
          const { descriptor, errors } = parse(source, { filename })
          if (errors.length > 0) {
            throw errors[0]
          }
          const compiled = compileScript(descriptor, {
            id: 'v2-message-item-test',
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
  const mod = (await import(messageItemUrl)) as {
    default: Component
  }
  cachedComponent = mod.default
  return cachedComponent
}

function makeMessage(overrides: Partial<MessageView> = {}): MessageView {
  return {
    id: 1,
    session_id: 'sess_test',
    task_id: 'task_test',
    role: 'user',
    kind: 'prompt',
    content: [],
    details: null,
    attachments: [],
    usage: null,
    stop_reason: null,
    truncated: false,
    created_at: '2026-12-16T04:02:00.000000Z',
    ...overrides,
  }
}

function countOccurrences(haystack: string, needle: string): number {
  if (!needle) return 0
  return haystack.split(needle).length - 1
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

async function renderMessage(message: MessageView): Promise<{
  html: string
  visibleText: string
}> {
  const component = await loadMessageItemComponent()
  const app = createSSRApp({
    render() {
      return h(component, { message })
    },
  })
  const html = await renderToString(app)
  return { html, visibleText: stripTags(html) }
}

describe('V2MessageItem image placeholder rendering', () => {
  it('renders the server placeholder visibly once for a user image without repeating the filename', async () => {
    const filename = 'private-plan.png'
    const placeholder = `[附带 1 张图片：${filename}]`
    const { html, visibleText } = await renderMessage(
      makeMessage({
        id: 11,
        role: 'user',
        content: [
          { type: 'text', text: '帮我看看这套房的户型图' },
          { type: 'image', mime_type: 'image/png', placeholder },
        ],
        attachments: [
          {
            filename,
            mime_type: 'image/png',
            size_bytes: 68,
            placeholder,
          },
        ],
      }),
    )

    assert.ok(visibleText.includes('帮我看看这套房的户型图'))
    assert.equal(countOccurrences(visibleText, placeholder), 1)
    assert.equal(countOccurrences(visibleText, filename), 1)
    assert.equal(countOccurrences(html, filename), 1)
    assert.ok(visibleText.includes('image/png'))
    assert.ok(visibleText.includes('68 B'))
    assert.ok(!html.includes('<img'))
  })

  it('deduplicates a shared aggregated placeholder across multiple user attachments and content image blocks', async () => {
    const nameA = 'very_long_floorplan_alpha_20261216_private.png'
    const nameB = 'very_long_floorplan_beta_20261216_private.jpg'
    const placeholder = `[附带 2 张图片：${nameA}、${nameB}]`
    const { html, visibleText } = await renderMessage(
      makeMessage({
        id: 12,
        role: 'user',
        content: [
          { type: 'text', text: '对比两张图' },
          { type: 'image', mime_type: 'image/png', placeholder },
          { type: 'image', mime_type: 'image/jpeg', placeholder },
        ],
        attachments: [
          {
            filename: nameA,
            mime_type: 'image/png',
            size_bytes: 1024,
            placeholder,
          },
          {
            filename: nameB,
            mime_type: 'image/jpeg',
            size_bytes: 2560,
            placeholder,
          },
        ],
      }),
    )

    assert.equal(countOccurrences(visibleText, placeholder), 1)
    assert.equal(countOccurrences(visibleText, nameA), 1)
    assert.equal(countOccurrences(visibleText, nameB), 1)
    assert.equal(countOccurrences(html, nameA), 1)
    assert.equal(countOccurrences(html, nameB), 1)
    assert.equal(countOccurrences(visibleText, 'image/png'), 1)
    assert.equal(countOccurrences(visibleText, 'image/jpeg'), 1)
    assert.ok(visibleText.includes('1.0 KB'))
    assert.ok(visibleText.includes('2.5 KB'))
    assert.ok(!html.includes('<img'))
  })

  it('keeps metadata for multiple attachments with identical mime type and size', async () => {
    const nameA = 'room-a.png'
    const nameB = 'room-b.png'
    const placeholder = `[附带 2 张图片：${nameA}、${nameB}]`
    const { visibleText } = await renderMessage(
      makeMessage({
        id: 13,
        role: 'user',
        content: [
          { type: 'image', mime_type: 'image/png', placeholder },
          { type: 'image', mime_type: 'image/png', placeholder },
        ],
        attachments: [
          {
            filename: nameA,
            mime_type: 'image/png',
            size_bytes: 512,
            placeholder,
          },
          {
            filename: nameB,
            mime_type: 'image/png',
            size_bytes: 512,
            placeholder,
          },
        ],
      }),
    )

    assert.equal(countOccurrences(visibleText, placeholder), 1)
    assert.equal(countOccurrences(visibleText, 'image/png'), 2)
    assert.equal(countOccurrences(visibleText, '512 B'), 2)
  })

  it('supports pure-image user messages with content image blocks or attachments only', async () => {
    const placeholderA = '[附带 1 张图片：only-with-block.png]'
    const resA = await renderMessage(
      makeMessage({
        id: 14,
        role: 'user',
        content: [
          { type: 'image', mime_type: 'image/png', placeholder: placeholderA },
        ],
        attachments: [
          {
            filename: 'only-with-block.png',
            mime_type: 'image/png',
            size_bytes: 2048,
            placeholder: placeholderA,
          },
        ],
      }),
    )
    assert.equal(countOccurrences(resA.visibleText, placeholderA), 1)
    assert.ok(resA.visibleText.includes('2.0 KB'))
    assert.ok(!resA.html.includes('v2-user-text'))

    const placeholderB = '[附带 1 张图片：only-attachment.webp]'
    const resB = await renderMessage(
      makeMessage({
        id: 15,
        role: 'user',
        content: [],
        attachments: [
          {
            filename: 'only-attachment.webp',
            mime_type: 'image/webp',
            size_bytes: 1536,
            placeholder: placeholderB,
          },
        ],
      }),
    )
    assert.equal(countOccurrences(resB.visibleText, placeholderB), 1)
    assert.ok(resB.visibleText.includes('image/webp'))
    assert.ok(resB.visibleText.includes('1.5 KB'))
  })

  it('renders content-only assistant images and deduplicates assistant attachments', async () => {
    const contentOnlyPlaceholder = '[附带 1 张图片：annotated-layout.png]'
    const contentOnly = await renderMessage(
      makeMessage({
        id: 21,
        role: 'assistant',
        kind: 'assistant',
        content: [
          {
            type: 'image',
            mime_type: 'image/png',
            placeholder: contentOnlyPlaceholder,
          },
          {
            type: 'image',
            mime_type: 'image/png',
            placeholder: contentOnlyPlaceholder,
          },
        ],
        attachments: [],
      }),
    )
    assert.equal(
      countOccurrences(contentOnly.visibleText, contentOnlyPlaceholder),
      1,
    )
    assert.equal(countOccurrences(contentOnly.visibleText, 'image/png'), 1)
    assert.ok(contentOnly.html.includes('is-assistant'))
    assert.ok(!contentOnly.html.includes('<img'))

    const mixedPlaceholder = '[附带 1 张图片：commute-map.png]'
    const mixed = await renderMessage(
      makeMessage({
        id: 22,
        role: 'assistant',
        kind: 'assistant',
        content: [
          { type: 'text', text: '已整理通勤示意图。' },
          {
            type: 'image',
            mime_type: 'image/png',
            placeholder: mixedPlaceholder,
          },
        ],
        attachments: [
          {
            filename: 'commute-map.png',
            mime_type: 'image/png',
            size_bytes: 4096,
            placeholder: mixedPlaceholder,
          },
        ],
      }),
    )
    assert.ok(mixed.visibleText.includes('已整理通勤示意图。'))
    assert.equal(countOccurrences(mixed.visibleText, mixedPlaceholder), 1)
    assert.equal(countOccurrences(mixed.visibleText, 'commute-map.png'), 1)
    assert.ok(mixed.visibleText.includes('image/png'))
    assert.ok(mixed.visibleText.includes('4.0 KB'))
    assert.ok(mixed.html.includes('is-assistant'))
  })

  it('preserves distinct placeholders from both attachments and content image blocks', async () => {
    const attPlaceholder = '[附带 1 张图片：floorplan.png]'
    const extraPlaceholder = '[附带 1 张图片：plan.png]'
    const { visibleText } = await renderMessage(
      makeMessage({
        id: 23,
        role: 'user',
        content: [
          {
            type: 'image',
            mime_type: 'image/png',
            placeholder: attPlaceholder,
          },
          {
            type: 'image',
            mime_type: 'image/webp',
            placeholder: extraPlaceholder,
          },
        ],
        attachments: [
          {
            filename: 'floorplan.png',
            mime_type: 'image/png',
            size_bytes: 256,
            placeholder: attPlaceholder,
          },
          {
            filename: 'plan.png',
            mime_type: 'image/jpeg',
            size_bytes: 128,
            placeholder: attPlaceholder,
          },
        ],
      }),
    )

    assert.equal(countOccurrences(visibleText, attPlaceholder), 1)
    assert.equal(countOccurrences(visibleText, extraPlaceholder), 1)
    assert.ok(visibleText.includes('image/png'))
    assert.ok(visibleText.includes('256 B'))
    assert.ok(visibleText.includes('image/jpeg'))
    assert.ok(visibleText.includes('128 B'))
    assert.ok(visibleText.includes('image/webp'))
    // plan.png is NOT listed in attPlaceholder (only floorplan.png is),
    // so standalone "plan.png" appears once in att metadata and once inside extraPlaceholder.
    const standalonePlanMatches =
      visibleText.match(/(?<!floor)plan\.png/g) ?? []
    assert.equal(standalonePlanMatches.length, 2)
  })

  it('falls back to [附带图片] when placeholder is blank or missing and retains safe metadata', async () => {
    const attFallback = await renderMessage(
      makeMessage({
        id: 31,
        role: 'user',
        content: [
          { type: 'image', mime_type: 'image/png', placeholder: '   ' },
        ],
        attachments: [
          {
            filename: 'fallback-a.png',
            mime_type: 'image/png',
            size_bytes: 0,
            placeholder: '',
          },
          {
            filename: 'fallback-b.jpg',
            mime_type: 'image/jpeg',
            size_bytes: 312,
            placeholder: '  ',
          },
        ],
      }),
    )
    assert.equal(countOccurrences(attFallback.visibleText, '[附带图片]'), 1)
    assert.ok(attFallback.visibleText.includes('fallback-a.png'))
    assert.ok(attFallback.visibleText.includes('fallback-b.jpg'))
    assert.ok(attFallback.visibleText.includes('image/png'))
    assert.ok(attFallback.visibleText.includes('image/jpeg'))
    assert.ok(attFallback.visibleText.includes('312 B'))
    assert.ok(!/\b0 B\b/.test(attFallback.visibleText))

    const emptyMetaFallback = await renderMessage(
      makeMessage({
        id: 32,
        role: 'assistant',
        kind: 'assistant',
        content: [{ type: 'image', mime_type: '', placeholder: '' }],
        attachments: [],
      }),
    )
    assert.equal(
      countOccurrences(emptyMetaFallback.visibleText, '[附带图片]'),
      1,
    )
    assert.ok(!emptyMetaFallback.html.includes('v2-attach-meta'))
  })

  it('does not repeat a filename that contains the separator char when already listed in the placeholder', async () => {
    const filename = '客厅、卧室.png'
    const placeholder = `[附带 1 张图片：${filename}]`
    const { visibleText } = await renderMessage(
      makeMessage({
        id: 33,
        role: 'user',
        content: [{ type: 'image', mime_type: 'image/png', placeholder }],
        attachments: [
          {
            filename,
            mime_type: 'image/png',
            size_bytes: 512,
            placeholder,
          },
        ],
      }),
    )
    assert.equal(countOccurrences(visibleText, placeholder), 1)
    assert.equal(countOccurrences(visibleText, filename), 1)
  })

  it('never renders raw image data, sha256, or unexpected media fields', async () => {
    const secretBase64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
    const secretDigest = 'deadbeefcafebabe0123456789abcdef'
    const secretDataUrl = `data:image/png;base64,${secretBase64}`
    const placeholder = '[附带 1 张图片：safe-plan.png]'
    const message = makeMessage({
      id: 41,
      role: 'user',
      content: [
        {
          type: 'image',
          mime_type: 'image/png',
          placeholder,
          data_base64: secretBase64,
          src: secretDataUrl,
        } as MessageView['content'][number],
      ],
      attachments: [
        {
          filename: 'safe-plan.png',
          mime_type: 'image/png',
          size_bytes: 68,
          placeholder,
          data_base64: secretBase64,
          sha256: secretDigest,
          url: secretDataUrl,
        } as MessageView['attachments'][number],
      ],
    })

    const { html, visibleText } = await renderMessage(message)
    assert.equal(countOccurrences(visibleText, placeholder), 1)
    assert.ok(!html.includes('<img'))
    assert.ok(!html.includes(secretBase64))
    assert.ok(!html.includes(secretDigest))
    assert.ok(!html.includes('data:image/'))
  })

  it('keeps wrapping rules for long attachment placeholders on narrow screens in v2.css', () => {
    const css = readFileSync(cssPath, 'utf8')
    assert.match(css, /\.v2-attach-note\s*\{[^}]*max-width:\s*100%/s)
    assert.match(css, /\.v2-attach-note\s*\{[^}]*min-width:\s*0/s)
    assert.match(css, /\.v2-attach-note\s*\{[^}]*overflow-wrap:\s*anywhere/s)
    assert.match(css, /\.v2-attach-list\.is-assistant\s+\.v2-attach-note\s*\{/)
  })
})

it('approval previews expose only public fields and only pending decisions offer buttons', async () => {
  await loadMessageItemComponent()
  const component = (
    await import(new URL('../src/v2/V2ApprovalCard.vue', import.meta.url).href)
  ).default
  const render = (status: string, preview: unknown) =>
    renderToString(
      createSSRApp({
        render: () =>
          h(component, {
            actionable: true,
            card: {
              status,
              title: '核对变更',
              preview,
              arguments: { secret: 'private' },
              result: { secret: 'private' },
            },
          }),
      }),
    )
  const html = await render('pending', {
    before: { max_monthly_rent_cny: 3000 },
    after: { max_monthly_rent_cny: 3500, secret: 'private' },
  })
  assert.match(html, /月租上限.*3000.*3500/s)
  assert.match(html, /批准/)
  assert.match(html, /拒绝/)
  assert.doesNotMatch(html, /private/)
  for (const [status, label] of Object.entries({
    executing: '执行中',
    failed: '执行失败',
    completed: '已完成',
    rejected: '已拒绝',
  })) {
    const history = await render(status, {
      before: null,
      after: {
        content: '喜欢朝南',
        category: 'preference',
        pinned: true,
        source_kind: 'agent',
      },
    })
    assert.ok(history.includes(label))
    assert.match(history, /喜欢朝南/)
    assert.match(history, /偏好/)
    assert.doesNotMatch(history, /<button|private/)
  }
})
