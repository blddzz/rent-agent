import { defineComponent, h, type VNode } from 'vue'
import { isSafeHttpUrl } from './listings'

type InlineToken =
  | { kind: 'text' | 'strong' | 'code'; text: string }
  | { kind: 'link'; text: string; href: string }
type BlockToken =
  | { kind: 'paragraph' | 'heading'; content: InlineToken[] }
  | { kind: 'ordered' | 'unordered'; items: InlineToken[][]; start: number }

function inlineTokens(text: string): InlineToken[] {
  const tokens: InlineToken[] = []
  let offset = 0
  for (const match of text.matchAll(
    /`([^`\n]+)`|\*\*([^\n]+?)\*\*|__([^\n]+?)__|(?<!!)\[([^\]\n]+)\]\(([^\s()]*(?:\([^\s()]*\)[^\s()]*)*)\)/g,
  )) {
    const [raw, code, bold, alternateBold, label, href] = match
    const index = match.index
    if (index > offset)
      tokens.push({ kind: 'text', text: text.slice(offset, index) })

    const strong = bold ?? alternateBold
    if (code !== undefined) tokens.push({ kind: 'code', text: code })
    else if (strong !== undefined) tokens.push({ kind: 'strong', text: strong })
    else if (isSafeHttpUrl(href))
      tokens.push({ kind: 'link', text: label, href })
    else tokens.push({ kind: 'text', text: raw })

    offset = index + raw.length
  }
  if (offset < text.length)
    tokens.push({ kind: 'text', text: text.slice(offset) })
  return tokens
}

export function parseMarkdown(value: string): BlockToken[] {
  const blocks: BlockToken[] = []
  let paragraphs: string[] = []
  let list: Extract<BlockToken, { items: InlineToken[][] }> | undefined

  function flushParagraph() {
    if (!paragraphs.length) return
    blocks.push({
      kind: 'paragraph',
      content: inlineTokens(paragraphs.join('\n')),
    })
    paragraphs = []
  }

  for (const line of value.split(/\r?\n/)) {
    const heading = /^ {0,3}###[ \t]+(\S.*)$/.exec(line)
    if (heading) {
      flushParagraph()
      list = undefined
      blocks.push({ kind: 'heading', content: inlineTokens(heading[1]) })
      continue
    }
    const marker = /^\s{0,3}(?:(\d{1,9})[.)]|[-*+])\s+(.+)$/.exec(line)
    if (marker) {
      flushParagraph()
      const kind = marker[1] === undefined ? 'unordered' : 'ordered'
      if (list?.kind !== kind) {
        list = { kind, items: [], start: Number(marker[1] ?? 1) }
        blocks.push(list)
      }
      list.items.push(inlineTokens(marker[2]))
    } else {
      list = undefined
      if (line.trim()) paragraphs.push(line)
      else flushParagraph()
    }
  }
  flushParagraph()
  return blocks
}

function renderInline(tokens: InlineToken[]): Array<string | VNode> {
  return tokens.map((token) => {
    if (token.kind === 'text') return token.text
    if (token.kind === 'link') {
      return h(
        'a',
        { href: token.href, target: '_blank', rel: 'noopener noreferrer' },
        token.text,
      )
    }
    return h(token.kind, token.text)
  })
}

export const MarkdownMessage = defineComponent({
  props: {
    value: { type: String, required: true },
    streaming: { type: Boolean, default: false },
  },
  setup(props) {
    return () => {
      const blocks = parseMarkdown(props.value)
      const cursor = props.streaming
        ? h('span', {
            class: 'agent-stream-cursor',
            'aria-hidden': 'true',
          })
        : null
      if (!blocks.length && cursor) {
        return h('div', { class: 'markdown-message' }, [h('p', [cursor])])
      }
      return h(
        'div',
        { class: 'markdown-message' },
        blocks.map((block, blockIdx) => {
          const isLastBlock = blockIdx === blocks.length - 1
          if ('content' in block) {
            const children = renderInline(block.content)
            if (isLastBlock && cursor) children.push(cursor)
            return h(block.kind === 'heading' ? 'h3' : 'p', children)
          }
          const items = block.items.map((item, itemIdx) => {
            const children = renderInline(item)
            if (isLastBlock && itemIdx === block.items.length - 1 && cursor) {
              children.push(cursor)
            }
            return h('li', children)
          })
          return block.kind === 'ordered'
            ? h('ol', { start: block.start }, items)
            : h('ul', items)
        }),
      )
    }
  },
})
