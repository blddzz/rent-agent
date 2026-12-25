import { readFileSync } from 'node:fs'
import { registerHooks, stripTypeScriptTypes } from 'node:module'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { createRenderer, nextTick, toRaw, type Component } from 'vue'
import { compileScript, parse } from 'vue/compiler-sfc'

const dialogOpenState = new WeakMap<object, boolean>()

export type EventListenerFn = (event: FakeEvent) => unknown

export interface FakeEvent {
  type: string
  target: FakeElement
  currentTarget: FakeElement
  defaultPrevented: boolean
  preventDefault(): void
  stopPropagation(): void
}

export interface FakeNode {
  nodeType: 1 | 3 | 8
  parentNode: FakeElement | null
  text: string
}

export class FakeTextNode implements FakeNode {
  nodeType = 3 as const
  parentNode: FakeElement | null = null
  text: string

  constructor(text: string) {
    this.text = text
  }
}

export class FakeCommentNode implements FakeNode {
  nodeType = 8 as const
  parentNode: FakeElement | null = null
  text: string

  constructor(text: string) {
    this.text = text
  }
}

export class FakeElement implements FakeNode {
  nodeType = 1 as const
  parentNode: FakeElement | null = null
  text = ''
  tagName: string
  children: FakeNode[] = []
  props: Record<string, unknown> = {}
  listeners = new Map<string, Set<EventListenerFn>>()
  style: Record<string, string> = {}
  composing = false
  focused = false
  private onFocus?: (el: FakeElement) => void

  constructor(tagName: string, onFocus?: (el: FakeElement) => void) {
    this.tagName = tagName.toLowerCase()
    this.onFocus = onFocus
  }

  get open(): boolean {
    return dialogOpenState.get(toRaw(this)) ?? false
  }

  get value(): string {
    return this.props.value == null ? '' : String(this.props.value)
  }

  set value(next: string) {
    this.props.value = next
  }

  get checked(): boolean {
    return Boolean(this.props.checked)
  }

  set checked(next: boolean) {
    this.props.checked = next
  }

  get disabled(): boolean {
    return Boolean(this.props.disabled)
  }

  get id(): string {
    return this.props.id == null ? '' : String(this.props.id)
  }

  get textContent(): string {
    return this.children
      .map((child) =>
        child instanceof FakeElement
          ? child.textContent
          : child.nodeType === 3
            ? child.text
            : '',
      )
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim()
  }

  get classList() {
    const read = () =>
      new Set(
        String(this.props.class ?? '')
          .split(/\s+/)
          .filter(Boolean),
      )
    return {
      add: (...names: string[]) => {
        const set = read()
        for (const name of names) set.add(name)
        this.props.class = [...set].join(' ')
      },
      remove: (...names: string[]) => {
        const set = read()
        for (const name of names) set.delete(name)
        this.props.class = [...set].join(' ')
      },
      contains: (name: string) => read().has(name),
    }
  }

  setAttribute(key: string, value: string) {
    this.props[key] = value
  }

  getAttribute(key: string): string | null {
    const value = this.props[key]
    if (value === undefined || value === null || value === false) return null
    return value === true ? '' : String(value)
  }

  removeAttribute(key: string) {
    delete this.props[key]
  }

  addEventListener(type: string, listener: EventListenerFn) {
    const normalized = type.toLowerCase()
    const list = this.listeners.get(normalized) ?? new Set<EventListenerFn>()
    list.add(listener)
    this.listeners.set(normalized, list)
  }

  removeEventListener(type: string, listener: EventListenerFn) {
    this.listeners.get(type.toLowerCase())?.delete(listener)
  }

  showModal() {
    dialogOpenState.set(toRaw(this), true)
  }

  close() {
    dialogOpenState.set(toRaw(this), false)
  }

  focus() {
    this.onFocus?.(toRaw(this))
  }

  getBoundingClientRect() {
    return { left: 0, right: 800, top: 0, bottom: 600 }
  }

  dispatch(type: string, currentTarget: FakeElement = this): FakeEvent {
    const event: FakeEvent = {
      type,
      target: this,
      currentTarget,
      defaultPrevented: false,
      preventDefault() {
        event.defaultPrevented = true
      },
      stopPropagation() {},
    }
    const lower = type.toLowerCase()
    const listeners = this.listeners.get(lower)
    if (listeners) {
      for (const listener of [...listeners]) {
        listener(event)
      }
    }
    const propKey = `on${type.charAt(0).toUpperCase()}${type.slice(1)}`
    const handler = this.props[propKey]
    invokeHandler(handler, event)
    return event
  }
}

function invokeHandler(handler: unknown, event: FakeEvent) {
  if (typeof handler === 'function') {
    ;(handler as (ev: FakeEvent) => unknown)(event)
  } else if (Array.isArray(handler)) {
    for (const item of handler) invokeHandler(item, event)
  }
}

function isInsideFieldsetDisabled(el: FakeElement): boolean {
  let cursor: FakeElement | null = el.parentNode
  while (cursor) {
    if (cursor.tagName === 'fieldset' && cursor.disabled) return true
    cursor = cursor.parentNode
  }
  return false
}

let vueHookRegistered = false
const componentCache = new Map<string, Component>()

export async function loadVueSfc(fileUrl: URL): Promise<Component> {
  const filePath = fileURLToPath(fileUrl)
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
            id: `node-test-${filename.split(/[\\/]/).pop() ?? 'sfc'}`,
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

export interface MountedVue {
  root: FakeElement
  text(): string
  findAll(predicate: (el: FakeElement) => boolean): FakeElement[]
  find(predicate: (el: FakeElement) => boolean): FakeElement | undefined
  buttonsByText(label: string): FakeElement[]
  clickButton(label: string): Promise<void>
  click(el: FakeElement): Promise<void>
  type(el: FakeElement, value: string): Promise<void>
  setChecked(el: FakeElement, checked: boolean): Promise<void>
  submit(form: FakeElement): Promise<void>
  focusedElement(): FakeElement | null
  flush(): Promise<void>
  unmount(): void
}

export async function flushPromises(turns = 5): Promise<void> {
  for (let i = 0; i < turns; i++) {
    await nextTick()
    await new Promise<void>((resolve) => setImmediate(resolve))
  }
  await nextTick()
}

export async function mountVueSfc(
  component: Component,
  props: Record<string, unknown> = {},
): Promise<MountedVue> {
  let focused: FakeElement | null = null
  const onFocus = (el: FakeElement) => {
    focused = el
  }

  const renderer = createRenderer<FakeNode, FakeElement>({
    patchProp(el, key, _prevValue, nextValue) {
      if (key === 'class') {
        el.props.class =
          typeof nextValue === 'string'
            ? nextValue
            : Array.isArray(nextValue)
              ? nextValue.filter(Boolean).join(' ')
              : nextValue && typeof nextValue === 'object'
                ? Object.entries(nextValue as Record<string, unknown>)
                    .filter(([, enabled]) => Boolean(enabled))
                    .map(([name]) => name)
                    .join(' ')
                : ''
        return
      }
      if (key === 'style' && nextValue && typeof nextValue === 'object') {
        Object.assign(el.style, nextValue)
        return
      }
      if (
        nextValue === null ||
        nextValue === undefined ||
        nextValue === false
      ) {
        if (key === 'checked' || key === 'disabled' || key === 'required') {
          el.props[key] = false
        } else {
          delete el.props[key]
        }
        return
      }
      el.props[key] = nextValue
    },
    insert(child, parent, anchor) {
      if (child.parentNode) {
        const oldIdx = child.parentNode.children.indexOf(child)
        if (oldIdx >= 0) child.parentNode.children.splice(oldIdx, 1)
      }
      child.parentNode = parent
      if (anchor) {
        const idx = parent.children.indexOf(anchor)
        if (idx >= 0) {
          parent.children.splice(idx, 0, child)
          return
        }
      }
      parent.children.push(child)
    },
    remove(child) {
      if (!child.parentNode) return
      const idx = child.parentNode.children.indexOf(child)
      if (idx >= 0) child.parentNode.children.splice(idx, 1)
      child.parentNode = null
    },
    createElement: (type) => new FakeElement(type, onFocus),
    createText: (text) => new FakeTextNode(text),
    createComment: (text) => new FakeCommentNode(text),
    setText(node, text) {
      node.text = text
    },
    setElementText(el, text) {
      el.children = text ? [new FakeTextNode(text)] : []
    },
    parentNode: (node) => node.parentNode,
    nextSibling(node) {
      if (!node.parentNode) return null
      const idx = node.parentNode.children.indexOf(node)
      return idx >= 0 ? (node.parentNode.children[idx + 1] ?? null) : null
    },
  })

  const root = new FakeElement('div', onFocus)
  const app = renderer.createApp(component, props)
  app.mount(root)
  await flushPromises()

  function findAll(
    predicate: (el: FakeElement) => boolean,
    node: FakeElement = root,
  ): FakeElement[] {
    const matches: FakeElement[] = []
    for (const child of node.children) {
      if (child instanceof FakeElement) {
        if (predicate(child)) matches.push(child)
        matches.push(...findAll(predicate, child))
      }
    }
    return matches
  }

  function buttonsByText(label: string): FakeElement[] {
    return findAll((el) => el.tagName === 'button' && el.textContent === label)
  }

  async function click(el: FakeElement) {
    if (el.disabled || isInsideFieldsetDisabled(el)) return
    el.dispatch('click')
    await flushPromises()
  }

  async function clickButton(label: string) {
    const matches = buttonsByText(label)
    if (matches.length !== 1) {
      throw new Error(
        `Expected exactly 1 button with text "${label}", found ${matches.length}. Available: ${findAll(
          (el) => el.tagName === 'button',
        )
          .map((b) => b.textContent || String(b.props['aria-label'] ?? ''))
          .join(' | ')}`,
      )
    }
    await click(matches[0])
  }

  return {
    root,
    text: () => root.textContent,
    findAll: (predicate) => findAll(predicate),
    find: (predicate) => findAll(predicate)[0],
    buttonsByText,
    clickButton,
    click,
    async type(el, value) {
      if (el.disabled || isInsideFieldsetDisabled(el)) return
      el.value = value
      el.dispatch('input')
      await flushPromises()
    },
    async setChecked(el, checked) {
      if (el.disabled || isInsideFieldsetDisabled(el)) return
      el.checked = checked
      el.dispatch('change')
      await flushPromises()
    },
    async submit(form) {
      form.dispatch('submit')
      await flushPromises()
    },
    focusedElement: () => focused,
    flush: () => flushPromises(),
    unmount: () => app.unmount(),
  }
}
