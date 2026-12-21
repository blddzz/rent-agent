import type { MessageView } from './types'

export const DEFAULT_IMAGE_PLACEHOLDER = '[附带图片]'

const AGGREGATED_PLACEHOLDER_PATTERN = /^\[附带\s+\d+\s+张图片：(.+)\]$/
const PLACEHOLDER_NAME_SEPARATOR = '、'

export interface MessageImageDisplayItem {
  placeholder: string
  metaItems: string[]
}

function normalizeText(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

export function formatAttachmentFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return ''
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function extractListedFilenames(placeholder: string): Set<string> | null {
  const match = AGGREGATED_PLACEHOLDER_PATTERN.exec(placeholder)
  if (!match) return null
  return new Set(
    match[1]
      .split(PLACEHOLDER_NAME_SEPARATOR)
      .map((part) => part.trim())
      .filter(Boolean),
  )
}

function placeholderIncludesFilename(
  placeholder: string,
  listedFilenames: Set<string> | null,
  filename: string,
): boolean {
  if (!filename) return false
  if (listedFilenames && !filename.includes(PLACEHOLDER_NAME_SEPARATOR)) {
    return listedFilenames.has(filename)
  }
  return placeholder.includes(filename)
}

interface ImageGroup {
  placeholder: string
  listedFilenames: Set<string> | null
  metaItems: string[]
  seenMimes: Set<string>
}

export function buildMessageImageDisplayItems(
  message: Pick<MessageView, 'attachments' | 'content'>,
): MessageImageDisplayItem[] {
  const groups = new Map<string, ImageGroup>()

  function getOrCreateGroup(rawPlaceholder: unknown): ImageGroup {
    const placeholder =
      normalizeText(rawPlaceholder) || DEFAULT_IMAGE_PLACEHOLDER
    let group = groups.get(placeholder)
    if (!group) {
      group = {
        placeholder,
        listedFilenames: extractListedFilenames(placeholder),
        metaItems: [],
        seenMimes: new Set<string>(),
      }
      groups.set(placeholder, group)
    }
    return group
  }

  for (const attachment of message.attachments) {
    const group = getOrCreateGroup(attachment.placeholder)
    const filename = normalizeText(attachment.filename)
    const mimeType = normalizeText(attachment.mime_type)
    const sizeLabel = formatAttachmentFileSize(attachment.size_bytes)

    if (mimeType) {
      group.seenMimes.add(mimeType.toLowerCase())
    }

    const parts: string[] = []
    if (
      filename &&
      !placeholderIncludesFilename(
        group.placeholder,
        group.listedFilenames,
        filename,
      )
    ) {
      parts.push(filename)
    }
    if (mimeType) {
      parts.push(mimeType)
    }
    if (sizeLabel) {
      parts.push(sizeLabel)
    }
    if (parts.length > 0) {
      group.metaItems.push(parts.join(' · '))
    }
  }

  for (const block of message.content) {
    if (block.type !== 'image') continue
    const group = getOrCreateGroup(block.placeholder)
    const mimeType = normalizeText(block.mime_type)
    if (!mimeType) continue
    const mimeKey = mimeType.toLowerCase()
    if (!group.seenMimes.has(mimeKey)) {
      group.seenMimes.add(mimeKey)
      group.metaItems.push(mimeType)
    }
  }

  return [...groups.values()].map(({ placeholder, metaItems }) => ({
    placeholder,
    metaItems,
  }))
}
