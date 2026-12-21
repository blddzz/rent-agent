import type { TurnAttachment } from './agent'

export const MAX_PENDING_IMAGES = 3
export const MAX_IMAGE_EDGE_PX = 1600
export const MAX_IMAGE_BYTES = Math.floor(1.5 * 1024 * 1024)

export type AllowedImageMime = TurnAttachment['mime_type']

const ALLOWED_IMAGE_MIMES = new Set<string>([
  'image/jpeg',
  'image/png',
  'image/webp',
])

export interface PendingImage {
  id: string
  previewUrl: string
  attachment: TurnAttachment
}

export function isSupportedImageMime(mime: string): mime is AllowedImageMime {
  return ALLOWED_IMAGE_MIMES.has(mime)
}

export function isSupportedImageFile(file: File): boolean {
  return isSupportedImageMime(file.type)
}

function createId(): string {
  if (
    typeof crypto !== 'undefined' &&
    typeof crypto.randomUUID === 'function'
  ) {
    return crypto.randomUUID()
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
}

function loadImageElement(file: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file)
    const img = new Image()
    img.onload = () => {
      URL.revokeObjectURL(objectUrl)
      resolve(img)
    }
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl)
      reject(new Error('无法读取该图片，请确认图片未损坏。'))
    }
    img.src = objectUrl
  })
}

function canvasToBlob(
  canvas: HTMLCanvasElement,
  mimeType: AllowedImageMime,
  quality?: number,
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error('图片编码失败，请重试。'))
          return
        }
        resolve(blob)
      },
      mimeType,
      quality,
    )
  })
}

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = reader.result
      if (typeof result !== 'string') {
        reject(new Error('图片转换失败，请重试。'))
        return
      }
      const comma = result.indexOf(',')
      resolve(comma >= 0 ? result.slice(comma + 1) : result)
    }
    reader.onerror = () => {
      reject(new Error('图片转换失败，请重试。'))
    }
    reader.readAsDataURL(blob)
  })
}

function drawToCanvas(
  img: HTMLImageElement,
  width: number,
  height: number,
  fillOpaqueBackground: boolean,
): HTMLCanvasElement {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    throw new Error('当前浏览器不支持图片缩放处理。')
  }
  if (fillOpaqueBackground) {
    ctx.fillStyle = 'white'
    ctx.fillRect(0, 0, width, height)
  }
  ctx.drawImage(img, 0, 0, width, height)
  return canvas
}

async function encodeWithinLimit(
  img: HTMLImageElement,
  sourceMime: AllowedImageMime,
  originalFile: File,
): Promise<{ blob: Blob; mimeType: AllowedImageMime }> {
  const naturalWidth = img.naturalWidth || img.width
  const naturalHeight = img.naturalHeight || img.height
  if (!naturalWidth || !naturalHeight) {
    throw new Error('图片尺寸无效，请重新选择。')
  }

  const longest = Math.max(naturalWidth, naturalHeight)
  const needsResize = longest > MAX_IMAGE_EDGE_PX

  // Fast path: already within dimension and byte limits.
  if (!needsResize && originalFile.size <= MAX_IMAGE_BYTES) {
    return { blob: originalFile, mimeType: sourceMime }
  }

  const baseScale = needsResize ? MAX_IMAGE_EDGE_PX / longest : 1
  const targetWidth = Math.max(1, Math.round(naturalWidth * baseScale))
  const targetHeight = Math.max(1, Math.round(naturalHeight * baseScale))

  if (sourceMime === 'image/png') {
    const pngCanvas = drawToCanvas(img, targetWidth, targetHeight, false)
    const pngBlob = await canvasToBlob(pngCanvas, 'image/png')
    if (pngBlob.size <= MAX_IMAGE_BYTES) {
      return { blob: pngBlob, mimeType: 'image/png' }
    }
  }

  const preferredLossy: AllowedImageMime =
    sourceMime === 'image/webp' ? 'image/webp' : 'image/jpeg'
  const qualities = [0.84, 0.72, 0.6]
  const scales = [1, 0.8]

  let lastBlob: Blob | null = null
  let lastMime: AllowedImageMime = preferredLossy

  for (const scaleFactor of scales) {
    const width = Math.max(1, Math.round(targetWidth * scaleFactor))
    const height = Math.max(1, Math.round(targetHeight * scaleFactor))
    const canvas = drawToCanvas(
      img,
      width,
      height,
      preferredLossy === 'image/jpeg',
    )
    for (const quality of qualities) {
      let candidate = await canvasToBlob(canvas, preferredLossy, quality)
      let candidateMime: AllowedImageMime = preferredLossy
      if (
        preferredLossy === 'image/webp' &&
        candidate.type &&
        candidate.type !== 'image/webp'
      ) {
        const jpegCanvas = drawToCanvas(img, width, height, true)
        candidate = await canvasToBlob(jpegCanvas, 'image/jpeg', quality)
        candidateMime = 'image/jpeg'
      }
      lastBlob = candidate
      lastMime = candidateMime
      if (candidate.size <= MAX_IMAGE_BYTES) {
        return { blob: candidate, mimeType: candidateMime }
      }
    }
  }

  if (lastBlob && lastBlob.size <= MAX_IMAGE_BYTES) {
    return { blob: lastBlob, mimeType: lastMime }
  }
  throw new Error('图片体积过大，请裁剪或选择更小的截图（建议 1.5 MB 以内）。')
}

export async function prepareImageAttachment(
  file: File,
): Promise<PendingImage> {
  if (!isSupportedImageMime(file.type)) {
    throw new Error('仅支持 JPG、PNG、WebP 格式的房源截图。')
  }

  const img = await loadImageElement(file)
  const { blob, mimeType } = await encodeWithinLimit(img, file.type, file)
  const data_base64 = await blobToBase64(blob)
  const previewUrl = URL.createObjectURL(blob)

  return {
    id: createId(),
    previewUrl,
    attachment: {
      mime_type: mimeType,
      data_base64,
      ...(file.name ? { filename: file.name } : {}),
    },
  }
}
