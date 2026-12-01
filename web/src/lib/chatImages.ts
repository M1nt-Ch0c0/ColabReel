import { AGENT_COPY } from '../features/workflow/agentCopy'

const copy = AGENT_COPY.agent.composer
export const MAX_CHAT_IMAGES = 4
export const MAX_IMAGE_BYTES = 4 * 1024 * 1024
export const MAX_CHAT_BYTES = 8 * 1024 * 1024
export const chatImageType = /^(?:image\/png|image\/jpeg|image\/webp)$/

function isAnimatedPng(raw: string) {
  // APNG places its animation control chunk before the first image data chunk.
  for (let offset = 8; offset + 12 <= raw.length;) {
    const type = raw.slice(offset + 4, offset + 8)
    if (type === 'acTL') return true
    if (type === 'IDAT' || type === 'IEND') break
    const length = raw.charCodeAt(offset) * 2 ** 24 + (raw.charCodeAt(offset + 1) << 16)
      + (raw.charCodeAt(offset + 2) << 8) + raw.charCodeAt(offset + 3)
    offset += length + 12
  }
  return false
}

export async function checkChatImage(dataUrl: string) {
  const marker = /^data:(image\/(?:png|jpeg|webp));base64,/.exec(dataUrl)
  if (!marker) throw Error(copy.imageFormat)
  const base64 = dataUrl.slice(marker[0].length)
  if (base64.length > 4 * Math.ceil(MAX_IMAGE_BYTES / 3)) throw Error(copy.imageSize)
  const raw = atob(base64)
  if (!raw.length || raw.length > MAX_IMAGE_BYTES) throw Error(copy.imageSize)
  const matches = marker[1] === 'image/png' ? raw.startsWith('\x89PNG\r\n\x1a\n')
    : marker[1] === 'image/jpeg' ? raw.startsWith('\xff\xd8\xff')
    : raw.startsWith('RIFF') && raw.slice(8, 12) === 'WEBP'
  if (!matches) throw Error(copy.imageFormat)
  if ((marker[1] === 'image/png' && isAnimatedPng(raw)) ||
      (marker[1] === 'image/webp' && raw.slice(12, 16) === 'VP8X' && (raw.charCodeAt(20) & 2))) throw Error(copy.imageFormat)
  if (typeof Image !== 'undefined') {
    const img = new Image()
    img.src = dataUrl
    await img.decode().catch(() => { throw Error(copy.imageFailed) })
    if (img.naturalWidth * img.naturalHeight > 16_000_000) throw Error(copy.imagePixels)
  }
  return raw.length
}
