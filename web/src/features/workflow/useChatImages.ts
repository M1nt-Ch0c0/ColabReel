import { useReducer, useRef } from 'react'
import type { ChatImage } from '../../api/types'
import { chatImageType, checkChatImage, MAX_CHAT_BYTES, MAX_CHAT_IMAGES, MAX_IMAGE_BYTES } from '../../lib/chatImages'
import { requestId } from '../../lib/util'
import { useStore } from '../../store/store'
import { AGENT_COPY } from './agentCopy'

const copy = AGENT_COPY.agent.composer

export interface DraftImage {
  key: string
  name: string
  size: number
  image?: ChatImage
  error?: string
}

function readFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(Error(copy.imageFailed))
    reader.readAsDataURL(file)
  })
}

export function useChatImages(session: string) {
  const drafts = useRef(new Map<string, DraftImage[]>())
  const [, refresh] = useReducer(n => n + 1, 0)
  const toast = useStore(s => s.toast)
  const entries = drafts.current.get(session) ?? []

  function put(key: string, images: DraftImage[]) {
    if (images.length) drafts.current.set(key, images)
    else drafts.current.delete(key)
    refresh()
  }

  async function read(entry: DraftImage, file: File) {
    let patch: Partial<DraftImage>
    try {
      const data_url = await readFile(file)
      await checkChatImage(data_url)
      patch = { image: { name: entry.name, size: file.size, data_url } }
    } catch (error) {
      patch = { error: error instanceof Error ? error.message : copy.imageFailed }
    }
    const current = drafts.current.get(session)
    if (current?.some(item => item.key === entry.key)) {
      put(session, current.map(item => item.key === entry.key ? { ...item, ...patch } : item))
    }
  }

  function paste(files: File[]) {
    const next = [...(drafts.current.get(session) ?? [])]
    let size = next.reduce((sum, file) => sum + file.size, 0)
    let error = ''
    for (const file of files) {
      if (next.length >= MAX_CHAT_IMAGES) { error = copy.imageCount; break }
      if (!chatImageType.test(file.type)) { error = copy.imageFormat; continue }
      if (!file.size || file.size > MAX_IMAGE_BYTES || size + file.size > MAX_CHAT_BYTES) { error = copy.imageSize; continue }
      const entry = { key: requestId(), name: (file.name || copy.imageName).slice(0, 120), size: file.size }
      size += file.size
      next.push(entry)
      void read(entry, file)
    }
    put(session, next)
    if (error) toast(error, 'err')
  }

  return {
    entries, paste,
    clear: (key = session) => put(key, []),
    remove: (key: string) => put(session, (drafts.current.get(session) ?? []).filter(item => item.key !== key)),
    restore: (images: ChatImage[]) => put(session, images.map(image => ({ key: requestId(), name: image.name, size: image.size, image }))),
  }
}
