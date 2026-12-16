import type { AgentSession, Operation, SavedAgentExchange } from '../api/types'

export interface MockChatHistory {
  key: string
  rows: SavedAgentExchange[]
  operations: Operation[]
}

let db: IDBDatabase | undefined

export async function openChatHistory() {
  const empty = { sessions: [] as AgentSession[], history: [] as MockChatHistory[] }
  if (typeof indexedDB === 'undefined') return empty
  return new Promise<typeof empty>(resolve => {
    const open = indexedDB.open('colabreel.mock.chats', 1)
    open.onupgradeneeded = () => {
      open.result.createObjectStore('sessions', { keyPath: 'key' })
      open.result.createObjectStore('history', { keyPath: 'key' })
      open.result.createObjectStore('images')
    }
    open.onerror = () => resolve(empty)
    open.onsuccess = () => {
      db = open.result
      try {
        const tx = db.transaction(['sessions', 'history'])
        const sessions = tx.objectStore('sessions').getAll()
        const history = tx.objectStore('history').getAll()
        tx.oncomplete = () => resolve({ sessions: sessions.result, history: history.result })
        tx.onabort = () => resolve(empty)
        tx.onerror = () => resolve(empty)
      } catch {
        resolve(empty)
      }
    }
  }).catch(() => empty)
}

export async function readChatImages(key: string): Promise<Map<string, string>> {
  if (!db) return new Map()
  return new Promise((resolve, reject) => {
    try {
      const tx = db!.transaction('images')
      const request = tx.objectStore('images').get(key)
      request.onsuccess = () => resolve(request.result ?? new Map())
      request.onerror = () => reject(request.error)
      tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'))
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'))
    } catch (err) {
      reject(err)
    }
  })
}

export async function saveChatHistory(sessions: AgentSession[], history?: MockChatHistory, images?: Map<string, string>, deleted?: string) {
  if (!db) return
  return new Promise<void>((resolve, reject) => {
    try {
      const tx = db!.transaction(['sessions', 'history', 'images'], 'readwrite')
      const sessionStore = tx.objectStore('sessions')
      const historyStore = tx.objectStore('history')
      const imageStore = tx.objectStore('images')
      for (const session of sessions) sessionStore.put(session)
      if (history) historyStore.put(history)
      if (history && images) imageStore.put(images, history.key)
      if (deleted) { sessionStore.delete(deleted); historyStore.delete(deleted); imageStore.delete(deleted) }
      tx.oncomplete = () => resolve()
      tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'))
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'))
    } catch (err) {
      reject(err)
    }
  })
}
