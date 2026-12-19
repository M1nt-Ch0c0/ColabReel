import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'

const __dirname = dirname(fileURLToPath(import.meta.url))
const webRoot = resolve(__dirname, '..')

function createMemoryStorage() {
  const map = new Map()
  return {
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(String(k), String(v)) },
    removeItem: k => { map.delete(k) },
    clear: () => { map.clear() },
    key: i => [...map.keys()][i] ?? null,
    get length() { return map.size },
  }
}

Object.defineProperty(globalThis, 'localStorage', { value: createMemoryStorage(), configurable: true, writable: true })
globalThis.location ??= { search: '', pathname: '/', href: 'http://127.0.0.1/', hash: '' }
globalThis.window ??= {
  location: globalThis.location,
  localStorage: globalThis.localStorage,
  addEventListener: () => {},
  removeEventListener: () => {},
  setTimeout: globalThis.setTimeout,
  clearTimeout: globalThis.clearTimeout,
  matchMedia: () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }),
}
globalThis.document ??= {
  visibilityState: 'visible',
  hidden: false,
  documentElement: { dataset: {}, style: { setProperty: () => {} } },
  addEventListener: () => {},
  removeEventListener: () => {},
}

export const makeStep = (id, name = '分镜') => ({
  id, name, type: 'llm_script', enabled: true, pause_after: false,
  config: { scene_count: 3, style_prompt: '' },
})

export const makeWf = (over = {}) => ({
  id: 'wf1', name: '深夜拉面馆', description: '初始简介', steps: [makeStep('s1')], variables: {}, ...over,
})

export const makeRun = (over = {}) => ({
  id: 'run_1', status: 'draft', topic: '雨夜拉面', editor_revision: 'rev1',
  workflow: makeWf(), step_states: {}, logs: [], assets: [], created_at: 1, updated_at: 1, ...over,
})

export function workflowTestServer() {
  return createServer({
    root: webRoot, configFile: false, appType: 'custom',
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  })
}
