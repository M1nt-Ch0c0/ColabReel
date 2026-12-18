// 唯一的网络出口。组件只调用 api.xxx()，不直接 fetch，全部走同源 /api/*。
import type { components, paths } from './schema'
import type {
  AgentDoneEvent,
  AgentEvent,
  AgentSettingsPatch,
  AgentTurnBody,
  AnswerAgentQuestion,
  CleanupBody,
  ComfyPresetBody,
  ComposerPatch,
  ComposerPrompt,
  ComposerSync,
  ConversationTimeline,
  CreateRunBody,
  CreateSessionBody,
  CropBox,
  EditMask,
  ErrorCode,
  ErrorDetails,
  GeneratePayload,
  GenerationCompute,
  GrabOptions,
  Lora,
  LoraTarget,
  Operation,
  ProposalAction,
  ProxyProfileBody,
  PurgeTrashBody,
  RewriteBody,
  RewriteInput,
  Round,
  ShotEdit,
  ShotWriteResult,
  StudioPresetBody,
  UpdateRunBody,
  UseRoundOptions,
  WfDef,
  WfRun,
  WorkflowsResponse,
  WorkflowTemplateBody,
} from './types'

type S = components['schemas']
type Route = keyof paths
type Verb = 'get' | 'post' | 'patch' | 'delete'

type Method<P extends Route> = {
  [M in Extract<keyof paths[P], Verb>]: NonNullable<paths[P][M]> extends never ? never : M
}[Extract<keyof paths[P], Verb>]

type GetRoute = {
  [P in Route]: 'get' extends Method<P> ? P : never
}[Route]

type Op<P extends Route, M extends Method<P>> = NonNullable<paths[P][M]>

type PathParams<O> = O extends { parameters: { path: infer P } }
  ? NonNullable<P> extends Record<string, never>
    ? never
    : P
  : never

type QueryParams<O> = O extends { parameters: { query?: infer Q } }
  ? NonNullable<Q> extends Record<string, never>
    ? never
    : Q
  : never

type JsonBody<O> = O extends { requestBody?: infer B }
  ? NonNullable<B> extends { content: { 'application/json': infer T } }
    ? T
    : never
  : never

type BodyRequired<O> = O extends { requestBody: unknown } ? true : false

type JsonResult<O> = O extends { responses: infer R }
  ? {
      [K in keyof R]: `${K & (number | string)}` extends `2${string}`
        ? R[K] extends { content: { 'application/json': infer T } }
          ? T
          : never
        : never
    }[keyof R]
  : never

type PathOpt<O> = [PathParams<O>] extends [never] ? { path?: never } : { path: PathParams<O> }
type QueryOpt<O> = [QueryParams<O>] extends [never] ? { query?: never } : { query?: QueryParams<O> }
type CacheBustQuery = { v?: number | string; t?: number | string }
type MediaQueryOpt<O> = [QueryParams<O>] extends [never]
  ? { query?: CacheBustQuery }
  : { query?: QueryParams<O> & CacheBustQuery }
type BodyOpt<O> = [JsonBody<O>] extends [never]
  ? { body?: never }
  : BodyRequired<O> extends true
    ? { body: JsonBody<O> }
    : { body?: JsonBody<O> }

type JsonOptions<O> = PathOpt<O> & QueryOpt<O> & BodyOpt<O> & { signal?: AbortSignal }
type UploadOptions<O> = PathOpt<O> & QueryOpt<O> & { body: Blob; signal?: AbortSignal }
type MediaOptions<O> = PathOpt<O> & MediaQueryOpt<O>

type NeedsOptions<O> = [PathParams<O>] extends [never] ? (BodyRequired<O> extends true ? true : false) : true
type NeedsMediaOptions<O> = [PathParams<O>] extends [never] ? false : true

const STATUS_FALLBACK_CODE: Record<number, ErrorCode> = {
  400: 'invalid_argument',
  401: 'unauthorized',
  403: 'forbidden',
  404: 'not_found',
  405: 'method_not_allowed',
  409: 'state_conflict',
  410: 'gone',
  413: 'payload_too_large',
  416: 'range_not_satisfiable',
  429: 'rate_limited',
  500: 'internal_error',
  502: 'upstream_error',
  503: 'service_unavailable',
  504: 'turn_timeout',
}

function fallbackCodeForStatus(status: number): ErrorCode {
  return STATUS_FALLBACK_CODE[status] ?? (status >= 500 ? 'internal_error' : 'invalid_argument')
}

export class ApiError extends Error {
  readonly code: ErrorCode
  readonly details: ErrorDetails

  constructor(
    public status: number,
    message: string,
    code?: ErrorCode,
    details?: ErrorDetails,
  ) {
    super(message)
    this.name = 'ApiError'
    this.code = code ?? fallbackCodeForStatus(status)
    this.details = details ?? {}
  }
}

export class TransportError extends ApiError {
  constructor(status: number, message: string, cause?: unknown) {
    super(status, message, 'internal_error', {})
    this.name = 'TransportError'
    if (cause !== undefined) (this as { cause?: unknown }).cause = cause
  }
}

type PromptChatHandler = (finished: boolean) => string | undefined
const promptChatHandlers = new Map<string, Set<PromptChatHandler>>()

export function registerPromptChatHandler(scope: string, handler: PromptChatHandler): () => void {
  if (!scope) return () => {}
  let set = promptChatHandlers.get(scope)
  if (!set) {
    set = new Set()
    promptChatHandlers.set(scope, set)
  }
  set.add(handler)
  return () => {
    set?.delete(handler)
    if (set && set.size === 0) promptChatHandlers.delete(scope)
  }
}

export function showPromptChat(scope: string, finished = false): string | undefined {
  const handlers = promptChatHandlers.get(scope)
  if (!handlers?.size) return undefined
  let resolvedKey: string | undefined
  for (const handler of [...handlers]) {
    const key = handler(finished)
    if (key && !resolvedKey) resolvedKey = key
  }
  return resolvedKey
}

async function inPromptChat<T>(scope: string | null | undefined, submit: (key?: string) => Promise<T>): Promise<T> {
  const key = scope ? showPromptChat(scope) : undefined
  try {
    return await submit(key)
  } finally {
    if (scope) showPromptChat(scope, true)
  }
}

/** 相对路径，兼容部署在子路径下 */
const BASE = ''
const enc = encodeURIComponent

const unauthorizedHandlers = new Set<() => void>()

export function registerUnauthorizedHandler(handler: () => void): () => void {
  unauthorizedHandlers.add(handler)
  return () => { unauthorizedHandlers.delete(handler) }
}

export function redirectToLoginOn401(relPath = ''): void {
  if (relPath === 'api/login') return
  for (const handler of [...unauthorizedHandlers]) {
    try { handler() } catch { /* isolate handler errors */ }
  }
  if (typeof location === 'undefined') return
  if (location.hash.startsWith('#login?')) return
  const view = new URLSearchParams(location.hash.slice(1))
  location.hash = view.has('monitor') ? 'login?' + view.toString() : 'login'
}

function toApiError(status: number, data: unknown): ApiError {
  const body = data && typeof data === 'object' ? (data as Record<string, unknown>) : null
  const message = typeof body?.error === 'string' && body.error ? body.error : 'HTTP ' + status
  const code = typeof body?.code === 'string' ? (body.code as ErrorCode) : fallbackCodeForStatus(status)
  const details =
    body?.details && typeof body.details === 'object' && !Array.isArray(body.details)
      ? (body.details as ErrorDetails)
      : {}
  return new ApiError(status, message, code, details)
}

export function buildUrl(
  route: string,
  pathParams?: Record<string, unknown>,
  queryParams?: Record<string, unknown>,
): string {
  const substituted = route.replace(/\{([^}]+)\}/g, (_, key: string) => {
    const value = pathParams?.[key]
    if (value === undefined || value === null) {
      throw new TransportError(0, `Missing required path parameter: ${key}`)
    }
    return enc(String(value))
  })
  const relPath = substituted.replace(/^\/+/, '')
  if (!queryParams) return relPath
  const qs = new URLSearchParams()
  for (const [key, value] of Object.entries(queryParams)) {
    if (value === undefined || value === null) continue
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item !== undefined && item !== null) qs.append(key, String(item))
      }
    } else if (typeof value === 'boolean') {
      qs.set(key, value ? 'true' : 'false')
    } else {
      qs.set(key, String(value))
    }
  }
  const encoded = qs.toString()
  return encoded ? `${relPath}?${encoded}` : relPath
}

async function rawRequest(
  method: string,
  relUrl: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<unknown> {
  const init: RequestInit = { method, credentials: 'same-origin', headers: {}, signal }
  if (body instanceof Blob) {
    init.body = body
  } else if (body !== undefined) {
    init.body = JSON.stringify(body)
    ;(init.headers as Record<string, string>)['Content-Type'] = 'application/json'
  }
  let res: Response
  try {
    res = await fetch(BASE + relUrl, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new TransportError(0, err instanceof Error ? err.message : '网络请求失败', err)
  }
  const [relPath] = relUrl.split('?')
  if (res.status === 401) redirectToLoginOn401(relPath)
  const ct = res.headers.get('content-type') || ''
  if (!ct.includes('json')) {
    throw new TransportError(res.status, `服务返回了非 JSON 响应（HTTP ${res.status}）`)
  }
  let data: unknown
  try {
    data = await res.json()
  } catch (err) {
    throw new TransportError(res.status, `响应 JSON 解析失败（HTTP ${res.status}）`, err)
  }
  if (!res.ok) throw toApiError(res.status, data)
  return data
}

export function json<P extends Route, M extends Method<P>>(
  method: M,
  route: P,
  ...args: NeedsOptions<Op<P, M>> extends true ? [options: JsonOptions<Op<P, M>>] : [options?: JsonOptions<Op<P, M>>]
): Promise<JsonResult<Op<P, M>>> {
  const opts = (args[0] ?? {}) as {
    path?: Record<string, unknown>
    query?: Record<string, unknown>
    body?: unknown
    signal?: AbortSignal
  }
  const relUrl = buildUrl(route, opts.path, opts.query)
  const payload = opts.body !== undefined ? opts.body : method === 'post' ? {} : undefined
  return rawRequest(method.toUpperCase(), relUrl, payload, opts.signal) as Promise<JsonResult<Op<P, M>>>
}

export function upload<P extends Route, M extends Method<P>>(
  method: M,
  route: P,
  options: UploadOptions<Op<P, M>>,
): Promise<JsonResult<Op<P, M>>> {
  const opts = options as {
    path?: Record<string, unknown>
    query?: Record<string, unknown>
    body: Blob
    signal?: AbortSignal
  }
  const relUrl = buildUrl(route, opts.path, opts.query)
  return rawRequest(method.toUpperCase(), relUrl, opts.body, opts.signal) as Promise<JsonResult<Op<P, M>>>
}

type GetOp<P extends GetRoute> = NonNullable<paths[P]['get']>

export function mediaUrl<P extends GetRoute>(
  route: P,
  ...args: NeedsMediaOptions<GetOp<P>> extends true
    ? [options: MediaOptions<GetOp<P>>]
    : [options?: MediaOptions<GetOp<P>>]
): string {
  const opts = (args[0] ?? {}) as { path?: Record<string, unknown>; query?: Record<string, unknown> }
  return buildUrl(route, opts.path, opts.query)
}

function isAgentEventFrame(value: unknown): value is AgentEvent {
  return !!value && typeof value === 'object' && !Array.isArray(value)
    && typeof (value as { type?: unknown }).type === 'string'
}

async function ndjsonTurn(
  body: AgentTurnBody,
  signal: AbortSignal,
  receive: (event: AgentEvent) => void,
): Promise<AgentDoneEvent> {
  const relPath = buildUrl('/api/workflows/agent/turn')
  function consume(event: AgentEvent): AgentDoneEvent | undefined {
    if (event.type === 'error') {
      receive(event)
      throw new ApiError(200, event.message, event.code, event.reason ? { reason: event.reason } : {})
    }
    receive(event)
    if (event.type === 'done') return event
    return undefined
  }
  let res: Response
  try {
    res = await fetch(BASE + relPath, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new TransportError(0, err instanceof Error ? err.message : '网络请求失败', err)
  }
  if (res.status === 401) redirectToLoginOn401(relPath)
  if (!res.ok) {
    const payload = await res.json().catch(() => null)
    throw toApiError(res.status, payload)
  }
  if (!res.body || !res.headers.get('Content-Type')?.includes('application/x-ndjson')) {
    throw new TransportError(res.status, 'Expected NDJSON')
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    while (true) {
      const chunk = await reader.read()
      if (!chunk.done) buffer += chunk.value
      const lines = buffer.split('\n')
      buffer = chunk.done ? '' : (lines.pop() ?? '')
      for (const line of lines) {
        if (!line.trim()) continue
        let parsed: unknown
        try {
          parsed = JSON.parse(line)
        } catch (err) {
          throw new TransportError(res.status, 'Invalid NDJSON event', err)
        }
        if (!isAgentEventFrame(parsed)) {
          throw new TransportError(res.status, 'Invalid NDJSON event payload')
        }
        const done = consume(parsed)
        if (done) return done
      }
      if (chunk.done) break
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
  throw new TransportError(0, 'The stream ended before a result')
}

export type ComposerSyncResponse = Omit<S['ComposerSyncResult'], 'patch'> & {
  patch?: ComposerPatch & { revision: string }
}

/** 媒体地址 */
export const media = {
  chatImage: (key: string, id: string) =>
    mediaUrl('/api/workflows/agent/conversations/{key}/images/{image_id}', {
      path: { key, image_id: id },
    }),
  round: (id: string, v?: number) =>
    mediaUrl('/api/rounds/{rid}', { path: { rid: id }, query: v ? { v } : undefined }),
  thumb: (r: Round) =>
    r.has_thumb
      ? mediaUrl('/api/rounds/{rid}/thumb', { path: { rid: r.id }, query: { v: r.mtime } })
      : mediaUrl('/api/rounds/{rid}', { path: { rid: r.id } }),
  download: (id: string) =>
    mediaUrl('/api/rounds/{rid}', { path: { rid: id }, query: { download: true } }),
  trashThumb: (r: Round) =>
    r.has_thumb
      ? mediaUrl('/api/trash/{rid}/thumb', { path: { rid: r.id } })
      : mediaUrl('/api/trash/{rid}', { path: { rid: r.id } }),
  ref: (id: string, t: number) =>
    mediaUrl('/api/reference', { query: { id, t } }),
  videoRef: (id: string) =>
    mediaUrl('/api/video-reference', { query: { id } }),
  slot: (slot: 'first' | 'last', t: number) =>
    mediaUrl('/api/reference', { query: { slot, t } }),
  asset: (runId: string, f: string) =>
    mediaUrl('/api/workflows/runs/{run_id}/assets/{filename}', {
      path: { run_id: runId, filename: f },
    }),
  assetThumb: (runId: string, f: string) =>
    mediaUrl('/api/workflows/runs/{run_id}/assets/{filename}', {
      path: { run_id: runId, filename: f },
      query: { thumb: true },
    }),
}

export const api = {
  login: (password: string) => json('post', '/api/login', { body: { password } }),
  logout: () => json('post', '/api/logout'),
  config: () => json('get', '/api/config'),
  status: (since: number) => json('get', '/api/status', { query: { log_since: since } }),
  storage: () => json('get', '/api/storage'),

  generate: (p: GeneratePayload) => json('post', '/api/generate', { body: p }),
  rewrite: (b: RewriteBody) =>
    inPromptChat(b.composer_scope, key =>
      json('post', '/api/prompt', { body: { ...b, conversation_key: key ?? b.conversation_key } }),
    ),
  stop: (clear_queue = false) => json('post', '/api/stop', { body: { clear_queue } }),
  release: () => json('post', '/api/release'),
  releaseEndpoint: (endpoint: string) =>
    json('post', '/api/release', { body: { endpoint: endpoint ?? '' } }),
  cancelJob: (id: string) => json('post', '/api/queue/{job_id}/cancel', { path: { job_id: id } }),
  unqueue: (id: string) => json('delete', '/api/queue/{job_id}', { path: { job_id: id } }),
  retry: (id: string) => json('post', '/api/queue/{job_id}/retry', { path: { job_id: id } }),
  deleteFailedJob: (id: string) =>
    json('delete', '/api/queue/history/{job_id}', { path: { job_id: id } }),
  setIdle: (idle_minutes: number) => json('post', '/api/settings', { body: { idle_minutes } }),

  rounds: (signal?: AbortSignal) => json('get', '/api/rounds', { query: { limit: 0 }, signal }),
  importMedia: (file: File, kind: Round['kind']) =>
    upload('post', '/api/rounds/import', { query: { kind, name: file.name }, body: file }),
  crop: (id: string, box: CropBox) =>
    json('post', '/api/rounds/{rid}/crop', { path: { rid: id }, body: box }),
  frame: (id: string, position: 'first' | 'time' | 'last', time_s = 0) =>
    json('post', '/api/rounds/{rid}/frame', { path: { rid: id }, body: { position, time_s } }),
  clip: (id: string, start_s: number, end_s: number, mute: boolean) =>
    json('post', '/api/rounds/{rid}/clip', { path: { rid: id }, body: { start_s, end_s, mute } }),
  roundMeta: (id: string) => json('get', '/api/rounds/{rid}/meta', { path: { rid: id } }),
  star: (ids: string[], starred: boolean) =>
    json('post', '/api/rounds/star', { body: { ids, starred } }),
  deleteRounds: (ids: string[], permanent = false) =>
    json('post', '/api/rounds/delete', { body: { ids, permanent } }),
  cleanup: (b: CleanupBody) => json('post', '/api/rounds/cleanup', { body: b }),
  trash: () => json('get', '/api/trash'),
  restore: (ids: string[]) => json('post', '/api/trash/restore', { body: { ids } }),
  purge: (b: PurgeTrashBody) => json('post', '/api/trash/purge', { body: b }),

  uploadRef: (file: Blob, slot: 'first' | 'last', append: boolean) =>
    upload('post', '/api/reference', {
      query: { slot, ...(append && slot === 'first' ? { append: true } : {}) },
      body: file,
    }),
  removeRef: (id: string) => json('delete', '/api/reference', { query: { id } }),
  clearSlot: (slot: 'first' | 'last') => json('delete', '/api/reference', { query: { slot } }),
  uploadVideoRef: (file: Blob) => upload('post', '/api/video-reference', { body: file }),
  clearVideoRef: (id: string) => json('delete', '/api/video-reference', { query: { id } }),
  useRound: (
    id: string,
    slot: 'first' | 'last' | 'video',
    appendOrOpts: UseRoundOptions = false,
  ) => {
    const opts = typeof appendOrOpts === 'boolean' ? { append: appendOrOpts } : appendOrOpts
    return json('post', '/api/rounds/{rid}/use', {
      path: { rid: id },
      body: { slot, ...(opts.append ? { append: true } : {}), ...(opts.prepend ? { prepend: true } : {}) },
    })
  },

  recentModels: {
    add: (model: string) => json('post', '/api/models/recent', { body: { model } }),
    remove: (model: string) => json('delete', '/api/models/recent', { body: { model } }),
  },
  comfy: {
    savePreset: (p: ComfyPresetBody) => json('post', '/api/comfy/presets', { body: p }),
    deletePreset: (id: string) =>
      json('delete', '/api/comfy/presets/{preset_id}', { path: { preset_id: id } }),
  },
  presets: {
    save: (p: StudioPresetBody) => json('post', '/api/presets', { body: p }),
    delete: (id: string) => json('delete', '/api/presets/{preset_id}', { path: { preset_id: id } }),
  },
  listLoras: (repo_id: string, revision?: string) =>
    json('post', '/api/hf/list-loras', { body: { repo_id, revision } }),
  checkLoras: (target: LoraTarget, loras: Lora[]) =>
    json('post', '/api/loras/check', { body: { ...target, loras } }),
  saveLora: (row: Lora) => json('post', '/api/loras/recent', { body: row }),

  colab: {
    status: () => json('get', '/api/colab/status'),
    resources: (endpoint: string | null, signal: AbortSignal) =>
      json('get', '/api/colab/resources', {
        query: endpoint ? { endpoint } : undefined,
        signal,
      }),
    authStart: () => json('post', '/api/colab/auth/start'),
    authComplete: (code: string) => json('post', '/api/colab/auth/complete', { body: { code } }),
    logout: () => json('post', '/api/colab/auth/logout'),
    hfToken: (token: string) => json('post', '/api/colab/hf-token', { body: { token } }),
    grab: (b: GrabOptions) => json('post', '/api/colab/grab', { body: b }),
    cancelGrab: () => json('post', '/api/colab/grab/cancel'),
  },
  proxy: {
    set: (active: string) => json('post', '/api/proxy', { body: { active } }),
    save: (b: ProxyProfileBody) => json('post', '/api/proxy/profiles', { body: b }),
    remove: (id: string) =>
      json('delete', '/api/proxy/profiles/{profile_id}', { path: { profile_id: id } }),
    test: (profile: string) => json('post', '/api/proxy/test', { body: { profile } }),
  },

  wf: {
    agentTurn: ndjsonTurn,
    syncComposer: (key: string, body: ComposerSync) =>
      json('post', '/api/workflows/agent/conversations/{key}/composer', {
        path: { key },
        body,
      }) as Promise<ComposerSyncResponse>,
    conversation: (key: string) =>
      json('get', '/api/workflows/agent/conversations/{key}/timeline', {
        path: { key },
      }) as Promise<ConversationTimeline>,
    deleteConversation: (key: string) =>
      json('delete', '/api/workflows/agent/conversations/{key}', { path: { key } }),
    stopTurn: (key: string, turn_id: string, signal?: AbortSignal) =>
      json('post', '/api/workflows/agent/conversations/{key}/stop', {
        path: { key },
        body: { turn_id },
        signal,
      }),
    answerQuestion: (key: string, body: AnswerAgentQuestion) =>
      json('post', '/api/workflows/agent/conversations/{key}/answer', { path: { key }, body }),
    sessions: (q?: { scope?: string; limit?: number }) =>
      json('get', '/api/workflows/agent/sessions', { query: q }),
    createSession: (b: CreateSessionBody) =>
      json('post', '/api/workflows/agent/sessions', { body: b }),
    activateSession: (key: string) =>
      json('post', '/api/workflows/agent/sessions/{key}/activate', { path: { key } }),
    agentSettings: () => json('get', '/api/workflows/agent/settings'),
    updateAgentSettings: (b: AgentSettingsPatch) =>
      json('patch', '/api/workflows/agent/settings', { body: b }),
    dsh: (signal?: AbortSignal) => json('get', '/api/workflows/agent/dsh', { signal }),
    selectDshModel: (provider: string, model: string) =>
      json('post', '/api/workflows/agent/dsh/model', { body: { provider, model } }),
    rotateDshToken: () => json('post', '/api/workflows/agent/dsh/token/rotate'),
    shots: (id: string, step?: string) =>
      json('get', '/api/workflows/runs/{run_id}/shots', {
        path: { run_id: id },
        query: step ? { step_id: step } : undefined,
      }),
    rewriteShots: (id: string, step: string, body: RewriteInput) =>
      inPromptChat(id, key =>
        json('post', '/api/workflows/runs/{run_id}/steps/{step_id}/shots/rewrite', {
          path: { run_id: id, step_id: step },
          body: { ...body, conversation_key: key },
        }),
      ),
    applyProposal: (id: string, body: ProposalAction) =>
      json('post', '/api/workflows/agent/proposals/{proposal_id}/apply', {
        path: { proposal_id: id },
        body,
      }),
    rejectProposal: (id: string) =>
      json('post', '/api/workflows/agent/proposals/{proposal_id}/reject', {
        path: { proposal_id: id },
      }),
    undoShots: (id: string) =>
      json('post', '/api/workflows/agent/undo/{undo_id}', { path: { undo_id: id } }),
    applyComposer: (id: string, body: ComposerPrompt) =>
      json('post', '/api/workflows/agent/proposals/{proposal_id}/composer-apply', {
        path: { proposal_id: id },
        body,
      }),
    undoComposer: (id: string, body: ComposerPrompt) =>
      json('post', '/api/workflows/agent/undo/{undo_id}/composer', {
        path: { undo_id: id },
        body,
      }),
    operations: (scope: string) =>
      json('get', '/api/workflows/agent/operations', { query: { scope_key: scope } }),
    operation: (id: string) =>
      json('get', '/api/workflows/agent/operations/{operation_id}', {
        path: { operation_id: id },
      }),
    approveOperation: (id: string, compute?: GenerationCompute) =>
      json('post', '/api/workflows/agent/operations/{operation_id}/approve', {
        path: { operation_id: id },
        body: compute,
      }),
    cancelOperation: (id: string) =>
      json('post', '/api/workflows/agent/operations/{operation_id}/cancel', {
        path: { operation_id: id },
      }),
    retryOperation: (id: string, item_keys?: string[], compute?: GenerationCompute) =>
      json('post', '/api/workflows/agent/operations/{operation_id}/retry-failed', {
        path: { operation_id: id },
        body: { item_keys, ...compute },
      }),
    createMask: (body: EditMask) => json('post', '/api/workflows/agent/masks', { body }),
    mask: (id: string) => json('get', '/api/workflows/agent/masks/{mask_id}', { path: { mask_id: id } }),
    list: () => json('get', '/api/workflows') as Promise<WorkflowsResponse>,
    saveTemplate: (wf: WorkflowTemplateBody) =>
      json('post', '/api/workflows', { body: wf }) as Promise<{ ok: boolean; workflow: WfDef; custom: WfDef[] }>,
    deleteTemplate: (id: string) =>
      json('delete', '/api/workflows/{workflow_id}', {
        path: { workflow_id: id },
      }) as Promise<{ ok: boolean; custom: WfDef[] }>,
    createRun: (b: CreateRunBody) =>
      json('post', '/api/workflows/runs', { body: b }) as Promise<{ ok: boolean; run: WfRun }>,
    run: (id: string, signal?: AbortSignal) =>
      json('get', '/api/workflows/runs/{run_id}', {
        path: { run_id: id },
        signal,
      }) as Promise<{ run: WfRun }>,
    update: (id: string, b: UpdateRunBody) =>
      json('patch', '/api/workflows/runs/{run_id}', {
        path: { run_id: id },
        body: b,
      }) as Promise<{ ok: boolean; run: WfRun }>,
    deleteRun: (id: string) =>
      json('delete', '/api/workflows/runs/{run_id}', { path: { run_id: id } }),
    start: (id: string, from_step_id?: string, draft_only = false, if_revision?: string) =>
      json('post', '/api/workflows/runs/{run_id}/start', {
        path: { run_id: id },
        body: { from_step_id, draft_only, if_revision },
      }) as Promise<{ ok: boolean; run: WfRun }>,
    resume: (id: string, if_revision?: string) =>
      json('post', '/api/workflows/runs/{run_id}/resume', {
        path: { run_id: id },
        body: if_revision ? { if_revision } : {},
      }) as Promise<{ ok: boolean; run: WfRun }>,
    cancel: (id: string) =>
      json('post', '/api/workflows/runs/{run_id}/cancel', {
        path: { run_id: id },
      }) as Promise<{ ok: boolean; run: WfRun }>,
    retry: (id: string, step: string, single_step = true, if_revision?: string, clear_checkpoint = false) =>
      json('post', '/api/workflows/runs/{run_id}/steps/{step_id}/retry', {
        path: { run_id: id, step_id: step },
        body: { single_step, if_revision, ...(clear_checkpoint ? { clear_checkpoint: true } : {}) },
      }) as Promise<{ ok: boolean; run: WfRun }>,
    saveShotEdits: (id: string, step: string, shot_edits: ShotEdit[]) =>
      json('post', '/api/workflows/runs/{run_id}/steps/{step_id}/output', {
        path: { run_id: id, step_id: step },
        body: { shot_edits },
      }) as Promise<ShotWriteResult>,
    uploadAsset: (id: string, file: Blob, step_id: string) =>
      upload('post', '/api/workflows/runs/{run_id}/assets', {
        path: { run_id: id },
        query: { step_id, label: 'upload' },
        body: file,
      }),
    deleteAsset: (id: string, f: string) =>
      json('delete', '/api/workflows/runs/{run_id}/assets/{filename}', {
        path: { run_id: id, filename: f },
      }),
  },
}

export type { Operation }
