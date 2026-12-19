/**
 * Singleton heavyweight SSE (`GET /api/events`) manager and React hooks.
 * Replaces independent client polling loops with a single ordered event channel
 * supporting `since` replay, exponential backoff reconnection, visibility liveness
 * checks, and full-calibration `reset` notifications.
 */
import { useEffect, useRef } from 'react'
import { buildUrl } from './client'
import type {
  AgentDoneEvent,
  AgentErrorEvent,
  AgentEvent,
  AgentQuestion,
  AgentQuestionAnswer,
  AgentSession,
  ComposerPatch,
  DshStatus,
  Operation,
  Proposal,
  Round,
  RoundsStats,
  SavedAgentExchange,
  Status,
  StudioSseEvent,
  WfRun,
} from './types'

export const SSE_DOMAIN_TOPICS = [
  'run',
  'operation',
  'proposal',
  'question',
  'exchange',
  'composer',
  'host',
  'studio',
  'round',
] as const

export type SseDomainTopic = (typeof SSE_DOMAIN_TOPICS)[number]
export type SseResetReason = NonNullable<StudioSseEvent['reason']> | 'degraded_fallback'

export type RunSsePayload =
  | (WfRun & { deleted?: false })
  | { id?: string; run_id?: string; deleted: true }

export type RoundSsePayload = {
  action: 'upsert' | 'delete' | 'restore' | 'purge'
  round_id?: string
  round_ids?: string[]
  round?: Round
  rounds?: Round[]
  permanent?: boolean
  rev: number
  stats?: RoundsStats
}

export type QuestionSsePayload = {
  session_key: string
  turn_id: string
  request_id: string
  questions: AgentQuestion[]
  outcome: 'answered' | 'cancelled' | null
  answers: AgentQuestionAnswer[] | null
}

export type ExchangeSsePayload =
  | {
      session_key: string
      phase: 'session_updated'
      session: AgentSession
    }
  | {
      session_key: string
      phase: 'session_deleted'
      next_active: AgentSession | null
    }
  | {
      session_key: string
      turn_id: string
      phase: 'started'
      exchange: SavedAgentExchange
    }
  | {
      session_key: string
      turn_id: string
      phase: 'delta'
      event?: AgentEvent
      exchange?: SavedAgentExchange
    }
  | {
      session_key: string
      phase: 'synced'
      added_count: number
      upgraded_ids: string[]
      in_progress?: boolean
    }
  | {
      session_key: string
      turn_id: string
      phase: 'done' | 'error' | 'stopped'
      exchange: SavedAgentExchange
      result?: AgentDoneEvent | AgentErrorEvent
    }

export type ComposerStageKey = 'composer:image' | 'composer:video'

export function composerStageKey(workspace: 'image' | 'video'): ComposerStageKey {
  return workspace === 'video' ? 'composer:video' : 'composer:image'
}

export type ComposerSsePayload = {
  session_key: ComposerStageKey | (string & {})
  workspace?: 'image' | 'video' | null
  revision: string
  patch: ComposerPatch & { revision: string }
}

export type StudioSsePayload = Omit<Status, 'logs'> & { logs?: string[] }

export interface SseTopicPayloadMap {
  run: RunSsePayload
  operation: Operation
  proposal: Proposal
  question: QuestionSsePayload
  exchange: ExchangeSsePayload
  composer: ComposerSsePayload
  host: DshStatus
  studio: StudioSsePayload
  round: RoundSsePayload
}

export interface TypedSseFrame<T extends SseDomainTopic> {
  seq: number
  topic: T
  key: string | null
  ts: number
  data: SseTopicPayloadMap[T]
}

export interface SseResetFrame {
  seq: number
  reason: SseResetReason
  oldest_seq?: number | null
  latest_seq?: number | null
}

export type SseTopicListener<T extends SseDomainTopic> = (frame: TypedSseFrame<T>) => void
export type SseResetListener = (frame: SseResetFrame) => void
export type SseConnectionListener = (connected: boolean) => void

export interface EventSourceLike {
  readonly readyState: number
  addEventListener: (type: string, listener: (event: MessageEvent<string> | Event) => void) => void
  removeEventListener: (type: string, listener: (event: MessageEvent<string> | Event) => void) => void
  close: () => void
  onerror: ((event: Event) => void) | null
  onopen: ((event: Event) => void) | null
}

export interface StudioEventStreamOptions {
  createEventSource?: (url: string) => EventSourceLike
  probeAuth?: () => Promise<boolean>
  onUnauthorized?: () => void
  backoffMs?: readonly number[]
  degradedCalibrationMs?: number
  setTimeoutFn?: typeof setTimeout
  clearTimeoutFn?: typeof clearTimeout
  addGlobalListener?: (target: 'window' | 'document', type: string, listener: () => void) => void
  removeGlobalListener?: (target: 'window' | 'document', type: string, listener: () => void) => void
  isHidden?: () => boolean
}

const DEFAULT_BACKOFF_MS = [1000, 2000, 4000, 8000, 15000] as const
const DEFAULT_DEGRADED_MS = 15000
const ES_OPEN = 1

async function defaultProbeAuth(): Promise<boolean> {
  if (typeof fetch !== 'function') return true
  try {
    const res = await fetch(buildUrl('/api/config'), {
      method: 'GET',
      credentials: 'same-origin',
      cache: 'no-store',
    })
    return res.status !== 401
  } catch {
    return true
  }
}

function parseSseFrame(raw: string): StudioSseEvent | null {
  try {
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null
    const rec = parsed as Record<string, unknown>
    if (typeof rec.seq !== 'number' || typeof rec.topic !== 'string') return null
    return rec as unknown as StudioSseEvent
  } catch {
    return null
  }
}

export class StudioEventStream {
  private readonly createEs: ((url: string) => EventSourceLike) | null
  private readonly probeAuthFn: () => Promise<boolean>
  private onUnauthorizedFn: (() => void) | null
  private readonly backoffMs: readonly number[]
  private readonly degradedCalibrationMs: number
  private readonly setTimer: typeof setTimeout
  private readonly clearTimer: typeof clearTimeout
  private readonly addGlobal: (target: 'window' | 'document', type: string, listener: () => void) => void
  private readonly removeGlobal: (target: 'window' | 'document', type: string, listener: () => void) => void
  private readonly isHidden: () => boolean

  private readonly topicListeners = new Map<SseDomainTopic, Set<SseTopicListener<SseDomainTopic>>>()
  private readonly resetListeners = new Set<SseResetListener>()
  private readonly connectionListeners = new Set<SseConnectionListener>()

  private es: EventSourceLike | null = null
  private active = false
  private connected = false
  private lastSeq: number | null = null
  private reconnectAttempt = 0
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null
  private degradedTimer: ReturnType<typeof setTimeout> | null = null
  private degradedFired = false
  private listenersAttached = false
  private authProbing = false
  private authProbeGen = 0

  constructor(options: StudioEventStreamOptions = {}) {
    this.createEs = options.createEventSource
      ?? (typeof EventSource !== 'undefined' ? url => new EventSource(url, { withCredentials: true }) : null)
    this.probeAuthFn = options.probeAuth ?? defaultProbeAuth
    this.onUnauthorizedFn = options.onUnauthorized ?? null
    this.backoffMs = options.backoffMs ?? DEFAULT_BACKOFF_MS
    this.degradedCalibrationMs = options.degradedCalibrationMs ?? DEFAULT_DEGRADED_MS
    this.setTimer = options.setTimeoutFn ?? ((fn, ms) => setTimeout(fn, ms))
    this.clearTimer = options.clearTimeoutFn ?? (id => clearTimeout(id))
    this.addGlobal = options.addGlobalListener ?? ((target, type, fn) => {
      if (target === 'window' && typeof window !== 'undefined') window.addEventListener(type, fn)
      if (target === 'document' && typeof document !== 'undefined') document.addEventListener(type, fn)
    })
    this.removeGlobal = options.removeGlobalListener ?? ((target, type, fn) => {
      if (target === 'window' && typeof window !== 'undefined') window.removeEventListener(type, fn)
      if (target === 'document' && typeof document !== 'undefined') document.removeEventListener(type, fn)
    })
    this.isHidden = options.isHidden ?? (() => typeof document !== 'undefined' && document.hidden)
  }

  setUnauthorizedHandler(handler: (() => void) | null): void {
    this.onUnauthorizedFn = handler
  }

  getLastSeq(): number | null {
    return this.lastSeq
  }

  seedSeq(seq: number | null | undefined): void {
    if (this.lastSeq === null && !this.active && typeof seq === 'number' && Number.isInteger(seq) && seq >= 0) {
      this.lastSeq = seq
    }
  }

  isConnected(): boolean {
    return this.connected
  }

  private hasSubscribers(): boolean {
    if (this.resetListeners.size > 0 || this.connectionListeners.size > 0) return true
    for (const set of this.topicListeners.values()) {
      if (set.size > 0) return true
    }
    return false
  }

  private setConnected(next: boolean): void {
    if (this.connected === next) return
    this.connected = next
    for (const listener of [...this.connectionListeners]) {
      try { listener(next) } catch { /* isolate subscriber errors */ }
    }
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      this.clearTimer(this.reconnectTimer)
      this.reconnectTimer = null
    }
    if (this.degradedTimer !== null) {
      this.clearTimer(this.degradedTimer)
      this.degradedTimer = null
    }
  }

  private closeSocket(): void {
    if (this.es) {
      this.es.onerror = null
      this.es.onopen = null
      this.es.close()
      this.es = null
    }
  }

  private readonly onResume = (): void => {
    if (!this.active || this.isHidden()) return
    if (!this.es || this.es.readyState !== ES_OPEN) {
      this.reconnectAttempt = 0
      this.connectNow()
    }
  }

  private attachGlobalListeners(): void {
    if (this.listenersAttached) return
    this.listenersAttached = true
    this.addGlobal('document', 'visibilitychange', this.onResume)
    this.addGlobal('window', 'online', this.onResume)
    this.addGlobal('window', 'pageshow', this.onResume)
  }

  private detachGlobalListeners(): void {
    if (!this.listenersAttached) return
    this.listenersAttached = false
    this.removeGlobal('document', 'visibilitychange', this.onResume)
    this.removeGlobal('window', 'online', this.onResume)
    this.removeGlobal('window', 'pageshow', this.onResume)
  }

  private emitReset(frame: SseResetFrame): void {
    for (const listener of [...this.resetListeners]) {
      try { listener(frame) } catch { /* isolate subscriber errors */ }
    }
  }

  private handleMessage(rawEvent: MessageEvent<string> | Event): void {
    const dataStr = (rawEvent as MessageEvent<string>).data
    if (typeof dataStr !== 'string') return
    const frame = parseSseFrame(dataStr)
    if (!frame) return

    this.reconnectAttempt = 0
    if (this.degradedTimer !== null) {
      this.clearTimer(this.degradedTimer)
      this.degradedTimer = null
    }
    this.setConnected(true)

    if (frame.topic === 'ready') {
      if (this.lastSeq === null || frame.seq > this.lastSeq) {
        this.lastSeq = frame.seq
      }
      if (this.degradedFired) {
        this.degradedFired = false
        this.emitReset({ seq: frame.seq, reason: 'degraded_fallback', latest_seq: frame.seq })
      }
      return
    }

    if (frame.topic === 'reset') {
      this.lastSeq = frame.seq
      this.degradedFired = false
      this.emitReset({
        seq: frame.seq,
        reason: frame.reason ?? 'history_gap',
        oldest_seq: frame.oldest_seq,
        latest_seq: frame.latest_seq,
      })
      return
    }

    if (this.lastSeq !== null && frame.seq <= this.lastSeq) return
    this.lastSeq = frame.seq
    this.degradedFired = false

    const topic = frame.topic as SseDomainTopic
    const listeners = this.topicListeners.get(topic)
    if (!listeners?.size || frame.data == null) return
    const typed: TypedSseFrame<SseDomainTopic> = {
      seq: frame.seq,
      topic,
      key: frame.key ?? null,
      ts: frame.ts,
      data: frame.data as unknown as SseTopicPayloadMap[SseDomainTopic],
    }
    for (const listener of [...listeners]) {
      try { listener(typed) } catch { /* isolate subscriber errors */ }
    }
  }

  private scheduleReconnect(): void {
    if (!this.active) return
    const idx = Math.min(this.reconnectAttempt, this.backoffMs.length - 1)
    const delay = this.backoffMs[idx]
    this.reconnectAttempt += 1

    if (this.degradedTimer === null && !this.degradedFired) {
      this.degradedTimer = this.setTimer(() => {
        this.degradedTimer = null
        if (!this.active || this.connected) return
        this.degradedFired = true
        this.emitReset({ seq: this.lastSeq ?? 0, reason: 'degraded_fallback', latest_seq: this.lastSeq })
      }, this.degradedCalibrationMs)
    }

    if (this.reconnectTimer !== null) this.clearTimer(this.reconnectTimer)
    this.reconnectTimer = this.setTimer(() => {
      this.reconnectTimer = null
      this.connectNow()
    }, delay)
  }

  connectNow(): void {
    if (!this.active || !this.createEs) return
    if (this.reconnectTimer !== null) {
      this.clearTimer(this.reconnectTimer)
      this.reconnectTimer = null
    }
    this.closeSocket()

    const url = buildUrl('/api/events', undefined, this.lastSeq !== null ? { since: this.lastSeq } : undefined)
    const socket = this.createEs(url)
    this.es = socket

    const onFrame = (ev: MessageEvent<string> | Event) => {
      if (this.es !== socket) return
      this.handleMessage(ev)
    }

    socket.addEventListener('ready', onFrame)
    socket.addEventListener('reset', onFrame)
    for (const topic of SSE_DOMAIN_TOPICS) {
      socket.addEventListener(topic, onFrame)
    }
    socket.onopen = () => {
      if (this.es !== socket) return
      this.reconnectAttempt = 0
      this.setConnected(true)
    }
    socket.onerror = () => {
      if (this.es !== socket) return
      this.setConnected(false)
      this.closeSocket()
      this.handleSocketError()
    }
  }

  private handleSocketError(): void {
    if (!this.active || this.authProbing) return
    this.authProbing = true
    const gen = ++this.authProbeGen
    void this.probeAuthFn().then(authed => {
      if (gen !== this.authProbeGen) return
      this.authProbing = false
      if (!this.active) return
      if (!authed) {
        this.stop({ resetSeq: true })
        try { this.onUnauthorizedFn?.() } catch { /* isolate unauthorized handler errors */ }
        return
      }
      this.scheduleReconnect()
    }, () => {
      if (gen !== this.authProbeGen) return
      this.authProbing = false
      if (this.active) this.scheduleReconnect()
    })
  }

  start(): void {
    if (this.active) return
    this.active = true
    this.attachGlobalListeners()
    this.connectNow()
  }

  stop(options?: { resetSeq?: boolean }): void {
    this.active = false
    this.authProbing = false
    this.authProbeGen += 1
    this.clearTimers()
    this.closeSocket()
    this.detachGlobalListeners()
    this.setConnected(false)
    this.reconnectAttempt = 0
    this.degradedFired = false
    if (options?.resetSeq) {
      this.lastSeq = null
    }
  }

  private syncLifecycle(): void {
    if (this.hasSubscribers()) {
      if (!this.active) this.start()
    } else if (this.active) {
      this.stop()
    }
  }

  subscribe<T extends SseDomainTopic>(topic: T, listener: SseTopicListener<T>): () => void {
    let set = this.topicListeners.get(topic)
    if (!set) {
      set = new Set()
      this.topicListeners.set(topic, set)
    }
    set.add(listener as SseTopicListener<SseDomainTopic>)
    this.syncLifecycle()
    return () => {
      set?.delete(listener as SseTopicListener<SseDomainTopic>)
      if (set && set.size === 0) this.topicListeners.delete(topic)
      this.syncLifecycle()
    }
  }

  subscribeReset(listener: SseResetListener): () => void {
    this.resetListeners.add(listener)
    this.syncLifecycle()
    return () => {
      this.resetListeners.delete(listener)
      this.syncLifecycle()
    }
  }

  subscribeConnection(listener: SseConnectionListener): () => void {
    this.connectionListeners.add(listener)
    this.syncLifecycle()
    return () => {
      this.connectionListeners.delete(listener)
      this.syncLifecycle()
    }
  }
}

export function createStudioEventStream(options?: StudioEventStreamOptions): StudioEventStream {
  return new StudioEventStream(options)
}

export const studioEvents = createStudioEventStream()

export function useStudioEvent<T extends SseDomainTopic>(
  topic: T,
  handler: SseTopicListener<T>,
  enabled = true,
): void {
  const handlerRef = useRef(handler)
  handlerRef.current = handler
  useEffect(() => {
    if (!enabled) return
    return studioEvents.subscribe(topic, frame => handlerRef.current(frame))
  }, [topic, enabled])
}

export function useStudioReset(handler: SseResetListener, enabled = true): void {
  const handlerRef = useRef(handler)
  handlerRef.current = handler
  useEffect(() => {
    if (!enabled) return
    return studioEvents.subscribeReset(frame => handlerRef.current(frame))
  }, [enabled])
}
