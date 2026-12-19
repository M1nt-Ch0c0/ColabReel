import { useLayoutEffect, useRef } from 'react'
import type { RunStatus } from '../../api/types'
import type { AgentBinding } from './agent/agentTypes'

export type WorkflowStageKind = 'workflow_run' | 'workflow_draft' | 'workflow_start'

export const STAGE_BRIDGE_WAIT_MS = 350

export interface StageSelection {
  selected: string
  selectedShot?: { id: string; n: number }
  clearSelection: () => void
}

export interface StageUiSnapshot {
  kind: WorkflowStageKind
  stageKey: string
  scopeKey: string
  workflowName: string
  selected: string
  selectedShotId: string
  selectedShotN: number
  locked: boolean
  status: RunStatus | undefined
  editorRevision: string | undefined
  localEditSequence: number | undefined
  hasCarriedChat: boolean
  carriedChatFromKey: string
  carriedChatLen: number
  pendingActionId: string
  stepKey: string
}

export interface StageAdapter {
  kind: WorkflowStageKind
  stageKey: string
  getBinding: () => AgentBinding
  getSelection: () => StageSelection
  getSnapshot: () => StageUiSnapshot
}

export interface RegisterStageParams {
  kind: WorkflowStageKind
  stageKey: string
  binding: AgentBinding
  selected: string
  selectedShot?: { id: string; n: number }
  clearSelection: () => void
}

export function buildStageSnapshot(params: Pick<RegisterStageParams, 'kind' | 'stageKey' | 'binding' | 'selected' | 'selectedShot'>): StageUiSnapshot {
  const { kind, stageKey, binding, selected, selectedShot } = params
  const scopeKey = binding.runId || binding.composerScope || (binding.draftId ? `wr_${binding.draftId}` : '')
  const step = selected ? binding.editor.workflow.steps.find(item => item.id === selected) : undefined
  const stepKey = step
    ? `${step.id}:${step.name}:${step.type}:${String(step.config?.scene_count ?? '')}`
    : ''
  return {
    kind,
    stageKey,
    scopeKey,
    workflowName: binding.editor.workflow.name,
    selected,
    selectedShotId: selectedShot?.id ?? '',
    selectedShotN: selectedShot?.n ?? -1,
    locked: !!binding.locked,
    status: binding.status,
    editorRevision: binding.editorRevision,
    localEditSequence: binding.localEditSequence,
    hasCarriedChat: !!binding.carriedChat,
    carriedChatFromKey: binding.carriedChat?.fromKey ?? '',
    carriedChatLen: binding.carriedChat?.exchanges.length ?? 0,
    pendingActionId: binding.pendingAction?.exchangeId ?? binding.carriedChat?.pendingAction?.exchangeId ?? '',
    stepKey,
  }
}

export function stageSnapshotKey(snapshot: StageUiSnapshot): string {
  return [
    snapshot.kind,
    snapshot.stageKey,
    snapshot.scopeKey,
    snapshot.workflowName,
    snapshot.selected,
    snapshot.selectedShotId,
    snapshot.selectedShotN,
    snapshot.locked ? '1' : '0',
    snapshot.status ?? '',
    snapshot.editorRevision ?? '',
    snapshot.localEditSequence ?? '',
    snapshot.hasCarriedChat ? '1' : '0',
    snapshot.carriedChatFromKey,
    snapshot.carriedChatLen,
    snapshot.pendingActionId,
    snapshot.stepKey,
  ].join('\u001f')
}

interface StageWaiter {
  predicate: (adapter: StageAdapter) => boolean
  resolve: (adapter: StageAdapter | null) => void
  timer: ReturnType<typeof setTimeout>
}

interface StageBridgeOptions {
  setTimeoutFn?: typeof setTimeout
  clearTimeoutFn?: typeof clearTimeout
  scheduleMicrotask?: (fn: () => void) => void
}

/**
 * Non-reactive stage registry bridging mounted workflow stages (RunCanvas, DraftCanvas, WorkflowStart)
 * to the root singleton <WorkflowAgent />. Tolerates the ~120ms AnimatePresence unmount/remount gap
 * via bounded waitFor() resolution and microtask-coalesced unregister notifications.
 */
export class StageBridge {
  private current: { token: symbol; adapter: StageAdapter } | null = null
  private listeners = new Set<() => void>()
  private waiters = new Set<StageWaiter>()
  private version = 0
  private lastNotifiedKey = ''
  private pendingUnregisterNotify = false
  private readonly setTimer: typeof setTimeout
  private readonly clearTimer: typeof clearTimeout
  private readonly scheduleMicrotaskFn: (fn: () => void) => void

  constructor(options: StageBridgeOptions = {}) {
    this.setTimer = options.setTimeoutFn ?? ((fn, ms) => setTimeout(fn, ms))
    this.clearTimer = options.clearTimeoutFn ?? (id => clearTimeout(id))
    this.scheduleMicrotaskFn = options.scheduleMicrotask ?? (fn => queueMicrotask(fn))
  }

  private emit(): void {
    this.version += 1
    for (const listener of [...this.listeners]) {
      try {
        listener()
      } catch {
        /* isolate subscriber errors */
      }
    }
  }

  private flushWaiters(adapter: StageAdapter): void {
    if (!this.waiters.size) return
    for (const waiter of [...this.waiters]) {
      let matched = false
      try {
        matched = waiter.predicate(adapter)
      } catch {
        matched = false
      }
      if (matched) {
        this.waiters.delete(waiter)
        this.clearTimer(waiter.timer)
        waiter.resolve(adapter)
      }
    }
  }

  get(stageKey?: string): StageAdapter | null {
    const adapter = this.current?.adapter ?? null
    if (!adapter) return null
    if (stageKey !== undefined && adapter.stageKey !== stageKey) return null
    return adapter
  }

  readonly getVersion = (): number => this.version

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  register(adapter: StageAdapter): () => void {
    const token = Symbol(`stage:${adapter.kind}:${adapter.stageKey}`)
    this.current = { token, adapter }
    this.pendingUnregisterNotify = false
    this.flushWaiters(adapter)
    const nextKey = stageSnapshotKey(adapter.getSnapshot())
    if (nextKey !== this.lastNotifiedKey) {
      this.lastNotifiedKey = nextKey
      this.emit()
    }
    let released = false
    return () => {
      if (released) return
      released = true
      if (this.current?.token !== token) return
      this.current = null
      if (!this.pendingUnregisterNotify) {
        this.pendingUnregisterNotify = true
        this.scheduleMicrotaskFn(() => {
          if (!this.pendingUnregisterNotify) return
          this.pendingUnregisterNotify = false
          if (this.current === null && this.lastNotifiedKey !== '') {
            this.lastNotifiedKey = ''
            this.emit()
          }
        })
      }
    }
  }

  notifySnapshotChange(kind: WorkflowStageKind, stageKey: string): void {
    const adapter = this.current?.adapter
    if (!adapter || adapter.kind !== kind || adapter.stageKey !== stageKey) return
    const nextKey = stageSnapshotKey(adapter.getSnapshot())
    if (nextKey === this.lastNotifiedKey) return
    this.lastNotifiedKey = nextKey
    this.emit()
  }

  waitFor(
    predicate: (adapter: StageAdapter) => boolean = () => true,
    timeoutMs = STAGE_BRIDGE_WAIT_MS,
  ): Promise<StageAdapter | null> {
    const existing = this.current?.adapter
    if (existing) {
      try {
        if (predicate(existing)) return Promise.resolve(existing)
      } catch {
        /* ignore predicate failure on current adapter */
      }
    }
    if (timeoutMs <= 0) return Promise.resolve(null)
    return new Promise<StageAdapter | null>(resolve => {
      const waiter: StageWaiter = {
        predicate,
        resolve,
        timer: this.setTimer(() => {
          if (this.waiters.delete(waiter)) resolve(null)
        }, timeoutMs),
      }
      this.waiters.add(waiter)
    })
  }

  reset(): void {
    this.current = null
    this.pendingUnregisterNotify = false
    this.lastNotifiedKey = ''
    for (const waiter of [...this.waiters]) {
      this.clearTimer(waiter.timer)
      waiter.resolve(null)
    }
    this.waiters.clear()
    this.emit()
  }
}

export const stageBridge = new StageBridge()

export function useRegisterStageBridge(params: RegisterStageParams): void {
  const latestRef = useRef(params)
  latestRef.current = params

  const snapshotKey = stageSnapshotKey(buildStageSnapshot(params))

  useLayoutEffect(() => {
    const adapter: StageAdapter = {
      kind: params.kind,
      stageKey: params.stageKey,
      getBinding: () => latestRef.current.binding,
      getSelection: () => ({
        selected: latestRef.current.selected,
        selectedShot: latestRef.current.selectedShot,
        clearSelection: latestRef.current.clearSelection,
      }),
      getSnapshot: () => buildStageSnapshot(latestRef.current),
    }
    return stageBridge.register(adapter)
  }, [params.kind, params.stageKey])

  useLayoutEffect(() => {
    stageBridge.notifySnapshotChange(params.kind, params.stageKey)
  }, [params.kind, params.stageKey, snapshotKey])
}
