import { useCallback, useEffect, useMemo, useSyncExternalStore } from 'react'
import { ApiError } from '../../../api/client'
import type { ShotEdit, WfDef } from '../../../api/types'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { errorCopy } from '../agentCopy'
import type {
  FlushOptions, PendingWrite, RunConflictState, RunSaveQueue, SaveStatus, ShotEditConflict,
} from './workflowTypes'

export interface RunCoordinator {
  readonly runId: string
  timer: number
  pending: Map<string, PendingWrite>
  writing: Promise<boolean> | null
  status: SaveStatus
  acknowledgedRevision?: string
  baseSnapshot?: { topic: string; workflow: WfDef }
  retainedDraft?: { topic: string; workflow: WfDef }
  pendingAssets?: Map<string, File[]>
  conflict: RunConflictState | null
  editGeneration: number
  shotEditGeneration: number
  resolvingConflict: boolean
  shotEdits: Map<string, ShotEdit>
  shotConflicts: Map<string, ShotEditConflict>
  listeners: Set<() => void>
  version: number
}

const coordinators = new Map<string, RunCoordinator>()
let unloadRegistered = false
let flushToastSeq = 0

export function getRunSaveToastSeq(): number {
  return flushToastSeq
}

function hasPendingAssets(entry: RunCoordinator): boolean {
  if (!entry.pendingAssets || entry.pendingAssets.size === 0) return false
  for (const list of entry.pendingAssets.values()) {
    if (list.length > 0) return true
  }
  return false
}

function isEntryDirty(entry: RunCoordinator): boolean {
  return (
    entry.pending.size > 0
    || !!entry.writing
    || entry.resolvingConflict
    || !!entry.conflict
    || !!entry.retainedDraft
    || hasPendingAssets(entry)
    || entry.shotEdits.size > 0
    || entry.shotConflicts.size > 0
    || entry.status === 'pending'
    || entry.status === 'saving'
    || entry.status === 'error'
    || entry.status === 'conflict'
  )
}

function anyDirtyRun(): boolean {
  for (const entry of coordinators.values()) {
    if (isEntryDirty(entry)) return true
  }
  return false
}

function handleBeforeUnload(event: BeforeUnloadEvent) {
  for (const entry of coordinators.values()) {
    if (entry.timer) {
      window.clearTimeout(entry.timer)
      entry.timer = 0
      void flushCoordinator(entry, { flushActiveInput: true })
    }
  }
  if (anyDirtyRun()) {
    event.preventDefault()
    event.returnValue = ''
  }
}

function syncBeforeUnload() {
  if (typeof window === 'undefined') return
  const dirty = anyDirtyRun()
  if (dirty && !unloadRegistered) {
    window.addEventListener('beforeunload', handleBeforeUnload)
    unloadRegistered = true
  } else if (!dirty && unloadRegistered) {
    window.removeEventListener('beforeunload', handleBeforeUnload)
    unloadRegistered = false
  }
}

function maybePruneCoordinator(entry: RunCoordinator) {
  if (
    entry.listeners.size === 0
    && !isEntryDirty(entry)
    && !entry.retainedDraft
    && entry.shotEdits.size === 0
  ) {
    coordinators.delete(entry.runId)
  }
}

export function notifyCoordinator(entry: RunCoordinator) {
  entry.version++
  syncBeforeUnload()
  for (const listener of [...entry.listeners]) {
    listener()
  }
  maybePruneCoordinator(entry)
}

export function getRunCoordinator(runId: string): RunCoordinator {
  let entry = coordinators.get(runId)
  if (!entry) {
    entry = {
      runId,
      timer: 0,
      pending: new Map(),
      writing: null,
      status: 'saved',
      conflict: null,
      editGeneration: 0,
      shotEditGeneration: 0,
      resolvingConflict: false,
      shotEdits: new Map(),
      shotConflicts: new Map(),
      listeners: new Set(),
      version: 0,
    }
    coordinators.set(runId, entry)
  }
  return entry
}

export function subscribeRunCoordinator(runId: string, listener: () => void): () => void {
  const entry = getRunCoordinator(runId)
  entry.listeners.add(listener)
  return () => {
    entry.listeners.delete(listener)
    maybePruneCoordinator(entry)
  }
}

export function scheduleCoordinator(entry: RunCoordinator): void {
  if (entry.timer) window.clearTimeout(entry.timer)
  entry.timer = window.setTimeout(() => {
    entry.timer = 0
    void flushCoordinator(entry, { flushActiveInput: false })
  }, 450)
}

export function resumeCoordinatorQueue(entry: RunCoordinator): void {
  if (
    entry.pending.size > 0
    && !entry.writing
    && !entry.timer
    && !entry.conflict
    && entry.shotConflicts.size === 0
  ) {
    void flushCoordinator(entry, { flushActiveInput: false })
  }
}

/**
 * Serialize a coordinator-owned write (such as conflict resolution) through `entry.writing`
 * so concurrent flushes, navigation, and remounted editors wait on the same promise.
 */
export async function serializeCoordinatorWrite<T>(
  entry: RunCoordinator,
  fn: () => Promise<T>,
): Promise<T> {
  while (entry.writing) {
    await entry.writing
  }
  let result!: T
  let caught: unknown
  let failed = false
  const task = fn().then(
    value => {
      result = value
      return true
    },
    error => {
      caught = error
      failed = true
      return false
    },
  ).finally(() => {
    if (entry.writing === task) entry.writing = null
    notifyCoordinator(entry)
  })
  entry.writing = task
  notifyCoordinator(entry)
  await task
  if (failed) throw caught
  return result
}

export async function flushCoordinator(
  entry: RunCoordinator,
  options: FlushOptions = {},
): Promise<boolean> {
  if (options.flushActiveInput ?? true) {
    flushActiveNumericInput()
  }
  if (entry.timer) {
    window.clearTimeout(entry.timer)
    entry.timer = 0
  }
  if (!entry.writing && (entry.conflict || entry.shotConflicts.size > 0)) {
    return false
  }
  // Blur, autosave, unmount/navigation, and execution actions share the same in-flight request.
  // Keep a failed or superseded edit against its original runId until acknowledged or resolved.
  while (entry.pending.size || entry.writing) {
    if (!entry.writing && (entry.conflict || entry.shotConflicts.size > 0)) return false
    if (!entry.writing) {
      const nextEntry = entry.pending.entries().next().value
      if (!nextEntry) break
      const [key, write] = nextEntry
      entry.writing = write().then(
        () => {
          if (entry.pending.get(key) === write) entry.pending.delete(key)
          return true
        },
        error => {
          flushToastSeq++
          useStore.getState().toast(
            errorCopy(error instanceof ApiError ? error.code : undefined).text,
            'err',
          )
          return false
        },
      ).finally(() => {
        entry.writing = null
        notifyCoordinator(entry)
      })
      notifyCoordinator(entry)
    }
    if (!(await entry.writing)) return false
  }
  notifyCoordinator(entry)
  return (
    !entry.conflict
    && entry.shotConflicts.size === 0
    && entry.pending.size === 0
    && !entry.retainedDraft
    && !hasPendingAssets(entry)
    && entry.shotEdits.size === 0
    && entry.status !== 'error'
    && entry.status !== 'conflict'
  )
}

export async function flushRunSaves(runId?: string, options: FlushOptions = { flushActiveInput: true }): Promise<boolean> {
  if (runId) {
    const entry = coordinators.get(runId)
    if (!entry) return true
    return flushCoordinator(entry, options)
  }
  let allOk = true
  for (const entry of [...coordinators.values()]) {
    if (isEntryDirty(entry)) {
      if (!(await flushCoordinator(entry, options))) allOk = false
    }
  }
  return allOk
}

export function hasDirtyRunSaves(runId?: string): boolean {
  if (runId) {
    const entry = coordinators.get(runId)
    return !!entry && isEntryDirty(entry)
  }
  return anyDirtyRun()
}

export function discardRunSaves(runId: string): void {
  const entry = coordinators.get(runId)
  if (!entry) return
  if (entry.timer) {
    window.clearTimeout(entry.timer)
    entry.timer = 0
  }
  entry.pending.clear()
  entry.conflict = null
  entry.retainedDraft = undefined
  entry.pendingAssets?.clear()
  entry.pendingAssets = undefined
  entry.resolvingConflict = false
  entry.shotEdits.clear()
  entry.shotConflicts.clear()
  entry.status = 'saved'
  notifyCoordinator(entry)
  coordinators.delete(runId)
  syncBeforeUnload()
}

export function useRunSaveQueue(runId: string): RunSaveQueue {
  const subscribe = useCallback((listener: () => void) => subscribeRunCoordinator(runId, listener), [runId])
  const getSnapshot = useCallback(() => getRunCoordinator(runId).version, [runId])
  useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  const entry = getRunCoordinator(runId)

  // Flush any debounced autosave immediately on unmount or run switch — never drop pending writes.
  useEffect(() => () => {
    const current = coordinators.get(runId)
    if (!current) return
    if (current.timer && current.pending.size > 0 && !current.conflict && current.shotConflicts.size === 0) {
      window.clearTimeout(current.timer)
      current.timer = 0
      void flushCoordinator(current, { flushActiveInput: true })
    }
  }, [runId])

  const flush = useCallback(
    (options?: FlushOptions) => flushCoordinator(getRunCoordinator(runId), options),
    [runId],
  )

  const schedule = useCallback(() => {
    scheduleCoordinator(getRunCoordinator(runId))
  }, [runId])

  const enqueue = useCallback((key: string, write: PendingWrite) => {
    const current = getRunCoordinator(runId)
    current.pending.set(key, write)
    notifyCoordinator(current)
  }, [runId])

  const remove = useCallback((key: string, expectedWrite?: PendingWrite) => {
    const current = getRunCoordinator(runId)
    if (expectedWrite !== undefined && current.pending.get(key) !== expectedWrite) return
    if (current.pending.delete(key)) {
      notifyCoordinator(current)
    }
  }, [runId])

  const hasPending = useCallback(() => {
    const current = getRunCoordinator(runId)
    return (
      current.pending.size > 0
      || !!current.writing
      || current.resolvingConflict
      || !!current.conflict
      || !!current.retainedDraft
      || hasPendingAssets(current)
      || current.shotEdits.size > 0
      || current.shotConflicts.size > 0
    )
  }, [runId])

  const setStatus = useCallback((next: SaveStatus) => {
    const current = getRunCoordinator(runId)
    if (current.status !== next) {
      current.status = next
      notifyCoordinator(current)
    }
  }, [runId])

  const status = entry.status
  return useMemo(() => ({
    enqueue,
    remove,
    flush,
    schedule,
    hasPending,
    status,
    setStatus,
  }), [enqueue, remove, flush, schedule, hasPending, status, setStatus])
}
