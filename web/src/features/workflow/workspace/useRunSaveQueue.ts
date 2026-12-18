import { useCallback, useEffect, useMemo, useSyncExternalStore } from 'react'
import { ApiError } from '../../../api/client'
import { normalizeWorkflowRun, type ShotEdit, type WfDef, type WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { errorCopy } from '../agentCopy'
import {
  getStepShotRows, outputKey, shotListKeyForField,
  type EditablePrompt, type FlushOptions, type OutputShot, type PendingWrite,
  type RunConflictState, type RunSaveQueue, type SaveStatus, type ShotEditConflict,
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

export function recomputeCoordinatorStatus(entry: RunCoordinator): SaveStatus {
  if (entry.conflict || entry.shotConflicts.size > 0) {
    entry.status = 'conflict'
  } else if (entry.status === 'conflict') {
    entry.status = entry.pending.size > 0 || entry.shotEdits.size > 0 || !!entry.retainedDraft || hasPendingAssets(entry)
      ? 'pending'
      : 'saved'
  }
  return entry.status
}

export function notifyCoordinator(entry: RunCoordinator) {
  recomputeCoordinatorStatus(entry)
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

export function recordShotEdit(runId: string, key: string, edit: ShotEdit): void {
  const entry = getRunCoordinator(runId)
  entry.shotEdits.set(key, edit)
  entry.shotEditGeneration++
  const existingConflict = entry.shotConflicts.get(key)
  if (existingConflict) {
    entry.shotConflicts.set(key, { ...existingConflict, localValue: edit.value })
    entry.status = 'conflict'
  }
  notifyCoordinator(entry)
}

export function recordShotConflict(
  runId: string,
  key: string,
  conflict: ShotEditConflict,
  activeEdit?: ShotEdit,
): void {
  const entry = getRunCoordinator(runId)
  if (activeEdit) entry.shotEdits.set(key, activeEdit)
  entry.shotConflicts.set(key, conflict)
  entry.status = 'conflict'
  notifyCoordinator(entry)
}

export function clearShotConflictAndEdit(
  runId: string,
  key: string,
  opts: { clearEdit?: boolean; clearPending?: boolean; replacementEdit?: ShotEdit } = {},
): void {
  const entry = getRunCoordinator(runId)
  entry.shotConflicts.delete(key)
  if (opts.replacementEdit) {
    entry.shotEdits.set(key, opts.replacementEdit)
  } else if (opts.clearEdit) {
    entry.shotEdits.delete(key)
  }
  if (opts.clearPending) entry.pending.delete(key)
  recomputeCoordinatorStatus(entry)
  notifyCoordinator(entry)
}

export function clearStepShotEditsState(runId: string, stepId: string): boolean {
  const entry = coordinators.get(runId)
  if (!entry) return false
  const prefix = `output:${stepId}:`
  let changed = false
  for (const key of [...entry.shotEdits.keys()]) {
    if (key.startsWith(prefix)) {
      entry.pending.delete(key)
      entry.shotEdits.delete(key)
      changed = true
    }
  }
  for (const key of [...entry.shotConflicts.keys()]) {
    if (key.startsWith(prefix)) {
      entry.shotConflicts.delete(key)
      changed = true
    }
  }
  if (changed) {
    recomputeCoordinatorStatus(entry)
    notifyCoordinator(entry)
    resumeCoordinatorQueue(entry)
  }
  return changed
}

export function hasStepShotEditsState(runId: string, stepId: string): boolean {
  const entry = coordinators.get(runId)
  if (!entry) return false
  const prefix = `output:${stepId}:`
  for (const key of entry.shotEdits.keys()) {
    if (key.startsWith(prefix)) return true
  }
  for (const key of entry.shotConflicts.keys()) {
    if (key.startsWith(prefix)) return true
  }
  return false
}

export function getShotConflictsMap(runId: string): Record<string, ShotEditConflict> {
  const entry = coordinators.get(runId)
  const out: Record<string, ShotEditConflict> = {}
  if (!entry) return out
  for (const conflict of entry.shotConflicts.values()) {
    out[conflict.shortKey] = conflict
  }
  return out
}

export function updateConflictRemoteRun(runId: string, remoteRun: WfRun): void {
  const entry = coordinators.get(runId)
  if (!entry?.conflict || entry.resolvingConflict) return
  if (remoteRun.editor_revision && remoteRun.editor_revision !== entry.conflict.remote.editor_revision) {
    entry.conflict = { ...entry.conflict, remote: remoteRun }
    entry.acknowledgedRevision = remoteRun.editor_revision
    notifyCoordinator(entry)
  }
}

export function overlayShotCoordinatorState(run: WfRun, entryOrRunId: RunCoordinator | string): WfRun {
  const entry = typeof entryOrRunId === 'string' ? coordinators.get(entryOrRunId) : entryOrRunId
  if (!entry) return run
  const stepById = new Map(run.workflow.steps.map(step => [step.id, step]))
  let coordinatorMutated = false

  for (const [key, edit] of [...entry.shotEdits.entries()]) {
    const parts = key.split(':')
    if (parts.length < 3 || parts[0] !== 'output') continue
    const stepId = parts[1]
    const step = stepById.get(stepId)
    const field = edit.field as EditablePrompt
    const state = step ? run.step_states[stepId] : undefined
    const rows = getStepShotRows(state?.output, field)
    const shotExists = !!step && !!rows?.some(item => item.shot_id === edit.shot_id)
    if (!step || !shotExists) {
      if (entry.pending.delete(key)) coordinatorMutated = true
      const existing = entry.shotConflicts.get(key)
      if (!existing || !existing.orphaned || existing.localValue !== edit.value) {
        entry.shotConflicts.set(key, {
          key,
          shortKey: existing?.shortKey ?? outputKey(edit.shot_id, edit.field),
          stepId,
          shotId: edit.shot_id,
          field,
          localValue: edit.value,
          remoteValue: '',
          remoteVersion: 0,
          remoteGeneration: edit.generation,
          remoteOutput: undefined,
          orphaned: true,
          shotNumber: existing?.shotNumber,
        })
        coordinatorMutated = true
      }
    }
  }

  for (const [key, conflict] of [...entry.shotConflicts.entries()]) {
    const parts = key.split(':')
    if (parts.length < 3 || parts[0] !== 'output') continue
    const stepId = parts[1]
    const step = stepById.get(stepId)
    const state = step ? run.step_states[stepId] : undefined
    const rows = getStepShotRows(state?.output, conflict.field)
    const shotExists = !!step && !!rows?.some(item => item.shot_id === conflict.shotId)
    if (!step || !shotExists) {
      if (entry.pending.delete(key)) coordinatorMutated = true
      if (!conflict.orphaned) {
        entry.shotConflicts.set(key, {
          ...conflict,
          remoteValue: '',
          remoteVersion: 0,
          remoteOutput: undefined,
          orphaned: true,
        })
        coordinatorMutated = true
      }
    }
  }

  if (coordinatorMutated) {
    recomputeCoordinatorStatus(entry)
    notifyCoordinator(entry)
  }

  if (!entry.shotEdits.size) return run
  let changed = false
  const nextStates = { ...run.step_states }
  for (const [key, edit] of entry.shotEdits.entries()) {
    const parts = key.split(':')
    if (parts.length < 3 || parts[0] !== 'output') continue
    const stepId = parts[1]
    const state = nextStates[stepId]
    if (!state) continue
    const field = edit.field as EditablePrompt
    const list = shotListKeyForField(field)
    const rows = getStepShotRows(state.output, field)
    if (!rows) continue
    const idx = rows.findIndex(item => item.shot_id === edit.shot_id)
    if (idx < 0 || rows[idx][edit.field] === edit.value) continue
    const updatedRows: OutputShot[] = rows.map((item, i) => (i === idx ? { ...item, [edit.field]: edit.value } : item))
    nextStates[stepId] = { ...state, output: { ...state.output, [list]: updatedRows } }
    changed = true
  }
  return changed ? { ...run, step_states: nextStates } : run
}

/**
 * Canonical single entry point for merging a remote WfRun snapshot with any locally
 * retained config draft, conflict state, or unsaved shot edits so external updates
 * (SSE, fetches, navigation) can never flash back over in-progress edits.
 */
export function applyRunCoordinatorOverlays(remoteRun: WfRun, entryOrRunId?: RunCoordinator | string): WfRun {
  const normalized = normalizeWorkflowRun(remoteRun)
  const entry = typeof entryOrRunId === 'string'
    ? coordinators.get(entryOrRunId)
    : entryOrRunId ?? coordinators.get(normalized.id)
  if (!entry) return normalized
  const retained = entry.conflict?.local ?? entry.retainedDraft
  const withConfig = retained && (normalized.topic !== retained.topic || normalized.workflow !== retained.workflow)
    ? { ...normalized, topic: retained.topic, workflow: retained.workflow }
    : normalized
  return overlayShotCoordinatorState(withConfig, entry)
}

const RECENT_SSE_RUN_LIMIT = 8
const recentSseRuns = new Map<string, WfRun>()

export function isStaleWorkflowRun(incoming: WfRun, current: WfRun | null | undefined): boolean {
  if (!current || current.id !== incoming.id) return false
  const curLogs = current.log_count ?? current.logs?.length ?? 0
  const incLogs = incoming.log_count ?? incoming.logs?.length ?? 0
  // log_count is strictly monotonic across all execution/step/cancel transitions (even when status changes editor_revision).
  if (curLogs > incLogs) return true
  if (curLogs < incLogs) return false
  if (incoming.editor_revision && current.editor_revision && incoming.editor_revision !== current.editor_revision) {
    return false
  }
  if (current.updated_at > incoming.updated_at) return true
  if (
    current.updated_at === incoming.updated_at
    && incoming.status === 'running'
    && current.status === 'running'
  ) {
    const incHasRunning = Object.values(incoming.step_states).some(st => st?.status === 'running')
    const curHasRunning = Object.values(current.step_states).some(st => st?.status === 'running')
    if (curHasRunning && !incHasRunning) return true
  }
  return false
}

export function rememberSseWorkflowRun(run: WfRun): void {
  const normalized = normalizeWorkflowRun(run)
  const existing = recentSseRuns.get(normalized.id)
  if (existing && isStaleWorkflowRun(normalized, existing)) return
  recentSseRuns.delete(normalized.id)
  recentSseRuns.set(normalized.id, normalized)
  while (recentSseRuns.size > RECENT_SSE_RUN_LIMIT) {
    const oldestKey = recentSseRuns.keys().next().value
    if (oldestKey === undefined) break
    recentSseRuns.delete(oldestKey)
  }
}

export function forgetSseWorkflowRun(runId?: string): void {
  if (runId) recentSseRuns.delete(runId)
  else recentSseRuns.clear()
}

export function pickFresherWorkflowRun(candidate: WfRun): WfRun {
  const normalized = normalizeWorkflowRun(candidate)
  const cached = recentSseRuns.get(normalized.id)
  return cached && isStaleWorkflowRun(normalized, cached) ? cached : normalized
}

export function commitRemoteWorkflowRun(remoteRun: WfRun, opts?: { force?: boolean }): WfRun | null {
  const normalized = normalizeWorkflowRun(remoteRun)
  const store = useStore.getState()
  if (!opts?.force && store.wfRun?.id !== normalized.id) return null
  if (!opts?.force && isStaleWorkflowRun(normalized, store.wfRun)) return store.wfRun
  updateConflictRemoteRun(normalized.id, normalized)
  const overlaid = applyRunCoordinatorOverlays(normalized)
  store.setWfRun(overlaid)
  return overlaid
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
