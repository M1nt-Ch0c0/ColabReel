import { useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { api, ApiError } from '../../../api/client'
import type { RunShotUpdate, ShotEdit, ShotField, ShotWriteResult, WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import {
  clearShotConflictAndEdit, clearStepShotEditsState, getRunCoordinator, getShotConflictsMap,
  hasStepShotEditsState, notifyCoordinator, overlayShotCoordinatorState, recordShotConflict,
  recordShotEdit, resumeCoordinatorQueue, serializeCoordinatorWrite, subscribeRunCoordinator,
  type RunCoordinator,
} from './useRunSaveQueue'
import {
  findStepShot, getStepShotRows, inferShotListKey, outputKey, shotListKeyForField,
  type EditablePrompt, type OutputEditor, type OutputShot, type RunSaveQueue, type ShotEditConflict,
} from './workflowTypes'

export function overlayRetainedShotEdits(run: WfRun, entry: RunCoordinator): WfRun {
  return overlayShotCoordinatorState(run, entry)
}

export function findOrphanedShotConflicts(
  run: WfRun,
  conflicts: Iterable<ShotEditConflict>,
): ShotEditConflict[] {
  const out: ShotEditConflict[] = []
  for (const conflict of conflicts) {
    if (conflict.orphaned) {
      out.push(conflict)
      continue
    }
    const stepExists = run.workflow.steps.some(step => step.id === conflict.stepId)
    const state = stepExists ? run.step_states[conflict.stepId] : undefined
    const rows = getStepShotRows(state?.output, conflict.field)
    if (!rows?.some(item => item.shot_id === conflict.shotId)) {
      out.push(conflict)
    }
  }
  return out
}

export function useShotEdits(runId: string, queue: RunSaveQueue) {
  const setRun = useStore(s => s.setWfRun)
  const reducedMotion = useReducedMotion()

  const subscribe = useCallback((listener: () => void) => subscribeRunCoordinator(runId, listener), [runId])
  const getSnapshot = useCallback(() => getRunCoordinator(runId).version, [runId])
  const coordVersion = useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  const [flashes, setFlashes] = useState<Record<string, number>>({})
  const flashSeq = useRef(0)

  const clearFlash = useCallback((key: string, version: number) => {
    setFlashes(items => {
      if (items[key] !== version) return items
      const next = { ...items }
      delete next[key]
      return next
    })
  }, [])

  const receiveOutput = useCallback((update: RunShotUpdate, output?: Record<string, unknown>, animate = true) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== update.run_id) return
    const state = current.step_states[update.step_id]
    const list = inferShotListKey(output ?? state?.output, update.changes)
    const rows = state?.output[list] as OutputShot[] | undefined
    if (!state || !Array.isArray(rows)) return
    const coord = getRunCoordinator(update.run_id)
    const snapshot = Array.isArray(output?.[list]) ? (output[list] as OutputShot[]) : undefined
    const rendered = snapshot?.length && (snapshot[0].generation > (rows[0]?.generation ?? 0)) ? snapshot : rows
    const acknowledged = new Map(update.changes.map(change => [outputKey(change.shot_id, change.field), change.version]))
    const highlight: Record<string, number> = {}
    const next = rendered.map(row => {
      let result = row
      const remote = snapshot?.find(shot => shot.shot_id === row.shot_id && shot.generation === row.generation)
      const changes = remote
        ? (Object.entries(remote.field_versions) as [ShotField, number][])
            .map(([field, version]) => ({ field, version, value: remote[field] ?? '' }))
        : update.changes.filter(change => row.shot_id === change.shot_id && row.generation === change.generation)
      for (const { field, version, value } of changes) {
        if ((result.field_versions[field] ?? 0) >= version) continue
        const shortKey = outputKey(row.shot_id, field)
        const fullKey = `output:${update.step_id}:${shortKey}`
        const committed = acknowledged.get(shortKey) === version
        const dirty = coord.shotEdits.has(fullKey) || coord.shotConflicts.has(fullKey)
        if (dirty && (animate || !committed)) continue
        result = {
          ...result,
          ...(!dirty ? { [field]: value } : {}),
          field_versions: { ...result.field_versions, [field]: version },
        }
        if (animate && committed && !reducedMotion) highlight[shortKey] = ++flashSeq.current
      }
      return result
    })
    if (next.length !== rows.length || next.some((item, i) => item !== rows[i])) {
      setRun({
        ...current,
        step_states: {
          ...current.step_states,
          [update.step_id]: { ...state, output: { ...state.output, [list]: next } },
        },
      })
    }
    if (Object.keys(highlight).length) {
      setFlashes(prior => ({ ...prior, ...highlight }))
      window.setTimeout(() => {
        for (const [key, version] of Object.entries(highlight)) clearFlash(key, version)
      }, 900)
    }
  }, [clearFlash, reducedMotion, setRun])

  // Restore any retained unsaved/conflicted shot edits when returning to this run.
  useEffect(() => {
    const coord = getRunCoordinator(runId)
    if (!coord.shotEdits.size && !coord.shotConflicts.size) return
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    const overlaid = overlayShotCoordinatorState(current, coord)
    if (overlaid !== current) setRun(overlaid)
  }, [runId, setRun])

  const makeShotWriter = useCallback((stepId: string, key: string, shortKey: string, field: EditablePrompt) => {
    const writer = async () => {
      const coord = getRunCoordinator(runId)
      const sent = coord.shotEdits.get(key)
      if (!sent) return
      let result: ShotWriteResult
      try {
        result = await api.wf.saveShotEdits(runId, stepId, [sent])
      } catch (error) {
        if (error instanceof ApiError && error.code === 'shot_conflict') {
          const { run: saved } = await api.wf.run(runId)
          const remoteOutput = saved.step_states[stepId]?.output
          const remoteRow = findStepShot(remoteOutput, field, sent.shot_id)
          const remoteValue = remoteRow?.[field] ?? ''
          const latestQueued = coord.shotEdits.get(key)
          const superseded = latestQueued !== undefined && latestQueued !== sent
          const activeEdit = latestQueued ?? sent
          const existingLocalRow = findStepShot(
            useStore.getState().wfRun?.step_states[stepId]?.output,
            field,
            sent.shot_id,
          )

          // Stop auto-retrying the obsolete expected_version while preserving any superseding edit.
          queue.remove(key)
          if (!superseded && remoteRow && remoteValue === sent.value) {
            clearShotConflictAndEdit(runId, key, { clearEdit: true })
            receiveOutput({ run_id: runId, step_id: stepId, changes: [] }, remoteOutput, false)
            useStore.getState().toast(C.toast.saved, 'ok')
            return
          }
          recordShotConflict(
            runId,
            key,
            {
              key,
              shortKey,
              stepId,
              shotId: sent.shot_id,
              field,
              localValue: activeEdit.value,
              remoteValue,
              remoteVersion: remoteRow?.field_versions[field] ?? 0,
              remoteGeneration: remoteRow?.generation ?? sent.generation,
              remoteOutput,
              orphaned: !remoteRow,
              shotNumber: existingLocalRow?.scene_index ?? existingLocalRow?.index,
            },
            activeEdit,
          )
          // Refresh non-dirty shots only; dirty conflicted key stays intact in the textarea.
          receiveOutput({ run_id: runId, step_id: stepId, changes: [] }, remoteOutput, false)
        }
        throw error
      }
      const queued = coord.shotEdits.get(key)
      let needsFollowUp = false
      if (queued === sent) {
        clearShotConflictAndEdit(runId, key, { clearEdit: true })
      } else if (queued) {
        const remoteRow = findStepShot(result.step_output, field, sent.shot_id)
        const nextVersion = result.applied[0]?.version ?? remoteRow?.field_versions[field] ?? sent.expected_version
        const nextGeneration = result.applied[0]?.generation ?? remoteRow?.generation ?? sent.generation
        clearShotConflictAndEdit(runId, key, {
          replacementEdit: { ...queued, generation: nextGeneration, expected_version: nextVersion },
        })
        if (coord.pending.get(key) === writer) {
          queue.enqueue(key, makeShotWriter(stepId, key, shortKey, field))
        }
        needsFollowUp = true
      } else {
        clearShotConflictAndEdit(runId, key)
      }
      receiveOutput(result.run_updated, result.step_output, false)
      if (!needsFollowUp) {
        useStore.getState().toast(C.toast.saved, 'ok')
      }
    }
    return writer
  }, [queue, receiveOutput, runId])

  const editOutput: OutputEditor['change'] = useCallback((stepId, shot, field, text) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    const state = current.step_states[stepId]
    const list = shotListKeyForField(field)
    const rows = getStepShotRows(state?.output, field)
    const row = rows?.find(item => item.shot_id === shot.shot_id)
    if (!rows || !row || row[field] === text) return
    const coord = getRunCoordinator(runId)
    const shortKey = outputKey(row.shot_id, field)
    const key = `output:${stepId}:${shortKey}`
    const existingConflict = coord.shotConflicts.get(key)
    const version = coord.shotEdits.get(key)?.expected_version ?? row.field_versions[field]
    if (!version) return
    const edit: ShotEdit = {
      shot_id: row.shot_id,
      field,
      generation: row.generation,
      expected_version: version,
      value: text,
    }
    recordShotEdit(runId, key, edit)

    // Update optimistic editor state immediately.
    const edited = rows.map(item => (item === row ? { ...item, [field]: text } : item))
    setRun({
      ...current,
      step_states: { ...current.step_states, [stepId]: { ...state, output: { ...state.output, [list]: edited } } },
    })

    // While in conflict, retain the latest user edit without auto-retrying the obsolete expected_version.
    if (existingConflict) return

    queue.enqueue(key, makeShotWriter(stepId, key, shortKey, field))
    queue.schedule()
  }, [makeShotWriter, queue, runId, setRun])

  const resolveConflict = useCallback(async (shortKey: string, mode: 'keepLocal' | 'useRemote') => {
    const coord = getRunCoordinator(runId)
    const initialConflict = [...coord.shotConflicts.values()].find(item => item.shortKey === shortKey)
    if (!initialConflict) return

    if (mode === 'useRemote') {
      try {
        await serializeCoordinatorWrite(coord, async () => {
          const conflict = [...coord.shotConflicts.values()].find(item => item.shortKey === shortKey)
          if (!conflict) return
          // Fetch remote snapshot BEFORE discarding local edits so transient failures never lose user work.
          let remoteOutput = conflict.remoteOutput
          if (!remoteOutput && !conflict.orphaned) {
            const { run: saved } = await api.wf.run(runId)
            remoteOutput = saved.step_states[conflict.stepId]?.output
          }
          clearShotConflictAndEdit(runId, conflict.key, { clearEdit: true, clearPending: true })
          if (remoteOutput) {
            receiveOutput({ run_id: runId, step_id: conflict.stepId, changes: [] }, remoteOutput, false)
          }
          // Fallback: guarantee visual rollback to remoteValue even if field_versions already matched.
          const current = useStore.getState().wfRun
          if (current && current.id === runId && !conflict.orphaned) {
            const state = current.step_states[conflict.stepId]
            const list = shotListKeyForField(conflict.field)
            const rows = getStepShotRows(state?.output, conflict.field)
            const remoteRow = findStepShot(remoteOutput, conflict.field, conflict.shotId)
            const targetVal = remoteRow?.[conflict.field] ?? conflict.remoteValue
            if (state && rows && rows.some(item => item.shot_id === conflict.shotId && item[conflict.field] !== targetVal)) {
              const reverted = rows.map(item => (
                item.shot_id === conflict.shotId
                  ? {
                      ...item,
                      [conflict.field]: targetVal,
                      ...(remoteRow ? { field_versions: { ...item.field_versions, ...remoteRow.field_versions } } : {}),
                    }
                  : item
              ))
              setRun({
                ...current,
                step_states: { ...current.step_states, [conflict.stepId]: { ...state, output: { ...state.output, [list]: reverted } } },
              })
            }
          }
        })
        resumeCoordinatorQueue(coord)
      } catch (error) {
        useStore.getState().toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
      }
      return
    }

    if (!initialConflict.remoteVersion || initialConflict.orphaned) {
      useStore.getState().toast(errorCopy('shot_conflict').text, 'err')
      return
    }

    try {
      const outcome = await serializeCoordinatorWrite(coord, async () => {
        const conflict = [...coord.shotConflicts.values()].find(item => item.shortKey === shortKey)
        if (!conflict || !conflict.remoteVersion || conflict.orphaned) {
          return { needsFollowUp: false, failed: true, conflictKey: '', stepId: '', shortKey, field: initialConflict.field }
        }
        const latestLocal = coord.shotEdits.get(conflict.key)?.value ?? conflict.localValue
        const rebased: ShotEdit = {
          shot_id: conflict.shotId,
          field: conflict.field,
          generation: conflict.remoteGeneration,
          expected_version: conflict.remoteVersion,
          value: latestLocal,
        }
        coord.shotEdits.set(conflict.key, rebased)
        try {
          const result = await api.wf.saveShotEdits(runId, conflict.stepId, [rebased])
          const queued = coord.shotEdits.get(conflict.key)
          let needsFollowUp = false
          if (queued === rebased) {
            clearShotConflictAndEdit(runId, conflict.key, { clearEdit: true })
          } else if (queued) {
            const remoteRow = findStepShot(result.step_output, conflict.field, conflict.shotId)
            const nextVersion = result.applied[0]?.version ?? remoteRow?.field_versions[conflict.field] ?? rebased.expected_version
            const nextGeneration = result.applied[0]?.generation ?? remoteRow?.generation ?? rebased.generation
            clearShotConflictAndEdit(runId, conflict.key, {
              replacementEdit: { ...queued, generation: nextGeneration, expected_version: nextVersion },
            })
            needsFollowUp = true
          } else {
            clearShotConflictAndEdit(runId, conflict.key)
          }
          receiveOutput(result.run_updated, result.step_output, false)
          if (!needsFollowUp) {
            useStore.getState().toast(C.toast.saved, 'ok')
          }
          return {
            needsFollowUp,
            failed: false,
            conflictKey: conflict.key,
            stepId: conflict.stepId,
            shortKey: conflict.shortKey,
            field: conflict.field,
          }
        } catch (error) {
          if (error instanceof ApiError && error.code === 'shot_conflict') {
            try {
              const { run: saved } = await api.wf.run(runId)
              const remoteOutput = saved.step_states[conflict.stepId]?.output
              const remoteRow = findStepShot(remoteOutput, conflict.field, conflict.shotId)
              const latestQueued = coord.shotEdits.get(conflict.key) ?? rebased
              if (remoteRow && latestQueued === rebased && (remoteRow[conflict.field] ?? '') === rebased.value) {
                clearShotConflictAndEdit(runId, conflict.key, { clearEdit: true })
                receiveOutput({ run_id: runId, step_id: conflict.stepId, changes: [] }, remoteOutput, false)
                useStore.getState().toast(C.toast.saved, 'ok')
                return {
                  needsFollowUp: false,
                  failed: false,
                  conflictKey: conflict.key,
                  stepId: conflict.stepId,
                  shortKey: conflict.shortKey,
                  field: conflict.field,
                }
              }
              recordShotConflict(
                runId,
                conflict.key,
                {
                  ...conflict,
                  localValue: latestQueued.value,
                  remoteValue: remoteRow?.[conflict.field] ?? '',
                  remoteVersion: remoteRow?.field_versions[conflict.field] ?? 0,
                  remoteGeneration: remoteRow?.generation ?? conflict.remoteGeneration,
                  remoteOutput,
                  orphaned: !remoteRow,
                },
                latestQueued,
              )
              receiveOutput({ run_id: runId, step_id: conflict.stepId, changes: [] }, remoteOutput, false)
            } catch {
              /* Retain existing conflict record if refresh fetch fails. */
            }
          }
          useStore.getState().toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
          return {
            needsFollowUp: false,
            failed: true,
            conflictKey: conflict.key,
            stepId: conflict.stepId,
            shortKey: conflict.shortKey,
            field: conflict.field,
          }
        }
      })

      if (outcome.needsFollowUp && outcome.conflictKey) {
        queue.enqueue(
          outcome.conflictKey,
          makeShotWriter(outcome.stepId, outcome.conflictKey, outcome.shortKey, outcome.field),
        )
        queue.schedule()
      } else if (!outcome.failed) {
        resumeCoordinatorQueue(coord)
      }
    } catch (error) {
      useStore.getState().toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
    }
  }, [makeShotWriter, queue, receiveOutput, runId, setRun])

  const dismissOrphanedConflicts = useCallback((stepId?: string) => {
    const coord = getRunCoordinator(runId)
    const current = useStore.getState().wfRun
    const orphaned = current && current.id === runId
      ? findOrphanedShotConflicts(current, coord.shotConflicts.values())
      : [...coord.shotConflicts.values()].filter(item => item.orphaned)
    let changed = false
    for (const conflict of orphaned) {
      if (stepId && conflict.stepId !== stepId) continue
      coord.shotConflicts.delete(conflict.key)
      coord.shotEdits.delete(conflict.key)
      coord.pending.delete(conflict.key)
      changed = true
    }
    if (!changed) return
    notifyCoordinator(coord)
    resumeCoordinatorQueue(coord)
  }, [runId])

  const clearStepEdits = useCallback((stepId: string) => {
    clearStepShotEditsState(runId, stepId)
  }, [runId])

  const hasStepEdits = useCallback((stepId: string) => hasStepShotEditsState(runId, stepId), [runId])

  const conflicts = useMemo(() => {
    void coordVersion
    return getShotConflictsMap(runId)
  }, [coordVersion, runId])

  return {
    flashes,
    clearFlash,
    receiveOutput,
    editOutput,
    clearStepEdits,
    hasStepEdits,
    conflicts,
    resolveConflict,
    dismissOrphanedConflicts,
  }
}
