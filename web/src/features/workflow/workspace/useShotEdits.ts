import { useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { api, ApiError } from '../../../api/client'
import type { RunShotUpdate, ShotEdit, ShotField } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { getRunCoordinator, notifyCoordinator, subscribeRunCoordinator } from './useRunSaveQueue'
import {
  outputKey, type EditablePrompt, type OutputEditor, type OutputShot, type RunSaveQueue,
  type ShotEditConflict,
} from './workflowTypes'

function findRemoteShot(
  output: Record<string, unknown> | undefined,
  field: EditablePrompt,
  shotId: string,
): OutputShot | undefined {
  const list = field === 'keyframe_prompt' ? 'scenes' : 'items'
  const rows = output?.[list] as OutputShot[] | undefined
  return Array.isArray(rows) ? rows.find(item => item.shot_id === shotId) : undefined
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
    const list = Array.isArray(state?.output.scenes) ? 'scenes' : 'items'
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
    if (next.some((item, i) => item !== rows[i])) {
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
    if (!coord.shotEdits.size) return
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    let changed = false
    const nextStates = { ...current.step_states }
    for (const [key, edit] of coord.shotEdits.entries()) {
      const parts = key.split(':')
      if (parts.length < 3 || parts[0] !== 'output') continue
      const stepId = parts[1]
      const state = nextStates[stepId]
      if (!state) continue
      const list = edit.field === 'keyframe_prompt' ? 'scenes' : 'items'
      const rows = state.output[list] as OutputShot[] | undefined
      if (!Array.isArray(rows)) continue
      const idx = rows.findIndex(item => item.shot_id === edit.shot_id)
      if (idx < 0 || rows[idx][edit.field] === edit.value) continue
      const updatedRows = rows.map((item, i) => (i === idx ? { ...item, [edit.field]: edit.value } : item))
      nextStates[stepId] = { ...state, output: { ...state.output, [list]: updatedRows } }
      changed = true
    }
    if (changed) setRun({ ...current, step_states: nextStates })
  }, [runId, setRun])

  const makeShotWriter = useCallback((stepId: string, key: string, shortKey: string, field: EditablePrompt) => async () => {
    const coord = getRunCoordinator(runId)
    const sent = coord.shotEdits.get(key)
    if (!sent) return
    const result = await api.wf.saveShotEdits(runId, stepId, [sent]).catch(async error => {
      if (error instanceof ApiError && error.code === 'shot_conflict') {
        const { run: saved } = await api.wf.run(runId)
        const remoteOutput = saved.step_states[stepId]?.output
        const remoteRow = findRemoteShot(remoteOutput, field, sent.shot_id)
        const remoteValue = remoteRow?.[field] ?? ''
        const latestQueued = coord.shotEdits.get(key)
        const superseded = latestQueued !== undefined && latestQueued !== sent
        const activeEdit = latestQueued ?? sent

        // Stop auto-retrying the obsolete expected_version while preserving any superseding edit.
        queue.remove(key)
        if (!superseded && remoteRow && remoteValue === sent.value) {
          coord.shotEdits.delete(key)
          coord.shotConflicts.delete(key)
          notifyCoordinator(coord)
          receiveOutput({ run_id: runId, step_id: stepId, changes: [] }, remoteOutput, false)
        } else {
          coord.shotEdits.set(key, activeEdit)
          coord.shotConflicts.set(key, {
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
          })
          notifyCoordinator(coord)
          // Refresh non-dirty shots only; dirty conflicted key stays intact in the textarea.
          receiveOutput({ run_id: runId, step_id: stepId, changes: [] }, remoteOutput, false)
        }
      }
      throw error
    })
    const queued = coord.shotEdits.get(key)
    if (queued === sent) coord.shotEdits.delete(key)
    else if (queued && result.applied[0] && queued.generation === sent.generation) {
      coord.shotEdits.set(key, { ...queued, expected_version: result.applied[0].version })
    }
    coord.shotConflicts.delete(key)
    notifyCoordinator(coord)
    receiveOutput(result.run_updated, result.step_output, false)
    useStore.getState().toast(C.toast.saved, 'ok')
  }, [queue, receiveOutput, runId])

  const editOutput: OutputEditor['change'] = useCallback((stepId, shot, field, text) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    const state = current.step_states[stepId]
    const list = field === 'keyframe_prompt' ? 'scenes' : 'items'
    const rows = state?.output[list] as OutputShot[] | undefined
    const row = Array.isArray(rows) ? rows.find(item => item.shot_id === shot.shot_id) : undefined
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
    coord.shotEdits.set(key, edit)

    // Update optimistic editor state immediately.
    const edited = rows.map(item => (item === row ? { ...item, [field]: text } : item))
    setRun({
      ...current,
      step_states: { ...current.step_states, [stepId]: { ...state, output: { ...state.output, [list]: edited } } },
    })

    // While in conflict, retain the latest user edit without auto-retrying the obsolete expected_version.
    if (existingConflict) {
      coord.shotConflicts.set(key, { ...existingConflict, localValue: text })
      notifyCoordinator(coord)
      return
    }

    queue.enqueue(key, makeShotWriter(stepId, key, shortKey, field))
    queue.schedule()
  }, [makeShotWriter, queue, runId, setRun])

  const resolveConflict = useCallback(async (shortKey: string, mode: 'keepLocal' | 'useRemote') => {
    const coord = getRunCoordinator(runId)
    const conflict = [...coord.shotConflicts.values()].find(item => item.shortKey === shortKey)
    if (!conflict) return

    if (mode === 'useRemote') {
      coord.shotConflicts.delete(conflict.key)
      coord.shotEdits.delete(conflict.key)
      queue.remove(conflict.key)
      notifyCoordinator(coord)
      let remoteOutput = conflict.remoteOutput
      if (!remoteOutput) {
        const { run: saved } = await api.wf.run(runId)
        remoteOutput = saved.step_states[conflict.stepId]?.output
      }
      receiveOutput({ run_id: runId, step_id: conflict.stepId, changes: [] }, remoteOutput, false)
      // Fallback: guarantee visual rollback to remoteValue even if field_versions already matched.
      const current = useStore.getState().wfRun
      if (current && current.id === runId) {
        const state = current.step_states[conflict.stepId]
        const list = conflict.field === 'keyframe_prompt' ? 'scenes' : 'items'
        const rows = state?.output[list] as OutputShot[] | undefined
        const remoteRow = findRemoteShot(remoteOutput, conflict.field, conflict.shotId)
        const targetVal = remoteRow?.[conflict.field] ?? conflict.remoteValue
        if (state && Array.isArray(rows) && rows.some(item => item.shot_id === conflict.shotId && item[conflict.field] !== targetVal)) {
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
      return
    }

    const latestLocal = coord.shotEdits.get(conflict.key)?.value ?? conflict.localValue
    if (!conflict.remoteVersion) {
      useStore.getState().toast(errorCopy('shot_conflict').text, 'err')
      return
    }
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
        coord.shotEdits.delete(conflict.key)
      } else if (queued && result.applied[0] && queued.generation === rebased.generation) {
        coord.shotEdits.set(conflict.key, { ...queued, expected_version: result.applied[0].version })
        needsFollowUp = true
      }
      coord.shotConflicts.delete(conflict.key)
      notifyCoordinator(coord)
      receiveOutput(result.run_updated, result.step_output, false)
      useStore.getState().toast(C.toast.saved, 'ok')
      if (needsFollowUp) {
        queue.enqueue(conflict.key, makeShotWriter(conflict.stepId, conflict.key, conflict.shortKey, conflict.field))
        queue.schedule()
      }
    } catch (error) {
      if (error instanceof ApiError && error.code === 'shot_conflict') {
        const { run: saved } = await api.wf.run(runId)
        const remoteOutput = saved.step_states[conflict.stepId]?.output
        const remoteRow = findRemoteShot(remoteOutput, conflict.field, conflict.shotId)
        const latestQueued = coord.shotEdits.get(conflict.key) ?? rebased
        coord.shotConflicts.set(conflict.key, {
          ...conflict,
          localValue: latestQueued.value,
          remoteValue: remoteRow?.[conflict.field] ?? conflict.remoteValue,
          remoteVersion: remoteRow?.field_versions[conflict.field] ?? conflict.remoteVersion,
          remoteGeneration: remoteRow?.generation ?? conflict.remoteGeneration,
          remoteOutput,
        })
        notifyCoordinator(coord)
      }
      useStore.getState().toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
    }
  }, [makeShotWriter, queue, receiveOutput, runId, setRun])

  const clearStepEdits = useCallback((stepId: string) => {
    const coord = getRunCoordinator(runId)
    const prefix = `output:${stepId}:`
    let changed = false
    for (const key of [...coord.shotEdits.keys()]) {
      if (key.startsWith(prefix)) {
        queue.remove(key)
        coord.shotEdits.delete(key)
        changed = true
      }
    }
    for (const key of [...coord.shotConflicts.keys()]) {
      if (key.startsWith(prefix)) {
        coord.shotConflicts.delete(key)
        changed = true
      }
    }
    if (changed) notifyCoordinator(coord)
  }, [queue, runId])

  const hasStepEdits = useCallback((stepId: string) => {
    const coord = getRunCoordinator(runId)
    const prefix = `output:${stepId}:`
    for (const key of coord.shotEdits.keys()) {
      if (key.startsWith(prefix)) return true
    }
    for (const key of coord.shotConflicts.keys()) {
      if (key.startsWith(prefix)) return true
    }
    return false
  }, [runId])

  const conflicts = useMemo(() => {
    void coordVersion
    const coord = getRunCoordinator(runId)
    const out: Record<string, ShotEditConflict> = {}
    for (const conflict of coord.shotConflicts.values()) {
      out[conflict.shortKey] = conflict
    }
    return out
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
  }
}
