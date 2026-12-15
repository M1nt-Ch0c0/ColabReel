import { useReducedMotion } from 'motion/react'
import { useCallback, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import type { RunShotUpdate, ShotEdit, ShotField } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { outputKey, type OutputEditor, type OutputShot, type RunSaveQueue } from './workflowTypes'

export function useShotEdits(runId: string, queue: RunSaveQueue) {
  const setRun = useStore(s => s.setWfRun)
  const toast = useStore(s => s.toast)
  const reducedMotion = useReducedMotion()

  const outputEdits = useRef(new Map<string, ShotEdit>())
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
        const key = outputKey(row.shot_id, field)
        const committed = acknowledged.get(key) === version
        const dirty = outputEdits.current.has(`output:${update.step_id}:${key}`)
        if (dirty && (animate || !committed)) continue
        result = {
          ...result,
          ...(!dirty ? { [field]: value } : {}),
          field_versions: { ...result.field_versions, [field]: version },
        }
        if (animate && committed && !reducedMotion) highlight[key] = ++flashSeq.current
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

  const editOutput: OutputEditor['change'] = useCallback((stepId, shot, field, text) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    const state = current.step_states[stepId]
    const list = field === 'keyframe_prompt' ? 'scenes' : 'items'
    const rows = state?.output[list] as OutputShot[] | undefined
    const row = rows?.find(item => item.shot_id === shot.shot_id)
    if (!row || row[field] === text) return
    const key = `output:${stepId}:${outputKey(row.shot_id, field)}`
    const version = outputEdits.current.get(key)?.expected_version ?? row.field_versions[field]
    if (!version) return
    const edit: ShotEdit = { shot_id: row.shot_id, field, generation: row.generation, expected_version: version, value: text }
    outputEdits.current.set(key, edit)
    queue.enqueue(key, async () => {
      const sent = outputEdits.current.get(key)
      if (!sent) return
      const result = await api.wf.saveShotEdits(runId, stepId, [sent]).catch(async error => {
        if (error instanceof ApiError && error.code === 'shot_conflict') {
          const { run: saved } = await api.wf.run(runId)
          outputEdits.current.delete(key)
          queue.remove(key)
          receiveOutput({ run_id: runId, step_id: stepId, changes: [] }, saved.step_states[stepId]?.output, false)
        }
        throw error
      })
      const queued = outputEdits.current.get(key)
      if (queued === sent) outputEdits.current.delete(key)
      else if (queued && result.applied[0] && queued.generation === sent.generation) {
        outputEdits.current.set(key, { ...queued, expected_version: result.applied[0].version })
      }
      receiveOutput(result.run_updated, result.step_output, false)
      toast(C.toast.saved, 'ok')
    })
    const edited = rows!.map(item => (item === row ? { ...item, [field]: text } : item))
    setRun({
      ...current,
      step_states: { ...current.step_states, [stepId]: { ...state, output: { ...state.output, [list]: edited } } },
    })
    queue.schedule()
  }, [queue, receiveOutput, runId, setRun, toast])

  const clearStepEdits = useCallback((stepId: string) => {
    const prefix = `output:${stepId}:`
    for (const key of [...outputEdits.current.keys()]) {
      if (key.startsWith(prefix)) {
        queue.remove(key)
        outputEdits.current.delete(key)
      }
    }
  }, [queue])

  const hasStepEdits = useCallback((stepId: string) => {
    const prefix = `output:${stepId}:`
    for (const key of outputEdits.current.keys()) {
      if (key.startsWith(prefix)) return true
    }
    return false
  }, [])

  return {
    flashes,
    clearFlash,
    receiveOutput,
    editOutput,
    clearStepEdits,
    hasStepEdits,
  }
}
