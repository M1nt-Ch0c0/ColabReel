import type { RunShotUpdate, ShotField } from '../../../api/types'
import { useStore } from '../../../store/store'
import { getRunCoordinator } from './runCoordinator'
import { inferShotListKey, outputKey, type OutputShot } from './workflowTypes'

export function receiveShotUpdate(update: RunShotUpdate, output?: Record<string, unknown>, remoteWrite = true) {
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
  const highlight: string[] = []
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
      if (dirty && (remoteWrite || !committed)) continue
      result = {
        ...result,
        ...(!dirty ? { [field]: value } : {}),
        field_versions: { ...result.field_versions, [field]: version },
      }
      if (remoteWrite && committed) highlight.push(shortKey)
    }
    return result
  })
  if (next.length !== rows.length || next.some((item, i) => item !== rows[i])) {
    useStore.getState().setWfRun({
      ...current,
      step_states: {
        ...current.step_states,
        [update.step_id]: { ...state, output: { ...state.output, [list]: next } },
      },
    })
  }
  if (highlight.length) coord.shotHighlights.forEach(listener => listener(highlight))
}
