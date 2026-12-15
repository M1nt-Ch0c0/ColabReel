import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { api, ApiError } from '../../../api/client'
import { toWorkflowDraftWire, type WfDef, type WfRun, type WfStep } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import type { AgentBinding } from '../WorkflowAgent'
import type { RunAction } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import {
  getRunCoordinator, notifyCoordinator, subscribeRunCoordinator, useRunSaveQueue,
} from './useRunSaveQueue'
import { useShotEdits } from './useShotEdits'
import type { CarriedChat, OutputEditor, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

function jsonEq(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

function mergeStep(baseStep: WfStep | undefined, localStep: WfStep, remoteStep: WfStep): WfStep {
  if (!baseStep) return localStep
  const keys = new Set([
    ...Object.keys(baseStep.config ?? {}),
    ...Object.keys(remoteStep.config ?? {}),
    ...Object.keys(localStep.config ?? {}),
  ])
  const config: Record<string, unknown> = {}
  for (const key of keys) {
    const baseVal = baseStep.config?.[key]
    const localVal = localStep.config?.[key]
    const remoteVal = remoteStep.config?.[key]
    const localChanged = !jsonEq(localVal, baseVal)
    const chosen = localChanged ? localVal : remoteVal
    if (chosen !== undefined) config[key] = chosen
  }
  return {
    ...remoteStep,
    name: localStep.name !== baseStep.name ? localStep.name : remoteStep.name,
    enabled: localStep.enabled !== baseStep.enabled ? localStep.enabled : remoteStep.enabled,
    pause_after: localStep.pause_after !== baseStep.pause_after ? localStep.pause_after : remoteStep.pause_after,
    position: !jsonEq(localStep.position, baseStep.position) ? localStep.position : remoteStep.position,
    config,
  }
}

function rebaseRunEdits(
  base: { topic: string; workflow: WfDef } | undefined,
  local: { topic: string; workflow: WfDef },
  remote: WfRun,
): { topic: string; workflow: WfDef } {
  if (!base) {
    return { topic: local.topic, workflow: local.workflow }
  }
  const topic = local.topic !== base.topic ? local.topic : remote.topic
  const baseVars = base.workflow.variables ?? {}
  const localVars = local.workflow.variables ?? {}
  const remoteVars = remote.workflow.variables ?? {}
  const varKeys = new Set([...Object.keys(baseVars), ...Object.keys(localVars), ...Object.keys(remoteVars)])
  const mergedVars: Record<string, string | number | boolean> = {}
  for (const key of varKeys) {
    const localChanged = localVars[key] !== baseVars[key]
    const val = localChanged ? localVars[key] : remoteVars[key]
    if (val !== undefined) mergedVars[key] = val
  }

  let steps: WfStep[]
  if (jsonEq(local.workflow.steps, base.workflow.steps)) {
    steps = structuredClone(remote.workflow.steps)
  } else if (jsonEq(remote.workflow.steps, base.workflow.steps)) {
    steps = structuredClone(local.workflow.steps)
  } else {
    const baseById = new Map(base.workflow.steps.map(s => [s.id, s]))
    const localById = new Map(local.workflow.steps.map(s => [s.id, s]))
    const remoteById = new Map(remote.workflow.steps.map(s => [s.id, s]))
    steps = []
    for (const remoteStep of remote.workflow.steps) {
      const baseStep = baseById.get(remoteStep.id)
      const localStep = localById.get(remoteStep.id)
      if (!localStep) {
        // Deleted locally: drop unless remote modified it relative to base.
        if (!baseStep || !jsonEq(remoteStep, baseStep)) {
          steps.push(structuredClone(remoteStep))
        }
        continue
      }
      steps.push(mergeStep(baseStep, localStep, remoteStep))
    }
    for (const localStep of local.workflow.steps) {
      if (!remoteById.has(localStep.id) && !baseById.has(localStep.id)) {
        steps.push(structuredClone(localStep))
      }
    }
  }

  return {
    topic,
    workflow: {
      ...remote.workflow,
      name: local.workflow.name !== base.workflow.name ? local.workflow.name : remote.workflow.name,
      description: local.workflow.description !== base.workflow.description
        ? local.workflow.description
        : remote.workflow.description,
      default_topic: local.workflow.default_topic !== base.workflow.default_topic
        ? local.workflow.default_topic
        : remote.workflow.default_topic,
      ...(Object.keys(mergedVars).length ? { variables: mergedVars } : {}),
      steps,
    },
  }
}

export function useRunEditor(
  run: WfRun,
  openRun: (id: string, handoff?: CarriedChat) => void,
  selection: Selection,
  carriedChat?: CarriedChat | null,
) {
  const data = useStore(s => s.wfData)!
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)

  const subscribe = useCallback((listener: () => void) => subscribeRunCoordinator(run.id, listener), [run.id])
  const getSnapshot = useCallback(() => getRunCoordinator(run.id).version, [run.id])
  useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  const coord = getRunCoordinator(run.id)
  const initialTopic = coord.conflict?.local.topic ?? coord.retainedDraft?.topic ?? run.topic
  const [topic, setTopic] = useState(initialTopic)
  const [acting, setActing] = useState(false)
  const [localEditSequence, setLocalEditSequence] = useState(0)
  const localEditSeqRef = useRef(0)

  const queue = useRunSaveQueue(run.id)
  const shots = useShotEdits(run.id, queue)

  const running = run.status === 'running'

  const bumpLocalEditSeq = useCallback(() => {
    const next = localEditSeqRef.current + 1
    localEditSeqRef.current = next
    setLocalEditSequence(next)
    return next
  }, [])

  // Restore retained local edits if returning to a run whose autosave is still pending/failed/conflicted.
  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    const retained = entry.conflict?.local ?? entry.retainedDraft
    if (!retained) return
    setTopic(retained.topic)
    const current = useStore.getState().wfRun
    if (
      current?.id === run.id
      && (current.topic !== retained.topic || current.workflow !== retained.workflow)
    ) {
      setRun({ ...current, topic: retained.topic, workflow: retained.workflow })
    }
  }, [run.id, setRun])

  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    if (!running && !entry.conflict && !entry.retainedDraft) {
      setTopic(run.topic)
    }
  }, [run.id, run.topic, running])

  useEffect(() => {
    const entry = getRunCoordinator(run.id)
    if (!queue.hasPending() && !entry.conflict && !entry.retainedDraft) {
      if (run.editor_revision) entry.acknowledgedRevision = run.editor_revision
      entry.baseSnapshot = { topic: run.topic, workflow: run.workflow }
    } else if (!entry.acknowledgedRevision && run.editor_revision) {
      entry.acknowledgedRevision = run.editor_revision
    }
  }, [run.editor_revision, run.id, run.topic, run.workflow, queue])

  const save = useCallback((next: Partial<Pick<WfRun, 'topic' | 'workflow'>>) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const entry = getRunCoordinator(run.id)
    const merged: WfRun = { ...current, ...next }
    if (next.workflow) {
      for (const s of current.workflow.steps) {
        if (!merged.workflow.steps.some(step => step.id === s.id)) {
          shots.clearStepEdits(s.id)
        }
      }
    }
    bumpLocalEditSeq()

    if (!entry.baseSnapshot && !entry.retainedDraft && !entry.conflict) {
      entry.baseSnapshot = { topic: current.topic, workflow: current.workflow }
    }
    entry.retainedDraft = { topic: merged.topic, workflow: merged.workflow }

    if (entry.conflict) {
      entry.conflict = { ...entry.conflict, local: { topic: merged.topic, workflow: merged.workflow } }
      entry.status = 'conflict'
      notifyCoordinator(entry)
      setRun(merged)
      return
    }

    queue.setStatus('pending')
    const writeConfig = async () => {
      const liveEntry = getRunCoordinator(run.id)
      if (liveEntry.conflict) return
      liveEntry.status = 'saving'
      notifyCoordinator(liveEntry)
      const { run: saved } = await api.wf.update(run.id, {
        topic: merged.topic,
        workflow: toWorkflowDraftWire(merged.workflow),
        if_revision: liveEntry.acknowledgedRevision || undefined,
      }).catch(async error => {
        if (error instanceof ApiError && error.code === 'revision_conflict') {
          // Stop retrying the obsolete if_revision; fetch authoritative snapshot and hold local edits in conflict state.
          queue.remove('config')
          try {
            const { run: remote } = await api.wf.run(run.id)
            if (remote.editor_revision) liveEntry.acknowledgedRevision = remote.editor_revision
            liveEntry.conflict = {
              local: liveEntry.retainedDraft ?? { topic: merged.topic, workflow: merged.workflow },
              remote,
              base: liveEntry.baseSnapshot,
            }
            liveEntry.status = 'conflict'
            notifyCoordinator(liveEntry)
          } catch {
            liveEntry.status = 'error'
            notifyCoordinator(liveEntry)
          }
          throw error
        }
        liveEntry.status = 'error'
        notifyCoordinator(liveEntry)
        throw error
      })
      // Always advance the acknowledged revision even if a newer local edit was queued in flight.
      if (saved.editor_revision) {
        liveEntry.acknowledgedRevision = saved.editor_revision
      }
      liveEntry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      const isLatestLocal = !liveEntry.retainedDraft
        || (liveEntry.retainedDraft.workflow === merged.workflow && liveEntry.retainedDraft.topic === merged.topic)
      if (isLatestLocal) {
        liveEntry.retainedDraft = undefined
        liveEntry.status = 'saved'
      }
      notifyCoordinator(liveEntry)

      const latest = useStore.getState().wfRun
      if (latest?.id !== run.id || latest.workflow !== merged.workflow || latest.topic !== merged.topic) return
      const states = { ...saved.step_states }
      for (const step of saved.workflow.steps) {
        if (shots.hasStepEdits(step.id)) {
          states[step.id] = latest.step_states[step.id]
        }
      }
      setRun({ ...saved, step_states: states })
    }
    queue.enqueue('config', writeConfig)
    setRun(merged)
    queue.schedule()
  }, [bumpLocalEditSeq, queue, run.id, setRun, shots])

  const resolveConflict = useCallback(async (mode: 'rebase' | 'overwrite' | 'discard') => {
    const entry = getRunCoordinator(run.id)
    const activeConflict = entry.conflict
    if (!activeConflict) return

    if (mode === 'discard') {
      const remote = activeConflict.remote
      entry.conflict = null
      entry.retainedDraft = undefined
      if (remote.editor_revision) entry.acknowledgedRevision = remote.editor_revision
      entry.baseSnapshot = { topic: remote.topic, workflow: remote.workflow }
      entry.status = 'saved'
      queue.remove('config')
      notifyCoordinator(entry)
      bumpLocalEditSeq()
      setTopic(remote.topic)
      if (useStore.getState().wfRun?.id === run.id) setRun(remote)
      return
    }

    setActing(true)
    try {
      const candidate = mode === 'rebase'
        ? rebaseRunEdits(activeConflict.base, activeConflict.local, activeConflict.remote)
        : activeConflict.local
      const { run: saved } = await api.wf.update(run.id, {
        topic: candidate.topic,
        workflow: toWorkflowDraftWire(candidate.workflow),
        if_revision: activeConflict.remote.editor_revision || undefined,
      })
      entry.conflict = null
      entry.retainedDraft = undefined
      if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
      entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      entry.status = 'saved'
      queue.remove('config')
      notifyCoordinator(entry)
      bumpLocalEditSeq()
      if (useStore.getState().wfRun?.id === run.id) {
        setTopic(saved.topic)
        setRun(saved)
      }
      await loadWf()
      toast(C.toast.saved, 'ok')
    } catch (error) {
      if (error instanceof ApiError && error.code === 'revision_conflict') {
        try {
          const { run: remote } = await api.wf.run(run.id)
          if (remote.editor_revision) entry.acknowledgedRevision = remote.editor_revision
          entry.conflict = { ...activeConflict, remote }
          entry.status = 'conflict'
          notifyCoordinator(entry)
        } catch { /* keep existing conflict state */ }
      }
      toast(errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
    } finally {
      setActing(false)
    }
  }, [bumpLocalEditSeq, loadWf, queue, run.id, setRun, toast])

  const updateWorkflow = useCallback((updater: WorkflowUpdate) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const nextWorkflow = updater(current.workflow)
    if (nextWorkflow === current.workflow) return
    save({ workflow: nextWorkflow })
  }, [run.id, save])

  const updateStep = useCallback((id: string, updater: StepUpdate) => {
    updateWorkflow(wf => {
      let changed = false
      const steps = wf.steps.map(step => {
        if (step.id !== id) return step
        const next = updater(step)
        if (next !== step) changed = true
        return next
      })
      return changed ? { ...wf, steps } : wf
    })
  }, [updateWorkflow])

  const updateTopic = useCallback((value: string) => {
    setTopic(value)
    save({ topic: value })
  }, [save])

  const act: RunAction = useCallback(async (fn, msg) => {
    setActing(true)
    try {
      if (!running && !(await queue.flush())) return
      const r = await fn()
      const entry = getRunCoordinator(run.id)
      if (r.run.editor_revision) entry.acknowledgedRevision = r.run.editor_revision
      entry.baseSnapshot = { topic: r.run.topic, workflow: r.run.workflow }
      if (useStore.getState().wfRun?.id === run.id) setRun(r.run)
      await loadWf()
      if (msg) toast(msg, 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '操作失败', 'err')
    } finally {
      setActing(false)
    }
  }, [loadWf, queue, run.id, running, setRun, toast])

  const remove = useCallback((id: string) => {
    updateWorkflow(wf => removeNode(wf, id, data.step_catalog))
    if (selection.selected === id) selection.select('')
  }, [data.step_catalog, selection, updateWorkflow])

  const addStep = useCallback((type: WfStep['type']) => {
    const catalogItem = data.step_catalog.find(c => c.type === type)
    if (!catalogItem) return
    let createdId = ''
    updateWorkflow(wf => {
      const step = newNode(catalogItem, wf.steps)
      createdId = step.id
      return { ...wf, steps: [...wf.steps, step] }
    })
    if (createdId) selection.select(createdId)
  }, [data.step_catalog, selection, updateWorkflow])

  const moveStep = useCallback((idx: number, delta: number) => {
    updateWorkflow(wf => {
      const j = idx + delta
      if (j < 0 || j >= wf.steps.length) return wf
      const next = [...wf.steps]
      ;[next[idx], next[j]] = [next[j], next[idx]]
      return { ...wf, steps: next }
    })
  }, [updateWorkflow])

  const applyAgent: AgentBinding['apply'] = useCallback(async (next, revision) => {
    setActing(true)
    try {
      const entry = getRunCoordinator(run.id)
      const saved = (await api.wf.update(run.id, {
        topic: next.topic,
        workflow: toWorkflowDraftWire(next.workflow),
        if_revision: revision ?? entry.acknowledgedRevision ?? undefined,
      })).run
      if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
      entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      entry.retainedDraft = undefined
      entry.conflict = null
      entry.status = 'saved'
      notifyCoordinator(entry)
      const committedEditor = { topic: saved.topic, workflow: saved.workflow }
      if (useStore.getState().wfRun?.id === run.id) {
        setTopic(saved.topic)
        setRun(saved)
      }
      await loadWf()
      return {
        editor: committedEditor,
        token: {
          editorRevision: saved.editor_revision,
          localEditSequence: localEditSeqRef.current,
          fingerprint: snapshotFingerprint(committedEditor),
        },
      }
    } finally {
      setActing(false)
    }
  }, [loadWf, run.id, setRun])

  const refreshAgent = useCallback(async () => {
    const entry = getRunCoordinator(run.id)
    if (queue.hasPending() || entry.conflict) return
    const latest = useStore.getState().wfRun
    const saved = (await api.wf.run(run.id)).run
    if (useStore.getState().wfRun === latest && latest?.id === run.id && !queue.hasPending() && !entry.conflict) {
      if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
      entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
      setTopic(saved.topic)
      setRun(saved)
      return { topic: saved.topic, workflow: saved.workflow }
    }
  }, [queue, run.id, setRun])

  const runAgent: AgentBinding['run'] = useCallback(action => {
    void act(() => {
      const rev = getRunCoordinator(run.id).acknowledgedRevision || undefined
      if (action.step_id) return api.wf.retry(run.id, action.step_id, action.single_step, rev)
      if (run.status === 'paused') return api.wf.resume(run.id, rev)
      return api.wf.start(run.id, undefined, false, rev)
    })
  }, [act, run.id, run.status])

  const getRevision = useCallback(() => getRunCoordinator(run.id).acknowledgedRevision || undefined, [run.id])
  const getEditorToken = useCallback(() => {
    const current = useStore.getState().wfRun
    const editor = current?.id === run.id
      ? { topic: current.topic, workflow: current.workflow }
      : { topic, workflow: run.workflow }
    return {
      editorRevision: getRunCoordinator(run.id).acknowledgedRevision ?? run.editor_revision,
      localEditSequence: localEditSeqRef.current,
      fingerprint: snapshotFingerprint(editor),
    }
  }, [run.editor_revision, run.id, run.workflow, topic])

  const currentRevision = coord.acknowledgedRevision ?? run.editor_revision

  const agentBinding: AgentBinding = {
    editor: { workflow: run.workflow, topic },
    editorRevision: currentRevision,
    localEditSequence,
    runId: run.id,
    status: run.status,
    locked: acting,
    beforeSend: queue.flush,
    apply: applyAgent,
    refresh: refreshAgent,
    getEditorToken,
    openRun,
    carriedChat,
    run: runAgent,
    onShotUpdate: shots.receiveOutput,
  }

  const outputEditor: OutputEditor = {
    change: shots.editOutput,
    flush: queue.flush,
    receive: shots.receiveOutput,
    flashes: shots.flashes,
    clearFlash: shots.clearFlash,
    selectShot: selection.selectShot,
    conflicts: shots.conflicts,
    resolveConflict: shots.resolveConflict,
  }

  return {
    data,
    topic,
    updateTopic,
    acting,
    running,
    queue,
    conflict: coord.conflict,
    resolveConflict,
    act,
    updateWorkflow,
    updateStep,
    remove,
    addStep,
    moveStep,
    agentBinding,
    outputEditor,
    getRevision,
  }
}
