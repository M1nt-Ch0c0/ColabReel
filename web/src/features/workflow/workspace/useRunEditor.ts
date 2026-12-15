import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { WfRun, WfStep } from '../../../api/types'
import { useStore } from '../../../store/store'
import type { AgentBinding } from '../WorkflowAgent'
import type { RunAction } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import { useRunSaveQueue } from './useRunSaveQueue'
import { useShotEdits } from './useShotEdits'
import type { CarriedChat, OutputEditor, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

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

  const [topic, setTopic] = useState(run.topic)
  const [acting, setActing] = useState(false)
  const [localEditSequence, setLocalEditSequence] = useState(0)

  const queue = useRunSaveQueue(run.id)
  const shots = useShotEdits(run.id, queue)
  const acknowledgedRevisionRef = useRef<string | undefined>(run.editor_revision)

  const running = run.status === 'running'

  useEffect(() => {
    if (!running) setTopic(run.topic)
  }, [run.topic]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (run.editor_revision && !queue.hasPending()) {
      acknowledgedRevisionRef.current = run.editor_revision
    }
  }, [run.editor_revision, queue])

  const save = useCallback((next: Partial<Pick<WfRun, 'topic' | 'workflow'>>) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const merged: WfRun = { ...current, ...next }
    if (next.workflow) {
      for (const s of current.workflow.steps) {
        if (!merged.workflow.steps.some(step => step.id === s.id)) {
          shots.clearStepEdits(s.id)
        }
      }
    }
    setLocalEditSequence(v => v + 1)
    queue.setStatus('pending')
    queue.enqueue('config', async () => {
      queue.setStatus('saving')
      const { run: saved } = await api.wf.update(run.id, {
        topic: merged.topic,
        workflow: merged.workflow,
        if_revision: acknowledgedRevisionRef.current || undefined,
      }).catch(error => {
        queue.setStatus('error')
        throw error
      })
      // Always advance the acknowledged revision even if a newer local edit was queued in flight.
      if (saved.editor_revision) {
        acknowledgedRevisionRef.current = saved.editor_revision
      }
      const latest = useStore.getState().wfRun
      if (latest?.id !== run.id || latest.workflow !== merged.workflow || latest.topic !== merged.topic) return
      const states = { ...saved.step_states }
      for (const step of saved.workflow.steps) {
        if (shots.hasStepEdits(step.id)) {
          states[step.id] = latest.step_states[step.id]
        }
      }
      setRun({ ...saved, step_states: states })
      queue.setStatus('saved')
    })
    setRun(merged)
    queue.schedule()
  }, [queue, run.id, setRun, shots])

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
      if (r.run.editor_revision) acknowledgedRevisionRef.current = r.run.editor_revision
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
      const saved = (await api.wf.update(run.id, { ...next, if_revision: revision ?? acknowledgedRevisionRef.current ?? undefined })).run
      if (saved.editor_revision) acknowledgedRevisionRef.current = saved.editor_revision
      if (useStore.getState().wfRun?.id === run.id) {
        setTopic(saved.topic)
        setRun(saved)
      }
      await loadWf()
      return { topic: saved.topic, workflow: saved.workflow }
    } finally {
      setActing(false)
    }
  }, [loadWf, run.id, setRun])

  const refreshAgent = useCallback(async () => {
    if (queue.hasPending()) return
    const latest = useStore.getState().wfRun
    const saved = (await api.wf.run(run.id)).run
    if (useStore.getState().wfRun === latest && latest?.id === run.id && !queue.hasPending()) {
      if (saved.editor_revision) acknowledgedRevisionRef.current = saved.editor_revision
      setTopic(saved.topic)
      setRun(saved)
      return { topic: saved.topic, workflow: saved.workflow }
    }
  }, [queue, run.id, setRun])

  const runAgent: AgentBinding['run'] = useCallback(action => {
    void act(() => {
      const rev = acknowledgedRevisionRef.current || undefined
      if (action.step_id) return api.wf.retry(run.id, action.step_id, action.single_step, rev)
      if (run.status === 'paused') return api.wf.resume(run.id, rev)
      return api.wf.start(run.id, undefined, false, rev)
    })
  }, [act, run.id, run.status])

  const currentRevision = acknowledgedRevisionRef.current ?? run.editor_revision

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
  }

  const getRevision = useCallback(() => acknowledgedRevisionRef.current || undefined, [])

  return {
    data,
    topic,
    updateTopic,
    acting,
    running,
    queue,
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
