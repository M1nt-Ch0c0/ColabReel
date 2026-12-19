import { useCallback } from 'react'
import type { WfStep } from '../../../api/types'
import { useStore, type WfDraftState } from '../../../store/store'
import { newNode, removeNode } from '../workflowGraph'
import { draftCommands } from './draftCommands'
import type { Selection, StepUpdate } from './workflowTypes'

export function useDraftWorkflow(draft: WfDraftState, selection: Selection) {
  const data = useStore(s => s.wfData)!
  const { binding: agentBinding, start, updateWorkflow, setTopic, setInlineDirty, local } = draftCommands(draft)
  const updateStep = useCallback((id: string, updater: StepUpdate) => {
    updateWorkflow(prev => {
      let changed = false
      const steps = prev.steps.map(step => {
        if (step.id !== id) return step
        const next = updater(step)
        if (next !== step) changed = true
        return next
      })
      return changed ? { ...prev, steps } : prev
    })
  }, [updateWorkflow])

  const remove = useCallback((id: string) => {
    updateWorkflow(prev => removeNode(prev, id, data.step_catalog))
    if (selection.selected === id) selection.select('')
  }, [data.step_catalog, selection, updateWorkflow])

  const addStep = useCallback((type: WfStep['type']) => {
    const catalogItem = data.step_catalog.find(c => c.type === type)
    if (!catalogItem) return
    let createdId = ''
    updateWorkflow(prev => {
      const step = newNode(catalogItem, prev.steps)
      createdId = step.id
      return { ...prev, steps: [...prev.steps, step] }
    })
    if (createdId) selection.select(createdId)
  }, [data.step_catalog, selection, updateWorkflow])

  const moveStep = useCallback((idx: number, delta: number) => {
    updateWorkflow(prev => {
      const j = idx + delta
      if (j < 0 || j >= prev.steps.length) return prev
      const next = [...prev.steps]
      ;[next[idx], next[j]] = [next[j], next[idx]]
      return { ...prev, steps: next }
    })
  }, [updateWorkflow])

  return {
    data, wf: draft.workflow, topic: draft.topic, pending: draft.pending, starting: !!draft.pending,
    setTopic, local, setInlineDirty, updateWorkflow, updateStep, remove, addStep, moveStep, start, agentBinding,
  }
}
