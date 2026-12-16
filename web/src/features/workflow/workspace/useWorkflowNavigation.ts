import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { WfDef, WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { useWorkflowSelection } from '../WorkflowBoard'
import { applyCoordinatorOverlays } from './useRunEditor'
import { flushRunSaves, getRunCoordinator, notifyCoordinator } from './useRunSaveQueue'
import { workflowLink } from './workflowNavigation'
import type { CarriedChat } from './workflowTypes'

export function useWorkflowNavigation() {
  const run = useStore(s => s.wfRun)
  const loadWf = useStore(s => s.loadWf)
  const setRun = useStore(s => s.setWfRun)
  const toast = useStore(s => s.toast)

  const [draftState, setDraftState] = useState<{ tpl: WfDef; gen: number } | null>(null)
  const [library, setLibrary] = useState(false)
  const [carriedChat, setCarriedChat] = useState<(CarriedChat & { runId: string }) | null>(null)
  const selection = useWorkflowSelection()
  const requestSeq = useRef(0)
  const committedGen = useRef(0)

  const openTpl = useCallback(async (d: WfDef, withAgent = false) => {
    const req = ++requestSeq.current
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId, { flushActiveInput: true })
    if (requestSeq.current !== req) return
    const gen = ++committedGen.current
    selection.select('')
    selection.setAgentOpen(withAgent)
    setCarriedChat(null)
    setRun(null)
    setDraftState({ tpl: d, gen })
    setLibrary(false)
    workflowLink()
  }, [selection, setRun])

  const openRun = useCallback(async (id: string, handoff?: CarriedChat) => {
    const req = ++requestSeq.current
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId, { flushActiveInput: true })
    if (requestSeq.current !== req) return
    const beforeCoord = getRunCoordinator(id)
    const startEditGen = beforeCoord.editGeneration
    const startShotEditGen = beforeCoord.shotEditGeneration
    const startAckRev = beforeCoord.acknowledgedRevision
    try {
      const r = await api.wf.run(id)
      if (requestSeq.current === req) {
        committedGen.current++
        const liveCoord = getRunCoordinator(id)
        const currentStoreRun = useStore.getState().wfRun
        const sameRun = currentStoreRun?.id === id
        const mutatedDuringGet = liveCoord.editGeneration !== startEditGen
          || liveCoord.shotEditGeneration !== startShotEditGen
          || (!!startAckRev && liveCoord.acknowledgedRevision !== startAckRev)
        if (sameRun && mutatedDuringGet) {
          if (handoff) setCarriedChat({ runId: id, ...handoff })
          setDraftState(null)
          setLibrary(false)
          return
        }
        if (
          liveCoord.conflict
          && !liveCoord.resolvingConflict
          && r.run.editor_revision
          && r.run.editor_revision !== liveCoord.conflict.remote.editor_revision
        ) {
          liveCoord.conflict = { ...liveCoord.conflict, remote: r.run }
          liveCoord.acknowledgedRevision = r.run.editor_revision
          notifyCoordinator(liveCoord)
        }
        let targetRun = r.run
        if (
          !sameRun
          && !!startAckRev
          && liveCoord.acknowledgedRevision !== startAckRev
          && r.run.editor_revision === startAckRev
          && liveCoord.baseSnapshot
          && !liveCoord.conflict
          && !liveCoord.retainedDraft
        ) {
          targetRun = {
            ...r.run,
            topic: liveCoord.baseSnapshot.topic,
            workflow: liveCoord.baseSnapshot.workflow,
            editor_revision: liveCoord.acknowledgedRevision ?? r.run.editor_revision,
          }
        }
        const committed = applyCoordinatorOverlays(targetRun, liveCoord)
        const params = new URLSearchParams(location.search)
        const idToSelect = params.get('workflow') === id ? params.get('node') || '' : ''
        const selectedId = committed.workflow.steps.some(s => s.id === idToSelect) ? idToSelect : ''
        selection.select(selectedId)
        setCarriedChat(handoff ? { runId: committed.id, ...handoff } : null)
        setDraftState(null)
        setRun(committed)
        setLibrary(false)
        workflowLink(committed.id, selectedId)
      }
    } catch (e) {
      if (requestSeq.current === req) {
        toast(e instanceof Error ? e.message : '打开记录失败', 'err')
      }
    }
  }, [selection, setRun, toast])

  const commitDraftRun = useCallback((gen: number, nextRun: WfRun): boolean => {
    if (committedGen.current !== gen) return false
    committedGen.current++
    requestSeq.current++
    const committed = applyCoordinatorOverlays(nextRun, getRunCoordinator(nextRun.id))
    setDraftState(null)
    setRun(committed)
    setLibrary(false)
    workflowLink(committed.id, '')
    return true
  }, [setRun])

  useEffect(() => {
    const req = requestSeq.current
    void loadWf().then(() => {
      const state = useStore.getState()
      const id = new URLSearchParams(location.search).get('workflow')
        || state.status?.workflow_active?.id
        || state.wfData?.runs[0]?.id
      if (id && !state.wfRun && requestSeq.current === req) void openRun(id)
    })
    return () => {
      requestSeq.current++
      committedGen.current++
    }
  }, [loadWf]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (run) {
      workflowLink(run.id, run.workflow.steps.some(s => s.id === selection.selected) ? selection.selected : '')
    }
  }, [run?.id, run?.workflow.steps, selection.selected]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => {
    if (useStore.getState().workspace !== 'workflow') workflowLink()
  }, [])

  return {
    draft: draftState?.tpl ?? null,
    draftKey: draftState?.gen ?? committedGen.current,
    draftGen: draftState?.gen ?? committedGen.current,
    library,
    setLibrary,
    carriedChat,
    selection,
    openTpl,
    openRun,
    commitDraftRun,
  }
}
