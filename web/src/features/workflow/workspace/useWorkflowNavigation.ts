import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import { normalizeWorkflowDef, normalizeWorkflowRun, type WfDef, type WfRun } from '../../../api/types'
import { requestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { useWorkflowSelection } from '../WorkflowBoard'
import { applyCoordinatorOverlays } from './useRunEditor'
import { flushRunSaves, getRunCoordinator, notifyCoordinator } from './useRunSaveQueue'
import { workflowLink } from './workflowNavigation'
import type { CarriedChat, OpenRunOptions, OpenTplOptions } from './workflowTypes'

export function useWorkflowNavigation() {
  const run = useStore(s => s.wfRun)
  const wfDraft = useStore(s => s.wfDraft)
  const loadWf = useStore(s => s.loadWf)
  const setRun = useStore(s => s.setWfRun)
  const setWfDraft = useStore(s => s.setWfDraft)
  const updateWfDraft = useStore(s => s.updateWfDraft)
  const toast = useStore(s => s.toast)

  const [draftGen, setDraftGen] = useState(0)
  const [library, setLibrary] = useState(false)
  const [loadingInitialRun, setLoadingInitialRun] = useState(() => {
    const state = useStore.getState()
    if (state.wfRun || state.wfDraft) return false
    if (new URLSearchParams(location.search).get('workflow') || state.status?.workflow_active?.id) return true
    return !state.wfData || state.wfData.runs.length > 0
  })
  const [carriedChat, setCarriedChat] = useState<(CarriedChat & { runId: string }) | null>(null)
  const selection = useWorkflowSelection()
  const requestSeq = useRef(0)
  const committedGen = useRef(0)
  const explicitNavSeq = useRef(0)
  const activeFetchRef = useRef<AbortController | null>(null)

  const isNavGenCurrent = useCallback((gen: number) => committedGen.current === gen, [])
  const getExplicitNavSeq = useCallback(() => explicitNavSeq.current, [])
  const clearCarriedChat = useCallback(() => { setCarriedChat(null) }, [])
  const consumePendingAction = useCallback(() => {
    updateWfDraft(prev => (prev?.pendingAction ? { ...prev, pendingAction: null } : prev))
    setCarriedChat(prev => (prev?.pendingAction ? { ...prev, pendingAction: null } : prev))
  }, [updateWfDraft])

  const openTpl = useCallback(async (d: WfDef, withAgent = false, opts?: OpenTplOptions) => {
    if (!opts?.draftId) explicitNavSeq.current++
    activeFetchRef.current?.abort()
    const req = ++requestSeq.current
    setLoadingInitialRun(false)
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId, { flushActiveInput: true })
    if (requestSeq.current !== req) return
    const gen = ++committedGen.current
    const normalized = normalizeWorkflowDef(d)
    const draftId = opts?.draftId || requestId()
    selection.select('')
    if (withAgent) selection.setAgentOpen(true)
    setCarriedChat(null)
    setRun(null)
    setDraftGen(gen)
    setWfDraft({
      draftId,
      workflow: normalized,
      topic: normalized.default_topic || '',
      pendingAction: opts?.pendingAction ?? null,
    })
    setLibrary(false)
    workflowLink()
  }, [selection, setRun, setWfDraft])

  const openRun = useCallback(async (id: string, handoff?: CarriedChat, opts?: OpenRunOptions) => {
    const isAuto = !!opts?.auto
    if (!isAuto) explicitNavSeq.current++
    const startExplicitSeq = explicitNavSeq.current
    activeFetchRef.current?.abort()
    const controller = new AbortController()
    activeFetchRef.current = controller
    const req = ++requestSeq.current
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId, { flushActiveInput: true })
    if (requestSeq.current !== req || controller.signal.aborted) return
    const beforeCoord = getRunCoordinator(id)
    const startEditGen = beforeCoord.editGeneration
    const startShotEditGen = beforeCoord.shotEditGeneration
    const startAckRev = beforeCoord.acknowledgedRevision
    try {
      const r = await api.wf.run(id, controller.signal)
      const fetchedRun = normalizeWorkflowRun(r.run)
      if (requestSeq.current === req && !controller.signal.aborted) {
        if (isAuto && (explicitNavSeq.current !== startExplicitSeq || (opts?.guard && !opts.guard()))) return
        committedGen.current++
        const liveCoord = getRunCoordinator(id)
        const currentStoreRun = useStore.getState().wfRun
        const sameRun = currentStoreRun?.id === id
        const mutatedDuringGet = liveCoord.editGeneration !== startEditGen
          || liveCoord.shotEditGeneration !== startShotEditGen
          || (!!startAckRev && liveCoord.acknowledgedRevision !== startAckRev)
        if (sameRun && mutatedDuringGet) {
          if (handoff) setCarriedChat({ runId: id, ...handoff })
          setWfDraft(null)
          setLibrary(false)
          return
        }
        if (
          liveCoord.conflict
          && !liveCoord.resolvingConflict
          && fetchedRun.editor_revision
          && fetchedRun.editor_revision !== liveCoord.conflict.remote.editor_revision
        ) {
          liveCoord.conflict = { ...liveCoord.conflict, remote: fetchedRun }
          liveCoord.acknowledgedRevision = fetchedRun.editor_revision
          notifyCoordinator(liveCoord)
        }
        let targetRun = fetchedRun
        if (
          !sameRun
          && !!startAckRev
          && liveCoord.acknowledgedRevision !== startAckRev
          && fetchedRun.editor_revision === startAckRev
          && liveCoord.baseSnapshot
          && !liveCoord.conflict
          && !liveCoord.retainedDraft
        ) {
          targetRun = {
            ...fetchedRun,
            topic: liveCoord.baseSnapshot.topic,
            workflow: normalizeWorkflowDef(liveCoord.baseSnapshot.workflow),
            editor_revision: liveCoord.acknowledgedRevision ?? fetchedRun.editor_revision,
          }
        }
        const committed = applyCoordinatorOverlays(targetRun, liveCoord)
        const params = new URLSearchParams(location.search)
        const idToSelect = params.get('workflow') === id ? params.get('node') || '' : ''
        const selectedId = committed.workflow.steps.some(s => s.id === idToSelect) ? idToSelect : ''
        selection.select(selectedId)
        setCarriedChat(handoff ? { runId: committed.id, ...handoff } : null)
        setWfDraft(null)
        setRun(committed)
        setLibrary(false)
        workflowLink(committed.id, selectedId)
      }
    } catch (e) {
      if (requestSeq.current === req && !controller.signal.aborted) {
        toast(e instanceof Error ? e.message : C.workspace.openRunFailed, 'err')
      }
    } finally {
      if (activeFetchRef.current === controller) activeFetchRef.current = null
    }
  }, [selection, setRun, setWfDraft, toast])

  const commitDraftRun = useCallback((gen: number, nextRun: WfRun): boolean => {
    if (committedGen.current !== gen) return false
    committedGen.current++
    requestSeq.current++
    activeFetchRef.current?.abort()
    const committed = applyCoordinatorOverlays(normalizeWorkflowRun(nextRun), getRunCoordinator(nextRun.id))
    setWfDraft(null)
    setRun(committed)
    setLibrary(false)
    workflowLink(committed.id, '')
    return true
  }, [setRun, setWfDraft])

  useEffect(() => {
    const req = requestSeq.current
    let alive = true
    void loadWf().then(async () => {
      const state = useStore.getState()
      const urlRunId = new URLSearchParams(location.search).get('workflow')
      const id = urlRunId
        || (!state.wfDraft ? (state.status?.workflow_active?.id || state.wfData?.runs[0]?.id) : undefined)
      if (id && !state.wfRun && requestSeq.current === req) {
        await openRun(id, undefined, { auto: true })
      }
    }).finally(() => {
      if (alive) setLoadingInitialRun(false)
    })
    return () => {
      alive = false
      activeFetchRef.current?.abort()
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
    draft: wfDraft?.workflow ?? null,
    draftId: wfDraft?.draftId,
    pendingAction: wfDraft?.pendingAction ?? null,
    consumePendingAction,
    draftKey: wfDraft?.draftId || String(draftGen),
    draftGen,
    navGen: committedGen.current,
    isNavGenCurrent,
    getExplicitNavSeq,
    loadingInitialRun,
    library,
    setLibrary,
    carriedChat,
    clearCarriedChat,
    selection,
    openTpl,
    openRun,
    commitDraftRun,
  }
}
