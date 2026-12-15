import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { WfDef, WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { useWorkflowSelection } from '../WorkflowBoard'
import { flushRunSaves } from './useRunSaveQueue'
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
  const opened = useRef(0)

  const openTpl = useCallback(async (d: WfDef, withAgent = false) => {
    const version = ++opened.current
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId)
    if (opened.current !== version) return
    selection.select('')
    selection.setAgentOpen(withAgent)
    setCarriedChat(null)
    setRun(null)
    setDraftState({ tpl: d, gen: version })
    setLibrary(false)
    workflowLink()
  }, [selection, setRun])

  const openRun = useCallback(async (id: string, handoff?: CarriedChat) => {
    const version = ++opened.current
    const prevRunId = useStore.getState().wfRun?.id
    if (prevRunId) await flushRunSaves(prevRunId)
    if (opened.current !== version) return
    try {
      const r = await api.wf.run(id)
      if (opened.current === version) {
        const params = new URLSearchParams(location.search)
        const idToSelect = params.get('workflow') === id ? params.get('node') || '' : ''
        const selectedId = r.run.workflow.steps.some(s => s.id === idToSelect) ? idToSelect : ''
        selection.select(selectedId)
        setCarriedChat(handoff ? { runId: r.run.id, ...handoff } : null)
        setDraftState(null)
        setRun(r.run)
        setLibrary(false)
        workflowLink(r.run.id, selectedId)
      }
    } catch (e) {
      if (opened.current === version) {
        toast(e instanceof Error ? e.message : '打开记录失败', 'err')
      }
    }
  }, [selection, setRun, toast])

  const commitDraftRun = useCallback((gen: number, nextRun: WfRun): boolean => {
    if (opened.current !== gen) return false
    opened.current++
    setDraftState(null)
    setRun(nextRun)
    setLibrary(false)
    workflowLink(nextRun.id, '')
    return true
  }, [setRun])

  useEffect(() => {
    const version = opened.current
    void loadWf().then(() => {
      const state = useStore.getState()
      const id = new URLSearchParams(location.search).get('workflow')
        || state.status?.workflow_active?.id
        || state.wfData?.runs[0]?.id
      if (id && !state.wfRun && opened.current === version) void openRun(id)
    })
    return () => { opened.current++ }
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
    draftKey: draftState?.gen ?? opened.current,
    draftGen: draftState?.gen ?? opened.current,
    library,
    setLibrary,
    carriedChat,
    selection,
    openTpl,
    openRun,
    commitDraftRun,
  }
}
