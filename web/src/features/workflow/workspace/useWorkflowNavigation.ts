import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { WfDef } from '../../../api/types'
import { useStore } from '../../../store/store'
import { useWorkflowSelection } from '../WorkflowBoard'
import { workflowLink } from './workflowNavigation'
import type { CarriedChat } from './workflowTypes'

export function useWorkflowNavigation() {
  const run = useStore(s => s.wfRun)
  const loadWf = useStore(s => s.loadWf)
  const setRun = useStore(s => s.setWfRun)
  const toast = useStore(s => s.toast)

  const [draft, setDraft] = useState<WfDef | null>(null)
  const [library, setLibrary] = useState(false)
  const [carriedChat, setCarriedChat] = useState<(CarriedChat & { runId: string }) | null>(null)
  const selection = useWorkflowSelection()
  const opened = useRef(0)

  const openTpl = useCallback((d: WfDef, withAgent = false) => {
    opened.current++
    selection.select('')
    selection.setAgentOpen(withAgent)
    setCarriedChat(null)
    setRun(null)
    setDraft(d)
    setLibrary(false)
    workflowLink()
  }, [selection, setRun])

  const openRun = useCallback(async (id: string, handoff?: CarriedChat) => {
    const version = ++opened.current
    try {
      const r = await api.wf.run(id)
      if (opened.current === version) {
        const params = new URLSearchParams(location.search)
        const idToSelect = params.get('workflow') === id ? params.get('node') || '' : ''
        const selectedId = r.run.workflow.steps.some(s => s.id === idToSelect) ? idToSelect : ''
        selection.select(selectedId)
        setCarriedChat(handoff ? { runId: r.run.id, ...handoff } : null)
        setDraft(null)
        setRun(r.run)
        setLibrary(false)
        workflowLink(r.run.id, selectedId)
      }
    } catch (e) {
      toast(e instanceof Error ? e.message : '打开记录失败', 'err')
    }
  }, [selection, setRun, toast])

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
    draft,
    library,
    setLibrary,
    carriedChat,
    selection,
    draftKey: opened.current,
    openTpl,
    openRun,
  }
}
