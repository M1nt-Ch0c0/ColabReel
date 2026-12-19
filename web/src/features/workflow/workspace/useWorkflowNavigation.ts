import { useEffect } from 'react'
import type { WfDef } from '../../../api/types'
import { useStore } from '../../../store/store'
import { useWorkflowSelection } from '../WorkflowBoard'
import { getNavigation, leaveWorkflow, openDraft, openRun, useWorkflowView } from './workflowCommands'
import { workflowLink } from './workflowNavigation'

// Bootstrapping and polling live with the app, outside the animated canvas.
export function useWorkflowSession() {
  const workspace = useStore(s => s.workspace)
  const loadWf = useStore(s => s.loadWf)
  useEffect(() => {
    if (workspace !== 'workflow') return
    const seq = getNavigation()
    let disposed = false
    const state = useStore.getState()
    if (!state.wfRun && !state.wfDraft) useWorkflowView.setState({ opening: true })
    void loadWf().then(async () => {
      if (disposed || seq !== getNavigation()) return
      const store = useStore.getState()
      if (store.wfDraft || store.wfRun || store.workspace !== 'workflow') return
      const id = new URLSearchParams(location.search).get('workflow')
        || store.status?.workflow_active?.id || store.wfData?.runs[0]?.id
      if (id) await openRun(id, { auto: true })
    }).finally(() => {
      if (!disposed && seq === getNavigation()) useWorkflowView.setState({ opening: false })
    })
    return () => {
      disposed = true
      if (useStore.getState().workspace !== 'workflow') leaveWorkflow()
    }
  }, [workspace, loadWf])
}

export function useWorkflowNavigation() {
  const run = useStore(s => s.wfRun)
  const draft = useStore(s => s.wfDraft)
  const opening = useWorkflowView(s => s.opening)
  const library = useWorkflowView(s => s.library)
  const selection = useWorkflowSelection()
  useEffect(() => {
    if (run && useStore.getState().workspace === 'workflow') {
      workflowLink(run.id, run.workflow.steps.some(s => s.id === selection.selected) ? selection.selected : '')
    }
  }, [run?.id, run?.workflow.steps, selection.selected]) // eslint-disable-line react-hooks/exhaustive-deps

  return {
    draft, loadingInitialRun: opening && !run && !draft, library, selection, openRun,
    setLibrary: (next: boolean) => useWorkflowView.setState({ library: next }),
    openTpl: (workflow: WfDef, withAgent = false) => { void openDraft(workflow, {}, withAgent) },
  }
}
