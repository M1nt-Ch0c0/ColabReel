import { ChevronDown } from 'lucide-react'
import { useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import { DraftCanvas } from './workspace/DraftCanvas'
import { RunCanvas } from './workspace/RunCanvas'
import { useWorkflowNavigation } from './workspace/useWorkflowNavigation'
import { useWorkflowRunPolling } from './workspace/useWorkflowRunPolling'
import { WorkflowSidebar } from './workspace/WorkflowSidebar'
import { WorkflowStart } from './workspace/WorkflowStart'
import './workbench.css'

export function WorkflowWorkspace() {
  const data = useStore(s => s.wfData)
  const run = useStore(s => s.wfRun)
  const nav = useWorkflowNavigation()

  useWorkflowRunPolling(run?.id, run?.status)

  return (
    <div className="wf" data-library-open={nav.library}>
      <button
        className="wf-mobile-library btn sm ghost"
        aria-expanded={nav.library}
        onClick={() => nav.setLibrary(value => !value)}
      >
        <ChevronDown size={13} />
        {C.board.library}
      </button>
      <WorkflowSidebar
        draft={nav.draft}
        agentOpen={nav.selection.agentOpen}
        onToggleAgent={() => {
          nav.selection.setAgentOpen(!nav.selection.agentOpen)
          nav.setLibrary(false)
        }}
        onOpen={nav.openTpl}
        openRun={nav.openRun}
      />
      <div className="wf-main" key={run?.id ?? nav.draft?.id ?? 'start'}>
        {!data || nav.loadingInitialRun ? (
          <div className="empty"><span className="spinner" /></div>
        ) : run ? (
          <RunCanvas
            key={run.id}
            run={run}
            openRun={nav.openRun}
            selection={nav.selection}
            carriedChat={nav.carriedChat?.runId === run.id ? nav.carriedChat : null}
            consumePendingAction={nav.consumePendingAction}
            clearCarriedChat={nav.clearCarriedChat}
          />
        ) : nav.draft ? (
          <DraftCanvas
            key={nav.draftKey}
            tpl={nav.draft}
            draftGen={nav.draftGen}
            initialDraftId={nav.draftId}
            pendingAction={nav.pendingAction}
            consumePendingAction={nav.consumePendingAction}
            isNavGenCurrent={nav.isNavGenCurrent}
            getExplicitNavSeq={nav.getExplicitNavSeq}
            openRun={nav.openRun}
            commitDraftRun={nav.commitDraftRun}
            selection={nav.selection}
          />
        ) : (
          <WorkflowStart
            builtin={data.builtin}
            navGen={nav.navGen}
            isNavGenCurrent={nav.isNavGenCurrent}
            getExplicitNavSeq={nav.getExplicitNavSeq}
            onOpen={nav.openTpl}
            openRun={nav.openRun}
            selection={nav.selection}
          />
        )}
      </div>
    </div>
  )
}
