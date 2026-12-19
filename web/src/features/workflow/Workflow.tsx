import { ChevronDown } from 'lucide-react'
import { useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import { DraftCanvas } from './workspace/DraftCanvas'
import { RunCanvas } from './workspace/RunCanvas'
import { useWorkflowNavigation } from './workspace/useWorkflowNavigation'
import { WorkflowSidebar } from './workspace/WorkflowSidebar'
import { WorkflowStart } from './workspace/WorkflowStart'
import './workbench.css'

export function WorkflowWorkspace() {
  const data = useStore(s => s.wfData)
  const run = useStore(s => s.wfRun)
  const nav = useWorkflowNavigation()


  return (
    <div className="wf" data-library-open={nav.library}>
      <button
        className="wf-mobile-library btn sm ghost"
        aria-expanded={nav.library}
        onClick={() => nav.setLibrary(!nav.library)}
      >
        <ChevronDown size={13} />
        {C.board.library}
      </button>
      <WorkflowSidebar
        draft={nav.draft?.workflow ?? null}
        agentOpen={nav.selection.agentOpen}
        onToggleAgent={() => {
          nav.selection.setAgentOpen(!nav.selection.agentOpen)
          nav.setLibrary(false)
        }}
        onOpen={nav.openTpl}
        openRun={nav.openRun}
      />
      <div className="wf-main" key={run?.id ?? nav.draft?.draftId ?? 'start'}>
        {!data || nav.loadingInitialRun ? (
          <div className="empty"><span className="spinner" /></div>
        ) : run ? (
          <RunCanvas run={run} selection={nav.selection} />
        ) : nav.draft ? (
          <DraftCanvas draft={nav.draft} selection={nav.selection} />
        ) : (
          <WorkflowStart builtin={data.builtin} onOpen={nav.openTpl} />
        )}
      </div>
    </div>
  )
}
