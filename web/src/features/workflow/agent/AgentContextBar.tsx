import { ChevronRight, Workflow, X } from 'lucide-react'
import type { WfStep } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import type { PreviewState } from './agentTypes'

interface AgentContextBarProps {
  workflowName: string
  step?: WfStep
  selectedShot?: { id: string; n: number }
  preview: PreviewState | null
  autoConfirmEnabled: boolean
  onClearSelection: () => void
  onOpenSettings: () => void
}

export function AgentContextBar({
  workflowName, step, selectedShot, preview, autoConfirmEnabled,
  onClearSelection, onOpenSettings,
}: AgentContextBarProps) {
  const chat = C.agent
  const wfRuns = useStore(s => s.wfData?.runs)
  const previewWorkspace = preview?.session.workspace ?? 'workflow'
  const previewWorkflowName = preview && previewWorkspace === 'workflow'
    ? (preview.session.workflow_name?.trim()
      || (preview.session.run_id ? wfRuns?.find(r => r.id === preview.session.run_id)?.workflow_name?.trim() : undefined)
      || null)
    : null
  return (
    <div className="agent-context" aria-label={chat.context.aria}>
      <Workflow size={14} />
      {preview ? (
        previewWorkspace === 'workflow' ? (
          <span>
            {chat.session.workspace.workflow}
            {' · '}
            {previewWorkflowName
              ? <span data-user-content="">{previewWorkflowName}</span>
              : chat.session.untitledWorkflow}
          </span>
        ) : (
          <span>{chat.session.workspace[previewWorkspace]}</span>
        )
      ) : (
        <>
          <span data-user-content="">{workflowName}</span>
          {step && (
            <>
              <ChevronRight size={12} />
              <b data-user-content="">{step.name.replace(/^\d+[.、]\s*/, '')}</b>
              {selectedShot && (
                <>
                  <ChevronRight size={12} />
                  <span>{chat.context.shot(selectedShot.n)}</span>
                </>
              )}
              <button type="button" className="iconbtn sm" aria-label={chat.context.clear} onClick={onClearSelection}>
                <X size={13} />
              </button>
            </>
          )}
        </>
      )}
      <span className="grow" />
      {autoConfirmEnabled && (
        <button type="button" className="tag ok agent-auto-badge" onClick={onOpenSettings}>
          {C.settings.autoConfirm.enabledBadge}
        </button>
      )}
    </div>
  )
}
