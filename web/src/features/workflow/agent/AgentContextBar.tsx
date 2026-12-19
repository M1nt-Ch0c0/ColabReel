import { ArrowUpRight, ChevronRight, Link2, RotateCcw, Unlink, Workflow, X } from 'lucide-react'
import type { AgentSession, SessionTarget, WfStep } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import type { AgentBinding, Exchange } from './agentTypes'
import {
  findLatestDraftSnapshot,
  resolveTargetBarState,
  resolveTargetLabel,
} from './sessionTarget'

interface AgentContextBarProps {
  binding: AgentBinding
  stageTarget: SessionTarget
  activeSession: AgentSession | null
  sessionTarget: SessionTarget
  exchanges: readonly Exchange[]
  detachedFromRun?: boolean
  step?: WfStep
  selectedShot?: { id: string; n: number }
  autoConfirmEnabled: boolean
  rebindingTarget: boolean
  onClearSelection: () => void
  onOpenSettings: () => void
  onGoToTarget: (target: SessionTarget) => void
  onRebindToCurrentPage: () => void
}

export function AgentContextBar({
  binding, stageTarget, activeSession, sessionTarget, exchanges, detachedFromRun,
  step, selectedShot, autoConfirmEnabled, rebindingTarget,
  onClearSelection, onOpenSettings, onGoToTarget, onRebindToCurrentPage,
}: AgentContextBarProps) {
  const chat = C.agent
  const wfRuns = useStore(s => s.wfData?.runs)
  const wfDraft = useStore(s => s.wfDraft)

  const hasMessages = (activeSession?.message_count ?? 0) > 0 || exchanges.length > 0
  const wasDetached = !!detachedFromRun
    || exchanges.some(row => row.target?.kind === 'workflow_run' || row.target?.kind === 'workflow_draft')
  const draftId = sessionTarget.kind === 'workflow_draft' ? sessionTarget.draft_id : null
  const hasDraftSnapshot = !!draftId && !!findLatestDraftSnapshot(exchanges, draftId)
  const barState = resolveTargetBarState({
    sessionTarget,
    stageTarget,
    hasMessages,
    wasDetached,
    wfDraft,
    hasDraftSnapshot,
  })

  if (barState.kind === 'mismatch') {
    const label = resolveTargetLabel(barState.target, {
      session: activeSession,
      wfRuns,
      wfDraft,
      binding,
      exchanges,
    }, { withWorkflowPrefix: barState.target.kind === 'workflow_run' || barState.target.kind === 'workflow_draft' })
    const isUserTitle = barState.target.kind === 'workflow_run' || barState.target.kind === 'workflow_draft'
    const showNavigate = !barState.draftNeedsRestore || barState.canRestoreDraft
    return (
      <div className="agent-context" data-target-state="mismatch" aria-label={chat.context.aria}>
        <Workflow size={14} />
        <span className="agent-target-label">
          <span>{chat.context.targetPrefix}</span>
          <b data-user-content={isUserTitle ? '' : undefined}>{label}</b>
        </span>
        <span className="grow" />
        <div className="agent-target-actions">
          {showNavigate && (
            <button
              type="button"
              className="agent-target-btn primary"
              disabled={rebindingTarget}
              onClick={() => onGoToTarget(barState.target)}
            >
              {barState.draftNeedsRestore ? <RotateCcw size={12} /> : <ArrowUpRight size={12} />}
              {barState.draftNeedsRestore ? chat.context.restoreDraft : chat.context.goToTarget}
            </button>
          )}
          {barState.canRebind && (
            <button
              type="button"
              className="agent-target-btn"
              disabled={rebindingTarget}
              onClick={onRebindToCurrentPage}
            >
              <Link2 size={12} />
              {rebindingTarget ? chat.context.rebinding : chat.context.rebindCurrent}
            </button>
          )}
        </div>
        {autoConfirmEnabled && (
          <button type="button" className="tag ok agent-auto-badge" onClick={onOpenSettings}>
            {C.settings.autoConfirm.enabledBadge}
          </button>
        )}
      </div>
    )
  }

  if (barState.kind === 'detached') {
    const label = barState.reason === 'unbound' ? chat.context.unboundHint : chat.context.detached
    return (
      <div className="agent-context" data-target-state="detached" data-detach-reason={barState.reason} aria-label={chat.context.aria}>
        <Unlink size={14} />
        <span className="agent-target-label">
          <b>{label}</b>
        </span>
        <span className="grow" />
        {barState.canBind && (
          <div className="agent-target-actions">
            <button
              type="button"
              className="agent-target-btn primary"
              disabled={rebindingTarget}
              onClick={onRebindToCurrentPage}
            >
              <Link2 size={12} />
              {rebindingTarget ? chat.context.rebinding : chat.context.bindCurrent}
            </button>
          </div>
        )}
        {autoConfirmEnabled && (
          <button type="button" className="tag ok agent-auto-badge" onClick={onOpenSettings}>
            {C.settings.autoConfirm.enabledBadge}
          </button>
        )}
      </div>
    )
  }

  return (
    <div className="agent-context" data-target-state={barState.kind} aria-label={chat.context.aria}>
      <Workflow size={14} />
      <span data-user-content="">{binding.editor.workflow.name}</span>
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
      <span className="grow" />
      {autoConfirmEnabled && (
        <button type="button" className="tag ok agent-auto-badge" onClick={onOpenSettings}>
          {C.settings.autoConfirm.enabledBadge}
        </button>
      )}
    </div>
  )
}
