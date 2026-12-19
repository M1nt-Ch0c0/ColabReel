import { CheckCheck } from 'lucide-react'
import { useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { Proposal, RunShotUpdate, SessionTarget } from '../../api/types'
import { now } from '../../lib/util'
import { useStore } from '../../store/store'
import { AGENT_COPY as C, errorCopy } from './agentCopy'
import { doesProposalMatchStage } from './agent/sessionTarget'
import { publishProposalStatus, WorkflowProposal } from './ProposalCard'

interface ProposalGroupProps {
  proposals: readonly Proposal[]
  stageTarget?: SessionTarget
  disabled?: boolean
  animateEntry?: boolean
  beforeWrite?: (runId?: string) => Promise<boolean>
  onUpdate: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  onChange: (proposal: Proposal) => void
  onRegenerateComposer: (proposal: Proposal) => void
  onDismiss: (proposalId: string) => void
  onGoToTarget?: (target: SessionTarget) => void
}

const DEFAULT_VISIBLE = 2

export function ProposalGroup({
  proposals,
  stageTarget,
  disabled,
  animateEntry,
  beforeWrite,
  onUpdate,
  onChange,
  onRegenerateComposer,
  onDismiss,
  onGoToTarget,
}: ProposalGroupProps) {
  const toast = useStore(s => s.toast)
  const [expanded, setExpanded] = useState(false)
  const [applyingAll, setApplyingAll] = useState(false)

  if (!proposals.length) return null
  if (proposals.length === 1) {
    const proposal = proposals[0]
    return (
      <WorkflowProposal
        proposal={proposal}
        variant="panel"
        stageTarget={stageTarget}
        animateEntry={animateEntry}
        disabled={disabled}
        beforeWrite={beforeWrite}
        onUpdate={onUpdate}
        onChange={onChange}
        onRegenerateComposer={() => onRegenerateComposer(proposal)}
        onDismiss={() => onDismiss(proposal.proposal_id)}
        onGoToTarget={onGoToTarget}
      />
    )
  }

  const nowSec = now()
  const pendingShotProposals = proposals.filter(
    p => p.kind !== 'composer'
      && p.status === 'pending'
      && p.expires_at > nowSec
      && (!stageTarget || doesProposalMatchStage(p, stageTarget)),
  )
  const visible = expanded ? proposals : proposals.slice(0, DEFAULT_VISIBLE)
  const hiddenCount = proposals.length - visible.length

  async function applyAllPending() {
    if (disabled || applyingAll || !pendingShotProposals.length) return
    setApplyingAll(true)
    let appliedCount = 0
    try {
      const targetRunId = pendingShotProposals[0]?.run_id ?? undefined
      if (beforeWrite && !(await beforeWrite(targetRunId))) return
      for (const proposal of pendingShotProposals) {
        if (stageTarget && !doesProposalMatchStage(proposal, stageTarget)) continue
        try {
          const result = await api.wf.applyProposal(proposal.proposal_id, {
            atomicity: proposal.before.length > 1 ? 'per_shot' : 'all',
          })
          if (result.proposal) {
            onChange(result.proposal)
            publishProposalStatus(result.proposal)
          }
          onUpdate(result.run_updated, result.step_output)
          if (result.applied.length > 0) appliedCount += 1
        } catch (err) {
          toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
        }
      }
      if (appliedCount > 0) {
        toast(C.toast.appliedProposals(appliedCount), 'ok')
      }
    } finally {
      setApplyingAll(false)
    }
  }

  return (
    <div className="proposal-group">
      <div className="proposal-group-head">
        <b>{C.proposal.groupTitle(proposals.length)}</b>
        {pendingShotProposals.length > 0 && (
          <span className="tag">{C.proposal.pendingCount(pendingShotProposals.length)}</span>
        )}
        <span className="grow" />
        {pendingShotProposals.length >= 2 && (
          <button
            type="button"
            className="btn sm primary"
            disabled={disabled || applyingAll}
            onClick={() => void applyAllPending()}
          >
            {applyingAll ? <span className="spinner" /> : <CheckCheck size={13} />}
            {applyingAll ? C.proposal.applyingAll : C.proposal.applyAll(pendingShotProposals.length)}
          </button>
        )}
      </div>
      <div className="proposal-group-items">
        {visible.map(proposal => (
          <WorkflowProposal
            key={proposal.proposal_id}
            proposal={proposal}
            variant="panel"
            stageTarget={stageTarget}
            animateEntry={animateEntry}
            disabled={disabled || applyingAll}
            beforeWrite={beforeWrite}
            onUpdate={onUpdate}
            onChange={onChange}
            onRegenerateComposer={() => onRegenerateComposer(proposal)}
            onDismiss={() => onDismiss(proposal.proposal_id)}
            onGoToTarget={onGoToTarget}
          />
        ))}
      </div>
      {proposals.length > DEFAULT_VISIBLE && (
        <button
          type="button"
          className="mini-link proposal-group-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded(v => !v)}
        >
          {expanded ? C.proposal.collapseGroup : C.proposal.expandGroup(hiddenCount)}
        </button>
      )}
    </div>
  )
}
