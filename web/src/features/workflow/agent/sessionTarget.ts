import type { AgentSession, EditorSnapshot, Proposal, SessionTarget, WorkflowActive } from '../../../api/types'
import { requestId } from '../../../lib/util'
import type { WfDraftState } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import type { AgentBinding, Exchange } from './agentTypes'

export const ACTIVE_SESSION_STORAGE_KEY = 'colabreel.activeSession'

const VALID_SESSION_KEY_RE = /^(?:as_[a-f0-9]{32}|cr_[a-f0-9]{32}|wr_[A-Za-z0-9_-]{4,48})$/

export function isValidSessionKey(value: unknown): value is string {
  return typeof value === 'string' && VALID_SESSION_KEY_RE.test(value)
}

export function mintAgentSessionKey(): string {
  return 'as_' + requestId()
}

export function readStoredActiveSessionKey(): string {
  try {
    if (typeof sessionStorage === 'undefined') return ''
    const raw = sessionStorage.getItem(ACTIVE_SESSION_STORAGE_KEY) ?? ''
    return isValidSessionKey(raw) ? raw : ''
  } catch {
    return ''
  }
}

export function writeStoredActiveSessionKey(key: string): void {
  try {
    if (typeof sessionStorage === 'undefined') return
    if (isValidSessionKey(key)) {
      sessionStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, key)
    } else {
      sessionStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY)
    }
  } catch {
    /* private window or restricted storage */
  }
}

export function canonicalDraftId(draftId: string): string {
  return draftId.startsWith('wr_') ? draftId : `wr_${draftId}`
}

export function stripDraftPrefix(draftId: string): string {
  return draftId.startsWith('wr_') ? draftId.slice(3) : draftId
}

export function normalizeSessionTarget(target: SessionTarget | null | undefined): SessionTarget {
  if (!target) return { kind: 'none' }
  if (target.kind === 'workflow_run' && target.run_id) {
    return { kind: 'workflow_run', run_id: target.run_id }
  }
  if (target.kind === 'workflow_draft' && target.draft_id) {
    return { kind: 'workflow_draft', draft_id: canonicalDraftId(target.draft_id) }
  }
  if (target.kind === 'image' || target.kind === 'video') {
    return { kind: target.kind }
  }
  return { kind: 'none' }
}

export function deriveStageTarget(
  binding: Pick<AgentBinding, 'workspace' | 'runId' | 'draftId'>,
): SessionTarget {
  if (binding.workspace === 'image') return { kind: 'image' }
  if (binding.workspace === 'video') return { kind: 'video' }
  if (binding.runId) return { kind: 'workflow_run', run_id: binding.runId }
  if (binding.draftId) return { kind: 'workflow_draft', draft_id: canonicalDraftId(binding.draftId) }
  return { kind: 'none' }
}

export function targetWorkspace(target: SessionTarget): 'image' | 'video' | 'workflow' {
  if (target.kind === 'image' || target.kind === 'video') return target.kind
  return 'workflow'
}

export function sameSessionTarget(
  a: SessionTarget | null | undefined,
  b: SessionTarget | null | undefined,
): boolean {
  const left = normalizeSessionTarget(a)
  const right = normalizeSessionTarget(b)
  if (left.kind !== right.kind) return false
  if (left.kind === 'workflow_run') return left.run_id === right.run_id
  if (left.kind === 'workflow_draft') {
    return !!left.draft_id && !!right.draft_id && canonicalDraftId(left.draft_id) === canonicalDraftId(right.draft_id)
  }
  return true
}

export function isDraftPromotedToRun(
  pinned: SessionTarget | null | undefined,
  stage: SessionTarget,
): boolean {
  const norm = normalizeSessionTarget(pinned)
  return norm.kind === 'workflow_draft'
    && stage.kind === 'workflow_run'
    && !!norm.draft_id
    && !!stage.run_id
    && canonicalDraftId(norm.draft_id) === stage.run_id
}

export function doesExchangeTargetMatchStage(params: {
  exchangeTarget?: SessionTarget | null
  sessionTarget?: SessionTarget | null
  stageTarget: SessionTarget
}): boolean {
  const effective = params.exchangeTarget && params.exchangeTarget.kind !== 'none'
    ? normalizeSessionTarget(params.exchangeTarget)
    : normalizeSessionTarget(params.sessionTarget)
  if (effective.kind === 'none') {
    return params.stageTarget.kind === 'none'
  }
  return sameSessionTarget(effective, params.stageTarget)
    || isDraftPromotedToRun(effective, params.stageTarget)
}

export function proposalTarget(proposal: Proposal): SessionTarget {
  if (proposal.kind === 'composer') {
    return { kind: proposal.target.workspace === 'video' ? 'video' : 'image' }
  }
  if (proposal.run_id) {
    return { kind: 'workflow_run', run_id: proposal.run_id }
  }
  return { kind: 'none' }
}

export function doesProposalMatchStage(proposal: Proposal, stageTarget: SessionTarget): boolean {
  const target = proposalTarget(proposal)
  if (target.kind === 'none') return true
  return sameSessionTarget(target, stageTarget)
}

export function findLatestDraftSnapshot(
  exchanges: readonly Pick<Exchange, 'editor' | 'target'>[],
  draftId?: string | null,
): EditorSnapshot | null {
  const canon = draftId ? canonicalDraftId(draftId) : null
  for (let i = exchanges.length - 1; i >= 0; i--) {
    const row = exchanges[i]
    if (!row.editor) continue
    const target = row.target
    if (target && target.kind !== 'none') {
      if (target.kind !== 'workflow_draft') continue
      if (canon && (!target.draft_id || canonicalDraftId(target.draft_id) !== canon)) continue
    }
    return row.editor
  }
  return null
}

export interface TargetLabelLookup {
  session?: Pick<AgentSession, 'workflow_name' | 'target'> | null
  wfRuns?: readonly Pick<WorkflowActive, 'id' | 'workflow_name'>[] | null
  wfDraft?: Pick<WfDraftState, 'draftId' | 'workflow'> | null
  binding?: Pick<AgentBinding, 'runId' | 'draftId' | 'editor'> | null
  exchanges?: readonly Pick<Exchange, 'editor' | 'target'>[]
}

export function resolveTargetLabel(
  target: SessionTarget,
  lookup: TargetLabelLookup = {},
  opts: { withWorkflowPrefix?: boolean } = {},
): string {
  const norm = normalizeSessionTarget(target)
  const prefix = opts.withWorkflowPrefix ? `${C.agent.session.workspace.workflow} · ` : ''
  if (norm.kind === 'image') return C.agent.workspace.image
  if (norm.kind === 'video') return C.agent.workspace.video
  if (norm.kind === 'workflow_run') {
    const rid = norm.run_id ?? ''
    const runName = (lookup.session?.target?.kind === 'workflow_run' && lookup.session.target.run_id === rid
      ? lookup.session.workflow_name?.trim()
      : undefined)
      || lookup.wfRuns?.find(r => r.id === rid)?.workflow_name?.trim()
      || (lookup.binding?.runId === rid ? lookup.binding.editor.workflow.name.trim() : undefined)
      || C.agent.session.untitledWorkflow
    return `${prefix}${runName}`
  }
  if (norm.kind === 'workflow_draft') {
    const did = norm.draft_id ? canonicalDraftId(norm.draft_id) : ''
    const inMemoryName = lookup.wfDraft && canonicalDraftId(lookup.wfDraft.draftId) === did
      ? lookup.wfDraft.workflow.name.trim()
      : undefined
    const bindingName = lookup.binding?.draftId && canonicalDraftId(lookup.binding.draftId) === did
      ? lookup.binding.editor.workflow.name.trim()
      : undefined
    const snapName = lookup.exchanges ? findLatestDraftSnapshot(lookup.exchanges, did)?.workflow.name.trim() : undefined
    const draftName = inMemoryName || bindingName || snapName || C.agent.context.draftTarget
    return `${prefix}${draftName}`
  }
  return C.agent.context.unboundTarget
}

export type TargetBarState =
  | { kind: 'following'; stageTarget: SessionTarget }
  | { kind: 'matched'; target: SessionTarget }
  | {
      kind: 'mismatch'
      target: SessionTarget
      draftNeedsRestore: boolean
      canRestoreDraft: boolean
      canRebind: boolean
    }
  | {
      kind: 'detached'
      reason: 'removed' | 'unbound'
      canBind: boolean
    }

export function resolveTargetBarState(params: {
  sessionTarget: SessionTarget | null | undefined
  stageTarget: SessionTarget
  hasMessages: boolean
  wasDetached?: boolean
  wfDraft: Pick<WfDraftState, 'draftId'> | null | undefined
  hasDraftSnapshot: boolean
}): TargetBarState {
  const pinned = normalizeSessionTarget(params.sessionTarget)
  const stage = normalizeSessionTarget(params.stageTarget)
  if (pinned.kind === 'none') {
    if (params.hasMessages) {
      if (params.wasDetached !== false) {
        return { kind: 'detached', reason: 'removed', canBind: stage.kind !== 'none' }
      }
      if (stage.kind === 'none') {
        return { kind: 'following', stageTarget: stage }
      }
      return { kind: 'detached', reason: 'unbound', canBind: true }
    }
    return { kind: 'following', stageTarget: stage }
  }
  if (sameSessionTarget(pinned, stage) || isDraftPromotedToRun(pinned, stage)) {
    return { kind: 'matched', target: pinned }
  }
  const isDraft = pinned.kind === 'workflow_draft'
  const draftInStore = isDraft
    && !!pinned.draft_id
    && !!params.wfDraft
    && canonicalDraftId(params.wfDraft.draftId) === canonicalDraftId(pinned.draft_id)
  const draftNeedsRestore = isDraft && !draftInStore
  return {
    kind: 'mismatch',
    target: pinned,
    draftNeedsRestore,
    canRestoreDraft: draftNeedsRestore && params.hasDraftSnapshot,
    canRebind: stage.kind !== 'none',
  }
}

export function resolveEffectiveTurnTarget(params: {
  sessionTarget: SessionTarget | null | undefined
  stageTarget: SessionTarget
}): { target: SessionTarget; stageMatches: boolean } {
  const pinned = normalizeSessionTarget(params.sessionTarget)
  const stage = normalizeSessionTarget(params.stageTarget)
  if (pinned.kind === 'none') {
    return { target: stage, stageMatches: true }
  }
  if (sameSessionTarget(pinned, stage) || isDraftPromotedToRun(pinned, stage)) {
    return { target: stage, stageMatches: true }
  }
  return { target: pinned, stageMatches: false }
}
