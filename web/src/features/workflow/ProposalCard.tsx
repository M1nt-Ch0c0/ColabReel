import { Check, X } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { Proposal, RunShotUpdate, SessionTarget, ShotConflict } from '../../api/types'
import { applyAssistantComposerPrompt, assistantComposerPrompt, useStore } from '../../store/store'
import { expand, fade, instant, quick, spring } from '../../ui/motion'
import { AGENT_COPY as C, errorCopy, shotLabel, type ProposalField, type ProposalState } from './agentCopy'
import { ConflictBar, type ConflictKind } from './ConflictBar'
import { proposalDiff } from './proposalDiff'
import { doesProposalMatchStage, proposalTarget, resolveTargetLabel } from './agent/sessionTarget'
import { getRunSaveToastSeq } from './workspace/useRunSaveQueue'

const proposalUpdates = new EventTarget()
const activeProposalLocks = new Set<string>()

export function publishProposalStatus(proposal: Proposal) {
  if (proposal.status !== 'pending' || proposal.undo_id || proposal.target.conflicts?.length) {
    proposalUpdates.dispatchEvent(new CustomEvent(proposal.proposal_id, { detail: proposal }))
  }
}

function sameProposalRecord(a: Proposal, b: Proposal): boolean {
  if (
    a.proposal_id !== b.proposal_id
    || a.status !== b.status
    || a.undo_id !== b.undo_id
    || a.expires_at !== b.expires_at
    || a.writeset.length !== b.writeset.length
  ) return false
  const ac = a.target.conflicts ?? []
  const bc = b.target.conflicts ?? []
  if (ac.length !== bc.length) return false
  for (let i = 0; i < ac.length; i++) {
    if (ac[i].shot_id !== bc[i].shot_id || ac[i].field !== bc[i].field || ac[i].n !== bc[i].n) return false
  }
  for (let i = 0; i < a.writeset.length; i++) {
    if (
      a.writeset[i].shot_id !== b.writeset[i].shot_id
      || a.writeset[i].field !== b.writeset[i].field
      || a.writeset[i].generation !== b.writeset[i].generation
      || a.writeset[i].expected_version !== b.writeset[i].expected_version
      || a.writeset[i].value !== b.writeset[i].value
    ) return false
  }
  return true
}

type ShotText = { n: number; before: string; after: string }
interface ProposalCardProps {
  variant: 'panel' | 'inline'
  field: ProposalField
  shots: readonly ShotText[]
  refs: readonly { id: string; thumb: string; label: string }[]
  state: ProposalState
  conflict?: ConflictKind
  disabled?: boolean
  animateEntry?: boolean
  undoable: boolean
  targetMismatchLabel?: string
  onGoToTarget?: () => void
  onApply: () => void
  onReject: () => void
  onUndo: () => void
  onRegenerate: () => void
  onKeep: () => void
  onDismiss?: () => void
}

function DiffText({ text, variant, expanded, cap, onMeasure }: {
  text: { text: string; changed: boolean }[]
  variant: 'before' | 'after'
  expanded: boolean
  cap: number
  onMeasure?: (height: number) => void
}) {
  const reduce = useReducedMotion()
  const content = useRef<HTMLParagraphElement>(null)
  const [height, setHeight] = useState(0)
  useLayoutEffect(() => {
    const element = content.current
    if (!element) return
    const measure = () => { setHeight(element.offsetHeight); onMeasure?.(element.offsetHeight) }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [onMeasure])
  const Marker = variant === 'before' ? 'del' : 'ins'
  return (
    <motion.div
      className="proposal-text-clip"
      initial={false}
      animate={{ height: expanded ? 'auto' : Math.min(height, cap) }}
      transition={reduce ? instant : expand}
    >
      <p ref={content} className={variant === 'before' ? 'proposal-before' : 'proposal-after'} style={{ whiteSpace: 'pre-wrap' }}>
        <span className="lbl">{C.proposal[variant]}</span>{' '}
        <span data-user-content="">
          {text.map((segment, i) => (segment.changed ? <Marker key={i}>{segment.text}</Marker> : segment.text))}
        </span>
      </p>
    </motion.div>
  )
}

function ShotDiff({ shot, expanded, multiple, measureBefore, measureAfter }: {
  shot: ShotText
  expanded: boolean
  multiple: boolean
  measureBefore?: (h: number) => void
  measureAfter?: (h: number) => void
}) {
  const diff = useMemo(() => proposalDiff(shot.before, shot.after), [shot.before, shot.after])
  return (
    <div className={multiple ? 'proposal-diff proposal-shot-text' : 'proposal-diff'}>
      {multiple && <b className="proposal-shot-label">{shotLabel(shot.n)}</b>}
      {(!multiple || expanded) && (
        <DiffText variant="before" text={diff.before} expanded={expanded} cap={40} onMeasure={measureBefore} />
      )}
      <DiffText variant="after" text={diff.after} expanded={expanded} cap={multiple ? 60 : 120} onMeasure={measureAfter} />
    </div>
  )
}

export function ProposalCard({
  variant, field, shots, refs, state, conflict, disabled, animateEntry = true, undoable,
  targetMismatchLabel, onGoToTarget,
  onApply, onReject, onUndo, onRegenerate, onKeep, onDismiss,
}: ProposalCardProps) {
  const reduce = useReducedMotion()
  const [expanded, setExpanded] = useState(false)
  const [beforeHeight, setBeforeHeight] = useState(0)
  const [afterHeight, setAfterHeight] = useState(0)
  const [applyWidth, setApplyWidth] = useState<number>()
  const multiple = shots.length > 1
  const nums = shots.map(shot => shot.n).filter(n => n > 0)
  const pending = state === 'pending' || state === 'applying'
  const applied = state === 'applied' || state === 'undoing'
  const collapsed = applied || state === 'undone' || state === 'rejected'
  const [closed, setClosed] = useState(collapsed)
  const hasAppliedControls = undoable || (variant === 'inline' && !!onDismiss)
  const mismatchGuard = !!targetMismatchLabel && !!onGoToTarget && (pending || (applied && undoable))
  const footer = mismatchGuard ? 'mismatch'
    : conflict ? null : pending ? 'pending'
      : (applied && hasAppliedControls) ? 'applied'
      : state === 'expired' ? 'expired'
      : state === 'undone' && variant === 'inline' && onDismiss ? 'undone' : null
  const heightTransition = reduce ? instant : expand

  return (
    <motion.article
      className="proposal"
      data-state={state}
      data-variant={variant}
      initial={reduce || !animateEntry ? false : { opacity: 0, y: 8, scale: .985 }}
      animate={{ opacity: state === 'rejected' ? .6 : 1, y: 0, scale: 1 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, height: 0, transition: expand }}
      transition={reduce ? instant : state === 'rejected' ? fade : spring}
    >
      <div className="proposal-inner">
        <header className="proposal-h">
          <b>{C.proposal.title(nums, field)}</b>
          <span className="grow" />
          <AnimatePresence mode="popLayout" initial={false}>
            {state !== 'pending' && (
              <motion.span
                key={state}
                className={applied ? 'tag ok' : 'tag'}
                initial={reduce ? false : { opacity: 0, y: 3 }}
                animate={{ opacity: 1, y: 0 }}
                exit={reduce ? { opacity: 0 } : { opacity: 0, y: -3 }}
                transition={reduce ? instant : quick}
              >
                {applied && (
                  <motion.span
                    className="proposal-check"
                    initial={reduce || !animateEntry ? false : { scale: .5, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    transition={reduce ? instant : spring}
                  >
                    <Check size={12} />
                  </motion.span>
                )}
                {C.proposal.state[state]}
              </motion.span>
            )}
          </AnimatePresence>
        </header>
        <motion.div
          className="proposal-body"
          initial={false}
          animate={{ height: collapsed ? 0 : 'auto' }}
          transition={heightTransition}
          onAnimationComplete={() => setClosed(collapsed)}
          inert={collapsed}
        >
          {(!closed || !collapsed) && (
            <div className="proposal-content">
              {multiple ? (
                <AnimatePresence initial={false}>
                  {(expanded ? shots : shots.slice(0, 3)).map((shot, i) => (
                    <motion.div
                      key={shot.n}
                      className="proposal-shot"
                      initial={reduce ? false : { opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={reduce ? { opacity: 0 } : { opacity: 0, height: 0 }}
                      transition={reduce ? instant : { ...expand, delay: Math.max(0, i - 3) * .03 }}
                    >
                      <ShotDiff shot={shot} expanded={expanded} multiple />
                    </motion.div>
                  ))}
                </AnimatePresence>
              ) : shots[0] && (
                <ShotDiff
                  shot={shots[0]}
                  expanded={expanded}
                  multiple={false}
                  measureBefore={setBeforeHeight}
                  measureAfter={setAfterHeight}
                />
              )}
              {(multiple || beforeHeight > 40 || afterHeight > 120) && (
                <button
                  className="mini-link proposal-expand"
                  aria-expanded={expanded}
                  onClick={() => setExpanded(value => !value)}
                >
                  {expanded
                    ? C.proposal.collapse
                    : shots.length > 3
                      ? C.proposal.moreShots(shots.length - 3)
                      : C.proposal.expand}
                </button>
              )}
              {!!refs.length && (
                <div className="proposal-refs" aria-label={C.proposal.refsAria(refs.length)}>
                  {refs.slice(0, 4).map(ref => (
                    <img
                      loading="lazy"
                      key={ref.id}
                      src={ref.thumb}
                      data-user-content=""
                      alt={C.proposal.refAlt(ref.label || C.board.refs)}
                    />
                  ))}
                  {refs.length > 4 && <span>{C.proposal.moreRefs(refs.length - 4)}</span>}
                </div>
              )}
            </div>
          )}
        </motion.div>
        <AnimatePresence initial={false}>
          {!mismatchGuard && conflict && <ConflictBar key="conflict" conflict={conflict} onRegenerate={onRegenerate} onKeep={onKeep} disabled={disabled} />}
        </AnimatePresence>
        <AnimatePresence mode="wait" initial={false}>
          {footer && (
            <motion.footer
              key={footer}
              className="proposal-f"
              data-controls={footer}
              initial={reduce ? false : { opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={reduce ? { opacity: 0 } : { opacity: 0, y: -4, transition: quick }}
              transition={reduce ? instant : fade}
            >
              {footer === 'mismatch' && targetMismatchLabel && onGoToTarget && (
                <div className="proposal-target-guard">
                  <span data-user-content="">{C.proposal.targetMismatch(targetMismatchLabel)}</span>
                  <button type="button" className="btn sm primary" onClick={onGoToTarget}>
                    {C.proposal.goToTarget}
                  </button>
                </div>
              )}
              {footer === 'pending' && (
                <>
                  <button className="btn sm ghost" disabled={disabled || state === 'applying'} onClick={onReject}>
                    {C.proposal.reject}
                  </button>
                  <button
                    className="btn sm primary"
                    disabled={disabled || state === 'applying'}
                    style={state === 'applying' ? { minWidth: applyWidth } : undefined}
                    onClick={event => {
                      setApplyWidth(event.currentTarget.offsetWidth)
                      onApply()
                    }}
                  >
                    <span className="proposal-spinner">{state === 'applying' && <span className="spinner" />}</span>
                    {multiple ? C.proposal.applyShots(shots.length) : C.proposal.apply}
                  </button>
                </>
              )}
              {footer === 'applied' && undoable && (
                <button className="btn sm ghost" disabled={disabled || state === 'undoing'} onClick={onUndo}>
                  {state === 'undoing' && <span className="spinner" />}
                  {C.proposal.undo}
                </button>
              )}
              {(footer === 'applied' || footer === 'undone') && variant === 'inline' && onDismiss && (
                <button className="iconbtn sm" aria-label={C.proposal.dismiss} onClick={onDismiss} disabled={state === 'undoing'}>
                  <X size={14} />
                </button>
              )}
              {footer === 'expired' && (
                <button className="btn sm" onClick={onRegenerate} disabled={disabled}>
                  {C.proposal.regenerate}
                </button>
              )}
            </motion.footer>
          )}
        </AnimatePresence>
      </div>
    </motion.article>
  )
}

function conflictNumbers(proposal: Proposal, conflicts: readonly ShotConflict[]) {
  return [...new Set(conflicts.map(item => item.n ?? proposal.before.find(shot => shot.shot_id === item.shot_id)?.n ?? 0))]
    .filter(n => n > 0)
    .sort((a, b) => a - b)
}

export function WorkflowProposal({
  proposal, variant, stageTarget, changed, disabled, animateEntry, beforeWrite, onChange, onUpdate,
  onDismiss, onRegenerateComposer, onGoToTarget,
}: {
  proposal: Proposal
  variant: 'panel' | 'inline'
  stageTarget?: SessionTarget
  changed?: boolean
  disabled?: boolean
  animateEntry?: boolean
  beforeWrite?: (runId?: string) => Promise<boolean>
  onChange: (proposal: Proposal) => void
  onUpdate: (update: RunShotUpdate, output: Record<string, unknown>) => void
  onDismiss: () => void
  onRegenerateComposer?: () => void
  onGoToTarget?: (target: SessionTarget) => void
}) {
  const toast = useStore(s => s.toast)
  const wfRuns = useStore(s => s.wfData?.runs)
  const [busy, setBusy] = useState<'applying' | 'undoing' | 'other'>()
  const [status, setStatus] = useState<ConflictKind>()
  const [hideConflict, setHideConflict] = useState(false)

  useEffect(() => {
    function receive(event: Event) {
      const next = (event as CustomEvent<Proposal>).detail
      if (sameProposalRecord(proposal, next)) return
      if (proposal.status === 'undone' && next.status !== 'undone') return
      onChange(next)
      setStatus(undefined)
    }
    proposalUpdates.addEventListener(proposal.proposal_id, receive)
    return () => proposalUpdates.removeEventListener(proposal.proposal_id, receive)
  }, [proposal, onChange])

  const pTarget = proposalTarget(proposal)
  const targetMismatch = variant === 'panel'
    && !!stageTarget
    && pTarget.kind !== 'none'
    && !doesProposalMatchStage(proposal, stageTarget)
  const targetMismatchLabel = targetMismatch
    ? resolveTargetLabel(pTarget, { wfRuns })
    : undefined

  const locked = disabled || !!busy
  const conflicts = proposal.target.conflicts ?? []
  const nums = conflictNumbers(proposal, conflicts)
  const partial: ConflictKind | undefined = proposal.status === 'applied' && nums.length
    ? { kind: 'partial', applied: proposal.before.length - nums.length, nums }
    : undefined
  const expired = proposal.status === 'expired' || (proposal.status === 'pending' && proposal.expires_at * 1000 <= Date.now())
  const conflict = hideConflict ? undefined : status ?? (expired ? { kind: 'expired' }
    : changed && proposal.status === 'pending' ? { kind: 'changed' } : partial)

  async function ready() {
    if (!beforeWrite) return true
    const toastSeqBefore = getRunSaveToastSeq()
    if (!(await beforeWrite(proposal.run_id ?? undefined))) {
      if (getRunSaveToastSeq() === toastSeqBefore) {
        toast(C.agent.unsaved, 'err')
      }
      return false
    }
    return true
  }

  function report(err: unknown) {
    toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
  }

  async function withLock<T>(kind: 'applying' | 'undoing' | 'other', fn: () => Promise<T>): Promise<void> {
    if (activeProposalLocks.has(proposal.proposal_id)) return
    activeProposalLocks.add(proposal.proposal_id)
    setBusy(kind)
    try {
      await fn()
    } finally {
      activeProposalLocks.delete(proposal.proposal_id)
      setBusy(undefined)
    }
  }

  async function undo(id: string) {
    if (!id) return
    if (targetMismatch) {
      toast(C.agent.context.mismatchAction, 'err')
      return
    }
    await withLock('undoing', async () => {
      try {
        if (!(await ready())) return
        if (proposal.kind === 'composer') {
          const before = proposal.before[0]?.text
          const after = proposal.after[0]?.text
          const current = assistantComposerPrompt()
          const baseRevision = useStore.getState().draftRevision
          if (!current || before == null || after == null
            || current.workspace !== proposal.target.workspace || current.prompt !== after) {
            toast(C.toast.undoBlocked, 'err')
            return
          }
          const result = await api.wf.undoComposer(id, current)
          const latest = assistantComposerPrompt()
          const latestRevision = useStore.getState().draftRevision
          if (
            !latest
            || latest.workspace !== current.workspace
            || latest.prompt !== current.prompt
            || latestRevision !== baseRevision
            || !applyAssistantComposerPrompt(current, before)
          ) {
            toast(C.toast.undoBlocked, 'err')
            publishProposalStatus(result.proposal)
            return
          }
          publishProposalStatus(result.proposal)
          setStatus(undefined)
          return
        }
        const result = await api.wf.undoShots(id)
        publishProposalStatus(result.proposal ?? { ...proposal, status: 'undone' })
        setStatus(undefined)
        onUpdate(result.run_updated, result.step_output)
      } catch (err) {
        if (err instanceof ApiError && err.code === 'shot_conflict') toast(C.toast.undoBlocked, 'err')
        else report(err)
      }
    })
  }

  async function apply() {
    if (targetMismatch) {
      toast(C.agent.context.mismatchAction, 'err')
      return
    }
    await withLock('applying', async () => {
      try {
        if (!(await ready())) return
        if (proposal.kind === 'composer') {
          const before = proposal.before[0]?.text
          const after = proposal.after[0]?.text
          const current = assistantComposerPrompt()
          const baseRevision = useStore.getState().draftRevision
          if (!current || before == null || after == null
            || current.workspace !== proposal.target.workspace
            || (current.prompt !== before && !(proposal.status === 'applied' && current.prompt === after))) {
            setStatus({ kind: 'changed' })
            return
          }
          const result = await api.wf.applyComposer(proposal.proposal_id, current)
          const latest = assistantComposerPrompt()
          const latestRevision = useStore.getState().draftRevision
          if (current.prompt === before) {
            if (
              !latest
              || latest.workspace !== current.workspace
              || latest.prompt !== current.prompt
              || latestRevision !== baseRevision
              || !applyAssistantComposerPrompt(current, after)
            ) {
              if (result.proposal.undo_id) {
                try {
                  const reverted = await api.wf.undoComposer(result.proposal.undo_id, {
                    workspace: current.workspace,
                    prompt: after,
                  })
                  publishProposalStatus(reverted.proposal)
                } catch {
                  publishProposalStatus(result.proposal)
                }
              } else {
                publishProposalStatus(result.proposal)
              }
              setStatus({ kind: 'changed' })
              return
            }
          }
          publishProposalStatus(result.proposal)
          setStatus(undefined)
          const undoId = result.proposal.undo_id
          toast(C.toast.applied, 'ok', undoId ? { label: C.toast.undo, fn: () => void undo(undoId) } : undefined)
          return
        }
        const result = await api.wf.applyProposal(proposal.proposal_id, {
          atomicity: proposal.before.length > 1 ? 'per_shot' : 'all',
        })
        if (result.proposal) publishProposalStatus(result.proposal)
        setStatus(undefined)
        onUpdate(result.run_updated, result.step_output)
        if (variant === 'panel' && result.applied.length) {
          const numbers = [...new Set(result.applied.map(item => item.n))]
          const undoId = result.undo_id
          toast(C.toast.appliedShots(numbers), 'ok', undoId ? { label: C.toast.undo, fn: () => void undo(undoId) } : undefined)
        }
      } catch (err) {
        if (err instanceof ApiError && err.code === 'shot_conflict') {
          const matches = Array.isArray(err.details?.conflicts)
            ? conflictNumbers(proposal, err.details.conflicts as ShotConflict[])
            : []
          setStatus(err.details?.status === 'expired'
            ? { kind: 'expired' }
            : matches.length > 1
              ? { kind: 'shots', nums: matches }
              : { kind: 'changed' })
        } else {
          report(err)
        }
      }
    })
  }

  async function reject() {
    await withLock('other', async () => {
      try {
        publishProposalStatus(await api.wf.rejectProposal(proposal.proposal_id))
        setStatus(undefined)
        if (variant === 'inline') onDismiss()
      } catch (err) {
        if (err instanceof ApiError && err.code === 'shot_conflict' && err.details?.status === 'expired') {
          setStatus({ kind: 'expired' })
        } else {
          report(err)
        }
      }
    })
  }

  async function regenerate() {
    const { run_id: runId, step_id: stepId, target } = proposal
    if (proposal.kind === 'composer') {
      onRegenerateComposer?.()
      return
    }
    if (!runId || !stepId) return
    await withLock('other', async () => {
      try {
        if (!(await ready())) return
        const { shots } = await api.wf.shots(runId, stepId)
        const originals = conflicts.length
          ? proposal.before.filter(item => conflicts.some(conflictItem => conflictItem.shot_id === item.shot_id))
          : proposal.before
        const ids = originals.flatMap(item => {
          const shot = shots.find(s => s.shot_id === item.shot_id) ?? shots.find(s => s.seq === item.n)
          return shot ? [shot.shot_id] : []
        })
        if (!ids.length || ids.length !== originals.length) {
          toast(errorCopy('not_found').text, 'err')
          return
        }
        const replacement = await api.wf.rewriteShots(runId, stepId, {
          shot_ids: ids,
          field: target.field,
          instruction: target.instruction,
          reference_round_ids: target.reference_round_ids,
        })
        if (variant === 'inline') onChange(replacement)
      } catch (err) {
        report(err)
      }
    })
  }

  const state = busy === 'applying' || busy === 'undoing' ? busy : expired ? 'expired' : proposal.status
  return (
    <ProposalCard
      variant={variant}
      field={proposal.target.field}
      shots={proposal.before.map((item, i) => ({ n: item.n, before: item.text, after: proposal.after[i]?.text ?? '' }))}
      refs={proposal.references_used}
      state={state}
      conflict={conflict}
      disabled={locked}
      undoable={!!proposal.undo_id}
      animateEntry={animateEntry}
      targetMismatchLabel={targetMismatchLabel}
      onGoToTarget={onGoToTarget && targetMismatch ? () => onGoToTarget(pTarget) : undefined}
      onApply={() => void apply()}
      onReject={() => void reject()}
      onUndo={() => { if (proposal.undo_id) void undo(proposal.undo_id) }}
      onRegenerate={() => void regenerate()}
      onDismiss={onDismiss}
      onKeep={() => {
        if (expired) onDismiss()
        else if (partial || proposal.status === 'applied') setHideConflict(true)
        else void reject()
      }}
    />
  )
}
