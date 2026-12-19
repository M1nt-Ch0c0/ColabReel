import { WandSparkles, X } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useLayoutEffect, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import type { Proposal } from '../../../api/types'
import { copyText } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { expand, instant } from '../../../ui/motion'
import { AGENT_COPY as C, errorCopy, STEP_OUTPUT_COPY } from '../agentCopy'
import { ConflictNotice } from '../ConflictBar'
import { WorkflowProposal } from '../ProposalCard'
import { ShotPrompt } from './ShotPrompt'
import type { EditablePrompt, OutputEditor, OutputShot } from './workflowTypes'

export function ShotOutputs({ runId, stepId, shots, field, styleBible, stale, disabled, editor, onAcceptReview }: {
  onAcceptReview?: () => void
  runId: string
  stepId: string
  shots: OutputShot[]
  field: EditablePrompt
  styleBible?: string
  stale?: boolean
  disabled: boolean
  editor: OutputEditor
}) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const [form, setForm] = useState<{ target: string; instruction: string }>()
  const [waiting, setWaiting] = useState<string>()
  const [proposals, setProposals] = useState<Record<string, Proposal>>({})
  const input = useRef<HTMLInputElement>(null)
  const target = form?.target
  const batch = 'all'
  const script = field === 'keyframe_prompt'

  useLayoutEffect(() => {
    if (target !== undefined && !disabled) input.current?.focus({ preventScroll: true })
  }, [target, disabled])

  function saveProposal(id: string, proposal?: Proposal, previousId?: string) {
    setProposals(current => {
      if (previousId && current[id]?.proposal_id !== previousId) return current
      if (proposal && id === batch) return { [batch]: proposal }
      const next = { ...current }
      if (proposal) {
        delete next[batch]
        next[id] = proposal
      } else delete next[id]
      return next
    })
  }

  async function rewrite(id: string, text: string) {
    if (disabled || waiting !== undefined) return
    setWaiting(id)
    try {
      if (!(await editor.flush())) return
      const proposal = await api.wf.rewriteShots(runId, stepId, {
        shot_ids: id === batch ? [] : [id],
        field,
        instruction: text.trim() || C.stepAi.defaultInstruction,
      })
      saveProposal(id, proposal)
      setForm(undefined)
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    } finally {
      setWaiting(undefined)
    }
  }

  function rewriteButton(id: string, n?: number) {
    return !disabled && (
      <button
        className="btn sm ghost"
        aria-expanded={target === id}
        aria-label={waiting === id || n === undefined ? undefined : C.stepAi.triggerAria(n)}
        disabled={waiting !== undefined}
        onClick={() => {
          if (n !== undefined) editor.selectShot(stepId, id, n)
          setForm(target === id ? undefined : { target: id, instruction: '' })
        }}
      >
        {waiting === id ? (
          <>
            <span className="spinner" />
            {C.stepAi.generating}
          </>
        ) : (
          <>
            <WandSparkles size={13} />
            {id === batch ? C.stepAi.rewriteAll : C.stepAi.trigger}
          </>
        )}
      </button>
    )
  }

  function rewriteForm(id: string) {
    return (
      <AnimatePresence initial={false}>
        {form?.target === id && !disabled && (
          <motion.form
            className="shot-ai"
            key="instruction"
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
            transition={reduce ? instant : expand}
            onSubmit={event => {
              event.preventDefault()
              void rewrite(id, form.instruction)
            }}
          >
            <div className="shot-ai-fields">
              <input
                type="text"
                ref={input}
                data-user-content=""
                aria-label={C.stepAi.placeholder}
                placeholder={C.stepAi.placeholder}
                maxLength={3000}
                disabled={waiting !== undefined}
                value={form.instruction}
                onChange={event => setForm({ target: id, instruction: event.target.value })}
              />
              <button className="btn sm primary" disabled={waiting !== undefined}>{C.stepAi.submit}</button>
              <button
                type="button"
                className="iconbtn sm"
                disabled={waiting !== undefined}
                aria-label={C.stepAi.cancel}
                onClick={() => setForm(undefined)}
              >
                <X size={14} />
              </button>
            </div>
          </motion.form>
        )}
      </AnimatePresence>
    )
  }

  function proposalCard(id: string) {
    const proposal = proposals[id]
    const changed = proposal?.readset.some(read => {
      const shot = shots.find(item => item.shot_id === read.shot_id)
      const original = proposal.before.find(item => item.shot_id === read.shot_id)
      return !shot
        || shot.generation !== read.generation
        || shot.field_versions[field] !== read.expected_version
        || (shot[field] || '') !== original?.text
    })
    return (
      <AnimatePresence initial={false}>
        {proposal && (
          <WorkflowProposal
            key={proposal.proposal_id}
            variant="inline"
            proposal={proposal}
            disabled={disabled || waiting !== undefined}
            changed={changed}
            beforeWrite={() => editor.flush()}
            onChange={next => saveProposal(id, next, proposal.proposal_id)}
            onUpdate={editor.receive}
            onDismiss={() => saveProposal(id, undefined, proposal.proposal_id)}
          />
        )}
      </AnimatePresence>
    )
  }

  const orphanedConflicts = Object.values(editor.conflicts).filter(
    item => item.stepId === stepId && (item.orphaned || !shots.some(shot => shot.shot_id === item.shotId)),
  )

  return (
    <div className="step-out">
      <div className="row between">
        <span className="lbl">{STEP_OUTPUT_COPY.label}</span>
        {shots.length >= 2 && rewriteButton(batch)}
      </div>
      {stale && (
        <div className="warnbox row wrap">
          <span>{STEP_OUTPUT_COPY.staleWarning}</span>
          {onAcceptReview && (
            <button type="button" className="btn sm" disabled={disabled} onClick={onAcceptReview}>
              {STEP_OUTPUT_COPY.acceptReview}
            </button>
          )}
        </div>
      )}
      {orphanedConflicts.length > 0 && !disabled && (
        <ConflictNotice
          message={C.conflict.orphanedShotTitle}
          actions={
            <>
              <button
                type="button"
                className="btn sm"
                onClick={async () => {
                  const text = orphanedConflicts.map(item => item.localValue).filter(Boolean).join('\n\n')
                  const ok = await copyText(text)
                  toast(ok ? C.toast.copied : C.toast.copyFailed, ok ? 'ok' : 'err')
                }}
              >
                {C.conflict.copyLocal}
              </button>
              <button
                type="button"
                className="btn sm ghost"
                onClick={() => editor.dismissOrphanedConflicts(stepId)}
              >
                {C.conflict.discardOrphaned}
              </button>
            </>
          }
        />
      )}
      {rewriteForm(batch)}
      {proposalCard(batch)}
      {styleBible && <p className="help" data-user-content="">{STEP_OUTPUT_COPY.styleBible(styleBible)}</p>}
      <div className="scenes">
        {shots.map((shot, i) => {
          const { shot_id: id } = shot
          const n = shot.scene_index ?? shot.index ?? i + 1
          return (
            <div key={id} className="scene">
              <div className="scene-h">
                <b data-user-content="">{n}. {shot.title}</b>
                <span className="grow" />
                {rewriteButton(id, n)}
              </div>
              <ShotPrompt stepId={stepId} shot={shot} n={n} field={field} disabled={disabled} editor={editor} />
              {rewriteForm(id)}
              {proposalCard(id)}
              {script && (
                <span className="scene-meta" data-user-content="">
                  {[shot.video_prompt, shot.audio_notes].filter(Boolean).join(' · ')}
                </span>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
