import { ArrowDown, ArrowUp, ChevronDown, Play, RotateCcw, Trash2 } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { api } from '../../../api/client'
import type { StepState, WfRun, WfStep } from '../../../api/types'
import { cx } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { expand, instant } from '../../../ui/motion'
import { Toggle, useConfirm } from '../../../ui/Overlay'
import { AGENT_COPY as C, STEP_OUTPUT_COPY } from '../agentCopy'
import { activeStepJob, formatStepLiveProgress, NODE_ICONS, STEP_STATUS } from '../NodeCanvas'
import { NodeFields, SourceFields } from '../NodeFields'
import type { DraftFiles, RunAction } from '../WorkflowAssets'
import { StepOutput } from './StepOutput'
import { isStaleStepOutput, partialStepProgress, type OutputEditor, type StepUpdate } from './workflowTypes'

export function StepCard({
  run, step, idx, state, pausedTarget, expandSignal,
  onUpdateStep, onMove, onRemove, onAct, outputEditor, draft, local, select, getRevision,
}: {
  run?: WfRun
  step: WfStep
  idx: number
  state?: StepState
  pausedTarget?: boolean
  expandSignal?: number
  onUpdateStep: (updater: StepUpdate) => void
  onMove: (d: number) => void
  onRemove: () => void
  onAct?: RunAction
  outputEditor?: OutputEditor
  local?: DraftFiles
  draft?: { steps: WfStep[] }
  select: (id: string) => void
  getRevision?: () => string | undefined
}) {
  const reduce = useReducedMotion()
  const Icon = NODE_ICONS[step.type]
  const catLabel = useStore(s => s.wfData?.step_catalog.find(c => c.type === step.type)?.label)
  const appStatus = useStore(s => s.status)
  const st = state?.status || 'pending'
  const [open, setOpen] = useState(st === 'error' || st === 'running' || run?.current_step_id === step.id || !!pausedTarget)
  const running = run?.status === 'running'
  const hasOut = state && (Object.keys(state.output || {}).length > 0 || Boolean(state.pending_adoptions?.length))
  const staleOut = isStaleStepOutput(state)
  const partialProgress = partialStepProgress(state)
  const hasPartialCheckpoint = (st === 'error' || st === 'canceled' || st === 'pending') && partialProgress !== null
  const unknown = state?.error_code === 'job_outcome_unknown'
  const ask = useConfirm(s => s.ask)
  const retryLabel = unknown ? C.board.verifyJob : hasPartialCheckpoint ? C.board.resumeStep : C.workspace.runOnlyThisStep
  const restart = async () => {
    if (!run || !onAct) return
    if (unknown && !(await ask({
      title: C.board.unknownJobTitle, body: C.board.unknownJobBody, ok: C.board.restartStep, danger: true,
    }))) return
    onAct(() => api.wf.retry(run.id, step.id, true, getRevision?.(), true), C.board.restartStep)
  }
  const steps = run?.workflow.steps || draft?.steps || []
  const activeJob = st === 'running' ? activeStepJob(step, appStatus, run?.id, state?.active_job_id) : null
  const jobProgress = activeJob?.progress
  const liveProgressText = st === 'running'
    ? formatStepLiveProgress(state?.progress, jobProgress, { preparing: state?.progress_preparing })
    : (state?.progress || '')

  useEffect(() => {
    if (st === 'running' || st === 'error' || run?.current_step_id === step.id || pausedTarget) setOpen(true)
  }, [st, run?.current_step_id, step.id, pausedTarget])

  useEffect(() => {
    if (expandSignal && pausedTarget) setOpen(true)
  }, [expandSignal, pausedTarget])

  return (
    <motion.li layout={reduce ? false : 'position'} className={cx('step', `s-${st}`, !step.enabled && 'off')}>
      <div className="step-card glass">
        <div
          className="step-h"
          id={`workflow-step-${step.id}`}
          role="button"
          tabIndex={0}
          aria-expanded={open}
          onClick={() => {
            select(step.id)
            setOpen(value => !value)
          }}
          onKeyDown={event => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              select(step.id)
              setOpen(value => !value)
            }
          }}
        >
          <span className="node-icon"><Icon size={16} /></span>
          <div className="step-t">
            <b>{step.name}</b>
            <small className="dim">
              {catLabel} · {step.id}
              {liveProgressText ? ` · ${liveProgressText}` : ''}
            </small>
          </div>
          <span className="grow" />
          {staleOut && <span className="tag warn">{STEP_OUTPUT_COPY.staleTag}</span>}
          {step.pause_after && <span className="tag">{C.workspace.pauseAfterTag}</span>}
          <span className={cx('tag', st === 'done' ? 'ok' : st === 'running' ? 'run' : st === 'error' ? 'bad' : '')}>
            {STEP_STATUS[st]}
          </span>
          <ChevronDown size={15} className={cx('chev', open && 'up')} />
        </div>
        <AnimatePresence initial={false}>
          {open && (
            <motion.div
              className="step-b"
              initial={reduce ? false : { height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
              transition={reduce ? instant : expand}
            >
              <div className="step-inner">
                {state?.error && (
                  <div className="warnbox bad">
                    {state.error}
                    {unknown && state.unconfirmed_job_id && <div>{C.board.pendingJob(state.unconfirmed_job_id)}</div>}
                  </div>
                )}
                {st === 'running' && (jobProgress || state?.progress) && (
                  <div className="step-live-progress" role="status">
                    <div className="row between">
                      <span>{liveProgressText}</span>
                      {activeJob?.gpu && <span className="dim tabular">{activeJob.gpu}</span>}
                    </div>
                    <div className={cx('bar', jobProgress?.pct == null && 'indet')}>
                      <i style={{ width: jobProgress?.pct == null ? undefined : `${jobProgress.pct}%` }} />
                    </div>
                  </div>
                )}
                <div className="row wrap" inert={running}>
                  <input
                    type="text"
                    className="step-name"
                    value={step.name}
                    disabled={running}
                    onChange={e => onUpdateStep(prev => ({ ...prev, name: e.target.value }))}
                    aria-label={C.workspace.stepNameAria}
                  />
                  <Toggle on={step.enabled} onChange={v => onUpdateStep(prev => ({ ...prev, enabled: v }))}>
                    {C.workspace.enabled}
                  </Toggle>
                  <Toggle on={step.pause_after} onChange={v => onUpdateStep(prev => ({ ...prev, pause_after: v }))}>
                    {C.workspace.pauseAfterTag}
                  </Toggle>
                </div>
                <SourceFields step={step} steps={steps} run={run} disabled={running} onUpdateStep={onUpdateStep} />
                <NodeFields
                  run={run}
                  step={step}
                  steps={steps}
                  disabled={running}
                  onUpdateStep={onUpdateStep}
                  local={local}
                  onAct={onAct}
                />
                {run && hasOut && outputEditor && (
                  <StepOutput run={run} step={step} state={state!} disabled={running} editor={outputEditor} onAct={onAct} getRevision={getRevision} />
                )}
                <div className="row wrap step-actions">
                  {run && (
                    <>
                      <button
                        className="btn sm"
                        disabled={running}
                        onClick={() => onAct!(() => api.wf.retry(run.id, step.id, true, getRevision?.()), retryLabel)}
                      >
                        <RotateCcw size={13} />
                        {retryLabel}
                      </button>
                      <button
                        className="btn sm"
                        disabled={running}
                        onClick={() => onAct!(() => api.wf.retry(run.id, step.id, false, getRevision?.()), hasPartialCheckpoint ? C.board.resumeFromHere : C.workspace.runFromHereToast)}
                      >
                        <Play size={13} />
                        {hasPartialCheckpoint ? C.board.resumeFromHere : C.workspace.runFromHere}
                      </button>
                      {(hasPartialCheckpoint || unknown) && (
                        <button
                          className="btn sm ghost"
                          disabled={running}
                          onClick={() => void restart()}
                        >
                          <RotateCcw size={13} />
                          {C.board.restartStep}
                        </button>
                      )}
                    </>
                  )}
                  <span className="grow" />
                  <button className="iconbtn sm" disabled={running || idx === 0} onClick={() => onMove(-1)} aria-label={C.workspace.moveUpAria}>
                    <ArrowUp size={14} />
                  </button>
                  <button className="iconbtn sm" disabled={running || idx === steps.length - 1} onClick={() => onMove(1)} aria-label={C.workspace.moveDownAria}>
                    <ArrowDown size={14} />
                  </button>
                  <button
                    className="iconbtn sm"
                    disabled={running || (!!run && steps.length === 1)}
                    onClick={onRemove}
                    aria-label={C.workspace.deleteStepAria}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.li>
  )
}
