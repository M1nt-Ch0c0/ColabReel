import { ChevronRight, Pause, Play, Save, Square } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { api } from '../../../api/client'
import type { WfRun } from '../../../api/types'
import { copyText, cx } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { expand, instant } from '../../../ui/motion'
import { AGENT_COPY as C } from '../agentCopy'
import { ConflictNotice } from '../ConflictBar'
import type { RunAction } from '../WorkflowAssets'
import { FinalCut } from './FinalCut'
import { WorkflowDescription, type DescriptionEditMeta } from './WorkflowDescription'
import { WorkflowTopic } from './WorkflowTopic'
import {
  jumpToSection, partialStepProgress, RUN_TAG, RUN_ZH, type RunConflictState, type SaveStatus, type ShotEditConflict,
} from './workflowTypes'

interface RunHeaderProps {
  run: WfRun
  topic: string
  done: number
  running: boolean
  activeProgressText: string
  configSave: SaveStatus
  conflict: RunConflictState | null
  orphanedShotConflicts: ShotEditConflict[]
  logOpen: boolean
  reviewStepIds: string[]
  finalRid?: string
  onTopicChange: (value: string) => void
  onDescriptionChange: (value: string, meta?: DescriptionEditMeta) => void
  onDescriptionDirtyChange?: (dirty: boolean) => void
  onFlush: () => void
  onResolveConflict: (mode: 'rebase' | 'overwrite' | 'discard') => void
  onDismissOrphanedShots: () => void
  onToggleLog: () => void
  onOpenSaveTpl: () => void
  onAct: RunAction
  onReviewStep: (stepId: string) => void
  getRevision: () => string | undefined
}

export function RunHeader({
  run, topic, done, running, activeProgressText, configSave, conflict, orphanedShotConflicts,
  logOpen, reviewStepIds, finalRid, onTopicChange, onDescriptionChange, onDescriptionDirtyChange, onFlush, onResolveConflict,
  onDismissOrphanedShots, onToggleLog, onOpenSaveTpl, onAct, onReviewStep, getRevision,
}: RunHeaderProps) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const hasPartialResume = (run.status === 'error' || run.status === 'canceled')
    && run.workflow.steps.some(s => partialStepProgress(run.step_states[s.id]) !== null)

  return (
    <div className="run-head glass">
      <div className="run-head-bar">
        <div className="run-title">
          <div className="run-title-main">
            <h2>{run.workflow.name}</h2>
            <span className={cx('tag', RUN_TAG[run.status])}>{RUN_ZH[run.status]}</span>
            <span className="dim tabular">{C.workspace.stepProgress(done, run.workflow.steps.length)}</span>
          </div>
          {activeProgressText && (
            <span className="tag run tabular run-live-tag" role="status" title={activeProgressText}>
              {activeProgressText}
            </span>
          )}
        </div>
        <div className="run-actions">
          {configSave !== 'saved' && configSave !== 'conflict' && !running && (
            <button className="btn sm ghost" disabled={configSave === 'saving'} onClick={onFlush}>
              <Save size={13} />
              {configSave === 'saving' ? C.workspace.saving : configSave === 'error' ? C.workspace.resave : C.workspace.saveChanges}
            </button>
          )}
          <button className="btn sm ghost" onClick={onToggleLog}>{C.workspace.logsCount(run.logs.length)}</button>
          <button className="btn sm ghost" onClick={onOpenSaveTpl} disabled={running}>
            <Save size={13} />
            {C.workspace.saveAsTemplate}
          </button>
          {running ? (
            <button className="btn sm danger" onClick={() => onAct(() => api.wf.cancel(run.id), C.workspace.canceledToast)}>
              <Square size={13} />
              {C.workspace.cancelRun}
            </button>
          ) : run.status === 'paused' ? (
            <button className="btn sm primary" onClick={() => onAct(() => api.wf.resume(run.id, getRevision()))}>
              <Play size={13} />
              {C.workspace.resumeRun}
            </button>
          ) : (
            <button className="btn sm primary" onClick={() => onAct(() => api.wf.start(run.id, undefined, false, getRevision()), C.workspace.startToast)}>
              <Play size={13} />
              {run.status === 'done' ? C.workspace.rerun : hasPartialResume ? C.board.resumeRun : C.workspace.run}
            </button>
          )}
        </div>
      </div>
      <WorkflowDescription
        value={run.workflow.description}
        disabled={running}
        getRevision={getRevision}
        onChange={onDescriptionChange}
        onDirtyChange={onDescriptionDirtyChange}
      />
      <WorkflowTopic value={topic} disabled={running} onChange={onTopicChange} />
      <div
        className="run-prog"
        role="progressbar"
        aria-label={run.workflow.name}
        aria-valuenow={done}
        aria-valuemax={run.workflow.steps.length}
      >
        <i style={{ width: `${(done / Math.max(1, run.workflow.steps.length)) * 100}%` }} />
      </div>
      {conflict && !running && (
        <ConflictNotice
          message={conflict.base ? C.conflict.runTitle : C.conflict.runTitleNoBase}
          actions={
            <>
              {conflict.base && (
                <button type="button" className="btn sm primary" onClick={() => onResolveConflict('rebase')}>
                  {C.conflict.rebase}
                </button>
              )}
              <button type="button" className={conflict.base ? 'btn sm' : 'btn sm primary'} onClick={() => onResolveConflict('overwrite')}>
                {C.conflict.overwrite}
              </button>
              <button type="button" className="btn sm ghost" onClick={() => onResolveConflict('discard')}>
                {C.conflict.discard}
              </button>
            </>
          }
        />
      )}
      {orphanedShotConflicts.length > 0 && !running && (
        <ConflictNotice
          message={C.conflict.orphanedRunTitle(orphanedShotConflicts.length)}
          actions={
            <>
              <button
                type="button"
                className="btn sm"
                onClick={async () => {
                  const text = orphanedShotConflicts.map(item => item.localValue).filter(Boolean).join('\n\n')
                  const ok = await copyText(text)
                  toast(ok ? C.toast.copied : C.toast.copyFailed, ok ? 'ok' : 'err')
                }}
              >
                {C.conflict.copyLocal}
              </button>
              <button type="button" className="btn sm ghost" onClick={onDismissOrphanedShots}>
                {C.conflict.discardOrphaned}
              </button>
            </>
          }
        />
      )}
      {run.status === 'paused' && run.pause_reason && (
        <div className="warnbox wf-review">
          <Pause size={14} />
          <span>{run.pause_reason}</span>
          {(reviewStepIds.length ? reviewStepIds : [null]).map(stepId => {
            const label = run.workflow.steps.find(step => step.id === stepId)?.name?.trim() || stepId || ''
            return (
              <button
                key={stepId ?? 'details'}
                type="button"
                className="btn sm"
                onClick={() => stepId ? onReviewStep(stepId) : jumpToSection('workflow-details')}
              >
                {reviewStepIds.length > 1 ? C.board.reviewStep(label) : C.board.review}
                <ChevronRight size={13} />
              </button>
            )
          })}
        </div>
      )}
      {run.status === 'error' && run.error && <div className="warnbox bad">{run.error}</div>}
      {finalRid && <FinalCut id={finalRid} />}
      <AnimatePresence>
        {logOpen && (
          <motion.pre
            className="logbox sm"
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
            transition={reduce ? instant : expand}
          >
            {run.logs.join('\n')}
          </motion.pre>
        )}
      </AnimatePresence>
    </div>
  )
}
