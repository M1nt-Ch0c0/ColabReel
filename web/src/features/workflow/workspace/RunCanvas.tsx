import { ArrowUpToLine } from 'lucide-react'
import { useState } from 'react'
import { api } from '../../../api/client'
import { toWorkflowTemplateWire, type WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { NamePrompt } from '../../../ui/NamePrompt'
import { AutoOffloadBadge, workflowUsesAutoOffload } from '../../../ui/OffloadField'
import { AGENT_COPY as C } from '../agentCopy'
import { activeStepJob, formatStepLiveProgress, StepIcon } from '../NodeCanvas'
import { WorkflowBoard } from '../WorkflowBoard'
import { RunHeader } from './RunHeader'
import { StepCard } from './StepCard'
import { useRunEditor } from './useRunEditor'
import { isStaleStepOutput, jumpToSection, pausedReviewStepIds, type CarriedChat, type OpenRunOptions, type Selection } from './workflowTypes'

export function RunCanvas({ run, openRun, selection, carriedChat, consumePendingAction, clearCarriedChat }: {
  run: WfRun
  openRun: (id: string, handoff?: CarriedChat, opts?: OpenRunOptions) => void
  selection: Selection
  carriedChat?: CarriedChat | null
  consumePendingAction?: () => void
  clearCarriedChat?: () => void
}) {
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const appStatus = useStore(s => s.status)

  const [savingTpl, setSavingTpl] = useState(false)
  const [logOpen, setLogOpen] = useState(false)
  const [reviewExpand, setReviewExpand] = useState<{ stepId: string; seq: number } | null>(null)

  const {
    data, topic, updateTopic, updateDescription, setInlineDirty, acting, running, queue, conflict, orphanedShotConflicts,
    dismissOrphanedShotConflicts, resolveConflict, act,
    updateWorkflow, updateStep, remove, addStep, moveStep,
    agentBinding, outputEditor, getRevision,
  } = useRunEditor(run, openRun, selection, carriedChat, consumePendingAction, clearCarriedChat)

  const saveTpl = async (name: string) => {
    try {
      await api.wf.saveTemplate(toWorkflowTemplateWire({
        name,
        description: run.workflow.description,
        default_topic: topic,
        steps: run.workflow.steps,
        ...(run.workflow.variables ? { variables: run.workflow.variables } : {}),
      }))
      toast(C.workspace.templateSaved, 'ok')
      void loadWf()
    } catch (e) {
      toast(e instanceof Error ? e.message : C.workspace.saveFailed, 'err')
    }
    setSavingTpl(false)
  }

  const done = run.workflow.steps.filter(s => ['done', 'skipped'].includes(run.step_states[s.id]?.status)).length
  const finalRid = [...run.workflow.steps]
    .reverse()
    .map(s => {
      const st = run.step_states[s.id]
      return st?.status === 'done' && !isStaleStepOutput(st) ? st.output?.final_round_id : undefined
    })
    .find(Boolean) as string | undefined
  const reviewStepIds = pausedReviewStepIds(run)
  const activeStep = running
    ? run.workflow.steps.find(s => run.step_states[s.id]?.status === 'running' || run.current_step_id === s.id)
    : undefined
  const activeState = activeStep ? run.step_states[activeStep.id] : undefined
  const activeJob = activeStep ? activeStepJob(activeStep, appStatus, run.id, activeState?.active_job_id) : null
  const activeProgressText = running
    ? formatStepLiveProgress(activeState?.progress, activeJob?.progress, { preparing: activeState?.progress_preparing })
    : ''

  return (
    <div className="run" inert={acting}>
      <RunHeader
        run={run}
        topic={topic}
        done={done}
        running={running}
        activeProgressText={activeProgressText}
        configSave={queue.status}
        conflict={conflict}
        orphanedShotConflicts={orphanedShotConflicts}
        logOpen={logOpen}
        reviewStepIds={reviewStepIds}
        finalRid={finalRid}
        onTopicChange={updateTopic}
        onDescriptionChange={updateDescription}
        onDescriptionDirtyChange={setInlineDirty}
        onFlush={() => void queue.flush({ flushActiveInput: true })}
        onResolveConflict={mode => void resolveConflict(mode)}
        onDismissOrphanedShots={() => dismissOrphanedShotConflicts()}
        onToggleLog={() => setLogOpen(v => !v)}
        onOpenSaveTpl={() => setSavingTpl(true)}
        onAct={act}
        getRevision={getRevision}
        onReviewStep={stepId => {
          selection.select(stepId)
          setReviewExpand(prev => ({ stepId, seq: (prev?.seq ?? 0) + 1 }))
          const el = document.getElementById(`workflow-step-${stepId}`)
          if (el) {
            el.focus({ preventScroll: true })
            el.scrollIntoView({ block: 'start' })
          } else {
            jumpToSection('workflow-details')
          }
        }}
      />

      <WorkflowBoard
        selection={selection}
        run={run}
        onAct={act}
        remove={remove}
        updateWorkflow={updateWorkflow}
        updateStep={updateStep}
        binding={agentBinding}
        getRevision={getRevision}
      />

      <div className="wf-step-heading">
        <h3 id="workflow-details" tabIndex={-1}>{C.board.details}</h3>
        <button className="btn sm ghost" onClick={() => jumpToSection('workflow-graph')}>
          <ArrowUpToLine size={14} />
          {C.board.back}
        </button>
      </div>

      <ul className="workflow-step-details" aria-label={C.board.details}>
        {run.workflow.steps.map((s, i) => (
          <StepCard
            key={s.id}
            run={run}
            step={s}
            idx={i}
            state={run.step_states[s.id]}
            pausedTarget={reviewStepIds.includes(s.id)}
            expandSignal={reviewExpand?.stepId === s.id ? reviewExpand.seq : 0}
            select={selection.select}
            onUpdateStep={updater => updateStep(s.id, updater)}
            onMove={d => moveStep(i, d)}
            onRemove={() => remove(s.id)}
            onAct={act}
            outputEditor={outputEditor}
            getRevision={getRevision}
          />
        ))}
      </ul>

      {!running && (
        <div className="add-step glass">
          <span className="lbl">{C.workspace.addStep}</span>
          <div className="chips">
            {data.step_catalog.map(c => (
              <button
                key={c.type}
                className="chip"
                disabled={run.workflow.steps.length >= 32}
                title={c.hint}
                onClick={() => addStep(c.type)}
              >
                <StepIcon type={c.type} />
                {c.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {workflowUsesAutoOffload(run.workflow.steps) && <AutoOffloadBadge className="wf-offload-footer" />}

      {savingTpl && (
        <NamePrompt
          title={C.workspace.saveAsTemplate}
          initial={run.workflow.name}
          onClose={() => setSavingTpl(false)}
          onSubmit={saveTpl}
        />
      )}
    </div>
  )
}
