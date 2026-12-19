import { ArrowUpToLine, Play, Save } from 'lucide-react'
import type { WfDef, WfRun } from '../../../api/types'
import { AutoOffloadBadge, workflowUsesAutoOffload } from '../../../ui/OffloadField'
import { AGENT_COPY as C } from '../agentCopy'
import { StepIcon } from '../NodeCanvas'
import { WorkflowBoard } from '../WorkflowBoard'
import { StepCard } from './StepCard'
import { useDraftWorkflow } from './useDraftWorkflow'
import { WorkflowDescription } from './WorkflowDescription'
import { WorkflowTopic } from './WorkflowTopic'
import type { OpenDraftOptions } from '../agent/agentTypes'
import { jumpToSection, type OpenRunOptions, type PendingRunAction, type Selection } from './workflowTypes'

export function DraftCanvas({
  tpl, draftGen, initialDraftId, pendingAction, consumePendingAction,
  isNavGenCurrent, getExplicitNavSeq, openRun, openDraft, commitDraftRun, selection,
}: {
  tpl: WfDef
  draftGen: number
  initialDraftId?: string
  pendingAction?: PendingRunAction | null
  consumePendingAction?: () => void
  isNavGenCurrent?: (gen: number) => boolean
  getExplicitNavSeq?: () => number
  openRun: (id: string, opts?: OpenRunOptions) => void
  openDraft?: (workflow: WfDef, opts: OpenDraftOptions) => void | Promise<void>
  commitDraftRun: (gen: number, run: WfRun) => boolean
  selection: Selection
}) {
  const {
    data, wf, topic, setTopic, pending, starting, local, setInlineDirty,
    updateWorkflow, updateStep, remove, addStep, moveStep, start, agentBinding,
  } = useDraftWorkflow(tpl, draftGen, openRun, commitDraftRun, selection, {
    initialDraftId,
    pendingAction,
    consumePendingAction,
    isNavGenCurrent,
    getExplicitNavSeq,
    openDraft,
  })

  return (
    <div className="run" inert={starting}>
      <div className="run-head glass">
        <div className="run-head-bar">
          <div className="run-title">
            <div className="run-title-main">
              <h2>{wf.name}</h2>
              <span className="tag">{C.workspace.unsavedTag}</span>
              <span className="dim tabular">{C.workspace.stepCount(wf.steps.length)}</span>
            </div>
          </div>
          <div className="run-actions">
            <button
              className="btn sm ghost"
              disabled={starting || !wf.steps.length}
              onClick={() => void start(false)}
            >
              {pending === 'save' ? (
                <>
                  <span className="spinner" />
                  {C.workspace.saving}
                </>
              ) : (
                <>
                  <Save size={13} />
                  {C.board.saveDraft}
                </>
              )}
            </button>
            <button
              className="btn sm primary"
              disabled={starting || !wf.steps.some(s => s.enabled)}
              onClick={() => void start()}
            >
              {pending === 'run' ? (
                <>
                  <span className="spinner" />
                  {C.workspace.starting}
                </>
              ) : (
                <>
                  <Play size={13} />
                  {C.agent.run.start}
                </>
              )}
            </button>
          </div>
        </div>
        <WorkflowDescription
          value={wf.description}
          disabled={starting}
          onChange={description => updateWorkflow(prev => ({ ...prev, description }))}
          onDirtyChange={setInlineDirty}
        />
        <WorkflowTopic value={topic} onChange={setTopic} />
      </div>

      <WorkflowBoard
        selection={selection}
        updateWorkflow={updateWorkflow}
        updateStep={updateStep}
        local={local}
        remove={remove}
        binding={agentBinding}
      />

      {!!wf.steps.length && (
        <div className="wf-step-heading">
          <h3 id="workflow-details" tabIndex={-1}>{C.board.details}</h3>
          <button className="btn sm ghost" onClick={() => jumpToSection('workflow-graph')}>
            <ArrowUpToLine size={14} />
            {C.board.back}
          </button>
        </div>
      )}

      <ul className="workflow-step-details" aria-label={C.board.details}>
        {wf.steps.map((step, i) => (
          <StepCard
            key={step.id}
            draft={wf}
            step={step}
            idx={i}
            select={selection.select}
            local={local(step.id)}
            onUpdateStep={updater => updateStep(step.id, updater)}
            onMove={d => moveStep(i, d)}
            onRemove={() => remove(step.id)}
          />
        ))}
      </ul>

      <div className="add-step glass">
        <span className="lbl">{C.workspace.addStep}</span>
        <div className="chips">
          {data.step_catalog.map(c => (
            <button
              key={c.type}
              className="chip"
              disabled={wf.steps.length >= 32}
              title={c.hint}
              onClick={() => addStep(c.type)}
            >
              <StepIcon type={c.type} />
              {c.label}
            </button>
          ))}
        </div>
      </div>

      {workflowUsesAutoOffload(wf.steps) && <AutoOffloadBadge className="wf-offload-footer" />}
    </div>
  )
}
