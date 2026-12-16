import { ArrowUpToLine, Play, Save } from 'lucide-react'
import type { WfDef, WfRun } from '../../../api/types'
import { AutoOffloadBadge, workflowUsesAutoOffload } from '../../../ui/OffloadField'
import { AGENT_COPY as C } from '../agentCopy'
import { StepIcon } from '../NodeCanvas'
import { WorkflowBoard } from '../WorkflowBoard'
import { StepCard } from './StepCard'
import { useDraftWorkflow } from './useDraftWorkflow'
import { WorkflowTopic } from './WorkflowTopic'
import { jumpToSection, type CarriedChat, type Selection } from './workflowTypes'

export function DraftCanvas({ tpl, draftGen, openRun, commitDraftRun, selection }: {
  tpl: WfDef
  draftGen: number
  openRun: (id: string, handoff?: CarriedChat) => void
  commitDraftRun: (gen: number, run: WfRun) => boolean
  selection: Selection
}) {
  const {
    data, wf, topic, setTopic, pending, starting, local,
    updateWorkflow, updateStep, remove, addStep, moveStep, start, agentBinding,
  } = useDraftWorkflow(tpl, draftGen, openRun, commitDraftRun, selection)

  return (
    <div className="run" inert={starting}>
      <div className="run-head glass">
        <div className="row between">
          <div className="run-title">
            <h2>{wf.name}</h2>
            <span className="tag">未保存</span>
            <span className="dim tabular">{wf.steps.length} 步</span>
          </div>
          <span className="grow" />
          <button
            className="btn sm ghost"
            disabled={starting || !wf.steps.length}
            onClick={() => void start(false)}
          >
            {pending === 'save' ? (
              <>
                <span className="spinner" />
                正在保存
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
                正在启动
              </>
            ) : (
              <>
                <Play size={13} />
                {C.agent.run.start}
              </>
            )}
          </button>
        </div>
        {wf.description && <p className="dim">{wf.description}</p>}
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
        <span className="lbl">添加步骤</span>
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
