import { ChevronRight, Plus, WandSparkles } from 'lucide-react'
import type { WfDef } from '../../../api/types'
import { AGENT_COPY as C } from '../agentCopy'
import { NODE_ICONS } from '../NodeCanvas'
import { blankWorkflow } from './workflowTypes'

export function WorkflowStart({ builtin, onOpen }: {
  builtin: WfDef[]
  onOpen: (d: WfDef, withAgent?: boolean) => void
}) {
  return (
    <section className="wf-start">
      <h2>{C.board.create}</h2>
      <p>{C.board.begin}</p>
      {builtin.map(template => (
        <button className="wf-example" key={template.id} onClick={() => onOpen(structuredClone(template))}>
          <span className="wf-example-title">
            {template.name}
            <ChevronRight size={16} />
          </span>
          <span className="wf-example-nodes">
            {template.steps.map(step => {
              const Icon = NODE_ICONS[step.type]
              return (
                <span key={step.id} title={step.name}>
                  <Icon size={15} />
                  {C.board.nodeTypes[step.type]}
                </span>
              )
            })}
          </span>
        </button>
      ))}
      <div className="row wrap wf-create">
        <button className="btn" onClick={() => onOpen(blankWorkflow())}>
          <Plus size={15} />
          {C.board.blank}
        </button>
        <button className="btn" onClick={() => onOpen(blankWorkflow(), true)}>
          <WandSparkles size={15} />
          {C.board.withAgent}
        </button>
      </div>
    </section>
  )
}
