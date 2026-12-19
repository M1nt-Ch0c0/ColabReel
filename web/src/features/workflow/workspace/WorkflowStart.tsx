import { ChevronRight, Plus, WandSparkles } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { normalizeWorkflowDef, type WfDef } from '../../../api/types'
import { requestId as newRequestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import { NODE_ICONS } from '../NodeCanvas'
import { useRegisterStageBridge } from '../stageBridge'
import type { AgentBinding } from '../WorkflowAgent'
import {
  blankWorkflow, type OpenRunOptions, type OpenTplOptions, type Selection,
} from './workflowTypes'

const NOOP = () => {}

export function WorkflowStart({ builtin, navGen, isNavGenCurrent, getExplicitNavSeq, onOpen, openRun }: {
  builtin: WfDef[]
  navGen: number
  isNavGenCurrent: (gen: number) => boolean
  getExplicitNavSeq: () => number
  onOpen: (d: WfDef, withAgent?: boolean, opts?: OpenTplOptions) => void
  openRun: (id: string, opts?: OpenRunOptions) => void
  selection?: Selection
}) {
  const [mountNavGen] = useState(navGen)
  const mountedRef = useRef(true)
  const locked = useStore(s => !!s.sheet)
  const blank = useMemo(() => blankWorkflow(), [])

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const binding = useMemo<AgentBinding>(() => ({
    editor: { topic: '', workflow: blank },
    locked,
    isLifecycleCurrent: () => mountedRef.current && isNavGenCurrent(mountNavGen),
    getNavIntentSeq: getExplicitNavSeq,
    apply: async (next, _revision, meta) => {
      const draftId = newRequestId()
      const draftWorkflow = normalizeWorkflowDef({ ...next.workflow, default_topic: next.topic })
      const draftEditor = { topic: next.topic, workflow: draftWorkflow }
      const pendingAction = meta?.runRequest && meta.exchangeId
        ? { exchangeId: meta.exchangeId, action: meta.runRequest, fingerprint: snapshotFingerprint(draftEditor) }
        : null
      onOpen(draftWorkflow, true, { draftId, topic: next.topic, pendingAction })
      return {
        editor: draftEditor,
        draftId,
        token: { localEditSequence: 0, fingerprint: snapshotFingerprint(draftEditor) },
      }
    },
    openRun,
    openDraft: (workflow, opts) => onOpen(workflow, false, opts),
    run: NOOP,
  }), [blank, getExplicitNavSeq, isNavGenCurrent, locked, mountNavGen, onOpen, openRun])

  useRegisterStageBridge({
    kind: 'workflow_start',
    stageKey: 'workflow_start',
    binding,
    selected: '',
    clearSelection: NOOP,
  })

  return (
    <section className="wf-start">
      <h2>{C.board.create}</h2>
      <p>{C.board.begin}</p>
      {builtin.map(template => (
        <button className="wf-example" key={template.id} onClick={() => onOpen(structuredClone(template))}>
          <span className="wf-example-title">{template.name}<ChevronRight size={16} /></span>
          <span className="wf-example-nodes">
            {template.steps.map(step => {
              const Icon = NODE_ICONS[step.type]
              return <span key={step.id} title={step.name}><Icon size={15} />{C.board.nodeTypes[step.type]}</span>
            })}
          </span>
        </button>
      ))}
      <div className="row wrap wf-create">
        <button className="btn" onClick={() => onOpen(blankWorkflow())}><Plus size={15} />{C.board.blank}</button>
        <button className="btn" onClick={() => onOpen(blankWorkflow(), true)}><WandSparkles size={15} />{C.board.withAgent}</button>
      </div>
    </section>
  )
}
