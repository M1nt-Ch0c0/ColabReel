import { useCallback, useSyncExternalStore } from 'react'
import { useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import type { AgentBinding } from './agent/agentTypes'
import { WorkflowAgent } from './WorkflowAgent'
import { draftCommands } from './workspace/draftCommands'
import { runCommands } from './workspace/runCommands'
import { getRunCoordinator, subscribeRunCoordinator } from './workspace/runCoordinator'
import { useWorkflowSession } from './workspace/useWorkflowNavigation'
import { useWorkflowRunPolling } from './workspace/useWorkflowRunPolling'
import { openAgentDraft, openRun, selectNode, startBinding, useWorkflowView } from './workspace/workflowCommands'

const clearSelection = () => selectNode('')

export function RootWorkflowAgent() {
  const ws = useStore(s => s.workspace)
  const open = useStore(s => s.assistantOpen)
  const setOpen = useStore(s => s.setAssistantOpen)
  const lockedBySheet = useStore(s => !!s.sheet)
  const run = useStore(s => s.wfRun)
  const draft = useStore(s => s.wfDraft)
  const loaded = useStore(s => !!s.wfData)
  const view = useWorkflowView()
  useWorkflowSession()
  useWorkflowRunPolling(ws === 'workflow' ? run?.id : undefined, run?.status)
  const id = run?.id
  const subscribe = useCallback((listen: () => void) => id ? subscribeRunCoordinator(id, listen) : () => {}, [id])
  const snapshot = useCallback(() => id ? getRunCoordinator(id).version : 0, [id])
  useSyncExternalStore(subscribe, snapshot, snapshot)

  let binding: AgentBinding
  if (ws !== 'workflow') {
    binding = {
      editor: { topic: '', workflow: { id: '', name: C.agent.workspace[ws], description: '', steps: [] } },
      workspace: ws, locked: lockedBySheet, apply: async next => next,
      openRun, openDraft: openAgentDraft, run: async () => false,
    }
  } else if (run) {
    binding = runCommands(run).binding
  } else if (draft) {
    binding = draftCommands(draft).binding
  } else {
    binding = startBinding(lockedBySheet || view.opening || !loaded)
  }
  const selected = binding.editor.workflow.steps.find(step => step.id === view.selected)?.id ?? ''
  const output = selected && run?.step_states[selected]?.output
  const rows = output && (output.scenes ?? output.items)
  const selectedShot = view.shot?.stepId === selected && Array.isArray(rows)
    && rows.some(row => row?.shot_id === view.shot?.id) ? view.shot : undefined
  return (
    <WorkflowAgent
      binding={binding}
      selected={selected}
      selectedShot={selectedShot}
      clearSelection={clearSelection}
      open={open}
      setOpen={setOpen}
    />
  )
}
