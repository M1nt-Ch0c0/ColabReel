import { useCallback, useMemo, useState, useSyncExternalStore } from 'react'
import { api } from '../../api/client'
import { normalizeWorkflowDef } from '../../api/types'
import { assistantComposerScope, useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import { snapshotFingerprint, type AgentBinding } from './agent/agentTypes'
import { STAGE_BRIDGE_WAIT_MS, stageBridge } from './stageBridge'
import { WorkflowAgent } from './WorkflowAgent'
import { commitRemoteWorkflowRun } from './workspace/useRunSaveQueue'
import { blankWorkflow } from './workspace/workflowTypes'

const NOOP = () => {}

export function RootWorkflowAgent() {
  const ws = useStore(s => s.workspace)
  const open = useStore(s => s.assistantOpen)
  const setOpen = useStore(s => s.setAssistantOpen)
  const lockedBySheet = useStore(s => !!s.sheet)
  const wfRun = useStore(s => s.wfRun)
  const wfDraft = useStore(s => s.wfDraft)
  const [composerScope] = useState(assistantComposerScope)

  // Subscribes to stage registration and UI-visible stage snapshot transitions only.
  useSyncExternalStore(stageBridge.subscribe, stageBridge.getVersion)

  const openRunFromRoot = useCallback<AgentBinding['openRun']>(async (id, handoff, opts) => {
    const live = stageBridge.get()
    if (live && useStore.getState().workspace === 'workflow') {
      live.getBinding().openRun(id, handoff, opts)
      return
    }
    try {
      const { run } = await api.wf.run(id)
      commitRemoteWorkflowRun(run, { force: true })
      useStore.getState().setWfDraft(null)
      useStore.getState().setWorkspace('workflow')
    } catch (e) {
      useStore.getState().toast(e instanceof Error ? e.message : C.workspace.openRunFailed, 'err')
    }
  }, [])

  const blank = useMemo(() => blankWorkflow(), [])

  if (ws !== 'workflow') {
    const label = C.agent.workspace[ws]
    const composerBinding: AgentBinding = {
      editor: { topic: '', workflow: { id: '', name: label, description: '', steps: [] } },
      workspace: ws,
      composerScope,
      locked: lockedBySheet,
      apply: async next => next,
      openRun: openRunFromRoot,
      run: NOOP,
    }
    return (
      <WorkflowAgent
        binding={composerBinding}
        selected=""
        clearSelection={NOOP}
        open={open}
        setOpen={setOpen}
      />
    )
  }

  const adapter = stageBridge.get()
  const adapterMatchesStore = !!adapter && (
    (wfRun && adapter.kind === 'workflow_run' && adapter.stageKey === wfRun.id)
    || (!wfRun && wfDraft && adapter.kind === 'workflow_draft' && adapter.stageKey === wfDraft.draftId)
    || (!wfRun && !wfDraft && adapter.kind === 'workflow_start')
  )

  if (adapterMatchesStore && adapter) {
    const selection = adapter.getSelection()
    return (
      <WorkflowAgent
        binding={adapter.getBinding()}
        selected={selection.selected}
        selectedShot={selection.selectedShot}
        clearSelection={selection.clearSelection}
        open={open}
        setOpen={setOpen}
      />
    )
  }

  if (wfRun) {
    const runId = wfRun.id
    const provisionalRunBinding: AgentBinding = {
      editor: { workflow: wfRun.workflow, topic: wfRun.topic },
      editorRevision: wfRun.editor_revision,
      runId,
      status: wfRun.status,
      locked: true,
      apply: async (next, revision, meta) => {
        const live = await stageBridge.waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, STAGE_BRIDGE_WAIT_MS)
        if (live) return live.getBinding().apply(next, revision, meta)
        return next
      },
      refresh: async () => {
        const live = await stageBridge.waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, STAGE_BRIDGE_WAIT_MS)
        return live?.getBinding().refresh?.()
      },
      onShotUpdate: (update, output) => {
        const live = stageBridge.get(runId)
        if (live) {
          live.getBinding().onShotUpdate?.(update, output)
          return
        }
        void stageBridge
          .waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, STAGE_BRIDGE_WAIT_MS)
          .then(ready => ready?.getBinding().onShotUpdate?.(update, output))
      },
      openRun: openRunFromRoot,
      run: req => {
        void stageBridge
          .waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, STAGE_BRIDGE_WAIT_MS)
          .then(ready => ready?.getBinding().run(req))
      },
    }
    return (
      <WorkflowAgent
        binding={provisionalRunBinding}
        selected=""
        clearSelection={NOOP}
        open={open}
        setOpen={setOpen}
      />
    )
  }

  if (wfDraft) {
    const draftId = wfDraft.draftId
    const provisionalDraftBinding: AgentBinding = {
      editor: { workflow: wfDraft.workflow, topic: wfDraft.topic },
      draftId,
      locked: true,
      pendingAction: wfDraft.pendingAction,
      consumePendingAction: () => {
        useStore.getState().updateWfDraft(prev => (
          prev && prev.draftId === draftId && prev.pendingAction
            ? { ...prev, pendingAction: null }
            : prev
        ))
      },
      apply: async (next, revision, meta) => {
        const live = await stageBridge.waitFor(a => a.kind === 'workflow_draft' && a.stageKey === draftId, STAGE_BRIDGE_WAIT_MS)
        if (live) return live.getBinding().apply(next, revision, meta)
        const normalizedWf = normalizeWorkflowDef(next.workflow)
        const normalizedEditor = { topic: next.topic, workflow: normalizedWf }
        useStore.getState().updateWfDraft(prev => (
          prev && prev.draftId === draftId
            ? { ...prev, workflow: normalizedWf, topic: next.topic }
            : prev
        ))
        return {
          editor: normalizedEditor,
          token: { fingerprint: snapshotFingerprint(normalizedEditor) },
        }
      },
      openRun: openRunFromRoot,
      run: req => {
        void stageBridge
          .waitFor(a => a.kind === 'workflow_draft' && a.stageKey === draftId, STAGE_BRIDGE_WAIT_MS)
          .then(ready => ready?.getBinding().run(req))
      },
    }
    return (
      <WorkflowAgent
        binding={provisionalDraftBinding}
        selected=""
        clearSelection={NOOP}
        open={open}
        setOpen={setOpen}
      />
    )
  }

  const loadingBinding: AgentBinding = {
    editor: { topic: '', workflow: blank },
    locked: true,
    apply: async next => next,
    openRun: openRunFromRoot,
    run: NOOP,
  }
  return (
    <WorkflowAgent
      binding={loadingBinding}
      selected=""
      clearSelection={NOOP}
      open={open}
      setOpen={setOpen}
    />
  )
}
