import { useCallback, useMemo, useSyncExternalStore } from 'react'
import { api, ApiError } from '../../api/client'
import { normalizeWorkflowDef, type WfRun } from '../../api/types'
import { useStore, type WfDraftState } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import { snapshotFingerprint, type AgentBinding } from './agent/agentTypes'
import { STAGE_BRIDGE_WAIT_MS, stageBridge, type StageBridge } from './stageBridge'
import { WorkflowAgent } from './WorkflowAgent'
import { commitRemoteWorkflowRun } from './workspace/useRunSaveQueue'
import { workflowLink } from './workspace/workflowNavigation'
import { blankWorkflow } from './workspace/workflowTypes'

const NOOP = () => {}

export function createOpenRunFromRoot(
  bridge: StageBridge = stageBridge,
  waitMs = STAGE_BRIDGE_WAIT_MS,
): AgentBinding['openRun'] {
  return async (id, opts) => {
    if (useStore.getState().workspace === 'workflow') {
      const live = bridge.get() ?? await bridge.waitFor(() => true, waitMs)
      if (live && useStore.getState().workspace === 'workflow') {
        live.getBinding().openRun(id, opts)
        return
      }
    }
    if (opts?.guard && !opts.guard()) return
    try {
      const { run } = await api.wf.run(id)
      if (opts?.guard && !opts.guard()) return
      commitRemoteWorkflowRun(run, { force: true })
      useStore.getState().setWfDraft(null)
      useStore.getState().setWorkspace('workflow')
      workflowLink(run.id, '')
    } catch (e) {
      useStore.getState().toast(e instanceof Error ? e.message : C.workspace.openRunFailed, 'err')
    }
  }
}

export function createOpenDraftFromRoot(
  bridge: StageBridge = stageBridge,
  waitMs = STAGE_BRIDGE_WAIT_MS,
): NonNullable<AgentBinding['openDraft']> {
  return async (workflow, opts) => {
    if (useStore.getState().workspace === 'workflow') {
      const live = bridge.get() ?? await bridge.waitFor(() => true, waitMs)
      const openDraft = live?.getBinding().openDraft
      if (openDraft && useStore.getState().workspace === 'workflow') {
        await openDraft(workflow, opts)
        return
      }
    }
    const normalized = normalizeWorkflowDef(workflow)
    useStore.getState().setWfRun(null)
    useStore.getState().setWfDraft({
      draftId: opts.draftId,
      workflow: normalized,
      topic: opts.topic ?? normalized.default_topic ?? '',
      pendingAction: opts.pendingAction ?? null,
    })
    useStore.getState().setWorkspace('workflow')
    workflowLink()
  }
}

export function createProvisionalRunBinding(
  wfRun: WfRun,
  openRun: AgentBinding['openRun'],
  bridge: StageBridge = stageBridge,
  waitMs = STAGE_BRIDGE_WAIT_MS,
  openDraft?: AgentBinding['openDraft'],
): AgentBinding {
  const runId = wfRun.id
  return {
    editor: { workflow: wfRun.workflow, topic: wfRun.topic },
    editorRevision: wfRun.editor_revision,
    runId,
    status: wfRun.status,
    locked: true,
    apply: async (next, revision, meta) => {
      const live = await bridge.waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, waitMs)
      if (!live) throw new ApiError(409, '', 'busy')
      return live.getBinding().apply(next, revision, meta)
    },
    refresh: async () => {
      const live = await bridge.waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, waitMs)
      return live?.getBinding().refresh?.()
    },
    onShotUpdate: (update, output) => {
      if (update.run_id !== runId) return
      const live = bridge.get(runId)
      if (live) {
        live.getBinding().onShotUpdate?.(update, output)
        return
      }
      void bridge
        .waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, waitMs)
        .then(ready => ready?.getBinding().onShotUpdate?.(update, output))
    },
    openRun,
    openDraft,
    run: req => {
      void bridge
        .waitFor(a => a.kind === 'workflow_run' && a.stageKey === runId, waitMs)
        .then(ready => ready?.getBinding().run(req))
    },
  }
}

export function createProvisionalDraftBinding(
  wfDraft: WfDraftState,
  openRun: AgentBinding['openRun'],
  bridge: StageBridge = stageBridge,
  waitMs = STAGE_BRIDGE_WAIT_MS,
  openDraft?: AgentBinding['openDraft'],
): AgentBinding {
  const draftId = wfDraft.draftId
  return {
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
      const live = await bridge.waitFor(a => a.kind === 'workflow_draft' && a.stageKey === draftId, waitMs)
      if (live) return live.getBinding().apply(next, revision, meta)
      const cur = useStore.getState().wfDraft
      if (!cur || cur.draftId !== draftId) {
        throw new ApiError(409, '', 'busy')
      }
      const normalizedWf = normalizeWorkflowDef(next.workflow)
      const normalizedEditor = { topic: next.topic, workflow: normalizedWf }
      let committed = false
      useStore.getState().updateWfDraft(prev => {
        if (!prev || prev.draftId !== draftId) return prev
        committed = true
        return { ...prev, workflow: normalizedWf, topic: next.topic }
      })
      if (!committed) throw new ApiError(409, '', 'busy')
      return {
        editor: normalizedEditor,
        token: { fingerprint: snapshotFingerprint(normalizedEditor) },
      }
    },
    openRun,
    openDraft,
    run: req => {
      void bridge
        .waitFor(a => a.kind === 'workflow_draft' && a.stageKey === draftId, waitMs)
        .then(ready => ready?.getBinding().run(req))
    },
  }
}

export function RootWorkflowAgent() {
  const ws = useStore(s => s.workspace)
  const open = useStore(s => s.assistantOpen)
  const setOpen = useStore(s => s.setAssistantOpen)
  const lockedBySheet = useStore(s => !!s.sheet)
  const wfRun = useStore(s => s.wfRun)
  const wfDraft = useStore(s => s.wfDraft)

  // Subscribes to stage registration and UI-visible stage snapshot transitions only.
  useSyncExternalStore(stageBridge.subscribe, stageBridge.getVersion)

  const openRunFromRoot = useCallback<AgentBinding['openRun']>(
    (id, opts) => createOpenRunFromRoot()(id, opts),
    [],
  )
  const openDraftFromRoot = useCallback<NonNullable<AgentBinding['openDraft']>>(
    (workflow, opts) => createOpenDraftFromRoot()(workflow, opts),
    [],
  )

  const blank = useMemo(() => blankWorkflow(), [])

  if (ws !== 'workflow') {
    const label = C.agent.workspace[ws]
    const composerBinding: AgentBinding = {
      editor: { topic: '', workflow: { id: '', name: label, description: '', steps: [] } },
      workspace: ws,
      locked: lockedBySheet,
      apply: async next => next,
      openRun: openRunFromRoot,
      openDraft: openDraftFromRoot,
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
    return (
      <WorkflowAgent
        binding={createProvisionalRunBinding(wfRun, openRunFromRoot, stageBridge, STAGE_BRIDGE_WAIT_MS, openDraftFromRoot)}
        selected=""
        clearSelection={NOOP}
        open={open}
        setOpen={setOpen}
      />
    )
  }

  if (wfDraft) {
    return (
      <WorkflowAgent
        binding={createProvisionalDraftBinding(wfDraft, openRunFromRoot, stageBridge, STAGE_BRIDGE_WAIT_MS, openDraftFromRoot)}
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
    openDraft: openDraftFromRoot,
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
