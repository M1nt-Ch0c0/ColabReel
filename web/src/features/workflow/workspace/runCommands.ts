import { api, ApiError } from '../../../api/client'
import { normalizeWorkflowRun, toWorkflowDraftWire, type WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, STEP_OUTPUT_COPY } from '../agentCopy'
import { snapshotFingerprint, type AgentBinding } from '../agent/agentTypes'
import { getNavIntentSeq, openAgentDraft, openRun } from './workflowCommands'
import {
  applyRunCoordinatorOverlays, flushRunSaves, getRunCoordinator, hasPendingWrites,
  isStaleWorkflowRun, nextSettledStatus, notifyCoordinator, resumeCoordinatorQueue,
  serializeCoordinatorWrite, type RunCoordinator,
} from './runCoordinator'
import { receiveShotUpdate } from './shotUpdates'

export function canCommitAgentRefresh(params: {
  startEditGen: number
  liveEditGen: number
  startAckRev?: string
  liveAckRev?: string
  hasPending: boolean
  hasRetainedDraft: boolean
}): boolean {
  return params.liveEditGen === params.startEditGen
    && params.liveAckRev === params.startAckRev
    && !params.hasPending
    && !params.hasRetainedDraft
}

function active(runId: string) {
  const state = useStore.getState()
  return state.workspace === 'workflow' && state.wfRun?.id === runId ? state.wfRun : null
}

function acknowledge(entry: RunCoordinator, saved: WfRun) {
  if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
  entry.baseSnapshot = { topic: saved.topic, workflow: saved.workflow }
}

function project(entry: RunCoordinator, saved: WfRun) {
  const current = useStore.getState().wfRun
  if (current?.id === entry.runId && !isStaleWorkflowRun(saved, current)) {
    useStore.getState().setWfRun(applyRunCoordinatorOverlays(saved, entry))
  }
}

export function runCommands(run: WfRun) {
  const id = run.id
  const entry = getRunCoordinator(id)
  const getRevision = () => entry.acknowledgedRevision ?? active(id)?.editor_revision ?? run.editor_revision
  const setInlineDirty = (dirty: boolean) => { entry.dirtyInline = dirty }
  const current = () => !!active(id) && getRunCoordinator(id) === entry
  const claim = () => {
    if (!current() || entry.acting || entry.resolvingConflict) return false
    entry.acting = true
    entry.refreshSequence++
    notifyCoordinator(entry)
    return true
  }
  const release = () => {
    entry.acting = false
    notifyCoordinator(entry)
    resumeCoordinatorQueue(entry)
  }
  const beforeSend = () => flushRunSaves(id, { flushActiveInput: true })

  async function act(fn: () => Promise<{ run: WfRun }>, message?: string) {
    if (!claim()) return false
    const { toast, loadWf } = useStore.getState()
    try {
      if (active(id)?.status !== 'running' && !(await beforeSend())) return false
      if (!current()) return false
      const response = await fn()
      const saved = normalizeWorkflowRun(response.run)
      if (saved.id === id && !isStaleWorkflowRun(saved, active(id))) {
        acknowledge(entry, saved)
        project(entry, saved)
      }
      await loadWf()
      if (message) toast(message, 'ok')
      return true
    } catch (error) {
      toast(error instanceof Error ? error.message : C.workspace.actionFailed, 'err')
      return false
    } finally {
      release()
    }
  }

  const apply: AgentBinding['apply'] = async (next, revision, meta) => {
    if (!claim()) throw new ApiError(409, '', 'busy')
    try {
      const force = !!meta?.forceOverwrite
      const baseRevision = getRevision()
      if (entry.writing || (!force && (hasPendingWrites(entry) || entry.dirtyInline
          || (revision && baseRevision && revision !== baseRevision)))) {
        throw new ApiError(409, '', 'revision_conflict')
      }
      const startGen = entry.editGeneration
      const before = active(id)!
      const committed = await serializeCoordinatorWrite(entry, async () => {
        const saved = normalizeWorkflowRun((await api.wf.update(id, {
          topic: next.topic, workflow: toWorkflowDraftWire(next.workflow),
          if_revision: force ? baseRevision : (revision ?? baseRevision),
        })).run)
        acknowledge(entry, saved)
        if (startGen === entry.editGeneration) {
          entry.conflict = null
          entry.retainedDraft = undefined
          entry.pending.delete('config')
        } else if (entry.retainedDraft) {
          // A later local edit did not observe the assistant write. Keep both versions.
          entry.conflict = {
            local: entry.retainedDraft, remote: saved, base: { topic: before.topic, workflow: before.workflow },
          }
        }
        entry.status = nextSettledStatus(entry)
        project(entry, saved)
        const editor = { topic: saved.topic, workflow: saved.workflow }
        return {
          editor,
          token: { editorRevision: saved.editor_revision, localEditSequence: entry.localEditSequence, fingerprint: snapshotFingerprint(editor) },
        }
      })
      await useStore.getState().loadWf()
      return committed
    } finally {
      release()
    }
  }

  const refresh: AgentBinding['refresh'] = async () => {
    if (!current() || entry.acting || (!entry.conflict && hasPendingWrites(entry))) return
    const seq = ++entry.refreshSequence
    const startEditGen = entry.editGeneration
    const startAckRev = getRevision()
    const startShotGen = entry.shotEditGeneration
    const saved = normalizeWorkflowRun((await api.wf.run(id)).run)
    if (!current() || seq !== entry.refreshSequence || entry.shotEditGeneration !== startShotGen
        || isStaleWorkflowRun(saved, active(id))) return
    if (entry.conflict) {
      if (!entry.resolvingConflict && getRevision() === startAckRev) {
        entry.conflict = { ...entry.conflict, remote: saved }
        if (saved.editor_revision) entry.acknowledgedRevision = saved.editor_revision
        notifyCoordinator(entry)
      }
    } else if (canCommitAgentRefresh({
      startEditGen, liveEditGen: entry.editGeneration, startAckRev, liveAckRev: getRevision(),
      hasPending: hasPendingWrites(entry), hasRetainedDraft: !!entry.retainedDraft,
    })) {
      acknowledge(entry, saved)
      project(entry, saved)
      notifyCoordinator(entry)
      return { topic: saved.topic, workflow: saved.workflow }
    }
  }

  function execute(action?: Parameters<AgentBinding['run']>[0]) {
    const shown = run.step_states
    return act(() => {
      const live = active(id)!
      const rev = getRevision()
      if (action?.step_id) return api.wf.retry(id, action.step_id, action.single_step, rev)
      // A save during this click can invalidate the very edits being reviewed.
      // Give the user a chance to adopt them before a second, deliberate run.
      if (Object.entries(live.step_states).some(([sid, state]) =>
        state.review_version && !shown[sid]?.review_version)) {
        throw new Error(STEP_OUTPUT_COPY.reviewInputChanged)
      }
      if (live.status === 'paused') return api.wf.resume(id, rev)
      return api.wf.start(id, undefined, false, rev)
    }, !action && run.status !== 'paused' ? C.workspace.startToast : undefined)
  }

  const binding: AgentBinding = {
    editor: { workflow: run.workflow, topic: run.topic }, editorRevision: getRevision(),
    localEditSequence: entry.localEditSequence, runId: id, status: run.status,
    locked: entry.acting || entry.resolvingConflict,
    beforeSend, apply, refresh, getRevision, openRun, openDraft: openAgentDraft,
    isLifecycleCurrent: current, getNavIntentSeq,
    hasDirtyInlineEdit: () => entry.dirtyInline,
    getEditorToken: () => {
      const { topic, workflow } = active(id) ?? run
      return { editorRevision: getRevision(), localEditSequence: entry.localEditSequence, fingerprint: snapshotFingerprint({ topic, workflow }) }
    },
    run: execute,
    onShotUpdate: (update, output) => { if (update.run_id === id) receiveShotUpdate(update, output) },
  }
  return { binding, act, execute, setInlineDirty, getRevision }
}
