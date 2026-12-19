import { create } from 'zustand'
import { api, ApiError } from '../../../api/client'
import { normalizeWorkflowDef, normalizeWorkflowRun, type WfDef, type WfRun } from '../../../api/types'
import { requestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { snapshotFingerprint, type AgentBinding, type OpenRunOptions } from '../agent/agentTypes'
import {
  applyRunCoordinatorOverlays, flushRunSaves, getRunCoordinator, isStaleWorkflowRun,
  pickFresherWorkflowRun, observeRemoteRun,
} from './runCoordinator'
import { workflowLink } from './workflowNavigation'
import { blankWorkflow, type OpenTplOptions } from './workflowTypes'

type View = {
  selected: string
  shot?: { stepId: string; id: string; n: number }
  library: boolean
  opening: boolean
}
export const useWorkflowView = create<View>(() => ({ selected: '', library: false, opening: false }))
export function selectNode(selected: string) {
  useWorkflowView.setState({ selected, shot: undefined })
}
export function selectShot(stepId: string, id: string, n: number) {
  useWorkflowView.setState({ selected: stepId, shot: { stepId, id, n } })
}

let navigation = 0
let explicitIntent = 0
let active: AbortController | undefined
export const getNavIntentSeq = () => explicitIntent
export const getNavigation = () => navigation

function beginNavigation(explicit: boolean) {
  if (explicit) ++explicitIntent
  active?.abort()
  active = undefined
  return ++navigation
}

export function leaveWorkflow() {
  beginNavigation(true)
  useWorkflowView.setState({ opening: false })
  workflowLink()
}

function showRun(incoming: WfRun, node = '') {
  observeRemoteRun(incoming.id, incoming)
  const run = applyRunCoordinatorOverlays(incoming)
  const selected = run.workflow.steps.some(step => step.id === node) ? node : ''
  useWorkflowView.setState({ selected, shot: undefined, library: false })
  useStore.getState().setWfRun(run)
  useStore.getState().setWorkspace('workflow')
  workflowLink(run.id, selected)
}

export async function openDraft(workflow: WfDef, opts: OpenTplOptions = {}, withAgent = false) {
  const seq = beginNavigation(!opts.draftId)
  useWorkflowView.setState({ opening: false })
  const previous = useStore.getState().wfRun?.id
  if (previous) await flushRunSaves(previous, { flushActiveInput: true })
  if (navigation !== seq) return
  const normalized = normalizeWorkflowDef(workflow)
  const draftId = opts.draftId || requestId()
  const store = useStore.getState()
  const existing = store.wfDraft?.draftId === draftId ? store.wfDraft : null
  useWorkflowView.setState({ selected: '', shot: undefined, library: false })
  store.setWfDraft(existing ?? {
    draftId, workflow: normalized, topic: opts.topic ?? normalized.default_topic ?? '',
    pendingAction: opts.pendingAction ?? null,
  })
  store.setWorkspace('workflow')
  if (withAgent) store.setAssistantOpen(true)
  workflowLink()
  return draftId
}

export async function openRun(id: string, opts?: OpenRunOptions & { stepId?: string }) {
  if (opts?.guard && !opts.guard()) return
  const seq = beginNavigation(!opts?.auto)
  const controller = active = new AbortController()
  useWorkflowView.setState({ opening: true })
  try {
    const previous = useStore.getState().wfRun?.id
    if (previous) await flushRunSaves(previous, { flushActiveInput: true })
    if (seq !== navigation || controller.signal.aborted || (opts?.guard && !opts.guard())) return
    const entry = getRunCoordinator(id)
    const { editGeneration, shotEditGeneration, acknowledgedRevision } = entry
    const fetched = pickFresherWorkflowRun((await api.wf.run(id, controller.signal)).run)
    if (seq !== navigation || controller.signal.aborted || (opts?.guard && !opts.guard())) return
    const live = getRunCoordinator(id)
    const current = useStore.getState().wfRun
    const edited = live.editGeneration !== editGeneration || live.shotEditGeneration !== shotEditGeneration
      || (!!acknowledgedRevision && live.acknowledgedRevision !== acknowledgedRevision)
    if (current?.id === id && (edited || isStaleWorkflowRun(fetched, current))) {
      showRun(current, opts?.stepId ?? useWorkflowView.getState().selected)
      return
    }
    const target = current?.id !== id && acknowledgedRevision && live.acknowledgedRevision !== acknowledgedRevision
      && fetched.editor_revision === acknowledgedRevision && live.baseSnapshot && !live.conflict && !live.retainedDraft
      ? { ...fetched, ...live.baseSnapshot, editor_revision: live.acknowledgedRevision ?? fetched.editor_revision }
      : fetched
    const params = new URLSearchParams(location.search)
    showRun(target, opts?.stepId ?? (params.get('workflow') === id ? params.get('node') || '' : ''))
  } catch (error) {
    if (navigation === seq && !controller.signal.aborted) {
      useStore.getState().toast(error instanceof Error ? error.message : C.workspace.openRunFailed, 'err')
    }
  } finally {
    if (active === controller) {
      active = undefined
      useWorkflowView.setState({ opening: false })
    }
  }
}

export function commitDraftRun(draftId: string, seq: number, run: WfRun): boolean {
  const store = useStore.getState()
  if (seq !== navigation || store.wfDraft?.draftId !== draftId || store.workspace !== 'workflow') return false
  beginNavigation(false)
  showRun(normalizeWorkflowRun(run), useWorkflowView.getState().selected)
  return true
}

export const openAgentDraft: NonNullable<AgentBinding['openDraft']> = async (workflow, opts) => {
  await openDraft(workflow, opts)
}

export function startBinding(locked: boolean): AgentBinding {
  const current = () => {
    const s = useStore.getState()
    return s.workspace === 'workflow' && !s.wfRun && !s.wfDraft && !useWorkflowView.getState().opening
  }
  return {
    editor: { topic: '', workflow: blankWorkflow() }, locked,
    isLifecycleCurrent: current, getNavIntentSeq, openRun, openDraft: openAgentDraft,
    apply: async (next, _, meta) => {
      if (!current()) throw new ApiError(409, '', 'busy')
      const workflow = normalizeWorkflowDef({ ...next.workflow, default_topic: next.topic })
      const editor = { topic: next.topic, workflow }
      const fingerprint = snapshotFingerprint(editor)
      const pendingAction = meta?.runRequest && meta.exchangeId
        ? { exchangeId: meta.exchangeId, action: meta.runRequest, fingerprint } : null
      const draftId = await openDraft(workflow, { draftId: requestId(), topic: next.topic, pendingAction }, true)
      if (!draftId) throw new ApiError(409, '', 'busy')
      return { editor, draftId, token: { localEditSequence: 0, fingerprint } }
    },
    run: async () => false,
  }
}
