import type { RunShotUpdate, RunStatus, SavedAgentExchange, ShotField, StepState, WfDef, WfRun, WfStep } from '../../../api/types'
import type { OpenRunOptions, PendingRunAction } from '../agent/agentTypes'
import type { useWorkflowSelection } from '../WorkflowBoard'

export type Selection = ReturnType<typeof useWorkflowSelection>
export type CarriedChat = { fromKey: string; exchanges: SavedAgentExchange[]; pendingAction?: PendingRunAction | null }
export type { OpenRunOptions, PendingRunAction }
export interface OpenTplOptions {
  draftId?: string
  pendingAction?: PendingRunAction | null
}
export type EditablePrompt = 'keyframe_prompt' | 'video_prompt'

export type WorkflowUpdate = (previous: WfDef) => WfDef
export type StepUpdate = (previous: WfStep) => WfStep

export type PendingWrite = () => Promise<unknown>
export type SaveStatus = 'saved' | 'pending' | 'saving' | 'error' | 'conflict'

export interface RunConflictState {
  local: { topic: string; workflow: WfDef }
  remote: WfRun
  base?: { topic: string; workflow: WfDef }
}

export interface ShotEditConflict {
  key: string
  shortKey: string
  stepId: string
  shotId: string
  field: EditablePrompt
  localValue: string
  remoteValue: string
  remoteVersion: number
  remoteGeneration: number
  remoteOutput?: Record<string, unknown>
  orphaned?: boolean
  shotNumber?: number
}

export interface FlushOptions {
  flushActiveInput?: boolean
}

export interface RunSaveQueue {
  enqueue: (key: string, write: PendingWrite) => void
  remove: (key: string, expectedWrite?: PendingWrite) => void
  flush: (options?: FlushOptions) => Promise<boolean>
  schedule: () => void
  hasPending: () => boolean
  status: SaveStatus
  setStatus: (status: SaveStatus) => void
}

export type OutputShot = Partial<Record<ShotField, string>> & {
  shot_id: string
  generation: number
  field_versions: Partial<Record<ShotField, number>>
  title?: string
  index?: number
  scene_index?: number
}

export interface OutputEditor {
  change: (stepId: string, shot: OutputShot, field: EditablePrompt, text: string) => void
  flush: (options?: FlushOptions) => Promise<boolean>
  receive: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  flashes: Record<string, number>
  clearFlash: (key: string, version: number) => void
  selectShot: (stepId: string, id: string, n: number) => void
  conflicts: Record<string, ShotEditConflict>
  resolveConflict: (shortKey: string, mode: 'keepLocal' | 'useRemote') => Promise<void>
  dismissOrphanedConflicts: (stepId?: string) => void
}

export const RUN_ZH: Record<RunStatus, string> = {
  draft: '草稿',
  running: '运行中',
  paused: '待审核',
  done: '已完成',
  error: '失败',
  canceled: '已终止',
}

export const RUN_TAG: Record<RunStatus, string> = {
  draft: '',
  running: 'run',
  paused: 'warn',
  done: 'ok',
  error: 'bad',
  canceled: '',
}

export const outputKey = (id: string, field: ShotField) => `${id}:${field}`

export function blankWorkflow(): WfDef {
  return { id: '', builtin: false, name: '未命名工作流', description: '', steps: [] }
}

export function isStaleStepOutput(state?: StepState): boolean {
  if (!state) return false
  const out = state.output || {}
  if (Object.keys(out).length === 0) return false
  if (state.stale) return true
  return state.status === 'pending' && !out.partial
}

export function partialStepProgress(state?: StepState): { completed: number; total: number } | null {
  if (!state || state.stale) return null
  const out = state.output
  if (!out || !out.partial) return null
  const completed = typeof out.completed === 'number'
    ? out.completed
    : Array.isArray(out.round_ids)
      ? out.round_ids.length
      : 0
  const total = typeof out.total === 'number' ? out.total : 0
  if (completed <= 0 || total <= 0) return null
  return { completed, total }
}

export function pausedReviewStepIds(run?: WfRun): string[] {
  if (!run || run.status !== 'paused') return []
  const steps = run.workflow.steps
  const isDoneStep = (id: string) =>
    steps.some(s => s.id === id) && run.step_states[id]?.status === 'done'
  const checkpointIds = Array.from(new Set(run.paused_step_ids ?? [])).filter(isDoneStep)
  if (checkpointIds.length) return checkpointIds
  if (run.paused_step_id && isDoneStep(run.paused_step_id)) {
    return [run.paused_step_id]
  }
  if (steps.some(s => isStaleStepOutput(run.step_states[s.id]))) {
    return []
  }
  const byReason = steps
    .filter(s => run.step_states[s.id]?.status === 'done' && !!run.pause_reason?.includes(`「${s.name}」`))
    .map(s => s.id)
  if (byReason.length) return byReason
  const pauseDone = steps.filter(s => s.pause_after && run.step_states[s.id]?.status === 'done')
  if (pauseDone.length) {
    return [pauseDone.reduce((best, s) => {
      const tBest = run.step_states[best.id]?.finished_at ?? 0
      const tCur = run.step_states[s.id]?.finished_at ?? 0
      return tCur >= tBest ? s : best
    }).id]
  }
  const hasPending = steps.some(s => run.step_states[s.id]?.status === 'pending')
  if (hasPending) {
    const doneSteps = steps.filter(s => run.step_states[s.id]?.status === 'done')
    if (doneSteps.length) {
      return [doneSteps.reduce((best, s) => {
        const tBest = run.step_states[best.id]?.finished_at ?? 0
        const tCur = run.step_states[s.id]?.finished_at ?? 0
        return tCur >= tBest ? s : best
      }).id]
    }
  }
  return []
}

export function jumpToSection(id: 'workflow-graph' | 'workflow-details') {
  const heading = document.getElementById(id)
  heading?.focus({ preventScroll: true })
  heading?.scrollIntoView({ block: 'start' })
}
