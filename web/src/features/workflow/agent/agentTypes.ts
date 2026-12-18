import type {
  AgentCommandCall, AgentQuestionBatch, AgentRunRequest, AgentSession, ChatImage, EditorSnapshot,
  ErrorCode, Operation, RunShotUpdate, RunStatus, SavedAgentExchange,
} from '../../../api/types'
import { AGENT_COPY as C, type HarnessErrorCode } from '../agentCopy'

export type AppliedEditorResult =
  | EditorSnapshot
  | { editor: EditorSnapshot; token?: EditorToken }

export function unwrapAppliedEditor(result: AppliedEditorResult): { editor: EditorSnapshot; token?: EditorToken } {
  return 'editor' in result ? result : { editor: result }
}

export type PendingRunAction = {
  exchangeId: string
  action: AgentRunRequest
  fingerprint: string
  editorRevision?: string | null
}
export type OpenRunOptions = { auto?: boolean; guard?: () => boolean }
export type ApplyEditorMeta = { exchangeId?: string; runRequest?: AgentRunRequest | null; forceOverwrite?: boolean }

export interface AgentBinding {
  editor: EditorSnapshot
  /** Backend-issued opaque concurrency token (WfRun.editor_revision). */
  editorRevision?: string
  /** Monotonic client edit counter for same-session local changes. */
  localEditSequence?: number
  runId?: string
  draftId?: string
  composerScope?: string
  workspace?: 'image' | 'video'
  status?: RunStatus
  locked?: boolean
  beforeSend?: () => Promise<boolean>
  apply: (next: EditorSnapshot, revision: string | null, meta?: ApplyEditorMeta) => Promise<AppliedEditorResult>
  refresh?: () => Promise<EditorSnapshot | void>
  getRevision?: () => string | undefined
  getEditorToken?: () => EditorToken
  onShotUpdate?: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  openRun: (
    id: string,
    handoff?: { fromKey: string; exchanges: SavedAgentExchange[]; pendingAction?: PendingRunAction | null },
    opts?: OpenRunOptions,
  ) => void
  carriedChat?: { fromKey: string; exchanges: SavedAgentExchange[]; pendingAction?: PendingRunAction | null } | null
  clearCarriedChat?: () => void
  pendingAction?: PendingRunAction | null
  consumePendingAction?: () => void
  isLifecycleCurrent?: () => boolean
  getNavIntentSeq?: () => number
  hasDirtyInlineEdit?: () => boolean
  hasPendingFiles?: () => boolean
  run: (request: AgentRunRequest) => void
}

export interface EditorToken {
  editorRevision?: string
  localEditSequence?: number
  fingerprint: string
}

export interface EditorOutcome {
  editor_saved?: boolean | null
  editor_conflict?: boolean | null
  editor_revision?: string | null
  editor_error_code?: ErrorCode | null
}

export interface ExchangeError {
  code?: HarnessErrorCode | ErrorCode
  reason?: string
  runId?: string
  unsaved?: boolean
  disconnectedAtSeq?: number
}

export interface Exchange extends Omit<SavedAgentExchange, 'state' | 'attachments' | 'questions'> {
  state: 'working' | 'done' | 'error' | 'stopped' | 'stale'
  attachments?: ChatImage[]
  command?: AgentCommandCall | null
  fresh?: boolean
  staleDismissed?: boolean
  dismissedProposalIds?: string[]
  questions?: AgentQuestionBatch[]
  applied?: string
  action?: AgentRunRequest | null
  editorToken?: string
  error?: ExchangeError
}

export interface PreviewState {
  session: AgentSession
  exchanges: Exchange[]
  operations: Operation[]
  hadNewReply: boolean
}

export interface DetachedTurn {
  id: string
  key: string
  baseToken: EditorToken
  baseEditor: EditorSnapshot
  status?: RunStatus
  runId?: string
  workspace?: 'image' | 'video'
  navIntentSeq?: number
  serverStarted?: boolean
  promotedRunId?: string
  needsRunRefresh?: boolean
  needsLibraryRefresh?: boolean
}

export type TurnHandoff = DetachedTurn

export const isHostRecoveredAfterDisconnect = (p: {
  connected: boolean; hostHealthySeq: number; hostDisconnectWatermark: number; disconnectedAtSeq?: number
}) => p.connected && p.hostHealthySeq >= (p.disconnectedAtSeq ?? p.hostDisconnectWatermark)

export type TurnPhase =
  | 'idle'
  | 'preparing'
  | 'streaming'
  | 'stopping'
  | 'detached'
  | 'reconciling'
  | 'completed'
  | 'stopped'
  | 'failed'
  | 'stale'

export interface TurnLifecycle {
  phase: TurnPhase
  scopeKey: string
  conversationKey: string
  turnId: string
  started: boolean
  stopAttempts: number
}

export const IDLE_TURN: TurnLifecycle = {
  phase: 'idle',
  scopeKey: '',
  conversationKey: '',
  turnId: '',
  started: false,
  stopAttempts: 0,
}

export const AGENT_TABS = [
  { id: 'chat', label: C.agent.tabs.chat },
  { id: 'settings', label: C.agent.tabs.settings },
] as const

export type AgentTab = (typeof AGENT_TABS)[number]['id']
export type ScreenDock = 'right' | 'float' | 'sheet'
export type DockMode = ScreenDock | 'free'
export type Point = { x: number; y: number }

export function snapshotFingerprint({ workflow, topic }: EditorSnapshot): string {
  return JSON.stringify([
    topic,
    workflow.name,
    workflow.description ?? '',
    workflow.default_topic,
    workflow.variables ?? {},
    workflow.steps,
  ])
}

export function captureEditorToken(binding: Pick<AgentBinding, 'editor' | 'editorRevision' | 'localEditSequence'>): EditorToken {
  return {
    editorRevision: binding.editorRevision,
    localEditSequence: binding.localEditSequence,
    fingerprint: snapshotFingerprint(binding.editor),
  }
}

export function editorTokenKey(token: EditorToken): string {
  if (token.editorRevision !== undefined || token.localEditSequence !== undefined) {
    return `${token.editorRevision ?? ''}:${token.localEditSequence ?? ''}`
  }
  return token.fingerprint
}

export function isEditorUnchanged(base: EditorToken, current: EditorToken): boolean {
  if (base.localEditSequence !== undefined && current.localEditSequence !== undefined) {
    if (base.localEditSequence !== current.localEditSequence) return false
  }
  if (base.editorRevision && current.editorRevision) {
    return base.editorRevision === current.editorRevision
  }
  return base.fingerprint === current.fingerprint
}

export function sceneCountLabel(baseEditor: EditorSnapshot, next: EditorSnapshot): string | undefined {
  const stepChanged = next.workflow.steps.find(item =>
    item.type === 'llm_script'
    && baseEditor.workflow.steps.some(
      previous => previous.id === item.id && previous.config.scene_count !== item.config.scene_count,
    ),
  )
  const previous = baseEditor.workflow.steps.find(item => item.id === stepChanged?.id)
  return previous && stepChanged
    ? C.agent.applied.sceneCount(previous.config.scene_count, stepChanged.config.scene_count)
    : undefined
}

export type ResolvedEditorOutcome =
  | { kind: 'conflict' }
  | { kind: 'error'; code: ErrorCode }
  | { kind: 'saved'; revision?: string | null }
  | { kind: 'apply_draft'; editor: EditorSnapshot; baseRevision: string | null }
  | { kind: 'none' }

/**
 * Shared decision function for attached `done` events and detached timeline completion.
 * Never infers an applied badge from a changed saved-run snapshot when persistence failed or is unknown.
 */
export function resolveEditorOutcome(params: {
  runId?: string
  workspace?: 'image' | 'video'
  attached: boolean
  outcome: EditorOutcome
  editor?: EditorSnapshot | null
  baseRevision?: string | null
}): ResolvedEditorOutcome {
  const { runId, workspace, attached, outcome, editor, baseRevision } = params
  if (outcome.editor_conflict === true || outcome.editor_error_code === 'revision_conflict') {
    return { kind: 'conflict' }
  }
  if (outcome.editor_error_code) {
    return { kind: 'error', code: outcome.editor_error_code }
  }
  if (outcome.editor_saved === false) {
    return { kind: 'error', code: 'internal_error' }
  }
  if (outcome.editor_saved === true) {
    return { kind: 'saved', revision: outcome.editor_revision }
  }
  if (runId) {
    // Detached historical exchange without explicit outcome: never blind-apply or infer applied.
    if (!attached) {
      return { kind: 'none' }
    }
    // Attached non-persisted / mock fallback where outcome flags are absent and an explicit editor snapshot was returned.
    if (editor) {
      return { kind: 'apply_draft', editor, baseRevision: baseRevision ?? null }
    }
    return { kind: 'none' }
  }
  if (!workspace && editor) {
    return { kind: 'apply_draft', editor, baseRevision: baseRevision ?? null }
  }
  return { kind: 'none' }
}
