import type { Operation, WfStep } from '../../../api/types'
import { AGENT_COPY as C, type Suggestion } from '../agentCopy'
import { operationNeedsAttention } from '../OperationCard'
import { exchangeOperationIds } from './agentHistory'
import { snapshotFingerprint, type AgentBinding, type Exchange, type PendingRunAction, type PreviewState } from './agentTypes'
import type { AgentConversationState } from './agentReducer'

export function selectActiveSending(state: AgentConversationState): boolean {
  const phase = state.turn.phase
  return phase === 'preparing' || phase === 'streaming'
}

export function selectStopping(state: AgentConversationState): boolean {
  return state.turn.phase === 'stopping'
}

export function selectWritingExchange(state: AgentConversationState): Exchange | undefined {
  return state.exchanges.find(row => row.state === 'working')
}

export function selectBusy(state: AgentConversationState): boolean {
  return selectActiveSending(state) || selectStopping(state) || !!selectWritingExchange(state)
}

export function selectTrackingDetached(state: AgentConversationState): boolean {
  const sending = selectActiveSending(state)
  if (sending) return false
  return (
    state.turn.phase === 'detached'
    || state.turn.phase === 'reconciling'
    || state.turn.phase === 'stopping'
    || state.exchanges.some(row => row.state === 'working' && !row.fresh)
    || Object.keys(state.detachedTurns).length > 0
  )
}

export function selectCarriedRows(params: {
  preview: PreviewState | null
  activeKey: string
  scopeKey: string
  carriedChat: AgentBinding['carriedChat']
  exchanges: readonly Exchange[]
}): Exchange[] {
  const { preview, activeKey, scopeKey, carriedChat, exchanges } = params
  if (preview || !carriedChat?.exchanges.length) return []
  const matchesPromoted = activeKey === carriedChat.fromKey
  const matchesLegacyDraft = activeKey === scopeKey
    && (carriedChat.fromKey === scopeKey || carriedChat.fromKey.startsWith('wr_'))
  if (!matchesPromoted && !matchesLegacyDraft) return []
  return carriedChat.exchanges
    .filter(c => !c.background && !exchanges.some(row => row.id === c.id))
    .map(c => ({ ...c, fresh: false }))
}

export function isPendingRunActionVisible(params: {
  preview: PreviewState | null
  pendingAction: PendingRunAction | null
  binding: Pick<AgentBinding, 'runId' | 'editor' | 'editorRevision' | 'getRevision' | 'localEditSequence'>
}): boolean {
  const { preview, pendingAction, binding } = params
  if (preview || !pendingAction) return false
  if (binding.runId && pendingAction.editorRevision) {
    const liveRev = binding.getRevision?.() ?? binding.editorRevision
    return liveRev === pendingAction.editorRevision && !binding.localEditSequence
  }
  return snapshotFingerprint(binding.editor) === pendingAction.fingerprint
}

export function selectOperationLayout(params: {
  preview: PreviewState | null
  conversationReady: boolean
  displayExchanges: readonly Exchange[]
  displayOperations: readonly Operation[]
  pinnedBottomIds: ReadonlySet<string>
}) {
  const { preview, conversationReady, displayExchanges, displayOperations, pinnedBottomIds } = params
  const operationsById = new Map(displayOperations.map(operation => [operation.operation_id, operation]))
  const operationOwners = new Map(
    displayExchanges.flatMap(item => exchangeOperationIds(item).map(id => [id, item.id] as const)),
  )
  const unownedOperations = conversationReady
    ? displayOperations.filter(op => !operationOwners.has(op.operation_id)).slice().reverse()
    : []
  const isTrailingUnowned = (op: Operation) =>
    operationNeedsAttention(op) || (!preview && pinnedBottomIds.has(op.operation_id))
  const leadingUnownedOperations = unownedOperations.filter(op => !isTrailingUnowned(op))
  const trailingUnownedOperations = unownedOperations.filter(isTrailingUnowned)
  return {
    operationsById,
    operationOwners,
    leadingUnownedOperations,
    trailingUnownedOperations,
  }
}

export function selectSuggestions(workspace: AgentBinding['workspace'], step: WfStep | undefined): readonly Suggestion[] {
  const chat = C.agent
  if (workspace) return chat.suggestions[workspace]
  if (!step) return chat.suggestions.workflow
  if (step.type === 'llm_script') {
    return [
      chat.suggestions.sceneCount(step.config.scene_count === 5 ? 3 : 5),
      chat.suggestions.polish,
      chat.suggestions.step,
    ]
  }
  if (step.type === 'h3_prompt') {
    return [chat.suggestions.polish, chat.suggestions.step]
  }
  return [chat.suggestions.step]
}

export function selectEmptyHeading(workspace: AgentBinding['workspace'], step: WfStep | undefined): string {
  const chat = C.agent
  if (workspace) return chat.empty[workspace]
  return step ? chat.empty.step : chat.empty.workflow
}
