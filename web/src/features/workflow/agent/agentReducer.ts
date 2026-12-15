import type {
  AgentQuestionBatch, AgentTool, Proposal, SavedAgentExchange,
} from '../../../api/types'
import { exchangeOperationIds, mergeHistory, savedProposals } from './agentHistory'
import {
  IDLE_TURN, type DetachedTurn, type Exchange, type TurnLifecycle, type TurnPhase,
} from './agentTypes'

export interface AgentConversationState {
  exchanges: Exchange[]
  conversationLoadedKey: string
  timelineRevision: string | null
  turn: TurnLifecycle
  detachedTurns: Readonly<Record<string, DetachedTurn>>
}

export const INITIAL_AGENT_STATE: AgentConversationState = {
  exchanges: [],
  conversationLoadedKey: '',
  timelineRevision: null,
  turn: IDLE_TURN,
  detachedTurns: {},
}

export type AgentAction =
  | { type: 'RESET_SESSION'; clearDetached?: boolean }
  | { type: 'APPEND_EXCHANGE'; exchange: Exchange }
  | { type: 'AMEND_EXCHANGE'; id: string; patch: Partial<Exchange> }
  | { type: 'APPEND_DELTA'; id: string; text: string }
  | { type: 'UPSERT_TOOL'; id: string; tool: AgentTool; operationIds: string[]; createdRunId?: string | null }
  | { type: 'UPSERT_QUESTION'; id: string; batch: AgentQuestionBatch }
  | { type: 'RESOLVE_QUESTION'; id: string; requestId: string; outcome: AgentQuestionBatch['outcome']; answers: AgentQuestionBatch['answers'] }
  | { type: 'CANCEL_OPEN_QUESTIONS'; id: string }
  | { type: 'UPDATE_PROPOSAL'; proposal: Proposal }
  | { type: 'DISMISS_PROPOSAL'; exchangeId: string; proposalId: string }
  | { type: 'CLEAR_FRESH' }
  | { type: 'MERGE_TIMELINE'; key: string; saved: SavedAgentExchange[]; writing: boolean; revision?: string | null }
  | {
      type: 'RECONCILE_TURN_TERMINAL'
      key: string
      turnId: string
      saved: SavedAgentExchange[]
      writing: boolean
      revision?: string | null
      fallbackState?: 'stopped' | 'error'
    }
  | { type: 'MARK_LOADED'; key: string }
  | { type: 'TURN_START_PREPARING'; scopeKey: string; conversationKey: string; turnId: string }
  | { type: 'TURN_STREAMING'; turnId: string }
  | { type: 'TURN_SERVER_STARTED'; turnId: string }
  | { type: 'TURN_STOP_REQUESTED'; turnId: string; conversationKey: string; scopeKey: string }
  | { type: 'TURN_STOP_RETRY'; turnId: string }
  | { type: 'TURN_STOP_FAILED'; turnId: string; hasLocalStream?: boolean }
  | { type: 'TURN_DETACHED'; turnId: string; handoff?: DetachedTurn }
  | { type: 'TURN_RECONCILING'; turnId: string }
  | { type: 'TURN_SETTLED'; turnId: string; phase: Extract<TurnPhase, 'completed' | 'stopped' | 'failed' | 'stale' | 'idle'> }
  | { type: 'RESOLVE_DETACHED_TURNS'; turnIds: string[] }

function removeDetached(
  map: Readonly<Record<string, DetachedTurn>>,
  turnIds: readonly string[],
): Readonly<Record<string, DetachedTurn>> {
  if (!turnIds.length) return map
  let changed = false
  const next: Record<string, DetachedTurn> = { ...map }
  for (const id of turnIds) {
    if (Object.hasOwn(next, id)) {
      delete next[id]
      changed = true
    }
  }
  return changed ? next : map
}

export function agentReducer(state: AgentConversationState, action: AgentAction): AgentConversationState {
  switch (action.type) {
    case 'RESET_SESSION':
      return {
        ...state,
        exchanges: [],
        conversationLoadedKey: '',
        timelineRevision: null,
        turn: IDLE_TURN,
        detachedTurns: action.clearDetached ? {} : state.detachedTurns,
      }

    case 'APPEND_EXCHANGE':
      return { ...state, exchanges: [...state.exchanges, action.exchange] }

    case 'AMEND_EXCHANGE': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id) return row
        changed = true
        return { ...row, ...action.patch }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'APPEND_DELTA': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id) return row
        changed = true
        return { ...row, answer: row.answer + action.text }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'UPSERT_TOOL': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id) return row
        changed = true
        const idx = action.tool.call_id ? row.tools.findIndex(item => item.call_id === action.tool.call_id) : -1
        const tools = idx < 0
          ? [...row.tools, action.tool]
          : row.tools.map((item, i) => (i === idx ? action.tool : item))
        return {
          ...row,
          tools,
          operation_ids: [...new Set([...exchangeOperationIds(row), ...action.operationIds])],
          ...(action.createdRunId ? { created_run_id: action.createdRunId } : {}),
        }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'UPSERT_QUESTION': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id) return row
        changed = true
        return {
          ...row,
          questions: [...(row.questions ?? []).filter(q => q.request_id !== action.batch.request_id), action.batch],
        }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'RESOLVE_QUESTION': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id) return row
        changed = true
        return {
          ...row,
          questions: row.questions?.map(q =>
            q.request_id === action.requestId ? { ...q, outcome: action.outcome, answers: action.answers } : q,
          ),
        }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'CANCEL_OPEN_QUESTIONS': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.id || !row.questions?.some(q => !q.outcome)) return row
        changed = true
        return {
          ...row,
          questions: row.questions.map(q => (q.outcome ? q : { ...q, outcome: 'cancelled' as const })),
        }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'UPDATE_PROPOSAL': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (!row.proposals?.some(item => item.proposal_id === action.proposal.proposal_id)) return row
        changed = true
        return { ...row, proposals: savedProposals([action.proposal], row.proposals) }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'DISMISS_PROPOSAL': {
      let changed = false
      const exchanges = state.exchanges.map(row => {
        if (row.id !== action.exchangeId) return row
        if (row.dismissedProposalIds?.includes(action.proposalId)) return row
        changed = true
        return {
          ...row,
          dismissedProposalIds: [...(row.dismissedProposalIds ?? []), action.proposalId],
        }
      })
      return changed ? { ...state, exchanges } : state
    }

    case 'CLEAR_FRESH': {
      if (!state.exchanges.some(row => row.fresh)) return state
      return {
        ...state,
        exchanges: state.exchanges.map(row => (row.fresh ? { ...row, fresh: false } : row)),
      }
    }

    case 'MERGE_TIMELINE': {
      const activeStreamingTurnId = (state.turn.phase === 'preparing' || state.turn.phase === 'streaming')
        ? state.turn.turnId
        : null
      const unresolvedDetachedIds = new Set(Object.keys(state.detachedTurns))
      const nextExchanges = mergeHistory(action.saved, state.exchanges, action.writing, {
        activeStreamingTurnId,
        unresolvedDetachedIds,
      })
      const nextRev = action.revision ?? state.timelineRevision
      const stillWorking = nextExchanges.some(row => row.state === 'working')
      const nextTurn = (state.turn.phase === 'stopping' || state.turn.phase === 'reconciling' || state.turn.phase === 'detached')
        && !stillWorking && !action.writing
        ? IDLE_TURN
        : state.turn
      if (
        nextExchanges === state.exchanges
        && state.conversationLoadedKey === action.key
        && nextRev === state.timelineRevision
        && nextTurn === state.turn
      ) {
        return state
      }
      return {
        ...state,
        exchanges: nextExchanges,
        conversationLoadedKey: action.key,
        timelineRevision: nextRev,
        turn: nextTurn,
      }
    }

    case 'RECONCILE_TURN_TERMINAL': {
      const detachedTurns = removeDetached(state.detachedTurns, [action.turnId])
      const prepared = state.exchanges.map(row => {
        if (row.id !== action.turnId) return row
        return {
          ...row,
          fresh: false,
          questions: row.questions?.map(q => (q.outcome ? q : { ...q, outcome: 'cancelled' as const })),
        }
      })
      const merged = mergeHistory(action.saved, prepared, action.writing, {
        activeStreamingTurnId: null,
        reconcileTurnIds: new Set([action.turnId]),
        unresolvedDetachedIds: new Set(Object.keys(detachedTurns)),
      })
      const serverHasRow = action.saved.some(row => row.id === action.turnId)
      const nextExchanges = (!serverHasRow && action.fallbackState)
        ? merged.map(row => (
            row.id === action.turnId
              ? {
                  ...row,
                  state: action.fallbackState!,
                  fresh: false,
                  questions: row.questions?.map(q => (q.outcome ? q : { ...q, outcome: 'cancelled' as const })),
                }
              : row
          ))
        : merged
      const stillWorking = nextExchanges.some(row => row.state === 'working')
      const nextTurn = state.turn.turnId === action.turnId
        || ((state.turn.phase === 'stopping' || state.turn.phase === 'reconciling' || state.turn.phase === 'detached')
          && !stillWorking && !action.writing)
        ? IDLE_TURN
        : state.turn
      return {
        ...state,
        exchanges: nextExchanges,
        conversationLoadedKey: action.key,
        timelineRevision: action.revision ?? state.timelineRevision,
        turn: nextTurn,
        detachedTurns,
      }
    }

    case 'MARK_LOADED':
      if (state.conversationLoadedKey === action.key) return state
      return { ...state, conversationLoadedKey: action.key }

    case 'TURN_START_PREPARING':
      return {
        ...state,
        turn: {
          phase: 'preparing',
          scopeKey: action.scopeKey,
          conversationKey: action.conversationKey,
          turnId: action.turnId,
          started: false,
          stopAttempts: 0,
        },
      }

    case 'TURN_STREAMING':
      if (state.turn.turnId !== action.turnId) return state
      if (state.turn.phase === 'stopping') return state
      return { ...state, turn: { ...state.turn, phase: 'streaming' } }

    case 'TURN_SERVER_STARTED':
      if (state.turn.turnId !== action.turnId) return state
      return { ...state, turn: { ...state.turn, started: true } }

    case 'TURN_STOP_REQUESTED':
      return {
        ...state,
        turn: {
          phase: 'stopping',
          scopeKey: action.scopeKey,
          conversationKey: action.conversationKey,
          turnId: action.turnId,
          started: state.turn.turnId === action.turnId ? state.turn.started : true,
          stopAttempts: 0,
        },
      }

    case 'TURN_STOP_RETRY':
      if (state.turn.turnId !== action.turnId || state.turn.phase !== 'stopping') return state
      return { ...state, turn: { ...state.turn, stopAttempts: state.turn.stopAttempts + 1 } }

    case 'TURN_STOP_FAILED':
      if (state.turn.turnId !== action.turnId) return state
      // Resume observing the server turn cleanly without falsely marking stopped.
      return {
        ...state,
        turn: {
          ...state.turn,
          phase: (action.hasLocalStream ?? state.exchanges.some(r => r.id === action.turnId && r.fresh && r.state === 'working'))
            ? 'streaming'
            : 'reconciling',
        },
      }

    case 'TURN_DETACHED': {
      const detachedTurns = action.handoff
        ? { ...state.detachedTurns, [action.turnId]: action.handoff }
        : state.detachedTurns
      const nextTurn = state.turn.turnId === action.turnId
        ? { ...state.turn, phase: 'detached' as const }
        : state.turn
      return { ...state, turn: nextTurn, detachedTurns }
    }

    case 'TURN_RECONCILING': {
      const nextTurn = state.turn.turnId === action.turnId
        ? { ...state.turn, phase: 'reconciling' as const }
        : state.turn
      return { ...state, turn: nextTurn }
    }

    case 'TURN_SETTLED': {
      const detachedTurns = removeDetached(state.detachedTurns, [action.turnId])
      const nextTurn = state.turn.turnId === action.turnId ? IDLE_TURN : state.turn
      return { ...state, turn: nextTurn, detachedTurns }
    }

    case 'RESOLVE_DETACHED_TURNS': {
      const detachedTurns = removeDetached(state.detachedTurns, action.turnIds)
      if (detachedTurns === state.detachedTurns) return state
      return { ...state, detachedTurns }
    }

    default:
      return state
  }
}
