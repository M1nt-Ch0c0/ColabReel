import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from 'react'
import { api, registerPromptChatHandler } from '../../../api/client'
import { useStudioEvent, useStudioReset, type ExchangeSsePayload } from '../../../api/events'
import type { AgentSession, Operation, SavedAgentExchange, SessionTarget } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { publishProposalStatus } from '../ProposalCard'
import { exchangeOperationIds, savedProposals } from './agentHistory'
import { reconcileDetachedOutcome, reconcileLiveSseTerminal, reconcileTerminalExchange } from './agentReconcile'
import type { AgentAction, AgentConversationState } from './agentReducer'
import { selectBusy } from './agentSelectors'
import {
  captureEditorToken,
  type AgentBinding,
  type AgentTab,
  type DetachedTurn,
} from './agentTypes'
import { deriveStageTarget, normalizeSessionTarget, sameSessionTarget } from './sessionTarget'

export { reconcileDetachedOutcome, reconcileTerminalExchange }

export interface TimelineLoadOptions {
  fromReset?: boolean
  skipSyncKick?: boolean
  fromSynced?: boolean
}

export interface QueuedTimelineLoad {
  key: string
  fromReset: boolean
  skipSyncKick: boolean
  fromSynced: boolean
}

/**
 * Per-key single-flight coordinator for GET /timeline reloads.
 * Lets a new activeKey start immediately if an older key is still in flight,
 * preventing root-singleton deadlock and cross-key queued flag leaks.
 */
export class TimelineLoadCoordinator {
  private inFlightKey = ''
  private loadSeq = 0
  private queued: QueuedTimelineLoad | null = null

  begin(key: string, opts: TimelineLoadOptions = {}): { seq: number } | null {
    const fromReset = !!opts.fromReset
    const skipSyncKick = !!opts.skipSyncKick
    const fromSynced = !!opts.fromSynced
    if (this.inFlightKey === key) {
      const prev = this.queued && this.queued.key === key ? this.queued : null
      this.queued = {
        key,
        fromReset: (prev?.fromReset ?? false) || fromReset,
        skipSyncKick: prev ? (prev.skipSyncKick && skipSyncKick) : skipSyncKick,
        fromSynced: (prev?.fromSynced ?? false) || fromSynced,
      }
      return null
    }
    this.loadSeq += 1
    this.inFlightKey = key
    this.queued = null
    return { seq: this.loadSeq }
  }

  isCurrent(seq: number, key: string): boolean {
    return this.loadSeq === seq && this.inFlightKey === key
  }

  finish(seq: number, key: string, activeKey: string): TimelineLoadOptions | null {
    if (this.loadSeq !== seq) return null
    if (this.inFlightKey === key) this.inFlightKey = ''
    const next = this.queued
    this.queued = null
    if (!next || next.key !== key || activeKey !== key) return null
    return {
      fromReset: next.fromReset,
      skipSyncKick: next.skipSyncKick,
      fromSynced: next.fromSynced,
    }
  }

  reset(): void {
    this.loadSeq += 1
    this.inFlightKey = ''
    this.queued = null
  }
}

export function createTimelineLoadGuards(
  coord: TimelineLoadCoordinator,
  seq: number,
  targetKey: string,
  getMountedKey: () => string,
) {
  return {
    /** Valid only while this specific in-flight request is still the latest active load for targetKey. */
    isLoadCurrent: () => getMountedKey() === targetKey && coord.isCurrent(seq, targetKey),
    /** Valid for post-finish async side-effects (enqueueReconcile microtasks) while targetKey stays mounted. */
    isKeyMounted: () => getMountedKey() === targetKey,
  }
}

export interface SyncedExchangePlan {
  reloadTimeline: boolean
  skipSyncKick: boolean
  invalidateInitialized: boolean
  markUnread: boolean
  refreshWorkspace: boolean
  reloadSessions: boolean
}

export function planSyncedExchangeReaction(
  payload: Extract<ExchangeSsePayload, { phase: 'synced' }>,
  shown: { open: boolean; tab: string; drawerOpen: boolean },
): SyncedExchangePlan {
  const hasChanges = (payload.added_count ?? 0) > 0 || (payload.upgraded_ids?.length ?? 0) > 0
  const viewingLiveChat = shown.open && shown.tab === 'chat'
  return {
    reloadTimeline: viewingLiveChat,
    skipSyncKick: viewingLiveChat,
    invalidateInitialized: !viewingLiveChat,
    markUnread: !viewingLiveChat && hasChanges,
    refreshWorkspace: !viewingLiveChat && hasChanges,
    reloadSessions: shown.drawerOpen,
  }
}

export function resolveHostReconnectAction(params: {
  wasConnected: boolean
  nowConnected: boolean
  sseEnabled: boolean
  shown: { open: boolean; tab: string }
}): 'sync' | 'invalidate' | 'none' {
  if (!params.sseEnabled || !params.nowConnected || params.wasConnected) return 'none'
  return params.shown.open && params.shown.tab === 'chat'
    ? 'sync'
    : 'invalidate'
}

interface UseAgentTimelineArgs {
  activeKey: string
  activeKeyRef: RefObject<string>
  sessionReady: boolean
  sessionReadyRef: RefObject<boolean>
  activeSessionTargetRef: RefObject<SessionTarget>
  activeSessionMessageCountRef: RefObject<number>
  open: boolean
  tab: AgentTab
  latestBinding: RefObject<AgentBinding>
  stateRef: RefObject<AgentConversationState>
  dispatch: Dispatch<AgentAction>
  operationRef: RefObject<Operation[]>
  turnHandoffsRef: RefObject<Map<string, DetachedTurn>>
  rememberOperations: (incoming: Operation[], polled?: boolean) => void
  shownRef: RefObject<{ open: boolean; tab: string; drawerOpen: boolean }>
  handledRemoteEditors: RefObject<Set<string>>
  setOpen: (open: boolean) => void
  setTab: (tab: AgentTab) => void
  setDrawerOpen: (open: boolean) => void
  setUnread: (unread: boolean) => void
  triggerOpsSync: () => void
  onSessionUpdated: (session: Partial<AgentSession> & { key: string }) => void
  onSessionDeleted: (key: string, nextActive: AgentSession | null) => void
  onMaterializedDraft?: (sessionKey: string, draftId: string) => void
  reloadSessions: () => Promise<AgentSession[] | null>
  onHostDisconnected?: () => number
  onTurnSettled?: (turnId: string) => void
}

function snapshotCurrentHandoff(
  id: string,
  key: string,
  base: AgentBinding,
  sessionTarget: SessionTarget,
): DetachedTurn {
  const stageTarget = deriveStageTarget(base)
  const effectiveTarget = sessionTarget.kind !== 'none' ? normalizeSessionTarget(sessionTarget) : stageTarget
  const matchedStageAtStart = sameSessionTarget(effectiveTarget, stageTarget)
  return {
    id,
    key,
    baseToken: base.getEditorToken?.() ?? captureEditorToken(base),
    baseEditor: base.editor,
    target: effectiveTarget,
    matchedStageAtStart,
    status: matchedStageAtStart ? base.status : undefined,
    runId: effectiveTarget.kind === 'workflow_run' ? (effectiveTarget.run_id ?? undefined) : undefined,
    workspace: effectiveTarget.kind === 'image' || effectiveTarget.kind === 'video' ? effectiveTarget.kind : undefined,
    navIntentSeq: matchedStageAtStart ? base.getNavIntentSeq?.() : undefined,
    serverStarted: true,
  }
}

export function shouldReuseSessionForPromptChat(params: {
  sessionReady: boolean
  activeKey: string
  busy: boolean
  sessionTarget: SessionTarget
  requestedTarget: SessionTarget
  exchangeCount: number
  messageCount: number
}): boolean {
  if (!params.sessionReady || !params.activeKey || params.busy) return false
  const curTarget = normalizeSessionTarget(params.sessionTarget)
  if (sameSessionTarget(curTarget, params.requestedTarget)) return true
  return curTarget.kind === 'none' && params.exchangeCount === 0 && params.messageCount === 0
}

export function useAgentTimeline({
  activeKey,
  activeKeyRef,
  sessionReady,
  sessionReadyRef,
  activeSessionTargetRef,
  activeSessionMessageCountRef,
  open,
  tab,
  latestBinding,
  stateRef,
  dispatch,
  operationRef,
  turnHandoffsRef,
  rememberOperations,
  shownRef,
  handledRemoteEditors,
  setOpen,
  setTab,
  setDrawerOpen,
  setUnread,
  triggerOpsSync,
  onSessionUpdated,
  onSessionDeleted,
  onMaterializedDraft,
  reloadSessions,
  onHostDisconnected,
  onTurnSettled,
}: UseAgentTimelineArgs) {
  const toast = useStore(s => s.toast)
  const [syncSeq, setSyncSeq] = useState(0)

  const lastRevisionRef = useRef<string | null>(null)
  const initializedForKeyRef = useRef('')
  const lastSyncSeqRef = useRef(0)
  const seenOperationsRef = useRef(new Set<string>())
  const seenDoneRef = useRef(new Set<string>())
  const settledTurnIdsRef = useRef(new Set<string>())
  const wasWritingRef = useRef(false)
  const failedRef = useRef(false)
  const loadCoordRef = useRef<TimelineLoadCoordinator | null>(null)
  if (!loadCoordRef.current) loadCoordRef.current = new TimelineLoadCoordinator()
  const mountedKeyRef = useRef(activeKey)
  mountedKeyRef.current = activeKey

  const reconcileChainRef = useRef<Promise<void>>(Promise.resolve())
  const chainDepthRef = useRef(0)

  const enqueueReconcile = useCallback((task: () => Promise<void> | void) => {
    chainDepthRef.current += 1
    reconcileChainRef.current = reconcileChainRef.current
      .then(async () => {
        await task()
      })
      .catch(() => {
        /* Isolate individual turn reconciliation errors so subsequent rounds never stall. */
      })
      .finally(() => {
        chainDepthRef.current = Math.max(0, chainDepthRef.current - 1)
      })
  }, [])

  const resetTimelineCursor = useCallback(() => {
    loadCoordRef.current?.reset()
    lastRevisionRef.current = null
    initializedForKeyRef.current = ''
    seenOperationsRef.current.clear()
    seenDoneRef.current.clear()
    settledTurnIdsRef.current.clear()
    wasWritingRef.current = false
    failedRef.current = false
  }, [])

  const triggerTimelineSync = useCallback(() => {
    lastRevisionRef.current = null
    setSyncSeq(v => v + 1)
  }, [])

  useEffect(() => {
    if (initializedForKeyRef.current && initializedForKeyRef.current !== activeKey) {
      resetTimelineCursor()
    }
  }, [activeKey, resetTimelineCursor])

  // Single global prompt-chat hook for Composer rewrite (/api/prompt) and inline shot rewrite.
  // Injects into the active session iff idle AND (already attached to the exact target OR empty unpinned);
  // otherwise omits conversation_key so the backend creates/reuses a clean session without hijacking chat.
  useEffect(() => {
    return registerPromptChatHandler((target, finished) => {
      if (!finished) {
        if (shouldReuseSessionForPromptChat({
          sessionReady: sessionReadyRef.current,
          activeKey: activeKeyRef.current,
          busy: selectBusy(stateRef.current),
          sessionTarget: activeSessionTargetRef.current,
          requestedTarget: target,
          exchangeCount: stateRef.current.exchanges.length,
          messageCount: activeSessionMessageCountRef.current ?? 0,
        })) {
          setOpen(true)
          setTab('chat')
          setDrawerOpen(false)
          triggerTimelineSync()
          return activeKeyRef.current
        }
        return undefined
      }
      triggerTimelineSync()
      void reloadSessions()
      return undefined
    })
  }, [
    activeKeyRef, activeSessionMessageCountRef, activeSessionTargetRef, reloadSessions, sessionReadyRef,
    setDrawerOpen, setOpen, setTab, stateRef, triggerTimelineSync,
  ])

  const loadOnce = useCallback(async (opts: TimelineLoadOptions = {}) => {
    const fromReset = !!opts.fromReset
    const skipSyncKick = !!opts.skipSyncKick
    const fromSynced = !!opts.fromSynced
    if (!activeKey || !sessionReady) return
    const targetKey = activeKey
    const coord = loadCoordRef.current!
    const started = coord.begin(targetKey, opts)
    if (!started) return
    const { seq } = started
    const { isLoadCurrent, isKeyMounted } = createTimelineLoadGuards(
      coord,
      seq,
      targetKey,
      () => mountedKeyRef.current,
    )
    try {
      const timeline = await api.wf.conversation(targetKey, skipSyncKick ? { sync: false } : undefined)
      if (!isLoadCurrent()) return

      const liveExchanges = stateRef.current.exchanges
      const hadWorkingNow = liveExchanges.some(row => row.state === 'working')
      const alreadyDoneLocal = new Set(liveExchanges.filter(row => row.state === 'done').map(row => row.id))
      const isSettledLocally = (id: string) => {
        if (settledTurnIdsRef.current.has(id)) return true
        const localRow = liveExchanges.find(r => r.id === id)
        return !!localRow && localRow.state !== 'working'
      }

      const { exchanges: saved, writing, revision, pending_question: pendingQuestion } = timeline
      const initialized = initializedForKeyRef.current === targetKey
      const detachedMap = stateRef.current.detachedTurns
      const hasHandoffForKey = [...turnHandoffsRef.current.values()].some(item => item.key === targetKey)
        || Object.values(detachedMap).some(item => item.key === targetKey)

      if (
        !fromReset
        && !fromSynced
        && initialized
        && revision
        && revision === lastRevisionRef.current
        && !hasHandoffForKey
        && stateRef.current.conversationLoadedKey === targetKey
      ) {
        failedRef.current = false
        return
      }

      const visibleSaved = saved.filter(row => !row.background)
      const hasStaleWorkingRow = visibleSaved.some(row => row.state === 'working' && isSettledLocally(row.id))
      const hasStillWorkingSavedRow = visibleSaved.some(row => row.state === 'working' && !isSettledLocally(row.id))
      if (revision && !hasStaleWorkingRow) lastRevisionRef.current = revision
      failedRef.current = false

      const resolvedDetached: Array<{ row: SavedAgentExchange; handoff: DetachedTurn }> = []
      const resolvedIds: string[] = []
      for (const row of visibleSaved) {
        const handoff = turnHandoffsRef.current.get(row.id) ?? detachedMap[row.id]
        if (handoff && handoff.key === targetKey && row.state !== 'working') {
          turnHandoffsRef.current.delete(row.id)
          settledTurnIdsRef.current.add(row.id)
          onTurnSettled?.(row.id)
          resolvedIds.push(row.id)
          resolvedDetached.push({ row, handoff })
        }
      }
      if (!writing && stateRef.current.turn.phase !== 'preparing' && !fromSynced) {
        for (const [turnId, handoff] of [...turnHandoffsRef.current.entries()]) {
          if (handoff.key === targetKey && !handoff.serverStarted && !visibleSaved.some(row => row.id === turnId)) {
            turnHandoffsRef.current.delete(turnId)
            onTurnSettled?.(turnId)
            resolvedIds.push(turnId)
          } else if (fromReset && handoff.key === targetKey && !visibleSaved.some(row => row.id === turnId)) {
            turnHandoffsRef.current.delete(turnId)
            onTurnSettled?.(turnId)
            resolvedIds.push(turnId)
          }
        }
        for (const [turnId, handoff] of Object.entries(detachedMap)) {
          if (handoff.key === targetKey && !visibleSaved.some(row => row.id === turnId)) {
            resolvedIds.push(turnId)
          }
        }
      }

      const resolvedIdSet = new Set(resolvedIds)
      const hasActiveHandoff = [...turnHandoffsRef.current.values()].some(
        item => item.key === targetKey && !resolvedIdSet.has(item.id),
      )
      const hasUnresolvedDetached = Object.values(detachedMap).some(
        item => item.key === targetKey && !resolvedIdSet.has(item.id),
      ) || hasActiveHandoff
      const effectiveWriting = hasStillWorkingSavedRow
        || hasActiveHandoff
        || (!!writing && !hasStaleWorkingRow)
      const pending = effectiveWriting || hasUnresolvedDetached

      if (resolvedIds.length) {
        dispatch({ type: 'RESOLVE_DETACHED_TURNS', turnIds: resolvedIds })
      }

      dispatch({
        type: 'MERGE_TIMELINE',
        key: targetKey,
        saved: visibleSaved,
        writing: effectiveWriting,
        revision: revision ?? null,
        pendingQuestion: hasStaleWorkingRow ? null : (pendingQuestion ?? null),
        fromReset,
        preserveActiveTurn: fromSynced && !fromReset,
      })

      const newlyLinked = visibleSaved.flatMap(exchangeOperationIds).filter(id => !seenOperationsRef.current.has(id))
      for (const id of newlyLinked) seenOperationsRef.current.add(id)
      const needsOpsSync = newlyLinked.some(id => !operationRef.current.some(op => op.operation_id === id))
      const completedIds = visibleSaved.filter(row => row.state === 'done').map(row => row.id)
      const newlyCompleted = initialized
        ? completedIds.filter(id => !seenDoneRef.current.has(id) && !alreadyDoneLocal.has(id))
        : []
      for (const id of completedIds) seenDoneRef.current.add(id)

      const hasResolvedRunDetached = resolvedDetached.some(({ handoff }) => !!handoff.runId)
      const remoteFinished = (hadWorkingNow && !pending)
        || resolvedDetached.some(({ row }) => row.state === 'done')
        || (initialized && ((wasWritingRef.current && !pending) || newlyCompleted.length > 0))
      initializedForKeyRef.current = targetKey
      wasWritingRef.current = pending

      if (needsOpsSync || remoteFinished) {
        triggerOpsSync()
      }

      if (resolvedDetached.length > 0 || remoteFinished || hasResolvedRunDetached) {
        enqueueReconcile(async () => {
          if (!isKeyMounted()) return
          for (const { row, handoff } of resolvedDetached) {
            if (handoff.runId || handoff.workspace) continue
            await reconcileDetachedOutcome({
              row,
              handoff,
              activeKeyRef,
              latestBinding,
              activeSessionTargetRef,
              dispatch,
              handledRemoteEditors,
              onMaterializedDraft,
            })
          }
          if (!isKeyMounted()) return
          if (remoteFinished) {
            void useStore.getState().loadWf()
            void useStore.getState().loadRounds()
            void useStore.getState().refresh()
            if (!shownRef.current.open || shownRef.current.tab !== 'chat') setUnread(true)
            if (shownRef.current.drawerOpen) void reloadSessions()
          }
          if (remoteFinished || hasResolvedRunDetached) {
            const curRunId = latestBinding.current.runId
            const sessTarget = normalizeSessionTarget(activeSessionTargetRef.current)
            const shouldRefreshActiveRun = !!curRunId && (
              (sessTarget.kind === 'workflow_run' && sessTarget.run_id === curRunId)
              || resolvedDetached.some(({ handoff }) => handoff.runId === curRunId)
            )
            const refreshed = shouldRefreshActiveRun
              ? await latestBinding.current.refresh?.().catch(() => undefined)
              : undefined
            for (const { row, handoff } of resolvedDetached) {
              if (!handoff.runId) continue
              await reconcileDetachedOutcome({
                row,
                handoff,
                activeKeyRef,
                latestBinding,
                activeSessionTargetRef,
                dispatch,
                handledRemoteEditors,
                preRefreshed: handoff.runId === curRunId ? (refreshed ?? undefined) : undefined,
                onMaterializedDraft,
              })
            }
          }
        })
      }
    } catch {
      if (isLoadCurrent()) {
        dispatch({ type: 'MARK_LOADED', key: targetKey })
        if (!failedRef.current && document.visibilityState === 'visible') toast(C.toast.historyFailed, 'err')
        failedRef.current = true
      }
    } finally {
      const nextOpts = coord.finish(seq, targetKey, mountedKeyRef.current)
      if (nextOpts) {
        void loadOnce(nextOpts)
      }
    }
  }, [
    activeKey, activeKeyRef, activeSessionTargetRef, dispatch, enqueueReconcile,
    handledRemoteEditors, latestBinding, onMaterializedDraft, onTurnSettled, operationRef, reloadSessions,
    sessionReady, setUnread, shownRef, stateRef, toast, triggerOpsSync, turnHandoffsRef,
  ])

  useEffect(() => {
    if (!activeKey || !sessionReady) return
    const explicitSync = syncSeq !== lastSyncSeqRef.current
    if (explicitSync) {
      lastSyncSeqRef.current = syncSeq
    }
    const hasPendingWork = [...turnHandoffsRef.current.values()].some(h => h.key === activeKey)
      || Object.values(stateRef.current.detachedTurns).some(h => h.key === activeKey)
    if (open && (tab === 'chat' || hasPendingWork)) {
      if (initializedForKeyRef.current !== activeKey || explicitSync || hasPendingWork) {
        void loadOnce()
      }
    } else if (explicitSync) {
      if (hasPendingWork || stateRef.current.turn.phase !== 'idle') {
        void loadOnce()
      } else {
        initializedForKeyRef.current = ''
        lastRevisionRef.current = null
      }
    }
  }, [activeKey, loadOnce, open, sessionReady, stateRef, syncSeq, tab, turnHandoffsRef])

  const sseEnabled = !!activeKey && sessionReady

  // Always subscribe to global exchange SSE so `session_updated`, `session_deleted`, and
  // non-active session `running` transitions keep the session drawer accurate in real time.
  useStudioEvent('exchange', frame => {
    const payload = frame.data
    if (payload.phase === 'session_updated') {
      if (payload.session) onSessionUpdated(payload.session)
      return
    }
    if (payload.phase === 'session_deleted') {
      onSessionDeleted(payload.session_key, payload.next_active ?? null)
      return
    }

    if (payload.phase === 'started' && !payload.exchange?.background) {
      onSessionUpdated({ key: payload.session_key, running: true })
    } else if (
      (payload.phase === 'done' || payload.phase === 'error' || payload.phase === 'stopped')
      && !payload.exchange?.background
    ) {
      onSessionUpdated({ key: payload.session_key, running: false })
    }

    if (!sessionReadyRef.current) return
    const currentKey = activeKeyRef.current
    if (!currentKey || payload.session_key !== currentKey) return

    if (payload.phase === 'started') {
      if (payload.exchange?.background) return
      const turnId = payload.turn_id
      let handoff = turnHandoffsRef.current.get(turnId)
      if (handoff) {
        handoff.serverStarted = true
      } else if (payload.exchange) {
        const captured = snapshotCurrentHandoff(
          turnId,
          currentKey,
          latestBinding.current,
          payload.exchange.target ?? activeSessionTargetRef.current,
        )
        turnHandoffsRef.current.set(turnId, captured)
        handoff = captured
        if (chainDepthRef.current > 0) {
          enqueueReconcile(() => {
            if (activeKeyRef.current !== currentKey) return
            const live = latestBinding.current
            const liveStage = deriveStageTarget(live)
            const effTarget = captured.target ?? liveStage
            const matched = sameSessionTarget(effTarget, liveStage)
            captured.matchedStageAtStart = matched
            captured.baseToken = live.getEditorToken?.() ?? captureEditorToken(live)
            captured.baseEditor = live.editor
            captured.status = matched ? live.status : undefined
            captured.navIntentSeq = matched ? live.getNavIntentSeq?.() : undefined
          })
        }
      }
      wasWritingRef.current = true
      dispatch({ type: 'TURN_SERVER_STARTED', turnId })
      if (payload.exchange) {
        dispatch({ type: 'UPSERT_SSE_EXCHANGE', key: currentKey, exchange: payload.exchange })
      }
      return
    }

    if (payload.phase === 'delta') {
      if (payload.exchange?.background) return
      const turnId = payload.turn_id
      const ev = payload.event

      if (ev) {
        if (ev.type === 'session_updated' && ev.key && ev.title) {
          onSessionUpdated({ key: ev.key, title: ev.title })
        } else if (ev.type === 'tool') {
          const handoff = turnHandoffsRef.current.get(turnId)
          if (ev.operations?.length) rememberOperations(ev.operations)
          if (ev.run_updated?.length) {
            for (const update of ev.run_updated) {
              if (latestBinding.current.runId === update.run_id) {
                latestBinding.current.onShotUpdate?.(update)
              }
            }
          }
          if (ev.promoted_run_id && handoff) {
            handoff.promotedRunId = ev.promoted_run_id
          }
          if (ev.refresh_run) {
            if (handoff) handoff.needsRunRefresh = true
            const activeTarget = normalizeSessionTarget(handoff?.target ?? activeSessionTargetRef.current)
            if (activeTarget.kind === 'workflow_run' && latestBinding.current.runId === activeTarget.run_id) {
              void latestBinding.current.refresh?.().catch(() => {})
            }
          }
          if (ev.refresh_library || ev.created_run_id) {
            if (handoff) handoff.needsLibraryRefresh = true
            void useStore.getState().loadWf()
          }
        }
      }

      if (payload.exchange) {
        dispatch({ type: 'UPSERT_SSE_EXCHANGE', key: currentKey, exchange: payload.exchange })
      } else if (ev) {
        if (ev.type === 'text_delta') {
          dispatch({ type: 'APPEND_DELTA', id: turnId, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'thinking_delta') {
          dispatch({ type: 'APPEND_THINKING', id: turnId, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'thinking') {
          dispatch({ type: 'APPEND_THINKING', id: turnId, text: ev.text, blockId: ev.block_id, replace: true })
        } else if (ev.type === 'assistant_segment') {
          dispatch({ type: 'UPSERT_TEXT_SEGMENT', id: turnId, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'plan') {
          dispatch({ type: 'UPSERT_PLAN', id: turnId, items: ev.items })
        } else if (ev.type === 'host_approval') {
          dispatch({ type: 'UPSERT_HOST_APPROVAL', id: turnId, state: ev.state, kind: ev.kind, summary: ev.summary })
        } else if (ev.type === 'question') {
          dispatch({ type: 'UPSERT_QUESTION', id: turnId, batch: ev })
        } else if (ev.type === 'question_resolved') {
          dispatch({
            type: 'RESOLVE_QUESTION',
            id: turnId,
            requestId: ev.request_id,
            outcome: ev.outcome,
            answers: ev.answers,
          })
        } else if (ev.type === 'tool') {
          const {
            type: _type, operations: _ops, composer_patch: _patch,
            run_updated: _runUpdated, refresh_run: _refreshRun, refresh_library: _refreshLibrary,
            created_run_id: createdRunId, promoted_run_id: _promotedRunId, open_run_id: _openRunId,
            ...tool
          } = ev
          const touched = ev.operations?.map(operation => operation.operation_id) ?? []
          dispatch({ type: 'UPSERT_TOOL', id: turnId, tool, operationIds: touched, createdRunId })
        }
      }
      return
    }

    if (payload.phase === 'synced') {
      const plan = planSyncedExchangeReaction(payload, shownRef.current)
      lastRevisionRef.current = null
      if (plan.reloadTimeline) {
        void loadOnce({ skipSyncKick: plan.skipSyncKick, fromSynced: true })
      } else {
        if (plan.invalidateInitialized) initializedForKeyRef.current = ''
        if (plan.markUnread) setUnread(true)
        if (plan.refreshWorkspace) {
          void useStore.getState().loadWf()
          void useStore.getState().loadRounds()
          void useStore.getState().refresh()
          const sessTarget = normalizeSessionTarget(activeSessionTargetRef.current)
          if (sessTarget.kind === 'workflow_run' && latestBinding.current.runId === sessTarget.run_id) {
            void latestBinding.current.refresh?.().catch(() => undefined)
          }
        }
      }
      if (plan.reloadSessions) void reloadSessions()
      return
    }

    // Terminal phase: done / error / stopped
    const rawRow = payload.exchange
    if (!rawRow || rawRow.background) return
    const turnId = payload.turn_id || rawRow.id
    settledTurnIdsRef.current.add(turnId)
    onTurnSettled?.(turnId)

    const handoff = turnHandoffsRef.current.get(turnId) ?? stateRef.current.detachedTurns[turnId]
    turnHandoffsRef.current.delete(turnId)

    const done = payload.result?.type === 'done' ? payload.result : undefined
    const errEv = payload.result?.type === 'error' ? payload.result : undefined
    const proposals = done?.proposals ?? rawRow.proposals ?? []
    const updates = done?.run_updated ?? errEv?.run_updated ?? []
    const touchedOpIds = done?.operations?.map(op => op.operation_id) ?? []

    for (const proposal of proposals) {
      dispatch({ type: 'UPDATE_PROPOSAL', proposal })
      publishProposalStatus(proposal)
    }
    for (const update of updates) {
      if (latestBinding.current.runId === update.run_id) {
        latestBinding.current.onShotUpdate?.(update)
      }
    }
    if (done?.operations?.length) {
      rememberOperations(done.operations)
    } else if (exchangeOperationIds(rawRow).some(id => !operationRef.current.some(op => op.operation_id === id))) {
      triggerOpsSync()
    }

    const existingRow = stateRef.current.exchanges.find(r => r.id === turnId)
    const createdRunId = done?.created_run_id ?? errEv?.created_run_id ?? handoff?.promotedRunId ?? rawRow.created_run_id
    const mergedOpIds = [...new Set([
      ...touchedOpIds,
      ...exchangeOperationIds(rawRow),
      ...(existingRow ? exchangeOperationIds(existingRow) : []),
    ])]

    const hydratedRow: SavedAgentExchange = {
      ...rawRow,
      ...(done ? { answer: done.message } : {}),
      ...(done?.blocks?.length ? { blocks: done.blocks } : errEv?.blocks?.length ? { blocks: errEv.blocks } : {}),
      ...(done?.attachments || errEv?.attachments
        ? { attachments: (done?.attachments ?? errEv?.attachments) ?? undefined }
        : {}),
      ...(createdRunId ? { created_run_id: createdRunId } : {}),
      ...(proposals.length ? { proposals: savedProposals(proposals, existingRow?.proposals ?? rawRow.proposals) } : {}),
      ...(mergedOpIds.length ? { operation_ids: mergedOpIds } : {}),
      ...(done?.editor !== undefined ? { editor: done.editor } : {}),
      ...(done?.base_revision !== undefined ? { base_revision: done.base_revision } : {}),
      ...(done?.editor_saved !== undefined ? { editor_saved: done.editor_saved } : {}),
      ...(done?.editor_conflict !== undefined ? { editor_conflict: done.editor_conflict } : {}),
      ...(done?.editor_revision !== undefined ? { editor_revision: done.editor_revision } : {}),
      ...(done?.editor_error_code !== undefined ? { editor_error_code: done.editor_error_code } : {}),
    }

    wasWritingRef.current = false
    if (hydratedRow.state === 'done') seenDoneRef.current.add(turnId)

    dispatch({ type: 'UPSERT_SSE_EXCHANGE', key: currentKey, exchange: hydratedRow, terminal: true })
    dispatch({ type: 'CANCEL_OPEN_QUESTIONS', id: turnId })

    if (hydratedRow.state === 'error' || payload.phase === 'error') {
      const effectiveCode = errEv?.code ?? hydratedRow.error_code ?? undefined
      const rawReason = errEv?.reason ?? hydratedRow.error_reason ?? undefined
      const hasImages = !!(hydratedRow.attachments?.length || existingRow?.attachments?.length)
      const effectiveReason = rawReason
        ?? (effectiveCode === 'plugin_unavailable' && hasImages ? 'chat_images_unsupported' : undefined)
      const disconnectedAtSeq = effectiveCode === 'host_disconnected' ? onHostDisconnected?.() : undefined
      if (effectiveCode === 'revision_conflict') {
        dispatch({
          type: 'AMEND_EXCHANGE',
          id: turnId,
          patch: { state: 'stale', fresh: false, editor_conflict: true },
        })
      } else {
        dispatch({
          type: 'AMEND_EXCHANGE',
          id: turnId,
          patch: {
            state: 'error',
            fresh: false,
            error_reason: effectiveReason ?? null,
            error: { code: effectiveCode, reason: effectiveReason, disconnectedAtSeq },
          },
        })
      }
    }

    if (!shownRef.current.open || shownRef.current.tab !== 'chat') setUnread(true)
    if (shownRef.current.drawerOpen) void reloadSessions()

    enqueueReconcile(() => reconcileLiveSseTerminal({
      key: currentKey,
      turnId,
      row: hydratedRow,
      result: payload.result,
      proposals,
      touchedOpIds,
      handoff,
      activeKeyRef,
      latestBinding,
      activeSessionTargetRef,
      dispatch,
      handledRemoteEditors,
      toast,
      onMaterializedDraft,
    }))
  }, true)

  useStudioEvent('question', frame => {
    const q = frame.data
    if (q.session_key !== activeKeyRef.current) return
    if (q.outcome) {
      dispatch({
        type: 'RESOLVE_QUESTION',
        id: q.turn_id,
        requestId: q.request_id,
        outcome: q.outcome,
        answers: q.answers,
      })
    } else {
      dispatch({
        type: 'UPSERT_QUESTION',
        id: q.turn_id,
        batch: {
          request_id: q.request_id,
          turn_id: q.turn_id,
          questions: q.questions,
          outcome: null,
          answers: null,
        },
      })
    }
  }, sseEnabled)

  useStudioEvent('proposal', frame => {
    const proposal = frame.data
    dispatch({ type: 'UPDATE_PROPOSAL', proposal })
    publishProposalStatus(proposal)
  }, sseEnabled)

  const prevHostConnectedRef = useRef(!!useStore.getState().dsh?.connected)
  useStudioEvent('host', frame => {
    const nowConnected = !!frame.data.connected
    const wasConnected = prevHostConnectedRef.current
    prevHostConnectedRef.current = nowConnected
    const action = resolveHostReconnectAction({
      wasConnected,
      nowConnected,
      sseEnabled,
      shown: shownRef.current,
    })
    if (action === 'sync') {
      triggerTimelineSync()
    } else if (action === 'invalidate') {
      lastRevisionRef.current = null
      initializedForKeyRef.current = ''
    }
  }, true)

  useStudioReset(() => {
    lastRevisionRef.current = null
    void reloadSessions()
    const hasActiveWork = shownRef.current.open
      || turnHandoffsRef.current.size > 0
      || stateRef.current.turn.phase !== 'idle'
      || stateRef.current.exchanges.some(row => row.state === 'working')
    if (hasActiveWork) {
      void loadOnce({ fromReset: true })
    } else {
      initializedForKeyRef.current = ''
    }
  }, sseEnabled)

  return {
    triggerTimelineSync,
    resetTimelineCursor,
  }
}
