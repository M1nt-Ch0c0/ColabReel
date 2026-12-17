import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from 'react'
import { api, registerPromptChatHandler } from '../../../api/client'
import { useStudioEvent, useStudioReset } from '../../../api/events'
import type { AgentSession, ErrorCode, Operation, SavedAgentExchange } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { publishProposalStatus } from '../ProposalCard'
import { exchangeOperationIds, savedProposals } from './agentHistory'
import type { AgentAction, AgentConversationState } from './agentReducer'
import {
  captureEditorToken, editorTokenKey, isEditorUnchanged, resolveEditorOutcome, sceneCountLabel,
  snapshotFingerprint, unwrapAppliedEditor, type AgentBinding, type AgentTab, type DetachedTurn,
  type PreviewState,
} from './agentTypes'
import type { EditorSnapshot } from '../../../api/types'

export async function reconcileDetachedOutcome({
  row, handoff, activeKeyRef, latestBinding, dispatch, handledRemoteEditors, preRefreshed,
}: {
  row: SavedAgentExchange
  handoff: DetachedTurn
  activeKeyRef: RefObject<string>
  latestBinding: RefObject<AgentBinding>
  dispatch: Dispatch<AgentAction>
  handledRemoteEditors: RefObject<Set<string>>
  preRefreshed?: EditorSnapshot
}): Promise<void> {
  if (row.state === 'working' || activeKeyRef.current !== handoff.key) return
  if (handledRemoteEditors.current.has(row.id)) return

  const isTerminalAbort = row.state !== 'done'
  const outcome = resolveEditorOutcome({
    runId: handoff.runId, workspace: handoff.workspace, attached: false,
    outcome: row, editor: row.editor, baseRevision: row.base_revision ?? null,
  })
  const conflictPatch = isTerminalAbort ? { editor_conflict: true } : { state: 'stale' as const, editor_conflict: true }
  const errorPatch = (code: ErrorCode) => isTerminalAbort
    ? { editor: row.editor ?? undefined, base_revision: row.base_revision ?? undefined, editor_saved: false, editor_error_code: code }
    : { state: 'error' as const, error: { code }, editor_error_code: code, editor: row.editor ?? undefined, base_revision: row.base_revision ?? undefined }

  // Unsaved workflow draft path
  if (!handoff.runId && !handoff.workspace) {
    if (!isTerminalAbort && row.created_run_id) {
      handledRemoteEditors.current.add(row.id)
      const canAutoOpen = () => {
        const live = latestBinding.current
        if (activeKeyRef.current !== handoff.key || live.runId || live.workspace || useStore.getState().workspace !== 'workflow') return false
        if (live.isLifecycleCurrent && !live.isLifecycleCurrent()) return false
        if (handoff.navIntentSeq !== undefined && live.getNavIntentSeq?.() !== handoff.navIntentSeq) return false
        if (live.hasDirtyInlineEdit?.() || live.hasPendingFiles?.()) return false
        const liveTok = live.getEditorToken?.() ?? captureEditorToken(live)
        return handoff.baseToken.localEditSequence === undefined || liveTok.localEditSequence === handoff.baseToken.localEditSequence
      }
      if (canAutoOpen()) {
        await useStore.getState().loadWf()
        if (canAutoOpen()) {
          const pendingAction = row.run_request
            ? {
                exchangeId: row.id,
                action: row.run_request,
                fingerprint: snapshotFingerprint(row.editor ?? latestBinding.current.editor),
                editorRevision: row.editor_revision ?? row.base_revision ?? null,
              }
            : null
          latestBinding.current.openRun(row.created_run_id, { fromKey: handoff.key, exchanges: [row], pendingAction }, { auto: true, guard: canAutoOpen })
        }
      }
      return
    }
    if (outcome.kind === 'none' && (isTerminalAbort || !row.run_request)) return
    handledRemoteEditors.current.add(row.id)
    const current = latestBinding.current
    if (current.runId || current.workspace || activeKeyRef.current !== handoff.key) return
    if (outcome.kind === 'conflict') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: conflictPatch }); return }
    if (outcome.kind === 'error') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: errorPatch(outcome.code) }); return }
    const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
    if (current.locked || current.hasDirtyInlineEdit?.() || !isEditorUnchanged(handoff.baseToken, currentToken) || current.status !== handoff.status) {
      dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: isTerminalAbort ? { editor_conflict: true } : { state: 'stale' } })
      return
    }
    const appliedResult = outcome.kind === 'apply_draft'
      ? unwrapAppliedEditor(await current.apply(outcome.editor, outcome.baseRevision, isTerminalAbort ? undefined : { exchangeId: row.id, runRequest: row.run_request }))
      : { editor: current.editor, token: currentToken }
    const next = appliedResult.editor
    const committedToken = appliedResult.token ?? latestBinding.current.getEditorToken?.() ?? captureEditorToken(latestBinding.current)
    if (activeKeyRef.current === handoff.key) {
      dispatch({
        type: 'AMEND_EXCHANGE',
        id: row.id,
        patch: {
          applied: outcome.kind === 'apply_draft' ? (sceneCountLabel(handoff.baseEditor, next) ?? C.agent.applied.workflow) : undefined,
          ...(outcome.kind === 'apply_draft' ? { editor_saved: true, editor: null } : {}),
          ...(isTerminalAbort ? {} : { action: row.run_request ?? undefined }),
          editorToken: editorTokenKey({ editorRevision: committedToken.editorRevision, localEditSequence: committedToken.localEditSequence, fingerprint: snapshotFingerprint(next) }),
        },
      })
    }
    return
  }

  // Saved run path
  if (!handoff.runId || (isTerminalAbort && outcome.kind === 'none')) return
  handledRemoteEditors.current.add(row.id)
  const refreshed = preRefreshed ?? (await latestBinding.current.refresh?.().catch(() => undefined))
  if (activeKeyRef.current !== handoff.key) return

  if (outcome.kind === 'conflict') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: conflictPatch }); return }
  if (outcome.kind === 'error') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: errorPatch(outcome.code) }); return }
  const current = latestBinding.current
  const liveToken = current.getEditorToken?.() ?? captureEditorToken(current)
  if (outcome.kind === 'saved') {
    const applied = refreshed
      ? (sceneCountLabel(handoff.baseEditor, refreshed) ?? C.agent.applied.workflow)
      : C.agent.applied.workflow
    const canExposeRunAction = !isTerminalAbort
      && !!row.run_request
      && !current.locked
      && current.status === handoff.status
      && (!outcome.revision || !liveToken.editorRevision || liveToken.editorRevision === outcome.revision)
    dispatch({
      type: 'AMEND_EXCHANGE',
      id: row.id,
      patch: {
        applied,
        ...(canExposeRunAction ? { action: row.run_request } : {}),
        editorToken: editorTokenKey({
          editorRevision: outcome.revision ?? liveToken.editorRevision,
          localEditSequence: liveToken.localEditSequence,
          fingerprint: snapshotFingerprint(refreshed ?? current.editor),
        }),
      },
    })
    return
  }
  if (!isTerminalAbort && row.run_request) {
    if (current.locked || !isEditorUnchanged(handoff.baseToken, liveToken) || current.status !== handoff.status) {
      dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: { state: 'stale' } })
      return
    }
    dispatch({
      type: 'AMEND_EXCHANGE',
      id: row.id,
      patch: {
        action: row.run_request,
        editorToken: editorTokenKey(liveToken),
      },
    })
  }
}

/**
 * Shared terminal turn reconciliation helper used by both useAgentTurn (grace-abort / stop fallback)
 * and useAgentTimeline (SSE completion / timeline sync) to eliminate duplicate reconciliation paths.
 */
export async function reconcileTerminalExchange({
  key,
  turnId,
  serverRow,
  visibleSaved,
  writing,
  revision,
  handoff,
  activeKeyRef,
  latestBinding,
  dispatch,
  handledRemoteEditors,
  triggerOpsSync,
}: {
  key: string
  turnId: string
  serverRow: SavedAgentExchange
  visibleSaved?: SavedAgentExchange[]
  writing?: boolean
  revision?: string | null
  handoff?: DetachedTurn
  activeKeyRef: RefObject<string>
  latestBinding: RefObject<AgentBinding>
  dispatch: Dispatch<AgentAction>
  handledRemoteEditors: RefObject<Set<string>>
  triggerOpsSync: () => void
}): Promise<void> {
  if (visibleSaved) {
    dispatch({
      type: 'RECONCILE_TURN_TERMINAL',
      key,
      turnId,
      saved: visibleSaved,
      writing: !!writing,
      revision: revision ?? null,
    })
  } else {
    dispatch({ type: 'UPSERT_SSE_EXCHANGE', key, exchange: serverRow, terminal: true })
  }
  if (serverRow.state === 'done') {
    void useStore.getState().loadWf()
    void useStore.getState().loadRounds()
    void useStore.getState().refresh()
    triggerOpsSync()
  }
  if (handoff) {
    await reconcileDetachedOutcome({
      row: serverRow,
      handoff,
      activeKeyRef,
      latestBinding,
      dispatch,
      handledRemoteEditors,
    })
  } else if (serverRow.state === 'done') {
    await latestBinding.current.refresh?.().catch(() => undefined)
  }
}

interface UseAgentTimelineArgs {
  scopeKey: string
  activeKey: string
  activeKeyRef: RefObject<string>
  resolvedScope: string
  open: boolean
  trackingDetached: boolean
  latestBinding: RefObject<AgentBinding>
  stateRef: RefObject<AgentConversationState>
  dispatch: Dispatch<AgentAction>
  operationRef: RefObject<Operation[]>
  isLocallyOwnedTurn: (turnId: string) => boolean
  hasActiveLocalTurn: () => boolean
  shownRef: RefObject<{ open: boolean; tab: string; drawerOpen: boolean; preview: boolean }>
  handledRemoteEditors: RefObject<Set<string>>
  setOpen: (open: boolean) => void
  setTab: (tab: AgentTab) => void
  setPreview: React.Dispatch<React.SetStateAction<PreviewState | null>>
  setDrawerOpen: (open: boolean) => void
  setUnread: (unread: boolean) => void
  triggerOpsSync: () => void
  upsertSession: (patch: Partial<AgentSession> & { key: string }) => void
  reloadSessions: () => Promise<void>
}

export function useAgentTimeline({
  scopeKey, activeKey, activeKeyRef, resolvedScope, open, trackingDetached,
  latestBinding, stateRef, dispatch, operationRef, isLocallyOwnedTurn, hasActiveLocalTurn,
  shownRef, handledRemoteEditors, setOpen, setTab, setPreview, setDrawerOpen, setUnread,
  triggerOpsSync, upsertSession, reloadSessions,
}: UseAgentTimelineArgs) {
  const toast = useStore(s => s.toast)
  const [syncSeq, setSyncSeq] = useState(0)

  // Persistent refs keyed by activeKey so explicit syncs never reset initialized/seenDone/seenOperations.
  const lastRevisionRef = useRef<string | null>(null)
  const initializedForKeyRef = useRef('')
  const seenOperationsRef = useRef(new Set<string>())
  const seenDoneRef = useRef(new Set<string>())
  const wasWritingRef = useRef(false)
  const failedRef = useRef(false)
  const inFlightRef = useRef(false)
  const queuedRef = useRef(false)
  const mountedKeyRef = useRef(activeKey)
  mountedKeyRef.current = activeKey

  const resetTimelineCursor = useCallback(() => {
    lastRevisionRef.current = null
    initializedForKeyRef.current = ''
    seenOperationsRef.current.clear()
    seenDoneRef.current.clear()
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

  useEffect(() => {
    return registerPromptChatHandler(scopeKey, finished => {
      if (!finished) {
        setOpen(true)
        setTab('chat')
        setPreview(null)
        setDrawerOpen(false)
        triggerTimelineSync()
        return resolvedScope === scopeKey ? activeKeyRef.current : undefined
      }
      triggerTimelineSync()
      return undefined
    })
  }, [activeKeyRef, resolvedScope, scopeKey, setDrawerOpen, setOpen, setPreview, setTab, triggerTimelineSync])

  const loadOnce = useCallback(async () => {
    if ((!open && !trackingDetached) || !activeKey || resolvedScope !== scopeKey) return
    if (inFlightRef.current) {
      queuedRef.current = true
      return
    }
    inFlightRef.current = true
    const targetKey = activeKey
    const isStillActive = () => mountedKeyRef.current === targetKey
    try {
      const currentExchanges = stateRef.current.exchanges
      const hadDetachedWorking = currentExchanges.some(row => row.state === 'working' && !row.fresh)
      const alreadyDoneLocal = new Set(currentExchanges.filter(row => row.state === 'done').map(row => row.id))
      const timeline = await api.wf.conversation(targetKey)
      if (!isStillActive()) return

      const { exchanges: saved, writing, revision, pending_question: pendingQuestion } = timeline
      const initialized = initializedForKeyRef.current === targetKey
      const detachedMap = stateRef.current.detachedTurns
      const hasDetachedForKey = Object.values(detachedMap).some(item => item.key === targetKey)

      if (
        initialized
        && revision
        && revision === lastRevisionRef.current
        && !hasDetachedForKey
        && stateRef.current.conversationLoadedKey === targetKey
      ) {
        failedRef.current = false
        return
      }
      if (revision) lastRevisionRef.current = revision

      const visibleSaved = saved.filter(row => !row.background)
      failedRef.current = false

      const resolvedDetached: Array<{ row: SavedAgentExchange; handoff: DetachedTurn }> = []
      const resolvedIds: string[] = []
      for (const row of visibleSaved) {
        const handoff = detachedMap[row.id]
        if (handoff && handoff.key === targetKey && row.state !== 'working') {
          resolvedIds.push(row.id)
          resolvedDetached.push({ row, handoff })
        }
      }
      if (!writing) {
        for (const [turnId, handoff] of Object.entries(detachedMap)) {
          if (handoff.key === targetKey && !visibleSaved.some(row => row.id === turnId)) {
            resolvedIds.push(turnId)
          }
        }
      }

      const resolvedIdSet = new Set(resolvedIds)
      const hasUnresolvedDetached = Object.values(detachedMap).some(
        item => item.key === targetKey && !resolvedIdSet.has(item.id),
      )
      const pending = !!writing || visibleSaved.some(row => row.state === 'working') || hasUnresolvedDetached

      if (resolvedIds.length) {
        dispatch({ type: 'RESOLVE_DETACHED_TURNS', turnIds: resolvedIds })
      }

      dispatch({
        type: 'MERGE_TIMELINE',
        key: targetKey,
        saved: visibleSaved,
        writing: !!writing,
        revision: revision ?? null,
        pendingQuestion: pendingQuestion ?? null,
      })

      for (const { row, handoff } of resolvedDetached) {
        if (handoff.runId || handoff.workspace) continue
        await reconcileDetachedOutcome({
          row,
          handoff,
          activeKeyRef,
          latestBinding,
          dispatch,
          handledRemoteEditors,
        })
      }

      const newlyLinked = visibleSaved.flatMap(exchangeOperationIds).filter(id => !seenOperationsRef.current.has(id))
      for (const id of newlyLinked) seenOperationsRef.current.add(id)
      const needsOpsSync = newlyLinked.some(id => !operationRef.current.some(op => op.operation_id === id))
      const completedIds = visibleSaved.filter(row => row.state === 'done').map(row => row.id)
      const newlyCompleted = initialized
        ? completedIds.filter(id => !seenDoneRef.current.has(id) && !alreadyDoneLocal.has(id))
        : []
      for (const id of completedIds) seenDoneRef.current.add(id)

      const hasResolvedRunDetached = resolvedDetached.some(({ handoff }) => !!handoff.runId)
      const remoteFinished = (hadDetachedWorking && !pending)
        || resolvedDetached.some(({ row }) => row.state === 'done')
        || (initialized && ((wasWritingRef.current && !pending) || newlyCompleted.length > 0))
      initializedForKeyRef.current = targetKey
      wasWritingRef.current = pending

      const hasLocalReq = hasActiveLocalTurn()
      if (needsOpsSync || (remoteFinished && !hasLocalReq)) {
        triggerOpsSync()
      }

      if ((remoteFinished || hasResolvedRunDetached) && !hasLocalReq) {
        if (remoteFinished) {
          void useStore.getState().loadWf()
          void useStore.getState().loadRounds()
          void useStore.getState().refresh()
          if (!shownRef.current.open || shownRef.current.tab !== 'chat') setUnread(true)
          if (shownRef.current.preview) setPreview(prev => (prev ? { ...prev, hadNewReply: true } : prev))
          if (shownRef.current.drawerOpen) void reloadSessions()
        }

        const refreshed = await latestBinding.current.refresh?.().catch(() => undefined)
        for (const { row, handoff } of resolvedDetached) {
          if (!handoff.runId) continue
          await reconcileDetachedOutcome({
            row,
            handoff,
            activeKeyRef,
            latestBinding,
            dispatch,
            handledRemoteEditors,
            preRefreshed: refreshed ?? undefined,
          })
        }
      }
    } catch {
      if (isStillActive()) {
        dispatch({ type: 'MARK_LOADED', key: targetKey })
        if (!failedRef.current && document.visibilityState === 'visible') toast(C.toast.historyFailed, 'err')
      }
      failedRef.current = true
    } finally {
      inFlightRef.current = false
      if (queuedRef.current && isStillActive()) {
        queuedRef.current = false
        void loadOnce()
      }
    }
  }, [
    activeKey, activeKeyRef, dispatch, handledRemoteEditors, hasActiveLocalTurn, latestBinding,
    open, operationRef, reloadSessions, resolvedScope, scopeKey, setPreview, setUnread,
    shownRef, stateRef, toast, trackingDetached, triggerOpsSync,
  ])

  // Initial / explicit one-shot timeline load (no periodic timer).
  useEffect(() => {
    if ((!open && !trackingDetached) || !activeKey || resolvedScope !== scopeKey) return
    void loadOnce()
  }, [activeKey, loadOnce, open, resolvedScope, scopeKey, syncSeq, trackingDetached])

  const sseEnabled = (open || trackingDetached) && !!activeKey && resolvedScope === scopeKey

  useStudioEvent('exchange', frame => {
    const payload = frame.data
    if (payload.phase === 'session_updated') {
      if (payload.session) upsertSession(payload.session)
      if (shownRef.current.drawerOpen) void reloadSessions()
      return
    }
    if (payload.phase === 'session_deleted') {
      if (shownRef.current.drawerOpen) void reloadSessions()
      return
    }
    if (payload.session_key !== activeKey) return
    const isLocallyOwned = !!payload.turn_id && isLocallyOwnedTurn(payload.turn_id)

    if (payload.phase === 'started') {
      if (!isLocallyOwned && payload.exchange && !payload.exchange.background) {
        wasWritingRef.current = true
        dispatch({ type: 'UPSERT_SSE_EXCHANGE', key: activeKey, exchange: payload.exchange })
      }
      return
    }

    if (payload.phase === 'delta') {
      if (isLocallyOwned) return
      if (payload.exchange) {
        if (!payload.exchange.background) {
          dispatch({ type: 'UPSERT_SSE_EXCHANGE', key: activeKey, exchange: payload.exchange })
        }
      } else if (payload.event) {
        const ev = payload.event
        if (ev.type === 'text_delta') {
          dispatch({ type: 'APPEND_DELTA', id: payload.turn_id, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'thinking_delta') {
          dispatch({ type: 'APPEND_THINKING', id: payload.turn_id, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'thinking') {
          dispatch({ type: 'APPEND_THINKING', id: payload.turn_id, text: ev.text, blockId: ev.block_id, replace: true })
        } else if (ev.type === 'assistant_segment') {
          dispatch({ type: 'UPSERT_TEXT_SEGMENT', id: payload.turn_id, text: ev.text, blockId: ev.block_id })
        } else if (ev.type === 'plan') {
          dispatch({ type: 'UPSERT_PLAN', id: payload.turn_id, items: ev.items })
        } else if (ev.type === 'host_approval') {
          dispatch({ type: 'UPSERT_HOST_APPROVAL', id: payload.turn_id, state: ev.state, kind: ev.kind, summary: ev.summary })
        }
      }
      return
    }

    // Terminal phase: done / error / stopped
    if (isLocallyOwned) return
    const rawRow = payload.exchange
    if (!rawRow || rawRow.background) return
    const resultProposals = payload.result?.type === 'done' && Array.isArray(payload.result.proposals)
      ? payload.result.proposals
      : undefined
    const row: SavedAgentExchange = resultProposals?.length
      ? { ...rawRow, proposals: savedProposals(resultProposals, rawRow.proposals) }
      : rawRow
    if (resultProposals?.length) {
      for (const proposal of resultProposals) publishProposalStatus(proposal)
    }
    wasWritingRef.current = false
    if (row.state === 'done') seenDoneRef.current.add(row.id)
    const handoff = stateRef.current.detachedTurns[row.id]
    if (!shownRef.current.open || shownRef.current.tab !== 'chat') setUnread(true)
    if (shownRef.current.preview) setPreview(prev => (prev ? { ...prev, hadNewReply: true } : prev))
    if (shownRef.current.drawerOpen) void reloadSessions()
    void reconcileTerminalExchange({
      key: activeKey,
      turnId: row.id,
      serverRow: row,
      handoff,
      activeKeyRef,
      latestBinding,
      dispatch,
      handledRemoteEditors,
      triggerOpsSync,
    })
  }, sseEnabled)

  useStudioEvent('question', frame => {
    const q = frame.data
    if (q.session_key !== activeKey) return
    if (q.turn_id && isLocallyOwnedTurn(q.turn_id)) return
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

  useStudioReset(() => {
    lastRevisionRef.current = null
    void loadOnce()
  }, sseEnabled)

  return {
    triggerTimelineSync,
    resetTimelineCursor,
  }
}
