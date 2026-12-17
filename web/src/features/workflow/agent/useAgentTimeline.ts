import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from 'react'
import { api, promptChatEvent } from '../../../api/client'
import type { ErrorCode, Operation, SavedAgentExchange } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { exchangeOperationIds } from './agentHistory'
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
    // Historical/no-edit exchange: verify handoff token and run status before exposing run_request.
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

interface UseAgentTimelineArgs {
  scopeKey: string
  activeKey: string
  activeKeyRef: RefObject<string>
  resolvedScope: string
  open: boolean
  trackingDetached: boolean
  bindingStatus: AgentBinding['status']
  latestBinding: RefObject<AgentBinding>
  stateRef: RefObject<AgentConversationState>
  dispatch: Dispatch<AgentAction>
  operationRef: RefObject<Operation[]>
  hasActiveLocalRequest: () => boolean
  shownRef: RefObject<{ open: boolean; tab: string; drawerOpen: boolean; preview: boolean }>
  handledRemoteEditors: RefObject<Set<string>>
  setOpen: (open: boolean) => void
  setTab: (tab: AgentTab) => void
  setPreview: React.Dispatch<React.SetStateAction<PreviewState | null>>
  setDrawerOpen: (open: boolean) => void
  setUnread: (unread: boolean) => void
  triggerOpsSync: () => void
  reloadSessions: () => Promise<void>
}

export function useAgentTimeline({
  scopeKey, activeKey, activeKeyRef, resolvedScope, open, trackingDetached,
  bindingStatus, latestBinding, stateRef, dispatch, operationRef, hasActiveLocalRequest,
  shownRef, handledRemoteEditors, setOpen, setTab, setPreview, setDrawerOpen, setUnread,
  triggerOpsSync, reloadSessions,
}: UseAgentTimelineArgs) {
  const toast = useStore(s => s.toast)
  const [chatRevision, setChatRevision] = useState(0)
  const [promptRequests, setPromptRequests] = useState({ scope: scopeKey, count: 0 })
  const lastRevisionRef = useRef<string | null>(null)
  const missingPollCountRef = useRef(new Map<string, number>())

  const watchPrompts = (promptRequests.scope === scopeKey && promptRequests.count > 0) || bindingStatus === 'running'

  const triggerTimelineSync = useCallback(() => {
    lastRevisionRef.current = null
    setChatRevision(v => v + 1)
  }, [])

  const resetTimelineCursor = useCallback(() => {
    lastRevisionRef.current = null
    missingPollCountRef.current.clear()
  }, [])

  useEffect(() => {
    function show(event: Event) {
      const detail = (event as CustomEvent<{ scope: string; finished: boolean; key?: string }>).detail
      if (detail.scope !== scopeKey) return
      setPromptRequests(previous => ({
        scope: scopeKey,
        count: Math.max(0, (previous.scope === scopeKey ? previous.count : 0) + (detail.finished ? -1 : 1)),
      }))
      if (!detail.finished) {
        if (resolvedScope === scopeKey) detail.key = activeKeyRef.current
        setOpen(true)
        setTab('chat')
        setPreview(null)
        setDrawerOpen(false)
      }
      triggerTimelineSync()
    }
    window.addEventListener(promptChatEvent, show)
    return () => window.removeEventListener(promptChatEvent, show)
  }, [activeKeyRef, resolvedScope, scopeKey, setDrawerOpen, setOpen, setPreview, setTab, triggerTimelineSync])

  useEffect(() => {
    if ((!open && !trackingDetached) || !activeKey || resolvedScope !== scopeKey) return
    let active = true
    let timer = 0
    let inFlight = false
    let queued = false
    let initialized = false
    let pending = stateRef.current.exchanges.some(row => row.state === 'working')
    let wasWriting = pending
    let failed = false
    const seenOperations = new Set<string>()
    const seenDone = new Set<string>()

    function schedule() {
      if (!active) return
      clearTimeout(timer)
      if (watchPrompts || pending) {
        timer = window.setTimeout(() => void load(), 1200)
      } else if (open && document.visibilityState === 'visible') {
        timer = window.setTimeout(() => void load(), 4000)
      }
    }

    async function load() {
      if (!active) return
      if (inFlight) {
        queued = true
        return
      }
      inFlight = true
      clearTimeout(timer)
      try {
        const currentExchanges = stateRef.current.exchanges
        const hadDetachedWorking = currentExchanges.some(row => row.state === 'working' && !row.fresh)
        const alreadyDoneLocal = new Set(currentExchanges.filter(row => row.state === 'done').map(row => row.id))
        const { exchanges: saved, writing, revision } = await api.wf.conversation(activeKey)
        if (!active) return

        const detachedMap = stateRef.current.detachedTurns
        const hasDetachedForKey = Object.values(detachedMap).some(item => item.key === activeKey)
        // Fast path: opaque server revision matches last applied snapshot and no detached turn is awaiting resolution.
        if (
          initialized
          && revision
          && revision === lastRevisionRef.current
          && !hasDetachedForKey
          && stateRef.current.conversationLoadedKey === activeKey
        ) {
          failed = false
          return
        }
        if (revision) lastRevisionRef.current = revision

        const visibleSaved = saved.filter(row => !row.background)
        failed = false

        const resolvedDetached: Array<{ row: SavedAgentExchange; handoff: DetachedTurn }> = []
        const resolvedIds: string[] = []
        for (const row of visibleSaved) {
          const handoff = detachedMap[row.id]
          if (handoff && handoff.key === activeKey) {
            missingPollCountRef.current.delete(row.id)
            if (row.state !== 'working') {
              resolvedIds.push(row.id)
              resolvedDetached.push({ row, handoff })
            }
          }
        }

        // Avoid dropping detached tracking on a single early empty poll; require two consecutive quiet polls.
        if (writing) {
          for (const [turnId, handoff] of Object.entries(detachedMap)) {
            if (handoff.key === activeKey) {
              missingPollCountRef.current.delete(turnId)
            }
          }
        } else {
          for (const [turnId, handoff] of Object.entries(detachedMap)) {
            if (handoff.key === activeKey && !visibleSaved.some(row => row.id === turnId)) {
              const misses = (missingPollCountRef.current.get(turnId) ?? 0) + 1
              if (misses >= 2) {
                missingPollCountRef.current.delete(turnId)
                resolvedIds.push(turnId)
              } else {
                missingPollCountRef.current.set(turnId, misses)
              }
            }
          }
        }

        const resolvedIdSet = new Set(resolvedIds)
        const hasUnresolvedDetached = Object.values(detachedMap).some(
          item => item.key === activeKey && !resolvedIdSet.has(item.id),
        )
        pending = !!writing || visibleSaved.some(row => row.state === 'working') || hasUnresolvedDetached

        if (resolvedIds.length) {
          dispatch({ type: 'RESOLVE_DETACHED_TURNS', turnIds: resolvedIds })
        }

        dispatch({
          type: 'MERGE_TIMELINE',
          key: activeKey,
          saved: visibleSaved,
          writing: !!writing,
          revision: revision ?? null,
        })

        // Handle detached outcomes for unsaved drafts immediately.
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

        const newlyLinked = visibleSaved.flatMap(exchangeOperationIds).filter(id => !seenOperations.has(id))
        for (const id of newlyLinked) seenOperations.add(id)
        const needsOpsSync = newlyLinked.some(id => !operationRef.current.some(op => op.operation_id === id))
        const completedIds = visibleSaved.filter(row => row.state === 'done').map(row => row.id)
        const newlyCompleted = initialized
          ? completedIds.filter(id => !seenDone.has(id) && !alreadyDoneLocal.has(id))
          : []
        for (const id of completedIds) seenDone.add(id)

        const hasResolvedRunDetached = resolvedDetached.some(({ handoff }) => !!handoff.runId)
        const remoteFinished = (hadDetachedWorking && !pending)
          || resolvedDetached.some(({ row }) => row.state === 'done')
          || (initialized && ((wasWriting && !pending) || newlyCompleted.length > 0))
        initialized = true
        wasWriting = pending

        if (needsOpsSync || (remoteFinished && !hasActiveLocalRequest())) {
          triggerOpsSync()
        }

        if ((remoteFinished || hasResolvedRunDetached) && !hasActiveLocalRequest()) {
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
        if (active) {
          dispatch({ type: 'MARK_LOADED', key: activeKey })
          if (!failed && document.visibilityState === 'visible') toast(C.toast.historyFailed, 'err')
        }
        failed = true
      } finally {
        inFlight = false
        if (active) {
          if (queued) {
            queued = false
            void load()
          } else {
            schedule()
          }
        }
      }
    }

    function resume() {
      if (!active || document.visibilityState === 'hidden') return
      lastRevisionRef.current = null
      if (open) triggerOpsSync()
      void load()
    }

    document.addEventListener('visibilitychange', resume)
    window.addEventListener('pageshow', resume)
    window.addEventListener('online', resume)
    void load()
    return () => {
      active = false
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', resume)
      window.removeEventListener('pageshow', resume)
      window.removeEventListener('online', resume)
    }
  }, [
    activeKey, activeKeyRef, chatRevision, dispatch, handledRemoteEditors, hasActiveLocalRequest,
    latestBinding, open, operationRef, reloadSessions, resolvedScope, scopeKey, setPreview, setUnread,
    shownRef, stateRef, toast, trackingDetached, triggerOpsSync, watchPrompts,
  ])

  return {
    triggerTimelineSync,
    resetTimelineCursor,
  }
}
