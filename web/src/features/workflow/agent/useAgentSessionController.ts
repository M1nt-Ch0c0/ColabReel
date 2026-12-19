import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type MutableRefObject, type RefObject } from 'react'
import { ApiError } from '../../../api/client'
import { normalizeWorkflowDef, type AgentSession, type SessionTarget } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import { useAgentSessions } from '../useAgentSessions'
import { workflowLink } from '../workspace/workflowNavigation'
import type { AgentAction, AgentConversationState } from './agentReducer'
import type { AgentBinding, AgentTab, DetachedTurn } from './agentTypes'
import {
  canonicalDraftId,
  deriveStageTarget,
  findLatestDraftSnapshot,
  isValidSessionKey,
  mintAgentSessionKey,
  normalizeSessionTarget,
  readStoredActiveSessionKey,
  resolveTargetLabel,
  stripDraftPrefix,
  writeStoredActiveSessionKey,
} from './sessionTarget'

export interface ActiveSessionOverride {
  session: AgentSession
  afterReloadSeq: number
}

/**
 * Pure selector resolving the active session from the reloaded session list vs an in-flight
 * SSE/mutation override. Uses monotonic `reloadSeq` instead of `updated_at` timestamps so
 * timestamp-preserving updates (e.g. DELETE /runs/{id} detach or workflow renames) are never shadowed.
 */
export function resolveActiveSessionRecord(params: {
  activeKey: string
  sessions: readonly AgentSession[] | null
  reloadSeq: number
  override: ActiveSessionOverride | null
}): AgentSession | null {
  const { activeKey, sessions, reloadSeq, override } = params
  if (!activeKey) return null
  const fromList = sessions?.find(s => s.key === activeKey) ?? null
  if (override && override.session.key === activeKey && override.afterReloadSeq >= reloadSeq) {
    return override.session
  }
  return fromList
}

export interface AgentSessionScopeState {
  sessionsHook: ReturnType<typeof useAgentSessions>
  activeKey: string
  setActiveKey: (key: string, opts?: { explicit?: boolean }) => void
  activeKeyRef: MutableRefObject<string>
  activeSession: AgentSession | null
  activeSessionTarget: SessionTarget
  activeSessionTargetRef: MutableRefObject<SessionTarget>
  activeSessionMessageCountRef: MutableRefObject<number>
  detachedKeys: ReadonlySet<string>
  sessionReady: boolean
  sessionReadyRef: MutableRefObject<boolean>
  sessionLoadError: boolean
  retryLoadSessions: () => void
  bootRetrySeq: number
  explicitSessionChangeRef: MutableRefObject<number>
  sessionTransitioning: boolean
  setSessionTransitioning: Dispatch<React.SetStateAction<boolean>>
  sessionTransitioningRef: MutableRefObject<boolean>
  rebindingKeys: ReadonlySet<string>
  rebindingKeysRef: MutableRefObject<Set<string>>
  isSessionRebinding: (key: string) => boolean
  setSessionRebinding: (key: string, active: boolean) => void
  pending: PendingAction | null
  setPending: Dispatch<React.SetStateAction<PendingAction | null>>
  drawerOpen: boolean
  setDrawerOpen: Dispatch<React.SetStateAction<boolean>>
  clearConfirm: boolean
  setClearConfirm: Dispatch<React.SetStateAction<boolean>>
  helpNote: boolean
  setHelpNote: Dispatch<React.SetStateAction<boolean>>
  drafts: MutableRefObject<Map<string, string>>
  pendingConfirmed: MutableRefObject<boolean>
  applySessionPatch: (patch: Partial<AgentSession> & { key: string }) => void
  setSessionReady: Dispatch<React.SetStateAction<boolean>>
  setSessionLoadError: Dispatch<React.SetStateAction<boolean>>
  ensureSessionKey: () => string
}

/**
 * Global first-class active session state holder.
 * Active session key persists in sessionStorage (`colabreel.activeSession`) and is completely
 * independent of workspace/run navigation.
 */
export function useAgentSessionScope(): AgentSessionScopeState {
  const sessionsHook = useAgentSessions()
  const [activeKey, setActiveKeyRaw] = useState<string>(() => readStoredActiveSessionKey())
  const [activeSessionOverride, setActiveSessionOverride] = useState<ActiveSessionOverride | null>(null)
  // Stay not-ready until initial global session bootstrap resolves so activeSession.target is hydrated
  // before first Send or prompt-chat hook runs.
  const [sessionReady, setSessionReady] = useState<boolean>(false)
  const [sessionLoadError, setSessionLoadError] = useState(false)
  const [bootRetrySeq, setBootRetrySeq] = useState(0)
  const [sessionTransitioning, setSessionTransitioning] = useState(false)
  const [rebindingKeys, setRebindingKeys] = useState<ReadonlySet<string>>(() => new Set())
  const [detachedKeys, setDetachedKeys] = useState<ReadonlySet<string>>(() => new Set())
  const [pending, setPending] = useState<PendingAction | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [clearConfirm, setClearConfirm] = useState(false)
  const [helpNote, setHelpNote] = useState(false)

  const drafts = useRef(new Map<string, string>())
  const pendingConfirmed = useRef(false)
  const explicitSessionChangeRef = useRef(0)
  const rebindingKeysRef = useRef(new Set<string>())
  const lastKnownTargetByKeyRef = useRef(new Map<string, SessionTarget['kind']>())
  const activeKeyRef = useRef(activeKey)
  activeKeyRef.current = activeKey
  const sessionReadyRef = useRef(sessionReady)
  sessionReadyRef.current = sessionReady
  const sessionTransitioningRef = useRef(false)

  const setActiveKey = useCallback((nextKey: string, opts?: { explicit?: boolean }) => {
    if (opts?.explicit) explicitSessionChangeRef.current += 1
    activeKeyRef.current = nextKey
    writeStoredActiveSessionKey(nextKey)
    setActiveKeyRaw(nextKey)
    setActiveSessionOverride(prev => (prev && prev.session.key === nextKey ? prev : null))
  }, [])

  const ensureSessionKey = useCallback(() => {
    if (isValidSessionKey(activeKeyRef.current)) return activeKeyRef.current
    const fresh = mintAgentSessionKey()
    setActiveKey(fresh, { explicit: true })
    return fresh
  }, [setActiveKey])

  const retryLoadSessions = useCallback(() => {
    setSessionLoadError(false)
    setBootRetrySeq(v => v + 1)
  }, [])

  const isSessionRebinding = useCallback((key: string) => {
    return !!key && rebindingKeysRef.current.has(key)
  }, [])

  const setSessionRebinding = useCallback((key: string, active: boolean) => {
    if (!key) return
    if (active) rebindingKeysRef.current.add(key)
    else rebindingKeysRef.current.delete(key)
    setRebindingKeys(new Set(rebindingKeysRef.current))
  }, [])

  // Track previous target kinds across reloads to distinguish removed-run detach from unbound WorkflowStart chats.
  useEffect(() => {
    if (!sessionsHook.sessions) return
    const nextDetached = new Set(detachedKeys)
    let detachedChanged = false
    for (const s of sessionsHook.sessions) {
      const prevKind = lastKnownTargetByKeyRef.current.get(s.key)
      const curKind = s.target?.kind ?? 'none'
      if ((prevKind === 'workflow_run' || prevKind === 'workflow_draft') && curKind === 'none') {
        if (!nextDetached.has(s.key)) {
          nextDetached.add(s.key)
          detachedChanged = true
        }
      } else if (curKind !== 'none' && nextDetached.has(s.key)) {
        nextDetached.delete(s.key)
        detachedChanged = true
      }
      lastKnownTargetByKeyRef.current.set(s.key, curKind)
    }
    if (detachedChanged) setDetachedKeys(nextDetached)
    // Clear any stale override superseded by a newer reloadSeq.
    setActiveSessionOverride(prev => (prev && prev.afterReloadSeq < sessionsHook.reloadSeq ? null : prev))
  }, [sessionsHook.reloadSeq, sessionsHook.sessions]) // eslint-disable-line react-hooks/exhaustive-deps

  const applySessionPatch = useCallback((patch: Partial<AgentSession> & { key: string }) => {
    if (patch.target) {
      const prevKind = lastKnownTargetByKeyRef.current.get(patch.key)
      const curKind = patch.target.kind
      if ((prevKind === 'workflow_run' || prevKind === 'workflow_draft') && curKind === 'none') {
        setDetachedKeys(prev => (prev.has(patch.key) ? prev : new Set([...prev, patch.key])))
      } else if (curKind !== 'none') {
        setDetachedKeys(prev => {
          if (!prev.has(patch.key)) return prev
          const next = new Set(prev)
          next.delete(patch.key)
          return next
        })
      }
      lastKnownTargetByKeyRef.current.set(patch.key, curKind)
    }
    sessionsHook.upsertSession(patch)
    if (patch.key === activeKeyRef.current) {
      const curReloadSeq = sessionsHook.reloadSeqRef.current
      setActiveSessionOverride(prev => {
        if (patch.target && typeof patch.updated_at === 'string') {
          return { session: patch as AgentSession, afterReloadSeq: curReloadSeq }
        }
        const base = (prev && prev.session.key === patch.key ? prev.session : null)
          ?? sessionsHook.sessions?.find(s => s.key === patch.key)
          ?? null
        if (!base) return prev
        return { session: { ...base, ...patch }, afterReloadSeq: curReloadSeq }
      })
    }
  }, [sessionsHook.reloadSeqRef, sessionsHook.sessions, sessionsHook.upsertSession])

  const activeSession = useMemo(
    () => resolveActiveSessionRecord({
      activeKey,
      sessions: sessionsHook.sessions,
      reloadSeq: sessionsHook.reloadSeq,
      override: activeSessionOverride,
    }),
    [activeKey, activeSessionOverride, sessionsHook.reloadSeq, sessionsHook.sessions],
  )

  const activeSessionTarget = useMemo(
    () => normalizeSessionTarget(activeSession?.target),
    [activeSession?.target],
  )
  const activeSessionTargetRef = useRef<SessionTarget>(activeSessionTarget)
  activeSessionTargetRef.current = activeSessionTarget

  const activeSessionMessageCountRef = useRef<number>(activeSession?.message_count ?? 0)
  activeSessionMessageCountRef.current = activeSession?.message_count ?? 0

  return {
    sessionsHook,
    activeKey,
    setActiveKey,
    activeKeyRef,
    activeSession,
    activeSessionTarget,
    activeSessionTargetRef,
    activeSessionMessageCountRef,
    detachedKeys,
    sessionReady,
    sessionReadyRef,
    sessionLoadError,
    retryLoadSessions,
    bootRetrySeq,
    explicitSessionChangeRef,
    sessionTransitioning,
    setSessionTransitioning,
    sessionTransitioningRef,
    rebindingKeys,
    rebindingKeysRef,
    isSessionRebinding,
    setSessionRebinding,
    pending,
    setPending,
    drawerOpen,
    setDrawerOpen,
    clearConfirm,
    setClearConfirm,
    helpNote,
    setHelpNote,
    drafts,
    pendingConfirmed,
    applySessionPatch,
    setSessionReady,
    setSessionLoadError,
    ensureSessionKey,
  }
}

interface UseAgentSessionActionsArgs {
  scope: AgentSessionScopeState
  latestBinding: RefObject<AgentBinding>
  stateRef: RefObject<AgentConversationState>
  open: boolean
  busy: boolean
  hasActiveTurn: () => boolean
  detachLocalTurn: () => void
  stop: () => Promise<void>
  dispatch: Dispatch<AgentAction>
  input: string
  setInput: (value: string) => void
  clearImages: (sessionKey: string) => void
  resetOperations: () => void
  resetTimelineCursor: () => void
  requestImmediateScroll: () => void
  handledRemoteEditors: RefObject<Set<string>>
  turnHandoffsRef: RefObject<Map<string, DetachedTurn>>
  setTab: (tab: AgentTab) => void
  onDismissPopovers: () => void
}

export function useAgentSessionActions({
  scope, latestBinding, stateRef, open, busy, hasActiveTurn, detachLocalTurn, stop, dispatch,
  input, setInput, clearImages, resetOperations, resetTimelineCursor,
  requestImmediateScroll, handledRemoteEditors, turnHandoffsRef,
  setTab, onDismissPopovers,
}: UseAgentSessionActionsArgs) {
  const toast = useStore(s => s.toast)
  const {
    sessionsHook, activeKeyRef, setActiveKey, setSessionReady, setSessionLoadError, bootRetrySeq,
    explicitSessionChangeRef, setSessionTransitioning, sessionTransitioningRef,
    isSessionRebinding, setSessionRebinding, pending, setPending,
    drawerOpen, setDrawerOpen, setClearConfirm, setHelpNote, drafts, pendingConfirmed,
    applySessionPatch,
  } = scope

  const inputRef = useRef(input)
  inputRef.current = input
  const clearingKeysRef = useRef(new Set<string>())

  const switchActiveSession = useCallback((
    nextKey: string,
    saveDraft = true,
    carryInput = false,
    explicit = true,
  ) => {
    const inProgressInput = inputRef.current
    if (activeKeyRef.current && saveDraft) {
      drafts.current.set(activeKeyRef.current, inProgressInput)
    }
    detachLocalTurn()
    turnHandoffsRef.current.clear()
    handledRemoteEditors.current.clear()
    dispatch({ type: 'RESET_SESSION', clearDetached: true })
    resetOperations()
    resetTimelineCursor()
    setPending(null)
    pendingConfirmed.current = false
    setClearConfirm(false)
    setHelpNote(false)
    onDismissPopovers()
    requestImmediateScroll()
    setActiveKey(nextKey, { explicit })
    const saved = drafts.current.get(nextKey)
    setInput(saved !== undefined && saved !== '' ? saved : (carryInput ? inProgressInput : (saved ?? '')))
  }, [
    activeKeyRef, detachLocalTurn, dispatch, drafts, handledRemoteEditors, onDismissPopovers,
    pendingConfirmed, requestImmediateScroll, resetOperations, resetTimelineCursor, setActiveKey,
    setClearConfirm, setHelpNote, setInput, setPending, turnHandoffsRef,
  ])

  // Initial global session bootstrap: loads global interactive sessions once on mount (or retry),
  // hydrating activeSession.target before enabling Send, and skipping auto-switch if user explicitly
  // switched or created a session while bootstrap was in flight.
  useEffect(() => {
    let alive = true
    const startExplicit = explicitSessionChangeRef.current
    setSessionLoadError(false)
    void sessionsHook.reload().then(list => {
      if (!alive) return
      if (list === null) {
        if (explicitSessionChangeRef.current !== startExplicit) {
          setSessionReady(true)
          setSessionLoadError(false)
        } else if (!isValidSessionKey(activeKeyRef.current)) {
          setSessionLoadError(true)
        } else {
          setSessionReady(true)
        }
        return
      }
      if (explicitSessionChangeRef.current !== startExplicit) {
        setSessionReady(true)
        setSessionLoadError(false)
        return
      }
      const stored = activeKeyRef.current
      if (isValidSessionKey(stored) && list.some(s => s.key === stored)) {
        setSessionReady(true)
        setSessionLoadError(false)
        return
      }
      if (list.length > 0) {
        const newestKey = list[0].key
        if (newestKey !== activeKeyRef.current && !hasActiveTurn()) {
          switchActiveSession(newestKey, false, true, false)
        } else if (!activeKeyRef.current) {
          setActiveKey(newestKey)
        }
      } else {
        const nextKey = isValidSessionKey(stored) ? stored : mintAgentSessionKey()
        if (nextKey !== activeKeyRef.current) {
          setActiveKey(nextKey)
        }
      }
      setSessionReady(true)
      setSessionLoadError(false)
    })
    return () => { alive = false }
  }, [bootRetrySeq]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (open && drawerOpen) {
      void sessionsHook.reload()
    }
  }, [open, drawerOpen, sessionsHook.reload])

  const runSessionTransition = useCallback(async (fn: () => Promise<void>) => {
    if (sessionTransitioningRef.current) return
    sessionTransitioningRef.current = true
    setSessionTransitioning(true)
    try {
      await fn()
    } finally {
      sessionTransitioningRef.current = false
      setSessionTransitioning(false)
    }
  }, [sessionTransitioningRef, setSessionTransitioning])

  // Instant, non-blocking "新对话": always mints an unpinned global `as_*` session
  // (even while another session is running in the background!).
  const handleNewSessionClick = useCallback(() => {
    if (sessionTransitioningRef.current) return
    void runSessionTransition(async () => {
      try {
        const created = await sessionsHook.create({ target: { kind: 'none' } })
        switchActiveSession(created.key, true)
        applySessionPatch(created)
        setSessionReady(true)
        setDrawerOpen(false)
        setTab('chat')
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [
    applySessionPatch, runSessionTransition, sessionTransitioningRef, sessionsHook,
    setDrawerOpen, setSessionReady, setTab, switchActiveSession, toast,
  ])

  // Instant, non-blocking session switch: switches active chat immediately without
  // mutating the current stage or cancelling any background running turn!
  const handleOpenSession = useCallback((s: AgentSession) => {
    if (sessionTransitioningRef.current) return
    if (s.key === activeKeyRef.current) {
      setDrawerOpen(false)
      setTab('chat')
      return
    }
    switchActiveSession(s.key, true)
    applySessionPatch(s)
    setDrawerOpen(false)
    setTab('chat')
  }, [activeKeyRef, applySessionPatch, sessionTransitioningRef, setDrawerOpen, setTab, switchActiveSession])

  const handleRemoteSessionDeleted = useCallback((deletedKey: string, nextActive: AgentSession | null) => {
    sessionsHook.removeLocal(deletedKey)
    drafts.current.delete(deletedKey)
    clearImages(deletedKey)
    // Ignore backend next_active redirect while a local `/clear` (forceFreshEmpty) is in flight for this key.
    if (clearingKeysRef.current.has(deletedKey)) return
    if (deletedKey === activeKeyRef.current) {
      const nextKey = nextActive?.key || mintAgentSessionKey()
      switchActiveSession(nextKey, false)
      if (nextActive) applySessionPatch(nextActive)
    }
  }, [activeKeyRef, applySessionPatch, clearImages, drafts, sessionsHook, switchActiveSession])

  const removeSessionUnchecked = useCallback(async (targetKey: string, forceFreshEmpty = false) => {
    if (forceFreshEmpty) clearingKeysRef.current.add(targetKey)
    try {
      const { next_active } = await sessionsHook.remove(targetKey)
      drafts.current.delete(targetKey)
      clearImages(targetKey)
      if (targetKey === activeKeyRef.current) {
        const nextKey = forceFreshEmpty
          ? mintAgentSessionKey()
          : (next_active?.key || mintAgentSessionKey())
        switchActiveSession(nextKey, false)
        if (!forceFreshEmpty && next_active) applySessionPatch(next_active)
      }
      return next_active
    } finally {
      if (forceFreshEmpty) clearingKeysRef.current.delete(targetKey)
    }
  }, [activeKeyRef, applySessionPatch, clearImages, drafts, sessionsHook, switchActiveSession])

  const executeClearSession = useCallback(async () => {
    await runSessionTransition(async () => {
      try {
        await removeSessionUnchecked(activeKeyRef.current, true)
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [activeKeyRef, removeSessionUnchecked, runSessionTransition, toast])

  const executeDeleteSession = useCallback(async (targetKey: string) => {
    const work = async () => {
      try {
        await removeSessionUnchecked(targetKey, false)
      } catch (err) {
        toast(
          err instanceof ApiError && err.code === 'session_busy'
            ? errorCopy('session_busy').text
            : C.agent.session.removeFailed,
          'err',
        )
      }
    }
    if (targetKey === activeKeyRef.current) {
      await runSessionTransition(work)
      return
    }
    await work()
  }, [activeKeyRef, removeSessionUnchecked, runSessionTransition, toast])

  const handleDeleteSession = useCallback(async (s: AgentSession) => {
    if (s.running || sessionTransitioningRef.current) return
    if (s.key === activeKeyRef.current && busy) {
      setPending({ kind: 'delete', key: s.key })
      return
    }
    await executeDeleteSession(s.key)
  }, [activeKeyRef, busy, executeDeleteSession, sessionTransitioningRef, setPending])

  const runPendingAction = useCallback((action: PendingAction) => {
    if (action.kind === 'clear') void executeClearSession()
    else if (action.kind === 'delete' && action.key) void executeDeleteSession(action.key)
  }, [executeClearSession, executeDeleteSession])

  const handleConfirmPending = useCallback(() => {
    if (!pending) return
    if (!hasActiveTurn()) {
      pendingConfirmed.current = false
      const action = pending
      setPending(null)
      runPendingAction(action)
      return
    }
    pendingConfirmed.current = true
    void stop()
  }, [hasActiveTurn, pending, pendingConfirmed, runPendingAction, setPending, stop])

  const handleCancelPending = useCallback(() => {
    pendingConfirmed.current = false
    setPending(null)
  }, [pendingConfirmed, setPending])

  useEffect(() => {
    if (busy || !pending) return
    if (pendingConfirmed.current) {
      pendingConfirmed.current = false
      const action = pending
      setPending(null)
      runPendingAction(action)
    } else {
      setPending(null)
    }
  }, [busy, pending, pendingConfirmed, runPendingAction, setPending])

  const handleGoToTarget = useCallback((target: SessionTarget) => {
    const store = useStore.getState()
    if (target.kind === 'image' || target.kind === 'video') {
      store.setWorkspace(target.kind)
      return
    }
    if (target.kind === 'workflow_run' && target.run_id) {
      latestBinding.current.openRun(target.run_id)
      return
    }
    if (target.kind === 'workflow_draft' && target.draft_id) {
      const canon = canonicalDraftId(target.draft_id)
      const openDraft = latestBinding.current.openDraft
      if (store.wfDraft && canonicalDraftId(store.wfDraft.draftId) === canon) {
        if (store.workspace === 'workflow' && openDraft) {
          void openDraft(store.wfDraft.workflow, {
            draftId: store.wfDraft.draftId,
            topic: store.wfDraft.topic,
            pendingAction: store.wfDraft.pendingAction,
          })
          return
        }
        store.setWfRun(null)
        store.setWorkspace('workflow')
        workflowLink()
        return
      }
      const snap = findLatestDraftSnapshot(stateRef.current.exchanges, canon)
      if (!snap) return
      const workflow = normalizeWorkflowDef(snap.workflow)
      const topic = snap.topic
      const draftId = stripDraftPrefix(canon)
      if (store.workspace === 'workflow' && openDraft) {
        void openDraft(workflow, { draftId, topic })
        return
      }
      store.setWfRun(null)
      store.setWfDraft({
        draftId,
        workflow,
        topic,
        pendingAction: null,
      })
      store.setWorkspace('workflow')
      workflowLink()
    }
  }, [latestBinding, stateRef])

  const handleMaterializedDraft = useCallback((sessionKey: string, draftId: string) => {
    if (!sessionKey || !draftId || isSessionRebinding(sessionKey)) return
    const nextTarget: SessionTarget = { kind: 'workflow_draft', draft_id: canonicalDraftId(draftId) }
    setSessionRebinding(sessionKey, true)
    void sessionsHook.updateTarget(sessionKey, nextTarget)
      .then(updated => { applySessionPatch(updated) })
      .catch(() => { /* Best-effort auto-pin after WorkflowStart materializes a draft. */ })
      .finally(() => { setSessionRebinding(sessionKey, false) })
  }, [applySessionPatch, isSessionRebinding, sessionsHook, setSessionRebinding])

  const handleRebindToCurrentPage = useCallback(async () => {
    const key = activeKeyRef.current
    if (!key || isSessionRebinding(key)) return
    const nextTarget = deriveStageTarget(latestBinding.current)
    if (nextTarget.kind === 'none') return
    setSessionRebinding(key, true)
    try {
      const updated = await sessionsHook.updateTarget(key, nextTarget)
      applySessionPatch(updated)
      if (activeKeyRef.current === key) {
        const store = useStore.getState()
        const label = resolveTargetLabel(updated.target, {
          session: updated,
          wfRuns: store.wfData?.runs,
          wfDraft: store.wfDraft,
          binding: latestBinding.current,
          exchanges: stateRef.current.exchanges,
        })
        toast(C.agent.context.rebound(label), 'ok')
      }
    } catch (err) {
      if (activeKeyRef.current !== key) return
      if (err instanceof ApiError && err.code === 'session_busy') {
        toast(C.agent.context.rebindBusy, 'err')
      } else if (err instanceof ApiError && err.code === 'host_disconnected') {
        toast(C.agent.context.rebindOffline, 'err')
      } else {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    } finally {
      setSessionRebinding(key, false)
    }
  }, [
    activeKeyRef, applySessionPatch, isSessionRebinding, latestBinding,
    sessionsHook, setSessionRebinding, stateRef, toast,
  ])

  return {
    handleNewSessionClick,
    handleOpenSession,
    handleDeleteSession,
    handleRemoteSessionDeleted,
    handleConfirmPending,
    handleCancelPending,
    handleGoToTarget,
    handleMaterializedDraft,
    handleRebindToCurrentPage,
    executeClearSession,
  }
}
