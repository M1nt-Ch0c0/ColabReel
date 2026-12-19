import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type MutableRefObject, type RefObject } from 'react'
import { ApiError } from '../../../api/client'
import { normalizeWorkflowDef, type AgentSession, type SessionTarget } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import { useAgentSessions } from '../useAgentSessions'
import { blankWorkflow } from '../workspace/workflowTypes'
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

export interface AgentSessionScopeState {
  sessionsHook: ReturnType<typeof useAgentSessions>
  activeKey: string
  setActiveKey: (key: string) => void
  activeKeyRef: MutableRefObject<string>
  activeSession: AgentSession | null
  activeSessionTarget: SessionTarget
  activeSessionTargetRef: MutableRefObject<SessionTarget>
  sessionReady: boolean
  sessionReadyRef: MutableRefObject<boolean>
  sessionLoadError: boolean
  retryLoadSessions: () => void
  bootRetrySeq: number
  sessionTransitioning: boolean
  setSessionTransitioning: Dispatch<React.SetStateAction<boolean>>
  sessionTransitioningRef: MutableRefObject<boolean>
  rebindingTarget: boolean
  setRebindingTarget: Dispatch<React.SetStateAction<boolean>>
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
  const [activeSessionOverride, setActiveSessionOverride] = useState<AgentSession | null>(null)
  const [sessionReady, setSessionReady] = useState<boolean>(() => isValidSessionKey(readStoredActiveSessionKey()))
  const [sessionLoadError, setSessionLoadError] = useState(false)
  const [bootRetrySeq, setBootRetrySeq] = useState(0)
  const [sessionTransitioning, setSessionTransitioning] = useState(false)
  const [rebindingTarget, setRebindingTarget] = useState(false)
  const [pending, setPending] = useState<PendingAction | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [clearConfirm, setClearConfirm] = useState(false)
  const [helpNote, setHelpNote] = useState(false)

  const drafts = useRef(new Map<string, string>())
  const pendingConfirmed = useRef(false)
  const activeKeyRef = useRef(activeKey)
  activeKeyRef.current = activeKey
  const sessionReadyRef = useRef(sessionReady)
  sessionReadyRef.current = sessionReady
  const sessionTransitioningRef = useRef(false)

  const setActiveKey = useCallback((nextKey: string) => {
    activeKeyRef.current = nextKey
    writeStoredActiveSessionKey(nextKey)
    setActiveKeyRaw(nextKey)
    setActiveSessionOverride(prev => (prev && prev.key === nextKey ? prev : null))
  }, [])

  const ensureSessionKey = useCallback(() => {
    if (isValidSessionKey(activeKeyRef.current)) return activeKeyRef.current
    const fresh = mintAgentSessionKey()
    setActiveKey(fresh)
    return fresh
  }, [setActiveKey])

  const retryLoadSessions = useCallback(() => {
    setSessionLoadError(false)
    setBootRetrySeq(v => v + 1)
  }, [])

  const applySessionPatch = useCallback((patch: Partial<AgentSession> & { key: string }) => {
    sessionsHook.upsertSession(patch)
    if (patch.key === activeKeyRef.current) {
      setActiveSessionOverride(prev => {
        if (patch.target && typeof patch.updated_at === 'string') {
          return patch as AgentSession
        }
        return prev && prev.key === patch.key ? { ...prev, ...patch } : prev
      })
    }
  }, [sessionsHook.upsertSession])

  const activeSession = useMemo(() => {
    if (!activeKey) return null
    const fromList = sessionsHook.sessions?.find(s => s.key === activeKey) ?? null
    if (activeSessionOverride && activeSessionOverride.key === activeKey) {
      if (!fromList) return activeSessionOverride
      const ovTs = Date.parse(activeSessionOverride.updated_at) || 0
      const listTs = Date.parse(fromList.updated_at) || 0
      return ovTs >= listTs ? activeSessionOverride : fromList
    }
    return fromList
  }, [activeKey, activeSessionOverride, sessionsHook.sessions])

  const activeSessionTarget = useMemo(
    () => normalizeSessionTarget(activeSession?.target),
    [activeSession?.target],
  )
  const activeSessionTargetRef = useRef<SessionTarget>(activeSessionTarget)
  activeSessionTargetRef.current = activeSessionTarget

  return {
    sessionsHook,
    activeKey,
    setActiveKey,
    activeKeyRef,
    activeSession,
    activeSessionTarget,
    activeSessionTargetRef,
    sessionReady,
    sessionReadyRef,
    sessionLoadError,
    retryLoadSessions,
    bootRetrySeq,
    sessionTransitioning,
    setSessionTransitioning,
    sessionTransitioningRef,
    rebindingTarget,
    setRebindingTarget,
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
    setSessionTransitioning, sessionTransitioningRef, setRebindingTarget, pending, setPending,
    drawerOpen, setDrawerOpen, setClearConfirm, setHelpNote, drafts, pendingConfirmed,
    applySessionPatch,
  } = scope

  const inputRef = useRef(input)
  inputRef.current = input
  const rebindingRef = useRef(false)

  const switchActiveSession = useCallback((nextKey: string, saveDraft = true, carryInput = false) => {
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
    setActiveKey(nextKey)
    const saved = drafts.current.get(nextKey)
    setInput(saved !== undefined && saved !== '' ? saved : (carryInput ? inProgressInput : (saved ?? '')))
  }, [
    activeKeyRef, detachLocalTurn, dispatch, drafts, handledRemoteEditors, onDismissPopovers,
    pendingConfirmed, requestImmediateScroll, resetOperations, resetTimelineCursor, setActiveKey,
    setClearConfirm, setHelpNote, setInput, setPending, turnHandoffsRef,
  ])

  // Initial global session bootstrap: loads the global interactive session list once on mount
  // (or on explicit retry) and falls back cleanly to sessionStorage -> most recent -> fresh `as_*`.
  // Never re-runs on workspace or workflow run navigation!
  useEffect(() => {
    let alive = true
    setSessionLoadError(false)
    void sessionsHook.reload().then(list => {
      if (!alive) return
      if (list === null) {
        if (!isValidSessionKey(activeKeyRef.current)) {
          setSessionLoadError(true)
        } else {
          setSessionReady(true)
        }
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
          switchActiveSession(newestKey, false, true)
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
        applySessionPatch(created)
        switchActiveSession(created.key, true)
        setDrawerOpen(false)
        setTab('chat')
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [
    applySessionPatch, runSessionTransition, sessionTransitioningRef, sessionsHook,
    setDrawerOpen, setTab, switchActiveSession, toast,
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
    applySessionPatch(s)
    switchActiveSession(s.key, true)
    setDrawerOpen(false)
    setTab('chat')
  }, [activeKeyRef, applySessionPatch, sessionTransitioningRef, setDrawerOpen, setTab, switchActiveSession])

  const handleRemoteSessionDeleted = useCallback((deletedKey: string, nextActive: AgentSession | null) => {
    sessionsHook.removeLocal(deletedKey)
    drafts.current.delete(deletedKey)
    clearImages(deletedKey)
    if (deletedKey === activeKeyRef.current) {
      const nextKey = nextActive?.key || mintAgentSessionKey()
      if (nextActive) applySessionPatch(nextActive)
      switchActiveSession(nextKey, false)
    }
  }, [activeKeyRef, applySessionPatch, clearImages, drafts, sessionsHook, switchActiveSession])

  const removeSessionUnchecked = useCallback(async (targetKey: string, forceFreshEmpty = false) => {
    const { next_active } = await sessionsHook.remove(targetKey)
    drafts.current.delete(targetKey)
    clearImages(targetKey)
    if (targetKey === activeKeyRef.current) {
      const nextKey = forceFreshEmpty
        ? mintAgentSessionKey()
        : (next_active?.key || mintAgentSessionKey())
      if (!forceFreshEmpty && next_active) applySessionPatch(next_active)
      switchActiveSession(nextKey, false)
    }
    return next_active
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
      if (store.wfDraft && canonicalDraftId(store.wfDraft.draftId) === canon) {
        store.setWfRun(null)
        store.setWorkspace('workflow')
        return
      }
      const snap = findLatestDraftSnapshot(stateRef.current.exchanges, canon)
      const workflow = snap ? normalizeWorkflowDef(snap.workflow) : blankWorkflow()
      const topic = snap ? snap.topic : ''
      store.setWfRun(null)
      store.setWfDraft({
        draftId: stripDraftPrefix(canon),
        workflow,
        topic,
        pendingAction: null,
      })
      store.setWorkspace('workflow')
    }
  }, [latestBinding, stateRef])

  const handleRebindToCurrentPage = useCallback(async () => {
    const key = activeKeyRef.current
    if (!key || rebindingRef.current) return
    const nextTarget = deriveStageTarget(latestBinding.current)
    rebindingRef.current = true
    setRebindingTarget(true)
    try {
      const updated = await sessionsHook.updateTarget(key, nextTarget)
      applySessionPatch(updated)
      const store = useStore.getState()
      const label = resolveTargetLabel(updated.target, {
        session: updated,
        wfRuns: store.wfData?.runs,
        wfDraft: store.wfDraft,
        binding: latestBinding.current,
        exchanges: stateRef.current.exchanges,
      })
      toast(C.agent.context.rebound(label), 'ok')
    } catch (err) {
      if (err instanceof ApiError && err.code === 'session_busy') {
        toast(C.agent.context.rebindBusy, 'err')
      } else if (err instanceof ApiError && err.code === 'host_disconnected') {
        toast(C.agent.context.rebindOffline, 'err')
      } else {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    } finally {
      rebindingRef.current = false
      setRebindingTarget(false)
    }
  }, [activeKeyRef, applySessionPatch, latestBinding, sessionsHook, setRebindingTarget, stateRef, toast])

  return {
    handleNewSessionClick,
    handleOpenSession,
    handleDeleteSession,
    handleRemoteSessionDeleted,
    handleConfirmPending,
    handleCancelPending,
    handleGoToTarget,
    handleRebindToCurrentPage,
    executeClearSession,
  }
}
