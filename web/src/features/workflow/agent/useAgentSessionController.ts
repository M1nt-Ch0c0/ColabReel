import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from 'react'
import { api, ApiError } from '../../../api/client'
import type { AgentSession, Operation } from '../../../api/types'
import { assistantComposerScope, useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import { useAgentSessions } from '../useAgentSessions'
import { useComposerBridge } from '../useComposerBridge'
import { normalizeExchangeEditorOutcome } from './agentHistory'
import type { AgentAction } from './agentReducer'
import type { AgentBinding, AgentTab, PreviewState } from './agentTypes'

interface UseAgentSessionControllerArgs {
  scopeKey: string
  binding: AgentBinding
  open: boolean
  connected: boolean
  busy: boolean
  hasActiveTurn: () => boolean
  abortLocalTurn: () => void
  stop: () => Promise<void>
  dispatch: Dispatch<AgentAction>
  input: string
  setInput: (value: string) => void
  clearImages: (sessionKey: string) => void
  resetOperations: () => void
  resetTimelineCursor: () => void
  triggerTimelineSync: () => void
  requestImmediateScroll: () => void
  handledRemoteEditors: RefObject<Set<string>>
  setTab: (tab: AgentTab) => void
  onDismissPopovers: () => void
}

export function useAgentSessionController({
  scopeKey, binding, open, connected, busy, hasActiveTurn, abortLocalTurn, stop, dispatch,
  input, setInput, clearImages, resetOperations, resetTimelineCursor,
  triggerTimelineSync, requestImmediateScroll, handledRemoteEditors,
  setTab, onDismissPopovers,
}: UseAgentSessionControllerArgs) {
  const toast = useStore(s => s.toast)
  const sessionsHook = useAgentSessions(scopeKey)

  const [activeKey, setActiveKey] = useState(scopeKey)
  const [resolvedScope, setResolvedScope] = useState('')
  const [scopeResolveError, setScopeResolveError] = useState(false)
  const [scopeRetrySeq, setScopeRetrySeq] = useState(0)
  const [sessionTransitioning, setSessionTransitioning] = useState(false)
  const [preview, setPreview] = useState<PreviewState | null>(null)
  const [pending, setPending] = useState<PendingAction | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [clearConfirm, setClearConfirm] = useState(false)
  const [helpNote, setHelpNote] = useState(false)

  const drafts = useRef(new Map<string, string>())
  const pendingConfirmed = useRef(false)
  const openAfterScope = useRef<{ scope: string; key: string } | null>(null)
  const prevScopeRef = useRef(scopeKey)
  const activeKeyRef = useRef(activeKey)
  activeKeyRef.current = activeKey
  const inputRef = useRef(input)
  inputRef.current = input
  const sessionTransitioningRef = useRef(false)

  const retryResolveScope = useCallback(() => {
    setScopeResolveError(false)
    setScopeRetrySeq(v => v + 1)
  }, [])

  // Keep composer bridge mounted across active turns (removed `!sending` teardown so lease stays intact).
  useComposerBridge(connected && resolvedScope === scopeKey ? activeKey : '', binding.workspace)

  const switchActiveSession = useCallback((nextKey: string, saveDraft = true, carryInput = false) => {
    const inProgressInput = inputRef.current
    if (activeKeyRef.current && saveDraft) {
      drafts.current.set(activeKeyRef.current, inProgressInput)
    }
    dispatch({ type: 'RESET_SESSION' })
    resetOperations()
    resetTimelineCursor()
    setPreview(null)
    setClearConfirm(false)
    setHelpNote(false)
    onDismissPopovers()
    requestImmediateScroll()
    activeKeyRef.current = nextKey
    setActiveKey(nextKey)
    const saved = drafts.current.get(nextKey)
    setInput(saved !== undefined && saved !== '' ? saved : (carryInput ? inProgressInput : (saved ?? '')))
  }, [dispatch, onDismissPopovers, requestImmediateScroll, resetOperations, resetTimelineCursor, setInput])

  // Resolve the active session whenever scopeKey changes, on initial mount, or on explicit retry.
  useEffect(() => {
    const scopeChanged = prevScopeRef.current !== scopeKey
    if (scopeChanged) {
      if (prevScopeRef.current) drafts.current.set(activeKeyRef.current, inputRef.current)
      prevScopeRef.current = scopeKey
      sessionTransitioningRef.current = false
      setSessionTransitioning(false)
      abortLocalTurn()
      dispatch({ type: 'RESET_SESSION', clearDetached: true })
      resetOperations()
      resetTimelineCursor()
      handledRemoteEditors.current.clear()
      setPreview(null)
      setPending(null)
      pendingConfirmed.current = false
      setClearConfirm(false)
      setHelpNote(false)
      requestImmediateScroll()
      activeKeyRef.current = scopeKey
      setActiveKey(scopeKey)
      setInput(drafts.current.get(scopeKey) ?? '')
    }
    setScopeResolveError(false)
    if (!scopeKey) {
      setResolvedScope('')
      handledRemoteEditors.current.clear()
      return
    }
    let alive = true
    const resolveFromSessions = () => {
      void api.wf.sessions({ scope: scopeKey, limit: 30 }).then(res => {
        if (!alive) return
        const carriedKey = binding.carriedChat?.fromKey
        const carriedMatch = carriedKey ? res.sessions.find(s => s.scope === scopeKey && s.key === carriedKey && !s.background) : undefined
        const activeSession = carriedMatch ?? res.sessions.find(s => s.scope === scopeKey && s.active && !s.background)
        const resolvedKey = activeSession?.key || scopeKey
        if (resolvedKey !== activeKeyRef.current && !hasActiveTurn() && !sessionTransitioningRef.current) {
          switchActiveSession(resolvedKey, false, true)
        }
        setResolvedScope(scopeKey)
        setScopeResolveError(false)
      }).catch(() => {
        if (!alive) return
        // Preserve unresolved/error state instead of silently falling back to the default scope key.
        setResolvedScope(prev => (prev === scopeKey ? '' : prev))
        setScopeResolveError(true)
      })
    }
    const targetOpen = openAfterScope.current
    if (targetOpen && targetOpen.scope === scopeKey) {
      openAfterScope.current = null
      void api.wf.activateSession(targetOpen.key).then(activated => {
        if (!alive) return
        if (activated.key !== activeKeyRef.current && !hasActiveTurn() && !sessionTransitioningRef.current) {
          switchActiveSession(activated.key, false, true)
        }
        setResolvedScope(scopeKey)
        setScopeResolveError(false)
      }).catch(err => {
        if (!alive) return
        if (err instanceof ApiError && (err.code === 'session_busy' || err.code === 'not_found')) {
          resolveFromSessions()
          return
        }
        openAfterScope.current = targetOpen
        setResolvedScope(prev => (prev === scopeKey ? '' : prev))
        setScopeResolveError(true)
      })
      return () => { alive = false }
    }
    resolveFromSessions()
    return () => { alive = false }
  }, [scopeKey, scopeRetrySeq]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (open && drawerOpen) {
      void sessionsHook.reload()
    }
  }, [open, drawerOpen, sessionsHook.reload])

  const runSessionTransition = useCallback(async (fn: () => Promise<void>) => {
    if (sessionTransitioningRef.current || hasActiveTurn()) return
    sessionTransitioningRef.current = true
    setSessionTransitioning(true)
    try {
      await fn()
    } finally {
      sessionTransitioningRef.current = false
      setSessionTransitioning(false)
    }
  }, [hasActiveTurn])

  const createSessionUnchecked = useCallback(async () => {
    const startScope = scopeKey
    const created = await sessionsHook.create({
      scope: scopeKey,
      workspace: binding.workspace ?? 'workflow',
      run_id: binding.runId ?? null,
      draft_id: binding.draftId ?? null,
      composer_scope: binding.composerScope ?? null,
    })
    if (prevScopeRef.current !== startScope || hasActiveTurn()) return
    const sameKey = created.key === activeKeyRef.current
    if (sameKey) {
      drafts.current.delete(created.key)
      clearImages(created.key)
    }
    switchActiveSession(created.key, !sameKey)
    binding.clearCarriedChat?.()
    setDrawerOpen(false)
    setTab('chat')
  }, [binding.clearCarriedChat, binding.composerScope, binding.draftId, binding.runId, binding.workspace, clearImages, hasActiveTurn, scopeKey, sessionsHook, setTab, switchActiveSession])

  const executeNewSession = useCallback(async () => {
    await runSessionTransition(async () => {
      try {
        await createSessionUnchecked()
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [createSessionUnchecked, runSessionTransition, toast])

  const executeSwitchSession = useCallback(async (targetKey: string) => {
    await runSessionTransition(async () => {
      const startScope = scopeKey
      try {
        await sessionsHook.activate(targetKey)
        if (prevScopeRef.current !== startScope || hasActiveTurn()) return
        switchActiveSession(targetKey)
        binding.clearCarriedChat?.()
        setDrawerOpen(false)
        setTab('chat')
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [binding.clearCarriedChat, hasActiveTurn, runSessionTransition, scopeKey, sessionsHook, setTab, switchActiveSession, toast])

  const removeSessionUnchecked = useCallback(async (targetKey: string) => {
    const startScope = scopeKey
    const { next_active } = await sessionsHook.remove(targetKey)
    drafts.current.delete(targetKey)
    clearImages(targetKey)
    if (prevScopeRef.current !== startScope) return next_active
    if (targetKey === activeKeyRef.current) {
      if (hasActiveTurn()) return next_active
      const nextKey = next_active?.key ?? scopeKey
      switchActiveSession(nextKey, false)
      binding.clearCarriedChat?.()
      if (nextKey === targetKey) triggerTimelineSync()
    } else {
      if (binding.carriedChat?.fromKey === targetKey) binding.clearCarriedChat?.()
      if (preview?.session.key === targetKey) setPreview(null)
    }
    return next_active
  }, [binding.carriedChat?.fromKey, binding.clearCarriedChat, clearImages, hasActiveTurn, preview?.session.key, scopeKey, sessionsHook, switchActiveSession, triggerTimelineSync])

  const executeClearSession = useCallback(async () => {
    await runSessionTransition(async () => {
      const startScope = scopeKey
      try {
        if (await removeSessionUnchecked(activeKeyRef.current)) {
          if (prevScopeRef.current === startScope && !hasActiveTurn()) {
            await createSessionUnchecked()
          }
        }
      } catch (err) {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      }
    })
  }, [createSessionUnchecked, hasActiveTurn, removeSessionUnchecked, runSessionTransition, scopeKey, toast])

  const executeDeleteSession = useCallback(async (targetKey: string) => {
    const work = async () => {
      try {
        await removeSessionUnchecked(targetKey)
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
  }, [removeSessionUnchecked, runSessionTransition, toast])

  const handleNewSessionClick = useCallback(() => {
    if (sessionTransitioningRef.current) return
    if (busy) {
      setPending({ kind: 'new' })
      return
    }
    void executeNewSession()
  }, [busy, executeNewSession])

  const executeOpenTargetSession = useCallback(async (s: AgentSession) => {
    if (s.run_id && s.run_id !== scopeKey) {
      openAfterScope.current = { scope: s.run_id, key: s.key }
      try {
        await api.wf.activateSession(s.key)
      } catch { /* 若激活受阻仍切到目标工作流 */ }
      setPreview(null)
      setDrawerOpen(false)
      setTab('chat')
      useStore.getState().setAssistantOpen(true)
      binding.openRun(s.run_id)
      return
    }
    if ((s.workspace === 'image' || s.workspace === 'video') && s.scope === assistantComposerScope() && s.scope !== scopeKey) {
      try {
        await api.wf.activateSession(s.key)
      } catch { /* 若激活受阻仍切到目标工作区 */ }
      setPreview(null)
      setDrawerOpen(false)
      setTab('chat')
      useStore.getState().setAssistantOpen(true)
      useStore.getState().setWorkspace(s.workspace)
    }
  }, [binding, scopeKey, setTab])

  const handleOpenSession = useCallback(async (s: AgentSession) => {
    if (sessionTransitioningRef.current) return
    if (s.key === activeKeyRef.current) {
      setPreview(null)
      setDrawerOpen(false)
      setTab('chat')
      return
    }
    if (s.scope === scopeKey) {
      if (busy) {
        setPending({ kind: 'switch', key: s.key })
        return
      }
      await executeSwitchSession(s.key)
      return
    }
    const canNavigateRun = !!s.run_id && s.run_id !== scopeKey
    const canNavigateComposer = (s.workspace === 'image' || s.workspace === 'video')
      && s.scope === assistantComposerScope()
      && s.scope !== scopeKey
    if (canNavigateRun || canNavigateComposer) {
      if (busy) {
        setPending({ kind: 'switch', key: s.key, session: s })
        return
      }
      await executeOpenTargetSession(s)
      return
    }
    try {
      const [{ exchanges: saved }, opsRes] = await Promise.all([
        api.wf.conversation(s.key),
        api.wf.operations(s.key).catch(() => ({ operations: [] as Operation[] })),
      ])
      setPreview({
        session: s,
        exchanges: saved.filter(row => !row.background).map(row => normalizeExchangeEditorOutcome({
          ...row,
          tools: row.tools.filter(t => typeof t.name === 'string'),
          proposals: row.proposals,
          fresh: false,
        })),
        operations: opsRes.operations,
        hadNewReply: false,
      })
      setDrawerOpen(false)
      setTab('chat')
    } catch {
      toast(C.toast.historyFailed, 'err')
    }
  }, [busy, executeOpenTargetSession, executeSwitchSession, scopeKey, setTab, toast])

  const handleDeleteSession = useCallback(async (s: AgentSession) => {
    if (s.running || sessionTransitioningRef.current) return
    if (s.key === activeKeyRef.current && busy) {
      setPending({ kind: 'delete', key: s.key })
      return
    }
    await executeDeleteSession(s.key)
  }, [busy, executeDeleteSession])

  const runPendingAction = useCallback((action: PendingAction) => {
    if (action.kind === 'new') void executeNewSession()
    else if (action.kind === 'switch') {
      if (action.session && action.session.scope !== scopeKey) void executeOpenTargetSession(action.session)
      else if (action.key) void executeSwitchSession(action.key)
    }
    else if (action.kind === 'clear') void executeClearSession()
    else if (action.kind === 'delete' && action.key) void executeDeleteSession(action.key)
  }, [executeClearSession, executeDeleteSession, executeNewSession, executeOpenTargetSession, executeSwitchSession, scopeKey])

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
  }, [hasActiveTurn, pending, runPendingAction, stop])

  const handleCancelPending = useCallback(() => {
    pendingConfirmed.current = false
    setPending(null)
  }, [])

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
  }, [busy, pending, runPendingAction])

  const handleOpenAndContinue = useCallback(async (s: AgentSession) => {
    await executeOpenTargetSession(s)
  }, [executeOpenTargetSession])

  const notePromotedRun = useCallback((runId: string) => {
    if (runId && activeKeyRef.current) {
      openAfterScope.current = { scope: runId, key: activeKeyRef.current }
    }
  }, [])

  return {
    sessionsHook,
    activeKey,
    activeKeyRef,
    resolvedScope,
    scopeResolveError,
    retryResolveScope,
    sessionTransitioning,
    sessionTransitioningRef,
    preview,
    setPreview,
    pending,
    setPending,
    drawerOpen,
    setDrawerOpen,
    clearConfirm,
    setClearConfirm,
    helpNote,
    setHelpNote,
    handleNewSessionClick,
    handleOpenSession,
    handleDeleteSession,
    handleConfirmPending,
    handleCancelPending,
    handleOpenAndContinue,
    executeClearSession,
    notePromotedRun,
  }
}
