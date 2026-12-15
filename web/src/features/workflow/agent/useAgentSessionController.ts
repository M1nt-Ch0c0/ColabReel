import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject } from 'react'
import { api, ApiError } from '../../../api/client'
import type { AgentSession, Operation } from '../../../api/types'
import { useStore } from '../../../store/store'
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
    setActiveKey(nextKey)
    const saved = drafts.current.get(nextKey)
    setInput(saved !== undefined && saved !== '' ? saved : (carryInput ? inProgressInput : (saved ?? '')))
  }, [dispatch, onDismissPopovers, requestImmediateScroll, resetOperations, resetTimelineCursor, setInput])

  // Resolve the active session whenever scopeKey changes or on initial mount.
  useEffect(() => {
    const scopeChanged = prevScopeRef.current !== scopeKey
    if (scopeChanged) {
      if (prevScopeRef.current) drafts.current.set(activeKeyRef.current, inputRef.current)
      prevScopeRef.current = scopeKey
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
      setActiveKey(scopeKey)
      setInput(drafts.current.get(scopeKey) ?? '')
    }
    if (!scopeKey) {
      setResolvedScope('')
      handledRemoteEditors.current.clear()
      return
    }
    let alive = true
    const targetOpen = openAfterScope.current
    if (targetOpen && targetOpen.scope === scopeKey) {
      openAfterScope.current = null
      void api.wf.activateSession(targetOpen.key).then(activated => {
        if (!alive) return
        if (activated.key !== activeKeyRef.current && !hasActiveTurn()) {
          switchActiveSession(activated.key, false, true)
        }
        setResolvedScope(scopeKey)
      }).catch(() => {
        if (alive) setResolvedScope(scopeKey)
      })
      return () => { alive = false }
    }
    void api.wf.sessions({ scope: scopeKey, limit: 30 }).then(res => {
      if (!alive) return
      const activeSession = res.sessions.find(s => s.scope === scopeKey && s.active && !s.background)
      const resolvedKey = activeSession?.key || scopeKey
      if (resolvedKey !== activeKeyRef.current && !hasActiveTurn()) {
        switchActiveSession(resolvedKey, false, true)
      }
      setResolvedScope(scopeKey)
    }).catch(() => {
      if (alive) setResolvedScope(scopeKey)
    })
    return () => { alive = false }
  }, [scopeKey]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (open && drawerOpen) {
      void sessionsHook.reload()
    }
  }, [open, drawerOpen, sessionsHook.reload])

  const executeNewSession = useCallback(async () => {
    try {
      const created = await sessionsHook.create({
        scope: scopeKey,
        workspace: binding.workspace ?? 'workflow',
        run_id: binding.runId ?? null,
        draft_id: binding.draftId ?? null,
        composer_scope: binding.composerScope ?? null,
      })
      const sameKey = created.key === activeKeyRef.current
      if (sameKey) {
        drafts.current.delete(created.key)
        clearImages(created.key)
      }
      switchActiveSession(created.key, !sameKey)
      setDrawerOpen(false)
      setTab('chat')
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }, [binding.composerScope, binding.draftId, binding.runId, binding.workspace, clearImages, scopeKey, sessionsHook, setTab, switchActiveSession, toast])

  const executeSwitchSession = useCallback(async (targetKey: string) => {
    try {
      await sessionsHook.activate(targetKey)
      switchActiveSession(targetKey)
      setDrawerOpen(false)
      setTab('chat')
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }, [sessionsHook, setTab, switchActiveSession, toast])

  const removeSession = useCallback(async (targetKey: string) => {
    const { next_active } = await sessionsHook.remove(targetKey)
    drafts.current.delete(targetKey)
    clearImages(targetKey)
    if (targetKey === activeKeyRef.current) {
      const nextKey = next_active?.key ?? scopeKey
      switchActiveSession(nextKey, false)
      if (nextKey === targetKey) triggerTimelineSync()
    } else if (preview?.session.key === targetKey) {
      setPreview(null)
    }
    return next_active
  }, [clearImages, preview?.session.key, scopeKey, sessionsHook, switchActiveSession, triggerTimelineSync])

  const executeClearSession = useCallback(async () => {
    try {
      if (await removeSession(activeKeyRef.current)) await executeNewSession()
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }, [executeNewSession, removeSession, toast])

  const executeDeleteSession = useCallback(async (targetKey: string) => {
    try {
      await removeSession(targetKey)
    } catch (err) {
      toast(
        err instanceof ApiError && err.code === 'session_busy'
          ? errorCopy('session_busy').text
          : C.agent.session.removeFailed,
        'err',
      )
    }
  }, [removeSession, toast])

  const handleNewSessionClick = useCallback(() => {
    if (busy) {
      setPending({ kind: 'new' })
      return
    }
    void executeNewSession()
  }, [busy, executeNewSession])

  const handleOpenSession = useCallback(async (s: AgentSession) => {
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
  }, [busy, executeSwitchSession, scopeKey, setTab, toast])

  const handleDeleteSession = useCallback(async (s: AgentSession) => {
    if (s.running) return
    if (s.key === activeKeyRef.current && busy) {
      setPending({ kind: 'delete', key: s.key })
      return
    }
    await executeDeleteSession(s.key)
  }, [busy, executeDeleteSession])

  const runPendingAction = useCallback((action: PendingAction) => {
    if (action.kind === 'new') void executeNewSession()
    else if (action.kind === 'switch' && action.key) void executeSwitchSession(action.key)
    else if (action.kind === 'clear') void executeClearSession()
    else if (action.kind === 'delete' && action.key) void executeDeleteSession(action.key)
  }, [executeClearSession, executeDeleteSession, executeNewSession, executeSwitchSession])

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
    if (!s.run_id) return
    openAfterScope.current = { scope: s.run_id, key: s.key }
    try {
      await api.wf.activateSession(s.key)
    } catch { /* 若激活受阻仍切到目标工作流 */ }
    setPreview(null)
    binding.openRun(s.run_id)
  }, [binding])

  return {
    sessionsHook,
    activeKey,
    activeKeyRef,
    resolvedScope,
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
  }
}
