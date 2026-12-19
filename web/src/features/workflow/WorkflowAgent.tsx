import { MessageSquare } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useReducer, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { ApiError } from '../../api/client'
import type { AgentRunRequest } from '../../api/types'
import { clamp } from '../../lib/util'
import { useStore } from '../../store/store'
import { fade, instant, quick, spring, springSmall } from '../../ui/motion'
import { ResizeHandle, syncSavedPanelWidths } from '../../ui/ResizeHandle'
import type { StashedSlashDraft } from './AgentComposer'
import { AGENT_COPY as C, errorCopy } from './agentCopy'
import { AgentSettingsPanel } from './AgentSettingsPanel'
import { SessionHistoryDrawer } from './SessionHistoryDrawer'
import { useChatImages } from './useChatImages'
import { AgentConversation } from './agent/AgentConversation'
import { AgentHeader } from './agent/AgentHeader'
import { agentReducer, INITIAL_AGENT_STATE } from './agent/agentReducer'
import {
  isPendingRunActionVisible, selectBusy, selectEmptyHeading, selectOperationLayout,
  selectStopping, selectSuggestions,
} from './agent/agentSelectors'
import {
  captureEditorToken, editorTokenKey, sceneCountLabel, unwrapAppliedEditor,
  type AgentBinding, type AgentTab, type DetachedTurn, type Exchange,
} from './agent/agentTypes'
import {
  deriveStageTarget, doesExchangeTargetMatchStage, normalizeSessionTarget, resolveEffectiveTurnTarget,
} from './agent/sessionTarget'
import { useAgentCommands } from './agent/useAgentCommands'
import { useAgentDock } from './agent/useAgentDock'
import { useAgentHost } from './agent/useAgentHost'
import { useAgentOperations } from './agent/useAgentOperations'
import { useAgentScroll } from './agent/useAgentScroll'
import { useAgentSessionActions, useAgentSessionScope } from './agent/useAgentSessionController'
import { useAgentTimeline } from './agent/useAgentTimeline'
import { useAgentTurn } from './agent/useAgentTurn'
import './workbench.css'

export type { AgentBinding } from './agent/agentTypes'

export function WorkflowAgent({ binding, selected, selectedShot, clearSelection, open, setOpen }: {
  binding: AgentBinding; selected: string; selectedShot?: { id: string; n: number }
  clearSelection: () => void; open: boolean; setOpen: (open: boolean) => void
}) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const chat = C.agent
  const titleId = useId(), drawerId = useId()

  const [state, dispatch] = useReducer(agentReducer, INITIAL_AGENT_STATE)
  const stateRef = useRef(state)
  stateRef.current = state

  const [input, setInput] = useState('')
  const [unread, setUnread] = useState(false)
  const [tab, setTab] = useState<AgentTab>('chat')
  const [slashOpen, setSlashOpen] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [modelQuery, setModelQuery] = useState('')

  const composerRef = useRef<HTMLTextAreaElement>(null)
  const stashedSlashDraftRef = useRef<StashedSlashDraft | null>(null)
  const historyBtnRef = useRef<HTMLButtonElement>(null)
  const latestBinding = useRef(binding)
  latestBinding.current = binding
  const handledRemoteEditors = useRef(new Set<string>())
  const turnHandoffsRef = useRef(new Map<string, DetachedTurn>())
  const onTurnSettledRef = useRef<((turnId: string) => void) | null>(null)
  const onSessionDeletedRef = useRef<((key: string, nextActive: import('../../api/types').AgentSession | null) => void) | null>(null)
  const onMaterializedDraftRef = useRef<((sessionKey: string, draftId: string) => void) | null>(null)

  const dismissPopovers = useCallback(() => { setSlashOpen(false); setModelOpen(false) }, [])
  const host = useAgentHost(open, tab)
  const busy = selectBusy(state)
  const stopping = selectStopping(state)

  const scope = useAgentSessionScope()
  const chatImages = useChatImages(scope.activeKey)

  const stageTarget = useMemo(
    () => deriveStageTarget(binding),
    [binding.draftId, binding.runId, binding.workspace],
  )
  const { target: effectiveTarget, stageMatches } = useMemo(
    () => resolveEffectiveTurnTarget({ sessionTarget: scope.activeSessionTarget, stageTarget }),
    [scope.activeSessionTarget, stageTarget],
  )

  const shownRef = useRef({ open, tab, drawerOpen: scope.drawerOpen })
  shownRef.current = { open, tab, drawerOpen: scope.drawerOpen }

  const conversationReady = !scope.activeKey
    || scope.sessionLoadError
    || state.conversationLoadedKey === scope.activeKey
    || state.exchanges.length > 0

  const activeToken = editorTokenKey(captureEditorToken(binding))
  const activePendingAction = stageMatches ? (binding.pendingAction ?? null) : null
  const pendingActionVisible = isPendingRunActionVisible({
    pendingAction: activePendingAction,
    binding,
  })
  const pendingToken = pendingActionVisible ? activeToken : ''
  const displayExchanges = useMemo(() => {
    if (!pendingActionVisible || !activePendingAction) return state.exchanges
    let changed = false
    const next = state.exchanges.map(row => {
      if (row.id !== activePendingAction.exchangeId || row.action) return row
      changed = true
      return { ...row, action: activePendingAction.action, editorToken: pendingToken }
    })
    return changed ? next : state.exchanges
  }, [activePendingAction, pendingActionVisible, pendingToken, state.exchanges])

  const ops = useAgentOperations({
    activeKey: scope.activeKey,
    sessionReady: scope.sessionReady,
    open,
    conversationReady,
    displayExchanges,
    shownRef,
  })

  // Decide focus once in the commit that exposes the conversation. A later
  // frame must never redirect keystrokes to a toolbar button.
  const historyExit = useRef<'back' | 'escape' | null>(null)
  function closeHistory(reason: 'back' | 'escape') {
    historyExit.current = reason
    scope.setDrawerOpen(false)
  }
  useLayoutEffect(() => {
    if (!open || scope.drawerOpen) return
    const exit = historyExit.current
    historyExit.current = null
    const composer = composerRef.current
    if (exit !== 'escape' && tab === 'chat' && host.connected && composer && !composer.disabled
      && matchMedia('(pointer: fine)').matches) {
      composer.focus({ preventScroll: true })
    } else if (exit) {
      historyBtnRef.current?.focus({ preventScroll: true })
    }
  }, [open, tab, scope.drawerOpen, host.connected])

  const scroll = useAgentScroll({
    open, tab, drawerOpen: scope.drawerOpen, activeKey: scope.activeKey,
    connected: host.connected, conversationReady, reduce, exchanges: state.exchanges, operations: ops.operations,
    helpNote: scope.helpNote,
    onRead: useCallback(() => setUnread(false), []),
  })

  const dock = useAgentDock({
    open, reduce, setOpen,
    onOpenCleanup: useCallback(() => { scroll.requestImmediateScroll(); setUnread(false) }, [scroll]),
    onCloseCleanup: useCallback(() => { ops.clearPinnedBottom(); dispatch({ type: 'CLEAR_FRESH' }); dismissPopovers() }, [dismissPopovers, ops]),
    onDismissPopovers: dismissPopovers,
  })

  const handleTurnSettled = useCallback((turnId: string) => {
    onTurnSettledRef.current?.(turnId)
  }, [])

  const handleSessionDeleted = useCallback((key: string, nextActive: import('../../api/types').AgentSession | null) => {
    onSessionDeletedRef.current?.(key, nextActive)
  }, [])

  const timeline = useAgentTimeline({
    activeKey: scope.activeKey,
    activeKeyRef: scope.activeKeyRef,
    sessionReady: scope.sessionReady,
    sessionReadyRef: scope.sessionReadyRef,
    activeSessionTargetRef: scope.activeSessionTargetRef,
    activeSessionMessageCountRef: scope.activeSessionMessageCountRef,
    open,
    tab,
    latestBinding,
    stateRef,
    dispatch,
    operationRef: ops.operationRef,
    turnHandoffsRef,
    rememberOperations: ops.rememberOperations,
    shownRef,
    handledRemoteEditors,
    setOpen,
    setTab,
    setDrawerOpen: scope.setDrawerOpen,
    setUnread,
    triggerOpsSync: ops.triggerSync,
    onSessionUpdated: scope.applySessionPatch,
    onSessionDeleted: handleSessionDeleted,
    onMaterializedDraft: (k, did) => onMaterializedDraftRef.current?.(k, did),
    reloadSessions: scope.sessionsHook.reload,
    onHostDisconnected: host.notifyHostDisconnected,
    onTurnSettled: handleTurnSettled,
  })

  const turn = useAgentTurn({
    activeKeyRef: scope.activeKeyRef,
    sessionReadyRef: scope.sessionReadyRef,
    sessionTransitioningRef: scope.sessionTransitioningRef,
    isSessionRebinding: scope.isSessionRebinding,
    activeSessionTargetRef: scope.activeSessionTargetRef,
    ensureSessionKey: scope.ensureSessionKey,
    latestBinding,
    selected,
    selectedShot,
    stateRef,
    dispatch,
    busy,
    setInput,
    chatImages,
    prunePinnedBottom: ops.prunePinnedBottom,
    triggerOpsSync: ops.triggerSync,
    triggerTimelineSync: timeline.triggerTimelineSync,
    handledRemoteEditors,
    turnHandoffsRef,
    onHostDisconnected: host.notifyHostDisconnected,
  })
  onTurnSettledRef.current = turn.clearStopForTurn

  const hasActiveTurn = useCallback(
    () => turn.hasActiveLocalRequest() || selectBusy(stateRef.current),
    [turn],
  )

  const sessionActions = useAgentSessionActions({
    scope,
    latestBinding,
    stateRef,
    open,
    busy,
    hasActiveTurn,
    detachLocalTurn: turn.detachLocalTurn,
    stop: turn.stop,
    dispatch,
    input,
    setInput,
    clearImages: chatImages.clear,
    resetOperations: ops.resetOperations,
    resetTimelineCursor: timeline.resetTimelineCursor,
    requestImmediateScroll: scroll.requestImmediateScroll,
    handledRemoteEditors,
    turnHandoffsRef,
    setTab,
    onDismissPopovers: dismissPopovers,
  })
  onSessionDeletedRef.current = sessionActions.handleRemoteSessionDeleted
  onMaterializedDraftRef.current = sessionActions.handleMaterializedDraft

  const session = { ...scope, ...sessionActions }
  const isRebindingActive = scope.rebindingKeys.has(scope.activeKey)

  useEffect(() => {
    stashedSlashDraftRef.current = null
    setUnread(false)
    dismissPopovers()
  }, [dismissPopovers, scope.activeKey])

  const selectTab = useCallback((next: AgentTab) => {
    scope.setDrawerOpen(false)
    if (tab === next) {
      if (next === 'chat') setUnread(false)
      dismissPopovers()
      return
    }
    if (next !== 'chat' && stashedSlashDraftRef.current?.restoreOnClear) {
      const stashed = stashedSlashDraftRef.current
      stashedSlashDraftRef.current = null
      setInput(stashed.text)
    }
    dispatch({ type: 'CLEAR_FRESH' })
    if (next === 'chat') setUnread(false)
    dismissPopovers()
    setTab(next)
  }, [dismissPopovers, scope.setDrawerOpen, tab])

  const handleApplyRecoveredEditor = useCallback(async (item: Exchange, forceOverwrite = false) => {
    if (!item.editor) return
    const current = latestBinding.current
    const liveStage = deriveStageTarget(current)
    const itemTarget = normalizeSessionTarget(item.target ?? scope.activeSessionTargetRef.current)
    if (!doesExchangeTargetMatchStage({ exchangeTarget: item.target, sessionTarget: scope.activeSessionTargetRef.current, stageTarget: liveStage })) {
      toast(chat.context.mismatchAction, 'err')
      if (itemTarget.kind !== 'none') sessionActions.handleGoToTarget(itemTarget)
      return
    }
    const before = current.editor
    try {
      const { editor } = unwrapAppliedEditor(
        await current.apply(item.editor, forceOverwrite ? null : (item.base_revision ?? null), { forceOverwrite }),
      )
      dispatch({
        type: 'AMEND_EXCHANGE',
        id: item.id,
        patch: { applied: sceneCountLabel(before, editor) ?? chat.applied.workflow, editor_saved: true, editor_conflict: false, editor_error_code: null, editor: null },
      })
    } catch (err) {
      if (err instanceof ApiError && err.code === 'revision_conflict') {
        dispatch({ type: 'AMEND_EXCHANGE', id: item.id, patch: { editor_conflict: true, staleDismissed: false } })
        if (current.runId && itemTarget.kind === 'workflow_run' && current.runId === itemTarget.run_id) {
          void current.refresh?.().catch(() => {})
        }
      }
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }, [chat.applied.workflow, chat.context.mismatchAction, scope.activeSessionTargetRef, sessionActions, toast])

  const handleRunAction = useCallback(async (action: AgentRunRequest, item: Exchange) => {
    const current = latestBinding.current
    const liveStage = deriveStageTarget(current)
    const itemTarget = normalizeSessionTarget(item.target ?? scope.activeSessionTargetRef.current)
    if (!doesExchangeTargetMatchStage({ exchangeTarget: item.target, sessionTarget: scope.activeSessionTargetRef.current, stageTarget: liveStage })) {
      if (itemTarget.kind !== 'none') sessionActions.handleGoToTarget(itemTarget)
      return
    }
    if (await current.run(action)) current.consumePendingAction?.()
  }, [scope.activeSessionTargetRef, sessionActions])

  const handleBeforeWrite = useCallback((runId?: string) => {
    const current = latestBinding.current
    if (runId && current.runId !== runId) return Promise.resolve(true)
    return current.beforeSend?.() ?? Promise.resolve(true)
  }, [])

  const handleShotUpdate = useCallback((update: import('../../api/types').RunShotUpdate, output?: Record<string, unknown>) => {
    const current = latestBinding.current
    if (current.runId !== update.run_id) return
    current.onShotUpdate?.(update, output)
  }, [])

  const fill = useCallback((text: string) => {
    const stageLocked = stageMatches && !!latestBinding.current.locked
    if (stageLocked) return
    setInput(text)
    requestAnimationFrame(() => composerRef.current?.focus({ preventScroll: true }))
  }, [stageMatches])

  const { commands, handleCommand, handleErrorAction } = useAgentCommands({
    dsh: host.dsh, busy, sessionReady: scope.sessionReady && !scope.sessionTransitioning && !isRebindingActive,
    setInput, fill, restoreImages: chatImages.restore, send: turn.send, stop: turn.stop,
    selectTab, setDrawerOpen: scope.setDrawerOpen, setPending: scope.setPending,
    setClearConfirm: scope.setClearConfirm, setHelpNote: scope.setHelpNote,
    setSlashOpen, setModelOpen, setModelQuery, requestImmediateScroll: scroll.requestImmediateScroll,
    onNewSession: sessionActions.handleNewSessionClick, onOpenHostSettings: host.openHostSettings,
    onOpenRun: binding.openRun,
  })

  const step = stageMatches ? binding.editor.workflow.steps.find(item => item.id === selected) : undefined
  const locked = stageMatches && !!binding.locked
  const effectiveWorkspace = effectiveTarget.kind === 'image' || effectiveTarget.kind === 'video'
    ? effectiveTarget.kind
    : undefined
  const opLayout = useMemo(() => selectOperationLayout({
    conversationReady, displayExchanges, displayOperations: ops.operations,
    pinnedBottomIds: ops.pinnedBottomIds,
  }), [conversationReady, displayExchanges, ops.operations, ops.pinnedBottomIds])
  const panelTransition = reduce ? instant : { ...spring, opacity: fade, scale: springSmall }

  function handlePanelKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return
    if (event.key === 'Escape') {
      event.stopPropagation()
      if (slashOpen) { setSlashOpen(false); return }
      if (modelOpen) { setModelOpen(false); return }
      if (session.pending) { session.handleCancelPending(); return }
      if (session.clearConfirm) { session.setClearConfirm(false); return }
      if (session.drawerOpen) {
        closeHistory('escape')
        return
      }
      dock.closePanel()
      return
    }
    if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      const target = event.target as Element | null
      if (target?.matches('input, textarea, select')) return
      if (locked || !host.connected || tab !== 'chat' || session.drawerOpen) return
      event.preventDefault()
      if (!input) setInput('/')
      setModelOpen(false)
      setSlashOpen(true)
      requestAnimationFrame(() => composerRef.current?.focus({ preventScroll: true }))
    }
  }

  return createPortal(
    <AnimatePresence initial={false} onExitComplete={syncSavedPanelWidths}>
      {!open ? (
        <motion.button
          key="launch" ref={dock.launcher} className="agent-launch glass"
          aria-haspopup="dialog" aria-expanded={false} data-composer={binding.workspace}
          aria-label={busy ? chat.launcherBusy : unread ? chat.launcherUnread : undefined}
          initial={reduce ? false : { opacity: 0, scale: .9 }} animate={{ opacity: 1, scale: 1 }}
          exit={reduce ? { opacity: 0 } : { opacity: 0, scale: .9, transition: quick }}
          transition={reduce ? instant : { ...springSmall, delay: .06 }} onClick={dock.openPanel}
        >
          <MessageSquare size={17} /><span>{chat.launcher}</span>
          {busy ? <span className="dot busy" /> : unread && <span className="badge-dot" />}
        </motion.button>
      ) : (
        <motion.section
          key="panel" ref={dock.panel} className="workflow-agent" role="dialog" aria-modal={false}
          aria-labelledby={titleId} data-dock={dock.dock}
          data-sheet-top={dock.dock === 'sheet' && dock.sheetTop ? '' : undefined}
          style={dock.dock === 'sheet' ? undefined : { x: dock.x, y: dock.y, originX: dock.originX, originY: dock.originY }}
          initial={reduce ? false : dock.dock === 'sheet' ? { opacity: 0, y: 24 } : { opacity: 0, scale: .94 }}
          animate={dock.dock === 'sheet' ? { opacity: 1, y: 0 } : { opacity: 1, scale: 1 }}
          exit={reduce ? { opacity: 0 } : dock.dock === 'sheet' ? { opacity: 0, y: 16 } : { opacity: 0, scale: .96 }}
          transition={panelTransition}
          onAnimationStart={dock.onPanelAnimationStart} onAnimationComplete={dock.onPanelAnimationComplete}
          onKeyDown={handlePanelKeyDown}
        >
          {dock.dock !== 'sheet' && (
            <ResizeHandle
              panel="agent" edge="left" label={chat.resizeWidth} targetRef={dock.panel}
              getMaxWidth={dock.dock === 'free'
                ? () => Math.floor((dock.resizeStart.current?.right ?? (dock.x.get() + (dock.panel.current?.offsetWidth ?? 370))) - 8)
                : undefined}
              onResizeStart={w => { const cx = dock.x.get(); dock.resizeStart.current = { x: cx, right: cx + w } }}
              onResize={w => { if (dock.dock === 'free') dock.x.set(clamp((dock.resizeStart.current?.right ?? (dock.x.get() + w)) - w, 8, Math.max(8, innerWidth - w - 8))) }}
              onResizeEnd={() => { dock.resizeStart.current = null }}
            />
          )}
          {dock.dock === 'free' && (
            <ResizeHandle
              panel="agent" edge="right" label={chat.resizeWidth} targetRef={dock.panel}
              getMaxWidth={() => Math.floor(innerWidth - 8 - dock.x.get())}
              onResizeStart={w => { const cx = dock.x.get(); dock.resizeStart.current = { x: cx, right: cx + w } }}
              onResize={w => { dock.x.set(clamp(dock.x.get(), 0, Math.max(0, innerWidth - w - 8))) }}
              onResizeEnd={() => { dock.resizeStart.current = null }}
            />
          )}

          <AgentHeader
            titleId={titleId} drawerId={drawerId} tab={tab} dock={dock.dock} sheetTop={dock.sheetTop}
            drawerOpen={session.drawerOpen} sessionBusy={session.sessionTransitioning || !session.sessionReady}
            historyBtnRef={historyBtnRef} onSelectTab={selectTab}
            onToggleDrawer={() => { dismissPopovers(); session.setDrawerOpen(v => !v) }}
            onNewSession={session.handleNewSessionClick} onMoveAside={dock.moveAside}
            onResetDock={dock.resetDock} onClose={dock.closePanel}
            onDragStart={dock.dragStart} onDragMove={dock.dragMove} onDragEnd={dock.dragEnd}
          />

          <SessionHistoryDrawer
            id={drawerId} open={session.drawerOpen}
            backLabel={tab === 'settings' ? chat.session.backToSettings : chat.session.back}
            stageTarget={stageTarget} activeKey={session.activeKey}
            sessions={session.sessionsHook.sessions} failed={session.sessionsHook.failed} pending={session.pending}
            onRetry={() => { if (session.sessionLoadError) session.retryLoadSessions(); void session.sessionsHook.reload() }}
            onClose={closeHistory}
            onNew={session.handleNewSessionClick} onOpen={s => session.handleOpenSession(s)}
            onDelete={session.handleDeleteSession} onConfirmPending={session.handleConfirmPending}
            onCancelPending={session.handleCancelPending}
          />

          <motion.div key={tab} className="agent-tab" initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }} transition={reduce ? instant : quick}>
            {tab === 'settings' ? (
              <AgentSettingsPanel
                host={host.dsh} hostError={host.hostError} settings={host.agentSettings} settingsError={host.settingsError}
                commands={commands}
                loading={host.loadingSettings || host.dsh === null} saving={host.savingSettings} locked={locked}
                onPatch={host.updateAgentSettings} onRetry={() => void host.retryConnect()}
                onRetrySettings={() => void host.retrySettings()}
                onOpenHostSettings={host.openHostSettings}
                onPickCommand={cmd => { selectTab('chat'); fill(`/${cmd.name} `) }}
              />
            ) : (
              <AgentConversation
                binding={binding} stageTarget={stageTarget} activeSession={session.activeSession}
                sessionTarget={session.activeSessionTarget} step={step} selectedShot={stageMatches ? selectedShot : undefined}
                activeKey={session.activeKey} activeToken={activeToken}
                dsh={host.dsh} connected={host.connected}
                hostHealthySeq={host.hostHealthySeq} hostDisconnectWatermark={host.hostDisconnectWatermark}
                retryingConnect={host.retryingConnect}
                autoConfirmEnabled={!!host.agentSettings?.auto_confirm}
                rebindingTarget={isRebindingActive}
                detachedFromRun={scope.detachedKeys.has(scope.activeKey)}
                conversationReady={conversationReady}
                displayExchanges={displayExchanges} displayOperations={ops.operations} opLayout={opLayout}
                emptyHeading={selectEmptyHeading(effectiveWorkspace, step)}
                choices={selectSuggestions(effectiveWorkspace, step)} helpNote={session.helpNote} commands={commands}
                commandState={{ busy, locked, connected: host.connected, empty: !state.exchanges.length && !ops.operations.length, resolving: !session.sessionReady || session.sessionTransitioning || isRebindingActive }}
                locked={locked} busy={busy} stopping={stopping} syncStalled={ops.syncStalled}
                pending={session.pending} drawerOpen={session.drawerOpen} clearConfirm={session.clearConfirm}
                sessionLoadError={session.sessionLoadError}
                composer={{
                  ref: composerRef, value: input, images: chatImages, slashOpen, modelOpen, modelQuery,
                  disabled: locked || !host.connected,
                  submitDisabled: !session.sessionReady || session.sessionTransitioning || isRebindingActive,
                  placeholder: !host.connected ? chat.composer.placeholderOffline : step ? chat.composer.placeholderStep : chat.composer.placeholder,
                  onChange: setInput, onSubmit: text => void turn.send(text, true, undefined, chatImages.entries.flatMap(e => (e.image ? [e.image] : []))),
                  onCommand: (cmd, args) => void handleCommand(cmd, args), onStop: () => void turn.stop(),
                  onSlashOpenChange: setSlashOpen, onModelOpenChange: setModelOpen,
                  onOpenModelPicker: () => { setSlashOpen(false); setModelQuery(''); setModelOpen(true) },
                  stashedDraftRef: stashedSlashDraftRef,
                }}
                scroll={{
                  logRef: scroll.logRef, logContentRef: scroll.logContentRef, jump: scroll.jump,
                  onScroll: scroll.handleScroll, onScrollToLatest: scroll.scrollToLatest,
                }}
                actions={{
                  onClearSelection: clearSelection, onOpenSettingsTab: () => selectTab('settings'),
                  onOpenHostSettings: host.openHostSettings,
                  onRetryConnect: () => { if (session.sessionLoadError) session.retryLoadSessions(); void host.retryConnect() },
                  onRetryLoadSessions: session.retryLoadSessions,
                  onGoToTarget: session.handleGoToTarget,
                  onRebindToCurrentPage: () => void session.handleRebindToCurrentPage(),
                  onFillSuggestion: fill, onCloseHelpNote: () => session.setHelpNote(false),
                  onBeforeWrite: handleBeforeWrite,
                  onShotUpdate: handleShotUpdate,
                  onUpdateProposal: proposal => dispatch({ type: 'UPDATE_PROPOSAL', proposal }),
                  onDismissProposal: (exchangeId, proposalId) => dispatch({ type: 'DISMISS_PROPOSAL', exchangeId, proposalId }),
                  onUpdateOperation: next => ops.rememberOperations([next]), onRefreshOperations: ops.triggerSync,
                  onAmend: (id, patch) => dispatch({ type: 'AMEND_EXCHANGE', id, patch }),
                  onResend: (text, imgs, cmd) => void turn.send(text, false, cmd, imgs),
                  onErrorAction: handleErrorAction,
                  onApplyRecoveredEditor: handleApplyRecoveredEditor,
                  onRunAction: handleRunAction,
                  onOpenRun: binding.openRun,
                  onCancelPending: session.handleCancelPending, onConfirmPending: session.handleConfirmPending,
                  onCancelClear: () => session.setClearConfirm(false), onConfirmClear: () => void session.executeClearSession(),
                }}
              />
            )}
          </motion.div>
        </motion.section>
      )}
    </AnimatePresence>,
    document.body,
  )
}
