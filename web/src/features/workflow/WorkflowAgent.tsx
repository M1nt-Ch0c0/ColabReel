import { MessageSquare } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useId, useMemo, useReducer, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { ApiError } from '../../api/client'
import type { ChatImageRef, SavedAgentExchange } from '../../api/types'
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
  isPendingRunActionVisible, selectBusy, selectCarriedRows, selectEmptyHeading, selectOperationLayout,
  selectStopping, selectSuggestions, selectTrackingDetached, selectWritingExchange,
} from './agent/agentSelectors'
import {
  captureEditorToken, editorTokenKey, sceneCountLabel, unwrapAppliedEditor,
  type AgentBinding, type AgentTab, type Exchange,
} from './agent/agentTypes'
import { useAgentCommands } from './agent/useAgentCommands'
import { useAgentDock } from './agent/useAgentDock'
import { useAgentHost } from './agent/useAgentHost'
import { useAgentOperations } from './agent/useAgentOperations'
import { useAgentScroll } from './agent/useAgentScroll'
import { useAgentSessionActions, useAgentSessionScope } from './agent/useAgentSessionController'
import { useAgentTimeline } from './agent/useAgentTimeline'
import { useAgentTurn } from './agent/useAgentTurn'

export type { AgentBinding } from './agent/agentTypes'

export function WorkflowAgent({ binding, selected, selectedShot, clearSelection, open, setOpen }: {
  binding: AgentBinding; selected: string; selectedShot?: { id: string; n: number }
  clearSelection: () => void; open: boolean; setOpen: (open: boolean) => void
}) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const chat = C.agent
  const scopeKey = binding.runId || binding.composerScope || (binding.draftId ? 'wr_' + binding.draftId : '')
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
  const localTurnIdsRef = useRef(new Set<string>())

  const dismissPopovers = useCallback(() => { setSlashOpen(false); setModelOpen(false) }, [])
  const host = useAgentHost(open, tab)
  const busy = selectBusy(state)
  const stopping = selectStopping(state)
  const writing = selectWritingExchange(state)
  const trackingDetached = selectTrackingDetached(state)

  const scope = useAgentSessionScope(scopeKey, host.connected, binding.workspace)
  const chatImages = useChatImages(scope.activeKey)

  const shownRef = useRef({ open, tab, drawerOpen: scope.drawerOpen, preview: !!scope.preview })
  shownRef.current = { open, tab, drawerOpen: scope.drawerOpen, preview: !!scope.preview }

  const conversationReady = !!scope.preview || !scopeKey || !scope.activeKey
    || scope.scopeResolveError
    || state.conversationLoadedKey === scope.activeKey || state.exchanges.length > 0

  const carriedRows = useMemo(() => selectCarriedRows({
    preview: scope.preview, activeKey: scope.activeKey, scopeKey, resolvedScope: scope.resolvedScope,
    carriedChat: binding.carriedChat, exchanges: state.exchanges,
  }), [binding.carriedChat, scopeKey, scope.activeKey, scope.preview, scope.resolvedScope, state.exchanges])
  const baseExchanges = useMemo(
    () => (scope.preview ? scope.preview.exchanges : [...carriedRows, ...state.exchanges]),
    [carriedRows, scope.preview, state.exchanges],
  )
  const activeToken = editorTokenKey(captureEditorToken(binding))
  const activePendingAction = binding.pendingAction ?? binding.carriedChat?.pendingAction ?? null
  const pendingActionVisible = isPendingRunActionVisible({
    preview: scope.preview,
    pendingAction: activePendingAction,
    binding,
  })
  const pendingToken = pendingActionVisible ? activeToken : ''
  const displayExchanges = useMemo(() => {
    if (!pendingActionVisible || !activePendingAction) return baseExchanges
    let changed = false
    const next = baseExchanges.map(row => {
      if (row.id !== activePendingAction.exchangeId || row.action) return row
      changed = true
      return { ...row, action: activePendingAction.action, editorToken: pendingToken }
    })
    return changed ? next : baseExchanges
  }, [activePendingAction, baseExchanges, pendingActionVisible, pendingToken])
  const carriedIdSet = useMemo(() => new Set(carriedRows.map(row => row.id)), [carriedRows])

  const ops = useAgentOperations({
    activeKey: scope.activeKey, scopeKey, resolvedScope: scope.resolvedScope,
    open, preview: scope.preview, conversationReady, displayExchanges, shownRef,
  })

  const scroll = useAgentScroll({
    open, tab, drawerOpen: scope.drawerOpen, activeKey: scope.activeKey, preview: scope.preview,
    connected: host.connected, conversationReady, reduce, exchanges: state.exchanges, operations: ops.operations,
    helpNote: scope.helpNote, carriedChat: binding.carriedChat, composerRef,
    onRead: useCallback(() => setUnread(false), []),
  })

  const dock = useAgentDock({
    open, reduce, setOpen,
    onOpenCleanup: useCallback(() => { scroll.requestImmediateScroll(); setUnread(false) }, [scroll]),
    onCloseCleanup: useCallback(() => { ops.clearPinnedBottom(); dispatch({ type: 'CLEAR_FRESH' }); dismissPopovers() }, [dismissPopovers, ops]),
    onDismissPopovers: dismissPopovers,
  })

  const scopeReady = !scopeKey || scope.resolvedScope === scopeKey
  const scopeReadyRef = useRef(scopeReady)
  scopeReadyRef.current = scopeReady

  const isLocallyOwnedTurn = useCallback(
    (turnId: string) => !!turnId && localTurnIdsRef.current.has(turnId),
    [],
  )
  const hasActiveLocalTurn = useCallback(
    () => stateRef.current.turn.phase === 'preparing'
      || stateRef.current.turn.phase === 'streaming'
      || stateRef.current.turn.phase === 'stopping',
    [],
  )

  const timeline = useAgentTimeline({
    scopeKey, activeKey: scope.activeKey, activeKeyRef: scope.activeKeyRef,
    resolvedScope: scope.resolvedScope, open, trackingDetached,
    latestBinding, stateRef, dispatch, operationRef: ops.operationRef,
    isLocallyOwnedTurn, hasActiveLocalTurn, shownRef, handledRemoteEditors, setOpen, setTab,
    setPreview: scope.setPreview, setDrawerOpen: scope.setDrawerOpen, setUnread,
    triggerOpsSync: ops.triggerSync, upsertSession: scope.sessionsHook.upsertSession,
    reloadSessions: scope.sessionsHook.reload,
  })

  const turn = useAgentTurn({
    scopeKey, activeKeyRef: scope.activeKeyRef, scopeReadyRef,
    sessionTransitioningRef: scope.sessionTransitioningRef,
    latestBinding, selected, selectedShot, stateRef, dispatch, busy,
    preview: scope.preview, setPreview: scope.setPreview, setInput, setUnread, shownRef,
    chatImages, rememberOperations: ops.rememberOperations, prunePinnedBottom: ops.prunePinnedBottom,
    triggerOpsSync: ops.triggerSync, triggerTimelineSync: timeline.triggerTimelineSync,
    upsertSession: scope.sessionsHook.upsertSession, reloadSessions: scope.sessionsHook.reload,
    handledRemoteEditors, localTurnIdsRef, onHostDisconnected: host.notifyHostDisconnected, onPromotedRun: scope.notePromotedRun,
  })

  const hasActiveTurn = useCallback(
    () => turn.hasActiveLocalRequest() || !!writing,
    [turn, writing],
  )

  const sessionActions = useAgentSessionActions({
    scope, scopeKey, binding, open, busy,
    hasActiveTurn, abortLocalTurn: turn.abortLocalTurn, stop: turn.stop,
    dispatch, input, setInput, clearImages: chatImages.clear,
    resetOperations: ops.resetOperations, resetTimelineCursor: timeline.resetTimelineCursor,
    triggerTimelineSync: timeline.triggerTimelineSync, requestImmediateScroll: scroll.requestImmediateScroll,
    handledRemoteEditors, setTab, onDismissPopovers: dismissPopovers,
  })

  const session = { ...scope, ...sessionActions }

  useEffect(() => {
    stashedSlashDraftRef.current = null
  }, [scope.activeKey])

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

  const openRunWithChat = useCallback((runId: string) => {
    const cur = latestBinding.current
    if (cur.runId || cur.workspace) {
      cur.openRun(runId)
      return
    }
    const handoffRows: SavedAgentExchange[] = displayExchanges.map(row => ({
      ...row,
      state: row.state === 'stale' ? 'done' as const : row.state,
      attachments: row.attachments?.filter((img): img is ChatImageRef => 'id' in img),
    }))
    cur.openRun(runId, { fromKey: scope.activeKeyRef.current, exchanges: handoffRows })
  }, [displayExchanges, scope.activeKeyRef])

  const handleApplyRecoveredEditor = useCallback(async (item: Exchange, forceOverwrite = false) => {
    if (!item.editor) return
    const current = latestBinding.current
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
        void current.refresh?.().catch(() => {})
      }
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }, [chat.applied.workflow, toast])

  const fill = useCallback((text: string, opts?: { force?: boolean }) => {
    if (latestBinding.current.locked || (scope.preview && !opts?.force)) return
    setInput(text)
    requestAnimationFrame(() => composerRef.current?.focus({ preventScroll: true }))
  }, [scope.preview])

  const { commands, handleCommand, handleErrorAction } = useAgentCommands({
    dsh: host.dsh, busy, scopeReady: scopeReady && !scope.sessionTransitioning, setInput, fill, restoreImages: chatImages.restore, send: turn.send, stop: turn.stop,
    selectTab, setDrawerOpen: scope.setDrawerOpen, setPending: scope.setPending,
    setClearConfirm: scope.setClearConfirm, setHelpNote: scope.setHelpNote,
    setSlashOpen, setModelOpen, setModelQuery, requestImmediateScroll: scroll.requestImmediateScroll,
    onNewSession: sessionActions.handleNewSessionClick, onOpenHostSettings: host.openHostSettings, onOpenRun: binding.openRun,
  })

  const step = binding.editor.workflow.steps.find(item => item.id === selected)
  const locked = !!binding.locked
  const displayOperations = scope.preview ? scope.preview.operations : ops.operations
  const opLayout = useMemo(() => selectOperationLayout({
    preview: scope.preview, conversationReady, displayExchanges, displayOperations,
    pinnedBottomIds: ops.pinnedBottomIds,
  }), [conversationReady, displayExchanges, displayOperations, ops.pinnedBottomIds, scope.preview])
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
        session.setDrawerOpen(false)
        requestAnimationFrame(() => historyBtnRef.current?.focus({ preventScroll: true }))
        return
      }
      if (session.preview) { session.setPreview(null); return }
      dock.closePanel()
      return
    }
    if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      const target = event.target as Element | null
      if (target?.matches('input, textarea, select')) return
      if (locked || session.preview || !host.connected || tab !== 'chat' || session.drawerOpen) return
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
            drawerOpen={session.drawerOpen} sessionBusy={session.sessionTransitioning || !scopeReady}
            historyBtnRef={historyBtnRef} onSelectTab={selectTab}
            onToggleDrawer={() => { dismissPopovers(); session.setDrawerOpen(v => !v) }}
            onNewSession={session.handleNewSessionClick} onMoveAside={dock.moveAside}
            onResetDock={dock.resetDock} onClose={dock.closePanel}
            onDragStart={dock.dragStart} onDragMove={dock.dragMove} onDragEnd={dock.dragEnd}
          />

          <SessionHistoryDrawer
            id={drawerId} open={session.drawerOpen}
            backLabel={tab === 'settings' ? chat.session.backToSettings : chat.session.back}
            scopeKey={scopeKey} activeKey={session.activeKey}
            sessions={session.sessionsHook.sessions} failed={session.sessionsHook.failed} pending={session.pending}
            onRetry={() => { if (session.scopeResolveError) session.retryResolveScope(); void session.sessionsHook.reload() }}
            onClose={() => { session.setDrawerOpen(false); requestAnimationFrame(() => historyBtnRef.current?.focus({ preventScroll: true })) }}
            onNew={session.handleNewSessionClick} onOpen={s => void session.handleOpenSession(s)}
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
                onPickCommand={cmd => { selectTab('chat'); session.setPreview(null); fill(`/${cmd.name} `, { force: true }) }}
              />
            ) : (
              <AgentConversation
                binding={binding} step={step} selectedShot={selectedShot} preview={session.preview}
                activeKey={session.activeKey} activeToken={activeToken}
                dsh={host.dsh} connected={host.connected}
                hostHealthySeq={host.hostHealthySeq} hostDisconnectWatermark={host.hostDisconnectWatermark}
                retryingConnect={host.retryingConnect}
                autoConfirmEnabled={!!host.agentSettings?.auto_confirm} conversationReady={conversationReady}
                displayExchanges={displayExchanges} displayOperations={displayOperations} opLayout={opLayout}
                carriedIdSet={carriedIdSet} emptyHeading={selectEmptyHeading(binding.workspace, step)}
                choices={selectSuggestions(binding.workspace, step)} helpNote={session.helpNote} commands={commands}
                commandState={{ busy, locked, connected: host.connected, previewing: !!session.preview, empty: !state.exchanges.length && !ops.operations.length, resolving: !scopeReady || session.sessionTransitioning }}
                locked={locked} busy={busy} stopping={stopping} syncStalled={ops.syncStalled}
                pending={session.pending} drawerOpen={session.drawerOpen} clearConfirm={session.clearConfirm}
                scopeResolveError={session.scopeResolveError}
                composer={{
                  ref: composerRef, value: input, images: chatImages, slashOpen, modelOpen, modelQuery,
                  disabled: locked || !!session.preview || !host.connected,
                  submitDisabled: !scopeReady || session.sessionTransitioning,
                  placeholder: session.preview ? chat.composer.placeholderPreview : !host.connected ? chat.composer.placeholderOffline : step ? chat.composer.placeholderStep : chat.composer.placeholder,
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
                  onRetryConnect: () => { if (session.scopeResolveError) session.retryResolveScope(); void host.retryConnect() },
                  onRetryResolveScope: session.retryResolveScope,
                  onExitPreview: () => session.setPreview(null), onOpenAndContinue: s => void session.handleOpenAndContinue(s),
                  onFillSuggestion: fill, onCloseHelpNote: () => session.setHelpNote(false),
                  onBeforeWrite: () => latestBinding.current.beforeSend?.() ?? Promise.resolve(true),
                  onShotUpdate: (u, out) => latestBinding.current.onShotUpdate?.(u, out),
                  onUpdateProposal: proposal => dispatch({ type: 'UPDATE_PROPOSAL', proposal }),
                  onDismissProposal: (exchangeId, proposalId) => dispatch({ type: 'DISMISS_PROPOSAL', exchangeId, proposalId }),
                  onUpdateOperation: next => ops.rememberOperations([next]), onRefreshOperations: ops.triggerSync,
                  onAmend: (id, patch) => dispatch({ type: 'AMEND_EXCHANGE', id, patch }),
                  onResend: (text, imgs, cmd) => void turn.send(text, false, cmd, imgs),
                  onErrorAction: handleErrorAction,
                  onApplyRecoveredEditor: handleApplyRecoveredEditor,
                  onRunAction: req => { binding.consumePendingAction?.(); binding.run(req) },
                  onOpenRun: openRunWithChat,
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
