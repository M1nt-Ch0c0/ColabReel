import { useCallback, useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { api, ApiError, TransportError } from '../../../api/client'
import type { AgentCommandCall, ChatImage, ErrorCode } from '../../../api/types'
import { requestId } from '../../../lib/util'
import { assistantComposerContext, useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C } from '../agentCopy'
import { composerClient } from '../useComposerBridge'
import type { useChatImages } from '../useChatImages'
import { turnHistory } from './agentHistory'
import { reconcileTerminalExchange } from './agentReconcile'
import type { AgentAction, AgentConversationState } from './agentReducer'
import { selectBusy, selectCarriedRows } from './agentSelectors'
import {
  captureEditorToken,
  isEditorUnchanged,
  type AgentBinding,
  type DetachedTurn,
  type PreviewState,
} from './agentTypes'

const STOP_HTTP_TIMEOUT_MS = 5000
const STOP_STREAM_GRACE_MS = 1000
const STOP_RETRY_DELAYS_MS = [300, 900, 2000] as const

interface ActiveCommandState {
  controller: AbortController
  id: string
  dispatched: boolean
  preDispatchAborted: boolean
  stopAccepted: boolean
  key: string
}

interface UseAgentTurnArgs {
  scopeKey: string
  activeKeyRef: RefObject<string>
  scopeReadyRef: RefObject<boolean>
  sessionTransitioningRef: RefObject<boolean>
  latestBinding: RefObject<AgentBinding>
  selected: string
  selectedShot?: { id: string; n: number }
  stateRef: RefObject<AgentConversationState>
  dispatch: Dispatch<AgentAction>
  busy: boolean
  preview: PreviewState | null
  setInput: Dispatch<SetStateAction<string>>
  chatImages: ReturnType<typeof useChatImages>
  prunePinnedBottom: () => void
  triggerOpsSync: () => void
  triggerTimelineSync: () => void
  handledRemoteEditors: RefObject<Set<string>>
  turnHandoffsRef: RefObject<Map<string, DetachedTurn>>
  onHostDisconnected?: () => number
}

function waitCancellable(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false)
  return new Promise(resolve => {
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve(true)
    }, ms)
    function onAbort() {
      window.clearTimeout(timer)
      resolve(false)
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export function useAgentTurn({
  scopeKey,
  activeKeyRef,
  scopeReadyRef,
  sessionTransitioningRef,
  latestBinding,
  selected,
  selectedShot,
  stateRef,
  dispatch,
  busy,
  preview,
  setInput,
  chatImages,
  prunePinnedBottom,
  triggerOpsSync,
  triggerTimelineSync,
  handledRemoteEditors,
  turnHandoffsRef,
  onHostDisconnected,
}: UseAgentTurnArgs) {
  const toast = useStore(s => s.toast)
  const requestRef = useRef<ActiveCommandState | null>(null)
  const stopAbortRef = useRef<AbortController | null>(null)
  const graceTimerRef = useRef<number>(0)
  const graceTurnIdRef = useRef<string>('')
  const mountedRef = useRef(true)

  const clearStopResources = useCallback(() => {
    window.clearTimeout(graceTimerRef.current)
    graceTimerRef.current = 0
    graceTurnIdRef.current = ''
    stopAbortRef.current?.abort()
    stopAbortRef.current = null
  }, [])

  const clearStopForTurn = useCallback((turnId: string) => {
    if (!turnId) return
    if (graceTurnIdRef.current === turnId) {
      window.clearTimeout(graceTimerRef.current)
      graceTimerRef.current = 0
      graceTurnIdRef.current = ''
    }
    if (stateRef.current.turn.phase === 'stopping' && stateRef.current.turn.turnId === turnId) {
      stopAbortRef.current?.abort()
      stopAbortRef.current = null
    }
  }, [stateRef])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      clearStopResources()
      requestRef.current?.controller.abort()
    }
  }, [clearStopResources])

  const send = useCallback(async (
    text: string,
    consumeDraft: boolean | 'slash' = false,
    command?: AgentCommandCall,
    images: ChatImage[] = [],
  ) => {
    const chat = C.agent
    const message = text.trim() || (images.length ? chat.composer.imagePrompt : '')
    if (
      !message
      || busy
      || selectBusy(stateRef.current)
      || requestRef.current
      || latestBinding.current.locked
      || preview
      || !scopeReadyRef.current
      || sessionTransitioningRef.current
    ) {
      return
    }

    flushActiveNumericInput()

    const targetKey = activeKeyRef.current
    const isCurrentSession = () => mountedRef.current && activeKeyRef.current === targetKey
    const id = requestId()
    const active: ActiveCommandState = {
      controller: new AbortController(),
      id,
      dispatched: false,
      preDispatchAborted: false,
      stopAccepted: false,
      key: targetKey,
    }
    requestRef.current = active
    dispatch({ type: 'TURN_START_PREPARING', scopeKey, conversationKey: targetKey, turnId: id })

    if (consumeDraft === 'slash' || (consumeDraft && command)) {
      setInput(prev => (prev.trimStart().startsWith('/') ? '' : prev))
    } else if (consumeDraft) {
      setInput('')
      chatImages.clear(targetKey)
    }
    prunePinnedBottom()

    const currentExchanges = stateRef.current.exchanges
    const historyRows = [
      ...selectCarriedRows({
        preview: null,
        activeKey: targetKey,
        scopeKey,
        carriedChat: latestBinding.current.carriedChat,
        exchanges: currentExchanges,
      }),
      ...currentExchanges,
    ]

    dispatch({
      type: 'APPEND_EXCHANGE',
      exchange: {
        id,
        user: message,
        answer: '',
        state: 'working',
        origin: 'studio',
        attachments: images,
        ...(command ? { command } : {}),
        tools: [],
        blocks: [],
        fresh: true,
      },
    })

    let baseToken: ReturnType<typeof captureEditorToken> | undefined

    try {
      if (latestBinding.current.beforeSend && !(await latestBinding.current.beforeSend())) {
        if (isCurrentSession()) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id,
            patch: { state: 'error', fresh: false, error: { code: 'busy', unsaved: true } },
          })
          dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'failed' })
        }
        return
      }
      if (!isCurrentSession()) return
      if (active.preDispatchAborted || active.controller.signal.aborted) {
        dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
        dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'stopped' })
        return
      }

      const base = latestBinding.current
      if (base.locked) throw new ApiError(409, '', 'busy')
      baseToken = base.getEditorToken?.() ?? captureEditorToken(base)
      const startNavSeq = base.getNavIntentSeq?.()
      const handoff: DetachedTurn = {
        id,
        key: targetKey,
        baseToken,
        baseEditor: base.editor,
        status: base.status,
        runId: base.runId,
        workspace: base.workspace,
        navIntentSeq: startNavSeq,
      }
      turnHandoffsRef.current.set(id, handoff)
      active.dispatched = true

      await api.wf.agentTurn({
        ...base.editor,
        selected_step: selected,
        selected_shot: selectedShot?.id,
        run_id: base.runId,
        draft_id: base.draftId,
        turn_id: id,
        message,
        conversation_key: targetKey || undefined,
        command: command ?? undefined,
        images: images.length
          ? images.map(image => ('id' in image ? image : { name: image.name, data_url: image.data_url }))
          : undefined,
        history: turnHistory(historyRows),
        workspace: base.workspace,
        composer_scope: base.composerScope,
        composer: base.workspace ? assistantComposerContext() : undefined,
        composer_client: base.workspace ? composerClient : undefined,
      }, active.controller.signal)

      if (requestRef.current === active) requestRef.current = null
      if (!isCurrentSession()) return

      // Fast-turn microtask guard: SSE `started` or even terminal `done`/`error` may have arrived
      // on EventSource before the 202 JSON response microtask resolved.
      const liveRow = stateRef.current.exchanges.find(row => row.id === id)
      if (!liveRow || liveRow.state === 'working') {
        dispatch({ type: 'TURN_STREAMING', turnId: id })
      }
    } catch (failure) {
      if (requestRef.current === active) requestRef.current = null
      const error = failure instanceof ApiError ? failure : undefined
      const isAbort = active.controller.signal.aborted
        || (failure instanceof DOMException && failure.name === 'AbortError')

      const liveRow = stateRef.current.exchanges.find(row => row.id === id)
      const liveHandoff = turnHandoffsRef.current.get(id)
      if (liveRow && liveRow.state !== 'working') return
      if (liveHandoff?.serverStarted) {
        if (isCurrentSession()) dispatch({ type: 'TURN_STREAMING', turnId: id })
        return
      }

      if (active.preDispatchAborted) {
        turnHandoffsRef.current.delete(id)
        clearStopForTurn(id)
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
          dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'stopped' })
        }
        return
      }

      const transportDropped = active.dispatched && (
        (failure instanceof TransportError && failure.status === 0)
        || (isAbort && !active.stopAccepted)
      )
      if (transportDropped && targetKey) {
        try {
          const timeline = await api.wf.conversation(targetKey)
          if (!isCurrentSession()) return
          const afterRow = stateRef.current.exchanges.find(row => row.id === id)
          const afterHandoff = turnHandoffsRef.current.get(id)
          if ((afterRow && afterRow.state !== 'working') || !afterHandoff) {
            return
          }
          if (afterHandoff.serverStarted) {
            dispatch({ type: 'TURN_STREAMING', turnId: id })
            return
          }
          const visibleSaved = timeline.exchanges.filter(row => !row.background)
          const serverRow = visibleSaved.find(row => row.id === id)
          if (serverRow && serverRow.state !== 'working') {
            turnHandoffsRef.current.delete(id)
            clearStopForTurn(id)
            await reconcileTerminalExchange({
              key: targetKey,
              turnId: id,
              serverRow,
              visibleSaved,
              writing: !!timeline.writing,
              revision: timeline.revision,
              handoff: afterHandoff,
              activeKeyRef,
              latestBinding,
              dispatch,
              handledRemoteEditors,
              triggerOpsSync,
            })
            return
          }
          if (timeline.writing || serverRow) {
            dispatch({ type: 'TURN_STREAMING', turnId: id })
            dispatch({
              type: 'MERGE_TIMELINE',
              key: targetKey,
              saved: visibleSaved,
              writing: !!timeline.writing,
              revision: timeline.revision,
            })
            return
          }
        } catch {
          const afterRow = stateRef.current.exchanges.find(row => row.id === id)
          const afterHandoff = turnHandoffsRef.current.get(id)
          if ((afterRow && afterRow.state !== 'working') || !afterHandoff) return
          if (afterHandoff.serverStarted || document.visibilityState === 'hidden') {
            if (isCurrentSession()) {
              dispatch({ type: 'TURN_STREAMING', turnId: id })
              if (!afterHandoff.serverStarted) triggerTimelineSync()
            }
            return
          }
        }
      }

      turnHandoffsRef.current.delete(id)
      clearStopForTurn(id)
      if (!isCurrentSession()) return

      if (error?.code === 'revision_conflict') {
        const current = latestBinding.current
        const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
        if (baseToken && isEditorUnchanged(baseToken, currentToken)) {
          await current.refresh?.().catch(() => {})
        }
        if (isCurrentSession()) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id,
            patch: { state: 'stale', fresh: false, editor_conflict: true },
          })
          dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'stale' })
        }
      } else if ((isAbort && active.stopAccepted) || error?.code === 'turn_stopped') {
        dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
        dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'stopped' })
      } else {
        const rawReason = typeof error?.details?.reason === 'string' ? error.details.reason : undefined
        const effectiveReason = rawReason
          ?? (error?.code === 'plugin_unavailable' && images.length ? 'chat_images_unsupported' : undefined)
        const effectiveCode: ErrorCode | undefined = error?.code
        const runId = typeof error?.details?.run_id === 'string' ? error.details.run_id : undefined
        const disconnectedAtSeq = effectiveCode === 'host_disconnected' ? onHostDisconnected?.() : undefined
        dispatch({
          type: 'AMEND_EXCHANGE',
          id,
          patch: {
            state: 'error',
            fresh: false,
            error_reason: effectiveReason ?? null,
            error: { code: effectiveCode, reason: effectiveReason, runId, disconnectedAtSeq },
          },
        })
        dispatch({ type: 'TURN_SETTLED', turnId: id, phase: 'failed' })
      }
    } finally {
      if (requestRef.current === active) requestRef.current = null
    }
  }, [
    activeKeyRef, busy, chatImages, clearStopForTurn, dispatch, handledRemoteEditors,
    latestBinding, onHostDisconnected, preview, prunePinnedBottom, scopeKey,
    scopeReadyRef, selected, selectedShot, sessionTransitioningRef, setInput,
    stateRef, triggerOpsSync, triggerTimelineSync, turnHandoffsRef,
  ])

  const reconcileStoppedFallback = useCallback(async (targetKey: string, targetId: string) => {
    if (!mountedRef.current || activeKeyRef.current !== targetKey) return
    const currentRow = stateRef.current.exchanges.find(row => row.id === targetId)
    if (currentRow && currentRow.state !== 'working') {
      dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
      return
    }
    try {
      const timeline = await api.wf.conversation(targetKey)
      if (!mountedRef.current || activeKeyRef.current !== targetKey) return
      const afterRow = stateRef.current.exchanges.find(row => row.id === targetId)
      if ((afterRow && afterRow.state !== 'working') || (!turnHandoffsRef.current.has(targetId) && handledRemoteEditors.current.has(targetId))) {
        dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
        return
      }
      const visibleSaved = timeline.exchanges.filter(row => !row.background)
      const serverRow = visibleSaved.find(item => item.id === targetId)
      if (serverRow && serverRow.state !== 'working') {
        const handoff = turnHandoffsRef.current.get(targetId) ?? stateRef.current.detachedTurns[targetId]
        turnHandoffsRef.current.delete(targetId)
        await reconcileTerminalExchange({
          key: targetKey,
          turnId: targetId,
          serverRow,
          visibleSaved,
          writing: !!timeline.writing,
          revision: timeline.revision,
          handoff,
          activeKeyRef,
          latestBinding,
          dispatch,
          handledRemoteEditors,
          triggerOpsSync,
        })
        return
      }
      if (!timeline.writing && !serverRow) {
        turnHandoffsRef.current.delete(targetId)
        dispatch({
          type: 'RECONCILE_TURN_TERMINAL',
          key: targetKey,
          turnId: targetId,
          saved: visibleSaved,
          writing: false,
          revision: timeline.revision,
          fallbackState: 'stopped',
        })
        return
      }
    } catch {
      /* Fall back to timeline sync trigger below. */
    }
    const latestRow = stateRef.current.exchanges.find(row => row.id === targetId)
    if (latestRow && latestRow.state !== 'working') {
      dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
      return
    }
    dispatch({ type: 'TURN_RECONCILING', turnId: targetId })
    triggerTimelineSync()
  }, [activeKeyRef, dispatch, handledRemoteEditors, latestBinding, stateRef, triggerOpsSync, triggerTimelineSync, turnHandoffsRef])

  const stop = useCallback(async () => {
    if (stateRef.current.turn.phase === 'stopping' || stopAbortRef.current) return

    const active = requestRef.current
    const writing = stateRef.current.exchanges.find(row => row.state === 'working')
    const targetKey = active?.key || activeKeyRef.current
    const targetId = writing?.id ?? (stateRef.current.turn.turnId || active?.id)
    if (!targetId) return

    dispatch({ type: 'TURN_STOP_REQUESTED', turnId: targetId, conversationKey: targetKey, scopeKey })

    // 1. Pre-dispatch cancellation: abort before HTTP turn command ever starts.
    if (active && active.id === targetId && !active.dispatched) {
      active.preDispatchAborted = true
      active.controller.abort()
      return
    }

    // 2. No server conversation key (purely local fallback): abort locally.
    if (!targetKey) {
      if (active && active.id === targetId) {
        active.stopAccepted = true
        active.controller.abort()
      }
      return
    }

    const runController = new AbortController()
    stopAbortRef.current = runController

    try {
      for (let attempt = 0; attempt <= STOP_RETRY_DELAYS_MS.length; attempt++) {
        if (attempt > 0) {
          dispatch({ type: 'TURN_STOP_RETRY', turnId: targetId })
          const waited = await waitCancellable(STOP_RETRY_DELAYS_MS[attempt - 1], runController.signal)
          if (!waited || !mountedRef.current || activeKeyRef.current !== targetKey) return
        }

        // Check if turn already settled via SSE while waiting.
        const currentRow = stateRef.current.exchanges.find(row => row.id === targetId)
        if (currentRow && currentRow.state !== 'working' && (!active || requestRef.current !== active)) {
          dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
          return
        }

        const reqController = new AbortController()
        const onRunAbort = () => reqController.abort()
        runController.signal.addEventListener('abort', onRunAbort, { once: true })
        const timeoutId = window.setTimeout(() => reqController.abort(), STOP_HTTP_TIMEOUT_MS)

        let stopped = false
        try {
          const res = await api.wf.stopTurn(targetKey, targetId, reqController.signal)
          stopped = !!res.stopped
        } catch {
          stopped = false
        } finally {
          window.clearTimeout(timeoutId)
          runController.signal.removeEventListener('abort', onRunAbort)
        }

        if (!mountedRef.current || runController.signal.aborted || activeKeyRef.current !== targetKey) return

        if (stopped) {
          if (active && requestRef.current === active && active.id === targetId) {
            active.stopAccepted = true
          }
          const latestRow = stateRef.current.exchanges.find(row => row.id === targetId)
          if (latestRow && latestRow.state !== 'working') {
            dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
            return
          }
          window.clearTimeout(graceTimerRef.current)
          graceTurnIdRef.current = targetId
          graceTimerRef.current = window.setTimeout(() => {
            graceTimerRef.current = 0
            graceTurnIdRef.current = ''
            void reconcileStoppedFallback(targetKey, targetId)
          }, STOP_STREAM_GRACE_MS)
          return
        }

        // Stop returned false or failed transiently: inspect authoritative server timeline before retrying.
        let timelineSettled = false
        try {
          const timeline = await api.wf.conversation(targetKey)
          if (!mountedRef.current || runController.signal.aborted || activeKeyRef.current !== targetKey) return
          const afterRow = stateRef.current.exchanges.find(row => row.id === targetId)
          if ((afterRow && afterRow.state !== 'working') || (!turnHandoffsRef.current.has(targetId) && handledRemoteEditors.current.has(targetId))) {
            dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
            return
          }
          const visibleSaved = timeline.exchanges.filter(row => !row.background)
          const serverRow = visibleSaved.find(item => item.id === targetId)
          if (serverRow && serverRow.state !== 'working') {
            const handoff = turnHandoffsRef.current.get(targetId) ?? stateRef.current.detachedTurns[targetId]
            turnHandoffsRef.current.delete(targetId)
            await reconcileTerminalExchange({
              key: targetKey,
              turnId: targetId,
              serverRow,
              visibleSaved,
              writing: !!timeline.writing,
              revision: timeline.revision,
              handoff,
              activeKeyRef,
              latestBinding,
              dispatch,
              handledRemoteEditors,
              triggerOpsSync,
            })
            timelineSettled = true
          } else if (!timeline.writing && !serverRow && (!active || requestRef.current !== active)) {
            turnHandoffsRef.current.delete(targetId)
            dispatch({
              type: 'RECONCILE_TURN_TERMINAL',
              key: targetKey,
              turnId: targetId,
              saved: visibleSaved,
              writing: false,
              revision: timeline.revision,
              fallbackState: 'stopped',
            })
            timelineSettled = true
          }
        } catch {
          /* Transient timeline read error; proceed to bounded retry. */
        }

        if (timelineSettled) return
        if (attempt === STOP_RETRY_DELAYS_MS.length) {
          dispatch({
            type: 'TURN_STOP_FAILED',
            turnId: targetId,
            hasLocalStream: stateRef.current.exchanges.some(r => r.id === targetId && r.state === 'working'),
          })
          toast(C.toast.stopFailed, 'err')
          triggerTimelineSync()
          return
        }
      }
    } finally {
      if (stopAbortRef.current === runController) stopAbortRef.current = null
    }
  }, [
    activeKeyRef, dispatch, handledRemoteEditors, latestBinding, reconcileStoppedFallback,
    scopeKey, stateRef, toast, triggerOpsSync, triggerTimelineSync, turnHandoffsRef,
  ])

  const hasActiveLocalRequest = useCallback(() => !!requestRef.current, [])
  const getActiveLocalTurnId = useCallback(() => requestRef.current?.id ?? null, [])
  const abortLocalTurn = useCallback(() => {
    clearStopResources()
    requestRef.current?.controller.abort()
  }, [clearStopResources])

  return {
    send,
    stop,
    abortLocalTurn,
    clearStopForTurn,
    requestRef,
    hasActiveLocalRequest,
    getActiveLocalTurnId,
  }
}
