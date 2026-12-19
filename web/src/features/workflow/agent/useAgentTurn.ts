import { useCallback, useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { api, ApiError, TransportError } from '../../../api/client'
import type { AgentCommandCall, AgentTurnBody, ChatImage, ErrorCode, SessionTarget } from '../../../api/types'
import { requestId } from '../../../lib/util'
import { assistantComposerContext, useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C } from '../agentCopy'
import { composerClient } from '../useComposerBridge'
import type { useChatImages } from '../useChatImages'
import { draftToken } from '../workspace/draftCommands'
import { turnHistory } from './agentHistory'
import { reconcileTerminalExchange } from './agentReconcile'
import type { AgentAction, AgentConversationState } from './agentReducer'
import { selectBusy } from './agentSelectors'
import {
  captureEditorToken,
  isEditorUnchanged,
  type AgentBinding,
  type DetachedTurn,
} from './agentTypes'
import {
  canonicalDraftId,
  deriveStageTarget,
  resolveEffectiveTurnTarget,
  targetWorkspace,
} from './sessionTarget'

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
  activeKeyRef: RefObject<string>
  sessionReadyRef: RefObject<boolean>
  sessionTransitioningRef: RefObject<boolean>
  isSessionRebinding: (key: string) => boolean
  activeSessionTargetRef: RefObject<SessionTarget>
  ensureSessionKey: () => string
  latestBinding: RefObject<AgentBinding>
  selected: string
  selectedShot?: { id: string; n: number }
  stateRef: RefObject<AgentConversationState>
  dispatch: Dispatch<AgentAction>
  busy: boolean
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
  activeKeyRef,
  sessionReadyRef,
  sessionTransitioningRef,
  isSessionRebinding,
  activeSessionTargetRef,
  ensureSessionKey,
  latestBinding,
  selected,
  selectedShot,
  stateRef,
  dispatch,
  busy,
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
    const stageTarget = deriveStageTarget(latestBinding.current)
    const { target: effectiveTarget, stageMatches } = resolveEffectiveTurnTarget({
      sessionTarget: activeSessionTargetRef.current,
      stageTarget,
    })
    const stageLocked = stageMatches && !!latestBinding.current.locked
    if (
      !message
      || busy
      || selectBusy(stateRef.current)
      || requestRef.current
      || stageLocked
      || !sessionReadyRef.current
      || sessionTransitioningRef.current
      || isSessionRebinding(activeKeyRef.current)
    ) {
      return
    }

    flushActiveNumericInput()

    const targetKey = activeKeyRef.current || ensureSessionKey()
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
    dispatch({ type: 'TURN_START_PREPARING', conversationKey: targetKey, turnId: id })

    if (consumeDraft === 'slash' || (consumeDraft && command)) {
      setInput(prev => (prev.trimStart().startsWith('/') ? '' : prev))
    } else if (consumeDraft) {
      setInput('')
      chatImages.clear(targetKey)
    }
    prunePinnedBottom()

    const historyRows = stateRef.current.exchanges

    dispatch({
      type: 'APPEND_EXCHANGE',
      exchange: {
        id,
        user: message,
        answer: '',
        state: 'working',
        origin: 'studio',
        target: effectiveTarget,
        attachments: images,
        ...(command ? { command } : {}),
        tools: [],
        blocks: [],
        fresh: true,
      },
    })

    let baseToken: ReturnType<typeof captureEditorToken> | undefined

    try {
      if (stageMatches && latestBinding.current.beforeSend && !(await latestBinding.current.beforeSend())) {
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
      const liveStageTarget = deriveStageTarget(base)
      const resolved = resolveEffectiveTurnTarget({
        sessionTarget: activeSessionTargetRef.current,
        stageTarget: liveStageTarget,
      })
      const sendTarget = resolved.target
      const sendMatchesStage = resolved.stageMatches
      if (sendMatchesStage && base.locked) throw new ApiError(409, '', 'busy')

      baseToken = base.getEditorToken?.() ?? captureEditorToken(base)
      const startNavSeq = sendMatchesStage ? base.getNavIntentSeq?.() : undefined
      const handoff: DetachedTurn = {
        id,
        key: targetKey,
        baseToken,
        baseEditor: base.editor,
        target: sendTarget,
        matchedStageAtStart: sendMatchesStage,
        status: sendMatchesStage ? base.status : undefined,
        runId: sendTarget.kind === 'workflow_run' ? (sendTarget.run_id ?? undefined) : undefined,
        workspace: sendTarget.kind === 'image' || sendTarget.kind === 'video' ? sendTarget.kind : undefined,
        navIntentSeq: startNavSeq,
      }
      turnHandoffsRef.current.set(id, handoff)
      active.dispatched = true

      const turnBody: AgentTurnBody = {
        turn_id: id,
        message,
        conversation_key: targetKey,
        target: sendTarget,
        workspace: targetWorkspace(sendTarget),
        command: command ?? undefined,
        images: images.length
          ? images.map(image => ('id' in image ? image : { name: image.name, data_url: image.data_url }))
          : undefined,
        history: turnHistory(historyRows),
      }

      if (sendMatchesStage) {
        if (sendTarget.kind === 'workflow_run') {
          turnBody.run_id = base.runId
          turnBody.workflow = base.editor.workflow
          turnBody.topic = base.editor.topic
          turnBody.selected_step = selected
          turnBody.selected_shot = selectedShot?.id
        } else if (sendTarget.kind === 'workflow_draft') {
          turnBody.draft_id = base.draftId
          turnBody.workflow = base.editor.workflow
          turnBody.topic = base.editor.topic
          turnBody.selected_step = selected
          turnBody.selected_shot = selectedShot?.id
        } else if (sendTarget.kind === 'none') {
          turnBody.workflow = base.editor.workflow
          turnBody.topic = base.editor.topic
        } else if (sendTarget.kind === 'image' || sendTarget.kind === 'video') {
          turnBody.composer = assistantComposerContext()
          turnBody.composer_client = composerClient
        }
      } else if (sendTarget.kind === 'workflow_draft' && sendTarget.draft_id) {
        // If user edited this draft before switching tabs, keep sending the in-memory draft snapshot.
        const storeDraft = useStore.getState().wfDraft
        if (storeDraft && canonicalDraftId(storeDraft.draftId) === canonicalDraftId(sendTarget.draft_id)) {
          handoff.baseToken = draftToken(storeDraft)
          handoff.baseEditor = { workflow: storeDraft.workflow, topic: storeDraft.topic }
          turnBody.workflow = storeDraft.workflow
          turnBody.topic = storeDraft.topic
        }
      }

      await api.wf.agentTurn(turnBody, active.controller.signal)

      if (requestRef.current === active) requestRef.current = null
      if (!isCurrentSession()) return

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
              activeSessionTargetRef,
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
        if (
          stageMatches
          && effectiveTarget.kind === 'workflow_run'
          && current.runId === effectiveTarget.run_id
          && baseToken
          && isEditorUnchanged(baseToken, currentToken)
        ) {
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
    activeKeyRef, activeSessionTargetRef, busy, chatImages, clearStopForTurn, dispatch, ensureSessionKey,
    handledRemoteEditors, isSessionRebinding, latestBinding, onHostDisconnected, prunePinnedBottom, selected, selectedShot,
    sessionReadyRef, sessionTransitioningRef, setInput, stateRef, triggerOpsSync, triggerTimelineSync,
    turnHandoffsRef,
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
          activeSessionTargetRef,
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
  }, [activeKeyRef, activeSessionTargetRef, dispatch, handledRemoteEditors, latestBinding, stateRef, triggerOpsSync, triggerTimelineSync, turnHandoffsRef])

  const stop = useCallback(async () => {
    if (stateRef.current.turn.phase === 'stopping' || stopAbortRef.current) return

    const active = requestRef.current
    const writing = stateRef.current.exchanges.find(row => row.state === 'working')
    const targetKey = active?.key || activeKeyRef.current
    const targetId = writing?.id ?? (stateRef.current.turn.turnId || active?.id)
    if (!targetId) return

    dispatch({ type: 'TURN_STOP_REQUESTED', turnId: targetId, conversationKey: targetKey })

    if (active && active.id === targetId && !active.dispatched) {
      active.preDispatchAborted = true
      active.controller.abort()
      return
    }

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
          const curRow = stateRef.current.exchanges.find(row => row.id === targetId)
          if (curRow && curRow.state !== 'working') return
        }

        const attemptController = new AbortController()
        const onParentAbort = () => attemptController.abort()
        runController.signal.addEventListener('abort', onParentAbort, { once: true })
        const httpTimer = window.setTimeout(() => attemptController.abort(), STOP_HTTP_TIMEOUT_MS)

        try {
          const result = await api.wf.stopTurn(targetKey, targetId, attemptController.signal)
          window.clearTimeout(httpTimer)
          runController.signal.removeEventListener('abort', onParentAbort)
          if (!mountedRef.current || activeKeyRef.current !== targetKey) return

          if (result.stopped) {
            if (active && active.id === targetId) {
              active.stopAccepted = true
            }
            const alreadySettled = stateRef.current.exchanges.find(row => row.id === targetId)
            if (alreadySettled && alreadySettled.state !== 'working') {
              dispatch({ type: 'TURN_SETTLED', turnId: targetId, phase: 'idle' })
              return
            }
            graceTurnIdRef.current = targetId
            window.clearTimeout(graceTimerRef.current)
            graceTimerRef.current = window.setTimeout(() => {
              graceTimerRef.current = 0
              graceTurnIdRef.current = ''
              void reconcileStoppedFallback(targetKey, targetId)
            }, STOP_STREAM_GRACE_MS)
            return
          }

          await reconcileStoppedFallback(targetKey, targetId)
          return
        } catch (err) {
          window.clearTimeout(httpTimer)
          runController.signal.removeEventListener('abort', onParentAbort)
          if (runController.signal.aborted || !mountedRef.current || activeKeyRef.current !== targetKey) return
          const settledRow = stateRef.current.exchanges.find(row => row.id === targetId)
          if (settledRow && settledRow.state !== 'working') return

          const retryable = err instanceof TransportError
            || (err instanceof DOMException && err.name === 'AbortError')
            || (err instanceof ApiError && err.status >= 500)
          if (!retryable || attempt === STOP_RETRY_DELAYS_MS.length) {
            toast(C.toast.stopFailed, 'err')
            dispatch({
              type: 'TURN_STOP_FAILED',
              turnId: targetId,
              hasLocalStream: !!requestRef.current && requestRef.current.id === targetId,
            })
            return
          }
        }
      }
    } finally {
      if (stopAbortRef.current === runController) {
        stopAbortRef.current = null
      }
    }
  }, [activeKeyRef, dispatch, reconcileStoppedFallback, stateRef, toast])

  /**
   * Detaches local view tracking on session switch without aborting the outgoing server turn,
   * so background sessions keep completing server-side while the user switches freely.
   */
  const detachLocalTurn = useCallback(() => {
    clearStopResources()
    requestRef.current = null
  }, [clearStopResources])

  const hasActiveLocalRequest = useCallback(() => !!requestRef.current, [])

  return {
    send,
    stop,
    detachLocalTurn,
    clearStopForTurn,
    hasActiveLocalRequest,
  }
}
