import { useCallback, useEffect, useRef, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { api, ApiError, TransportError } from '../../../api/client'
import type {
  AgentCommandCall, AgentErrorEvent, ChatImage, ChatImageRef, ErrorCode, Operation, SavedAgentExchange,
} from '../../../api/types'
import { requestId } from '../../../lib/util'
import { assistantComposerContext, useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { publishProposalStatus } from '../ProposalCard'
import { applySerializedComposerPatch, composerClient } from '../useComposerBridge'
import type { useChatImages } from '../useChatImages'
import { exchangeOperationIds, savedProposals, turnHistory } from './agentHistory'
import type { AgentAction, AgentConversationState } from './agentReducer'
import { selectCarriedRows } from './agentSelectors'
import {
  captureEditorToken, editorTokenKey, isEditorUnchanged, resolveEditorOutcome, sceneCountLabel,
  snapshotFingerprint, unwrapAppliedEditor, type AgentBinding, type DetachedTurn, type EditorToken,
  type Exchange, type PreviewState,
} from './agentTypes'
import { reconcileTerminalExchange } from './useAgentTimeline'

const STOP_HTTP_TIMEOUT_MS = 5000
const STOP_STREAM_GRACE_MS = 1000
const STOP_RETRY_DELAYS_MS = [300, 900, 2000] as const

interface ActiveStreamState {
  controller: AbortController
  id: string
  started: boolean
  dispatched: boolean
  preDispatchAborted: boolean
  stopAccepted: boolean
  stopGraceAborted: boolean
  retired: boolean
  handoff?: DetachedTurn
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
  setPreview: React.Dispatch<React.SetStateAction<PreviewState | null>>
  setInput: Dispatch<SetStateAction<string>>
  setUnread: (unread: boolean) => void
  shownRef: RefObject<{ open: boolean; tab: string; drawerOpen: boolean; preview: boolean }>
  chatImages: ReturnType<typeof useChatImages>
  rememberOperations: (incoming: Operation[], polled?: boolean) => void
  prunePinnedBottom: () => void
  triggerOpsSync: () => void
  triggerTimelineSync: () => void
  upsertSession: (patch: { key: string; title?: string }) => void
  reloadSessions: () => Promise<void>
  handledRemoteEditors: RefObject<Set<string>>
  localTurnIdsRef: RefObject<Set<string>>
  onHostDisconnected?: () => number
  onPromotedRun?: (runId: string) => void
}

const MAX_LOCAL_TURN_IDS = 64

function trackLocalTurnId(set: Set<string>, turnId: string) {
  set.delete(turnId)
  set.add(turnId)
  while (set.size > MAX_LOCAL_TURN_IDS) {
    const oldest = set.values().next().value
    if (oldest === undefined) break
    set.delete(oldest)
  }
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
  scopeKey, activeKeyRef, scopeReadyRef, sessionTransitioningRef, latestBinding, selected, selectedShot,
  stateRef, dispatch, busy, preview, setPreview, setInput, setUnread, shownRef,
  chatImages, rememberOperations, prunePinnedBottom, triggerOpsSync, triggerTimelineSync,
  upsertSession, reloadSessions, handledRemoteEditors, localTurnIdsRef, onHostDisconnected, onPromotedRun,
}: UseAgentTurnArgs) {
  const toast = useStore(s => s.toast)
  const requestRef = useRef<ActiveStreamState | null>(null)
  const stopAbortRef = useRef<AbortController | null>(null)
  const graceTimerRef = useRef<number>(0)
  const mountedRef = useRef(true)

  const clearStopResources = useCallback(() => {
    window.clearTimeout(graceTimerRef.current)
    graceTimerRef.current = 0
    stopAbortRef.current?.abort()
    stopAbortRef.current = null
  }, [])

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
    trackLocalTurnId(localTurnIdsRef.current, id)
    const active: ActiveStreamState = {
      controller: new AbortController(),
      id,
      started: false,
      dispatched: false,
      preDispatchAborted: false,
      stopAccepted: false,
      stopGraceAborted: false,
      retired: false,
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

    dispatch({
      type: 'APPEND_EXCHANGE',
      exchange: {
        id,
        user: message,
        answer: '',
        state: 'working',
        attachments: images,
        ...(command ? { command } : {}),
        tools: [],
        blocks: [],
        fresh: true,
      },
    })

    let baseToken: ReturnType<typeof captureEditorToken> | undefined
    let baseSnapshot: Pick<DetachedTurn, 'baseEditor' | 'status' | 'runId' | 'workspace'> | undefined
    let startNavSeq: number | undefined
    let promotedRunId: string | undefined
    const streamError: { current: AgentErrorEvent | null } = { current: null }
    let needsRunRefresh = false
    let needsLibraryRefresh = false
    let detached = false
    let alreadyReconciled = false
    let settledPhase: 'completed' | 'stopped' | 'failed' | 'stale' = 'completed'

    try {
      if (latestBinding.current.beforeSend && !(await latestBinding.current.beforeSend())) {
        settledPhase = 'failed'
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'error', fresh: false, error: { code: 'busy', unsaved: true } } })
        }
        return
      }
      if (!isCurrentSession()) return
      if (active.preDispatchAborted || active.controller.signal.aborted) {
        settledPhase = 'stopped'
        dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
        return
      }
      const base = latestBinding.current
      if (base.locked) throw new ApiError(409, '', 'busy')
      baseToken = base.getEditorToken?.() ?? captureEditorToken(base)
      baseSnapshot = { baseEditor: base.editor, status: base.status, runId: base.runId, workspace: base.workspace }
      startNavSeq = base.getNavIntentSeq?.()
      active.handoff = { id, key: targetKey, baseToken, ...baseSnapshot, navIntentSeq: startNavSeq }
      active.dispatched = true
      dispatch({ type: 'TURN_STREAMING', turnId: id })

      const currentExchanges = stateRef.current.exchanges
      const historyRows = [
        ...selectCarriedRows({
          preview: null,
          activeKey: targetKey,
          scopeKey,
          carriedChat: base.carriedChat,
          exchanges: currentExchanges,
        }),
        ...currentExchanges,
      ]

      const done = await api.wf.agentTurn({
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
      }, active.controller.signal, event => {
        if (event.type === 'session_updated' && event.key && event.title) {
          upsertSession({ key: event.key, title: event.title })
        }
        if (event.type === 'tool' && (event.refresh_library || event.created_run_id)) {
          needsLibraryRefresh = true
          void useStore.getState().loadWf()
        }
        if (!isCurrentSession()) return
        if (event.type === 'started') {
          active.started = true
          dispatch({ type: 'TURN_SERVER_STARTED', turnId: id })
        }
        if (event.type === 'text_delta') {
          dispatch({ type: 'APPEND_DELTA', id, text: event.text, blockId: event.block_id })
        }
        if (event.type === 'assistant_segment') {
          dispatch({ type: 'UPSERT_TEXT_SEGMENT', id, text: event.text, blockId: event.block_id })
        }
        if (event.type === 'thinking_delta') {
          dispatch({ type: 'APPEND_THINKING', id, text: event.text, blockId: event.block_id })
        }
        if (event.type === 'thinking') {
          dispatch({ type: 'APPEND_THINKING', id, text: event.text, blockId: event.block_id, replace: true })
        }
        if (event.type === 'plan') {
          dispatch({ type: 'UPSERT_PLAN', id, items: event.items })
        }
        if (event.type === 'host_approval') {
          dispatch({ type: 'UPSERT_HOST_APPROVAL', id, state: event.state, kind: event.kind, summary: event.summary })
        }
        if (event.type === 'error') {
          streamError.current = event
          if (event.attachments?.length) dispatch({ type: 'AMEND_EXCHANGE', id, patch: { attachments: event.attachments } })
          if (event.blocks?.length) dispatch({ type: 'AMEND_EXCHANGE', id, patch: { blocks: event.blocks } })
          if (event.run_updated?.length) {
            for (const update of event.run_updated) latestBinding.current.onShotUpdate?.(update)
          }
          if (event.refresh_run) needsRunRefresh = true
          if (event.refresh_library || event.created_run_id) needsLibraryRefresh = true
          if (event.created_run_id) dispatch({ type: 'AMEND_EXCHANGE', id, patch: { created_run_id: event.created_run_id } })
        }
        if (event.type === 'question') {
          dispatch({ type: 'UPSERT_QUESTION', id, batch: event })
        }
        if (event.type === 'question_resolved') {
          dispatch({
            type: 'RESOLVE_QUESTION',
            id,
            requestId: event.request_id,
            outcome: event.outcome,
            answers: event.answers,
          })
        }
        if (event.type === 'tool') {
          if (event.operations?.length) rememberOperations(event.operations)
          if (event.run_updated?.length) {
            for (const update of event.run_updated) latestBinding.current.onShotUpdate?.(update)
          }
          if (event.promoted_run_id) {
            promotedRunId = event.promoted_run_id
            onPromotedRun?.(event.promoted_run_id)
          }
          if (event.refresh_run) {
            needsRunRefresh = true
            void latestBinding.current.refresh?.().catch(() => {})
          }
          const {
            type: _type, operations: _ops, composer_patch: _patch,
            run_updated: _runUpdated, refresh_run: _refreshRun, refresh_library: _refreshLibrary,
            created_run_id: createdRunId, promoted_run_id: _promotedRunId, open_run_id: _openRunId,
            ...tool
          } = event
          const touched = event.operations?.map(operation => operation.operation_id) ?? []
          dispatch({ type: 'UPSERT_TOOL', id, tool, operationIds: touched, createdRunId })
        }
      })

      // Server delivered terminal `done` event — cancel any pending stop grace timer.
      if (active.retired) return
      clearStopResources()
      active.controller.signal.throwIfAborted()

      const createdRunId = done.created_run_id ?? promotedRunId ?? undefined
      const openRunId = done.open_run_id || (!base.runId && !base.workspace ? createdRunId : undefined)
      const proposals = done.proposals ?? []
      const updates = done.run_updated ?? []
      const touched = done.operations?.map(operation => operation.operation_id) ?? []

      if (done.refresh_library || createdRunId) {
        const wfPromise = useStore.getState().loadWf()
        void useStore.getState().loadRounds()
        void useStore.getState().refresh()
        if (openRunId) {
          await wfPromise
          active.controller.signal.throwIfAborted()
        }
      }

      if (!isCurrentSession()) return

      for (const proposal of proposals) {
        dispatch({ type: 'UPDATE_PROPOSAL', proposal })
        publishProposalStatus(proposal)
      }
      for (const update of updates) latestBinding.current.onShotUpdate?.(update)
      if (done.operations?.length) rememberOperations(done.operations)

      const existingRow = stateRef.current.exchanges.find(row => row.id === id)
      dispatch({
        type: 'AMEND_EXCHANGE',
        id,
        patch: {
          answer: done.message,
          ...(done.blocks?.length ? { blocks: done.blocks } : {}),
          attachments: done.attachments ?? existingRow?.attachments,
          created_run_id: createdRunId ?? existingRow?.created_run_id,
          proposals: savedProposals(proposals, existingRow?.proposals),
          operation_ids: [...new Set([...touched, ...(existingRow ? exchangeOperationIds(existingRow) : [])])],
          editor_saved: done.editor_saved ?? undefined,
          editor_conflict: done.editor_conflict ?? undefined,
          editor_revision: done.editor_revision ?? undefined,
          editor_error_code: done.editor_error_code ?? undefined,
        },
      })

      let composerUpdated = false
      if (done.composer_patch) {
        try {
          composerUpdated = await applySerializedComposerPatch(
            done.composer_patch,
            done.composer_patch_revision ?? undefined,
            isCurrentSession,
          )
          if (!composerUpdated && isCurrentSession()) toast(C.conflict.changed, 'err')
        } catch (err) {
          if (isCurrentSession()) toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
        }
        active.controller.signal.throwIfAborted()
        if (!isCurrentSession()) return
      }

      if (done.mask_editor && !useStore.getState().sheet) {
        const store = useStore.getState()
        await store.loadRounds()
        active.controller.signal.throwIfAborted()
        if (isCurrentSession() && !useStore.getState().sheet) {
          store.openSheet('mask', { id: done.mask_editor.source_id, maskId: done.mask_editor.mask_id })
        }
      }

      const refreshRun = async () =>
        done.refresh_run ? (await latestBinding.current.refresh?.().catch(() => undefined)) : undefined

      const outcome = resolveEditorOutcome({
        runId: base.runId,
        workspace: base.workspace,
        attached: true,
        outcome: done,
        editor: done.editor,
        baseRevision: done.base_revision,
      })

      handledRemoteEditors.current.add(id)
      let nextEditor = base.editor
      let committedToken: EditorToken | undefined
      let appliedWorkflow: string | undefined

      if (outcome.kind === 'conflict') {
        await refreshRun()
        active.controller.signal.throwIfAborted()
        settledPhase = 'stale'
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stale', fresh: false, editor_conflict: true } })
        }
        return
      }

      if (outcome.kind === 'error') {
        await refreshRun()
        active.controller.signal.throwIfAborted()
        settledPhase = 'failed'
        if (isCurrentSession()) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id,
            patch: { state: 'error', fresh: false, error: { code: outcome.code }, editor_error_code: outcome.code },
          })
        }
        return
      }

      if (outcome.kind === 'saved') {
        const refreshed = await latestBinding.current.refresh?.().catch(() => undefined)
        active.controller.signal.throwIfAborted()
        if (!isCurrentSession()) return
        if (refreshed) nextEditor = refreshed
        appliedWorkflow = sceneCountLabel(base.editor, nextEditor) ?? chat.applied.workflow
      } else if (outcome.kind === 'apply_draft') {
        const current = latestBinding.current
        const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
        if (current.locked || !isEditorUnchanged(baseToken, currentToken) || current.status !== base.status) {
          await refreshRun()
          active.controller.signal.throwIfAborted()
          settledPhase = 'stale'
          if (isCurrentSession()) {
            dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stale', fresh: false } })
          }
          return
        }
        const appliedResult = unwrapAppliedEditor(
          await current.apply(outcome.editor, outcome.baseRevision, { exchangeId: id, runRequest: done.run_request }),
        )
        active.controller.signal.throwIfAborted()
        if (!isCurrentSession()) return
        nextEditor = appliedResult.editor
        committedToken = appliedResult.token
        appliedWorkflow = sceneCountLabel(base.editor, nextEditor) ?? chat.applied.workflow
      } else {
        if (done.run_request) {
          const current = latestBinding.current
          const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
          if (current.locked || !isEditorUnchanged(baseToken, currentToken) || current.status !== base.status) {
            await refreshRun()
            active.controller.signal.throwIfAborted()
            settledPhase = 'stale'
            if (isCurrentSession()) {
              dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stale', fresh: false } })
            }
            return
          }
        }
        const refreshed = await refreshRun()
        active.controller.signal.throwIfAborted()
        if (!isCurrentSession()) return
        if (refreshed) {
          nextEditor = refreshed
          if (
            done.editor_saved === undefined
            && done.editor_conflict === undefined
            && snapshotFingerprint(refreshed) !== baseToken.fingerprint
          ) {
            appliedWorkflow = sceneCountLabel(base.editor, refreshed) ?? chat.applied.workflow
          }
        }
      }

      const numbers = [...new Set(
        updates
          .filter(update => update.run_id === base.runId)
          .flatMap(update => update.changes.map(change => change.n)),
      )].sort((a, b) => a - b)

      const applied = appliedWorkflow
        ?? (numbers.length ? chat.applied.shots(numbers) : composerUpdated ? C.toast.applied : undefined)

      const latestNow = latestBinding.current
      const liveToken = committedToken ?? latestNow.getEditorToken?.() ?? captureEditorToken(latestNow)
      const nextToken = editorTokenKey({
        editorRevision: done.editor_revision ?? liveToken.editorRevision,
        localEditSequence: liveToken.localEditSequence,
        fingerprint: snapshotFingerprint(nextEditor),
      })

      settledPhase = 'completed'
      if (!isCurrentSession()) return
      dispatch({
        type: 'AMEND_EXCHANGE',
        id,
        patch: {
          state: 'done',
          applied,
          action: done.run_request,
          editorToken: nextToken,
          ...(createdRunId ? { created_run_id: createdRunId } : {}),
        },
      })

      if (openRunId && !base.runId && !base.workspace && isCurrentSession()) {
        active.controller.signal.throwIfAborted()
        const expectedLocalEditSeq = committedToken?.localEditSequence ?? baseToken.localEditSequence
        const canAutoOpen = () => {
          const cur = latestBinding.current
          if (!isCurrentSession() || cur.runId || cur.workspace) return false
          if (useStore.getState().workspace !== 'workflow') return false
          if (cur.isLifecycleCurrent && !cur.isLifecycleCurrent()) return false
          if (startNavSeq !== undefined && cur.getNavIntentSeq?.() !== startNavSeq) return false
          if (cur.hasDirtyInlineEdit?.() || cur.hasPendingFiles?.()) return false
          const curTok = cur.getEditorToken?.() ?? captureEditorToken(cur)
          return expectedLocalEditSeq === undefined || curTok.localEditSequence === expectedLocalEditSeq
        }
        if (canAutoOpen()) {
          const refAttachments = (items?: ChatImage[]): ChatImageRef[] | undefined =>
            items?.filter((item): item is ChatImageRef => 'id' in item)
          const handoffRows: SavedAgentExchange[] = stateRef.current.exchanges.map(row => (row.id === id ? {
            ...row,
            state: 'done' as const,
            answer: done.message,
            ...(done.blocks?.length ? { blocks: done.blocks } : {}),
            attachments: refAttachments(done.attachments ?? row.attachments),
            proposals: savedProposals(proposals, row.proposals),
            operation_ids: [...new Set([...touched, ...exchangeOperationIds(row)])],
            created_run_id: createdRunId ?? row.created_run_id,
          } : {
            ...row,
            state: row.state === 'stale' ? 'done' as const : row.state,
            attachments: refAttachments(row.attachments),
          }))
          const pendingAction = done.run_request
            ? {
                exchangeId: id,
                action: done.run_request,
                fingerprint: snapshotFingerprint(nextEditor),
                editorRevision: done.editor_revision ?? done.base_revision ?? null,
              }
            : null
          latestBinding.current.openRun(
            openRunId,
            { fromKey: targetKey, exchanges: handoffRows, pendingAction },
            { auto: true, guard: canAutoOpen },
          )
        }
      }
    } catch (failure) {
      if (active.retired) return
      clearStopResources()
      const error = failure instanceof ApiError ? failure : undefined
      const isAbort = active.controller.signal.aborted
        || (failure instanceof DOMException && failure.name === 'AbortError')

      // 1. Pre-dispatch cancellation: guaranteed never sent to server.
      if (active.preDispatchAborted) {
        settledPhase = 'stopped'
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
        }
        return
      }

      // 2. Grace abort after server-accepted stopTurn: atomically reconcile terminal state.
      if (active.stopGraceAborted && targetKey) {
        try {
          const timeline = await api.wf.conversation(targetKey)
          if (!isCurrentSession()) return
          const visibleSaved = timeline.exchanges.filter(row => !row.background)
          const serverRow = visibleSaved.find(row => row.id === id)
          if (serverRow && serverRow.state !== 'working') {
            alreadyReconciled = true
            await reconcileTerminalExchange({
              key: targetKey,
              turnId: id,
              serverRow,
              visibleSaved,
              writing: !!timeline.writing,
              revision: timeline.revision,
              handoff: active.handoff,
              activeKeyRef,
              latestBinding,
              dispatch,
              handledRemoteEditors,
              triggerOpsSync,
            })
            settledPhase = serverRow.state === 'done' ? 'completed' : serverRow.state === 'stopped' ? 'stopped' : 'failed'
            return
          }
          if ((active.stopAccepted || !active.started) && !timeline.writing && !serverRow) {
            alreadyReconciled = true
            settledPhase = 'stopped'
            dispatch({
              type: 'RECONCILE_TURN_TERMINAL',
              key: targetKey,
              turnId: id,
              saved: visibleSaved,
              writing: false,
              revision: timeline.revision,
              fallbackState: 'stopped',
            })
            return
          }
        } catch {
          /* Fall through to detached reconciliation. */
        }
        detached = true
        localTurnIdsRef.current.delete(id)
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { fresh: false } })
          dispatch({ type: 'TURN_DETACHED', turnId: id, handoff: active.handoff })
          dispatch({ type: 'TURN_RECONCILING', turnId: id })
          triggerTimelineSync()
          triggerOpsSync()
        }
        return
      }

      const reconcileErrorEditor = async (): Promise<Partial<Exchange>> => {
        const errEv = streamError.current
        if (!errEv || !isCurrentSession() || !baseToken || !baseSnapshot) return {}
        if (errEv.composer_patch) {
          try {
            await applySerializedComposerPatch(
              errEv.composer_patch,
              errEv.composer_patch_revision ?? undefined,
              isCurrentSession,
            )
          } catch { /* ignore best-effort composer patch recovery on error turn */ }
        }
        const patch: Partial<Exchange> = {
          editor: errEv.editor ?? undefined, base_revision: errEv.base_revision ?? undefined,
          editor_saved: errEv.editor_saved ?? undefined, editor_conflict: errEv.editor_conflict ?? undefined,
          editor_revision: errEv.editor_revision ?? undefined, editor_error_code: errEv.editor_error_code ?? undefined,
        }
        const outcome = resolveEditorOutcome({
          runId: baseSnapshot.runId, workspace: baseSnapshot.workspace, attached: true,
          outcome: errEv, editor: errEv.editor, baseRevision: errEv.base_revision,
        })
        if (outcome.kind === 'none') return patch
        handledRemoteEditors.current.add(id)
        if (outcome.kind === 'saved') {
          const refreshed = await latestBinding.current.refresh?.().catch(() => undefined)
          return { ...patch, applied: sceneCountLabel(baseSnapshot.baseEditor, refreshed ?? baseSnapshot.baseEditor) ?? chat.applied.workflow }
        }
        if (outcome.kind === 'conflict') {
          await latestBinding.current.refresh?.().catch(() => undefined)
          return { ...patch, editor_conflict: true }
        }
        if (outcome.kind === 'apply_draft') {
          const cur = latestBinding.current
          const curTok = cur.getEditorToken?.() ?? captureEditorToken(cur)
          const revOk = !outcome.baseRevision || !curTok.editorRevision || curTok.editorRevision === outcome.baseRevision
          if (!cur.locked && !cur.hasDirtyInlineEdit?.() && isEditorUnchanged(baseToken, curTok) && cur.status === baseSnapshot.status && revOk) {
            try {
              const { editor } = unwrapAppliedEditor(await cur.apply(outcome.editor, outcome.baseRevision))
              return { ...patch, applied: sceneCountLabel(baseSnapshot.baseEditor, editor) ?? chat.applied.workflow, editor_saved: true, editor: null }
            } catch (err) {
              const code = err instanceof ApiError ? err.code : 'internal_error'
              return { ...patch, editor_saved: false, editor_error_code: code, ...(code === 'revision_conflict' ? { editor_conflict: true } : {}) }
            }
          }
          return { ...patch, editor_conflict: true }
        }
        return patch
      }

      // 3. Server explicitly confirmed turn_stopped via NDJSON error event.
      if (error?.code === 'turn_stopped') {
        settledPhase = 'stopped'
        const editorPatch = await reconcileErrorEditor()
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false, ...editorPatch } })
        }
        return
      }

      // 4. Unsolicited stream interruption / transport drop (including TransportError with HTTP 200).
      const streamInterrupted = !isAbort && (
        failure instanceof TransportError
        || !(failure instanceof ApiError)
        || failure.status === 0
      )
      if ((streamInterrupted || (isAbort && !active.stopAccepted)) && targetKey) {
        let shouldDetach = active.started || document.visibilityState === 'hidden'
        let fetchedTimeline: { exchanges: SavedAgentExchange[]; writing?: boolean; revision?: string | null } | null = null
        if (!shouldDetach) {
          try {
            const timeline = await api.wf.conversation(targetKey)
            const visibleSaved = timeline.exchanges.filter(row => !row.background)
            if (timeline.writing || visibleSaved.some(row => row.id === id)) {
              shouldDetach = true
              fetchedTimeline = timeline
            }
          } catch {
            if (document.visibilityState === 'hidden') shouldDetach = true
          }
        }
        if (shouldDetach) {
          detached = true
          localTurnIdsRef.current.delete(id)
          if (isCurrentSession()) {
            dispatch({ type: 'AMEND_EXCHANGE', id, patch: { fresh: false } })
            dispatch({ type: 'TURN_DETACHED', turnId: id, handoff: active.handoff })
            if (fetchedTimeline) {
              dispatch({
                type: 'MERGE_TIMELINE',
                key: targetKey,
                saved: fetchedTimeline.exchanges.filter(row => !row.background),
                writing: !!fetchedTimeline.writing,
                revision: fetchedTimeline.revision,
              })
            }
            dispatch({ type: 'TURN_RECONCILING', turnId: id })
            triggerTimelineSync()
            triggerOpsSync()
          }
          return
        }
      }

      if (needsLibraryRefresh) {
        void useStore.getState().loadWf()
        void useStore.getState().loadRounds()
        void useStore.getState().refresh()
      }
      if (!isCurrentSession()) return
      if (needsRunRefresh) await latestBinding.current.refresh?.().catch(() => {})
      if (!isCurrentSession()) return

      if (error?.code === 'revision_conflict') {
        const current = latestBinding.current
        const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
        if (!needsRunRefresh && baseToken && isEditorUnchanged(baseToken, currentToken)) {
          await current.refresh?.().catch(() => {})
        }
        settledPhase = 'stale'
        if (isCurrentSession()) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id,
            patch: {
              state: 'stale', fresh: false, editor_conflict: true,
              ...(streamError.current?.editor ? { editor: streamError.current.editor, base_revision: streamError.current.base_revision ?? undefined } : {}),
            },
          })
        }
      } else if (isAbort && active.stopAccepted) {
        settledPhase = 'stopped'
        dispatch({ type: 'AMEND_EXCHANGE', id, patch: { state: 'stopped', fresh: false } })
      } else {
        const rawReason = typeof error?.details?.reason === 'string' ? error.details.reason : undefined
        const effectiveReason = rawReason
          ?? (error?.code === 'plugin_unavailable' && images.length ? 'chat_images_unsupported' : undefined)
        const effectiveCode: ErrorCode | undefined = error?.code
        const runId = typeof error?.details?.run_id === 'string' ? error.details.run_id : undefined
        const disconnectedAtSeq = effectiveCode === 'host_disconnected' ? onHostDisconnected?.() : undefined
        const editorPatch = await reconcileErrorEditor()
        settledPhase = 'failed'
        if (isCurrentSession()) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id,
            patch: {
              state: 'error',
              fresh: false,
              error_reason: effectiveReason ?? null,
              error: { code: effectiveCode, reason: effectiveReason, runId, disconnectedAtSeq },
              ...editorPatch,
            },
          })
        }
      }
    } finally {
      if (requestRef.current === active) requestRef.current = null
      if (!active.retired && !detached && isCurrentSession()) {
        if (!alreadyReconciled) {
          dispatch({ type: 'CANCEL_OPEN_QUESTIONS', id })
          dispatch({ type: 'TURN_SETTLED', turnId: id, phase: settledPhase })
        }
        if (!shownRef.current.open || shownRef.current.tab !== 'chat') setUnread(true)
        if (shownRef.current.preview) {
          setPreview(prev => (prev ? { ...prev, hadNewReply: true } : prev))
        }
        if (shownRef.current.drawerOpen) {
          void reloadSessions()
        }
      }
    }
  }, [
    activeKeyRef, busy, chatImages, clearStopResources, dispatch, handledRemoteEditors,
    latestBinding, localTurnIdsRef, onHostDisconnected, onPromotedRun, preview, prunePinnedBottom, reloadSessions, rememberOperations, scopeKey,
    scopeReadyRef, selected, selectedShot, sessionTransitioningRef, setInput, setPreview, setUnread,
    shownRef, stateRef, toast, triggerOpsSync, triggerTimelineSync, upsertSession,
  ])

  const stop = useCallback(async () => {
    if (stateRef.current.turn.phase === 'stopping' || stopAbortRef.current) return

    const active = requestRef.current
    const writing = stateRef.current.exchanges.find(row => row.state === 'working')
    const targetKey = active?.key ?? activeKeyRef.current
    const targetId = active?.id ?? writing?.id
    if (!targetId) return

    dispatch({ type: 'TURN_STOP_REQUESTED', turnId: targetId, conversationKey: targetKey, scopeKey })

    // 1. Pre-dispatch cancellation: abort before HTTP turn request ever starts.
    if (active && !active.dispatched) {
      active.preDispatchAborted = true
      active.controller.abort()
      return
    }

    // 2. No server conversation key (purely local fallback): abort locally.
    if (!targetKey) {
      if (active) {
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

        // Check if turn already settled naturally while waiting.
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
          if (active && requestRef.current === active) {
            active.stopAccepted = true
            window.clearTimeout(graceTimerRef.current)
            graceTimerRef.current = window.setTimeout(() => {
              if (requestRef.current === active) {
                active.stopGraceAborted = true
                active.controller.abort()
              }
            }, STOP_STREAM_GRACE_MS)
          } else {
            dispatch({ type: 'TURN_RECONCILING', turnId: targetId })
            triggerTimelineSync()
          }
          return
        }

        // Stop returned false or failed transiently: inspect authoritative server timeline before retrying.
        let timelineSettled = false
        let serverMissingPreStart = false
        try {
          const timeline = await api.wf.conversation(targetKey)
          if (!mountedRef.current || runController.signal.aborted || activeKeyRef.current !== targetKey) return
          const visibleSaved = timeline.exchanges.filter(row => !row.background)
          const row = visibleSaved.find(item => item.id === targetId)
          if (row && row.state !== 'working') {
            const matchingActive = active && requestRef.current === active && active.id === targetId
              ? active
              : null
            if (matchingActive) {
              matchingActive.retired = true
              requestRef.current = null
              window.clearTimeout(graceTimerRef.current)
              graceTimerRef.current = 0
              matchingActive.controller.abort()
            }
            const handoff = matchingActive?.handoff ?? stateRef.current.detachedTurns[targetId]
            await reconcileTerminalExchange({
              key: targetKey,
              turnId: targetId,
              serverRow: row,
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
          } else if (!timeline.writing && !row) {
            if (!active) {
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
            } else if (!active.started) {
              serverMissingPreStart = true
            }
          }
        } catch {
          /* Transient timeline read error; proceed to bounded retry. */
        }

        if (timelineSettled) return
        if (attempt === STOP_RETRY_DELAYS_MS.length) {
          if (serverMissingPreStart && active && requestRef.current === active) {
            active.stopGraceAborted = true
            active.controller.abort()
            return
          }
          dispatch({
            type: 'TURN_STOP_FAILED',
            turnId: targetId,
            hasLocalStream: !!(active && requestRef.current === active),
          })
          toast(C.toast.stopFailed, 'err')
          triggerTimelineSync()
          return
        }
      }
    } finally {
      if (stopAbortRef.current === runController) stopAbortRef.current = null
    }
  }, [activeKeyRef, dispatch, handledRemoteEditors, latestBinding, scopeKey, stateRef, toast, triggerOpsSync, triggerTimelineSync])

  const hasActiveLocalRequest = useCallback(() => !!requestRef.current, [])
  const getActiveLocalTurnId = useCallback(() => requestRef.current?.id ?? null, [])
  const abortLocalTurn = useCallback(() => { requestRef.current?.controller.abort() }, [])

  return {
    send,
    stop,
    abortLocalTurn,
    requestRef,
    hasActiveLocalRequest,
    getActiveLocalTurnId,
  }
}
