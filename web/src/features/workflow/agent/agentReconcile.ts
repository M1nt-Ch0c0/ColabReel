import type { Dispatch, RefObject } from 'react'
import { ApiError } from '../../../api/client'
import {
  normalizeWorkflowDef,
  type AgentDoneEvent,
  type AgentErrorEvent,
  type EditorSnapshot,
  type ErrorCode,
  type Proposal,
  type SavedAgentExchange,
  type SessionTarget,
} from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { applySerializedComposerPatch } from '../useComposerBridge'
import type { AgentAction } from './agentReducer'
import {
  captureEditorToken,
  editorTokenKey,
  isEditorUnchanged,
  resolveEditorOutcome,
  sceneCountLabel,
  snapshotFingerprint,
  unwrapAppliedEditor,
  type AgentBinding,
  type DetachedTurn,
  type EditorToken,
  type Exchange,
} from './agentTypes'
import { canonicalDraftId, normalizeSessionTarget } from './sessionTarget'

function resolveEffectiveTarget(
  rowTarget: SessionTarget | null | undefined,
  handoffTarget: SessionTarget | undefined,
  fallbackTarget?: SessionTarget,
  fallbackRunId?: string,
  fallbackWorkspace?: 'image' | 'video',
): SessionTarget {
  if (rowTarget && rowTarget.kind !== 'none') return normalizeSessionTarget(rowTarget)
  if (handoffTarget && handoffTarget.kind !== 'none') return normalizeSessionTarget(handoffTarget)
  if (fallbackTarget && fallbackTarget.kind !== 'none') return normalizeSessionTarget(fallbackTarget)
  if (fallbackRunId) return { kind: 'workflow_run', run_id: fallbackRunId }
  if (fallbackWorkspace) return { kind: fallbackWorkspace }
  return { kind: 'none' }
}

function bindingMatchesRun(binding: AgentBinding, target: SessionTarget): boolean {
  return target.kind === 'workflow_run' && !!target.run_id && binding.runId === target.run_id
}

function bindingMatchesDraftOrStart(binding: AgentBinding, target: SessionTarget): boolean {
  if (target.kind === 'workflow_draft') {
    return !!target.draft_id
      && !!binding.draftId
      && canonicalDraftId(binding.draftId) === canonicalDraftId(target.draft_id)
  }
  if (target.kind === 'none') {
    return !binding.runId && !binding.workspace && !binding.draftId
  }
  return false
}

function updateBackgroundDraftInStore(target: SessionTarget, next: EditorSnapshot): EditorSnapshot | null {
  if (target.kind !== 'workflow_draft' || !target.draft_id) return null
  const canon = canonicalDraftId(target.draft_id)
  const cur = useStore.getState().wfDraft
  if (!cur || canonicalDraftId(cur.draftId) !== canon) return null
  const normalizedWf = normalizeWorkflowDef(next.workflow)
  let updated = false
  useStore.getState().updateWfDraft(prev => {
    if (!prev || canonicalDraftId(prev.draftId) !== canon) return prev
    updated = true
    return { ...prev, workflow: normalizedWf, topic: next.topic }
  })
  return updated ? { topic: next.topic, workflow: normalizedWf } : null
}

export async function reconcileDetachedOutcome({
  row, handoff, activeKeyRef, latestBinding, activeSessionTargetRef, dispatch, handledRemoteEditors, preRefreshed, onMaterializedDraft,
}: {
  row: SavedAgentExchange
  handoff: DetachedTurn
  activeKeyRef: RefObject<string>
  latestBinding: RefObject<AgentBinding>
  activeSessionTargetRef?: RefObject<SessionTarget>
  dispatch: Dispatch<AgentAction>
  handledRemoteEditors: RefObject<Set<string>>
  preRefreshed?: EditorSnapshot
  onMaterializedDraft?: (sessionKey: string, draftId: string) => void
}): Promise<void> {
  if (row.state === 'working' || activeKeyRef.current !== handoff.key) return
  if (handledRemoteEditors.current.has(row.id)) return

  const effectiveTarget = resolveEffectiveTarget(
    row.target,
    handoff.target,
    activeSessionTargetRef?.current,
    handoff.runId,
    handoff.workspace,
  )
  const effectiveRunId = effectiveTarget.kind === 'workflow_run' ? (effectiveTarget.run_id ?? undefined) : undefined
  const effectiveWorkspace = effectiveTarget.kind === 'image' || effectiveTarget.kind === 'video'
    ? effectiveTarget.kind
    : undefined

  const isTerminalAbort = row.state !== 'done'
  const outcome = resolveEditorOutcome({
    runId: effectiveRunId, workspace: effectiveWorkspace, attached: false,
    outcome: row, editor: row.editor, baseRevision: row.base_revision ?? null,
  })
  const conflictPatch = isTerminalAbort ? { editor_conflict: true } : { state: 'stale' as const, editor_conflict: true }
  const errorPatch = (code: ErrorCode) => isTerminalAbort
    ? { editor: row.editor ?? undefined, base_revision: row.base_revision ?? undefined, editor_saved: false, editor_error_code: code }
    : { state: 'error' as const, error: { code }, editor_error_code: code, editor: row.editor ?? undefined, base_revision: row.base_revision ?? undefined }

  // Unsaved workflow draft / WorkflowStart path (including turns promoted to a new run via studio_create_draft)
  const startedOnRun = handoff.target?.kind === 'workflow_run'
    ? (handoff.target.run_id ?? undefined)
    : handoff.runId
  const startedOnWorkspace = handoff.target?.kind === 'image' || handoff.target?.kind === 'video'
    ? handoff.target.kind
    : handoff.workspace
  if (!startedOnRun && !startedOnWorkspace) {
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
          latestBinding.current.openRun(row.created_run_id, { auto: true, guard: canAutoOpen })
        }
      }
      return
    }
    if (outcome.kind === 'none' && (isTerminalAbort || !row.run_request)) return
    handledRemoteEditors.current.add(row.id)
    const current = latestBinding.current
    if (activeKeyRef.current !== handoff.key) return
    if (outcome.kind === 'conflict') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: conflictPatch }); return }
    if (outcome.kind === 'error') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: errorPatch(outcome.code) }); return }
    if (!bindingMatchesDraftOrStart(current, effectiveTarget)) {
      // Do not mutate an unrelated mounted stage; update background wfDraft store only if exact draftId matches.
      if (outcome.kind === 'apply_draft') {
        const updatedBg = updateBackgroundDraftInStore(effectiveTarget, outcome.editor)
        if (updatedBg && activeKeyRef.current === handoff.key) {
          dispatch({
            type: 'AMEND_EXCHANGE',
            id: row.id,
            patch: {
              applied: sceneCountLabel(handoff.baseEditor, updatedBg) ?? C.agent.applied.workflow,
              editor_saved: true,
              editor: null,
            },
          })
        }
      }
      return
    }
    const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
    if (current.locked || current.hasDirtyInlineEdit?.() || !isEditorUnchanged(handoff.baseToken, currentToken) || current.status !== handoff.status) {
      dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: isTerminalAbort ? { editor_conflict: true } : { state: 'stale' } })
      return
    }
    const appliedResult = outcome.kind === 'apply_draft'
      ? unwrapAppliedEditor(await current.apply(outcome.editor, outcome.baseRevision, isTerminalAbort ? undefined : { exchangeId: row.id, runRequest: row.run_request }))
      : { editor: current.editor, token: currentToken }
    if (appliedResult.draftId && effectiveTarget.kind === 'none') {
      onMaterializedDraft?.(handoff.key, canonicalDraftId(appliedResult.draftId))
    }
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
  if (!effectiveRunId || (isTerminalAbort && outcome.kind === 'none')) return
  handledRemoteEditors.current.add(row.id)
  const mountedMatchesRun = bindingMatchesRun(latestBinding.current, effectiveTarget)
  const refreshed = mountedMatchesRun
    ? (preRefreshed ?? (await latestBinding.current.refresh?.().catch(() => undefined)))
    : undefined
  if (activeKeyRef.current !== handoff.key) return

  if (outcome.kind === 'conflict') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: conflictPatch }); return }
  if (outcome.kind === 'error') { dispatch({ type: 'AMEND_EXCHANGE', id: row.id, patch: errorPatch(outcome.code) }); return }
  const current = latestBinding.current
  const stillMatchesRun = bindingMatchesRun(current, effectiveTarget)
  const liveToken = stillMatchesRun ? (current.getEditorToken?.() ?? captureEditorToken(current)) : undefined
  if (outcome.kind === 'saved') {
    const applied = refreshed
      ? (sceneCountLabel(handoff.baseEditor, refreshed) ?? C.agent.applied.workflow)
      : C.agent.applied.workflow
    const canExposeRunAction = !isTerminalAbort
      && !!row.run_request
      && stillMatchesRun
      && !current.locked
      && (!handoff.matchedStageAtStart || current.status === handoff.status)
      && (!outcome.revision || !liveToken?.editorRevision || liveToken.editorRevision === outcome.revision)
    dispatch({
      type: 'AMEND_EXCHANGE',
      id: row.id,
      patch: {
        applied,
        ...(canExposeRunAction ? { action: row.run_request } : {}),
        ...(liveToken ? {
          editorToken: editorTokenKey({
            editorRevision: outcome.revision ?? liveToken.editorRevision,
            localEditSequence: liveToken.localEditSequence,
            fingerprint: snapshotFingerprint(refreshed ?? current.editor),
          }),
        } : {}),
      },
    })
    return
  }
  if (!isTerminalAbort && row.run_request && stillMatchesRun && liveToken) {
    if (
      current.locked
      || (handoff.matchedStageAtStart && (!isEditorUnchanged(handoff.baseToken, liveToken) || current.status !== handoff.status))
    ) {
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

export async function reconcileTerminalExchange({
  key,
  turnId,
  serverRow,
  visibleSaved,
  writing,
  revision,
  handoff,
  activeKeyRef,
  latestBinding,
  activeSessionTargetRef,
  dispatch,
  handledRemoteEditors,
  triggerOpsSync,
}: {
  key: string
  turnId: string
  serverRow: SavedAgentExchange
  visibleSaved?: SavedAgentExchange[]
  writing?: boolean
  revision?: string | null
  handoff?: DetachedTurn
  activeKeyRef: RefObject<string>
  latestBinding: RefObject<AgentBinding>
  activeSessionTargetRef?: RefObject<SessionTarget>
  dispatch: Dispatch<AgentAction>
  handledRemoteEditors: RefObject<Set<string>>
  triggerOpsSync: () => void
}): Promise<void> {
  if (visibleSaved) {
    dispatch({
      type: 'RECONCILE_TURN_TERMINAL',
      key,
      turnId,
      saved: visibleSaved,
      writing: !!writing,
      revision: revision ?? null,
    })
  } else {
    dispatch({ type: 'UPSERT_SSE_EXCHANGE', key, exchange: serverRow, terminal: true })
  }
  if (serverRow.state === 'done') {
    void useStore.getState().loadWf()
    void useStore.getState().loadRounds()
    void useStore.getState().refresh()
    triggerOpsSync()
  }
  if (handoff) {
    await reconcileDetachedOutcome({
      row: serverRow,
      handoff,
      activeKeyRef,
      latestBinding,
      activeSessionTargetRef,
      dispatch,
      handledRemoteEditors,
    })
  } else if (serverRow.state === 'done') {
    const effectiveTarget = resolveEffectiveTarget(serverRow.target, undefined, activeSessionTargetRef?.current)
    if (bindingMatchesRun(latestBinding.current, effectiveTarget)) {
      await latestBinding.current.refresh?.().catch(() => undefined)
    }
  }
}

export async function reconcileLiveSseTerminal({
  key,
  turnId,
  row,
  result,
  handoff,
  activeKeyRef,
  latestBinding,
  activeSessionTargetRef,
  dispatch,
  handledRemoteEditors,
  toast,
  onMaterializedDraft,
}: {
  key: string
  turnId: string
  row: SavedAgentExchange
  result?: AgentDoneEvent | AgentErrorEvent
  proposals?: Proposal[]
  touchedOpIds?: string[]
  handoff?: DetachedTurn
  activeKeyRef: RefObject<string>
  latestBinding: RefObject<AgentBinding>
  activeSessionTargetRef?: RefObject<SessionTarget>
  dispatch: Dispatch<AgentAction>
  handledRemoteEditors: RefObject<Set<string>>
  toast: (text: string, kind?: 'ok' | 'err') => void
  onMaterializedDraft?: (sessionKey: string, draftId: string) => void
}): Promise<void> {
  const isCurrentSession = () => activeKeyRef.current === key
  if (!isCurrentSession()) return

  const chat = C.agent
  const done = result?.type === 'done' ? result : undefined
  const errEv = result?.type === 'error' ? result : undefined

  const effectiveTarget = resolveEffectiveTarget(
    row.target,
    handoff?.target,
    activeSessionTargetRef?.current,
    handoff?.runId,
    handoff?.workspace,
  )
  const baseRunId = effectiveTarget.kind === 'workflow_run' ? (effectiveTarget.run_id ?? undefined) : undefined
  const baseWorkspace = effectiveTarget.kind === 'image' || effectiveTarget.kind === 'video'
    ? effectiveTarget.kind
    : undefined
  const matchedAtStart = handoff ? (handoff.matchedStageAtStart !== false) : false
  const baseEditor = handoff?.baseEditor ?? latestBinding.current.editor
  const baseToken = handoff?.baseToken ?? (latestBinding.current.getEditorToken?.() ?? captureEditorToken(latestBinding.current))
  const baseStatus = handoff?.status
  const startNavSeq = handoff?.navIntentSeq

  const refreshMatchedRun = async (): Promise<EditorSnapshot | undefined> => {
    if (!bindingMatchesRun(latestBinding.current, effectiveTarget)) return undefined
    const res = await latestBinding.current.refresh?.().catch(() => undefined)
    return res ?? undefined
  }

  // 1. Terminal error / stopped outcome reconciliation
  if (row.state !== 'done') {
    const needLib = !!(errEv?.refresh_library || errEv?.created_run_id || handoff?.needsLibraryRefresh)
    if (needLib) {
      void useStore.getState().loadWf()
      void useStore.getState().loadRounds()
      void useStore.getState().refresh()
    }
    if (errEv?.composer_patch && useStore.getState().workspace === errEv.composer_patch.workspace) {
      const targetWs = errEv.composer_patch.workspace
      try {
        await applySerializedComposerPatch(
          errEv.composer_patch,
          errEv.composer_patch_revision ?? undefined,
          () => isCurrentSession() && useStore.getState().workspace === targetWs,
        )
      } catch {
        /* Best-effort composer patch recovery on error/stopped turn */
      }
      if (!isCurrentSession()) return
    }

    const needRunRefresh = !!(errEv?.refresh_run || handoff?.needsRunRefresh)
    const errCode = errEv?.code ?? row.error_code
    if (errCode === 'revision_conflict') {
      const cur = latestBinding.current
      if (bindingMatchesRun(cur, effectiveTarget)) {
        const curTok = cur.getEditorToken?.() ?? captureEditorToken(cur)
        if (needRunRefresh || (handoff && matchedAtStart && isEditorUnchanged(baseToken, curTok))) {
          await cur.refresh?.().catch(() => undefined)
        }
      }
      if (isCurrentSession()) {
        dispatch({
          type: 'AMEND_EXCHANGE',
          id: turnId,
          patch: {
            state: 'stale',
            fresh: false,
            editor_conflict: true,
            ...(errEv?.editor ? { editor: errEv.editor, base_revision: errEv.base_revision ?? undefined } : {}),
          },
        })
      }
      return
    }

    if (handledRemoteEditors.current.has(turnId)) {
      if (needRunRefresh) await refreshMatchedRun()
      return
    }

    const errOutcomeSource = errEv ?? row
    const errEditor = errEv?.editor ?? row.editor
    const errBaseRev = errEv?.base_revision ?? row.base_revision ?? null
    const patch: Partial<Exchange> = {
      editor: errEditor ?? undefined,
      base_revision: errBaseRev ?? undefined,
      editor_saved: errOutcomeSource.editor_saved ?? undefined,
      editor_conflict: errOutcomeSource.editor_conflict ?? undefined,
      editor_revision: errOutcomeSource.editor_revision ?? undefined,
      editor_error_code: errOutcomeSource.editor_error_code ?? undefined,
    }
    const outcome = resolveEditorOutcome({
      runId: baseRunId,
      workspace: baseWorkspace,
      attached: !!handoff || !!errEv,
      outcome: errOutcomeSource,
      editor: errEditor,
      baseRevision: errBaseRev,
    })

    if (outcome.kind === 'none') {
      if (needRunRefresh) await refreshMatchedRun()
      return
    }
    handledRemoteEditors.current.add(turnId)
    let resolvedPatch: Partial<Exchange> = patch
    if (outcome.kind === 'saved') {
      const refreshed = await refreshMatchedRun()
      resolvedPatch = {
        ...patch,
        applied: sceneCountLabel(baseEditor, refreshed ?? baseEditor) ?? chat.applied.workflow,
      }
    } else if (outcome.kind === 'conflict') {
      await refreshMatchedRun()
      resolvedPatch = { ...patch, editor_conflict: true }
    } else if (outcome.kind === 'apply_draft') {
      const cur = latestBinding.current
      const stageMatchesForApply = baseRunId
        ? bindingMatchesRun(cur, effectiveTarget)
        : bindingMatchesDraftOrStart(cur, effectiveTarget)
      if (!stageMatchesForApply) {
        const updatedBg = updateBackgroundDraftInStore(effectiveTarget, outcome.editor)
        if (updatedBg) {
          resolvedPatch = {
            ...patch,
            applied: sceneCountLabel(baseEditor, updatedBg) ?? chat.applied.workflow,
            editor_saved: true,
            editor: null,
          }
        }
      } else {
        const curTok = cur.getEditorToken?.() ?? captureEditorToken(cur)
        const revOk = !outcome.baseRevision || !curTok.editorRevision || curTok.editorRevision === outcome.baseRevision
        if (
          !cur.locked
          && !cur.hasDirtyInlineEdit?.()
          && (!handoff || !matchedAtStart || (isEditorUnchanged(baseToken, curTok) && cur.status === baseStatus))
          && revOk
        ) {
          try {
            const { editor, draftId: materializedDraftId } = unwrapAppliedEditor(
              await cur.apply(outcome.editor, outcome.baseRevision),
            )
            if (materializedDraftId && effectiveTarget.kind === 'none') {
              onMaterializedDraft?.(key, canonicalDraftId(materializedDraftId))
            }
            resolvedPatch = {
              ...patch,
              applied: sceneCountLabel(baseEditor, editor) ?? chat.applied.workflow,
              editor_saved: true,
              editor: null,
            }
          } catch (err) {
            const code = err instanceof ApiError ? err.code : 'internal_error'
            resolvedPatch = {
              ...patch,
              editor_saved: false,
              editor_error_code: code,
              ...(code === 'revision_conflict' ? { editor_conflict: true } : {}),
            }
          }
        } else {
          resolvedPatch = { ...patch, editor_conflict: true }
        }
      }
    }
    if (isCurrentSession()) {
      dispatch({ type: 'AMEND_EXCHANGE', id: turnId, patch: resolvedPatch })
    }
    return
  }

  const startedRunId = handoff
    ? (handoff.target?.kind === 'workflow_run' ? (handoff.target.run_id ?? undefined) : handoff.runId)
    : baseRunId
  const startedWorkspace = handoff
    ? (handoff.target?.kind === 'image' || handoff.target?.kind === 'video' ? handoff.target.kind : handoff.workspace)
    : baseWorkspace

  // 2. Completed (`state === 'done'`) outcome reconciliation
  const createdRunId = done?.created_run_id ?? handoff?.promotedRunId ?? row.created_run_id ?? undefined
  const openRunId = done?.open_run_id || (!startedRunId && !startedWorkspace ? createdRunId : undefined)
  const updates = done?.run_updated ?? []

  if (done?.refresh_library || handoff?.needsLibraryRefresh || createdRunId || !done) {
    const wfPromise = useStore.getState().loadWf()
    void useStore.getState().loadRounds()
    void useStore.getState().refresh()
    if (openRunId) {
      await wfPromise
      if (!isCurrentSession()) return
    }
  }

  let composerUpdated = false
  if (done?.composer_patch && useStore.getState().workspace === done.composer_patch.workspace) {
    const targetWs = done.composer_patch.workspace
    try {
      composerUpdated = await applySerializedComposerPatch(
        done.composer_patch,
        done.composer_patch_revision ?? undefined,
        () => isCurrentSession() && useStore.getState().workspace === targetWs,
      )
      if (!composerUpdated && isCurrentSession() && useStore.getState().workspace === targetWs) {
        toast(C.conflict.changed, 'err')
      }
    } catch (err) {
      if (isCurrentSession()) toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
    if (!isCurrentSession()) return
  }

  if (done?.mask_editor && !useStore.getState().sheet) {
    const store = useStore.getState()
    await store.loadRounds()
    if (isCurrentSession() && !useStore.getState().sheet) {
      store.openSheet('mask', { id: done.mask_editor.source_id, maskId: done.mask_editor.mask_id })
    }
  }

  if (handledRemoteEditors.current.has(turnId)) return

  const needRunRefresh = !!(done?.refresh_run || handoff?.needsRunRefresh || (!done && baseRunId))
  const refreshRun = async () => (needRunRefresh ? await refreshMatchedRun() : undefined)

  const outcomeSource = done ?? row
  const editorSnap = done ? done.editor : row.editor
  const baseRev = done ? done.base_revision : (row.base_revision ?? null)
  const runRequest = done ? done.run_request : row.run_request

  const outcome = resolveEditorOutcome({
    runId: baseRunId,
    workspace: baseWorkspace,
    attached: !!handoff || !!done,
    outcome: outcomeSource,
    editor: editorSnap,
    baseRevision: baseRev,
  })

  handledRemoteEditors.current.add(turnId)
  let nextEditor = baseEditor
  let committedToken: EditorToken | undefined
  let appliedWorkflow: string | undefined

  if (outcome.kind === 'conflict') {
    await refreshRun()
    if (isCurrentSession()) {
      dispatch({ type: 'AMEND_EXCHANGE', id: turnId, patch: { state: 'stale', fresh: false, editor_conflict: true } })
    }
    return
  }

  if (outcome.kind === 'error') {
    await refreshRun()
    if (isCurrentSession()) {
      dispatch({
        type: 'AMEND_EXCHANGE',
        id: turnId,
        patch: { state: 'error', fresh: false, error: { code: outcome.code }, editor_error_code: outcome.code },
      })
    }
    return
  }

  if (outcome.kind === 'saved') {
    const refreshed = await refreshMatchedRun()
    if (!isCurrentSession()) return
    if (refreshed) nextEditor = refreshed
    appliedWorkflow = sceneCountLabel(baseEditor, nextEditor) ?? chat.applied.workflow
  } else if (outcome.kind === 'apply_draft') {
    const current = latestBinding.current
    const stageMatchesForApply = baseRunId
      ? bindingMatchesRun(current, effectiveTarget)
      : bindingMatchesDraftOrStart(current, effectiveTarget)
    if (!stageMatchesForApply) {
      const updatedBg = updateBackgroundDraftInStore(effectiveTarget, outcome.editor)
      if (updatedBg) {
        nextEditor = updatedBg
        appliedWorkflow = sceneCountLabel(baseEditor, nextEditor) ?? chat.applied.workflow
      }
    } else {
      const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
      if (
        current.locked
        || current.hasDirtyInlineEdit?.()
        || (handoff && matchedAtStart && (!isEditorUnchanged(baseToken, currentToken) || current.status !== baseStatus))
      ) {
        await refreshRun()
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id: turnId, patch: { state: 'stale', fresh: false } })
        }
        return
      }
      const appliedResult = unwrapAppliedEditor(
        await current.apply(outcome.editor, outcome.baseRevision, { exchangeId: turnId, runRequest }),
      )
      if (!isCurrentSession()) return
      if (appliedResult.draftId && effectiveTarget.kind === 'none') {
        onMaterializedDraft?.(key, canonicalDraftId(appliedResult.draftId))
      }
      nextEditor = appliedResult.editor
      committedToken = appliedResult.token
      appliedWorkflow = sceneCountLabel(baseEditor, nextEditor) ?? chat.applied.workflow
    }
  } else {
    if (runRequest && handoff && matchedAtStart && bindingMatchesRun(latestBinding.current, effectiveTarget)) {
      const current = latestBinding.current
      const currentToken = current.getEditorToken?.() ?? captureEditorToken(current)
      if (current.locked || !isEditorUnchanged(baseToken, currentToken) || current.status !== baseStatus) {
        await refreshRun()
        if (isCurrentSession()) {
          dispatch({ type: 'AMEND_EXCHANGE', id: turnId, patch: { state: 'stale', fresh: false } })
        }
        return
      }
    }
    const refreshed = await refreshRun()
    if (!isCurrentSession()) return
    if (refreshed) {
      nextEditor = refreshed
      if (
        handoff
        && matchedAtStart
        && outcomeSource.editor_saved === undefined
        && outcomeSource.editor_conflict === undefined
        && snapshotFingerprint(refreshed) !== baseToken.fingerprint
      ) {
        appliedWorkflow = sceneCountLabel(baseEditor, refreshed) ?? chat.applied.workflow
      }
    }
  }

  const numbers = [...new Set(
    updates
      .filter(update => update.run_id === baseRunId)
      .flatMap(update => update.changes.map(change => change.n)),
  )].sort((a, b) => a - b)

  const applied = appliedWorkflow
    ?? (numbers.length ? chat.applied.shots(numbers) : composerUpdated ? C.toast.applied : undefined)

  const latestNow = latestBinding.current
  const liveToken = committedToken ?? latestNow.getEditorToken?.() ?? captureEditorToken(latestNow)
  const nextToken = editorTokenKey({
    editorRevision: outcomeSource.editor_revision ?? liveToken.editorRevision,
    localEditSequence: openRunId ? 0 : liveToken.localEditSequence,
    fingerprint: snapshotFingerprint(nextEditor),
  })

  if (!isCurrentSession()) return
  const draftAppliedOnStage = outcome.kind === 'apply_draft' && !!appliedWorkflow
  dispatch({
    type: 'AMEND_EXCHANGE',
    id: turnId,
    patch: {
      state: 'done',
      applied,
      action: runRequest,
      editorToken: nextToken,
      ...(draftAppliedOnStage ? { editor_saved: true, editor: null } : {}),
      ...(createdRunId ? { created_run_id: createdRunId } : {}),
    },
  })

  if (openRunId && !startedRunId && !startedWorkspace && isCurrentSession()) {
    const expectedLocalEditSeq = committedToken?.localEditSequence ?? handoff?.baseToken.localEditSequence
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
      latestBinding.current.openRun(openRunId, { auto: true, guard: canAutoOpen })
    }
  }
}
