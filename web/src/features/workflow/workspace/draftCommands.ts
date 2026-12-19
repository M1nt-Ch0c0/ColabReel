import { api, ApiError } from '../../../api/client'
import { normalizeWorkflowDef, normalizeWorkflowRun, toWorkflowDraftWire, type EditorSnapshot, type StepCatalogItem, type WfDef, type WfRun } from '../../../api/types'
import { normalizeVideoModel } from '../../../lib/hfLinks'
import { useStore, type WfDraftState } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { isEditorUnchanged, snapshotFingerprint, type EditorToken } from '../agent/agentTypes'
import { canonicalDraftId } from '../agent/sessionTarget'
import type { AgentBinding } from '../WorkflowAgent'
import type { DraftFiles } from '../WorkflowAssets'
import { getRunCoordinator, notifyCoordinator, pickFresherWorkflowRun } from './runCoordinator'
import { commitDraftRun, getNavigation, getNavIntentSeq, openAgentDraft, openRun } from './workflowCommands'
import type { WorkflowUpdate } from './workflowTypes'

function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value)
  if (Array.isArray(value)) return `[${value.map(item => canonicalJson(item === undefined ? null : item)).join(',')}]`
  const keys = Object.keys(value as Record<string, unknown>)
    .filter(k => (value as Record<string, unknown>)[k] !== undefined)
    .sort()
  return `{${keys.map(k => `${JSON.stringify(k)}:${canonicalJson((value as Record<string, unknown>)[k])}`).join(',')}}`
}

function configValueEq(a: unknown, b: unknown): boolean {
  if ((a === undefined || a === null || a === '') && (b === undefined || b === null || b === '')) return true
  return canonicalJson(a) === canonicalJson(b)
}

function draftMatchesRun(
  draft: { topic: string; workflow: WfDef },
  run: WfRun,
  stepCatalog: readonly StepCatalogItem[],
): boolean {
  if ((draft.topic ?? '').trim() !== (run.topic ?? '').trim()) return false
  if ((draft.workflow.name ?? '').trim() !== (run.workflow.name ?? '').trim()) return false
  if ((draft.workflow.description ?? '').trim() !== (run.workflow.description ?? '').trim()) return false
  if ((draft.workflow.default_topic ?? '').trim() !== (run.workflow.default_topic ?? '').trim()) return false
  if (canonicalJson(draft.workflow.variables ?? {}) !== canonicalJson(run.workflow.variables ?? {})) return false
  if (draft.workflow.steps.length !== run.workflow.steps.length) return false
  for (let i = 0; i < draft.workflow.steps.length; i++) {
    const dStep = draft.workflow.steps[i]
    const rStep = run.workflow.steps[i]
    if (dStep.id !== rStep.id || dStep.type !== rStep.type) return false
    if ((dStep.name ?? '').trim() !== (rStep.name ?? '').trim()) return false
    if (Boolean(dStep.enabled) !== Boolean(rStep.enabled)) return false
    if (Boolean(dStep.pause_after) !== Boolean(rStep.pause_after)) return false
    if (canonicalJson(dStep.position ?? null) !== canonicalJson(rStep.position ?? null)) return false
    const defaultCfg = (stepCatalog.find(c => c.type === dStep.type)?.default_config ?? {}) as Record<string, unknown>
    const dCfg = (dStep.config ?? {}) as Record<string, unknown>
    const rCfg = (rStep.config ?? {}) as Record<string, unknown>
    const keys = new Set([...Object.keys(dCfg), ...Object.keys(rCfg)])
    for (const key of keys) {
      const dVal = Object.hasOwn(dCfg, key) && dCfg[key] !== undefined ? dCfg[key] : defaultCfg[key]
      const rVal = Object.hasOwn(rCfg, key) && rCfg[key] !== undefined ? rCfg[key] : defaultCfg[key]
      const normVal = (v: unknown) => {
        if (dStep.type !== 'video_gen' || key !== 'model' || typeof v !== 'string') return v
        const res = normalizeVideoModel(v)
        return res.ok ? res.value : v
      }
      if (!configValueEq(normVal(dVal), normVal(rVal))) return false
    }
  }
  return true
}

function withAttachedAsset(
  draft: { topic: string; workflow: WfDef },
  stepId: string,
  filename: string,
): { topic: string; workflow: WfDef } {
  let changed = false
  const steps = draft.workflow.steps.map(step => {
    if (step.id !== stepId || step.type !== 'asset_input') return step
    const prev = Array.isArray(step.config?.asset_files) ? (step.config.asset_files as string[]) : []
    if (prev.includes(filename)) return step
    changed = true
    return { ...step, config: { ...step.config, asset_files: [...prev, filename] } }
  })
  return changed ? { ...draft, workflow: { ...draft.workflow, steps } } : draft
}

function withDetachedAsset(
  draft: { topic: string; workflow: WfDef },
  filename: string,
): { topic: string; workflow: WfDef } {
  let changed = false
  const steps = draft.workflow.steps.map(step => {
    if (step.type !== 'asset_input') return step
    const prev = Array.isArray(step.config?.asset_files) ? (step.config.asset_files as string[]) : []
    if (!prev.includes(filename)) return step
    changed = true
    return { ...step, config: { ...step.config, asset_files: prev.filter(item => item !== filename) } }
  })
  return changed ? { ...draft, workflow: { ...draft.workflow, steps } } : draft
}

function applyUploadedAssetsForSelection(
  draft: { topic: string; workflow: WfDef },
  allFiles: Record<string, File[]>,
  uploadedFileMap: ReadonlyMap<File, { stepId: string; filename: string }>,
): { topic: string; workflow: WfDef } {
  let next = draft
  for (const step of draft.workflow.steps) {
    if (step.type !== 'asset_input') continue
    for (const file of allFiles[step.id] || []) {
      const uploaded = uploadedFileMap.get(file)
      if (uploaded && uploaded.stepId === step.id) {
        next = withAttachedAsset(next, step.id, uploaded.filename)
      }
    }
  }
  return next
}

function unUploadedDraftFiles(
  workflow: WfDef,
  allFiles: Record<string, File[]>,
  uploadedFileMap: ReadonlyMap<File, { stepId: string; filename: string }>,
  run?: WfRun,
): Record<string, File[]> {
  const remoteAssets = new Set((run?.assets ?? []).map(asset => asset.filename))
  const pending: Record<string, File[]> = {}
  for (const step of workflow.steps) {
    if (step.type !== 'asset_input') continue
    const list = (allFiles[step.id] || []).filter(file => {
      const uploaded = uploadedFileMap.get(file)
      return !(uploaded && uploaded.stepId === step.id && remoteAssets.has(uploaded.filename))
    })
    if (list.length > 0) {
      pending[step.id] = list
    }
  }
  return pending
}

function matchesExpectedPostAssetRun(
  expected: { topic: string; workflow: WfDef },
  expectedAssetNames: ReadonlySet<string>,
  remoteRun: WfRun,
  stepCatalog: readonly StepCatalogItem[],
): boolean {
  if (remoteRun.status !== 'draft') return false
  if (!draftMatchesRun(expected, remoteRun, stepCatalog)) return false
  const remoteAssetNames = new Set((remoteRun.assets ?? []).map(asset => asset.filename))
  if (remoteAssetNames.size !== expectedAssetNames.size) return false
  for (const name of expectedAssetNames) {
    if (!remoteAssetNames.has(name)) return false
  }
  return true
}

export function shouldConflictInitialDraftCreate(
  currentDraft: { topic: string; workflow: WfDef },
  remoteRun: WfRun,
  stepCatalog: readonly StepCatalogItem[],
  uploadedAssets: { has(filename: string): boolean },
): boolean {
  const hasForeignAssets = (remoteRun.assets ?? []).some(asset => !uploadedAssets.has(asset.filename))
  return hasForeignAssets || !draftMatchesRun(currentDraft, remoteRun, stepCatalog)
}

export interface DraftAttempt {
  initial?: { topic: string; workflow: WfDef }
  revision?: string
  uploads: Map<string, string>
  files: Map<File, { stepId: string; filename: string }>
}

export function draftToken(draft: WfDraftState): EditorToken {
  return { localEditSequence: draft.localEditSequence ?? 0, fingerprint: snapshotFingerprint(draft) }
}

// Detached and foreground turns have exactly the same write preconditions.
export function applyDraftEditor(id: string, next: EditorSnapshot, base: EditorToken, force = false): EditorSnapshot | null {
  const editor = { topic: next.topic, workflow: normalizeWorkflowDef(next.workflow) }
  let committed = false
  useStore.getState().updateWfDraft(prev => {
    if (!prev || prev.draftId !== id || prev.pending) return prev
    if (!force && (prev.dirtyInline || !isEditorUnchanged(base, draftToken(prev)))) return prev
    committed = true
    return {
      ...prev, ...editor, files: filterDraftFiles(editor.workflow, prev.files),
      localEditSequence: (prev.localEditSequence ?? 0) + 1,
    }
  })
  return committed ? editor : null
}

export function draftCommands(draft: WfDraftState) {
  const requestId = draft.draftId
  const live = () => {
    const current = useStore.getState().wfDraft
    return current?.draftId === requestId ? current : null
  }
  function update(change: (previous: WfDraftState) => WfDraftState) {
    useStore.getState().updateWfDraft(prev => prev?.draftId === requestId ? change(prev) : prev)
  }
  function edit(change: (previous: WfDraftState) => Partial<WfDraftState>) {
    update(prev => {
      if (prev.pending) throw new ApiError(409, '', 'busy')
      return { ...prev, ...change(prev), localEditSequence: (prev.localEditSequence ?? 0) + 1 }
    })
  }
  const setInlineDirty = (dirtyInline: boolean) => {
    update(prev => !!prev.dirtyInline === dirtyInline ? prev : { ...prev, dirtyInline })
  }
  const setTopic = (topic: string) => edit(() => ({ topic }))
  const updateWorkflow = (change: WorkflowUpdate) => edit(prev => {
    const workflow = change(prev.workflow)
    return { workflow, files: filterDraftFiles(workflow, prev.files) }
  })
  const local = (id: string): DraftFiles => ({
    files: draft.files?.[id] ?? [],
    change: next => edit(prev => ({ files: { ...prev.files, [id]: next } })),
  })

  async function start(execute = true): Promise<boolean> {
    flushActiveNumericInput()
    const current = live()
    if (!current || current.pending || useStore.getState().workspace !== 'workflow') return false
    const navigation = getNavigation()
    const { workflow: currentWf, topic: currentTopic, files: currentFiles = {} } = current
    const { toast, loadWf } = useStore.getState()
    const attempt: DraftAttempt = current.attempt ?? { files: new Map(), uploads: new Map() }
    update(prev => ({ ...prev, pending: execute ? 'run' : 'save', attempt }))
    const stillCurrent = () => getNavigation() === navigation && live()?.attempt === attempt
      && useStore.getState().workspace === 'workflow'
    try {
      const retry = !!current.attempt
      if (!useStore.getState().wfData) await loadWf()
      const data = useStore.getState().wfData
      if (!data || !stillCurrent()) throw new ApiError(409, '', 'busy')
      if (!attempt.initial) {
        attempt.initial = { topic: currentTopic, workflow: structuredClone(currentWf) }
      }
      const currentDraftWithUploaded = applyUploadedAssetsForSelection(
        { topic: currentTopic, workflow: structuredClone(currentWf) },
        currentFiles,
        attempt.files,
      )
      const wireWf = toWorkflowDraftWire(currentDraftWithUploaded.workflow)
      const { run: createdRun } = await api.wf.createRun({
        workflow: wireWf,
        topic: currentTopic,
        request_id: requestId,
        draft_id: canonicalDraftId(requestId),
      })
      const run = normalizeWorkflowRun(createdRun)
      if (!stillCurrent()) { await loadWf(); return false }

      const handoffConflict = async (remoteRun: WfRun, includeBase = !!attempt.revision): Promise<never> => {
        const entry = getRunCoordinator(remoteRun.id)
        const prevState = {
          acknowledgedRevision: entry.acknowledgedRevision,
          baseSnapshot: entry.baseSnapshot,
          retainedDraft: entry.retainedDraft,
          pendingAssets: entry.pendingAssets,
          conflict: entry.conflict,
          status: entry.status,
        }
        const pendingFiles = unUploadedDraftFiles(currentWf, currentFiles, attempt.files, remoteRun)
        const localSnapshot = applyUploadedAssetsForSelection(
          { topic: currentTopic, workflow: structuredClone(currentWf) },
          currentFiles,
          attempt.files,
        )
        let baseSnapshot = includeBase && attempt.initial
          ? structuredClone(attempt.initial)
          : undefined
        if (baseSnapshot) {
          for (const [filename, stepId] of attempt.uploads.entries()) {
            baseSnapshot = withAttachedAsset(baseSnapshot, stepId, filename)
          }
        }
        if (remoteRun.editor_revision) entry.acknowledgedRevision = remoteRun.editor_revision
        entry.baseSnapshot = baseSnapshot
        entry.retainedDraft = localSnapshot
        entry.pendingAssets = Object.keys(pendingFiles).length > 0
          ? new Map(Object.entries(pendingFiles).map(([stepId, list]) => [stepId, [...list]]))
          : undefined
        entry.conflict = {
          local: localSnapshot,
          remote: remoteRun,
          base: baseSnapshot,
        }
        entry.status = 'conflict'
        notifyCoordinator(entry)
        await loadWf()
        if (!commitDraftRun(requestId, navigation, remoteRun)) {
          entry.acknowledgedRevision = prevState.acknowledgedRevision
          entry.baseSnapshot = prevState.baseSnapshot
          entry.retainedDraft = prevState.retainedDraft
          entry.pendingAssets = prevState.pendingAssets
          entry.conflict = prevState.conflict
          entry.status = prevState.status
          notifyCoordinator(entry)
        }
        throw new ApiError(409, '', 'revision_conflict')
      }

      if (run.status !== 'draft') {
        const pendingFiles = unUploadedDraftFiles(currentWf, currentFiles, attempt.files, run)
        const hasPendingFiles = Object.keys(pendingFiles).length > 0
        const matchesCurrent = draftMatchesRun(currentDraftWithUploaded, run, data.step_catalog)
        if (!matchesCurrent || hasPendingFiles) {
          await handoffConflict(run)
        }
        await loadWf()
        return commitDraftRun(requestId, navigation, run)
      }

      let currentRun = run

      if (!retry) {
        if (shouldConflictInitialDraftCreate(currentDraftWithUploaded, run, data.step_catalog, attempt.uploads)) {
          await handoffConflict(run, false)
        }
        if (run.editor_revision) attempt.revision = run.editor_revision
      } else {
        if (attempt.revision) {
          if (run.editor_revision && run.editor_revision !== attempt.revision) {
            await handoffConflict(run)
          }
          try {
            const updated = await api.wf.update(run.id, {
              topic: currentTopic,
              workflow: wireWf,
              if_revision: attempt.revision,
            })
            currentRun = updated.run
            if (updated.run.editor_revision) attempt.revision = updated.run.editor_revision
          } catch (err) {
            if (err instanceof ApiError && err.code === 'revision_conflict') {
              const latest = await api.wf.run(run.id).catch(() => null)
              await handoffConflict(latest?.run ?? run)
            }
            throw err
          }
        } else {
          // First createRun response was lost (or never reached server). Never blindly adopt a foreign revision.
          const matchesInitial = attempt.initial
            ? draftMatchesRun(attempt.initial, run, data.step_catalog)
            : false
          const matchesCurrent = draftMatchesRun(currentDraftWithUploaded, run, data.step_catalog)
          const hasForeignAssets = (run.assets ?? []).some(asset => !attempt.uploads.has(asset.filename))
          if (hasForeignAssets || (!matchesInitial && !matchesCurrent)) {
            await handoffConflict(run)
          }
          if (matchesCurrent) {
            if (run.editor_revision) attempt.revision = run.editor_revision
          } else {
            try {
              const updated = await api.wf.update(run.id, {
                topic: currentTopic,
                workflow: wireWf,
                if_revision: run.editor_revision || undefined,
              })
              currentRun = updated.run
              if (updated.run.editor_revision) attempt.revision = updated.run.editor_revision
            } catch (err) {
              if (err instanceof ApiError && err.code === 'revision_conflict') {
                const latest = await api.wf.run(run.id).catch(() => null)
                await handoffConflict(latest?.run ?? run)
              }
              throw err
            }
          }
        }
      }

      const selectedFiles = new Set<string>()
      let mutatedAssets = false
      let expectedSnapshot: { topic: string; workflow: WfDef } = {
        topic: currentRun.topic,
        workflow: structuredClone(currentRun.workflow),
      }
      const expectedAssetNames = new Set((currentRun.assets ?? []).map(asset => asset.filename))

      for (const step of currentWf.steps) {
        for (const file of currentFiles[step.id] || []) {
          if (!stillCurrent()) { await loadWf(); return false }
          const known = attempt.files.get(file)
          if (known?.stepId === step.id && expectedAssetNames.has(known.filename)) {
            selectedFiles.add(known.filename)
            continue
          }
          const upload = await api.wf.uploadAsset(currentRun.id, file, step.id)
          selectedFiles.add(upload.filename)
          attempt.uploads.set(upload.filename, step.id)
          attempt.files.set(file, { stepId: step.id, filename: upload.filename })
          mutatedAssets = true
          expectedSnapshot = withAttachedAsset(expectedSnapshot, step.id, upload.filename)
          expectedAssetNames.add(upload.filename)
          const synced = await api.wf.run(currentRun.id).catch(() => null)
          if (synced?.run) {
            if (!matchesExpectedPostAssetRun(expectedSnapshot, expectedAssetNames, synced.run, data.step_catalog)) {
              await handoffConflict(synced.run)
            }
            currentRun = synced.run
            if (synced.run.editor_revision) attempt.revision = synced.run.editor_revision
          }
        }
      }
      if (retry && attempt.uploads.size > 0) {
        // Reconcile only assets previously uploaded by this draft; never remove assets added elsewhere.
        for (const [filename] of [...attempt.uploads.entries()]) {
          if (!selectedFiles.has(filename)) {
            if (!stillCurrent()) { await loadWf(); return false }
            await api.wf.deleteAsset(currentRun.id, filename)
            attempt.uploads.delete(filename)
            for (const [fileObj, meta] of attempt.files.entries()) {
              if (meta.filename === filename) attempt.files.delete(fileObj)
            }
            mutatedAssets = true
            expectedSnapshot = withDetachedAsset(expectedSnapshot, filename)
            expectedAssetNames.delete(filename)
            const synced = await api.wf.run(currentRun.id).catch(() => null)
            if (synced?.run) {
              if (!matchesExpectedPostAssetRun(expectedSnapshot, expectedAssetNames, synced.run, data.step_catalog)) {
                await handoffConflict(synced.run)
              }
              currentRun = synced.run
              if (synced.run.editor_revision) attempt.revision = synced.run.editor_revision
            }
          }
        }
      }

      const latestRun = mutatedAssets
        ? (await api.wf.run(currentRun.id)).run
        : currentRun
      if (mutatedAssets && !matchesExpectedPostAssetRun(expectedSnapshot, expectedAssetNames, latestRun, data.step_catalog)) {
        await handoffConflict(latestRun)
      }
      if (latestRun.editor_revision) attempt.revision = latestRun.editor_revision
      let finalRun: WfRun
      if (!stillCurrent()) { await loadWf(); return false }
      if (execute) {
        try {
          finalRun = (await api.wf.start(currentRun.id, undefined, true, attempt.revision)).run
        } catch (err) {
          if (err instanceof ApiError && err.code === 'revision_conflict') {
            const latest = await api.wf.run(currentRun.id).catch(() => null)
            await handoffConflict(latest?.run ?? latestRun)
          }
          throw err
        }
      } else {
        finalRun = latestRun
      }

      await loadWf()
      if (!commitDraftRun(requestId, navigation, pickFresherWorkflowRun(finalRun))) return false
      toast(execute ? C.workspace.draftStartedToast(currentWf.name) : C.toast.saved, 'ok')
      return true
    } catch (e) {
      await loadWf()
      toast(
        e instanceof ApiError && e.code === 'invalid_argument' && e.message
          ? e.message
          : e instanceof ApiError && e.code
            ? errorCopy(e.code).text
            : e instanceof Error
              ? e.message
              : (execute ? C.workspace.draftStartFailed : C.workspace.draftSaveFailed),
        'err',
      )
      return false
    } finally {
      update(prev => prev.attempt === attempt ? { ...prev, pending: null } : prev)
    }
  }

  const binding: AgentBinding = {
    editor: { workflow: draft.workflow, topic: draft.topic },
    localEditSequence: draft.localEditSequence ?? 0,
    draftId: requestId, locked: !!draft.pending, openRun, openDraft: openAgentDraft,
    pendingAction: draft.pendingAction,
    consumePendingAction: () => update(prev => prev.pendingAction === draft.pendingAction ? { ...prev, pendingAction: null } : prev),
    isLifecycleCurrent: () => !!live() && useStore.getState().workspace === 'workflow',
    getNavIntentSeq,
    hasDirtyInlineEdit: () => !!live()?.dirtyInline,
    hasPendingFiles: () => Object.values(live()?.files ?? {}).some(files => files.length),
    getEditorToken: () => draftToken(live() ?? draft),
    apply: async (next, _, meta) => {
      const current = live()
      if (!current || current.pending || useStore.getState().workspace !== 'workflow') throw new ApiError(409, '', 'busy')
      const editor = applyDraftEditor(requestId, next, draftToken(draft), !!meta?.forceOverwrite)
      if (!editor) throw new ApiError(409, '', 'revision_conflict')
      return { editor, token: draftToken(live()!) }
    },
    run: () => start(),
  }
  return { binding, start, updateWorkflow, setTopic, setInlineDirty, local }
}

function filterDraftFiles(workflow: WfDef, files?: Record<string, File[]>) {
  if (!files) return undefined
  const inputs = new Set(workflow.steps.filter(step => step.type === 'asset_input').map(step => step.id))
  return Object.fromEntries(Object.entries(files).filter(([id]) => inputs.has(id)))
}
