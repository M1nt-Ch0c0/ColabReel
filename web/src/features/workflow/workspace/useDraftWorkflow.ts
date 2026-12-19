import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import { normalizeWorkflowDef, normalizeWorkflowRun, toWorkflowDraftWire, type StepCatalogItem, type WfDef, type WfRun, type WfStep } from '../../../api/types'
import { normalizeVideoModel } from '../../../lib/hfLinks'
import { requestId as newRequestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import { canonicalDraftId } from '../agent/sessionTarget'
import type { AgentBinding } from '../WorkflowAgent'
import type { DraftFiles } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import { getRunCoordinator, notifyCoordinator, pickFresherWorkflowRun } from './useRunSaveQueue'
import type { OpenRunOptions, PendingRunAction, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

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

export function useDraftWorkflow(
  tpl: WfDef,
  draftGen: number,
  openRun: (id: string, opts?: OpenRunOptions) => void,
  commitDraftRun: (gen: number, run: WfRun) => boolean,
  selection: Selection,
  opts?: {
    initialDraftId?: string
    pendingAction?: PendingRunAction | null
    consumePendingAction?: () => void
    isNavGenCurrent?: (gen: number) => boolean
    getExplicitNavSeq?: () => number
    openDraft?: AgentBinding['openDraft']
  },
) {
  const data = useStore(s => s.wfData)!
  const storeDraft = useStore(s => s.wfDraft)
  const updateWfDraft = useStore(s => s.updateWfDraft)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)

  const [requestId] = useState(() => opts?.initialDraftId || useStore.getState().wfDraft?.draftId || newRequestId())
  const [fallbackWf, setFallbackWf] = useState(() => {
    const cur = useStore.getState().wfDraft
    return cur && cur.draftId === (opts?.initialDraftId || cur.draftId) ? cur.workflow : normalizeWorkflowDef(tpl)
  })
  const [fallbackTopic, setFallbackTopic] = useState(() => {
    const cur = useStore.getState().wfDraft
    return cur && cur.draftId === (opts?.initialDraftId || cur.draftId) ? cur.topic : (tpl.default_topic || '')
  })
  const [files, setFiles] = useState<Record<string, File[]>>({})
  const [pending, setPending] = useState<'save' | 'run' | null>(null)
  const [localEditSequence, setLocalEditSequence] = useState(0)

  const wf = storeDraft?.draftId === requestId ? storeDraft.workflow : fallbackWf
  const topic = storeDraft?.draftId === requestId ? storeDraft.topic : fallbackTopic

  const mountedRef = useRef(true)
  const dirtyInlineRef = useRef(false)
  const setInlineDirty = useCallback((dirty: boolean) => { dirtyInlineRef.current = dirty }, [])
  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const attempted = useRef(false)
  const acknowledgedRevisionRef = useRef<string | undefined>(undefined)
  const initialSubmittedRef = useRef<{ topic: string; workflow: WfDef } | null>(null)
  const uploadedAssetsRef = useRef(new Map<string, string>())
  const uploadedFileMapRef = useRef(new Map<File, { stepId: string; filename: string }>())
  const localEditSeqRef = useRef(0)
  const wfRef = useRef(wf)
  wfRef.current = wf
  const topicRef = useRef(topic)
  topicRef.current = topic
  const filesRef = useRef(files)
  filesRef.current = files

  const starting = pending !== null

  const bumpLocalEditSeq = useCallback(() => {
    const next = localEditSeqRef.current + 1
    localEditSeqRef.current = next
    setLocalEditSequence(next)
    return next
  }, [])

  const updateWorkflow = useCallback((updater: WorkflowUpdate) => {
    const cur = useStore.getState().wfDraft
    if (cur && cur.draftId === requestId) {
      const next = updater(cur.workflow)
      if (next !== cur.workflow) {
        wfRef.current = next
        setFallbackWf(next)
        updateWfDraft(prev => (prev && prev.draftId === requestId ? { ...prev, workflow: next } : prev))
      }
    } else {
      setFallbackWf(prev => {
        const next = updater(prev)
        if (next !== prev) wfRef.current = next
        return next
      })
    }
    bumpLocalEditSeq()
  }, [bumpLocalEditSeq, requestId, updateWfDraft])

  const updateStep = useCallback((id: string, updater: StepUpdate) => {
    updateWorkflow(prev => {
      let changed = false
      const steps = prev.steps.map(step => {
        if (step.id !== id) return step
        const next = updater(step)
        if (next !== step) changed = true
        return next
      })
      return changed ? { ...prev, steps } : prev
    })
  }, [updateWorkflow])

  const setTopic = useCallback((next: string) => {
    topicRef.current = next
    setFallbackTopic(next)
    updateWfDraft(prev => (prev && prev.draftId === requestId ? { ...prev, topic: next } : prev))
    bumpLocalEditSeq()
  }, [bumpLocalEditSeq, requestId, updateWfDraft])

  const local = useCallback((id: string): DraftFiles => ({
    files: files[id] || [],
    change: next => setFiles(all => {
      const updated = { ...all, [id]: next }
      filesRef.current = updated
      return updated
    }),
  }), [files])

  const remove = useCallback((id: string) => {
    updateWorkflow(prev => removeNode(prev, id, data.step_catalog))
    setFiles(all => {
      const next = { ...all }
      delete next[id]
      filesRef.current = next
      return next
    })
    if (selection.selected === id) selection.select('')
  }, [data.step_catalog, selection, updateWorkflow])

  const addStep = useCallback((type: WfStep['type']) => {
    const catalogItem = data.step_catalog.find(c => c.type === type)
    if (!catalogItem) return
    let createdId = ''
    updateWorkflow(prev => {
      const step = newNode(catalogItem, prev.steps)
      createdId = step.id
      return { ...prev, steps: [...prev.steps, step] }
    })
    if (createdId) selection.select(createdId)
  }, [data.step_catalog, selection, updateWorkflow])

  const moveStep = useCallback((idx: number, delta: number) => {
    updateWorkflow(prev => {
      const j = idx + delta
      if (j < 0 || j >= prev.steps.length) return prev
      const next = [...prev.steps]
      ;[next[idx], next[j]] = [next[j], next[idx]]
      return { ...prev, steps: next }
    })
  }, [updateWorkflow])

  const start = useCallback(async (execute = true) => {
    flushActiveNumericInput()
    const currentWf = wfRef.current
    const currentTopic = topicRef.current
    const currentFiles = filesRef.current
    setPending(execute ? 'run' : 'save')
    try {
      const retry = attempted.current
      attempted.current = true
      if (!initialSubmittedRef.current) {
        initialSubmittedRef.current = { topic: currentTopic, workflow: structuredClone(currentWf) }
      }
      const currentDraftWithUploaded = applyUploadedAssetsForSelection(
        { topic: currentTopic, workflow: structuredClone(currentWf) },
        currentFiles,
        uploadedFileMapRef.current,
      )
      const wireWf = toWorkflowDraftWire(currentDraftWithUploaded.workflow)
      const { run: createdRun } = await api.wf.createRun({
        workflow: wireWf,
        topic: currentTopic,
        request_id: requestId,
        draft_id: canonicalDraftId(requestId),
      })
      const run = normalizeWorkflowRun(createdRun)

      const handoffConflict = async (remoteRun: WfRun, includeBase = !!acknowledgedRevisionRef.current): Promise<never> => {
        const entry = getRunCoordinator(remoteRun.id)
        const prevState = {
          acknowledgedRevision: entry.acknowledgedRevision,
          baseSnapshot: entry.baseSnapshot,
          retainedDraft: entry.retainedDraft,
          pendingAssets: entry.pendingAssets,
          conflict: entry.conflict,
          status: entry.status,
        }
        const pendingFiles = unUploadedDraftFiles(currentWf, currentFiles, uploadedFileMapRef.current, remoteRun)
        const localSnapshot = applyUploadedAssetsForSelection(
          { topic: currentTopic, workflow: structuredClone(currentWf) },
          currentFiles,
          uploadedFileMapRef.current,
        )
        let baseSnapshot = includeBase && initialSubmittedRef.current
          ? structuredClone(initialSubmittedRef.current)
          : undefined
        if (baseSnapshot) {
          for (const [filename, stepId] of uploadedAssetsRef.current.entries()) {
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
        if (!commitDraftRun(draftGen, remoteRun)) {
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
        const pendingFiles = unUploadedDraftFiles(currentWf, currentFiles, uploadedFileMapRef.current, run)
        const hasPendingFiles = Object.keys(pendingFiles).length > 0
        const matchesCurrent = draftMatchesRun(currentDraftWithUploaded, run, data.step_catalog)
        if (!matchesCurrent || hasPendingFiles) {
          await handoffConflict(run)
        }
        await loadWf()
        commitDraftRun(draftGen, run)
        return
      }

      let currentRun = run

      if (!retry) {
        if (shouldConflictInitialDraftCreate(currentDraftWithUploaded, run, data.step_catalog, uploadedAssetsRef.current)) {
          await handoffConflict(run, false)
        }
        if (run.editor_revision) acknowledgedRevisionRef.current = run.editor_revision
      } else {
        if (acknowledgedRevisionRef.current) {
          if (run.editor_revision && run.editor_revision !== acknowledgedRevisionRef.current) {
            await handoffConflict(run)
          }
          try {
            const updated = await api.wf.update(run.id, {
              topic: currentTopic,
              workflow: wireWf,
              if_revision: acknowledgedRevisionRef.current,
            })
            currentRun = updated.run
            if (updated.run.editor_revision) acknowledgedRevisionRef.current = updated.run.editor_revision
          } catch (err) {
            if (err instanceof ApiError && err.code === 'revision_conflict') {
              const latest = await api.wf.run(run.id).catch(() => null)
              await handoffConflict(latest?.run ?? run)
            }
            throw err
          }
        } else {
          // First createRun response was lost (or never reached server). Never blindly adopt a foreign revision.
          const matchesInitial = initialSubmittedRef.current
            ? draftMatchesRun(initialSubmittedRef.current, run, data.step_catalog)
            : false
          const matchesCurrent = draftMatchesRun(currentDraftWithUploaded, run, data.step_catalog)
          const hasForeignAssets = (run.assets ?? []).some(asset => !uploadedAssetsRef.current.has(asset.filename))
          if (hasForeignAssets || (!matchesInitial && !matchesCurrent)) {
            await handoffConflict(run)
          }
          if (matchesCurrent) {
            if (run.editor_revision) acknowledgedRevisionRef.current = run.editor_revision
          } else {
            try {
              const updated = await api.wf.update(run.id, {
                topic: currentTopic,
                workflow: wireWf,
                if_revision: run.editor_revision || undefined,
              })
              currentRun = updated.run
              if (updated.run.editor_revision) acknowledgedRevisionRef.current = updated.run.editor_revision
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
          const upload = await api.wf.uploadAsset(currentRun.id, file, step.id)
          selectedFiles.add(upload.filename)
          uploadedAssetsRef.current.set(upload.filename, step.id)
          uploadedFileMapRef.current.set(file, { stepId: step.id, filename: upload.filename })
          mutatedAssets = true
          expectedSnapshot = withAttachedAsset(expectedSnapshot, step.id, upload.filename)
          expectedAssetNames.add(upload.filename)
          const synced = await api.wf.run(currentRun.id).catch(() => null)
          if (synced?.run) {
            if (!matchesExpectedPostAssetRun(expectedSnapshot, expectedAssetNames, synced.run, data.step_catalog)) {
              await handoffConflict(synced.run)
            }
            currentRun = synced.run
            if (synced.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
          }
        }
      }
      if (retry && uploadedAssetsRef.current.size > 0) {
        // Reconcile only assets previously uploaded by this draft; never remove assets added elsewhere.
        for (const [filename] of [...uploadedAssetsRef.current.entries()]) {
          if (!selectedFiles.has(filename)) {
            await api.wf.deleteAsset(currentRun.id, filename)
            uploadedAssetsRef.current.delete(filename)
            for (const [fileObj, meta] of uploadedFileMapRef.current.entries()) {
              if (meta.filename === filename) uploadedFileMapRef.current.delete(fileObj)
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
              if (synced.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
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
      if (latestRun.editor_revision) acknowledgedRevisionRef.current = latestRun.editor_revision
      let finalRun: WfRun
      if (execute) {
        try {
          finalRun = (await api.wf.start(currentRun.id, undefined, true, acknowledgedRevisionRef.current)).run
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
      if (!commitDraftRun(draftGen, pickFresherWorkflowRun(finalRun))) return
      if (!execute) {
        toast(C.toast.saved, 'ok')
        return
      }
      toast(C.workspace.draftStartedToast(currentWf.name), 'ok')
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
    } finally {
      setPending(null)
    }
  }, [commitDraftRun, data.step_catalog, draftGen, loadWf, requestId, toast])

  const agentBinding: AgentBinding = {
    editor: { workflow: wf, topic },
    localEditSequence,
    draftId: requestId,
    locked: starting,
    openRun,
    openDraft: opts?.openDraft,
    pendingAction: opts?.pendingAction ?? null,
    consumePendingAction: opts?.consumePendingAction,
    isLifecycleCurrent: () => mountedRef.current && (opts?.isNavGenCurrent ? opts.isNavGenCurrent(draftGen) : true),
    getNavIntentSeq: opts?.getExplicitNavSeq,
    hasDirtyInlineEdit: () => dirtyInlineRef.current,
    hasPendingFiles: () => Object.values(filesRef.current).some(list => list.length > 0),
    getEditorToken: () => ({
      localEditSequence: localEditSeqRef.current,
      fingerprint: snapshotFingerprint({ workflow: wfRef.current, topic: topicRef.current }),
    }),
    apply: async next => {
      const normalizedWf = normalizeWorkflowDef(next.workflow)
      const normalizedEditor = { topic: next.topic, workflow: normalizedWf }
      setFiles(all => {
        const filtered = Object.fromEntries(
          Object.entries(all).filter(([id]) => normalizedWf.steps.some(s => s.id === id && s.type === 'asset_input')),
        )
        filesRef.current = filtered
        return filtered
      })
      wfRef.current = normalizedWf
      topicRef.current = next.topic
      setFallbackWf(normalizedWf)
      setFallbackTopic(next.topic)
      updateWfDraft(prev => (
        prev && prev.draftId === requestId
          ? { ...prev, workflow: normalizedWf, topic: next.topic }
          : prev
      ))
      const nextSeq = bumpLocalEditSeq()
      return {
        editor: normalizedEditor,
        token: {
          localEditSequence: nextSeq,
          fingerprint: snapshotFingerprint(normalizedEditor),
        },
      }
    },
    run: () => { void start() },
  }

  return {
    data,
    wf,
    topic,
    setTopic,
    pending,
    starting,
    local,
    setInlineDirty,
    updateWorkflow,
    updateStep,
    remove,
    addStep,
    moveStep,
    start,
    agentBinding,
  }
}
