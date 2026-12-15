import { useCallback, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import { toWorkflowDraftWire, type StepCatalogItem, type WfDef, type WfRun, type WfStep } from '../../../api/types'
import { requestId as newRequestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import type { AgentBinding } from '../WorkflowAgent'
import type { DraftFiles } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import { getRunCoordinator, notifyCoordinator } from './useRunSaveQueue'
import type { CarriedChat, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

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
      if (!configValueEq(dVal, rVal)) return false
    }
  }
  return true
}

export function useDraftWorkflow(
  tpl: WfDef,
  draftGen: number,
  openRun: (id: string, handoff?: CarriedChat) => void,
  commitDraftRun: (gen: number, run: WfRun) => boolean,
  selection: Selection,
) {
  const data = useStore(s => s.wfData)!
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)

  const [wf, setWf] = useState(tpl)
  const [files, setFiles] = useState<Record<string, File[]>>({})
  const [requestId] = useState(newRequestId)
  const [topic, setTopicState] = useState(tpl.default_topic || '')
  const [pending, setPending] = useState<'save' | 'run' | null>(null)
  const [localEditSequence, setLocalEditSequence] = useState(0)

  const attempted = useRef(false)
  const acknowledgedRevisionRef = useRef<string | undefined>(undefined)
  const initialSubmittedRef = useRef<{ topic: string; workflow: WfDef } | null>(null)
  const uploadedAssetsRef = useRef(new Set<string>())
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
    setWf(prev => {
      const next = updater(prev)
      if (next !== prev) wfRef.current = next
      return next
    })
    bumpLocalEditSeq()
  }, [bumpLocalEditSeq])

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
    setTopicState(next)
    bumpLocalEditSeq()
  }, [bumpLocalEditSeq])

  const local = useCallback((id: string): DraftFiles => ({
    files: files[id] || [],
    change: next => setFiles(all => ({ ...all, [id]: next })),
  }), [files])

  const remove = useCallback((id: string) => {
    updateWorkflow(prev => removeNode(prev, id, data.step_catalog))
    setFiles(all => {
      const next = { ...all }
      delete next[id]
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
      const wireWf = toWorkflowDraftWire(currentWf)
      const { run } = await api.wf.createRun({ workflow: wireWf, topic: currentTopic, request_id: requestId })
      if (run.status !== 'draft') {
        await loadWf()
        commitDraftRun(draftGen, run)
        return
      }
      let currentRun = run
      const handoffConflict = async (remoteRun: WfRun): Promise<never> => {
        const entry = getRunCoordinator(remoteRun.id)
        if (remoteRun.editor_revision) entry.acknowledgedRevision = remoteRun.editor_revision
        entry.baseSnapshot = initialSubmittedRef.current ?? undefined
        entry.retainedDraft = { topic: currentTopic, workflow: currentWf }
        entry.conflict = {
          local: { topic: currentTopic, workflow: currentWf },
          remote: remoteRun,
          base: initialSubmittedRef.current ?? undefined,
        }
        entry.status = 'conflict'
        notifyCoordinator(entry)
        await loadWf()
        if (!commitDraftRun(draftGen, remoteRun)) {
          entry.conflict = null
          entry.retainedDraft = undefined
          entry.status = 'saved'
          notifyCoordinator(entry)
        }
        throw new ApiError(409, '', 'revision_conflict')
      }

      if (!retry) {
        if (run.editor_revision) acknowledgedRevisionRef.current = run.editor_revision
      } else {
        if (acknowledgedRevisionRef.current) {
          if (run.editor_revision && run.editor_revision !== acknowledgedRevisionRef.current) {
            await handoffConflict(run)
          }
          const updated = await api.wf.update(run.id, {
            topic: currentTopic,
            workflow: wireWf,
            if_revision: acknowledgedRevisionRef.current,
          })
          currentRun = updated.run
          if (updated.run.editor_revision) acknowledgedRevisionRef.current = updated.run.editor_revision
        } else {
          // First createRun response was lost (or never reached server). Never blindly adopt a foreign revision.
          const currentDraft = { topic: currentTopic, workflow: currentWf }
          const matchesInitial = initialSubmittedRef.current
            ? draftMatchesRun(initialSubmittedRef.current, run, data.step_catalog)
            : false
          const matchesCurrent = draftMatchesRun(currentDraft, run, data.step_catalog)
          const hasForeignAssets = (run.assets?.length ?? 0) > 0 && uploadedAssetsRef.current.size === 0
          if (hasForeignAssets || (!matchesInitial && !matchesCurrent)) {
            await handoffConflict(run)
          }
          if (matchesCurrent) {
            if (run.editor_revision) acknowledgedRevisionRef.current = run.editor_revision
          } else {
            const updated = await api.wf.update(run.id, {
              topic: currentTopic,
              workflow: wireWf,
              if_revision: run.editor_revision || undefined,
            })
            currentRun = updated.run
            if (updated.run.editor_revision) acknowledgedRevisionRef.current = updated.run.editor_revision
          }
        }
      }

      const selectedFiles = new Set<string>()
      let mutatedAssets = false
      for (const step of currentWf.steps) {
        for (const file of currentFiles[step.id] || []) {
          const upload = await api.wf.uploadAsset(currentRun.id, file, step.id)
          selectedFiles.add(upload.filename)
          uploadedAssetsRef.current.add(upload.filename)
          mutatedAssets = true
          const synced = await api.wf.run(currentRun.id).catch(() => null)
          if (synced?.run) {
            currentRun = synced.run
            if (synced.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
          }
        }
      }
      if (retry && uploadedAssetsRef.current.size > 0) {
        // Reconcile only assets previously uploaded by this draft; never remove assets added elsewhere.
        for (const filename of [...uploadedAssetsRef.current]) {
          if (!selectedFiles.has(filename)) {
            await api.wf.deleteAsset(currentRun.id, filename)
            uploadedAssetsRef.current.delete(filename)
            mutatedAssets = true
            const synced = await api.wf.run(currentRun.id).catch(() => null)
            if (synced?.run) {
              currentRun = synced.run
              if (synced.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
            }
          }
        }
      }

      const latestRun = mutatedAssets
        ? (await api.wf.run(currentRun.id)).run
        : currentRun
      if (latestRun.editor_revision) acknowledgedRevisionRef.current = latestRun.editor_revision
      const finalRun = execute
        ? (await api.wf.start(currentRun.id, undefined, true, acknowledgedRevisionRef.current)).run
        : latestRun

      await loadWf()
      if (!commitDraftRun(draftGen, finalRun)) return
      if (!execute) {
        toast(C.toast.saved, 'ok')
        return
      }
      toast(`「${currentWf.name}」已开始运行`, 'ok')
    } catch (e) {
      await loadWf()
      toast(
        e instanceof ApiError && e.code === 'invalid_argument' && e.message
          ? e.message
          : e instanceof ApiError && e.code
            ? errorCopy(e.code).text
            : e instanceof Error
              ? e.message
              : (execute ? '启动工作流失败' : '保存草稿失败'),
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
    getEditorToken: () => ({
      localEditSequence: localEditSeqRef.current,
      fingerprint: snapshotFingerprint({ workflow: wfRef.current, topic: topicRef.current }),
    }),
    apply: async next => {
      setFiles(all => Object.fromEntries(
        Object.entries(all).filter(([id]) => next.workflow.steps.some(s => s.id === id && s.type === 'asset_input')),
      ))
      wfRef.current = next.workflow
      topicRef.current = next.topic
      setWf(next.workflow)
      setTopicState(next.topic)
      const nextSeq = bumpLocalEditSeq()
      return {
        editor: next,
        token: {
          localEditSequence: nextSeq,
          fingerprint: snapshotFingerprint(next),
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
    updateWorkflow,
    updateStep,
    remove,
    addStep,
    moveStep,
    start,
    agentBinding,
  }
}
