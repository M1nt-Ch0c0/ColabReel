import { useCallback, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import { toWorkflowDraftWire, type WfDef, type WfRun, type WfStep } from '../../../api/types'
import { requestId as newRequestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { snapshotFingerprint } from '../agent/agentTypes'
import type { AgentBinding } from '../WorkflowAgent'
import type { DraftFiles } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import type { CarriedChat, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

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
      const wireWf = toWorkflowDraftWire(currentWf)
      const { run } = await api.wf.createRun({ workflow: wireWf, topic: currentTopic, request_id: requestId })
      if (run.status !== 'draft') {
        await loadWf()
        commitDraftRun(draftGen, run)
        return
      }
      if (!retry) {
        if (run.editor_revision) acknowledgedRevisionRef.current = run.editor_revision
      } else {
        if (
          acknowledgedRevisionRef.current
          && run.editor_revision
          && run.editor_revision !== acknowledgedRevisionRef.current
        ) {
          throw new ApiError(409, '', 'revision_conflict')
        }
        const expectedRev = acknowledgedRevisionRef.current ?? run.editor_revision
        const updated = await api.wf.update(run.id, {
          topic: currentTopic,
          workflow: wireWf,
          if_revision: expectedRev || undefined,
        })
        if (updated.run.editor_revision) acknowledgedRevisionRef.current = updated.run.editor_revision
      }

      const selectedFiles = new Set<string>()
      let mutatedAssets = false
      for (const step of currentWf.steps) {
        for (const file of currentFiles[step.id] || []) {
          const upload = await api.wf.uploadAsset(run.id, file, step.id)
          selectedFiles.add(upload.filename)
          uploadedAssetsRef.current.add(upload.filename)
          mutatedAssets = true
          const synced = await api.wf.run(run.id).catch(() => null)
          if (synced?.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
        }
      }
      if (retry && uploadedAssetsRef.current.size > 0) {
        // Reconcile only assets previously uploaded by this draft; never remove assets added elsewhere.
        for (const filename of [...uploadedAssetsRef.current]) {
          if (!selectedFiles.has(filename)) {
            await api.wf.deleteAsset(run.id, filename)
            uploadedAssetsRef.current.delete(filename)
            mutatedAssets = true
            const synced = await api.wf.run(run.id).catch(() => null)
            if (synced?.run.editor_revision) acknowledgedRevisionRef.current = synced.run.editor_revision
          }
        }
      }

      const latestRun = mutatedAssets || !execute
        ? (await api.wf.run(run.id)).run
        : run
      if (latestRun.editor_revision) acknowledgedRevisionRef.current = latestRun.editor_revision
      const finalRun = execute
        ? (await api.wf.start(run.id, undefined, true, acknowledgedRevisionRef.current)).run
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
  }, [commitDraftRun, draftGen, loadWf, requestId, toast])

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
