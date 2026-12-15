import { useCallback, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import type { WfDef, WfStep } from '../../../api/types'
import { requestId as newRequestId } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import type { AgentBinding } from '../WorkflowAgent'
import type { DraftFiles } from '../WorkflowAssets'
import { newNode, removeNode } from '../workflowGraph'
import type { CarriedChat, Selection, StepUpdate, WorkflowUpdate } from './workflowTypes'

export function useDraftWorkflow(
  tpl: WfDef,
  openRun: (id: string, handoff?: CarriedChat) => void,
  selection: Selection,
) {
  const data = useStore(s => s.wfData)!
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)

  const [wf, setWf] = useState(tpl)
  const [files, setFiles] = useState<Record<string, File[]>>({})
  const [requestId] = useState(newRequestId)
  const [topic, setTopicState] = useState(tpl.default_topic || '')
  const [pending, setPending] = useState<'save' | 'run' | null>(null)
  const [localEditSequence, setLocalEditSequence] = useState(0)

  const attempted = useRef(false)
  const wfRef = useRef(wf)
  wfRef.current = wf
  const topicRef = useRef(topic)
  topicRef.current = topic
  const filesRef = useRef(files)
  filesRef.current = files

  const starting = pending !== null

  const updateWorkflow = useCallback((updater: WorkflowUpdate) => {
    setWf(prev => {
      const next = updater(prev)
      if (next !== prev) wfRef.current = next
      return next
    })
    setLocalEditSequence(v => v + 1)
  }, [])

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
    setLocalEditSequence(v => v + 1)
  }, [])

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
      const { run } = await api.wf.createRun({ workflow: currentWf, topic: currentTopic, request_id: requestId })
      if (run.status !== 'draft') {
        setRun(run)
        await loadWf()
        return
      }
      if (retry) await api.wf.update(run.id, { topic: currentTopic, workflow: currentWf })
      const selectedFiles = new Set<string>()
      for (const step of currentWf.steps) {
        for (const file of currentFiles[step.id] || []) {
          const upload = await api.wf.uploadAsset(run.id, file, step.id)
          selectedFiles.add(upload.filename)
        }
      }
      if (retry) {
        for (const step of run.workflow.steps.filter(s => s.type === 'asset_input')) {
          for (const filename of step.config.asset_files || []) {
            if (!selectedFiles.has(filename)) await api.wf.deleteAsset(run.id, filename)
          }
        }
      }
      setRun(execute ? (await api.wf.start(run.id, undefined, true)).run : (await api.wf.run(run.id)).run)
      await loadWf()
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
  }, [loadWf, requestId, setRun, toast])

  const agentBinding: AgentBinding = {
    editor: { workflow: wf, topic },
    localEditSequence,
    draftId: requestId,
    locked: starting,
    openRun,
    apply: async next => {
      setFiles(all => Object.fromEntries(
        Object.entries(all).filter(([id]) => next.workflow.steps.some(s => s.id === id && s.type === 'asset_input')),
      ))
      wfRef.current = next.workflow
      topicRef.current = next.topic
      setWf(next.workflow)
      setTopicState(next.topic)
      setLocalEditSequence(v => v + 1)
      return next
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
