import { useCallback, useEffect, useRef } from 'react'
import { api, ApiError } from '../../../api/client'
import { useStudioEvent, useStudioReset } from '../../../api/events'
import type { RunStatus, WfRun } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy } from '../agentCopy'
import { commitRemoteWorkflowRun, pickFresherWorkflowRun } from './useRunSaveQueue'

export function useWorkflowRunPolling(runId: string | undefined, status: RunStatus | undefined) {
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const prevStatusRef = useRef<RunStatus | undefined>(status)

  useEffect(() => {
    prevStatusRef.current = status
  }, [runId, status])

  useEffect(() => {
    if (!runId) return
    const current = useStore.getState().wfRun
    if (!current || current.id !== runId) return
    const fresher = pickFresherWorkflowRun(current)
    if (fresher !== current) {
      commitRemoteWorkflowRun(fresher)
    }
  }, [runId])

  const applyIncomingRun = useCallback((remote: WfRun) => {
    const prev = prevStatusRef.current
    const committed = commitRemoteWorkflowRun(remote)
    if (!committed) return
    prevStatusRef.current = committed.status
    if (prev === 'running' && committed.status !== 'running') {
      void loadWf()
      if (committed.status === 'done') toast(C.toast.runDone, 'ok')
      else if (committed.status === 'paused') toast(C.toast.runPaused, '')
      else if (committed.status === 'error') toast(C.toast.runError, 'err')
    }
  }, [loadWf, toast])

  useStudioEvent('run', frame => {
    if (!runId) return
    const payload = frame.data
    if (payload.deleted) {
      const deletedId = payload.id ?? payload.run_id
      if (deletedId === runId && useStore.getState().wfRun?.id === runId) {
        useStore.getState().setWfRun(null)
      }
      return
    }
    if (payload.id !== runId) return
    applyIncomingRun(payload)
  }, !!runId)

  useStudioReset(() => {
    if (!runId) return
    void api.wf.run(runId)
      .then(r => {
        if (useStore.getState().wfRun?.id === runId) applyIncomingRun(r.run)
      })
      .catch(err => {
        toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
      })
  }, !!runId)
}
