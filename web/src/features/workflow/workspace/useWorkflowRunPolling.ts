import { useEffect } from 'react'
import { api } from '../../../api/client'
import type { RunStatus } from '../../../api/types'
import { useStore } from '../../../store/store'

export function useWorkflowRunPolling(runId: string | undefined, status: RunStatus | undefined) {
  const loadWf = useStore(s => s.loadWf)
  const setRun = useStore(s => s.setWfRun)
  const toast = useStore(s => s.toast)
  const activeStatus = useStore(s => s.status?.workflow_active?.status)
  const activeId = useStore(s => s.status?.workflow_active?.id)

  useEffect(() => {
    if (!runId || status !== 'running') return
    let fetching = false
    let active = true
    const id = window.setInterval(async () => {
      if (fetching) return
      fetching = true
      try {
        const r = await api.wf.run(runId)
        if (!active || useStore.getState().wfRun?.id !== runId) return
        setRun(r.run)
        if (r.run.status !== 'running') {
          void loadWf()
          if (r.run.status === 'done') toast('工作流完成，成片已存入作品库', 'ok')
          else if (r.run.status === 'paused') toast(r.run.pause_reason || '已暂停，检查后继续', '')
          else if (r.run.status === 'error') toast(r.run.error || '工作流失败', 'err')
        }
      } catch (e) {
        if (active) toast(e instanceof Error ? e.message : '读取工作流失败', 'err')
      } finally {
        fetching = false
      }
    }, 1200)
    return () => {
      active = false
      window.clearInterval(id)
    }
  }, [runId, status, loadWf, setRun, toast])

  useEffect(() => {
    if (!runId || activeId !== runId || activeStatus === status || status === 'running') return
    let active = true
    void api.wf.run(runId)
      .then(r => { if (active && useStore.getState().wfRun?.id === runId) setRun(r.run) })
      .catch(e => { if (active) toast(e instanceof Error ? e.message : '读取工作流失败', 'err') })
    return () => { active = false }
  }, [activeId, activeStatus, runId, status, setRun, toast])
}
