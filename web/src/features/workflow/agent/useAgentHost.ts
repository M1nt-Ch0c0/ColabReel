import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { AgentSettings, AgentSettingsPatch } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import type { AgentTab } from './agentTypes'

export function useAgentHost(open: boolean, tab: AgentTab) {
  const dsh = useStore(s => s.dsh)
  const dshStatusError = useStore(s => s.dshStatusError)
  const loadDsh = useStore(s => s.loadDsh)
  const openSheet = useStore(s => s.openSheet)
  const toast = useStore(s => s.toast)

  const [agentSettings, setAgentSettings] = useState<AgentSettings | null>(null)
  const [loadingSettings, setLoadingSettings] = useState(false)
  const [savingSettings, setSavingSettings] = useState(false)
  const [retryingConnect, setRetryingConnect] = useState(false)

  // Monotonic sequence prevents an older GET from overwriting a successful PATCH.
  const settingsSeqRef = useRef(0)

  useEffect(() => {
    if (!open) return
    let alive = true
    const seq = ++settingsSeqRef.current
    setLoadingSettings(prev => prev || !agentSettings)
    void api.wf.agentSettings()
      .then(res => {
        if (alive && seq === settingsSeqRef.current) {
          setAgentSettings(res)
        }
      })
      .catch(() => { /* Settings panel remains resilient and retryable. */ })
      .finally(() => {
        if (alive && seq === settingsSeqRef.current) setLoadingSettings(false)
      })
    return () => { alive = false }
  }, [open, tab]) // eslint-disable-line react-hooks/exhaustive-deps

  // 面板打开且离线时轮询连接状态：4 秒 × 3 次，之后 15 秒一次；连上或关闭后停止
  useEffect(() => {
    if (!open) return
    if (dsh === null) {
      void loadDsh()
      return
    }
    if (dsh.connected) return
    let alive = true
    let attempts = 0
    let timer = 0
    function scheduleNext() {
      const delay = attempts < 3 ? 4000 : 15000
      timer = window.setTimeout(async () => {
        attempts++
        await loadDsh()
        if (alive && !useStore.getState().dsh?.connected) scheduleNext()
      }, delay)
    }
    scheduleNext()
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [open, dsh?.connected, dsh === null, loadDsh])

  const updateAgentSettings = useCallback(async (patch: AgentSettingsPatch) => {
    const seq = ++settingsSeqRef.current
    setSavingSettings(true)
    try {
      const next = await api.wf.updateAgentSettings(patch)
      if (seq === settingsSeqRef.current) {
        setAgentSettings(next)
      }
    } catch {
      toast(C.settings.autoConfirm.saveFailed, 'err')
    } finally {
      setSavingSettings(false)
    }
  }, [toast])

  const retryConnect = useCallback(async () => {
    setRetryingConnect(true)
    try {
      await loadDsh()
    } finally {
      setRetryingConnect(false)
    }
  }, [loadDsh])

  const openHostSettings = useCallback(() => {
    openSheet('settings', { focus: 'host' })
  }, [openSheet])

  return {
    dsh,
    connected: !!dsh?.connected,
    hostError: dshStatusError || undefined,
    agentSettings,
    loadingSettings,
    savingSettings,
    retryingConnect,
    updateAgentSettings,
    retryConnect,
    openHostSettings,
  }
}
