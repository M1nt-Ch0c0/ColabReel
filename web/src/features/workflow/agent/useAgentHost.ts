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
  const [settingsError, setSettingsError] = useState(false)
  const [loadingSettings, setLoadingSettings] = useState(false)
  const [savingSettings, setSavingSettings] = useState(false)
  const [retryingConnect, setRetryingConnect] = useState(false)

  // Separate read and mutation generations so tab-switch GETs can never discard an in-flight PATCH.
  const getSeqRef = useRef(0)
  const patchSeqRef = useRef(0)
  const mountedRef = useRef(true)
  const agentSettingsRef = useRef<AgentSettings | null>(agentSettings)
  agentSettingsRef.current = agentSettings

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const loadSettings = useCallback(async () => {
    const getSeq = ++getSeqRef.current
    const patchEpoch = patchSeqRef.current
    setLoadingSettings(prev => prev || !agentSettingsRef.current)
    try {
      const res = await api.wf.agentSettings()
      if (!mountedRef.current) return
      // Never let a read started before a newer mutation overwrite the committed PATCH state.
      if (getSeq === getSeqRef.current && patchEpoch === patchSeqRef.current) {
        setAgentSettings(res)
        setSettingsError(false)
      }
    } catch {
      if (mountedRef.current && getSeq === getSeqRef.current && patchEpoch === patchSeqRef.current) {
        setSettingsError(true)
      }
    } finally {
      if (mountedRef.current && getSeq === getSeqRef.current) {
        setLoadingSettings(false)
      }
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void loadSettings()
  }, [open, tab, loadSettings])

  // Poll host connection status while panel is open and offline: 4s x 3, then 15s.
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
    const patchSeq = ++patchSeqRef.current
    setSavingSettings(true)
    try {
      const next = await api.wf.updateAgentSettings(patch)
      if (mountedRef.current && patchSeq === patchSeqRef.current) {
        setAgentSettings(next)
        setSettingsError(false)
      }
    } catch {
      toast(C.settings.autoConfirm.saveFailed, 'err')
    } finally {
      if (mountedRef.current && patchSeq === patchSeqRef.current) {
        setSavingSettings(false)
      }
    }
  }, [toast])

  const retryConnect = useCallback(async () => {
    setRetryingConnect(true)
    try {
      await Promise.all([loadDsh(), loadSettings()])
    } finally {
      if (mountedRef.current) setRetryingConnect(false)
    }
  }, [loadDsh, loadSettings])

  const openHostSettings = useCallback(() => {
    openSheet('settings', { focus: 'host' })
  }, [openSheet])

  return {
    dsh,
    connected: !!dsh?.connected,
    hostError: dshStatusError || undefined,
    agentSettings,
    settingsError,
    loadingSettings,
    savingSettings,
    retryingConnect,
    updateAgentSettings,
    retrySettings: loadSettings,
    retryConnect,
    openHostSettings,
  }
}
