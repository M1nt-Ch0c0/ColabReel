import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { AgentSettings, AgentSettingsPatch } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import type { AgentTab } from './agentTypes'

export const shouldAdvanceHostHealth = (connected: boolean, startedWatermark: number, currentWatermark: number) =>
  connected && startedWatermark >= currentWatermark

export function useAgentHost(open: boolean, tab: AgentTab) {
  const dsh = useStore(s => s.dsh)
  const dshStatusError = useStore(s => s.dshStatusError)
  const setDshStatus = useStore(s => s.setDshStatus)
  const openSheet = useStore(s => s.openSheet)
  const toast = useStore(s => s.toast)

  const [agentSettings, setAgentSettings] = useState<AgentSettings | null>(null)
  const [settingsError, setSettingsError] = useState(false)
  const [loadingSettings, setLoadingSettings] = useState(false)
  const [savingSettings, setSavingSettings] = useState(false)
  const [retryingConnect, setRetryingConnect] = useState(false)

  const initialHealthy = dsh?.connected ? 1 : 0
  const [hostHealthySeq, setHostHealthySeq] = useState(initialHealthy)
  const [hostDisconnectWatermark, setHostDisconnectWatermark] = useState(initialHealthy)
  const watermarkRef = useRef(initialHealthy)
  const probeSeqRef = useRef(0)
  const prevConnectedRef = useRef(!!dsh?.connected)

  // Separate read and mutation generations so tab-switch GETs can never discard or overwrite a PATCH.
  const getSeqRef = useRef(0)
  const patchSeqRef = useRef(0)
  const inFlightGetsRef = useRef(0)
  const mountedRef = useRef(true)
  const agentSettingsRef = useRef<AgentSettings | null>(agentSettings)
  agentSettingsRef.current = agentSettings

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const markHealthy = useCallback((targetSeq?: number) => {
    const nextSeq = Math.max(watermarkRef.current, targetSeq ?? watermarkRef.current, 1)
    if (nextSeq > watermarkRef.current) {
      watermarkRef.current = nextSeq
      setHostDisconnectWatermark(nextSeq)
    }
    setHostHealthySeq(prev => (prev >= nextSeq ? prev : nextSeq))
  }, [])

  const probeHost = useCallback(async (): Promise<boolean> => {
    const startedWatermark = watermarkRef.current
    const reqSeq = ++probeSeqRef.current
    try {
      const status = await api.wf.dsh()
      if (!mountedRef.current || reqSeq !== probeSeqRef.current) return false
      setDshStatus(status)
      if (shouldAdvanceHostHealth(!!status.connected, startedWatermark, watermarkRef.current)) {
        markHealthy(startedWatermark)
        return true
      }
    } catch { /* transient probe failure; caller retries */ }
    return false
  }, [markHealthy, setDshStatus])

  useEffect(() => {
    const nowConnected = !!dsh?.connected
    if (nowConnected && !prevConnectedRef.current) {
      if (hostHealthySeq >= watermarkRef.current) markHealthy()
      else void probeHost()
    }
    prevConnectedRef.current = nowConnected
  }, [dsh?.connected, hostHealthySeq, markHealthy, probeHost])

  const loadSettings = useCallback(async () => {
    const getSeq = ++getSeqRef.current
    const patchEpoch = patchSeqRef.current
    inFlightGetsRef.current++
    setLoadingSettings(prev => prev || !agentSettingsRef.current)
    try {
      const res = await api.wf.agentSettings()
      if (!mountedRef.current) return
      if (getSeq === getSeqRef.current && patchEpoch === patchSeqRef.current) {
        setAgentSettings(res)
        setSettingsError(false)
      }
    } catch {
      if (mountedRef.current && getSeq === getSeqRef.current && patchEpoch === patchSeqRef.current) {
        setSettingsError(true)
      }
    } finally {
      inFlightGetsRef.current = Math.max(0, inFlightGetsRef.current - 1)
      if (mountedRef.current && inFlightGetsRef.current === 0) setLoadingSettings(false)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void loadSettings()
  }, [open, tab, loadSettings])

  // Poll host health while panel is open and uninitialized, offline, or awaiting post-disconnect probe: 4s x 3, then 15s.
  useEffect(() => {
    if (!open) return
    const needsInitial = dsh === null
    if (!needsInitial && dsh.connected && hostHealthySeq >= hostDisconnectWatermark) return
    let alive = true, attempts = 0, timer = 0
    const step = async () => {
      const ok = await probeHost()
      if (!alive || ok) return
      timer = window.setTimeout(() => void step(), attempts++ < 3 ? 4000 : 15000)
    }
    if (needsInitial) void step()
    else timer = window.setTimeout(() => void step(), attempts++ < 3 ? 4000 : 15000)
    return () => { alive = false; clearTimeout(timer) }
  }, [open, dsh?.connected, dsh === null, hostHealthySeq, hostDisconnectWatermark, probeHost])

  const notifyHostDisconnected = useCallback((): number => {
    const requiredSeq = watermarkRef.current + 1
    watermarkRef.current = requiredSeq
    setHostDisconnectWatermark(requiredSeq)
    void probeHost()
    return requiredSeq
  }, [probeHost])

  const updateAgentSettings = useCallback(async (patch: AgentSettingsPatch) => {
    const patchSeq = ++patchSeqRef.current
    ++getSeqRef.current
    setSavingSettings(true)
    try {
      const next = await api.wf.updateAgentSettings(patch)
      if (mountedRef.current && patchSeq === patchSeqRef.current) {
        ++getSeqRef.current
        setAgentSettings(next)
        setSettingsError(false)
      }
    } catch {
      toast(C.settings.autoConfirm.saveFailed, 'err')
    } finally {
      if (mountedRef.current && patchSeq === patchSeqRef.current) setSavingSettings(false)
    }
  }, [toast])

  const retryConnect = useCallback(async () => {
    setRetryingConnect(true)
    try {
      await Promise.all([probeHost(), loadSettings()])
    } finally {
      if (mountedRef.current) setRetryingConnect(false)
    }
  }, [loadSettings, probeHost])

  const openHostSettings = useCallback(() => {
    openSheet('settings', { focus: 'host' })
  }, [openSheet])

  return {
    dsh,
    connected: !!dsh?.connected,
    hostHealthySeq,
    hostDisconnectWatermark,
    notifyHostDisconnected,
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
