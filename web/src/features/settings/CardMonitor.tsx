import { RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import { useStudioEvent, useStudioReset } from '../../api/events'
import type { ColabSession, ResourceReport } from '../../api/types'
import { now as serverNow } from '../../lib/util'
import { useStore } from '../../store/store'
import './card-monitor.css'

const POLL_MS = 5000
const SAMPLE_GAP_SECONDS = 15
const SSE_REFRESH_MIN_GAP_MS = 4000
const WINDOW_SECONDS = 120
const BUSY_TELEMETRY_GRACE_MS = 30_000
type Reading = NonNullable<ResourceReport['reading']>
type Sample = { at: number; gap: boolean; gpu: number | null; vram: number | null; ram: number | null }

export function nextLastOnline(
  prev: { reading: Reading; at: number } | null,
  reading: Reading,
  nowMs: number,
  serverNowSec: number = serverNow(),
): { reading: Reading; at: number } {
  if (prev && prev.reading.sampled_at === reading.sampled_at) {
    return { reading, at: prev.at }
  }
  const ageMs = reading.sampled_at != null ? Math.max(0, (serverNowSec - reading.sampled_at) * 1000) : 0
  return { reading, at: nowMs - ageMs }
}

function useResources(endpoint: string) {
  const [report, setReport] = useState<ResourceReport>()
  const [failed, setFailed] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [samples, setSamples] = useState<Sample[]>([])
  const [lastOnline, setLastOnline] = useState<{ reading: Reading; at: number } | null>(null)
  const [tickNow, setTickNow] = useState(() => Date.now())

  const controllerRef = useRef<AbortController | null>(null)
  const timerRef = useRef<number | undefined>(undefined)
  const disposedRef = useRef(false)
  const gapRef = useRef(false)
  const lastFetchAtRef = useRef(0)

  const clearPollTimer = useCallback(() => {
    if (timerRef.current !== undefined) {
      window.clearTimeout(timerRef.current)
      timerRef.current = undefined
    }
  }, [])

  const fetchOnce = useCallback(async (force = false) => {
    if (disposedRef.current || document.hidden) return
    const nowMs = Date.now()
    if (!force && nowMs - lastFetchAtRef.current < SSE_REFRESH_MIN_GAP_MS) return
    if (controllerRef.current) {
      if (!force) return
      controllerRef.current.abort()
      controllerRef.current = null
    }
    clearPollTimer()
    const request = new AbortController()
    controllerRef.current = request
    lastFetchAtRef.current = nowMs
    setRefreshing(true)
    try {
      const data = await api.colab.resources(endpoint, request.signal)
      if (request.signal.aborted || disposedRef.current) return
      const doneMs = Date.now()
      setTickNow(doneMs)
      setReport(data)
      setFailed(false)
      const reading = data.reading
      if (reading?.status === 'online' && reading.sampled_at != null) {
        setLastOnline(previous => nextLastOnline(previous, reading, doneMs))
        const current = {
          at: reading.sampled_at,
          gap: gapRef.current,
          gpu: gpuUsage(reading),
          vram: percent(vram(reading)),
          ram: percent(ram(reading)),
        }
        gapRef.current = false
        setSamples(previous => previous.at(-1)?.at === current.at ? previous : [
          ...previous.filter(s => s.at >= current.at - WINDOW_SECONDS && s.at < current.at),
          current,
        ])
      } else {
        if (data.state === 'released' || data.state === 'not_connected' || reading?.status === 'access_denied') {
          setLastOnline(null)
        }
        gapRef.current = true
      }
    } catch {
      if (!request.signal.aborted && !disposedRef.current) {
        gapRef.current = true
        setTickNow(Date.now())
        setFailed(true)
      }
    } finally {
      if (controllerRef.current === request) {
        controllerRef.current = null
        if (!disposedRef.current) {
          setRefreshing(false)
          if (!document.hidden) {
            timerRef.current = window.setTimeout(() => {
              timerRef.current = undefined
              void fetchOnce(true)
            }, POLL_MS)
          }
        }
      }
    }
  }, [clearPollTimer, endpoint])

  useEffect(() => {
    disposedRef.current = false
    gapRef.current = false
    lastFetchAtRef.current = 0
    setReport(undefined)
    setFailed(false)
    setSamples([])
    setLastOnline(null)
    void fetchOnce(true)
    const suspend = () => {
      clearPollTimer()
      controllerRef.current?.abort()
      controllerRef.current = null
      if (!disposedRef.current) setRefreshing(false)
    }
    const resume = () => {
      clearPollTimer()
      if (!document.hidden) {
        setReport(undefined)
        setFailed(false)
        void fetchOnce(true)
      }
    }
    const onVisibility = () => {
      if (document.hidden) suspend()
      else resume()
    }
    document.addEventListener('visibilitychange', onVisibility)
    window.addEventListener('pagehide', suspend)
    window.addEventListener('pageshow', resume)
    return () => {
      disposedRef.current = true
      clearPollTimer()
      controllerRef.current?.abort()
      controllerRef.current = null
      document.removeEventListener('visibilitychange', onVisibility)
      window.removeEventListener('pagehide', suspend)
      window.removeEventListener('pageshow', resume)
    }
  }, [clearPollTimer, endpoint, fetchOnce])

  useStudioEvent('studio', frame => {
    const snap = frame.data
    const stillHeld = snap.colab.sessions.some(item => item.endpoint === endpoint)
    if (!stillHeld) {
      clearPollTimer()
      controllerRef.current?.abort()
      controllerRef.current = null
      if (!disposedRef.current) setRefreshing(false)
      setLastOnline(null)
      setReport(prev => (prev ? { ...prev, state: snap.colab.authed ? 'released' : 'not_connected', reading: null } : prev))
      return
    }
    void fetchOnce(false)
  })

  useStudioReset(() => {
    void fetchOnce(true)
  })

  return { report, failed, refreshing, samples, lastOnline, tickNow, refresh: () => void fetchOnce(true) }
}

const kernelLabels: Record<Reading['kernel'], string> = {
  not_started: '尚未启动内核', idle: '内核空闲', busy: '内核运行中', starting: '内核启动中', unknown: '内核状态未知',
}
const stageLabels: Record<string, string> = {
  provisioning: '正在准备任务', uploading: '正在上传任务', generating: '正在生成', downloading: '正在取回结果',
}
const readingErrors: Record<Exclude<Reading['status'], 'online'>, string> = {
  unreachable: '实例失联', metrics_unavailable: '指标暂不可用', access_denied: '监控未获授权',
}
const number = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 1 })
const time = new Intl.DateTimeFormat('zh-CN', { timeStyle: 'medium', hour12: false })
const capacity = (bytes: number) => number.format(bytes / 2 ** 30)

function sum(values: (number | null)[]) {
  return values.length && values.every(v => v != null) ? values.reduce<number>((total, v) => total + (v ?? 0), 0) : null
}

function gpuUsage(reading: Reading) {
  const total = sum(reading.gpus.map(g => g.utilization_percent))
  return total == null ? null : total / reading.gpus.length
}

type Memory = { used: number | null; total: number | null }
const vram = (reading?: Reading): Memory => ({
  used: sum(reading?.gpus.map(g => g.used_bytes) ?? []), total: sum(reading?.gpus.map(g => g.total_bytes) ?? []),
})
const ram = (reading?: Reading): Memory => ({ used: reading?.ram_used_bytes ?? null, total: reading?.ram_total_bytes ?? null })

function percent({ used, total }: Memory) {
  return used != null && total ? 100 * used / total : null
}

function memoryText({ used, total }: Memory) {
  if (used == null && total == null) return '—'
  return `${used == null ? '—' : capacity(used)}${total == null ? '' : ' / ' + capacity(total)} GiB`
}

function HistoryLine({ samples, metric }: { samples: Sample[]; metric: 'gpu' | 'vram' | 'ram' }) {
  const latest = samples.at(-1)
  const span = latest ? Math.max(20, latest.at - samples[0].at) : WINDOW_SECONDS
  let path = ''
  let previous = -Infinity
  let point: [number, number] | undefined
  for (const sample of samples) {
    const value = sample[metric]
    if (value == null || !latest) {
      previous = -Infinity
      continue
    }
    const x = 98 - (latest.at - sample.at) * 96 / span
    const y = 22 - Math.max(0, Math.min(100, value)) * 20 / 100
    path += `${sample.gap || sample.at - previous > SAMPLE_GAP_SECONDS ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`
    previous = sample.at
    if (sample === latest) point = [x, y]
  }
  return <svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">
    <line className="resource-baseline" x1="2" x2="98" y1="22" y2="22" />
    <path d={path} fill="none" vectorEffect="non-scaling-stroke" />
    {point && <circle cx={point[0]} cy={point[1]} r="1.8" />}
  </svg>
}

export function deriveCardMonitorState(input: {
  report: ResourceReport | undefined
  failed: boolean
  lastOnline: { reading: Reading; at: number } | null
  tickNow: number
  liveJobStage: string | null | undefined
  statusError?: string
}): { current: Reading | undefined; activity: string; effectiveJobStage: string | null } {
  const { report, failed, lastOnline, tickNow, liveJobStage, statusError } = input
  const useLiveStatus = liveJobStage !== undefined && !statusError
  const effectiveJobStage = useLiveStatus ? liveJobStage : (report?.job_stage ?? null)
  const reading = failed ? undefined : report?.reading ?? undefined
  const transientMiss = reading?.status === 'metrics_unavailable' || reading?.status === 'unreachable'
  const busyHint = reading?.kernel === 'busy' || !!effectiveJobStage
    || (reading?.status === 'unreachable' && lastOnline?.reading.kernel === 'busy')
  const busyMiss = report?.state === 'held' && transientMiss && busyHint
  const heldFresh = lastOnline != null && tickNow - lastOnline.at <= BUSY_TELEMETRY_GRACE_MS
    && (busyMiss || (failed && report?.state === 'held'))
  const current = reading?.status === 'online' ? reading : heldFresh ? lastOnline.reading : undefined
  const fallbackKernel: Reading['kernel'] = reading?.kernel && reading.kernel !== 'unknown'
    ? reading.kernel
    : (lastOnline?.reading.kernel && lastOnline.reading.kernel !== 'unknown' ? lastOnline.reading.kernel : 'busy')
  const activity = heldFresh
    ? ((effectiveJobStage && stageLabels[effectiveJobStage]) || kernelLabels[fallbackKernel])
    : failed ? '采样连接中断'
    : report?.state === 'released' ? '实例已释放'
    : report?.state === 'inventory_unavailable' ? '暂无法确认实例'
    : report?.state === 'not_connected' ? 'Colab 未连接'
    : reading && reading.status !== 'online' ? readingErrors[reading.status]
    : (effectiveJobStage && stageLabels[effectiveJobStage]) || (reading ? kernelLabels[reading.kernel] : '正在读取')
  return { current, activity, effectiveJobStage }
}

export function CardMonitor({ session, sessions, select }: {
  session: ColabSession; sessions: ColabSession[]; select: (endpoint: string) => void
}) {
  const { report, failed, refreshing, samples, lastOnline, tickNow, refresh } = useResources(session.endpoint)
  const liveJobStage = useStore(s => {
    const st = s.status
    if (!st) return undefined
    const match = st.running?.find(j => j.runtime_endpoint === session.endpoint && j.status === 'running')
      ?? (st.current?.runtime_endpoint === session.endpoint && st.current.status === 'running' ? st.current : undefined)
    return match?.stage ?? null
  })
  const statusError = useStore(s => s.statusError)
  const { current, activity } = deriveCardMonitorState({
    report, failed, lastOnline, tickNow, liveJobStage, statusError,
  })
  const utilization = current ? gpuUsage(current) : null
  const updated = current?.sampled_at == null ? undefined : time.format(current.sampled_at * 1000)
  const metrics = [
    { id: 'gpu', label: 'GPU', name: 'GPU 利用率（多设备取平均）', value: utilization != null ? `${number.format(utilization)}%` : '—' },
    { id: 'vram', label: '显存', name: '显存 · 已用 / 总量', value: memoryText(vram(current)) },
    { id: 'ram', label: '内存', name: '内存 · 已用 / 总量', value: memoryText(ram(current)) },
  ] as const
  return <section className="topbar-resources" aria-label="算力监控" data-stale={!current || undefined}>
    <div className="resource-card" title={session.endpoint}>
      {sessions.length > 1 ? <select aria-label="监控实例" value={session.endpoint} onChange={event => select(event.target.value)}>
        {sessions.map((item, index) => <option key={item.endpoint} value={item.endpoint} title={item.endpoint}>{index + 1} · {item.gpu}</option>)}
      </select> : <b>{session.gpu}</b>}
      <span className="resource-activity" role="status" title={updated ? `${activity} · 采样于 ${updated}` : activity}>{activity}</span>
      <button type="button" className="iconbtn sm" aria-label="刷新算力监控" disabled={refreshing} onClick={refresh}>
        <RefreshCw size={12} />
      </button>
    </div>
    <dl className="resource-metrics" aria-label="最近 2 分钟资源变化">
      {metrics.map(({ id, label, name, value }) => <div className={`resource-metric resource-${id}`} key={id} title={name}>
        <dt>{label}</dt>
        <dd>{value}</dd>
        <HistoryLine samples={samples} metric={id} />
      </div>)}
    </dl>
  </section>
}
