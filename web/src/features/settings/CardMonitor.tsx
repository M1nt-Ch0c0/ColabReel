import { ArrowLeft } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { ColabSession, ResourceReport } from '../../api/types'
import './card-monitor.css'

const POLL_MS = 5000
const monitorUrl = (endpoint: string) => `#monitor=${encodeURIComponent(endpoint)}`
type Reading = NonNullable<ResourceReport['reading']>

export function CardMonitorLink({ session }: { session?: ColabSession }) {
  const label = session ? '监控（新标签页）' : '卡状态监控（新标签页）'
  return <a href={session ? monitorUrl(session.endpoint) : '#monitor'} target="_blank" rel="noopener noreferrer"
    className={session ? 'btn sm' : undefined} aria-label={session ? `${label} · ${session.gpu} ${session.endpoint}` : undefined}>
    {label}
  </a>
}

function useResources(initialEndpoint: string | null) {
  const [report, setReport] = useState<ResourceReport | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let endpoint = initialEndpoint
    let controller: AbortController | null = null
    let timer: number
    let nextPoll = 0
    let disposed = false

    function schedule() {
      window.clearTimeout(timer)
      if (!disposed && !document.hidden && !controller) {
        timer = window.setTimeout(poll, Math.max(0, nextPoll - performance.now()))
      }
    }
    async function poll() {
      if (disposed || document.hidden || controller) return
      const request = new AbortController()
      controller = request
      nextPoll = performance.now() + POLL_MS
      try {
        const data = await api.colab.resources(endpoint, request.signal)
        if (request.signal.aborted) return
        if (!endpoint && data.endpoint && data.state === 'held') {
          // Keep this card selected if it disappears while the page is open.
          endpoint = data.endpoint
          history.replaceState(history.state, '', monitorUrl(endpoint))
        }
        setReport(data)
        setError('')
      } catch (err) {
        if (!request.signal.aborted) {
          setReport(null)
          setError(err instanceof Error ? err.message : '无法连接工作台')
        }
      } finally {
        if (controller === request) {
          controller = null
          nextPoll = performance.now() + POLL_MS
          schedule()
        }
      }
    }
    function suspend() {
      window.clearTimeout(timer)
      controller?.abort()
      controller = null
    }
    const visibility = () => {
      if (document.hidden) suspend()
      else schedule()
    }
    schedule()
    document.addEventListener('visibilitychange', visibility)
    window.addEventListener('pagehide', suspend)
    window.addEventListener('pageshow', schedule)
    return () => {
      disposed = true
      suspend()
      document.removeEventListener('visibilitychange', visibility)
      window.removeEventListener('pagehide', suspend)
      window.removeEventListener('pageshow', schedule)
    }
  }, [initialEndpoint])
  return { report, error }
}

const kernelLabels: Record<Reading['kernel'], string> = {
  not_started: '已持有 · 尚未启动内核', idle: '内核空闲', busy: '内核运行中', starting: '内核启动中', unknown: '内核状态未知',
}
const stageLabels: Record<string, string> = {
  provisioning: '正在准备任务', uploading: '正在上传任务', generating: '正在生成', downloading: '正在取回结果',
}
const stateLabels: Record<Exclude<ResourceReport['state'], 'held'>, string> = {
  empty: '当前没有持有的实例', released: '该实例已不在持有列表中，可能已释放。',
  not_connected: '请先在工作台设置中连接 Google Colab。',
  inventory_unavailable: '暂时无法读取持有列表。请在设置中检查 Colab 授权和出口线路，页面会自动重试。',
}
const readingErrors: Record<Exclude<Reading['status'], 'online'>, string> = {
  unreachable: '实例暂时失联，稍后自动重试。',
  metrics_unavailable: '实例资源指标暂不可用，稍后自动重试。',
  access_denied: 'Colab 未授权读取此实例的资源，稍后重新核对访问凭据。',
}
const number = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2 })

function capacity(bytes: number | null) {
  if (bytes === null) return '暂无数据'
  const gib = bytes / 2 ** 30
  return bytes > 0 && gib < 0.01 ? '< 0.01 GiB' : `${number.format(gib)} GiB`
}

function Metric({ label, value, percent }: { label: string; value: string; percent: number | null }) {
  return <div className="resource-metric">
    <dt>{label}</dt>
    <dd>
      <span>{value}</span>
      {percent !== null && <div className="resource-track" aria-hidden="true"><i style={{ width: `${percent}%` }} /></div>}
    </dd>
  </div>
}

function Memory({ label, used, total }: { label: string; used: number | null; total: number | null }) {
  return <Metric label={label} value={used === null && total === null ? '暂无数据' : `${capacity(used)} / ${capacity(total)}`}
    percent={used !== null && total ? 100 * used / total : null} />
}

function Metrics({ reading }: { reading: Reading }) {
  const devices = reading.gpus.length ? reading.gpus : [null]
  return <>
    {devices.map((gpu, i) => <section className="resource-group" key={i}>
      <h3>{gpu?.name || (devices.length > 1 ? `GPU ${i + 1}` : 'GPU')}</h3>
      <dl>
        <Metric label="GPU 利用率" value={gpu?.utilization_percent == null ? '暂无数据' : `${number.format(gpu.utilization_percent)}%`}
          percent={gpu?.utilization_percent ?? null} />
        <Memory label="显存 · 已用 / 总量" used={gpu?.used_bytes ?? null} total={gpu?.total_bytes ?? null} />
      </dl>
    </section>)}
    <section className="resource-group">
      <h3>远端主机</h3>
      <dl><Memory label="内存 · 已用 / 总量" used={reading.ram_used_bytes} total={reading.ram_total_bytes} /></dl>
    </section>
  </>
}

export function CardMonitor({ endpoint }: { endpoint: string | null }) {
  const { report, error } = useResources(endpoint)
  const reading = report?.reading
  const card = report?.instances.find(i => i.endpoint === report.endpoint)
  const stage = report?.job_stage && stageLabels[report.job_stage]
  const selected = report?.endpoint || endpoint
  useEffect(() => {
    const previous = document.title
    document.title = selected ? `${selected} · 卡状态监控 · ColabReel` : '卡状态监控 · ColabReel'
    return () => { document.title = previous }
  }, [selected])
  return <main className="card-monitor">
    <div className="monitor-content">
      <header className="monitor-header">
        <a href="#" className="monitor-back"><ArrowLeft size={15} />返回工作台</a>
        <h1>卡状态监控</h1>
        {__MOCK__ && <span className="tag">模拟数据</span>}
      </header>
      {report && report.instances.length > 0 && <label className="monitor-select">
        <span>持有实例</span>
        <select value={selected ?? ''} onChange={e => location.assign(monitorUrl(e.target.value))}>
          {!card && <option value={selected ?? ''} disabled>选择持有的实例</option>}
          {report.instances.map(i => <option key={i.endpoint} value={i.endpoint}>{i.gpu} · {i.endpoint}</option>)}
        </select>
      </label>}
      {!reading ? <div className="monitor-notice" role="status">
        <strong>{error ? '无法读取监控数据' : !report || report.state === 'held' ? '正在读取实例…' : stateLabels[report.state]}</strong>
        {error && <p>{error} · 稍后自动重试</p>}
        {selected && <p className="mono">{selected}</p>}
      </div> : <article className="monitor-panel">
        <header>
          <div className="monitor-title"><h2>{card?.gpu}</h2><span>{card?.shape}</span></div>
          <span role="status" className="monitor-activity">{stage || kernelLabels[reading.kernel]}</span>
        </header>
        {reading.status !== 'online' && <p className="warnbox" role="status">
          {readingErrors[reading.status]}
        </p>}
        <Metrics reading={reading} />
        <footer>
          <span>最近采样　{reading.sampled_at == null ? '暂无' : <time dateTime={new Date(reading.sampled_at * 1000).toISOString()}>
            {new Date(reading.sampled_at * 1000).toLocaleString('zh-CN', { hour12: false })}</time>}</span>
          <span>每 5 秒刷新</span>
        </footer>
      </article>}
    </div>
  </main>
}
