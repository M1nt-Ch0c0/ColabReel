import { useState } from 'react'
import { Activity } from 'lucide-react'
import { api } from '../api/client'
import type { ColabSession } from '../api/types'
import { cx } from '../lib/util'
import { useStore } from '../store/store'
import { useConfirm } from './Overlay'

export function HeldSession({ session, selected, onSelect }: {
  session: ColabSession; selected?: boolean; onSelect?: () => void
}) {
  const st = useStore(s => s.status)
  const refresh = useStore(s => s.refresh)
  const toast = useStore(s => s.toast)
  const ask = useConfirm(s => s.ask)
  const selectMonitor = useStore(s => s.setMonitorEndpoint)
  const closeSheet = useStore(s => s.closeSheet)
  const [pending, setPending] = useState(false)
  const { endpoint, gpu, shape, name } = session
  const job = st?.running.find(j => j.runtime_endpoint === endpoint)
  const queued = st?.queue.find(j => j.runtime_endpoint === endpoint)
  const connecting = st?.phase === 'starting' && (!st.current || st.running.some(j => !j.runtime_endpoint))
  const releasing = pending || st?.releasing_endpoints.includes(endpoint) || st?.phase === 'stopping'
  const ownership = st?.managed_endpoints?.includes(endpoint)
    ? st.idle_minutes ? '按空闲设置释放' : '一直持有'
    : '需手动释放'
  const state = releasing ? '释放中' : job ? `运行中 · ${job.id}` : queued ? `已排队 · ${queued.id}` : connecting ? '正在连接算力' : '空闲'
  const release = async () => {
    if (!await ask({ title: `释放 ${endpoint}？`, body: '此实例将关闭，已加载的模型会从显存中移除。', ok: '释放此卡', danger: true })) return
    setPending(true)
    try {
      const result = await api.releaseEndpoint(endpoint)
      const { draft, patchDraft } = useStore.getState()
      if (draft.runtimeEndpoint === endpoint) patchDraft({ runtimeEndpoint: undefined })
      toast(result.released ? '已释放此卡' : '此卡已释放', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '释放失败', 'err') }
    finally { await refresh(); setPending(false) }
  }
  const details = <span className="gpu-main">
    <b>{gpu} <span className="dim">{shape}</span></b>
    <small title={name}>{name} · {ownership}</small>
    <small className="sess-endpoint">{endpoint}</small>
    <span className="sess-state">{state}</span>
  </span>
  return <div className="sess" data-endpoint={endpoint}>
    {onSelect ? <button className={cx('gpu-item', selected && 'on')} aria-pressed={selected} onClick={onSelect}>
      <span className={cx('radio', selected && 'on')} />{details}
    </button> : details}
    <button className="iconbtn sm" title="在顶栏监控" aria-label={`在顶栏监控 ${endpoint}`} onClick={() => {
      selectMonitor(endpoint); closeSheet()
    }}><Activity size={15} /></button>
    <button className="btn sm danger" aria-label={`释放 ${endpoint}`} disabled={!endpoint || releasing || !!job || !!queued || connecting}
      onClick={release}>释放</button>
  </div>
}
