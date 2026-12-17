// 设置抽屉：Colab 账号、抢卡、出口代理、空闲释放、助手端连接、HF Token、存储与外观。
import { ArrowDown, ArrowUp, Blocks, Check, Copy, Cpu, ExternalLink, HardDrive, KeyRound, LogOut, Palette, Power, RefreshCw, RotateCw, Settings as Gear, Timer, Zap } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import type { DshStatus } from '../../api/types'
import { LS_KEYS, ago, cx, fmtBytes, lsSet } from '../../lib/util'
import { grabOptions, isGrabbing, useStore } from '../../store/store'
import { NumericInput } from '../../ui/NumericInput'
import { Drawer, Seg, Toggle, useConfirm } from '../../ui/Overlay'
import { HeldSession } from '../../ui/HeldSession'
import { ProxyBox } from './ProxyBox'
import './settings.css'

const IDLE = [0, 5, 10, 20, 30, 60]

const sections = [
  { id: 'account', label: '账号', content: <><ColabAccount /><HfBox /></> },
  { id: 'compute', label: '算力', content: <><GrabBox /><IdleBox /></> },
  { id: 'network', label: '网络', content: <ProxyBox /> },
  { id: 'host', label: '助手', content: <DshBox /> },
  { id: 'general', label: '通用', content: <><AppearanceBox /><StorageBox /></> },
]

export function SettingsSheet() {
  const close = useStore(s => s.closeSheet)
  const focus = useStore(s => s.sheetArgs.focus)
  const hasStatus = useStore(s => !!s.status)
  const body = useRef<HTMLDivElement>(null)
  const jumpPosition = useRef(-1)
  const [active, setActive] = useState('account')

  const jump = (id: string) => {
    const list = body.current
    if (!list) return
    const group = list.querySelector<HTMLElement>(`#settings-${id}`)
    if (!group) return
    list.scrollTop = group.offsetTop
    // 高屏下「助手」与「通用」可能同时到达滚动底部，保留用户选中的目录项。
    jumpPosition.current = list.scrollTop
    group.focus({ preventScroll: true })
    setActive(id)
  }
  useLayoutEffect(() => {
    if (focus === 'host' || focus === 'llm') jump('host')
    if (focus === 'compute' && hasStatus) jump('compute')
  }, [focus, hasStatus])

  const trackSection = (list: HTMLDivElement) => {
    if (list.scrollTop === jumpPosition.current) return
    jumpPosition.current = -1
    const bottom = list.scrollTop + list.clientHeight >= list.scrollHeight - 1
    const current = sections.findLast(({ id }) => {
      const section = list.querySelector<HTMLElement>(`#settings-${id}`)
      return section && section.offsetTop <= list.scrollTop + 2
    })
    setActive(bottom ? 'general' : current?.id ?? 'account')
  }
  return (
    <Drawer title="设置" icon={<Gear size={16} />} onClose={close}>
      <nav className="settings-nav" aria-label="设置目录">
        {sections.map(({ id, label }) => (
          <button key={id} aria-controls={`settings-${id}`} aria-current={id === active ? 'location' : undefined}
            onClick={() => jump(id)}>{label}</button>
        ))}
      </nav>
      <div ref={body} className="settings-scroll" onScroll={e => trackSection(e.currentTarget)}>
        {sections.map(({ id, label, content }) => (
          <div key={id} id={`settings-${id}`} className="settings-group" role="group" aria-label={label} tabIndex={-1}>
            {content}
          </div>
        ))}
      </div>
    </Drawer>
  )
}

function ColabAccount() {
  const c = useStore(s => s.status?.colab)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const patchDraft = useStore(s => s.patchDraft)
  const ask = useConfirm(s => s.ask)
  const [url, setUrl] = useState(''); const [code, setCode] = useState(''); const [busy, setBusy] = useState(false)
  const [starting, setStarting] = useState(false); const [loggingOut, setLoggingOut] = useState(false); const [err, setErr] = useState('')
  if (!c) return null
  const start = async () => {
    if (starting || busy) return
    setErr(''); setStarting(true)
    try { const r = await api.colab.authStart(); setUrl(r.auth_url); setCode(''); window.open(r.auth_url, '_blank', 'noopener') }
    catch (e) { const msg = e instanceof Error ? e.message : '无法开始授权'; setErr(msg); toast(msg, 'err') }
    finally { setStarting(false) }
  }
  const complete = async () => {
    if (busy || !code.trim()) return
    setErr(''); setBusy(true)
    try { await api.colab.authComplete(code.trim()); setUrl(''); setCode(''); setErr(''); toast('Colab 已连接', 'ok'); await refresh() }
    catch (e) { const msg = e instanceof Error ? e.message : '授权失败'; setErr(msg); toast(msg, 'err') }
    finally { setBusy(false) }
  }
  const logout = async () => {
    if (loggingOut) return
    if (!(await ask({ title: '断开 Google Colab？', body: '会清除本机保存的授权。正在运行的实例不会被释放。', ok: '断开', danger: true }))) return
    setLoggingOut(true)
    try {
      await api.colab.logout()
      patchDraft({ runtimeEndpoint: undefined })
      await refresh()
    }
    catch (e) { toast(e instanceof Error ? e.message : '断开 Colab 失败', 'err') }
    finally { setLoggingOut(false) }
  }
  return (
    <section className="sect" aria-label="Google Colab">
      <div className="row between">
        <h4><Zap size={16} />Google Colab</h4>
        {c.authed && <button className="btn sm ghost" disabled={loggingOut} onClick={() => void logout()}><LogOut size={13} />断开</button>}
      </div>
      {c.authed ? (
        <>
          <div className="kv">
            <span>账号</span><span>{c.email || '已授权'}</span>
            <span>余额</span><span className="tabular">{c.balance == null ? '—' : `${Number(c.balance).toFixed(1)} CU`}</span>
            <span>消耗</span><span className="tabular">{!c.ok || c.rate_per_hour == null ? '待确认' : c.rate_per_hour ? `${Number(c.rate_per_hour).toFixed(1)} CU / 小时` : '当前不计费'}</span>
          </div>
          {c.error && <div className="warnbox">{c.error}</div>}
        </>
      ) : (
        <>
          <p className="help">连接后即可申请 GPU。在新窗口完成授权，再回到这里粘贴授权码。如果需要代理，先到「网络」添加出口线路。</p>
          {!url ? <button className="btn primary" disabled={starting} onClick={() => void start()}>{starting ? '正在生成…' : '连接 Google 账号'}</button> : (
            <>
              <div className="row">
                <input type="text" value={code} aria-label="Google 授权码" placeholder="粘贴授权码" onChange={e => { setCode(e.target.value); if (err) setErr('') }} />
                <button className="btn primary" disabled={!code.trim() || busy} onClick={() => void complete()}>{busy ? '验证中…' : '完成'}</button>
              </div>
              <div className="row wrap">
                <a className="btn sm ghost" href={url} target="_blank" rel="noopener noreferrer">打开授权页<ExternalLink size={13} /></a>
                <button className="btn sm ghost" disabled={starting || busy} onClick={() => void start()}>重新获取链接</button>
              </div>
            </>
          )}
          {err && <div className="warnbox" role="alert">{err}</div>}
        </>
      )}
    </section>
  )
}

function GrabBox() {
  const st = useStore(s => s.status)
  const cfg = useStore(s => s.cfg)
  const savedPool = useStore(s => s.grabPool)
  const setPool = useStore(s => s.setGrabPool)
  const rounds = useStore(s => s.pollRounds)
  const allPx = useStore(s => s.pollAllProxies)
  const [submitting, setSubmitting] = useState(false)
  const [canceling, setCanceling] = useState(false)
  const [releasing, setReleasing] = useState(false)
  const open = useStore(s => s.openSheet)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const patchDraft = useStore(s => s.patchDraft)
  const ask = useConfirm(s => s.ask)
  if (!st || !cfg) return null
  const c = st.colab
  const lim = cfg.limits
  const grabbing = submitting || isGrabbing(st)
  const progress = st.phase === 'starting' ? st.grab
    : c.grabbing ? { gpu: c.grab_gpu || '', round: c.grab_round || 0, rounds: c.grab_rounds || 0, route: c.grab_route || '' }
    : null
  const failed = !submitting && st.phase === 'error' && st.grab
  const waiting = st.queue.filter(job => job.stage === 'waiting_for_gpu').length
  const selectedGpus = cfg.gpus.filter(g => savedPool.includes(g.id))
    .sort((a, b) => savedPool.indexOf(a.id) - savedPool.indexOf(b.id))
  const pool = selectedGpus.map(g => g.id)
  const orderedGpus = [...selectedGpus, ...cfg.gpus.filter(g => !pool.includes(g.id))]
  const toggle = (id: string) => setPool(pool.includes(id) ? pool.filter(x => x !== id) : [...pool, id])
  const move = (from: number, to: number) => {
    const next = [...pool]
    next[from] = pool[to]
    next[to] = pool[from]
    setPool(next)
  }
  const grab = async () => {
    if (submitting) return
    setSubmitting(true)
    try {
      await api.colab.grab(grabOptions(useStore.getState()))
      await refresh()
    }
    catch (e) { toast(e instanceof Error ? e.message : '抢卡失败', 'err') }
    finally { setSubmitting(false) }
  }
  const stopGrab = async () => {
    if (canceling) return
    setCanceling(true)
    try { await api.colab.cancelGrab(); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '停止抢卡失败', 'err') }
    finally { setCanceling(false) }
  }
  const release = async () => {
    if (releasing) return
    if (!(await ask({ title: '释放全部算力？', body: '会停止所有运行中的任务、清空队列并关闭所有 Colab 实例。', ok: '释放', danger: true }))) return
    setReleasing(true)
    try {
      await api.release()
      patchDraft({ runtimeEndpoint: undefined })
      toast('正在释放', 'ok')
      await refresh()
    }
    catch (e) { toast(e instanceof Error ? e.message : '释放失败', 'err') }
    finally { setReleasing(false) }
  }
  return (
    <section className="sect" aria-label="算力">
      <h4><Cpu size={16} />算力</h4>
      {c.sessions.length > 0 ? (
        <div className="sess-list">{c.sessions.map(s => (
          <HeldSession key={s.endpoint} session={s} />
        ))}</div>
      ) : !grabbing && <p className="help">{!c.authed ? '请先在「账号」连接 Google Colab。' : !c.ok ? '暂时无法确认持有的实例。' : c.refreshing || c.checked_at === 0 ? '正在查询持有的实例…' : '当前没有运行中的实例。'}</p>}
      {waiting > 0 && <p className="help">{waiting} 个任务等待算力，抢到后自动执行。</p>}
      {grabbing && <div className="grab-feedback" role="status">
        <div><b>{progress?.gpu ? `正在申请 ${progress.gpu}` : '正在申请算力'}</b>
          <span>{progress?.round ? `第 ${progress.round}/${progress.rounds} 轮${progress.route ? ' · ' + progress.route : ''}` : c.sessions.length > 0 ? '正在连接 Google Colab 申请新实例…' : '正在查询可复用的实例…'}</span></div>
        <button className="btn sm ghost" onClick={() => open('logs')}>查看日志</button>
      </div>}
      {failed && <div className="grab-feedback failed" role="alert">
        <div><b>{failed.gpu} 申请失败</b>
          {failed.round > 0 && <span>最后尝试 · 第 {failed.round}/{failed.rounds} 轮{failed.route && ' · ' + failed.route}</span>}
          <span>{st.error}</span></div>
        <button className="btn sm ghost" onClick={() => open('logs')}>查看日志</button>
      </div>}
      <div className="row between grab-heading">
        <b>抢卡顺序</b><span className="dim">{pool.length ? `已选 ${pool.length} 种` : '请至少选择一种 GPU'}</span>
      </div>
      <div className="grab-list">
        {orderedGpus.map((g, index) => {
          const on = index < pool.length
          const h = c.gpu_health[g.id]
          const eligible = !c.eligible_gpus.length || c.eligible_gpus.includes(g.id)
          return (
            <div key={g.id} className={cx('grab-row', on && 'on', !eligible && 'off')}>
              <button className="grab-choice" disabled={grabbing || (!eligible && !on)} onClick={() => toggle(g.id)}
                aria-label={`选择 ${g.label}`} aria-pressed={on} aria-describedby={`grab-info-${g.id}`}>
                <span className="grab-index tabular" aria-hidden="true">{on && <span className="ord">{index + 1}</span>}</span>
                <span className="gpu-main" id={`grab-info-${g.id}`}>
                  <b>{g.label}</b><small>{g.hint}</small>
                  {on && <span className="sr-only">第 {index + 1} 顺位</span>}
                  {h && <span className={cx('tag', h.status === 'ok' ? 'ok' : 'warn')} title={`上次分配 · ${ago(h.at)}`}>{h.status === 'ok' ? '上次可用' : h.code === 503 ? '暂无库存' : h.code === 502 || h.code === 504 ? '连接异常' : '分配失败'}</span>}
                  {!eligible && <span className="tag">账号不可用</span>}
                </span>
              </button>
              {on && <span className="ord-btns" role="group" aria-label={g.label}>
                <button disabled={grabbing || index === 0} onClick={() => move(index, index - 1)} aria-label="上移"><ArrowUp size={15} /></button>
                <button disabled={grabbing || index === pool.length - 1} onClick={() => move(index, index + 1)} aria-label="下移"><ArrowDown size={15} /></button>
              </span>}
            </div>
          )
        })}
      </div>
      <p className="help">按顺序申请，抢到第一张即停。顺序保存在当前浏览器。</p>
      {c.sessions.length > 0 && <p className="help">当前已持有 {c.sessions.length} 台实例；追加抢卡会保留现有运行中 GPU（不会自动释放），多卡并持会同时计费。若达 Colab 并发上限，请先手动释放不需要的实例。</p>}
      <div className="row between wrap">
        <div className="row">
          <span>轮询</span>
          <NumericInput
            className="inl"
            integer
            aria-label="抢卡轮数"
            disabled={grabbing}
            min={lim.poll_rounds_min}
            max={lim.poll_rounds_max}
            value={rounds}
            preserveOnEmpty
            onCommit={v => {
              if (v === undefined) return
              lsSet(LS_KEYS.rounds, v)
              useStore.setState({ pollRounds: v })
            }}
          />
          <span>轮</span>
        </div>
        <Toggle on={allPx} disabled={grabbing} onChange={v => { lsSet(LS_KEYS.pollpx, v); useStore.setState({ pollAllProxies: v }) }}>每轮换遍所有出口</Toggle>
      </div>
      <div className="row wrap">
        <button className="btn primary grow-btn" disabled={!c.authed || !pool.length || grabbing || !!st.current} onClick={() => void grab()}>{grabbing ? <><span className="spinner" />正在抢卡</> : waiting ? '继续抢卡' : c.sessions.length > 0 ? '追加抢卡' : '开始抢卡'}</button>
        {progress && <button className="btn" disabled={canceling} onClick={() => void stopGrab()}>停止抢卡</button>}
        <button className="btn danger" disabled={releasing || (!c.any_running && st.phase !== 'starting')} onClick={() => void release()}><Power size={14} />释放全部</button>
      </div>
    </section>
  )
}

function IdleBox() {
  const st = useStore(s => s.status)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const [busy, setBusy] = useState(false)
  if (!st) return null
  const set = async (m: number) => {
    if (busy) return
    setBusy(true)
    try { await api.setIdle(m); toast(m ? `空闲 ${m} 分钟后释放` : '已设为一直持有', 'ok'); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '设置失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <section className="sect">
      <h4><Timer size={16} />空闲释放</h4>
      <div className="idle-times">{IDLE.map(m => <button key={m} disabled={busy} className={cx('chip', st.idle_minutes === m && 'on')} aria-pressed={st.idle_minutes === m} aria-describedby={m === 0 ? 'idle-billing' : undefined} onClick={() => void set(m)}>{m ? `${m} 分钟` : '一直持有'}</button>)}</div>
      <p className="help" id="idle-billing">{st.idle_minutes !== 0 && '没有任务时开始倒计时，到期自动释放实例。'}选择「一直持有」后，空闲时仍会计费，需手动释放实例。</p>
    </section>
  )
}

const PLUGIN_PACKAGE = 'colabreel'
const INSTALL_DESKTOP_CMD = 'dsh plugin --profile desktop add colabreel'
const INSTALL_WEB_CMD = 'dsh plugin --profile web add colabreel'

function DshConnectionStatus({ dsh, error }: { dsh: DshStatus | null; error: string }) {
  if (error) return <span className="tag bad">{error}</span>
  if (!dsh || !dsh.enabled) return <span className="tag">{dsh ? '已禁用' : '读取中'}</span>
  if (!dsh.connected) return <span className="tag warn">等待助手端接入</span>

  const host = dsh.host_profile === 'desktop' ? '桌面端' : '网页端'
  return <><span className="tag ok">已连接</span> · {host}{dsh.host_version && ` ${dsh.host_version}`}</>
}

function DshBox() {
  const dsh = useStore(s => s.dsh)
  const statusError = useStore(s => s.dshStatusError)
  const loadDsh = useStore(s => s.loadDsh)
  const toast = useStore(s => s.toast)
  const ask = useConfirm(s => s.ask)
  const [saving, setSaving] = useState(false)
  const [rotating, setRotating] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [copied, setCopied] = useState('')
  useEffect(() => { void loadDsh() }, [loadDsh])

  const routableSet = new Set(dsh?.routable_providers ?? [])
  const groups = (dsh?.groups ?? []).filter(g => routableSet.has(g.id) && g.models.length > 0 && !g.id.startsWith('studio-'))
  const value = dsh?.default_model ? `${dsh.default_model.provider}::${dsh.default_model.model}` : ''
  const backendUrl = typeof window !== 'undefined' ? window.location.origin : ''

  const copy = async (id: string, text: string, label: string) => {
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      setCopied(id)
      toast(`已复制${label}`, 'ok')
      window.setTimeout(() => setCopied(cur => (cur === id ? '' : cur)), 1600)
    } catch {
      toast(`复制${label}失败，请手动选中复制`, 'err')
    }
  }

  const refreshStatus = async () => {
    if (refreshing) return
    setRefreshing(true)
    try { await loadDsh() }
    finally { setRefreshing(false) }
  }

  const select = async (next: string) => {
    if (saving) return
    const [provider, ...rest] = next.split('::')
    const model = rest.join('::')
    if (!provider || !model) return
    setSaving(true)
    try {
      useStore.getState().setDshStatus(await api.wf.selectDshModel(provider, model), 'dsh')
      toast(`已切换到 ${model}`, 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '切换模型失败', 'err')
    } finally {
      setSaving(false)
    }
  }

  const rotate = async () => {
    if (rotating) return
    if (dsh?.connected && !(await ask({
      title: '重置配对码？',
      body: '重置后当前已连接的助手端会断开，需要在助手端插件设置中填入新配对码。',
      ok: '重置',
      danger: true,
    }))) return
    setRotating(true)
    try {
      const next = await api.wf.rotateDshToken()
      useStore.getState().setDshStatus(next)
      toast('已生成新的配对码', 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '重置配对码失败', 'err')
    } finally {
      setRotating(false)
    }
  }

  return (
    <section className="sect" aria-label="助手端连接与模型">
      <div className="row between wrap">
        <h4><Blocks size={16} />助手端连接与模型</h4>
        <button type="button" className="btn sm ghost" disabled={refreshing} onClick={() => void refreshStatus()}><RefreshCw size={13} />刷新状态</button>
      </div>
      {!dsh?.connected && <p className="help">在 DeepSeek Harness 安装桥接插件，填入下方地址与配对码，即可使用助手端的模型、扩展和技能。</p>}
      <div className="kv">
        <span>连接状态</span>
        <span className="dsh-connection" role="status">
          <DshConnectionStatus dsh={dsh} error={statusError} />
        </span>
        <span>当前模型</span>
        <span data-user-content="">
          {dsh?.routable && dsh.default_model
            ? `${dsh.default_model.provider} / ${dsh.default_model.model}`
            : dsh?.connected ? '请在下方选择默认模型' : '连上助手端后可用'}
        </span>
        <span>扩展与技能</span>
        <span className="tabular">
          {dsh?.connected
            ? `${dsh.plugins?.length ?? 0} 个扩展 · ${dsh.skills?.length ?? 0} 个技能 · ${dsh.commands?.length ?? 0} 个指令`
            : '—'}
        </span>
        {dsh?.connected && dsh.connected_at && (
          <>
            <span>接入时间</span>
            <span className="tabular">{ago(Math.floor(Date.parse(dsh.connected_at) / 1000))}</span>
          </>
        )}
      </div>
      {dsh?.connected && groups.length > 0 && (
        <label className="field">
          <span className="fl">默认模型</span>
          <select value={value} disabled={saving} onChange={e => void select(e.target.value)} data-user-content="">
            {!groups.some(g => g.models.some(m => `${g.id}::${m.id}` === value)) && <option value="">选择可用模型</option>}
            {groups.map(g => (
              <optgroup key={g.id} label={g.name}>
                {g.models.map(m => <option key={m.id} value={`${g.id}::${m.id}`}>{m.name || m.id}</option>)}
              </optgroup>
            ))}
          </select>
        </label>
      )}
      <div className="field">
        <span className="fl">后端地址</span>
        <div className="row">
          <code data-user-content="">{backendUrl}</code>
          <button type="button" className="btn sm ghost" aria-label="复制后端地址" onClick={() => void copy('url', backendUrl, '后端地址')}>
            {copied === 'url' ? <Check size={13} /> : <Copy size={13} />}复制
          </button>
        </div>
      </div>
      <div className="field">
        <span className="fl">配对码</span>
        <div className="row">
          <code data-user-content="">{dsh?.bridge_token || '—'}</code>
          <button type="button" className="btn sm ghost" aria-label="复制配对码" disabled={!dsh?.bridge_token} onClick={() => void copy('token', dsh?.bridge_token || '', '配对码')}>
            {copied === 'token' ? <Check size={13} /> : <Copy size={13} />}复制
          </button>
        </div>
      </div>
      <details>
        <summary>安装与配对指引</summary>
        {[
          ['plugin', '添加插件', PLUGIN_PACKAGE, '插件名'],
          ['desktop', '桌面端', INSTALL_DESKTOP_CMD, '桌面端安装命令'],
          ['web', '网页端', INSTALL_WEB_CMD, '网页端安装命令'],
        ].map(([id, label, command, copyLabel]) => (
          <div key={id} className="row">
            <span>{label}</span>
            <code data-user-content="">{command}</code>
            <button type="button" className="btn sm ghost" aria-label={`复制${copyLabel}`} onClick={() => void copy(id, command, copyLabel)}>
              {copied === id ? <Check size={13} /> : <Copy size={13} />}复制
            </button>
          </div>
        ))}
        <p className="help">打开 DeepSeek Harness，在「插件 → 添加插件」填入 colabreel 安装（或运行上方对应命令安装并启动助手端），随后在「设置 → ColabReel」粘贴后端地址与配对码，点击「保存并连接」。</p>
      </details>
      <div className="row between wrap">
        <button type="button" className="btn sm ghost" disabled={rotating} onClick={() => void rotate()}>
          <RotateCw size={13} />重置配对码
        </button>
        {dsh?.connected && dsh.web_url && (
          <a className="btn sm primary" href={dsh.web_url} target="_blank" rel="noopener noreferrer">
            <ExternalLink size={13} />打开助手网页端
          </a>
        )}
      </div>
    </section>
  )
}

function HfBox() {
  const set = useStore(s => s.status?.colab.hf_token_set)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const [v, setV] = useState('')
  const [busy, setBusy] = useState(false)
  const save = async (t: string) => {
    if (busy) return
    setBusy(true)
    try { await api.colab.hfToken(t); toast(t ? 'HF Token 已保存' : 'HF Token 已清除', 'ok'); setV(''); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <section className="sect">
      <div className="row between wrap">
        <h4><KeyRound size={16} />Hugging Face Token</h4>
        {set ? <span className="tag ok">已设置</span> : <span className="tag">未设置</span>}
      </div>
      <p className="help">下载受限模型时需要。密钥仅保存在服务器上，保存后不再显示。</p>
      <div className="row">
        <input aria-label="Hugging Face Token" type="password" value={v} placeholder="hf_..." autoComplete="off" onChange={e => setV(e.target.value)} />
        <button className="btn sm" disabled={busy || !v.trim()} onClick={() => void save(v.trim())}>保存</button>
        {set && <button className="btn sm ghost" disabled={busy} onClick={() => void save('')}>清除</button>}
      </div>
    </section>
  )
}

function StorageBox() {
  const storage = useStore(s => s.storage)
  const rev = useStore(s => s.roundsRev)
  const open = useStore(s => s.openSheet)
  useEffect(() => {
    let active = true
    api.storage().then(s => { if (active) useStore.setState({ storage: s }) }).catch(() => {})
    return () => { active = false }
  }, [rev])
  if (!storage) return null
  const used = storage.disk_total_bytes - storage.disk_free_bytes
  const pct = storage.disk_total_bytes ? used / storage.disk_total_bytes * 100 : 0
  return (
    <section className="sect">
      <h4><HardDrive size={16} />存储</h4>
      <div className="kv">
        <span>作品</span><span className="tabular">{storage.rounds.count} 个 · {fmtBytes(storage.rounds.bytes)}（图片 {storage.rounds.images} · 视频 {storage.rounds.videos}）</span>
        <span>回收站</span><span className="tabular">{storage.trash.count} 个 · {fmtBytes(storage.trash.bytes)}</span>
        <span>磁盘</span><span className="tabular">剩余 {fmtBytes(storage.disk_free_bytes)} / {fmtBytes(storage.disk_total_bytes)}</span>
      </div>
      <div className="bar thin" role="meter" aria-label="已用磁盘空间" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
        <i style={{ width: `${pct}%` }} />
      </div>
      <div className="row"><button className="btn sm" onClick={() => open('cleanup')}>清理旧作品</button><button className="btn sm ghost" onClick={() => open('trash')}>回收站</button></div>
    </section>
  )
}

function AppearanceBox() {
  const theme = useStore(s => s.theme)
  const setTheme = useStore(s => s.setTheme)
  return (
    <section className="sect">
      <h4><Palette size={16} />外观</h4>
      <Seg ariaLabel="主题" value={theme} onChange={setTheme} options={[{ id: 'system', label: '跟随系统' }, { id: 'light', label: '亮色' }, { id: 'dark', label: '暗色' }]} />
    </section>
  )
}
