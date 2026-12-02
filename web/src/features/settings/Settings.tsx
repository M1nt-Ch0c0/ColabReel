// 设置抽屉：Colab 账号、抢卡、出口代理、空闲释放、助手端连接、HF Token、存储与外观。
import { Blocks, Check, Copy, Cpu, ExternalLink, HardDrive, KeyRound, LogOut, Palette, Power, RefreshCw, RotateCw, Settings as Gear, Timer, Zap } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import type { DshStatus } from '../../api/types'
import { LS_KEYS, ago, cx, fmtBytes, lsSet } from '../../lib/util'
import { grabOptions, isGrabbing, useStore } from '../../store/store'
import { Drawer, Seg, Toggle, useConfirm } from '../../ui/Overlay'
import { HeldSession } from '../../ui/HeldSession'

import { ProxyBox } from './ProxyBox'

const IDLE = [0, 5, 10, 20, 30, 60]

export function SettingsSheet() {
  const close = useStore(s => s.closeSheet)
  return (
    <Drawer title="设置" icon={<Gear size={16} />} onClose={close}>
      <ColabAccount />
      <GrabBox />
      <IdleBox />
      <ProxyBox />
      <DshBox />
      <HfBox />
      <StorageBox />
      <AppearanceBox />
    </Drawer>
  )
}

function ColabAccount() {
  const c = useStore(s => s.status?.colab)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const ask = useConfirm(s => s.ask)
  const [url, setUrl] = useState(''); const [code, setCode] = useState(''); const [busy, setBusy] = useState(false)
  const [starting, setStarting] = useState(false); const [err, setErr] = useState('')
  if (!c) return null
  const start = async () => {
    setErr(''); setStarting(true)
    try { const r = await api.colab.authStart(); setUrl(r.auth_url); setCode(''); window.open(r.auth_url, '_blank', 'noopener') }
    catch (e) { const msg = e instanceof Error ? e.message : '无法开始授权'; setErr(msg); toast(msg, 'err') }
    finally { setStarting(false) }
  }
  const complete = async () => {
    setErr(''); setBusy(true)
    try { await api.colab.authComplete(code.trim()); setUrl(''); setCode(''); setErr(''); toast('Colab 已连接', 'ok'); refresh() }
    catch (e) { const msg = e instanceof Error ? e.message : '授权失败'; setErr(msg); toast(msg, 'err') }
    finally { setBusy(false) }
  }
  const logout = async () => {
    if (!(await ask({ title: '断开 Google Colab？', body: '会清除本机保存的授权。正在运行的实例不会被释放。', ok: '断开', danger: true }))) return
    await api.colab.logout(); refresh()
  }
  return (
    <section className="sect card">
      <h4><Zap size={14} />Google Colab</h4>
      {c.authed ? (
        <>
          <div className="kv">
            <span>账号</span><span>{c.email || '已授权'}</span>
            <span>余额</span><span className="tabular">{c.balance == null ? '—' : `${Number(c.balance).toFixed(1)} CU`}</span>
            <span>消耗</span><span className="tabular">{!c.ok || c.rate_per_hour == null ? '待确认' : c.rate_per_hour ? `${Number(c.rate_per_hour).toFixed(1)} CU / 小时` : '当前不计费'}</span>
          </div>
          {c.error && <div className="warnbox">{c.error}</div>}
          <div className="row"><span className="grow" /><button className="btn sm ghost" onClick={logout}><LogOut size={13} />断开</button></div>
        </>
      ) : (
        <>
          <p className="help">连接后才能申请 GPU。授权在新窗口完成，把页面显示的授权码粘贴回来；如处于受限网络或 Docker 环境，请先在下方「出口线路」配置代理。</p>
          {!url ? <button className="btn primary" disabled={starting} onClick={start}>{starting ? '正在生成…' : '连接 Google 账号'}</button> : (
            <>
              <div className="row">
                <input type="text" value={code} placeholder="粘贴授权码" onChange={e => { setCode(e.target.value); if (err) setErr('') }} />
                <button className="btn primary" disabled={!code.trim() || busy} onClick={complete}>{busy ? '验证中…' : '完成'}</button>
              </div>
              <div className="row wrap">
                <a className="btn sm ghost" href={url} target="_blank" rel="noopener noreferrer">打开授权页 ↗</a>
                <button className="btn sm ghost" disabled={starting || busy} onClick={start}>重新获取链接</button>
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
  const section = useRef<HTMLElement>(null)
  const focus = useStore(s => s.sheetArgs.focus)
  const open = useStore(s => s.openSheet)
  useEffect(() => {
    if (focus === 'compute') section.current?.scrollIntoView({ block: 'start' })
  }, [focus, !!st, !!cfg])
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const ask = useConfirm(s => s.ask)
  if (!st || !cfg) return null
  const c = st.colab
  const lim = cfg.limits
  const grabbing = submitting || isGrabbing(st)
  const progress = st.phase === 'starting' ? st.grab : null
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
    setSubmitting(true)
    try {
      await api.colab.grab(grabOptions(useStore.getState()))
      await refresh()
    }
    catch (e) { toast(e instanceof Error ? e.message : '抢卡失败', 'err') }
    finally { setSubmitting(false) }
  }
  const stopGrab = async () => {
    setCanceling(true)
    try { await api.colab.cancelGrab(); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '停止抢卡失败', 'err') }
    finally { setCanceling(false) }
  }
  const release = async () => {
    if (!(await ask({ title: '释放全部算力？', body: '会停止所有运行中的任务、清空队列并关闭所有 Colab 实例。', ok: '释放', danger: true }))) return
    try { await api.release(); toast('正在释放', 'ok'); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '释放失败', 'err') }
  }
  return (
    <section className="sect card" ref={section} aria-label="算力">
      <h4><Cpu size={14} />算力</h4>
      {c.sessions.length > 0 ? (
        <div className="sess-list">{c.sessions.map(s => (
          <HeldSession key={s.endpoint} session={s} />
        ))}</div>
      ) : !grabbing && <p className="help">{!c.ok ? '暂时无法确认持有的实例。' : c.refreshing || (c.checked_at === 0 && c.authed) ? '正在查询持有的实例…' : '当前没有持有任何实例。'}</p>}
      {waiting > 0 && <p className="help">{waiting} 个任务等待算力，抢到后自动执行。</p>}
      {grabbing && <div className="grab-feedback" role="status">
        <div><b>{progress?.gpu ? `正在申请 ${progress.gpu}` : '正在申请算力'}</b>
          <span>{progress?.round ? `第 ${progress.round}/${progress.rounds} 轮${progress.route ? ' · ' + progress.route : ''}` : '正在查询可复用的实例…'}</span></div>
        <button className="btn sm ghost" onClick={() => open('logs')}>查看日志</button>
      </div>}
      {failed && <div className="grab-feedback failed" role="alert">
        <div><b>{failed.gpu} 申请失败</b>
          {failed.round > 0 && <span>最后尝试 · 第 {failed.round}/{failed.rounds} 轮{failed.route && ' · ' + failed.route}</span>}
          <span>{st.error}</span></div>
        <button className="btn sm ghost" onClick={() => open('logs')}>查看日志</button>
      </div>}
      <div className="lbl">抢卡顺序 <span className="dim">抢到第一张即停，顺序自动保存在此浏览器</span></div>
      <div className="grab-list">
        {orderedGpus.map((g, index) => {
          const on = index < pool.length
          const h = c.gpu_health[g.id]
          const eligible = !c.eligible_gpus.length || c.eligible_gpus.includes(g.id)
          return (
            <div key={g.id} className={cx('grab-row', on && 'on', !eligible && 'off')}>
              <button className="grab-choice" disabled={grabbing || (!eligible && !on)} onClick={() => toggle(g.id)} aria-label={`选择 ${g.label}`} aria-pressed={on}>
                <span className={cx('check', on && 'on')} aria-hidden="true" />
                <span className="gpu-main"><b>{g.label}</b><small>{g.hint}</small></span>
                {h && <span className={cx('tag', h.status === 'ok' ? 'ok' : 'warn')} title={`上次分配 · ${ago(h.at)}`}>{h.status === 'ok' ? '上次可用' : h.code === 503 ? '暂无库存' : h.code === 502 || h.code === 504 ? '连接异常' : '分配失败'}</span>}
                {!eligible && <span className="tag">账号不可用</span>}
                {on && <span className="ord tabular">{index + 1}</span>}
              </button>
              {on && <span className="ord-btns" role="group" aria-label={g.label}>
                <button disabled={grabbing || index === 0} onClick={() => move(index, index - 1)} aria-label="上移">↑</button>
                <button disabled={grabbing || index === pool.length - 1} onClick={() => move(index, index + 1)} aria-label="下移">↓</button>
              </span>}
            </div>
          )
        })}
      </div>
      <div className="row wrap">
        <span className="lbl">轮询</span>
        <input type="number" className="inl" aria-label="抢卡轮数" disabled={grabbing} min={lim.poll_rounds_min} max={lim.poll_rounds_max} value={rounds} onChange={e => { const v = Math.max(lim.poll_rounds_min, Math.min(lim.poll_rounds_max, Math.trunc(+e.target.value) || 1)); lsSet(LS_KEYS.rounds, v); useStore.setState({ pollRounds: v }) }} />
        <span className="dim">轮</span>
        <Toggle on={allPx} disabled={grabbing} onChange={v => { lsSet(LS_KEYS.pollpx, v); useStore.setState({ pollAllProxies: v }) }}>每轮换遍所有出口</Toggle>
      </div>
      <div className="row wrap">
        <button className="btn primary grow-btn" disabled={!c.authed || !pool.length || grabbing || !!st.current} onClick={grab}>{grabbing ? <><span className="spinner" />正在抢卡</> : waiting ? '继续抢卡' : '开始抢卡'}</button>
        {progress && <button className="btn" disabled={canceling} onClick={stopGrab}>停止抢卡</button>}
        <button className="btn danger" disabled={!c.any_running && st.phase !== 'starting'} onClick={release}><Power size={14} />释放全部</button>
      </div>
    </section>
  )
}

function IdleBox() {
  const st = useStore(s => s.status)
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  if (!st) return null
  const set = async (m: number) => { try { await api.setIdle(m); toast(m ? `空闲 ${m} 分钟后释放` : '已设为一直持有', 'ok'); refresh() } catch (e) { toast(e instanceof Error ? e.message : '设置失败', 'err') } }
  return (
    <section className="sect card">
      <h4><Timer size={14} />空闲释放</h4>
      <div className="chips">{IDLE.map(m => <button key={m} className={cx('chip', st.idle_minutes === m && 'on')} onClick={() => set(m)}>{m ? `${m} 分钟` : '一直持有'}</button>)}</div>
      <p className="help">没有任务时开始倒计时，到点自动关掉实例。选「一直持有」要记得手动释放，否则持续计费。</p>
    </section>
  )
}

const INSTALL_DESKTOP_CMD = 'dsh plugin --profile desktop add github:M1nt-Ch0c0/colabreel-dsh-plugin'
const INSTALL_WEB_CMD = 'dsh plugin --profile web add github:M1nt-Ch0c0/colabreel-dsh-plugin'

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
  const focus = useStore(s => s.sheetArgs.focus)
  const ask = useConfirm(s => s.ask)
  const ref = useRef<HTMLElement>(null)
  const [saving, setSaving] = useState(false)
  const [rotating, setRotating] = useState(false)
  const [copied, setCopied] = useState('')
  useEffect(() => { void loadDsh() }, [loadDsh])
  useEffect(() => {
    if (focus === 'host' || focus === 'llm') ref.current?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }, [focus])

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

  const select = async (next: string) => {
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
    <section ref={ref} className="sect card" aria-label="助手端连接与模型">
      <h4><Blocks size={14} />助手端连接与模型</h4>
      <p className="help">
        在本机助手端安装桥接插件并填入下方地址与配对码，即可共用助手端里已配置的模型、扩展工具与技能，不再在这里单独填密钥。
      </p>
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
        <div className="row" style={{ gap: 6 }}>
          <code data-user-content="" style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontSize: 12, padding: '6px 8px', background: 'var(--bg-subtle, rgba(0,0,0,.04))', borderRadius: 8 }}>
            {backendUrl}
          </code>
          <button type="button" className="btn sm ghost" onClick={() => void copy('url', backendUrl, '后端地址')}>
            {copied === 'url' ? <Check size={13} /> : <Copy size={13} />}复制
          </button>
        </div>
      </div>
      <div className="field">
        <span className="fl">配对码</span>
        <div className="row" style={{ gap: 6 }}>
          <code data-user-content="" style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontSize: 12, padding: '6px 8px', background: 'var(--bg-subtle, rgba(0,0,0,.04))', borderRadius: 8 }}>
            {dsh?.bridge_token || '—'}
          </code>
          <button type="button" className="btn sm ghost" disabled={!dsh?.bridge_token} onClick={() => void copy('token', dsh?.bridge_token || '', '配对码')}>
            {copied === 'token' ? <Check size={13} /> : <Copy size={13} />}复制
          </button>
          <button type="button" className="btn sm ghost" disabled={rotating} onClick={() => void rotate()}>
            <RotateCw size={13} />重置配对码
          </button>
        </div>
      </div>
      <details>
        <summary style={{ cursor: 'pointer', fontSize: 12.5, fontWeight: 550 }}>安装与配对指引</summary>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, marginTop: 8 }}>
          <div className="row" style={{ gap: 6 }}>
            <span className="dim" style={{ fontSize: 12, minWidth: 46 }}>桌面端</span>
            <code data-user-content="" style={{ flex: 1, overflow: 'auto', fontSize: 11.5, padding: '4px 6px', background: 'var(--bg-subtle, rgba(0,0,0,.04))', borderRadius: 6 }}>
              {INSTALL_DESKTOP_CMD}
            </code>
            <button type="button" className="btn sm ghost" onClick={() => void copy('desktop', INSTALL_DESKTOP_CMD, '桌面端安装命令')}>
              {copied === 'desktop' ? <Check size={12} /> : <Copy size={12} />}
            </button>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <span className="dim" style={{ fontSize: 12, minWidth: 46 }}>网页端</span>
            <code data-user-content="" style={{ flex: 1, overflow: 'auto', fontSize: 11.5, padding: '4px 6px', background: 'var(--bg-subtle, rgba(0,0,0,.04))', borderRadius: 6 }}>
              {INSTALL_WEB_CMD}
            </code>
            <button type="button" className="btn sm ghost" onClick={() => void copy('web', INSTALL_WEB_CMD, '网页端安装命令')}>
              {copied === 'web' ? <Check size={12} /> : <Copy size={12} />}
            </button>
          </div>
          <small className="dim">安装插件并启动助手端后，在插件设置页填写上面的后端地址与配对码并保存即可自动连接。</small>
        </div>
      </details>
      <div className="row">
        <button type="button" className="btn sm ghost" onClick={() => void loadDsh()}><RefreshCw size={13} />刷新状态</button>
        <span className="grow" />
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
  const save = async (t: string) => { try { await api.colab.hfToken(t); toast(t ? 'HF Token 已保存' : 'HF Token 已清除', 'ok'); setV(''); refresh() } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') } }
  return (
    <section className="sect card">
      <h4><KeyRound size={14} />Hugging Face Token</h4>
      <p className="help">下载受限模型（如 FLUX.2）需要。只保存在服务器上，页面不回显。{set ? <span className="tag ok">已设置</span> : <span className="tag">未设置</span>}</p>
      <div className="row"><input type="password" value={v} placeholder="hf_..." autoComplete="off" onChange={e => setV(e.target.value)} /><button className="btn sm" disabled={!v.trim()} onClick={() => save(v.trim())}>保存</button>{set && <button className="btn sm ghost" onClick={() => save('')}>清除</button>}</div>
    </section>
  )
}

function StorageBox() {
  const storage = useStore(s => s.storage)
  const rev = useStore(s => s.roundsRev)
  const open = useStore(s => s.openSheet)
  useEffect(() => { api.storage().then(s => useStore.setState({ storage: s })).catch(() => {}) }, [rev])
  if (!storage) return null
  const used = storage.disk_total_bytes - storage.disk_free_bytes
  const pct = storage.disk_total_bytes ? used / storage.disk_total_bytes * 100 : 0
  return (
    <section className="sect card">
      <h4><HardDrive size={14} />存储</h4>
      <div className="kv">
        <span>作品</span><span className="tabular">{storage.rounds.count} 个 · {fmtBytes(storage.rounds.bytes)}（图片 {storage.rounds.images} · 视频 {storage.rounds.videos}）</span>
        <span>回收站</span><span className="tabular">{storage.trash.count} 个 · {fmtBytes(storage.trash.bytes)}</span>
        <span>磁盘</span><span className="tabular">剩余 {fmtBytes(storage.disk_free_bytes)} / {fmtBytes(storage.disk_total_bytes)}</span>
      </div>
      <div className="bar thin"><i style={{ width: `${pct}%` }} /></div>
      <div className="row"><button className="btn sm" onClick={() => open('cleanup')}>清理旧作品</button><button className="btn sm ghost" onClick={() => open('trash')}>回收站</button></div>
    </section>
  )
}

function AppearanceBox() {
  const theme = useStore(s => s.theme)
  const setTheme = useStore(s => s.setTheme)
  return (
    <section className="sect card">
      <h4><Palette size={14} />外观</h4>
      <Seg ariaLabel="主题" value={theme} onChange={setTheme} options={[{ id: 'system', label: '跟随系统' }, { id: 'light', label: '亮色' }, { id: 'dark', label: '暗色' }]} />
    </section>
  )
}
