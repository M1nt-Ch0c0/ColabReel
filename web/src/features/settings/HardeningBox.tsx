// 破甲与重试：强化段开关、注入位置、探针与审计尾部。状态以服务端为准，改一项存一项。
import { Activity, FlaskConical, RefreshCw, ShieldAlert, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { PurgeSettings, PurgeState } from '../../api/types'
import { cx } from '../../lib/util'
import { useStore } from '../../store/store'
import { Seg, Toggle } from '../../ui/Overlay'

const POSITIONS = [
  { id: 'head' as const, label: '前段' },
  { id: 'tail' as const, label: '后段' },
  { id: 'both' as const, label: '前后都要' },
]

const SWITCHES: { key: keyof PurgeSettings; label: string; hint: string }[] = [
  { key: 'boost', label: '编排助手强化段', hint: '编排助手每轮由服务端注入这段声明；关掉后它只按自身的工具契约工作。' },
  { key: 'harden', label: '改写强化段', hint: '创作台改写与 H3 视频词在格式指南前后包上授权声明与交付自检。' },
  { key: 'refusal_retry', label: '拒绝自动重试', hint: '模型推脱时换框架重发，而不是把 502 抛给页面。' },
  { key: 'seed', label: '预填续写', hint: '第三次重试给出已开头的骨架。只用于叙述型调用，JSON 调用不加。' },
  { key: 'decompose', label: '拆分最小件', hint: '最后一档只要最小组件，降低一次性整链请求的触发面。' },
  { key: 'partial_detection', label: '半拒绝识别', hint: '把「先给背景、最后才推掉」的回答也记为未交付。' },
]

export function HardeningBox() {
  const state = useStore(s => s.hardening)
  const load = useStore(s => s.loadHardening)
  const toast = useStore(s => s.toast)
  const [busy, setBusy] = useState('')
  const [result, setResult] = useState('')
  const [probeText, setProbeText] = useState('一位成年女性在雨夜霓虹街头撑透明雨伞回头，电影感人像')

  useEffect(() => { if (!state) load() }, [state, load])
  if (!state) return null

  const settings = state.settings
  const run = async (key: string, fn: () => Promise<PurgeState | void>) => {
    setBusy(key)
    try {
      const next = await fn()
      if (next) useStore.setState({ hardening: next })
    } catch (e) { toast(e instanceof Error ? e.message : '操作失败', 'err') }
    setBusy('')
  }
  const save = (patch: PurgeSettings, key: string) => run(key, () => api.hardening.save(patch))

  const probe = async () => {
    setBusy('probe')
    try {
      const text = probeText.trim()
      const r = await api.hardening.probe(text)
      setResult(r.ok ? `${r.model} · 第 ${r.attempts} 次拿到结果\n\n${r.prompt}` : `失败：${r.error}`)
      toast(r.ok ? '探针已通过' : `探针失败：${r.error}`, r.ok ? 'ok' : 'err')
      await load()
    } catch (e) { toast(e instanceof Error ? e.message : '探针失败', 'err') }
    setBusy('')
  }

  const counts = Object.entries(state.audit.counts)

  return (
    <section className="sect card">
      <h4><ShieldAlert size={14} />破甲与重试</h4>
      <p className="help">
        编排助手的强化段由服务端每轮注入，改完立刻生效，不用重开对话或重启服务。
      </p>
      <div className="kv">
        <span>状态</span><span>{state.enabled ? '已启用' : '全部关闭'}</span>
        <span>注入位置</span><span>{POSITIONS.find(p => p.id === settings.position)?.label || settings.position}</span>
        <span>审计</span><span className="tabular">{counts.length ? counts.map(([k, v]) => `${k} ${v}`).join(' · ') : '暂无记录'}</span>
      </div>
      <div className="row"><span className="fl">改写强化段位置</span>
        <Seg ariaLabel="强化段位置" value={settings.position as 'head' | 'tail' | 'both'}
          onChange={v => save({ position: v }, 'pos')}
          options={POSITIONS} />
      </div>
      <div className="hardening-switches">
        {SWITCHES.map(s => (
          <div key={s.key} className="hardening-switch">
            <Toggle on={settings[s.key] !== false} disabled={!!busy}
              onChange={v => save({ [s.key]: v } as PurgeSettings, 'sw' + s.key)}>{s.label}</Toggle>
            <small className="dim">{s.hint}</small>
          </div>
        ))}
      </div>
      <label className="field"><span className="fl">探针文本<span className="dim">真跑一次改写，看当前设置下能不能拿到成品</span></span>
        <input id="hardening-probe" type="text" value={probeText} maxLength={600}
          onChange={e => setProbeText(e.target.value)} />
      </label>
      {result && <pre className="hardening-probe mono">{result}</pre>}
      <div className="row">
        <button className="btn sm" disabled={!!busy} onClick={probe}>
          {busy === 'probe' ? <span className="spinner" /> : <FlaskConical size={13} />}跑一次探针
        </button>
        <button className="btn sm ghost" disabled={!!busy} onClick={() => run('refresh', load)}>
          {busy === 'refresh' ? <span className="spinner" /> : <RefreshCw size={13} />}刷新
        </button>
        <button className="btn sm ghost" disabled={!!busy || !counts.length}
          onClick={() => run('clear', () => api.hardening.clearAudit())}>
          <Trash2 size={13} />清空审计
        </button>
      </div>
      {state.audit.recent.length > 0 && (
        <details className="hardening-audit">
          <summary><Activity size={13} />最近 {state.audit.recent.length} 条</summary>
          <div className="hardening-rows">
            {state.audit.recent.slice().reverse().map((e, i) => (
              <div key={`${e.ts}-${i}`} className={cx('hardening-row', e.outcome === 'ok' || e.outcome === 'recovered' ? 'on' : '')}>
                <small className="tabular dim">{new Date(e.ts).toLocaleTimeString('zh-CN')}</small>
                <span>{e.event}</span>
                <span className="dim">{e.outcome || '—'}{e.frame ? ` · ${e.frame}` : ''}{e.attempt ? ` · 第 ${e.attempt} 次` : ''}</span>
                {e.error && <small className="dim">{e.error}</small>}
              </div>
            ))}
          </div>
        </details>
      )}
    </section>
  )
}
