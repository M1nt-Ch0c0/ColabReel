import { useEffect, useState } from 'react'
import { ChevronDown, Link2, Plus, Save, Trash2 } from 'lucide-react'
import { api } from '../api/client'
import type { Lora, LoraCheck, LoraTarget } from '../api/types'
import { checkLoras, loraCheckKey } from '../lib/loraCheck'
import { useStore } from '../store/store'

const EMPTY: Lora = { repo_id: '', weight_name: '', scale: 1 }
const STATE = { compatible: '基础模型匹配', mismatch: '不匹配', unknown: '无法判定' }

function LoraRow({ row, index, check, message, disabled, removable, onChange, onRemove }: {
  row: Lora; index: number; check?: LoraCheck; message: string; disabled?: boolean; removable: boolean
  onChange: (p: Partial<Lora>) => void; onRemove: () => void
}) {
  const toast = useStore(s => s.toast)
  const [scan, setScan] = useState<{ key: string; files?: string[]; error?: string }>()
  const key = JSON.stringify([row.repo_id, row.revision])
  const current = scan?.key === key ? scan : undefined
  const scanFiles = async () => {
    setScan({ key })
    try {
      const { files } = await api.listLoras(row.repo_id, row.revision)
      setScan(previous => previous?.key === key ? { key, files } : previous)
    } catch (e) {
      setScan(previous => previous?.key === key ? { key, error: e instanceof Error ? e.message : '扫描失败' } : previous)
    }
  }
  const save = async () => {
    try {
      const { recent_loras } = await api.saveLora({ ...row, weight_name: row.weight_name || check?.weight_name || '' })
      useStore.setState(s => s.status ? { status: { ...s.status, recent_loras } } : {})
      toast('已存到最近 LoRA', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
  }
  const label = `LoRA ${index + 1}`
  return <fieldset className="lora" aria-label={label} disabled={disabled}>
    <div className="row">
      <input type="text" aria-label={`${label} 仓库`} value={row.repo_id} placeholder="owner/repo 或 HF 权重链接"
        onChange={e => onChange({ repo_id: e.target.value, revision: undefined, weight_name: '' })} />
      <button type="button" className="iconbtn sm" onClick={onRemove} aria-label={`移除 ${label}`} disabled={!removable}><Trash2 size={14} /></button>
    </div>
    {row.revision && <small className="dim">修订版本 {row.revision}</small>}
    <div className="row">
      <input type="text" aria-label={`${label} 权重文件`} value={row.weight_name} placeholder="权重文件（可选）" onChange={e => onChange({ weight_name: e.target.value })} />
      <button type="button" className="btn sm" onClick={scanFiles} disabled={!row.repo_id.trim() || !!(current && !current.files && !current.error)}>扫描</button>
    </div>
    {current?.error && <small role="status">{current.error}</small>}
    {current?.files && (current.files.length ? <select aria-label={`${label} 扫描结果`} value={current.files.includes(row.weight_name) ? row.weight_name : ''}
      onChange={e => onChange({ weight_name: e.target.value })}>
      <option value="">选择权重文件（{current.files.length}）</option>
      {current.files.map(f => <option key={f} value={f}>{f}</option>)}
    </select> : <small role="status">此分支没有 safetensors 权重</small>)}
    <div className="lora-strength">
      <span>强度</span>
      <input type="range" min={0} max={2.5} step={0.05} aria-label={`${label} 强度滑块`} value={row.scale} onChange={e => onChange({ scale: +e.target.value })} />
      <input type="number" min={0} max={2.5} step={0.05} aria-label={`${label} 强度`} value={row.scale} onChange={e => onChange({ scale: Math.min(2.5, Math.max(0, +e.target.value)) })} />
    </div>
    {row.repo_id.trim() && <>
      <p className={`lora-result help ${check?.status === 'mismatch' ? 'warn-text' : ''}`} aria-live="polite">
        {check ? <><b>{STATE[check.status]}</b> · {check.reason}{!row.weight_name && check.weight_name ? ` · ${check.weight_name}` : ''}</> : message}
      </p>
      <button type="button" className="btn ghost sm" onClick={save}><Save size={13} />存到最近</button>
    </>}
  </fieldset>
}

export function LoraField({ target, value, onChange, disabled, onBlockedChange }: {
  target: LoraTarget; value: Lora[]; onChange: (rows: Lora[]) => void; disabled?: boolean
  onBlockedChange?: (blocked: boolean) => void
}) {
  const recent = useStore(s => s.status?.recent_loras)
  const limit = useStore(s => s.cfg?.limits.loras_max ?? 4)
  const rows = value.length ? value.slice(0, limit) : [EMPTY]
  const used = rows.filter(r => r.repo_id.trim()).length
  const key = loraCheckKey(target, rows)
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ key: string; checks?: LoraCheck[]; error?: string }>()
  useEffect(() => {
    if (!key) return
    let active = true
    const timer = window.setTimeout(() => {
      checkLoras(key).then(checks => {
        if (active) setResult({ key, checks })
      }, e => {
        if (active) setResult({ key, error: e instanceof Error ? e.message : '核对失败' })
      })
    }, 350)
    return () => { active = false; clearTimeout(timer) }
  }, [key, attempt])
  const current = result?.key === key ? result : undefined
  const mismatch = current?.checks?.some(c => c.status === 'mismatch')
  const blocked = !!key && (!current || !!current.error || !!mismatch)
  useEffect(() => { onBlockedChange?.(blocked) }, [blocked, onBlockedChange])
  const reuse = (row: Lora) => {
    const same = rows.findIndex(r => r.repo_id === row.repo_id && r.weight_name === row.weight_name && r.revision === row.revision)
    const index = same >= 0 ? same : rows.findIndex(r => !r.repo_id.trim())
    if (index >= 0) onChange(rows.map((r, i) => i === index ? { ...row } : r))
    else if (rows.length < limit) onChange([...rows, { ...row }])
  }
  let checkIndex = 0
  return <details className="block fold-block lora-field">
    <summary><Link2 size={14} />LoRA 挂载<span className={`dim${mismatch ? ' warn-text' : ''}`}>{mismatch ? '不匹配' : used ? `已挂 ${used} 个` : '未启用'}</span><ChevronDown size={14} className="chev" /></summary>
    {!!recent?.length && <select aria-label="重用最近 LoRA" value="" disabled={disabled}
      onChange={e => { const selected = recent[+e.target.value]; if (selected) reuse(selected) }}>
      <option value="">重用最近 LoRA</option>
      {recent.map((r, i) => <option value={i} key={JSON.stringify([r.repo_id, r.revision, r.weight_name])}
        disabled={used >= limit && !rows.some(v => v.repo_id === r.repo_id && v.weight_name === r.weight_name && v.revision === r.revision)}>
        {r.repo_id}{r.revision ? `@${r.revision}` : ''}{r.weight_name ? ` / ${r.weight_name}` : ''} ×{r.scale}
      </option>)}
    </select>}
    {rows.map((r, i) => <LoraRow key={i} index={i} row={r} disabled={disabled} removable={rows.length > 1 || !!r.repo_id || !!r.weight_name}
      check={r.repo_id.trim() ? current?.checks?.[checkIndex++] : undefined}
      message={current?.error || '正在核对基础模型…'}
      onChange={patch => onChange(rows.map((item, j) => i === j ? { ...item, ...patch } : item))}
      onRemove={() => onChange(rows.filter((_, j) => i !== j))} />)}
    {current?.error && <button type="button" className="btn sm" onClick={() => { setResult(undefined); setAttempt(a => a + 1) }}>重新核对</button>}
    {rows.length < limit && <button type="button" className="btn sm ghost" disabled={disabled} onClick={() => onChange([...rows, { ...EMPTY }])}><Plus size={13} />再加一个</button>}
  </details>
}
