import { useEffect, useMemo, useState } from 'react'
import { ChevronDown, Link2, Plus, Save, Trash2 } from 'lucide-react'
import { api, ApiError, TransportError } from '../api/client'
import type { Lora, LoraCheck, LoraTarget } from '../api/types'
import { normalizeLoraLink } from '../lib/hfLinks'
import { checkLoras, loraCheckKey } from '../lib/loraCheck'
import { useStore } from '../store/store'
import { NumericInput } from './NumericInput'

export type LoraValidationStatus =
  | 'empty'
  | 'invalid_input'
  | 'checking'
  | 'compatible'
  | 'unknown'
  | 'mismatch'
  | 'transient_error'

const EMPTY: Lora = { repo_id: '', weight_name: '', scale: 1 }
const STATE = { compatible: '基础模型匹配', mismatch: '不匹配', unknown: '无法判定' }

function LoraRow({ row, index, scaleMax, check, invalidMessage, message, warnMessage, disabled, removable, onChange, onRemove }: {
  row: Lora; index: number; scaleMax: number; check?: LoraCheck; invalidMessage?: string
  message: string; warnMessage?: boolean; disabled?: boolean; removable: boolean
  onChange: (p: Partial<Lora>) => void; onRemove: () => void
}) {
  const toast = useStore(s => s.toast)
  const [scan, setScan] = useState<{ key: string; files?: string[]; error?: string }>()
  const [saving, setSaving] = useState(false)
  const key = JSON.stringify([row.repo_id, row.revision])
  const current = scan?.key === key ? scan : undefined
  const scanFiles = async () => {
    if (!row.repo_id.trim()) return
    setScan({ key })
    try {
      const { files } = await api.listLoras(row.repo_id, row.revision)
      setScan(previous => previous?.key === key ? { key, files } : previous)
    } catch (e) {
      setScan(previous => previous?.key === key ? { key, error: e instanceof Error ? e.message : '扫描失败' } : previous)
    }
  }
  const save = async () => {
    if (saving || invalidMessage) return
    setSaving(true)
    try {
      const { recent_loras } = await api.saveLora({ ...row, weight_name: row.weight_name || check?.weight_name || '' })
      useStore.setState(s => s.status ? { status: { ...s.status, recent_loras } } : {})
      toast('已存到最近 LoRA', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    finally { setSaving(false) }
  }
  const label = `LoRA ${index + 1}`
  const isWarn = !!invalidMessage || check?.status === 'mismatch' || !!warnMessage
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
      <input type="range" min={0} max={scaleMax} step={0.05} aria-label={`${label} 强度滑块`} value={row.scale} onChange={e => onChange({ scale: +e.target.value })} />
      <NumericInput min={0} max={scaleMax} step={0.05} emptyValue={1} aria-label={`${label} 强度`}
        value={row.scale} onCommit={v => onChange({ scale: v ?? 1 })} />
    </div>
    {row.repo_id.trim() && <>
      <p className={`lora-result help ${isWarn ? 'warn-text' : ''}`} aria-live="polite">
        {invalidMessage
          ? invalidMessage
          : check
            ? <><b>{STATE[check.status]}</b> · {check.reason}{!row.weight_name && check.weight_name ? ` · ${check.weight_name}` : ''}</>
            : message}
      </p>
      <button type="button" className="btn ghost sm" disabled={saving || !!invalidMessage} onClick={save}><Save size={13} />存到最近</button>
    </>}
  </fieldset>
}

export function LoraField({ target, value, onChange, disabled, onBlockedChange, onStatusChange }: {
  target: LoraTarget; value: Lora[]; onChange: (rows: Lora[]) => void; disabled?: boolean
  onBlockedChange?: (blocked: boolean) => void
  onStatusChange?: (status: LoraValidationStatus) => void
}) {
  const recent = useStore(s => s.status?.recent_loras)
  const limit = useStore(s => s.cfg?.limits.loras_max ?? 4)
  const scaleMax = useStore(s => s.cfg?.limits.lora_scale_max ?? 2.5)
  const rows = value.length ? value.slice(0, limit) : [EMPTY]
  const used = rows.filter(r => r.repo_id.trim()).length

  const rowErrors = useMemo(() => rows.map(row => {
    if (!row.repo_id.trim()) return undefined
    const res = normalizeLoraLink(row, scaleMax)
    return res.ok ? undefined : res.message
  }), [rows, scaleMax])
  const hasInvalidInput = rowErrors.some(Boolean)

  const key = hasInvalidInput ? '' : loraCheckKey(target, rows)
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{
    key: string
    checks?: LoraCheck[]
    error?: string
    errorKind?: 'invalid_input' | 'transient_error'
  }>()

  useEffect(() => {
    if (!key) return
    let active = true
    const timer = window.setTimeout(() => {
      checkLoras(key).then(checks => {
        if (active) setResult({ key, checks })
      }, e => {
        if (!active) return
        const isInvalid = e instanceof ApiError && !(e instanceof TransportError) && e.status === 400
        setResult({
          key,
          errorKind: isInvalid ? 'invalid_input' : 'transient_error',
          error: e instanceof Error ? e.message : '暂时无法核对基础模型',
        })
      })
    }, 350)
    return () => { active = false; clearTimeout(timer) }
  }, [key, attempt])

  const current = key && result?.key === key ? result : undefined
  const validationStatus: LoraValidationStatus = !used
    ? 'empty'
    : hasInvalidInput
      ? 'invalid_input'
      : !current
        ? 'checking'
        : current.errorKind === 'invalid_input'
          ? 'invalid_input'
          : current.errorKind === 'transient_error'
            ? 'transient_error'
            : current.checks?.some(c => c.status === 'mismatch')
              ? 'mismatch'
              : current.checks?.every(c => c.status === 'compatible')
                ? 'compatible'
                : 'unknown'

  const mismatch = validationStatus === 'mismatch'
  // Only established mismatch or invalid input blocks submission; transient_error warns without blocking,
  // and checking awaits the shared in-flight check inside the submit coordinator.
  const blocked = validationStatus === 'mismatch' || validationStatus === 'invalid_input'

  useEffect(() => { onBlockedChange?.(blocked) }, [blocked, onBlockedChange])
  useEffect(() => { onStatusChange?.(validationStatus) }, [validationStatus, onStatusChange])

  const reuse = (row: Lora) => {
    const same = rows.findIndex(r => r.repo_id === row.repo_id && r.weight_name === row.weight_name && r.revision === row.revision)
    const index = same >= 0 ? same : rows.findIndex(r => !r.repo_id.trim())
    if (index >= 0) onChange(rows.map((r, i) => i === index ? { ...row } : r))
    else if (rows.length < limit) onChange([...rows, { ...row }])
  }

  const summaryStatus = mismatch
    ? '不匹配'
    : validationStatus === 'invalid_input'
      ? '格式有误'
      : validationStatus === 'transient_error'
        ? '核对受阻'
        : used ? `已挂 ${used} 个` : '未启用'

  const rowMessage = current?.errorKind === 'transient_error'
    ? `暂时无法核对兼容性（${current.error}），提交时将由服务端校验`
    : current?.error || '正在核对基础模型…'

  let checkIndex = 0
  return <details className="block fold-block lora-field" data-lora-status={validationStatus}>
    <summary><Link2 size={14} />LoRA 挂载<span className={`dim${mismatch || validationStatus === 'invalid_input' ? ' warn-text' : ''}`}>{summaryStatus}</span><ChevronDown size={14} className="chev" /></summary>
    {!!recent?.length && <select aria-label="重用最近 LoRA" value="" disabled={disabled}
      onChange={e => { const selected = recent[+e.target.value]; if (selected) reuse(selected) }}>
      <option value="">重用最近 LoRA</option>
      {recent.map((r, i) => <option value={i} key={JSON.stringify([r.repo_id, r.revision, r.weight_name])}
        disabled={used >= limit && !rows.some(v => v.repo_id === r.repo_id && v.weight_name === r.weight_name && v.revision === r.revision)}>
        {r.repo_id}{r.revision ? `@${r.revision}` : ''}{r.weight_name ? ` / ${r.weight_name}` : ''} ×{r.scale}
      </option>)}
    </select>}
    {rows.map((r, i) => <LoraRow key={i} index={i} row={r} scaleMax={scaleMax} disabled={disabled} removable={rows.length > 1 || !!r.repo_id || !!r.weight_name}
      check={r.repo_id.trim() && !hasInvalidInput ? current?.checks?.[checkIndex++] : undefined}
      invalidMessage={rowErrors[i]}
      message={rowMessage}
      warnMessage={!!current?.error}
      onChange={patch => onChange(rows.map((item, j) => i === j ? { ...item, ...patch } : item))}
      onRemove={() => onChange(rows.filter((_, j) => i !== j))} />)}
    {current?.error && <button type="button" className="btn sm" onClick={() => { setResult(undefined); setAttempt(a => a + 1) }}>重新核对</button>}
    {rows.length < limit && <button type="button" className="btn sm ghost" disabled={disabled} onClick={() => onChange([...rows, { ...EMPTY }])}><Plus size={13} />再加一个</button>}
  </details>
}
