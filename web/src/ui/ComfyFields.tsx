import { X } from 'lucide-react'
import { parseModelLink } from '../lib/hfLinks'
import { comfyDraftFields, useStore } from '../store/store'
import { NumericInput } from './NumericInput'
import { Field } from './Overlay'

type Fields = ReturnType<typeof comfyDraftFields>
export function ComfyFields({ draft, patch }: {
  draft: Fields; patch: (changes: Partial<Fields> & { steps?: number; cfg?: number }) => void
}) {
  const cfg = useStore(s => s.cfg)
  if (!cfg) return null
  const onTemplate = (id: string) => {
    const t = cfg.comfy.templates.find(x => x.id === id); if (!t) return
    patch({ comfyTemplate: id, comfySampler: t.defaults.sampler, comfyScheduler: t.defaults.scheduler, comfyClipType: undefined, comfyDenoise: undefined })
  }
  const link = (key: 'comfyDiff' | 'comfyTe' | 'comfyVae', label: string, ph: string) => {
    const v = draft[key]
    const trimmed = v.trim()
    const parsed = trimmed ? parseModelLink(trimmed, label) : null
    return (
      <Field label={label}>
        <div className="row">
          <input type="text" value={v} placeholder={ph} onChange={e => patch({ [key]: e.target.value })} />
          {v && <button type="button" className="iconbtn" onClick={() => patch({ [key]: '' })} aria-label="清空"><X size={14} /></button>}
        </div>
        {parsed && (parsed.ok
          ? <span className="link-meta">{parsed.value.source === 'hf' ? parsed.value.repo_id : '直链'} · {parsed.value.basename} · {parsed.value.format}</span>
          : <span className="link-meta warn-text">{parsed.message}</span>)}
      </Field>
    )
  }
  const activeTemplate = cfg.comfy.templates.find(x => x.id === draft.comfyTemplate) ?? cfg.comfy.templates[0]
  const defaultSampler = activeTemplate?.defaults.sampler ?? cfg.comfy.samplers[0] ?? 'euler'
  const defaultScheduler = activeTemplate?.defaults.scheduler ?? cfg.comfy.schedulers[0] ?? 'simple'
  return <>
      <Field label="架构模板"><select value={draft.comfyTemplate} onChange={e => onTemplate(e.target.value)}>{cfg.comfy.templates.map(t => <option key={t.id} value={t.id}>{t.label}</option>)}</select></Field>
      {link('comfyDiff', '扩散模型（Diffusion / UNET）', '粘贴 HF 文件链接，支持 safetensors / NVFP4 / FP8 / GGUF')}
      {link('comfyTe', '文本编码器（Text Encoder / CLIP）', '粘贴 HF 文件链接')}
      {link('comfyVae', 'VAE', '粘贴 HF 文件链接')}
      <div className="g2">
        <Field label="采样器"><select value={draft.comfySampler} onChange={e => patch({ comfySampler: e.target.value })}>{cfg.comfy.samplers.map(s => <option key={s}>{s}</option>)}</select></Field>
        <Field label="调度器"><select value={draft.comfyScheduler} onChange={e => patch({ comfyScheduler: e.target.value })}>{cfg.comfy.schedulers.map(s => <option key={s}>{s}</option>)}</select></Field>
      </div>
      <Field label="重绘幅度（Denoise）" hint="0.05–1.0，图生图参考时低于 1.0 保留原图结构">
        <NumericInput
          min={0.05}
          max={1}
          precision={3}
          placeholder="默认 1.0"
          aria-label="重绘幅度（Denoise）"
          value={draft.comfyDenoise}
          onCommit={v => patch({ comfyDenoise: v })}
        />
      </Field>
      <div className="chips">
        <button type="button" className="chip" onClick={() => patch({ steps: 35, cfg: 5, comfySampler: defaultSampler, comfyScheduler: defaultScheduler })}>35 步精细 · CFG 5</button>
        <button type="button" className="chip" onClick={() => patch({ steps: 8, cfg: 1, comfySampler: defaultSampler, comfyScheduler: defaultScheduler })}>8 步 Turbo · CFG 1</button>
      </div>
  </>
}
