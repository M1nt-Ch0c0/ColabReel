import { X } from 'lucide-react'
import { parseHfLink } from '../lib/util'
import { comfyDraftFields, useStore } from '../store/store'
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
    const spec = parseHfLink(v)
    return (
      <Field label={label}>
        <div className="row">
          <input type="text" value={v} placeholder={ph} onChange={e => patch({ [key]: e.target.value })} />
          {v && <button className="iconbtn" onClick={() => patch({ [key]: '' })} aria-label="清空"><X size={14} /></button>}
        </div>
        {spec && <span className="link-meta">{spec.repo} · {spec.file.split('/').pop()} · {spec.fmt}</span>}
      </Field>
    )
  }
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
        <input type="number" min={0.05} max={1} step={0.05} placeholder="默认 1.0"
          value={draft.comfyDenoise ?? ''}
          onChange={e => {
            const raw = e.target.value.trim()
            if (!raw) { patch({ comfyDenoise: undefined }); return }
            const n = Number(raw)
            if (Number.isFinite(n)) patch({ comfyDenoise: Math.max(0.05, Math.min(1, n)) })
          }} />
      </Field>
      <div className="chips">
        <button className="chip" onClick={() => patch({ steps: 35, cfg: 5, comfySampler: 'euler', comfyScheduler: 'simple' })}>35 步精细 · CFG 5</button>
        <button className="chip" onClick={() => patch({ steps: 8, cfg: 1, comfySampler: 'euler', comfyScheduler: 'simple' })}>8 步 Turbo · CFG 1</button>
      </div>
  </>
}
