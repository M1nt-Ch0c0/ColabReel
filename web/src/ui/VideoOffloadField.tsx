import { ArrowUpRight } from 'lucide-react'
import { useId } from 'react'
import type { OffloadMode } from '../api/types'
import { useStore } from '../store/store'

export function VideoOffloadField({ value, onChange, disabled }: {
  value: string
  onChange: (mode: OffloadMode) => void
  disabled?: boolean
}) {
  const id = useId()
  const modes = useStore(s => s.cfg?.video_offload_modes)
  return (
    <div className="field wide offload-field">
      <div className="block-h offload-heading">
        <label className="fl" htmlFor={id}><strong>Auto Offload V2</strong> 显存卸载引擎</label>
        <a href="https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2" target="_blank" rel="noopener noreferrer">
          算法图解<ArrowUpRight size={13} aria-hidden="true" />
        </a>
      </div>
      <p className="help" id={`${id}-help`}>自动模式会结合素材、帧数和可用内存，比较不同方案的预计用时，决定每个阶段把哪些权重留在显存。</p>
      <select id={id} aria-describedby={`${id}-help`} value={value} disabled={disabled}
        onChange={e => onChange(e.target.value as OffloadMode)}>
        {modes?.map(o => <option key={o.id} value={o.id}>{o.label} · {o.hint}</option>)}
      </select>
    </div>
  )
}
