import { ArrowUpRight } from 'lucide-react'
import { h3PrecisionOptions, type Engine, type H3Precision, type OffloadMode } from '../api/types'
import { useStore } from '../store/store'
import { Toggle } from './Overlay'

type VideoProps = {
  mode: OffloadMode
  precision: H3Precision
  onChange: (precision: 'bf16' | 'auto_int8') => void
  disabled?: boolean
}
type Props = { kind: 'image'; engine?: Engine } | ({ kind: 'video' } & VideoProps)

export function OffloadField(props: Props) {
  const video = props.kind === 'video'
  const modeLabel = useStore(s => video ? s.cfg?.video_offload_modes.find(o => o.id === props.mode)?.label : undefined)
  if (!video && props.engine === 'comfyui') return null
  const automatic = video && props.mode === 'auto' && (props.precision === 'bf16' || props.precision === 'auto_int8')
  return (
    <div className="field wide offload-field" role="group" aria-label="Auto Offload V2">
      <div className="block-h offload-heading">
        <span className="fl"><strong>Auto Offload V2</strong> 显存卸载引擎</span>
        {video && <a href="https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2" target="_blank" rel="noopener noreferrer">
          算法图解<ArrowUpRight size={13} aria-hidden="true" />
        </a>}
      </div>
      {!video ? <p className="help">引擎根据模型组件、画幅、参考图和可用内存，自动规划各阶段的显存卸载。</p> : automatic ? <>
        <p className="help">引擎根据素材、可用内存和预计耗时，决定哪些权重留在显存，哪些从主存或磁盘按需载入。</p>
        <Toggle on={props.precision === 'auto_int8'} disabled={props.disabled} onChange={allow => props.onChange(allow ? 'auto_int8' : 'bf16')}>允许按需降低精度</Toggle>
        <p className="help">默认保留 BF16。开启后也可选用 INT8，画面细节和动作可能变化。</p>
      </> : <>
        <p className="help">沿用已保存的设置 · {modeLabel ?? props.mode}卸载 · {h3PrecisionOptions.find(([id]) => id === props.precision)?.[1] ?? props.precision}</p>
        <button type="button" className="btn sm" disabled={props.disabled} onClick={() => props.onChange('bf16')}>改用自动规划（原精度）</button>
      </>}
    </div>
  )
}

export function VideoOffloadField(props: VideoProps) {
  return <OffloadField kind="video" {...props} />
}
