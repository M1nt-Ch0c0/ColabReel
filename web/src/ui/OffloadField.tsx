import { ArrowUpRight } from 'lucide-react'
import { GENERATED_VIDEO_H3_PRECISIONS, GENERATED_VIDEO_OFFLOAD_MODES } from '../api/generatedCatalog'
import type { Engine, H3Precision, OffloadMode, WfStep } from '../api/types'
import autoOffloadMark from '../assets/autooffload.svg'
import { videoProfile } from '../lib/videoProfile'
import { cx } from '../lib/util'
import { useStore } from '../store/store'
import { Toggle } from './Overlay'
import './offload-field.css'

export const AUTO_OFFLOAD_ATLAS_URL = 'https://colabreel-architecture-atlas.xyjjm1ntch0c0.chatgpt.site/#/p/gen-h3-v2'

type VideoProps = {
  mode: OffloadMode
  precision: H3Precision
  onChange: (precision: 'bf16' | 'auto_int8') => void
  disabled?: boolean
}
type Props = { kind: 'image'; engine?: Engine } | ({ kind: 'video' } & VideoProps)

export function workflowUsesAutoOffload(steps: readonly WfStep[]): boolean {
  return steps.some(step => (step.type === 'video_gen' && videoProfile(step.config?.model).supportsQuantization) || (step.type === 'image_gen' && step.config?.engine !== 'comfyui'))
}

export function AutoOffloadBadge({ className }: { className?: string }) {
  return (
    <div className={cx('autooffload-powered', className)} role="group" aria-label="AutoOffload V2.0">
      <a
        href={AUTO_OFFLOAD_ATLAS_URL}
        target="_blank"
        rel="noopener noreferrer"
        className="autooffload-badge"
        title="查看 AutoOffload V2.0 算法图解"
      >
        <span className="autooffload-prefix">Powered by</span>
        <img className="autooffload-logo" src={autoOffloadMark} alt="" aria-hidden="true" />
        <strong className="autooffload-name">AutoOffload</strong>
        <span className="autooffload-ver">V2.0</span>
        <ArrowUpRight size={12} aria-hidden="true" />
      </a>
    </div>
  )
}

export function OffloadField(props: Props) {
  const video = props.kind === 'video'
  const cfg = useStore(s => s.cfg)
  if (!video) return null
  const modeLabel = (cfg?.video_offload_modes ?? GENERATED_VIDEO_OFFLOAD_MODES).find(o => o.id === props.mode)?.label
  const precisionLabel = (cfg?.video_h3_precisions ?? GENERATED_VIDEO_H3_PRECISIONS).find(o => o.id === props.precision)?.label
  const automatic = props.mode === 'auto' && (props.precision === 'bf16' || props.precision === 'auto_int8')
  const quantOn = props.precision === 'auto_int8'
  return (
    <div className="field wide offload-field" role="group" aria-label="AutoOffload V2.0">
      {automatic ? (
        <div className="offload-row">
          <Toggle
            on={quantOn}
            disabled={props.disabled}
            onChange={allow => props.onChange(allow ? 'auto_int8' : 'bf16')}
            title="默认保留 BF16 原精度；开启后显存吃紧且主存充足时按需启用 INT8 量化，画面细节和动作可能变化"
          >
            允许量化
          </Toggle>
          <span className={cx('offload-state', quantOn && 'on')}>
            {quantOn ? '按需 INT8' : '默认 BF16'}
          </span>
        </div>
      ) : (
        <>
          <p className="help">
            沿用已保存的设置 · {modeLabel ?? props.mode}卸载 · {precisionLabel ?? props.precision}
          </p>
          <button type="button" className="btn sm" disabled={props.disabled} onClick={() => props.onChange('bf16')}>
            改用自动规划（原精度）
          </button>
        </>
      )}
    </div>
  )
}
