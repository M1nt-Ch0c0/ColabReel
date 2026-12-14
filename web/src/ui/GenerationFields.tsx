import type { Limits, VideoWorkflow, VideoWorkflowInfo } from '../api/types'
import { cx } from '../lib/util'
import { Field, Seg, Slider } from './Overlay'

const IMAGE_SIZES: [string, number, number][] = [['1:1', 1024, 1024], ['2:3', 768, 1152], ['3:2', 1152, 768], ['3:4', 896, 1152], ['4:3', 1152, 896], ['9:16', 768, 1344], ['16:9', 1344, 768], ['2:3 高清', 1024, 1536], ['3:2 高清', 1536, 1024]]
const VIDEO_SIZES: [string, number, number][] = [['16:9 横', 1280, 768], ['9:16 竖', 768, 1280], ['1:1', 768, 768], ['预览', 512, 768]]
const FRAMES: [number, string][] = [[124, '5 秒'], [175, '7 秒'], [243, '10 秒'], [345, '14 秒']]

export function SizePresets({ video, width, height, change }: {
  video: boolean; width: number; height: number; change: (width: number, height: number) => void
}) {
  const presets = video ? VIDEO_SIZES : IMAGE_SIZES
  const exactIndex = presets.findIndex(([, w, h]) => width === w && height === h)
  const ratioIndex = exactIndex < 0 && width > 0 && height > 0
    ? presets.findIndex(([label, w, h]) => !label.includes('高清') && !label.includes('预览') && width * h === height * w)
    : -1
  const activeIndex = exactIndex >= 0 ? exactIndex : ratioIndex
  return <div className="chips" role="group" aria-label="画幅">
    {presets.map(([label, w, h], idx) => {
      const on = idx === activeIndex
      return <button key={label} type="button"
        className={cx('chip', on && 'on')} aria-pressed={on}
        title={w + ' × ' + h} onClick={() => change(w, h)}>
        <i className="ar" style={{ width: Math.round(w / Math.max(w, h) * 13), height: Math.round(h / Math.max(w, h) * 13) }} />{label}
      </button>
    })}
  </div>
}

export function SamplingFields({ video, steps, cfg, limits, change }: {
  video: boolean; steps: number; cfg: number; limits?: Limits; change: (value: { steps?: number; cfg?: number }) => void
}) {
  return <>
    <Field label="采样步数" hint={video ? '视频推荐 30' : '常规 28–40，Turbo 可设 4–8'}>
      <Slider label="采样步数" min={limits?.steps_min ?? 2} max={limits?.steps_max ?? 60} value={steps} onChange={v => change({ steps: v })} />
    </Field>
    <Field label="CFG" hint="提示词遵循强度，Turbo 通常 1.0">
      <Slider label="CFG" min={limits?.cfg_min ?? 1} max={limits?.cfg_max ?? 12} step={0.5} value={cfg} onChange={v => change({ cfg: v })} />
    </Field>
  </>
}

export function VideoModes({ options, value, change }: {
  options: VideoWorkflowInfo[]; value: VideoWorkflow; change: (id: VideoWorkflow) => void
}) {
  return <Seg ariaLabel="视频工作流" value={value} options={options} onChange={change} />
}

export function FramePresets({ value, change, hint }: { value: number; change: (frames: number) => void; hint?: string }) {
  return <fieldset className="video-options">
    <legend><span className="block-h">时长
      {!FRAMES.some(([n]) => n === value) && <small>当前 {value} 帧 · 约 {(value / 24).toFixed(1)} 秒</small>}
    </span></legend>
    <div className="video-duration-options">{FRAMES.map(([n, label]) => <button key={n} type="button"
      aria-pressed={value === n} onClick={() => change(n)}><span>{label}</span><small>{n} 帧</small></button>)}</div>
    {hint && <p className="help">{hint}</p>}
  </fieldset>
}
