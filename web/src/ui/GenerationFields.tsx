import { GENERATED_IMAGE_SIZES } from '../api/generatedCatalog'
import { alignVideoFrames, type VideoProfile } from '../lib/videoProfile'
import type { Limits, VideoWorkflow, VideoWorkflowInfo } from '../api/types'
import { cx } from '../lib/util'
import { Field, Seg, Slider } from './Overlay'

export interface SizePreset {
  readonly label: string
  readonly width: number
  readonly height: number
  readonly matchRatio: boolean
}

function gcd(a: number, b: number): number {
  let x = Math.abs(a), y = Math.abs(b)
  while (y) { const t = x % y; x = y; y = t }
  return x || 1
}

function buildSizePresets(rows: readonly { label: string; width: number; height: number }[]): readonly SizePreset[] {
  const seenRatios = new Set<string>()
  return rows.map(row => {
    const g = gcd(row.width, row.height)
    const ratioKey = `${row.width / g}:${row.height / g}`
    const matchRatio = !seenRatios.has(ratioKey)
    seenRatios.add(ratioKey)
    return { ...row, matchRatio }
  })
}

export const IMAGE_SIZES: readonly SizePreset[] = buildSizePresets(GENERATED_IMAGE_SIZES)

export const VIDEO_SIZES: readonly SizePreset[] = [
  { label: '16:9 横', width: 1280, height: 768, matchRatio: true },
  { label: '9:16 竖', width: 768, height: 1280, matchRatio: true },
  { label: '1:1', width: 768, height: 768, matchRatio: true },
  { label: '预览', width: 512, height: 768, matchRatio: false },
]

export function resolveActiveSizePresetIndex(presets: readonly SizePreset[], width: number, height: number): number {
  const exactIndex = presets.findIndex(p => width === p.width && height === p.height)
  if (exactIndex >= 0) return exactIndex
  if (width > 0 && height > 0) {
    return presets.findIndex(p => p.matchRatio && width * p.height === height * p.width)
  }
  return -1
}

export function SizePresets({ video, width, height, change }: {
  video: boolean; width: number; height: number; change: (width: number, height: number) => void
}) {
  const presets = video ? VIDEO_SIZES : IMAGE_SIZES
  const activeIndex = resolveActiveSizePresetIndex(presets, width, height)
  return <div className="chips" role="group" aria-label="画幅">
    {presets.map((p, idx) => {
      const on = idx === activeIndex
      return <button key={p.label} type="button"
        className={cx('chip', on && 'on')} aria-pressed={on}
        data-width={p.width} data-height={p.height}
        title={`${p.width} × ${p.height}`} onClick={() => change(p.width, p.height)}>
        <i className="ar" style={{ width: Math.round(p.width / Math.max(p.width, p.height) * 13), height: Math.round(p.height / Math.max(p.width, p.height) * 13) }} />{p.label}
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
      <Slider label="CFG" min={limits?.cfg_min ?? 1} max={limits?.cfg_max ?? 12} step={0.5} precision={2} value={cfg} onChange={v => change({ cfg: v })} />
    </Field>
  </>
}

export function VideoModes({ options, value, change }: {
  options: VideoWorkflowInfo[]; value: VideoWorkflow; change: (id: VideoWorkflow) => void
}) {
  return <Seg ariaLabel="视频工作流" value={value} options={options} onChange={change} />
}

export function FramePresets({ profile, value, change, hint }: { profile: VideoProfile; value: number; change: (frames: number) => void; hint?: string }) {
  const { alignment } = profile
  const actual = alignVideoFrames(value, alignment.min, alignment.max, alignment)
  const seconds = (frames: number) => (frames / alignment.fps).toFixed(1)
  return <fieldset className="video-options">
    <legend><span className="block-h">时长
      {!profile.presets.some(p => p.frames === value) && <small>当前 {value} 帧 · 约 {seconds(value)} 秒</small>}
    </span></legend>
    {actual !== value && <p className="help">生成时对齐到 {actual} 帧 · 约 {seconds(actual)} 秒</p>}
    <div className="video-duration-options">{profile.presets.map(p => <button key={p.frames} type="button"
      aria-pressed={value === p.frames} onClick={() => change(p.frames)}><span>{p.label}</span><small>{p.frames} 帧</small></button>)}</div>
    {hint && <p className="help">{hint}</p>}
  </fieldset>
}
