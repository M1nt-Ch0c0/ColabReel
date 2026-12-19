import {
  GENERATED_VIDEO_FRAME_ALIGNMENT, GENERATED_VIDEO_FRAME_PRESETS, GENERATED_VIDEO_MODELS,
  GENERATED_VIDEO_WORKFLOWS,
} from '../api/generatedCatalog'
import type { ModelInfo, VideoFrameAlignment, VideoFramePreset, VideoWorkflow } from '../api/types'
import { canonicalVideoModelId } from './hfLinks'

export const DEFAULT_VIDEO = GENERATED_VIDEO_MODELS[0]

export interface VideoProfile {
  label: string
  alignment: VideoFrameAlignment
  defaultFrames: number
  presets: readonly VideoFramePreset[]
  workflows: readonly VideoWorkflow[]
  supportsQuantization: boolean
}

/** Legacy catalogs and custom checkpoints use the default video adapter. */
export function videoProfile(raw?: string | null, models: readonly ModelInfo[] = GENERATED_VIDEO_MODELS): VideoProfile {
  const id = canonicalVideoModelId(raw)
  const spec = models.find(item => item.id === id || item.repo?.toLowerCase() === id.toLowerCase())
  const alignment = spec?.frame_alignment ?? GENERATED_VIDEO_FRAME_ALIGNMENT
  const precisions = spec?.precisions ?? DEFAULT_VIDEO.precisions
  return {
    label: spec?.label || id || DEFAULT_VIDEO.label,
    alignment,
    presets: spec?.frame_presets ?? GENERATED_VIDEO_FRAME_PRESETS,
    defaultFrames: spec?.default_frames ?? DEFAULT_VIDEO.default_frames,
    workflows: spec?.workflows ?? GENERATED_VIDEO_WORKFLOWS.map(w => w.id),
    supportsQuantization: precisions.includes('auto_int8') && precisions.includes('bf16'),
  }
}

export function switchVideoModel(profile: VideoProfile, workflow: VideoWorkflow, frames: number) {
  return {
    workflow: profile.workflows.includes(workflow) ? workflow : profile.workflows[0],
    frames: profile.alignment.valid_values.includes(frames) ? frames : profile.defaultFrames,
  }
}

export function alignVideoFrames(
  n: number, framesMin: number, framesMax: number, alignment: VideoFrameAlignment = GENERATED_VIDEO_FRAME_ALIGNMENT,
): number {
  const { step, offset } = alignment
  const minAligned = offset + step * Math.ceil((framesMin - offset) / step)
  const maxAligned = offset + step * Math.floor((framesMax - offset) / step)
  const clamped = Math.min(maxAligned, Math.max(minAligned, Math.round(n)))
  return Math.min(maxAligned, Math.max(minAligned, offset + step * Math.ceil((clamped - offset) / step)))
}

export function videoWindowSeconds(frames: number, alignment: VideoFrameAlignment): number {
  return alignVideoFrames(frames, alignment.min, alignment.max, alignment) / alignment.fps
}
