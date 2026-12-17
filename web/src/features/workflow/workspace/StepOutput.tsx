import { Expand } from 'lucide-react'
import { media } from '../../../api/client'
import type { StepState, WfRun, WfStep } from '../../../api/types'
import { rid } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { STEP_OUTPUT_COPY } from '../agentCopy'
import { ShotOutputs } from './ShotOutputs'
import type { OutputEditor } from './workflowTypes'

export function StepOutput({ run, step, state, disabled, editor }: {
  run: WfRun
  step: WfStep
  state: StepState
  disabled: boolean
  editor: OutputEditor
}) {
  const rounds = useStore(s => s.rounds)
  const out = state.output
  const script = step.type === 'llm_script'
  const video = step.type === 'h3_prompt'
  const entries = script ? out.scenes : video ? out.items : undefined

  const openRoundLightbox = async (id: string, ids: string[]) => {
    const store = useStore.getState()
    if (!store.rounds.some(x => x.id === id)) await store.loadRounds()
    if (useStore.getState().rounds.some(x => x.id === id)) {
      useStore.getState().openSheet('lightbox', { id, ids })
    }
  }

  const thumbs = (ids: string[]) => (
    <div className="out-grid">
      {ids.map(id => {
        const r = rounds.find(x => x.id === id)
        return r ? (
          <figure key={id}>
            <button
              type="button"
              className="out-open"
              aria-label={STEP_OUTPUT_COPY.previewRound(r.kind, rid(id))}
              onClick={() => void openRoundLightbox(id, ids)}
            >
              <span className="out-media">
                <img src={media.thumb(r)} alt="" />
                <span className="out-zoom" aria-hidden="true"><Expand size={13} /></span>
              </span>
              <figcaption>{rid(id)}</figcaption>
            </button>
          </figure>
        ) : (
          <figure key={id} className="missing">
            <figcaption>{rid(id)}</figcaption>
          </figure>
        )
      })}
    </div>
  )

  if (Array.isArray(entries)) {
    return (
      <ShotOutputs
        runId={run.id}
        stepId={step.id}
        shots={entries}
        field={script ? 'keyframe_prompt' : 'video_prompt'}
        styleBible={script ? out.style_bible : undefined}
        disabled={disabled}
        editor={editor}
      />
    )
  }

  const assetImages = step.type === 'web_asset_fetch' && Array.isArray(out.images)
    ? (out.images as { filename: string; title: string }[])
    : null
  const assetItems = assetImages?.map(im => ({
    src: media.asset(run.id, im.filename),
    thumb: media.assetThumb(run.id, im.filename),
    title: im.title || im.filename,
    download: media.asset(run.id, im.filename),
  }))

  return (
    <div className="step-out">
      <span className="lbl">{STEP_OUTPUT_COPY.label}</span>
      {script && out.format === 'text' && <pre className="logbox sm" data-user-content="">{out.text}</pre>}
      {assetImages && assetItems && (
        <div className="out-grid">
          {assetImages.map((im, idx) => (
            <figure key={im.filename}>
              <button
                type="button"
                className="out-open"
                aria-label={STEP_OUTPUT_COPY.previewAsset(idx + 1)}
                onClick={() => useStore.getState().openSheet('lightbox', { items: assetItems, index: idx })}
              >
                <span className="out-media">
                  <img src={media.assetThumb(run.id, im.filename)} alt="" />
                  <span className="out-zoom" aria-hidden="true"><Expand size={13} /></span>
                </span>
                <figcaption data-user-content="">{im.title}</figcaption>
              </button>
            </figure>
          ))}
        </div>
      )}
      {(step.type === 'image_gen' || step.type === 'video_gen') && Array.isArray(out.round_ids) && thumbs(out.round_ids)}
      {step.type === 'video_stitch' && out.final_round_id && (
        <p className="help">{STEP_OUTPUT_COPY.stitched(out.clip_count, out.duration_s, rid(out.final_round_id))}</p>
      )}
      {step.type === 'asset_input' && <p className="help">{STEP_OUTPUT_COPY.assets}</p>}
    </div>
  )
}
