import { media } from '../../../api/client'
import type { StepState, WfRun, WfStep } from '../../../api/types'
import { rid } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { STEP_OUTPUT_COPY } from '../agentCopy'
import { ShotOutputs } from './ShotOutputs'
import { isStaleStepOutput, partialStepProgress, type OutputEditor } from './workflowTypes'

function webQuerySummary(out: Record<string, unknown>): string {
  const mode = typeof out.query_mode === 'string' ? out.query_mode : ''
  const queries = Array.isArray(out.used_queries)
    ? out.used_queries.filter((q): q is string => typeof q === 'string' && q.length > 0)
    : []
  const preview = queries.length > 3 ? `${queries.slice(0, 3).join(' / ')} …` : queries.join(' / ')
  if (mode === 'direct_url') return STEP_OUTPUT_COPY.webQueryDirect
  if (mode === 'scenes' && preview) return STEP_OUTPUT_COPY.webQueryScenes(preview)
  if (mode === 'fallback_query' && queries.length) return STEP_OUTPUT_COPY.webQueryFallback(queries[queries.length - 1])
  if (mode === 'search_query' && preview) return STEP_OUTPUT_COPY.webQueryCustom(preview)
  return ''
}

export function StepOutput({ run, step, state, disabled, editor }: {
  run: WfRun
  step: WfStep
  state: StepState
  disabled: boolean
  editor: OutputEditor
}) {
  const rounds = useStore(s => s.rounds)
  const out = state.output
  const stale = isStaleStepOutput(state)
  const partial = partialStepProgress(state)
  const script = step.type === 'llm_script'
  const video = step.type === 'h3_prompt'
  const entries = script ? out.scenes : video ? out.items : undefined
  const webSummary = step.type === 'web_asset_fetch' ? webQuerySummary(out) : ''

  const thumbs = (ids: string[]) => (
    <div className="out-grid">
      {ids.map(id => {
        const r = rounds.find(x => x.id === id)
        return r ? (
          <figure key={id}>
            <img src={media.thumb(r)} alt="" />
            <figcaption>{rid(id)}</figcaption>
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
        stale={stale}
        disabled={disabled}
        editor={editor}
      />
    )
  }

  return (
    <div className="step-out">
      <span className="lbl">{STEP_OUTPUT_COPY.label}</span>
      {stale && <div className="warnbox">{STEP_OUTPUT_COPY.staleWarning}</div>}
      {partial && (
        <div className={state.status === 'running' ? 'help' : 'warnbox'}>
          {state.status === 'running'
            ? STEP_OUTPUT_COPY.partialRunning(partial.completed, partial.total)
            : STEP_OUTPUT_COPY.partialPaused(partial.completed, partial.total)}
        </div>
      )}
      {webSummary && <p className="help" data-user-content="">{webSummary}</p>}
      {script && out.format === 'text' && <pre className="logbox sm" data-user-content="">{out.text}</pre>}
      {step.type === 'web_asset_fetch' && Array.isArray(out.images) && (
        <div className="out-grid">
          {(out.images as { filename: string; title: string }[]).map(im => (
            <figure key={im.filename}>
              <img src={media.assetThumb(run.id, im.filename)} alt="" />
              <figcaption data-user-content="">{im.title}</figcaption>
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
