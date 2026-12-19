import { Expand } from 'lucide-react'
import { api, media } from '../../../api/client'
import type { StepState, WfRun, WfStep } from '../../../api/types'
import { rid } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { STEP_OUTPUT_COPY } from '../agentCopy'
import type { RunAction } from '../WorkflowAssets'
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

export function StepOutput({ run, step, state, disabled, editor, onAct, getRevision }: {
  run: WfRun
  step: WfStep
  state: StepState
  disabled: boolean
  editor: OutputEditor
  onAct?: RunAction
  getRevision?: () => string | undefined
}) {
  const rounds = useStore(s => s.rounds)
  const out = state.output
  const stale = isStaleStepOutput(state)
  const partial = partialStepProgress(state)
  const script = step.type === 'llm_script'
  const video = step.type === 'h3_prompt'
  const entries = script ? out.scenes : video ? out.items : undefined
  const webSummary = step.type === 'web_asset_fetch' ? webQuerySummary(out) : ''

  const openRoundLightbox = async (id: string, ids: string[]) => {
    const store = useStore.getState()
    if (!store.rounds.some(x => x.id === id)) await store.loadRounds()
    if (useStore.getState().rounds.some(x => x.id === id)) {
      useStore.getState().openSheet('lightbox', { id, ids })
    }
  }

  function choose(shotId: string, round: string | null) {
    const version = state.output_version
    if (!onAct || !version) return
    return onAct(() => api.wf.adoptScene(run.id, step.id, {
      shot_id: shotId, round_id: round, if_output_version: version,
      if_revision: getRevision?.() ?? run.editor_revision,
    }), round ? STEP_OUTPUT_COPY.choiceSaved : STEP_OUTPUT_COPY.choiceCleared)
  }

  function sceneActions(index: number) {
    const row = out.items?.[index]
    const shotId = row?.source_shot_id
    if (!onAct || !state.output_version || typeof shotId !== 'string' || !shotId) return null
    const shot = row.scene_index || index + 1
    const pick = () => useStore.getState().openSheet('picker', {
      slot: step.type === 'video_gen' ? 'video' : 'image',
      onPick: (selected: { id: string }) => choose(shotId, selected.id),
    })
    return (
      <div className="row wrap out-choices">
        {!stale && state.status === 'done' && (
          <button type="button" className="btn sm" disabled={disabled} aria-label={STEP_OUTPUT_COPY.pickForShot(shot)} onClick={pick}>
            {STEP_OUTPUT_COPY.choose}
          </button>
        )}
        {row.adopted && (
          <button type="button" className="btn sm ghost" disabled={disabled} aria-label={STEP_OUTPUT_COPY.clearChoice(shot)}
            onClick={() => choose(shotId, null)}>
            {STEP_OUTPUT_COPY.resetChoice}
          </button>
        )}
      </div>
    )
  }

  const thumbs = (ids: string[]) => (
    <div className="out-grid">
      {ids.map((id, index) => {
        const r = rounds.find(x => x.id === id)
        const item = out.items?.[index]
        const caption = <figcaption>{rid(id)}{item?.adopted && <span className="tag ok">{STEP_OUTPUT_COPY.adopted}</span>}</figcaption>
        return (
          <figure key={item?.source_shot_id || `${id}:${index}`}>
            {r ? (
              <button
                type="button" className="out-open" aria-label={STEP_OUTPUT_COPY.previewRound(r.kind, rid(id))}
                onClick={() => void openRoundLightbox(id, ids)}
              >
                <span className="out-media">
                  <img src={media.thumb(r)} alt="" />
                  <span className="out-zoom" aria-hidden="true"><Expand size={13} /></span>
                </span>
                {caption}
              </button>
            ) : <div className="missing">{caption}</div>}
            {sceneActions(index)}
          </figure>
        )
      })}
    </div>
  )

  if (Array.isArray(entries)) {
    const version = state.review_version
    const accept = version && onAct
      ? () => onAct(() => api.wf.acceptReview(run.id, step.id, { if_review_version: version }), STEP_OUTPUT_COPY.acceptedReview)
      : undefined
    return (
      <ShotOutputs
        onAcceptReview={accept}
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
      {stale && <div className="warnbox">{STEP_OUTPUT_COPY.staleWarning}</div>}
      {partial && (
        <div className={state.status === 'running' ? 'help' : 'warnbox'}>
          {state.status === 'running'
            ? STEP_OUTPUT_COPY.partialRunning(partial.completed, partial.total)
            : STEP_OUTPUT_COPY.partialPaused(partial.completed, partial.total)}
        </div>
      )}
      {state.pending_adoptions?.map(({ shot_id, round_id }) => (
        <div key={shot_id} className="row wrap out-choices">
          <span className="help">{STEP_OUTPUT_COPY.pendingChoice(rid(round_id))}</span>
          {onAct && state.output_version && (
            <button type="button" className="btn sm ghost" disabled={disabled}
              aria-label={STEP_OUTPUT_COPY.cancelPendingChoice(rid(round_id))}
              onClick={() => choose(shot_id, null)}>
              {STEP_OUTPUT_COPY.resetChoice}
            </button>
          )}
        </div>
      ))}
      {webSummary && <p className="help" data-user-content="">{webSummary}</p>}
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
