import { useCallback, useId, useState } from 'react'
import type { ComfyPreset, Lora, WfRun, WfStep } from '../../api/types'
import { videoOffloadMode } from '../../api/types'
import { dedupeImageModelOptions, describeDiffusersModel, DIFFUSERS_MODEL_PLACEHOLDER, DIFFUSERS_NODE_GUIDE } from '../../lib/modelHint'
import { cx, rid } from '../../lib/util'
import { comfyDraftFields, comfyPayload, useStore } from '../../store/store'
import { ComfyFields } from '../../ui/ComfyFields'
import { FramePresets, SamplingFields, SizePresets, VideoModes } from '../../ui/GenerationFields'
import { LoraField } from '../../ui/LoraField'
import { NumericInput } from '../../ui/NumericInput'
import { OffloadField } from '../../ui/OffloadField'
import { Field, Slider, Toggle } from '../../ui/Overlay'
import { AGENT_COPY as C } from './agentCopy'
import { AssetInputs, GalleryItems, type DraftFiles, type RunAction } from './WorkflowAssets'
import { accepts, activeFields, autoChainEnabled, hasTemplateExpr, normalizeMultiSource, PORT_LABELS, setSource } from './workflowGraph'
import type { StepUpdate } from './workspace/workflowTypes'

type ConfigUpdater = WfStep['config'] | ((prevConfig: WfStep['config']) => WfStep['config'])
type Patch = (update: ConfigUpdater) => void
type FieldProps = { config: WfStep['config']; patch: Patch }

function Options({ label, value, choices, change }: {
  label: string; value: string; choices: string[][]; change: (value: string) => void
}) {
  return (
    <div className="chips" role="group" aria-label={label}>
      {choices.map(([id, name]) => (
        <button
          type="button"
          key={id}
          className={cx('chip', value === id && 'on')}
          aria-pressed={value === id}
          onClick={() => change(id)}
        >
          {name}
        </button>
      ))}
    </div>
  )
}

function IdList({ label, ids, change }: { label: string; ids: string[]; change: (ids: string[]) => void }) {
  const [editing, setEditing] = useState<string | null>(null)
  return (
    <Field label={label}>
      <input
        type="text"
        value={editing ?? ids.join(', ')}
        placeholder="逗号分隔"
        onChange={e => {
          setEditing(e.target.value)
          change(e.target.value.split(/[,，\s]+/).filter(Boolean))
        }}
        onBlur={() => setEditing(null)}
      />
    </Field>
  )
}

function SceneIndexField({ value, change }: { value: number | null | undefined; change: (next: number | null) => void }) {
  return (
    <Field label="指定镜头" hint="默认运行全部镜头；选序号只跑单个镜头">
      <select value={value == null ? '' : String(value)} onChange={e => change(e.target.value ? Number(e.target.value) : null)}>
        <option value="">全部镜头</option>
        {[1, 2, 3, 4, 5, 6, 7, 8].map(n => <option key={n} value={n}>仅第 {n} 镜</option>)}
      </select>
    </Field>
  )
}

function RuntimeField({ value, change }: { value: string; change: (endpoint: string) => void }) {
  const sessions = useStore(s => s.status?.colab.sessions)
  const gpus = useStore(s => s.cfg?.gpus)
  const held = (sessions || []).filter(s => s.endpoint && gpus?.some(g => g.id === s.gpu.toUpperCase()))
  return (
    <Field label="运行 GPU">
      <select value={value} onChange={e => change(e.target.value)}>
        <option value="">自动选择已持有 GPU</option>
        {value && !held.some(s => s.endpoint === value) && <option value={value}>当前不可用 · {value}</option>}
        {held.map(s => <option key={s.endpoint} value={s.endpoint}>{s.gpu} · {s.name} · {s.endpoint}</option>)}
      </select>
      {sessions && !held.length && <small className="help">当前没有已持有的 GPU</small>}
    </Field>
  )
}

function ImageModel({ config, patch }: FieldProps) {
  const cfg = useStore(s => s.cfg)
  const recent = useStore(s => s.status?.recent_models)
  const saved = useStore(s => s.status?.comfy_presets)
  const listId = useId()
  const comfy = comfyDraftFields(config.comfy)
  const applyPreset = (p: ComfyPreset) => patch({
    comfy: comfyPayload(comfyDraftFields(p)),
    width: p.width,
    height: p.height,
    steps: p.steps,
    cfg: p.cfg,
    loras: p.loras,
  })
  const feedback = describeDiffusersModel(String(config.model ?? ''), cfg?.image_models)

  return (
    <>
      <Options
        label="生图引擎"
        value={config.engine || 'diffusers'}
        choices={[['diffusers', 'Diffusers'], ['comfyui', 'ComfyUI']]}
        change={engine => patch({ engine })}
      />
      {config.engine !== 'comfyui' ? (
        <>
          <Field label="生图模型" hint="HF 仓库 ID / 链接 / 内置名">
            <input
              type="text"
              list={listId}
              value={config.model ?? ''}
              placeholder={DIFFUSERS_MODEL_PLACEHOLDER}
              onChange={e => patch({ model: e.target.value })}
            />
            <datalist id={listId}>
              {dedupeImageModelOptions(cfg?.image_models, recent).map(m => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </datalist>
          </Field>
          <p className={cx('help', feedback.warn && 'warn-text')}>
            {feedback.warn ? feedback.text : DIFFUSERS_NODE_GUIDE}
          </p>
        </>
      ) : (
        <>
          <Field label="组合方案">
            <select
              value=""
              onChange={e => {
                const p = [...(saved || []), ...(cfg?.comfy.builtin_presets || [])].find(item => item.id === e.target.value)
                if (p) applyPreset(p)
              }}
            >
              <option value="">选择组合方案</option>
              {[...(saved || []), ...(cfg?.comfy.builtin_presets || [])].map(p => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </select>
          </Field>
          <details className="fold">
            <summary>ComfyUI 模型与采样器</summary>
            <ComfyFields
              draft={comfy}
              patch={({ steps, cfg: nextCfg, ...changes }) => patch(prevCfg => ({
                ...prevCfg,
                comfy: comfyPayload({ ...comfyDraftFields(prevCfg.comfy), ...changes }),
                ...(steps !== undefined && { steps }),
                ...(nextCfg !== undefined && { cfg: nextCfg }),
              }))}
            />
          </details>
        </>
      )}
    </>
  )
}

function VideoParameters({ config, patch, type }: FieldProps & { type: 'h3_prompt' | 'video_gen' }) {
  const modes = useStore(s => s.cfg?.video_workflows || [])
  const videoModels = useStore(s => s.cfg?.video_models || [])
  const catalog = useStore(s => s.wfData?.step_catalog)
  const open = useStore(s => s.openSheet)
  const modelListId = useId()
  const ref = config.workflow === 'ref2va'
  const tail = config.workflow === 'fl2va'
  const videoFrom = activeFields({ type, config }, catalog).some(([field]) => field === 'video_from') && config.video_from
  const field = tail ? 'last_frame_round_id' : 'video_round_id'
  const id = config[field]
  const autoChainOn = autoChainEnabled(config)

  return (
    <>
      <VideoModes options={modes} value={config.workflow} change={workflow => patch({ workflow })} />
      <FramePresets value={config.num_frames} change={num_frames => patch({ num_frames })} />
      {type === 'video_gen' && (
        <Field label="视频模型" hint="内置名或 HF 仓库 ID">
          <input
            type="text"
            list={modelListId}
            value={config.model ?? 'minimax-h3'}
            placeholder="minimax-h3"
            onChange={e => patch({ model: e.target.value })}
          />
          <datalist id={modelListId}>
            {videoModels.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
          </datalist>
        </Field>
      )}
      <SceneIndexField value={config.scene_index} change={scene_index => patch({ scene_index })} />
      {type === 'video_gen' && (
        <Toggle
          on={autoChainOn}
          onChange={enabled => patch(prevCfg => ({
            ...prevCfg,
            auto_chain: {
              ...(typeof prevCfg.auto_chain === 'object' && prevCfg.auto_chain ? prevCfg.auto_chain : {}),
              enabled,
              from: 'previous_segment',
            },
          }))}
          title="从上游参考视频节点自动抽末帧作为本段首帧"
        >
          自动续接上一段末帧
        </Toggle>
      )}
      {(tail || (ref && !videoFrom)) && (
        <div className="row wrap">
          <button
            type="button"
            className="btn sm"
            onClick={() => open('picker', {
              slot: tail ? 'image' : 'video',
              onPick: (r: { id: string }) => patch({ [field]: r.id }),
            })}
          >
            {id ? `更换${tail ? '尾帧' : '视频'} ${rid(id)}` : tail ? '从作品库选尾帧' : '从作品库选视频'}
          </button>
          {id && <button type="button" className="btn sm ghost" onClick={() => patch({ [field]: '' })}>移除</button>}
        </div>
      )}
      {ref && (videoFrom || config.video_round_id) && (
        <Field label="参考视频用途">
          <select value={config.video_task || 'edit'} onChange={e => patch({ video_task: e.target.value })}>
            <option value="edit">翻修原片</option>
            <option value="continue">续拍下一段</option>
            <option value="motion">白模 + 人设</option>
          </select>
        </Field>
      )}
    </>
  )
}

function loraRows(raw: unknown): Lora[] {
  if (!Array.isArray(raw)) return []
  return raw.flatMap(row => {
    if (typeof row === 'string') return [{ repo_id: row, weight_name: '', scale: 1 }]
    if (!row || typeof row !== 'object') return []
    return [{
      repo_id: String(row.url || row.repo_id || ''),
      weight_name: String(row.weight_name || ''),
      scale: Number.isFinite(Number(row.scale)) && row.scale != null ? Number(row.scale) : 1,
      ...(typeof row.revision === 'string' && { revision: row.revision }),
    }]
  })
}

function Generation({ config, patch, video, steps, disabled }: FieldProps & { video: boolean; steps?: WfStep[]; disabled: boolean }) {
  const limits = useStore(s => s.cfg?.limits)
  const hasScenesSource = !video && Boolean(String(config.scenes_from || '').trim())
  const upstreamScript = hasScenesSource && config.scene_index == null
    ? steps?.find(
      s => s.id === config.scenes_from
        && s.type === 'llm_script'
        && s.enabled
        && (s.config.output_format || 'storyboard') !== 'text',
    )
    : undefined
  const scriptScenes = typeof upstreamScript?.config.scene_count === 'number' ? upstreamScript.config.scene_count : undefined
  const maxScenesVal = typeof config.max_scenes === 'number' ? config.max_scenes : 8
  const truncatesScript = scriptScenes !== undefined && maxScenesVal < scriptScenes

  return (
    <>
      {video ? (
        <VideoParameters config={config} patch={patch} type="video_gen" />
      ) : (
        <>
          <ImageModel config={config} patch={patch} />
          <Field label="提示词模板">
            <textarea rows={2} value={config.prompt_template} onChange={e => patch({ prompt_template: e.target.value })} />
          </Field>
          {hasScenesSource && config.scene_index == null && (
            <Field label={C.nodeFields.maxScenesLabel}>
              <Slider label={C.nodeFields.maxScenesLabel} min={1} max={8} value={maxScenesVal} onChange={max_scenes => patch({ max_scenes })} />
            </Field>
          )}
          {truncatesScript && (
            <div className="warnbox node-field-warn" role="status">
              <span>{C.nodeFields.maxScenesTruncate(maxScenesVal, scriptScenes)}</span>
              {!disabled && (
                <button type="button" className="btn sm" onClick={() => patch({ max_scenes: scriptScenes })}>
                  {C.nodeFields.syncMaxScenes(scriptScenes)}
                </button>
              )}
            </div>
          )}
        </>
      )}
      <div className="field">
        <span className="fl">画幅 <b className="tabular">{config.width} × {config.height}</b></span>
        <SizePresets video={video} width={config.width} height={config.height} change={(width, height) => patch({ width, height })} />
      </div>
      <RuntimeField value={config.runtime_endpoint || ''} change={runtime_endpoint => patch({ runtime_endpoint })} />
      <details className="fold node-sampling">
        <summary>
          {C.nodeFields.samplingSummary(
            config.steps,
            config.cfg,
            !video && config.scene_index == null ? maxScenesVal : undefined,
          )}
        </summary>
        <div className="g2">
          {(['width', 'height'] as const).map((key, i) => {
            const currentValue = typeof config[key] === 'number' ? config[key] : undefined
            return (
              <Field key={key} label={i ? '高' : '宽'}>
                <NumericInput
                  integer
                  value={currentValue}
                  emptyValue={currentValue}
                  min={limits?.size_min}
                  max={limits?.size_max}
                  step={limits?.size_step}
                  onCommit={value => { if (value !== undefined) patch({ [key]: value }) }}
                />
              </Field>
            )
          })}
        </div>
        <SamplingFields video={video} steps={config.steps} cfg={config.cfg} limits={limits} change={patch} />
        <Field label="种子">
          <NumericInput
            integer
            min={-1}
            emptyValue={-1}
            value={typeof config.seed === 'number' ? config.seed : -1}
            onCommit={value => patch({ seed: value ?? -1 })}
          />
        </Field>
        <Field label="负面提示词">
          <textarea rows={2} value={config.negative || ''} onChange={e => patch({ negative: e.target.value })} />
        </Field>
        {!video && (
          <>
            <SceneIndexField value={config.scene_index} change={scene_index => patch({ scene_index })} />
            <Field label="提示词前缀">
              <input type="text" value={config.prompt_prefix || ''} onChange={e => patch({ prompt_prefix: e.target.value })} />
            </Field>
            {(!hasScenesSource || config.scene_index != null) && (
              <Field label={C.nodeFields.maxScenesLabel}>
                <Slider label={C.nodeFields.maxScenesLabel} min={1} max={8} value={maxScenesVal} onChange={max_scenes => patch({ max_scenes })} />
              </Field>
            )}
          </>
        )}
        {video && (
          <Field label="自定义帧数">
            <NumericInput
              integer
              value={typeof config.num_frames === 'number' ? config.num_frames : undefined}
              emptyValue={typeof config.num_frames === 'number' ? config.num_frames : undefined}
              min={limits?.frames_min}
              max={limits?.frames_max}
              onCommit={value => { if (value !== undefined) patch({ num_frames: value }) }}
            />
          </Field>
        )}
      </details>
      <LoraField
        target={{ mode: video ? 'video' : 'image', engine: config.engine, model: config.model, comfy: config.comfy }}
        value={loraRows(config.loras)}
        onChange={loras => patch({ loras })}
      />
      {video && (
        <OffloadField
          kind="video"
          mode={videoOffloadMode(config)}
          precision={config.h3_precision || 'bf16'}
          onChange={h3_precision => patch({ h3_precision, offload_mode: 'auto', auto_offload: true })}
        />
      )}
    </>
  )
}

export function NodeFields({ step, steps, disabled, onUpdateStep, run, local, onAct }: {
  step: WfStep
  steps?: WfStep[]
  disabled: boolean
  onUpdateStep: (updater: StepUpdate) => void
  run?: WfRun
  local?: DraftFiles
  onAct?: RunAction
}) {
  const defaults = useStore(s => s.wfData?.step_catalog.find(c => c.type === step.type)?.default_config)
  const limits = useStore(s => s.cfg?.limits)
  const config = { ...defaults, ...step.config }

  // Functional updates prevent same-tick sibling mutations or async picker callbacks from clobbering each other.
  const patch: Patch = useCallback(update => {
    if (disabled) return
    onUpdateStep(prev => {
      const nextConfig = typeof update === 'function'
        ? update(prev.config)
        : { ...prev.config, ...update }
      return { ...prev, config: nextConfig }
    })
  }, [disabled, onUpdateStep])

  const instruction = (label: string) => (
    <Field label={label}>
      <textarea rows={3} value={config.instruction ?? ''} onChange={e => patch({ instruction: e.target.value })} />
    </Field>
  )

  let body
  switch (step.type) {
    case 'asset_input':
      body = (
        <>
          <Options
            label="资产角色"
            value={config.role}
            choices={[['character', '角色人设'], ['style', '风格参考'], ['scene', '场景参考']]}
            change={role => patch({ role })}
          />
          <AssetInputs step={step} local={local} onAct={onAct} run={run} change={round_ids => patch({ round_ids })} />
          <Field label="素材备注">
            <input type="text" value={config.note || ''} onChange={e => patch({ note: e.target.value })} />
          </Field>
          <details className="fold">
            <summary>按作品编号选择</summary>
            <IdList label="画廊作品编号" ids={config.round_ids || []} change={round_ids => patch({ round_ids })} />
          </details>
        </>
      )
      break
    case 'llm_script':
      body = (
        <>
          <Options
            label="输出格式"
            value={config.output_format}
            choices={[['storyboard', '结构化分镜'], ['text', '纯文本']]}
            change={output_format => patch({ output_format })}
          />
          <Field label="镜头数">
            <Slider label="镜头数" min={1} max={8} value={config.scene_count} onChange={scene_count => patch({ scene_count })} />
          </Field>
          {instruction('导演指令')}
        </>
      )
      break
    case 'web_asset_fetch': {
      const rawUrl = String(config.url || '').trim()
      const hasUrl = Boolean(rawUrl) && !hasTemplateExpr(rawUrl)
      const hasScenes = Boolean(String(config.scenes_from || '').trim())
      const queryLabel = hasScenes && !hasUrl ? C.nodeFields.webFallbackQueryLabel : C.nodeFields.webQueryLabel
      const queryHint = hasUrl
        ? C.nodeFields.webQueryIgnoredByUrl
        : hasScenes
          ? C.nodeFields.webQueryFallbackHint
          : C.nodeFields.webQueryActiveHint
      const urlHint = hasUrl ? C.nodeFields.webUrlActiveHint : C.nodeFields.webUrlHint
      body = (
        <>
          <p className="help node-source-mode">
            {hasUrl
              ? C.nodeFields.webSourceModeUrl
              : hasScenes
                ? C.nodeFields.webSourceModeScenes
                : C.nodeFields.webSourceModeQuery}
          </p>
          <Field label={queryLabel} hint={queryHint}>
            <input type="text" value={config.search_query || ''} onChange={e => patch({ search_query: e.target.value })} />
          </Field>
          {hasScenes && !hasUrl && !disabled && (
            <button type="button" className="btn sm ghost" onClick={() => patch({ scenes_from: '' })}>
              {C.nodeFields.webUseQueryOnly}
            </button>
          )}
          <Field label={C.nodeFields.webUrlLabel} hint={urlHint}>
            <input type="url" placeholder={C.nodeFields.webUrlPlaceholder} value={config.url || ''} onChange={e => patch({ url: e.target.value })} />
          </Field>
          <Field label="最多张数">
            <Slider label="最多张数" min={1} max={limits?.refs_max ?? 6} value={config.max_images} onChange={max_images => patch({ max_images })} />
          </Field>
          {instruction('选图要求')}
        </>
      )
      break
    }
    case 'h3_prompt':
      body = (
        <>
          <VideoParameters config={config} patch={patch} type="h3_prompt" />
          {instruction('运镜与声音指令')}
        </>
      )
      break
    case 'image_gen':
    case 'video_gen':
      body = <Generation config={config} patch={patch} video={step.type === 'video_gen'} steps={steps} disabled={disabled} />
      break
    case 'video_stitch':
      body = (
        <>
          <GalleryItems ids={config.clip_round_ids || []} videos change={clip_round_ids => patch({ clip_round_ids })} />
          <IdList label="指定片段编号" ids={config.clip_round_ids || []} change={clip_round_ids => patch({ clip_round_ids })} />
          <Options label="转场" value={config.transition} choices={[['cut', '硬切'], ['fade', '淡入淡出']]} change={transition => patch({ transition })} />
          {config.transition === 'fade' && (
            <Field label="转场秒数">
              <NumericInput
                min={0.1}
                max={1.5}
                step={0.05}
                emptyValue={0.35}
                value={typeof config.fade_s === 'number' ? config.fade_s : 0.35}
                onCommit={value => patch({ fade_s: value ?? 0.35 })}
              />
            </Field>
          )}
          <div className="field">
            <span className="fl">成片画幅</span>
            <SizePresets
              video
              width={config.target_width}
              height={config.target_height}
              change={(target_width, target_height) => patch({ target_width, target_height })}
            />
          </div>
          <div className="g2">
            {([
              ['target_width', '成片宽', 256, 4096],
              ['target_height', '成片高', 256, 4096],
              ['fps', '帧率', 12, 60],
            ] as const).map(([key, label, min, max]) => {
              const currentValue = typeof config[key] === 'number' ? config[key] : undefined
              return (
                <Field key={key} label={label}>
                  <NumericInput
                    integer
                    min={min}
                    max={max}
                    value={currentValue}
                    emptyValue={currentValue}
                    onCommit={value => { if (value !== undefined) patch({ [key]: value }) }}
                  />
                </Field>
              )
            })}
          </div>
        </>
      )
      break
  }

  return (
    <fieldset
      className={cx('node-fields', (step.type === 'video_gen' || step.type === 'h3_prompt') && 'video-mode')}
      disabled={disabled}
      aria-label={`${step.name}参数`}
    >
      {body}
    </fieldset>
  )
}

export function sourceAssetCount(source: WfStep, run?: WfRun): number | null {
  if (!run) return null
  const out = run.step_states[source.id]?.output
  if (source.type === 'asset_input') {
    const outFiles = Array.isArray(out?.asset_files) && out.asset_files.length ? out.asset_files : null
    const cfgFiles = Array.isArray(source.config.asset_files) ? source.config.asset_files : []
    const outRids = Array.isArray(out?.round_ids) && out.round_ids.length ? out.round_ids : null
    const cfgRids = Array.isArray(source.config.round_ids) ? source.config.round_ids : []
    return (outFiles ?? cfgFiles).length + (outRids ?? cfgRids).length
  }
  if (source.type === 'web_asset_fetch') {
    if (Array.isArray(out?.images)) return out.images.length
    return typeof out?.count === 'number' ? out.count : null
  }
  if (source.type === 'image_gen' || source.type === 'video_gen') {
    if (Array.isArray(out?.round_ids)) return out.round_ids.length
    if (Array.isArray(out?.items)) return out.items.length
    return null
  }
  if (source.type === 'video_stitch') return out?.final_round_id ? 1 : null
  return null
}

// The step rail provides the same connections as direct manipulation on the canvas.
export function SourceFields({ steps, step, run, disabled, onUpdateStep }: {
  steps: WfStep[]
  step: WfStep
  run?: WfRun
  disabled: boolean
  onUpdateStep: (updater: StepUpdate) => void
}) {
  const catalog = useStore(s => s.wfData?.step_catalog)
  return (
    <fieldset className="node-fields" disabled={disabled} aria-label="节点输入">
      {activeFields(step, catalog).map(([field, spec]) => {
        const label = PORT_LABELS[field] ?? field
        const value = step.config[field]
        const sources = steps.filter(s => accepts(step, field, s, catalog))
        const change = (id: string, previous?: string) =>
          onUpdateStep(prev => setSource(prev, { step: prev.id, field, source: previous }, id, catalog))
        if (spec.multiple) {
          const selected = normalizeMultiSource(value)
          const unit = field === 'clips_from' ? 'video' : 'image'
          const hint = field === 'clips_from' ? C.board.sourceOrderHint.clips : C.board.sourceOrderHint.refs
          return (
            <div className="field" key={field}>
              <span className="fl">{label}<span className="dim">{hint}</span></span>
              <div className="chips">
                {sources.map(s => {
                  const index = selected.indexOf(s.id)
                  const count = sourceAssetCount(s, run)
                  const countLabel = count !== null ? C.board.sourceCount(count, unit) : undefined
                  const aria = index >= 0
                    ? C.board.sourceSelectedAria(s.name, index + 1, countLabel)
                    : C.board.sourceUnselectedAria(s.name, selected.length + 1, countLabel)
                  return (
                    <button
                      key={s.id}
                      type="button"
                      className={cx('chip', index >= 0 && 'on')}
                      aria-pressed={index >= 0}
                      aria-label={aria}
                      title={aria}
                      onClick={() => (index >= 0 ? change('', s.id) : change(s.id))}
                    >
                      {index >= 0 && <span className="chip-order">{C.board.sourceOrder(index + 1)}</span>}
                      <span>{s.name}</span>
                      {countLabel && <span className="chip-count">({countLabel})</span>}
                    </button>
                  )
                })}
                {!sources.length && (
                  <span className="dim">{field === 'clips_from' ? '还没有视频片段节点' : '还没有参考图节点'}</span>
                )}
              </div>
            </div>
          )
        }
        return (
          <Field key={field} label={`${label}来源`}>
            <select value={value || ''} onChange={e => change(e.target.value)}>
              <option value="">未连接</option>
              {value && !sources.some(s => s.id === value) && <option value={value}>{value}（来源不可用）</option>}
              {sources.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          </Field>
        )
      })}
    </fieldset>
  )
}
