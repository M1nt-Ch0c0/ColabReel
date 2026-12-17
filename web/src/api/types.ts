import type { components, paths } from './schema'

// ── Generated OpenAPI Wire Types ─────────────────────────────────────────────
type S = components['schemas']
export type ApiSchemas = S
export type ApiPaths = paths

/** Remove OpenAPI `additionalProperties: true` index signatures while keeping every generated field intact. */
type StripIndex<T> = {
  [K in keyof T as string extends K ? never : number extends K ? never : K]: T[K]
}

export type ErrorEnvelope = S['ErrorEnvelope']
export type ErrorDetails = S['ErrorDetails']
export type ErrorCode = ErrorEnvelope['code']
export type AgentErrorCode = ErrorCode

export type Mode = StripIndex<S['MediaItem']>['kind']
export type Engine = StripIndex<S['QueueJob']>['engine']
export type VideoWorkflow = StripIndex<S['VideoWorkflowInfo']>['id']
export type VideoTask = NonNullable<StripIndex<S['MediaItem']>['video_task']>
export type OffloadMode = StripIndex<S['OffloadInfo']>['id']
export type H3Precision = NonNullable<StripIndex<S['MediaItem']>['h3_precision']>
export type JobStatus = StripIndex<S['QueueJob']>['status']
export type StepType = StripIndex<S['WorkflowStep']>['type']
export type RunStatus = StripIndex<S['WorkflowRun']>['status']
export type StepStatus = StripIndex<S['StepState']>['status']

export type GpuInfo = StripIndex<S['GpuInfo']>
export type ModelInfo = StripIndex<S['ModelInfo']>
export type VideoWorkflowInfo = StripIndex<S['VideoWorkflowInfo']>
export type OffloadInfo = StripIndex<S['OffloadInfo']>
export type ComfyTemplate = StripIndex<S['ComfyTemplate']>
export type Lora = StripIndex<S['Lora']>
export type LoraCheck = S['LoraCheck']
export type LinkSpec = StripIndex<S['ModelLink']>
export type ComfyPreset = StripIndex<S['ComfyPreset']>
export type StudioPreset = Omit<StripIndex<S['StudioPreset']>, 'comfy'> & {
  comfy?: Partial<ComfyConfig<SavedModelLink>> | null
}
export type Limits = StripIndex<S['StudioLimits']>
export type PortCondition = S['PortEqualsCondition'] | S['PortEmptyCondition']
export type PortSpec = S['PortSpec']
export type StepCatalogItem = StripIndex<S['StepCatalogItem']>
export type Config = Omit<S['StudioConfig'], 'gpus' | 'image_models' | 'video_models' | 'video_workflows' | 'video_offload_modes' | 'comfy' | 'studio_presets' | 'workflow_step_catalog' | 'limits' | 'defaults'> & {
  gpus: GpuInfo[]
  image_models: ModelInfo[]
  video_models: ModelInfo[]
  video_workflows: VideoWorkflowInfo[]
  video_offload_modes: OffloadInfo[]
  comfy: {
    templates: ComfyTemplate[]
    samplers: string[]
    schedulers: string[]
    clip_types: string[]
    builtin_presets: ComfyPreset[]
    presets: ComfyPreset[]
  }
  studio_presets: { builtin: StudioPreset[]; custom: StudioPreset[] }
  workflow_step_catalog: StepCatalogItem[]
  limits: Limits
  defaults: Omit<StripIndex<S['StudioDefaults']>, 'image' | 'video'> & {
    image: StripIndex<S['ImageDefaults']>
    video: StripIndex<S['VideoDefaults']> & { h3_precision?: H3Precision }
  }
}

export type Progress = StripIndex<S['JobProgress']>
export type Job = Omit<StripIndex<S['QueueJob']>, 'progress' | 'comfy' | 'stage'> & {
  stage: JobStage | null
  progress: Progress | null
  comfy?: Partial<ComfyConfig<SavedModelLink>> | null
}
export type GenerationResult = Omit<S['GenerationResult'], 'jobs'> & { jobs: Job[] }
export type ColabSession = StripIndex<S['ColabSession']>
export type ResourceReport = S['ResourceReport']
export type GrabOptions = Omit<S['GrabResult'], 'ok'>
export type GenerationCompute = Pick<S['OperationApproval'], 'held_only' | 'wait_for_gpu'> & { grab?: GrabOptions }
export type GpuHealth = StripIndex<S['GpuHealth']>
export type ColabStatus = Omit<StripIndex<S['ColabStatus']>, 'sessions' | 'gpu_health'> & {
  sessions: ColabSession[]
  gpu_health: Record<string, GpuHealth>
}

export type ProxyProfile = S['ProxyInfo']
export type ProxyProfileBody = S['ProfileInput']
export type ProxyTest = S['ProxyTest']
export type ProxyState = S['ProxyState']

export type RefItem = StripIndex<S['RefItem']>
export type RefSlot = StripIndex<S['ReferenceSlot']>
export type VideoReference = StripIndex<S['VideoReference']>
export type References = Omit<S['References'], 'first' | 'last' | 'items' | 'video'> & {
  first: RefSlot
  last: RefSlot
  items: RefItem[]
  video: VideoReference | null
}

export type WorkflowActive = StripIndex<S['RunSummary']>
export type Status = Omit<
  S['StudioStatus'],
  'current' | 'running' | 'queue' | 'history' | 'latest' | 'references' | 'comfy_presets' | 'studio_presets' | 'workflow_active' | 'colab'
> & {
  current: Job | null
  running: Job[]
  queue: Job[]
  history: Job[]
  latest: Round | null
  references: References
  comfy_presets: ComfyPreset[]
  studio_presets: StudioPreset[]
  workflow_active: WorkflowActive | null
  colab: ColabStatus
}
export type Phase = Status['phase']

export type Round = Omit<StripIndex<S['MediaItem']>, 'comfy'> & {
  comfy?: Partial<ComfyConfig<SavedModelLink>> | null
}
export type RoundsStats = S['MediaStats']
export type RoundsResponse = Omit<S['GalleryPage'], 'rounds'> & { rounds: Round[] }
export type Storage = S['Storage']
export type TrashResponse = Omit<S['TrashPage'], 'items'> & { items: Round[] }
export type CleanupBody = S['CleanupInput']
export type CleanupResult = S['Cleanup']
export type CropBox = S['CropRequest']
export type AssetUpload = S['AssetUpload']

export type RewriteBody = S['Rewrite']
export type RewriteResult = S['RewriteResult']
export type ProbeResult = S['ProbeResult']
export type SessionResult = S['Ok']
export type LlmProvider = S['ProviderInfo']
export type LlmKind = LlmProvider['kind']
export type LlmState = S['LlmState']
export type LlmProviderBody = S['ProviderInput']

export type ChatImageRef = S['ChatImageRef']
export type ChatImage = ChatImageRef | (S['ChatImageUpload'] & { size: number })
export type AgentSettings = S['AgentSettings']
export type AgentSettingsPatch = S['AgentSettingsPatch']
export type DshStatus = S['DshStatus'] & {
  min_plugin_version?: string
  plugin_outdated?: boolean
}
export type DshCommandItem = S['DshCommandItem']
export type AgentCommandCall = S['AgentCommandCall']
export type AgentSession = S['AgentSession'] & {
  workflow_name?: string | null
}
export type CreateSessionBody = S['AgentSessionCreate']
export type Shot = S['Shot']
export type ShotEdit = S['ShotEdit']
export type ShotField = ShotEdit['field']
export type ShotConflict = S['ShotConflict']
export type ShotWriteResult = S['ShotWriteResult']
export type RunShotUpdate = S['RunShotUpdate']
export type Proposal = S['Proposal']
export type ProposalAction = S['ProposalAction']
export type RewriteInput = S['InlineRewrite']
export type AgentTelemetry = S['Telemetry']
export type Operation = S['Operation']
export type OperationItem = S['OperationItem']
export type OperationList = S['OperationList']
export type MaskRecord = S['MaskRecord']
export type ComposerContext = S['ComposerContext']
export type ComposerSync = S['ComposerSync']
export type ComposerPrompt = S['ComposerPrompt']
export type ComposerWriteResult = S['ComposerWriteResult']
export type AgentQuestion = S['TimelineQuestion']
export type AgentQuestionAnswer = S['AgentQuestionAnswer']
export type AnswerAgentQuestion = S['AnswerAgentQuestion']
export type AgentQuestionBatch = S['TimelineQuestionBatch']
export type ConversationTimeline = S['ConversationTimeline']
export type WireAgentEvent = S['AgentEvent']

// ── UI & Domain Helper Types ─────────────────────────────────────────────────
export type JobStage = NonNullable<StripIndex<S['QueueJob']>['stage']>

export interface BrushStroke {
  size: number
  points: [number, number][]
}

export interface EditMask {
  source_id: string
  strokes: BrushStroke[]
}

export const h3PrecisionOptions = [
  ['bf16', 'BF16 · 原精度'],
  ['int8_encoder', '仅编码器 INT8'],
  ['int8_denoiser', '仅去噪器 INT8'],
  ['int8_both', '编码器与去噪器 INT8'],
  ['auto_int8', '自动 · 允许 INT8'],
] as const

export function videoOffloadMode(config: { offload_mode?: OffloadMode; auto_offload?: boolean }): OffloadMode {
  return config.offload_mode || (config.auto_offload === false ? 'none' : 'auto')
}

export type SavedModelLink = string | (Partial<LinkSpec> & { raw?: string }) | null

export interface ComfyConfig<Link = string> {
  template: string
  diffusion: Link
  text_encoder: Link
  vae: Link
  sampler: string
  scheduler: string
  clip_type?: string
  denoise?: number
}

export interface LoraTarget {
  mode: Mode
  engine?: Engine
  model?: string
  comfy?: { template?: string; diffusion?: SavedModelLink }
}

export interface GeneratePayload extends GenerationCompute {
  mode: Mode
  prompt: string
  negative: string
  idea?: string
  gpu: string
  gpu_pool: string[]
  poll_rounds: number
  poll_all_proxies: boolean
  runtime_endpoint?: string
  workflow_run_id?: string
  workflow_step_id?: string
  width: number
  height: number
  steps: number
  cfg: number
  seed: number
  count: number
  loras: Lora[]
  has_image: boolean
  engine?: Engine
  model?: string
  chain?: boolean
  comfy?: ComfyConfig
  custom_transformer_repo?: string
  custom_transformer_file?: string
  workflow?: VideoWorkflow
  num_frames?: number
  offload_mode?: OffloadMode
  h3_precision?: H3Precision
  auto_offload?: boolean
  has_last_image?: boolean
  video_reference_id?: string
  video_task?: VideoTask
  edit_mask?: EditMask
  reference_round_ids?: string[]
  last_frame_round_id?: string
  video_round_id?: string
}

// Workflow UI projections derived from generated schema with ergonomic Record<string, any>
// for dynamic per-step config/output editing.
export type WfStep = Omit<StripIndex<S['WorkflowStep']>, 'config' | 'position'> & {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  config: Record<string, any>
  position?: { x: number; y: number }
}
export type WfDef = Omit<StripIndex<S['WorkflowDefinition']>, 'id' | 'description' | 'steps'> & {
  id: string
  description: string
  steps: WfStep[]
}
export type StepState = Omit<StripIndex<S['StepState']>, 'output'> & {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  output: Record<string, any>
}
export type PurgeTrashBody = S['PurgeAllInput'] | S['PurgeIdsInput']
export type ComfyPresetBody = S['ComfyPresetInput']
export type StudioPresetBody = S['StudioPresetInput']
export type WorkflowStepWire =
  | S['AssetInputStep']
  | S['LlmScriptStep']
  | S['WebAssetFetchStep']
  | S['ImageGenerationStep']
  | S['H3PromptStep']
  | S['VideoGenerationStep']
  | S['VideoStitchStep']
export type WorkflowDraftWire = S['WorkflowDraftInput']
export type WorkflowTemplateBody = S['WorkflowTemplateInput']
export type CreateRunBody = S['CreateRunInput']
export type UpdateRunBody = S['UpdateRunInput']
export type UseRoundOptions =
  | boolean
  | { append?: boolean; prepend?: never }
  | { prepend?: boolean; append?: never }

export type WfRun = Omit<StripIndex<S['WorkflowRun']>, 'workflow' | 'step_states' | 'assets'> & {
  workflow: WfDef
  step_states: Record<string, StepState>
  assets: StripIndex<S['WorkflowAsset']>[]
}

const STEP_WIRE_KEYS: Record<StepType, readonly string[]> = {
  asset_input: ['role', 'asset_files', 'round_ids', 'note'],
  llm_script: ['scene_count', 'output_format', 'instruction'],
  web_asset_fetch: ['url', 'search_query', 'scenes_from', 'instruction', 'max_images'],
  image_gen: [
    'scenes_from', 'ref_sources', 'scene_index', 'prompt_template', 'prompt_prefix', 'engine', 'model', 'comfy',
    'custom_transformer_repo', 'custom_transformer_file', 'runtime_endpoint', 'negative', 'seed', 'gpu', 'gpu_pool',
    'poll_rounds', 'poll_all_proxies', 'auto_fallback', 'width', 'height', 'steps', 'cfg', 'max_scenes', 'loras',
    'lint', 'pose_guard',
  ],
  h3_prompt: [
    'scenes_from', 'keyframe_from', 'extra_ref_sources', 'scene_index', 'workflow', 'video_from', 'video_round_id',
    'video_task', 'last_frame_round_id', 'num_frames', 'instruction', 'scene_lock',
  ],
  video_gen: [
    'scenes_from', 'keyframe_from', 'prompts_from', 'extra_ref_sources', 'scene_index', 'model', 'workflow',
    'video_from', 'video_round_id', 'video_task', 'auto_chain', 'last_frame_round_id', 'runtime_endpoint',
    'negative', 'seed', 'gpu', 'gpu_pool', 'poll_rounds', 'poll_all_proxies', 'auto_fallback', 'width', 'height',
    'num_frames', 'h3_precision', 'steps', 'cfg', 'offload_mode', 'auto_offload', 'loras',
  ],
  video_stitch: ['clips_from', 'clip_round_ids', 'transition', 'fade_s', 'target_width', 'target_height', 'fps'],
}

function pickStepConfig(type: StepType, raw: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!raw || typeof raw !== 'object') return {}
  const allowed = STEP_WIRE_KEYS[type]
  const out: Record<string, unknown> = {}
  for (const key of allowed) {
    if (Object.hasOwn(raw, key) && raw[key] !== undefined) {
      out[key] = raw[key]
    }
  }
  return out
}

export function toWorkflowStepWire(step: WfStep): WorkflowStepWire {
  const base = {
    id: step.id,
    name: step.name,
    enabled: step.enabled,
    pause_after: step.pause_after,
    ...(step.position ? { position: { x: step.position.x, y: step.position.y } } : {}),
  }
  const config = pickStepConfig(step.type, step.config)
  switch (step.type) {
    case 'asset_input':
      return { ...base, type: 'asset_input', config: config as S['AssetInputConfig'] }
    case 'llm_script':
      return { ...base, type: 'llm_script', config: config as S['LlmScriptConfig'] }
    case 'web_asset_fetch':
      return { ...base, type: 'web_asset_fetch', config: config as S['WebAssetFetchConfig'] }
    case 'image_gen':
      return { ...base, type: 'image_gen', config: config as S['ImageGenConfig'] }
    case 'h3_prompt':
      return { ...base, type: 'h3_prompt', config: config as S['H3PromptConfig'] }
    case 'video_gen':
      return { ...base, type: 'video_gen', config: config as S['VideoGenConfig'] }
    case 'video_stitch':
      return { ...base, type: 'video_stitch', config: config as S['VideoStitchConfig'] }
  }
}

export function normalizeWorkflowDef(wf: WfDef): WfDef {
  const id = typeof wf.id === 'string' ? wf.id : ''
  const description = typeof wf.description === 'string' ? wf.description : ''
  if (wf.id === id && wf.description === description) return wf
  return { ...wf, id, description }
}

export function normalizeWorkflowRun(run: WfRun): WfRun {
  const workflow = normalizeWorkflowDef(run.workflow)
  return workflow === run.workflow ? run : { ...run, workflow }
}

export function toWorkflowDraftWire(wf: WfDef): WorkflowDraftWire {
  const normalized = normalizeWorkflowDef(wf)
  return {
    ...(normalized.id !== undefined ? { id: normalized.id } : {}),
    ...(normalized.graph_version !== undefined ? { graph_version: normalized.graph_version } : {}),
    ...(normalized.builtin !== undefined ? { builtin: normalized.builtin } : {}),
    name: normalized.name,
    description: normalized.description,
    ...(normalized.default_topic !== undefined ? { default_topic: normalized.default_topic } : {}),
    steps: normalized.steps.map(toWorkflowStepWire),
    ...(normalized.variables !== undefined ? { variables: normalized.variables } : {}),
    ...(normalized.updated_at !== undefined ? { updated_at: normalized.updated_at } : {}),
  }
}

export function toWorkflowTemplateWire(input: {
  name: string
  description?: string
  default_topic?: string
  steps: WfStep[]
  variables?: Record<string, string | number | boolean>
}): WorkflowTemplateBody {
  return {
    name: input.name,
    ...(input.description !== undefined ? { description: input.description } : {}),
    ...(input.default_topic !== undefined ? { default_topic: input.default_topic } : {}),
    steps: input.steps.map(toWorkflowStepWire),
    ...(input.variables !== undefined ? { variables: input.variables } : {}),
  }
}
export type WorkflowsResponse = Omit<S['WorkflowCatalog'], 'builtin' | 'custom' | 'runs' | 'step_catalog'> & {
  builtin: WfDef[]
  custom: WfDef[]
  runs: WorkflowActive[]
  step_catalog: StepCatalogItem[]
}

export interface EditorSnapshot {
  workflow: WfDef
  topic: string
}

export interface AgentRunRequest {
  step_id: string
  single_step: boolean
}

export type AgentTurnBody = Omit<S['AgentTurn'], 'workflow'> & EditorSnapshot

export type ComposerPatch = {
  workspace: 'image' | 'video'
  base_revision: string | null
  changes: Omit<ComposerContext, 'revision'>
}

export type MaskEditorHint = {
  source_id: string
  mask_id?: string | null
}

export interface AgentTool {
  name: string
  op?: unknown
  ok: boolean | null
  call_id?: string
  code?: ErrorCode
}

export type SavedAgentExchange = Omit<S['TimelineExchange'], 'tools' | 'editor' | 'run_request'> & {
  tools: AgentTool[]
  editor?: EditorSnapshot | null
  run_request?: AgentRunRequest | null
  base_revision?: string | null
  error_reason?: string | null
}

export type AgentErrorEvent = {
  type: 'error'
  code: ErrorCode
  message: string
  reason?: 'session_archived' | 'session_blocked' | string | null
  editor?: EditorSnapshot | null
  base_revision?: string | null
  editor_saved?: boolean | null
  editor_conflict?: boolean | null
  editor_revision?: string | null
  editor_error_code?: ErrorCode | null
  attachments?: ChatImageRef[] | null
  run_updated?: RunShotUpdate[] | null
  refresh_run?: boolean | null
  refresh_library?: boolean | null
  created_run_id?: string | null
  open_run_id?: string | null
}

export type AgentEvent =
  | S['AgentEventStarted']
  | S['AgentEventSession']
  | ({
      type: 'tool'
      operations?: Operation[]
      composer_patch?: ComposerPatch
      run_updated?: RunShotUpdate[]
      refresh_run?: boolean
      refresh_library?: boolean
      created_run_id?: string | null
      promoted_run_id?: string | null
      open_run_id?: string | null
    } & AgentTool)
  | S['AgentEventHeartbeat']
  | ({ type: 'question' } & AgentQuestionBatch)
  | S['AgentEventQuestionResolved']
  | S['AgentEventTextDelta']
  | AgentErrorEvent
  | {
      type: 'done'
      message: string
      editor: EditorSnapshot | null
      run_request: AgentRunRequest | null
      base_revision: string | null
      editor_saved?: boolean | null
      editor_conflict?: boolean | null
      editor_revision?: string | null
      editor_error_code?: ErrorCode | null
      proposals?: Proposal[]
      run_updated?: RunShotUpdate[]
      refresh_run?: boolean
      refresh_library?: boolean
      created_run_id?: string | null
      open_run_id?: string | null
      operations?: Operation[]
      composer_patch?: ComposerPatch | null
      composer_patch_revision?: string | null
      mask_editor?: MaskEditorHint | null
      attachments?: ChatImageRef[]
    }
