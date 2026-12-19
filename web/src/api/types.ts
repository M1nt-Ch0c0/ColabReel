import type { components, paths } from './schema'
import { GENERATED_STEP_WIRE_KEYS } from './generatedCatalog'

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
export type StudioSseEvent = S['StudioSseEvent']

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
export type ImageSizePreset = S['ImageSizePreset']
export type H3PrecisionInfo = StripIndex<S['H3PrecisionInfo']>
export type VideoFramePreset = S['VideoFramePreset']
export type VideoFrameAlignment = S['VideoFrameAlignment']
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
export type Config = Omit<S['StudioConfig'], 'gpus' | 'image_models' | 'video_models' | 'video_workflows' | 'video_offload_modes' | 'video_h3_precisions' | 'comfy' | 'studio_presets' | 'workflow_step_catalog' | 'limits' | 'defaults'> & {
  gpus: GpuInfo[]
  image_models: ModelInfo[]
  video_models: ModelInfo[]
  video_workflows: VideoWorkflowInfo[]
  video_offload_modes: OffloadInfo[]
  video_h3_precisions: H3PrecisionInfo[]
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
    video: StripIndex<S['VideoDefaults']>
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
export type SessionResult = S['Ok']

export type ChatImageRef = S['ChatImageRef']
export type ChatImage = ChatImageRef | (S['ChatImageUpload'] & { size: number })
export type AgentSettings = S['AgentSettings']
export type AgentSettingsPatch = S['AgentSettingsPatch']
export type DshHostApproval = S['DshHostApproval']
export type DshStatus = S['DshStatus']
export type DshCommandItem = S['DshCommandItem']
export type AgentCommandCall = S['AgentCommandCall']
export type AgentExchangeOrigin = NonNullable<S['TimelineExchange']['origin']>
export type AgentTurnAccepted = Omit<S['AgentTurnAccepted'], 'ok'> & { ok: true }
export type AgentSession = S['AgentSession']
export type SessionTarget = S['SessionTarget']
export type SessionSyncResult = S['SessionSyncResult']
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
export type AgentPlanItem = S['AgentPlanItem']
export type ConversationTimeline = Omit<S['ConversationTimeline'], 'exchanges'> & {
  exchanges: SavedAgentExchange[]
}
export type WireAgentEvent = S['AgentEvent']

// ── UI & Domain Helper Types ─────────────────────────────────────────────────
export type JobStage = NonNullable<StripIndex<S['QueueJob']>['stage']>

export type BrushStroke = S['EditMaskStrokeInput']
export type EditMask = S['EditMaskInput']

export function videoOffloadMode(config: { offload_mode?: OffloadMode; auto_offload?: boolean }): OffloadMode {
  return config.offload_mode || (config.auto_offload === false ? 'none' : 'auto')
}

export type SavedModelLink = string | S['ModelLinkObjectInput'] | null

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
  engine?: Engine | null
  model?: string | null
  comfy?: { template?: string; diffusion?: SavedModelLink }
}

export type GeneratePayload = Omit<S['GenerateInput'], 'mode' | 'prompt' | 'negative' | 'gpu' | 'gpu_pool' | 'poll_rounds' | 'poll_all_proxies' | 'width' | 'height' | 'steps' | 'cfg' | 'seed' | 'count' | 'loras' | 'has_image' | 'comfy'> & {
  mode: Mode
  prompt: string
  negative: string
  gpu: string
  gpu_pool: string[]
  poll_rounds: number
  poll_all_proxies: boolean
  width: number
  height: number
  steps: number
  cfg: number
  seed: number
  count: number
  loras: Lora[]
  has_image: boolean
  comfy?: ComfyConfig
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

function pickStepConfig(type: StepType, raw: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!raw || typeof raw !== 'object') return {}
  const allowed = GENERATED_STEP_WIRE_KEYS[type]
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

export type AgentTurnBody = Omit<S['AgentTurn'], 'workflow'> & {
  workflow?: WfDef | null
  topic?: string
}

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
  call_id?: string | null
  code?: ErrorCode | null
  summary?: string | null
  error?: string | null
}

export type AgentBlock =
  | { type: 'text'; text: string; block_id?: string | null }
  | { type: 'thinking'; text: string; block_id?: string | null }
  | ({ type: 'tool' } & AgentTool)
  | { type: 'plan'; items: AgentPlanItem[] }
  | { type: 'host_approval'; state: 'waiting' | 'resolved'; kind?: string | null; summary?: string | null }
  | ({ type: 'question' } & AgentQuestionBatch)
  | { type: 'proposal'; proposal_id: string }
  | { type: 'operation'; operation_id: string }

export type SavedAgentExchange = Omit<S['TimelineExchange'], 'tools' | 'blocks' | 'editor' | 'run_request' | 'origin'> & {
  tools: AgentTool[]
  blocks?: AgentBlock[]
  editor?: EditorSnapshot | null
  run_request?: AgentRunRequest | null
  origin?: AgentExchangeOrigin | null
}

export type AgentToolEvent = Omit<
  S['AgentEventTool'],
  'ok' | 'operations' | 'composer_patch' | 'run_updated'
> & {
  ok: boolean | null
  operations?: Operation[] | null
  composer_patch?: ComposerPatch | null
  run_updated?: RunShotUpdate[] | null
}

export type AgentErrorEvent = Omit<
  S['AgentEventError'],
  'blocks' | 'editor' | 'attachments' | 'run_updated' | 'composer_patch'
> & {
  blocks?: AgentBlock[] | null
  editor?: EditorSnapshot | null
  attachments?: ChatImageRef[] | null
  run_updated?: RunShotUpdate[] | null
  composer_patch?: ComposerPatch | null
}

export type AgentDoneEvent = Omit<
  S['AgentEventDone'],
  | 'blocks'
  | 'editor'
  | 'run_request'
  | 'proposals'
  | 'run_updated'
  | 'operations'
  | 'composer_patch'
  | 'mask_editor'
  | 'attachments'
> & {
  blocks?: AgentBlock[] | null
  editor?: EditorSnapshot | null
  run_request?: AgentRunRequest | null
  proposals?: Proposal[] | null
  run_updated?: RunShotUpdate[] | null
  operations?: Operation[] | null
  composer_patch?: ComposerPatch | null
  mask_editor?: MaskEditorHint | null
  attachments?: ChatImageRef[] | null
}

export type AgentEvent =
  | S['AgentEventStarted']
  | S['AgentEventSession']
  | S['AgentEventSessionUpdated']
  | AgentToolEvent
  | S['AgentEventHeartbeat']
  | ({ type: 'question' } & AgentQuestionBatch)
  | S['AgentEventQuestionResolved']
  | S['AgentEventTextDelta']
  | S['AgentEventThinkingDelta']
  | S['AgentEventThinking']
  | S['AgentEventAssistantSegment']
  | S['AgentEventPlan']
  | S['AgentEventHostApproval']
  | AgentErrorEvent
  | AgentDoneEvent
