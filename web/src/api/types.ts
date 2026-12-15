import type { components } from './schema'

type Wire = components['schemas']
export type AssetUpload = Wire['AssetUpload']
export type GenerationResult = Wire['GenerationResult']
export type CropBox = Wire['CropRequest']

// 与 docs/API.md 及 draw_studio 的生成、工作流、作品库接口 的返回结构一一对应。
// 后端适配时只需保证字段一致，组件层不直接接触 fetch。

export type Mode = 'image' | 'video'
export type Engine = 'diffusers' | 'comfyui'
export type VideoWorkflow = 't2va' | 'fl2va' | 'ref2va'
export type VideoTask = 'edit' | 'continue' | 'motion'
export interface BrushStroke { size: number; points: [number, number][] }
export interface EditMask { source_id: string; strokes: BrushStroke[] }
export const h3PrecisionOptions = [
  ['bf16', 'BF16 · 原精度'], ['int8_encoder', '仅编码器 INT8'], ['int8_denoiser', '仅去噪器 INT8'],
  ['int8_both', '编码器与去噪器 INT8'], ['auto_int8', '自动 · 允许 INT8'],
] as const
export type H3Precision = typeof h3PrecisionOptions[number][0]
export type OffloadMode = 'auto' | 'component' | 'group' | 'none'
export function videoOffloadMode(config: { offload_mode?: OffloadMode; auto_offload?: boolean }): OffloadMode {
  return config.offload_mode || (config.auto_offload === false ? 'none' : 'auto')
}
export type Phase = 'idle' | 'starting' | 'ready' | 'generating' | 'stopping' | 'error'
export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'canceled'
export type JobStage = 'queued' | 'waiting_for_gpu' | 'provisioning' | 'uploading' | 'generating' | 'downloading' | 'done'

export interface GpuInfo { id: string; label: string; hint: string; vram?: number }
export interface ModelInfo { id: string; label: string; hint: string }
export interface VideoWorkflowInfo { id: VideoWorkflow; label: string; needs: string[] }
export interface OffloadInfo { id: OffloadMode; label: string; hint: string }

export interface ComfyTemplate {
  id: string; label: string; clip_type: string
  defaults: { diffusion: string; text_encoder: string; vae: string; sampler: string; scheduler: string; steps: number; cfg: number; width: number; height: number }
}
export type Lora = Wire['Lora']
export type LoraCheck = Wire['LoraCheck']
export interface LoraTarget {
  mode: Mode; engine?: Engine; model?: string
  comfy?: { template?: string; diffusion?: SavedModelLink }
}
export interface ComfyConfig<Link = string> {
  template: string; diffusion: Link; text_encoder: Link; vae: Link; sampler: string; scheduler: string
  clip_type?: string; denoise?: number
}
export type SavedModelLink = string | (Partial<LinkSpec> & { raw?: string }) | null
export interface ComfyPreset extends ComfyConfig {
  id: string; name: string; builtin?: boolean
  steps: number; cfg: number; width: number; height: number; loras: Lora[]
}
export interface StudioPreset {
  id: string; name: string; builtin?: boolean; mode: Mode; gpu?: string
  width: number; height: number; steps: number; cfg: number; loras?: Lora[]
  video_task?: VideoTask
  engine?: Engine; comfy?: GeneratePayload['comfy']; model?: string; workflow?: VideoWorkflow; num_frames?: number; offload_mode?: OffloadMode; h3_precision?: H3Precision; auto_offload?: boolean
}

export interface Limits {
  size_min: number; size_max: number; size_step: number
  steps_min: number; steps_max: number; cfg_min: number; cfg_max: number
  frames_min: number; frames_max: number; count_max: number
  loras_max: number; lora_scale_max: number; refs_max: number
  idle_minutes_min: number; idle_minutes_max: number
  poll_rounds_min: number; poll_rounds_max: number
  prompt_max: number; negative_max: number; upload_max_mb: number; video_upload_max_mb: number; queue_max: number
}

export type PortCondition = { field: string; equals: string } | { field: string; empty: true }
export interface PortSpec { source_types: StepType[]; multiple: boolean; active_when?: PortCondition | null }
export interface StepCatalogItem {
  type: StepType; label: string; icon: string; category: string; hint: string; default_config: Record<string, unknown>
  input_ports?: Record<string, PortSpec>; template_fields?: string[]
}

export interface Config {
  version: string
  gpus: GpuInfo[]
  image_models: ModelInfo[]
  video_models?: ModelInfo[]
  recent_models: string[]
  video_workflows: VideoWorkflowInfo[]
  video_offload_modes: OffloadInfo[]
  comfy: { templates: ComfyTemplate[]; samplers: string[]; schedulers: string[]; clip_types: string[]; builtin_presets: ComfyPreset[]; presets: ComfyPreset[] }
  studio_presets: { builtin: StudioPreset[]; custom: StudioPreset[] }
  limits: Limits
  defaults: {
    image: { width: number; height: number; steps: number; cfg: number; model: string }
    video: { width: number; height: number; steps: number; cfg: number; num_frames: number; workflow: VideoWorkflow; offload_mode: OffloadMode; model?: string }
    gpu: string; idle_minutes: number
  }
  trash_retention_days: number
  workflow_step_catalog?: StepCatalogItem[]
}

export interface Progress { label: string; pct: number | null; detail: string; rate: string }
export interface Job {
  id: string; status: JobStatus; mode: Mode; model: string; workflow: VideoWorkflow | null; gpu: string
  runtime_endpoint: string; held_only: boolean
  width: number; height: number; steps: number; seed: number; prompt: string
  created_at: number; started_at: number | null; finished_at: number | null
  stage: JobStage; progress: Progress | null; round_id: string | null; error: string
  retryable?: boolean; retried_as?: string | null
  workflow_run_id?: string | null; workflow_step_id?: string | null
}

export interface ColabSession { name: string; gpu: string; shape: string; endpoint: string }
export type ResourceReport = Wire['ResourceReport']
export type GrabOptions = Omit<Wire['GrabResult'], 'ok'>
export type GenerationCompute = Pick<Wire['OperationApproval'], 'held_only' | 'wait_for_gpu'> & { grab?: GrabOptions }
export interface GpuHealth { status: 'ok' | 'unavailable' | 'error'; at: number; code?: number }
export interface ColabStatus {
  authed: boolean; ok: boolean; email: string; balance: number | null; rate_per_hour: number | null
  checked_at?: number
  sessions: ColabSession[]; any_running: boolean; eligible_gpus: string[]; eligible_tpus: string[]
  gpu_health: Record<string, GpuHealth>; hf_token_set: boolean; refreshing: boolean; error: string
  grabbing?: boolean; grab_gpu?: string | null; grab_round?: number | null; grab_rounds?: number | null; grab_route?: string | null
}
export type ProxyProfile = Wire['ProxyInfo']
export type ProxyProfileBody = Wire['ProfileInput']
export type ProxyTest = Wire['ProxyTest']
export type ProxyState = Wire['ProxyState']

export interface RefItem { id: string; bytes: number; source: string; updated_at: number }
export interface RefSlot { set: boolean; bytes: number; source: string; updated_at: number }
export interface VideoReference { id: string; bytes: number; source: string; duration_s: number }
export interface References { first: RefSlot; last: RefSlot; items: RefItem[]; max: number; video: VideoReference | null }

export interface WorkflowActive {
  id: string; workflow_id: string; workflow_name: string; topic: string; status: RunStatus
  current_step_id: string | null; done_steps: number; total_steps: number; final_round_id: string | null
  created_at: number; updated_at: number; pause_reason?: string; error: string
}

export interface Status {
  grab?: Wire['GrabProgress'] | null
  phase: Phase; error: string; error_id?: string | null; active_gpu: string; idle_minutes: number; idle_deadline: number | null
  current: Job | null; running: Job[]; queue: Job[]; history: Job[]; releasing_endpoints: string[]
  logs: string[]; log_seq: number; gallery_rev: number; latest: Round | null
  references: References; recent_models: string[]; recent_loras: Lora[]; comfy_presets: ComfyPreset[]; studio_presets: StudioPreset[]
  workflow_active: WorkflowActive | null; proxy: ProxyState; colab: ColabStatus; server_time: number
}

export type Round = Wire['MediaItem'] & {
  negative?: string; workflow?: string | null; gpu?: string; width?: number; height?: number
  steps?: number; cfg?: number; seed?: number; num_frames?: number | null; loras?: Lora[]
  has_image?: boolean; chain?: boolean; duration_s?: number; job_id?: string; idea?: string
  video_task?: VideoTask; video_reference_source?: string
  media_duration_s?: number; media_operation?: string; edit_source_id?: string; source_rounds?: string[]
  engine?: Engine; comfy?: Partial<ComfyConfig<SavedModelLink>> | null; offload_mode?: OffloadMode; auto_offload?: boolean; h3_precision?: H3Precision
  deleted_at?: number; purge_at?: number
}
export type RoundsStats = Wire['MediaStats']
export type RoundsResponse = Omit<Wire['GalleryPage'], 'rounds'> & { rounds: Round[] }
export type Storage = Wire['Storage']
export type TrashResponse = Omit<Wire['TrashPage'], 'items'> & { items: Round[] }
export interface CleanupBody {
  older_than_days?: number | null; keep_latest?: number | null; max_mb?: number | null
  kind?: '' | Mode; include_starred?: boolean; dry_run?: boolean; permanent?: boolean; expected_ids?: string[]
}
export interface CleanupResult { matched: string[]; count: number; bytes: number; deleted?: string[] }

export interface GeneratePayload extends GenerationCompute {
  mode: Mode; prompt: string; negative: string; idea?: string
  gpu: string; gpu_pool: string[]; poll_rounds: number; poll_all_proxies: boolean
  runtime_endpoint?: string; workflow_run_id?: string; workflow_step_id?: string
  width: number; height: number; steps: number; cfg: number; seed: number; count: number; loras: Lora[]
  has_image: boolean
  engine?: Engine; model?: string; chain?: boolean
  comfy?: ComfyConfig
  custom_transformer_repo?: string; custom_transformer_file?: string
  workflow?: VideoWorkflow; num_frames?: number; offload_mode?: OffloadMode; h3_precision?: H3Precision; auto_offload?: boolean; has_last_image?: boolean
  video_reference_id?: string; video_task?: VideoTask
  edit_mask?: EditMask; reference_round_ids?: string[]; last_frame_round_id?: string; video_round_id?: string
}
export type RewriteBody = Wire['Rewrite']
export type RewriteResult = Wire['RewriteResult']
export type ProbeResult = Wire['ProbeResult']
export type SessionResult = Wire['Ok']
export interface LinkSpec { source: string; repo_id: string; filename: string; revision: string; url: string; basename: string; ext: string; format: string }

export type LlmProvider = Wire['ProviderInfo']
export type LlmKind = LlmProvider['kind']
export type LlmState = Wire['LlmState']

export type LlmProviderBody = Wire['ProviderInput']

// ── Workflow Studio ──
export type StepType = 'asset_input' | 'llm_script' | 'web_asset_fetch' | 'image_gen' | 'h3_prompt' | 'video_gen' | 'video_stitch'
export type RunStatus = 'draft' | 'running' | 'paused' | 'done' | 'error' | 'canceled'
export type StepStatus = 'pending' | 'running' | 'done' | 'error' | 'skipped' | 'canceled'
export interface WfStep { id: string; type: StepType; name: string; enabled: boolean; pause_after: boolean; config: Record<string, any>; position?: { x: number; y: number } }
export interface WfDef { id: string; builtin?: boolean; name: string; description: string; default_topic?: string; steps: WfStep[]; variables?: Record<string, string | number | boolean> }
export interface EditorSnapshot { workflow: WfDef; topic: string }
export interface AgentRunRequest { step_id: string; single_step: boolean }
export type AgentTurnBody = Omit<Wire['AgentTurn'], 'workflow'> & EditorSnapshot
export type ChatImageRef = Wire['ChatImageRef']
export type ChatImage = ChatImageRef | (Wire['ChatImageUpload'] & { size: number })
export type AgentPlugins = Wire['AgentInventory']
export type AgentSettings = Wire['AgentSettings']
export type AgentSettingsPatch = Wire['AgentSettingsPatch']
export type DshStatus = Wire['DshStatus']
export type DshCommandItem = Wire['DshCommandItem']
export type AgentCommandCall = Wire['AgentCommandCall']
export type AgentSession = Wire['AgentSession']
export type CreateSessionBody = Wire['AgentSessionCreate']
export type AgentErrorCode = Wire['AgentError']['code']
export type Shot = Wire['Shot']
export type ShotEdit = Wire['ShotEdit']
export type ShotField = ShotEdit['field']
export type ShotConflict = Wire['ShotConflict']
export type ShotWriteResult = Wire['ShotWriteResult']
export type RunShotUpdate = Wire['RunShotUpdate']
export type Proposal = Wire['Proposal']
export type ProposalAction = Wire['ProposalAction']
export type RewriteInput = Wire['InlineRewrite']
export type AgentTelemetry = Wire['Telemetry']
export type Operation = Wire['Operation']
export type OperationItem = Wire['OperationItem']
export type MaskRecord = Wire['MaskRecord']
export type ComposerContext = Wire['ComposerContext']
export type ComposerSync = Wire['ComposerSync']
export type ComposerPrompt = Wire['ComposerPrompt']
export type ComposerWriteResult = Wire['ComposerWriteResult']
export type ComposerPatch = { workspace: 'image' | 'video'; base_revision: string | null; changes: Omit<ComposerContext, 'revision'> }
export type MaskEditorHint = { source_id: string; mask_id?: string | null }
export interface AgentTool {
  name: string; op?: unknown; ok: boolean | null; call_id?: string; code?: AgentErrorCode
}
export type SavedAgentExchange = Omit<Wire['TimelineExchange'], 'tools'> & { tools: AgentTool[] }
export interface AgentQuestion {
  id: string; question: string; header?: string; detail?: string
  options: { label: string; description?: string }[]; multi_select: boolean
}
export type AgentQuestionAnswer = Wire['AgentQuestionAnswer']
export type AnswerAgentQuestion = Wire['AnswerAgentQuestion']
export interface AgentQuestionBatch {
  request_id: string; questions: AgentQuestion[]
  outcome?: 'answered' | 'cancelled'; answers?: AgentQuestionAnswer[]
}
export type AgentEvent =
  | { type: 'started'; model: string }
  | { type: 'session'; state?: 'new' | 'reused' | 'resumed'; process_id?: number; key?: string; title?: string }
  | ({ type: 'tool'; operations?: Operation[]; composer_patch?: ComposerPatch; run_updated?: RunShotUpdate[];
      refresh_run?: boolean; refresh_library?: boolean; created_run_id?: string | null; open_run_id?: string | null } & AgentTool)
  | { type: 'heartbeat' }
  | ({ type: 'question' } & AgentQuestionBatch)
  | { type: 'question_resolved'; request_id: string; outcome: 'answered' | 'cancelled'; answers?: AgentQuestionAnswer[] }
  | { type: 'text_delta'; text: string }
  | { type: 'error'; code: AgentErrorCode; message: string; reason?: 'session_archived' | 'session_blocked'; attachments?: ChatImageRef[]; run_updated?: RunShotUpdate[];
      refresh_run?: boolean; refresh_library?: boolean; created_run_id?: string | null; open_run_id?: string | null }
  | { type: 'done'; message: string; editor: EditorSnapshot | null; run_request: AgentRunRequest | null; base_revision: string | null;
      proposals?: Proposal[]; run_updated?: RunShotUpdate[]; refresh_run?: boolean; refresh_library?: boolean;
      created_run_id?: string | null; open_run_id?: string | null;
      operations?: Operation[]; composer_patch?: ComposerPatch | null; mask_editor?: MaskEditorHint | null; attachments?: ChatImageRef[] }
export interface StepState { status: StepStatus; started_at: number | null; finished_at: number | null; progress: string; output: Record<string, any>; error: string }
export interface WfRun {
  id: string; topic: string; workflow: WfDef; status: RunStatus; current_step_id: string | null
  pause_reason: string; error: string; step_states: Record<string, StepState>; logs: string[]
  created_at: number; updated_at: number; assets: { filename: string; bytes: number }[]
}
export interface WorkflowsResponse { builtin: WfDef[]; custom: WfDef[]; runs: WorkflowActive[]; step_catalog: StepCatalogItem[]; ffmpeg_available: boolean }
