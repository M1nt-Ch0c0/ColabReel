// 假后端：实现完整 API 行为，让前端在没有 Python 服务的情况下完整可验收。
// 生成任务按真实阶段推进（排队 → 拉起实例 → 上传 → 生成 → 回传），工作流逐步执行并产出示例图。
import { isRepositoryId, normalizeVideoModel, parseModelLink, parseModelRepository } from '../lib/hfLinks'
import { lsGet, lsSet, requestId } from '../lib/util'
import { makeArt } from './art'
import { BlobRegistry } from './blobRegistry'
import { openChatHistory, readChatImages, saveChatHistory } from './chatHistory'
import {
  GENERATED_BUILTIN_WORKFLOWS,
  GENERATED_COMFY_BUILTIN_PRESETS,
  GENERATED_COMFY_CLIP_TYPES,
  GENERATED_COMFY_SAMPLERS,
  GENERATED_COMFY_SCHEDULERS,
  GENERATED_COMFY_TEMPLATES,
  GENERATED_DEFAULTS,
  GENERATED_GPUS,
  GENERATED_IMAGE_MODELS,
  GENERATED_LIMITS,
  GENERATED_STEP_CATALOG,
  GENERATED_STUDIO_BUILTIN_PRESETS,
  GENERATED_VIDEO_MODELS,
  GENERATED_VIDEO_OFFLOAD_MODES,
  GENERATED_VIDEO_WORKFLOWS,
} from './generatedCatalog'
import { checkChatImage, MAX_CHAT_BYTES, MAX_CHAT_IMAGES } from '../lib/chatImages'
import type {
  AgentErrorCode, AgentEvent, AgentSession, AgentTelemetry, AgentTurnBody,
  ChatImageRef, ColabStatus, ComfyPreset, ComposerPatch, ComposerPrompt, Config, CreateSessionBody,
  CropBox, DshStatus, EditMask, ErrorCode, GeneratePayload, GenerationCompute, GenerationResult, GrabOptions,
  Job, LlmKind, LlmProvider, LlmProviderBody, LlmState, Lora, MaskRecord, Operation, OperationItem,
  Proposal, ProposalAction, ProxyState, ProxyTest, References, ResourceReport, RewriteBody, RewriteInput,
  Round, RoundsStats, SavedAgentExchange, Shot, ShotConflict, ShotEdit, ShotField, ShotWriteResult,
  Status, StepCatalogItem, StudioPreset, WfDef, WfRun, WfStep, WorkflowActive,
} from '../api/types'
import { AGENT_COPY as C, STATIC_TOOLS, errorCopy, shotList, toolLabel } from '../features/workflow/agentCopy'
import {
  activeFields, downstreamStepIds, normalizeMultiSource, stepParents, topologicalStepOrder,
  validateWorkflowGraph,
} from '../features/workflow/workflowGraph'

const sec = () => Math.floor(Date.now() / 1000)
const uid = (p: string) => p + Math.floor(Math.random() * 9000 + 1000).toString(36)

const GPUS = GENERATED_GPUS
const MODELS = GENERATED_IMAGE_MODELS
const VIDEO_MODELS = GENERATED_VIDEO_MODELS
const VIDEO_WF = GENERATED_VIDEO_WORKFLOWS
const VIDEO_OFFLOAD_MODES = GENERATED_VIDEO_OFFLOAD_MODES
const COMFY_TEMPLATES = GENERATED_COMFY_TEMPLATES
const SAMPLERS = GENERATED_COMFY_SAMPLERS
const SCHEDULERS = GENERATED_COMFY_SCHEDULERS
const CLIP_TYPES = GENERATED_COMFY_CLIP_TYPES
const COMFY_BUILTIN: ComfyPreset[] = GENERATED_COMFY_BUILTIN_PRESETS
const STUDIO_BUILTIN: StudioPreset[] = GENERATED_STUDIO_BUILTIN_PRESETS
const LIMITS = GENERATED_LIMITS
const DEFAULTS = GENERATED_DEFAULTS
const STEP_CATALOG: StepCatalogItem[] = GENERATED_STEP_CATALOG.map(item => ({
  ...item,
  default_config: { ...item.default_config },
  input_ports: Object.fromEntries(
    Object.entries(item.input_ports).filter((entry): entry is [string, StepCatalogItem['input_ports'][string]] => entry[1] !== undefined),
  ),
  template_fields: [...item.template_fields],
}))
const BUILTIN_WF: WfDef[] = GENERATED_BUILTIN_WORKFLOWS

const blobs = new BlobRegistry()
export function disposeMockBlobs(): void {
  blobs.dispose()
}

function stableCanonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableCanonical)
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const v = (value as Record<string, unknown>)[key]
      if (v !== undefined) out[key] = stableCanonical(v)
    }
    return out
  }
  return value
}

function canonicalEditorKey(topic: string, workflow: WfDef): string {
  return JSON.stringify(stableCanonical({
    topic: topic.trim(),
    name: workflow.name ?? '',
    description: workflow.description ?? '',
    default_topic: workflow.default_topic ?? '',
    variables: workflow.variables ?? {},
    steps: workflow.steps ?? [],
  }))
}

const SEED_ROUNDS: { id: string; kind: 'image' | 'video'; prompt: string; model: string; w: number; h: number; daysAgo: number; starred: boolean; seed: number; wf?: string; frames?: number; dur?: number }[] = [
  { id: '018', kind: 'image', prompt: '雨夜霓虹街头，撑透明雨伞的人回头微笑，湿润的柏油路面倒映招牌，电影感宽银幕构图，细腻胶片颗粒', model: 'qwen-2.1-bf16', w: 1344, h: 768, daysAgo: 0.02, starred: true, seed: 4821933 },
  { id: '017', kind: 'image', prompt: '银发剑客立于雪原，半身像，冷色侧光，风吹起衣摆，写实人像质感', model: 'qwen-2.1-bf16', w: 768, h: 1152, daysAgo: 0.2, starred: false, seed: 2201847 },
  { id: '016', kind: 'video', prompt: '镜头缓缓推进，雨伞上的水珠滑落，远处飞船的光穿过雾气，环境音：雨声与远处引擎低频', model: 'minimax-h3', w: 1280, h: 768, daysAgo: 0.4, starred: true, seed: 7731204, wf: 'fl2va', frames: 124, dur: 5.2 },
  { id: '015', kind: 'image', prompt: '山间木屋清晨，门半开，雾气贴着湖面，暖色窗光与冷色雾气对撞', model: 'flux2-dev', w: 1152, h: 768, daysAgo: 1.1, starred: false, seed: 991230 },
  { id: '014', kind: 'image', prompt: '机械花在废弃工厂里盛开，锈蚀金属与透明花瓣，微距特写', model: 'qwen-2.1-q5', w: 1024, h: 1024, daysAgo: 1.4, starred: false, seed: 551902 },
  { id: '013', kind: 'image', prompt: '图书馆顶层，斜阳穿过高窗落在翻开的书页上，尘埃可见', model: 'qwen-2.1-bf16', w: 896, h: 1152, daysAgo: 2.3, starred: true, seed: 1288004 },
  { id: '012', kind: 'video', prompt: '旅人推开木屋门，雾气散开露出湖面，鸟鸣与木门吱呀声', model: 'minimax-h3', w: 1280, h: 768, daysAgo: 3.2, starred: false, seed: 664210, wf: 't2va', frames: 175, dur: 7.3 },
  { id: '011', kind: 'image', prompt: '深夜便利店，冷白灯管，玻璃门上的雨痕，一个人站在货架尽头', model: 'qwen-2.1-bf16', w: 768, h: 1344, daysAgo: 5, starred: false, seed: 330192 },
  { id: '010', kind: 'image', prompt: '陶罐与干花静物，柔光棚拍，浅景深，暖灰背景', model: 'flux2-dev', w: 1024, h: 1024, daysAgo: 8, starred: false, seed: 77261 },
  { id: '009', kind: 'image', prompt: '旧港栈桥，黄昏，渔船剪影，海面一条金色反光', model: 'qwen-2.1-bf16', w: 1536, h: 1024, daysAgo: 12, starred: false, seed: 441290 },
]

interface RefRec { id: string; bytes: number; source: string; updated_at: number; url: string }
interface State {
  phase: Status['phase']; error: string; activeGpu: string; idleMinutes: number; idleDeadline: number | null
  grab: Status['grab']
  running: Job[]; queue: Job[]; history: Job[]
  rounds: Round[]; trash: Round[]; rev: number; nextId: number
  refs: RefRec[]; last: RefRec | null; video: References['video']
  recentModels: string[]; recentLoras: Lora[]; comfyPresets: ComfyPreset[]; studioPresets: StudioPreset[]
  colab: ColabStatus; proxy: ProxyState
  wfCustom: WfDef[]; runs: WfRun[]
  llm: LlmState
  logs: { seq: number; line: string }[]; seq: number
  urls: Record<string, string>
}

const initialSessions = ['a100', 'a100-2'].map(id => ({
  name: 'colab-studio', gpu: 'A100', shape: 'HIGH_RAM', endpoint: `https://colab.example/${id}`,
}))

const S: State = {
  phase: 'ready', error: '', activeGpu: 'A100 (HIGH_RAM)', idleMinutes: DEFAULTS.idle_minutes, idleDeadline: null, grab: null,
  running: [], queue: [], history: [],
  rounds: [], trash: [], rev: 1, nextId: 19,
  refs: [], last: null, video: null,
  recentModels: ['qwen-2.1-bf16', 'flux2-dev'], recentLoras: typeof window === 'undefined' ? [] : lsGet<Lora[]>('colabreel.mock.recentLoras', []), comfyPresets: [], studioPresets: [],
  colab: {
    authed: true, ok: true, email: 'studio@example.com', balance: 128.4, rate_per_hour: 3.2,
    sessions: initialSessions,
    any_running: true, eligible_gpus: GPUS.map(g => g.id), eligible_tpus: [],
    gpu_health: { A100: { status: 'ok', at: sec() - 240 }, H100: { status: 'unavailable', at: sec() - 900, code: 503 } },
    hf_token_set: true, refreshing: false, checked_at: sec(), assignments_count: initialSessions.length, error: '',
    grabbing: false, grab_gpu: null, grab_round: 0, grab_rounds: 0, grab_route: '',
  },
  proxy: {
    active: 'primary',
    profiles: [
      { id: 'primary', label: '主线路', hint: '', configured: true, masked: 'http://proxy.example:8080' },
      { id: 'backup', label: '备用线路', hint: '', configured: true, masked: 'socks5://backup.example:1080' },
    ],
    last_test: null,
  },
  wfCustom: [], runs: [], logs: [], seq: 0, urls: {},
  llm: {
    providers: [{ id: 'llm_local', kind: 'openai', name: '本地网关', base_url: 'https://models.example/v1', enhanced_rewrite: false, legacy_template: false, key_set: true, key_masked: 'sk-…7f2a', models: ['demo-text', 'gemini-2.5-flash', 'gpt-5.4-mini'], models_fetched_at: sec() - 3600 }],
    active: { provider_id: 'llm_local', model: 'demo-text' },
  },
}

const LLM_MODELS: Record<LlmKind, string[]> = {
  openai: ['gpt-5.4', 'gpt-5.4-mini', 'demo-text'],
  anthropic: ['claude-opus-4-8', 'claude-sonnet-4-8', 'claude-haiku-4-5'],
  gemini: ['gemini-3.1-pro', 'gemini-3-flash'],
}
const maskKey = (k: string) => (k.length > 8 ? `${k.slice(0, 3)}…${k.slice(-4)}` : '已设置')

const STATUS_ERROR_CODE: Record<number, ErrorCode> = {
  400: 'invalid_argument',
  401: 'unauthorized',
  403: 'forbidden',
  404: 'not_found',
  405: 'method_not_allowed',
  409: 'state_conflict',
  410: 'gone',
  413: 'payload_too_large',
  416: 'range_not_satisfiable',
  429: 'rate_limited',
  500: 'internal_error',
  502: 'upstream_error',
  503: 'service_unavailable',
  504: 'turn_timeout',
}

function fail(status: number, code: ErrorCode, error?: string, details: Record<string, unknown> = {}) {
  return { status, json: { error: error ?? errorCopy(code).text, code, details } }
}

function err(status: number, error: string, code?: ErrorCode, details: Record<string, unknown> = {}) {
  const resolvedCode = code ?? STATUS_ERROR_CODE[status] ?? (status >= 500 ? 'internal_error' : 'invalid_argument')
  return fail(status, resolvedCode, error, details)
}

function ok(json: unknown, status = 200) { return { status, json } }

function log(msg: string) {
  S.seq++
  S.logs.push({ seq: S.seq, line: new Date().toLocaleTimeString('zh-CN', { hour12: false }) + '  ' + msg })
  if (S.logs.length > 600) S.logs.splice(0, S.logs.length - 600)
}
function newId(): string { const id = String(S.nextId++).padStart(3, '0'); return id }
function stats(): RoundsStats {
  return {
    count: S.rounds.length,
    images: S.rounds.filter(r => r.kind === 'image').length,
    videos: S.rounds.filter(r => r.kind === 'video').length,
    starred: S.rounds.filter(r => r.starred).length,
    bytes: S.rounds.reduce((a, r) => a + r.bytes, 0),
  }
}
function refsReport(): References {
  const item = (r: RefRec) => ({ id: r.id, bytes: r.bytes, source: r.source, updated_at: r.updated_at })
  const first = S.refs[0]
  return {
    first: first ? { set: true, bytes: first.bytes, source: first.source, updated_at: first.updated_at } : { set: false, bytes: 0, source: '', updated_at: 0 },
    last: S.last ? { set: true, bytes: S.last.bytes, source: S.last.source, updated_at: S.last.updated_at } : { set: false, bytes: 0, source: '', updated_at: 0 },
    items: S.refs.map(item), max: LIMITS.refs_max, video: S.video,
  }
}
function repairSelection(st: LlmState) {
  if (st.providers.some(p => p.key_set && p.id === st.active?.provider_id && p.models.includes(st.active.model))) return
  const first = st.providers.find(p => p.key_set && p.models.length)
  st.active = first ? { provider_id: first.id, model: first.models[0] } : null
}

function runSummary(r: WfRun): WorkflowActive {
  const steps = r.workflow.steps
  const done = steps.filter(s => r.step_states[s.id]?.status === 'done' || r.step_states[s.id]?.status === 'skipped').length
  let finalRid: string | null = null
  for (const s of [...steps].reverse()) { const o = r.step_states[s.id]?.output; if (o?.final_round_id) { finalRid = o.final_round_id; break } }
  return {
    id: r.id, workflow_id: r.workflow.id, workflow_name: r.workflow.name, topic: r.topic.slice(0, 120), status: r.status,
    current_step_id: r.current_step_id, done_steps: done, total_steps: steps.length, final_round_id: finalRid,
    created_at: r.created_at, updated_at: r.updated_at, pause_reason: r.pause_reason || '', error: r.error,
  }
}
function publicJob(j: Job): Job { return { ...j, prompt: j.prompt.slice(0, 160) } }

function syncColabMeta() {
  S.colab.any_running = S.colab.sessions.length > 0
  S.colab.assignments_count = S.colab.sessions.length
  S.colab.checked_at = sec()
}

function status(since: number): Status {
  const active = S.runs.find(r => r.status === 'running') || S.runs.filter(r => r.status === 'paused').sort((a, b) => b.updated_at - a.updated_at)[0]
  return {
    phase: S.phase, error: S.error, error_id: null, active_gpu: S.activeGpu, idle_minutes: S.idleMinutes, grab: S.grab,
    idle_deadline: S.idleDeadline,
    current: S.running[0] ? publicJob(S.running[0]) : null, running: S.running.map(publicJob), releasing_endpoints: [],
    queue: S.queue.map(publicJob), history: S.history.slice(0, 10).map(publicJob),
    logs: S.logs.filter(l => l.seq > since).map(l => l.line), log_seq: S.seq,
    gallery_rev: S.rev, latest: S.rounds[0] || null,
    references: refsReport(), recent_models: S.recentModels, recent_loras: S.recentLoras, comfy_presets: S.comfyPresets, studio_presets: S.studioPresets,
    workflow_active: active ? runSummary(active) : null,
    proxy: S.proxy, colab: S.colab, server_time: sec(),
  }
}

function config(): Config {
  return {
    version: '本地演示 · 样例素材',
    gpus: GPUS,
    image_models: MODELS,
    video_models: VIDEO_MODELS,
    recent_models: S.recentModels,
    ffmpeg_available: true,
    proxy: S.proxy,
    video_workflows: VIDEO_WF,
    video_offload_modes: VIDEO_OFFLOAD_MODES,
    comfy: {
      templates: COMFY_TEMPLATES,
      samplers: SAMPLERS,
      schedulers: SCHEDULERS,
      clip_types: CLIP_TYPES,
      builtin_presets: COMFY_BUILTIN,
      presets: S.comfyPresets,
    },
    studio_presets: { builtin: STUDIO_BUILTIN, custom: S.studioPresets },
    workflow_step_catalog: STEP_CATALOG,
    limits: LIMITS,
    defaults: {
      image: { ...DEFAULTS.image },
      video: { ...DEFAULTS.video },
      gpu: DEFAULTS.gpu,
      gpu_pool: [...DEFAULTS.gpu_pool],
      poll_rounds: DEFAULTS.poll_rounds,
      poll_all_proxies: DEFAULTS.poll_all_proxies,
      idle_minutes: DEFAULTS.idle_minutes,
    },
    trash_retention_days: 7,
  }
}

function armIdle() {
  if (S.idleMinutes <= 0 || S.running.length || S.queue.length) { S.idleDeadline = null; return }
  if (S.colab.any_running) S.idleDeadline = sec() + S.idleMinutes * 60
}
function bumpRev() { S.rev++ }

function addRound(partial: Partial<Round> & { prompt: string; kind: 'image' | 'video'; width: number; height: number; model: string }): Round {
  const id = newId()
  const url = makeArt({ w: partial.width, h: partial.height, seed: (partial.seed ?? +id) + 3, label: `#${+id}`, video: partial.kind === 'video' })
  S.urls[id] = url
  const r: Round = {
    id, kind: partial.kind, prompt: partial.prompt, model: partial.model, created_at: sec(), bytes: 900_000 + Math.floor(Math.random() * 2_400_000),
    starred: false, has_thumb: true, mtime: sec(), negative: partial.negative || '', workflow: partial.workflow ?? null,
    gpu: partial.gpu || 'A100', width: partial.width, height: partial.height, steps: partial.steps, cfg: partial.cfg,
    seed: partial.seed, num_frames: partial.num_frames ?? null, loras: partial.loras || [], has_image: !!partial.has_image,
    chain: !!partial.chain, duration_s: partial.duration_s, media_duration_s: partial.media_duration_s, job_id: partial.job_id, idea: partial.idea, engine: partial.engine,
    comfy: partial.comfy, offload_mode: partial.offload_mode, auto_offload: partial.auto_offload, h3_precision: partial.h3_precision, video_task: partial.video_task,
    video_reference_source: partial.video_reference_source, source_rounds: partial.source_rounds,
    custom_transformer_repo: partial.custom_transformer_repo, custom_transformer_file: partial.custom_transformer_file,
  }
  S.rounds.unshift(r); bumpRev(); return r
}

/* ── 生成队列 ── */
const STAGES: Job['stage'][] = ['provisioning', 'uploading', 'generating', 'downloading', 'done']
function rememberMockLora(row: Lora) {
  S.recentLoras = [row, ...S.recentLoras.filter(r => r.repo_id !== row.repo_id || r.revision !== row.revision || r.weight_name !== row.weight_name)].slice(0, 16)
  if (typeof window !== 'undefined') lsSet('colabreel.mock.recentLoras', S.recentLoras)
}
let jobSequence = 0
let grabSequence = 0
let automaticGrab = false
type DemoJobItem = { seed: number; error?: NonNullable<OperationItem['error_code']> }
const demoJobErrors = new WeakMap<Job, NonNullable<DemoJobItem['error']>>()

function startGrab(options: GrabOptions, automatic = false) {
  const { gpu_pool, poll_rounds, poll_all_proxies } = options
  const target = gpu_pool[0]
  const attempt = ++grabSequence
  automaticGrab = automatic
  S.phase = 'starting'; S.error = ''; S.idleDeadline = null
  const route = S.proxy.profiles.find(profile => profile.id === S.proxy.active)?.label || ''
  S.grab = { gpu: target, round: 1, rounds: poll_rounds || 1, route }
  S.colab.grabbing = true
  S.colab.grab_gpu = target
  S.colab.grab_round = 1
  S.colab.grab_rounds = poll_rounds || 1
  S.colab.grab_route = route
  log(`开始抢卡：${gpu_pool.join(' → ')} · ${poll_rounds || 1} 轮${poll_all_proxies ? ' · 全部代理' : ''}`)
  setTimeout(() => {
    if (attempt !== grabSequence) return
    S.grab = null
    S.colab.grabbing = false; S.colab.grab_gpu = null; S.colab.grab_round = 0; S.colab.grab_rounds = 0; S.colab.grab_route = ''
    S.colab.sessions = [{ name: `colab-${target.toLowerCase()}-${uid('')}`, gpu: target, shape: 'HIGH_RAM', endpoint: `https://colab.example/${target.toLowerCase()}` }]
    syncColabMeta()
    S.colab.rate_per_hour = target === 'H100' ? 6.4 : target === 'T4' ? 1.1 : 3.2
    S.colab.gpu_health[target] = { status: 'ok', at: sec() }
    S.activeGpu = `${target} (HIGH_RAM)`
    log(`抢到 ${target}，实例已就绪`)
    pump()
  }, 1800)
}

function stopGrab() {
  if (!S.grab && !S.colab.grabbing) return
  ++grabSequence
  S.grab = null
  S.colab.grabbing = false; S.colab.grab_gpu = null; S.colab.grab_round = 0; S.colab.grab_rounds = 0; S.colab.grab_route = ''
  pump()
}

function enqueue(p: GeneratePayload, demoItems: DemoJobItem[] = []) {
  if (!S.colab.authed) return fail(400, 'colab_unauthed', '还没有连接 Google Colab，请先在设置里完成授权')
  const waiting = !p.runtime_endpoint && !p.workflow_run_id && (!!p.wait_for_gpu || !!p.grab || (!!S.grab && p.held_only))
  const heldOnly = !!(waiting || p.held_only || p.workflow_run_id || p.runtime_endpoint)
  if (S.phase === 'stopping' || (S.grab && !heldOnly)) return err(409, '算力正在申请或释放', 'busy')
  if (p.grab && !GPUS.some(g => g.id === p.grab?.gpu_pool[0])) return err(400, '请先选择要抢的 GPU')
  if (!p.prompt?.trim()) return err(400, '提示词不能为空')
  if (p.prompt.length > LIMITS.prompt_max) return err(400, `提示词不超过 ${LIMITS.prompt_max} 字`)
  if (p.video_task && (!S.video || S.video.id !== p.video_reference_id)) return err(409, '参考视频已移除或更换')
  if (p.video_task === 'motion' && !S.refs.length) return err(400, '请添加一张人设图')
  if (S.queue.length + (p.count || 1) > LIMITS.queue_max) return fail(409, 'queue_full', `队列已满（最多 ${LIMITS.queue_max} 个），请等当前任务完成`)
  const n = Math.max(1, Math.min(LIMITS.count_max, p.count || 1))
  const base = p.seed === -1 || p.seed == null ? Math.floor(Math.random() * 9_000_000) + 100_000 : p.seed
  const normalizedVideo = p.mode === 'video' ? normalizeVideoModel(p.model) : null
  const modelName = p.mode === 'video'
    ? (normalizedVideo?.ok ? normalizedVideo.value : DEFAULTS.video.model)
    : (p.model || DEFAULTS.image.model)
  const jobs: Job[] = []
  for (let i = 0; i < n; i++) {
    const seed = demoItems[i]?.seed ?? base + i
    const j: Job = {
      id: 'j' + sec().toString().slice(-5) + String(++jobSequence).padStart(3, '0'),
      status: 'queued', mode: p.mode, engine: p.engine || 'diffusers', comfy: p.comfy ?? null,
      model: modelName,
      runtime_endpoint: p.runtime_endpoint || '', held_only: heldOnly,
      workflow: p.workflow || null, gpu: p.gpu, width: p.width, height: p.height, steps: p.steps, seed,
      prompt: p.prompt, created_at: sec(), started_at: null, finished_at: null, stage: waiting ? 'waiting_for_gpu' : 'queued', progress: null,
      round_id: null, boot_s: null, infer_s: null, error: '', retryable: false, retried_as: null,
      workflow_run_id: p.workflow_run_id ?? null, workflow_step_id: p.workflow_step_id ?? null,
    }
    ;(j as Job & { _payload: GeneratePayload })._payload = { ...p, model: modelName, seed }
    const demoError = demoItems[i]?.error
    if (demoError) demoJobErrors.set(j, demoError)
    S.queue.push(j); jobs.push(publicJob(j))
  }
  log(`已入队 ${n} 个${p.mode === 'video' ? '视频' : '生图'}任务 · ${p.width}×${p.height} · ${p.gpu}`)
  if (p.mode === 'image' && modelName) {
    S.recentModels = [modelName, ...S.recentModels.filter(m => m !== modelName)].slice(0, 16)
  }
  for (const row of p.loras || []) rememberMockLora(row)
  if (waiting && p.grab && !S.grab && !S.colab.sessions.some(s => GPUS.some(g => g.id === s.gpu))) startGrab(p.grab, true)
  pump()
  return ok({ ok: true, jobs }, 202)
}

function pump() {
  if (S.phase === 'stopping' || S.grab) return
  for (const j of [...S.queue]) {
    if (!j.held_only && S.running.length) continue
    const eligible = S.colab.sessions.filter(s => GPUS.some(g => g.id === s.gpu) &&
      (j.held_only || j.gpu === s.gpu) && (!j.runtime_endpoint || s.endpoint === j.runtime_endpoint))
    const free = eligible.filter(s => !S.running.some(r => r.runtime_endpoint === s.endpoint))
    let card = free.find(s => !S.queue.some(q => q !== j && q.runtime_endpoint === s.endpoint)) || free[0]
    if (!card && (eligible.length || j.stage === 'waiting_for_gpu')) continue
    S.queue.splice(S.queue.indexOf(j), 1)
    if (j.held_only && !card) {
      j.status = 'error'; j.error = '没有匹配的已持有 GPU'; j.finished_at = sec()
      S.history.unshift(j); S.error = j.error
      continue
    }
    if (!card) {
      card = { name: 'colab-studio', gpu: j.gpu, shape: 'HIGH_RAM', endpoint: `https://colab.example/${j.gpu.toLowerCase()}-${j.id}` }
      S.colab.sessions.push(card); syncColabMeta()
    }
    j.runtime_endpoint = card.endpoint; j.gpu = card.gpu
    S.error = ''
    j.status = 'running'; j.started_at = sec(); j.stage = 'provisioning'
    S.running.push(j); S.idleDeadline = null
    log(`开始任务 ${j.id} · ${j.gpu}`)
    advance(j, 0)
  }
  S.phase = S.running.length ? 'generating' : S.error ? 'error' : S.colab.any_running ? 'ready' : 'idle'
  if (!S.running.length) armIdle()
}
function cancelJob(j: Job) {
  S.running = S.running.filter(r => r !== j)
  S.queue = S.queue.filter(q => q !== j)
  j.status = 'canceled'; j.error = '已取消'; j.finished_at = sec()
  S.history.unshift(j); log(`已取消任务 ${j.id}`)
  if (automaticGrab && !S.queue.some(q => q.stage === 'waiting_for_gpu')) stopGrab()
}
function advance(j: Job, i: number) {
  if (!S.running.includes(j)) return
  const stage = STAGES[i]
  j.stage = stage
  if (stage === 'provisioning') { log(`正在连接 ${j.gpu} 实例…`); setTimeout(() => advance(j, 1), 1400); return }
  if (stage === 'uploading') { S.phase = 'generating'; S.activeGpu = `${j.gpu} (HIGH_RAM)`; log('实例就绪，上传任务参数'); setTimeout(() => advance(j, 2), 900); return }
  if (stage === 'generating') {
    const total = j.steps
    let stepN = 0
    const tick = () => {
      if (!S.running.includes(j)) return
      stepN = Math.min(total, stepN + Math.max(1, Math.round(total / 8)))
      j.progress = { label: '采样', pct: Math.round(stepN / total * 100), detail: `${stepN}/${total}`, rate: '1.6it/s' }
      log(`\r采样 ${stepN}/${total}`)
      if (stepN >= total) setTimeout(() => advance(j, 3), 500)
      else setTimeout(tick, 420)
    }
    tick(); return
  }
  if (stage === 'downloading') { j.progress = { label: '回传', pct: 96, detail: '', rate: '' }; log('回传成品'); setTimeout(() => advance(j, 4), 700); return }
  finish(j)
}
function finish(j: Job) {
  const error = demoJobErrors.get(j)
  if (error) {
    j.status = 'error'; j.stage = 'generating'; j.error = errorCopy(error).text; j.progress = null
    log(`任务失败 · ${j.error}`)
  } else {
    const p = (j as Job & { _payload?: GeneratePayload })._payload
    const r = addRound({
      kind: j.mode, prompt: j.prompt, model: j.model, width: j.width, height: j.height, gpu: j.gpu, steps: j.steps,
      cfg: p?.cfg, seed: j.seed, negative: p?.negative, workflow: j.workflow, num_frames: p?.num_frames,
      loras: p?.loras, has_image: p?.has_image, chain: p?.chain, idea: p?.idea, engine: p?.engine,
      comfy: p?.comfy, offload_mode: p?.offload_mode, auto_offload: p?.auto_offload, h3_precision: p?.h3_precision, video_task: p?.video_task,
      custom_transformer_repo: p?.custom_transformer_repo, custom_transformer_file: p?.custom_transformer_file,
      duration_s: j.started_at ? sec() - j.started_at : undefined, media_duration_s: j.mode === 'video' ? Math.round(((p?.num_frames || 124) / 24) * 10) / 10 : undefined, job_id: j.id,
    })
    j.status = 'done'; j.stage = 'done'; j.round_id = r.id; j.progress = { label: '完成', pct: 100, detail: '', rate: '' }
    log(`任务完成 · 作品 #${+r.id}`)
  }
  j.finished_at = sec()
  S.history.unshift(j); S.running = S.running.filter(r => r !== j)
  pump()
}

/* ── 工作流执行 ── */
const SHOT_LISTS = { llm_script: 'scenes', h3_prompt: 'items' } as const
const SHOT_FIELDS: Record<keyof typeof SHOT_LISTS, readonly ShotField[]> = {
  llm_script: ['keyframe_prompt', 'video_prompt', 'audio_notes', 'search_query', 'prompt'],
  h3_prompt: ['video_prompt', 'prompt'],
}
type MockShot = Partial<Record<ShotField, string>> & {
  shot_id: string; generation: number; field_versions: Partial<Record<ShotField, number>>
  index?: number; scene_index?: number; title?: string; keyframe_round_id?: string
}
const shotGenerations = new Map<string, number>()
let editorRevisionSeq = 0
let timelineRevisionSeq = 0
let operationsRevisionSeq = 0

function bumpRunRevision(run: WfRun): string {
  run.updated_at = sec()
  const rev = `rev_${++editorRevisionSeq}`
  run.editor_revision = rev
  return rev
}

function nextTimelineRev(): string {
  return `tl_${++timelineRevisionSeq}`
}

function nextOpsRev(): string {
  return `oprev_${++operationsRevisionSeq}`
}

const mockId = (prefix: string, size: number) => prefix + crypto.randomUUID().replaceAll('-', '').slice(0, size)
const isShotStep = (type: WfStep['type']): type is keyof typeof SHOT_LISTS => type === 'llm_script' || type === 'h3_prompt'
const outputRows = (run: WfRun, step: WfStep): MockShot[] => isShotStep(step.type)
  ? run.step_states[step.id]?.output[SHOT_LISTS[step.type]] ?? [] : []
const shotSeq = (row: MockShot, i: number) => row.scene_index ?? row.index ?? i + 1

function mockShots(run: WfRun, step: WfStep): Shot[] {
  return outputRows(run, step).map((row, i) => {
    const seq = shotSeq(row, i)
    const related = (kind: 'image_gen' | 'video_gen') => {
      const target = run.workflow.steps.find(s => s.type === kind && (kind === 'image_gen'
        ? s.config.scenes_from === step.id || s.id === step.config.keyframe_from
        : s.config.scenes_from === step.id || s.config.prompts_from === step.id))
      const items: { scene_index: number; round_id: string }[] = target && run.step_states[target.id].output.items || []
      return items.find(item => item.scene_index === seq)?.round_id ?? null
    }
    return { run_id: run.id, step_id: step.id, shot_id: row.shot_id, generation: row.generation, seq, title: row.title ?? '',
      fields: Object.fromEntries(Object.keys(row.field_versions).map(field => [field, row[field as ShotField] ?? ''])),
      field_versions: { ...row.field_versions } as Record<string, number>,
      keyframe_round_id: row.keyframe_round_id || related('image_gen'), clip_round_id: related('video_gen') }
  })
}

function stampOutput(run: WfRun, step: WfStep, output: Record<string, unknown>, replace = true) {
  if (!isShotStep(step.type)) return output
  const slot = `${run.id}:${step.id}`
  const key = SHOT_LISTS[step.type]
  const rows = output[key]
  if (!replace && !Object.hasOwn(output, key)) return output
  const generation = Math.max(1, (shotGenerations.get(slot) ?? 0) + Number(replace))
  shotGenerations.set(slot, generation)
  if (!Array.isArray(rows)) return output
  const fields = SHOT_FIELDS[step.type]
  const previous = replace ? [] : outputRows(run, step)
  return { ...output, [key]: rows.map((row, index) => {
    const old = row.shot_id ? previous.find(shot => shot.shot_id === row.shot_id) : previous[index]
    return { ...row, generation, shot_id: old?.shot_id ?? mockId('sh_', 12), field_versions: Object.fromEntries(fields.map(field => [
      field, (old?.field_versions[field] ?? 1) + Number(!!old && (old[field] ?? '') !== (row[field] ?? '')),
    ])) }
  }) }
}

const TITLES = ['巷口回望', '雨中驻足', '飞船升空', '雾散见湖', '推门而出', '侧身特写', '远景收束', '灯下独行']
function fakeScenes(topic: string, n: number) {
  return Array.from({ length: n }, (_, i) => ({
    index: i + 1,
    title: TITLES[i % TITLES.length],
    duration_s: 5,
    search_query: `${topic.slice(0, 24)} scene ${i + 1} reference`,
    keyframe_prompt: `图1 参考构图，图2 保持角色外观。${topic.slice(0, 40)}，镜头 ${i + 1}：${['远景建立', '中景跟随', '特写情绪', '背影收束'][i % 4]}，电影感光线`,
    video_prompt: `镜头${['缓慢推进', '横向跟随', '轻微上摇', '固定后拉远'][i % 4]}，主体自然移动，环境光稳定`,
    audio_notes: ['雨声与远处低频引擎', '脚步踩过积水', '风声穿过巷口', '环境底噪渐弱'][i % 4],
  }))
}
function wfLog(r: WfRun, msg: string) { r.logs.push(new Date().toLocaleTimeString('zh-CN', { hour12: false }) + '  ' + msg); r.updated_at = sec() }

function execStep(r: WfRun, st: WfStep): Record<string, unknown> {
  const cfg = st.config
  if (st.type === 'llm_script') {
    if (cfg.output_format === 'text') return { format: 'text', text: r.topic }
    const n = Math.max(1, Math.min(8, +cfg.scene_count || 3))
    return { format: 'storyboard', model: S.llm.active?.model || '', title: r.topic.slice(0, 30) || '未命名短片', style_bible: '冷暖对撞的电影感光线，胶片颗粒，角色外观全程一致', scenes: fakeScenes(r.topic || '主题', n), text: '' }
  }
  if (st.type === 'web_asset_fetch') {
    const n = Math.max(1, Math.min(6, +cfg.max_images || 2))
    const images = Array.from({ length: n }, (_, i) => {
      const fn = `web_${st.id}_${i + 1}.jpg`
      S.urls[fn] = makeArt({ w: 768, h: 768, seed: 400 + i * 17, label: `参考 ${i + 1}` })
      r.assets.push({ filename: fn, bytes: 180_000 })
      return { filename: fn, title: `参考图 ${i + 1}`, source_url: cfg.url || 'https://images.example/search' }
    })
    return { source_url: cfg.url || '', search_query: cfg.search_query || r.topic, page_summary: '检索到构图清晰的参考图', images, count: images.length }
  }
  if (st.type === 'image_gen') {
    const rawScenes = (r.step_states[cfg.scenes_from]?.output?.scenes as { index?: number; scene_index?: number; title?: string; keyframe_prompt?: string }[] | undefined) ?? []
    const rawSceneIdx = cfg.scene_index
    const targetScene = (rawSceneIdx !== undefined && rawSceneIdx !== null && rawSceneIdx !== '')
      ? Number(rawSceneIdx)
      : null
    if (targetScene !== null && (!Number.isInteger(targetScene) || targetScene < 1)) {
      throw Error('镜头编号需要为正整数')
    }
    const maxScenes = Math.max(1, Math.min(8, +cfg.max_scenes || 6))
    let selected: { index?: number; scene_index?: number; title?: string; keyframe_prompt?: string }[]
    if (targetScene !== null) {
      if (rawScenes.length) {
        const matched = rawScenes.find((sc, pos) => (sc.index ?? sc.scene_index ?? pos + 1) === targetScene)
          ?? (targetScene <= rawScenes.length ? rawScenes[targetScene - 1] : undefined)
        if (!matched) throw Error(`上游分镜中不存在第 ${targetScene} 镜（共 ${rawScenes.length} 镜）`)
        selected = [matched]
      } else {
        selected = [{ index: targetScene, title: `镜头 ${targetScene}`, keyframe_prompt: r.topic }]
      }
    } else if (rawScenes.length) {
      selected = rawScenes.slice(0, maxScenes)
    } else {
      selected = [{ index: 1, title: '单帧', keyframe_prompt: r.topic }]
    }
    const items = selected.map((s, i) => {
      const scIdx = targetScene !== null ? targetScene : (s.index ?? s.scene_index ?? i + 1)
      const round = addRound({
        kind: 'image',
        prompt: s.keyframe_prompt || r.topic,
        model: String(cfg.model || DEFAULTS.image.model),
        width: +cfg.width || 1280,
        height: +cfg.height || 768,
        gpu: String(cfg.gpu || 'A100'),
        steps: +cfg.steps || 35,
        cfg: +cfg.cfg || 5,
        seed: 1000 + scIdx - 1,
      })
      return { round_id: round.id, title: s.title || `镜头 ${scIdx}`, scene_index: scIdx }
    })
    return { items, round_ids: items.map(it => it.round_id), count: items.length }
  }
  if (st.type === 'h3_prompt' || st.type === 'video_gen') {
    const state = r.step_states
    const videoFrom = activeFields(st, STEP_CATALOG).some(([field]) => field === 'video_from') && cfg.video_from
    const source = videoFrom ? state[videoFrom] : null
    const clips: { scene_index: number; round_id: string; title?: string }[] = source?.output.final_round_id
      ? [{ scene_index: 1, round_id: source.output.final_round_id }] : source?.output.items || []
    if (videoFrom && (source?.status !== 'done' || !clips.length)) throw Error('上游步骤没有可用的视频产出')
    const prompts = state[cfg.prompts_from]?.output.items || []
    const keyframes = state[cfg.keyframe_from]?.output.items || []
    const scenes = state[cfg.scenes_from]?.output.scenes || []
    const shots = Array.from({ length: Math.max(scenes.length, prompts.length, keyframes.length) || clips.length || 1 }, (_, i) => {
      const scene = scenes[i] || {}, prompt = prompts[i] || {}, keyframe = keyframes[i] || {}
      const index = prompt.scene_index || scene.index || keyframe.scene_index || clips[i]?.scene_index || i + 1
      const clip = clips.length === 1 ? clips[0] : clips.find(c => c.scene_index === index)
      if (clips.length && !clip) throw Error(`上游视频步骤没有镜头 ${index} 的片段`)
      const id = cfg.workflow === 'ref2va' && (clip?.round_id || cfg.video_round_id || prompt.video_round_id)
      if (id && !S.rounds.some(round => round.id === id && round.kind === 'video')) throw Error('参考视频已移除')
      const text = prompt.video_prompt || scene.video_prompt || r.topic
      return { scene_index: index, title: prompt.title || scene.title || keyframe.title || clips[i]?.title || `镜头 ${index}`,
        keyframe_round_id: prompt.keyframe_round_id || keyframe.round_id || null,
        ...(id ? { video_round_id: id, video_task: clip || cfg.video_round_id ? cfg.video_task : prompt.video_task } : {}),
        video_prompt: st.type === 'h3_prompt' ? `【画面】${text}\n【运镜】平稳推进，主体保持在画面三分线\n【声音】${scene.audio_notes || '自然环境音'}` : text }
    })
    if (st.type === 'h3_prompt') return { workflow: cfg.workflow, num_frames: cfg.num_frames || 124, items: shots, count: shots.length }
    const videoModelRes = normalizeVideoModel(cfg.model)
    const videoModel = videoModelRes.ok ? videoModelRes.value : DEFAULTS.video.model
    const items = shots.map(s => {
      const round = addRound({ kind: 'video', prompt: s.video_prompt, model: videoModel, width: +cfg.width || 1280, height: +cfg.height || 768, gpu: String(cfg.gpu || 'H100'), steps: +cfg.steps || 30,
        workflow: cfg.workflow, num_frames: +cfg.num_frames || 124, media_duration_s: Math.round((+cfg.num_frames || 124) / 24 * 10) / 10,
        ...(s.video_round_id ? { video_task: s.video_task, video_reference_source: `round:${s.video_round_id}`, source_rounds: [s.video_round_id] } : {}) })
      return { round_id: round.id, title: s.title, scene_index: s.scene_index }
    })
    return { items, round_ids: items.map(it => it.round_id), count: items.length }
  }
  if (st.type === 'video_stitch') {
    const fromUpstream = activeFields(st, STEP_CATALOG).some(([field]) => field === 'clips_from')
    const clipSources = normalizeMultiSource(cfg.clips_from)
    let clips: string[]
    if (fromUpstream) {
      clips = []
      for (const sourceId of clipSources) {
        const sourceIds = r.step_states[sourceId]?.output?.round_ids as string[] | undefined
        if (!Array.isArray(sourceIds) || !sourceIds.length) {
          throw Error(`上游视频步骤 ${sourceId} 没有可用的视频片段`)
        }
        clips.push(...sourceIds.map(id => String(id).trim()).filter(Boolean))
      }
    } else {
      clips = Array.isArray(cfg.clip_round_ids)
        ? cfg.clip_round_ids.map((id: unknown) => String(id).trim()).filter(Boolean)
        : []
    }
    if (!clips.length) throw Error('没有找到可拼接的视频作品')
    const missing = clips.filter(id => !S.rounds.some(round => round.id === id && round.kind === 'video'))
    if (missing.length) {
      throw Error(`部分待拼接的视频片段缺失或非视频作品，已中止合成：${missing.join(', ')}`)
    }
    const round = addRound({ kind: 'video', prompt: `[长视频工作流成片] ${r.topic || r.workflow.name}`, model: 'Workflow Studio · FFmpeg', width: +cfg.target_width || 1280, height: +cfg.target_height || 768, workflow: 'stitch', media_duration_s: clips.length * 5 })
    return { final_round_id: round.id, source_rounds: clips, clip_count: clips.length, duration_s: clips.length * 5, transition: cfg.transition || 'fade', width: +cfg.target_width || 1280, height: +cfg.target_height || 768 }
  }
  return {}
}

function finishMockRunState(
  r: WfRun,
  scope: ReadonlySet<string>,
  parents: ReadonlyMap<string, ReadonlySet<string>>,
  opts: { pauseReason?: string; pausedStepId?: string } = {},
) {
  const states = r.step_states
  const pending = r.workflow.steps
    .map(step => step.id)
    .filter(sid => scope.has(sid) && states[sid]?.status === 'pending')
  const failures = r.workflow.steps
    .filter(step => states[step.id]?.status === 'error')
    .map(step => `步骤「${step.name}」失败：${states[step.id]?.error || ''}`)
  const skipped = new Set(
    r.workflow.steps.map(step => step.id).filter(sid => states[sid]?.status === 'skipped'),
  )
  const blocked = pending.flatMap(sid => {
    const sources = [...(parents.get(sid) ?? [])].filter(dep => skipped.has(dep)).sort()
    return sources.length ? [`${sid} ← ${sources.join('、')}`] : []
  })
  const effectivePauseReason = opts.pauseReason ?? r.pause_reason
  const effectivePausedStepId = opts.pausedStepId ?? r.paused_step_id

  let nextStatus: WfRun['status']
  let message: string
  if (r.status === 'canceled') {
    nextStatus = 'canceled'
    message = '工作流已终止'
  } else if (failures.length) {
    nextStatus = 'error'
    message = failures.join('。')
  } else if (blocked.length) {
    nextStatus = 'error'
    message = `以下步骤依赖已禁用的上游：${blocked.join('；')}`
  } else if (pending.length && !effectivePauseReason) {
    nextStatus = 'error'
    message = `以下步骤无法继续执行：${[...pending].sort().join('、')}`
  } else if (r.workflow.steps.every(step => {
    const status = states[step.id]?.status
    return status === 'done' || status === 'skipped'
  })) {
    nextStatus = 'done'
    message = '工作流执行完成'
  } else {
    nextStatus = 'paused'
    message = effectivePauseReason || '所选步骤已完成，可继续执行剩余步骤'
  }

  r.status = nextStatus
  r.error = nextStatus === 'error' ? message : ''
  r.pause_reason = nextStatus === 'paused' ? message : ''
  r.paused_step_id = nextStatus === 'paused' ? (effectivePausedStepId || '') : ''
  r.current_step_id = null
  bumpRunRevision(r)
  wfLog(r, message)
  if (nextStatus === 'done') {
    log(`工作流「${r.workflow.name}」完成`)
  }
}

function driveRun(r: WfRun, fromId?: string, single = false) {
  const allSteps = r.workflow.steps
  const validation = validateWorkflowGraph(allSteps, STEP_CATALOG)
  if (!validation.ok) {
    r.status = 'error'
    r.error = validation.message
    r.current_step_id = null
    r.paused_step_id = ''
    bumpRunRevision(r)
    return
  }
  const parents = stepParents(allSteps, STEP_CATALOG)
  const { order, cycle } = topologicalStepOrder(allSteps, STEP_CATALOG)
  if (cycle) {
    r.status = 'error'
    r.error = `工作流存在循环依赖：${cycle.join(' → ')}`
    r.current_step_id = null
    r.paused_step_id = ''
    bumpRunRevision(r)
    return
  }

  let scope: Set<string>
  if (fromId) {
    scope = single ? new Set([fromId]) : downstreamStepIds(allSteps, fromId, STEP_CATALOG)
    for (const sid of scope) {
      const ss = r.step_states[sid]
      if (ss) {
        ss.status = 'pending'
        ss.error = ''
        ss.progress = ''
      }
    }
  } else {
    const pendingIds = order
      .filter(s => r.step_states[s.id]?.status !== 'done' && r.step_states[s.id]?.status !== 'skipped')
      .map(s => s.id)
    if (!pendingIds.length) {
      scope = new Set(order.map(s => s.id))
      for (const s of order) {
        const ss = r.step_states[s.id]
        if (ss) {
          ss.status = 'pending'
          ss.error = ''
          ss.progress = ''
        }
      }
    } else {
      scope = new Set(pendingIds)
    }
  }

  r.status = 'running'
  r.error = ''
  r.pause_reason = ''
  r.paused_step_id = ''
  bumpRunRevision(r)

  const runNext = () => {
    if (r.status === 'canceled') return
    for (const step of order) {
      if (!scope.has(step.id)) continue
      const ss = r.step_states[step.id]
      if (ss?.status === 'pending' && step.enabled === false) {
        ss.status = 'skipped'
        ss.progress = '已禁用跳过'
      }
    }
    const remaining = order.filter(step => scope.has(step.id) && r.step_states[step.id]?.status === 'pending')
    if (!remaining.length) {
      finishMockRunState(r, scope, parents)
      return
    }
    const st = remaining.find(step =>
      [...(parents.get(step.id) ?? [])].every(depId => r.step_states[depId]?.status === 'done'),
    )
    if (!st) {
      finishMockRunState(r, scope, parents)
      return
    }
    r.current_step_id = st.id
    const ss = r.step_states[st.id]
    ss.status = 'running'; ss.started_at = sec(); ss.error = ''; ss.progress = '执行中'
    wfLog(r, `开始步骤「${st.name}」`)
    setTimeout(() => {
      if (r.status === 'canceled') return
      try {
        ss.output = stampOutput(r, st, execStep(r, st)); ss.status = 'done'; ss.finished_at = sec(); ss.progress = ''
        if (st.type === 'llm_script' || st.type === 'h3_prompt') {
          rememberWriting(r.id, 'workflow', st.name, JSON.stringify(ss.output, null, 2), [], writingKey(r.id)!, { background: true, step_id: st.id })
        }
        wfLog(r, `步骤「${st.name}」完成`)
      } catch (e) {
        ss.status = 'error'
        ss.error = String(e)
        finishMockRunState(r, scope, parents)
        return
      }
      const hasMorePending = order.some(
        step => scope.has(step.id) && step.enabled !== false && r.step_states[step.id]?.status === 'pending',
      )
      if (single) {
        finishMockRunState(r, scope, parents, {
          pauseReason: `「${st.name}」已完成，检查结果后继续`,
          pausedStepId: st.id,
        })
        return
      }
      if (st.pause_after && hasMorePending) {
        finishMockRunState(r, scope, parents, {
          pauseReason: `「${st.name}」已完成，检查结果后继续`,
          pausedStepId: st.id,
        })
        return
      }
      runNext()
    }, 1100)
  }
  runNext()
}

function freshStates(steps: WfStep[]) {
  return Object.fromEntries(steps.map(s => [s.id, { status: 'pending' as const, started_at: null, finished_at: null, progress: '', output: {}, error: '' }]))
}
function makeRun(wf: WfDef, topic: string, reqId?: string): WfRun {
  const now = sec()
  const id = reqId ? `wr_${reqId}` : `wr_${String(now % 1_000_000).padStart(6, '0')}_${Math.floor(Math.random() * 9000 + 1000)}`
  const run: WfRun = {
    id, topic, workflow: structuredClone(wf), status: 'draft', current_step_id: null, pause_reason: '', paused_step_id: '', error: '',
    step_states: freshStates(wf.steps), logs: [new Date().toLocaleTimeString('zh-CN', { hour12: false }) + `  已创建工作流实例「${wf.name}」`],
    created_at: now, updated_at: now, assets: [], editor_revision: `rev_${++editorRevisionSeq}`,
  }
  S.runs.unshift(run); return run
}

/* ── 路由 ── */
function body<T>(b: unknown): T { return (b || {}) as T }

const mockDshStatus: DshStatus = {
  enabled: true,
  connected: true,
  running: true,
  ready: true,
  host: '127.0.0.1',
  port: null,
  host_profile: 'desktop',
  host_version: '0.1.0',
  plugin_version: '1.0.0',
  bridge_token: 'mock-bridge-token-123456',
  connected_at: '2026-11-29T00:00:00Z',
  web_url: null,
  preset: 'standard',
  default_model: { provider: 'deepseek-official', model: 'deepseek-chat' },
  routable: true,
  groups: [{
    id: 'deepseek-official',
    name: 'DeepSeek',
    models: [
      { id: 'deepseek-chat', name: 'deepseek-chat' },
      { id: 'deepseek-reasoner', name: 'deepseek-reasoner' },
    ],
  }],
  routable_providers: ['deepseek-official'],
  presets: [{ id: 'standard', order: 1 }, { id: 'minimal', order: 3 }],
  plugins: [
    { name: 'colabreel', title: 'ColabReel Bridge', version: '1.2.1', description: '为工作台会话提供创作工具与提示词技能', enabled: true, installed: true, official: false, removable: true },
  ],
  skills: [
    { name: 'h3-prompt-writing', description: 'MiniMax H3 视频提示词写作规范', source: 'colabreel' },
    { name: 'image-prompt-writing', description: '图像生成与多图编辑提示词写作规范', source: 'colabreel' },
  ],
  commands: [
    { name: 'compact', description: '压缩当前对话上下文', args_hint: '', source: 'command' },
    { name: 'h3-prompt-writing', description: '编写 MiniMax-H3 视频提示词', args_hint: '<画面描述>', source: 'skill:colabreel' },
    { name: 'image-prompt-writing', description: '编写或改写生图与多图编辑提示词', args_hint: '<画面描述>', source: 'skill:colabreel' },
  ],
  builtin_tools: Object.fromEntries(STATIC_TOOLS.map(name => [name, toolLabel(name)])),
  error: '',
}

interface MockTurnLease {
  key: string
  exchangeId: string
  scopeKey: string
  stopped: boolean
  finished: boolean
  timer: ReturnType<typeof setTimeout> | null
  commit: () => Promise<AgentEvent[]>
  cancel: () => Promise<void>
}

const TERMINAL_REPLAY_TTL_MS = 30_000
const TERMINAL_REPLAY_MAX = 64

const conversations = new Map<string, SavedAgentExchange[]>()
const conversationRevisions = new Map<string, string>()
const activeRewrites = new Map<string, string>()
const pendingTurnReservations = new Map<string, { key: string; scopeKey: string }>()
const activeTurns = new Map<string, MockTurnLease>()
const pendingTurnCommits = new Map<string, { promise: Promise<AgentEvent[]>; key: string; scopeKey: string }>()
const terminalTurnResults = new Map<string, { events: AgentEvent[]; expiresAt: number }>()
const mockSessions = new Map<string, AgentSession>()
const chatImages = new Map<string, Map<string, string>>()

function pruneTerminalTurnResults(now = Date.now()) {
  for (const [k, entry] of terminalTurnResults.entries()) {
    if (entry.expiresAt <= now) terminalTurnResults.delete(k)
  }
  while (terminalTurnResults.size > TERMINAL_REPLAY_MAX) {
    const oldest = terminalTurnResults.keys().next().value
    if (!oldest) break
    terminalTurnResults.delete(oldest)
  }
}

function recordTerminalTurnResult(leaseKey: string, events: AgentEvent[]) {
  const now = Date.now()
  pruneTerminalTurnResults(now)
  terminalTurnResults.delete(leaseKey)
  terminalTurnResults.set(leaseKey, { events: structuredClone(events), expiresAt: now + TERMINAL_REPLAY_TTL_MS })
  pruneTerminalTurnResults(now)
}

function getTerminalTurnResult(leaseKey: string): AgentEvent[] | null {
  const entry = terminalTurnResults.get(leaseKey)
  if (!entry) return null
  if (entry.expiresAt <= Date.now()) {
    terminalTurnResults.delete(leaseKey)
    return null
  }
  return structuredClone(entry.events)
}

function hasActiveTurnForKey(targetKey: string): boolean {
  if (!targetKey) return false
  if ([...activeRewrites.values()].includes(targetKey)) return true
  for (const reserved of pendingTurnReservations.values()) {
    if (reserved.key === targetKey) return true
  }
  for (const lease of activeTurns.values()) {
    if (!lease.finished && lease.key === targetKey) return true
  }
  for (const pending of pendingTurnCommits.values()) {
    if (pending.key === targetKey) return true
  }
  return false
}

function hasActiveTurnForScope(targetScope: string): boolean {
  if (!targetScope) return false
  for (const rk of activeRewrites.values()) {
    if (rk === targetScope || mockSessions.get(rk)?.scope === targetScope) return true
  }
  for (const reserved of pendingTurnReservations.values()) {
    if (reserved.key === targetScope || reserved.scopeKey === targetScope) return true
  }
  for (const lease of activeTurns.values()) {
    if (!lease.finished && (lease.key === targetScope || lease.scopeKey === targetScope)) {
      return true
    }
  }
  for (const pending of pendingTurnCommits.values()) {
    if (pending.key === targetScope || pending.scopeKey === targetScope) return true
  }
  return false
}

export const chatImageUrl = (key: string, id: string) => chatImages.get(key)?.get(id) ?? ''

async function loadChatImages(key: string) {
  if (!chatImages.has(key)) {
    const saved = await readChatImages(key)
    if (!chatImages.has(key)) chatImages.set(key, saved)
  }
}

function bumpConversationRev(key: string) {
  conversationRevisions.set(key, nextTimelineRev())
}

function persistChat(scope: string, key?: string, options: { deleted?: string; newImages?: boolean } = {}) {
  const rows = key ? conversations.get(key) ?? [] : []
  const images = key ? chatImages.get(key) : undefined
  const retained = new Set(rows.flatMap(row => (row.attachments ?? []).map(image => image.id)))
  let imagesChanged = options.newImages
  if (images) for (const id of images.keys()) {
    if (!retained.has(id)) { images.delete(id); imagesChanged = true }
  }
  const operations = [...mockOperations.values()].filter(op => op.scope_key === key)
  return saveChatHistory([...mockSessions.values()].filter(s => s.scope === scope), key ? { key, rows, operations } : undefined,
    imagesChanged ? images : undefined, options.deleted)
}

function writingKey(scope: string, requested?: string | null) {
  if (requested) return requested === scope || mockSessions.get(requested)?.scope === scope ? requested : null
  return [...mockSessions.values()].find(s => s.scope === scope && s.active)?.key ?? scope
}

function rememberWriting(scope: string, workspace: AgentSession['workspace'], user: string, answer: string, cards: Proposal[] = [], key = writingKey(scope)!, opts?: { background?: boolean; step_id?: string }) {
  const previous = mockSessions.get(key)
  const bg = !!opts?.background
  mockSessions.set(key, { key, scope, title: previous?.title || user.slice(0, 48), workspace, active: previous?.active ?? true, running: false,
    updated_at: new Date().toISOString(), preview: answer.slice(0, 80), message_count: (previous?.message_count ?? 0) + 1,
    run_id: workspace === 'workflow' ? scope : null, active_operations: 0, background: previous?.background ?? false })
  conversations.set(key, [...(conversations.get(key) ?? []).slice(-23), { id: mockId('', 32), user, answer,
    state: 'done', tools: [], proposals: cards, instructions: '根据当前创作要求给出完整成稿。',
    ...(bg ? { background: true, step_id: opts?.step_id ?? null } : {}) }])
  bumpConversationRev(key)
  void persistChat(scope, key)
}

const proposals = new Map<string, Proposal>()
const adoptedProposals = new Map<string, ShotWriteResult>()
const mockOperations = new Map<string, Operation>()
let operationsRev = nextOpsRev()
const masks = new Map<string, MaskRecord>()
const composerUndo = new Map<string, { proposalId: string; expires: number; consumed: boolean }>()
const shotUndo = new Map<string, { runId: string; stepId: string; edits: ShotEdit[]; consumed: boolean; expires: number; proposalId?: string }>()
const agentUses: { name: string; at: number; latency: number; code?: AgentErrorCode; proposalId?: string }[] = []

function makeOperation(key: string, turn: AgentTurnBody) {
  const video = turn.workspace === 'video' || /视频/.test(turn.message)
  const total = Math.min(4, Math.max(1, Number(turn.message.match(/([1-4])\s*[张段]/)?.[1]) || turn.composer?.count || 1))
  const refs = S.rounds.filter(r => r.kind === 'image').slice(0, 2)
  const items: OperationItem[] = Array.from({ length: total }, (_, i) => ({ item_key: String(i + 1), seq: i + 1,
    job_id: null, round_id: null, state: 'awaiting_approval', error_code: null }))
  const op: Operation = { operation_id: mockId('op_', 24), kind: video ? 'video' : 'image', scope_key: key,
    state: 'awaiting_approval', total, done: 0, items, created_at: sec(), updated_at: sec(), needs_compute: !S.colab.authed,
    model: video ? 'MiniMax-H3' : 'Qwen-Image-2.1', width: turn.composer?.width ?? 1280, height: turn.composer?.height ?? 768,
    num_frames: video ? turn.composer?.num_frames ?? 124 : null,
    references: refs.map(ref => ({ id: ref.id, thumb: S.urls[ref.id], label: ref.prompt })), results: [],
  }
  mockOperations.set(op.operation_id, op)
  operationsRev = nextOpsRev()
  return op
}

function updateMockOperation(op: Operation) {
  const states = new Set(op.items.map(item => item.state))
  op.state = states.has('awaiting_approval') ? 'awaiting_approval' : states.has('running') ? 'running'
    : states.has('queued') ? 'queued' : states.size === 1 && states.has('done') ? 'done'
      : states.has('done') ? 'partial' : states.has('unknown') ? 'unknown' : states.has('failed') ? 'failed' : 'canceled'
  op.done = op.items.filter(item => item.state === 'done').length
  op.updated_at = sec()
  operationsRev = nextOpsRev()
  const session = mockSessions.get(op.scope_key)
  if (session) void persistChat(session.scope, session.key)
}

function submitMockOperation(op: Operation, items: OperationItem[], retry: boolean, compute: GenerationCompute) {
  if (!items.length) return ok(op)
  if (!S.colab.authed) return fail(400, 'colab_unauthed')
  if (S.queue.length + items.length > LIMITS.queue_max) return fail(409, 'queue_full')
  const waiting = !!(compute.wait_for_gpu || compute.grab || S.grab)
  const held = S.colab.sessions.find(s => GPUS.some(g => g.id === s.gpu))
  const payload: GeneratePayload = { mode: op.kind, prompt: op.references[0]?.label || op.model, negative: '', loras: [], has_image: false,
    gpu: compute.grab?.gpu_pool[0] ?? held?.gpu ?? 'A100', gpu_pool: [], poll_rounds: 1, poll_all_proxies: false,
    width: op.width, height: op.height, steps: 35, cfg: 5, seed: items[0].seq, count: items.length,
    num_frames: op.num_frames ?? undefined, ...compute, wait_for_gpu: waiting }
  const demoItems: DemoJobItem[] = items.map(({ seq }) => ({ seed: seq,
    error: !waiting && !retry && seq > 2 ? (seq % 2 ? 'media_invalid' : 'model_error') : undefined,
  }))
  const result = enqueue(payload, demoItems)
  if (result.status !== 202) return fail(result.status, result.status === 409 ? 'busy' : 'invalid_argument')
  const { jobs } = result.json as GenerationResult
  items.forEach((item, index) => Object.assign(item, { job_id: jobs[index].id, state: 'queued', error_code: null }))
  updateMockOperation(op)
  return ok(structuredClone({ ...op, needs_compute: !S.colab.authed }))
}

function mockOperationRoute(method: string, id: string | undefined, action: string | undefined, raw: unknown, q: URLSearchParams) {
  const view = (op: Operation) => {
    let changed = false
    for (const item of op.items) {
      if (item.state !== 'queued' && item.state !== 'running') continue
      const job = [...S.running, ...S.history].find(j => j.id === item.job_id)
      if (!job || job.status === 'queued' || job.status === item.state) continue
      item.state = job.status === 'error' ? 'failed' : job.status
      item.round_id = job.round_id
      if (item.state === 'failed') item.error_code = (job.started_at !== null ? demoJobErrors.get(job) : undefined) ?? 'internal_error'
      if (job.round_id) op.results.push({ id: job.round_id, thumb: S.urls[job.round_id], label: job.prompt })
      changed = true
    }
    if (changed) updateMockOperation(op)
    return structuredClone({ ...op, needs_compute: !S.colab.authed })
  }
  if (method === 'GET' && !id) {
    const scope = q.get('scope_key')
    const operations = [...mockOperations.values()].reverse().filter(op => !scope || op.scope_key === scope).slice(0, 24).map(view)
    return ok({ operations, revision: operationsRev })
  }
  const op = id && mockOperations.get(id)
  if (!op) return fail(404, 'not_found')
  if (method === 'GET' && !action) return ok(view(op))
  if (method !== 'POST') return fail(404, 'not_found')
  view(op)
  if (action === 'approve') return submitMockOperation(op, op.items.filter(i => i.state === 'awaiting_approval'), false, body<GenerationCompute>(raw))
  if (action === 'retry-failed') {
    const { item_keys: keys, ...compute } = body<GenerationCompute & { item_keys?: string[] }>(raw)
    if (keys && (!keys.length || keys.some(key => !op.items.some(i => i.item_key === key)))) return fail(400, 'invalid_argument')
    return submitMockOperation(op, op.items.filter(i => i.state === 'failed' && (!keys || keys.includes(i.item_key))), true, compute)
  }
  if (action === 'cancel') {
    for (const item of op.items) if (['awaiting_approval', 'queued', 'running', 'unknown'].includes(item.state)) {
      const job = [...S.queue, ...S.running].find(j => j.id === item.job_id)
      if (job) cancelJob(job)
      item.state = 'canceled'
    }
    pump()
    updateMockOperation(op)
    return ok(view(op))
  }
  return fail(404, 'not_found')
}

function mockComposerWrite(proposal: Proposal | undefined, raw: unknown, undo: boolean, undoId?: string) {
  const current = body<ComposerPrompt>(raw)
  if (undo) {
    const record = undoId ? composerUndo.get(undoId) : undefined
    if (!record || !proposal || proposal.kind !== 'composer') return fail(404, 'not_found')
    if (record.consumed || record.expires <= sec()) return fail(409, 'shot_conflict', undefined, { status: 'expired', conflicts: [] })
    const before = proposal.before[0].text, after = proposal.after[0].text
    if (proposal.target.workspace !== current.workspace || current.prompt !== after) {
      return fail(409, 'shot_conflict', undefined, { conflicts: [] })
    }
    record.consumed = true
    proposal.status = 'undone'
    if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
    return ok({ workspace: current.workspace, prompt: before, proposal: proposalView(proposal) })
  }
  if (!proposal || proposal.kind !== 'composer') return fail(404, 'not_found')
  const before = proposal.before[0].text, after = proposal.after[0].text
  if (proposal.target.workspace !== current.workspace) return fail(409, 'shot_conflict', undefined, { conflicts: [] })
  if (proposal.status === 'applied' && (current.prompt === before || current.prompt === after)) {
    return ok({ workspace: current.workspace, prompt: after, proposal: proposalView(proposal) })
  }
  const { status } = proposalView(proposal)
  if (status !== 'pending') return fail(409, 'shot_conflict', undefined, { status, conflicts: [] })
  if (current.prompt !== before) return fail(409, 'shot_conflict', undefined, { conflicts: [] })
  proposal.undo_id = mockId('un_', 24)
  composerUndo.set(proposal.undo_id, { proposalId: proposal.proposal_id, expires: sec() + 1800, consumed: false })
  proposal.status = 'applied'
  if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
  return ok({ workspace: current.workspace, prompt: after, proposal: proposalView(proposal) })
}

function proposalView(proposal: Proposal): Proposal {
  const status = proposal.status === 'pending' && proposal.expires_at <= sec() ? 'expired' : proposal.status
  return structuredClone({ ...proposal, status })
}

function mockRewrite(run: WfRun, step: WfStep, input: RewriteInput): Proposal | AgentErrorCode {
  if (run.status === 'running') return 'running_locked'
  if (!isShotStep(step.type) || !input.instruction?.trim()) return 'invalid_argument'
  const field = input.field ?? (step.type === 'llm_script' ? 'keyframe_prompt' : 'video_prompt')
  if (!SHOT_FIELDS[step.type].includes(field)) return 'invalid_argument'
  const all = mockShots(run, step)
  const ids = input.shot_ids ?? []
  const shots = ids.length ? ids.flatMap(id => all.filter(shot => shot.shot_id === id)) : all
  if (!shots.length || (ids.length && shots.length !== ids.length)) return 'not_found'
  if (shots.length > 8 || new Set(ids).size !== ids.length) return 'invalid_argument'
  const explicit = input.reference_round_ids ?? []
  if (explicit.some(id => !S.rounds.some(round => round.id === id && round.kind === 'image'))) return 'media_invalid'
  const withKeyframes = new Set([...explicit, ...shots.flatMap(shot => shot.keyframe_round_id ? [shot.keyframe_round_id] : [])])
  const refs = [...withKeyframes].flatMap(id => {
    const round = S.rounds.find(item => item.id === id && item.kind === 'image')
    return round ? [{ id, thumb: S.urls[id], label: round.prompt.slice(0, 80) }] : []
  })
  const before = shots.map(shot => ({ shot_id: shot.shot_id, n: shot.seq, text: shot.fields[field] }))
  const after = before.map(shot => ({ ...shot,
    text: `${shot.text.replace('电影感光线', '斜侧逆光勾出人物轮廓')}。${input.instruction.trim()}。低机位从前景掠过，焦点落在人物的动作上，背景保留层次。` }))
  const readset = shots.map(shot => ({ shot_id: shot.shot_id, generation: shot.generation, field,
    expected_version: shot.field_versions[field] }))
  const now = sec()
  const proposal: Proposal = { proposal_id: mockId('pr_', 24), scope_key: run.id, kind: 'shots', run_id: run.id, step_id: step.id,
    target: { shot_ids: shots.map(shot => shot.shot_id), field, instruction: input.instruction, reference_round_ids: explicit, conflicts: [] },
    before, after, readset, writeset: readset.map((read, i) => ({ ...read, value: after[i].text })), references_used: refs,
    model: 'mock', status: 'pending', undo_id: null, created_at: now, expires_at: now + 86400 }
  proposals.set(proposal.proposal_id, proposal)
  return proposalView(proposal)
}

function mockWrite(run: WfRun, stepId: string, edits: ShotEdit[], atomicity: ProposalAction['atomicity'],
  proposal?: Proposal, undoing = false): ShotWriteResult | ReturnType<typeof fail> {
  if (run.status === 'running') return fail(409, 'running_locked')
  const step = run.workflow.steps.find(s => s.id === stepId)
  const rows = step ? outputRows(run, step) : []
  const projects = new Map(rows.map((row, i) => [row.shot_id, { row, n: shotSeq(row, i) }]))
  const conflicts: ShotConflict[] = edits.flatMap(edit => {
    const entry = projects.get(edit.shot_id)
    const version = entry?.row.field_versions[edit.field]
    return entry?.row.generation === edit.generation && version === edit.expected_version ? [] : [{
      shot_id: edit.shot_id, field: edit.field, expected_version: edit.expected_version, current_version: version ?? null,
      expected_generation: edit.generation, current_generation: entry?.row.generation ?? null,
      n: entry?.n ?? proposal?.before.find(item => item.shot_id === edit.shot_id)?.n,
    }]
  })
  const conflictKeys = new Set(conflicts.map(conflict => `${conflict.shot_id}:${conflict.field}`))
  const accepted = edits.filter(edit => !conflictKeys.has(`${edit.shot_id}:${edit.field}`))
  if (!accepted.length || (conflicts.length && atomicity !== 'per_shot')) return fail(409, 'shot_conflict', undefined, { conflicts })
  const inverse: ShotEdit[] = []
  const changes = accepted.flatMap(edit => {
    const { row, n } = projects.get(edit.shot_id)!
    const previous = row[edit.field] ?? ''
    if (previous === edit.value) return []
    const version = edit.expected_version + 1
    inverse.push({ ...edit, expected_version: version, value: previous })
    row.field_versions[edit.field] = version
    row[edit.field] = edit.value
    return [{ shot_id: edit.shot_id, n, field: edit.field, generation: edit.generation, version, value: edit.value }]
  })
  let undoId: string | null = null
  if (proposal && !undoing && inverse.length) {
    undoId = mockId('un_', 24)
    shotUndo.set(undoId, { runId: run.id, stepId, edits: inverse, consumed: false, expires: sec() + 86400, proposalId: proposal.proposal_id })
  }
  if (proposal) {
    proposal.status = undoing ? 'undone' : 'applied'
    if (!undoing) { proposal.undo_id = undoId; proposal.target.conflicts = conflicts }
    if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
  }
  run.updated_at = sec()
  return { applied: changes, conflicts, undo_id: undoId, step_output: structuredClone(run.step_states[stepId].output),
    run_updated: { run_id: run.id, step_id: stepId, changes }, proposal: proposal && proposalView(proposal) }
}

function recordMockUse(name: string, started: number, code?: AgentErrorCode, proposalId?: string) {
  agentUses.push({ name, code, proposalId, at: sec(), latency: Math.round(performance.now() - started) })
}

function mockTelemetry(): AgentTelemetry {
  const calls = agentUses.filter(call => call.at >= sec() - 30 * 86400).slice(-20000)
  function statsFor(rows: typeof calls) {
    const ordered = rows.map(row => row.latency).sort((a, b) => a - b)
    const percentile = (p: number) => ordered[Math.ceil(ordered.length * p) - 1] ?? 0
    return { total: rows.length, success_rate: rows.length ? rows.filter(row => !row.code).length / rows.length : 0,
      p50_ms: percentile(.5), p95_ms: percentile(.95), retries: 0 }
  }
  const byTool = Object.fromEntries([...new Set(calls.map(call => call.name))].map(name => [name, statsFor(calls.filter(call => call.name === name))]))
  const byError: Record<string, number> = {}, outcomes: Record<string, number> = {}
  for (const call of calls) {
    if (call.code) byError[call.code] = (byError[call.code] ?? 0) + 1
    const proposal = call.proposalId && proposals.get(call.proposalId)
    if (proposal) { const { status } = proposalView(proposal); outcomes[status] = (outcomes[status] ?? 0) + 1 }
  }
  const adopted = (outcomes.applied ?? 0) + (outcomes.undone ?? 0)
  const decided = adopted + (outcomes.rejected ?? 0)
  return { ...statsFor(calls), by_tool: byTool, by_error: byError, cache_hit_tokens: 0, cache_miss_tokens: 0,
    proposal_outcomes: outcomes, proposal_adoption_rate: decided ? adopted / decided : 0 }
}

const mockAgentSettings = { auto_confirm: false, auto_confirm_held_only: true }

async function agentRoute(method: string, route: string[], raw: unknown, q: URLSearchParams) {
  const [section, id, action] = route
  if (section === 'settings') {
    if (method === 'GET') return ok({ ...mockAgentSettings })
    if (method === 'PATCH') {
      const p = body<{ auto_confirm?: boolean; auto_confirm_held_only?: boolean }>(raw)
      if (typeof p.auto_confirm === 'boolean') mockAgentSettings.auto_confirm = p.auto_confirm
      if (typeof p.auto_confirm_held_only === 'boolean') mockAgentSettings.auto_confirm_held_only = p.auto_confirm_held_only
      return ok({ ...mockAgentSettings })
    }
    return fail(404, 'not_found')
  }
  if (section === 'operations') return mockOperationRoute(method, id, action, raw, q)
  if (section === 'masks') {
    if (method === 'GET' && id) {
      const record = masks.get(id)
      return record && record.expires_at > sec() ? ok(record) : fail(404, 'not_found')
    }
    if (method !== 'POST' || id) return fail(404, 'not_found')
    const { source_id, strokes } = body<EditMask>(raw)
    if (!Array.isArray(strokes) || !strokes.length || strokes.length > 256 ||
      strokes.some(s => !(s.size > 0 && s.size <= 1) || !s.points.length ||
        s.points.some(p => p.length !== 2 || p.some(v => typeof v !== 'number' || !(v >= 0 && v <= 1)))) ||
      strokes.reduce((n, s) => n + s.points.length, 0) > 12000) return fail(400, 'invalid_argument')
    if (!S.rounds.some(r => r.id === source_id && r.kind === 'image')) return fail(400, 'media_invalid')
    const record: MaskRecord = { mask_id: mockId('mk_', 24), source_id, strokes, created_at: sec(), expires_at: sec() + 604800 }
    masks.set(record.mask_id, structuredClone(record))
    return ok(record, 201)
  }
  if (section === 'telemetry' && method === 'GET') return ok(mockTelemetry())
  if (section === 'proposals' && method === 'POST') {
    const proposal = proposals.get(id)
    if (!proposal) return fail(404, 'not_found')
    if (action === 'composer-apply') return mockComposerWrite(proposal, raw, false)
    if (action === 'reject' && proposal.status === 'rejected') return ok(proposalView(proposal))
    if (action === 'apply' && proposal.status === 'applied') {
      const run = S.runs.find(item => item.id === proposal.run_id)
      if (!run || !proposal.step_id) return fail(404, 'not_found')
      if (run.status === 'running') return fail(409, 'running_locked')
      return ok({ ...adoptedProposals.get(id), step_output: run.step_states[proposal.step_id]?.output ?? {} })
    }
    const { status } = proposalView(proposal)
    if (status !== 'pending') return fail(409, 'shot_conflict', undefined, { status, conflicts: [] })
    if (action === 'reject') {
      proposal.status = 'rejected'
      if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
      return ok(proposalView(proposal))
    }
    if (action === 'apply') {
      const run = S.runs.find(item => item.id === proposal.run_id)
      if (!run || !proposal.step_id) return fail(404, 'not_found')
      const atomicity = body<ProposalAction>(raw).atomicity ?? 'all'
      if (!['all', 'per_shot'].includes(atomicity)) return fail(400, 'invalid_argument')
      const result = mockWrite(run, proposal.step_id, proposal.writeset, atomicity, proposal)
      if ('status' in result) return result
      adoptedProposals.set(id, result)
      return ok(result)
    }
  }
  if (section === 'undo' && method === 'POST') {
    if (action === 'composer') return mockComposerWrite(proposals.get(composerUndo.get(id)?.proposalId ?? ''), raw, true, id)
    const record = shotUndo.get(id)
    if (!record) return fail(404, 'not_found')
    if (record.consumed || record.expires <= sec()) return fail(409, 'shot_conflict', undefined, { status: 'expired', conflicts: [] })
    const run = S.runs.find(item => item.id === record.runId)
    if (!run) return fail(404, 'not_found')
    const result = mockWrite(run, record.stepId, record.edits, 'all', proposals.get(record.proposalId ?? ''), true)
    if ('status' in result) return result
    record.consumed = true
    return ok(result)
  }
  if (section === 'dsh') {
    if (method === 'GET' && !id) return ok(mockDshStatus)
    if (method === 'POST' && id === 'model') {
      if (!mockDshStatus.connected) return fail(409, 'host_disconnected', undefined, { reason: 'host_disconnected' })
      const b = body<{ provider: string; model: string }>(raw)
      if (!b.provider || !b.model) return fail(400, 'invalid_argument')
      mockDshStatus.default_model = { provider: b.provider, model: b.model }
      return ok(mockDshStatus)
    }
    if (method === 'POST' && id === 'token' && action === 'rotate') {
      mockDshStatus.bridge_token = uid('tok_')
      return ok(mockDshStatus)
    }
  }
  if (section === 'sessions') {
    if (method === 'GET' && !id) {
      const scope = q.get('scope') || ''
      const limit = Number(q.get('limit') || 30)
      const list = [...mockSessions.values()]
        .filter(item => !scope || item.scope === scope)
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
        .slice(0, limit)
      return ok({ sessions: list })
    }
    if (method === 'POST' && !id) {
      const b = body<CreateSessionBody>(raw)
      if (!b.scope) return fail(400, 'invalid_argument')
      const existing = [...mockSessions.values()].filter(s => s.scope === b.scope)
      existing.forEach(s => { s.active = false })
      const key = existing.length === 0 ? b.scope : mockId('as_', 32)
      const created: AgentSession = {
        key,
        scope: b.scope,
        title: b.title || '',
        workspace: b.workspace || 'workflow',
        updated_at: new Date().toISOString(),
        message_count: 0,
        preview: '',
        active: true,
        running: false,
        run_id: b.run_id ?? null,
        active_operations: 0,
      }
      mockSessions.set(key, created)
      await persistChat(b.scope)
      return ok(created)
    }
    if (method === 'POST' && id && action === 'activate') {
      const target = mockSessions.get(id)
      if (!target) return fail(404, 'not_found')
      for (const s of mockSessions.values()) {
        if (s.scope === target.scope) s.active = s.key === id
      }
      target.updated_at = new Date().toISOString()
      await persistChat(target.scope)
      return ok(target)
    }
  }
  if (section === 'conversations') {
    if (method === 'POST' && action === 'composer') return ok({})
    if (!/^(?:wr_[A-Za-z0-9_-]{4,48}|cr_[a-f0-9]{32}|as_[a-f0-9]{32})$/.test(id ?? '')) return fail(400, 'invalid_argument')
    if (method === 'GET' && (!action || action === 'timeline')) {
      await loadChatImages(id)
      const rows = conversations.get(id) ?? []
      const exchanges = (action === 'timeline' ? rows : rows.filter(row => row.state === 'done')).map(row => ({
        id: row.id, user: row.user, answer: row.answer, tools: row.tools, state: row.state, operation_id: row.operation_id,
        operation_ids: row.operation_ids?.length ? row.operation_ids : row.operation_id ? [row.operation_id] : [],
        attachments: row.attachments ?? [],
        created_run_id: row.created_run_id ?? null,
        editor_saved: row.editor_saved ?? null,
        editor_conflict: row.editor_conflict ?? null,
        editor_revision: row.editor_revision ?? null,
        editor_error_code: row.editor_error_code ?? null,
        run_request: row.run_request ?? null,
        ...(row.editor !== undefined ? { editor: row.editor } : {}),
        ...(action === 'timeline' ? { instructions: row.instructions, images: row.images, error_code: row.error_code, step_id: row.step_id ?? null, background: !!row.background } : {}),
        proposals: row.proposals?.flatMap(item => {
          const proposal = proposals.get(item.proposal_id)
          return proposal ? [proposalView(proposal)] : []
        }),
      }))
      const writing = [...activeRewrites.values()].includes(id)
        || [...pendingTurnReservations.values()].some(r => r.key === id)
        || [...activeTurns.values()].some(t => t.key === id && !t.stopped && !t.finished)
        || [...pendingTurnCommits.values()].some(p => p.key === id)
      const revision = `${conversationRevisions.get(id) ?? 'tl_0'}:${writing ? 1 : 0}`
      return ok(action === 'timeline' ? { exchanges, writing, revision } : { exchanges })
    }
    if (method === 'DELETE' && !action) {
      if (hasActiveTurnForKey(id) || hasActiveTurnForScope(id)) {
        return fail(409, 'session_busy')
      }
      const deletedRow = mockSessions.get(id)
      mockSessions.delete(id)
      conversations.delete(id)
      conversationRevisions.delete(id)
      chatImages.delete(id)
      const peers = [...mockSessions.values()].reverse().filter(s => s.scope === deletedRow?.scope)
      const next_active = (deletedRow?.active
        ? peers.sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0]
        : peers.find(s => s.active)) ?? null
      if (next_active) next_active.active = true
      await persistChat(deletedRow?.scope ?? id, undefined, { deleted: id })
      return ok({ deleted: true, next_active })
    }
    if (method === 'POST' && action === 'stop') {
      const turnId = body<{ turn_id: string }>(raw).turn_id ?? ''
      if (!/^[a-f0-9]{32}$/.test(turnId)) return fail(400, 'invalid_argument')
      const leaseKey = `${id}:${turnId}`
      const entry = activeTurns.get(leaseKey)
      if (entry && !entry.finished && !entry.stopped) {
        entry.stopped = true
        if (entry.timer !== null) {
          clearTimeout(entry.timer)
          entry.timer = null
        }
        try {
          await entry.cancel()
        } finally {
          entry.finished = true
          if (activeTurns.get(leaseKey) === entry) activeTurns.delete(leaseKey)
        }
        recordTerminalTurnResult(leaseKey, [
          { type: 'error', code: 'turn_stopped', message: errorCopy('turn_stopped').text },
        ])
        return ok({ stopped: true })
      }
      return ok({ stopped: false })
    }
    if (method === 'POST' && action === 'answer') return fail(409, 'revision_conflict', undefined, { reason: 'question_expired' })
  }
  if (section === 'turn' && method === 'POST') {
    if (q.get('finish') === '1') {
      const { key = '', turn_id = '' } = body<{ key?: string; turn_id?: string }>(raw)
      const leaseKey = `${key}:${turn_id}`
      const lease = activeTurns.get(leaseKey)
      if (!lease) {
        const inFlight = pendingTurnCommits.get(leaseKey)
        if (inFlight) return ok(structuredClone(await inFlight.promise))
        const replayed = getTerminalTurnResult(leaseKey)
        if (replayed) return ok(replayed)
        return fail(404, 'not_found')
      }
      if (lease.timer !== null) {
        clearTimeout(lease.timer)
        lease.timer = null
      }
      activeTurns.delete(leaseKey)
      if (lease.stopped) {
        const stoppedEvents: AgentEvent[] = [
          { type: 'error', code: 'turn_stopped', message: errorCopy('turn_stopped').text },
        ]
        recordTerminalTurnResult(leaseKey, stoppedEvents)
        return ok(stoppedEvents)
      }
      if (lease.finished) {
        const inFlight = pendingTurnCommits.get(leaseKey)
        if (inFlight) return ok(structuredClone(await inFlight.promise))
        return ok(getTerminalTurnResult(leaseKey) ?? ([] satisfies AgentEvent[]))
      }
      lease.finished = true
      const commitPromise = lease.commit().then(events => {
        recordTerminalTurnResult(leaseKey, events)
        return events
      }).finally(() => {
        if (pendingTurnCommits.get(leaseKey)?.promise === commitPromise) {
          pendingTurnCommits.delete(leaseKey)
        }
      })
      pendingTurnCommits.set(leaseKey, { promise: commitPromise, key: lease.key, scopeKey: lease.scopeKey })
      return ok(await commitPromise)
    }

    const start = performance.now()
    const turn = body<AgentTurnBody>(raw)
    const inputs = turn.images ?? []
    if (typeof turn.message !== 'string' || (!turn.message.trim() && !inputs.length) || !Array.isArray(turn.workflow?.steps) ||
        !Array.isArray(inputs) || inputs.length > MAX_CHAT_IMAGES || (inputs.length && turn.command)) return fail(400, 'invalid_argument')
    if (!turn.message.trim()) turn.message = C.agent.composer.imagePrompt
    if (!mockDshStatus.connected) return fail(409, 'host_disconnected', undefined, { reason: 'host_disconnected' })
    if (!mockDshStatus.routable && !S.llm.active) return fail(400, 'model_unconfigured')
    const scopeKey = turn.run_id || turn.composer_scope || (turn.draft_id && 'wr_' + turn.draft_id) || ''
    const key = turn.conversation_key || scopeKey
    const effScope = scopeKey || (key ? mockSessions.get(key)?.scope : undefined) || key
    const run = (turn.run_id || scopeKey) ? S.runs.find(item => item.id === (turn.run_id || scopeKey)) : undefined
    if (run && !turn.run_id) return fail(409, 'draft_already_saved', undefined, { run_id: run.id })
    if (!run && turn.run_id) return fail(404, 'not_found')
    if (run && turn.run_id && canonicalEditorKey(turn.topic ?? '', turn.workflow) !== canonicalEditorKey(run.topic ?? '', run.workflow)) {
      return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision ?? null })
    }

    const exchangeId = turn.turn_id || requestId()
    const activeTurnKey = `${key}:${exchangeId}`
    if (
      (key && hasActiveTurnForKey(key))
      || activeTurns.has(activeTurnKey)
      || pendingTurnReservations.has(activeTurnKey)
    ) {
      return fail(409, 'busy')
    }
    const streamMode = q.get('stream') === '1'
    const reservation = { key, scopeKey: effScope }
    pendingTurnReservations.set(activeTurnKey, reservation)
    try {
      if (key) await loadChatImages(key)
      const attachments: ChatImageRef[] = []
      const files = new Map<string, string>()
      let total = 0
      for (const input of inputs) {
        if (!input?.name?.trim() || input.name.length > 120) return fail(400, 'invalid_argument')
        const imgId = 'id' in input ? input.id : requestId() + requestId()
        const data = 'id' in input ? chatImageUrl(key, imgId) : input.data_url
        if (!data) return fail(400, 'media_invalid')
        try {
          const size = await checkChatImage(data)
          total += size
          if (total > MAX_CHAT_BYTES || ('id' in input && size !== input.size)) return fail(400, 'media_invalid')
          attachments.push({ id: imgId, name: input.name, size })
          files.set(imgId, data)
        } catch { return fail(400, 'media_invalid') }
      }

      const { topic, workflow } = structuredClone(turn)
      const script = workflow.steps.find(item => item.type === 'llm_script' && item.id === turn.selected_step)
        ?? workflow.steps.find(item => item.type === 'llm_script')
      const targetCount = [3, 5].find(count => C.agent.suggestions.sceneCount(count).prompt === turn.message)
      const changed = targetCount !== undefined && script !== undefined && run?.status !== 'running'
      let name = changed ? 'studio_edit_workflow' : 'studio_read_workflow'
      let answer: string = attachments.length ? `收到了 **${attachments.length} 张图片**。` : C.board.hint
      let proposal: Proposal | undefined
      let code: AgentErrorCode | undefined
      let operation: Operation | undefined
      let composerPatch: ComposerPatch | undefined
      let op: string | undefined
      let createdRunId: string | undefined
      let openRunId: string | undefined
      let refreshLibrary = false
      const baseRevision = run ? (run.editor_revision ?? null) : null

      if (changed) {
        answer = C.agent.applied.sceneCount(script.config.scene_count ?? 3, targetCount)
        script.config.scene_count = targetCount
      } else if (!turn.run_id && (!turn.workspace || turn.workspace === 'workflow') && (/studio_create_draft/.test(turn.message) || /创建草稿|保存草稿|新建草稿/.test(turn.message))) {
        name = 'studio_create_draft'
      } else if (/生成|出图/.test(turn.message)) {
        name = 'studio_generation'
        op = (turn.workspace === 'video' || /视频/.test(turn.message)) ? 'submit_video' : 'submit_image'
      } else if (turn.workspace && turn.workspace !== 'workflow' && /改写|润色/.test(turn.message)) {
        name = 'studio_rewrite_prompt'
      } else if (turn.workspace && turn.workspace !== 'workflow' && /方图|方形/.test(turn.message)) {
        name = 'studio_generation'
        op = 'edit_composer'
      } else if (run && /改写|润色|电影感/.test(turn.message)) {
        const node = run.workflow.steps.find(item => item.id === turn.selected_step) ?? script
        if (node && isShotStep(node.type)) name = 'studio_rewrite_prompt'
      }

      const pendingTools = changed ? [
        { name: 'studio_validate_workflow', ok: null, call_id: exchangeId + '-check' },
        { name, ok: null, call_id: exchangeId, op },
        { name: 'studio_request_run', ok: null, call_id: exchangeId + '-run' },
      ] : [{ name, ok: null, call_id: exchangeId, op }]

      const startEvents: AgentEvent[] = [
        { type: 'started', model: mockDshStatus.default_model?.model || 'mock' },
        ...pendingTools.map(row => ({ type: 'tool' as const, ...row })),
      ]

      const upsertConversationRow = (row: SavedAgentExchange) => {
        if (!key) return
        const existing = conversations.get(key) ?? []
        const idx = existing.findIndex(item => item.id === row.id)
        const next = idx >= 0
          ? existing.map((item, i) => (i === idx ? row : item))
          : [...existing.slice(-23), row]
        conversations.set(key, next)
        bumpConversationRev(key)
      }

      const updateSessionState = (runningFlag: boolean, previewText: string, incrementCount: boolean) => {
        if (!key) return
        for (const s of mockSessions.values()) {
          if (s.scope === effScope) s.active = false
        }
        const prevSession = mockSessions.get(key)
        mockSessions.set(key, {
          key,
          scope: effScope,
          title: prevSession?.title || turn.message.trim().slice(0, 48),
          workspace: turn.workspace || 'workflow',
          updated_at: new Date().toISOString(),
          message_count: (prevSession?.message_count ?? 0) + (incrementCount ? 1 : 0),
          preview: previewText.replace(/\s+/g, ' ').slice(0, 80),
          active: true,
          running: runningFlag,
          run_id: turn.run_id ?? null,
          active_operations: 0,
        })
      }

      const commit = async (): Promise<AgentEvent[]> => {
        let editorSaved: boolean | null = null
        let editorConflict: boolean | null = null
        let editorErrorCode: ErrorCode | null = null
        let editorRevision: string | null = run ? (run.editor_revision ?? null) : null

        if (changed) {
          if (run) {
            if (baseRevision && run.editor_revision !== baseRevision) {
              editorSaved = false
              editorConflict = true
              editorErrorCode = 'revision_conflict'
            } else {
              run.topic = topic
              run.workflow = structuredClone(workflow)
              editorRevision = bumpRunRevision(run)
              editorSaved = true
              editorConflict = false
            }
          }
        } else if (name === 'studio_create_draft') {
          const savedRun = makeRun(workflow.steps.length ? workflow : BUILTIN_WF[0], topic || workflow.default_topic || '')
          createdRunId = savedRun.id
          openRunId = savedRun.id
          refreshLibrary = true
          answer = `已为你保存工作流草稿 **${savedRun.workflow.name}**（${savedRun.id}）。`
        } else if (name === 'studio_generation' && op !== 'edit_composer') {
          operation = makeOperation(key || mockId('once-', 24), turn)
          op = operation.kind === 'image' ? 'submit_image' : 'submit_video'
          answer = operation.kind === 'image' ? '画面准备好了，点「开始生成」就进队列。' : '片段准备好了，点「开始生成」就进队列。'
        } else if (turn.workspace && turn.workspace !== 'workflow' && name === 'studio_rewrite_prompt') {
          const current = turn.composer?.prompt ?? ''
          const now = sec()
          proposal = { proposal_id: mockId('pr_', 24), scope_key: key ?? '', kind: 'composer', run_id: null, step_id: null,
            target: { shot_ids: [], field: 'prompt', instruction: turn.message, reference_round_ids: [], workspace: turn.workspace },
            before: [{ shot_id: null, n: 0, text: current }],
            after: [{ shot_id: null, n: 0, text: current + '，斜光落在人行道上，街角的人物渐渐清晰。' }],
            references_used: [], model: 'mock', status: 'pending', readset: [], writeset: [], undo_id: null, created_at: now, expires_at: now + 86400 }
          proposals.set(proposal.proposal_id, proposal)
          answer = '提示词写了一版，看下面的卡片。'
        } else if (turn.workspace && turn.workspace !== 'workflow' && op === 'edit_composer') {
          composerPatch = { workspace: turn.workspace, base_revision: turn.composer?.revision ?? null, changes: { width: 1024, height: 1024 } }
          answer = '画幅改成 1024 × 1024 了。'
        } else if (run && name === 'studio_rewrite_prompt') {
          const node = run.workflow.steps.find(item => item.id === turn.selected_step) ?? script
          if (node && isShotStep(node.type)) {
            const shotNumber = Number(turn.message.match(/第\s*(\d+)\s*镜/)?.[1])
            const target = turn.selected_shot || mockShots(run, node).find(item => item.seq === shotNumber)?.shot_id
            const result = mockRewrite(run, node, { instruction: turn.message, shot_ids: target ? [target] : [],
              reference_round_ids: S.rounds.some(item => item.id === '018') ? ['018'] : [] })
            if (typeof result === 'string') { code = result; answer = errorCopy(code).text }
            else { proposal = result; answer = `${shotList(result.before.map(item => item.n))}写了一版，看下面的卡片。` }
          }
        }

        const tool = { name, ok: !code, code, call_id: exchangeId, op }
        const tools = changed ? [
          { name: 'studio_validate_workflow', ok: false, code: 'invalid_argument' as const, call_id: exchangeId + '-check' },
          tool, { name: 'studio_request_run', ok: true, call_id: exchangeId + '-run' },
        ] : [tool]
        const cards = proposal ? [proposal] : []
        const runRequest = changed && !editorConflict && run && script ? { step_id: script.id, single_step: true } : null
        const savedEditor = changed && (!run || editorConflict) ? { topic, workflow } : null
        recordMockUse(name, start, code, proposal?.proposal_id)

        if (key) {
          const savedFiles = chatImages.get(key) ?? new Map<string, string>()
          for (const [imgId, data] of files) savedFiles.set(imgId, data)
          chatImages.set(key, savedFiles)
          upsertConversationRow({
            id: exchangeId,
            user: turn.message,
            answer,
            attachments,
            tools,
            state: 'done',
            proposals: cards,
            editor_saved: editorSaved,
            editor_conflict: editorConflict,
            editor_revision: editorRevision,
            editor_error_code: editorErrorCode,
            run_request: runRequest,
            ...(savedEditor ? { editor: savedEditor } : {}),
            ...(createdRunId ? { created_run_id: createdRunId } : {}),
            operation_id: operation?.operation_id,
            operation_ids: operation ? [operation.operation_id] : [],
          })
          updateSessionState(false, answer, !streamMode)
          await persistChat(effScope, key, { newImages: inputs.some(input => 'data_url' in input) })
        }

        return [
          ...tools.map(row => ({ type: 'tool' as const, ...row,
            ...(createdRunId ? { created_run_id: createdRunId, open_run_id: openRunId, refresh_library: true } : {}),
            ...(operation ? { operations: [structuredClone(operation)] } : {}), ...(composerPatch ? { composer_patch: composerPatch } : {}) })),
          ...(key ? [{ type: 'session' as const, key, title: mockSessions.get(key)?.title || '' }] : []),
          { type: 'text_delta', text: answer },
          { type: 'done', message: answer, editor: changed && !editorSaved ? { topic, workflow } : null,
            editor_saved: editorSaved,
            editor_conflict: editorConflict,
            editor_revision: editorRevision,
            editor_error_code: editorErrorCode,
            ...(key && attachments.length ? { attachments } : {}),
            ...(createdRunId ? { created_run_id: createdRunId, open_run_id: openRunId } : {}),
            ...(refreshLibrary ? { refresh_library: true } : {}),
            run_request: runRequest,
            base_revision: editorSaved ? editorRevision : baseRevision,
            proposals: cards,
            operations: operation ? [structuredClone(operation)] : [],
            composer_patch: composerPatch },
        ] satisfies AgentEvent[]
      }

      const cancel = async () => {
        if (!key) return
        upsertConversationRow({
          id: exchangeId,
          user: turn.message,
          answer: '',
          attachments,
          tools: pendingTools,
          state: 'stopped',
          proposals: [],
          editor_saved: null,
          editor_conflict: null,
          editor_revision: null,
          editor_error_code: null,
          run_request: null,
          operation_ids: [],
        })
        updateSessionState(false, '', false)
        await persistChat(effScope, key)
      }

      if (streamMode) {
        if (key) {
          const savedFiles = chatImages.get(key) ?? new Map<string, string>()
          for (const [imgId, data] of files) savedFiles.set(imgId, data)
          chatImages.set(key, savedFiles)
          upsertConversationRow({
            id: exchangeId,
            user: turn.message,
            answer: '',
            attachments,
            tools: pendingTools,
            state: 'working',
            proposals: [],
            operation_ids: [],
          })
          updateSessionState(true, '', true)
        }
        const lease: MockTurnLease = {
          key,
          exchangeId,
          scopeKey: effScope,
          stopped: false,
          finished: false,
          timer: null,
          commit,
          cancel,
        }
        // Fallback auto-finalize if client disconnects before calling ?finish=1.
        lease.timer = setTimeout(() => {
          if (activeTurns.get(activeTurnKey) !== lease) return
          activeTurns.delete(activeTurnKey)
          if (!lease.stopped && !lease.finished) {
            lease.finished = true
            const commitPromise = lease.commit().then(events => {
              recordTerminalTurnResult(activeTurnKey, events)
              return events
            }).finally(() => {
              if (pendingTurnCommits.get(activeTurnKey)?.promise === commitPromise) {
                pendingTurnCommits.delete(activeTurnKey)
              }
            })
            pendingTurnCommits.set(activeTurnKey, { promise: commitPromise, key: lease.key, scopeKey: lease.scopeKey })
            void commitPromise
          }
        }, 2000)
        activeTurns.set(activeTurnKey, lease)
        return ok({ phase: 'started', events: startEvents, turn_id: exchangeId, key })
      }

      // Reserve per-key slot for non-stream turns too while awaiting commit.
      const syncLease: MockTurnLease = {
        key,
        exchangeId,
        scopeKey: effScope,
        stopped: false,
        finished: false,
        timer: null,
        commit,
        cancel,
      }
      activeTurns.set(activeTurnKey, syncLease)
      try {
        const finalEvents = await commit()
        syncLease.finished = true
        recordTerminalTurnResult(activeTurnKey, finalEvents)
        return ok([...startEvents, ...finalEvents] satisfies AgentEvent[])
      } finally {
        if (activeTurns.get(activeTurnKey) === syncLease) activeTurns.delete(activeTurnKey)
      }
    } finally {
      if (pendingTurnReservations.get(activeTurnKey) === reservation) {
        pendingTurnReservations.delete(activeTurnKey)
      }
    }
  }
  return fail(404, 'not_found')
}

export async function handle(method: string, path: string, raw: unknown, q: URLSearchParams) {
  const seg = path.replace(/^\/?api\//, '').split('/').filter(Boolean)
  const head = seg[0] || ''
  if (method === 'POST' && (head === 'login' || head === 'logout')) return ok({ ok: true })

  if (head === 'config' && method === 'GET') return ok(config())
  if (head === 'status' && method === 'GET') return ok(status(+(q.get('log_since') || 0)))
  if (head === 'storage' && method === 'GET') return ok({ rounds: stats(), trash: { count: S.trash.length, bytes: S.trash.reduce((a, r) => a + r.bytes, 0), retention_days: 7 }, total_bytes: stats().bytes, disk_free_bytes: 248_000_000_000, disk_total_bytes: 500_000_000_000 })

  if (head === 'generate' && method === 'POST') {
    const payload = body<GeneratePayload>(raw)
    if (payload.edit_mask) return err(400, '局部改图生成需要连接真实生图服务')
    return enqueue(payload)
  }
  if (head === 'prompt' && method === 'POST') {
    const b = body<RewriteBody>(raw)
    if (!b.text?.trim()) return err(400, '先写一句想法')
    const pid = b.provider_id || S.llm.active?.provider_id
    const prov = S.llm.providers.find(p => p.id === pid)
    if (!prov) return fail(400, 'model_unconfigured', '还没有配置改写模型，去设置里添加')
    if (!prov.key_set) return fail(400, 'model_unconfigured', `「${prov.name}」没有填 API Key`)
    log(`改写提示词 · ${prov.name} / ${b.model || S.llm.active?.model}`)
    const wf = b.mode === 'video' ? `（${b.workflow} · ${b.num_frames} 帧）` : ''
    const edit = b.editing ? '保持参考图中的人物身份与构图关系，' : ''
    const prompt = `${edit}${b.text.trim()}，电影感光线，细腻质感，主体清晰，背景层次分明${wf ? '，镜头运动自然，环境音真实' : ''}`
    const scope = b.composer_scope || 'cr_' + '0'.repeat(32)
    const key = writingKey(scope, b.conversation_key)
    if (!key) return fail(400, 'invalid_argument')
    rememberWriting(scope, b.mode || 'image', b.text, prompt, [], key)
    return ok({ prompt, model: b.model || S.llm.active?.model, images_used: b.ref_count || 0, format: b.mode === 'video' ? 'h3-3section' : 'image' })
  }
  if (head === 'stop' && method === 'POST') {
    const b = body<{ clear_queue?: boolean }>(raw)
    stopGrab()
    if (S.running[0]) cancelJob(S.running[0])
    if (b.clear_queue) for (const j of [...S.queue]) cancelJob(j)
    pump()
    return ok({ ok: true })
  }
  if (head === 'release' && method === 'POST') {
    const request = body<{ endpoint?: string }>(raw) || {}
    if (Object.keys(request).length) {
      const { endpoint } = request
      if (typeof endpoint !== 'string' || !endpoint.trim() || Object.keys(request).length !== 1) return err(400, '请指定要释放的算力端点')
      if (!S.colab.authed) return fail(400, 'colab_unauthed', '请先在设置中授权 Google Colab')
      if (S.phase === 'stopping' || (S.phase === 'starting' && !S.running.length)) return err(409, '算力正在申请或释放', 'busy')
      const busy = [...S.running, ...S.queue].find(j => j.runtime_endpoint === endpoint)
      if (busy) return err(409, `任务 ${busy.id} 正在使用此卡，请等任务结束后释放`, 'state_conflict', { job_id: busy.id, endpoint })
      const released = S.colab.sessions.some(s => s.endpoint === endpoint)
      S.colab.sessions = S.colab.sessions.filter(s => s.endpoint !== endpoint)
      syncColabMeta()
      S.activeGpu = S.colab.sessions.map(s => s.gpu).join(', ')
      if (!S.colab.any_running) { S.phase = 'idle'; S.idleDeadline = null; S.colab.rate_per_hour = 0 }
      return ok({ ok: true, endpoint, released })
    }
    if (S.phase === 'stopping') return ok({ ok: true })
    S.grab = null
    grabSequence++
    for (const j of [...S.running, ...S.queue]) cancelJob(j)
    S.phase = 'stopping'; S.colab.sessions = []; syncColabMeta(); S.colab.rate_per_hour = 0; S.activeGpu = ''
    log('正在释放全部 Colab 运行时…')
    setTimeout(() => { S.phase = 'idle'; S.idleDeadline = null; log('已释放，停止计费') }, 1200)
    return ok({ ok: true })
  }
  if (head === 'queue') {
    if (seg[2] === 'cancel' && method === 'POST') {
      const job = [...S.running, ...S.queue].find(j => j.id === seg[1])
      if (!job) return err(404, '没有这个待处理任务')
      cancelJob(job); pump(); return ok({ ok: true })
    }
    if (!seg[1] && method === 'GET') return ok({ current: S.running[0] || null, running: S.running, queue: S.queue, history: S.history.slice(0, 10) })
    if (seg[1] === 'history' && seg[2] && method === 'DELETE') {
      const index = S.history.findIndex(job => job.id === seg[2])
      if (index < 0) return err(404, '找不到这条任务记录')
      const job = S.history[index]
      if (job.status !== 'error' || !job.retryable || job.retried_as) return err(409, '只能删除仍可重试的失败任务')
      S.history.splice(index, 1)
      return ok({ ok: true })
    }
    if (seg[1] === 'clear' && method === 'POST') {
      const queued = [...S.queue]
      for (const job of queued) cancelJob(job)
      return ok({ ok: true, removed: queued.length })
    }
    if (seg[1] && method === 'DELETE') {
      const job = S.queue.find(j => j.id === seg[1])
      if (!job) return err(404, '任务不在队列中')
      cancelJob(job)
      return ok({ ok: true })
    }
  }
  if (head === 'settings' && method === 'POST') {
    const m = +body<{ idle_minutes: number }>(raw).idle_minutes
    if (m !== 0 && !(Number.isInteger(m) && m >= LIMITS.idle_minutes_min && m <= LIMITS.idle_minutes_max)) {
      return err(400, `空闲时间需在 ${LIMITS.idle_minutes_min}–${LIMITS.idle_minutes_max} 分钟，或 0 表示永不超期`)
    }
    S.idleMinutes = m; armIdle(); log(m === 0 ? '已设为永不超期' : `空闲 ${m} 分钟后自动释放`); return ok({ ok: true, idle_minutes: m })
  }

  if (head === 'rounds') {
    if (seg[1] === 'import' && method === 'POST' && raw instanceof Blob) {
      if (q.get('kind') === 'video') return err(400, '视频导入需要连接工作台的 FFmpeg 服务')
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(raw.type)) return err(400, '请选择 PNG、JPEG 或 WebP 图片')
      const maxBytes = LIMITS.upload_max_mb * 1048576
      if (raw.size > maxBytes) return fail(413, 'payload_too_large', `图片不能超过 ${LIMITS.upload_max_mb} MB`, { limit_bytes: maxBytes })
      try {
        const bitmap = await createImageBitmap(raw)
        const id = newId()
        S.urls[id] = blobs.register(raw, `round:${id}`)
        S.rounds.unshift({ id, kind: 'image', prompt: q.get('name') || '导入图片', model: '导入素材', width: bitmap.width, height: bitmap.height,
          bytes: raw.size, media_operation: 'import', starred: false, has_thumb: true, mtime: sec(), created_at: sec() })
        bitmap.close(); bumpRev()
        return ok({ id })
      } catch { return err(400, '图片读取失败', 'media_invalid') }
    }
    if (seg.length === 1 && method === 'GET') return ok({ rounds: S.rounds, total: S.rounds.length, rev: S.rev, stats: stats() })
    if (seg[1] === 'delete' && method === 'POST') {
      const reqBody = body<{ ids?: string[]; permanent?: boolean }>(raw)
      const ids = reqBody.ids || []
      const permanent = !!reqBody.permanent
      const deleted: string[] = []
      const missing: string[] = []
      let bytes = 0
      for (const id of ids) {
        const i = S.rounds.findIndex(r => r.id === id)
        if (i < 0) { missing.push(id); continue }
        const [r] = S.rounds.splice(i, 1)
        deleted.push(id)
        bytes += r.bytes
        if (permanent) {
          blobs.release(`round:${id}`)
          delete S.urls[id]
        } else {
          blobs.transfer(`round:${id}`, `trash:${id}`)
          S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
        }
      }
      bumpRev()
      return ok({ deleted, missing, bytes, permanent })
    }
    if (seg[1] === 'star' && method === 'POST') {
      const b = body<{ ids: string[]; starred: boolean }>(raw)
      const updated = b.ids.filter(id => { const r = S.rounds.find(x => x.id === id); if (r) { r.starred = b.starred; return true } return false })
      bumpRev(); return ok({ ok: true, updated, starred: b.starred })
    }
    if (seg[1] === 'cleanup' && method === 'POST') {
      const b = body<{ older_than_days?: number | null; keep_latest?: number | null; max_mb?: number | null; kind?: string; include_starred?: boolean; dry_run?: boolean; permanent?: boolean; expected_ids?: string[] }>(raw)
      if (b.older_than_days == null && b.keep_latest == null && b.max_mb == null) return err(400, '至少填写一个条件')
      if (b.max_mb != null && (b.older_than_days != null || b.keep_latest != null)) return err(400, '空间上限不能和时间或保留数量条件同时使用')
      const sorted = S.rounds.filter(r => !b.kind || r.kind === b.kind).sort((a, c) => c.created_at - a.created_at)
      const keep = new Set(sorted.slice(0, b.keep_latest ?? 0).map(r => r.id))
      const cap = b.max_mb == null ? null : b.max_mb * 1048576
      let used = b.include_starred ? 0 : sorted.filter(r => r.starred).reduce((n, r) => n + r.bytes, 0)
      const matched = sorted.filter(r => {
        if (!b.include_starred && r.starred) return false
        if (cap != null) {
          if (used + r.bytes > cap) return true
          used += r.bytes
          return false
        }
        return !keep.has(r.id) && (b.older_than_days == null || sec() - r.created_at > b.older_than_days * 86400)
      }).map(r => r.id)
      const dryRun = !!b.dry_run
      const permanent = !!b.permanent
      if (!dryRun) {
        if (!Array.isArray(b.expected_ids)) return err(400, '请先预览，并提交预览返回的 expected_ids')
        if (JSON.stringify([...b.expected_ids].sort()) !== JSON.stringify([...matched].sort())) return err(409, '作品列表已变化，请重新预览后再清理')
      }
      const bytes = matched.reduce((a, id) => a + (S.rounds.find(r => r.id === id)?.bytes || 0), 0)
      if (!dryRun) {
        for (const id of matched) {
          const i = S.rounds.findIndex(r => r.id === id); if (i < 0) continue
          const [r] = S.rounds.splice(i, 1)
          if (permanent) {
            blobs.release(`round:${id}`)
            delete S.urls[id]
          } else {
            blobs.transfer(`round:${id}`, `trash:${id}`)
            S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
          }
        }
        bumpRev()
      }
      return ok({ matched, count: matched.length, bytes, dry_run: dryRun, permanent, ...(dryRun ? {} : { deleted: matched }) })
    }
    const id = seg[1]
    if ((seg.length === 2 && method === 'DELETE') || (seg[2] === 'delete' && method === 'POST')) {
      const permanent = !!body<{ permanent?: boolean }>(raw).permanent
      const i = S.rounds.findIndex(r => r.id === id)
      if (i < 0) return err(404, '作品不存在')
      const [r] = S.rounds.splice(i, 1)
      if (permanent) {
        blobs.release(`round:${id}`)
        delete S.urls[id]
      } else {
        blobs.transfer(`round:${id}`, `trash:${id}`)
        S.trash.unshift({ ...r, deleted_at: sec(), purge_at: sec() + 7 * 86400 })
      }
      bumpRev()
      return ok({ deleted: [id], missing: [], bytes: r.bytes, permanent })
    }
    if (seg[2] === 'crop' && method === 'POST') {
      const source = S.rounds.find(r => r.id === id)
      if (!source || source.kind !== 'image') return err(400, '请选择图片作品')
      const { x, y, width, height } = body<CropBox>(raw)
      const image = new Image()
      image.src = S.urls[id]
      try { await image.decode() } catch { return err(400, '原图读取失败', 'media_invalid') }
      if (![x, y, width, height].every(Number.isInteger) || Math.min(x, y) < 0 || Math.min(width, height) < 1
        || x + width > image.naturalWidth || y + height > image.naturalHeight) return err(400, '裁剪范围超出原图')
      const canvas = document.createElement('canvas')
      canvas.width = width; canvas.height = height
      canvas.getContext('2d')!.drawImage(image, x, y, width, height, 0, 0, width, height)
      const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve))
      if (!blob) return err(400, '保存裁图失败')
      const cropId = newId()
      S.urls[cropId] = blobs.register(blob, `round:${cropId}`)
      S.rounds.unshift({ id: cropId, kind: 'image', prompt: `图片 #${id} · 裁图 ${width}×${height}`, model: '图片裁剪',
        width, height, media_operation: 'crop', source_rounds: [id], bytes: blob.size, created_at: sec(), mtime: sec(), has_thumb: true, starred: false })
      bumpRev()
      return ok({ id: cropId })
    }
    if (seg[2] === 'meta' && method === 'GET') { const r = S.rounds.find(x => x.id === id); return r ? ok({ ...r, meta: r }) : err(404, '作品不存在') }
    if (seg[2] === 'star' && (method === 'POST' || method === 'PATCH')) {
      const r = S.rounds.find(x => x.id === id)
      if (!r) return err(404, '作品不存在')
      r.starred = !!body<{ starred?: boolean }>(raw).starred
      bumpRev()
      return ok({ ok: true, id, starred: r.starred })
    }
    if (seg[2] === 'use' && method === 'POST') {
      const r = S.rounds.find(x => x.id === id)
      const b = body<{ slot?: string; append?: boolean; prepend?: boolean }>(raw)
      if (b.append && b.prepend) return fail(400, 'invalid_argument', '不能同时指定 append 和 prepend')
      if (b.slot === 'video' && r?.kind === 'video') {
        return setMockVideo(S.urls[id], `round:${id}`, r.bytes, r.media_duration_s ?? (r.num_frames || 124) / 24)
      }
      if (b.slot === 'video' || r?.kind !== 'image') return err(400, '请选择对应类型的作品')
      const sourceUrl = S.urls[id]
      if (b.slot === 'last') {
        const rec: RefRec = { id: 'last', bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.last = rec
        S.urls.last = sourceUrl
        blobs.replace('ref:last', sourceUrl)
      } else if (b.prepend) {
        const sourceTag = `round:${id}`
        const existingIdx = S.refs.findIndex(item => item.source === sourceTag)
        if (existingIdx >= 0) {
          const [existing] = S.refs.splice(existingIdx, 1)
          existing.updated_at = sec()
          existing.url = sourceUrl
          S.refs.unshift(existing)
          S.urls[existing.id] = sourceUrl
          blobs.replace(`ref:${existing.id}`, sourceUrl)
        } else {
          if (S.refs.length >= LIMITS.refs_max) return err(400, `最多可添加 ${LIMITS.refs_max} 张参考图，请先移除不需要的图片`)
          const rec: RefRec = { id: 'ref_' + requestId(), bytes: r.bytes, source: sourceTag, updated_at: sec(), url: sourceUrl }
          S.refs.unshift(rec)
          S.urls[rec.id] = sourceUrl
          blobs.replace(`ref:${rec.id}`, sourceUrl)
        }
      } else if (b.append) {
        if (S.refs.length >= LIMITS.refs_max) return err(400, `最多 ${LIMITS.refs_max} 张参考图`)
        const rec: RefRec = { id: 'ref_' + requestId(), bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.refs.push(rec)
        S.urls[rec.id] = sourceUrl
        blobs.replace(`ref:${rec.id}`, sourceUrl)
      } else {
        const targetId = S.refs[0]?.id || ('ref_' + requestId())
        const rec: RefRec = { id: targetId, bytes: r.bytes, source: `round:${id}`, updated_at: sec(), url: sourceUrl }
        S.refs.splice(0, 1, rec)
        S.urls[targetId] = sourceUrl
        blobs.replace(`ref:${targetId}`, sourceUrl)
      }
      return ok({ ok: true, references: refsReport() })
    }
  }

  if (head === 'trash') {
    if (seg.length === 1) return ok({ items: S.trash, count: S.trash.length, bytes: S.trash.reduce((a, r) => a + r.bytes, 0), retention_days: 7, now: sec() })
    if (seg[1] === 'restore' && method === 'POST') {
      const ids = body<{ ids: string[] }>(raw).ids || []
      const restored: string[] = [], missing: string[] = []
      for (const id of ids) {
        const i = S.trash.findIndex(r => r.id === id)
        if (i < 0) { missing.push(id); continue }
        const [r] = S.trash.splice(i, 1)
        delete r.deleted_at; delete r.purge_at
        blobs.transfer(`trash:${id}`, `round:${id}`)
        S.rounds.push(r)
        restored.push(id)
      }
      S.rounds.sort((a, c) => c.created_at - a.created_at); bumpRev(); return ok({ restored, missing })
    }
    if (seg[1] === 'purge' && method === 'POST') {
      const b = body<{ ids?: string[]; all?: boolean }>(raw)
      const ids = b.all ? S.trash.map(r => r.id) : (b.ids || [])
      const idSet = new Set(ids)
      const purged: string[] = []
      let bytes = 0
      S.trash = S.trash.filter(r => {
        if (idSet.has(r.id)) {
          bytes += r.bytes
          purged.push(r.id)
          blobs.release(`trash:${r.id}`)
          delete S.urls[r.id]
          return false
        }
        return true
      })
      return ok({ purged, bytes })
    }
  }

  if (head === 'video-reference') {
    if (method === 'DELETE') {
      if (S.video && S.video.id !== q.get('id')) return err(409, '参考视频已更换')
      clearMockVideo()
      return ok({ references: refsReport() })
    }
    if (method === 'POST' && raw instanceof Blob) {
      const tmpOwner = `video:tmp:${requestId()}`
      const url = blobs.register(raw, tmpOwner)
      const duration = await new Promise<number>(resolve => {
        const el = document.createElement('video')
        el.preload = 'metadata'
        el.onloadedmetadata = () => resolve(el.duration)
        el.onerror = () => resolve(0)
        el.src = url
      })
      return setMockVideo(url, 'upload', raw.size, duration, tmpOwner)
    }
  }
  if (head === 'reference') {
    if (method === 'DELETE') {
      const id = q.get('id')
      if (id && q.get('slot') !== 'last') {
        S.refs = S.refs.filter(r => r.id !== id)
        blobs.release(`ref:${id}`)
        delete S.urls[id]
      } else if (q.get('slot') === 'last') {
        S.last = null
        blobs.release('ref:last')
        delete S.urls.last
      } else {
        for (const ref of S.refs) {
          blobs.release(`ref:${ref.id}`)
          delete S.urls[ref.id]
        }
        S.refs = []
      }
      return ok({ ok: true, references: refsReport() })
    }
    if (method === 'POST') {
      const slot = q.get('slot') === 'last' ? 'last' : 'first'
      const appendFlag = q.get('append') === '1' || q.get('append') === 'true'
      const id = slot === 'last' ? 'last' : ('ref_' + requestId())
      const url = raw instanceof Blob
        ? blobs.register(raw, `ref:${id}`)
        : makeArt({ w: 768, h: 1024, seed: Math.floor(Math.random() * 9999), label: '参考图' })
      const rec: RefRec = { id, bytes: raw instanceof Blob ? raw.size : 240_000, source: 'upload', updated_at: sec(), url }
      if (slot === 'last') {
        S.last = rec
        S.urls.last = url
        blobs.replace('ref:last', url)
      } else if (appendFlag) {
        if (S.refs.length >= LIMITS.refs_max) {
          blobs.release(`ref:${id}`)
          return err(400, `最多 ${LIMITS.refs_max} 张参考图，请先移除不需要的图片`)
        }
        S.refs.push(rec)
        S.urls[rec.id] = url
      } else {
        const prev = S.refs[0]
        if (prev && prev.id !== rec.id) {
          blobs.release(`ref:${prev.id}`)
          delete S.urls[prev.id]
        }
        S.refs.splice(0, 1, rec)
        S.urls[rec.id] = url
      }
      return ok({ ok: true, references: refsReport() })
    }
  }

  if (head === 'models' && seg[1] === 'recent') {
    const model = (body<{ model?: string }>(raw).model || q.get('model') || '').trim()
    if (method === 'POST') {
      const parsed = parseModelRepository(model, 'image', { builtinIds: MODELS.map(m => m.id) })
      if (!parsed.ok) return err(400, parsed.message)
      S.recentModels = [parsed.value, ...S.recentModels.filter(m => m !== parsed.value)].slice(0, 16)
    }
    if (method === 'DELETE') S.recentModels = S.recentModels.filter(m => m !== model)
    return ok({ ok: true, recent_models: S.recentModels })
  }
  if (head === 'comfy' && seg[1] === 'parse-link' && method === 'POST') {
    const b = body<{ url?: string; label?: string }>(raw)
    const parsed = parseModelLink(b.url ?? '', b.label || '模型链接')
    if (!parsed.ok) return err(400, parsed.message)
    return ok({ ok: true, spec: parsed.value })
  }
  if (head === 'comfy' && seg[1] === 'presets') {
    if (method === 'POST') {
      const b = body<Record<string, unknown>>(raw)
      const name = String(b.name ?? '').trim()
      if (!name || name.length > 60) return err(400, '组合名称不能为空且不超过 60 字')
      const rawComfy = (b.comfy && typeof b.comfy === 'object' ? b.comfy : b) as Record<string, unknown>
      const tplId = String(rawComfy.template ?? b.template ?? COMFY_TEMPLATES[0]?.id ?? 'qwen_image_gguf').trim()
      const tpl = COMFY_TEMPLATES.find(item => item.id === tplId) ?? COMFY_TEMPLATES[0]
      const tplDef = tpl.defaults
      const snapSizeEven = (rawVal: unknown, fallback: number) => {
        const n = Number(rawVal)
        const base = Number.isFinite(n) && n > 0 ? Math.round(n) : fallback
        const step = LIMITS.size_step || 64
        const clamped = Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, base))
        const qVal = clamped / step
        const floor = Math.floor(qVal)
        const rounded = (qVal - floor) === 0.5 ? (floor % 2 === 0 ? floor : floor + 1) : Math.round(qVal)
        return Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, rounded * step))
      }
      const clampInt = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        const n = rawVal === undefined || rawVal === null || rawVal === '' ? fallback : Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.max(lo, Math.min(hi, Math.round(n)))
      }
      const clampFloat = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        const n = rawVal === undefined || rawVal === null || rawVal === '' ? fallback : Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.round(Math.max(lo, Math.min(hi, n)) * 100) / 100
      }
      const width = snapSizeEven(b.width, tplDef.width)
      const height = snapSizeEven(b.height, tplDef.height)
      const stepsVal = clampInt(b.steps, tplDef.steps, LIMITS.steps_min, LIMITS.steps_max)
      const cfgVal = clampFloat(b.cfg, tplDef.cfg, LIMITS.cfg_min, LIMITS.cfg_max)
      const denoiseVal = clampFloat(rawComfy.denoise ?? b.denoise, 1, 0, 1)
      if (stepsVal === null || cfgVal === null || denoiseVal === null) return err(400, '组合参数格式不对')
      const reqIdRaw = String(b.id ?? '').trim()
      const reqId = reqIdRaw.startsWith('builtin:') ? '' : reqIdRaw
      if (reqId && !/^cp_[A-Za-z0-9_-]{4,40}$/.test(reqId)) return err(400, '无效的组合 ID')
      const presetId = reqId || `cp_${requestId().slice(0, 12)}`
      const samplerRaw = String(rawComfy.sampler ?? tplDef.sampler ?? '').trim()
      const schedulerRaw = String(rawComfy.scheduler ?? tplDef.scheduler ?? '').trim()
      const clipTypeRaw = String(rawComfy.clip_type ?? tpl.clip_type ?? '').trim()
      const linkStr = (val: unknown, fallback: string) => {
        if (typeof val === 'string') return val.trim()
        if (val && typeof val === 'object' && 'raw' in val && typeof (val as { raw?: unknown }).raw === 'string') {
          return String((val as { raw: string }).raw).trim()
        }
        return fallback
      }
      const loras: Lora[] = Array.isArray(b.loras)
        ? b.loras.filter((item): item is Lora => !!item && typeof item === 'object' && typeof (item as Lora).repo_id === 'string')
        : []
      const p: ComfyPreset = {
        id: presetId,
        builtin: false,
        name,
        template: tpl.id,
        clip_type: CLIP_TYPES.includes(clipTypeRaw) ? clipTypeRaw : tpl.clip_type,
        diffusion: linkStr(rawComfy.diffusion, tplDef.diffusion ?? ''),
        text_encoder: linkStr(rawComfy.text_encoder, tplDef.text_encoder ?? ''),
        vae: linkStr(rawComfy.vae, tplDef.vae ?? ''),
        loras,
        sampler: SAMPLERS.includes(samplerRaw) ? samplerRaw : tplDef.sampler,
        scheduler: SCHEDULERS.includes(schedulerRaw) ? schedulerRaw : tplDef.scheduler,
        denoise: denoiseVal,
        steps: stepsVal,
        cfg: cfgVal,
        width,
        height,
        updated_at: sec(),
      }
      S.comfyPresets = S.comfyPresets.filter(item => item.id !== presetId && item.name !== name)
      S.comfyPresets.unshift(p)
      S.comfyPresets = S.comfyPresets.slice(0, 32)
      return ok({ ok: true, preset: p, presets: S.comfyPresets })
    }
    if (method === 'DELETE' && seg[2]) { S.comfyPresets = S.comfyPresets.filter(p => p.id !== seg[2]); return ok({ ok: true, presets: S.comfyPresets }) }
    return ok({ presets: S.comfyPresets, builtin_presets: COMFY_BUILTIN })
  }
  if (head === 'presets') {
    if (method === 'GET') return ok({ builtin: STUDIO_BUILTIN, custom: S.studioPresets })
    if (method === 'POST') {
      const b = body<Record<string, unknown>>(raw)
      const name = String(b.name ?? '').trim()
      if (!name || name.length > 60) return err(400, '预设名称不能为空且不超过 60 字')
      const mode: 'image' | 'video' = b.mode === 'video' ? 'video' : 'image'
      const d = DEFAULTS[mode]
      const validGpus = new Set(GPUS.map(g => g.id))
      const rawGpu = String(b.gpu ?? DEFAULTS.gpu).toUpperCase().trim()
      const gpu = validGpus.has(rawGpu) ? rawGpu : DEFAULTS.gpu
      const snapSizeEven = (rawVal: unknown, fallback: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        const base = Math.round(n) || fallback
        const step = LIMITS.size_step || 64
        const clamped = Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, base))
        const qVal = clamped / step
        const floor = Math.floor(qVal)
        const rounded = (qVal - floor) === 0.5 ? (floor % 2 === 0 ? floor : floor + 1) : Math.round(qVal)
        return Math.max(LIMITS.size_min, Math.min(LIMITS.size_max, rounded * step))
      }
      const clampInt = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.max(lo, Math.min(hi, Math.round(n)))
      }
      const clampFloat = (rawVal: unknown, fallback: number, lo: number, hi: number) => {
        if (rawVal === undefined || rawVal === null || rawVal === '') return fallback
        const n = Number(rawVal)
        if (!Number.isFinite(n)) return null
        return Math.round(Math.max(lo, Math.min(hi, n)) * 100) / 100
      }
      const width = snapSizeEven(b.width, d.width)
      const height = snapSizeEven(b.height, d.height)
      const stepsVal = clampInt(b.steps, d.steps, LIMITS.steps_min, LIMITS.steps_max)
      const cfgVal = clampFloat(b.cfg, d.cfg, LIMITS.cfg_min, LIMITS.cfg_max)
      if (width === null || height === null || stepsVal === null || cfgVal === null) {
        return err(400, '预设参数格式不对')
      }
      const reqIdRaw = String(b.id ?? '').trim()
      const reqId = reqIdRaw.startsWith('builtin:') ? '' : reqIdRaw
      if (reqId && !/^sp_[A-Za-z0-9_-]{4,40}$/.test(reqId)) return err(400, '无效的预设 ID')
      const presetId = reqId || `sp_${requestId().slice(0, 12)}`
      const loras: Lora[] = Array.isArray(b.loras)
        ? b.loras.filter((item): item is Lora => !!item && typeof item === 'object' && typeof (item as Lora).repo_id === 'string')
        : []
      const entry: StudioPreset = {
        id: presetId,
        builtin: false,
        name,
        mode,
        gpu,
        width,
        height,
        steps: stepsVal,
        cfg: cfgVal,
        negative: String(b.negative ?? '').slice(0, LIMITS.negative_max),
        loras,
        hint: String(b.hint ?? '').trim().slice(0, 120),
        updated_at: sec(),
      }
      if (mode === 'video') {
        const modelRes = normalizeVideoModel(typeof b.model === 'string' && b.model.trim() ? b.model : DEFAULTS.video.model)
        if (!modelRes.ok) return err(400, modelRes.message)
        entry.model = modelRes.value
        const wfRaw = String(b.workflow ?? 't2va')
        const validWf = VIDEO_WF.some(w => w.id === wfRaw)
        entry.workflow = (validWf ? wfRaw : 't2va') as StudioPreset['workflow']
        if (entry.workflow === 'ref2va' && b.video_task) {
          const task = String(b.video_task)
          if (!['edit', 'continue', 'motion'].includes(task)) return err(400, '不支持的视频参考用途')
          entry.video_task = task as StudioPreset['video_task']
        }
        const framesVal = clampInt(b.num_frames, DEFAULTS.video.num_frames, LIMITS.frames_min, LIMITS.frames_max)
        if (framesVal === null) return err(400, '帧数格式不对')
        entry.num_frames = framesVal
        const rawOffload = String(b.offload_mode ?? '').trim()
        const validOffload = VIDEO_OFFLOAD_MODES.some(item => item.id === rawOffload)
        const offloadMode = (validOffload
          ? rawOffload
          : (b.auto_offload === false ? 'none' : 'auto')) as NonNullable<StudioPreset['offload_mode']>
        entry.offload_mode = offloadMode
        const rawPrecision = String(b.h3_precision ?? 'bf16').trim()
        const validPrecisions = ['bf16', 'int8_encoder', 'int8_denoiser', 'int8_both', 'auto_int8'] as const
        entry.h3_precision = (validPrecisions.includes(rawPrecision as (typeof validPrecisions)[number])
          ? rawPrecision
          : 'bf16') as StudioPreset['h3_precision']
        entry.auto_offload = offloadMode !== 'none'
      } else {
        const hasComfyFields = Boolean(b.comfy || b.template || b.diffusion)
        const engine: 'diffusers' | 'comfyui' = b.engine === 'comfyui' || (b.engine !== 'diffusers' && hasComfyFields)
          ? 'comfyui'
          : 'diffusers'
        entry.engine = engine
        if (engine === 'comfyui') {
          const rawComfy = (b.comfy && typeof b.comfy === 'object' ? b.comfy : b) as Record<string, unknown>
          const tplId = String(rawComfy.template ?? COMFY_TEMPLATES[0]?.id ?? 'qwen_image_gguf').trim()
          const tpl = COMFY_TEMPLATES.find(item => item.id === tplId) ?? COMFY_TEMPLATES[0]
          const tplDef = tpl.defaults
          const samplerRaw = String(rawComfy.sampler ?? tplDef.sampler ?? '').trim()
          const schedulerRaw = String(rawComfy.scheduler ?? tplDef.scheduler ?? '').trim()
          const clipTypeRaw = String(rawComfy.clip_type ?? tpl.clip_type ?? '').trim()
          const denoiseVal = clampFloat(rawComfy.denoise, 1, 0, 1) ?? 1
          const linkStr = (val: unknown, fallback: string) => {
            if (typeof val === 'string') return val.trim()
            if (val && typeof val === 'object' && 'raw' in val && typeof (val as { raw?: unknown }).raw === 'string') {
              return String((val as { raw: string }).raw).trim()
            }
            return fallback
          }
          entry.comfy = {
            template: tpl.id,
            clip_type: CLIP_TYPES.includes(clipTypeRaw) ? clipTypeRaw : tpl.clip_type,
            diffusion: linkStr(rawComfy.diffusion, tplDef.diffusion ?? ''),
            text_encoder: linkStr(rawComfy.text_encoder, tplDef.text_encoder ?? ''),
            vae: linkStr(rawComfy.vae, tplDef.vae ?? ''),
            sampler: SAMPLERS.includes(samplerRaw) ? samplerRaw : tplDef.sampler,
            scheduler: SCHEDULERS.includes(schedulerRaw) ? schedulerRaw : tplDef.scheduler,
            denoise: denoiseVal,
          }
        } else {
          const rawModel = typeof b.model === 'string' && b.model.trim() ? b.model.trim() : DEFAULTS.image.model
          const parsedModel = parseModelRepository(rawModel, 'image', { builtinIds: MODELS.map(m => m.id) })
          if (!parsedModel.ok) return err(400, parsedModel.message)
          entry.model = parsedModel.value
        }
      }
      S.studioPresets = S.studioPresets.filter(
        item => item.id !== presetId && !(item.name === name && item.mode === mode),
      )
      S.studioPresets.unshift(entry)
      S.studioPresets = S.studioPresets.slice(0, 32)
      return ok({ ok: true, preset: entry, custom: S.studioPresets })
    }
    if (method === 'DELETE' && seg[1]) { S.studioPresets = S.studioPresets.filter(p => p.id !== seg[1]); return ok({ ok: true, custom: S.studioPresets }) }
  }
  if (head === 'llm') {
    const st = S.llm
    if (seg.length === 1 && method === 'GET') return ok(st)
    if (seg[1] === 'active' && method === 'POST') {
      const b = body<{ provider_id: string; model: string }>(raw)
      const p = st.providers.find(x => x.id === b.provider_id)
      if (!p) return err(404, '服务商不存在')
      if (!p.key_set || !p.models.includes(b.model)) return err(400, '请选择该服务商已保存的模型')
      st.active = { provider_id: p.id, model: b.model.trim() }
      return ok(st)
    }
    if (seg[1] === 'providers') {
      if (seg.length === 2 && method === 'POST') {
        const b = body<LlmProviderBody>(raw)
        if (!['openai', 'anthropic', 'gemini'].includes(b.kind)) return err(400, '类型只能是 OpenAI、Anthropic 或 Gemini')
        if (!b.name?.trim()) return err(400, '请填写名称')
        if (!/^https?:\/\/[^\s]+$/.test(b.base_url?.trim() || '')) return err(400, 'BASE_URL 需要以 http:// 或 https:// 开头')
        const old = b.id ? st.providers.find(x => x.id === b.id) : undefined
        if (b.id && !old) return err(404, '服务商不存在')
        if (!old && !b.api_key?.trim()) return err(400, '新服务商需要填写 API Key')
        const p: LlmProvider = {
          id: old?.id || uid('llm_'), kind: b.kind, name: b.name.trim(), base_url: b.base_url.trim().replace(/\/+$/, ''),
          key_set: !!(b.api_key?.trim() || old?.key_set), key_masked: b.api_key?.trim() ? maskKey(b.api_key.trim()) : old?.key_masked || '',
          enhanced_rewrite: b.enhanced_rewrite ?? old?.enhanced_rewrite ?? false, legacy_template: false,
          models: [...new Set(b.models ?? old?.models ?? [])], models_fetched_at: old?.models_fetched_at ?? null,
        }
        st.providers = old ? st.providers.map(x => x.id === p.id ? p : x) : [...st.providers, p]
        repairSelection(st)
        return ok(st)
      }
      const p = st.providers.find(x => x.id === seg[2])
      if (!p) return err(404, '服务商不存在')
      if (seg.length === 3 && method === 'DELETE') {
        st.providers = st.providers.filter(x => x.id !== p.id)
        repairSelection(st)
        return ok(st)
      }
      if (seg[3] === 'models' && method === 'POST') {
        if (!p.key_set) return err(400, '先填写 API Key')
        p.models = LLM_MODELS[p.kind]; p.models_fetched_at = sec()
        repairSelection(st)
        return ok(st)
      }
      if (seg[3] === 'test' && method === 'POST') {
        const m = body<{ model?: string }>(raw).model || p.models[0] || ''
        return ok({ ok: p.key_set, ms: 300 + Math.floor(Math.random() * 500), model: m, error: p.key_set ? '' : '没有 API Key' })
      }
    }
  }
  if (head === 'loras' && seg[1] === 'recent') {
    if (method === 'POST') rememberMockLora(body<Lora>(raw))
    return ok({ recent_loras: S.recentLoras })
  }
  if (head === 'loras' && seg[1] === 'check') {
    return ok({ checks: (body<{ loras: Lora[] }>(raw).loras || []).map(row => ({
      repo_id: row.repo_id, weight_name: row.weight_name, revision: row.revision || 'main',
      status: 'unknown', reason: '演示模式无法读取远端权重头',
    })) })
  }
  if (head === 'hf' && seg[1] === 'list-loras') {
    const repo = (body<{ repo_id: string }>(raw).repo_id || '').trim()
    if (!isRepositoryId(repo)) return err(400, '仓库 ID 应为 owner/repo')
    return ok({ files: [`${repo.split('/')[1]}.safetensors`, `${repo.split('/')[1]}_v2.safetensors`] })
  }

  if (head === 'colab') {
    if (seg[1] === 'status') return ok(S.colab)
    if (seg[1] === 'resources' && method === 'GET') {
      const instances = S.colab.authed ? S.colab.sessions : []
      const endpoint = q.get('endpoint') || instances[0]?.endpoint || null
      const card = instances.find(i => i.endpoint === endpoint)
      const report: ResourceReport = {
        state: !S.colab.authed ? 'not_connected' : card ? 'held' : endpoint ? 'released' : 'empty',
        instances, endpoint,
      }
      if (card) {
        const stage = S.running.find(j => j.runtime_endpoint === endpoint)?.stage ?? null
        const busy = stage === 'generating'
        const used = stage === 'downloading' || S.history.some(j => j.runtime_endpoint === endpoint)
        report.job_stage = stage
        report.reading = {
          status: 'online', kernel: busy ? 'busy' : used ? 'idle' : 'not_started', sampled_at: sec(),
          gpus: [{ name: card.gpu, utilization_percent: busy ? 82 : 0, used_bytes: (busy ? 28 : 0) * 2 ** 30, total_bytes: 40 * 2 ** 30 }],
          ram_used_bytes: (busy ? 12 : 2) * 2 ** 30, ram_total_bytes: 80 * 2 ** 30,
        }
      }
      return ok(report)
    }
    if (seg[1] === 'auth' && seg[2] === 'start') return ok({ auth_url: 'https://accounts.google.com/o/oauth2/v2/auth?mock=1' })
    if (seg[1] === 'auth' && seg[2] === 'complete') {
      const code = body<{ code: string }>(raw).code || ''
      if (code.length < 4) return err(400, '授权码不正确')
      S.colab = { ...S.colab, authed: true, ok: true, email: 'studio@example.com', balance: 128.4, checked_at: sec(), error: '' }
      log('Google Colab 授权完成'); return ok(S.colab)
    }
    if (seg[1] === 'auth' && seg[2] === 'logout') {
      S.colab = { ...S.colab, authed: false, email: '', balance: null, sessions: [], any_running: false, assignments_count: 0, checked_at: sec() }
      return ok({ ok: true })
    }
    if (seg[1] === 'hf-token') { const t = body<{ token: string }>(raw).token; if (t && !/^hf_/.test(t)) return err(400, 'HF Token 应以 hf_ 开头'); S.colab.hf_token_set = !!t; return ok({ ok: true }) }
    if (seg[1] === 'grab' && method === 'POST') {
      if (seg[2] === 'cancel') { stopGrab(); return ok({ ok: true }) }
      if (S.grab || S.phase === 'stopping' || S.running.length) return err(409, '算力或任务正在处理中', 'busy')
      const b = body<GrabOptions>(raw)
      if (!b.gpu_pool?.length) return err(400, '请先勾选要抢的卡')
      startGrab(b)
      return ok({ ok: true, ...b }, 202)
    }
  }
  if (head === 'proxy') {
    const px = S.proxy
    if (seg[1] === 'profiles' && method === 'POST') {
      const b = body<{ id?: string; label: string; url?: string }>(raw)
      const old = px.profiles.find(p => p.id === b.id)
      if (b.id && !old) return err(404, '代理线路不存在')
      if (!b.label?.trim() || (!old && !b.url)) return err(400, '请填写名称和地址')
      let masked = old?.masked || ''
      if (b.url) {
        try {
          const u = new URL(b.url)
          if (!['http:', 'https:', 'socks5:', 'socks5h:'].includes(u.protocol)) return err(400, '代理协议无效')
          masked = `${u.protocol}//${u.username || u.password ? '***@' : ''}${u.host}`
        } catch { return err(400, '代理地址无效') }
      }
      const p = { id: old?.id || uid('px_'), label: b.label.trim(), masked, hint: '', configured: true }
      if (!px.profiles.length) px.active = p.id
      px.profiles = old ? px.profiles.map(row => row.id === p.id ? p : row) : [...px.profiles, p]
      if (px.last_test?.profile === p.id) px.last_test = null
    } else if (seg[1] === 'profiles' && method === 'DELETE') {
      if (!px.profiles.some(p => p.id === seg[2])) return err(404, '代理线路不存在')
      px.profiles = px.profiles.filter(p => p.id !== seg[2])
      if (px.active === seg[2]) px.active = px.profiles[0]?.id || ''
      if (px.last_test?.profile === seg[2]) px.last_test = null
    } else if (seg[1] === 'test' && method === 'POST') {
      const id = body<{ profile?: string }>(raw).profile || px.active
      if (!px.profiles.some(p => p.id === id)) return err(404, '代理线路不存在')
      const t: ProxyTest = { profile: id, ok: true, loc: 'US', colo: 'EWR', ms: 260, at: sec(), error: '' }
      px.last_test = t
      return ok(t)
    } else if (seg.length === 1 && method === 'POST') {
      const id = body<{ active: string }>(raw).active
      if (id && !px.profiles.some(p => p.id === id)) return err(404, '代理线路不存在')
      px.active = id
    }
    return ok(px)
  }

  if (head === 'workflows') {
    if (seg[1] === 'agent') return agentRoute(method, seg.slice(2), raw, q)
    if (seg.length === 1 && method === 'GET') return ok({ builtin: BUILTIN_WF, custom: S.wfCustom, runs: S.runs.map(runSummary), step_catalog: STEP_CATALOG, ffmpeg_available: true })
    if (seg.length === 1 && method === 'POST') {
      const b = body<Partial<WfDef>>(raw)
      if (!b.name?.trim() || !b.steps?.length) return err(400, '模板需要名称和至少一个步骤')
      const steps = b.steps.map(step => step.config && typeof step.config === 'object' && 'asset_files' in step.config
        ? { ...step, config: { ...step.config, asset_files: [] } } : step)
      const check = validateWorkflowGraph(steps, STEP_CATALOG)
      if (!check.ok) return err(400, check.message)
      const wf: WfDef = { ...b, id: 'wf_' + uid(''), builtin: false, name: b.name, description: b.description || '', steps }
      S.wfCustom.unshift(wf); return ok({ ok: true, workflow: wf, custom: S.wfCustom })
    }
    if (seg[1] === 'runs') {
      if (seg.length === 2 && method === 'GET') return ok({ runs: S.runs.map(runSummary) })
      if (seg.length === 2 && method === 'POST') {
        const b = body<{ request_id?: string; workflow_id?: string; workflow?: Partial<WfDef>; topic?: string }>(raw)
        const existing = b.request_id && S.runs.find(r => r.id === `wr_${b.request_id}`)
        if (existing) return ok({ ok: true, run: existing }, 201)
        let wf: WfDef | undefined
        if (b.workflow?.steps) {
          if (!b.workflow.steps.length) return err(400, '工作流至少需要 1 个步骤')
          const check = validateWorkflowGraph(b.workflow.steps, STEP_CATALOG)
          if (!check.ok) return err(400, check.message)
          wf = { ...b.workflow, id: b.workflow.id || 'wf_' + uid(''), name: b.workflow.name || '自定义工作流', description: b.workflow.description || '', steps: b.workflow.steps }
        } else {
          wf = [...BUILTIN_WF, ...S.wfCustom].find(w => w.id === (b.workflow_id || 'builtin:agent-long-video'))
        }
        if (!wf) return err(400, `未找到工作流：${b.workflow_id}`)
        return ok({ ok: true, run: makeRun(wf, (b.topic ?? wf.default_topic ?? '').slice(0, 2000), b.request_id) }, 201)
      }
      const run = S.runs.find(r => r.id === seg[2])
      if (!run) return fail(404, 'not_found')
      if (seg.length === 3 && method === 'GET') return ok({ run })
      if (seg.length === 3 && method === 'PATCH') {
        const b = body<{ topic?: string; workflow?: WfDef; if_revision?: string }>(raw)
        if (run.status === 'running') return fail(409, 'running_locked')
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        if (b.workflow) {
          if (!Array.isArray(b.workflow.steps) || !b.workflow.steps.length) {
            return err(400, '工作流至少需要 1 个步骤')
          }
          const check = validateWorkflowGraph(b.workflow.steps, STEP_CATALOG)
          if (!check.ok) return err(400, check.message)
        }
        if (b.topic != null) run.topic = b.topic
        if (b.workflow) {
          const old = run.step_states
          const prevVars = run.workflow.variables
          const nextWf: WfDef = {
            ...b.workflow,
            ...(b.workflow.variables === undefined && prevVars ? { variables: prevVars } : {}),
          }
          if (nextWf.variables && Object.keys(nextWf.variables).length === 0) {
            delete nextWf.variables
          }
          run.workflow = nextWf
          run.step_states = Object.fromEntries(b.workflow.steps.map(s => [s.id, old[s.id] || freshStates([s])[s.id]]))
        }
        bumpRunRevision(run)
        return ok({ ok: true, run })
      }
      if (seg.length === 3 && method === 'DELETE') {
        if (run.status === 'running') return fail(409, 'running_locked', '运行中不能删除')
        if (hasActiveTurnForScope(run.id)) return fail(409, 'session_busy')
        S.runs = S.runs.filter(item => item.id !== run.id)
        for (const asset of run.assets) {
          delete S.urls[asset.filename]
        }
        blobs.releasePrefix(`asset:${run.id}:`)
        for (const session of [...mockSessions.values()].filter(row => row.scope === run.id)) {
          conversations.delete(session.key)
          conversationRevisions.delete(session.key)
          chatImages.delete(session.key)
          mockSessions.delete(session.key)
          await persistChat(run.id, undefined, { deleted: session.key })
        }
        return ok({ ok: true })
      }
      const action = seg[3]
      if (action === 'shots' && method === 'GET') {
        const stepId = q.get('step_id')
        const steps = run.workflow.steps.filter(step => !stepId || step.id === stepId)
        if (stepId && !steps.length) return fail(404, 'not_found')
        return ok({ shots: steps.flatMap(step => mockShots(run, step)) })
      }
      if ((action === 'start' || action === 'resume') && method === 'POST') {
        const b = body<{ from_step_id?: string; single_step?: boolean; draft_only?: boolean; if_revision?: string }>(raw)
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        if (b.draft_only && run.status !== 'draft') return err(409, '草稿已启动', 'state_conflict')
        if (S.runs.some(r => r.status === 'running')) return err(409, '已有工作流在运行', 'busy')
        const check = validateWorkflowGraph(run.workflow.steps, STEP_CATALOG)
        if (!check.ok) return err(400, check.message)
        driveRun(run, b.from_step_id, !!b.single_step); return ok({ ok: true, run }, 202)
      }
      if (action === 'cancel' && method === 'POST') {
        if (run.status === 'running' || run.status === 'paused') {
          run.status = 'canceled'; run.current_step_id = null; run.paused_step_id = ''; bumpRunRevision(run); wfLog(run, '已终止')
        }
        return ok({ ok: true, run })
      }
      if (action === 'steps' && seg[5] === 'retry' && method === 'POST') {
        const b = body<{ single_step?: boolean; if_revision?: string }>(raw)
        if (b.if_revision && b.if_revision !== run.editor_revision) {
          return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision })
        }
        const check = validateWorkflowGraph(run.workflow.steps, STEP_CATALOG)
        if (!check.ok) return err(400, check.message)
        driveRun(run, seg[4], !!b.single_step); return ok({ ok: true, run }, 202)
      }
      if (action === 'steps' && seg[5] === 'shots' && seg[6] === 'rewrite' && method === 'POST') {
        const step = run.workflow.steps.find(item => item.id === seg[4])
        if (!step) return fail(404, 'not_found')
        const started = performance.now()
        const input = body<RewriteInput>(raw)
        const key = writingKey(run.id, input.conversation_key)
        if (!key) return fail(400, 'invalid_argument')
        const result = mockRewrite(run, step, input)
        if (typeof result === 'string') {
          recordMockUse('studio_rewrite_prompt', started, result)
          return fail(result === 'not_found' ? 404 : result === 'running_locked' ? 409 : 400, result)
        }
        activeRewrites.set(result.proposal_id, key)
        try {
          await new Promise(resolve => setTimeout(resolve, 450))
          recordMockUse('studio_rewrite_prompt', started, undefined, result.proposal_id)
          result.scope_key = key
          proposals.set(result.proposal_id, result)
          rememberWriting(run.id, 'workflow', result.target.instruction, result.after.map(row => row.text).join('\n'), [result], key)
          return ok(result)
        } finally { activeRewrites.delete(result.proposal_id) }
      }
      if (action === 'steps' && seg[5] === 'output' && (method === 'POST' || method === 'PATCH')) {
        const { shot_edits: edits } = body<{ shot_edits?: ShotEdit[] }>(raw)
        if (edits) {
          if (!Array.isArray(edits) || !edits.length) return fail(400, 'invalid_argument')
          const result = mockWrite(run, seg[4], edits, 'all')
          return 'status' in result ? result : ok(result)
        }
        const patch = body<{ output?: Record<string, unknown> }>(raw).output || body<Record<string, unknown>>(raw)
        const step = run.workflow.steps.find(item => item.id === seg[4])
        if (!step) return fail(404, 'not_found')
        if (run.status === 'running') return fail(409, 'running_locked')
        const state = run.step_states[step.id]
        state.output = { ...state.output, ...stampOutput(run, step, patch, false) }
        if (state.status === 'pending' || state.status === 'error') { state.status = 'done'; state.error = '' }
        bumpRunRevision(run)
        return ok({ ok: true, run })
      }
      if (action === 'assets' && method === 'POST') {
        if (!(raw instanceof Blob)) return err(400, '需要上传图片')
        const sid = q.get('step_id') || ''
        const hash = await crypto.subtle.digest('SHA-256', await raw.arrayBuffer())
        const fn = `upload_${run.id}_${sid}_${Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, '0')).join('')}.jpg`
        if (!S.urls[fn]) S.urls[fn] = blobs.register(raw, `asset:${run.id}:${fn}`)
        const asset = { filename: fn, bytes: raw.size }
        if (!run.assets.some(a => a.filename === fn)) run.assets.push(asset)
        const st = run.workflow.steps.find(s => s.id === sid)
        if (st?.type === 'asset_input') st.config.asset_files = [...new Set([...(st.config.asset_files || []), fn])]
        bumpRunRevision(run)
        return ok({ ok: true, filename: fn, asset, assets: run.assets })
      }
      if (action === 'assets' && seg[4] && method === 'DELETE') {
        const fn = seg[4]
        run.assets = run.assets.filter(a => a.filename !== fn)
        for (const st of run.workflow.steps) {
          if (st.type === 'asset_input') st.config.asset_files = (st.config.asset_files || []).filter((f: string) => f !== fn)
        }
        blobs.release(`asset:${run.id}:${fn}`)
        delete S.urls[fn]
        bumpRunRevision(run)
        return ok({ ok: true, assets: run.assets })
      }
    }
    if (seg.length === 2 && method === 'DELETE') { S.wfCustom = S.wfCustom.filter(w => w.id !== seg[1]); return ok({ ok: true, custom: S.wfCustom }) }
  }
  return err(404, `mock 未实现：${method} ${path}`)
}

export function mediaOf(key: string): string { return key === 'first' ? S.refs[0]?.url || '' : S.urls[key] || '' }

function clearMockVideo() {
  if (!S.video) return
  blobs.release(`video:${S.video.id}`)
  delete S.urls[S.video.id]
  S.video = null
}

function setMockVideo(url: string, source: string, bytes: number, duration: number, tmpOwner?: string) {
  if (!(duration >= 2 && duration <= 15)) {
    if (tmpOwner) blobs.release(tmpOwner)
    return err(400, '请选择 2–15 秒的 MP4 视频')
  }
  clearMockVideo()
  const id = 'v' + crypto.randomUUID().replaceAll('-', '')
  if (tmpOwner) blobs.transfer(tmpOwner, `video:${id}`)
  else blobs.replace(`video:${id}`, url)
  S.urls[id] = url
  S.video = { id, bytes, source, duration_s: duration }
  return ok({ references: refsReport() })
}

export async function boot() {
  const saved = await openChatHistory()
  for (const session of saved.sessions) mockSessions.set(session.key, session)
  for (const chat of saved.history) {
    conversations.set(chat.key, chat.rows)
    bumpConversationRev(chat.key)
    for (const op of chat.operations) mockOperations.set(op.operation_id, op)
    for (const row of chat.rows) for (const p of row.proposals ?? []) proposals.set(p.proposal_id, p)
  }
  for (const s of SEED_ROUNDS) {
    const url = makeArt({ w: s.w, h: s.h, seed: s.seed, label: s.kind === 'video' ? `${s.dur}s` : '', video: s.kind === 'video' })
    S.urls[s.id] = url
    S.rounds.push({
      id: s.id, kind: s.kind, prompt: s.prompt, model: s.model, created_at: sec() - Math.round(s.daysAgo * 86400),
      bytes: 1_100_000 + s.seed % 3_000_000, starred: s.starred, has_thumb: true, mtime: sec(),
      width: s.w, height: s.h, steps: s.kind === 'video' ? 30 : 35, cfg: 5, seed: s.seed, gpu: s.kind === 'video' ? 'H100' : 'A100',
      workflow: s.wf || null, num_frames: s.frames || null, media_duration_s: s.dur, negative: 'blurry, lowres, watermark, text',
    })
  }
  S.urls['seed-ref'] = makeArt({ w: 768, h: 1024, seed: 42, label: '' })
  S.refs = [{ id: 'refseed1', bytes: 310_000, source: 'upload', updated_at: sec() - 3600, url: S.urls['seed-ref'] }]
  S.urls['refseed1'] = S.urls['seed-ref']
  armIdle()
  log('ColabReel mock 后端已就绪（示例数据，不会产生真实费用）')
  log('Colab 已授权（studio@example.com），余额 128.4 CU，当前运行实例 1 台')
  setInterval(() => {
    if (S.idleDeadline && sec() > S.idleDeadline && !S.running.length && !S.queue.length && S.colab.any_running) {
      S.colab.sessions = []; syncColabMeta(); S.colab.rate_per_hour = 0; S.activeGpu = ''; S.phase = 'idle'; S.idleDeadline = null
      log('空闲到期，已自动释放 Colab 运行时')
    }
  }, 2000)
}

export const MOCK_CONFIG_GPUS = GPUS
export type { Lora }
