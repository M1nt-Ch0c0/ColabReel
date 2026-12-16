// 假后端核心状态、生成队列与工作流执行引擎。
import { normalizeVideoModel } from '../lib/hfLinks'
import { lsGet, lsSet } from '../lib/util'
import { makeArt } from './art'
import { BlobRegistry } from './blobRegistry'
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
import type {
  ColabStatus, ComfyPreset, Config, ErrorCode, GeneratePayload, GrabOptions,
  Job, LlmKind, LlmState, Lora, OperationItem, ProxyState, References, Round, RoundsStats, Shot, ShotField,
  Status, StepCatalogItem, StudioPreset, WfDef, WfRun, WfStep, WorkflowActive,
} from '../api/types'
import { errorCopy } from '../features/workflow/agentCopy'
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
          mockBackgroundWriting?.(r.id, st.name, JSON.stringify(ss.output, null, 2), st.id)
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


let mockBackgroundWriting: ((runId: string, stepName: string, answer: string, stepId: string) => void) | null = null
export function setMockBackgroundWriting(fn: (runId: string, stepName: string, answer: string, stepId: string) => void): void {
  mockBackgroundWriting = fn
}
export function bumpGrabSequence(): void {
  grabSequence++
}

export {
  sec,
  uid,
  GPUS,
  MODELS,
  VIDEO_MODELS,
  VIDEO_WF,
  VIDEO_OFFLOAD_MODES,
  COMFY_TEMPLATES,
  SAMPLERS,
  SCHEDULERS,
  CLIP_TYPES,
  COMFY_BUILTIN,
  STUDIO_BUILTIN,
  LIMITS,
  DEFAULTS,
  STEP_CATALOG,
  BUILTIN_WF,
  blobs,
  canonicalEditorKey,
  SEED_ROUNDS,
  S,
  LLM_MODELS,
  maskKey,
  fail,
  err,
  ok,
  log,
  newId,
  stats,
  refsReport,
  repairSelection,
  runSummary,
  syncColabMeta,
  status,
  config,
  armIdle,
  bumpRev,
  rememberMockLora,
  startGrab,
  stopGrab,
  enqueue,
  pump,
  cancelJob,
  finish,
  bumpRunRevision,
  nextTimelineRev,
  nextOpsRev,
  shotSeq,
  mockShots,
  stampOutput,
  wfLog,
  driveRun,
  freshStates,
  makeRun,
  SHOT_FIELDS,
  isShotStep,
  mockId,
  outputRows,
  demoJobErrors,
}
export type { RefRec, DemoJobItem }
