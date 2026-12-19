import type { GalleryFilter } from '../features/library/gallery'
import type { DraftAttempt } from '../features/workflow/workspace/draftCommands'
import type { PendingRunAction } from '../features/workflow/agent/agentTypes'
// 全局状态。服务端数据由统一 SSE 实时推送，本地只保留草稿、视图偏好和弹层。
import { create } from 'zustand'
import { api, ApiError, TransportError } from '../api/client'
import { studioEvents, type RoundSsePayload, type RunSsePayload, type StudioSsePayload } from '../api/events'
import { GENERATED_VIDEO_H3_PRECISIONS } from '../api/generatedCatalog'
import { canonicalVideoModelId, isRepositoryId, normalizeLoraLink, normalizeVideoModel } from '../lib/hfLinks'
import { checkLoras, loraCheckKey } from '../lib/loraCheck'
import { DEFAULT_VIDEO, videoProfile } from '../lib/videoProfile'
import { supportsGgufModel } from '../lib/modelHint'
import { normalizeWorkflowRun, videoOffloadMode } from '../api/types'
import type {
  ComfyConfig, ComposerContext, ComposerPatch, ComposerPrompt, Config, DshStatus, EditMask, GeneratePayload,
  GrabOptions, H3Precision, Lora, References, Round, SavedModelLink, Status, Storage, StudioPreset, VideoTask, WfDef, WfRun, WorkflowActive, WorkflowsResponse,
} from '../api/types'
import { LS_KEYS, lsGet, lsSet, migrateLocalStorage, now, requestId, setClockSkew } from '../lib/util'
import { flushActiveNumericInput } from '../ui/NumericInput'

export interface WfDraftState {
  draftId: string
  workflow: WfDef
  topic: string
  pendingAction: PendingRunAction | null
  // In-memory state belongs to this draft. Only topic and workflow go on the wire.
  pending?: 'save' | 'run' | null
  files?: Record<string, File[]>
  attempt?: DraftAttempt
  localEditSequence?: number
  dirtyInline?: boolean
}

export interface ToastItem { id: number; text: string; kind: 'ok' | 'err' | ''; undo?: { label: string; fn: () => void } }
export type Workspace = 'image' | 'video' | 'workflow'
export type StudioMode = 'image' | 'video'
export type SheetName = 'settings' | 'library' | 'trash' | 'cleanup' | 'logs' | 'compare' | 'picker' | 'lightbox' | 'mask' | 'crop' | 'clip' | null

export interface ModeDraftParams { width: number; height: number; steps: number; cfg: number; loras: Lora[] }
export interface StoredDraftPayload extends Partial<Draft> {
  draftRevision?: string
  modeDrafts?: Partial<Record<StudioMode, Partial<ModeDraftParams>>>
  modeRevisions?: Partial<Record<StudioMode, string>>
}

const DEFAULT_IMAGE_PARAMS: ModeDraftParams = { width: 768, height: 1152, steps: 35, cfg: 5, loras: [] }
const DEFAULT_VIDEO_PARAMS: ModeDraftParams = { width: 1280, height: 768, steps: 30, cfg: 5, loras: [] }
const REVISION_RE = /^[a-f0-9]{32}$/
export const BOOT_HYDRATION_GRACE_MS = 1500
const VALID_H3_PRECISIONS = new Set<H3Precision>(GENERATED_VIDEO_H3_PRECISIONS.map(item => item.id))
const SHARED_COMPOSER_FIELDS = new Set<keyof Draft>(['prompt', 'idea', 'negative', 'seed', 'count'])

export interface Draft {
  engine: 'diffusers' | 'comfyui'
  model: string; ggufRepo: string; ggufFile: string
  comfyTemplate: string; comfyDiff: string; comfyTe: string; comfyVae: string; comfySampler: string; comfyScheduler: string
  comfyClipType?: string; comfyDenoise?: number
  workflow: 't2va' | 'fl2va' | 'ref2va'; videoModel: string; frames: number; offload: 'auto' | 'component' | 'group' | 'none'
  precision: H3Precision
  videoTask: VideoTask | 'images'
  videoUseImages: boolean
  useFirstFrame: boolean
  idea: string; prompt: string; negative: string
  width: number; height: number; steps: number; cfg: number; seed: string
  count: number; useRef: boolean; chain: boolean
  editMask: EditMask | null
  maskId: string | null
  loras: Lora[]
  gpu: string; runtimeEndpoint?: string
}

const EMPTY_DRAFT: Draft = {
  engine: 'diffusers', model: 'qwen-2.1-bf16', ggufRepo: '', ggufFile: '',
  comfyTemplate: 'qwen-image-2.1', comfyDiff: '', comfyTe: '', comfyVae: '', comfySampler: 'euler', comfyScheduler: 'simple',
  workflow: 't2va', videoModel: DEFAULT_VIDEO.id, frames: DEFAULT_VIDEO.default_frames, offload: 'auto', precision: 'bf16', videoTask: 'images', videoUseImages: false, useFirstFrame: true,
  idea: '', prompt: '', negative: 'blurry, lowres, jpeg artifacts, deformed, bad anatomy, watermark, text, logo, signature',
  width: 768, height: 1152, steps: 35, cfg: 5, seed: '-1',
  count: 1, useRef: false, chain: false, editMask: null, maskId: null, loras: [], gpu: 'A100',
}

function modelLink(link: SavedModelLink | undefined): string {
  return typeof link === 'string' ? link.trim() : link?.raw?.trim() || link?.url?.trim() || ''
}

type ComfyDraft = Pick<Draft, 'comfyTemplate' | 'comfyDiff' | 'comfyTe' | 'comfyVae' | 'comfySampler' | 'comfyScheduler' | 'comfyClipType' | 'comfyDenoise'>

export function comfyDraftFields(comfy: Round['comfy']): ComfyDraft {
  return {
    comfyTemplate: comfy?.template || EMPTY_DRAFT.comfyTemplate,
    comfyDiff: modelLink(comfy?.diffusion), comfyTe: modelLink(comfy?.text_encoder), comfyVae: modelLink(comfy?.vae),
    comfySampler: comfy?.sampler || EMPTY_DRAFT.comfySampler, comfyScheduler: comfy?.scheduler || EMPTY_DRAFT.comfyScheduler,
    comfyClipType: comfy?.clip_type, comfyDenoise: comfy?.denoise,
  }
}

export function comfyPayload(draft: ComfyDraft): ComfyConfig {
  return {
    template: draft.comfyTemplate, diffusion: draft.comfyDiff.trim(), text_encoder: draft.comfyTe.trim(), vae: draft.comfyVae.trim(),
    sampler: draft.comfySampler, scheduler: draft.comfyScheduler, clip_type: draft.comfyClipType, denoise: draft.comfyDenoise,
  }
}

function cloneLoras(loras: readonly Lora[] | undefined): Lora[] {
  if (!Array.isArray(loras)) return []
  return loras
    .filter((row): row is Lora => !!row && typeof row === 'object' && typeof row.repo_id === 'string')
    .map(row => ({ ...row }))
}

function isValidRevision(rev: unknown): rev is string {
  return typeof rev === 'string' && REVISION_RE.test(rev)
}

function defaultVideoPrecision(cfg: Config | null): H3Precision | undefined {
  const raw = cfg?.defaults.video?.h3_precision
  return raw && VALID_H3_PRECISIONS.has(raw) ? raw : undefined
}

function finiteNum(value: unknown, fallback: number, min: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= min ? value : fallback
}

export function modeDefaultsFromConfig(mode: StudioMode, cfg: Config | null): ModeDraftParams {
  const src = mode === 'video' ? cfg?.defaults.video : cfg?.defaults.image
  const base = mode === 'video' ? DEFAULT_VIDEO_PARAMS : DEFAULT_IMAGE_PARAMS
  return {
    width: finiteNum(src?.width, base.width, 1),
    height: finiteNum(src?.height, base.height, 1),
    steps: finiteNum(src?.steps, base.steps, 1),
    cfg: finiteNum(src?.cfg, base.cfg, 0),
    loras: [],
  }
}

function sanitizeModeParams(raw: Partial<ModeDraftParams> | null | undefined, fallback: ModeDraftParams): ModeDraftParams {
  return {
    width: finiteNum(raw?.width, fallback.width, 1),
    height: finiteNum(raw?.height, fallback.height, 1),
    steps: finiteNum(raw?.steps, fallback.steps, 1),
    cfg: finiteNum(raw?.cfg, fallback.cfg, 0),
    loras: Array.isArray(raw?.loras) ? cloneLoras(raw.loras) : cloneLoras(fallback.loras),
  }
}

function hasModeDraftField(p: Partial<Draft> | null | undefined): boolean {
  if (!p) return false
  return Object.hasOwn(p, 'width') || Object.hasOwn(p, 'height') || Object.hasOwn(p, 'steps')
    || Object.hasOwn(p, 'cfg') || Object.hasOwn(p, 'loras')
}

function pickModeParams(draft: Draft): ModeDraftParams {
  return { width: draft.width, height: draft.height, steps: draft.steps, cfg: draft.cfg, loras: cloneLoras(draft.loras) }
}

export interface HydratedDraftState {
  draft: Draft
  draftMode: StudioMode
  modeDrafts: Record<StudioMode, ModeDraftParams | null>
  modeRevisions: Record<StudioMode, string>
  draftRevision: string
  explicitFields: Set<keyof Draft>
  needsPersist: boolean
}

export function hydrateInitialDraftState(stored: StoredDraftPayload | null | undefined): HydratedDraftState {
  const source = stored && typeof stored === 'object' ? stored : {}
  const { draftRevision: savedRevision, modeDrafts: savedModeDrafts, modeRevisions: savedModeRevisions, ...rawFlat } = source
  const explicitFields = new Set<keyof Draft>()
  for (const key of Object.keys(rawFlat) as (keyof Draft)[]) {
    if (Object.hasOwn(EMPTY_DRAFT, key) && rawFlat[key] !== undefined) explicitFields.add(key)
  }
  const hasContainer = !!savedModeDrafts && typeof savedModeDrafts === 'object'
  const imageModeDraft = hasContainer && savedModeDrafts!.image && typeof savedModeDrafts!.image === 'object'
    ? sanitizeModeParams(savedModeDrafts!.image, DEFAULT_IMAGE_PARAMS)
    : !hasContainer && hasModeDraftField(rawFlat)
      ? sanitizeModeParams(rawFlat, DEFAULT_IMAGE_PARAMS)
      : null
  const videoModeDraft = hasContainer && savedModeDrafts!.video && typeof savedModeDrafts!.video === 'object'
    ? sanitizeModeParams(savedModeDrafts!.video, DEFAULT_VIDEO_PARAMS)
    : null
  const activeImage = imageModeDraft ?? DEFAULT_IMAGE_PARAMS
  const draft: Draft = {
    ...EMPTY_DRAFT,
    ...rawFlat,
    width: activeImage.width,
    height: activeImage.height,
    steps: activeImage.steps,
    cfg: activeImage.cfg,
    loras: cloneLoras(activeImage.loras),
  }
  const imageRev = isValidRevision(savedModeRevisions?.image)
    ? savedModeRevisions!.image!
    : isValidRevision(savedRevision) ? savedRevision : requestId()
  let videoRev = isValidRevision(savedModeRevisions?.video) ? savedModeRevisions!.video! : requestId()
  if (videoRev === imageRev) videoRev = requestId()
  return {
    draft,
    draftMode: 'image',
    modeDrafts: { image: imageModeDraft, video: videoModeDraft },
    modeRevisions: { image: imageRev, video: videoRev },
    draftRevision: imageRev,
    explicitFields,
    needsPersist: imageRev !== savedRevision,
  }
}

export function serializeDraftState(state: {
  draft: Draft
  draftMode: StudioMode
  modeDrafts: Record<StudioMode, ModeDraftParams | null>
  modeRevisions: Record<StudioMode, string>
  cfg: Config | null
}): StoredDraftPayload {
  const imageParams = state.modeDrafts.image
    ?? (state.draftMode === 'image' ? pickModeParams(state.draft) : modeDefaultsFromConfig('image', state.cfg))
  const modeDrafts: Partial<Record<StudioMode, ModeDraftParams>> = {}
  if (state.modeDrafts.image) modeDrafts.image = { ...state.modeDrafts.image, loras: cloneLoras(state.modeDrafts.image.loras) }
  if (state.modeDrafts.video) modeDrafts.video = { ...state.modeDrafts.video, loras: cloneLoras(state.modeDrafts.video.loras) }
  return {
    ...state.draft,
    width: imageParams.width,
    height: imageParams.height,
    steps: imageParams.steps,
    cfg: imageParams.cfg,
    loras: cloneLoras(imageParams.loras),
    draftRevision: state.modeRevisions.image,
    modeDrafts,
    modeRevisions: { ...state.modeRevisions },
  }
}

export function applyConfigDefaultsToDraft(
  s: Pick<Store, 'draft' | 'draftMode' | 'modeDrafts'>,
  cfg: Config,
  explicit: ReadonlySet<keyof Draft> = explicitDraftFields,
): Partial<Store> {
  const nextDraft: Draft = { ...s.draft }
  let changed = false
  const apply = <K extends keyof Draft>(key: K, val: Draft[K] | undefined) => {
    if (!explicit.has(key) && val !== undefined && nextDraft[key] !== val) {
      nextDraft[key] = val
      changed = true
    }
  }
  if (!s.modeDrafts[s.draftMode]) {
    const modeDef = modeDefaultsFromConfig(s.draftMode, cfg)
    if (
      nextDraft.width !== modeDef.width || nextDraft.height !== modeDef.height
      || nextDraft.steps !== modeDef.steps || nextDraft.cfg !== modeDef.cfg
    ) {
      Object.assign(nextDraft, { width: modeDef.width, height: modeDef.height, steps: modeDef.steps, cfg: modeDef.cfg })
      changed = true
    }
  }
  apply('model', cfg.defaults.image?.model || undefined)
  apply('videoModel', cfg.defaults.video?.model ? canonicalVideoModelId(cfg.defaults.video.model) : undefined)
  apply('workflow', cfg.defaults.video?.workflow)
  apply('frames', cfg.defaults.video?.num_frames || undefined)
  apply('offload', cfg.defaults.video?.offload_mode ? videoOffloadMode(cfg.defaults.video) : undefined)
  apply('precision', defaultVideoPrecision(cfg))
  apply('gpu', cfg.defaults.gpu || undefined)
  return changed ? { cfg, bootError: '', draft: nextDraft } : { cfg, bootError: '' }
}

export function toRunSummary(run: WfRun): WorkflowActive {
  const steps = run.workflow.steps
  const doneSteps = steps.filter(s => ['done', 'skipped'].includes(run.step_states[s.id]?.status)).length
  let finalRid: string | null = null
  let bestFinished = -1
  let bestNum = -1
  for (const st of Object.values(run.step_states)) {
    const id = st?.status === 'done' && typeof st.output?.final_round_id === 'string' ? st.output.final_round_id : ''
    if (!/^\d+$/.test(id)) continue
    const fin = st.finished_at || 0
    const num = Number(id)
    if (fin > bestFinished || (fin === bestFinished && num > bestNum)) {
      bestFinished = fin
      bestNum = num
      finalRid = id
    }
  }
  return {
    id: run.id,
    workflow_id: run.workflow.id || '',
    workflow_name: run.workflow.name,
    topic: (run.topic || '').slice(0, 120),
    status: run.status,
    current_step_id: run.current_step_id ?? null,
    done_steps: doneSteps,
    total_steps: steps.length,
    final_round_id: finalRid,
    created_at: run.created_at,
    updated_at: run.updated_at,
    pause_reason: run.pause_reason,
    error: run.error,
  }
}

export function mergeRunSummary(
  wfData: WorkflowsResponse | null,
  summary: WorkflowActive | null | undefined,
  opts?: { requireNewer?: boolean },
): WorkflowsResponse | null {
  if (!wfData || !summary) return wfData
  const idx = wfData.runs.findIndex(item => item.id === summary.id)
  if (idx < 0) return wfData
  const prev = wfData.runs[idx]
  if (
    opts?.requireNewer
    && (
      summary.updated_at < prev.updated_at
      || (
        summary.updated_at === prev.updated_at
        && summary.status === 'running'
        && (prev.status !== 'running' || summary.done_steps < prev.done_steps)
      )
    )
  ) {
    return wfData
  }
  const next: WorkflowActive = { ...prev, ...summary }
  if (
    prev.status === next.status
    && prev.done_steps === next.done_steps
    && prev.total_steps === next.total_steps
    && prev.workflow_name === next.workflow_name
    && prev.topic === next.topic
    && prev.final_round_id === next.final_round_id
    && prev.current_step_id === next.current_step_id
    && prev.updated_at === next.updated_at
    && prev.pause_reason === next.pause_reason
    && prev.error === next.error
  ) {
    return wfData
  }
  const runs = wfData.runs.slice()
  runs[idx] = next
  return { ...wfData, runs }
}

interface Store {
  booted: boolean; bootError: string; statusError: string
  cfg: Config | null; status: Status | null; storage: Storage | null
  rounds: Round[]; roundsRev: number
  logSeq: number; logs: string[]
  workspace: Workspace
  draftMode: StudioMode
  draft: Draft
  modeDrafts: Record<StudioMode, ModeDraftParams | null>
  modeRevisions: Record<StudioMode, string>
  draftRevision: string
  sheet: SheetName; sheetArgs: Record<string, unknown>
  viewing: string | null
  galleryFilter: GalleryFilter
  selected: string[]; selecting: boolean
  promptHist: string[]
  toasts: ToastItem[]
  theme: 'light' | 'dark' | 'system'
  wfData: WorkflowsResponse | null; wfRun: WfRun | null; wfDraft: WfDraftState | null
  dsh: DshStatus | null
  dshLoaded: boolean
  dshStatusError: string
  libraryOpen: boolean
  logsOpen: boolean
  assistantOpen: boolean
  loadDsh: () => Promise<void>
  setDshStatus: (next: DshStatus) => void
  applyStudioSnapshot: (snap: StudioSsePayload) => void
  applyRoundEvent: (ev: RoundSsePayload) => void
  applyRunSseEvent: (ev: RunSsePayload) => void
  setLibraryOpen: (v: boolean) => void
  setLogsOpen: (v: boolean) => void
  toggleLogs: () => void
  setAssistantOpen: (open: boolean) => void
  toggleAssistant: () => void
  grabPool: string[]; pollRounds: number; pollAllProxies: boolean
  setGrabPool: (pool: string[]) => void
  monitorEndpoint: string
  setMonitorEndpoint: (endpoint: string) => void

  boot: () => Promise<void>
  refresh: () => Promise<void>
  loadRounds: () => Promise<void>
  setWorkspace: (w: Workspace) => void
  patchDraft: (p: Partial<Draft>, revision?: string) => void
  openSheet: (s: SheetName, args?: Record<string, unknown>) => void
  closeSheet: () => void
  toast: (text: string, kind?: ToastItem['kind'], undo?: ToastItem['undo']) => void
  dismissToast: (id: number) => void
  setTheme: (t: Store['theme']) => void
  setViewing: (id: string | null) => void
  toggleSelect: (id: string) => void
  submitting: boolean
  generate: () => Promise<void>
  videoRefBusy: boolean
  setVideoRef: (source: File | string | null) => Promise<boolean>
  applyPreset: (p: StudioPreset) => void
  loadWf: () => Promise<void>
  setWfRun: (r: WfRun | null) => void
  setWfDraft: (draft: WfDraftState | null) => void
  updateWfDraft: (updater: (prev: WfDraftState | null) => WfDraftState | null) => void
}

let toastSeq = 1
let saveTimer = 0
let logSyncTimer = 0
const pendingSubmissions = new Set<string>()
let booting: Promise<void> | null = null
let statusRequest = 0
let roundsRequest = 0
let roundsInFlight: { promise: Promise<boolean>; request: number } | null = null
let dshRequest = 0
const initialTheme = typeof document !== 'undefined' ? document.documentElement.dataset.theme : undefined
const initialSearch = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams()

function sortRoundsDesc(items: readonly Round[]): Round[] {
  return [...items].sort((a, b) => {
    const numA = Number(a.id)
    const numB = Number(b.id)
    if (Number.isFinite(numA) && Number.isFinite(numB) && numA !== numB) return numB - numA
    return (b.mtime ?? 0) - (a.mtime ?? 0)
  })
}

export function reconcileRuntimeEndpoint(
  draft: Draft,
  status: Status,
  config: Config | null,
): Partial<Draft> | undefined {
  if (!draft.runtimeEndpoint || !config) return undefined
  const colab = status.colab
  if (!colab.authed) {
    return { runtimeEndpoint: undefined }
  }
  if (!colab.ok || colab.refreshing || colab.checked_at === 0) {
    return undefined
  }
  const eligible = colab.sessions.filter(s => config.gpus.some(g => g.id === s.gpu))
  if (eligible.some(s => s.endpoint === draft.runtimeEndpoint)) {
    return undefined
  }
  const nextGpu = eligible.find(s => s.gpu === draft.gpu)?.gpu ?? eligible[0]?.gpu ?? draft.gpu
  return nextGpu !== draft.gpu ? { runtimeEndpoint: undefined, gpu: nextGpu } : { runtimeEndpoint: undefined }
}

function shouldNotifyError(st: Status, previous: Status | null) {
  if (st.phase !== 'error' || !st.error) return false
  if (previous?.phase === 'error' && previous.error_id === st.error_id && previous.error === st.error) return false
  if (st.error_id) {
    try {
      if (sessionStorage.getItem('colabreel.lastStatusError') === st.error_id) return false
      sessionStorage.setItem('colabreel.lastStatusError', st.error_id)
    } catch { /* 存储不可用时仍按当前页面收到的状态去重 */ }
  }
  return true
}

// 初始状态在模块加载时读取 localStorage，必须先把旧 key 搬过来。
migrateLocalStorage()
const storedDraftRaw = lsGet<StoredDraftPayload>(LS_KEYS.draft, {})
const initialDraftState = hydrateInitialDraftState(storedDraftRaw)
const explicitDraftFields = initialDraftState.explicitFields
if (initialDraftState.needsPersist) {
  const base = storedDraftRaw && typeof storedDraftRaw === 'object' ? storedDraftRaw : {}
  lsSet(LS_KEYS.draft, { ...base, draftRevision: initialDraftState.modeRevisions.image, modeRevisions: { ...initialDraftState.modeRevisions } })
}

export const useStore = create<Store>((set, get) => {
  const fetchRounds = async (opts?: { targetRev?: number; force?: boolean; reportError?: boolean }): Promise<boolean> => {
    const targetRev = opts?.targetRev
    const force = !!opts?.force
    if (!force && targetRev !== undefined && targetRev === get().roundsRev) return true
    if (!force && roundsInFlight) {
      const ok = await roundsInFlight.promise
      if (!ok || targetRev === undefined || targetRev === get().roundsRev) return ok
      if (roundsInFlight) return roundsInFlight.promise
    }
    const request = ++roundsRequest
    const promise = (async (): Promise<boolean> => {
      try {
        const r = await api.rounds()
        if (request !== roundsRequest) return false
        set(s => {
          const idSet = new Set(r.rounds.map(item => item.id))
          const viewing = s.viewing && idSet.has(s.viewing) ? s.viewing : null
          const selected = s.selected.filter(id => idSet.has(id))
          return { rounds: r.rounds, roundsRev: r.rev, viewing, selected }
        })
        return true
      } catch (err) {
        if (opts?.reportError && !(err instanceof ApiError && err.status === 401)) {
          get().toast(err instanceof Error ? err.message : '加载作品库失败', 'err')
        }
        return false
      } finally {
        if (roundsInFlight?.request === request) roundsInFlight = null
      }
    })()
    roundsInFlight = { promise, request }
    return promise
  }

  const commitStatus = (st: Status, opts: { syncRounds: boolean; applyLogs: boolean }) => {
    const prevStatus = get().status
    const prevActive = prevStatus?.workflow_active
    const notifyError = shouldNotifyError(st, prevStatus)
    setClockSkew(st.server_time)
    if (typeof st.event_seq === 'number') studioEvents.seedSeq(st.event_seq)
    const incomingLogs = opts.applyLogs && Array.isArray(st.logs) ? st.logs : []
    const logs = incomingLogs.length ? [...get().logs, ...incomingLogs].slice(-600) : get().logs
    const nextLogSeq = opts.applyLogs ? st.log_seq : get().logSeq
    set(s => {
      const wfData = mergeRunSummary(s.wfData, st.workflow_active, { requireNewer: true })
      const proxy = st.proxy ?? s.status?.proxy
      return {
        status: { ...st, ...(proxy ? { proxy } : {}), logs: incomingLogs },
        logs,
        logSeq: nextLogSeq,
        bootError: '',
        statusError: '',
        ...(wfData !== s.wfData ? { wfData } : {}),
      }
    })
    if (
      prevActive?.status === 'running'
      && st.workflow_active?.id !== prevActive.id
      && get().wfData
      && get().wfRun?.id !== prevActive.id
    ) {
      void get().loadWf()
    }
    const reconciled = reconcileRuntimeEndpoint(get().draft, st, get().cfg)
    if (reconciled) get().patchDraft(reconciled)
    if (opts.syncRounds && st.gallery_rev !== get().roundsRev && get().cfg) {
      void fetchRounds({ targetRev: st.gallery_rev })
    }
    if (!opts.applyLogs && st.log_seq > get().logSeq && get().logsOpen) {
      scheduleLogSync()
    }
    if (notifyError) get().toast(st.error, 'err')
  }

  const runRefresh = async (syncRounds: boolean): Promise<void> => {
    const request = ++statusRequest
    try {
      const st = await api.status(get().logSeq)
      if (request !== statusRequest) return
      commitStatus(st, { syncRounds, applyLogs: true })
    } catch (e) {
      if (request !== statusRequest || (e instanceof ApiError && e.status === 401)) return
      const message = e instanceof Error ? e.message : '无法读取工作台状态'
      set(get().status ? { statusError: message } : { bootError: message })
    }
  }

  const scheduleLogSync = (immediate = false) => {
    if (typeof window === 'undefined') return
    if (logSyncTimer) {
      if (!immediate) return
      window.clearTimeout(logSyncTimer)
      logSyncTimer = 0
    }
    if (immediate) {
      void runRefresh(false)
      return
    }
    logSyncTimer = window.setTimeout(() => {
      logSyncTimer = 0
      if (get().logsOpen && (get().status?.log_seq ?? 0) > get().logSeq) {
        void runRefresh(false)
      }
    }, 250)
  }

  return {
  booted: false, bootError: '', statusError: '',
  cfg: null, status: null, storage: null,
  rounds: [], roundsRev: -1,
  logSeq: 0, logs: [],
  workspace: initialSearch.has('workflow') ? 'workflow' : 'image',
  draftMode: initialDraftState.draftMode,
  submitting: false,
  videoRefBusy: false,
  draft: initialDraftState.draft,
  modeDrafts: initialDraftState.modeDrafts,
  modeRevisions: initialDraftState.modeRevisions,
  draftRevision: initialDraftState.draftRevision,
  sheet: null, sheetArgs: {},
  viewing: null,
  galleryFilter: { kind: '', starred: false, q: '' },
  selected: [], selecting: false,
  promptHist: lsGet<string[]>(LS_KEYS.phist, []),
  toasts: [],
  theme: initialTheme === 'light' || initialTheme === 'dark' ? initialTheme : 'system',
  wfData: null, wfRun: null, wfDraft: null,
  dsh: null,
  dshLoaded: false,
  dshStatusError: '',
  // 作品库默认收起，和旧版一致；展开状态按浏览器记住
  libraryOpen: lsGet<boolean>(LS_KEYS.libopen, false),
  logsOpen: false,
  // 助手抽屉开关跨生图/视频/工作流工作台保持，不落盘 localStorage，刷新默认收起（除非带 ?assistant=open）
  assistantOpen: initialSearch.get('assistant') === 'open',
  loadDsh: async () => {
    const request = ++dshRequest
    try {
      const next = await api.wf.dsh()
      if (request !== dshRequest) return
      get().setDshStatus(next)
    } catch (e) {
      if (request !== dshRequest) return
      set({ dshLoaded: true, dshStatusError: e instanceof ApiError ? `读取失败（HTTP ${e.status}）` : '读取失败，请重试' })
    }
  },
  setDshStatus: next => {
    ++dshRequest
    set({ dsh: next, dshLoaded: true, dshStatusError: '' })
  },
  applyStudioSnapshot: snap => {
    ++statusRequest
    commitStatus({ ...snap, logs: snap.logs ?? [] }, { syncRounds: true, applyLogs: false })
  },
  applyRoundEvent: ev => {
    if (get().roundsRev < 0) return
    if (ev.action === 'upsert' && ev.round) {
      const incoming = ev.round
      set(s => {
        const exists = s.rounds.some(item => item.id === incoming.id)
        const nextRounds = exists
          ? s.rounds.map(item => (item.id === incoming.id ? incoming : item))
          : sortRoundsDesc([incoming, ...s.rounds])
        return { rounds: nextRounds, roundsRev: Math.max(s.roundsRev, ev.rev) }
      })
      return
    }
    if (ev.action === 'delete') {
      const removed = new Set(ev.round_ids ?? (ev.round_id ? [ev.round_id] : []))
      if (!removed.size) return
      set(s => {
        const nextRounds = s.rounds.filter(item => !removed.has(item.id))
        const viewing = s.viewing && removed.has(s.viewing) ? null : s.viewing
        const selected = s.selected.filter(id => !removed.has(id))
        return { rounds: nextRounds, roundsRev: Math.max(s.roundsRev, ev.rev), viewing, selected }
      })
      return
    }
    if (ev.action === 'restore' && Array.isArray(ev.rounds)) {
      const restored = ev.rounds
      set(s => {
        const byId = new Map(s.rounds.map(item => [item.id, item]))
        for (const item of restored) byId.set(item.id, item)
        return { rounds: sortRoundsDesc([...byId.values()]), roundsRev: Math.max(s.roundsRev, ev.rev) }
      })
      return
    }
    if (ev.action === 'purge') {
      set(s => ({ roundsRev: Math.max(s.roundsRev, ev.rev) }))
      return
    }
    void fetchRounds({ targetRev: ev.rev })
  },
  applyRunSseEvent: ev => {
    if (ev.deleted) {
      const deletedId = ev.id ?? ev.run_id
      if (!deletedId) return
      set(s => {
        const hasInList = !!s.wfData?.runs.some(item => item.id === deletedId)
        const isCurrentRun = s.wfRun?.id === deletedId
        if (!hasInList && !isCurrentRun) return s
        return {
          ...(hasInList && s.wfData ? { wfData: { ...s.wfData, runs: s.wfData.runs.filter(item => item.id !== deletedId) } } : {}),
          ...(isCurrentRun ? { wfRun: null } : {}),
        }
      })
      return
    }
    const normalized = normalizeWorkflowRun(ev)
    const summary = toRunSummary(normalized)
    set(s => {
      if (!s.wfData) return s
      const existing = s.wfData.runs.some(item => item.id === summary.id)
      if (!existing) {
        return { wfData: { ...s.wfData, runs: [summary, ...s.wfData.runs] } }
      }
      const nextWfData = mergeRunSummary(s.wfData, summary)
      return nextWfData !== s.wfData ? { wfData: nextWfData } : s
    })
  },
  setLibraryOpen: v => { lsSet(LS_KEYS.libopen, v); set({ libraryOpen: v }) },
  setLogsOpen: v => {
    set(v ? { logsOpen: true, assistantOpen: false } : { logsOpen: false })
    if (v && (get().status?.log_seq ?? 0) > get().logSeq) scheduleLogSync(true)
  },
  toggleLogs: () => {
    const nextOpen = !get().logsOpen
    set(nextOpen ? { logsOpen: true, assistantOpen: false } : { logsOpen: false })
    if (nextOpen && (get().status?.log_seq ?? 0) > get().logSeq) scheduleLogSync(true)
  },
  setAssistantOpen: open => set(open ? { assistantOpen: true, logsOpen: false } : { assistantOpen: false }),
  toggleAssistant: () => set(s => (s.assistantOpen ? { assistantOpen: false } : { assistantOpen: true, logsOpen: false })),
  grabPool: lsGet<string[]>(LS_KEYS.grab, ['A100', 'H100']),
  setGrabPool: pool => { lsSet(LS_KEYS.grab, pool); set({ grabPool: pool }) },
  pollRounds: lsGet<number>(LS_KEYS.rounds, 2),
  pollAllProxies: lsGet<boolean>(LS_KEYS.pollpx, false),
  monitorEndpoint: '',
  setMonitorEndpoint: endpoint => set({ monitorEndpoint: endpoint }),

  boot: () => {
    if (booting) return booting
    booting = (async () => {
      try {
        const cfg = await api.config()
        set(s => applyConfigDefaultsToDraft(s, cfg))
        const statusPromise = runRefresh(false)
        const roundsPromise = fetchRounds()
        const auxPromise = Promise.allSettled([get().loadDsh()])
        await statusPromise
        if (!get().status) return
        const deadline = Date.now() + BOOT_HYDRATION_GRACE_MS
        const waitBounded = async (work: Promise<unknown>) => {
          const remaining = deadline - Date.now()
          if (remaining <= 0) return
          let timer: number | undefined
          try {
            await Promise.race([
              work,
              new Promise<void>(resolve => { timer = window.setTimeout(resolve, remaining) }),
            ])
          } finally {
            if (timer !== undefined) window.clearTimeout(timer)
          }
        }
        await waitBounded(Promise.allSettled([roundsPromise, auxPromise]))
        const st = get().status
        if (st && get().roundsRev >= 0 && st.gallery_rev !== get().roundsRev) {
          await waitBounded(fetchRounds({ targetRev: st.gallery_rev }))
        }
        set({ booted: true, bootError: '' })
        void roundsPromise.then(ok => {
          const cur = get().status
          if (ok && cur && cur.gallery_rev !== get().roundsRev) void fetchRounds({ targetRev: cur.gallery_rev })
        })
      } catch (e) {
        set({ bootError: e instanceof Error ? e.message : '无法连接服务' })
      }
    })().finally(() => { booting = null })
    return booting
  },
  refresh: () => runRefresh(true),
  loadRounds: async () => { await fetchRounds({ force: true, reportError: true }) },
  setWorkspace: w => {
    const s = get()
    if (w === s.workspace) return
    if (w === 'workflow' || w === s.draftMode) {
      set({ workspace: w })
      return
    }
    const nextParams = s.modeDrafts[w] ?? modeDefaultsFromConfig(w, s.cfg)
    const nextDraft: Draft = {
      ...s.draft,
      width: nextParams.width,
      height: nextParams.height,
      steps: nextParams.steps,
      cfg: nextParams.cfg,
      loras: cloneLoras(nextParams.loras),
    }
    set({ workspace: w, draftMode: w, draft: nextDraft, draftRevision: s.modeRevisions[w] })
  },
  patchDraft: (p, revision) => {
    const prev = get()
    const draft = { ...prev.draft, ...p }
    if (p.loras) draft.loras = cloneLoras(p.loras)
    if (p.useRef || p.chain) { draft.editMask = null; draft.maskId = null }
    if (Object.hasOwn(p, 'editMask') && !Object.hasOwn(p, 'maskId')) draft.maskId = null
    if (
      (Object.hasOwn(p, 'model') || Object.hasOwn(p, 'engine'))
      && !Object.hasOwn(p, 'ggufRepo')
      && !Object.hasOwn(p, 'ggufFile')
      && (draft.engine !== 'diffusers' || !supportsGgufModel(draft.model, prev.cfg?.image_models))
    ) {
      draft.ggufRepo = ''
      draft.ggufFile = ''
    }
    for (const key of Object.keys(p) as (keyof Draft)[]) explicitDraftFields.add(key)
    const draftRevision = revision ?? requestId()
    const mode = prev.draftMode
    const otherMode: StudioMode = mode === 'image' ? 'video' : 'image'
    const modeDrafts = hasModeDraftField(p)
      ? { ...prev.modeDrafts, [mode]: pickModeParams(draft) }
      : prev.modeDrafts
    let otherRev = prev.modeRevisions[otherMode]
    if ((Object.keys(p) as (keyof Draft)[]).some(k => SHARED_COMPOSER_FIELDS.has(k))) {
      otherRev = requestId()
      if (otherRev === draftRevision) otherRev = requestId()
    }
    const modeRevisions = { ...prev.modeRevisions, [mode]: draftRevision, [otherMode]: otherRev }
    set({ draft, draftRevision, modeDrafts, modeRevisions })
    window.clearTimeout(saveTimer)
    const save = () => lsSet(LS_KEYS.draft, serializeDraftState(get()))
    if (revision) save()
    else saveTimer = window.setTimeout(save, 300)
  },
  openSheet: (s, args = {}) => {
    if (s === 'logs') {
      set({ sheet: null, sheetArgs: {}, logsOpen: true, assistantOpen: false })
      if ((get().status?.log_seq ?? 0) > get().logSeq) scheduleLogSync(true)
      return
    }
    set({ sheet: s, sheetArgs: args })
  },
  closeSheet: () => set({ sheet: null, sheetArgs: {} }),
  toast: (text, kind = '', undo) => {
    const toasts = get().toasts
    if (kind === 'err' && !undo && toasts.some(t => t.kind === 'err' && t.text === text && !t.undo)) return
    const id = toastSeq++
    set({ toasts: [...toasts, { id, text, kind, undo }].slice(-4) })
    setTimeout(() => get().dismissToast(id), undo ? 6000 : 3200)
  },
  dismissToast: id => set({ toasts: get().toasts.filter(t => t.id !== id) }),
  setTheme: theme => {
    if (theme === 'system') delete document.documentElement.dataset.theme
    else document.documentElement.dataset.theme = theme
    lsSet(LS_KEYS.theme, theme)
    set({ theme })
  },
  setViewing: id => set({ viewing: id }),
  toggleSelect: id => {
    const s = new Set(get().selected)
    if (s.has(id)) s.delete(id); else s.add(id)
    set({ selected: [...s] })
  },
  setVideoRef: async source => {
    const { status, cfg, toast, videoRefBusy } = get()
    if (videoRefBusy) return false
    const clip = status?.references.video
    const maxMB = cfg?.limits.video_upload_max_mb ?? 64
    if (source instanceof Blob && source.size > maxMB * 1048576) { toast(`参考视频超过 ${maxMB} MB`, 'err'); return false }
    if (source === null && !clip) return true
    set({ videoRefBusy: true })
    try {
      let result: { references: References }
      if (typeof source === 'string') result = await api.useRound(source, 'video')
      else if (source) result = await api.uploadVideoRef(source)
      else result = await api.clearVideoRef(clip!.id)
      const st = get().status
      if (st) set({ status: { ...st, references: result.references } })
      return true
    } catch (e) { toast(e instanceof Error ? e.message : '设置参考视频失败', 'err'); return false }
    finally { set({ videoRefBusy: false }) }
  },
  generate: async () => {
    flushActiveNumericInput()
    const store = get()
    const { draft, draftRevision, workspace, status, cfg, toast } = store
    if (status?.phase === 'stopping') return
    const v = workspace === 'video'
    const refs = status?.references
    if (!draft.prompt.trim()) { toast('先写提示词', 'err'); return }
    if (!v && draft.engine === 'comfyui' && (!draft.comfyDiff.trim() || !draft.comfyTe.trim() || !draft.comfyVae.trim())) { toast('ComfyUI 需要填齐扩散模型、文本编码器和 VAE 三个链接', 'err'); return }
    const videoTask = v && draft.workflow === 'ref2va' && draft.videoTask !== 'images' ? draft.videoTask : null
    if (videoTask && get().videoRefBusy) { toast('正在读取参考视频，请稍候'); return }
    if (videoTask && !refs?.video) { toast('请上传参考视频，或从作品库选一段', 'err'); return }
    const firstFrame = draft.useFirstFrame && !!refs?.first.set
    if (v && draft.workflow === 'fl2va' && !firstFrame && !refs?.last.set) { toast('请设置首帧或尾帧', 'err'); return }
    const needsImage = v ? draft.workflow === 'ref2va' && (!videoTask || videoTask === 'motion') : draft.useRef && !draft.chain && !draft.editMask
    if (needsImage && !refs?.first.set) { toast(videoTask === 'motion' ? '请添加一张人设图' : '请上传参考图，或从作品库选一张', 'err'); return }
    const held = (status?.colab.sessions || []).filter(s => cfg?.gpus.some(g => g.id === s.gpu))
    const selected = held.find(s => s.endpoint === draft.runtimeEndpoint)
    const prestart = needsGpuGrab(store)
    const grabbing = isGrabbing(status)
    const grab = prestart && !grabbing ? grabOptions(store) : undefined
    if (prestart && !grabbing && !grab?.gpu_pool.length) {
      toast('请先选择要抢的 GPU', 'err'); store.openSheet('settings', { focus: 'compute' }); return
    }
    if (!prestart && draft.runtimeEndpoint && !selected) {
      const reconciled = status ? reconcileRuntimeEndpoint(draft, status, cfg) : undefined
      if (reconciled) store.patchDraft(reconciled)
      toast('所选算力已释放，请重新选择', 'err')
      return
    }
    const card = selected || held.find(s => s.gpu === draft.gpu) || held[0]
    const gpu = card?.gpu || draft.gpu
    const endpoint = prestart ? undefined : card?.endpoint

    const rawSeed = String(draft.seed ?? '').trim()
    const parsedSeed = rawSeed === '' ? -1 : Number(rawSeed)
    const seed = Number.isInteger(parsedSeed) && parsedSeed >= -1 && parsedSeed <= 2 ** 31 - 1 ? parsedSeed : -1
    const maxScale = cfg?.limits.lora_scale_max ?? 2.5
    const activeLoras = draft.loras.filter(l => l.repo_id.trim())
    for (const row of activeLoras) {
      const validated = normalizeLoraLink(row, maxScale)
      if (!validated.ok) {
        toast(validated.message, 'err')
        return
      }
    }

    const p: GeneratePayload = {
      mode: v ? 'video' : 'image', prompt: draft.prompt.trim(), negative: draft.negative, idea: draft.idea.trim(),
      runtime_endpoint: endpoint, held_only: true, grab, wait_for_gpu: prestart || undefined,
      gpu, gpu_pool: [gpu], poll_rounds: 1, poll_all_proxies: false,
      width: draft.width, height: draft.height, steps: draft.steps, cfg: draft.cfg,
      seed, count: draft.count,
      loras: activeLoras, has_image: false,
    }
    if (v) {
      const normalizedVideo = normalizeVideoModel(draft.videoModel, { builtinIds: cfg?.video_models.map(m => m.id) })
      p.model = normalizedVideo.ok ? normalizedVideo.value : canonicalVideoModelId(draft.videoModel)
      p.workflow = draft.workflow; p.num_frames = draft.frames; p.offload_mode = draft.offload; p.auto_offload = draft.offload !== 'none'
      if (videoProfile(p.model, cfg?.video_models).supportsQuantization) p.h3_precision = draft.precision || 'bf16'
      p.has_image = draft.workflow === 'fl2va' ? firstFrame
        : draft.workflow === 'ref2va' && !!refs?.first.set && (!videoTask || videoTask === 'motion' || draft.videoUseImages)
      p.has_last_image = draft.workflow === 'fl2va' && !!refs?.last.set
      if (videoTask && refs?.video) { p.video_task = videoTask; p.video_reference_id = refs.video.id }
    } else {
      p.engine = draft.engine; p.chain = draft.chain; p.has_image = draft.useRef && !draft.chain
      if (draft.editMask) { p.edit_mask = draft.editMask; p.has_image = true }
      if (draft.engine === 'comfyui') p.comfy = comfyPayload(draft)
      else {
        p.model = draft.model.trim()
        if (supportsGgufModel(p.model, cfg?.image_models)) {
          p.custom_transformer_repo = draft.ggufRepo.trim()
          p.custom_transformer_file = draft.ggufFile.trim()
        }
      }
    }
    const submission = `${workspace}/${draftRevision}`
    if (pendingSubmissions.has(submission)) return
    pendingSubmissions.add(submission)
    set({ submitting: true })
    try {
      if (p.loras.length) {
        try {
          const checks = await checkLoras(loraCheckKey(p, p.loras))
          if (get().draftRevision !== draftRevision || get().workspace !== workspace) {
            toast('生成参数已更改，请重新提交')
            return
          }
          const mismatch = checks.find(c => c.status === 'mismatch')
          if (mismatch) { toast(`LoRA 不匹配：${mismatch.reason}`, 'err'); return }
        } catch (err) {
          if (get().draftRevision !== draftRevision || get().workspace !== workspace) {
            toast('生成参数已更改，请重新提交')
            return
          }
          if (err instanceof ApiError && !(err instanceof TransportError) && err.status === 400) {
            toast(err.message, 'err')
            return
          }
          // Transient preflight failure: warn non-blockingly and defer to authoritative backend validation.
        }
        if (!prestart && endpoint) {
          const latest = get()
          const latestColab = latest.status?.colab
          if (latestColab && (!latestColab.authed || (latestColab.ok && !latestColab.refreshing && latestColab.checked_at !== 0))) {
            const stillHeld = latestColab.sessions.some(
              s => s.endpoint === endpoint && latest.cfg?.gpus.some(g => g.id === s.gpu),
            )
            if (!stillHeld) {
              const reconciled = latest.status ? reconcileRuntimeEndpoint(latest.draft, latest.status, latest.cfg) : undefined
              if (reconciled) latest.patchDraft(reconciled)
              toast('所选算力已释放，请重新选择', 'err')
              return
            }
          }
        }
      }
      const r = await api.generate(p)
      const latestHist = get().promptHist
      const hist = [p.prompt, ...latestHist.filter(h => h !== p.prompt)].slice(0, 15)
      lsSet(LS_KEYS.phist, hist); set({ promptHist: hist, viewing: null })
      toast(r.jobs.some(j => j.stage === 'waiting_for_gpu') ? '已预提交，等待算力' : r.jobs.length > 1 ? `已加入队列，${r.jobs.length} 个任务` : '已提交', 'ok')
      await get().refresh()
    } catch (e) { toast(e instanceof Error ? e.message : '提交失败', 'err') }
    finally {
      pendingSubmissions.delete(submission)
      set({ submitting: pendingSubmissions.size > 0 })
    }
  },
  applyPreset: p => {
    const targetMode: StudioMode = p.mode === 'video' ? 'video' : 'image'
    get().setWorkspace(targetMode)
    const cur = get().draft
    const d: Partial<Draft> = {
      width: p.width,
      height: p.height,
      steps: p.steps,
      cfg: p.cfg,
      gpu: p.gpu || cur.gpu,
      runtimeEndpoint: undefined,
      loras: p.loras ? p.loras.map(row => ({ ...row })) : [],
      editMask: null,
      maskId: null,
    }
    if (p.mode === 'video') {
      d.videoModel = canonicalVideoModelId(p.model || cur.videoModel || DEFAULT_VIDEO.id)
      d.workflow = p.workflow || 't2va'
      d.videoTask = p.video_task || 'images'
      d.frames = p.num_frames || videoProfile(d.videoModel, get().cfg?.video_models).defaultFrames
      d.offload = videoOffloadMode(p)
      d.precision = p.h3_precision || defaultVideoPrecision(get().cfg) || 'bf16'
    } else {
      d.engine = p.engine || 'diffusers'
      d.model = p.model || cur.model
      d.ggufRepo = ''
      d.ggufFile = ''
      if (d.engine === 'comfyui') Object.assign(d, comfyDraftFields(p.comfy))
    }
    get().patchDraft(d); get().toast(`已套用「${p.name}」`, 'ok')
  },
  loadWf: async () => {
    try {
      const wfData = await api.wf.list()
      set(s => ({ wfData: mergeRunSummary(wfData, s.status?.workflow_active, { requireNewer: true }) }))
    } catch (e) { get().toast(e instanceof Error ? e.message : '加载工作流失败', 'err') }
  },
  setWfRun: r => set(s => {
    const wfData = r ? mergeRunSummary(s.wfData, toRunSummary(r)) : s.wfData
    return { wfRun: r, wfData, ...(r ? { wfDraft: null } : {}) }
  }),
  setWfDraft: draft => set({ wfDraft: draft, ...(draft ? { wfRun: null } : {}) }),
  updateWfDraft: updater => set(s => {
    const next = updater(s.wfDraft)
    return next === s.wfDraft ? s : { wfDraft: next }
  }),
  }
})

export function isGrabbing(status: Status | null) {
  return !!status?.colab.grabbing || (status?.phase === 'starting' && !status.current)
}

export function needsGpuGrab({ status, cfg }: Pick<Store, 'status' | 'cfg'>) {
  return !!status?.colab.authed && (isGrabbing(status) || !status.colab.ok
    || !status.colab.sessions.some(s => cfg?.gpus.some(g => g.id === s.gpu)))
}

export function grabOptions({ cfg, grabPool, pollRounds, pollAllProxies }: Store): GrabOptions {
  return {
    gpu_pool: grabPool.filter(id => cfg?.gpus.some(gpu => gpu.id === id)),
    poll_rounds: pollRounds,
    poll_all_proxies: pollAllProxies,
  }
}

export const selectRefs = (s: Store): References | null => s.status?.references || null
export const serverNow = now

const MASK_ID_RE = /^mk_[a-f0-9]{24}$/
const VIDEO_REF_ID_RE = /^v[a-f0-9]{32}$/

function clampInt(value: number, low: number, high: number, fallback: number): number {
  return Number.isFinite(value) ? Math.min(high, Math.max(low, Math.round(value))) : fallback
}

function clampFloat(value: number, low: number, high: number, fallback: number): number {
  return Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : fallback
}

function sanitizeContextLora(row: Lora, maxScale: number): Lora | null {
  if (!row.repo_id.trim()) return null
  const parsed = normalizeLoraLink(row, maxScale)
  if (!parsed.ok) return null
  return { ...parsed.value }
}

export function assistantComposerContext(): ComposerContext {
  const { draft: d, workspace, status, draftRevision, cfg } = useStore.getState()
  const refs = status?.references
  const lim = cfg?.limits
  const rawSeed = String(d.seed ?? '').trim()
  const seed = rawSeed ? Number(rawSeed) : -1
  const maxLoras = lim?.loras_max ?? 4
  const maxScale = lim?.lora_scale_max ?? 2.5
  const loras = d.loras
    .map(row => sanitizeContextLora(row, maxScale))
    .filter((row): row is Lora => row !== null)
    .slice(0, maxLoras)
  const fallbackMode = modeDefaultsFromConfig(workspace === 'video' ? 'video' : 'image', cfg)
  const common = {
    revision: draftRevision,
    prompt: d.prompt.slice(0, lim?.prompt_max ?? 12000),
    idea: d.idea.slice(0, 600),
    negative: d.negative.slice(0, lim?.negative_max ?? 1200),
    width: clampInt(d.width, 1, 4096, fallbackMode.width),
    height: clampInt(d.height, 1, 4096, fallbackMode.height),
    steps: clampInt(d.steps, 1, 200, fallbackMode.steps),
    count: clampInt(d.count, 1, lim?.count_max ?? 4, 1),
    cfg: clampFloat(d.cfg, 0, 100, fallbackMode.cfg),
    seed: Number.isInteger(seed) && seed >= 0 && seed <= 2 ** 31 - 1 ? seed : -1,
    loras,
  }
  if (workspace === 'video') {
    const profile = videoProfile(d.videoModel, cfg?.video_models)
    const task = d.workflow === 'ref2va' ? d.videoTask : 'images'
    const videoRefId = task !== 'images' && refs?.video?.id && VIDEO_REF_ID_RE.test(refs.video.id) ? refs.video.id : undefined
    return {
      ...common, mode: 'video', model: (d.videoModel || DEFAULT_VIDEO.id).trim().slice(0, 160), workflow: d.workflow,
      num_frames: clampInt(d.frames, 1, profile.alignment.max, profile.defaultFrames),
      offload_mode: d.offload, ...(profile.supportsQuantization ? { h3_precision: d.precision } : {}),
      video_task: task, video_reference_id: videoRefId,
      has_image: d.workflow === 'fl2va' ? d.useFirstFrame && !!refs?.first.set
        : d.workflow === 'ref2va' && !!refs?.first.set && (task === 'images' || task === 'motion' || d.videoUseImages),
      has_last_image: d.workflow === 'fl2va' && !!refs?.last.set,
    }
  }
  const useGguf = d.engine !== 'comfyui' && supportsGgufModel(d.model, cfg?.image_models)
  const ggufRepo = useGguf ? d.ggufRepo.trim().replace(/^\/+|\/+$/g, '') : ''
  const comfyRaw = d.engine === 'comfyui' ? comfyPayload(d) : undefined
  const comfy = comfyRaw ? {
    template: comfyRaw.template.trim().slice(0, 80),
    diffusion: comfyRaw.diffusion.slice(0, 500),
    text_encoder: comfyRaw.text_encoder.slice(0, 500),
    vae: comfyRaw.vae.slice(0, 500),
    sampler: comfyRaw.sampler.trim().slice(0, 80),
    scheduler: comfyRaw.scheduler.trim().slice(0, 80),
    clip_type: comfyRaw.clip_type ? comfyRaw.clip_type.trim().slice(0, 80) : undefined,
    denoise: typeof comfyRaw.denoise === 'number' && Number.isFinite(comfyRaw.denoise)
      && comfyRaw.denoise >= 0.05 && comfyRaw.denoise <= 1 ? comfyRaw.denoise : undefined,
  } : undefined
  return {
    ...common, mode: 'image', engine: d.engine, model: d.model.trim().slice(0, 160), chain: d.chain,
    has_image: d.useRef || !!d.editMask,
    mask_id: d.maskId && MASK_ID_RE.test(d.maskId) ? d.maskId : null,
    ...(d.editMask && !d.maskId ? { has_local_mask: true } : {}),
    comfy,
    custom_transformer_repo: useGguf && isRepositoryId(ggufRepo) ? ggufRepo : '',
    custom_transformer_file: useGguf ? d.ggufFile.trim().slice(0, 200) : '',
  }
}

export async function applyAssistantComposerPatch({ workspace, base_revision, changes }: ComposerPatch, revision?: string,
                                                 current = () => true) {
  const applies = () => {
    const s = useStore.getState()
    return current() && workspace === s.workspace && !!base_revision && base_revision === s.draftRevision
  }
  if (!applies()) return false
  const mask = changes.mask_id ? await api.wf.mask(changes.mask_id) : undefined
  if (!applies()) return false
  const { draft, cfg, patchDraft } = useStore.getState()
  const patch: Partial<Draft> = {}
  for (const field of ['prompt', 'idea', 'negative'] as const) {
    if (typeof changes[field] === 'string') patch[field] = changes[field]
  }
  for (const field of ['width', 'height', 'steps', 'cfg', 'count'] as const) {
    if (typeof changes[field] === 'number') patch[field] = changes[field]
  }
  if (changes.seed != null) patch.seed = String(changes.seed)
  if (changes.loras) patch.loras = changes.loras.map(row => ({ ...row, revision: row.revision ?? undefined, scale: row.scale ?? 1 }))
  if (workspace === 'image') {
    const hasDiffusersField = typeof changes.model === 'string'
      || changes.custom_transformer_repo != null
      || changes.custom_transformer_file != null
    if (typeof changes.model === 'string') patch.model = changes.model
    if (changes.engine) patch.engine = changes.engine
    else if (hasDiffusersField && !changes.comfy) patch.engine = 'diffusers'
    else if (changes.comfy && !hasDiffusersField) patch.engine = 'comfyui'
    if (changes.comfy || (patch.engine === 'comfyui' && draft.engine !== 'comfyui')) {
      const baseComfy = draft.engine === 'comfyui'
        ? comfyPayload(draft)
        : (() => {
            const tplId = changes.comfy?.template || EMPTY_DRAFT.comfyTemplate
            const tpl = cfg?.comfy.templates.find(t => t.id === tplId) ?? cfg?.comfy.templates[0]
            return {
              template: tpl?.id || tplId,
              diffusion: '',
              text_encoder: tpl?.defaults.text_encoder || '',
              vae: tpl?.defaults.vae || '',
              sampler: tpl?.defaults.sampler || EMPTY_DRAFT.comfySampler,
              scheduler: tpl?.defaults.scheduler || EMPTY_DRAFT.comfyScheduler,
              clip_type: tpl?.clip_type,
              denoise: undefined,
            }
          })()
      Object.assign(patch, comfyDraftFields({ ...baseComfy, ...Object.fromEntries(
        Object.entries(changes.comfy ?? {}).filter(([, value]) => value != null),
      ) }))
    }
    if (changes.custom_transformer_repo != null) patch.ggufRepo = changes.custom_transformer_repo
    if (changes.custom_transformer_file != null) patch.ggufFile = changes.custom_transformer_file
    if (changes.chain != null) patch.chain = changes.chain
    if (changes.has_image != null) patch.useRef = changes.has_image
    if (mask) Object.assign(patch, { editMask: { source_id: mask.source_id, strokes: mask.strokes },
      maskId: mask.mask_id, chain: false, useRef: false })
    else if (('mask_id' in changes && changes.mask_id === null) || changes.chain === true || changes.has_image === false) {
      Object.assign(patch, { editMask: null, maskId: null })
    }
  } else {
    if (typeof changes.model === 'string') patch.videoModel = changes.model
    if (changes.workflow) patch.workflow = changes.workflow
    if (changes.num_frames) patch.frames = changes.num_frames
    if (changes.offload_mode) patch.offload = changes.offload_mode
    if (changes.h3_precision) patch.precision = changes.h3_precision
    if (changes.video_task) patch.videoTask = changes.video_task
    if (changes.has_image != null) {
      if ((changes.workflow ?? draft.workflow) === 'fl2va') patch.useFirstFrame = changes.has_image
      else patch.videoUseImages = changes.has_image
    }
  }
  patchDraft(patch, revision)
  return true
}

export function assistantComposerPrompt(): ComposerPrompt | undefined {
  const { workspace, draft } = useStore.getState()
  if (workspace === 'workflow') return
  return { workspace, prompt: draft.prompt }
}

export function applyAssistantComposerPrompt(expected: ComposerPrompt, prompt: string) {
  const current = assistantComposerPrompt()
  if (current?.workspace !== expected.workspace || current.prompt !== expected.prompt) return false
  useStore.getState().patchDraft({ prompt })
  return true
}
