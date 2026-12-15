import type { GalleryFilter } from '../features/library/gallery'
// 全局状态。服务端数据以轮询为准，本地只保留草稿、视图偏好和弹层。
import { create } from 'zustand'
import { api, ApiError, TransportError } from '../api/client'
import { canonicalVideoModelId, isRepositoryId, normalizeLoraLink, normalizeVideoModel } from '../lib/hfLinks'
import { checkLoras, loraCheckKey } from '../lib/loraCheck'
import { videoOffloadMode } from '../api/types'
import type {
  ComfyConfig, ComposerContext, ComposerPatch, ComposerPrompt, Config, DshStatus, EditMask, GeneratePayload,
  GrabOptions, H3Precision, LlmState, Lora, References, Round, SavedModelLink, Status, Storage, StudioPreset, VideoTask, WfRun, WorkflowsResponse,
} from '../api/types'
import { LS_KEYS, lsGet, lsSet, migrateLocalStorage, now, requestId, setClockSkew } from '../lib/util'
import { flushActiveNumericInput } from '../ui/NumericInput'

export interface ToastItem { id: number; text: string; kind: 'ok' | 'err' | ''; undo?: { label: string; fn: () => void } }
export type Workspace = 'image' | 'video' | 'workflow'
export type SheetName = 'settings' | 'library' | 'trash' | 'cleanup' | 'logs' | 'compare' | 'picker' | 'lightbox' | 'mask' | 'crop' | 'clip' | null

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
  workflow: 't2va', videoModel: 'minimax-h3', frames: 124, offload: 'auto', precision: 'bf16', videoTask: 'images', videoUseImages: false, useFirstFrame: true,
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

interface Store {
  booted: boolean; bootError: string; statusError: string
  cfg: Config | null; status: Status | null; storage: Storage | null
  rounds: Round[]; roundsRev: number
  logSeq: number; logs: string[]
  workspace: Workspace
  draft: Draft
  draftRevision: string
  sheet: SheetName; sheetArgs: Record<string, unknown>
  viewing: string | null
  galleryFilter: GalleryFilter
  selected: string[]; selecting: boolean
  promptHist: string[]
  toasts: ToastItem[]
  theme: 'light' | 'dark' | 'system'
  wfData: WorkflowsResponse | null; wfRun: WfRun | null
  llm: LlmState | null
  dsh: DshStatus | null
  dshStatusError: string
  modelSource: 'dsh' | 'legacy' | null
  libraryOpen: boolean
  loadLlm: () => Promise<void>
  loadDsh: () => Promise<void>
  setDshStatus: (next: DshStatus, modelSource?: 'dsh' | 'legacy') => void
  setLibraryOpen: (v: boolean) => void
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
}

let toastSeq = 1
let saveTimer = 0
const pendingSubmissions = new Set<string>()
let booting: Promise<void> | null = null
let statusRequest = 0
let roundsRequest = 0
let dshRequest = 0
const initialTheme = document.documentElement.dataset.theme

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
const { draftRevision: savedRevision, ...savedDraft } = lsGet<Partial<Draft> & { draftRevision?: string }>(LS_KEYS.draft, {}) ?? {}
const initialRevision = savedRevision && /^[a-f0-9]{32}$/.test(savedRevision) ? savedRevision : requestId()
if (initialRevision !== savedRevision) lsSet(LS_KEYS.draft, { ...savedDraft, draftRevision: initialRevision })

export const useStore = create<Store>((set, get) => ({
  booted: false, bootError: '', statusError: '',
  cfg: null, status: null, storage: null,
  rounds: [], roundsRev: -1,
  logSeq: 0, logs: [],
  workspace: new URLSearchParams(location.search).has('workflow') ? 'workflow' : 'image',
  submitting: false,
  videoRefBusy: false,
  draft: { ...EMPTY_DRAFT, ...savedDraft },
  draftRevision: initialRevision,
  sheet: null, sheetArgs: {},
  viewing: null,
  galleryFilter: { kind: '', starred: false, q: '' },
  selected: [], selecting: false,
  promptHist: lsGet<string[]>(LS_KEYS.phist, []),
  toasts: [],
  theme: initialTheme === 'light' || initialTheme === 'dark' ? initialTheme : 'system',
  wfData: null, wfRun: null,
  llm: null,
  dsh: null,
  dshStatusError: '',
  modelSource: null,
  // 作品库默认收起，和旧版一致；展开状态按浏览器记住
  libraryOpen: lsGet<boolean>(LS_KEYS.libopen, false),
  loadLlm: async () => { try { set({ llm: await api.llm.get() }) } catch (e) { if (!(e instanceof ApiError && e.status === 401)) get().toast(e instanceof Error ? e.message : '加载改写模型失败', 'err') } },
  loadDsh: async () => {
    const request = ++dshRequest
    try {
      const next = await api.wf.dsh()
      if (request !== dshRequest) return
      const prev = get().dsh
      const changed = !!prev && (
        prev.connected !== next.connected
        || prev.default_model?.provider !== next.default_model?.provider
        || prev.default_model?.model !== next.default_model?.model
      )
      get().setDshStatus(next, changed ? 'dsh' : undefined)
    } catch (e) {
      if (request !== dshRequest) return
      set({ dshStatusError: e instanceof ApiError ? `读取失败（HTTP ${e.status}）` : '读取失败，请重试' })
    }
  },
  setDshStatus: (next, modelSource) => {
    ++dshRequest
    set({ dsh: next, dshStatusError: '', modelSource: modelSource ?? get().modelSource })
  },
  setLibraryOpen: v => { lsSet(LS_KEYS.libopen, v); set({ libraryOpen: v }) },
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
        set({ cfg, bootError: '' })
        await get().refresh()
        if (!get().status) return
        set({ booted: true, bootError: '' })
        const st = get().status
        if (st && st.gallery_rev !== get().roundsRev) void get().loadRounds()
        await Promise.allSettled([get().loadLlm(), get().loadDsh()])
      } catch (e) {
        set({ bootError: e instanceof Error ? e.message : '无法连接服务' })
      }
    })().finally(() => { booting = null })
    return booting
  },
  refresh: async () => {
    const request = ++statusRequest
    try {
      const st = await api.status(get().logSeq)
      if (request !== statusRequest) return
      const notifyError = shouldNotifyError(st, get().status)
      setClockSkew(st.server_time)
      const logs = st.logs.length ? [...get().logs, ...st.logs].slice(-600) : get().logs
      const patch: Partial<Store> = { status: st, logs, logSeq: st.log_seq }
      set({ ...patch, bootError: '', statusError: '' })
      const reconciled = reconcileRuntimeEndpoint(get().draft, st, get().cfg)
      if (reconciled) get().patchDraft(reconciled)
      if (st.gallery_rev !== get().roundsRev && get().cfg) void get().loadRounds()
      if (notifyError) get().toast(st.error, 'err')
    } catch (e) {
      if (request !== statusRequest || (e instanceof ApiError && e.status === 401)) return
      const message = e instanceof Error ? e.message : '无法读取工作台状态'
      set(get().status ? { statusError: message } : { bootError: message })
    }
  },
  loadRounds: async () => {
    const request = ++roundsRequest
    try {
      const r = await api.rounds()
      if (request !== roundsRequest) return
      set(s => {
        const idSet = new Set(r.rounds.map(item => item.id))
        const viewing = s.viewing && idSet.has(s.viewing) ? s.viewing : null
        const selected = s.selected.filter(id => idSet.has(id))
        return { rounds: r.rounds, roundsRev: r.rev, viewing, selected }
      })
    } catch { /* 轮询会重试 */ }
  },
  setWorkspace: w => set({ workspace: w }),
  patchDraft: (p, revision) => {
    const draft = { ...get().draft, ...p }
    if (p.useRef || p.chain) { draft.editMask = null; draft.maskId = null }
    if (Object.hasOwn(p, 'editMask') && !Object.hasOwn(p, 'maskId')) draft.maskId = null
    const draftRevision = revision ?? requestId()
    set({ draft, draftRevision })
    clearTimeout(saveTimer)
    const save = () => lsSet(LS_KEYS.draft, { ...draft, draftRevision })
    if (revision) save()
    else saveTimer = window.setTimeout(save, 300)
  },
  openSheet: (s, args = {}) => set({ sheet: s, sheetArgs: args }),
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
    const { draft, draftRevision, workspace, status, cfg, toast, promptHist } = store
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
      p.workflow = draft.workflow; p.num_frames = draft.frames; p.offload_mode = draft.offload; p.h3_precision = draft.precision || 'bf16'; p.auto_offload = draft.offload !== 'none'
      p.has_image = draft.workflow === 'fl2va' ? firstFrame
        : draft.workflow === 'ref2va' && !!refs?.first.set && (!videoTask || videoTask === 'motion' || draft.videoUseImages)
      p.has_last_image = draft.workflow === 'fl2va' && !!refs?.last.set
      if (videoTask && refs?.video) { p.video_task = videoTask; p.video_reference_id = refs.video.id }
    } else {
      p.engine = draft.engine; p.chain = draft.chain; p.has_image = draft.useRef && !draft.chain
      if (draft.editMask) { p.edit_mask = draft.editMask; p.has_image = true }
      if (draft.engine === 'comfyui') p.comfy = comfyPayload(draft)
      else { p.model = draft.model.trim(); p.custom_transformer_repo = draft.ggufRepo.trim(); p.custom_transformer_file = draft.ggufFile.trim() }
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
      const hist = [p.prompt, ...promptHist.filter(h => h !== p.prompt)].slice(0, 15)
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
    const d: Partial<Draft> = {
      width: p.width,
      height: p.height,
      steps: p.steps,
      cfg: p.cfg,
      gpu: p.gpu || get().draft.gpu,
      runtimeEndpoint: undefined,
      loras: p.loras ? p.loras.map(row => ({ ...row })) : [],
      editMask: null,
      maskId: null,
    }
    if (p.mode === 'video') {
      d.videoModel = canonicalVideoModelId(p.model || get().draft.videoModel || 'minimax-h3')
      d.workflow = p.workflow || 't2va'
      d.videoTask = p.video_task || 'images'
      d.frames = p.num_frames || 124
      d.offload = videoOffloadMode(p)
      d.precision = p.h3_precision || 'bf16'
      set({ workspace: 'video' })
    } else {
      d.engine = p.engine || 'diffusers'
      d.model = p.model || get().draft.model
      d.ggufRepo = ''
      d.ggufFile = ''
      if (d.engine === 'comfyui') Object.assign(d, comfyDraftFields(p.comfy))
      set({ workspace: 'image' })
    }
    get().patchDraft(d); get().toast(`已套用「${p.name}」`, 'ok')
  },
  loadWf: async () => {
    try {
      const wfData = await api.wf.list()
      set({ wfData })
    } catch (e) { get().toast(e instanceof Error ? e.message : '加载工作流失败', 'err') }
  },
  setWfRun: r => set({ wfRun: r }),
}))

export function selectPollInterval({ status }: Store) {
  if (isGrabbing(status)) return 750
  if (status && (status.current || status.queue.some(j => j.stage !== 'waiting_for_gpu') || status.phase === 'stopping' || status.workflow_active?.status === 'running')) return 1300
  return 5000
}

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

export function assistantComposerScope() {
  const stored = lsGet<string>(LS_KEYS.composerScope, '')
  if (/^cr_[a-f0-9]{32}$/.test(stored)) return stored
  const key = 'cr_' + requestId()
  lsSet(LS_KEYS.composerScope, key)
  return key
}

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
  const common = {
    revision: draftRevision,
    prompt: d.prompt.slice(0, lim?.prompt_max ?? 12000),
    idea: d.idea.slice(0, 600),
    negative: d.negative.slice(0, lim?.negative_max ?? 1200),
    width: clampInt(d.width, 1, 4096, EMPTY_DRAFT.width),
    height: clampInt(d.height, 1, 4096, EMPTY_DRAFT.height),
    steps: clampInt(d.steps, 1, 200, EMPTY_DRAFT.steps),
    count: clampInt(d.count, 1, lim?.count_max ?? 4, 1),
    cfg: clampFloat(d.cfg, 0, 100, EMPTY_DRAFT.cfg),
    seed: Number.isInteger(seed) && seed >= 0 && seed <= 2 ** 31 - 1 ? seed : -1,
    loras,
  }
  if (workspace === 'video') {
    const task = d.workflow === 'ref2va' ? d.videoTask : 'images'
    const videoRefId = task !== 'images' && refs?.video?.id && VIDEO_REF_ID_RE.test(refs.video.id) ? refs.video.id : undefined
    return {
      ...common, mode: 'video', model: (d.videoModel || 'minimax-h3').trim().slice(0, 160), workflow: d.workflow,
      num_frames: clampInt(d.frames, 1, 400, EMPTY_DRAFT.frames),
      offload_mode: d.offload, h3_precision: d.precision, video_task: task, video_reference_id: videoRefId,
      has_image: d.workflow === 'fl2va' ? d.useFirstFrame && !!refs?.first.set
        : d.workflow === 'ref2va' && !!refs?.first.set && (task === 'images' || task === 'motion' || d.videoUseImages),
      has_last_image: d.workflow === 'fl2va' && !!refs?.last.set,
    }
  }
  const ggufRepo = d.ggufRepo.trim().replace(/^\/+|\/+$/g, '')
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
    comfy,
    custom_transformer_repo: isRepositoryId(ggufRepo) ? ggufRepo : '',
    custom_transformer_file: d.ggufFile.trim().slice(0, 200),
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
  const { draft, patchDraft } = useStore.getState()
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
    if (typeof changes.model === 'string') patch.model = changes.model
    if (changes.engine) patch.engine = changes.engine
    if (changes.comfy) Object.assign(patch, comfyDraftFields({ ...comfyPayload(draft), ...Object.fromEntries(
      Object.entries(changes.comfy).filter(([, value]) => value != null),
    ) }))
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
