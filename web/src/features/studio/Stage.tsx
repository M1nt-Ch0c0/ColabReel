import { openRun } from '../workflow/workspace/workflowCommands'
import scene from '../../assets/shot.svg'
import { adjacentRound, galleryResults } from '../library/gallery'
import { ImportMedia } from '../library/ImportMedia'
import './stage.css'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { Brush, ChevronDown, ChevronLeft, ChevronRight, Copy, Crop, Download, Expand, Film, Frame, Images, PenLine, GitCompare, ImageIcon, RefreshCw, Scissors, Star, Trash2, Workflow, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { GENERATED_VIDEO_WORKFLOWS } from '../../api/generatedCatalog'
import { api, ApiError, media } from '../../api/client'
import { videoOffloadMode } from '../../api/types'
import type { EditMask, Job, Round, VideoWorkflow } from '../../api/types'
import { normalizeVideoModel } from '../../lib/hfLinks'
import { ago, clock, cx, now, ratio, rid } from '../../lib/util'
import { comfyDraftFields, useStore } from '../../store/store'
import { DEFAULT_VIDEO, alignVideoFrames, videoProfile } from '../../lib/videoProfile'
import { fade, instant } from '../../ui/motion'
import { roundHalfToEven } from '../../ui/NumericInput'
import { useConfirm, useTick } from '../../ui/Overlay'
import { ProgressiveImage } from '../../ui/ProgressiveImage'

export { alignVideoFrames }

const STAGES: [Job['stage'], string][] = [['provisioning', '申请实例'], ['uploading', '上传参数'], ['generating', '采样'], ['downloading', '回传']]
const EMPTY_QUEUE: Job[] = []
const VALID_VIDEO_WORKFLOWS = new Set<VideoWorkflow>(GENERATED_VIDEO_WORKFLOWS.map(w => w.id))
const prefetchedUrls = new Set<string>()
let reuseRequestSeq = 0

function prefetchImageUrl(url: string) {
  if (typeof Image === 'undefined' || prefetchedUrls.has(url)) return
  if (prefetchedUrls.size >= 64) {
    const first = prefetchedUrls.values().next().value
    if (first) prefetchedUrls.delete(first)
  }
  prefetchedUrls.add(url)
  const img = new Image()
  img.src = url
}

export function Stage() {
  const status = useStore(s => s.status)
  const rounds = useStore(s => s.rounds)
  const viewing = useStore(s => s.viewing)
  const setViewing = useStore(s => s.setViewing)
  const filter = useStore(s => s.galleryFilter)
  const job = status?.current
  const runningJobs = status?.running?.length ? status.running : (job ? [job] : [])
  const hasActiveClock = runningJobs.some(j => j.started_at)
  useTick(1000, hasActiveClock)

  const visible = useMemo(() => galleryResults(rounds, filter), [rounds, filter])
  const current = rounds.find(r => r.id === viewing)
  const bgJobs = current ? runningJobs : runningJobs.slice(1)
  const step = (d: number) => {
    const next = adjacentRound(visible, viewing, d)
    if (next) setViewing(next.id)
  }
  const width = useStore(s => s.draft.width)
  const height = useStore(s => s.draft.height)
  const size = current || job || { width, height }

  return (
    <section id="preview" tabIndex={-1} className="stage" aria-label="作品预览">
      <header className="stage-heading">
        <Frame size={16} /><h2>{current ? `作品 ${rid(current.id)}` : job ? '生成进度' : '画面预览'}</h2>
        <button className="stage-return mini-link" onClick={() => document.getElementById('studio-prompt')?.focus()}>返回提示词</button>
        <span className="grow" />
        {!!size.width && !!size.height && <span className="stage-size">{size.width} × {size.height}<span>{ratio(size.width, size.height)}</span></span>}
        {current && <button className="iconbtn sm" onClick={() => setViewing(null)} title="收起" aria-label="收起作品"><X size={15} /></button>}
      </header>
      <div className="stage-frame">
        <AnimatePresence mode="wait">
          {job && !current ? (
            <Progress key="progress" job={job} />
          ) : current ? (
            <Viewer key="viewer" round={current} visible={visible} onStep={step} hasNav={visible.some(r => r.id !== viewing)} />
          ) : (
            <EmptyStage key="empty" hasHistory={visible.length > 0} />
          )}
        </AnimatePresence>
      </div>
      {current && <ActionBar key={current.id} round={current} />}
      {bgJobs.length > 0 && (
        <section className="stage-bg-jobs" aria-label={current ? '后台运行中的任务' : '其他运行中的任务'}>
          {current && (
            <div className="stage-bg-head">
              <i className="dot busy" />
              <span>后台运行中的任务（非当前预览作品）</span>
            </div>
          )}
          {bgJobs.map(other => <div className="stage-progress" key={other.id}><Progress job={other} compact /></div>)}
        </section>
      )}
      <Queue />
      <FailedJobs />
      {!!rounds.length && <Filmstrip results={visible} filtered={!!(filter.q || filter.kind || filter.starred)} />}
    </section>
  )
}

function EmptyStage({ hasHistory }: { hasHistory: boolean }) {
  const reduce = useReducedMotion()
  const video = useStore(s => s.workspace === 'video')
  const focusPrompt = () => {
    const prompt = document.getElementById('studio-prompt')
    prompt?.focus({ preventScroll: true })
    prompt?.scrollIntoView({ block: 'center' })
  }
  return (
    <motion.div
      className="stage-empty"
      initial={reduce ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={reduce ? instant : fade}
    >
      <div className="sample-frame"><img src={scene} alt="" /></div>
      <h3>{video ? '构思下一个镜头' : '从一句描述开始'}</h3>
      <p>{hasHistory ? '选择下方作品继续编辑，或填写提示词生成新作品。' :
        video ? '描述场景和动作，也可以导入素材来续拍。' : '填写提示词生成图片，或导入素材进行编辑。'}</p>
      <div className="row">
        <button className="btn" onClick={focusPrompt}><PenLine size={14} />写提示词</button>
        <ImportMedia stage />
      </div>
    </motion.div>
  )
}

/** 限制同时挂载的缩略图数量，键盘导航时跟随选中的作品。 */
function Filmstrip({ results, filtered }: { results: Round[]; filtered: boolean }) {
  const viewing = useStore(s => s.viewing)
  const setViewing = useStore(s => s.setViewing)
  const setLibraryOpen = useStore(s => s.setLibraryOpen)
  const open = useStore(s => s.libraryOpen)
  const strip = useRef<HTMLDivElement>(null)
  const index = results.findIndex(r => r.id === viewing)
  const start = Math.max(0, Math.min(index - 12, results.length - 24))
  useEffect(() => {
    const rail = strip.current
    if (!rail) return
    const active = rail.querySelector<HTMLElement>('[aria-current="true"]')
    if (!active) { rail.scrollLeft = 0; return }
    const reveal = () => {
      const left = active.offsetLeft - rail.scrollLeft
      if (left < 0) rail.scrollLeft += left
      else if (left + active.offsetWidth > rail.clientWidth) rail.scrollLeft += left + active.offsetWidth - rail.clientWidth
    }
    reveal()
    const resize = new ResizeObserver(reveal)
    resize.observe(rail)
    return () => resize.disconnect()
  }, [viewing, index, start])
  return (
    <section className="filmstrip" aria-label="底片带">
      <div className="reel-heading">
        <Images size={15} />
        <h3>{filtered ? '筛选结果' : '最近作品'}</h3>
        <span className="dim">{results.length}</span>
        {filtered && <button className="mini-link" onClick={() => useStore.setState({ galleryFilter: { q: '', kind: '', starred: false } })}>清除筛选</button>}
        <span className="grow" />
        <button className="btn ghost sm" onClick={() => setLibraryOpen(!open)}>{open ? '收起作品库' : '打开作品库'}<ChevronRight size={14} /></button>
      </div>
      {!!results.length && <div className="reel-frames" ref={strip}>
        {results.slice(start, start + 24).map(r => (
          <button key={r.id} aria-current={r.id === viewing} onClick={() => setViewing(r.id)}
            title={r.prompt} aria-label={`预览${r.kind === 'video' ? '视频' : '图片'} ${rid(r.id)}`}
            draggable onDragStart={e => e.dataTransfer.setData('text/x-round', r.id)}>
            {r.has_thumb || (r.kind === 'image' && r.bytes <= 512 * 1024)
              ? <img loading="lazy" draggable={false} src={media.thumb(r)} alt="" />
              : <i>{r.kind === 'video' ? <Film size={18} /> : <ImageIcon size={18} />}</i>}
            <span>{r.kind === 'video' && <Film size={11} />}{rid(r.id)}</span>
            {r.starred && <Star size={12} fill="currentColor" />}
          </button>
        ))}
      </div>}
    </section>
  )
}

function Viewer({ round, visible, onStep, hasNav }: { round: Round; visible: Round[]; onStep: (d: number) => void; hasNav: boolean }) {
  const reduce = useReducedMotion()
  const open = useStore(s => s.openSheet)
  const sheet = useStore(s => s.sheet)
  const player = useRef<HTMLVideoElement>(null)
  const videoSuppressed = sheet === 'clip' || sheet === 'lightbox'
  useEffect(() => { if (videoSuppressed) player.current?.pause() }, [videoSuppressed, round.id])
  const src = media.round(round.id, round.mtime)
  const prefetchNeighbors = useCallback(() => {
    for (const dir of [-1, 1] as const) {
      const adj = adjacentRound(visible, round.id, dir)
      if (adj && adj.kind === 'image') prefetchImageUrl(media.round(adj.id, adj.mtime))
    }
  }, [visible, round.id])

  return (
    <motion.div
      className="viewer"
      initial={reduce ? false : { opacity: 0, scale: 0.985 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0 }}
      transition={reduce ? instant : fade}
    >
      {round.kind === 'video' ? (
        <video key={round.id} ref={player} src={src} controls autoPlay={!videoSuppressed} loop playsInline poster={round.has_thumb ? media.thumb(round) : undefined} />
      ) : (
        <ProgressiveImage
          src={src}
          thumbSrc={round.has_thumb ? media.thumb(round) : undefined}
          alt={round.prompt.slice(0, 80)}
          width={round.width}
          height={round.height}
          onLoad={prefetchNeighbors}
        />
      )}
      {hasNav && <>
        <button className="vnav l" onClick={() => onStep(-1)} aria-label="上一张"><ChevronLeft size={20} /></button>
        <button className="vnav r" onClick={() => onStep(1)} aria-label="下一张"><ChevronRight size={20} /></button>
      </>}
      <button className="vnav expand" onClick={() => open('lightbox', { id: round.id })} aria-label="全屏查看"><Expand size={15} /></button>
    </motion.div>
  )
}

function Progress({ job, compact }: { job: Job; compact?: boolean }) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const ask = useConfirm(s => s.ask)
  const [canceling, setCanceling] = useState(false)
  const pr = job.progress
  const pct = pr?.pct
  const idx = STAGES.findIndex(s => s[0] === job.stage)
  const isWorkflow = !!job.workflow_run_id
  const stageName = ([stage, label]: typeof STAGES[number]) => {
    if (job.held_only && stage === 'provisioning') return '连接实例'
    if (job.mode === 'video' && stage === 'generating') return '推理'
    return label
  }
  const cancel = async () => {
    if (canceling) return
    const ok = await ask(isWorkflow
      ? { title: '取消工作流任务？', body: '取消后会中断当前推理并同时终止所属工作流运行，已耗时进度无法恢复。', ok: '确认取消', danger: true }
      : { title: '取消当前生成任务？', body: '取消后会中断远端生成，当前进度无法恢复。', ok: '确认取消', danger: true })
    if (!ok) return
    setCanceling(true)
    try { await api.cancelJob(job.id); toast('已请求取消', 'ok') }
    catch (e) { toast(e instanceof Error ? e.message : '取消失败', 'err') }
    finally { setCanceling(false) }
  }
  const elapsed = job.started_at ? clock(now() - job.started_at) : ''
  return (
    <motion.div
      className={cx('progress', compact && 'compact')}
      initial={reduce ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={reduce ? instant : fade}
    >
      {!compact && <div className="progress-art"><span className="spinner lg" /></div>}
      <div className="progress-body">
        <div className="row between">
          {isWorkflow && <span className="tag run">工作流任务</span>}
          <b>{idx >= 0 ? stageName(STAGES[idx]) : job.stage}{pr?.label ? ` · ${pr.label}` : ''}{pr?.detail ? ` ${pr.detail}` : ''}</b>
          {job.runtime_endpoint && <span className="dim sess-endpoint">{job.gpu} · {job.runtime_endpoint}</span>}
          <span className="dim">{job.mode === 'video' ? `${videoProfile(job.model).label} ${job.workflow || ''}`.trim() : job.model} · {job.width}×{job.height} · seed {job.seed}</span>
          <span className="grow" />
          <span className="dim tabular">{elapsed && `已用 ${elapsed}`}{pr?.rate ? ` · ${pr.rate}` : ''}</span>
          {isWorkflow && (
            <button
              type="button"
              className="btn sm ghost"
              onClick={() => void openRun(job.workflow_run_id!, { stepId: job.workflow_step_id ?? undefined })}
            >
              <Workflow size={13} />
              前往工作流
            </button>
          )}
          {!(compact && isWorkflow) && (
            <button className="btn sm danger" disabled={canceling} onClick={() => void cancel()}><X size={13} />取消</button>
          )}
        </div>
        {job.prompt && <p className="progress-prompt" title={job.prompt}>{job.prompt}</p>}
        <div className={cx('bar', pct == null && 'indet')}><i style={{ width: pct == null ? undefined : `${pct}%` }} /></div>
        <div className="steps-line">{STAGES.map((s, i) => <span key={s[0]} className={cx(i < idx && 'done', i === idx && 'cur')}>{stageName(s)}</span>)}</div>
      </div>
    </motion.div>
  )
}

function Queue() {
  const q = useStore(s => s.status?.queue) || EMPTY_QUEUE
  const toast = useStore(s => s.toast)
  const refresh = useStore(s => s.refresh)
  const ask = useConfirm(s => s.ask)
  const [busy, setBusy] = useState(false)
  if (!q.length) return null
  const clearAll = async () => {
    if (busy) return
    const snapshotIds = q.map(j => j.id)
    if (q.some(j => j.workflow_run_id)) {
      const ok = await ask({ title: '清空排队队列？', body: '队列中包含工作流任务，清空后会同时终止对应工作流运行。', ok: '确认清空', danger: true })
      if (!ok) return
    }
    setBusy(true)
    try {
      for (const id of snapshotIds) {
        try {
          await api.unqueue(id)
        } catch (err) {
          if (!(err instanceof ApiError && err.status === 404)) throw err
        }
      }
      toast('队列已清空', 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '清空失败', 'err')
    } finally {
      await refresh()
      setBusy(false)
    }
  }
  const removeJob = async (job: Job) => {
    if (busy) return
    if (job.workflow_run_id) {
      const ok = await ask({ title: '移出工作流排队任务？', body: '移出后会同时终止所属工作流运行。', ok: '确认移出', danger: true })
      if (!ok) return
    }
    setBusy(true)
    try { await api.unqueue(job.id); await refresh() }
    catch (e) { toast(e instanceof Error ? e.message : '移除失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <div className="queue glass">
      <div className="row between"><b>排队中</b><span className="dim">{q.length} 个</span><span className="grow" /><button className="btn sm ghost" disabled={busy} onClick={() => void clearAll()}>清空队列</button></div>
      {q.map((j, i) => (
        <div className="qrow" key={j.id}>
          <span className="n">{i + 1}</span>{j.mode === 'video' ? <Film size={13} /> : <ImageIcon size={13} />}
          {j.workflow_run_id && <span className="tag run">工作流</span>}
          <span className="q-prompt">{j.prompt}</span>
          <span className="dim">{j.stage === 'waiting_for_gpu' ? '等待算力' : `${j.width}×${j.height} · seed ${j.seed}`}</span>
          <button className="iconbtn sm" title="移出队列" disabled={busy} onClick={() => void removeJob(j)}><X size={13} /></button>
        </div>
      ))}
    </div>
  )
}

function ActionBar({ round }: { round: Round }) {
  const toast = useStore(s => s.toast)
  const open = useStore(s => s.openSheet)
  const patch = useStore(s => s.patchDraft)
  const setWs = useStore(s => s.setWorkspace)
  const setViewing = useStore(s => s.setViewing)
  const ask = useConfirm(s => s.ask)
  const loadRounds = useStore(s => s.loadRounds)
  const setVideoRef = useStore(s => s.setVideoRef)
  const videoRefBusy = useStore(s => s.videoRefBusy)
  const [busy, setBusy] = useState(false)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  const star = async () => {
    if (busy) return
    setBusy(true)
    try { await api.star([round.id], !round.starred); await loadRounds(); toast(round.starred ? '已取消收藏' : '已收藏', 'ok') }
    catch (e) { toast(e instanceof Error ? e.message : '操作失败', 'err') }
    finally { setBusy(false) }
  }
  const del = async () => {
    if (busy) return
    const ok = await ask({ title: `删除作品 ${rid(round.id)}？`, body: '会移入回收站，7 天内可以恢复。', ok: '删除', danger: true })
    if (!ok) return
    setBusy(true)
    try {
      const r = await api.deleteRounds([round.id])
      setViewing(null); await loadRounds()
      toast('已删除', 'ok', {
        label: '撤销',
        fn: async () => {
          try { await api.restore(r.deleted); await loadRounds() }
          catch (err) { useStore.getState().toast(err instanceof Error ? err.message : '恢复失败', 'err') }
        },
      })
    } catch (e) { toast(e instanceof Error ? e.message : '删除失败', 'err') }
    finally { setBusy(false) }
  }
  const reuse = async () => {
    if (busy) return
    const m = round
    const requestSeq = ++reuseRequestSeq
    const start = useStore.getState()
    const startDraftRevision = start.draftRevision
    const startWorkspace = start.workspace
    const startViewing = start.viewing
    const startDirtyNumeric = typeof document !== 'undefined'
      ? document.querySelector<HTMLInputElement>('[data-numeric-dirty="true"]')
      : null
    const startDirtyValue = startDirtyNumeric?.value ?? null
    const isReuseCurrent = () => {
      if (!mountedRef.current || requestSeq !== reuseRequestSeq) return false
      const current = useStore.getState()
      if (current.draftRevision !== startDraftRevision) return false
      if (current.workspace !== startWorkspace) return false
      if (current.viewing !== startViewing || current.viewing !== m.id) return false
      const currentDirtyNumeric = typeof document !== 'undefined'
        ? document.querySelector<HTMLInputElement>('[data-numeric-dirty="true"]')
        : null
      if (currentDirtyNumeric && (currentDirtyNumeric !== startDirtyNumeric || currentDirtyNumeric.value !== startDirtyValue)) {
        return false
      }
      return true
    }
    setBusy(true)
    try {
      let mask: EditMask | null = null
      let width = m.width || 768, height = m.height || 1152
      if (m.edit_source_id) {
        try {
          const record = await api.roundMeta(m.id)
          if (!isReuseCurrent()) return
          mask = record.meta.edit_mask as EditMask
          if (!mask || !useStore.getState().rounds.some(r => r.id === mask!.source_id)) throw new Error('局部改图的原图已移除，请从回收站恢复后再复用')
          width = Number(record.meta.sampling_width) || width
          height = Number(record.meta.sampling_height) || height
        } catch (e) {
          if (!isReuseCurrent()) return
          toast(e instanceof Error ? e.message : '选区读取失败', 'err')
          return
        }
      }
      if (!isReuseCurrent()) return
      const cfg = useStore.getState().cfg
      const comfy = m.kind === 'image' && m.engine === 'comfyui' ? comfyDraftFields(m.comfy) : null
      const videoModelRes = m.kind === 'video' && m.model
        ? normalizeVideoModel(m.model, cfg?.video_models?.length ? { builtinIds: cfg.video_models.map(item => item.id) } : undefined)
        : null
      const reusedVideoModel = videoModelRes?.ok ? videoModelRes.value : DEFAULT_VIDEO.id
      const validWorkflows = new Set<string>(cfg?.video_workflows?.map(w => w.id) ?? [...VALID_VIDEO_WORKFLOWS])
      const reusedWorkflow: VideoWorkflow = m.workflow && validWorkflows.has(m.workflow)
        ? (m.workflow as VideoWorkflow)
        : 't2va'
      if (m.kind === 'video') setWs('video'); else setWs('image')
      patch({
        runtimeEndpoint: undefined,
        editMask: mask,
        maskId: null,
        ...(mask ? { useRef: false, chain: false } : {}),
        prompt: m.prompt,
        negative: m.negative || '',
        width,
        height,
        steps: m.steps || (m.kind === 'video' ? (cfg?.defaults.video.steps ?? 30) : (cfg?.defaults.image.steps ?? 35)),
        cfg: m.cfg || (m.kind === 'video' ? (cfg?.defaults.video.cfg ?? 5) : (cfg?.defaults.image.cfg ?? 5)),
        seed: m.seed != null ? String(m.seed) : '-1',
        gpu: m.gpu || cfg?.defaults.gpu || 'A100',
        ...(m.kind === 'video'
          ? {
              workflow: reusedWorkflow,
              videoModel: reusedVideoModel,
              videoTask: m.video_task || 'images',
              videoUseImages: !!m.has_image,
              useFirstFrame: m.has_image !== false,
              frames: m.num_frames || videoProfile(reusedVideoModel, cfg?.video_models).defaultFrames,
              offload: videoOffloadMode(m),
              precision: m.h3_precision || 'bf16',
            }
          : comfy
            ? { engine: 'comfyui', ggufRepo: '', ggufFile: '', ...comfy }
            : {
                engine: 'diffusers',
                model: m.model || cfg?.defaults.image.model || 'qwen-2.1-bf16',
                ggufRepo: m.custom_transformer_repo || '',
                ggufFile: m.custom_transformer_file || '',
              }),
        loras: m.loras ? m.loras.map(row => ({ ...row })) : [],
      })
      if (comfy && (!comfy.comfyDiff || !comfy.comfyTe || !comfy.comfyVae)) {
        toast('已填回可用参数，请补齐历史记录中缺少的模型链接', 'err')
      } else toast(`已填回 ${rid(round.id)} 的参数`, 'ok')
    } finally {
      if (mountedRef.current) setBusy(false)
    }
  }
  const asRef = async (slot: 'first' | 'last', opts?: { prepend?: boolean }) => {
    if (busy) return false
    setBusy(true)
    try {
      const r = await api.useRound(round.id, slot, opts ?? false)
      const st = useStore.getState().status; if (st) useStore.setState({ status: { ...st, references: r.references } })
      if (slot === 'first') patch({ useRef: true, chain: false, editMask: null, maskId: null, useFirstFrame: true })
      else { setWs('video'); patch({ workflow: 'fl2va' }) }
      if (!opts?.prepend) toast(slot === 'last' ? '已设为尾帧' : '已设为参考图', 'ok')
      return true
    } catch (e) { toast(e instanceof Error ? e.message : '设置失败', 'err'); return false }
    finally { setBusy(false) }
  }
  const toVideo = async () => {
    if (await asRef('first', { prepend: true })) {
      setWs('video')
      patch({ workflow: 'fl2va', useFirstFrame: true })
      toast('已设为首帧并保留其余参考图', 'ok')
    }
  }
  const editVideo = async (videoTask: 'edit' | 'continue') => {
    if (!await setVideoRef(round.id)) return
    setWs('video')
    const lim = useStore.getState().cfg?.limits
    const sizeMin = lim?.size_min ?? 512
    const sizeMax = lim?.size_max ?? 1536
    const sizeStep = lim?.size_step ?? 64
    const state = useStore.getState()
    const timing = videoProfile(state.draft.videoModel, state.cfg?.video_models).alignment
    const w = round.width || 1280, h = round.height || 768
    const scale = Math.min(sizeMax / Math.max(w, h), Math.max(1, sizeMin / Math.min(w, h)))
    const fit = (n: number) => Math.max(sizeMin, Math.min(sizeMax, roundHalfToEven(n * scale / sizeStep) * sizeStep))
    const rawFrames = round.num_frames
      ? alignVideoFrames(round.num_frames, timing.min, timing.max, timing)
      : (round.media_duration_s ? alignVideoFrames(round.media_duration_s * timing.fps, timing.min, timing.max, timing) : 0)
    patch({
      workflow: 'ref2va',
      videoTask,
      videoUseImages: false,
      width: fit(w),
      height: fit(h),
      ...(videoTask === 'edit' && rawFrames ? { frames: rawFrames } : {}),
    })
    toast(`已选 ${rid(round.id)}，请填写${videoTask === 'edit' ? '要修改的内容' : '下一段的动作'}`, 'ok')
  }
  const copy = async () => { try { await navigator.clipboard.writeText(round.prompt); toast('提示词已复制', 'ok') } catch { toast('复制失败', 'err') } }

  return (
    <div className="actionbar">
      <div className="ab-actions">
        <button className={cx('btn sm', round.starred && 'starred')} disabled={busy} onClick={() => void star()} title="收藏 (S)"><Star size={14} />{round.starred ? '已收藏' : '收藏'}</button>
        {round.kind === 'image' && <button className="btn sm" disabled={busy} onClick={() => void asRef('first')}><ImageIcon size={14} />设为参考</button>}
        {round.kind === 'image' && <button className="btn sm" onClick={() => open('mask', { id: round.id })}><Brush size={14} />局部改图</button>}
        {round.kind === 'image' && <button className="btn sm" onClick={() => open('crop', { id: round.id })}><Crop size={14} />裁图</button>}
        {round.kind === 'image' && <button className="btn sm" disabled={busy} onClick={() => void asRef('last')}><Film size={14} />设为尾帧</button>}
        {round.kind === 'image' && <button className="btn sm" disabled={busy} onClick={() => void toVideo()}><ClapperIcon />做成视频</button>}
        {round.kind === 'video' && <>
          <button className="btn sm" disabled={videoRefBusy} onClick={() => void editVideo('edit')}><Film size={14} />翻修视频</button>
          <button className="btn sm" disabled={videoRefBusy} onClick={() => void editVideo('continue')}><ChevronRight size={14} />续拍下一段</button>
          <button className="btn sm" onClick={() => open('clip', { id: round.id })}><Scissors size={14} />取帧与裁段</button>
        </>}
        {round.kind === 'image' && <button className="btn sm" onClick={() => open('compare', { id: round.id })}><GitCompare size={14} />对比</button>}
        {round.workflow !== 'stitch' && !['import', 'frame', 'clip', 'crop'].includes(round.media_operation || '') && <button className="btn sm" disabled={busy} onClick={() => void reuse()}><RefreshCw size={14} />复用参数</button>}
        <a className="btn sm" href={media.download(round.id)} download><Download size={14} />下载</a>
        <button className="btn sm danger" disabled={busy} onClick={() => void del()}><Trash2 size={14} />删除</button>
      </div>
      <details className="ab-info">
        <summary><ChevronDown size={14} />作品信息<span>{round.model}</span><span>{ago(round.created_at)}</span></summary>
        <div className="ab-prompt"><button className="iconbtn sm" onClick={() => void copy()} title="复制提示词"><Copy size={13} /></button><span>{round.prompt}</span></div>
        <div className="ab-tags">
          {round.seed != null && <span className="tag">seed {round.seed}</span>}
          {round.steps != null && <span className="tag">{round.steps} 步</span>}
          {round.cfg != null && <span className="tag">CFG {round.cfg}</span>}
          {round.gpu && <span className="tag">{round.gpu}</span>}
          {round.workflow && <span className="tag">{round.workflow}</span>}
          {round.num_frames != null && <span className="tag">{round.num_frames} 帧</span>}
          {round.media_duration_s != null && <span className="tag">片长 {+round.media_duration_s.toFixed(2)} 秒</span>}
          {round.duration_s != null && round.workflow !== 'stitch' && <span className="tag">生成用时 {round.duration_s} 秒</span>}
          {round.source_rounds?.map(id => <span key={id} className="tag">来源 {rid(id)}</span>)}
          {(round.loras || []).map((l, i) => <span className="tag" key={i}>{l.repo_id.split('/').pop()} ×{l.scale}</span>)}
        </div>
      </details>
    </div>
  )
}
function ClapperIcon() { return <Film size={14} /> }

function FailedJobs() {
  const history = useStore(s => s.status?.history) || EMPTY_QUEUE
  const failed = history.filter(j => j.retryable)
  if (!failed.length) return null
  return (
    <section className="queue glass">
      <b>可重试的任务</b>
      {failed.map(job => <FailedJobRow key={job.id} job={job} />)}
    </section>
  )
}

function FailedJobRow({ job }: { job: Job }) {
  const [pending, setPending] = useState<'retry' | 'delete' | null>(null)
  const ask = useConfirm(s => s.ask)
  const act = async (action: 'retry' | 'delete') => {
    if (pending) return
    const deleting = action === 'delete'
    if (!deleting && job.outcome_unknown && !await ask({
      title: '要重新生成这项任务吗？',
      body: '上次生成的结果尚未确认，重试可能重复使用算力。请先检查作品库和任务记录。',
      ok: '重新生成', danger: true,
    })) return
    if (deleting) {
      const confirmed = await ask({
        title: '删除这条失败任务？', body: '任务记录和重试用的素材快照会一起删除。', ok: '删除', danger: true,
      })
      if (!confirmed) return
    }
    setPending(action)
    const { toast, refresh } = useStore.getState()
    try {
      if (deleting) await api.deleteFailedJob(job.id)
      else await api.retry(job.id)
      toast(deleting ? '已删除任务' : '已按原参数和素材重新排队', 'ok')
    } catch (e) {
      toast(e instanceof Error ? e.message : '操作失败', 'err')
    } finally {
      await refresh()
      setPending(null)
    }
  }
  return (
    <div className="qrow failed-job">
      <span>{job.prompt}</span>
      {job.error && <small>{job.error}</small>}
      <div className="row wrap">
        <button className="btn sm" disabled={!!pending} onClick={() => void act('retry')}>
          <RefreshCw size={13} />{pending === 'retry' ? '提交中' : '重试'}
        </button>
        <button className="btn sm danger" disabled={!!pending} onClick={() => void act('delete')}>
          <Trash2 size={13} />{pending === 'delete' ? '删除中' : '删除'}
        </button>
      </div>
    </div>
  )
}
