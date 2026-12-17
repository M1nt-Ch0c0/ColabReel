// 创作台左侧：参数全部在这里，生成按钮钉在底部。
import { AnimatePresence, motion, useIsPresent, useReducedMotion } from 'motion/react'
import { useCallback, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import {
  Braces, Captions, Clapperboard, Cpu, Dices, Eye, Film, Frame, History, ImagePlus, Images, Layers,
  Lock, Minus, Plus, RefreshCw, Save, SlidersHorizontal, Sparkles, Trash2, Wand2, X,
} from 'lucide-react'
import { api, media } from '../../api/client'
import type { ComfyPreset, LlmKind, StudioPreset } from '../../api/types'
import { cx, mp, ratio, rid } from '../../lib/util'
import { dedupeImageModelOptions, describeDiffusersModel, DIFFUSERS_MODEL_GUIDE, DIFFUSERS_MODEL_PLACEHOLDER, supportsGgufModel } from '../../lib/modelHint'
import { assistantComposerScope, comfyDraftFields, comfyPayload, isGrabbing, needsGpuGrab, useStore } from '../../store/store'
import { instant, quick } from '../../ui/motion'
import { roundHalfToEven } from '../../ui/NumericInput'
import { Field, Seg, Slider, Toggle } from '../../ui/Overlay'
import { ResizeHandle } from '../../ui/ResizeHandle'
import { HeldSession } from '../../ui/HeldSession'
import { ComfyFields } from '../../ui/ComfyFields'
import { SizePresets, FramePresets, SamplingFields, VideoModes } from '../../ui/GenerationFields'
import { NamePrompt } from '../../ui/NamePrompt'
import { AutoOffloadBadge, OffloadField } from '../../ui/OffloadField'
import { LoraField } from '../../ui/LoraField'
import { useDismissiblePopover } from '../../ui/useDismissiblePopover'
import type { Draft } from '../../store/store'
import { WorkflowAgent } from '../workflow/WorkflowAgent'
import { AGENT_COPY as C } from '../workflow/agentCopy'
import '../workflow/workbench.css'
import './composer.css'

const REF_TASKS: [Draft['videoTask'], string][] = [
  ['images', '参考图'], ['edit', '翻修原片'], ['continue', '续拍下一段'], ['motion', '白模 + 人设'],
]

function PopoverPanel({ className, contentRef, children }: {
  className: string
  contentRef: RefObject<HTMLDivElement | null>
  children: ReactNode
}) {
  const reduce = useReducedMotion()
  const present = useIsPresent()
  return (
    <motion.div
      ref={contentRef}
      className={className}
      inert={!present}
      style={{ pointerEvents: present ? undefined : 'none' }}
      initial={reduce ? false : { opacity: 0, y: 4, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, y: 4, scale: 0.98 }}
      transition={reduce ? instant : quick}
    >
      {children}
    </motion.div>
  )
}

function ComposerAssistant({ workspace, scope }: { workspace: 'image' | 'video'; scope: string }) {
  const open = useStore(s => s.assistantOpen)
  const setOpen = useStore(s => s.setAssistantOpen)
  const locked = useStore(s => !!s.sheet)
  const label = C.agent.workspace[workspace]
  return <WorkflowAgent binding={{
    editor: { topic: '', workflow: { id: '', name: label, description: '', steps: [] } },
    workspace, composerScope: scope, locked,
    apply: async next => next,
    openRun: async id => {
      try {
        const { run } = await api.wf.run(id)
        useStore.getState().setWfRun(run)
        useStore.getState().setWorkspace('workflow')
      } catch (e) {
        useStore.getState().toast(e instanceof Error ? e.message : '打开工作流失败', 'err')
      }
    },
    run: () => {},
  }} selected="" clearSelection={() => {}} open={open} setOpen={setOpen} />
}

export function Composer() {
  const [scope] = useState(assistantComposerScope)
  const ws = useStore(s => s.workspace)
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)
  const status = useStore(s => s.status)
  const submitting = useStore(s => s.submitting)
  const gen = useStore(s => s.generate)
  const toast = useStore(s => s.toast)
  const open = useStore(s => s.openSheet)
  const video = ws === 'video'
  const mask = !video && draft.editMask
  const videoTask = video && draft.workflow === 'ref2va' && draft.videoTask !== 'images' ? draft.videoTask : undefined
  const optionalImages = videoTask === 'edit' || videoTask === 'continue'
  const useImages = !optionalImages || draft.videoUseImages
  const lim = cfg?.limits
  const [rewriting, setRewriting] = useState(false)
  const [savingPreset, setSavingPreset] = useState(false)
  const [presetBusy, setPresetBusy] = useState(false)
  const [histOpen, setHistOpen] = useState(false)
  const [loraBlocked, setLoraBlocked] = useState(false)
  const hist = useStore(s => s.promptHist)
  const paneRef = useRef<HTMLDivElement>(null)
  const promptRef = useRef<HTMLTextAreaElement>(null)
  const histBtnRef = useRef<HTMLButtonElement>(null)
  const histPopRef = useRef<HTMLDivElement>(null)
  const modelRef = useRef<HTMLElement>(null)
  const frameRef = useRef<HTMLElement>(null)
  const closeHist = useCallback(() => setHistOpen(false), [])
  useDismissiblePopover(histOpen, closeHist, { triggerRef: histBtnRef, contentRef: histPopRef })

  const videoModelLabel = cfg?.video_models?.find(m => m.id === draft.videoModel)?.label || draft.videoModel || 'MiniMax-H3'
  const model = video ? videoModelLabel : draft.engine === 'comfyui' ? draft.comfyTemplate :
    cfg?.image_models.find(m => m.id === draft.model)?.label || draft.model || '选择模型'
  const promptLimit = lim?.prompt_max ?? 12000

  // 窄屏由整个工作区滚动；切换创作模式后让首屏回到本次输入。
  useLayoutEffect(() => {
    if (ws === 'workflow') return
    paneRef.current?.scrollTo(0, 0)
    paneRef.current?.closest('.workspace')?.scrollTo(0, 0)
  }, [ws])

  const addVariant = () => {
    const example = '{日落|雨夜|清晨}'
    if (draft.prompt.length + example.length > promptLimit) {
      toast('提示词太长，请删减后再添加变体', 'err')
      return
    }
    const prompt = draft.prompt + example
    patch({ prompt })
    promptRef.current?.focus()
    requestAnimationFrame(() => {
      const editor = promptRef.current
      if (editor?.value === prompt && editor === document.activeElement) {
        editor.setSelectionRange(draft.prompt.length + 1, prompt.length - 1)
      }
    })
  }

  const busy = !!status?.current
  const grabbing = isGrabbing(status)
  const prestart = needsGpuGrab({ status, cfg })
  const submitLabel = prestart ? (grabbing ? '预提交' : '预提交并抢卡') : busy ? '加入队列' : '开始生成'

  const rewrite = async () => {
    if (rewriting) return
    if (!draft.idea.trim()) { toast('先写一句想法', 'err'); return }
    setRewriting(true)
    try {
      const refs = status?.references
      const keyframes = video && draft.workflow === 'fl2va'
      const hasFirst = draft.useFirstFrame && !!refs?.first.set
      const editing = !video && (!!mask || draft.useRef || draft.chain)
      if (useStore.getState().modelSource !== 'legacy') {
        await useStore.getState().loadDsh()
      }
      const state = useStore.getState()
      const dsh = state.dsh
      const dshReady = !!(dsh?.routable && dsh.default_model?.provider && dsh.default_model?.model)
      const useLegacy = (state.modelSource === 'legacy' || !dshReady) && !!state.llm?.active
      const active = useLegacy ? state.llm?.active : undefined
      const r = await api.rewrite({
        composer_scope: scope,
        provider_id: active?.provider_id, model: active?.model,
        text: draft.idea.trim(), mode: video ? 'video' : 'image', workflow: draft.workflow, num_frames: draft.frames,
        video_task: videoTask,
        edit_source_id: mask ? mask.source_id : undefined,
        editing, chain: !video && draft.chain, has_image: keyframes ? hasFirst : undefined,
        has_last_image: keyframes && !!refs?.last.set,
        ref_count: keyframes ? Number(hasFirst) + Number(!!refs?.last.set)
          : video ? (draft.workflow === 't2va' || !useImages ? 0 : (refs?.items.length || 0)) : (editing ? (draft.chain || mask ? 1 : (refs?.items.length || 0)) : 0),
      })
      const current = useStore.getState()
      if (current.workspace === ws && current.draft.prompt === draft.prompt && current.draft.idea === draft.idea) {
        patch({ prompt: r.prompt }); toast('已写入提示词', 'ok')
      } else toast('改写已保存在助手对话中', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '改写失败', 'err') }
    finally { setRewriting(false) }
  }

  const savePreset = async (name: string) => {
    if (presetBusy) return
    setPresetBusy(true)
    try {
      const r = await api.presets.save({
        name, mode: video ? 'video' : 'image', gpu: draft.gpu, width: draft.width, height: draft.height,
        steps: draft.steps, cfg: draft.cfg, loras: draft.loras.filter(l => l.repo_id),
        ...(video ? { model: draft.videoModel || 'minimax-h3', workflow: draft.workflow, video_task: videoTask, num_frames: draft.frames, offload_mode: draft.offload, h3_precision: draft.precision } : draft.engine === 'comfyui' ? {
          engine: draft.engine, comfy: comfyPayload(draft),
        } : { engine: draft.engine, model: draft.model }),
      })
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, studio_presets: r.custom } })
      toast(`已保存预设「${name}」`, 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    finally {
      setPresetBusy(false)
      setSavingPreset(false)
    }
  }

  return (
    <aside className="composer" aria-label={video ? '视频创作' : '图像创作'}>
      <div className="composer-scroll" ref={paneRef}>
        <PresetBar video={video} onSave={() => setSavingPreset(true)} />

        {video && <VideoMode ref={modelRef} />}

        <section className="block prompt-block">
          <div className="block-h">
            <h2><Captions size={16} /><label htmlFor="studio-prompt">提示词</label></h2>
            <button ref={histBtnRef} type="button" className="prompt-tool" aria-expanded={histOpen} onClick={() => setHistOpen(v => !v)}>
              <History size={14} />历史
            </button>
          </div>
          <AnimatePresence>
            {histOpen && (
              <PopoverPanel key="hist-pop" className="hist-pop" contentRef={histPopRef}>
                {hist.length ? hist.map((h, i) => <button key={i} type="button" title={h} onClick={() => {
                  patch({ prompt: h }); setHistOpen(false); promptRef.current?.focus()
                }}>{h.slice(0, 90)}</button>) : <span className="dim">提交生成后，最近用过的提示词会出现在这里。</span>}
              </PopoverPanel>
            )}
          </AnimatePresence>
          <div className="prompt-editor">
            <textarea ref={promptRef} id="studio-prompt" rows={4} value={draft.prompt}
              placeholder={video ? '写中文或英文提示词，描述动作、运镜和声音…' : '写中文或英文提示词，描述主体、环境和光线…'}
              maxLength={promptLimit} onChange={e => patch({ prompt: e.target.value })} />
            <div className="row between">
              <button type="button" className="prompt-tool" onClick={addVariant} title="插入一组备选词，每次按种子随机选用一个">
                <Braces size={14} />插入变体
              </button>
              <span className="counter">{draft.prompt.length} / {promptLimit}</span>
            </div>
          </div>
          <details className="neg">
            <summary>负面提示词</summary>
            <textarea rows={3} aria-label="负面提示词" value={draft.negative} maxLength={lim?.negative_max}
              placeholder="填写想避开的内容" onChange={e => patch({ negative: e.target.value })} />
          </details>
          <div className="idea-editor">
            <textarea rows={2} aria-label="一句话想法" value={draft.idea} placeholder="写下想法，让助手扩写成提示词…"
              onChange={e => patch({ idea: e.target.value })} />
            <div className="rewrite-row">
              <ModelPicker />
              <button className="btn sm rewrite" onClick={() => void rewrite()} disabled={rewriting}>{rewriting ? <span className="spinner" /> : <Wand2 size={14} />}{rewriting ? '改写中' : 'AI 改写为提示词'}</button>
            </div>
          </div>
        </section>

        {videoTask && <VideoRefBoard />}
        {(!video || draft.workflow !== 't2va') && <section className="block">
          {optionalImages ? <Toggle on={draft.videoUseImages} onChange={v => patch({ videoUseImages: v })}>附加参考图</Toggle>
            : <h2><Images size={16} />{mask ? '局部改图' : video && draft.workflow === 'fl2va' ? '首帧与尾帧' : videoTask === 'motion' ? '人设图' : '参考图'}</h2>}
          {useImages && <RefBoard video={video} />}
        </section>}

        {!video && <section className="block engine-block" ref={modelRef} tabIndex={-1}>
          <h2><Layers size={16} />引擎与模型</h2>
          <ImageEngine />
        </section>}

        <section className="block" ref={frameRef} tabIndex={-1}>
          <div className="block-h"><h2><Frame size={16} />{mask ? '采样' : '画幅与采样'}</h2>{!mask && <span className="mp-badge">{mp(draft.width, draft.height)} MP · {ratio(draft.width, draft.height)}</span>}</div>
          {!mask && <>
          <SizePresets video={video} width={draft.width} height={draft.height} change={(width, height) => patch({ width, height })} />
          <div className="wh">
            <span>宽</span><Slider label="宽度" min={lim?.size_min ?? 512} max={lim?.size_max ?? 1536} step={lim?.size_step ?? 64} value={draft.width} onChange={v => patch({ width: v })} />
            <span>高</span><Slider label="高度" min={lim?.size_min ?? 512} max={lim?.size_max ?? 1536} step={lim?.size_step ?? 64} value={draft.height} onChange={v => patch({ height: v })} />
          </div>
          <div className="row between wrap">
            <span className="help">推荐 {video ? '0.98' : '1.05'} MP</span>
            <span className="row">
              <button className="btn sm ghost" onClick={() => patch({ width: draft.height, height: draft.width })}>交换宽高</button>
              <button className="btn sm" title="保持当前比例，把总像素对齐到推荐值" onClick={() => {
                const area = video ? 1280 * 768 : 1024 * 1024
                const lo = lim?.size_min ?? 512, hi = lim?.size_max ?? 1536, st = lim?.size_step ?? 64
                const fit = (v: number) => Math.min(hi, Math.max(lo, roundHalfToEven(v / st) * st))
                const r = draft.width / draft.height
                const w = fit(Math.sqrt(area * r)), h = fit(Math.sqrt(area / r))
                patch({ width: w, height: h }); toast(`已按当前比例调整为 ${w}×${h}`, 'ok')
              }}>最佳像素</button>
            </span>
          </div>
          </>}
          <SamplingFields video={video} steps={draft.steps} cfg={draft.cfg} limits={lim} change={patch} />
          <Field label="种子" hint={String(draft.seed ?? '').trim() === '-1' || !String(draft.seed ?? '').trim() ? '每次随机' : undefined}>
            <div className="row">
              <input type="number" value={draft.seed} aria-label="种子" placeholder="-1 随机" onChange={e => patch({ seed: e.target.value })} />
              <button className="iconbtn" title="随机选一个种子并固定" onClick={() => patch({ seed: String(Math.floor(Math.random() * 9_000_000)) })}><Dices size={15} /></button>
              <button className="iconbtn" title="沿用最新作品的种子" onClick={() => { const s = useStore.getState().rounds[0]?.seed; if (s != null) patch({ seed: String(s) }); else toast('还没有作品', 'err') }}><Lock size={15} /></button>
              <button className="iconbtn" title="恢复为随机" onClick={() => patch({ seed: '-1' })}><RefreshCw size={15} /></button>
            </div>
          </Field>
          {video && <OffloadField kind="video" mode={draft.offload} precision={draft.precision || 'bf16'}
            onChange={precision => patch({ offload: 'auto', precision })} />}
        </section>

        <LoraField target={{ mode: video ? 'video' : 'image', model: video ? (draft.videoModel || 'minimax-h3') : draft.model, engine: draft.engine, comfy: comfyPayload(draft) }}
          value={draft.loras} onChange={loras => patch({ loras })} onBlockedChange={setLoraBlocked} />

        <section className="block">
          <div className="block-h"><h2><Cpu size={16} />算力</h2><button className="btn sm ghost" onClick={() => open('settings', { focus: 'compute' })}>{grabbing ? '查看进度' : '抢卡'}</button></div>
          <GpuPicker />
        </section>

        {(video || draft.engine !== 'comfyui') && <AutoOffloadBadge />}
      </div>

      <footer className="go-bar">
        <div className="draft-links">
          <button title="编辑提示词" aria-label="编辑提示词" onClick={() => promptRef.current?.focus()}><Captions size={15} /></button>
          <button className="draft-model" title={model} onClick={() => modelRef.current?.focus()}>
            {video ? <Clapperboard size={13} /> : <Layers size={13} />}<span>{model}</span>
          </button>
          <button title="调整画幅与采样" onClick={() => frameRef.current?.focus()}>
            <SlidersHorizontal size={13} />{mask ? '原图尺寸' : draft.width + ' × ' + draft.height}
            <span>{draft.steps} 步</span>
          </button>
        </div>
        <div className="row">
          <div className="stepper" role="group" aria-label="生成数量" title="批量生成时，种子依次加 1">
            <button aria-label="减少生成数量" onClick={() => patch({ count: Math.max(1, draft.count - 1) })} disabled={draft.count <= 1}><Minus size={14} /></button>
            <span aria-live="polite">{draft.count}{video ? ' 段' : ' 张'}</span>
            <button aria-label="增加生成数量" onClick={() => patch({ count: Math.min(lim?.count_max ?? 4, draft.count + 1) })} disabled={draft.count >= (lim?.count_max ?? 4)}><Plus size={14} /></button>
          </div>
          <button className="btn preview-jump" onClick={() => {
            const stage = document.getElementById('preview')
            stage?.focus({ preventScroll: true })
            stage?.scrollIntoView({ block: 'start' })
          }}><Eye size={16} />预览</button>
          <button className="btn primary go" title="⌘ / Ctrl + Enter" aria-keyshortcuts="Meta+Enter Control+Enter"
            onClick={() => void gen()} disabled={loraBlocked || submitting || status?.phase === 'stopping'}><Sparkles size={16} />{submitLabel}</button>
        </div>
      </footer>
      {savingPreset && <NamePrompt title="保存为预设" placeholder="例如：人像 2:3 精细" onClose={() => setSavingPreset(false)} onSubmit={savePreset} />}
      <ComposerAssistant workspace={video ? 'video' : 'image'} scope={scope} />
      <ResizeHandle panel="composer" edge="right" label="调整创作参数侧边栏宽度" />
    </aside>
  )
}

const KIND_LABEL: Record<LlmKind, string> = { openai: 'OpenAI', anthropic: 'Anthropic', gemini: 'Gemini' }

/** 改写与助手用的模型。优先展示已连接助手端的可用模型，兼容备用直连服务商。 */
export function resolveModelPickerValue(params: {
  dsh: ReturnType<typeof useStore.getState>['dsh']
  dshLoaded: boolean
  llm: ReturnType<typeof useStore.getState>['llm']
  modelSource: ReturnType<typeof useStore.getState>['modelSource']
}) {
  const { dsh, dshLoaded, llm, modelSource } = params
  if (!dshLoaded || (!dsh && !llm)) {
    return { ready: false as const, dshGroups: [], usable: [], routableSet: new Set<string>(), value: '' }
  }
  const routableSet = new Set(dsh?.routable_providers ?? [])
  const dshGroups = (dsh?.groups ?? []).filter(g => routableSet.has(g.id) && g.models.length > 0 && !g.id.startsWith('studio-'))
  const usable = (llm?.providers ?? []).filter(p => p.key_set && p.models.length)
  const dshDefaultProvider = dsh?.routable ? (dsh.default_model?.provider ?? '') : ''
  const dshDefaultModel = dsh?.routable ? (dsh.default_model?.model ?? '') : ''
  const dshReady = !!(dshDefaultProvider && dshDefaultModel)
  const dshLegacyId = dshDefaultProvider.startsWith('studio-') ? dshDefaultProvider.slice('studio-'.length) : ''
  const dshDefault = !dshReady
    ? ''
    : dshLegacyId && usable.some(p => p.id === dshLegacyId && p.models.includes(dshDefaultModel))
      ? `legacy::${dshLegacyId}::${dshDefaultModel}`
      : `dsh::${dshDefaultProvider}::${dshDefaultModel}`
  const useLegacy = (modelSource === 'legacy' || !dshReady) && !!llm?.active
  const value = useLegacy ? `legacy::${llm!.active!.provider_id}::${llm!.active!.model}` : dshDefault
  return { ready: true as const, dshGroups, usable, routableSet, value }
}

function ModelPicker() {
  const dsh = useStore(s => s.dsh)
  const dshLoaded = useStore(s => s.dshLoaded)
  const llm = useStore(s => s.llm)
  const modelSource = useStore(s => s.modelSource)
  const open = useStore(s => s.openSheet)
  const toast = useStore(s => s.toast)
  const [busy, setBusy] = useState(false)

  const resolved = resolveModelPickerValue({ dsh, dshLoaded, llm, modelSource })
  if (!resolved.ready) return null
  const { routableSet, dshGroups, usable, value } = resolved
  if (!dsh?.connected && !usable.length) {
    return (
      <button className="btn sm ghost model-pick empty" onClick={() => open('settings', { focus: 'host' })}>
        连接助手端
      </button>
    )
  }
  if (!dshGroups.length && !usable.length) {
    return dsh?.web_url
      ? <a className="btn sm ghost model-pick empty" href={dsh.web_url} target="_blank" rel="noopener noreferrer">在助手网页端配模型 ↗</a>
      : <button className="btn sm ghost model-pick empty" onClick={() => open('settings', { focus: 'host' })}>选择改写模型</button>
  }
  const choose = async (v: string) => {
    if (busy) return
    if (v === '__dsh' && dsh?.web_url) { window.open(dsh.web_url, '_blank', 'noopener,noreferrer'); return }
    if (v === '__settings') { open('settings', { focus: 'host' }); return }
    const [kind, pid, ...rest] = v.split('::')
    const model = rest.join('::')
    setBusy(true)
    try {
      if (kind === 'dsh') {
        useStore.getState().setDshStatus(await api.wf.selectDshModel(pid, model), 'dsh')
      } else {
        useStore.setState({ llm: await api.llm.setActive(pid, model), modelSource: 'legacy' })
        if (dsh?.connected && routableSet.has(`studio-${pid}`)) {
          try {
            useStore.getState().setDshStatus(await api.wf.selectDshModel(`studio-${pid}`, model))
          } catch { /* 助手端同步偏好中，保留前端选择即可 */ }
        }
      }
    } catch (e) { toast(e instanceof Error ? e.message : '切换失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <select className="model-pick" value={value} disabled={busy} onChange={e => void choose(e.target.value)} aria-label="改写用的模型" title="改写用的模型">
      {!value && <option value="">选择模型</option>}
      {dshGroups.map(g => (
        <optgroup key={`dsh-${g.id}`} label={`${g.name} · 助手端`}>
          {g.models.map(m => <option key={m.id} value={`dsh::${g.id}::${m.id}`}>{m.name || m.id}</option>)}
        </optgroup>
      ))}
      {usable.map(p => (
        <optgroup key={p.id} label={`${p.name} · ${KIND_LABEL[p.kind]}`}>
          {p.models.map(m => <option key={m} value={`legacy::${p.id}::${m}`}>{m}</option>)}
        </optgroup>
      ))}
      {dsh?.web_url && <option value="__dsh">在助手网页端中管理模型…</option>}
      <option value="__settings">助手端连接设置…</option>
    </select>
  )
}

function PresetBar({ video, onSave }: { video: boolean; onSave: () => void }) {
  const cfg = useStore(s => s.cfg)
  const status = useStore(s => s.status)
  const apply = useStore(s => s.applyPreset)
  const toast = useStore(s => s.toast)
  const [busy, setBusy] = useState(false)
  const mode = video ? 'video' : 'image'
  const all = useMemo(() => [...(status?.studio_presets || []), ...(cfg?.studio_presets.builtin || [])].filter(p => p.mode === mode), [status, cfg, mode])
  const del = async (id: string) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.presets.delete(id)
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, studio_presets: r.custom } })
      toast('已删除预设', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '删除失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <div className="preset-bar">
      <select defaultValue="" onChange={e => { const p = all.find(x => x.id === e.target.value); if (p) apply(p); e.target.value = '' }} aria-label="参数预设">
        <option value="">参数预设</option>
        {(status?.studio_presets || []).filter(p => p.mode === mode).length > 0 && <optgroup label="我的预设">{(status?.studio_presets || []).filter(p => p.mode === mode).map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</optgroup>}
        <optgroup label="推荐">{(cfg?.studio_presets.builtin || []).filter(p => p.mode === mode).map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</optgroup>
      </select>
      <button className="btn sm" onClick={onSave}><Save size={13} />保存预设</button>
      <PresetDelete presets={(status?.studio_presets || []).filter(p => p.mode === mode)} busy={busy} onDelete={del} />
    </div>
  )
}

function PresetDelete({ presets, busy, onDelete }: { presets: StudioPreset[]; busy: boolean; onDelete: (id: string) => void }) {
  const [open, setOpen] = useState(false)
  const btnRef = useRef<HTMLButtonElement>(null)
  const popRef = useRef<HTMLDivElement>(null)
  const close = useCallback(() => setOpen(false), [])
  useDismissiblePopover(open, close, { triggerRef: btnRef, contentRef: popRef })
  if (!presets.length) return null
  return (
    <div className="pop-wrap">
      <button ref={btnRef} type="button" className="iconbtn sm" title="删除自定义预设" aria-expanded={open} disabled={busy} onClick={() => setOpen(v => !v)}><Trash2 size={14} /></button>
      <AnimatePresence>
        {open && (
          <PopoverPanel key="preset-del-pop" className="pop" contentRef={popRef}>
            {presets.map(p => (
              <button key={p.id} type="button" disabled={busy} onClick={() => { onDelete(p.id); setOpen(false) }}>
                删除「{p.name}」
              </button>
            ))}
          </PopoverPanel>
        )}
      </AnimatePresence>
    </div>
  )
}

function ImageEngine() {
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)
  const status = useStore(s => s.status)
  const toast = useStore(s => s.toast)
  const [busy, setBusy] = useState(false)
  if (!cfg) return null
  const saveModel = async () => {
    const m = draft.model.trim()
    if (!m || busy) return
    setBusy(true)
    try {
      const r = await api.recentModels.add(m)
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, recent_models: r.recent_models } })
      toast('已加入最近使用', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    finally { setBusy(false) }
  }
  const removeModel = async (m: string) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.recentModels.remove(m)
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, recent_models: r.recent_models } })
    } catch (e) { toast(e instanceof Error ? e.message : '移除失败', 'err') }
    finally { setBusy(false) }
  }
  const feedback = describeDiffusersModel(draft.model, cfg.image_models)
  return (
    <>
      <Seg ariaLabel="生图引擎" value={draft.engine} onChange={v => patch({ engine: v })} options={[{ id: 'diffusers', label: 'Diffusers' }, { id: 'comfyui', label: 'ComfyUI' }]} />
      {draft.engine === 'diffusers' ? (
        <>
          <Field label="生图模型" hint="HF 仓库 ID / 链接 / 内置名">
            <div className="row">
              <input type="text" list="model-suggest" aria-label="生图模型" value={draft.model} placeholder={DIFFUSERS_MODEL_PLACEHOLDER} onChange={e => patch({ model: e.target.value })} />
              <button className="btn sm" disabled={busy} onClick={() => void saveModel()} title="添加到最近使用的生图模型">保存模型</button>
            </div>
          </Field>
          <datalist id="model-suggest">{dedupeImageModelOptions(cfg.image_models, status?.recent_models).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}</datalist>
          <p className="help">{DIFFUSERS_MODEL_GUIDE}</p>
          <p className={cx('help', feedback.warn && 'warn-text')}>{feedback.text}</p>
          {(status?.recent_models || []).length > 0 && (
            <div className="chips">{status!.recent_models.map(m => (
              <span key={m} className={cx('chip', draft.model === m && 'on')}><button onClick={() => patch({ model: m })}>{m.split('/').pop()}</button><button className="x" disabled={busy} onClick={() => void removeModel(m)} aria-label="移除"><X size={11} /></button></span>
            ))}</div>
          )}
          {supportsGgufModel(draft.model, cfg.image_models) && (
            <details className="fold" open><summary>自定义 GGUF 权重（默认 Q5_K_M）</summary>
              <div className="gguf-links">
                <input type="text" aria-label="GGUF 仓库" value={draft.ggufRepo} placeholder="仓库，默认 unsloth/Qwen-Image-2.1-GGUF" onChange={e => patch({ ggufRepo: e.target.value })} />
                <input type="text" aria-label="GGUF 文件名" value={draft.ggufFile} placeholder="文件名，默认 qwen-image-2.1-Q5_K_M.gguf" onChange={e => patch({ ggufFile: e.target.value })} />
              </div>
            </details>
          )}
        </>
      ) : <ComfyBox />}
    </>
  )
}

function ComfyBox() {
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)!
  const status = useStore(s => s.status)
  const toast = useStore(s => s.toast)
  const [saving, setSaving] = useState(false)
  const [busy, setBusy] = useState(false)
  const apply = (p: ComfyPreset) => patch({ ...comfyDraftFields(p), steps: p.steps, cfg: p.cfg, width: p.width, height: p.height, loras: p.loras || [] })
  const save = async (name: string) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.comfy.savePreset({ name, ...comfyPayload(draft), steps: draft.steps, cfg: draft.cfg, width: draft.width, height: draft.height, loras: draft.loras })
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, comfy_presets: r.presets } })
      toast('已保存组合方案', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    finally {
      setBusy(false)
      setSaving(false)
    }
  }
  const del = async (id: string) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.comfy.deletePreset(id)
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, comfy_presets: r.presets } })
    } catch (e) { toast(e instanceof Error ? e.message : '删除失败', 'err') }
    finally { setBusy(false) }
  }
  return (
    <>
      <div className="row between"><span className="dim">常用组合方案</span><button className="btn sm" disabled={busy} onClick={() => setSaving(true)}>保存当前组合</button></div>
      {(status?.comfy_presets || []).length > 0 && (
        <div className="chips">{status!.comfy_presets.map(p => <span key={p.id} className="chip"><button onClick={() => apply(p)}>{p.name}</button><button className="x" disabled={busy} onClick={() => void del(p.id)} aria-label="删除"><X size={11} /></button></span>)}</div>
      )}
      <details className="fold" open><summary>内置推荐组合</summary>
        <div className="chips">{cfg.comfy.builtin_presets.map(p => <button key={p.id} className="chip" onClick={() => apply(p)}>{p.name}</button>)}</div>
      </details>
      <ComfyFields draft={draft} patch={patch} />
      {saving && <NamePrompt title="保存 ComfyUI 组合方案" placeholder="例如：Omni BF16 + Turbo 8步" onClose={() => setSaving(false)} onSubmit={save} />}
    </>
  )
}

function VideoMode({ ref }: { ref: React.Ref<HTMLElement> }) {
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)
  const modelLabel = cfg?.video_models?.find(m => m.id === draft.videoModel)?.label || draft.videoModel || 'MiniMax-H3'
  return (
    <section ref={ref} tabIndex={-1} className="block video-mode" aria-labelledby="video-mode-title">
      <header className="block-h">
        <h2 id="video-mode-title"><Clapperboard size={16} />视频工作流</h2>
        <small>{modelLabel} · 24 fps</small>
      </header>
      <VideoModes options={cfg?.video_workflows ?? []} value={draft.workflow} change={workflow => patch({ workflow })} />

      {draft.workflow === 'ref2va' && <fieldset className="video-options">
        <legend>参考用途</legend>
        <div className="video-ref-options">
          {REF_TASKS.map(([key, label]) => (
            <button key={key} type="button" aria-pressed={draft.videoTask === key} onClick={() => patch({ videoTask: key })}>
              <span className={cx('radio', draft.videoTask === key && 'on')} aria-hidden="true" />{label}
            </button>
          ))}
        </div>
      </fieldset>}

      <Field label="视频模型" hint="内置名或 HF 仓库 ID">
        <input type="text" list="video-model-suggest" aria-label="视频模型" value={draft.videoModel || ''}
          placeholder="minimax-h3" onChange={e => patch({ videoModel: e.target.value })} />
        <datalist id="video-model-suggest">
          {(cfg?.video_models ?? []).map(m => <option key={m.id} value={m.id}>{m.label}</option>)}
        </datalist>
      </Field>

      <FramePresets value={draft.frames} change={frames => patch({ frames })} hint={draft.workflow === 'ref2va' && draft.videoTask === 'continue'
        ? '时长仅指续拍片段。原片和新片段分别保存到作品库。'
        : '时长为近似值，帧数对齐到 17 × n + 5。'} />
    </section>
  )
}

function VideoRefBoard() {
  const clip = useStore(s => s.status?.references.video)
  const task = useStore(s => s.draft.videoTask)
  const frames = useStore(s => s.draft.frames)
  const maxFrames = useStore(s => s.cfg?.limits.frames_max ?? 345)
  const windowSeconds = (5 + 17 * Math.ceil((Math.min(frames, maxFrames) - 5) / 17)) / 24
  const maxMB = useStore(s => s.cfg?.limits.video_upload_max_mb ?? 64)
  const open = useStore(s => s.openSheet)
  const busy = useStore(s => s.videoRefBusy)
  const update = useStore(s => s.setVideoRef)
  const input = useRef<HTMLInputElement>(null)
  return <section className="block" aria-label="参考视频" aria-busy={busy}
    onDragOver={e => e.preventDefault()} onDrop={e => {
      e.preventDefault()
      const source = e.dataTransfer.getData('text/x-round') || e.dataTransfer.files[0]
      if (source && !busy) void update(source)
    }}>
    <div className="block-h"><h2><Film size={16} />{task === 'motion' ? '白模视频' : '参考视频'}</h2>
      {clip && <span className="dim">{clip.source.startsWith('round:') ? rid(clip.source.slice(6)) : '已上传'} · {+clip.duration_s.toFixed(2)} 秒</span>}
    </div>
    {clip && <video className="ref-video" src={media.videoRef(clip.id)} controls playsInline preload="metadata" aria-label="参考视频预览" />}
    <div className="row wrap">
      <button className="btn sm" disabled={busy} onClick={() => input.current?.click()}><Film size={14} />{busy ? '处理中…' : clip ? '更换视频' : '上传视频'}</button>
      <button className="btn sm ghost" disabled={busy} onClick={() => open('picker', { slot: 'video' })}>从作品库选视频</button>
      {clip && <button className="iconbtn sm" aria-label="移除参考视频" disabled={busy} onClick={() => void update(null)}><X size={14} /></button>}
    </div>
    <input ref={input} type="file" accept="video/mp4,.mp4" hidden onChange={e => {
      const file = e.target.files?.[0]; e.target.value = ''; if (file) void update(file)
    }} />
    <p className="help">MP4 · 2–15 秒 · 最大 {maxMB} MB{task === 'motion' ? '。动作、节奏和运镜取自白模，角色外观取自第一张人设图。' : ''}</p>
    {clip && clip.duration_s > windowSeconds && <p className="help">{task === 'continue'
      ? `续拍会参考原片最后 ${windowSeconds.toFixed(1)} 秒。`
      : `本次生成会参考原片前 ${windowSeconds.toFixed(1)} 秒。`}</p>}
  </section>
}

function RefBoard({ video }: { video: boolean }) {
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)
  const refs = useStore(s => s.status?.references ?? null)
  const toast = useStore(s => s.toast)
  const open = useStore(s => s.openSheet)
  const fileRef = useRef<HTMLInputElement>(null)
  const characterFile = useRef<HTMLInputElement>(null)
  const [slot, setSlot] = useState<'first' | 'last'>('first')
  const [busy, setBusy] = useState(false)
  const source = useStore(s => s.rounds.find(r => r.id === draft.editMask?.source_id))
  if (!video && draft.editMask) return <div className="mask-source">
    {source ? <img src={media.thumb(source)} alt="局部改图原图" /> : <span className="dim">原图已移除</span>}
    <div><b>{rid(draft.editMask.source_id)}</b>{source && <span className="dim"> · {source.width}×{source.height}</span>}
      <div className="row wrap"><button className="btn sm" disabled={!source} onClick={() => open('mask', { id: source?.id })}>调整选区</button>
        <button className="btn sm ghost" onClick={() => patch({ editMask: null })}>退出局部改图</button></div>
    </div>
  </div>
  if (!refs) return null
  const keyframes = video && draft.workflow === 'fl2va'
  const character = video && draft.workflow === 'ref2va' && draft.videoTask === 'motion'
  const needs = video ? draft.videoTask === 'images' || draft.videoTask === 'motion' : draft.useRef && !draft.chain
  const uploadMaxMb = cfg?.limits.upload_max_mb ?? 12
  const upload = async (files: FileList | File[], target: 'first' | 'last', append: boolean) => {
    if (busy) return
    setBusy(true)
    try {
      for (const f of keyframes ? [...files].slice(0, 1) : [...files]) {
        if (!/^image\/(png|jpeg|webp)$/.test(f.type)) { toast('只支持 PNG / JPEG / WebP', 'err'); return }
        if (f.size > uploadMaxMb * 1048576) { toast(`图片超过 ${uploadMaxMb}MB`, 'err'); return }
        const r = await api.uploadRef(f, target, append)
        const st = useStore.getState().status
        if (st) useStore.setState({ status: { ...st, references: r.references } })
        append = true
      }
      if (target === 'first' && !video) patch({ useRef: true, chain: false })
      if (target === 'first' && keyframes) patch({ useFirstFrame: true })
      toast(target === 'last' ? '尾帧已上传' : keyframes ? '首帧已上传' : '参考图已上传', 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '上传失败', 'err') }
    finally { setBusy(false) }
  }
  const remove = async (id: string) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.removeRef(id)
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, references: r.references } })
    } catch (e) { toast(e instanceof Error ? e.message : '移除失败', 'err') }
    finally { setBusy(false) }
  }
  const clearLast = async () => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.clearSlot('last')
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, references: r.references } })
    } catch (e) { toast(e instanceof Error ? e.message : '移除尾帧失败', 'err') }
    finally { setBusy(false) }
  }
  const clearAll = async () => {
    if (busy) return
    setBusy(true)
    try {
      const r = await api.clearSlot('first')
      const st = useStore.getState().status
      if (st) useStore.setState({ status: { ...st, references: r.references } })
      patch({ useRef: false })
    } catch (e) { toast(e instanceof Error ? e.message : '清空失败', 'err') }
    finally { setBusy(false) }
  }
  const onDrop = (e: React.DragEvent, target: 'first' | 'last') => {
    e.preventDefault()
    if (busy) return
    const droppedRid = e.dataTransfer.getData('text/x-round')
    const append = target === 'first' && !keyframes
    if (droppedRid) {
      setBusy(true)
      api.useRound(droppedRid, target, append).then(r => {
        const st = useStore.getState().status
        if (st) useStore.setState({ status: { ...st, references: r.references } })
        if (!video) patch({ useRef: true, chain: false })
        if (keyframes && target === 'first') patch({ useFirstFrame: true })
      }).catch(err => toast(err instanceof Error ? err.message : '设置失败', 'err'))
        .finally(() => setBusy(false))
    } else if (e.dataTransfer.files.length) void upload(e.dataTransfer.files, target, append)
  }
  if (keyframes) return <div>
    {(['first', 'last'] as const).map(target => {
      const first = target === 'first'
      const label = first ? '首帧' : '尾帧'
      const selected = refs[target].set && (!first || draft.useFirstFrame)
      return <div key={target} className="last-frame" onDrop={e => onDrop(e, target)} onDragOver={e => e.preventDefault()}>
        <span className="dim">{label}</span>
        {selected && <figure className="ref-tile"><img src={media.slot(target, refs[target].updated_at)} alt={label} />
          <button className="ref-x" disabled={busy} aria-label={first ? '本次不用首帧' : '移除尾帧'} onClick={() => first ? patch({ useFirstFrame: false }) : void clearLast()}><X size={12} /></button></figure>}
        {first && !selected && refs.first.set && <button className="btn sm" disabled={busy} onClick={() => patch({ useFirstFrame: true })}>使用现有首帧</button>}
        <button className="btn sm" disabled={busy} onClick={() => { setSlot(target); fileRef.current?.click() }}>{selected ? '更换' : '上传'}{label}</button>
        <button className="btn sm ghost" disabled={busy} onClick={() => open('picker', { slot: target, keyframe: first })}>从作品库选{label}</button>
      </div>
    })}
    <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={e => { if (e.target.files?.length) void upload(e.target.files, slot, false); e.target.value = '' }} />
  </div>
  return (
    <div onDragOver={e => e.preventDefault()}>
      {!video && (
        <div className="row wrap ref-switches">
          <Toggle on={draft.useRef} onChange={v => patch({ useRef: v, chain: v ? false : draft.chain })}>用参考图改图</Toggle>
          <Toggle on={draft.chain} onChange={v => patch({ chain: v, useRef: v ? false : draft.useRef })} title="自动取最新作品当参考图">接着改上一张</Toggle>
        </div>
      )}
      <div className="ref-grid">
        {refs.items.map((it, i) => (
          <figure key={it.id} className="ref-tile">
            <img src={media.ref(it.id, it.updated_at)} alt={character && i === 0 ? '人设图' : '参考图'} />
            {character && i === 0 && <figcaption className="tile-id">人设图</figcaption>}
            <button className="ref-x" disabled={busy} onClick={() => void remove(it.id)} aria-label={`移除第 ${i + 1} 张参考图`}><X size={12} /></button>
          </figure>
        ))}
        {refs.items.length < refs.max && (video || !draft.chain) && (
          <button className="ref-add" disabled={busy} onClick={() => { setSlot('first'); fileRef.current?.click() }} onDrop={e => onDrop(e, 'first')} onDragOver={e => e.preventDefault()}>
            <ImagePlus size={16} /><span>{refs.items.length ? '再加一张' : character ? '上传人设图' : '上传、拖入或粘贴图片'}</span>
          </button>
        )}
      </div>
      <div className="row wrap">
        {character && <>
          <button className="btn sm ghost" disabled={busy} onClick={() => open('picker', { slot: 'first', character: true })}>从作品库选人设图</button>
          {refs.first.set && <button className="btn sm ghost" disabled={busy} onClick={() => characterFile.current?.click()}>上传替换人设图</button>}
          <input ref={characterFile} type="file" aria-label="上传替换人设图" accept="image/png,image/jpeg,image/webp" hidden onChange={e => {
            if (e.target.files?.length) void upload(e.target.files, 'first', false)
            e.target.value = ''
          }} />
        </>}
        {(!character || (refs.first.set && refs.items.length < refs.max)) && <button className="btn sm ghost" disabled={busy} onClick={() => open('picker', { slot: 'first' })}>
          {character ? '从作品库追加参考图' : '从作品库挑选'}</button>}
        {!video && <button className="btn sm ghost" disabled={busy} onClick={() => open('picker', { onPick: (r: { id: string }) => open('mask', { id: r.id }) })}>选图局部修改</button>}
        {refs.items.length > 0 && <button className="btn sm ghost" disabled={busy} onClick={() => void clearAll()}>清空全部</button>}
        <span className="ref-count">{refs.items.length} / {refs.max}</span>
      </div>
      <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" multiple hidden onChange={e => { if (e.target.files) void upload(e.target.files, 'first', refs.items.length > 0); e.target.value = '' }} />
      {needs && !refs.first.set && <p className="help warn-text">{video && draft.videoTask === 'motion' ? '请添加一张人设图' : '当前设置需要参考图'}</p>}
    </div>
  )
}

function GpuPicker() {
  const draft = useStore(s => s.draft)
  const patch = useStore(s => s.patchDraft)
  const cfg = useStore(s => s.cfg)
  const status = useStore(s => s.status)
  const open = useStore(s => s.openSheet)
  if (!status?.colab.authed) return <p className="help">请先连接 Google Colab。<button className="mini-link" onClick={() => open('settings')}>打开设置</button></p>
  const held = status.colab.sessions.filter(s => cfg?.gpus.some(g => g.id === s.gpu))
  if (status.phase === 'starting' && !status.current) return <p className="help" role="status">正在申请{status.grab?.gpu ? ' ' + status.grab.gpu : '算力'}…</p>
  if (!status.colab.ok || status.colab.checked_at === 0) return <p className="help">可用实例尚未确认。<button className="mini-link" onClick={() => open('settings', { focus: 'compute' })}>查看算力</button></p>
  if (!held.length) return <p className="help">预提交后按设置中的顺序申请 GPU，就绪后自动生成。</p>
  const current = draft.runtimeEndpoint || (held.find(s => s.gpu === draft.gpu) || held[0]).endpoint
  return (
    <div className="gpu-list">
      {held.map(s => <HeldSession key={s.endpoint} session={s} selected={s.endpoint === current}
        onSelect={() => patch({ gpu: s.gpu, runtimeEndpoint: s.endpoint })} />)}
      <p className="help">{held.length > 1 ? '选择本次生成用的 GPU。可在设置中申请新卡。' : '本次生成将复用这张卡。'}</p>
    </div>
  )
}
