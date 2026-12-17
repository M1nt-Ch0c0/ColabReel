import { Clapperboard, Film, GripHorizontal, ImageIcon, Images, PanelsTopLeft, ScanSearch, Scissors, Unplug, WandSparkles, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from 'react'
import type { GpuInfo, Job, Progress, Status, StepCatalogItem, StepStatus, WfDef, WfRun, WfStep } from '../../api/types'
import { clamp, cx } from '../../lib/util'
import { useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'
import { wirePath } from './wirePath'
import { accepts, coordinate, layout, newNode, NODE_WIDTH, OUTPUT_LABEL, setSource, sockets, type Point, type Socket } from './workflowGraph'
import type { WorkflowUpdate } from './workspace/workflowTypes'

export function formatJobProgress(progress?: Progress | null): string {
  if (!progress) return ''
  const head = [progress.label, progress.pct != null ? `${Math.round(progress.pct)}%` : ''].filter(Boolean).join(' ')
  return [head, progress.detail, progress.rate].filter(Boolean).join(' · ')
}

export function formatStepLiveProgress(
  stepProgress?: string | null,
  jobProgress?: Progress | string | null,
  options?: { preparing?: boolean },
): string {
  const stepText = (stepProgress || '').trim()
  const jobText = typeof jobProgress === 'string' ? jobProgress.trim() : formatJobProgress(jobProgress)
  if (!jobText) return stepText
  if (!stepText || options?.preparing || stepText === jobText) return jobText
  if (jobText.startsWith(stepText)) return jobText
  return `${stepText} · ${jobText}`
}

export function activeStepJob(
  step: WfStep,
  status?: Status | null,
  runId?: string | null,
  activeJobId?: string | null,
) {
  if (!status || !runId || (step.type !== 'image_gen' && step.type !== 'video_gen')) return null
  const mode = step.type === 'image_gen' ? 'image' : 'video'
  const jobs = status.running?.length ? status.running : (status.current ? [status.current] : [])
  const matches = (j: typeof jobs[number]) =>
    j.mode === mode
    && j.workflow_run_id === runId
    && j.workflow_step_id === step.id
    && (!activeJobId || j.id === activeJobId)
  return jobs.find(j => matches(j) && j.progress) || jobs.find(matches) || null
}

export function resolveNodeGpuLabel(
  step: WfStep,
  activeJob: Job | null,
  status?: Status | null,
  gpus?: readonly GpuInfo[],
): string {
  if (step.type !== 'image_gen' && step.type !== 'video_gen') return ''
  if (activeJob?.gpu) return activeJob.gpu
  const colab = status?.colab
  const sessions = colab?.sessions || []
  const endpoint = typeof step.config.runtime_endpoint === 'string' ? step.config.runtime_endpoint.trim() : ''
  if (endpoint) {
    const matched = sessions.find(s => s.endpoint === endpoint)
    if (matched?.gpu) return matched.gpu
    const confirmed = !!colab && (!colab.authed || (colab.ok && !colab.refreshing && (colab.checked_at ?? 0) > 0))
    return confirmed ? C.board.gpuUnavailable : ''
  }
  const held = sessions.filter(s => s.endpoint && s.gpu && (!gpus?.length || gpus.some(g => g.id === s.gpu.toUpperCase())))
  const uniqueGpus = [...new Set(held.map(s => s.gpu))]
  return uniqueGpus.length === 1 ? uniqueGpus[0] : ''
}

export const NODE_ICONS = {
  asset_input: Images,
  llm_script: Clapperboard,
  web_asset_fetch: ScanSearch,
  image_gen: ImageIcon,
  h3_prompt: WandSparkles,
  video_gen: Film,
  video_stitch: Scissors,
}

export function StepIcon({ type, size = 14 }: { type: WfStep['type']; size?: number }) {
  const Icon = NODE_ICONS[type]
  return <Icon size={size} />
}

export const STEP_STATUS: Record<StepStatus, string> = {
  pending: '等待',
  running: '执行中',
  done: '完成',
  error: '失败',
  skipped: '跳过',
  canceled: '终止',
}

const HEADER = 48
const ROW = 32
const OFFSET: Record<string, Point> = {
  ArrowUp: { x: 0, y: -12 },
  ArrowDown: { x: 0, y: 12 },
  ArrowLeft: { x: -12, y: 0 },
  ArrowRight: { x: 12, y: 0 },
}

type Drag =
  | { kind: 'node'; id: string; origin: Point }
  | { kind: 'tool'; item: StepCatalogItem }
  | { kind: 'port'; socket: Socket }
  | { kind: 'pan'; origin: Point }
type Gesture = { drag: Drag; pointer: number; start: Point; moved: boolean }
type Preview = { drag: Drag; point: Point }

const client = (e: PointerEvent) => ({ x: e.clientX, y: e.clientY })
const same = (a: Socket, b: Socket) => a.step === b.step && a.field === b.field && a.source === b.source && a.slot === b.slot
export const nodeName = (step: WfStep) => step.name.replace(/^\d+[.、]\s*/, '')

function hitSocket(x: number, y: number): Socket | undefined {
  const el = document.elementFromPoint(x, y)?.closest<HTMLElement>('[data-port]')
  if (el?.dataset.node && el.dataset.port) {
    return {
      step: el.dataset.node,
      field: el.dataset.port,
      source: el.dataset.source,
      slot: el.dataset.slot === undefined ? undefined : Number(el.dataset.slot),
    }
  }
}

export function NodeCanvas({
  wf, updateWorkflow, scale, onScaleChange, fitSignal, autoFitKey, disabled, selected, select, inspect, run, fields,
}: {
  wf: WfDef
  updateWorkflow: (update: WorkflowUpdate) => void
  scale: number
  onScaleChange?: (scale: number) => void
  fitSignal?: number
  autoFitKey?: string
  disabled: boolean
  selected: string
  select: (id: string) => void
  inspect: (id: string) => void
  run?: WfRun
  fields: Map<string, ReactNode>
}) {
  const catalog = useStore(s => s.wfData?.step_catalog)
  const toast = useStore(s => s.toast)
  const appStatus = useStore(s => s.status)
  const gpus = useStore(s => s.cfg?.gpus)

  const view = useRef<HTMLDivElement>(null)
  const plane = useRef<HTMLDivElement>(null)
  const gesture = useRef<Gesture | null>(null)
  const suppressClick = useRef(false)
  const scrollFrame = useRef(0)
  const previewFrame = useRef(0)
  const queuedPreview = useRef<Preview | null>(null)
  const pointer = useRef<Point | null>(null)
  const pendingCenter = useRef<{ cx: number; cy: number } | null>(null)
  const autoFittedKey = useRef('')
  const prevFitSignal = useRef(fitSignal ?? 0)

  const [centerSeq, setCenterSeq] = useState(0)
  const [preview, setPreview] = useState<Preview>()
  const [armed, setArmed] = useState<Socket>()
  const [heights, setHeights] = useState(new Map<string, number>())

  const nodes = useMemo(() => new Map(wf.steps.map(s => [s.id, s])), [wf.steps])
  const inputs = useMemo(() => new Map(wf.steps.map(s => [s.id, sockets(s, wf.steps, catalog)])), [wf.steps, catalog])
  const points = useMemo(() => layout(wf.steps, inputs, heights, catalog), [wf.steps, inputs, heights, catalog])
  const nodeIds = wf.steps.map(s => s.id).join('|')

  useLayoutEffect(() => {
    const observer = new ResizeObserver(entries => setHeights(prev => {
      const next = new Map(prev)
      for (const { target } of entries) {
        const el = target as HTMLElement
        next.set(el.dataset.stepId!, el.offsetHeight)
      }
      return [...next].some(([id, h]) => prev.get(id) !== h) ? next : prev
    }))
    plane.current?.querySelectorAll<HTMLElement>('.graph-node').forEach(el => observer.observe(el))
    return () => observer.disconnect()
  }, [nodeIds])

  function toWorld(p: Point) {
    const rect = plane.current!.getBoundingClientRect()
    return { x: (p.x - rect.left) / scale, y: (p.y - rect.top) / scale }
  }
  function visible(p: Point) {
    const r = view.current!.getBoundingClientRect()
    return p.x >= r.left && p.x < r.right && p.y >= r.top && p.y < r.bottom
  }
  function movePoint(drag: Extract<Drag, { kind: 'node' }>, p: Point) {
    return { x: coordinate(drag.origin.x + p.x), y: coordinate(drag.origin.y + p.y) }
  }

  const drawn = new Map(points)
  if (preview?.drag.kind === 'node') drawn.set(preview.drag.id, movePoint(preview.drag, preview.point))
  const obstacles = Array.from(drawn, ([id, p]) => ({
    id, left: p.x, right: p.x + NODE_WIDTH, top: p.y, bottom: p.y + (heights.get(id) ?? 280),
  }))
  const width = Math.max(680, ...Array.from(drawn.values(), p => p.x + NODE_WIDTH + 160))
  const height = Math.max(360, ...Array.from(drawn, ([id, p]) => p.y + (heights.get(id) ?? 280) + 100))

  function fitToCanvas(minScale = 0.25, onlyIfOverflow = false) {
    const box = view.current
    if (!box) return
    if (!wf.steps.length) {
      if (!onlyIfOverflow) {
        onScaleChange?.(1)
        box.scrollTo({ left: 0, top: 0, behavior: 'auto' })
      }
      return
    }
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
    for (const step of wf.steps) {
      const p = drawn.get(step.id)
      if (!p) continue
      const h = heights.get(step.id) ?? 280
      if (p.x < minX) minX = p.x
      if (p.y < minY) minY = p.y
      if (p.x + NODE_WIDTH > maxX) maxX = p.x + NODE_WIDTH
      if (p.y + h > maxY) maxY = p.y + h
    }
    if (!Number.isFinite(minX)) return
    const vw = box.clientWidth, vh = box.clientHeight
    if (!(vw >= 80 && vh >= 80)) return
    const contentW = Math.max(1, maxX - minX)
    const contentH = Math.max(1, maxY - minY)
    if (onlyIfOverflow && contentW <= vw - 32 && contentH <= vh - 32) return
    const pad = 24
    const raw = Math.min((vw - pad * 2) / contentW, (vh - pad * 2) / contentH, 1)
    const nextScale = clamp(Math.floor(raw * 100) / 100, minScale, 1)
    pendingCenter.current = { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2 }
    setCenterSeq(v => v + 1)
    onScaleChange?.(nextScale)
  }

  useLayoutEffect(() => {
    const target = pendingCenter.current
    const box = view.current
    if (!target || !box) return
    pendingCenter.current = null
    box.scrollTo({
      left: Math.max(0, target.cx * scale - box.clientWidth / 2),
      top: Math.max(0, target.cy * scale - box.clientHeight / 2),
      behavior: 'auto',
    })
  }, [scale, centerSeq])

  useLayoutEffect(() => {
    const next = fitSignal ?? 0
    if (next > prevFitSignal.current) {
      prevFitSignal.current = next
      fitToCanvas(0.2)
    }
  })

  useLayoutEffect(() => {
    if (!autoFitKey || autoFittedKey.current === autoFitKey) return
    if (wf.steps.length < 4 || selected) return
    if (!wf.steps.every(s => heights.has(s.id))) return
    autoFittedKey.current = autoFitKey
    fitToCanvas(0.45, true)
  }, [autoFitKey, wf.steps, heights, selected]) // eslint-disable-line react-hooks/exhaustive-deps

  const anchor = (socket: Socket) => {
    const p = drawn.get(socket.step)!
    const out = socket.field === 'output'
    const row = out ? 0 : inputs.get(socket.step)!.findIndex(s => same(socket, s))
    return { x: p.x + (out ? NODE_WIDTH : 0), y: p.y + HEADER + ROW * (Math.max(0, row) + .5) + 1 }
  }

  function available(s: Socket) {
    return nodes.has(s.step) && (s.field === 'output' || inputs.get(s.step)?.some(input => !input.template && same(input, s)))
  }

  const active = preview?.drag.kind === 'port' ? preview.drag.socket : armed
  const activeSocket = !disabled && active && available(active) ? active : undefined

  useEffect(() => {
    if (disabled) {
      gesture.current = null
      setArmed(undefined)
      setPreview(undefined)
    }
  }, [disabled])

  useEffect(() => {
    if (armed && !available(armed)) setArmed(undefined)
  }, [wf, armed]) // eslint-disable-line react-hooks/exhaustive-deps

  function reveal(id: string, focus = false) {
    const el = plane.current?.querySelector<HTMLElement>('[data-step-id="' + CSS.escape(id) + '"]')
    const box = view.current
    if (!el || !box) return
    const rect = el.getBoundingClientRect(), bounds = box.getBoundingClientRect()
    if (rect.left < bounds.left || rect.right > bounds.right) box.scrollLeft += rect.left - bounds.left - 20
    if (rect.top < bounds.top || rect.top + HEADER * scale > bounds.bottom) box.scrollTop += rect.top - bounds.top - 16
    if (focus) el.querySelector<HTMLElement>('.graph-handle')?.focus({ preventScroll: true })
  }

  const added = useRef('')
  const pickedHere = useRef('')
  function selectHere(id: string) {
    if (selected !== id) {
      pickedHere.current = id
      select(id)
    }
  }

  useLayoutEffect(() => {
    if (added.current === selected && selected) {
      reveal(selected, true)
      added.current = ''
    } else if (selected && selected !== pickedHere.current && !gesture.current) {
      reveal(selected)
    }
    pickedHere.current = ''
  }, [selected]) // eslint-disable-line react-hooks/exhaustive-deps

  // 打开助手会缩窄画布，保持选中节点的标题在可视区内。
  useLayoutEffect(() => {
    if (!selected || !view.current) return
    const viewport = view.current
    let previousWidth = viewport.clientWidth
    const observer = new ResizeObserver(() => {
      if (!gesture.current && viewport.clientWidth < previousWidth) reveal(selected)
      previousWidth = viewport.clientWidth
    })
    observer.observe(viewport)
    return () => observer.disconnect()
  }, [selected, scale]) // eslint-disable-line react-hooks/exhaustive-deps

  function positionedSteps(steps: WfStep[]) {
    return steps.map(s => (s.position ? s : { ...s, position: points.get(s.id) }))
  }

  function move(id: string, position: Point) {
    updateWorkflow(prev => ({
      ...prev,
      steps: positionedSteps(prev.steps).map(s => (s.id === id ? { ...s, position } : s)),
    }))
  }

  function add(item: StepCatalogItem, p?: Point) {
    if (disabled) return
    const position = p && { x: coordinate(p.x - 24), y: coordinate(p.y - HEADER / 2) }
    let createdId = ''
    updateWorkflow(prev => {
      const step = newNode(item, prev.steps, position)
      createdId = step.id
      return { ...prev, steps: [...positionedSteps(prev.steps), step] }
    })
    if (createdId) {
      added.current = createdId
      select(createdId)
    }
  }

  function pair(a: Socket, b: Socket) {
    const [out, input] = a.field === 'output' ? [a, b] : [b, a]
    const source = nodes.get(out.step)
    if (out.field === 'output' && available(input) && source && accepts(nodes.get(input.step)!, input.field, source, catalog)) {
      return { input, source }
    }
  }

  function connect(a: Socket, b: Socket) {
    const match = pair(a, b)
    if (!match) {
      toast('请选择匹配的输入和输出端口', 'err')
      return
    }
    const { input, source } = match
    updateWorkflow(prev => ({
      ...prev,
      steps: positionedSteps(prev.steps).map(s => (s.id === input.step ? setSource(s, input, source.id, catalog) : s)),
    }))
    select(input.step)
    setArmed(undefined)
  }

  function tap(socket: Socket) {
    if (disabled) return
    if (!armed || same(armed, socket)) {
      setArmed(armed ? undefined : socket)
      return
    }
    if (armed.field === 'output' && socket.field === 'output') {
      setArmed(socket)
      return
    }
    connect(armed, socket)
  }

  function stopFrames() {
    cancelAnimationFrame(scrollFrame.current)
    scrollFrame.current = 0
    cancelAnimationFrame(previewFrame.current)
    previewFrame.current = 0
    queuedPreview.current = null
  }
  useEffect(() => stopFrames, [])

  function schedulePreview(next: Preview) {
    queuedPreview.current = next
    if (previewFrame.current) return
    previewFrame.current = requestAnimationFrame(() => {
      previewFrame.current = 0
      const pending = queuedPreview.current
      queuedPreview.current = null
      if (pending) setPreview(pending)
    })
  }

  function start(e: PointerEvent<HTMLElement>, drag: Drag) {
    if (e.button !== 0 || !e.isPrimary || (disabled && drag.kind !== 'pan')) return
    suppressClick.current = false
    gesture.current = { drag, pointer: e.pointerId, start: client(e), moved: false }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  function dragPoint(g: Gesture, p: Point) {
    if (g.drag.kind === 'node') {
      const world = toWorld(p)
      return { x: world.x - g.start.x, y: world.y - g.start.y }
    }
    return toWorld(p)
  }

  function scrollAtEdge() {
    scrollFrame.current = 0
    const box = view.current, g = gesture.current, p = pointer.current
    if (!box || !g?.moved || g.drag.kind === 'pan' || !p || !visible(p)) return
    const bounds = box.getBoundingClientRect()
    const speed = (n: number, low: number, high: number) =>
      n - low < 30 ? -Math.ceil((30 - n + low) / 2) : high - n < 30 ? Math.ceil((30 - high + n) / 2) : 0
    const x = box.scrollLeft, y = box.scrollTop
    box.scrollBy(speed(p.x, bounds.left, bounds.right), speed(p.y, bounds.top, bounds.bottom))
    if (box.scrollLeft !== x || box.scrollTop !== y) {
      setPreview({ drag: g.drag, point: dragPoint(g, p) })
      scrollFrame.current = requestAnimationFrame(scrollAtEdge)
    }
  }

  function onMove(e: PointerEvent) {
    const g = gesture.current
    if (!g || g.pointer !== e.pointerId) return
    const p = client(e)
    const delta = g.drag.kind === 'node' ? dragPoint(g, p) : { x: p.x - g.start.x, y: p.y - g.start.y }
    if (!g.moved && Math.abs(delta.x) + Math.abs(delta.y) < 5) return
    g.moved = true
    if (g.drag.kind === 'pan') {
      view.current!.scrollTo(g.drag.origin.x - delta.x, g.drag.origin.y - delta.y)
      return
    }
    pointer.current = p
    if (!scrollFrame.current) scrollFrame.current = requestAnimationFrame(scrollAtEdge)
    schedulePreview({ drag: g.drag, point: dragPoint(g, p) })
  }

  function end(e: PointerEvent, commit: boolean) {
    const g = gesture.current
    if (!g || g.pointer !== e.pointerId) return
    gesture.current = null
    stopFrames()
    setPreview(undefined)
    suppressClick.current = g.moved
    if (!commit || !g.moved || disabled) return
    const p = client(e)
    if (g.drag.kind === 'tool' && visible(p)) add(g.drag.item, toWorld(p))
    if (g.drag.kind === 'node') move(g.drag.id, movePoint(g.drag, dragPoint(g, p)))
    if (g.drag.kind === 'port') {
      setArmed(undefined)
      const target = hitSocket(p.x, p.y)
      if (target) connect(g.drag.socket, target)
    }
  }

  function unplug(s: Socket) {
    setArmed(undefined)
    updateWorkflow(prev => ({
      ...prev,
      steps: positionedSteps(prev.steps).map(n => (n.id === s.step ? setSource(n, s, '', catalog) : n)),
    }))
  }

  function port(s: Socket, label: string, readOnly = false) {
    const output = s.field === 'output'
    const source = s.source && nodes.get(s.source)
    const connected = !!source && (readOnly || accepts(nodes.get(s.step)!, s.field, source, catalog))
    return (
      <button
        type="button"
        className={cx('graph-port', output && 'output')}
        disabled={disabled || readOnly}
        data-node={s.step}
        data-port={s.field}
        data-source={s.source}
        data-slot={s.slot}
        data-connected={connected}
        data-candidate={activeSocket && !!pair(activeSocket, s)}
        aria-pressed={!!activeSocket && same(activeSocket, s)}
        aria-label={`${nodeName(nodes.get(s.step)!)} · ${label}${output ? '输出' : '输入'}`}
        title={readOnly ? `模板引用 · ${s.source}` : s.source ? `${connected ? '来源 · ' : '来源不可用 · '}${(source && source.name) || s.source}` : label}
        onKeyDown={e => {
          if (s.source && (e.key === 'Delete' || e.key === 'Backspace')) {
            e.preventDefault()
            unplug(s)
            return
          }
          if (!activeSocket || !OFFSET[e.key]) return
          const choices = Array.from(plane.current!.querySelectorAll<HTMLButtonElement>('.graph-port[data-candidate="true"]'))
          if (!choices.length) return
          e.preventDefault()
          const index = choices.indexOf(e.currentTarget)
          const forward = e.key === 'ArrowRight' || e.key === 'ArrowDown'
          choices[(index + (forward ? 1 : index < 0 ? 0 : -1) + choices.length) % choices.length].focus()
        }}
        onPointerDown={e => start(e, { kind: 'port', socket: s })}
        onClick={e => {
          if (!e.detail || !suppressClick.current) tap(s)
          suppressClick.current = false
        }}
      >
        <i aria-hidden="true" />
        {label}
      </button>
    )
  }

  // Order wires so selected-node wires always render on top (ui-motion-spec.md §2.9).
  const wireEntries = Array.from(inputs.values()).flat().flatMap(input => {
    const source = input.source && nodes.get(input.source)
    if (!source || !(input.template || accepts(nodes.get(input.step)!, input.field, source, catalog))) return []
    const isSelected = input.source === selected || input.step === selected
    return [{ input, source, isSelected }]
  })
  const orderedWires = [
    ...wireEntries.filter(w => !w.isSelected),
    ...wireEntries.filter(w => w.isSelected),
  ]

  return (
    <div
      className="node-editor"
      onPointerMove={onMove}
      onPointerUp={e => end(e, true)}
      onPointerCancel={e => end(e, false)}
      onLostPointerCapture={e => end(e, false)}
      onKeyDown={e => {
        if (e.key === 'Escape' && (armed || preview || gesture.current)) {
          e.preventDefault()
          e.stopPropagation()
          setArmed(undefined)
          setPreview(undefined)
          gesture.current = null
          stopFrames()
        }
      }}
    >
      <div className="graph-tools" role="group" aria-label={C.board.add}>
        <span>{C.board.add}</span>
        {catalog?.map(item => {
          const Icon = NODE_ICONS[item.type]
          return (
            <button
              type="button"
              key={item.type}
              data-tool={item.type}
              disabled={disabled || wf.steps.length >= 32}
              title={`${item.hint} · 拖入画布或点击添加`}
              aria-label={`添加${item.label}`}
              onPointerDown={e => start(e, { kind: 'tool', item })}
              onClick={e => {
                if (!e.detail || !suppressClick.current) add(item)
                suppressClick.current = false
              }}
            >
              <Icon size={15} />
              {C.board.nodeTypes[item.type]}
            </button>
          )
        })}
      </div>
      <div
        ref={view}
        className="graph-viewport"
        tabIndex={0}
        aria-label={C.board.canvas}
        onPointerDown={e => {
          if ((e.target as Element).closest('.graph-node')) return
          if (wf.steps.length && e.pointerType === 'mouse') {
            start(e, { kind: 'pan', origin: { x: e.currentTarget.scrollLeft, y: e.currentTarget.scrollTop } })
          }
        }}
        onClick={e => {
          if (!(e.target as Element).closest('.graph-node') && !suppressClick.current) {
            select('')
            setArmed(undefined)
          }
          suppressClick.current = false
        }}
      >
        <div className="graph-size" style={{ width: width * scale, height: height * scale }}>
          <div
            ref={plane}
            className="graph-plane"
            style={{
              width,
              height,
              transform: `scale(${scale})`,
              '--node-width': `${NODE_WIDTH}px`,
              '--node-head': `${HEADER}px`,
              '--port-row': `${ROW}px`,
            } as CSSProperties}
          >
            <svg className="graph-wires" width={width} height={height} aria-hidden="true" data-selection={!!selected}>
              {orderedWires.map(({ input, source, isSelected }) => (
                <path
                  key={[input.step, input.field, input.slot ?? input.source].join(':')}
                  data-from={input.source}
                  data-to={input.step}
                  data-field={input.field}
                  className={cx(isSelected && 'selected', input.template && 'template')}
                  d={wirePath(anchor({ step: source.id, field: 'output' }), anchor(input), obstacles, source.id, input.step)}
                />
              ))}
              {preview?.drag.kind === 'port' && activeSocket && (
                <path
                  className="pending selected"
                  d={activeSocket.field === 'output'
                    ? wirePath(anchor(activeSocket), preview.point, [], activeSocket.step)
                    : wirePath(preview.point, anchor(activeSocket), [])}
                />
              )}
            </svg>
            {wf.steps.map(step => {
              const point = drawn.get(step.id)!
              const input = inputs.get(step.id)!
              const Icon = NODE_ICONS[step.type]
              const state = run?.step_states[step.id]
              const activeJob = state?.status === 'running' ? activeStepJob(step, appStatus, run?.id, state.active_job_id) : null
              const gpuLabel = resolveNodeGpuLabel(step, activeJob, appStatus, gpus)
              const progressText = state?.status === 'running'
                ? formatStepLiveProgress(state.progress, activeJob?.progress, { preparing: state.progress_preparing })
                : (state?.progress || '')
              return (
                <article
                  key={step.id}
                  className={cx('graph-node', !step.enabled && 'off')}
                  data-step-id={step.id}
                  data-selected={step.id === selected}
                  data-dragging={(preview?.drag.kind === 'node' && preview.drag.id === step.id) || undefined}
                  style={{ left: point.x, top: point.y }}
                  aria-label={step.name}
                  onFocusCapture={() => selectHere(step.id)}
                  onPointerDownCapture={() => selectHere(step.id)}
                >
                  <button
                    className="graph-handle"
                    type="button"
                    aria-pressed={step.id === selected}
                    title="拖动或按 Shift + 方向键移动。按 Enter 查看步骤详情。"
                    aria-label={C.board.selectNode(nodeName(step))}
                    onPointerDown={e => {
                      start(e, { kind: 'node', id: step.id, origin: point })
                      if (gesture.current?.drag.kind === 'node') gesture.current.start = toWorld(client(e))
                    }}
                    onClick={() => select(step.id)}
                    onDoubleClick={() => inspect(step.id)}
                    onKeyDown={e => {
                      if (e.key === 'Enter') {
                        e.preventDefault()
                        select(step.id)
                        inspect(step.id)
                        return
                      }
                      const d = OFFSET[e.key]
                      if (!disabled && e.shiftKey && d) {
                        e.preventDefault()
                        move(step.id, { x: coordinate(point.x + d.x), y: coordinate(point.y + d.y) })
                        requestAnimationFrame(() => reveal(step.id))
                      }
                    }}
                  >
                    <span className="node-icon"><Icon size={16} /></span>
                    <span className="graph-label">
                      <b title={step.name}>{nodeName(step)}</b>
                      <small>
                        {C.board.nodeTypes[step.type]} · {step.id}
                        {gpuLabel && ` · ${gpuLabel}`}
                      </small>
                    </span>
                    {!step.enabled && <small>{C.board.nodeOff}</small>}
                    {state && <span className={`graph-state s-${state.status}`}>{STEP_STATUS[state.status]}</span>}
                    <GripHorizontal size={15} />
                  </button>
                  <div className="graph-ports">
                    {port({ step: step.id, field: 'output' }, OUTPUT_LABEL[step.type])}
                    {input.map(s => (
                      <div key={`${s.field}:${s.slot ?? s.source ?? ''}`} className="graph-port-row">
                        {port(s, s.label, s.template)}
                        {s.source && (
                          <button
                            type="button"
                            className="graph-unplug"
                            disabled={disabled}
                            title={`断开 ${s.source}`}
                            aria-label={`断开 ${s.source} → ${step.name} · ${s.label}`}
                            onClick={() => unplug(s)}
                          >
                            <Unplug size={12} />
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                  {progressText ? <small className="graph-progress">{progressText}</small> : null}
                  {fields.get(step.id)}
                </article>
              )
            })}
            {preview?.drag.kind === 'tool' && (
              <div className="graph-drop" style={{ left: preview.point.x - 24, top: preview.point.y - HEADER / 2 }}>
                {preview.drag.item.label}
              </div>
            )}
          </div>
        </div>
        {!wf.steps.length && !preview && (
          <div className="graph-empty">
            <PanelsTopLeft size={28} />
            <b>{C.board.empty}</b>
            <span>{C.board.emptyBody}</span>
          </div>
        )}
      </div>
      {!!wf.steps.length && (
        <nav className="node-index" aria-label={C.board.overview}>
          <span>{C.board.overview}</span>
          {wf.steps.map(step => {
            const Icon = NODE_ICONS[step.type]
            const status = run?.step_states[step.id]?.status
            const name = nodeName(step)
            return (
              <button
                key={step.id}
                type="button"
                aria-label={C.board.navigate(name)}
                aria-pressed={selected === step.id}
                title={name}
                data-status={status}
                onClick={() => {
                  select(step.id)
                  reveal(step.id, true)
                }}
              >
                <Icon size={14} />
                <span>{wf.steps.some(s => s.id !== step.id && s.type === step.type) ? name : C.board.nodeTypes[step.type]}</span>
                {status && <small>{STEP_STATUS[status]}</small>}
              </button>
            )
          })}
        </nav>
      )}
      {activeSocket && (
        <div className="graph-link-status" role="status">
          {activeSocket.field === 'output' ? '点选输入端口，或用方向键切换后按 Enter' : '点选输出端口，或用方向键切换后按 Enter'}
          <button
            type="button"
            className="btn sm ghost"
            onClick={() => {
              setArmed(undefined)
              setPreview(undefined)
            }}
          >
            <X size={12} />
            取消连线
          </button>
        </div>
      )}
    </div>
  )
}
