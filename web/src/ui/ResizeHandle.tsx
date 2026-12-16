import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from 'react'
import { clamp, cx, lsGet, lsSet } from '../lib/util'

export type ResizablePanelId = 'composer' | 'library' | 'wfRail' | 'agent' | 'drawer'

interface PanelSpec {
  readonly cssVar: string
  readonly min: number
  readonly max: number
  readonly minRemainder: number
}

const STORAGE_KEY = 'colabreel.panelWidths'
const MOBILE_BREAKPOINT = 760
const STUDIO_STAGE_MIN = 300
const WF_MAIN_MIN = 400
const DOCKED_AGENT_GAP = 12
const FLOAT_EDGE_MARGIN = 16

export const PANEL_SPECS: Readonly<Record<ResizablePanelId, PanelSpec>> = {
  composer: { cssVar: '--composer-w', min: 300, max: 640, minRemainder: 360 },
  library: { cssVar: '--library-w', min: 260, max: 600, minRemainder: 420 },
  wfRail: { cssVar: '--wf-rail', min: 200, max: 480, minRemainder: 440 },
  agent: { cssVar: '--agent-w', min: 320, max: 680, minRemainder: 360 },
  drawer: { cssVar: '--drawer-w', min: 380, max: 920, minRemainder: 64 },
}

let activeResizeOwner: symbol | null = null

function claimResizing(owner: symbol) {
  activeResizeOwner = owner
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.resizing = 'true'
  }
}

function releaseResizing(owner: symbol) {
  if (activeResizeOwner === owner) {
    activeResizeOwner = null
    if (typeof document !== 'undefined') {
      delete document.documentElement.dataset.resizing
    }
  }
}

type SavedWidths = Partial<Record<ResizablePanelId, number>>

function readSavedWidths(): SavedWidths {
  const raw = lsGet<unknown>(STORAGE_KEY, {})
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const out: SavedWidths = {}
  for (const key of Object.keys(PANEL_SPECS) as ResizablePanelId[]) {
    const val = (raw as Record<string, unknown>)[key]
    if (typeof val === 'number' && Number.isFinite(val)) out[key] = val
  }
  return out
}

function writeSavedWidth(panel: ResizablePanelId, width: number | null) {
  const next = readSavedWidths()
  if (width === null) delete next[panel]
  else next[panel] = Math.round(width)
  lsSet(STORAGE_KEY, next)
}

function liveWidth(selector: string): number {
  if (typeof document === 'undefined') return 0
  const el = document.querySelector<HTMLElement>(selector)
  if (!el) return 0
  const style = getComputedStyle(el)
  if (style.display === 'none' || style.position === 'absolute') return 0
  return Math.round(el.offsetWidth || el.getBoundingClientRect().width)
}

function isAgentDockedRight(viewportWidth: number): boolean {
  if (typeof document === 'undefined' || viewportWidth < 1280) return false
  return !!document.querySelector<HTMLElement>(".workflow-agent[data-dock='right']")
}

function dockedAgentReserve(viewportWidth: number): number {
  if (!isAgentDockedRight(viewportWidth)) return 0
  const el = document.querySelector<HTMLElement>(".workflow-agent[data-dock='right']")
  if (!el) return 0
  return Math.round(el.offsetWidth || el.getBoundingClientRect().width) + DOCKED_AGENT_GAP
}

function isLibraryOverlay(): boolean {
  if (typeof document === 'undefined') return false
  const el = document.querySelector<HTMLElement>('.lib-dock')
  return !!el && getComputedStyle(el).position === 'absolute'
}

function defaultPanelWidth(panel: ResizablePanelId, vw: number, agentDocked: boolean, libOverlay: boolean): number {
  switch (panel) {
    case 'composer':
      if (vw <= 1180) return 336
      if (vw < 1440) return 350
      return Math.round(agentDocked ? clamp(vw * 0.24, 320, 396) : clamp(vw * 0.26, 350, 396))
    case 'library':
      if (libOverlay) return Math.min(380, vw)
      return Math.round(agentDocked ? clamp(vw * 0.20, 268, 360) : clamp(vw * 0.22, 302, 368))
    case 'wfRail':
      return Math.round(clamp(vw * 0.19, 232, 292))
    case 'agent':
      return 370
    case 'drawer':
      return 540
  }
}

export function panelMaxWidth(panel: ResizablePanelId, viewportWidth = typeof window === 'undefined' ? 1440 : window.innerWidth): number {
  const spec = PANEL_SPECS[panel]
  let reserve = spec.minRemainder
  if (panel === 'composer') {
    reserve = Math.max(reserve, STUDIO_STAGE_MIN + liveWidth('.lib-dock') + dockedAgentReserve(viewportWidth))
  } else if (panel === 'library') {
    reserve = isLibraryOverlay()
      ? 64
      : Math.max(reserve, STUDIO_STAGE_MIN + liveWidth('.composer') + dockedAgentReserve(viewportWidth))
  } else if (panel === 'wfRail') {
    reserve = Math.max(reserve, WF_MAIN_MIN + dockedAgentReserve(viewportWidth))
  } else if (panel === 'agent') {
    if (!isAgentDockedRight(viewportWidth)) {
      reserve = FLOAT_EDGE_MARGIN
    } else {
      const isWf = typeof document !== 'undefined' && !!document.querySelector('.workspace.is-wf')
      reserve = isWf
        ? Math.max(reserve, WF_MAIN_MIN + DOCKED_AGENT_GAP + liveWidth('.wf-side'))
        : Math.max(reserve, STUDIO_STAGE_MIN + DOCKED_AGENT_GAP + liveWidth('.composer') + liveWidth('.lib-dock'))
    }
  }
  return Math.max(spec.min, Math.min(spec.max, Math.floor(viewportWidth - reserve)))
}

export function clampPanelWidth(panel: ResizablePanelId, width: number, viewportWidth?: number, maxOverride?: number): number {
  const spec = PANEL_SPECS[panel]
  const upper = maxOverride === undefined
    ? panelMaxWidth(panel, viewportWidth)
    : Math.max(spec.min, Math.min(panelMaxWidth(panel, viewportWidth), Math.floor(maxOverride)))
  return Math.round(clamp(width, spec.min, upper))
}

function setCssVar(panel: ResizablePanelId, width: number | null) {
  if (typeof document === 'undefined') return
  const spec = PANEL_SPECS[panel]
  if (width === null) document.documentElement.style.removeProperty(spec.cssVar)
  else document.documentElement.style.setProperty(spec.cssVar, `${Math.round(width)}px`)
}

function shrinkGroup(
  items: { id: ResizablePanelId; floor: number; saved: boolean; desired: number; width: number }[],
  budget: number,
) {
  const total = () => items.reduce((acc, item) => acc + item.width, 0)
  const reducePass = (candidates: typeof items) => {
    const excess = total() - budget
    if (excess <= 0) return
    const slackTotal = candidates.reduce((acc, item) => acc + Math.max(0, item.width - item.floor), 0)
    if (slackTotal <= 0) return
    const take = Math.min(excess, slackTotal)
    let remaining = take
    for (let i = 0; i < candidates.length; i++) {
      const item = candidates[i]
      const slack = Math.max(0, item.width - item.floor)
      if (slack <= 0) continue
      const share = i === candidates.length - 1
        ? Math.min(slack, remaining)
        : Math.min(slack, Math.round((take * slack) / slackTotal))
      item.width -= share
      remaining -= share
    }
    // Distribute any rounding remainder across items with remaining slack.
    for (const item of candidates) {
      if (remaining <= 0) break
      const slack = Math.max(0, item.width - item.floor)
      if (slack <= 0) continue
      const delta = Math.min(slack, remaining)
      item.width -= delta
      remaining -= delta
    }
  }
  reducePass(items.filter(item => item.saved))
  reducePass(items)
}

export function syncSavedPanelWidths() {
  if (typeof window === 'undefined' || typeof document === 'undefined') return
  const vw = window.innerWidth
  if (vw <= MOBILE_BREAKPOINT) {
    for (const panel of Object.keys(PANEL_SPECS) as ResizablePanelId[]) setCssVar(panel, null)
    return
  }

  const saved = readSavedWidths()
  const isWf = !!document.querySelector('.workspace.is-wf')
  const agentDocked = isAgentDockedRight(vw)
  const libEl = document.querySelector<HTMLElement>('.lib-dock')
  const libOverlay = !!libEl && getComputedStyle(libEl).position === 'absolute'
  const libDocked = !isWf && !!libEl && !libOverlay

  const coordinated = new Set<ResizablePanelId>()
  const activeGroup: ResizablePanelId[] = isWf
    ? (agentDocked ? ['wfRail', 'agent'] : ['wfRail'])
    : [
        'composer',
        ...(libDocked ? ['library' as const] : []),
        ...(agentDocked ? ['agent' as const] : []),
      ]

  const minMain = isWf ? WF_MAIN_MIN : STUDIO_STAGE_MIN
  const extraReserve = agentDocked ? DOCKED_AGENT_GAP : 0
  const budget = Math.max(0, Math.floor(vw - minMain - extraReserve))

  const groupItems = activeGroup.map(id => {
    const spec = PANEL_SPECS[id]
    const hasSaved = typeof saved[id] === 'number'
    const desired = hasSaved
      ? Math.round(clamp(saved[id]!, spec.min, spec.max))
      : defaultPanelWidth(id, vw, agentDocked, libOverlay)
    return { id, floor: spec.min, saved: hasSaved, desired, width: desired }
  })
  shrinkGroup(groupItems, budget)
  for (const item of groupItems) {
    coordinated.add(item.id)
    if (item.saved || item.width !== item.desired) setCssVar(item.id, item.width)
    else setCssVar(item.id, null)
  }

  for (const panel of Object.keys(PANEL_SPECS) as ResizablePanelId[]) {
    if (coordinated.has(panel)) continue
    const val = saved[panel]
    if (typeof val !== 'number') {
      setCssVar(panel, null)
      continue
    }
    const spec = PANEL_SPECS[panel]
    const maxW = panel === 'agent'
      ? Math.max(spec.min, Math.min(spec.max, Math.floor(vw - FLOAT_EDGE_MARGIN)))
      : panel === 'library' && libOverlay
        ? Math.max(spec.min, Math.min(spec.max, Math.floor(vw - 64)))
        : Math.max(spec.min, Math.min(spec.max, Math.floor(vw - spec.minRemainder)))
    setCssVar(panel, Math.round(clamp(val, spec.min, maxW)))
  }
}

export function useResizablePanelsSync(...deps: unknown[]) {
  useLayoutEffect(() => {
    syncSavedPanelWidths()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  useEffect(() => {
    const onResize = () => syncSavedPanelWidths()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])
}

export function ResizeHandle({
  panel,
  edge,
  label,
  targetRef,
  getMaxWidth,
  onResizeStart,
  onResize,
  onResizeEnd,
  className,
}: {
  panel: ResizablePanelId
  edge: 'left' | 'right'
  label: string
  targetRef?: RefObject<HTMLElement | null>
  getMaxWidth?: () => number
  onResizeStart?: (startWidth: number) => void
  onResize?: (nextWidth: number, deltaFromStart: number, startWidth: number) => void
  onResizeEnd?: () => void
  className?: string
}) {
  const spec = PANEL_SPECS[panel]
  const handleRef = useRef<HTMLDivElement>(null)
  const dragRef = useRef<{
    startX: number
    startWidth: number
    lastWidth: number
    pointerId: number
    owner: symbol
  } | null>(null)
  const resetRafRef = useRef<number | null>(null)
  const getMaxWidthRef = useRef(getMaxWidth)
  getMaxWidthRef.current = getMaxWidth
  const onResizeRef = useRef(onResize)
  onResizeRef.current = onResize
  const onResizeEndRef = useRef(onResizeEnd)
  onResizeEndRef.current = onResizeEnd

  const [dragging, setDragging] = useState(false)
  const [currentWidth, setCurrentWidth] = useState<number>(() => {
    const saved = readSavedWidths()[panel]
    return typeof saved === 'number' ? clampPanelWidth(panel, saved) : spec.min
  })

  const measureWidth = () => {
    const host = targetRef?.current ?? handleRef.current?.parentElement
    const measured = host?.offsetWidth || host?.getBoundingClientRect().width
    if (measured && Number.isFinite(measured)) return Math.round(measured)
    const saved = readSavedWidths()[panel]
    return typeof saved === 'number' ? clampPanelWidth(panel, saved) : spec.min
  }

  const effectiveMaxWidth = () => {
    const base = panelMaxWidth(panel)
    const custom = getMaxWidthRef.current?.()
    if (custom === undefined || !Number.isFinite(custom)) return base
    return Math.max(spec.min, Math.min(base, Math.floor(custom)))
  }

  const [maxWidth, setMaxWidth] = useState<number>(() => effectiveMaxWidth())

  const cancelResetRaf = () => {
    if (resetRafRef.current !== null) {
      cancelAnimationFrame(resetRafRef.current)
      resetRafRef.current = null
    }
  }

  const updateMaxWidth = () => {
    const next = effectiveMaxWidth()
    setMaxWidth(prev => (prev === next ? prev : next))
  }

  useLayoutEffect(() => {
    syncSavedPanelWidths()
    const measured = measureWidth()
    setCurrentWidth(prev => (prev === measured ? prev : measured))
    updateMaxWidth()
    return () => {
      requestAnimationFrame(() => syncSavedPanelWidths())
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [panel])

  useEffect(() => {
    const update = () => {
      updateMaxWidth()
      if (!dragRef.current) {
        const measured = measureWidth()
        setCurrentWidth(prev => (prev === measured ? prev : measured))
      }
    }
    window.addEventListener('resize', update)
    const host = targetRef?.current ?? handleRef.current?.parentElement
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(update) : null
    if (ro) {
      if (host) ro.observe(host)
      ro.observe(document.documentElement)
    }
    const mo = typeof MutationObserver !== 'undefined' && host
      ? new MutationObserver(update)
      : null
    if (mo && host) {
      mo.observe(host, { attributes: true, attributeFilter: ['style', 'data-dock', 'class'] })
    }
    return () => {
      window.removeEventListener('resize', update)
      ro?.disconnect()
      mo?.disconnect()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [panel, targetRef])

  const commit = (width: number, persist: boolean, startWidth: number) => {
    const clamped = clampPanelWidth(panel, width, undefined, getMaxWidthRef.current?.())
    if (window.innerWidth > MOBILE_BREAKPOINT) setCssVar(panel, clamped)
    setCurrentWidth(prev => (prev === clamped ? prev : clamped))
    updateMaxWidth()
    onResizeRef.current?.(clamped, clamped - startWidth, startWidth)
    if (persist) writeSavedWidth(panel, clamped)
    return clamped
  }

  const finishDrag = (options: { clientX?: number; persist: boolean; unmount?: boolean }) => {
    const active = dragRef.current
    if (!active) return
    dragRef.current = null
    releaseResizing(active.owner)
    const el = handleRef.current
    if (el?.hasPointerCapture?.(active.pointerId)) {
      try {
        el.releasePointerCapture(active.pointerId)
      } catch { /* capture already released */ }
    }
    if (options.unmount) return
    setDragging(false)
    const targetWidth = options.clientX !== undefined
      ? (edge === 'right'
        ? active.startWidth + (options.clientX - active.startX)
        : active.startWidth - (options.clientX - active.startX))
      : active.lastWidth
    commit(targetWidth, options.persist, active.startWidth)
    onResizeEndRef.current?.()
  }

  useEffect(() => {
    if (!dragging) return
    const onBlur = () => finishDrag({ persist: true })
    window.addEventListener('blur', onBlur)
    return () => window.removeEventListener('blur', onBlur)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dragging])

  useEffect(() => () => {
    cancelResetRaf()
    finishDrag({ persist: false, unmount: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const reset = () => {
    cancelResetRaf()
    if (dragRef.current) finishDrag({ persist: false })
    const before = measureWidth()
    writeSavedWidth(panel, null)
    syncSavedPanelWidths()
    resetRafRef.current = requestAnimationFrame(() => {
      resetRafRef.current = null
      const after = measureWidth()
      setCurrentWidth(after)
      updateMaxWidth()
      onResizeRef.current?.(after, after - before, before)
      onResizeEndRef.current?.()
    })
  }

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || window.innerWidth <= MOBILE_BREAKPOINT) return
    event.preventDefault()
    event.stopPropagation()
    cancelResetRaf()
    if (dragRef.current) finishDrag({ persist: true })
    const startWidth = measureWidth()
    const owner = Symbol(`resize:${panel}`)
    setCurrentWidth(startWidth)
    updateMaxWidth()
    dragRef.current = {
      startX: event.clientX,
      startWidth,
      lastWidth: startWidth,
      pointerId: event.pointerId,
      owner,
    }
    setDragging(true)
    claimResizing(owner)
    onResizeStart?.(startWidth)
    try {
      event.currentTarget.setPointerCapture(event.pointerId)
    } catch { /* synthetic pointer events without active pointer */ }
  }

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const active = dragRef.current
    if (!active || active.pointerId !== event.pointerId) return
    const dx = event.clientX - active.startX
    const raw = edge === 'right' ? active.startWidth + dx : active.startWidth - dx
    active.lastWidth = commit(raw, false, active.startWidth)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (window.innerWidth <= MOBILE_BREAKPOINT) return
    const step = event.shiftKey ? 48 : 16
    const before = measureWidth()
    let next: number | null = null
    if (event.key === 'ArrowLeft') {
      next = edge === 'right' ? before - step : before + step
    } else if (event.key === 'ArrowRight') {
      next = edge === 'right' ? before + step : before - step
    } else if (event.key === 'Home') {
      next = spec.min
    } else if (event.key === 'End') {
      next = effectiveMaxWidth()
    } else if (event.key === 'Backspace' || event.key === 'Delete') {
      event.preventDefault()
      onResizeStart?.(before)
      reset()
      return
    }
    if (next === null) return
    event.preventDefault()
    onResizeStart?.(before)
    commit(next, true, before)
    onResizeEnd?.()
  }

  return (
    <div
      ref={handleRef}
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={spec.min}
      aria-valuemax={maxWidth}
      aria-valuenow={Math.round(currentWidth)}
      data-resize-panel={panel}
      data-resize-edge={edge}
      data-dragging={dragging ? 'true' : undefined}
      className={cx('resize-handle', `resize-${edge}`, className)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={event => {
        if (dragRef.current?.pointerId === event.pointerId) {
          finishDrag({ clientX: event.clientX, persist: true })
        }
      }}
      onPointerCancel={event => {
        if (dragRef.current?.pointerId === event.pointerId) {
          finishDrag({ persist: true })
        }
      }}
      onLostPointerCapture={event => {
        if (dragRef.current?.pointerId === event.pointerId) {
          finishDrag({ persist: true })
        }
      }}
      onFocus={updateMaxWidth}
      onDoubleClick={event => {
        event.preventDefault()
        event.stopPropagation()
        onResizeStart?.(measureWidth())
        reset()
      }}
      onKeyDown={onKeyDown}
    />
  )
}
