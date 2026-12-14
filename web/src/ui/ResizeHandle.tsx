import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from 'react'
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

export const PANEL_SPECS: Readonly<Record<ResizablePanelId, PanelSpec>> = {
  composer: { cssVar: '--composer-w', min: 300, max: 640, minRemainder: 360 },
  library: { cssVar: '--library-w', min: 260, max: 600, minRemainder: 420 },
  wfRail: { cssVar: '--wf-rail', min: 200, max: 480, minRemainder: 440 },
  agent: { cssVar: '--agent-w', min: 320, max: 680, minRemainder: 360 },
  drawer: { cssVar: '--drawer-w', min: 380, max: 920, minRemainder: 64 },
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
  return Math.round(el.getBoundingClientRect().width)
}

function dockedAgentReserve(): number {
  if (typeof document === 'undefined') return 0
  const el = document.querySelector<HTMLElement>(".workflow-agent[data-dock='right']")
  if (!el) return 0
  return Math.round(el.getBoundingClientRect().width) + 12
}

export function panelMaxWidth(panel: ResizablePanelId, viewportWidth = typeof window === 'undefined' ? 1440 : window.innerWidth): number {
  const spec = PANEL_SPECS[panel]
  let reserve = spec.minRemainder
  if (panel === 'composer') {
    reserve = Math.max(reserve, 300 + liveWidth('.lib-dock') + dockedAgentReserve())
  } else if (panel === 'library') {
    const dockedLib = typeof document !== 'undefined' && document.querySelector<HTMLElement>('.lib-dock')
    const overlay = dockedLib && getComputedStyle(dockedLib).position === 'absolute'
    reserve = overlay ? 64 : Math.max(reserve, 300 + liveWidth('.composer') + dockedAgentReserve())
  } else if (panel === 'wfRail') {
    reserve = Math.max(reserve, 400 + dockedAgentReserve())
  } else if (panel === 'agent') {
    const isWf = typeof document !== 'undefined' && !!document.querySelector('.workspace.is-wf')
    reserve = isWf
      ? Math.max(reserve, 380 + liveWidth('.wf-side'))
      : Math.max(reserve, 300 + liveWidth('.composer') + liveWidth('.lib-dock'))
  }
  return Math.max(spec.min, Math.min(spec.max, Math.floor(viewportWidth - reserve)))
}

export function clampPanelWidth(panel: ResizablePanelId, width: number, viewportWidth?: number): number {
  const spec = PANEL_SPECS[panel]
  return Math.round(clamp(width, spec.min, panelMaxWidth(panel, viewportWidth)))
}

function applyPanelCss(panel: ResizablePanelId, width: number | null) {
  if (typeof document === 'undefined') return
  const spec = PANEL_SPECS[panel]
  if (width === null || window.innerWidth <= MOBILE_BREAKPOINT) {
    document.documentElement.style.removeProperty(spec.cssVar)
    return
  }
  document.documentElement.style.setProperty(spec.cssVar, `${clampPanelWidth(panel, width)}px`)
}

export function syncSavedPanelWidths() {
  if (typeof window === 'undefined') return
  const saved = readSavedWidths()
  for (const panel of Object.keys(PANEL_SPECS) as ResizablePanelId[]) {
    const val = saved[panel]
    applyPanelCss(panel, typeof val === 'number' ? val : null)
  }
}

export function useResizablePanelsSync() {
  useEffect(() => {
    syncSavedPanelWidths()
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
  onResizeStart,
  onResize,
  className,
}: {
  panel: ResizablePanelId
  edge: 'left' | 'right'
  label: string
  targetRef?: RefObject<HTMLElement | null>
  onResizeStart?: (startWidth: number) => void
  onResize?: (nextWidth: number, deltaFromStart: number, startWidth: number) => void
  className?: string
}) {
  const spec = PANEL_SPECS[panel]
  const handleRef = useRef<HTMLDivElement>(null)
  const dragRef = useRef<{ startX: number; startWidth: number; pointerId: number } | null>(null)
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

  useEffect(() => {
    setCurrentWidth(measureWidth())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [panel])

  const commit = (width: number, persist: boolean, startWidth: number) => {
    const clamped = clampPanelWidth(panel, width)
    applyPanelCss(panel, clamped)
    setCurrentWidth(clamped)
    onResize?.(clamped, clamped - startWidth, startWidth)
    if (persist) writeSavedWidth(panel, clamped)
    return clamped
  }

  const reset = () => {
    const before = measureWidth()
    writeSavedWidth(panel, null)
    applyPanelCss(panel, null)
    requestAnimationFrame(() => {
      const after = measureWidth()
      setCurrentWidth(after)
      onResize?.(after, after - before, before)
    })
  }

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || window.innerWidth <= MOBILE_BREAKPOINT) return
    event.preventDefault()
    event.stopPropagation()
    const startWidth = measureWidth()
    setCurrentWidth(startWidth)
    dragRef.current = { startX: event.clientX, startWidth, pointerId: event.pointerId }
    setDragging(true)
    document.documentElement.dataset.resizing = 'true'
    onResizeStart?.(startWidth)
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const active = dragRef.current
    if (!active || active.pointerId !== event.pointerId) return
    const dx = event.clientX - active.startX
    const raw = edge === 'right' ? active.startWidth + dx : active.startWidth - dx
    commit(raw, false, active.startWidth)
  }

  const finishDrag = (event: PointerEvent<HTMLDivElement>) => {
    const active = dragRef.current
    if (!active || active.pointerId !== event.pointerId) return
    dragRef.current = null
    setDragging(false)
    delete document.documentElement.dataset.resizing
    const dx = event.clientX - active.startX
    const raw = edge === 'right' ? active.startWidth + dx : active.startWidth - dx
    commit(raw, true, active.startWidth)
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
      next = panelMaxWidth(panel)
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
  }

  return (
    <div
      ref={handleRef}
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={spec.min}
      aria-valuemax={panelMaxWidth(panel)}
      aria-valuenow={Math.round(currentWidth)}
      data-resize-panel={panel}
      data-resize-edge={edge}
      data-dragging={dragging ? 'true' : undefined}
      className={cx('resize-handle', `resize-${edge}`, className)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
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
