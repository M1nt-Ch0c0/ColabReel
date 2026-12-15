import { animate, useMotionValue } from 'motion/react'
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from 'react'
import { clamp } from '../../../lib/util'
import { spring } from '../../../ui/motion'
import { syncSavedPanelWidths } from '../../../ui/ResizeHandle'
import type { DockMode, Point, ScreenDock } from './agentTypes'

const screenDock = (): ScreenDock => (innerWidth <= 760 ? 'sheet' : innerWidth < 1280 ? 'float' : 'right')

interface UseAgentDockArgs {
  open: boolean
  reduce: boolean | null
  setOpen: (open: boolean) => void
  onCloseCleanup: () => void
  onOpenCleanup: () => void
  onDismissPopovers: () => void
}

export function useAgentDock({
  open, reduce, setOpen, onCloseCleanup, onOpenCleanup, onDismissPopovers,
}: UseAgentDockArgs) {
  const [screen, setScreen] = useState<ScreenDock>(screenDock)
  const [free, setFree] = useState(false)
  const [sheetTop, setSheetTop] = useState(false)
  const dock: DockMode = screen === 'sheet' ? 'sheet' : free ? 'free' : screen

  const x = useMotionValue(0)
  const y = useMotionValue(0)
  const originX = useMotionValue(1)
  const originY = useMotionValue(1)

  const moveAnimation = useRef<{ stop: () => void } | null>(null)
  const pendingJump = useRef<Point | null>(null)
  const drag = useRef<{ start: Point; translation: Point; moved: boolean } | null>(null)
  const resizeStart = useRef<{ x: number; right: number } | null>(null)
  const panel = useRef<HTMLElement>(null)
  const launcher = useRef<HTMLButtonElement>(null)
  const launchRect = useRef<DOMRect | null>(null)

  const dismissRef = useRef(onDismissPopovers)
  dismissRef.current = onDismissPopovers

  const inside = useCallback((element: HTMLElement, point: Point): Point => ({
    x: clamp(point.x, 0, Math.max(0, innerWidth - element.offsetWidth)),
    y: clamp(point.y, 0, Math.max(0, innerHeight - element.offsetHeight)),
  }), [])

  const setOrigin = useCallback((rect: DOMRect | null) => {
    const element = panel.current
    if (!element || !rect || !element.offsetWidth || !element.offsetHeight) return
    originX.set((rect.left + rect.width / 2 - element.offsetLeft - x.get()) / element.offsetWidth)
    originY.set((rect.top + rect.height / 2 - element.offsetTop - y.get()) / element.offsetHeight)
  }, [originX, originY, x, y])

  useEffect(() => {
    function resize() {
      moveAnimation.current?.stop()
      moveAnimation.current = null
      pendingJump.current = null
      drag.current = null
      x.jump(0)
      y.jump(0)
      dismissRef.current()
      setScreen(screenDock())
      setFree(false)
      setSheetTop(false)
    }
    window.addEventListener('resize', resize)
    return () => {
      window.removeEventListener('resize', resize)
      moveAnimation.current?.stop()
    }
  }, [x, y])

  useLayoutEffect(() => {
    if (open) setOrigin(launchRect.current ?? launcher.current?.getBoundingClientRect() ?? null)
  }, [open, setOrigin])

  useLayoutEffect(() => {
    const target = pendingJump.current
    if (!target) return
    pendingJump.current = null
    x.jump(target.x)
    y.jump(target.y)
  }, [free, x, y])

  useLayoutEffect(() => {
    syncSavedPanelWidths()
    const element = panel.current
    if (!open || dock !== 'free' || !element) return
    const bounded = inside(element, { x: x.get(), y: y.get() })
    if (bounded.x !== x.get()) x.jump(bounded.x)
    if (bounded.y !== y.get()) y.jump(bounded.y)
  }, [open, dock, x, y, inside])

  useEffect(() => {
    const element = panel.current
    if (!open || dock !== 'free' || !element) return
    const observer = new ResizeObserver(() => {
      if (drag.current || moveAnimation.current) return
      const bounded = inside(element, { x: x.get(), y: y.get() })
      if (bounded.x !== x.get()) x.jump(bounded.x)
      if (bounded.y !== y.get()) y.jump(bounded.y)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [open, dock, x, y, inside])

  useEffect(() => {
    if (reduce && panel.current) {
      delete panel.current.dataset.animating
    }
  }, [reduce])

  const onPanelAnimationStart = useCallback(() => {
    if (!reduce && panel.current) {
      panel.current.dataset.animating = ''
    }
  }, [reduce])

  const onPanelAnimationComplete = useCallback(() => {
    if (panel.current) {
      delete panel.current.dataset.animating
    }
  }, [])

  const movePanel = useCallback((point: Point, targetDock: 'free' | ScreenDock) => {
    const element = panel.current
    if (!element) return
    dismissRef.current()
    moveAnimation.current?.stop()
    moveAnimation.current = null
    const target = inside(element, point)
    const finish = () => {
      const nextFree = targetDock === 'free'
      const nextPoint = nextFree ? target : { x: 0, y: 0 }
      const wasFree = panel.current?.dataset.dock === 'free'
      if (nextFree === wasFree) {
        pendingJump.current = null
        x.jump(nextPoint.x)
        y.jump(nextPoint.y)
      } else {
        pendingJump.current = nextPoint
        setFree(nextFree)
      }
    }
    if (reduce) {
      finish()
      return
    }
    const horizontal = animate(x, target.x - element.offsetLeft, spring)
    const vertical = animate(y, target.y - element.offsetTop, spring)
    const control = {
      stop: () => {
        horizontal.stop()
        vertical.stop()
      },
    }
    moveAnimation.current = control
    void Promise.all([horizontal, vertical]).then(() => {
      if (moveAnimation.current !== control) return
      moveAnimation.current = null
      finish()
    })
  }, [inside, reduce, x, y])

  const resetDock = useCallback(() => {
    const element = panel.current
    if (!element || screen === 'sheet' || (dock !== 'free' && !moveAnimation.current)) return
    const top = Number.parseFloat(getComputedStyle(element).getPropertyValue('--bar-bottom')) || 0
    movePanel(
      screen === 'right'
        ? { x: innerWidth - element.offsetWidth - 6, y: top + 10 }
        : { x: innerWidth - element.offsetWidth - 20, y: innerHeight - element.offsetHeight - 20 },
      screen,
    )
  }, [dock, movePanel, screen])

  const moveAside = useCallback(() => {
    const element = panel.current
    if (!element) return
    dismissRef.current()
    if (screen === 'sheet') {
      setSheetTop(value => !value)
      return
    }
    const current = element.getBoundingClientRect()
    const gap = screen === 'right' ? 16 : 20
    const left = current.left + current.width / 2 > innerWidth / 2
    if (screen === 'right' && !left) {
      resetDock()
      return
    }
    movePanel({ x: left ? gap : innerWidth - element.offsetWidth - gap, y: current.top }, 'free')
  }, [movePanel, resetDock, screen])

  const dragStart = useCallback((event: PointerEvent<HTMLElement>) => {
    if (screen === 'sheet' || event.button !== 0 || (event.target as Element).closest('button, [role="separator"]')) return
    dismissRef.current()
    moveAnimation.current?.stop()
    moveAnimation.current = null
    pendingJump.current = null
    drag.current = {
      start: { x: event.clientX, y: event.clientY },
      translation: { x: x.get(), y: y.get() },
      moved: false,
    }
    event.currentTarget.setPointerCapture(event.pointerId)
  }, [screen, x, y])

  const dragMove = useCallback((event: PointerEvent<HTMLElement>) => {
    const active = drag.current
    const element = panel.current
    if (!active || !element) return
    const dx = event.clientX - active.start.x
    const dy = event.clientY - active.start.y
    if (!active.moved && Math.abs(dx) + Math.abs(dy) < 4) return
    active.moved = true
    const next = inside(element, {
      x: element.offsetLeft + active.translation.x + dx,
      y: element.offsetTop + active.translation.y + dy,
    })
    x.set(next.x - element.offsetLeft)
    y.set(next.y - element.offsetTop)
  }, [inside, x, y])

  const dragEnd = useCallback(() => {
    const active = drag.current
    const element = panel.current
    drag.current = null
    if (!active?.moved || !element || screen === 'sheet') return
    const point = inside(element, {
      x: element.offsetLeft + x.get(),
      y: element.offsetTop + y.get(),
    })
    x.jump(point.x)
    y.jump(point.y)
    setFree(true)
  }, [inside, screen, x, y])

  const openPanel = useCallback(() => {
    launchRect.current = launcher.current?.getBoundingClientRect() ?? null
    onOpenCleanup()
    setOpen(true)
  }, [onOpenCleanup, setOpen])

  const closePanel = useCallback(() => {
    setOrigin(launchRect.current)
    onCloseCleanup()
    setOpen(false)
    requestAnimationFrame(() => launcher.current?.focus({ preventScroll: true }))
  }, [onCloseCleanup, setOpen, setOrigin])

  return {
    screen,
    dock,
    sheetTop,
    x,
    y,
    originX,
    originY,
    panel,
    launcher,
    resizeStart,
    openPanel,
    closePanel,
    moveAside,
    resetDock,
    dragStart,
    dragMove,
    dragEnd,
    onPanelAnimationStart,
    onPanelAnimationComplete,
  }
}
