// 弹层、抽屉、确认框、轻提示。抽屉跟随遮罩淡入，保持控件位置稳定。
import { AnimatePresence, motion, useIsPresent, useReducedMotion } from 'motion/react'
import { X } from 'lucide-react'
import { useEffect, useId, useRef, useState, type ReactNode, type RefObject } from 'react'
import { create } from 'zustand'
import { cx } from '../lib/util'
import { fade, instant, spring } from './motion'
import { NumericInput } from './NumericInput'
import { ResizeHandle } from './ResizeHandle'
import { useDismissibleLayer } from './useDismissiblePopover'

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'area[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  'iframe',
  'object',
  'embed',
  '[contenteditable]:not([contenteditable="false"])',
  'audio[controls]',
  'video[controls]',
  'summary',
  '[tabindex]:not([tabindex="-1"])',
].join(', ')

interface ActiveModalEntry {
  readonly id: symbol
  readonly element: HTMLElement
  readonly getRoot: () => HTMLElement | null
  readonly priority: number
}

interface SavedInertState {
  readonly hadInert: boolean
  readonly prevAriaHidden: string | null
}

const activeModals: ActiveModalEntry[] = []
const inertApplied = new Map<HTMLElement, SavedInertState>()

function getTopmostModal(): ActiveModalEntry | undefined {
  let top: ActiveModalEntry | undefined
  for (const entry of activeModals) {
    if (!top || entry.priority >= top.priority) {
      top = entry
    }
  }
  return top
}

function isTopmostModal(id: symbol): boolean {
  return getTopmostModal()?.id === id
}

function syncModalInertness(): void {
  if (typeof document === 'undefined') return
  const top = getTopmostModal()
  const desired = new Set<HTMLElement>()

  if (top && top.element.isConnected) {
    let cur: HTMLElement | null = top.element
    while (cur && cur !== document.body) {
      const parent: HTMLElement | null = cur.parentElement
      if (!parent) break
      for (const child of Array.from(parent.children)) {
        if (child === cur || !(child instanceof HTMLElement)) continue
        if (
          child.tagName === 'SCRIPT'
          || child.tagName === 'STYLE'
          || child.tagName === 'LINK'
          || child.tagName === 'TEMPLATE'
          || child.classList.contains('toasts')
        ) {
          continue
        }
        // Skip exiting scrims whose inert attribute is already managed by React.
        if (child.classList.contains('scrim') && child.inert && !inertApplied.has(child)) {
          continue
        }
        desired.add(child)
      }
      cur = parent
    }
  }

  for (const [el, saved] of Array.from(inertApplied.entries())) {
    if (desired.has(el)) continue
    el.inert = saved.hadInert
    if (saved.prevAriaHidden === null) el.removeAttribute('aria-hidden')
    else el.setAttribute('aria-hidden', saved.prevAriaHidden)
    inertApplied.delete(el)
  }

  for (const el of desired) {
    if (inertApplied.has(el)) continue
    inertApplied.set(el, {
      hadInert: el.inert,
      prevAriaHidden: el.getAttribute('aria-hidden'),
    })
    el.inert = true
    el.setAttribute('aria-hidden', 'true')
  }
}

function registerActiveModal(entry: ActiveModalEntry): void {
  activeModals.push(entry)
  syncModalInertness()
}

function unregisterActiveModal(id: symbol): void {
  const index = activeModals.findIndex(entry => entry.id === id)
  if (index >= 0) activeModals.splice(index, 1)
  syncModalInertness()
}

function isElementFocusable(el: HTMLElement): boolean {
  if (el.tabIndex < 0) return false
  if (el.hasAttribute('disabled') || el.closest('[inert], [hidden]')) return false
  try {
    if (el.matches(':disabled')) return false
  } catch { /* unsupported selector */ }
  const style = getComputedStyle(el)
  if (style.display === 'none' || style.visibility === 'hidden') return false
  if (el.getClientRects().length === 0) return false
  return true
}

function getTabbableElements(root: HTMLElement): HTMLElement[] {
  return Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(isElementFocusable)
}

function focusInitialTarget(root: HTMLElement): void {
  const explicit = root.querySelector<HTMLElement>('[data-autofocus], [autofocus]')
  if (explicit && isElementFocusable(explicit)) {
    explicit.focus({ preventScroll: true })
    return
  }
  const tabbables = getTabbableElements(root)
  const preferred = tabbables.find(el => el.getAttribute('role') !== 'separator') ?? tabbables[0]
  if (preferred) {
    preferred.focus({ preventScroll: true })
    return
  }
  root.focus({ preventScroll: true })
}

function focusBoundaryTarget(target: HTMLElement): void {
  target.focus({ preventScroll: true })
  target.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
}

function trapTabKey(event: KeyboardEvent, root: HTMLElement): void {
  const tabbables = getTabbableElements(root)
  if (!tabbables.length) {
    event.preventDefault()
    root.focus({ preventScroll: true })
    return
  }
  const active = document.activeElement instanceof HTMLElement ? document.activeElement : null
  const first = tabbables[0]
  const last = tabbables[tabbables.length - 1]
  if (!active || !root.contains(active) || active === root) {
    event.preventDefault()
    focusBoundaryTarget(event.shiftKey ? last : first)
    return
  }
  const activeIndex = tabbables.indexOf(active)
  if (event.shiftKey) {
    const beforeFirst = activeIndex === -1
      && Boolean(active.compareDocumentPosition(first) & Node.DOCUMENT_POSITION_FOLLOWING)
    if (activeIndex === 0 || beforeFirst) {
      event.preventDefault()
      focusBoundaryTarget(last)
    }
  } else {
    const afterLast = activeIndex === -1
      && Boolean(last.compareDocumentPosition(active) & Node.DOCUMENT_POSITION_FOLLOWING)
    if (activeIndex === tabbables.length - 1 || afterLast) {
      event.preventDefault()
      focusBoundaryTarget(first)
    }
  }
}

function restoreOpenerFocus(opener: HTMLElement | null, closedScrim: HTMLElement): void {
  const top = getTopmostModal()
  const active = document.activeElement
  const focusStillOwnedOrLost = !active || active === document.body || closedScrim.contains(active)

  if (opener && opener.isConnected && !opener.closest('[inert]')) {
    const allowedByTop = !top || top.element.contains(opener)
    if (allowedByTop && focusStillOwnedOrLost) {
      opener.focus({ preventScroll: true })
      if (top) opener.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
    }
  }

  if (top) {
    const topRoot = top.getRoot() ?? top.element
    if (!(document.activeElement instanceof Node && topRoot.contains(document.activeElement))) {
      focusInitialTarget(topRoot)
    }
  }
}

export function Scrim({
  onClose,
  children,
  align = 'center',
  priority = 0,
  dialogRef,
  className,
}: {
  onClose: () => void
  children: ReactNode
  align?: 'center' | 'end'
  priority?: number
  dialogRef?: RefObject<HTMLElement | null>
  className?: string
}) {
  const reduce = useReducedMotion()
  const present = useIsPresent()
  const scrimRef = useRef<HTMLDivElement>(null)
  const openerRef = useRef<HTMLElement | null>(null)
  const wasPresentRef = useRef(false)
  const effectActiveRef = useRef(false)

  if (present && !wasPresentRef.current && typeof document !== 'undefined') {
    const active = document.activeElement
    openerRef.current = active instanceof HTMLElement && active !== document.body && !active.closest('.scrim[inert]')
      ? active
      : null
  }
  wasPresentRef.current = present

  useDismissibleLayer(present, onClose, priority)

  useEffect(() => {
    if (!present) return
    const scrimEl = scrimRef.current
    if (!scrimEl) return

    effectActiveRef.current = true
    const modalId = Symbol('modal')
    const getRoot = () => dialogRef?.current ?? scrimRef.current
    const capturedOpener = openerRef.current

    registerActiveModal({ id: modalId, element: scrimEl, getRoot, priority })

    const root = getRoot()
    if (root && isTopmostModal(modalId)) {
      const active = document.activeElement
      if (!(active instanceof Node && root.contains(active))) {
        focusInitialTarget(root)
      }
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Tab' || event.defaultPrevented) return
      if (!isTopmostModal(modalId)) return
      const curRoot = getRoot()
      if (!curRoot) return
      trapTabKey(event, curRoot)
    }

    const onFocusIn = (event: FocusEvent) => {
      if (!isTopmostModal(modalId)) return
      const curRoot = getRoot()
      if (!curRoot) return
      const target = event.target
      if (target instanceof Node && curRoot.contains(target)) return
      if (target instanceof Element && target.closest('.toasts')) return
      focusInitialTarget(curRoot)
    }

    document.addEventListener('keydown', onKeyDown)
    document.addEventListener('focusin', onFocusIn)
    return () => {
      effectActiveRef.current = false
      document.removeEventListener('keydown', onKeyDown)
      document.removeEventListener('focusin', onFocusIn)
      unregisterActiveModal(modalId)
      queueMicrotask(() => {
        if (!effectActiveRef.current) {
          restoreOpenerFocus(capturedOpener, scrimEl)
        }
      })
    }
  }, [present, priority, dialogRef])

  return (
    <motion.div
      ref={scrimRef}
      tabIndex={-1}
      className={cx('scrim', align, className)}
      inert={!present}
      style={{ pointerEvents: present ? undefined : 'none' }}
      onMouseDown={e => {
        if (e.target === e.currentTarget) {
          e.stopPropagation()
          onClose()
        }
      }}
      initial={reduce ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={reduce ? instant : fade}
    >
      {children}
    </motion.div>
  )
}

export function Modal({
  title,
  icon,
  onClose,
  children,
  foot,
  wide,
  priority = 0,
}: {
  title: string
  icon?: ReactNode
  onClose: () => void
  children: ReactNode
  foot?: ReactNode
  wide?: boolean
  priority?: number
}) {
  const reduce = useReducedMotion()
  const dialogRef = useRef<HTMLDivElement>(null)
  return (
    <Scrim onClose={onClose} priority={priority} dialogRef={dialogRef}>
      <motion.div
        ref={dialogRef}
        tabIndex={-1}
        className={cx('modal glass', wide && 'wide')}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        initial={reduce ? false : { opacity: 0, scale: 0.96, y: 10 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={reduce ? { opacity: 0 } : { opacity: 0, scale: 0.98, y: 6 }}
        transition={reduce ? instant : spring}
      >
        <header className="mh"><span className="mh-ic">{icon}</span><h3>{title}</h3><span className="grow" /><button className="iconbtn" onClick={onClose} aria-label="关闭"><X size={16} /></button></header>
        <div className="mb">{children}</div>
        {foot && <footer className="mf">{foot}</footer>}
      </motion.div>
    </Scrim>
  )
}

export function Drawer({
  title,
  icon,
  onClose,
  children,
  priority = 0,
}: {
  title: string
  icon?: ReactNode
  onClose: () => void
  children: ReactNode
  priority?: number
}) {
  const reduce = useReducedMotion()
  const dialogRef = useRef<HTMLElement>(null)
  return (
    <Scrim onClose={onClose} align="end" priority={priority} dialogRef={dialogRef}>
      <motion.aside
        ref={dialogRef}
        tabIndex={-1}
        className="drawer glass"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        initial={reduce ? false : { opacity: 0, x: 24 }}
        animate={{ opacity: 1, x: 0 }}
        exit={reduce ? { opacity: 0 } : { opacity: 0, x: 24 }}
        transition={reduce ? instant : spring}
      >
        <ResizeHandle panel="drawer" edge="left" label={`调整${title}抽屉宽度`} />
        <header className="mh"><span className="mh-ic">{icon}</span><h3>{title}</h3><span className="grow" /><button className="iconbtn" onClick={onClose} aria-label="关闭"><X size={16} /></button></header>
        <div className="mb">{children}</div>
      </motion.aside>
    </Scrim>
  )
}

/* 确认框：命令式调用，返回 Promise<boolean> */
interface ConfirmState {
  open: boolean
  title: string
  body: ReactNode
  ok: string
  danger: boolean
  resolve?: (v: boolean) => void
}
type ConfirmOptions = Partial<Omit<ConfirmState, 'open' | 'resolve'>>

export const useConfirm = create<ConfirmState & { ask: (o: ConfirmOptions) => Promise<boolean>; answer: (v: boolean) => void }>((set, get) => ({
  open: false, title: '', body: null, ok: '确定', danger: false,
  ask: o => new Promise(resolve => {
    const previous = get().resolve
    if (previous) previous(false)
    set({ open: true, title: o.title || '确认？', body: o.body ?? null, ok: o.ok || '确定', danger: !!o.danger, resolve })
  }),
  answer: v => set(s => {
    s.resolve?.(v)
    return { open: false, resolve: undefined }
  }),
}))

export function ConfirmHost() {
  const c = useConfirm()
  return (
    <AnimatePresence>
      {c.open && (
        <Modal
          title={c.title}
          priority={10}
          onClose={() => c.answer(false)}
          foot={
            <>
              <button className="btn" data-autofocus="" onClick={() => c.answer(false)}>取消</button>
              <button className={cx('btn', c.danger ? 'solid-danger' : 'primary')} onClick={() => c.answer(true)}>{c.ok}</button>
            </>
          }
        >
          <p className="confirm-body">{c.body}</p>
        </Modal>
      )}
    </AnimatePresence>
  )
}

export function Seg<T extends string>({ value, onChange, options, ariaLabel }: { value: T; onChange: (v: T) => void; options: { id: T; label: ReactNode; icon?: ReactNode }[]; ariaLabel: string }) {
  const reduce = useReducedMotion()
  const indicator = useId()
  return (
    <div className="seg" role="tablist" aria-label={ariaLabel}>
      {options.map(o => (
        <button key={o.id} role="tab" aria-selected={value === o.id} className={cx(value === o.id && 'on')} onClick={() => onChange(o.id)}>
          {value === o.id && <motion.span layoutId={indicator} className="seg-bg" transition={reduce ? instant : spring} />}
          <span className="seg-label">{o.icon}{o.label}</span>
        </button>
      ))}
    </div>
  )
}

export function Slider({
  min,
  max,
  step = 1,
  snapStep,
  precision,
  value,
  onChange,
  suffix,
  label,
}: {
  label?: string
  min: number
  max: number
  step?: number
  snapStep?: number
  precision?: number
  value: number
  onChange: (v: number) => void
  suffix?: string
}) {
  const isInteger = Number.isInteger(step)
  const resolvedSnapStep = snapStep ?? (isInteger && step > 1 ? step : undefined)
  return (
    <div className="slider">
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value} onChange={e => onChange(+e.target.value)} />
      <NumericInput
        aria-label={label}
        min={min}
        max={max}
        snapStep={resolvedSnapStep}
        precision={precision}
        integer={isInteger}
        emptyValue={value}
        value={value}
        onCommit={next => { if (next !== undefined) onChange(next) }}
      />
      {suffix && <span className="dim suf">{suffix}</span>}
    </div>
  )
}

export function Field({ label, hint, children }: { label: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return <label className="field"><span className="fl">{label}{hint && <span className="dim">{hint}</span>}</span>{children}</label>
}

export function Toggle({ on, onChange, children, title, disabled }: { on: boolean; onChange: (v: boolean) => void; children: ReactNode; title?: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={on} disabled={disabled} className={cx('switch', on && 'on')} onClick={() => onChange(!on)} title={title}>
      <span className="knob" />{children}
    </button>
  )
}

export function Empty({ icon, title, text, action }: { icon: ReactNode; title: string; text?: string; action?: ReactNode }) {
  return <div className="empty-state">{icon}<h3>{title}</h3>{text && <p>{text}</p>}{action}</div>
}

export function useTick(ms = 1000, enabled = true) {
  const [t, setT] = useState(0)
  useEffect(() => {
    if (!enabled) return
    const id = window.setInterval(() => setT(v => v + 1), ms)
    return () => window.clearInterval(id)
  }, [ms, enabled])
  return t
}
