import { useEffect, useRef, type RefObject } from 'react'

interface DismissibleLayerEntry {
  readonly id: symbol
  readonly priority: number
  onEscape: (event: KeyboardEvent) => void
}

const dismissibleLayers: DismissibleLayerEntry[] = []
let escapeListenerInstalled = false

function isImeKeyEvent(event: KeyboardEvent): boolean {
  return event.isComposing || event.keyCode === 229 || event.key === 'Process'
}

function getTopmostDismissibleLayer(): DismissibleLayerEntry | undefined {
  let top: DismissibleLayerEntry | undefined
  for (const entry of dismissibleLayers) {
    if (!top || entry.priority >= top.priority) {
      top = entry
    }
  }
  return top
}

function handleDocumentEscape(event: KeyboardEvent): void {
  if (event.key !== 'Escape' || event.defaultPrevented || isImeKeyEvent(event)) return
  const top = getTopmostDismissibleLayer()
  if (!top) return
  const target = event.target
  if (
    target instanceof HTMLInputElement
    && target.dataset.numericInput === 'true'
    && target.dataset.numericDirty === 'true'
  ) {
    return
  }
  event.preventDefault()
  event.stopPropagation()
  event.stopImmediatePropagation()
  top.onEscape(event)
}

function ensureEscapeListener(): void {
  if (escapeListenerInstalled || typeof document === 'undefined') return
  document.addEventListener('keydown', handleDocumentEscape, true)
  escapeListenerInstalled = true
}

function teardownEscapeListenerIfEmpty(): void {
  if (!escapeListenerInstalled || dismissibleLayers.length > 0 || typeof document === 'undefined') return
  document.removeEventListener('keydown', handleDocumentEscape, true)
  escapeListenerInstalled = false
}

/**
 * Register a dismissible overlay or popover on the shared capture-phase Escape stack.
 * Escape always dismisses only the topmost active layer (highest priority, then latest mounted).
 */
export function registerDismissibleLayer(
  onEscape: (event: KeyboardEvent) => void,
  priority = 0,
): () => void {
  const entry: DismissibleLayerEntry = { id: Symbol('dismissible-layer'), priority, onEscape }
  dismissibleLayers.push(entry)
  ensureEscapeListener()
  return () => {
    const index = dismissibleLayers.lastIndexOf(entry)
    if (index >= 0) dismissibleLayers.splice(index, 1)
    teardownEscapeListenerIfEmpty()
  }
}

export function hasActiveDismissibleLayer(): boolean {
  return dismissibleLayers.length > 0
}

export function useDismissibleLayer(
  active: boolean,
  onEscape: (event: KeyboardEvent) => void,
  priority = 0,
): void {
  const onEscapeRef = useRef(onEscape)
  onEscapeRef.current = onEscape

  useEffect(() => {
    if (!active) return
    return registerDismissibleLayer(event => onEscapeRef.current(event), priority)
  }, [active, priority])
}

export interface DismissiblePopoverOptions {
  triggerRef: RefObject<HTMLElement | null>
  contentRef: RefObject<HTMLElement | null>
}

/**
 * Dismiss an open popover on outside pointerdown or topmost Escape.
 * Escape restores focus to the trigger; outside clicks preserve focus on the clicked target.
 */
export function useDismissiblePopover(
  open: boolean,
  onClose: () => void,
  { triggerRef, contentRef }: DismissiblePopoverOptions,
): void {
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  useDismissibleLayer(open, () => {
    onCloseRef.current()
    requestAnimationFrame(() => {
      if (triggerRef.current?.isConnected) triggerRef.current.focus()
    })
  })

  useEffect(() => {
    if (!open) return

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target
      if (!(target instanceof Node)) return
      if (triggerRef.current?.contains(target) || contentRef.current?.contains(target)) return
      onCloseRef.current()
    }

    document.addEventListener('pointerdown', onPointerDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
    }
  }, [open, triggerRef, contentRef])
}
