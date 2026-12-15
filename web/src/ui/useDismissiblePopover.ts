import { useEffect, useRef, type RefObject } from 'react'

const openPopoverStack: symbol[] = []

function removeToken(token: symbol) {
  const index = openPopoverStack.lastIndexOf(token)
  if (index >= 0) openPopoverStack.splice(index, 1)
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

  useEffect(() => {
    if (!open) return
    const token = Symbol('popover')
    openPopoverStack.push(token)

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target
      if (!(target instanceof Node)) return
      if (triggerRef.current?.contains(target) || contentRef.current?.contains(target)) return
      onCloseRef.current()
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      if (openPopoverStack[openPopoverStack.length - 1] !== token) return
      event.preventDefault()
      event.stopPropagation()
      onCloseRef.current()
      requestAnimationFrame(() => {
        if (triggerRef.current?.isConnected) triggerRef.current.focus()
      })
    }

    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      removeToken(token)
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [open, triggerRef, contentRef])
}
