import { ArrowUp, Square } from 'lucide-react'
import { AnimatePresence } from 'motion/react'
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MutableRefObject, type ReactNode, type RefObject } from 'react'
import { useStore } from '../../store/store'
import { useDismissibleLayer } from '../../ui/useDismissiblePopover'
import { AGENT_COPY as C } from './agentCopy'
import { ChatImages } from './ChatImages'
import type { useChatImages } from './useChatImages'
import { SlashCommandMenu, type SlashMenuItem } from './SlashCommandMenu'
import {
  disabledReason, parseSlash, rankCommands, readRecentCommands, recordRecentCommand,
  type CommandState, type SlashCommand,
} from './slashCommands'

export interface StashedSlashDraft {
  text: string
  restoreOnClear: boolean
}

export interface AgentComposerProps {
  textareaRef: RefObject<HTMLTextAreaElement | null>
  value: string
  session: string
  images: ReturnType<typeof useChatImages>
  onChange: (v: string) => void
  placeholder: string
  disabled: boolean
  submitDisabled?: boolean
  busy: boolean
  stopping: boolean
  commands: SlashCommand[]
  commandState: CommandState
  onSubmit: (text: string) => void
  onCommand: (cmd: SlashCommand, args: string) => void
  onStop: () => void
  status: ReactNode
  banner?: ReactNode
  slashOpen: boolean
  suppressSlashAutoOpen?: boolean
  onSlashOpenChange: (open: boolean) => void
  onBeforeSlashOpen?: () => void
  stashedDraftRef?: MutableRefObject<StashedSlashDraft | null>
}

function nextEnabledIndex(items: readonly SlashMenuItem[], start: number, step: 1 | -1): number {
  if (!items.length) return -1
  for (let offset = 1; offset <= items.length; offset++) {
    const idx = (start + offset * step + items.length) % items.length
    if (!items[idx].disabled) return idx
  }
  return start
}

export function AgentComposer({
  textareaRef, value, session, images, onChange, placeholder, disabled, submitDisabled = false, busy, stopping,
  commands, commandState, onSubmit, onCommand, onStop, status, banner,
  slashOpen, suppressSlashAutoOpen = false, onSlashOpenChange, onBeforeSlashOpen,
  stashedDraftRef: externalStashedDraftRef,
}: AgentComposerProps) {
  const toast = useStore(s => s.toast)
  const slashId = useId()
  const formRef = useRef<HTMLFormElement>(null)
  const slashTriggerRef = useRef<HTMLButtonElement>(null)
  const openedByButtonRef = useRef(false)
  const fallbackStashedDraftRef = useRef<StashedSlashDraft | null>(null)
  const stashedDraftRef = externalStashedDraftRef ?? fallbackStashedDraftRef
  const prevSessionRef = useRef(session)
  const dismissedRef = useRef(false)
  const prevSlashOpenRef = useRef(slashOpen)
  const [caret, setCaret] = useState(value.length)
  const [dismissed, setDismissed] = useState(false)
  const [activeIndex, setActiveIndex] = useState(0)
  const [recentVersion, setRecentVersion] = useState(0)
  const hasImages = images.entries.length > 0
  const imagesReady = images.entries.every(entry => entry.image)

  const setDismissedSync = useCallback((next: boolean) => {
    dismissedRef.current = next
    setDismissed(next)
  }, [])

  useEffect(() => {
    setDismissedSync(false)
    openedByButtonRef.current = false
    if (prevSessionRef.current !== session) {
      prevSessionRef.current = session
      stashedDraftRef.current = null
    }
  }, [session, setDismissedSync, stashedDraftRef])

  // Restore any pre-menu draft stashed before completing a button-initiated slash command
  // once command execution clears the temporary '/command' input.
  useEffect(() => {
    const stashed = stashedDraftRef.current
    if (!stashed?.restoreOnClear) return
    if (value === '') {
      stashedDraftRef.current = null
      onChange(stashed.text)
      setCaret(stashed.text.length)
    } else if (!value.trimStart().startsWith('/')) {
      stashed.restoreOnClear = false
    }
  }, [onChange, recentVersion, stashedDraftRef, value])

  const parsed = useMemo(() => parseSlash(value, caret), [value, caret])
  const canMenuFromText = parsed?.mode === 'menu' && !commandState.locked && !commandState.previewing
  const prevCanMenuRef = useRef(canMenuFromText)
  const menuVisible = slashOpen && !commandState.locked && !commandState.previewing

  // Record explicit dismissal synchronously whenever slashOpen transitions true -> false
  // (e.g. switching to ModelPicker or external close) while '/' remains in the textarea.
  if (prevSlashOpenRef.current && !slashOpen) {
    if (canMenuFromText) {
      dismissedRef.current = true
    }
    openedByButtonRef.current = false
  }
  prevSlashOpenRef.current = slashOpen

  useEffect(() => {
    if (!slashOpen && canMenuFromText && dismissedRef.current && !dismissed) {
      setDismissed(true)
    }
  }, [canMenuFromText, dismissed, slashOpen])

  const dismissSlash = useCallback((restoreFocus = false) => {
    const fromButton = openedByButtonRef.current
    openedByButtonRef.current = false
    setDismissedSync(true)
    onSlashOpenChange(false)
    if (restoreFocus) {
      const target = fromButton ? slashTriggerRef.current : textareaRef.current
      requestAnimationFrame(() => {
        if (target?.isConnected) target.focus({ preventScroll: true })
        else if (textareaRef.current?.isConnected) textareaRef.current.focus({ preventScroll: true })
      })
    }
  }, [onSlashOpenChange, setDismissedSync, textareaRef])

  useDismissibleLayer(menuVisible, () => {
    dismissSlash(true)
  }, 20)

  useEffect(() => {
    if (!menuVisible) return
    function handleOutside(event: globalThis.PointerEvent) {
      if (formRef.current?.contains(event.target as Node)) return
      dismissSlash(false)
    }
    document.addEventListener('pointerdown', handleOutside)
    return () => document.removeEventListener('pointerdown', handleOutside)
  }, [dismissSlash, menuVisible])

  useEffect(() => {
    const wasCanMenu = prevCanMenuRef.current
    prevCanMenuRef.current = canMenuFromText
    if (!canMenuFromText) {
      if (dismissedRef.current) setDismissedSync(false)
      if (wasCanMenu && slashOpen && !disabled) {
        openedByButtonRef.current = false
        onSlashOpenChange(false)
      }
      return
    }
    if (!dismissedRef.current && !dismissed && !suppressSlashAutoOpen) {
      if (!slashOpen) {
        openedByButtonRef.current = false
        onBeforeSlashOpen?.()
        onSlashOpenChange(true)
      }
    }
  }, [canMenuFromText, dismissed, disabled, slashOpen, suppressSlashAutoOpen]) // eslint-disable-line react-hooks/exhaustive-deps

  const query = parsed?.mode === 'menu' ? parsed.query : ''
  const grouped = query.trim() === ''

  const menuItems = useMemo<SlashMenuItem[]>(() => {
    void recentVersion
    if (grouped) {
      const recentNames = readRecentCommands()
      const recentItems: SlashMenuItem[] = recentNames
        .map(name => commands.find(c => c.name === name))
        .filter((cmd): cmd is SlashCommand => !!cmd)
        .map(cmd => ({ cmd, marks: [], disabled: disabledReason(cmd, commandState), recent: true }))
      const regularItems: SlashMenuItem[] = commands.map(cmd => ({
        cmd,
        marks: [],
        disabled: disabledReason(cmd, commandState),
      }))
      return [...recentItems, ...regularItems]
    }
    return rankCommands(commands, query).map(({ cmd, marks }) => ({
      cmd,
      marks,
      disabled: disabledReason(cmd, commandState),
    }))
  }, [commands, commandState, grouped, query, recentVersion])

  useEffect(() => {
    if (!menuVisible) return
    const firstEnabled = menuItems.findIndex(item => !item.disabled)
    setActiveIndex(firstEnabled >= 0 ? firstEnabled : 0)
  }, [query, menuVisible]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (activeIndex >= menuItems.length) {
      setActiveIndex(Math.max(0, menuItems.length - 1))
    }
  }, [menuItems.length, activeIndex])

  const argsCommand = useMemo(() => {
    if (parsed?.mode !== 'args') return null
    const lower = parsed.name.toLowerCase()
    return commands.find(c => c.name.toLowerCase() === lower || c.aliases?.some(a => a.toLowerCase() === lower)) ?? null
  }, [parsed, commands])

  const syncLayoutBounds = useCallback(() => {
    const el = textareaRef.current
    const form = formRef.current
    if (!el || !form) return
    const panel = form.closest<HTMLElement>('.workflow-agent')
    const tabBody = form.closest<HTMLElement>('.agent-tab')
    let maxTextarea = 140
    if (panel && tabBody) {
      const contextEl = tabBody.querySelector<HTMLElement>('.agent-context')
      const contextH = contextEl ? contextEl.offsetHeight : 0
      const available = Math.max(0, tabBody.clientHeight - contextH)
      const chromeHeight = Math.max(44, form.offsetHeight - el.offsetHeight)
      const minHistory = available >= 180 ? Math.max(76, Math.floor(available * 0.42)) : Math.floor(available * 0.35)
      const hardMax = Math.max(36, available - chromeHeight - 4)
      maxTextarea = Math.min(140, Math.max(36, Math.min(hardMax, available - chromeHeight - minHistory)))
    }
    const minTextarea = Math.min(44, maxTextarea)
    el.style.maxHeight = `${maxTextarea}px`
    el.style.height = 'auto'
    el.style.height = `${Math.min(maxTextarea, Math.max(minTextarea, el.scrollHeight))}px`

    if (panel) {
      const panelRect = panel.getBoundingClientRect()
      const formRect = form.getBoundingClientRect()
      const headEl = panel.querySelector<HTMLElement>('.agent-head')
      const topBound = headEl ? headEl.getBoundingClientRect().bottom : panelRect.top
      const availableAbove = Math.max(72, Math.floor(formRect.top - topBound - 10))
      form.style.setProperty('--agent-popover-max', `${Math.min(320, availableAbove)}px`)
    }
  }, [textareaRef])

  useLayoutEffect(() => {
    syncLayoutBounds()
  }, [syncLayoutBounds, value, images.entries.length, argsCommand, slashOpen])

  useEffect(() => {
    const form = formRef.current
    const panel = form?.closest<HTMLElement>('.workflow-agent')
    if (!panel && typeof window === 'undefined') return
    const onResize = () => syncLayoutBounds()
    window.addEventListener('resize', onResize)
    let observer: ResizeObserver | undefined
    if (panel && typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(onResize)
      observer.observe(panel)
      if (form) observer.observe(form)
    }
    return () => {
      window.removeEventListener('resize', onResize)
      observer?.disconnect()
    }
  }, [syncLayoutBounds])

  function syncCaret(el: HTMLTextAreaElement) {
    setCaret(el.selectionStart ?? el.value.length)
  }

  function completeCommand(cmd: SlashCommand) {
    if (!stashedDraftRef.current && value.trim().length > 0 && !value.trimStart().startsWith('/')) {
      stashedDraftRef.current = { text: value, restoreOnClear: false }
    }
    const next = `/${cmd.name}${cmd.argsHint ? ' ' : ''}`
    onChange(next)
    setCaret(next.length)
    openedByButtonRef.current = false
    setDismissedSync(true)
    onSlashOpenChange(false)
    requestAnimationFrame(() => {
      const el = textareaRef.current
      if (el) {
        el.focus({ preventScroll: true })
        el.setSelectionRange(next.length, next.length)
      }
    })
  }

  function runCommand(cmd: SlashCommand, args: string) {
    if (hasImages && cmd.source !== 'app') {
      toast(C.agent.composer.imageCommand, 'err')
      return
    }
    if (stashedDraftRef.current) {
      stashedDraftRef.current.restoreOnClear = true
    }
    recordRecentCommand(cmd.name)
    setRecentVersion(v => v + 1)
    openedByButtonRef.current = false
    onSlashOpenChange(false)
    setDismissedSync(false)
    onCommand(cmd, args)
  }

  function pickMenuIndex(index: number) {
    const item = menuItems[index]
    if (!item || item.disabled) return
    if (item.cmd.argsHint) {
      completeCommand(item.cmd)
    } else {
      runCommand(item.cmd, '')
    }
  }

  function submitText(raw: string) {
    const trimmed = raw.trim()
    if (!trimmed && !hasImages) return
    if (trimmed.startsWith('/')) {
      const wsIdx = trimmed.search(/\s/)
      const word = (wsIdx === -1 ? trimmed.slice(1) : trimmed.slice(1, wsIdx)).toLowerCase()
      const args = wsIdx === -1 ? '' : trimmed.slice(wsIdx + 1).trim()
      const match = commands.find(
        c => c.name.toLowerCase() === word || c.aliases?.some(a => a.toLowerCase() === word),
      )
      if (match) {
        const reason = disabledReason(match, commandState)
        if (reason) {
          toast(reason, 'err')
          return
        }
        runCommand(match, args)
        return
      }
    }
    if (disabled || submitDisabled || !imagesReady) return
    stashedDraftRef.current = null
    onSlashOpenChange(false)
    onSubmit(raw)
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return

    if (menuVisible) {
      if (event.key === 'ArrowDown' || (event.ctrlKey && event.key.toLowerCase() === 'n')) {
        event.preventDefault()
        setActiveIndex(idx => nextEnabledIndex(menuItems, idx, 1))
        return
      }
      if (event.key === 'ArrowUp' || (event.ctrlKey && event.key.toLowerCase() === 'p')) {
        event.preventDefault()
        setActiveIndex(idx => nextEnabledIndex(menuItems, idx, -1))
        return
      }
      if (event.key === 'Tab') {
        event.preventDefault()
        const item = menuItems[activeIndex]
        if (item && !item.disabled) completeCommand(item.cmd)
        return
      }
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault()
        if (menuItems.length > 0) pickMenuIndex(activeIndex)
        else submitText(value)
        return
      }
      if (event.key === 'Enter' && event.shiftKey) {
        dismissSlash(false)
        return
      }
    }

    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submitText(value)
    }
  }

  function openSlashByButton() {
    if (commandState.locked || commandState.previewing) return
    if (menuVisible) {
      dismissSlash(false)
      return
    }
    onBeforeSlashOpen?.()
    setDismissedSync(false)
    openedByButtonRef.current = true
    if (!disabled) {
      // Preserve any existing unsent non-command draft instead of overwriting it with '/'.
      if (value === '') {
        onChange('/')
        setCaret(1)
        onSlashOpenChange(true)
        requestAnimationFrame(() => {
          const el = textareaRef.current
          if (el) {
            el.focus({ preventScroll: true })
            el.setSelectionRange(1, 1)
          }
        })
      } else {
        onSlashOpenChange(true)
        requestAnimationFrame(() => {
          textareaRef.current?.focus({ preventScroll: true })
        })
      }
    } else {
      onSlashOpenChange(true)
    }
  }

  const activeOption = menuVisible && menuItems[activeIndex] && !menuItems[activeIndex].disabled
    ? `${slashId}-opt-${activeIndex}`
    : undefined

  return (
    <form
      ref={formRef}
      className="agent-compose"
      onKeyDown={event => {
        if (event.nativeEvent.isComposing || event.keyCode === 229) return
        if (menuVisible && event.key === 'Escape') {
          event.preventDefault()
          event.stopPropagation()
          dismissSlash(true)
          return
        }
        if (!menuVisible && event.key === 'Escape' && stashedDraftRef.current && value.trimStart().startsWith('/')) {
          event.preventDefault()
          event.stopPropagation()
          const restored = stashedDraftRef.current.text
          stashedDraftRef.current = null
          onChange(restored)
          setCaret(restored.length)
          requestAnimationFrame(() => {
            const el = textareaRef.current
            if (el) {
              el.focus({ preventScroll: true })
              el.setSelectionRange(restored.length, restored.length)
            }
          })
        }
      }}
      onSubmit={event => {
        event.preventDefault()
        submitText(value)
      }}
    >
      <AnimatePresence>
        {menuVisible && (
          <SlashCommandMenu
            id={slashId}
            items={menuItems}
            grouped={grouped}
            activeIndex={activeIndex}
            onHover={setActiveIndex}
            onPick={pickMenuIndex}
          />
        )}
      </AnimatePresence>

      {banner}

      <div className="agent-compose-box">
        {!commandState.previewing && <ChatImages session={session} entries={images.entries} remove={images.remove} />}
        <textarea
          ref={textareaRef}
          rows={2}
          maxLength={4000}
          value={value}
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={menuVisible}
          aria-controls={slashId}
          aria-activedescendant={activeOption}
          aria-label={C.agent.composer.aria}
          disabled={disabled}
          placeholder={placeholder}
          onPaste={event => {
            const data = event.clipboardData
            const files = [...data.files]
            if (!files.length) {
              for (const item of data.items) {
                const file = item.kind === 'file' && item.getAsFile()
                if (file) files.push(file)
              }
            }
            if (!files.length) return
            event.preventDefault()
            event.stopPropagation()
            images.paste(files)
            const text = data.getData('text/plain')
            if (text) {
              const el = event.currentTarget
              const start = el.selectionStart
              const remaining = Math.max(0, el.maxLength - (value.length - el.selectionEnd + start))
              const inserted = text.slice(0, remaining)
              onChange(value.slice(0, start) + inserted + value.slice(el.selectionEnd))
              requestAnimationFrame(() => el.setSelectionRange(start + inserted.length, start + inserted.length))
            }
          }}
          onChange={e => {
            const nextVal = e.target.value
            const nextCaret = e.currentTarget.selectionStart ?? nextVal.length
            if (stashedDraftRef.current && !nextVal.trimStart().startsWith('/')) {
              stashedDraftRef.current = null
            }
            setDismissedSync(false)
            onChange(nextVal)
            setCaret(nextCaret)
            if (slashOpen && !parseSlash(nextVal, nextCaret)) {
              openedByButtonRef.current = false
              onSlashOpenChange(false)
            }
          }}
          onClick={e => syncCaret(e.currentTarget)}
          onKeyUp={e => syncCaret(e.currentTarget)}
          onSelect={e => syncCaret(e.currentTarget)}
          onBlur={event => {
            if (event.relatedTarget && formRef.current?.contains(event.relatedTarget as Node)) return
            if (menuVisible) dismissSlash(false)
          }}
          onKeyDown={handleKeyDown}
        />

        {argsCommand && (
          <div className="agent-compose-hint">
            <span className="mono" data-user-content={argsCommand.source !== 'app' ? '' : undefined}>
              /{argsCommand.name}{argsCommand.argsHint ? ` ${argsCommand.argsHint}` : ''}
            </span>
            <span>·</span>
            <span data-user-content={argsCommand.source !== 'app' ? '' : undefined}>
              {argsCommand.description}
            </span>
          </div>
        )}

        <div className="agent-compose-bar">
          {status}
          <span className="grow" />
          <button
            ref={slashTriggerRef}
            type="button"
            className="iconbtn sm agent-slash-trigger"
            aria-label={C.agent.slash.open}
            aria-expanded={menuVisible}
            disabled={commandState.locked || commandState.previewing}
            onClick={openSlashByButton}
          >
            /
          </button>
          {busy ? (
            <button
              type="button"
              className="agent-send"
              aria-label={C.agent.composer.stop}
              disabled={stopping}
              onClick={onStop}
            >
              <Square size={14} />
            </button>
          ) : (
            <button
              type="submit"
              className="agent-send"
              aria-label={C.agent.composer.send}
              disabled={disabled || submitDisabled || !imagesReady || (!value.trim() && !hasImages)}
            >
              <ArrowUp size={17} />
            </button>
          )}
        </div>
      </div>

      <div className="sr-only" aria-live="polite">
        {menuVisible ? C.agent.slash.count(menuItems.length) : ''}
      </div>
    </form>
  )
}
