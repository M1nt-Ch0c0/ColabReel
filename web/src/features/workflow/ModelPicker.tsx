import { Check, ChevronDown } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { api, ApiError } from '../../api/client'
import type { DshStatus } from '../../api/types'
import { useStore } from '../../store/store'
import { instant, quick, springSmall } from '../../ui/motion'
import { useDismissibleLayer } from '../../ui/useDismissiblePopover'
import { AGENT_COPY as C, errorCopy } from './agentCopy'
import { matchModel } from './slashCommands'

export interface ModelPickerProps {
  dsh: DshStatus | null
  open: boolean
  onOpenChange: (open: boolean) => void
  initialQuery?: string
  onOpenSettings: () => void
}

interface FlatOption {
  provider: string
  providerName: string
  model: string
  label: string
}

const COMPACT_SHEET_THRESHOLD_PX = 180

export function ModelPicker({ dsh, open, onOpenChange, initialQuery = '', onOpenSettings }: ModelPickerProps) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const pickerId = useId()
  const wrapRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const pickerRef = useRef<HTMLDivElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const returnFocusRef = useRef<HTMLElement | null>(null)
  const [query, setQuery] = useState(initialQuery)
  const [activeIndex, setActiveIndex] = useState(0)
  const [switchingKey, setSwitchingKey] = useState<string | null>(null)
  const [maxPickerHeight, setMaxPickerHeight] = useState<number>()
  const [sheetFallback, setSheetFallback] = useState(false)

  const restoreTriggerFocus = useCallback(() => {
    const target = triggerRef.current?.isConnected
      ? triggerRef.current
      : returnFocusRef.current?.isConnected
        ? returnFocusRef.current
        : null
    requestAnimationFrame(() => {
      target?.focus({ preventScroll: true })
    })
  }, [])

  const closeAndRestoreFocus = useCallback(() => {
    onOpenChange(false)
    restoreTriggerFocus()
  }, [onOpenChange, restoreTriggerFocus])

  useDismissibleLayer(open, closeAndRestoreFocus, 20)

  useLayoutEffect(() => {
    if (!open) {
      setSheetFallback(false)
      return
    }
    const measure = () => {
      const wrap = wrapRef.current
      const form = wrap?.closest<HTMLElement>('.agent-compose')
      const panel = wrap?.closest<HTMLElement>('.workflow-agent')
      if (!form || !panel) return
      const panelRect = panel.getBoundingClientRect()
      const formRect = form.getBoundingClientRect()
      const headEl = panel.querySelector<HTMLElement>('.agent-head')
      const topBound = headEl ? headEl.getBoundingClientRect().bottom : panelRect.top
      const availableAbove = Math.floor(formRect.top - topBound - 10)
      if (availableAbove < COMPACT_SHEET_THRESHOLD_PX) {
        setSheetFallback(true)
        const viewportMax = typeof window !== 'undefined'
          ? Math.max(180, Math.min(320, window.innerHeight - 16))
          : 280
        setMaxPickerHeight(viewportMax)
      } else {
        setSheetFallback(false)
        setMaxPickerHeight(Math.min(320, availableAbove))
      }
    }
    measure()
    window.addEventListener('resize', measure)
    const panel = wrapRef.current?.closest<HTMLElement>('.workflow-agent')
    const form = wrapRef.current?.closest<HTMLElement>('.agent-compose')
    let observer: ResizeObserver | undefined
    if (typeof ResizeObserver !== 'undefined' && (panel || form)) {
      observer = new ResizeObserver(measure)
      if (panel) observer.observe(panel)
      if (form) observer.observe(form)
    }
    return () => {
      window.removeEventListener('resize', measure)
      observer?.disconnect()
    }
  }, [open])

  const routableSet = useMemo(() => new Set(dsh?.routable_providers ?? []), [dsh?.routable_providers])
  const groups = useMemo(
    () => (dsh?.groups ?? []).filter(g => routableSet.has(g.id) && g.models.length > 0),
    [dsh?.groups, routableSet],
  )

  const totalModels = useMemo(() => groups.reduce((sum, g) => sum + g.models.length, 0), [groups])
  const showSearch = totalModels > 8 || !!initialQuery

  const filteredGroups = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) {
      return groups.map(g => ({
        id: g.id,
        name: g.name,
        models: g.models.map(m => ({ id: m.id, name: m.name || m.id })),
      }))
    }
    const matched = matchModel(groups, dsh?.routable_providers ?? [], query)
    const matchedSet = new Set(matched.map(m => `${m.provider}::${m.model}`))
    return groups
      .map(g => ({
        id: g.id,
        name: g.name,
        models: g.models
          .filter(m => matchedSet.has(`${g.id}::${m.id}`))
          .map(m => ({ id: m.id, name: m.name || m.id })),
      }))
      .filter(g => g.models.length > 0)
  }, [groups, dsh?.routable_providers, query])

  const flatOptions = useMemo<FlatOption[]>(() => {
    const rows: FlatOption[] = []
    for (const g of filteredGroups) {
      for (const m of g.models) {
        rows.push({ provider: g.id, providerName: g.name, model: m.id, label: m.name })
      }
    }
    return rows
  }, [filteredGroups])

  const latestPickerDataRef = useRef({ groups, dsh, showSearch })
  latestPickerDataRef.current = { groups, dsh, showSearch }

  useEffect(() => {
    if (!open) return
    if (document.activeElement instanceof HTMLElement && !pickerRef.current?.contains(document.activeElement)) {
      returnFocusRef.current = document.activeElement
    }
    const { groups: currentGroups, dsh: currentDsh, showSearch: canSearch } = latestPickerDataRef.current
    setQuery(initialQuery)
    const q = initialQuery.trim().toLowerCase()
    const initialList: FlatOption[] = []
    if (!q) {
      for (const g of currentGroups) {
        for (const m of g.models) {
          initialList.push({ provider: g.id, providerName: g.name, model: m.id, label: m.name || m.id })
        }
      }
    } else {
      const matched = matchModel(currentGroups, currentDsh?.routable_providers ?? [], initialQuery)
      const matchedSet = new Set(matched.map(m => `${m.provider}::${m.model}`))
      for (const g of currentGroups) {
        for (const m of g.models) {
          if (matchedSet.has(`${g.id}::${m.id}`)) {
            initialList.push({ provider: g.id, providerName: g.name, model: m.id, label: m.name || m.id })
          }
        }
      }
    }
    const currentIdx = initialList.findIndex(
      opt => opt.provider === currentDsh?.default_model?.provider && opt.model === currentDsh?.default_model?.model,
    )
    setActiveIndex(currentIdx >= 0 ? currentIdx : 0)
    requestAnimationFrame(() => {
      if (canSearch) searchRef.current?.focus({ preventScroll: true })
      else listRef.current?.focus({ preventScroll: true })
    })
  }, [open, initialQuery])

  useEffect(() => {
    if (activeIndex >= flatOptions.length) setActiveIndex(Math.max(0, flatOptions.length - 1))
  }, [flatOptions.length, activeIndex])

  useEffect(() => {
    if (!open) return
    const activeEl = listRef.current?.querySelector<HTMLElement>(
      `[id="${CSS.escape(`${pickerId}-opt-${activeIndex}`)}"]`,
    )
    activeEl?.scrollIntoView({ block: 'nearest' })
  }, [open, activeIndex, pickerId])

  useEffect(() => {
    if (!open) return
    function handleOutside(event: globalThis.PointerEvent) {
      const target = event.target as Element | null
      if (!target) return
      if (
        wrapRef.current?.contains(target)
        || pickerRef.current?.contains(target)
        || target.closest('.agent-status')
      ) {
        return
      }
      onOpenChange(false)
    }
    document.addEventListener('pointerdown', handleOutside)
    return () => document.removeEventListener('pointerdown', handleOutside)
  }, [open, onOpenChange])

  async function selectOption(opt: FlatOption) {
    const key = `${opt.provider}::${opt.model}`
    if (switchingKey) return
    setSwitchingKey(key)
    try {
      const next = await api.wf.selectDshModel(opt.provider, opt.model)
      useStore.getState().setDshStatus(next)
      toast(C.agent.model.switched(`${opt.providerName} · ${opt.label}`), 'ok')
      closeAndRestoreFocus()
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    } finally {
      setSwitchingKey(null)
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      closeAndRestoreFocus()
      return
    }
    if (!flatOptions.length) return
    if (event.key === 'ArrowDown' || (event.ctrlKey && event.key.toLowerCase() === 'n')) {
      event.preventDefault()
      setActiveIndex(idx => (idx + 1) % flatOptions.length)
    } else if (event.key === 'ArrowUp' || (event.ctrlKey && event.key.toLowerCase() === 'p')) {
      event.preventDefault()
      setActiveIndex(idx => (idx - 1 + flatOptions.length) % flatOptions.length)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      const opt = flatOptions[activeIndex]
      if (opt) void selectOption(opt)
    }
  }

  const showChip = !!dsh?.connected && !!dsh.default_model?.model
  const selectedModel = dsh?.default_model
  const provider = groups.find(g => g.id === selectedModel?.provider)
  const modelName = provider?.models.find(m => m.id === selectedModel?.model)?.name || selectedModel?.model || ''
  const sameName = groups.some(g => g.id !== provider?.id && g.models.some(m => m.id === selectedModel?.model || m.name === modelName))
  const providerName = provider?.name || selectedModel?.provider
  const fullName = providerName ? `${providerName} · ${modelName}` : modelName
  const activeOptionId = flatOptions[activeIndex] ? `${pickerId}-opt-${activeIndex}` : undefined

  let optionCursor = 0

  const pickerPopover = (
    <AnimatePresence>
      {open && (
        <motion.div
          ref={pickerRef}
          className="agent-picker"
          data-sheet={sheetFallback ? '' : undefined}
          style={{ transformOrigin: 'bottom left', ...(maxPickerHeight ? { maxHeight: maxPickerHeight } : {}) }}
          initial={reduce ? false : { opacity: 0, y: 6, scale: .98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={reduce ? { opacity: 0 } : { opacity: 0, y: 4, transition: quick }}
          transition={reduce ? instant : springSmall}
          onMouseDown={e => {
            if ((e.target as Element).tagName !== 'INPUT') e.preventDefault()
          }}
        >
          {showSearch && (
            <div className="agent-picker-search">
              <input
                ref={searchRef}
                type="search"
                role="combobox"
                aria-autocomplete="list"
                aria-expanded={true}
                aria-controls={pickerId}
                aria-activedescendant={activeOptionId}
                aria-label={C.agent.model.search}
                placeholder={C.agent.model.search}
                value={query}
                onChange={e => { setQuery(e.target.value); setActiveIndex(0) }}
                onKeyDown={handleKeyDown}
              />
            </div>
          )}
          <div
            ref={listRef}
            id={pickerId}
            className="agent-picker-list"
            role="listbox"
            tabIndex={showSearch ? undefined : -1}
            aria-label={C.agent.model.listAria}
            aria-activedescendant={showSearch ? undefined : activeOptionId}
            onKeyDown={showSearch ? undefined : handleKeyDown}
          >
            {filteredGroups.length === 0 ? (
              <div className="agent-picker-empty">{C.agent.model.empty}</div>
            ) : (
              filteredGroups.map(group => (
                <div key={group.id} className="agent-picker-group" role="group" aria-labelledby={`${pickerId}-g-${group.id}`}>
                  <div id={`${pickerId}-g-${group.id}`} className="agent-picker-heading" data-user-content="">
                    {group.name}
                  </div>
                  {group.models.map(m => {
                    const idx = optionCursor++
                    const active = idx === activeIndex
                    const selected = dsh?.default_model?.provider === group.id && dsh?.default_model?.model === m.id
                    const key = `${group.id}::${m.id}`
                    const switching = switchingKey === key
                    return (
                      <div
                        key={key}
                        id={`${pickerId}-opt-${idx}`}
                        role="option"
                        aria-selected={selected}
                        className="agent-picker-item"
                        data-active={active ? '' : undefined}
                        onMouseEnter={() => setActiveIndex(idx)}
                        onClick={() => void selectOption({ provider: group.id, providerName: group.name, model: m.id, label: m.name })}
                      >
                        <span className="agent-picker-check">
                          {switching ? <span className="spinner" /> : selected ? <Check size={14} /> : null}
                        </span>
                        <span className="agent-picker-name" data-user-content="">{m.name}</span>
                      </div>
                    )
                  })}
                </div>
              ))
            )}
          </div>
          <div className="agent-picker-foot">
            <button
              type="button"
              className="mini-link"
              onClick={() => {
                onOpenChange(false)
                onOpenSettings()
              }}
            >
              {C.agent.model.more}
            </button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )

  return (
    <div ref={wrapRef} className="agent-model-wrap">
      {showChip && (
        <button
          ref={triggerRef}
          type="button"
          className="agent-model"
          aria-haspopup="listbox"
          aria-expanded={open}
          aria-label={C.agent.model.aria(fullName)} title={fullName}
          onClick={() => onOpenChange(!open)}
        >
          <span className="agent-model-label" data-user-content=""><span>{modelName}</span>{sameName && <small>{providerName}</small>}</span>
          <ChevronDown size={12} />
        </button>
      )}
      {sheetFallback && typeof document !== 'undefined'
        ? createPortal(pickerPopover, document.body)
        : pickerPopover}
    </div>
  )
}
