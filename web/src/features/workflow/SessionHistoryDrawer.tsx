import { ChevronLeft, CircleAlert, SquarePen, Trash2 } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import type { AgentSession, SessionTarget } from '../../api/types'
import { cx } from '../../lib/util'
import { useStore } from '../../store/store'
import { expand, fade, instant, quick, spring } from '../../ui/motion'
import { AGENT_COPY as C, relativeTime, sessionGroup, type SessionGroupKey } from './agentCopy'
import { plainSnippet } from './agent/plainSnippet'
import { resolveTargetLabel, sameSessionTarget } from './agent/sessionTarget'

export interface PendingAction {
  kind: 'clear' | 'delete'
  key?: string
}

export interface SessionHistoryDrawerProps {
  id: string
  open: boolean
  backLabel?: string
  stageTarget: SessionTarget
  activeKey: string
  sessions: AgentSession[] | null
  failed: boolean
  pending: PendingAction | null
  onRetry: () => void
  onClose: () => void
  onNew: () => void
  onOpen: (s: AgentSession) => void
  onDelete: (s: AgentSession) => Promise<void>
  onConfirmPending: () => void
  onCancelPending: () => void
}

const GROUP_ORDER: readonly SessionGroupKey[] = ['today', 'yesterday', 'week', 'older']

export function SessionHistoryDrawer({
  id, open, backLabel, stageTarget, activeKey, sessions, failed, pending,
  onRetry, onClose, onNew, onOpen, onDelete, onConfirmPending, onCancelPending,
}: SessionHistoryDrawerProps) {
  const reduce = useReducedMotion()
  const wfRuns = useStore(s => s.wfData?.runs)
  const wfDraft = useStore(s => s.wfDraft)
  const [filterScope, setFilterScope] = useState<'all' | 'here'>('all')
  const [search, setSearch] = useState('')
  const [highlightIndex, setHighlightIndex] = useState(0)
  const [confirmDeleteKey, setConfirmDeleteKey] = useState<string | null>(null)
  const [deletingKey, setDeletingKey] = useState<string | null>(null)
  const drawerRef = useRef<HTMLDivElement>(null)
  const cancelBtnRef = useRef<HTMLButtonElement>(null)
  const listRef = useRef<HTMLUListElement>(null)

  useEffect(() => {
    if (!open) {
      setConfirmDeleteKey(null)
      setSearch('')
    } else {
      requestAnimationFrame(() => {
        drawerRef.current?.focus({ preventScroll: true })
      })
    }
  }, [open])

  useEffect(() => {
    if (confirmDeleteKey) {
      requestAnimationFrame(() => {
        cancelBtnRef.current?.focus({ preventScroll: true })
      })
    }
  }, [confirmDeleteKey])

  const previewByKey = useMemo(() => {
    const map = new Map<string, string>()
    for (const s of sessions ?? []) {
      map.set(s.key, plainSnippet(s.preview))
    }
    return map
  }, [sessions])

  const filtered = useMemo(() => {
    const list = (sessions ?? []).filter(s => !s.background)
    const byTarget = filterScope === 'here'
      ? list.filter(s => sameSessionTarget(s.target, stageTarget))
      : list
    const q = search.trim().toLowerCase()
    if (!q) return byTarget
    return byTarget.filter(s =>
      (s.title || '').toLowerCase().includes(q)
      || (previewByKey.get(s.key) || '').toLowerCase().includes(q),
    )
  }, [sessions, filterScope, stageTarget, search, previewByKey])

  const grouped = useMemo(() => {
    const nowMs = Date.now()
    const map = new Map<SessionGroupKey, AgentSession[]>()
    for (const s of filtered) {
      const g = sessionGroup(s.updated_at, nowMs)
      const arr = map.get(g)
      if (arr) arr.push(s)
      else map.set(g, [s])
    }
    return GROUP_ORDER
      .map(key => ({ key, rows: map.get(key) ?? [] }))
      .filter(section => section.rows.length > 0)
  }, [filtered])

  const flatRows = useMemo(() => grouped.flatMap(g => g.rows), [grouped])

  useEffect(() => {
    if (highlightIndex >= flatRows.length) {
      setHighlightIndex(Math.max(0, flatRows.length - 1))
    }
  }, [flatRows.length, highlightIndex])

  async function runDelete(s: AgentSession) {
    if (deletingKey) return
    setDeletingKey(s.key)
    try {
      await onDelete(s)
      setConfirmDeleteKey(null)
    } finally {
      setDeletingKey(null)
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return
    const targetTag = (event.target as Element | null)?.tagName
    const inInput = targetTag === 'INPUT' || targetTag === 'TEXTAREA'

    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      if (confirmDeleteKey) {
        setConfirmDeleteKey(null)
      } else if (pending) {
        onCancelPending()
      } else {
        onClose()
      }
      return
    }
    if (inInput || confirmDeleteKey || !flatRows.length) return

    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setHighlightIndex(i => (i + 1) % flatRows.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setHighlightIndex(i => (i - 1 + flatRows.length) % flatRows.length)
    } else if (event.key === 'Enter') {
      if (targetTag === 'BUTTON') return
      event.preventDefault()
      const row = flatRows[highlightIndex]
      if (row) onOpen(row)
    } else if (event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault()
      const row = flatRows[highlightIndex]
      if (row && !row.running) setConfirmDeleteKey(row.key)
    }
  }

  const showSearch = (sessions?.length ?? 0) > 8
  let rowCursor = 0

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          ref={drawerRef}
          id={id}
          tabIndex={-1}
          className="agent-sessions"
          role="region"
          aria-label={C.agent.session.title}
          initial={reduce ? false : { x: -12 }}
          animate={{ x: 0 }}
          exit={reduce ? undefined : { x: -8, transition: quick }}
          transition={reduce ? instant : spring}
          onKeyDown={handleKeyDown}
        >
          <div className="agent-sessions-head">
            <button type="button" className="iconbtn sm" aria-label={backLabel ?? C.agent.session.back} onClick={onClose}>
              <ChevronLeft size={16} />
            </button>
            <b>{C.agent.session.title}</b>
            <span className="grow" />
            <button type="button" className="btn sm primary" onClick={onNew}>
              <SquarePen size={13} />
              {C.agent.session.new}
            </button>
          </div>

          <div className="agent-sessions-filter">
            <button
              type="button"
              className={cx('chip', filterScope === 'here' && 'on')}
              aria-pressed={filterScope === 'here'}
              onClick={() => setFilterScope('here')}
            >
              {C.agent.session.here}
            </button>
            <button
              type="button"
              className={cx('chip', filterScope === 'all' && 'on')}
              aria-pressed={filterScope === 'all'}
              onClick={() => setFilterScope('all')}
            >
              {C.agent.session.all}
            </button>
            {showSearch && (
              <input
                type="search"
                value={search}
                aria-label={C.agent.session.search}
                placeholder={C.agent.session.search}
                onChange={e => { setSearch(e.target.value); setHighlightIndex(0) }}
              />
            )}
          </div>

          <AnimatePresence initial={false}>
            {pending && (
              <motion.div
                key="pending-confirm"
                className="agent-confirm-wrap"
                initial={reduce ? false : { height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
                transition={reduce ? instant : expand}
              >
                <div className="warnbox agent-confirm" role="alert">
                  <CircleAlert size={14} />
                  <span className="grow">{C.agent.pending.ask}</span>
                  <div className="agent-confirm-actions">
                    <button type="button" className="btn sm ghost" onClick={onCancelPending}>
                      {C.agent.pending.wait}
                    </button>
                    <button type="button" className="btn sm primary" onClick={onConfirmPending}>
                      {C.agent.pending.confirm[pending.kind]}
                    </button>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {sessions === null && !failed ? (
            <div className="agent-session-skeletons" aria-busy="true">
              <div className="agent-session-skeleton" />
              <div className="agent-session-skeleton" />
              <div className="agent-session-skeleton" />
            </div>
          ) : failed && !sessions ? (
            <div className="agent-sessions-state">
              <div className="agent-error" role="alert">
                <CircleAlert size={14} />
                <span>{C.agent.session.loadFailed}</span>
                <button type="button" className="mini-link" onClick={onRetry}>
                  {C.agent.session.retry}
                </button>
              </div>
            </div>
          ) : flatRows.length === 0 ? (
            <div className="agent-sessions-state">
              <p className="agent-sessions-empty">{C.agent.session.empty}</p>
              <button type="button" className="btn sm primary" onClick={onNew}>
                <SquarePen size={13} />
                {C.agent.session.new}
              </button>
            </div>
          ) : (
            <ul ref={listRef} className="agent-session-list" role="listbox" aria-label={C.agent.session.title}>
              <AnimatePresence initial={false}>
                {grouped.map(section => [
                  <li key={`grp-${section.key}`} className="agent-session-group" role="presentation">
                    {C.agent.session.groups[section.key]}
                  </li>,
                  ...section.rows.map(s => {
                    const idx = rowCursor++
                    const isActive = s.key === activeKey
                    const isHighlighted = idx === highlightIndex
                    const title = s.title || C.agent.session.untitled
                    const previewText = previewByKey.get(s.key) || ''
                    const targetLabel = resolveTargetLabel(s.target, {
                      session: s,
                      wfRuns,
                      wfDraft,
                    }, { withWorkflowPrefix: s.target.kind === 'workflow_run' })
                    const isConfirming = confirmDeleteKey === s.key
                    return (
                      <motion.li
                        key={s.key}
                        role="option"
                        aria-selected={isActive}
                        className="agent-session"
                        data-active={isActive ? '' : undefined}
                        data-running={s.running ? '' : undefined}
                        data-highlighted={isHighlighted ? '' : undefined}
                        initial={reduce ? false : { opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={reduce ? { opacity: 0 } : { opacity: 0, height: 0, transition: expand }}
                        transition={reduce ? instant : { ...fade, delay: Math.min(idx, 5) * 0.02 }}
                        onMouseEnter={() => setHighlightIndex(idx)}
                      >
                        <AnimatePresence mode="wait" initial={false}>
                          {isConfirming ? (
                            <motion.div
                              key="confirm"
                              className="agent-session-confirm"
                              initial={reduce ? false : { height: 0, opacity: 0 }}
                              animate={{ height: 'auto', opacity: 1 }}
                              exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
                              transition={reduce ? instant : expand}
                            >
                              <span>{C.agent.session.removeAsk}</span>
                              <div className="agent-confirm-actions">
                                <button
                                  ref={cancelBtnRef}
                                  type="button"
                                  className="btn sm ghost"
                                  disabled={deletingKey === s.key}
                                  onClick={() => setConfirmDeleteKey(null)}
                                >
                                  {C.agent.session.cancel}
                                </button>
                                <button
                                  type="button"
                                  className="btn sm danger"
                                  disabled={deletingKey === s.key}
                                  onClick={() => void runDelete(s)}
                                >
                                  {C.agent.session.remove}
                                </button>
                              </div>
                            </motion.div>
                          ) : (
                            <div key="row" className="agent-session-row">
                              <div className="agent-session-main" onClick={() => onOpen(s)}>
                                <div className="agent-session-top">
                                  {s.running && <span className="dot busy" />}
                                  <b data-user-content="">{title}</b>
                                  {isActive && <span className="tag run">{C.agent.session.current}</span>}
                                  {s.running && <span className="tag run">{C.agent.session.running}</span>}
                                </div>
                                <div className="agent-session-meta">
                                  <span className="tag" data-user-content={s.target.kind === 'workflow_run' ? '' : undefined}>{targetLabel}</span>
                                  <span>·</span>
                                  <span>{relativeTime(s.updated_at)}</span>
                                  <span>·</span>
                                  <span className="tabular">{C.agent.session.count(s.message_count ?? 0)}</span>
                                  {(s.active_operations ?? 0) > 0 && (
                                    <span className="tag run">{C.agent.session.generating}</span>
                                  )}
                                </div>
                                {previewText && (
                                  <p className="agent-session-preview" data-user-content="">
                                    {previewText}
                                  </p>
                                )}
                              </div>
                              <button
                                type="button"
                                className="iconbtn sm agent-session-del"
                                disabled={!!s.running}
                                aria-label={s.running ? C.agent.session.removeBusy : C.agent.session.removeAria(title)}
                                onClick={e => {
                                  e.stopPropagation()
                                  setConfirmDeleteKey(s.key)
                                }}
                              >
                                <Trash2 size={14} />
                              </button>
                            </div>
                          )}
                        </AnimatePresence>
                      </motion.li>
                    )
                  }),
                ])}
              </AnimatePresence>
            </ul>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  )
}
