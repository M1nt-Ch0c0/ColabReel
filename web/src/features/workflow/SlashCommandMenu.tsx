import { Blocks, Sparkles, Terminal } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useRef, type ReactNode } from 'react'
import { instant, quick, springSmall } from '../../ui/motion'
import { AGENT_COPY as C, commandSourceLabel } from './agentCopy'
import type { SlashCommand } from './slashCommands'

export interface SlashMenuItem {
  cmd: SlashCommand
  marks: [number, number][]
  disabled: string | null
  recent?: boolean
}

export interface SlashCommandMenuProps {
  id: string
  items: SlashMenuItem[]
  grouped: boolean
  activeIndex: number
  onHover: (index: number) => void
  onPick: (index: number) => void
}

type GroupKey = 'recent' | 'app' | 'host' | 'skill' | 'plugin'

const GROUP_ORDER: readonly GroupKey[] = ['recent', 'app', 'host', 'skill', 'plugin']

function renderHighlighted(name: string, marks: readonly [number, number][]): ReactNode {
  if (!marks.length) return name
  const nodes: ReactNode[] = []
  let cursor = 0
  for (const [start, end] of marks) {
    if (start > cursor) nodes.push(name.slice(cursor, start))
    nodes.push(<mark key={`${start}-${end}`}>{name.slice(start, end)}</mark>)
    cursor = end
  }
  if (cursor < name.length) nodes.push(name.slice(cursor))
  return nodes
}

function groupKeyOf(item: SlashMenuItem): GroupKey {
  if (item.recent) return 'recent'
  const s = item.cmd.source
  if (s === 'app') return 'app'
  if (s === 'skill') return 'skill'
  if (s === 'plugin') return 'plugin'
  return 'host'
}

export function SlashCommandMenu({ id, items, grouped, activeIndex, onHover, onPick }: SlashCommandMenuProps) {
  const reduce = useReducedMotion()
  const listRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const activeEl = listRef.current?.querySelector<HTMLElement>(`[id="${CSS.escape(`${id}-opt-${activeIndex}`)}"]`)
    activeEl?.scrollIntoView({ block: 'nearest' })
  }, [activeIndex, id, items.length])

  function renderOption(item: SlashMenuItem, index: number) {
    const active = index === activeIndex
    const isHost = item.cmd.source !== 'app'
    const Icon = item.cmd.icon ?? (item.cmd.source === 'skill' ? Sparkles : item.cmd.source === 'plugin' ? Blocks : Terminal)
    return (
      <div
        key={`${item.recent ? 'r-' : ''}${item.cmd.name}`}
        id={`${id}-opt-${index}`}
        role="option"
        aria-selected={active}
        aria-disabled={item.disabled ? true : undefined}
        className="agent-slash-item"
        data-active={active ? '' : undefined}
        data-disabled={item.disabled ? '' : undefined}
        onMouseDown={e => e.preventDefault()}
        onMouseEnter={() => onHover(index)}
        onClick={() => { if (!item.disabled) onPick(index) }}
      >
        {active && (
          <motion.span
            layoutId={reduce ? undefined : 'slash-hl'}
            className="agent-slash-hl"
            transition={reduce ? instant : springSmall}
          />
        )}
        <Icon size={16} className="agent-slash-icon" />
        <span className="agent-slash-name" data-user-content={isHost ? '' : undefined}>
          /{renderHighlighted(item.cmd.name, item.marks)}
        </span>
        {item.cmd.argsHint && (
          <span className="agent-slash-args" data-user-content={isHost ? '' : undefined}>
            {item.cmd.argsHint}
          </span>
        )}
        <span className="agent-slash-desc" data-user-content={isHost ? '' : undefined}>
          {item.cmd.description}
        </span>
        {item.disabled ? (
          <span className="agent-slash-disabled">{item.disabled}</span>
        ) : !grouped ? (
          <span className="tag">{commandSourceLabel(item.cmd.source)}</span>
        ) : null}
      </div>
    )
  }

  const sections: { key: GroupKey; entries: { item: SlashMenuItem; index: number }[] }[] = []
  if (grouped && items.length > 0) {
    const buckets = new Map<GroupKey, { item: SlashMenuItem; index: number }[]>()
    items.forEach((item, index) => {
      const k = groupKeyOf(item)
      const list = buckets.get(k)
      if (list) list.push({ item, index })
      else buckets.set(k, [{ item, index }])
    })
    for (const k of GROUP_ORDER) {
      const entries = buckets.get(k)
      if (entries?.length) sections.push({ key: k, entries })
    }
  }

  return (
    <motion.div
      id={id}
      ref={listRef}
      className="agent-slash"
      role="listbox"
      aria-label={C.agent.slash.aria}
      style={{ transformOrigin: 'bottom left' }}
      initial={reduce ? false : { opacity: 0, y: 6, scale: .98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, y: 4, transition: quick }}
      transition={reduce ? instant : springSmall}
      onMouseDown={e => e.preventDefault()}
    >
      {items.length === 0 ? (
        <div className="agent-slash-empty">{C.agent.slash.empty}</div>
      ) : grouped ? (
        sections.map(section => {
          const headingId = `${id}-grp-${section.key}`
          return (
            <div key={section.key} className="agent-slash-group" role="group" aria-labelledby={headingId}>
              <div id={headingId} className="agent-slash-heading">
                {C.agent.slash.groups[section.key]}
              </div>
              {section.entries.map(({ item, index }) => renderOption(item, index))}
            </div>
          )
        })
      ) : (
        items.map((item, index) => renderOption(item, index))
      )}
      <div className="agent-slash-foot">
        <span><kbd className="agent-kbd">↑↓</kbd> {C.agent.slash.foot.move}</span>
        <span><kbd className="agent-kbd">Tab</kbd> {C.agent.slash.foot.complete}</span>
        <span><kbd className="agent-kbd">↵</kbd> {C.agent.slash.foot.run}</span>
        <span><kbd className="agent-kbd">Esc</kbd> {C.agent.slash.foot.close}</span>
      </div>
    </motion.div>
  )
}
