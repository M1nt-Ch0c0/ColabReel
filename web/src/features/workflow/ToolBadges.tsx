import { Check, CircleAlert } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useState } from 'react'
import type { AgentTool } from '../../api/types'
import { expand, instant, springSmall } from '../../ui/motion'
import { AGENT_COPY as C, errorCopy, isToolName, toolLabel } from './agentCopy'

const chat = C.agent

interface GroupedToolBadge extends AgentTool {
  count: number
  entries: AgentTool[]
}

export function ToolBadges({ tools, fresh }: { tools: AgentTool[]; fresh: boolean }) {
  const reduce = useReducedMotion()
  const [expanded, setExpanded] = useState(false)
  const [detailKey, setDetailKey] = useState<string | null>(null)
  const badges: GroupedToolBadge[] = []
  for (const tool of tools) {
    const previous = badges.at(-1)
    if (previous?.name === tool.name && previous.op === tool.op) {
      previous.count++
      previous.entries.push(tool)
      previous.ok = previous.ok === false || tool.ok === false ? false
        : previous.ok === null || tool.ok === null ? null : true
      if (tool.summary) previous.summary = tool.summary
      if (tool.error) previous.error = tool.error
      if (tool.code) previous.code = tool.code
    } else {
      badges.push({ ...tool, count: 1, entries: [tool] })
    }
  }

  const visible = expanded ? badges : badges.slice(0, 4)
  const selectedBadge = detailKey
    ? badges.find((b, i) => (b.call_id ?? `${b.name}:${String(b.op ?? '')}:${i}`) === detailKey)
    : undefined

  return (
    <div className="agent-tools-wrap">
      <div className="agent-tools">
        {visible.map((badge, index) => {
          const { name, op, ok, call_id, count } = badge
          const key = call_id ?? `${name}:${String(op ?? '')}:${index}`
          const text = toolLabel(name, typeof op === 'string' ? op : undefined)
          const external = name !== 'ask_user_question' && !isToolName(name)
          const hasDetail = badge.entries.some(e => !!(e.summary || e.error || (e.ok === false && e.code)))
          const isOpen = detailKey === key

          const inner = (
            <>
              <span className="agent-tool-icon">
                <AnimatePresence mode="popLayout" initial={false}>
                  <motion.span
                    key={String(ok)}
                    initial={reduce ? false : { opacity: 0, scale: .6 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={reduce ? { opacity: 0 } : { opacity: 0, scale: .6 }}
                    transition={reduce ? instant : springSmall}
                  >
                    {ok === null ? <span className="spinner" /> : ok ? <Check size={12} className="tool-ok" />
                      : <CircleAlert size={12} className="tool-failed" aria-label={chat.tools.failedAria(text)} role="img" />}
                  </motion.span>
                </AnimatePresence>
              </span>
              <span data-user-content={external ? '' : undefined}>{text}</span>
              {count > 1 && <span className="tabular">{chat.tools.repeat(count)}</span>}
            </>
          )

          if (hasDetail) {
            return (
              <motion.button
                key={key}
                type="button"
                className="tag agent-tool agent-tool-btn"
                data-running={ok === null ? '' : undefined}
                data-expanded={isOpen ? '' : undefined}
                aria-expanded={isOpen}
                aria-label={`${text} · ${isOpen ? chat.tools.collapse : chat.tools.expand}`}
                initial={reduce || !fresh ? false : { opacity: 0, scale: .85, x: -4 }}
                animate={{ opacity: 1, scale: 1, x: 0 }}
                transition={reduce ? instant : { ...springSmall, delay: Math.min(index, 4) * .04 }}
                onClick={() => setDetailKey(prev => (prev === key ? null : key))}
              >
                {inner}
              </motion.button>
            )
          }

          return (
            <motion.span
              key={key}
              className="tag agent-tool"
              data-running={ok === null ? '' : undefined}
              initial={reduce || !fresh ? false : { opacity: 0, scale: .85, x: -4 }}
              animate={{ opacity: 1, scale: 1, x: 0 }}
              transition={reduce ? instant : { ...springSmall, delay: Math.min(index, 4) * .04 }}
            >
              {inner}
            </motion.span>
          )
        })}
        {badges.length > 4 && (
          <button type="button" className="tag agent-more" aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
            {expanded ? chat.collapse : chat.tools.more(badges.length - 4)}
          </button>
        )}
      </div>
      <AnimatePresence initial={false}>
        {selectedBadge && (
          <motion.div
            key={detailKey}
            className="agent-tool-detail"
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
            transition={reduce ? instant : expand}
          >
            <div className="agent-tool-detail-inner">
              {selectedBadge.entries.map((entry, idx) => {
                const detailText = entry.summary
                  || entry.error
                  || (entry.ok === false && entry.code ? errorCopy(entry.code).text : '')
                if (!detailText) return null
                return (
                  <p key={entry.call_id ?? idx} className={entry.ok === false ? 'tool-detail-err' : undefined} data-user-content="answer">
                    {detailText}
                  </p>
                )
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
