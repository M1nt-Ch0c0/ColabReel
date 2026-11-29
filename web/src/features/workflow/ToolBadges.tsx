import { Check, CircleAlert } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useState } from 'react'
import type { AgentTool } from '../../api/types'
import { instant, springSmall } from '../../ui/motion'
import { AGENT_COPY as C, toolLabel } from './agentCopy'

const chat = C.agent

export function ToolBadges({ tools, fresh }: { tools: AgentTool[]; fresh: boolean }) {
  const reduce = useReducedMotion()
  const [expanded, setExpanded] = useState(false)
  const badges: (AgentTool & { count: number })[] = []
  for (const tool of tools) {
    const previous = badges.at(-1)
    if (previous?.name === tool.name && previous.op === tool.op) {
      previous.count++
      previous.ok = previous.ok === false || tool.ok === false ? false
        : previous.ok === null || tool.ok === null ? null : true
    } else {
      badges.push({ ...tool, count: 1 })
    }
  }
  return <div className="agent-tools">
    {(expanded ? badges : badges.slice(0, 4)).map(({ name, op, ok, call_id, count }, index) => {
      const text = toolLabel(name, typeof op === 'string' ? op : undefined)
      return <motion.span key={call_id ?? index} className="tag agent-tool"
        initial={reduce || !fresh ? false : { opacity: 0, scale: .85, x: -4 }}
        animate={{ opacity: 1, scale: 1, x: 0 }} transition={reduce ? instant : { ...springSmall, delay: Math.min(index, 4) * .04 }}>
        <span className="agent-tool-icon">
          <AnimatePresence mode="popLayout" initial={false}>
            <motion.span key={String(ok)} initial={reduce ? false : { opacity: 0, scale: .6 }}
              animate={{ opacity: 1, scale: 1 }} exit={reduce ? { opacity: 0 } : { opacity: 0, scale: .6 }}
              transition={reduce ? instant : springSmall}>
              {ok === null ? <span className="spinner" /> : ok ? <Check size={12} className="tool-ok" />
                : <CircleAlert size={12} className="tool-failed" aria-label={chat.tools.failedAria(text)} role="img" />}
            </motion.span>
          </AnimatePresence>
        </span>
        {text}{count > 1 && <span className="tabular">{chat.tools.repeat(count)}</span>}
      </motion.span>
    })}
    {badges.length > 4 && <button type="button" className="tag agent-more" aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
      {expanded ? chat.collapse : chat.tools.more(badges.length - 4)}
    </button>}
  </div>
}
