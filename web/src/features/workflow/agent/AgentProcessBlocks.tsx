import { Brain, Check, CheckCircle2, ChevronRight, Circle, ListChecks, ShieldAlert } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import type { AgentPlanItem } from '../../../api/types'
import { expand, fade, instant, quick } from '../../../ui/motion'
import { AGENT_COPY as C } from '../agentCopy'

export function AgentThinkingBlock({
  text,
  streaming,
  hasFollowingText,
}: {
  text: string
  streaming: boolean
  hasFollowingText: boolean
}) {
  const reduce = useReducedMotion()
  const activeThinking = streaming && !hasFollowingText
  const [userToggled, setUserToggled] = useState<boolean | null>(null)
  const [open, setOpen] = useState(activeThinking)

  useEffect(() => {
    if (userToggled !== null) return
    if (activeThinking) setOpen(true)
    else setOpen(false)
  }, [activeThinking, userToggled])

  const isOpen = userToggled !== null ? userToggled : open
  const label = activeThinking ? C.agent.thinking.working : C.agent.thinking.done

  return (
    <div className="agent-thinking" data-streaming={activeThinking ? '' : undefined} data-open={isOpen ? '' : undefined}>
      <button
        type="button"
        className="agent-thinking-toggle"
        aria-expanded={isOpen}
        aria-label={isOpen ? C.agent.thinking.collapse : C.agent.thinking.expand}
        onClick={() => setUserToggled(prev => !(prev ?? open))}
      >
        <span className="agent-thinking-icon">
          {activeThinking ? <span className="spinner" /> : <Brain size={13} />}
        </span>
        <span className="agent-thinking-label">{label}</span>
        <ChevronRight size={13} className="agent-thinking-chevron" />
      </button>
      <AnimatePresence initial={false}>
        {isOpen && text.trim() && (
          <motion.div
            key="body"
            className="agent-thinking-body"
            initial={reduce ? false : { height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
            transition={reduce ? instant : expand}
          >
            <div className="agent-thinking-text" data-user-content="answer">
              {text}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export function AgentPlanCard({ items }: { items: readonly AgentPlanItem[] }) {
  const reduce = useReducedMotion()
  if (!items.length) return null
  const completed = items.filter(item => item.status === 'completed').length

  return (
    <motion.section
      className="agent-plan"
      aria-label={C.agent.plan.title}
      initial={reduce ? false : { opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={reduce ? instant : fade}
    >
      <header className="agent-plan-head">
        <ListChecks size={14} />
        <b>{C.agent.plan.title}</b>
        <span className="grow" />
        <span className="tag tabular">{C.agent.plan.progress(completed, items.length)}</span>
      </header>
      <ul className="agent-plan-list">
        {items.map((item, idx) => {
          const status: 'pending' | 'in_progress' | 'completed' =
            item.status === 'completed' || item.status === 'in_progress' ? item.status : 'pending'
          return (
            <li key={item.id || String(idx)} className="agent-plan-item" data-status={status}>
              <span className="agent-plan-icon" aria-label={C.agent.plan.status[status]} role="img">
                {status === 'completed' ? (
                  <CheckCircle2 size={13} className="plan-ok" />
                ) : status === 'in_progress' ? (
                  <span className="spinner" />
                ) : (
                  <Circle size={12} className="plan-pending" />
                )}
              </span>
              <span className="agent-plan-text" data-user-content="answer">{item.content}</span>
            </li>
          )
        })}
      </ul>
    </motion.section>
  )
}

export function AgentHostApprovalBanner({
  state,
  summary,
}: {
  state: 'waiting' | 'resolved'
  kind?: string | null
  summary?: string | null
}) {
  const reduce = useReducedMotion()
  const waiting = state === 'waiting'
  return (
    <motion.div
      className="agent-host-approval"
      data-state={state}
      role="status"
      initial={reduce ? false : { opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={reduce ? instant : quick}
    >
      <div className="agent-host-approval-head">
        {waiting ? <ShieldAlert size={14} className="approval-warn" /> : <Check size={14} className="approval-ok" />}
        <b>{waiting ? C.agent.hostApproval.waiting : C.agent.hostApproval.resolved}</b>
      </div>
      {summary && <p className="agent-host-approval-summary" data-user-content="answer">{summary}</p>}
      {waiting && <p className="agent-host-approval-hint">{C.agent.hostApproval.waitingHint}</p>}
    </motion.div>
  )
}
