import { CircleAlert } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { instant, quick } from '../../../ui/motion'
import { AGENT_COPY as C } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'

interface AgentPendingBannerProps {
  pending: PendingAction | null
  drawerOpen: boolean
  clearConfirm: boolean
  showOfflineBar: boolean
  scopeResolveError?: boolean
  onCancelPending: () => void
  onConfirmPending: () => void
  onCancelClear: () => void
  onConfirmClear: () => void
  onOpenHostSettings: () => void
  onRetryResolveScope?: () => void
}

export function AgentPendingBanner({
  pending, drawerOpen, clearConfirm, showOfflineBar, scopeResolveError,
  onCancelPending, onConfirmPending, onCancelClear, onConfirmClear, onOpenHostSettings,
  onRetryResolveScope,
}: AgentPendingBannerProps) {
  const reduce = useReducedMotion()
  const chat = C.agent
  const bannerTransition = reduce ? instant : quick

  return (
    <AnimatePresence initial={false}>
      {pending && !drawerOpen && (
        <motion.div
          key="busy-pending"
          className="agent-confirm-wrap"
          initial={reduce ? false : { opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={bannerTransition}
        >
          <div className="warnbox agent-confirm" role="alert">
            <CircleAlert size={14} />
            <span className="grow">{chat.pending.ask}</span>
            <div className="agent-confirm-actions">
              <button type="button" className="btn sm ghost" onClick={onCancelPending}>
                {chat.pending.wait}
              </button>
              <button type="button" className="btn sm primary" onClick={onConfirmPending}>
                {chat.pending.confirm[pending.kind]}
              </button>
            </div>
          </div>
        </motion.div>
      )}
      {clearConfirm && !pending && (
        <motion.div
          key="clear-confirm"
          className="agent-confirm-wrap"
          initial={reduce ? false : { opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={bannerTransition}
        >
          <div className="warnbox agent-confirm" role="alert">
            <CircleAlert size={14} />
            <span className="grow">{chat.clear.ask}</span>
            <div className="agent-confirm-actions">
              <button type="button" className="btn sm ghost" onClick={onCancelClear}>
                {chat.clear.cancel}
              </button>
              <button type="button" className="btn sm danger" onClick={onConfirmClear}>
                {chat.clear.confirm}
              </button>
            </div>
          </div>
        </motion.div>
      )}
      {scopeResolveError && onRetryResolveScope && (
        <motion.div
          key="scope-error-bar"
          className="agent-offline"
          role="alert"
          initial={reduce ? false : { opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={bannerTransition}
        >
          <span className="dot bad" />
          <span className="grow">{chat.session.loadFailed}</span>
          <button type="button" className="mini-link" onClick={onRetryResolveScope}>
            {chat.session.retry}
          </button>
        </motion.div>
      )}
      {showOfflineBar && (
        <motion.div
          key="offline-bar"
          className="agent-offline"
          initial={reduce ? false : { opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={bannerTransition}
        >
          <span className="dot bad" />
          <span className="grow">{chat.host.offlineBar}</span>
          <button type="button" className="mini-link" onClick={onOpenHostSettings}>
            {chat.host.offlineAction}
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
