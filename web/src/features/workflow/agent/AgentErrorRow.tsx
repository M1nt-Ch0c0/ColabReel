import { CircleAlert } from 'lucide-react'
import { AGENT_COPY as C, ERROR_ACTION_LABELS, errorCopy, type ErrorAction } from '../agentCopy'
import type { Exchange } from './agentTypes'

interface AgentErrorRowProps {
  item: Exchange
  connected: boolean
  preview: boolean
  locked: boolean
  busy: boolean
  onAction: (action: ErrorAction, item: Exchange) => void
}

export function AgentErrorRow({ item, connected, preview, locked, busy, onAction }: AgentErrorRowProps) {
  const code = item.error?.code ?? item.error_code
  const reason = item.error?.reason
  const info = errorCopy(code, reason)
  const actions: ErrorAction[] = info.action && info.action !== 'edit' ? [info.action, 'edit'] : ['edit']
  if (code === 'model_error' && !reason && connected && !actions.includes('switchModel')) {
    actions.splice(1, 0, 'switchModel')
  }

  return (
    <div className="agent-error" role="alert">
      <CircleAlert size={14} />
      <span>{item.error?.unsaved ? C.agent.unsaved : info.text}</span>
      {!preview && (
        <div className="agent-links">
          {actions.slice(0, 2).map(act => (
            <button
              type="button"
              key={act}
              className="mini-link"
              disabled={locked || (busy && (act === 'retry' || act === 'regenerate'))}
              onClick={() => onAction(act, item)}
            >
              {ERROR_ACTION_LABELS[act]}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
