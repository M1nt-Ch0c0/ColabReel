import { Unplug } from 'lucide-react'
import { AGENT_COPY as C } from './agentCopy'

const host = C.agent.host

export interface AgentConnectGuideProps {
  onOpenSettings: () => void
  onRetry: () => void
  retrying: boolean
}

export function AgentConnectGuide({ onOpenSettings, onRetry, retrying }: AgentConnectGuideProps) {
  return (
    <div className="agent-connect">
      <span className="agent-connect-icon"><Unplug size={22} /></span>
      <h3>{host.guideTitle}</h3>
      <p>{host.guideBody}</p>
      <div className="row">
        <button type="button" className="btn sm primary" onClick={onOpenSettings}>
          {host.guideSettings}
        </button>
        <button type="button" className="btn sm" disabled={retrying} onClick={onRetry}>
          {retrying && <span className="spinner" />}
          {host.guideRetry}
        </button>
      </div>
      <span className="agent-working">
        <span className="dot busy" />
        {host.waiting}
      </span>
    </div>
  )
}
