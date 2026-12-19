import { ChevronRight, Sparkles, X } from 'lucide-react'
import type {
  AgentCommandCall, AgentRunRequest, ChatImage, DshStatus, Operation, Proposal, RunShotUpdate, SessionTarget,
} from '../../../api/types'
import { AGENT_COPY as C, type ErrorAction, type Suggestion } from '../agentCopy'
import { AgentConnectGuide } from '../AgentConnectGuide'
import { OperationCard } from '../OperationCard'
import type { SlashCommand } from '../slashCommands'
import { exchangeOperationIds } from './agentHistory'
import { AgentExchangeRow } from './AgentExchangeRow'
import type { AgentBinding, Exchange } from './agentTypes'

interface AgentExchangeListProps {
  conversationReady: boolean
  displayExchanges: readonly Exchange[]
  displayOperations: readonly Operation[]
  leadingUnownedOperations: readonly Operation[]
  trailingUnownedOperations: readonly Operation[]
  operationsById: ReadonlyMap<string, Operation>
  operationOwners: ReadonlyMap<string, string>
  dsh: DshStatus | null
  connected: boolean
  hostHealthySeq: number
  hostDisconnectWatermark: number
  retryingConnect: boolean
  emptyHeading: string
  choices: readonly Suggestion[]
  helpNote: boolean
  commands: readonly SlashCommand[]
  activeKey: string
  activeToken: string
  binding: AgentBinding
  sessionTarget: SessionTarget
  stageTarget: SessionTarget
  locked: boolean
  busy: boolean
  stopping: boolean
  syncStalled: boolean
  onOpenHostSettings: () => void
  onRetryConnect: () => void
  onFillSuggestion: (prompt: string) => void
  onCloseHelpNote: () => void
  onBeforeWrite: (runId?: string) => Promise<boolean>
  onShotUpdate: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  onUpdateProposal: (proposal: Proposal) => void
  onDismissProposal: (exchangeId: string, proposalId: string) => void
  onUpdateOperation: (op: Operation) => void
  onRefreshOperations: () => void
  onAmend: (id: string, patch: Partial<Exchange>) => void
  onResend: (text: string, images?: ChatImage[], command?: AgentCommandCall) => void
  onErrorAction: (action: ErrorAction, item: Exchange) => void
  onApplyRecoveredEditor: (item: Exchange, forceOverwrite?: boolean) => Promise<void>
  onRunAction: (action: AgentRunRequest, item: Exchange) => void
  onOpenRun: (runId: string) => void
  onGoToTarget: (target: SessionTarget) => void
}

export function AgentExchangeList({
  conversationReady, displayExchanges, displayOperations,
  leadingUnownedOperations, trailingUnownedOperations,
  operationsById, operationOwners,
  dsh, connected, hostHealthySeq, hostDisconnectWatermark, retryingConnect, emptyHeading, choices,
  helpNote, commands, activeKey, activeToken, binding, sessionTarget, stageTarget,
  locked, busy, stopping, syncStalled,
  onOpenHostSettings, onRetryConnect, onFillSuggestion, onCloseHelpNote,
  onBeforeWrite, onShotUpdate, onUpdateProposal, onDismissProposal,
  onUpdateOperation, onRefreshOperations, onAmend, onResend, onErrorAction,
  onApplyRecoveredEditor, onRunAction, onOpenRun, onGoToTarget,
}: AgentExchangeListProps) {
  const chat = C.agent

  return (
    <>
      {conversationReady && !displayExchanges.length && !displayOperations.length && (
        dsh !== null && !connected ? (
          <AgentConnectGuide
            onOpenSettings={onOpenHostSettings}
            onRetry={onRetryConnect}
            retrying={retryingConnect}
          />
        ) : (
          <div className="agent-empty">
            <h3>
              <Sparkles size={17} />
              {emptyHeading}
            </h3>
            {choices.map(item => (
              <button
                type="button"
                key={item.label}
                disabled={locked}
                onClick={() => onFillSuggestion(item.prompt)}
              >
                <span>{item.label}</span>
                <ChevronRight size={14} />
              </button>
            ))}
          </div>
        )
      )}

      {leadingUnownedOperations.map(op => (
        <div className="agent-exchange" key={op.operation_id}>
          <OperationCard
            operation={op}
            update={onUpdateOperation}
            animateEntry={false}
            disabled={locked || !connected}
            reconciling={!syncStalled}
            onRefresh={onRefreshOperations}
          />
        </div>
      ))}

      {displayExchanges.map(item => {
        const ownedOperations = exchangeOperationIds(item).flatMap(id => {
          const operation = operationsById.get(id)
          return operationOwners.get(id) === item.id && operation ? [operation] : []
        })

        return (
          <AgentExchangeRow
            key={item.id}
            item={item}
            activeKey={activeKey}
            activeToken={activeToken}
            binding={binding}
            sessionTarget={sessionTarget}
            stageTarget={stageTarget}
            ownedOperations={ownedOperations}
            locked={locked}
            connected={connected}
            hostHealthySeq={hostHealthySeq}
            hostDisconnectWatermark={hostDisconnectWatermark}
            busy={busy}
            stopping={stopping}
            syncStalled={syncStalled}
            onBeforeWrite={onBeforeWrite}
            onShotUpdate={onShotUpdate}
            onUpdateProposal={onUpdateProposal}
            onDismissProposal={onDismissProposal}
            onUpdateOperation={onUpdateOperation}
            onRefreshOperations={onRefreshOperations}
            onAmend={onAmend}
            onResend={onResend}
            onErrorAction={onErrorAction}
            onApplyRecoveredEditor={onApplyRecoveredEditor}
            onRunAction={onRunAction}
            onOpenRun={onOpenRun}
            onGoToTarget={onGoToTarget}
          />
        )
      })}

      {trailingUnownedOperations.map(op => (
        <div className="agent-exchange" key={op.operation_id}>
          <OperationCard
            operation={op}
            update={onUpdateOperation}
            animateEntry={false}
            disabled={locked || !connected}
            reconciling={!syncStalled}
            onRefresh={onRefreshOperations}
          />
        </div>
      ))}

      {helpNote && (
        <div className="agent-note">
          <div className="agent-note-head">
            <b>{chat.note.helpTitle}</b>
            <button type="button" className="iconbtn sm" aria-label={chat.note.close} onClick={onCloseHelpNote}>
              <X size={14} />
            </button>
          </div>
          <div className="agent-note-grid">
            {commands.map(cmd => (
              <div key={cmd.name} className="agent-note-row">
                <span className="mono" data-user-content={cmd.source !== 'app' ? '' : undefined}>/{cmd.name}</span>
                <span data-user-content={cmd.source !== 'app' ? '' : undefined}>{cmd.description}</span>
              </div>
            ))}
          </div>
          <p className="agent-note-foot">{chat.note.shortcutLine}</p>
        </div>
      )}
    </>
  )
}
