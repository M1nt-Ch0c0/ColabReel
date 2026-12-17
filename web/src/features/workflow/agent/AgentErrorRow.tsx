import { CircleAlert } from 'lucide-react'
import type { ErrorCode } from '../../../api/types'
import { AGENT_COPY as C, ERROR_ACTION_LABELS, errorCopy, type ErrorAction } from '../agentCopy'
import { isHostRecoveredAfterDisconnect, type Exchange } from './agentTypes'

interface AgentErrorRowProps {
  item: Exchange
  connected: boolean
  hostHealthySeq: number
  hostDisconnectWatermark: number
  preview: boolean
  locked: boolean
  busy: boolean
  onAction: (action: ErrorAction, item: Exchange) => void
}

export interface SecondaryEditorSaveError { code: ErrorCode; hasSnapshot: boolean; duplicatePrimaryText: boolean }

export function getSecondaryEditorSaveError(
  item: Pick<Exchange, 'state' | 'error' | 'error_code' | 'editor_saved' | 'editor_conflict' | 'editor_error_code' | 'editor'>,
): SecondaryEditorSaveError | null {
  if ((item.state !== 'stopped' && item.state !== 'error') || item.editor_conflict === true || item.editor_error_code === 'revision_conflict') return null
  if (item.editor_saved !== false && !item.editor_error_code) return null
  const code: ErrorCode = item.editor_error_code ?? 'internal_error'
  const duplicatePrimaryText = item.state === 'error' && (item.error?.code ?? item.error_code) === code
  return duplicatePrimaryText && !item.editor ? null : { code, hasSnapshot: !!item.editor, duplicatePrimaryText }
}

export function resolveDisconnectReason(
  { code, rawReason, hasToolsOrAnswer, recovered }: { code: unknown; rawReason?: string; hasToolsOrAnswer: boolean; recovered: boolean },
): string | undefined {
  if (code !== 'host_disconnected') return rawReason
  const isMidTurn = rawReason === 'mid_turn_disconnect'
    || (rawReason !== 'host_offline' && rawReason !== 'host_disconnected' && hasToolsOrAnswer)
  return isMidTurn ? (recovered ? 'mid_turn_reconnected' : 'mid_turn_disconnect') : (recovered ? 'host_reconnected' : rawReason)
}

export function AgentErrorRow({
  item, connected, hostHealthySeq, hostDisconnectWatermark, preview, locked, busy, onAction,
}: AgentErrorRowProps) {
  const code = item.error?.code ?? item.error_code
  const rawReason = item.error?.reason ?? item.error_reason ?? undefined
  const recovered = isHostRecoveredAfterDisconnect({
    connected,
    hostHealthySeq,
    hostDisconnectWatermark,
    disconnectedAtSeq: item.error?.disconnectedAtSeq,
  })
  const effectiveReason = resolveDisconnectReason({
    code,
    rawReason,
    hasToolsOrAnswer: item.tools.length > 0 || Boolean(item.answer),
    recovered,
  })
  const info = errorCopy(code, effectiveReason)
  const actions: ErrorAction[] = info.action && info.action !== 'edit' ? [info.action, 'edit'] : ['edit']
  if (code === 'model_error' && !rawReason && connected && !actions.includes('switchModel')) {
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
