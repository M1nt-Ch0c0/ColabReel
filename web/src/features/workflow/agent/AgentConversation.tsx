import { Eye } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import type { MutableRefObject, RefObject, UIEvent } from 'react'
import type {
  AgentCommandCall, AgentRunRequest, AgentSession, ChatImage, DshStatus, Operation, Proposal, RunShotUpdate, WfStep,
} from '../../../api/types'
import { instant, quick, springSmall } from '../../../ui/motion'
import type { StashedSlashDraft } from '../AgentComposer'
import { AGENT_COPY as C, relativeTime, type ErrorAction, type Suggestion } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import type { CommandState, SlashCommand } from '../slashCommands'
import type { useChatImages } from '../useChatImages'
import { AgentComposerBar } from './AgentComposerBar'
import { AgentContextBar } from './AgentContextBar'
import { AgentExchangeList } from './AgentExchangeList'
import { AgentPendingBanner } from './AgentPendingBanner'
import type { AgentBinding, Exchange, PreviewState } from './agentTypes'

export interface AgentConversationProps {
  binding: AgentBinding
  step?: WfStep
  selectedShot?: { id: string; n: number }
  preview: PreviewState | null
  activeKey: string
  activeToken: string
  dsh: DshStatus | null
  connected: boolean
  hostHealthySeq: number
  hostDisconnectWatermark: number
  retryingConnect: boolean
  autoConfirmEnabled: boolean
  conversationReady: boolean
  displayExchanges: readonly Exchange[]
  displayOperations: readonly Operation[]
  opLayout: {
    leadingUnownedOperations: readonly Operation[]
    trailingUnownedOperations: readonly Operation[]
    operationsById: ReadonlyMap<string, Operation>
    operationOwners: ReadonlyMap<string, string>
  }
  carriedIdSet: ReadonlySet<string>
  emptyHeading: string
  choices: readonly Suggestion[]
  helpNote: boolean
  commands: SlashCommand[]
  commandState: CommandState
  locked: boolean
  busy: boolean
  stopping: boolean
  syncStalled: boolean
  pending: PendingAction | null
  drawerOpen: boolean
  clearConfirm: boolean
  scopeResolveError?: boolean
  composer: {
    ref: RefObject<HTMLTextAreaElement | null>
    value: string
    placeholder: string
    disabled: boolean
    submitDisabled?: boolean
    images: ReturnType<typeof useChatImages>
    slashOpen: boolean
    modelOpen: boolean
    modelQuery: string
    onChange: (value: string) => void
    onSubmit: (text: string) => void
    onCommand: (cmd: SlashCommand, args: string) => void
    onStop: () => void
    onSlashOpenChange: (open: boolean) => void
    onModelOpenChange: (open: boolean) => void
    onOpenModelPicker: () => void
    stashedDraftRef?: MutableRefObject<StashedSlashDraft | null>
  }
  scroll: {
    logRef: RefObject<HTMLDivElement | null>
    logContentRef: RefObject<HTMLDivElement | null>
    jump: boolean
    onScroll: (event: UIEvent<HTMLDivElement>) => void
    onScrollToLatest: () => void
  }
  actions: {
    onClearSelection: () => void
    onOpenSettingsTab: () => void
    onOpenHostSettings: () => void
    onRetryConnect: () => void
    onExitPreview: () => void
    onOpenAndContinue: (session: AgentSession) => void
    onFillSuggestion: (prompt: string) => void
    onCloseHelpNote: () => void
    onBeforeWrite: () => Promise<boolean>
    onShotUpdate: (update: RunShotUpdate, output?: Record<string, unknown>) => void
    onUpdateProposal: (proposal: Proposal) => void
    onDismissProposal: (exchangeId: string, proposalId: string) => void
    onUpdateOperation: (op: Operation) => void
    onRefreshOperations: () => void
    onAmend: (id: string, patch: Partial<Exchange>) => void
    onResend: (text: string, images?: ChatImage[], command?: AgentCommandCall) => void
    onErrorAction: (action: ErrorAction, item: Exchange) => void
    onApplyRecoveredEditor: (item: Exchange, forceOverwrite?: boolean) => Promise<void>
    onRunAction: (action: AgentRunRequest) => void
    onOpenRun: (runId: string) => void
    onCancelPending: () => void
    onConfirmPending: () => void
    onCancelClear: () => void
    onConfirmClear: () => void
    onRetryResolveScope?: () => void
  }
}

export function AgentConversation({
  binding, step, selectedShot, preview, activeKey, activeToken, dsh, connected,
  hostHealthySeq, hostDisconnectWatermark,
  retryingConnect, autoConfirmEnabled, conversationReady, displayExchanges, displayOperations,
  opLayout, carriedIdSet, emptyHeading, choices, helpNote, commands, commandState,
  locked, busy, stopping, syncStalled, pending, drawerOpen, clearConfirm, scopeResolveError,
  composer, scroll, actions,
}: AgentConversationProps) {
  const reduce = useReducedMotion()
  const chat = C.agent
  const showOfflineBar = !connected
    && dsh !== null
    && conversationReady
    && (displayExchanges.length > 0 || displayOperations.length > 0)
    && !preview

  return (
    <>
      <AgentContextBar
        workflowName={binding.editor.workflow.name}
        step={step}
        selectedShot={selectedShot}
        preview={preview}
        autoConfirmEnabled={autoConfirmEnabled}
        onClearSelection={actions.onClearSelection}
        onOpenSettings={actions.onOpenSettingsTab}
      />
      <div className="agent-history">
        {preview && (
          <div className="agent-preview-bar">
            <Eye size={14} />
            <span className="agent-preview-title">
              {chat.session.viewingPrefix}
              {preview.session.title ? <span data-user-content="">{preview.session.title}</span> : chat.session.untitled}
              {' · '}
              {relativeTime(preview.session.updated_at)}
            </span>
            <div className="agent-preview-actions">
              {preview.hadNewReply && (
                <span className="agent-preview-new">
                  <span className="badge-dot" />
                  {chat.session.newReply}
                </span>
              )}
              <button type="button" className="btn sm ghost" onClick={actions.onExitPreview}>
                {chat.session.backToCurrent}
              </button>
              {preview.session.run_id && preview.session.run_id !== binding.runId && (
                <button type="button" className="btn sm primary" onClick={() => actions.onOpenAndContinue(preview.session)}>
                  {chat.session.openAndContinue}
                </button>
              )}
            </div>
          </div>
        )}
        <motion.div
          key={preview ? `preview-${preview.session.key}` : activeKey}
          ref={scroll.logRef}
          className="agent-log"
          role="log"
          aria-live="polite"
          aria-label={chat.status.historyAria}
          initial={reduce ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={reduce ? instant : quick}
          onScroll={scroll.onScroll}
        >
          <div ref={scroll.logContentRef} className="agent-log-inner">
            <AgentExchangeList
              conversationReady={conversationReady}
              displayExchanges={displayExchanges}
              displayOperations={displayOperations}
              leadingUnownedOperations={opLayout.leadingUnownedOperations}
              trailingUnownedOperations={opLayout.trailingUnownedOperations}
              operationsById={opLayout.operationsById}
              operationOwners={opLayout.operationOwners}
              carriedIdSet={carriedIdSet}
              preview={preview}
              dsh={dsh}
              connected={connected}
              hostHealthySeq={hostHealthySeq}
              hostDisconnectWatermark={hostDisconnectWatermark}
              retryingConnect={retryingConnect}
              emptyHeading={emptyHeading}
              choices={choices}
              helpNote={helpNote}
              commands={commands}
              activeKey={activeKey}
              activeToken={activeToken}
              binding={binding}
              locked={locked}
              busy={busy}
              stopping={stopping}
              syncStalled={syncStalled}
              onOpenHostSettings={actions.onOpenHostSettings}
              onRetryConnect={actions.onRetryConnect}
              onFillSuggestion={actions.onFillSuggestion}
              onCloseHelpNote={actions.onCloseHelpNote}
              onBeforeWrite={actions.onBeforeWrite}
              onShotUpdate={actions.onShotUpdate}
              onUpdateProposal={actions.onUpdateProposal}
              onDismissProposal={actions.onDismissProposal}
              onUpdateOperation={actions.onUpdateOperation}
              onRefreshOperations={actions.onRefreshOperations}
              onAmend={actions.onAmend}
              onResend={actions.onResend}
              onErrorAction={actions.onErrorAction}
              onApplyRecoveredEditor={actions.onApplyRecoveredEditor}
              onRunAction={actions.onRunAction}
              onOpenRun={actions.onOpenRun}
            />
          </div>
        </motion.div>
        <AnimatePresence>
          {scroll.jump && (
            <motion.button
              type="button"
              className="chip agent-jump"
              initial={reduce ? false : { opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={reduce ? { opacity: 0 } : { opacity: 0, y: 6 }}
              transition={reduce ? instant : springSmall}
              onClick={scroll.onScrollToLatest}
            >
              {chat.status.jumpLatest}
            </motion.button>
          )}
        </AnimatePresence>
      </div>
      <AgentComposerBar
        textareaRef={composer.ref}
        session={activeKey}
        images={composer.images}
        value={composer.value}
        onChange={composer.onChange}
        placeholder={composer.placeholder}
        disabled={composer.disabled}
        submitDisabled={composer.submitDisabled}
        busy={busy}
        stopping={stopping}
        commands={commands}
        commandState={commandState}
        onSubmit={composer.onSubmit}
        onCommand={composer.onCommand}
        onStop={composer.onStop}
        slashOpen={composer.slashOpen}
        onSlashOpenChange={composer.onSlashOpenChange}
        modelOpen={composer.modelOpen}
        onModelOpenChange={composer.onModelOpenChange}
        modelQuery={composer.modelQuery}
        onOpenModelPicker={composer.onOpenModelPicker}
        onOpenHostSettings={actions.onOpenHostSettings}
        onOpenSettingsTab={actions.onOpenSettingsTab}
        stashedDraftRef={composer.stashedDraftRef}
        dsh={dsh}
        banner={
          <AgentPendingBanner
            pending={pending}
            drawerOpen={drawerOpen}
            clearConfirm={clearConfirm}
            showOfflineBar={showOfflineBar}
            scopeResolveError={scopeResolveError}
            onCancelPending={actions.onCancelPending}
            onConfirmPending={actions.onConfirmPending}
            onCancelClear={actions.onCancelClear}
            onConfirmClear={actions.onConfirmClear}
            onOpenHostSettings={actions.onOpenHostSettings}
            onRetryResolveScope={actions.onRetryResolveScope}
          />
        }
      />
    </>
  )
}
