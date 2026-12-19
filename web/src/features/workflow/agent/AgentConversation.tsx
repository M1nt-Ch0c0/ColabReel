import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import type { MutableRefObject, RefObject, UIEvent } from 'react'
import type {
  AgentCommandCall, AgentRunRequest, AgentSession, ChatImage, DshStatus, Operation, Proposal, RunShotUpdate, SessionTarget, WfStep,
} from '../../../api/types'
import { instant, quick, springSmall } from '../../../ui/motion'
import type { StashedSlashDraft } from '../AgentComposer'
import { AGENT_COPY as C, type ErrorAction, type Suggestion } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import type { CommandState, SlashCommand } from '../slashCommands'
import type { useChatImages } from '../useChatImages'
import { AgentComposerBar } from './AgentComposerBar'
import { AgentContextBar } from './AgentContextBar'
import { AgentExchangeList } from './AgentExchangeList'
import { AgentPendingBanner } from './AgentPendingBanner'
import type { AgentBinding, Exchange } from './agentTypes'

export interface AgentConversationProps {
  binding: AgentBinding
  stageTarget: SessionTarget
  activeSession: AgentSession | null
  sessionTarget: SessionTarget
  step?: WfStep
  selectedShot?: { id: string; n: number }
  activeKey: string
  activeToken: string
  dsh: DshStatus | null
  connected: boolean
  hostHealthySeq: number
  hostDisconnectWatermark: number
  retryingConnect: boolean
  autoConfirmEnabled: boolean
  rebindingTarget: boolean
  detachedFromRun?: boolean
  conversationReady: boolean
  displayExchanges: readonly Exchange[]
  displayOperations: readonly Operation[]
  opLayout: {
    leadingUnownedOperations: readonly Operation[]
    trailingUnownedOperations: readonly Operation[]
    operationsById: ReadonlyMap<string, Operation>
    operationOwners: ReadonlyMap<string, string>
  }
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
  sessionLoadError?: boolean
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
    onGoToTarget: (target: SessionTarget) => void
    onRebindToCurrentPage: () => void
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
    onCancelPending: () => void
    onConfirmPending: () => void
    onCancelClear: () => void
    onConfirmClear: () => void
    onRetryLoadSessions?: () => void
  }
}

export function AgentConversation({
  binding, stageTarget, activeSession, sessionTarget, step, selectedShot,
  activeKey, activeToken, dsh, connected,
  hostHealthySeq, hostDisconnectWatermark,
  retryingConnect, autoConfirmEnabled, rebindingTarget, detachedFromRun, conversationReady,
  displayExchanges, displayOperations, opLayout, emptyHeading, choices, helpNote,
  commands, commandState, locked, busy, stopping, syncStalled, pending, drawerOpen,
  clearConfirm, sessionLoadError, composer, scroll, actions,
}: AgentConversationProps) {
  const reduce = useReducedMotion()
  const chat = C.agent
  const showOfflineBar = !connected
    && dsh !== null
    && conversationReady
    && (displayExchanges.length > 0 || displayOperations.length > 0)

  return (
    <>
      <AgentContextBar
        binding={binding}
        stageTarget={stageTarget}
        activeSession={activeSession}
        sessionTarget={sessionTarget}
        exchanges={displayExchanges}
        detachedFromRun={detachedFromRun}
        step={step}
        selectedShot={selectedShot}
        autoConfirmEnabled={autoConfirmEnabled}
        rebindingTarget={rebindingTarget}
        onClearSelection={actions.onClearSelection}
        onOpenSettings={actions.onOpenSettingsTab}
        onGoToTarget={actions.onGoToTarget}
        onRebindToCurrentPage={actions.onRebindToCurrentPage}
      />
      <div className="agent-history">
        <motion.div
          key={activeKey}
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
              sessionTarget={sessionTarget}
              stageTarget={stageTarget}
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
              onGoToTarget={actions.onGoToTarget}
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
            sessionLoadError={sessionLoadError}
            onCancelPending={actions.onCancelPending}
            onConfirmPending={actions.onConfirmPending}
            onCancelClear={actions.onCancelClear}
            onConfirmClear={actions.onConfirmClear}
            onOpenHostSettings={actions.onOpenHostSettings}
            onRetryLoadSessions={actions.onRetryLoadSessions}
          />
        }
      />
    </>
  )
}
