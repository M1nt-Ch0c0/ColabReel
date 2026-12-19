import { ArrowUpRight, Check, CircleAlert, Play, Workflow } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { Fragment, useCallback, useMemo, useState } from 'react'
import { api } from '../../../api/client'
import type {
  AgentBlock, AgentCommandCall, AgentRunRequest, AgentTool, ChatImage, Operation, Proposal, RunShotUpdate, SessionTarget,
} from '../../../api/types'
import { useStore } from '../../../store/store'
import { fade, instant, spring, springSmall } from '../../../ui/motion'
import { AGENT_COPY as C, ERROR_ACTION_LABELS, errorCopy, type ErrorAction } from '../agentCopy'
import { AgentQuestionForm } from '../AgentQuestionForm'
import { ChatImages } from '../ChatImages'
import { ChatMarkdown, type StageRefTarget } from '../ChatMarkdown'
import { ConflictBar } from '../ConflictBar'
import { OperationCard } from '../OperationCard'
import { ProposalGroup } from '../ProposalGroup'
import { ToolBadges } from '../ToolBadges'
import { AgentErrorRow, getSecondaryEditorSaveError } from './AgentErrorRow'
import { commandBubbleParts } from './agentHistory'
import { AgentHostApprovalBanner, AgentPlanCard, AgentThinkingBlock } from './AgentProcessBlocks'
import type { AgentBinding, Exchange } from './agentTypes'
import { doesExchangeTargetMatchStage, normalizeSessionTarget } from './sessionTarget'

interface AgentExchangeRowProps {
  item: Exchange
  activeKey: string
  activeToken: string
  binding: AgentBinding
  sessionTarget: SessionTarget
  stageTarget: SessionTarget
  ownedOperations: readonly Operation[]
  locked: boolean
  connected: boolean
  hostHealthySeq: number
  hostDisconnectWatermark: number
  busy: boolean
  stopping: boolean
  syncStalled: boolean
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

type RenderGroup =
  | { kind: 'tools'; tools: AgentTool[]; key: string }
  | { kind: 'block'; block: AgentBlock; index: number; hasFollowingText: boolean }

function groupBlocks(blocks: readonly AgentBlock[]): RenderGroup[] {
  const out: RenderGroup[] = []
  let lastTextIndex = -1
  for (let i = 0; i < blocks.length; i++) {
    if (blocks[i].type === 'text' && (blocks[i] as Extract<AgentBlock, { type: 'text' }>).text.trim()) {
      lastTextIndex = i
    }
  }
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i]
    if (block.type === 'tool') {
      const prev = out.at(-1)
      const { type: _t, ...tool } = block
      if (prev && prev.kind === 'tools') {
        prev.tools.push(tool)
      } else {
        out.push({ kind: 'tools', tools: [tool], key: `tools-${i}` })
      }
    } else {
      out.push({ kind: 'block', block, index: i, hasFollowingText: lastTextIndex > i })
    }
  }
  return out
}

export function AgentExchangeRow({
  item, activeKey, activeToken, binding, sessionTarget, stageTarget, ownedOperations,
  locked, connected, hostHealthySeq, hostDisconnectWatermark, busy, stopping, syncStalled,
  onBeforeWrite, onShotUpdate, onUpdateProposal, onDismissProposal,
  onUpdateOperation, onRefreshOperations, onAmend, onResend, onErrorAction,
  onApplyRecoveredEditor, onRunAction, onOpenRun, onGoToTarget,
}: AgentExchangeRowProps) {
  const reduce = useReducedMotion()
  const rounds = useStore(s => s.rounds)
  const [applyingRecovered, setApplyingRecovered] = useState(false)
  const [confirmLegacyOverwrite, setConfirmLegacyOverwrite] = useState(false)
  const chat = C.agent
  const fresh = item.fresh && !reduce
  const bubbleTransition = reduce ? instant : { ...spring, opacity: fade, scale: springSmall }
  const exchangeTarget = normalizeSessionTarget(item.target ?? sessionTarget)
  const matchesStage = doesExchangeTargetMatchStage({
    exchangeTarget: item.target,
    sessionTarget,
    stageTarget,
  })
  const action = matchesStage ? item.action : null
  const target = action?.step_id && binding.editor.workflow.steps.find(node => node.id === action.step_id && node.enabled)
  const cmdParts = commandBubbleParts(item.user, item.command)
  const secondarySaveError = getSecondaryEditorSaveError(item)
  const showStaleConflict = item.state === 'stale'
    || ((item.state === 'stopped' || item.state === 'error') && item.editor_conflict === true && !item.staleDismissed)
  const needsLegacyConfirm = !!binding.runId && !item.base_revision

  const knownRoundIds = useMemo(() => new Set(rounds.map(r => r.id)), [rounds])

  const handleStageRef = useCallback((refTarget: StageRefTarget) => {
    if (refTarget.kind === 'round') {
      const store = useStore.getState()
      store.setViewing(refTarget.id)
      store.openSheet('lightbox', { id: refTarget.id })
      return
    }
    const detailSection = document.getElementById('workflow-details')
    detailSection?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
  }, [reduce])

  const visibleProposals = useMemo(
    () => (item.proposals ?? []).filter(p => !item.dismissedProposalIds?.includes(p.proposal_id)),
    [item.dismissedProposalIds, item.proposals],
  )
  const proposalsById = useMemo(
    () => new Map(visibleProposals.map(p => [p.proposal_id, p])),
    [visibleProposals],
  )
  const opsById = useMemo(
    () => new Map(ownedOperations.map(op => [op.operation_id, op])),
    [ownedOperations],
  )

  const blocks = item.blocks?.length ? item.blocks : null
  const renderedGroups = useMemo(() => (blocks ? groupBlocks(blocks) : null), [blocks])
  const hasWaitingHostApproval = !!blocks?.some(b => b.type === 'host_approval' && b.state === 'waiting')
  const hasOpenQuestion = !!item.questions?.some(q => !q.outcome)
    || !!blocks?.some(b => b.type === 'question' && !b.outcome)

  const blockQuestionIds = useMemo(
    () => new Set(blocks?.filter((b): b is Extract<AgentBlock, { type: 'question' }> => b.type === 'question').map(b => b.request_id) ?? []),
    [blocks],
  )
  const blockProposalIds = useMemo(
    () => new Set(blocks?.filter((b): b is Extract<AgentBlock, { type: 'proposal' }> => b.type === 'proposal').map(b => b.proposal_id) ?? []),
    [blocks],
  )
  const blockOperationIds = useMemo(
    () => new Set(blocks?.filter((b): b is Extract<AgentBlock, { type: 'operation' }> => b.type === 'operation').map(b => b.operation_id) ?? []),
    [blocks],
  )
  const hasTextBlock = !!blocks?.some(b => b.type === 'text' && b.text.trim())
  const firstVisibleProposalBlockIdx = useMemo(() => {
    if (!blocks) return -1
    return blocks.findIndex(b => b.type === 'proposal' && proposalsById.has(b.proposal_id))
  }, [blocks, proposalsById])

  const remainingQuestions = (item.questions ?? []).filter(q => !blockQuestionIds.has(q.request_id))
  const coalesceProposalsInBlock = visibleProposals.length > 1 && firstVisibleProposalBlockIdx >= 0
  const remainingProposals = coalesceProposalsInBlock
    ? []
    : visibleProposals.filter(p => !blockProposalIds.has(p.proposal_id))
  const remainingOperations = ownedOperations.filter(op => !blockOperationIds.has(op.operation_id))

  return (
    <div className="agent-exchange" data-origin={item.origin ?? undefined}>
      {(item.origin === 'goal' || item.origin === 'host') && (
        <span className="agent-origin">{chat.origin[item.origin]}</span>
      )}
      <motion.div
        className="agent-user"
        data-user-content=""
        data-command={cmdParts ? '' : undefined}
        style={{ originX: 1, originY: 1 }}
        initial={fresh ? { opacity: 0, y: 8, scale: .98 } : false}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={bubbleTransition}
      >
        <ChatImages
          session={activeKey}
          entries={(item.attachments ?? []).map((image, index) => ({
            key: String(index),
            image,
            name: image.name,
            size: image.size,
          }))}
        />
        {cmdParts ? (
          <span style={{ whiteSpace: 'pre-wrap' }}>
            <span className="agent-cmd">{cmdParts.cmd}</span>
            {cmdParts.rest}
          </span>
        ) : (
          <ChatMarkdown text={item.user} />
        )}
      </motion.div>

      {item.instructions && (
        <details className="agent-writing-guide">
          <summary>
            {chat.writingGuide}
            {item.images?.length ? ` · ${chat.writingGuideRefs(item.images.length)}` : ''}
          </summary>
          <div style={{ whiteSpace: 'pre-wrap' }} data-user-content="">
            {[...(item.images ?? []), item.instructions].join('\n')}
          </div>
        </details>
      )}

      {renderedGroups ? (
        <>
          {renderedGroups.map(group => {
            if (group.kind === 'tools') {
              return <ToolBadges key={group.key} tools={group.tools} fresh={!!fresh} />
            }
            const { block, index, hasFollowingText } = group
            if (block.type === 'thinking') {
              return (
                <AgentThinkingBlock
                  key={`thinking-${block.block_id ?? index}`}
                  text={block.text}
                  streaming={item.state === 'working'}
                  hasFollowingText={hasFollowingText}
                />
              )
            }
            if (block.type === 'plan') {
              return <AgentPlanCard key={`plan-${index}`} items={block.items} />
            }
            if (block.type === 'host_approval') {
              return (
                <AgentHostApprovalBanner
                  key={`approval-${index}`}
                  state={block.state}
                  kind={block.kind}
                  summary={block.summary}
                />
              )
            }
            if (block.type === 'question') {
              const latestBatch = item.questions?.find(q => q.request_id === block.request_id) ?? block
              return (
                <AgentQuestionForm
                  key={`q-${block.request_id}`}
                  batch={latestBatch}
                  disabled={item.state !== 'working' || stopping || !connected}
                  onAnswer={answers => api.wf.answerQuestion(activeKey, { turn_id: item.id, request_id: block.request_id, answers })}
                />
              )
            }
            if (block.type === 'text') {
              if (!block.text) return null
              return (
                <motion.div
                  key={`text-${block.block_id ?? index}`}
                  className="agent-answer"
                  data-user-content="answer"
                  initial={fresh ? { opacity: 0, y: 4 } : false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reduce ? instant : fade}
                >
                  <ChatMarkdown text={block.text} onStageRef={handleStageRef} knownRoundIds={knownRoundIds} />
                </motion.div>
              )
            }
            if (block.type === 'proposal') {
              const proposal = proposalsById.get(block.proposal_id)
              if (!proposal) return null
              if (coalesceProposalsInBlock) {
                if (index !== firstVisibleProposalBlockIdx) return null
                return (
                  <Fragment key="prop-group">
                    <ProposalGroup
                      proposals={visibleProposals}
                      stageTarget={stageTarget}
                      animateEntry={!!item.fresh}
                      disabled={locked || !connected || busy || (matchesStage && binding.status === 'running')}
                      beforeWrite={onBeforeWrite}
                      onUpdate={onShotUpdate}
                      onChange={onUpdateProposal}
                      onRegenerateComposer={p => onResend(p.target.instruction, item.attachments)}
                      onDismiss={pid => onDismissProposal(item.id, pid)}
                      onGoToTarget={onGoToTarget}
                    />
                  </Fragment>
                )
              }
              return (
                <Fragment key={`prop-${proposal.proposal_id}`}>
                  <ProposalGroup
                    proposals={[proposal]}
                    stageTarget={stageTarget}
                    animateEntry={!!item.fresh}
                    disabled={locked || !connected || busy || (matchesStage && binding.status === 'running')}
                    beforeWrite={onBeforeWrite}
                    onUpdate={onShotUpdate}
                    onChange={onUpdateProposal}
                    onRegenerateComposer={p => onResend(p.target.instruction, item.attachments)}
                    onDismiss={pid => onDismissProposal(item.id, pid)}
                    onGoToTarget={onGoToTarget}
                  />
                </Fragment>
              )
            }
            if (block.type === 'operation') {
              const operation = opsById.get(block.operation_id)
              if (!operation) return null
              return (
                <OperationCard
                  key={`op-${operation.operation_id}`}
                  operation={operation}
                  update={onUpdateOperation}
                  animateEntry={!!item.fresh}
                  disabled={locked || !connected}
                  reconciling={!syncStalled}
                  onRefresh={onRefreshOperations}
                />
              )
            }
            return null
          })}

          {remainingQuestions.map(batch => (
            <AgentQuestionForm
              key={batch.request_id}
              batch={batch}
              disabled={item.state !== 'working' || stopping || !connected}
              onAnswer={answers => api.wf.answerQuestion(activeKey, { turn_id: item.id, request_id: batch.request_id, answers })}
            />
          ))}

          {!hasTextBlock && item.answer && (
            <motion.div
              className="agent-answer"
              data-user-content="answer"
              initial={fresh ? { opacity: 0, y: 4 } : false}
              animate={{ opacity: 1, y: 0 }}
              transition={reduce ? instant : fade}
            >
              <ChatMarkdown text={item.answer} onStageRef={handleStageRef} knownRoundIds={knownRoundIds} />
            </motion.div>
          )}
        </>
      ) : (
        <>
          {!!item.tools.length && <ToolBadges tools={item.tools} fresh={!!fresh} />}

          {item.questions?.map(batch => (
            <AgentQuestionForm
              key={batch.request_id}
              batch={batch}
              disabled={item.state !== 'working' || stopping || !connected}
              onAnswer={answers => api.wf.answerQuestion(activeKey, { turn_id: item.id, request_id: batch.request_id, answers })}
            />
          ))}

          {item.answer && (
            <motion.div
              className="agent-answer"
              data-user-content="answer"
              initial={fresh ? { opacity: 0, y: 4 } : false}
              animate={{ opacity: 1, y: 0 }}
              transition={reduce ? instant : fade}
            >
              <ChatMarkdown text={item.answer} onStageRef={handleStageRef} knownRoundIds={knownRoundIds} />
            </motion.div>
          )}
        </>
      )}

      {item.applied && (
        <motion.span
          className="tag ok agent-applied"
          initial={fresh ? { opacity: 0, scale: .9 } : false}
          animate={{ opacity: 1, scale: 1 }}
          transition={reduce ? instant : { ...springSmall, delay: .05 }}
        >
          <Check size={12} />
          {item.applied}
        </motion.span>
      )}

      {remainingProposals.length > 0 && (
        <ProposalGroup
          proposals={remainingProposals}
          stageTarget={stageTarget}
          animateEntry={!!item.fresh}
          disabled={locked || !connected || busy || (matchesStage && binding.status === 'running')}
          beforeWrite={onBeforeWrite}
          onUpdate={onShotUpdate}
          onChange={onUpdateProposal}
          onRegenerateComposer={p => onResend(p.target.instruction, item.attachments)}
          onDismiss={pid => onDismissProposal(item.id, pid)}
          onGoToTarget={onGoToTarget}
        />
      )}

      {remainingOperations.map(operation => (
        <OperationCard
          key={operation.operation_id}
          operation={operation}
          update={onUpdateOperation}
          animateEntry={!!item.fresh}
          disabled={locked || !connected}
          reconciling={!syncStalled}
          onRefresh={onRefreshOperations}
        />
      ))}

      <AnimatePresence initial={false}>
        {showStaleConflict && (
          <ConflictBar
            key="stale"
            conflict={{ kind: 'stale' }}
            disabled={locked || busy || !connected}
            onRegenerate={() => {
              onAmend(item.id, { state: item.state === 'stale' ? 'done' : item.state, staleDismissed: true })
              onResend(item.user, item.attachments, item.command ?? undefined)
            }}
            onKeep={() => onAmend(item.id, { state: item.state === 'stale' ? 'done' : item.state, staleDismissed: true })}
          />
        )}
      </AnimatePresence>

      {item.state === 'error' && !item.instructions && (
        <AgentErrorRow
          item={item}
          connected={connected}
          hostHealthySeq={hostHealthySeq}
          hostDisconnectWatermark={hostDisconnectWatermark}
          locked={locked}
          busy={busy}
          onAction={onErrorAction}
        />
      )}

      {secondarySaveError && !item.instructions && (
        <div className="agent-error" role="alert">
          <CircleAlert size={14} />
          <span>
            {confirmLegacyOverwrite
              ? chat.legacyRecoverWarn
              : secondarySaveError.duplicatePrimaryText
                ? chat.editorSaveFailedShort
                : chat.editorSaveFailed(errorCopy(secondarySaveError.code).text)}
          </span>
          {secondarySaveError.hasSnapshot && (
            matchesStage && !binding.workspace ? (
              <div className="agent-links">
                <button
                  type="button" className="mini-link"
                  disabled={locked || busy || applyingRecovered || binding.status === 'running'}
                  onClick={async () => {
                    if (needsLegacyConfirm && !confirmLegacyOverwrite) { setConfirmLegacyOverwrite(true); return }
                    setApplyingRecovered(true)
                    try { await onApplyRecoveredEditor(item, needsLegacyConfirm); setConfirmLegacyOverwrite(false) } finally { setApplyingRecovered(false) }
                  }}
                >
                  {applyingRecovered ? chat.applyingRecoveredEditor : confirmLegacyOverwrite ? chat.confirmOverwriteApply : chat.applyRecoveredEditor}
                </button>
                {confirmLegacyOverwrite && (
                  <button type="button" className="mini-link" disabled={applyingRecovered} onClick={() => setConfirmLegacyOverwrite(false)}>
                    {C.vars.cancel}
                  </button>
                )}
              </div>
            ) : exchangeTarget.kind !== 'none' ? (
              <div className="agent-links">
                <button
                  type="button"
                  className="mini-link"
                  onClick={() => onGoToTarget(exchangeTarget)}
                >
                  <ArrowUpRight size={12} />
                  {chat.context.goToTarget}
                </button>
              </div>
            ) : null
          )}
        </div>
      )}

      {item.state === 'working' && (
        <motion.span
          className="agent-working"
          initial={reduce ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={reduce ? instant : { ...fade, delay: .25 }}
        >
          {!hasOpenQuestion && !hasWaitingHostApproval && <span className="spinner" />}
          {stopping
            ? chat.status.stopping
            : hasOpenQuestion
              ? chat.status.waiting
              : hasWaitingHostApproval
                ? chat.status.waitingHost
                : chat.status.working}
        </motion.span>
      )}

      {item.state === 'stopped' && (
        <span className="agent-stopped">
          {chat.status.stopped}
          {!item.instructions && (
            <button
              type="button"
              className="mini-link"
              disabled={locked || busy || !connected}
              onClick={() => onErrorAction('retry', item)}
            >
              {ERROR_ACTION_LABELS.retry}
            </button>
          )}
        </span>
      )}

      {item.created_run_id && item.created_run_id !== binding.runId && (
        <button type="button" className="btn sm" disabled={locked} onClick={() => onOpenRun(item.created_run_id!)}>
          <Workflow size={13} />
          {chat.openDraft}
        </button>
      )}

      {item.created_run_id && item.created_run_id === binding.runId && !item.applied && (
        <span className="tag ok agent-applied">
          <Check size={12} />
          {chat.draftOpened}
        </span>
      )}

      {action && item.editorToken === activeToken && (!action.step_id || target) && binding.status !== 'running' && (
        <button
          type="button"
          className="btn sm"
          disabled={busy || locked}
          onClick={() => {
            onRunAction(action, item)
            onAmend(item.id, { action: null })
          }}
        >
          <Play size={13} />
          {target
            ? (action.single_step ? chat.run.step : chat.run.from)(target.name.replace(/^\d+[.、]\s*/, ''))
            : binding.status === 'paused'
              ? chat.run.resume
              : chat.run.start}
        </button>
      )}
    </div>
  )
}
