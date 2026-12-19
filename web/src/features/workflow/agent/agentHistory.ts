import type {
  AgentBlock, AgentCommandCall, AgentPlanItem, AgentQuestionBatch, AgentTool,
  Operation, Proposal, SavedAgentExchange,
} from '../../../api/types'
import type { Exchange } from './agentTypes'

export const RECENT_EXCHANGES_CAP = 60

export interface MergeHistoryOptions {
  activeStreamingTurnId?: string | null
  reconcileTurnIds?: ReadonlySet<string>
  unresolvedDetachedIds?: ReadonlySet<string>
  pendingQuestion?: AgentQuestionBatch | null
}

export function appendOrUpdateTextBlock(
  blocks: readonly AgentBlock[] | undefined,
  blockType: 'text' | 'thinking',
  text: string,
  blockId?: string | null,
  replace = false,
): AgentBlock[] {
  const list = blocks ? [...blocks] : []
  if (blockId) {
    for (let i = list.length - 1; i >= 0; i--) {
      const b = list[i]
      if (b.type === blockType && b.block_id === blockId) {
        list[i] = { ...b, text: replace ? text : b.text + text }
        return list
      }
    }
  } else if (list.length > 0) {
    const last = list[list.length - 1]
    if (last.type === blockType && !last.block_id) {
      list[list.length - 1] = { ...last, text: replace ? text : last.text + text }
      return list
    }
  }
  const entry: AgentBlock = blockId
    ? { type: blockType, text, block_id: blockId }
    : { type: blockType, text }
  list.push(entry)
  return list
}

export function upsertToolBlock(
  blocks: readonly AgentBlock[] | undefined,
  tool: AgentTool,
  operationIds: readonly string[] = [],
): AgentBlock[] {
  const list = blocks ? [...blocks] : []
  const toolBlock: AgentBlock = { type: 'tool', ...tool }
  const idx = tool.call_id
    ? list.findIndex(b => b.type === 'tool' && b.call_id === tool.call_id)
    : -1
  if (idx < 0) list.push(toolBlock)
  else list[idx] = toolBlock
  for (const oid of operationIds) {
    if (!list.some(b => b.type === 'operation' && b.operation_id === oid)) {
      list.push({ type: 'operation', operation_id: oid })
    }
  }
  return list
}

export function upsertPlanBlock(
  blocks: readonly AgentBlock[] | undefined,
  items: readonly AgentPlanItem[],
): AgentBlock[] {
  const list = blocks ? [...blocks] : []
  const cloned = items.map(item => ({ ...item }))
  if (list.length > 0 && list[list.length - 1].type === 'plan') {
    list[list.length - 1] = { type: 'plan', items: cloned }
  } else {
    list.push({ type: 'plan', items: cloned })
  }
  return list
}

export function upsertHostApprovalBlock(
  blocks: readonly AgentBlock[] | undefined,
  approval: { state: 'waiting' | 'resolved'; kind?: string | null; summary?: string | null },
): AgentBlock[] {
  const list = blocks ? [...blocks] : []
  if (approval.state === 'resolved') {
    for (let i = list.length - 1; i >= 0; i--) {
      const b = list[i]
      if (b.type === 'host_approval' && b.state === 'waiting') {
        list[i] = { ...b, ...approval }
        return list
      }
    }
  }
  list.push({ type: 'host_approval', ...approval })
  return list
}

export function upsertQuestionBlock(
  blocks: readonly AgentBlock[] | undefined,
  batch: AgentQuestionBatch,
): AgentBlock[] {
  const list = blocks ? [...blocks] : []
  const idx = list.findIndex(b => b.type === 'question' && b.request_id === batch.request_id)
  const block: AgentBlock = { type: 'question', ...batch }
  if (idx < 0) list.push(block)
  else list[idx] = block
  return list
}

export function resolveQuestionBlock(
  blocks: readonly AgentBlock[] | undefined,
  requestId: string,
  outcome: AgentQuestionBatch['outcome'],
  answers: AgentQuestionBatch['answers'],
): AgentBlock[] | undefined {
  if (!blocks?.length) return blocks ? [...blocks] : undefined
  let changed = false
  const next = blocks.map(b => {
    if (b.type !== 'question' || b.request_id !== requestId) return b
    changed = true
    return { ...b, outcome, ...(answers !== undefined ? { answers } : {}) }
  })
  return changed ? next : [...blocks]
}

export function cancelOpenQuestionBlocks(blocks: readonly AgentBlock[] | undefined): AgentBlock[] | undefined {
  if (!blocks?.length) return blocks ? [...blocks] : undefined
  let changed = false
  const next = blocks.map(b => {
    if (b.type !== 'question' || b.outcome) return b
    changed = true
    return { ...b, outcome: 'cancelled' as const }
  })
  return changed ? next : [...blocks]
}

export function exchangeOperationIds(exchange: Pick<SavedAgentExchange, 'operation_ids' | 'operation_id'>): string[] {
  if (exchange.operation_ids?.length) return exchange.operation_ids
  return exchange.operation_id ? [exchange.operation_id] : []
}

export function savedProposals(saved: Proposal[] | undefined, local: Proposal[] | undefined): Proposal[] | undefined {
  if (!saved || !local) return local ?? saved
  const merged = new Map(local.map(proposal => [proposal.proposal_id, proposal]))
  for (const proposal of saved) {
    const current = merged.get(proposal.proposal_id)
    if (current?.status === 'undone') continue
    if (current && current.status !== 'pending' && proposal.status === 'pending') continue
    merged.set(proposal.proposal_id, proposal)
  }
  return [...merged.values()]
}

export function turnHistory(rows: readonly Exchange[]): { role: 'user' | 'assistant'; text: string }[] {
  const items: { role: 'user' | 'assistant'; text: string }[] = []
  for (const row of rows) {
    if (row.state !== 'done' || row.background) continue
    const user = row.user.trim().slice(0, 3000)
    if (user) items.push({ role: 'user', text: user })
    const answer = row.answer.trim().slice(0, 3000)
    if (answer) items.push({ role: 'assistant', text: answer })
  }
  return items.slice(-12)
}

/**
 * Render structured command bubble only when an explicit persisted `AgentCommandCall` is attached,
 * preventing ordinary leading-slash file paths (e.g. `/workspace/a.png`) from being misclassified.
 */
export function commandBubbleParts(
  user: string,
  command?: AgentCommandCall | null,
): { cmd: string; rest: string } | null {
  if (!command?.name) return null
  const cmd = command.name.startsWith('/') ? command.name : `/${command.name}`
  if (user.startsWith(cmd) && (user.length === cmd.length || /\s/.test(user[cmd.length]))) {
    return { cmd, rest: user.slice(cmd.length) }
  }
  return { cmd, rest: command.args ? ` ${command.args}` : '' }
}

/**
 * Normalize persisted editor failure/conflict outcomes on server-completed exchanges so
 * initial load, SSE sync, reconnect, and preview never erase unsaved workflow edit errors.
 */
export function normalizeExchangeEditorOutcome(exchange: Exchange, staleDismissed?: boolean): Exchange {
  if (exchange.state !== 'done') return exchange
  if (exchange.editor_conflict === true || exchange.editor_error_code === 'revision_conflict') {
    if (staleDismissed || exchange.staleDismissed) return exchange
    return {
      ...exchange,
      state: 'stale',
      editor_conflict: true,
    }
  }
  if (exchange.editor_saved === false || !!exchange.editor_error_code) {
    const code = exchange.editor_error_code ?? exchange.error_code ?? 'internal_error'
    return {
      ...exchange,
      state: 'error',
      error_code: code,
      editor_error_code: exchange.editor_error_code ?? code,
      error: { ...(exchange.error ?? {}), code: exchange.editor_error_code ?? exchange.error?.code ?? code },
    }
  }
  return exchange
}

function sameStringList(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return (!a?.length && !b?.length)
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

function sameTools(a: readonly AgentTool[], b: readonly AgentTool[]): boolean {
  if (a === b) return true
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (
      a[i].name !== b[i].name
      || a[i].op !== b[i].op
      || a[i].ok !== b[i].ok
      || a[i].call_id !== b[i].call_id
      || a[i].code !== b[i].code
      || a[i].summary !== b[i].summary
      || a[i].error !== b[i].error
    ) return false
  }
  return true
}

function sameBlocks(a: readonly AgentBlock[] | undefined, b: readonly AgentBlock[] | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return (!a?.length && !b?.length)
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const x = a[i]
    const y = b[i]
    if (x.type !== y.type) return false
    if (x.type === 'text' && y.type === 'text') {
      if (x.text !== y.text || x.block_id !== y.block_id) return false
    } else if (x.type === 'thinking' && y.type === 'thinking') {
      if (x.text !== y.text || x.block_id !== y.block_id) return false
    } else if (x.type === 'tool' && y.type === 'tool') {
      if (
        x.name !== y.name || x.op !== y.op || x.ok !== y.ok
        || x.call_id !== y.call_id || x.code !== y.code
        || x.summary !== y.summary || x.error !== y.error
      ) return false
    } else if (x.type === 'plan' && y.type === 'plan') {
      if (x.items.length !== y.items.length) return false
      for (let j = 0; j < x.items.length; j++) {
        if (x.items[j].id !== y.items[j].id || x.items[j].content !== y.items[j].content || x.items[j].status !== y.items[j].status) return false
      }
    } else if (x.type === 'host_approval' && y.type === 'host_approval') {
      if (x.state !== y.state || x.kind !== y.kind || x.summary !== y.summary) return false
    } else if (x.type === 'question' && y.type === 'question') {
      if (x.request_id !== y.request_id || x.outcome !== y.outcome || (x.answers?.length ?? 0) !== (y.answers?.length ?? 0)) return false
    } else if (x.type === 'proposal' && y.type === 'proposal') {
      if (x.proposal_id !== y.proposal_id) return false
    } else if (x.type === 'operation' && y.type === 'operation') {
      if (x.operation_id !== y.operation_id) return false
    }
  }
  return true
}

function sameProposals(a: readonly Proposal[] | undefined, b: readonly Proposal[] | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return (!a?.length && !b?.length)
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i]
    if (
      x.proposal_id !== y.proposal_id
      || x.status !== y.status
      || x.undo_id !== y.undo_id
      || x.expires_at !== y.expires_at
      || (x.target.conflicts?.length ?? 0) !== (y.target.conflicts?.length ?? 0)
      || x.writeset.length !== y.writeset.length
    ) return false
  }
  return true
}

function sameQuestions(a: readonly AgentQuestionBatch[] | undefined, b: readonly AgentQuestionBatch[] | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return (!a?.length && !b?.length)
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (
      a[i].request_id !== b[i].request_id
      || a[i].outcome !== b[i].outcome
      || (a[i].answers?.length ?? 0) !== (b[i].answers?.length ?? 0)
    ) return false
  }
  return true
}

function sameAttachments(a: Exchange['attachments'], b: Exchange['attachments']): boolean {
  if (a === b) return true
  if (!a || !b) return (!a?.length && !b?.length)
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const itemA = a[i]
    const itemB = b[i]
    const idA = 'id' in itemA ? itemA.id : itemA.name
    const idB = 'id' in itemB ? itemB.id : itemB.name
    if (idA !== idB || itemA.name !== itemB.name || itemA.size !== itemB.size) return false
  }
  return true
}

function sameCommand(a: AgentCommandCall | undefined, b: AgentCommandCall | undefined): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.name === b.name && a.args === b.args && a.source === b.source
}

function sameTarget(a: Exchange['target'], b: Exchange['target']): boolean {
  if (a === b) return true
  if (!a || !b) return false
  return a.kind === b.kind && (a.run_id ?? null) === (b.run_id ?? null) && (a.draft_id ?? null) === (b.draft_id ?? null)
}

export function exchangeEqual(a: Exchange, b: Exchange): boolean {
  if (a === b) return true
  return (
    a.id === b.id
    && a.user === b.user
    && a.answer === b.answer
    && a.state === b.state
    && (a.origin ?? null) === (b.origin ?? null)
    && sameTarget(a.target, b.target)
    && a.fresh === b.fresh
    && a.staleDismissed === b.staleDismissed
    && a.error_code === b.error_code
    && a.error_reason === b.error_reason
    && a.base_revision === b.base_revision
    && !!a.editor === !!b.editor
    && a.applied === b.applied
    && a.editorToken === b.editorToken
    && a.created_run_id === b.created_run_id
    && a.editor_saved === b.editor_saved
    && a.editor_conflict === b.editor_conflict
    && a.editor_revision === b.editor_revision
    && a.editor_error_code === b.editor_error_code
    && a.instructions === b.instructions
    && a.action?.step_id === b.action?.step_id
    && a.action?.single_step === b.action?.single_step
    && a.error?.code === b.error?.code
    && a.error?.reason === b.error?.reason
    && a.error?.runId === b.error?.runId
    && a.error?.unsaved === b.error?.unsaved
    && a.error?.disconnectedAtSeq === b.error?.disconnectedAtSeq
    && sameCommand(a.command ?? undefined, b.command ?? undefined)
    && sameStringList(a.operation_ids, b.operation_ids)
    && sameStringList(a.proposal_ids, b.proposal_ids)
    && sameStringList(a.dismissedProposalIds, b.dismissedProposalIds)
    && sameStringList(a.images, b.images)
    && sameTools(a.tools, b.tools)
    && sameBlocks(a.blocks, b.blocks)
    && sameProposals(a.proposals, b.proposals)
    && sameQuestions(a.questions, b.questions)
    && sameAttachments(a.attachments, b.attachments)
  )
}

export function operationEqual(a: Operation, b: Operation): boolean {
  if (a === b) return true
  if (
    a.operation_id !== b.operation_id
    || a.state !== b.state
    || a.done !== b.done
    || a.total !== b.total
    || a.cancel_reason !== b.cancel_reason
    || a.needs_compute !== b.needs_compute
    || a.updated_at !== b.updated_at
    || a.results.length !== b.results.length
    || a.references.length !== b.references.length
    || a.items.length !== b.items.length
  ) return false
  for (let i = 0; i < a.items.length; i++) {
    const x = a.items[i], y = b.items[i]
    if (
      x.item_key !== y.item_key
      || x.state !== y.state
      || x.job_id !== y.job_id
      || x.round_id !== y.round_id
      || x.error_code !== y.error_code
      || x.error_detail !== y.error_detail
    ) return false
  }
  for (let i = 0; i < a.results.length; i++) {
    if (a.results[i].id !== b.results[i].id || a.results[i].thumb !== b.results[i].thumb) return false
  }
  return true
}

export function reconcileOperations(incoming: Operation[], previous: Operation[], polled: boolean): Operation[] {
  const prevById = new Map(previous.map(item => [item.operation_id, item]))
  const stabilized = incoming.map(op => {
    const prev = prevById.get(op.operation_id)
    return prev && operationEqual(prev, op) ? prev : op
  })
  const next = polled
    ? stabilized
    : [...stabilized, ...previous.filter(item => !incoming.some(op => op.operation_id === item.operation_id))]
  if (next.length === previous.length && next.every((op, idx) => op === previous[idx])) {
    return previous
  }
  return next
}

function hydratePendingQuestion(
  rows: Exchange[],
  pendingQuestion?: AgentQuestionBatch | null,
): Exchange[] {
  if (!pendingQuestion || pendingQuestion.outcome) return rows
  const targetIdx = pendingQuestion.turn_id
    ? rows.findIndex(row => row.id === pendingQuestion.turn_id)
    : rows.findLastIndex(row => row.state === 'working')
  if (targetIdx < 0) return rows
  const target = rows[targetIdx]
  if (target.state !== 'working') return rows
  const alreadyHas = target.questions?.some(q => q.request_id === pendingQuestion.request_id)
  if (alreadyHas) return rows
  const nextQuestions = [...(target.questions ?? []), pendingQuestion]
  const nextBlocks = target.blocks?.length
    ? upsertQuestionBlock(target.blocks, pendingQuestion)
    : target.blocks
  return rows.map((row, idx) => (
    idx === targetIdx ? { ...row, questions: nextQuestions, ...(nextBlocks ? { blocks: nextBlocks } : {}) } : row
  ))
}

export function mergeHistory(
  saved: SavedAgentExchange[],
  current: Exchange[],
  writing = false,
  options: MergeHistoryOptions = {},
): Exchange[] {
  const { activeStreamingTurnId = null, reconcileTurnIds, unresolvedDetachedIds, pendingQuestion } = options
  const savedIds = new Set(saved.map(row => row.id))
  const firstSaved = current.findIndex(row => savedIds.has(row.id))
  const local = new Map(current.map(row => [row.id, row]))
  const before = new Map<string, Exchange[]>()
  const tail: Exchange[] = []
  let pending: Exchange[] = []

  for (const [index, row] of current.entries()) {
    if (savedIds.has(row.id)) {
      if (pending.length) {
        before.set(row.id, pending)
        pending = []
      }
    } else if (
      !row.fresh
      && row.id !== activeStreamingTurnId
      && row.state === 'working'
      && !writing
      && !unresolvedDetachedIds?.has(row.id)
    ) {
      pending.push({
        ...row,
        state: 'error',
        questions: row.questions?.map(q => q.outcome ? q : { ...q, outcome: 'cancelled' as const }),
        blocks: cancelOpenQuestionBlocks(row.blocks),
      })
    } else if (!(saved.length >= RECENT_EXCHANGES_CAP && (firstSaved < 0 || index < firstSaved) && row.state === 'done')) {
      pending.push(row)
    }
  }
  tail.push(...pending)

  const ordered: Exchange[] = []
  for (const row of saved) {
    const prior = before.get(row.id)
    if (prior) ordered.push(...prior)
    const own = local.get(row.id)
    // Monotonic terminal invariant: once an exchange settles locally (via SSE done/error/stopped or conflict),
    // a stale in-flight GET /timeline snapshot still showing `working` must never regress it or its blocks.
    if (own && own.state !== 'working' && row.state === 'working') {
      ordered.push(own)
      continue
    }
    const proposals = savedProposals(row.proposals, own?.proposals)
    const proposal_ids = [...new Set([
      ...(row.proposal_ids ?? []),
      ...(own?.proposal_ids ?? []),
      ...(proposals?.map(item => item.proposal_id) ?? []),
    ])]
    const operation_ids = [...new Set([
      ...(row.operation_ids ?? []),
      ...(own ? exchangeOperationIds(own) : []),
      ...exchangeOperationIds(row),
    ])]
    const questions = row.questions?.length
      ? row.questions
      : row.state === 'working'
        ? own?.questions
        : own?.questions?.map(q => q.outcome ? q : { ...q, outcome: 'cancelled' as const })

    const serverIsTerminal = row.state !== 'working'
    const isActivelyStreaming = activeStreamingTurnId === row.id && !reconcileTurnIds?.has(row.id)
    const preserveActiveWorking = (isActivelyStreaming && own?.state === 'working')
      || (!!own?.fresh && row.state === 'working')

    const locallyRecovered = own?.editor_saved === true && own.editor === null && !!own.applied
    const ownAheadWhileWorking = !serverIsTerminal
      && own?.state === 'working'
      && (
        (own.answer.length > row.answer.length && (!row.answer || own.answer.startsWith(row.answer)))
        || ((own.blocks?.length ?? 0) > (row.blocks?.length ?? 0))
      )
    // Case-2 recovery: exempt generic `host_disconnected` stubs so synced `done`, `stopped`,
    // real `model_error`, or partial `interrupted` output replaces the stub cleanly.
    const ownIsHostDisconnectStub = !!own
      && own.state === 'error'
      && (own.error_code === 'host_disconnected' || own.error?.code === 'host_disconnected')
    const rowStillHostDisconnect = row.state === 'error'
      && (row.error_code === 'host_disconnected' || !row.error_code)
    const upgradingHostDisconnectStub = ownIsHostDisconnectStub && !rowStillHostDisconnect
    const blocks = ownAheadWhileWorking && own?.blocks?.length
      ? own.blocks
      : row.blocks?.length
        ? row.blocks
        : upgradingHostDisconnectStub
          ? undefined
          : own?.blocks?.length
            ? (serverIsTerminal ? cancelOpenQuestionBlocks(own.blocks) : own.blocks)
            : undefined
    let merged: Exchange
    if (
      own && !reconcileTurnIds?.has(row.id) && (
        own.state === 'stale'
        || (
          own.state === 'error'
          && !ownIsHostDisconnectStub
          && (row.state === 'error' || (row.state === 'done' && (row.editor_saved === false || !!row.editor_error_code)))
        )
        || (own.state === 'stopped' && row.state === 'stopped')
        || preserveActiveWorking
      )
    ) {
      merged = {
        ...own,
        error_reason: own.error_reason ?? row.error_reason,
        editor: locallyRecovered ? null : (row.editor ?? own.editor),
        base_revision: row.base_revision ?? own.base_revision,
        attachments: row.attachments?.length ? row.attachments : own.attachments,
        images: row.images?.length ? row.images : own.images,
        proposals,
        proposal_ids,
        operation_ids,
        created_run_id: own.created_run_id ?? row.created_run_id,
        editor_saved: locallyRecovered ? true : (row.editor_saved ?? own.editor_saved),
        editor_conflict: locallyRecovered ? false : (row.editor_conflict ?? own.editor_conflict),
        editor_revision: row.editor_revision ?? own.editor_revision,
        editor_error_code: locallyRecovered ? null : (row.editor_error_code ?? own.editor_error_code),
        blocks: ((own.fresh || isActivelyStreaming) && own.state === 'working' && !serverIsTerminal)
          ? (own.blocks?.length ? own.blocks : blocks)
          : blocks,
        questions: ((own.fresh || isActivelyStreaming) && own.state === 'working' && !serverIsTerminal)
          ? own.questions
          : (questions ?? own.questions),
      }
    } else {
      merged = normalizeExchangeEditorOutcome({
        ...row,
        origin: row.origin ?? own?.origin,
        attachments: row.attachments?.length ? row.attachments : own?.attachments,
        images: row.images?.length ? row.images : own?.images,
        ...(ownAheadWhileWorking ? { answer: own.answer.length >= row.answer.length ? own.answer : row.answer } : {}),
        ...(locallyRecovered ? { editor: null, editor_saved: true, editor_conflict: false, editor_error_code: null } : {}),
        tools: ownAheadWhileWorking && own.tools.length > row.tools.length
          ? own.tools
          : row.tools.filter(tool => typeof tool.name === 'string'),
        blocks,
        fresh: serverIsTerminal ? false : own?.fresh,
        command: row.command ?? own?.command,
        staleDismissed: own?.staleDismissed,
        applied: own?.applied,
        action: own?.action,
        editorToken: own?.editorToken,
        error: own?.error?.disconnectedAtSeq !== undefined
          && row.state === 'error'
          && (!ownIsHostDisconnectStub || rowStillHostDisconnect)
          ? {
              ...own.error,
              code: row.error_code ?? own.error.code ?? undefined,
              reason: row.error_reason ?? own.error.reason ?? undefined,
            }
          : undefined,
        proposals,
        proposal_ids,
        created_run_id: own?.created_run_id ?? row.created_run_id,
        dismissedProposalIds: own?.dismissedProposalIds,
        questions,
        operation_ids,
      }, own?.staleDismissed)
    }
    ordered.push(own && exchangeEqual(own, merged) ? own : merged)
  }

  const combined = hydratePendingQuestion([...ordered, ...tail], pendingQuestion)
  if (combined.length === current.length && combined.every((row, idx) => row === current[idx])) {
    return current
  }
  return combined
}
