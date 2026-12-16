// 假后端助手会话、提案卡片、操作账本与 /api/workflows/agent/* 路由。
import { requestId } from '../lib/util'
import { readChatImages, saveChatHistory } from './chatHistory'
import { checkChatImage, MAX_CHAT_BYTES, MAX_CHAT_IMAGES } from '../lib/chatImages'
import type {
  AgentErrorCode, AgentEvent, AgentSession, AgentTelemetry, AgentTurnBody,
  ChatImageRef, ComposerPatch, ComposerPrompt, CreateSessionBody, DshStatus, EditMask, ErrorCode,
  GeneratePayload, GenerationCompute, GenerationResult, MaskRecord, Operation, OperationItem,
  Proposal, ProposalAction, RewriteInput, SavedAgentExchange, ShotConflict, ShotEdit,
  ShotWriteResult, WfRun, WfStep,
} from '../api/types'
import { AGENT_COPY as C, STATIC_TOOLS, errorCopy, shotList, toolLabel } from '../features/workflow/agentCopy'
import {
  BUILTIN_WF, GPUS, LIMITS, S, SHOT_FIELDS,
  bumpRunRevision, cancelJob, canonicalEditorKey, demoJobErrors, enqueue, fail,
  isShotStep, makeRun, mockId, mockShots, nextOpsRev, nextTimelineRev, ok, outputRows, pump,
  sec, setMockBackgroundWriting, shotSeq, uid,
} from './core'
import type { DemoJobItem } from './core'

/* ── 路由 ── */
function body<T>(b: unknown): T { return (b || {}) as T }

const mockDshStatus: DshStatus = {
  enabled: true,
  connected: true,
  running: true,
  ready: true,
  host: '127.0.0.1',
  port: null,
  host_profile: 'desktop',
  host_version: '0.1.0',
  plugin_version: '1.0.0',
  bridge_token: 'mock-bridge-token-123456',
  connected_at: '2026-11-29T00:00:00Z',
  web_url: null,
  preset: 'standard',
  default_model: { provider: 'deepseek-official', model: 'deepseek-chat' },
  routable: true,
  groups: [{
    id: 'deepseek-official',
    name: 'DeepSeek',
    models: [
      { id: 'deepseek-chat', name: 'deepseek-chat' },
      { id: 'deepseek-reasoner', name: 'deepseek-reasoner' },
    ],
  }],
  routable_providers: ['deepseek-official'],
  presets: [{ id: 'standard', order: 1 }, { id: 'minimal', order: 3 }],
  plugins: [
    { name: 'colabreel', title: 'ColabReel Bridge', version: '1.2.1', description: '为工作台会话提供创作工具与提示词技能', enabled: true, installed: true, official: false, removable: true },
  ],
  skills: [
    { name: 'h3-prompt-writing', description: 'MiniMax H3 视频提示词写作规范', source: 'colabreel' },
    { name: 'image-prompt-writing', description: '图像生成与多图编辑提示词写作规范', source: 'colabreel' },
  ],
  commands: [
    { name: 'compact', description: '压缩当前对话上下文', args_hint: '', source: 'command' },
    { name: 'h3-prompt-writing', description: '编写 MiniMax-H3 视频提示词', args_hint: '<画面描述>', source: 'skill:colabreel' },
    { name: 'image-prompt-writing', description: '编写或改写生图与多图编辑提示词', args_hint: '<画面描述>', source: 'skill:colabreel' },
  ],
  builtin_tools: Object.fromEntries(STATIC_TOOLS.map(name => [name, toolLabel(name)])),
  error: '',
}

interface MockTurnLease {
  key: string
  exchangeId: string
  scopeKey: string
  stopped: boolean
  finished: boolean
  timer: ReturnType<typeof setTimeout> | null
  commit: () => Promise<AgentEvent[]>
  cancel: () => Promise<void>
}

const TERMINAL_REPLAY_TTL_MS = 30_000
const TERMINAL_REPLAY_MAX = 64

const conversations = new Map<string, SavedAgentExchange[]>()
const conversationRevisions = new Map<string, string>()
const activeRewrites = new Map<string, string>()
const pendingTurnReservations = new Map<string, { key: string; scopeKey: string }>()
const activeTurns = new Map<string, MockTurnLease>()
const pendingTurnCommits = new Map<string, { promise: Promise<AgentEvent[]>; key: string; scopeKey: string }>()
const terminalTurnResults = new Map<string, { events: AgentEvent[]; expiresAt: number }>()
const mockSessions = new Map<string, AgentSession>()
const chatImages = new Map<string, Map<string, string>>()

function pruneTerminalTurnResults(now = Date.now()) {
  for (const [k, entry] of terminalTurnResults.entries()) {
    if (entry.expiresAt <= now) terminalTurnResults.delete(k)
  }
  while (terminalTurnResults.size > TERMINAL_REPLAY_MAX) {
    const oldest = terminalTurnResults.keys().next().value
    if (!oldest) break
    terminalTurnResults.delete(oldest)
  }
}

function recordTerminalTurnResult(leaseKey: string, events: AgentEvent[]) {
  const now = Date.now()
  pruneTerminalTurnResults(now)
  terminalTurnResults.delete(leaseKey)
  terminalTurnResults.set(leaseKey, { events: structuredClone(events), expiresAt: now + TERMINAL_REPLAY_TTL_MS })
  pruneTerminalTurnResults(now)
}

function getTerminalTurnResult(leaseKey: string): AgentEvent[] | null {
  const entry = terminalTurnResults.get(leaseKey)
  if (!entry) return null
  if (entry.expiresAt <= Date.now()) {
    terminalTurnResults.delete(leaseKey)
    return null
  }
  return structuredClone(entry.events)
}

function hasActiveTurnForKey(targetKey: string): boolean {
  if (!targetKey) return false
  if ([...activeRewrites.values()].includes(targetKey)) return true
  for (const reserved of pendingTurnReservations.values()) {
    if (reserved.key === targetKey) return true
  }
  for (const lease of activeTurns.values()) {
    if (!lease.finished && lease.key === targetKey) return true
  }
  for (const pending of pendingTurnCommits.values()) {
    if (pending.key === targetKey) return true
  }
  return false
}

function hasActiveTurnForScope(targetScope: string): boolean {
  if (!targetScope) return false
  for (const rk of activeRewrites.values()) {
    if (rk === targetScope || mockSessions.get(rk)?.scope === targetScope) return true
  }
  for (const reserved of pendingTurnReservations.values()) {
    if (reserved.key === targetScope || reserved.scopeKey === targetScope) return true
  }
  for (const lease of activeTurns.values()) {
    if (!lease.finished && (lease.key === targetScope || lease.scopeKey === targetScope)) {
      return true
    }
  }
  for (const pending of pendingTurnCommits.values()) {
    if (pending.key === targetScope || pending.scopeKey === targetScope) return true
  }
  return false
}

export const chatImageUrl = (key: string, id: string) => chatImages.get(key)?.get(id) ?? ''

async function loadChatImages(key: string) {
  if (!chatImages.has(key)) {
    const saved = await readChatImages(key)
    if (!chatImages.has(key)) chatImages.set(key, saved)
  }
}

function bumpConversationRev(key: string) {
  conversationRevisions.set(key, nextTimelineRev())
}

function persistChat(scope: string, key?: string, options: { deleted?: string; newImages?: boolean } = {}) {
  const rows = key ? conversations.get(key) ?? [] : []
  const images = key ? chatImages.get(key) : undefined
  const retained = new Set(rows.flatMap(row => (row.attachments ?? []).map(image => image.id)))
  let imagesChanged = options.newImages
  if (images) for (const id of images.keys()) {
    if (!retained.has(id)) { images.delete(id); imagesChanged = true }
  }
  const operations = [...mockOperations.values()].filter(op => op.scope_key === key)
  return saveChatHistory([...mockSessions.values()].filter(s => s.scope === scope), key ? { key, rows, operations } : undefined,
    imagesChanged ? images : undefined, options.deleted)
}

function writingKey(scope: string, requested?: string | null) {
  if (requested) return requested === scope || mockSessions.get(requested)?.scope === scope ? requested : null
  return [...mockSessions.values()].find(s => s.scope === scope && s.active)?.key ?? scope
}

function rememberWriting(scope: string, workspace: AgentSession['workspace'], user: string, answer: string, cards: Proposal[] = [], key = writingKey(scope)!, opts?: { background?: boolean; step_id?: string }) {
  const previous = mockSessions.get(key)
  const bg = !!opts?.background
  mockSessions.set(key, { key, scope, title: previous?.title || user.slice(0, 48), workspace, active: previous?.active ?? true, running: false,
    updated_at: new Date().toISOString(), preview: answer.slice(0, 80), message_count: (previous?.message_count ?? 0) + 1,
    run_id: workspace === 'workflow' ? scope : null, active_operations: 0, background: previous?.background ?? false })
  conversations.set(key, [...(conversations.get(key) ?? []).slice(-23), { id: mockId('', 32), user, answer,
    state: 'done', tools: [], proposals: cards, instructions: '根据当前创作要求给出完整成稿。',
    ...(bg ? { background: true, step_id: opts?.step_id ?? null } : {}) }])
  bumpConversationRev(key)
  void persistChat(scope, key)
}

const proposals = new Map<string, Proposal>()
const adoptedProposals = new Map<string, ShotWriteResult>()
const mockOperations = new Map<string, Operation>()
let operationsRev = nextOpsRev()
const masks = new Map<string, MaskRecord>()
const composerUndo = new Map<string, { proposalId: string; expires: number; consumed: boolean }>()
const shotUndo = new Map<string, { runId: string; stepId: string; edits: ShotEdit[]; consumed: boolean; expires: number; proposalId?: string }>()
const agentUses: { name: string; at: number; latency: number; code?: AgentErrorCode; proposalId?: string }[] = []

function makeOperation(key: string, turn: AgentTurnBody) {
  const video = turn.workspace === 'video' || /视频/.test(turn.message)
  const total = Math.min(4, Math.max(1, Number(turn.message.match(/([1-4])\s*[张段]/)?.[1]) || turn.composer?.count || 1))
  const refs = S.rounds.filter(r => r.kind === 'image').slice(0, 2)
  const items: OperationItem[] = Array.from({ length: total }, (_, i) => ({ item_key: String(i + 1), seq: i + 1,
    job_id: null, round_id: null, state: 'awaiting_approval', error_code: null }))
  const op: Operation = { operation_id: mockId('op_', 24), kind: video ? 'video' : 'image', scope_key: key,
    state: 'awaiting_approval', total, done: 0, items, created_at: sec(), updated_at: sec(), needs_compute: !S.colab.authed,
    model: video ? 'MiniMax-H3' : 'Qwen-Image-2.1', width: turn.composer?.width ?? 1280, height: turn.composer?.height ?? 768,
    num_frames: video ? turn.composer?.num_frames ?? 124 : null,
    references: refs.map(ref => ({ id: ref.id, thumb: S.urls[ref.id], label: ref.prompt })), results: [],
  }
  mockOperations.set(op.operation_id, op)
  operationsRev = nextOpsRev()
  return op
}

function updateMockOperation(op: Operation) {
  const states = new Set(op.items.map(item => item.state))
  op.state = states.has('awaiting_approval') ? 'awaiting_approval' : states.has('running') ? 'running'
    : states.has('queued') ? 'queued' : states.size === 1 && states.has('done') ? 'done'
      : states.has('done') ? 'partial' : states.has('unknown') ? 'unknown' : states.has('failed') ? 'failed' : 'canceled'
  op.done = op.items.filter(item => item.state === 'done').length
  op.updated_at = sec()
  operationsRev = nextOpsRev()
  const session = mockSessions.get(op.scope_key)
  if (session) void persistChat(session.scope, session.key)
}

function submitMockOperation(op: Operation, items: OperationItem[], retry: boolean, compute: GenerationCompute) {
  if (!items.length) return ok(op)
  if (!S.colab.authed) return fail(400, 'colab_unauthed')
  if (S.queue.length + items.length > LIMITS.queue_max) return fail(409, 'queue_full')
  const waiting = !!(compute.wait_for_gpu || compute.grab || S.grab)
  const held = S.colab.sessions.find(s => GPUS.some(g => g.id === s.gpu))
  const payload: GeneratePayload = { mode: op.kind, prompt: op.references[0]?.label || op.model, negative: '', loras: [], has_image: false,
    gpu: compute.grab?.gpu_pool[0] ?? held?.gpu ?? 'A100', gpu_pool: [], poll_rounds: 1, poll_all_proxies: false,
    width: op.width, height: op.height, steps: 35, cfg: 5, seed: items[0].seq, count: items.length,
    num_frames: op.num_frames ?? undefined, ...compute, wait_for_gpu: waiting }
  const demoItems: DemoJobItem[] = items.map(({ seq }) => ({ seed: seq,
    error: !waiting && !retry && seq > 2 ? (seq % 2 ? 'media_invalid' : 'model_error') : undefined,
  }))
  const result = enqueue(payload, demoItems)
  if (result.status !== 202) return fail(result.status, result.status === 409 ? 'busy' : 'invalid_argument')
  const { jobs } = result.json as GenerationResult
  items.forEach((item, index) => Object.assign(item, { job_id: jobs[index].id, state: 'queued', error_code: null }))
  updateMockOperation(op)
  return ok(structuredClone({ ...op, needs_compute: !S.colab.authed }))
}

function mockOperationRoute(method: string, id: string | undefined, action: string | undefined, raw: unknown, q: URLSearchParams) {
  const view = (op: Operation) => {
    let changed = false
    for (const item of op.items) {
      if (item.state !== 'queued' && item.state !== 'running') continue
      const job = [...S.running, ...S.history].find(j => j.id === item.job_id)
      if (!job || job.status === 'queued' || job.status === item.state) continue
      item.state = job.status === 'error' ? 'failed' : job.status
      item.round_id = job.round_id
      if (item.state === 'failed') item.error_code = (job.started_at !== null ? demoJobErrors.get(job) : undefined) ?? 'internal_error'
      if (job.round_id) op.results.push({ id: job.round_id, thumb: S.urls[job.round_id], label: job.prompt })
      changed = true
    }
    if (changed) updateMockOperation(op)
    return structuredClone({ ...op, needs_compute: !S.colab.authed })
  }
  if (method === 'GET' && !id) {
    const scope = q.get('scope_key')
    const operations = [...mockOperations.values()].reverse().filter(op => !scope || op.scope_key === scope).slice(0, 24).map(view)
    return ok({ operations, revision: operationsRev })
  }
  const op = id && mockOperations.get(id)
  if (!op) return fail(404, 'not_found')
  if (method === 'GET' && !action) return ok(view(op))
  if (method !== 'POST') return fail(404, 'not_found')
  view(op)
  if (action === 'approve') return submitMockOperation(op, op.items.filter(i => i.state === 'awaiting_approval'), false, body<GenerationCompute>(raw))
  if (action === 'retry-failed') {
    const { item_keys: keys, ...compute } = body<GenerationCompute & { item_keys?: string[] }>(raw)
    if (keys && (!keys.length || keys.some(key => !op.items.some(i => i.item_key === key)))) return fail(400, 'invalid_argument')
    return submitMockOperation(op, op.items.filter(i => i.state === 'failed' && (!keys || keys.includes(i.item_key))), true, compute)
  }
  if (action === 'cancel') {
    for (const item of op.items) if (['awaiting_approval', 'queued', 'running', 'unknown'].includes(item.state)) {
      const job = [...S.queue, ...S.running].find(j => j.id === item.job_id)
      if (job) cancelJob(job)
      item.state = 'canceled'
    }
    pump()
    updateMockOperation(op)
    return ok(view(op))
  }
  return fail(404, 'not_found')
}

function mockComposerWrite(proposal: Proposal | undefined, raw: unknown, undo: boolean, undoId?: string) {
  const current = body<ComposerPrompt>(raw)
  if (undo) {
    const record = undoId ? composerUndo.get(undoId) : undefined
    if (!record || !proposal || proposal.kind !== 'composer') return fail(404, 'not_found')
    if (record.consumed || record.expires <= sec()) return fail(409, 'shot_conflict', undefined, { status: 'expired', conflicts: [] })
    const before = proposal.before[0].text, after = proposal.after[0].text
    if (proposal.target.workspace !== current.workspace || current.prompt !== after) {
      return fail(409, 'shot_conflict', undefined, { conflicts: [] })
    }
    record.consumed = true
    proposal.status = 'undone'
    if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
    return ok({ workspace: current.workspace, prompt: before, proposal: proposalView(proposal) })
  }
  if (!proposal || proposal.kind !== 'composer') return fail(404, 'not_found')
  const before = proposal.before[0].text, after = proposal.after[0].text
  if (proposal.target.workspace !== current.workspace) return fail(409, 'shot_conflict', undefined, { conflicts: [] })
  if (proposal.status === 'applied' && (current.prompt === before || current.prompt === after)) {
    return ok({ workspace: current.workspace, prompt: after, proposal: proposalView(proposal) })
  }
  const { status } = proposalView(proposal)
  if (status !== 'pending') return fail(409, 'shot_conflict', undefined, { status, conflicts: [] })
  if (current.prompt !== before) return fail(409, 'shot_conflict', undefined, { conflicts: [] })
  proposal.undo_id = mockId('un_', 24)
  composerUndo.set(proposal.undo_id, { proposalId: proposal.proposal_id, expires: sec() + 1800, consumed: false })
  proposal.status = 'applied'
  if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
  return ok({ workspace: current.workspace, prompt: after, proposal: proposalView(proposal) })
}

function proposalView(proposal: Proposal): Proposal {
  const status = proposal.status === 'pending' && proposal.expires_at <= sec() ? 'expired' : proposal.status
  return structuredClone({ ...proposal, status })
}

function mockRewrite(run: WfRun, step: WfStep, input: RewriteInput): Proposal | AgentErrorCode {
  if (run.status === 'running') return 'running_locked'
  if (!isShotStep(step.type) || !input.instruction?.trim()) return 'invalid_argument'
  const field = input.field ?? (step.type === 'llm_script' ? 'keyframe_prompt' : 'video_prompt')
  if (!SHOT_FIELDS[step.type].includes(field)) return 'invalid_argument'
  const all = mockShots(run, step)
  const ids = input.shot_ids ?? []
  const shots = ids.length ? ids.flatMap(id => all.filter(shot => shot.shot_id === id)) : all
  if (!shots.length || (ids.length && shots.length !== ids.length)) return 'not_found'
  if (shots.length > 8 || new Set(ids).size !== ids.length) return 'invalid_argument'
  const explicit = input.reference_round_ids ?? []
  if (explicit.some(id => !S.rounds.some(round => round.id === id && round.kind === 'image'))) return 'media_invalid'
  const withKeyframes = new Set([...explicit, ...shots.flatMap(shot => shot.keyframe_round_id ? [shot.keyframe_round_id] : [])])
  const refs = [...withKeyframes].flatMap(id => {
    const round = S.rounds.find(item => item.id === id && item.kind === 'image')
    return round ? [{ id, thumb: S.urls[id], label: round.prompt.slice(0, 80) }] : []
  })
  const before = shots.map(shot => ({ shot_id: shot.shot_id, n: shot.seq, text: shot.fields[field] }))
  const after = before.map(shot => ({ ...shot,
    text: `${shot.text.replace('电影感光线', '斜侧逆光勾出人物轮廓')}。${input.instruction.trim()}。低机位从前景掠过，焦点落在人物的动作上，背景保留层次。` }))
  const readset = shots.map(shot => ({ shot_id: shot.shot_id, generation: shot.generation, field,
    expected_version: shot.field_versions[field] }))
  const now = sec()
  const proposal: Proposal = { proposal_id: mockId('pr_', 24), scope_key: run.id, kind: 'shots', run_id: run.id, step_id: step.id,
    target: { shot_ids: shots.map(shot => shot.shot_id), field, instruction: input.instruction, reference_round_ids: explicit, conflicts: [] },
    before, after, readset, writeset: readset.map((read, i) => ({ ...read, value: after[i].text })), references_used: refs,
    model: 'mock', status: 'pending', undo_id: null, created_at: now, expires_at: now + 86400 }
  proposals.set(proposal.proposal_id, proposal)
  return proposalView(proposal)
}

function mockWrite(run: WfRun, stepId: string, edits: ShotEdit[], atomicity: ProposalAction['atomicity'],
  proposal?: Proposal, undoing = false): ShotWriteResult | ReturnType<typeof fail> {
  if (run.status === 'running') return fail(409, 'running_locked')
  const step = run.workflow.steps.find(s => s.id === stepId)
  const rows = step ? outputRows(run, step) : []
  const projects = new Map(rows.map((row, i) => [row.shot_id, { row, n: shotSeq(row, i) }]))
  const conflicts: ShotConflict[] = edits.flatMap(edit => {
    const entry = projects.get(edit.shot_id)
    const version = entry?.row.field_versions[edit.field]
    return entry?.row.generation === edit.generation && version === edit.expected_version ? [] : [{
      shot_id: edit.shot_id, field: edit.field, expected_version: edit.expected_version, current_version: version ?? null,
      expected_generation: edit.generation, current_generation: entry?.row.generation ?? null,
      n: entry?.n ?? proposal?.before.find(item => item.shot_id === edit.shot_id)?.n,
    }]
  })
  const conflictKeys = new Set(conflicts.map(conflict => `${conflict.shot_id}:${conflict.field}`))
  const accepted = edits.filter(edit => !conflictKeys.has(`${edit.shot_id}:${edit.field}`))
  if (!accepted.length || (conflicts.length && atomicity !== 'per_shot')) return fail(409, 'shot_conflict', undefined, { conflicts })
  const inverse: ShotEdit[] = []
  const changes = accepted.flatMap(edit => {
    const { row, n } = projects.get(edit.shot_id)!
    const previous = row[edit.field] ?? ''
    if (previous === edit.value) return []
    const version = edit.expected_version + 1
    inverse.push({ ...edit, expected_version: version, value: previous })
    row.field_versions[edit.field] = version
    row[edit.field] = edit.value
    return [{ shot_id: edit.shot_id, n, field: edit.field, generation: edit.generation, version, value: edit.value }]
  })
  let undoId: string | null = null
  if (proposal && !undoing && inverse.length) {
    undoId = mockId('un_', 24)
    shotUndo.set(undoId, { runId: run.id, stepId, edits: inverse, consumed: false, expires: sec() + 86400, proposalId: proposal.proposal_id })
  }
  if (proposal) {
    proposal.status = undoing ? 'undone' : 'applied'
    if (!undoing) { proposal.undo_id = undoId; proposal.target.conflicts = conflicts }
    if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
  }
  run.updated_at = sec()
  return { applied: changes, conflicts, undo_id: undoId, step_output: structuredClone(run.step_states[stepId].output),
    run_updated: { run_id: run.id, step_id: stepId, changes }, proposal: proposal && proposalView(proposal) }
}

function recordMockUse(name: string, started: number, code?: AgentErrorCode, proposalId?: string) {
  agentUses.push({ name, code, proposalId, at: sec(), latency: Math.round(performance.now() - started) })
}

function mockTelemetry(): AgentTelemetry {
  const calls = agentUses.filter(call => call.at >= sec() - 30 * 86400).slice(-20000)
  function statsFor(rows: typeof calls) {
    const ordered = rows.map(row => row.latency).sort((a, b) => a - b)
    const percentile = (p: number) => ordered[Math.ceil(ordered.length * p) - 1] ?? 0
    return { total: rows.length, success_rate: rows.length ? rows.filter(row => !row.code).length / rows.length : 0,
      p50_ms: percentile(.5), p95_ms: percentile(.95), retries: 0 }
  }
  const byTool = Object.fromEntries([...new Set(calls.map(call => call.name))].map(name => [name, statsFor(calls.filter(call => call.name === name))]))
  const byError: Record<string, number> = {}, outcomes: Record<string, number> = {}
  for (const call of calls) {
    if (call.code) byError[call.code] = (byError[call.code] ?? 0) + 1
    const proposal = call.proposalId && proposals.get(call.proposalId)
    if (proposal) { const { status } = proposalView(proposal); outcomes[status] = (outcomes[status] ?? 0) + 1 }
  }
  const adopted = (outcomes.applied ?? 0) + (outcomes.undone ?? 0)
  const decided = adopted + (outcomes.rejected ?? 0)
  return { ...statsFor(calls), by_tool: byTool, by_error: byError, cache_hit_tokens: 0, cache_miss_tokens: 0,
    proposal_outcomes: outcomes, proposal_adoption_rate: decided ? adopted / decided : 0 }
}

const mockAgentSettings = { auto_confirm: false, auto_confirm_held_only: true }

async function agentRoute(method: string, route: string[], raw: unknown, q: URLSearchParams) {
  const [section, id, action] = route
  if (section === 'settings') {
    if (method === 'GET') return ok({ ...mockAgentSettings })
    if (method === 'PATCH') {
      const p = body<{ auto_confirm?: boolean; auto_confirm_held_only?: boolean }>(raw)
      if (typeof p.auto_confirm === 'boolean') mockAgentSettings.auto_confirm = p.auto_confirm
      if (typeof p.auto_confirm_held_only === 'boolean') mockAgentSettings.auto_confirm_held_only = p.auto_confirm_held_only
      return ok({ ...mockAgentSettings })
    }
    return fail(404, 'not_found')
  }
  if (section === 'operations') return mockOperationRoute(method, id, action, raw, q)
  if (section === 'masks') {
    if (method === 'GET' && id) {
      const record = masks.get(id)
      return record && record.expires_at > sec() ? ok(record) : fail(404, 'not_found')
    }
    if (method !== 'POST' || id) return fail(404, 'not_found')
    const { source_id, strokes } = body<EditMask>(raw)
    if (!Array.isArray(strokes) || !strokes.length || strokes.length > 256 ||
      strokes.some(s => !(s.size > 0 && s.size <= 1) || !s.points.length ||
        s.points.some(p => p.length !== 2 || p.some(v => typeof v !== 'number' || !(v >= 0 && v <= 1)))) ||
      strokes.reduce((n, s) => n + s.points.length, 0) > 12000) return fail(400, 'invalid_argument')
    if (!S.rounds.some(r => r.id === source_id && r.kind === 'image')) return fail(400, 'media_invalid')
    const record: MaskRecord = { mask_id: mockId('mk_', 24), source_id, strokes, created_at: sec(), expires_at: sec() + 604800 }
    masks.set(record.mask_id, structuredClone(record))
    return ok(record, 201)
  }
  if (section === 'telemetry' && method === 'GET') return ok(mockTelemetry())
  if (section === 'proposals' && method === 'POST') {
    const proposal = proposals.get(id)
    if (!proposal) return fail(404, 'not_found')
    if (action === 'composer-apply') return mockComposerWrite(proposal, raw, false)
    if (action === 'reject' && proposal.status === 'rejected') return ok(proposalView(proposal))
    if (action === 'apply' && proposal.status === 'applied') {
      const run = S.runs.find(item => item.id === proposal.run_id)
      if (!run || !proposal.step_id) return fail(404, 'not_found')
      if (run.status === 'running') return fail(409, 'running_locked')
      return ok({ ...adoptedProposals.get(id), step_output: run.step_states[proposal.step_id]?.output ?? {} })
    }
    const { status } = proposalView(proposal)
    if (status !== 'pending') return fail(409, 'shot_conflict', undefined, { status, conflicts: [] })
    if (action === 'reject') {
      proposal.status = 'rejected'
      if (proposal.scope_key) bumpConversationRev(proposal.scope_key)
      return ok(proposalView(proposal))
    }
    if (action === 'apply') {
      const run = S.runs.find(item => item.id === proposal.run_id)
      if (!run || !proposal.step_id) return fail(404, 'not_found')
      const atomicity = body<ProposalAction>(raw).atomicity ?? 'all'
      if (!['all', 'per_shot'].includes(atomicity)) return fail(400, 'invalid_argument')
      const result = mockWrite(run, proposal.step_id, proposal.writeset, atomicity, proposal)
      if ('status' in result) return result
      adoptedProposals.set(id, result)
      return ok(result)
    }
  }
  if (section === 'undo' && method === 'POST') {
    if (action === 'composer') return mockComposerWrite(proposals.get(composerUndo.get(id)?.proposalId ?? ''), raw, true, id)
    const record = shotUndo.get(id)
    if (!record) return fail(404, 'not_found')
    if (record.consumed || record.expires <= sec()) return fail(409, 'shot_conflict', undefined, { status: 'expired', conflicts: [] })
    const run = S.runs.find(item => item.id === record.runId)
    if (!run) return fail(404, 'not_found')
    const result = mockWrite(run, record.stepId, record.edits, 'all', proposals.get(record.proposalId ?? ''), true)
    if ('status' in result) return result
    record.consumed = true
    return ok(result)
  }
  if (section === 'dsh') {
    if (method === 'GET' && !id) return ok(mockDshStatus)
    if (method === 'POST' && id === 'model') {
      if (!mockDshStatus.connected) return fail(409, 'host_disconnected', undefined, { reason: 'host_disconnected' })
      const b = body<{ provider: string; model: string }>(raw)
      if (!b.provider || !b.model) return fail(400, 'invalid_argument')
      mockDshStatus.default_model = { provider: b.provider, model: b.model }
      return ok(mockDshStatus)
    }
    if (method === 'POST' && id === 'token' && action === 'rotate') {
      mockDshStatus.bridge_token = uid('tok_')
      return ok(mockDshStatus)
    }
  }
  if (section === 'sessions') {
    if (method === 'GET' && !id) {
      const scope = q.get('scope') || ''
      const limit = Number(q.get('limit') || 30)
      const list = [...mockSessions.values()]
        .filter(item => !scope || item.scope === scope)
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
        .slice(0, limit)
      return ok({ sessions: list })
    }
    if (method === 'POST' && !id) {
      const b = body<CreateSessionBody>(raw)
      if (!b.scope) return fail(400, 'invalid_argument')
      const existing = [...mockSessions.values()].filter(s => s.scope === b.scope)
      existing.forEach(s => { s.active = false })
      const key = existing.length === 0 ? b.scope : mockId('as_', 32)
      const created: AgentSession = {
        key,
        scope: b.scope,
        title: b.title || '',
        workspace: b.workspace || 'workflow',
        updated_at: new Date().toISOString(),
        message_count: 0,
        preview: '',
        active: true,
        running: false,
        run_id: b.run_id ?? null,
        active_operations: 0,
      }
      mockSessions.set(key, created)
      await persistChat(b.scope)
      return ok(created)
    }
    if (method === 'POST' && id && action === 'activate') {
      const target = mockSessions.get(id)
      if (!target) return fail(404, 'not_found')
      for (const s of mockSessions.values()) {
        if (s.scope === target.scope) s.active = s.key === id
      }
      target.updated_at = new Date().toISOString()
      await persistChat(target.scope)
      return ok(target)
    }
  }
  if (section === 'conversations') {
    if (method === 'POST' && action === 'composer') return ok({})
    if (!/^(?:wr_[A-Za-z0-9_-]{4,48}|cr_[a-f0-9]{32}|as_[a-f0-9]{32})$/.test(id ?? '')) return fail(400, 'invalid_argument')
    if (method === 'GET' && (!action || action === 'timeline')) {
      await loadChatImages(id)
      const rows = conversations.get(id) ?? []
      const exchanges = (action === 'timeline' ? rows : rows.filter(row => row.state === 'done')).map(row => ({
        id: row.id, user: row.user, answer: row.answer, tools: row.tools, state: row.state, operation_id: row.operation_id,
        operation_ids: row.operation_ids?.length ? row.operation_ids : row.operation_id ? [row.operation_id] : [],
        attachments: row.attachments ?? [],
        created_run_id: row.created_run_id ?? null,
        editor_saved: row.editor_saved ?? null,
        editor_conflict: row.editor_conflict ?? null,
        editor_revision: row.editor_revision ?? null,
        editor_error_code: row.editor_error_code ?? null,
        run_request: row.run_request ?? null,
        ...(row.editor !== undefined ? { editor: row.editor } : {}),
        ...(action === 'timeline' ? { instructions: row.instructions, images: row.images, error_code: row.error_code, step_id: row.step_id ?? null, background: !!row.background } : {}),
        proposals: row.proposals?.flatMap(item => {
          const proposal = proposals.get(item.proposal_id)
          return proposal ? [proposalView(proposal)] : []
        }),
      }))
      const writing = [...activeRewrites.values()].includes(id)
        || [...pendingTurnReservations.values()].some(r => r.key === id)
        || [...activeTurns.values()].some(t => t.key === id && !t.stopped && !t.finished)
        || [...pendingTurnCommits.values()].some(p => p.key === id)
      const revision = `${conversationRevisions.get(id) ?? 'tl_0'}:${writing ? 1 : 0}`
      return ok(action === 'timeline' ? { exchanges, writing, revision } : { exchanges })
    }
    if (method === 'DELETE' && !action) {
      if (hasActiveTurnForKey(id) || hasActiveTurnForScope(id)) {
        return fail(409, 'session_busy')
      }
      const deletedRow = mockSessions.get(id)
      mockSessions.delete(id)
      conversations.delete(id)
      conversationRevisions.delete(id)
      chatImages.delete(id)
      const peers = [...mockSessions.values()].reverse().filter(s => s.scope === deletedRow?.scope)
      const next_active = (deletedRow?.active
        ? peers.sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0]
        : peers.find(s => s.active)) ?? null
      if (next_active) next_active.active = true
      await persistChat(deletedRow?.scope ?? id, undefined, { deleted: id })
      return ok({ deleted: true, next_active })
    }
    if (method === 'POST' && action === 'stop') {
      const turnId = body<{ turn_id: string }>(raw).turn_id ?? ''
      if (!/^[a-f0-9]{32}$/.test(turnId)) return fail(400, 'invalid_argument')
      const leaseKey = `${id}:${turnId}`
      const entry = activeTurns.get(leaseKey)
      if (entry && !entry.finished && !entry.stopped) {
        entry.stopped = true
        if (entry.timer !== null) {
          clearTimeout(entry.timer)
          entry.timer = null
        }
        try {
          await entry.cancel()
        } finally {
          entry.finished = true
          if (activeTurns.get(leaseKey) === entry) activeTurns.delete(leaseKey)
        }
        recordTerminalTurnResult(leaseKey, [
          { type: 'error', code: 'turn_stopped', message: errorCopy('turn_stopped').text },
        ])
        return ok({ stopped: true })
      }
      return ok({ stopped: false })
    }
    if (method === 'POST' && action === 'answer') return fail(409, 'revision_conflict', undefined, { reason: 'question_expired' })
  }
  if (section === 'turn' && method === 'POST') {
    if (q.get('finish') === '1') {
      const { key = '', turn_id = '' } = body<{ key?: string; turn_id?: string }>(raw)
      const leaseKey = `${key}:${turn_id}`
      const lease = activeTurns.get(leaseKey)
      if (!lease) {
        const inFlight = pendingTurnCommits.get(leaseKey)
        if (inFlight) return ok(structuredClone(await inFlight.promise))
        const replayed = getTerminalTurnResult(leaseKey)
        if (replayed) return ok(replayed)
        return fail(404, 'not_found')
      }
      if (lease.timer !== null) {
        clearTimeout(lease.timer)
        lease.timer = null
      }
      activeTurns.delete(leaseKey)
      if (lease.stopped) {
        const stoppedEvents: AgentEvent[] = [
          { type: 'error', code: 'turn_stopped', message: errorCopy('turn_stopped').text },
        ]
        recordTerminalTurnResult(leaseKey, stoppedEvents)
        return ok(stoppedEvents)
      }
      if (lease.finished) {
        const inFlight = pendingTurnCommits.get(leaseKey)
        if (inFlight) return ok(structuredClone(await inFlight.promise))
        return ok(getTerminalTurnResult(leaseKey) ?? ([] satisfies AgentEvent[]))
      }
      lease.finished = true
      const commitPromise = lease.commit().then(events => {
        recordTerminalTurnResult(leaseKey, events)
        return events
      }).finally(() => {
        if (pendingTurnCommits.get(leaseKey)?.promise === commitPromise) {
          pendingTurnCommits.delete(leaseKey)
        }
      })
      pendingTurnCommits.set(leaseKey, { promise: commitPromise, key: lease.key, scopeKey: lease.scopeKey })
      return ok(await commitPromise)
    }

    const start = performance.now()
    const turn = body<AgentTurnBody>(raw)
    const inputs = turn.images ?? []
    if (typeof turn.message !== 'string' || (!turn.message.trim() && !inputs.length) || !Array.isArray(turn.workflow?.steps) ||
        !Array.isArray(inputs) || inputs.length > MAX_CHAT_IMAGES || (inputs.length && turn.command)) return fail(400, 'invalid_argument')
    if (!turn.message.trim()) turn.message = C.agent.composer.imagePrompt
    if (!mockDshStatus.connected) return fail(409, 'host_disconnected', undefined, { reason: 'host_disconnected' })
    if (!mockDshStatus.routable && !S.llm.active) return fail(400, 'model_unconfigured')
    const scopeKey = turn.run_id || turn.composer_scope || (turn.draft_id && 'wr_' + turn.draft_id) || ''
    const key = turn.conversation_key || scopeKey
    const effScope = scopeKey || (key ? mockSessions.get(key)?.scope : undefined) || key
    const run = (turn.run_id || scopeKey) ? S.runs.find(item => item.id === (turn.run_id || scopeKey)) : undefined
    if (run && !turn.run_id) return fail(409, 'draft_already_saved', undefined, { run_id: run.id })
    if (!run && turn.run_id) return fail(404, 'not_found')
    if (run && turn.run_id && canonicalEditorKey(turn.topic ?? '', turn.workflow) !== canonicalEditorKey(run.topic ?? '', run.workflow)) {
      return fail(409, 'revision_conflict', undefined, { current_revision: run.editor_revision ?? null })
    }

    const exchangeId = turn.turn_id || requestId()
    const activeTurnKey = `${key}:${exchangeId}`
    if (
      (key && hasActiveTurnForKey(key))
      || activeTurns.has(activeTurnKey)
      || pendingTurnReservations.has(activeTurnKey)
    ) {
      return fail(409, 'busy')
    }
    const streamMode = q.get('stream') === '1'
    const reservation = { key, scopeKey: effScope }
    pendingTurnReservations.set(activeTurnKey, reservation)
    try {
      if (key) await loadChatImages(key)
      const attachments: ChatImageRef[] = []
      const files = new Map<string, string>()
      let total = 0
      for (const input of inputs) {
        if (!input?.name?.trim() || input.name.length > 120) return fail(400, 'invalid_argument')
        const imgId = 'id' in input ? input.id : requestId() + requestId()
        const data = 'id' in input ? chatImageUrl(key, imgId) : input.data_url
        if (!data) return fail(400, 'media_invalid')
        try {
          const size = await checkChatImage(data)
          total += size
          if (total > MAX_CHAT_BYTES || ('id' in input && size !== input.size)) return fail(400, 'media_invalid')
          attachments.push({ id: imgId, name: input.name, size })
          files.set(imgId, data)
        } catch { return fail(400, 'media_invalid') }
      }

      const { topic, workflow } = structuredClone(turn)
      const script = workflow.steps.find(item => item.type === 'llm_script' && item.id === turn.selected_step)
        ?? workflow.steps.find(item => item.type === 'llm_script')
      const targetCount = [3, 5].find(count => C.agent.suggestions.sceneCount(count).prompt === turn.message)
      const changed = targetCount !== undefined && script !== undefined && run?.status !== 'running'
      let name = changed ? 'studio_edit_workflow' : 'studio_read_workflow'
      let answer: string = attachments.length ? `收到了 **${attachments.length} 张图片**。` : C.board.hint
      let proposal: Proposal | undefined
      let code: AgentErrorCode | undefined
      let operation: Operation | undefined
      let composerPatch: ComposerPatch | undefined
      let op: string | undefined
      let createdRunId: string | undefined
      let openRunId: string | undefined
      let refreshLibrary = false
      const baseRevision = run ? (run.editor_revision ?? null) : null

      if (changed) {
        answer = C.agent.applied.sceneCount(script.config.scene_count ?? 3, targetCount)
        script.config.scene_count = targetCount
      } else if (!turn.run_id && (!turn.workspace || turn.workspace === 'workflow') && (/studio_create_draft/.test(turn.message) || /创建草稿|保存草稿|新建草稿/.test(turn.message))) {
        name = 'studio_create_draft'
      } else if (/生成|出图/.test(turn.message)) {
        name = 'studio_generation'
        op = (turn.workspace === 'video' || /视频/.test(turn.message)) ? 'submit_video' : 'submit_image'
      } else if (turn.workspace && turn.workspace !== 'workflow' && /改写|润色/.test(turn.message)) {
        name = 'studio_rewrite_prompt'
      } else if (turn.workspace && turn.workspace !== 'workflow' && /方图|方形/.test(turn.message)) {
        name = 'studio_generation'
        op = 'edit_composer'
      } else if (run && /改写|润色|电影感/.test(turn.message)) {
        const node = run.workflow.steps.find(item => item.id === turn.selected_step) ?? script
        if (node && isShotStep(node.type)) name = 'studio_rewrite_prompt'
      }

      const pendingTools = changed ? [
        { name: 'studio_validate_workflow', ok: null, call_id: exchangeId + '-check' },
        { name, ok: null, call_id: exchangeId, op },
        { name: 'studio_request_run', ok: null, call_id: exchangeId + '-run' },
      ] : [{ name, ok: null, call_id: exchangeId, op }]

      const startEvents: AgentEvent[] = [
        { type: 'started', model: mockDshStatus.default_model?.model || 'mock' },
        ...pendingTools.map(row => ({ type: 'tool' as const, ...row })),
      ]

      const upsertConversationRow = (row: SavedAgentExchange) => {
        if (!key) return
        const existing = conversations.get(key) ?? []
        const idx = existing.findIndex(item => item.id === row.id)
        const next = idx >= 0
          ? existing.map((item, i) => (i === idx ? row : item))
          : [...existing.slice(-23), row]
        conversations.set(key, next)
        bumpConversationRev(key)
      }

      const updateSessionState = (runningFlag: boolean, previewText: string, incrementCount: boolean) => {
        if (!key) return
        for (const s of mockSessions.values()) {
          if (s.scope === effScope) s.active = false
        }
        const prevSession = mockSessions.get(key)
        mockSessions.set(key, {
          key,
          scope: effScope,
          title: prevSession?.title || turn.message.trim().slice(0, 48),
          workspace: turn.workspace || 'workflow',
          updated_at: new Date().toISOString(),
          message_count: (prevSession?.message_count ?? 0) + (incrementCount ? 1 : 0),
          preview: previewText.replace(/\s+/g, ' ').slice(0, 80),
          active: true,
          running: runningFlag,
          run_id: turn.run_id ?? null,
          active_operations: 0,
        })
      }

      const commit = async (): Promise<AgentEvent[]> => {
        let editorSaved: boolean | null = null
        let editorConflict: boolean | null = null
        let editorErrorCode: ErrorCode | null = null
        let editorRevision: string | null = run ? (run.editor_revision ?? null) : null

        if (changed) {
          if (run) {
            if (baseRevision && run.editor_revision !== baseRevision) {
              editorSaved = false
              editorConflict = true
              editorErrorCode = 'revision_conflict'
            } else {
              run.topic = topic
              run.workflow = structuredClone(workflow)
              editorRevision = bumpRunRevision(run)
              editorSaved = true
              editorConflict = false
            }
          }
        } else if (name === 'studio_create_draft') {
          const savedRun = makeRun(workflow.steps.length ? workflow : BUILTIN_WF[0], topic || workflow.default_topic || '')
          createdRunId = savedRun.id
          openRunId = savedRun.id
          refreshLibrary = true
          answer = `已为你保存工作流草稿 **${savedRun.workflow.name}**（${savedRun.id}）。`
        } else if (name === 'studio_generation' && op !== 'edit_composer') {
          operation = makeOperation(key || mockId('once-', 24), turn)
          op = operation.kind === 'image' ? 'submit_image' : 'submit_video'
          answer = operation.kind === 'image' ? '画面准备好了，点「开始生成」就进队列。' : '片段准备好了，点「开始生成」就进队列。'
        } else if (turn.workspace && turn.workspace !== 'workflow' && name === 'studio_rewrite_prompt') {
          const current = turn.composer?.prompt ?? ''
          const now = sec()
          proposal = { proposal_id: mockId('pr_', 24), scope_key: key ?? '', kind: 'composer', run_id: null, step_id: null,
            target: { shot_ids: [], field: 'prompt', instruction: turn.message, reference_round_ids: [], workspace: turn.workspace },
            before: [{ shot_id: null, n: 0, text: current }],
            after: [{ shot_id: null, n: 0, text: current + '，斜光落在人行道上，街角的人物渐渐清晰。' }],
            references_used: [], model: 'mock', status: 'pending', readset: [], writeset: [], undo_id: null, created_at: now, expires_at: now + 86400 }
          proposals.set(proposal.proposal_id, proposal)
          answer = '提示词写了一版，看下面的卡片。'
        } else if (turn.workspace && turn.workspace !== 'workflow' && op === 'edit_composer') {
          composerPatch = { workspace: turn.workspace, base_revision: turn.composer?.revision ?? null, changes: { width: 1024, height: 1024 } }
          answer = '画幅改成 1024 × 1024 了。'
        } else if (run && name === 'studio_rewrite_prompt') {
          const node = run.workflow.steps.find(item => item.id === turn.selected_step) ?? script
          if (node && isShotStep(node.type)) {
            const shotNumber = Number(turn.message.match(/第\s*(\d+)\s*镜/)?.[1])
            const target = turn.selected_shot || mockShots(run, node).find(item => item.seq === shotNumber)?.shot_id
            const result = mockRewrite(run, node, { instruction: turn.message, shot_ids: target ? [target] : [],
              reference_round_ids: S.rounds.some(item => item.id === '018') ? ['018'] : [] })
            if (typeof result === 'string') { code = result; answer = errorCopy(code).text }
            else { proposal = result; answer = `${shotList(result.before.map(item => item.n))}写了一版，看下面的卡片。` }
          }
        }

        const tool = { name, ok: !code, code, call_id: exchangeId, op }
        const tools = changed ? [
          { name: 'studio_validate_workflow', ok: false, code: 'invalid_argument' as const, call_id: exchangeId + '-check' },
          tool, { name: 'studio_request_run', ok: true, call_id: exchangeId + '-run' },
        ] : [tool]
        const cards = proposal ? [proposal] : []
        const runRequest = changed && !editorConflict && run && script ? { step_id: script.id, single_step: true } : null
        const savedEditor = changed && (!run || editorConflict) ? { topic, workflow } : null
        recordMockUse(name, start, code, proposal?.proposal_id)

        if (key) {
          const savedFiles = chatImages.get(key) ?? new Map<string, string>()
          for (const [imgId, data] of files) savedFiles.set(imgId, data)
          chatImages.set(key, savedFiles)
          upsertConversationRow({
            id: exchangeId,
            user: turn.message,
            answer,
            attachments,
            tools,
            state: 'done',
            proposals: cards,
            editor_saved: editorSaved,
            editor_conflict: editorConflict,
            editor_revision: editorRevision,
            editor_error_code: editorErrorCode,
            run_request: runRequest,
            ...(savedEditor ? { editor: savedEditor } : {}),
            ...(createdRunId ? { created_run_id: createdRunId } : {}),
            operation_id: operation?.operation_id,
            operation_ids: operation ? [operation.operation_id] : [],
          })
          updateSessionState(false, answer, !streamMode)
          await persistChat(effScope, key, { newImages: inputs.some(input => 'data_url' in input) })
        }

        return [
          ...tools.map(row => ({ type: 'tool' as const, ...row,
            ...(createdRunId ? { created_run_id: createdRunId, open_run_id: openRunId, refresh_library: true } : {}),
            ...(operation ? { operations: [structuredClone(operation)] } : {}), ...(composerPatch ? { composer_patch: composerPatch } : {}) })),
          ...(key ? [{ type: 'session' as const, key, title: mockSessions.get(key)?.title || '' }] : []),
          { type: 'text_delta', text: answer },
          { type: 'done', message: answer, editor: changed && !editorSaved ? { topic, workflow } : null,
            editor_saved: editorSaved,
            editor_conflict: editorConflict,
            editor_revision: editorRevision,
            editor_error_code: editorErrorCode,
            ...(key && attachments.length ? { attachments } : {}),
            ...(createdRunId ? { created_run_id: createdRunId, open_run_id: openRunId } : {}),
            ...(refreshLibrary ? { refresh_library: true } : {}),
            run_request: runRequest,
            base_revision: editorSaved ? editorRevision : baseRevision,
            proposals: cards,
            operations: operation ? [structuredClone(operation)] : [],
            composer_patch: composerPatch },
        ] satisfies AgentEvent[]
      }

      const cancel = async () => {
        if (!key) return
        upsertConversationRow({
          id: exchangeId,
          user: turn.message,
          answer: '',
          attachments,
          tools: pendingTools,
          state: 'stopped',
          proposals: [],
          editor_saved: null,
          editor_conflict: null,
          editor_revision: null,
          editor_error_code: null,
          run_request: null,
          operation_ids: [],
        })
        updateSessionState(false, '', false)
        await persistChat(effScope, key)
      }

      if (streamMode) {
        if (key) {
          const savedFiles = chatImages.get(key) ?? new Map<string, string>()
          for (const [imgId, data] of files) savedFiles.set(imgId, data)
          chatImages.set(key, savedFiles)
          upsertConversationRow({
            id: exchangeId,
            user: turn.message,
            answer: '',
            attachments,
            tools: pendingTools,
            state: 'working',
            proposals: [],
            operation_ids: [],
          })
          updateSessionState(true, '', true)
        }
        const lease: MockTurnLease = {
          key,
          exchangeId,
          scopeKey: effScope,
          stopped: false,
          finished: false,
          timer: null,
          commit,
          cancel,
        }
        // Fallback auto-finalize if client disconnects before calling ?finish=1.
        lease.timer = setTimeout(() => {
          if (activeTurns.get(activeTurnKey) !== lease) return
          activeTurns.delete(activeTurnKey)
          if (!lease.stopped && !lease.finished) {
            lease.finished = true
            const commitPromise = lease.commit().then(events => {
              recordTerminalTurnResult(activeTurnKey, events)
              return events
            }).finally(() => {
              if (pendingTurnCommits.get(activeTurnKey)?.promise === commitPromise) {
                pendingTurnCommits.delete(activeTurnKey)
              }
            })
            pendingTurnCommits.set(activeTurnKey, { promise: commitPromise, key: lease.key, scopeKey: lease.scopeKey })
            void commitPromise
          }
        }, 2000)
        activeTurns.set(activeTurnKey, lease)
        return ok({ phase: 'started', events: startEvents, turn_id: exchangeId, key })
      }

      // Reserve per-key slot for non-stream turns too while awaiting commit.
      const syncLease: MockTurnLease = {
        key,
        exchangeId,
        scopeKey: effScope,
        stopped: false,
        finished: false,
        timer: null,
        commit,
        cancel,
      }
      activeTurns.set(activeTurnKey, syncLease)
      try {
        const finalEvents = await commit()
        syncLease.finished = true
        recordTerminalTurnResult(activeTurnKey, finalEvents)
        return ok([...startEvents, ...finalEvents] satisfies AgentEvent[])
      } finally {
        if (activeTurns.get(activeTurnKey) === syncLease) activeTurns.delete(activeTurnKey)
      }
    } finally {
      if (pendingTurnReservations.get(activeTurnKey) === reservation) {
        pendingTurnReservations.delete(activeTurnKey)
      }
    }
  }
  return fail(404, 'not_found')
}


setMockBackgroundWriting((runId, stepName, answer, stepId) => {
  rememberWriting(runId, 'workflow', stepName, answer, [], writingKey(runId)!, { background: true, step_id: stepId })
})

export {
  activeRewrites,
  agentRoute,
  body,
  bumpConversationRev,
  chatImages,
  conversationRevisions,
  conversations,
  hasActiveTurnForScope,
  mockOperations,
  mockRewrite,
  mockSessions,
  mockWrite,
  persistChat,
  proposals,
  recordMockUse,
  rememberWriting,
  writingKey,
}
