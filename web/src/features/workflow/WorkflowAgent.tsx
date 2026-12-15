import {
  ArrowUpDown, Check, CircleAlert, ChevronRight, Eye, History,
  MessageSquare, Minus, Sparkles, PanelRight, Play, SquarePen, Workflow, X,
} from 'lucide-react'
import { animate, AnimatePresence, motion, useMotionValue, useReducedMotion } from 'motion/react'
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { api, ApiError, promptChatEvent } from '../../api/client'
import type {
  AgentCommandCall, AgentPlugins as Inventory, AgentRunRequest, AgentSession, AgentSettings, AgentSettingsPatch, ChatImage, ChatImageRef, AgentQuestionBatch, ErrorCode,
  EditorSnapshot, Operation, Proposal, RunShotUpdate, RunStatus, SavedAgentExchange,
} from '../../api/types'
import { clamp, requestId } from '../../lib/util'
import { applyAssistantComposerPatch, assistantComposerContext, useStore } from '../../store/store'
import { expand, fade, instant, quick, spring, springSmall } from '../../ui/motion'
import { Seg } from '../../ui/Overlay'
import { ResizeHandle, syncSavedPanelWidths } from '../../ui/ResizeHandle'
import { AgentComposer } from './AgentComposer'
import { ChatImages } from './ChatImages'
import { ChatMarkdown } from './ChatMarkdown'
import { AgentConnectGuide } from './AgentConnectGuide'
import { AgentPlugins } from './AgentPlugins'
import { AgentQuestionForm } from './AgentQuestionForm'
import { AgentStatusCapsule } from './AgentStatusCapsule'
import {
  AGENT_COPY as C, ERROR_ACTION_LABELS, errorCopy, relativeTime,
  type ErrorAction, type HarnessErrorCode,
} from './agentCopy'
import { ConflictBar } from './ConflictBar'
import { ModelPicker } from './ModelPicker'
import { OperationCard, operationActive, operationNeedsAttention, operationReconciling } from './OperationCard'
import { publishProposalStatus, WorkflowProposal } from './ProposalCard'
import { SessionHistoryDrawer, type PendingAction } from './SessionHistoryDrawer'
import { buildCommands, matchModel, type SlashCommand } from './slashCommands'
import { ToolBadges } from './ToolBadges'
import { composerClient, useComposerBridge } from './useComposerBridge'
import { useAgentSessions } from './useAgentSessions'
import { useChatImages } from './useChatImages'

export interface AgentBinding {
  editor: EditorSnapshot
  runId?: string
  draftId?: string
  composerScope?: string
  workspace?: 'image' | 'video'
  status?: RunStatus
  locked?: boolean
  beforeSend?: () => Promise<boolean>
  apply: (next: EditorSnapshot, revision: string | null) => Promise<EditorSnapshot>
  refresh?: () => Promise<EditorSnapshot | void>
  onShotUpdate?: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  openRun: (id: string, handoff?: { fromKey: string; exchanges: SavedAgentExchange[] }) => void
  carriedChat?: { fromKey: string; exchanges: SavedAgentExchange[] } | null
  run: (request: AgentRunRequest) => void
}

interface Exchange extends Omit<SavedAgentExchange, 'state' | 'attachments' | 'questions'> {
  state: 'working' | 'done' | 'error' | 'stopped' | 'stale'
  attachments?: ChatImage[]
  fresh?: boolean
  dismissedProposalIds?: string[]
  questions?: AgentQuestionBatch[]
  applied?: string
  action?: AgentRunRequest | null
  version?: string
  error?: { code?: HarnessErrorCode | ErrorCode; message?: string; runId?: string; unsaved?: boolean }
}

interface PreviewState {
  session: AgentSession
  exchanges: Exchange[]
  operations: Operation[]
  hadNewReply: boolean
}

interface DetachedTurn {
  key: string
  original: string
  baseEditor: EditorSnapshot
  status?: RunStatus
  runId?: string
  workspace?: 'image' | 'video'
}

const chat = C.agent
const RECONCILE_BACKOFF = [1500, 3000, 6000, 12000] as const
const tabs = [{ id: 'chat', label: chat.tabs.chat }, { id: 'plugins', label: chat.tabs.plugins }] as const
type Tab = typeof tabs[number]['id']
type Dock = 'right' | 'float' | 'sheet'
type Point = { x: number; y: number }
const screenDock = (): Dock => innerWidth <= 760 ? 'sheet' : innerWidth <= 1280 ? 'float' : 'right'
const version = ({ workflow, topic }: EditorSnapshot) =>
  JSON.stringify([topic, workflow.name, workflow.description, workflow.default_topic, workflow.variables ?? {}, workflow.steps])

function sceneCountLabel(baseEditor: EditorSnapshot, next: EditorSnapshot) {
  const stepChanged = next.workflow.steps.find(item => item.type === 'llm_script' &&
    baseEditor.workflow.steps.some(previous => previous.id === item.id && previous.config.scene_count !== item.config.scene_count))
  const previous = baseEditor.workflow.steps.find(item => item.id === stepChanged?.id)
  return previous && stepChanged
    ? chat.applied.sceneCount(previous.config.scene_count, stepChanged.config.scene_count)
    : undefined
}

function exchangeOperationIds(exchange: Pick<SavedAgentExchange, 'operation_ids' | 'operation_id'>) {
  if (exchange.operation_ids?.length) return exchange.operation_ids
  return exchange.operation_id ? [exchange.operation_id] : []
}

function savedProposals(saved: Proposal[] | undefined, local: Proposal[] | undefined) {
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

function turnHistory(rows: readonly Exchange[]) {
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

function mergeHistory(saved: SavedAgentExchange[], current: Exchange[], writing = false): Exchange[] {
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
    } else if (!row.fresh && row.state === 'working' && !writing) {
      pending.push({
        ...row,
        state: 'error',
        questions: row.questions?.map(q => q.outcome ? q : { ...q, outcome: 'cancelled' as const }),
      })
    } else if (!(saved.length >= 24 && (firstSaved < 0 || index < firstSaved) && row.state === 'done')) {
      pending.push(row)
    }
  }
  tail.push(...pending)
  const ordered: Exchange[] = []
  for (const row of saved) {
    const prior = before.get(row.id)
    if (prior) ordered.push(...prior)
    const own = local.get(row.id)
    const proposals = savedProposals(row.proposals, own?.proposals)
    const operation_ids = [...new Set([
      ...(row.operation_ids ?? []), ...(own ? exchangeOperationIds(own) : []), ...exchangeOperationIds(row),
    ])]
    const questions = row.questions?.length
      ? row.questions
      : row.state === 'working'
        ? own?.questions
        : own?.questions?.map(q => q.outcome ? q : { ...q, outcome: 'cancelled' as const })
    if (own && (own.state === 'stale' ||
        (own.state === 'error' && row.state === 'error') ||
        (own.state === 'stopped' && row.state === 'stopped') ||
        (own.fresh && (own.state === 'working' || row.state === 'working')))) {
      ordered.push({
        ...own,
        attachments: row.attachments?.length ? row.attachments : own.attachments,
        proposals,
        operation_ids,
        created_run_id: own.created_run_id ?? row.created_run_id,
        questions: (own.fresh && own.state === 'working') ? own.questions : (questions ?? own.questions),
      })
    } else {
      ordered.push({
        ...row,
        tools: row.tools.filter(tool => typeof tool.name === 'string'),
        applied: own?.applied, action: own?.action, version: own?.version, proposals,
        created_run_id: own?.created_run_id ?? row.created_run_id,
        dismissedProposalIds: own?.dismissedProposalIds,
        questions,
        operation_ids,
      })
    }
  }
  return [...ordered, ...tail]
}

function splitCommandBubble(text: string): { cmd: string; rest: string } | null {
  if (!text.startsWith('/')) return null
  const match = /^(\/[^\s]+)([\s\S]*)$/.exec(text)
  if (!match) return null
  return { cmd: match[1], rest: match[2] }
}

export function WorkflowAgent({ binding, selected, selectedShot, clearSelection, open, setOpen }: {
  binding: AgentBinding; selected: string; selectedShot?: { id: string; n: number };
  clearSelection: () => void; open: boolean; setOpen: (open: boolean) => void
}) {
  const reduce = useReducedMotion()
  const scopeKey = binding.runId || binding.composerScope || (binding.draftId ? 'wr_' + binding.draftId : '')
  const [activeKey, setActiveKey] = useState(scopeKey)
  const chatImages = useChatImages(activeKey)
  const [resolvedScope, setResolvedScope] = useState('')
  const [preview, setPreview] = useState<PreviewState | null>(null)
  const drafts = useRef(new Map<string, string>())
  const [pending, setPending] = useState<PendingAction | null>(null)
  const pendingConfirmed = useRef(false)
  const openAfterScope = useRef<{ scope: string; key: string } | null>(null)

  const [exchanges, setExchanges] = useState<Exchange[]>([])
  const [conversationLoadedKey, setConversationLoadedKey] = useState('')
  const exchangeRef = useRef(exchanges)
  exchangeRef.current = exchanges
  const [operations, setOperations] = useState<Operation[]>([])
  const operationRef = useRef<Operation[]>([])
  const operationVersion = useRef(0)
  const pinnedBottomIds = useRef(new Set<string>())
  const detachedTurns = useRef(new Map<string, DetachedTurn>())
  const handledRemoteEditors = useRef(new Set<string>())
  const conversationReady = !!preview || !scopeKey || !activeKey
    || conversationLoadedKey === activeKey || exchanges.length > 0
  const [input, setInput] = useState('')
  const [sending, setBusy] = useState(false)
  const writing = exchanges.find(row => row.state === 'working')
  const busy = sending || !!writing
  const [chatRevision, setChatRevision] = useState(0)
  const [promptRequests, setPromptRequests] = useState({ scope: scopeKey, count: 0 })
  const watchPrompts = (promptRequests.scope === scopeKey && promptRequests.count > 0) || binding.status === 'running'
  const [stopping, setStopping] = useState(false)
  const [unread, setUnread] = useState(false)
  const [tab, setTab] = useState<Tab>('chat')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [slashOpen, setSlashOpen] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [modelQuery, setModelQuery] = useState('')
  const [clearConfirm, setClearConfirm] = useState(false)
  const [helpNote, setHelpNote] = useState(false)
  const [retryingConnect, setRetryingConnect] = useState(false)
  const [inventory, setInventory] = useState<Inventory | null>(null)
  const [agentSettings, setAgentSettings] = useState<AgentSettings | null>(null)
  const [savingSettings, setSavingSettings] = useState(false)
  const [loadFailed, setLoadFailed] = useState(false)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const [screen, setScreen] = useState(screenDock)
  const [free, setFree] = useState(false)
  const [sheetTop, setSheetTop] = useState(false)
  const [jump, setJump] = useState(false)
  const dock = screen === 'sheet' ? 'sheet' : free ? 'free' : screen
  const [x, y] = [useMotionValue(0), useMotionValue(0)]
  const [originX, originY] = [useMotionValue(1), useMotionValue(1)]
  const moveAnimation = useRef<{ stop: () => void } | null>(null)
  const pendingJump = useRef<Point | null>(null)
  const drag = useRef<{ start: Point; translation: Point; moved: boolean } | null>(null)
  const resizeStart = useRef<{ x: number; right: number } | null>(null)
  const panel = useRef<HTMLElement>(null)
  const launcher = useRef<HTMLButtonElement>(null)
  const historyBtn = useRef<HTMLButtonElement>(null)
  const launchRect = useRef<DOMRect | null>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const logContent = useRef<HTMLDivElement>(null)
  const nearBottom = useRef(true)
  const immediateScroll = useRef(false)
  const latest = useRef(binding)
  latest.current = binding
  const shown = useRef({ open, tab, drawerOpen, preview: !!preview })
  shown.current = { open, tab, drawerOpen, preview: !!preview }
  const request = useRef<{ controller: AbortController; id: string; started: boolean; key: string } | null>(null)

  const step = binding.editor.workflow.steps.find(item => item.id === selected)
  const titleId = useId()
  const drawerId = useId()
  const settings = useStore(s => s.openSheet)
  const toast = useStore(s => s.toast)
  const dsh = useStore(s => s.dsh)
  const loadDsh = useStore(s => s.loadDsh)
  const colabAuthed = useStore(s => s.status?.colab.authed)
  const locked = !!binding.locked
  const connected = !!dsh?.connected

  useComposerBridge(connected && resolvedScope === scopeKey && !sending ? activeKey : '', binding.workspace)
  const sessionsHook = useAgentSessions(scopeKey)
  const commands = useMemo(() => buildCommands(dsh?.commands), [dsh?.commands])

  const prevScopeRef = useRef(scopeKey)
  const activeKeyRef = useRef(activeKey)
  activeKeyRef.current = activeKey
  const inputRef = useRef(input)
  inputRef.current = input

  function switchActiveSession(nextKey: string, saveDraft = true) {
    if (activeKeyRef.current && saveDraft) {
      drafts.current.set(activeKeyRef.current, inputRef.current)
    }
    setExchanges([])
    setConversationLoadedKey('')
    setOperations([])
    operationRef.current = []
    operationVersion.current++
    pinnedBottomIds.current.clear()
    setPreview(null)
    setClearConfirm(false)
    setHelpNote(false)
    setSlashOpen(false)
    setModelOpen(false)
    immediateScroll.current = true
    setActiveKey(nextKey)
    setInput(drafts.current.get(nextKey) ?? '')
  }

  // 上下文（scopeKey）切换或首次挂载时，解析当前上下文的活动会话
  useEffect(() => {
    const scopeChanged = prevScopeRef.current !== scopeKey
    if (scopeChanged) {
      if (prevScopeRef.current) drafts.current.set(activeKeyRef.current, inputRef.current)
      prevScopeRef.current = scopeKey
      setExchanges([])
      setConversationLoadedKey('')
      setOperations([])
      operationRef.current = []
      operationVersion.current++
      pinnedBottomIds.current.clear()
      detachedTurns.current.clear()
      handledRemoteEditors.current.clear()
      setPreview(null)
      setPending(null)
      pendingConfirmed.current = false
      setClearConfirm(false)
      setHelpNote(false)
      immediateScroll.current = true
      setActiveKey(scopeKey)
      setInput(drafts.current.get(scopeKey) ?? '')
    }
    if (!scopeKey) {
      setResolvedScope('')
      setConversationLoadedKey('')
      pinnedBottomIds.current.clear()
      detachedTurns.current.clear()
      handledRemoteEditors.current.clear()
      return
    }
    let alive = true
    const targetOpen = openAfterScope.current
    if (targetOpen && targetOpen.scope === scopeKey) {
      openAfterScope.current = null
      void api.wf.activateSession(targetOpen.key).then(activated => {
        if (!alive) return
        if (activated.key !== activeKeyRef.current) switchActiveSession(activated.key)
        setResolvedScope(scopeKey)
      }).catch(() => {
        if (alive) setResolvedScope(scopeKey)
      })
      return () => { alive = false }
    }
    void api.wf.sessions({ scope: scopeKey, limit: 30 }).then(res => {
      if (!alive) return
      const activeSession = res.sessions.find(s => s.scope === scopeKey && s.active && !s.background)
      const resolvedKey = activeSession?.key || scopeKey
      if (resolvedKey !== activeKeyRef.current) {
        switchActiveSession(resolvedKey)
      }
      setResolvedScope(scopeKey)
    }).catch(() => {
      if (alive) setResolvedScope(scopeKey)
    })
    return () => { alive = false }
  }, [scopeKey]) // eslint-disable-line react-hooks/exhaustive-deps

  function rememberOperations(incoming: Operation[], polled = false) {
    const previous = operationRef.current
    if (polled && !shown.current.open) {
      for (const op of incoming) {
        const before = previous.find(item => item.operation_id === op.operation_id)
        if (!before || !operationActive(before.state)) continue
        if (op.state === 'done') toast(C.toast.operationDone(op.done, op.kind), 'ok')
        else if (op.state === 'partial' || op.state === 'failed') {
          const failed = op.items.filter(item => item.state === 'failed').length
          if (failed) toast(C.toast.operationFailed(failed), 'err')
        }
      }
    }
    const next = polled ? incoming : [
      ...incoming, ...previous.filter(item => !incoming.some(op => op.operation_id === item.operation_id)),
    ]
    if (JSON.stringify(next) === JSON.stringify(previous)) return
    operationVersion.current++
    operationRef.current = next
    setOperations(next)
  }

  const [syncStalled, setSyncStalled] = useState(false)
  const [syncNonce, setSyncNonce] = useState(0)
  const watching = operations.some(op => operationActive(op.state))
  const hasAwaiting = open && operations.some(op => op.state === 'awaiting_approval')
  const reconciling = open && !watching && operations.some(operationReconciling)
  useEffect(() => {
    if (!open) return
    let alive = true
    void api.wf.agentSettings().then(res => { if (alive) setAgentSettings(res) }).catch(() => {})
    return () => { alive = false }
  }, [open, tab])
  async function updateAgentSettings(patch: AgentSettingsPatch) {
    setSavingSettings(true)
    try {
      const next = await api.wf.updateAgentSettings(patch)
      setAgentSettings(next)
    } catch {
      toast(C.plugins.autoConfirm.saveFailed, 'err')
    } finally {
      setSavingSettings(false)
    }
  }
  useEffect(() => {
    if (!activeKey || resolvedScope !== scopeKey) return
    let active = true
    let timer = 0
    let reconcileAttempt = 0
    setSyncStalled(false)
    async function poll() {
      const ver = operationVersion.current
      try {
        const result = await api.wf.operations(activeKey)
        if (!active) return
        if (ver !== operationVersion.current) {
          // A streamed or local update won the race. Fetch a fresh list even if every card is idle.
          timer = window.setTimeout(poll, 0)
          return
        }
        rememberOperations(result.operations, true)
      } catch { /* The next poll will reload the ledger. */ }
      if (!active) return
      if (operationRef.current.some(op => operationActive(op.state))) {
        reconcileAttempt = 0
        setSyncStalled(false)
        timer = window.setTimeout(poll, 1200)
      } else if (open && operationRef.current.some(operationReconciling)) {
        const delay = RECONCILE_BACKOFF[reconcileAttempt++]
        if (delay !== undefined) timer = window.setTimeout(poll, delay)
        else setSyncStalled(true)
      } else if (open && operationRef.current.some(op => op.state === 'awaiting_approval')) {
        setSyncStalled(false)
        timer = window.setTimeout(poll, 4000)
      } else {
        setSyncStalled(false)
      }
    }
    void poll()
    return () => { active = false; clearTimeout(timer) }
  }, [activeKey, scopeKey, resolvedScope, open, watching, hasAwaiting, reconciling, colabAuthed, syncNonce]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    function show(event: Event) {
      const detail = (event as CustomEvent<{ scope: string; finished: boolean; key?: string }>).detail
      if (detail.scope !== scopeKey) return
      setPromptRequests(previous => ({
        scope: scopeKey,
        count: Math.max(0, (previous.scope === scopeKey ? previous.count : 0) + (detail.finished ? -1 : 1)),
      }))
      if (!detail.finished) {
        if (resolvedScope === scopeKey) detail.key = activeKeyRef.current
        setOpen(true); setTab('chat'); setPreview(null); setDrawerOpen(false)
      }
      setChatRevision(v => v + 1)
    }
    window.addEventListener(promptChatEvent, show)
    return () => window.removeEventListener(promptChatEvent, show)
  }, [scopeKey, resolvedScope, setOpen])

  const trackingDetached = !sending && (
    exchanges.some(row => row.state === 'working' && !row.fresh)
    || detachedTurns.current.size > 0
  )

  useEffect(() => {
    if (!busy && stopping) setStopping(false)
  }, [busy, stopping])

  useEffect(() => {
    if ((!open && !trackingDetached) || !activeKey || resolvedScope !== scopeKey) return
    let active = true
    let timer = 0
    let inFlight = false
    let queued = false
    let initialized = false
    let pending = exchangeRef.current.some(row => row.state === 'working')
    let wasWriting = pending
    let failed = false
    const seenOperations = new Set<string>()
    const seenDone = new Set<string>()

    function schedule() {
      if (!active) return
      clearTimeout(timer)
      if (watchPrompts || pending) {
        timer = window.setTimeout(() => void load(), 1200)
      } else if (open && document.visibilityState === 'visible') {
        timer = window.setTimeout(() => void load(), 4000)
      }
    }

    async function load() {
      if (!active) return
      if (inFlight) {
        queued = true
        return
      }
      inFlight = true
      clearTimeout(timer)
      try {
        const hadDetachedWorking = exchangeRef.current.some(row => row.state === 'working' && !row.fresh)
        const alreadyDoneLocal = new Set(exchangeRef.current.filter(row => row.state === 'done').map(row => row.id))
        const { exchanges: saved, writing } = await api.wf.conversation(activeKey)
        const visibleSaved = saved.filter(row => !row.background)
        pending = !!writing || visibleSaved.some(row => row.state === 'working')
        failed = false
        if (active) {
          const resolvedDetached: Array<{ row: SavedAgentExchange; handoff: DetachedTurn }> = []
          for (const row of visibleSaved) {
            const handoff = detachedTurns.current.get(row.id)
            if (handoff && handoff.key === activeKey && row.state !== 'working') {
              detachedTurns.current.delete(row.id)
              resolvedDetached.push({ row, handoff })
            }
          }
          if (!writing) {
            for (const [turnId, handoff] of [...detachedTurns.current.entries()]) {
              if (handoff.key === activeKey && !visibleSaved.some(row => row.id === turnId)) {
                detachedTurns.current.delete(turnId)
              }
            }
          }
          setExchanges(current => {
            const next = mergeHistory(visibleSaved, current, !!writing)
            return JSON.stringify(next) === JSON.stringify(current) ? current : next
          })
          setConversationLoadedKey(activeKey)
          for (const { row, handoff } of resolvedDetached) {
            if (row.state !== 'done' || (!row.editor && !row.run_request)) continue
            if (handledRemoteEditors.current.has(row.id)) continue
            if (handoff.runId || handoff.workspace) continue
            handledRemoteEditors.current.add(row.id)
            const current = latest.current
            if (current.runId || current.workspace || activeKeyRef.current !== handoff.key) continue
            if (current.locked || version(current.editor) !== handoff.original || current.status !== handoff.status) {
              amend(row.id, { state: 'stale' })
              continue
            }
            const next = row.editor ? await current.apply(row.editor, null) : current.editor
            if (activeKeyRef.current === handoff.key) {
              amend(row.id, {
                applied: row.editor ? (sceneCountLabel(handoff.baseEditor, next) ?? chat.applied.workflow) : undefined,
                action: row.run_request ?? undefined,
                version: version(next),
              })
            }
          }
          const newlyLinked = visibleSaved.flatMap(exchangeOperationIds).filter(id => !seenOperations.has(id))
          for (const id of newlyLinked) seenOperations.add(id)
          const needsOpsSync = newlyLinked.some(id => !operationRef.current.some(op => op.operation_id === id))
          const completedIds = visibleSaved.filter(row => row.state === 'done').map(row => row.id)
          const newlyCompleted = initialized
            ? completedIds.filter(id => !seenDone.has(id) && !alreadyDoneLocal.has(id))
            : []
          for (const id of completedIds) seenDone.add(id)
          const remoteFinished = (hadDetachedWorking && !pending)
            || resolvedDetached.some(({ row }) => row.state === 'done')
            || (initialized && ((wasWriting && !pending) || newlyCompleted.length > 0))
          initialized = true
          wasWriting = pending
          if (needsOpsSync || (remoteFinished && !request.current)) {
            setSyncNonce(n => n + 1)
          }
          if (remoteFinished && !request.current) {
            void useStore.getState().loadWf()
            void useStore.getState().loadRounds()
            void useStore.getState().refresh()
            if (!shown.current.open || shown.current.tab !== 'chat') setUnread(true)
            if (shown.current.preview) setPreview(prev => prev ? { ...prev, hadNewReply: true } : prev)
            if (shown.current.drawerOpen) void sessionsHook.reload()
            const refreshed = await latest.current.refresh?.().catch(() => undefined)
            if (refreshed) {
              for (const { row, handoff } of resolvedDetached) {
                if (row.state === 'done' && handoff.runId && activeKeyRef.current === handoff.key) {
                  const applied = version(refreshed) !== handoff.original
                    ? (sceneCountLabel(handoff.baseEditor, refreshed) ?? chat.applied.workflow)
                    : undefined
                  if (applied || row.run_request) {
                    amend(row.id, {
                      ...(applied ? { applied } : {}),
                      ...(row.run_request ? { action: row.run_request } : {}),
                      version: version(refreshed),
                    })
                  }
                }
              }
            }
          }
        }
      } catch {
        if (active) {
          setConversationLoadedKey(activeKey)
          if (!failed && document.visibilityState === 'visible') toast(C.toast.historyFailed, 'err')
        }
        failed = true
      } finally {
        inFlight = false
        if (active) {
          if (queued) {
            queued = false
            void load()
          } else {
            schedule()
          }
        }
      }
    }

    function resume() {
      if (!active || document.visibilityState === 'hidden') return
      if (open) setSyncNonce(n => n + 1)
      void load()
    }

    document.addEventListener('visibilitychange', resume)
    window.addEventListener('pageshow', resume)
    window.addEventListener('online', resume)
    void load()
    return () => {
      active = false
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', resume)
      window.removeEventListener('pageshow', resume)
      window.removeEventListener('online', resume)
    }
  }, [activeKey, scopeKey, resolvedScope, open, trackingDetached, chatRevision, watchPrompts, toast]) // eslint-disable-line react-hooks/exhaustive-deps

  // 面板打开且离线时轮询连接状态：4 秒 × 3 次，之后 15 秒一次；连上或关闭后停止
  useEffect(() => {
    if (!open) return
    if (dsh === null) {
      void loadDsh()
      return
    }
    if (dsh.connected) return
    let alive = true
    let attempts = 0
    let timer = 0
    function scheduleNext() {
      const delay = attempts < 3 ? 4000 : 15000
      timer = window.setTimeout(async () => {
        attempts++
        await loadDsh()
        if (alive && !useStore.getState().dsh?.connected) scheduleNext()
      }, delay)
    }
    scheduleNext()
    return () => { alive = false; clearTimeout(timer) }
  }, [open, dsh?.connected, dsh === null, loadDsh])

  // 打开历史抽屉时拉取会话列表
  useEffect(() => {
    if (open && drawerOpen) {
      void sessionsHook.reload()
    }
  }, [open, drawerOpen, sessionsHook.reload])

  useEffect(() => {
    if (!open) return
    setLoadFailed(false)
    setInventory({
      builtin_tools: dsh?.builtin_tools ?? {},
      plugin: { id: 'colabreel', name: 'colabreel', version: dsh?.plugin_version ?? '', description: '', tool: '', installed: true, enabled: true },
      web_url: dsh?.web_url ?? null,
      running: !!dsh?.running,
      preset: dsh?.preset ?? '',
      plugins: dsh?.plugins ?? [],
      skills: dsh?.skills ?? [],
    })
  }, [open, loadAttempt, dsh])

  useEffect(() => () => { request.current?.controller.abort() }, [])
  useEffect(() => {
    function resize() {
      moveAnimation.current?.stop()
      moveAnimation.current = null
      pendingJump.current = null
      drag.current = null
      x.jump(0)
      y.jump(0)
      setSlashOpen(false)
      setModelOpen(false)
      setScreen(screenDock())
      setFree(false)
      setSheetTop(false)
    }
    window.addEventListener('resize', resize)
    return () => { window.removeEventListener('resize', resize); moveAnimation.current?.stop() }
  }, [x, y])

  function setOrigin(rect: DOMRect | null) {
    const element = panel.current
    if (!element || !rect) return
    originX.set((rect.left + rect.width / 2 - element.offsetLeft - x.get()) / element.offsetWidth)
    originY.set((rect.top + rect.height / 2 - element.offsetTop - y.get()) / element.offsetHeight)
  }

  useLayoutEffect(() => {
    if (open) setOrigin(launchRect.current ?? launcher.current?.getBoundingClientRect() ?? null)
  }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!open || tab !== 'chat' || drawerOpen) return
    nearBottom.current = true
    immediateScroll.current = true
    setJump(false)
    setUnread(false)
    if (log.current) log.current.scrollTop = log.current.scrollHeight
    const raf = requestAnimationFrame(() => {
      if (log.current && nearBottom.current) {
        log.current.scrollTop = log.current.scrollHeight
        setJump(false)
      }
    })
    if (matchMedia('(pointer: fine)').matches && !preview && connected) {
      composer.current?.focus({ preventScroll: true })
    }
    return () => cancelAnimationFrame(raf)
  }, [open, tab, drawerOpen]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const content = logContent.current
    const element = log.current
    if (!open || tab !== 'chat' || drawerOpen || !content || !element) return
    const observer = new ResizeObserver(() => {
      if (nearBottom.current) {
        element.scrollTop = element.scrollHeight
        setJump(false)
      }
    })
    observer.observe(content)
    observer.observe(element)
    return () => observer.disconnect()
  }, [open, tab, drawerOpen, activeKey, preview])

  useLayoutEffect(() => {
    const element = log.current
    if (!open || tab !== 'chat' || drawerOpen || !element || !conversationReady) return
    if (immediateScroll.current) {
      element.scrollTop = element.scrollHeight
      nearBottom.current = true
      setJump(false)
      if (exchanges.length > 0 || operations.length > 0 || preview || helpNote || binding.carriedChat?.exchanges.length) {
        immediateScroll.current = false
      }
      return
    }
    if (nearBottom.current) {
      element.scrollTo({ top: element.scrollHeight, behavior: reduce ? 'auto' : 'smooth' })
    }
  }, [exchanges, operations, preview, helpNote, activeKey, open, tab, drawerOpen, reduce, binding.carriedChat, conversationReady])

  function openPanel() {
    launchRect.current = launcher.current?.getBoundingClientRect() ?? null
    immediateScroll.current = true
    setOpen(true)
    setUnread(false)
  }

  function close() {
    setOrigin(launchRect.current)
    pinnedBottomIds.current.clear()
    setExchanges(rows => rows.map(row => row.fresh ? { ...row, fresh: false } : row))
    setSlashOpen(false)
    setModelOpen(false)
    setOpen(false)
    requestAnimationFrame(() => launcher.current?.focus({ preventScroll: true }))
  }

  function selectTab(next: Tab) {
    if (tab === next) return
    setExchanges(rows => rows.map(row => row.fresh ? { ...row, fresh: false } : row))
    if (next === 'chat') setUnread(false)
    setSlashOpen(false)
    setModelOpen(false)
    setTab(next)
  }

  function inside(element: HTMLElement, point: Point) {
    return {
      x: clamp(point.x, 0, Math.max(0, innerWidth - element.offsetWidth)),
      y: clamp(point.y, 0, Math.max(0, innerHeight - element.offsetHeight)),
    }
  }

  useLayoutEffect(() => {
    const target = pendingJump.current
    if (!target) return
    pendingJump.current = null
    x.jump(target.x)
    y.jump(target.y)
  }, [free, x, y])

  useLayoutEffect(() => {
    syncSavedPanelWidths()
    const element = panel.current
    if (!open || dock !== 'free' || !element) return
    const bounded = inside(element, { x: x.get(), y: y.get() })
    if (bounded.x !== x.get()) x.jump(bounded.x)
    if (bounded.y !== y.get()) y.jump(bounded.y)
  }, [open, dock, x, y])

  useEffect(() => {
    const element = panel.current
    if (!open || dock !== 'free' || !element) return
    const observer = new ResizeObserver(() => {
      if (drag.current || moveAnimation.current) return
      const bounded = inside(element, { x: x.get(), y: y.get() })
      if (bounded.x !== x.get()) x.jump(bounded.x)
      if (bounded.y !== y.get()) y.jump(bounded.y)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [open, dock, x, y])

  function movePanel(point: Point, targetDock: 'free' | Dock) {
    const element = panel.current
    if (!element) return
    setSlashOpen(false)
    setModelOpen(false)
    moveAnimation.current?.stop()
    moveAnimation.current = null
    const target = inside(element, point)
    const finish = () => {
      const nextFree = targetDock === 'free'
      const nextPoint = nextFree ? target : { x: 0, y: 0 }
      const wasFree = panel.current?.dataset.dock === 'free'
      if (nextFree === wasFree) {
        pendingJump.current = null
        x.jump(nextPoint.x)
        y.jump(nextPoint.y)
      } else {
        pendingJump.current = nextPoint
        setFree(nextFree)
      }
    }
    if (reduce) { finish(); return }
    const horizontal = animate(x, target.x - element.offsetLeft, spring)
    const vertical = animate(y, target.y - element.offsetTop, spring)
    const control = { stop: () => {
      horizontal.stop()
      vertical.stop()
    } }
    moveAnimation.current = control
    void Promise.all([horizontal, vertical]).then(() => {
      if (moveAnimation.current !== control) return
      moveAnimation.current = null
      finish()
    })
  }

  function moveAside() {
    const element = panel.current
    if (!element) return
    setSlashOpen(false)
    setModelOpen(false)
    if (screen === 'sheet') { setSheetTop(value => !value); return }
    const current = element.getBoundingClientRect()
    const gap = screen === 'right' ? 16 : 20
    const left = current.left + current.width / 2 > innerWidth / 2
    if (screen === 'right' && !left) { resetDock(); return }
    movePanel({ x: left ? gap : innerWidth - element.offsetWidth - gap, y: current.top }, 'free')
  }

  function resetDock() {
    const element = panel.current
    if (!element || screen === 'sheet' || (dock !== 'free' && !moveAnimation.current)) return
    const top = Number.parseFloat(getComputedStyle(element).getPropertyValue('--bar-bottom')) || 0
    movePanel(screen === 'right'
      ? { x: innerWidth - element.offsetWidth - 6, y: top + 10 }
      : { x: innerWidth - element.offsetWidth - 20, y: innerHeight - element.offsetHeight - 20 }, screen)
  }

  function dragStart(event: PointerEvent<HTMLElement>) {
    if (screen === 'sheet' || event.button !== 0 || (event.target as Element).closest('button, [role="separator"]')) return
    setSlashOpen(false)
    setModelOpen(false)
    moveAnimation.current?.stop()
    moveAnimation.current = null
    pendingJump.current = null
    drag.current = { start: { x: event.clientX, y: event.clientY }, translation: { x: x.get(), y: y.get() }, moved: false }
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  function dragMove(event: PointerEvent<HTMLElement>) {
    const active = drag.current, element = panel.current
    if (!active || !element) return
    const dx = event.clientX - active.start.x, dy = event.clientY - active.start.y
    if (!active.moved && Math.abs(dx) + Math.abs(dy) < 4) return
    active.moved = true
    const next = inside(element, { x: element.offsetLeft + active.translation.x + dx, y: element.offsetTop + active.translation.y + dy })
    x.set(next.x - element.offsetLeft)
    y.set(next.y - element.offsetTop)
  }

  function dragEnd() {
    const active = drag.current, element = panel.current
    drag.current = null
    if (!active?.moved || !element || screen === 'sheet') return
    const point = inside(element, { x: element.offsetLeft + x.get(), y: element.offsetTop + y.get() })
    x.jump(point.x)
    y.jump(point.y)
    setFree(true)
  }

  function amend(id: string, patch: Partial<Exchange>) {
    setExchanges(rows => rows.map(row => row.id === id ? { ...row, ...patch } : row))
  }

  function updateProposal(proposal: Proposal) {
    setExchanges(rows => rows.map(row => {
      if (!row.proposals?.some(item => item.proposal_id === proposal.proposal_id)) return row
      return { ...row, proposals: savedProposals([proposal], row.proposals) }
    }))
  }

  function dismissProposal(exchangeId: string, proposalId: string) {
    setExchanges(rows => rows.map(row => row.id === exchangeId
      ? { ...row, dismissedProposalIds: [...(row.dismissedProposalIds ?? []), proposalId] } : row))
  }

  function fill(text: string, opts?: { force?: boolean }) {
    if (latest.current.locked || (preview && !opts?.force)) return
    setInput(text)
    requestAnimationFrame(() => composer.current?.focus({ preventScroll: true }))
  }

  async function send(text: string, consumeDraft = false, command?: AgentCommandCall, images: ChatImage[] = []) {
    const message = text.trim() || (images.length ? chat.composer.imagePrompt : '')
    if (!message || busy || request.current || latest.current.locked || preview) return
    const targetKey = activeKeyRef.current
    const active = { controller: new AbortController(), id: requestId(), started: false, key: targetKey }
    const { id, controller } = active
    request.current = active
    setBusy(true)
    if (consumeDraft) {
      setInput('')
      chatImages.clear(targetKey)
    }
    for (const opId of [...pinnedBottomIds.current]) {
      const op = operationRef.current.find(item => item.operation_id === opId)
      if (!op || !operationNeedsAttention(op)) pinnedBottomIds.current.delete(opId)
    }
    setExchanges(rows => [...rows, { id, user: message, answer: '', state: 'working', attachments: images, tools: [], fresh: true }])
    let original: string | undefined
    let baseSnapshot: Pick<DetachedTurn, 'baseEditor' | 'status' | 'runId' | 'workspace'> | undefined
    let needsRunRefresh = false
    let needsLibraryRefresh = false
    let detached = false
    try {
      if (latest.current.beforeSend && !(await latest.current.beforeSend())) {
        amend(id, { state: 'error', error: { code: 'busy', unsaved: true } })
        return
      }
      controller.signal.throwIfAborted()
      const base = latest.current
      if (base.locked) throw new ApiError(409, '', 'busy')
      original = version(base.editor)
      baseSnapshot = { baseEditor: base.editor, status: base.status, runId: base.runId, workspace: base.workspace }
      const done = await api.wf.agentTurn({
        ...base.editor, selected_step: selected, selected_shot: selectedShot?.id,
        run_id: base.runId, draft_id: base.draftId, turn_id: id, message,
        conversation_key: targetKey || undefined,
        command: command ?? undefined,
        images: images.length ? images.map(image => 'id' in image ? image : { name: image.name, data_url: image.data_url }) : undefined,
        history: turnHistory([
          ...(activeKey === scopeKey && base.carriedChat?.exchanges.length
            ? base.carriedChat.exchanges.filter(c => !exchangeRef.current.some(r => r.id === c.id)).map(c => ({ ...c, fresh: false }))
            : []),
          ...exchangeRef.current,
        ]),
        workspace: base.workspace, composer_scope: base.composerScope,
        composer: base.workspace ? assistantComposerContext() : undefined,
        composer_client: base.workspace ? composerClient : undefined,
      }, controller.signal, event => {
        if (event.type === 'started') active.started = true
        if (event.type === 'text_delta') {
          setExchanges(rows => rows.map(row => row.id === id ? { ...row, answer: row.answer + event.text } : row))
        }
        if (event.type === 'session' && event.key && event.title) {
          sessionsHook.upsertSession({ key: event.key, title: event.title })
        }
        if (event.type === 'error') {
          if (event.attachments?.length) amend(id, { attachments: event.attachments })
          if (event.run_updated?.length) for (const update of event.run_updated) latest.current.onShotUpdate?.(update)
          if (event.refresh_run) needsRunRefresh = true
          if (event.refresh_library || event.created_run_id) needsLibraryRefresh = true
          if (event.created_run_id) amend(id, { created_run_id: event.created_run_id })
        }
        if (event.type === 'question') {
          setExchanges(rows => rows.map(row => row.id === id ? { ...row,
            questions: [...(row.questions ?? []).filter(q => q.request_id !== event.request_id), event],
          } : row))
        }
        if (event.type === 'question_resolved') {
          setExchanges(rows => rows.map(row => row.id === id ? { ...row,
            questions: row.questions?.map(q => q.request_id === event.request_id ? { ...q, outcome: event.outcome, answers: event.answers } : q),
          } : row))
        }
        if (event.type === 'tool') {
          if (event.operations?.length) rememberOperations(event.operations)
          if (event.run_updated?.length) for (const update of event.run_updated) latest.current.onShotUpdate?.(update)
          if (event.refresh_run) needsRunRefresh = true
          if (event.refresh_library || event.created_run_id) {
            needsLibraryRefresh = true
            void useStore.getState().loadWf()
          }
          const {
            type: _, operations: _operations, composer_patch: _patch,
            run_updated: _runUpdated, refresh_run: _refreshRun, refresh_library: _refreshLibrary,
            created_run_id: createdRunId, open_run_id: _openRunId,
            ...tool
          } = event
          const touched = event.operations?.map(operation => operation.operation_id) ?? []
          setExchanges(rows => rows.map(row => {
            if (row.id !== id) return row
            const index = tool.call_id ? row.tools.findIndex(item => item.call_id === tool.call_id) : -1
            const tools = index < 0 ? [...row.tools, tool] : row.tools.map((item, i) => i === index ? tool : item)
            return {
              ...row,
              tools,
              operation_ids: [...new Set([...exchangeOperationIds(row), ...touched])],
              ...(createdRunId ? { created_run_id: createdRunId } : {}),
            }
          }))
        }
      })
      controller.signal.throwIfAborted()
      const proposals = done.proposals ?? []
      for (const proposal of proposals) {
        updateProposal(proposal)
        publishProposalStatus(proposal)
      }
      const updates = done.run_updated ?? []
      for (const update of updates) latest.current.onShotUpdate?.(update)
      const touched = done.operations?.map(operation => operation.operation_id) ?? []
      if (done.operations?.length) rememberOperations(done.operations)
      const createdRunId = done.created_run_id ?? undefined
      const openRunId = done.open_run_id || (!base.runId && !base.workspace ? createdRunId : undefined)
      setExchanges(rows => rows.map(row => row.id === id
        ? { ...row, answer: done.message, attachments: done.attachments ?? row.attachments,
            created_run_id: createdRunId ?? row.created_run_id,
            proposals: savedProposals(proposals, row.proposals), operation_ids: [...new Set([...touched, ...exchangeOperationIds(row)])] } : row))
      if (done.refresh_library || createdRunId) {
        const wfPromise = useStore.getState().loadWf()
        void useStore.getState().loadRounds()
        void useStore.getState().refresh()
        if (openRunId) {
          await wfPromise
          controller.signal.throwIfAborted()
        }
      }
      let composerUpdated = false
      if (done.composer_patch) {
        try {
          composerUpdated = await applyAssistantComposerPatch(done.composer_patch, done.composer_patch_revision ?? undefined)
          if (!composerUpdated) toast(C.conflict.changed, 'err')
        } catch (err) {
          toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
        }
        controller.signal.throwIfAborted()
      }
      if (done.mask_editor && !useStore.getState().sheet) {
        const store = useStore.getState()
        await store.loadRounds()
        controller.signal.throwIfAborted()
        if (!useStore.getState().sheet) store.openSheet('mask', { id: done.mask_editor.source_id, maskId: done.mask_editor.mask_id })
      }
      const refresh = async () => done.refresh_run ? (await latest.current.refresh?.().catch(() => undefined)) : undefined
      let next = base.editor
      if (done.editor || done.run_request) {
        handledRemoteEditors.current.add(id)
        const current = latest.current
        if (current.locked || version(current.editor) !== original || current.status !== base.status) {
          await refresh()
          controller.signal.throwIfAborted()
          amend(id, { state: 'stale' })
          return
        }
        if (done.editor) next = await current.apply(done.editor, done.base_revision)
        controller.signal.throwIfAborted()
      }
      if (!done.editor) {
        const refreshed = await refresh()
        controller.signal.throwIfAborted()
        if (refreshed) next = refreshed
      }
      const numbers = [...new Set(updates.filter(update => update.run_id === base.runId)
        .flatMap(update => update.changes.map(change => change.n)))].sort((a, b) => a - b)
      const applied = sceneCountLabel(base.editor, next)
        ?? ((done.editor || (done.refresh_run && version(next) !== original))
          ? chat.applied.workflow
          : numbers.length ? chat.applied.shots(numbers) : composerUpdated ? C.toast.applied : undefined)
      amend(id, { state: 'done', applied, action: done.run_request, version: version(next), ...(createdRunId ? { created_run_id: createdRunId } : {}) })
      if (openRunId && !base.runId && !base.workspace) {
        controller.signal.throwIfAborted()
        const refAttachments = (items?: ChatImage[]): ChatImageRef[] | undefined =>
          items?.filter((item): item is ChatImageRef => 'id' in item)
        const handoffRows: SavedAgentExchange[] = exchangeRef.current.map(row => row.id === id ? {
          ...row,
          state: 'done' as const,
          answer: done.message,
          attachments: refAttachments(done.attachments ?? row.attachments),
          proposals: savedProposals(proposals, row.proposals),
          operation_ids: [...new Set([...touched, ...exchangeOperationIds(row)])],
          created_run_id: createdRunId ?? row.created_run_id,
        } : {
          ...row,
          state: row.state === 'stale' ? 'done' as const : row.state,
          attachments: refAttachments(row.attachments),
        })
        latest.current.openRun(openRunId, { fromKey: targetKey, exchanges: handoffRows })
      }
    } catch (failure) {
      const error = failure instanceof ApiError ? failure : undefined
      const streamInterrupted = !controller.signal.aborted && (!(failure instanceof ApiError) || failure.status === 0)
      if (streamInterrupted && targetKey) {
        let handoff = active.started || document.visibilityState === 'hidden'
        let fetchedTimeline: { exchanges: SavedAgentExchange[]; writing?: boolean } | null = null
        if (!handoff) {
          try {
            const timeline = await api.wf.conversation(targetKey)
            const visibleSaved = timeline.exchanges.filter(row => !row.background)
            if (timeline.writing || visibleSaved.some(row => row.id === id)) {
              handoff = true
              fetchedTimeline = timeline
            }
          } catch {
            if (document.visibilityState === 'hidden') handoff = true
          }
        }
        if (handoff) {
          detached = true
          if (activeKeyRef.current === targetKey) {
            if (original !== undefined && baseSnapshot) {
              detachedTurns.current.set(id, { key: targetKey, original, ...baseSnapshot })
            }
            if (fetchedTimeline) {
              const visibleSaved = fetchedTimeline.exchanges.filter(row => !row.background)
              setExchanges(current => mergeHistory(
                visibleSaved,
                current.map(row => row.id === id ? { ...row, fresh: false } : row),
                !!fetchedTimeline.writing,
              ))
            } else {
              amend(id, { fresh: false })
            }
            setChatRevision(v => v + 1)
            setSyncNonce(n => n + 1)
          }
          return
        }
      }
      if (needsLibraryRefresh) {
        void useStore.getState().loadWf()
        void useStore.getState().loadRounds()
        void useStore.getState().refresh()
      }
      if (needsRunRefresh) await latest.current.refresh?.().catch(() => {})
      if (controller.signal.aborted || error?.code === 'turn_stopped') amend(id, { state: 'stopped' })
      else if (error?.code === 'revision_conflict') {
        const current = latest.current
        if (!needsRunRefresh && original === version(current.editor)) await current.refresh?.().catch(() => {})
        amend(id, { state: 'stale' })
      } else {
        const runId = error?.details?.run_id
        amend(id, { state: 'error', error: {
          code: error?.details?.reason === 'session_archived' || error?.details?.reason === 'session_blocked'
            ? error.details.reason : error?.code, message: error?.code === 'model_error' || (error?.code === 'plugin_unavailable' && images.length)
            ? error.message : undefined,
          runId: typeof runId === 'string' ? runId : undefined,
        } })
      }
    } finally {
      if (!detached) {
        setExchanges(rows => rows.map(row => row.id === id ? { ...row,
          questions: row.questions?.map(q => q.outcome ? q : { ...q, outcome: 'cancelled' }),
        } : row))
      }
      if (request.current === active) request.current = null
      setBusy(false)
      setStopping(false)
      if (!detached) {
        if (!shown.current.open || shown.current.tab !== 'chat') setUnread(true)
        if (shown.current.preview) {
          setPreview(prev => prev ? { ...prev, hadNewReply: true } : prev)
        }
        if (shown.current.drawerOpen) {
          void sessionsHook.reload()
        }
      }
    }
  }

  async function stop() {
    const active = request.current
    if (!active && writing) {
      if (stopping) return
      setStopping(true)
      try {
        const res = await api.wf.stopTurn(activeKey, writing.id)
        if (!res.stopped) setStopping(false)
        setChatRevision(v => v + 1)
      } catch (err) {
        setStopping(false)
        toast(err instanceof Error ? err.message : '停止失败', 'err')
      }
      return
    }
    if (!active || stopping) return
    setStopping(true)
    if (active.key) {
      try {
        if ((await api.wf.stopTurn(active.key, active.id)).stopped) return
      } catch { /* Fall through to local abort. */ }
    }
    active.controller.abort()
  }

  function openHostSettings() {
    settings('settings', { focus: 'host' })
  }

  function errorAction(action: ErrorAction, item: Exchange) {
    if (action === 'newSession') handleNewSessionClick()
    if (action === 'edit') {
      fill(item.user)
      chatImages.restore(item.attachments ?? [])
    }
    if (action === 'retry' || action === 'regenerate') void send(item.user, false, undefined, item.attachments)
    if (action === 'switchModel') {
      setSlashOpen(false)
      setModelQuery('')
      setModelOpen(true)
    }
    if (action === 'openModelSettings' || action === 'openHostSettings') openHostSettings()
    if (action === 'openCompute') settings('settings')
    if (action === 'openRun' && item.error?.runId) binding.openRun(item.error.runId)
  }

  async function executeNewSession() {
    try {
      const created = await sessionsHook.create({
        scope: scopeKey,
        workspace: binding.workspace ?? 'workflow',
        run_id: binding.runId ?? null,
        draft_id: binding.draftId ?? null,
        composer_scope: binding.composerScope ?? null,
      })
      const sameKey = created.key === activeKeyRef.current
      if (sameKey) {
        drafts.current.delete(created.key)
        chatImages.clear(created.key)
      }
      switchActiveSession(created.key, !sameKey)
      setDrawerOpen(false)
      setTab('chat')
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }

  async function executeSwitchSession(targetKey: string) {
    try {
      await sessionsHook.activate(targetKey)
      switchActiveSession(targetKey)
      setDrawerOpen(false)
      setTab('chat')
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }

  async function removeSession(targetKey: string) {
    const { next_active } = await sessionsHook.remove(targetKey)
    drafts.current.delete(targetKey)
    chatImages.clear(targetKey)
    if (targetKey === activeKeyRef.current) {
      const nextKey = next_active?.key ?? scopeKey
      switchActiveSession(nextKey, false)
      // The empty composer can use the same key as the last deleted conversation.
      if (nextKey === targetKey) setChatRevision(v => v + 1)
    } else if (preview?.session.key === targetKey) {
      setPreview(null)
    }
    return next_active
  }

  async function executeClearSession() {
    try {
      // /clear explicitly opens an empty chat even when other conversations survive.
      if (await removeSession(activeKeyRef.current)) await executeNewSession()
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    }
  }

  async function executeDeleteSession(targetKey: string) {
    try {
      await removeSession(targetKey)
    } catch (err) {
      toast(err instanceof ApiError && err.code === 'session_busy'
        ? errorCopy('session_busy').text
        : chat.session.removeFailed, 'err')
    }
  }

  function handleNewSessionClick() {
    if (busy) {
      setPending({ kind: 'new' })
      return
    }
    void executeNewSession()
  }

  async function handleOpenSession(s: AgentSession) {
    if (s.key === activeKey) {
      setPreview(null)
      setDrawerOpen(false)
      setTab('chat')
      return
    }
    if (s.scope === scopeKey) {
      if (busy) {
        setPending({ kind: 'switch', key: s.key })
        return
      }
      await executeSwitchSession(s.key)
      return
    }
    try {
      const [{ exchanges: saved }, opsRes] = await Promise.all([
        api.wf.conversation(s.key),
        api.wf.operations(s.key).catch(() => ({ operations: [] as Operation[] })),
      ])
      setPreview({
        session: s,
        exchanges: saved.filter(row => !row.background).map(row => ({
          ...row,
          tools: row.tools.filter(t => typeof t.name === 'string'),
          proposals: row.proposals,
          fresh: false,
        })),
        operations: opsRes.operations,
        hadNewReply: false,
      })
      setDrawerOpen(false)
      setTab('chat')
    } catch {
      toast(C.toast.historyFailed, 'err')
    }
  }

  async function handleDeleteSession(s: AgentSession) {
    if (s.running) return
    if (s.key === activeKey && busy) {
      setPending({ kind: 'delete', key: s.key })
      return
    }
    await executeDeleteSession(s.key)
  }

  function runPendingAction(action: PendingAction) {
    if (action.kind === 'new') void executeNewSession()
    else if (action.kind === 'switch' && action.key) void executeSwitchSession(action.key)
    else if (action.kind === 'clear') void executeClearSession()
    else if (action.kind === 'delete' && action.key) void executeDeleteSession(action.key)
  }

  function handleConfirmPending() {
    if (!pending) return
    if (!request.current && !writing) {
      pendingConfirmed.current = false
      const action = pending
      setPending(null)
      runPendingAction(action)
      return
    }
    pendingConfirmed.current = true
    void stop()
  }

  function handleCancelPending() {
    pendingConfirmed.current = false
    setPending(null)
  }

  useEffect(() => {
    if (busy || !pending) return
    if (pendingConfirmed.current) {
      pendingConfirmed.current = false
      const action = pending
      setPending(null)
      runPendingAction(action)
    } else {
      setPending(null)
    }
  }, [busy, pending]) // eslint-disable-line react-hooks/exhaustive-deps

  async function handleOpenAndContinue(s: AgentSession) {
    if (!s.run_id) return
    openAfterScope.current = { scope: s.run_id, key: s.key }
    try {
      await api.wf.activateSession(s.key)
    } catch { /* 若激活受阻仍切到目标工作流 */ }
    setPreview(null)
    binding.openRun(s.run_id)
  }

  async function handleCommand(cmd: SlashCommand, args: string) {
    if (cmd.source === 'app') {
      switch (cmd.name) {
        case 'new':
          setInput('')
          handleNewSessionClick()
          return
        case 'clear':
          setInput('')
          if (busy) setPending({ kind: 'clear' })
          else setClearConfirm(true)
          return
        case 'history':
          setInput('')
          setDrawerOpen(true)
          return
        case 'model': {
          setInput('')
          const q = args.trim()
          if (!q) {
            setModelQuery('')
            setModelOpen(true)
            return
          }
          const matches = matchModel(dsh?.groups ?? [], dsh?.routable_providers ?? [], q)
          if (matches.length === 1) {
            const pick = matches[0]
            try {
              const next = await api.wf.selectDshModel(pick.provider, pick.model)
              useStore.getState().setDshStatus(next, 'dsh')
              toast(chat.model.switched(pick.model), 'ok')
            } catch (err) {
              toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
            }
          } else {
            setModelQuery(q)
            setModelOpen(true)
          }
          return
        }
        case 'plugins':
          setInput('')
          selectTab('plugins')
          return
        case 'timing':
          setInput('')
          void send(chat.suggestions.timing.prompt, false)
          return
        case 'stop':
          setInput('')
          void stop()
          return
        case 'help':
          setInput('')
          setHelpNote(true)
          immediateScroll.current = true
          return
      }
    }
    const rawText = args.trim() ? `/${cmd.name} ${args.trim()}` : `/${cmd.name}`
    void send(rawText, true, {
      name: cmd.name,
      args: args.trim(),
      source: cmd.rawSource ?? cmd.source,
    })
  }

  async function retryConnect() {
    setRetryingConnect(true)
    try { await loadDsh() }
    finally { setRetryingConnect(false) }
  }

  function handlePanelKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return

    if (event.key === 'Escape') {
      event.stopPropagation()
      if (slashOpen) {
        setSlashOpen(false)
        return
      }
      if (modelOpen) {
        setModelOpen(false)
        return
      }
      if (pending) {
        handleCancelPending()
        return
      }
      if (clearConfirm) {
        setClearConfirm(false)
        return
      }
      if (drawerOpen) {
        setDrawerOpen(false)
        requestAnimationFrame(() => historyBtn.current?.focus({ preventScroll: true }))
        return
      }
      if (preview) {
        setPreview(null)
        return
      }
      close()
      return
    }

    if (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      const target = event.target as Element | null
      if (target?.matches('input, textarea, select')) return
      if (locked || preview || !connected || tab !== 'chat' || drawerOpen) return
      event.preventDefault()
      setInput('/')
      setSlashOpen(true)
      requestAnimationFrame(() => composer.current?.focus({ preventScroll: true }))
    }
  }

  const suggestions = binding.workspace ? chat.suggestions[binding.workspace]
    : !step ? chat.suggestions.workflow
    : step.type === 'llm_script' ? [chat.suggestions.sceneCount(step.config.scene_count === 5 ? 3 : 5), chat.suggestions.polish, chat.suggestions.step]
    : step.type === 'h3_prompt' ? [chat.suggestions.polish, chat.suggestions.step] : [chat.suggestions.step]
  const choices = !binding.workspace && (inventory?.running ?? true) ? [...suggestions.slice(0, 2), chat.suggestions.timing] : suggestions
  const emptyHeading = binding.workspace ? chat.empty[binding.workspace] : step ? chat.empty.step : chat.empty.workflow
  const activeVersion = version(binding.editor)
  const carriedRows: Exchange[] = !preview && activeKey === scopeKey && binding.carriedChat?.exchanges.length
    ? binding.carriedChat.exchanges
        .filter(c => !c.background && !exchanges.some(row => row.id === c.id))
        .map(c => ({ ...c, fresh: false }))
    : []
  const displayExchanges = preview ? preview.exchanges : [...carriedRows, ...exchanges]
  const carriedIdSet = new Set(carriedRows.map(row => row.id))
  const displayOperations = preview ? preview.operations : operations
  const operationsById = new Map(displayOperations.map(operation => [operation.operation_id, operation]))
  const operationOwners = new Map(displayExchanges.flatMap(item => exchangeOperationIds(item).map(id => [id, item.id] as const)))
  const unownedOperations = conversationReady
    ? displayOperations.filter(op => !operationOwners.has(op.operation_id)).slice().reverse()
    : []
  const isTrailingUnowned = (op: Operation) =>
    operationNeedsAttention(op) || (!preview && pinnedBottomIds.current.has(op.operation_id))
  const leadingUnownedOperations = unownedOperations.filter(op => !isTrailingUnowned(op))
  const trailingUnownedOperations = unownedOperations.filter(isTrailingUnowned)

  useEffect(() => {
    if (!open) {
      pinnedBottomIds.current.clear()
      return
    }
    if (preview || !conversationReady) return
    const owners = new Set(displayExchanges.flatMap(item => exchangeOperationIds(item)))
    for (const op of operations) {
      if (owners.has(op.operation_id)) {
        pinnedBottomIds.current.delete(op.operation_id)
      } else if (operationNeedsAttention(op)) {
        pinnedBottomIds.current.add(op.operation_id)
      }
    }
  }, [open, preview, conversationReady, operations, exchanges, binding.carriedChat, activeKey, scopeKey]) // eslint-disable-line react-hooks/exhaustive-deps

  const panelTransition = reduce ? instant : { ...spring, opacity: fade, scale: springSmall }

  const composerDisabled = locked || !!preview || !connected
  const composerPlaceholder = preview
    ? chat.composer.placeholderPreview
    : !connected
      ? chat.composer.placeholderOffline
      : step
        ? chat.composer.placeholderStep
        : chat.composer.placeholder

  const commandState = {
    busy,
    locked,
    connected,
    previewing: !!preview,
    empty: !exchanges.length && !operations.length,
  }

  const composerBanner = (
    <AnimatePresence initial={false}>
      {pending && !drawerOpen && (
        <motion.div
          key="busy-pending"
          className="agent-confirm-wrap"
          initial={reduce ? false : { height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
          transition={reduce ? instant : expand}
        >
          <div className="warnbox agent-confirm" role="alert">
            <CircleAlert size={14} />
            <span className="grow">{chat.pending.ask}</span>
            <div className="agent-confirm-actions">
              <button type="button" className="btn sm ghost" onClick={handleCancelPending}>
                {chat.pending.wait}
              </button>
              <button type="button" className="btn sm primary" onClick={handleConfirmPending}>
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
          initial={reduce ? false : { height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
          transition={reduce ? instant : expand}
        >
          <div className="warnbox agent-confirm" role="alert">
            <CircleAlert size={14} />
            <span className="grow">{chat.clear.ask}</span>
            <div className="agent-confirm-actions">
              <button type="button" className="btn sm ghost" onClick={() => setClearConfirm(false)}>
                {chat.clear.cancel}
              </button>
              <button type="button" className="btn sm danger" onClick={() => void executeClearSession()}>
                {chat.clear.confirm}
              </button>
            </div>
          </div>
        </motion.div>
      )}
      {!connected && dsh !== null && conversationReady && (displayExchanges.length > 0 || displayOperations.length > 0) && !preview && (
        <motion.div
          key="offline-bar"
          className="agent-offline"
          initial={reduce ? false : { height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
          transition={reduce ? instant : expand}
        >
          <span className="dot bad" />
          <span className="grow">{chat.host.offlineBar}</span>
          <button type="button" className="mini-link" onClick={openHostSettings}>
            {chat.host.offlineAction}
          </button>
        </motion.div>
      )}
    </AnimatePresence>
  )

  const moveLabel = dock === 'sheet' ? sheetTop ? chat.moveDown : chat.moveUp : chat.moveAside
  return createPortal(<AnimatePresence initial={false} onExitComplete={syncSavedPanelWidths}>
    {!open ? <motion.button key="launch" ref={launcher} className="agent-launch glass" aria-haspopup="dialog" aria-expanded={false}
      data-composer={binding.workspace}
      aria-label={busy ? chat.launcherBusy : unread ? chat.launcherUnread : undefined}
      initial={reduce ? false : { opacity: 0, scale: .9 }} animate={{ opacity: 1, scale: 1 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, scale: .9, transition: quick }}
      transition={reduce ? instant : { ...springSmall, delay: .06 }} onClick={openPanel}>
      <MessageSquare size={17} /><span>{chat.launcher}</span>
      {busy ? <span className="dot busy" /> : unread && <span className="badge-dot" />}
    </motion.button> : <motion.section key="panel" ref={panel} className="workflow-agent" role="dialog" aria-modal={false}
      aria-labelledby={titleId} data-dock={dock} data-sheet-top={dock === 'sheet' && sheetTop ? '' : undefined}
      style={dock === 'sheet' ? undefined : { x, y, originX, originY }}
      initial={reduce ? false : dock === 'sheet' ? { y: 24 } : { scale: .94 }}
      animate={dock === 'sheet' ? { y: 0 } : { scale: 1 }}
      exit={reduce ? undefined : dock === 'sheet' ? { y: 16 } : { scale: .96 }}
      transition={panelTransition}
      onKeyDown={handlePanelKeyDown}>
      {dock !== 'sheet' && (
        <ResizeHandle
          panel="agent"
          edge="left"
          label={chat.resizeWidth}
          targetRef={panel}
          getMaxWidth={dock === 'free'
            ? () => Math.floor((resizeStart.current?.right ?? (x.get() + (panel.current?.offsetWidth ?? 370))) - 8)
            : undefined}
          onResizeStart={startWidth => {
            const curX = x.get()
            resizeStart.current = { x: curX, right: curX + startWidth }
          }}
          onResize={nextWidth => {
            if (dock !== 'free') return
            const right = resizeStart.current?.right ?? (x.get() + nextWidth)
            x.set(clamp(right - nextWidth, 8, Math.max(8, innerWidth - nextWidth - 8)))
          }}
          onResizeEnd={() => { resizeStart.current = null }}
        />
      )}
      {dock === 'free' && (
        <ResizeHandle
          panel="agent"
          edge="right"
          label={chat.resizeWidth}
          targetRef={panel}
          getMaxWidth={() => Math.floor(innerWidth - 8 - x.get())}
          onResizeStart={startWidth => {
            const curX = x.get()
            resizeStart.current = { x: curX, right: curX + startWidth }
          }}
          onResize={nextWidth => {
            x.set(clamp(x.get(), 0, Math.max(0, innerWidth - nextWidth - 8)))
          }}
          onResizeEnd={() => { resizeStart.current = null }}
        />
      )}
      <header className="agent-head" onPointerDown={dragStart} onPointerMove={dragMove} onPointerUp={dragEnd} onLostPointerCapture={dragEnd}
        onDoubleClick={event => { if (!(event.target as Element).closest('button')) resetDock() }}>
        <h2 id={titleId}>{chat.title}</h2>
        <Seg value={tab} onChange={selectTab} options={[...tabs]} ariaLabel={chat.tabs.aria} /><span className="grow" />
        <button
          ref={historyBtn}
          type="button"
          className="iconbtn sm"
          aria-label={chat.session.open} title={chat.session.open}
          aria-expanded={drawerOpen}
          aria-controls={drawerId}
          data-open={drawerOpen ? '' : undefined}
          onClick={() => {
            setSlashOpen(false)
            setModelOpen(false)
            setDrawerOpen(v => !v)
          }}
        >
          <History size={16} />
        </button>
        <button type="button" className="iconbtn sm" aria-label={chat.session.new} title={chat.session.new} onClick={handleNewSessionClick}>
          <SquarePen size={16} />
        </button>
        <button type="button" className="iconbtn sm" aria-label={moveLabel} title={moveLabel} onClick={moveAside}>
          {dock === 'sheet' ? <ArrowUpDown size={16} /> : <PanelRight size={16} />}
        </button>
        <button type="button" className="iconbtn sm" aria-label={chat.collapse} title={chat.collapse} onClick={close}><Minus size={17} /></button>
      </header>

      <SessionHistoryDrawer
        id={drawerId}
        open={drawerOpen}
        scopeKey={scopeKey}
        activeKey={activeKey}
        sessions={sessionsHook.sessions}
        failed={sessionsHook.failed}
        pending={pending}
        onRetry={() => void sessionsHook.reload()}
        onClose={() => {
          setDrawerOpen(false)
          requestAnimationFrame(() => historyBtn.current?.focus({ preventScroll: true }))
        }}
        onNew={handleNewSessionClick}
        onOpen={s => void handleOpenSession(s)}
        onDelete={handleDeleteSession}
        onConfirmPending={handleConfirmPending}
        onCancelPending={handleCancelPending}
      />

      <motion.div key={tab} className="agent-tab" initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }}
        transition={reduce ? instant : quick}>
        {tab === 'plugins' ? (
          <AgentPlugins
            data={inventory}
            dsh={dsh}
            settings={agentSettings}
            savingSettings={savingSettings}
            onUpdateSettings={patch => void updateAgentSettings(patch)}
            commands={commands}
            loadFailed={loadFailed}
            retry={() => setLoadAttempt(value => value + 1)}
            disabled={busy || locked || !connected}
            tryTiming={() => { selectTab('chat'); void send(chat.suggestions.timing.prompt, false) }}
            onPickCommand={cmd => {
              selectTab('chat')
              setPreview(null)
              fill(`/${cmd.name} `, { force: true })
            }}
          />
        ) : <>
          <div className="agent-context" aria-label={chat.context.aria}>
            <Workflow size={14} />
            {preview ? (
              <span>
                {chat.session.workspace[preview.session.workspace ?? 'workflow']}
                {' · '}
                {preview.session.title ? <span data-user-content="">{preview.session.title}</span> : chat.session.untitled}
              </span>
            ) : (
              <>
                <span data-user-content="">{binding.editor.workflow.name}</span>
                {step && <><ChevronRight size={12} /><b data-user-content="">{step.name.replace(/^\d+[.、]\s*/, '')}</b>
                  {selectedShot && <><ChevronRight size={12} /><span>{chat.context.shot(selectedShot.n)}</span></>}
                  <button type="button" className="iconbtn sm" aria-label={chat.context.clear} onClick={clearSelection}><X size={13} /></button>
                </>}
              </>
            )}
            <span className="grow" />
            {agentSettings?.auto_confirm && (
              <button type="button" className="tag ok agent-auto-badge" onClick={() => selectTab('plugins')}>
                {C.plugins.autoConfirm.enabledBadge}
              </button>
            )}
          </div>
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
                  <button type="button" className="btn sm ghost" onClick={() => setPreview(null)}>
                    {chat.session.backToCurrent}
                  </button>
                  {preview.session.run_id && (
                    <button type="button" className="btn sm primary" onClick={() => handleOpenAndContinue(preview.session)}>
                      {chat.session.openAndContinue}
                    </button>
                  )}
                </div>
              </div>
            )}
            <motion.div
              key={preview ? `preview-${preview.session.key}` : activeKey}
              ref={log}
              className="agent-log"
              role="log"
              aria-live="polite"
              aria-label={chat.status.historyAria}
              initial={reduce ? false : { opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={reduce ? instant : quick}
              onScroll={event => {
                const element = event.currentTarget
                const atBottom = element.scrollHeight - element.scrollTop - element.clientHeight <= 48
                nearBottom.current = atBottom
                setJump(!atBottom && element.scrollHeight > element.clientHeight + 24)
              }}
            >
              <div ref={logContent} className="agent-log-inner">
              {conversationReady && !displayExchanges.length && !displayOperations.length && (
                !preview && dsh !== null && !connected ? (
                  <AgentConnectGuide
                    onOpenSettings={openHostSettings}
                    onRetry={() => void retryConnect()}
                    retrying={retryingConnect}
                  />
                ) : (
                  <div className="agent-empty">
                    <h3><Sparkles size={17} />{emptyHeading}</h3>
                    {choices.map(item => <button type="button" key={item.label} disabled={locked || !!preview} onClick={() => fill(item.prompt)}>
                      <span>{item.label}</span><ChevronRight size={14} />
                    </button>)}
                  </div>
                )
              )}
              {leadingUnownedOperations.map(op =>
                <div className="agent-exchange" key={op.operation_id}>
                  <OperationCard operation={op} update={next => rememberOperations([next])} animateEntry={false} disabled={!!preview || locked || !connected}
                    reconciling={!syncStalled} onRefresh={() => setSyncNonce(n => n + 1)} />
                </div>)}
              {displayExchanges.map(item => {
                const fresh = item.fresh && !reduce && !preview
                const info = errorCopy(item.error?.code ?? item.error_code)
                const actions: ErrorAction[] = info.action && info.action !== 'edit' ? [info.action, 'edit'] : ['edit']
                if (item.error?.code === 'model_error' && connected) actions.splice(1, 0, 'switchModel')
                const action = preview ? null : item.action
                const ownedOperations = exchangeOperationIds(item).flatMap(id => {
                  const operation = operationsById.get(id)
                  return operationOwners.get(id) === item.id && operation ? [operation] : []
                })
                const target = action?.step_id && binding.editor.workflow.steps.find(node => node.id === action.step_id && node.enabled)
                const cmdParts = splitCommandBubble(item.user)
                return <div key={item.id} className="agent-exchange">
                  <motion.div
                    className="agent-user"
                    data-user-content=""
                    data-command={cmdParts ? '' : undefined}
                    style={{ originX: 1, originY: 1 }}
                    initial={fresh ? { opacity: 0, y: 8, scale: .98 } : false}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={panelTransition}
                  >
                    <ChatImages session={preview?.session.key ?? (carriedIdSet.has(item.id) && binding.carriedChat?.fromKey ? binding.carriedChat.fromKey : activeKey)} entries={(item.attachments ?? []).map((image, index) =>
                      ({ key: String(index), image, name: image.name, size: image.size }))} />
                    {cmdParts ? <span style={{ whiteSpace: 'pre-wrap' }}><span className="agent-cmd">{cmdParts.cmd}</span>{cmdParts.rest}</span>
                      : <ChatMarkdown text={item.user} />}
                  </motion.div>
                  {item.instructions && <details className="agent-writing-guide">
                    <summary>写作要求{item.images?.length ? ` · ${item.images.length} 张参考图` : ''}</summary>
                    <div style={{ whiteSpace: 'pre-wrap' }}>{[...(item.images ?? []), item.instructions].join('\n')}</div>
                  </details>}
                  {!!item.tools.length && <ToolBadges tools={item.tools} fresh={!!fresh} />}
                  {item.questions?.map(batch => <AgentQuestionForm key={batch.request_id} batch={batch}
                    disabled={!!preview || item.state !== 'working' || stopping || !connected}
                    onAnswer={answers => api.wf.answerQuestion(activeKey, { turn_id: item.id, request_id: batch.request_id, answers })} />)}
                  {item.answer && <motion.div className="agent-answer" data-user-content="answer"
                    initial={fresh ? { opacity: 0, y: 4 } : false} animate={{ opacity: 1, y: 0 }}
                    transition={reduce ? instant : fade}><ChatMarkdown text={item.answer} /></motion.div>}
                  {item.applied && <motion.span className="tag ok agent-applied" initial={fresh ? { opacity: 0, scale: .9 } : false}
                    animate={{ opacity: 1, scale: 1 }} transition={reduce ? instant : { ...springSmall, delay: .05 }}>
                    <Check size={12} />{item.applied}
                  </motion.span>}
                  {item.proposals?.filter(p => !item.dismissedProposalIds?.includes(p.proposal_id)).slice(-2).map(proposal => <WorkflowProposal key={proposal.proposal_id} proposal={proposal}
                    variant="panel" animateEntry={!!item.fresh && !preview} disabled={!!preview || locked || !connected || busy || binding.status === 'running'}
                    beforeWrite={() => latest.current.beforeSend?.() ?? Promise.resolve(true)}
                    onUpdate={(update, output) => latest.current.onShotUpdate?.(update, output)}
                    onChange={updateProposal}
                    onRegenerateComposer={() => void send(proposal.target.instruction, false, undefined, item.attachments)}
                    onDismiss={() => dismissProposal(item.id, proposal.proposal_id)} />)}
                  {ownedOperations.map(operation => <OperationCard key={operation.operation_id} operation={operation}
                    update={next => rememberOperations([next])} animateEntry={!!item.fresh && !preview} disabled={!!preview || locked || !connected}
                    reconciling={!syncStalled} onRefresh={() => setSyncNonce(n => n + 1)} />)}
                  {!preview && <AnimatePresence initial={false}>
                    {item.state === 'stale' && <ConflictBar key="stale" conflict={{ kind: 'stale' }} disabled={locked || busy || !connected}
                      onRegenerate={() => { amend(item.id, { state: 'done' }); void send(item.user, false, undefined, item.attachments) }}
                      onKeep={() => amend(item.id, { state: 'done' })} />}
                  </AnimatePresence>}
                  {item.state === 'error' && !item.instructions && <div className="agent-error" role="alert">
                    <CircleAlert size={14} /><span>{item.error?.unsaved ? chat.unsaved : item.error?.message || info.text}</span>
                    {!preview && <div className="agent-links">{actions.map(act => <button type="button" key={act} className="mini-link"
                      disabled={locked || (busy && (act === 'retry' || act === 'regenerate'))}
                      onClick={() => errorAction(act, item)}>{ERROR_ACTION_LABELS[act]}</button>)}</div>}
                  </div>}
                  {item.state === 'working' && <motion.span className="agent-working"
                    initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }}
                    transition={reduce ? instant : { ...fade, delay: .25 }}>
                    {!(item.questions?.some(q => !q.outcome)) && <span className="spinner" />}
                    {stopping ? chat.status.stopping : item.questions?.some(q => !q.outcome) ? chat.status.waiting : chat.status.working}
                  </motion.span>}
                  {item.state === 'stopped' && <span className="agent-stopped">{chat.status.stopped}
                    {!preview && !item.instructions && <button type="button" className="mini-link" disabled={locked || busy || !connected}
                      onClick={() => errorAction('retry', item)}>{ERROR_ACTION_LABELS.retry}</button>}
                  </span>}
                  {item.created_run_id && item.created_run_id !== binding.runId && !preview && (
                    <button type="button" className="btn sm" disabled={locked} onClick={() => binding.openRun(item.created_run_id!)}>
                      <Workflow size={13} />{chat.openDraft}
                    </button>
                  )}
                  {item.created_run_id && item.created_run_id === binding.runId && !item.applied && !preview && (
                    <span className="tag ok agent-applied"><Check size={12} />{chat.draftOpened}</span>
                  )}
                  {action && item.version === activeVersion && (!action.step_id || target) && binding.status !== 'running' &&
                    <button type="button" className="btn sm" disabled={busy || locked} onClick={() => {
                      binding.run(action)
                      amend(item.id, { action: null })
                    }}><Play size={13} />
                      {target ? (action.single_step ? chat.run.step : chat.run.from)(target.name.replace(/^\d+[.、]\s*/, ''))
                        : binding.status === 'paused' ? chat.run.resume : chat.run.start}
                    </button>}
                </div>
              })}
              {trailingUnownedOperations.map(op =>
                <div className="agent-exchange" key={op.operation_id}>
                  <OperationCard operation={op} update={next => rememberOperations([next])} animateEntry={false} disabled={!!preview || locked || !connected}
                    reconciling={!syncStalled} onRefresh={() => setSyncNonce(n => n + 1)} />
                </div>)}
              {helpNote && !preview && (
                <div className="agent-note">
                  <div className="agent-note-head">
                    <b>{chat.note.helpTitle}</b>
                    <button type="button" className="iconbtn sm" aria-label={chat.note.close} onClick={() => setHelpNote(false)}>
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
              </div>
            </motion.div>
            <AnimatePresence>
              {jump && <motion.button type="button" className="chip agent-jump" initial={reduce ? false : { opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }} exit={reduce ? { opacity: 0 } : { opacity: 0, y: 6 }}
                transition={reduce ? instant : springSmall} onClick={() => {
                  const element = log.current
                  if (element) element.scrollTo({ top: element.scrollHeight, behavior: reduce ? 'auto' : 'smooth' })
                }}>{chat.status.jumpLatest}</motion.button>}
            </AnimatePresence>
          </div>
          <AgentComposer
            textareaRef={composer}
            session={activeKey}
            images={chatImages}
            value={input}
            onChange={setInput}
            placeholder={composerPlaceholder}
            disabled={composerDisabled}
            busy={busy}
            stopping={stopping}
            commands={commands}
            commandState={commandState}
            onSubmit={text => void send(text, true, undefined, chatImages.entries.flatMap(entry => entry.image ? [entry.image] : []))}
            onCommand={(cmd, args) => void handleCommand(cmd, args)}
            onStop={() => void stop()}
            slashOpen={slashOpen}
            onSlashOpenChange={openNext => {
              if (openNext) setModelOpen(false)
              setSlashOpen(openNext)
            }}
            onBeforeSlashOpen={() => setModelOpen(false)}
            banner={composerBanner}
            status={
              <>
                <AgentStatusCapsule
                  dsh={dsh}
                  onOpenSettings={openHostSettings}
                  onOpenModels={() => {
                    setSlashOpen(false)
                    setModelQuery('')
                    setModelOpen(true)
                  }}
                  onOpenPlugins={() => selectTab('plugins')}
                />
                <ModelPicker
                  dsh={dsh}
                  open={modelOpen}
                  onOpenChange={openNext => {
                    if (openNext) setSlashOpen(false)
                    setModelOpen(openNext)
                  }}
                  initialQuery={modelQuery}
                  onOpenSettings={openHostSettings}
                />
              </>
            }
          />
        </>}
      </motion.div>
    </motion.section>}
  </AnimatePresence>, document.body)
}
