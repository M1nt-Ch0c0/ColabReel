import { useCallback, useMemo, type Dispatch, type SetStateAction } from 'react'
import { api, ApiError } from '../../../api/client'
import type { AgentCommandCall, ChatImage, DshStatus } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C, errorCopy, type ErrorAction } from '../agentCopy'
import type { PendingAction } from '../SessionHistoryDrawer'
import { buildCommands, matchModel, type SlashCommand } from '../slashCommands'
import type { AgentTab, Exchange } from './agentTypes'

interface UseAgentCommandsArgs {
  dsh: DshStatus | null
  busy: boolean
  scopeReady: boolean
  setInput: Dispatch<SetStateAction<string>>
  fill: (text: string, opts?: { force?: boolean }) => void
  restoreImages: (images: ChatImage[]) => void
  send: (text: string, consumeDraft?: boolean | 'slash', command?: AgentCommandCall, images?: ChatImage[]) => Promise<void>
  stop: () => Promise<void>
  selectTab: (tab: AgentTab) => void
  setDrawerOpen: (open: boolean) => void
  setPending: (action: PendingAction | null) => void
  setClearConfirm: (open: boolean) => void
  setHelpNote: (open: boolean) => void
  setSlashOpen: (open: boolean) => void
  setModelOpen: (open: boolean) => void
  setModelQuery: (query: string) => void
  requestImmediateScroll: () => void
  onNewSession: () => void
  onOpenHostSettings: () => void
  onOpenRun: (id: string) => void
}

function inferCommandCall(text: string, commands: readonly SlashCommand[]): AgentCommandCall | undefined {
  const trimmed = text.trim()
  if (!trimmed.startsWith('/')) return undefined
  const wsIdx = trimmed.search(/\s/)
  const word = (wsIdx === -1 ? trimmed.slice(1) : trimmed.slice(1, wsIdx)).toLowerCase()
  const args = wsIdx === -1 ? '' : trimmed.slice(wsIdx + 1).trim()
  const match = commands.find(
    cmd => cmd.source !== 'app' && (cmd.name.toLowerCase() === word || cmd.aliases?.some(a => a.toLowerCase() === word)),
  )
  if (!match) return undefined
  return {
    name: match.name,
    args,
    source: match.rawSource ?? match.source,
  }
}

export function useAgentCommands({
  dsh, busy, scopeReady, setInput, fill, restoreImages, send, stop, selectTab,
  setDrawerOpen, setPending, setClearConfirm, setHelpNote, setSlashOpen,
  setModelOpen, setModelQuery, requestImmediateScroll, onNewSession,
  onOpenHostSettings, onOpenRun,
}: UseAgentCommandsArgs) {
  const toast = useStore(s => s.toast)
  const openSheet = useStore(s => s.openSheet)
  const commands = useMemo(() => buildCommands(dsh?.commands), [dsh?.commands])

  const handleCommand = useCallback(async (cmd: SlashCommand, args: string) => {
    const clearSlashInput = () => setInput(prev => (prev.trimStart().startsWith('/') ? '' : prev))
    if (cmd.source === 'app') {
      switch (cmd.name) {
        case 'new':
          if (!scopeReady) return
          clearSlashInput()
          onNewSession()
          return
        case 'clear':
          if (!scopeReady) return
          clearSlashInput()
          if (busy) setPending({ kind: 'clear' })
          else setClearConfirm(true)
          return
        case 'history':
          clearSlashInput()
          setDrawerOpen(true)
          return
        case 'model': {
          clearSlashInput()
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
              toast(C.agent.model.switched(pick.model), 'ok')
            } catch (err) {
              toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
            }
          } else {
            setModelQuery(q)
            setModelOpen(true)
          }
          return
        }
        case 'settings':
          clearSlashInput()
          selectTab('settings')
          return
        case 'stop':
          if (!scopeReady) return
          clearSlashInput()
          void stop()
          return
        case 'help':
          clearSlashInput()
          setHelpNote(true)
          requestImmediateScroll()
          return
      }
    }
    if (!scopeReady) return
    const rawText = args.trim() ? `/${cmd.name} ${args.trim()}` : `/${cmd.name}`
    void send(rawText, 'slash', {
      name: cmd.name,
      args: args.trim(),
      source: cmd.rawSource ?? cmd.source,
    })
  }, [
    busy, dsh?.groups, dsh?.routable_providers, onNewSession, requestImmediateScroll, scopeReady,
    selectTab, send, setClearConfirm, setDrawerOpen, setHelpNote, setInput, setModelOpen,
    setModelQuery, setPending, stop, toast,
  ])

  const handleErrorAction = useCallback((action: ErrorAction, item: Exchange) => {
    if (action === 'newSession') {
      if (scopeReady) onNewSession()
    }
    if (action === 'edit') {
      fill(item.user)
      restoreImages(item.attachments ?? [])
    }
    if (action === 'retry' || action === 'regenerate') {
      if (!scopeReady) return
      const resolvedCommand = item.command ?? inferCommandCall(item.user, commands)
      void send(item.user, false, resolvedCommand, item.attachments)
    }
    if (action === 'switchModel') {
      setSlashOpen(false)
      setModelQuery('')
      setModelOpen(true)
    }
    if (action === 'openModelSettings' || action === 'openHostSettings') onOpenHostSettings()
    if (action === 'openCompute') openSheet('settings')
    if (action === 'openRun' && item.error?.runId) onOpenRun(item.error.runId)
  }, [commands, fill, onNewSession, onOpenHostSettings, onOpenRun, openSheet, restoreImages, scopeReady, send, setModelOpen, setModelQuery, setSlashOpen])

  return {
    commands,
    handleCommand,
    handleErrorAction,
  }
}
