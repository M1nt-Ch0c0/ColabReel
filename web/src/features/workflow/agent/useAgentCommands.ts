import { useCallback, useMemo } from 'react'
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
  setInput: (value: string) => void
  fill: (text: string, opts?: { force?: boolean }) => void
  restoreImages: (images: ChatImage[]) => void
  send: (text: string, consumeDraft?: boolean, command?: AgentCommandCall, images?: ChatImage[]) => Promise<void>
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

export function useAgentCommands({
  dsh, busy, setInput, fill, restoreImages, send, stop, selectTab,
  setDrawerOpen, setPending, setClearConfirm, setHelpNote, setSlashOpen,
  setModelOpen, setModelQuery, requestImmediateScroll, onNewSession,
  onOpenHostSettings, onOpenRun,
}: UseAgentCommandsArgs) {
  const toast = useStore(s => s.toast)
  const openSheet = useStore(s => s.openSheet)
  const commands = useMemo(() => buildCommands(dsh?.commands), [dsh?.commands])

  const handleCommand = useCallback(async (cmd: SlashCommand, args: string) => {
    if (cmd.source === 'app') {
      switch (cmd.name) {
        case 'new':
          setInput('')
          onNewSession()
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
          setInput('')
          selectTab('settings')
          return
        case 'stop':
          setInput('')
          void stop()
          return
        case 'help':
          setInput('')
          setHelpNote(true)
          requestImmediateScroll()
          return
      }
    }
    const rawText = args.trim() ? `/${cmd.name} ${args.trim()}` : `/${cmd.name}`
    void send(rawText, true, {
      name: cmd.name,
      args: args.trim(),
      source: cmd.rawSource ?? cmd.source,
    })
  }, [
    busy, dsh?.groups, dsh?.routable_providers, onNewSession, requestImmediateScroll,
    selectTab, send, setClearConfirm, setDrawerOpen, setHelpNote, setInput, setModelOpen,
    setModelQuery, setPending, stop, toast,
  ])

  const handleErrorAction = useCallback((action: ErrorAction, item: Exchange) => {
    if (action === 'newSession') onNewSession()
    if (action === 'edit') {
      fill(item.user)
      restoreImages(item.attachments ?? [])
    }
    if (action === 'retry' || action === 'regenerate') {
      void send(item.user, false, undefined, item.attachments)
    }
    if (action === 'switchModel') {
      setSlashOpen(false)
      setModelQuery('')
      setModelOpen(true)
    }
    if (action === 'openModelSettings' || action === 'openHostSettings') onOpenHostSettings()
    if (action === 'openCompute') openSheet('settings')
    if (action === 'openRun' && item.error?.runId) onOpenRun(item.error.runId)
  }, [fill, onNewSession, onOpenHostSettings, onOpenRun, openSheet, restoreImages, send, setModelOpen, setModelQuery, setSlashOpen])

  return {
    commands,
    handleCommand,
    handleErrorAction,
  }
}
