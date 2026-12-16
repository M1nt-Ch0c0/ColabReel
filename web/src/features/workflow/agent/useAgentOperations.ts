import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type { Operation } from '../../../api/types'
import { useStore } from '../../../store/store'
import { AGENT_COPY as C } from '../agentCopy'
import { operationActive, operationNeedsAttention, operationReconciling } from '../OperationCard'
import { exchangeOperationIds, reconcileOperations } from './agentHistory'
import type { Exchange, PreviewState } from './agentTypes'

const RECONCILE_BACKOFF = [1500, 3000, 6000, 12000] as const

interface UseAgentOperationsArgs {
  activeKey: string
  scopeKey: string
  resolvedScope: string
  open: boolean
  preview: PreviewState | null
  conversationReady: boolean
  displayExchanges: readonly Exchange[]
  shownRef: React.RefObject<{ open: boolean; tab: string; drawerOpen: boolean; preview: boolean }>
}

export function useAgentOperations({
  activeKey, scopeKey, resolvedScope, open, preview, conversationReady, displayExchanges, shownRef,
}: UseAgentOperationsArgs) {
  const toast = useStore(s => s.toast)
  const colabAuthed = useStore(s => s.status?.colab.authed)

  const [operations, setOperations] = useState<Operation[]>([])
  const operationRef = useRef<Operation[]>([])
  const operationVersion = useRef(0)
  const lastRevisionRef = useRef<string | null>(null)
  const [pinnedBottomIds, setPinnedBottomIds] = useState<ReadonlySet<string>>(() => new Set())
  const [syncStalled, setSyncStalled] = useState(false)
  const [syncNonce, setSyncNonce] = useState(0)

  const rememberOperations = useCallback((incoming: Operation[], polled = false, revision?: string | null) => {
    if (polled && revision && revision === lastRevisionRef.current) return
    const previous = operationRef.current
    if (polled && !shownRef.current.open) {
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
    const next = reconcileOperations(incoming, previous, polled)
    if (polled && revision) lastRevisionRef.current = revision
    else if (!polled) lastRevisionRef.current = null
    if (next === previous) return
    operationVersion.current++
    operationRef.current = next
    setOperations(next)
  }, [shownRef, toast])

  const resetOperations = useCallback(() => {
    setOperations([])
    operationRef.current = []
    operationVersion.current++
    lastRevisionRef.current = null
    setPinnedBottomIds(prev => (prev.size ? new Set() : prev))
  }, [])

  const prunePinnedBottom = useCallback(() => {
    setPinnedBottomIds(prev => {
      if (!prev.size) return prev
      const next = new Set(prev)
      let changed = false
      for (const opId of prev) {
        const op = operationRef.current.find(item => item.operation_id === opId)
        if (!op || !operationNeedsAttention(op)) {
          next.delete(opId)
          changed = true
        }
      }
      return changed ? next : prev
    })
  }, [])

  const clearPinnedBottom = useCallback(() => {
    setPinnedBottomIds(prev => (prev.size ? new Set() : prev))
  }, [])

  const triggerSync = useCallback(() => {
    lastRevisionRef.current = null
    setSyncNonce(n => n + 1)
  }, [])

  const watching = operations.some(op => operationActive(op.state))
  const hasAwaiting = open && operations.some(op => op.state === 'awaiting_approval')
  const reconciling = open && !watching && operations.some(operationReconciling)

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
          timer = window.setTimeout(() => void poll(), 0)
          return
        }
        rememberOperations(result.operations, true, result.revision)
      } catch {
        /* The next poll will reload the ledger. */
      }
      if (!active) return
      if (operationRef.current.some(op => operationActive(op.state))) {
        reconcileAttempt = 0
        setSyncStalled(false)
        timer = window.setTimeout(() => void poll(), 1200)
      } else if (open && operationRef.current.some(operationReconciling)) {
        const delay = RECONCILE_BACKOFF[reconcileAttempt++]
        if (delay !== undefined) timer = window.setTimeout(() => void poll(), delay)
        else setSyncStalled(true)
      } else if (open && operationRef.current.some(op => op.state === 'awaiting_approval')) {
        setSyncStalled(false)
        timer = window.setTimeout(() => void poll(), 4000)
      } else {
        setSyncStalled(false)
      }
    }

    void poll()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [activeKey, scopeKey, resolvedScope, open, watching, hasAwaiting, reconciling, colabAuthed, syncNonce, rememberOperations])

  useEffect(() => {
    if (!open) {
      setPinnedBottomIds(prev => (prev.size ? new Set() : prev))
      return
    }
    if (preview || !conversationReady) return
    const owners = new Set(displayExchanges.flatMap(item => exchangeOperationIds(item)))
    setPinnedBottomIds(prev => {
      let next: Set<string> | null = null
      for (const op of operations) {
        if (owners.has(op.operation_id)) {
          if (prev.has(op.operation_id)) {
            next ??= new Set(prev)
            next.delete(op.operation_id)
          }
        } else if (operationNeedsAttention(op)) {
          if (!prev.has(op.operation_id)) {
            next ??= new Set(prev)
            next.add(op.operation_id)
          }
        }
      }
      return next ?? prev
    })
  }, [open, preview, conversationReady, operations, displayExchanges])

  return {
    operations,
    operationRef,
    pinnedBottomIds,
    syncStalled,
    rememberOperations,
    resetOperations,
    prunePinnedBottom,
    clearPinnedBottom,
    triggerSync,
  }
}
