import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../../api/client'
import { useStudioEvent, useStudioReset } from '../../../api/events'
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
  const fetchSeqRef = useRef(0)
  const [pinnedBottomIds, setPinnedBottomIds] = useState<ReadonlySet<string>>(() => new Set())
  const [syncStalled, setSyncStalled] = useState(false)
  const [syncNonce, setSyncNonce] = useState(0)

  const rememberOperations = useCallback((
    incoming: Operation[],
    polled = false,
    revision?: string | null,
    notifyBackground = polled,
  ) => {
    if (polled && revision && revision === lastRevisionRef.current) return
    const previous = operationRef.current
    if (notifyBackground && !shownRef.current.open) {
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
    fetchSeqRef.current++
    setSyncStalled(false)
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

  const loadOnce = useCallback(async () => {
    if (!activeKey || resolvedScope !== scopeKey) return
    const req = ++fetchSeqRef.current
    const ver = operationVersion.current
    try {
      const result = await api.wf.operations(activeKey)
      if (req !== fetchSeqRef.current) return
      if (ver !== operationVersion.current) {
        // Newer SSE/local update landed while GET was in flight; merge conservatively without overwriting.
        rememberOperations(result.operations, false, undefined, false)
        return
      }
      rememberOperations(result.operations, true, result.revision, true)
      if (!result.operations.some(operationReconciling)) setSyncStalled(false)
    } catch {
      if (req === fetchSeqRef.current) setSyncStalled(true)
    }
  }, [activeKey, rememberOperations, resolvedScope, scopeKey])

  // One-shot initial load and explicit manual sync / auth transition calibration (no steady-state polling).
  useEffect(() => {
    if (!activeKey || resolvedScope !== scopeKey) return
    setSyncStalled(false)
    void loadOnce()
  }, [activeKey, scopeKey, resolvedScope, colabAuthed, syncNonce, loadOnce])

  // Finite error-recovery backoff only when an 'unknown' operation is visible so the spinner shows while
  // reconciling and transitions cleanly to the manual refresh button once bounded retries exhaust.
  const hasReconciling = open && operations.some(operationReconciling)
  useEffect(() => {
    if (!hasReconciling || !activeKey || resolvedScope !== scopeKey) {
      if (!hasReconciling) setSyncStalled(false)
      return
    }
    let active = true
    let timer = 0
    let attempt = 0
    setSyncStalled(false)
    const schedule = () => {
      const delay = RECONCILE_BACKOFF[attempt++]
      if (delay === undefined) {
        if (active) setSyncStalled(true)
        return
      }
      timer = window.setTimeout(async () => {
        if (!active) return
        lastRevisionRef.current = null
        await loadOnce()
        if (!active) return
        if (operationRef.current.some(operationReconciling)) schedule()
        else setSyncStalled(false)
      }, delay)
    }
    schedule()
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [activeKey, hasReconciling, loadOnce, resolvedScope, scopeKey, syncNonce])

  const sseEnabled = !!activeKey && resolvedScope === scopeKey
  useStudioEvent('operation', frame => {
    const op = frame.data
    const tracked = op.scope_key === activeKey
      || operationRef.current.some(item => item.operation_id === op.operation_id)
    if (!tracked) return
    setSyncStalled(false)
    rememberOperations([op], false, undefined, true)
  }, sseEnabled)

  useStudioEvent('round', () => {
    if (!operationRef.current.some(operationReconciling)) return
    lastRevisionRef.current = null
    void loadOnce()
  }, sseEnabled && hasReconciling)

  useStudioReset(() => {
    lastRevisionRef.current = null
    setSyncStalled(false)
    void loadOnce()
  }, sseEnabled)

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
