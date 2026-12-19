import { useCallback, useEffect, useMemo, useSyncExternalStore } from 'react'
import {
  flushCoordinator, flushScheduled, getRunCoordinator, hasPendingWrites, notifyCoordinator,
  scheduleCoordinator, subscribeRunCoordinator,
} from './runCoordinator'
import type { FlushOptions, PendingWrite, RunSaveQueue, SaveStatus } from './workflowTypes'

export function useRunSaveQueue(runId: string): RunSaveQueue {
  const subscribe = useCallback((listener: () => void) => subscribeRunCoordinator(runId, listener), [runId])
  const getSnapshot = useCallback(() => getRunCoordinator(runId).version, [runId])
  useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  const entry = getRunCoordinator(runId)

  useEffect(() => () => flushScheduled(runId), [runId])

  const flush = useCallback(
    (options?: FlushOptions) => flushCoordinator(getRunCoordinator(runId), options),
    [runId],
  )

  const schedule = useCallback(() => {
    scheduleCoordinator(getRunCoordinator(runId))
  }, [runId])

  const enqueue = useCallback((key: string, write: PendingWrite) => {
    const current = getRunCoordinator(runId)
    current.pending.set(key, write)
    notifyCoordinator(current)
  }, [runId])

  const remove = useCallback((key: string, expectedWrite?: PendingWrite) => {
    const current = getRunCoordinator(runId)
    if (expectedWrite !== undefined && current.pending.get(key) !== expectedWrite) return
    if (current.pending.delete(key)) {
      notifyCoordinator(current)
    }
  }, [runId])

  const hasPending = useCallback(() => hasPendingWrites(getRunCoordinator(runId)), [runId])

  const setStatus = useCallback((next: SaveStatus) => {
    const current = getRunCoordinator(runId)
    if (current.status !== next) {
      current.status = next
      notifyCoordinator(current)
    }
  }, [runId])

  const status = entry.status
  return useMemo(() => ({
    enqueue,
    remove,
    flush,
    schedule,
    hasPending,
    status,
    setStatus,
  }), [enqueue, remove, flush, schedule, hasPending, status, setStatus])
}
