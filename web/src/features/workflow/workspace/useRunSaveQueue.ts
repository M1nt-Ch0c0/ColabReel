import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../../../api/client'
import { useStore } from '../../../store/store'
import { flushActiveNumericInput } from '../../../ui/NumericInput'
import { errorCopy } from '../agentCopy'
import type { PendingWrite, RunSaveQueue, SaveStatus } from './workflowTypes'

export function useRunSaveQueue(runId: string): RunSaveQueue {
  const toast = useStore(s => s.toast)
  const timerRef = useRef(0)
  const pendingMapRef = useRef(new Map<string, PendingWrite>())
  const writingRef = useRef<Promise<boolean> | null>(null)
  const [status, setStatus] = useState<SaveStatus>('saved')
  const [pending, setPending] = useState(false)

  useEffect(() => () => {
    window.clearTimeout(timerRef.current)
  }, [runId])

  const syncPendingFlag = useCallback(() => {
    setPending(pendingMapRef.current.size > 0 || !!writingRef.current)
  }, [])

  const flush = useCallback(async () => {
    flushActiveNumericInput()
    window.clearTimeout(timerRef.current)
    // Blur, autosave and execution actions share the same in-flight request.
    // Keep a failed or superseded edit until its latest value is acknowledged.
    while (pendingMapRef.current.size || writingRef.current) {
      if (!writingRef.current) {
        const nextEntry = pendingMapRef.current.entries().next().value
        if (!nextEntry) break
        const [key, write] = nextEntry
        writingRef.current = write().then(
          () => {
            if (pendingMapRef.current.get(key) === write) pendingMapRef.current.delete(key)
            return true
          },
          error => {
            toast(
              error instanceof ApiError && !error.code
                ? error.message
                : errorCopy(error instanceof ApiError ? error.code : undefined).text,
              'err',
            )
            return false
          },
        ).finally(() => {
          writingRef.current = null
          syncPendingFlag()
        })
        syncPendingFlag()
      }
      if (!(await writingRef.current)) return false
    }
    syncPendingFlag()
    return true
  }, [syncPendingFlag, toast])

  const schedule = useCallback(() => {
    window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => { void flush() }, 450)
  }, [flush])

  const enqueue = useCallback((key: string, write: PendingWrite) => {
    pendingMapRef.current.set(key, write)
    syncPendingFlag()
  }, [syncPendingFlag])

  const remove = useCallback((key: string) => {
    pendingMapRef.current.delete(key)
    syncPendingFlag()
  }, [syncPendingFlag])

  const hasPending = useCallback(() => pendingMapRef.current.size > 0 || !!writingRef.current, [])

  return {
    enqueue,
    remove,
    flush,
    schedule,
    hasPending,
    pending,
    status,
    setStatus,
  }
}
