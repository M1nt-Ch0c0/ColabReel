import { useEffect } from 'react'
import { api } from '../../api/client'
import { composerStageKey, studioEvents } from '../../api/events'
import type { ComposerPatch } from '../../api/types'
import { requestId } from '../../lib/util'
import { applyAssistantComposerPatch, assistantComposerContext, useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'

/**
 * Unique per-window runtime client ID.
 * Never persisted in sessionStorage because window.open and tab duplication copy
 * sessionStorage verbatim across concurrent windows, which would bypass lease isolation.
 */
export const composerClient = requestId()

let patchQueue: Promise<void> = Promise.resolve()
const appliedPatchRevisions = new Set<string>()
const MAX_TRACKED_PATCHES = 64

function rememberAppliedRevision(revision: string | undefined) {
  if (!revision) return
  appliedPatchRevisions.add(revision)
  if (appliedPatchRevisions.size > MAX_TRACKED_PATCHES) {
    const oldest = appliedPatchRevisions.values().next().value
    if (oldest) appliedPatchRevisions.delete(oldest)
  }
}

/**
 * Serialize composer patch applications so a streamed turn completion and an SSE patch
 * can never apply the same patch revision twice or race across async mask lookups.
 */
export function applySerializedComposerPatch(
  patch: ComposerPatch,
  revision?: string,
  stillCurrent: () => boolean = () => true,
): Promise<boolean> {
  let result = false
  const run = async () => {
    if (!stillCurrent()) return
    if (revision && appliedPatchRevisions.has(revision)) {
      result = true
      return
    }
    if (revision && useStore.getState().draftRevision === revision) {
      rememberAppliedRevision(revision)
      result = true
      return
    }
    result = await applyAssistantComposerPatch(patch, revision, stillCurrent)
    if (result && revision) rememberAppliedRevision(revision)
  }
  const next = patchQueue.then(run, run)
  patchQueue = next.then(() => undefined, () => undefined)
  return next.then(() => result)
}

export const COMPOSER_EDIT_DEBOUNCE_MS = 250
export const COMPOSER_ERROR_BASE_MS = 3000
export const COMPOSER_MAX_ERROR_BACKOFF_MS = 30000

type StoreState = ReturnType<typeof useStore.getState>

function isPageHidden(): boolean {
  return typeof document !== 'undefined' && (document.hidden || document.visibilityState === 'hidden')
}

function referencesChanged(prev: StoreState, next: StoreState): boolean {
  const a = prev.status?.references
  const b = next.status?.references
  if (a === b) return false
  return a?.first.set !== b?.first.set
    || a?.last.set !== b?.last.set
    || (a?.video?.id ?? '') !== (b?.video?.id ?? '')
}

export function startComposerBridge(workspace: 'image' | 'video'): () => void {
  const stageKey = composerStageKey(workspace)
  let active = true
  let timer: number | undefined
  let inFlight = false
  let pendingWakeDelay: number | null = null
  let shared = ''
  let retryBlockedUntil = 0
  let consecutiveErrors = 0
  let bridgeGeneration = 0

  function clearTimer() {
    if (timer !== undefined) { window.clearTimeout(timer); timer = undefined }
  }

  function schedule(delay: number) {
    if (!active || isPageHidden()) { clearTimer(); return }
    const effectiveDelay = Math.max(0, delay, retryBlockedUntil - Date.now())
    clearTimer()
    timer = window.setTimeout(() => { timer = undefined; void sync() }, effectiveDelay)
  }

  function requestSync(delay: number) {
    if (!active || isPageHidden()) return
    if (inFlight) { pendingWakeDelay = pendingWakeDelay === null ? delay : Math.min(pendingWakeDelay, delay); return }
    schedule(delay)
  }

  function wakeNow() {
    if (!active || isPageHidden()) return
    consecutiveErrors = 0
    requestSync(0)
  }

  async function sync() {
    if (!active || isPageHidden()) { clearTimer(); return }
    if (inFlight) { pendingWakeDelay = 0; return }
    const state = useStore.getState()
    const snapshot = assistantComposerContext()
    if (state.workspace !== workspace || snapshot.mode !== workspace || !snapshot.revision) { clearTimer(); return }
    const remainingRetry = retryBlockedUntil - Date.now()
    if (remainingRetry > 0) { schedule(remainingRetry); return }
    inFlight = true
    const syncGeneration = bridgeGeneration
    const isSyncStillVisible = () => active && !isPageHidden() && bridgeGeneration === syncGeneration && useStore.getState().workspace === workspace
    clearTimer()
    let followUpDelay: number | undefined
    try {
      const encoded = JSON.stringify(snapshot)
      const reply = await api.wf.syncStageComposer({
        client: composerClient,
        claim: snapshot.revision === state.draftRevision,
        workspace,
        revision: snapshot.revision,
        composer: shared === encoded ? undefined : snapshot,
      })
      if (!active) return
      consecutiveErrors = 0
      if (reply.retry_after_ms) {
        shared = ''
        retryBlockedUntil = Date.now() + reply.retry_after_ms
        followUpDelay = reply.retry_after_ms
      } else if (!isSyncStillVisible()) {
        shared = ''
      } else {
        retryBlockedUntil = 0
        shared = reply.needs_snapshot ? '' : encoded
        if (reply.patch) {
          const applied = await applySerializedComposerPatch(reply.patch, reply.patch.revision, isSyncStillVisible)
          if (!active) return
          if (!isSyncStillVisible()) shared = ''
          else if (applied) { shared = ''; followUpDelay = 0 }
        } else if (reply.needs_snapshot) {
          followUpDelay = 0
        }
        if (reply.conflict && isSyncStillVisible()) useStore.getState().toast(C.toast.composerConflict, 'err')
      }
    } catch {
      consecutiveErrors += 1
      if (consecutiveErrors <= 3) {
        followUpDelay = Math.min(COMPOSER_MAX_ERROR_BACKOFF_MS, COMPOSER_ERROR_BASE_MS * (2 ** (consecutiveErrors - 1)))
      }
    } finally {
      inFlight = false
      if (!active || isPageHidden()) {
        pendingWakeDelay = null
        clearTimer()
      } else {
        const nextDelay = pendingWakeDelay !== null
          ? (followUpDelay !== undefined ? Math.min(followUpDelay, pendingWakeDelay) : pendingWakeDelay)
          : followUpDelay
        pendingWakeDelay = null
        if (nextDelay !== undefined) schedule(nextDelay)
      }
    }
  }

  function onVisibilityChange() {
    if (!active) return
    if (isPageHidden()) {
      bridgeGeneration += 1
      shared = ''
      pendingWakeDelay = null
      clearTimer()
      return
    }
    wakeNow()
  }

  const unsubscribeStore = useStore.subscribe((next, prev) => {
    if (!active) return
    if (
      (next.assistantOpen && !prev.assistantOpen)
      || (!!next.dsh?.connected && !prev.dsh?.connected)
    ) {
      wakeNow()
    }
    if (next.workspace === workspace && (
      next.draftRevision !== prev.draftRevision || next.workspace !== prev.workspace || referencesChanged(prev, next)
    )) {
      requestSync(COMPOSER_EDIT_DEBOUNCE_MS)
    }
  })

  const unsubscribeSse = studioEvents.subscribe('composer', frame => {
    if (!active || isPageHidden()) return
    const payload = frame.data
    if (!payload.patch) return
    if (payload.session_key !== stageKey) return
    if (payload.workspace && payload.workspace !== workspace) return
    const gen = bridgeGeneration
    const isStillVisible = () => active && !isPageHidden() && bridgeGeneration === gen && useStore.getState().workspace === workspace
    void applySerializedComposerPatch(payload.patch, payload.patch.revision ?? payload.revision, isStillVisible).then(applied => {
      if (!active || !isStillVisible()) return
      if (applied) {
        shared = ''
        requestSync(0)
      }
    }).catch(() => {})
  })

  const unsubscribeReset = studioEvents.subscribeReset(() => {
    if (!active || isPageHidden()) return
    shared = ''
    wakeNow()
  })

  document.addEventListener('visibilitychange', onVisibilityChange)
  window.addEventListener('online', wakeNow)
  if (!isPageHidden()) void sync()

  return () => {
    active = false
    bridgeGeneration += 1
    clearTimer()
    unsubscribeStore()
    unsubscribeSse()
    unsubscribeReset()
    document.removeEventListener('visibilitychange', onVisibilityChange)
    window.removeEventListener('online', wakeNow)
  }
}

export function useComposerBridge(workspace?: 'image' | 'video') {
  useEffect(() => {
    if (!workspace) return
    return startComposerBridge(workspace)
  }, [workspace])
}
