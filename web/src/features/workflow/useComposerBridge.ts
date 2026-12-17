import { useEffect } from 'react'
import { api } from '../../api/client'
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
 * Serialize composer patch applications so a streamed turn completion and a bridge poll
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

export const COMPOSER_POLL_OPEN_MS = 4000
export const COMPOSER_POLL_CLOSED_MS = 10000
export const COMPOSER_POST_EDIT_FOLLOWUP_MS = 2500
export const COMPOSER_EDIT_DEBOUNCE_MS = 250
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

export function startComposerBridge(key: string, workspace: 'image' | 'video'): () => void {
  let active = true
  let timer: number | undefined
  let inFlight = false
  let pendingWakeDelay: number | null = null
  let hasPendingEdit = false
  let shared = ''
  let retryBlockedUntil = 0
  let consecutiveErrors = 0
  let bridgeGeneration = 0

  const idleDelay = () => (useStore.getState().assistantOpen ? COMPOSER_POLL_OPEN_MS : COMPOSER_POLL_CLOSED_MS)

  function clearTimer() {
    if (timer !== undefined) { window.clearTimeout(timer); timer = undefined }
  }

  function schedule(delay: number) {
    if (!active || isPageHidden()) { clearTimer(); return }
    const effectiveDelay = Math.max(0, delay, retryBlockedUntil - Date.now())
    clearTimer()
    timer = window.setTimeout(() => { timer = undefined; void sync() }, effectiveDelay)
  }

  function requestSync(delay: number, markEdit = false) {
    if (!active || isPageHidden()) return
    if (markEdit) hasPendingEdit = true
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
    const wasEditSync = hasPendingEdit
    hasPendingEdit = false
    clearTimer()
    let delay: number | undefined
    try {
      const encoded = JSON.stringify(snapshot)
      const reply = await api.wf.syncComposer(key, {
        client: composerClient,
        claim: snapshot.revision === state.draftRevision,
        workspace,
        revision: snapshot.revision,
        composer: shared === encoded ? undefined : snapshot,
      })
      if (!active) return
      consecutiveErrors = 0
      if (reply.retry_after_ms) {
        // Server rejected sync due to another lease without persisting `snapshot`; keep `shared` empty.
        shared = ''
        retryBlockedUntil = Date.now() + reply.retry_after_ms
        delay = reply.retry_after_ms
      } else if (!isSyncStillVisible()) {
        // Tab hid or workspace switched while request was in flight; skip applying and re-sync on resume.
        shared = ''
      } else {
        retryBlockedUntil = 0
        shared = reply.needs_snapshot ? '' : encoded
        if (reply.patch) {
          const applied = await applySerializedComposerPatch(reply.patch, reply.patch.revision, isSyncStillVisible)
          if (!active) return
          if (!isSyncStillVisible()) shared = ''
          else { if (applied) shared = ''; delay = 0 }
        } else if (reply.needs_snapshot) {
          delay = 0
        } else if (wasEditSync && !useStore.getState().assistantOpen) {
          delay = COMPOSER_POST_EDIT_FOLLOWUP_MS
        }
        if (reply.conflict && isSyncStillVisible()) useStore.getState().toast(C.toast.composerConflict, 'err')
      }
    } catch {
      consecutiveErrors += 1
      delay = Math.min(COMPOSER_MAX_ERROR_BACKOFF_MS, idleDelay() * (2 ** Math.min(consecutiveErrors, 2)))
    } finally {
      inFlight = false
      if (!active || isPageHidden()) {
        pendingWakeDelay = null
        clearTimer()
      } else {
        const baseDelay = delay ?? idleDelay()
        const nextDelay = pendingWakeDelay !== null ? Math.min(baseDelay, pendingWakeDelay) : baseDelay
        pendingWakeDelay = null
        schedule(nextDelay)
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

  const unsubscribe = useStore.subscribe((next, prev) => {
    if (!active) return
    if (next.assistantOpen !== prev.assistantOpen) {
      if (next.assistantOpen) wakeNow()
      else if (!inFlight && timer !== undefined && !hasPendingEdit) schedule(COMPOSER_POLL_CLOSED_MS)
    }
    if (next.workspace === workspace && (
      next.draftRevision !== prev.draftRevision || next.workspace !== prev.workspace || referencesChanged(prev, next)
    )) {
      requestSync(COMPOSER_EDIT_DEBOUNCE_MS, true)
    }
  })

  document.addEventListener('visibilitychange', onVisibilityChange)
  window.addEventListener('online', wakeNow)
  if (!isPageHidden()) void sync()

  return () => {
    active = false
    bridgeGeneration += 1
    clearTimer()
    unsubscribe()
    document.removeEventListener('visibilitychange', onVisibilityChange)
    window.removeEventListener('online', wakeNow)
  }
}

export function useComposerBridge(key: string, workspace?: 'image' | 'video') {
  useEffect(() => {
    if (!key || !workspace) return
    return startComposerBridge(key, workspace)
  }, [key, workspace])
}
