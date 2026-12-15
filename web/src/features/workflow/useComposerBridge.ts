import { useEffect } from 'react'
import { api } from '../../api/client'
import type { ComposerPatch } from '../../api/types'
import { requestId } from '../../lib/util'
import { applyAssistantComposerPatch, assistantComposerContext, useStore } from '../../store/store'
import { AGENT_COPY as C } from './agentCopy'

function tabId() {
  const fresh = requestId()
  try {
    const id = sessionStorage.getItem('colabreel.composerClient') || fresh
    sessionStorage.setItem('colabreel.composerClient', id)
    return id
  } catch {
    return fresh
  }
}

export const composerClient = tabId()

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

export function useComposerBridge(key: string, workspace?: 'image' | 'video') {
  useEffect(() => {
    if (!key || !workspace) return
    let active = true
    let timer = 0
    let inFlight = false
    let wakeQueued = false
    let shared = ''

    function schedule(delay: number) {
      if (!active) return
      window.clearTimeout(timer)
      timer = window.setTimeout(() => void sync(), delay)
    }

    async function sync() {
      if (!active || !workspace) return
      if (inFlight) {
        wakeQueued = true
        return
      }
      const state = useStore.getState()
      const snapshot = assistantComposerContext()
      if (state.workspace !== workspace || snapshot.mode !== workspace || !snapshot.revision) {
        schedule(2000)
        return
      }
      inFlight = true
      window.clearTimeout(timer)
      let delay = 2000
      try {
        const encoded = JSON.stringify(snapshot)
        const claim = !document.hidden
          && state.workspace === workspace
          && snapshot.revision === state.draftRevision
        const reply = await api.wf.syncComposer(key, {
          client: composerClient,
          claim,
          workspace,
          revision: snapshot.revision,
          composer: shared === encoded ? undefined : snapshot,
        })
        if (!active) return
        shared = reply.needs_snapshot ? '' : encoded
        if (reply.retry_after_ms) {
          delay = reply.retry_after_ms
        } else if (reply.patch) {
          const applied = await applySerializedComposerPatch(
            reply.patch,
            reply.patch.revision,
            () => active && useStore.getState().workspace === workspace,
          )
          if (!active) return
          if (applied) shared = ''
          delay = 0
        } else if (reply.needs_snapshot) {
          delay = 0
        }
        if (reply.conflict) {
          useStore.getState().toast(C.toast.composerConflict, 'err')
        }
      } catch {
        /* Reconnect on the next poll, including after a lost acknowledgement. */
      } finally {
        inFlight = false
        if (active) {
          if (wakeQueued) {
            wakeQueued = false
            schedule(0)
          } else {
            schedule(delay)
          }
        }
      }
    }

    function wake() {
      if (!active || document.visibilityState === 'hidden') return
      schedule(0)
    }

    document.addEventListener('visibilitychange', wake)
    window.addEventListener('online', wake)
    void sync()
    return () => {
      active = false
      window.clearTimeout(timer)
      document.removeEventListener('visibilitychange', wake)
      window.removeEventListener('online', wake)
    }
  }, [key, workspace])
}
