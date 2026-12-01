import { useEffect } from 'react'
import { api } from '../../api/client'
import { requestId } from '../../lib/util'
import { applyAssistantComposerPatch, assistantComposerContext, useStore } from '../../store/store'

function tabId() {
  const fresh = requestId()
  try {
    const id = sessionStorage.getItem('colabreel.composerClient') || fresh
    sessionStorage.setItem('colabreel.composerClient', id)
    return id
  } catch { return fresh }
}

export const composerClient = tabId()

export function useComposerBridge(key: string, workspace?: 'image' | 'video') {
  useEffect(() => {
    if (!key || !workspace) return
    let active = true
    let timer = 0
    let shared = ''
    async function sync() {
      const snapshot = assistantComposerContext()
      if (!active || !workspace || snapshot.mode !== workspace || !snapshot.revision) return
      let delay = 2000
      try {
        const encoded = JSON.stringify(snapshot)
        const reply = await api.wf.syncComposer(key, {
          client: composerClient, workspace, revision: snapshot.revision,
          composer: shared === encoded ? undefined : snapshot,
        })
        if (!active) return
        shared = reply.needs_snapshot ? '' : encoded
        if (reply.patch) {
          await applyAssistantComposerPatch(reply.patch, reply.patch.revision, () => active)
          delay = 0
        } else if (reply.needs_snapshot) delay = 0
        if (reply.conflict) useStore.getState().toast('保留了手动编辑的草稿，DSH 的修改基于旧版本', 'err')
      } catch { /* Reconnect on the next poll, including after a lost acknowledgement. */ }
      if (active) timer = window.setTimeout(sync, delay)
    }
    void sync()
    return () => { active = false; window.clearTimeout(timer) }
  }, [key, workspace])
}
