import { useCallback, useRef, useState } from 'react'
import { api } from '../../api/client'
import type { AgentSession, CreateSessionBody, SessionTarget } from '../../api/types'

function sortByUpdatedDesc(list: AgentSession[]): AgentSession[] {
  return [...list].sort((a, b) => {
    const ta = Date.parse(a.updated_at) || 0
    const tb = Date.parse(b.updated_at) || 0
    return tb - ta
  })
}

function isFullAgentSession(patch: Partial<AgentSession> & { key: string }): patch is AgentSession {
  return typeof patch.updated_at === 'string' && !!patch.target && typeof patch.target.kind === 'string'
}

export function useAgentSessions() {
  const [sessions, setSessions] = useState<AgentSession[] | null>(null)
  const [failed, setFailed] = useState(false)
  const [reloadSeq, setReloadSeq] = useState(0)
  const reloadSeqRef = useRef(0)
  const reqSeq = useRef(0)

  const reload = useCallback(async (limit = 50): Promise<AgentSession[] | null> => {
    const seq = ++reqSeq.current
    setFailed(false)
    try {
      const res = await api.wf.sessions({ limit })
      const interactive = res.sessions.filter(s => !s.background)
      if (seq === reqSeq.current) {
        reloadSeqRef.current += 1
        setReloadSeq(reloadSeqRef.current)
        setSessions(interactive)
        return interactive
      }
      return null
    } catch {
      if (seq === reqSeq.current) setFailed(true)
      return null
    }
  }, [])

  const create = useCallback(async (body: CreateSessionBody = {}): Promise<AgentSession> => {
    const created = await api.wf.createSession(body)
    ++reqSeq.current
    setSessions(prev => {
      const list = prev ?? []
      return sortByUpdatedDesc([created, ...list.filter(s => s.key !== created.key)])
    })
    return created
  }, [])

  const updateTarget = useCallback(async (key: string, target: SessionTarget): Promise<AgentSession> => {
    const updated = await api.wf.updateSessionTarget(key, target)
    ++reqSeq.current
    setSessions(prev => {
      if (!prev) return [updated]
      return sortByUpdatedDesc([updated, ...prev.filter(s => s.key !== updated.key)])
    })
    return updated
  }, [])

  const remove = useCallback(async (key: string): Promise<{ deleted: boolean; next_active: AgentSession | null }> => {
    const result = await api.wf.deleteConversation(key)
    ++reqSeq.current
    setSessions(prev => (prev ?? []).filter(s => s.key !== key))
    return result
  }, [])

  const removeLocal = useCallback((key: string) => {
    setSessions(prev => (prev ? prev.filter(s => s.key !== key) : prev))
  }, [])

  const upsertSession = useCallback((patch: Partial<AgentSession> & { key: string }) => {
    if (patch.background) return
    setSessions(prev => {
      if (!prev) return prev
      const idx = prev.findIndex(s => s.key === patch.key)
      if (idx === -1) {
        if (!isFullAgentSession(patch)) return prev
        return sortByUpdatedDesc([patch, ...prev])
      }
      const next = prev.map((s, i) => (i === idx ? { ...s, ...patch } : s))
      return patch.updated_at ? sortByUpdatedDesc(next) : next
    })
  }, [])

  return { sessions, failed, reloadSeq, reloadSeqRef, reload, create, updateTarget, remove, removeLocal, upsertSession }
}
