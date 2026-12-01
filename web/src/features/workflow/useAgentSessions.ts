import { useCallback, useRef, useState } from 'react'
import { api } from '../../api/client'
import type { AgentSession, CreateSessionBody } from '../../api/types'

export function useAgentSessions(scopeKey: string) {
  const [sessions, setSessions] = useState<AgentSession[] | null>(null)
  const [failed, setFailed] = useState(false)
  const reqSeq = useRef(0)

  const reload = useCallback(async (scope?: string) => {
    const seq = ++reqSeq.current
    setFailed(false)
    try {
      const res = await api.wf.sessions({ scope, limit: 30 })
      if (seq === reqSeq.current) setSessions(res.sessions)
    } catch {
      if (seq === reqSeq.current) setFailed(true)
    }
  }, [])

  const create = useCallback(async (body: CreateSessionBody): Promise<AgentSession> => {
    const created = await api.wf.createSession(body)
    setSessions(prev => {
      const list = prev ?? []
      const updated = list.map(s => (s.scope === created.scope ? { ...s, active: false } : s))
      return [created, ...updated.filter(s => s.key !== created.key)]
    })
    return created
  }, [])

  const activate = useCallback(async (key: string): Promise<AgentSession> => {
    const activated = await api.wf.activateSession(key)
    setSessions(prev => {
      if (!prev) return [activated]
      return prev.map(s => {
        if (s.key === activated.key) return activated
        if (s.scope === activated.scope) return { ...s, active: false }
        return s
      })
    })
    return activated
  }, [])

  const remove = useCallback(async (key: string): Promise<{ next_active: AgentSession | null }> => {
    const result = await api.wf.deleteConversation(key)
    const nextActive = result.next_active
    ++reqSeq.current
    setSessions(prev => {
      const remaining = (prev ?? []).filter(s => s.key !== key && s.key !== nextActive?.key)
      if (!nextActive) return remaining
      return [nextActive, ...remaining.map(s => s.scope === nextActive.scope ? { ...s, active: false } : s)]
    })
    return result
  }, [])

  const upsertSession = useCallback((patch: Partial<AgentSession> & { key: string }) => {
    setSessions(prev => {
      if (!prev) return prev
      const idx = prev.findIndex(s => s.key === patch.key)
      if (idx === -1) return prev
      return prev.map((s, i) => (i === idx ? { ...s, ...patch } : s))
    })
  }, [])

  return { scopeKey, sessions, failed, reload, create, activate, remove, upsertSession }
}
