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
    let snapshot: AgentSession[] | null = null
    setSessions(prev => {
      snapshot = prev
      return prev ? prev.filter(s => s.key !== key) : null
    })
    try {
      const res = await api.wf.deleteConversation(key)
      if (res.next_active) {
        const nextActive = res.next_active
        setSessions(prev => {
          const list = prev ?? []
          const cleaned = list.filter(s => s.key !== nextActive.key).map(s =>
            s.scope === nextActive.scope ? { ...s, active: false } : s,
          )
          return [nextActive, ...cleaned]
        })
      }
      return { next_active: res.next_active ?? null }
    } catch (err) {
      setSessions(snapshot)
      throw err
    }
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
