import { useCallback, useEffect, useLayoutEffect, useRef, useState, type UIEvent } from 'react'
import type { Operation } from '../../../api/types'
import type { AgentBinding, AgentTab, Exchange, PreviewState } from './agentTypes'

interface UseAgentScrollArgs {
  open: boolean
  tab: AgentTab
  drawerOpen: boolean
  activeKey: string
  preview: PreviewState | null
  connected: boolean
  conversationReady: boolean
  reduce: boolean | null
  exchanges: readonly Exchange[]
  operations: readonly Operation[]
  helpNote: boolean
  carriedChat: AgentBinding['carriedChat']
  composerRef: React.RefObject<HTMLTextAreaElement | null>
  onRead: () => void
}

export function useAgentScroll({
  open, tab, drawerOpen, activeKey, preview, connected, conversationReady,
  reduce, exchanges, operations, helpNote, carriedChat, composerRef, onRead,
}: UseAgentScrollArgs) {
  const [jump, setJump] = useState(false)
  const logRef = useRef<HTMLDivElement>(null)
  const logContentRef = useRef<HTMLDivElement>(null)
  const nearBottom = useRef(true)
  const immediateScroll = useRef(false)
  const smoothScrollUntil = useRef(0)

  const onReadRef = useRef(onRead)
  onReadRef.current = onRead

  const requestImmediateScroll = useCallback(() => {
    immediateScroll.current = true
  }, [])

  useEffect(() => {
    if (!open || tab !== 'chat' || drawerOpen) return
    nearBottom.current = true
    immediateScroll.current = true
    setJump(false)
    onReadRef.current()
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
    const raf = requestAnimationFrame(() => {
      if (logRef.current && nearBottom.current) {
        logRef.current.scrollTop = logRef.current.scrollHeight
        setJump(false)
      }
    })
    if (matchMedia('(pointer: fine)').matches && !preview && connected) {
      composerRef.current?.focus({ preventScroll: true })
    }
    return () => cancelAnimationFrame(raf)
  }, [open, tab, drawerOpen, preview, connected, composerRef])

  useEffect(() => {
    const content = logContentRef.current
    const element = logRef.current
    if (!open || tab !== 'chat' || drawerOpen || !content || !element) return
    const observer = new ResizeObserver(() => {
      if (!nearBottom.current) return
      if (!reduce && Date.now() < smoothScrollUntil.current) return
      element.scrollTop = element.scrollHeight
      setJump(false)
    })
    observer.observe(content)
    observer.observe(element)
    return () => observer.disconnect()
  }, [open, tab, drawerOpen, activeKey, preview, reduce])

  useLayoutEffect(() => {
    const element = logRef.current
    if (!open || tab !== 'chat' || drawerOpen || !element || !conversationReady) return
    if (immediateScroll.current) {
      element.scrollTop = element.scrollHeight
      nearBottom.current = true
      setJump(false)
      if (exchanges.length > 0 || operations.length > 0 || preview || helpNote || carriedChat?.exchanges.length) {
        immediateScroll.current = false
      }
      return
    }
    if (nearBottom.current) {
      if (!reduce) smoothScrollUntil.current = Date.now() + 360
      element.scrollTo({ top: element.scrollHeight, behavior: reduce ? 'auto' : 'smooth' })
    }
  }, [exchanges, operations, preview, helpNote, activeKey, open, tab, drawerOpen, reduce, carriedChat, conversationReady])

  const handleScroll = useCallback((event: UIEvent<HTMLDivElement>) => {
    const element = event.currentTarget
    const atBottom = element.scrollHeight - element.scrollTop - element.clientHeight <= 48
    nearBottom.current = atBottom
    if (atBottom) smoothScrollUntil.current = 0
    setJump(!atBottom && element.scrollHeight > element.clientHeight + 24)
  }, [])

  const scrollToLatest = useCallback(() => {
    const element = logRef.current
    if (element) {
      nearBottom.current = true
      if (!reduce) smoothScrollUntil.current = Date.now() + 360
      element.scrollTo({ top: element.scrollHeight, behavior: reduce ? 'auto' : 'smooth' })
    }
  }, [reduce])

  return {
    logRef,
    logContentRef,
    jump,
    handleScroll,
    scrollToLatest,
    requestImmediateScroll,
  }
}
