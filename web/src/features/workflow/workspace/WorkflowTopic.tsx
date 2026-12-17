import { useCallback, useEffect, useLayoutEffect, useRef } from 'react'
import { AGENT_COPY as C } from '../agentCopy'

const MAX_TOPIC_HEIGHT = 220

export function WorkflowTopic({ value, onChange, disabled }: {
  value: string
  onChange: (topic: string) => void
  disabled?: boolean
}) {
  const ref = useRef<HTMLTextAreaElement>(null)
  const syncHeight = useCallback(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    const cs = getComputedStyle(el)
    const borderY = (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0)
    const contentH = el.scrollHeight + borderY
    el.style.height = `${Math.min(MAX_TOPIC_HEIGHT, Math.max(parseFloat(cs.minHeight) || 38, contentH))}px`
    el.style.overflowY = contentH > MAX_TOPIC_HEIGHT ? 'auto' : 'hidden'
  }, [])

  useLayoutEffect(syncHeight, [syncHeight, value])

  useEffect(() => {
    const el = ref.current
    if (!el) return
    let lastW = el.clientWidth
    const onResize = () => { if (el.clientWidth !== lastW) { lastW = el.clientWidth; syncHeight() } }
    window.addEventListener('resize', onResize)
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(onResize) : undefined
    ro?.observe(el)
    return () => { window.removeEventListener('resize', onResize); ro?.disconnect() }
  }, [syncHeight])

  return (
    <label className="wf-topic">
      <span>{C.board.topic}</span>
      <textarea ref={ref} rows={2} value={value} disabled={disabled} placeholder={C.board.topicHint} onChange={e => onChange(e.target.value)} />
    </label>
  )
}
