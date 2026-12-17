// 实时日志抽屉。后端日志里的 \r 行表示进度刷新，这里合并成同一行。
import { ArrowDownToLine, Copy, ScrollText, Trash2, X } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useStore } from '../../store/store'
import { instant, spring } from '../../ui/motion'
import { useConfirm } from '../../ui/Overlay'
import { ResizeHandle } from '../../ui/ResizeHandle'
import { hasActiveDismissibleLayer } from '../../ui/useDismissiblePopover'

type LogLevel = 'error' | 'ok' | 'info'

interface LogEntry {
  readonly text: string
  readonly progress: boolean
  readonly level: LogLevel
}

const LEVEL_CLASS: Readonly<Record<LogLevel, string>> = {
  error: 'bad-text',
  ok: 'ok-text',
  info: '',
}

function classifyLogLevel(text: string): LogLevel {
  if (/失败|错误|\berror\b|Traceback/i.test(text)) return 'error'
  if (/完成|就绪|抢到/.test(text)) return 'ok'
  return 'info'
}

export function LogsSheet() {
  const reduce = useReducedMotion()
  const close = () => useStore.getState().setLogsOpen(false)
  const logs = useStore(s => s.logs)
  const toast = useStore(s => s.toast)
  const [q, setQ] = useState('')
  const [follow, setFollow] = useState(true)
  const box = useRef<HTMLDivElement>(null)

  const entries = useMemo(() => {
    const out: LogEntry[] = []
    for (const raw of logs) {
      const progress = raw.includes('\r')
      const text = raw.replace(/\r/g, '')
      const entry: LogEntry = { text, progress, level: classifyLogLevel(text) }
      if (progress && out.length && out[out.length - 1].progress) {
        out[out.length - 1] = entry
      } else {
        out.push(entry)
      }
    }
    const keyword = q.trim().toLowerCase()
    return keyword ? out.filter(entry => entry.text.toLowerCase().includes(keyword)) : out
  }, [logs, q])

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [entries, follow])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(entries.map(entry => entry.text).join('\n'))
      toast('日志已复制', 'ok')
    } catch {
      toast('复制失败', 'err')
    }
  }

  return (
    <motion.aside
      className="drawer logs-panel glass"
      role="region"
      aria-label="实时日志"
      initial={reduce ? false : { opacity: 0, x: 24 }}
      animate={{ opacity: 1, x: 0 }}
      exit={reduce ? { opacity: 0 } : { opacity: 0, x: 24 }}
      transition={reduce ? instant : spring}
      onKeyDown={e => {
        if (e.key !== 'Escape' || e.defaultPrevented || e.nativeEvent.isComposing || e.keyCode === 229) return
        if (useStore.getState().sheet || useConfirm.getState().open || hasActiveDismissibleLayer()) return
        e.preventDefault()
        e.stopPropagation()
        close()
      }}
    >
      <ResizeHandle panel="drawer" edge="left" label="调整实时日志抽屉宽度" />
      <header className="mh">
        <span className="mh-ic"><ScrollText size={16} /></span>
        <h3>实时日志</h3>
        <span className="grow" />
        <button className="iconbtn" onClick={close} aria-label="关闭"><X size={16} /></button>
      </header>
      <div className="mb">
        <div className="console-tools">
          <input type="search" value={q} placeholder="搜索日志" aria-label="搜索日志" onChange={e => setQ(e.target.value)} />
          <button className="iconbtn" disabled={!entries.length} onClick={() => void copy()} title="复制当前结果" aria-label="复制当前结果"><Copy size={16} /></button>
          <button className="iconbtn" disabled={!logs.length} onClick={() => useStore.setState({ logs: [] })} title="清空本地显示" aria-label="清空本地显示"><Trash2 size={16} /></button>
        </div>
        <div ref={box} className="logbox console-lines" role="region" aria-label="日志内容" tabIndex={0}
          onScroll={e => { const el = e.currentTarget; setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 30) }}>
          {entries.length ? entries.map((entry, i) => (
            <div key={i} className={LEVEL_CLASS[entry.level]}>{entry.text}</div>
          )) : <div className="console-empty">{logs.length ? '没有匹配的日志，试试其他关键词。' : '暂无日志。任务开始后，这里会显示运行进度。'}</div>}
        </div>
        <div className="console-tracker">
          <span className="dim">{q.trim() ? '匹配 ' : '共 '}{entries.length} 条</span>
          <button className="btn sm" disabled={follow} onClick={() => setFollow(true)}>
            <ArrowDownToLine size={14} />{follow ? '跟随最新日志' : '跳到最新日志'}
          </button>
        </div>
      </div>
    </motion.aside>
  )
}
