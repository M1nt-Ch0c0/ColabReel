// 顶栏：品牌、工作台切换、算力状态、主题、日志、设置。
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { Bot, Clapperboard, Cloud, Workflow, Image as ImageIcon, LayoutGrid, LogOut, Moon, ScrollText, Settings, Sun, Timer } from 'lucide-react'
import { useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react'
import { api } from '../api/client'
import { studioEvents } from '../api/events'
import { isGrabbing, useStore } from '../store/store'
import { CardMonitor } from '../features/settings/CardMonitor'
import { AGENT_COPY } from '../features/workflow/agentCopy'
import { BrandMark, PRODUCT_NAME } from './Brand'
import { instant, springSmall } from './motion'
import { Seg, useTick } from './Overlay'
import { cx, dur, now } from '../lib/util'
import type { Phase, Status } from '../api/types'
import type { Workspace } from '../store/store'

const PHASE_TEXT: Record<Phase, string> = { idle: '空闲', starting: '正在拉起', ready: '就绪', generating: '生成中', stopping: '释放中', error: '出错' }
const PHASE_DOT: Record<Phase, string> = { idle: '', starting: 'busy', ready: 'ok', generating: 'busy', stopping: 'warn', error: 'bad' }

export function topbarComputeState(st: Status | null | undefined, held: Status['colab']['sessions']): {
  grabbing: boolean
  grabFailed: boolean
  waiting: boolean
  phase: Phase
  label: string
} {
  const colab = st?.colab
  const grabbing = isGrabbing(st ?? null)
  const grabFailed = st?.phase === 'error' && !!st.grab
  const waiting = !held.length && !!st?.queue.some(j => j.stage === 'waiting_for_gpu')
  const initialUnconfirmed = !!colab?.authed && colab.checked_at === 0
  const phase: Phase = st?.phase === 'ready' && !held.length && !initialUnconfirmed ? 'idle' : st?.phase || 'idle'
  const uncertain = !!colab?.authed && (!colab.ok || colab.checked_at === 0)
  const cur = st?.current
  const warmStarting = phase === 'starting' && !grabbing
    && (held.length > 0 || !!cur?.runtime_endpoint || !!cur?.held_only)
  const activeStage = cur?.stage ?? st?.running?.find(j => j.status === 'running')?.stage
  const label = grabbing ? '正在抢卡'
    : grabFailed ? '抢卡失败'
    : waiting ? '等待算力'
    : phase === 'idle' && uncertain ? '算力待确认'
    : warmStarting ? (activeStage === 'uploading' ? '上传任务' : '准备任务')
    : PHASE_TEXT[phase]
  return { grabbing, grabFailed, waiting, phase, label }
}

export function colabAccountPill(colab: Status['colab'] | undefined): {
  dot: 'ok' | 'busy' | 'warn' | 'bad'
  label: string
} {
  if (!colab?.authed) return { dot: 'warn', label: '连接 Colab' }
  if (!colab.ok) return { dot: 'bad', label: 'Colab 异常' }
  if (colab.any_running) {
    return { dot: 'busy', label: `${colab.sessions.length} 台 · ${Number(colab.rate_per_hour || 0).toFixed(1)} CU/h` }
  }
  const bal = colab.balance == null ? null : Number(colab.balance).toFixed(1)
  return { dot: 'ok', label: `余额 ${bal ?? '?'} CU` }
}

export function Topbar() {
  const bar = useRef<HTMLElement>(null)
  const reduce = useReducedMotion()
  const [loggingOut, setLoggingOut] = useState(false)
  // 助手通过 portal 渲染到 body，停靠时要避开换行后的状态和监控区域。
  useLayoutEffect(() => {
    const el = bar.current
    if (!el) return
    const style = document.documentElement.style
    const measure = () => style.setProperty('--bar-bottom', `${el.getBoundingClientRect().bottom}px`)
    measure()
    const resize = new ResizeObserver(measure)
    resize.observe(el)
    return () => {
      resize.disconnect()
      style.removeProperty('--bar-bottom')
    }
  }, [])
  const st = useStore(s => s.status)
  const cfg = useStore(s => s.cfg)
  const dsh = useStore(s => s.dsh)
  const ws = useStore(s => s.workspace)
  const setWs = useStore(s => s.setWorkspace)
  const open = useStore(s => s.openSheet)
  const logs = useStore(s => s.logs)
  const logsOpen = useStore(s => s.logsOpen)
  const toggleLogs = useStore(s => s.toggleLogs)
  const libOpen = useStore(s => s.libraryOpen)
  const setLibOpen = useStore(s => s.setLibraryOpen)
  const assistantOpen = useStore(s => s.assistantOpen)
  const toggleAssistant = useStore(s => s.toggleAssistant)
  const roundCount = useStore(s => s.rounds.length)
  const roundsReady = useStore(s => s.roundsRev >= 0)
  const wfStatus = useStore(s => s.status?.workflow_active?.status)
  const wfDone = useStore(s => s.status?.workflow_active?.done_steps)
  const wfTotal = useStore(s => s.status?.workflow_active?.total_steps)
  const monitorEndpoint = useStore(s => s.monitorEndpoint)
  const selectMonitor = useStore(s => s.setMonitorEndpoint)
  const statusError = useStore(s => s.statusError)

  const colab = st?.colab
  const held = colab?.ok ? colab.sessions.filter(s => s.endpoint) : []
  const session = held.find(s => s.endpoint === monitorEndpoint) || held.find(s => s.endpoint === st?.current?.runtime_endpoint) || held[0]
  const { grabbing, grabFailed, phase, label } = topbarComputeState(st, held)
  const card = grabbing ? (st?.grab?.gpu || colab?.grab_gpu || null) : grabFailed ? st?.grab?.gpu : null
  const grabRound = grabbing ? (st?.grab?.round || colab?.grab_round || 0) : 0
  const grabRounds = grabbing ? (st?.grab?.rounds || colab?.grab_rounds || 0) : 0
  const showIdle = !!held.length && !st?.current && !grabbing && phase !== 'stopping' && !statusError
  const holding = showIdle && st?.idle_minutes === 0
  const needsCountdownTick = showIdle && !holding && !!st?.idle_deadline
  useTick(1000, needsCountdownTick)
  const countdown = needsCountdownTick && st?.idle_deadline ? st.idle_deadline - now() : null
  const colabPill = colabAccountPill(colab)
  const assistantCopy = AGENT_COPY.agent.topbar

  const logout = async () => {
    if (loggingOut) return
    setLoggingOut(true)
    try {
      await api.logout()
      studioEvents.stop({ resetSeq: true })
      useStore.setState({ booted: false })
      location.hash = 'login'
    } catch (e) {
      useStore.getState().toast(e instanceof Error ? e.message : '退出失败', 'err')
    } finally {
      setLoggingOut(false)
    }
  }

  return (
    <header ref={bar} className={cx('topbar', session && 'with-resources')}>
      <div className="topbar-main">
        <div className="brand"><BrandMark /><strong>{PRODUCT_NAME}</strong><small title={cfg?.version}>{cfg?.version}</small></div>
        <Seg ariaLabel="工作台" value={ws} onChange={v => setWs(v as Workspace)} options={[
          { id: 'image', label: <span>生图</span>, icon: <ImageIcon size={16} /> },
          { id: 'video', label: <span>视频</span>, icon: <Clapperboard size={16} /> },
          { id: 'workflow', label: <span>工作流{(wfStatus === 'running' || wfStatus === 'paused') && <em className={cx('nav-badge', wfStatus === 'paused' && 'warn')} title={wfStatus === 'paused' ? '待审核' : '运行中'}>{wfStatus === 'paused' && '待审核 '}{wfDone}/{wfTotal}</em>}</span>, icon: <Workflow size={17} /> },
        ]} />
      </div>
      <div className="compute-state">
        <button className="status-pill btn-pill" onClick={() => open('settings', { focus: 'compute' })}
          title={statusError || st?.error || '查看算力与抢卡进度'}>
          <i className={cx('dot', statusError ? 'warn' : grabbing ? 'busy' : PHASE_DOT[phase])} />
          <span>{statusError ? '连接中断' : label}{!statusError && card ? ` · ${card}` : ''}{!statusError && grabbing && grabRound > 0 && grabRounds > 0 ? ` (${grabRound}/${grabRounds})` : ''}</span>
        </button>
        <AnimatePresence>
          {(holding || countdown != null) && (
            <motion.span className="status-pill idle"
              initial={reduce ? false : { opacity: 0, scale: .9 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={reduce ? instant : springSmall}
              title={holding ? '不会自动释放，直到手动释放' : '空闲到期自动释放'}>
              <Timer size={13} />{holding ? '保持持有' : `${dur(countdown!)} 后释放`}
            </motion.span>
          )}
        </AnimatePresence>
      </div>
      {session ? <CardMonitor key={session.endpoint} session={session} sessions={held} select={selectMonitor} /> : null}
      <div className="topbar-actions">
        {dsh && (
          <button
            className={cx('status-pill btn-pill assistant-toggle', dsh.connected && assistantOpen && 'on')}
            aria-label={dsh.connected ? (assistantOpen ? assistantCopy.close : assistantCopy.open) : assistantCopy.connect}
            aria-pressed={dsh.connected ? assistantOpen : undefined}
            onClick={() => (dsh.connected ? toggleAssistant() : open('settings', { focus: 'host' }))}
            title={dsh.connected ? (assistantOpen ? assistantCopy.close : assistantCopy.open) : assistantCopy.connectTitle}
          >
            <Bot className="compact-icon" size={17} /><i className={cx('dot', dsh.connected ? (dsh.routable ? 'ok' : 'warn') : 'warn')} />
            <span className="connection-label">{dsh.connected ? assistantCopy.connected : assistantCopy.connect}</span>
          </button>
        )}
        <button className="status-pill btn-pill" onClick={() => open('settings')} title="Colab 账号与算力">
          <Cloud className="compact-icon" size={17} /><i className={cx('dot', colabPill.dot)} />
          <span className="connection-label">{colabPill.label}</span>
        </button>
        {ws !== 'workflow' && (
          <button className={cx('status-pill btn-pill lib-toggle', libOpen && 'on')} onClick={() => setLibOpen(!libOpen)} title="作品库 (G)" aria-label="作品库" aria-pressed={libOpen}>
            <LayoutGrid size={16} /><span className="library-label">作品库</span>{roundsReady && <span className="tabular dim">{roundCount}</span>}
          </button>
        )}
        <button className={cx('iconbtn', logsOpen && 'on')} onClick={toggleLogs} title="实时日志 (L)" aria-label="实时日志" aria-pressed={logsOpen}><ScrollText size={17} />{logs.length > 0 && <span className="badge-dot" />}</button>
        <ThemeToggle />
        <button className="iconbtn" onClick={() => open('settings')} title="设置"><Settings size={17} /></button>
        <button className="iconbtn" title="退出登录" disabled={loggingOut} onClick={() => void logout()}><LogOut size={17} /></button>
      </div>
    </header>
  )
}

const systemDark = window.matchMedia('(prefers-color-scheme: dark)')
function subscribeToSystemTheme(onChange: () => void) {
  systemDark.addEventListener('change', onChange)
  return () => systemDark.removeEventListener('change', onChange)
}

function ThemeToggle() {
  const theme = useStore(s => s.theme)
  const setTheme = useStore(s => s.setTheme)
  const prefersDark = useSyncExternalStore(subscribeToSystemTheme, () => systemDark.matches)
  const isDark = theme === 'system' ? prefersDark : theme === 'dark'
  return (
    <button className="iconbtn" onClick={() => setTheme(isDark ? 'light' : 'dark')}
      title="切换亮色 / 暗色" aria-label={isDark ? '切换到亮色' : '切换到暗色'}>
      {isDark ? <Sun size={17} /> : <Moon size={17} />}
    </button>
  )
}
