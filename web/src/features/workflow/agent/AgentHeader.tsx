import { ArrowUpDown, History, Minus, PanelRight, SquarePen } from 'lucide-react'
import type { PointerEvent, RefObject } from 'react'
import { Seg } from '../../../ui/Overlay'
import { AGENT_COPY as C } from '../agentCopy'
import { AGENT_TABS, type AgentTab, type DockMode } from './agentTypes'

interface AgentHeaderProps {
  titleId: string
  drawerId: string
  tab: AgentTab
  dock: DockMode
  sheetTop: boolean
  drawerOpen: boolean
  sessionBusy?: boolean
  historyBtnRef: RefObject<HTMLButtonElement | null>
  onSelectTab: (tab: AgentTab) => void
  onToggleDrawer: () => void
  onNewSession: () => void
  onMoveAside: () => void
  onResetDock: () => void
  onClose: () => void
  onDragStart: (event: PointerEvent<HTMLElement>) => void
  onDragMove: (event: PointerEvent<HTMLElement>) => void
  onDragEnd: () => void
}

export function AgentHeader({
  titleId, drawerId, tab, dock, sheetTop, drawerOpen, sessionBusy, historyBtnRef,
  onSelectTab, onToggleDrawer, onNewSession, onMoveAside, onResetDock, onClose,
  onDragStart, onDragMove, onDragEnd,
}: AgentHeaderProps) {
  const chat = C.agent
  const moveLabel = dock === 'sheet' ? (sheetTop ? chat.moveDown : chat.moveUp) : chat.moveAside

  return (
    <header
      className="agent-head"
      onPointerDown={onDragStart}
      onPointerMove={onDragMove}
      onPointerUp={onDragEnd}
      onLostPointerCapture={onDragEnd}
      onDoubleClick={event => {
        if (!(event.target as Element).closest('button')) onResetDock()
      }}
    >
      <h2 id={titleId}>{chat.title}</h2>
      <Seg value={tab} onChange={onSelectTab} options={[...AGENT_TABS]} ariaLabel={chat.tabs.aria} />
      <span className="grow" />
      <button
        ref={historyBtnRef}
        type="button"
        className="iconbtn sm"
        aria-label={chat.session.open}
        aria-expanded={drawerOpen}
        aria-controls={drawerId}
        data-open={drawerOpen ? '' : undefined}
        onClick={onToggleDrawer}
      >
        <History size={16} />
      </button>
      <button
        type="button"
        className="iconbtn sm"
        aria-label={chat.session.new}
        disabled={sessionBusy}
        onClick={onNewSession}
      >
        <SquarePen size={16} />
      </button>
      <button
        type="button"
        className="iconbtn sm"
        aria-label={moveLabel}
        onClick={onMoveAside}
      >
        {dock === 'sheet' ? <ArrowUpDown size={16} /> : <PanelRight size={16} />}
      </button>
      <button
        type="button"
        className="iconbtn sm"
        aria-label={chat.collapse}
        onClick={onClose}
      >
        <Minus size={17} />
      </button>
    </header>
  )
}
