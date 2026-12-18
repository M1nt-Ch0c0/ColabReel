import { History, LayoutTemplate, MessageSquare, Pause, Plus, WandSparkles, X } from 'lucide-react'
import type { KeyboardEvent } from 'react'
import { api } from '../../../api/client'
import type { WfDef } from '../../../api/types'
import { ago, cx, rid } from '../../../lib/util'
import { useStore } from '../../../store/store'
import { useConfirm } from '../../../ui/Overlay'
import { ResizeHandle } from '../../../ui/ResizeHandle'
import { AGENT_COPY as C } from '../agentCopy'
import { discardRunSaves } from './useRunSaveQueue'
import { blankWorkflow, RUN_TAG, RUN_ZH, type CarriedChat } from './workflowTypes'

function activateRow(event: KeyboardEvent<HTMLDivElement>) {
  if (event.target !== event.currentTarget || (event.key !== 'Enter' && event.key !== ' ')) return
  event.preventDefault()
  event.currentTarget.click()
}

export function WorkflowSidebar({ draft, agentOpen, onToggleAgent, onOpen, openRun }: {
  draft: WfDef | null
  agentOpen: boolean
  onToggleAgent: () => void
  onOpen: (d: WfDef, withAgent?: boolean) => void
  openRun: (id: string, handoff?: CarriedChat) => void
}) {
  const data = useStore(s => s.wfData)
  const run = useStore(s => s.wfRun)
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const ask = useConfirm(s => s.ask)

  if (!data) return <aside className="wf-side glass" />

  const delRun = async (id: string) => {
    if (!(await ask({ title: C.workspace.deleteRunTitle, body: C.workspace.deleteRunBody, ok: C.workspace.deleteOk, danger: true }))) return
    try {
      await api.wf.deleteRun(id)
      discardRunSaves(id)
      if (run?.id === id) setRun(null)
      await loadWf()
    } catch (e) {
      toast(e instanceof Error ? e.message : C.workspace.deleteFailed, 'err')
    }
  }

  const delTpl = async (id: string) => {
    if (!(await ask({ title: C.workspace.deleteTemplateTitle, ok: C.workspace.deleteOk, danger: true }))) return
    try {
      await api.wf.deleteTemplate(id)
      await loadWf()
    } catch (e) {
      toast(e instanceof Error ? e.message : C.workspace.deleteFailed, 'err')
    }
  }

  return (
    <aside className="wf-side glass" aria-label={C.board.library}>
      <div className="wf-side-scroll">
        <button className="btn" onClick={() => onOpen(blankWorkflow())}>
          <Plus size={15} />
          {C.board.blank}
        </button>
        <button className="btn ghost" onClick={() => onOpen(blankWorkflow(), true)}>
          <WandSparkles size={15} />
          {C.board.withAgent}
        </button>
        {(draft || run) && (
          <button
            type="button"
            className={cx('btn ghost', agentOpen && 'on')}
            aria-pressed={agentOpen}
            onClick={onToggleAgent}
          >
            <MessageSquare size={15} />
            {agentOpen ? C.board.closeAgent : C.board.openAgent}
          </button>
        )}
        <div className="wf-side-h">
          <LayoutTemplate size={15} />
          <h2>{C.workspace.templatesHeading}</h2>
          <span className={cx('tag', data.ffmpeg_available ? 'ok' : 'warn')}>
            {data.ffmpeg_available ? C.workspace.ffmpegReady : C.workspace.ffmpegMissing}
          </span>
        </div>
        <div className="wf-list">
          {[...data.builtin, ...data.custom].map(t => (
            <div
              key={t.id}
              aria-current={!run && draft?.id === t.id}
              className="wf-item"
              role="button"
              tabIndex={0}
              onClick={() => onOpen(structuredClone(t))}
              onKeyDown={activateRow}
            >
              <div className="wt">
                <b>{t.name}</b>
                {t.builtin ? (
                  <span className="tag">{C.workspace.builtinTag}</span>
                ) : (
                  <button
                    className="iconbtn sm"
                    onClick={e => { e.stopPropagation(); void delTpl(t.id) }}
                    aria-label={C.workspace.deleteTemplateAria}
                  >
                    <X size={12} />
                  </button>
                )}
              </div>
              {t.description && <p>{t.description}</p>}
              <small className="dim">
                {C.workspace.stepCount(t.steps.length)}{' '}
                {t.steps.some(s => s.enabled && s.pause_after) && (
                  <>
                    <Pause size={12} />
                    {C.board.checkpoints(t.steps.filter(s => s.enabled && s.pause_after).length)}
                  </>
                )}
              </small>
            </div>
          ))}
        </div>
        <div className="wf-side-h">
          <History size={15} />
          <h2>{C.workspace.runsHeading}</h2>
          <span className="dim">{data.runs.length}</span>
        </div>
        <div className="wf-list">
          {!data.runs.length && <span className="dim help">{C.board.noRuns}</span>}
          {data.runs.map(r => (
            <div
              key={r.id}
              aria-current={run?.id === r.id}
              className="wf-item"
              role="button"
              tabIndex={0}
              onClick={() => openRun(r.id)}
              onKeyDown={activateRow}
            >
              <div className="wt">
                <b>{r.workflow_name}</b>
                <span className={cx('tag', RUN_TAG[r.status])}>{RUN_ZH[r.status]}</span>
                <button
                  className="iconbtn sm"
                  onClick={e => { e.stopPropagation(); void delRun(r.id) }}
                  aria-label={C.workspace.deleteRunAria}
                >
                  <X size={12} />
                </button>
              </div>
              {r.topic && <p>{r.topic}</p>}
              <div className="mini-prog">
                <i style={{ width: `${r.total_steps ? (r.done_steps / r.total_steps) * 100 : 0}%` }} />
              </div>
              <small className="dim">
                {C.workspace.stepProgress(r.done_steps, r.total_steps)}
                {r.final_round_id ? C.workspace.finalRoundSuffix(rid(r.final_round_id)) : ''} · {ago(r.updated_at)}
              </small>
            </div>
          ))}
        </div>
      </div>
      <ResizeHandle panel="wfRail" edge="right" label={C.board.resizeLibrary} />
    </aside>
  )
}
