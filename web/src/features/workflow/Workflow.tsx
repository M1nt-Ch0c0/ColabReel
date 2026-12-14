import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { ArrowDown, ArrowUp, ArrowUpToLine, ChevronDown, ChevronRight, History, LayoutTemplate, Pause, Play, Plus, RotateCcw, Save, Square, Trash2, WandSparkles, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { api, ApiError, media } from '../../api/client'
import type { Proposal, RunShotUpdate, RunStatus, SavedAgentExchange, ShotEdit, ShotField, StepState, WfDef, WfRun, WfStep } from '../../api/types'
import { ago, cx, requestId as newRequestId, rid } from '../../lib/util'
import { useStore } from '../../store/store'
import { Toggle, useConfirm } from '../../ui/Overlay'
import { ResizeHandle } from '../../ui/ResizeHandle'
import { NamePrompt } from '../../ui/NamePrompt'
import { expand, instant } from '../../ui/motion'
import { AGENT_COPY as C, errorCopy, PROPOSAL_FIELD_LABELS, STEP_OUTPUT_COPY } from './agentCopy'
import { WorkflowProposal } from './ProposalCard'
import { WorkflowBoard, useWorkflowSelection } from './WorkflowBoard'
import { NodeFields, SourceFields } from './NodeFields'
import { activeStepJob, formatJobProgress, NODE_ICONS, STEP_STATUS } from './NodeCanvas'
import type { DraftFiles, RunAction } from './WorkflowAssets'
import { newNode, removeNode } from './workflowGraph'
import type { AgentBinding } from './WorkflowAgent'
import './workbench.css'

const RUN_ZH: Record<RunStatus, string> = { draft: '草稿', running: '运行中', paused: '待审核', done: '已完成', error: '失败', canceled: '已终止' }
const RUN_TAG: Record<RunStatus, string> = { draft: '', running: 'run', paused: 'warn', done: 'ok', error: 'bad', canceled: '' }
type Selection = ReturnType<typeof useWorkflowSelection>

function workflowLink(runId = '', selected = '') {
  if (location.protocol === 'file:') return
  const url = new URL(location.href)
  if (runId) url.searchParams.set('workflow', runId)
  else url.searchParams.delete('workflow')
  if (selected && runId) url.searchParams.set('node', selected)
  else url.searchParams.delete('node')
  if (url.href !== location.href) history.replaceState(history.state, '', url)
}

type CarriedChat = { fromKey: string; exchanges: SavedAgentExchange[] }

function pausedReviewStepId(run?: WfRun): string | null {
  if (!run || run.status !== 'paused') return null
  const steps = run.workflow.steps
  const byReason = steps.find(s =>
    run.step_states[s.id]?.status === 'done' && !!run.pause_reason?.includes(`「${s.name}」`)
  )
  if (byReason) return byReason.id
  const pauseDone = steps.filter(s => s.pause_after && run.step_states[s.id]?.status === 'done')
  if (pauseDone.length) {
    return pauseDone.reduce((best, s) => {
      const tBest = run.step_states[best.id]?.finished_at ?? 0
      const tCur = run.step_states[s.id]?.finished_at ?? 0
      return tCur >= tBest ? s : best
    }).id
  }
  const hasPending = steps.some(s => run.step_states[s.id]?.status === 'pending')
  if (hasPending) {
    const doneSteps = steps.filter(s => run.step_states[s.id]?.status === 'done')
    if (doneSteps.length) {
      return doneSteps.reduce((best, s) => {
        const tBest = run.step_states[best.id]?.finished_at ?? 0
        const tCur = run.step_states[s.id]?.finished_at ?? 0
        return tCur >= tBest ? s : best
      }).id
    }
  }
  return null
}

export function WorkflowWorkspace() {
  const data = useStore(s => s.wfData)
  const run = useStore(s => s.wfRun)
  const loadWf = useStore(s => s.loadWf)
  const setRun = useStore(s => s.setWfRun)
  // 模板在本地编辑，保存草稿或运行后才会写入记录。
  const [draft, setDraft] = useState<WfDef | null>(null)
  const [library, setLibrary] = useState(false)
  const [carriedChat, setCarriedChat] = useState<(CarriedChat & { runId: string }) | null>(null)
  const selection = useWorkflowSelection()
  const opened = useRef(0)
  const openTpl = (d: WfDef, withAgent = false) => {
    opened.current++
    selection.select('')
    selection.setAgentOpen(withAgent)
    setCarriedChat(null)
    setRun(null); setDraft(d); setLibrary(false); workflowLink()
  }
  const activeStatus = useStore(s => s.status?.workflow_active?.status)
  const activeId = useStore(s => s.status?.workflow_active?.id)
  const toast = useStore(s => s.toast)

  const openRun = async (id: string, handoff?: CarriedChat) => {
    const version = ++opened.current
    try {
      const r = await api.wf.run(id)
      if (opened.current === version) {
        const params = new URLSearchParams(location.search)
        const idToSelect = params.get('workflow') === id ? params.get('node') || '' : ''
        const selectedId = r.run.workflow.steps.some(s => s.id === idToSelect) ? idToSelect : ''
        selection.select(selectedId)
        setCarriedChat(handoff ? { runId: r.run.id, ...handoff } : null)
        setDraft(null); setRun(r.run); setLibrary(false)
        workflowLink(r.run.id, selectedId)
      }
    } catch (e) { toast(e instanceof Error ? e.message : '打开记录失败', 'err') }
  }
  useEffect(() => {
    const version = opened.current
    loadWf().then(() => {
      const state = useStore.getState()
      const id = new URLSearchParams(location.search).get('workflow') || state.status?.workflow_active?.id || state.wfData?.runs[0]?.id
      if (id && !state.wfRun && opened.current === version) void openRun(id)
    })
    return () => { opened.current++ }
  }, [loadWf]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (run) workflowLink(run.id, run.workflow.steps.some(s => s.id === selection.selected) ? selection.selected : '')
  }, [run?.id, run?.workflow.steps, selection.selected])
  useEffect(() => () => { if (useStore.getState().workspace !== 'workflow') workflowLink() }, [])

  useEffect(() => {
    if (!run || run.status !== 'running') return
    let fetching = false
    let active = true
    const id = setInterval(async () => {
      if (fetching) return
      fetching = true
      try {
        const r = await api.wf.run(run.id)
        if (!active || useStore.getState().wfRun?.id !== run.id) return
        setRun(r.run)
        if (r.run.status !== 'running') {
          loadWf()
          if (r.run.status === 'done') toast('工作流完成，成片已存入作品库', 'ok')
          else if (r.run.status === 'paused') toast(r.run.pause_reason || '已暂停，检查后继续', '')
          else if (r.run.status === 'error') toast(r.run.error || '工作流失败', 'err')
        }
      } catch (e) { if (active) toast(e instanceof Error ? e.message : '读取工作流失败', 'err') }
      finally { fetching = false }
    }, 1200)
    return () => { active = false; clearInterval(id) }
  }, [run?.id, run?.status]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!run || activeId !== run.id || activeStatus === run.status || run.status === 'running') return
    let active = true
    api.wf.run(run.id).then(r => { if (active) setRun(r.run) })
      .catch(e => { if (active) toast(e.message, 'err') })
    return () => { active = false }
  }, [activeId, activeStatus, run?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="wf" data-library-open={library}>
      <button className="wf-mobile-library btn sm ghost" aria-expanded={library} onClick={() => setLibrary(value => !value)}>
        <ChevronDown size={13} />{C.board.library}
      </button>
      <WfSidebar draft={draft} onOpen={openTpl} openRun={openRun} />
      <div className="wf-main" key={run?.id ?? draft?.id ?? 'start'}>
        {!data ? <div className="empty"><span className="spinner" /></div>
          : run ? <RunCanvas key={run.id} run={run} openRun={openRun} selection={selection} carriedChat={carriedChat?.runId === run.id ? carriedChat : null} />
          : draft ? <DraftCanvas key={opened.current} tpl={draft} openRun={openRun} selection={selection} /> : (
            <section className="wf-start">
              <h2>{C.board.create}</h2>
              <p>{C.board.begin}</p>
              {data.builtin.map(template => (
                <button className="wf-example" key={template.id} onClick={() => openTpl(structuredClone(template))}>
                  <span className="wf-example-title">{template.name}<ChevronRight size={16} /></span>
                  <span className="wf-example-nodes">
                    {template.steps.map(step => {
                      const Icon = NODE_ICONS[step.type]
                      return <span key={step.id} title={step.name}><Icon size={15} />{C.board.nodeTypes[step.type]}</span>
                    })}
                  </span>
                </button>
              ))}
              <div className="row wrap wf-create">
                <button className="btn" onClick={() => openTpl(blank())}><Plus size={15} />{C.board.blank}</button>
                <button className="btn" onClick={() => openTpl(blank(), true)}><WandSparkles size={15} />{C.board.withAgent}</button>
              </div>
            </section>
          )}
      </div>
    </div>
  )
}

interface OutputEditor {
  change: (stepId: string, shot: OutputShot, field: EditablePrompt, text: string) => void
  flush: () => Promise<boolean>
  receive: (update: RunShotUpdate, output?: Record<string, unknown>) => void
  flashes: Record<string, number>
  clearFlash: (key: string, version: number) => void
  selectShot: (stepId: string, id: string, n: number) => void
}
type EditablePrompt = 'keyframe_prompt' | 'video_prompt'
type OutputShot = Partial<Record<ShotField, string>> & {
  shot_id: string; generation: number; field_versions: Partial<Record<ShotField, number>>
  title?: string; index?: number; scene_index?: number
}
const outputKey = (id: string, field: ShotField) => id + ':' + field

function blank(): WfDef {
  return { id: '', builtin: false, name: '未命名工作流', description: '', steps: [] }
}

function WorkflowTopic({ value, onChange, disabled }: { value: string; onChange: (topic: string) => void; disabled?: boolean }) {
  return <label className="wf-topic">
    <span>{C.board.topic}</span>
    <textarea rows={2} value={value} disabled={disabled} placeholder={C.board.topicHint} onChange={e => onChange(e.target.value)} />
  </label>
}

function StepIcon({ type }: { type: WfStep['type'] }) {
  const Icon = NODE_ICONS[type]
  return <Icon size={14} />
}

function jumpToSection(id: 'workflow-graph' | 'workflow-details') {
  const heading = document.getElementById(id)
  heading?.focus({ preventScroll: true })
  heading?.scrollIntoView({ block: 'start' })
}

function StepHeading() {
  return <div className="wf-step-heading">
    <h3 id="workflow-details" tabIndex={-1}>{C.board.details}</h3>
    <button className="btn sm ghost" onClick={() => jumpToSection('workflow-graph')}>
      <ArrowUpToLine size={14} />{C.board.back}
    </button>
  </div>
}

function DraftCanvas({ tpl, openRun, selection }: { tpl: WfDef; openRun: (id: string, handoff?: CarriedChat) => void; selection: Selection }) {
  const data = useStore(s => s.wfData)!
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const [wf, setWf] = useState(tpl)
  const [files, setFiles] = useState<Record<string, File[]>>({})
  const [requestId] = useState(newRequestId)
  const attempted = useRef(false)
  const [topic, setTopic] = useState(tpl.default_topic || '')
  const [pending, setPending] = useState<'save' | 'run' | null>(null)
  const starting = pending !== null
  const setSteps = (steps: WfStep[]) => setWf({ ...wf, steps })
  const local = (id: string): DraftFiles => ({ files: files[id] || [], change: next => setFiles(all => ({ ...all, [id]: next })) })
  const remove = (id: string) => {
    setWf(removeNode(wf, id, data.step_catalog))
    setFiles(all => { const next = { ...all }; delete next[id]; return next })
    if (selection.selected === id) selection.select('')
  }
  const addStep = (type: WfStep['type']) => {
    const step = newNode(data.step_catalog.find(c => c.type === type)!, wf.steps)
    setSteps([...wf.steps, step])
    selection.select(step.id)
  }
  const start = async (execute = true) => {
    setPending(execute ? 'run' : 'save')
    try {
      const retry = attempted.current
      attempted.current = true
      const { run } = await api.wf.createRun({ workflow: wf, topic, request_id: requestId })
      if (run.status !== 'draft') { setRun(run); await loadWf(); return }
      // An interrupted upload can be retried on this same run, including after a lost response.
      if (retry) await api.wf.update(run.id, { topic, workflow: wf })
      const selectedFiles = new Set<string>()
      for (const step of wf.steps) {
        for (const file of files[step.id] || []) {
          const upload = await api.wf.uploadAsset(run.id, file, step.id)
          selectedFiles.add(upload.filename)
        }
      }
      if (retry) {
        // A previous partial submit may contain a file removed from the local draft.
        for (const step of run.workflow.steps.filter(s => s.type === 'asset_input')) {
          for (const filename of step.config.asset_files || []) {
            if (!selectedFiles.has(filename)) await api.wf.deleteAsset(run.id, filename)
          }
        }
      }
      setRun(execute ? (await api.wf.start(run.id, undefined, true)).run : (await api.wf.run(run.id)).run)
      await loadWf()
      if (!execute) { toast(C.toast.saved, 'ok'); return }
      toast(`「${wf.name}」已开始运行`, 'ok')
    } catch (e) {
      await loadWf()
      toast(e instanceof ApiError && e.code ? errorCopy(e.code).text : e instanceof Error ? e.message : (execute ? '启动工作流失败' : '保存草稿失败'), 'err')
    }
    finally { setPending(null) }
  }
  return (
    <div className="run" inert={starting}>
      <div className="run-head glass">
        <div className="row between">
          <div className="run-title"><h2>{wf.name}</h2><span className="tag">未保存</span><span className="dim tabular">{wf.steps.length} 步</span></div>
          <span className="grow" />
          <button className="btn sm ghost" disabled={starting || !wf.steps.length} onClick={() => void start(false)}>{pending === 'save' ? <><span className="spinner" />正在保存</> : <><Save size={13} />{C.board.saveDraft}</>}</button>
          <button className="btn sm primary" disabled={starting || !wf.steps.some(s => s.enabled)} onClick={() => void start()}>
            {pending === 'run' ? <><span className="spinner" />正在启动</> : <><Play size={13} />{C.agent.run.start}</>}
          </button>
        </div>
        {wf.description && <p className="dim">{wf.description}</p>}
        <WorkflowTopic value={topic} onChange={setTopic} />
      </div>
      <WorkflowBoard selection={selection} change={setWf} local={local} remove={remove} binding={{
        editor: { workflow: wf, topic }, draftId: requestId, locked: starting, openRun,
        apply: async next => {
          setFiles(all => Object.fromEntries(Object.entries(all).filter(([id]) => next.workflow.steps.some(s => s.id === id && s.type === 'asset_input'))))
          setWf(next.workflow); setTopic(next.topic); return next
        }, run: () => void start(),
      }} />
      {!!wf.steps.length && <StepHeading />}
      <ul className="workflow-step-details" aria-label={C.board.details}>
        {wf.steps.map((step, i) => (
          <StepCard key={step.id} draft={wf} step={step} idx={i} select={selection.select}
            local={local(step.id)}
            onChange={next => setSteps(wf.steps.map(x => x.id === step.id ? next : x))}
            onMove={d => { const j = i + d; if (j < 0 || j >= wf.steps.length) return; const a = [...wf.steps]; [a[i], a[j]] = [a[j], a[i]]; setSteps(a) }}
            onRemove={() => remove(step.id)} />
        ))}
      </ul>
      <div className="add-step glass">
        <span className="lbl">添加步骤</span>
        <div className="chips">{data.step_catalog.map(c => <button key={c.type} className="chip" disabled={wf.steps.length >= 16} title={c.hint} onClick={() => addStep(c.type)}><StepIcon type={c.type} />{c.label}</button>)}</div>
      </div>
    </div>
  )
}

function activateRow(event: KeyboardEvent<HTMLDivElement>) {
  if (event.target !== event.currentTarget || (event.key !== 'Enter' && event.key !== ' ')) return
  event.preventDefault()
  event.currentTarget.click()
}

function WfSidebar({ draft, onOpen, openRun }: { draft: WfDef | null; onOpen: (d: WfDef, withAgent?: boolean) => void; openRun: (id: string, handoff?: CarriedChat) => void }) {
  const data = useStore(s => s.wfData)
  const run = useStore(s => s.wfRun)
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const ask = useConfirm(s => s.ask)
  if (!data) return <aside className="wf-side glass" />
  const delRun = async (id: string) => {
    if (!(await ask({ title: '删除这条运行记录？', body: '已生成的作品仍保留在作品库。', ok: '删除', danger: true }))) return
    try { await api.wf.deleteRun(id); if (run?.id === id) setRun(null); await loadWf() } catch (e) { toast(e instanceof Error ? e.message : '删除失败', 'err') }
  }
  const delTpl = async (id: string) => {
    if (!(await ask({ title: '删除这个模板？', ok: '删除', danger: true }))) return
    await api.wf.deleteTemplate(id); loadWf()
  }
  return (
    <aside className="wf-side glass" aria-label={C.board.library}>
      <div className="wf-side-scroll">
        <button className="btn" onClick={() => onOpen(blank())}><Plus size={15} />{C.board.blank}</button>
        {(!draft || run) && <button className="btn ghost" onClick={() => onOpen(blank(), true)}><WandSparkles size={15} />{C.board.withAgent}</button>}
        <div className="wf-side-h"><LayoutTemplate size={15} /><h2>模板</h2><span className={cx('tag', data.ffmpeg_available ? 'ok' : 'warn')}>FFmpeg {data.ffmpeg_available ? '就绪' : '未安装'}</span></div>
        <div className="wf-list">
          {[...data.builtin, ...data.custom].map(t => (
            <div key={t.id} aria-current={!run && draft?.id === t.id} className="wf-item" role="button" tabIndex={0}
              onClick={() => onOpen(structuredClone(t))} onKeyDown={activateRow}>
              <div className="wt"><b>{t.name}</b>{t.builtin ? <span className="tag">内置</span> : <button className="iconbtn sm" onClick={e => { e.stopPropagation(); delTpl(t.id) }} aria-label="删除模板"><X size={12} /></button>}</div>
              {t.description && <p>{t.description}</p>}
              <small className="dim">{t.steps.length} 步 {t.steps.some(s => s.enabled && s.pause_after) &&
                <><Pause size={12} />{C.board.checkpoints(t.steps.filter(s => s.enabled && s.pause_after).length)}</>}</small>
            </div>
          ))}
        </div>
        <div className="wf-side-h"><History size={15} /><h2>运行记录</h2><span className="dim">{data.runs.length}</span></div>
        <div className="wf-list">
          {!data.runs.length && <span className="dim help">{C.board.noRuns}</span>}
          {data.runs.map(r => (
            <div key={r.id} aria-current={run?.id === r.id} className="wf-item" role="button" tabIndex={0}
              onClick={() => openRun(r.id)} onKeyDown={activateRow}>
              <div className="wt"><b>{r.workflow_name}</b><span className={cx('tag', RUN_TAG[r.status])}>{RUN_ZH[r.status]}</span>
                <button className="iconbtn sm" onClick={e => { e.stopPropagation(); delRun(r.id) }} aria-label="删除记录"><X size={12} /></button></div>
              {r.topic && <p>{r.topic}</p>}
              <div className="mini-prog"><i style={{ width: `${r.total_steps ? r.done_steps / r.total_steps * 100 : 0}%` }} /></div>
              <small className="dim">{r.done_steps}/{r.total_steps} 步{r.final_round_id ? ` · 成片 ${rid(r.final_round_id)}` : ''} · {ago(r.updated_at)}</small>
            </div>
          ))}
        </div>
      </div>
      <ResizeHandle panel="wfRail" edge="right" label={C.board.resizeLibrary} />
    </aside>
  )
}

function RunCanvas({ run, openRun, selection, carriedChat }: { run: WfRun; openRun: (id: string, handoff?: CarriedChat) => void; selection: Selection; carriedChat?: CarriedChat | null }) {
  const data = useStore(s => s.wfData)!
  const setRun = useStore(s => s.setWfRun)
  const loadWf = useStore(s => s.loadWf)
  const toast = useStore(s => s.toast)
  const appStatus = useStore(s => s.status)
  const [topic, setTopic] = useState(run.topic)
  const [savingTpl, setSavingTpl] = useState(false)
  const [logOpen, setLogOpen] = useState(false)
  const [reviewExpandSeq, setReviewExpandSeq] = useState(0)
  const timer = useRef(0)
  const pending = useRef(new Map<string, () => Promise<unknown>>())
  const writing = useRef<Promise<boolean> | null>(null)
  const outputEdits = useRef(new Map<string, ShotEdit>())
  const [flashes, setFlashes] = useState<Record<string, number>>({})
  const flashSeq = useRef(0)
  const reducedMotion = useReducedMotion()
  const [acting, setActing] = useState(false)
  const [configSave, setConfigSave] = useState<'saved' | 'pending' | 'saving' | 'error'>('saved')
  const running = run.status === 'running'
  useEffect(() => { if (!running) setTopic(run.topic) }, [run.topic]) // eslint-disable-line react-hooks/exhaustive-deps

  const flush = async () => {
    clearTimeout(timer.current)
    // Blur, autosave and execution actions share the same in-flight request.
    // Keep a failed or superseded edit until its latest value is acknowledged.
    while (pending.current.size || writing.current) {
      if (!writing.current) {
        const [key, write] = pending.current.entries().next().value!
        writing.current = write().then(() => {
          if (pending.current.get(key) === write) pending.current.delete(key)
          return true
        }, error => {
          toast(error instanceof ApiError && !error.code ? error.message : errorCopy(error instanceof ApiError ? error.code : undefined).text, 'err')
          return false
        }).finally(() => { writing.current = null })
      }
      if (!(await writing.current)) return false
    }
    return true
  }
  const scheduleSave = () => {
    clearTimeout(timer.current)
    timer.current = window.setTimeout(() => { void flush() }, 450)
  }
  const save = (next: Partial<Pick<WfRun, 'topic' | 'workflow'>>) => {
    const current = useStore.getState().wfRun
    if (current?.id !== run.id) return
    const merged = { ...current, ...next }
    if (next.workflow) {
      for (const s of current.workflow.steps) {
        if (!merged.workflow.steps.some(step => step.id === s.id)) {
          const prefix = 'output:' + s.id + ':'
          for (const key of outputEdits.current.keys()) if (key.startsWith(prefix)) {
            pending.current.delete(key)
            outputEdits.current.delete(key)
          }
        }
      }
    }
    setConfigSave('pending')
    pending.current.set('config', async () => {
      setConfigSave('saving')
      const { run: saved } = await api.wf.update(run.id, { topic: merged.topic, workflow: merged.workflow }).catch(error => {
        setConfigSave('error')
        throw error
      })
      const latest = useStore.getState().wfRun
      if (latest?.id !== run.id || latest.workflow !== merged.workflow || latest.topic !== merged.topic) return
      // A shot may have been edited while the config request was in flight.
      const states = { ...saved.step_states }
      for (const step of saved.workflow.steps) {
        if (Array.from(outputEdits.current.keys()).some(key => key.startsWith('output:' + step.id + ':'))) {
          states[step.id] = latest.step_states[step.id]
        }
      }
      setRun({ ...saved, step_states: states })
      setConfigSave('saved')
    })
    setRun(merged)
    scheduleSave()
  }
  const receiveOutput = (update: RunShotUpdate, output?: Record<string, unknown>, animate = true) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== update.run_id) return
    const state = current.step_states[update.step_id]
    const list = Array.isArray(state?.output.scenes) ? 'scenes' : 'items'
    const rows = state?.output[list] as OutputShot[] | undefined
    if (!state || !Array.isArray(rows)) return
    const snapshot = Array.isArray(output?.[list]) ? output[list] as OutputShot[] : undefined
    const rendered = snapshot?.length && (snapshot[0].generation > (rows[0]?.generation ?? 0)) ? snapshot : rows
    const acknowledged = new Map(update.changes.map(change => [outputKey(change.shot_id, change.field), change.version]))
    const highlight: Record<string, number> = {}
    const next = rendered.map(row => {
      let result = row
      const remote = snapshot?.find(shot => shot.shot_id === row.shot_id && shot.generation === row.generation)
      const changes = remote ? (Object.entries(remote.field_versions) as [ShotField, number][])
        .map(([field, version]) => ({ field, version, value: remote[field] ?? '' }))
        : update.changes.filter(change => row.shot_id === change.shot_id && row.generation === change.generation)
      for (const { field, version, value } of changes) {
        if ((result.field_versions[field] ?? 0) >= version) continue
        const key = outputKey(row.shot_id, field)
        const committed = acknowledged.get(key) === version
        const dirty = outputEdits.current.has('output:' + update.step_id + ':' + key)
        if (dirty && (animate || !committed)) continue
        result = {
          ...result, ...(!dirty ? { [field]: value } : {}), field_versions: { ...result.field_versions, [field]: version },
        }
        if (animate && committed && !reducedMotion) highlight[key] = ++flashSeq.current
      }
      return result
    })
    if (next.some((item, i) => item !== rows[i])) setRun({
      ...current, step_states: { ...current.step_states, [update.step_id]: { ...state, output: { ...state.output, [list]: next } } },
    })
    if (Object.keys(highlight).length) {
      setFlashes(prior => ({ ...prior, ...highlight }))
      window.setTimeout(() => {
        for (const [key, version] of Object.entries(highlight)) clearFlash(key, version)
      }, 900)
    }
  }
  const clearFlash = (key: string, version: number) => setFlashes(items => {
    if (items[key] !== version) return items
    const next = { ...items }
    delete next[key]
    return next
  })
  const editOutput: OutputEditor['change'] = (stepId, shot, field, text) => {
    const current = useStore.getState().wfRun
    if (!current || current.id !== run.id) return
    const state = current.step_states[stepId]
    const list = field === 'keyframe_prompt' ? 'scenes' : 'items'
    const rows = state?.output[list] as OutputShot[] | undefined
    const row = rows?.find(item => item.shot_id === shot.shot_id)
    if (!row || row[field] === text) return
    const key = 'output:' + stepId + ':' + outputKey(row.shot_id, field)
    const version = outputEdits.current.get(key)?.expected_version ?? row.field_versions[field]
    if (!version) return
    const edit = { shot_id: row.shot_id, field, generation: row.generation, expected_version: version, value: text }
    outputEdits.current.set(key, edit)
    pending.current.set(key, async () => {
      const sent = outputEdits.current.get(key)
      if (!sent) return
      const result = await api.wf.saveShotEdits(run.id, stepId, [sent]).catch(async error => {
        if (error instanceof ApiError && error.code === 'shot_conflict') {
          const { run: saved } = await api.wf.run(run.id)
          outputEdits.current.delete(key)
          pending.current.delete(key)
          receiveOutput({ run_id: run.id, step_id: stepId, changes: [] }, saved.step_states[stepId]?.output, false)
        }
        throw error
      })
      const queued = outputEdits.current.get(key)
      if (queued === sent) outputEdits.current.delete(key)
      else if (queued && result.applied[0] && queued.generation === sent.generation) {
        outputEdits.current.set(key, { ...queued, expected_version: result.applied[0].version })
      }
      receiveOutput(result.run_updated, result.step_output, false)
      toast(C.toast.saved, 'ok')
    })
    const edited = rows!.map(item => item === row ? { ...item, [field]: text } : item)
    setRun({ ...current, step_states: { ...current.step_states, [stepId]: { ...state, output: { ...state.output, [list]: edited } } } })
    scheduleSave()
  }
  const setSteps = (steps: WfStep[]) => save({ workflow: { ...run.workflow, steps } })
  const act: RunAction = async (fn, msg) => {
    setActing(true)
    try {
      if (!running && !(await flush())) return
      const r = await fn()
      if (useStore.getState().wfRun?.id === run.id) setRun(r.run)
      await loadWf()
      if (msg) toast(msg, 'ok')
    } catch (e) { toast(e instanceof Error ? e.message : '操作失败', 'err') }
    finally { setActing(false) }
  }
  const remove = (id: string) => {
    save({ workflow: removeNode(run.workflow, id, data.step_catalog) })
    if (selection.selected === id) selection.select('')
  }
  const addStep = (type: WfStep['type']) => {
    const step = newNode(data.step_catalog.find(c => c.type === type)!, run.workflow.steps)
    setSteps([...run.workflow.steps, step])
    selection.select(step.id)
  }
  const saveTpl = async (name: string) => {
    try {
      await api.wf.saveTemplate({
        name,
        description: run.workflow.description,
        default_topic: topic,
        steps: run.workflow.steps,
        ...(run.workflow.variables ? { variables: run.workflow.variables } : {}),
      })
      toast('已存为模板', 'ok'); loadWf()
    }
    catch (e) { toast(e instanceof Error ? e.message : '保存失败', 'err') }
    setSavingTpl(false)
  }
  const done = run.workflow.steps.filter(s => ['done', 'skipped'].includes(run.step_states[s.id]?.status)).length
  const applyAgent: AgentBinding['apply'] = async (next, revision) => {
    setActing(true)
    try {
      const saved = (await api.wf.update(run.id, { ...next, if_revision: revision ?? undefined })).run
      if (useStore.getState().wfRun?.id === run.id) { setTopic(saved.topic); setRun(saved) }
      await loadWf()
      return { topic: saved.topic, workflow: saved.workflow }
    } finally { setActing(false) }
  }
  const refreshAgent = async () => {
    if (pending.current.size || writing.current) return
    const latest = useStore.getState().wfRun
    const saved = (await api.wf.run(run.id)).run
    if (useStore.getState().wfRun === latest && latest?.id === run.id && !pending.current.size) {
      setTopic(saved.topic)
      setRun(saved)
      return { topic: saved.topic, workflow: saved.workflow }
    }
  }
  const runAgent: AgentBinding['run'] = action => act(() =>
    action.step_id ? api.wf.retry(run.id, action.step_id, action.single_step)
      : run.status === 'paused' ? api.wf.resume(run.id)
        : api.wf.start(run.id))
  const finalRid = [...run.workflow.steps].reverse().map(s => run.step_states[s.id]?.output?.final_round_id).find(Boolean) as string | undefined
  const reviewStepId = pausedReviewStepId(run)
  const activeStep = running
    ? run.workflow.steps.find(s => run.step_states[s.id]?.status === 'running' || run.current_step_id === s.id)
    : undefined
  const activeJob = activeStep ? activeStepJob(activeStep, appStatus, run.id) : null
  const activeProgressText = running
    ? (formatJobProgress(activeJob?.progress) || (activeStep ? run.step_states[activeStep.id]?.progress : '') || '')
    : ''

  return (
    <div className="run" inert={acting}>
      <div className="run-head glass">
        <div className="row between">
          <div className="run-title">
            <h2>{run.workflow.name}</h2>
            <span className={cx('tag', RUN_TAG[run.status])}>{RUN_ZH[run.status]}</span>
            <span className="dim tabular">{done}/{run.workflow.steps.length} 步</span>
            {activeProgressText && <span className="tag run tabular" title={activeProgressText}>{activeProgressText}</span>}
          </div>
          <span className="grow" />
          {configSave !== 'saved' && !running && <button className="btn sm ghost" disabled={configSave === 'saving'} onClick={() => void flush()}>
            <Save size={13} />{configSave === 'saving' ? '正在保存' : configSave === 'error' ? '重新保存' : '保存修改'}
          </button>}
          <button className="btn sm ghost" onClick={() => setLogOpen(v => !v)}>日志 {run.logs.length}</button>
          <button className="btn sm ghost" onClick={() => setSavingTpl(true)} disabled={running}><Save size={13} />存为模板</button>
          {running ? <button className="btn sm danger" onClick={() => act(() => api.wf.cancel(run.id), '已终止')}><Square size={13} />终止</button>
            : run.status === 'paused' ? <button className="btn sm primary" onClick={() => act(() => api.wf.resume(run.id))}><Play size={13} />继续</button>
            : <button className="btn sm primary" onClick={() => act(() => api.wf.start(run.id), '开始执行')}><Play size={13} />{run.status === 'done' ? '重新运行' : '运行'}</button>}
        </div>
        {run.workflow.description && <p className="dim">{run.workflow.description}</p>}
        <WorkflowTopic value={topic} disabled={running} onChange={value => { setTopic(value); save({ topic: value }) }} />
        <div className="run-prog" role="progressbar" aria-label={run.workflow.name} aria-valuenow={done} aria-valuemax={run.workflow.steps.length}><i style={{ width: `${done / Math.max(1, run.workflow.steps.length) * 100}%` }} /></div>
        {run.status === 'paused' && run.pause_reason && <div className="warnbox wf-review">
          <Pause size={14} /><span>{run.pause_reason}</span>
          <button className="btn sm" onClick={() => {
            if (reviewStepId) {
              selection.select(reviewStepId)
              setReviewExpandSeq(v => v + 1)
              const el = document.getElementById('workflow-step-' + reviewStepId)
              if (el) {
                el.focus({ preventScroll: true })
                el.scrollIntoView({ block: 'start' })
                return
              }
            }
            jumpToSection('workflow-details')
          }}>
            {C.board.review}<ChevronRight size={13} />
          </button>
        </div>}
        {run.status === 'error' && run.error && <div className="warnbox bad">{run.error}</div>}
        {finalRid && <FinalCut id={finalRid} />}
        <AnimatePresence>{logOpen && <motion.pre className="logbox sm" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}>{run.logs.join('\n')}</motion.pre>}</AnimatePresence>
      </div>

      <WorkflowBoard selection={selection} run={run} onAct={act} remove={remove} change={workflow => save({ workflow })} binding={{
        editor: { workflow: run.workflow, topic }, runId: run.id, status: run.status, locked: acting,
        beforeSend: flush, apply: applyAgent, refresh: refreshAgent, openRun, carriedChat, run: runAgent, onShotUpdate: receiveOutput,
      }} />
      <StepHeading />
      <ul className="workflow-step-details" aria-label={C.board.details}>
        {run.workflow.steps.map((s, i) => (
          <StepCard key={s.id} run={run} step={s} idx={i} state={run.step_states[s.id]}
            pausedTarget={reviewStepId === s.id} expandSignal={reviewExpandSeq}
            select={selection.select} onChange={st => setSteps(run.workflow.steps.map(x => x.id === s.id ? st : x))}
            onMove={d => { const a = [...run.workflow.steps]; const j = i + d; if (j < 0 || j >= a.length) return; [a[i], a[j]] = [a[j], a[i]]; setSteps(a) }}
            onRemove={() => remove(s.id)}
            onAct={act} outputEditor={{ change: editOutput, flush, receive: receiveOutput,
              flashes, clearFlash, selectShot: selection.selectShot }} />
        ))}
      </ul>
      {!running && (
        <div className="add-step glass">
          <span className="lbl">添加步骤</span>
          <div className="chips">{data.step_catalog.map(c => <button key={c.type} className="chip" disabled={run.workflow.steps.length >= 16} title={c.hint} onClick={() => addStep(c.type)}><StepIcon type={c.type} />{c.label}</button>)}</div>
        </div>
      )}
      {savingTpl && <NamePrompt title="存为模板" initial={run.workflow.name} onClose={() => setSavingTpl(false)} onSubmit={saveTpl} />}
    </div>
  )
}

function FinalCut({ id }: { id: string }) {
  const r = useStore(s => s.rounds.find(x => x.id === id))
  const setWs = useStore(s => s.setWorkspace)
  const setViewing = useStore(s => s.setViewing)
  if (!r) return null
  return (
    <div className="final-cut">
      <img src={media.thumb(r)} alt="" />
      <div><b>成片 {rid(id)}</b><span className="dim">{r.duration_s ? `${r.duration_s} 秒 · ` : ''}{r.width}×{r.height}</span></div>
      <span className="grow" />
      <button className="btn sm" onClick={() => { setWs('video'); setViewing(id) }}>在舞台查看</button>
    </div>
  )
}

function StepCard({ run, step, idx, state, pausedTarget, expandSignal, onChange, onMove, onRemove, onAct, outputEditor, draft, local, select }: {
  run?: WfRun; step: WfStep; idx: number; state?: StepState; pausedTarget?: boolean; expandSignal?: number
  onChange: (s: WfStep) => void; onMove: (d: number) => void; onRemove: () => void
  onAct?: RunAction; outputEditor?: OutputEditor; local?: DraftFiles
  draft?: { steps: WfStep[] }
  select: (id: string) => void
}) {
  const Icon = NODE_ICONS[step.type]
  const catLabel = useStore(s => s.wfData?.step_catalog.find(c => c.type === step.type)?.label)
  const appStatus = useStore(s => s.status)
  const st = state?.status || 'pending'
  const [open, setOpen] = useState(st === 'error' || st === 'running' || run?.current_step_id === step.id || !!pausedTarget)
  const running = run?.status === 'running'
  const hasOut = state && Object.keys(state.output || {}).length > 0
  const steps = run?.workflow.steps || draft?.steps || []
  const activeJob = st === 'running' ? activeStepJob(step, appStatus, run?.id) : null
  const jobProgress = activeJob?.progress
  const jobProgressText = formatJobProgress(jobProgress)
  useEffect(() => {
    if (st === 'running' || st === 'error' || run?.current_step_id === step.id || pausedTarget) setOpen(true)
  }, [st, run?.current_step_id, step.id, pausedTarget])
  useEffect(() => {
    if (expandSignal && pausedTarget) setOpen(true)
  }, [expandSignal, pausedTarget])
  return (
    <motion.li layout="position" className={cx('step', `s-${st}`, !step.enabled && 'off')}>
      <div className="step-card glass">
        <div className="step-h" id={'workflow-step-' + step.id} role="button" tabIndex={0} aria-expanded={open}
          onClick={() => { select(step.id); setOpen(value => !value) }} onKeyDown={event => {
            if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); select(step.id); setOpen(value => !value) }
          }}>
          <span className="node-icon"><Icon size={16} /></span>
          <div className="step-t"><b>{step.name}</b><small className="dim">{catLabel} · {step.id}{state?.progress ? ` · ${state.progress}` : ''}{jobProgressText ? ` · ${jobProgressText}` : ''}</small></div>
          <span className="grow" />
          {step.pause_after && <span className="tag">完成后暂停</span>}
          <span className={cx('tag', st === 'done' ? 'ok' : st === 'running' ? 'run' : st === 'error' ? 'bad' : '')}>{STEP_STATUS[st]}</span>
          <ChevronDown size={15} className={cx('chev', open && 'up')} />
        </div>
        <AnimatePresence initial={false}>
          {open && (
            <motion.div className="step-b" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.22 }}>
              <div className="step-inner">
                {state?.error && <div className="warnbox bad">{state.error}</div>}
                {st === 'running' && (jobProgress || state?.progress) && (
                  <div className="step-live-progress" role="status">
                    <div className="row between">
                      <span>{jobProgressText || state?.progress}</span>
                      {activeJob?.gpu && <span className="dim tabular">{activeJob.gpu}</span>}
                    </div>
                    <div className={cx('bar', jobProgress?.pct == null && 'indet')}>
                      <i style={{ width: jobProgress?.pct == null ? undefined : `${jobProgress.pct}%` }} />
                    </div>
                  </div>
                )}
                <div className="row wrap" inert={running}>
                  <input type="text" className="step-name" value={step.name} disabled={running} onChange={e => onChange({ ...step, name: e.target.value })} aria-label="步骤名" />
                  <Toggle on={step.enabled} onChange={v => onChange({ ...step, enabled: v })}>启用</Toggle>
                  <Toggle on={step.pause_after} onChange={v => onChange({ ...step, pause_after: v })}>完成后暂停</Toggle>
                </div>
                <SourceFields step={step} steps={steps} disabled={running} onChange={onChange} />
                <NodeFields run={run} step={step} disabled={running} onChange={onChange} local={local} onAct={onAct} />
                {run && hasOut && outputEditor && <StepOutput run={run} step={step} state={state!} disabled={running} editor={outputEditor} />}
                <div className="row wrap step-actions">
                  {run && <><button className="btn sm" disabled={running} onClick={() => onAct!(() => api.wf.retry(run.id, step.id, true), '只跑这一步')}><RotateCcw size={13} />只跑这一步</button>
                  <button className="btn sm" disabled={running} onClick={() => onAct!(() => api.wf.retry(run.id, step.id, false), '从这一步往后跑')}><Play size={13} />从这里往后跑</button></>}
                  <span className="grow" />
                  <button className="iconbtn sm" disabled={running || idx === 0} onClick={() => onMove(-1)} aria-label="上移"><ArrowUp size={14} /></button>
                  <button className="iconbtn sm" disabled={running || idx === steps.length - 1} onClick={() => onMove(1)} aria-label="下移"><ArrowDown size={14} /></button>
                  <button className="iconbtn sm" disabled={running || (!!run && steps.length === 1)} onClick={onRemove} aria-label="删除步骤"><Trash2 size={14} /></button>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.li>
  )
}

function StepOutput({ run, step, state, disabled, editor }: {
  run: WfRun; step: WfStep; state: StepState; disabled: boolean; editor: OutputEditor
}) {
  const rounds = useStore(s => s.rounds)
  const out = state.output
  const script = step.type === 'llm_script'
  const video = step.type === 'h3_prompt'
  const entries = script ? out.scenes : video ? out.items : undefined
  const thumbs = (ids: string[]) => (
    <div className="out-grid">{ids.map(id => { const r = rounds.find(x => x.id === id); return r ? <figure key={id}><img src={media.thumb(r)} alt="" /><figcaption>{rid(id)}</figcaption></figure> : <figure key={id} className="missing"><figcaption>{rid(id)}</figcaption></figure> })}</div>
  )
  if (Array.isArray(entries)) return <ShotOutputs runId={run.id} stepId={step.id} shots={entries}
    field={script ? 'keyframe_prompt' : 'video_prompt'} styleBible={script ? out.style_bible : undefined}
    disabled={disabled} editor={editor} />
  return (
    <div className="step-out">
      <span className="lbl">{STEP_OUTPUT_COPY.label}</span>
      {script && out.format === 'text' && <pre className="logbox sm" data-user-content>{out.text}</pre>}
      {step.type === 'web_asset_fetch' && Array.isArray(out.images) && (
        <div className="out-grid">{(out.images as { filename: string; title: string }[]).map(im => <figure key={im.filename}><img src={media.assetThumb(run.id, im.filename)} alt="" /><figcaption data-user-content>{im.title}</figcaption></figure>)}</div>
      )}
      {(step.type === 'image_gen' || step.type === 'video_gen') && Array.isArray(out.round_ids) && thumbs(out.round_ids)}
      {step.type === 'video_stitch' && out.final_round_id && <p className="help">{STEP_OUTPUT_COPY.stitched(out.clip_count, out.duration_s, rid(out.final_round_id))}</p>}
      {step.type === 'asset_input' && <p className="help">{STEP_OUTPUT_COPY.assets}</p>}
    </div>
  )
}

function ShotOutputs({ runId, stepId, shots, field, styleBible, disabled, editor }: {
  runId: string; stepId: string; shots: OutputShot[]; field: EditablePrompt; styleBible?: string;
  disabled: boolean; editor: OutputEditor
}) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const [form, setForm] = useState<{ target: string; instruction: string }>()
  const [waiting, setWaiting] = useState<string>()
  const [proposals, setProposals] = useState<Record<string, Proposal>>({})
  const input = useRef<HTMLInputElement>(null)
  const target = form?.target
  const batch = 'all'
  const script = field === 'keyframe_prompt'

  useLayoutEffect(() => {
    if (target !== undefined && !disabled) input.current?.focus({ preventScroll: true })
  }, [target, disabled])

  function saveProposal(id: string, proposal?: Proposal, previousId?: string) {
    setProposals(current => {
      if (previousId && current[id]?.proposal_id !== previousId) return current
      if (proposal && id === batch) return { [batch]: proposal }
      const next = { ...current }
      if (proposal) {
        delete next[batch]
        next[id] = proposal
      } else delete next[id]
      return next
    })
  }

  async function rewrite(id: string, text: string) {
    if (disabled || waiting !== undefined) return
    setWaiting(id)
    try {
      if (!await editor.flush()) return
      const proposal = await api.wf.rewriteShots(runId, stepId, {
        shot_ids: id === batch ? [] : [id], field, instruction: text.trim() || C.stepAi.defaultInstruction,
      })
      saveProposal(id, proposal)
      setForm(undefined)
    } catch (err) {
      toast(errorCopy(err instanceof ApiError ? err.code : undefined).text, 'err')
    } finally { setWaiting(undefined) }
  }

  function rewriteButton(id: string, n?: number) {
    return !disabled && <button className="btn sm ghost" aria-expanded={target === id}
      aria-label={waiting === id || n === undefined ? undefined : C.stepAi.triggerAria(n)} disabled={waiting !== undefined}
      onClick={() => {
        if (n !== undefined) editor.selectShot(stepId, id, n)
        setForm(target === id ? undefined : { target: id, instruction: '' })
      }}>
      {waiting === id ? <><span className="spinner" />{C.stepAi.generating}</>
        : <><WandSparkles size={13} />{id === batch ? C.stepAi.rewriteAll : C.stepAi.trigger}</>}
    </button>
  }

  function rewriteForm(id: string) {
    return <AnimatePresence initial={false}>
      {form?.target === id && !disabled && <motion.form className="shot-ai" key="instruction"
        initial={reduce ? false : { height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
        exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }} transition={reduce ? instant : expand}
        onSubmit={event => { event.preventDefault(); void rewrite(id, form.instruction) }}>
        <div className="shot-ai-fields">
          <input type="text" ref={input} data-user-content aria-label={C.stepAi.placeholder} placeholder={C.stepAi.placeholder}
            maxLength={3000} disabled={waiting !== undefined} value={form.instruction}
            onChange={event => setForm({ target: id, instruction: event.target.value })} />
          <button className="btn sm primary" disabled={waiting !== undefined}>{C.stepAi.submit}</button>
          <button type="button" className="iconbtn sm" disabled={waiting !== undefined} aria-label={C.stepAi.cancel}
            onClick={() => setForm(undefined)}><X size={14} /></button>
        </div>
      </motion.form>}
    </AnimatePresence>
  }

  function proposalCard(id: string) {
    const proposal = proposals[id]
    const changed = proposal?.readset.some(read => {
      const shot = shots.find(item => item.shot_id === read.shot_id)
      const original = proposal.before.find(item => item.shot_id === read.shot_id)
      return !shot || shot.generation !== read.generation || shot.field_versions[field] !== read.expected_version ||
        (shot[field] || '') !== original?.text
    })
    return <AnimatePresence initial={false}>
      {proposal && <WorkflowProposal key={proposal.proposal_id} variant="inline" proposal={proposal}
        disabled={disabled || waiting !== undefined} changed={changed} beforeWrite={editor.flush}
        onChange={next => saveProposal(id, next, proposal.proposal_id)} onUpdate={editor.receive}
        onDismiss={() => saveProposal(id, undefined, proposal.proposal_id)} />}
    </AnimatePresence>
  }

  return <div className="step-out">
    <div className="row between"><span className="lbl">{STEP_OUTPUT_COPY.label}</span>
      {shots.length >= 2 && rewriteButton(batch)}
    </div>
    {rewriteForm(batch)}{proposalCard(batch)}
    {styleBible && <p className="help" data-user-content>{STEP_OUTPUT_COPY.styleBible(styleBible)}</p>}
    <div className="scenes">{shots.map((shot, i) => {
      const { shot_id: id } = shot
      const n = shot.scene_index ?? shot.index ?? i + 1
      return <div key={id} className="scene">
        <div className="scene-h"><b data-user-content>{n}. {shot.title}</b><span className="grow" />{rewriteButton(id, n)}</div>
        <ShotPrompt stepId={stepId} shot={shot} n={n} field={field} disabled={disabled} editor={editor} />
        {rewriteForm(id)}{proposalCard(id)}
        {script && <span className="scene-meta" data-user-content>{[shot.video_prompt, shot.audio_notes].filter(Boolean).join(' · ')}</span>}
      </div>
    })}</div>
  </div>
}

function ShotPrompt({ stepId, shot, n, field, disabled, editor }: {
  stepId: string; shot: OutputShot; n: number; field: EditablePrompt; disabled: boolean; editor: OutputEditor
}) {
  const reduce = useReducedMotion()
  const input = useRef<HTMLTextAreaElement>(null)
  const key = outputKey(shot.shot_id, field)
  const flash = reduce ? undefined : editor.flashes[key]
  useLayoutEffect(() => {
    if (!flash) return
    const active = input.current?.getAnimations().find(animation => 'animationName' in animation && animation.animationName === 'agent-flash')
    if (active) active.currentTime = 0
  }, [flash])
  return <textarea ref={input} data-user-content data-flash={flash} rows={field === 'keyframe_prompt' ? 2 : 3} disabled={disabled}
    value={shot[field] || ''} aria-label={PROPOSAL_FIELD_LABELS[field]} onChange={event => editor.change(stepId, shot, field, event.target.value)}
    onFocus={() => editor.selectShot(stepId, shot.shot_id, n)} onBlur={() => void editor.flush()}
    onAnimationEnd={event => { if (flash && event.animationName === 'agent-flash') editor.clearFlash(key, flash) }} />
}
