import { ChevronDown, ChevronRight, CircleAlert, Copy, GitBranch, Maximize2, MessageSquare, Minus, Pencil, Play, Plus, Trash2 } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useCallback, useEffect, useId, useMemo, useState } from 'react'
import { api, media } from '../../api/client'
import type { WfDef, WfRun } from '../../api/types'
import { clamp, copyText } from '../../lib/util'
import { useStore } from '../../store/store'
import { expand, instant } from '../../ui/motion'
import { AGENT_COPY as C } from './agentCopy'
import { NodeCanvas, nodeName } from './NodeCanvas'
import { NodeFields } from './NodeFields'
import { WorkflowAgent, type AgentBinding } from './WorkflowAgent'
import type { DraftFiles, RunAction } from './WorkflowAssets'
import type { StepUpdate, WorkflowUpdate } from './workspace/workflowTypes'

type AssistantDrawerStore = {
  assistantOpen?: boolean
  setAssistantOpen?: (open: boolean) => void
}

export function useWorkflowSelection() {
  const [selected, setSelected] = useState(() => {
    const params = new URLSearchParams(location.search)
    return params.has('workflow') ? params.get('node') || '' : ''
  })
  const [shot, setShot] = useState<{ stepId: string; id: string; n: number }>()
  const storeOpen = useStore(s => (s as unknown as AssistantDrawerStore).assistantOpen)
  const storeSetOpen = useStore(s => (s as unknown as AssistantDrawerStore).setAssistantOpen)
  const [fallbackOpen, setFallbackOpen] = useState(() => {
    const params = new URLSearchParams(location.search)
    return params.has('workflow') && params.get('assistant') === 'open'
  })
  const agentOpen = storeOpen ?? fallbackOpen
  const setAgentOpen = useCallback((open: boolean) => {
    if (storeSetOpen) storeSetOpen(open)
    else setFallbackOpen(open)
  }, [storeSetOpen])
  const select = useCallback((id: string) => { setSelected(id); setShot(undefined) }, [])
  const selectShot = useCallback((stepId: string, id: string, n: number) => { setSelected(stepId); setShot({ stepId, id, n }) }, [])
  const ask = useCallback((id: string) => {
    select(id)
    setAgentOpen(true)
  }, [select, setAgentOpen])
  return useMemo(
    () => ({ selected, select, shot, selectShot, agentOpen, setAgentOpen, ask }),
    [selected, select, shot, selectShot, agentOpen, setAgentOpen, ask],
  )
}

type VariableKind = keyof typeof C.vars.types
const variableKinds = ['string', 'number', 'boolean'] as const
const heightStates = { hidden: { height: 0, opacity: 0 }, shown: { height: 'auto', opacity: 1 } }

function Variables({ id, workflow, updateWorkflow, disabled }: {
  id: string
  workflow: WfDef
  updateWorkflow: (update: WorkflowUpdate) => void
  disabled: boolean
}) {
  const reduce = useReducedMotion()
  const toast = useStore(s => s.toast)
  const vars = workflow.variables ?? {}
  const [editing, setEditing] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [kind, setKind] = useState<VariableKind>('string')
  const [raw, setRaw] = useState('')
  const [error, setError] = useState('')

  function edit(key: string) {
    setEditing(key)
    setName(key)
    setRaw(key ? String(vars[key]) : '')
    setKind(key ? typeof vars[key] as VariableKind : 'string')
    setError('')
  }

  function save() {
    const key = name.trim()
    if (!/^[A-Za-z_][A-Za-z0-9_]{0,47}$/.test(key)) return setError(C.vars.errors.name)
    if (key !== editing && Object.hasOwn(vars, key)) return setError(C.vars.errors.taken)
    if (!editing && Object.keys(vars).length >= 32) return setError(C.vars.errors.tooMany)
    if (workflow.steps.some(step => step.id === 'vars')) return setError(C.vars.errors.reserved)
    if (kind === 'number' && (!raw.trim() || !Number.isFinite(Number(raw)))) return setError(C.vars.errors.number)
    const value = kind === 'boolean' ? raw === 'true' : kind === 'number' ? Number(raw) : raw
    updateWorkflow(prev => ({ ...prev, variables: { ...(prev.variables ?? {}), [key]: value } }))
    setEditing(null)
  }

  function remove(key: string) {
    updateWorkflow(prev => {
      const next = { ...(prev.variables ?? {}) }
      delete next[key]
      return { ...prev, variables: next }
    })
    if (editing === key) setEditing(null)
  }

  async function copy(key: string) {
    const copied = await copyText('{{vars.' + key + '}}')
    toast(copied ? C.toast.refCopied : C.toast.copyFailed, copied ? 'ok' : 'err')
  }

  const transition = reduce ? instant : expand
  return (
    <motion.section
      id={id}
      className="wf-variables"
      aria-label={C.vars.title}
      initial={reduce ? false : heightStates.hidden}
      animate={heightStates.shown}
      exit={reduce ? { opacity: 0 } : heightStates.hidden}
      transition={transition}
    >
      <div className="var-inner">
        <AnimatePresence initial={false}>
          {Object.entries(vars).map(([key, value]) => (
            <motion.div
              key={key}
              className="var-row"
              initial={reduce ? false : heightStates.hidden}
              animate={heightStates.shown}
              exit={reduce ? { opacity: 0 } : heightStates.hidden}
              transition={transition}
            >
              <div className="var-row-content">
                <span className="mono var-name" data-user-content="">{key}</span>
                <span className="var-value" data-user-content="">
                  {typeof value === 'boolean' ? C.vars.booleanValues[value ? 'true' : 'false'] : String(value)}
                </span>
                <button className="iconbtn sm" aria-label={C.vars.copyRef(key)} onClick={() => void copy(key)}>
                  <Copy size={13} />
                </button>
                <button className="iconbtn sm" aria-label={C.vars.edit(key)} disabled={disabled} onClick={() => edit(key)}>
                  <Pencil size={13} />
                </button>
                <button className="iconbtn sm" aria-label={C.vars.remove(key)} disabled={disabled} onClick={() => remove(key)}>
                  <Trash2 size={13} />
                </button>
              </div>
            </motion.div>
          ))}
        </AnimatePresence>
        {Object.keys(vars).length === 0 && <span className="var-empty">{C.vars.empty}</span>}
        <button className="btn sm ghost" disabled={disabled} onClick={() => edit('')}>
          <Plus size={13} />
          {C.vars.add}
        </button>
        {editing !== null && !disabled && (
          <form className="var-form" onSubmit={event => { event.preventDefault(); save() }}>
            <input
              aria-label={C.vars.nameLabel}
              placeholder={C.vars.namePlaceholder}
              maxLength={48}
              value={name}
              disabled={!!editing}
              onChange={event => setName(event.target.value)}
            />
            <select
              aria-label={C.vars.typeLabel}
              value={kind}
              onChange={event => {
                const next = event.target.value as VariableKind
                setKind(next)
                if (next === 'boolean') setRaw('true')
              }}
            >
              {variableKinds.map(value => <option key={value} value={value}>{C.vars.types[value]}</option>)}
            </select>
            {kind === 'boolean' ? (
              <select aria-label={C.vars.valueLabel} value={raw === 'true' ? 'true' : 'false'} onChange={event => setRaw(event.target.value)}>
                <option value="true">{C.vars.booleanValues.true}</option>
                <option value="false">{C.vars.booleanValues.false}</option>
              </select>
            ) : (
              <input
                aria-label={C.vars.valueLabel}
                placeholder={C.vars.valuePlaceholder}
                maxLength={2000}
                value={raw}
                inputMode={kind === 'number' ? 'decimal' : undefined}
                onChange={event => setRaw(event.target.value)}
              />
            )}
            <button className="btn sm ghost" type="button" onClick={() => setEditing(null)}>{C.vars.cancel}</button>
            <button className="btn sm primary" type="submit">{C.vars.save}</button>
            {error && <span className="var-error" role="alert"><CircleAlert size={14} />{error}</span>}
          </form>
        )}
      </div>
    </motion.section>
  )
}

export function WorkflowBoard({
  binding, updateWorkflow, updateStep, selection, run, local, onAct, remove, getRevision,
}: {
  binding: AgentBinding
  updateWorkflow: (update: WorkflowUpdate) => void
  updateStep: (id: string, update: StepUpdate) => void
  selection: ReturnType<typeof useWorkflowSelection>
  run?: WfRun
  local?: (id: string) => DraftFiles
  onAct?: RunAction
  remove: (id: string) => void
  getRevision?: () => string | undefined
}) {
  const wf = binding.editor.workflow
  const disabled = !!binding.locked || binding.status === 'running'
  const { selected, select, ask } = selection
  const current = wf.steps.find(step => step.id === selected)
  useEffect(() => { if (selected && !current) select('') }, [current, selected, select])
  const output = current && run?.step_states[current.id]?.output
  const shots = output?.scenes ?? output?.items
  const shot = selection.shot?.stepId === current?.id && Array.isArray(shots)
    && shots.some(row => row?.shot_id === selection.shot?.id) ? selection.shot : undefined
  const [showVars, setShowVars] = useState(false)
  const [scale, setScale] = useState(1)
  const [fitSignal, setFitSignal] = useState(0)
  const variablesId = useId()
  const rounds = useStore(s => s.rounds)

  const refs = wf.steps.filter(step => step.type === 'asset_input').flatMap(step => {
    const ids: string[] = Array.isArray(step.config.round_ids) ? step.config.round_ids : []
    const files: string[] = run && Array.isArray(step.config.asset_files) ? step.config.asset_files : []
    return [
      ...ids.flatMap(id => {
        const round = rounds.find(item => item.id === id && item.kind === 'image')
        return round ? [{ step, src: media.thumb(round) }] : []
      }),
      ...files.map(file => ({ step, src: media.assetThumb(run!.id, file) })),
    ]
  }).slice(0, 8)

  function inspect(id: string) {
    const header = document.getElementById('workflow-step-' + id)
    if (!header) return
    select(id)
    if (header.getAttribute('aria-expanded') !== 'true') header.click()
    header.scrollIntoView({ block: 'center' })
    header.focus({ preventScroll: true })
  }

  const nodeFields = new Map(wf.steps.map(step => {
    const result = run?.step_states[step.id]?.output
    const id = result?.final_round_id || result?.round_ids?.[0]
    const round = id && rounds.find(r => r.id === id)
    const image = result?.images?.[0]?.filename
    const thumb = image && run
      ? media.assetThumb(run.id, image)
      : round && (round.has_thumb || round.kind === 'image')
        ? media.thumb(round)
        : ''
    return [step.id, (
      <div key={step.id}>
        <NodeFields
          step={step}
          run={run}
          disabled={disabled}
          local={local?.(step.id)}
          onAct={onAct}
          onUpdateStep={updater => updateStep(step.id, updater)}
        />
        {result && step.type !== 'asset_input' && Object.keys(result).length > 0 && (
          <button type="button" className="graph-result" onClick={() => inspect(step.id)}>
            {thumb && <img src={thumb} alt="" />}
            {C.board.inspectResult}
            {result.scenes?.length ? ` · ${C.board.shotCount(result.scenes.length)}` : ''}
            <ChevronRight size={12} />
          </button>
        )}
      </div>
    )] as const
  }))

  return (
    <>
      <section className="graph-shell glass" aria-label={C.board.title}>
        <header className="graph-heading">
          <GitBranch size={16} />
          <h3 id="workflow-graph" tabIndex={-1}>{C.board.title}</h3>
          <span className="grow" />
          <button className="graph-vars" aria-expanded={showVars} aria-controls={variablesId} onClick={() => setShowVars(value => !value)}>
            {C.board.variables}
            <span className="tabular">{Object.keys(wf.variables ?? {}).length}</span>
            <ChevronDown size={13} />
          </button>
          <div className="graph-zoom">
            <button
              className="iconbtn sm"
              aria-label={C.board.zoomOut}
              disabled={scale <= .25}
              onClick={() => setScale(value => clamp(Math.round((value - .25) * 100) / 100, .25, 1.5))}
            >
              <Minus size={14} />
            </button>
            <button className="graph-scale tabular" aria-label={C.board.zoomReset} onClick={() => setScale(1)}>
              {C.board.zoomValue(scale)}
            </button>
            <button
              className="iconbtn sm"
              aria-label={C.board.zoomIn}
              disabled={scale >= 1.5}
              onClick={() => setScale(value => clamp(Math.round((value + .25) * 100) / 100, .25, 1.5))}
            >
              <Plus size={14} />
            </button>
            <button
              className="graph-fit"
              aria-label={C.board.zoomFit}
              disabled={!wf.steps.length}
              onClick={() => setFitSignal(v => v + 1)}
            >
              <Maximize2 size={13} />
              <span>{C.board.zoomFit}</span>
            </button>
          </div>
        </header>
        <AnimatePresence initial={false}>
          {showVars && <Variables key="variables" id={variablesId} workflow={wf} updateWorkflow={updateWorkflow} disabled={disabled} />}
        </AnimatePresence>
        <NodeCanvas
          wf={wf}
          updateWorkflow={updateWorkflow}
          scale={scale}
          onScaleChange={setScale}
          fitSignal={fitSignal}
          autoFitKey={run?.id || binding.draftId || wf.id || 'draft'}
          disabled={disabled}
          selected={current?.id || ''}
          select={select}
          inspect={inspect}
          run={run}
          fields={nodeFields}
        />
        {refs.length > 0 && (
          <div className="graph-refs" role="group" aria-label={C.board.allAssets}>
            <span className="graph-refs-label">{C.board.allAssets}</span>
            {refs.map(({ step, src }, index) => {
              const active = current?.id === step.id
              return (
                <button
                  key={`${step.id}:${index}`}
                  type="button"
                  className={active ? 'on' : undefined}
                  data-step-id={step.id}
                  aria-pressed={active}
                  aria-label={C.board.refAlt(nodeName(step))}
                  onClick={() => select(step.id)}
                >
                  <img src={src} alt="" />
                </button>
              )
            })}
          </div>
        )}
        <footer className="graph-footer">
          {current ? (
            <>
              <span className="graph-selection" data-user-content="">{nodeName(current)}</span>
              <button
                className="iconbtn sm"
                disabled={disabled || (!!run && wf.steps.length === 1)}
                aria-label={run && wf.steps.length === 1 ? C.board.keepOneNode : C.board.deleteSelected}
                onClick={() => remove(current.id)}
              >
                <Trash2 size={13} />
              </button>
              <button className="btn sm ghost" onClick={() => inspect(current.id)}>
                {C.board.editNode}
                <ChevronRight size={13} />
              </button>
              {run && onAct && (
                <button
                  className="btn sm ghost"
                  disabled={disabled || !current.enabled}
                  onClick={() => onAct(() => api.wf.retry(run.id, current.id, true, getRevision?.()), C.board.runSingleStep)}
                >
                  <Play size={12} />
                  {C.board.runNode}
                </button>
              )}
              <button className="btn sm ghost" onClick={() => ask(current.id)}>
                <MessageSquare size={13} />
                {C.board.askAgent}
              </button>
            </>
          ) : (
            <span>{wf.steps.length ? C.board.hint : C.board.emptyHint}</span>
          )}
        </footer>
      </section>
      <WorkflowAgent
        binding={binding}
        open={selection.agentOpen}
        setOpen={selection.setAgentOpen}
        selected={current?.id ?? ''}
        selectedShot={shot}
        clearSelection={() => select('')}
      />
    </>
  )
}
