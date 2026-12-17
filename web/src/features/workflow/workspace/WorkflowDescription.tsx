import { Check, Pencil, X } from 'lucide-react'
import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { AGENT_COPY as C } from '../agentCopy'

const MAX_DESC = 400

export interface DescriptionEditMeta {
  baseDescription: string
  baseRevision?: string
}

export const isDescriptionDirty = (editing: boolean, draft: string, base: string) =>
  editing && draft.trim().slice(0, MAX_DESC) !== base.trim()

export function resolveDescriptionCommit(params: {
  draft: string
  baseDescription: string
  baseRevision?: string
  currentValue: string
}): { kind: 'noop' } | { kind: 'update'; value: string; meta: DescriptionEditMeta } {
  const trimmed = params.draft.trim().slice(0, MAX_DESC)
  if (trimmed === params.baseDescription.trim() || trimmed === params.currentValue.trim()) {
    return { kind: 'noop' }
  }
  return { kind: 'update', value: trimmed, meta: { baseDescription: params.baseDescription, baseRevision: params.baseRevision } }
}

export function WorkflowDescription({ value, onChange, disabled, getRevision, onDirtyChange }: {
  value?: string | null
  onChange: (description: string, meta?: DescriptionEditMeta) => void
  disabled?: boolean
  getRevision?: () => string | undefined
  onDirtyChange?: (dirty: boolean) => void
}) {
  const safeValue = typeof value === 'string' ? value : ''
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(safeValue)
  const inputRef = useRef<HTMLInputElement>(null)
  const formRef = useRef<HTMLFormElement>(null)
  const cancelingRef = useRef(false)
  const baseRef = useRef<DescriptionEditMeta>({ baseDescription: safeValue })
  const onDirtyRef = useRef(onDirtyChange)
  onDirtyRef.current = onDirtyChange

  const dirty = isDescriptionDirty(editing, draft, baseRef.current.baseDescription)
  useEffect(() => { onDirtyRef.current?.(dirty) }, [dirty])
  useEffect(() => () => { onDirtyRef.current?.(false) }, [])
  useEffect(() => { if (disabled && editing && !dirty) setEditing(false) }, [dirty, disabled, editing])
  useEffect(() => { if (!editing) setDraft(safeValue) }, [editing, safeValue])

  function startEdit() {
    if (disabled) return
    baseRef.current = { baseDescription: safeValue, baseRevision: getRevision?.() }
    setDraft(safeValue)
    setEditing(true)
    requestAnimationFrame(() => { inputRef.current?.focus({ preventScroll: true }); inputRef.current?.select() })
  }

  function cancelEdit() {
    if (disabled) return
    cancelingRef.current = true
    setDraft(safeValue)
    setEditing(false)
    queueMicrotask(() => { cancelingRef.current = false })
  }

  function commitEdit() {
    if (disabled || cancelingRef.current) return
    const decision = resolveDescriptionCommit({ draft, ...baseRef.current, currentValue: safeValue })
    setEditing(false)
    if (decision.kind === 'update') onChange(decision.value, decision.meta)
  }

  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (disabled || event.nativeEvent.isComposing || event.keyCode === 229) return
    if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); cancelEdit() }
  }

  if (editing) {
    return (
      <form
        ref={formRef}
        className="wf-desc-edit"
        onSubmit={e => { e.preventDefault(); commitEdit() }}
        onBlur={e => {
          if (disabled || (e.relatedTarget instanceof Node && formRef.current?.contains(e.relatedTarget))) return
          commitEdit()
        }}
      >
        <input
          ref={inputRef} type="text" disabled={disabled} maxLength={MAX_DESC} value={draft}
          aria-label={C.board.description} placeholder={C.board.descriptionHint}
          onChange={e => setDraft(e.target.value)} onKeyDown={handleKeyDown}
        />
        <button type="submit" className="iconbtn sm" disabled={disabled} aria-label={C.vars.save} onMouseDown={e => e.preventDefault()}><Check size={13} /></button>
        <button type="button" className="iconbtn sm" disabled={disabled} aria-label={C.vars.cancel} onMouseDown={e => e.preventDefault()} onClick={cancelEdit}><X size={13} /></button>
      </form>
    )
  }

  if (!safeValue) {
    return disabled ? null : (
      <div className="wf-desc is-empty">
        <button type="button" className="wf-desc-add" onClick={startEdit}><Pencil size={12} />{C.board.addDescription}</button>
      </div>
    )
  }

  return (
    <div className="wf-desc">
      <p className="dim" data-user-content="">{safeValue}</p>
      {!disabled && (
        <div className="wf-desc-actions">
          <button type="button" className="iconbtn sm" aria-label={C.board.editDescription} onClick={startEdit}><Pencil size={12} /></button>
          <button type="button" className="iconbtn sm" aria-label={C.board.clearDescription} onClick={() => onChange('', { baseDescription: safeValue, baseRevision: getRevision?.() })}><X size={12} /></button>
        </div>
      )}
    </div>
  )
}
