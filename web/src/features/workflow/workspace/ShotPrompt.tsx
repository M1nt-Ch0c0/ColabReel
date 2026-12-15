import { CircleAlert } from 'lucide-react'
import { useReducedMotion } from 'motion/react'
import { useLayoutEffect, useRef, useState } from 'react'
import { AGENT_COPY as C, PROPOSAL_FIELD_LABELS } from '../agentCopy'
import { outputKey, type EditablePrompt, type OutputEditor, type OutputShot } from './workflowTypes'

export function ShotPrompt({ stepId, shot, n, field, disabled, editor }: {
  stepId: string
  shot: OutputShot
  n: number
  field: EditablePrompt
  disabled: boolean
  editor: OutputEditor
}) {
  const reduce = useReducedMotion()
  const input = useRef<HTMLTextAreaElement>(null)
  const [resolving, setResolving] = useState(false)
  const key = outputKey(shot.shot_id, field)
  const flash = reduce ? undefined : editor.flashes[key]
  const conflict = editor.conflicts[key]

  useLayoutEffect(() => {
    if (!flash) return
    const active = input.current?.getAnimations().find(
      animation => 'animationName' in animation && animation.animationName === 'agent-flash',
    )
    if (active) active.currentTime = 0
  }, [flash])

  async function handleResolve(mode: 'keepLocal' | 'useRemote') {
    if (resolving) return
    setResolving(true)
    try {
      await editor.resolveConflict(key, mode)
    } finally {
      setResolving(false)
    }
  }

  return (
    <>
      <textarea
        ref={input}
        data-user-content=""
        data-flash={flash}
        rows={field === 'keyframe_prompt' ? 2 : 3}
        disabled={disabled}
        value={shot[field] || ''}
        aria-label={PROPOSAL_FIELD_LABELS[field]}
        onChange={event => editor.change(stepId, shot, field, event.target.value)}
        onFocus={() => editor.selectShot(stepId, shot.shot_id, n)}
        onBlur={() => { if (!conflict) void editor.flush({ flushActiveInput: false }) }}
        onAnimationEnd={event => {
          if (flash && event.animationName === 'agent-flash') editor.clearFlash(key, flash)
        }}
      />
      {conflict && (
        <div className="conflict-bar" role="status">
          <div className="warnbox">
            <CircleAlert size={14} />
            <span className="grow">{C.conflict.shotTitle}</span>
            <div className="conflict-actions">
              <button
                type="button"
                className="btn sm primary"
                disabled={disabled || resolving}
                onClick={() => void handleResolve('keepLocal')}
              >
                {C.conflict.keepLocal}
              </button>
              <button
                type="button"
                className="btn sm ghost"
                disabled={disabled || resolving}
                onClick={() => void handleResolve('useRemote')}
              >
                {C.conflict.useRemote}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
