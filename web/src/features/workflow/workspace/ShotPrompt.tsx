import { useReducedMotion } from 'motion/react'
import { useLayoutEffect, useRef } from 'react'
import { PROPOSAL_FIELD_LABELS } from '../agentCopy'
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
  const key = outputKey(shot.shot_id, field)
  const flash = reduce ? undefined : editor.flashes[key]

  useLayoutEffect(() => {
    if (!flash) return
    const active = input.current?.getAnimations().find(
      animation => 'animationName' in animation && animation.animationName === 'agent-flash',
    )
    if (active) active.currentTime = 0
  }, [flash])

  return (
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
      onBlur={() => void editor.flush()}
      onAnimationEnd={event => {
        if (flash && event.animationName === 'agent-flash') editor.clearFlash(key, flash)
      }}
    />
  )
}
