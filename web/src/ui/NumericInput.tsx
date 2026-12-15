import { forwardRef, useCallback, useEffect, useRef, useState, type InputHTMLAttributes } from 'react'

export interface NumericInputProps
  extends Omit<
    InputHTMLAttributes<HTMLInputElement>,
    'value' | 'defaultValue' | 'onChange' | 'type' | 'min' | 'max' | 'step'
  > {
  value: number | undefined
  min?: number
  max?: number
  step?: number
  integer?: boolean
  emptyValue?: number
  onCommit: (value: number | undefined) => void
}

function formatCommitted(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value) ? '' : String(value)
}

function roundToStep(value: number, step: number | undefined): number {
  if (!step || !Number.isFinite(step) || step <= 0) return value
  const text = String(step)
  const decimals = text.includes('.') ? text.split('.')[1].length : 0
  if (decimals <= 0) return value
  const factor = 10 ** decimals
  return Math.round(value * factor) / factor
}

/**
 * Commit any currently focused NumericInput before reading form/draft state on submit or save.
 */
export function flushActiveNumericInput(): void {
  if (typeof document === 'undefined') return
  const active = document.activeElement
  if (active instanceof HTMLInputElement && active.dataset.numericInput === 'true') {
    active.blur()
  }
}

export const NumericInput = forwardRef<HTMLInputElement, NumericInputProps>(function NumericInput(
  { value, min, max, step, integer = false, emptyValue, onCommit, onFocus, onBlur, onKeyDown, inputMode, ...rest },
  forwardedRef,
) {
  const [draft, setDraft] = useState<string>(() => formatCommitted(value))
  const focusedRef = useRef(false)
  const revertedRef = useRef(false)

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(formatCommitted(value))
    }
  }, [value])

  const commitText = useCallback(
    (rawText: string) => {
      const trimmed = rawText.trim()
      if (!trimmed) {
        const next = emptyValue
        setDraft(formatCommitted(next))
        if (next !== value) onCommit(next)
        return
      }
      const parsed = Number(trimmed)
      if (!Number.isFinite(parsed)) {
        setDraft(formatCommitted(value))
        return
      }
      let normalized = integer ? Math.round(parsed) : parsed
      if (min !== undefined && normalized < min) normalized = min
      if (max !== undefined && normalized > max) normalized = max
      if (!integer) normalized = roundToStep(normalized, step)
      setDraft(formatCommitted(normalized))
      if (normalized !== value) onCommit(normalized)
    },
    [emptyValue, integer, max, min, onCommit, step, value],
  )

  return (
    <input
      {...rest}
      ref={forwardedRef}
      type="text"
      inputMode={inputMode ?? (integer ? 'numeric' : 'decimal')}
      data-numeric-input="true"
      value={draft}
      onChange={e => {
        revertedRef.current = false
        setDraft(e.target.value)
      }}
      onFocus={e => {
        focusedRef.current = true
        revertedRef.current = false
        onFocus?.(e)
      }}
      onBlur={e => {
        focusedRef.current = false
        if (!revertedRef.current) {
          commitText(e.currentTarget.value)
        }
        revertedRef.current = false
        onBlur?.(e)
      }}
      onKeyDown={e => {
        if (e.key === 'Escape') {
          e.preventDefault()
          revertedRef.current = true
          setDraft(formatCommitted(value))
          e.currentTarget.blur()
        } else if (e.key === 'Enter') {
          e.preventDefault()
          commitText(e.currentTarget.value)
        }
        onKeyDown?.(e)
      }}
    />
  )
})
