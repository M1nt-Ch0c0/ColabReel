import { forwardRef, useCallback, useRef, useState, type InputHTMLAttributes, type KeyboardEvent } from 'react'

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
  preserveOnEmpty?: boolean
  onCommit: (value: number | undefined) => void
}

function formatCommitted(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value) ? '' : String(value)
}

function decimalPlaces(value: number): number {
  const text = value.toString().toLowerCase()
  const [coeff, expPart] = text.split('e')
  const frac = coeff.includes('.') ? coeff.split('.')[1].length : 0
  const exp = expPart ? Number(expPart) : 0
  return Math.max(0, frac - exp)
}

function roundToDecimals(value: number, decimals: number): number {
  if (decimals <= 0) return Math.round(value)
  return Number(value.toFixed(Math.min(decimals, 12)))
}

function normalizeValue(
  parsed: number,
  { min, max, step, integer }: { min?: number; max?: number; step?: number; integer: boolean },
): number {
  const hasMin = min !== undefined && Number.isFinite(min)
  const hasMax = max !== undefined && Number.isFinite(max)
  const hasStep = step !== undefined && Number.isFinite(step) && step > 0

  let normalized = parsed
  if (hasMin && normalized < min) normalized = min
  if (hasMax && normalized > max) normalized = max

  if (hasStep) {
    const base = hasMin ? min : 0
    const decimals = Math.max(decimalPlaces(step), hasMin ? decimalPlaces(min) : 0)
    const scale = decimals > 0 ? 10 ** Math.min(decimals, 12) : 1
    const stepUnits = Math.round(step * scale)
    if (
      stepUnits > 0
      && Number.isFinite(scale)
      && Math.abs(normalized * scale) < Number.MAX_SAFE_INTEGER
      && Math.abs(base * scale) < Number.MAX_SAFE_INTEGER
    ) {
      const baseUnits = Math.round(base * scale)
      const valUnits = normalized * scale
      let steps = Math.round((valUnits - baseUnits) / stepUnits)
      let snappedUnits = baseUnits + steps * stepUnits
      if (hasMin) {
        const minUnits = Math.round(min * scale)
        if (snappedUnits < minUnits) {
          steps = Math.ceil((minUnits - baseUnits) / stepUnits)
          snappedUnits = baseUnits + steps * stepUnits
        }
      }
      if (hasMax) {
        const maxUnits = Math.round(max * scale)
        if (snappedUnits > maxUnits) {
          steps = Math.floor((maxUnits - baseUnits) / stepUnits)
          snappedUnits = baseUnits + steps * stepUnits
        }
      }
      normalized = roundToDecimals(snappedUnits / scale, decimals)
    } else {
      const steps = Math.round((normalized - base) / step)
      normalized = roundToDecimals(base + steps * step, decimals)
    }
  }

  if (integer) normalized = Math.round(normalized)
  if (hasMin && normalized < min) normalized = min
  if (hasMax && normalized > max) normalized = max
  return Object.is(normalized, -0) ? 0 : normalized
}

function isImeComposing(event: KeyboardEvent<HTMLInputElement>): boolean {
  return event.nativeEvent.isComposing || event.keyCode === 229 || event.key === 'Process'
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
  {
    value,
    min,
    max,
    step,
    integer = false,
    emptyValue,
    preserveOnEmpty = false,
    onCommit,
    onFocus,
    onBlur,
    onKeyDown,
    inputMode,
    ...rest
  },
  forwardedRef,
) {
  const [focused, setFocused] = useState(false)
  const [draft, setDraft] = useState<string>(() => formatCommitted(value))
  const revertedRef = useRef(false)
  const committedText = formatCommitted(value)
  const displayValue = focused ? draft : committedText
  const isDirty = focused && draft !== committedText

  const commitText = useCallback(
    (rawText: string) => {
      const trimmed = rawText.trim()
      if (!trimmed) {
        if (preserveOnEmpty || rest.required) {
          setDraft(formatCommitted(value))
          return
        }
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
      const normalized = normalizeValue(parsed, { min, max, step, integer })
      setDraft(formatCommitted(normalized))
      if (normalized !== value) onCommit(normalized)
    },
    [emptyValue, integer, max, min, onCommit, preserveOnEmpty, rest.required, step, value],
  )

  return (
    <input
      {...rest}
      ref={forwardedRef}
      type="text"
      inputMode={inputMode ?? (integer ? 'numeric' : 'decimal')}
      data-numeric-input="true"
      data-numeric-dirty={isDirty ? 'true' : undefined}
      value={displayValue}
      onChange={e => {
        revertedRef.current = false
        setDraft(e.target.value)
      }}
      onFocus={e => {
        setFocused(true)
        setDraft(committedText)
        revertedRef.current = false
        onFocus?.(e)
      }}
      onBlur={e => {
        setFocused(false)
        if (!revertedRef.current) {
          commitText(e.currentTarget.value)
        }
        revertedRef.current = false
        onBlur?.(e)
      }}
      onKeyDown={e => {
        if (!isImeComposing(e)) {
          if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            revertedRef.current = true
            setDraft(committedText)
            e.currentTarget.blur()
          } else if (e.key === 'Enter') {
            e.preventDefault()
            commitText(e.currentTarget.value)
          }
        }
        onKeyDown?.(e)
      }}
    />
  )
})
