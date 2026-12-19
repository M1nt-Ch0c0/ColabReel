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
  snapStep?: number
  precision?: number
  integer?: boolean
  emptyValue?: number
  preserveOnEmpty?: boolean
  onCommit: (value: number | undefined) => void
  onValidChange?: (value: number) => void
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

/** Match Python 3 round(): nearest integer with halfway ties rounded to even. */
export function roundHalfToEven(value: number): number {
  if (!Number.isFinite(value)) return value
  const floor = Math.floor(value)
  const diff = value - floor
  let rounded: number
  if (diff > 0.5) rounded = floor + 1
  else if (diff < 0.5) rounded = floor
  else rounded = floor % 2 === 0 ? floor : floor + 1
  return Object.is(rounded, -0) ? 0 : rounded
}

function roundToDecimals(value: number, decimals: number): number {
  if (decimals <= 0) return roundHalfToEven(value)
  const d = Math.min(decimals, 12)
  const scale = 10 ** d
  if (Number.isFinite(scale) && Math.abs(value * scale) < Number.MAX_SAFE_INTEGER) {
    return Number((roundHalfToEven(value * scale) / scale).toFixed(d))
  }
  return Number(value.toFixed(d))
}

function normalizeValue(
  parsed: number,
  {
    min,
    max,
    snapStep,
    precision,
    integer,
  }: {
    min?: number
    max?: number
    snapStep?: number
    precision?: number
    integer: boolean
  },
): number {
  const hasMin = min !== undefined && Number.isFinite(min)
  const hasMax = max !== undefined && Number.isFinite(max)
  const hasSnapStep = snapStep !== undefined && Number.isFinite(snapStep) && snapStep > 0
  const hasPrecision = precision !== undefined && Number.isInteger(precision) && precision >= 0

  let normalized = parsed

  if (hasSnapStep) {
    const decimals = decimalPlaces(snapStep)
    const scale = decimals > 0 ? 10 ** Math.min(decimals, 12) : 1
    const stepUnits = Math.round(snapStep * scale)
    if (
      stepUnits > 0
      && Number.isFinite(scale)
      && Math.abs(normalized * scale) < Number.MAX_SAFE_INTEGER
    ) {
      const valUnits = normalized * scale
      const snappedUnits = roundHalfToEven(valUnits / stepUnits) * stepUnits
      normalized = roundToDecimals(snappedUnits / scale, decimals)
    } else {
      normalized = roundToDecimals(roundHalfToEven(normalized / snapStep) * snapStep, decimals)
    }
    if (hasMin && normalized < min) {
      if (stepUnits > 0 && Number.isFinite(scale) && Math.abs(min * scale) < Number.MAX_SAFE_INTEGER) {
        const minUnits = Math.round(min * scale)
        const ceilUnits = Math.ceil(minUnits / stepUnits) * stepUnits
        const candidate = roundToDecimals(ceilUnits / scale, decimals)
        normalized = !hasMax || candidate <= max ? candidate : min
      } else {
        normalized = min
      }
    }
    if (hasMax && normalized > max) {
      if (stepUnits > 0 && Number.isFinite(scale) && Math.abs(max * scale) < Number.MAX_SAFE_INTEGER) {
        const maxUnits = Math.round(max * scale)
        const floorUnits = Math.floor(maxUnits / stepUnits) * stepUnits
        const candidate = roundToDecimals(floorUnits / scale, decimals)
        normalized = !hasMin || candidate >= min ? candidate : max
      } else {
        normalized = max
      }
    }
  } else {
    if (hasMin && normalized < min) normalized = min
    if (hasMax && normalized > max) normalized = max
    if (integer) {
      normalized = roundHalfToEven(normalized)
    } else if (hasPrecision) {
      normalized = roundToDecimals(normalized, precision)
    }
  }

  if (integer) normalized = roundHalfToEven(normalized)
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
  if (typeof HTMLInputElement !== 'undefined' && active instanceof HTMLInputElement && active.dataset.numericInput === 'true') {
    active.blur()
  }
}

export const NumericInput = forwardRef<HTMLInputElement, NumericInputProps>(function NumericInput(
  {
    value,
    min,
    max,
    step,
    snapStep,
    precision,
    integer = false,
    emptyValue,
    preserveOnEmpty = false,
    onCommit,
    onValidChange,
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
  const committedText = formatCommitted(value)
  const initialTextRef = useRef<string>(committedText)
  const dirtyRef = useRef(false)
  const revertedRef = useRef(false)
  const displayValue = focused ? draft : committedText
  const isDirty = focused && draft !== committedText

  const explicitSnapStep = snapStep !== undefined && Number.isFinite(snapStep) && snapStep > 0 ? snapStep : undefined
  // Backward-compatible with callers like NodeFields.tsx that pass integer + step={size_step} (e.g. 64).
  const legacyIntegerGridStep =
    snapStep === undefined && integer && step !== undefined && Number.isFinite(step) && Number.isInteger(step) && step > 1
      ? step
      : undefined
  const activeSnapStep = explicitSnapStep ?? legacyIntegerGridStep

  const commitText = useCallback(
    (rawText: string) => {
      const trimmed = rawText.trim()
      if (!trimmed) {
        if (preserveOnEmpty || rest.required) {
          const kept = formatCommitted(value)
          setDraft(kept)
          initialTextRef.current = kept
          dirtyRef.current = false
          return
        }
        const next = emptyValue
        const formatted = formatCommitted(next)
        setDraft(formatted)
        initialTextRef.current = formatted
        dirtyRef.current = false
        if (next !== value) onCommit(next)
        return
      }
      const parsed = Number(trimmed)
      if (!Number.isFinite(parsed)) {
        const kept = formatCommitted(value)
        setDraft(kept)
        initialTextRef.current = kept
        dirtyRef.current = false
        return
      }
      const normalized = normalizeValue(parsed, {
        min,
        max,
        snapStep: activeSnapStep,
        precision,
        integer,
      })
      const formatted = formatCommitted(normalized)
      setDraft(formatted)
      initialTextRef.current = formatted
      dirtyRef.current = false
      if (normalized !== value) onCommit(normalized)
    },
    [activeSnapStep, emptyValue, integer, max, min, onCommit, precision, preserveOnEmpty, rest.required, value],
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
        const baseText = focused ? initialTextRef.current : committedText
        if (!focused) initialTextRef.current = baseText
        const nextText = e.target.value
        dirtyRef.current = nextText !== baseText
        setDraft(nextText)
        if (onValidChange) {
          const trimmed = nextText.trim()
          if (trimmed) {
            const parsed = Number(trimmed)
            if (Number.isFinite(parsed)) {
              const normalized = normalizeValue(parsed, {
                min,
                max,
                snapStep: activeSnapStep,
                precision,
                integer,
              })
              if (normalized !== value) onValidChange(normalized)
            }
          }
        }
      }}
      onFocus={e => {
        setFocused(true)
        setDraft(committedText)
        initialTextRef.current = committedText
        dirtyRef.current = false
        revertedRef.current = false
        onFocus?.(e)
      }}
      onBlur={e => {
        setFocused(false)
        if (!revertedRef.current && dirtyRef.current) {
          commitText(e.currentTarget.value)
        }
        dirtyRef.current = false
        revertedRef.current = false
        onBlur?.(e)
      }}
      onKeyDown={e => {
        if (!isImeComposing(e)) {
          if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            revertedRef.current = true
            dirtyRef.current = false
            setDraft(committedText)
            initialTextRef.current = committedText
            e.currentTarget.blur()
          } else if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey && !e.altKey) {
            e.preventDefault()
            if (dirtyRef.current) {
              commitText(e.currentTarget.value)
            }
          }
        }
        onKeyDown?.(e)
      }}
    />
  )
})
