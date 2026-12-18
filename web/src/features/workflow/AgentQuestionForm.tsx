import { useRef, useState } from 'react'
import { ApiError } from '../../api/client'
import type { AgentQuestionAnswer, AgentQuestionBatch } from '../../api/types'
import { AGENT_COPY, errorCopy } from './agentCopy'
import { ChatMarkdown } from './ChatMarkdown'

const copy = AGENT_COPY.agent.question

export function AgentQuestionForm({ batch, disabled, onAnswer }: {
  batch: AgentQuestionBatch
  disabled: boolean
  onAnswer: (answers: AgentQuestionAnswer[]) => Promise<unknown>
}) {
  const [draft, setDraft] = useState<AgentQuestionAnswer[]>(() => batch.questions.map(q => ({ id: q.id, selected: [], custom: '' })))
  const [submitting, setSubmitting] = useState(false)
  const [accepted, setAccepted] = useState(false)
  const [error, setError] = useState('')
  const inFlight = useRef(false)
  const settled = !!batch.outcome || accepted
  const locked = disabled || settled || submitting
  const answers = batch.answers ?? draft

  function edit(index: number, patch: Partial<AgentQuestionAnswer>) {
    setDraft(rows => rows.map((row, i) => i === index ? { ...row, ...patch } : row))
    setError('')
  }

  async function submit(skip = false) {
    if (locked || inFlight.current) return
    inFlight.current = true
    setSubmitting(true)
    setError('')
    const payload = draft.map(answer => ({ id: answer.id, selected: skip ? [] : answer.selected,
      ...(!skip && answer.custom?.trim() ? { custom: answer.custom.trim() } : {}) }))
    try {
      await onAnswer(payload)
      setDraft(payload)
      setAccepted(true)
    } catch (err) {
      setError(errorCopy(
        err instanceof ApiError ? err.code : undefined,
        err instanceof ApiError ? (err.details?.reason ?? undefined) : undefined,
      ).text)
    } finally {
      inFlight.current = false
      setSubmitting(false)
    }
  }

  return <form className="agent-question" aria-label={copy.aria} onSubmit={event => { event.preventDefault(); void submit() }}>
    {batch.questions.map((question, index) => {
      const answer = answers.find(a => a.id === question.id) ?? draft[index]
      return <fieldset key={question.id} disabled={locked}>
        {question.header && <span className="tag agent-question-header" data-user-content="">{question.header}</span>}
        <legend data-user-content="">{question.question}</legend>
        {question.detail && <div className="agent-question-detail" data-user-content=""><ChatMarkdown text={question.detail} /></div>}
        {settled || disabled ? <p className="agent-question-answer" data-user-content="">
          {batch.outcome === 'cancelled' ? copy.closed : [...answer.selected, answer.custom].filter(Boolean).join('、') || copy.skipped}
        </p> : <>
          {question.multi_select && question.options.length > 0 && <span className="agent-question-hint">{copy.multiple}</span>}
          {question.options.map((option, optionIndex) => <label className="agent-question-option" key={optionIndex}>
            <input type={question.multi_select ? 'checkbox' : 'radio'} name={`${batch.request_id}-${question.id}`}
              checked={answer.selected.includes(option.label)} onChange={() => edit(index, {
                selected: question.multi_select
                  ? answer.selected.includes(option.label) ? answer.selected.filter(value => value !== option.label) : [...answer.selected, option.label]
                  : [option.label],
              })} />
            <span data-user-content="">
              <b>{option.label}</b>
              {option.description && <span className="agent-question-opt-desc"><ChatMarkdown text={option.description} /></span>}
            </span>
          </label>)}
          <label className="agent-question-custom">
            <span>{copy.custom}</span>
            <textarea rows={2} maxLength={10000} value={answer.custom ?? ''} placeholder={copy.customHint}
              onChange={event => edit(index, { custom: event.target.value })} />
          </label>
        </>}
      </fieldset>
    })}
    {error && <p className="agent-error" role="alert">{error}</p>}
    {!settled && !disabled && <>
      {batch.questions.length > 1 && <p className="agent-question-hint">{copy.blankHint}</p>}
      <div className="agent-question-actions">
        <button type="submit" className="btn sm primary" disabled={locked || !draft.some(a => a.selected.length || a.custom?.trim())}>
          {submitting ? copy.submitting : copy.submit}
        </button>
        <button type="button" className="btn sm ghost" disabled={locked} onClick={() => void submit(true)}>{copy.skip}</button>
      </div>
    </>}
    {settled && batch.outcome !== 'cancelled' && <span className="agent-question-hint" role="status">{copy.answered}</span>}
  </form>
}
