import { AGENT_COPY as C } from '../agentCopy'

export function WorkflowTopic({ value, onChange, disabled }: {
  value: string
  onChange: (topic: string) => void
  disabled?: boolean
}) {
  return (
    <label className="wf-topic">
      <span>{C.board.topic}</span>
      <textarea
        rows={2}
        value={value}
        disabled={disabled}
        placeholder={C.board.topicHint}
        onChange={e => onChange(e.target.value)}
      />
    </label>
  )
}
