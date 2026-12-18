import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import type { DshStatus } from '../../api/types'
import { cx } from '../../lib/util'
import { EASE, instant } from '../../ui/motion'
import { AGENT_COPY as C } from './agentCopy'

export type HostState = 'loading' | 'offline' | 'no-model' | 'approval' | 'ready'

export function hostState(dsh: DshStatus | null): HostState {
  if (!dsh) return 'loading'
  if (!dsh.connected) return 'offline'
  if (!dsh.routable) return 'no-model'
  if (dsh.host_approval?.state === 'waiting') return 'approval'
  return 'ready'
}

export interface AgentStatusCapsuleProps {
  dsh: DshStatus | null
  onOpenSettings: () => void
  onOpenModels: () => void
  onOpenPlugins: () => void
}

export function AgentStatusCapsule({ dsh, onOpenSettings, onOpenModels, onOpenPlugins }: AgentStatusCapsuleProps) {
  const reduce = useReducedMotion()
  const state = hostState(dsh)
  const prevState = useRef<HostState>(state)
  const [pulseCount, setPulseCount] = useState(0)

  useEffect(() => {
    const prev = prevState.current
    prevState.current = state
    if ((prev === 'offline' || prev === 'loading') && (state === 'ready' || state === 'no-model' || state === 'approval')) {
      setPulseCount(n => n + 1)
    }
  }, [state])

  const routableSet = new Set(dsh?.routable_providers ?? [])
  const hasModels = (dsh?.groups ?? []).some(
    g => routableSet.has(g.id) && g.models.length > 0,
  )

  const profileLabel = dsh?.host_profile === 'desktop'
    ? C.agent.host.desktop
    : dsh?.host_profile === 'web'
      ? C.agent.host.web
      : C.agent.host.neutral
  const label = state === 'loading' ? C.agent.host.loading
    : state === 'offline' ? C.agent.host.offline
    : state === 'no-model' ? C.agent.host.noModel
    : state === 'approval' ? C.agent.hostApproval.capsule
    : profileLabel

  const ariaLabel = state === 'loading' ? C.agent.host.aria.loading
    : state === 'offline' ? C.agent.host.aria.offline
    : state === 'no-model' ? C.agent.host.aria.noModel
    : state === 'approval' ? C.agent.hostApproval.waiting
    : C.agent.host.aria.ready(profileLabel)

  const dotTone = state === 'offline' ? 'bad'
    : state === 'no-model' || state === 'approval' ? 'warn'
    : state === 'ready' ? 'ok'
    : ''

  function handleClick() {
    if (state === 'loading') return
    if (state === 'offline') onOpenSettings()
    else if (state === 'no-model') {
      if (hasModels) onOpenModels()
      else onOpenSettings()
    } else onOpenPlugins()
  }

  return (
    <button
      type="button"
      className="agent-status"
      data-state={state}
      aria-label={ariaLabel}
      disabled={state === 'loading'}
      onClick={handleClick}
    >
      <motion.span
        key={reduce ? 'static' : pulseCount}
        className={cx('dot', dotTone)}
        initial={!reduce && pulseCount > 0 ? { scale: 1 } : false}
        animate={!reduce && pulseCount > 0 ? { scale: [1, 1.4, 1] } : undefined}
        transition={reduce ? instant : { duration: 0.36, ease: EASE }}
      />
      <span>{label}</span>
    </button>
  )
}
