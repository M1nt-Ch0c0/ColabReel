import {
  ChevronRight, CircleAlert, ExternalLink, Link2, Puzzle, ShieldCheck, SlidersHorizontal, Sparkles, Terminal,
} from 'lucide-react'
import type { AgentSettings, AgentSettingsPatch, DshStatus } from '../../api/types'
import { Toggle } from '../../ui/Overlay'
import { AGENT_COPY as C, commandSourceLabel, isToolName, toolLabel } from './agentCopy'
import type { SlashCommand } from './slashCommands'

export interface AgentSettingsPanelProps {
  host: DshStatus | null
  hostError?: string
  settings: AgentSettings | null
  settingsError?: boolean
  commands: readonly SlashCommand[]
  loading: boolean
  saving: boolean
  locked: boolean
  onPatch: (patch: AgentSettingsPatch) => Promise<void>
  onRetry: () => void
  onRetrySettings?: () => void
  onOpenHostSettings: () => void
  onPickCommand: (command: SlashCommand) => void
}

export function AgentSettingsPanel({
  host, hostError, settings, settingsError, commands, loading, saving, locked,
  onPatch, onRetry, onRetrySettings, onOpenHostSettings, onPickCommand,
}: AgentSettingsPanelProps) {
  const tools = Object.keys(host?.builtin_tools ?? {})
  const extensions = host?.plugins ?? []
  const skills = host?.skills ?? []
  const connected = !!host?.connected
  const hostProfile = host?.host_profile === 'desktop'
    ? C.agent.host.desktop
    : host?.host_profile === 'web'
      ? C.agent.host.web
      : C.agent.host.neutral
  const webUrl = host?.host_profile === 'desktop' ? null : (host?.web_url || null)
  const autoConfirm = !!settings?.auto_confirm
  const heldOnly = settings?.auto_confirm_held_only ?? true
  const switchesDisabled = saving || loading || !settings || locked

  return (
    <div className="agent-plugins">
      {hostError && (
        <div className="agent-error" role="alert">
          <CircleAlert size={14} />
          <span>{C.settings.loadFailed}</span>
          <button type="button" className="mini-link" onClick={onRetry}>{C.settings.retry}</button>
        </div>
      )}

      {!host && loading && !hostError && (
        <span className="agent-working">
          <span className="spinner" />
          {C.settings.loading}
        </span>
      )}

      {host && (
        <article className="agent-package">
          <div className="package-heading">
            <span className="package-icon"><Link2 size={18} /></span>
            <b>{hostProfile}</b>
            <span className="grow" />
            <span className={connected ? 'tag ok' : 'tag'}>
              {connected ? C.settings.connected : C.settings.connecting}
            </span>
          </div>
          <p>{C.settings.syncDesc}</p>
          <div className="package-actions">
            <button type="button" className="btn sm" onClick={onOpenHostSettings}>
              <SlidersHorizontal size={13} />
              {C.settings.hostSettings}
            </button>
            <span className="grow" />
            {webUrl && (
              <a className="btn sm primary" href={webUrl} target="_blank" rel="noopener noreferrer">
                <ExternalLink size={13} />
                {C.settings.openWeb}
              </a>
            )}
          </div>
        </article>
      )}

      <article className="agent-package agent-setting-card">
        {settingsError && (
          <div className="agent-error" role="alert">
            <CircleAlert size={14} />
            <span>{C.settings.autoConfirm.loadFailed}</span>
            <button type="button" className="mini-link" onClick={onRetrySettings ?? onRetry}>
              {C.settings.retry}
            </button>
          </div>
        )}
        <div className="package-heading">
          <span className="package-icon"><ShieldCheck size={18} /></span>
          <b>{C.settings.autoConfirm.title}</b>
          <span className="grow" />
          <Toggle
            on={autoConfirm}
            disabled={switchesDisabled}
            onChange={v => { void onPatch({ auto_confirm: v }) }}
          >
            {autoConfirm ? C.settings.state.enabled : C.settings.state.disabled}
          </Toggle>
        </div>
        <p>{C.settings.autoConfirm.desc}</p>
        <div className="agent-setting-row">
          <Toggle
            on={heldOnly}
            disabled={switchesDisabled || !autoConfirm}
            onChange={v => { void onPatch({ auto_confirm_held_only: v }) }}
          >
            {C.settings.autoConfirm.heldOnly}
          </Toggle>
        </div>
      </article>

      {commands.length > 0 && (
        <details className="agent-builtins">
          <summary>
            <ChevronRight size={14} />
            <Terminal size={13} />
            {C.settings.commands}
            <span className="tabular">{commands.length}</span>
          </summary>
          <ul className="agent-command-list">
            {commands.map(cmd => (
              <li key={cmd.name}>
                <button
                  type="button"
                  className="agent-command-btn"
                  onClick={() => onPickCommand(cmd)}
                >
                  <span className="mono" data-user-content={cmd.source !== 'app' ? '' : undefined}>
                    /{cmd.name}
                  </span>
                  <span className="tag">{commandSourceLabel(cmd.source)}</span>
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}

      {skills.length > 0 && (
        <details className="agent-builtins" open>
          <summary>
            <ChevronRight size={14} />
            <Sparkles size={13} />
            {C.settings.skills}
            <span className="tabular">{skills.length}</span>
          </summary>
          <ul>
            {skills.map(sk => (
              <li key={sk.name} data-user-content="">
                {sk.name}
              </li>
            ))}
          </ul>
        </details>
      )}

      {extensions.length > 0 && (
        <details className="agent-builtins" open>
          <summary>
            <ChevronRight size={14} />
            <Puzzle size={13} />
            {C.settings.extensions}
            <span className="tabular">{extensions.length}</span>
          </summary>
          <ul>
            {extensions.map(ext => (
              <li key={ext.name}>
                <span data-user-content="">{ext.title || ext.name}{ext.version ? ` (${ext.version})` : ''}</span>
                {' · '}
                {ext.enabled ? C.settings.state.enabled : C.settings.state.disabled}
              </li>
            ))}
          </ul>
        </details>
      )}

      {tools.length > 0 && (
        <details className="agent-builtins">
          <summary>
            <ChevronRight size={14} />
            {C.settings.builtins}
            <span className="tabular">{tools.length}</span>
          </summary>
          <ul>
            {tools.map(id => (
              <li key={id} data-user-content={isToolName(id) ? undefined : ''}>
                {toolLabel(id)}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}
