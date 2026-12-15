import { Blocks, ChevronRight, CircleAlert, ExternalLink, Play, ShieldCheck, Sparkles, Terminal } from 'lucide-react'
import type { AgentPlugins as Inventory, AgentSettings, AgentSettingsPatch, DshStatus } from '../../api/types'
import { Toggle } from '../../ui/Overlay'
import { AGENT_COPY as C, commandSourceLabel, isToolName, toolLabel } from './agentCopy'
import type { SlashCommand } from './slashCommands'

export interface AgentPluginsProps {
  data: Inventory | null
  dsh: DshStatus | null
  settings: AgentSettings | null
  savingSettings: boolean
  onUpdateSettings: (patch: AgentSettingsPatch) => void
  commands: readonly SlashCommand[]
  loadFailed: boolean
  retry: () => void
  tryTiming: () => void
  onPickCommand: (cmd: SlashCommand) => void
  disabled: boolean
}

export function AgentPlugins({
  data, dsh, settings, savingSettings, onUpdateSettings, commands, loadFailed, retry, tryTiming, onPickCommand, disabled,
}: AgentPluginsProps) {
  const tools = Object.keys(dsh?.builtin_tools ?? data?.builtin_tools ?? {})
  const plugins = dsh?.plugins?.length ? dsh.plugins : (data?.plugins ?? [])
  const skills = dsh?.skills?.length ? dsh.skills : (data?.skills ?? [])
  const connected = dsh ? !!dsh.connected : !!data?.running
  const hostProfile = dsh?.host_profile === 'desktop'
    ? C.agent.host.desktop
    : dsh?.host_profile === 'web'
      ? C.agent.host.web
      : C.agent.host.neutral
  const webUrl = dsh?.host_profile === 'desktop' ? null : (dsh?.web_url || data?.web_url || null)
  const hasCard = !!(data || dsh)
  const autoConfirm = !!settings?.auto_confirm
  const heldOnly = settings?.auto_confirm_held_only ?? true

  return (
    <div className="agent-plugins">
      <article className="agent-package agent-setting-card">
        <div className="package-heading">
          <span className="package-icon"><ShieldCheck size={18} /></span>
          <b>{C.plugins.autoConfirm.title}</b>
          <span className="grow" />
          <Toggle
            on={autoConfirm}
            disabled={savingSettings}
            onChange={v => onUpdateSettings({ auto_confirm: v })}
            title={C.plugins.autoConfirm.title}
          >
            {autoConfirm ? C.plugins.state.enabled : C.plugins.state.disabled}
          </Toggle>
        </div>
        <p>{C.plugins.autoConfirm.desc}</p>
        {autoConfirm && (
          <div className="agent-setting-row">
            <Toggle
              on={heldOnly}
              disabled={savingSettings}
              onChange={v => onUpdateSettings({ auto_confirm_held_only: v })}
              title={C.plugins.autoConfirm.heldOnlyDesc}
            >
              {C.plugins.autoConfirm.heldOnly}
            </Toggle>
          </div>
        )}
      </article>
      {loadFailed && (
        <div className="agent-error" role="alert">
          <CircleAlert size={14} />
          <span>{C.plugins.loadFailed}</span>
          <button type="button" className="mini-link" onClick={retry}>{C.plugins.retry}</button>
        </div>
      )}
      {!hasCard && !loadFailed && (
        <span className="agent-working">
          <span className="spinner" />
          {C.plugins.loading}
        </span>
      )}
      {hasCard && (
        <article className="agent-package">
          <div className="package-heading">
            <span className="package-icon"><Blocks size={20} /></span>
            <b>{hostProfile}</b>
            <span className="grow" />
            <span className={connected ? 'tag ok' : 'tag'}>
              {connected ? C.plugins.connected : C.plugins.connecting}
            </span>
          </div>
          <p>{C.plugins.syncDesc}</p>
          <div className="package-actions">
            <button type="button" className="btn sm" disabled={disabled} onClick={tryTiming}>
              <Play size={13} />
              {C.plugins.tryTiming}
            </button>
            <span className="grow" />
            {webUrl && (
              <a className="btn sm primary" href={webUrl} target="_blank" rel="noopener noreferrer">
                <ExternalLink size={13} />
                {C.plugins.openWeb}
              </a>
            )}
          </div>
        </article>
      )}

      {skills.length > 0 && (
        <details className="agent-builtins" open>
          <summary>
            <ChevronRight size={14} />
            <Sparkles size={13} />
            {C.plugins.skills}
            <span className="tabular">{skills.length}</span>
          </summary>
          <ul>
            {skills.map(sk => (
              <li key={sk.name} title={sk.description} data-user-content="">
                {sk.name}
              </li>
            ))}
          </ul>
        </details>
      )}

      {plugins.length > 0 && (
        <details className="agent-builtins" open>
          <summary>
            <ChevronRight size={14} />
            {C.plugins.packages}
            <span className="tabular">{plugins.length}</span>
          </summary>
          <ul>
            {plugins.map(p => (
              <li key={p.name} title={p.description}>
                <span data-user-content="">{p.title || p.name}{p.version ? ` (${p.version})` : ''}</span>
                {' · '}
                {p.enabled ? C.plugins.state.enabled : C.plugins.state.disabled}
              </li>
            ))}
          </ul>
        </details>
      )}

      {commands.length > 0 && (
        <details className="agent-builtins">
          <summary>
            <ChevronRight size={14} />
            <Terminal size={13} />
            {C.plugins.commands}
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

      {tools.length > 0 && (
        <details className="agent-builtins">
          <summary>
            <ChevronRight size={14} />
            {C.plugins.builtins}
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
