import { Blocks, ChevronRight, CircleAlert, ExternalLink, Play, Sparkles } from 'lucide-react'
import type { AgentPlugins as Inventory } from '../../api/types'
import { AGENT_COPY as C, toolLabel } from './agentCopy'

export function AgentPlugins({ data, loadFailed, retry, tryTiming, disabled }: {
  data: Inventory | null; loadFailed: boolean; retry: () => void;
  tryTiming: () => void; disabled: boolean;
}) {
  const tools = Object.keys(data?.builtin_tools ?? {})
  const plugins = data?.plugins ?? []
  const skills = data?.skills ?? []

  return <div className="agent-plugins">
    {loadFailed && <div className="agent-error" role="alert"><CircleAlert size={14} />
      <span>{C.plugins.loadFailed}</span><button className="mini-link" onClick={retry}>{C.plugins.retry}</button>
    </div>}
    {!data && !loadFailed && <span className="agent-working"><span className="spinner" />{C.plugins.loading}</span>}
    {data && <article className="agent-package">
      <div className="package-heading">
        <span className="package-icon"><Blocks size={20} /></span>
        <b>dsh-web · {data.preset} 模式</b>
        <span className="grow" />
        <span className={data.running ? 'tag ok' : 'tag'}>{data.running ? '已连接' : '启动中'}</span>
      </div>
      <p>插件、MCP、技能与模型均在 dsh-web 自由安装管理，本浮窗自动继承并透传工具调用。</p>
      <div className="package-actions">
        <button className="btn sm" disabled={disabled} onClick={tryTiming}>
          <Play size={13} />{C.plugins.tryTiming}
        </button>
        <span className="grow" />
        {data.web_url && (
          <a className="btn sm primary" href={data.web_url} target="_blank" rel="noopener noreferrer">
            <ExternalLink size={13} />打开 dsh-web
          </a>
        )}
      </div>
    </article>}

    {skills.length > 0 && <details className="agent-builtins" open>
      <summary><ChevronRight size={14} /><Sparkles size={13} />技能（Skills）<span className="tabular">{skills.length}</span></summary>
      <ul>{skills.map(sk => <li key={sk.name} title={sk.description}>{sk.name}</li>)}</ul>
    </details>}

    {plugins.length > 0 && <details className="agent-builtins" open>
      <summary><ChevronRight size={14} />已加载插件包<span className="tabular">{plugins.length}</span></summary>
      <ul>{plugins.map(p => <li key={p.name} title={p.description}>
        {p.title || p.name}{p.version ? ` (${p.version})` : ''} · {p.enabled ? '启用' : '停用'}
      </li>)}</ul>
    </details>}

    {!!data && <details className="agent-builtins">
      <summary><ChevronRight size={14} />{C.plugins.builtins}<span className="tabular">{tools.length}</span></summary>
      <ul>{tools.map(id => <li key={id}>{toolLabel(id)}</li>)}</ul>
    </details>}
  </div>
}
