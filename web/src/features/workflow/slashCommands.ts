import {
  Eraser, HelpCircle, History, Layers, SlidersHorizontal, Square, SquarePen,
  type LucideIcon,
} from 'lucide-react'
import type { DshCommandItem, DshStatus } from '../../api/types'
import { AGENT_COPY as C, BUILTIN_COMMANDS } from './agentCopy'

export type CommandSource = 'app' | 'host' | 'skill' | 'plugin' | (string & {})

export interface SlashCommand {
  name: string
  aliases?: readonly string[]
  description: string
  argsHint?: string
  source: CommandSource
  /** 透传给后端的原始 source 值（例如 skill:colabreel / command）。 */
  rawSource?: string
  icon?: LucideIcon
}

export interface CommandState {
  busy: boolean
  locked: boolean
  connected: boolean
  previewing: boolean
  empty: boolean
  resolving?: boolean
}

const BUILTIN_ICONS: Readonly<Record<string, LucideIcon>> = {
  new: SquarePen,
  clear: Eraser,
  history: History,
  model: Layers,
  settings: SlidersHorizontal,
  stop: Square,
  help: HelpCircle,
}

export const RECENT_COMMANDS_KEY = 'colabreel.agent.recentCommands'

export function readRecentCommands(): string[] {
  try {
    const raw = localStorage.getItem(RECENT_COMMANDS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === 'string').slice(0, 5) : []
  } catch {
    return []
  }
}

export function recordRecentCommand(name: string): void {
  try {
    const next = [name, ...readRecentCommands().filter(item => item !== name)].slice(0, 5)
    localStorage.setItem(RECENT_COMMANDS_KEY, JSON.stringify(next))
  } catch {
    /* 私密窗口或存储受限时跳过 */
  }
}

function normalizeHostSource(raw: string | undefined): CommandSource {
  if (!raw || raw === 'command' || raw === 'host') return 'host'
  if (raw === 'skill' || raw.startsWith('skill:')) return 'skill'
  if (raw === 'plugin' || raw.startsWith('plugin:')) return 'plugin'
  return 'host'
}

export function buildCommands(host: readonly DshCommandItem[] | undefined): SlashCommand[] {
  const builtins: SlashCommand[] = BUILTIN_COMMANDS.map(cmd => ({
    name: cmd.name,
    aliases: cmd.aliases,
    argsHint: cmd.argsHint,
    description: cmd.description,
    source: 'app',
    rawSource: 'app',
    icon: BUILTIN_ICONS[cmd.name],
  }))
  const seen = new Set(builtins.map(cmd => cmd.name.toLowerCase()))
  const extras: SlashCommand[] = []
  for (const item of host ?? []) {
    const name = item.name.trim().replace(/^\/+/, '')
    if (!name || item.source === 'app') continue
    const lower = name.toLowerCase()
    if (seen.has(lower)) continue
    seen.add(lower)
    extras.push({
      name,
      description: item.description || '',
      argsHint: item.args_hint || undefined,
      source: normalizeHostSource(item.source),
      rawSource: item.source || 'command',
    })
  }
  return [...builtins, ...extras]
}

export function disabledReason(cmd: SlashCommand, s: CommandState): string | null {
  const d = C.agent.slash.disabled
  if (cmd.source === 'app') {
    switch (cmd.name) {
      case 'new':
        if (s.resolving) return C.settings.loading
        return s.previewing ? d.preview : null
      case 'clear':
        if (s.resolving) return C.settings.loading
        if (s.previewing) return d.preview
        return s.empty ? d.empty : null
      case 'history':
      case 'settings':
      case 'help':
        return null
      case 'model':
        return !s.connected ? d.offline : null
      case 'stop':
        if (s.resolving) return C.settings.loading
        return !s.busy ? d.idle : null
      default:
        return null
    }
  }
  if (s.resolving) return C.settings.loading
  if (s.previewing) return d.preview
  if (s.locked) return d.locked
  if (!s.connected) return d.offline
  if (s.busy) return d.busy
  return null
}

export function parseSlash(
  text: string,
  caret: number,
): { mode: 'menu'; query: string } | { mode: 'args'; name: string; args: string } | null {
  if (!text.startsWith('/')) return null
  const wsIdx = text.search(/\s/)
  if (wsIdx === -1) {
    if (caret < 1) return null
    return { mode: 'menu', query: text.slice(1) }
  }
  if (text[wsIdx] === '\n') return null
  const name = text.slice(1, wsIdx)
  if (!name) return null
  return { mode: 'args', name, args: text.slice(wsIdx + 1) }
}

function mergeRanges(indices: number[]): [number, number][] {
  const ranges: [number, number][] = []
  for (const idx of indices) {
    const prev = ranges.at(-1)
    if (prev && prev[1] === idx) prev[1] = idx + 1
    else ranges.push([idx, idx + 1])
  }
  return ranges
}

function matchSubsequence(haystack: string, needle: string): [number, number][] | null {
  const indices: number[] = []
  let pos = 0
  for (let i = 0; i < needle.length; i++) {
    const found = haystack.indexOf(needle[i], pos)
    if (found === -1) return null
    indices.push(found)
    pos = found + 1
  }
  return mergeRanges(indices)
}

function matchBoundaryPrefix(nameLower: string, q: string): [number, number][] | null {
  for (let i = 1; i < nameLower.length; i++) {
    const prev = nameLower[i - 1]
    if ((prev === '-' || prev === '_') && nameLower.startsWith(q, i)) {
      return [[i, i + q.length]]
    }
  }
  return null
}

interface RankedEntry {
  cmd: SlashCommand
  marks: [number, number][]
  score: number
}

export function rankCommands(
  list: readonly SlashCommand[],
  query: string,
): { cmd: SlashCommand; marks: [number, number][] }[] {
  const q = query.trim().toLowerCase()
  if (!q) return list.map(cmd => ({ cmd, marks: [] }))

  const scored: RankedEntry[] = []
  for (const cmd of list) {
    const nameLower = cmd.name.toLowerCase()
    const aliases = (cmd.aliases ?? []).map(a => a.toLowerCase())
    const descLower = cmd.description.toLowerCase()

    if (nameLower === q) {
      scored.push({ cmd, marks: [[0, cmd.name.length]], score: 5 })
      continue
    }
    if (aliases.includes(q)) {
      scored.push({ cmd, marks: [], score: 5 })
      continue
    }
    if (nameLower.startsWith(q)) {
      scored.push({ cmd, marks: [[0, q.length]], score: 4 })
      continue
    }
    if (aliases.some(a => a.startsWith(q))) {
      scored.push({ cmd, marks: [], score: 4 })
      continue
    }
    const boundary = matchBoundaryPrefix(nameLower, q)
    if (boundary) {
      scored.push({ cmd, marks: boundary, score: 3 })
      continue
    }
    const subseq = matchSubsequence(nameLower, q)
    if (subseq) {
      scored.push({ cmd, marks: subseq, score: 2 })
      continue
    }
    if (descLower.includes(q)) {
      scored.push({ cmd, marks: [], score: 1 })
    }
  }

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score
    const aApp = a.cmd.source === 'app' ? 0 : 1
    const bApp = b.cmd.source === 'app' ? 0 : 1
    if (aApp !== bApp) return aApp - bApp
    return a.cmd.name.localeCompare(b.cmd.name)
  })

  return scored.map(({ cmd, marks }) => ({ cmd, marks }))
}

type DshModelGroup = NonNullable<DshStatus['groups']>[number]

export function matchModel(
  groups: readonly DshModelGroup[],
  routable: readonly string[],
  query: string,
): { provider: string; model: string }[] {
  const routableSet = new Set(routable)
  const q = query.trim().toLowerCase()
  const all: { provider: string; model: string; label: string }[] = []

  for (const g of groups) {
    if (!routableSet.has(g.id) || g.id.startsWith('studio-') || !g.models.length) continue
    for (const m of g.models) {
      all.push({ provider: g.id, model: m.id, label: m.name || m.id })
    }
  }

  if (!q) return all.map(({ provider, model }) => ({ provider, model }))

  const matched = all.filter(item =>
    item.model.toLowerCase().includes(q)
    || item.label.toLowerCase().includes(q)
    || item.provider.toLowerCase().includes(q),
  )

  matched.sort((a, b) => {
    const aExact = a.model.toLowerCase() === q || a.label.toLowerCase() === q ? 0 : 1
    const bExact = b.model.toLowerCase() === q || b.label.toLowerCase() === q ? 0 : 1
    if (aExact !== bExact) return aExact - bExact
    const aPre = a.model.toLowerCase().startsWith(q) || a.label.toLowerCase().startsWith(q) ? 0 : 1
    const bPre = b.model.toLowerCase().startsWith(q) || b.label.toLowerCase().startsWith(q) ? 0 : 1
    if (aPre !== bPre) return aPre - bPre
    return a.model.localeCompare(b.model)
  })

  return matched.map(({ provider, model }) => ({ provider, model }))
}
