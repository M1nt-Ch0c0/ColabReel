import type { PortSpec, StepCatalogItem, StepType, WfDef, WfStep } from '../../api/types'
import {
  GENERATED_INFRA_CONFIG_FIELDS,
  GENERATED_STEP_CATALOG,
  GENERATED_TEMPLATE_FIELDS,
} from '../../api/generatedCatalog'

export type Point = { x: number; y: number }

export const PORT_LABELS: Record<string, string> = {
  scenes_from: '分镜',
  keyframe_from: '关键帧',
  prompts_from: '视频提示词',
  clips_from: '视频片段',
  video_from: '参考视频',
  ref_sources: '参考图',
  extra_ref_sources: '补充参考图',
}

export const INFRA_CONFIG_FIELDS: readonly string[] = GENERATED_INFRA_CONFIG_FIELDS

// Derived from Python SSOT (definitions.py & graph.py) via generatedCatalog.ts.
export const LEGACY_PORTS: Record<StepType, Record<string, PortSpec>> = Object.fromEntries(
  GENERATED_STEP_CATALOG.map(item => [item.type, item.input_ports ?? {}]),
) as Record<StepType, Record<string, PortSpec>>

export const LEGACY_TEMPLATE_FIELDS: Partial<Record<StepType, string[]>> = Object.fromEntries(
  Object.entries(GENERATED_TEMPLATE_FIELDS).map(([stepType, fields]) => [stepType, [...fields]]),
) as Partial<Record<StepType, string[]>>

type Catalog = readonly StepCatalogItem[] | undefined

function portSpecs(type: StepType, catalog: Catalog): Record<string, PortSpec> {
  return catalog?.find(c => c.type === type)?.input_ports ?? LEGACY_PORTS[type] ?? {}
}

const TEMPLATE_LABEL: Record<string, string> = {
  url: '网址模板',
  search_query: '检索模板',
  instruction: '指令模板',
  prompt_template: '提示词模板',
}
const TEMPLATE = /\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}/g
const TEMPLATE_CHECK = /\{\{\s*[A-Za-z0-9_.-]+\s*\}\}/

export function hasTemplateExpr(value: string): boolean {
  return TEMPLATE_CHECK.test(value)
}

export const OUTPUT_LABEL: Record<StepType, string> = {
  asset_input: '素材',
  llm_script: '脚本',
  web_asset_fetch: '参考图',
  image_gen: '关键帧',
  h3_prompt: '提示词',
  video_gen: '片段',
  video_stitch: '成片',
}

export type Socket = { step: string; field: string; source?: string; slot?: number }
export type InputSocket = Socket & { label: string; template?: boolean }

export function autoChainEnabled(config: Record<string, unknown>): boolean {
  const raw = config.auto_chain
  return raw === true || (typeof raw === 'object' && raw !== null && !!(raw as { enabled?: unknown }).enabled)
}

export function normalizeMultiSource(raw: unknown): string[] {
  if (Array.isArray(raw)) {
    return raw.filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
  }
  if (typeof raw === 'string' && raw.trim()) return [raw.trim()]
  return []
}

export function activeFields({ type, config }: Pick<WfStep, 'type' | 'config'>, catalog: Catalog) {
  return Object.entries(portSpecs(type, catalog)).filter(([field, spec]) => {
    if (field === 'video_from' && autoChainEnabled(config)) return true
    const condition = spec.active_when === undefined ? LEGACY_PORTS[type]?.[field]?.active_when : spec.active_when
    if (!condition) return true
    const value = config[condition.field]
    if ('equals' in condition) return value === condition.equals
    if (typeof value === 'string') {
      const trimmed = value.trim()
      return !trimmed || hasTemplateExpr(trimmed)
    }
    return Array.isArray(value) ? value.length === 0 : !value
  })
}

function templateSource(path: string, step: WfStep) {
  const root = path.split('.')[0]
  if ((root === 'scene' && step.type === 'image_gen')
      || (root === 'scene_count' && step.type === 'llm_script')) return ''
  return root
}

export function sockets(step: WfStep, steps: WfStep[], catalog: Catalog): InputSocket[] {
  const inputs: InputSocket[] = []
  for (const [field, spec] of activeFields(step, catalog)) {
    const label = PORT_LABELS[field] ?? field
    const value = step.config[field]
    if (spec.multiple) {
      const items = normalizeMultiSource(value)
      for (const [i, source] of items.entries()) {
        inputs.push({ step: step.id, field, source, slot: i, label: `${label} ${i + 1}` })
      }
      inputs.push({ step: step.id, field, label })
      continue
    }
    inputs.push({ step: step.id, field, label, source: typeof value === 'string' && value || undefined })
  }
  const tplFields = catalog?.find(c => c.type === step.type)?.template_fields ?? LEGACY_TEMPLATE_FIELDS[step.type] ?? []
  for (const field of tplFields) {
    const text = step.config[field]
    if (typeof text !== 'string') continue
    const sources = new Set(Array.from(text.matchAll(TEMPLATE), match => templateSource(match[1], step)))
    for (const source of sources) {
      if (source && steps.some(s => s.id === source)) {
        inputs.push({ step: step.id, field, source, label: `${TEMPLATE_LABEL[field] || field} · ${source}`, template: true })
      }
    }
  }
  return inputs
}

export function accepts(target: WfStep, field: string, output: WfStep, catalog: Catalog) {
  return target.id !== output.id && !!portSpecs(target.type, catalog)[field]?.source_types.includes(output.type)
}

export function setSource(step: WfStep, socket: Socket, source: string, catalog: Catalog): WfStep {
  const field = socket.field
  const spec = portSpecs(step.type, catalog)[field]
  const config = { ...step.config }
  if (!spec) {
    if (typeof config[field] === 'string' && socket.source) {
      config[field] = config[field].replace(TEMPLATE, (match, path: string) =>
        templateSource(path, step) === socket.source ? '' : match)
    }
  } else if (spec.multiple) {
    const list = normalizeMultiSource(config[field])
    if (socket.slot !== undefined) {
      const next = [...list]
      if (source && (!list.includes(source) || source === socket.source)) next[socket.slot] = source
      if (!source) next.splice(socket.slot, 1)
      config[field] = next
    } else if (socket.source) {
      config[field] = list.filter(id => id !== socket.source)
    } else if (source && !list.includes(source)) {
      config[field] = [...list, source]
    }
  } else {
    config[field] = source
    if (field === 'video_from' && source) config.video_round_id = ''
  }
  return { ...step, config }
}

export function removeNode(workflow: WfDef, id: string, catalog: Catalog) {
  const steps = workflow.steps.filter(s => s.id !== id).map(step => {
    let next = step
    // Clear dormant inputs as well, so changing video modes cannot revive a deleted source.
    for (const field of Object.keys(portSpecs(step.type, catalog))) {
      const value = step.config[field]
      if (value === id || (Array.isArray(value) && value.includes(id))) {
        next = setSource(next, { step: step.id, field, source: id }, '', catalog)
      }
    }
    for (const socket of sockets(step, workflow.steps, catalog)) {
      if (socket.template && socket.source === id) next = setSource(next, socket, '', catalog)
    }
    return next
  })
  return { ...workflow, steps }
}

const STEP_ID_PREFIX: Partial<Record<StepType, string>> = {
  video_stitch: 'stitch',
}

export function newNode(catalog: StepCatalogItem, steps: WfStep[], position?: Point): WfStep {
  const base = STEP_ID_PREFIX[catalog.type] ?? catalog.type.split('_')[0]
  let id = base
  let n = 1
  while (steps.some(step => step.id === id)) id = `${base}_${++n}`
  const config = structuredClone(catalog.default_config ?? {}) as Record<string, unknown>
  for (const [field, spec] of Object.entries(catalog.input_ports ?? LEGACY_PORTS[catalog.type] ?? {})) {
    config[field] = spec.multiple ? [] : ''
  }
  if (catalog.type === 'image_gen' || catalog.type === 'video_gen') {
    config.runtime_endpoint = ''
    for (const key of INFRA_CONFIG_FIELDS) delete config[key]
  }
  return { id, type: catalog.type, name: catalog.label, enabled: true, pause_after: false, config, position }
}

const STEP_ID_RE = /^[A-Za-z0-9_-]{1,48}$/

const ALL_SOURCE_TYPES: Record<string, readonly string[]> = Object.fromEntries(
  Object.values(LEGACY_PORTS).flatMap(ports =>
    Object.entries(ports).map(([field, spec]) => [field, spec.source_types]),
  ),
)

export interface GraphValidationIssue {
  code: 'upstream_invalid' | 'dependency_cycle'
  step_id: string
  field: string
  source: string
  message: string
}

function findCyclePath(
  parents: ReadonlyMap<string, ReadonlySet<string>>,
  remaining: readonly string[],
): string[] {
  const remainingSet = new Set(remaining)
  for (const sid of remaining) {
    if (parents.get(sid)?.has(sid)) return [sid, sid]
  }
  const visited = new Set<string>()
  const path: string[] = []
  const pathIndex = new Map<string, number>()

  function dfs(node: string): string[] | null {
    visited.add(node)
    pathIndex.set(node, path.length)
    path.push(node)
    for (const parent of parents.get(node) ?? []) {
      if (!remainingSet.has(parent)) continue
      const idx = pathIndex.get(parent)
      if (idx !== undefined) {
        return [...path.slice(idx), parent]
      }
      if (!visited.has(parent)) {
        const found = dfs(parent)
        if (found) return found
      }
    }
    path.pop()
    pathIndex.delete(node)
    return null
  }

  for (const sid of remaining) {
    if (!visited.has(sid)) {
      const found = dfs(sid)
      if (found) return found
    }
  }
  return [...remaining]
}

export function stepParents(steps: readonly WfStep[], catalog: Catalog): Map<string, Set<string>> {
  const nodes = new Map(steps.map(step => [step.id, step]))
  const parents = new Map<string, Set<string>>(steps.map(step => [step.id, new Set<string>()]))
  for (const step of steps) {
    const specs = portSpecs(step.type, catalog)
    const stepInputs = sockets(step, steps as WfStep[], catalog)
    const deps = parents.get(step.id)!
    for (const sock of stepInputs) {
      if (!sock.source) continue
      const upstream = nodes.get(sock.source)
      if (!upstream) continue
      if (sock.template || !!specs[sock.field]?.source_types.includes(upstream.type)) {
        deps.add(upstream.id)
      }
    }
  }
  return parents
}

export function validateWorkflowGraph(
  steps: readonly WfStep[],
  catalog: Catalog,
): { ok: true; issues: [] } | { ok: false; message: string; issues: GraphValidationIssue[] } {
  const issues: GraphValidationIssue[] = []
  const pushIssue = (
    step_id: string,
    field: string,
    source: string,
    message: string,
    code: GraphValidationIssue['code'] = 'upstream_invalid',
  ) => {
    issues.push({ code, step_id, field, source, message })
  }

  const nodes = new Map<string, WfStep>()
  for (const step of steps) {
    if (!step.id || !STEP_ID_RE.test(step.id)) {
      pushIssue(step.id || '', '', '', `步骤 ID 无效：${step.id}`)
      continue
    }
    if (nodes.has(step.id)) {
      pushIssue(step.id, '', '', `步骤 ID 重复：${step.id}`)
      continue
    }
    nodes.set(step.id, step)
  }

  const parents = new Map<string, Set<string>>([...nodes.keys()].map(id => [id, new Set<string>()]))

  for (const step of steps) {
    const sid = step.id
    if (!parents.has(sid)) continue
    const cfg = (step.config ?? {}) as Record<string, unknown>
    const specs = portSpecs(step.type, catalog)
    const allowedFields = new Set(Object.keys(specs))

    // Reject populated port fields that do not exist on this step type.
    for (const field of Object.keys(cfg)) {
      if (Object.hasOwn(ALL_SOURCE_TYPES, field) && !allowedFields.has(field)) {
        const val = cfg[field]
        const nonEmpty = Array.isArray(val) ? val.length > 0 : Boolean(val)
        if (nonEmpty) {
          pushIssue(sid, field, '', `${sid}（${step.type}）没有输入端口 ${field}`)
        }
      }
    }

    // Validate active port fields and record parent edges (retaining self-edges for cycle detection).
    for (const [field, spec] of activeFields(step, catalog)) {
      if (!(field in cfg)) continue
      const value = cfg[field]
      let sources: unknown[]
      if (field === 'clips_from') {
        if (value === '' || value == null || (Array.isArray(value) && value.length === 0)) continue
        if (Array.isArray(value)) sources = value
        else if (typeof value === 'string') sources = [value]
        else {
          pushIssue(sid, field, '', `${sid}.${field} 需要上游步骤 ID 或步骤 ID 列表`)
          continue
        }
      } else if (spec.multiple) {
        if (value == null) continue
        if (!Array.isArray(value)) {
          pushIssue(sid, field, '', `${sid}.${field} 需要上游步骤 ID 列表`)
          continue
        }
        sources = value
      } else {
        if (value === '' || value == null) continue
        sources = [value]
      }
      for (const source of sources) {
        if (typeof source !== 'string' || !STEP_ID_RE.test(source)) {
          pushIssue(sid, field, '', `${sid}.${field} 需要有效的上游步骤 ID`)
          continue
        }
        const upstream = nodes.get(source)
        if (!upstream || !spec.source_types.includes(upstream.type)) {
          const label = field === 'video_from' ? '上游视频步骤' : '上游步骤'
          pushIssue(sid, field, source, `${sid}.${field} 引用的${label} ${source} 不存在或类型不符`)
        } else {
          parents.get(sid)!.add(source)
        }
      }
    }

    // Validate template references and record parent edges (retaining self-edges for cycle detection).
    const tplFields = catalog?.find(c => c.type === step.type)?.template_fields ?? LEGACY_TEMPLATE_FIELDS[step.type] ?? []
    for (const field of tplFields) {
      const text = cfg[field]
      if (typeof text !== 'string' || !text) continue
      for (const match of text.matchAll(TEMPLATE)) {
        const root = templateSource(match[1], step)
        if (!root) continue
        if (nodes.has(root)) {
          parents.get(sid)!.add(root)
        } else if (!['topic', 'vars', 'scene', 'scene_count'].includes(root)) {
          pushIssue(sid, field, root, `${sid}.${field} 引用的步骤 ${root} 不存在`)
        }
      }
    }
  }

  // Detect dependency cycles (including self-edges) using Kahn's algorithm.
  const inDegree = new Map<string, number>()
  const children = new Map<string, string[]>([...nodes.keys()].map(id => [id, []]))
  for (const [sid, deps] of parents.entries()) {
    inDegree.set(sid, deps.size)
    for (const dep of deps) {
      children.get(dep)?.push(sid)
    }
  }
  const ready = [...nodes.keys()].filter(id => (inDegree.get(id) ?? 0) === 0)
  let visitedCount = 0
  while (ready.length) {
    const sid = ready.shift()!
    visitedCount++
    for (const child of children.get(sid) ?? []) {
      const nextDeg = (inDegree.get(child) ?? 0) - 1
      inDegree.set(child, nextDeg)
      if (nextDeg === 0) ready.push(child)
    }
  }
  if (visitedCount !== nodes.size) {
    const remaining = [...nodes.keys()].filter(id => (inDegree.get(id) ?? 0) > 0)
    const cycle = findCyclePath(parents, remaining)
    const last = cycle[cycle.length - 1] ?? remaining[0] ?? ''
    const prev = cycle[cycle.length - 2] ?? last
    pushIssue(last, '', prev, `工作流存在循环依赖：${cycle.join(' → ')}`, 'dependency_cycle')
  }

  if (issues.length) {
    const uniqueMessages = [...new Set(issues.map(item => item.message))]
    return { ok: false, message: uniqueMessages.join('。'), issues }
  }
  return { ok: true, issues: [] }
}

export function topologicalStepOrder(
  steps: readonly WfStep[],
  catalog: Catalog,
): { order: WfStep[]; cycle: string[] | null } {
  const parents = stepParents(steps, catalog)
  const inDegree = new Map<string, number>()
  const children = new Map<string, string[]>(steps.map(step => [step.id, []]))
  const rank = new Map<string, number>(steps.map((step, i) => [step.id, i]))
  for (const step of steps) {
    const deps = parents.get(step.id)!
    inDegree.set(step.id, deps.size)
    for (const dep of deps) {
      children.get(dep)?.push(step.id)
    }
  }
  const byId = new Map(steps.map(step => [step.id, step]))
  const ready = steps.filter(step => (inDegree.get(step.id) ?? 0) === 0).map(step => step.id)
  const order: WfStep[] = []
  while (ready.length) {
    ready.sort((a, b) => (rank.get(a) ?? 0) - (rank.get(b) ?? 0))
    const sid = ready.shift()!
    order.push(byId.get(sid)!)
    for (const child of children.get(sid) ?? []) {
      const nextDeg = (inDegree.get(child) ?? 0) - 1
      inDegree.set(child, nextDeg)
      if (nextDeg === 0) ready.push(child)
    }
  }
  if (order.length !== steps.length) {
    const remaining = steps.filter(step => (inDegree.get(step.id) ?? 0) > 0).map(step => step.id)
    return { order, cycle: findCyclePath(parents, remaining) }
  }
  return { order, cycle: null }
}

export function downstreamStepIds(steps: readonly WfStep[], startId: string, catalog: Catalog): Set<string> {
  const parents = stepParents(steps, catalog)
  const children = new Map<string, string[]>(steps.map(step => [step.id, []]))
  for (const [sid, deps] of parents.entries()) {
    for (const dep of deps) children.get(dep)?.push(sid)
  }
  const visited = new Set<string>()
  const stack = [startId]
  while (stack.length) {
    const sid = stack.pop()!
    if (visited.has(sid)) continue
    visited.add(sid)
    for (const child of children.get(sid) ?? []) {
      if (!visited.has(child)) stack.push(child)
    }
  }
  return visited
}

export const NODE_WIDTH = 304
export const coordinate = (value: number) => Math.max(0, Math.min(8000, Math.round(value)))

export function layout(steps: WfStep[], inputs: Map<string, InputSocket[]>, heights: Map<string, number>, catalog: Catalog) {
  const points = new Map<string, Point>()
  const levels = new Map<string, number>()
  const nodes = new Map(steps.map(step => [step.id, step]))
  // Resolve dependencies independently of the saved step order. Cycles can exist in a local draft.
  for (let pass = 0; pass < steps.length; pass++) {
    let progressed = false
    for (const step of steps) {
      if (levels.has(step.id)) continue
      const parents = (inputs.get(step.id) ?? []).flatMap(s => {
        const source = s.source && nodes.get(s.source)
        return source && (s.template || accepts(step, s.field, source, catalog)) ? [source.id] : []
      })
      if (parents.every(id => levels.has(id))) {
        levels.set(step.id, Math.max(0, ...parents.map(id => (levels.get(id) ?? 0) + 1)))
        progressed = true
      }
    }
    if (!progressed) break
  }
  // Place cyclic nodes at one column beyond any already-resolved parent (or column 0).
  for (const step of steps) {
    if (levels.has(step.id)) continue
    const resolvedParents = (inputs.get(step.id) ?? [])
      .map(s => (s.source ? levels.get(s.source) : undefined))
      .filter((lvl): lvl is number => lvl !== undefined)
    levels.set(step.id, resolvedParents.length ? Math.max(...resolvedParents) + 1 : 0)
  }
  for (const step of steps) {
    if (step.position) {
      points.set(step.id, { x: coordinate(step.position.x), y: coordinate(step.position.y) })
    }
  }
  for (const step of steps) {
    if (points.has(step.id)) continue
    let x = 28 + (levels.get(step.id) ?? 0) * (NODE_WIDTH + 88)
    let y = 24
    const height = heights.get(step.id) ?? 280
    for (const [id, p] of [...points].sort((a, b) => a[1].y - b[1].y)) {
      const bottom = p.y + (heights.get(id) ?? 280) + 32
      if (Math.abs(p.x - x) < NODE_WIDTH + 32 && y < bottom && y + height + 32 > p.y) y = bottom
    }
    if (y > 8000) {
      const maxX = points.size ? Math.max(...Array.from(points.values(), p => p.x)) : 28
      x = maxX + NODE_WIDTH + 88
      y = 24
    }
    points.set(step.id, { x: coordinate(x), y: coordinate(y) })
  }
  return points
}
