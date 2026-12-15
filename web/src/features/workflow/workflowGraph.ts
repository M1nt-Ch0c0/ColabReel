import type { PortSpec, StepCatalogItem, StepType, WfDef, WfStep } from '../../api/types'

export type Point = { x: number; y: number }
export const PORT_LABELS: Record<string, string> = {
  scenes_from: '分镜', keyframe_from: '关键帧', prompts_from: '视频提示词', clips_from: '视频片段',
  video_from: '参考视频', ref_sources: '参考图', extra_ref_sources: '补充参考图',
}
// Catalogs served before input_ports was introduced, including offline previews.
const referenceVideo = { field: 'workflow', equals: 'ref2va' }
const images: PortSpec = { source_types: ['asset_input', 'web_asset_fetch', 'image_gen'], multiple: true, active_when: null }
const scenes: PortSpec = { source_types: ['llm_script'], multiple: false, active_when: null }
const videoPorts: Record<string, PortSpec> = {
  scenes_from: scenes, keyframe_from: { source_types: ['image_gen', 'asset_input'], multiple: false, active_when: null },
  extra_ref_sources: { ...images, active_when: referenceVideo },
  video_from: { source_types: ['video_gen', 'video_stitch'], multiple: false, active_when: referenceVideo },
}
export const LEGACY_PORTS: Record<StepType, Record<string, PortSpec>> = {
  asset_input: {}, llm_script: {}, web_asset_fetch: { scenes_from: scenes },
  image_gen: { scenes_from: scenes, ref_sources: images }, h3_prompt: videoPorts,
  video_gen: { ...videoPorts, prompts_from: { source_types: ['h3_prompt'], multiple: false, active_when: null } },
  video_stitch: { clips_from: { source_types: ['video_gen'], multiple: true, active_when: { field: 'clip_round_ids', empty: true } } },
}
type Catalog = StepCatalogItem[] | undefined
function portSpecs(type: StepType, catalog: Catalog) {
  return catalog?.find(c => c.type === type)?.input_ports ?? LEGACY_PORTS[type]
}
// Only these fields pass through render_template in the workflow executor.
export const LEGACY_TEMPLATE_FIELDS: Partial<Record<StepType, string[]>> = {
  llm_script: ['instruction'], web_asset_fetch: ['url', 'search_query', 'instruction'],
  image_gen: ['prompt_template'], h3_prompt: ['instruction'],
}
const TEMPLATE_LABEL: Record<string, string> = { url: '网址模板', search_query: '检索模板', instruction: '指令模板', prompt_template: '提示词模板' }
const TEMPLATE = /\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}/g
export const OUTPUT_LABEL: Record<StepType, string> = {
  asset_input: '素材', llm_script: '脚本', web_asset_fetch: '参考图', image_gen: '关键帧',
  h3_prompt: '提示词', video_gen: '片段', video_stitch: '成片',
}
export type Socket = { step: string; field: string; source?: string; slot?: number }
export type InputSocket = Socket & { label: string; template?: boolean }

export function autoChainEnabled(config: Record<string, unknown>): boolean {
  const raw = config.auto_chain
  return raw === true || (typeof raw === 'object' && raw !== null && !!(raw as { enabled?: unknown }).enabled)
}

export function activeFields({ type, config }: Pick<WfStep, 'type' | 'config'>, catalog: Catalog) {
  return Object.entries(portSpecs(type, catalog)).filter(([field, spec]) => {
    if (field === 'video_from' && autoChainEnabled(config)) return true
    const condition = spec.active_when === undefined ? LEGACY_PORTS[type][field]?.active_when : spec.active_when
    if (!condition) return true
    const value = config[condition.field]
    if ('equals' in condition) return value === condition.equals
    return Array.isArray(value) ? value.length === 0 : !value
  })
}

function templateSource(path: string, step: WfStep) {
  const root = path.split('.')[0]
  if ((root === 'scene' && step.type === 'image_gen') ||
      (root === 'scene_count' && step.type === 'llm_script')) return ''
  return root
}

export function sockets(step: WfStep, steps: WfStep[], catalog: Catalog): InputSocket[] {
  const inputs: InputSocket[] = []
  for (const [field, spec] of activeFields(step, catalog)) {
    const label = PORT_LABELS[field] ?? field
    const value = step.config[field]
    if (spec.multiple) {
      const items = Array.isArray(value) ? value : (typeof value === 'string' && value ? [value] : [])
      for (const [i, source] of items.entries()) {
        if (typeof source === 'string' && source) inputs.push({ step: step.id, field, source, slot: i, label: label + ' ' + (i + 1) })
      }
      inputs.push({ step: step.id, field, label })
      continue
    }
    inputs.push({ step: step.id, field, label, source: typeof value === 'string' && value || undefined })
  }
  for (const field of catalog?.find(c => c.type === step.type)?.template_fields ?? LEGACY_TEMPLATE_FIELDS[step.type] ?? []) {
    const text = step.config[field]
    if (typeof text !== 'string') continue
    const sources = new Set(Array.from(text.matchAll(TEMPLATE), match => templateSource(match[1], step)))
    for (const source of sources) {
      if (steps.some(s => s.id === source)) inputs.push({ step: step.id, field, source, label: (TEMPLATE_LABEL[field] || field) + ' · ' + source, template: true })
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
    const raw = config[field]
    const list: string[] = Array.isArray(raw) ? raw : (typeof raw === 'string' && raw ? [raw] : [])
    if (socket.slot !== undefined) {
      const next = [...list]
      if (source && (!list.includes(source) || source === socket.source)) next[socket.slot] = source
      if (!source) next.splice(socket.slot, 1)
      config[field] = next
    } else if (socket.source) {
      config[field] = list.filter(id => id !== socket.source)
    } else if (source && !list.includes(source)) config[field] = [...list, source]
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
      if (value === id || (Array.isArray(value) && value.includes(id))) next = setSource(next, { step: step.id, field, source: id }, '', catalog)
    }
    for (const socket of sockets(step, workflow.steps, catalog)) {
      if (socket.template && socket.source === id) next = setSource(next, socket, '', catalog)
    }
    return next
  })
  return { ...workflow, steps }
}

export function newNode(catalog: StepCatalogItem, steps: WfStep[], position?: Point): WfStep {
  const base = catalog.type.split('_')[0]
  let id = base, n = 1
  while (steps.some(step => step.id === id)) id = base + '_' + ++n
  const config = structuredClone(catalog.default_config)
  for (const [field, spec] of Object.entries(catalog.input_ports ?? LEGACY_PORTS[catalog.type])) config[field] = spec.multiple ? [] : ''
  if (catalog.type === 'image_gen' || catalog.type === 'video_gen') {
    config.runtime_endpoint = ''
    for (const key of ['gpu', 'gpu_pool', 'poll_rounds', 'poll_all_proxies']) delete config[key]
  }
  return { id, type: catalog.type, name: catalog.label, enabled: true, pause_after: false, config, position }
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
      const parents = inputs.get(step.id)!.flatMap(s => {
        const source = s.source && nodes.get(s.source)
        return source && (s.template || accepts(step, s.field, source, catalog)) ? [source.id] : []
      })
      if (parents.every(id => levels.has(id))) {
        levels.set(step.id, Math.max(0, ...parents.map(id => levels.get(id)! + 1)))
        progressed = true
      }
    }
    if (!progressed) break
  }
  for (const step of steps) if (step.position) points.set(step.id, step.position)
  for (const step of steps) {
    if (points.has(step.id)) continue
    let x = 28 + (levels.get(step.id) || 0) * (NODE_WIDTH + 88), y = 24
    const height = heights.get(step.id) ?? 280
    for (const [id, p] of [...points].sort((a, b) => a[1].y - b[1].y)) {
      const bottom = p.y + (heights.get(id) ?? 280) + 32
      if (Math.abs(p.x - x) < NODE_WIDTH + 32 && y < bottom && y + height + 32 > p.y) y = bottom
    }
    if (y > 8000) { x = Math.max(...Array.from(points.values(), p => p.x)) + NODE_WIDTH + 88; y = 24 }
    points.set(step.id, { x: coordinate(x), y })
  }
  return points
}
