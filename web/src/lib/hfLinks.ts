/**
 * Canonical pure TypeScript Hugging Face repository, weight link, and format parser.
 * Aligned 1:1 with `draw_studio/generation/hf_links.py` and `draw_studio/colab/model_registry.py`.
 */

export const HF_HOSTS = new Set<string>([
  'huggingface.co',
  'www.huggingface.co',
  'hf.co',
  'hf-mirror.com',
])

export const ALLOWED_MODEL_EXTS = new Set<string>([
  '.safetensors',
  '.gguf',
  '.ckpt',
  '.pt',
  '.pth',
  '.bin',
])

export type WeightFormat =
  | 'GGUF'
  | 'NVFP4'
  | 'FP8'
  | 'INT8'
  | 'NF4'
  | 'BF16'
  | 'FP16'
  | 'FP32'
  | 'Q8_0'
  | 'Q6_K'
  | 'Q5_K_M'
  | 'Q4_K_M'
  | 'Q4_0'
  | 'SAFETENSORS'
  | 'WEIGHT'

export type ParseResult<T> =
  | { ok: true; value: T }
  | { ok: false; reason: string; message: string }

export interface ModelLinkSpec {
  raw: string
  source: 'hf' | 'url'
  repo_id: string
  filename: string
  revision: string
  url: string
  basename: string
  ext: string
  format: WeightFormat
}

export interface ModelLinkInputObject {
  raw?: string | null
  url?: string | null
  repo_id?: string | null
  filename?: string | null
  revision?: string | null
}

export interface NormalizedLora {
  repo_id: string
  weight_name: string
  revision?: string
  scale: number
}

export interface LoraLinkInputObject {
  repo_id?: string | null
  weight_name?: string | null
  revision?: string | null
  scale?: number | null
  url?: string | null
}

export interface ModelCatalogHint {
  builtinIds?: readonly string[]
  defaultModel?: string
}

import { GENERATED_IMAGE_MODELS, GENERATED_VIDEO_MODELS } from '../api/generatedCatalog'

const REPO_RE = /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/
const REVISION_RE = /^[A-Za-z0-9._/-]{1,80}$/
const DEFAULT_IMAGE_MODEL = GENERATED_IMAGE_MODELS[0]?.id ?? 'qwen-2.1-bf16'
const DEFAULT_VIDEO_MODEL = GENERATED_VIDEO_MODELS[0]?.id ?? 'minimax-h3'
const DEFAULT_BUILTIN_IMAGE_IDS = new Set(GENERATED_IMAGE_MODELS.map(m => m.id))
const DEFAULT_BUILTIN_VIDEO_IDS = new Set(GENERATED_VIDEO_MODELS.map(m => m.id))
const VIDEO_ALIASES = new Map<string, string>(
  GENERATED_VIDEO_MODELS.flatMap(m => {
    const entries: [string, string][] = [[m.id.toLowerCase(), m.id]]
    if (m.repo) entries.push([m.repo.toLowerCase(), m.id])
    return entries
  }),
)

const GGUF_QUANT_TAGS: readonly [string, WeightFormat][] = [
  ['q8_0', 'Q8_0'],
  ['q6_k', 'Q6_K'],
  ['q5_k_m', 'Q5_K_M'],
  ['q4_k_m', 'Q4_K_M'],
  ['q4_0', 'Q4_0'],
]

const PRECISION_TAGS: readonly [string, WeightFormat][] = [
  ['nvfp4', 'NVFP4'],
  ['fp8', 'FP8'],
  ['int8', 'INT8'],
  ['nf4', 'NF4'],
  ['bf16', 'BF16'],
  ['fp16', 'FP16'],
  ['fp32', 'FP32'],
]

const FORMAT_TAGS: readonly [string, WeightFormat][] = [
  ...PRECISION_TAGS,
  ...GGUF_QUANT_TAGS,
]

function fail<T>(reason: string, message: string): ParseResult<T> {
  return { ok: false, reason, message }
}

function safeDecode(value: string): string | null {
  try {
    return decodeURIComponent(value)
  } catch {
    return null
  }
}

function fileExt(path: string): string {
  const base = path.split('/').pop() || ''
  const dot = base.lastIndexOf('.')
  return dot > 0 ? base.slice(dot).toLowerCase() : ''
}

function matchFormatTags(text: string, tags: readonly [string, WeightFormat][]): WeightFormat | null {
  for (const [tag, label] of tags) {
    if (text.includes(tag)) return label
  }
  return null
}

export function detectWeightFormat(pathText: string): WeightFormat {
  const low = String(pathText || '').replace(/\\/g, '/').toLowerCase()
  const base = low.split('/').pop() || ''
  if (base.endsWith('.gguf')) {
    return matchFormatTags(base, GGUF_QUANT_TAGS) ?? matchFormatTags(low, GGUF_QUANT_TAGS) ?? 'GGUF'
  }
  const matched = matchFormatTags(base, FORMAT_TAGS) ?? matchFormatTags(low, FORMAT_TAGS)
  if (matched) return matched
  if (base.endsWith('.safetensors')) return 'SAFETENSORS'
  return 'WEIGHT'
}

export function isRepositoryId(value: string): boolean {
  if (typeof value !== 'string') return false
  if (!value || value.length > 160 || value.includes('\\')) return false
  if (!REPO_RE.test(value)) return false
  return !value.split('/').some(part => part === '.' || part === '..')
}

export function canonicalVideoModelId(raw: string | null | undefined): string {
  const clean = String(raw ?? '').trim().replace(/^\/+|\/+$/g, '')
  if (!clean) return DEFAULT_VIDEO_MODEL
  return VIDEO_ALIASES.get(clean.toLowerCase()) ?? clean
}

function validateRepoId(repo: string, label: string): ParseResult<string> {
  const clean = String(repo || '').trim().replace(/^\/+|\/+$/g, '')
  if (!isRepositoryId(clean)) {
    return fail('invalid_repo', `${label}仓库格式无效：${clean}`)
  }
  return { ok: true, value: clean }
}

function validateRevision(revision: string | null | undefined, label: string): ParseResult<string> {
  const raw = String(revision || 'main').trim() || 'main'
  const decoded = safeDecode(raw)
  if (decoded === null) {
    return fail('invalid_revision', `${label}分支名无效：${raw}`)
  }
  for (const candidate of [raw, decoded]) {
    if (
      candidate.includes('\\') ||
      candidate.includes('..') ||
      !REVISION_RE.test(candidate) ||
      candidate.split('/').some(part => !part || part === '.' || part === '..')
    ) {
      return fail('invalid_revision', `${label}分支名无效：${raw}`)
    }
  }
  return { ok: true, value: decoded }
}

function validateRelFilename(
  filename: string,
  label: string,
  checkExtension = true,
): ParseResult<{ filename: string; ext: string }> {
  const raw = String(filename || '')
  if (raw.includes('\\')) {
    return fail('invalid_path', `${label}路径非法：${raw.trim()}`)
  }
  const rawParts = raw.trim().replace(/^\/+/, '').split('/').filter(Boolean)
  if (rawParts.some(p => p === '.' || p === '..')) {
    return fail('invalid_path', `${label}路径非法：${raw.trim()}`)
  }
  const decoded = safeDecode(raw)
  if (decoded === null) {
    return fail('invalid_path', `${label}路径非法：${raw.trim()}`)
  }
  const cleanRaw = decoded.trim().replace(/^\/+/, '')
  if (!cleanRaw || cleanRaw.length > 360) {
    return fail('missing_filename', `${label}缺少具体文件路径`)
  }
  if (cleanRaw.includes('\\')) {
    return fail('invalid_path', `${label}路径非法：${cleanRaw}`)
  }
  const parts = cleanRaw.split('/').filter(Boolean)
  if (!parts.length || parts.some(p => p === '.' || p === '..')) {
    return fail('invalid_path', `${label}路径非法：${cleanRaw}`)
  }
  const secondPass = safeDecode(cleanRaw)
  if (
    secondPass !== null &&
    (secondPass.includes('\\') || secondPass.split('/').filter(Boolean).some(p => p === '.' || p === '..'))
  ) {
    return fail('invalid_path', `${label}路径非法：${cleanRaw}`)
  }
  const clean = parts.join('/')
  const ext = fileExt(clean)
  if (checkExtension && !ALLOWED_MODEL_EXTS.has(ext)) {
    return fail(
      'invalid_extension',
      `${label}需指向具体的模型权重文件（如 .safetensors / .gguf），当前：${parts[parts.length - 1]}`,
    )
  }
  return { ok: true, value: { filename: clean, ext } }
}

function buildHfSpec(raw: string, repo: string, rev: string, filename: string, ext: string): ModelLinkSpec {
  const basename = filename.split('/').pop() || filename
  const url = `https://huggingface.co/${repo}/resolve/${rev}/${filename}`
  return {
    raw: raw || url,
    source: 'hf',
    repo_id: repo,
    filename,
    revision: rev,
    url,
    basename,
    ext,
    format: detectWeightFormat(filename),
  }
}

/**
 * Extract the raw URL path before JS `new URL()` normalizes `..` / `.` segments.
 */
function parseHttpUrlStrict(text: string, label: string): ParseResult<{ host: string; rawPath: string; parts: string[] }> {
  const match = /^(https?):\/\/([^/?#]+)([^?#]*)/i.exec(text)
  if (!match) {
    return fail('invalid_url', `${label} URL 格式无效`)
  }
  let parsed: URL
  try {
    parsed = new URL(text)
  } catch {
    return fail('invalid_url', `${label} URL 格式无效`)
  }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !parsed.host) {
    return fail('invalid_url', `${label} URL 格式无效`)
  }
  const rawPath = match[3] || ''
  if (rawPath.includes('\\')) {
    return fail('invalid_path', `${label}路径非法`)
  }
  const rawParts = rawPath.split('/').filter(Boolean)
  if (rawParts.some(p => p === '.' || p === '..')) {
    return fail('invalid_path', `${label}路径非法`)
  }
  const decoded: string[] = []
  for (const seg of rawParts) {
    const dec = safeDecode(seg)
    if (dec === null || dec.includes('\\') || dec.includes('/') || dec === '.' || dec === '..') {
      return fail('invalid_path', `${label}路径非法`)
    }
    decoded.push(dec)
  }
  return {
    ok: true,
    value: { host: parsed.hostname.toLowerCase(), rawPath, parts: decoded },
  }
}

export function parseModelLink(
  input: string | ModelLinkInputObject | null | undefined,
  label = '模型链接',
): ParseResult<ModelLinkSpec> {
  let rawInput: string | null | undefined
  if (input && typeof input === 'object') {
    if (input.repo_id && input.filename) {
      const repoRes = validateRepoId(input.repo_id, label)
      if (!repoRes.ok) return repoRes
      const revRes = validateRevision(input.revision, label)
      if (!revRes.ok) return revRes
      const fnRes = validateRelFilename(input.filename, label)
      if (!fnRes.ok) return fnRes
      return {
        ok: true,
        value: buildHfSpec(String(input.raw || ''), repoRes.value, revRes.value, fnRes.value.filename, fnRes.value.ext),
      }
    }
    rawInput = input.url ?? input.raw ?? ''
  } else {
    rawInput = input
  }

  const text = String(rawInput ?? '').trim()
  if (!text) return fail('empty', `请填写${label}`)
  if (text.length > 500) return fail('too_long', `${label}过长（最多 500 字符）`)

  // 1. HTTP(S) URL
  if (text.startsWith('http://') || text.startsWith('https://')) {
    const urlRes = parseHttpUrlStrict(text, label)
    if (!urlRes.ok) return urlRes
    const { host, rawPath, parts } = urlRes.value
    if (HF_HOSTS.has(host)) {
      if (parts.length >= 5 && (parts[2] === 'blob' || parts[2] === 'resolve' || parts[2] === 'raw')) {
        const repoRes = validateRepoId(`${parts[0]}/${parts[1]}`, `${label} Hugging Face `)
        if (!repoRes.ok) return repoRes
        const revRes = validateRevision(parts[3], label)
        if (!revRes.ok) return revRes
        const fnRes = validateRelFilename(parts.slice(4).join('/'), label)
        if (!fnRes.ok) return fnRes
        return {
          ok: true,
          value: buildHfSpec(text, repoRes.value, revRes.value, fnRes.value.filename, fnRes.value.ext),
        }
      }
      return fail(
        'not_hf_file_url',
        `${label}请粘贴到具体文件页的 Hugging Face 链接（包含 /blob/main/... 或 /resolve/main/...）`,
      )
    }
    if (!parts.length) {
      return fail('missing_filename', `${label} URL 缺少文件名`)
    }
    const fnRes = validateRelFilename(parts[parts.length - 1], label)
    if (!fnRes.ok) return fnRes
    return {
      ok: true,
      value: {
        raw: text,
        source: 'url',
        repo_id: '',
        filename: fnRes.value.filename,
        revision: '',
        url: text,
        basename: fnRes.value.filename,
        ext: fnRes.value.ext,
        format: detectWeightFormat(rawPath),
      },
    }
  }

  // 2. Shorthand: `owner/repo :: path/file.safetensors` or `owner/repo:path/file.safetensors`
  const doubleColon = text.indexOf('::')
  if (doubleColon !== -1) {
    const repoPart = text.slice(0, doubleColon)
    const filePart = text.slice(doubleColon + 2)
    const repoRes = validateRepoId(repoPart, label)
    if (!repoRes.ok) return repoRes
    const fnRes = validateRelFilename(filePart, label)
    if (!fnRes.ok) return fnRes
    return {
      ok: true,
      value: buildHfSpec(text, repoRes.value, 'main', fnRes.value.filename, fnRes.value.ext),
    }
  }
  const singleColon = text.indexOf(':')
  if (singleColon !== -1 && !text.startsWith('/')) {
    const repoCandidate = text.slice(0, singleColon).trim().replace(/^\/+|\/+$/g, '')
    if (isRepositoryId(repoCandidate)) {
      const fnRes = validateRelFilename(text.slice(singleColon + 1), label)
      if (!fnRes.ok) return fnRes
      return {
        ok: true,
        value: buildHfSpec(text, repoCandidate, 'main', fnRes.value.filename, fnRes.value.ext),
      }
    }
  }

  // 3. Path shorthand: `owner/repo/path/to/file.safetensors`
  if (!text.includes('\\')) {
    const segs = text.replace(/^\/+|\/+$/g, '').split('/').filter(Boolean)
    if (segs.length >= 3) {
      const repoCandidate = `${segs[0]}/${segs[1]}`
      if (isRepositoryId(repoCandidate)) {
        const fnRes = validateRelFilename(segs.slice(2).join('/'), label)
        if (!fnRes.ok) return fnRes
        return {
          ok: true,
          value: buildHfSpec(text, repoCandidate, 'main', fnRes.value.filename, fnRes.value.ext),
        }
      }
    }
  }

  return fail(
    'unrecognized_link',
    `${label}格式无法识别，请粘贴 Hugging Face 文件链接或填写 owner/repo :: 路径/文件名`,
  )
}

export function parseModelRepository(
  input: string | null | undefined,
  mode: 'image' | 'video' = 'image',
  catalog?: ModelCatalogHint,
): ParseResult<string> {
  const isVideo = mode === 'video'
  const validBuiltins = catalog?.builtinIds
    ? new Set(catalog.builtinIds)
    : isVideo
      ? DEFAULT_BUILTIN_VIDEO_IDS
      : DEFAULT_BUILTIN_IMAGE_IDS
  const fallback = catalog?.defaultModel ?? (isVideo ? DEFAULT_VIDEO_MODEL : DEFAULT_IMAGE_MODEL)

  const model = String(input ?? '').trim()
  if (!model) return { ok: true, value: fallback }

  if (model.startsWith('http://') || model.startsWith('https://')) {
    const urlRes = parseHttpUrlStrict(model, isVideo ? '视频模型' : '生图模型')
    if (!urlRes.ok) return urlRes
    const { host, parts } = urlRes.value
    if (!HF_HOSTS.has(host)) {
      return fail(
        'unsupported_host',
        isVideo
          ? '视频模型请填内置简称、Hugging Face 仓库 ID（owner/repo）或 huggingface.co 仓库链接'
          : 'Diffusers 生图模型请填 Hugging Face 仓库 ID（owner/repo）或 huggingface.co 仓库链接',
      )
    }
    if (parts.length >= 3 && (parts[2] === 'blob' || parts[2] === 'resolve' || parts[2] === 'raw')) {
      return fail(
        'file_url_not_repo',
        isVideo
          ? 'Hugging Face 视频模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）'
          : 'Diffusers 请填模型仓库 ID（owner/repo），单个权重文件链接请切到 ComfyUI 引擎',
      )
    }
    if (parts.length >= 2 && (parts.length === 2 || parts[2] === 'tree' || parts[2] === 'files')) {
      const candidate = `${parts[0]}/${parts[1]}`
      if (isRepositoryId(candidate)) {
        return { ok: true, value: isVideo ? canonicalVideoModelId(candidate) : candidate }
      }
    }
    return fail(
      'invalid_repo_url',
      isVideo
        ? 'Hugging Face 视频模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）'
        : 'Hugging Face 模型链接应指向仓库主页（如 https://huggingface.co/owner/repo）',
    )
  }

  const trimmed = model.replace(/^\/+|\/+$/g, '')
  if (!trimmed) return { ok: true, value: fallback }
  if (validBuiltins.has(trimmed)) return { ok: true, value: trimmed }
  if (isVideo) {
    const canonical = canonicalVideoModelId(trimmed)
    if (validBuiltins.has(canonical)) return { ok: true, value: canonical }
  }
  if (isRepositoryId(trimmed)) return { ok: true, value: trimmed }

  return fail(
    'invalid_model',
    isVideo
      ? '视频模型应填写内置简称（如 minimax-h3）或 Hugging Face 仓库 ID（owner/repo）'
      : '生图模型应填写内置简称、Hugging Face 仓库 ID（owner/repo）或仓库链接',
  )
}

export function normalizeVideoModel(
  input: string | null | undefined,
  catalog?: ModelCatalogHint,
): ParseResult<string> {
  return parseModelRepository(input, 'video', catalog)
}

export function normalizeLoraLink(
  input: string | LoraLinkInputObject,
  scaleMax = 2.5,
): ParseResult<NormalizedLora> {
  const item: LoraLinkInputObject = typeof input === 'string' ? { url: input } : input || {}
  let repo = String(item.repo_id ?? '').trim().replace(/^\/+|\/+$/g, '')
  let weight = String(item.weight_name ?? '').trim()
  let revision = String(item.revision ?? 'main').trim() || 'main'

  const link =
    item.url ||
    (repo.startsWith('http://') || repo.startsWith('https://') || repo.includes('::') ? repo : '')
  if (link) {
    const specRes = parseModelLink(link, 'LoRA 链接')
    if (!specRes.ok) return specRes
    if (specRes.value.source !== 'hf') {
      return fail('non_hf_lora', 'LoRA 链接目前仅支持 Hugging Face 仓库文件')
    }
    repo = specRes.value.repo_id
    revision = specRes.value.revision
    weight = weight || specRes.value.filename
  }

  if (!repo) return fail('empty_repo', '请先填写 LoRA 仓库')
  const repoRes = validateRepoId(repo, 'LoRA ')
  if (!repoRes.ok) return repoRes
  const revRes = validateRevision(revision, 'LoRA ')
  if (!revRes.ok) return revRes

  if (weight) {
    const fnRes = validateRelFilename(weight, 'LoRA 权重', true)
    if (!fnRes.ok) return fnRes
    weight = fnRes.value.filename
  }

  const rawScale = typeof item.scale === 'number' && Number.isFinite(item.scale) ? item.scale : 1.0
  const scale = Math.round(Math.max(0, Math.min(scaleMax, rawScale)) * 1000) / 1000
  return {
    ok: true,
    value: {
      repo_id: repoRes.value,
      weight_name: weight,
      ...(revRes.value !== 'main' ? { revision: revRes.value } : {}),
      scale,
    },
  }
}
