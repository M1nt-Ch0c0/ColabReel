import { GENERATED_IMAGE_MODELS } from '../api/generatedCatalog'
import type { ModelInfo } from '../api/types'
import { isRepositoryId, parseModelRepository } from './hfLinks'

const BUILTIN_IDS_SAMPLE = GENERATED_IMAGE_MODELS.map(m => m.id).join(' / ')
const DEFAULT_IMAGE_INFO = GENERATED_IMAGE_MODELS[0]

export const DIFFUSERS_MODEL_PLACEHOLDER = 'owner/repo、HF 仓库链接或内置简称'
export const DIFFUSERS_MODEL_GUIDE =
  `填 Hugging Face 仓库 ID（owner/repo，如 black-forest-labs/FLUX.1-dev）、仓库链接，或内置简称（${BUILTIN_IDS_SAMPLE}）；整套参数可在顶部「参数预设」一键切换。`
export const DIFFUSERS_NODE_GUIDE =
  `填 Hugging Face 仓库 ID（owner/repo）、仓库链接，或内置简称（如 ${GENERATED_IMAGE_MODELS.slice(0, 2).map(m => m.id).join(' / ')}）。`

export interface ModelFeedback {
  readonly text: string
  readonly warn?: boolean
}

export interface ModelSuggestionOption {
  readonly id: string
  readonly label?: string
}

export function supportsGgufModel(raw: string, builtins?: readonly ModelInfo[]): boolean {
  const id = raw.trim()
  if (!id) return false
  const catalog = builtins && builtins.length > 0 && builtins.some(m => m.supports_gguf !== undefined)
    ? builtins
    : GENERATED_IMAGE_MODELS
  return Boolean(catalog.find(m => m.id === id)?.supports_gguf)
}

export function dedupeImageModelOptions(
  builtins?: readonly Pick<ModelInfo, 'id' | 'label'>[],
  recent?: readonly string[],
): ModelSuggestionOption[] {
  const seen = new Set<string>()
  const out: ModelSuggestionOption[] = []
  for (const m of builtins || []) {
    const id = m.id.trim()
    if (!id || seen.has(id)) continue
    seen.add(id)
    out.push({ id, label: m.label })
  }
  for (const raw of recent || []) {
    const id = raw.trim()
    if (!id || seen.has(id)) continue
    seen.add(id)
    out.push({ id })
  }
  return out
}

export function describeDiffusersModel(raw: string, builtins: readonly ModelInfo[] = GENERATED_IMAGE_MODELS): ModelFeedback {
  const value = raw.trim()
  if (!value) {
    const def = builtins[0] ?? DEFAULT_IMAGE_INFO
    return { text: def ? `留空默认使用 ${def.id}（${def.label}）。` : '留空使用默认生图模型。' }
  }
  const matched = builtins.find(m => m.id === value)
  if (matched) {
    return { text: `${matched.label}：${matched.hint}` }
  }
  const lower = value.toLowerCase()
  const isUrl = lower.startsWith('http://') || lower.startsWith('https://')
  const parsed = parseModelRepository(
    value,
    'image',
    builtins.length ? { builtinIds: builtins.map(m => m.id) } : undefined,
  )
  if (parsed.ok) {
    if (isUrl) {
      return { text: `已识别为 Hugging Face 仓库 ${parsed.value}，提交时自动转为仓库 ID（受限模型需配置 HF Token）。` }
    }
    if (isRepositoryId(parsed.value)) {
      return { text: '自定义 Hugging Face 仓库：将通过 Diffusers 自动加载（受限模型需在设置中配置 HF Token）。' }
    }
    return { text: `内置生图模型：${parsed.value}` }
  }
  switch (parsed.reason) {
    case 'unsupported_host':
      return { text: '请填 huggingface.co 仓库链接或 owner/repo 仓库 ID。', warn: true }
    case 'file_url_not_repo':
      return { text: '这是单个权重文件链接；Diffusers 需要仓库 ID（owner/repo），单文件权重请切到 ComfyUI。', warn: true }
    case 'invalid_repo_url':
      return { text: 'Hugging Face 链接应指向模型仓库主页（如 https://huggingface.co/owner/repo）。', warn: true }
    case 'invalid_url':
    case 'invalid_path':
      return { text: '链接格式有误，请填写 Hugging Face 仓库 ID（owner/repo）或仓库主页链接。', warn: true }
    default:
      return { text: '格式需为 owner/repo、Hugging Face 仓库链接或内置简称；单文件权重请切到 ComfyUI。', warn: true }
  }
}
