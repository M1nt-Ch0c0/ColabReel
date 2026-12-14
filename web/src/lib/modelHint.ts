import type { ModelInfo } from '../api/types'

const REPO_RE = /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/
const HF_HOSTS = new Set(['huggingface.co', 'www.huggingface.co', 'hf.co'])

export const DIFFUSERS_MODEL_PLACEHOLDER = 'owner/repo、HF 仓库链接或内置简称'
export const DIFFUSERS_MODEL_GUIDE =
  '填 Hugging Face 仓库 ID（owner/repo，如 black-forest-labs/FLUX.1-dev）、仓库链接，或内置简称（qwen-2.1-bf16 / qwen-2.1-q5 / flux2-dev）；整套参数可在顶部「参数预设」一键切换。'
export const DIFFUSERS_NODE_GUIDE =
  '填 Hugging Face 仓库 ID（owner/repo）、仓库链接，或内置简称（如 qwen-2.1-bf16 / flux2-dev）。'

export interface ModelFeedback {
  readonly text: string
  readonly warn?: boolean
}

export function describeDiffusersModel(raw: string, builtins: readonly ModelInfo[] = []): ModelFeedback {
  const value = raw.trim()
  if (!value) {
    return { text: '留空默认使用 qwen-2.1-bf16（Qwen-Image-2.1 · BF16）。' }
  }
  const matched = builtins.find(m => m.id === value)
  if (matched) {
    return { text: `${matched.label}：${matched.hint}` }
  }
  if (/^https?:\/\//i.test(value)) {
    try {
      const url = new URL(value)
      if (!HF_HOSTS.has(url.hostname.toLowerCase())) {
        return { text: '请填 huggingface.co 仓库链接或 owner/repo 仓库 ID。', warn: true }
      }
      const parts = url.pathname.split('/').filter(Boolean).map(p => decodeURIComponent(p))
      if (parts.length >= 3 && (parts[2] === 'blob' || parts[2] === 'resolve' || parts[2] === 'raw')) {
        return { text: '这是单个权重文件链接；Diffusers 需要仓库 ID（owner/repo），单文件权重请切到 ComfyUI。', warn: true }
      }
      if (parts.length >= 2 && (parts.length === 2 || parts[2] === 'tree' || parts[2] === 'files')) {
        const repo = `${parts[0]}/${parts[1]}`
        if (repo.length <= 160 && REPO_RE.test(repo)) {
          return { text: `已识别为 Hugging Face 仓库 ${repo}，提交时自动转为仓库 ID（受限模型需配置 HF Token）。` }
        }
      }
      return { text: 'Hugging Face 链接应指向模型仓库主页（如 https://huggingface.co/owner/repo）。', warn: true }
    } catch {
      return { text: '链接格式有误，请填写 Hugging Face 仓库 ID（owner/repo）或仓库主页链接。', warn: true }
    }
  }
  const clean = value.replace(/^\/+|\/+$/g, '')
  if (clean.length <= 160 && REPO_RE.test(clean)) {
    return { text: '自定义 Hugging Face 仓库：将通过 Diffusers 自动加载（受限模型需在设置中配置 HF Token）。' }
  }
  return { text: '格式需为 owner/repo、Hugging Face 仓库链接或内置简称；单文件权重请切到 ComfyUI。', warn: true }
}
