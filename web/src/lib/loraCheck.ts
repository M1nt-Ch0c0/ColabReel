import { api } from '../api/client'
import type { Lora, LoraCheck, LoraTarget } from '../api/types'

/** Only the selected denoiser, revision and file affect compatibility. */
export function loraCheckKey(target: LoraTarget, rows: Lora[]): string {
  const loras = rows.filter(row => row.repo_id.trim()).map(row => ({
    repo_id: row.repo_id.trim(), weight_name: row.weight_name.trim(), revision: row.revision, scale: 1,
  }))
  if (!loras.length) return ''
  const model: LoraTarget = target.mode === 'video'
    ? { mode: 'video', ...(target.model?.trim() ? { model: target.model.trim() } : {}) }
    : target.engine === 'comfyui'
      ? { mode: 'image', engine: 'comfyui', comfy: { template: target.comfy?.template, diffusion: target.comfy?.diffusion } }
      : { mode: 'image', engine: 'diffusers', model: target.model?.trim() }
  return JSON.stringify([model, loras])
}

const pending = new Map<string, Promise<LoraCheck[]>>()

export function checkLoras(key: string): Promise<LoraCheck[]> {
  if (!key) return Promise.resolve([])
  const existing = pending.get(key)
  if (existing) return existing
  const [target, rows] = JSON.parse(key) as [LoraTarget, Lora[]]
  const request = api.checkLoras(target, rows).then(r => r.checks).finally(() => pending.delete(key))
  pending.set(key, request)
  return request
}
