import type { Round } from '../../api/types'

export type GalleryFilter = { kind: '' | 'image' | 'video'; starred: boolean; q: string }

const QUERY_NUM_RE = /^#?(\d+)$/

/** 底片带、作品库和预览导航遵循相同的顺序和筛选范围。 */
export function galleryResults(rounds: Round[], filter: GalleryFilter) {
  const terms = filter.q.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!terms.length && !filter.kind && !filter.starred) return rounds
  const parsed = terms.map(term => {
    const match = QUERY_NUM_RE.exec(term)
    return [term, match ? Number(match[1]) : null] as const
  })
  return rounds.filter(r => {
    if ((filter.kind && r.kind !== filter.kind) || (filter.starred && !r.starred)) return false
    if (!parsed.length) return true
    const prompt = (r.prompt || '').toLowerCase()
    const idea = (r.idea || '').toLowerCase()
    const model = (r.model || '').toLowerCase()
    const ridNum = /^\d+$/.test(r.id) ? Number(r.id) : null
    return parsed.every(([term, num]) =>
      prompt.includes(term) || idea.includes(term) || model.includes(term) || (num !== null && ridNum !== null && num === ridNum))
  })
}

export function adjacentRound(results: Round[], id: string | null, direction: number) {
  const i = results.findIndex(r => r.id === id)
  if (i < 0) return direction < 0 ? results.at(-1) : results[0]
  return results[(i + direction + results.length) % results.length]
}
