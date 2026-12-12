import type { Round } from '../../api/types'

export type GalleryFilter = { kind: '' | 'image' | 'video'; starred: boolean; q: string }

/** 底片带、作品库和预览导航遵循相同的顺序和筛选范围。 */
export function galleryResults(rounds: Round[], filter: GalleryFilter) {
  const q = filter.q.trim().toLowerCase()
  if (!q && !filter.kind && !filter.starred) return rounds
  const number = /^#?\d+$/.test(q) ? Number(q.replace('#', '')) : null
  return rounds.filter(r =>
    (!filter.kind || r.kind === filter.kind) && (!filter.starred || r.starred) &&
    (!q || r.prompt.toLowerCase().includes(q) || r.model.toLowerCase().includes(q) ||
      (number !== null && Number(r.id) === number)))
}

export function adjacentRound(results: Round[], id: string | null, direction: number) {
  const i = results.findIndex(r => r.id === id)
  if (i < 0) return direction < 0 ? results.at(-1) : results[0]
  return results[(i + direction + results.length) % results.length]
}
