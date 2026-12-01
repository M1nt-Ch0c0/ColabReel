import type { Point } from './workflowGraph'

export type Obstacle = { id: string; left: number; right: number; top: number; bottom: number }
const distance = (a: Point, b: Point) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y)

function roundedPath(points: Point[]) {
  const corners: Point[] = []
  for (const p of points) {
    const b = corners.at(-1), a = corners.at(-2)
    if (b && !distance(b, p)) continue
    if (a && b && ((a.x === b.x && b.x === p.x) || (a.y === b.y && b.y === p.y))) corners.pop()
    corners.push(p)
  }
  const parts = ['M ' + corners[0].x + ' ' + corners[0].y]
  for (let i = 1; i < corners.length - 1; i++) {
    const prev = corners[i - 1], p = corners[i], next = corners[i + 1]
    const r = Math.min(9, distance(prev, p) / 2, distance(p, next) / 2)
    parts.push(`L ${p.x + Math.sign(prev.x - p.x) * r} ${p.y + Math.sign(prev.y - p.y) * r}`,
      `Q ${p.x} ${p.y} ${p.x + Math.sign(next.x - p.x) * r} ${p.y + Math.sign(next.y - p.y) * r}`)
  }
  const end = corners.at(-1)!
  return parts.join(' ') + ' L ' + end.x + ' ' + end.y
}

function crosses(a: Point, b: Point, r: Obstacle) {
  return Math.max(a.x, b.x) >= r.left && Math.min(a.x, b.x) <= r.right &&
    Math.max(a.y, b.y) >= r.top && Math.min(a.y, b.y) <= r.bottom
}

export function wirePath(a: Point, b: Point, obstacles: Obstacle[], from?: string, to?: string) {
  const gap = b.x - a.x
  if (gap >= 24 && !obstacles.some(r => r.id !== from && r.id !== to && crosses(a, b, r))) {
    const middle = (a.x + b.x) / 2
    return `M ${a.x} ${a.y} C ${middle} ${a.y}, ${middle} ${b.y}, ${b.x} ${b.y}`
  }

  // Use the gutters around occupied cards. An occluded wire can look connected to a
  // completely unrelated socket on the other side of that card.
  const exit = { x: a.x + 18, y: a.y }, entry = { x: b.x - 18, y: b.y }
  const lanes = new Set([a.y, b.y, (a.y + b.y) / 2, ...obstacles.flatMap(r => [Math.max(3, r.top - 18), r.bottom + 18])])
  let best: Point[] = [], shortest = Infinity
  for (const y of lanes) {
    const start = { x: exit.x, y }, end = { x: entry.x, y }
    const path = [exit, start, end, entry]
    let score = 0
    for (let i = 1; i < path.length; i++) {
      score += distance(path[i - 1], path[i])
      for (const r of obstacles) if (crosses(path[i - 1], path[i], r)) score += 100000
    }
    if (score < shortest) { best = path; shortest = score }
  }
  return roundedPath([a, ...best, b])
}
