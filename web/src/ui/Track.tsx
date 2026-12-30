import type { TrackShape } from './data'

const line = (p: [number, number][], close = false) => p.map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${y}`).join('') + (close ? 'Z' : '')

/** Point on the lap at share `f` of lap time. */
export function at(t: TrackShape, f: number): [number, number] {
  const n = t.pts.length, x = (((f % 1) + 1) % 1) * n, i = Math.floor(x), k = x - i
  const a = t.pts[i % n], b = t.pts[(i + 1) % n]
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]
}

const lengths = new WeakMap<TrackShape, number[]>()
/** Point at share `s` of the lap's distance, for real telemetry. */
export function atDistance(t: TrackShape, s: number): [number, number] {
  let c = lengths.get(t)
  if (!c) {
    c = [0]
    for (let i = 0; i < t.pts.length; i++) { const a = t.pts[i], b = t.pts[(i + 1) % t.pts.length]; c.push(c[i] + Math.hypot(b[0] - a[0], b[1] - a[1])) }
    lengths.set(t, c)
  }
  const d = (((s % 1) + 1) % 1) * c[c.length - 1]
  let lo = 0, hi = c.length - 1
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (c[m] <= d) lo = m; else hi = m }
  const a = t.pts[lo], b = t.pts[(lo + 1) % t.pts.length], k = (d - c[lo]) / (c[hi] - c[lo] || 1)
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]
}

export function box(t: TrackShape, pad: number) {
  const xs = t.pts.map((p) => p[0]), ys = t.pts.map((p) => p[1])
  const w = Math.max(...xs), h = Math.max(...ys)
  return { w, h, view: `${-pad} ${-pad} ${w + pad * 2} ${h + pad * 2}` }
}

export function Outline({ t }: { t: TrackShape }) {
  return <svg className="mini" viewBox={box(t, 50).view} aria-hidden="true"><path d={line(t.pts, true)} /></svg>
}

/** The corner drivers brake into where most passes are finished, for example "Turn 6". */
export function mainSpot(t: TrackShape): string {
  if (!t.passes || !t.corners.length) return ''
  const b = t.passes.length, w = t.passes.map((_, i) => t.passes![(i - 1 + b) % b] + 2 * t.passes![i] + t.passes![(i + 1) % b]), top = w.indexOf(Math.max(...w))
  const n = t.pts.length, from = (top / b) * n
  const near = t.corners.map(([name, x, y]) => ({ name, k: t.pts.reduce((m, p, i) => { const d = (p[0] - x) ** 2 + (p[1] - y) ** 2; return d < m[0] ? [d, i] : m }, [1e9, 0])[1] }))
  const ahead = near.map((c) => ({ ...c, d: (c.k - from + n * 1.02) % n })).sort((a, c) => a.d - c.d)[0]
  return `Turn ${ahead.name}`
}

/** Where each corner sits along the lap, 0 to 1 by distance. */
export function turns(t: TrackShape): { name: string; s: number }[] {
  atDistance(t, 0)
  const c = lengths.get(t)!
  return t.corners.map(([name, x, y]) => {
    let best = 0, d = Infinity
    t.pts.forEach((p, i) => { const e = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (e < d) { d = e; best = i } })
    return { name, s: c[best] / c[c.length - 1] }
  })
}
