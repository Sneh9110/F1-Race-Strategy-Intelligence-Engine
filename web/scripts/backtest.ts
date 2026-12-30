/** Re-runs every tested 2026 race from inside the browser engine, using models trained only on earlier rounds. */
import { readFileSync, writeFileSync } from 'node:fs'
import { simulate, stateAt, withWear } from '../src/engine/sim'
import type { ModelPack, Race } from '../src/engine/types'

const read = (f: string) => JSON.parse(readFileSync(new URL(`../public/data/${f}`, import.meta.url), 'utf8'))
const models = read('models.json') as { rounds: Record<string, ModelPack> }
const list = read('races.json') as { slug: string; round: number; wet: boolean; redFlag: boolean }[]

const plain = process.argv.includes('--pooled-wear') // compare against one wear rate for every race
const rows: any[] = []
for (const r of list) {
  const m = models.rounds[r.round]
  if (!m) continue
  const race = read(`races/${r.slug}.json`) as Race
  // the track effect comes from 2025 only: this race has not been seen
  const trackLap = race.unseen.lap
  for (const share of [0.25, 0.5, 0.75]) {
    const lap = Math.round(race.laps * share)
    const s = stateAt(plain ? { ...race, wear: undefined } : race, lap, m)
    if (!s) continue
    const out = simulate(s, plain ? m : withWear(m, race), { runs: 4000, seed: r.round * 100 + lap, trackLap })
    const done = race.drivers.filter((d) => d.finish != null && s.cars.some((c) => c.code === d.code)).sort((a, b) => a.finish! - b.finish!)
    const rank = new Map(done.map((d, i) => [d.code, i + 1]))
    // the simple rule: plain track order at the line
    const line = (code: string) => race.drivers.find((d) => d.code === code)!.laps.find((x) => x[0] === lap)![1]
    const raw = s.cars.map((c) => c.code).sort((a, b) => line(a) - line(b)), now = raw.filter((c) => rank.has(c))
    const pred = out.filter((o) => rank.has(o.code)).sort((a, b) => a.mean - b.mean).map((o) => o.code)
    const err = (a: string[]) => a.reduce((t, c, i) => t + Math.abs(i + 1 - rank.get(c)!), 0) / a.length
    let bs = 0, bh = 0, k = 0
    for (const o of out) {
      if (!rank.has(o.code)) continue
      const y = rank.get(o.code)! <= 3 ? 1 : 0
      const p = o.dist.slice(0, 3).reduce((a, b) => a + b, 0)
      const h = raw.indexOf(o.code) < 3 ? 1 : 0
      bs += (p - y) ** 2; bh += (h - y) ** 2; k++
    }
    rows.push({ gp: race.gp, slug: r.slug, round: r.round, share, lap, wet: r.wet, redFlag: r.redFlag, engine: err(pred), hold: err(now), podium: bs / k, podiumHold: bh / k,
      winner: pred[0], leader: now[0], actual: done[0].code })
  }
}
const avg = (f: (r: any) => number, q: (r: any) => boolean = () => true) => { const a = rows.filter(q); return a.reduce((s, r) => s + f(r), 0) / a.length }
const summary = [0.25, 0.5, 0.75].map((share) => { const q = (r: any) => r.share === share
  return { share, races: rows.filter(q).length, engine: avg((r) => r.engine, q), hold: avg((r) => r.hold, q), podium: avg((r) => r.podium, q), podiumHold: avg((r) => r.podiumHold, q),
    winner: avg((r) => +(r.winner === r.actual), q), leader: avg((r) => +(r.leader === r.actual), q) } })
console.table(summary)
console.table(rows.filter((r) => r.share === 0.5).map(({ gp, engine, hold, winner, actual, wet }) => ({ gp, engine: +engine.toFixed(2), hold: +hold.toFixed(2), winner, actual, wet })))
if (!plain) writeFileSync(new URL('../public/data/simtest.json', import.meta.url), JSON.stringify({ summary, rows }, (_, v) => (typeof v === 'number' ? Math.round(v * 1e4) / 1e4 : v)))
