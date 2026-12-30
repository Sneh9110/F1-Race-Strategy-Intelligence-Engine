import { COMPOUND } from './compound'
import { passChance, price } from './passing'
import { nextCompound, simulate, stateAt, STEP, withWear } from './sim'
import type { Compound, LapRow, ModelPack, Race } from './types'

export type LiveOption = { stopIn: number | null; lap: number | null; comp: Compound; mean: number }
export type Rival = { code: string; gap: number; offset: number; chance: number }
export type LiveCall = {
  lap: number; pos: number; age: number; comp: Compound; verdict: string; reason: string
  options: LiveOption[]; best: number; windowTo: number | null; ahead: Rival | null; behind: Rival | null; need: number
  rejoin: { pos: number; behind: string | null }; ms: number
}

const last = (r: LapRow[]) => r[r.length - 1]

/** The race as it was known at clock time T, brought to the hero's last completed lap. Cars that have
 *  not finished that lap yet are projected from their own last lap; nothing later than T is read. */
export function knownAt(race: Race, T: number, hero: string): { race: Race; lap: number } | null {
  const seen = race.drivers.map((d) => ({ ...d, laps: d.laps.filter((r) => r[1] <= T) }))
  const me = seen.find((d) => d.code === hero)
  if (!me?.laps.length) return null
  const lap = last(me.laps)[0]
  const drivers = seen.flatMap((d) => {
    const end = last(d.laps)
    if (!end || T - end[1] > 2.5 * (end[2] ?? 120) + 60) return [] // stopped or retired
    const laps = d.laps.filter((r) => r[0] <= lap)
    for (let r = last(laps); r && r[0] < lap; r = last(laps)) {
      const pace = r[2] ?? 100
      laps.push([r[0] + 1, Math.max(r[1] + pace, r[0] + 1 === lap ? 0 : r[1]), null, r[3], r[4] + 1, 0, 'x'])
    }
    return [{ ...d, finish: null, laps }]
  })
  return { lap, race: { ...race, drivers } }
}

export function callAt(full: Race, base: ModelPack, track: { fight: number; lap: number }, T: number, hero: string, status: string, runs = 300, called = false): LiveCall | null {
  const began = performance.now()
  const m = withWear(base, full)
  const k = knownAt(full, T, hero)
  if (!k || k.lap < 3) return null
  const race = { ...k.race, unseen: track }
  const s = stateAt(race, k.lap, base)
  const me = s?.cars.find((c) => c.code === hero)
  if (!s || !me) return null
  s.sc = status === '4' || status === '6'
  const left = s.total - s.lap
  const run = (stopIn: number | null, comp: Compound) =>
    simulate(s, m, { runs, seed: 11, trackLap: track.lap, hero, plan: { stopIn, comp } }).find((o) => o.code === hero)!.mean
  const options: LiveOption[] = [1, 3, 5, 8, 12, 18].filter((x) => x < left - 1).map((stopIn) => {
    const comp = nextCompound(me, left - stopIn, s.total)
    return { stopIn, lap: s.lap + stopIn, comp, mean: run(stopIn, comp) }
  })
  if (me.used.size > 1 || !options.length) options.push({ stopIn: null, lap: null, comp: me.comp, mean: run(null, me.comp) })
  const best = options.reduce((b, o, i) => (o.mean < options[b].mean ? i : b), 0)
  const now = options[0], top = options[best]
  const cost = s.sc ? s.pit.sc : s.pit.green
  const back = me.t + cost
  const front = s.cars.filter((c) => c !== me && c.t < back).sort((a, b) => b.t - a.t)

  const NOISE = 0.2 // places; smaller differences are within simulation noise
  const end = options[options.length - 1].stopIn === null ? options[options.length - 1] : null
  let verdict = 'Stay out', reason = '', windowTo: number | null = null
  // a new call needs a clear gain; a call already made stands until something clearly beats it
  const later = options.filter((o) => o.stopIn && o.stopIn > 1 && o.stopIn <= 8)
  const costs = later.length ? later.reduce((t, o) => t + o.mean, 0) / later.length - now.mean : 0
  const box = later.length > 0 && now.mean - top.mean < (called ? 0.5 : NOISE) && (called || costs >= 0.25)
  if (left <= 1) reason = 'The race is nearly over.'
  else if (end && end.mean - top.mean < NOISE && !(called && now.mean < end.mean)) {
    if (left <= 12) verdict = 'Stay out to the finish'
    const gain = now.mean - end.mean
    reason = now === end ? 'There is no time left for a stop to pay back.' : gain < NOISE ? 'Another stop would change almost nothing.' : `Running to the finish beats stopping now by ${gain.toFixed(1)} places on average.`
  } else if (box) {
    verdict = `Box now for ${COMPOUND[now.comp]}s`
    reason = costs >= NOISE ? `Waiting costs about ${costs.toFixed(1)} places on average over the next few laps.` : 'The stop is still the plan. Waiting no longer gains anything.'
  } else if (now.mean - top.mean < NOISE) {
    // the stretch of laps from now on that ends about as well as stopping now
    let to = now.lap!
    for (const o of options.slice(1)) { if (o.lap === null || o.mean - top.mean >= NOISE) break; to = o.lap }
    windowTo = to
    reason = to > now.lap! ? `Stopping now or as late as lap ${to} ends about the same. Go early if a safety car comes out.` : 'Stopping now or a few laps later ends about the same.'
  }
  else reason = `Lap ${top.lap} looks best. Stopping now would cost ${(now.mean - top.mean).toFixed(1)} places on average.`
  if (s.sc && verdict.startsWith('Box')) reason = `The stop is cheap right now, about ${cost.toFixed(0)}s instead of ${s.pit.green.toFixed(0)}s. ${reason}`

  const i = s.cars.indexOf(me)
  const fight = (x: typeof me, y: typeof me): Rival => {
    // y attacks x
    const gap = y.t - x.t
    return { code: '', gap, offset: x.age - y.age, chance: gap > 1.5 ? 0 : passChance(m.fight, track.fight, { offset: x.age - y.age, softer: STEP[x.comp] - STEP[y.comp], pace: x.q - y.q, gap, energy: y.energy - x.energy }) }
  }
  const a = s.cars[i - 1], b = s.cars[i + 1]
  return {
    lap: s.lap, pos: me.pos, age: me.age, comp: me.comp, verdict, reason, options, best, windowTo,
    ahead: a ? { ...fight(a, me), code: a.code } : null, behind: b ? { ...fight(me, b), code: b.code } : null,
    need: price(m.fight, track.fight), rejoin: { pos: front.length + 1, behind: front[0]?.code ?? null }, ms: performance.now() - began,
  }
}
