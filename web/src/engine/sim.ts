import { passChance } from './passing'
import type { CarState, Compound, ModelPack, Plan, Race, RaceState } from './types'

export const STEP: Record<Compound, number> = { S: 0, M: 1, H: 2 }
const NAME = { S: 'SOFT', M: 'MEDIUM', H: 'HARD' } as const
const isDry = (c: string): c is Compound => c === 'S' || c === 'M' || c === 'H'
const ONE = new Set<Compound>(['H'])
const BOTH = new Set<Compound>(['H', 'M'])
const LAP_NOISE = 0.35 // % of a lap, about 0.3 s
const FOLLOW = 0.5 // seconds a held-up car sits behind
const SC_LAPS = 4

/** Small, fast, seedable random generator so every result can be reproduced. */
export function rng(seed: number) {
  let a = seed >>> 0
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const normal = () => Math.sqrt(-2 * Math.log(next() + 1e-12)) * Math.cos(6.283185307 * next())
  return { next, normal }
}

/** Tyre and fuel cost in % of a lap. */
export function carried(m: ModelPack, comp: Compound, age: number, progress: number) {
  const w = m.wear
  return (w[`wear_${NAME[comp]}`] * age) / 10 + (comp === 'S' ? w.c_SOFT : comp === 'H' ? w.c_HARD : 0) + w.fuel * progress
}

/** The compound a strategist would normally reach for with `left` laps to go. */
export function nextCompound(c: CarState, left: number, total: number): Compound {
  const pick: Compound = left > 0.4 * total ? 'H' : left > 0.2 * total ? 'M' : 'S'
  if (c.used.size > 1 || pick !== c.comp) return pick
  return pick === 'H' ? 'M' : pick === 'M' ? (left > 0.3 * total ? 'H' : 'S') : 'M'
}

/** Use this race's own wear forecast where there is one. */
export const withWear = (m: ModelPack, race: Race): ModelPack => (race.wear ? { ...m, wear: { ...m.wear, ...race.wear } } : m)

/** What a strategist could know at the end of `lap`. Nothing later in the file is read. */
export function stateAt(race: Race, lap: number, base: ModelPack): RaceState | null {
  const m = withWear(base, race)
  const cars: CarState[] = []
  const counts: number[] = []
  let sc = false
  const green = race.drivers.flatMap((d) => d.laps.filter((r) => r[0] > 2 && r[0] <= lap && r[6] === '1' && !r[5] && r[2]).map((r) => r[2]!)).sort((a, b) => a - b)
  const ref = green.length ? green[Math.floor(green.length / 2)] : race.ref
  for (const d of race.drivers) {
    const seen = d.laps.filter((r) => r[0] <= lap)
    const now = seen[seen.length - 1]
    if (!now || now[0] !== lap || !isDry(now[3])) continue
    const res: number[] = []
    for (const r of seen) {
      if (r[0] < 3 || r[2] == null || r[5] || r[6] !== '1' || !isDry(r[3]) || r[4] < 2) continue
      const v = (r[2] / ref - 1) * 100 - carried(m, r[3], r[4], r[0] / race.laps)
      if (Math.abs(v) < 6) res.push(v)
    }
    res.sort((a, b) => a - b)
    const own = res.length ? res[Math.floor(res.length / 2)] : null
    counts.push(res.length)
    cars.push({
      code: d.code, t: now[1], comp: now[3], age: now[4], q: d.q, pos: 0,
      used: new Set(seen.map((r) => r[3]).filter(isDry)),
      pace: own ?? NaN, energy: now[7] ?? 0,
    })
    if (/[4567]/.test(now[6])) sc = true
  }
  if (cars.length < 5) return null
  const known = cars.filter((c) => !Number.isNaN(c.pace))
  const mid = known.length ? known.reduce((s, c) => s + c.pace - 0.6 * c.q, 0) / known.length : 0
  cars.forEach((c, i) => {
    // race pace so far, blended with qualifying while there are few clean laps
    const guess = mid + 0.6 * c.q
    c.pace = Number.isNaN(c.pace) ? guess : (c.pace * counts[i] + guess * 8) / (counts[i] + 8)
  })
  // A car that turned into the pits on this lap has not paid for its stop yet: charge it now
  for (const c of cars) {
    const row = race.drivers.find((d) => d.code === c.code)!.laps.find((r) => r[0] === lap)!
    if (!row[5]) continue
    c.t += sc ? race.pit.sc : race.pit.green
    c.comp = nextCompound(c, race.laps - lap, race.laps)
    c.used = new Set([...c.used, c.comp])
    c.age = 0
  }
  cars.sort((a, b) => a.t - b.t).forEach((c, i) => (c.pos = i + 1))
  return { lap, total: race.laps, ref, gp: race.gp, pit: race.pit, cars, sc }
}

export type Outcome = { code: string; mean: number; dist: number[] }
export type SimOptions = { runs?: number; seed?: number; track?: number; trackLap?: number; hero?: string; plan?: Plan; forceSC?: boolean }

/** Monte Carlo of the rest of the race. The hero follows `plan`; rivals stop when their tyres are due. */
export function simulate(s: RaceState, m: ModelPack, o: SimOptions = {}): Outcome[] {
  const { runs = 400, seed = 1, trackLap = 0 } = o
  const n = s.cars.length
  const R = rng(seed)
  const hist = s.cars.map(() => new Array<number>(n).fill(0))
  const N = s.total

  for (let run = 0; run < runs; run++) {
    const t = s.cars.map((c) => c.t)
    const age = s.cars.map((c) => c.age)
    const comp = s.cars.map((c) => c.comp)
    const two = s.cars.map((c) => c.used.size > 1)
    // day-to-day uncertainty about true pace, not just lap noise
    const pace = s.cars.map((c) => c.pace + 0.12 * R.normal())
    const due = s.cars.map((_, i) => drawStop(i))
    let sc = s.sc ? 2 : 0
    let order = s.cars.map((_, i) => i)

    function drawStop(i: number): number {
      const [mu, sd] = m.stint[NAME[comp[i]]]
      const life = Math.max(8, N * (mu + sd * 0.6 * R.normal()))
      return life
    }
    let heroDone = false
    for (let lap = s.lap + 1; lap <= N; lap++) {
      const left = N - lap
      const fresh = o.forceSC && lap === s.lap + 1 ? true : sc === 0 && R.next() < m.sc
      if (fresh) sc = SC_LAPS
      const under = sc > 0
      const before = t.slice()
      const pitted = new Array<boolean>(n).fill(false)

      for (let i = 0; i < n; i++) {
        const base = s.ref * (1 + (pace[i] + carried(m, comp[i], age[i] + 1, lap / N)) / 100)
        t[i] += under ? s.ref * 1.4 : base + (s.ref * LAP_NOISE * R.normal()) / 100
        age[i] += 1
        const hero = o.hero === s.cars[i].code && o.plan && !heroDone
        let stop = false
        let next: Compound = 'H'
        if (hero && o.plan!.stopIn !== null) {
          stop = lap === s.lap + Math.max(1, o.plan!.stopIn)
          next = o.plan!.comp
          if (stop) heroDone = true
        } else if (!hero || two[i] || left <= 1) {
          const must = !two[i] && left <= 2
          const worth = left > 0.16 * N || !two[i]
          stop = left >= 1 && (must || (age[i] >= due[i] && worth) || (fresh && age[i] > 0.45 * due[i] && left > 6))
          next = nextCompound({ ...s.cars[i], comp: comp[i], used: two[i] ? BOTH : ONE }, left, N)
        }
        if (stop) {
          t[i] += under ? s.pit.sc : s.pit.green
          if (next !== comp[i]) two[i] = true
          comp[i] = next
          age[i] = 0
          due[i] = drawStop(i)
          pitted[i] = true
        }
      }

      // Resolve track position front to back: catch, hold or pass
      const placed: number[] = []
      for (const i of order) {
        if (!under && !pitted[i]) {
          for (let k = placed.length - 1; k >= 0; k--) {
            const j = placed[k]
            if (pitted[j]) continue
            const gap = before[i] - before[j]
            if (gap > 3 && t[i] > t[j]) break
            const p = passChance(m.lap, trackLap, {
              offset: age[j] - age[i], softer: STEP[comp[j]] - STEP[comp[i]], pace: s.cars[j].q - s.cars[i].q, gap: Math.max(0.1, gap),
            })
            // very large pace gaps get through sooner than a typical fight
            const speed = Math.max(0, before[i] - before[j] - (t[i] - t[j]) - 1) * 0.25
            if (R.next() < Math.min(0.95, p + speed)) {
              if (t[i] >= t[j]) t[i] = t[j] - 0.2
            } else {
              if (t[i] < t[j] + FOLLOW) t[i] = t[j] + FOLLOW
              break
            }
          }
        }
        placed.push(i)
      }
      order = order.slice().sort((a, b) => t[a] - t[b])
      if (under) {
        for (let k = 1; k < n; k++) t[order[k]] = Math.min(t[order[k]], t[order[k - 1]] + 1.2)
        sc -= 1
      }
    }
    order.forEach((i, k) => hist[i][k]++)
  }
  return s.cars.map((c, i) => ({
    code: c.code, dist: hist[i].map((h) => h / runs), mean: hist[i].reduce((a, h, k) => a + (h * (k + 1)) / runs, 0),
  }))
}
