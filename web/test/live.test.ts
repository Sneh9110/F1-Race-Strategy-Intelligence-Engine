import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { callAt, knownAt } from '../src/engine/live'
import { stateAt } from '../src/engine/sim'
import { toRace, type OpenF1 } from '../src/engine/openf1'
import type { ModelPack, Race } from '../src/engine/types'

const read = (f: string) => JSON.parse(readFileSync(new URL(`../public/data/${f}`, import.meta.url), 'utf8'))
const race = read('races/belgian.json') as Race
const m = (read('models.json').rounds as Record<string, ModelPack>)[race.round]
const line = (code: string, lap: number) => race.drivers.find((d) => d.code === code)!.laps.find((r) => r[0] === lap)![1]

describe('live engine', () => {
  it('gives the same call when everything after now is deleted', () => {
    const T = line('LEC', 16) + 1
    const cut = { ...race, drivers: race.drivers.map((d) => ({ ...d, finish: null, laps: d.laps.filter((r) => r[1] <= T) })) }
    const a = callAt(race, m, race.unseen, T, 'LEC', '1', 60), b = callAt(cut, m, race.unseen, T, 'LEC', '1', 60)
    expect({ ...b, ms: 0 }).toEqual({ ...a, ms: 0 })
  })
  it('brings every running car to the same lap', () => {
    const k = knownAt(race, line('LEC', 16) + 1, 'LEC')!
    expect(k.lap).toBe(16)
    for (const d of k.race.drivers) expect(d.laps[d.laps.length - 1][0]).toBe(16)
  })
  it('calls the cheap stop under the safety car', () => {
    expect(callAt(race, m, race.unseen, line('LEC', 20) - 5, 'LEC', '4')!.verdict).toMatch(/^Box now/)
  })
})

describe('cars in the pits', () => {
  it('charges a stop as soon as a car turns in', () => {
    const s = stateAt(race, 20, m)!, lec = s.cars.find((c) => c.code === 'LEC')!
    expect(lec.age).toBe(0)
    expect(lec.t).toBeGreaterThan(line('LEC', 20) + 10)
  })
})

describe('OpenF1 connector', () => {
  it('rebuilds a real race from rows in OpenF1 format', () => {
    const t0 = Date.parse('2026-07-19T13:03:00Z'), iso = (s: number) => new Date(t0 + s * 1000).toISOString()
    const N = { S: 'SOFT', M: 'MEDIUM', H: 'HARD' } as Record<string, string>
    const cars = race.drivers.filter((d) => d.finish)
    const d: OpenF1 = { drivers: [], laps: [], stints: [], pit: [], race_control: [{ date: iso(92), message: 'SAFETY CAR DEPLOYED' }, { date: iso(400), message: 'SAFETY CAR IN THIS LAP' }] }
    cars.forEach((c, i) => {
      d.drivers.push({ driver_number: i, name_acronym: c.code, full_name: c.name, team_name: c.team, team_colour: c.color.slice(1) })
      c.laps.forEach((r, k) => {
        const from = k ? c.laps[k - 1][1] : 0
        d.laps.push({ driver_number: i, lap_number: r[0], date_start: iso(from), lap_duration: r[1] - from })
        if (r[5]) d.pit.push({ driver_number: i, lap_number: r[0] })
        const s = d.stints[d.stints.length - 1]
        if (k && !c.laps[k - 1][5] && s) s.lap_end = r[0]
        else d.stints.push({ driver_number: i, lap_start: r[0], lap_end: r[0], compound: N[r[3]], tyre_age_at_start: r[4] - 1 })
      })
    })
    const out = toRace(d, { gp: race.gp, laps: race.laps, ref: race.ref, pit: race.pit, quali: {} })!
    for (const c of cars) {
      const got = out.race.drivers.find((x) => x.code === c.code)!.laps
      expect(got.map((r) => [r[0], r[3], r[4], r[5]])).toEqual(c.laps.map((r) => [r[0], r[3], r[4], r[5]]))
      got.forEach((r, k) => expect(Math.abs(r[1] - c.laps[k][1])).toBeLessThan(0.01))
    }
    expect(out.race.drivers[0].laps[1][6]).toContain('4')
  })
})
