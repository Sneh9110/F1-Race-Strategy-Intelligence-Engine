import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { passChance, price } from '../src/engine/passing'
import { simulate, stateAt } from '../src/engine/sim'
import type { ModelPack, Race } from '../src/engine/types'

const read = (f: string) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'))
const fx = read('./fixtures.json')
const models = read('../public/data/models.json') as { final: ModelPack; rounds: Record<string, ModelPack> }
const race = read('../public/data/races/hungarian.json') as Race
const m = models.rounds[race.round]

describe('pass model', () => {
  it('matches the Python model', () => {
    for (const c of fx.cases) expect(passChance({ ...c.params, track: {} }, c.track, c)).toBeCloseTo(c.p, 6)
  })
  it('gives the same price of a pass as Python', () => {
    expect(price(models.final.fight, models.final.fight.track['Monaco Grand Prix'])).toBeCloseTo(fx.monaco, 1)
  })
  it('rises with tyre advantage and falls with gap', () => {
    const p = (offset: number, gap = 0.8) => passChance(models.final.fight, 0, { offset, gap })
    expect(p(15)).toBeGreaterThan(p(5))
    expect(p(5, 0.4)).toBeGreaterThan(p(5, 1.4))
  })
})

describe('simulator', () => {
  const s = stateAt(race, 35, m)!
  it('uses nothing from after the decision lap', () => {
    const cut = { ...race, ref: 0, drivers: race.drivers.map((d) => ({ ...d, finish: null, laps: d.laps.filter((r) => r[0] <= 35) })) }
    expect(stateAt(cut, 35, m)).toEqual(s)
  })
  it('is repeatable and hands out each finishing place once', () => {
    const a = simulate(s, m, { runs: 100, seed: 4 })
    expect(simulate(s, m, { runs: 100, seed: 4 })).toEqual(a)
    for (let k = 0; k < a.length; k++) expect(a.reduce((t, o) => t + o.dist[k], 0)).toBeCloseTo(1, 6)
  })
  it('makes a pointless second stop costly', () => {
    const code = s.cars[0].code
    const run = (plan: { stopIn: number | null; comp: 'H' }) => simulate({ ...s, cars: s.cars.map((c) => ({ ...c, age: 1, used: new Set(['H', 'M'] as const) })) }, m, { runs: 200, hero: code, plan }).find((o) => o.code === code)!.mean
    expect(run({ stopIn: 2, comp: 'H' })).toBeGreaterThan(run({ stopIn: null, comp: 'H' }))
  })
})
