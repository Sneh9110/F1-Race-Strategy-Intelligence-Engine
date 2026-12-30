import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { orderAt, type Ask, type Kind, type Order } from '../src/engine/driver'
import type { ModelPack, Race } from '../src/engine/types'

const read = (f: string) => JSON.parse(readFileSync(new URL(`../public/data/${f}`, import.meta.url), 'utf8'))
const models = read('models.json'), energy = read('energy.json')
const race = read('races/abu-dhabi.json') as Race
const round = (read('races.json') as { slug: string; round: number }[]).find((r) => r.slug === 'abu-dhabi')!.round
const m = (models.rounds[round] ?? models.final) as ModelPack
const ask = (hero: string, lap: number, more: Partial<Ask> = {}): Ask => ({
  T: race.drivers.find((d) => d.code === hero)!.laps.find((r) => r[0] === lap)![1] + 0.01, hero, status: '1', soc: { [hero]: 0.6 },
  track: race.unseen!, energy: energy['abu-dhabi']['2026'], spot: '', runs: 200, ...more })
const plain = (o: Order | null) => JSON.parse(JSON.stringify({ ...o, ms: 0, pit: { ...o!.pit, ms: 0 } }))

describe('orders for the driver', () => {
  it('never uses anything that happens after the order', () => {
    const a = ask('VER', 20)
    const past = { ...race, ref: race.ref, drivers: race.drivers.map((d) => ({ ...d, finish: null, laps: d.laps.filter((r) => r[1] <= a.T) })) }
    expect(plain(orderAt(past, m, a))).toEqual(plain(orderAt(race, m, a)))
  })
  it('never tells the driver to save battery on the last lap', { timeout: 60000 }, () => {
    for (const d of race.drivers) {
      if (!d.laps.some((r) => r[0] === race.laps - 1)) continue
      expect(['save', 'manage']).not.toContain(orderAt(race, m, ask(d.code, race.laps - 1))!.kind)
    }
  })
  it('charges the battery behind the safety car unless it boxes', () => {
    const o = orderAt(race, m, ask('VER', 20, { status: '4' }))!
    expect(['charge', 'box']).toContain(o.kind)
  })
  it('does not flip a pit call back and forth', { timeout: 60000 }, () => {
    let prev: Kind | undefined, flips = 0
    const laps = race.drivers.find((d) => d.code === 'NOR')!.laps
    for (let lap = 5; lap < 30; lap++) {
      if (laps[lap][5]) break
      const o = orderAt(race, m, ask('NOR', lap, { prev }))!
      if (prev && (prev === 'box') !== (o.kind === 'box')) flips++
      prev = o.kind
    }
    expect(flips).toBeLessThanOrEqual(2)
  })
})
