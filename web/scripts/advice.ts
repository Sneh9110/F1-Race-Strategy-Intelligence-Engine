/** Does following the battery advice go with passing more? Uses every close fight in the tested 2026 races. */
import { readFileSync, writeFileSync } from 'node:fs'
import { orderAt, type EnergyPlan } from '../src/engine/driver'
import type { ModelPack, Race } from '../src/engine/types'

const url = (f: string) => new URL(`../public/data/${f}`, import.meta.url)
const read = (f: string) => JSON.parse(readFileSync(url(f), 'utf8'))
const models = read('models.json').rounds as Record<string, ModelPack>, energy = read('energy.json')
const cell = () => ({ n: 0, passed: 0 })
const out = { attack: { used: cell(), kept: cell() }, wait: { used: cell(), kept: cell() } }
for (const r of read('races.json')) {
  const m = models[r.round]
  if (!m || r.wet || !energy[r.slug]) continue
  const race = read(`races/${r.slug}.json`) as Race, plan = energy[r.slug]['2026'] as EnergyPlan
  for (const d of race.drivers) for (let i = 4; i < d.laps.length - 2; i++) {
    const row = d.laps[i], next = d.laps[i + 1], then = d.laps[i + 2]
    if (row[6] !== '1' || next[6] !== '1' || then[6] !== '1' || row[5] || next[5] || then[5] || next[7] == null) continue
    const front = race.drivers.map((o) => ({ o, a: o.laps.find((x) => x[0] === row[0]), b: o.laps.find((x) => x[0] === next[0]), c: o.laps.find((x) => x[0] === then[0]) })).filter((x) => x.a && x.b && x.c && x.a[1] < row[1]).sort((x, y) => y.a![1] - x.a![1])[0]
    if (!front || row[1] - front.a![1] > 1.5 || front.a![5] || front.b![5] || front.c![5] || front.b![7] == null) continue
    const order = orderAt(race, m, { T: row[1] + 0.01, hero: d.code, status: '1', soc: {}, track: race.unseen, energy: plan, spot: '', runs: 1 })
    if (!order?.tactic) continue
    const said = order.mode === 'attack' ? out.attack : out.wait
    // spent clearly more than the car ahead on the advised lap; passed by the end of the lap after
    const c = next[7]! - front.b![7]! > 0.5 ? said.used : said.kept
    c.n++; if (then[1] < front.c![1]) c.passed++
  }
  console.log(r.slug, JSON.stringify(out))
}
writeFileSync(url('advice.json'), JSON.stringify(out))
