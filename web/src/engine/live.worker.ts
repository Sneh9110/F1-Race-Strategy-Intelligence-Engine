import { orderAt, type Ask, type Kind } from './driver'
import type { ModelPack, Race } from './types'

let race: Race, model: ModelPack
let next: { id?: string; ask: Ask } | null = null
let before: { hero: string; lap: number; age: number; kind: Kind } | null = null
self.onmessage = (e: MessageEvent<{ race?: Race; model?: ModelPack; id?: string; ask?: Ask }>) => {
  const d = e.data
  if (d.race) { race = d.race; before = null }
  if (d.model) model = d.model
  if (!d.ask || !race) return
  // only the newest question matters: skipping laps quickly must not build a queue
  if (!next) setTimeout(answer)
  next = { id: d.id, ask: d.ask }
}

function answer() {
  const d = next
  next = null
  if (!d) return
  // the last order carries over only one or two laps later in the same stint
  const row = race.drivers.find((c) => c.code === d.ask.hero)?.laps.filter((r) => r[1] <= d.ask.T).at(-1)
  const same = before && row && before.hero === d.ask.hero && row[0] >= before.lap && row[0] - before.lap <= 2 && row[4] >= before.age
  const order = orderAt(race, model, { ...d.ask, prev: same ? before!.kind : undefined })
  if (order && row) before = { hero: d.ask.hero, lap: row[0], age: row[4], kind: order.kind }
  postMessage({ id: d.id, hero: d.ask.hero, order })
}
