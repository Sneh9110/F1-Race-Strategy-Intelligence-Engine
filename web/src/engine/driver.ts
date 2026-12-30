import { callAt, knownAt, type LiveCall } from './live'
import { carried, stateAt, STEP, withWear } from './sim'
import { solve, type Move, type Rival, type Situation, type Tactic } from './tactics'
import type { CarState, ModelPack, Race } from './types'

export type Mode = { time: number; net: number; power: number[]; speed: number[] }
export type EnergyPlan = { save: Mode; even: Mode; attack: Mode; perMJ: number }
export type Kind = 'box' | 'attack' | 'defend' | 'save' | 'push' | 'manage' | 'charge' | 'wait'
export type Order = {
  kind: Kind; title: string; why: string
  lap: number; plan: { lap: number; kind: Kind; label: string }[]
  mode: Move; pit: LiveCall; tactic: Tactic | null
  ahead: (Rival & { code: string }) | null; behind: (Rival & { code: string }) | null
  soc: number | null; ms: number
}

export type Ask = { T: number; hero: string; status: string; soc: Record<string, number>; track: { fight: number; lap: number }; energy: EnergyPlan | null; spot: string; runs?: number; prev?: Kind }

const s1 = (v: number) => v.toFixed(1)

/** Everything the engineer would tell the driver at the line, from what is known at time T. */
export function orderAt(full: Race, base: ModelPack, a: Ask): Order | null {
  const t0 = performance.now()
  const pit = callAt(full, base, a.track, a.T, a.hero, a.status, a.runs, a.prev === 'box')
  const k = knownAt(full, a.T, a.hero)
  if (!pit || !k) return null
  const m = withWear(base, full)
  const s = stateAt({ ...k.race, wear: full.wear }, k.lap, base)!
  const me = s.cars.find((c) => c.code === a.hero)!, i = s.cars.indexOf(me)
  const left = s.total - s.lap
  // what each car should lap at now: its own pace plus the state of its tyres
  const lapNow = (c: CarState) => (s.ref * (c.pace + carried(m, c.comp, c.age + 1, s.lap / s.total))) / 100
  const rival = (r: CarState | undefined, front: boolean): (Rival & { code: string }) | null => {
    if (!r) return null
    const gap = Math.abs(r.t - me.t), faster = lapNow(r) - lapNow(me)
    return { code: r.code, gap, offset: front ? r.age - me.age : me.age - r.age, softer: front ? STEP[r.comp] - STEP[me.comp] : STEP[me.comp] - STEP[r.comp],
      quali: front ? r.q - me.q : me.q - r.q, soc: a.soc[r.code] ?? null, pace: Math.max(-1.5, Math.min(1.5, front ? faster : -faster)) }
  }
  const ahead = rival(s.cars[i - 1], true), behind = rival(s.cars[i + 1], false)
  const soc = a.soc[a.hero] ?? null, e = a.energy
  const neutral = a.status === '4' || a.status === '6' || a.status === '7'
  let tactic: Tactic | null = null
  if (e && !neutral && left > 0 && ((ahead && ahead.gap <= 3) || (behind && behind.gap <= 3))) {
    const sit: Situation = {
      soc: soc ?? 0.5, ahead: ahead && ahead.gap <= 4 ? ahead : null, behind: behind && behind.gap <= 4 ? behind : null, lapsLeft: left, last: { ahead: me.energy - (ahead ? s.cars[i - 1].energy : 0), behind: me.energy - (behind ? s.cars[i + 1].energy : 0) }, track: a.track.lap, model: m.lap,
      time: { save: e.even.time - e.save.time, hold: 0, attack: e.even.time - e.attack.time },
      charge: { save: e.save.net / 4, hold: e.even.net / 4, attack: e.attack.net / 4 },
    }
    tactic = solve(sit)
  }

  const best = pit.options[pit.best], boxNow = pit.verdict.startsWith('Box')
  let kind: Kind = 'manage', title = 'Look after the tyres', why = '', mode: Move = 'hold'
  const first = tactic?.steps[0], second = tactic?.steps[1], next = s.lap + 1
  // an attack must be worth more than simply holding station, or it only empties the battery
  const edge = tactic ? tactic.byMove.attack - tactic.byMove.hold : 0
  const near = ahead && ahead.gap <= 1.5, chased = behind && behind.gap <= 1.5
  const gain = e ? s1(e.even.time - e.attack.time) : '', cost = e ? s1(e.save.time - e.even.time) : ''
  const tyresOf = (r: { offset: number }) => (r.offset < -2 ? ` on tyres ${-r.offset} laps older` : r.offset > 2 ? ` on tyres ${r.offset} laps fresher` : '')
  const spot = a.spot ? ` into ${a.spot}` : ''
  if (left <= 0) { kind = 'wait'; title = 'Race over' }
  else if (boxNow) { kind = 'box'; title = pit.verdict.replace('Box now', 'Box this lap'); why = pit.reason; mode = 'attack' }
  else if (neutral) { kind = 'charge'; title = 'Fill the battery, warm the tyres'; why = `Everyone is slow, so charging costs nothing. ${pit.reason}`; mode = 'save' }
  else if (tactic && first && first.pass >= 0.2 && ahead) {
    kind = 'attack'; mode = 'attack'; title = `Pass ${ahead.code}${spot}`
    why = `${s1(ahead.gap)}s behind${ahead.offset > 2 ? ` on tyres ${ahead.offset} laps fresher` : ''}. The chance this lap is ${Math.round(first.pass * 100)}%.`
  } else if (tactic && first && chased && first.lose > 0.08 && first.lose >= first.pass) {
    kind = 'defend'; mode = first.move === 'attack' && edge > 0.01 ? 'attack' : 'hold'
    title = `Defend from ${behind.code}`
    why = `${s1(behind.gap)}s back${tyresOf(behind)}, and the chance of losing the place this lap is ${Math.round(first.lose * 100)}%. ${mode === 'attack' ? 'Spend battery out of the corners to break clear.' : 'Cover the inside and keep the battery level.'}`
  } else if (tactic && first?.move === 'attack' && edge >= 0.02) {
    kind = 'attack'; mode = 'attack'
    if (near) { title = `Attack lap, then pass ${ahead.code} on lap ${next + 1}`; why = `Battery used now pays off one lap later. It gains ${gain}s this lap and lifts the chance on lap ${next + 1} to ${Math.round((second?.pass ?? first.pass) * 100)}%.` }
    else if (ahead && ahead.gap <= 3) { title = `Close up on ${ahead.code}`; why = `${s1(ahead.gap)}s ahead. A full attack lap gains ${gain}s here and brings the fight within reach.` }
    else { title = `Pull clear of ${behind!.code}`; why = `${s1(behind!.gap)}s back. A full attack lap gains ${gain}s here and gets out of range.` }
  } else if (tactic && first?.move === 'save') {
    kind = 'save'; mode = 'save'
    title = tactic.attackIn ? `Save battery, attack on lap ${next + tactic.attackIn}` : 'Save battery'
    why = tactic.attackIn ? `Charging costs ${cost}s now. Spending it on lap ${next + tactic.attackIn} gains ${gain}s when it can win a place.` : `Nobody can be attacked yet. Bank the energy while it only costs ${cost}s a lap.`
  } else if (e && soc !== null && soc < 0.3 && !chased) {
    kind = 'save'; mode = 'save'; title = 'Refill the battery'
    why = `It is down to about ${Math.round(soc * 100)}% and nobody is close enough to punish you. A charging lap costs ${cost}s.`
  } else if (near) {
    kind = 'manage'; title = `Stay with ${ahead.code}`
    why = tactic?.attackIn ? `Keep the battery level for now. The better chance comes from an attack lap on lap ${next + tactic.attackIn}.` : `The pass is not on: the tyres are too similar here${ahead.offset > 0 ? '' : ' and yours are no fresher'}. Save the fronts and wait for a mistake or the stops.`
  } else {
    const open = pit.windowTo !== null && me.used.size < 2
    const soon = best.stopIn !== null && best.stopIn > 1 && best.stopIn <= 5 && (a.prev === 'push' || pit.options[0].mean - best.mean >= 0.3)
    if (open) { title = 'Pit window is open'; why = pit.reason }
    else if (soon) { kind = 'push'; mode = soc === null || soc > 0.4 ? 'attack' : 'hold'; title = 'Push, the stop is close'; why = `Clear air, and stopping around lap ${best.lap} looks best. There is nothing left to save these tyres for.` }
    else why = `${ahead ? `${ahead.code} is ${s1(ahead.gap)}s ahead` : 'You lead'}${behind ? ` and ${behind.code} is ${s1(behind.gap)}s behind` : ''}. Lift early into the big stops and make the set last.`
  }

  // energy left after the flag is wasted
  if (e && left > 0 && left <= 2 && (kind === 'save' || kind === 'manage')) {
    kind = 'push'; mode = 'attack'; title = left === 1 ? 'Last lap, use everything' : 'Two laps left, empty the battery'
    why = `Charge left at the flag is wasted. Spending it gains up to ${gain}s a lap.`
  }

  const LABEL: Record<Move, [Kind, string]> = { save: ['save', 'Save'], hold: ['manage', 'Hold'], attack: ['attack', 'Attack'] }
  const plan = Array.from({ length: Math.min(8, left) }, (_, j) => {
    const lap = s.lap + 1 + j
    if (boxNow ? j === 0 : j > 0 && best.lap === lap) return { lap, kind: 'box' as Kind, label: 'Box' }
    if (neutral && j < 2) return { lap, kind: 'charge' as Kind, label: 'Charge' }
    const st = tactic?.steps[j]
    const [kd, lb] = j === 0 ? LABEL[mode] : st ? LABEL[st.move] : LABEL.hold
    return { lap, kind: kd, label: lb }
  })
  return { kind, title, why, lap: s.lap, plan, mode, pit, tactic, ahead, behind, soc, ms: performance.now() - t0 }
}
