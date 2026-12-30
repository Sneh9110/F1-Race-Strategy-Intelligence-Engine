/** The driver's plan for the next few laps: when to save battery, when to spend it, when to defend.
 *
 *  The 2026 data shows battery spent on one lap pays off on the NEXT lap, so the state remembers the last move.
 *
 *  A small decision tree solved exactly. State: gap to the car ahead, gap to the car behind, battery charge.
 *  Each lap the driver can save, hold or attack. Costs and gains come from the circuit's energy plan,
 *  passing chances from the trained pass model.
 */
import { passChance } from './passing'
import type { PassParams } from './types'

export type Move = 'save' | 'hold' | 'attack'
export type Rival = { gap: number; offset: number; softer: number; quali: number; soc: number | null; pace: number }
export type Situation = {
  soc: number // 0 to 1
  ahead: Rival | null; behind: Rival | null
  /** seconds a lap gained (+) or lost by each move, against holding */ time: Record<Move, number>
  /** change in battery charge per lap, share of the 4 MJ store */ charge: Record<Move, number>
  /** MJ more than the car ahead (and than the car behind) used on the lap just finished */ last: { ahead: number; behind: number }
  lapsLeft: number; track: number; model: PassParams
}
export type Step = { move: Move; pass: number; lose: number; soc: number; gap: number | null }
export type Tactic = { steps: Step[]; pass: number; lose: number; byMove: Record<Move, number>; attackIn: number | null }

const MOVES: Move[] = ['save', 'hold', 'attack']
const MJ = 4
const HORIZON = 6
const LOSS = 1.0 // losing a place costs as much as winning one
const CHARGED = 0.06 // small value for ending with a full battery, so energy is never thrown away

export function solve(s: Situation): Tactic {
  const H = Math.min(HORIZON, Math.max(1, s.lapsLeft))
  const memo = new Map<number, [number, Move, number, number]>()
  const attack = (r: Rival | null, gap: number, mine: number, theirs: number) =>
    !r || gap > 3 ? 0 : passChance(s.model, s.track, { offset: r.offset, softer: r.softer, pace: r.quali, gap: Math.max(0.1, gap), energy: mine - theirs })

  // returns [value, move, chance to pass this lap, chance to lose the place this lap]
  function best(k: number, ga: number, gb: number, soc: number, ea: number, eb: number): [number, Move, number, number] {
    if (k === H) return [CHARGED * soc, 'hold', 0, 0]
    const key = k * 1e7 + Math.round(ga * 5) * 1e5 + Math.round(gb * 5) * 1e3 + Math.round(soc * 50) + (Math.round(ea * 4) + 40) * 1e8 + (Math.round(eb * 4) + 40) * 1e11
    const had = memo.get(key)
    if (had) return had
    let out: [number, Move, number, number] = [-1e9, 'hold', 0, 0]
    for (const mv of MOVES) {
      const next = value(k, ga, gb, soc, mv, ea, eb)
      if (next && next[0] > out[0] + 1e-9) out = [next[0], mv, next[1], next[2]]
    }
    memo.set(key, out)
    return out
  }
  function value(k: number, ga: number, gb: number, soc: number, mv: Move, ea: number, eb: number): [number, number, number] | null {
    const need = s.charge[mv]
    if (mv === 'attack' && soc + need < -0.02) return null // not enough charge
    const mj = -need * MJ
    const p = attack(s.ahead, ga, ea, 0)
    const q = s.behind && gb <= 3 ? passChance(s.model, s.track, { offset: s.behind.offset, softer: s.behind.softer, pace: s.behind.quali, gap: Math.max(0.1, gb), energy: -eb }) : 0
    const na = s.ahead ? clamp(ga - s.time[mv] - s.ahead.pace, 0.35, 9) : 9
    const nb = s.behind ? clamp(gb + s.time[mv] - s.behind.pace, 0.35, 9) : 9
    const rest = best(k + 1, na, nb, clamp(soc + need, 0, 1), mj, mj)
    // after a pass or a loss this fight is over; keep the rest of the plan for the case where nothing changed
    return [p - LOSS * q + (1 - p) * (1 - q) * rest[0], p, q]
  }

  const steps: Step[] = []
  let ea = s.last.ahead, eb = s.last.behind, ga = s.ahead?.gap ?? 9, gb = s.behind?.gap ?? 9, soc = s.soc, pass = 0, lose = 0, alive = 1
  for (let k = 0; k < H; k++) {
    const [, mv, p, q] = best(k, ga, gb, soc, ea, eb)
    pass += alive * p; lose += alive * q; alive *= (1 - p) * (1 - q)
    soc = clamp(soc + s.charge[mv], 0, 1)
    steps.push({ move: mv, pass: p, lose: q, soc, gap: s.ahead ? ga : null })
    ea = eb = -s.charge[mv] * MJ
    ga = s.ahead ? clamp(ga - s.time[mv] - s.ahead.pace, 0.35, 9) : 9
    gb = s.behind ? clamp(gb + s.time[mv] - s.behind.pace, 0.35, 9) : 9
  }
  const byMove = Object.fromEntries(MOVES.map((mv) => [mv, value(0, s.ahead?.gap ?? 9, s.behind?.gap ?? 9, s.soc, mv, s.last.ahead, s.last.behind)?.[0] ?? -1])) as Record<Move, number>
  const at = steps.findIndex((x) => x.move === 'attack')
  return { steps, pass, lose, byMove, attackIn: at < 0 ? null : at }
}
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
