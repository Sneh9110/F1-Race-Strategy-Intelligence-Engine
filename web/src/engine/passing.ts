import type { PassParams } from './types'

const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
export const GAP_SHIFT = 0.15

export type Fight = {
  /** laps fresher than the car ahead (negative = older) */ offset: number
  /** compound steps softer than the car ahead */ softer?: number
  /** % faster in qualifying */ pace?: number
  /** seconds behind at the line */ gap: number
  /** MJ more battery used than the car ahead on the last lap */ energy?: number
}

/** Same formula as pipeline/passing.py. `track` is the learned effect in log-odds. */
export function passChance(m: PassParams, track: number, f: Fight): number {
  const lg = Math.log(Math.max(0, f.gap) + GAP_SHIFT)
  return sigmoid(m.b0 + track + (m.off * clamp(f.offset, -25, 25)) / 10 + m.soft * (f.softer ?? 0)
    + m.dq * clamp(f.pace ?? 0, -2, 2) + m.lg * lg + m.lg2 * lg * lg + (m.en ?? 0) * clamp(f.energy ?? 0, -3, 3))
}

/** Laps of tyre advantage needed for a given chance: same compound, equal pace. */
export function price(m: PassParams, track: number, target = 0.5, gap = 0.8): number {
  const lg = Math.log(gap + GAP_SHIFT)
  return ((Math.log(target / (1 - target)) - (m.b0 + track + m.lg * lg + m.lg2 * lg * lg)) / m.off) * 10
}
