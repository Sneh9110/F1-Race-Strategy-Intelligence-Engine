import type { Race } from '../engine/types'

export type Tel = { speed: number; throttle: number; brake: boolean; gear: number; share: number; soc: number | null; kw: number; tyres: [number, number, number, number] | null }
export type Meta = { step: number; count: number; piece: number; codes: string[]; status: [number, string][]; messages: [number, string][]
  /** [time, air C, track C, humidity %, wind m/s, raining] */ weather: number[][] }
export interface Feed {
  race: Race; end: number; status: [number, string][]; messages: [number, string][]; weather: number[][]
  tel(code: string, T: number): Tel | null
  /** Resolves once the telemetry around T is here. */ ready(T: number): Promise<unknown>
  has(T: number): boolean
}
const CELL = 12

/** Share of the current lap by time alone, used where a car has no telemetry. */
export function byTime(race: Race, code: string, T: number, live = false): number | null {
  const d = race.drivers.find((x) => x.code === code)
  let prev = 0, pace: number | null = null
  for (const r of d?.laps ?? []) { if (r[1] >= T) return (T - prev) / Math.max(1, r[1] - prev); pace = r[1] - prev; prev = r[1] }
  // on a live feed the current lap has no end yet, so pace it from the last one
  return live && pace && T - prev < pace * 2.5 ? Math.min(0.995, (T - prev) / pace) : null
}

/** Recordings are stored as gzip of byte-wise differences, grouped by field, in base64. */
export async function unpack(text: string, rows: number, count: number): Promise<ArrayBuffer> {
  const zipped = Uint8Array.from(atob(text), (c) => c.charCodeAt(0))
  const d = new Uint8Array(await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
  if (d.length !== rows * count * CELL) throw new Error('The recording is incomplete')
  const out = new Uint8Array(d.length)
  for (let f = 0, n = 0; f < CELL; f++) for (let r = 0; r < rows; r++) for (let k = 0, v = 0; k < count; k++) {
    v = (v + d[n++]) & 255
    out[(r * count + k) * CELL + f] = v
  }
  return out.buffer
}

export function replayFeed(race: Race, meta: Meta, get: (piece: number) => Promise<string>): Feed {
  const row = new Map(meta.codes.map((c, i) => [c, i])), last = Math.ceil(meta.count / meta.piece) - 1
  const have = new Map<number, DataView>(), asked = new Map<number, Promise<void>>()
  const size = (p: number) => Math.min(meta.piece, meta.count - p * meta.piece)
  const want = (p: number): Promise<void> => {
    if (p < 0 || p > last) return Promise.resolve()
    let job = asked.get(p)
    if (!job) {
      job = get(p).then((text) => unpack(text, meta.codes.length, size(p))).then((b) => { have.set(p, new DataView(b)) })
      asked.set(p, job)
      job.catch(() => setTimeout(() => asked.delete(p), 3000)) // playing on asks for it again
    }
    return job
  }
  const cell = (i: number, k: number): Tel | null => {
    if (k < 0 || k >= meta.count) return null
    const p = Math.floor(k / meta.piece), v = have.get(p)
    if (!v) { void want(p).catch(() => {}); return null }
    if (!asked.has(p + 1) && p < last) void want(p + 1).catch(() => {}) // stay one piece ahead
    const o = (i * size(p) + k - p * meta.piece) * CELL
    if (v.getUint8(o + 3) === 255) return null
    const t = v.getUint8(o + 2)
    return { speed: v.getUint16(o, true), throttle: t & 127, brake: t > 127, gear: v.getUint8(o + 3), share: v.getUint16(o + 4, true) / 65535,
      soc: v.getUint8(o + 6) / 250, kw: v.getInt8(o + 7) * 5, tyres: [v.getUint8(o + 8), v.getUint8(o + 9), v.getUint8(o + 10), v.getUint8(o + 11)] }
  }
  return {
    race, status: meta.status, messages: meta.messages, weather: meta.weather, end: Math.max(...race.drivers.flatMap((d) => d.laps.map((l) => l[1]))),
    ready: (T) => want(Math.floor(T / meta.step / meta.piece)),
    has: (T) => { const p = Math.floor(T / meta.step / meta.piece); return p < 0 || p > last || have.has(p) },
    tel(code, T) {
      const i = row.get(code), x = T / meta.step, k = Math.floor(x)
      if (i === undefined) return null
      const a = cell(i, k), b = cell(i, k + 1)
      if (!a || !b || b.share < a.share) return a
      const f = x - k
      return { ...a, speed: a.speed + (b.speed - a.speed) * f, share: a.share + (b.share - a.share) * f }
    },
  }
}
