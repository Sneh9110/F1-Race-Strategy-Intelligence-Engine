export type Compound = 'S' | 'M' | 'H'
export type PassParams = {
  b0: number; off: number; soft: number; dq: number; lg: number; lg2: number; prior: number; en: number
  track: Record<string, number>
}
export type ModelPack = {
  fight: PassParams
  lap: PassParams
  wear: Record<string, number>
  sc: number
  stint: Record<'SOFT' | 'MEDIUM' | 'HARD', [number, number]>
}
/** [lap, line time, lap time, compound, tyre age, pitted at the end of this lap, track status, MJ of battery used above the field's usual lap] */
export type LapRow = [number, number, number | null, string, number, number, string, (number | null)?]
export type RaceDriver = {
  code: string; no?: string; name: string; team: string; color: string
  grid: number | null; finish: number | null; status: string | null; q: number; laps: LapRow[]
}
export type Race = {
  gp: string; slug: string; round: number; date: string; laps: number; ref: number
  wet: boolean; redFlag: boolean
  pit: { green: number; sc: number; vsc: number }; unseen: { fight: number; lap: number }
  /** tyre wear forecast for this race from the five-season model, % of a lap per 10 laps */
  wear?: Record<string, number>
  drivers: RaceDriver[]
}
export type CarState = {
  code: string; t: number; comp: Compound; age: number; pace: number; q: number
  used: Set<Compound>; pos: number; energy: number
}
export type RaceState = { lap: number; total: number; ref: number; gp: string; pit: Race['pit']; cars: CarState[]; sc: boolean }
export type Plan = { stopIn: number | null; comp: Compound }
