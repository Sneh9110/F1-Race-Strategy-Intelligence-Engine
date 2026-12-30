import type { LapRow, Race, RaceDriver } from './types'

/** The parts of OpenF1's documented rows that we use. */
export type OpenF1 = {
  drivers: { driver_number: number; name_acronym: string; full_name: string; team_name: string; team_colour: string }[]
  laps: { driver_number: number; lap_number: number; date_start: string | null; lap_duration: number | null }[]
  stints: { driver_number: number; lap_start: number; lap_end: number; compound: string | null; tyre_age_at_start: number | null }[]
  pit: { driver_number: number; lap_number: number }[]
  race_control: { date: string; message: string }[]
}
export type LiveInfo = { gp: string; laps: number; ref: number; pit: Race['pit']; quali: Record<string, number> }

const ms = (d: string) => Date.parse(/[Z+]/.test(d.slice(10)) ? d : d + 'Z')

/** Track status codes as the rest of the app uses them: 1 green, 4 safety car, 5 red, 6 virtual safety car. */
export function statusLine(rows: OpenF1['race_control'], t0: number): [number, string][] {
  const out: [number, string][] = []
  for (const r of [...rows].sort((a, b) => ms(a.date) - ms(b.date))) {
    const m = r.message.toUpperCase()
    const s = /^(VSC|VIRTUAL SAFETY CAR) DEPLOYED/.test(m) ? '6' : /^SAFETY CAR DEPLOYED/.test(m) ? '4' : /^RED FLAG/.test(m) ? '5'
      : /^(TRACK CLEAR|GREEN LIGHT|VSC ENDING|VIRTUAL SAFETY CAR ENDING|SAFETY CAR IN THIS LAP)/.test(m) ? '1' : null
    if (s) out.push([(ms(r.date) - t0) / 1000, s])
  }
  return out
}

/** Turn OpenF1 rows into the same race object the engine was tested on. */
export function toRace(d: OpenF1, info: LiveInfo): { race: Race; t0: number; status: [number, string][] } | null {
  const starts = d.laps.filter((l) => l.lap_number === 1 && l.date_start).map((l) => ms(l.date_start!))
  if (!starts.length) return null
  const t0 = Math.min(...starts), status = statusLine(d.race_control, t0)
  const during = (a: number, b: number) => {
    let s = '1', hit = new Set<string>()
    for (const [t, x] of status) { if (t <= a) s = x; else if (t < b) hit.add(x) }
    hit.add(s)
    return [...hit].sort().join('')
  }
  const drivers: RaceDriver[] = d.drivers.map((v) => {
    const mine = d.laps.filter((l) => l.driver_number === v.driver_number && l.date_start).sort((a, b) => a.lap_number - b.lap_number)
    const stints = d.stints.filter((s) => s.driver_number === v.driver_number), stops = new Set(d.pit.filter((p) => p.driver_number === v.driver_number).map((p) => p.lap_number))
    const laps = mine.flatMap((l, i): LapRow[] => {
      const begin = (ms(l.date_start!) - t0) / 1000, next = mine[i + 1]
      // some laps have no duration; the next lap's start is the same moment
      const end = next && next.lap_number === l.lap_number + 1 ? (ms(next.date_start!) - t0) / 1000 : l.lap_duration ? begin + l.lap_duration : null
      if (end === null) return []
      const s = stints.find((x) => l.lap_number >= x.lap_start && l.lap_number <= x.lap_end) ?? stints[stints.length - 1]
      return [[l.lap_number, end, l.lap_duration, (s?.compound ?? '?')[0], s ? (s.tyre_age_at_start ?? 0) + l.lap_number - s.lap_start + 1 : 0, +stops.has(l.lap_number), during(begin, end)]]
    })
    return { code: v.name_acronym, name: v.full_name, team: v.team_name, color: '#' + v.team_colour, grid: null, finish: null, status: null, q: info.quali[v.name_acronym] ?? 1.5, laps }
  })
  return { t0, status, race: { gp: info.gp, slug: 'live', round: 0, date: new Date(t0).toISOString().slice(0, 10), laps: info.laps, ref: info.ref, wet: false, redFlag: false, pit: info.pit, unseen: { fight: 0, lap: 0 }, drivers } }
}
