import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { COMPOUND } from '../engine/compound'
import type { EnergyPlan, Kind, Order } from '../engine/driver'
import type { ModelPack, Race } from '../engine/types'
import { load, type TrackShape } from '../ui/data'
import { byTime, replayFeed, type Feed, type Meta } from '../ui/feed'
import { Car, heat } from '../ui/Car'
import { Satellite } from '../ui/Satellite'
import { lapTrace, Traces } from '../ui/Traces'
import { mainSpot, turns } from '../ui/Track'

const RACES = [
  { slug: 'abu-dhabi', key: 'abu-dhabi', name: 'Abu Dhabi 2026', place: 'Yas Marina', hero: 'VER', lap: 4 },
  { slug: 'belgian', key: 'belgium', name: 'Belgium 2026', place: 'Spa', hero: 'LEC', lap: 12 },
  { slug: 'singapore', key: 'singapore', name: 'Singapore 2026', place: 'Marina Bay', hero: 'GAS', lap: 8 },
]
const FLAG: Record<string, [string, string]> = { 1: ['Green flag', 'g'], 2: ['Yellow flag', 'y'], 4: ['Safety car', 'y'], 5: ['Red flag', 'r'], 6: ['Virtual SC', 'y'], 7: ['SC ending', 'y'] }
const startOf = (race: Race, pick: (typeof RACES)[number]) => race.drivers.find((x) => x.code === pick.hero)!.laps.find((l) => l[0] === pick.lap)![1] + 34
const PSI = 0.128 // Pirelli 2026: psi gained per degree
export const Tyre = ({ c }: { c: string }) => <i className={`tyre ${c}`} aria-label={COMPOUND[c as 'S'] ?? 'other'}>{c}</i>
const at = <T,>(list: T[], T: number, t: (x: T) => number): T | undefined => { let r: T | undefined = list[0]; for (const x of list) { if (t(x) > T) break; r = x } return r }

type Row = { code: string; name: string; color: string; lap: number; line: number; comp: string; age: number; out: boolean; pit: boolean; gap: number | null }
function order(f: Feed, T: number, hero: string): Row[] {
  const rows = f.race.drivers.map((d) => {
    const seen = d.laps.filter((l) => l[1] <= T), end = seen[seen.length - 1], next = d.laps[seen.length]
    return { code: d.code, name: d.name, color: d.color, lap: end?.[0] ?? 0, line: end?.[1] ?? 0, gap: null as number | null, comp: (end?.[5] ? next : end)?.[3] ?? d.laps[0]?.[3] ?? '?',
      age: end?.[5] ? 0 : end?.[4] ?? 0, out: (!next && d.finish === null) || (T - (end?.[1] ?? 0) > 2.5 * (end?.[2] ?? 130) + 60 && (end?.[0] ?? 0) < f.race.laps), pit: !!end?.[5] && T - end[1] < 25 }
  }).sort((a, b) => +a.out - +b.out || b.lap - a.lap || a.line - b.line)
  const me = f.race.drivers.find((d) => d.code === hero), mine = rows.find((r) => r.code === hero)
  if (me && mine) for (const r of rows) {
    const L = Math.min(r.lap, mine.lap), d = f.race.drivers.find((x) => x.code === r.code)!
    const a = d.laps.find((x) => x[0] === L), b = me.laps.find((x) => x[0] === L)
    if (a && b) r.gap = a[1] - b[1]
  }
  return rows
}

type Pack = { slug: string; feed: Feed; track: TrackShape; energy: EnergyPlan | null; model: ModelPack }

function Stage({ d, pick, picker }: { d: Pack; pick: (typeof RACES)[number]; picker: React.ReactNode }) {
  const { feed } = d
  const start = useMemo(() => startOf(feed.race, pick), [feed, pick])
  const [hero, setHero] = useState(pick.hero), [play, setPlay] = useState(true), [speed, setSpeed] = useState(1)
  const [T, setT] = useState(start), [res, setRes] = useState<{ id: string; hero: string; order: Order | null }>({ id: '', hero: '', order: null })
  const [log, setLog] = useState<{ t: number; hero: string; lap: number; kind: Kind; title: string }[]>([])
  const now = useRef(start), worker = useRef<Worker | null>(null), asked = useRef(''), near = useRef<string[]>([])
  const ctl = useRef({ play, speed, hero })
  ctl.current = { play, speed, hero }

  useEffect(() => {
    let id = 0, last = performance.now(), shown = 0
    const loop = (t: number) => {
      const c = ctl.current
      if (c.play && feed.has(now.current)) now.current = Math.min(feed.end, now.current + Math.min(0.1, (t - last) / 1000) * c.speed)
      last = t
      if (t - shown > 110) { shown = t; setT(now.current) }
      id = requestAnimationFrame(loop)
    }
    id = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(id)
  }, [feed])

  useEffect(() => {
    const w = new Worker(new URL('../engine/live.worker.ts', import.meta.url), { type: 'module' })
    w.postMessage({ race: feed.race, model: d.model })
    w.onmessage = (e) => {
      if (e.data.id !== asked.current) return
      setRes(e.data)
      const o = e.data.order as Order | null
      if (o) setLog((l) => (l[0]?.title === o.title && l[0]?.hero === e.data.hero ? l : [{ t: now.current, hero: e.data.hero, lap: o.lap, kind: o.kind, title: o.title }, ...l].slice(0, 60)))
    }
    worker.current = w
    return () => w.terminate()
  }, [feed, d.model])

  const rows = order(feed, T, hero), me = rows.find((r) => r.code === hero)!, i = rows.indexOf(me), driver = feed.race.drivers.find((x) => x.code === hero)!
  const status = at(feed.status, T, (x) => x[0])?.[1] ?? '1', spot = useMemo(() => mainSpot(d.track), [d.track]), corner = useMemo(() => turns(d.track), [d.track])
  const here = feed.has(T), id = `${hero}/${me.lap}/${status}/${here}`
  useEffect(() => {
    if (!me.lap) return
    asked.current = id
    const soc: Record<string, number> = {}
    for (const v of feed.race.drivers) { const x = feed.tel(v.code, now.current)?.soc; if (x != null) soc[v.code] = x }
    worker.current?.postMessage({ id, ask: { T: now.current, hero, status, soc, track: feed.race.unseen, energy: d.energy, spot } })
  }, [id]) // eslint-disable-line

  const o = res.hero === hero ? res.order : null, over = T >= feed.end - 1 || me.lap >= feed.race.laps, live = !!o && !me.out && !over
  const tel = feed.tel(hero, T), wx = at(feed.weather, T, (x) => x[0]) ?? [], mode = o?.mode ?? 'hold', soc = tel?.soc ?? null
  near.current = live ? [o.ahead?.code, o.behind?.code].filter((x): x is string => !!x) : []
  const cars = useCallback(() => ({ hero: ctl.current.hero, near: near.current, dots: feed.race.drivers.map((v) => ({ code: v.code, color: v.color, share: feed.tel(v.code, now.current)?.share ?? byTime(feed.race, v.code, now.current) })) }), [feed])
  const jump = useCallback((k: number) => {
    const c = feed.race.drivers.find((x) => x.code === ctl.current.hero)!, done = c.laps.filter((l) => l[1] <= now.current).length
    const to = c.laps[Math.max(0, Math.min(c.laps.length - 2, done - 1 + k))]
    now.current = to[1] + 0.4
    setLog((l) => l.filter((x) => x.t <= now.current))
    setT(now.current)
  }, [feed])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select, button, a')) return
      if (e.key === ' ') { e.preventDefault(); setPlay((p) => !p) } else if (e.key === 'ArrowRight') jump(1); else if (e.key === 'ArrowLeft') jump(-1)
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [jump])
  const [flag, tone] = FLAG[status] ?? FLAG[1], ahead = i > 0 && !rows[i - 1].out ? rows[i - 1] : null
  const lineAt = (code: string, lap: number) => feed.race.drivers.find((x) => x.code === code)?.laps.find((l) => l[0] === lap)?.[1] ?? null
  const mine = lineAt(hero, me.lap), theirs = ahead ? lineAt(ahead.code, me.lap) : null
  const their = theirs === null ? null : lineAt(ahead!.code, me.lap + 1)
  const pit = o?.pit, last = driver.laps.find((l) => l[0] === me.lap)?.[2] ?? null, clock = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(3).padStart(6, '0')}`

  const rival = (r: Order['ahead'], front: boolean) => {
    const row = r && rows.find((x) => x.code === r.code), p = o?.tactic?.steps[0]
    if (!r || !row) return <tr className="dim"><th scope="row">{front ? 'Ahead' : 'Behind'}</th><td colSpan={4}>{live ? 'Nobody in range' : ''}</td></tr>
    const chance = r.gap <= 3 && p ? (front ? p.pass : p.lose) : null
    return (
      <tr><th scope="row">{front ? 'Ahead' : 'Behind'}</th><td><i className="bar" style={{ background: row.color }} /><b>{r.code}</b></td><td>{front ? '-' : '+'}{r.gap.toFixed(1)}</td>
        <td>{r.soc === null ? '' : `${Math.round(r.soc * 100)}%`}</td><td>{chance === null ? 'Too far' : chance < 0.01 ? '<1%' : `${Math.round(chance * 100)}%`}</td></tr>
    )
  }

  return (
    <div className="wall">
      <section className="tower panel" aria-label="Running order. Pick a driver to follow">
        <header><h2>Lap {Math.min(feed.race.laps, me.lap + (over ? 0 : 1))}<small>/{feed.race.laps}</small></h2><p className={`flag ${tone}`}>{over ? 'Finished' : flag}</p></header>
        <ol>{rows.map((r, k) => (
          <li key={r.code}><button className={r.out ? 'out' : ''} aria-pressed={r.code === hero} aria-label={`Follow ${r.name}`} onClick={() => setHero(r.code)}>
            <span className="pos">{r.out ? '' : k + 1}</span><i className="bar" style={{ background: r.color }} /><b>{r.code}</b>
            <span className="gap">{r.out ? 'Out' : r.pit ? 'Pit' : r.code === hero ? '' : r.gap === null || (k > i && r.gap < 0) ? (me.lap - r.lap > 1 ? `${me.lap - r.lap} laps` : '') : `${r.gap > 0 ? '+' : ''}${Math.abs(r.gap) > 99 ? Math.round(r.gap) : r.gap.toFixed(1)}`}</span>
            <Tyre c={r.comp} /><span className="age">{r.age}</span>
          </button></li>
        ))}</ol>
      </section>

      <section className={`order panel ${over ? 'wait' : o?.kind ?? 'wait'}`} aria-live="polite">
        <div>
          <h1>{me.out ? `${hero} is out of the race` : over ? `${hero} finished P${driver.finish ?? i + 1}` : o ? o.title : me.lap < 3 ? 'Learning the race' : 'Working it out'}</h1>
          <p>{me.out || over ? '' : o ? o.why : me.lap < 3 ? 'The first order comes after three laps.' : ''}</p>
        </div>
        {live && <ol className="steps" aria-label="Plan for the next laps">{o.plan.slice(0, 5).map((s) => <li key={s.lap} className={s.kind}><span>Lap {s.lap}</span><b>{s.label}</b></li>)}</ol>}
      </section>

      <section className="map panel">
        <div className="view"><img src={`${import.meta.env.BASE_URL}img/${pick.slug}.webp`} alt="" /><Satellite slug={pick.slug} t={d.track} e={d.energy} mode={mode} cars={cars} label={`${pick.name} from above, following ${hero}`} />{picker}</div>
        <div className="strip"><p className="legend"><span><i className="use" />Use battery</span><span><i className="win" />Win it back</span>{!here && <span role="status">Loading telemetry</span>}</p>
        <div className="controls">
          <button onClick={() => jump(-1)} aria-label="Back a lap">Back</button>
          <button className="main" onClick={() => setPlay(!play)}>{play ? 'Pause' : 'Play'}</button>
          <button onClick={() => jump(1)} aria-label="Next lap">Next lap</button>
          <span role="group" aria-label="Playback speed">{[1, 4, 16].map((s) => <button key={s} aria-pressed={s === speed} onClick={() => setSpeed(s)}>{s}×</button>)}</span>
        </div></div>
      </section>

      <section className="panel tele">
        <Traces me={mine === null || me.out ? [] : lapTrace(feed, hero, mine, T)} other={theirs === null || me.out ? [] : lapTrace(feed, ahead!.code, theirs, Math.min(T, their ?? T))} color={driver.color} turns={corner} e={d.energy} mode={mode} names={[hero, theirs === null ? null : ahead!.code]} />
      </section>

      <section className="driver panel" style={{ ['--team' as string]: driver.color }} aria-label={`${driver.name}'s car`}>
        <header><span className="no">{driver.no}</span><div><h2>{driver.name}</h2><p>{driver.team}</p></div><strong>{me.out ? 'Out' : `P${i + 1}`}</strong></header>
        <Car color={driver.color} tyres={tel?.tyres ?? null} />
        <div className="tyres">
          <p><Tyre c={me.comp} />{COMPOUND[me.comp as 'S'] ? `${COMPOUND[me.comp as 'S'][0].toUpperCase()}${COMPOUND[me.comp as 'S'].slice(1)}s, ${me.age} ${me.age === 1 ? 'lap' : 'laps'} old` : 'Wet tyres'}</p>
          <dl>{(['Front left', 'Front right', 'Rear left', 'Rear right'] as const).map((n, k) => { const t = tel?.tyres?.[k]; return (
            <div key={n}><dt>{n}</dt><dd><i style={{ background: t ? heat(t) : undefined }} />{t ? `${t}°` : '–'}<small>{t ? `${t >= 70 ? '+' : '−'}${Math.abs((t - 70) * PSI).toFixed(1)} psi` : ''}</small></dd></div>) })}</dl>
        </div>
        <dl className="nums">
          <div><dt>Speed, km/h</dt><dd>{tel ? Math.round(tel.speed) : '–'}</dd></div>
          <div><dt>Gear</dt><dd>{tel ? tel.gear || 'N' : '–'}</dd></div>
          <div><dt>Last lap</dt><dd className="lap">{last ? clock(last) : '–'}</dd></div>
        </dl>
        <div className="batt" role="img" aria-label={soc === null ? 'Battery not available' : `Battery about ${Math.round(soc * 100)}%`}>
          <p><span>Battery, estimated</span><b>{soc === null ? 'n/a' : `${Math.round(soc * 100)}%`}</b></p>
          <div className={soc !== null && soc < 0.25 ? 'low' : ''}><i style={{ transform: `scaleX(${soc ?? 0})` }} /></div>
          <p className={(tel?.kw ?? 0) > 30 ? 'use' : (tel?.kw ?? 0) < -30 ? 'win' : 'dim'}>{!tel || soc === null ? 'No sensor' : tel.kw > 30 ? `Using ${Math.round(tel.kw / 10) * 10} kW` : tel.kw < -30 ? `Charging ${Math.round(-tel.kw / 10) * 10} kW` : 'Holding steady'}</p>
        </div>
        <table className="rivals"><thead><tr><td /><th scope="col">Car</th><th scope="col">Gap</th><th scope="col">Battery</th><th scope="col">Pass chance</th></tr></thead><tbody>{rival(live ? o.ahead : null, true)}{rival(live ? o.behind : null, false)}</tbody></table>
      </section>

      <section className="panel stop">
        <h2>Pit stop</h2>
        {pit && live ? (
          <>
            <p>{pit.reason} Stopping now puts you out around P{pit.rejoin.pos}{pit.rejoin.behind && `, behind ${pit.rejoin.behind}`}.</p>
            <table className="opts"><caption>Average finish for each plan</caption><tbody>{pit.options.map((x, k) => {
              const lo = Math.min(...pit.options.map((y) => y.mean)), hi = Math.max(...pit.options.map((y) => y.mean), lo + 1)
              return <tr key={k} className={k === pit.best ? 'top1' : ''}><th scope="row">{x.lap ? `Lap ${x.lap}` : 'No more stops'}</th><td>{x.lap ? COMPOUND[x.comp] : ''}</td><td className="b"><i style={{ width: `${100 - ((x.mean - lo) / (hi - lo)) * 82}%` }} /></td><td className="num">P{x.mean.toFixed(1)}</td></tr>
            })}</tbody></table>
          </>
        ) : <p className="dim">No call right now.</p>}
      </section>
      <section className="panel cond">
        <h2>Conditions</h2>
        <dl>
          <div><dt>Track</dt><dd>{wx[2] ? `${Math.round(wx[2])}°C` : '–'}</dd></div>
          <div><dt>Air</dt><dd>{wx[1] ? `${Math.round(wx[1])}°C` : '–'}</dd></div>
          <div><dt>Humidity</dt><dd>{wx[3] ? `${Math.round(wx[3])}%` : '–'}</dd></div>
          <div><dt>Wind</dt><dd>{wx[4] !== undefined ? `${(wx[4] * 3.6).toFixed(0)} km/h` : '–'}</dd></div>
          <div><dt>Rain</dt><dd>{wx[5] ? 'Yes' : 'No'}</dd></div>
          <div><dt>Tyre wear</dt><dd>{feed.race.wear ? `${((feed.race.wear.wear_MEDIUM / 1000) * feed.race.ref).toFixed(2)}s a lap` : '–'}</dd></div>
          <div><dt>1 MJ is worth</dt><dd>{d.energy ? `${d.energy.perMJ.toFixed(2)}s` : '–'}</dd></div>
          <div><dt>A stop costs</dt><dd>{feed.race.pit.green.toFixed(0)}s</dd></div>
        </dl>
      </section>
      <section className="panel radio">
        <h2>Radio</h2>
        <ul className="log">{[...log.filter((l) => l.t <= T + 1).map((l) => ({ t: l.t, k: l.kind as string, a: `Lap ${l.lap + 1}, ${l.hero}`, b: l.title })), ...feed.messages.filter((x) => x[0] <= T && x[0] > start - 300).map((x) => ({ t: x[0], k: '', a: 'Race control', b: (x[1].charAt(0) + x[1].slice(1).toLowerCase()).replace(/\bvsc\b/i, 'Virtual safety car').replace(/\bdrs\b/i, 'DRS') }))].sort((a, b) => b.t - a.t).slice(0, 8).map((l) => <li key={l.t + l.b} className={l.k}><span>{l.a}</span>{l.b}</li>)}</ul>
      </section>
      <p className="note"><b>Recorded telemetry from {pick.name}, at race speed.</b> The engine knows only what has happened so far. The driver never heard these orders, so one can repeat until something changes.</p>
    </div>
  )
}

export default function Cockpit() {
  const [q, setQ] = useSearchParams()
  const pick = RACES.find((r) => r.slug === q.get('race')) ?? RACES[0]
  const [d, setD] = useState<Pack | null>(null), [bad, setBad] = useState(false), [slow, setSlow] = useState(false)
  useEffect(() => {
    let on = true
    setBad(false); setSlow(false)
    const wait = setTimeout(() => setSlow(true), 10_000)
    Promise.all([
      load<Race>(`races/${pick.slug}.json`), load<Meta>(`live/${pick.slug}.json`), load<Record<string, TrackShape>>('tracks.json'), load<{ rounds: Record<string, ModelPack> }>('models.json'),
      load<Record<string, { 2026: EnergyPlan }>>('energy.json'),
    ]).then(async ([race, meta, tracks, models, energy]) => {
      const feed = replayFeed(race, meta, (p) => load<string>(`live/${pick.slug}/${p}.json`))
      await feed.ready(startOf(race, pick))
      if (on) setD({ slug: pick.slug, feed, track: tracks[pick.key], energy: energy[pick.slug]?.[2026] ?? null, model: models.rounds[race.round] })
    }).catch(() => on && setBad(true)).finally(() => clearTimeout(wait))
    return () => { on = false; clearTimeout(wait) }
  }, [pick])
  return (
    <>
      {/* the race picker sits on the map; it is built here because it outlives each race */}
      {bad ? <p className="page">The data did not load. Check your connection and reload the page.</p>
        : d && d.slug === pick.slug ? <Stage key={d.slug} d={d} pick={pick} picker={<div className="races" role="group" aria-label="Race">{RACES.map((r) => <button key={r.slug} aria-pressed={r === pick} onClick={() => setQ({ race: r.slug }, { replace: true, preventScrollReset: true })}><b>{r.place}</b>{r.name}</button>)}</div>} />
          : <div className="boot" aria-busy="true"><p>Loading {pick.name} telemetry{slow && <small>Your connection is slow. Still downloading.</small>}</p></div>}
    </>
  )
}
