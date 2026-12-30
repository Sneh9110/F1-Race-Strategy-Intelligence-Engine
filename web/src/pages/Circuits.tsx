import { useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import type { EnergyPlan } from '../engine/driver'
import type { Move } from '../engine/tactics'
import { day, Failed, useData, type SeasonFile, type TrackShape } from '../ui/data'
import { mainSpot, Outline } from '../ui/Track'
import { SAT } from '../ui/sat'
import { Satellite } from '../ui/Satellite'

const MODES: [Move, string][] = [['save', 'Save lap'], ['hold', 'Normal lap'], ['attack', 'Attack lap']]

export default function Circuits() {
  const season = useData<SeasonFile>('season.json'), tracks = useData<Record<string, TrackShape>>('tracks.json'), energy = useData<Record<string, { 2026: EnergyPlan; 2027: EnergyPlan }>>('energy.json')
  const [q, setQ] = useSearchParams(), [mode, setMode] = useState<Move>('attack'), top = useRef<HTMLDivElement>(null)
  if (season.error || tracks.error || energy.error) return <div className="page"><p>{Failed}</p></div>
  if (!season.data || !tracks.data || !energy.data) return <div className="page loading" aria-busy="true">Loading the circuits</div>
  const races = season.data.races, c = races.find((r) => r.key === q.get('circuit')) ?? races.find((r) => r.key === 'italy')!
  const t = tracks.data[c.key], e = c.race ? energy.data[c.race]?.[2027] ?? null : null, m = e?.[mode === 'hold' ? 'even' : mode], d = e && m ? m.time - e.even.time : 0
  const need = c.price === undefined ? null : Math.max(0, Math.round(c.price)), spot = mainSpot(t)
  const rank = races.filter((r) => r.race && energy.data![r.race]).map((r) => ({ r, v: energy.data![r.race!][2027].perMJ })).sort((a, b) => b.v - a.v), place = rank.findIndex((x) => x.r === c)
  return (
    <div className="page wide" ref={top}>
      <div className="circ">
        <div className="map"><div className="view">{c.race && SAT[c.race] && <img src={`${import.meta.env.BASE_URL}img/${c.race}.webp`} alt="" />}<Satellite slug={c.race} t={t} e={e} mode={mode} corners label={`${c.place}: where to use and win back battery on ${mode === 'attack' ? 'an attack' : mode === 'save' ? 'a saving' : 'a normal'} lap`} /></div></div>
        <div>
          <h1>{c.place}</h1>
          <p className="when">Round {c.round}, {day(c.date)} 2027{c.sprint && ', sprint weekend'}</p>
          {e ? (
            <>
              <div className="seg wide-seg" role="group" aria-label="Lap type">{MODES.map(([k, n]) => <button key={k} aria-pressed={k === mode} onClick={() => setMode(k)}>{n}</button>)}</div>
              <p className="big">{mode === 'hold' ? 'Spend exactly what you harvest. This is the lap to compare against.' : `${Math.abs(d).toFixed(1)}s ${d < 0 ? 'faster' : 'slower'} than a normal lap, and ${Math.abs(m!.net).toFixed(1)} MJ ${m!.net < 0 ? 'taken from' : 'added to'} a 4 MJ battery.`}</p>
              <ul className="legend"><li><i className="use" />Use battery</li><li><i className="win" />Win it back</li></ul>
            </>
          ) : <p className="big">No battery plan here yet. {c.evidence === 'none' || !c.race ? 'F1 did not race this circuit in 2026, so there is no telemetry to build one from.' : 'The published 2026 telemetry for this race is corrupt.'}</p>}
          <dl className="facts">
            {e && <div><dt>One megajoule is worth</dt><dd>{e.perMJ.toFixed(2)}s</dd><small>{place === 0 ? 'The most of any circuit' : place === rank.length - 1 ? 'The least of any circuit' : `${place + 1} of ${rank.length} circuits`}</small></div>}
            {need !== null && <div><dt>Tyre advantage to pass</dt><dd>{c.evidence === '2025' && '~'}{need} {need === 1 ? 'lap' : 'laps'}</dd><small>For an even chance in 5 laps</small></div>}
            {c.passes !== undefined && spot && <div><dt>Main passing place</dt><dd>{spot}</dd><small>{c.passes} passes in 2026</small></div>}
            {c.pit && <div><dt>Cost of a stop</dt><dd>{c.pit.green.toFixed(0)}s</dd><small>{c.pit.sc.toFixed(0)}s under a safety car</small></div>}
          </dl>
        </div>
      </div>
      <section className="cal">
        <h2>The 2027 season. <i>Planned under the new rules: 420 kW from the engine, 300 kW from the motor.</i></h2>
        <ul className="grid">{races.map((r) => { const x = r.race ? energy.data![r.race]?.[2027] : null; return (
          <li key={r.key}><button className="tile" aria-pressed={r.key === c.key} onClick={() => { setQ({ circuit: r.key }, { replace: true, preventScrollReset: true }); top.current?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }) }}>
            <Outline t={tracks.data![r.key]} /><span className="t-name">{r.place}</span><span className="t-date">{day(r.date)}</span><span className="t-price">{x ? <><b>{x.perMJ.toFixed(2)}s</b> per MJ</> : 'No plan yet'}</span>
          </button></li>) })}</ul>
      </section>
    </div>
  )
}
