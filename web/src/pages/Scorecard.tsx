import { useState } from 'react'
import { Failed, useData, type SeasonFile } from '../ui/data'

type Cal = { said: number; was: number; n: number }
type Test = { n: number; logloss: number; base: number; noTyres: number; noBattery: number; auc: number; calibration: Cal[] }
type Sim = {
  summary: { share: number; races: number; engine: number; hold: number; podium: number; podiumHold: number; winner: number; leader: number }[]
  rows: { gp: string; share: number; engine: number; hold: number; winner: string; actual: string; wet: boolean; redFlag: boolean }[]
}
const pct = (v: number) => `${Math.round(v * 100)}%`

function Calibration({ c }: { c: Cal[] }) {
  const S = 380, P = 44, x = (v: number) => P + v * (S - P - 14), y = (v: number) => S - P - v * (S - P - 14)
  const [i, set] = useState(5)
  return (
    <figure className="chart">
      <figcaption>If the engine says 70%, does it happen 70% of the time? Dots on the line mean yes.</figcaption>
      <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label={c.map((d) => `said ${pct(d.said)}, happened ${pct(d.was)}`).join('; ')}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => <g key={v}><line className="grid-l" x1={P} x2={S - 14} y1={y(v)} y2={y(v)} /><text className="ax" x={P - 6} y={y(v) + 4} textAnchor="end">{pct(v)}</text><text className="ax" x={x(v)} y={S - P + 18} textAnchor="middle">{pct(v)}</text></g>)}
        <line className="ideal" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
        <polyline className="curve" points={c.map((d) => `${x(d.said)},${y(d.was)}`).join(' ')} />
        {c.map((d, k) => <g key={k} onPointerEnter={() => set(k)}><circle r="16" cx={x(d.said)} cy={y(d.was)} fill="transparent" /><circle className={k === i ? 'pt you' : 'pt solid'} r="6" cx={x(d.said)} cy={y(d.was)} /></g>)}
        <text className="ax strong" x={(S + P) / 2} y={S - 6} textAnchor="middle">What the engine said</text>
        <text className="ax strong" transform={`translate(-6 ${(S - P) / 2}) rotate(-90)`} textAnchor="middle">What happened</text>
      </svg>
      <p className="tip">Said {pct(c[i].said)}, happened {pct(c[i].was)} of the time, across {c[i].n} fights.</p>
    </figure>
  )
}

type Pace = { score: { five: number; one: number; flat: number }; n: number; trainLaps: number; trainRaces: number }
type Cell = { n: number; passed: number }
type Advice = Record<'attack' | 'wait', { used: Cell; kept: Cell }>
const Bars = ({ rows }: { rows: { label: string; rate: number; n: number }[] }) => {
  const max = Math.max(...rows.map((r) => r.rate))
  return <table className="bars"><tbody>{rows.map((r) => <tr key={r.label}><th scope="row">{r.label}</th><td><i style={{ width: `${(r.rate / max) * 100}%` }} /></td><td className="num">{pct(r.rate)}</td><td className="num dim">{r.n.toLocaleString('en')} laps</td></tr>)}</tbody></table>
}

export default function Scorecard() {
  const p = useData<{ yh: Test; y1: Test }>('passtest.json'), s = useData<Sim>('simtest.json'), z = useData<SeasonFile>('season.json'), w = useData<Pace>('pacetest.json'), v = useData<Advice>('advice.json')
  if (p.error || s.error || z.error || w.error || v.error) return <div className="page"><p>{Failed}</p></div>
  if (!p.data || !s.data || !z.data || !w.data || !v.data) return <div className="page loading" aria-busy="true">Loading the results</div>
  const sum = s.data.summary, half = sum.find((x) => x.share === 0.5)!, late = sum.find((x) => x.share === 0.75)!, k = w.data, r = (c: Cell) => c.passed / c.n
  const off = z.data.rawOffset, set = z.data.setup, y = p.data.y1
  return (
    <div className="page">
      <h1>Tested on races it had never seen. <i>To predict round 12 of 2026, it learned from 2022 to 2025 and from rounds 1 to 11.</i></h1>
      <section className="split">
        <h2>Battery wins the pass one lap later</h2>
        <div className="body">
        <p>Nobody broadcasts battery use, so we worked it out from how each car accelerates. Then we checked close fights: how much more battery did the chasing car use than the car ahead, and did it pass on the next lap?</p>
        <Bars rows={set} />
        <p>On the same lap, extra battery showed almost no effect. That is why the engine tells the driver to set up a pass a lap early.</p>
        <p>In fights where the engine called an attack lap, {pct(r(v.data.attack.used))} of drivers who used clearly more battery got past by the end of the next lap, against {pct(r(v.data.attack.kept))} of those who did not. When it advised waiting, the gap was similar ({pct(r(v.data.wait.used))} against {pct(r(v.data.wait.kept))}), so it is better at saying how to attack than at choosing when.</p>
        </div>
      </section>
      <section className="split">
        <h2>Fresh tyres win passes too</h2>
        <div className="body">
        <p>How often a car within 1.5s got past on the next lap, by tyre age against the car ahead.</p>
        <Bars rows={off} />
        </div>
      </section>
      <section className="split">
        <h2>Which fights end in a pass</h2>
        <div className="body">
          <p>Given one car that passed within five laps and one that did not, it ranks them correctly {pct(p.data.yh.auc)} of the time, over {p.data.yh.n.toLocaleString('en')} unseen moments.</p>
          <p>Taking away tyre age makes the next-lap forecast {(((y.noTyres - y.logloss) / y.logloss) * 100).toFixed(1)}% worse. Taking away our battery estimate makes it {(((y.noBattery - y.logloss) / y.logloss) * 100).toFixed(1)}% worse. The estimate helped in 12 of the 18 races, and it never uses a later lap.</p>
          <Calibration c={p.data.yh.calibration} />
        </div>
      </section>
      <section className="split">
        <h2>What five seasons add</h2>
        <div className="body">
        <p>The tyre wear model learned from {k.trainLaps.toLocaleString('en')} race laps since 2022. This is its error when forecasting how a stint slows down, as a share of lap time. Lower is better.</p>
        <div className="scroll"><table className="data"><thead><tr><th scope="col">Trained on</th><th scope="col">Error</th></tr></thead><tbody>
          <tr><th scope="row">Five seasons</th><td>{k.score.five.toFixed(2)}%</td></tr><tr><th scope="row">2026 only</th><td>{k.score.one.toFixed(2)}%</td></tr><tr><th scope="row">No model, tyres never change</th><td>{k.score.flat.toFixed(2)}%</td></tr>
        </tbody></table></div>
        </div>
      </section>
      <section className="split">
        <h2>Forecasting the finish</h2>
        <div className="body">
        <p>The rival to beat is a simple rule: everyone finishes where they are now.</p>
        <div className="scroll"><table className="data">
          <thead><tr><th scope="col">Predicted at</th><th scope="col">Engine error</th><th scope="col">Simple rule error</th><th scope="col">Winner picked</th><th scope="col">Leader won</th></tr></thead>
          <tbody>{sum.map((x) => <tr key={x.share} className={x.engine > x.hold ? 'miss' : ''}><th scope="row">{pct(x.share)} distance</th><td>{x.engine.toFixed(2)} places</td><td>{x.hold.toFixed(2)} places</td><td>{Math.round(x.winner * x.races)} of {x.races}</td><td>{Math.round(x.leader * x.races)} of {x.races}</td></tr>)}</tbody>
        </table></div>
        <p className="note">From half distance the engine picked {Math.round(half.winner * half.races)} winners. With only {half.races} races, one or two either way is luck.</p>
        </div>
      </section>
      <section className="split">
        <h2>What it gets wrong</h2>
        <div className="body">
        <ul className="plain">
          <li><b>Tyre temperature is a guess it does not act on.</b> We estimate it with physics, but in tests it did not improve lap time forecasts. You see it on the dash. No order depends on it.</li>
          <li><b>Battery level is an estimate.</b> We can check how much energy was used against what happened next. Nobody outside a team can check the exact percentage. It is roughest early on: in the first 15 laps it sits about 12 to 15 points away from what the full race later suggests, then about 8.</li>
          <li><b>Late in a race it adds little.</b> At 75% distance the simple rule wins, {late.hold.toFixed(2)} places of error against {late.engine.toFixed(2)}.</li>
          <li><b>It does not handle rain.</b> There were too few wet laps in 2026 to learn from.</li>
          <li><b>It has not coached a real driver.</b> These are tests on recorded races, so they show what goes with passing, not proof of cause.</li>
        </ul>
        </div>
      </section>
    </div>
  )
}
