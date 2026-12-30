import type { EnergyPlan } from '../engine/driver'
import type { Move } from '../engine/tactics'
import type { Feed, Tel } from './feed'

const W = 1000
type P = Tel & { t: number }
const cache = new Map<string, P[]>()

/** One car's lap so far, sampled from the feed. */
export function lapTrace(feed: Feed, code: string, from: number, to: number): P[] {
  const k = `${feed.race.slug}/${code}/${from}`
  let a = cache.get(k)
  if (!a) { if (cache.size > 40) cache.clear(); cache.set(k, (a = [])) }
  for (let t = a.length ? a[a.length - 1].t + 0.4 : from + 0.2; t <= to; t += 0.4) {
    const x = feed.tel(code, t)
    if (!feed.has(t)) break // carry on from here once it has downloaded
    if (x && t < from + 6 && x.share > 0.5) a.push({ ...x, share: 0, t }) // still finishing the last lap
    else if (x && (!a.length || x.share >= a[a.length - 1].share)) a.push({ ...x, t })
    else if (!x) a.push({ ...(a[a.length - 1] ?? { speed: 0, throttle: 0, brake: false, gear: 0, share: 0, soc: null, kw: 0, tyres: null }), t })
  }
  return a.filter((x) => x.t <= to)
}
const path = (a: P[], y: (p: P) => number) => a.map((p, i) => `${i ? 'L' : 'M'}${(p.share * W).toFixed(1)} ${y(p).toFixed(1)}`).join('')

export function Traces({ me, other, color, turns, e, mode, names }: { me: P[]; other: P[]; color: string; turns: { name: string; s: number }[]; e: EnergyPlan | null; mode: Move; names: [string, string | null] }) {
  const last = me[me.length - 1], pw = e?.[mode === 'hold' ? 'even' : mode].power
  const row = (cls: string, title: string, unit: string, h: number, y: (p: P) => number, extra?: React.ReactNode, ticks: [string, number][] = []) => (
    <div className={`tr ${cls}`}>
      <p>{title}{unit && <small>{unit}</small>}</p>
      <svg viewBox={`0 0 ${W} ${h}`} preserveAspectRatio="none" aria-hidden="true">
        {turns.map((t) => <line key={t.name} className="tick" x1={t.s * W} x2={t.s * W} y1="0" y2={h} />)}
        {ticks.map(([k, v]) => <line key={k} className="lvl" x1="0" x2={W} y1={v} y2={v} />)}
        {extra}
        {other.length > 1 && <path className="other" d={path(other, y)} />}
        {me.length > 1 && <path className="mine" style={{ stroke: color }} d={path(me, y)} />}
        {last && <line className="cursor" x1={last.share * W} x2={last.share * W} y1="0" y2={h} />}
      </svg>
      <span className="lv">{ticks.map(([k, v]) => <i key={k} style={{ top: `${(v / h) * 100}%` }}>{k}</i>)}</span>
    </div>
  )
  const kw = (v: number) => 30 - (Math.max(-350, Math.min(350, v)) / 350) * 27
  return (
    <figure className="traces" aria-label={`Speed, pedals and battery power for ${names[0]}${names[1] ? ` against ${names[1]}` : ''} on this lap`}>
      <figcaption><span><i style={{ background: color }} />{names[0]}, this lap</span>{names[1] && <span><i className="w" />{names[1]}, car ahead</span>}</figcaption>
      <div className="turns" aria-hidden="true">{turns.filter((t, i) => !i || turns.slice(0, i).every((u) => Math.abs(u.s - t.s) > 0.027)).map((t) => <span key={t.name} style={{ left: `${t.s * 100}%` }}>{t.name}</span>)}</div>
      {row('speed', 'Speed', 'km/h', 100, (p) => 98 - (Math.min(350, p.speed) / 350) * 96, null, [['300', 98 - (300 / 350) * 96], ['200', 98 - (200 / 350) * 96], ['100', 98 - (100 / 350) * 96]])}
      {row('pedal', 'Throttle', '', 40, (p) => 38 - (p.throttle / 100) * 36)}
      {row('brake', 'Brake', '', 20, (p) => (p.brake ? 3 : 18))}
      {row('power', 'Battery', 'kW', 60, (p) => kw(p.kw), pw?.map((v, i) => Math.abs(v) > 40 && <rect key={i} className={v > 0 ? 'use' : 'win'} x={(i / pw.length) * W} width={W / pw.length + 0.5} y={v > 0 ? kw(v) : 30} height={Math.abs(kw(v) - 30)} />), [['0', 30]])}
    </figure>
  )
}
