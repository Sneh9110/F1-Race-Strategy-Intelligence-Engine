import { useEffect, useMemo, useRef } from 'react'
import type { EnergyPlan } from '../engine/driver'
import type { Move } from '../engine/tactics'
import type { TrackShape } from './data'
import { SAT } from './sat'
import { atDistance } from './Track'

export type Dot = { code: string; color: string; share: number | null }
const N = 240

/** The real circuit from above, with the battery plan on the road. Cars move every frame when `cars` is given. */
export function Satellite({ slug, t, e, mode, label, cars, corners = false }: { slug: string | null; t: TrackShape; e: EnergyPlan | null; mode: Move; label: string; cars?: () => { dots: Dot[]; hero: string; near: string[] }; corners?: boolean }) {
  const s = slug ? SAT[slug] : undefined, layer = useRef<SVGGElement>(null), latest = useRef(cars)
  latest.current = cars
  const g = useMemo(() => {
    const m = s?.m ?? [1, 0, 0, 0, 1, 0], put = ([u, v]: [number, number]): [number, number] => [m[0] * u + m[1] * v + m[2], m[3] * u + m[4] * v + m[5]]
    const p = Array.from({ length: N }, (_, i) => put(atDistance(t, i / N))), xs = p.map((q) => q[0]), ys = p.map((q) => q[1])
    const x = Math.min(...xs), y = Math.min(...ys), w = Math.max(...xs) - x, h = Math.max(...ys) - y, pad = 0.07 * Math.max(w, h)
    return { put, p, view: [x - pad, y - pad, w + pad * 2, h + pad * 2], u: Math.max(w / 1.9, h) / 460, mid: [x + w / 2, y + h / 2] }
  }, [s, t])
  const d = (a: [number, number][]) => a.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`).join('')
  const plan = useMemo(() => {
    const pw = e?.[mode === 'hold' ? 'even' : mode].power
    if (!pw) return []
    // join neighbouring stretches of the same kind into one stroke
    const kind = Array.from({ length: N }, (_, i) => { const kw = pw[Math.floor((i / N) * pw.length)]; return kw > 90 ? 'use' : kw < -90 ? 'win' : '' })
    const out: { k: string; d: string }[] = []
    for (let i = 0; i < N;) { let j = i; while (j < N && kind[j] === kind[i]) j++; if (kind[i] && j - i > 1) out.push({ k: kind[i], d: d([...g.p, g.p[0]].slice(i, j + 1)) }); i = j }
    return out
  }, [e, mode, g])

  useEffect(() => {
    if (!cars) return
    const el = new Map<string, { g: SVGGElement; c: SVGCircleElement; x: SVGTextElement }>(), root = layer.current!, NS = 'http://www.w3.org/2000/svg'
    let id = 0
    const frame = () => {
      const now = latest.current?.()
      if (now) for (const c of now.dots) {
        let n = el.get(c.code)
        if (!n) {
          n = { g: document.createElementNS(NS, 'g'), c: document.createElementNS(NS, 'circle'), x: document.createElementNS(NS, 'text') }
          n.x.textContent = c.code; n.g.append(n.c, n.x); root.append(n.g); el.set(c.code, n)
        }
        n.g.style.display = c.share === null ? 'none' : ''
        if (c.share === null) continue
        const [x, y] = g.put(atDistance(t, c.share)), me = c.code === now.hero, close = now.near.includes(c.code)
        n.g.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)})`)
        const cls = me ? 'me' : close ? 'near' : ''
        if (n.g.getAttribute('class') !== cls) { n.g.setAttribute('class', cls); if (me) root.append(n.g) }
        n.c.setAttribute('r', String((me ? 9 : close ? 7 : 4.5) * g.u)); n.c.setAttribute('fill', c.color); n.c.setAttribute('stroke-width', String((me ? 3 : 1.5) * g.u))
        n.x.setAttribute('y', String(-13 * g.u)); n.x.setAttribute('font-size', String((me ? 17 : 14) * g.u)); n.x.setAttribute('stroke-width', String(4 * g.u))
      }
      id = requestAnimationFrame(frame)
    }
    id = requestAnimationFrame(frame)
    return () => { cancelAnimationFrame(id); root.replaceChildren() }
  }, [g, t, !cars]) // eslint-disable-line

  return (
    <svg className="sat" viewBox={g.view.map((x) => x.toFixed(0)).join(' ')} role="img" aria-label={label}>
      {s && <image href={`${import.meta.env.BASE_URL}img/${slug}.webp`} width={s.w} height={s.h} />}
      <path className="road" d={`${d(g.p)}Z`} strokeWidth={11 * g.u} />
      <path className="lane" d={`${d(g.p)}Z`} strokeWidth={2.2 * g.u} />
      {plan.map((x, i) => <path key={i} className={x.k} d={x.d} strokeWidth={5.5 * g.u} />)}
      {corners && t.corners.map(([k, u, v], i) => { const [x, y] = g.put([u, v]), a = Math.hypot(x - g.mid[0], y - g.mid[1]) || 1; return <text key={i} className="turn" x={x + ((x - g.mid[0]) / a) * 20 * g.u} y={y + ((y - g.mid[1]) / a) * 20 * g.u} fontSize={14 * g.u} strokeWidth={4 * g.u}>{k}</text> })}
      <g ref={layer} />
    </svg>
  )
}
