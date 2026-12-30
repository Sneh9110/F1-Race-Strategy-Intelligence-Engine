import { useEffect, useRef } from 'react'

const W = 800, H = 306 // drawn smaller than the photo, which keeps fine detail from shimmering
const get = (f: string) => new Promise<HTMLImageElement>((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = `${import.meta.env.BASE_URL}img/${f}.webp` })
let photo: Promise<HTMLImageElement[]> | null = null
const load = () => (photo ??= Promise.all([get('car'), get('car-paint')])) // the photo, and which parts of it are red paint

/** Blue when cold, green in the window, amber then red when hot. */
export const heat = (t: number) => {
  const s: [number, number[]][] = [[70, [64, 150, 255]], [95, [70, 214, 160]], [108, [70, 214, 160]], [120, [255, 184, 60]], [135, [255, 74, 60]]]
  const i = Math.max(1, s.findIndex((x) => x[0] >= t) === -1 ? s.length - 1 : s.findIndex((x) => x[0] >= t)), [a, b] = [s[i - 1], s[i]], k = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0])))
  return `rgb(${a[1].map((x, j) => Math.round(x + (b[1][j] - x) * k)).join(' ')})`
}

/** A real photo of an F1 car. Its red panels take the team's colour, and its tyres glow with their estimated temperature. */
export function Car({ color, tyres }: { color: string; tyres: [number, number, number, number] | null }) {
  const c = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    let on = true
    load().then(([img, paint]) => {
      const x = c.current?.getContext('2d', { willReadFrequently: true })
      if (!on || !x) return
      x.imageSmoothingQuality = 'high'
      x.clearRect(0, 0, W, H); x.drawImage(paint, 0, 0, W, H)
      const m = x.getImageData(0, 0, W, H).data
      x.clearRect(0, 0, W, H); x.drawImage(img, 0, 0, W, H)
      const d = x.getImageData(0, 0, W, H), p = d.data, n = parseInt(color.slice(1), 16), team = [n >> 16, (n >> 8) & 255, n & 255]
      for (let i = 0; i < p.length; i += 4) {
        if (m[i] < 6 || !p[i + 3]) continue
        const k = m[i] / 255, v = p[i] / 215, w = Math.min(p[i + 1], p[i + 2]) / Math.max(1, p[i]) * 0.7 // brightness, and how washed out it was
        for (let j = 0; j < 3; j++) p[i + j] += (Math.min(255, v * (team[j] * (1 - w) + 240 * w)) - p[i + j]) * k
      }
      x.putImageData(d, 0, 0)
    }, () => {})
    return () => { on = false }
  }, [color])
  const glow = (i: number, x: number, y: number, r: number, k = 1) => tyres && <circle cx={x} cy={y} r={r} stroke={heat(tyres[i])} strokeWidth={r * 0.34} opacity={0.62 * k} />
  return (
    <div className="car">
      <canvas ref={c} width={W} height={H} aria-hidden="true" />
      <svg viewBox="0 0 1292 494" aria-hidden="true">{glow(0, 582, 312, 104)}{glow(1, 318, 214, 58, 0.75)}{glow(2, 1212, 173, 60)}</svg>
    </div>
  )
}
