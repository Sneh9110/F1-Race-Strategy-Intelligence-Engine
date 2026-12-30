/** Personal live feed: reads OpenF1 during a session and serves it to the app on this computer.
 *
 *  OPENF1_USERNAME=... OPENF1_PASSWORD=... npm run live          (paid live tier)
 *  npm run live -- --session 9839                                (replays nothing, just loads a finished session, free)
 */
import { createServer } from 'node:http'
import { readFileSync } from 'node:fs'
import { toRace, type OpenF1 } from '../src/engine/openf1'

const API = process.env.OPENF1_URL ?? 'https://api.openf1.org', PORT = +(process.env.PORT ?? 8787)
const { OPENF1_USERNAME: user, OPENF1_PASSWORD: password } = process.env
const arg = process.argv.indexOf('--session'), wanted = arg > 0 ? process.argv[arg + 1] : 'latest'
const read = (f: string) => JSON.parse(readFileSync(new URL(`../public/data/${f}`, import.meta.url), 'utf8'))
const wait = (t: number) => new Promise((r) => setTimeout(r, t))

let token = '', until = 0
async function get(path: string): Promise<any[]> {
  if (user && password && Date.now() > until) {
    const r = await fetch(`${API}/token`, { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body: new URLSearchParams({ username: user, password }) })
    if (!r.ok) throw new Error(`OpenF1 sign-in failed (${r.status}). Check the username and password.`)
    const t = await r.json()
    token = t.access_token
    until = Date.now() + (Number(t.expires_in ?? 3600) - 120) * 1000
  }
  await wait(user ? 1050 : 2100) // stay inside 60 (paid) or 30 (free) requests a minute
  const r = await fetch(`${API}/v1/${path}`, token ? { headers: { Authorization: `Bearer ${token}` } } : {})
  if (r.status === 404) return []
  if (r.status === 401 || r.status === 403) throw new Error('OpenF1 refused the request. Live sessions need the paid tier.')
  if (!r.ok) throw new Error(`OpenF1 ${path.split('?')[0]}: ${r.status}`)
  return r.json()
}

let body = JSON.stringify({ waiting: 'Connecting to OpenF1' })
createServer((_, res) => res.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-store' }).end(body))
  .listen(PORT, '127.0.0.1', () => console.log(`Live bridge on http://127.0.0.1:${PORT}`))

async function main() {
  const [session] = await get(`sessions?session_key=${wanted}`)
  if (!session) throw new Error('No session found.')
  const season = read('season.json').races as any[]
  const c = season.find((r) => [session.location, session.circuit_short_name].some((x: string) => x?.toLowerCase().includes(r.place.toLowerCase()) || r.place.toLowerCase().includes(x?.toLowerCase()))) ?? null
  const q = `session_key=${session.session_key}`
  const quali: Record<string, number> = {}
  const drivers = (await get(`drivers?${q}`)) as OpenF1['drivers']
  const [qs] = await get(`sessions?meeting_key=${session.meeting_key}&session_name=Qualifying`)
  if (qs) {
    const best = new Map<number, number>()
    for (const l of await get(`laps?session_key=${qs.session_key}`)) if (l.lap_duration) best.set(l.driver_number, Math.min(best.get(l.driver_number) ?? 1e9, l.lap_duration))
    const pole = Math.min(...best.values())
    for (const d of drivers) { const b = best.get(d.driver_number); if (b) quali[d.name_acronym] = Math.min(5, (b / pole - 1) * 100) }
  }
  const info = { gp: `${session.location} ${session.session_name}`, laps: c?.laps ?? 57, ref: 90, pit: c?.pit ?? { green: 22, sc: 14, vsc: 15 }, quali }
  const tel: Record<string, number[]> = {}
  let since = new Date(Date.now() - 15000).toISOString()
  for (;;) {
    try {
      const [laps, stints, pit, race_control] = [await get(`laps?${q}`), await get(`stints?${q}`), await get(`pit?${q}`), await get(`race_control?${q}`)]
      const cars = await get(`car_data?${q}&date>${since}`)
      for (const r of cars) { const d = drivers.find((x) => x.driver_number === r.driver_number); if (d) tel[d.name_acronym] = [r.speed, r.throttle, r.brake ? 1 : 0, r.n_gear]; if (r.date > since) since = r.date }
      const out = toRace({ drivers, laps, stints, pit, race_control }, info)
      body = JSON.stringify(out
        ? { ...out, key: c?.key ?? null, now: Date.now(), finished: Date.now() > Date.parse(session.date_end) + 6e5, tel, messages: race_control.slice(-30).map((r) => [(Date.parse(r.date) - out.t0) / 1000, r.message]) }
        : { waiting: `${info.gp} has not started yet` })
      console.log(new Date().toLocaleTimeString(), out ? `lap ${Math.max(0, ...out.race.drivers.map((d) => d.laps.length))}` : 'waiting for lights out')
    } catch (e) { console.error((e as Error).message); await wait(10000) }
  }
}
main().catch((e) => { body = JSON.stringify({ waiting: e.message }); console.error(e.message) })
