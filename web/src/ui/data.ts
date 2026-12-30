import { useEffect, useState } from 'react'

const cache = new Map<string, Promise<unknown>>()
export function load<T>(file: string): Promise<T> {
  if (!cache.has(file)) {
    // a stalled download on a weak connection is dropped and asked for again
    const get = (tries: number): Promise<unknown> => fetch(`${import.meta.env.BASE_URL}data/${file}`, { signal: AbortSignal.timeout(20_000) }).then((r) => {
      if (!r.ok) throw new Error(`${file}: ${r.status}`)
      return r.json()
    }).catch((e) => { if (tries > 1) return get(tries - 1); throw e })
    const p = get(3)
    p.catch(() => cache.delete(file))
    cache.set(file, p)
  }
  return cache.get(file) as Promise<T>
}

/** Keeps showing the previous file while the next one loads. */
export function useData<T>(file: string | null): { data: T | null; error: boolean; file: string | null } {
  const [s, set] = useState<{ data: T | null; error: boolean; file: string | null }>({ data: null, error: false, file: null })
  useEffect(() => {
    if (!file) return
    let live = true
    load<T>(file).then((data) => live && set({ data, error: false, file }), () => live && set({ data: null, error: true, file }))
    return () => { live = false }
  }, [file])
  return s
}

export type Circuit = {
  key: string; round: number; date: string; sprint: boolean; place: string; name: string; km: number; turns: number; laps: number
  race: string | null; evidence: '2026' | '2025' | 'none'; price?: number; range?: [number, number]; trackEffect?: number
  fights?: number; passes?: number; wearSec?: number; pit?: { green: number; sc: number }; sc?: { rate: number; seen: number }
}
export type SeasonFile = {
  races: Circuit[]; setup: { label: string; rate: number; n: number }[]; rawOffset: { label: string; rate: number; n: number }[]
  totals: { races: number; passes: number; laps: number; fights: number }
}
export type TrackShape = { pts: [number, number][]; speed: number[] | null; corners: [string, number, number][]; passes: number[] | null }
export const day = (iso: string) => new Date(iso + 'T12:00:00Z').toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' })
export const Failed = 'The data did not load. Check your connection and reload the page.'
