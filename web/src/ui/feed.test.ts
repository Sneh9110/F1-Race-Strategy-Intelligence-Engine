import { readFileSync } from 'node:fs'
import { expect, test, vi } from 'vitest'
import type { Race } from '../engine/types'
import { replayFeed, type Meta } from './feed'

const read = (f: string) => JSON.parse(readFileSync(`public/data/${f}.json`, 'utf8'))
const race = read('races/abu-dhabi') as Race, meta = read('live/abu-dhabi') as Meta

test('every piece unpacks to the right size and plays across the joins', async () => {
  const feed = replayFeed(race, meta, async (p) => read(`live/abu-dhabi/${p}`))
  const long = meta.piece * meta.step
  for (let T = 1; T < meta.count * meta.step; T += long) await feed.ready(T)
  for (let T = 300; T < 5000; T += 0.7) expect(feed.tel('ANT', T)).not.toBeNull()
})

test('a piece that failed is asked for again', async () => {
  vi.useFakeTimers()
  let calls = 0
  const feed = replayFeed(race, meta, async () => { calls++; throw new Error('offline') })
  await expect(feed.ready(500)).rejects.toThrow()
  expect(feed.has(500)).toBe(false)
  feed.tel('VER', 500); expect(calls).toBe(1)
  vi.advanceTimersByTime(3100)
  feed.tel('VER', 500); expect(calls).toBe(2)
  vi.useRealTimers()
})
