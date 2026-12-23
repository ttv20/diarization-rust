// node live.mjs MODEL.dia SOUND.f32 [THREADS]: with the .wasm files in build/, a recording that grows, or that was cancelled
// anywhere, has to end as one that was heard at once.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import '../zipformer-rattle/tools/worker.mjs'
import { Dia } from '../web/dia.js'
const [model, sound, threads] = process.argv.slice(2), bytes = async path => new Uint8Array(await readFile(path)).buffer
const get = name => readFile(new URL('../build/' + name, import.meta.url))
const engine = await Dia.load(await bytes(model), get, +(threads ?? 1)), all = new Float32Array(await bytes(sound))
const end = async recording => { await recording.hear(all); return recording.speakers() }
const once = await end(engine.open())
/** Cancels after `parts` of the work, and tells whether there was that much of it. */
const cancel = async (recording, samples, parts) => {
  const stop = new AbortController()
  let done = 0
  try { await recording.hear(samples, { signal: stop.signal, progress: part => { if (++done == parts && part < 1) stop.abort() } }) } catch (e) { assert.equal(e.name, 'AbortError') }
  return stop.signal.aborted
}

const grows = engine.open()
for (let n = 112000; n < all.length; n += 112000) {
  const offset = Math.max(0, Math.floor((n - 320000) / 80000) * 80000)
  await grows.hear(all.subarray(offset, n), { offset })
  grows.speakers()
}
assert.deepEqual(await end(grows), once)

const part = all.subarray(0, 272000) // whose last window is partly silence
for (let parts = 1, more = true; more; parts++) {
  const recording = engine.open()
  more = await cancel(recording, part, parts)
  if (more) assert.deepEqual(recording.speakers(), [])
  assert.deepEqual(await end(recording), once)
  // What it found stays until it ends again.
  if (await cancel(recording, part, parts)) assert.deepEqual(recording.speakers(), once)
}
engine.close()

// A model that doesn't load leaves no thread behind, which would keep this from ending.
const damaged = new Uint8Array(await bytes(model))
damaged[damaged.length >> 1] ^= 1
await assert.rejects(Dia.load(damaged.buffer, get, 3), /damaged/)
console.log('ok:', once.length, 'spans')
