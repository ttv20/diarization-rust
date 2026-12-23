// Who speaks when, for a browser's worker, or node.
//
//   const engine = await Dia.load(await fetch('speakers.dia'), wasm => fetch(wasm))
//   const recording = engine.open(); await recording.hear(samples, { signal, progress }); recording.speakers(0)
//
// Several threads need a page with crossOriginIsolated, and a worker, since a page's main thread may not wait.

import { start } from '../zipformer-rattle/web/zfr.js'

export class Dia {
  /** `model` is a Response, a Blob or an ArrayBuffer. `get` fetches one of the .wasm files by its name. */
  static load(model, get, threads) {
    return start('dia', get, threads, async ({ x, memory, threads, ready, place, close }) => {
      const [at, size] = await place(model)
      await ready
      const engine = x.dia_load(at, size)
      x.dia_free(at, size)
      if (!engine) throw new Error('not a .dia model of this version, or a damaged one')
      // `close` ends the helpers. The rest goes when nothing holds the engine.
      return Object.assign(new Dia(), { x, memory, engine, threads, close })
    })
  }

  open() { return new Recording(this) }

  /** Silero VAD, from the bytes of a .vad file: whether there is speech at all. */
  vad(file) {
    const { x } = this, at = x.dia_alloc(file.byteLength)
    new Uint8Array(this.memory.buffer).set(new Uint8Array(file), at)
    const vad = x.dia_vad_load(at, file.byteLength)
    x.dia_free(at, file.byteLength)
    if (!vad) throw new Error('not a .vad model of this version, or a damaged one')
    const sound = x.dia_alloc(2048)
    return {
      /** How likely there is speech in the next 512 samples */
      hear: samples => { new Float32Array(this.memory.buffer, sound, 512).set(samples); return x.dia_vad_hear(vad, sound) },
      /** Before another recording */
      reset: () => x.dia_vad_reset(vad),
      end: () => { x.dia_vad_unload(vad); x.dia_free(sound, 2048) },
    }
  }
}

class Recording {
  constructor(engine) { Object.assign(this, { engine, at: engine.x.dia_open() }) }

  /** Hears samples at 16 kHz, in [-1, 1], of which the first is number `offset` of the recording. With a `signal` it returns to the events now and then. */
  async hear(samples, { offset = 0, signal, progress } = {}) {
    const { x, memory, engine, threads } = this.engine, to = x.dia_alloc(samples.length * 4)
    try {
      new Float32Array(memory.buffer, to, samples.length).set(samples)
      for (let done = 0; done < 1;) {
        done = x.dia_hear(engine, this.at, to, samples.length, offset, threads)
        progress?.(done)
        if (signal) { await new Promise(resolve => setTimeout(resolve, 0)); signal.throwIfAborted() }
      }
    } finally { x.dia_free(to, samples.length * 4) }
  }

  /** Spans of { start, end, speaker }. `count` is how many speakers there are, or 0 if unknown. Any other count may follow. */
  speakers(count = 0, near = 0) {
    const { x, memory } = this.engine, all = x.dia_speakers(this.at, count, near, 0, 0), to = x.dia_alloc(all * 12)
    x.dia_speakers(this.at, count, near, to, all)
    const v = new Float32Array(memory.buffer, to, all * 3).slice()
    x.dia_free(to, all * 12)
    return Array.from({ length: all }, (_, i) => ({ start: v[3 * i], end: v[3 * i + 1], speaker: v[3 * i + 2] }))
  }

  end() { this.engine.x.dia_close(this.at) }
}
